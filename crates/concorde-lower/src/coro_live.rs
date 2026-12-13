//! What a coroutine body saves while suspended, decided as rustc's `StateTransform` decides it, from the IR of the body
//! (`LOWER.md`, "Coroutine layouts").
//!
//! The body's objects (`Base::Obj`: locals, temporaries, awaited futures) are addressed through ops `finish` patches,
//! and the lowering records what it does to each (`EV_*`: reads, whole and partial writes, borrows, the end of its
//! storage, moves). When the body is finished, the control flow of its IR is rebuilt with each suspension point
//! leading straight to where it resumes and to its drop path (rustc's `Yield` edges), and over it:
//! - the drop flags whose value is known at a branch are folded (rustc's drop elaboration keeps a flag only where a
//!   drop is conditional);
//! - liveness of slots and objects (`MaybeLiveLocals`; for `static` coroutines and `async` bodies a borrowed object
//!   stays live until its storage ends, `MaybeBorrowedLocals`), and which objects need storage
//!   (`MaybeRequiresStorage`: written or borrowed, until a move out or the end of their storage);
//! - per suspension point, the saved locals: objects live there that need storage, and the slots live there (values
//!   in flight and drop flags, always-live locals in rustc's terms);
//! - the storage conflicts between saved objects (`compute_storage_conflicts`).
//!
//! That `CoroShape` is laid out by `concorde_layout::calc_coro` (rustc's algorithm: overlapping variants, the tag, no
//! niche). Saved objects are addressed in the coroutine, the others get frame room; each suspension saves the slots
//! live there into the coroutine and each resumption (or drop) restores them.

use crate::R;
use crate::fx::{Base, DropEnt, Fx, Pl};
use concorde_codegen::far::operands;
use concorde_codegen::ir::{Block, LPAD_CATCH, Op, Slot, op_bound};
use concorde_codegen::opcodes::*;
use concorde_layout::abi::{Integer, Niche, Primitive, WrappingRange};
use concorde_layout::calc_coro::{CoroLayout, CoroShape, SavedLocal, coroutine_layout};
use concorde_ty::solve_cpu::tcx::FxMap;
use std::rc::Rc;

/// Debugging aid (`CONCORDE_CORO_DEBUG`): `1` prints each coroutine's layout, saved locals and conflicts and each
/// coloured function's objects, room, conflicts and events (and why a function was not coloured, `colour.rs`); `2` also
/// a coroutine's ops with their events and folded branches (and on an analysis error); `3` the conflict observations.
pub fn debug_level() -> u8 {
    static LEVEL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| std::env::var("CONCORDE_CORO_DEBUG").map_or(0, |v| v.parse().unwrap_or(1)))
}

/// A read of the object.
pub const EV_USE: u8 = 0;
/// A write of all of it.
pub const EV_DEF: u8 = 1;
/// A write of a part of it.
pub const EV_PART: u8 = 2;
/// Its address escapes (a borrow; a drop counts as one, as in rustc).
pub const EV_BORROW: u8 = 3;
/// Its storage ends (`StorageDead`).
pub const EV_DEAD: u8 = 4;
/// It is moved out whole: its storage is not needed after the next read, unless it was borrowed.
pub const EV_MOVE: u8 = 5;
/// It is made here: what it held before this point is dead.
pub const EV_ALLOC: u8 = 6;
/// The storage of every object ends but those of `CoroFx::keeps[obj]` (a drop path or landing pad starts: the
/// coroutine or frame is going away, its entries are dropped next; rustc's drop and unwind trees end every local's
/// storage on the way).
pub const EV_DEADALL: u8 = 7;

/// Visits of a block per analysis before it gives up (the lattices are finite; this only bounds a bug).
const MAX_VISITS: usize = 256;

fn is_term(code: u8) -> bool {
    matches!(code, OP_BR | OP_RET | OP_RETI | OP_TRAP | OP_TAILCALL | OP_TAILCALLIND)
}

/// Bitset helpers over `u64` words.
pub(crate) fn bit(s: &[u64], i: usize) -> bool {
    s[i / 64] >> (i % 64) & 1 != 0
}
pub(crate) fn set(s: &mut [u64], i: usize) {
    s[i / 64] |= 1 << (i % 64);
}
pub(crate) fn clr(s: &mut [u64], i: usize) {
    s[i / 64] &= !(1 << (i % 64));
}
/// `a |= b`; whether `a` changed.
pub(crate) fn union(a: &mut [u64], b: &[u64]) -> bool {
    let mut ch = false;
    for (x, &y) in a.iter_mut().zip(b) {
        let n = *x | y;
        ch |= n != *x;
        *x = n;
    }
    ch
}

/// A frame slot (or several overlapping ones) as one value: its offset, size and alignment.
#[derive(Clone, Copy)]
struct Unit {
    off: u32,
    size: u32,
    align: u32,
}

/// A 1-byte slot's value as constant propagation knows it.
#[derive(Clone, Copy, PartialEq)]
enum Val {
    C(u8),
    Top,
}

/// How a branch on a drop flag was folded.
#[derive(Clone, Copy, PartialEq)]
enum Fold {
    Taken,
    NotTaken,
}

/// The body's control flow: op ranges, and for each block the edges that leave it (at which op).
pub(crate) struct Flow {
    pub ops: Vec<Op>,
    /// Absolute index of `ops[0]`.
    pub base: usize,
    /// Block op ranges (relative), by start.
    pub blocks: Vec<(usize, usize)>,
    /// Block id -> block index (placed blocks; the logical targets of suspensions are resolved by `targets`).
    of_id: FxMap<u32, usize>,
    /// Save block id -> (resume block, drop path block).
    logical: FxMap<u32, (u32, u32)>,
}

impl Flow {
    /// The blocks control reaches through an edge to block `id`.
    pub fn targets(&self, id: u32, out: &mut Vec<usize>) {
        out.clear();
        if let Some(&(r, d)) = self.logical.get(&id) {
            out.extend(self.of_id.get(&r).copied());
            out.extend(self.of_id.get(&d).copied());
        } else if let Some(&b) = self.of_id.get(&id) {
            out.push(b);
        }
    }

    /// The block id an op leaves for, if any, and whether it ends the block.
    pub fn exit(op: &Op) -> (Option<u32>, bool) {
        match op.code {
            OP_BR => (Some(op.a), true),
            OP_JMPNZ | OP_JMPZ => (Some(op.b), false),
            OP_JMP_EQ..=OP_JMP_SLE => (Some(op.d), false),
            OP_CALL | OP_CALLIND | OP_CALLEXT => {
                let p = op.b & !LPAD_CATCH;
                ((p != 0).then(|| p - 1), false)
            }
            c => (None, is_term(c)),
        }
    }
}

/// Per op: what it does to slot units (`(unit, def)` writes, unit reads).
struct OpUnits {
    writes: Vec<(u32, bool)>,
    reads: Vec<u32>,
}

impl Fx<'_, '_, '_> {
    /// Records `kind` for object `obj` at the current point, if that point is inside a block (after a terminator,
    /// before the next block is placed, it would land wherever the next block starts: it is dropped, which only makes
    /// the analysis more conservative).
    pub fn coro_event(&mut self, kind: u8, obj: u32) {
        let n = self.b.m.n_ops;
        let inside = (n > 0 && !is_term(self.b.m.ops.as_slice()[n - 1].code))
            || self.b.placed.as_ref().and_then(|p| p.last()).is_some_and(|x| x.1 == n);
        if inside && let Some(c) = self.coro.as_mut() {
            c.events.push((n as u32, kind, obj));
        }
    }

    /// The address of coroutine object `o` plus `off`: an op `finish` points at the coroutine or the frame.
    pub fn obj_addr(&mut self, o: u32, off: u32, kind: u8) -> Slot {
        let d = self.tmp(TY_PTR);
        let at = self.b.m.n_ops;
        let (extending, ext_to) = (self.extending, self.extend_to.min(self.scopes.len().saturating_sub(1)));
        let c = self.coro.as_mut().expect("a coroutine object outside a coroutine body");
        let env = c.env;
        // A borrowed temporary's storage ends with its statement, or the scope a `let` initializer extends it to.
        if kind == EV_BORROW && !c.objs[o as usize].scoped {
            let ob = &mut c.objs[o as usize];
            ob.scoped = true;
            if extending {
                c.scoped.push((o, ext_to));
            } else if let Some(l) = c.stmt_objs.get_mut(ob.stmt as usize) {
                l.push(o);
            }
        }
        c.addr_ops.push((at, o, off));
        c.events.push((at as u32, kind, o));
        self.b.imm(OP_ADDI, TY_I64, d, env, off);
        d
    }

    /// The event of a write of `n` bytes at `p`: all of a coroutine object, or a part.
    pub fn write_kind(&self, p: Pl, n: u32) -> u8 {
        match (p.b, self.coro.as_ref()) {
            (Base::Obj(o), Some(c)) if p.off == 0 && n >= c.objs[o as usize].size => EV_DEF,
            _ => EV_PART,
        }
    }

    /// The storage of the object at `pl` (a local) ends with the scope being lowered now.
    pub fn coro_scoped(&mut self, pl: Pl, niche: Option<Niche>) {
        let depth = self.scopes.len().saturating_sub(1);
        if let (Base::Obj(o), Some(c)) = (pl.b, self.coro.as_mut()) {
            // (A `super let`'s binding: never ended, which is conservative.)
            if !c.super_let {
                c.scoped.push((o, depth));
            }
            c.objs[o as usize].scoped = true;
            if pl.off == 0 {
                c.objs[o as usize].niche = niche;
            }
        }
    }

    /// A statement begins (`stmt`): the temporaries it borrows end with it.
    pub fn coro_stmt_begin(&mut self) {
        if let Some(c) = self.coro.as_mut() {
            c.stmt_objs.push(vec![]);
        }
    }

    /// The statement ends: the storage of the temporaries it borrowed ends (`held`: a `super let` hands them to the
    /// statement around its block).
    pub fn coro_stmt_end(&mut self, held: bool) {
        let Some(c) = self.coro.as_mut() else { return };
        let objs = c.stmt_objs.pop().unwrap_or_default();
        if held && let Some(outer) = c.stmt_objs.last_mut() {
            outer.extend(objs);
            return;
        }
        for o in objs {
            self.coro_event(EV_DEAD, o);
        }
    }

    /// The scope at `depth` ended (its entries `ents`): the storage of its objects ends.
    pub fn coro_scope_end(&mut self, depth: usize, ents: &[DropEnt]) {
        let Some(c) = self.coro.as_mut() else { return };
        let mut dead = vec![];
        c.scoped.retain(|&(o, d)| {
            if d >= depth {
                dead.push(o);
            }
            d < depth
        });
        for e in ents {
            dead.extend(self.whole_obj(e));
        }
        for o in dead {
            self.coro_event(EV_DEAD, o);
        }
    }

    /// A drop path or landing pad starts: every object's storage ends but those of the entries it drops (each ends
    /// after its drop, `coro_temp_end`).
    pub fn coro_dead_all_but(&mut self, ents: &[DropEnt]) {
        let Some(c) = self.coro.as_mut() else { return };
        let keep: Vec<u32> = ents
            .iter()
            .filter_map(|e| match e.pl.b {
                Base::Obj(o) => Some(o),
                _ => None,
            })
            .collect();
        c.keeps.push(keep);
        let k = c.keeps.len() as u32 - 1;
        self.coro_event(EV_DEADALL, k);
    }

    /// The temporary of entry `e` was dropped at the end of its statement: its storage ends (when the entry is all of
    /// its object: a drop ladder's entries are parts of one).
    pub fn coro_temp_end(&mut self, e: &DropEnt) {
        if let Some(o) = self.whole_obj(e) {
            self.coro_event(EV_DEAD, o);
        }
    }

    /// The coroutine object entry `e` is all of, if any.
    fn whole_obj(&mut self, e: &DropEnt) -> Option<u32> {
        let Base::Obj(o) = e.pl.b else { return None };
        let size = self.coro.as_ref()?.objs[o as usize].size;
        (e.pl.off == 0 && self.tl(e.ty).is_ok_and(|tl| tl.size == size)).then_some(o)
    }

    /// Local `pl` was moved out whole (rustc's `MaybeRequiresStorage` stops needing it after the move).
    pub fn coro_moved(&mut self, pl: Pl) {
        if let Base::Obj(o) = pl.b
            && pl.off == 0
            && self.coro.is_some()
        {
            self.coro_event(EV_MOVE, o);
        }
    }

    /// The body is lowered: decides what it saves (the shape, measured or checked), lays the coroutine out, points
    /// every object's address at its place and emits the blocks that save and restore the live slots.
    pub fn coro_finish(&mut self) -> R<()> {
        let c = self.coro.as_ref().unwrap();
        if c.too_aligned {
            return Err("a coroutine local aligned to more than 16 bytes".into());
        }
        let (flow, entry) = self.body_flow();
        let an = match Analysis::run(self, &flow, entry) {
            Ok(a) => a,
            Err(e) => {
                if debug_level() == 2 {
                    for (i, op) in flow.ops.iter().enumerate() {
                        let blk = flow.blocks.iter().position(|b| b.0 == i).map_or(String::new(), |b| format!("B{b}:"));
                        let ev: Vec<String> = c_events_at(self, flow.base + i);
                        eprintln!(
                            "{blk:>6} {i:5} op{:<3} t{} f{} d{} a{} b{} {}",
                            op.code,
                            op.ty,
                            op.flags,
                            op.d,
                            op.a,
                            op.b,
                            ev.join(" ")
                        );
                    }
                }
                return Err(e);
            }
        };
        let shape = Rc::new(an.shape.clone());
        let cty = c.cty;
        match self.cx.lc.tcx.coro_body.get(&cty) {
            Some(s) if **s != *shape => {
                return Err("the coroutine's body saves other locals than its measurement".into());
            }
            Some(_) => {}
            None => {
                self.cx.lc.tcx.coro_body.insert(cty, shape.clone());
            }
        }
        self.cx.coro.last = Some(shape.clone());
        let ups = self.cx.coro_upvars(cty);
        let mut ul = Vec::with_capacity(ups.len());
        for &u in &ups {
            ul.push(self.tl(u)?.l.clone());
        }
        let lay = coroutine_layout(&ul, &shape).map_err(|e| format!("coroutine layout: {e}"))?;
        if debug_level() > 0 {
            an.debug(self, &lay);
            if debug_level() == 2 {
                for (i, op) in flow.ops.iter().enumerate() {
                    let blk = flow.blocks.iter().position(|b| b.0 == i).map_or(String::new(), |b| format!("B{b}:"));
                    let ev: Vec<String> = c_events_at(self, flow.base + i);
                    let f = match an.folds.get(&i) {
                        Some(Fold::Taken) => " FOLD-taken",
                        Some(Fold::NotTaken) => " FOLD-not",
                        None => "",
                    };
                    eprintln!(
                        "{blk:>6} {i:5} op{:<3} t{} f{} d{} a{} b{} {}{f}",
                        op.code,
                        op.ty,
                        op.flags,
                        op.d,
                        op.a,
                        op.b,
                        ev.join(" ")
                    );
                }
            }
        }
        self.coro_patch(&flow, &an, &lay)
    }

    /// The control flow of the body lowered so far (its blocks as placed, `FuncBuilder::placed`), each suspension
    /// point leading to where it resumes and to its drop path; and the entry block.
    pub(crate) fn body_flow(&self) -> (Flow, usize) {
        let c = self.coro.as_ref().unwrap();
        let first = self.b.first_op();
        let end = self.b.m.n_ops;
        let ops: Vec<Op> = self.b.m.ops.as_slice()[first..end].to_vec();
        let mut placed = self.b.placed.clone().unwrap_or_default();
        placed.push((Block(u32::MAX), first));
        let mut starts: Vec<usize> = placed.iter().map(|p| p.1 - first).collect();
        starts.sort_unstable();
        starts.dedup();
        let blocks: Vec<(usize, usize)> =
            starts.iter().enumerate().map(|(i, &s)| (s, starts.get(i + 1).copied().unwrap_or(ops.len()))).collect();
        let mut of_id = FxMap::default();
        for &(b, at) in &placed {
            if b.0 != u32::MAX {
                of_id.insert(b.0, starts.binary_search(&(at - first)).unwrap());
            }
        }
        let mut logical = FxMap::default();
        for k in 0..c.saves.len() {
            logical.insert(c.saves[k].0.0, (c.resumes[k].0, c.drop_paths[k].0));
        }
        let entry = starts.binary_search(&0).unwrap();
        (Flow { ops, base: first, blocks, of_id, logical }, entry)
    }

    /// Points every object address at its place, gives the tag stores the tag's type, folds the branches on known
    /// flags and emits the save and restore blocks.
    fn coro_patch(&mut self, flow: &Flow, an: &Analysis, lay: &CoroLayout) -> R<()> {
        let c = self.coro.as_ref().unwrap();
        let (env, n_up) = (c.env, c.n_up as usize);
        let FieldsShapeOffsets(up_offs) = FieldsShapeOffsets::of(&lay.layout);
        // Frame room for the objects nothing saves, one area.
        let mut fr = vec![u32::MAX; c.objs.len()];
        let mut area = 0u32;
        for (o, ob) in c.objs.iter().enumerate().skip(n_up + 1) {
            if an.obj_local[o] == u32::MAX {
                let a = ob.align.max(1);
                area = area.next_multiple_of(a);
                fr[o] = area;
                area += ob.size;
            }
        }
        let base = if area > 0 { self.b.slot_bytes(area.max(32), 16) } else { 0 };
        let c = self.coro.as_ref().unwrap();
        let addr_ops = c.addr_ops.clone();
        let tag_ops = c.tag_ops.clone();
        let tag_ty = int_ir(lay.tag);
        let zero = c.zero;
        let ops = self.b.m.ops.as_mut_slice();
        let mut bound = self.b.m.bound_words as i64;
        let mut put = |ops: &mut [Op], i: usize, new: Op| {
            bound += op_bound(&new) as i64 - op_bound(&ops[i]) as i64;
            ops[i] = new;
        };
        for &(i, o, off) in &addr_ops {
            let d = ops[i].d;
            let o = o as usize;
            let new = if o < n_up {
                Op { code: OP_ADDI, ty: TY_I64, flags: 0, d, a: env, b: up_offs[o] as u32 + off }
            } else if o == n_up {
                Op { code: OP_ADDI, ty: TY_I64, flags: 0, d, a: env, b: lay.tag_offset as u32 + off }
            } else if an.obj_local[o] != u32::MAX {
                let at = lay.local_offsets[an.obj_local[o] as usize] as u32;
                Op { code: OP_ADDI, ty: TY_I64, flags: 0, d, a: env, b: at + off }
            } else {
                Op { code: OP_FRAMEADDR, ty: TY_PTR, flags: 0, d, a: base + fr[o] + off, b: 0 }
            };
            put(ops, i, new);
        }
        for &i in &tag_ops {
            ops[i].ty = tag_ty;
        }
        for (&i, &f) in &an.folds {
            let i = flow.base + i;
            let new = match f {
                Fold::NotTaken => Op { code: OP_NOP, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 },
                Fold::Taken => {
                    let (_, t) = (ops[i].a, ops[i].b);
                    Op { code: OP_JMPZ, ty: TY_I8, flags: 0, d: 0, a: zero, b: t }
                }
            };
            put(ops, i, new);
        }
        self.b.m.bound_words = bound as u64;
        // Save what is live at each suspension point; restore it where it resumes and before its drop path.
        let c = self.coro.as_ref().unwrap();
        let (saves, restores, resumes, drops) =
            (c.saves.clone(), c.restores.clone(), c.resumes.clone(), c.drop_paths.clone());
        let tmp = c.scratch[0];
        for k in 0..saves.len() {
            let units: Vec<(Unit, u64)> = an.saved_units[k]
                .iter()
                .map(|&u| (an.units[u], lay.local_offsets[an.unit_local[u] as usize]))
                .collect();
            self.b.place(saves[k].0);
            for &(u, at) in &units {
                self.move_unit(u, env, at, tmp, true);
            }
            self.b.br(saves[k].1);
            for (blk, to) in [(restores[k].0, resumes[k]), (restores[k].1, drops[k])] {
                self.b.place(blk);
                for &(u, at) in &units {
                    self.move_unit(u, env, at, tmp, false);
                }
                self.b.br(to);
            }
        }
        self.b.block();
        Ok(())
    }

    /// Copies slot unit `u` to the coroutine at `at` (`save`) or back.
    fn move_unit(&mut self, u: Unit, env: Slot, at: u64, tmp: Slot, save: bool) {
        let mut done = 0;
        while done < u.size {
            let left = u.size - done;
            let (ty, n) = match left {
                16.. if (u.off + done).is_multiple_of(16) && u.size == 16 => (TY_I128, 16),
                8.. => (TY_I64, 8),
                4.. => (TY_I32, 4),
                2.. => (TY_I16, 2),
                _ => (TY_I8, 1),
            };
            self.b.imm(OP_ADDI, TY_I64, tmp, env, (at + done as u64) as u32);
            if save {
                self.b.store(ty, tmp, u.off + done, 0);
            } else {
                self.b.load(ty, u.off + done, tmp, 0);
            }
            done += n;
        }
    }
}

/// The upvar and tag offsets of a coroutine layout (its outer fields).
struct FieldsShapeOffsets(Vec<u64>);

impl FieldsShapeOffsets {
    fn of(l: &concorde_layout::Layout) -> Self {
        match &l.fields {
            concorde_layout::data::FieldsShape::Arbitrary { offsets, .. } => FieldsShapeOffsets(offsets.clone()),
            _ => FieldsShapeOffsets(vec![]),
        }
    }
}

/// The IR type of a tag.
pub fn int_ir(i: Integer) -> u8 {
    match i {
        Integer::I8 => TY_I8,
        Integer::I16 => TY_I16,
        Integer::I32 => TY_I32,
        Integer::I64 => TY_I64,
        Integer::I128 => TY_I128,
    }
}

/// The results of the analysis of one body.
struct Analysis {
    units: Vec<Unit>,
    /// Per object, its index among the saved locals (`u32::MAX`: not saved, in the frame); upvars and the tag too.
    obj_local: Vec<u32>,
    /// Per unit, its index among the saved locals.
    unit_local: Vec<u32>,
    /// Per suspension point, the units saved there.
    saved_units: Vec<Vec<usize>>,
    /// Branches on flags whose value is known (relative op index).
    folds: FxMap<usize, Fold>,
    shape: CoroShape,
    /// For the debug print: the objects saved per suspension point.
    saved_objs: Vec<Vec<usize>>,
}

impl Analysis {
    #[allow(clippy::needless_range_loop)]
    fn run(fx: &Fx, flow: &Flow, entry: usize) -> R<Analysis> {
        let c = fx.coro.as_ref().unwrap();
        let n_objs = c.objs.len();
        let fixed = c.n_up as usize + 1;
        let ops = &flow.ops;
        // Slot units: the frame bytes ops read or write, cut at every access's ends (so a write of a part of what another
        // op reads whole defines that part).
        let mut spans: Vec<(u32, u32)> = vec![];
        for op in ops {
            for o in operands(op) {
                let off = [op.d, op.a, op.b][o.field as usize];
                let pair = matches!(op.code, OP_ADDOVF_U..=OP_MULOVF_S | OP_ATOMIC_CAS) && o.field == 0;
                let cas_in = op.code == OP_ATOMIC_CAS && o.field == 2;
                if pair || cas_in {
                    let t = 1u32 << TY_LOG2[op.ty as usize];
                    spans.push((off, t));
                    spans.push((off + t, if pair { 1 } else { t }));
                } else {
                    spans.push((off, o.size));
                }
            }
        }
        let mut cuts: Vec<u32> = spans.iter().flat_map(|&(o, n)| [o, o + n]).collect();
        cuts.sort_unstable();
        cuts.dedup();
        spans.sort_unstable();
        let mut units: Vec<Unit> = vec![];
        let mut si = 0;
        let mut cover = 0u32;
        for w in cuts.windows(2) {
            let (lo, hi) = (w[0], w[1]);
            while si < spans.len() && spans[si].0 <= lo {
                cover = cover.max(spans[si].0 + spans[si].1);
                si += 1;
            }
            if cover > lo {
                let size = hi - lo;
                let align = (1u32 << size.trailing_zeros().min(lo.trailing_zeros()).min(4)).max(1);
                units.push(Unit { off: lo, size, align });
            }
        }
        let unit_at = |off: u32| -> Option<usize> {
            let i = units.partition_point(|u| u.off + u.size <= off);
            (i < units.len() && units[i].off <= off).then_some(i)
        };
        let units_in = |lo: u32, n: u32| -> Vec<usize> {
            let mut v = vec![];
            let mut i = units.partition_point(|u| u.off + u.size <= lo);
            while i < units.len() && units[i].off < lo + n {
                v.push(i);
                i += 1;
            }
            v
        };
        let nu = units.len();
        // Per op: unit reads and writes; units whose address is taken (never constant); entry-defined units.
        let mut escaped = vec![false; nu];
        let mut entry_units = vec![false; nu];
        let mut per_op: Vec<OpUnits> = Vec::with_capacity(ops.len());
        for op in ops {
            let mut ou = OpUnits { writes: vec![], reads: vec![] };
            for o in operands(op) {
                let off = [op.d, op.a, op.b][o.field as usize];
                for u in units_in(off, o.size) {
                    if o.input {
                        ou.reads.push(u as u32);
                    } else {
                        let full = off <= units[u].off && units[u].off + units[u].size <= off + o.size;
                        ou.writes.push((u as u32, full));
                        if matches!(op.code, OP_PARAM | OP_PARAMF | OP_PARAMSTK) {
                            entry_units[u] = true;
                        }
                    }
                }
            }
            match op.code {
                // A frame-to-frame copy, and the address of a slot (a value used as a place: `Base::Fr`): what goes
                // through the pointer is not seen, so such a slot is never a known constant.
                OP_COPYN => {
                    for u in units_in(op.a, op.b) {
                        ou.reads.push(u as u32);
                        escaped[u] = true;
                    }
                    for u in units_in(op.d, op.b) {
                        let full = op.d <= units[u].off && units[u].off + units[u].size <= op.d + op.b;
                        ou.writes.push((u as u32, full));
                        escaped[u] = true;
                    }
                }
                OP_FRAMEADDR => {
                    if let Some(u) = unit_at(op.a) {
                        escaped[u] = true;
                        ou.reads.push(u as u32);
                    }
                }
                _ => {}
            }
            per_op.push(ou);
        }
        if let Some(u) = unit_at(c.zero) {
            entry_units[u] = true;
        }
        // Object events by relative op index (they apply before the op).
        let mut evs: Vec<Vec<(u8, u32)>> = vec![vec![]; ops.len() + 1];
        for &(at, kind, o) in &c.events {
            let i = at as usize;
            if i >= flow.base && i - flow.base <= ops.len() && ((o as usize) >= fixed || kind == EV_DEADALL) {
                evs[i - flow.base].push((kind, o));
            }
        }
        // The objects each `EV_DEADALL` keeps, as masks.
        let w0 = n_objs.div_ceil(64).max(1);
        let keeps: Vec<Vec<u64>> = c
            .keeps
            .iter()
            .map(|k| {
                let mut m = vec![0u64; w0];
                for &o in k {
                    m[o as usize / 64] |= 1 << (o % 64);
                }
                m
            })
            .collect();
        let nb = flow.blocks.len();
        let mut tg = vec![];

        // 1. Constant propagation of 1-byte slots (drop flags): which branches on them are decided, which blocks run.
        let tracked: Vec<bool> = (0..nu).map(|u| units[u].size == 1 && !escaped[u]).collect();
        let mut sin: Vec<Option<Vec<Val>>> = vec![None; nb];
        sin[entry] = Some(vec![Val::Top; nu]);
        let mut work = vec![entry];
        let mut visits = vec![0usize; nb];
        let decide = |st: &[Val], op: &Op, unit_at: &dyn Fn(u32) -> Option<usize>| -> Option<Fold> {
            if !matches!(op.code, OP_JMPZ | OP_JMPNZ) {
                return None;
            }
            let u = unit_at(op.a)?;
            if !tracked[u] {
                return None;
            }
            match st[u] {
                Val::C(v) => Some(if (v == 0) == (op.code == OP_JMPZ) { Fold::Taken } else { Fold::NotTaken }),
                Val::Top => None,
            }
        };
        while let Some(b) = work.pop() {
            visits[b] += 1;
            if visits[b] > MAX_VISITS * 4 {
                return Err("coroutine analysis: constant propagation does not settle".into());
            }
            let mut st = sin[b].clone().unwrap();
            let (s, e) = flow.blocks[b];
            for i in s..e {
                let op = &ops[i];
                // Transfer.
                match op.code {
                    OP_CONST if op.ty == TY_I8 => {
                        if let Some(u) = unit_at(op.d).filter(|&u| tracked[u]) {
                            st[u] = Val::C(op.a as u8);
                        }
                    }
                    OP_COPY if op.ty == TY_I8 => {
                        if let Some(u) = unit_at(op.d).filter(|&u| tracked[u]) {
                            st[u] = unit_at(op.a).filter(|&a| tracked[a]).map_or(Val::Top, |a| st[a]);
                        }
                    }
                    _ => {
                        for &(u, _) in &per_op[i].writes {
                            st[u as usize] = Val::Top;
                        }
                    }
                }
                let fold = decide(&st, op, &unit_at);
                let (to, term) = Flow::exit(op);
                if let Some(id) = to
                    && fold != Some(Fold::NotTaken)
                {
                    flow.targets(id, &mut tg);
                    for &t in &tg {
                        let ch = match &mut sin[t] {
                            None => {
                                sin[t] = Some(st.clone());
                                true
                            }
                            Some(x) => {
                                let mut ch = false;
                                for (a, &bv) in x.iter_mut().zip(&st) {
                                    if *a != bv && *a != Val::Top {
                                        *a = Val::Top;
                                        ch = true;
                                    }
                                }
                                ch
                            }
                        };
                        if ch && !work.contains(&t) {
                            work.push(t);
                        }
                    }
                }
                if term || fold == Some(Fold::Taken) {
                    break;
                }
            }
        }
        // The decided branches, and per block the ops that run and the edges out (relative op, target block).
        let mut folds: FxMap<usize, Fold> = FxMap::default();
        let mut edges: Vec<Vec<(usize, usize)>> = vec![vec![]; nb];
        let mut stop = vec![0usize; nb];
        for b in 0..nb {
            let Some(mut st) = sin[b].clone() else { continue };
            let (s, e) = flow.blocks[b];
            stop[b] = e;
            for i in s..e {
                let op = &ops[i];
                match op.code {
                    OP_CONST if op.ty == TY_I8 => {
                        if let Some(u) = unit_at(op.d).filter(|&u| tracked[u]) {
                            st[u] = Val::C(op.a as u8);
                        }
                    }
                    OP_COPY if op.ty == TY_I8 => {
                        if let Some(u) = unit_at(op.d).filter(|&u| tracked[u]) {
                            st[u] = unit_at(op.a).filter(|&a| tracked[a]).map_or(Val::Top, |a| st[a]);
                        }
                    }
                    _ => {
                        for &(u, _) in &per_op[i].writes {
                            st[u as usize] = Val::Top;
                        }
                    }
                }
                let fold = decide(&st, op, &unit_at);
                if let Some(f) = fold {
                    folds.insert(i, f);
                }
                let (to, term) = Flow::exit(op);
                if let Some(id) = to
                    && fold != Some(Fold::NotTaken)
                {
                    flow.targets(id, &mut tg);
                    for &t in &tg {
                        edges[b].push((i, t));
                    }
                }
                if term || fold == Some(Fold::Taken) {
                    stop[b] = i + 1;
                    break;
                }
            }
        }
        let reached: Vec<bool> = sin.iter().map(|s| s.is_some()).collect();

        // 2. Forward: objects that need storage, borrowed objects, objects whose storage may have ended.
        let w = n_objs.div_ceil(64).max(1);
        let mut rs_in: Vec<Option<Vec<u64>>> = vec![None; nb];
        let mut bo_in: Vec<Vec<u64>> = vec![vec![0; w]; nb];
        let mut dd_in: Vec<Vec<u64>> = vec![vec![0; w]; nb];
        rs_in[entry] = Some(vec![0; w]);
        let mut work = vec![entry];
        let mut visits = vec![0usize; nb];
        let step = |i: usize, rs: &mut Vec<u64>, bo: &mut Vec<u64>, dd: &mut Vec<u64>, pend: &mut Vec<u64>| {
            for &(k, o) in &evs[i] {
                let o = o as usize;
                match k {
                    EV_DEADALL => {
                        for (j, m) in keeps[o].iter().enumerate() {
                            rs[j] &= m;
                            bo[j] &= m;
                            pend[j] &= m;
                        }
                    }
                    EV_DEAD => {
                        clr(rs, o);
                        clr(bo, o);
                        set(dd, o);
                        clr(pend, o);
                    }
                    EV_ALLOC => clr(dd, o),
                    EV_DEF => {
                        set(rs, o);
                        clr(dd, o);
                    }
                    EV_PART => set(rs, o),
                    EV_BORROW => {
                        set(rs, o);
                        set(bo, o);
                    }
                    EV_MOVE => set(pend, o),
                    _ => {}
                }
            }
        };
        let after = |i: usize, rs: &mut Vec<u64>, bo: &Vec<u64>, pend: &mut Vec<u64>| {
            for &(k, o) in &evs[i] {
                let o = o as usize;
                if matches!(k, EV_USE | EV_BORROW) && bit(pend, o) {
                    if !bit(bo, o) {
                        clr(rs, o);
                    }
                    clr(pend, o);
                }
            }
        };
        while let Some(b) = work.pop() {
            visits[b] += 1;
            if visits[b] > MAX_VISITS * 4 {
                return Err("coroutine analysis: storage does not settle".into());
            }
            let (mut rs, mut bo, mut dd) = (rs_in[b].clone().unwrap(), bo_in[b].clone(), dd_in[b].clone());
            let mut pend = vec![0u64; w];
            let (s, _) = flow.blocks[b];
            let mut ei = 0;
            for i in s..stop[b] {
                step(i, &mut rs, &mut bo, &mut dd, &mut pend);
                after(i, &mut rs, &bo, &mut pend);
                while ei < edges[b].len() && edges[b][ei].0 == i {
                    let t = edges[b][ei].1;
                    ei += 1;
                    let mut ch = false;
                    match &mut rs_in[t] {
                        None => {
                            rs_in[t] = Some(rs.clone());
                            ch = true;
                        }
                        Some(x) => ch |= union(x, &rs),
                    }
                    ch |= union(&mut bo_in[t], &bo);
                    ch |= union(&mut dd_in[t], &dd);
                    if ch && !work.contains(&t) {
                        work.push(t);
                    }
                }
            }
        }

        // 3. Backward: live slot units and objects.
        let lw = (nu + n_objs).div_ceil(64).max(1);
        let mut live_in: Vec<Vec<u64>> = vec![vec![0; lw]; nb];
        let mut work: Vec<usize> = (0..nb).filter(|&b| reached[b]).collect();
        let mut visits = vec![0usize; nb];
        let back = |b: usize, live_in: &Vec<Vec<u64>>| -> Vec<u64> {
            let (s, _) = flow.blocks[b];
            let mut live = vec![0u64; lw];
            let mut ei = edges[b].len();
            for i in (s..stop[b]).rev() {
                while ei > 0 && edges[b][ei - 1].0 == i {
                    ei -= 1;
                    union(&mut live, &live_in[edges[b][ei].1]);
                }
                let ou = &per_op[i];
                for &(u, full) in &ou.writes {
                    if full {
                        clr(&mut live, u as usize);
                    }
                }
                if !folds.contains_key(&i) {
                    for &u in &ou.reads {
                        set(&mut live, u as usize);
                    }
                }
                for &(k, o) in evs[i].iter().rev() {
                    match k {
                        EV_USE | EV_BORROW => set(&mut live, nu + o as usize),
                        EV_DEF | EV_ALLOC => clr(&mut live, nu + o as usize),
                        _ => {}
                    }
                }
            }
            live
        };
        let mut preds: Vec<Vec<usize>> = vec![vec![]; nb];
        for b in 0..nb {
            for &(_, t) in &edges[b] {
                if !preds[t].contains(&b) {
                    preds[t].push(b);
                }
            }
        }
        while let Some(b) = work.pop() {
            visits[b] += 1;
            if visits[b] > MAX_VISITS * 8 {
                return Err("coroutine analysis: liveness does not settle".into());
            }
            let l = back(b, &live_in);
            if l != live_in[b] {
                live_in[b] = l;
                for &p in &preds[b] {
                    if !work.contains(&p) {
                        work.push(p);
                    }
                }
            }
        }

        // 4. Per suspension point: the forward state at its end and what is live after it.
        let ns = c.saves.len();
        let save_ids: FxMap<u32, usize> = (0..ns).map(|k| (c.saves[k].0.0, k)).collect();
        let mut at_susp: Vec<Option<(Vec<u64>, Vec<u64>)>> = vec![None; ns];
        let mut live_susp: Vec<Vec<u64>> = vec![vec![0; lw]; ns];
        for b in 0..nb {
            let Some(rs0) = rs_in[b].clone() else { continue };
            let (s, _) = flow.blocks[b];
            let last = stop[b].saturating_sub(1);
            if stop[b] <= s || ops[last].code != OP_BR {
                continue;
            }
            let Some(&k) = save_ids.get(&ops[last].a) else { continue };
            let (mut rs, mut bo, mut dd) = (rs0, bo_in[b].clone(), dd_in[b].clone());
            let mut pend = vec![0u64; w];
            for i in s..stop[b] {
                step(i, &mut rs, &mut bo, &mut dd, &mut pend);
                after(i, &mut rs, &bo, &mut pend);
            }
            at_susp[k] = Some((rs, bo));
            for &(i, t) in &edges[b] {
                if i == last {
                    let l = live_in[t].clone();
                    union(&mut live_susp[k], &l);
                }
            }
        }
        let mut saved_objs: Vec<Vec<usize>> = vec![vec![]; ns];
        let mut saved_units: Vec<Vec<usize>> = vec![vec![]; ns];
        let mut any_obj = vec![false; n_objs];
        let mut any_unit = vec![false; nu];
        for k in 0..ns {
            let Some((rs, bo)) = &at_susp[k] else { continue };
            for u in 0..nu {
                if bit(&live_susp[k], u) && !entry_units[u] {
                    saved_units[k].push(u);
                    any_unit[u] = true;
                }
            }
            for o in fixed..n_objs {
                let live = bit(&live_susp[k], nu + o) || (c.immovable && bit(bo, o));
                if live && bit(rs, o) {
                    saved_objs[k].push(o);
                    any_obj[o] = true;
                }
            }
        }
        // The saved locals: objects in order, then slot units (rustc's drop flags come after its other locals).
        let mut obj_local = vec![u32::MAX; n_objs];
        let mut unit_local = vec![u32::MAX; nu];
        let mut locals: Vec<SavedLocal> = vec![];
        for o in 0..n_objs {
            if any_obj[o] {
                obj_local[o] = locals.len() as u32;
                let ob = &c.objs[o];
                locals.push(SavedLocal { size: ob.size as u64, align: ob.align.max(1) as u64, niche: ob.niche });
            }
        }
        let n_saved_objs = locals.len();
        for u in 0..nu {
            if any_unit[u] {
                unit_local[u] = locals.len() as u32;
                let un = &units[u];
                let flag = un.size == 1 && c.flag_slots.contains(&un.off);
                let niche = flag.then_some(Niche {
                    offset: 0,
                    value: Primitive::Int(Integer::I8, false),
                    valid_range: WrappingRange { start: 0, end: 1 },
                });
                locals.push(SavedLocal { size: un.size as u64, align: un.align.max(1) as u64, niche });
            }
        }
        let n = locals.len();
        let mut variant_fields: Vec<Vec<u32>> = vec![];
        for k in 0..ns {
            let mut f: Vec<u32> = saved_objs[k].iter().map(|&o| obj_local[o]).collect();
            f.extend(saved_units[k].iter().map(|&u| unit_local[u]));
            f.sort_unstable();
            variant_fields.push(f);
        }
        // 5. Storage conflicts: saved objects needed at the same point; slot units conflict with everything (always
        // live, as rustc's drop flags).
        let mut conflicts = vec![0u64; (n * n).div_ceil(64)];
        for a in 0..n {
            for b in 0..n {
                if a >= n_saved_objs || b >= n_saved_objs {
                    let i = a * n + b;
                    conflicts[i / 64] |= 1 << (i % 64);
                }
            }
        }
        let saved_list: Vec<usize> = (fixed..n_objs).filter(|&o| any_obj[o]).collect();
        if !saved_list.is_empty() {
            let dbg3 = debug_level() == 3;
            let observe = |rs: &[u64], conflicts: &mut Vec<u64>| {
                let cur: Vec<usize> = saved_list.iter().copied().filter(|&o| bit(rs, o)).collect();
                if dbg3 && cur.len() > 1 {
                    eprintln!("  observe {cur:?}");
                }
                for &a in &cur {
                    for &b in &cur {
                        let i = obj_local[a] as usize * n + obj_local[b] as usize;
                        conflicts[i / 64] |= 1 << (i % 64);
                    }
                }
            };
            for b in 0..nb {
                let Some(rs0) = rs_in[b].clone() else { continue };
                let (s, _) = flow.blocks[b];
                let (mut rs, mut bo, mut dd) = (rs0, bo_in[b].clone(), dd_in[b].clone());
                let mut pend = vec![0u64; w];
                if dbg3 {
                    eprintln!(" block {b} at {s}");
                }
                // (As rustc, at each op after its early effects and at the block's end, not at its entry: a landing
                // pad's entry joins states its storage-ending marker cuts down.)
                for i in s..stop[b] {
                    if evs[i].is_empty() {
                        continue;
                    }
                    step(i, &mut rs, &mut bo, &mut dd, &mut pend);
                    observe(&rs, &mut conflicts);
                    after(i, &mut rs, &bo, &mut pend);
                }
                observe(&rs, &mut conflicts);
            }
        }
        // A read of an object whose storage may have ended would lose its value where it is not saved: refuse.
        for b in 0..nb {
            if !reached[b] {
                continue;
            }
            let (s, _) = flow.blocks[b];
            let mut dd = dd_in[b].clone();
            for i in s..stop[b] {
                for &(k, o) in &evs[i] {
                    let o = o as usize;
                    match k {
                        EV_DEAD => set(&mut dd, o),
                        EV_ALLOC | EV_DEF => clr(&mut dd, o),
                        EV_USE | EV_BORROW if bit(&dd, o) => {
                            let from: Vec<String> = preds[b]
                                .iter()
                                .map(|&p| format!("B{p}@{}:{}", flow.blocks[p].0, bit(&dd_in[p], o) as u8))
                                .collect();
                            return Err(format!(
                                "coroutine object {o} used after its storage ended (op {i}, B{b}, in {}, from {})",
                                bit(&dd_in[b], o) as u8,
                                from.join(" ")
                            ));
                        }
                        _ => {}
                    }
                }
            }
        }
        Ok(Analysis {
            units,
            obj_local,
            unit_local,
            saved_units,
            folds,
            shape: CoroShape { locals, variant_fields, conflicts },
            saved_objs,
        })
    }

    fn debug(&self, fx: &mut Fx, lay: &CoroLayout) {
        let name = fx.cx.show(fx.coro.as_ref().unwrap().cty);
        let c = fx.coro.as_ref().unwrap();
        eprintln!(
            "coro {}: size {} align {}, {} objects, {} saved locals, tag {:?} at {}",
            name,
            lay.layout.size,
            lay.layout.align,
            c.objs.len(),
            self.shape.locals.len(),
            lay.tag,
            lay.tag_offset
        );
        for (k, (objs, units)) in self.saved_objs.iter().zip(&self.saved_units).enumerate() {
            let o: Vec<String> = objs
                .iter()
                .map(|&o| format!("obj{o}({}B@{})", c.objs[o].size, lay.local_offsets[self.obj_local[o] as usize]))
                .collect();
            let u: Vec<String> = units
                .iter()
                .map(|&u| {
                    format!(
                        "slot{}({}B@{})",
                        self.units[u].off, self.units[u].size, lay.local_offsets[self.unit_local[u] as usize]
                    )
                })
                .collect();
            eprintln!("  suspend {k}: {} | {}", o.join(" "), u.join(" "));
        }
        let n = self.shape.locals.len();
        let mut pairs = vec![];
        for a in 0..n {
            for b in a + 1..n {
                if self.shape.conflict(a, b) {
                    pairs.push(format!("{a}-{b}"));
                }
            }
        }
        eprintln!("  conflicts: {}", pairs.join(" "));
    }
}

fn c_events_at(fx: &Fx, at: usize) -> Vec<String> {
    let c = fx.coro.as_ref().unwrap();
    c.events
        .iter()
        .filter(|e| e.0 as usize == at)
        .map(|e| {
            format!("{}:{}", ["use", "def", "part", "borrow", "dead", "move", "alloc", "deadall"][e.1 as usize], e.2)
        })
        .collect()
}
