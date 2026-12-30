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
            OP_JMPNZ | OP_JMPZ | OP_BR_OVF => (Some(op.b), false),
            OP_JMP_EQ..=OP_JMP_SLE => (Some(op.d), false),
            OP_CALL | OP_CALLIND | OP_CALLEXT => {
                let p = op.b & !LPAD_CATCH;
                ((p != 0).then(|| p - 1), false)
            }
            c => (None, is_term(c)),
        }
    }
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
        let ty = self.step_ty();
        self.b.imm(OP_ADDI, ty, d, env, off);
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

    /// Marks a temporary object extended to `scope` so a later borrow outside an extending context does not attach
    /// it to its statement instead.
    pub fn coro_extend_obj(&mut self, pl: Pl, scope: usize) {
        if let (Base::Obj(o), Some(c)) = (pl.b, self.coro.as_mut())
            && !c.objs[o as usize].scoped
        {
            if !c.super_let {
                c.scoped.push((o, scope));
            }
            c.objs[o as usize].scoped = true;
        }
    }

    /// The temporary of entry `e` was dropped at the end of its statement: its storage ends (when the entry is all of
    /// its object: a drop ladder's entries are parts of one).
    pub fn coro_temp_end(&mut self, e: &DropEnt) {
        if let Some(o) = self.whole_obj(e) {
            self.coro_event(EV_DEAD, o);
        }
    }

    /// Like `coro_temp_end` for `flush_temps`: skips ending storage when `o` is still owned by an enclosing scope
    /// or another live drop entry (e.g. a moved local discarded as a statement `x;`).
    pub fn coro_flush_temp_end(&mut self, e: &DropEnt) {
        let Some(o) = self.whole_obj(e) else { return };
        let b = Base::Obj(o);
        let owned = self.coro.as_ref().is_some_and(|c| c.scoped.iter().any(|&(co, _)| co == o))
            || self.scopes.iter().flatten().any(|r| r.pl.b == b)
            || self.temps.iter().any(|r| r.pl.b == b)
            || self.arg_ents.iter().any(|r| r.pl.b == b);
        if !owned {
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
        let (flow, entry) = self.body_flow();
        let an = Analysis::run(self.coro.as_ref().unwrap(), &flow, entry)?;
        let shape = Rc::new(an.shape.clone());
        let cty = c.cty;
        let measuring_self = self.cx.coro.verifying == Some(cty) || self.cx.coro.placeholders.contains(&cty);
        match self.cx.lc.tcx.coro_body.get(&cty) {
            Some(s) if !measuring_self && **s != *shape => {
                return Err("the coroutine's body saves other locals than its measurement".into());
            }
            Some(_) => {}
            None => {
                if !measuring_self
                    && self.cx.coro.placeholders.is_empty()
                    && let Some(p) = self.cx.shares()
                {
                    let mut buf = Vec::new();
                    let mut again = FxMap::default();
                    if crate::canon::canon_ty_into(&self.cx.lc.tcx.solver.tcx, p, cty, &mut buf, &mut again) {
                        let key = self.cx.coro_key(cty, crate::inst::kind::CORO);
                        buf.push(u32::from(self.cx.overflow_checks(&key)));
                        self.cx.sh.coros.put(&buf, std::sync::Arc::new((*shape).clone()));
                    }
                }
                self.cx.lc.tcx.coro_body.insert(cty, shape.clone());
                self.cx.lc.remove_cached(cty);
            }
        }
        self.cx.coro.last = Some(shape.clone());
        if self.cx.coro.measuring {
            return Ok(());
        }
        let ups = self.cx.coro_upvars(cty);
        let mut ul = Vec::with_capacity(ups.len());
        for &u in &ups {
            ul.push(self.tl(u)?.l.clone());
        }
        let lay = coroutine_layout(&ul, &shape).map_err(|e| format!("coroutine layout: {e}"))?;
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
        let up_offs = match &lay.layout.fields {
            concorde_layout::data::FieldsShape::Arbitrary { offsets, .. } => offsets.as_slice(),
            _ => &[],
        };
        // Frame room for the objects nothing saves, one area (over-aligned `align > 16` locals over-allocate
        // `size + (align - 1)` and receive a dynamically aligned `TY_PTR` initialized before `body_blk`).
        let mut fr = vec![u32::MAX; c.objs.len()];
        let mut over_spec: Vec<(usize, u32, u32)> = Vec::new();
        let mut area = 0u32;
        for (o, ob) in c.objs.iter().enumerate().skip(n_up + 1) {
            if an.obj_local[o] == u32::MAX {
                if ob.align > 16 {
                    area = area.next_multiple_of(16);
                    fr[o] = area;
                    over_spec.push((o, area, ob.align));
                    area += ob.size.saturating_add(ob.align - 1);
                } else {
                    area = area.next_multiple_of(ob.align.max(1));
                    fr[o] = area;
                    area += ob.size;
                }
            }
        }
        let mut over_ptr: Vec<Option<Slot>> = vec![None; c.objs.len()];
        let mut over_init: Vec<(Slot, u32, u32)> = Vec::with_capacity(over_spec.len());
        let base = if area > 0 { self.b.slot_bytes(area.max(32), 16) } else { 0 };
        for (o, raw_off, align) in over_spec {
            let ptr = self.tmp(TY_PTR);
            over_ptr[o] = Some(ptr);
            over_init.push((ptr, base + raw_off, align));
        }
        let c = self.coro.as_ref().unwrap();
        let (addr_ops, tag_ops, zero) = (c.addr_ops.clone(), c.tag_ops.clone(), c.zero);
        let tag_ty = int_ir(lay.tag);
        let ops = self.b.m.ops.as_mut_slice();
        let mut bound = self.b.m.bound_words as i64;
        let mut put = |ops: &mut [Op], i: usize, new: Op| {
            bound += op_bound(&new) as i64 - op_bound(&ops[i]) as i64;
            ops[i] = new;
        };
        for &(i, o, off) in &addr_ops {
            let (d, ty) = (ops[i].d, ops[i].ty);
            let o = o as usize;
            let new = if o < n_up {
                Op { code: OP_ADDI, ty, flags: 0, d, a: env, b: up_offs[o] as u32 + off }
            } else if o == n_up {
                Op { code: OP_ADDI, ty, flags: 0, d, a: env, b: lay.tag_offset as u32 + off }
            } else if an.obj_local[o] != u32::MAX {
                Op { code: OP_ADDI, ty, flags: 0, d, a: env, b: lay.local_offsets[an.obj_local[o] as usize] as u32 + off }
            } else if let Some(ptr) = over_ptr[o] {
                Op { code: OP_ADDI, ty, flags: 0, d, a: ptr, b: off }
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
                Fold::Taken => Op { code: OP_JMPZ, ty: TY_I8, flags: 0, d: 0, a: zero, b: ops[i].b },
            };
            put(ops, i, new);
        }
        self.b.m.bound_words = bound as u64;
        if !over_init.is_empty() {
            let align_blk = self.b.new_block();
            self.b.place(align_blk);
            self.emit_over_aligned(&over_init, false);
            self.b.br(self.body_blk);
            self.b.block();
            self.b.m.ops.as_mut_slice()[self.init_end_br].a = align_blk.0;
        }
        // Save what is live at each suspension point; restore it where it resumes and before its drop path.
        let c = self.coro.as_ref().unwrap();
        let (saves, restores, resumes, drops, tmp, fr_tmp) =
            (c.saves.clone(), c.restores.clone(), c.resumes.clone(), c.drop_paths.clone(), c.scratch[0], c.scratch[2]);
        for k in 0..saves.len() {
            let units: Vec<(Unit, u64)> = an.saved_units[k]
                .iter()
                .map(|&u| (an.units[u], lay.local_offsets[an.unit_local[u] as usize]))
                .collect();
            for (blk, to, save) in
                [(saves[k].0, saves[k].1, true), (restores[k].0, resumes[k], false), (restores[k].1, drops[k], false)]
            {
                self.b.place(blk);
                for &(u, at) in &units {
                    self.move_unit(u, env, at, tmp, fr_tmp, save);
                }
                self.b.br(to);
            }
        }
        self.b.block();
        Ok(())
    }

    /// Copies slot unit `u` to the coroutine at `at` (`save`) or back.
    /// Guards natural alignment and direct frame reach for each scalar chunk so unaligned/packed `Base::Fr` units
    /// (e.g. `+2`-aligned 4/6-byte locals saved across `.await`) never emit unaligned `OP_STORE`/`OP_LOAD` slots.
    fn move_unit(&mut self, u: Unit, env: Slot, at: u64, tmp: Slot, fr_tmp: Slot, save: bool) {
        use crate::place::reach;
        let mut done = 0;
        while done < u.size {
            let off = u.off + done;
            let rem = u.size - done;
            let chunk = if rem >= 16 && u.size == 16 && off.is_multiple_of(16) && off + 16 <= reach(TY_I128) {
                Some((TY_I128, 16))
            } else if rem >= 8 && off.is_multiple_of(8) && off + 8 <= reach(TY_I64) {
                Some((TY_I64, 8))
            } else if rem >= 4 && off.is_multiple_of(4) && off + 4 <= reach(TY_I32) {
                Some((TY_I32, 4))
            } else if rem >= 2 && off.is_multiple_of(2) && off + 2 <= reach(TY_I16) {
                Some((TY_I16, 2))
            } else if off + 1 <= reach(TY_I8) {
                Some((TY_I8, 1))
            } else {
                None
            };
            self.b.imm(OP_ADDI, TY_I64, tmp, env, (at + done as u64) as u32);
            if let Some((ty, n)) = chunk {
                if save {
                    self.b.store(ty, tmp, off, 0);
                } else {
                    self.b.load(ty, off, tmp, 0);
                }
                done += n;
            } else {
                self.b.frame_addr(fr_tmp, off);
                if save {
                    self.b.op(OP_MEMCPY, TY_I8, 0, tmp, fr_tmp, rem);
                } else {
                    self.b.op(OP_MEMCPY, TY_I8, 0, fr_tmp, tmp, rem);
                }
                break;
            }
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
}

impl Analysis {
    #[allow(clippy::needless_range_loop)]
    fn run(c: &crate::fx::CoroFx, flow: &Flow, entry: usize) -> R<Analysis> {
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
        let units_in = |lo: u32, n: u32| -> std::ops::Range<usize> {
            let s = units.partition_point(|u| u.off + u.size <= lo);
            let mut e = s;
            while e < units.len() && units[e].off < lo + n {
                e += 1;
            }
            s..e
        };
        let nu = units.len();
        // Multi-word `TY_I64` runs (`RetAbi::W16..=W64` `OP_RETVAL` 0..n, multi-word `OP_PARAM`/`OP_PARAMSTK`,
        // unrolled `OP_COPY`/`OP_LOAD` aggregate moves) and `OP_COPYN` frame spans split a single frame aggregate into
        // multiple units; taking `&d` via `OP_FRAMEADDR(d)` reaches the entire span, so every covered unit must escape
        // and be read together across suspension points.
        let mut multi_word_len: FxMap<u32, u32> = FxMap::default();
        let mut i = 0usize;
        while i < ops.len() {
            let a = ops[i];
            if a.code == OP_COPYN && a.b > 8 {
                let ed = multi_word_len.entry(a.d).or_insert(0);
                *ed = (*ed).max(a.b);
                let ea = multi_word_len.entry(a.a).or_insert(0);
                *ea = (*ea).max(a.b);
                i += 1;
                continue;
            }
            if i + 1 < ops.len()
                && a.ty == TY_I64
                && matches!(a.code, OP_RETVAL | OP_PARAM | OP_PARAMSTK | OP_COPY | OP_LOAD)
            {
                let mut run = 1usize;
                while i + run < ops.len() {
                    let prev = ops[i + run - 1];
                    let cur = ops[i + run];
                    let cont = cur.code == a.code
                        && cur.ty == TY_I64
                        && cur.d == prev.d + 8
                        && match a.code {
                            OP_RETVAL => (a.flags & 7) == 0 && (cur.flags & 7) == (prev.flags & 7) + 1 && run < 8,
                            OP_PARAM => {
                                a.d.is_multiple_of(8)
                                    && (prev.flags & 7) < 7
                                    && (cur.flags & 7) == (prev.flags & 7) + 1
                            }
                            OP_PARAMSTK => a.d.is_multiple_of(8) && cur.a == prev.a + 8,
                            OP_COPY => a.d.is_multiple_of(8) && cur.a == prev.a + 8,
                            OP_LOAD => a.d.is_multiple_of(8) && cur.a == prev.a && cur.b == prev.b + 8,
                            _ => false,
                        };
                    if !cont {
                        break;
                    }
                    run += 1;
                }
                if run >= 2 {
                    let bytes = (run as u32) * 8;
                    let e = multi_word_len.entry(a.d).or_insert(0);
                    *e = (*e).max(bytes);
                    i += run;
                    continue;
                }
            }
            i += 1;
        }
        // Per op: flat CSR of unit reads and writes (eliminating `2 * ops.len()` heap `Vec` allocations), units
        // whose address is taken (never constant), and entry-defined units.
        let mut escaped = vec![false; nu];
        let mut entry_units = vec![false; nu];
        let mut read_off: Vec<u32> = Vec::with_capacity(ops.len() + 1);
        let mut write_off: Vec<u32> = Vec::with_capacity(ops.len() + 1);
        let mut op_reads: Vec<u32> = Vec::with_capacity(ops.len() * 2);
        let mut op_writes: Vec<(u32, bool)> = Vec::with_capacity(ops.len());
        read_off.push(0);
        write_off.push(0);
        for op in ops {
            for o in operands(op) {
                let off = [op.d, op.a, op.b][o.field as usize];
                for u in units_in(off, o.size) {
                    if o.input {
                        op_reads.push(u as u32);
                    } else {
                        let full = off <= units[u].off && units[u].off + units[u].size <= off + o.size;
                        op_writes.push((u as u32, full));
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
                        op_reads.push(u as u32);
                        escaped[u] = true;
                    }
                    for u in units_in(op.d, op.b) {
                        let full = op.d <= units[u].off && units[u].off + units[u].size <= op.d + op.b;
                        op_writes.push((u as u32, full));
                        escaped[u] = true;
                    }
                }
                OP_FRAMEADDR => {
                    let span_bytes = multi_word_len.get(&op.a).copied().or_else(|| {
                        multi_word_len
                            .iter()
                            .filter(|&(&base, &len)| op.a > base && op.a < base + len)
                            .map(|(&base, &len)| base + len - op.a)
                            .max()
                    });
                    if let Some(bytes) = span_bytes {
                        for u in units_in(op.a, bytes) {
                            escaped[u] = true;
                            op_reads.push(u as u32);
                        }
                    } else if let Some(u) = unit_at(op.a) {
                        escaped[u] = true;
                        op_reads.push(u as u32);
                    }
                }
                _ => {}
            }
            read_off.push(op_reads.len() as u32);
            write_off.push(op_writes.len() as u32);
        }
        if let Some(u) = unit_at(c.zero) {
            entry_units[u] = true;
        }
        let op_reads_of = |i: usize| -> &[u32] { &op_reads[read_off[i] as usize..read_off[i + 1] as usize] };
        let op_writes_of = |i: usize| -> &[(u32, bool)] { &op_writes[write_off[i] as usize..write_off[i + 1] as usize] };

        // Object events by relative op index in a flat CSR (they apply before the op, preserving original order).
        let n_ev_slots = ops.len() + 1;
        let mut ev_off = vec![0u32; n_ev_slots + 1];
        for &(at, kind, o) in &c.events {
            let i = at as usize;
            if i >= flow.base && i - flow.base <= ops.len() && ((o as usize) >= fixed || kind == EV_DEADALL) {
                ev_off[i - flow.base + 1] += 1;
            }
        }
        for i in 0..n_ev_slots {
            ev_off[i + 1] += ev_off[i];
        }
        let mut ev_data = vec![(0u8, 0u32); ev_off[n_ev_slots] as usize];
        let mut ev_cur = ev_off[..n_ev_slots].to_vec();
        for &(at, kind, o) in &c.events {
            let i = at as usize;
            if i >= flow.base && i - flow.base <= ops.len() && ((o as usize) >= fixed || kind == EV_DEADALL) {
                let rel = i - flow.base;
                let idx = ev_cur[rel] as usize;
                ev_data[idx] = (kind, o);
                ev_cur[rel] += 1;
            }
        }
        let evs_of = |i: usize| -> &[(u8, u32)] { &ev_data[ev_off[i] as usize..ev_off[i + 1] as usize] };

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

        // 1. Constant propagation of 1-byte non-escaped slots (drop flags): compact tracked slots strictly to those
        // transitively feeding `OP_JMPZ`/`OP_JMPNZ` (backward closure over `OP_COPY(TY_I8)`), and iterate in flat
        // `nb * n_tr` RPO order (eliminating per-block `Vec<Val>` churn and O(K^2) FIFO visits on async ladders).
        let mut need_tr = vec![false; nu];
        let mut copy_from: Vec<Vec<u32>> = Vec::new();
        let mut has_cand = false;
        for op in ops {
            match op.code {
                OP_JMPZ | OP_JMPNZ => {
                    if let Some(u) = unit_at(op.a)
                        && units[u].size == 1
                        && !escaped[u]
                    {
                        need_tr[u] = true;
                        has_cand = true;
                    }
                }
                OP_COPY if op.ty == TY_I8 => {
                    if let (Some(ud), Some(ua)) = (unit_at(op.d), unit_at(op.a))
                        && ud != ua
                        && units[ud].size == 1
                        && units[ua].size == 1
                        && !escaped[ud]
                        && !escaped[ua]
                    {
                        if copy_from.is_empty() {
                            copy_from.resize(nu, Vec::new());
                        }
                        copy_from[ud].push(ua as u32);
                    }
                }
                _ => {}
            }
        }
        if has_cand && !copy_from.is_empty() {
            let mut stack: Vec<usize> = (0..nu).filter(|&u| need_tr[u]).collect();
            while let Some(u) = stack.pop() {
                for &src in &copy_from[u] {
                    let s = src as usize;
                    if !need_tr[s] {
                        need_tr[s] = true;
                        stack.push(s);
                    }
                }
            }
        }
        let mut unit_to_tr = vec![u32::MAX; nu];
        let mut n_tr = 0usize;
        for u in 0..nu {
            if need_tr[u] {
                unit_to_tr[u] = n_tr as u32;
                n_tr += 1;
            }
        }
        let op_tr: Vec<(u32, u32)> = if n_tr > 0 {
            let tr_at = |off: u32| -> u32 { unit_at(off).map_or(u32::MAX, |u| unit_to_tr[u]) };
            ops.iter()
                .map(|op| match op.code {
                    OP_CONST if op.ty == TY_I8 => (tr_at(op.d), u32::MAX),
                    OP_COPY if op.ty == TY_I8 => (tr_at(op.d), tr_at(op.a)),
                    OP_JMPZ | OP_JMPNZ => (u32::MAX, tr_at(op.a)),
                    _ => (u32::MAX, u32::MAX),
                })
                .collect()
        } else {
            Vec::new()
        };
        let mut folds: FxMap<usize, Fold> = FxMap::default();
        let mut is_folded = vec![false; ops.len()];
        let mut edges: Vec<Vec<(usize, usize)>> = vec![vec![]; nb];
        let mut stop = vec![0usize; nb];
        let reached: Vec<bool> = if n_tr == 0 {
            let mut seen = vec![false; nb];
            seen[entry] = true;
            let mut work = std::collections::VecDeque::from([entry]);
            while let Some(b) = work.pop_front() {
                let (s, e) = flow.blocks[b];
                stop[b] = e;
                let mut ended = false;
                for i in s..e {
                    let (to, term) = Flow::exit(&ops[i]);
                    if let Some(id) = to {
                        flow.targets(id, &mut tg);
                        for &t in &tg {
                            edges[b].push((i, t));
                            if !seen[t] {
                                seen[t] = true;
                                work.push_back(t);
                            }
                        }
                    }
                    if term {
                        stop[b] = i + 1;
                        ended = true;
                        break;
                    }
                }
                if !ended && s < e && b + 1 < nb {
                    // Implicit fallthrough from non-terminated block `b` into the next placed block `b + 1`.
                    let t = b + 1;
                    edges[b].push((e - 1, t));
                    if !seen[t] {
                        seen[t] = true;
                        work.push_back(t);
                    }
                }
            }
            seen
        } else {
            // Precompute conservative raw CFG RPO so Step 1 settles acyclic drop-flag diamond ladders in 1 pass.
            let mut raw_edges: Vec<Vec<(usize, usize)>> = vec![vec![]; nb];
            for b in 0..nb {
                let (s, e) = flow.blocks[b];
                let mut ended = false;
                for i in s..e {
                    let (to, term) = Flow::exit(&ops[i]);
                    if let Some(id) = to {
                        flow.targets(id, &mut tg);
                        for &t in &tg {
                            raw_edges[b].push((i, t));
                        }
                    }
                    if term {
                        ended = true;
                        break;
                    }
                }
                if !ended && s < e && b + 1 < nb {
                    raw_edges[b].push((e - 1, b + 1));
                }
            }
            let rpo_raw = compute_rpo(nb, entry, &raw_edges);
            let mut sin: Vec<Val> = vec![Val::Top; nb * n_tr];
            let mut sin_set = vec![false; nb];
            sin_set[entry] = true;
            let mut dirty = vec![false; nb];
            dirty[entry] = true;
            let mut visits = vec![0usize; nb];
            let mut walk_bb =
                |b: usize, st: &mut [Val], on_op: &mut dyn FnMut(usize, Option<Fold>, &[usize], &[Val])| -> usize {
                    let (s, e) = flow.blocks[b];
                    for i in s..e {
                        let op = &ops[i];
                        let (tr_d, tr_a) = op_tr[i];
                        match op.code {
                            OP_CONST if op.ty == TY_I8 => {
                                if tr_d != u32::MAX {
                                    st[tr_d as usize] = Val::C(op.a as u8);
                                }
                            }
                            OP_COPY if op.ty == TY_I8 => {
                                if tr_d != u32::MAX {
                                    st[tr_d as usize] = if tr_a != u32::MAX { st[tr_a as usize] } else { Val::Top };
                                }
                            }
                            _ => {
                                for &(u, _) in op_writes_of(i) {
                                    let tr = unit_to_tr[u as usize];
                                    if tr != u32::MAX {
                                        st[tr as usize] = Val::Top;
                                    }
                                }
                            }
                        }
                        let tested = (matches!(op.code, OP_JMPZ | OP_JMPNZ) && tr_a != u32::MAX).then_some(tr_a as usize);
                        let fold = tested.and_then(|tr| match st[tr] {
                            Val::C(v) => Some(if (v == 0) == (op.code == OP_JMPZ) { Fold::Taken } else { Fold::NotTaken }),
                            Val::Top => None,
                        });
                        let (to, term) = Flow::exit(op);
                        tg.clear();
                        if let Some(id) = to
                            && fold != Some(Fold::NotTaken)
                        {
                            flow.targets(id, &mut tg);
                        }
                        // Path-sensitive narrowing on zero-tests (`drop_ent`'s `jmp_z flag, skip`): `flag` is provably 0
                        // along the taken edge of `OP_JMPZ` and along the fallthrough of `OP_JMPNZ`.
                        if fold.is_none()
                            && op.code == OP_JMPZ
                            && let Some(tr) = tested
                        {
                            let prev = st[tr];
                            st[tr] = Val::C(0);
                            on_op(i, fold, &tg, st);
                            st[tr] = prev;
                        } else {
                            on_op(i, fold, &tg, st);
                            if fold.is_none()
                                && op.code == OP_JMPNZ
                                && let Some(tr) = tested
                            {
                                st[tr] = Val::C(0);
                            }
                        }
                        if term || fold == Some(Fold::Taken) {
                            return i + 1;
                        }
                    }
                    if s < e && b + 1 < nb {
                        // Implicit fallthrough into `b + 1` with the narrowed post-block state `st`.
                        on_op(e - 1, None, &[b + 1], st);
                    }
                    e
                };
            let mut st_buf = vec![Val::Top; n_tr];
            let mut changed = true;
            while changed {
                changed = false;
                for &b in &rpo_raw {
                    if !dirty[b] {
                        continue;
                    }
                    dirty[b] = false;
                    visits[b] += 1;
                    if visits[b] > MAX_VISITS * 4 {
                        return Err("coroutine analysis: constant propagation does not settle".into());
                    }
                    st_buf.copy_from_slice(&sin[b * n_tr..(b + 1) * n_tr]);
                    walk_bb(b, &mut st_buf, &mut |_, _, targets, st| {
                        for &t in targets {
                            let ch = if !sin_set[t] {
                                sin_set[t] = true;
                                sin[t * n_tr..(t + 1) * n_tr].copy_from_slice(st);
                                true
                            } else {
                                let mut c = false;
                                for (a, &bv) in sin[t * n_tr..(t + 1) * n_tr].iter_mut().zip(st) {
                                    if *a != bv && *a != Val::Top {
                                        *a = Val::Top;
                                        c = true;
                                    }
                                }
                                c
                            };
                            if ch {
                                dirty[t] = true;
                                changed = true;
                            }
                        }
                    });
                }
            }
            for b in 0..nb {
                if !sin_set[b] {
                    continue;
                }
                st_buf.copy_from_slice(&sin[b * n_tr..(b + 1) * n_tr]);
                stop[b] = walk_bb(b, &mut st_buf, &mut |i, fold, targets, _| {
                    if let Some(f) = fold {
                        folds.insert(i, f);
                        is_folded[i] = true;
                    }
                    for &t in targets {
                        edges[b].push((i, t));
                    }
                });
            }
            sin_set
        };
        let rpo = compute_rpo(nb, entry, &edges);

        // 2. Forward (RPO iterative sweep, flat `nb * w` bitsets): objects that need storage, borrowed objects,
        // objects whose storage may have ended.
        let w = n_objs.div_ceil(64).max(1);
        let mut rs_set = vec![false; nb];
        let mut rs_in = vec![0u64; nb * w];
        let mut bo_in = vec![0u64; nb * w];
        let mut dd_in = vec![0u64; nb * w];
        rs_set[entry] = true;
        let mut dirty = vec![false; nb];
        dirty[entry] = true;
        let mut visits = vec![0usize; nb];
        let step = |i: usize, rs: &mut [u64], bo: &mut [u64], dd: &mut [u64], pend: &mut [u64]| {
            for &(k, o) in evs_of(i) {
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
        let after = |i: usize, rs: &mut [u64], bo: &[u64], pend: &mut [u64]| {
            for &(k, o) in evs_of(i) {
                let o = o as usize;
                if matches!(k, EV_USE | EV_BORROW) && bit(pend, o) {
                    if !bit(bo, o) {
                        clr(rs, o);
                    }
                    clr(pend, o);
                }
            }
        };
        let (mut rs_buf, mut bo_buf, mut dd_buf, mut pend_buf) =
            (vec![0u64; w], vec![0u64; w], vec![0u64; w], vec![0u64; w]);
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &rpo {
                if !dirty[b] {
                    continue;
                }
                dirty[b] = false;
                visits[b] += 1;
                if visits[b] > MAX_VISITS * 4 {
                    return Err("coroutine analysis: storage does not settle".into());
                }
                rs_buf.copy_from_slice(&rs_in[b * w..(b + 1) * w]);
                bo_buf.copy_from_slice(&bo_in[b * w..(b + 1) * w]);
                dd_buf.copy_from_slice(&dd_in[b * w..(b + 1) * w]);
                pend_buf.fill(0);
                let (s, _) = flow.blocks[b];
                let mut ei = 0;
                for i in s..stop[b] {
                    if !evs_of(i).is_empty() {
                        step(i, &mut rs_buf, &mut bo_buf, &mut dd_buf, &mut pend_buf);
                        after(i, &mut rs_buf, &bo_buf, &mut pend_buf);
                    }
                    while ei < edges[b].len() && edges[b][ei].0 == i {
                        let t = edges[b][ei].1;
                        ei += 1;
                        let mut ch = false;
                        if !rs_set[t] {
                            rs_set[t] = true;
                            rs_in[t * w..(t + 1) * w].copy_from_slice(&rs_buf);
                            ch = true;
                        } else {
                            ch |= union(&mut rs_in[t * w..(t + 1) * w], &rs_buf);
                        }
                        ch |= union(&mut bo_in[t * w..(t + 1) * w], &bo_buf);
                        ch |= union(&mut dd_in[t * w..(t + 1) * w], &dd_buf);
                        if ch {
                            dirty[t] = true;
                            changed = true;
                        }
                    }
                }
            }
        }

        // 3. Backward (reverse-RPO iterative sweep with precomputed flat `(gen, kill)` for single-exit blocks): live
        // slot units and objects.
        let lw = (nu + n_objs).div_ceil(64).max(1);
        let mut live_in = vec![0u64; nb * lw];
        let mut single_exit = vec![false; nb];
        let mut bb_gen = vec![0u64; nb * lw];
        let mut bb_kill = vec![0u64; nb * lw];
        for &b in &rpo {
            let (s, stp) = (flow.blocks[b].0, stop[b]);
            if edges[b].is_empty() || edges[b].iter().all(|&(i, _)| i + 1 == stp) {
                single_exit[b] = true;
                let (g, k) = (&mut bb_gen[b * lw..(b + 1) * lw], &mut bb_kill[b * lw..(b + 1) * lw]);
                for i in (s..stp).rev() {
                    for &(u, full) in op_writes_of(i) {
                        if full {
                            clr(g, u as usize);
                            set(k, u as usize);
                        }
                    }
                    if !is_folded[i] {
                        for &u in op_reads_of(i) {
                            set(g, u as usize);
                        }
                    }
                    for &(ek, o) in evs_of(i).iter().rev() {
                        match ek {
                            EV_USE | EV_BORROW => set(g, nu + o as usize),
                            EV_DEF | EV_ALLOC => {
                                clr(g, nu + o as usize);
                                set(k, nu + o as usize);
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
        let preds = build_preds(nb, &edges);
        dirty.fill(false);
        for &b in &rpo {
            dirty[b] = true;
        }
        visits.fill(0);
        let mut live_buf = vec![0u64; lw];
        let mut changed = true;
        while changed {
            changed = false;
            for &b in rpo.iter().rev() {
                if !dirty[b] {
                    continue;
                }
                dirty[b] = false;
                visits[b] += 1;
                if visits[b] > MAX_VISITS * 8 {
                    return Err("coroutine analysis: liveness does not settle".into());
                }
                live_buf.fill(0);
                if single_exit[b] {
                    for &(_, t) in &edges[b] {
                        union(&mut live_buf, &live_in[t * lw..(t + 1) * lw]);
                    }
                    let (g, k) = (&bb_gen[b * lw..(b + 1) * lw], &bb_kill[b * lw..(b + 1) * lw]);
                    for j in 0..lw {
                        live_buf[j] = g[j] | (live_buf[j] & !k[j]);
                    }
                } else {
                    let (s, _) = flow.blocks[b];
                    let mut ei = edges[b].len();
                    for i in (s..stop[b]).rev() {
                        while ei > 0 && edges[b][ei - 1].0 == i {
                            ei -= 1;
                            let t = edges[b][ei].1;
                            union(&mut live_buf, &live_in[t * lw..(t + 1) * lw]);
                        }
                        for &(u, full) in op_writes_of(i) {
                            if full {
                                clr(&mut live_buf, u as usize);
                            }
                        }
                        if !is_folded[i] {
                            for &u in op_reads_of(i) {
                                set(&mut live_buf, u as usize);
                            }
                        }
                        for &(ek, o) in evs_of(i).iter().rev() {
                            match ek {
                                EV_USE | EV_BORROW => set(&mut live_buf, nu + o as usize),
                                EV_DEF | EV_ALLOC => clr(&mut live_buf, nu + o as usize),
                                _ => {}
                            }
                        }
                    }
                }
                let cur = &mut live_in[b * lw..(b + 1) * lw];
                if live_buf.as_slice() != cur {
                    cur.copy_from_slice(&live_buf);
                    for &p in &preds[b] {
                        dirty[p] = true;
                        changed = true;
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
            if !rs_set[b] {
                continue;
            }
            let (s, _) = flow.blocks[b];
            let last = stop[b].saturating_sub(1);
            if stop[b] <= s || ops[last].code != OP_BR {
                continue;
            }
            let Some(&k) = save_ids.get(&ops[last].a) else { continue };
            rs_buf.copy_from_slice(&rs_in[b * w..(b + 1) * w]);
            bo_buf.copy_from_slice(&bo_in[b * w..(b + 1) * w]);
            dd_buf.copy_from_slice(&dd_in[b * w..(b + 1) * w]);
            pend_buf.fill(0);
            for i in s..stop[b] {
                if !evs_of(i).is_empty() {
                    step(i, &mut rs_buf, &mut bo_buf, &mut dd_buf, &mut pend_buf);
                    after(i, &mut rs_buf, &bo_buf, &mut pend_buf);
                }
            }
            at_susp[k] = Some((rs_buf.clone(), bo_buf.clone()));
            for &(i, t) in &edges[b] {
                if i == last {
                    union(&mut live_susp[k], &live_in[t * lw..(t + 1) * lw]);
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
        // 5. Storage conflicts: saved objects needed at the same point; slot units conflict with everything.
        let mut conflicts = vec![0u64; (n * n).div_ceil(64)];
        for a in 0..n {
            for b in 0..n {
                if a >= n_saved_objs || b >= n_saved_objs {
                    set(&mut conflicts, a * n + b);
                }
            }
        }
        let saved_list: Vec<usize> = (fixed..n_objs).filter(|&o| any_obj[o]).collect();
        if !saved_list.is_empty() {
            // Incremental dense saved-object conflict matrix (`n_saved_objs * sw` words):
            // the first observation in each block records all pairs in `cur_saved` via word-OR; subsequent events
            // within the same block only OR rows for saved objects newly added since the previous observation.
            let sw = n_saved_objs.div_ceil(64).max(1);
            let mut obj_conf = vec![0u64; n_saved_objs * sw];
            let keeps_saved: Vec<Vec<u64>> = c
                .keeps
                .iter()
                .map(|k| {
                    let mut m = vec![0u64; sw];
                    for &o in k {
                        let a = obj_local[o as usize];
                        if a != u32::MAX {
                            set(&mut m, a as usize);
                        }
                    }
                    m
                })
                .collect();
            let mut cur_saved = vec![0u64; sw];
            let mut added: Vec<usize> = Vec::new();
            let observe = |observed_once: &mut bool,
                           cur_saved: &[u64],
                           added: &mut Vec<usize>,
                           obj_conf: &mut [u64]| {
                if !*observed_once {
                    *observed_once = true;
                    added.clear();
                    for (wi, &word) in cur_saved.iter().enumerate() {
                        let mut m = word;
                        while m != 0 {
                            let t = m.trailing_zeros() as usize;
                            m &= m - 1;
                            let a = wi * 64 + t;
                            let row = &mut obj_conf[a * sw..(a + 1) * sw];
                            for (r, &cv) in row.iter_mut().zip(cur_saved) {
                                *r |= cv;
                            }
                        }
                    }
                } else if !added.is_empty() {
                    for &a in added.iter() {
                        if bit(cur_saved, a) {
                            let row = &mut obj_conf[a * sw..(a + 1) * sw];
                            for (r, &cv) in row.iter_mut().zip(cur_saved) {
                                *r |= cv;
                            }
                        }
                    }
                    added.clear();
                }
            };
            for &b in &rpo {
                if !rs_set[b] {
                    continue;
                }
                rs_buf.copy_from_slice(&rs_in[b * w..(b + 1) * w]);
                bo_buf.copy_from_slice(&bo_in[b * w..(b + 1) * w]);
                dd_buf.copy_from_slice(&dd_in[b * w..(b + 1) * w]);
                pend_buf.fill(0);
                cur_saved.fill(0);
                for &o in &saved_list {
                    if bit(&rs_buf, o) {
                        set(&mut cur_saved, obj_local[o] as usize);
                    }
                }
                let mut observed_once = false;
                added.clear();
                // (As rustc, after each op's early effects and at block end, not at entry: pads cut down joins.)
                for i in flow.blocks[b].0..stop[b] {
                    let evs_i = evs_of(i);
                    if !evs_i.is_empty() {
                        for &(k, o) in evs_i {
                            let o = o as usize;
                            match k {
                                EV_DEADALL => {
                                    for (j, m) in keeps[o].iter().enumerate() {
                                        rs_buf[j] &= m;
                                        bo_buf[j] &= m;
                                        pend_buf[j] &= m;
                                    }
                                    for (j, m) in keeps_saved[o].iter().enumerate() {
                                        cur_saved[j] &= m;
                                    }
                                }
                                EV_DEAD => {
                                    clr(&mut rs_buf, o);
                                    clr(&mut bo_buf, o);
                                    set(&mut dd_buf, o);
                                    clr(&mut pend_buf, o);
                                    let a = obj_local[o];
                                    if a != u32::MAX {
                                        clr(&mut cur_saved, a as usize);
                                    }
                                }
                                EV_ALLOC => clr(&mut dd_buf, o),
                                EV_DEF => {
                                    set(&mut rs_buf, o);
                                    clr(&mut dd_buf, o);
                                    let a = obj_local[o];
                                    if a != u32::MAX && !bit(&cur_saved, a as usize) {
                                        set(&mut cur_saved, a as usize);
                                        if observed_once {
                                            added.push(a as usize);
                                        }
                                    }
                                }
                                EV_PART => {
                                    set(&mut rs_buf, o);
                                    let a = obj_local[o];
                                    if a != u32::MAX && !bit(&cur_saved, a as usize) {
                                        set(&mut cur_saved, a as usize);
                                        if observed_once {
                                            added.push(a as usize);
                                        }
                                    }
                                }
                                EV_BORROW => {
                                    set(&mut rs_buf, o);
                                    set(&mut bo_buf, o);
                                    let a = obj_local[o];
                                    if a != u32::MAX && !bit(&cur_saved, a as usize) {
                                        set(&mut cur_saved, a as usize);
                                        if observed_once {
                                            added.push(a as usize);
                                        }
                                    }
                                }
                                EV_MOVE => set(&mut pend_buf, o),
                                _ => {}
                            }
                        }
                        observe(&mut observed_once, &cur_saved, &mut added, &mut obj_conf);
                        for &(k, o) in evs_i {
                            let o = o as usize;
                            if matches!(k, EV_USE | EV_BORROW) && bit(&pend_buf, o) {
                                if !bit(&bo_buf, o) {
                                    clr(&mut rs_buf, o);
                                    let a = obj_local[o];
                                    if a != u32::MAX {
                                        clr(&mut cur_saved, a as usize);
                                    }
                                }
                                clr(&mut pend_buf, o);
                            }
                        }
                    }
                }
                observe(&mut observed_once, &cur_saved, &mut added, &mut obj_conf);
            }
            for a in 0..n_saved_objs {
                let row = &obj_conf[a * sw..(a + 1) * sw];
                for (wi, &word) in row.iter().enumerate() {
                    let mut m = word;
                    while m != 0 {
                        let t = m.trailing_zeros() as usize;
                        m &= m - 1;
                        let b = wi * 64 + t;
                        set(&mut conflicts, a * n + b);
                        set(&mut conflicts, b * n + a);
                    }
                }
            }
        }
        // A read of an object whose storage may have ended would lose its value where it is not saved: refuse.
        for b in 0..nb {
            if !reached[b] {
                continue;
            }
            let (s, _) = flow.blocks[b];
            dd_buf.copy_from_slice(&dd_in[b * w..(b + 1) * w]);
            for i in s..stop[b] {
                for &(k, o) in evs_of(i) {
                    let o = o as usize;
                    match k {
                        EV_DEAD => set(&mut dd_buf, o),
                        EV_ALLOC | EV_DEF => clr(&mut dd_buf, o),
                        EV_USE | EV_BORROW if bit(&dd_buf, o) => {
                            let from: Vec<String> = preds[b]
                                .iter()
                                .map(|&p| format!("B{p}@{}:{}", flow.blocks[p].0, bit(&dd_in[p * w..(p + 1) * w], o) as u8))
                                .collect();
                            return Err(format!(
                                "coroutine object {o} used after its storage ended (op {i}, B{b}, in {}, from {})",
                                bit(&dd_in[b * w..(b + 1) * w], o) as u8,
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
        })
    }
}

pub(crate) fn compute_rpo(nb: usize, entry: usize, edges: &[Vec<(usize, usize)>]) -> Vec<usize> {
    let mut seen = vec![false; nb];
    let mut post = Vec::with_capacity(nb);
    let mut stack = vec![(entry, 0usize)];
    seen[entry] = true;
    while let Some((b, ei)) = stack.last_mut() {
        let b = *b;
        if *ei < edges[b].len() {
            let t = edges[b][*ei].1;
            *ei += 1;
            if !seen[t] {
                seen[t] = true;
                stack.push((t, 0));
            }
        } else {
            post.push(b);
            stack.pop();
        }
    }
    post.reverse();
    post
}

pub(crate) fn build_preds(nb: usize, edges: &[Vec<(usize, usize)>]) -> Vec<Vec<usize>> {
    let mut preds: Vec<Vec<usize>> = vec![vec![]; nb];
    for (b, es) in edges.iter().enumerate() {
        for &(_, t) in es {
            if !preds[t].contains(&b) {
                preds[t].push(b);
            }
        }
    }
    preds
}

#[cfg(test)]
mod tests {
    use super::compute_rpo;

    #[test]
    fn compute_rpo_orders_diamond_loop_and_skips_unreachable() {
        // 0 -> {1, 2}, 1 -> 3, 2 -> 3, 3 -> {1 (back-edge), 4}; block 5 unreachable.
        let edges = vec![
            vec![(0, 1), (0, 2)],
            vec![(1, 3)],
            vec![(2, 3)],
            vec![(3, 1), (3, 4)],
            vec![],
            vec![],
        ];
        let rpo = compute_rpo(6, 0, &edges);
        assert_eq!(rpo.len(), 5);
        assert_eq!(rpo[0], 0);
        assert!(!rpo.contains(&5));
        let pos = |b: usize| rpo.iter().position(|&x| x == b).unwrap();
        assert!(pos(0) < pos(1) && pos(0) < pos(2));
        assert!(pos(1) < pos(3) && pos(2) < pos(3));
        assert!(pos(3) < pos(4));
    }

    #[test]
    fn wave115_coro_live_implicit_fallthrough_reaches_yield_and_saves_locals_live_jit() {
        use super::{Analysis, EV_DEF, EV_USE, Flow};
        use crate::fx::{Base, CoroFx, CoroObj, Pl};
        use concorde_codegen::ir::{Block, Op};
        use concorde_codegen::opcodes::*;
        use concorde_ty::solve_cpu::tcx::FxMap;

        // Reproduce the exact `#2669` `gen move { if cond { for x in iter { yield x; } } }` CFG shape:
        //   B0 (entry): `OP_JMPZ cond, B_ELSE` -> NO trailing `OP_BR` (implicit fallthrough into B1!)
        //   B1 (then_bb): defines iterator object `obj 1` (16 B) + live slot `32` (8 B), branches to `save_0` (yield!)
        //   B2 (resume_0): reads iterator object `obj 1` + live slot `32`, returns!
        //   B3 (drop_0): returns!
        //   B4 (else_bb): returns!
        // Test BOTH `n_tr == 0` (cond is an escaped/non-tracked 4-byte compare) AND `n_tr > 0` (cond is a tracked
        // 1-byte non-escaped flag tested by `OP_JMPZ`)!
        for use_tracked_flag in [false, true] {
            let mut ops: Vec<Op> = Vec::new();
            let mut blocks: Vec<(usize, usize)> = Vec::new();
            let mut of_id: FxMap<u32, usize> = FxMap::default();
            let mut logical: FxMap<u32, (u32, u32)> = FxMap::default();

            let (b_else_id, b_save0_id, b_res0_id, b_drop0_id) = (10u32, 11u32, 12u32, 13u32);

            // B0 (entry): `cond` test with implicit fallthrough to B1 (ZERO `OP_BR`!).
            let b0_s = ops.len();
            if use_tracked_flag {
                // `n_tr > 0` path: tracked 1-byte non-escaped slot `16` tested by `OP_JMPZ`, initialized from param.
                ops.push(Op { code: OP_PARAM, ty: TY_I8, flags: 0, d: 16, a: 0, b: 0 });
                ops.push(Op { code: OP_JMPZ, ty: TY_I8, flags: 0, d: 0, a: 16, b: b_else_id });
            } else {
                // `n_tr == 0` path: 8-byte compare `OP_JMP_EQ` with implicit fallthrough.
                ops.push(Op { code: OP_PARAM, ty: TY_I64, flags: 0, d: 16, a: 0, b: 0 });
                ops.push(Op { code: OP_CONST, ty: TY_I64, flags: 0, d: 24, a: 0, b: 0 });
                ops.push(Op { code: OP_JMP_EQ, ty: TY_I64, flags: 0, d: b_else_id, a: 16, b: 24 });
            }
            blocks.push((b0_s, ops.len()));

            // B1 (then_bb — reached ONLY by implicit fallthrough from B0!): defs `obj 1` (iter) & slot `32`, yields!
            let b1_s = ops.len();
            let def_op = ops.len() as u32;
            ops.push(Op { code: OP_CONST, ty: TY_I64, flags: 0, d: 32, a: 42, b: 0 });
            ops.push(Op { code: OP_BR, ty: TY_I8, flags: 0, d: 0, a: b_save0_id, b: 0 });
            blocks.push((b1_s, ops.len()));

            // B2 (resume_0): reads `obj 1` and slot `32` -> proves both MUST be saved in `CoroShape::locals`!
            let b2_s = ops.len();
            of_id.insert(b_res0_id, blocks.len());
            let use_op = ops.len() as u32;
            ops.push(Op { code: OP_RETI, ty: TY_I64, flags: 0, d: 0, a: 32, b: 0 });
            blocks.push((b2_s, ops.len()));

            // B3 (drop_0)
            let b3_s = ops.len();
            of_id.insert(b_drop0_id, blocks.len());
            ops.push(Op { code: OP_RET, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 });
            blocks.push((b3_s, ops.len()));

            // B4 (else_bb)
            let b4_s = ops.len();
            of_id.insert(b_else_id, blocks.len());
            ops.push(Op { code: OP_RET, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 });
            blocks.push((b4_s, ops.len()));

            logical.insert(b_save0_id, (b_res0_id, b_drop0_id));

            let coro = CoroFx {
                flavor: 0,
                env: 0,
                immovable: false,
                // obj 0 = tag (`n_up = 0`), obj 1 = iterator state (16 B, align 8)
                objs: vec![
                    CoroObj { size: 1, align: 1, scoped: false, stmt: 0, niche: None },
                    CoroObj { size: 16, align: 8, scoped: false, stmt: 0, niche: None },
                ],
                n_up: 0,
                addr_ops: Vec::new(),
                events: vec![(def_op, EV_DEF, 1), (use_op, EV_USE, 1)],
                tag_ops: Vec::new(),
                saves: vec![(Block(b_save0_id), Block(b_else_id))],
                restores: vec![(Block(14), Block(15))],
                drop_paths: vec![Block(b_drop0_id)],
                zero: 0,
                scoped: Vec::new(),
                flag_slots: Vec::new(),
                param_caps: 0,
                cap_local: FxMap::default(),
                stmt_objs: Vec::new(),
                keeps: Vec::new(),
                super_let: false,
                sync_drops: false,
                arg: Pl { b: Base::Fr(0), off: 0, meta: None },
                arg_ty: 0,
                mode: 0,
                resumes: vec![Block(b_res0_id)],
                suspend_live: vec![Vec::new()],
                scratch: [0; 3],
                state_ty: 0,
                yield_ty: 0,
                value_ty: 0,
                dispatch: Block(0),
                start: Block(0),
                start_ents: Vec::new(),
                node: 0,
                cty: 0,
            };

            let flow = Flow { ops, base: 0, blocks, of_id, logical };
            let an = Analysis::run(&coro, &flow, 0).expect("coro analysis must succeed");
            assert_ne!(
                an.obj_local[1],
                u32::MAX,
                "iterator obj 1 behind implicit fallthrough MUST be saved in CoroShape (use_tracked_flag={use_tracked_flag})"
            );
            assert!(
                an.shape.locals.len() >= 2,
                "CoroShape::locals must contain BOTH iterator obj (16B) and live slot 32 (8B), got {:?} (use_tracked_flag={use_tracked_flag})",
                an.shape.locals
            );
            assert!(
                !an.saved_units[0].is_empty(),
                "suspension point 0 must save live slot 32 across yield (use_tracked_flag={use_tracked_flag})"
            );
        }

        // Live ARM64 JIT verification of a multi-yield generator state machine (`env = { tag, idx, len, data_ptr }`)
        // entered via `OP_JMPZ` implicit fallthrough into the `for` loop, verifying every yielded element survives
        // across calls (never lost to ephemeral stack slots!).
        #[cfg(target_arch = "aarch64")]
        {
            use crate::opt::OptCfg;
            use crate::worklist::opt_mode;
            use concorde_codegen::builder::FuncBuilder;
            use concorde_codegen::ir::{Caps, ModuleBuf};
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::patch::sym_hash;
            use concorde_gpu::MetalContext;

            let ctx = MetalContext::host_only();
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 2048, funcs: 16, blocks: 128 }).unwrap();
            m.record_frame_objs = true;

            // `step(env: *mut [i64; 3], cond: i64) -> i64`:
            // env[0] = state (0 = init, 1 = yielded, 2 = done), env[1] = cur, env[2] = limit.
            // Uses `OP_JMPZ` implicit fallthrough into the yield body and saves/restores `cur` in `env[1]`.
            let step = m.declare_func();
            {
                let mut b = FuncBuilder::new(&mut m, step, 0);
                let env = b.param(TY_PTR, 0);
                let cond = b.param(TY_I64, 1);
                let state = b.slot(TY_I64);
                b.op(OP_LOAD, TY_I64, 0, state, env, 0);
                let k0 = b.konst_new(TY_I64, 0);
                let k1 = b.konst_new(TY_I64, 1);
                let k2 = b.konst_new(TY_I64, 2);
                let b_resume = b.new_block();
                let b_done = b.new_block();
                b.jmp_cmp(OP_JMP_EQ, TY_I64, state, k1, b_resume);
                b.jmp_cmp(OP_JMP_EQ, TY_I64, state, k2, b_done);
                // State 0: `if cond != 0 { ... }` via implicit fallthrough!
                b.jmp_cmp(OP_JMP_EQ, TY_I64, cond, k0, b_done);
                b.op(OP_STORE, TY_I64, 0, env, k1, 0); // state = 1
                b.place(b_resume);
                let cur = b.slot(TY_I64);
                let lim = b.slot(TY_I64);
                b.op(OP_LOAD, TY_I64, 0, cur, env, 8);
                b.op(OP_LOAD, TY_I64, 0, lim, env, 16);
                b.jmp_cmp(OP_JMP_SLE, TY_I64, lim, cur, b_done);
                let next_cur = b.bin_new(OP_ADD, TY_I64, cur, k1);
                b.op(OP_STORE, TY_I64, 0, env, next_cur, 8);
                b.ret_val(TY_I64, cur);
                b.place(b_done);
                b.op(OP_STORE, TY_I64, 0, env, k2, 0);
                let km1 = b.konst_new(TY_I64, (-1i64) as u64);
                b.ret_val(TY_I64, km1);
                b.finish();
            }

            let entry = m.declare_func();
            {
                let mut b = FuncBuilder::new(&mut m, entry, 0);
                let cond = b.param(TY_I64, 0);
                let n = b.param(TY_I64, 1);
                let env_buf = b.slot_bytes(24, 8);
                let k0 = b.konst_new(TY_I64, 0);
                let k10 = b.konst_new(TY_I64, 10);
                let lim = b.bin_new(OP_ADD, TY_I64, k10, n);
                b.copy(TY_I64, env_buf, k0);
                b.copy(TY_I64, env_buf + 8, k10);
                b.copy(TY_I64, env_buf + 16, lim);
                let env_p = b.slot(TY_PTR);
                b.frame_addr(env_p, env_buf);
                let sum = b.slot(TY_I64);
                b.copy(TY_I64, sum, k0);
                let (lp, done) = (b.new_block(), b.new_block());
                b.br(lp);
                b.place(lp);
                let v = b.call(step, &[(TY_PTR, env_p), (TY_I64, cond)], Some(TY_I64)).unwrap();
                b.jmp_cmp(OP_JMP_SLT, TY_I64, v, k0, done);
                let sum2 = b.bin_new(OP_ADD, TY_I64, sum, v);
                b.copy(TY_I64, sum, sum2);
                b.br(lp);
                b.place(done);
                b.ret_val(TY_I64, sum);
                b.finish();
            }
            m.entry_func = entry.0;
            m.names = vec![Box::default(); m.n_funcs];
            m.names[entry.0 as usize] = "_entry".into();
            let mut plan = concorde_codegen::strip::Funcs::reachable(&m);
            crate::peephole::optimize_and_prune_reachable(
                &mut m,
                &mut plan,
                false,
                true,
                true,
                false,
                OptCfg::from_mode(opt_mode::O2, false),
            );
            let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() })
                .expect("jit load");
            // cond=0 => 0; cond=1, n=4 => 10 + 11 + 12 + 13 = 46
            assert_eq!(jit.call_i64(sym_hash("_entry"), 0, 4).expect("jit"), 0);
            assert_eq!(jit.call_i64(sym_hash("_entry"), 1, 4).expect("jit"), 46);
        }
    }

    #[test]
    fn wave129_coro_live_preserves_w32_retval_aggregate_across_suspension() {
        use super::{Analysis, Flow, FxMap};
        use concorde_codegen::ir::{Block, Op};
        use concorde_codegen::opcodes::{OP_BR, OP_CALL, OP_FRAMEADDR, OP_RET, OP_RETVAL, TY_I64, TY_PTR};

        // Simulates `for x in vec.into_iter() { fut.await; }` at `-O1+`:
        // `into_iter` returns a 32-byte `IntoIter` via `RetAbi::W32` (`OP_RETVAL` 0..=3 into slots 64..96),
        // then the loop suspends (`save = Block(1) -> resume = Block(2)`) and takes `OP_FRAMEADDR(64)` after resume.
        // All 4 8-byte words (`64, 72, 80, 88`) must be saved across the suspension point!
        let mut c = crate::fx::CoroFx::colour();
        c.saves.push((Block(1), Block(2)));
        let ops = vec![
            // Block 0 (entry): W32 call + 4-word OP_RETVAL into [64..96), then suspend (`OP_BR` to save Block(1)).
            Op { code: OP_CALL, ty: TY_I64, flags: 0, d: 0, a: 1, b: 0 },
            Op { code: OP_RETVAL, ty: TY_I64, flags: 0, d: 64, a: 0, b: 0 },
            Op { code: OP_RETVAL, ty: TY_I64, flags: 1, d: 72, a: 0, b: 0 },
            Op { code: OP_RETVAL, ty: TY_I64, flags: 2, d: 80, a: 0, b: 0 },
            Op { code: OP_RETVAL, ty: TY_I64, flags: 3, d: 88, a: 0, b: 0 },
            Op { code: OP_BR, ty: 0, flags: 0, d: 0, a: 1, b: 0 },
            // Block 1 (resume Block(2)): takes `&mut iter` via OP_FRAMEADDR(64), then returns.
            Op { code: OP_FRAMEADDR, ty: TY_PTR, flags: 0, d: 96, a: 64, b: 0 },
            Op { code: OP_RET, ty: 0, flags: 0, d: 0, a: 0, b: 0 },
        ];
        let mut of_id = FxMap::default();
        of_id.insert(0, 0);
        of_id.insert(2, 1);
        let mut logical = FxMap::default();
        logical.insert(1, (2, u32::MAX));
        let flow = Flow { ops, base: 0, blocks: vec![(0, 6), (6, 8)], of_id, logical };
        let an = Analysis::run(&c, &flow, 0).expect("analysis");
        let saved_offs: Vec<u32> = an.saved_units[0].iter().map(|&u| an.units[u].off).collect();
        assert_eq!(saved_offs, vec![64, 72, 80, 88], "all 4 words of W32 OP_RETVAL must be saved across suspension");
    }
}
