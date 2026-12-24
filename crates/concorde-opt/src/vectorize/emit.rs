//! The vector form of a loop, from its [`Plan`].
//!
//! ```text
//!   preheader     n = complete iterations; n < VF ─────────────┐
//!   checks        accesses overlap ────────────────────────────┤
//!   first         invariants, start values                     │
//!   main loop     VF * UF lanes per round                      │
//!   second loop   VF lanes per round                           │
//!   tail          the last VF iterations, those left of them   │
//!   end           reductions; all iterations done ─> landing   │
//!   resume        start values of the loop  <──────────────────┘
//!   the loop as it was ─> landing ─> its exit
//! ```
//!
//! VF is what one vector holds of the narrowest lanes, so wider values take several vectors ("parts"). The second loop
//! is generated first: its instructions are the cost estimate, and if they are too many, or the target lacks one, the
//! function is put back as it was.
//!
//! The tail is one more round that ends exactly at the last iteration. Lanes whose iterations are done already (there
//! are at least VF iterations in all) add nothing and store what is there. It is only made for eight lanes and more:
//! what is left over is short otherwise.

mod rare;
mod search;

use concorde_cpu::FxMap;

use super::bundle::{Bundle, element};
use super::deps::clashing;
use super::expr::{Cmp, Conv, Graph, Id, Node, lane_mask, sext};
use super::legal::{Access, Check, LiveOut, Plan, Red, RedKind, Stride, identity};
use super::target::{VecOp, supports};
use crate::OptTarget;
use crate::ir::*;
use crate::scev::{Lin, Rec, emit, emit_count};

/// What goes on from one vector loop to the next, for the first lane not yet done.
#[derive(Clone)]
struct State {
    /// Address per group.
    ptrs: Vec<Val>,
    /// The next lanes of each of [`Gen::ivs`].
    ivs: Vec<Val>,
    /// One vector per reduction; the scalar itself for ordered ones.
    accs: Vec<Val>,
}

/// A factor of a widening product, in lanes of half the width.
#[derive(Clone, Copy)]
enum Factor {
    Of(Id),
    Const(u64),
}

struct Gen<'a> {
    f: &'a mut SsaFn,
    p: &'a Plan,
    target: OptTarget,
    /// Runs once before the vector loops; takes everything that does not change.
    first: BlockId,
    cur: BlockId,
    fixed: Vec<bool>,
    inv: FxMap<(Id, VecElem), Val>,
    consts: FxMap<(u64, u64), Val>,
    memo: FxMap<(Id, VecElem, u32), Val>,
    /// Vectors loaded for strided accesses, by group and offset.
    /// The vectors of loaded bundles as they lie in memory, by bundle and number.
    raw: FxMap<(u32, u32), Val>,
    /// Shuffles done on them.
    mixed: FxMap<(VecBinOp, VecElem, Val, Val), Val>,
    /// Recurrences needed as vectors.
    ivs: Vec<(u32, VecElem)>,
    /// Lanes of the loop being generated.
    lanes: u32,
    st: State,
    /// In the tail: the first lane that is still to do, as a mask of `active_elem` lanes.
    active: Option<Val>,
    active_elem: VecElem,
    /// The target has no way to do something.
    bad: bool,
}

/// Turns the loop into vector form if that pays. The function is unchanged if not.
pub fn run(
    f: &mut SsaFn,
    p: &Plan,
    preds: &[Vec<BlockId>],
    target: OptTarget,
    force: Option<u32>,
) -> Result<(), &'static str> {
    let (blocks, vals, slots) = (f.blocks.len(), f.val_ty.len(), f.slots.len());
    let r = match &p.search {
        Some(s) => search::generate(f, p, s, preds, target, force),
        None => generate(f, p, preds, target, force),
    };
    if r.is_err() {
        f.blocks.truncate(blocks);
        f.val_ty.truncate(vals);
        f.slots.truncate(slots);
        f.vec_done.retain(|v| v.index() < vals);
    }
    r
}

fn new_block(f: &mut SsaFn) -> BlockId {
    f.blocks.push(Block::empty());
    BlockId(f.blocks.len() as u32 - 1)
}

/// The narrowest lanes among the values that the vector loop computes.
fn narrowest(p: &Plan, seen: &[bool]) -> u32 {
    let nodes = p.graph.nodes.iter().zip(seen).filter(|n| *n.1);
    let mut min = 64;
    for (n, _) in nodes {
        let e = match *n {
            Node::Cmp { elem, .. } => Some(elem),
            Node::True | Node::False | Node::And(..) | Node::Or(..) | Node::Not(_) => None,
            n => elem_of(n),
        };
        min = min.min(e.map_or(64, |e| e.bits()));
    }
    p.accesses.iter().filter(|a| a.used).fold(min, |m, a| m.min(a.elem.bits()))
}

fn elem_of(n: Node) -> Option<VecElem> {
    match n {
        Node::Splat { elem, .. }
        | Node::Const { elem, .. }
        | Node::Iv { elem, .. }
        | Node::Load { elem, .. }
        | Node::Raw { elem, .. }
        | Node::Cycle { elem, .. }
        | Node::Acc { elem, .. }
        | Node::Un { elem, .. }
        | Node::Bin { elem, .. }
        | Node::Select { elem, .. }
        | Node::Tri { elem, .. }
        | Node::Cmp { elem, .. } => Some(elem),
        Node::Conv { to, .. } => Some(to),
        _ => None,
    }
}

fn generate(
    f: &mut SsaFn,
    p: &Plan,
    preds: &[Vec<BlockId>],
    target: OptTarget,
    force: Option<u32>,
) -> Result<(), &'static str> {
    let seen = p.needed();
    let vf = 128 / narrowest(p, &seen);
    if vf > p.max_lanes {
        return Err("iterations depend on each other");
    }
    let (pre, outside) = preheader(f, p, preds)?;

    // ── Iterations and checks ──
    let count = |c: &crate::scev::Count| c.konst;
    let known = p.counts.iter().enumerate().try_fold(u64::MAX, |m, (i, c)| {
        let last = p.direct.is_some_and(|d| d.2 == i) as u64;
        Some(m.min(count(c)?.saturating_add(last)))
    });
    let known = known.map(|n| n.saturating_sub(p.keep));
    if known.is_some_and(|n| n < vf as u64) {
        return Err("too few iterations");
    }
    let entry = new_block(f); // becomes the end of the preheader
    let mut g = Gen::new(f, p, target, vf, entry);
    let (n, total) = g.iterations();
    let first = new_block(g.f);
    g.first = first;
    g.find_fixed(&seen);

    // ── The loops ──
    let start = g.start();
    let second = new_block(g.f);
    let merged = g.merge_state(second, &[(first, &start)]);
    let body0 = g.f.blocks.len();
    g.cur = second;
    // All of it goes through the second loop for now.
    let left = g.int_imm(IntBinOp::And, n, !(vf as u64 - 1));
    let left_at = g.f.blocks[second.index()].insts.len() - 1;
    let after2 = g.vloop(vf, second, left, &merged, true);
    if g.bad {
        return Err("an operation the target does not have");
    }
    let round: Vec<BlockId> = (body0..g.f.blocks.len()).map(|b| BlockId(b as u32)).collect();
    let cost = g.cost(&round);
    let uf = match force {
        Some(uf) => uf.min(p.max_lanes / vf),
        None => decide(p, target, cost, vf, known, g.pressure(&seen))?,
    };
    let vl = vf * uf;

    // The second loop leaves to the tail, or to the end.
    let tail = (vf >= 8 || force.is_some()) && can_tail(p, &seen, target, int_of(128 / vf));
    let end = new_block(g.f);
    if uf > 1 {
        let main = new_block(g.f);
        g.cur = main;
        let whole = g.int_imm(IntBinOp::And, n, !(vl as u64 - 1));
        let (st, last) = g.vloop(vl, main, whole, &start, false);
        g.add_state_args(second, last, &st);
        g.f.blocks[last.index()].term = Terminator::Jump(second);
        g.f.blocks[first.index()].term = br_imm(ICmpOp::ULt, n, vl as u64, second, main);
        // What is left for the second loop.
        let Inst::IntBinImm { imm, .. } = &mut g.f.blocks[second.index()].insts[left_at] else { unreachable!() };
        *imm = (vl - 1) as u64 & !(vf as u64 - 1);
    } else {
        g.f.blocks[first.index()].term = Terminator::Jump(second);
    }
    let (st2, last2) = after2;
    let mut into_end = vec![(last2, &st2)];
    g.f.blocks[last2.index()].term = Terminator::Jump(end);
    if uf > 1 {
        // `vloop` made `second` jump into the loop; it may have nothing to do.
        let Terminator::Jump(l) = g.f.blocks[second.index()].term else { unreachable!() };
        g.f.blocks[second.index()].term = br_imm(ICmpOp::Eq, left, 0, end, l);
        into_end.push((second, &merged));
    }
    let mut done_st = g.merge_state(end, &into_end);
    g.cur = end;
    let mut end = end;
    if tail {
        let left = g.int_imm(IntBinOp::And, n, vf as u64 - 1);
        let (more, join) = (new_block(g.f), new_block(g.f));
        g.f.blocks[end.index()].term = br_imm(ICmpOp::Eq, left, 0, join, more);
        g.cur = more;
        let accs = g.tail(vf, left, &done_st);
        let last = g.cur;
        g.f.blocks[last.index()].term = Terminator::Jump(join);
        g.cur = join;
        for (v, w) in done_st.accs.iter_mut().zip(accs) {
            let ty = g.f.val_ty(w);
            let dst = g.f.new_val(ty);
            g.f.blocks[join.index()].phis.push(Phi { dst, ty, args: vec![(end, *v), (last, w)] });
            *v = dst;
        }
        end = join;
    }

    // ── The end ──
    let inits: Vec<Val> = p.reds.iter().map(|r| g.entry_value(r.phi, &outside)).collect();
    let results: Vec<Val> = p.reds.iter().enumerate().map(|(i, r)| g.finish(r, done_st.accs[i], inits[i])).collect();
    if g.bad {
        return Err("a reduction the target cannot finish");
    }
    let done = if tail { n } else { g.int_imm(IntBinOp::And, n, !(vf as u64 - 1)) };

    let resume = new_block(g.f);
    match (p.direct, total) {
        (Some((latch, exit, _)), Some(total)) => {
            let leave = new_block(g.f);
            g.f.blocks[end.index()].term = Terminator::BrICmp {
                ty: Ty::I64,
                op: ICmpOp::Eq,
                lhs: done,
                rhs: total,
                then_bb: leave,
                else_bb: resume,
            };
            g.cur = leave;
            let last = g.int_imm(IntBinOp::Sub, total, 1);
            let outs: Vec<(Val, Val)> = p
                .live_outs
                .iter()
                .map(|&(v, o)| match o {
                    LiveOut::Red(r) => (v, results[r]),
                    LiveOut::Iv(rec) => {
                        let ty = g.f.val_ty(v);
                        let mut out = Vec::new();
                        let s = emit(g.f, &mut out, &rec.start, ty);
                        g.f.blocks[leave.index()].insts.append(&mut out);
                        (v, g.advance(s, &rec, last))
                    }
                })
                .collect();
            land(g.f, p, latch, exit, leave, &outs);
        }
        _ => g.f.blocks[end.index()].term = Terminator::Jump(resume),
    }

    // ── Into the loops, or around them ──
    let mut bail = vec![entry];
    g.cur = entry;
    let mut next = first;
    if !p.checks.is_empty() {
        next = new_block(g.f);
        g.cur = next;
        for (i, c) in p.checks.iter().enumerate() {
            let ok = g.check(c, vl, n);
            let to = if i + 1 == p.checks.len() { first } else { new_block(g.f) };
            bail.push(g.cur);
            g.f.blocks[g.cur.index()].term = Terminator::BrIf { cond: ok, then_bb: to, else_bb: resume };
            g.cur = to;
        }
    }
    g.f.blocks[entry.index()].term = br_imm(ICmpOp::ULt, n, vf as u64, resume, next);

    // ── The scalar loop goes on from there ──
    g.cur = end;
    let mut phis = Vec::new();
    let header_phis = g.f.blocks[p.header.index()].phis.clone();
    for h in &header_phis {
        let init = g.entry_value(h.dst, &outside);
        let v = match p.header_ivs.iter().find(|i| i.phi == h.dst) {
            Some(i) => g.advance(init, &i.rec, done),
            None => results[p.reds.iter().position(|r| r.phi == h.dst).expect("a header phi of the plan")],
        };
        let dst = g.f.new_val(h.ty);
        let mut args: Vec<(BlockId, Val)> = bail.iter().map(|&b| (b, init)).collect();
        args.push((end, v));
        phis.push(Phi { dst, ty: h.ty, args });
    }
    let f = g.f;
    for (i, phi) in phis.iter().enumerate() {
        let h = &mut f.blocks[p.header.index()].phis[i];
        h.args.retain(|a| !outside.contains(&a.0));
        h.args.push((resume, phi.dst));
        f.vec_done.push(h.dst);
    }
    f.blocks[resume.index()].phis = phis;
    f.blocks[resume.index()].term = Terminator::Jump(p.header);

    enter(f, p, pre, &outside, entry);
    Ok(())
}

/// Makes everything that goes to the loop go to `entry` instead.
fn enter(f: &mut SsaFn, p: &Plan, pre: Option<BlockId>, outside: &[BlockId], entry: BlockId) {
    match pre {
        Some(pre) => {
            f.blocks[pre.index()].term = Terminator::Jump(entry);
        }
        None => {
            for &o in outside {
                f.blocks[o.index()].term.remap_succs(|s| {
                    if *s == p.header {
                        *s = entry;
                    }
                });
            }
        }
    }
}

/// Whether the target can switch lanes off, which starts from a mask for lanes of `e`.
fn can_tail(p: &Plan, seen: &[bool], target: OptTarget, e: VecElem) -> bool {
    let widest = p.graph.nodes.iter().zip(seen).filter(|n| *n.1).filter_map(|n| elem_of(*n.0)).map(|e| e.bits()).max();
    let has = |op, e| supports(target, op, e);
    let mut ok = has(VecOp::Const, e) && has(VecOp::Bin(VecBinOp::CmGtS), e) && has(VecOp::Un(VecUnOp::Not), e);
    let mut e = e;
    while Some(e.bits()) < widest {
        ok &= has(VecOp::Un(VecUnOp::ExtLoS), e) && has(VecOp::Un(VecUnOp::ExtHiS), e);
        e = e.widen().expect("a wider type exists");
    }
    ok && !p.reds.iter().any(|r| matches!(r.kind, RedKind::Ordered(_))) && !p.bundles.iter().any(|b| b.store)
}

fn br_imm(op: ICmpOp, lhs: Val, imm: u64, then_bb: BlockId, else_bb: BlockId) -> Terminator {
    Terminator::BrICmpImm { ty: Ty::I64, op, lhs, imm, then_bb, else_bb }
}

/// The block that only jumps to the loop, if there is one, and all blocks outside that go to its header.
fn preheader(f: &SsaFn, p: &Plan, preds: &[Vec<BlockId>]) -> Result<(Option<BlockId>, Vec<BlockId>), &'static str> {
    let mut outside: Vec<BlockId> =
        preds[p.header.index()].iter().copied().filter(|b| !p.latches.contains(b)).collect();
    outside.sort_unstable();
    outside.dedup();
    if p.header == BlockId::ENTRY || outside.is_empty() {
        return Err("no way in");
    }
    let unwinds =
        |b: BlockId| f.blocks[b.index()].insts.iter().any(|i| matches!(i, Inst::Call(c) if c.lpad == Some(p.header)));
    if outside.iter().any(|&b| unwinds(b)) {
        return Err("a loop at a landing pad");
    }
    let only = outside.len() == 1 && matches!(f.blocks[outside[0].index()].term, Terminator::Jump(_));
    // Without one, the values that several blocks bring in would need phis first.
    if outside.len() > 1 && !f.blocks[p.header.index()].phis.is_empty() {
        return Err("several ways in");
    }
    Ok((only.then(|| outside[0]), outside))
}

/// Makes the edge `latch -> exit` go through a block that `leave` jumps to as well, and gives the values used after the
/// loop phis there.
fn land(f: &mut SsaFn, p: &Plan, latch: BlockId, exit: BlockId, leave: BlockId, outs: &[(Val, Val)]) {
    let landing = new_block(f);
    let mut phis: Vec<Phi> = Vec::new();
    for &(v, w) in outs {
        let (dst, ty) = (f.new_val(f.val_ty(v)), f.val_ty(v));
        phis.push(Phi { dst, ty, args: vec![(latch, v), (leave, w)] });
    }
    // Everything reachable from the exit without the loop sees the phis instead.
    let sub = |v: &mut Val| {
        if let Some(i) = outs.iter().position(|o| o.0 == *v) {
            *v = phis[i].dst;
        }
    };
    let mut seen = vec![false; f.blocks.len()];
    let mut wl = vec![exit];
    while let Some(b) = wl.pop() {
        if std::mem::replace(&mut seen[b.index()], true) || p.blocks.contains(&b) {
            continue;
        }
        f.blocks[b.index()].for_each_succ(|s| wl.push(s));
    }
    for (bi, b) in f.blocks.iter_mut().enumerate() {
        let id = BlockId(bi as u32);
        let here = seen[bi] && !p.blocks.contains(&id);
        for phi in &mut b.phis {
            for (from, v) in &mut phi.args {
                if seen[from.index()] && !p.blocks.contains(from) {
                    sub(v);
                } else if id == exit && *from == latch {
                    *from = landing;
                    sub(v);
                }
            }
        }
        if here {
            b.insts.iter_mut().for_each(|i| i.remap_uses(sub));
            b.term.remap_uses(sub);
        }
    }
    f.blocks[latch.index()].term.remap_succs(|s| {
        if *s == exit {
            *s = landing;
        }
    });
    f.blocks[leave.index()].term = Terminator::Jump(landing);
    f.blocks[landing.index()].phis = phis;
    f.blocks[landing.index()].term = Terminator::Jump(exit);
}

/// What the instructions of the second loop cost per round, in scalar instructions, and how many there are.
struct Cost {
    weight: f64,
    ops: u32,
}

/// How many vectors of the narrowest lanes one round of the main loop should do, or that vectors do not pay.
fn decide(
    p: &Plan,
    target: OptTarget,
    c: Cost,
    vf: u32,
    known: Option<u64>,
    pressure: u32,
) -> Result<u32, &'static str> {
    let scalar = p.scalar_cost as f64;
    let per = c.weight + 1.5;
    if per >= scalar * vf as f64 {
        return Err("vectors are not faster");
    }
    // Setting up costs about ten instructions, and four for each check.
    let setup = 10.0 + 4.0 * p.checks.len() as f64 + 6.0 * p.reds.len() as f64;
    if let Some(n) = known {
        let rounds = (n / vf as u64) as f64;
        if rounds * per + setup >= rounds * vf as f64 * scalar {
            return Err("too few iterations to pay");
        }
    }
    let arm = !target.is_x86_64();
    let mut uf = match c.ops {
        0..=6 => 4,
        7..=16 => 2,
        _ => 1,
    };
    // Registers: every vector of a round is live at once in the worst case.
    let regs = if arm { 30 } else { 14 };
    while uf > 1 && (uf * vf > p.max_lanes || pressure * uf > regs || known.is_some_and(|n| n < (uf * vf) as u64 * 2)) {
        uf /= 2;
    }
    Ok(uf)
}

impl<'a> Gen<'a> {
    /// `vf` lanes of the narrowest type are one vector; `entry` is where the code before the loops starts.
    fn new(f: &'a mut SsaFn, p: &'a Plan, target: OptTarget, vf: u32, entry: BlockId) -> Gen<'a> {
        Gen {
            first: entry,
            cur: entry,
            f,
            p,
            target,
            fixed: Vec::new(),
            inv: FxMap::default(),
            consts: FxMap::default(),
            memo: FxMap::default(),
            raw: FxMap::default(),
            mixed: FxMap::default(),
            ivs: Vec::new(),
            lanes: vf,
            st: State { ptrs: Vec::new(), ivs: Vec::new(), accs: Vec::new() },
            active: None,
            active_elem: int_of(128 / vf),
            bad: false,
        }
    }

    fn out(&mut self, i: Inst) {
        self.f.blocks[self.cur.index()].insts.push(i);
    }

    fn push(&mut self, ty: Ty, make: impl FnOnce(Val) -> Inst) -> Val {
        let dst = self.f.new_val(ty);
        self.out(make(dst));
        dst
    }

    fn int_imm(&mut self, op: IntBinOp, lhs: Val, imm: u64) -> Val {
        self.push(Ty::I64, |dst| Inst::IntBinImm { dst, ty: Ty::I64, op, lhs, imm })
    }

    /// Runs `g` with the instructions going to the block before the loops.
    fn early<T>(&mut self, g: impl FnOnce(&mut Self) -> T) -> T {
        let cur = std::mem::replace(&mut self.cur, self.first);
        let r = g(self);
        self.cur = cur;
        r
    }

    fn lin(&mut self, l: &Lin, ty: Ty) -> Val {
        let mut out = Vec::new();
        let v = emit(self.f, &mut out, l, ty);
        self.f.blocks[self.cur.index()].insts.append(&mut out);
        v
    }

    /// `v + n * step` for a value of the type and recurrence of `v`; `n` is an `I64`.
    fn advance(&mut self, v: Val, rec: &Rec, n: Val) -> Val {
        let ty = self.f.val_ty(v);
        let int = if ty == Ty::Ptr { Ty::I64 } else { ty };
        if rec.step.is_zero() {
            return v;
        }
        let n = if int == Ty::I64 {
            n
        } else {
            self.push(int, |dst| Inst::Trunc { dst, dst_ty: int, src_ty: Ty::I64, src: n })
        };
        let by = match rec.step.konst() {
            Some(1) => n,
            Some(k) if k.is_power_of_two() => self.push(int, |dst| Inst::IntBinImm {
                dst,
                ty: int,
                op: IntBinOp::Shl,
                lhs: n,
                imm: k.trailing_zeros() as u64,
            }),
            Some(k) => {
                let imm = k & int.mask_u64();
                self.push(int, |dst| Inst::IntBinImm { dst, ty: int, op: IntBinOp::Mul, lhs: n, imm })
            }
            None => {
                let s = self.lin(&rec.step, int);
                self.push(int, |dst| Inst::IntBin { dst, ty: int, op: IntBinOp::Mul, lhs: n, rhs: s })
            }
        };
        self.push(ty, |dst| Inst::IntBin { dst, ty: int, op: IntBinOp::Add, lhs: v, rhs: by })
    }

    fn entry_value(&self, phi: Val, outside: &[BlockId]) -> Val {
        let p = self.f.blocks[self.p.header.index()].phis.iter().find(|p| p.dst == phi).expect("a header phi");
        p.args.iter().find(|a| outside.contains(&a.0)).expect("a value from outside").1
    }

    // ── Before the loops ──

    /// The iterations the vector loops may do, and with [`Plan::direct`] how many there are if no other exit is taken.
    fn iterations(&mut self) -> (Val, Option<Val>) {
        let (mut n, mut total) = (None, None);
        for (i, c) in self.p.counts.iter().enumerate() {
            let mut out = Vec::new();
            let v = emit_count(self.f, &mut out, c);
            self.f.blocks[self.cur.index()].insts.append(&mut out);
            let ty = self.f.val_ty(v);
            let mut v = match ty {
                Ty::I64 => v,
                _ => self.push(Ty::I64, |dst| Inst::ZExt { dst, dst_ty: Ty::I64, src_ty: ty, src: v }),
            };
            if self.p.direct.is_some_and(|d| d.2 == i) {
                // 2^64 iterations come out as 0, and then the scalar loop does them.
                v = self.int_imm(IntBinOp::Add, v, 1);
                total = Some(v);
            }
            n = Some(match n {
                None => v,
                Some(n) => {
                    let c = self.push(Ty::I8, |dst| Inst::ICmp { dst, ty: Ty::I64, op: ICmpOp::ULt, lhs: v, rhs: n });
                    self.push(Ty::I64, |dst| Inst::Select { dst, ty: Ty::I64, cond: c, tval: v, fval: n })
                }
            });
        }
        let mut n = n.expect("at least one exit");
        if self.p.keep > 0 {
            // 0 stays 0.
            let c = self.push(Ty::I8, |dst| Inst::ICmpImm { dst, ty: Ty::I64, op: ICmpOp::Ne, lhs: n, imm: 0 });
            let c = self.push(Ty::I64, |dst| Inst::ZExt { dst, dst_ty: Ty::I64, src_ty: Ty::I8, src: c });
            n = self.push(Ty::I64, |dst| Inst::IntBin { dst, ty: Ty::I64, op: IntBinOp::Sub, lhs: n, rhs: c });
        }
        (n, total)
    }

    fn check(&mut self, c: &Check, lanes: u32, n: Val) -> Val {
        let icmp = |g: &mut Self, op, lhs, rhs| g.push(Ty::I8, |dst| Inst::ICmp { dst, ty: Ty::I64, op, lhs, rhs });
        match *c {
            Check::Distance { dist, step, first, second } => {
                let (lo, hi) = clashing(lanes, step, first, second);
                let d = dist.sub(&Lin::konst_of(64, lo as u64)).expect("no new terms");
                let d = self.lin(&d, Ty::I64);
                self.push(Ty::I8, |dst| Inst::ICmpImm {
                    dst,
                    ty: Ty::I64,
                    op: ICmpOp::UGt,
                    lhs: d,
                    imm: (hi - lo) as u64,
                })
            }
            Check::Apart { a, b } => {
                let mut ends = |(group, lo, hi): (u32, i64, i64)| {
                    let gr = &self.p.groups[group as usize];
                    let at = |g: &mut Self, off: i64| {
                        let l = gr.start.add(&Lin::konst_of(64, off as u64)).expect("no new terms");
                        g.lin(&l, Ty::I64)
                    };
                    let (mut from, mut to) = (at(self, lo), at(self, hi));
                    if gr.step != 0 {
                        // The last iteration's bytes; all of them are accessed, so nothing wraps.
                        let last = self.int_imm(IntBinOp::Sub, n, 1);
                        let last = self.int_imm(IntBinOp::Mul, last, gr.step as u64);
                        let end = if gr.step > 0 { &mut to } else { &mut from };
                        let v = *end;
                        *end = self.push(Ty::I64, |dst| Inst::IntBin {
                            dst,
                            ty: Ty::I64,
                            op: IntBinOp::Add,
                            lhs: v,
                            rhs: last,
                        });
                    }
                    (from, to)
                };
                let (a, b) = (ends(a), ends(b));
                let (x, y) = (icmp(self, ICmpOp::ULe, a.1, b.0), icmp(self, ICmpOp::ULe, b.1, a.0));
                self.push(Ty::I8, |dst| Inst::IntBin { dst, ty: Ty::I8, op: IntBinOp::Or, lhs: x, rhs: y })
            }
        }
    }

    /// Finds the nodes that are the same on every iteration, and the recurrences needed.
    fn find_fixed(&mut self, seen: &[bool]) {
        for (i, &n) in self.p.graph.nodes.iter().enumerate() {
            let mut fixed = !matches!(
                n,
                Node::Iv { .. } | Node::Load { .. } | Node::Acc { .. } | Node::Raw { .. } | Node::Cycle { .. }
            );
            if let Node::Load { acc, .. } = n {
                fixed = self.p.accesses[acc as usize].stride == Stride::Same;
            }
            Graph::operands(n, |o| fixed &= self.fixed[o as usize]);
            self.fixed.push(fixed);
            if let Node::Iv { elem, iv } = n
                && seen[i]
            {
                self.ivs.push((iv, elem));
            }
        }
    }

    /// The state for iteration 0.
    fn start(&mut self) -> State {
        self.cur = self.first;
        let p = self.p;
        let used = |g: u32| p.accesses.iter().any(|a| a.used && a.group == g && a.stride != Stride::Same);
        let ptrs = (0..p.groups.len())
            .map(|i| if used(i as u32) { self.lin(&p.groups[i].start, Ty::Ptr) } else { Val::INVALID })
            .collect();
        let ivs = self.ivs.clone().iter().map(|&(iv, e)| self.iv_start(iv, e)).collect();
        let accs = p
            .reds
            .iter()
            .map(|r| match r.kind {
                RedKind::Int(op) => self.splat_const(r.elem, identity(r.elem, op)),
                RedKind::Ordered(_) => {
                    let h = self.f.blocks[p.header.index()].phis.iter().find(|h| h.dst == r.phi).unwrap();
                    h.args.iter().find(|a| !p.blocks.contains(&a.0)).unwrap().1
                }
                _ => self.konst(0, 0),
            })
            .collect();
        State { ptrs, ivs, accs }
    }

    /// `[start, start + step, ..]`.
    fn iv_start(&mut self, iv: u32, e: VecElem) -> Val {
        let r = self.p.ivs[iv as usize];
        let (ty, bits) = (e.scalar_ty(), e.bits());
        let (start, step) = (r.start.trunc(bits), r.step.trunc(bits));
        let lanes = e.lanes() as u64;
        if let Some(k) = step.konst() {
            let steps = self.lanes_const(e, |i| k.wrapping_mul(i));
            if start.is_zero() {
                return steps;
            }
            let s = self.lin(&start, ty);
            let s = self.splat(e, s);
            return self.bin(e, VecBinOp::Add, s, steps);
        }
        let mut at = self.lin(&start, ty);
        let step = self.lin(&step, ty);
        let mut v = self.splat(e, at);
        for lane in 1..lanes as u8 {
            let lhs = at;
            at = self.push(ty, |dst| Inst::IntBin { dst, ty, op: IntBinOp::Add, lhs, rhs: step });
            let (vec, val) = (v, at);
            v = self.push(Ty::V128, |dst| Inst::VecInsert { dst, elem: e, vec, lane, val });
        }
        v
    }

    /// `n * step` of a recurrence in every lane.
    fn iv_step(&mut self, iv: u32, e: VecElem, n: u32) -> Val {
        let step = self.p.ivs[iv as usize].step.trunc(e.bits()).scale(n as u64);
        self.early(|g| match step.konst() {
            Some(k) => g.splat_const(e, k),
            None => {
                let s = g.lin(&step, e.scalar_ty());
                g.splat(e, s)
            }
        })
    }

    // ── States ──

    /// Phis in `b` for the states that the blocks in `from` arrive with.
    fn merge_state(&mut self, b: BlockId, from: &[(BlockId, &State)]) -> State {
        let phi = |g: &mut Self, get: &dyn Fn(&State) -> Val| {
            let vals: Vec<(BlockId, Val)> = from.iter().map(|&(b, s)| (b, get(s))).collect();
            if vals[0].1 == Val::INVALID {
                return Val::INVALID;
            }
            let ty = g.f.val_ty(vals[0].1);
            let dst = g.f.new_val(ty);
            g.f.blocks[b.index()].phis.push(Phi { dst, ty, args: vals });
            dst
        };
        let s = from[0].1;
        State {
            ptrs: (0..s.ptrs.len()).map(|i| phi(self, &|s| s.ptrs[i])).collect(),
            ivs: (0..s.ivs.len()).map(|i| phi(self, &|s| s.ivs[i])).collect(),
            accs: (0..s.accs.len()).map(|i| phi(self, &|s| s.accs[i])).collect(),
        }
    }

    fn add_state_args(&mut self, b: BlockId, from: BlockId, s: &State) {
        let vals = s.ptrs.iter().chain(&s.ivs).chain(&s.accs).filter(|&&v| v != Val::INVALID);
        for (phi, &v) in self.f.blocks[b.index()].phis.iter_mut().zip(vals) {
            phi.args.push((from, v));
        }
    }

    // ── A loop ──

    /// A loop of `lanes` lanes per round for `n` iterations (a multiple of `lanes`, not 0), entered from the end of
    /// `from`. Returns the state after it and the block it leaves to.
    fn vloop(&mut self, lanes: u32, from: BlockId, n: Val, s: &State, second: bool) -> (State, BlockId) {
        self.lanes = lanes;
        self.memo.clear();
        self.raw.clear();
        self.mixed.clear();
        let head = new_block(self.f);
        self.f.blocks[from.index()].term = Terminator::Jump(head);
        self.cur = head;
        let left = self.phi(head, from, n);
        self.st = self.merge_state(head, &[(from, s)]);
        let head_phis = self.f.blocks[head.index()].phis.len();
        let mut accs: Vec<Vec<Val>> = self.st.accs.iter().map(|&a| vec![a]).collect();

        self.accesses();
        // Accumulators beyond the first get phis of their own.
        let mut extra: Vec<(usize, Val)> = Vec::new();
        for (r, red) in self.p.reds.iter().enumerate() {
            let vals = self.collect(red);
            if let RedKind::Ordered(op) = red.kind {
                accs[r] = vec![self.in_order(red, op, accs[r][0])];
                continue;
            }
            let op = match red.kind {
                RedKind::Int(op) => op,
                _ => VecBinOp::Or,
            };
            // The second loop runs a few rounds at most.
            let wanted = if second { 1 } else { vals.len().clamp(1, 8) };
            for _ in 1..wanted {
                let init = match red.kind {
                    RedKind::Int(op) => self.early(|g| g.splat_const(red.elem, identity(red.elem, op))),
                    _ => self.early(|g| g.konst(0, 0)),
                };
                let phi = self.phi(head, from, init);
                extra.push((r, phi));
                accs[r].push(phi);
            }
            for (i, (v, minus)) in vals.into_iter().enumerate() {
                let a = i % accs[r].len();
                accs[r][a] = self.bin(red.elem, if minus { VecBinOp::Sub } else { op }, accs[r][a], v);
            }
        }

        // Advance.
        let p = self.p;
        let st = self.st.clone();
        let mut next = State { ptrs: Vec::new(), ivs: Vec::new(), accs: Vec::new() };
        for (g, &ptr) in p.groups.iter().zip(&st.ptrs) {
            next.ptrs.push(if ptr == Val::INVALID {
                ptr
            } else {
                let imm = (g.step * lanes as i64) as u64;
                self.push(Ty::Ptr, |dst| Inst::IntBinImm { dst, ty: Ty::I64, op: IntBinOp::Add, lhs: ptr, imm })
            });
        }
        for (i, &(iv, e)) in self.ivs.clone().iter().enumerate() {
            let step = self.iv_step(iv, e, lanes);
            next.ivs.push(self.bin(e, VecBinOp::Add, st.ivs[i], step));
        }
        let more = self.int_imm(IntBinOp::Sub, left, lanes as u64);
        let latch = self.cur;
        let after = new_block(self.f);
        self.f.blocks[latch.index()].term = br_imm(ICmpOp::Ne, more, 0, head, after);

        // The latch's arguments, in the order the phis were made.
        next.accs = accs.iter().map(|a| a[0]).collect();
        self.f.blocks[head.index()].phis[0].args.push((latch, more));
        let vals: Vec<Val> =
            next.ptrs.iter().chain(&next.ivs).chain(&next.accs).copied().filter(|&v| v != Val::INVALID).collect();
        debug_assert_eq!(vals.len() + 1, head_phis);
        for (i, v) in vals.into_iter().enumerate() {
            self.f.blocks[head.index()].phis[i + 1].args.push((latch, v));
        }
        let mut nth = vec![0; p.reds.len()];
        for (i, &(r, _)) in extra.iter().enumerate() {
            nth[r] += 1;
            let v = accs[r][nth[r]];
            self.f.blocks[head.index()].phis[head_phis + i].args.push((latch, v));
        }

        let phis = self.f.blocks[head.index()].phis.iter().map(|p| p.dst);
        self.f.vec_done.extend(phis);

        // Back to one accumulator per reduction.
        self.cur = after;
        for (r, red) in p.reds.iter().enumerate() {
            let op = match red.kind {
                RedKind::Int(op) => op,
                RedKind::Ordered(_) => continue,
                _ => VecBinOp::Or,
            };
            let mut v = std::mem::take(&mut accs[r]);
            while v.len() > 1 {
                v = v.chunks(2).map(|c| if c.len() == 2 { self.bin(red.elem, op, c[0], c[1]) } else { c[0] }).collect();
            }
            next.accs[r] = v[0];
        }
        (next, after)
    }

    /// All loads and stores of a round, in program order.
    fn accesses(&mut self) {
        for i in 0..self.p.accesses.len() {
            let a = &self.p.accesses[i];
            if let Some(b) = a.bundle {
                let bundle = &self.p.bundles[b as usize];
                match bundle.store {
                    _ if bundle.at != i as u32 => {}
                    true => self.store_bundle(bundle),
                    false => self.load_bundle(b, bundle),
                }
            } else if a.used && a.store {
                self.store(a);
            } else if a.used && a.stride != Stride::Same {
                self.load(a, i as u32);
            }
        }
    }

    /// One round for the last `vf` iterations, after `s`; the last `left` of them, 1 to `vf - 1`, are not done yet.
    /// Leaves from [`Gen::cur`]. Returns the accumulators.
    fn tail(&mut self, vf: u32, left: Val, s: &State) -> Vec<Val> {
        self.lanes = vf;
        self.memo.clear();
        self.raw.clear();
        self.mixed.clear();
        // Everything moves back by the iterations that are done twice.
        let vfs = self.push(Ty::I64, |dst| Inst::Const { dst, ty: Ty::I64, val: vf as u64 });
        let back = self.push(Ty::I64, |dst| Inst::IntBin { dst, ty: Ty::I64, op: IntBinOp::Sub, lhs: vfs, rhs: left });
        self.st = s.clone();
        for (g, i) in self.p.groups.iter().zip(0..) {
            if s.ptrs[i] != Val::INVALID {
                let by = self.int_imm(IntBinOp::Mul, back, g.step as u64);
                let lhs = s.ptrs[i];
                self.st.ptrs[i] =
                    self.push(Ty::Ptr, |dst| Inst::IntBin { dst, ty: Ty::I64, op: IntBinOp::Sub, lhs, rhs: by });
            }
        }
        for (i, &(iv, e)) in self.ivs.clone().iter().enumerate() {
            let zero = self.push(e.scalar_ty(), |dst| Inst::Const { dst, ty: e.scalar_ty(), val: 0 });
            let rec = self.p.ivs[iv as usize];
            let by = self.advance(zero, &Rec { step: rec.step.trunc(e.bits()), ..rec }, back);
            let by = self.splat(e, by);
            self.st.ivs[i] = self.bin(e, VecBinOp::Sub, s.ivs[i], by);
        }
        let e = self.active_elem;
        let lane = self.lanes_const(e, |i| i);
        let ty = e.scalar_ty();
        let first = match ty {
            Ty::I64 => back,
            _ => self.push(ty, |dst| Inst::Trunc { dst, dst_ty: ty, src_ty: Ty::I64, src: back }),
        };
        let first = self.splat(e, first);
        // Lane numbers are small, so a signed comparison does.
        let done = self.bin(e, VecBinOp::CmGtS, first, lane);
        self.active = Some(self.un(e, VecUnOp::Not, done));

        self.accesses();
        let mut accs = self.st.accs.clone();
        for (r, red) in self.p.reds.iter().enumerate() {
            let op = match red.kind {
                RedKind::Int(op) => op,
                _ => VecBinOp::Or,
            };
            for (v, minus) in self.collect(red) {
                accs[r] = self.bin(red.elem, if minus { VecBinOp::Sub } else { op }, accs[r], v);
            }
        }
        self.active = None;
        accs
    }

    /// In the tail, the mask of the lanes to do, as part `k` for lanes of `e`.
    fn active(&mut self, e: VecElem, k: u32) -> Option<Val> {
        let m = self.active?;
        Some(self.resize_mask(self.active_elem, e.to_int(), k, &mut |_, _| m))
    }

    /// `m` without the lanes that are done.
    fn only_active(&mut self, m: Val, e: VecElem, k: u32) -> Val {
        match self.active(e, k) {
            Some(a) => self.bin(e.to_int(), VecBinOp::And, m, a),
            None => m,
        }
    }

    fn phi(&mut self, b: BlockId, from: BlockId, v: Val) -> Val {
        let ty = self.f.val_ty(v);
        let dst = self.f.new_val(ty);
        self.f.blocks[b.index()].phis.push(Phi { dst, ty, args: vec![(from, v)] });
        dst
    }

    fn cost(&self, blocks: &[BlockId]) -> Cost {
        let mut c = Cost { weight: 0.0, ops: 0 };
        for b in blocks.iter().filter(|b| !self.f.blocks[b.index()].is_cold) {
            for i in &self.f.blocks[b.index()].insts {
                let (w, vector) = match i {
                    Inst::VecBin { op: VecBinOp::FDiv, .. } | Inst::VecUn { op: VecUnOp::FSqrt, .. } => (8.0, true),
                    Inst::VecAnyTrue { .. } | Inst::VecReduce { .. } => (3.0, true),
                    Inst::VecUn { .. }
                    | Inst::VecBin { .. }
                    | Inst::VecBsl { .. }
                    | Inst::VecExtract { .. }
                    | Inst::VecInsert { .. }
                    | Inst::VecSplat { .. }
                    | Inst::VecExt { .. }
                    | Inst::VecTbl { .. }
                    | Inst::VecLoad { .. }
                    | Inst::VecStore { .. } => (1.3, true),
                    _ => (0.7, false),
                };
                c.weight += w;
                c.ops += vector as u32;
            }
        }
        c
    }

    /// About how many vector registers one vector of the narrowest lanes keeps busy.
    fn pressure(&self, seen: &[bool]) -> u32 {
        let widest = |e: VecElem| self.parts(e).max(1);
        let loads = self.p.accesses.iter().filter(|a| a.used && !a.store).map(|a| widest(a.elem)).sum::<u32>();
        let accs = self.p.reds.len() as u32;
        let wide = self.p.graph.nodes.iter().zip(seen).filter(|n| *n.1).filter_map(|n| elem_of(*n.0)).map(widest);
        (loads + accs).max(wide.max().unwrap_or(1))
    }

    // ── Memory ──

    /// Vectors that hold `self.lanes` lanes of `e`.
    fn parts(&self, e: VecElem) -> u32 {
        self.lanes * e.bits() / 128
    }

    /// The offset from the group's address of part `k` of an access to consecutive elements.
    fn offset(&self, a: &Access, k: u32) -> i32 {
        let size = a.elem.bits() as i64 / 8;
        (match a.stride {
            Stride::Next(true) => a.off - (k as i64 + 1) * 16 + size,
            _ => a.off + k as i64 * 16,
        }) as i32
    }

    fn vload(&mut self, a: &Access, k: u32) -> Val {
        let (ptr, off) = (self.st.ptrs[a.group as usize], self.offset(a, k));
        let v = self.push(Ty::V128, |dst| Inst::VecLoad { dst, ptr, off });
        if a.stride == Stride::Next(true) { self.un(a.elem, VecUnOp::Reverse, v) } else { v }
    }

    fn load(&mut self, a: &Access, acc: u32) {
        for k in 0..self.parts(a.elem) {
            let v = self.vload(a, k);
            self.keep_load(a.elem, acc, k, v);
        }
    }

    fn load_bundle(&mut self, id: u32, b: &Bundle) {
        let ptr = self.st.ptrs[b.group as usize];
        for r in 0..b.n * self.parts(b.elem) {
            let off = (b.off + r as i64 * 16) as i32;
            let v = self.push(Ty::V128, |dst| Inst::VecLoad { dst, ptr, off });
            self.raw.insert((id, r), v);
        }
    }

    /// Part `k` of element `at` of a loaded bundle.
    fn unweave(&mut self, bundle: u32, at: u32, k: u32) -> Val {
        let b = &self.p.bundles[bundle as usize];
        let mut v: Vec<Val> = (0..b.n).map(|j| self.raw[&(bundle, k * b.n + j)]).collect();
        if b.n == 3 {
            let lanes = b.elem.lanes() as u32;
            // Lane `i` is lane `3 * i + at` of the three vectors.
            let pick = |j: u32| move |i: u32| Some(3 * i + at).filter(|l| l / lanes == j).map(|l| l % lanes);
            return self.pick3(b.elem, &v, pick);
        }
        let mut at = at;
        while v.len() > 1 {
            let op = if at & 1 == 0 { VecBinOp::UnzipEven } else { VecBinOp::UnzipOdd };
            v = v.chunks(2).map(|c| self.mix(b.elem, op, c[0], c[1])).collect();
            at >>= 1;
        }
        v[0]
    }

    /// A vector whose lane `i` is lane `pick(j)(i)` of `v[j]`, for the one `j` that has it.
    fn pick3<P: Fn(u32) -> Option<u32>>(&mut self, e: VecElem, v: &[Val], pick: impl Fn(u32) -> P) -> Val {
        self.need(VecOp::Tbl, VecElem::I8);
        let size = e.bits() / 8;
        let mut out = None;
        for (j, &table) in v.iter().enumerate() {
            let p = pick(j as u32);
            let byte = |b: u64| p(b as u32 / size).map_or(0xFF, |l| (l * size + b as u32 % size) as u64);
            let idx = self.lanes_const(VecElem::I8, byte);
            let x = self.push(Ty::V128, |dst| Inst::VecTbl { dst, table, idx });
            out = Some(out.map_or(x, |o| self.bin(VecElem::I8, VecBinOp::Or, o, x)));
        }
        out.expect("three vectors")
    }

    fn mix(&mut self, e: VecElem, op: VecBinOp, a: Val, b: Val) -> Val {
        if let Some(&v) = self.mixed.get(&(op, e, a, b)) {
            return v;
        }
        let v = self.bin(e, op, a, b);
        self.mixed.insert((op, e, a, b), v);
        v
    }

    fn store_bundle(&mut self, b: &Bundle) {
        let parts = self.parts(b.elem);
        let mut out = Vec::new();
        for r in 0..b.n * parts {
            match b.row {
                Some(row) => out.push(self.value(row, r)),
                None if r % b.n == 0 => {
                    let ids = b.stores.map(|s| self.p.accesses[s as usize].value);
                    let v: Vec<Val> =
                        ids[..b.n as usize].iter().map(|i| self.value(i.expect("a store"), r / b.n)).collect();
                    out.extend(self.weave(b.elem, &v));
                }
                None => {}
            }
        }
        let ptr = self.st.ptrs[b.group as usize];
        for (r, val) in out.into_iter().enumerate() {
            self.out(Inst::VecStore { ptr, off: (b.off + r as i64 * 16) as i32, val });
        }
    }

    /// The lanes of `v[0]`, `v[1]`, .. in turns.
    fn weave(&mut self, e: VecElem, v: &[Val]) -> Vec<Val> {
        let mut zip = |a, b| [self.bin(e, VecBinOp::ZipLo, a, b), self.bin(e, VecBinOp::ZipHi, a, b)];
        match *v {
            [a, b] => zip(a, b).to_vec(),
            [a, b, c, d] => {
                let (x, y) = (zip(a, c), zip(b, d));
                [zip(x[0], y[0]), zip(x[1], y[1])].concat()
            }
            _ => {
                let lanes = e.lanes() as u32;
                // Lane `i` of vector `r` is lane `l / 3` of `v[l % 3]`, with `l` its place in all three.
                (0..3)
                    .map(|r| {
                        let pick = |j: u32| move |i: u32| Some(r * lanes + i).filter(|l| l % 3 == j).map(|l| l / 3);
                        self.pick3(e, v, pick)
                    })
                    .collect()
            }
        }
    }

    fn keep_load(&mut self, elem: VecElem, acc: u32, k: u32, v: Val) {
        if let Some(n) = self.p.graph.nodes.iter().position(|n| *n == Node::Load { elem, acc }) {
            self.memo.insert((n as Id, elem, k), v);
        }
    }

    fn store(&mut self, a: &Access) {
        let value = a.value.expect("a store has a value");
        let parts = self.parts(a.elem);
        let mut vals: Vec<Val> = (0..parts).map(|k| self.value(value, k)).collect();
        let always = self.p.graph.at(a.mask) == Node::True;
        let mut join = None;
        if !always {
            let mut masks = Vec::new();
            for k in 0..parts {
                let m = self.mask(a.mask, a.elem.to_int(), k);
                masks.push(self.only_active(m, a.elem, k));
            }
            let mut any = masks.clone();
            while any.len() > 1 {
                any = any
                    .chunks(2)
                    .map(|c| if c.len() == 2 { self.bin(VecElem::I8, VecBinOp::Or, c[0], c[1]) } else { c[0] })
                    .collect();
            }
            // Lanes that are not stored get their old value again. Other threads do not write it: the iteration reads or
            // writes it in any case. But the memory may be read-only, unless the iteration writes it in any case.
            if !self.p.stored_anyway(a) {
                self.need(VecOp::AnyTrue, VecElem::I8);
                let any = self.push(Ty::I64, |dst| Inst::VecAnyTrue { dst, vec: any[0] });
                let (then_bb, else_bb) = (new_block(self.f), new_block(self.f));
                self.f.blocks[self.cur.index()].term = br_imm(ICmpOp::Ne, any, 0, then_bb, else_bb);
                self.cur = then_bb;
                self.one_page_or(a, &masks, &vals, else_bb);
                join = Some(else_bb);
            }
            for (k, v) in vals.iter_mut().enumerate() {
                let old = self.vload(a, k as u32);
                *v = self.bsl(masks[k], *v, old);
            }
        } else if self.active.is_some()
            && self.p.accesses.iter().any(|a| a.used && (!a.store || self.p.graph.at(a.mask) != Node::True))
        {
            // What the lanes done before would store now may differ, as their loads see later stores, or it would hide a
            // later store that they do not repeat.
            for (k, v) in vals.iter_mut().enumerate() {
                let old = self.vload(a, k as u32);
                let m = self.active(a.elem, k as u32).expect("in the tail");
                *v = self.bsl(m, *v, old);
            }
        }
        for (k, mut v) in vals.into_iter().enumerate() {
            if a.stride == Stride::Next(true) {
                v = self.un(a.elem, VecUnOp::Reverse, v);
            }
            let (ptr, off) = (self.st.ptrs[a.group as usize], self.offset(a, k as u32));
            self.out(Inst::VecStore { ptr, off, val: v });
        }
        if let Some(join) = join {
            self.f.blocks[self.cur.index()].term = Terminator::Jump(join);
            self.cur = join;
        }
    }

    // ── Instructions ──

    fn need(&mut self, op: VecOp, elem: VecElem) -> bool {
        let ok = supports(self.target, op, elem);
        self.bad |= !ok;
        ok
    }

    fn konst(&mut self, lo: u64, hi: u64) -> Val {
        if let Some(&v) = self.consts.get(&(lo, hi)) {
            return v;
        }
        self.need(VecOp::Const, VecElem::I8);
        let v = self.early(|g| g.push(Ty::V128, |dst| Inst::VecConst { dst, lo, hi }));
        self.consts.insert((lo, hi), v);
        v
    }

    fn lanes_const(&mut self, e: VecElem, lane: impl Fn(u64) -> u64) -> Val {
        let half = e.lanes() as u64 / 2;
        let word = |from: u64| (0..half).fold(0, |w, i| w | (lane(from + i) & lane_mask(e)) << (i * e.bits() as u64));
        self.konst(word(0), word(half))
    }

    fn splat_const(&mut self, e: VecElem, bits: u64) -> Val {
        self.lanes_const(e, |_| bits)
    }

    fn splat(&mut self, elem: VecElem, src: Val) -> Val {
        self.need(VecOp::Lane, elem);
        self.push(Ty::V128, |dst| Inst::VecSplat { dst, elem, src })
    }

    fn bsl(&mut self, mask: Val, tval: Val, fval: Val) -> Val {
        self.push(Ty::V128, |dst| Inst::VecBsl { dst, mask, tval, fval })
    }

    /// `lhs op rhs`, through other operations where the target lacks this one.
    fn bin(&mut self, elem: VecElem, op: VecBinOp, lhs: Val, rhs: Val) -> Val {
        use VecBinOp as B;
        if supports(self.target, VecOp::Bin(op), elem) {
            return self.push(Ty::V128, |dst| Inst::VecBin { dst, elem, op, lhs, rhs });
        }
        let int = !elem.is_float();
        match op {
            B::CmGeS if int => {
                let m = self.bin(elem, B::CmGtS, rhs, lhs);
                self.un(elem, VecUnOp::Not, m)
            }
            B::CmGeU => {
                let m = self.bin(elem, B::CmGtU, rhs, lhs);
                self.un(elem, VecUnOp::Not, m)
            }
            B::CmGtU if supports(self.target, VecOp::Bin(B::CmGtS), elem) => {
                let sign = self.splat_const(elem, 1 << (elem.bits() - 1));
                let (a, b) = (self.bin(elem, B::Xor, lhs, sign), self.bin(elem, B::Xor, rhs, sign));
                self.bin(elem, B::CmGtS, a, b)
            }
            B::MinS | B::MaxS | B::MinU | B::MaxU => {
                let cm = if matches!(op, B::MinS | B::MaxS) { B::CmGtS } else { B::CmGtU };
                let m = self.bin(elem, cm, lhs, rhs);
                if matches!(op, B::MaxS | B::MaxU) { self.bsl(m, lhs, rhs) } else { self.bsl(m, rhs, lhs) }
            }
            B::AbsDiffS | B::AbsDiffU => {
                let cm = if op == B::AbsDiffS { B::CmGtS } else { B::CmGtU };
                let (m, x, y) =
                    (self.bin(elem, cm, lhs, rhs), self.bin(elem, B::Sub, lhs, rhs), self.bin(elem, B::Sub, rhs, lhs));
                self.bsl(m, x, y)
            }
            _ => {
                self.bad = true;
                lhs
            }
        }
    }

    fn un(&mut self, elem: VecElem, op: VecUnOp, src: Val) -> Val {
        if op == VecUnOp::Popcnt && elem != VecElem::I8 {
            // Bits per byte, added up to the width of the lanes.
            let (mut e, mut v) = (VecElem::I8, self.un(VecElem::I8, op, src));
            while e != elem {
                v = self.un(e, VecUnOp::AddPairsWideU, v);
                e = e.widen().expect("narrower than the lanes");
            }
            return v;
        }
        self.need(VecOp::Un(op), elem);
        self.push(Ty::V128, |dst| Inst::VecUn { dst, elem, op, src })
    }

    // ── Nodes ──

    /// Part `k` of the lanes of `n`.
    fn value(&mut self, n: Id, k: u32) -> Val {
        let elem = self.p.graph.elem(n).expect("a value");
        if self.fixed[n as usize] {
            if let Some(&v) = self.inv.get(&(n, elem)) {
                return v;
            }
            let v = self.early(|g| g.value_of(n, elem, 0));
            self.inv.insert((n, elem), v);
            return v;
        }
        if let Some(&v) = self.memo.get(&(n, elem, k)) {
            return v;
        }
        let v = self.value_of(n, elem, k);
        self.memo.insert((n, elem, k), v);
        v
    }

    fn value_of(&mut self, n: Id, elem: VecElem, k: u32) -> Val {
        use VecBinOp as B;
        use VecUnOp as U;
        match self.p.graph.at(n) {
            Node::Splat { val, .. } => {
                let (ty, own) = (elem.scalar_ty(), self.f.val_ty(val));
                let val = if own.bits() > ty.bits() {
                    self.push(ty, |dst| Inst::Trunc { dst, dst_ty: ty, src_ty: own, src: val })
                } else {
                    val
                };
                self.splat(elem, val)
            }
            Node::Const { bits, .. } => self.splat_const(elem, bits),
            Node::Iv { iv, .. } => {
                let i = self.ivs.iter().position(|x| *x == (iv, elem)).expect("found before");
                let v = self.st.ivs[i];
                if k == 0 {
                    return v;
                }
                let by = self.iv_step(iv, elem, k * elem.lanes() as u32);
                self.bin(elem, B::Add, v, by)
            }
            Node::Raw { bundle, .. } => self.raw[&(bundle, k)],
            Node::Cycle { n, vals, .. } => {
                let first = k as u64 * elem.lanes() as u64;
                self.lanes_const(elem, |i| vals[((first + i) % n as u64) as usize])
            }
            Node::Load { acc, .. } => {
                // The other loads were done in their place, but for taking bundles apart.
                let a = &self.p.accesses[acc as usize];
                if let Some(b) = a.bundle {
                    return self.unweave(b, element(self.p, a), k);
                }
                let l = a.start;
                let (ptr, ty) = (self.lin(&l, Ty::Ptr), elem.scalar_ty());
                let v = self.push(ty, |dst| Inst::Load { dst, ty, ptr, off: 0 });
                self.splat(elem, v)
            }
            Node::Un { op, a, .. } => {
                let a = self.value(a, k);
                self.un(elem, op, a)
            }
            Node::Bin { op: B::Mul, a, b, .. } if self.widening(elem, a, b).is_some() => {
                let (half, signed, x, y) = self.widening(elem, a, b).unwrap();
                let (x, y) = (self.factor(x, half, k / 2), self.factor(y, half, k / 2));
                let op = match (signed, k & 1) {
                    (true, 0) => B::MulWideLoS,
                    (true, _) => B::MulWideHiS,
                    (false, 0) => B::MulWideLoU,
                    (false, _) => B::MulWideHiU,
                };
                self.bin(half, op, x, y)
            }
            Node::Bin { op, a, b, .. } => {
                let (a, b) = (self.value(a, k), self.value(b, k));
                self.bin(elem, op, a, b)
            }
            Node::Conv { from, to, op, a } => match op {
                Conv::ZExt | Conv::SExt | Conv::FExt => {
                    let a = self.value(a, k / 2);
                    let op = match (op, k & 1) {
                        (Conv::ZExt, 0) => U::ExtLoU,
                        (Conv::ZExt, _) => U::ExtHiU,
                        (Conv::SExt, 0) => U::ExtLoS,
                        (Conv::SExt, _) => U::ExtHiS,
                        (_, 0) => U::FExtLo,
                        _ => U::FExtHi,
                    };
                    self.un(from, op, a)
                }
                // The upper halves.
                Conv::Trunc if let Some(a) = self.upper(from, a) => {
                    let (x, y) = (self.value(a, 2 * k), self.value(a, 2 * k + 1));
                    self.bin(to, B::UnzipOdd, x, y)
                }
                Conv::Trunc | Conv::FNarrow => {
                    let (x, y) = (self.value(a, 2 * k), self.value(a, 2 * k + 1));
                    match op {
                        Conv::Trunc => self.bin(to, B::UnzipEven, x, y),
                        _ => self.bin(from, B::FNarrow, x, y),
                    }
                }
                Conv::Bits => self.value(a, k),
                Conv::IntToFltS | Conv::IntToFltU => {
                    let a = self.value(a, k);
                    self.un(from, if op == Conv::IntToFltS { U::IntToFltS } else { U::IntToFltU }, a)
                }
                Conv::FltToIntS | Conv::FltToIntU => {
                    let a = self.value(a, k);
                    self.un(from, if op == Conv::FltToIntS { U::FltToIntS } else { U::FltToIntU }, a)
                }
            },
            Node::Select { mask, t, f, .. } => {
                let m = self.mask(mask, elem.to_int(), k);
                let int = elem.to_int();
                let ones = lane_mask(elem);
                match (self.p.graph.as_konst(t), self.p.graph.as_konst(f)) {
                    (Some(x), Some(0)) if x == ones => m,
                    (Some(0), Some(x)) if x == ones => self.un(int, U::Not, m),
                    (Some(1), Some(0)) if !elem.is_float() => self.un(int, U::Neg, m),
                    (_, Some(0)) => {
                        let t = self.value(t, k);
                        self.bin(int, B::And, t, m)
                    }
                    (Some(0), _) => {
                        let (f, m) = (self.value(f, k), self.un(int, U::Not, m));
                        self.bin(int, B::And, f, m)
                    }
                    _ => {
                        let (t, f) = (self.value(t, k), self.value(f, k));
                        self.bsl(m, t, f)
                    }
                }
            }
            Node::Tri { a, b, signed, vals, .. } => {
                let e = self.p.graph.elem(a).expect("a value");
                let int = elem.to_int();
                let gt = if signed { Cmp::Gt } else { Cmp::GtU };
                let (g, l) = (self.compare(e, gt, a, b, int, k), self.compare(e, gt, b, a, int, k));
                if vals == [lane_mask(elem), 0, 1] {
                    return self.bin(int, B::Sub, l, g);
                }
                let v = vals.map(|v| self.splat_const(elem, v));
                let r = self.bsl(l, v[0], v[1]);
                self.bsl(g, v[2], r)
            }
            n => unreachable!("{n:?} is no value"),
        }
    }

    /// `x` for `n = x >> half the width`.
    fn upper(&self, elem: VecElem, n: Id) -> Option<Id> {
        match self.p.graph.at(n) {
            Node::Un { op: VecUnOp::UShrImm(k) | VecUnOp::SShrImm(k), a, .. } if 2 * k as u32 == elem.bits() => Some(a),
            _ => None,
        }
    }

    /// A product of two values that were extended from half the width, or of one and a constant that could have been.
    fn widening(&self, elem: VecElem, a: Id, b: Id) -> Option<(VecElem, bool, Factor, Factor)> {
        let g = &self.p.graph;
        let ext = |n: Id| match g.at(n) {
            Node::Conv { from, op: Conv::ZExt, a, .. } => Some((from, false, a)),
            Node::Conv { from, op: Conv::SExt, a, .. } => Some((from, true, a)),
            _ => None,
        };
        let ((h, signed), x, y) = match (ext(a), ext(b)) {
            (Some((h, s, x)), Some((h2, s2, y))) if (h, s) == (h2, s2) => ((h, s), Factor::Of(x), Factor::Of(y)),
            (Some((h, s, x)), None) => ((h, s), Factor::Of(x), Factor::Const(g.as_konst(b)?)),
            (None, Some((h, s, y))) => ((h, s), Factor::Const(g.as_konst(a)?), Factor::Of(y)),
            _ => return None,
        };
        let fits = |x| match x {
            Factor::Of(_) => true,
            Factor::Const(c) if signed => sext(h, c) as u64 & lane_mask(elem) == c,
            Factor::Const(c) => c <= lane_mask(h),
        };
        let ops = if signed {
            [VecBinOp::MulWideLoS, VecBinOp::MulWideHiS]
        } else {
            [VecBinOp::MulWideLoU, VecBinOp::MulWideHiU]
        };
        let has = ops.iter().all(|&op| supports(self.target, VecOp::Bin(op), h));
        (h.widen() == Some(elem) && has && fits(x) && fits(y)).then_some((h, signed, x, y))
    }

    fn factor(&mut self, x: Factor, h: VecElem, k: u32) -> Val {
        match x {
            Factor::Of(n) => self.value(n, k),
            Factor::Const(c) => self.splat_const(h, c & lane_mask(h)),
        }
    }

    /// Part `k` of the mask `n`, for lanes as wide as `e`: all bits set where it holds.
    fn mask(&mut self, n: Id, e: VecElem, k: u32) -> Val {
        if self.fixed[n as usize] {
            if let Some(&v) = self.inv.get(&(n, e)) {
                return v;
            }
            let v = self.early(|g| g.mask_of(n, e, 0));
            self.inv.insert((n, e), v);
            return v;
        }
        if let Some(&v) = self.memo.get(&(n, e, k)) {
            return v;
        }
        let v = self.mask_of(n, e, k);
        self.memo.insert((n, e, k), v);
        v
    }

    fn mask_of(&mut self, n: Id, e: VecElem, k: u32) -> Val {
        match self.p.graph.at(n) {
            Node::True => return self.konst(u64::MAX, u64::MAX),
            Node::False => return self.konst(0, 0),
            _ => {}
        }
        let own = self.p.graph.elem(n).expect("not a constant");
        if own.bits() != e.bits() {
            return self.resize_mask(own, e, k, &mut |g, k| g.mask(n, own, k));
        }
        match self.p.graph.at(n) {
            Node::Cmp { elem, op, a, b } => self.compare(elem, op, a, b, e, k),
            Node::And(a, b) => {
                let (a, b) = (self.mask(a, e, k), self.mask(b, e, k));
                self.bin(e, VecBinOp::And, a, b)
            }
            Node::Or(a, b) => {
                let (a, b) = (self.mask(a, e, k), self.mask(b, e, k));
                self.bin(e, VecBinOp::Or, a, b)
            }
            Node::Not(a) => {
                let a = self.mask(a, e, k);
                self.un(e, VecUnOp::Not, a)
            }
            n => unreachable!("{n:?} is no mask"),
        }
    }

    fn compare(&mut self, elem: VecElem, op: Cmp, a: Id, b: Id, e: VecElem, k: u32) -> Val {
        if elem.bits() != e.bits() {
            return self.resize_mask(elem.to_int(), e, k, &mut |g, k| g.compare(elem, op, a, b, elem.to_int(), k));
        }
        let op = match op {
            Cmp::Eq => VecBinOp::CmEq,
            Cmp::Gt => VecBinOp::CmGtS,
            Cmp::Ge => VecBinOp::CmGeS,
            Cmp::GtU => VecBinOp::CmGtU,
            Cmp::GeU => VecBinOp::CmGeU,
        };
        let (a, b) = (self.value(a, k), self.value(b, k));
        self.bin(elem, op, a, b)
    }

    /// Part `k` for lanes of `to` of a mask that `get` gives in parts for lanes of `from`.
    fn resize_mask(&mut self, from: VecElem, to: VecElem, k: u32, get: &mut dyn FnMut(&mut Self, u32) -> Val) -> Val {
        if from.bits() == to.bits() {
            return get(self, k);
        }
        if from.bits() < to.bits() {
            let half = halved(to);
            let m = self.resize_mask(from, half, k / 2, get);
            self.un(half, if k & 1 == 0 { VecUnOp::ExtLoS } else { VecUnOp::ExtHiS }, m)
        } else {
            let twice = to.widen().expect("a wider type exists");
            let (a, b) = (self.resize_mask(from, twice, 2 * k, get), self.resize_mask(from, twice, 2 * k + 1, get));
            self.bin(to, VecBinOp::UnzipEven, a, b)
        }
    }

    // ── Reductions ──

    /// What one round adds to the accumulators of `r`: vectors, and whether they are subtracted.
    fn collect(&mut self, r: &Red) -> Vec<(Val, bool)> {
        match r.kind {
            RedKind::Ordered(_) => Vec::new(),
            RedKind::Int(VecBinOp::Add) => self.sums(r),
            RedKind::Int(op) => {
                let parts = self.parts(r.elem);
                let mut out = Vec::new();
                for (n, k) in r.terms.iter().flat_map(|t| (0..parts).map(move |k| (t.0, k))) {
                    let mut v = self.value(n, k);
                    if let Some(m) = self.active(r.elem, k) {
                        let id = self.splat_const(r.elem, identity(r.elem, op));
                        v = self.bsl(m, v, id);
                    }
                    out.push((v, false));
                }
                out
            }
            _ => {
                let mut all: Vec<Val> = Vec::new();
                for &(m, _) in &r.terms {
                    // A constant mask has no lane type, and one part says it all.
                    let (e, parts) = match self.p.graph.elem(m) {
                        Some(e) => (e, self.parts(e)),
                        None => (self.active_elem, 1),
                    };
                    for k in 0..parts {
                        let m = self.mask(m, e, k);
                        all.push(self.only_active(m, e, k));
                    }
                }
                while all.len() > 1 {
                    all = all
                        .chunks(2)
                        .map(|c| if c.len() == 2 { self.bin(VecElem::I8, VecBinOp::Or, c[0], c[1]) } else { c[0] })
                        .collect();
                }
                vec![(all[0], false)]
            }
        }
    }

    /// Sums of narrow values stay narrow while they fit, then neighbours are added into lanes of twice the width.
    fn sums(&mut self, r: &Red) -> Vec<(Val, bool)> {
        /// Vectors of `elem` lanes with values up to `max` in magnitude.
        struct Pool {
            elem: VecElem,
            signed: bool,
            minus: bool,
            v: Vec<(Val, u64)>,
        }
        let mut pools: Vec<Pool> = Vec::new();
        for &(t, neg) in &r.terms {
            let g = &self.p.graph;
            let (mut n, mut signed) = (t, None);
            let mut found = (n, signed);
            loop {
                let (op, a) = match g.at(n) {
                    Node::Conv { op: op @ (Conv::ZExt | Conv::SExt), a, .. } => (op, a),
                    // The low half has all of a small number (and no sign bit, if that would be extended).
                    Node::Conv { op: Conv::Trunc, to, a, .. }
                        if g.umax(a) <= lane_mask(to) >> (signed == Some(true)) as u32 =>
                    {
                        (Conv::ZExt, a)
                    }
                    _ => break,
                };
                // Once zero-extended, the sign bit of the wider type is clear and either extension is the same.
                let s = op == Conv::SExt;
                if signed == Some(false) && s {
                    break;
                }
                signed = Some(s);
                n = a;
                // Lanes wider than the sum's are of no use, but bits are counted in bytes whatever the lanes are.
                let narrow = g.elem(n).is_some_and(|e| e.bits() <= r.elem.bits());
                if narrow || matches!(g.at(n), Node::Un { op: VecUnOp::Popcnt, .. }) {
                    found = (n, signed);
                }
            }
            let (n, signed) = found;
            let (elem, minus, signed, vals): (_, _, _, Vec<(Val, u64)>) = match g.at(n) {
                // One per lane where the mask is set; a mask is -1 there.
                Node::Select { elem, mask, t, f } if (g.as_konst(t), g.as_konst(f)) == (Some(1), Some(0)) => {
                    let e = g.elem(mask).filter(|e| e.bits() < elem.bits()).unwrap_or(elem.to_int());
                    let mut v = Vec::new();
                    for k in 0..self.parts(e) {
                        let m = self.mask(mask, e, k);
                        v.push((self.only_active(m, e, k), 1));
                    }
                    (e, !neg, true, v)
                }
                // The bytes' counts are as good as the lanes'.
                Node::Un { elem, op: VecUnOp::Popcnt, a } => {
                    let mut v = Vec::new();
                    for k in 0..self.parts(elem) {
                        let x = self.value(a, k);
                        let x = self.only_active(x, elem, k);
                        v.push((self.un(VecElem::I8, VecUnOp::Popcnt, x), 8));
                    }
                    (VecElem::I8, neg, false, v)
                }
                _ => {
                    let e = g.elem(n).expect("a value");
                    let s = signed.unwrap_or(false);
                    let max = if s { 1 << (e.bits() - 1) } else { g.umax(n) };
                    let mut v = Vec::new();
                    for k in 0..self.parts(e) {
                        let x = self.value(n, k);
                        v.push((self.only_active(x, e, k), max));
                    }
                    (e, neg, s, v)
                }
            };
            match pools.iter_mut().find(|p| (p.elem, p.signed, p.minus) == (elem, signed, minus)) {
                Some(p) => p.v.extend(vals),
                None => pools.push(Pool { elem, signed, minus, v: vals }),
            }
        }
        let mut out = Vec::new();
        while let Some(i) = (0..pools.len()).min_by_key(|&i| pools[i].elem.bits()) {
            let Pool { elem, signed, minus, v } = pools.swap_remove(i);
            if elem == r.elem {
                out.extend(v.into_iter().map(|x| (x.0, minus)));
                continue;
            }
            let limit = if signed { lane_mask(elem) >> 1 } else { lane_mask(elem) };
            let mut sums: Vec<(Val, u64)> = Vec::new();
            for (x, max) in v {
                match sums.last_mut() {
                    Some((s, m)) if *m + max <= limit => {
                        *s = self.bin(elem, VecBinOp::Add, *s, x);
                        *m += max;
                    }
                    _ => sums.push((x, max)),
                }
            }
            let op = if signed { VecUnOp::AddPairsWideS } else { VecUnOp::AddPairsWideU };
            let wide = elem.widen().expect("narrower than the sum");
            let v: Vec<(Val, u64)> = sums.into_iter().map(|(x, m)| (self.un(elem, op, x), 2 * m)).collect();
            match pools.iter_mut().find(|p| (p.elem, p.signed, p.minus) == (wide, signed, minus)) {
                Some(p) => p.v.extend(v),
                None => pools.push(Pool { elem: wide, signed, minus, v }),
            }
        }
        out
    }

    /// Adds (or multiplies) all lanes to `acc` one after the other.
    fn in_order(&mut self, r: &Red, op: FltBinOp, mut acc: Val) -> Val {
        let (elem, ty) = (r.elem, r.elem.scalar_ty());
        for k in 0..self.parts(elem) {
            let parts: Vec<Val> = r.terms.iter().rev().map(|t| self.value(t.0, k)).collect();
            for lane in 0..elem.lanes() {
                for &vec in &parts {
                    let x = self.push(ty, |dst| Inst::VecExtract { dst, dst_ty: ty, elem, vec, lane });
                    let lhs = acc;
                    acc = self.push(ty, |dst| Inst::FltBin { dst, ty, op, lhs, rhs: x });
                }
            }
        }
        acc
    }

    /// The scalar result of a reduction: `init` with everything in `acc`.
    fn finish(&mut self, r: &Red, acc: Val, init: Val) -> Val {
        let (elem, ty) = (r.elem, r.elem.scalar_ty());
        let op = match r.kind {
            RedKind::Ordered(_) => return acc,
            RedKind::Int(op) => op,
            kind => {
                self.need(VecOp::AnyTrue, VecElem::I8);
                let any = self.push(Ty::I64, |dst| Inst::VecAnyTrue { dst, vec: acc });
                let set = self.push(Ty::I8, |dst| Inst::ICmpImm { dst, ty: Ty::I64, op: ICmpOp::Ne, lhs: any, imm: 0 });
                let imm = |g: &mut Self, op, imm| g.push(ty, |dst| Inst::IntBinImm { dst, ty, op, lhs: init, imm });
                let (tval, fval) = match kind {
                    RedKind::Any(v) => match self.p.graph.at(v) {
                        Node::Splat { val, .. } => {
                            let own = self.f.val_ty(val);
                            let val = if own == ty {
                                val
                            } else if own.bits() > ty.bits() && own.is_int() && ty.is_int() {
                                self.push(ty, |dst| Inst::Trunc { dst, dst_ty: ty, src_ty: own, src: val })
                            } else if own.bits() == ty.bits() {
                                self.push(ty, |dst| Inst::Bitcast { dst, dst_ty: ty, src: val })
                            } else {
                                self.bad = true;
                                return init;
                            };
                            (val, init)
                        }
                        Node::Const { bits, .. } if !elem.is_float() => {
                            (self.push(ty, |dst| Inst::Const { dst, ty, val: bits }), init)
                        }
                        _ => {
                            self.bad = true;
                            return init;
                        }
                    },
                    RedKind::OrBit => (imm(self, IntBinOp::Or, 1), init),
                    _ => (self.push(ty, |dst| Inst::Const { dst, ty, val: 0 }), imm(self, IntBinOp::And, 1)),
                };
                return self.push(ty, |dst| Inst::Select { dst, ty, cond: set, tval, fval });
            }
        };
        let red = match op {
            VecBinOp::MinS => Some(VecRedOp::MinS),
            VecBinOp::MaxS => Some(VecRedOp::MaxS),
            VecBinOp::MinU => Some(VecRedOp::MinU),
            VecBinOp::MaxU => Some(VecRedOp::MaxU),
            _ => None,
        };
        let x = if op == VecBinOp::Add && supports(self.target, VecOp::ReduceAdd, elem) {
            self.push(ty, |dst| Inst::VecReduceAdd { dst, dst_ty: ty, elem, vec: acc })
        } else if let Some(op) = red.filter(|&r| supports(self.target, VecOp::Reduce(r), elem)) {
            self.push(ty, |dst| Inst::VecReduce { dst, elem, op, vec: acc })
        } else {
            // Halves together, then quarters, ...
            let mut v = acc;
            let mut bytes = 8;
            while bytes >= elem.bits() as u8 / 8 {
                self.need(VecOp::Ext, elem);
                let w = self.push(Ty::V128, |dst| Inst::VecExt { dst, lo: v, hi: v, amt: bytes });
                v = self.bin(elem, op, v, w);
                bytes /= 2;
            }
            self.need(VecOp::Lane, elem);
            self.push(ty, |dst| Inst::VecExtract { dst, dst_ty: ty, elem, vec: v, lane: 0 })
        };
        self.scalar(op, ty, init, x)
    }

    fn scalar(&mut self, op: VecBinOp, ty: Ty, lhs: Val, rhs: Val) -> Val {
        let cmp = match op {
            VecBinOp::MinS => ICmpOp::SLt,
            VecBinOp::MaxS => ICmpOp::SGt,
            VecBinOp::MinU => ICmpOp::ULt,
            VecBinOp::MaxU => ICmpOp::UGt,
            _ => {
                let op = match op {
                    VecBinOp::Add => IntBinOp::Add,
                    VecBinOp::Mul => IntBinOp::Mul,
                    VecBinOp::And => IntBinOp::And,
                    VecBinOp::Or => IntBinOp::Or,
                    _ => IntBinOp::Xor,
                };
                return self.push(ty, |dst| Inst::IntBin { dst, ty, op, lhs, rhs });
            }
        };
        let c = self.push(Ty::I8, |dst| Inst::ICmp { dst, ty, op: cmp, lhs, rhs });
        self.push(ty, |dst| Inst::Select { dst, ty, cond: c, tval: lhs, fval: rhs })
    }
}

fn int_of(bits: u32) -> VecElem {
    match bits {
        8 => VecElem::I8,
        16 => VecElem::I16,
        32 => VecElem::I32,
        _ => VecElem::I64,
    }
}

fn halved(e: VecElem) -> VecElem {
    match e {
        VecElem::I64 => VecElem::I32,
        VecElem::I32 => VecElem::I16,
        _ => VecElem::I8,
    }
}
