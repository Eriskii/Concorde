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
    /// 1-based scalar iteration counter for paired `ArgExt`/`ArgIdx` reductions (`Val::INVALID` when unused).
    iter_k: Val,
}

/// Working lane type for `ArgExt`: `I32`/`F32`/`I64`/`F64` (1:1 lane width with `k_elem` = `I32` or `I64`).
fn argext_work_elem(e: VecElem) -> VecElem {
    if e.bits() < 32 { VecElem::I32 } else { e }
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
    /// Hoisted target vectors for `bundle_eq_mask`, keyed by `(bundle, inv_ids)` (`None` = all-zero target half, skip Xor!).
    bundle_tgts: FxMap<(u32, [Option<Id>; 4]), Vec<Option<Val>>>,
    /// Recurrences needed as vectors.
    ivs: Vec<(u32, VecElem)>,
    /// Lanes of the loop being generated.
    lanes: u32,
    st: State,
    /// In the tail: the first lane that is still to do, as a mask of `active_elem` lanes.
    active: Option<Val>,
    active_elem: VecElem,
    /// The block that receives all edges from outside the loop.
    entry: BlockId,
    /// Header phi entry values available in `entry` (merged by phis when `outside.len() > 1`).
    entry_vals: Vec<(Val, Val)>,
    /// True when all non-invariant accesses are reverse-stride loads feeding purely commutative/associative reductions
    /// (no stores, no IVs, no ordered FP reductions), so `vload` skips `VecUnOp::Reverse` completely!
    unordered_rev: bool,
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
    g.init_entry_vals(&outside);
    let (n, total) = g.iterations();
    let first = new_block(g.f);
    g.first = first;
    g.find_fixed(&seen);
    g.unordered_rev = p.search.is_none()
        && g.ivs.is_empty()
        && p.bundles.is_empty()
        && !p.reds.is_empty()
        && p.reds
            .iter()
            .all(|r| !matches!(r.kind, RedKind::Ordered(_) | RedKind::ArgExt { .. } | RedKind::ArgIdx { .. }))
        && p.accesses.iter().any(|a| a.used && a.stride == Stride::Next(true))
        && p.accesses
            .iter()
            .filter(|a| a.used)
            .all(|a| !a.store && matches!(a.stride, Stride::Next(true) | Stride::Same));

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
    let pressure = g.pressure(&seen).min(g.live_pressure(&round));
    let uf = match force {
        Some(uf) => uf.min(p.max_lanes / vf),
        None => decide(p, target, cost, vf, known, pressure)?,
    };
    let vl = vf * uf;

    // The second loop leaves to the tail, or to the end. Pure read-only idempotent reductions (`Min`/`Max`/`And`/
    // `Or`/`Any`/`OrBit`/`AndBit`) can re-read the final `vf` elements (`end - vf..end`) with zero lane masking for
    // any `vf >= 2`, eliminating the scalar epilogue completely!
    let idempotent = can_idempotent_tail(p);
    let tail = idempotent || ((vf >= 8 || force.is_some()) && can_tail(p, &seen, target, int_of(128 / vf)));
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
        let accs = g.tail(vf, left, &done_st, idempotent);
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
    let inits: Vec<Val> = p.reds.iter().map(|r| g.entry_value(r.phi)).collect();
    let results: Vec<Val> = g.finish_all(&done_st.accs, &inits);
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
    // Guard 1-based `k` counter in `ArgExt` against overflow (`u32::MAX` for 8/16/32-bit, `u64::MAX` for 64-bit).
    let max_argext_n = p
        .reds
        .iter()
        .filter_map(|r| match r.kind {
            RedKind::ArgExt { .. } => {
                Some(if argext_work_elem(r.elem).bits() == 32 { u32::MAX as u64 } else { u64::MAX })
            }
            _ => None,
        })
        .min();
    if !p.checks.is_empty() || max_argext_n.is_some() {
        next = new_block(g.f);
        g.cur = next;
        let mut all_ok: Option<Val> = None;
        if let Some(lim) = max_argext_n {
            all_ok = Some(g.push(Ty::I8, |dst| Inst::ICmpImm { dst, ty: Ty::I64, op: ICmpOp::ULt, lhs: n, imm: lim }));
        }
        for c in &p.checks {
            let ok = g.check(c, vf, vl, n);
            all_ok = Some(match all_ok {
                None => ok,
                Some(prev) => {
                    g.push(Ty::I8, |dst| Inst::IntBin { dst, ty: Ty::I8, op: IntBinOp::And, lhs: prev, rhs: ok })
                }
            });
        }
        bail.push(next);
        g.f.blocks[next.index()].term = Terminator::BrIf { cond: all_ok.unwrap(), then_bb: first, else_bb: resume };
    }
    g.f.blocks[entry.index()].term = br_imm(ICmpOp::ULt, n, vf as u64, resume, next);

    // ── The scalar loop goes on from there ──
    g.cur = end;
    let mut phis = Vec::new();
    let header_phis = g.f.blocks[p.header.index()].phis.clone();
    for h in &header_phis {
        let init = g.entry_value(h.dst);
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
/// Whether the tail can simply re-read the final `vf` elements (`end - vf..end`) with zero lane masking:
/// true for pure read-only loops whose reductions are all idempotent (`Min`/`Max`/`And`/`Or`/`Any`/`OrBit`/`AndBit`).
fn can_idempotent_tail(p: &Plan) -> bool {
    !p.reds.is_empty()
        && p.accesses.iter().all(|a| !a.used || !a.store)
        && p.reds.iter().all(|r| {
            r.terms.iter().all(|t| !t.1)
                && matches!(
                    r.kind,
                    RedKind::Int(
                        VecBinOp::MinS
                            | VecBinOp::MaxS
                            | VecBinOp::MinU
                            | VecBinOp::MaxU
                            | VecBinOp::And
                            | VecBinOp::Or
                    ) | RedKind::Any(_)
                        | RedKind::OrBit
                        | RedKind::AndBit
                )
        })
}

fn can_tail(p: &Plan, seen: &[bool], target: OptTarget, e: VecElem) -> bool {
    let mut widest =
        p.graph.nodes.iter().zip(seen).filter(|n| *n.1).filter_map(|n| elem_of(*n.0)).map(|e| e.bits()).max();
    if p.reds.iter().any(|r| matches!(r.kind, RedKind::ArgExt { .. })) {
        widest = widest.max(Some(32));
    }
    let has = |op, e| supports(target, op, e);
    let has_const = has(VecOp::Const, e) || has(VecOp::Lane, VecElem::I64);
    let mut ok = has_const && has(VecOp::Bin(VecBinOp::CmGtS), e) && has(VecOp::Un(VecUnOp::Not), e);
    let mut e = e;
    while Some(e.bits()) < widest {
        ok &=
            (has(VecOp::Un(VecUnOp::ExtLoS), e) && has(VecOp::Un(VecUnOp::ExtHiS), e)) || has(VecOp::Tbl, VecElem::I8);
        e = e.widen().expect("a wider type exists");
    }
    ok && !p.reds.iter().any(|r| matches!(r.kind, RedKind::Ordered(_)))
        && !p.bundles.iter().any(|b| b.store)
        && !p.accesses.iter().any(|a| a.used && a.store && a.stride == Stride::Gather)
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
    let only = outside.len() == 1
        && matches!(f.blocks[outside[0].index()].term, Terminator::Jump(_))
        && !f.blocks[outside[0].index()].insts.iter().any(|i| matches!(i, Inst::Call(c) if c.lpad.is_some()));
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
    let has_red = !p.reds.is_empty();
    let mut uf = match c.ops {
        0..=6 if arm && pressure * 8 <= 24 => 8,
        0..=6 => 4,
        7..=12 if (c.ops == 7 && vf >= 8 || c.ops <= 8 && vf >= 16) && has_red && arm && pressure * 8 <= 24 => 8,
        7..=12 if has_red && (arm || c.ops <= 8) => 4,
        7..=16 if has_red && !arm && vf >= 8 && pressure * 4 <= 14 => 4,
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
            bundle_tgts: FxMap::default(),
            ivs: Vec::new(),
            lanes: vf,
            st: State { ptrs: Vec::new(), ivs: Vec::new(), accs: Vec::new(), iter_k: Val::INVALID },
            active: None,
            active_elem: int_of(128 / vf),
            entry,
            entry_vals: Vec::new(),
            unordered_rev: false,
            bad: false,
        }
    }

    fn init_entry_vals(&mut self, outside: &[BlockId]) {
        let phis = self.f.blocks[self.p.header.index()].phis.clone();
        for h in &phis {
            let args: Vec<(BlockId, Val)> = h.args.iter().copied().filter(|a| outside.contains(&a.0)).collect();
            let first = args[0].1;
            let val = if args.iter().all(|a| a.1 == first) {
                first
            } else {
                let dst = self.f.new_val(h.ty);
                self.f.blocks[self.entry.index()].phis.push(Phi { dst, ty: h.ty, args });
                dst
            };
            self.entry_vals.push((h.dst, val));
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

    fn entry_value(&self, phi: Val) -> Val {
        self.entry_vals.iter().find(|&&(p, _)| p == phi).expect("a header phi").1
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

    fn check(&mut self, c: &Check, vf: u32, lanes: u32, n: Val) -> Val {
        let icmp = |g: &mut Self, op, lhs, rhs| g.push(Ty::I8, |dst| Inst::ICmp { dst, ty: Ty::I64, op, lhs, rhs });
        match *c {
            Check::Distance { dist, step, first, second } => {
                let (lo, hi) = clashing(lanes, step, first, second);
                let d = dist.sub(&Lin::konst_of(64, lo as u64)).expect("no new terms");
                let d = self.lin(&d, Ty::I64);
                // When `n < lanes` (the `main` `vl`-lane loop is skipped and only `vf`-lane `second` runs!) and
                // `step > 0` (`lo` is identical for `vf` and `lanes`), tighten the forbidden clash span to `vf` lanes
                // so adjacent slices with `vf <= n < vl` (e.g. `dst = src + 32, n = 24`) still vectorize!
                if lanes > vf && step > 0 {
                    let (lo_vf, hi_vf) = clashing(vf, step, first, second);
                    debug_assert_eq!(lo_vf, lo);
                    let small = self.push(Ty::I8, |dst| Inst::ICmpImm {
                        dst,
                        ty: Ty::I64,
                        op: ICmpOp::ULt,
                        lhs: n,
                        imm: lanes as u64,
                    });
                    let span_vf =
                        self.push(Ty::I64, |dst| Inst::Const { dst, ty: Ty::I64, val: (hi_vf - lo_vf) as u64 });
                    let span_vl = self.push(Ty::I64, |dst| Inst::Const { dst, ty: Ty::I64, val: (hi - lo) as u64 });
                    let lim = self.push(Ty::I64, |dst| Inst::Select {
                        dst,
                        ty: Ty::I64,
                        cond: small,
                        tval: span_vf,
                        fval: span_vl,
                    });
                    return icmp(self, ICmpOp::UGt, d, lim);
                }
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
                    if let Some(sl) = gr.step_lin {
                        let s_val = self.lin(&sl, Ty::I64);
                        let last = self.int_imm(IntBinOp::Sub, n, 1);
                        let span = self.push(Ty::I64, |dst| Inst::IntBin {
                            dst,
                            ty: Ty::I64,
                            op: IntBinOp::Mul,
                            lhs: last,
                            rhs: s_val,
                        });
                        let neg = self.push(Ty::I8, |dst| Inst::ICmpImm {
                            dst,
                            ty: Ty::I64,
                            op: ICmpOp::SLt,
                            lhs: s_val,
                            imm: 0,
                        });
                        let from_neg = self.push(Ty::I64, |dst| Inst::IntBin {
                            dst,
                            ty: Ty::I64,
                            op: IntBinOp::Add,
                            lhs: from,
                            rhs: span,
                        });
                        let to_pos = self.push(Ty::I64, |dst| Inst::IntBin {
                            dst,
                            ty: Ty::I64,
                            op: IntBinOp::Add,
                            lhs: to,
                            rhs: span,
                        });
                        from = self.push(Ty::I64, |dst| Inst::Select {
                            dst,
                            ty: Ty::I64,
                            cond: neg,
                            tval: from_neg,
                            fval: from,
                        });
                        to = self.push(Ty::I64, |dst| Inst::Select {
                            dst,
                            ty: Ty::I64,
                            cond: neg,
                            tval: to,
                            fval: to_pos,
                        });
                    } else if gr.step != 0 {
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
            Check::SamePage { group, lo, hi } => {
                const PAGE: u64 = 4096;
                let gr = &self.p.groups[group as usize];
                let l = gr.start.add(&Lin::konst_of(64, lo as u64)).expect("no new terms");
                let at = self.lin(&l, Ty::I64);
                let within = self.int_imm(IntBinOp::And, at, PAGE - 1);
                let span = (hi - lo) as u64;
                self.push(Ty::I8, |dst| Inst::ICmpImm {
                    dst,
                    ty: Ty::I64,
                    op: ICmpOp::ULe,
                    lhs: within,
                    imm: PAGE - span,
                })
            }
            Check::MinStride { group, min_bytes } => {
                // `|s| >= min_bytes` iff `(s + min_bytes - 1) >=u (2 * min_bytes - 1)`.
                let sl = self.p.groups[group as usize].step_lin.expect("MinStride has step_lin");
                let s_val = self.lin(&sl, Ty::I64);
                let shifted = self.int_imm(IntBinOp::Add, s_val, (min_bytes - 1) as u64);
                self.push(Ty::I8, |dst| Inst::ICmpImm {
                    dst,
                    ty: Ty::I64,
                    op: ICmpOp::UGe,
                    lhs: shifted,
                    imm: (2 * min_bytes - 1) as u64,
                })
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

    /// Splat initial value of an `ArgExt` reduction into `work_elem` (`I32`/`F32`/`I64`/`F64`), extending narrow ints.
    fn argext_init_splat(&mut self, r: &Red, signed: bool) -> Val {
        let work_elem = argext_work_elem(r.elem);
        let init = self.entry_value(r.phi);
        let v = if work_elem == r.elem {
            init
        } else {
            let src_ty = r.elem.scalar_ty();
            if signed {
                self.push(Ty::I32, |dst| Inst::SExt { dst, dst_ty: Ty::I32, src_ty, src: init })
            } else {
                self.push(Ty::I32, |dst| Inst::ZExt { dst, dst_ty: Ty::I32, src_ty, src: init })
            }
        };
        self.splat(work_elem, v)
    }

    /// Builds `[base, base + 1, ...]` in `k_elem` (`I32` or `I64`) from a scalar `I64` `iter_k`.
    fn init_k_vec(&mut self, iter_k: Val, k_elem: VecElem) -> Val {
        let base = if k_elem == VecElem::I64 {
            iter_k
        } else {
            self.push(Ty::I32, |dst| Inst::Trunc { dst, dst_ty: Ty::I32, src_ty: Ty::I64, src: iter_k })
        };
        let base_v = self.splat(k_elem, base);
        let offs = self.early(|g| g.lanes_const(k_elem, |i| i));
        self.bin(k_elem, VecBinOp::Add, base_v, offs)
    }

    /// Loads part `p` of an `ArgExt` candidate at `work_elem` (widening `I8`/`I16` -> `I32`).
    fn argext_cand_part(&mut self, cand: Id, from_elem: VecElem, work_elem: VecElem, signed: bool, p: u32) -> Val {
        if from_elem == work_elem {
            return self.value(cand, p);
        }
        let ext = |hi: bool| match (signed, hi) {
            (true, false) => VecUnOp::ExtLoS,
            (true, true) => VecUnOp::ExtHiS,
            (false, false) => VecUnOp::ExtLoU,
            (false, true) => VecUnOp::ExtHiU,
        };
        if from_elem == VecElem::I16 {
            let src = self.value(cand, p / 2);
            self.un(VecElem::I16, ext((p & 1) != 0), src)
        } else {
            let src8 = self.value(cand, p / 4);
            let v16 = self.un(VecElem::I8, ext(((p >> 1) & 1) != 0), src8);
            self.un(VecElem::I16, ext((p & 1) != 0), v16)
        }
    }

    /// Vector comparison mask: whether `cand` beats `cur` for `(is_max, signed, strict)`.
    fn argext_cmp(&mut self, elem: VecElem, is_max: bool, signed: bool, strict: bool, cand: Val, cur: Val) -> Val {
        let op = match (elem.is_float() || signed, strict) {
            (true, true) => VecBinOp::CmGtS,
            (true, false) => VecBinOp::CmGeS,
            (false, true) => VecBinOp::CmGtU,
            (false, false) => VecBinOp::CmGeU,
        };
        if is_max { self.bin(elem, op, cand, cur) } else { self.bin(elem, op, cur, cand) }
    }

    /// Merges two `(win_val, win_k)` accumulator pairs lane-wise with exact tie-breaking.
    fn argext_merge_vec(
        &mut self,
        work_elem: VecElem,
        is_max: bool,
        signed: bool,
        strict: bool,
        a: (Val, Val),
        b: (Val, Val),
    ) -> (Val, Val) {
        let k_elem = work_elem.to_int();
        let strict_better = self.argext_cmp(work_elem, is_max, signed, true, b.0, a.0);
        let eq = self.bin(work_elem, VecBinOp::CmEq, b.0, a.0);
        let tie_k = if strict {
            self.bin(k_elem, VecBinOp::CmGtU, a.1, b.1) // b.1 <u a.1 (earlier iteration wins)
        } else {
            self.bin(k_elem, VecBinOp::CmGtU, b.1, a.1) // b.1 >u a.1 (later iteration wins)
        };
        let tie = self.bin(k_elem, VecBinOp::And, eq, tie_k);
        let pick_b = self.bin(k_elem, VecBinOp::Or, strict_better, tie);
        (self.bsl(pick_b, b.0, a.0), self.bsl(pick_b, b.1, a.1))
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
        let has_argext = p.reds.iter().any(|r| matches!(r.kind, RedKind::ArgExt { .. }));
        let iter_k =
            if has_argext { self.push(Ty::I64, |dst| Inst::Const { dst, ty: Ty::I64, val: 1 }) } else { Val::INVALID };
        let accs = p
            .reds
            .iter()
            .map(|r| match r.kind {
                RedKind::Int(op) => self.splat_const(r.elem, identity(r.elem, op)),
                RedKind::Ordered(_) => self.entry_value(r.phi),
                RedKind::ArgExt { signed, .. } => self.argext_init_splat(r, signed),
                _ => self.konst(0, 0),
            })
            .collect();
        State { ptrs, ivs, accs, iter_k }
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
            iter_k: phi(self, &|s| s.iter_k),
        }
    }

    fn add_state_args(&mut self, b: BlockId, from: BlockId, s: &State) {
        let vals = s
            .ptrs
            .iter()
            .chain(&s.ivs)
            .chain(&s.accs)
            .chain(std::iter::once(&s.iter_k))
            .filter(|&&v| v != Val::INVALID);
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
        let need_k32 = self
            .p
            .reds
            .iter()
            .any(|r| matches!(r.kind, RedKind::ArgExt { .. }) && argext_work_elem(r.elem).bits() == 32);
        let need_k64 = self
            .p
            .reds
            .iter()
            .any(|r| matches!(r.kind, RedKind::ArgExt { .. }) && argext_work_elem(r.elem).bits() == 64);
        self.cur = from;
        let k32_init = need_k32.then(|| self.init_k_vec(s.iter_k, VecElem::I32));
        let k64_init = need_k64.then(|| self.init_k_vec(s.iter_k, VecElem::I64));
        let head = new_block(self.f);
        self.f.blocks[from.index()].term = Terminator::Jump(head);
        self.cur = head;
        let left = self.phi(head, from, n);
        self.st = self.merge_state(head, &[(from, s)]);
        let head_phis = self.f.blocks[head.index()].phis.len();
        let mut accs: Vec<Vec<Val>> = self.st.accs.iter().map(|&a| vec![a]).collect();
        let mut k_phis: Vec<(usize, VecElem, Val)> = Vec::new();
        let k32_v = k32_init.map(|init| {
            let v = self.phi(head, from, init);
            k_phis.push((self.f.blocks[head.index()].phis.len() - 1, VecElem::I32, v));
            v
        });
        let k64_v = k64_init.map(|init| {
            let v = self.phi(head, from, init);
            k_phis.push((self.f.blocks[head.index()].phis.len() - 1, VecElem::I64, v));
            v
        });

        let pipeline_ordered = self.p.reds.len() == 1
            && matches!(self.p.reds[0].kind, RedKind::Ordered(_))
            && self.p.accesses.iter().all(|a| !a.store)
            && self.p.accesses.iter().filter(|a| a.used && a.stride != Stride::Same).all(|a| {
                a.bundle.is_none()
                    && a.stride != Stride::Gather
                    && a.elem == self.p.reds[0].elem
                    && self.p.graph.at(a.mask) == Node::True
            });
        if !pipeline_ordered {
            self.accesses();
        }
        // Accumulators beyond the first get phis of their own (tracked by exact `phi_idx`).
        let mut extra: Vec<(usize, usize)> = Vec::new();
        for (r, red) in self.p.reds.iter().enumerate() {
            if let RedKind::Ordered(op) = red.kind {
                accs[r] = vec![self.in_order(red, op, accs[r][0], pipeline_ordered)];
                continue;
            }
            if matches!(red.kind, RedKind::ArgIdx { .. }) {
                continue;
            }
            if let RedKind::ArgExt { is_max, signed, strict, partner } = red.kind {
                let partner = partner as usize;
                let work_elem = argext_work_elem(red.elem);
                let k_elem = work_elem.to_int();
                let k_base = if k_elem == VecElem::I64 { k64_v.unwrap() } else { k32_v.unwrap() };
                let parts = self.parts(work_elem);
                let wanted = if second { 1 } else { (parts as usize).clamp(1, 4) };
                for _ in 1..wanted {
                    let init_v = self.early(|g| g.argext_init_splat(red, signed));
                    let init_k = self.early(|g| g.konst(0, 0));
                    let pv = self.phi(head, from, init_v);
                    extra.push((r, self.f.blocks[head.index()].phis.len() - 1));
                    accs[r].push(pv);
                    let pk = self.phi(head, from, init_k);
                    extra.push((partner, self.f.blocks[head.index()].phis.len() - 1));
                    accs[partner].push(pk);
                }
                let cand = red.terms[0].0;
                for p in 0..parts {
                    let cand_p = self.argext_cand_part(cand, red.elem, work_elem, signed, p);
                    let k_p = if p == 0 {
                        k_base
                    } else {
                        let off = (p * work_elem.lanes() as u32) as u64;
                        let off_v = self.early(|g| g.splat_const(k_elem, off));
                        self.bin(k_elem, VecBinOp::Add, k_base, off_v)
                    };
                    let a = p as usize % wanted;
                    let better = self.argext_cmp(work_elem, is_max, signed, strict, cand_p, accs[r][a]);
                    accs[r][a] = self.bsl(better, cand_p, accs[r][a]);
                    accs[partner][a] = self.bsl(better, k_p, accs[partner][a]);
                }
                continue;
            }
            let vals = self.collect(red);
            let op = match red.kind {
                RedKind::Int(op) => op,
                _ => VecBinOp::Or,
            };
            // The second loop runs a few rounds at most; 4 parallel accumulators already saturate Apple Silicon's
            // 4-wide NEON pipes (2-cycle latency) while avoiding callee-saved `d8..d15` spills and WAR register reuse!
            let wanted = if second { 1 } else { vals.len().clamp(1, 4) };
            for _ in 1..wanted {
                let init = match red.kind {
                    RedKind::Int(op) => self.early(|g| g.splat_const(red.elem, identity(red.elem, op))),
                    _ => self.early(|g| g.konst(0, 0)),
                };
                let phi = self.phi(head, from, init);
                extra.push((r, self.f.blocks[head.index()].phis.len() - 1));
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
        let mut next = State { ptrs: Vec::new(), ivs: Vec::new(), accs: Vec::new(), iter_k: Val::INVALID };
        for (g, &ptr) in p.groups.iter().zip(&st.ptrs) {
            next.ptrs.push(if ptr == Val::INVALID {
                ptr
            } else if let Some(sl) = g.step_lin {
                let by = self.early(|g| {
                    let s = g.lin(&sl, Ty::I64);
                    g.int_imm(IntBinOp::Mul, s, lanes as u64)
                });
                self.push(Ty::Ptr, |dst| Inst::IntBin { dst, ty: Ty::I64, op: IntBinOp::Add, lhs: ptr, rhs: by })
            } else {
                let imm = (g.step * lanes as i64) as u64;
                self.push(Ty::Ptr, |dst| Inst::IntBinImm { dst, ty: Ty::I64, op: IntBinOp::Add, lhs: ptr, imm })
            });
        }
        for (i, &(iv, e)) in self.ivs.clone().iter().enumerate() {
            let step = self.iv_step(iv, e, lanes);
            next.ivs.push(self.bin(e, VecBinOp::Add, st.ivs[i], step));
        }
        if st.iter_k != Val::INVALID {
            next.iter_k = self.int_imm(IntBinOp::Add, st.iter_k, lanes as u64);
        }
        let k_nexts: Vec<(usize, Val)> = k_phis
            .iter()
            .map(|&(phi_idx, k_elem, kv)| {
                let step = self.early(|g| g.splat_const(k_elem, lanes as u64));
                (phi_idx, self.bin(k_elem, VecBinOp::Add, kv, step))
            })
            .collect();
        let more = self.int_imm(IntBinOp::Sub, left, lanes as u64);
        let latch = self.cur;
        let after = new_block(self.f);
        self.f.blocks[latch.index()].term = br_imm(ICmpOp::Ne, more, 0, head, after);

        // The latch's arguments, in the order the phis were made.
        next.accs = accs.iter().map(|a| a[0]).collect();
        self.f.blocks[head.index()].phis[0].args.push((latch, more));
        let vals: Vec<Val> = next
            .ptrs
            .iter()
            .chain(&next.ivs)
            .chain(&next.accs)
            .chain(std::iter::once(&next.iter_k))
            .copied()
            .filter(|&v| v != Val::INVALID)
            .collect();
        debug_assert_eq!(vals.len() + 1, head_phis);
        for (i, v) in vals.into_iter().enumerate() {
            self.f.blocks[head.index()].phis[i + 1].args.push((latch, v));
        }
        for (phi_idx, v) in k_nexts {
            self.f.blocks[head.index()].phis[phi_idx].args.push((latch, v));
        }
        let mut nth = vec![0; p.reds.len()];
        for &(r, phi_idx) in &extra {
            nth[r] += 1;
            let v = accs[r][nth[r]];
            self.f.blocks[head.index()].phis[phi_idx].args.push((latch, v));
        }

        let phis = self.f.blocks[head.index()].phis.iter().map(|p| p.dst);
        self.f.vec_done.extend(phis);

        // Back to one accumulator per reduction.
        self.cur = after;
        for (r, red) in p.reds.iter().enumerate() {
            if matches!(red.kind, RedKind::Ordered(_) | RedKind::ArgIdx { .. }) {
                continue;
            }
            if let RedKind::ArgExt { is_max, signed, strict, partner } = red.kind {
                let partner = partner as usize;
                let work_elem = argext_work_elem(red.elem);
                let mut pairs: Vec<(Val, Val)> =
                    std::mem::take(&mut accs[r]).into_iter().zip(std::mem::take(&mut accs[partner])).collect();
                while pairs.len() > 1 {
                    pairs = pairs
                        .chunks(2)
                        .map(|c| {
                            if c.len() == 2 {
                                self.argext_merge_vec(work_elem, is_max, signed, strict, c[0], c[1])
                            } else {
                                c[0]
                            }
                        })
                        .collect();
                }
                next.accs[r] = pairs[0].0;
                next.accs[partner] = pairs[0].1;
                continue;
            }
            let op = match red.kind {
                RedKind::Int(op) => op,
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
    /// When `idempotent` is true, re-reads the final `vf` elements unmasked (zero lane mask / `VecBsl` overhead!).
    /// Leaves from [`Gen::cur`]. Returns the accumulators.
    fn tail(&mut self, vf: u32, left: Val, s: &State, idempotent: bool) -> Vec<Val> {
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
                let by = if let Some(sl) = g.step_lin {
                    let sv = self.early(|g| g.lin(&sl, Ty::I64));
                    self.push(Ty::I64, |dst| Inst::IntBin { dst, ty: Ty::I64, op: IntBinOp::Mul, lhs: back, rhs: sv })
                } else {
                    self.int_imm(IntBinOp::Mul, back, g.step as u64)
                };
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
        if !idempotent {
            let e = self.active_elem;
            let lane = self.lanes_const(e, |i| i);
            let ty = e.scalar_ty();
            if self.unordered_rev {
                // Without `Reverse`, the un-done `left` elements sit in lanes `0..left`!
                let lim = match ty {
                    Ty::I64 => left,
                    _ => self.push(ty, |dst| Inst::Trunc { dst, dst_ty: ty, src_ty: Ty::I64, src: left }),
                };
                let lim = self.splat(e, lim);
                self.active = Some(self.bin(e, VecBinOp::CmGtS, lim, lane));
            } else {
                let first = match ty {
                    Ty::I64 => back,
                    _ => self.push(ty, |dst| Inst::Trunc { dst, dst_ty: ty, src_ty: Ty::I64, src: back }),
                };
                let first = self.splat(e, first);
                // Lane numbers are small, so a signed comparison does.
                let done = self.bin(e, VecBinOp::CmGtS, first, lane);
                self.active = Some(self.un(e, VecUnOp::Not, done));
            }
        }

        self.accesses();
        let mut accs = self.st.accs.clone();
        let tail_k = if s.iter_k != Val::INVALID {
            Some(self.push(Ty::I64, |dst| Inst::IntBin {
                dst,
                ty: Ty::I64,
                op: IntBinOp::Sub,
                lhs: s.iter_k,
                rhs: back,
            }))
        } else {
            None
        };
        for (r, red) in self.p.reds.iter().enumerate() {
            if matches!(red.kind, RedKind::ArgIdx { .. }) {
                continue;
            }
            if let RedKind::ArgExt { is_max, signed, strict, partner } = red.kind {
                let partner = partner as usize;
                let work_elem = argext_work_elem(red.elem);
                let k_elem = work_elem.to_int();
                let k_base = self.init_k_vec(tail_k.expect("iter_k for ArgExt"), k_elem);
                let cand = red.terms[0].0;
                for p in 0..self.parts(work_elem) {
                    let cand_p = self.argext_cand_part(cand, red.elem, work_elem, signed, p);
                    let k_p = if p == 0 {
                        k_base
                    } else {
                        let off = (p * work_elem.lanes() as u32) as u64;
                        let off_v = self.early(|g| g.splat_const(k_elem, off));
                        self.bin(k_elem, VecBinOp::Add, k_base, off_v)
                    };
                    let mut better = self.argext_cmp(work_elem, is_max, signed, strict, cand_p, accs[r]);
                    better = self.only_active(better, work_elem, p);
                    accs[r] = self.bsl(better, cand_p, accs[r]);
                    accs[partner] = self.bsl(better, k_p, accs[partner]);
                }
                continue;
            }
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
                    Inst::VecExtract { elem, lane: 0, .. } if elem.is_float() => (0.0, false),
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

    /// Peak simultaneously-live `V128` values in the generated `vf`-lane loop body `blocks` (avoids over-counting
    /// `ZExt`/`SExt` nodes peeled away by `sums()`).
    fn live_pressure(&self, blocks: &[BlockId]) -> u32 {
        let mut last_use: FxMap<Val, usize> = FxMap::default();
        let mut idx = 0usize;
        for &b in blocks {
            let blk = &self.f.blocks[b.index()];
            for p in &blk.phis {
                if p.ty == Ty::V128 {
                    last_use.entry(p.dst).or_insert(idx);
                }
            }
            for inst in &blk.insts {
                idx += 1;
                inst.for_each_use(|v| {
                    if self.f.val_ty(v) == Ty::V128 {
                        last_use.insert(v, idx);
                    }
                });
            }
            // Loop-carried phis stay live across the back-edge.
            for p in &blk.phis {
                if p.ty == Ty::V128 {
                    last_use.insert(p.dst, usize::MAX);
                }
            }
        }
        let mut live: Vec<(Val, usize)> = Vec::new();
        let mut peak = 1u32;
        let mut pos = 0usize;
        for &b in blocks {
            let blk = &self.f.blocks[b.index()];
            for p in &blk.phis {
                if p.ty == Ty::V128 {
                    live.push((p.dst, usize::MAX));
                }
            }
            peak = peak.max(live.len() as u32);
            for inst in &blk.insts {
                pos += 1;
                peak = peak.max(live.len() as u32);
                live.retain(|&(_, end)| end > pos);
                if let Some(d) = inst.dst()
                    && self.f.val_ty(d) == Ty::V128
                {
                    let end = last_use.get(&d).copied().unwrap_or(pos);
                    if end > pos {
                        live.push((d, end));
                    }
                    peak = peak.max(live.len() as u32);
                }
            }
        }
        peak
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
            Stride::Next(true) => {
                // Under `unordered_rev` (`Reverse` skipped), load chunks in ascending address order so lane `j`
                // corresponds to ascending elements across all widths AND matches `tail()`'s `0..left` mask!
                let idx = if self.unordered_rev { self.parts(a.elem).saturating_sub(1 + k) } else { k };
                a.off - (idx as i64 + 1) * 16 + size
            }
            _ => a.off + k as i64 * 16,
        }) as i32
    }

    fn vload(&mut self, a: &Access, k: u32) -> Val {
        if a.stride == Stride::Gather {
            return self.gather_load(a, k);
        }
        let (ptr, off) = (self.st.ptrs[a.group as usize], self.offset(a, k));
        let v = self.push(Ty::V128, |dst| Inst::VecLoad { dst, ptr, off });
        if a.stride == Stride::Next(true) && !self.unordered_rev { self.un(a.elem, VecUnOp::Reverse, v) } else { v }
    }

    /// Loads `a.elem.lanes()` strided scalar elements (constant or runtime `step_lin`) into one `V128`.
    fn gather_load(&mut self, a: &Access, k: u32) -> Val {
        let elem = a.elem;
        let ty = elem.scalar_ty();
        let nl = elem.lanes() as usize;
        self.need(VecOp::Lane, elem);
        let base_ptr = self.st.ptrs[a.group as usize];
        let gr = &self.p.groups[a.group as usize];
        let mut vec = Val::INVALID;
        if let Some(sl) = gr.step_lin {
            let step_v = self.early(|g| g.lin(&sl, Ty::I64));
            let mut ptr = if k == 0 {
                base_ptr
            } else {
                let off_v = self.early(|g| g.int_imm(IntBinOp::Mul, step_v, (k as u64) * (nl as u64)));
                self.push(Ty::Ptr, |dst| Inst::IntBin {
                    dst,
                    ty: Ty::I64,
                    op: IntBinOp::Add,
                    lhs: base_ptr,
                    rhs: off_v,
                })
            };
            let imm_off = i32::try_from(a.off).ok();
            for lane in 0..nl {
                if lane > 0 {
                    ptr = self.push(Ty::Ptr, |dst| Inst::IntBin {
                        dst,
                        ty: Ty::I64,
                        op: IntBinOp::Add,
                        lhs: ptr,
                        rhs: step_v,
                    });
                }
                let val = match imm_off {
                    Some(off) => self.push(ty, |dst| Inst::Load { dst, ty, ptr, off }),
                    None => {
                        let p = self.push(Ty::Ptr, |dst| Inst::IntBinImm {
                            dst,
                            ty: Ty::I64,
                            op: IntBinOp::Add,
                            lhs: ptr,
                            imm: a.off as u64,
                        });
                        self.push(ty, |dst| Inst::Load { dst, ty, ptr: p, off: 0 })
                    }
                };
                vec = if lane == 0 {
                    self.splat(elem, val)
                } else {
                    let prev = vec;
                    self.push(Ty::V128, |dst| Inst::VecInsert { dst, elem, vec: prev, lane: lane as u8, val })
                };
            }
        } else {
            let step = gr.step;
            for lane in 0..nl {
                let byte_off = a.off + (k as i64 * nl as i64 + lane as i64) * step;
                let val = match i32::try_from(byte_off) {
                    Ok(off) => self.push(ty, |dst| Inst::Load { dst, ty, ptr: base_ptr, off }),
                    Err(_) => {
                        let p = self.push(Ty::Ptr, |dst| Inst::IntBinImm {
                            dst,
                            ty: Ty::I64,
                            op: IntBinOp::Add,
                            lhs: base_ptr,
                            imm: byte_off as u64,
                        });
                        self.push(ty, |dst| Inst::Load { dst, ty, ptr: p, off: 0 })
                    }
                };
                vec = if lane == 0 {
                    self.splat(elem, val)
                } else {
                    let prev = vec;
                    self.push(Ty::V128, |dst| Inst::VecInsert { dst, elem, vec: prev, lane: lane as u8, val })
                };
            }
        }
        vec
    }

    /// Scatters `vals` lane-by-lane in exact iteration order to a strided (`Stride::Gather`) destination.
    fn scatter_store(&mut self, a: &Access, vals: &[Val]) {
        let elem = a.elem;
        let ty = elem.scalar_ty();
        let nl = elem.lanes() as usize;
        self.need(VecOp::Lane, elem);
        let base_ptr = self.st.ptrs[a.group as usize];
        let gr = &self.p.groups[a.group as usize];
        if let Some(sl) = gr.step_lin {
            let step_v = self.early(|g| g.lin(&sl, Ty::I64));
            let imm_off = i32::try_from(a.off).ok();
            let mut ptr = base_ptr;
            for (k, &vec) in vals.iter().enumerate() {
                for lane in 0..nl {
                    if k > 0 || lane > 0 {
                        ptr = self.push(Ty::Ptr, |dst| Inst::IntBin {
                            dst,
                            ty: Ty::I64,
                            op: IntBinOp::Add,
                            lhs: ptr,
                            rhs: step_v,
                        });
                    }
                    let val = self.push(ty, |dst| Inst::VecExtract { dst, dst_ty: ty, elem, vec, lane: lane as u8 });
                    match imm_off {
                        Some(off) => self.out(Inst::Store { ty, ptr, off, val }),
                        None => {
                            let p = self.push(Ty::Ptr, |dst| Inst::IntBinImm {
                                dst,
                                ty: Ty::I64,
                                op: IntBinOp::Add,
                                lhs: ptr,
                                imm: a.off as u64,
                            });
                            self.out(Inst::Store { ty, ptr: p, off: 0, val });
                        }
                    }
                }
            }
        } else {
            let step = gr.step;
            for (k, &vec) in vals.iter().enumerate() {
                for lane in 0..nl {
                    let val = self.push(ty, |dst| Inst::VecExtract { dst, dst_ty: ty, elem, vec, lane: lane as u8 });
                    let byte_off = a.off + (k as i64 * nl as i64 + lane as i64) * step;
                    match i32::try_from(byte_off) {
                        Ok(off) => self.out(Inst::Store { ty, ptr: base_ptr, off, val }),
                        Err(_) => {
                            let p = self.push(Ty::Ptr, |dst| Inst::IntBinImm {
                                dst,
                                ty: Ty::I64,
                                op: IntBinOp::Add,
                                lhs: base_ptr,
                                imm: byte_off as u64,
                            });
                            self.out(Inst::Store { ty, ptr: p, off: 0, val });
                        }
                    }
                }
            }
        }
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
        if a.stride == Stride::Gather {
            self.scatter_store(a, &vals);
        } else {
            for (k, mut v) in vals.into_iter().enumerate() {
                if a.stride == Stride::Next(true) {
                    v = self.un(a.elem, VecUnOp::Reverse, v);
                }
                let (ptr, off) = (self.st.ptrs[a.group as usize], self.offset(a, k as u32));
                self.out(Inst::VecStore { ptr, off, val: v });
            }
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
        let v = if supports(self.target, VecOp::Const, VecElem::I8) {
            self.early(|g| g.push(Ty::V128, |dst| Inst::VecConst { dst, lo, hi }))
        } else {
            self.need(VecOp::Lane, VecElem::I64);
            self.early(|g| {
                let c_lo = g.push(Ty::I64, |dst| Inst::Const { dst, ty: Ty::I64, val: lo });
                let vec = g.push(Ty::V128, |dst| Inst::VecSplat { dst, elem: VecElem::I64, src: c_lo });
                if hi == lo {
                    vec
                } else {
                    let c_hi = g.push(Ty::I64, |dst| Inst::Const { dst, ty: Ty::I64, val: hi });
                    g.push(Ty::V128, |dst| Inst::VecInsert { dst, elem: VecElem::I64, vec, lane: 1, val: c_hi })
                }
            })
        };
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
            B::CmGeS => {
                let gt = self.bin(elem, B::CmGtS, lhs, rhs);
                let eq = self.bin(elem, B::CmEq, lhs, rhs);
                self.bin(elem.to_int(), B::Or, gt, eq)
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
            B::AddSatU => {
                let s = self.bin(elem, B::Add, lhs, rhs);
                let ovf = self.bin(elem, B::CmGtU, lhs, s);
                let max = self.splat_const(elem, lane_mask(elem));
                self.bsl(ovf, max, s)
            }
            B::SubSatU => {
                let d = self.bin(elem, B::Sub, lhs, rhs);
                let under = self.bin(elem, B::CmGtU, rhs, lhs);
                let zero = self.splat_const(elem, 0);
                self.bsl(under, zero, d)
            }
            B::Mul if elem == VecElem::I8 && supports(self.target, VecOp::Bin(B::Mul), VecElem::I16) => {
                // Pure SSE2 `I8` multiply via even/odd `I16` `pmullw`.
                let lo = self.bin(VecElem::I16, B::Mul, lhs, rhs);
                let a_hi = self.un(VecElem::I16, VecUnOp::UShrImm(8), lhs);
                let b_hi = self.un(VecElem::I16, VecUnOp::UShrImm(8), rhs);
                let hi = self.bin(VecElem::I16, B::Mul, a_hi, b_hi);
                let hi = self.un(VecElem::I16, VecUnOp::ShlImm(8), hi);
                let m = self.splat_const(VecElem::I16, 0x00FF);
                let lo = self.bin(VecElem::I16, B::And, lo, m);
                self.bin(VecElem::I16, B::Or, lo, hi)
            }
            B::Mul
                if elem == VecElem::I64
                    && supports(self.target, VecOp::Bin(B::MulWideLoU), VecElem::I32)
                    && (supports(self.target, VecOp::Bin(B::UnzipEven), VecElem::I32)
                        || supports(self.target, VecOp::Tbl, VecElem::I8)) =>
            {
                // 2x `I64` multiply mod 2^64 via 3x `MulWideLoU(I32)` (`umull.2d` on NEON, `pmuludq` on x86_64):
                // `(a_lo + 2^32 a_hi)(b_lo + 2^32 b_hi) = a_lo*b_lo + ((a_lo*b_hi + a_hi*b_lo) << 32)`.
                let a_lo = self.bin(VecElem::I32, B::UnzipEven, lhs, lhs);
                let a_hi = self.bin(VecElem::I32, B::UnzipOdd, lhs, lhs);
                let b_lo = self.bin(VecElem::I32, B::UnzipEven, rhs, rhs);
                let b_hi = self.bin(VecElem::I32, B::UnzipOdd, rhs, rhs);
                let p_lo = self.bin(VecElem::I32, B::MulWideLoU, a_lo, b_lo);
                let p_lh = self.bin(VecElem::I32, B::MulWideLoU, a_lo, b_hi);
                let p_hl = self.bin(VecElem::I32, B::MulWideLoU, a_hi, b_lo);
                let cross = self.bin(VecElem::I64, B::Add, p_lh, p_hl);
                let cross = self.un(VecElem::I64, VecUnOp::ShlImm(32), cross);
                self.bin(VecElem::I64, B::Add, p_lo, cross)
            }
            B::UnzipEven | B::UnzipOdd if supports(self.target, VecOp::Tbl, VecElem::I8) => {
                let sz = (elem.bits() / 8) as u64;
                let odd = u64::from(op == B::UnzipOdd);
                if lhs == rhs {
                    let idx = self.lanes_const(VecElem::I8, |b| (2 * ((b % 8) / sz) + odd) * sz + (b % sz));
                    return self.push(Ty::V128, |dst| Inst::VecTbl { dst, table: lhs, idx });
                }
                let idx_a =
                    self.lanes_const(VecElem::I8, |b| if b < 8 { (2 * (b / sz) + odd) * sz + (b % sz) } else { 0xFF });
                let idx_b = self.lanes_const(VecElem::I8, |b| {
                    if b >= 8 { (2 * ((b - 8) / sz) + odd) * sz + ((b - 8) % sz) } else { 0xFF }
                });
                let a = self.push(Ty::V128, |dst| Inst::VecTbl { dst, table: lhs, idx: idx_a });
                let b = self.push(Ty::V128, |dst| Inst::VecTbl { dst, table: rhs, idx: idx_b });
                self.bin(VecElem::I8, B::Or, a, b)
            }
            B::ZipLo | B::ZipHi if supports(self.target, VecOp::Tbl, VecElem::I8) => {
                let sz = (elem.bits() / 8) as u64;
                let base = if op == B::ZipHi { elem.lanes() as u64 / 2 } else { 0 };
                let idx_a = self.lanes_const(VecElem::I8, |b| {
                    let l = b / sz;
                    if l & 1 == 0 { (base + l / 2) * sz + (b % sz) } else { 0xFF }
                });
                let idx_b = self.lanes_const(VecElem::I8, |b| {
                    let l = b / sz;
                    if l & 1 == 1 { (base + l / 2) * sz + (b % sz) } else { 0xFF }
                });
                let a = self.push(Ty::V128, |dst| Inst::VecTbl { dst, table: lhs, idx: idx_a });
                let b = self.push(Ty::V128, |dst| Inst::VecTbl { dst, table: rhs, idx: idx_b });
                self.bin(VecElem::I8, B::Or, a, b)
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
        if !supports(self.target, VecOp::Un(op), elem) {
            match op {
                VecUnOp::ShlImm(k)
                    if elem == VecElem::I8 && k > 0 && k < 8 && supports(self.target, VecOp::Un(op), VecElem::I16) =>
                {
                    let s = self.un(VecElem::I16, op, src);
                    let m = self.splat_const(VecElem::I8, (0xFFu64 << k) & 0xFF);
                    return self.bin(VecElem::I8, VecBinOp::And, s, m);
                }
                VecUnOp::UShrImm(k)
                    if elem == VecElem::I8 && k > 0 && k < 8 && supports(self.target, VecOp::Un(op), VecElem::I16) =>
                {
                    let s = self.un(VecElem::I16, op, src);
                    let m = self.splat_const(VecElem::I8, 0xFFu64 >> k);
                    return self.bin(VecElem::I8, VecBinOp::And, s, m);
                }
                VecUnOp::SShrImm(k)
                    if elem == VecElem::I8
                        && k > 0
                        && k < 8
                        && supports(self.target, VecOp::Un(VecUnOp::UShrImm(k)), VecElem::I16) =>
                {
                    let sign = self.splat_const(VecElem::I8, 0x80);
                    let bias = self.splat_const(VecElem::I8, 0x80u64 >> k);
                    let x = self.bin(VecElem::I8, VecBinOp::Xor, src, sign);
                    let u = self.un(VecElem::I8, VecUnOp::UShrImm(k), x);
                    return self.bin(VecElem::I8, VecBinOp::Sub, u, bias);
                }
                VecUnOp::AddPairsWideU => {
                    let wide = elem.widen().expect("narrower than I64");
                    let shift = elem.bits() as u8;
                    if supports(self.target, VecOp::Un(VecUnOp::UShrImm(shift)), wide) {
                        let mask = self.splat_const(wide, lane_mask(elem));
                        let lo = self.bin(wide, VecBinOp::And, src, mask);
                        let hi = self.un(wide, VecUnOp::UShrImm(shift), src);
                        return self.bin(wide, VecBinOp::Add, lo, hi);
                    }
                }
                VecUnOp::AddPairsWideS => {
                    let wide = elem.widen().expect("narrower than I64");
                    let shift = elem.bits() as u8;
                    if supports(self.target, VecOp::Un(VecUnOp::UShrImm(shift)), wide) {
                        // sext(a) + sext(b) == ((a ^ sign) + (b ^ sign)) - (2 * sign) in `wide` lanes.
                        let mask = self.splat_const(wide, lane_mask(elem));
                        let sign = self.splat_const(wide, 1u64 << (elem.bits() - 1));
                        let bias = self.splat_const(wide, 1u64 << elem.bits());
                        let lo = self.bin(wide, VecBinOp::And, src, mask);
                        let hi = self.un(wide, VecUnOp::UShrImm(shift), src);
                        let lo = self.bin(wide, VecBinOp::Xor, lo, sign);
                        let hi = self.bin(wide, VecBinOp::Xor, hi, sign);
                        let sum = self.bin(wide, VecBinOp::Add, lo, hi);
                        return self.bin(wide, VecBinOp::Sub, sum, bias);
                    }
                }
                VecUnOp::Reverse if supports(self.target, VecOp::Tbl, VecElem::I8) => {
                    let sz = (elem.bits() / 8) as u64;
                    let lanes = elem.lanes() as u64;
                    let idx = self.lanes_const(VecElem::I8, |b| (lanes - 1 - b / sz) * sz + (b % sz));
                    return self.push(Ty::V128, |dst| Inst::VecTbl { dst, table: src, idx });
                }
                VecUnOp::Bswap if elem.bits() >= 16 && supports(self.target, VecOp::Tbl, VecElem::I8) => {
                    let sz = (elem.bits() / 8) as u64;
                    let idx = self.lanes_const(VecElem::I8, |b| (b / sz) * sz + (sz - 1 - b % sz));
                    return self.push(Ty::V128, |dst| Inst::VecTbl { dst, table: src, idx });
                }
                VecUnOp::ExtLoU | VecUnOp::ExtHiU if supports(self.target, VecOp::Tbl, VecElem::I8) => {
                    let sz = (elem.bits() / 8) as u64;
                    let wsz = 2 * sz;
                    let base = if op == VecUnOp::ExtHiU { 8 } else { 0 };
                    let idx = self.lanes_const(VecElem::I8, |b| {
                        let (l, w) = (b / wsz, b % wsz);
                        if w < sz { base + l * sz + w } else { 0xFF }
                    });
                    return self.push(Ty::V128, |dst| Inst::VecTbl { dst, table: src, idx });
                }
                VecUnOp::ExtLoS | VecUnOp::ExtHiS if supports(self.target, VecOp::Tbl, VecElem::I8) => {
                    let wide = elem.widen().expect("narrower than I64");
                    let u_op = if op == VecUnOp::ExtHiS { VecUnOp::ExtHiU } else { VecUnOp::ExtLoU };
                    let u = self.un(elem, u_op, src);
                    if wide == VecElem::I64 {
                        let sign = self.splat_const(VecElem::I64, 1u64 << 31);
                        let x = self.bin(VecElem::I64, VecBinOp::Xor, u, sign);
                        return self.bin(VecElem::I64, VecBinOp::Sub, x, sign);
                    }
                    let shift = elem.bits() as u8;
                    let s = self.un(wide, VecUnOp::ShlImm(shift), u);
                    return self.un(wide, VecUnOp::SShrImm(shift), s);
                }
                VecUnOp::Popcnt if elem == VecElem::I8 && supports(self.target, VecOp::Tbl, VecElem::I8) => {
                    // Muła-Kurz-Lemire 2-nibble `pshufb`/`tbl` byte popcount.
                    const LUT: [u8; 16] = [0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4];
                    let tbl = self.konst(
                        u64::from_le_bytes(LUT[..8].try_into().unwrap()),
                        u64::from_le_bytes(LUT[8..].try_into().unwrap()),
                    );
                    let m0f = self.splat_const(VecElem::I8, 0x0F);
                    let lo = self.bin(VecElem::I8, VecBinOp::And, src, m0f);
                    let hi = self.un(VecElem::I8, VecUnOp::UShrImm(4), src);
                    let clo = self.push(Ty::V128, |dst| Inst::VecTbl { dst, table: tbl, idx: lo });
                    let chi = self.push(Ty::V128, |dst| Inst::VecTbl { dst, table: tbl, idx: hi });
                    return self.bin(VecElem::I8, VecBinOp::Add, clo, chi);
                }
                _ => {}
            }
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
                let int = elem.to_int();
                let ones = lane_mask(elem);
                let not_m = |g: &mut Self| {
                    if let Some((bid, invs, true)) = g.bundle_eq_mask(mask)
                        && g.p.bundles[bid as usize].elem == int
                    {
                        return g.emit_bundle_eq(bid, invs, false, k);
                    }
                    // Directly invert integer relational comparisons (`!(a >= b) == (b > a)`, etc.) to eliminate
                    // `VecUn(Not)` on ARM64 and avoid double-`Not` on x86_64 when `CmGeS` is emulated!
                    if let Node::Cmp { elem: ce, op, a, b } = g.p.graph.at(mask)
                        && !ce.is_float()
                    {
                        match op {
                            Cmp::Ge => return g.compare(ce, Cmp::Gt, b, a, int, k),
                            Cmp::GeU => return g.compare(ce, Cmp::GtU, b, a, int, k),
                            Cmp::Gt if supports(g.target, VecOp::Bin(VecBinOp::CmGeS), ce) => {
                                return g.compare(ce, Cmp::Ge, b, a, int, k);
                            }
                            Cmp::GtU if supports(g.target, VecOp::Bin(VecBinOp::CmGeU), ce) => {
                                return g.compare(ce, Cmp::GeU, b, a, int, k);
                            }
                            _ => {}
                        }
                    }
                    let m = g.mask(mask, int, k);
                    g.un(int, U::Not, m)
                };
                match (self.p.graph.as_konst(t), self.p.graph.as_konst(f)) {
                    (Some(x), Some(0)) if x == ones => self.mask(mask, int, k),
                    (Some(0), Some(x)) if x == ones => not_m(self),
                    (Some(1), Some(0)) if !elem.is_float() => {
                        let m = self.mask(mask, int, k);
                        self.un(int, U::Neg, m)
                    }
                    (Some(x), _) if x == ones => {
                        let (m, f) = (self.mask(mask, int, k), self.value(f, k));
                        self.bin(int, B::Or, f, m)
                    }
                    (_, Some(x)) if x == ones => {
                        let (t, m) = (self.value(t, k), not_m(self));
                        self.bin(int, B::Or, t, m)
                    }
                    (_, Some(0)) => {
                        let (m, t) = (self.mask(mask, int, k), self.value(t, k));
                        self.bin(int, B::And, t, m)
                    }
                    (Some(0), _) => {
                        let (f, nm) = (self.value(f, k), not_m(self));
                        self.bin(int, B::And, f, nm)
                    }
                    _ => {
                        let (m, t, f) = (self.mask(mask, int, k), self.value(t, k), self.value(f, k));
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
        if matches!(self.p.graph.at(n), Node::And(..) | Node::Or(..) | Node::Not(_))
            && supports(self.target, VecOp::Tbl, VecElem::I8)
            && let Some((x, lut_lo, lut_hi)) = byte_set_mask(&self.p.graph, n)
        {
            return if e == VecElem::I8 {
                self.emit_byte_set(x, k, lut_lo, lut_hi)
            } else {
                self.resize_mask(VecElem::I8, e, k, &mut |g, k| g.emit_byte_set(x, k, lut_lo, lut_hi))
            };
        }
        if let Some((bid, invs, negated)) = self.bundle_eq_mask(n) {
            let be = self.p.bundles[bid as usize].elem;
            return if e == be {
                self.emit_bundle_eq(bid, invs, negated, k)
            } else {
                self.resize_mask(be, e, k, &mut |g, k| g.emit_bundle_eq(bid, invs, negated, k))
            };
        }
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

    /// Recognizes a full-struct equality (`And` of `Cmp(Eq, bundle[j], inv_j)`, or `Cmp(Eq, Or-of-Xor, 0)` from
    /// `gvn::fold_eq_chains`!) or inequality (`Or` of `Not(Cmp(Eq, ..))`, or `Not(...)`) over a 16B or 32B integer
    /// read-only bundle (`2xI64`, `4xI32`, `4xI64`) against loop-invariant (or constant-0) targets, allowing direct
    /// raw-vector `Xor + Or` comparison without any `unweave` deinterleaving!
    fn bundle_eq_mask(&self, root: Id) -> Option<(u32, [Option<Id>; 4], bool)> {
        let (root, outer_not) = match self.p.graph.at(root) {
            Node::Not(inner) => (inner, true),
            _ => (root, false),
        };
        let (negated, mut stack) = match self.p.graph.at(root) {
            Node::And(..) | Node::Cmp { op: Cmp::Eq, .. } => (outer_not, vec![root]),
            Node::Or(..) => (!outer_not, vec![root]),
            _ => return None,
        };
        let or_mode = matches!(self.p.graph.at(root), Node::Or(..));
        let mut leaves: Vec<(Id, Option<Id>)> = Vec::new();
        let push_eq = |g: &Graph, a: Id, b: Id, leaves: &mut Vec<(Id, Option<Id>)>| -> bool {
            // Unwrap `((x0 ^ y0) | (x1 ^ y1) | ...) == 0` produced by `gvn::fold_eq_chains_to_xor_or_pass`!
            let zero_side = match (g.as_konst(a), g.as_konst(b)) {
                (Some(0), None) => Some(b),
                (None, Some(0)) => Some(a),
                _ => None,
            };
            if let Some(expr) = zero_side
                && matches!(g.at(expr), Node::Bin { op: VecBinOp::Or | VecBinOp::Xor, .. })
            {
                let mut xor_wl = vec![expr];
                let mut added = 0usize;
                while let Some(x) = xor_wl.pop() {
                    if leaves.len() > 4 {
                        return false;
                    }
                    match g.at(x) {
                        Node::Bin { op: VecBinOp::Or, a: l, b: r, elem } if !elem.is_float() => {
                            xor_wl.push(l);
                            xor_wl.push(r);
                        }
                        Node::Bin { op: VecBinOp::Xor, a: l, b: r, elem } if !elem.is_float() => {
                            leaves.push((l, Some(r)));
                            added += 1;
                        }
                        // `x ^ 0` simplified by GVN to bare `Load(x)` inside `(... | x | ...) == 0`.
                        Node::Load { elem, .. } if !elem.is_float() => {
                            leaves.push((x, None));
                            added += 1;
                        }
                        _ => return false,
                    }
                }
                return added > 0;
            }
            leaves.push((a, Some(b)));
            true
        };
        while let Some(id) = stack.pop() {
            if leaves.len() > 4 {
                return None;
            }
            match (or_mode, self.p.graph.at(id)) {
                (false, Node::And(a, b)) | (true, Node::Or(a, b)) => {
                    stack.push(a);
                    stack.push(b);
                }
                (false, Node::Cmp { op: Cmp::Eq, elem, a, b }) if !elem.is_float() => {
                    if !push_eq(&self.p.graph, a, b, &mut leaves) {
                        return None;
                    }
                }
                (true, Node::Not(inner)) => {
                    let Node::Cmp { op: Cmp::Eq, elem, a, b } = self.p.graph.at(inner) else { return None };
                    if elem.is_float() || !push_eq(&self.p.graph, a, b, &mut leaves) {
                        return None;
                    }
                }
                _ => return None,
            }
        }
        let mut bid: Option<u32> = None;
        let mut seen = 0u8;
        let mut invs = [None; 4];
        for (a, b) in leaves {
            let (acc, inv) = match (self.p.graph.at(a), b) {
                (Node::Load { acc, .. }, None) => (acc, None),
                (Node::Load { acc, .. }, Some(b)) if self.fixed[b as usize] => {
                    (acc, (self.p.graph.as_konst(b) != Some(0)).then_some(b))
                }
                (_, Some(b)) if matches!(self.p.graph.at(b), Node::Load { .. }) && self.fixed[a as usize] => {
                    let Node::Load { acc, .. } = self.p.graph.at(b) else { unreachable!() };
                    (acc, (self.p.graph.as_konst(a) != Some(0)).then_some(a))
                }
                _ => return None,
            };
            let access = &self.p.accesses[acc as usize];
            if access.store {
                return None;
            }
            let cur_bid = access.bundle?;
            if bid.is_some_and(|prev| prev != cur_bid) {
                return None;
            }
            bid = Some(cur_bid);
            let f = element(self.p, access) as usize;
            if f >= 4 || (seen & (1 << f)) != 0 {
                return None;
            }
            seen |= 1 << f;
            invs[f] = inv;
        }
        let bid = bid?;
        let bundle = &self.p.bundles[bid as usize];
        if bundle.store || bundle.elem.is_float() {
            return None;
        }
        let ok_shape = matches!((bundle.n, bundle.elem), (2, VecElem::I64) | (4, VecElem::I64) | (4, VecElem::I32));
        if !ok_shape || seen != (1u8 << bundle.n) - 1 {
            return None;
        }
        let has_unzip = |e: VecElem| {
            (supports(self.target, VecOp::Bin(VecBinOp::UnzipEven), e)
                && supports(self.target, VecOp::Bin(VecBinOp::UnzipOdd), e))
                || supports(self.target, VecOp::Tbl, VecElem::I8)
        };
        let has_zip = |e: VecElem| {
            supports(self.target, VecOp::Bin(VecBinOp::ZipLo), e) || supports(self.target, VecOp::Tbl, VecElem::I8)
        };
        if !supports(self.target, VecOp::Bin(VecBinOp::CmEq), bundle.elem)
            || !has_unzip(VecElem::I64)
            || !has_zip(bundle.elem)
            || (bundle.elem == VecElem::I32 && !has_unzip(VecElem::I32))
        {
            return None;
        }
        Some((bid, invs, negated))
    }

    /// Materializes (and caches in `self.first`) the 1 or 2 target `V128` vectors for `bundle_eq_mask`.
    /// Returns `None` for any 128-bit target half whose fields are all constant 0 (so `Xor` is skipped!).
    fn bundle_eq_targets(&mut self, bid: u32, invs: [Option<Id>; 4]) -> Vec<Option<Val>> {
        if let Some(v) = self.bundle_tgts.get(&(bid, invs)) {
            return v.clone();
        }
        let (n, elem) = {
            let b = &self.p.bundles[bid as usize];
            (b.n as usize, b.elem)
        };
        let sz = (elem.bits() / 8) as i64;
        // Fast path: if all `n` invariants are contiguous `Stride::Same` loads from one group (e.g. `*target`),
        // hoist 1 or 2 direct `VecLoad`s into `first` with zero scalar inserts!
        let contig = (0..n).try_fold(None::<(u32, i64)>, |st, j| {
            let Node::Load { elem: le, acc } = self.p.graph.at(invs[j]?) else { return None };
            let a = &self.p.accesses[acc as usize];
            if le != elem || a.stride != Stride::Same {
                return None;
            }
            match st {
                None => Some(Some((a.group, a.off))),
                Some((g, off0)) if a.group == g && a.off == off0 + j as i64 * sz => Some(Some((g, off0))),
                _ => None,
            }
        });
        let tgts = self.early(|g| {
            if let Some(Some((group, off0))) = contig
                && let Some(base) = g.p.groups[group as usize].start.add(&Lin::konst_of(64, off0 as u64))
            {
                let ptr = g.lin(&base, Ty::Ptr);
                let vecs = (n * elem.bits() as usize) / 128;
                return (0..vecs)
                    .map(|r| Some(g.push(Ty::V128, |dst| Inst::VecLoad { dst, ptr, off: (r * 16) as i32 })))
                    .collect();
            }
            let lane_val = |g: &mut Self, opt: Option<Id>| match opt {
                Some(id) => g.value(id, 0),
                None => g.splat_const(elem, 0),
            };
            match (n, elem) {
                (2, VecElem::I64) => {
                    if invs[0].is_none() && invs[1].is_none() {
                        vec![None]
                    } else {
                        let (s0, s1) = (lane_val(g, invs[0]), lane_val(g, invs[1]));
                        vec![Some(g.bin(VecElem::I64, VecBinOp::ZipLo, s0, s1))]
                    }
                }
                (4, VecElem::I64) => {
                    let lo = if invs[0].is_none() && invs[1].is_none() {
                        None
                    } else {
                        let (s0, s1) = (lane_val(g, invs[0]), lane_val(g, invs[1]));
                        Some(g.bin(VecElem::I64, VecBinOp::ZipLo, s0, s1))
                    };
                    let hi = if invs[2].is_none() && invs[3].is_none() {
                        None
                    } else {
                        let (s2, s3) = (lane_val(g, invs[2]), lane_val(g, invs[3]));
                        Some(g.bin(VecElem::I64, VecBinOp::ZipLo, s2, s3))
                    };
                    vec![lo, hi]
                }
                (4, VecElem::I32) => {
                    if invs[..4].iter().all(Option::is_none) {
                        vec![None]
                    } else {
                        let s: Vec<Val> = (0..4).map(|j| lane_val(g, invs[j])).collect();
                        let t02 = g.bin(VecElem::I32, VecBinOp::ZipLo, s[0], s[2]);
                        let t13 = g.bin(VecElem::I32, VecBinOp::ZipLo, s[1], s[3]);
                        vec![Some(g.bin(VecElem::I32, VecBinOp::ZipLo, t02, t13))]
                    }
                }
                _ => unreachable!(),
            }
        });
        self.bundle_tgts.insert((bid, invs), tgts.clone());
        tgts
    }

    /// Emits raw-vector XOR+OR lane differences for part `k` of `bundle_eq_mask`: lane `j` is 0 iff struct `j` == target.
    fn emit_bundle_eq_diff(&mut self, bid: u32, invs: [Option<Id>; 4], k: u32) -> Val {
        let (n, elem) = {
            let b = &self.p.bundles[bid as usize];
            (b.n, b.elem)
        };
        let tgts = self.bundle_eq_targets(bid, invs);
        let r: Vec<Val> = (0..n).map(|j| self.raw[&(bid, k * n + j)]).collect();
        let xor_opt = |g: &mut Self, v: Val, t: Option<Val>| match t {
            Some(t) => g.bin(elem, VecBinOp::Xor, v, t),
            None => v,
        };
        match (n, elem) {
            (4, VecElem::I64) => {
                let x0 = xor_opt(self, r[0], tgts[0]);
                let x1 = xor_opt(self, r[1], tgts[1]);
                let d0 = self.bin(VecElem::I64, VecBinOp::Or, x0, x1);
                let x2 = xor_opt(self, r[2], tgts[0]);
                let x3 = xor_opt(self, r[3], tgts[1]);
                let d1 = self.bin(VecElem::I64, VecBinOp::Or, x2, x3);
                let ev = self.bin(VecElem::I64, VecBinOp::UnzipEven, d0, d1);
                let od = self.bin(VecElem::I64, VecBinOp::UnzipOdd, d0, d1);
                self.bin(VecElem::I64, VecBinOp::Or, ev, od)
            }
            (2, VecElem::I64) => {
                let d0 = xor_opt(self, r[0], tgts[0]);
                let d1 = xor_opt(self, r[1], tgts[0]);
                let ev = self.bin(VecElem::I64, VecBinOp::UnzipEven, d0, d1);
                let od = self.bin(VecElem::I64, VecBinOp::UnzipOdd, d0, d1);
                self.bin(VecElem::I64, VecBinOp::Or, ev, od)
            }
            (4, VecElem::I32) => {
                let d0 = xor_opt(self, r[0], tgts[0]);
                let d1 = xor_opt(self, r[1], tgts[0]);
                let d2 = xor_opt(self, r[2], tgts[0]);
                let d3 = xor_opt(self, r[3], tgts[0]);
                let e01 = self.bin(VecElem::I64, VecBinOp::UnzipEven, d0, d1);
                let o01 = self.bin(VecElem::I64, VecBinOp::UnzipOdd, d0, d1);
                let p01 = self.bin(VecElem::I64, VecBinOp::Or, e01, o01);
                let e23 = self.bin(VecElem::I64, VecBinOp::UnzipEven, d2, d3);
                let o23 = self.bin(VecElem::I64, VecBinOp::UnzipOdd, d2, d3);
                let p23 = self.bin(VecElem::I64, VecBinOp::Or, e23, o23);
                let ev = self.bin(VecElem::I32, VecBinOp::UnzipEven, p01, p23);
                let od = self.bin(VecElem::I32, VecBinOp::UnzipOdd, p01, p23);
                self.bin(VecElem::I32, VecBinOp::Or, ev, od)
            }
            _ => unreachable!(),
        }
    }

    fn emit_bundle_eq(&mut self, bid: u32, invs: [Option<Id>; 4], negated: bool, k: u32) -> Val {
        let elem = self.p.bundles[bid as usize].elem;
        let diff = self.emit_bundle_eq_diff(bid, invs, k);
        let zero = self.splat_const(elem, 0);
        let eq = self.bin(elem, VecBinOp::CmEq, diff, zero);
        if negated { self.un(elem, VecUnOp::Not, eq) } else { eq }
    }

    /// Classifies 16 bytes against an arbitrary 2-nibble biclique-covered byte set in 6 NEON/SSSE3 ops using `VecTbl`.
    fn emit_byte_set(&mut self, x: Id, k: u32, lut_lo: [u8; 16], lut_hi: [u8; 16]) -> Val {
        self.need(VecOp::Tbl, VecElem::I8);
        let v = self.value(x, k);
        let mask_0f = self.splat_const(VecElem::I8, 0x0F);
        let lo = self.bin(VecElem::I8, VecBinOp::And, v, mask_0f);
        let hi = self.un(VecElem::I8, VecUnOp::UShrImm(4), v);
        let lo_tbl = self.konst(
            u64::from_le_bytes(lut_lo[..8].try_into().unwrap()),
            u64::from_le_bytes(lut_lo[8..].try_into().unwrap()),
        );
        let hi_tbl = self.konst(
            u64::from_le_bytes(lut_hi[..8].try_into().unwrap()),
            u64::from_le_bytes(lut_hi[8..].try_into().unwrap()),
        );
        let tlo = self.push(Ty::V128, |dst| Inst::VecTbl { dst, table: lo_tbl, idx: lo });
        let thi = self.push(Ty::V128, |dst| Inst::VecTbl { dst, table: hi_tbl, idx: hi });
        let hit = self.bin(VecElem::I8, VecBinOp::And, tlo, thi);
        let zero = self.splat_const(VecElem::I8, 0);
        self.bin(VecElem::I8, VecBinOp::CmGtU, hit, zero)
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
            /// True iff every lane is guaranteed non-positive (`-max..=0`), e.g. summed `0/-1` boolean masks.
            nonpos: bool,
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
            let (elem, minus, signed, nonpos, vals): (_, _, _, _, Vec<(Val, u64)>) = match g.at(n) {
                // One per lane where the mask (or its complement) is set; a mask is -1 there.
                Node::Select { elem, mask, t, f }
                    if matches!((g.as_konst(t), g.as_konst(f)), (Some(1), Some(0)) | (Some(0), Some(1))) =>
                {
                    let invert = g.as_konst(t) == Some(0);
                    let e = g.elem(mask).filter(|e| e.bits() < elem.bits()).unwrap_or(elem.to_int());
                    let mut v = Vec::new();
                    for k in 0..self.parts(e) {
                        let mut m = self.mask(mask, e, k);
                        if invert {
                            m = self.un(e, VecUnOp::Not, m);
                        }
                        v.push((self.only_active(m, e, k), 1));
                    }
                    (e, !neg, true, true, v)
                }
                // The bytes' counts are as good as the lanes'.
                Node::Un { elem, op: VecUnOp::Popcnt, a } => {
                    let mut v = Vec::new();
                    for k in 0..self.parts(elem) {
                        let x = self.value(a, k);
                        let x = self.only_active(x, elem, k);
                        v.push((self.un(VecElem::I8, VecUnOp::Popcnt, x), 8));
                    }
                    (VecElem::I8, neg, false, false, v)
                }
                // ARM64 NEON widening `I8 * I8 -> I32/I64` quantized dot product (`u8*u8`, `i8*i8`, AND mixed-sign `u8*i8`!):
                // fuses `MulWideLo/Hi + AddPairsWide + Add` into ONE `I32` vector per 16 bytes (halving live accumulators,
                // unlocking `uf=8` 128B/iter on ARM64, and collapsing 128 bytes of `u8*i8` bias into ONE `saddlp+shl #7`!).
                Node::Bin { elem: VecElem::I16, op: VecBinOp::Mul, a, b }
                    if r.elem.bits() >= 32
                        && supports(self.target, VecOp::Bin(VecBinOp::MulWideLoU), VecElem::I8)
                        && supports(self.target, VecOp::Bin(VecBinOp::MulWideLoS), VecElem::I8)
                        && supports(self.target, VecOp::Un(VecUnOp::AddPairsWideU), VecElem::I16)
                        && supports(self.target, VecOp::Un(VecUnOp::AddPairsWideS), VecElem::I16)
                        && self.i8_mul_pair(a, b).is_some() =>
                {
                    let (fa, sa, fb, sb) = self.i8_mul_pair(a, b).unwrap();
                    let parts8 = self.parts(VecElem::I8);
                    let mut v = Vec::with_capacity(parts8 as usize);
                    if sa == sb {
                        let (mul_lo, mul_hi, apw, max32) = if sa {
                            (VecBinOp::MulWideLoS, VecBinOp::MulWideHiS, VecUnOp::AddPairsWideS, 4u64 * 16_384)
                        } else {
                            (VecBinOp::MulWideLoU, VecBinOp::MulWideHiU, VecUnOp::AddPairsWideU, 4u64 * 65_025)
                        };
                        for k in 0..parts8 {
                            let va = self.i8_factor(fa, k);
                            let va = self.only_active(va, VecElem::I8, k);
                            let vb = self.i8_factor(fb, k);
                            let lo = self.bin(VecElem::I8, mul_lo, va, vb);
                            let hi = self.bin(VecElem::I8, mul_hi, va, vb);
                            let p0 = self.un(VecElem::I16, apw, lo);
                            let p1 = self.un(VecElem::I16, apw, hi);
                            let sum16 = self.bin(VecElem::I32, VecBinOp::Add, p0, p1);
                            v.push((sum16, max32));
                        }
                        (VecElem::I32, neg, sa, false, v)
                    } else {
                        // Exact 2-complement identity for ALL 65,536 `(u8, i8)` pairs:
                        // `u * s = ((u ^ 0x80) as i8) * s + (s << 7)`.
                        let (fu, fs) = if sa { (fb, fa) } else { (fa, fb) };
                        let bias_80 = self.splat_const(VecElem::I8, 0x80);
                        let mut bias_sum16: Option<Val> = None;
                        for k in 0..parts8 {
                            let vs = self.i8_factor(fs, k);
                            let vs = self.only_active(vs, VecElem::I8, k);
                            let vu = self.i8_factor(fu, k);
                            let vu_s = self.bin(VecElem::I8, VecBinOp::Xor, vu, bias_80);
                            let lo = self.bin(VecElem::I8, VecBinOp::MulWideLoS, vu_s, vs);
                            let hi = self.bin(VecElem::I8, VecBinOp::MulWideHiS, vu_s, vs);
                            let p0 = self.un(VecElem::I16, VecUnOp::AddPairsWideS, lo);
                            let p1 = self.un(VecElem::I16, VecUnOp::AddPairsWideS, hi);
                            let sum16 = self.bin(VecElem::I32, VecBinOp::Add, p0, p1);
                            v.push((sum16, 4u64 * 16_384));
                            let b16 = self.un(VecElem::I8, VecUnOp::AddPairsWideS, vs);
                            bias_sum16 = Some(match bias_sum16 {
                                None => b16,
                                Some(acc) => self.bin(VecElem::I16, VecBinOp::Add, acc, b16),
                            });
                        }
                        if let Some(b16) = bias_sum16 {
                            let b32 = self.un(VecElem::I16, VecUnOp::AddPairsWideS, b16);
                            let b_shift = self.un(VecElem::I32, VecUnOp::ShlImm(7), b32);
                            v[0].0 = self.bin(VecElem::I32, VecBinOp::Add, v[0].0, b_shift);
                            v[0].1 += (parts8 as u64) * 4 * 128 * 128;
                        }
                        (VecElem::I32, neg, true, false, v)
                    }
                }
                // Pure-SSE2 even/odd `I8 * I8 -> I16` widening dot product on x86_64 (no `MulWide(I8)` or `VecTbl` needed!):
                // computes `[a0*b0, a2*b2, ...]` and `[a1*b1, a3*b3, ...]` directly via shifts/masks + `pmullw`.
                Node::Bin { elem: VecElem::I16, op: VecBinOp::Mul, a, b }
                    if !supports(self.target, VecOp::Bin(VecBinOp::MulWideLoU), VecElem::I8)
                        && supports(self.target, VecOp::Bin(VecBinOp::Mul), VecElem::I16)
                        && self.i8_mul_pair(a, b).is_some() =>
                {
                    let (fa, sa, fb, sb) = self.i8_mul_pair(a, b).unwrap();
                    let out_signed = sa || sb || signed.unwrap_or(false);
                    let max = if out_signed { 1u64 << 15 } else { 255 * 255 };
                    let mut v = Vec::new();
                    for k in 0..self.parts(VecElem::I8) {
                        let va = self.i8_factor(fa, k);
                        let va = self.only_active(va, VecElem::I8, k);
                        let vb = self.i8_factor(fb, k);
                        let (ae, ao) = self.split_i8_to_i16(va, sa);
                        let (be, bo) = self.split_i8_to_i16(vb, sb);
                        let pe = self.bin(VecElem::I16, VecBinOp::Mul, ae, be);
                        let po = self.bin(VecElem::I16, VecBinOp::Mul, ao, bo);
                        v.push((pe, max));
                        v.push((po, max));
                    }
                    (VecElem::I16, neg, out_signed, false, v)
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
                    (e, neg, s, false, v)
                }
            };
            match pools.iter_mut().find(|p| (p.elem, p.signed, p.minus, p.nonpos) == (elem, signed, minus, nonpos)) {
                Some(p) => p.v.extend(vals),
                None => pools.push(Pool { elem, signed, minus, nonpos, v: vals }),
            }
        }
        let mut out = Vec::new();
        while let Some(i) = (0..pools.len()).min_by_key(|&i| pools[i].elem.bits()) {
            let Pool { elem, signed, minus, nonpos, v } = pools.swap_remove(i);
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
            let wide = elem.widen().expect("narrower than the sum");
            // On targets without native `AddPairsWideS` (x86_64!), negating a merged non-positive count vector once
            // (`[-k..0] -> [0..+k]`) switches all subsequent widenings from 6-op `AddPairsWideS` to 3-op `AddPairsWideU`!
            let (next_signed, next_minus, v): (bool, bool, Vec<(Val, u64)>) =
                if nonpos && !supports(self.target, VecOp::Un(VecUnOp::AddPairsWideS), elem) {
                    let v = sums
                        .into_iter()
                        .map(|(x, m)| {
                            let pos = self.un(elem, VecUnOp::Neg, x);
                            (self.un(elem, VecUnOp::AddPairsWideU, pos), 2 * m)
                        })
                        .collect();
                    (false, !minus, v)
                } else {
                    let op = if signed { VecUnOp::AddPairsWideS } else { VecUnOp::AddPairsWideU };
                    let v = sums.into_iter().map(|(x, m)| (self.un(elem, op, x), 2 * m)).collect();
                    (signed, minus, v)
                };
            match pools
                .iter_mut()
                .find(|p| (p.elem, p.signed, p.minus, p.nonpos) == (wide, next_signed, next_minus, false))
            {
                Some(p) => p.v.extend(v),
                None => pools.push(Pool { elem: wide, signed: next_signed, minus: next_minus, nonpos: false, v }),
            }
        }
        out
    }

    /// Matches `(a, b)` as two `I8`-extended factors (or one `I8` factor + fitting constant) for even/odd `I16` dot products.
    fn i8_mul_pair(&self, a: Id, b: Id) -> Option<(Factor, bool, Factor, bool)> {
        let g = &self.p.graph;
        let ext8 = |id: Id| match g.at(id) {
            Node::Conv { from: VecElem::I8, op: Conv::ZExt, a, .. } => Some((Factor::Of(a), false)),
            Node::Conv { from: VecElem::I8, op: Conv::SExt, a, .. } => Some((Factor::Of(a), true)),
            _ => None,
        };
        let const8 = |id: Id| -> Option<(Factor, bool)> {
            let k = g.as_konst(id)?;
            if k <= 0xFF {
                Some((Factor::Const(k), false))
            } else if sext(VecElem::I8, k) as u64 & 0xFFFF == k {
                Some((Factor::Const(k & 0xFF), true))
            } else {
                None
            }
        };
        match (ext8(a), ext8(b)) {
            (Some((fa, sa)), Some((fb, sb))) => Some((fa, sa, fb, sb)),
            (Some((fa, sa)), None) => {
                let (fb, sb) = const8(b)?;
                Some((fa, sa, fb, sb))
            }
            (None, Some((fb, sb))) => {
                let (fa, sa) = const8(a)?;
                Some((fa, sa, fb, sb))
            }
            _ => None,
        }
    }

    fn i8_factor(&mut self, f: Factor, k: u32) -> Val {
        match f {
            Factor::Of(n) => self.value(n, k),
            Factor::Const(c) => self.splat_const(VecElem::I8, c & 0xFF),
        }
    }

    /// Splits 16 `I8` lanes into two 8x`I16` vectors (even bytes and odd bytes), zero- or sign-extended using pure SSE2.
    fn split_i8_to_i16(&mut self, v: Val, signed: bool) -> (Val, Val) {
        if signed {
            let sh = self.un(VecElem::I16, VecUnOp::ShlImm(8), v);
            let ev = self.un(VecElem::I16, VecUnOp::SShrImm(8), sh);
            let od = self.un(VecElem::I16, VecUnOp::SShrImm(8), v);
            (ev, od)
        } else {
            let mask = self.splat_const(VecElem::I16, 0x00FF);
            let ev = self.bin(VecElem::I16, VecBinOp::And, v, mask);
            let od = self.un(VecElem::I16, VecUnOp::UShrImm(8), v);
            (ev, od)
        }
    }

    /// Adds (or multiplies) all lanes to `acc` in 100% bit-exact IEEE-754 scalar order while software-pipelining
    /// vector loads + term evaluation 1 part ahead so latency is hidden with <= 4 live `V128` registers even at `uf=8`.
    fn in_order(&mut self, r: &Red, op: FltBinOp, mut acc: Val, load_on_demand: bool) -> Val {
        let (elem, ty) = (r.elem, r.elem.scalar_ty());
        let n_parts = self.parts(elem);
        if n_parts == 0 {
            return acc;
        }
        let compute_part = |g: &mut Self, k: u32| -> Vec<Val> {
            if load_on_demand {
                for i in 0..g.p.accesses.len() {
                    let a = &g.p.accesses[i];
                    if a.used && !a.store && a.stride != Stride::Same {
                        let v = g.vload(a, k);
                        g.keep_load(a.elem, i as u32, k, v);
                    }
                }
            }
            r.terms.iter().rev().map(|t| g.value(t.0, k)).collect()
        };
        let mut cur = compute_part(self, 0);
        for k in 0..n_parts {
            let next = (k + 1 < n_parts).then(|| compute_part(self, k + 1));
            for lane in 0..elem.lanes() {
                for &vec in &cur {
                    let x = self.push(ty, |dst| Inst::VecExtract { dst, dst_ty: ty, elem, vec, lane });
                    let lhs = acc;
                    acc = self.push(ty, |dst| Inst::FltBin { dst, ty, op, lhs, rhs: x });
                }
            }
            if let Some(n) = next {
                cur = n;
            }
        }
        acc
    }

    /// Finishes all reductions, handling paired `(ArgExt, ArgIdx)` reductions together.
    fn finish_all(&mut self, done_accs: &[Val], inits: &[Val]) -> Vec<Val> {
        let mut results = vec![Val::INVALID; self.p.reds.len()];
        for (i, r) in self.p.reds.iter().enumerate() {
            match r.kind {
                RedKind::ArgIdx { .. } => {}
                RedKind::ArgExt { is_max, signed, strict, partner } => {
                    let p_idx = partner as usize;
                    let (fv, fi) = self.finish_argext(
                        r,
                        &self.p.reds[p_idx],
                        is_max,
                        signed,
                        strict,
                        done_accs[i],
                        done_accs[p_idx],
                        inits[p_idx],
                    );
                    results[i] = fv;
                    results[p_idx] = fi;
                }
                _ => {
                    results[i] = self.finish(r, done_accs[i], inits[i]);
                }
            }
        }
        results
    }

    /// Horizontally reduces paired `(win_val, win_k)` lanes with exact tie-breaking and reconstructs `best_idx`.
    #[allow(clippy::too_many_arguments)]
    fn finish_argext(
        &mut self,
        ext_r: &Red,
        idx_r: &Red,
        is_max: bool,
        signed: bool,
        strict: bool,
        win_val: Val,
        win_k: Val,
        init_idx: Val,
    ) -> (Val, Val) {
        let work_elem = argext_work_elem(ext_r.elem);
        let work_ty = work_elem.scalar_ty();
        let k_elem = work_elem.to_int();
        let k_ty = k_elem.scalar_ty();
        self.need(VecOp::Lane, work_elem);
        self.need(VecOp::Lane, k_elem);
        let mut best_v =
            self.push(work_ty, |dst| Inst::VecExtract { dst, dst_ty: work_ty, elem: work_elem, vec: win_val, lane: 0 });
        let mut best_k =
            self.push(k_ty, |dst| Inst::VecExtract { dst, dst_ty: k_ty, elem: k_elem, vec: win_k, lane: 0 });
        for lane in 1..work_elem.lanes() {
            let v = self.push(work_ty, |dst| Inst::VecExtract {
                dst,
                dst_ty: work_ty,
                elem: work_elem,
                vec: win_val,
                lane,
            });
            let k = self.push(k_ty, |dst| Inst::VecExtract { dst, dst_ty: k_ty, elem: k_elem, vec: win_k, lane });
            let (strict_better, eq) = if work_elem.is_float() {
                let cmp = if is_max { FCmpOp::Gt } else { FCmpOp::Lt };
                let sb = self.push(Ty::I8, |dst| Inst::FCmp { dst, ty: work_ty, op: cmp, lhs: v, rhs: best_v });
                let eq = self.push(Ty::I8, |dst| Inst::FCmp { dst, ty: work_ty, op: FCmpOp::Eq, lhs: v, rhs: best_v });
                (sb, eq)
            } else {
                let cmp = match (is_max, signed) {
                    (true, true) => ICmpOp::SGt,
                    (true, false) => ICmpOp::UGt,
                    (false, true) => ICmpOp::SLt,
                    (false, false) => ICmpOp::ULt,
                };
                let sb = self.push(Ty::I8, |dst| Inst::ICmp { dst, ty: work_ty, op: cmp, lhs: v, rhs: best_v });
                let eq = self.push(Ty::I8, |dst| Inst::ICmp { dst, ty: work_ty, op: ICmpOp::Eq, lhs: v, rhs: best_v });
                (sb, eq)
            };
            let tie_op = if strict { ICmpOp::ULt } else { ICmpOp::UGt };
            let tie_k = self.push(Ty::I8, |dst| Inst::ICmp { dst, ty: k_ty, op: tie_op, lhs: k, rhs: best_k });
            let tie = self.push(Ty::I8, |dst| Inst::IntBin { dst, ty: Ty::I8, op: IntBinOp::And, lhs: eq, rhs: tie_k });
            let pick = self.push(Ty::I8, |dst| Inst::IntBin {
                dst,
                ty: Ty::I8,
                op: IntBinOp::Or,
                lhs: strict_better,
                rhs: tie,
            });
            best_v = self.push(work_ty, |dst| Inst::Select { dst, ty: work_ty, cond: pick, tval: v, fval: best_v });
            best_k = self.push(k_ty, |dst| Inst::Select { dst, ty: k_ty, cond: pick, tval: k, fval: best_k });
        }
        let final_val = if ext_r.elem.bits() < work_elem.bits() {
            let dst_ty = ext_r.elem.scalar_ty();
            self.push(dst_ty, |dst| Inst::Trunc { dst, dst_ty, src_ty: work_ty, src: best_v })
        } else {
            best_v
        };
        let RedKind::ArgIdx { iv, conv, iv_elem, .. } = idx_r.kind else {
            unreachable!("ArgExt partner must be ArgIdx")
        };
        let k64 = if k_ty == Ty::I64 {
            best_k
        } else {
            self.push(Ty::I64, |dst| Inst::ZExt { dst, dst_ty: Ty::I64, src_ty: k_ty, src: best_k })
        };
        let is_zero = self.push(Ty::I8, |dst| Inst::ICmpImm { dst, ty: Ty::I64, op: ICmpOp::Eq, lhs: k64, imm: 0 });
        let iter_idx = self.int_imm(IntBinOp::Sub, k64, 1);
        let rec = self.p.ivs[iv as usize];
        let iv_ty = iv_elem.scalar_ty();
        let iv_start = self.lin(&rec.start, iv_ty);
        let raw_iv = self.advance(iv_start, &rec, iter_idx);
        let idx_ty = idx_r.elem.scalar_ty();
        let cand_idx = match conv {
            None => raw_iv,
            Some(Conv::ZExt) => self.push(idx_ty, |dst| Inst::ZExt { dst, dst_ty: idx_ty, src_ty: iv_ty, src: raw_iv }),
            Some(Conv::SExt) => self.push(idx_ty, |dst| Inst::SExt { dst, dst_ty: idx_ty, src_ty: iv_ty, src: raw_iv }),
            Some(Conv::Trunc) => {
                self.push(idx_ty, |dst| Inst::Trunc { dst, dst_ty: idx_ty, src_ty: iv_ty, src: raw_iv })
            }
            Some(_) => {
                self.bad = true;
                init_idx
            }
        };
        let final_idx =
            self.push(idx_ty, |dst| Inst::Select { dst, ty: idx_ty, cond: is_zero, tval: init_idx, fval: cand_idx });
        (final_val, final_idx)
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
        } else if supports(self.target, VecOp::Ext, elem) && !(op == VecBinOp::Mul && elem == VecElem::I64) {
            // Halves together, then quarters, ...
            let mut v = acc;
            let mut bytes = 8;
            while bytes >= elem.bits() as u8 / 8 {
                let w = self.push(Ty::V128, |dst| Inst::VecExt { dst, lo: v, hi: v, amt: bytes });
                v = self.bin(elem, op, v, w);
                bytes /= 2;
            }
            self.need(VecOp::Lane, elem);
            self.push(ty, |dst| Inst::VecExtract { dst, dst_ty: ty, elem, vec: v, lane: 0 })
        } else {
            // Targets without `VecExt` (e.g. x86_64): extract lanes once in the epilogue and fold.
            self.need(VecOp::Lane, elem);
            let mut x = self.push(ty, |dst| Inst::VecExtract { dst, dst_ty: ty, elem, vec: acc, lane: 0 });
            for lane in 1..elem.lanes() {
                let y = self.push(ty, |dst| Inst::VecExtract { dst, dst_ty: ty, elem, vec: acc, lane });
                x = self.scalar(op, ty, x, y);
            }
            x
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

/// Synthesizes a 2-nibble `(lut_lo, lut_hi)` biclique cover for a boolean tree of byte comparisons against
/// constants on a single `I8` value `x` (including widened `ZExt`/`SExt` `Switch` scrutinees, Wave 115 range-fused
/// `(b - lo) <=u span`, case-folding `(b | 0x20) - b'a' <=u 25`, and 64-bit bitmask checks!).
fn byte_set_mask(g: &Graph, root: Id) -> Option<(Id, [u8; 16], [u8; 16])> {
    fn peel_val(g: &Graph, n: Id, var: &mut Option<Id>, has_arith: &mut bool, depth: u32) -> bool {
        if depth == 0 {
            return false;
        }
        match g.at(n) {
            Node::Const { elem, .. } if !elem.is_float() => true,
            Node::Conv { from, to, op: Conv::ZExt | Conv::SExt | Conv::Trunc, a }
                if !from.is_float() && !to.is_float() =>
            {
                peel_val(g, a, var, has_arith, depth - 1)
            }
            Node::Un {
                elem,
                op: VecUnOp::Not | VecUnOp::Neg | VecUnOp::ShlImm(_) | VecUnOp::UShrImm(_) | VecUnOp::SShrImm(_),
                a,
            } if !elem.is_float() => {
                *has_arith = true;
                peel_val(g, a, var, has_arith, depth - 1)
            }
            Node::Bin {
                elem,
                op:
                    VecBinOp::Add
                    | VecBinOp::Sub
                    | VecBinOp::And
                    | VecBinOp::Or
                    | VecBinOp::Xor
                    | VecBinOp::Shl
                    | VecBinOp::LShr
                    | VecBinOp::AShr,
                a,
                b,
            } if !elem.is_float() => {
                *has_arith = true;
                match (g.as_konst(a), g.as_konst(b)) {
                    (None, Some(_)) => peel_val(g, a, var, has_arith, depth - 1),
                    (Some(_), None) => peel_val(g, b, var, has_arith, depth - 1),
                    _ => false,
                }
            }
            _ if g.elem(n) == Some(VecElem::I8) => {
                if var.is_some_and(|v| v != n) {
                    return false;
                }
                *var = Some(n);
                true
            }
            _ => false,
        }
    }
    fn inspect(g: &Graph, n: Id, var: &mut Option<Id>, cmps: &mut u32, has_arith: &mut bool, budget: &mut u32) -> bool {
        if *budget == 0 {
            return false;
        }
        *budget -= 1;
        match g.at(n) {
            Node::True | Node::False => true,
            Node::Not(a) => inspect(g, a, var, cmps, has_arith, budget),
            Node::And(a, b) | Node::Or(a, b) => {
                inspect(g, a, var, cmps, has_arith, budget) && inspect(g, b, var, cmps, has_arith, budget)
            }
            Node::Cmp { elem, op, a, b } if !elem.is_float() => {
                if op != Cmp::Eq {
                    *has_arith = true;
                }
                let expr = match (g.as_konst(a), g.as_konst(b)) {
                    (None, Some(_)) => a,
                    (Some(_), None) => b,
                    _ => return false,
                };
                if !peel_val(g, expr, var, has_arith, 6) {
                    return false;
                }
                *cmps += 1;
                true
            }
            _ => false,
        }
    }
    fn eval_val(g: &Graph, n: Id, x: Id, byte: u8) -> u64 {
        if n == x {
            return byte as u64;
        }
        match g.at(n) {
            Node::Const { elem, bits } => bits & lane_mask(elem),
            Node::Conv { from, to, op, a } => {
                let v = eval_val(g, a, x, byte) & lane_mask(from);
                match op {
                    Conv::ZExt | Conv::Trunc => v & lane_mask(to),
                    Conv::SExt => (sext(from, v) as u64) & lane_mask(to),
                    _ => unreachable!(),
                }
            }
            Node::Un { elem, op, a } => {
                let v = eval_val(g, a, x, byte) & lane_mask(elem);
                let out = match op {
                    VecUnOp::Not => !v,
                    VecUnOp::Neg => v.wrapping_neg(),
                    VecUnOp::ShlImm(k) => v.wrapping_shl(k as u32),
                    VecUnOp::UShrImm(k) => v.wrapping_shr(k as u32),
                    VecUnOp::SShrImm(k) => (sext(elem, v) >> (k as u32)) as u64,
                    _ => unreachable!(),
                };
                out & lane_mask(elem)
            }
            Node::Bin { elem, op, a, b } => {
                let (l, r) = (eval_val(g, a, x, byte) & lane_mask(elem), eval_val(g, b, x, byte) & lane_mask(elem));
                let sh = (r as u32) & (elem.bits() - 1);
                let out = match op {
                    VecBinOp::Add => l.wrapping_add(r),
                    VecBinOp::Sub => l.wrapping_sub(r),
                    VecBinOp::And => l & r,
                    VecBinOp::Or => l | r,
                    VecBinOp::Xor => l ^ r,
                    VecBinOp::Shl => l.wrapping_shl(sh),
                    VecBinOp::LShr => l.wrapping_shr(sh),
                    VecBinOp::AShr => (sext(elem, l) >> sh) as u64,
                    _ => unreachable!(),
                };
                out & lane_mask(elem)
            }
            _ => unreachable!(),
        }
    }
    fn eval(g: &Graph, n: Id, x: Id, byte: u8) -> bool {
        match g.at(n) {
            Node::True => true,
            Node::False => false,
            Node::Not(a) => !eval(g, a, x, byte),
            Node::And(a, b) => eval(g, a, x, byte) && eval(g, b, x, byte),
            Node::Or(a, b) => eval(g, a, x, byte) || eval(g, b, x, byte),
            Node::Cmp { elem, op, a, b } => {
                let (lhs, rhs) = (eval_val(g, a, x, byte) & lane_mask(elem), eval_val(g, b, x, byte) & lane_mask(elem));
                match op {
                    Cmp::Eq => lhs == rhs,
                    Cmp::Gt => sext(elem, lhs) > sext(elem, rhs),
                    Cmp::Ge => sext(elem, lhs) >= sext(elem, rhs),
                    Cmp::GtU => lhs > rhs,
                    Cmp::GeU => lhs >= rhs,
                }
            }
            _ => unreachable!(),
        }
    }
    let (mut var, mut cmps, mut has_arith, mut budget) = (None, 0u32, false, 512u32);
    if !inspect(g, root, &mut var, &mut cmps, &mut has_arith, &mut budget) {
        return None;
    }
    if cmps < 4 && !(cmps >= 3 && has_arith) {
        return None;
    }
    let x = var?;
    let mut bs = crate::prefetch::ByteSet::EMPTY;
    for b in 0..256usize {
        if eval(g, root, x, b as u8) {
            bs.insert(b as u8);
        }
    }
    let lut = crate::prefetch::NibbleLut::synthesize(&bs)?;
    lut.verify_exact(&bs).then_some((x, lut.lut_lo, lut.lut_hi))
}
