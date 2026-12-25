//! Straight-line vectorization: where a block stores to neighbouring places, the values stored are computed as lanes of
//! vectors, if that takes fewer instructions.
//!
//! [`segment`] cuts a block into stretches without calls and finds out which instructions must stay in order. For a run
//! of neighbouring stores [`tree`] goes from the stored values back to what they are computed from: where all lanes do
//! the same operation it becomes one vector operation, and loads of neighbouring places become one vector load. It
//! ends at constants, at values that are the same in all lanes, and where lanes have to be put together one by one.
//! [`emit`] writes the vector instructions, in an order that keeps every value before its uses and every two accesses
//! that may touch the same byte as they were.
//!
//! [`fill`] does arrays with the same value everywhere.
mod emit;
mod fill;
mod segment;
mod tree;

use crate::OptTarget;
use crate::ir::{BlockId, DomTree, FCmpOp, FltBinOp, ICmpOp, Inst, IntBinOp, SsaFn, Terminator, Ty, Val, VecBinOp, VecElem};
use crate::loops::{LoopForest, NONE};
use crate::scev::{Atom, Defs, Lin};
use segment::{Segment, Values, View};
use tree::{Arg, OrdArg, OrdOp, Tree};

/// Vectorizes straight-line code where that pays. Returns how many runs of stores and filled arrays.
pub fn run(f: &mut SsaFn, target: OptTarget) -> usize {
    let filled = crate::check::pass(f, "vectorize.fill", |f| fill::run(f, target));
    filled + runs_of_stores(f, target)
}

fn runs_of_stores(f: &mut SsaFn, target: OptTarget) -> usize {
    if !f.blocks.iter().any(|b| has_seed(b.insts.iter())) {
        return 0;
    }
    crate::check::pass(f, "vectorize.straight", |f| {
        let said = crate::dump::wanted().is_some_and(|w| f.name.contains(w));
        let done = straight(f, target, 1, &mut |f, b, lanes, gain| {
            if said {
                eprintln!("straight {} bb{b}: {lanes} lanes, {gain:?}", f.name);
            }
        });
        if done > 0 {
            crate::gvn::dce(f);
        }
        done
    })
}

fn is_store(i: &Inst) -> bool {
    matches!(i, Inst::Store { .. } | Inst::StoreIdx { .. } | Inst::SlotStore { .. })
}

/// How many instructions are looked at again after changes, in one function: in very large blocks the rest stays as it is.
const WORK: usize = 1 << 26;

/// How often every value is used.
fn all_uses(f: &SsaFn) -> Vec<u32> {
    let mut uses = vec![0u32; f.val_ty.len()];
    for b in &f.blocks {
        b.phis.iter().flat_map(|p| &p.args).for_each(|a| uses[a.1.index()] += 1);
        b.insts.iter().for_each(|i| i.for_each_use(|v| uses[v.index()] += 1));
        b.term.for_each_use(|v| uses[v.index()] += 1);
    }
    uses
}

fn is_load(i: &Inst) -> bool {
    matches!(i, Inst::Load { .. } | Inst::LoadIdx { .. } | Inst::SlotLoad { .. })
}

fn is_red_op(op: IntBinOp) -> Option<VecBinOp> {
    match op {
        IntBinOp::Add => Some(VecBinOp::Add),
        IntBinOp::Mul => Some(VecBinOp::Mul),
        IntBinOp::And => Some(VecBinOp::And),
        IntBinOp::Or => Some(VecBinOp::Or),
        IntBinOp::Xor => Some(VecBinOp::Xor),
        _ => None,
    }
}

/// Whether the block has a store run or a load-backed integer reduction tree worth scanning.
fn has_seed<'a>(insts: impl Iterator<Item = &'a Inst>) -> bool {
    let (mut n_stores, mut n_loads, mut has_red) = (0u32, 0u32, false);
    for i in insts {
        if is_store(i) {
            n_stores += 1;
            if n_stores >= 2 {
                return true;
            }
        } else if is_load(i) {
            n_loads += 1;
        } else if let Inst::IntBin { op, .. } = *i
            && is_red_op(op).is_some()
        {
            has_red = true;
        } else if matches!(i, Inst::Select { .. } | Inst::FltBin { op: FltBinOp::FAdd | FltBinOp::FMul, .. }) {
            has_red = true;
        }
        if has_red && n_loads >= 2 {
            return true;
        }
    }
    false
}

/// What tells one place in a segment from the others while it changes.
type Seed = (Option<u32>, Vec<(Atom, u64)>, u64, usize);

/// Hears of each tree: the block, how many lanes, what it saves (`None`: there is no tree).
type Said<'a> = dyn FnMut(&SsaFn, usize, usize, Option<i32>) + 'a;

/// [`run`] with trees that save at least `least` half instructions.
fn straight(f: &mut SsaFn, target: OptTarget, least: i32, said: &mut Said) -> usize {
    let (dom, preds) = DomTree::compute_with_preds(f);
    let forest = LoopForest::build(f, &dom, &preds);
    let mut vals = Values::default();
    // Both for the whole function: what a change makes different is corrected.
    let (mut defs, mut uses) = (Defs::new(f), all_uses(f));
    let (mut done, mut work) = (0, 0);
    for b in 0..f.blocks.len() {
        if f.blocks[b].is_cold || !has_seed(f.blocks[b].insts.iter()) || dom.rpo_idx[b] == u32::MAX {
            continue;
        }
        let pre = before_loops(f, &forest, &preds, b);
        let mut start = 0;
        while start < f.blocks[b].insts.len() {
            // Exhaust full-width 16B (and 32B interleave / reduction) trees across rounds BEFORE allowing sub-16B
            // partial-vector stores to split a full-width store run whose inputs were just vectorized!
            let mut next = start + 1;
            for full_only in [true, false] {
                for _ in 0..4 {
                    let mut tried: Vec<Seed> = Vec::new();
                    let mut changed = false;
                    loop {
                        let w = View { f, defs: &defs, preds: &preds };
                        let mut seg = Segment::new(&w, &mut vals, b, start);
                        next = seg.end.max(start) + 1;
                        let at = (pre, &dom);
                        let Some(plan) =
                            pick(&w, &uses, &mut vals, &mut seg, target, at, least, full_only, &mut tried, said)
                        else {
                            break;
                        };
                        let (from, len) = (seg.start, f.blocks[b].insts.len());
                        let early = pre.map(|p| (p, f.blocks[p.index()].insts.len()));
                        let old = &f.blocks[b].insts[from..seg.end];
                        old.iter().for_each(|i| i.for_each_use(|v| uses[v.index()] -= 1));
                        emit::write(f, (&defs, &preds), &seg, &plan, pre);
                        uses.resize(f.val_ty.len(), 0);
                        let end = seg.end + f.blocks[b].insts.len() - len;
                        let mut new = f.blocks[b].insts[from..end].iter().collect::<Vec<_>>();
                        defs.again(f, BlockId(b as u32), from);
                        if let Some((p, n)) = early {
                            new.extend(&f.blocks[p.index()].insts[n..]);
                            defs.again(f, p, n);
                        }
                        new.into_iter().for_each(|i| i.for_each_use(|v| uses[v.index()] += 1));
                        debug_assert!(f.val_ty.len() > 4096 || uses == all_uses(f));
                        work += len;
                        if work > WORK {
                            return done + 1;
                        }
                        debug_assert!(f.verify().is_ok(), "{:?}\n{}", f.verify(), crate::dump::text(f));
                        changed = true;
                        done += 1;
                    }
                    if !changed {
                        break;
                    }
                }
            }
            start = next;
        }
    }
    done
}

/// The next run of stores in `seg` whose tree pays.
#[allow(clippy::too_many_arguments)]
fn pick(
    w: &View,
    uses: &[u32],
    vals: &mut Values,
    seg: &mut Segment,
    target: OptTarget,
    pre: (Option<BlockId>, &DomTree),
    least: i32,
    full_only: bool,
    tried: &mut Vec<Seed>,
    said: &mut Said,
) -> Option<emit::Plan> {
    let runs = runs(w, seg);
    let reds = reduce_seeds(w, seg, uses);
    let flt_reds = flt_reduce_seeds(w, seg, uses);
    if runs.is_empty() && reds.is_empty() && flt_reds.is_empty() {
        return None;
    }
    seg.order(w, vals);
    let min_bytes = if full_only { 16 } else { 4 };
    for r in &runs {
        // The most lanes first, from every start.
        let one = 16 / r.size as usize;
        // For `4x f64` / `4x i64` (`2x V128` = 32B), try a unified dual-vector tree first so shared splats/constants
        // are amortized once and ARM64 pairs `ldp q / stp q` across all 4 lanes!
        if full_only && one == 2 && r.at.len() >= 4 {
            for s in 0..(r.at.len() + 1).saturating_sub(4) {
                let at = &r.at[s..s + 4];
                let seed = (r.slot, r.lin.terms().to_vec(), at[0].0 as u64, 400);
                if tried.contains(&seed) {
                    continue;
                }
                tried.push(seed);
                let mut t = Tree::new(w, seg, uses, target, pre);
                let gain = t.grow_wide2(at.iter().map(|x| x.1).collect()).map(|()| t.gain());
                said(w.f, seg.block, 4, gain);
                if gain.is_some_and(|g| g >= least) {
                    return Some(emit::plan(t));
                }
            }
        }
        let mut lanes = one;
        while lanes >= 2 && lanes * r.size as usize >= min_bytes {
            for s in 0..(r.at.len() + 1).saturating_sub(lanes) {
                let at = &r.at[s..s + lanes];
                let seed = (r.slot, r.lin.terms().to_vec(), at[0].0 as u64, lanes);
                if tried.contains(&seed) {
                    continue;
                }
                tried.push(seed);
                let mut t = Tree::new(w, seg, uses, target, pre);
                let gain = t.grow(at.iter().map(|x| x.1).collect()).map(|()| t.gain());
                said(w.f, seg.block, lanes, gain);
                if gain.is_some_and(|g| g >= least) {
                    return Some(emit::plan(t));
                }
            }
            // Right after full-width contiguous tries fail, try stride-2 (32B) & stride-4 (64B) AoS interleaved stores!
            if lanes == one && one >= 2 && r.at.len() >= 2 * one {
                let two = 2 * one;
                for s in 0..(r.at.len() + 1).saturating_sub(two) {
                    let at = &r.at[s..s + two];
                    let seed = (r.slot, r.lin.terms().to_vec(), at[0].0 as u64, two);
                    if tried.contains(&seed) {
                        continue;
                    }
                    tried.push(seed);
                    let mut t = Tree::new(w, seg, uses, target, pre);
                    let gain = t.grow_interleave2(at.iter().map(|x| x.1).collect()).map(|()| t.gain());
                    said(w.f, seg.block, two, gain);
                    if gain.is_some_and(|g| g >= least) {
                        return Some(emit::plan(t));
                    }
                }
                let four = 4 * one;
                if r.at.len() >= four {
                    for s in 0..(r.at.len() + 1).saturating_sub(four) {
                        let at = &r.at[s..s + four];
                        let seed = (r.slot, r.lin.terms().to_vec(), at[0].0 as u64, four);
                        if tried.contains(&seed) {
                            continue;
                        }
                        tried.push(seed);
                        let mut t = Tree::new(w, seg, uses, target, pre);
                        let gain = t.grow_interleave4(at.iter().map(|x| x.1).collect()).map(|()| t.gain());
                        said(w.f, seg.block, four, gain);
                        if gain.is_some_and(|g| g >= least) {
                            return Some(emit::plan(t));
                        }
                    }
                }
            }
            lanes /= 2;
        }
    }
    for red in reds {
        let lanes = red.leaves.len();
        let seed = (Some(u32::MAX), Vec::new(), red.members[0] as u64, lanes);
        if tried.contains(&seed) {
            continue;
        }
        tried.push(seed);
        let mut t = Tree::new(w, seg, uses, target, pre);
        let gain = t.grow_reduce(red.op, red.elem, red.members, red.leaves).map(|()| t.gain());
        said(w.f, seg.block, lanes, gain);
        if gain.is_some_and(|g| g >= least) {
            return Some(emit::plan(t));
        }
    }
    for red in flt_reds {
        let lanes = red.leaves.len();
        let seed = (Some(u32::MAX - 1), Vec::new(), red.members[0] as u64, lanes);
        if tried.contains(&seed) {
            continue;
        }
        tried.push(seed);
        let mut t = Tree::new(w, seg, uses, target, pre);
        let gain = t.grow_ordered_reduce(red.op, red.elem, red.members, red.leaves, red.steps).map(|()| t.gain());
        said(w.f, seg.block, lanes, gain);
        if gain.is_some_and(|g| g >= least) {
            return Some(emit::plan(t));
        }
    }
    None
}

struct ReduceSeed {
    op: VecBinOp,
    elem: VecElem,
    members: Vec<u32>,
    leaves: Vec<Arg>,
}

/// Extracts a horizontal-reduction node (`IntBin` or `Select(ICmp)` `Min`/`Max`) at segment index `idx`.
fn red_node(w: &View, seg: &Segment, insts: &[Inst], uses: &[u32], idx: usize) -> Option<(Ty, VecBinOp, Val, Val, Option<u32>)> {
    match insts[idx] {
        Inst::IntBin { ty, op, lhs, rhs, .. } if ty != Ty::Ptr => Some((ty, is_red_op(op)?, lhs, rhs, None)),
        Inst::Select { ty, cond, tval, fval, .. } if ty != Ty::Ptr && ty != Ty::I64 && uses[cond.index()] == 1 => {
            let cj = seg.find(w.defs, cond)?;
            let Inst::ICmp { ty: cty, op, lhs, rhs, .. } = insts[cj as usize] else { return None };
            if cty != ty {
                return None;
            }
            let vop = match (op, tval == lhs && fval == rhs, fval == lhs && tval == rhs) {
                (ICmpOp::SLt | ICmpOp::SLe, true, _) | (ICmpOp::SGt | ICmpOp::SGe, _, true) => VecBinOp::MinS,
                (ICmpOp::SGt | ICmpOp::SGe, true, _) | (ICmpOp::SLt | ICmpOp::SLe, _, true) => VecBinOp::MaxS,
                (ICmpOp::ULt | ICmpOp::ULe, true, _) | (ICmpOp::UGt | ICmpOp::UGe, _, true) => VecBinOp::MinU,
                (ICmpOp::UGt | ICmpOp::UGe, true, _) | (ICmpOp::ULt | ICmpOp::ULe, _, true) => VecBinOp::MaxU,
                _ => return None,
            };
            Some((ty, vop, lhs, rhs, Some(cj)))
        }
        _ => None,
    }
}

/// Finds horizontal integer reduction trees (`Add`/`Mul`/`And`/`Or`/`Xor`/`Min`/`Max`) whose leaves fill `1x` or `2x V128`.
fn reduce_seeds(w: &View, seg: &Segment, uses: &[u32]) -> Vec<ReduceSeed> {
    let insts = &w.f.blocks[seg.block].insts[seg.start..seg.end];
    if seg.accesses.iter().filter(|a| !a.store).nth(1).is_none() {
        return Vec::new();
    }
    // Mark instructions already consumed as a child of a same-(ty, op) reduction node in this segment.
    let mut consumed = vec![false; insts.len()];
    for idx in 0..insts.len() {
        let Some((ty, vop, lhs, rhs, parent_cj)) = red_node(w, seg, insts, uses, idx) else { continue };
        let need_uses = if parent_cj.is_some() { 2 } else { 1 };
        if parent_cj.is_some() && lhs == rhs {
            continue;
        }
        for v in [lhs, rhs] {
            if let Some(j) = seg.find(w.defs, v)
                && uses[v.index()] == need_uses
                && red_node(w, seg, insts, uses, j as usize).is_some_and(|(t2, o2, ..)| t2 == ty && o2 == vop)
            {
                consumed[j as usize] = true;
            }
        }
    }
    let mut out = Vec::new();
    for idx in 0..insts.len() {
        if consumed[idx] {
            continue;
        }
        let Some((ty, vop, lhs, rhs, root_cj)) = red_node(w, seg, insts, uses, idx) else { continue };
        if root_cj.is_some() && lhs == rhs {
            continue;
        }
        let Some(elem) = VecElem::of(ty) else { continue };
        let one = 128 / elem.bits() as usize;
        let max_need = 2 * one;
        let mut members = vec![idx as u32];
        if let Some(cj) = root_cj {
            members.push(cj);
        }
        let need_uses = if root_cj.is_some() { 2 } else { 1 };
        let mut n_ops = 1usize;
        let mut leaves: Vec<Val> = Vec::new();
        let mut stack = vec![rhs, lhs];
        while let Some(v) = stack.pop() {
            if leaves.len() + stack.len() > max_need + 1 {
                break;
            }
            if let Some(j) = seg.find(w.defs, v)
                && !members.contains(&j)
                && uses[v.index()] == need_uses
                && let Some((t2, o2, l2, r2, cj)) = red_node(w, seg, insts, uses, j as usize)
                && t2 == ty
                && o2 == vop
                && (cj.is_none() || l2 != r2)
                && cj.is_none_or(|c| !members.contains(&c))
            {
                members.push(j);
                if let Some(c) = cj {
                    members.push(c);
                }
                n_ops += 1;
                stack.push(r2);
                stack.push(l2);
            } else {
                leaves.push(v);
            }
        }
        if (leaves.len() != one && leaves.len() != max_need) || n_ops != leaves.len() - 1 {
            continue;
        }
        // Require at least 2 leaves defined inside the segment so we don't try pure external gathers, and never
        // re-seed a reduction whose leaves are already `VecExtract`s of a single vector (avoids re-folding an extract fallback).
        if leaves.iter().filter(|&&v| seg.find(w.defs, v).is_some()).count() < 2 {
            continue;
        }
        if let Some(Inst::VecExtract { vec: v0, .. }) = w.defs.inst(w.f, leaves[0])
            && leaves.iter().all(|&v| matches!(w.defs.inst(w.f, v), Some(Inst::VecExtract { vec, .. }) if vec == v0))
        {
            continue;
        }
        // Sort leaves by their underlying load offset (checking both sides of commutative ops) so out-of-order sums
        // and 32B (`4x u64`) XOR-OR struct comparisons pack into contiguous `1x`/`2x V128` loads!
        fn load_key(w: &View, seg: &Segment, insts: &[Inst], v: Val, depth: u8) -> Option<(Option<u32>, i64)> {
            if depth == 0 {
                return None;
            }
            let j = seg.find(w.defs, v)?;
            match insts[j as usize] {
                Inst::Load { .. } | Inst::LoadIdx { .. } | Inst::SlotLoad { .. } => {
                    let a = seg.access(j)?;
                    Some((a.place.slot, a.place.lin.c as i64))
                }
                Inst::IntBin { op, lhs, rhs, .. } => {
                    let lk = load_key(w, seg, insts, lhs, depth - 1);
                    if matches!(op, IntBinOp::Add | IntBinOp::Mul | IntBinOp::And | IntBinOp::Or | IntBinOp::Xor) {
                        let rk = load_key(w, seg, insts, rhs, depth - 1);
                        match (lk, rk) {
                            (Some(a), Some(b)) => Some(a.min(b)),
                            (a, b) => a.or(b),
                        }
                    } else {
                        lk
                    }
                }
                Inst::IntBinImm { lhs, .. }
                | Inst::IntUn { src: lhs, .. }
                | Inst::ZExt { src: lhs, .. }
                | Inst::SExt { src: lhs, .. }
                | Inst::Trunc { src: lhs, .. }
                | Inst::Copy { src: lhs, .. }
                | Inst::Bitcast { src: lhs, .. } => load_key(w, seg, insts, lhs, depth - 1),
                _ => None,
            }
        }
        let keys: Vec<Option<(Option<u32>, i64)>> = leaves.iter().map(|&v| load_key(w, seg, insts, v, 4)).collect();
        if keys.iter().all(|k| k.is_some()) {
            let mut order: Vec<(usize, (Option<u32>, i64))> =
                keys.into_iter().enumerate().map(|(i, k)| (i, k.unwrap())).collect();
            order.sort_by_key(|x| x.1);
            leaves = order.into_iter().map(|(i, _)| leaves[i]).collect();
        }
        out.push(ReduceSeed {
            op: vop,
            elem,
            members,
            leaves: leaves.into_iter().map(Arg::Val).collect(),
        });
    }
    out
}

struct FltReduceSeed {
    op: OrdOp,
    elem: VecElem,
    members: Vec<u32>,
    leaves: Vec<Arg>,
    steps: Vec<(OrdArg, OrdArg)>,
}

/// Finds horizontal floating-point `FAdd`/`FMul`/`FMin`/`FMax` reduction trees (`1x` or `2x V128` leaves, e.g. 4D dot
/// products and horizontal float min/max) while preserving the exact IEEE-754 binary tree topology and operand order!
fn flt_reduce_seeds(w: &View, seg: &Segment, uses: &[u32]) -> Vec<FltReduceSeed> {
    let insts = &w.f.blocks[seg.block].insts[seg.start..seg.end];
    if seg.accesses.iter().filter(|a| !a.store).nth(1).is_none() {
        return Vec::new();
    }
    let flt_node = |idx: usize| -> Option<(Ty, OrdOp, Val, Val, Option<u32>)> {
        match insts[idx] {
            Inst::FltBin { ty: ty @ (Ty::F32 | Ty::F64), op: op @ (FltBinOp::FAdd | FltBinOp::FMul), lhs, rhs, .. } => {
                Some((ty, OrdOp::Flt(op), lhs, rhs, None))
            }
            Inst::Select { ty: ty @ (Ty::F32 | Ty::F64), cond, tval, fval, .. } if uses[cond.index()] == 1 => {
                let cj = seg.find(w.defs, cond)?;
                let Inst::FCmp {
                    ty: cty,
                    op: cmp @ (FCmpOp::Lt | FCmpOp::Le | FCmpOp::Gt | FCmpOp::Ge),
                    lhs,
                    rhs,
                    ..
                } = insts[cj as usize]
                else {
                    return None;
                };
                if cty != ty || lhs == rhs {
                    return None;
                }
                let swap = if tval == lhs && fval == rhs {
                    false
                } else if tval == rhs && fval == lhs {
                    true
                } else {
                    return None;
                };
                Some((ty, OrdOp::FMinMax(cmp, swap), lhs, rhs, Some(cj)))
            }
            _ => None,
        }
    };
    let mut consumed = vec![false; insts.len()];
    for idx in 0..insts.len() {
        let Some((ty, op, lhs, rhs, parent_cj)) = flt_node(idx) else { continue };
        let need_uses = if parent_cj.is_some() { 2 } else { 1 };
        for v in [lhs, rhs] {
            if let Some(j) = seg.find(w.defs, v)
                && uses[v.index()] == need_uses
                && flt_node(j as usize).is_some_and(|(t2, o2, ..)| t2 == ty && o2 == op)
            {
                consumed[j as usize] = true;
            }
        }
    }
    #[derive(Clone, Copy)]
    enum RawArg {
        Leaf(usize),
        Step(u8),
    }
    #[allow(clippy::too_many_arguments)]
    fn collect(
        w: &View,
        seg: &Segment,
        uses: &[u32],
        ty: Ty,
        op: OrdOp,
        need_uses: u32,
        v: Val,
        max_leaves: usize,
        members: &mut Vec<u32>,
        leaves: &mut Vec<Val>,
        steps: &mut Vec<(RawArg, RawArg)>,
        flt_node: &dyn Fn(usize) -> Option<(Ty, OrdOp, Val, Val, Option<u32>)>,
    ) -> Option<RawArg> {
        if leaves.len() > max_leaves {
            return None;
        }
        if let Some(j) = seg.find(w.defs, v)
            && !members.contains(&j)
            && uses[v.index()] == need_uses
            && let Some((t2, o2, lhs, rhs, cj)) = flt_node(j as usize)
            && t2 == ty
            && o2 == op
            && cj.is_none_or(|c| !members.contains(&c))
        {
            members.push(j);
            if let Some(c) = cj {
                members.push(c);
            }
            let l = collect(w, seg, uses, ty, op, need_uses, lhs, max_leaves, members, leaves, steps, flt_node)?;
            let r = collect(w, seg, uses, ty, op, need_uses, rhs, max_leaves, members, leaves, steps, flt_node)?;
            let s = steps.len() as u8;
            steps.push((l, r));
            return Some(RawArg::Step(s));
        }
        let idx = leaves.len();
        if idx >= max_leaves {
            return None;
        }
        leaves.push(v);
        Some(RawArg::Leaf(idx))
    }
    fn flt_load_key(w: &View, seg: &Segment, insts: &[Inst], v: Val, depth: u8) -> Option<(Option<u32>, i64)> {
        if depth == 0 {
            return None;
        }
        let j = seg.find(w.defs, v)?;
        match insts[j as usize] {
            Inst::Load { .. } | Inst::LoadIdx { .. } | Inst::SlotLoad { .. } => {
                let a = seg.access(j)?;
                Some((a.place.slot, a.place.lin.c as i64))
            }
            Inst::FltBin { op, lhs, rhs, .. } => {
                let lk = flt_load_key(w, seg, insts, lhs, depth - 1);
                if matches!(op, FltBinOp::FAdd | FltBinOp::FMul) {
                    let rk = flt_load_key(w, seg, insts, rhs, depth - 1);
                    match (lk, rk) {
                        (Some(a), Some(b)) => Some(a.min(b)),
                        (a, b) => a.or(b),
                    }
                } else {
                    lk
                }
            }
            Inst::FltUn { src: lhs, .. }
            | Inst::FpExt { src: lhs, .. }
            | Inst::FpTrunc { src: lhs, .. }
            | Inst::IntToFlt { src: lhs, .. }
            | Inst::Copy { src: lhs, .. }
            | Inst::Bitcast { src: lhs, .. } => flt_load_key(w, seg, insts, lhs, depth - 1),
            _ => None,
        }
    }
    let mut out = Vec::new();
    for idx in 0..insts.len() {
        if consumed[idx] {
            continue;
        }
        let Some((ty, op, lhs, rhs, root_cj)) = flt_node(idx) else { continue };
        let Some(elem) = VecElem::of(ty) else { continue };
        let one = 128 / elem.bits() as usize;
        let max_need = 2 * one;
        let need_uses = if root_cj.is_some() { 2 } else { 1 };
        let mut members = vec![idx as u32];
        if let Some(c) = root_cj {
            members.push(c);
        }
        let mut leaves: Vec<Val> = Vec::new();
        let mut raw_steps: Vec<(RawArg, RawArg)> = Vec::new();
        let Some(l) = collect(
            w,
            seg,
            uses,
            ty,
            op,
            need_uses,
            lhs,
            max_need,
            &mut members,
            &mut leaves,
            &mut raw_steps,
            &flt_node,
        ) else {
            continue;
        };
        let Some(r) = collect(
            w,
            seg,
            uses,
            ty,
            op,
            need_uses,
            rhs,
            max_need,
            &mut members,
            &mut leaves,
            &mut raw_steps,
            &flt_node,
        ) else {
            continue;
        };
        raw_steps.push((l, r));
        let expected_members = (leaves.len() - 1) * if root_cj.is_some() { 2 } else { 1 };
        if (leaves.len() != one && leaves.len() != max_need) || members.len() != expected_members {
            continue;
        }
        if leaves.iter().filter(|&&v| seg.find(w.defs, v).is_some()).count() < 2 {
            continue;
        }
        if let Some(Inst::VecExtract { vec: v0, .. }) = w.defs.inst(w.f, leaves[0])
            && leaves.iter().all(|&v| matches!(w.defs.inst(w.f, v), Some(Inst::VecExtract { vec, .. }) if vec == v0))
        {
            continue;
        }
        // Sort leaves by memory offset for contiguous `VecLoad`s while mapping every original leaf back to its exact
        // `(vec_idx, lane)` so `ord_steps` replays the 100% bit-exact IEEE-754 tree!
        let mut new_pos: Vec<usize> = (0..leaves.len()).collect();
        let keys: Vec<Option<(Option<u32>, i64)>> = leaves.iter().map(|&v| flt_load_key(w, seg, insts, v, 4)).collect();
        if keys.iter().all(|k| k.is_some()) {
            let mut order: Vec<(usize, (Option<u32>, i64))> =
                keys.into_iter().enumerate().map(|(i, k)| (i, k.unwrap())).collect();
            order.sort_by_key(|x| x.1);
            let sorted: Vec<Val> = order.iter().map(|&(i, _)| leaves[i]).collect();
            for (pos, &(old, _)) in order.iter().enumerate() {
                new_pos[old] = pos;
            }
            leaves = sorted;
        }
        let map_arg = |a: RawArg| match a {
            RawArg::Leaf(old) => {
                let p = new_pos[old];
                OrdArg::Lane((p / one) as u8, (p % one) as u8)
            }
            RawArg::Step(s) => OrdArg::Step(s),
        };
        let steps = raw_steps.into_iter().map(|(a, b)| (map_arg(a), map_arg(b))).collect();
        out.push(FltReduceSeed {
            op,
            elem,
            members,
            leaves: leaves.into_iter().map(Arg::Val).collect(),
            steps,
        });
    }
    out
}

/// Stores of values of one size to places next to each other.
struct Run {
    slot: Option<u32>,
    lin: Lin,
    size: u32,
    /// Offset and instruction, in the order of the places.
    at: Vec<(i64, u32)>,
}

fn runs(w: &View, seg: &Segment) -> Vec<Run> {
    let insts = &w.f.blocks[seg.block].insts[seg.start..seg.end];
    let mut groups: Vec<(Run, VecElem)> = Vec::new();
    for a in seg.accesses.iter().filter(|a| a.store) {
        let (Inst::Store { ty, .. } | Inst::StoreIdx { ty, .. } | Inst::SlotStore { ty, .. }) = insts[a.at as usize]
        else {
            continue;
        };
        let Some(elem) = VecElem::of(if ty == Ty::Ptr { Ty::I64 } else { ty }) else { continue };
        let x = (a.place.lin.c as i64, a.at);
        let same = |r: &Run| r.slot == a.place.slot && r.lin.terms() == a.place.lin.terms();
        match groups.iter_mut().find(|(r, e)| *e == elem && same(r)) {
            Some((r, _)) => r.at.push(x),
            None => {
                let r = Run { slot: a.place.slot, lin: a.place.lin, size: ty.bytes(), at: vec![x] };
                groups.push((r, elem));
            }
        }
    }
    let mut out = Vec::new();
    for (mut r, _) in groups {
        // Of several stores to one place the last one.
        r.at.sort_unstable();
        r.at.reverse();
        r.at.dedup_by_key(|x| x.0);
        r.at.reverse();
        let size = r.size as i64;
        for part in r.at.chunk_by(|a, b| b.0 == a.0.wrapping_add(size)) {
            if part.len() >= 2 {
                out.push(Run { at: part.to_vec(), ..r });
            }
        }
    }
    out
}

/// The block that runs once before all loops around `b`, as far out as there is one.
fn before_loops(f: &SsaFn, forest: &LoopForest, preds: &[Vec<BlockId>], b: usize) -> Option<BlockId> {
    let mut l = Some(forest.of_block[b]).filter(|&l| l != NONE)? as usize;
    let mut found = None;
    loop {
        let Some(p) = forest.preheader(f, preds, l) else { return found };
        debug_assert!(matches!(f.blocks[p.index()].term, Terminator::Jump(_)));
        found = Some(p);
        match forest.loops[l].parent {
            Some(up) => l = up as usize,
            None => return found,
        }
    }
}

#[cfg(test)]
mod tests;
