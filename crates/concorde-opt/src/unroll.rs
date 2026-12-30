//! Loop unrolling.
//!
//! [`full`] replaces an innermost loop that runs a known, small number of times by that many copies of its body, if most
//! of what the copies compute is known then: `for i in 0..4`, a loop over `[T; N]`, the rounds of a cipher.
//!
//! [`partial`] puts a few iterations into one, with one test for all of them. That pays where the loop costs more than
//! what it does, and where it passes values from one variable to the next (`h = g; g = f; f = e; ..`): the copies pass
//! names instead. If the number of iterations is known, one copy keeps the test. If not,
//!
//! ```text
//!     groups = iterations / 4;  if groups != 0 { do { 4 iterations } while --groups != 0 }  the loop as it was
//! ```
//!
//! Every other way out of the loop stays in every copy: panics and effects keep their order.

use crate::clone::{Cloned, clone_blocks, definitions, edge_removed, redirect, repair};
use crate::ir::{Block, BlockId, DomTree, FltBinOp, ICmpOp, Inst, IntBinOp, Phi, SsaFn, Terminator, Ty, Val};
use crate::loops::{LoopForest, NONE};
use crate::sccp::{fold_icmp, fold_int_bin, fold_int_un};
use crate::scev::{Count, Defs, Scev, emit_count};
use crate::sums::{Uses, is_sum};

/// Loops unrolled per call, and blocks and instructions of one.
const MAX_LOOPS: usize = 32;
const MAX_BLOCKS: usize = 24;
const MAX_INSTS: usize = 256;
/// Iterations of a loop that is unrolled fully, and steps taken to find out what is left of it.
const MAX_RUNS: u64 = 128;
const MAX_STEPS: usize = 8192;

/// How large the copies of one loop may become together, and those of one call.
fn limits(opt_mode: u8) -> (usize, usize) {
    if matches!(opt_mode, 3 | 4) { (180, 1200) } else { (150, 1000) }
}

/// What an instruction adds to the size of a function, roughly.
fn weight(i: &Inst) -> usize {
    match i {
        Inst::Const { .. } | Inst::Copy { .. } | Inst::Bitcast { .. } | Inst::Trunc { .. } | Inst::Param { .. } => 0,
        Inst::Call(ci) => 6 + ci.args.len(),
        Inst::MemCpy { .. } | Inst::SlotCopy { .. } => 4,
        _ => 1,
    }
}

fn term_weight(t: &Terminator) -> usize {
    match t {
        Terminator::BrIf { .. } => 1,
        Terminator::BrICmp { .. } | Terminator::BrICmpImm { .. } => 2,
        Terminator::Switch { .. } => 5,
        _ => 0,
    }
}

fn unwinds(b: &Block) -> bool {
    b.insts.iter().any(|i| matches!(i, Inst::Call(ci) if ci.lpad.is_some()))
}

// ── What is left of an iteration ─────────────────────────────────────────────────────────────────────────

/// A value that is known up to an unknown base: `base + c`, or `c` alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Known {
    base: Option<Val>,
    c: u64,
}

fn konst(c: u64) -> Option<Known> {
    Some(Known { base: None, c })
}

/// Runs a loop with what is known of its values.
struct Trial<'a> {
    f: &'a SsaFn,
    defs: &'a Defs,
    /// What is known of the loop's values, valid where `seen` has the iteration's number (from 1). It is 0 for values
    /// from outside the loop.
    known: Vec<Option<Known>>,
    seen: Vec<u32>,
    tick: u32,
}

impl<'a> Trial<'a> {
    fn new(f: &'a SsaFn, defs: &'a Defs) -> Trial<'a> {
        Trial { f, defs, known: vec![None; f.val_ty.len()], seen: vec![0; f.val_ty.len()], tick: 1 }
    }

    fn get(&self, v: Val) -> Option<Known> {
        if self.seen[v.index()] == self.tick {
            return self.known[v.index()];
        }
        if self.seen[v.index()] != 0 {
            return None;
        }
        self.defs.konst(self.f, v).map_or(Some(Known { base: Some(v), c: 0 }), konst)
    }

    fn set(&mut self, v: Val, k: Option<Known>) {
        self.known[v.index()] = k;
        self.seen[v.index()] = if k.is_some() { self.tick } else { u32::MAX };
    }

    fn num(&self, v: Val) -> Option<u64> {
        self.get(v).filter(|k| k.base.is_none()).map(|k| k.c)
    }

    fn compare(&self, ty: Ty, op: ICmpOp, a: Option<Known>, b: Option<Known>) -> Option<bool> {
        let (a, b) = (a?, b?);
        if a.base.is_none() && b.base.is_none() {
            return fold_icmp(ty, op, a.c & ty.mask_u64(), b.c & ty.mask_u64()).map(|x| x == 1);
        }
        let same = a.base == b.base && ty.bits() == 64;
        match op {
            ICmpOp::Eq if same => Some(a.c == b.c),
            ICmpOp::Ne if same => Some(a.c != b.c),
            _ => None,
        }
    }

    fn eval(&self, i: &Inst) -> Option<Known> {
        let bin = |ty: Ty, op, a: Option<Known>, b: Option<Known>| {
            let (a, b) = (a?, b?);
            match (a.base, b.base, op) {
                (None, None, _) => konst(fold_int_bin(ty, op, a.c & ty.mask_u64(), b.c & ty.mask_u64())?),
                (_, None, IntBinOp::Add) if ty.bits() == 64 => Some(Known { base: a.base, c: a.c.wrapping_add(b.c) }),
                (None, _, IntBinOp::Add) if ty.bits() == 64 => Some(Known { base: b.base, c: a.c.wrapping_add(b.c) }),
                (_, None, IntBinOp::Sub) if ty.bits() == 64 => Some(Known { base: a.base, c: a.c.wrapping_sub(b.c) }),
                _ => None,
            }
        };
        match *i {
            Inst::Const { ty, val, .. } if ty.is_scalar_gpr() && ty != Ty::I128 => konst(val & ty.mask_u64()),
            Inst::Copy { ty, src, .. } if ty.is_scalar_gpr() => self.get(src),
            Inst::Bitcast { dst_ty, src, .. } if dst_ty.is_scalar_gpr() && self.f.val_ty(src).is_scalar_gpr() => {
                self.get(src)
            }
            Inst::IntBin { ty, op, lhs, rhs, .. } if ty != Ty::I128 => bin(ty, op, self.get(lhs), self.get(rhs)),
            Inst::IntBinImm { ty, op, lhs, imm, .. } if ty != Ty::I128 => bin(ty, op, self.get(lhs), konst(imm)),
            Inst::IntUn { ty, op, src, .. } if ty != Ty::I128 => konst(fold_int_un(ty, op, self.num(src)?)?),
            Inst::ICmp { ty, op, lhs, rhs, .. } if ty != Ty::I128 => {
                self.compare(ty, op, self.get(lhs), self.get(rhs)).and_then(|b| konst(b as u64))
            }
            Inst::ICmpImm { ty, op, lhs, imm, .. } if ty != Ty::I128 => {
                self.compare(ty, op, self.get(lhs), konst(imm)).and_then(|b| konst(b as u64))
            }
            Inst::Select { cond, tval, fval, .. } => self.get(if self.num(cond)? != 0 { tval } else { fval }),
            Inst::ZExt { dst_ty, src_ty, src, .. } if dst_ty != Ty::I128 => konst(self.num(src)? & src_ty.mask_u64()),
            Inst::Trunc { dst_ty, src, .. } if dst_ty != Ty::I128 => konst(self.num(src)? & dst_ty.mask_u64()),
            Inst::SExt { dst_ty, src_ty, src, .. } if dst_ty != Ty::I128 => {
                let s = 64 - src_ty.bits();
                konst((((self.num(src)? << s) as i64 >> s) as u64) & dst_ty.mask_u64())
            }
            Inst::PtrIdx { base, idx, scale, .. } => {
                let (b, i) = (self.get(base)?, self.num(idx)?);
                Some(Known { base: b.base, c: b.c.wrapping_add(i.wrapping_shl(scale as u32)) })
            }
            _ => None,
        }
    }
}

/// What a loop's iterations come to.
struct Outcome {
    runs: u64,
    /// Instructions left when their copies are simplified, and executed now.
    left: usize,
    now: usize,
}

/// Runs loop `l` for `runs` iterations, or until it is sure to end; `None` if more than `max` instructions are left or it
/// takes too long to find out.
fn trial(t: &mut Trial, forest: &LoopForest, l: usize, runs: Option<u64>, max: usize) -> Option<Outcome> {
    let f = t.f;
    let mark = |t: &mut Trial, seen: u32| {
        for &b in &forest.loops[l].blocks {
            let block = &f.blocks[b.index()];
            block.phis.iter().for_each(|p| t.seen[p.dst.index()] = seen);
            block.insts.iter().for_each(|i| i.for_each_def(|v| t.seen[v.index()] = seen));
        }
    };
    mark(t, u32::MAX);
    let out = run_loop(t, forest, l, runs, max);
    // For the next loop, these are values from outside.
    mark(t, 0);
    out
}

fn run_loop(t: &mut Trial, forest: &LoopForest, l: usize, runs: Option<u64>, max: usize) -> Option<Outcome> {
    let (f, lp) = (t.f, &forest.loops[l]);
    let (mut left, mut now, mut steps) = (0, 0, 0);
    // The edges taken in this iteration, those back to the header at the end.
    let mut taken: Vec<(BlockId, BlockId)> = Vec::new();
    for run in 0..runs.unwrap_or(MAX_RUNS) {
        let mut sure = runs.is_some();
        let h = &f.blocks[lp.header.index()];
        let next: Vec<Option<Known>> = h
            .phis
            .iter()
            .map(|p| {
                let mut from = p.args.iter().filter(|a| match run {
                    0 => !forest.contains(l, a.0),
                    _ => taken.contains(&(a.0, lp.header)),
                });
                let first = t.get(from.next()?.1);
                if from.all(|a| t.get(a.1) == first) { first } else { None }
            })
            .collect();
        t.tick += 1;
        h.phis.iter().zip(next).for_each(|(p, k)| t.set(p.dst, k));
        taken.clear();
        for &b in &lp.blocks {
            let block = &f.blocks[b.index()];
            if b != lp.header {
                if !taken.iter().any(|e| e.1 == b) {
                    continue;
                }
                for p in &block.phis {
                    let mut from = p.args.iter().filter(|a| taken.contains(&(a.0, b)));
                    let first = from.next().and_then(|a| t.get(a.1));
                    let k = if from.all(|a| t.get(a.1) == first) { first } else { None };
                    t.set(p.dst, k);
                }
            }
            for i in &block.insts {
                let k = t.eval(i);
                if let Some(v) = i.dst() {
                    t.set(v, k);
                }
                now += weight(i);
                left += if k.is_none() { weight(i) } else { 0 };
            }
            steps += block.insts.len() + 1;
            now += term_weight(&block.term);
            let way = match block.term {
                Terminator::BrIf { cond, then_bb, else_bb } => {
                    t.num(cond).map(|c| if c != 0 { then_bb } else { else_bb })
                }
                Terminator::BrICmp { ty, op, lhs, rhs, then_bb, else_bb } => {
                    t.compare(ty, op, t.get(lhs), t.get(rhs)).map(|c| if c { then_bb } else { else_bb })
                }
                Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb } => {
                    t.compare(ty, op, t.get(lhs), konst(imm)).map(|c| if c { then_bb } else { else_bb })
                }
                _ => None,
            };
            match way {
                Some(s) => {
                    taken.push((b, s));
                    if let Some(Inst::Call(ci)) = block.insts.last() {
                        taken.extend(ci.lpad.map(|pad| (b, pad)));
                    }
                    block.term.for_each_succ(|s| sure |= !forest.contains(l, s));
                }
                None => {
                    left += term_weight(&block.term);
                    block.for_each_succ(|s| taken.push((b, s)));
                }
            }
        }
        // (Without a single way out that is known to be taken or not, there is no telling when it ends.)
        if left > max || steps > MAX_STEPS || !sure {
            return None;
        }
        let over = match runs {
            Some(n) => run + 1 == n,
            None => !taken.iter().any(|e| e.1 == lp.header),
        };
        if over {
            return Some(Outcome { runs: run + 1, left, now });
        }
    }
    None
}

// ── Which loops ──────────────────────────────────────────────────────────────────────────────────────────

struct Analysis {
    dom: DomTree,
    forest: LoopForest,
    defs: Defs,
}

/// Conservative O(B) pre-check: every directed cycle in a CFG has at least one edge `(b -> s)` with `s <= b`.
/// When all edges go strictly forward (`s > b`), the CFG is a DAG and has zero loops.
fn may_have_loop(f: &SsaFn) -> bool {
    for (b, block) in f.blocks.iter().enumerate() {
        let mut back = false;
        block.for_each_succ(|s| {
            if s.index() <= b {
                back = true;
            }
        });
        if back {
            return true;
        }
    }
    false
}

impl Analysis {
    fn of(f: &SsaFn, done: Option<&[Val]>) -> Option<Analysis> {
        if !may_have_loop(f) {
            return None;
        }
        let (dom, preds) = DomTree::compute_with_preds(f);
        let forest = LoopForest::build(f, &dom, &preds);
        if forest.is_empty() {
            return None;
        }
        let has_candidate = forest.loops.iter().any(|lp| {
            lp.innermost
                && lp.blocks.len() <= MAX_BLOCKS
                && lp.header != BlockId::ENTRY
                && !f.blocks[lp.header.index()].is_cold
                && done.is_none_or(|d| {
                    !f.blocks[lp.header.index()].phis.iter().any(|p| d.contains(&p.dst) || f.vec_done.contains(&p.dst))
                })
        });
        if !has_candidate {
            return None;
        }
        Some(Analysis { dom, forest, defs: Defs::new(f) })
    }

    /// The instructions of innermost loop `l`, if it may be copied at all.
    fn size(&self, f: &SsaFn, l: usize) -> Option<usize> {
        let lp = &self.forest.loops[l];
        if !lp.innermost || lp.blocks.len() > MAX_BLOCKS || lp.header == BlockId::ENTRY {
            return None;
        }
        let blocks = || lp.blocks.iter().map(|b| &f.blocks[b.index()]);
        let cold = f.blocks[lp.header.index()].is_cold;
        (!cold && blocks().map(|b| b.insts.len()).sum::<usize>() <= MAX_INSTS)
            .then(|| blocks().map(|b| b.insts.iter().map(weight).sum::<usize>() + term_weight(&b.term)).sum())
    }

    /// The exit test that ends loop `l` at the latest: the one with the smallest known count, or the last one.
    fn count(&self, f: &SsaFn, l: usize) -> Option<Count> {
        let mut counts = Scev::new(f, &self.dom, &self.forest, &self.defs, l).exits();
        let known = (0..counts.len()).filter(|&i| counts[i].konst.is_some()).min_by_key(|&i| counts[i].konst);
        match known {
            Some(i) => Some(counts.swap_remove(i)),
            None => counts.pop(),
        }
    }

    /// Whether a variable of loop `l` starts with a known number.
    fn starts_known(&self, f: &SsaFn, l: usize) -> bool {
        let lp = &self.forest.loops[l];
        f.blocks[lp.header.index()].phis.iter().any(|p| {
            let mut from = p.args.iter().filter(|a| !self.forest.contains(l, a.0));
            p.ty.is_scalar_gpr() && from.all(|a| self.defs.konst(f, a.1).is_some())
        })
    }

    fn plan(&self, l: usize, count: Option<Count>) -> Plan {
        let lp = &self.forest.loops[l];
        let outer = |b: &BlockId| self.forest.of_block[b.index()] == NONE;
        debug_assert!(!lp.blocks.iter().any(outer));
        Plan { header: lp.header, blocks: lp.blocks.clone(), latches: lp.latches.clone(), count }
    }
}

/// A loop that is to be unrolled.
struct Plan {
    header: BlockId,
    blocks: Vec<BlockId>,
    latches: Vec<BlockId>,
    /// Without one, every copy keeps all its tests.
    count: Option<Count>,
}

/// Feature-gated [`full`]: skips O(B) CFG scan in 1 bitwise AND when `f` has no cycle edges.
pub fn full_with_features(f: &mut SsaFn, opt_mode: u8, feats: crate::FnFeatures) -> usize {
    if !feats.has(crate::FnFeatures::HAS_CYCLE) {
        return 0;
    }
    full(f, opt_mode)
}

/// Feature-gated [`partial`]: skips O(B) CFG scan in 1 bitwise AND when `f` has no cycle edges.
pub fn partial_with_features(f: &mut SsaFn, opt_mode: u8, done: &mut Vec<Val>, feats: crate::FnFeatures) -> usize {
    if !feats.has(crate::FnFeatures::HAS_CYCLE) {
        return 0;
    }
    partial(f, opt_mode, done)
}

/// Unrolls loops completely. Returns how many; run `sccp` then.
pub fn full(f: &mut SsaFn, opt_mode: u8) -> usize {
    if opt_mode >= 5 {
        return 0;
    }
    let Some(a) = Analysis::of(f, None) else { return 0 };
    let (max, mut room) = limits(opt_mode);
    let mut plans: Vec<(Plan, usize)> = Vec::new();
    let mut t: Option<Trial> = None;
    for l in 0..a.forest.loops.len() {
        let phis = &f.blocks[a.forest.loops[l].header.index()].phis;
        if plans.len() == MAX_LOOPS
            || phis.is_empty()
            || phis.iter().any(|p| f.vec_done.contains(&p.dst))
            || a.size(f, l).is_none()
        {
            continue;
        }
        // `while e != 0 { ..; e >>= 1 }` for a known `e` has no count, but can be tried.
        let count = a.count(f, l).filter(|c| c.konst.is_some());
        let runs = count.as_ref().and_then(|c| c.konst).map(|n| n.saturating_add(1));
        if runs.is_some_and(|n| n > MAX_RUNS) || (runs.is_none() && !a.starts_known(f, l)) {
            continue;
        }
        // Around calls a loop costs nothing.
        let max = if calls(f, &a.forest.loops[l].blocks) { max / 3 } else { max };
        // What disappears is worth up to four times the size.
        let t = t.get_or_insert_with(|| Trial::new(f, &a.defs));
        let Some(o) = trial(t, &a.forest, l, runs, (4 * max).min(room)) else { continue };
        if o.left * o.left > max * o.now {
            continue;
        }
        room -= o.left;
        plans.push((a.plan(l, count), o.runs as usize));
    }
    let mut clones: Vec<Cloned> = Vec::new();
    for (p, runs) in &plans {
        clones.extend(repeat(f, p, *runs, true));
    }
    if !plans.is_empty() {
        repair(f, &definitions(&clones));
    }
    plans.len()
}

/// Puts several iterations into one where that pays. `done` are header phis of loops to leave alone, and gets those of
/// the loops made here. Returns how many; run `sccp` then.
pub fn partial(f: &mut SsaFn, opt_mode: u8, done: &mut Vec<Val>) -> usize {
    if opt_mode >= 5 {
        return 0;
    }
    let Some(a) = Analysis::of(f, Some(done)) else { return 0 };
    let (max, mut room) = limits(opt_mode);
    let mut plans: Vec<(Plan, usize)> = Vec::new();
    let mut uses: Option<Uses> = None;
    let fn_has_calls_and_large = {
        let mut n_insts = 0usize;
        let mut has_call = false;
        for b in &f.blocks {
            if b.is_cold || matches!(b.term, Terminator::Trap | Terminator::Unreachable) {
                continue;
            }
            n_insts += b.insts.len();
            if !has_call && b.insts.iter().any(|i| matches!(i, Inst::Call(_))) {
                has_call = true;
            }
        }
        has_call && n_insts >= 64
    };
    for l in 0..a.forest.loops.len() {
        let lp = &a.forest.loops[l];
        let phis = &f.blocks[lp.header.index()].phis;
        if plans.len() == MAX_LOOPS || phis.iter().any(|p| done.contains(&p.dst) || f.vec_done.contains(&p.dst)) {
            continue;
        }
        let Some(size) = a.size(f, l) else { continue };
        if matches!(opt_mode, 2..=4) && size * 2 <= max.min(room) && peelable(f, &a, l, size) {
            let p = a.plan(l, a.count(f, l));
            if p.count.as_ref().and_then(|c| c.konst).is_none_or(|n| n >= 2) {
                room -= size;
                plans.push((p, 1));
                continue;
            }
        }
        let (mut times, hands_on) = worth(f, &a, l, size, opt_mode, fn_has_calls_and_large, &mut uses);
        if times < 2 || size * times > max.min(room) {
            continue;
        }
        let mut p = a.plan(l, a.count(f, l));
        if !p.known() && !p.can_group(f) {
            // `while b != 0 { (a, b) = (b, a % b) }`: two iterations need no copies even if both of them test.
            // At `-O3`+, also unroll tiny non-counted scalar loops (bit-scan `x &= x - 1`, linked-list walk, LEB128)
            // 2x via `repeat` (keeping every exit test intact) to halve taken back-edge branches!
            p.count = None;
            let tiny_scalar = matches!(opt_mode, 3 | 4)
                && size <= 10
                && lp.blocks.len() <= 2
                && lp.latches.len() == 1
                && !unwinds(&f.blocks[lp.latches[0].index()])
                && !has_vec_insts(f, &lp.blocks);
            if hands_on {
                // Keep `times` from `worth`.
            } else if tiny_scalar {
                times = 2;
            } else {
                continue;
            }
        }
        if p.count.as_ref().and_then(|c| c.konst).is_some_and(|n| n < 2 * times as u64) {
            continue;
        }
        room -= size * times;
        plans.push((p, times));
    }
    let mut clones: Vec<Cloned> = Vec::new();
    for (p, times) in &plans {
        if *times == 1 {
            clones.push(peel_one(f, p));
        } else if p.known() || p.count.is_none() {
            clones.extend(repeat(f, p, *times, false));
        } else {
            let (cs, counter) = group(f, p, *times);
            clones.extend(cs);
            done.push(counter);
        }
        done.extend(f.blocks[p.header.index()].phis.iter().map(|p| p.dst));
    }
    if !plans.is_empty() {
        repair(f, &definitions(&clones));
    }
    plans.len()
}

fn calls(f: &SsaFn, blocks: &[BlockId]) -> bool {
    blocks.iter().any(|b| f.blocks[b.index()].insts.iter().any(|i| matches!(i, Inst::Call(_))))
}

fn has_vec_insts(f: &SsaFn, blocks: &[BlockId]) -> bool {
    blocks.iter().any(|b| {
        f.blocks[b.index()].insts.iter().any(|i| {
            matches!(
                i,
                Inst::VecLoad { .. }
                    | Inst::VecStore { .. }
                    | Inst::VecBin { .. }
                    | Inst::VecUn { .. }
                    | Inst::VecBsl { .. }
                    | Inst::VecTbl { .. }
                    | Inst::VecAnyTrue { .. }
            )
        })
    })
}

fn reads_mem(f: &SsaFn, blocks: &[BlockId]) -> bool {
    blocks.iter().any(|b| f.blocks[b.index()].insts.iter().any(|i| i.may_read_mem()))
}

/// How many iterations of loop `l` are best put into one; 1 if it is fine as it is. And whether that is because the loop
/// hands values on from one variable to the next.
fn worth(
    f: &SsaFn,
    a: &Analysis,
    l: usize,
    size: usize,
    opt_mode: u8,
    fn_has_calls_and_large: bool,
    uses: &mut Option<Uses>,
) -> (usize, bool) {
    let lp = &a.forest.loops[l];
    let phis = &f.blocks[lp.header.index()].phis;
    if calls(f, &lp.blocks) {
        return (1, false);
    }
    // Values handed on: `h = g; g = f` is a chain of two.
    let next = |v: Val| {
        let p = phis.iter().find(|p| p.dst == v)?;
        let mut from = p.args.iter().filter(|x| lp.latches.contains(&x.0)).map(|x| x.1);
        let first = from.next()?;
        from.all(|x| x == first).then_some(first)
    };
    let mut longest = 0;
    for p in phis {
        let (mut v, mut n) = (p.dst, 0);
        while let Some(w) = next(v)
            && n < 8
            && w != v
            && phis.iter().any(|q| q.dst == w)
        {
            (v, n) = (w, n + 1);
        }
        longest = longest.max(n);
    }
    if longest > 0 {
        return ((longest + 1usize).next_power_of_two().min(8), true);
    }
    // Fast size/block-count pre-check before computing `waits` (which builds per-fn `Uses` and walks phi chains):
    // skips `waits` completely on oversized loops in large functions (e.g. `rustc-main`).
    let is_o2_plus = matches!(opt_mode, 2..=4);
    let is_o3_plus = matches!(opt_mode, 3 | 4);
    let has_vec = has_vec_insts(f, &lp.blocks);
    let slp_eff = if is_o3_plus && size > 24 && size * 4 <= limits(opt_mode).0 {
        Some(size.saturating_sub(slp_shrink(f, lp)))
    } else {
        None
    };
    let can_unroll = size <= 14
        || (is_o2_plus && lp.blocks.len() <= 4 && !has_vec && size <= 16)
        || (is_o2_plus && lp.blocks.len() <= 2 && has_vec && size <= 28)
        || (is_o3_plus && (size <= 24 || slp_eff.is_some_and(|eff| eff <= 14)));
    if !can_unroll {
        return (1, false);
    }
    // A processor runs one taken branch per cycle, and 4 to 8 instructions. More than that much in the body, or a
    // result every iteration waits for, and the loop's own instructions cost nothing.
    let w = waits(f, a, l, uses);
    if size <= 14 && w <= 1 {
        return (4, false);
    }
    // Tight non-vectorizable hot scalar loops (hash/checksum `h = (h ^ *p) * K`, pointer-step, conditional-accumulate,
    // bit-scan `x &= x - 1`): unrolling 2x/4x cuts branch + IV overhead and overlaps loads across iterations in
    // leaf/compact kernels, but skip serial-latency (`w >= 2`) unrolling inside large calling functions (e.g.
    // `rustc`'s `TyCtxt::mk_args`/`mk_type_list` short 1..3-elem slice hashers) where 4x setup + register pressure
    // spills callee-saved `x19..x28`!
    if is_o2_plus && lp.blocks.len() <= 4 && !has_vec && !fn_has_calls_and_large {
        let mem = reads_mem(f, &lp.blocks);
        if mem && (size <= 10 || (is_o3_plus && size <= 16)) && w <= 4 {
            return (4, false);
        }
        if mem && size <= 16 && w <= 6 {
            return (2, false);
        }
        if !mem && size <= 10 && w <= 2 {
            return (2, false);
        }
    }
    // Compact single-struct/element SIMD loops not already unrolled by `vectorize::run_loops` (skipped via
    // `f.vec_done`, e.g. `gvn::vectorize_eq_xor_or_to_v128_pass`'s 2x V128 `struct32_eq_scan`): unrolling 4x
    // (4 structs = 128B/iter) hides `VecAnyTrue` (`fmov` SIMD->GPR) latency across 4 independent streams!
    if is_o2_plus && lp.blocks.len() <= 2 && has_vec {
        if size <= 18 && w <= 4 {
            return (4, false);
        }
        if size <= 28 && w <= 6 {
            return (2, false);
        }
    }
    // At `-O3`+, loops with SLP-packable 16B+ store runs (e.g. `Vec4<f32>` struct stores) shrink dramatically once
    // `vectorize::run_straight` packs their lanes into `V128`, so unrolling `4x` cuts branch overhead 4x and saturates
    // 4-wide NEON/SSE pipelines.
    if is_o3_plus && w <= 1 {
        let eff = slp_eff.unwrap_or_else(|| size.saturating_sub(slp_shrink(f, lp)));
        if eff <= 14 && size * 4 <= limits(opt_mode).0 {
            return (4, false);
        }
        if size <= 24 {
            return (2, false);
        }
    }
    (1, false)
}

/// Estimates instruction weight saved once `vectorize::run_straight` packs a 16B+ contiguous store run inside `lp`.
fn slp_shrink(f: &SsaFn, lp: &crate::loops::Loop) -> usize {
    if lp.blocks.len() > 3 {
        return 0;
    }
    let mut best = 0usize;
    for &b in &lp.blocks {
        let insts = &f.blocks[b.index()].insts;
        let mut groups: Vec<(u32, Ty, u32)> = Vec::new();
        for i in insts {
            let (base, ty) = match *i {
                Inst::Store { ty, ptr, .. } if ty.bytes() >= 1 && ty.bytes() <= 8 && ty != Ty::Ptr => (ptr.0, ty),
                Inst::SlotStore { ty, slot, .. } if ty.bytes() >= 1 && ty.bytes() <= 8 && ty != Ty::Ptr => {
                    (slot.0 | (1 << 31), ty)
                }
                _ => continue,
            };
            if let Some(g) = groups.iter_mut().find(|g| g.0 == base && g.1 == ty) {
                g.2 += 1;
            } else {
                groups.push((base, ty, 1));
            }
        }
        for (_, ty, cnt) in groups {
            let lanes = cnt as usize;
            if lanes >= 2 && lanes * ty.bytes() as usize >= 16 {
                let same_ty = insts
                    .iter()
                    .filter(|i| match **i {
                        Inst::Load { ty: t, .. }
                        | Inst::SlotLoad { ty: t, .. }
                        | Inst::Store { ty: t, .. }
                        | Inst::SlotStore { ty: t, .. }
                        | Inst::FltBin { ty: t, .. }
                        | Inst::FltUn { ty: t, .. }
                        | Inst::IntBin { ty: t, .. }
                        | Inst::IntBinImm { ty: t, .. }
                        | Inst::IntUn { ty: t, .. } => t == ty,
                        _ => false,
                    })
                    .count()
                    .min(lanes * 5);
                let vec_ops = same_ty.div_ceil(lanes);
                best = best.max(same_ty.saturating_sub(vec_ops));
            }
        }
    }
    best
}

/// Whether peeling iteration 0 eliminates a first-iteration-only branch or select driven by an invariant-after-iter-0 phi.
fn peelable(f: &SsaFn, a: &Analysis, l: usize, size: usize) -> bool {
    let lp = &a.forest.loops[l];
    if lp.latches.len() != 1 || lp.blocks.len() > 8 || size > 48 || calls(f, &lp.blocks) {
        return false;
    }
    let latch = lp.latches[0];
    if unwinds(&f.blocks[latch.index()]) {
        return false;
    }
    let phis = &f.blocks[lp.header.index()].phis;
    if phis.is_empty() {
        return false;
    }
    let pad = |b: &Block| matches!(b.insts.last(), Some(Inst::Call(ci)) if ci.lpad == Some(lp.header));
    if phis[0].args.iter().any(|arg| pad(&f.blocks[arg.0.index()])) {
        return false;
    }
    let same = |x: Val, y: Val| x == y || (a.defs.konst(f, x).is_some() && a.defs.konst(f, x) == a.defs.konst(f, y));
    phis.iter().any(|p| {
        let Some(&(_, back)) = p.args.iter().find(|arg| arg.0 == latch) else { return false };
        let inv = a.defs.konst(f, back).is_some() || !lp.blocks.contains(&a.defs.block(back));
        if !inv || !p.args.iter().any(|&(pred, v)| pred != latch && !same(v, back)) {
            return false;
        }
        lp.blocks.iter().any(|&b| {
            let blk = &f.blocks[b.index()];
            let term_uses = match blk.term {
                Terminator::BrIf { cond, .. } => cond == p.dst,
                Terminator::BrICmp { lhs, rhs, .. } => lhs == p.dst || rhs == p.dst,
                Terminator::BrICmpImm { lhs, .. } => lhs == p.dst,
                Terminator::Switch { val, .. } => val == p.dst,
                _ => false,
            };
            term_uses
                || blk.insts.iter().any(|i| match *i {
                    Inst::ICmp { lhs, rhs, .. } => lhs == p.dst || rhs == p.dst,
                    Inst::ICmpImm { lhs, .. } => lhs == p.dst,
                    Inst::Select { cond, .. } => cond == p.dst,
                    _ => false,
                })
        })
    })
}

/// Peels iteration 0 of loop `p` before its header so an invariant-after-iter-0 phi collapses to a constant in the loop.
fn peel_one(f: &mut SsaFn, p: &Plan) -> Cloned {
    let h = p.header;
    let pre = entry(f, h, &p.latches);
    let copy = clone_blocks(f, &p.blocks);
    redirect(f, pre, h, copy.block(h));
    for &l in &p.latches {
        redirect(f, copy.block(l), copy.block(h), h);
    }
    for &(_, cb) in &copy.blocks {
        f.blocks[cb.index()].loop_depth = f.blocks[cb.index()].loop_depth.saturating_sub(1);
    }
    copy
}

/// The number of cycles an iteration has to wait for results of the one before it.
fn waits(f: &SsaFn, a: &Analysis, l: usize, uses_cache: &mut Option<Uses>) -> u32 {
    let lp = &a.forest.loops[l];
    let phis = &f.blocks[lp.header.index()].phis;
    if phis.is_empty() {
        return 0;
    }
    let mut worst = 0;
    // With one non-cold way out (other exits are cold panics that do not read intermediate sums), `sums` breaks
    // loop-carried integer sum/mul/bitop chains across unrolled iterations.
    let hot_leaves = |b: &&BlockId| {
        let mut out = false;
        f.blocks[b.index()].for_each_succ(|s| {
            out |= !a.forest.contains(l, s) && !f.blocks[s.index()].is_cold;
        });
        out
    };
    let uses = (lp.blocks.iter().filter(hot_leaves).count() == 1)
        .then(|| uses_cache.get_or_insert_with(|| Uses::new(f)) as &Uses);
    for p in phis {
        if uses.is_some_and(|u| is_sum(f, u, p)) {
            continue;
        }
        // The longest way from `p` to each value of this iteration; 0 where there is none.
        let mut late: Vec<(Val, u32)> = vec![(p.dst, 1)];
        let at = |late: &[(Val, u32)], v: Val| late.iter().find(|x| x.0 == v).map_or(0, |x| x.1);
        for &b in &lp.blocks {
            let block = &f.blocks[b.index()];
            if b != lp.header {
                for q in &block.phis {
                    let t = q.args.iter().map(|x| at(&late, x.1)).max().unwrap_or(0);
                    if t > 0 {
                        late.push((q.dst, t));
                    }
                }
            }
            for i in &block.insts {
                let mut t = 0;
                i.for_each_use(|v| t = t.max(at(&late, v)));
                if t > 0
                    && let Some(v) = i.dst()
                {
                    late.push((v, t + latency(i)));
                }
            }
        }
        let back = p.args.iter().filter(|x| lp.latches.contains(&x.0)).map(|x| at(&late, x.1)).max();
        worst = worst.max(back.unwrap_or(0).saturating_sub(1));
    }
    worst
}

fn latency(i: &Inst) -> u32 {
    match i {
        Inst::Const { .. } | Inst::Copy { .. } | Inst::Bitcast { .. } | Inst::Trunc { .. } => 0,
        Inst::IntBin { op: IntBinOp::Mul, .. } | Inst::IntBinImm { op: IntBinOp::Mul, .. } | Inst::MAdd { .. } => 3,
        Inst::IntBin { op: IntBinOp::UDiv | IntBinOp::SDiv | IntBinOp::URem | IntBinOp::SRem, .. } => 8,
        Inst::FltBin { op: FltBinOp::FDiv, .. } => 10,
        Inst::FltBin { .. } | Inst::FltUn { .. } | Inst::Load { .. } | Inst::LoadIdx { .. } => 3,
        _ => 1,
    }
}

// ── How ──────────────────────────────────────────────────────────────────────────────────────────────────

impl Plan {
    /// Whether the number of iterations is known.
    fn known(&self) -> bool {
        self.count.as_ref().is_some_and(|c| c.konst.is_some())
    }

    /// The exit test is what leads back to the header.
    fn bottom_tested(&self) -> bool {
        self.count.as_ref().is_some_and(|c| c.stay == self.header)
    }

    /// Where the exit test leaves the loop now. Unrolling another loop there may have put a block in front of it since
    /// the test was counted.
    fn exit(&self, f: &SsaFn) -> Option<BlockId> {
        let mut exit = None;
        let test = &f.blocks[self.count.as_ref()?.block.index()];
        test.for_each_succ(|s| exit = if self.blocks.contains(&s) { exit } else { Some(s) });
        exit
    }

    /// Whether [`group`] knows how to.
    fn can_group(&self, f: &SsaFn) -> bool {
        let pad = |b: &Block| matches!(b.insts.last(), Some(Inst::Call(ci)) if ci.lpad == Some(self.header));
        let phis = &f.blocks[self.header.index()].phis;
        self.latches.len() == 1
            && self.count.as_ref().is_some_and(|c| !self.bottom_tested() || self.latches[0] == c.block)
            && !unwinds(&f.blocks[self.latches[0].index()])
            && phis.first().is_some_and(|p| !p.args.iter().any(|a| pad(&f.blocks[a.0.index()])))
            && !self.may_stop_early(f)
    }

    /// Whether the loop changes things until it is done, as an insertion sort does: it has another way out that is not
    /// for errors, which may well be taken before the first group is full. (Searches tend to go far.)
    fn may_stop_early(&self, f: &SsaFn) -> bool {
        let exit = self.count.as_ref().map(|c| (c.block, c.exit));
        let writes = |b: &BlockId| f.blocks[b.index()].insts.iter().any(|i| i.may_write_mem());
        self.blocks.iter().any(writes)
            && self.blocks.iter().any(|&b| {
                let mut early = false;
                f.blocks[b.index()].for_each_succ(|s| {
                    early |= !self.blocks.contains(&s) && exit != Some((b, s)) && !f.blocks[s.index()].is_cold;
                });
                early
            })
    }
}

/// Makes the test in `b` go to `on` always.
fn resolve(f: &mut SsaFn, b: BlockId, on: BlockId) {
    let mut other = on;
    f.blocks[b.index()].term.for_each_succ(|s| other = if s == on { other } else { s });
    f.blocks[b.index()].term = Terminator::Jump(on);
    edge_removed(f, b, other);
}

/// The successor of `b` that is not `exit`; `exit` itself if there is no other.
fn stay(f: &SsaFn, b: BlockId, exit: BlockId) -> BlockId {
    let mut on = exit;
    f.blocks[b.index()].term.for_each_succ(|s| on = if s == exit { on } else { s });
    on
}

/// Puts `times` iterations of a loop into one. If their number is known, the test that ends it says "go on" in all of them
/// but one. `whole`: they are all iterations, and the loop goes; then, if their number is not known by a test, the last
/// one never gets back to the start.
fn repeat(f: &mut SsaFn, p: &Plan, times: usize, whole: bool) -> Vec<Cloned> {
    let exit = p.exit(f);
    let clones: Vec<Cloned> = (1..times).map(|_| clone_blocks(f, &p.blocks)).collect();
    let version = |i: usize, b: BlockId| if i == 0 { b } else { clones[i - 1].block(b) };
    for i in 0..times {
        // (Iteration `times` is the first one again.)
        let (old, new) = (version(i, p.header), version((i + 1) % times, p.header));
        for &l in &p.latches {
            if old != new {
                redirect(f, version(i, l), old, new);
            }
        }
    }
    if let (Some(count), Some(exit)) = (&p.count, exit) {
        let last = count.konst.map_or(0, |n| (n % times as u64) as usize);
        for i in 0..times {
            let b = version(i, count.block);
            if i != last {
                let on = stay(f, b, exit);
                resolve(f, b, on);
            } else if whole {
                resolve(f, b, exit);
            }
        }
    }
    if whole && p.count.is_none() {
        let never = f.new_block();
        f.blocks[never.index()].term = Terminator::Unreachable;
        for &l in &p.latches {
            let last = version(times - 1, l);
            f.blocks[last.index()].term.remap_succs(|s| *s = if *s == p.header { never } else { *s });
            edge_removed(f, last, p.header);
        }
    }
    if whole {
        for b in (0..times).flat_map(|i| p.blocks.iter().map(move |&b| (i, b))) {
            let b = &mut f.blocks[version(b.0, b.1).index()];
            b.loop_depth = b.loop_depth.saturating_sub(1);
        }
    }
    clones
}

#[derive(Clone, Copy)]
enum SplitKind {
    Bin(IntBinOp, u64),
    /// Idempotent `Min`/`Max` (`Select(ICmp(op, a, b), a, b)`): extra accumulators initialize to `start` itself!
    Ext(ICmpOp),
}

struct SplitRed {
    phi_idx: usize,
    phi_dst: Val,
    ty: Ty,
    kind: SplitKind,
    next_v: Val,
    /// Intermediate defs in the reduction update chain (`Select`, `IntBin`, `ICmp`) also stripped from `c.vals`.
    extras: [Option<Val>; 2],
}

/// Finds up to 2 associative integer reduction phis in a single-exit call-free loop that can be split into `times`
/// independent parallel accumulators inside `group()` (breaking serial loop-carried `Add`/`Mul`/`And`/`Or`/`Xor` and
/// conditional `Select(c, acc op delta, acc)` latency chains!).
fn find_split_reds(
    f: &SsaFn,
    p: &Plan,
    before: BlockId,
    count_block: BlockId,
    exit: BlockId,
    times: usize,
) -> Vec<SplitRed> {
    if times < 2 || !times.is_power_of_two() || p.latches.len() != 1 {
        return Vec::new();
    }
    let latch = p.latches[0];
    for &b in &p.blocks {
        let blk = &f.blocks[b.index()];
        if matches!(blk.term, Terminator::Trap | Terminator::Unreachable)
            || blk.insts.iter().any(|i| matches!(i, Inst::Call(_)))
        {
            return Vec::new();
        }
        let mut ok = true;
        blk.for_each_succ(|s| {
            if !p.blocks.contains(&s) && !(b == count_block && s == exit) {
                ok = false;
            }
        });
        if !ok {
            return Vec::new();
        }
    }
    let find_inst = |v: Val| -> Option<&Inst> {
        for &b in &p.blocks {
            if let Some(i) = f.blocks[b.index()].insts.iter().find(|i| i.dst() == Some(v)) {
                return Some(i);
            }
        }
        None
    };
    let assoc_id = |ty: Ty, op: IntBinOp| -> Option<u64> {
        match op {
            IntBinOp::Add | IntBinOp::Or | IntBinOp::Xor => Some(0),
            IntBinOp::Mul => Some(1),
            IntBinOp::And => Some(ty.mask_u64()),
            _ => None,
        }
    };
    let h = p.header;
    let bottom = p.bottom_tested();
    let mut out = Vec::new();
    for (phi_idx, phi) in f.blocks[h.index()].phis.iter().enumerate() {
        if out.len() >= 2 {
            break;
        }
        let ty = phi.ty;
        if !matches!(ty, Ty::I8 | Ty::I16 | Ty::I32 | Ty::I64) {
            continue;
        }
        let Some(&(_, next_v)) = phi.args.iter().find(|a| a.0 == latch) else { continue };
        if !phi.args.iter().any(|a| a.0 == before) || next_v == phi.dst {
            continue;
        }
        let find_phi = |v: Val| -> Option<&Phi> {
            for &b in &p.blocks {
                if b != h
                    && let Some(bp) = f.blocks[b.index()].phis.iter().find(|bp| bp.dst == v)
                {
                    return Some(bp);
                }
            }
            None
        };
        let match_update = |v: Val| -> Option<(SplitKind, Option<Val>, usize)> {
            match find_inst(v) {
                Some(&Inst::IntBin { ty: t, op, lhs, rhs, .. }) if t == ty && ((lhs == phi.dst) ^ (rhs == phi.dst)) => {
                    let id = assoc_id(ty, op)?;
                    Some((SplitKind::Bin(op, id), None, 1))
                }
                Some(&Inst::IntBinImm { ty: t, op, lhs, .. }) if t == ty && lhs == phi.dst => {
                    let id = assoc_id(ty, op)?;
                    Some((SplitKind::Bin(op, id), None, 1))
                }
                Some(&Inst::Select { ty: t, cond, tval, fval, .. })
                    if t == ty && ((tval == phi.dst) ^ (fval == phi.dst)) =>
                {
                    let u = if tval == phi.dst { fval } else { tval };
                    let bin_op = match find_inst(u) {
                        Some(&Inst::IntBin { ty: t2, op, lhs, rhs, .. })
                            if t2 == ty && ((lhs == phi.dst) ^ (rhs == phi.dst)) =>
                        {
                            Some(op)
                        }
                        Some(&Inst::IntBinImm { ty: t2, op, lhs, .. }) if t2 == ty && lhs == phi.dst => Some(op),
                        _ => None,
                    };
                    if let Some(op) = bin_op {
                        let id = assoc_id(ty, op)?;
                        Some((SplitKind::Bin(op, id), Some(u), 2))
                    } else if let Some(&Inst::ICmp { ty: ct, op, lhs, rhs, .. }) = find_inst(cond)
                        && ct == ty
                        && !matches!(op, ICmpOp::Eq | ICmpOp::Ne)
                        && ((lhs == tval && rhs == fval) || (lhs == fval && rhs == tval))
                    {
                        let canon = if lhs == tval { op } else { op.invert() };
                        Some((SplitKind::Ext(canon), Some(cond), 2))
                    } else {
                        None
                    }
                }
                _ => None,
            }
        };
        // Match direct `IntBin`/`Select` updates OR diamond `Phi((skip, phi.dst), (then, update))` (e.g. enum
        // `match v { Value::Int { val } => if pred(val) { acc += val }, _ => {} }` in Nushell `filter+sum`!).
        let (kind, extras, want_phi, want_e0) = if let Some((kind, e0, wp)) = match_update(next_v) {
            (kind, [e0, None], wp, usize::from(e0.is_some()))
        } else if let Some(bp) = find_phi(next_v)
            && bp.ty == ty
            && bp.args.len() >= 2
        {
            let mut u_top: Option<Val> = None;
            let mut self_cnt = 0usize;
            let mut u_cnt = 0usize;
            let mut ok = true;
            for &(_, av) in &bp.args {
                if av == phi.dst {
                    self_cnt += 1;
                } else if u_top.is_none_or(|prev| prev == av) {
                    u_top = Some(av);
                    u_cnt += 1;
                } else {
                    ok = false;
                }
            }
            let Some(u0) = u_top.filter(|_| ok && self_cnt >= 1 && u_cnt >= 1) else { continue };
            let Some((kind, e1, wp)) = match_update(u0) else { continue };
            (kind, [Some(u0), e1], wp + self_cnt, u_cnt)
        } else {
            continue;
        };
        // Verify exact use isolation so splitting cannot break any external use or `repair()`.
        let (mut in_phi, mut in_next, mut in_e0, mut in_e1) = (0usize, 0usize, 0usize, 0usize);
        let mut bad = false;
        for (bi, blk) in f.blocks.iter().enumerate() {
            let b = BlockId(bi as u32);
            let inside = p.blocks.contains(&b);
            for bp in &blk.phis {
                for &(from, v) in &bp.args {
                    if inside {
                        if v == phi.dst {
                            in_phi += 1;
                        }
                        if v == next_v {
                            in_next += 1;
                        }
                        if Some(v) == extras[0] {
                            in_e0 += 1;
                        }
                        if Some(v) == extras[1] {
                            in_e1 += 1;
                        }
                    } else {
                        if v == phi.dst && bottom {
                            bad = true;
                        }
                        if v == next_v && !(b == exit && bottom && from == latch) {
                            bad = true;
                        }
                        if Some(v) == extras[0] || Some(v) == extras[1] {
                            bad = true;
                        }
                    }
                }
            }
            let mut check = |v: Val| {
                if inside {
                    if v == phi.dst {
                        in_phi += 1;
                    }
                    if v == next_v {
                        in_next += 1;
                    }
                    if Some(v) == extras[0] {
                        in_e0 += 1;
                    }
                    if Some(v) == extras[1] {
                        in_e1 += 1;
                    }
                } else if (v == phi.dst && bottom) || v == next_v || Some(v) == extras[0] || Some(v) == extras[1] {
                    bad = true;
                }
            };
            blk.insts.iter().for_each(|i| i.for_each_use(&mut check));
            blk.term.for_each_use(&mut check);
        }
        let want_e1 = usize::from(extras[1].is_some());
        if !bad && in_phi == want_phi && in_next == 1 && in_e0 == want_e0 && in_e1 == want_e1 {
            out.push(SplitRed { phi_idx, phi_dst: phi.dst, ty, kind, next_v, extras });
        }
    }
    out
}

/// Puts `times` (a power of two) iterations into one, in a loop of its own before `p`, which does the rest. Returns the
/// copies and the counter of the new loop.
fn group(f: &mut SsaFn, p: &Plan, times: usize) -> (Vec<Cloned>, Val) {
    let h = p.header;
    let (count, exit) = p.count.as_ref().zip(p.exit(f)).expect("a loop with a count");
    let before = entry(f, h, &p.latches);
    debug_assert!(!unwinds(&f.blocks[before.index()]), "unroll preheader must not contain an unwinding call");
    let split_reds = find_split_reds(f, p, before, count.block, exit, times);
    let mut clones: Vec<Cloned> = (0..times).map(|_| clone_blocks(f, &p.blocks)).collect();
    let head = |i: usize| clones[i].block(h);
    for (i, copy) in clones.iter().enumerate() {
        if i + 1 < times {
            p.latches.iter().for_each(|&l| _ = redirect(f, copy.block(l), head(i), head(i + 1)));
        }
        if i + 1 < times || !p.bottom_tested() {
            let b = copy.block(count.block);
            let on = stay(f, b, exit);
            resolve(f, b, on);
        }
    }

    // How many groups there are. A loop with the test at the end runs once more than the test says "go on". (If that
    // is 2^64, this is 0, and the loop does it all.)
    let mut out = Vec::new();
    let mut n = emit_count(f, &mut out, count);
    let ty = f.val_ty(n);
    if p.bottom_tested() {
        let lhs = n;
        n = f.new_val(ty);
        out.push(Inst::IntBinImm { dst: n, ty, op: IntBinOp::Add, lhs, imm: 1 });
    }
    let groups = f.new_val(ty);
    let imm = times.trailing_zeros() as u64;
    out.push(Inst::IntBinImm { dst: groups, ty, op: IntBinOp::LShr, lhs: n, imm });
    f.blocks[before.index()].insts.extend(out);
    let ne = |lhs: Val, then_bb: BlockId, else_bb: BlockId| Terminator::BrICmpImm {
        ty,
        op: ICmpOp::Ne,
        lhs,
        imm: 0,
        then_bb,
        else_bb,
    };
    f.blocks[before.index()].term = ne(groups, head(0), h);

    // The end of the last copy: back while there are groups, else on in the loop after it.
    let depth = f.blocks[h.index()].loop_depth;
    let (counter, less) = (f.new_val(ty), f.new_val(ty));
    let last = clones[times - 1].block(p.latches[0]);
    let after = f.new_block();
    f.blocks[after.index()].loop_depth = depth;
    let dec = Inst::IntBinImm { dst: less, ty, op: IntBinOp::Sub, lhs: counter, imm: 1 };
    let (from, to_h) = if p.bottom_tested() {
        // While there are groups the test need not be asked. Where it goes, its phi arguments follow.
        f.blocks[last.index()].insts.push(dec);
        let test = std::mem::replace(&mut f.blocks[last.index()].term, ne(less, head(0), after));
        f.blocks[after.index()].term = test;
        for a in f.blocks[exit.index()].phis.iter_mut().flat_map(|p| &mut p.args) {
            a.0 = if a.0 == last { after } else { a.0 };
        }
        (last, after)
    } else {
        f.blocks[last.index()].term.remap_succs(|s| *s = if *s == head(times - 1) { after } else { *s });
        f.blocks[after.index()].insts.push(dec);
        let to_h = if split_reds.is_empty() {
            after
        } else {
            // Keep the parallel-accumulator combine tree outside the unrolled loop on the exit edge to `h`.
            let merge = f.new_block();
            f.blocks[merge.index()].loop_depth = depth.saturating_sub(1);
            f.blocks[merge.index()].term = Terminator::Jump(h);
            merge
        };
        f.blocks[after.index()].term = ne(less, head(0), if split_reds.is_empty() { h } else { to_h });
        (after, to_h)
    };
    f.blocks[after.index()].term.remap_succs(|s| *s = if *s == head(times - 1) { h } else { *s });
    for i in 0..f.blocks[h.index()].phis.len() {
        let args = &mut f.blocks[head(times - 1).index()].phis[i].args;
        let at = args.iter().position(|a| a.0 == last);
        let v = at.map(|at| args.remove(at).1);
        let start = f.blocks[h.index()].phis[i].args.iter().find(|a| a.0 == before).map(|a| a.1);
        if let (Some(v), Some(start)) = (v, start) {
            f.blocks[h.index()].phis[i].args.push((to_h, v));
            f.blocks[head(0).index()].phis[i].args.extend([(before, start), (from, v)]);
        }
    }
    f.blocks[head(0).index()].phis.push(Phi { dst: counter, ty, args: vec![(before, groups), (from, less)] });
    // Break serial loop-carried reduction chains by giving each unrolled copy its own independent accumulator phi
    // (`acc_0 = init`, `acc_1..acc_{times-1} = identity`) and combining once in `to_h` (outside the unrolled loop)!
    let heads: Vec<BlockId> = (0..times).map(head).collect();
    for sr in split_reds {
        let latch = p.latches[0];
        let start_val =
            f.blocks[heads[0].index()].phis[sr.phi_idx].args.iter().find(|a| a.0 == before).expect("before arg").1;
        let id_val = match sr.kind {
            SplitKind::Bin(_, identity) => {
                let v = f.new_val(sr.ty);
                f.blocks[before.index()].insts.push(Inst::Const { dst: v, ty: sr.ty, val: identity });
                v
            }
            SplitKind::Ext(_) => start_val,
        };
        let vs: Vec<Val> = (0..times).map(|k| clones[k].val(sr.next_v)).collect();
        for a in &mut f.blocks[heads[0].index()].phis[sr.phi_idx].args {
            if a.0 == from {
                a.1 = vs[0];
            }
        }
        for k in 1..times {
            let acc_k = f.new_val(sr.ty);
            f.blocks[heads[0].index()].phis.push(Phi {
                dst: acc_k,
                ty: sr.ty,
                args: vec![(before, id_val), (from, vs[k])],
            });
            f.blocks[heads[k].index()].phis[sr.phi_idx].args = vec![(clones[k - 1].block(latch), acc_k)];
        }
        let mut cur = vs.clone();
        while cur.len() > 1 {
            let mut next = Vec::with_capacity(cur.len().div_ceil(2));
            for pair in cur.chunks(2) {
                if pair.len() == 2 {
                    let dst = f.new_val(sr.ty);
                    match sr.kind {
                        SplitKind::Bin(op, _) => {
                            f.blocks[to_h.index()].insts.push(Inst::IntBin {
                                dst,
                                ty: sr.ty,
                                op,
                                lhs: pair[0],
                                rhs: pair[1],
                            });
                        }
                        SplitKind::Ext(cmp_op) => {
                            let c = f.new_val(Ty::I8);
                            f.blocks[to_h.index()].insts.push(Inst::ICmp {
                                dst: c,
                                ty: sr.ty,
                                op: cmp_op,
                                lhs: pair[0],
                                rhs: pair[1],
                            });
                            f.blocks[to_h.index()].insts.push(Inst::Select {
                                dst,
                                ty: sr.ty,
                                cond: c,
                                tval: pair[0],
                                fval: pair[1],
                            });
                        }
                    }
                    next.push(dst);
                } else {
                    next.push(pair[0]);
                }
            }
            cur = next;
        }
        let combined = cur[0];
        for a in &mut f.blocks[h.index()].phis[sr.phi_idx].args {
            if a.0 == to_h {
                a.1 = combined;
            }
        }
        if p.bottom_tested() {
            let v_last = vs[times - 1];
            for phi in &mut f.blocks[exit.index()].phis {
                for a in &mut phi.args {
                    if a.0 == after && a.1 == v_last {
                        a.1 = combined;
                    }
                }
            }
        }
        for c in &mut clones {
            c.vals.retain(|&(_, orig, _)| {
                orig != sr.phi_dst && orig != sr.next_v && Some(orig) != sr.extras[0] && Some(orig) != sr.extras[1]
            });
        }
    }
    (clones, counter)
}

/// The block all ways into the loop with header `h` lead through, which ends in a jump to it: a new one if there is none.
pub fn entry(f: &mut SsaFn, h: BlockId, latches: &[BlockId]) -> BlockId {
    let outside: Vec<BlockId> =
        f.blocks[h.index()].phis[0].args.iter().map(|a| a.0).filter(|b| !latches.contains(b)).collect();
    if let [b] = outside[..]
        && matches!(f.blocks[b.index()].term, Terminator::Jump(_))
        && !unwinds(&f.blocks[b.index()])
    {
        return b;
    }
    let new = f.new_block();
    f.blocks[new.index()].term = Terminator::Jump(h);
    f.blocks[new.index()].loop_depth = f.blocks[h.index()].loop_depth.saturating_sub(1);
    for b in &outside {
        f.blocks[b.index()].term.remap_succs(|s| *s = if *s == h { new } else { *s });
    }
    for i in 0..f.blocks[h.index()].phis.len() {
        let p = &mut f.blocks[h.index()].phis[i];
        let ty = p.ty;
        let args: Vec<(BlockId, Val)> = p.args.iter().copied().filter(|a| outside.contains(&a.0)).collect();
        p.args.retain(|a| !outside.contains(&a.0));
        let v = if let [(_, v)] = args[..] {
            v
        } else {
            let dst = f.new_val(ty);
            f.blocks[new.index()].phis.push(Phi { dst, ty, args });
            dst
        };
        f.blocks[h.index()].phis[i].args.push((new, v));
    }
    new
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testgen::{self, Build, Rng};

    /// A counted loop that hands values on, with a store per iteration and sometimes another way out.
    fn counted(seed: u64) -> SsaFn {
        let r = &mut Rng(seed);
        let (mut b, ps) = Build::new(3, 7);
        let k: Vec<Val> = (0..3).map(|_| b.konst(r.next() % 40)).collect();
        let (start, limit) = match r.below(4) {
            0 => (k[0], k[1]),
            1 => (ps[0], ps[1]),
            2 => (k[0], ps[1]),
            _ => (ps[0], k[1]),
        };
        let (head, body, side, latch, exit, out) = (1, 2, 3, 4, 5, 6);
        let top = r.one_in(2);
        let first = if top { head } else { body };
        b.jump(first);
        b.to(first);
        let i = b.phi(&[(0, start)]);
        let vars: Vec<Val> = (0..5).map(|n| b.phi(&[(0, if n < 3 { ps[n] } else { k[n - 3] })])).collect();
        let step = r.pick(&[1, 1, 1, 2, 3, 5, 8]);
        let down = r.one_in(3);
        let up = [ICmpOp::ULt, ICmpOp::ULt, ICmpOp::Ne, ICmpOp::Ne, ICmpOp::ULe, ICmpOp::SLt];
        let op = r.pick(if down { &[ICmpOp::UGt, ICmpOp::Ne, ICmpOp::UGe, ICmpOp::SGt] } else { &up });
        if top {
            b.br(op, i, limit, body, exit);
        }
        b.to(body);
        let (p, q) = (r.pick(&vars), r.pick(&vars));
        let new = b.bin(r.pick(&[IntBinOp::Add, IntBinOp::Xor, IntBinOp::Mul]), p, q);
        let kind = crate::ir::GlobalKind::Data(1);
        let base = b.def(Ty::Ptr, |dst| Inst::GlobalAddr { dst, kind });
        let ptr = b.def(Ty::Ptr, |dst| Inst::PtrIdx { dst, base, idx: i, scale: 3 });
        b.f.blocks[body as usize].insts.push(Inst::Store { ty: Ty::I64, ptr, off: 0, val: p });
        let next = if r.one_in(3) {
            // Another way out, or a way round.
            b.br_imm(ICmpOp::Eq, new, r.next() % 30, side, latch);
            b.to(side);
            let v = b.imm(IntBinOp::Add, new, 7);
            let round = r.one_in(2);
            b.jump(if round { latch } else { out });
            b.to(latch);
            if round { b.phi(&[(body, new), (side, v)]) } else { new }
        } else {
            b.jump(latch);
            b.to(latch);
            new
        };
        let j = match r.below(6) {
            0 if down => b.imm(IntBinOp::LShr, i, 1),
            1 if !down => b.imm(IntBinOp::Mul, i, 1 + step),
            _ => b.imm(if down { IntBinOp::Sub } else { IntBinOp::Add }, i, step),
        };
        if top {
            b.jump(head)
        } else {
            b.br(op, j, limit, body, exit)
        }
        b.arg(i, latch, j);
        for n in 0..5 {
            // Handed on, computed, or as it was.
            let v = match r.below(8) {
                0 => next,
                1 => vars[n],
                _ if n == 0 => next,
                _ => vars[n - 1],
            };
            b.arg(vars[n], latch, v);
        }
        b.to(exit);
        b.ret(&vars);
        b.to(out);
        b.ret(&[i, new]);
        let mut f = b.f;
        crate::sccp::compact_unreachable_blocks(&mut f);
        f
    }

    fn check(before: &SsaFn, f: &SsaFn, seed: u64) {
        let texts = || format!("{}\n{}", crate::dump::text(before), crate::dump::text(f));
        f.verify().unwrap_or_else(|e| panic!("{e}\n{}", texts()));
        testgen::same(before, f, seed).unwrap_or_else(|e| panic!("{e}\n{}", texts()));
    }

    /// `v = 3; loop { A: if v == p { goto C } B: v = q >> 3; if n == 0 { goto C } n -= 1; goto A; C: v += 1; if v >= 3
    /// { return v } }`, begun in A or in B: in one pass over the blocks, A only sees the 3.
    #[test]
    fn a_cycle_with_two_entries_is_not_tried() {
        for (first, second) in [(2, 3), (3, 2)] {
            let (mut b, p) = Build::new(3, 6);
            let (three, one) = (b.konst(3), b.konst(1));
            b.jump(1);
            b.to(1);
            let v = b.phi(&[(0, three)]);
            b.br_imm(ICmpOp::ULt, p[0], 5, first, second);
            b.to(3);
            let nb = b.phi(&[(1, one)]);
            let w = b.imm(IntBinOp::LShr, p[2], 3);
            let left = b.imm(IntBinOp::Sub, nb, 1);
            b.br_imm(ICmpOp::Ne, nb, 0, 2, 4);
            b.to(2);
            let (va, na) = (b.phi(&[(1, v), (3, w)]), b.phi(&[(1, one), (3, left)]));
            b.br(ICmpOp::Eq, va, p[1], 4, 3);
            b.arg(nb, 2, na);
            b.to(4);
            let r = b.phi(&[(2, va), (3, w)]);
            let next = b.imm(IntBinOp::Add, r, 1);
            b.arg(v, 4, next);
            b.br_imm(ICmpOp::ULt, next, 3, 1, 5);
            b.to(5);
            b.ret(&[next]);
            let mut f = b.f.clone();
            f.verify().unwrap();
            assert_eq!(full(&mut f, 3) + partial(&mut f, 3, &mut Vec::new()), 0);
        }
    }

    #[test]
    fn random_functions_do_the_same() {
        let (mut whole, mut some) = (0, 0);
        for seed in 0..20_000 {
            let mut f = if seed % 2 == 0 { testgen::function(seed) } else { counted(seed) };
            if seed % 3 == 0 {
                crate::sccp::run(&mut f);
                crate::gvn::run(&mut f, 1);
                crate::rotate::run(&mut f);
            }
            let before = f.clone();
            if seed % 4 < 2 {
                whole += full(&mut f, 3);
                check(&before, &f, seed);
            }
            some += partial(&mut f, 3, &mut Vec::new());
            check(&before, &f, seed);
            crate::sccp::run(&mut f);
            check(&before, &f, seed);
        }
        assert!(whole > 1000 && some > 1000, "{whole} {some}");
    }

    /// `for i in 0..n { a[i] = i }`, tested at the bottom.
    fn fill(n: Option<u64>) -> SsaFn {
        let (mut b, ps) = Build::new(1, 3);
        let limit = n.map_or(ps[0], |n| b.konst(n));
        let zero = b.konst(0);
        b.jump(1);
        b.to(1);
        let i = b.phi(&[(0, zero)]);
        let base = b.def(Ty::Ptr, |dst| Inst::GlobalAddr { dst, kind: crate::ir::GlobalKind::Data(1) });
        let ptr = b.def(Ty::Ptr, |dst| Inst::PtrIdx { dst, base, idx: i, scale: 3 });
        b.f.blocks[1].insts.push(Inst::Store { ty: Ty::I64, ptr, off: 0, val: i });
        let j = b.imm(IntBinOp::Add, i, 1);
        b.arg(i, 1, j);
        b.br(ICmpOp::ULt, j, limit, 1, 2);
        b.to(2);
        b.ret(&[j]);
        b.f
    }

    /// Unrolling one puts a block in front of it, which is where the one before it leaves to from then on.
    #[test]
    fn a_loop_right_after_a_loop() {
        for (n, op) in [(2, ICmpOp::ULt), (3, ICmpOp::Ne), (4, ICmpOp::ULt)] {
            let before = testgen::loops_in_a_row(n, op);
            let mut f = before.clone();
            assert_eq!(partial(&mut f, 3, &mut Vec::new()), n as usize);
            (0..40).for_each(|seed| check(&before, &f, seed));
        }
    }

    /// `loop { x = (i ^ last) * K; s += x; last = X; j += STEP; i += 1 }`, where `X` is the counter, the sum or `j`, after
    /// or before the step (optfuzz seed 50037: the old unroller gave the copies a countdown or a part of the sum).
    #[test]
    fn copies_get_the_right_counter_and_sum_from_the_one_before() {
        // (`j` starts anywhere, so it wraps around, up and down.)
        for (which, step) in (0..6).map(|w| (w, 3)).chain([(4, 3u64.wrapping_neg()), (5, 3u64.wrapping_neg())]) {
            let (mut b, ps) = Build::new(3, 3);
            let (n, zero) = (b.imm(IntBinOp::And, ps[0], 63), b.konst(0));
            b.br_imm(ICmpOp::Ne, n, 0, 1, 2);
            b.to(1);
            let [i, s, last, j] = [zero, ps[1], ps[2], ps[1]].map(|v| b.phi(&[(0, v)]));
            let x = b.bin(IntBinOp::Xor, i, last);
            let x = b.imm(IntBinOp::Mul, x, 0x517c_c1b7_2722_0a95);
            let s2 = b.bin(IntBinOp::Add, s, x);
            let i2 = b.imm(IntBinOp::Add, i, 1);
            let j2 = b.imm(IntBinOp::Add, j, step);
            for (phi, v) in [(i, i2), (s, s2), (j, j2), (last, [i2, i, s2, s, j2, j][which])] {
                b.arg(phi, 1, v);
            }
            b.br(ICmpOp::ULt, i2, n, 1, 2);
            b.to(2);
            let ends = [(ps[1], s2), (ps[2], last), (ps[1], j2)].map(|(a, v)| b.phi(&[(0, a), (1, v)]));
            b.ret(&ends);
            let before = b.f;
            assert_eq!(before.verify(), Ok(()));
            let mut f = before.clone();
            // With this iteration's sum in the next one's product, that one has to wait: no use in copies.
            assert_eq!(partial(&mut f, 3, &mut Vec::new()), usize::from(which != 2), "{which}");
            (0..100).for_each(|seed| check(&before, &f, seed));
            crate::sums::run(&mut f);
            crate::lsr::countdown(&mut f);
            (0..100).for_each(|seed| check(&before, &f, seed));
        }
    }

    fn loops(f: &SsaFn) -> usize {
        let (dom, preds) = DomTree::compute_with_preds(f);
        LoopForest::build(f, &dom, &preds).loops.len()
    }

    #[test]
    fn small_counts_unroll_fully_and_large_ones_partly() {
        let mut f = fill(Some(8));
        assert_eq!((full(&mut f, 2), loops(&f)), (1, 0));
        let mut f = fill(Some(1000));
        assert_eq!(full(&mut f, 3), 0);
        let mut done = Vec::new();
        assert_eq!((partial(&mut f, 3, &mut done), loops(&f)), (1, 1));
        assert_eq!(partial(&mut f, 3, &mut done), 0, "once is enough");
        let mut f = fill(None);
        assert_eq!((partial(&mut f, 3, &mut done), loops(&f)), (1, 2));
        assert_eq!(partial(&mut f, 3, &mut done), 0, "once is enough");
    }

    /// `while b != 0 { (a, b) = (b, a % b) }`, tested at the bottom: two iterations need no copies.
    /// `r = 1; e = start; while e != 0 { if e & 1 == 1 { r = r * x % m }; x = x * x % m; e = step(e) }`
    fn power(start: Option<u64>, step: IntBinOp, by: u64) -> SsaFn {
        let (mut b, p) = Build::new(3, 5);
        let (one, start) = (b.konst(1), start.map(|e| b.konst(e)).unwrap_or(p[2]));
        let m = b.imm(IntBinOp::Or, p[1], 1);
        b.jump(1);
        b.to(1);
        let (r, x, e) = (b.phi(&[(0, one)]), b.phi(&[(0, p[0])]), b.phi(&[(0, start)]));
        b.br_imm(ICmpOp::Ne, e, 0, 2, 4);
        b.to(2);
        let odd = b.imm(IntBinOp::And, e, 1);
        let is_odd = b.def(Ty::I8, |dst| Inst::ICmpImm { dst, ty: Ty::I64, op: ICmpOp::Ne, lhs: odd, imm: 0 });
        let (rx, xx) = (b.bin(IntBinOp::Mul, r, x), b.bin(IntBinOp::Mul, x, x));
        let rx = b.bin(IntBinOp::URem, rx, m);
        b.jump(3);
        b.to(3);
        let r2 = b.def(Ty::I64, |dst| Inst::Select { dst, ty: Ty::I64, cond: is_odd, tval: rx, fval: r });
        let xx = b.bin(IntBinOp::URem, xx, m);
        let e2 = b.imm(step, e, by);
        b.arg(r, 3, r2);
        b.arg(x, 3, xx);
        b.arg(e, 3, e2);
        b.jump(1);
        b.to(4);
        b.ret(&[r]);
        assert_eq!(b.f.verify(), Ok(()));
        b.f
    }

    #[test]
    fn a_loop_that_ends_when_tried() {
        // The start, the step and whether it can be known when it ends.
        let cases = [
            (Some(65537), IntBinOp::LShr, 1, true),
            (Some(0), IntBinOp::LShr, 1, true),
            (Some(1), IntBinOp::LShr, 1, true),
            (Some(100), IntBinOp::UDiv, 3, true),
            (None, IntBinOp::LShr, 1, false),
            // It never ends, or later than anybody waits for.
            (Some(5), IntBinOp::Or, 1, false),
            (Some(1 << 40), IntBinOp::Sub, 1 << 20, false),
        ];
        for (start, step, by, ends) in cases {
            let before = power(start, step, by);
            let mut f = before.clone();
            assert_eq!(full(&mut f, 3), ends as usize, "{start:?} {step:?} {by}");
            assert_eq!(loops(&f), !ends as usize, "{start:?} {step:?} {by}: {}", crate::dump::text(&f));
            if ends {
                (0..20).for_each(|seed| check(&before, &f, seed));
                crate::sccp::run(&mut f);
                (0..20).for_each(|seed| check(&before, &f, seed));
                assert!(f.blocks.len() <= 2, "{}", crate::dump::text(&f));
            }
        }
    }

    #[test]
    fn two_iterations_of_a_loop_that_swaps() {
        let (mut b, p) = Build::new(2, 3);
        b.br_imm(ICmpOp::Ne, p[1], 0, 1, 2);
        b.to(1);
        let (x, y) = (b.phi(&[(0, p[0])]), b.phi(&[(0, p[1])]));
        let r = b.bin(IntBinOp::URem, x, y);
        b.arg(x, 1, y);
        b.arg(y, 1, r);
        b.br_imm(ICmpOp::Ne, r, 0, 1, 2);
        b.to(2);
        let out = b.phi(&[(0, p[0]), (1, y)]);
        b.ret(&[out]);
        let mut f = b.f.clone();
        let mut done = Vec::new();
        assert_eq!((partial(&mut f, 3, &mut done), loops(&f)), (1, 1));
        assert_eq!(partial(&mut f, 3, &mut done), 0, "once is enough");
        crate::sccp::run(&mut f);
        check(&b.f, &f, 7);
        // What the last copy hands on is what the first one starts with.
        let divs = |f: &SsaFn| f.blocks.iter().flat_map(|b| &b.insts).filter(|i| i.dst().is_some()).count();
        assert_eq!(divs(&f), 4, "two parameters and two divisions: {}", crate::dump::text(&f));
    }

    #[test]
    fn even_nonzero_brif_and_select_conditions_are_truthy() {
        // `i = 4u8; sum = 0; while i != 0 { sum += (i != 0 ? 10 : 0); i -= 2 }` via `BrIf(i)` and `Select(i)`.
        // Previously `Trial` tested `c & 1 == 1` and falsely exited on iteration 0 with `i = 4`!
        let (mut b, p) = Build::new(1, 4);
        let start = b.def(Ty::I8, |dst| Inst::Const { dst, ty: Ty::I8, val: 4 });
        let zero = b.konst(0);
        let ten = b.konst(10);
        b.jump(1);
        b.to(1);
        let i = b.f.new_val(Ty::I8);
        b.f.blocks[1].phis.push(Phi { dst: i, ty: Ty::I8, args: vec![(BlockId(0), start)] });
        let sum = b.phi(&[(0, zero)]);
        b.f.blocks[1].term = Terminator::BrIf { cond: i, then_bb: BlockId(2), else_bb: BlockId(3) };
        b.to(2);
        let add = b.def(Ty::I64, |dst| Inst::Select { dst, ty: Ty::I64, cond: i, tval: ten, fval: p[0] });
        let sum1 = b.bin(IntBinOp::Add, sum, add);
        let i1 = b.def(Ty::I8, |dst| Inst::IntBinImm { dst, ty: Ty::I8, op: IntBinOp::Sub, lhs: i, imm: 2 });
        b.arg(i, 2, i1);
        b.arg(sum, 2, sum1);
        b.jump(1);
        b.to(3);
        b.ret(&[sum]);
        let before = b.f.clone();
        before.verify().unwrap();
        let mut f = before.clone();
        let n = full(&mut f, 3);
        assert_eq!(n, 1, "known 2-iteration loop should fully unroll");
        check(&before, &f, 1);
        let r = crate::interp::run_with(&f, &[999], 64, |_, _| {});
        assert_eq!(r.end, crate::interp::End::Ret(vec![20]), "{}", crate::dump::text(&f));
    }

    #[test]
    fn cold_panic_exit_does_not_block_sum_unrolling() {
        // `for i in 0..n { if i == 9999 { cold_trap } sum += i * 3 }`
        let (mut b, ps) = Build::new(2, 5);
        let zero = b.konst(0);
        let n = b.imm(IntBinOp::And, ps[0], 63);
        b.br_imm(ICmpOp::Ne, n, 0, 1, 4);
        b.to(1);
        let (i, sum) = (b.phi(&[(0, zero)]), b.phi(&[(0, zero)]));
        b.br_imm(ICmpOp::Eq, i, 9999, 3, 2);
        b.to(2);
        let term = b.imm(IntBinOp::Mul, i, 3);
        let sum2 = b.bin(IntBinOp::Add, sum, term);
        let i2 = b.imm(IntBinOp::Add, i, 1);
        b.arg(i, 2, i2);
        b.arg(sum, 2, sum2);
        b.br(ICmpOp::ULt, i2, n, 1, 4);
        b.to(3);
        b.f.blocks[3].is_cold = true;
        b.f.blocks[3].term = Terminator::Trap;
        b.to(4);
        let out = b.phi(&[(0, zero), (2, sum2)]);
        b.ret(&[out]);
        let before = b.f;
        before.verify().unwrap();
        let mut f = before.clone();
        assert_eq!(partial(&mut f, 3, &mut Vec::new()), 1, "cold panic exit must not block sum unrolling");
        (0..40).for_each(|seed| check(&before, &f, seed));
    }

    #[test]
    fn wave110_peel_first_iter_branch_and_slp_4x_unroll() {
        // 1. First-iteration-only branch (`first = 1u8; while i < n { acc += if first != 0 { 100 } else { i * 3 }; first = 0u8; i += 1 }`)
        let (mut b, ps) = Build::new(1, 6);
        let zero = b.konst(0);
        let zero8 = b.def(Ty::I8, |dst| Inst::Const { dst, ty: Ty::I8, val: 0 });
        let one8 = b.def(Ty::I8, |dst| Inst::Const { dst, ty: Ty::I8, val: 1 });
        let hundred = b.konst(100);
        let n = b.imm(IntBinOp::And, ps[0], 31);
        b.br_imm(ICmpOp::Ne, n, 0, 1, 5);
        b.to(1);
        let (i, acc) = (b.phi(&[(0, zero)]), b.phi(&[(0, zero)]));
        let first = b.f.new_val(Ty::I8);
        b.f.blocks[1].phis.push(Phi { dst: first, ty: Ty::I8, args: vec![(BlockId(0), one8)] });
        b.f.blocks[1].term = Terminator::BrIf { cond: first, then_bb: BlockId(2), else_bb: BlockId(3) };
        b.to(2);
        let a_first = b.bin(IntBinOp::Add, acc, hundred);
        b.jump(4);
        b.to(3);
        let term = b.imm(IntBinOp::Mul, i, 3);
        let a_rest = b.bin(IntBinOp::Add, acc, term);
        b.jump(4);
        b.to(4);
        let acc2 = b.phi(&[(2, a_first), (3, a_rest)]);
        let i2 = b.imm(IntBinOp::Add, i, 1);
        b.arg(i, 4, i2);
        b.arg(acc, 4, acc2);
        b.arg(first, 4, zero8);
        b.br(ICmpOp::ULt, i2, n, 1, 5);
        b.to(5);
        let out = b.phi(&[(0, zero), (4, acc2)]);
        b.ret(&[out]);
        let before = b.f;
        before.verify().unwrap();

        let mut f = before.clone();
        let mut done = Vec::new();
        assert_eq!(partial(&mut f, 2, &mut done), 1, "first-iter invariant phi loop should peel");
        assert_eq!(partial(&mut f, 2, &mut done), 0, "peel must not repeat");
        crate::sccp::run(&mut f);
        f.verify().unwrap();
        // After peeling + sccp, the main loop header (`bb1`) must no longer branch on `first`!
        assert!(
            !matches!(f.blocks[1].term, Terminator::BrIf { .. }),
            "first-iter BrIf should fold out of main loop after peeling + sccp:\n{}",
            crate::dump::text(&f)
        );
        (0..40).for_each(|seed| check(&before, &f, seed));

        // 2. `vec4_slp`-shaped loop (`size = 26`, 4x F32 loads/mul/add/stores): `-O3` must unroll 4x (`LShr 2`)!
        let (mut b, ps) = Build::new(4, 3);
        let zero = b.konst(0);
        let s = b.def(Ty::F32, |dst| Inst::Const { dst, ty: Ty::F32, val: 2.5f32.to_bits() as u64 });
        b.br_imm(ICmpOp::Ne, ps[3], 0, 1, 2);
        b.to(1);
        let i = b.phi(&[(0, zero)]);
        let pa = b.def(Ty::Ptr, |dst| Inst::PtrIdx { dst, base: ps[0], idx: i, scale: 4 });
        let pb = b.def(Ty::Ptr, |dst| Inst::PtrIdx { dst, base: ps[1], idx: i, scale: 4 });
        let po = b.def(Ty::Ptr, |dst| Inst::PtrIdx { dst, base: ps[2], idx: i, scale: 4 });
        for k in 0..4i32 {
            let av = b.def(Ty::F32, |dst| Inst::Load { dst, ty: Ty::F32, ptr: pa, off: k * 4 });
            let bv = b.def(Ty::F32, |dst| Inst::Load { dst, ty: Ty::F32, ptr: pb, off: k * 4 });
            let mv = b.def(Ty::F32, |dst| Inst::FltBin { dst, ty: Ty::F32, op: FltBinOp::FMul, lhs: av, rhs: s });
            let rv = b.def(Ty::F32, |dst| Inst::FltBin { dst, ty: Ty::F32, op: FltBinOp::FAdd, lhs: mv, rhs: bv });
            b.f.blocks[1].insts.push(Inst::Store { ty: Ty::F32, ptr: po, off: k * 4, val: rv });
        }
        let i2 = b.imm(IntBinOp::Add, i, 1);
        b.arg(i, 1, i2);
        b.br(ICmpOp::ULt, i2, ps[3], 1, 2);
        b.to(2);
        b.ret(&[zero]);
        let v4 = b.f;
        v4.verify().unwrap();

        let mut f = v4.clone();
        assert_eq!(partial(&mut f, 3, &mut Vec::new()), 1, "vec4_slp loop should unroll at -O3");
        f.verify().unwrap();
        let has_4x = f
            .blocks
            .iter()
            .flat_map(|blk| &blk.insts)
            .any(|inst| matches!(inst, Inst::IntBinImm { op: IntBinOp::LShr, imm: 2, .. }));
        assert!(has_4x, "vec4_slp loop must unroll 4x (LShr 2) at -O3:\n{}", crate::dump::text(&f));
    }

    #[test]
    fn wave115_tight_scalar_hash_and_bitscan_unroll() {
        // 1. Tight counted FxHash/FNV-1a loop (`while i < n { h = (h ^ load(p[i])) * K; i += 1 }`, `w = 4`, `reads_mem = true`):
        //    must partially unroll 4x (`LShr 2`) at `-O2`+ and match scalar across all trip counts!
        let (mut b, ps) = Build::new(3, 3);
        let zero = b.konst(0);
        b.br_imm(ICmpOp::Ne, ps[1], 0, 1, 2);
        b.to(1);
        let (i, h) = (b.phi(&[(0, zero)]), b.phi(&[(0, ps[2])]));
        let v = b.def(Ty::I64, |dst| Inst::LoadIdx { dst, ty: Ty::I64, base: ps[0], idx: i, scale: 3 });
        let x = b.bin(IntBinOp::Xor, h, v);
        let h2 = b.imm(IntBinOp::Mul, x, 0x517c_c1b7_2722_0a95);
        let i2 = b.imm(IntBinOp::Add, i, 1);
        b.arg(i, 1, i2);
        b.arg(h, 1, h2);
        b.br(ICmpOp::ULt, i2, ps[1], 1, 2);
        b.to(2);
        let out = b.phi(&[(0, ps[2]), (1, h2)]);
        b.ret(&[out]);
        let hash_fn = b.f;
        hash_fn.verify().unwrap();

        let mut f = hash_fn.clone();
        assert_eq!(partial(&mut f, 2, &mut Vec::new()), 1, "tight FxHash loop should unroll at -O2");
        f.verify().unwrap();
        let has_4x = f
            .blocks
            .iter()
            .flat_map(|blk| &blk.insts)
            .any(|inst| matches!(inst, Inst::IntBinImm { op: IntBinOp::LShr, imm: 2, .. }));
        assert!(has_4x, "tight FxHash loop must unroll 4x (LShr 2):\n{}", crate::dump::text(&f));

        // 2. Tiny non-counted bit-scan loop (`while x != 0 { cnt += 1; x &= x - 1 }`):
        //    must unroll 2x at `-O3` via `repeat` and compute exact popcount for every edge input!
        let (mut b, ps) = Build::new(1, 3);
        let zero = b.konst(0);
        b.br_imm(ICmpOp::Ne, ps[0], 0, 1, 2);
        b.to(1);
        let (x, cnt) = (b.phi(&[(0, ps[0])]), b.phi(&[(0, zero)]));
        let xm1 = b.imm(IntBinOp::Sub, x, 1);
        let x2 = b.bin(IntBinOp::And, x, xm1);
        let cnt2 = b.imm(IntBinOp::Add, cnt, 1);
        b.arg(x, 1, x2);
        b.arg(cnt, 1, cnt2);
        b.br_imm(ICmpOp::Ne, x2, 0, 1, 2);
        b.to(2);
        let out = b.phi(&[(0, zero), (1, cnt2)]);
        b.ret(&[out]);
        let pop = b.f;
        pop.verify().unwrap();

        let mut pf = pop.clone();
        let mut done = Vec::new();
        assert_eq!(partial(&mut pf, 3, &mut done), 1, "tiny bit-scan loop should unroll 2x at -O3");
        assert_eq!(partial(&mut pf, 3, &mut done), 0, "once is enough");
        pf.verify().unwrap();
        let ands = pf
            .blocks
            .iter()
            .flat_map(|blk| &blk.insts)
            .filter(|i| matches!(i, Inst::IntBin { op: IntBinOp::And, .. }))
            .count();
        assert_eq!(ands, 2, "bit-scan loop should have 2 unrolled copies:\n{}", crate::dump::text(&pf));
        for val in [0u64, 1, 2, 3, 7, 15, 0x5555_AAAA, 0x8000_0000_0000_0001, u64::MAX] {
            let r0 = crate::interp::run_with(&pop, &[val], 1000, |_, _| {}).end;
            let r1 = crate::interp::run_with(&pf, &[val], 1000, |_, _| {}).end;
            assert_eq!(r0, crate::interp::End::Ret(vec![val.count_ones() as u64]));
            assert_eq!(r0, r1, "bit-scan unroll mismatch for x={val:#x}");
        }
    }

    #[test]
    fn wave119_unroll_4x_gvn_v128_struct32_eq_scan() {
        use crate::ir::{AbiReg, VecBinOp, VecElem};
        // Exact `#2937` `gvn::vectorize_eq_xor_or_to_v128_pass` `struct32_eq_scan` hot loop (2x V128/iter, !vec_done):
        // must unroll 4x (8x VecLoad = 4 structs = 128B/iter) to hide `VecAnyTrue` (`fmov`) latency!
        let mut f = SsaFn::new(0, "struct32_gvn_v128_w119".into());
        let (e0, head, exit) = (f.new_block(), f.new_block(), f.new_block());
        let (items, len, tgt, z0, t0, t1, iv, hits, ptr, v0, v1, x0, x1, d, any, eq, iv_n, hits_add, hits_n, ptr_n) = (
            f.new_val(Ty::Ptr),
            f.new_val(Ty::I64),
            f.new_val(Ty::Ptr),
            f.new_val(Ty::I64),
            f.new_val(Ty::V128),
            f.new_val(Ty::V128),
            f.new_val(Ty::I64),
            f.new_val(Ty::I64),
            f.new_val(Ty::Ptr),
            f.new_val(Ty::V128),
            f.new_val(Ty::V128),
            f.new_val(Ty::V128),
            f.new_val(Ty::V128),
            f.new_val(Ty::V128),
            f.new_val(Ty::I64),
            f.new_val(Ty::I8),
            f.new_val(Ty::I64),
            f.new_val(Ty::I64),
            f.new_val(Ty::I64),
            f.new_val(Ty::Ptr),
        );
        f.params =
            vec![(AbiReg::Gpr(0), Ty::Ptr, items), (AbiReg::Gpr(1), Ty::I64, len), (AbiReg::Gpr(2), Ty::Ptr, tgt)];
        f.blocks[e0.index()].insts = vec![
            Inst::Param { dst: items, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: tgt, ty: Ty::Ptr, reg: AbiReg::Gpr(2) },
            Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
            Inst::VecLoad { dst: t0, ptr: tgt, off: 0 },
            Inst::VecLoad { dst: t1, ptr: tgt, off: 16 },
        ];
        f.blocks[e0.index()].term =
            Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: len, imm: 0, then_bb: exit, else_bb: head };
        f.blocks[head.index()].phis = vec![
            Phi { dst: iv, ty: Ty::I64, args: vec![(e0, z0), (head, iv_n)] },
            Phi { dst: hits, ty: Ty::I64, args: vec![(e0, z0), (head, hits_n)] },
            Phi { dst: ptr, ty: Ty::Ptr, args: vec![(e0, items), (head, ptr_n)] },
        ];
        f.blocks[head.index()].insts = vec![
            Inst::VecLoad { dst: v0, ptr, off: 0 },
            Inst::VecLoad { dst: v1, ptr, off: 16 },
            Inst::VecBin { dst: x0, elem: VecElem::I8, op: VecBinOp::Xor, lhs: v0, rhs: t0 },
            Inst::VecBin { dst: x1, elem: VecElem::I8, op: VecBinOp::Xor, lhs: v1, rhs: t1 },
            Inst::VecBin { dst: d, elem: VecElem::I8, op: VecBinOp::Or, lhs: x0, rhs: x1 },
            Inst::VecAnyTrue { dst: any, vec: d },
            Inst::ICmpImm { dst: eq, ty: Ty::I64, op: ICmpOp::Eq, lhs: any, imm: 0 },
            Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
            Inst::IntBin { dst: hits_add, ty: Ty::I64, op: IntBinOp::Add, lhs: hits, rhs: iv_n },
            Inst::Select { dst: hits_n, ty: Ty::I64, cond: eq, tval: hits_add, fval: hits },
            Inst::IntBinImm { dst: ptr_n, ty: Ty::I64, op: IntBinOp::Add, lhs: ptr, imm: 32 },
        ];
        f.blocks[head.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv_n, rhs: len, then_bb: head, else_bb: exit };
        let ret_v = f.new_val(Ty::I64);
        f.blocks[exit.index()].phis = vec![Phi { dst: ret_v, ty: Ty::I64, args: vec![(e0, z0), (head, hits_n)] }];
        f.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ret_v)]);
        f.verify().unwrap();

        let mut u = f.clone();
        let mut done = Vec::new();
        assert_eq!(partial(&mut u, 3, &mut done), 1, "GVN 2x V128 struct32 loop must unroll 4x");
        assert_eq!(partial(&mut u, 3, &mut done), 0, "must not double-unroll");
        crate::sccp::run(&mut u);
        u.verify().unwrap();
        let max_vloads = u
            .blocks
            .iter()
            .map(|b| b.insts.iter().filter(|i| matches!(i, Inst::VecLoad { .. })).count())
            .max()
            .unwrap_or(0);
        assert_eq!(
            max_vloads,
            8,
            "4x unrolled 2x V128 struct32 loop must have 8 VecLoads (128B/iter):\n{}",
            crate::dump::text(&u)
        );
        // Wave 120: the 4x-unrolled `struct32_eq_scan` must ALSO split `hits` into 4 parallel accumulators
        // (`>= 7` header phis: iv, ptr, counter, + 4 independent `hits` phis)!
        let main_bb = u
            .blocks
            .iter()
            .max_by_key(|b| b.insts.iter().filter(|i| matches!(i, Inst::VecLoad { .. })).count())
            .unwrap();
        assert!(
            main_bb.phis.len() >= 7,
            "4x unrolled struct32_eq_scan must split `hits` into 4 parallel accumulators (phis={}):\n{}",
            main_bb.phis.len(),
            crate::dump::text(&u)
        );

        // Guard: if header phi IS in `vec_done`, must NOT double-unroll!
        let mut guarded = f.clone();
        guarded.vec_done.push(iv);
        assert_eq!(partial(&mut guarded, 3, &mut Vec::new()), 0, "vec_done loop must not double-unroll");

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            use concorde_codegen::patch::sym_hash;
            let j = crate::vectorize::neon_tests::jit(vec![
                crate::emit_a64::compile_fn(&f).expect("scalar_v128"),
                crate::emit_a64::compile_fn(&u).expect("unrolled_v128"),
            ]);
            let g0: extern "C" fn(*const u64, usize, *const u64) -> usize =
                unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f0")).unwrap()) };
            let g1: extern "C" fn(*const u64, usize, *const u64) -> usize =
                unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f1")).unwrap()) };
            let target = [0x1111u64, 0x2222, 0x3333, 0x4444];
            for n in [0usize, 1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 65] {
                let mut arr = Vec::with_capacity(n * 4);
                for i in 0..n {
                    if i == 0 || i == 3 || i == 7 || i + 1 == n {
                        arr.extend_from_slice(&target);
                    } else {
                        arr.extend_from_slice(&[0x1111, 0x2222, 0x3333, i as u64]);
                    }
                }
                assert_eq!(g0(arr.as_ptr(), n, target.as_ptr()), g1(arr.as_ptr(), n, target.as_ptr()), "n={n}");
            }
        }
    }

    #[test]
    fn wave120_parallel_multi_accumulator_unroll_and_live_jit() {
        use crate::ir::AbiReg;
        // 1. Top-tested indirect gather sum + bitwise AND (`sum += table[idx[i]]; mask &= table[idx[i]]`):
        //    non-vectorizable gather loop unrolled 4x with BOTH `Add` (id=0) AND `And` (id=!0) split into
        //    4 independent parallel accumulators each!
        let mut f = SsaFn::new(0, "gather_sum_and_w120".into());
        let (e0, head, body, exit) = (f.new_block(), f.new_block(), f.new_block(), f.new_block());
        let (tbl, idx, len, z0, all1, iv, sum, mask, k, val, sum_n, mask_n, iv_n, ret) = (
            f.new_val(Ty::Ptr),
            f.new_val(Ty::Ptr),
            f.new_val(Ty::I64),
            f.new_val(Ty::I64),
            f.new_val(Ty::I64),
            f.new_val(Ty::I64),
            f.new_val(Ty::I64),
            f.new_val(Ty::I64),
            f.new_val(Ty::I64),
            f.new_val(Ty::I64),
            f.new_val(Ty::I64),
            f.new_val(Ty::I64),
            f.new_val(Ty::I64),
            f.new_val(Ty::I64),
        );
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, tbl), (AbiReg::Gpr(1), Ty::Ptr, idx), (AbiReg::Gpr(2), Ty::I64, len)];
        f.blocks[e0.index()].insts = vec![
            Inst::Param { dst: tbl, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: idx, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
            Inst::Const { dst: all1, ty: Ty::I64, val: u64::MAX },
        ];
        f.blocks[e0.index()].term = Terminator::Jump(head);
        f.blocks[head.index()].phis = vec![
            Phi { dst: iv, ty: Ty::I64, args: vec![(e0, z0), (body, iv_n)] },
            Phi { dst: sum, ty: Ty::I64, args: vec![(e0, z0), (body, sum_n)] },
            Phi { dst: mask, ty: Ty::I64, args: vec![(e0, all1), (body, mask_n)] },
        ];
        f.blocks[head.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: len, then_bb: body, else_bb: exit };
        f.blocks[body.index()].insts = vec![
            Inst::LoadIdx { dst: k, ty: Ty::I64, base: idx, idx: iv, scale: 3 },
            Inst::LoadIdx { dst: val, ty: Ty::I64, base: tbl, idx: k, scale: 3 },
            Inst::IntBin { dst: sum_n, ty: Ty::I64, op: IntBinOp::Add, lhs: sum, rhs: val },
            Inst::IntBin { dst: mask_n, ty: Ty::I64, op: IntBinOp::And, lhs: mask, rhs: val },
            Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
        ];
        f.blocks[body.index()].term = Terminator::Jump(head);
        f.blocks[exit.index()].insts =
            vec![Inst::IntBin { dst: ret, ty: Ty::I64, op: IntBinOp::Xor, lhs: sum, rhs: mask }];
        f.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ret)]);
        f.verify().unwrap();

        let mut u = f.clone();
        assert_eq!(partial(&mut u, 3, &mut Vec::new()), 1, "gather sum+and loop must unroll 4x");
        crate::sccp::run(&mut u);
        u.verify().unwrap();
        let max_phis = u.blocks.iter().map(|b| b.phis.len()).max().unwrap_or(0);
        assert!(
            max_phis >= 10,
            "4x unrolled dual reduction must have >= 10 phis (iv + counter + 4 sum + 4 mask, got {max_phis}):\n{}",
            crate::dump::text(&u)
        );

        // 2. Product reduction (`Mul`, non-zero identity = `1`!):
        let (mut b, ps) = Build::new(2, 3);
        let one = b.konst(1);
        let zero = b.konst(0);
        b.br(ICmpOp::ULt, zero, ps[0], 1, 2);
        b.to(1);
        let (i, prod) = (b.phi(&[(0, zero)]), b.phi(&[(0, ps[1])]));
        let term = b.imm(IntBinOp::Or, i, 1);
        let prod_n = b.bin(IntBinOp::Mul, prod, term);
        let i_n = b.imm(IntBinOp::Add, i, 1);
        b.arg(i, 1, i_n);
        b.arg(prod, 1, prod_n);
        b.br(ICmpOp::ULt, i_n, ps[0], 1, 2);
        b.to(2);
        let out = b.phi(&[(0, one), (1, prod_n)]);
        b.ret(&[out]);
        let mul_f = b.f;
        mul_f.verify().unwrap();
        let mut mul_u = mul_f.clone();
        assert_eq!(partial(&mut mul_u, 3, &mut Vec::new()), 1);
        crate::sccp::run(&mut mul_u);
        mul_u.verify().unwrap();
        for n in [0u64, 1, 2, 3, 4, 5, 7, 8, 9, 17, 33] {
            let r0 = crate::interp::run_with(&mul_f, &[n, 7], 10_000, |_, _| {}).end;
            let r1 = crate::interp::run_with(&mul_u, &[n, 7], 10_000, |_, _| {}).end;
            assert_eq!(r0, r1, "mul parallel-acc mismatch at n={n}");
        }

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            use concorde_codegen::patch::sym_hash;
            let j = crate::vectorize::neon_tests::jit(vec![
                crate::emit_a64::compile_fn(&f).expect("gather_s"),
                crate::emit_a64::compile_fn(&u).expect("gather_u"),
            ]);
            let g0: extern "C" fn(*const u64, *const u64, usize) -> u64 =
                unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f0")).unwrap()) };
            let g1: extern "C" fn(*const u64, *const u64, usize) -> u64 =
                unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f1")).unwrap()) };
            let table: Vec<u64> = (0..64).map(|i| 0xF0F0_0000_0000_0001u64 ^ (i * 0x10103)).collect();
            for n in [0usize, 1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 65] {
                let idxs: Vec<u64> = (0..n).map(|i| ((i * 13 + 5) % 64) as u64).collect();
                assert_eq!(
                    g0(table.as_ptr(), idxs.as_ptr(), n),
                    g1(table.as_ptr(), idxs.as_ptr(), n),
                    "live ARM64 MAP_JIT gather sum+and mismatch n={n}"
                );
            }
        }
    }

    #[test]
    fn wave123_parallel_minmax_accumulator_unroll_and_live_jit() {
        // Non-vectorizable indirect gather `max` + `min` loop: `unroll::partial` splits BOTH into 4 independent
        // parallel accumulators initialized to `start` (breaking serial `cmp + csel` chains 4x!).
        let mut f = SsaFn::new(0, "gather_minmax_w123".into());
        let (e0, head, body, exit) = (f.new_block(), f.new_block(), f.new_block(), f.new_block());
        let (tbl, idxs, n, init_max, init_min) =
            (f.new_val(Ty::Ptr), f.new_val(Ty::Ptr), f.new_val(Ty::I64), f.new_val(Ty::I64), f.new_val(Ty::I64));
        let (z0, iv, bmax, bmin, k, x, cmax, bmax_n, cmin, bmin_n, iv_n, res) = (
            f.new_val(Ty::I64),
            f.new_val(Ty::I64),
            f.new_val(Ty::I64),
            f.new_val(Ty::I64),
            f.new_val(Ty::I64),
            f.new_val(Ty::I64),
            f.new_val(Ty::I8),
            f.new_val(Ty::I64),
            f.new_val(Ty::I8),
            f.new_val(Ty::I64),
            f.new_val(Ty::I64),
            f.new_val(Ty::I64),
        );
        f.params = vec![
            (crate::ir::AbiReg::Gpr(0), Ty::Ptr, tbl),
            (crate::ir::AbiReg::Gpr(1), Ty::Ptr, idxs),
            (crate::ir::AbiReg::Gpr(2), Ty::I64, n),
            (crate::ir::AbiReg::Gpr(3), Ty::I64, init_max),
            (crate::ir::AbiReg::Gpr(4), Ty::I64, init_min),
        ];
        f.blocks[e0.index()].insts = vec![
            Inst::Param { dst: tbl, ty: Ty::Ptr, reg: crate::ir::AbiReg::Gpr(0) },
            Inst::Param { dst: idxs, ty: Ty::Ptr, reg: crate::ir::AbiReg::Gpr(1) },
            Inst::Param { dst: n, ty: Ty::I64, reg: crate::ir::AbiReg::Gpr(2) },
            Inst::Param { dst: init_max, ty: Ty::I64, reg: crate::ir::AbiReg::Gpr(3) },
            Inst::Param { dst: init_min, ty: Ty::I64, reg: crate::ir::AbiReg::Gpr(4) },
            Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
        ];
        f.blocks[e0.index()].term = Terminator::Jump(head);
        f.blocks[head.index()].phis = vec![
            Phi { dst: iv, ty: Ty::I64, args: vec![(e0, z0), (body, iv_n)] },
            Phi { dst: bmax, ty: Ty::I64, args: vec![(e0, init_max), (body, bmax_n)] },
            Phi { dst: bmin, ty: Ty::I64, args: vec![(e0, init_min), (body, bmin_n)] },
        ];
        f.blocks[head.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: n, then_bb: body, else_bb: exit };
        f.blocks[body.index()].insts = vec![
            Inst::LoadIdx { dst: k, ty: Ty::I64, base: idxs, idx: iv, scale: 3 },
            Inst::LoadIdx { dst: x, ty: Ty::I64, base: tbl, idx: k, scale: 3 },
            Inst::ICmp { dst: cmax, ty: Ty::I64, op: ICmpOp::SGt, lhs: x, rhs: bmax },
            Inst::Select { dst: bmax_n, ty: Ty::I64, cond: cmax, tval: x, fval: bmax },
            Inst::ICmp { dst: cmin, ty: Ty::I64, op: ICmpOp::SLt, lhs: x, rhs: bmin },
            Inst::Select { dst: bmin_n, ty: Ty::I64, cond: cmin, tval: x, fval: bmin },
            Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
        ];
        f.blocks[body.index()].term = Terminator::Jump(head);
        f.blocks[exit.index()].insts =
            vec![Inst::IntBin { dst: res, ty: Ty::I64, op: IntBinOp::Sub, lhs: bmax, rhs: bmin }];
        f.blocks[exit.index()].term = Terminator::Ret(vec![(crate::ir::AbiReg::Gpr(0), Ty::I64, res)]);
        f.verify().unwrap();

        let mut u = f.clone();
        assert_eq!(partial(&mut u, 3, &mut Vec::new()), 1);
        crate::sccp::run(&mut u);
        u.verify().unwrap();
        let max_phis = u.blocks.iter().map(|b| b.phis.len()).max().unwrap_or(0);
        assert!(
            max_phis >= 10,
            "4x unrolled gather min+max must split into >= 10 phis (iv + counter + 4 max + 4 min, got {max_phis})"
        );

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            use concorde_codegen::patch::sym_hash;
            let j = crate::vectorize::neon_tests::jit(vec![
                crate::emit_a64::compile_fn(&f).expect("minmax_s"),
                crate::emit_a64::compile_fn(&u).expect("minmax_u"),
            ]);
            let g0: extern "C" fn(*const i64, *const u64, usize, i64, i64) -> i64 =
                unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f0")).unwrap()) };
            let g1: extern "C" fn(*const i64, *const u64, usize, i64, i64) -> i64 =
                unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f1")).unwrap()) };
            let table: Vec<i64> = (0..64).map(|i| ((i as i64 * 97) % 1000) - 500).collect();
            for n in [0usize, 1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 65] {
                let idxs: Vec<u64> = (0..n).map(|i| ((i * 11 + 3) % 64) as u64).collect();
                assert_eq!(
                    g0(table.as_ptr(), idxs.as_ptr(), n, -100, 100),
                    g1(table.as_ptr(), idxs.as_ptr(), n, -100, 100),
                    "JIT gather minmax n={n}"
                );
            }
        }

        // 2. Exact Nushell `nu_value_filter_sum` 3-block diamond-Phi + Select shape (`sizeof(Value) = 48`):
        //    `if tag == 1 { if (val & 1) == 0 && val > 100 { acc += val; } }` -> must 4x unroll AND split `acc` into
        //    4 independent parallel accumulators!
        let mut nf = SsaFn::new(0, "nu_value_diamond_phi_w123".into());
        let (ne0, nhdr, nthen, nlatch, nexit) =
            (nf.new_block(), nf.new_block(), nf.new_block(), nf.new_block(), nf.new_block());
        let (base, len, bytes, end, z0, ptr, acc, tag, val, odd, is_even, gt100, ok, sum, sel, acc_n, ptr_n) = (
            nf.new_val(Ty::Ptr),
            nf.new_val(Ty::I64),
            nf.new_val(Ty::I64),
            nf.new_val(Ty::Ptr),
            nf.new_val(Ty::I64),
            nf.new_val(Ty::Ptr),
            nf.new_val(Ty::I64),
            nf.new_val(Ty::I8),
            nf.new_val(Ty::I64),
            nf.new_val(Ty::I64),
            nf.new_val(Ty::I8),
            nf.new_val(Ty::I8),
            nf.new_val(Ty::I8),
            nf.new_val(Ty::I64),
            nf.new_val(Ty::I64),
            nf.new_val(Ty::I64),
            nf.new_val(Ty::Ptr),
        );
        nf.params = vec![(crate::ir::AbiReg::Gpr(0), Ty::Ptr, base), (crate::ir::AbiReg::Gpr(1), Ty::I64, len)];
        nf.blocks[ne0.index()].insts = vec![
            Inst::Param { dst: base, ty: Ty::Ptr, reg: crate::ir::AbiReg::Gpr(0) },
            Inst::Param { dst: len, ty: Ty::I64, reg: crate::ir::AbiReg::Gpr(1) },
            Inst::IntBinImm { dst: bytes, ty: Ty::I64, op: IntBinOp::Mul, lhs: len, imm: 48 },
            Inst::IntBin { dst: end, ty: Ty::I64, op: IntBinOp::Add, lhs: base, rhs: bytes },
            Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
        ];
        nf.blocks[ne0.index()].term =
            Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: len, imm: 0, then_bb: nexit, else_bb: nhdr };
        nf.blocks[nhdr.index()].phis = vec![
            Phi { dst: ptr, ty: Ty::Ptr, args: vec![(ne0, base), (nlatch, ptr_n)] },
            Phi { dst: acc, ty: Ty::I64, args: vec![(ne0, z0), (nlatch, acc_n)] },
        ];
        nf.blocks[nhdr.index()].insts = vec![Inst::Load { dst: tag, ty: Ty::I8, ptr, off: 0 }];
        nf.blocks[nhdr.index()].term =
            Terminator::BrICmpImm { ty: Ty::I8, op: ICmpOp::Eq, lhs: tag, imm: 1, then_bb: nthen, else_bb: nlatch };
        nf.blocks[nthen.index()].insts = vec![
            Inst::Load { dst: val, ty: Ty::I64, ptr, off: 8 },
            Inst::IntBinImm { dst: odd, ty: Ty::I64, op: IntBinOp::And, lhs: val, imm: 1 },
            Inst::ICmpImm { dst: is_even, ty: Ty::I64, op: ICmpOp::Eq, lhs: odd, imm: 0 },
            Inst::ICmpImm { dst: gt100, ty: Ty::I64, op: ICmpOp::SGt, lhs: val, imm: 100 },
            Inst::IntBin { dst: ok, ty: Ty::I8, op: IntBinOp::And, lhs: is_even, rhs: gt100 },
            Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: val },
            Inst::Select { dst: sel, ty: Ty::I64, cond: ok, tval: sum, fval: acc },
        ];
        nf.blocks[nthen.index()].term = Terminator::Jump(nlatch);
        nf.blocks[nlatch.index()].phis = vec![Phi { dst: acc_n, ty: Ty::I64, args: vec![(nhdr, acc), (nthen, sel)] }];
        nf.blocks[nlatch.index()].insts =
            vec![Inst::IntBinImm { dst: ptr_n, ty: Ty::I64, op: IntBinOp::Add, lhs: ptr, imm: 48 }];
        nf.blocks[nlatch.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::Ne, lhs: ptr_n, rhs: end, then_bb: nhdr, else_bb: nexit };
        let nres = nf.new_val(Ty::I64);
        nf.blocks[nexit.index()].phis = vec![Phi { dst: nres, ty: Ty::I64, args: vec![(ne0, z0), (nlatch, acc_n)] }];
        nf.blocks[nexit.index()].term = Terminator::Ret(vec![(crate::ir::AbiReg::Gpr(0), Ty::I64, nres)]);
        nf.verify().unwrap();

        let mut nu = nf.clone();
        assert_eq!(partial(&mut nu, 3, &mut Vec::new()), 1);
        crate::sccp::run(&mut nu);
        nu.verify().unwrap();
        let nu_phis = nu.blocks.iter().map(|b| b.phis.len()).max().unwrap_or(0);
        assert!(
            nu_phis >= 6,
            "nu_value_filter_sum must 4x unroll with 4 parallel accumulators (>= 6 phis: ptr + ctr + 4 acc, got {nu_phis}):\n{}",
            crate::dump::text(&nu)
        );
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            use concorde_codegen::patch::sym_hash;
            let j = crate::vectorize::neon_tests::jit(vec![
                crate::emit_a64::compile_fn(&nf).expect("nu_s"),
                crate::emit_a64::compile_fn(&nu).expect("nu_u"),
            ]);
            let f0: extern "C" fn(*const u8, usize) -> i64 =
                unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f0")).unwrap()) };
            let f1: extern "C" fn(*const u8, usize) -> i64 =
                unsafe { std::mem::transmute(j.fn_addr(sym_hash("_f1")).unwrap()) };
            for n in [0usize, 1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 65] {
                let mut buf = vec![0u8; n * 48];
                for i in 0..n {
                    buf[i * 48] = if i % 5 == 0 { 0 } else { 1 };
                    let v = (i as i64 * 7 + 90).to_le_bytes();
                    buf[i * 48 + 8..i * 48 + 16].copy_from_slice(&v);
                }
                assert_eq!(f0(buf.as_ptr(), n), f1(buf.as_ptr(), n), "JIT nu_value_diamond_phi n={n}");
            }
        }
    }

    #[test]
    fn wave127_os_and_oz_never_unroll() {
        use crate::ir::AbiReg;
        let mut f = SsaFn::new(0, "sum16".into());
        let (b0, b1, b2) = (f.new_block(), f.new_block(), f.new_block());
        let p = f.new_val(Ty::Ptr);
        let z = f.new_val(Ty::I64);
        let iv = f.new_val(Ty::I64);
        let acc = f.new_val(Ty::I64);
        let elem = f.new_val(Ty::I64);
        let acc_n = f.new_val(Ty::I64);
        let iv_n = f.new_val(Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p)];
        f.blocks[b0.index()].insts =
            vec![Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) }, Inst::Const { dst: z, ty: Ty::I64, val: 0 }];
        f.blocks[b0.index()].term = Terminator::Jump(b1);
        f.blocks[b1.index()].phis = vec![
            Phi { dst: iv, ty: Ty::I64, args: vec![(b0, z), (b1, iv_n)] },
            Phi { dst: acc, ty: Ty::I64, args: vec![(b0, z), (b1, acc_n)] },
        ];
        f.blocks[b1.index()].insts = vec![
            Inst::LoadIdx { dst: elem, ty: Ty::I64, base: p, idx: iv, scale: 3 },
            Inst::IntBin { dst: acc_n, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: elem },
            Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
        ];
        f.blocks[b1.index()].term =
            Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv_n, imm: 8, then_bb: b1, else_bb: b2 };
        f.blocks[b2.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc_n)]);
        f.verify().unwrap();

        for mode in [5u8, 6u8] {
            let mut fc = f.clone();
            assert_eq!(full(&mut fc, mode), 0, "opt_mode={mode} (-Os/-Oz) must not full-unroll");
            let mut done = Vec::new();
            assert_eq!(partial(&mut fc, mode, &mut done), 0, "opt_mode={mode} (-Os/-Oz) must not partial-unroll");
        }
        let mut f3 = f.clone();
        assert_eq!(full(&mut f3, 3), 1, "-O3 must still full-unroll 8-iter loop");
    }

    /// Wave 134 (`#4003`): When a loop's sole predecessor ends with an unwinding `Call(lpad: Some(_))`,
    /// `unroll::partial` (`group()` / `entry()`) must split a fresh preheader rather than appending
    /// loop-count setup or parallel-accumulator `Const`s after the unwinding call!
    #[test]
    fn wave134_unroll_never_appends_to_unwinding_preheader() {
        use crate::ir::{AbiReg, CallInfo, CallTarget};
        let mut f = SsaFn::new(0, "unroll_after_unwind_call".into());
        let (b0, hdr, lpad, exit) = (f.new_block(), f.new_block(), f.new_block(), f.new_block());
        let (p, n, z, iv, acc, elem, acc_n, iv_n) = (
            f.new_val(Ty::Ptr),
            f.new_val(Ty::I64),
            f.new_val(Ty::I64),
            f.new_val(Ty::I64),
            f.new_val(Ty::I64),
            f.new_val(Ty::I64),
            f.new_val(Ty::I64),
            f.new_val(Ty::I64),
        );
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p), (AbiReg::Gpr(1), Ty::I64, n)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: z, ty: Ty::I64, val: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(99),
                args: vec![],
                rets: vec![],
                lpad: Some(lpad),
                lpad_catch: false,
            })),
        ];
        f.blocks[b0.index()].term = Terminator::Jump(hdr);
        f.blocks[hdr.index()].phis = vec![
            Phi { dst: iv, ty: Ty::I64, args: vec![(b0, z), (hdr, iv_n)] },
            Phi { dst: acc, ty: Ty::I64, args: vec![(b0, z), (hdr, acc_n)] },
        ];
        f.blocks[hdr.index()].insts = vec![
            Inst::LoadIdx { dst: elem, ty: Ty::I64, base: p, idx: iv, scale: 3 },
            Inst::IntBin { dst: acc_n, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: elem },
            Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
        ];
        f.blocks[hdr.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv_n, rhs: n, then_bb: hdr, else_bb: exit };
        f.blocks[lpad.index()].term = Terminator::Trap;
        f.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc_n)]);
        f.verify().unwrap();

        let mut done = Vec::new();
        assert_eq!(partial(&mut f, 3, &mut done), 1, "must unroll loop behind unwinding preheader");
        f.verify().unwrap();
        assert!(
            matches!(f.blocks[b0.index()].insts.last(), Some(Inst::Call(ci)) if ci.lpad == Some(lpad)),
            "unwinding call must remain the last instruction in b0!"
        );
    }
}
