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
    if opt_mode >= 3 { (160, 1100) } else { (150, 1000) }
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
    matches!(b.insts.last(), Some(Inst::Call(ci)) if ci.lpad.is_some())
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

impl Analysis {
    fn of(f: &SsaFn) -> Option<Analysis> {
        let (dom, preds) = DomTree::compute_with_preds(f);
        let forest = LoopForest::build(f, &dom, &preds);
        if forest.is_empty() {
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

/// Unrolls loops completely. Returns how many; run `sccp` then.
pub fn full(f: &mut SsaFn, opt_mode: u8) -> usize {
    let Some(a) = Analysis::of(f) else { return 0 };
    let (max, mut room) = limits(opt_mode);
    let mut plans: Vec<(Plan, usize)> = Vec::new();
    let mut t: Option<Trial> = None;
    for l in 0..a.forest.loops.len() {
        if plans.len() == MAX_LOOPS || a.size(f, l).is_none() {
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
    let Some(a) = Analysis::of(f) else { return 0 };
    let (max, mut room) = limits(opt_mode);
    let mut plans: Vec<(Plan, usize)> = Vec::new();
    for l in 0..a.forest.loops.len() {
        let lp = &a.forest.loops[l];
        let phis = &f.blocks[lp.header.index()].phis;
        if plans.len() == MAX_LOOPS || phis.iter().any(|p| done.contains(&p.dst)) {
            continue;
        }
        let Some(size) = a.size(f, l) else { continue };
        let (times, hands_on) = worth(f, &a, l, size);
        if times < 2 || size * times > max.min(room) {
            continue;
        }
        let mut p = a.plan(l, a.count(f, l));
        if !p.known() && !p.can_group(f) {
            // `while b != 0 { (a, b) = (b, a % b) }`: two iterations need no copies even if both of them test.
            p.count = None;
            if !hands_on {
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
        if p.known() || p.count.is_none() {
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

/// How many iterations of loop `l` are best put into one; 1 if it is fine as it is. And whether that is because the loop
/// hands values on from one variable to the next.
fn worth(f: &SsaFn, a: &Analysis, l: usize, size: usize) -> (usize, bool) {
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
    // A processor runs one taken branch per cycle, and 4 to 8 instructions. More than that much in the body, or a
    // result every iteration waits for, and the loop's own instructions cost nothing.
    let small = size <= 14 && waits(f, a, l) <= 1;
    (if small { 4 } else { 1 }, false)
}

/// The number of cycles an iteration has to wait for results of the one before it.
fn waits(f: &SsaFn, a: &Analysis, l: usize) -> u32 {
    let lp = &a.forest.loops[l];
    let mut worst = 0;
    // With one way out, nobody sees a sum before the last iteration: `sums` takes care of it.
    let leaves = |b: &&BlockId| {
        let mut out = false;
        f.blocks[b.index()].for_each_succ(|s| out |= !a.forest.contains(l, s));
        out
    };
    let uses = (lp.blocks.iter().filter(leaves).count() == 1).then(|| Uses::new(f));
    for p in &f.blocks[lp.header.index()].phis {
        if uses.as_ref().is_some_and(|u| is_sum(f, u, p)) {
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

/// Puts `times` (a power of two) iterations into one, in a loop of its own before `p`, which does the rest. Returns the
/// copies and the counter of the new loop.
fn group(f: &mut SsaFn, p: &Plan, times: usize) -> (Vec<Cloned>, Val) {
    let h = p.header;
    let (count, exit) = p.count.as_ref().zip(p.exit(f)).expect("a loop with a count");
    let before = entry(f, h, &p.latches);
    let clones: Vec<Cloned> = (0..times).map(|_| clone_blocks(f, &p.blocks)).collect();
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
    let from = if p.bottom_tested() {
        // While there are groups the test need not be asked. Where it goes, its phi arguments follow.
        f.blocks[last.index()].insts.push(dec);
        let test = std::mem::replace(&mut f.blocks[last.index()].term, ne(less, head(0), after));
        f.blocks[after.index()].term = test;
        for a in f.blocks[exit.index()].phis.iter_mut().flat_map(|p| &mut p.args) {
            a.0 = if a.0 == last { after } else { a.0 };
        }
        last
    } else {
        f.blocks[last.index()].term.remap_succs(|s| *s = if *s == head(times - 1) { after } else { *s });
        f.blocks[after.index()].insts.push(dec);
        f.blocks[after.index()].term = ne(less, head(0), h);
        after
    };
    f.blocks[after.index()].term.remap_succs(|s| *s = if *s == head(times - 1) { h } else { *s });
    for i in 0..f.blocks[h.index()].phis.len() {
        let args = &mut f.blocks[head(times - 1).index()].phis[i].args;
        let at = args.iter().position(|a| a.0 == last);
        let v = at.map(|at| args.remove(at).1);
        let start = f.blocks[h.index()].phis[i].args.iter().find(|a| a.0 == before).map(|a| a.1);
        if let (Some(v), Some(start)) = (v, start) {
            f.blocks[h.index()].phis[i].args.push((after, v));
            f.blocks[head(0).index()].phis[i].args.extend([(before, start), (from, v)]);
        }
    }
    f.blocks[head(0).index()].phis.push(Phi { dst: counter, ty, args: vec![(before, groups), (from, less)] });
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
}
