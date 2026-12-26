//! Loop rotation: a loop that tests at the top gets its test at the bottom, behind a copy of the test for the first time.
//!
//! ```text
//!     head: if done { exit }              if done { exit }
//!           body                    body: body
//!           goto head                     if !done { goto body }
//! ```
//!
//! One branch per iteration instead of two; and what the body computes is known to run once the first test has passed,
//! so invariant loads can move out, and facts the body establishes (its pointer is not null) hold in the test.
//!
//! What is copied are the blocks from the header on that do nothing but compute and leave the loop on one side: also the
//! second and third test of `a.iter().zip(b)`, or the test of an iterator's niche.

use crate::clone::{Cloned, clone_blocks, definitions, redirect, repair};
use crate::ir::{Block, BlockId, DomTree, Inst, IntBinOp, Phi, SsaFn, Terminator, Ty, Val};
use crate::loops::{LoopForest, NONE};
use crate::sccp::fold_int_bin;
use crate::scev::Defs;

/// Instructions copied per loop, and tests.
const MAX_INSTS: usize = 16;
const MAX_BLOCKS: usize = 4;
/// Loops rotated per call.
const MAX_LOOPS: usize = 128;

/// Rotates every loop it pays for, and gives each counter one phi. Returns how many loops and counters that were; the
/// loops of `f` are new then.
pub fn run(f: &mut SsaFn) -> usize {
    rotate_all(f) + one_phi_per_counter(f)
}

fn rotate_all(f: &mut SsaFn) -> usize {
    let (dom, preds) = DomTree::compute_with_preds(f);
    let mut forest = LoopForest::build(f, &dom, &preds);
    // The tests of each loop do not overlap, and rotating one loop leaves the other loops' tests what they are.
    let tests: Vec<(usize, Vec<BlockId>)> =
        (0..forest.loops.len()).map(|l| (l, tests(f, &forest, &preds, l))).filter(|t| !t.1.is_empty()).collect();
    let mut clones: Vec<Cloned> = Vec::new();
    // The new headers of loops the vectorizer is done with.
    let mut done: Vec<BlockId> = Vec::new();
    for (l, tests) in tests.iter().take(MAX_LOOPS) {
        let old = &f.blocks[forest.loops[*l].header.index()];
        if old.phis.iter().any(|p| f.vec_done.contains(&p.dst)) {
            done.push(BlockId(f.blocks.len() as u32));
        }
        clones.push(rotate(f, &mut forest, *l, tests));
    }
    if !clones.is_empty() {
        repair(f, &definitions(&clones));
    }
    for head in done {
        f.vec_done.extend(f.blocks[head.index()].phis.iter().map(|p| p.dst));
    }
    clones.len()
}

/// A header that steps the counter before it tests, as `Iterator::next` does, leaves two phis when it is rotated: the
/// next value, and this one, which is the next one of the iteration before. The other way round it is one counter:
///
/// ```text
///     i = phi(0, next); next = phi(0 + 1, next + 1)        i = phi(0, next); next = i + 1
/// ```
fn one_phi_per_counter(f: &mut SsaFn) -> usize {
    let mut defs = Defs::new(f);
    let two = |f: &SsaFn, defs: &Defs, b: &Block| {
        b.phis.len() >= 2 && b.phis.iter().any(|p| b.phis.iter().any(|q| has(f, defs, p, q.dst)))
    };
    let mut found = 0;
    for b in 0..f.blocks.len() {
        while two(f, &defs, &f.blocks[b])
            && let Some((n, step)) = counter(f, &defs, b)
        {
            f.blocks[b].phis.remove(n);
            f.blocks[b].insts.insert(0, step);
            defs = Defs::new(f);
            found += 1;
        }
    }
    found
}

/// A phi of block `b` that is another one plus a constant on every way in, and the instruction to compute it with.
fn counter(f: &SsaFn, defs: &Defs, b: usize) -> Option<(usize, Inst)> {
    let phis = &f.blocks[b].phis;
    phis.iter().enumerate().find_map(|(n, next)| {
        let (ty, op, imm) = next.args.iter().find_map(|a| match defs.inst(f, a.1) {
            Some(&Inst::IntBinImm { ty, op: op @ (IntBinOp::Add | IntBinOp::Sub), imm, .. }) => Some((ty, op, imm)),
            _ => None,
        })?;
        let steps = |x: Val, y: Val| match defs.inst(f, y) {
            Some(&Inst::IntBinImm { ty: t, op: o, lhs, imm: k, .. }) => {
                (t, o, k) == (ty, op, imm) && only(f, defs, lhs) == only(f, defs, x)
            }
            _ => {
                let to = defs.konst(f, x).and_then(|x| fold_int_bin(ty, op, x, imm));
                to.is_some() && to == defs.konst(f, y)
            }
        };
        let this = phis.iter().find(|p| {
            let same = p.dst != next.dst && p.ty == next.ty && ty.bits() == p.ty.bits();
            same && has(f, defs, p, next.dst)
                && next.args.iter().all(|&(from, y)| arg(p, from).is_some_and(|x| steps(x, y)))
        })?;
        // (An addition of type `Ptr` stays inside of an object: only if every one of those it stands for did.)
        let is_step = |v: Val| matches!(defs.inst(f, v), Some(Inst::IntBinImm { .. }));
        let ty = if ty == Ty::Ptr && !next.args.iter().all(|a| is_step(a.1)) { Ty::I64 } else { ty };
        Some((n, Inst::IntBinImm { dst: next.dst, ty, op, lhs: this.dst, imm }))
    })
}

fn has(f: &SsaFn, defs: &Defs, p: &Phi, v: Val) -> bool {
    p.args.iter().any(|a| only(f, defs, a.1) == v)
}

/// What a phi is that is the same on every way in; other values are themselves.
fn only(f: &SsaFn, defs: &Defs, mut v: Val) -> Val {
    for _ in 0..4 {
        match defs.phi(f, v).map(|p| &p.args[..]) {
            Some([(_, first), rest @ ..]) if *first != v && rest.iter().all(|a| a.1 == *first) => v = *first,
            _ => break,
        }
    }
    v
}

fn arg(p: &Phi, from: BlockId) -> Option<Val> {
    p.args.iter().find(|a| a.0 == from).map(|a| a.1)
}

/// The blocks to copy: none if the loop is to stay as it is.
fn tests(f: &SsaFn, forest: &LoopForest, preds: &[Vec<BlockId>], l: usize) -> Vec<BlockId> {
    let lp = &forest.loops[l];
    let mut out: Vec<BlockId> = Vec::new();
    // The side of `b` that stays in the loop, if the other leaves it for a place that is not a panic.
    let stays = |b: BlockId| {
        let (Terminator::BrIf { then_bb, else_bb, .. }
        | Terminator::BrICmp { then_bb, else_bb, .. }
        | Terminator::BrICmpImm { then_bb, else_bb, .. }) = f.blocks[b.index()].term
        else {
            return None;
        };
        let (on, exit) = if forest.contains(l, then_bb) { (then_bb, else_bb) } else { (else_bb, then_bb) };
        let e = &f.blocks[exit.index()];
        let panics = e.is_cold || matches!(e.term, Terminator::Trap | Terminator::Unreachable);
        (forest.contains(l, on) && !forest.contains(l, exit) && !panics).then_some(on)
    };
    let all_latches_exit = lp.latches.iter().all(|&b| stays(b).is_some());
    // Wave 123: Even when a single latch already has an early-hit exit (`bb6: if key == want -> hit else bb5`, as
    // in `hashbrown`'s inner BitMask match loop!), a thin top-test header (`bb5: if bm == 0 -> miss else bb6`,
    // `<= 2` non-free insts) still forces TWO branches (`b.ne bb5; b hit`) on every hit! Rotating ONLY that thin
    // header lets `bb6` emit ONE `b.eq hit` falling straight into `bb5` (`cbnz bm_next, bb6`) -> `miss`!
    let thin_hdr_early_exit = all_latches_exit
        && lp.latches.len() == 1
        && lp.latches[0] != lp.header
        && {
            let hdr_n = f.blocks[lp.header.index()].insts.iter().filter(|i| !free(i)).count();
            let latch_n = f.blocks[lp.latches[0].index()].insts.iter().filter(|i| !free(i)).count();
            hdr_n <= 2 && latch_n > hdr_n
        };
    if f.blocks[lp.header.index()].is_cold
        || lp.header == BlockId::ENTRY
        || (all_latches_exit && !thin_hdr_early_exit)
    {
        return out;
    }
    let max_b = if thin_hdr_early_exit { 1 } else { MAX_BLOCKS };
    let mut b = lp.header;
    let mut insts = 0;
    while out.len() < max_b && forest.of_block[b.index()] == l as u32 {
        let block = &f.blocks[b.index()];
        insts += block.insts.iter().filter(|i| !free(i)).count();
        let alone = out.last().is_none_or(|&p| preds[b.index()] == [p]);
        let Some(on) = stays(b) else { break };
        if !alone || insts > MAX_INSTS || !block.insts.iter().all(copyable) || on == lp.header {
            break;
        }
        out.push(b);
        b = on;
    }
    out
}

/// An instruction that may be there twice, each path running one of them.
fn copyable(i: &Inst) -> bool {
    !matches!(
        i,
        Inst::Call(_)
            | Inst::Param { .. }
            | Inst::SlotCopy { .. }
            | Inst::MemCpy { .. }
            | Inst::AtomicLoad { .. }
            | Inst::AtomicStore { .. }
            | Inst::AtomicRmw { .. }
            | Inst::AtomicCas { .. }
            | Inst::Fence { .. }
    )
}

/// An instruction that usually costs nothing.
fn free(i: &Inst) -> bool {
    matches!(i, Inst::Const { .. } | Inst::Copy { .. } | Inst::Bitcast { .. })
}

/// Keeps [`LoopForest::of_block`] up to date, as other loops are still to be rotated.
fn rotate(f: &mut SsaFn, forest: &mut LoopForest, l: usize, tests: &[BlockId]) -> Cloned {
    let last = tests[tests.len() - 1];
    let mut on = BlockId::INVALID;
    f.blocks[last.index()].term.for_each_succ(|s| on = if forest.contains(l, s) { s } else { on });
    // The new header: a block of its own, as others in the loop may lead to `on`, or `on` begins a loop inside.
    let depth = f.blocks[last.index()].loop_depth;
    let head = f.new_block();
    forest.of_block.push(l as u32);
    f.blocks[head.index()].term = Terminator::Jump(on);
    f.blocks[head.index()].loop_depth = depth;
    f.blocks[last.index()].term.remap_succs(|s| *s = if *s == on { head } else { *s });
    for a in f.blocks[on.index()].phis.iter_mut().flat_map(|p| &mut p.args) {
        a.0 = if a.0 == last { head } else { a.0 };
    }

    let c = clone_blocks(f, tests);
    forest.of_block.resize(f.blocks.len(), forest.loops[l].parent.unwrap_or(NONE));
    let old = tests[0];
    let new = c.block(old);
    for p in f.preds()[old.index()].iter().copied().filter(|p| !forest.contains(l, *p)) {
        redirect(f, p, old, new);
    }
    for &(_, copy) in &c.blocks {
        let b = &mut f.blocks[copy.index()];
        b.loop_depth = b.loop_depth.saturating_sub(1);
    }
    c
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::ICmpOp;
    use crate::testgen::{self, Build};

    /// `loop { next = i + 1; if i == n { break }; sum += i; i = next }`: after rotation one phi for `i`, one for `sum`.
    #[test]
    fn a_counter_stepped_before_the_test_keeps_one_phi() {
        let (mut b, ps) = Build::new(1, 4);
        let zero = b.konst(0);
        b.jump(1);
        b.to(1);
        let (i, sum) = (b.phi(&[(0, zero)]), b.phi(&[(0, zero)]));
        let next = b.imm(IntBinOp::Add, i, 1);
        b.br(ICmpOp::Ne, i, ps[0], 2, 3);
        b.to(2);
        let more = b.bin(IntBinOp::Add, sum, i);
        b.jump(1);
        b.arg(i, 2, next);
        b.arg(sum, 2, more);
        b.to(3);
        b.ret(&[sum]);
        let mut f = b.f.clone();
        assert_eq!(run(&mut f), 2);
        f.verify().unwrap();
        testgen::same(&b.f, &f, 0).unwrap();
        crate::sccp::run(&mut f);
        assert!(f.blocks.iter().all(|b| b.phis.len() <= 2), "{}", crate::dump::text(&f));
    }

    /// Wave 123: `hashbrown` inner BitMask match loop (`header: if bm == 0 -> miss else body; body: if key == want ->
    /// hit else header`): thin top-test header rotates even though latch has an early-hit exit, turning `body`'s
    /// double-branch (`b.ne header; b hit`) into a single `b.eq hit` falling straight into `cbnz bm_next, body`!
    #[test]
    fn wave123_rotates_thin_header_even_with_early_exit_latch_like_hashbrown_bitmask() {
        let (mut b, ps) = Build::new(2, 6);
        let zero = b.konst(0);
        let one = b.konst(1);
        b.jump(1);
        // bb1 (thin header): if bm == 0 -> bb3 (miss) else bb2 (match body)
        b.to(1);
        let bm = b.phi(&[(0, ps[0])]);
        b.br(ICmpOp::Eq, bm, zero, 3, 2);
        // bb2 (latch with early hit exit!): computes key match + next bm; if match -> bb4 (hit) else bb1
        b.to(2);
        let bm_m1 = b.imm(IntBinOp::Sub, bm, 1);
        let bm_next = b.bin(IntBinOp::And, bm, bm_m1);
        let mix = b.bin(IntBinOp::Xor, bm, ps[1]);
        b.br(ICmpOp::Eq, mix, one, 4, 1);
        b.arg(bm, 2, bm_next);
        // bb3 (miss): ret 0
        b.to(3);
        b.ret(&[zero]);
        // bb4 (hit): ret bm
        b.to(4);
        b.ret(&[bm]);

        let mut f = b.f.clone();
        assert_eq!(run(&mut f), 1, "thin BitMask header must rotate even with early-exit latch");
        f.verify().unwrap();
        testgen::same(&b.f, &f, 0).unwrap();
        crate::sccp::run(&mut f);
        // Strictly idempotent: running again must NOT re-rotate the heavy match body!
        assert_eq!(run(&mut f), 0, "rotated BitMask loop must be strictly idempotent");
    }

    #[test]
    fn random_functions_do_the_same() {
        let (mut rotated, mut left) = (0, 0);
        for seed in 0..20_000 {
            let mut f = testgen::function(seed);
            if seed % 2 == 0 {
                crate::sccp::run(&mut f);
                crate::gvn::run(&mut f, 1);
            }
            let before = f.clone();
            rotated += run(&mut f);
            if let Err(e) = testgen::same(&before, &f, seed) {
                panic!("{e}\n{}\n{}", crate::dump::text(&before), crate::dump::text(&f));
            }
            left += run(&mut f);
        }
        assert!(rotated > 1000 && left < rotated / 20, "{rotated} loops, {left} of them twice");
    }
}
