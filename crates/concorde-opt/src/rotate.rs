//! Loop rotation: a loop that tests at the top gets its test at the bottom, behind a copy of the test for the first time.
//!
//!     head: if done { exit }              if done { exit }
//!           body                    body: body
//!           goto head                     if !done { goto body }
//!
//! One branch per iteration instead of two; and what the body computes is known to run once the first test has passed,
//! so invariant loads can move out, and facts the body establishes (its pointer is not null) hold in the test.
//!
//! What is copied are the blocks from the header on that do nothing but compute and leave the loop on one side: also the
//! second and third test of `a.iter().zip(b)`, or the test of an iterator's niche.

use crate::clone::{Cloned, clone_blocks, definitions, redirect, repair};
use crate::ir::{BlockId, DomTree, Inst, SsaFn, Terminator};
use crate::loops::{LoopForest, NONE};

/// Instructions copied per loop, and tests.
const MAX_INSTS: usize = 16;
const MAX_BLOCKS: usize = 4;
/// Loops rotated per call.
const MAX_LOOPS: usize = 128;

/// Rotates every loop it pays for. Returns how many; the loops of `f` are new then.
pub fn run(f: &mut SsaFn) -> usize {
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
    if f.blocks[lp.header.index()].is_cold
        || lp.header == BlockId::ENTRY
        || lp.latches.iter().all(|&b| stays(b).is_some())
    {
        return out;
    }
    let mut b = lp.header;
    let mut insts = 0;
    while out.len() < MAX_BLOCKS && forest.of_block[b.index()] == l as u32 {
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
    use crate::testgen;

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
