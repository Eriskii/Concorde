//! The natural-loop forest of a function on dense arrays: what every loop pass (`scev`, `ranges`, `unroll`,
//! `unswitch`, `lsr`, the vectorizer) starts from.
//!
//! Loops are listed inner before outer; [`Loop::blocks`] is in reverse post-order, header first. Cycles with several
//! entries (irreducible ones) are not loops here: their blocks belong to the loop around them, if any, which is then not
//! [`Loop::innermost`].

use crate::ir::{BlockId, DomTree, Inst, SsaFn, Terminator};

/// "No loop" in [`LoopForest::of_block`].
pub const NONE: u32 = u32::MAX;

#[derive(Clone, Debug)]
pub struct Loop {
    pub header: BlockId,
    /// The blocks that jump back to the header.
    pub latches: Vec<BlockId>,
    /// Every block of the loop, inner loops included, in reverse post-order.
    pub blocks: Vec<BlockId>,
    /// The next loop around this one.
    pub parent: Option<u32>,
    /// 1 for an outermost loop.
    pub depth: u16,
    /// No other loop inside, and no cycle with several entries: every block runs at most once per iteration, and in
    /// [`Loop::blocks`] comes after all that lead to it.
    pub innermost: bool,
    /// Edges that leave the loop, `(from inside, to outside)`: branches and unwinding calls.
    pub exits: Vec<(BlockId, BlockId)>,
}

#[derive(Clone, Debug)]
pub struct LoopForest {
    pub loops: Vec<Loop>,
    /// The innermost loop of each block ([`NONE`] outside every loop).
    pub of_block: Vec<u32>,
}

impl LoopForest {
    pub fn build(f: &SsaFn, dom: &DomTree, preds: &[Vec<BlockId>]) -> LoopForest {
        let nb = f.blocks.len();
        let mut of_block = vec![NONE; nb];
        let mut loops: Vec<Loop> = Vec::new();
        let mut wl: Vec<BlockId> = Vec::new();
        // Headers in post-order: a loop is found after every loop inside it.
        for &h in dom.rpo.iter().rev() {
            let hr = dom.rpo_idx[h.index()];
            let back = |p: &BlockId| dom.is_reachable(*p) && dom.rpo_idx[p.index()] >= hr && dom.dominates(h, *p);
            let latches: Vec<BlockId> = preds[h.index()].iter().copied().filter(back).collect();
            if latches.is_empty() {
                continue;
            }
            let id = loops.len() as u32;
            of_block[h.index()] = id;
            wl.extend_from_slice(&latches);
            loops.push(Loop {
                header: h,
                latches,
                blocks: Vec::new(),
                parent: None,
                depth: 1,
                innermost: true,
                exits: Vec::new(),
            });
            // Backwards from the latches; a block already in an inner loop stands for the whole of its outermost loop.
            while let Some(b) = wl.pop() {
                let mut at = b;
                if of_block[b.index()] != NONE {
                    let mut l = of_block[b.index()];
                    while let Some(p) = loops[l as usize].parent {
                        l = p;
                    }
                    if l == id {
                        continue;
                    }
                    loops[l as usize].parent = Some(id);
                    at = loops[l as usize].header;
                } else {
                    of_block[b.index()] = id;
                }
                wl.extend(preds[at.index()].iter().copied().filter(|p| dom.is_reachable(*p)));
            }
        }
        for l in (0..loops.len()).rev() {
            if let Some(p) = loops[l].parent {
                loops[l].depth = loops[p as usize].depth + 1;
                loops[p as usize].innermost = false;
            }
        }
        for &b in &dom.rpo {
            let mut l = of_block[b.index()];
            while l != NONE {
                loops[l as usize].blocks.push(b);
                l = loops[l as usize].parent.unwrap_or(NONE);
            }
        }
        let mut forest = LoopForest { loops, of_block };
        // An edge back to a block that is not above it closes a cycle with several entries.
        for &b in &dom.rpo {
            let back = |p: &&BlockId| dom.is_reachable(**p) && dom.rpo_idx[p.index()] >= dom.rpo_idx[b.index()];
            for &p in preds[b.index()].iter().filter(back).filter(|&&p| !dom.dominates(b, p)) {
                let mut l = forest.of_block[b.index()];
                while l != NONE {
                    if forest.contains(l as usize, p) {
                        forest.loops[l as usize].innermost = false;
                    }
                    l = forest.loops[l as usize].parent.unwrap_or(NONE);
                }
            }
        }
        for l in 0..forest.loops.len() {
            let mut exits = Vec::new();
            for &b in &forest.loops[l].blocks {
                f.blocks[b.index()].for_each_succ(|s| {
                    if !forest.contains(l, s) && !exits.contains(&(b, s)) {
                        exits.push((b, s));
                    }
                });
            }
            forest.loops[l].exits = exits;
        }
        forest
    }

    pub fn is_empty(&self) -> bool {
        self.loops.is_empty()
    }

    /// Whether `b` is in loop `l` (or in a loop inside it).
    #[inline]
    pub fn contains(&self, l: usize, b: BlockId) -> bool {
        let mut at = self.of_block.get(b.index()).copied().unwrap_or(NONE);
        while at != NONE {
            if at as usize == l {
                return true;
            }
            at = self.loops[at as usize].parent.unwrap_or(NONE);
        }
        false
    }

    /// How many loops are around `b`.
    #[inline]
    pub fn depth(&self, b: BlockId) -> u16 {
        match self.of_block.get(b.index()) {
            Some(&l) if l != NONE => self.loops[l as usize].depth,
            _ => 0,
        }
    }

    /// Writes [`crate::ir::Block::loop_depth`], which the register allocator weighs spills with.
    pub fn stamp_depths(&self, f: &mut SsaFn) {
        for (i, b) in f.blocks.iter_mut().enumerate() {
            b.loop_depth = self.depth(BlockId(i as u32));
        }
    }

    /// The only block outside loop `l` that enters it, if its only way on is the header.
    pub fn preheader(&self, f: &SsaFn, preds: &[Vec<BlockId>], l: usize) -> Option<BlockId> {
        let h = self.loops[l].header;
        let mut outside = preds[h.index()].iter().copied().filter(|&p| !self.contains(l, p));
        let p = outside.next()?;
        let plain = matches!(f.blocks[p.index()].term, Terminator::Jump(_));
        let unwinds = |i: &Inst| matches!(i, Inst::Call(ci) if ci.lpad.is_some());
        (outside.next().is_none() && plain && !f.blocks[p.index()].insts.iter().any(unwinds)).then_some(p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{ICmpOp, Ty};

    /// A function of empty blocks with the given successors (0, 1 or 2 each); block 0 defines the branch condition.
    pub fn cfg(succs: &[&[u32]]) -> SsaFn {
        let mut f = SsaFn::new(0, "cfg".into());
        let c = f.new_val(Ty::I64);
        for _ in succs {
            f.new_block();
        }
        f.blocks[0].insts.push(Inst::Const { dst: c, ty: Ty::I64, val: 1 });
        for (i, s) in succs.iter().enumerate() {
            f.blocks[i].term = match *s {
                [] => Terminator::Ret(Vec::new()),
                [a] => Terminator::Jump(BlockId(*a)),
                [a, b, ..] => Terminator::BrICmpImm {
                    ty: Ty::I64,
                    op: ICmpOp::Ne,
                    lhs: c,
                    imm: 0,
                    then_bb: BlockId(*a),
                    else_bb: BlockId(*b),
                },
            };
        }
        f
    }

    fn forest(f: &SsaFn) -> LoopForest {
        let (dom, preds) = DomTree::compute_with_preds(f);
        LoopForest::build(f, &dom, &preds)
    }

    #[test]
    fn nested_loops_inner_first_with_parents_and_exits() {
        // 1 { 2 { 3 } 4 } 5, block 2 is the inner header, 4 the outer latch.
        let f = cfg(&[&[1], &[2, 5], &[3, 4], &[2], &[1], &[]]);
        let lf = forest(&f);
        assert_eq!(lf.loops.len(), 2);
        let (inner, outer) = (&lf.loops[0], &lf.loops[1]);
        assert_eq!((inner.header, inner.depth, inner.parent, inner.innermost), (BlockId(2), 2, Some(1), true));
        assert_eq!((outer.header, outer.depth, outer.parent, outer.innermost), (BlockId(1), 1, None, false));
        assert_eq!(inner.blocks, [BlockId(2), BlockId(3)]);
        assert_eq!(outer.blocks.len(), 4);
        assert_eq!(inner.exits, [(BlockId(2), BlockId(4))]);
        assert_eq!(outer.exits, [(BlockId(1), BlockId(5))]);
        assert!(lf.contains(1, BlockId(3)) && !lf.contains(0, BlockId(4)));
    }

    #[test]
    fn two_latches_make_one_loop_and_irreducible_cycles_none() {
        let lf = forest(&cfg(&[&[1], &[2, 4], &[1, 3], &[1], &[]]));
        assert_eq!((lf.loops.len(), lf.loops[0].latches.len()), (1, 2));
        // 1 <-> 2 entered at both.
        let lf = forest(&cfg(&[&[1, 2], &[2], &[1, 3], &[]]));
        assert!(lf.is_empty());
    }

    #[test]
    fn a_loop_around_a_cycle_with_two_entries_is_not_innermost() {
        // 1 { 2 <-> 3, entered at both } 4.
        let lf = forest(&cfg(&[&[1], &[2, 3], &[3], &[2, 4], &[1, 5], &[]]));
        assert_eq!(lf.loops.len(), 1);
        assert!(!lf.loops[0].innermost && lf.loops[0].blocks.len() == 4);
        // 1 { 2 <-> 3, entered at both, where 3 is a loop of its own }.
        let lf = forest(&cfg(&[&[1], &[2, 3], &[3], &[3, 4], &[2, 5], &[1, 6], &[]]));
        let innermost: Vec<(u32, bool)> = lf.loops.iter().map(|l| (l.header.0, l.innermost)).collect();
        assert_eq!(innermost, [(3, true), (1, false)]);
        // The cycle beside the loop.
        let lf = forest(&cfg(&[&[1], &[1, 2], &[3, 4], &[4], &[3, 5], &[]]));
        assert!(lf.loops.len() == 1 && lf.loops[0].innermost);
    }
}
