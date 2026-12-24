//! Copying blocks, moving edges to the copies, and repairing SSA form afterwards: what jump threading and loop
//! rotation, peeling, unrolling and unswitching share.
//!
//! 1. [`clone_blocks`] copies a set of blocks. Nothing leads to the copies from outside yet, so the function still means
//!    what it did.
//! 2. [`redirect`] moves an edge from a block to its copy, or back.
//! 3. [`repair`] makes the values that now have several definitions valid again. Call it once, after all the edges of a
//!    round are moved; until then the function is not in SSA form.
//!
//! A copy holds what the original holds, calls, atomics and panics included: whether they may be duplicated is for the
//! caller to decide. Everything goes in block and value order, so equal functions give equal results.

use concorde_cpu::FxMap;

use crate::ir::*;

/// A copy of some blocks.
#[derive(Clone, Debug, Default)]
pub struct Cloned {
    /// Each original with its copy, in the order they were given.
    pub blocks: Vec<(BlockId, BlockId)>,
    /// Each value the originals define with the copy's, in the order of `blocks` and of the code: block, value, copy.
    pub vals: Vec<(BlockId, Val, Val)>,
    block_of: FxMap<u32, BlockId>,
    val_of: FxMap<u32, Val>,
}

impl Cloned {
    /// The copy of `b`, or `b` if it was not copied.
    pub fn block(&self, b: BlockId) -> BlockId {
        self.block_of.get(&b.0).copied().unwrap_or(b)
    }

    /// The copy of `v`, or `v` if the copied blocks do not define it.
    pub fn val(&self, v: Val) -> Val {
        self.val_of.get(&v.0).copied().unwrap_or(v)
    }
}

/// Copies the blocks of `set` (each once, not the entry). An edge between two of them leads from copy to copy in the
/// copy; an edge that leaves the set leads to the same block from the copy too, whose phis get an argument for it. The
/// copies' phis have no arguments for edges from outside the set: [`redirect`] brings them along.
pub fn clone_blocks(f: &mut SsaFn, set: &[BlockId]) -> Cloned {
    let mut c = Cloned::default();
    for &b in set {
        debug_assert_ne!(b, BlockId::ENTRY, "the entry has the function's parameters");
        let copy = f.new_block();
        let twice = c.block_of.insert(b.0, copy);
        debug_assert!(twice.is_none(), "bb{} is in the set twice", b.0);
        c.blocks.push((b, copy));
        let block = &f.blocks[b.index()];
        let mut defs: Vec<Val> = block.phis.iter().map(|p| p.dst).collect();
        block.insts.iter().for_each(|i| i.for_each_def(|v| defs.push(v)));
        for v in defs {
            let new = f.new_val(f.val_ty(v));
            c.val_of.insert(v.0, new);
            c.vals.push((b, v, new));
        }
    }
    for i in 0..c.blocks.len() {
        let (b, copy) = c.blocks[i];
        let mut block = f.blocks[b.index()].clone();
        for p in &mut block.phis {
            p.dst = c.val(p.dst);
            p.args.retain_mut(|(from, v)| {
                let inside = c.block_of.get(&from.0).copied();
                *v = c.val(*v);
                *from = inside.unwrap_or(*from);
                inside.is_some()
            });
        }
        for inst in &mut block.insts {
            inst.remap_defs(|v| *v = c.val(*v));
            inst.remap_uses(|v| *v = c.val(*v));
            if let Inst::Call(ci) = inst {
                ci.lpad = ci.lpad.map(|l| c.block(l));
            }
        }
        block.term.remap_uses(|v| *v = c.val(*v));
        block.term.remap_succs(|s| *s = c.block(*s));
        for s in succs(&block) {
            if !c.blocks.iter().any(|&(_, n)| n == s) {
                for p in &mut f.blocks[s.index()].phis {
                    if let Some(&(_, v)) = p.args.iter().find(|a| a.0 == b) {
                        p.args.push((copy, c.val(v)));
                    }
                }
            }
        }
        f.blocks[copy.index()] = block;
    }
    c
}

/// The successors of `b`, each once.
fn succs(b: &Block) -> Vec<BlockId> {
    let mut out = Vec::new();
    b.for_each_succ(|s| {
        if !out.contains(&s) {
            out.push(s);
        }
    });
    out
}

/// Makes every edge from `from` to `old` (a landing-pad edge too) lead to `new`, the copy or the original of `old`, and
/// moves the phi arguments along. Returns whether there was one. `from` must not lead to `new` already.
pub fn redirect(f: &mut SsaFn, from: BlockId, old: BlockId, new: BlockId) -> bool {
    let mut moved = false;
    let mut go = |s: &mut BlockId| {
        if *s == old {
            *s = new;
            moved = true;
        }
    };
    let b = &mut f.blocks[from.index()];
    b.term.remap_succs(&mut go);
    for i in &mut b.insts {
        if let Inst::Call(ci) = i
            && let Some(l) = &mut ci.lpad
        {
            go(l);
        }
    }
    if moved {
        debug_assert!(
            f.blocks[new.index()].phis.iter().all(|p| p.args.iter().all(|a| a.0 != from)),
            "an edge is there"
        );
        debug_assert_eq!(f.blocks[old.index()].phis.len(), f.blocks[new.index()].phis.len(), "not a copy");
        for i in 0..f.blocks[old.index()].phis.len() {
            let args = &mut f.blocks[old.index()].phis[i].args;
            if let Some(at) = args.iter().position(|a| a.0 == from) {
                let arg = args.remove(at);
                f.blocks[new.index()].phis[i].args.push(arg);
            }
        }
    }
    moved
}

/// Drops the phi arguments of `to` for `from`, unless an edge between them is left: for a pass that took one away.
pub fn edge_removed(f: &mut SsaFn, from: BlockId, to: BlockId) {
    if !succs(&f.blocks[from.index()]).contains(&to) {
        f.blocks[to.index()].phis.iter_mut().for_each(|p| p.args.retain(|a| a.0 != from));
    }
}

/// The values the copies in `clones` define again, for [`repair`]: per value its definitions, the original's first. The
/// clones may be copies of the same blocks, of others, or of blocks that are copies themselves.
pub fn definitions(clones: &[Cloned]) -> Vec<Vec<(BlockId, Val)>> {
    let mut defs: Vec<Vec<(BlockId, Val)>> = Vec::new();
    let mut var: FxMap<u32, usize> = FxMap::default();
    for c in clones {
        for &(b, v, new) in &c.vals {
            let i = *var.entry(v.0).or_insert_with(|| {
                defs.push(vec![(b, v)]);
                defs.len() - 1
            });
            defs[i].push((c.block(b), new));
            var.insert(new.0, i);
        }
    }
    defs
}

/// Makes `f` valid SSA again after edges moved. Each entry of `vars` is one value with all its definitions, at most one
/// per block; every use of any of them becomes the definition that reaches it, through new phis where several do.
///
/// Blocks nothing leads to any more are emptied, and the phi arguments for their edges dropped. The function is scanned a
/// fixed number of times, whatever the number of values.
pub fn repair(f: &mut SsaFn, vars: &[Vec<(BlockId, Val)>]) {
    let (dom, mut preds) = DomTree::compute_with_preds(f);
    drop_unreachable(f, &dom, &mut preds);
    if vars.is_empty() {
        return;
    }
    let nb = f.blocks.len();
    let mut var_of = vec![u32::MAX; f.val_ty.len()];
    for (i, defs) in vars.iter().enumerate() {
        defs.iter().for_each(|&(_, v)| var_of[v.index()] = i as u32);
    }

    // Where each value is needed: the blocks that use a definition of another block, and those a phi reads one through.
    let mut need: Vec<Vec<u32>> = vec![Vec::new(); vars.len()];
    let mut note = |v: Val, at: BlockId| {
        let i = var_of[v.index()] as usize;
        if i < vars.len() && need[i].last() != Some(&at.0) {
            need[i].push(at.0);
        }
    };
    for &b in &dom.rpo {
        let block = &f.blocks[b.index()];
        block.phis.iter().flat_map(|p| &p.args).for_each(|&(from, v)| note(v, from));
        block.insts.iter().for_each(|i| i.for_each_use(|v| note(v, b)));
        block.term.for_each_use(|v| note(v, b));
    }

    // Value by value: the phis, then what reaches each block that needs it.
    let df = dom.frontiers_with_preds(nb, &preds);
    let mut reaching: Vec<FxMap<u32, Val>> = Vec::with_capacity(vars.len());
    // `(block, var, dst)` of the new phis.
    let mut phis: Vec<(u32, usize, Val)> = Vec::new();
    let mut live = vec![u32::MAX; nb];
    for (i, defs) in vars.iter().enumerate() {
        let tag = i as u32;
        // What is known to be the value at the end of a block.
        let mut at_end: FxMap<u32, Val> = FxMap::default();
        for &(b, v) in defs.iter().filter(|d| dom.is_reachable(d.0)) {
            let twice = at_end.insert(b.0, v);
            debug_assert!(twice.is_none(), "two definitions of v{} in bb{}", defs[0].1.0, b.0);
        }
        if need[i].iter().all(|b| at_end.contains_key(b)) {
            reaching.push(at_end);
            continue;
        }
        // The blocks it is live into: back from where it is needed to its definitions.
        let mut todo: Vec<u32> = need[i].iter().copied().filter(|b| !at_end.contains_key(b)).collect();
        while let Some(b) = todo.pop() {
            if std::mem::replace(&mut live[b as usize], tag) != tag {
                todo.extend(preds[b as usize].iter().map(|p| p.0).filter(|p| !at_end.contains_key(p)));
            }
        }
        let ty = f.val_ty(defs[0].1);
        let mut todo: Vec<u32> = defs.iter().map(|d| d.0.0).filter(|b| at_end.contains_key(b)).collect();
        let mut at_start: FxMap<u32, Val> = FxMap::default();
        while let Some(b) = todo.pop() {
            for y in &df[b as usize] {
                if live[y.index()] == tag && !at_start.contains_key(&y.0) {
                    let dst = f.new_val(ty);
                    at_start.insert(y.0, dst);
                    phis.push((y.0, i, dst));
                    todo.push(y.0);
                }
            }
        }
        // A block without a definition or a phi has what its immediate dominator has.
        for (&b, &v) in &at_start {
            at_end.entry(b).or_insert(v);
        }
        for &(b, _, _) in phis.iter().rev().take_while(|p| p.1 == i) {
            need[i].extend(preds[b as usize].iter().map(|p| p.0));
        }
        let mut path = Vec::new();
        for &b in &need[i] {
            let mut cur = b;
            let v = loop {
                if let Some(&v) = at_end.get(&cur) {
                    break v;
                }
                assert_ne!(cur, 0, "v{} is used in bb{b}, where no definition reaches", defs[0].1.0);
                path.push(cur);
                cur = dom.idom[cur as usize];
            };
            path.drain(..).for_each(|b| _ = at_end.insert(b, v));
        }
        reaching.push(at_end);
    }

    // Rewrite the uses, then add the phis.
    let rewrite = |v: &mut Val, at: BlockId| {
        if let Some(r) = var_of.get(v.index()).and_then(|&i| reaching.get(i as usize)) {
            *v = r[&at.0];
        }
    };
    for &b in &dom.rpo {
        let block = &mut f.blocks[b.index()];
        block.phis.iter_mut().flat_map(|p| &mut p.args).for_each(|(from, v)| rewrite(v, *from));
        block.insts.iter_mut().for_each(|i| i.remap_uses(|v| rewrite(v, b)));
        block.term.remap_uses(|v| rewrite(v, b));
    }
    for (b, i, dst) in phis {
        let args = preds[b as usize].iter().map(|&p| (p, reaching[i][&p.0])).collect();
        let ty = f.val_ty(dst);
        f.blocks[b as usize].phis.push(Phi { dst, ty, args });
    }
}

/// Empties the blocks nothing leads to, and takes them out of the phis and `preds` of the others.
fn drop_unreachable(f: &mut SsaFn, dom: &DomTree, preds: &mut [Vec<BlockId>]) {
    let dead: Vec<bool> = (0..f.blocks.len()).map(|b| !dom.is_reachable(BlockId(b as u32))).collect();
    if !dead.contains(&true) {
        return;
    }
    for (b, block) in f.blocks.iter_mut().enumerate() {
        if dead[b] {
            *block = Block { loop_depth: block.loop_depth, is_cold: block.is_cold, ..Block::empty() };
            preds[b].clear();
        } else {
            block.phis.iter_mut().for_each(|p| p.args.retain(|a| !dead[a.0.index()]));
            preds[b].retain(|p| !dead[p.index()]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::{Rng, check, random, same};

    /// Copies random blocks of random functions a few times, copies of copies included, and moves random edges between
    /// the versions of a block: nothing the function does may change.
    #[test]
    fn any_blocks_copied_and_any_edges_moved_mean_the_same() {
        let (mut moved, mut phis) = (0, 0);
        for seed in 0..1000 {
            let before = random(seed);
            let mut f = before.clone();
            let r = &mut Rng(!seed);
            // Versions of each block, the original first.
            let mut versions: Vec<Vec<BlockId>> = (0..f.blocks.len()).map(|b| vec![BlockId(b as u32)]).collect();
            let mut clones = Vec::new();
            for _ in 0..1 + r.below(3) {
                let all = 1..f.blocks.len() as u32;
                let set: Vec<BlockId> = all.filter(|_| r.one_in(3)).map(BlockId).collect();
                let c = clone_blocks(&mut f, &set);
                f.verify().unwrap();
                for &(b, copy) in &c.blocks {
                    versions.iter_mut().find(|v| v.contains(&b)).unwrap().push(copy);
                }
                clones.push(c);
            }
            for from in (0..f.blocks.len() as u32).map(BlockId) {
                for to in succs(&f.blocks[from.index()]) {
                    let v = versions.iter().find(|v| v.contains(&to)).unwrap();
                    let new = v[r.below(v.len())];
                    if new != to && !succs(&f.blocks[from.index()]).contains(&new) {
                        assert!(redirect(&mut f, from, to, new));
                        moved += 1;
                    }
                }
            }
            let had: usize = f.blocks.iter().map(|b| b.phis.len()).sum();
            repair(&mut f, &definitions(&clones));
            phis += f.blocks.iter().map(|b| b.phis.len()).sum::<usize>().saturating_sub(had);
            same(&before, &f);
        }
        assert!(moved > 2000 && phis > 200, "{moved} edges moved, {phis} phis added");
    }

    /// `while i != n { call(i); i += 1 }; ret i`, the body copied twice in a row: what unrolling does.
    #[test]
    fn copies_of_a_loop_can_be_linked_in_a_row() {
        let (i, n, next, zero) = (Val(0), Val(1), Val(2), Val(3));
        let mut before = SsaFn::new(0, "f".into());
        before.val_ty = vec![Ty::I64; 4];
        for _ in 0..4 {
            before.new_block();
        }
        let [entry, header, body, exit] = [0, 1, 2, 3].map(BlockId);
        let b = &mut before.blocks;
        b[0].insts = vec![
            Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: zero, ty: Ty::I64, val: 0 },
        ];
        b[0].term = Terminator::Jump(header);
        b[1].phis = vec![Phi { dst: i, ty: Ty::I64, args: vec![(entry, zero), (body, next)] }];
        b[1].term = Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::Eq, lhs: i, rhs: n, then_bb: exit, else_bb: body };
        let args = vec![(AbiReg::Gpr(0), Ty::I64, i)];
        let call = CallInfo { target: CallTarget::Direct(1), args, rets: vec![], lpad: None, lpad_catch: false };
        b[2].insts = vec![
            Inst::Call(Box::new(call)),
            Inst::IntBinImm { dst: next, ty: Ty::I64, op: IntBinOp::Add, lhs: i, imm: 1 },
        ];
        b[2].term = Terminator::Jump(header);
        b[2].loop_depth = 1;
        b[3].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, i)]);
        let mut f = before.clone();
        let copies = [clone_blocks(&mut f, &[header, body]), clone_blocks(&mut f, &[header, body])];
        let [h1, h2] = [0, 1].map(|c: usize| copies[c].block(header));
        let [b1, b2] = [0, 1].map(|c: usize| copies[c].block(body));
        assert!(redirect(&mut f, body, header, h1));
        assert!(redirect(&mut f, b1, h1, h2));
        assert!(redirect(&mut f, b2, h2, header));
        repair(&mut f, &definitions(&copies));
        check(&f);
        assert_eq!(f.blocks[b2.index()].loop_depth, 1);
        // One value per version of the header leaves the loop.
        assert_eq!(f.blocks[exit.index()].phis.len(), 1);
        assert_eq!(f.blocks[exit.index()].phis[0].args.len(), 3);
        for n in 0..8 {
            assert_eq!(crate::exec::run(&before, &[n], 0, 100), crate::exec::run(&f, &[n], 0, 100));
        }
    }
}
