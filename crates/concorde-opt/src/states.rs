//! Loops that carry a state: a flag for the first iteration, whether an `Option` is taken already, the state of a
//! scanner. The state is a phi of the loop's header that gets constants on the ways back, and the loop asks for it again
//! and again. This pass gives the loop one copy per state, with the edges leading from copy to copy, so that nobody has
//! to ask:
//!
//! ```text
//!     loop { if first { first = false } else { a() } b() }        b(); loop { a(); b() }
//! ```
//!
//! It works on pairs (block, what is known there). Two states that differ in nothing a block or its successors ask for
//! share the block. What is known decides only which copy an edge leads to, not what the copies do: a wrong guess costs
//! time, it cannot make a wrong program. Folding the branches is left to `sccp`.

use concorde_cpu::FxMap;

use crate::clone::{clone_blocks, definitions, redirect, repair};
use crate::ir::{Block, BlockId, DomTree, Inst, IntBinOp, SsaFn, Terminator, Ty, Val};
use crate::loops::LoopForest;
use crate::sccp::{fold_icmp, fold_int_bin};
use crate::scev::Defs;

/// Phis whose values are followed, and states of the header.
const MAX_VARS: usize = 16;
const MAX_STATES: usize = 12;
/// Loops handled per function and call.
const MAX_LOOPS: usize = 6;
/// The copied instructions that a decided branch in a copy may cost.
const MAX_PRICE: usize = 32;
/// How deep a condition is looked into.
const DEPTH: u32 = 5;

/// What is known in a block: the values of some of the phis, by their number in [`Search::vars`].
type Env = Vec<(u8, u64)>;

/// Splits the loops of `f` by their states. `tame`: only where the result is made of loops with one entry each, which the
/// other loop passes can read. Returns how many loops it split; `sccp` has to run then.
pub fn run(f: &mut SsaFn, opt_mode: u8, tame: bool) -> usize {
    // Most functions have no loop with a constant on a way back.
    let mut done = 0;
    let budget = if opt_mode >= 3 { 400 } else { 150 };
    let mut skip: Vec<Val> = Vec::new();
    while done < MAX_LOOPS {
        if f.blocks.len() < 3 || !f.blocks.iter().any(|b| !b.phis.is_empty()) {
            break;
        }
        let (dom, preds) = DomTree::compute_with_preds(f);
        let forest = LoopForest::build(f, &dom, &preds);
        if forest.loops.is_empty() {
            break;
        }
        let defs = Defs::new(f);
        let mut plan = None;
        for l in 0..forest.loops.len() {
            let phis = &f.blocks[forest.loops[l].header.index()].phis;
            if phis.iter().any(|p| skip.contains(&p.dst) || f.vec_done.contains(&p.dst)) {
                continue;
            }
            plan = Search::new(f, &defs, &forest, l).and_then(|s| s.plan(&preds, budget, tame));
            if plan.is_some() {
                break;
            }
            // (Later rounds need not ask again.)
            skip.extend(phis.iter().map(|p| p.dst));
        }
        let Some(plan) = plan else { break };
        apply(f, plan);
        crate::sccp::run(f);
        done += 1;
    }
    done
}

/// One pair of a block and what is known there.
struct Node {
    block: BlockId,
    env: Env,
    /// The successors inside the loop with their pairs.
    next: Vec<(BlockId, usize)>,
    /// What is known decides the branch at the end.
    decided: bool,
}

struct Plan {
    nodes: Vec<Node>,
    /// The ways into the loop, with the pair they lead to.
    entries: Vec<(BlockId, usize)>,
    header: BlockId,
}

struct Search<'a> {
    f: &'a SsaFn,
    defs: &'a Defs,
    forest: &'a LoopForest,
    l: usize,
    vars: Vec<Val>,
    /// By block of the loop: the variables somebody asks for from there on, in this iteration or for the next.
    asked: FxMap<u32, u32>,
}

impl<'a> Search<'a> {
    fn new(f: &'a SsaFn, defs: &'a Defs, forest: &'a LoopForest, l: usize) -> Option<Search<'a>> {
        let mut s = Search { f, defs, forest, l, vars: Vec::new(), asked: FxMap::default() };
        let lp = &forest.loops[l];
        if lp.blocks.len() > 128 {
            return None;
        }
        // What the branches of the loop ask for.
        let mut todo: Vec<Val> = Vec::new();
        for &b in &lp.blocks {
            s.condition(b, |v| todo.push(v));
        }
        // Phis among that, and what their arguments are made of.
        let mut at = 0;
        let mut found: Vec<Val> = Vec::new();
        while at < todo.len() {
            let v = todo[at];
            at += 1;
            s.leaves(v, DEPTH, &mut |p| {
                if !found.contains(&p) && found.len() < 64 {
                    found.push(p);
                    let phi = defs.phi(f, p).expect("a phi");
                    todo.extend(phi.args.iter().filter(|a| forest.contains(l, a.0)).map(|a| a.1));
                }
            });
        }
        // Only those that get a constant inside the loop now and then, or are made from such.
        let mut some: Vec<Val> = Vec::new();
        loop {
            let before = some.len();
            for &p in &found {
                let known = |v: Val| s.may_be_known(v, DEPTH, &some);
                let phi = defs.phi(f, p).expect("a phi");
                if !some.contains(&p) && phi.args.iter().any(|a| forest.contains(l, a.0) && known(a.1)) {
                    some.push(p);
                }
            }
            if some.len() == before {
                break;
            }
        }
        let of_header = |v: &Val| defs.block(*v) == lp.header;
        if some.len() > MAX_VARS || !some.iter().any(of_header) {
            return None;
        }
        s.vars = some;
        s.find_asked();
        Some(s)
    }

    /// Calls `f` with the values the branch at the end of `b` compares.
    fn condition(&self, b: BlockId, mut f: impl FnMut(Val)) {
        match self.f.blocks[b.index()].term {
            Terminator::BrIf { cond, .. } => f(cond),
            Terminator::BrICmp { lhs, rhs, .. } => {
                f(lhs);
                f(rhs);
            }
            Terminator::BrICmpImm { lhs, .. } | Terminator::Switch { val: lhs, .. } => f(lhs),
            _ => {}
        }
    }

    /// The operands of `v`, if it is something that is known when they are and that does not count.
    fn parts(&self, v: Val) -> Option<[Option<Val>; 3]> {
        Some(match *self.defs.inst(self.f, v)? {
            Inst::Copy { src, .. }
            | Inst::Bitcast { src, .. }
            | Inst::ZExt { src, .. }
            | Inst::Trunc { src, .. }
            | Inst::ICmpImm { lhs: src, .. } => [Some(src), None, None],
            Inst::ICmp { lhs, rhs, .. } => [Some(lhs), Some(rhs), None],
            Inst::IntBin { op: IntBinOp::And | IntBinOp::Or | IntBinOp::Xor, lhs, rhs, .. } => {
                [Some(lhs), Some(rhs), None]
            }
            Inst::IntBinImm {
                op: IntBinOp::And | IntBinOp::Or | IntBinOp::Xor | IntBinOp::LShr | IntBinOp::Shl,
                lhs,
                ..
            } => [Some(lhs), None, None],
            Inst::Select { cond, tval, fval, .. } => [Some(cond), Some(tval), Some(fval)],
            _ => return None,
        })
    }

    /// The phis of the loop that `v` is made of.
    fn leaves(&self, v: Val, depth: u32, f: &mut impl FnMut(Val)) {
        if !self.f.val_ty(v).is_scalar_gpr() || !self.forest.contains(self.l, self.defs.block(v)) {
            return;
        }
        if self.defs.phi(self.f, v).is_some() {
            return f(v);
        }
        if let (Some(parts), Some(depth)) = (self.parts(v), depth.checked_sub(1)) {
            parts.into_iter().flatten().for_each(|p| self.leaves(p, depth, f));
        }
    }

    fn may_be_known(&self, v: Val, depth: u32, vars: &[Val]) -> bool {
        if self.defs.konst(self.f, v).is_some() || vars.contains(&v) {
            return true;
        }
        let Some((parts, depth)) = self.parts(v).zip(depth.checked_sub(1)) else { return false };
        parts.into_iter().flatten().any(|p| self.may_be_known(p, depth, vars))
    }

    fn find_asked(&mut self) {
        let blocks = &self.forest.loops[self.l].blocks;
        let bit = |v: Val| self.vars.iter().position(|&x| x == v).map_or(0, |i| 1u32 << i);
        let mut of_block: FxMap<u32, u32> = FxMap::default();
        let mut asked: FxMap<u32, u32> = FxMap::default();
        for &b in blocks {
            let mut mask = 0;
            self.condition(b, |v| self.leaves(v, DEPTH, &mut |p| mask |= bit(p)));
            self.f.blocks[b.index()].for_each_succ(|s| {
                for phi in self.f.blocks[s.index()].phis.iter().filter(|p| bit(p.dst) != 0) {
                    let args = phi.args.iter().filter(|a| a.0 == b);
                    args.for_each(|a| self.leaves(a.1, DEPTH, &mut |p| mask |= bit(p)));
                }
            });
            asked.insert(b.0, mask);
            let own = self.f.blocks[b.index()].phis.iter().map(|p| bit(p.dst)).fold(0, |a, x| a | x);
            of_block.insert(b.0, own);
        }
        loop {
            let mut changed = false;
            for &b in blocks.iter().rev() {
                let mut mask = asked[&b.0];
                self.f.blocks[b.index()].for_each_succ(|s| {
                    if let Some(m) = asked.get(&s.0) {
                        mask |= m & !of_block[&s.0];
                    }
                });
                changed |= asked.insert(b.0, mask) != Some(mask);
            }
            if !changed {
                break;
            }
        }
        self.asked = asked;
    }

    fn value(&self, v: Val, env: &Env, depth: u32) -> Option<u64> {
        if let Some(k) = self.defs.konst(self.f, v) {
            return Some(k);
        }
        if let Some(i) = self.vars.iter().position(|&x| x == v) {
            return env.iter().find(|e| e.0 as usize == i).map(|e| e.1);
        }
        let depth = depth.checked_sub(1)?;
        let get = |v: Val| self.value(v, env, depth);
        let cut = |x: u64, ty: Ty| x & ty.mask_u64();
        match *self.defs.inst(self.f, v)? {
            Inst::Copy { src, .. } => get(src),
            Inst::Bitcast { dst_ty, src, .. } if dst_ty.is_scalar_gpr() => Some(cut(get(src)?, dst_ty)),
            Inst::ZExt { src_ty, src, .. } => Some(cut(get(src)?, src_ty)),
            Inst::Trunc { dst_ty, src, .. } => Some(cut(get(src)?, dst_ty)),
            Inst::ICmpImm { ty, op, lhs, imm, .. } => fold_icmp(ty, op, get(lhs)?, imm),
            Inst::ICmp { ty, op, lhs, rhs, .. } => fold_icmp(ty, op, get(lhs)?, get(rhs)?),
            Inst::IntBinImm { ty, op, lhs, imm, .. } => fold_int_bin(ty, op, get(lhs)?, imm),
            Inst::IntBin { ty, op, lhs, rhs, .. } => match (op, get(lhs), get(rhs)) {
                (_, Some(a), Some(b)) => fold_int_bin(ty, op, a, b),
                (IntBinOp::And, Some(0), _) | (IntBinOp::And, _, Some(0)) => Some(0),
                _ => None,
            },
            Inst::Select { cond, tval, fval, .. } => match get(cond) {
                Some(c) => get(if c != 0 { tval } else { fval }),
                None => get(tval).filter(|&t| get(fval) == Some(t)),
            },
            _ => None,
        }
    }

    /// Where the branch at the end of `b` goes, if that is known.
    fn way(&self, b: BlockId, env: &Env) -> Option<BlockId> {
        let get = |v: Val| self.value(v, env, DEPTH);
        let pick = |c: u64, t: BlockId, e: BlockId| if c != 0 { t } else { e };
        match self.f.blocks[b.index()].term {
            Terminator::BrIf { cond, then_bb, else_bb } => Some(pick(get(cond)?, then_bb, else_bb)),
            Terminator::BrICmp { ty, op, lhs, rhs, then_bb, else_bb } => {
                Some(pick(fold_icmp(ty, op, get(lhs)?, get(rhs)?)?, then_bb, else_bb))
            }
            Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb } => {
                Some(pick(fold_icmp(ty, op, get(lhs)?, imm)?, then_bb, else_bb))
            }
            Terminator::Switch { val, ty, default, ref cases } => {
                let x = get(val)? & ty.mask_u64();
                Some(cases.iter().find(|c| c.0 & ty.mask_u64() == x).map_or(default, |c| c.1))
            }
            _ => None,
        }
    }

    /// What is known in `to` when it is entered from `from`, where `env` is known.
    fn enter(&self, from: BlockId, env: &Env, to: BlockId) -> Env {
        let asked = self.asked[&to.0];
        let mut out = Env::new();
        for (i, &v) in self.vars.iter().enumerate().filter(|(i, _)| asked >> i & 1 != 0) {
            let value = if self.defs.block(v) == to {
                let args = &self.defs.phi(self.f, v).expect("a phi").args;
                args.iter().find(|a| a.0 == from).and_then(|a| self.value(a.1, env, DEPTH))
            } else {
                env.iter().find(|e| e.0 as usize == i).map(|e| e.1)
            };
            out.extend(value.map(|x| (i as u8, x)));
        }
        out
    }

    fn plan(&self, preds: &[Vec<BlockId>], budget: usize, tame: bool) -> Option<Plan> {
        let header = self.forest.loops[self.l].header;
        let mut nodes: Vec<Node> = Vec::new();
        let mut index: FxMap<(u32, Env), usize> = FxMap::default();
        let (mut size, mut states) = (0, 0);
        let mut node = |nodes: &mut Vec<Node>, block: BlockId, env: Env| -> Option<usize> {
            if let Some(&n) = index.get(&(block.0, env.clone())) {
                return Some(n);
            }
            if !env.is_empty() {
                size += cost(&self.f.blocks[block.index()]);
                states += usize::from(block == header);
            }
            index.insert((block.0, env.clone()), nodes.len());
            nodes.push(Node { block, env, next: Vec::new(), decided: false });
            (size <= budget && states <= MAX_STATES).then_some(nodes.len() - 1)
        };
        let mut entries: Vec<(BlockId, usize)> = Vec::new();
        for &p in preds[header.index()].iter().filter(|p| !self.forest.contains(self.l, **p)) {
            if !entries.iter().any(|e| e.0 == p) {
                entries.push((p, node(&mut nodes, header, self.enter(p, &Env::new(), header))?));
            }
        }
        let mut at = 0;
        while at < nodes.len() {
            let (b, env) = (nodes[at].block, nodes[at].env.clone());
            let way = self.way(b, &env);
            let mut to: Vec<BlockId> = Vec::new();
            self.f.blocks[b.index()].for_each_succ(|s| {
                if self.forest.contains(self.l, s) && !to.contains(&s) && way.is_none_or(|w| w == s) {
                    to.push(s);
                }
            });
            for s in to {
                let n = node(&mut nodes, s, self.enter(b, &env, s))?;
                nodes[at].next.push((s, n));
            }
            nodes[at].decided = way.is_some() && !env.is_empty();
            at += 1;
        }
        // A question spared is worth a few copied instructions, not a copy of a large loop.
        if size > MAX_PRICE * nodes.iter().filter(|n| n.decided).count() {
            return None;
        }
        let plan = Plan { nodes, entries, header };
        (plan.pays() && (!tame || plan.is_tame())).then_some(plan)
    }
}

/// About how many instructions `b` is.
fn cost(b: &Block) -> usize {
    let one = |i: &Inst| if matches!(i, Inst::Call(_)) { 5 } else { 1 };
    1 + b.phis.len() + b.insts.iter().map(one).sum::<usize>()
}

impl Plan {
    /// Whether some state that a way back leads to spares a question.
    fn pays(&self) -> bool {
        let mut back = vec![false; self.nodes.len()];
        for n in &self.nodes {
            n.next.iter().filter(|x| x.0 == self.header).for_each(|x| back[x.1] = true);
        }
        let starts = (0..self.nodes.len()).filter(|&n| back[n] && !self.nodes[n].env.is_empty());
        let mut seen = vec![false; self.nodes.len()];
        let mut todo: Vec<usize> = starts.collect();
        while let Some(n) = todo.pop() {
            if std::mem::replace(&mut seen[n], true) {
                continue;
            }
            if self.nodes[n].decided {
                return true;
            }
            todo.extend(self.nodes[n].next.iter().filter(|x| x.0 != self.header).map(|x| x.1));
        }
        false
    }

    /// Whether the copies of the header make loops with one entry each: taking away edges from a state to itself, and
    /// joining states that one other leads to alone, leaves a single one.
    fn is_tame(&self) -> bool {
        let heads: Vec<usize> = (0..self.nodes.len()).filter(|&n| self.nodes[n].block == self.header).collect();
        let place = |n: usize| heads.iter().position(|&h| h == n).expect("a copy of the header");
        // 0 is what comes before the loop.
        let k = heads.len() + 1;
        let mut from = vec![0u32; k];
        self.entries.iter().for_each(|e| from[place(e.1) + 1] |= 1);
        for (i, &h) in heads.iter().enumerate() {
            let (mut seen, mut todo) = (vec![false; self.nodes.len()], vec![h]);
            while let Some(n) = todo.pop() {
                for &(s, x) in &self.nodes[n].next {
                    if s == self.header {
                        from[place(x) + 1] |= 1 << (i + 1);
                    } else if !std::mem::replace(&mut seen[x], true) {
                        todo.push(x);
                    }
                }
            }
        }
        let mut left: Vec<usize> = (1..k).collect();
        loop {
            left.iter().for_each(|&i| from[i] &= !(1 << i));
            let Some(at) = left.iter().position(|&i| from[i].count_ones() <= 1) else { return left.is_empty() };
            let gone = left.remove(at);
            let into = from[gone];
            for &i in &left {
                if from[i] >> gone & 1 != 0 {
                    from[i] = from[i] & !(1 << gone) | into;
                }
            }
        }
    }
}

fn apply(f: &mut SsaFn, plan: Plan) {
    let mut envs: Vec<&Env> = Vec::new();
    for n in plan.nodes.iter().filter(|n| !n.env.is_empty()) {
        if !envs.contains(&&n.env) {
            envs.push(&n.env);
        }
    }
    let mut clones = Vec::with_capacity(envs.len());
    for &env in &envs {
        let set: Vec<BlockId> = plan.nodes.iter().filter(|n| n.env == *env).map(|n| n.block).collect();
        clones.push(clone_blocks(f, &set));
    }
    let clone_of = |n: &Node| envs.iter().position(|e| **e == n.env).map(|i| &clones[i]);
    let block_of = |n: &Node| clone_of(n).map_or(n.block, |c| c.block(n.block));
    for &(p, n) in &plan.entries {
        let to = block_of(&plan.nodes[n]);
        if to != plan.header {
            redirect(f, p, plan.header, to);
        }
    }
    for n in &plan.nodes {
        for &(s, x) in &n.next {
            // In a copy, edges lead to the same copy where that has the block.
            let now = clone_of(n).map_or(s, |c| c.block(s));
            let to = block_of(&plan.nodes[x]);
            if now != to {
                redirect(f, block_of(n), now, to);
            }
        }
    }
    repair(f, &definitions(&clones));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::ICmpOp;
    use crate::testgen::{self, Build, Rng};

    /// How many branches ask for the state on the way.
    fn asks(f: &SsaFn, params: &[u64]) -> (crate::interp::End, usize) {
        let mut n = 0;
        let run = crate::interp::run_with(f, params, 100_000, |b, _| {
            n += usize::from(!matches!(f.blocks[b.index()].term, Terminator::Jump(_) | Terminator::Ret(_)));
        });
        (run.end, n)
    }

    /// `state = 0; for i in 0..n { match state { 0 => .., 1 => .. }; state = next(state, x) }` with random transitions.
    fn machine(seed: u64) -> SsaFn {
        let mut r = Rng(seed);
        let states = 2 + r.below(3) as u32;
        // 0: entry, 1: header, 2: asks, 3 + s: the states, then two blocks per state, the latch, the end.
        let arm = |s: u32| 3 + s;
        let (one, two) = (|s: u32| 3 + states + 2 * s, |s: u32| 4 + states + 2 * s);
        let (latch, end) = (3 + 3 * states, 4 + 3 * states);
        let (mut b, p) = Build::new(2, end as usize + 1);
        let ks: Vec<Val> = (0..8).map(|k| b.konst(k)).collect();
        b.jump(1);
        b.to(1);
        let (i, st, sum) = (b.phi(&[(0, ks[0])]), b.phi(&[(0, ks[r.below(states as usize)])]), b.phi(&[(0, p[1])]));
        let n = b.imm(IntBinOp::And, p[0], 63);
        b.br(ICmpOp::Ne, i, n, 2, end);
        b.to(2);
        let x = b.imm(IntBinOp::Mul, sum, 0x9E37_79B9_7F4A_7C15);
        let x = b.imm(IntBinOp::LShr, x, 60);
        let cases = (1..states).map(|s| (s as u64, BlockId(arm(s)))).collect();
        b.f.blocks[2].term = Terminator::Switch { val: st, ty: Ty::I64, default: BlockId(arm(0)), cases };
        b.to(latch);
        let (st1, sum1) = (b.phi(&[]), b.phi(&[]));
        let i1 = b.imm(IntBinOp::Add, i, 1);
        b.jump(1);
        for (phi, v) in [(i, i1), (st, st1), (sum, sum1)] {
            b.arg(phi, latch, v);
        }
        for s in 0..states {
            b.to(arm(s));
            let y = b.imm(IntBinOp::Add, sum, 3 + s as u64);
            b.br_imm(ICmpOp::ULt, x, r.next() % 16, one(s), two(s));
            for to in [one(s), two(s)] {
                b.to(to);
                // Another state, the same one, one that is computed, or an unknown one.
                let next = match r.below(6) {
                    0 => st,
                    1 => b.imm(IntBinOp::Xor, st, 1),
                    2 if seed.is_multiple_of(4) => b.imm(IntBinOp::And, sum, 1),
                    _ => ks[r.below(states as usize + 1)],
                };
                let y = b.imm(IntBinOp::Xor, y, r.next() % 100);
                b.jump(latch);
                b.arg(st1, to, next);
                b.arg(sum1, to, y);
            }
        }
        b.to(end);
        b.ret(&[sum, st]);
        b.f
    }

    #[test]
    fn machines_do_the_same_and_ask_less() {
        let (mut split, mut tame) = (0, 0);
        let (mut before, mut after) = (0, 0);
        for seed in 0..3000 {
            let f = machine(seed);
            f.verify().unwrap();
            for only_tame in [true, false] {
                let mut g = f.clone();
                let n = run(&mut g, 3, only_tame);
                g.verify().unwrap_or_else(|e| panic!("{seed}: {e}\n{}", crate::dump::text(&g)));
                testgen::same(&f, &g, seed).unwrap_or_else(|e| panic!("{seed}: {e}\n{}", crate::dump::text(&g)));
                *(if only_tame { &mut tame } else { &mut split }) += n;
                if !only_tame && n > 0 {
                    let args = [40, seed];
                    let ((a, x), (b, y)) = (asks(&f, &args), asks(&g, &args));
                    assert_eq!(a, b);
                    (before, after) = (before + x, after + y);
                }
            }
        }
        assert!(split > 2000 && tame > 100, "{split} {tame}");
        assert!(after * 3 < before * 2 + before / 4, "{before} {after}");
    }

    #[test]
    fn random_functions_do_the_same() {
        let mut split = 0;
        for seed in 0..20_000 {
            let f = testgen::function(seed);
            let mut g = f.clone();
            split += run(&mut g, 3, seed % 2 == 0);
            g.verify().unwrap_or_else(|e| panic!("{seed}: {e}"));
            testgen::same(&f, &g, seed).unwrap_or_else(|e| panic!("{seed}: {e}\n{}", crate::dump::text(&g)));
        }
        assert!(split > 50, "{split}");
    }

    /// `loop { if first { first = false } else { sum += 1 } .. }` becomes a loop that does not ask.
    #[test]
    fn a_flag_for_the_first_iteration_is_asked_for_once() {
        let (mut b, p) = Build::new(1, 6);
        let (zero, one) = (b.konst(0), b.konst(1));
        b.jump(1);
        b.to(1);
        let (i, first, sum) = (b.phi(&[(0, zero)]), b.phi(&[(0, one)]), b.phi(&[(0, zero)]));
        b.br(ICmpOp::Ne, i, p[0], 2, 5);
        b.to(2);
        b.br_imm(ICmpOp::Ne, first, 0, 4, 3);
        b.to(3);
        let more = b.imm(IntBinOp::Add, sum, 7);
        b.jump(4);
        b.to(4);
        let sum1 = b.phi(&[(2, sum), (3, more)]);
        let sum1 = b.bin(IntBinOp::Xor, sum1, i);
        let i1 = b.imm(IntBinOp::Add, i, 1);
        b.jump(1);
        for (phi, v) in [(i, i1), (first, zero), (sum, sum1)] {
            b.arg(phi, 4, v);
        }
        b.to(5);
        b.ret(&[sum]);
        let mut f = b.f.clone();
        assert_eq!(run(&mut f, 2, true), 1);
        testgen::same(&b.f, &f, 1).unwrap();
        assert_eq!(asks(&f, &[50]).1, 51, "{}", crate::dump::text(&f));
    }

    /// A counter is not a state, and neither is a value that is only a constant at first.
    #[test]
    fn counters_stay_as_they_are() {
        let (mut b, p) = Build::new(2, 5);
        let zero = b.konst(0);
        b.jump(1);
        b.to(1);
        let (i, last) = (b.phi(&[(0, zero)]), b.phi(&[(0, zero)]));
        b.br_imm(ICmpOp::Ne, i, 50, 2, 4);
        b.to(2);
        b.br_imm(ICmpOp::Eq, last, 0, 3, 3);
        b.f.blocks[2].term = Terminator::Jump(BlockId(3));
        b.to(3);
        let x = b.bin(IntBinOp::Mul, last, p[0]);
        let x = b.bin(IntBinOp::Add, x, p[1]);
        let i1 = b.imm(IntBinOp::Add, i, 1);
        b.jump(1);
        b.arg(i, 3, i1);
        b.arg(last, 3, x);
        b.to(4);
        b.ret(&[last]);
        assert_eq!(run(&mut b.f, 3, false), 0);
    }
}
