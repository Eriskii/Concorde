//! Moves pure computations to the successor that alone needs them.
//!
//! An iterator's `next` computes the next position, the element's address and the flag that says whether there is one,
//! and only then branches on that flag. On the way into the loop body the flag is known: there `p + (more as usize)` is
//! `p + 1`, and on the way out nothing of it is computed at all.
//!
//! Only instructions without an effect move, only down, and never into a loop: they run at most as often as before.

use crate::ir::{BlockId, DomTree, Inst, SsaFn, Ty, Val};
use crate::scev::Defs;

/// Where the uses of a value are, seen from the block that defines it.
#[derive(Clone, Copy, PartialEq)]
enum Need {
    Nowhere,
    /// Only behind this successor.
    In(BlockId),
    Here,
}

impl Need {
    fn add(&mut self, n: Need) {
        *self = match (*self, n) {
            (Need::Nowhere, n) | (n, Need::Nowhere) => n,
            (a, b) if a == b => a,
            _ => Need::Here,
        };
    }
}

/// Runs over `f` once. The control flow stays. Returns whether anything moved.
pub fn run(f: &mut SsaFn, dom: &DomTree, preds: &[Vec<BlockId>]) -> bool {
    // The successors of each block that only it leads to; a loop's header has a latch too.
    let nb = f.blocks.len();
    let mut below: Vec<Vec<BlockId>> = vec![Vec::new(); nb];
    let mut any = false;
    for &b in &dom.rpo {
        let mut n = 0;
        f.blocks[b.index()].term.for_each_succ(|_| n += 1);
        let block = &f.blocks[b.index()];
        if n < 2 || !block.insts.iter().any(movable) {
            continue;
        }
        block.term.for_each_succ(|s| {
            if preds[s.index()] == [b] && f.blocks[s.index()].phis.is_empty() && !below[b.index()].contains(&s) {
                below[b.index()].push(s);
                any = true;
            }
        });
    }
    if !any {
        return false;
    }

    let defs = Defs::new(f);
    let span = numbers(dom, nb);
    let mut need = vec![Need::Nowhere; f.val_ty.len()];
    // A use in `at`, for a value of another block; uses in the defining block are looked at below.
    let mut note = |v: Val, at: BlockId| {
        let b = defs.block(v);
        if b == at || b == BlockId::INVALID {
            return;
        }
        let (pre, _) = span[at.index()];
        let to = below[b.index()].iter().find(|s| (span[s.index()].0..span[s.index()].1).contains(&pre));
        need[v.index()].add(to.map_or(Need::Here, |&s| Need::In(s)));
    };
    for &b in &dom.rpo {
        let block = &f.blocks[b.index()];
        block.phis.iter().flat_map(|p| &p.args).for_each(|&(from, v)| note(v, from));
        block.insts.iter().for_each(|i| i.for_each_use(|v| note(v, b)));
        block.term.for_each_use(|v| note(v, b));
    }

    let mut changed = false;
    let mut to_phi: Vec<Val> = Vec::new();
    for &b in dom.rpo.iter().filter(|b| !below[b.index()].is_empty()) {
        // What the block's end needs: its terminator, and the phis its edges lead to.
        f.blocks[b.index()].term.for_each_use(|v| need[v.index()].add(Need::Here));
        to_phi.clear();
        f.blocks[b.index()].for_each_succ(|s| {
            let args = f.blocks[s.index()].phis.iter().flat_map(|p| &p.args);
            to_phi.extend(args.filter(|a| a.0 == b).map(|a| a.1));
        });
        to_phi.iter().for_each(|v| need[v.index()].add(Need::Here));

        let insts = std::mem::take(&mut f.blocks[b.index()].insts);
        let mut moved: Vec<(BlockId, Inst)> = Vec::new();
        let mut kept = Vec::with_capacity(insts.len());
        for inst in insts.into_iter().rev() {
            let to = match inst.dst().map(|d| need[d.index()]) {
                Some(Need::In(s)) if movable(&inst) => Need::In(s),
                _ => Need::Here,
            };
            // Operands of other blocks: this use moves within what their blocks dominate through the same successor.
            inst.for_each_use(|v| {
                if defs.block(v) == b {
                    need[v.index()].add(to);
                }
            });
            match to {
                Need::In(s) => {
                    // It stays there: where its uses are from there is not known.
                    inst.for_each_def(|v| need[v.index()] = Need::Here);
                    moved.push((s, inst));
                }
                _ => kept.push(inst),
            }
        }
        kept.reverse();
        f.blocks[b.index()].insts = kept;
        changed |= !moved.is_empty();
        moved.reverse();
        for &s in &below[b.index()] {
            let front: Vec<Inst> = moved.iter().filter(|m| m.0 == s).map(|m| m.1.clone()).collect();
            f.blocks[s.index()].insts.splice(0..0, front);
        }
    }
    changed
}

/// Per block its number in a walk of the dominator tree, and the number after its subtree.
fn numbers(dom: &DomTree, nb: usize) -> Vec<(u32, u32)> {
    let mut span = vec![(u32::MAX, 0); nb];
    let mut n = 0;
    let mut stack = vec![(BlockId::ENTRY, 0)];
    span[0].0 = 0;
    while let Some((b, i)) = stack.pop() {
        if let Some(&c) = dom.children[b.index()].get(i) {
            n += 1;
            span[c.index()].0 = n;
            stack.push((b, i + 1));
            stack.push((c, 0));
        } else {
            span[b.index()].1 = n + 1;
        }
    }
    span
}

/// Pure, with one result, and more than a constant or an address (which instruction selection makes where it is used).
fn movable(i: &Inst) -> bool {
    match *i {
        Inst::IntBin { op, .. } => !op.divides(),
        Inst::IntBinImm { ty, op, imm, .. } => !op.divides() || (ty != Ty::I128 && !op.may_trap_by(ty, imm)),
        Inst::IntUn { .. }
        | Inst::FltBin { .. }
        | Inst::FltUn { .. }
        | Inst::MAdd { .. }
        | Inst::ICmp { .. }
        | Inst::ICmpImm { .. }
        | Inst::FCmp { .. }
        | Inst::Select { .. }
        | Inst::ZExt { .. }
        | Inst::SExt { .. }
        | Inst::Trunc { .. }
        | Inst::IntToFlt { .. }
        | Inst::FltToInt { .. }
        | Inst::FpExt { .. }
        | Inst::FpTrunc { .. }
        | Inst::Bitcast { .. }
        | Inst::PtrIdx { .. } => true,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testgen;

    #[test]
    fn random_functions_do_the_same() {
        let mut moved = 0;
        for seed in 0..20_000 {
            let mut f = testgen::function(seed);
            if seed % 2 == 0 {
                crate::sccp::run(&mut f);
                crate::gvn::run(&mut f, 1);
            }
            let before = f.clone();
            let (dom, preds) = DomTree::compute_with_preds(&f);
            moved += usize::from(run(&mut f, &dom, &preds));
            if let Err(e) = testgen::same(&before, &f, seed) {
                panic!("{e}\n{}\n{}", crate::dump::text(&before), crate::dump::text(&f));
            }
        }
        assert!(moved > 1000, "{moved}");
    }

    #[test]
    fn trapping_divisions_are_not_sunk() {
        use crate::ir::{AbiReg, ICmpOp, IntBinOp, Terminator};
        let mut f = SsaFn::new(0, "sink_no_div".into());
        let b0 = f.new_block();
        let b1 = f.new_block();
        let b2 = f.new_block();
        let a = f.new_val(Ty::I64);
        let d = f.new_val(Ty::I64);
        let cond = f.new_val(Ty::I64);
        let ptr = f.new_val(Ty::Ptr);
        let q_var = f.new_val(Ty::I64);
        let q_m1 = f.new_val(Ty::I64);
        let q_safe = f.new_val(Ty::I64);
        let sum = f.new_val(Ty::I64);
        let out = f.new_val(Ty::I64);
        let one = f.new_val(Ty::I64);
        f.params = vec![
            (AbiReg::Gpr(0), Ty::I64, a),
            (AbiReg::Gpr(1), Ty::I64, d),
            (AbiReg::Gpr(2), Ty::I64, cond),
            (AbiReg::Gpr(3), Ty::Ptr, ptr),
        ];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: d, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: cond, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(3) },
            Inst::IntBin { dst: q_var, ty: Ty::I64, op: IntBinOp::UDiv, lhs: a, rhs: d },
            Inst::IntBinImm { dst: q_m1, ty: Ty::I64, op: IntBinOp::SDiv, lhs: a, imm: u64::MAX },
            Inst::IntBinImm { dst: q_safe, ty: Ty::I64, op: IntBinOp::UDiv, lhs: a, imm: 7 },
            Inst::Const { dst: one, ty: Ty::I64, val: 1 },
            Inst::Store { ty: Ty::I64, ptr, off: 0, val: one },
        ];
        f.blocks[b0.index()].term =
            Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Ne, lhs: cond, imm: 0, then_bb: b1, else_bb: b2 };
        f.blocks[b1.index()].insts = vec![
            Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: q_var, rhs: q_m1 },
            Inst::IntBin { dst: out, ty: Ty::I64, op: IntBinOp::Add, lhs: sum, rhs: q_safe },
        ];
        f.blocks[b1.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);
        f.blocks[b2.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, one)]);
        f.verify().unwrap();

        let (dom, preds) = DomTree::compute_with_preds(&f);
        assert!(run(&mut f, &dom, &preds), "safe UDiv(_, 7) should still sink");
        f.verify().unwrap();
        assert!(
            f.blocks[b0.index()].insts.iter().any(|i| matches!(i, Inst::IntBin { dst, .. } if *dst == q_var)),
            "variable UDiv must stay in b0 before Store/branch!"
        );
        assert!(
            f.blocks[b0.index()].insts.iter().any(|i| matches!(i, Inst::IntBinImm { dst, .. } if *dst == q_m1)),
            "trapping SDiv(_, -1) must stay in b0 before Store/branch!"
        );
        assert!(
            f.blocks[b1.index()].insts.iter().any(|i| matches!(i, Inst::IntBinImm { dst, .. } if *dst == q_safe)),
            "non-trapping UDiv(_, 7) should sink into b1!"
        );
    }
}
