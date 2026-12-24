//! Register allocation across calls: what [`crate::ipra`] knows about a callee goes into its `Call` instructions, and
//! what this function overwrites goes back to it.

use super::check::{clobbers, reads_writes};
use super::mir::{
    CALLER_SAVED_GPR_MASK, CALLER_SAVED_XMM_MASK, SCRATCH_GPR, SCRATCH_XMM, X64CallTarget, X64Func, X64Inst,
};
use crate::ipra::{Clobbers, RegSet};

/// The registers a call of `callee` in `caller` overwrites, caller-saved ones only: `(general, vector)`. The scratch
/// registers always count, since the passes after the allocator use them freely.
fn of_call(known: &Clobbers, caller: u32, callee: u32) -> (u16, u16) {
    let s = known.of_call(caller, callee);
    (
        (s.gpr as u16 | 1 << SCRATCH_GPR) & CALLER_SAVED_GPR_MASK,
        (s.fpr as u16 | 1 << SCRATCH_XMM) & CALLER_SAVED_XMM_MASK,
    )
}

/// Tells each direct call what its callee overwrites.
pub(super) fn narrow_calls(mf: &mut X64Func, f: u32, known: &Clobbers) {
    for inst in mf.blocks.iter_mut().flat_map(|b| &mut b.insts) {
        if let X64Inst::Call {
            target: X64CallTarget::Direct(g),
            ret_gpr_mask,
            ret_xmm_mask,
            clobber_gpr,
            clobber_xmm,
            ..
        } = inst
        {
            let (gpr, xmm) = of_call(known, f, *g);
            *clobber_gpr = gpr | *ret_gpr_mask;
            *clobber_xmm = xmm | *ret_xmm_mask;
        }
    }
}

/// The blocks from which `mf` can still return, over landing-pad edges too.
fn can_return(mf: &X64Func) -> Vec<bool> {
    let nb = mf.blocks.len();
    let mut preds = vec![vec![]; nb];
    let mut yes = vec![false; nb];
    for (b, blk) in mf.blocks.iter().enumerate() {
        let mut falls = true;
        let mut edge = |t: u32| {
            if let Some(p) = preds.get_mut(t as usize) {
                p.push(b);
            }
        };
        for inst in &blk.insts {
            match inst {
                X64Inst::Jcc { target, .. } | X64Inst::JmpFcc { target, .. } => edge(*target),
                X64Inst::Call { lpad: Some(lp), .. } => edge(*lp),
                X64Inst::Jmp(t) => {
                    edge(*t);
                    falls = false;
                }
                X64Inst::JmpTable { targets, .. } => {
                    targets.iter().for_each(|&t| edge(t));
                    falls = false;
                }
                X64Inst::Ret { .. } | X64Inst::TailCall { .. } => {
                    yes[b] = true;
                    falls = false;
                }
                X64Inst::Trap => falls = false,
                _ => {}
            }
        }
        if falls {
            edge(b as u32 + 1);
        }
    }
    let mut todo: Vec<usize> = (0..nb).filter(|&b| yes[b]).collect();
    while let Some(b) = todo.pop() {
        for &p in &preds[b] {
            if !std::mem::replace(&mut yes[p], true) {
                todo.push(p);
            }
        }
    }
    yes
}

/// The registers a call of the finished `mf` (function `f`) overwrites.
///
/// This is read off the machine instructions, not the bytes: their results, `implicit_writes` and clobber masks, and the
/// two scratch registers. So whatever else `emit.rs` borrows for an instruction it must save and restore (the rule is at
/// the top of that file); callers keep values in every register that is not in this set.
pub(super) fn overwritten(mf: &X64Func, f: u32, known: &Clobbers) -> RegSet {
    let returns = can_return(mf);
    let (mut gpr, mut xmm) = (1u16 << SCRATCH_GPR, 1u16 << SCRATCH_XMM);
    for (blk, _) in mf.blocks.iter().zip(&returns).filter(|(_, r)| **r) {
        for inst in &blk.insts {
            match inst {
                // The unwinder comes back to a landing pad with only the callee-saved registers restored.
                X64Inst::Call { lpad: Some(lp), .. } if returns.get(*lp as usize) != Some(&false) => {
                    return RegSet::ALL;
                }
                X64Inst::TailCall { target: X64CallTarget::Direct(g), .. } => {
                    let (g, x) = of_call(known, f, *g);
                    gpr |= g;
                    xmm |= x;
                }
                X64Inst::TailCall { .. } => return RegSet::ALL,
                _ => {
                    // What it destroys is in the clobber masks even where that holds one of its results.
                    let m = reads_writes(inst).1 | clobbers(inst);
                    gpr |= m as u16 | inst.clobber_gpr_mask();
                    xmm |= (m >> 16) as u16 | inst.clobber_xmm_mask();
                }
            }
        }
    }
    // Callee-saved registers are restored before the return.
    RegSet { gpr: (gpr & CALLER_SAVED_GPR_MASK) as u32, fpr: xmm as u32 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ipra::{Calls, Order};
    use crate::ir::{AbiReg, CallInfo, CallTarget, FltBinOp, Inst, IntBinOp, SsaFn, Terminator, Ty, Val};
    use crate::x64::mir::{CALLEE_SAVED_GPR_MASK, RAX, RCX};
    use crate::x64::{X64Target, isel, regalloc};

    /// Function 0 calls function 1, which overwrites `set`.
    fn known(set: RegSet) -> Clobbers {
        let calls = [Calls { all: vec![1], returning: vec![1], unknown: false }, Calls::default()];
        let c = Clobbers::new(&Order::new(&calls), vec![0, 1]);
        c.publish(1, set);
        c
    }

    fn call(args: Vec<(AbiReg, Ty, Val)>, rets: Vec<(AbiReg, Ty, Val)>, lpad: Option<crate::ir::BlockId>) -> Inst {
        Inst::Call(Box::new(CallInfo { target: CallTarget::Direct(1), args, rets, lpad, lpad_catch: true }))
    }

    /// `f(a: i64, x: f64) { let r = g(a); (r + a, x + x) }`, or with a landing pad that returns `a` instead.
    fn caller(with_pad: bool) -> SsaFn {
        let mut f = SsaFn::new(0, "caller".into());
        let (b0, b1) = (f.new_block(), f.new_block());
        let (a, x) = (f.new_val(Ty::I64), f.new_val(Ty::F64));
        let (r, s, y) = (f.new_val(Ty::I64), f.new_val(Ty::I64), f.new_val(Ty::F64));
        f.params = vec![(AbiReg::Gpr(0), Ty::I64, a), (AbiReg::Fpr(0), Ty::F64, x)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: x, ty: Ty::F64, reg: AbiReg::Fpr(0) },
            call(vec![(AbiReg::Gpr(0), Ty::I64, a)], vec![(AbiReg::Gpr(0), Ty::I64, r)], with_pad.then_some(b1)),
            Inst::IntBin { dst: s, ty: Ty::I64, op: IntBinOp::Add, lhs: r, rhs: a },
            Inst::FltBin { dst: y, ty: Ty::F64, op: FltBinOp::FAdd, lhs: x, rhs: x },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, s), (AbiReg::Fpr(0), Ty::F64, y)]);
        f.blocks[b1.index()].term = if with_pad {
            Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, a), (AbiReg::Fpr(0), Ty::F64, x)])
        } else {
            Terminator::Trap
        };
        f
    }

    fn compile(f: &SsaFn, known: &Clobbers) -> X64Func {
        let mut mf = isel::select_fn(f, &X64Target::LINUX).expect("selected");
        narrow_calls(&mut mf, 0, known);
        assert!(regalloc::allocate(&mut mf));
        crate::x64::peep::run(&mut mf);
        assert_eq!(crate::x64::check::undefined_read(&mf), None);
        mf
    }

    fn spills(mf: &X64Func) -> bool {
        let spill = |i: &X64Inst| matches!(i, X64Inst::Store { mem: crate::x64::mir::X64Mem::Spill { .. }, .. });
        mf.blocks.iter().flat_map(|b| &b.insts).any(spill)
    }

    #[test]
    fn values_stay_in_registers_the_callee_leaves_alone() {
        // The callee overwrites rax, rdi and xmm0 only.
        let mf = compile(&caller(false), &known(RegSet { gpr: 1 << 0 | 1 << 7, fpr: 1 }));
        assert_eq!(mf.saved_gpr_mask, 0, "no callee-saved register is needed");
        assert!(!spills(&mf), "neither value goes through the stack");
    }

    #[test]
    fn an_unknown_callee_overwrites_everything() {
        let mf = compile(&caller(false), &known(RegSet::ALL));
        assert_ne!(mf.saved_gpr_mask, 0);
        assert!(spills(&mf), "no vector register survives");
    }

    #[test]
    fn values_a_landing_pad_reads_do_not_rely_on_the_callee() {
        let mf = compile(&caller(true), &known(RegSet { gpr: 1 << RAX, fpr: 0 }));
        assert_ne!(mf.saved_gpr_mask, 0, "the unwinder restores callee-saved registers only");
        assert!(spills(&mf));
    }

    #[test]
    fn a_function_that_catches_a_panic_and_returns_overwrites_everything() {
        let k = known(RegSet { gpr: 1 << RAX, fpr: 0 });
        assert_eq!(overwritten(&compile(&caller(true), &k), 0, &k), RegSet::ALL);
        let set = overwritten(&compile(&caller(false), &k), 0, &k);
        assert_ne!(set, RegSet::ALL);
        assert_ne!(set.gpr & 1 << RAX, 0, "its result");
        assert_eq!(set.gpr & CALLEE_SAVED_GPR_MASK as u32, 0, "restored before the return");
        assert_ne!(set.gpr & 1 << SCRATCH_GPR, 0);
    }

    #[test]
    fn blocks_that_only_panic_do_not_count() {
        let mut mf = compile(&caller(false), &known(RegSet { gpr: 1 << RAX, fpr: 0 }));
        let k = known(RegSet::NONE);
        let before = overwritten(&mf, 0, &k);
        let cold = mf.blocks.iter().position(|b| matches!(b.insts[..], [X64Inst::Trap])).expect("the panic block");
        mf.blocks[cold]
            .insts
            .insert(0, X64Inst::MovImm { dst: super::super::mir::X64Reg::phys(RCX), is64: false, val: 1 });
        assert_eq!(overwritten(&mf, 0, &k), before);
    }
}
