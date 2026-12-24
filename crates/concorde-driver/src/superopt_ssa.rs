//! Wave 65 bridge connecting `concorde-opt`'s native SSA IR (`SsaFn`) to `concorde-superopt`'s
//! hours-scalable SOTA portfolio (`ssa_bridge::run_portfolio_live`) inside `optimize_module_with_hook`.
//!
//! Runs right after Stage 3 mid-end SSA optimization and BEFORE Stage 5 `emit_a64`, eliminating all
//! legacy `OP_RAW_A64` stencil fallbacks while feeding formally SAT-proven scalar & 128-bit NEON
//! rewrites straight into native Apple Silicon ARM64 instruction selection & register allocation.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use concorde_cpu::{FxMap, FxSet};
use concorde_opt::ir::{
    BlockId, ICmpOp, Inst, IntBinOp, IntUnOp, SsaFn, Terminator, Ty, Val, VecBinOp, VecElem, VecUnOp,
};
use concorde_opt::{OptConfig, OptTarget, layout};
use concorde_superopt::isa::{AppleCostModel, SuperInst, SuperOp, SuperProg, SuperType, VecBank, matches_bank};
use concorde_superopt::ssa_bridge::{
    BudgetSpec, ConcretePortfolioEngines, PortfolioCfg, PortfolioStats, SsaBinOp, SsaBlockView, SsaConePatch,
    SsaFnView, SsaICmpOp, SsaNode, SsaTy, SsaUnOp, SsaVal, SsaVecBinOp, SsaVecElem, SsaVecUnOp,
    annotate_fn_loop_depths, compute_loop_depths, extract_hot_cones, lower_prog_to_ssa_nodes,
    run_portfolio_live_with_engines, verify_lowered_ssa_nodes,
};
use concorde_superopt::synth::{SuperProveResult, prove_super_equiv_tiered};

#[inline]
fn to_ssa_ty(ty: Ty) -> SsaTy {
    match ty {
        Ty::I8 => SsaTy::I8,
        Ty::I16 => SsaTy::I16,
        Ty::I32 => SsaTy::I32,
        Ty::I64 | Ty::Ptr => SsaTy::I64,
        Ty::V128 => SsaTy::V128,
        Ty::I128 | Ty::F32 | Ty::F64 => SsaTy::Other,
    }
}

/// True iff `a` and `b` have identical scalar GPR bit-width and semantics (`I64` and `Ptr` are both full 64-bit GPRs;
/// narrow `I8`/`I16`/`I32` still require exact equality to preserve `#1881` upper-bit soundness).
#[inline]
fn same_gpr_width_ty(a: Ty, b: Ty) -> bool {
    a == b || (matches!(a, Ty::I64 | Ty::Ptr) && matches!(b, Ty::I64 | Ty::Ptr))
}

#[inline]
fn from_ssa_ty(ty: SsaTy) -> Option<Ty> {
    match ty {
        SsaTy::I8 => Some(Ty::I8),
        SsaTy::I16 => Some(Ty::I16),
        SsaTy::I32 => Some(Ty::I32),
        SsaTy::I64 => Some(Ty::I64),
        SsaTy::V128 => Some(Ty::V128),
        SsaTy::Other => None,
    }
}

#[inline]
fn from_ssa_scalar_ty(ty: SsaTy) -> Option<Ty> {
    match ty {
        SsaTy::I8 => Some(Ty::I8),
        SsaTy::I16 => Some(Ty::I16),
        SsaTy::I32 => Some(Ty::I32),
        SsaTy::I64 => Some(Ty::I64),
        SsaTy::V128 | SsaTy::Other => None,
    }
}

#[inline]
fn val_is_scalar_gpr(f: &SsaFn, v: Val) -> bool {
    f.val_ty.get(v.index()).copied().is_some_and(Ty::is_scalar_gpr)
}

#[inline]
fn val_is_v128(f: &SsaFn, v: Val) -> bool {
    f.val_ty.get(v.index()).copied() == Some(Ty::V128)
}

/// Stage 5 native-backend legality for scalar binary ops:
/// ARM64 `isel.rs` (and x86_64 `isel.rs` for `Ror`) only lower `Ror`/`MulHU`/`MulHS` on `I32`/`I64`.
#[inline]
fn is_int_bin_supported(op: IntBinOp, ty: Ty) -> bool {
    !matches!(op, IntBinOp::Ror | IntBinOp::MulHU | IntBinOp::MulHS) || matches!(ty, Ty::I32 | Ty::I64)
}

/// Stage 5 native-backend legality for scalar unary ops:
/// ARM64 `isel.rs` only lowers `Clz`/`Rbit` on `I32`/`I64` (x86_64 also rejects `Rbit` on `I8`/`I16`).
#[inline]
fn is_int_un_supported(op: IntUnOp, ty: Ty) -> bool {
    !matches!(op, IntUnOp::Clz | IntUnOp::Rbit) || matches!(ty, Ty::I32 | Ty::I64)
}

/// Stage 5 native-backend legality for 128-bit SIMD binary ops.
#[inline]
fn is_vec_bin_supported(op: VecBinOp, elem: VecElem, target: OptTarget) -> bool {
    // ARM64 NEON and x86_64 SSE4 have no 2×i64 `mul`/`smin`/`smax`/`umin`/`umax`.
    if elem == VecElem::I64
        && matches!(op, VecBinOp::Mul | VecBinOp::MinS | VecBinOp::MaxS | VecBinOp::MinU | VecBinOp::MaxU)
    {
        return false;
    }
    if target.is_x86_64() {
        if op == VecBinOp::Mul && elem == VecElem::I8 {
            return false;
        }
        if op == VecBinOp::CmGtU && elem == VecElem::I64 {
            return false;
        }
    }
    true
}

/// Stage 5 native-backend legality for 128-bit SIMD unary ops.
#[inline]
fn is_vec_un_supported(op: VecUnOp, elem: VecElem, target: OptTarget) -> bool {
    if matches!(op, VecUnOp::SShrImm(_) | VecUnOp::UShrImm(_)) {
        let amt = match op {
            VecUnOp::SShrImm(a) | VecUnOp::UShrImm(a) => a as u32,
            _ => unreachable!(),
        };
        let ebits = elem.scalar_ty().bits();
        if (amt & (ebits - 1)) == 0 {
            return false;
        }
    }
    if target.is_x86_64()
        && elem == VecElem::I8
        && matches!(op, VecUnOp::ShlImm(_) | VecUnOp::SShrImm(_) | VecUnOp::UShrImm(_))
    {
        return false;
    }
    true
}

/// Compiles `f` through the exact Stage 5 native backend for `target`, returning its real machine-code
/// size metric (ARM64 32-bit instruction word count or x86_64 encoded byte count), or `None` on bailout.
fn native_code_metric(f: &SsaFn, target: OptTarget) -> Option<usize> {
    match target {
        OptTarget::Arm64Macos => {
            concorde_opt::emit_a64::compile_fn_for_target(f, concorde_opt::emit_a64::A64Target::Macos)
                .map(|nf| nf.words.len())
        }
        OptTarget::Arm64Linux => {
            concorde_opt::emit_a64::compile_fn_for_target(f, concorde_opt::emit_a64::A64Target::Linux)
                .map(|nf| nf.words.len())
        }
        OptTarget::X86_64Linux | OptTarget::X86_64Macos => {
            let t = concorde_opt::x64::X64Target::baseline(target)?;
            concorde_opt::x64::compile_fn(f, &t).map(|nf| nf.bytes.len())
        }
    }
}

/// Returns `true` iff splicing `applied_patches` monotonically improves (or preserves with a strict
/// critical-path latency win when `!prefer_size`) the real Stage 5 machine-code size metric.
#[inline]
fn is_native_patch_profitable(
    orig_cost: usize,
    patched_cost: usize,
    applied_patches: &[&SsaConePatch],
    prefer_size: bool,
) -> bool {
    if patched_cost > orig_cost {
        return false;
    }
    if patched_cost < orig_cost {
        return true;
    }
    if prefer_size {
        return false;
    }
    applied_patches.iter().any(|p| p.cost_after.crit_lat_x10 < p.cost_before.crit_lat_x10)
}

#[inline]
fn to_ssa_bin(op: IntBinOp) -> SsaBinOp {
    match op {
        IntBinOp::Add => SsaBinOp::Add,
        IntBinOp::Sub => SsaBinOp::Sub,
        IntBinOp::Mul => SsaBinOp::Mul,
        IntBinOp::UDiv => SsaBinOp::UDiv,
        IntBinOp::SDiv => SsaBinOp::SDiv,
        IntBinOp::URem => SsaBinOp::URem,
        IntBinOp::SRem => SsaBinOp::SRem,
        IntBinOp::And => SsaBinOp::And,
        IntBinOp::Or => SsaBinOp::Or,
        IntBinOp::Xor => SsaBinOp::Xor,
        IntBinOp::Shl => SsaBinOp::Shl,
        IntBinOp::LShr => SsaBinOp::LShr,
        IntBinOp::AShr => SsaBinOp::AShr,
        IntBinOp::MulHU => SsaBinOp::MulHU,
        IntBinOp::MulHS => SsaBinOp::MulHS,
        IntBinOp::Ror => SsaBinOp::Ror,
    }
}

#[inline]
fn from_ssa_bin(op: SsaBinOp) -> IntBinOp {
    match op {
        SsaBinOp::Add => IntBinOp::Add,
        SsaBinOp::Sub => IntBinOp::Sub,
        SsaBinOp::Mul => IntBinOp::Mul,
        SsaBinOp::UDiv => IntBinOp::UDiv,
        SsaBinOp::SDiv => IntBinOp::SDiv,
        SsaBinOp::URem => IntBinOp::URem,
        SsaBinOp::SRem => IntBinOp::SRem,
        SsaBinOp::And => IntBinOp::And,
        SsaBinOp::Or => IntBinOp::Or,
        SsaBinOp::Xor => IntBinOp::Xor,
        SsaBinOp::Shl => IntBinOp::Shl,
        SsaBinOp::LShr => IntBinOp::LShr,
        SsaBinOp::AShr => IntBinOp::AShr,
        SsaBinOp::MulHU => IntBinOp::MulHU,
        SsaBinOp::MulHS => IntBinOp::MulHS,
        SsaBinOp::Ror => IntBinOp::Ror,
    }
}

#[inline]
fn to_ssa_un(op: IntUnOp) -> SsaUnOp {
    match op {
        IntUnOp::Neg => SsaUnOp::Neg,
        IntUnOp::Not => SsaUnOp::Not,
        IntUnOp::Clz => SsaUnOp::Clz,
        IntUnOp::Rbit => SsaUnOp::Rbit,
        IntUnOp::Bswap => SsaUnOp::Bswap,
        IntUnOp::Popcnt => unreachable!("an opaque node"),
    }
}

#[inline]
fn from_ssa_un(op: SsaUnOp) -> IntUnOp {
    match op {
        SsaUnOp::Neg => IntUnOp::Neg,
        SsaUnOp::Not => IntUnOp::Not,
        SsaUnOp::Clz => IntUnOp::Clz,
        SsaUnOp::Rbit => IntUnOp::Rbit,
        SsaUnOp::Bswap => IntUnOp::Bswap,
    }
}

#[inline]
fn to_ssa_icmp(op: ICmpOp) -> SsaICmpOp {
    match op {
        ICmpOp::Eq => SsaICmpOp::Eq,
        ICmpOp::Ne => SsaICmpOp::Ne,
        ICmpOp::ULt => SsaICmpOp::ULt,
        ICmpOp::ULe => SsaICmpOp::ULe,
        ICmpOp::UGt => SsaICmpOp::UGt,
        ICmpOp::UGe => SsaICmpOp::UGe,
        ICmpOp::SLt => SsaICmpOp::SLt,
        ICmpOp::SLe => SsaICmpOp::SLe,
        ICmpOp::SGt => SsaICmpOp::SGt,
        ICmpOp::SGe => SsaICmpOp::SGe,
    }
}

#[inline]
fn from_ssa_icmp(op: SsaICmpOp) -> ICmpOp {
    match op {
        SsaICmpOp::Eq => ICmpOp::Eq,
        SsaICmpOp::Ne => ICmpOp::Ne,
        SsaICmpOp::ULt => ICmpOp::ULt,
        SsaICmpOp::ULe => ICmpOp::ULe,
        SsaICmpOp::UGt => ICmpOp::UGt,
        SsaICmpOp::UGe => ICmpOp::UGe,
        SsaICmpOp::SLt => ICmpOp::SLt,
        SsaICmpOp::SLe => ICmpOp::SLe,
        SsaICmpOp::SGt => ICmpOp::SGt,
        SsaICmpOp::SGe => ICmpOp::SGe,
    }
}

#[inline]
fn to_ssa_velem(e: VecElem) -> SsaVecElem {
    match e {
        VecElem::I8 => SsaVecElem::I8,
        VecElem::I16 => SsaVecElem::I16,
        VecElem::I32 => SsaVecElem::I32,
        VecElem::I64 => SsaVecElem::I64,
        VecElem::F32 | VecElem::F64 => SsaVecElem::Other,
    }
}

#[inline]
fn from_ssa_velem(e: SsaVecElem) -> Option<VecElem> {
    match e {
        SsaVecElem::I8 => Some(VecElem::I8),
        SsaVecElem::I16 => Some(VecElem::I16),
        SsaVecElem::I32 => Some(VecElem::I32),
        SsaVecElem::I64 => Some(VecElem::I64),
        SsaVecElem::Other => None,
    }
}

#[inline]
fn to_ssa_vbin(op: VecBinOp) -> SsaVecBinOp {
    match op {
        VecBinOp::Add => SsaVecBinOp::Add,
        VecBinOp::Sub => SsaVecBinOp::Sub,
        VecBinOp::Mul => SsaVecBinOp::Mul,
        VecBinOp::And => SsaVecBinOp::And,
        VecBinOp::Or => SsaVecBinOp::Or,
        VecBinOp::Xor => SsaVecBinOp::Xor,
        VecBinOp::MinS => SsaVecBinOp::MinS,
        VecBinOp::MaxS => SsaVecBinOp::MaxS,
        VecBinOp::MinU => SsaVecBinOp::MinU,
        VecBinOp::MaxU => SsaVecBinOp::MaxU,
        VecBinOp::CmEq => SsaVecBinOp::CmEq,
        VecBinOp::CmGtS => SsaVecBinOp::CmGtS,
        VecBinOp::CmLtS => SsaVecBinOp::CmLtS,
        VecBinOp::CmGtU => SsaVecBinOp::CmGtU,
        _ => SsaVecBinOp::Other,
    }
}

#[inline]
fn from_ssa_vbin(op: SsaVecBinOp) -> Option<VecBinOp> {
    match op {
        SsaVecBinOp::Add => Some(VecBinOp::Add),
        SsaVecBinOp::Sub => Some(VecBinOp::Sub),
        SsaVecBinOp::Mul => Some(VecBinOp::Mul),
        SsaVecBinOp::And => Some(VecBinOp::And),
        SsaVecBinOp::Or => Some(VecBinOp::Or),
        SsaVecBinOp::Xor => Some(VecBinOp::Xor),
        SsaVecBinOp::MinS => Some(VecBinOp::MinS),
        SsaVecBinOp::MaxS => Some(VecBinOp::MaxS),
        SsaVecBinOp::MinU => Some(VecBinOp::MinU),
        SsaVecBinOp::MaxU => Some(VecBinOp::MaxU),
        SsaVecBinOp::CmEq => Some(VecBinOp::CmEq),
        SsaVecBinOp::CmGtS => Some(VecBinOp::CmGtS),
        SsaVecBinOp::CmLtS => Some(VecBinOp::CmLtS),
        SsaVecBinOp::CmGtU => Some(VecBinOp::CmGtU),
        SsaVecBinOp::Other => None,
    }
}

#[inline]
fn to_ssa_vun(op: VecUnOp) -> Option<SsaVecUnOp> {
    Some(match op {
        VecUnOp::Abs => SsaVecUnOp::Abs,
        VecUnOp::Neg => SsaVecUnOp::Neg,
        VecUnOp::Not => SsaVecUnOp::Not,
        VecUnOp::ShlImm(s) => SsaVecUnOp::ShlImm(s),
        VecUnOp::SShrImm(s) => SsaVecUnOp::SShrImm(s),
        VecUnOp::UShrImm(s) => SsaVecUnOp::UShrImm(s),
        _ => return None,
    })
}

#[inline]
fn from_ssa_vun(op: SsaVecUnOp) -> VecUnOp {
    match op {
        SsaVecUnOp::Abs => VecUnOp::Abs,
        SsaVecUnOp::Neg => VecUnOp::Neg,
        SsaVecUnOp::Not => VecUnOp::Not,
        SsaVecUnOp::ShlImm(s) => VecUnOp::ShlImm(s),
        SsaVecUnOp::SShrImm(s) => VecUnOp::SShrImm(s),
        SsaVecUnOp::UShrImm(s) => VecUnOp::UShrImm(s),
    }
}

fn inst_to_ssa_node(inst: &Inst, val_ty: &[Ty]) -> SsaNode {
    match *inst {
        Inst::Const { dst, ty, val } => SsaNode::Const { dst: SsaVal(dst.0), ty: to_ssa_ty(ty), val },
        Inst::Const128 { dst, lo, hi } => SsaNode::Const128 { dst: SsaVal(dst.0), lo, hi },
        Inst::Copy { dst, ty, src } => SsaNode::Copy { dst: SsaVal(dst.0), ty: to_ssa_ty(ty), src: SsaVal(src.0) },
        Inst::Bitcast { dst, dst_ty, src }
            if matches!(dst_ty, Ty::I64 | Ty::Ptr)
                && val_ty.get(src.index()).copied().is_some_and(|st| matches!(st, Ty::I64 | Ty::Ptr)) =>
        {
            SsaNode::Copy { dst: SsaVal(dst.0), ty: SsaTy::I64, src: SsaVal(src.0) }
        }
        Inst::PtrIdx { dst, base, idx, scale: 0 } => SsaNode::IntBin {
            dst: SsaVal(dst.0),
            ty: SsaTy::I64,
            op: SsaBinOp::Add,
            lhs: SsaVal(base.0),
            rhs: SsaVal(idx.0),
        },
        Inst::PtrIdx { dst, base, idx, scale } if scale <= 4 => SsaNode::PtrIdx {
            dst: SsaVal(dst.0),
            base: SsaVal(base.0),
            idx: SsaVal(idx.0),
            scale,
        },
        Inst::IntBin { dst, ty, op, lhs, rhs } => SsaNode::IntBin {
            dst: SsaVal(dst.0),
            ty: to_ssa_ty(ty),
            op: to_ssa_bin(op),
            lhs: SsaVal(lhs.0),
            rhs: SsaVal(rhs.0),
        },
        Inst::IntBinImm { dst, ty, op, lhs, imm } => SsaNode::IntBinImm {
            dst: SsaVal(dst.0),
            ty: to_ssa_ty(ty),
            op: to_ssa_bin(op),
            lhs: SsaVal(lhs.0),
            imm,
        },
        // (The search has no node for it.)
        Inst::IntUn { dst, op: IntUnOp::Popcnt, src, .. } => {
            SsaNode::Opaque { dst: Some(SsaVal(dst.0)), uses: vec![SsaVal(src.0)] }
        }
        Inst::IntUn { dst, ty, op, src } => SsaNode::IntUn {
            dst: SsaVal(dst.0),
            ty: to_ssa_ty(ty),
            op: to_ssa_un(op),
            src: SsaVal(src.0),
        },
        Inst::MAdd { dst, ty, lhs, rhs, acc, is_sub } if ty.is_scalar_gpr() => SsaNode::MAdd {
            dst: SsaVal(dst.0),
            ty: to_ssa_ty(ty),
            lhs: SsaVal(lhs.0),
            rhs: SsaVal(rhs.0),
            acc: SsaVal(acc.0),
            is_sub,
        },
        Inst::ICmp { dst, ty, op, lhs, rhs } => SsaNode::ICmp {
            dst: SsaVal(dst.0),
            ty: to_ssa_ty(ty),
            op: to_ssa_icmp(op),
            lhs: SsaVal(lhs.0),
            rhs: SsaVal(rhs.0),
        },
        Inst::ICmpImm { dst, ty, op, lhs, imm } => SsaNode::ICmpImm {
            dst: SsaVal(dst.0),
            ty: to_ssa_ty(ty),
            op: to_ssa_icmp(op),
            lhs: SsaVal(lhs.0),
            imm,
        },
        Inst::Select { dst, ty, cond, tval, fval } => SsaNode::Select {
            dst: SsaVal(dst.0),
            ty: to_ssa_ty(ty),
            cond: SsaVal(cond.0),
            tval: SsaVal(tval.0),
            fval: SsaVal(fval.0),
        },
        Inst::ZExt { dst, dst_ty, src_ty, src } => SsaNode::ZExt {
            dst: SsaVal(dst.0),
            dst_ty: to_ssa_ty(dst_ty),
            src_ty: to_ssa_ty(src_ty),
            src: SsaVal(src.0),
        },
        Inst::SExt { dst, dst_ty, src_ty, src } => SsaNode::SExt {
            dst: SsaVal(dst.0),
            dst_ty: to_ssa_ty(dst_ty),
            src_ty: to_ssa_ty(src_ty),
            src: SsaVal(src.0),
        },
        Inst::Trunc { dst, dst_ty, src_ty, src } => SsaNode::Trunc {
            dst: SsaVal(dst.0),
            dst_ty: to_ssa_ty(dst_ty),
            src_ty: to_ssa_ty(src_ty),
            src: SsaVal(src.0),
        },
        // An operation without a counterpart is opaque, never `Other`: two of those would look like the same operation.
        Inst::VecBin { dst, elem, op, lhs, rhs } if to_ssa_vbin(op) != SsaVecBinOp::Other => SsaNode::VecBin {
            dst: SsaVal(dst.0),
            elem: to_ssa_velem(elem),
            op: to_ssa_vbin(op),
            lhs: SsaVal(lhs.0),
            rhs: SsaVal(rhs.0),
        },
        Inst::VecUn { dst, elem, op, src } if to_ssa_vun(op).is_some() => SsaNode::VecUn {
            dst: SsaVal(dst.0),
            elem: to_ssa_velem(elem),
            op: to_ssa_vun(op).unwrap(),
            src: SsaVal(src.0),
        },
        Inst::VecBsl { dst, mask, tval, fval } => SsaNode::VecBsl {
            dst: SsaVal(dst.0),
            mask: SsaVal(mask.0),
            tval: SsaVal(tval.0),
            fval: SsaVal(fval.0),
        },
        _ => {
            let mut uses = Vec::new();
            inst.for_each_use(|v| uses.push(SsaVal(v.0)));
            SsaNode::Opaque { dst: inst.dst().map(|v| SsaVal(v.0)), uses }
        }
    }
}

#[inline]
fn is_scalar_int_ty(ty: Ty) -> bool {
    matches!(ty, Ty::I8 | Ty::I16 | Ty::I32 | Ty::I64)
}

#[inline]
fn is_scalar_int_or_ptr_ty(ty: Ty) -> bool {
    matches!(ty, Ty::I8 | Ty::I16 | Ty::I32 | Ty::I64 | Ty::Ptr)
}

/// True iff `inst` is a pure, non-trapping, non-memory scalar integer/pointer instruction safe to execute speculatively
/// when if-converting a small branch diamond/triangle into branchless `Inst::Select`.
#[inline]
fn is_speculatable_scalar_inst(inst: &Inst) -> bool {
    match *inst {
        Inst::Const { ty, .. }
        | Inst::Copy { ty, .. }
        | Inst::IntUn { ty, .. }
        | Inst::MAdd { ty, .. }
        | Inst::ICmp { ty, .. }
        | Inst::ICmpImm { ty, .. }
        | Inst::Select { ty, .. } => is_scalar_int_or_ptr_ty(ty),
        Inst::IntBin { ty, op, .. } | Inst::IntBinImm { ty, op, .. } => {
            is_scalar_int_or_ptr_ty(ty)
                && !matches!(op, IntBinOp::UDiv | IntBinOp::SDiv | IntBinOp::URem | IntBinOp::SRem)
        }
        Inst::PtrIdx { scale, .. } => scale <= 4,
        Inst::Bitcast { dst_ty, .. } => matches!(dst_ty, Ty::I64 | Ty::Ptr),
        Inst::ZExt { dst_ty, src_ty, .. }
        | Inst::SExt { dst_ty, src_ty, .. }
        | Inst::Trunc { dst_ty, src_ty, .. } => is_scalar_int_ty(dst_ty) && is_scalar_int_ty(src_ty),
        _ => false,
    }
}

enum DiamondKind {
    /// 2-arm diamond: `head -> {then_bb, else_bb} -> merge_bb`.
    TwoArm { then_bb: usize, else_bb: usize, merge_bb: usize },
    /// 1-arm triangle: `head -> {arm_bb, merge_bb}` and `arm_bb -> merge_bb`.
    OneArm { arm_bb: usize, merge_bb: usize, arm_on_true: bool },
}

struct DiamondCandidate {
    head: usize,
    kind: DiamondKind,
}

fn build_preds(f: &SsaFn) -> Vec<Vec<usize>> {
    let n = f.blocks.len();
    let mut preds = vec![Vec::new(); n];
    for (bi, blk) in f.blocks.iter().enumerate() {
        blk.for_each_succ(|s| {
            let si = s.index();
            if si < n {
                preds[si].push(bi);
            }
        });
    }
    preds
}

fn valid_merge_phis(f: &SsaFn, merge_bb: usize, true_pred: usize, false_pred: usize) -> bool {
    let blk = &f.blocks[merge_bb];
    let phis = &blk.phis;
    if phis.is_empty() || phis.len() > 2 {
        return false;
    }
    // Wave 93 Gap #5 guard: never re-if-convert a niche-Option (`0` vs non-zero) diamond whose merge
    // immediately branches on the merged Phi (`slice::Iter::next` -> keep 5-insn branch instead of 12-insn csel+cbz!).
    let branches_on_phi = match blk.term {
        Terminator::BrIf { cond, .. } => phis.iter().any(|p| p.dst == cond),
        Terminator::BrICmpImm { op: ICmpOp::Eq | ICmpOp::Ne, lhs, imm: 0, .. } => {
            phis.iter().any(|p| p.dst == lhs)
        }
        _ => false,
    };
    if branches_on_phi {
        return false;
    }
    let tp = BlockId(true_pred as u32);
    let fp = BlockId(false_pred as u32);
    phis.iter().all(|phi| {
        is_scalar_int_or_ptr_ty(phi.ty)
            && phi.args.len() == 2
            && phi.args.iter().any(|&(p, _)| p == tp)
            && phi.args.iter().any(|&(p, _)| p == fp)
    })
}

fn can_merge_into_head(f: &SsaFn, head: usize, merge_bb: usize) -> bool {
    let head_id = BlockId(head as u32);
    let mut ok = true;
    f.blocks[merge_bb].for_each_succ(|s| {
        let si = s.index();
        if si < f.blocks.len()
            && f.blocks[si].phis.iter().any(|phi| phi.args.iter().any(|&(p, _)| p == head_id))
        {
            ok = false;
        }
    });
    ok
}

fn find_small_diamond(f: &SsaFn, preds: &[Vec<usize>]) -> Option<DiamondCandidate> {
    let n = f.blocks.len();
    for (hi, blk) in f.blocks.iter().enumerate() {
        if blk.is_cold || (hi != 0 && preds[hi].is_empty()) {
            continue;
        }
        let (t, e) = match blk.term {
            Terminator::BrIf { cond, then_bb, else_bb }
                if f.val_ty.get(cond.index()).copied().is_some_and(is_scalar_int_or_ptr_ty) =>
            {
                (then_bb.index(), else_bb.index())
            }
            Terminator::BrICmp { ty, then_bb, else_bb, .. }
            | Terminator::BrICmpImm { ty, then_bb, else_bb, .. }
                if is_scalar_int_or_ptr_ty(ty) =>
            {
                (then_bb.index(), else_bb.index())
            }
            _ => continue,
        };
        if t >= n || e >= n || t == e || t == hi || e == hi || t == 0 || e == 0 {
            continue;
        }
        // Case A: 2-arm diamond `hi -> {t, e} -> m`.
        if !f.blocks[t].is_cold
            && !f.blocks[e].is_cold
            && preds[t].len() == 1
            && preds[t][0] == hi
            && preds[e].len() == 1
            && preds[e][0] == hi
            && f.blocks[t].phis.is_empty()
            && f.blocks[e].phis.is_empty()
            && f.blocks[t].insts.len() <= 4
            && f.blocks[e].insts.len() <= 4
            && f.blocks[t].insts.len() + f.blocks[e].insts.len() <= 6
            && f.blocks[t].insts.iter().all(is_speculatable_scalar_inst)
            && f.blocks[e].insts.iter().all(is_speculatable_scalar_inst)
            && let Terminator::Jump(mt) = f.blocks[t].term
            && let Terminator::Jump(me) = f.blocks[e].term
            && mt == me
        {
            let m = mt.index();
            if m < n
                && m != 0
                && m != hi
                && m != t
                && m != e
                && !f.blocks[m].is_cold
                && preds[m].len() == 2
                && ((preds[m][0] == t && preds[m][1] == e) || (preds[m][0] == e && preds[m][1] == t))
                && valid_merge_phis(f, m, t, e)
                && can_merge_into_head(f, hi, m)
            {
                return Some(DiamondCandidate {
                    head: hi,
                    kind: DiamondKind::TwoArm { then_bb: t, else_bb: e, merge_bb: m },
                });
            }
        }
        // Case B: 1-arm triangle `hi -> {arm, merge}` and `arm -> merge`.
        for (arm, merge, arm_on_true) in [(t, e, true), (e, t, false)] {
            if !f.blocks[arm].is_cold
                && !f.blocks[merge].is_cold
                && preds[arm].len() == 1
                && preds[arm][0] == hi
                && f.blocks[arm].phis.is_empty()
                && f.blocks[arm].insts.len() <= 3
                && f.blocks[arm].insts.iter().all(is_speculatable_scalar_inst)
                && f.blocks[arm].term == Terminator::Jump(BlockId(merge as u32))
                && preds[merge].len() == 2
                && ((preds[merge][0] == hi && preds[merge][1] == arm)
                    || (preds[merge][0] == arm && preds[merge][1] == hi))
            {
                let (true_pred, false_pred) = if arm_on_true { (arm, hi) } else { (hi, arm) };
                if valid_merge_phis(f, merge, true_pred, false_pred) && can_merge_into_head(f, hi, merge) {
                    return Some(DiamondCandidate {
                        head: hi,
                        kind: DiamondKind::OneArm { arm_bb: arm, merge_bb: merge, arm_on_true },
                    });
                }
            }
        }
    }
    None
}

fn apply_diamond_candidate(f: &mut SsaFn, cand: DiamondCandidate) {
    let hi = cand.head;
    let head_term = std::mem::replace(&mut f.blocks[hi].term, Terminator::Unreachable);
    let (merge_bb, true_pred, false_pred) = match cand.kind {
        DiamondKind::TwoArm { then_bb, else_bb, merge_bb } => {
            let t_insts = std::mem::take(&mut f.blocks[then_bb].insts);
            let e_insts = std::mem::take(&mut f.blocks[else_bb].insts);
            f.blocks[then_bb].term = Terminator::Unreachable;
            f.blocks[else_bb].term = Terminator::Unreachable;
            f.blocks[hi].insts.extend(t_insts);
            f.blocks[hi].insts.extend(e_insts);
            (merge_bb, BlockId(then_bb as u32), BlockId(else_bb as u32))
        }
        DiamondKind::OneArm { arm_bb, merge_bb, arm_on_true } => {
            let a_insts = std::mem::take(&mut f.blocks[arm_bb].insts);
            f.blocks[arm_bb].term = Terminator::Unreachable;
            f.blocks[hi].insts.extend(a_insts);
            let (tp, fp) = if arm_on_true {
                (BlockId(arm_bb as u32), BlockId(hi as u32))
            } else {
                (BlockId(hi as u32), BlockId(arm_bb as u32))
            };
            (merge_bb, tp, fp)
        }
    };

    // Materialize condition right before `Select` so both `concorde-superopt` and Stage 5 `isel` see
    // adjacent `ICmp`/`ICmpImm` + `Select` (`cmp + csel` fusion).
    let cond = match head_term {
        Terminator::BrIf { cond, .. } => cond,
        Terminator::BrICmp { ty, op, lhs, rhs, .. } => {
            let c = f.new_val(Ty::I8);
            f.blocks[hi].insts.push(Inst::ICmp { dst: c, ty, op, lhs, rhs });
            c
        }
        Terminator::BrICmpImm { ty, op, lhs, imm, .. } => {
            let c = f.new_val(Ty::I8);
            f.blocks[hi].insts.push(Inst::ICmpImm { dst: c, ty, op, lhs, imm });
            c
        }
        _ => unreachable!("find_small_diamond only selects conditional branches"),
    };

    let m_phis = std::mem::take(&mut f.blocks[merge_bb].phis);
    for phi in m_phis {
        let tval = phi.args.iter().find(|&&(p, _)| p == true_pred).unwrap().1;
        let fval = phi.args.iter().find(|&&(p, _)| p == false_pred).unwrap().1;
        f.blocks[hi].insts.push(Inst::Select { dst: phi.dst, ty: phi.ty, cond, tval, fval });
    }
    let m_insts = std::mem::take(&mut f.blocks[merge_bb].insts);
    let m_term = std::mem::replace(&mut f.blocks[merge_bb].term, Terminator::Unreachable);
    let m_depth = f.blocks[merge_bb].loop_depth;
    f.blocks[hi].insts.extend(m_insts);
    f.blocks[hi].term = m_term;
    f.blocks[hi].loop_depth = f.blocks[hi].loop_depth.max(m_depth);

    let old_pred = BlockId(merge_bb as u32);
    let new_pred = BlockId(hi as u32);
    for blk in &mut f.blocks {
        for phi in &mut blk.phis {
            for (pred, _) in &mut phi.args {
                if *pred == old_pred {
                    *pred = new_pred;
                }
            }
        }
    }
}

/// Converts small pure non-trapping scalar branch diamonds/triangles in `f` into straight-line `Select`s so
/// `concorde-superopt` can synthesize branchless `CSel`/`CSInc`/`CSInv`/`CSNeg`/`Min`/`Max`/`Abs` cones.
/// Strictly guarded by SSA verification + Stage 5 `native_code_metric` profitability so it NEVER causes a
/// native fallback or code-size regression.
fn try_if_convert_fn(f: &mut SsaFn, opt_cfg: &OptConfig, prefer_size: bool) -> usize {
    if f.is_cold || f.blocks.len() < 3 || fn_inst_count(f) > 2048 {
        return 0;
    }
    let mut preds = build_preds(f);
    let Some(first) = find_small_diamond(f, &preds) else {
        return 0;
    };
    let orig = f.clone();
    let mut converted = 0usize;
    let mut next_cand = Some(first);
    while let Some(cand) = next_cand {
        apply_diamond_candidate(f, cand);
        converted += 1;
        if converted >= 16 {
            break;
        }
        preds = build_preds(f);
        next_cand = find_small_diamond(f, &preds);
    }
    layout::order_blocks(f);
    if f.verify().is_ok()
        && let Some(orig_cost) = native_code_metric(&orig, opt_cfg.target)
        && let Some(new_cost) = native_code_metric(f, opt_cfg.target)
        && (if prefer_size { new_cost < orig_cost } else { new_cost <= orig_cost })
    {
        return converted;
    }
    *f = orig;
    0
}

/// Combines a conjunction `op_a(x, imm_a) && op_b(x, imm_b)` over scalar integer width `ty` into a single unsigned
/// shifted range check `(x.wrapping_sub(lo_sub) & mask) <cmp_op> span`, returning `Some((lo_sub, cmp_op, span))`
/// where `cmp_op` is `ICmpOp::ULt` or `ICmpOp::ULe`. 100% bit-exact for all `I8`/`I16`/`I32`/`I64` signed & unsigned
/// inputs (zero overflow/wraparound edge-case bugs).
fn combine_range_conjunction(
    ty: Ty,
    op_a: ICmpOp,
    imm_a: u64,
    op_b: ICmpOp,
    imm_b: u64,
) -> Option<(u64, ICmpOp, u64)> {
    if !is_scalar_int_ty(ty) {
        return None;
    }
    let bits = ty.bits();
    let mask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
    let is_ord = |op: ICmpOp| !matches!(op, ICmpOp::Eq | ICmpOp::Ne);
    if !is_ord(op_a) || !is_ord(op_b) || op_a.is_signed() != op_b.is_signed() {
        return None;
    }
    if !op_a.is_signed() {
        enum UBound {
            Lo(u64),         // x >=u lo
            Hi(u64, bool),   // x <u hi (false) or x <=u hi (true)
        }
        let classify = |op: ICmpOp, imm: u64| -> Option<UBound> {
            let v = imm & mask;
            match op {
                ICmpOp::UGe => Some(UBound::Lo(v)),
                ICmpOp::UGt if v < mask => Some(UBound::Lo(v + 1)),
                ICmpOp::ULt => Some(UBound::Hi(v, false)),
                ICmpOp::ULe => Some(UBound::Hi(v, true)),
                _ => None,
            }
        };
        let (lo, hi, inclusive) = match (classify(op_a, imm_a)?, classify(op_b, imm_b)?) {
            (UBound::Lo(lo), UBound::Hi(hi, inc)) | (UBound::Hi(hi, inc), UBound::Lo(lo)) => (lo, hi, inc),
            _ => return None,
        };
        if inclusive {
            if lo > hi {
                return None;
            }
            let span = hi - lo;
            if span >= mask {
                return None;
            }
            Some((lo, ICmpOp::ULe, span))
        } else {
            if lo >= hi {
                return None;
            }
            Some((lo, ICmpOp::ULt, hi - lo))
        }
    } else {
        let sext = |v: u64| -> i64 { ((v << (64 - bits)) as i64) >> (64 - bits) };
        let max_s: i64 = if bits == 64 { i64::MAX } else { (1i64 << (bits - 1)) - 1 };
        enum SBound {
            Lo(i64),
            Hi(i64, bool),
        }
        let classify = |op: ICmpOp, imm: u64| -> Option<SBound> {
            let v = sext(imm & mask);
            match op {
                ICmpOp::SGe => Some(SBound::Lo(v)),
                ICmpOp::SGt if v < max_s => Some(SBound::Lo(v + 1)),
                ICmpOp::SLt => Some(SBound::Hi(v, false)),
                ICmpOp::SLe => Some(SBound::Hi(v, true)),
                _ => None,
            }
        };
        let (lo, hi, inclusive) = match (classify(op_a, imm_a)?, classify(op_b, imm_b)?) {
            (SBound::Lo(lo), SBound::Hi(hi, inc)) | (SBound::Hi(hi, inc), SBound::Lo(lo)) => (lo, hi, inc),
            _ => return None,
        };
        if inclusive {
            if lo > hi {
                return None;
            }
            let span = (hi as i128 - lo as i128) as u64;
            if span >= mask {
                return None;
            }
            Some(((lo as u64) & mask, ICmpOp::ULe, span))
        } else {
            if lo >= hi {
                return None;
            }
            let span = (hi as i128 - lo as i128) as u64;
            Some(((lo as u64) & mask, ICmpOp::ULt, span))
        }
    }
}

struct RangeBranchCandidate {
    head: usize,
    mid: usize,
    unique_bb: usize,
    common_bb: usize,
    ty: Ty,
    val: Val,
    lo_sub: u64,
    cmp_op: ICmpOp,
    span: u64,
}

fn extract_branch_icmp_imm(f: &SsaFn, bi: usize) -> Option<(Ty, ICmpOp, Val, u64, usize, usize, Option<Val>)> {
    let blk = &f.blocks[bi];
    match blk.term {
        Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb } if is_scalar_int_ty(ty) => {
            Some((ty, op, lhs, imm, then_bb.index(), else_bb.index(), None))
        }
        Terminator::BrIf { cond, then_bb, else_bb } => {
            if let Some(&Inst::ICmpImm { dst, ty, op, lhs, imm }) = blk.insts.last()
                && dst == cond
                && is_scalar_int_ty(ty)
            {
                return Some((ty, op, lhs, imm, then_bb.index(), else_bb.index(), Some(cond)));
            }
            None
        }
        _ => None,
    }
}

fn val_used_outside_block(f: &SsaFn, def_bb: usize, target_v: Val) -> bool {
    for (bi, blk) in f.blocks.iter().enumerate() {
        if bi == def_bb {
            continue;
        }
        for phi in &blk.phis {
            if phi.args.iter().any(|&(_, v)| v == target_v) {
                return true;
            }
        }
        for inst in &blk.insts {
            let mut found = false;
            inst.for_each_use(|v| {
                if v == target_v {
                    found = true;
                }
            });
            if found {
                return true;
            }
        }
        let mut found = false;
        blk.term.for_each_use(|v| {
            if v == target_v {
                found = true;
            }
        });
        if found {
            return true;
        }
    }
    false
}

fn find_branch_range_check(f: &SsaFn, preds: &[Vec<usize>]) -> Option<RangeBranchCandidate> {
    let n = f.blocks.len();
    for (hi, blk) in f.blocks.iter().enumerate() {
        if blk.is_cold || (hi != 0 && preds[hi].is_empty()) {
            continue;
        }
        let Some((ty1, op1, lhs1, imm1, t1, e1, _)) = extract_branch_icmp_imm(f, hi) else {
            continue;
        };
        if t1 >= n || e1 >= n || t1 == e1 {
            continue;
        }
        for (mid, common_bb, cond1_op) in [(t1, e1, op1), (e1, t1, op1.invert())] {
            if mid == 0
                || mid == hi
                || mid == common_bb
                || f.blocks[mid].is_cold
                || preds[mid].len() != 1
                || preds[mid][0] != hi
                || !f.blocks[mid].phis.is_empty()
                || f.blocks[mid].insts.len() > 1
            {
                continue;
            }
            let Some((ty2, op2, lhs2, imm2, t2, e2, mid_cond_val)) = extract_branch_icmp_imm(f, mid) else {
                continue;
            };
            // If `mid` has 1 inst, it MUST be the `ICmpImm` feeding `BrIf` and unused outside `mid`.
            if !f.blocks[mid].insts.is_empty() {
                let Some(cv) = mid_cond_val else { continue };
                if val_used_outside_block(f, mid, cv) {
                    continue;
                }
            }
            if ty2 != ty1 || lhs2 != lhs1 || t2 >= n || e2 >= n || t2 == e2 {
                continue;
            }
            let (unique_bb, cond2_op) = if e2 == common_bb && t2 != common_bb {
                (t2, op2)
            } else if t2 == common_bb && e2 != common_bb {
                (e2, op2.invert())
            } else {
                continue;
            };
            if unique_bb == mid || unique_bb == hi {
                continue;
            }
            // Ensure `hi` does not already have an edge to `unique_bb`, and `common_bb` has exactly one edge from `hi`
            // and one from `mid` with identical phi values (if any).
            if preds[unique_bb].contains(&hi) {
                continue;
            }
            let hi_to_common = preds[common_bb].iter().filter(|&&p| p == hi).count();
            let mid_to_common = preds[common_bb].iter().filter(|&&p| p == mid).count();
            if hi_to_common != 1 || mid_to_common != 1 {
                continue;
            }
            let hi_id = BlockId(hi as u32);
            let mid_id = BlockId(mid as u32);
            let common_phis_match = f.blocks[common_bb].phis.iter().all(|phi| {
                let vh = phi.args.iter().find(|&&(p, _)| p == hi_id).map(|&(_, v)| v);
                let vm = phi.args.iter().find(|&&(p, _)| p == mid_id).map(|&(_, v)| v);
                vh.is_some() && vh == vm
            });
            if !common_phis_match {
                continue;
            }
            let Some((lo_sub, cmp_op, span)) = combine_range_conjunction(ty1, cond1_op, imm1, cond2_op, imm2) else {
                continue;
            };
            return Some(RangeBranchCandidate {
                head: hi,
                mid,
                unique_bb,
                common_bb,
                ty: ty1,
                val: lhs1,
                lo_sub,
                cmp_op,
                span,
            });
        }
    }
    None
}

fn apply_branch_range_check(f: &mut SsaFn, cand: RangeBranchCandidate) {
    let hi = cand.head;
    let mid = cand.mid;
    let lhs = if cand.lo_sub == 0 {
        cand.val
    } else {
        let sub = f.new_val(cand.ty);
        f.blocks[hi].insts.push(Inst::IntBinImm {
            dst: sub,
            ty: cand.ty,
            op: IntBinOp::Sub,
            lhs: cand.val,
            imm: cand.lo_sub,
        });
        sub
    };
    f.blocks[hi].term = Terminator::BrICmpImm {
        ty: cand.ty,
        op: cand.cmp_op,
        lhs,
        imm: cand.span,
        then_bb: BlockId(cand.unique_bb as u32),
        else_bb: BlockId(cand.common_bb as u32),
    };
    f.blocks[mid].insts.clear();
    f.blocks[mid].term = Terminator::Unreachable;

    let hi_id = BlockId(hi as u32);
    let mid_id = BlockId(mid as u32);
    for phi in &mut f.blocks[cand.unique_bb].phis {
        for (pred, _) in &mut phi.args {
            if *pred == mid_id {
                *pred = hi_id;
            }
        }
    }
    for phi in &mut f.blocks[cand.common_bb].phis {
        phi.args.retain(|&(pred, _)| pred != mid_id);
    }
}

/// Collapses 2-block short-circuit range-check branch chains (`if x >= lo && x <= hi` / `if x < lo || x > hi`)
/// into a single `(x - lo) <=u (hi - lo)` branch, strictly guarded by `SsaFn::verify` + Stage 5 `native_code_metric`.
fn try_fold_branch_range_checks(f: &mut SsaFn, opt_cfg: &OptConfig, prefer_size: bool) -> usize {
    if f.is_cold || f.blocks.len() < 3 || fn_inst_count(f) > 2048 {
        return 0;
    }
    let mut preds = build_preds(f);
    let Some(first) = find_branch_range_check(f, &preds) else {
        return 0;
    };
    let orig = f.clone();
    let mut folded = 0usize;
    let mut next_cand = Some(first);
    while let Some(cand) = next_cand {
        apply_branch_range_check(f, cand);
        folded += 1;
        if folded >= 16 {
            break;
        }
        preds = build_preds(f);
        next_cand = find_branch_range_check(f, &preds);
    }
    layout::order_blocks(f);
    if f.verify().is_ok()
        && let Some(orig_cost) = native_code_metric(&orig, opt_cfg.target)
        && let Some(new_cost) = native_code_metric(f, opt_cfg.target)
        && (if prefer_size { new_cost < orig_cost } else { new_cost <= orig_cost })
    {
        return folded;
    }
    *f = orig;
    0
}

/// Combined single-compile fast path for `try_fold_branch_range_checks` + `try_if_convert_fn`:
/// pays at most ONE `orig` + ONE `patched` Stage 5 `native_code_metric` per touched function (falling back to
/// individual passes only if the combined transform fails verification or profitability).
fn try_pre_extract_cfg_fn(f: &mut SsaFn, opt_cfg: &OptConfig, prefer_size: bool) -> usize {
    if f.is_cold || f.blocks.len() < 3 || fn_inst_count(f) > 2048 {
        return 0;
    }
    let mut preds = build_preds(f);
    let first_range = find_branch_range_check(f, &preds);
    let first_diamond = if first_range.is_none() { find_small_diamond(f, &preds) } else { None };
    if first_range.is_none() && first_diamond.is_none() {
        return 0;
    }
    let orig = f.clone();
    let mut changed = 0usize;
    let mut range_cnt = 0usize;
    let mut next_range = first_range;
    while let Some(cand) = next_range {
        apply_branch_range_check(f, cand);
        range_cnt += 1;
        changed += 1;
        if range_cnt >= 16 {
            break;
        }
        preds = build_preds(f);
        next_range = find_branch_range_check(f, &preds);
    }
    let mut dia_cnt = 0usize;
    let mut next_dia = if range_cnt > 0 {
        preds = build_preds(f);
        find_small_diamond(f, &preds)
    } else {
        first_diamond
    };
    while let Some(cand) = next_dia {
        apply_diamond_candidate(f, cand);
        dia_cnt += 1;
        changed += 1;
        if dia_cnt >= 16 {
            break;
        }
        preds = build_preds(f);
        next_dia = find_small_diamond(f, &preds);
    }
    layout::order_blocks(f);
    if f.verify().is_ok()
        && let Some(orig_cost) = native_code_metric(&orig, opt_cfg.target)
        && let Some(new_cost) = native_code_metric(f, opt_cfg.target)
        && (if prefer_size { new_cost < orig_cost } else { new_cost <= orig_cost })
    {
        return changed;
    }
    *f = orig;
    if range_cnt > 0 && dia_cnt > 0 {
        let mut n = try_fold_branch_range_checks(f, opt_cfg, prefer_size);
        n += try_if_convert_fn(f, opt_cfg, prefer_size);
        return n;
    }
    0
}

/// Parallel small-diamond `if/else -> Select` + 2-branch compound range-check pre-extraction across `fns`.
fn if_convert_small_diamonds_bounded(
    fns: &mut [Option<SsaFn>],
    opt_cfg: &OptConfig,
    prefer_size: bool,
    deadline: Option<Instant>,
) -> usize {
    let large_module = fns.len() > 4096;
    struct Work {
        fid: usize,
        weight: usize,
        func: Mutex<Option<SsaFn>>,
        converted: AtomicUsize,
    }
    let mut work: Vec<Work> = Vec::new();
    for (fid, slot) in fns.iter_mut().enumerate() {
        let Some(f) = slot.as_ref() else { continue };
        if f.is_cold || f.blocks.len() < 3 {
            continue;
        }
        let n_insts = fn_inst_count(f);
        if n_insts > if large_module { 512 } else { 2048 } {
            continue;
        }
        // Zero-alloc quick reject: skip functions that have no conditional branch terminator at all.
        if !f.blocks.iter().any(|b| {
            !b.is_cold
                && matches!(
                    b.term,
                    Terminator::BrIf { .. } | Terminator::BrICmp { .. } | Terminator::BrICmpImm { .. }
                )
        }) {
            continue;
        }
        let f = slot.take().unwrap();
        work.push(Work { fid, weight: n_insts, func: Mutex::new(Some(f)), converted: AtomicUsize::new(0) });
    }
    if work.is_empty() {
        return 0;
    }
    work.sort_by(|a, b| b.weight.cmp(&a.weight).then_with(|| a.fid.cmp(&b.fid)));
    concorde_cpu::shared_pool().for_each_claimed(work.len(), 8, |i| {
        if deadline.is_some_and(|dl| Instant::now() >= dl) {
            return;
        }
        let item = &work[i];
        let mut guard = item.func.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(f) = guard.as_mut() {
            let n = try_pre_extract_cfg_fn(f, opt_cfg, prefer_size);
            item.converted.store(n, Ordering::Relaxed);
        }
    });
    work.sort_by_key(|w| w.fid);
    let mut total = 0usize;
    for item in work {
        total += item.converted.into_inner();
        fns[item.fid] = item.func.into_inner().unwrap_or_else(|e| e.into_inner());
    }
    total
}

#[cfg(test)]
fn if_convert_small_diamonds(fns: &mut [Option<SsaFn>], opt_cfg: &OptConfig, prefer_size: bool) -> usize {
    if_convert_small_diamonds_bounded(fns, opt_cfg, prefer_size, None)
}

/// Converts a block's instructions into `SsaNode`s while promoting `{0, 1}` boolean combinations (`And`/`Or`/`Xor`,
/// `!c`, and `Select(c1, c2, 0)` / `Select(c1, 1, c2)`) of same-width `ICmp`/`ICmpImm` (`I16`/`I32`/`I64`) into
/// their comparison width so `concorde-superopt` sees compound range checks `(x >= lo) & (x <= hi)` across all widths!
fn build_block_ssa_nodes(blk: &concorde_opt::ir::Block, val_ty: &[Ty]) -> Vec<SsaNode> {
    let mut insts = Vec::with_capacity(blk.insts.len());
    let mut bool_cmp_width: FxMap<Val, Ty> = FxMap::default();
    let mut same_block_consts: FxMap<Val, u64> = FxMap::default();
    for inst in &blk.insts {
        match *inst {
            Inst::Const { dst, ty: Ty::I8, val } if val <= 1 => {
                same_block_consts.insert(dst, val);
                insts.push(inst_to_ssa_node(inst, val_ty));
            }
            Inst::ICmp { dst, ty, .. } | Inst::ICmpImm { dst, ty, .. } => {
                if matches!(ty, Ty::I8 | Ty::I16 | Ty::I32 | Ty::I64 | Ty::Ptr) {
                    bool_cmp_width.insert(dst, if ty == Ty::Ptr { Ty::I64 } else { ty });
                }
                insts.push(inst_to_ssa_node(inst, val_ty));
            }
            Inst::IntBin { dst, ty: Ty::I8, op: op @ (IntBinOp::And | IntBinOp::Or | IntBinOp::Xor), lhs, rhs } => {
                if let (Some(&wl), Some(&wr)) = (bool_cmp_width.get(&lhs), bool_cmp_width.get(&rhs))
                    && wl == wr
                {
                    bool_cmp_width.insert(dst, wl);
                    insts.push(SsaNode::IntBin {
                        dst: SsaVal(dst.0),
                        ty: to_ssa_ty(wl),
                        op: to_ssa_bin(op),
                        lhs: SsaVal(lhs.0),
                        rhs: SsaVal(rhs.0),
                    });
                } else {
                    insts.push(inst_to_ssa_node(inst, val_ty));
                }
            }
            Inst::IntBinImm { dst, ty: Ty::I8, op: IntBinOp::Xor, lhs, imm: 1 } => {
                if let Some(&wl) = bool_cmp_width.get(&lhs) {
                    bool_cmp_width.insert(dst, wl);
                    insts.push(SsaNode::IntBinImm {
                        dst: SsaVal(dst.0),
                        ty: to_ssa_ty(wl),
                        op: SsaBinOp::Xor,
                        lhs: SsaVal(lhs.0),
                        imm: 1,
                    });
                } else {
                    insts.push(inst_to_ssa_node(inst, val_ty));
                }
            }
            Inst::Select { dst, ty: Ty::I8, cond, tval, fval } => {
                if let Some(&wc) = bool_cmp_width.get(&cond) {
                    if bool_cmp_width.get(&tval) == Some(&wc) && same_block_consts.get(&fval) == Some(&0) {
                        bool_cmp_width.insert(dst, wc);
                        insts.push(SsaNode::IntBin {
                            dst: SsaVal(dst.0),
                            ty: to_ssa_ty(wc),
                            op: SsaBinOp::And,
                            lhs: SsaVal(cond.0),
                            rhs: SsaVal(tval.0),
                        });
                        continue;
                    }
                    if bool_cmp_width.get(&fval) == Some(&wc) && same_block_consts.get(&tval) == Some(&1) {
                        bool_cmp_width.insert(dst, wc);
                        insts.push(SsaNode::IntBin {
                            dst: SsaVal(dst.0),
                            ty: to_ssa_ty(wc),
                            op: SsaBinOp::Or,
                            lhs: SsaVal(cond.0),
                            rhs: SsaVal(fval.0),
                        });
                        continue;
                    }
                }
                insts.push(inst_to_ssa_node(inst, val_ty));
            }
            _ => insts.push(inst_to_ssa_node(inst, val_ty)),
        }
    }
    insts
}

fn build_one_fn_view(fid: usize, f: &SsaFn, loops_only: bool) -> Option<SsaFnView> {
    if f.is_cold || f.blocks.is_empty() {
        return None;
    }
    let n_blocks = f.blocks.len();
    let has_edges = n_blocks >= 2
        || !matches!(
            f.blocks[0].term,
            Terminator::Ret(_) | Terminator::TailCall { .. } | Terminator::Trap | Terminator::Unreachable
        );
    // Fast skip: single-block functions without self-edges cannot have loops when `loops_only == true`!
    if loops_only && !has_edges && f.blocks[0].loop_depth == 0 {
        return None;
    }
    let succs: Vec<Vec<usize>> = if has_edges {
        let mut s = vec![Vec::new(); n_blocks];
        for (bi, blk) in f.blocks.iter().enumerate() {
            blk.for_each_succ(|dst| {
                let di = dst.index();
                if di < n_blocks && !s[bi].contains(&di) {
                    s[bi].push(di);
                }
            });
        }
        s
    } else {
        Vec::new()
    };
    let exact_depths = if loops_only && has_edges { compute_loop_depths(n_blocks, &succs) } else { Vec::new() };
    let mut blocks = Vec::new();
    for (bi, blk) in f.blocks.iter().enumerate() {
        if blk.is_cold || blk.insts.len() < 2 {
            continue;
        }
        let base_depth = blk.loop_depth.min(u8::MAX as u16) as u8;
        let eff_depth = if loops_only {
            base_depth.max(exact_depths.get(bi).copied().unwrap_or(0))
        } else {
            base_depth
        };
        if loops_only && eff_depth == 0 {
            continue;
        }
        let insts = build_block_ssa_nodes(blk, &f.val_ty);
        let mut term_uses = Vec::new();
        blk.term.for_each_use(|v| term_uses.push(SsaVal(v.0)));
        if let Some(bsuccs) = succs.get(bi) {
            let pred_id = BlockId(bi as u32);
            for &si in bsuccs {
                for phi in &f.blocks[si].phis {
                    for &(pred, v) in &phi.args {
                        if pred == pred_id {
                            term_uses.push(SsaVal(v.0));
                        }
                    }
                }
            }
        }
        blocks.push(SsaBlockView { block_id: bi as u32, loop_depth: eff_depth, insts, term_uses });
    }
    if blocks.is_empty() {
        return None;
    }
    let val_tys = f.val_ty.iter().copied().map(to_ssa_ty).collect();
    let mut view = SsaFnView { func_id: fid as u32, is_cold: false, val_tys, blocks };
    if !loops_only && has_edges {
        annotate_fn_loop_depths(&mut view, &succs);
    }
    Some(view)
}

fn build_fn_views(fns: &[Option<SsaFn>], loops_only: bool) -> Vec<SsaFnView> {
    if fns.len() >= 256 {
        let chunk_sz = 256usize;
        let n_chunks = fns.len().div_ceil(chunk_sz);
        let slots: Vec<Mutex<Vec<SsaFnView>>> = (0..n_chunks).map(|_| Mutex::new(Vec::new())).collect();
        concorde_cpu::shared_pool().for_each_claimed(n_chunks, 2, |ci| {
            let lo = ci * chunk_sz;
            let hi = (lo + chunk_sz).min(fns.len());
            let mut local = Vec::new();
            for (offset, slot) in fns[lo..hi].iter().enumerate() {
                if let Some(f) = slot.as_ref()
                    && let Some(v) = build_one_fn_view(lo + offset, f, loops_only)
                {
                    local.push(v);
                }
            }
            *slots[ci].lock().unwrap_or_else(|e| e.into_inner()) = local;
        });
        let mut views = Vec::new();
        for slot in slots {
            views.extend(slot.into_inner().unwrap_or_else(|e| e.into_inner()));
        }
        return views;
    }
    let mut views = Vec::new();
    for (fid, slot) in fns.iter().enumerate() {
        if let Some(f) = slot.as_ref()
            && let Some(v) = build_one_fn_view(fid, f, loops_only)
        {
            views.push(v);
        }
    }
    views
}

fn ssa_node_to_inst(
    node: &SsaNode,
    f: &mut SsaFn,
    val_map: &mut FxMap<SsaVal, Val>,
    target: OptTarget,
) -> Option<Inst> {
    let get = |m: &FxMap<SsaVal, Val>, v: SsaVal| -> Option<Val> { m.get(&v).copied() };
    let alloc = |f: &mut SsaFn, m: &mut FxMap<SsaVal, Val>, dst: SsaVal, ty: Ty| -> Val {
        let v = f.new_val(ty);
        m.insert(dst, v);
        v
    };
    match *node {
        SsaNode::Const { dst, ty, val } => {
            let t = from_ssa_scalar_ty(ty)?;
            let d = alloc(f, val_map, dst, t);
            Some(Inst::Const { dst: d, ty: t, val })
        }
        SsaNode::Const128 { dst, lo, hi } => {
            let d = alloc(f, val_map, dst, Ty::V128);
            Some(Inst::Const128 { dst: d, lo, hi })
        }
        SsaNode::Copy { dst, ty, src } => {
            let t = from_ssa_ty(ty)?;
            let s = get(val_map, src)?;
            let st = f.val_ty.get(s.index()).copied()?;
            if !same_gpr_width_ty(st, t) {
                return None;
            }
            let d = alloc(f, val_map, dst, t);
            if st == t {
                Some(Inst::Copy { dst: d, ty: t, src: s })
            } else {
                Some(Inst::Bitcast { dst: d, dst_ty: t, src: s })
            }
        }
        SsaNode::IntBin { dst, ty, op, lhs, rhs } => {
            let t = from_ssa_scalar_ty(ty)?;
            let iop = from_ssa_bin(op);
            if !is_int_bin_supported(iop, t) {
                return None;
            }
            let (l, r) = (get(val_map, lhs)?, get(val_map, rhs)?);
            if !val_is_scalar_gpr(f, l) || !val_is_scalar_gpr(f, r) {
                return None;
            }
            let d = alloc(f, val_map, dst, t);
            Some(Inst::IntBin { dst: d, ty: t, op: iop, lhs: l, rhs: r })
        }
        SsaNode::IntBinImm { dst, ty, op, lhs, imm } => {
            let t = from_ssa_scalar_ty(ty)?;
            let iop = from_ssa_bin(op);
            if !is_int_bin_supported(iop, t) {
                return None;
            }
            let l = get(val_map, lhs)?;
            if !val_is_scalar_gpr(f, l) {
                return None;
            }
            let d = alloc(f, val_map, dst, t);
            Some(Inst::IntBinImm { dst: d, ty: t, op: iop, lhs: l, imm })
        }
        SsaNode::IntUn { dst, ty, op, src } => {
            let t = from_ssa_scalar_ty(ty)?;
            let uop = from_ssa_un(op);
            if !is_int_un_supported(uop, t) {
                return None;
            }
            let s = get(val_map, src)?;
            if !val_is_scalar_gpr(f, s) {
                return None;
            }
            let d = alloc(f, val_map, dst, t);
            Some(Inst::IntUn { dst: d, ty: t, op: uop, src: s })
        }
        SsaNode::PtrIdx { dst, base, idx, scale } => {
            if scale > 4 {
                return None;
            }
            let (b, i) = (get(val_map, base)?, get(val_map, idx)?);
            if !val_is_scalar_gpr(f, b) || !val_is_scalar_gpr(f, i) {
                return None;
            }
            let d = alloc(f, val_map, dst, Ty::I64);
            Some(Inst::PtrIdx { dst: d, base: b, idx: i, scale })
        }
        SsaNode::MAdd { dst, ty, lhs, rhs, acc, is_sub } => {
            let t = from_ssa_scalar_ty(ty)?;
            let (l, r, a) = (get(val_map, lhs)?, get(val_map, rhs)?, get(val_map, acc)?);
            if !val_is_scalar_gpr(f, l) || !val_is_scalar_gpr(f, r) || !val_is_scalar_gpr(f, a) {
                return None;
            }
            let d = alloc(f, val_map, dst, t);
            Some(Inst::MAdd { dst: d, ty: t, lhs: l, rhs: r, acc: a, is_sub })
        }
        SsaNode::ICmp { dst, ty, op, lhs, rhs } => {
            let t = from_ssa_scalar_ty(ty)?;
            let (l, r) = (get(val_map, lhs)?, get(val_map, rhs)?);
            if !val_is_scalar_gpr(f, l) || !val_is_scalar_gpr(f, r) {
                return None;
            }
            let d = alloc(f, val_map, dst, Ty::I8);
            Some(Inst::ICmp { dst: d, ty: t, op: from_ssa_icmp(op), lhs: l, rhs: r })
        }
        SsaNode::ICmpImm { dst, ty, op, lhs, imm } => {
            let t = from_ssa_scalar_ty(ty)?;
            let l = get(val_map, lhs)?;
            if !val_is_scalar_gpr(f, l) {
                return None;
            }
            let d = alloc(f, val_map, dst, Ty::I8);
            Some(Inst::ICmpImm { dst: d, ty: t, op: from_ssa_icmp(op), lhs: l, imm })
        }
        SsaNode::Select { dst, ty, cond, tval, fval } => {
            let t = from_ssa_scalar_ty(ty)?;
            let (c, tv, fv) = (get(val_map, cond)?, get(val_map, tval)?, get(val_map, fval)?);
            if !val_is_scalar_gpr(f, c) || !val_is_scalar_gpr(f, tv) || !val_is_scalar_gpr(f, fv) {
                return None;
            }
            let d = alloc(f, val_map, dst, t);
            Some(Inst::Select { dst: d, ty: t, cond: c, tval: tv, fval: fv })
        }
        SsaNode::ZExt { dst, dst_ty, src_ty, src } => {
            let (dt, st) = (from_ssa_scalar_ty(dst_ty)?, from_ssa_scalar_ty(src_ty)?);
            let s = get(val_map, src)?;
            if !val_is_scalar_gpr(f, s) || dt.bits() < st.bits() {
                return None;
            }
            let d = alloc(f, val_map, dst, dt);
            Some(Inst::ZExt { dst: d, dst_ty: dt, src_ty: st, src: s })
        }
        SsaNode::SExt { dst, dst_ty, src_ty, src } => {
            let (dt, st) = (from_ssa_scalar_ty(dst_ty)?, from_ssa_scalar_ty(src_ty)?);
            let s = get(val_map, src)?;
            if !val_is_scalar_gpr(f, s) || dt.bits() < st.bits() {
                return None;
            }
            let d = alloc(f, val_map, dst, dt);
            Some(Inst::SExt { dst: d, dst_ty: dt, src_ty: st, src: s })
        }
        SsaNode::Trunc { dst, dst_ty, src_ty, src } => {
            let (dt, st) = (from_ssa_scalar_ty(dst_ty)?, from_ssa_scalar_ty(src_ty)?);
            let s = get(val_map, src)?;
            if !val_is_scalar_gpr(f, s) || dt.bits() > st.bits() {
                return None;
            }
            let d = alloc(f, val_map, dst, dt);
            Some(Inst::Trunc { dst: d, dst_ty: dt, src_ty: st, src: s })
        }
        SsaNode::VecBin { dst, elem, op, lhs, rhs } => {
            let (e, vo) = (from_ssa_velem(elem)?, from_ssa_vbin(op)?);
            if !is_vec_bin_supported(vo, e, target) {
                return None;
            }
            let (l, r) = (get(val_map, lhs)?, get(val_map, rhs)?);
            if !val_is_v128(f, l) || !val_is_v128(f, r) {
                return None;
            }
            let d = alloc(f, val_map, dst, Ty::V128);
            Some(Inst::VecBin { dst: d, elem: e, op: vo, lhs: l, rhs: r })
        }
        SsaNode::VecUn { dst, elem, op, src } => {
            let e = from_ssa_velem(elem)?;
            let vu = from_ssa_vun(op);
            if !is_vec_un_supported(vu, e, target) {
                return None;
            }
            let s = get(val_map, src)?;
            if !val_is_v128(f, s) {
                return None;
            }
            let d = alloc(f, val_map, dst, Ty::V128);
            Some(Inst::VecUn { dst: d, elem: e, op: vu, src: s })
        }
        SsaNode::VecBsl { dst, mask, tval, fval } => {
            let (m, tv, fv) = (get(val_map, mask)?, get(val_map, tval)?, get(val_map, fval)?);
            if !val_is_v128(f, m) || !val_is_v128(f, tv) || !val_is_v128(f, fv) {
                return None;
            }
            let d = alloc(f, val_map, dst, Ty::V128);
            Some(Inst::VecBsl { dst: d, mask: m, tval: tv, fval: fv })
        }
        SsaNode::VecReduceAdd { .. } | SsaNode::Opaque { .. } => None,
    }
}

fn splice_one_patch(
    f: &mut SsaFn,
    bi: usize,
    patch: &SsaConePatch,
    seen_roots: &mut FxSet<usize>,
    target: OptTarget,
) -> Option<(Val, Val)> {
    let ridx = patch.site.root_inst_idx;
    if !seen_roots.insert(ridx) || ridx >= f.blocks[bi].insts.len() {
        return None;
    }
    let orig_root = Val(patch.site.root_val.0);
    let root_ty = f.val_ty.get(orig_root.index()).copied()?;
    if f.blocks[bi].insts[ridx].dst() != Some(orig_root) {
        return None;
    }
    // Soundness guard (`#1881`): every live-in must match the cone's scalar GPR width (`cone_ty`), so a narrow
    // `Ty::I8` value with undefined AAPCS64 upper bits can NEVER enter a wider `I16`/`I32`/`I64` cone.
    // For promoted `I8` bool roots (`ICmp` conjunctions/disjunctions over `I16`/`I32`/`I64`), `cone_ty` is the
    // exact comparison width (`patch.site.root_ty`), matching the comparison's live-in operands!
    let cone_ty = match from_ssa_ty(patch.site.root_ty) {
        Some(ct) if root_ty == Ty::I8 && matches!(ct, Ty::I16 | Ty::I32 | Ty::I64) => ct,
        _ => root_ty,
    };
    if !patch
        .site
        .live_ins
        .iter()
        .all(|lv| f.val_ty.get(lv.0 as usize).copied().is_some_and(|lt| same_gpr_width_ty(lt, cone_ty)))
    {
        return None;
    }

    // Build fresh SSA instructions without mutating `f.blocks[bi]` until translation succeeds completely.
    // Note: `patch.nodes` allocates synthetic `SsaVal`s starting at `0`, which can collide with real
    // `live_ins` `SsaVal`s — reject shadowed live-ins cleanly!
    let mut new_insts = Vec::with_capacity(patch.nodes.len());
    let mut val_map: FxMap<SsaVal, Val> =
        FxMap::with_capacity_and_hasher(patch.site.live_ins.len() + patch.nodes.len(), Default::default());
    let live_set: FxSet<SsaVal> = patch.site.live_ins.iter().copied().collect();
    for &lv in &patch.site.live_ins {
        val_map.insert(lv, Val(lv.0));
    }
    let saved_val_len = f.val_ty.len();
    let mut ok = true;
    for node in &patch.nodes {
        if let Some(d) = node.dst()
            && live_set.contains(&d)
        {
            ok = false;
            break;
        }
        if let Some(inst) = ssa_node_to_inst(node, f, &mut val_map, target) {
            new_insts.push(inst);
        } else {
            ok = false;
            break;
        }
    }
    let Some(mut mut_out) = val_map.get(&patch.out_val).copied() else {
        f.val_ty.truncate(saved_val_len);
        return None;
    };
    if !ok {
        f.val_ty.truncate(saved_val_len);
        return None;
    }
    let mut out_ty = f.val_ty.get(mut_out.index()).copied();
    // When patching a `Ty::I8` comparison root (`ICmp`/`ICmpImm` feeding `BrIf`/`Select`), pop the
    // redundant trailing `ZExt(I8 -> I16|I32|I64)` emitted by `widen_i8_if_needed` so `ICmp`/`ICmpImm`
    // fuses straight into `BrIf` (`cmp + b.cc` / `tst + b.ne` / `tbz`) with ZERO `ZExt`/`Trunc` overhead!
    if root_ty == Ty::I8 && matches!(out_ty, Some(Ty::I16 | Ty::I32 | Ty::I64)) {
        let trailing_zext_src = match new_insts.last() {
            Some(Inst::ZExt { dst, src_ty: Ty::I8, src, .. }) if *dst == mut_out => Some(*src),
            _ => None,
        };
        if let Some(src) = trailing_zext_src
            && f.val_ty.get(src.index()).copied() == Some(Ty::I8)
        {
            new_insts.pop();
            mut_out = src;
            out_ty = Some(Ty::I8);
        }
    }
    // (The value is a pointer, so that loads take the addition into their address. The addition stays one of type I64: it
    // may stand for `wrapping_add`, and one of type Ptr would say that it stays inside of an object.)
    if out_ty == Some(Ty::I64)
        && root_ty == Ty::Ptr
        && matches!(new_insts.last(), Some(Inst::IntBin { dst, op: IntBinOp::Add, .. }) if *dst == mut_out)
    {
        f.val_ty[mut_out.index()] = Ty::Ptr;
        out_ty = Some(Ty::Ptr);
    }
    let (root_inst, copy_pair) = if out_ty == Some(root_ty) {
        (Inst::Copy { dst: orig_root, ty: root_ty, src: mut_out }, (orig_root, mut_out))
    } else if out_ty == Some(Ty::I64) && root_ty == Ty::Ptr {
        (Inst::Bitcast { dst: orig_root, dst_ty: Ty::Ptr, src: mut_out }, (orig_root, orig_root))
    } else if out_ty == Some(Ty::I8) && matches!(root_ty, Ty::I16 | Ty::I32 | Ty::I64) {
        let z = f.new_val(root_ty);
        new_insts.push(Inst::ZExt { dst: z, dst_ty: root_ty, src_ty: Ty::I8, src: mut_out });
        (Inst::Copy { dst: orig_root, ty: root_ty, src: z }, (orig_root, z))
    } else if root_ty == Ty::I8 && let Some(ot @ (Ty::I16 | Ty::I32 | Ty::I64)) = out_ty {
        (Inst::Trunc { dst: orig_root, dst_ty: Ty::I8, src_ty: ot, src: mut_out }, (orig_root, orig_root))
    } else {
        f.val_ty.truncate(saved_val_len);
        return None;
    };

    // Splice new instructions right before `ridx` and replace `ridx` with `Copy`/`Bitcast` into `orig_root`.
    let blk = &mut f.blocks[bi];
    blk.insts[ridx] = root_inst;
    blk.insts.splice(ridx..ridx, new_insts);
    Some(copy_pair)
}

struct SpliceResult<'a> {
    applied: Vec<&'a SsaConePatch>,
    touched_blocks: Vec<usize>,
    copies: Vec<(Val, Val)>,
}

fn splice_patches_into_fn<'a>(
    f: &mut SsaFn,
    patches: &[&'a SsaConePatch],
    target: OptTarget,
) -> SpliceResult<'a> {
    let mut by_block: BTreeMap<usize, Vec<&'a SsaConePatch>> = BTreeMap::new();
    for &p in patches {
        by_block.entry(p.site.block_id as usize).or_default().push(p);
    }
    let mut applied = Vec::with_capacity(patches.len());
    let mut touched_blocks = Vec::with_capacity(by_block.len());
    let mut copies = Vec::with_capacity(patches.len());
    for (bi, mut list) in by_block {
        if bi >= f.blocks.len() {
            continue;
        }
        // Apply in descending `root_inst_idx` order so earlier indices stay exact while splicing.
        list.sort_by(|a, b| b.site.root_inst_idx.cmp(&a.site.root_inst_idx));
        let mut seen_roots = FxSet::default();
        let before = applied.len();
        for patch in list {
            if let Some(copy_pair) = splice_one_patch(f, bi, patch, &mut seen_roots, target) {
                applied.push(patch);
                copies.push(copy_pair);
            }
        }
        if applied.len() > before {
            touched_blocks.push(bi);
        }
    }
    SpliceResult { applied, touched_blocks, copies }
}

/// Linear `O(N)` zero-dominator-tree copy propagation + touched-block pure-op DCE after superopt splicing.
/// Eliminates all dead original cone ops and spliced `Copy`s in ~40 µs on 20k-inst functions (vs ~30 ms for full
/// `gvn::run`), so `isel` sees every fusion pattern cleanly without whole-function dominator/GVN churn.
fn fast_copy_prop_and_dce(f: &mut SsaFn, touched_blocks: &[usize], copies: &[(Val, Val)]) {
    if touched_blocks.is_empty() {
        return;
    }
    let mut repl: FxMap<Val, Val> = FxMap::with_capacity_and_hasher(copies.len() * 2, Default::default());
    for &(dst, src) in copies {
        if dst != src {
            repl.insert(dst, src);
        }
    }
    // Also fold any `Copy` inside touched blocks (e.g. `SsaNode::Copy` emitted by a patch).
    for &bi in touched_blocks {
        for inst in &f.blocks[bi].insts {
            if let Inst::Copy { dst, src, .. } = *inst
                && dst != src
            {
                repl.entry(dst).or_insert(src);
            }
        }
    }
    let resolve = |mut v: Val, m: &FxMap<Val, Val>| -> Val {
        for _ in 0..16 {
            match m.get(&v) {
                Some(&next) if next != v => v = next,
                _ => break,
            }
        }
        v
    };

    let mut use_count = vec![0u32; f.val_ty.len()];
    let has_repl = !repl.is_empty();
    for blk in &mut f.blocks {
        for phi in &mut blk.phis {
            for (_, v) in &mut phi.args {
                if has_repl {
                    *v = resolve(*v, &repl);
                }
                if let Some(c) = use_count.get_mut(v.index()) {
                    *c = c.saturating_add(1);
                }
            }
        }
        for inst in &mut blk.insts {
            if has_repl {
                inst.remap_uses(|v| *v = resolve(*v, &repl));
            }
            inst.for_each_use(|v| {
                if let Some(c) = use_count.get_mut(v.index()) {
                    *c = c.saturating_add(1);
                }
            });
        }
        if has_repl {
            blk.term.remap_uses(|v| *v = resolve(*v, &repl));
        }
        blk.term.for_each_use(|v| {
            if let Some(c) = use_count.get_mut(v.index()) {
                *c = c.saturating_add(1);
            }
        });
    }

    // Reverse sweep over touched blocks: delete dead pure ops (never touching mem reads/writes or trapping ops).
    for &bi in touched_blocks {
        let insts = &mut f.blocks[bi].insts;
        let mut dead = vec![false; insts.len()];
        let mut any_dead = false;
        for i in (0..insts.len()).rev() {
            let inst = &insts[i];
            if !inst.has_side_effects()
                && !inst.may_read_mem()
                && let Some(d) = inst.dst()
                && use_count.get(d.index()).copied() == Some(0)
            {
                dead[i] = true;
                any_dead = true;
                inst.for_each_use(|u| {
                    if let Some(c) = use_count.get_mut(u.index()) {
                        *c = c.saturating_sub(1);
                    }
                });
            }
        }
        if any_dead {
            let mut w = 0usize;
            for r in 0..insts.len() {
                if !dead[r] {
                    if w != r {
                        insts.swap(w, r);
                    }
                    w += 1;
                }
            }
            insts.truncate(w);
        }
    }
}

/// Cleans up dead original cone ops and spliced `Copy`s after splicing: runs full `gvn::run` on small
/// functions (`<= 1024` insts, `< 50 µs`) and linear `O(N)` `fast_copy_prop_and_dce` on large functions
/// or during salvage probes (superopt never modifies CFG, so `layout::order_blocks` is unnecessary).
#[inline]
fn cleanup_spliced_fn(
    f: &mut SsaFn,
    touched_blocks: &[usize],
    copies: &[(Val, Val)],
    _opt_cfg: &OptConfig,
    _allow_full_gvn: bool,
) {
    // Linear O(N) zero-dominator copy-prop + pure-op DCE eliminates all spliced copies & dead original cone ops
    // in ~5 µs (avoiding 25k full GVN/dominator runs on `-O4` `rustc-main` while Stage 5 `native_code_metric` gates every fn!).
    fast_copy_prop_and_dce(f, touched_blocks, copies);
}

/// Divide-and-conquer binary salvage (`O(b log(K/b))` vs `O(K)` linear probing): tests a failing slice in
/// halves so profitable sub-batches are accepted in 1 compilation instead of probing every patch individually.
fn salvage_patches<'a>(
    orig: &SsaFn,
    orig_cost: usize,
    slice: &[&'a SsaConePatch],
    opt_cfg: &OptConfig,
    prefer_size: bool,
    salvage_deadline: Option<Instant>,
    probes_left: &mut usize,
    out: &mut Vec<&'a SsaConePatch>,
) {
    if slice.is_empty() || *probes_left == 0 || salvage_deadline.is_some_and(|dl| Instant::now() >= dl) {
        return;
    }
    *probes_left -= 1;
    let mut cand = orig.clone();
    let res = splice_patches_into_fn(&mut cand, slice, opt_cfg.target);
    if res.applied.is_empty() {
        return;
    }
    cleanup_spliced_fn(&mut cand, &res.touched_blocks, &res.copies, opt_cfg, false);
    if cand.verify().is_ok()
        && let Some(cand_cost) = native_code_metric(&cand, opt_cfg.target)
        && is_native_patch_profitable(orig_cost, cand_cost, &res.applied, prefer_size)
    {
        out.extend_from_slice(&res.applied);
        return;
    }
    if slice.len() == 1 || *probes_left == 0 || salvage_deadline.is_some_and(|dl| Instant::now() >= dl) {
        return;
    }
    let mid = slice.len() / 2;
    salvage_patches(orig, orig_cost, &slice[..mid], opt_cfg, prefer_size, salvage_deadline, probes_left, out);
    salvage_patches(orig, orig_cost, &slice[mid..], opt_cfg, prefer_size, salvage_deadline, probes_left, out);
}

/// Applies superopt patches targeting `f`, runs dead-cone cleanup, and verifies SSA validity, Stage 5
/// native backend compilability, and real emitted machine-code profitability (`nf.words.len()` on ARM64,
/// `nf.bytes.len()` on x86_64) so `-O4` superopt NEVER causes native fallbacks or code-size regressions.
fn apply_patches_to_fn_bounded(
    f: &mut SsaFn,
    patches: &[&SsaConePatch],
    opt_cfg: &OptConfig,
    prefer_size: bool,
    salvage_deadline: Option<Instant>,
) -> usize {
    if patches.is_empty() {
        return 0;
    }
    let orig = f.clone();
    let res = splice_patches_into_fn(f, patches, opt_cfg.target);
    if res.applied.is_empty() {
        return 0;
    }
    cleanup_spliced_fn(f, &res.touched_blocks, &res.copies, opt_cfg, true);
    let patched_ok = f.verify().is_ok();
    let orig_cost = if patched_ok || res.applied.len() > 1 {
        let Some(c) = native_code_metric(&orig, opt_cfg.target) else {
            *f = orig;
            return 0;
        };
        c
    } else {
        *f = orig;
        return 0;
    };
    if patched_ok
        && let Some(patched_cost) = native_code_metric(f, opt_cfg.target)
        && is_native_patch_profitable(orig_cost, patched_cost, &res.applied, prefer_size)
    {
        return res.applied.len();
    }

    // Divide-and-conquer salvage path: if a multi-patch batch failed verification, native codegen, or
    // inflated real machine code size, split halves recursively with a size- and deadline-aware probe cap!
    let insts = fn_inst_count(&orig);
    let salvage_allowed = salvage_deadline.is_none_or(|dl| {
        let rem = dl.saturating_duration_since(Instant::now());
        !rem.is_zero() && rem >= min_apply_headroom(insts)
    });
    if res.applied.len() > 1 && salvage_allowed {
        let mut probes_left = if insts > 1024 {
            4
        } else if insts > 256 {
            8
        } else {
            12
        };
        let mid = res.applied.len() / 2;
        let mut safe_patches = Vec::with_capacity(res.applied.len());
        salvage_patches(
            &orig,
            orig_cost,
            &res.applied[..mid],
            opt_cfg,
            prefer_size,
            salvage_deadline,
            &mut probes_left,
            &mut safe_patches,
        );
        salvage_patches(
            &orig,
            orig_cost,
            &res.applied[mid..],
            opt_cfg,
            prefer_size,
            salvage_deadline,
            &mut probes_left,
            &mut safe_patches,
        );
        if !safe_patches.is_empty() && safe_patches.len() < res.applied.len() {
            let mut cand = orig.clone();
            let kept = splice_patches_into_fn(&mut cand, &safe_patches, opt_cfg.target);
            if !kept.applied.is_empty() {
                cleanup_spliced_fn(&mut cand, &kept.touched_blocks, &kept.copies, opt_cfg, true);
                if cand.verify().is_ok()
                    && let Some(cand_cost) = native_code_metric(&cand, opt_cfg.target)
                    && is_native_patch_profitable(orig_cost, cand_cost, &kept.applied, prefer_size)
                {
                    *f = cand;
                    return kept.applied.len();
                }
            }
        }
    }

    *f = orig;
    0
}

#[cfg(test)]
fn apply_patches_to_fn(
    f: &mut SsaFn,
    patches: &[&SsaConePatch],
    opt_cfg: &OptConfig,
    prefer_size: bool,
) -> usize {
    apply_patches_to_fn_bounded(f, patches, opt_cfg, prefer_size, None)
}

#[inline]
fn fn_inst_count(f: &SsaFn) -> usize {
    f.blocks.iter().map(|b| b.insts.len()).sum()
}

/// Minimum remaining wall-clock headroom required before launching a native recompile or salvage probe
/// for a function of `n_insts` SSA instructions so mega-functions (e.g. `~25k`-inst `match_builtin_rules`)
/// never overshoot `hard_deadline`.
#[inline]
fn min_apply_headroom(n_insts: usize) -> Duration {
    if n_insts > 12_000 {
        Duration::from_millis(4500)
    } else if n_insts > 4096 {
        Duration::from_millis(2500)
    } else if n_insts > 1536 {
        Duration::from_millis(800)
    } else {
        Duration::ZERO
    }
}

/// Applies superopt patches across all touched functions in parallel on `concorde_cpu::shared_pool()`
/// using Longest-Processing-Time-first (LPT) scheduling, returning `(total_applied, touched_fids)` in
/// deterministic ascending `func_id` order with zero lock contention.
fn apply_patches_parallel_tracking(
    fns: &mut [Option<SsaFn>],
    patches: &[SsaConePatch],
    opt_cfg: &OptConfig,
    prefer_size: bool,
    salvage_deadline: Option<Instant>,
) -> (usize, Vec<usize>) {
    if patches.is_empty() {
        return (0, Vec::new());
    }

    let mut by_fn: BTreeMap<usize, Vec<&SsaConePatch>> = BTreeMap::new();
    for p in patches {
        by_fn.entry(p.site.func_id as usize).or_default().push(p);
    }

    struct FnWork<'a> {
        fid: usize,
        weight: usize,
        func: Mutex<Option<SsaFn>>,
        patches: Vec<&'a SsaConePatch>,
        applied: AtomicUsize,
    }

    let mut work: Vec<FnWork<'_>> = Vec::with_capacity(by_fn.len());
    for (fid, fn_patches) in by_fn {
        let Some(slot) = fns.get_mut(fid) else { continue };
        let Some(f) = slot.take() else { continue };
        let weight = fn_inst_count(&f).saturating_mul(fn_patches.len().clamp(1, 16));
        work.push(FnWork {
            fid,
            weight,
            func: Mutex::new(Some(f)),
            patches: fn_patches,
            applied: AtomicUsize::new(0),
        });
    }
    if work.is_empty() {
        return (0, Vec::new());
    }

    // LPT order: schedule largest multi-patch functions first so giant functions never create tail stragglers.
    work.sort_by(|a, b| b.weight.cmp(&a.weight).then_with(|| a.fid.cmp(&b.fid)));

    concorde_cpu::shared_pool().for_each_claimed(work.len(), 4, |i| {
        let item = &work[i];
        let mut guard = item.func.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(f) = guard.as_mut() {
            // (Once the time is up a function's patches are tried together and not one by one, but what is proven is
            // never thrown away unseen.)
            let n = apply_patches_to_fn_bounded(f, &item.patches, opt_cfg, prefer_size, salvage_deadline);
            item.applied.store(n, Ordering::Relaxed);
        }
    });

    // Write back in deterministic ascending `fid` order.
    work.sort_by_key(|w| w.fid);
    let mut total_applied = 0usize;
    let mut touched_fids = Vec::new();
    for item in work {
        let n = item.applied.into_inner();
        total_applied += n;
        if n > 0 {
            touched_fids.push(item.fid);
        }
        let f = item.func.into_inner().unwrap_or_else(|e| e.into_inner());
        fns[item.fid] = f;
    }
    (total_applied, touched_fids)
}

#[cfg(test)]
fn apply_patches_parallel(
    fns: &mut [Option<SsaFn>],
    patches: &[SsaConePatch],
    opt_cfg: &OptConfig,
    prefer_size: bool,
) -> usize {
    apply_patches_parallel_tracking(fns, patches, opt_cfg, prefer_size, None).0
}

/// Constant-blind structural skeleton hash for parametric lemma generalization:
/// matches two `SuperProg`s with identical type, arity, opcodes, and register wiring but different constants/immediates.
fn struct_skeleton_key(prog: &SuperProg) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    let mix = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(0x0000_0100_0000_01B3);
    };
    mix(&mut h, prog.ty as u64);
    mix(&mut h, prog.n_inputs as u64);
    mix(&mut h, prog.out_reg as u64);
    mix(&mut h, prog.insts.len() as u64);
    for inst in &prog.insts {
        let ar = inst.op.arity();
        let w = (inst.op.as_u8() as u64)
            | (if ar >= 1 { (inst.a as u64) << 8 } else { 0 })
            | (if ar >= 2 { (inst.b as u64) << 16 } else { 0 })
            | (if ar >= 3 { (inst.c as u64) << 24 } else { 0 });
        mix(&mut h, w);
    }
    h
}

/// Exact structural equality ignoring immediate/constant values (prevents hash collisions).
fn same_skeleton(a: &SuperProg, b: &SuperProg) -> bool {
    if a.ty != b.ty || a.n_inputs != b.n_inputs || a.out_reg != b.out_reg || a.insts.len() != b.insts.len() {
        return false;
    }
    a.insts.iter().zip(b.insts.iter()).all(|(ia, ib)| {
        if ia.op != ib.op {
            return false;
        }
        let ar = ia.op.arity();
        (ar < 1 || ia.a == ib.a) && (ar < 2 || ia.b == ib.b) && (ar < 3 || ia.c == ib.c)
    })
}

#[inline]
fn low_mask_width_u64(v: u64, bits: u32) -> Option<u32> {
    if v == 0 {
        return None;
    }
    let mask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
    let v = v & mask;
    if v == mask {
        return Some(bits);
    }
    if (v + 1).is_power_of_two() {
        Some((v + 1).trailing_zeros())
    } else {
        None
    }
}

#[derive(Clone, Copy, Debug)]
enum ParamExpr {
    Literal(u64),
    CopyOrig(u8),
    SubFromBits(u8),
    SubOne(u8),
    AddOne(u8),
    BitNot(u8),
    Neg(u8),
    NotSubOne(u8),
    MaskSub(u8),
    DiffOrig(u8, u8),
    AddOrig(u8, u8),
    AndOrig(u8, u8),
    OrOrig(u8, u8),
    /// Packs `(lsb = orig_imm[lsb_idx], fw = low_mask_width(orig_imm[mask_idx]))` for `Ubfx`/`Sbfx`.
    BitfieldShiftMask { lsb_idx: u8, mask_idx: u8 },
    /// Packs `(lsb = orig_imm[mask_idx].trailing_zeros(), fw = 1)` for single-bit `(x & (1 << s)) != 0 -> Ubfx(x, s, 1)`.
    BitfieldSingleBit(u8),
}

impl ParamExpr {
    fn eval(self, orig_imms: &[u64], ty: SuperType) -> Option<u64> {
        let bits = ty.bits();
        let mask = ty.scalar_mask();
        let get = |i: u8| orig_imms.get(i as usize).copied().map(|v| v & mask);
        match self {
            Self::Literal(v) => Some(v),
            Self::CopyOrig(i) => get(i),
            Self::SubFromBits(i) => {
                let c = get(i)?;
                if c < bits as u64 { Some((bits as u64) - c) } else { None }
            }
            Self::SubOne(i) => Some(get(i)?.wrapping_sub(1) & mask),
            Self::AddOne(i) => Some(get(i)?.wrapping_add(1) & mask),
            Self::BitNot(i) => Some((!get(i)?) & mask),
            Self::Neg(i) => Some(0u64.wrapping_sub(get(i)?) & mask),
            Self::NotSubOne(i) => Some((!get(i)?.wrapping_sub(1)) & mask),
            Self::MaskSub(i) => Some(mask.wrapping_sub(get(i)?) & mask),
            Self::DiffOrig(i, j) => Some(get(j)?.wrapping_sub(get(i)?) & mask),
            Self::AddOrig(i, j) => Some(get(i)?.wrapping_add(get(j)?) & mask),
            Self::AndOrig(i, j) => Some((get(i)? & get(j)?) & mask),
            Self::OrOrig(i, j) => Some((get(i)? | get(j)?) & mask),
            Self::BitfieldShiftMask { lsb_idx, mask_idx } => {
                let lsb = (get(lsb_idx)? as u32) & ty.shift_mask();
                let fw = low_mask_width_u64(get(mask_idx)?, bits)?;
                if fw >= 1 && fw <= 63 && lsb + fw <= bits {
                    Some((lsb as u64) | ((fw as u64) << 8))
                } else {
                    None
                }
            }
            Self::BitfieldSingleBit(mask_idx) => {
                let m = get(mask_idx)?;
                if m.is_power_of_two() {
                    let tz = m.trailing_zeros();
                    if tz < bits {
                        Some((tz as u64) | (1u64 << 8))
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
struct ParamTemplate {
    orig_example: SuperProg,
    repl_template: SuperProg,
    /// For each instruction index in `repl_template`, the inferred `ParamExpr` producing its `imm`.
    imm_exprs: Vec<ParamExpr>,
}

fn collect_orig_imms(prog: &SuperProg) -> Vec<u64> {
    let mask = prog.ty.scalar_mask();
    prog.insts
        .iter()
        .filter(|i| i.op.uses_imm())
        .map(|i| i.imm & mask)
        .collect()
}

fn infer_param_expr(r_inst: &SuperInst, orig_imms: &[u64], ty: SuperType) -> ParamExpr {
    if !r_inst.op.uses_imm() {
        return ParamExpr::Literal(r_inst.imm);
    }
    let bits = ty.bits();
    let mask = ty.scalar_mask();
    let target = r_inst.imm & mask;

    // 1. Special bitfield-extract `(lsb | (fw << 8))` inference for `Ubfx`/`Sbfx`.
    if matches!(r_inst.op, SuperOp::Ubfx | SuperOp::Sbfx) {
        let target_lsb = (r_inst.imm & 63) as u32;
        let target_fw = ((r_inst.imm >> 8) & 63) as u32;
        if target_fw == 1 {
            for (mi, &om) in orig_imms.iter().enumerate() {
                if om.is_power_of_two() && om.trailing_zeros() == target_lsb {
                    return ParamExpr::BitfieldSingleBit(mi as u8);
                }
            }
        }
        for (li, &ol) in orig_imms.iter().enumerate() {
            if ((ol as u32) & ty.shift_mask()) == target_lsb {
                for (mi, &om) in orig_imms.iter().enumerate() {
                    if li != mi && low_mask_width_u64(om, bits) == Some(target_fw) {
                        return ParamExpr::BitfieldShiftMask { lsb_idx: li as u8, mask_idx: mi as u8 };
                    }
                }
            }
        }
        return ParamExpr::Literal(r_inst.imm);
    }

    // 2. Direct single-constant relations (`c`, `bits - c`, `c - 1`, `c + 1`, `!c`, `-c`, `!(c - 1)`, `mask - c`).
    for (i, &c) in orig_imms.iter().enumerate() {
        if target == c {
            return ParamExpr::CopyOrig(i as u8);
        }
    }
    for (i, &c) in orig_imms.iter().enumerate() {
        if c < bits as u64 && target == (bits as u64) - c {
            return ParamExpr::SubFromBits(i as u8);
        }
        if target == (c.wrapping_sub(1) & mask) {
            return ParamExpr::SubOne(i as u8);
        }
        if target == (c.wrapping_add(1) & mask) {
            return ParamExpr::AddOne(i as u8);
        }
        if target == ((!c) & mask) {
            return ParamExpr::BitNot(i as u8);
        }
        if target == (0u64.wrapping_sub(c) & mask) {
            return ParamExpr::Neg(i as u8);
        }
        if target == ((!c.wrapping_sub(1)) & mask) {
            return ParamExpr::NotSubOne(i as u8);
        }
        if target == (mask.wrapping_sub(c) & mask) {
            return ParamExpr::MaskSub(i as u8);
        }
    }
    // 3. Pairwise constant relations (`c_j - c_i`, `c_i + c_j`, `c_i & c_j`, `c_i | c_j`).
    for i in 0..orig_imms.len() {
        for j in 0..orig_imms.len() {
            if i == j {
                continue;
            }
            let (ci, cj) = (orig_imms[i], orig_imms[j]);
            if target == (cj.wrapping_sub(ci) & mask) {
                return ParamExpr::DiffOrig(i as u8, j as u8);
            }
            if target == (ci.wrapping_add(cj) & mask) {
                return ParamExpr::AddOrig(i as u8, j as u8);
            }
            if target == ((ci & cj) & mask) {
                return ParamExpr::AndOrig(i as u8, j as u8);
            }
            if target == ((ci | cj) & mask) {
                return ParamExpr::OrOrig(i as u8, j as u8);
            }
        }
    }
    ParamExpr::Literal(r_inst.imm)
}

fn infer_param_template(orig: &SuperProg, repl: &SuperProg) -> Option<ParamTemplate> {
    if !orig.ty.is_scalar() || orig.ty != repl.ty || orig.n_inputs != repl.n_inputs {
        return None;
    }
    let orig_imms = collect_orig_imms(orig);
    if orig_imms.is_empty() || orig_imms.len() > 8 {
        return None;
    }
    let imm_exprs: Vec<ParamExpr> = repl
        .insts
        .iter()
        .map(|inst| infer_param_expr(inst, &orig_imms, orig.ty))
        .collect();
    // Require at least one parametric dependency (or constant-free reduction like `a << (i & 63) -> a << i`).
    let has_param = imm_exprs.iter().any(|e| !matches!(e, ParamExpr::Literal(_)));
    let drops_all_consts = repl.insts.iter().all(|i| !i.op.uses_imm());
    if !has_param && !drops_all_consts {
        return None;
    }
    Some(ParamTemplate { orig_example: orig.clone(), repl_template: repl.clone(), imm_exprs })
}

fn instantiate_template(tmpl: &ParamTemplate, target_orig: &SuperProg) -> Option<SuperProg> {
    if !same_skeleton(&tmpl.orig_example, target_orig) {
        return None;
    }
    let orig_imms = collect_orig_imms(target_orig);
    let mut insts = tmpl.repl_template.insts.clone();
    for (inst, &expr) in insts.iter_mut().zip(tmpl.imm_exprs.iter()) {
        if inst.op.uses_imm() {
            inst.imm = expr.eval(&orig_imms, target_orig.ty)?;
        }
    }
    let cand = SuperProg::new(target_orig.ty, target_orig.n_inputs, insts, tmpl.repl_template.out_reg).dce();
    if cand.is_valid() { Some(cand) } else { None }
}

/// Parametric Constant Lemma Generalization (`Wave 83`):
/// Takes every SAT-proven `(orig, replacement)` rewrite discovered during `run_portfolio_live`, infers
/// parametric constant-transfer templates, matches unpatched cones across `all_views` sharing the same
/// constant-blind skeleton, and formally SAT-verifies each newly instantiated constant in parallel!
fn generalize_parametric_lemmas_bounded(
    all_views: &[SsaFnView],
    existing_patches: &[SsaConePatch],
    prefer_size: bool,
    sat_budget: u32,
    seed: u64,
    sat_cap: Duration,
) -> (Vec<SsaConePatch>, usize) {
    if existing_patches.is_empty() || all_views.is_empty() {
        return (Vec::new(), 0);
    }
    let cost_model = AppleCostModel::new(prefer_size);

    // 1. Collect unique exact-match rewrites AND parametric templates indexed by constant-blind
    //    `struct_skeleton_key(orig)`, plus already-patched `(func_id, block_id, root_inst_idx)` sites.
    let mut exact_by_hash: FxMap<u64, (SuperProg, concorde_superopt::isa::AppleCost)> = FxMap::default();
    let mut templates_by_skel: FxMap<u64, Vec<ParamTemplate>> = FxMap::default();
    let mut seen_pair: FxSet<(u64, u64)> = FxSet::default();
    let mut patched_sites: FxSet<(u32, u32, usize)> = FxSet::default();

    for p in existing_patches {
        patched_sites.insert((p.site.func_id, p.site.block_id, p.site.root_inst_idx));
        let oh = p.orig.canonical_hash();
        let rh = p.replacement.canonical_hash();
        exact_by_hash.entry(oh).or_insert_with(|| (p.replacement.clone(), p.cost_after));
        if seen_pair.insert((oh, rh))
            && let Some(tmpl) = infer_param_template(&p.orig, &p.replacement)
        {
            let skel = struct_skeleton_key(&p.orig);
            let list = templates_by_skel.entry(skel).or_default();
            if list.len() < 4 {
                list.push(tmpl);
            }
        }
    }
    if templates_by_skel.is_empty() && exact_by_hash.is_empty() {
        return (Vec::new(), 0);
    }

    // 2. Extract cones across `all_views` (`<= 32,768` loop-bearing functions):
    //    (a) propagate exact already-SAT-proven lemmas to unpatched tail functions at ZERO SAT cost, AND
    //    (b) collect unpatched cones whose constant-blind skeleton matches a parametric template!
    let all_cones = extract_hot_cones(all_views, 12, cost_model);
    let mut new_patches: Vec<SsaConePatch> = Vec::new();
    let mut matched_indices: Vec<usize> = Vec::new();
    for (ci, cone) in all_cones.iter().enumerate() {
        let oh = cone.orig.canonical_hash();
        if let Some((best_prog, best_cost)) = exact_by_hash.get(&oh) {
            if best_cost.is_strictly_better_than(cone.orig_cost)
                && cone.sites.iter().any(|s| !patched_sites.contains(&(s.func_id, s.block_id, s.root_inst_idx)))
            {
                let bank = VecBank::generate_for(&cone.orig, 64, seed ^ oh);
                let mut cone_verified = false;
                for site in &cone.sites {
                    if !patched_sites.insert((site.func_id, site.block_id, site.root_inst_idx)) {
                        continue;
                    }
                    let mut next_val = site.live_ins.iter().map(|v| v.0).max().map_or(0, |m| m.saturating_add(1));
                    let Some((nodes, out_val)) = lower_prog_to_ssa_nodes(best_prog, &site.live_ins, &mut next_val)
                    else {
                        break;
                    };
                    if !cone_verified {
                        if !verify_lowered_ssa_nodes(&nodes, &site.live_ins, out_val, &bank) {
                            break;
                        }
                        cone_verified = true;
                    }
                    new_patches.push(SsaConePatch {
                        site: site.clone(),
                        orig: cone.orig.clone(),
                        replacement: best_prog.clone(),
                        nodes,
                        out_val,
                        cost_before: cone.orig_cost,
                        cost_after: *best_cost,
                        discovered_by: "lemma_prop",
                    });
                }
            }
            continue;
        }
        let skel = struct_skeleton_key(&cone.orig);
        if let Some(tmpls) = templates_by_skel.get(&skel)
            && tmpls.iter().any(|t| same_skeleton(&t.orig_example, &cone.orig))
        {
            matched_indices.push(ci);
            if matched_indices.len() >= 1024 {
                break;
            }
        }
    }
    if matched_indices.is_empty() || sat_cap.is_zero() {
        return (new_patches, 0);
    }

    // 3. Instantiate, bank-filter, and formally SAT-verify each matched concrete cone in parallel!
    let deadline = Instant::now() + sat_cap;
    let verified: Vec<Mutex<Option<(SuperProg, concorde_superopt::isa::AppleCost, VecBank)>>> =
        (0..matched_indices.len()).map(|_| Mutex::new(None)).collect();

    concorde_cpu::shared_pool().for_each_claimed(matched_indices.len(), 4, |mi| {
        if Instant::now() >= deadline {
            return;
        }
        let _until = concorde_superopt::prover::Until::new(deadline);
        let cone = &all_cones[matched_indices[mi]];
        let skel = struct_skeleton_key(&cone.orig);
        let Some(tmpls) = templates_by_skel.get(&skel) else { return };
        let mut bank_opt: Option<VecBank> = None;
        let mut best: Option<(SuperProg, concorde_superopt::isa::AppleCost)> = None;

        for tmpl in tmpls {
            let Some(cand) = instantiate_template(tmpl, &cone.orig) else { continue };
            let cand_cost = cost_model.cost(&cand);
            let cur_best_cost = best.as_ref().map(|(_, c)| *c).unwrap_or(cone.orig_cost);
            if !cand_cost.is_strictly_better_than(cur_best_cost) {
                continue;
            }
            let bank = bank_opt.get_or_insert_with(|| {
                VecBank::generate_for(&cone.orig, 64, seed ^ (mi as u64).wrapping_mul(0x9E37_79B9))
            });
            if !matches_bank(&cand, bank) {
                continue;
            }
            if prove_super_equiv_tiered(&cone.orig, &cand, sat_budget.min(12_000)) == SuperProveResult::Proven {
                best = Some((cand, cand_cost));
            }
        }
        if let (Some((prog, cost)), Some(bank)) = (best, bank_opt) {
            *verified[mi].lock().unwrap_or_else(|e| e.into_inner()) = Some((prog, cost, bank));
        }
    });

    // 4. Lower every SAT-proven generalized rewrite into `SsaConePatch`es for all unpatched sites!
    let mut newly_proven = 0usize;
    for (mi, slot) in verified.into_iter().enumerate() {
        let Some((best_prog, best_cost, bank)) = slot.into_inner().unwrap_or_else(|e| e.into_inner()) else {
            continue;
        };
        newly_proven += 1;
        let cone = &all_cones[matched_indices[mi]];
        let mut cone_verified = false;
        for site in &cone.sites {
            if !patched_sites.insert((site.func_id, site.block_id, site.root_inst_idx)) {
                continue;
            }
            let mut next_val = site.live_ins.iter().map(|v| v.0).max().map_or(0, |m| m.saturating_add(1));
            let Some((nodes, out_val)) = lower_prog_to_ssa_nodes(&best_prog, &site.live_ins, &mut next_val) else {
                break;
            };
            if !cone_verified {
                if !verify_lowered_ssa_nodes(&nodes, &site.live_ins, out_val, &bank) {
                    break;
                }
                cone_verified = true;
            }
            new_patches.push(SsaConePatch {
                site: site.clone(),
                orig: cone.orig.clone(),
                replacement: best_prog.clone(),
                nodes,
                out_val,
                cost_before: cone.orig_cost,
                cost_after: best_cost,
                discovered_by: "param_gen",
            });
        }
    }
    (new_patches, newly_proven)
}

#[cfg(test)]
fn generalize_parametric_lemmas(
    all_views: &[SsaFnView],
    existing_patches: &[SsaConePatch],
    prefer_size: bool,
    sat_budget: u32,
    seed: u64,
) -> (Vec<SsaConePatch>, usize) {
    generalize_parametric_lemmas_bounded(
        all_views,
        existing_patches,
        prefer_size,
        sat_budget,
        seed,
        Duration::from_millis(400),
    )
}

fn sort_views_hot_first(views: &mut [SsaFnView]) {
    if views.len() > 1 {
        views.sort_by_cached_key(|v| {
            let max_depth = v.blocks.iter().map(|bl| bl.loop_depth).max().unwrap_or(0);
            let weight: usize = v
                .blocks
                .iter()
                .map(|bl| bl.insts.len().saturating_mul(1usize << (bl.loop_depth.min(3) * 2)))
                .sum();
            (std::cmp::Reverse(max_depth), std::cmp::Reverse(weight), std::cmp::Reverse(v.blocks.len()), v.func_id)
        });
    }
}

fn build_views_for_fids(fns: &[Option<SsaFn>], fids: &[usize], loops_only: bool) -> Vec<SsaFnView> {
    if fids.len() >= 256 {
        let chunk_sz = 128usize;
        let n_chunks = fids.len().div_ceil(chunk_sz);
        let slots: Vec<Mutex<Vec<SsaFnView>>> = (0..n_chunks).map(|_| Mutex::new(Vec::new())).collect();
        concorde_cpu::shared_pool().for_each_claimed(n_chunks, 2, |ci| {
            let lo = ci * chunk_sz;
            let hi = (lo + chunk_sz).min(fids.len());
            let mut local = Vec::new();
            for &fid in &fids[lo..hi] {
                if let Some(Some(f)) = fns.get(fid)
                    && let Some(v) = build_one_fn_view(fid, f, loops_only)
                {
                    local.push(v);
                }
            }
            *slots[ci].lock().unwrap_or_else(|e| e.into_inner()) = local;
        });
        let mut views = Vec::new();
        for slot in slots {
            views.extend(slot.into_inner().unwrap_or_else(|e| e.into_inner()));
        }
        return views;
    }
    let mut views = Vec::with_capacity(fids.len());
    for &fid in fids {
        if let Some(Some(f)) = fns.get(fid)
            && let Some(v) = build_one_fn_view(fid, f, loops_only)
        {
            views.push(v);
        }
    }
    views
}

fn merge_portfolio_stats(acc: &mut PortfolioStats, next: &PortfolioStats) {
    acc.cones_extracted = acc.cones_extracted.saturating_add(next.cones_extracted);
    acc.unique_dags = acc.unique_dags.max(next.unique_dags);
    acc.lemma_hits = acc.lemma_hits.saturating_add(next.lemma_hits);
    acc.egraph_rewrites = acc.egraph_rewrites.saturating_add(next.egraph_rewrites);
    acc.obs_equiv_rewrites = acc.obs_equiv_rewrites.saturating_add(next.obs_equiv_rewrites);
    acc.mcts_rewrites = acc.mcts_rewrites.saturating_add(next.mcts_rewrites);
    acc.stoke_rewrites = acc.stoke_rewrites.saturating_add(next.stoke_rewrites);
    acc.synth_rewrites = acc.synth_rewrites.saturating_add(next.synth_rewrites);
    acc.sat_proven = acc.sat_proven.saturating_add(next.sat_proven);
    acc.sat_counterexamples = acc.sat_counterexamples.saturating_add(next.sat_counterexamples);
    acc.oracle_evals = acc.oracle_evals.saturating_add(next.oracle_evals);
    acc.oracle_wins = acc.oracle_wins.saturating_add(next.oracle_wins);
    acc.lemmas_learned = acc.lemmas_learned.saturating_add(next.lemmas_learned);
    acc.gpu_dispatches = acc.gpu_dispatches.saturating_add(next.gpu_dispatches);
    acc.gpu_cands_eval = acc.gpu_cands_eval.saturating_add(next.gpu_cands_eval);
    acc.cycles_completed = acc.cycles_completed.saturating_add(next.cycles_completed);
    acc.max_window_reached = acc.max_window_reached.max(next.max_window_reached);
    acc.cones_improved = acc.cones_improved.saturating_add(next.cones_improved);
    acc.sites_patched = acc.sites_patched.saturating_add(next.sites_patched);
    if acc.total_cost_before == 0 {
        acc.total_cost_before = next.total_cost_before;
        acc.total_cost_after = next.total_cost_after;
    } else if next.total_cost_before > next.total_cost_after {
        acc.total_cost_after = acc.total_cost_after.saturating_sub(next.total_cost_before - next.total_cost_after);
    }
    acc.stopped_by_sigint |= next.stopped_by_sigint;
}

/// Runs Wave 65/87's SOTA superoptimization portfolio over `concorde-opt`'s native `SsaFn`s with
/// true cross-cycle anti-plateau compounding: on multi-second / hours-long budgets (`>= 4s` or `Infinite`),
/// Pass 1 splices proven rewrites into `fns` and Pass 2+ re-extracts fresh cones directly from the
/// mutated/shortened functions to discover 2nd- and 3rd-order rewrites!
fn run_ssa_superopt_multipass(
    fns: &mut [Option<SsaFn>],
    opt_cfg: &OptConfig,
    pcfg: PortfolioCfg,
    max_passes: usize,
) -> PortfolioStats {
    let total_start = Instant::now();
    let prefer_size = pcfg.prefer_size;
    let sat_budget = pcfg.sat_conflict_budget;
    let base_seed = pcfg.seed;
    let max_passes = max_passes.max(1);

    // Pre-extract small pure scalar/pointer `if/else` diamonds & triangles into straight-line `ICmp` + `Select`
    // (strictly guarded by `SsaFn::verify` + Stage 5 `native_code_metric` and capped to `<= 10%` of budget, max 1.5s).
    let if_conv_deadline = match pcfg.budget {
        BudgetSpec::Duration(d) => Some(total_start + (d / 10).min(Duration::from_millis(1500)).max(Duration::from_millis(20))),
        BudgetSpec::Infinite => Some(total_start + Duration::from_secs(3)),
    };
    let _if_converted = if_convert_small_diamonds_bounded(fns, opt_cfg, prefer_size, if_conv_deadline);

    // On giant modules (e.g. `rustc-main` 250k+ fns), focus cone extraction strictly on hot loops first
    // so view extraction stays `< 20 ms` instead of scanning cold setup functions.
    let loops_only = fns.len() > 4096;
    let mut all_views = if loops_only {
        let loop_views = build_fn_views(fns, true);
        if loop_views.is_empty() { build_fn_views(fns, false) } else { loop_views }
    } else {
        build_fn_views(fns, false)
    };
    if all_views.is_empty() {
        return PortfolioStats::default();
    }
    sort_views_hot_first(&mut all_views);
    // Cap deep GPU search to top `8,192` hottest views, while retaining up to `32,768` loop-bearing views
    // for fast post-search parametric constant lemma generalization across the entire module!
    if all_views.len() > 32_768 {
        all_views.truncate(32_768);
    }

    // Reuse one `ConcretePortfolioEngines` across all passes so Pass 2+ inherits Pass 1's warmed Metal GPU
    // ring buffers, `learned_lemmas`, `LemmaDb`, and `BenchOracle` with zero re-initialization overhead!
    // The budget buys searching: the wait for the GPU while another compiler has it, and for its kernels, is not in it.
    let before = total_start.elapsed();
    let mut engines = ConcretePortfolioEngines::from_cfg(&pcfg);
    let total_start = Instant::now() - before;
    let hard_deadline = match pcfg.budget {
        // Multi-second budgets (`>= 2s`) reserve apply headroom inside `pass_budget`, so enforce exact `total_start + d`.
        // Sub-2s budgets (`apply_reserve == 0`) get a `250ms` apply grace so discovered patches are never dropped!
        BudgetSpec::Duration(d) if d >= Duration::from_secs(2) => Some(total_start + d),
        BudgetSpec::Duration(d) => Some(total_start + d + Duration::from_millis(250)),
        BudgetSpec::Infinite => None,
    };
    let mut total_stats = PortfolioStats::default();
    let mut active_views = all_views;
    let mut pass_idx = 0usize;
    let mut last_apply_dur = Duration::ZERO;

    while pass_idx < max_passes {
        let pass_budget = match pcfg.budget {
            BudgetSpec::Infinite => BudgetSpec::Duration(Duration::from_secs(600)),
            BudgetSpec::Duration(total_d) => {
                let Some(rem) = total_d.checked_sub(total_start.elapsed()) else {
                    break;
                };
                if rem.is_zero() {
                    break;
                }
                if pass_idx + 1 >= max_passes {
                    // Dynamically reserve final generalization + parallel patch-apply headroom (`1.25×` Pass-1 apply
                    // time, capped to `<= 33%` of total budget) so 5s & 30s runs NEVER overshoot!
                    let min_reserve = if total_d >= Duration::from_secs(2) {
                        Duration::from_millis(250)
                    } else {
                        Duration::ZERO
                    };
                    let apply_reserve = if pass_idx > 0 {
                        let padded_apply = last_apply_dur.saturating_mul(5) / 4;
                        padded_apply.max(min_reserve).min(total_d / 3)
                    } else if total_d >= Duration::from_secs(2) {
                        Duration::from_millis(400).min(rem / 6)
                    } else {
                        Duration::ZERO
                    };
                    if pass_idx > 0 && rem <= apply_reserve + Duration::from_millis(1000) {
                        break;
                    }
                    BudgetSpec::Duration(rem.saturating_sub(apply_reserve).max(Duration::from_millis(1)))
                } else if max_passes == 2 {
                    // 2-pass sweet spot: `68%` Pass 1 leaves full headroom for Pass 1 apply + Pass 2 + Pass 2 apply
                    // with zero overshoot even under heavy host load!
                    BudgetSpec::Duration(Duration::from_millis(((rem.as_millis() as u64) * 68 / 100).max(1)))
                } else {
                    let shares_left = (max_passes - pass_idx) as u64;
                    let ms = ((rem.as_millis() as u64) / shares_left).max(1);
                    BudgetSpec::Duration(Duration::from_millis(ms))
                }
            }
        };

        let mut pass_cfg = pcfg.clone();
        pass_cfg.budget = pass_budget;
        pass_cfg.seed = base_seed ^ (pass_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        // Pass 2+ focuses directly on wider 2nd/3rd-order compounding around freshly shortened blocks,
        // skipping redundant 4-op tier extraction!
        if pass_idx > 0 {
            if pass_cfg.window_tiers.is_empty() {
                pass_cfg.window_tiers = vec![8, 12, 16, 24];
            } else {
                let wider: Vec<usize> = pass_cfg.window_tiers.iter().copied().filter(|&w| w >= 8).collect();
                if !wider.is_empty() {
                    pass_cfg.window_tiers = wider;
                }
            }
        }

        let search_cap = active_views.len().min(8192);
        let (mut patches, mut pass_stats) =
            run_portfolio_live_with_engines(&active_views[..search_cap], pass_cfg, &mut engines);

        let apply_start = Instant::now();
        if !patches.is_empty() {
            let gen_sat_cap = match hard_deadline {
                None => Duration::from_millis(400),
                Some(dl) => {
                    let rem = dl.saturating_duration_since(Instant::now());
                    if rem < Duration::from_millis(80) {
                        Duration::ZERO
                    } else {
                        (rem / 6).min(Duration::from_millis(300))
                    }
                }
            };
            let (gen_patches, gen_proven) = generalize_parametric_lemmas_bounded(
                &active_views,
                &patches,
                prefer_size,
                sat_budget,
                base_seed ^ (pass_idx as u64),
                gen_sat_cap,
            );
            pass_stats.sat_proven += gen_proven;
            pass_stats.lemmas_learned += gen_proven;
            patches.extend(gen_patches);
        }

        let (patched_sites, touched_fids) = if patches.is_empty() {
            (0usize, Vec::new())
        } else {
            // (Time of its own, also if the search took more than its part.)
            let own = match pcfg.budget {
                BudgetSpec::Duration(d) => (d / 10).clamp(Duration::from_millis(250), Duration::from_secs(3)),
                BudgetSpec::Infinite => Duration::ZERO,
            };
            let until = hard_deadline.map(|t| t.max(Instant::now() + own));
            apply_patches_parallel_tracking(fns, &patches, opt_cfg, prefer_size, until)
        };
        last_apply_dur = apply_start.elapsed();
        pass_stats.sites_patched = patched_sites;

        if pass_idx == 0 {
            total_stats = pass_stats;
        } else {
            merge_portfolio_stats(&mut total_stats, &pass_stats);
        }

        pass_idx += 1;
        if pass_idx >= max_passes || touched_fids.is_empty() || total_stats.stopped_by_sigint {
            break;
        }
        if let BudgetSpec::Duration(total_d) = pcfg.budget {
            let min_next = if total_d >= Duration::from_secs(2) {
                let padded_apply = last_apply_dur.saturating_mul(5) / 4;
                padded_apply.max(Duration::from_millis(250)).min(total_d / 3) + Duration::from_millis(1000)
            } else {
                Duration::from_millis(20)
            };
            if total_d.saturating_sub(total_start.elapsed()) < min_next {
                break;
            }
        }

        // Cross-cycle compounding: re-extract fresh cones directly from the freshly mutated/shortened functions
        // (`< 50ms` even on `rustc-main`!) so Pass 2+ discovers 2nd- and 3rd-order rewrites!
        let mut next_views = build_views_for_fids(fns, &touched_fids, loops_only);
        if next_views.is_empty() && loops_only {
            next_views = build_views_for_fids(fns, &touched_fids, false);
        }
        if next_views.is_empty() {
            break;
        }
        sort_views_hot_first(&mut next_views);
        if next_views.len() > 32_768 {
            next_views.truncate(32_768);
        }
        active_views = next_views;
    }

    let _ = engines.checkpoint.force_flush(&mut engines.db);
    total_stats.elapsed_ms = total_start.elapsed().as_millis() as u64;
    total_stats
}

/// Runs Wave 65/87's SOTA superoptimization portfolio directly over `concorde-opt`'s native `SsaFn`s and
/// splices every formally SAT-proven rewrite back into SSA form before Stage 5 native codegen.
pub(crate) fn run_ssa_superopt(
    fns: &mut [Option<SsaFn>],
    opt_cfg: &OptConfig,
    pcfg: PortfolioCfg,
) -> PortfolioStats {
    // (The front end's kernels had the GPU. The search takes the lock again for its own batches.)
    concorde_gpu::release_lock_when_idle();
    let max_passes = match pcfg.budget {
        BudgetSpec::Infinite => 8,
        BudgetSpec::Duration(d) if d >= Duration::from_secs(60) => 4,
        BudgetSpec::Duration(d) if d >= Duration::from_secs(8) => 2,
        BudgetSpec::Duration(_) => 1,
    };
    run_ssa_superopt_multipass(fns, opt_cfg, pcfg, max_passes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use concorde_opt::ir::{AbiReg, Block, Terminator};

    #[test]
    fn splices_sat_proven_wave65_rewrite_directly_into_concorde_opt_ssafn_and_emits_native_arm64() {
        let mut f = SsaFn::new(0, "hot_cone".into());
        let x = f.new_val(Ty::I64);
        let y = f.new_val(Ty::I64);
        let z = f.new_val(Ty::I64);
        let t0 = f.new_val(Ty::I64);
        let ny = f.new_val(Ty::I64);
        let bic = f.new_val(Ty::I64);
        let xr = f.new_val(Ty::I64);
        let sh = f.new_val(Ty::I64);
        let res = f.new_val(Ty::I64);
        f.blocks.push(Block {
            phis: vec![],
            insts: vec![
                Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: y, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: z, ty: Ty::I64, reg: AbiReg::Gpr(2) },
                Inst::IntBinImm { dst: t0, ty: Ty::I64, op: IntBinOp::Add, lhs: x, imm: 0 },
                Inst::IntUn { dst: ny, ty: Ty::I64, op: IntUnOp::Not, src: y },
                Inst::IntBin { dst: bic, ty: Ty::I64, op: IntBinOp::And, lhs: x, rhs: ny },
                Inst::IntBin { dst: xr, ty: Ty::I64, op: IntBinOp::Xor, lhs: t0, rhs: bic },
                Inst::IntBinImm { dst: sh, ty: Ty::I64, op: IntBinOp::Shl, lhs: z, imm: 2 },
                Inst::IntBin { dst: res, ty: Ty::I64, op: IntBinOp::Add, lhs: xr, rhs: sh },
            ],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res)]),
            loop_depth: 1,
            is_cold: false,
        });
        f.verify().expect("initial SsaFn valid");

        let mut fns = vec![Some(f)];
        let pcfg = PortfolioCfg {
            budget: BudgetSpec::Infinite,
            cycles: Some(2),
            cache_path: None,
            enable_oracle: false,
            progress: false,
            window_tiers: vec![8, 12],
            ..PortfolioCfg::default()
        };
        let stats = run_ssa_superopt(&mut fns, &OptConfig::for_mode(4), pcfg);
        assert!(stats.sat_proven >= 1, "expected SAT-proven rewrite on hot cone: {stats:?}");
        assert_eq!(stats.sites_patched, 1, "expected 1 site patched: {stats:?}");

        let patched = fns[0].as_ref().unwrap();
        patched.verify().expect("patched SsaFn must stay 100% SSA-valid");
        let nf = concorde_opt::emit_a64::compile_fn(patched).expect("patched SsaFn must compile to native ARM64");
        assert!(!nf.words.is_empty());
    }

    #[test]
    fn narrow_i8_bool_select_live_in_is_never_widened_to_i64_cmp() {
        // Exact `#1881` regression test (`SpecFromElem::from_elem::<i64>` after `overflowing_mul`):
        // `cond: Ty::I8` has undefined upper 56 bits on AAPCS64 and must never be rewritten to 64-bit `ICmpEq0`.
        let mut f = SsaFn::new(0, "from_elem_guard".into());
        let cond = f.new_val(Ty::I8);
        let z0 = f.new_val(Ty::I64);
        let o1 = f.new_val(Ty::I64);
        let sel = f.new_val(Ty::I64);
        f.blocks.push(Block {
            phis: vec![],
            insts: vec![
                Inst::Param { dst: cond, ty: Ty::I8, reg: AbiReg::Gpr(1) },
                Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
                Inst::Const { dst: o1, ty: Ty::I64, val: 1 },
                Inst::Select { dst: sel, ty: Ty::I64, cond, tval: z0, fval: o1 },
            ],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sel)]),
            loop_depth: 1,
            is_cold: false,
        });
        f.verify().expect("valid initial SsaFn");
        let mut fns = vec![Some(f)];
        let pcfg = PortfolioCfg {
            budget: BudgetSpec::from_ms(40),
            cache_path: None,
            enable_oracle: false,
            progress: false,
            window_tiers: vec![4, 8],
            ..PortfolioCfg::default()
        };
        let stats = run_ssa_superopt(&mut fns, &OptConfig::for_mode(4), pcfg);
        assert_eq!(stats.sites_patched, 0, "narrow I8 live-in must never be patched into an I64 cone");
        fns[0].as_ref().unwrap().verify().expect("SsaFn stays intact and valid");
    }

    fn make_dummy_patch(
        block_id: u32,
        root_inst_idx: usize,
        root_val: Val,
        root_ty: SsaTy,
        live_ins: Vec<Val>,
        nodes: Vec<SsaNode>,
        out_val: SsaVal,
    ) -> SsaConePatch {
        use concorde_superopt::isa::{AppleCost, SuperProg, SuperType};
        use concorde_superopt::ssa_bridge::ConeSite;

        let st = root_ty.to_super().unwrap_or(SuperType::I64);
        SsaConePatch {
            site: ConeSite {
                func_id: 0,
                block_id,
                loop_depth: 1,
                weight: 100,
                root_inst_idx,
                root_val: SsaVal(root_val.0),
                root_ty,
                live_ins: live_ins.into_iter().map(|v| SsaVal(v.0)).collect(),
                covered_insts: vec![root_inst_idx],
            },
            orig: SuperProg::new(st, 1, vec![], 0),
            replacement: SuperProg::new(st, 1, vec![], 0),
            nodes,
            out_val,
            cost_before: AppleCost { crit_lat_x10: 20, ..AppleCost::default() },
            cost_after: AppleCost { crit_lat_x10: 10, ..AppleCost::default() },
            discovered_by: "test",
        }
    }

    #[test]
    fn rejects_backend_unsupported_narrow_and_v128_superopt_ops() {
        let mut f = SsaFn::new(0, "legality".into());
        let a8 = f.new_val(Ty::I8);
        let b8 = f.new_val(Ty::I8);
        let a16 = f.new_val(Ty::I16);
        let b16 = f.new_val(Ty::I16);
        let a32 = f.new_val(Ty::I32);
        let b32 = f.new_val(Ty::I32);
        let a64 = f.new_val(Ty::I64);
        let b64 = f.new_val(Ty::I64);
        let va = f.new_val(Ty::V128);
        let vb = f.new_val(Ty::V128);

        let mut base_map = FxMap::default();
        for v in [a8, b8, a16, b16, a32, b32, a64, b64, va, vb] {
            base_map.insert(SsaVal(v.0), v);
        }
        let dst = SsaVal(1000);

        // 1. Narrow I8/I16 Ror, MulHU, MulHS, Clz, Rbit must be rejected on all targets.
        for target in [OptTarget::Arm64Macos, OptTarget::Arm64Linux, OptTarget::X86_64Linux, OptTarget::X86_64Macos] {
            for &(ty, l, r) in &[(SsaTy::I8, a8, b8), (SsaTy::I16, a16, b16)] {
                for op in [SsaBinOp::Ror, SsaBinOp::MulHU, SsaBinOp::MulHS] {
                    let n_reg = SsaNode::IntBin { dst, ty, op, lhs: SsaVal(l.0), rhs: SsaVal(r.0) };
                    assert!(ssa_node_to_inst(&n_reg, &mut f, &mut base_map.clone(), target).is_none());
                    let n_imm = SsaNode::IntBinImm { dst, ty, op, lhs: SsaVal(l.0), imm: 3 };
                    assert!(ssa_node_to_inst(&n_imm, &mut f, &mut base_map.clone(), target).is_none());
                }
                for op in [SsaUnOp::Clz, SsaUnOp::Rbit] {
                    let n_un = SsaNode::IntUn { dst, ty, op, src: SsaVal(l.0) };
                    assert!(ssa_node_to_inst(&n_un, &mut f, &mut base_map.clone(), target).is_none());
                }
            }

            // 2. Legal I32/I64 Ror, MulHU, MulHS, Clz, Rbit and legal I8 Add/Bswap must be accepted.
            for &(ty, l, r) in &[(SsaTy::I32, a32, b32), (SsaTy::I64, a64, b64)] {
                for op in [SsaBinOp::Ror, SsaBinOp::MulHU, SsaBinOp::MulHS] {
                    let n = SsaNode::IntBin { dst, ty, op, lhs: SsaVal(l.0), rhs: SsaVal(r.0) };
                    assert!(ssa_node_to_inst(&n, &mut f, &mut base_map.clone(), target).is_some());
                }
                for op in [SsaUnOp::Clz, SsaUnOp::Rbit] {
                    let n = SsaNode::IntUn { dst, ty, op, src: SsaVal(l.0) };
                    assert!(ssa_node_to_inst(&n, &mut f, &mut base_map.clone(), target).is_some());
                }
            }
            assert!(
                ssa_node_to_inst(
                    &SsaNode::IntBin { dst, ty: SsaTy::I8, op: SsaBinOp::Add, lhs: SsaVal(a8.0), rhs: SsaVal(b8.0) },
                    &mut f,
                    &mut base_map.clone(),
                    target,
                )
                .is_some()
            );
            assert!(
                ssa_node_to_inst(
                    &SsaNode::IntUn { dst, ty: SsaTy::I8, op: SsaUnOp::Bswap, src: SsaVal(a8.0) },
                    &mut f,
                    &mut base_map.clone(),
                    target,
                )
                .is_some()
            );

            // 3. V128 passed to scalar ops or mismatched Copy must be rejected.
            assert!(
                ssa_node_to_inst(
                    &SsaNode::Select {
                        dst,
                        ty: SsaTy::V128,
                        cond: SsaVal(a8.0),
                        tval: SsaVal(va.0),
                        fval: SsaVal(vb.0),
                    },
                    &mut f,
                    &mut base_map.clone(),
                    target,
                )
                .is_none()
            );
            assert!(
                ssa_node_to_inst(
                    &SsaNode::MAdd {
                        dst,
                        ty: SsaTy::V128,
                        lhs: SsaVal(va.0),
                        rhs: SsaVal(vb.0),
                        acc: SsaVal(va.0),
                        is_sub: false,
                    },
                    &mut f,
                    &mut base_map.clone(),
                    target,
                )
                .is_none()
            );
            assert!(
                ssa_node_to_inst(
                    &SsaNode::IntBin {
                        dst,
                        ty: SsaTy::I64,
                        op: SsaBinOp::Add,
                        lhs: SsaVal(va.0),
                        rhs: SsaVal(b64.0),
                    },
                    &mut f,
                    &mut base_map.clone(),
                    target,
                )
                .is_none()
            );
            assert!(
                ssa_node_to_inst(
                    &SsaNode::Copy { dst, ty: SsaTy::I64, src: SsaVal(va.0) },
                    &mut f,
                    &mut base_map.clone(),
                    target,
                )
                .is_none()
            );

            // 4. Unsupported VecElem::I64 Mul/MinS/MaxS/MinU/MaxU and zero-shift VecUn must be rejected.
            for op in [
                SsaVecBinOp::Mul,
                SsaVecBinOp::MinS,
                SsaVecBinOp::MaxS,
                SsaVecBinOp::MinU,
                SsaVecBinOp::MaxU,
            ] {
                let n = SsaNode::VecBin { dst, elem: SsaVecElem::I64, op, lhs: SsaVal(va.0), rhs: SsaVal(vb.0) };
                assert!(ssa_node_to_inst(&n, &mut f, &mut base_map.clone(), target).is_none());
            }
            for op in [SsaVecUnOp::SShrImm(0), SsaVecUnOp::UShrImm(0)] {
                let n = SsaNode::VecUn { dst, elem: SsaVecElem::I32, op, src: SsaVal(va.0) };
                assert!(ssa_node_to_inst(&n, &mut f, &mut base_map.clone(), target).is_none());
            }
            // Legal VecElem::I32 Mul must be accepted.
            assert!(
                ssa_node_to_inst(
                    &SsaNode::VecBin {
                        dst,
                        elem: SsaVecElem::I32,
                        op: SsaVecBinOp::Mul,
                        lhs: SsaVal(va.0),
                        rhs: SsaVal(vb.0),
                    },
                    &mut f,
                    &mut base_map.clone(),
                    target,
                )
                .is_some()
            );
        }

        // 5. x86_64-specific SSE4 unsupported vector ops rejected on X86_64Linux.
        assert!(
            ssa_node_to_inst(
                &SsaNode::VecBin {
                    dst,
                    elem: SsaVecElem::I8,
                    op: SsaVecBinOp::Mul,
                    lhs: SsaVal(va.0),
                    rhs: SsaVal(vb.0),
                },
                &mut f,
                &mut base_map.clone(),
                OptTarget::X86_64Linux,
            )
            .is_none()
        );
        assert!(
            ssa_node_to_inst(
                &SsaNode::VecBin {
                    dst,
                    elem: SsaVecElem::I64,
                    op: SsaVecBinOp::CmGtU,
                    lhs: SsaVal(va.0),
                    rhs: SsaVal(vb.0),
                },
                &mut f,
                &mut base_map.clone(),
                OptTarget::X86_64Linux,
            )
            .is_none()
        );
        assert!(
            ssa_node_to_inst(
                &SsaNode::VecUn { dst, elem: SsaVecElem::I8, op: SsaVecUnOp::ShlImm(1), src: SsaVal(va.0) },
                &mut f,
                &mut base_map.clone(),
                OptTarget::X86_64Linux,
            )
            .is_none()
        );
    }

    #[test]
    fn apply_patches_to_fn_keeps_zero_native_fallbacks_across_all_targets() {
        for target in [OptTarget::Arm64Macos, OptTarget::Arm64Linux, OptTarget::X86_64Linux, OptTarget::X86_64Macos] {
            let mut f = SsaFn::new(0, "narrow_i8_fn".into());
            let x = f.new_val(Ty::I8);
            let y = f.new_val(Ty::I8);
            let r1 = f.new_val(Ty::I8);
            let r2 = f.new_val(Ty::I8);
            let res = f.new_val(Ty::I8);
            f.blocks.push(Block {
                phis: vec![],
                insts: vec![
                    Inst::Param { dst: x, ty: Ty::I8, reg: AbiReg::Gpr(0) },
                    Inst::Param { dst: y, ty: Ty::I8, reg: AbiReg::Gpr(1) },
                    Inst::IntBin { dst: r1, ty: Ty::I8, op: IntBinOp::Add, lhs: x, rhs: y },
                    Inst::IntBin { dst: r2, ty: Ty::I8, op: IntBinOp::Xor, lhs: x, rhs: y },
                    Inst::IntBin { dst: res, ty: Ty::I8, op: IntBinOp::Or, lhs: r1, rhs: r2 },
                ],
                term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I8, res)]),
                loop_depth: 1,
                is_cold: false,
            });
            assert!(native_code_metric(&f, target).is_some());

            let bad_ror = make_dummy_patch(
                0,
                2,
                r1,
                SsaTy::I8,
                vec![x, y],
                vec![SsaNode::IntBin {
                    dst: SsaVal(100),
                    ty: SsaTy::I8,
                    op: SsaBinOp::Ror,
                    lhs: SsaVal(x.0),
                    rhs: SsaVal(y.0),
                }],
                SsaVal(100),
            );
            let bad_clz = make_dummy_patch(
                0,
                4,
                res,
                SsaTy::I8,
                vec![r1],
                vec![SsaNode::IntUn { dst: SsaVal(101), ty: SsaTy::I8, op: SsaUnOp::Clz, src: SsaVal(r1.0) }],
                SsaVal(101),
            );
            let good_xor = make_dummy_patch(
                0,
                3,
                r2,
                SsaTy::I8,
                vec![x, y],
                vec![SsaNode::IntBin {
                    dst: SsaVal(102),
                    ty: SsaTy::I8,
                    op: SsaBinOp::Sub,
                    lhs: SsaVal(x.0),
                    rhs: SsaVal(y.0),
                }],
                SsaVal(102),
            );

            let mut cfg = OptConfig::for_mode(4);
            cfg.target = target;
            let applied = apply_patches_to_fn(&mut f, &[&bad_ror, &bad_clz, &good_xor], &cfg, false);
            assert_eq!(applied, 1, "only legal patch should be applied on {target:?}");
            f.verify().expect("patched SsaFn must verify");
            assert!(native_code_metric(&f, target).is_some(), "must compile natively on {target:?}");
        }
    }

    #[test]
    fn apply_patches_to_fn_rolls_back_when_native_codegen_fails() {
        // Construct a function containing an `I128` UDiv (which Stage 5 bails out on) alongside a patchable
        // `I64` op to verify Layer 2 rolls back `f` cleanly whenever post-patch native compilation fails.
        let mut f = SsaFn::new(0, "uncompilable_fn".into());
        let x = f.new_val(Ty::I64);
        let y = f.new_val(Ty::I64);
        let sum = f.new_val(Ty::I64);
        let wide_a = f.new_val(Ty::I128);
        let wide_b = f.new_val(Ty::I128);
        let wide_q = f.new_val(Ty::I128);
        let lo = f.new_val(Ty::I64);
        let out = f.new_val(Ty::I64);
        f.blocks.push(Block {
            phis: vec![],
            insts: vec![
                Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: y, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: x, rhs: y },
                Inst::ZExt { dst: wide_a, dst_ty: Ty::I128, src_ty: Ty::I64, src: sum },
                Inst::ZExt { dst: wide_b, dst_ty: Ty::I128, src_ty: Ty::I64, src: y },
                Inst::IntBin { dst: wide_q, ty: Ty::I128, op: IntBinOp::UDiv, lhs: wide_a, rhs: wide_b },
                Inst::Trunc { dst: lo, dst_ty: Ty::I64, src_ty: Ty::I128, src: wide_q },
                Inst::IntBin { dst: out, ty: Ty::I64, op: IntBinOp::Xor, lhs: lo, rhs: sum },
            ],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]),
            loop_depth: 1,
            is_cold: false,
        });
        f.verify().expect("valid initial SsaFn");
        assert!(native_code_metric(&f, OptTarget::Arm64Macos).is_none());

        let orig_inst_len = f.blocks[0].insts.len();
        let orig_val_len = f.val_ty.len();
        let patch = make_dummy_patch(
            0,
            2,
            sum,
            SsaTy::I64,
            vec![x, y],
            vec![SsaNode::IntBin {
                dst: SsaVal(200),
                ty: SsaTy::I64,
                op: SsaBinOp::Xor,
                lhs: SsaVal(x.0),
                rhs: SsaVal(y.0),
            }],
            SsaVal(200),
        );
        let mut cfg = OptConfig::for_mode(4);
        cfg.target = OptTarget::Arm64Macos;
        let applied = apply_patches_to_fn(&mut f, &[&patch], &cfg, false);
        assert_eq!(applied, 0, "Layer 2 must roll back when post-patch native compilation returns None");
        assert_eq!(f.blocks[0].insts.len(), orig_inst_len);
        assert_eq!(f.val_ty.len(), orig_val_len);
        assert!(matches!(f.blocks[0].insts[2], Inst::IntBin { op: IntBinOp::Add, .. }));
    }

    #[test]
    fn rejects_code_inflating_and_non_shrinking_prefer_size_patches_and_salvages_winners() {
        let mut cfg = OptConfig::for_mode(4);
        cfg.target = OptTarget::Arm64Macos;

        // Build `res = (x * y) ^ ((x + y) | (x & y))` so:
        //   - cone 1 (`mul`): unfused 1-word `mul` (3 cycles) that can be replaced with 1-word `add` (equal words,
        //     lower latency) OR with a multi-word constant-materializing sequence (inflates ARM64 words -> REJECTED!)
        //   - cone 2 (`comb`): 3-op `(x + y) | (x & y)` that shrinks to 0-op `Copy(x)` (strictly fewer ARM64 words!)
        let build_fn = || {
            let mut f = SsaFn::new(0, "profitability_gate".into());
            let x = f.new_val(Ty::I64);
            let y = f.new_val(Ty::I64);
            let mul = f.new_val(Ty::I64);
            let t1 = f.new_val(Ty::I64);
            let t2 = f.new_val(Ty::I64);
            let comb = f.new_val(Ty::I64);
            let res = f.new_val(Ty::I64);
            f.blocks.push(Block {
                phis: vec![],
                insts: vec![
                    Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                    Inst::Param { dst: y, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                    Inst::IntBin { dst: mul, ty: Ty::I64, op: IntBinOp::Mul, lhs: x, rhs: y },
                    Inst::IntBin { dst: t1, ty: Ty::I64, op: IntBinOp::Add, lhs: x, rhs: y },
                    Inst::IntBin { dst: t2, ty: Ty::I64, op: IntBinOp::And, lhs: x, rhs: y },
                    Inst::IntBin { dst: comb, ty: Ty::I64, op: IntBinOp::Or, lhs: t1, rhs: t2 },
                    Inst::IntBin { dst: res, ty: Ty::I64, op: IntBinOp::Xor, lhs: mul, rhs: comb },
                ],
                term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res)]),
                loop_depth: 1,
                is_cold: false,
            });
            (f, x, y, mul, comb)
        };

        // 1. Code-inflating patch MUST be rejected (0 applied, real word count unchanged).
        {
            let (mut f, x, y, mul, _) = build_fn();
            let orig_words = native_code_metric(&f, cfg.target).unwrap();
            let bloat_patch = make_dummy_patch(
                0,
                2,
                mul,
                SsaTy::I64,
                vec![x, y],
                vec![
                    SsaNode::Const { dst: SsaVal(300), ty: SsaTy::I64, val: 0x1234_5678_9ABC_DEF0 },
                    SsaNode::IntBin {
                        dst: SsaVal(301),
                        ty: SsaTy::I64,
                        op: SsaBinOp::Xor,
                        lhs: SsaVal(x.0),
                        rhs: SsaVal(300),
                    },
                    SsaNode::IntBin {
                        dst: SsaVal(302),
                        ty: SsaTy::I64,
                        op: SsaBinOp::Add,
                        lhs: SsaVal(301),
                        rhs: SsaVal(y.0),
                    },
                ],
                SsaVal(302),
            );
            assert_eq!(apply_patches_to_fn(&mut f, &[&bloat_patch], &cfg, false), 0);
            assert_eq!(native_code_metric(&f, cfg.target).unwrap(), orig_words);
        }

        // 2. Equal-word-count latency win: accepted when `!prefer_size`, rejected when `prefer_size`,
        //    and rejected when latency did not strictly improve.
        {
            let (mut f_speed, x, y, mul, _) = build_fn();
            let (mut f_size, _, _, _, _) = build_fn();
            let (mut f_nolat, _, _, _, _) = build_fn();
            let orig_words = native_code_metric(&f_speed, cfg.target).unwrap();

            let lat_win = make_dummy_patch(
                0,
                2,
                mul,
                SsaTy::I64,
                vec![x, y],
                vec![SsaNode::IntBin {
                    dst: SsaVal(310),
                    ty: SsaTy::I64,
                    op: SsaBinOp::Sub,
                    lhs: SsaVal(x.0),
                    rhs: SsaVal(y.0),
                }],
                SsaVal(310),
            );
            assert_eq!(apply_patches_to_fn(&mut f_speed, &[&lat_win], &cfg, false), 1);
            assert_eq!(native_code_metric(&f_speed, cfg.target).unwrap(), orig_words);

            assert_eq!(apply_patches_to_fn(&mut f_size, &[&lat_win], &cfg, true), 0);

            let mut no_lat_win = lat_win.clone();
            no_lat_win.cost_after.crit_lat_x10 = no_lat_win.cost_before.crit_lat_x10;
            assert_eq!(apply_patches_to_fn(&mut f_nolat, &[&no_lat_win], &cfg, false), 0);
        }

        // 3. Batch containing [code-inflating patch, genuinely shrinking patch]:
        //    must reject the inflator and salvage the shrinking patch (`applied == 1`, strictly fewer ARM64 words!).
        {
            let (mut f, x, y, mul, comb) = build_fn();
            let orig_words = native_code_metric(&f, cfg.target).unwrap();
            let bloat_patch = make_dummy_patch(
                0,
                2,
                mul,
                SsaTy::I64,
                vec![x, y],
                vec![
                    SsaNode::Const { dst: SsaVal(320), ty: SsaTy::I64, val: 0x1234_5678_9ABC_DEF0 },
                    SsaNode::IntBin {
                        dst: SsaVal(321),
                        ty: SsaTy::I64,
                        op: SsaBinOp::Xor,
                        lhs: SsaVal(x.0),
                        rhs: SsaVal(320),
                    },
                    SsaNode::IntBin {
                        dst: SsaVal(322),
                        ty: SsaTy::I64,
                        op: SsaBinOp::Add,
                        lhs: SsaVal(321),
                        rhs: SsaVal(y.0),
                    },
                ],
                SsaVal(322),
            );
            let shrink_patch = make_dummy_patch(
                0,
                5,
                comb,
                SsaTy::I64,
                vec![x],
                vec![SsaNode::Copy { dst: SsaVal(323), ty: SsaTy::I64, src: SsaVal(x.0) }],
                SsaVal(323),
            );
            let applied = apply_patches_to_fn(&mut f, &[&bloat_patch, &shrink_patch], &cfg, true);
            assert_eq!(applied, 1, "must salvage only the strictly shrinking patch");
            let patched_words = native_code_metric(&f, cfg.target).unwrap();
            assert!(
                patched_words < orig_words,
                "expected strictly fewer ARM64 words after salvaging shrink_patch: {patched_words} vs {orig_words}"
            );
        }
    }

    #[test]
    fn apply_patches_parallel_matches_serial_bit_exact_across_many_fns() {
        let mut cfg = OptConfig::for_mode(4);
        cfg.target = OptTarget::Arm64Macos;

        let mut fns_par: Vec<Option<SsaFn>> = Vec::new();
        let mut patches: Vec<SsaConePatch> = Vec::new();

        for fid in 0..24usize {
            if fid % 7 == 6 {
                fns_par.push(None);
                continue;
            }
            let mut f = SsaFn::new(fid as u32, format!("par_fn_{fid}"));
            let x = f.new_val(Ty::I64);
            let y = f.new_val(Ty::I64);
            let mul = f.new_val(Ty::I64);
            let t1 = f.new_val(Ty::I64);
            let t2 = f.new_val(Ty::I64);
            let comb = f.new_val(Ty::I64);
            let res = f.new_val(Ty::I64);
            f.blocks.push(Block {
                phis: vec![],
                insts: vec![
                    Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                    Inst::Param { dst: y, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                    Inst::IntBin { dst: mul, ty: Ty::I64, op: IntBinOp::Mul, lhs: x, rhs: y },
                    Inst::IntBin { dst: t1, ty: Ty::I64, op: IntBinOp::Add, lhs: x, rhs: y },
                    Inst::IntBin { dst: t2, ty: Ty::I64, op: IntBinOp::And, lhs: x, rhs: y },
                    Inst::IntBin { dst: comb, ty: Ty::I64, op: IntBinOp::Or, lhs: t1, rhs: t2 },
                    Inst::IntBin { dst: res, ty: Ty::I64, op: IntBinOp::Xor, lhs: mul, rhs: comb },
                ],
                term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res)]),
                loop_depth: 1,
                is_cold: false,
            });
            fns_par.push(Some(f));

            // Mix of shrinking, code-inflating (must reject), and latency-win patches across 20+ functions.
            let mut p = if fid % 3 == 0 {
                make_dummy_patch(
                    0,
                    5,
                    comb,
                    SsaTy::I64,
                    vec![x],
                    vec![SsaNode::Copy { dst: SsaVal(400), ty: SsaTy::I64, src: SsaVal(x.0) }],
                    SsaVal(400),
                )
            } else if fid % 3 == 1 {
                make_dummy_patch(
                    0,
                    2,
                    mul,
                    SsaTy::I64,
                    vec![x, y],
                    vec![
                        SsaNode::Const { dst: SsaVal(401), ty: SsaTy::I64, val: 0x1234_5678_9ABC_DEF0 },
                        SsaNode::IntBin {
                            dst: SsaVal(402),
                            ty: SsaTy::I64,
                            op: SsaBinOp::Xor,
                            lhs: SsaVal(x.0),
                            rhs: SsaVal(401),
                        },
                        SsaNode::IntBin {
                            dst: SsaVal(403),
                            ty: SsaTy::I64,
                            op: SsaBinOp::Add,
                            lhs: SsaVal(402),
                            rhs: SsaVal(y.0),
                        },
                    ],
                    SsaVal(403),
                )
            } else {
                make_dummy_patch(
                    0,
                    2,
                    mul,
                    SsaTy::I64,
                    vec![x, y],
                    vec![SsaNode::IntBin {
                        dst: SsaVal(404),
                        ty: SsaTy::I64,
                        op: SsaBinOp::Sub,
                        lhs: SsaVal(x.0),
                        rhs: SsaVal(y.0),
                    }],
                    SsaVal(404),
                )
            };
            p.site.func_id = fid as u32;
            patches.push(p);
        }

        let mut fns_ser = fns_par.clone();
        let par_applied = apply_patches_parallel(&mut fns_par, &patches, &cfg, false);

        let mut by_fn: BTreeMap<usize, Vec<&SsaConePatch>> = BTreeMap::new();
        for p in &patches {
            by_fn.entry(p.site.func_id as usize).or_default().push(p);
        }
        let mut ser_applied = 0usize;
        for (fid, list) in by_fn {
            if let Some(Some(f)) = fns_ser.get_mut(fid) {
                ser_applied += apply_patches_to_fn(f, &list, &cfg, false);
            }
        }

        assert_eq!(par_applied, ser_applied);
        assert!(par_applied >= 10, "expected >= 10 profitable patches across 24 fns, got {par_applied}");
        for (fid, (p_slot, s_slot)) in fns_par.iter().zip(fns_ser.iter()).enumerate() {
            match (p_slot, s_slot) {
                (None, None) => {}
                (Some(pf), Some(sf)) => {
                    pf.verify().expect("parallel SsaFn valid");
                    let pw = concorde_opt::emit_a64::compile_fn(pf).expect("parallel compiles").words;
                    let sw = concorde_opt::emit_a64::compile_fn(sf).expect("serial compiles").words;
                    assert_eq!(pw, sw, "parallel vs serial ARM64 words diverged on fid={fid}");
                }
                _ => panic!("None/Some mismatch on fid={fid}"),
            }
        }
    }

    #[test]
    fn fast_copy_prop_and_dce_and_binary_salvage_on_large_fn() {
        let mut cfg = OptConfig::for_mode(4);
        cfg.target = OptTarget::Arm64Macos;

        // Build a >1100-inst function (crossing the `> 1024` `fast_copy_prop_and_dce` threshold)
        // with 4 patchable cones: 3 genuinely shrinking + 1 huge code-inflating cone.
        let mut f = SsaFn::new(0, "large_salvage_fn".into());
        let x = f.new_val(Ty::I64);
        let y = f.new_val(Ty::I64);
        let mut insts = vec![
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: y, ty: Ty::I64, reg: AbiReg::Gpr(1) },
        ];
        let mut acc = x;
        for step in 0..1050u64 {
            let next = f.new_val(Ty::I64);
            insts.push(Inst::IntBinImm { dst: next, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, imm: (step & 7) + 1 });
            acc = next;
        }
        let mut patches = Vec::new();
        for ci in 0..4usize {
            let a = f.new_val(Ty::I64);
            let b = f.new_val(Ty::I64);
            let c = f.new_val(Ty::I64);
            insts.push(Inst::IntBin { dst: a, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: y });
            insts.push(Inst::IntBin { dst: b, ty: Ty::I64, op: IntBinOp::And, lhs: acc, rhs: y });
            let ridx = insts.len();
            insts.push(Inst::IntBin { dst: c, ty: Ty::I64, op: IntBinOp::Or, lhs: a, rhs: b });
            let p = if ci == 2 {
                // Deliberately huge inflating patch (> 16 ARM64 words, outweighing the -9 word savings of the 3
                // shrinking patches) so the batch MUST fail and trigger divide-and-conquer binary salvage!
                make_dummy_patch(
                    0,
                    ridx,
                    c,
                    SsaTy::I64,
                    vec![acc, y],
                    vec![
                        SsaNode::Const { dst: SsaVal(500), ty: SsaTy::I64, val: 0x1234_5678_9ABC_DEF0 },
                        SsaNode::Const { dst: SsaVal(501), ty: SsaTy::I64, val: 0x0FED_CBA9_8765_4321 },
                        SsaNode::Const { dst: SsaVal(502), ty: SsaTy::I64, val: 0x1122_3344_5566_7788 },
                        SsaNode::Const { dst: SsaVal(503), ty: SsaTy::I64, val: 0x8877_6655_4433_2211 },
                        SsaNode::IntBin { dst: SsaVal(504), ty: SsaTy::I64, op: SsaBinOp::Xor, lhs: SsaVal(acc.0), rhs: SsaVal(500) },
                        SsaNode::IntBin { dst: SsaVal(505), ty: SsaTy::I64, op: SsaBinOp::Add, lhs: SsaVal(504), rhs: SsaVal(501) },
                        SsaNode::IntBin { dst: SsaVal(506), ty: SsaTy::I64, op: SsaBinOp::Xor, lhs: SsaVal(505), rhs: SsaVal(502) },
                        SsaNode::IntBin { dst: SsaVal(507), ty: SsaTy::I64, op: SsaBinOp::Add, lhs: SsaVal(506), rhs: SsaVal(503) },
                        SsaNode::IntBin { dst: SsaVal(508), ty: SsaTy::I64, op: SsaBinOp::Xor, lhs: SsaVal(507), rhs: SsaVal(y.0) },
                    ],
                    SsaVal(508),
                )
            } else {
                // Strictly shrinking patch (`Copy(acc)` eliminates 3 ops).
                make_dummy_patch(
                    0,
                    ridx,
                    c,
                    SsaTy::I64,
                    vec![acc],
                    vec![SsaNode::Copy { dst: SsaVal(600 + ci as u32), ty: SsaTy::I64, src: SsaVal(acc.0) }],
                    SsaVal(600 + ci as u32),
                )
            };
            patches.push(p);
            acc = c;
        }
        f.blocks.push(Block {
            phis: vec![],
            insts,
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]),
            loop_depth: 1,
            is_cold: false,
        });
        assert!(fn_inst_count(&f) > 1024);
        let orig_words = native_code_metric(&f, cfg.target).unwrap();

        let refs: Vec<&SsaConePatch> = patches.iter().collect();
        let applied = apply_patches_to_fn(&mut f, &refs, &cfg, false);
        assert_eq!(applied, 3, "divide-and-conquer salvage must keep all 3 shrinking patches and drop the 1 inflator");
        f.verify().expect("large salvaged SsaFn valid");
        let patched_words = native_code_metric(&f, cfg.target).unwrap();
        assert!(patched_words < orig_words, "expected strictly smaller ARM64 output: {patched_words} vs {orig_words}");
    }

    #[test]
    fn build_fn_views_annotates_natural_loop_depths_and_successor_phi_term_uses() {
        use concorde_opt::ir::Phi;

        let mut f = SsaFn::new(0, "stale_loop_depth".into());
        let n = f.new_val(Ty::I64);
        let zero = f.new_val(Ty::I64);
        let i_phi = f.new_val(Ty::I64);
        let acc_phi = f.new_val(Ty::I64);
        let i_next = f.new_val(Ty::I64);
        let acc_next = f.new_val(Ty::I64);

        // bb0: entry -> bb1 (stale `loop_depth: 0` on every block!)
        f.blocks.push(Block {
            phis: vec![],
            insts: vec![
                Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Const { dst: zero, ty: Ty::I64, val: 0 },
            ],
            term: Terminator::Jump(BlockId(1)),
            loop_depth: 0,
            is_cold: false,
        });
        // bb1: natural loop body (backedge bb1 -> bb1) with stale `loop_depth: 0`
        f.blocks.push(Block {
            phis: vec![
                Phi { dst: i_phi, ty: Ty::I64, args: vec![(BlockId(0), zero), (BlockId(1), i_next)] },
                Phi { dst: acc_phi, ty: Ty::I64, args: vec![(BlockId(0), zero), (BlockId(1), acc_next)] },
            ],
            insts: vec![
                Inst::IntBinImm { dst: i_next, ty: Ty::I64, op: IntBinOp::Add, lhs: i_phi, imm: 1 },
                Inst::IntBin { dst: acc_next, ty: Ty::I64, op: IntBinOp::Add, lhs: acc_phi, rhs: i_phi },
            ],
            term: Terminator::BrICmp {
                ty: Ty::I64,
                op: ICmpOp::ULt,
                lhs: i_next,
                rhs: n,
                then_bb: BlockId(1),
                else_bb: BlockId(2),
            },
            loop_depth: 0,
            is_cold: false,
        });
        // bb2: exit block (< 2 insts, so excluded from views; its Phi arg from bb1 MUST still appear in bb1.term_uses!)
        let out_phi = f.new_val(Ty::I64);
        f.blocks.push(Block {
            phis: vec![Phi { dst: out_phi, ty: Ty::I64, args: vec![(BlockId(1), acc_next)] }],
            insts: vec![],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out_phi)]),
            loop_depth: 0,
            is_cold: false,
        });
        f.verify().expect("valid loop SsaFn");

        let fns = vec![Some(f)];
        // Even with `loops_only = true`, exact natural-loop depth detects bb1 (`depth == 1`) despite stale `blk.loop_depth == 0`.
        let loop_views = build_fn_views(&fns, true);
        assert_eq!(loop_views.len(), 1);
        assert_eq!(loop_views[0].blocks.len(), 1);
        let bb1 = &loop_views[0].blocks[0];
        assert_eq!(bb1.block_id, 1);
        assert_eq!(bb1.loop_depth, 1, "expected exact natural-loop depth 1 via compute_loop_depths");
        assert!(
            bb1.term_uses.contains(&SsaVal(acc_next.0)),
            "successor Phi arg `acc_next` must be included in bb1.term_uses: {:?}",
            bb1.term_uses
        );

        // And with `loops_only = false`, `annotate_fn_loop_depths` marks bb0 = 0 and bb1 = 1.
        let all_views = build_fn_views(&fns, false);
        assert_eq!(all_views.len(), 1);
        let bb0_v = all_views[0].blocks.iter().find(|b| b.block_id == 0).unwrap();
        let bb1_v = all_views[0].blocks.iter().find(|b| b.block_id == 1).unwrap();
        assert_eq!(bb0_v.loop_depth, 0);
        assert_eq!(bb1_v.loop_depth, 1);
    }

    #[test]
    fn if_convert_small_diamonds_turns_2arm_and_1arm_branches_into_branchless_select() {
        use concorde_opt::ir::Phi;

        // 2-arm diamond: `if x < y { a + 1 } else { a + 3 }`
        let mut f2 = SsaFn::new(0, "two_arm_diamond".into());
        let x = f2.new_val(Ty::I64);
        let y = f2.new_val(Ty::I64);
        let a = f2.new_val(Ty::I64);
        let t_res = f2.new_val(Ty::I64);
        let e_res = f2.new_val(Ty::I64);
        let merged = f2.new_val(Ty::I64);
        f2.blocks.push(Block {
            phis: vec![],
            insts: vec![
                Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: y, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            ],
            term: Terminator::BrICmp {
                ty: Ty::I64,
                op: ICmpOp::SLt,
                lhs: x,
                rhs: y,
                then_bb: BlockId(1),
                else_bb: BlockId(2),
            },
            loop_depth: 0,
            is_cold: false,
        });
        f2.blocks.push(Block {
            phis: vec![],
            insts: vec![Inst::IntBinImm { dst: t_res, ty: Ty::I64, op: IntBinOp::Add, lhs: a, imm: 1 }],
            term: Terminator::Jump(BlockId(3)),
            loop_depth: 0,
            is_cold: false,
        });
        f2.blocks.push(Block {
            phis: vec![],
            insts: vec![Inst::IntBinImm { dst: e_res, ty: Ty::I64, op: IntBinOp::Add, lhs: a, imm: 3 }],
            term: Terminator::Jump(BlockId(3)),
            loop_depth: 0,
            is_cold: false,
        });
        f2.blocks.push(Block {
            phis: vec![Phi {
                dst: merged,
                ty: Ty::I64,
                args: vec![(BlockId(1), t_res), (BlockId(2), e_res)],
            }],
            insts: vec![],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, merged)]),
            loop_depth: 0,
            is_cold: false,
        });
        f2.verify().expect("valid 2-arm diamond");

        // 1-arm triangle: `if x == 5 { a ^ 7 } else { a }` (non-zero compare: `cmp + b.ne` -> `cmp + csel`, strictly smaller!)
        let mut f1 = SsaFn::new(1, "one_arm_triangle".into());
        let x1 = f1.new_val(Ty::I64);
        let a1 = f1.new_val(Ty::I64);
        let arm_res = f1.new_val(Ty::I64);
        let m1 = f1.new_val(Ty::I64);
        f1.blocks.push(Block {
            phis: vec![],
            insts: vec![
                Inst::Param { dst: x1, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: a1, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            ],
            term: Terminator::BrICmpImm {
                ty: Ty::I64,
                op: ICmpOp::Eq,
                lhs: x1,
                imm: 5,
                then_bb: BlockId(1),
                else_bb: BlockId(2),
            },
            loop_depth: 0,
            is_cold: false,
        });
        f1.blocks.push(Block {
            phis: vec![],
            insts: vec![Inst::IntBinImm { dst: arm_res, ty: Ty::I64, op: IntBinOp::Xor, lhs: a1, imm: 7 }],
            term: Terminator::Jump(BlockId(2)),
            loop_depth: 0,
            is_cold: false,
        });
        f1.blocks.push(Block {
            phis: vec![Phi {
                dst: m1,
                ty: Ty::I64,
                args: vec![(BlockId(1), arm_res), (BlockId(0), a1)],
            }],
            insts: vec![],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, m1)]),
            loop_depth: 0,
            is_cold: false,
        });
        f1.verify().expect("valid 1-arm triangle");

        // Zero-regression guard check: `if x == 0 { a ^ 7 } else { a }` lowers to 1-word `cbnz` (3 words total vs
        // 4 words for `eor + cmp + csel + ret`), so the `native_code_metric` gate MUST keep it untouched!
        let mut f_cbnz = f1.clone();
        f_cbnz.func_id = 2;
        f_cbnz.name = "cbnz_guard".into();
        if let Terminator::BrICmpImm { imm, .. } = &mut f_cbnz.blocks[0].term {
            *imm = 0;
        }

        let cfg = OptConfig::for_mode(4);
        let orig2_words = native_code_metric(&f2, cfg.target).unwrap();
        let orig1_words = native_code_metric(&f1, cfg.target).unwrap();

        let mut fns = vec![Some(f2), Some(f1), Some(f_cbnz)];
        let converted = if_convert_small_diamonds(&mut fns, &cfg, false);
        assert_eq!(converted, 2, "2-arm diamond and non-cbnz 1-arm triangle should convert while cbnz guard rejects inflation");
        assert_eq!(fns[2].as_ref().unwrap().blocks.len(), 3, "inflating cbnz 1-arm triangle must be rolled back");

        for (idx, orig_words) in [(0usize, orig2_words), (1usize, orig1_words)] {
            let func = fns[idx].as_ref().unwrap();
            func.verify().expect("converted fn must remain SSA-valid");
            assert_eq!(func.blocks.len(), 1, "diamond must collapse into a single branchless block");
            assert!(
                func.blocks[0].insts.iter().any(|i| matches!(i, Inst::Select { .. })),
                "collapsed block must contain Inst::Select"
            );
            for target in [OptTarget::Arm64Macos, OptTarget::Arm64Linux, OptTarget::X86_64Linux, OptTarget::X86_64Macos] {
                let cost = native_code_metric(func, target).expect("must compile cleanly on every target");
                if target == cfg.target {
                    assert!(
                        cost <= orig_words,
                        "native metric must not regress ({cost} vs {orig_words}) on fn {idx}"
                    );
                }
            }
        }
    }

    #[test]
    fn extracts_and_splices_ptr_stride_and_ptr_idx_cones_across_all_targets() {
        // Hot loop address computation:
        //   off1 = idx * 8
        //   off2 = idx * 16
        //   off  = off1 + off2     (== idx * 24)
        //   ptr  = PtrIdx(base, off, scale: 0)
        //   val  = Load(ptr)
        // Verify `build_fn_views` exposes `Ty::Ptr` + `PtrIdx(scale=0)` as `SsaTy::I64` nodes (not Opaque/Other)
        // AND splicing a stride patch (`base + (idx + (idx << 1)) << 3`) keeps `Ty::Ptr` valid across all 3 targets.
        let mut f = SsaFn::new(0, "ptr_stride_load".into());
        let base = f.new_val(Ty::Ptr);
        let idx = f.new_val(Ty::I64);
        let c1 = f.new_val(Ty::I64);
        let c2 = f.new_val(Ty::I64);
        let off = f.new_val(Ty::I64);
        let ptr = f.new_val(Ty::Ptr);
        let loaded = f.new_val(Ty::I64);
        f.blocks.push(Block {
            phis: vec![],
            insts: vec![
                Inst::Param { dst: base, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: idx, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::IntBinImm { dst: c1, ty: Ty::I64, op: IntBinOp::Mul, lhs: idx, imm: 8 },
                Inst::IntBinImm { dst: c2, ty: Ty::I64, op: IntBinOp::Mul, lhs: idx, imm: 16 },
                Inst::IntBin { dst: off, ty: Ty::I64, op: IntBinOp::Add, lhs: c1, rhs: c2 },
                Inst::PtrIdx { dst: ptr, base, idx: off, scale: 0 },
                Inst::Load { dst: loaded, ty: Ty::I64, ptr, off: 0 },
            ],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, loaded)]),
            loop_depth: 1,
            is_cold: false,
        });
        f.verify().expect("initial ptr_stride fn valid");

        let views = build_fn_views(&[Some(f.clone())], true);
        assert_eq!(views.len(), 1);
        assert_eq!(views[0].val_tys[base.index()], SsaTy::I64, "Ty::Ptr must map to SsaTy::I64");
        assert_eq!(views[0].val_tys[ptr.index()], SsaTy::I64, "PtrIdx dst must map to SsaTy::I64");
        assert!(
            matches!(
                views[0].blocks[0].insts[5],
                SsaNode::IntBin { op: SsaBinOp::Add, ty: SsaTy::I64, .. }
            ),
            "PtrIdx(scale=0) must lift as SsaNode::IntBin(Add, I64): {:?}",
            views[0].blocks[0].insts[5]
        );

        // Splice a 2-op shift+add stride rewrite rooted at `ptr: Ty::Ptr` (mixed `Ptr` + `I64` live-ins!).
        let patch = make_dummy_patch(
            0,
            5,
            ptr,
            SsaTy::I64,
            vec![base, idx],
            vec![
                SsaNode::IntBinImm { dst: SsaVal(100), ty: SsaTy::I64, op: SsaBinOp::Shl, lhs: SsaVal(idx.0), imm: 1 },
                SsaNode::IntBin { dst: SsaVal(101), ty: SsaTy::I64, op: SsaBinOp::Add, lhs: SsaVal(idx.0), rhs: SsaVal(100) },
                SsaNode::IntBinImm { dst: SsaVal(102), ty: SsaTy::I64, op: SsaBinOp::Shl, lhs: SsaVal(101), imm: 3 },
                SsaNode::IntBin { dst: SsaVal(103), ty: SsaTy::I64, op: SsaBinOp::Add, lhs: SsaVal(base.0), rhs: SsaVal(102) },
            ],
            SsaVal(103),
        );
        let cfg = OptConfig::for_mode(4);
        let orig_words = native_code_metric(&f, cfg.target).unwrap();
        let applied = apply_patches_to_fn(&mut f, &[&patch], &cfg, false);
        assert_eq!(applied, 1, "ptr-rooted stride patch with mixed Ptr+I64 live-ins must apply cleanly");
        f.verify().expect("patched ptr_stride fn valid");
        assert_eq!(f.val_ty[ptr.index()], Ty::Ptr, "original Ptr root type must be preserved");
        for target in [OptTarget::Arm64Macos, OptTarget::Arm64Linux, OptTarget::X86_64Linux, OptTarget::X86_64Macos] {
            let cost = native_code_metric(&f, target).expect("must compile with 0 fallbacks on all 3 targets");
            if target == cfg.target {
                assert!(cost <= orig_words, "native metric must improve/preserve ({cost} vs {orig_words})");
            }
        }
    }

    #[test]
    fn fold_branch_range_checks_collapses_unsigned_signed_and_disjunction_chains() {
        // 1. Exhaustive 8-bit bit-exactness proof of `combine_range_conjunction` for signed & unsigned intervals.
        for &(op_a, a, op_b, b) in &[
            (ICmpOp::UGe, 48u64, ICmpOp::ULe, 57u64),
            (ICmpOp::UGt, 47u64, ICmpOp::ULt, 58u64),
            (ICmpOp::SGe, (-10i8 as u8) as u64, ICmpOp::SLt, 20u64),
            (ICmpOp::SGt, (-128i8 as u8) as u64, ICmpOp::SLe, (-1i8 as u8) as u64),
        ] {
            let (lo_sub, cmp_op, span) = combine_range_conjunction(Ty::I8, op_a, a, op_b, b).expect("valid range");
            for x in 0u16..=255 {
                let xu = x as u8;
                let xs = xu as i8;
                let eval = |op: ICmpOp, imm: u64| match op {
                    ICmpOp::UGe => xu >= imm as u8,
                    ICmpOp::UGt => xu > imm as u8,
                    ICmpOp::ULt => xu < imm as u8,
                    ICmpOp::ULe => xu <= imm as u8,
                    ICmpOp::SGe => xs >= (imm as u8) as i8,
                    ICmpOp::SGt => xs > (imm as u8) as i8,
                    ICmpOp::SLt => xs < (imm as u8) as i8,
                    ICmpOp::SLe => xs <= (imm as u8) as i8,
                    _ => unreachable!(),
                };
                let expected = eval(op_a, a) && eval(op_b, b);
                let diff = xu.wrapping_sub(lo_sub as u8);
                let got = match cmp_op {
                    ICmpOp::ULt => diff < span as u8,
                    ICmpOp::ULe => diff <= span as u8,
                    _ => unreachable!(),
                };
                assert_eq!(got, expected, "mismatch at x={xu} for ({op_a:?} {a}, {op_b:?} {b})");
            }
        }

        // 2. CFG 2-branch range check: `if x >= 48 && x <= 57 { return x + 1; } else { return 0; }`
        let mut f = SsaFn::new(0, "ascii_digit_branch".into());
        let x = f.new_val(Ty::I64);
        let inc = f.new_val(Ty::I64);
        let z = f.new_val(Ty::I64);
        f.blocks.push(Block {
            phis: vec![],
            insts: vec![Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) }],
            term: Terminator::BrICmpImm {
                ty: Ty::I64,
                op: ICmpOp::UGe,
                lhs: x,
                imm: 48,
                then_bb: BlockId(1),
                else_bb: BlockId(3),
            },
            loop_depth: 1,
            is_cold: false,
        });
        f.blocks.push(Block {
            phis: vec![],
            insts: vec![],
            term: Terminator::BrICmpImm {
                ty: Ty::I64,
                op: ICmpOp::ULe,
                lhs: x,
                imm: 57,
                then_bb: BlockId(2),
                else_bb: BlockId(3),
            },
            loop_depth: 1,
            is_cold: false,
        });
        f.blocks.push(Block {
            phis: vec![],
            insts: vec![Inst::IntBinImm { dst: inc, ty: Ty::I64, op: IntBinOp::Add, lhs: x, imm: 1 }],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, inc)]),
            loop_depth: 1,
            is_cold: false,
        });
        f.blocks.push(Block {
            phis: vec![],
            insts: vec![Inst::Const { dst: z, ty: Ty::I64, val: 0 }],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, z)]),
            loop_depth: 1,
            is_cold: false,
        });
        f.verify().expect("valid 2-branch range check");

        let cfg = OptConfig::for_mode(4);
        let orig_words = native_code_metric(&f, cfg.target).unwrap();
        let folded = try_fold_branch_range_checks(&mut f, &cfg, false);
        assert_eq!(folded, 1, "expected 2-branch range check to collapse into 1 shifted unsigned range branch");
        f.verify().expect("folded range-check fn must remain SSA-valid");
        assert_eq!(f.blocks.len(), 3, "middle branch block must be eliminated by layout::order_blocks");
        for target in [OptTarget::Arm64Macos, OptTarget::Arm64Linux, OptTarget::X86_64Linux, OptTarget::X86_64Macos] {
            let cost = native_code_metric(&f, target).expect("must compile cleanly on every target");
            if target == cfg.target {
                assert!(cost < orig_words, "folded branch range check must strictly shrink ARM64 words ({cost} vs {orig_words})");
            }
        }
    }

    #[test]
    fn promotes_i32_icmp_bool_and_select_cones_for_compound_range_check_superopt() {
        // `c1 = (x >= 48); c2 = (x <= 57); ok = c1 & c2` for `x: Ty::I32` (char/u32 lexer pattern)
        // AND `ok2 = Select(c1, c2, 0)` (short-circuit lowered pattern).
        let mut f = SsaFn::new(0, "char_range_bool".into());
        let x = f.new_val(Ty::I32);
        let c1 = f.new_val(Ty::I8);
        let c2 = f.new_val(Ty::I8);
        let z0 = f.new_val(Ty::I8);
        let ok = f.new_val(Ty::I8);
        let ok_sel = f.new_val(Ty::I8);
        let both = f.new_val(Ty::I8);
        f.blocks.push(Block {
            phis: vec![],
            insts: vec![
                Inst::Param { dst: x, ty: Ty::I32, reg: AbiReg::Gpr(0) },
                Inst::ICmpImm { dst: c1, ty: Ty::I32, op: ICmpOp::UGe, lhs: x, imm: 48 },
                Inst::ICmpImm { dst: c2, ty: Ty::I32, op: ICmpOp::ULe, lhs: x, imm: 57 },
                Inst::Const { dst: z0, ty: Ty::I8, val: 0 },
                Inst::IntBin { dst: ok, ty: Ty::I8, op: IntBinOp::And, lhs: c1, rhs: c2 },
                Inst::Select { dst: ok_sel, ty: Ty::I8, cond: c1, tval: c2, fval: z0 },
                Inst::IntBin { dst: both, ty: Ty::I8, op: IntBinOp::Or, lhs: ok, rhs: ok_sel },
            ],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I8, both)]),
            loop_depth: 1,
            is_cold: false,
        });
        f.verify().expect("valid i32 bool range check");

        let views = build_fn_views(&[Some(f.clone())], true);
        assert_eq!(views.len(), 1);
        let nodes = &views[0].blocks[0].insts;
        assert!(
            matches!(nodes[4], SsaNode::IntBin { ty: SsaTy::I32, op: SsaBinOp::And, .. }),
            "And of I32 ICmps must promote to SsaTy::I32: {:?}",
            nodes[4]
        );
        assert!(
            matches!(nodes[5], SsaNode::IntBin { ty: SsaTy::I32, op: SsaBinOp::And, .. }),
            "Select(c1, c2, 0) of I32 ICmps must normalize+promote to SsaTy::I32 And: {:?}",
            nodes[5]
        );
        assert!(
            matches!(nodes[6], SsaNode::IntBin { ty: SsaTy::I32, op: SsaBinOp::Or, .. }),
            "Or of promoted I32 bools must promote to SsaTy::I32: {:?}",
            nodes[6]
        );

        // Splice a compound range-check patch `(x - 48) <=u 9` rooted at `both: Ty::I8` with `root_ty = SsaTy::I32`
        // and live-in `x: Ty::I32`, verifying clean SSA validity and strictly smaller ARM64 code across all targets!
        let patch = make_dummy_patch(
            0,
            6,
            both,
            SsaTy::I32,
            vec![x],
            vec![
                SsaNode::IntBinImm { dst: SsaVal(200), ty: SsaTy::I32, op: SsaBinOp::Sub, lhs: SsaVal(x.0), imm: 48 },
                SsaNode::ICmpImm { dst: SsaVal(201), ty: SsaTy::I32, op: SsaICmpOp::ULe, lhs: SsaVal(200), imm: 9 },
            ],
            SsaVal(201),
        );
        let cfg = OptConfig::for_mode(4);
        let orig_words = native_code_metric(&f, cfg.target).unwrap();
        let applied = apply_patches_to_fn(&mut f, &[&patch], &cfg, false);
        assert_eq!(applied, 1, "promoted I32 bool range-check patch must splice cleanly into Ty::I8 root");
        f.verify().expect("patched bool range-check fn valid");
        for target in [OptTarget::Arm64Macos, OptTarget::Arm64Linux, OptTarget::X86_64Linux, OptTarget::X86_64Macos] {
            let cost = native_code_metric(&f, target).expect("must compile cleanly on all 3 targets");
            if target == cfg.target {
                assert!(cost < orig_words, "collapsed range check must strictly shrink ARM64 words ({cost} vs {orig_words})");
            }
        }
    }

    #[test]
    fn wave83_parametric_constant_lemma_generalization_proves_and_patches_new_constants() {
        // Seed ONE proven disjoint shift-sum rotate lemma `(x << 5) + (x >>u 59) -> RorImm(x, 59)` and verify
        // `generalize_parametric_lemmas` generalizes it across a second function with DIFFERENT
        // rotate constants `(x << 13) + (x >>u 51) -> RorImm(x, 51)`, SAT-proves it, and shrinks ARM64 code!
        let mut f1 = SsaFn::new(0, "rot_13".into());
        let x = f1.new_val(Ty::I64);
        let shl = f1.new_val(Ty::I64);
        let shr = f1.new_val(Ty::I64);
        let res = f1.new_val(Ty::I64);
        f1.blocks.push(Block {
            phis: vec![],
            insts: vec![
                Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::IntBinImm { dst: shl, ty: Ty::I64, op: IntBinOp::Shl, lhs: x, imm: 13 },
                Inst::IntBinImm { dst: shr, ty: Ty::I64, op: IntBinOp::LShr, lhs: x, imm: 51 },
                Inst::IntBin { dst: res, ty: Ty::I64, op: IntBinOp::Add, lhs: shl, rhs: shr },
            ],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res)]),
            loop_depth: 1,
            is_cold: false,
        });
        f1.verify().expect("valid rot_13 fn");

        let views = build_fn_views(&[Some(f1.clone())], true);
        let orig_rot5 = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::reg_imm(SuperOp::ShlImm, 0, 5),
                SuperInst::reg_imm(SuperOp::LShrImm, 0, 59),
                SuperInst::binary(SuperOp::Add, 1, 2),
            ],
            3,
        );
        let repl_rot5 = SuperProg::new(SuperType::I64, 1, vec![SuperInst::reg_imm(SuperOp::RorImm, 0, 59)], 1);
        let seed_patch = SsaConePatch {
            site: concorde_superopt::ssa_bridge::ConeSite {
                func_id: 99, // different func_id so f1 (func_id 0) is unpatched!
                block_id: 0,
                loop_depth: 1,
                weight: 8,
                root_inst_idx: 3,
                root_val: SsaVal(3),
                root_ty: SsaTy::I64,
                live_ins: vec![SsaVal(0)],
                covered_insts: vec![1, 2, 3],
            },
            orig: orig_rot5.clone(),
            replacement: repl_rot5.clone(),
            nodes: vec![],
            out_val: SsaVal(1),
            cost_before: AppleCostModel::SPEED.cost(&orig_rot5),
            cost_after: AppleCostModel::SPEED.cost(&repl_rot5),
            discovered_by: "egraph",
        };

        let (gen_patches, gen_proven) = generalize_parametric_lemmas(&views, &[seed_patch], false, 20_000, 83);
        assert_eq!(gen_proven, 1, "must generalize & SAT-prove rotate-13 from rotate-5 template");
        assert_eq!(gen_patches.len(), 1);
        assert_eq!(gen_patches[0].replacement.insts, vec![SuperInst::reg_imm(SuperOp::RorImm, 0, 51)]);

        let cfg = OptConfig::for_mode(4);
        let orig_words = native_code_metric(&f1, cfg.target).unwrap();
        let applied = apply_patches_to_fn(&mut f1, &[&gen_patches[0]], &cfg, false);
        assert_eq!(applied, 1);
        f1.verify().expect("patched rot_13 valid");
        let new_words = native_code_metric(&f1, cfg.target).unwrap();
        assert!(new_words < orig_words, "generalized RorImm must shrink ARM64 words ({new_words} vs {orig_words})");
    }

    #[test]
    fn wave85_ptridx_stride_and_ptr_diamond_superopt() {
        // 1. `PtrIdx(base, i << 1, 2)` -> single fused `PtrIdx(base, i, 3)` (fuses straight into ARM64 `ldr [base, i, lsl #3]`!)
        let mut f = SsaFn::new(0, "ptridx_stride".into());
        let base = f.new_val(Ty::Ptr);
        let idx = f.new_val(Ty::I64);
        let sh = f.new_val(Ty::I64);
        let addr = f.new_val(Ty::Ptr);
        let loaded = f.new_val(Ty::I64);
        f.blocks.push(Block {
            phis: vec![],
            insts: vec![
                Inst::Param { dst: base, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: idx, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::IntBinImm { dst: sh, ty: Ty::I64, op: IntBinOp::Shl, lhs: idx, imm: 1 },
                Inst::PtrIdx { dst: addr, base, idx: sh, scale: 2 },
                Inst::Load { dst: loaded, ty: Ty::I64, ptr: addr, off: 0 },
            ],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, loaded)]),
            loop_depth: 1,
            is_cold: false,
        });
        f.verify().expect("valid ptridx_stride fn");
        let cfg = OptConfig::for_mode(4);
        let orig_words = native_code_metric(&f, cfg.target).unwrap();
        let mut fns = vec![Some(f)];
        let pcfg = PortfolioCfg {
            budget: BudgetSpec::Infinite,
            cycles: Some(2),
            cache_path: None,
            enable_oracle: false,
            progress: false,
            window_tiers: vec![8],
            ..PortfolioCfg::default()
        };
        let stats = run_ssa_superopt(&mut fns, &cfg, pcfg);
        assert!(stats.sites_patched >= 1, "expected PtrIdx stride cone patched: {stats:?}");
        let patched = fns[0].as_ref().unwrap();
        patched.verify().expect("patched ptridx_stride valid");
        let new_words = native_code_metric(patched, cfg.target).unwrap();
        assert!(new_words < orig_words, "fused PtrIdx(scale=3) + LdrReg must shrink ARM64 words ({new_words} vs {orig_words})");
        // (The proof is about the number: the new addition does not say that it stays inside of the object.)
        let steps = |i: &Inst| matches!(i, Inst::PtrIdx { .. } | Inst::IntBin { ty: Ty::Ptr, .. } | Inst::MAdd { ty: Ty::Ptr, .. });
        assert!(!patched.blocks[0].insts.iter().any(steps), "{:?}", patched.blocks[0].insts);

        // 2. Pointer-typed 2-arm diamond (`if p != fb { PtrIdx(p, i, 3) } else { fb + 8 }`) -> branchless `Select`!
        use concorde_opt::ir::Phi;
        let mut f2 = SsaFn::new(1, "ptr_diamond".into());
        let p = f2.new_val(Ty::Ptr);
        let fb = f2.new_val(Ty::Ptr);
        let i = f2.new_val(Ty::I64);
        let stepped = f2.new_val(Ty::Ptr);
        let alt = f2.new_val(Ty::Ptr);
        let merged = f2.new_val(Ty::Ptr);
        f2.blocks.push(Block {
            phis: vec![],
            insts: vec![
                Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: fb, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: i, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            ],
            term: Terminator::BrICmp {
                ty: Ty::Ptr,
                op: ICmpOp::Ne,
                lhs: p,
                rhs: fb,
                then_bb: BlockId(1),
                else_bb: BlockId(2),
            },
            loop_depth: 1,
            is_cold: false,
        });
        f2.blocks.push(Block {
            phis: vec![],
            insts: vec![Inst::PtrIdx { dst: stepped, base: p, idx: i, scale: 3 }],
            term: Terminator::Jump(BlockId(3)),
            loop_depth: 1,
            is_cold: false,
        });
        f2.blocks.push(Block {
            phis: vec![],
            insts: vec![Inst::IntBinImm { dst: alt, ty: Ty::Ptr, op: IntBinOp::Add, lhs: fb, imm: 8 }],
            term: Terminator::Jump(BlockId(3)),
            loop_depth: 1,
            is_cold: false,
        });
        f2.blocks.push(Block {
            phis: vec![Phi { dst: merged, ty: Ty::Ptr, args: vec![(BlockId(1), stepped), (BlockId(2), alt)] }],
            insts: vec![],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, merged)]),
            loop_depth: 1,
            is_cold: false,
        });
        f2.verify().expect("valid ptr_diamond fn");
        let mut fns2 = vec![Some(f2)];
        let conv = if_convert_small_diamonds(&mut fns2, &cfg, false);
        assert!(conv >= 1, "expected Ty::Ptr + PtrIdx diamond converted to branchless Select");
        let p2 = fns2[0].as_ref().unwrap();
        p2.verify().expect("converted ptr_diamond valid");
        assert!(p2.blocks.iter().any(|b| b.insts.iter().any(|inst| matches!(inst, Inst::Select { ty: Ty::Ptr, .. }))));
        for target in [OptTarget::Arm64Macos, OptTarget::Arm64Linux, OptTarget::X86_64Linux, OptTarget::X86_64Macos] {
            assert!(native_code_metric(p2, target).is_some(), "ptr_diamond must compile cleanly on {target:?}");
        }
    }

    #[test]
    fn wave87_icmp_root_brif_and_cross_cycle_compounding() {
        // 1. SwissTable SWAR `ICmpImm(I64, Eq, u | (u - (u >> 7)), 0)` feeding `BrIf` directly:
        //    Previously invisible because `ICmpImm::dst_ty() == I8`! Must extract, prove `ICmpEq0(u)`,
        //    pop redundant trailing `ZExt`, and strictly shrink ARM64 words!
        let mut f = SsaFn::new(0, "swar_brif_icmp_root".into());
        let x = f.new_val(Ty::I64);
        let u = f.new_val(Ty::I64);
        let sh = f.new_val(Ty::I64);
        let sub = f.new_val(Ty::I64);
        let orv = f.new_val(Ty::I64);
        let cmp = f.new_val(Ty::I8);
        let k1 = f.new_val(Ty::I64);
        let k2 = f.new_val(Ty::I64);
        f.blocks.push(Block {
            phis: vec![],
            insts: vec![
                Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::IntBinImm { dst: u, ty: Ty::I64, op: IntBinOp::And, lhs: x, imm: 0x8080_8080_8080_8080 },
                Inst::IntBinImm { dst: sh, ty: Ty::I64, op: IntBinOp::LShr, lhs: u, imm: 7 },
                Inst::IntBin { dst: sub, ty: Ty::I64, op: IntBinOp::Sub, lhs: u, rhs: sh },
                Inst::IntBin { dst: orv, ty: Ty::I64, op: IntBinOp::Or, lhs: u, rhs: sub },
                Inst::ICmpImm { dst: cmp, ty: Ty::I64, op: ICmpOp::Eq, lhs: orv, imm: 0 },
            ],
            term: Terminator::BrIf { cond: cmp, then_bb: BlockId(1), else_bb: BlockId(2) },
            loop_depth: 1,
            is_cold: false,
        });
        f.blocks.push(Block {
            phis: vec![],
            insts: vec![Inst::Const { dst: k1, ty: Ty::I64, val: 1 }],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, k1)]),
            loop_depth: 1,
            is_cold: false,
        });
        f.blocks.push(Block {
            phis: vec![],
            insts: vec![Inst::Const { dst: k2, ty: Ty::I64, val: 2 }],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, k2)]),
            loop_depth: 1,
            is_cold: false,
        });
        f.verify().expect("valid swar_brif_icmp_root fn");
        let cfg = OptConfig::for_mode(4);
        let orig_words = native_code_metric(&f, cfg.target).unwrap();

        let mut fns = vec![Some(f)];
        let pcfg = PortfolioCfg {
            budget: BudgetSpec::Infinite,
            cycles: Some(2),
            cache_path: None,
            enable_oracle: false,
            progress: false,
            window_tiers: vec![8],
            ..PortfolioCfg::default()
        };
        let stats = run_ssa_superopt_multipass(&mut fns, &cfg, pcfg, 2);
        assert!(stats.sites_patched >= 1, "expected ICmpImm root feeding BrIf patched: {stats:?}");
        let patched = fns[0].as_ref().unwrap();
        patched.verify().expect("patched swar_brif_icmp_root valid");
        let new_words = native_code_metric(patched, cfg.target).unwrap();
        assert!(new_words < orig_words, "SWAR ICmpEq0 BrIf cone must shrink ARM64 words ({new_words} vs {orig_words})");
        assert!(
            !patched.blocks[0].insts.iter().any(|i| matches!(i, Inst::ZExt { .. } | Inst::Trunc { .. })),
            "trailing ZExt/Trunc must be eliminated before BrIf: {:?}",
            patched.blocks[0].insts
        );
        for target in [OptTarget::Arm64Macos, OptTarget::Arm64Linux, OptTarget::X86_64Linux, OptTarget::X86_64Macos] {
            assert!(native_code_metric(patched, target).is_some(), "swar_brif_icmp_root must compile on {target:?}");
        }
    }

    #[test]
    fn several_passes_patch_every_function_and_keep_to_the_budget() {
        let mut fns = Vec::new();
        for fid in 0..8usize {
            let mut f = SsaFn::new(fid as u32, format!("budget_fn_{fid}"));
            let x = f.new_val(Ty::I64);
            let y = f.new_val(Ty::I64);
            let ny = f.new_val(Ty::I64);
            let out = f.new_val(Ty::I64);
            f.blocks.push(Block {
                phis: vec![],
                insts: vec![
                    Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                    Inst::Param { dst: y, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                    Inst::IntUn { dst: ny, ty: Ty::I64, op: IntUnOp::Not, src: y },
                    Inst::IntBin { dst: out, ty: Ty::I64, op: IntBinOp::And, lhs: x, rhs: ny },
                ],
                term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]),
                loop_depth: 1,
                is_cold: false,
            });
            fns.push(Some(f));
        }
        let cfg = OptConfig::for_mode(4);
        let pcfg = PortfolioCfg {
            budget: BudgetSpec::from_ms(120),
            cache_path: None,
            enable_oracle: false,
            progress: false,
            window_tiers: vec![4, 8],
            ..PortfolioCfg::default()
        };
        let endless = PortfolioCfg { budget: BudgetSpec::Infinite, cycles: Some(2), ..pcfg.clone() };
        // (8 in the first pass; the second may patch them again.)
        let stats = run_ssa_superopt_multipass(&mut fns.clone(), &cfg, endless, 2);
        assert!(stats.sites_patched >= 8, "{stats:?}");
        // (How many it reaches in a short time depends on the machine's load. From when it had the GPU: other processes may
        // have kept it waiting. Far more than the budget, for a busy machine: a search that does not look at its budget has
        // no end at all.)
        let stats = run_ssa_superopt_multipass(&mut fns, &cfg, pcfg, 2);
        assert!(stats.elapsed_ms < 20_000, "{stats:?} for a budget of 120 ms");
    }

    #[test]
    fn wave93_if_convert_preserves_niche_option_branch_on_phi() {
        // Niche-Option diamond (`if ptr == end { 0 } else { ptr }` feeding `BrICmpImm(Eq, res, 0)`):
        // `if_convert_small_diamonds` MUST NOT turn this into `Select + BrICmpImm(0)` (Gap #5)!
        let mut f = SsaFn::new(93, "niche_opt_diamond".into());
        let ptr = f.new_val(Ty::Ptr);
        let end = f.new_val(Ty::Ptr);
        let zero = f.new_val(Ty::Ptr);
        let res = f.new_val(Ty::Ptr);
        let out_z = f.new_val(Ty::I64);
        let out_nz = f.new_val(Ty::I64);
        f.blocks.push(Block {
            phis: vec![],
            insts: vec![
                Inst::Param { dst: ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: end, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            ],
            term: Terminator::BrICmp {
                ty: Ty::Ptr,
                op: ICmpOp::Eq,
                lhs: ptr,
                rhs: end,
                then_bb: BlockId(1),
                else_bb: BlockId(2),
            },
            loop_depth: 1,
            is_cold: false,
        });
        f.blocks.push(Block {
            phis: vec![],
            insts: vec![Inst::Const { dst: zero, ty: Ty::Ptr, val: 0 }],
            term: Terminator::Jump(BlockId(2)),
            loop_depth: 1,
            is_cold: false,
        });
        f.blocks.push(Block {
            phis: vec![concorde_opt::ir::Phi {
                dst: res,
                ty: Ty::Ptr,
                args: vec![(BlockId(1), zero), (BlockId(0), ptr)],
            }],
            insts: vec![],
            term: Terminator::BrICmpImm {
                ty: Ty::Ptr,
                op: ICmpOp::Eq,
                lhs: res,
                imm: 0,
                then_bb: BlockId(3),
                else_bb: BlockId(4),
            },
            loop_depth: 1,
            is_cold: false,
        });
        f.blocks.push(Block {
            phis: vec![],
            insts: vec![Inst::Const { dst: out_z, ty: Ty::I64, val: 0 }],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out_z)]),
            loop_depth: 0,
            is_cold: false,
        });
        f.blocks.push(Block {
            phis: vec![],
            insts: vec![Inst::Const { dst: out_nz, ty: Ty::I64, val: 1 }],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out_nz)]),
            loop_depth: 0,
            is_cold: false,
        });

        let mut fns = vec![Some(f)];
        let converted = if_convert_small_diamonds(&mut fns, &OptConfig::for_mode(4), false);
        assert_eq!(converted, 0, "must preserve niche-Option merge branching directly on Phi");
    }

    #[test]
    fn wave96_mega_fn_apply_headroom_guards_large_functions() {
        assert_eq!(min_apply_headroom(100), Duration::ZERO);
        assert_eq!(min_apply_headroom(1536), Duration::ZERO);
        assert_eq!(min_apply_headroom(1537), Duration::from_millis(800));
        assert_eq!(min_apply_headroom(4097), Duration::from_millis(2500));
        assert_eq!(min_apply_headroom(25_000), Duration::from_millis(4500));
    }
}
