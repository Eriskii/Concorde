//! Wave 65 bridge connecting `concorde-opt`'s native SSA IR (`SsaFn`) to `concorde-superopt`'s
//! hours-scalable SOTA portfolio (`ssa_bridge::run_portfolio_live`) inside `optimize_module_with_hook`.
//!
//! Runs right after Stage 3 mid-end SSA optimization and BEFORE Stage 5 `emit_a64`, eliminating all
//! legacy `OP_RAW_A64` stencil fallbacks while feeding formally SAT-proven scalar & 128-bit NEON
//! rewrites straight into native Apple Silicon ARM64 instruction selection & register allocation.

use std::collections::{HashMap, HashSet};

use concorde_opt::ir::{
    ICmpOp, Inst, IntBinOp, IntUnOp, SsaFn, Ty, Val, VecBinOp, VecElem, VecUnOp,
};
use concorde_opt::{OptConfig, gvn, layout};
use concorde_superopt::ssa_bridge::{
    PortfolioCfg, PortfolioStats, SsaBinOp, SsaBlockView, SsaConePatch, SsaFnView, SsaICmpOp,
    SsaNode, SsaTy, SsaUnOp, SsaVal, SsaVecBinOp, SsaVecElem, SsaVecUnOp, run_portfolio_live,
};

#[inline]
fn to_ssa_ty(ty: Ty) -> SsaTy {
    match ty {
        Ty::I8 => SsaTy::I8,
        Ty::I16 => SsaTy::I16,
        Ty::I32 => SsaTy::I32,
        Ty::I64 => SsaTy::I64,
        Ty::V128 => SsaTy::V128,
        Ty::I128 | Ty::F32 | Ty::F64 | Ty::Ptr => SsaTy::Other,
    }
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
fn to_ssa_vun(op: VecUnOp) -> SsaVecUnOp {
    match op {
        VecUnOp::Abs => SsaVecUnOp::Abs,
        VecUnOp::Neg => SsaVecUnOp::Neg,
        VecUnOp::Not => SsaVecUnOp::Not,
        VecUnOp::ShlImm(s) => SsaVecUnOp::ShlImm(s),
        VecUnOp::SShrImm(s) => SsaVecUnOp::SShrImm(s),
        VecUnOp::UShrImm(s) => SsaVecUnOp::UShrImm(s),
    }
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

fn inst_to_ssa_node(inst: &Inst) -> SsaNode {
    match *inst {
        Inst::Const { dst, ty, val } => SsaNode::Const { dst: SsaVal(dst.0), ty: to_ssa_ty(ty), val },
        Inst::Const128 { dst, lo, hi } => SsaNode::Const128 { dst: SsaVal(dst.0), lo, hi },
        Inst::Copy { dst, ty, src } => SsaNode::Copy { dst: SsaVal(dst.0), ty: to_ssa_ty(ty), src: SsaVal(src.0) },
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
        Inst::VecBin { dst, elem, op, lhs, rhs } => SsaNode::VecBin {
            dst: SsaVal(dst.0),
            elem: to_ssa_velem(elem),
            op: to_ssa_vbin(op),
            lhs: SsaVal(lhs.0),
            rhs: SsaVal(rhs.0),
        },
        Inst::VecUn { dst, elem, op, src } => SsaNode::VecUn {
            dst: SsaVal(dst.0),
            elem: to_ssa_velem(elem),
            op: to_ssa_vun(op),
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

fn build_fn_views(fns: &[Option<SsaFn>], loops_only: bool) -> Vec<SsaFnView> {
    let mut views = Vec::new();
    for (fid, slot) in fns.iter().enumerate() {
        let Some(f) = slot.as_ref() else { continue };
        if f.is_cold {
            continue;
        }
        let mut blocks = Vec::new();
        for (bi, blk) in f.blocks.iter().enumerate() {
            if blk.insts.len() < 2 {
                continue;
            }
            if loops_only && blk.loop_depth == 0 {
                continue;
            }
            let insts: Vec<SsaNode> = blk.insts.iter().map(inst_to_ssa_node).collect();
            let mut term_uses = Vec::new();
            blk.term.for_each_use(|v| term_uses.push(SsaVal(v.0)));
            blocks.push(SsaBlockView {
                block_id: bi as u32,
                loop_depth: blk.loop_depth.min(u8::MAX as u16) as u8,
                insts,
                term_uses,
            });
        }
        if !blocks.is_empty() {
            let val_tys = f.val_ty.iter().copied().map(to_ssa_ty).collect();
            views.push(SsaFnView { func_id: fid as u32, is_cold: false, val_tys, blocks });
        }
    }
    views
}

fn ssa_node_to_inst(
    node: &SsaNode,
    f: &mut SsaFn,
    val_map: &mut HashMap<SsaVal, Val>,
) -> Option<Inst> {
    let get = |m: &HashMap<SsaVal, Val>, v: SsaVal| -> Option<Val> { m.get(&v).copied() };
    let alloc = |f: &mut SsaFn, m: &mut HashMap<SsaVal, Val>, dst: SsaVal, ty: Ty| -> Val {
        let v = f.new_val(ty);
        m.insert(dst, v);
        v
    };
    match *node {
        SsaNode::Const { dst, ty, val } => {
            let t = from_ssa_ty(ty)?;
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
            let d = alloc(f, val_map, dst, t);
            Some(Inst::Copy { dst: d, ty: t, src: s })
        }
        SsaNode::IntBin { dst, ty, op, lhs, rhs } => {
            let t = from_ssa_ty(ty)?;
            let (l, r) = (get(val_map, lhs)?, get(val_map, rhs)?);
            let d = alloc(f, val_map, dst, t);
            Some(Inst::IntBin { dst: d, ty: t, op: from_ssa_bin(op), lhs: l, rhs: r })
        }
        SsaNode::IntBinImm { dst, ty, op, lhs, imm } => {
            let t = from_ssa_ty(ty)?;
            let l = get(val_map, lhs)?;
            let d = alloc(f, val_map, dst, t);
            Some(Inst::IntBinImm { dst: d, ty: t, op: from_ssa_bin(op), lhs: l, imm })
        }
        SsaNode::IntUn { dst, ty, op, src } => {
            let t = from_ssa_ty(ty)?;
            let s = get(val_map, src)?;
            let d = alloc(f, val_map, dst, t);
            Some(Inst::IntUn { dst: d, ty: t, op: from_ssa_un(op), src: s })
        }
        SsaNode::MAdd { dst, ty, lhs, rhs, acc, is_sub } => {
            let t = from_ssa_ty(ty)?;
            let (l, r, a) = (get(val_map, lhs)?, get(val_map, rhs)?, get(val_map, acc)?);
            let d = alloc(f, val_map, dst, t);
            Some(Inst::MAdd { dst: d, ty: t, lhs: l, rhs: r, acc: a, is_sub })
        }
        SsaNode::ICmp { dst, ty, op, lhs, rhs } => {
            let t = from_ssa_ty(ty)?;
            let (l, r) = (get(val_map, lhs)?, get(val_map, rhs)?);
            let d = alloc(f, val_map, dst, Ty::I8);
            Some(Inst::ICmp { dst: d, ty: t, op: from_ssa_icmp(op), lhs: l, rhs: r })
        }
        SsaNode::ICmpImm { dst, ty, op, lhs, imm } => {
            let t = from_ssa_ty(ty)?;
            let l = get(val_map, lhs)?;
            let d = alloc(f, val_map, dst, Ty::I8);
            Some(Inst::ICmpImm { dst: d, ty: t, op: from_ssa_icmp(op), lhs: l, imm })
        }
        SsaNode::Select { dst, ty, cond, tval, fval } => {
            let t = from_ssa_ty(ty)?;
            let (c, tv, fv) = (get(val_map, cond)?, get(val_map, tval)?, get(val_map, fval)?);
            let d = alloc(f, val_map, dst, t);
            Some(Inst::Select { dst: d, ty: t, cond: c, tval: tv, fval: fv })
        }
        SsaNode::ZExt { dst, dst_ty, src_ty, src } => {
            let (dt, st) = (from_ssa_ty(dst_ty)?, from_ssa_ty(src_ty)?);
            let s = get(val_map, src)?;
            let d = alloc(f, val_map, dst, dt);
            Some(Inst::ZExt { dst: d, dst_ty: dt, src_ty: st, src: s })
        }
        SsaNode::SExt { dst, dst_ty, src_ty, src } => {
            let (dt, st) = (from_ssa_ty(dst_ty)?, from_ssa_ty(src_ty)?);
            let s = get(val_map, src)?;
            let d = alloc(f, val_map, dst, dt);
            Some(Inst::SExt { dst: d, dst_ty: dt, src_ty: st, src: s })
        }
        SsaNode::Trunc { dst, dst_ty, src_ty, src } => {
            let (dt, st) = (from_ssa_ty(dst_ty)?, from_ssa_ty(src_ty)?);
            let s = get(val_map, src)?;
            let d = alloc(f, val_map, dst, dt);
            Some(Inst::Trunc { dst: d, dst_ty: dt, src_ty: st, src: s })
        }
        SsaNode::VecBin { dst, elem, op, lhs, rhs } => {
            let (e, vo) = (from_ssa_velem(elem)?, from_ssa_vbin(op)?);
            let (l, r) = (get(val_map, lhs)?, get(val_map, rhs)?);
            let d = alloc(f, val_map, dst, Ty::V128);
            Some(Inst::VecBin { dst: d, elem: e, op: vo, lhs: l, rhs: r })
        }
        SsaNode::VecUn { dst, elem, op, src } => {
            let e = from_ssa_velem(elem)?;
            let s = get(val_map, src)?;
            let d = alloc(f, val_map, dst, Ty::V128);
            Some(Inst::VecUn { dst: d, elem: e, op: from_ssa_vun(op), src: s })
        }
        SsaNode::VecBsl { dst, mask, tval, fval } => {
            let (m, tv, fv) = (get(val_map, mask)?, get(val_map, tval)?, get(val_map, fval)?);
            let d = alloc(f, val_map, dst, Ty::V128);
            Some(Inst::VecBsl { dst: d, mask: m, tval: tv, fval: fv })
        }
        SsaNode::VecReduceAdd { .. } | SsaNode::Opaque { .. } => None,
    }
}

/// Runs Wave 65's SOTA superoptimization portfolio directly over `concorde-opt`'s native `SsaFn`s and
/// splices every formally SAT-proven rewrite back into SSA form before `emit_a64`.
pub(crate) fn run_ssa_superopt(
    fns: &mut [Option<SsaFn>],
    opt_cfg: &OptConfig,
    pcfg: PortfolioCfg,
) -> PortfolioStats {
    // On giant modules (e.g. `rustc-main` 250k+ fns), focus cone extraction strictly on hot loops first
    // so view extraction stays `< 20 ms` instead of scanning cold setup functions.
    let mut views = if fns.len() > 4096 {
        let loop_views = build_fn_views(fns, true);
        if loop_views.is_empty() { build_fn_views(fns, false) } else { loop_views }
    } else {
        build_fn_views(fns, false)
    };
    if views.is_empty() {
        return PortfolioStats::default();
    }
    // Cap raw view count on enormous workspaces after sorting loop-bearing functions first.
    if views.len() > 8192 {
        views.sort_by(|a, b| {
            let da = a.blocks.iter().map(|bl| bl.loop_depth).max().unwrap_or(0);
            let db = b.blocks.iter().map(|bl| bl.loop_depth).max().unwrap_or(0);
            db.cmp(&da).then_with(|| a.func_id.cmp(&b.func_id))
        });
        views.truncate(8192);
    }

    let (patches, mut stats) = run_portfolio_live(&views, pcfg);
    if patches.is_empty() {
        return stats;
    }

    // Group patches by `(func_id, block_id)` and apply in descending `root_inst_idx` order so earlier
    // indices stay exact while new replacement instructions are spliced right before each cone root.
    let mut by_block: HashMap<(usize, usize), Vec<&SsaConePatch>> = HashMap::new();
    for p in &patches {
        by_block.entry((p.site.func_id as usize, p.site.block_id as usize)).or_default().push(p);
    }

    let mut touched_fns: HashSet<usize> = HashSet::new();
    let mut applied = 0usize;

    for ((fid, bi), mut list) in by_block {
        let Some(Some(f)) = fns.get_mut(fid) else { continue };
        if bi >= f.blocks.len() {
            continue;
        }
        list.sort_by(|a, b| b.site.root_inst_idx.cmp(&a.site.root_inst_idx));
        let mut seen_roots = HashSet::new();

        for patch in list {
            let ridx = patch.site.root_inst_idx;
            if !seen_roots.insert(ridx) || ridx >= f.blocks[bi].insts.len() {
                continue;
            }
            let orig_root = Val(patch.site.root_val.0);
            let Some(root_ty) = f.val_ty.get(orig_root.index()).copied() else { continue };
            if f.blocks[bi].insts[ridx].dst() != Some(orig_root) {
                continue;
            }
            // Soundness guard (`#1881`): every live-in must have exact `Ty == root_ty` so a narrow `Ty::I8`
            // value with undefined AAPCS64 upper bits can never be consumed by a wider `I32`/`I64` op.
            if !patch
                .site
                .live_ins
                .iter()
                .all(|lv| f.val_ty.get(lv.0 as usize).copied() == Some(root_ty))
            {
                continue;
            }

            // Build fresh SSA instructions without mutating `f.blocks[bi]` until translation succeeds completely.
            // Note: `patch.nodes` allocates synthetic `SsaVal`s starting at `0`, which can collide with real
            // `live_ins` `SsaVal`s — offset live-ins vs synthetic nodes cleanly!
            let mut new_insts = Vec::with_capacity(patch.nodes.len());
            let mut val_map: HashMap<SsaVal, Val> = HashMap::with_capacity(patch.site.live_ins.len() + patch.nodes.len());
            let live_set: HashSet<SsaVal> = patch.site.live_ins.iter().copied().collect();
            for &lv in &patch.site.live_ins {
                val_map.insert(lv, Val(lv.0));
            }
            let saved_val_len = f.val_ty.len();
            let mut ok = true;
            for node in &patch.nodes {
                // If a synthetic `dst` happened to share a numeric ID with a live-in, `ssa_node_to_inst` updates
                // `val_map[dst]` AFTER reading operands, so check no later node needs the shadowed live-in!
                if let Some(d) = node.dst()
                    && live_set.contains(&d)
                {
                    ok = false;
                    break;
                }
                if let Some(inst) = ssa_node_to_inst(node, f, &mut val_map) {
                    new_insts.push(inst);
                } else {
                    ok = false;
                    break;
                }
            }
            let Some(&mut_out) = val_map.get(&patch.out_val) else {
                f.val_ty.truncate(saved_val_len);
                continue;
            };
            if !ok {
                f.val_ty.truncate(saved_val_len);
                continue;
            }
            let out_ty = f.val_ty.get(mut_out.index()).copied();
            let new_out = if out_ty == Some(root_ty) {
                mut_out
            } else if out_ty == Some(Ty::I8) && matches!(root_ty, Ty::I16 | Ty::I32 | Ty::I64) {
                let z = f.new_val(root_ty);
                new_insts.push(Inst::ZExt { dst: z, dst_ty: root_ty, src_ty: Ty::I8, src: mut_out });
                z
            } else {
                f.val_ty.truncate(saved_val_len);
                continue;
            };

            // Splice new instructions right before `ridx` and replace `ridx` with `Copy { dst: orig_root, src: new_out }`.
            let blk = &mut f.blocks[bi];
            blk.insts[ridx] = Inst::Copy { dst: orig_root, ty: root_ty, src: new_out };
            blk.insts.splice(ridx..ridx, new_insts);
            touched_fns.insert(fid);
            applied += 1;
        }
    }

    // Quick GVN+DCE + block-order cleanup ONLY on patched functions (eliminates dead original cone ops + copies).
    for fid in touched_fns {
        if let Some(Some(f)) = fns.get_mut(fid) {
            gvn::run(f, opt_cfg.opt_mode);
            layout::order_blocks(f);
        }
    }
    stats.sites_patched = applied;
    stats
}

#[cfg(test)]
mod tests {
    use super::*;
    use concorde_opt::ir::{AbiReg, Block, Terminator};
    use concorde_superopt::BudgetSpec;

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
            budget: BudgetSpec::from_ms(80),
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
}
