//! The tree of vector operations that computes what a run of stores writes.

use super::segment::{Segment, View};
use crate::OptTarget;
use crate::ir::{
    BlockId, DomTree, FCmpOp, FltBinOp, FltUnOp, ICmpOp, Inst, IntBinOp, IntUnOp, Val, VecBinOp, VecElem, VecUnOp,
};
use crate::isel_vec::movi_word;
use crate::vectorize::target::{VecOp, supports};

pub const NONE: u32 = u32::MAX;
const MAX_NODES: usize = 64;
const MAX_DEPTH: u32 = 16;

/// What one lane holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arg {
    Val(Val),
    Imm(u64),
}

/// Input to one step of an IEEE-754 bit-exact ordered horizontal float reduction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OrdArg {
    /// Lane `.1` of arg vector `.0` (`0` or `1`).
    Lane(u8, u8),
    /// Output of earlier step `.0`.
    Step(u8),
}

/// Operation performed at each step of an IEEE-754 bit-exact ordered horizontal float reduction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OrdOp {
    Flt(FltBinOp),
    /// `Select(FCmp(op, lhs, rhs), tval, fval)` (`swap = false`: `tval=lhs, fval=rhs`; `swap = true`: `tval=rhs, fval=lhs`).
    FMinMax(FCmpOp, bool),
}

/// The operation all lanes of a bundle have in common. Lane types are those of the operands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    Store,
    /// Dual-vector 32B contiguous store (`2 * one` lanes = `2x V128`, e.g. `4x f64` / `4x i64`), sharing splats/consts.
    StoreWide2,
    /// Stride-2 AoS interleaved store (`2 * one` contiguous stores = 32B) via `ZipLo`/`ZipHi` (or SSSE3 `VecTbl`).
    StoreInterleave2,
    /// Stride-4 AoS interleaved store (`4 * one` contiguous stores = 64B) via 2-stage 4x4 `ZipLo`/`ZipHi` transpose.
    StoreInterleave4,
    /// Horizontal integer reduction (`Add`, `Mul`, `And`, `Or`, `Xor`, `MinS`, `MaxS`, `MinU`, `MaxU`) of `lanes`
    /// elements (`1x` or `2x V128`) into one scalar. `members[0]` is the root instruction whose `dst` receives the result.
    Reduce(VecBinOp, u8),
    /// Bit-exact IEEE-754 ordered horizontal floating-point reduction (`FAdd`/`FMul`/`FMin`/`FMax`) of `lanes`
    /// (`1x`/`2x V128`) leaves: vectorizes the leaf computations and replays the exact original scalar tree from extracts.
    OrderedReduce(OrdOp, u8),
    /// Horizontal boolean equality/inequality reduction (`#[derive(PartialEq)]` / struct & array `==`/`!=` chains):
    /// `is_and` (`true` = `And` chain, `false` = `Or` chain), `is_eq` (`true` = `Eq` leaves, `false` = `Ne` leaves),
    /// across `lanes` (`1x` or `2x V128`) comparisons of `elem` into one `Ty::I8` (`0`/`1`) result (`members[0]`).
    BoolCmpReduce {
        is_and: bool,
        is_eq: bool,
        lanes: u8,
    },
    /// Virtual zero-store root for multi-register `Ret` or sibling `Phi` backedge tuples (`1x` or `2x V128`):
    /// its child bundles stay externally visible in `wanted()`, automatically emitting `VecExtract` into the original `Val`s.
    TupleOut,
    /// Root for a 2x`I64` -> `V128` vector build (`VecInsert(VecSplat(I64, lo), 1, hi)`), e.g. feeding lifted NEON
    /// `vpmaxq_u8`/`vqtbl1q_u8`/`vqtbl2q_u8` (`memchr`, `bstr`, `base64-simd`, `uuid-simd`): replaces the build with
    /// the packed `V128` directly via `Inst::Copy`.
    VecPack,
    /// Two 64-bit `OP_SIMD64` sequences (`VecExtract(I64, 0, [VecUn(Not)?] VecBin(sub_elem, op, va, vb))`)
    /// packed directly into one native 128-bit `VecBin(sub_elem, op)` (+ `VecUn(Not)` when `.2 == true`).
    Simd64Bin(VecElem, VecBinOp, bool),
    Load,
    /// Stride-2 or stride-4 AoS deinterleave load (`(stride, field)` with `field < stride`) into 1 full `V128`.
    LoadStride(u8, u8),
    Bin(VecBinOp),
    Un(VecUnOp),
    /// Rotate-right by constant `r` bits (`0 < r < elem.bits()`): 1-insn `VecTbl` when `r % 8 == 0`, else `UShr|Shl`.
    RotImm(u8),
    /// `a + b`, but `a - b` in the lanes of the mask.
    AddSub(u16),
    /// `acc + a * b`, or `acc - a * b`: arguments `a`, `b`, `acc`.
    MulAdd(bool),
    /// Lane masks; `true`: the opposite of what the operation says.
    Cmp(VecBinOp, bool),
    /// Bitwise combination (`And` | `Or` | `Xor`) of two condition masks feeding a [`Shape::Select`].
    MaskBin(VecBinOp),
    /// Bitwise negation (`Xor(_, 1)`) of a condition mask feeding a [`Shape::Select`].
    MaskNot,
    /// Widens a narrower (`from`) all-0s/all-1s lane mask up to `elem` width via `ExtLoS` or `VecTbl`.
    MaskWiden(VecElem),
    /// Converts a vector of `I8` boolean bytes (`0` vs non-zero) into an `I8` all-0s/all-1s mask.
    MaskNonZero,
    /// Arguments: a [`Shape::Cmp`] (or mask tree), the value where it holds, the other one.
    Select,
    /// Integer lanes of the given type, extended (`true`: with their sign).
    Widen(VecElem, bool),
    /// The low bits of integer lanes of the given type.
    Narrow(VecElem),
    FloatWiden,
    FloatNarrow,
    /// The same bits as lanes of another type of that width.
    Bits(VecElem),
    /// Integers of the given type, signed or not, as floating-point numbers of the same or a greater width.
    ToFloat(VecElem, bool),
    ToInt(VecElem, bool),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// One instruction per lane, replaced by one.
    Bundle(Shape),
    Const,
    Splat(Val),
    Gather,
    /// The lanes of a vector that is there already.
    Whole(Val),
    /// The lanes of the first argument in another order.
    Perm([u8; 16]),
}

#[derive(Clone, Debug)]
pub struct Node {
    pub kind: Kind,
    pub elem: VecElem,
    pub lanes: Vec<Arg>,
    /// Of a bundle: the instruction of each lane, as an index into the segment.
    pub members: Vec<u32>,
    pub args: Vec<usize>,
}

pub struct Tree<'a> {
    pub w: &'a View<'a>,
    pub seg: &'a Segment,
    /// How often each value of the function is used.
    uses: &'a [u32],
    pub target: OptTarget,
    pub nodes: Vec<Node>,
    /// The node each instruction of the segment is a lane of.
    pub owner: Vec<u32>,
    /// Exact post-order steps for a `Shape::OrderedReduce` root (empty for all other trees).
    pub ord_steps: Vec<(OrdArg, OrdArg)>,
    /// The block in front of the loop (plus `DomTree`), for hoisting constants and splats.
    pre: Option<(BlockId, &'a DomTree)>,
}

/// An operation on lanes, the lane type and the operands.
type Split = (Shape, VecElem, Vec<(VecElem, Arg)>);

/// `inst` as an operation on lanes.
fn split(t: &Tree, inst: &Inst) -> Option<Split> {
    use Arg::{Imm, Val as V};
    use VecBinOp as B;
    use VecUnOp as U;
    let e = |ty| VecElem::of(ty);
    let konst = |v: Val| match *t.w.defs.inst(t.w.f, v)? {
        Inst::Const { ty, val, .. } => Some(val & ty.mask_u64()),
        _ => None,
    };
    Some(match *inst {
        Inst::Load { ty, .. } | Inst::LoadIdx { ty, .. } | Inst::SlotLoad { ty, .. } => (Shape::Load, e(ty)?, vec![]),
        Inst::Store { ty, val, .. } | Inst::StoreIdx { ty, val, .. } | Inst::SlotStore { ty, val, .. } => {
            (Shape::Store, e(ty)?, vec![(e(ty)?, V(val))])
        }
        Inst::FltBin { ty, op, lhs, rhs, .. } => {
            let op = match op {
                FltBinOp::FAdd => B::FAdd,
                FltBinOp::FSub => B::FSub,
                FltBinOp::FMul => B::FMul,
                FltBinOp::FDiv => B::FDiv,
            };
            (Shape::Bin(op), e(ty)?, vec![(e(ty)?, V(lhs)), (e(ty)?, V(rhs))])
        }
        Inst::FltUn { ty, op, src, .. } => {
            let op = match op {
                FltUnOp::FNeg => U::Neg,
                FltUnOp::FSqrt => U::FSqrt,
            };
            (Shape::Un(op), e(ty)?, vec![(e(ty)?, V(src))])
        }
        Inst::IntBin { ty, op, lhs, rhs, .. } => {
            let op = match op {
                IntBinOp::Add => B::Add,
                IntBinOp::Sub => B::Sub,
                IntBinOp::Mul => B::Mul,
                IntBinOp::And => B::And,
                IntBinOp::Or => B::Or,
                IntBinOp::Xor => B::Xor,
                IntBinOp::Shl => B::Shl,
                IntBinOp::LShr => B::LShr,
                IntBinOp::AShr => B::AShr,
                _ => return None,
            };
            (Shape::Bin(op), e(ty)?, vec![(e(ty)?, V(lhs)), (e(ty)?, V(rhs))])
        }
        Inst::IntBinImm { ty, op, lhs, imm, .. } => {
            let shift = (imm < ty.bits() as u64).then_some(imm as u8);
            let (shape, imm) = match op {
                IntBinOp::Add => (Shape::Bin(B::Add), imm),
                IntBinOp::Sub => (Shape::Bin(B::Add), imm.wrapping_neg()),
                IntBinOp::Mul => (Shape::Bin(B::Mul), imm),
                IntBinOp::And => (Shape::Bin(B::And), imm),
                IntBinOp::Or => (Shape::Bin(B::Or), imm),
                IntBinOp::Xor => (Shape::Bin(B::Xor), imm),
                IntBinOp::Shl => (Shape::Un(U::ShlImm(shift?)), 0),
                IntBinOp::LShr => (Shape::Un(U::UShrImm(shift?)), 0),
                IntBinOp::AShr => (Shape::Un(U::SShrImm(shift?)), 0),
                IntBinOp::Ror => {
                    let r = (imm & (ty.bits() as u64 - 1)) as u8;
                    if r == 0 {
                        return None;
                    }
                    (Shape::RotImm(r), 0)
                }
                _ => return None,
            };
            let mut args = vec![(e(ty)?, V(lhs))];
            if matches!(shape, Shape::Bin(_)) {
                args.push((e(ty)?, Imm(imm & ty.mask_u64())));
            }
            (shape, e(ty)?, args)
        }
        Inst::IntUn { ty, op, src, .. } => {
            let op = match op {
                IntUnOp::Neg => U::Neg,
                IntUnOp::Not => U::Not,
                IntUnOp::Clz => U::Clz,
                IntUnOp::Bswap => U::Bswap,
                IntUnOp::Popcnt => U::Popcnt,
                _ => return None,
            };
            (Shape::Un(op), e(ty)?, vec![(e(ty)?, V(src))])
        }
        Inst::IntOvf { dst_ovf, ty, op, lhs, rhs, .. } if t.uses[dst_ovf.index()] == 0 => {
            let op = match op {
                crate::ir::OvfOp::AddU | crate::ir::OvfOp::AddS => B::Add,
                crate::ir::OvfOp::SubU | crate::ir::OvfOp::SubS => B::Sub,
                crate::ir::OvfOp::MulU | crate::ir::OvfOp::MulS => B::Mul,
            };
            (Shape::Bin(op), e(ty)?, vec![(e(ty)?, V(lhs)), (e(ty)?, V(rhs))])
        }
        // (With floating-point numbers it rounds once.)
        Inst::MAdd { ty, lhs, rhs, acc, is_sub, .. } if !ty.is_float() => {
            (Shape::MulAdd(is_sub), e(ty)?, vec![(e(ty)?, V(lhs)), (e(ty)?, V(rhs)), (e(ty)?, V(acc))])
        }
        Inst::ICmp { ty, op, lhs, rhs, .. } => compare(t, e(ty)?, op, V(lhs), V(rhs))?,
        Inst::ICmpImm { ty, op, lhs, imm, .. } => compare(t, e(ty)?, op, V(lhs), Imm(imm & ty.mask_u64()))?,
        Inst::FCmp { ty, op, lhs, rhs, .. } => {
            let (op, swap, not) = match op {
                FCmpOp::Eq => (B::CmEq, false, false),
                FCmpOp::Ne => (B::CmEq, false, true),
                FCmpOp::Lt => (B::CmLtS, false, false),
                FCmpOp::Gt => (B::CmGtS, false, false),
                FCmpOp::Le => (B::CmGeS, true, false),
                FCmpOp::Ge => (B::CmGeS, false, false),
            };
            let (a, b) = if swap { (rhs, lhs) } else { (lhs, rhs) };
            (Shape::Cmp(op, not), e(ty)?, vec![(e(ty)?, V(a)), (e(ty)?, V(b))])
        }
        Inst::Select { ty, cond, tval, fval, .. } => {
            if let Some(ab) = abs_select(t, ty, cond, tval, fval) {
                ab
            } else if let Some(mm) = min_max_select(t, ty, cond, tval, fval) {
                mm
            } else {
                (Shape::Select, e(ty)?, vec![(VecElem::I8, V(cond)), (e(ty)?, V(tval)), (e(ty)?, V(fval))])
            }
        }
        Inst::ZExt { dst_ty, src_ty, src, .. } => {
            (Shape::Widen(e(src_ty)?, false), e(dst_ty)?, vec![(e(src_ty)?, V(src))])
        }
        Inst::SExt { dst_ty, src_ty, src, .. } => {
            (Shape::Widen(e(src_ty)?, true), e(dst_ty)?, vec![(e(src_ty)?, V(src))])
        }
        Inst::Trunc { dst_ty, src_ty, src, .. } => (Shape::Narrow(e(src_ty)?), e(dst_ty)?, vec![(e(src_ty)?, V(src))]),
        Inst::FpExt { src, .. } => (Shape::FloatWiden, VecElem::F64, vec![(VecElem::F32, V(src))]),
        Inst::FpTrunc { src, .. } => (Shape::FloatNarrow, VecElem::F32, vec![(VecElem::F64, V(src))]),
        Inst::Bitcast { dst_ty, src, .. } if konst(src).is_none() => {
            let from = e(t.w.f.val_ty(src))?;
            (from.bits() == e(dst_ty)?.bits()).then_some(())?;
            (Shape::Bits(from), e(dst_ty)?, vec![(from, V(src))])
        }
        Inst::IntToFlt { dst_ty, src_ty, signed, src, .. } if src_ty.bits() <= dst_ty.bits() => {
            (Shape::ToFloat(e(src_ty)?, signed), e(dst_ty)?, vec![(e(src_ty)?, V(src))])
        }
        Inst::FltToInt { dst_ty, src_ty, signed, src, .. } if src_ty.bits() == dst_ty.bits() => {
            (Shape::ToInt(e(src_ty)?, signed), e(dst_ty)?, vec![(e(src_ty)?, V(src))])
        }
        Inst::VecExtract { dst_ty: crate::ir::Ty::I64, elem: VecElem::I64, lane: 0, vec, .. } => {
            let (sub_elem, sub_op, inv, ..) = match_simd64_lane(t.w.f, t.w.defs, vec)?;
            (Shape::Simd64Bin(sub_elem, sub_op, inv), VecElem::I64, vec![])
        }
        _ => return None,
    })
}

/// Operand of a 64-bit `OP_SIMD64` sequence whose low and high 64-bit halves are identical.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Simd64Operand {
    /// `VecSplat(I64, src)` -> scalar `I64` lane input (`splat_val`, `src`).
    Splat64(Val, Val),
    /// `VecConst { lo, hi }` with `lo == hi` -> 64-bit constant lane input.
    Const64(u64),
    /// Duplicated `V128` vector (`VecSplat(I8|I16|I32, _)`, e.g. GVN-folded needle splat) usable directly as `Whole`.
    DupVec(Val),
}

fn simd64_operand(f: &crate::ir::SsaFn, defs: &crate::scev::Defs, v: Val) -> Option<Simd64Operand> {
    match *defs.inst(f, v)? {
        Inst::VecSplat { elem: VecElem::I64, src, .. } => Some(Simd64Operand::Splat64(v, src)),
        Inst::VecConst { lo, hi, .. } if lo == hi => Some(Simd64Operand::Const64(lo)),
        Inst::VecSplat { .. } => Some(Simd64Operand::DupVec(v)),
        _ => None,
    }
}

/// Matches the `[VecUn(Not)?] VecBin(sub_elem, cmp_op, va, vb)` tree emitted by `lift.rs` for `OP_SIMD64`.
/// Returns `(sub_elem, sub_op, inv, bin_val, un_val, va_op, vb_op)`.
#[allow(clippy::type_complexity)]
fn match_simd64_lane(
    f: &crate::ir::SsaFn,
    defs: &crate::scev::Defs,
    vec: Val,
) -> Option<(VecElem, VecBinOp, bool, Val, Option<Val>, Simd64Operand, Simd64Operand)> {
    let (inv, un_val, bin_val) = match *defs.inst(f, vec)? {
        Inst::VecUn { op: VecUnOp::Not, src, .. } => (true, Some(vec), src),
        _ => (false, None, vec),
    };
    let Inst::VecBin {
        elem: sub_elem,
        op:
            sub_op @ (VecBinOp::CmEq
            | VecBinOp::CmLtS
            | VecBinOp::CmGtS
            | VecBinOp::CmGeS
            | VecBinOp::CmGtU
            | VecBinOp::CmGeU),
        lhs: va,
        rhs: vb,
        ..
    } = *defs.inst(f, bin_val)?
    else {
        return None;
    };
    if sub_elem.is_float() || sub_elem == VecElem::I64 {
        return None;
    }
    let op_a = simd64_operand(f, defs, va)?;
    let op_b = simd64_operand(f, defs, vb)?;
    Some((sub_elem, sub_op, inv, bin_val, un_val, op_a, op_b))
}

fn abs_select(t: &Tree, ty: crate::ir::Ty, cond: Val, tval: Val, fval: Val) -> Option<Split> {
    use Arg::Val as V;
    if ty == crate::ir::Ty::Ptr {
        return None;
    }
    let elem = VecElem::of(ty)?;
    if elem.is_float() || !supports(t.target, VecOp::Un(VecUnOp::Abs), elem) {
        return None;
    }
    let is_neg_of = |cand: Val, x: Val| -> bool {
        matches!(t.w.defs.inst(t.w.f, cand), Some(&Inst::IntUn { ty: nt, op: IntUnOp::Neg, src, .. }) if nt == ty && src == x)
    };
    let is_zero =
        |v: Val| -> bool { matches!(t.w.defs.inst(t.w.f, v), Some(&Inst::Const { ty: kt, val: 0, .. }) if kt == ty) };
    let (op, x) = match *t.w.defs.inst(t.w.f, cond)? {
        Inst::ICmpImm { ty: cty, op, lhs, imm: 0, .. } if cty == ty => (op, lhs),
        Inst::ICmp { ty: cty, op, lhs, rhs, .. } if cty == ty && is_zero(rhs) => (op, lhs),
        Inst::ICmp { ty: cty, op, lhs, rhs, .. } if cty == ty && is_zero(lhs) => {
            let flipped = match op {
                ICmpOp::SLt => ICmpOp::SGt,
                ICmpOp::SLe => ICmpOp::SGe,
                ICmpOp::SGt => ICmpOp::SLt,
                ICmpOp::SGe => ICmpOp::SLe,
                _ => return None,
            };
            (flipped, rhs)
        }
        _ => return None,
    };
    let ok = match op {
        ICmpOp::SLt | ICmpOp::SLe => is_neg_of(tval, x) && fval == x,
        ICmpOp::SGt | ICmpOp::SGe => tval == x && is_neg_of(fval, x),
        _ => false,
    };
    ok.then(|| (Shape::Un(VecUnOp::Abs), elem, vec![(elem, V(x))]))
}

fn min_max_select(t: &Tree, ty: crate::ir::Ty, cond: Val, tval: Val, fval: Val) -> Option<Split> {
    use Arg::{Imm, Val as V};
    use VecBinOp as B;
    if ty == crate::ir::Ty::Ptr {
        return None;
    }
    let elem = VecElem::of(ty)?;
    if elem.is_float() {
        return None;
    }
    let pick = |op: ICmpOp, t_lhs: bool, f_lhs: bool| match (op, t_lhs, f_lhs) {
        (ICmpOp::SLt | ICmpOp::SLe, true, _) | (ICmpOp::SGt | ICmpOp::SGe, _, true) => Some(B::MinS),
        (ICmpOp::SGt | ICmpOp::SGe, true, _) | (ICmpOp::SLt | ICmpOp::SLe, _, true) => Some(B::MaxS),
        (ICmpOp::ULt | ICmpOp::ULe, true, _) | (ICmpOp::UGt | ICmpOp::UGe, _, true) => Some(B::MinU),
        (ICmpOp::UGt | ICmpOp::UGe, true, _) | (ICmpOp::ULt | ICmpOp::ULe, _, true) => Some(B::MaxU),
        _ => None,
    };
    let (vop, a, b) = match *t.w.defs.inst(t.w.f, cond)? {
        Inst::ICmp { ty: cty, op, lhs, rhs, .. } if cty == ty => {
            let vop = pick(op, tval == lhs && fval == rhs, fval == lhs && tval == rhs)?;
            (vop, V(lhs), V(rhs))
        }
        Inst::ICmpImm { ty: cty, op, lhs, imm, .. } if cty == ty => {
            let k = imm & ty.mask_u64();
            let konst = |v: Val| match *t.w.defs.inst(t.w.f, v)? {
                Inst::Const { ty: kt, val, .. } if kt == ty => Some(val & ty.mask_u64()),
                _ => None,
            };
            let vop = pick(op, tval == lhs && konst(fval) == Some(k), fval == lhs && konst(tval) == Some(k))?;
            (vop, V(lhs), Imm(k))
        }
        _ => return None,
    };
    supports(t.target, VecOp::Bin(vop), elem).then(|| (Shape::Bin(vop), elem, vec![(elem, a), (elem, b)]))
}

fn compare(t: &Tree, e: VecElem, op: ICmpOp, a: Arg, b: Arg) -> Option<Split> {
    use VecBinOp as B;
    let (op, swap, not) = match op {
        ICmpOp::Eq => (B::CmEq, false, false),
        ICmpOp::Ne => (B::CmEq, false, true),
        ICmpOp::SGt => (B::CmGtS, false, false),
        ICmpOp::SLt => (B::CmGtS, true, false),
        ICmpOp::SLe => (B::CmGtS, false, true),
        ICmpOp::SGe => (B::CmGtS, true, true),
        ICmpOp::UGt => (B::CmGtU, false, false),
        ICmpOp::ULt => (B::CmGtU, true, false),
        ICmpOp::ULe => (B::CmGtU, false, true),
        ICmpOp::UGe => (B::CmGtU, true, true),
    };
    let (a, b) = if swap { (b, a) } else { (a, b) };
    let ok = supports(t.target, VecOp::Bin(op), e)
        || (op == B::CmGtU && e == VecElem::I64 && supports(t.target, VecOp::Bin(B::CmGtS), VecElem::I64));
    ok.then(|| (Shape::Cmp(op, not), e, vec![(e, a), (e, b)]))
}

fn commutes(s: Shape) -> bool {
    use VecBinOp as B;
    matches!(
        s,
        Shape::Bin(
            B::Add | B::Mul | B::And | B::Or | B::Xor | B::FAdd | B::FMul | B::MinS | B::MaxS | B::MinU | B::MaxU
        ) | Shape::Cmp(B::CmEq, _)
            | Shape::MulAdd(_)
    )
}

/// How to bring lanes into another order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    /// From this byte on, then the bytes before it.
    Turn(u8),
    Reverse,
    /// Which byte goes where.
    Table(u64, u64),
}

impl Order {
    pub fn of(perm: &[u8], elem: VecElem) -> Order {
        let (n, size) = (perm.len(), elem.bits() as usize / 8);
        let full = n * size == 16;
        if full && (0..n).all(|k| perm[k] as usize == (k + perm[0] as usize) % n) {
            return Order::Turn(perm[0] * size as u8);
        }
        if full && (0..n).all(|k| perm[k] as usize == n - 1 - k) {
            return Order::Reverse;
        }
        let (lo, hi) = Order::table(perm, elem);
        Order::Table(lo, hi)
    }

    pub fn table(perm: &[u8], elem: VecElem) -> (u64, u64) {
        let (n, size) = (perm.len(), elem.bits() as usize / 8);
        let mut b = [0u8; 16];
        for (i, b) in b.iter_mut().enumerate() {
            *b = perm[i / size % n] * size as u8 + (i % size) as u8;
        }
        let word = |b: &[u8]| u64::from_le_bytes(b.try_into().expect("eight bytes"));
        (word(&b[..8]), word(&b[8..]))
    }
}

/// `from` lanes to `to` lanes in steps of twice the width.
pub fn steps(from: VecElem, to: VecElem) -> u32 {
    (to.bits() / from.bits()).trailing_zeros()
}

impl<'a> Tree<'a> {
    pub fn new(
        w: &'a View<'a>,
        seg: &'a Segment,
        uses: &'a [u32],
        target: OptTarget,
        pre: Option<(BlockId, &'a DomTree)>,
    ) -> Tree<'a> {
        Tree { w, seg, uses, target, nodes: Vec::new(), owner: vec![NONE; seg.len()], ord_steps: Vec::new(), pre }
    }

    /// Whether `v` is there before the loop.
    pub fn before_loop(&self, v: Val) -> bool {
        self.pre.is_some_and(|(p, dom)| dom.dominates(self.w.defs.block(v), p))
    }

    /// Whether every lane of a `Kind::Gather` is already available before the loop (constants or loop-invariant
    /// values dominated by `pre`), so the gather can be hoisted into `pre` at zero per-iteration cost (`glam` `Mat4`!).
    pub fn gather_before_loop(&self, lanes: &[Arg]) -> bool {
        self.pre.is_some()
            && !lanes.is_empty()
            && lanes.iter().all(|&a| match a {
                Arg::Imm(_) => true,
                Arg::Val(v) => self.before_loop(v),
            })
    }

    pub fn inst(&self, at: u32) -> &'a Inst {
        &self.w.f.blocks[self.seg.block].insts[self.seg.start + at as usize]
    }

    fn split(&self, at: u32) -> Option<Split> {
        split(self, self.inst(at))
    }

    /// The bits of a constant lane.
    pub fn konst(&self, a: Arg) -> Option<u64> {
        match a {
            Arg::Imm(k) => Some(k),
            Arg::Val(v) => match *self.w.defs.inst(self.w.f, v)? {
                Inst::Const { ty, val, .. } => Some(val & ty.mask_u64()),
                _ => None,
            },
        }
    }

    /// Whether the target has all that `shape` takes, for `n` lanes of `elem`.
    fn can(&self, shape: Shape, elem: VecElem, n: usize) -> bool {
        use VecBinOp as B;
        let has = |op, e| supports(self.target, op, e);
        let widen = |mut e: VecElem, signed: bool, to: u32| {
            while e.bits() < to {
                if !has(VecOp::Un(if signed { VecUnOp::ExtLoS } else { VecUnOp::ExtLoU }), e) {
                    return false;
                }
                e = e.widen().expect("narrower");
            }
            true
        };
        // One register each, also for operands with wider lanes.
        let widest = match shape {
            Shape::Narrow(from) | Shape::Widen(from, _) | Shape::ToFloat(from, _) | Shape::ToInt(from, _) => {
                from.bits()
            }
            Shape::FloatNarrow => 64,
            _ => 0,
        };
        let max_bits = match shape {
            Shape::StoreInterleave4 => 512,
            Shape::Reduce(..)
            | Shape::OrderedReduce(..)
            | Shape::BoolCmpReduce { .. }
            | Shape::TupleOut
            | Shape::StoreWide2
            | Shape::StoreInterleave2 => 256,
            _ => 128,
        };
        if n * elem.bits().max(widest) as usize > max_bits {
            return false;
        }
        match shape {
            Shape::Store | Shape::Load => n * elem.bits() as usize == 128 || has(VecOp::Lane, VecElem::F64),
            Shape::StoreWide2 => n * elem.bits() as usize == 256,
            Shape::TupleOut => {
                let bits = n * elem.bits() as usize;
                (bits == 128 || bits == 256) && has(VecOp::Lane, elem)
            }
            Shape::VecPack => n == 2 && elem == VecElem::I64,
            Shape::Simd64Bin(sub_elem, sub_op, inv) => {
                n == 2
                    && elem == VecElem::I64
                    && has(VecOp::Bin(sub_op), sub_elem)
                    && (!inv || has(VecOp::Un(VecUnOp::Not), sub_elem))
            }
            Shape::BoolCmpReduce { is_and, is_eq, .. } => {
                let bits = n * elem.bits() as usize;
                let xor_fast = !elem.is_float() && (is_and == is_eq);
                (bits == 128 || bits == 256)
                    && has(VecOp::AnyTrue, VecElem::I8)
                    && (xor_fast
                        || (has(VecOp::Bin(B::CmEq), elem)
                            && (!elem.is_float() || (is_and != is_eq) || has(VecOp::Un(VecUnOp::Not), VecElem::I8))))
            }
            Shape::StoreInterleave2 => {
                n * elem.bits() as usize == 256
                    && ((has(VecOp::Bin(B::ZipLo), elem) && has(VecOp::Bin(B::ZipHi), elem))
                        || has(VecOp::Tbl, VecElem::I8))
            }
            Shape::StoreInterleave4 => {
                n * elem.bits() as usize == 512
                    && ((has(VecOp::Bin(B::ZipLo), elem) && has(VecOp::Bin(B::ZipHi), elem))
                        || has(VecOp::Tbl, VecElem::I8))
            }
            Shape::LoadStride(stride, field) => {
                (stride == 2 || stride == 4)
                    && field < stride
                    && n * elem.bits() as usize == 128
                    && ((has(VecOp::Bin(B::UnzipEven), elem) && has(VecOp::Bin(B::UnzipOdd), elem))
                        || has(VecOp::Tbl, VecElem::I8))
            }
            Shape::Reduce(op, _) => {
                let bits = n * elem.bits() as usize;
                let red_mm = match op {
                    B::MinS => Some(crate::ir::VecRedOp::MinS),
                    B::MaxS => Some(crate::ir::VecRedOp::MaxS),
                    B::MinU => Some(crate::ir::VecRedOp::MinU),
                    B::MaxU => Some(crate::ir::VecRedOp::MaxU),
                    _ => None,
                };
                let can_combine = has(VecOp::Bin(op), elem)
                    || (op == B::Mul && elem == VecElem::I8 && has(VecOp::Bin(B::Mul), VecElem::I16));
                !elem.is_float()
                    && (bits == 128 || (bits == 256 && can_combine))
                    && has(VecOp::Lane, elem)
                    && (op == VecBinOp::Add && has(VecOp::ReduceAdd, elem)
                        || red_mm.is_some_and(|r| has(VecOp::Reduce(r), elem))
                        || (can_combine && (has(VecOp::Ext, elem) || has(VecOp::Tbl, VecElem::I8)))
                        || has(VecOp::Lane, elem))
            }
            Shape::OrderedReduce(..) => {
                let bits = n * elem.bits() as usize;
                elem.is_float() && (bits == 128 || bits == 256) && has(VecOp::Lane, elem)
            }
            Shape::Bin(B::Mul) if elem == VecElem::I8 => {
                has(VecOp::Bin(B::Mul), VecElem::I8) || has(VecOp::Bin(B::Mul), VecElem::I16)
            }
            Shape::Bin(op) => has(VecOp::Bin(op), elem),
            Shape::Un(op) => has(VecOp::Un(op), elem),
            Shape::RotImm(r) => {
                let bits = elem.bits() as u8;
                !elem.is_float()
                    && r > 0
                    && r < bits
                    && ((r % 8 == 0 && has(VecOp::Tbl, VecElem::I8))
                        || (has(VecOp::Un(VecUnOp::UShrImm(r)), elem)
                            && has(VecOp::Un(VecUnOp::ShlImm(bits - r)), elem)
                            && has(VecOp::Bin(B::Or), elem)))
            }
            Shape::AddSub(_) if elem.is_float() => {
                has(VecOp::Bin(B::FAdd), elem) && (has(VecOp::Const, elem) || has(VecOp::Lane, VecElem::I64))
            }
            Shape::AddSub(_) => {
                has(VecOp::Bin(B::Add), elem) && (has(VecOp::Const, elem) || has(VecOp::Lane, VecElem::I64))
            }
            Shape::MulAdd(_) => has(VecOp::Bin(B::Mul), elem),
            Shape::Cmp(B::CmGtU, _) if elem == VecElem::I64 => {
                has(VecOp::Bin(B::CmGtU), VecElem::I64) || has(VecOp::Bin(B::CmGtS), VecElem::I64)
            }
            Shape::Cmp(B::CmGeS, _) if elem.is_float() => {
                has(VecOp::Bin(B::CmGeS), elem) || (has(VecOp::Bin(B::CmGtS), elem) && has(VecOp::Bin(B::CmEq), elem))
            }
            Shape::Cmp(op, _) => has(VecOp::Bin(op), elem),
            Shape::MaskBin(op) => matches!(op, B::And | B::Or | B::Xor) && has(VecOp::Bin(op), VecElem::I8),
            Shape::MaskNot => has(VecOp::Un(VecUnOp::Not), VecElem::I8),
            Shape::MaskWiden(from) => {
                from.bits() < elem.bits() && (widen(from, true, elem.bits()) || has(VecOp::Tbl, VecElem::I8))
            }
            Shape::MaskNonZero => {
                elem == VecElem::I8
                    && has(VecOp::Bin(B::CmEq), VecElem::I8)
                    && has(VecOp::Un(VecUnOp::Not), VecElem::I8)
            }
            Shape::Select => true,
            Shape::Widen(from, signed) => widen(from, signed, elem.bits()),
            Shape::Narrow(from) => {
                let mut e = elem;
                while e.bits() < from.bits() {
                    if !has(VecOp::Bin(B::UnzipEven), e) && !has(VecOp::Tbl, VecElem::I8) {
                        return false;
                    }
                    e = e.widen().expect("narrower");
                }
                true
            }
            Shape::FloatWiden => has(VecOp::Un(VecUnOp::FExtLo), VecElem::F32),
            Shape::FloatNarrow => has(VecOp::Bin(B::FNarrow), VecElem::F64),
            Shape::Bits(_) => true,
            Shape::ToFloat(from, signed) => {
                let op = if signed { VecUnOp::IntToFltS } else { VecUnOp::IntToFltU };
                widen(from, signed, elem.bits()) && has(VecOp::Un(op), elem.to_int())
            }
            Shape::ToInt(from, signed) => {
                has(VecOp::Un(if signed { VecUnOp::FltToIntS } else { VecUnOp::FltToIntU }), from)
            }
        }
    }

    /// The tree for the stores `members`, which write neighbouring places in this order. `None` if the vector store
    /// itself is not possible.
    pub fn grow(&mut self, members: Vec<u32>) -> Option<()> {
        let vals: Option<Vec<Arg>> = members.iter().map(|&m| Some(self.split(m)?.2[0].1)).collect();
        let elem = self.split(members[0])?.1;
        let n = self.bundle(Shape::Store, elem, Vec::new(), members)?;
        let v = self.value(vals?, elem, 0);
        self.nodes[n].args.push(v);
        Some(())
    }

    /// The tree for `2 * one` contiguous stores (`32B` = `2x V128`, e.g. `4x f64` / `4x i64`), sharing splats & consts.
    pub fn grow_wide2(&mut self, members: Vec<u32>) -> Option<()> {
        let elem = self.split(members[0])?.1;
        let one = 128 / elem.bits() as usize;
        if members.len() != 2 * one {
            return None;
        }
        let mut lo = Vec::with_capacity(one);
        let mut hi = Vec::with_capacity(one);
        for (k, &m) in members.iter().enumerate() {
            let val = self.split(m)?.2[0].1;
            if k < one {
                lo.push(val);
            } else {
                hi.push(val);
            }
        }
        let n = self.bundle(Shape::StoreWide2, elem, Vec::new(), members)?;
        let v0 = self.value(lo, elem, 0);
        let v1 = self.value(hi, elem, 0);
        if matches!(self.nodes[v0].kind, Kind::Gather) || matches!(self.nodes[v1].kind, Kind::Gather) {
            self.cut(n);
            return None;
        }
        self.nodes[n].args.push(v0);
        self.nodes[n].args.push(v1);
        Some(())
    }

    /// The tree for `2 * one` contiguous stores (32B) split into even/odd AoS lanes (`ZipLo`/`ZipHi`).
    pub fn grow_interleave2(&mut self, members: Vec<u32>) -> Option<()> {
        let elem = self.split(members[0])?.1;
        let one = 128 / elem.bits() as usize;
        if members.len() != 2 * one {
            return None;
        }
        let mut even = Vec::with_capacity(one);
        let mut odd = Vec::with_capacity(one);
        for (k, &m) in members.iter().enumerate() {
            let val = self.split(m)?.2[0].1;
            if k % 2 == 0 {
                even.push(val);
            } else {
                odd.push(val);
            }
        }
        let n = self.bundle(Shape::StoreInterleave2, elem, Vec::new(), members)?;
        let ve = self.value(even, elem, 0);
        let vo = self.value(odd, elem, 0);
        if matches!(self.nodes[ve].kind, Kind::Gather) && matches!(self.nodes[vo].kind, Kind::Gather) {
            self.cut(n);
            return None;
        }
        self.nodes[n].args.push(ve);
        self.nodes[n].args.push(vo);
        Some(())
    }

    /// The tree for `4 * one` contiguous stores (64B) split into 4 AoS channels (`x, y, z, w`) via 2-stage 4x4 `ZipLo`/`ZipHi`.
    pub fn grow_interleave4(&mut self, members: Vec<u32>) -> Option<()> {
        let elem = self.split(members[0])?.1;
        let one = 128 / elem.bits() as usize;
        if members.len() != 4 * one {
            return None;
        }
        let mut ch =
            [Vec::with_capacity(one), Vec::with_capacity(one), Vec::with_capacity(one), Vec::with_capacity(one)];
        for (k, &m) in members.iter().enumerate() {
            ch[k & 3].push(self.split(m)?.2[0].1);
        }
        let n = self.bundle(Shape::StoreInterleave4, elem, Vec::new(), members)?;
        let mut nodes = Vec::with_capacity(4);
        let mut gathers = 0usize;
        for lanes in ch {
            let v = self.value(lanes, elem, 0);
            if matches!(self.nodes[v].kind, Kind::Gather) {
                gathers += 1;
            }
            nodes.push(v);
        }
        if gathers >= 3 {
            self.cut(n);
            return None;
        }
        self.nodes[n].args.extend(nodes);
        Some(())
    }

    /// The tree for a horizontal integer reduction (`members[0]` is the root instruction; `members` are all internal
    /// reduction instructions; `leaves` are `128 / elem.bits()` (`1x V128`) or `256 / elem.bits()` (`2x V128`) leaves).
    pub fn grow_reduce(&mut self, op: VecBinOp, elem: VecElem, members: Vec<u32>, leaves: Vec<Arg>) -> Option<()> {
        let one = 128 / elem.bits() as usize;
        if leaves.len() != one && leaves.len() != 2 * one {
            return None;
        }
        let n = self.bundle(Shape::Reduce(op, leaves.len() as u8), elem, Vec::new(), members)?;
        if leaves.len() == one {
            let v = self.value(leaves, elem, 0);
            // Only worthwhile if the leaves actually form a real vector bundle (not a pure scalar gather).
            if matches!(self.nodes[v].kind, Kind::Gather) {
                return None;
            }
            self.nodes[n].args.push(v);
        } else {
            let hi = leaves[one..].to_vec();
            let lo = leaves[..one].to_vec();
            let v0 = self.value(lo, elem, 0);
            let v1 = self.value(hi, elem, 0);
            if matches!(self.nodes[v0].kind, Kind::Gather) || matches!(self.nodes[v1].kind, Kind::Gather) {
                return None;
            }
            self.nodes[n].args.push(v0);
            self.nodes[n].args.push(v1);
        }
        Some(())
    }

    /// The tree for a bit-exact IEEE-754 ordered horizontal floating-point reduction (`members[0]` is the root).
    pub fn grow_ordered_reduce(
        &mut self,
        op: OrdOp,
        elem: VecElem,
        members: Vec<u32>,
        leaves: Vec<Arg>,
        steps: Vec<(OrdArg, OrdArg)>,
    ) -> Option<()> {
        let one = 128 / elem.bits() as usize;
        if leaves.len() != one && leaves.len() != 2 * one {
            return None;
        }
        let n = self.bundle(Shape::OrderedReduce(op, leaves.len() as u8), elem, Vec::new(), members)?;
        if leaves.len() == one {
            let v = self.value(leaves, elem, 0);
            if matches!(self.nodes[v].kind, Kind::Gather) {
                self.cut(n);
                return None;
            }
            self.nodes[n].args.push(v);
        } else {
            let v0 = self.value(leaves[..one].to_vec(), elem, 0);
            let v1 = self.value(leaves[one..].to_vec(), elem, 0);
            if matches!(self.nodes[v0].kind, Kind::Gather) || matches!(self.nodes[v1].kind, Kind::Gather) {
                self.cut(n);
                return None;
            }
            self.nodes[n].args.push(v0);
            self.nodes[n].args.push(v1);
        }
        self.ord_steps = steps;
        Some(())
    }

    /// The tree for a horizontal boolean equality/inequality chain (`(a0 == b0) & (a1 == b1) & ...` or `!=` `|`)
    /// over `1x` or `2x V128` comparisons of `elem` into one `Ty::I8` result (`members[0]`).
    pub fn grow_bool_cmp_reduce(
        &mut self,
        is_and: bool,
        is_eq: bool,
        elem: VecElem,
        members: Vec<u32>,
        lhs: Vec<Arg>,
        rhs: Vec<Arg>,
    ) -> Option<()> {
        let one = 128 / elem.bits() as usize;
        if lhs.len() != rhs.len() || (lhs.len() != one && lhs.len() != 2 * one) {
            return None;
        }
        let shape = Shape::BoolCmpReduce { is_and, is_eq, lanes: lhs.len() as u8 };
        let n = self.bundle(shape, elem, Vec::new(), members)?;
        if lhs.len() == one {
            let va = self.value(lhs, elem, 0);
            let vb = self.value(rhs, elem, 0);
            if matches!(self.nodes[va].kind, Kind::Gather) && matches!(self.nodes[vb].kind, Kind::Gather) {
                self.cut(n);
                return None;
            }
            self.nodes[n].args.push(va);
            self.nodes[n].args.push(vb);
        } else {
            let va0 = self.value(lhs[..one].to_vec(), elem, 0);
            let vb0 = self.value(rhs[..one].to_vec(), elem, 0);
            let va1 = self.value(lhs[one..].to_vec(), elem, 0);
            let vb1 = self.value(rhs[one..].to_vec(), elem, 0);
            if (matches!(self.nodes[va0].kind, Kind::Gather) && matches!(self.nodes[vb0].kind, Kind::Gather))
                || (matches!(self.nodes[va1].kind, Kind::Gather) && matches!(self.nodes[vb1].kind, Kind::Gather))
            {
                self.cut(n);
                return None;
            }
            self.nodes[n].args.extend([va0, vb0, va1, vb1]);
        }
        Some(())
    }

    /// Virtual zero-store root for `1x` or `2x V128` multi-register `Ret` or sibling `Phi` backedge tuples.
    pub fn grow_tuple_out(&mut self, elem: VecElem, lanes: Vec<Arg>) -> Option<()> {
        let one = 128 / elem.bits() as usize;
        if lanes.len() != one && lanes.len() != 2 * one {
            return None;
        }
        if !self.can(Shape::TupleOut, elem, lanes.len()) {
            return None;
        }
        let n = self.nodes.len();
        self.nodes.push(Node {
            kind: Kind::Bundle(Shape::TupleOut),
            elem,
            lanes: Vec::new(),
            members: Vec::new(),
            args: Vec::new(),
        });
        if lanes.len() == one {
            let v = self.value(lanes, elem, 0);
            if !matches!(self.nodes[v].kind, Kind::Bundle(_)) {
                self.cut(n);
                return None;
            }
            self.nodes[n].args.push(v);
        } else {
            let v0 = self.value(lanes[..one].to_vec(), elem, 0);
            let v1 = self.value(lanes[one..].to_vec(), elem, 0);
            if !matches!(self.nodes[v0].kind, Kind::Bundle(_)) || !matches!(self.nodes[v1].kind, Kind::Bundle(_)) {
                self.cut(n);
                return None;
            }
            self.nodes[n].args.extend([v0, v1]);
        }
        Some(())
    }

    /// Root for a 2x`I64` -> `V128` vector build (`VecInsert(VecSplat(I64, lo), 1, hi)`), replacing the build
    /// directly with the packed `V128` when `[lo, hi]` forms a profitable vector tree (never a `Gather`/`Splat`).
    pub fn grow_vec_pack(&mut self, members: Vec<u32>, lanes: Vec<Arg>) -> Option<()> {
        if lanes.len() != 2 {
            return None;
        }
        let n = self.bundle(Shape::VecPack, VecElem::I64, Vec::new(), members)?;
        let v = self.value(lanes, VecElem::I64, 0);
        if matches!(self.nodes[v].kind, Kind::Gather | Kind::Splat(_)) {
            self.cut(n);
            return None;
        }
        self.nodes[n].args.push(v);
        Some(())
    }

    /// Adds a bundle, unless its instructions cannot be done at one time.
    fn bundle(&mut self, shape: Shape, elem: VecElem, lanes: Vec<Arg>, members: Vec<u32>) -> Option<usize> {
        let n = self.nodes.len();
        let lane_cnt = match shape {
            Shape::Reduce(_, l) | Shape::OrderedReduce(_, l) | Shape::BoolCmpReduce { lanes: l, .. } => l as usize,
            Shape::VecPack => 2,
            _ if !lanes.is_empty() => lanes.len(),
            _ => members.len(),
        };
        if n == MAX_NODES || !self.can(shape, elem, lane_cnt) || members.iter().any(|&m| self.owner[m as usize] != NONE)
        {
            return None;
        }
        members.iter().for_each(|&m| self.owner[m as usize] = n as u32);
        self.nodes.push(Node { kind: Kind::Bundle(shape), elem, lanes, members, args: Vec::new() });
        if self.needs_itself(n) {
            self.cut(n);
            return None;
        }
        Some(n)
    }

    /// Forgets the nodes from `n` on.
    fn cut(&mut self, n: usize) {
        for x in self.nodes.drain(n..) {
            x.members.iter().for_each(|&m| self.owner[m as usize] = NONE);
        }
    }

    /// Whether an instruction of bundle `n` must come after another one of it, also by way of other bundles.
    fn needs_itself(&self, n: usize) -> bool {
        let mut seen = vec![false; self.seg.len()];
        let mut todo: Vec<u32> = Vec::new();
        let has_internal = matches!(
            self.nodes[n].kind,
            Kind::Bundle(
                Shape::Reduce(..)
                    | Shape::OrderedReduce(..)
                    | Shape::BoolCmpReduce { .. }
                    | Shape::VecPack
                    | Shape::Simd64Bin(..)
                    | Shape::Bin(
                        VecBinOp::MinS
                            | VecBinOp::MaxS
                            | VecBinOp::MinU
                            | VecBinOp::MaxU
                            | VecBinOp::FMin
                            | VecBinOp::FMax
                    )
                    | Shape::Un(VecUnOp::Abs)
            )
        );
        for &m in &self.nodes[n].members {
            for &b in self.seg.before(m) {
                // Internal edges inside a reduction or fused Select(ICmp) bundle are expected; only an external path back is a cycle.
                if !has_internal || self.owner[b as usize] != n as u32 {
                    todo.push(b);
                }
            }
        }
        while let Some(i) = todo.pop() {
            if std::mem::replace(&mut seen[i as usize], true) {
                continue;
            }
            match self.owner[i as usize] {
                NONE => todo.extend(self.seg.before(i)),
                o if o as usize == n => return true,
                o => {
                    for &m in &self.nodes[o as usize].members {
                        seen[m as usize] = true;
                        todo.extend(self.seg.before(m));
                    }
                }
            }
        }
        false
    }

    /// The node for a vector with these lanes.
    fn value(&mut self, lanes: Vec<Arg>, elem: VecElem, depth: u32) -> usize {
        if let Some(n) = self.nodes.iter().position(|n| n.lanes == lanes && n.elem.bits() == elem.bits()) {
            return n;
        }
        let plain = |kind| Node { kind, elem, lanes: lanes.clone(), members: Vec::new(), args: Vec::new() };
        let same = lanes.iter().all(|&a| self.konst(a) == self.konst(lanes[0]));
        let can_const =
            same || supports(self.target, VecOp::Const, elem) || supports(self.target, VecOp::Lane, VecElem::I64);
        if lanes.iter().all(|&a| self.konst(a).is_some()) && can_const {
            self.nodes.push(plain(Kind::Const));
            return self.nodes.len() - 1;
        }
        if let (Arg::Val(v), true) = (lanes[0], lanes.iter().all(|&a| a == lanes[0])) {
            self.nodes.push(plain(Kind::Splat(v)));
            return self.nodes.len() - 1;
        }
        if let Some(v) = self.whole(&lanes, elem) {
            self.nodes.push(plain(Kind::Whole(v)));
            return self.nodes.len() - 1;
        }
        if let Some((n, perm)) = self.reordered(&lanes, elem) {
            self.nodes.push(Node { args: vec![n], ..plain(Kind::Perm(perm)) });
            return self.nodes.len() - 1;
        }
        let gather = plain(Kind::Gather);
        if let Some(n) = (depth < MAX_DEPTH).then(|| self.operation(lanes, depth)).flatten() {
            return n;
        }
        self.nodes.push(gather);
        self.nodes.len() - 1
    }

    /// The vector that has `lanes` as its first lanes.
    fn whole(&self, lanes: &[Arg], elem: VecElem) -> Option<Val> {
        let mut of = None;
        for (k, a) in lanes.iter().enumerate() {
            let Arg::Val(v) = *a else { return None };
            match *self.w.defs.inst(self.w.f, v)? {
                Inst::VecExtract { elem: e, vec, lane, .. }
                    if e.bits() == elem.bits() && lane as usize == k && of.is_none_or(|o| o == vec) =>
                {
                    of = Some(vec);
                }
                _ => return None,
            }
        }
        of
    }

    /// A node with the same lanes in another order, if the target can bring them into this one.
    fn reordered(&self, lanes: &[Arg], elem: VecElem) -> Option<(usize, [u8; 16])> {
        let has = supports(self.target, VecOp::Tbl, VecElem::I8);
        let Arg::Val(first) = lanes[0] else { return None };
        let from = self.seg.find(self.w.defs, first)?;
        let n = self.owner[from as usize] as usize;
        let node = self.nodes.get(n)?;
        if !has || node.lanes.len() != lanes.len() || node.elem.bits() != elem.bits() {
            return None;
        }
        let mut perm = [0; 16];
        for (k, a) in lanes.iter().enumerate() {
            perm[k] = node.lanes.iter().position(|x| x == a)? as u8;
        }
        Some((n, perm))
    }

    /// One vector operation for all lanes.
    fn operation(&mut self, lanes: Vec<Arg>, depth: u32) -> Option<usize> {
        let mut lane_insts = Vec::with_capacity(lanes.len());
        let mut members = Vec::with_capacity(lanes.len());
        let mut has_dup = false;
        for a in &lanes {
            let Arg::Val(v) = *a else { return None };
            let m = self.seg.find(self.w.defs, v)?;
            if self.owner[m as usize] != NONE {
                return None;
            }
            lane_insts.push(m);
            if members.contains(&m) {
                has_dup = true;
            } else {
                members.push(m);
            }
        }
        let parts: Option<Vec<_>> = lane_insts.iter().map(|&m| self.split(m)).collect();
        let parts = parts?;
        let (mut shape, elem) = (parts[0].0, parts[0].1);
        if shape == Shape::Load {
            if has_dup {
                return None;
            }
            return self.load(lanes, elem, members, &parts);
        }
        if let Shape::Simd64Bin(sub_elem, sub_op, inv) = shape {
            if has_dup {
                return None;
            }
            return self.simd64_bin(lanes, sub_elem, sub_op, inv, members, &parts, depth);
        }
        if parts.iter().any(|p| p.0 != shape || p.1 != elem) {
            shape = mixed(&parts)?;
        }
        if matches!(
            shape,
            Shape::Store
                | Shape::StoreWide2
                | Shape::StoreInterleave2
                | Shape::StoreInterleave4
                | Shape::Reduce(..)
                | Shape::VecPack
                | Shape::Simd64Bin(..)
                | Shape::Cmp(..)
                | Shape::MaskBin(..)
                | Shape::MaskNot
                | Shape::MaskWiden(_)
                | Shape::MaskNonZero
        ) {
            return None;
        }
        if has_dup && matches!(shape, Shape::LoadStride(..)) {
            return None;
        }
        let start = self.nodes.len();
        let mut args: Vec<Vec<(VecElem, Arg)>> = parts.into_iter().map(|p| p.2).collect();
        // When `Select(ICmp)` fuses into `Min`/`Max` or `Abs`, absorb any single-use companion `ICmp`/`ICmpImm`
        // (and `IntUn::Neg` for `Abs`) in `seg` so they disappear cleanly with zero phantom scalar extracts.
        if matches!(
            shape,
            Shape::Bin(
                VecBinOp::MinS | VecBinOp::MaxS | VecBinOp::MinU | VecBinOp::MaxU | VecBinOp::FMin | VecBinOp::FMax
            )
        ) {
            let n_lanes = members.len();
            for k in 0..n_lanes {
                if let Inst::Select { cond, .. } = *self.inst(members[k])
                    && self.uses[cond.index()] == 1
                    && let Some(cj) = self.seg.find(self.w.defs, cond)
                    && !members.contains(&cj)
                    && self.owner[cj as usize] == NONE
                {
                    members.push(cj);
                }
            }
        } else if shape == Shape::Un(VecUnOp::Abs) {
            let n_lanes = members.len();
            for k in 0..n_lanes {
                if let Inst::Select { cond, tval, fval, .. } = *self.inst(members[k]) {
                    if self.uses[cond.index()] == 1
                        && let Some(cj) = self.seg.find(self.w.defs, cond)
                        && !members.contains(&cj)
                        && self.owner[cj as usize] == NONE
                    {
                        members.push(cj);
                    }
                    for cand in [tval, fval] {
                        if self.uses[cand.index()] == 1
                            && let Some(nj) = self.seg.find(self.w.defs, cand)
                            && matches!(self.inst(nj), Inst::IntUn { op: IntUnOp::Neg, .. })
                            && !members.contains(&nj)
                            && self.owner[nj as usize] == NONE
                        {
                            members.push(nj);
                        }
                    }
                }
            }
        }
        let n = self.bundle(shape, elem, lanes, members)?;
        self.arrange(shape, &mut args);
        for k in 0..args[0].len() {
            let e = args[0][k].0;
            let column: Vec<Arg> = args.iter().map(|a| a[k].1).collect();
            let arg = if shape == Shape::Select && k == 0 {
                match self.condition(column, elem, depth + 1) {
                    Some(a) => a,
                    None => {
                        self.cut(start);
                        return None;
                    }
                }
            } else {
                self.value(column, e, depth + 1)
            };
            self.nodes[n].args.push(arg);
        }
        Some(n)
    }

    /// The comparisons or boolean mask trees that decide between lanes as wide as those of `elem`.
    fn condition(&mut self, lanes: Vec<Arg>, elem: VecElem, depth: u32) -> Option<usize> {
        if depth >= MAX_DEPTH {
            return None;
        }
        let mut members = Vec::with_capacity(lanes.len());
        let mut single_use = true;
        for a in &lanes {
            let Arg::Val(v) = *a else {
                single_use = false;
                break;
            };
            // (The scalar result is 0 or 1, that of the vector all ones: nobody else may read it.)
            if self.uses[v.index()] != 1 {
                single_use = false;
                break;
            }
            let Some(m) = self.seg.find(self.w.defs, v) else {
                single_use = false;
                break;
            };
            if members.contains(&m) || self.owner[m as usize] != NONE {
                single_use = false;
                break;
            }
            members.push(m);
        }
        if single_use {
            // Compound boolean `And` / `Or` / `Xor` over condition sub-trees.
            if let Inst::IntBin {
                ty: crate::ir::Ty::I8, op: op0 @ (IntBinOp::And | IntBinOp::Or | IntBinOp::Xor), ..
            } = *self.inst(members[0])
                && members
                    .iter()
                    .all(|&m| matches!(*self.inst(m), Inst::IntBin { ty: crate::ir::Ty::I8, op, .. } if op == op0))
            {
                let vop = match op0 {
                    IntBinOp::And => VecBinOp::And,
                    IntBinOp::Or => VecBinOp::Or,
                    _ => VecBinOp::Xor,
                };
                let (lhs_col, rhs_col): (Vec<Arg>, Vec<Arg>) = members
                    .iter()
                    .map(|&m| match *self.inst(m) {
                        Inst::IntBin { lhs, rhs, .. } => (Arg::Val(lhs), Arg::Val(rhs)),
                        _ => unreachable!(),
                    })
                    .unzip();
                let start = self.nodes.len();
                let n = self.bundle(Shape::MaskBin(vop), elem, lanes.clone(), members)?;
                let (Some(a), Some(b)) =
                    (self.condition(lhs_col, elem, depth + 1), self.condition(rhs_col, elem, depth + 1))
                else {
                    self.cut(start);
                    return None;
                };
                self.nodes[n].args.extend([a, b]);
                return Some(n);
            }
            // Boolean negation `Xor(c, 1)` over a condition sub-tree.
            if members.iter().all(|&m| {
                matches!(*self.inst(m), Inst::IntBinImm { ty: crate::ir::Ty::I8, op: IntBinOp::Xor, imm, .. } if (imm & 1) == 1)
            }) {
                let lhs_col: Vec<Arg> = members
                    .iter()
                    .map(|&m| match *self.inst(m) {
                        Inst::IntBinImm { lhs, .. } => Arg::Val(lhs),
                        _ => unreachable!(),
                    })
                    .collect();
                let start = self.nodes.len();
                let n = self.bundle(Shape::MaskNot, elem, lanes.clone(), members)?;
                let Some(a) = self.condition(lhs_col, elem, depth + 1) else {
                    self.cut(start);
                    return None;
                };
                self.nodes[n].args.push(a);
                return Some(n);
            }
            // Direct `ICmp` / `ICmpImm` / `FCmp` (same width OR narrower width widened via `MaskWiden`).
            if let Some(parts) = members.iter().map(|&m| self.split(m)).collect::<Option<Vec<_>>>() {
                let (shape, e) = (parts[0].0, parts[0].1);
                if matches!(shape, Shape::Cmp(..))
                    && parts.iter().all(|p| p.0 == shape && p.1 == e)
                    && (e.bits() == elem.bits()
                        || (e.bits() < elem.bits() && self.can(Shape::MaskWiden(e), elem, lanes.len())))
                {
                    let mut args: Vec<Vec<(VecElem, Arg)>> = parts.into_iter().map(|p| p.2).collect();
                    let start = self.nodes.len();
                    let n = self.bundle(shape, e, lanes, members)?;
                    self.arrange(shape, &mut args);
                    for k in 0..2 {
                        let column: Vec<Arg> = args.iter().map(|a| a[k].1).collect();
                        let a = self.value(column, e, depth + 1);
                        self.nodes[n].args.push(a);
                    }
                    if e.bits() == elem.bits() {
                        return Some(n);
                    }
                    if self.nodes.len() == MAX_NODES {
                        self.cut(start);
                        return None;
                    }
                    self.nodes.push(Node {
                        kind: Kind::Bundle(Shape::MaskWiden(e)),
                        elem,
                        lanes: Vec::new(),
                        members: Vec::new(),
                        args: vec![n],
                    });
                    return Some(self.nodes.len() - 1);
                }
            }
        }
        // Bare `I8` boolean vector (e.g. `flags: &[bool]` contiguous load OR uniform scalar `cond: I8` selecting
        // across all lanes, e.g. `glam` `Vec3A::normalize_or_zero`!) converted via `MaskNonZero` (+ `MaskWiden`).
        let all_i8 = lanes.iter().all(|a| matches!(*a, Arg::Val(v) if self.w.f.val_ty(v) == crate::ir::Ty::I8));
        if all_i8
            && lanes.len() >= 2
            && lanes.iter().all(|a| *a == lanes[0])
            && let Arg::Val(cond) = lanes[0]
            && self.nodes.len() + 2 <= MAX_NODES
        {
            let v = self.nodes.len();
            self.nodes.push(Node {
                kind: Kind::Splat(cond),
                elem: VecElem::I8,
                lanes,
                members: Vec::new(),
                args: Vec::new(),
            });
            self.nodes.push(Node {
                kind: Kind::Bundle(Shape::MaskNonZero),
                elem: VecElem::I8,
                lanes: Vec::new(),
                members: Vec::new(),
                args: vec![v],
            });
            return Some(self.nodes.len() - 1);
        }
        if all_i8
            && self.can(Shape::MaskNonZero, VecElem::I8, lanes.len())
            && (elem.bits() == 8 || self.can(Shape::MaskWiden(VecElem::I8), elem, lanes.len()))
        {
            let start = self.nodes.len();
            let v = self.value(lanes, VecElem::I8, depth + 1);
            if matches!(self.nodes[v].kind, Kind::Gather | Kind::Const | Kind::Splat(_))
                || self.nodes.len() + 2 > MAX_NODES
            {
                self.cut(start);
                return None;
            }
            let nz = self.nodes.len();
            self.nodes.push(Node {
                kind: Kind::Bundle(Shape::MaskNonZero),
                elem: VecElem::I8,
                lanes: Vec::new(),
                members: Vec::new(),
                args: vec![v],
            });
            if elem.bits() == 8 {
                return Some(nz);
            }
            self.nodes.push(Node {
                kind: Kind::Bundle(Shape::MaskWiden(VecElem::I8)),
                elem,
                lanes: Vec::new(),
                members: Vec::new(),
                args: vec![nz],
            });
            return Some(self.nodes.len() - 1);
        }
        None
    }

    /// Loads of neighbouring places, in any order.
    #[allow(clippy::type_complexity)]
    fn load(
        &mut self,
        lanes: Vec<Arg>,
        elem: VecElem,
        members: Vec<u32>,
        parts: &[(Shape, VecElem, Vec<(VecElem, Arg)>)],
    ) -> Option<usize> {
        if parts.iter().any(|p| p.0 != Shape::Load || p.1.bits() != elem.bits()) {
            return None;
        }
        let first = self.seg.access(members[0])?.place;
        let mut at = Vec::with_capacity(members.len());
        for (k, &m) in members.iter().enumerate() {
            let p = self.seg.access(m)?.place;
            (p.slot == first.slot).then_some(())?;
            at.push((p.lin.sub(&first.lin)?.sconst()?, k));
        }
        at.sort_unstable();
        let size = elem.bits() as i64 / 8;
        let shape = if at.windows(2).all(|w| w[1].0 == w[0].0.wrapping_add(size)) {
            Shape::Load
        } else if lanes.len() as i64 * size == 16
            && let Some(stride) =
                [2u8, 4].into_iter().find(|&s| at.windows(2).all(|w| w[1].0 == w[0].0.wrapping_add(s as i64 * size)))
        {
            // Stride-2 or stride-4 AoS deinterleave: only legal when the full `stride * 16`-byte window is provably
            // in-bounds (either inside the stack slot or bracketed by existing accesses to the same base in `seg`).
            let span = stride as i64 * 16;
            let base_slot = first.slot.map(|s| &self.w.f.slots[s as usize]);
            let mut cov_lo = at[0].0;
            let mut cov_hi = at.last().unwrap().0 + size;
            for a in &self.seg.accesses {
                if a.place.slot == first.slot
                    && let Some(d) = a.place.lin.sub(&first.lin).and_then(|x| x.sconst())
                {
                    cov_lo = cov_lo.min(d);
                    cov_hi = cov_hi.max(d + a.size as i64);
                }
            }
            let in_bounds = |lo: i64, hi: i64| -> bool {
                if lo >= cov_lo && hi <= cov_hi {
                    return true;
                }
                if let Some(sl) = base_slot
                    && let Some(c) = first.lin.sconst()
                    && let Some(s_lo) = c.checked_add(lo)
                    && let Some(s_hi) = c.checked_add(hi)
                {
                    return s_lo >= 0 && (s_hi as u64) <= sl.size as u64;
                }
                false
            };
            let off_ok = |field: u8| -> bool {
                let m0 = members[at[0].1];
                let o0 = match *self.inst(m0) {
                    Inst::Load { off, .. } => off,
                    Inst::SlotLoad { off, .. } => off as i32,
                    _ => 0,
                };
                o0.checked_sub(field as i32 * size as i32)
                    .and_then(|b| b.checked_add((stride as i32 - 1) * 16))
                    .is_some()
            };
            // Prefer the `field` aligning `base_lo` to `cov_lo` (modulo `stride * size`) so sibling `.x/.y/.z/.w`
            // bundles share identical `VecLoad` offsets for GVN CSE!
            let pref = ((at[0].0 - cov_lo).rem_euclid(stride as i64 * size) / size) as u8;
            let field = std::iter::once(pref).chain((0..stride).filter(|&f| f != pref)).find(|&f| {
                let lo = at[0].0 - f as i64 * size;
                in_bounds(lo, lo + span) && off_ok(f)
            })?;
            Shape::LoadStride(stride, field)
        } else {
            return None;
        };
        if at.iter().enumerate().all(|(i, x)| x.1 == i) {
            return self.bundle(shape, elem, lanes, members);
        }
        let sorted: Vec<Arg> = at.iter().map(|&(_, k)| lanes[k]).collect();
        let start = self.nodes.len();
        self.bundle(shape, elem, sorted, at.iter().map(|&(_, k)| members[k]).collect())?;
        let Some((n, perm)) = self.reordered(&lanes, elem) else {
            self.cut(start);
            return None;
        };
        self.nodes.push(Node { kind: Kind::Perm(perm), elem, lanes, members: Vec::new(), args: vec![n] });
        Some(self.nodes.len() - 1)
    }

    /// Packs two 64-bit `OP_SIMD64` comparison sequences (`VecExtract(I64, 0, [VecUn(Not)?] VecBin(sub_elem, sub_op))`)
    /// directly into one native 128-bit `VecBin(sub_elem, sub_op)` (+ `VecUn(Not)` when `inv`), eliminating all
    /// `dup.2d` / `mov.d` GPR↔NEON domain crossings on `memchr`, `bstr`, `base64-simd`, and `uuid-simd`.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn simd64_bin(
        &mut self,
        lanes: Vec<Arg>,
        sub_elem: VecElem,
        sub_op: VecBinOp,
        inv: bool,
        mut members: Vec<u32>,
        parts: &[(Shape, VecElem, Vec<(VecElem, Arg)>)],
        depth: u32,
    ) -> Option<usize> {
        let shape = Shape::Simd64Bin(sub_elem, sub_op, inv);
        if lanes.len() != 2 || parts.iter().any(|p| p.0 != shape) {
            return None;
        }
        let mut info = Vec::with_capacity(2);
        for &m in &members {
            let Inst::VecExtract { vec, .. } = *self.inst(m) else { return None };
            let (_, _, _, bin_val, un_val, op_a, op_b) = match_simd64_lane(self.w.f, self.w.defs, vec)?;
            info.push((bin_val, un_val, op_a, op_b));
        }
        let (bin0, un0, a0, b0) = info[0];
        let (bin1, un1, mut a1, mut b1) = info[1];
        // For commutative `CmEq`, align `DupVec` with `DupVec` or higher `alike` score across lanes.
        if sub_op == VecBinOp::CmEq {
            let score = |x: Simd64Operand, y: Simd64Operand| -> i32 {
                match (x, y) {
                    (Simd64Operand::DupVec(u), Simd64Operand::DupVec(v)) if u == v => 20,
                    (Simd64Operand::Splat64(_, u), Simd64Operand::Splat64(_, v)) => {
                        self.alike(Arg::Val(u), Arg::Val(v), 2)
                    }
                    (Simd64Operand::Const64(_), Simd64Operand::Const64(_)) => 4,
                    _ => -10,
                }
            };
            if score(a0, b1) + score(b0, a1) > score(a0, a1) + score(b0, b1) {
                std::mem::swap(&mut a1, &mut b1);
            }
        }
        // Absorb single-use internal `VecUn(Not)` and `VecBin` (and single-use `VecSplat(I64)`) in `seg`.
        let mut absorb = |v: Val| {
            if self.uses[v.index()] == 1
                && let Some(idx) = self.seg.find(self.w.defs, v)
                && !members.contains(&idx)
                && self.owner[idx as usize] == NONE
            {
                members.push(idx);
            }
        };
        for (bin_val, un_val, op_a, op_b) in [(bin0, un0, a0, b0), (bin1, un1, a1, b1)] {
            if let Some(u) = un_val {
                absorb(u);
            }
            absorb(bin_val);
            if let Simd64Operand::Splat64(sv, _) = op_a {
                absorb(sv);
            }
            if let Simd64Operand::Splat64(sv, _) = op_b {
                absorb(sv);
            }
        }
        let start = self.nodes.len();
        let n = self.bundle(shape, VecElem::I64, lanes, members)?;
        for (x, y) in [(a0, a1), (b0, b1)] {
            let arg_node = match (x, y) {
                (Simd64Operand::DupVec(u), Simd64Operand::DupVec(v)) if u == v => {
                    if let Some(existing) = self.nodes.iter().position(|nd| nd.kind == Kind::Whole(u)) {
                        existing
                    } else if self.nodes.len() < MAX_NODES {
                        self.nodes.push(Node {
                            kind: Kind::Whole(u),
                            elem: VecElem::I64,
                            lanes: Vec::new(),
                            members: Vec::new(),
                            args: Vec::new(),
                        });
                        self.nodes.len() - 1
                    } else {
                        self.cut(start);
                        return None;
                    }
                }
                (Simd64Operand::DupVec(_), _) | (_, Simd64Operand::DupVec(_)) => {
                    self.cut(start);
                    return None;
                }
                (x, y) => {
                    let to_arg = |op: Simd64Operand| match op {
                        Simd64Operand::Splat64(_, s) => Arg::Val(s),
                        Simd64Operand::Const64(c) => Arg::Imm(c),
                        Simd64Operand::DupVec(_) => unreachable!(),
                    };
                    self.value(vec![to_arg(x), to_arg(y)], VecElem::I64, depth + 1)
                }
            };
            self.nodes[n].args.push(arg_node);
        }
        Some(n)
    }

    // ── Operands of commutative operations ──

    /// Swaps operands so that those of neighbouring lanes go together.
    fn arrange(&self, shape: Shape, args: &mut [Vec<(VecElem, Arg)>]) {
        let fixed = |k: usize| match shape {
            Shape::AddSub(m) => m >> k & 1 != 0,
            s => !commutes(s),
        };
        // A lane whose order is given is what the others follow.
        let lead = (0..args.len()).find(|&k| fixed(k)).unwrap_or(0);
        let fit = |args: &mut [Vec<(VecElem, Arg)>], k: usize, by: usize| {
            if fixed(k) {
                return;
            }
            let (a, b) = (&args[by], &args[k]);
            let up = k > by;
            let like = |x: Arg, y: Arg| if up { self.alike(x, y, 2) } else { self.alike(y, x, 2) };
            let straight = like(a[0].1, b[0].1) + like(a[1].1, b[1].1);
            let crossed = like(a[0].1, b[1].1) + like(a[1].1, b[0].1);
            if crossed > straight {
                args[k].swap(0, 1);
            }
        };
        for k in lead + 1..args.len() {
            fit(args, k, k - 1);
        }
        for k in (0..lead).rev() {
            fit(args, k, k + 1);
        }
    }

    /// How well `a` and `b` go into neighbouring lanes, looking `deep` operations down.
    fn alike(&self, a: Arg, b: Arg, deep: u32) -> i32 {
        if self.konst(a).is_some() || self.konst(b).is_some() {
            return if self.konst(a).is_some() && self.konst(b).is_some() { 4 } else { 0 };
        }
        if a == b {
            return 6;
        }
        let (Arg::Val(x), Arg::Val(y)) = (a, b) else { return 0 };
        let (Some(i), Some(j)) = (self.seg.find(self.w.defs, x), self.seg.find(self.w.defs, y)) else {
            return self.next_lane(x, y) as i32 * 8;
        };
        let (Some(p), Some(q)) = (self.split(i), self.split(j)) else {
            return self.next_lane(x, y) as i32 * 8;
        };
        if p.0 != q.0 || p.1 != q.1 {
            return if mixed(&[p, q]).is_some() { 2 } else { 0 };
        }
        if p.0 == Shape::Load {
            let (Some(a), Some(b)) = (self.seg.access(i), self.seg.access(j)) else { return 0 };
            let far = (a.place.slot == b.place.slot).then(|| b.place.lin.sub(&a.place.lin)).flatten();
            let sz = p.1.bits() as i64 / 8;
            return match far.and_then(|d| d.sconst()) {
                Some(d) if d == sz => 8,
                Some(d) if d == 2 * sz || d == 4 * sz => 6,
                Some(d) if d.unsigned_abs() < 16 => 3,
                _ => 1,
            };
        }
        let mut r = 3;
        if deep > 0 && !p.2.is_empty() {
            let go = |k: usize, l: usize| self.alike(p.2[k].1, q.2[l].1, deep - 1);
            let mut inner: i32 = (0..p.2.len()).map(|k| go(k, k)).sum();
            if commutes(p.0) {
                inner = inner.max(go(0, 1) + go(1, 0));
            }
            r += inner / p.2.len() as i32;
        }
        r
    }

    /// Whether `x` and `y` are neighbouring lanes of one vector.
    fn next_lane(&self, x: Val, y: Val) -> bool {
        let lane = |v| match self.w.defs.inst(self.w.f, v) {
            Some(&Inst::VecExtract { vec, lane, .. }) => Some((vec, lane)),
            _ => None,
        };
        matches!((lane(x), lane(y)), (Some((a, i)), Some((b, j))) if a == b && j == i + 1)
    }

    /// Collects all `VecSplat(I64, src)` values whose uses are 100% consumed by `Shape::Simd64Bin` bundles in this
    /// tree (including multi-use splats shared across sibling `Simd64Bin`s like `memchr::Three`).
    fn dead_simd64_splats(&self) -> Vec<(Val, Val)> {
        let mut hits: Vec<(Val, Val, u32)> = Vec::new();
        for n in &self.nodes {
            if !matches!(n.kind, Kind::Bundle(Shape::Simd64Bin(..))) {
                continue;
            }
            for &m in &n.members[..n.lanes.len().min(n.members.len())] {
                let Inst::VecExtract { vec, .. } = *self.inst(m) else { continue };
                let Some((_, _, _, bin_val, un_val, op_a, op_b)) = match_simd64_lane(self.w.f, self.w.defs, vec) else {
                    continue;
                };
                if self.uses[bin_val.index()] != 1 || un_val.is_some_and(|u| self.uses[u.index()] != 1) {
                    continue;
                }
                for op in [op_a, op_b] {
                    if let Simd64Operand::Splat64(sv, src) = op {
                        if let Some(e) = hits.iter_mut().find(|x| x.0 == sv) {
                            e.2 += 1;
                        } else {
                            hits.push((sv, src, 1));
                        }
                    }
                }
            }
        }
        hits.into_iter().filter(|&(sv, _, c)| c >= self.uses[sv.index()]).map(|(sv, src, _)| (sv, src)).collect()
    }

    /// If `v` is an externally-wanted scalar lane inside a loop block whose remaining external uses all live under
    /// a single unique-predecessor successor `succ_bb` (e.g. `memchr`'s cold match-exit block), returns `Some(succ_bb)`
    /// so `slp/emit.rs` can sink the `VecExtract` out of the hot loop completely!
    pub fn sink_extract_target(&self, v: Val) -> Option<BlockId> {
        let (_, dom) = self.pre?;
        let src_bb = BlockId(self.seg.block as u32);
        let mut succs: Vec<BlockId> = Vec::new();
        self.w.f.blocks[self.seg.block].for_each_succ(|s| {
            if s != src_bb && self.w.preds[s.index()].as_slice() == [src_bb] && !succs.contains(&s) {
                succs.push(s);
            }
        });
        if succs.is_empty() {
            return None;
        }
        // Reject if `v` has any external use remaining in `src_bb` (phis, unowned insts, or terminator).
        let src = &self.w.f.blocks[self.seg.block];
        for phi in &src.phis {
            if phi.args.iter().any(|&(_, a)| a == v) {
                return None;
            }
        }
        let mut hit = false;
        src.term.for_each_use(|u| {
            if u == v {
                hit = true;
            }
        });
        if hit {
            return None;
        }
        for (idx, inst) in src.insts.iter().enumerate() {
            let owned = idx >= self.seg.start && idx < self.seg.end && self.owner[idx - self.seg.start] != NONE;
            if owned {
                continue;
            }
            inst.for_each_use(|u| {
                if u == v {
                    hit = true;
                }
            });
            if hit {
                return None;
            }
        }
        // Every external use in other blocks must be dominated by the SAME unique-predecessor successor `target`
        // (and not reside in `target.phis`, since the sunk `VecExtract` is inserted at `target.insts[0]`).
        let mut target: Option<BlockId> = None;
        for (bi, blk) in self.w.f.blocks.iter().enumerate() {
            if bi == self.seg.block {
                continue;
            }
            let bb = BlockId(bi as u32);
            let mut in_phi = false;
            for phi in &blk.phis {
                if phi.args.iter().any(|&(_, a)| a == v) {
                    in_phi = true;
                    break;
                }
            }
            let mut in_body = false;
            if !in_phi {
                for inst in &blk.insts {
                    inst.for_each_use(|u| {
                        if u == v {
                            in_body = true;
                        }
                    });
                    if in_body {
                        break;
                    }
                }
                if !in_body {
                    blk.term.for_each_use(|u| {
                        if u == v {
                            in_body = true;
                        }
                    });
                }
            }
            if !in_phi && !in_body {
                continue;
            }
            let dom_succ = succs.iter().copied().find(|&s| dom.dominates(s, bb))?;
            if in_phi && bb == dom_succ {
                return None;
            }
            if let Some(prev) = target {
                if prev != dom_succ {
                    return None;
                }
            } else {
                target = Some(dom_succ);
            }
        }
        target
    }

    // ── Cost ──

    /// How many uses of each lane of the bundles the tree itself replaces; the others need the lane as a scalar.
    fn inside_uses(&self) -> Vec<(Val, u32)> {
        let mut inside: Vec<(Val, u32)> = Vec::new();
        for n in &self.nodes {
            if !matches!(n.kind, Kind::Bundle(_)) || matches!(n.kind, Kind::Bundle(Shape::TupleOut)) {
                continue;
            }
            if !matches!(n.kind, Kind::Bundle(Shape::Simd64Bin(..))) {
                for &a in &n.args {
                    // (In another order, some lanes may be there twice and others not at all.)
                    if let Kind::Bundle(_) | Kind::Perm(_) = self.nodes[a].kind {
                        for l in &self.nodes[a].lanes {
                            if let Arg::Val(v) = *l {
                                inside.push((v, 1));
                            }
                        }
                    }
                }
            }
            // Extra absorbed companion `ICmp`/`ICmpImm` instructions (fused into `Min`/`Max` or `Reduce(Min/Max)`)
            // also disappear with this bundle, so their operand uses do not require scalar extracts!
            let extras = match n.kind {
                Kind::Bundle(Shape::Reduce(..) | Shape::OrderedReduce(..)) => &n.members[..],
                _ if !n.lanes.is_empty() && n.members.len() > n.lanes.len() => &n.members[n.lanes.len()..],
                _ => &[],
            };
            for &m in extras {
                if matches!(
                    self.inst(m),
                    Inst::ICmp { .. } | Inst::ICmpImm { .. } | Inst::FCmp { .. } | Inst::IntUn { op: IntUnOp::Neg, .. }
                ) {
                    self.inst(m).for_each_use(|v| inside.push((v, 1)));
                }
            }
        }
        for (_, src) in self.dead_simd64_splats() {
            inside.push((src, 1));
        }
        inside.sort_unstable();
        inside
    }

    /// How many uses of each lane of the bundles the tree itself replaces; the others need the lane as a scalar.
    pub fn wanted(&self) -> Vec<(usize, usize)> {
        let inside = self.inside_uses();
        let mut out = Vec::new();
        for (i, n) in self.nodes.iter().enumerate() {
            if !matches!(n.kind, Kind::Bundle(_)) {
                continue;
            }
            for (k, l) in n.lanes.iter().enumerate() {
                let Arg::Val(v) = *l else { continue };
                // When a pure op is duplicated across lanes (e.g. `Vec3A` `[x, y, z, z]`), extract at most once.
                if n.lanes[..k].contains(l) {
                    continue;
                }
                let from = inside.partition_point(|x| x.0 < v);
                let used = inside[from..].iter().take_while(|x| x.0 == v).count();
                if self.uses[v.index()] as usize > used {
                    out.push((i, k));
                }
            }
        }
        out
    }

    /// Half instructions saved.
    pub fn gain(&self) -> i32 {
        let mut gain = 0;
        for (i, n) in self.nodes.iter().enumerate() {
            let count = if !n.lanes.is_empty() && !n.members.is_empty() {
                n.lanes.len().min(n.members.len()) as i32
            } else if !n.lanes.is_empty() {
                n.lanes.len() as i32
            } else {
                n.members.len() as i32
            };
            // ARM64 pairs 32/64-bit scalar loads/stores into `ldp`/`stp`; x86_64 has no load/store pair.
            let memory = if n.elem.bits() < 32 || self.target.is_x86_64() { 2 * count } else { count };
            gain += match n.kind {
                Kind::Bundle(s) => match s {
                    Shape::Store => {
                        // Direct full-128B `2x 64-bit` load->store copy (`VecLoad + VecStore`): frees 2 GPRs on ARM64
                        // and unlocks +64KB offsets / `ldp q + stp q` pairing even when `memory - 2 == 0`.
                        let copy128 = !self.target.is_x86_64()
                            && count == 2
                            && n.elem.bits() == 64
                            && self.address_cost(n) == 0
                            && n.args.first().is_some_and(|&a| {
                                self.nodes[a].kind == Kind::Bundle(Shape::Load)
                                    && self.address_cost(&self.nodes[a]) == 0
                            });
                        memory - 2 + i32::from(copy128)
                    }
                    Shape::StoreWide2 => {
                        // On ARM64, two contiguous `VecStore`s pair into 1 `stp q0, q1` (`2` half-insns); x86_64 uses 2 `movups` (`4`).
                        memory - if self.target.is_x86_64() { 4 } else { 2 } - self.address_cost(n)
                    }
                    Shape::StoreInterleave2 => {
                        let zip = if supports(self.target, VecOp::Bin(VecBinOp::ZipLo), n.elem) { 2 } else { 6 };
                        memory - (4 + 2 * zip + self.address_cost(n))
                    }
                    Shape::StoreInterleave4 => {
                        let zip = if supports(self.target, VecOp::Bin(VecBinOp::ZipLo), n.elem) { 2 } else { 6 };
                        memory - (8 + 8 * zip + self.address_cost(n))
                    }
                    Shape::Reduce(op, _) => {
                        let one = (128 / n.elem.bits()) as i32;
                        let saved = 2 * n.members.len() as i32;
                        let combine = if n.args.len() == 2 { 2 } else { 0 };
                        let red_mm = match op {
                            VecBinOp::MinS => Some(crate::ir::VecRedOp::MinS),
                            VecBinOp::MaxS => Some(crate::ir::VecRedOp::MaxS),
                            VecBinOp::MinU => Some(crate::ir::VecRedOp::MinU),
                            VecBinOp::MaxU => Some(crate::ir::VecRedOp::MaxU),
                            _ => None,
                        };
                        let fold = if op == VecBinOp::Add && supports(self.target, VecOp::ReduceAdd, n.elem) {
                            4
                        } else if red_mm.is_some_and(|r| supports(self.target, VecOp::Reduce(r), n.elem)) {
                            4
                        } else if supports(self.target, VecOp::Bin(op), n.elem)
                            && (supports(self.target, VecOp::Ext, n.elem)
                                || supports(self.target, VecOp::Tbl, VecElem::I8))
                        {
                            4 * one.trailing_zeros() as i32 + 2
                        } else if red_mm.is_some() {
                            6 * one - 4
                        } else {
                            4 * one - 2
                        };
                        saved - (combine + fold)
                    }
                    Shape::OrderedReduce(_, l) => {
                        // Scalar `FltBin` ops stay in exact IEEE-754 order; lane 0 of each vector is 0-cost float extract.
                        // On ARM64, a 2-vector `4x f64` dot/ALU reduction pairs 128-bit `ldp q` across both vectors.
                        let pair_bonus = if !self.target.is_x86_64()
                            && n.elem == VecElem::F64
                            && n.args.len() == 2
                            && n.args
                                .iter()
                                .all(|&a| matches!(self.nodes[a].kind, Kind::Bundle(Shape::Bin(_) | Shape::Un(_))))
                        {
                            4
                        } else {
                            0
                        };
                        -2 * (l as i32 - n.args.len() as i32) + pair_bonus
                    }
                    Shape::BoolCmpReduce { is_and, is_eq, .. } => {
                        let saved = 2 * n.members.len() as i32;
                        let n_vecs = (n.args.len() / 2) as i32;
                        let cmp_cost = 2 * n_vecs;
                        let combine = if n_vecs == 2 { 2 } else { 0 };
                        let inv = if n.elem.is_float() && (is_and == is_eq) { 2 } else { 0 };
                        // `VecAnyTrue` (`4` half-insns) + scalar `ICmpImm(..., 0)` (`2` half-insns).
                        saved - (cmp_cost + combine + inv + 6)
                    }
                    Shape::TupleOut => 0,
                    Shape::VecPack => 4 * n.members.len() as i32,
                    Shape::Simd64Bin(_, _, inv) => {
                        let inv_cost = if inv { 2 } else { 0 };
                        // Replaces 2x (`VecBin` + `VecExtract` + optional `VecUn(Not)`) with 1x (`VecBin` + optional `Not`).
                        2 * (6 + inv_cost) - (2 + inv_cost)
                    }
                    Shape::Load => memory - 2 - self.address_cost(n),
                    Shape::LoadStride(stride, field) => {
                        let unzip = if supports(self.target, VecOp::Bin(VecBinOp::UnzipEven), n.elem) { 2 } else { 6 };
                        // Check whether an earlier `LoadStride` node in this tree shares the same aligned base window
                        // (so `slp/emit.rs` reuses its `VecLoad`s and first-stage `Unzip`s directly!).
                        let key = |m0: u32, f: u8, e: VecElem| -> Option<(Option<u32>, crate::scev::Lin)> {
                            let p = self.seg.access(m0)?.place;
                            let off = (f as i64 * (e.bits() as i64 / 8)) as u64;
                            Some((p.slot, p.lin.sub(&crate::scev::Lin::konst_of(p.lin.bits, off))?))
                        };
                        let my_key = key(n.members[0], field, n.elem);
                        let mut shared_loads = false;
                        let mut shared_stage1 = false;
                        if let Some(mk) = my_key {
                            for prev in &self.nodes[..i] {
                                if let Kind::Bundle(Shape::LoadStride(ps, pf)) = prev.kind
                                    && ps == stride
                                    && prev.elem.bits() == n.elem.bits()
                                    && key(prev.members[0], pf, prev.elem) == Some(mk)
                                {
                                    shared_loads = true;
                                    if stride == 4 && (pf & 1) == (field & 1) {
                                        shared_stage1 = true;
                                    }
                                }
                            }
                        }
                        let load_cost = if shared_loads { 0 } else { 2 * stride as i32 + self.address_cost(n) };
                        let n_unzips = if stride == 2 {
                            1
                        } else if shared_stage1 {
                            1
                        } else {
                            3
                        };
                        memory - (load_cost + n_unzips * unzip)
                    }
                    Shape::AddSub(_) => 2 * count - if n.elem.is_float() { 4 } else { 6 },
                    Shape::MulAdd(_) => 2 * count - if self.target.is_x86_64() { 4 } else { 2 },
                    Shape::Bin(_) | Shape::Un(VecUnOp::Abs) => 2 * n.members.len() as i32 - 2,
                    Shape::RotImm(r) => {
                        let cost = if r % 8 == 0 && supports(self.target, VecOp::Tbl, VecElem::I8) {
                            if self.pre.is_some() { 2 } else { 4 }
                        } else {
                            6
                        };
                        2 * count - cost
                    }
                    Shape::Cmp(VecBinOp::CmGtU, _)
                        if n.elem == VecElem::I64
                            && !supports(self.target, VecOp::Bin(VecBinOp::CmGtU), VecElem::I64) =>
                    {
                        2 * count - 6
                    }
                    Shape::Cmp(VecBinOp::CmGeS, _)
                        if n.elem.is_float() && !supports(self.target, VecOp::Bin(VecBinOp::CmGeS), n.elem) =>
                    {
                        2 * count - 6
                    }
                    Shape::Cmp(_, false) | Shape::Un(_) | Shape::Select => 2 * count - 2,
                    // The two values of the select change places.
                    Shape::Cmp(_, true) => 2 * count - 2,
                    Shape::MaskBin(_) => {
                        let inv_cost: i32 = n.args.iter().filter(|&&a| self.is_inverted_mask(a)).count() as i32 * 2;
                        2 * count - 2 - inv_cost
                    }
                    Shape::MaskNot => {
                        if self.is_inverted_mask(n.args[0]) {
                            2 * count
                        } else {
                            2 * count - 2
                        }
                    }
                    Shape::MaskWiden(from) => {
                        if supports(self.target, VecOp::Un(VecUnOp::ExtLoS), from) {
                            -2 * steps(from, n.elem) as i32
                        } else if self.pre.is_some() {
                            -2
                        } else {
                            -4
                        }
                    }
                    Shape::MaskNonZero => -4,
                    Shape::Widen(from, _) => -2 * steps(from, n.elem) as i32,
                    Shape::Narrow(from) => -2 * steps(n.elem, from) as i32,
                    Shape::Bits(from) if from.is_float() != n.elem.is_float() => 2 * count,
                    Shape::Bits(_) => 0,
                    Shape::FloatWiden | Shape::FloatNarrow | Shape::ToInt(..) => 2 * count - 2,
                    Shape::ToFloat(from, _) => 2 * count - 2 - 2 * steps(from, n.elem.to_int()) as i32,
                },
                Kind::Const => {
                    let (lo, hi) = self.bits(n);
                    match movi_word(lo, hi) {
                        _ if self.pre.is_some() => 0,
                        Some(_) => -2,
                        None if lo == hi => -4,
                        None => -8,
                    }
                }
                Kind::Splat(v) => {
                    let used_by_mask_nz = self
                        .nodes
                        .iter()
                        .all(|p| !p.args.contains(&i) || matches!(p.kind, Kind::Bundle(Shape::MaskNonZero)));
                    if used_by_mask_nz || self.before_loop(v) || self.only_factor(i) { 0 } else { -2 }
                }
                Kind::Gather => {
                    if self.gather_before_loop(&n.lanes) || self.gather_from_promotable_phi(n) {
                        0
                    } else if let Some((base_vec, diff_k)) = (n.lanes.len() >= 2
                        && n.lanes.len() * n.elem.bits() as usize == 128)
                        .then(|| {
                            // 1-lane-off `VecExtract` patch (`Vec3A` `[v[0], v[1], v[2], v[2]]` -> 1 `VecInsert`)!
                            let mut base: Option<Val> = None;
                            let mut diff: Option<usize> = None;
                            for (k, a) in n.lanes.iter().enumerate() {
                                if let Arg::Val(v) = *a
                                    && let Some(&Inst::VecExtract { elem: e2, vec, lane, .. }) =
                                        self.w.defs.inst(self.w.f, v)
                                    && e2.bits() == n.elem.bits()
                                    && lane as usize == k
                                    && base.is_none_or(|b| b == vec)
                                {
                                    base = Some(vec);
                                } else if diff.is_none() {
                                    diff = Some(k);
                                } else {
                                    return None;
                                }
                            }
                            Some((base?, diff?))
                        })
                        .flatten()
                    {
                        let each = if n.elem.is_float() { 2 } else { 4 };
                        let dead = n
                            .lanes
                            .iter()
                            .enumerate()
                            .filter(|&(k, a)| {
                                if k == diff_k || (n.elem.is_float() && k == 0) {
                                    return false;
                                }
                                let Arg::Val(v) = *a else { return false };
                                self.uses[v.index()] == 1
                                    && matches!(
                                        self.w.defs.inst(self.w.f, v),
                                        Some(&Inst::VecExtract { vec, .. }) if vec == base_vec
                                    )
                            })
                            .count() as i32;
                        each * dead - 2
                    } else {
                        let each = if n.elem.is_float() { 2 } else { 4 };
                        let free = if n.elem.is_float() { 1 } else { 0 };
                        -each * (count - free)
                    }
                }
                Kind::Whole(_) => {
                    // Single-use `VecExtract` lanes absorbed via a full-width `Whole` disappear (dual of `wanted()`).
                    if n.lanes.len() * n.elem.bits() as usize == 128 {
                        let each = if n.elem.is_float() { 2 } else { 4 };
                        let dead = n
                            .lanes
                            .iter()
                            .enumerate()
                            .filter(|&(k, a)| {
                                matches!(*a, Arg::Val(v) if self.uses[v.index()] == 1) && !(n.elem.is_float() && k == 0)
                            })
                            .count() as i32;
                        each * dead
                    } else {
                        0
                    }
                }
                Kind::Perm(p) => match Order::of(&p[..n.lanes.len()], n.elem) {
                    Order::Turn(_) => -2,
                    Order::Reverse => -4,
                    Order::Table(..) if self.pre.is_some() => -2,
                    Order::Table(..) => -8,
                },
            };
        }
        // Every `VecSplat(I64)` whose uses are 100% eliminated by `Simd64Bin` bundles saves 1 GPR->NEON crossing (`+4`).
        gain += 4 * self.dead_simd64_splats().len() as i32;
        let inside = self.inside_uses();
        for (n, k) in self.wanted() {
            if let Arg::Val(v) = self.nodes[n].lanes[k]
                && (self.sink_extract_target(v).is_some() || self.feeds_promotable_phi(n, &inside))
            {
                continue;
            }
            gain -= match self.nodes[n].elem.is_float() {
                true if k == 0 => 0,
                true => 2,
                false => 4,
            };
        }
        gain
    }

    /// True when every incoming edge `bb != from` of `phis` in block `s` is directly promotable by
    /// `promote_vec_phis` (`SelfLoop`, `Const`, `VecExtract`, or a dominating non-unwinding preheader pack).
    fn phi_other_edges_promotable(&self, s: BlockId, from: BlockId, phis: &[&crate::ir::Phi]) -> bool {
        let dom = self.pre.map(|(_, d)| d);
        let is_backedge = from == s || dom.is_some_and(|d| d.dominates(s, from));
        let ends_unwind =
            |bb: BlockId| matches!(self.w.f.blocks[bb.index()].insts.last(), Some(Inst::Call(ci)) if ci.lpad.is_some());
        phis.iter().all(|p| {
            p.args.iter().all(|&(bb, a)| {
                bb == from
                    || a == p.dst
                    || matches!(self.w.defs.inst(self.w.f, a), Some(Inst::Const { .. } | Inst::VecExtract { .. }))
                    || (is_backedge && bb != s && dom.is_some_and(|d| d.dominates(bb, s)) && !ends_unwind(bb))
            })
        })
    }

    /// True when `v` has zero in-loop uses outside `ignored_insts` (i.e. every use in `self.seg.block` is in an
    /// owned tree instruction or `ignored_insts`, and every use in any other block is in a non-`Phi` instruction of
    /// a block that cannot reach `loop_hdr`).
    fn has_no_other_in_loop_uses(&self, v: Val, loop_hdr: BlockId, ignored_insts: &[Val]) -> bool {
        let reaches_hdr = |start: BlockId| -> bool {
            let n = self.w.f.blocks.len();
            let mut seen = vec![false; n];
            let mut stack = vec![start];
            seen[start.index()] = true;
            while let Some(bb) = stack.pop() {
                if bb == loop_hdr {
                    return true;
                }
                self.w.f.blocks[bb.index()].term.for_each_succ(|s| {
                    if !seen[s.index()] {
                        seen[s.index()] = true;
                        stack.push(s);
                    }
                });
            }
            false
        };
        for (bi, blk) in self.w.f.blocks.iter().enumerate() {
            let bb = BlockId(bi as u32);
            if blk.phis.iter().any(|p| p.args.iter().any(|&(_, a)| a == v)) {
                return false;
            }
            if bi == self.seg.block {
                for (ii, inst) in blk.insts.iter().enumerate() {
                    let is_owned = ii >= self.seg.start && ii < self.seg.end && self.owner[ii - self.seg.start] != NONE;
                    let is_ignored = inst.dst().is_some_and(|d| ignored_insts.contains(&d));
                    if !is_owned && !is_ignored {
                        let mut hit = false;
                        inst.for_each_use(|u| {
                            if u == v {
                                hit = true;
                            }
                        });
                        if hit {
                            return false;
                        }
                    }
                }
                let mut term_hit = false;
                blk.term.for_each_use(|u| {
                    if u == v {
                        term_hit = true;
                    }
                });
                if term_hit {
                    return false;
                }
                continue;
            }
            let mut used = false;
            for inst in &blk.insts {
                inst.for_each_use(|u| {
                    if u == v {
                        used = true;
                    }
                });
            }
            blk.term.for_each_use(|u| {
                if u == v {
                    used = true;
                }
            });
            if used && reaches_hdr(bb) {
                return false;
            }
        }
        true
    }

    /// Matches 4x 32-bit lanes unpacked via `[Bitcast,] Trunc(I32, [LShr 32] p_lo | p_hi)` from two `I64` `Phi`s
    /// `(p_lo, p_hi)` in the same block, returning `(p_lo, p_hi, helper_vals)` where `helper_vals` are the unpack
    /// instructions consuming `p_lo`/`p_hi` inside `self.seg.block`.
    fn packed_i64_phi_pair(&self, lanes: &[Arg]) -> Option<([Val; 2], Vec<Val>)> {
        if lanes.len() != 4 {
            return None;
        }
        let mut helpers = Vec::with_capacity(10);
        let mut half_of = |a: Arg| -> Option<(Val, bool)> {
            let Arg::Val(mut x) = a else { return None };
            if let Some(&Inst::Bitcast { src, .. }) = self.w.defs.inst(self.w.f, x)
                && self.w.f.val_ty(src).bytes() == 4
            {
                helpers.push(x);
                x = src;
            }
            let &Inst::Trunc { dst_ty: crate::ir::Ty::I32, src_ty: crate::ir::Ty::I64, src, .. } =
                self.w.defs.inst(self.w.f, x)?
            else {
                return None;
            };
            helpers.push(x);
            if let Some(&Inst::IntBinImm { ty: crate::ir::Ty::I64, op: IntBinOp::LShr, lhs, imm: 32, .. }) =
                self.w.defs.inst(self.w.f, src)
            {
                helpers.push(src);
                Some((lhs, true))
            } else {
                Some((src, false))
            }
        };
        let [Some((lo0, false)), Some((lo1, true)), Some((hi0, false)), Some((hi1, true))] =
            [half_of(lanes[0]), half_of(lanes[1]), half_of(lanes[2]), half_of(lanes[3])]
        else {
            return None;
        };
        (lo0 == lo1 && hi0 == hi1 && lo0 != hi0).then_some(([lo0, hi0], helpers))
    }

    /// Matches when 4x 32-bit lane outputs `[o0, o1, o2, o3]` are repacked into two `I64` words
    /// `Or(ZExt([Bitcast] o0), Shl(ZExt([Bitcast] o1), 32))` and `Or(ZExt([Bitcast] o2), Shl(ZExt([Bitcast] o3), 32))`
    /// in `self.seg.block` (which `fold_vec_packs` collapses to `VecExtract(I64, v, 0/1)`).
    fn repacked_i64_pair(&self, lanes: &[Arg]) -> Option<[Val; 2]> {
        if lanes.len() != 4 {
            return None;
        }
        let mut os = [Val::INVALID; 4];
        for (k, &a) in lanes.iter().enumerate() {
            let Arg::Val(v) = a else { return None };
            os[k] = v;
        }
        let blk = &self.w.f.blocks[self.seg.block];
        let zext_of = |x: Val| -> Option<Val> {
            let &Inst::ZExt { src_ty: crate::ir::Ty::I32, dst_ty: crate::ir::Ty::I64, src, .. } =
                self.w.defs.inst(self.w.f, x)?
            else {
                return None;
            };
            if let Some(&Inst::Bitcast { src: bs, .. }) = self.w.defs.inst(self.w.f, src)
                && self.w.f.val_ty(bs).bytes() == 4
            {
                Some(bs)
            } else {
                Some(src)
            }
        };
        let find_pack = |lo_v: Val, hi_v: Val| -> Option<Val> {
            for inst in &blk.insts[self.seg.start..self.seg.end] {
                if let Inst::IntBin { dst, ty: crate::ir::Ty::I64, op: IntBinOp::Or, lhs, rhs } = *inst {
                    for (a, b) in [(lhs, rhs), (rhs, lhs)] {
                        if let Some(&Inst::IntBinImm {
                            ty: crate::ir::Ty::I64,
                            op: IntBinOp::Shl,
                            lhs: hz,
                            imm: 32,
                            ..
                        }) = self.w.defs.inst(self.w.f, b)
                            && zext_of(a) == Some(lo_v)
                            && zext_of(hz) == Some(hi_v)
                        {
                            return Some(dst);
                        }
                    }
                }
            }
            None
        };
        Some([find_pack(os[0], os[1])?, find_pack(os[2], os[3])?])
    }

    /// True when `node` is a 4x32-bit or 2x64-bit `Kind::Gather` of loop-carried `Phi`s (directly or via `I64`-packed
    /// 32-bit halves) with zero other in-loop scalar uses, whose backedge from `self.seg.block` matches a
    /// `Kind::Bundle` node in `self.nodes` (so `promote_vec_phis` + `fold_vec_packs` eliminate this gather!).
    fn gather_from_promotable_phi(&self, node: &Node) -> bool {
        let want = node.lanes.len();
        if !((node.elem.bits() == 32 && want == 4) || (node.elem.bits() == 64 && want == 2)) {
            return false;
        }
        let from = BlockId(self.seg.block as u32);
        // Case A: 4x 32-bit lanes unpacked from a paired `(Phi<I64>, Phi<I64>)` (`glam` `a3` accumulator!).
        if node.elem.bits() == 32
            && want == 4
            && let Some(([p_lo, p_hi], helpers)) = self.packed_i64_phi_pair(&node.lanes)
        {
            let phi_bb = self.w.defs.block(p_lo);
            if phi_bb.index() < self.w.f.blocks.len() && self.w.defs.block(p_hi) == phi_bb {
                let mut is_succ = false;
                self.w.f.blocks[self.seg.block].term.for_each_succ(|s| {
                    if s == phi_bb {
                        is_succ = true;
                    }
                });
                let phis = &self.w.f.blocks[phi_bb.index()].phis;
                if is_succ
                    && let (Some(pl), Some(ph)) = (
                        phis.iter().find(|p| p.dst == p_lo && p.ty == crate::ir::Ty::I64),
                        phis.iter().find(|p| p.dst == p_hi && p.ty == crate::ir::Ty::I64),
                    )
                    && let (Some(&(_, b_lo)), Some(&(_, b_hi))) =
                        (pl.args.iter().find(|&&(bb, _)| bb == from), ph.args.iter().find(|&&(bb, _)| bb == from))
                    && self.nodes.iter().any(|bn| {
                        matches!(bn.kind, Kind::Bundle(_))
                            && !matches!(bn.kind, Kind::Bundle(Shape::TupleOut))
                            && self.repacked_i64_pair(&bn.lanes) == Some([b_lo, b_hi])
                    })
                    && self.has_no_other_in_loop_uses(p_lo, phi_bb, &helpers)
                    && self.has_no_other_in_loop_uses(p_hi, phi_bb, &helpers)
                    && self.phi_other_edges_promotable(phi_bb, from, &[pl, ph])
                {
                    return true;
                }
            }
        }
        // Case B: Direct 4x32-bit (`I32|F32`) or 2x64-bit (`I64|F64`) loop-carried `Phi`s.
        let mut vals = Vec::with_capacity(want);
        for &a in &node.lanes {
            let Arg::Val(v) = a else { return false };
            if vals.contains(&v) {
                return false;
            }
            vals.push(v);
        }
        let ty0 = self.w.f.val_ty(vals[0]);
        if !matches!(ty0, crate::ir::Ty::I32 | crate::ir::Ty::F32 | crate::ir::Ty::I64 | crate::ir::Ty::F64) {
            return false;
        }
        let phi_bb = self.w.defs.block(vals[0]);
        if phi_bb.index() >= self.w.f.blocks.len() || !vals.iter().all(|&v| self.w.defs.block(v) == phi_bb) {
            return false;
        }
        let mut is_succ = false;
        self.w.f.blocks[self.seg.block].term.for_each_succ(|s| {
            if s == phi_bb {
                is_succ = true;
            }
        });
        if !is_succ {
            return false;
        }
        let phis = &self.w.f.blocks[phi_bb.index()].phis;
        let mut matched: Vec<&crate::ir::Phi> = Vec::with_capacity(want);
        let mut back_lanes: Vec<Arg> = Vec::with_capacity(want);
        for &v in &vals {
            let Some(p) = phis.iter().find(|p| p.dst == v && p.ty == ty0) else {
                return false;
            };
            let Some(&(_, back_v)) = p.args.iter().find(|&&(bb, _)| bb == from) else {
                return false;
            };
            matched.push(p);
            back_lanes.push(Arg::Val(back_v));
        }
        let back_is_bundled = self.nodes.iter().any(|bn| {
            matches!(bn.kind, Kind::Bundle(_))
                && !matches!(bn.kind, Kind::Bundle(Shape::TupleOut))
                && bn.lanes == back_lanes
        });
        back_is_bundled
            && vals.iter().all(|&v| self.has_no_other_in_loop_uses(v, phi_bb, &[]))
            && self.phi_other_edges_promotable(phi_bb, from, &matched)
    }

    /// True when `node_idx` is a 4x32-bit or 2x64-bit `Kind::Bundle` whose external-to-tree outputs only feed
    /// promotable successor `Phi`s (directly or via `I64`-packed 2x32-bit `Or(ZExt, Shl)` pairs, plus optional
    /// loop-exit uses sunk out of the loop), so `promote_vec_phis` eliminates the per-iteration scalar extracts.
    fn feeds_promotable_phi(&self, node_idx: usize, inside: &[(Val, u32)]) -> bool {
        let n = &self.nodes[node_idx];
        let want = n.lanes.len();
        if !matches!(n.kind, Kind::Bundle(_))
            || matches!(n.kind, Kind::Bundle(Shape::TupleOut))
            || !((n.elem.bits() == 32 && want == 4) || (n.elem.bits() == 64 && want == 2))
        {
            return false;
        }
        if let Some(&Arg::Val(v0)) = n.lanes.first()
            && !matches!(
                self.w.f.val_ty(v0),
                crate::ir::Ty::I32 | crate::ir::Ty::F32 | crate::ir::Ty::I64 | crate::ir::Ty::F64
            )
        {
            return false;
        }
        let from = BlockId(self.seg.block as u32);
        let mut succs = Vec::new();
        self.w.f.blocks[self.seg.block].term.for_each_succ(|s| {
            if !succs.contains(&s) {
                succs.push(s);
            }
        });
        // Case A: 4x 32-bit outputs repacked via `Or(ZExt, Shl 32)` into `(w_lo, w_hi)` feeding a promotable
        // `(Phi<I64>, Phi<I64>)` pair (`glam` `a3` accumulator on x86_64!).
        if n.elem.bits() == 32
            && want == 4
            && let Some([w_lo, w_hi]) = self.repacked_i64_pair(&n.lanes)
        {
            let lanes_only_repack = n.lanes.iter().all(|&a| {
                let Arg::Val(v) = a else { return false };
                let pos = inside.partition_point(|x| x.0 < v);
                let in_uses = inside[pos..].iter().take_while(|x| x.0 == v).count();
                self.uses[v.index()] as usize == in_uses + 1
            });
            if lanes_only_repack {
                for &s in &succs {
                    let phis = &self.w.f.blocks[s.index()].phis;
                    if let (Some(pl), Some(ph)) = (
                        phis.iter().find(|p| {
                            p.ty == crate::ir::Ty::I64 && p.args.iter().any(|&(b, a)| b == from && a == w_lo)
                        }),
                        phis.iter().find(|p| {
                            p.ty == crate::ir::Ty::I64 && p.args.iter().any(|&(b, a)| b == from && a == w_hi)
                        }),
                    ) && pl.dst != ph.dst
                        && self.phi_other_edges_promotable(s, from, &[pl, ph])
                    {
                        return true;
                    }
                }
            }
        }
        for &s in &succs {
            let phis = &self.w.f.blocks[s.index()].phis;
            if phis.len() < want {
                continue;
            }
            let mut matched_phis: Vec<&crate::ir::Phi> = Vec::with_capacity(want);
            let mut ok = true;
            for (k, &lane) in n.lanes.iter().enumerate() {
                let Arg::Val(v) = lane else {
                    ok = false;
                    break;
                };
                if let Some(p) = phis.iter().find(|p| {
                    p.args.iter().any(|&(bb, a)| bb == from && a == v) && !matched_phis.iter().any(|mp| mp.dst == p.dst)
                }) {
                    matched_phis.push(p);
                } else if n.lanes[..k].contains(&lane) {
                    continue;
                } else {
                    ok = false;
                    break;
                }
            }
            if !ok || matched_phis.len() < want {
                continue;
            }
            let all_ext_ok = n.lanes.iter().enumerate().all(|(k, &lane)| {
                if n.lanes[..k].contains(&lane) {
                    return true;
                }
                let Arg::Val(v) = lane else { return false };
                let pos = inside.partition_point(|x| x.0 < v);
                let in_uses = inside[pos..].iter().take_while(|x| x.0 == v).count();
                let phi_uses =
                    matched_phis.iter().flat_map(|p| p.args.iter()).filter(|&&(bb, a)| bb == from && a == v).count();
                if phi_uses == 0 {
                    return false;
                }
                let total = self.uses[v.index()] as usize;
                if in_uses + phi_uses == total {
                    return true;
                }
                // Bottom-tested loop exit: allow remaining uses solely in blocks strictly outside the loop
                // (dominated by an exit successor `!= s`, with no non-tree/non-matched uses inside `from`).
                let Some((_, dom)) = self.pre else { return false };
                let exit_succs: Vec<BlockId> =
                    succs.iter().copied().filter(|&e| e != s && dom.dominates(from, e)).collect();
                if exit_succs.is_empty() {
                    return false;
                }
                let mut local_uses = 0usize;
                for (ii, inst) in self.w.f.blocks[self.seg.block].insts.iter().enumerate() {
                    let is_tree_inst =
                        ii >= self.seg.start && ii < self.seg.end && self.owner[ii - self.seg.start] != NONE;
                    if !is_tree_inst {
                        inst.for_each_use(|u| {
                            if u == v {
                                local_uses += 1;
                            }
                        });
                    }
                }
                self.w.f.blocks[self.seg.block].term.for_each_use(|u| {
                    if u == v {
                        local_uses += 1;
                    }
                });
                if local_uses > 0 {
                    return false;
                }
                for (bi, blk) in self.w.f.blocks.iter().enumerate() {
                    if bi == self.seg.block {
                        continue;
                    }
                    let bb = BlockId(bi as u32);
                    let mut used_in_phi = false;
                    for p in &blk.phis {
                        if bb == s && matched_phis.iter().any(|mp| mp.dst == p.dst) {
                            if p.args.iter().any(|&(pr, a)| pr != from && a == v) {
                                return false;
                            }
                            continue;
                        }
                        if p.args.iter().any(|&(_, a)| a == v) {
                            used_in_phi = true;
                        }
                    }
                    if used_in_phi {
                        return false;
                    }
                    let mut used_body = false;
                    for inst in &blk.insts {
                        inst.for_each_use(|u| {
                            if u == v {
                                used_body = true;
                            }
                        });
                    }
                    blk.term.for_each_use(|u| {
                        if u == v {
                            used_body = true;
                        }
                    });
                    if used_body && !exit_succs.iter().any(|&e| dom.dominates(e, bb)) {
                        return false;
                    }
                }
                true
            });
            if all_ext_ok && self.phi_other_edges_promotable(s, from, &matched_phis) {
                return true;
            }
        }
        false
    }

    /// Whether mask node `idx` produces an inverted mask (`Cmp(_, true)`, possibly wrapped in `MaskWiden`).
    fn is_inverted_mask(&self, idx: usize) -> bool {
        match self.nodes[idx].kind {
            Kind::Bundle(Shape::Cmp(_, true)) => true,
            Kind::Bundle(Shape::MaskWiden(_)) => self.is_inverted_mask(self.nodes[idx].args[0]),
            _ => false,
        }
    }

    /// Whether a splat is only multiplied with floating-point vectors: `fmul` takes one lane for all.
    fn only_factor(&self, i: usize) -> bool {
        !self.target.is_x86_64()
            && self.nodes.iter().filter(|n| n.args.contains(&i)).all(|n| {
                n.kind == Kind::Bundle(Shape::Bin(VecBinOp::FMul)) && n.args.iter().filter(|&&a| a == i).count() == 1
            })
    }

    /// Vector loads take no index.
    fn address_cost(&self, n: &Node) -> i32 {
        match *self.inst(n.members[0]) {
            Inst::LoadIdx { idx, .. } if self.konst(Arg::Val(idx)).is_none() => 2,
            _ => 0,
        }
    }

    /// The bits of a constant vector.
    pub fn bits(&self, n: &Node) -> (u64, u64) {
        let (bits, mut all) = (n.elem.bits(), 0u128);
        for i in 0..128 / bits {
            // The lanes nobody reads repeat the others, which makes for simpler constants.
            let k = self.konst(n.lanes[i as usize % n.lanes.len()]).expect("a constant");
            all |= (k as u128 & (u128::MAX >> (128 - bits))) << (i * bits);
        }
        (all as u64, (all >> 64) as u64)
    }
}

/// Additions and subtractions in one bundle.
#[allow(clippy::type_complexity)]
fn mixed(parts: &[(Shape, VecElem, Vec<(VecElem, Arg)>)]) -> Option<Shape> {
    use VecBinOp as B;
    let e = parts[0].1;
    let (add, sub) = if e.is_float() { (B::FAdd, B::FSub) } else { (B::Add, B::Sub) };
    let mut m = 0;
    for (k, p) in parts.iter().enumerate() {
        match p.0 {
            _ if p.1 != e => return None,
            Shape::Bin(op) if op == add => {}
            Shape::Bin(op) if op == sub => m |= 1 << k,
            _ => return None,
        }
    }
    Some(Shape::AddSub(m))
}
