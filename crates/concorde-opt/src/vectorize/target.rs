//! Which vector instructions each target can lower. Every pass that creates a `Vec*` instruction asks here first: a back
//! end that meets one it has no lowering for gives up on the whole function.

use crate::OptTarget;
use crate::ir::{VecBinOp, VecElem, VecRedOp, VecUnOp};

/// One vector instruction, for [`supports`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VecOp {
    Bin(VecBinOp),
    Un(VecUnOp),
    /// `VecSplat`, `VecExtract`, `VecInsert`.
    Lane,
    /// `VecLow`
    Low,
    ReduceAdd,
    Reduce(VecRedOp),
    /// `VecConst`; the lane type has no effect.
    Const,
    AnyTrue,
    FirstTrue,
    Ext,
    Tbl,
}

/// Whether `target` lowers `op` on lanes of `elem`.
pub fn supports(target: OptTarget, op: VecOp, elem: VecElem) -> bool {
    match target {
        OptTarget::Arm64Macos | OptTarget::Arm64Linux => neon(op, elem),
        OptTarget::X86_64Linux => x64(op, elem, false),
        OptTarget::X86_64Macos => x64(op, elem, true),
    }
}

/// Lane types each operation is defined for at all (`ir.rs`).
fn defined(op: VecOp, elem: VecElem) -> bool {
    use VecBinOp as B;
    use VecUnOp as U;
    let float = elem.is_float();
    match op {
        VecOp::Bin(b) => match b {
            B::And | B::Or | B::Xor | B::CmEq | B::CmGtS | B::CmLtS | B::CmGeS | B::AddP => true,
            B::ZipLo | B::ZipHi | B::UnzipEven | B::UnzipOdd => true,
            B::FAdd | B::FSub | B::FMul | B::FDiv | B::FMin | B::FMax => float,
            B::FNarrow => elem == VecElem::F64,
            B::MulWideLoS | B::MulWideLoU | B::MulWideHiS | B::MulWideHiU => elem.widen().is_some(),
            _ => !float,
        },
        VecOp::Un(u) => match u {
            U::Abs | U::Neg | U::Not | U::Reverse => true,
            U::FSqrt | U::FltToIntS | U::FltToIntU => float,
            U::FExtLo | U::FExtHi => elem == VecElem::F32,
            U::Popcnt => elem == VecElem::I8,
            U::Bswap => !float && elem != VecElem::I8,
            U::IntToFltS | U::IntToFltU => matches!(elem, VecElem::I32 | VecElem::I64),
            U::ExtLoS | U::ExtLoU | U::ExtHiS | U::ExtHiU | U::AddPairsWideS | U::AddPairsWideU => {
                elem.widen().is_some()
            }
            // An immediate shift by the lane's bits or more has no meaning.
            U::ShlImm(n) | U::SShrImm(n) | U::UShrImm(n) => !float && (n as u32) < elem.bits(),
            U::Clz => !float,
        },
        VecOp::Reduce(_) => !float && elem != VecElem::I64,
        _ => true,
    }
}

fn neon(op: VecOp, elem: VecElem) -> bool {
    use VecBinOp as B;
    let no_i64 = matches!(
        op,
        VecOp::Bin(B::Mul | B::MinS | B::MaxS | B::MinU | B::MaxU | B::AbsDiffS | B::AbsDiffU)
            | VecOp::Un(VecUnOp::Clz)
    );
    defined(op, elem) && !(no_i64 && elem == VecElem::I64)
}

fn x64(op: VecOp, elem: VecElem, ssse3: bool) -> bool {
    use VecBinOp as B;
    use VecUnOp as U;
    let (i8, i16, i32, i64) = (elem == VecElem::I8, elem == VecElem::I16, elem == VecElem::I32, elem == VecElem::I64);
    defined(op, elem)
        && match op {
            VecOp::Bin(b) => match b {
                B::Add | B::Sub | B::And | B::Or | B::Xor | B::CmEq | B::CmGtS | B::CmLtS => true,
                B::FAdd | B::FSub | B::FMul | B::FDiv | B::FMin | B::FMax => true,
                B::Mul => !i8 && !i64,
                B::MinS | B::MaxS | B::MinU | B::MaxU | B::CmGtU => !i64,
                B::MulWideLoU | B::MulWideHiU => i16 || i32,
                B::MulWideLoS | B::MulWideHiS => i16 || (i32 && ssse3),
                _ => false,
            },
            VecOp::Un(u) => match u {
                U::Abs | U::Neg | U::Not => true,
                U::ShlImm(_) | U::SShrImm(_) | U::UShrImm(_) => !i8,
                _ => false,
            },
            VecOp::Lane | VecOp::ReduceAdd | VecOp::AnyTrue | VecOp::FirstTrue => true,
            VecOp::Tbl => ssse3,
            _ => false,
        }
}
