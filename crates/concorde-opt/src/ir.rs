//! Typed SSA Intermediate Representation (`SsaFn`) and shared dominator tree (`DomTree`) for `concorde-opt`.
//!
//! All optimization passes (`sroa`, `mem2reg`, `sccp`, `gvn`, `mem_opt`, `loop_opt`, `inline`, `layout`) and the
//! native ARM64 backend (`isel`, `regalloc`, `peep_a64`, `emit_a64`) operate directly on these compact types.

use concorde_codegen::opcodes::*;

/// SSA value identifier, indexing into [`SsaFn::val_ty`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Val(pub u32);

impl Val {
    pub const INVALID: Val = Val(u32::MAX);

    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    #[inline]
    pub const fn is_valid(self) -> bool {
        self.0 != u32::MAX
    }
}

/// Basic block identifier, indexing into [`SsaFn::blocks`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BlockId(pub u32);

impl BlockId {
    pub const ENTRY: BlockId = BlockId(0);
    pub const INVALID: BlockId = BlockId(u32::MAX);

    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Stack object identifier, indexing into [`SsaFn::slots`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SlotId(pub u32);

impl SlotId {
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Compact SSA value type (matches `concorde-codegen` `TY_*` plus `V128` for 128-bit ARM64 NEON vectors).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Ty {
    I8 = 0,
    I16 = 1,
    I32 = 2,
    I64 = 3,
    I128 = 4,
    F32 = 5,
    F64 = 6,
    Ptr = 7,
    /// 128-bit SIMD vector (`v0..v31` / `q0..q31` on ARM64 NEON).
    V128 = 8,
}

impl Ty {
    #[inline]
    pub const fn from_ir(ty: u8) -> Self {
        match ty {
            TY_I8 => Ty::I8,
            TY_I16 => Ty::I16,
            TY_I32 => Ty::I32,
            TY_I64 => Ty::I64,
            TY_I128 => Ty::I128,
            TY_F32 => Ty::F32,
            TY_F64 => Ty::F64,
            TY_PTR => Ty::Ptr,
            _ => Ty::I64,
        }
    }

    #[inline]
    pub const fn to_ir(self) -> u8 {
        match self {
            Ty::I8 => TY_I8,
            Ty::I16 => TY_I16,
            Ty::I32 => TY_I32,
            Ty::I64 => TY_I64,
            Ty::I128 => TY_I128,
            Ty::F32 => TY_F32,
            Ty::F64 => TY_F64,
            Ty::Ptr => TY_PTR,
            Ty::V128 => TY_I128,
        }
    }

    #[inline]
    pub const fn log2(self) -> u8 {
        match self {
            Ty::I8 => 0,
            Ty::I16 => 1,
            Ty::I32 | Ty::F32 => 2,
            Ty::I64 | Ty::F64 | Ty::Ptr => 3,
            Ty::I128 | Ty::V128 => 4,
        }
    }

    #[inline]
    pub const fn bytes(self) -> u32 {
        1u32 << self.log2()
    }

    #[inline]
    pub const fn bits(self) -> u32 {
        self.bytes() * 8
    }

    #[inline]
    pub const fn mask_u64(self) -> u64 {
        match self {
            Ty::I8 => 0xFF,
            Ty::I16 => 0xFFFF,
            Ty::I32 | Ty::F32 => 0xFFFF_FFFF,
            _ => u64::MAX,
        }
    }

    #[inline]
    pub const fn is_int(self) -> bool {
        matches!(self, Ty::I8 | Ty::I16 | Ty::I32 | Ty::I64 | Ty::I128 | Ty::Ptr)
    }

    #[inline]
    pub const fn is_scalar_gpr(self) -> bool {
        matches!(self, Ty::I8 | Ty::I16 | Ty::I32 | Ty::I64 | Ty::Ptr)
    }

    #[inline]
    pub const fn is_float(self) -> bool {
        matches!(self, Ty::F32 | Ty::F64)
    }

    #[inline]
    pub const fn is_vec(self) -> bool {
        matches!(self, Ty::V128)
    }

    #[inline]
    pub const fn is_64(self) -> bool {
        matches!(self, Ty::I64 | Ty::Ptr | Ty::F64)
    }
}

/// Stack allocation object within an [`SsaFn`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StackSlot {
    pub size: u32,
    pub align: u32,
    /// Original `ModuleBuf` frame offset (`u32::MAX` for synthetic/inlined/split slots).
    pub orig_off: u32,
    /// True if an address into this slot escapes (`StackAddr` used by non-direct op, call, or store).
    pub escaped: bool,
    /// True once eliminated by SROA or promoted to SSA registers by Mem2Reg.
    pub dead: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IntBinOp {
    Add,
    Sub,
    Mul,
    UDiv,
    SDiv,
    URem,
    SRem,
    And,
    Or,
    Xor,
    Shl,
    LShr,
    AShr,
    MulHU,
    MulHS,
    Ror,
}

impl IntBinOp {
    /// A quotient or a remainder.
    pub fn divides(self) -> bool {
        matches!(self, IntBinOp::UDiv | IntBinOp::URem | IntBinOp::SDiv | IntBinOp::SRem)
    }

    /// Whether `x op imm` can stop the program for some `x`: a division by 0, and a signed one by -1, because x86-64 traps
    /// on `MIN / -1` too. Such an instruction runs only where the program runs it.
    pub fn may_trap_by(self, ty: Ty, imm: u64) -> bool {
        let imm = imm & ty.mask_u64();
        // (128 bits are divided by a call, says the verifier. A `u64` could not tell -1 from 2^64 - 1 there.)
        debug_assert!(ty != Ty::I128 || !self.divides(), "a division of 128 bits");
        match self {
            IntBinOp::UDiv | IntBinOp::URem => imm == 0,
            IntBinOp::SDiv | IntBinOp::SRem => imm == 0 || imm == ty.mask_u64(),
            _ => false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IntUnOp {
    Neg,
    Not,
    Clz,
    Rbit,
    Bswap,
    /// The number of set bits, of an `I32` or `I64`. Only for targets that have an instruction for it (`idiom.rs`).
    Popcnt,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FltBinOp {
    FAdd,
    FSub,
    FMul,
    FDiv,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FltUnOp {
    FNeg,
    FSqrt,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ICmpOp {
    Eq,
    Ne,
    ULt,
    ULe,
    UGt,
    UGe,
    SLt,
    SLe,
    SGt,
    SGe,
}

impl ICmpOp {
    #[inline]
    pub const fn invert(self) -> Self {
        match self {
            ICmpOp::Eq => ICmpOp::Ne,
            ICmpOp::Ne => ICmpOp::Eq,
            ICmpOp::ULt => ICmpOp::UGe,
            ICmpOp::ULe => ICmpOp::UGt,
            ICmpOp::UGt => ICmpOp::ULe,
            ICmpOp::UGe => ICmpOp::ULt,
            ICmpOp::SLt => ICmpOp::SGe,
            ICmpOp::SLe => ICmpOp::SGt,
            ICmpOp::SGt => ICmpOp::SLe,
            ICmpOp::SGe => ICmpOp::SLt,
        }
    }

    #[inline]
    pub const fn swap(self) -> Self {
        match self {
            ICmpOp::Eq => ICmpOp::Eq,
            ICmpOp::Ne => ICmpOp::Ne,
            ICmpOp::ULt => ICmpOp::UGt,
            ICmpOp::ULe => ICmpOp::UGe,
            ICmpOp::UGt => ICmpOp::ULt,
            ICmpOp::UGe => ICmpOp::ULe,
            ICmpOp::SLt => ICmpOp::SGt,
            ICmpOp::SLe => ICmpOp::SGe,
            ICmpOp::SGt => ICmpOp::SLt,
            ICmpOp::SGe => ICmpOp::SLe,
        }
    }

    #[inline]
    pub const fn is_signed(self) -> bool {
        matches!(self, ICmpOp::SLt | ICmpOp::SLe | ICmpOp::SGt | ICmpOp::SGe)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FCmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OvfOp {
    AddU,
    AddS,
    SubU,
    SubS,
    MulU,
    MulS,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AtomicRmwOp {
    Xchg,
    Add,
    Sub,
    And,
    Or,
    Xor,
    SMax,
    SMin,
    UMax,
    UMin,
    Nand,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum AtomicOrd {
    Relaxed = 0,
    Acquire = 1,
    Release = 2,
    AcqRel = 3,
}

impl AtomicOrd {
    #[inline]
    pub const fn from_ir(v: u8) -> Self {
        match v & 3 {
            0 => AtomicOrd::Relaxed,
            1 => AtomicOrd::Acquire,
            2 => AtomicOrd::Release,
            _ => AtomicOrd::AcqRel,
        }
    }
}

/// Lane type of an operation on [`Ty::V128`] values. A `V128` value itself has no lane type: every vector instruction
/// says how it reads its operands. Lane 0 is the lowest-addressed one in memory (the least significant bits).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VecElem {
    I8,
    I16,
    I32,
    I64,
    F32,
    F64,
}

impl VecElem {
    #[inline]
    pub const fn lanes(self) -> u8 {
        match self {
            VecElem::I8 => 16,
            VecElem::I16 => 8,
            VecElem::I32 | VecElem::F32 => 4,
            VecElem::I64 | VecElem::F64 => 2,
        }
    }

    #[inline]
    pub const fn scalar_ty(self) -> Ty {
        match self {
            VecElem::I8 => Ty::I8,
            VecElem::I16 => Ty::I16,
            VecElem::I32 => Ty::I32,
            VecElem::I64 => Ty::I64,
            VecElem::F32 => Ty::F32,
            VecElem::F64 => Ty::F64,
        }
    }

    #[inline]
    pub const fn bits(self) -> u32 {
        self.scalar_ty().bits()
    }

    #[inline]
    pub const fn is_float(self) -> bool {
        matches!(self, VecElem::F32 | VecElem::F64)
    }

    /// The lane type of a scalar type (`Ptr` as `I64`); `None` for the 128-bit types.
    #[inline]
    pub const fn of(ty: Ty) -> Option<VecElem> {
        Some(match ty {
            Ty::I8 => VecElem::I8,
            Ty::I16 => VecElem::I16,
            Ty::I32 => VecElem::I32,
            Ty::I64 | Ty::Ptr => VecElem::I64,
            Ty::F32 => VecElem::F32,
            Ty::F64 => VecElem::F64,
            Ty::I128 | Ty::V128 => return None,
        })
    }

    /// The integer lane type of the same width.
    #[inline]
    pub const fn to_int(self) -> VecElem {
        match self {
            VecElem::F32 => VecElem::I32,
            VecElem::F64 => VecElem::I64,
            e => e,
        }
    }

    /// The integer lane type of twice the width (`None` for 64-bit lanes).
    #[inline]
    pub const fn widen(self) -> Option<VecElem> {
        match self {
            VecElem::I8 => Some(VecElem::I16),
            VecElem::I16 => Some(VecElem::I32),
            VecElem::I32 => Some(VecElem::I64),
            _ => None,
        }
    }
}

/// Lane-wise operations on two vectors. Below, `n` is the number of lanes of `elem`, `a` and `b` are `lhs` and `rhs`.
/// Integer arithmetic wraps. Which operation a target can lower at which `elem` is what `vectorize::target::supports`
/// says; a pass must ask it before it creates one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VecBinOp {
    Add,
    Sub,
    Mul,
    /// Bitwise; `elem` has no effect.
    And,
    Or,
    Xor,
    MinS,
    MaxS,
    MinU,
    MaxU,
    /// Comparisons give a mask: every bit of a lane set when it holds, clear when not. With a floating-point `elem`
    /// they are IEEE comparisons (false when either side is NaN), whatever the `S` in the name says.
    CmEq,
    CmGtS,
    CmLtS,
    CmGtU,
    /// `a >= b`, signed or floating-point.
    CmGeS,
    /// `a >= b`, unsigned.
    CmGeU,
    FAdd,
    FSub,
    FMul,
    FDiv,
    /// The smaller lane; unspecified which operand is the result when either is NaN or both are zeros.
    FMin,
    FMax,
    /// Pairwise sums, integer or floating-point: `[a0+a1, a2+a3, .., b0+b1, b2+b3, ..]`.
    AddP,
    /// Full products of the low halves: `dst` has `n/2` lanes of twice the width, lane `i` = `a[i] * b[i]` with both
    /// sign-extended (`S`) or zero-extended (`U`). `elem` is the narrow type: `I8`, `I16` or `I32`.
    MulWideLoS,
    MulWideLoU,
    /// Full products of the high halves: lane `i` = `a[n/2 + i] * b[n/2 + i]`.
    MulWideHiS,
    MulWideHiU,
    /// Interleaves the low halves: `[a0, b0, a1, b1, ..]`.
    ZipLo,
    /// Interleaves the high halves: `[a(n/2), b(n/2), a(n/2+1), ..]`.
    ZipHi,
    /// Even lanes of both: `[a0, a2, .., b0, b2, ..]`. On integers of twice the width this is truncation of the lanes
    /// of `a`, then those of `b`.
    UnzipEven,
    /// Odd lanes of both: `[a1, a3, .., b1, b3, ..]`.
    UnzipOdd,
    /// Shifts each lane of `a` by the same lane of `b`, taken modulo the lane's bits (as the scalar shifts do).
    Shl,
    LShr,
    AShr,
    /// `|a - b|` of unsigned / signed lanes, computed without overflow and then truncated to the lane.
    AbsDiffU,
    AbsDiffS,
    /// `a + b` / `a - b` clamped to the lane type's range.
    AddSatS,
    AddSatU,
    SubSatS,
    SubSatU,
    /// Unsigned rounding average `((a + b + 1) >> 1)` (`urhadd` on ARM64, `pavgb`/`pavgw` on x86_64).
    AvgU,
    /// Pairwise unsigned×signed byte multiply-add with signed `i16` saturation (`pmaddubsw`, `elem = I8`).
    MaddUbs,
    /// Pairwise signed `i16` multiply-add into wrapping `i32` lanes (`pmaddwd`, `elem = I16`).
    MaddWd,
    /// High half of unsigned widening lane product `((a * b) >> bits)` (`pmulhuw`, `elem = I16`).
    MulHiU,
    /// `F64` lanes of `a` then `b` rounded to `F32` (to nearest even): `[a0, a1, b0, b1]`. `elem` is `F64`.
    FNarrow,
}

/// Lane-wise operations on one vector `a` with `n` lanes of `elem`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VecUnOp {
    /// Integer (wrapping: `|MIN| = MIN`) or floating-point (clears the sign bit).
    Abs,
    Neg,
    /// Bitwise; `elem` has no effect.
    Not,
    ShlImm(u8),
    SShrImm(u8),
    UShrImm(u8),
    /// The low `n/2` lanes sign-extended (`S`) or zero-extended (`U`) to twice the width. `elem` is the narrow type.
    ExtLoS,
    ExtLoU,
    /// The high `n/2` lanes, extended likewise.
    ExtHiS,
    ExtHiU,
    /// The low / high two `F32` lanes as `F64`. `elem` is `F32`.
    FExtLo,
    FExtHi,
    /// Number of set bits of each byte. `elem` is `I8`.
    Popcnt,
    /// Pairwise sums without overflow: `n/2` lanes of twice the width, lane `i` = `a[2i] + a[2i+1]`, both
    /// sign-extended / zero-extended first. `elem` is the narrow type.
    AddPairsWideS,
    AddPairsWideU,
    /// Square root of floating-point lanes, correctly rounded.
    FSqrt,
    /// All lanes in reverse order.
    Reverse,
    /// Leading zero bits of each lane (the lane's width for zero).
    Clz,
    /// Reverses the bytes of each lane (`I16`, `I32`, `I64`).
    Bswap,
    /// Integer lanes to floating-point lanes of the same width, to nearest even. `elem` is `I32` or `I64`.
    IntToFltS,
    IntToFltU,
    /// Floating-point lanes to integers of the same width as Rust's `as` does it: toward zero, clamped to the integer
    /// type's range, NaN to 0. `elem` is `F32` or `F64`.
    FltToIntS,
    FltToIntU,
}

/// What [`Inst::VecReduce`] computes from all lanes of a vector.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VecRedOp {
    MinS,
    MaxS,
    MinU,
    MaxU,
}

/// Global symbol address target for [`Inst::GlobalAddr`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GlobalKind {
    Data(u32),
    Rodata(u32),
    Func(u32),
    ExtDataGot(u32),
    Tls(u32),
}

/// Exact AAPCS64 / Concorde ABI location for parameters, call arguments, and return values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AbiReg {
    /// General-purpose register `x0..=x7` (or `x8` for C indirect `sret` pointer).
    Gpr(u8),
    /// Sign-extended narrow integer (`I8`/`I16`) passed in `x0..=x7` (`OP_ARGS`).
    GprSext(u8),
    /// Floating-point/SIMD register `s0..=s7` / `d0..=d7`.
    Fpr(u8),
    /// Stack argument at byte offset `off` (`[sp, #off]` at call site, `[x29, #16 + off]` at callee entry).
    /// `packed = true` uses natural-width load/store (Apple ARM64 packed C stack args).
    Stack { off: u32, packed: bool },
}

/// Call target for [`CallInfo`] and [`Terminator::TailCall`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CallTarget {
    Direct(u32),
    Ext(u32),
    Indirect(Val),
}

/// Full ABI-exact call description (boxed inside [`Inst::Call`] to keep `Inst` small).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CallInfo {
    pub target: CallTarget,
    /// Arguments in exact ABI locations `(AbiReg, Ty, Val)`.
    pub args: Vec<(AbiReg, Ty, Val)>,
    /// Return captures `(AbiReg, Ty, Val)` (0, 1, or 2 entries: e.g. `Gpr(0)`, `Gpr(1)`, or `Fpr(0)`).
    pub rets: Vec<(AbiReg, Ty, Val)>,
    /// Optional unwinding landing pad block.
    pub lpad: Option<BlockId>,
    /// True if `lpad` is a `catch_unwind` pad (`LPAD_CATCH`), false for cleanup pad.
    pub lpad_catch: bool,
}

/// SSA Phi node at the top of a basic block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Phi {
    pub dst: Val,
    pub ty: Ty,
    pub args: Vec<(BlockId, Val)>,
}

/// Typed SSA instruction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Inst {
    Const { dst: Val, ty: Ty, val: u64 },
    Const128 { dst: Val, lo: u64, hi: u64 },
    Copy { dst: Val, ty: Ty, src: Val },
    Param { dst: Val, ty: Ty, reg: AbiReg },
    StackAddr { dst: Val, slot: SlotId, off: i32 },
    GlobalAddr { dst: Val, kind: GlobalKind },
    ParamAddr { dst: Val, off: u32 },

    IntBin { dst: Val, ty: Ty, op: IntBinOp, lhs: Val, rhs: Val },
    IntBinImm { dst: Val, ty: Ty, op: IntBinOp, lhs: Val, imm: u64 },
    IntUn { dst: Val, ty: Ty, op: IntUnOp, src: Val },
    FltBin { dst: Val, ty: Ty, op: FltBinOp, lhs: Val, rhs: Val },
    FltUn { dst: Val, ty: Ty, op: FltUnOp, src: Val },
    /// `dst = acc +/- lhs * rhs` (integer or floating-point fused multiply-add/sub).
    MAdd { dst: Val, ty: Ty, lhs: Val, rhs: Val, acc: Val, is_sub: bool },

    ICmp { dst: Val, ty: Ty, op: ICmpOp, lhs: Val, rhs: Val },
    ICmpImm { dst: Val, ty: Ty, op: ICmpOp, lhs: Val, imm: u64 },
    FCmp { dst: Val, ty: Ty, op: FCmpOp, lhs: Val, rhs: Val },
    /// `dst = (cond != 0) ? tval : fval`.
    Select { dst: Val, ty: Ty, cond: Val, tval: Val, fval: Val },

    ZExt { dst: Val, dst_ty: Ty, src_ty: Ty, src: Val },
    SExt { dst: Val, dst_ty: Ty, src_ty: Ty, src: Val },
    Trunc { dst: Val, dst_ty: Ty, src_ty: Ty, src: Val },
    IntToFlt { dst: Val, dst_ty: Ty, src_ty: Ty, signed: bool, src: Val },
    FltToInt { dst: Val, dst_ty: Ty, src_ty: Ty, signed: bool, src: Val },
    FpExt { dst: Val, src: Val },
    FpTrunc { dst: Val, src: Val },
    /// Same-width bit reinterpret (e.g. `I64 <-> F64`, `I32 <-> F32`).
    Bitcast { dst: Val, dst_ty: Ty, src: Val },

    /// Overflow-checked arithmetic producing `(dst_val: ty, dst_ovf: I8)`.
    IntOvf { dst_val: Val, dst_ovf: Val, ty: Ty, op: OvfOp, lhs: Val, rhs: Val },

    /// `dst = base + (idx << scale)` (`scale in 0..=4`), inside of an object ([`Inst::address_step`]).
    PtrIdx { dst: Val, base: Val, idx: Val, scale: u8 },
    Load { dst: Val, ty: Ty, ptr: Val, off: i32 },
    LoadIdx { dst: Val, ty: Ty, base: Val, idx: Val, scale: u8 },
    Store { ty: Ty, ptr: Val, off: i32, val: Val },
    StoreIdx { ty: Ty, base: Val, idx: Val, scale: u8, val: Val },

    /// Direct stack-slot load/store/copy (primary targets for `sroa` and `mem2reg`).
    SlotLoad { dst: Val, ty: Ty, slot: SlotId, off: u32 },
    SlotStore { ty: Ty, slot: SlotId, off: u32, val: Val },
    SlotCopy { dst_slot: SlotId, dst_off: u32, src_slot: SlotId, src_off: u32, len: u32 },
    MemCpy { dst: Val, src: Val, len: u32 },

    Call(Box<CallInfo>),

    AtomicLoad { dst: Val, ty: Ty, ord: AtomicOrd, ptr: Val },
    AtomicStore { ty: Ty, ord: AtomicOrd, ptr: Val, val: Val },
    AtomicRmw { dst: Val, ty: Ty, op: AtomicRmwOp, ord: AtomicOrd, ptr: Val, val: Val },
    AtomicCas { dst_old: Val, dst_ok: Val, ty: Ty, ord: AtomicOrd, ptr: Val, expected: Val, desired: Val },
    Fence { ord: AtomicOrd },
    /// Non-faulting software cache prefetch hint (`ptr + off`, `write` = RFO/store intent, `locality`: `0`=Stream,
    /// `1`=L1Keep, `2`=L2Keep, `3`=L3Keep). Preserved by DCE (`has_side_effects == true`), does not read/write memory.
    Prefetch { ptr: Val, off: i32, write: bool, locality: u8 },

    // 128-bit SIMD instructions (produced by `vectorize`, lowered by both back ends). Every vector value is a `V128`.
    /// Every lane = the scalar `src` (its low `elem` bits).
    VecSplat { dst: Val, elem: VecElem, src: Val },
    /// The constant whose lanes 0 and 1 of `I64` are `lo` and `hi`.
    VecConst { dst: Val, lo: u64, hi: u64 },
    /// 16 bytes at `ptr + off`, with no alignment requirement.
    VecLoad { dst: Val, ptr: Val, off: i32 },
    VecStore { ptr: Val, off: i32, val: Val },
    VecBin { dst: Val, elem: VecElem, op: VecBinOp, lhs: Val, rhs: Val },
    VecUn { dst: Val, elem: VecElem, op: VecUnOp, src: Val },
    /// Per-bit select (`bsl`): `dst = (mask & tval) | (!mask & fval)`.
    VecBsl { dst: Val, mask: Val, tval: Val, fval: Val },
    VecExtract { dst: Val, dst_ty: Ty, elem: VecElem, vec: Val, lane: u8 },
    VecInsert { dst: Val, elem: VecElem, vec: Val, lane: u8, val: Val },
    /// Lane 0 of `dst` = `val`. The other lanes are undefined: nothing that anybody sees may depend on them.
    VecLow { dst: Val, elem: VecElem, val: Val },
    /// Wrapping sum of all integer lanes of `vec` as a scalar of type `dst_ty` = `elem`'s type (floating-point lanes
    /// are added pairwise, which is not the order of a scalar loop).
    VecReduceAdd { dst: Val, dst_ty: Ty, elem: VecElem, vec: Val },
    /// The smallest or largest integer lane of `vec` as a scalar of `elem`'s type (`I8`, `I16` or `I32`).
    VecReduce { dst: Val, elem: VecElem, op: VecRedOp, vec: Val },
    /// `dst: I64` = 0 when no bit of `vec` is set, else some other value that depends on the target: only compare it
    /// with 0.
    VecAnyTrue { dst: Val, vec: Val },
    /// `dst: I64` = index of the lowest lane of `elem` that is set in `mask`, or the number of lanes when none is.
    /// Every lane of `mask` must be all ones or all zeros.
    VecFirstTrue { dst: Val, elem: VecElem, mask: Val },
    /// The 16 bytes that start at byte `amt` (0..=15) of the 32 bytes `lo` then `hi`.
    VecExt { dst: Val, lo: Val, hi: Val, amt: u8 },
    /// Byte lookup: byte `i` of `dst` = byte `idx[i]` of `table`, or 0 when `idx[i] >= 16`.
    VecTbl { dst: Val, table: Val, idx: Val },
}

impl Inst {
    /// `(result, base)` of a step inside of the object that `base` points into, or to its end: Rust's `ptr::add`, a field,
    /// an element. No object ends at address 0, so the result is not 0 if `base` is not (nor, if a pass has swapped the
    /// operands of an `IntBin`, if the distance is not). This is the one rule for it, in `gvn` and in the interpreter:
    /// `PtrIdx`, and additions of type `Ptr`. Arithmetic that may leave the object (`wrapping_add`, sums of addresses) has
    /// type `I64`, and no pass may turn it into one of these.
    #[inline]
    pub fn address_step(&self) -> Option<(Val, Val)> {
        match *self {
            Inst::PtrIdx { dst, base, .. }
            | Inst::IntBinImm { dst, ty: Ty::Ptr, op: IntBinOp::Add, lhs: base, .. }
            | Inst::IntBin { dst, ty: Ty::Ptr, op: IntBinOp::Add, lhs: base, .. }
            | Inst::MAdd { dst, ty: Ty::Ptr, acc: base, is_sub: false, .. } => Some((dst, base)),
            _ => None,
        }
    }

    /// Primary single output value, if any (`None` for multi-output `IntOvf`/`AtomicCas`/`Call` and stores).
    #[inline]
    pub fn dst(&self) -> Option<Val> {
        match *self {
            Inst::Const { dst, .. }
            | Inst::Const128 { dst, .. }
            | Inst::Copy { dst, .. }
            | Inst::Param { dst, .. }
            | Inst::StackAddr { dst, .. }
            | Inst::GlobalAddr { dst, .. }
            | Inst::ParamAddr { dst, .. }
            | Inst::IntBin { dst, .. }
            | Inst::IntBinImm { dst, .. }
            | Inst::IntUn { dst, .. }
            | Inst::FltBin { dst, .. }
            | Inst::FltUn { dst, .. }
            | Inst::MAdd { dst, .. }
            | Inst::ICmp { dst, .. }
            | Inst::ICmpImm { dst, .. }
            | Inst::FCmp { dst, .. }
            | Inst::Select { dst, .. }
            | Inst::ZExt { dst, .. }
            | Inst::SExt { dst, .. }
            | Inst::Trunc { dst, .. }
            | Inst::IntToFlt { dst, .. }
            | Inst::FltToInt { dst, .. }
            | Inst::FpExt { dst, .. }
            | Inst::FpTrunc { dst, .. }
            | Inst::Bitcast { dst, .. }
            | Inst::PtrIdx { dst, .. }
            | Inst::Load { dst, .. }
            | Inst::LoadIdx { dst, .. }
            | Inst::SlotLoad { dst, .. }
            | Inst::AtomicLoad { dst, .. }
            | Inst::AtomicRmw { dst, .. }
            | Inst::VecSplat { dst, .. }
            | Inst::VecLoad { dst, .. }
            | Inst::VecBin { dst, .. }
            | Inst::VecUn { dst, .. }
            | Inst::VecBsl { dst, .. }
            | Inst::VecExtract { dst, .. }
            | Inst::VecInsert { dst, .. }
            | Inst::VecLow { dst, .. }
            | Inst::VecReduceAdd { dst, .. }
            | Inst::VecConst { dst, .. }
            | Inst::VecReduce { dst, .. }
            | Inst::VecAnyTrue { dst, .. }
            | Inst::VecFirstTrue { dst, .. }
            | Inst::VecExt { dst, .. }
            | Inst::VecTbl { dst, .. } => Some(dst),
            _ => None,
        }
    }

    /// Calls `f` for every SSA value defined by this instruction (0, 1, or multiple for `IntOvf`/`AtomicCas`/`Call`).
    pub fn for_each_def(&self, mut f: impl FnMut(Val)) {
        match self {
            Inst::IntOvf { dst_val, dst_ovf, .. } => {
                f(*dst_val);
                f(*dst_ovf);
            }
            Inst::AtomicCas { dst_old, dst_ok, .. } => {
                f(*dst_old);
                f(*dst_ok);
            }
            Inst::Call(ci) => {
                for &(_, _, v) in &ci.rets {
                    f(v);
                }
            }
            other => {
                if let Some(d) = other.dst() {
                    f(d);
                }
            }
        }
    }

    /// Rewrites every SSA value defined by this instruction in-place.
    pub fn remap_defs(&mut self, mut f: impl FnMut(&mut Val)) {
        match self {
            Inst::IntOvf { dst_val: a, dst_ovf: b, .. } | Inst::AtomicCas { dst_old: a, dst_ok: b, .. } => {
                f(a);
                f(b);
            }
            Inst::Call(ci) => ci.rets.iter_mut().for_each(|r| f(&mut r.2)),
            Inst::Const { dst, .. }
            | Inst::Const128 { dst, .. }
            | Inst::Copy { dst, .. }
            | Inst::Param { dst, .. }
            | Inst::StackAddr { dst, .. }
            | Inst::GlobalAddr { dst, .. }
            | Inst::ParamAddr { dst, .. }
            | Inst::IntBin { dst, .. }
            | Inst::IntBinImm { dst, .. }
            | Inst::IntUn { dst, .. }
            | Inst::FltBin { dst, .. }
            | Inst::FltUn { dst, .. }
            | Inst::MAdd { dst, .. }
            | Inst::ICmp { dst, .. }
            | Inst::ICmpImm { dst, .. }
            | Inst::FCmp { dst, .. }
            | Inst::Select { dst, .. }
            | Inst::ZExt { dst, .. }
            | Inst::SExt { dst, .. }
            | Inst::Trunc { dst, .. }
            | Inst::IntToFlt { dst, .. }
            | Inst::FltToInt { dst, .. }
            | Inst::FpExt { dst, .. }
            | Inst::FpTrunc { dst, .. }
            | Inst::Bitcast { dst, .. }
            | Inst::PtrIdx { dst, .. }
            | Inst::Load { dst, .. }
            | Inst::LoadIdx { dst, .. }
            | Inst::SlotLoad { dst, .. }
            | Inst::AtomicLoad { dst, .. }
            | Inst::AtomicRmw { dst, .. }
            | Inst::VecSplat { dst, .. }
            | Inst::VecLoad { dst, .. }
            | Inst::VecBin { dst, .. }
            | Inst::VecUn { dst, .. }
            | Inst::VecBsl { dst, .. }
            | Inst::VecExtract { dst, .. }
            | Inst::VecInsert { dst, .. }
            | Inst::VecLow { dst, .. }
            | Inst::VecReduceAdd { dst, .. }
            | Inst::VecConst { dst, .. }
            | Inst::VecReduce { dst, .. }
            | Inst::VecAnyTrue { dst, .. }
            | Inst::VecFirstTrue { dst, .. }
            | Inst::VecExt { dst, .. }
            | Inst::VecTbl { dst, .. } => f(dst),
            Inst::Store { .. }
            | Inst::StoreIdx { .. }
            | Inst::SlotStore { .. }
            | Inst::SlotCopy { .. }
            | Inst::MemCpy { .. }
            | Inst::AtomicStore { .. }
            | Inst::Fence { .. }
            | Inst::Prefetch { .. }
            | Inst::VecStore { .. } => {}
        }
    }

    /// Calls `f` for every SSA value read by this instruction.
    pub fn for_each_use(&self, mut f: impl FnMut(Val)) {
        match self {
            Inst::Const { .. }
            | Inst::Const128 { .. }
            | Inst::VecConst { .. }
            | Inst::Param { .. }
            | Inst::StackAddr { .. }
            | Inst::GlobalAddr { .. }
            | Inst::ParamAddr { .. }
            | Inst::SlotLoad { .. }
            | Inst::SlotCopy { .. }
            | Inst::Fence { .. } => {}
            Inst::Copy { src, .. }
            | Inst::IntBinImm { lhs: src, .. }
            | Inst::IntUn { src, .. }
            | Inst::FltUn { src, .. }
            | Inst::ICmpImm { lhs: src, .. }
            | Inst::ZExt { src, .. }
            | Inst::SExt { src, .. }
            | Inst::Trunc { src, .. }
            | Inst::IntToFlt { src, .. }
            | Inst::FltToInt { src, .. }
            | Inst::FpExt { src, .. }
            | Inst::FpTrunc { src, .. }
            | Inst::Bitcast { src, .. }
            | Inst::Load { ptr: src, .. }
            | Inst::Prefetch { ptr: src, .. }
            | Inst::SlotStore { val: src, .. }
            | Inst::AtomicLoad { ptr: src, .. }
            | Inst::VecSplat { src, .. }
            | Inst::VecLow { val: src, .. }
            | Inst::VecLoad { ptr: src, .. }
            | Inst::VecUn { src, .. }
            | Inst::VecExtract { vec: src, .. }
            | Inst::VecReduceAdd { vec: src, .. }
            | Inst::VecReduce { vec: src, .. }
            | Inst::VecAnyTrue { vec: src, .. }
            | Inst::VecFirstTrue { mask: src, .. } => f(*src),
            Inst::IntBin { lhs, rhs, .. }
            | Inst::FltBin { lhs, rhs, .. }
            | Inst::ICmp { lhs, rhs, .. }
            | Inst::FCmp { lhs, rhs, .. }
            | Inst::IntOvf { lhs, rhs, .. }
            | Inst::PtrIdx { base: lhs, idx: rhs, .. }
            | Inst::LoadIdx { base: lhs, idx: rhs, .. }
            | Inst::Store { ptr: lhs, val: rhs, .. }
            | Inst::MemCpy { dst: lhs, src: rhs, .. }
            | Inst::AtomicStore { ptr: lhs, val: rhs, .. }
            | Inst::AtomicRmw { ptr: lhs, val: rhs, .. }
            | Inst::VecStore { ptr: lhs, val: rhs, .. }
            | Inst::VecBin { lhs, rhs, .. }
            | Inst::VecInsert { vec: lhs, val: rhs, .. }
            | Inst::VecExt { lo: lhs, hi: rhs, .. }
            | Inst::VecTbl { table: lhs, idx: rhs, .. } => {
                f(*lhs);
                f(*rhs);
            }
            Inst::MAdd { lhs, rhs, acc, .. } => {
                f(*lhs);
                f(*rhs);
                f(*acc);
            }
            Inst::Select { cond, tval, fval, .. } => {
                f(*cond);
                f(*tval);
                f(*fval);
            }
            Inst::StoreIdx { base, idx, val, .. } => {
                f(*base);
                f(*idx);
                f(*val);
            }
            Inst::AtomicCas { ptr, expected, desired, .. } => {
                f(*ptr);
                f(*expected);
                f(*desired);
            }
            Inst::VecBsl { mask, tval, fval, .. } => {
                f(*mask);
                f(*tval);
                f(*fval);
            }
            Inst::Call(ci) => {
                if let CallTarget::Indirect(v) = ci.target {
                    f(v);
                }
                for &(_, _, v) in &ci.args {
                    f(v);
                }
            }
        }
    }

    /// Rewrites every SSA value read by this instruction in-place.
    pub fn remap_uses(&mut self, mut f: impl FnMut(&mut Val)) {
        match self {
            Inst::Const { .. }
            | Inst::Const128 { .. }
            | Inst::VecConst { .. }
            | Inst::Param { .. }
            | Inst::StackAddr { .. }
            | Inst::GlobalAddr { .. }
            | Inst::ParamAddr { .. }
            | Inst::SlotLoad { .. }
            | Inst::SlotCopy { .. }
            | Inst::Fence { .. } => {}
            Inst::Copy { src, .. }
            | Inst::IntBinImm { lhs: src, .. }
            | Inst::IntUn { src, .. }
            | Inst::FltUn { src, .. }
            | Inst::ICmpImm { lhs: src, .. }
            | Inst::ZExt { src, .. }
            | Inst::SExt { src, .. }
            | Inst::Trunc { src, .. }
            | Inst::IntToFlt { src, .. }
            | Inst::FltToInt { src, .. }
            | Inst::FpExt { src, .. }
            | Inst::FpTrunc { src, .. }
            | Inst::Bitcast { src, .. }
            | Inst::Load { ptr: src, .. }
            | Inst::Prefetch { ptr: src, .. }
            | Inst::SlotStore { val: src, .. }
            | Inst::AtomicLoad { ptr: src, .. }
            | Inst::VecSplat { src, .. }
            | Inst::VecLow { val: src, .. }
            | Inst::VecLoad { ptr: src, .. }
            | Inst::VecUn { src, .. }
            | Inst::VecExtract { vec: src, .. }
            | Inst::VecReduceAdd { vec: src, .. }
            | Inst::VecReduce { vec: src, .. }
            | Inst::VecAnyTrue { vec: src, .. }
            | Inst::VecFirstTrue { mask: src, .. } => f(src),
            Inst::IntBin { lhs, rhs, .. }
            | Inst::FltBin { lhs, rhs, .. }
            | Inst::ICmp { lhs, rhs, .. }
            | Inst::FCmp { lhs, rhs, .. }
            | Inst::IntOvf { lhs, rhs, .. }
            | Inst::PtrIdx { base: lhs, idx: rhs, .. }
            | Inst::LoadIdx { base: lhs, idx: rhs, .. }
            | Inst::Store { ptr: lhs, val: rhs, .. }
            | Inst::MemCpy { dst: lhs, src: rhs, .. }
            | Inst::AtomicStore { ptr: lhs, val: rhs, .. }
            | Inst::AtomicRmw { ptr: lhs, val: rhs, .. }
            | Inst::VecStore { ptr: lhs, val: rhs, .. }
            | Inst::VecBin { lhs, rhs, .. }
            | Inst::VecInsert { vec: lhs, val: rhs, .. }
            | Inst::VecExt { lo: lhs, hi: rhs, .. }
            | Inst::VecTbl { table: lhs, idx: rhs, .. } => {
                f(lhs);
                f(rhs);
            }
            Inst::MAdd { lhs, rhs, acc, .. } => {
                f(lhs);
                f(rhs);
                f(acc);
            }
            Inst::Select { cond, tval, fval, .. } => {
                f(cond);
                f(tval);
                f(fval);
            }
            Inst::StoreIdx { base, idx, val, .. } => {
                f(base);
                f(idx);
                f(val);
            }
            Inst::AtomicCas { ptr, expected, desired, .. } => {
                f(ptr);
                f(expected);
                f(desired);
            }
            Inst::VecBsl { mask, tval, fval, .. } => {
                f(mask);
                f(tval);
                f(fval);
            }
            Inst::Call(ci) => {
                if let CallTarget::Indirect(v) = &mut ci.target {
                    f(v);
                }
                for (_, _, v) in &mut ci.args {
                    f(v);
                }
            }
        }
    }

    /// True if this instruction has observable side effects (cannot be deleted even if its output is unused).
    #[inline]
    pub fn has_side_effects(&self) -> bool {
        matches!(
            self,
            Inst::Store { .. }
                | Inst::StoreIdx { .. }
                | Inst::SlotStore { .. }
                | Inst::SlotCopy { .. }
                | Inst::MemCpy { .. }
                | Inst::Call(_)
                | Inst::AtomicLoad { .. }
                | Inst::AtomicStore { .. }
                | Inst::AtomicRmw { .. }
                | Inst::AtomicCas { .. }
                | Inst::Fence { .. }
                | Inst::Prefetch { .. }
                | Inst::VecStore { .. }
                | Inst::Param { .. }
        ) || matches!(
            self,
            Inst::IntBin { op: IntBinOp::UDiv | IntBinOp::SDiv | IntBinOp::URem | IntBinOp::SRem, .. }
        )
    }

    #[inline]
    pub fn may_read_mem(&self) -> bool {
        matches!(
            self,
            Inst::Load { .. }
                | Inst::LoadIdx { .. }
                | Inst::SlotLoad { .. }
                | Inst::SlotCopy { .. }
                | Inst::MemCpy { .. }
                | Inst::Call(_)
                | Inst::AtomicLoad { .. }
                | Inst::AtomicRmw { .. }
                | Inst::AtomicCas { .. }
                | Inst::Fence { .. }
                | Inst::VecLoad { .. }
        )
    }

    #[inline]
    pub fn may_write_mem(&self) -> bool {
        matches!(
            self,
            Inst::Store { .. }
                | Inst::StoreIdx { .. }
                | Inst::SlotStore { .. }
                | Inst::SlotCopy { .. }
                | Inst::MemCpy { .. }
                | Inst::Call(_)
                | Inst::AtomicStore { .. }
                | Inst::AtomicRmw { .. }
                | Inst::AtomicCas { .. }
                | Inst::Fence { .. }
                | Inst::VecStore { .. }
        )
    }
}

/// Basic block terminator.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Terminator {
    Jump(BlockId),
    BrIf { cond: Val, then_bb: BlockId, else_bb: BlockId },
    BrICmp { ty: Ty, op: ICmpOp, lhs: Val, rhs: Val, then_bb: BlockId, else_bb: BlockId },
    BrICmpImm { ty: Ty, op: ICmpOp, lhs: Val, imm: u64, then_bb: BlockId, else_bb: BlockId },
    Switch { val: Val, ty: Ty, default: BlockId, cases: Vec<(u64, BlockId)> },
    Ret(Vec<(AbiReg, Ty, Val)>),
    TailCall { target: CallTarget, args: Vec<(AbiReg, Ty, Val)> },
    Trap,
    Unreachable,
}

impl Terminator {
    pub fn for_each_succ(&self, mut f: impl FnMut(BlockId)) {
        match self {
            Terminator::Jump(b) => f(*b),
            Terminator::BrIf { then_bb, else_bb, .. }
            | Terminator::BrICmp { then_bb, else_bb, .. }
            | Terminator::BrICmpImm { then_bb, else_bb, .. } => {
                f(*then_bb);
                f(*else_bb);
            }
            Terminator::Switch { default, cases, .. } => {
                f(*default);
                for &(_, b) in cases {
                    f(b);
                }
            }
            Terminator::Ret(_) | Terminator::TailCall { .. } | Terminator::Trap | Terminator::Unreachable => {}
        }
    }

    pub fn remap_succs(&mut self, mut f: impl FnMut(&mut BlockId)) {
        match self {
            Terminator::Jump(b) => f(b),
            Terminator::BrIf { then_bb, else_bb, .. }
            | Terminator::BrICmp { then_bb, else_bb, .. }
            | Terminator::BrICmpImm { then_bb, else_bb, .. } => {
                f(then_bb);
                f(else_bb);
            }
            Terminator::Switch { default, cases, .. } => {
                f(default);
                for (_, b) in cases {
                    f(b);
                }
            }
            Terminator::Ret(_) | Terminator::TailCall { .. } | Terminator::Trap | Terminator::Unreachable => {}
        }
    }

    pub fn for_each_use(&self, mut f: impl FnMut(Val)) {
        match self {
            Terminator::Jump(_) | Terminator::Trap | Terminator::Unreachable => {}
            Terminator::BrIf { cond, .. } => f(*cond),
            Terminator::BrICmp { lhs, rhs, .. } => {
                f(*lhs);
                f(*rhs);
            }
            Terminator::BrICmpImm { lhs, .. } | Terminator::Switch { val: lhs, .. } => f(*lhs),
            Terminator::Ret(vals) => {
                for &(_, _, v) in vals {
                    f(v);
                }
            }
            Terminator::TailCall { target, args } => {
                if let CallTarget::Indirect(v) = target {
                    f(*v);
                }
                for &(_, _, v) in args {
                    f(v);
                }
            }
        }
    }

    pub fn remap_uses(&mut self, mut f: impl FnMut(&mut Val)) {
        match self {
            Terminator::Jump(_) | Terminator::Trap | Terminator::Unreachable => {}
            Terminator::BrIf { cond, .. } => f(cond),
            Terminator::BrICmp { lhs, rhs, .. } => {
                f(lhs);
                f(rhs);
            }
            Terminator::BrICmpImm { lhs, .. } | Terminator::Switch { val: lhs, .. } => f(lhs),
            Terminator::Ret(vals) => {
                for (_, _, v) in vals {
                    f(v);
                }
            }
            Terminator::TailCall { target, args } => {
                if let CallTarget::Indirect(v) = target {
                    f(v);
                }
                for (_, _, v) in args {
                    f(v);
                }
            }
        }
    }
}

/// A set of values, a bit for each.
#[derive(Clone, Debug, Default)]
pub struct ValSet(Vec<u64>);

impl ValSet {
    pub fn insert(&mut self, v: Val) {
        let w = v.index() / 64;
        if self.0.len() <= w {
            self.0.resize(w + 1, 0);
        }
        self.0[w] |= 1 << (v.index() % 64);
    }

    pub fn remove(&mut self, v: Val) {
        if let Some(w) = self.0.get_mut(v.index() / 64) {
            *w &= !(1 << (v.index() % 64));
        }
    }

    #[inline]
    pub fn contains(&self, v: Val) -> bool {
        self.0.get(v.index() / 64).is_some_and(|w| w >> (v.index() % 64) & 1 != 0)
    }

    pub fn is_empty(&self) -> bool {
        self.0.iter().all(|&w| w == 0)
    }

    pub fn clear(&mut self) {
        self.0.clear();
    }

    /// The values, in ascending order.
    pub fn iter(&self) -> impl Iterator<Item = Val> + '_ {
        let bits = |(i, &w): (usize, &u64)| (0..64).filter(move |b| w >> b & 1 != 0).map(move |b| Val(i as u32 * 64 + b));
        self.0.iter().enumerate().filter(|w| *w.1 != 0).flat_map(bits)
    }
}

/// Basic block in an [`SsaFn`].
#[derive(Clone, Debug)]
pub struct Block {
    pub phis: Vec<Phi>,
    pub insts: Vec<Inst>,
    pub term: Terminator,
    /// Loop nesting depth (populated by `loop_opt`, used by `regalloc` for spill weighting).
    pub loop_depth: u16,
    /// Marked cold (panic/trap/unwind) for `layout` cold-block sinking.
    pub is_cold: bool,
}

impl Block {
    pub fn empty() -> Self {
        Block { phis: Vec::new(), insts: Vec::new(), term: Terminator::Unreachable, loop_depth: 0, is_cold: false }
    }

    /// Calls `f` for every CFG successor of this block, including any `Call` landing pad edges.
    pub fn for_each_succ(&self, mut f: impl FnMut(BlockId)) {
        for inst in &self.insts {
            if let Inst::Call(ci) = inst
                && let Some(lp) = ci.lpad
            {
                f(lp);
            }
        }
        self.term.for_each_succ(f);
    }
}

/// Complete typed SSA function.
#[derive(Clone, Debug)]
pub struct SsaFn {
    pub func_id: u32,
    pub name: String,
    pub blocks: Vec<Block>,
    pub slots: Vec<StackSlot>,
    pub val_ty: Vec<Ty>,
    /// Entry-block parameters `(AbiReg, Ty, Val)` in arrival order.
    pub params: Vec<(AbiReg, Ty, Val)>,
    /// Outgoing stack argument bytes required by calls in this function.
    pub out_args: u32,
    /// Marked cold (panic/abort/fmt-error/slow path) for Fat-LTO inlining & BOLT function layout.
    pub is_cold: bool,
    /// Exported symbol or `entry_func` (must stay externally reachable).
    pub is_exported: bool,
    /// True when this function uses a hidden caller-owned `sret` return buffer (`FN_HINT_SRET`, passed in
    /// `AbiReg::Gpr(0)` as `Ty::Ptr`), guaranteed disjoint from all other arguments, globals, and local stack slots.
    pub has_sret: bool,
    /// Values that are not 0 because of their Rust type (`FLAG_NONNULL`): parameters, results of calls, loads. True
    /// wherever the definition has run, not before: a pass that moves a load to where it might not have run removes it
    /// from here (`forget_nonnull`), and one that makes a copy of it need not add the copy. A `Copy` in here says the same
    /// about its source, from there on.
    pub nonnull: ValSet,
    /// Entry pointer parameters (`Inst::Param`) proven Rust `noalias` (`&mut T`, `Box<T>`, freeze `&T` with non-ZST
    /// pointee, or `sret`): disjoint for memory read-vs-write and write-vs-write alias queries against any other
    /// `Param`, `Global`, `Slot`, or non-derived `Ptr`. NEVER fold pointer equality `ICmp::Eq(p1, p2) -> false` from
    /// this set (two freeze `&T`s may share an address). Never leaked from an inlined callee onto a caller's params.
    pub param_noalias: ValSet,
    /// Entry pointer parameters (`Inst::Param`) proven Rust freeze `&T` (`T: Freeze`, non-ZST): memory addressed
    /// directly via `Param(p) + off` / `PtrIdx(Param(p), ...)` (NOT double-deref `Load(p)`) is NEVER mutated by any
    /// store, call, atomic, or fence for the entire duration of `f`. Never leaked from an inlined callee onto a caller.
    pub param_readonly: ValSet,
    /// Per-field 8-byte word-freeze bitmasks `(param_val, word_mask)` for `!Freeze` `&T` entry parameters
    /// (`TyCtxt`/`GlobalCtxt`/`FnCtxt`/`InferCtxt`/`DecodeContext`): bit `k` (`0..64`) = `1` iff ALL 8 bytes
    /// `[8*k .. 8*k+8)` of `*param` lie strictly inside `Freeze` fields with zero `UnsafeCell`/`UnsafePinned`
    /// overlap. Never leaked from an inlined callee onto a caller.
    pub param_word_freeze: Vec<(Val, u64)>,
    /// Call return values (`Inst::Call` `rets` in `Gpr(0)`) proven strictly `0` or `1` (`FN_HINT_RET_BOOL` on
    /// internal Rust `bool`-returning callees, ICF-safe `&=` intersected): lets `gvn`/`isel`/`peep_a64` drop
    /// redundant `uxtb w, w0` / `and w, w0, #1` masks!
    pub ret_bool_vals: ValSet,
    /// Header phis of the loops the vectorizer is done with (its vector loops and their scalar remainder loops): the
    /// vectorizer and the unroller leave a loop alone when its header has one of these.
    pub vec_done: Vec<Val>,
}

impl SsaFn {
    pub fn new(func_id: u32, name: String) -> Self {
        SsaFn {
            func_id,
            name,
            blocks: Vec::new(),
            slots: Vec::new(),
            val_ty: Vec::new(),
            params: Vec::new(),
            out_args: 0,
            is_cold: false,
            is_exported: false,
            has_sret: false,
            nonnull: ValSet::default(),
            param_noalias: ValSet::default(),
            param_readonly: ValSet::default(),
            param_word_freeze: Vec::new(),
            ret_bool_vals: ValSet::default(),
            vec_done: Vec::new(),
        }
    }

    /// True iff every byte in `[off .. off + size)` relative to entry parameter `p` is proven immutable
    /// (either whole-struct `param_readonly`, OR all touched 8-byte words in `[0..512)` have bit `1` in
    /// `param_word_freeze`).
    #[inline]
    pub fn is_param_range_readonly(&self, p: Val, off: i64, size: u32) -> bool {
        if self.param_readonly.contains(p) {
            return true;
        }
        if self.param_word_freeze.is_empty() || off < 0 || size == 0 {
            return false;
        }
        let Some(hi) = off.checked_add(size as i64) else {
            return false;
        };
        if hi > 512 {
            return false;
        }
        let Some(&(_, mask)) = self.param_word_freeze.iter().find(|&&(pv, _)| pv == p) else {
            return false;
        };
        let w_lo = (off as u64) >> 3;
        let w_hi = ((hi - 1) as u64) >> 3;
        let span = w_hi - w_lo + 1;
        let need = if span >= 64 { u64::MAX } else { ((1u64 << span) - 1) << w_lo };
        (mask & need) == need
    }

    /// The instructions `block.insts[from..]` run earlier than they did, or on more paths.
    pub fn forget_nonnull(&mut self, block: BlockId, from: usize) {
        for inst in &self.blocks[block.index()].insts[from..] {
            inst.for_each_def(|v| self.nonnull.remove(v));
        }
    }

    #[inline]
    pub fn new_val(&mut self, ty: Ty) -> Val {
        let id = self.val_ty.len() as u32;
        self.val_ty.push(ty);
        Val(id)
    }

    #[inline]
    pub fn val_ty(&self, v: Val) -> Ty {
        self.val_ty[v.index()]
    }

    #[inline]
    pub fn new_slot(&mut self, size: u32, align: u32, orig_off: u32) -> SlotId {
        let id = self.slots.len() as u32;
        self.slots.push(StackSlot { size, align: align.max(1), orig_off, escaped: false, dead: false });
        SlotId(id)
    }

    #[inline]
    pub fn new_block(&mut self) -> BlockId {
        let id = self.blocks.len() as u32;
        self.blocks.push(Block::empty());
        BlockId(id)
    }

    #[inline]
    pub fn inst_count(&self) -> usize {
        self.blocks.iter().map(|b| b.phis.len() + b.insts.len() + 1).sum()
    }

    /// Computes predecessor lists (including `Call` landing pad edges, deduplicated per block).
    pub fn preds(&self) -> Vec<Vec<BlockId>> {
        let _t = crate::timing::scope("analysis: predecessors");
        let n = self.blocks.len();
        let mut out = vec![Vec::<BlockId>::new(); n];
        for (bi, b) in self.blocks.iter().enumerate() {
            let src = BlockId(bi as u32);
            b.for_each_succ(|dst| {
                let ps = &mut out[dst.index()];
                if !ps.contains(&src) {
                    ps.push(src);
                }
            });
        }
        out
    }

    /// Computes reachable blocks in Reverse Post-Order starting from `BlockId::ENTRY`.
    pub fn rpo(&self) -> Vec<BlockId> {
        let _t = crate::timing::scope("analysis: block order");
        let n = self.blocks.len();
        if n == 0 {
            return Vec::new();
        }
        if n == 1 {
            return vec![BlockId::ENTRY];
        }
        let mut visited = vec![false; n];
        let mut post = Vec::with_capacity(n);
        let mut succ_pool: Vec<BlockId> = Vec::with_capacity(n.saturating_mul(2).min(256));
        let mut frames: Vec<(BlockId, usize)> = Vec::with_capacity(n.min(64));
        visited[0] = true;
        self.blocks[0].for_each_succ(|s| succ_pool.push(s));
        succ_pool.reverse();
        frames.push((BlockId::ENTRY, 0));
        while let Some(&(b, base)) = frames.last() {
            if succ_pool.len() > base {
                let next = succ_pool.pop().unwrap();
                let ni = next.index();
                if ni < n && !visited[ni] {
                    visited[ni] = true;
                    let child_base = succ_pool.len();
                    self.blocks[ni].for_each_succ(|s| succ_pool.push(s));
                    succ_pool[child_base..].reverse();
                    frames.push((next, child_base));
                }
            } else {
                frames.pop();
                post.push(b);
            }
        }
        post.reverse();
        post
    }

    /// Ends every block at its first call that can unwind. Between passes no such call sits inside a block: its landing
    /// pad would be entered from the middle of the block, while dominators, phi arguments and memory facts are per block.
    pub(crate) fn cut_after_unwinding_calls(&mut self) {
        let mut bi = 0;
        while bi < self.blocks.len() {
            // (The new blocks go to the end, and are cut in their turn.)
            let call = self.blocks[bi].insts.iter().position(|i| matches!(i, Inst::Call(ci) if ci.lpad.is_some()));
            if let Some(at) = call
                && at + 1 < self.blocks[bi].insts.len()
            {
                let (old, new) = (BlockId(bi as u32), BlockId(self.blocks.len() as u32));
                let Inst::Call(ci) = &self.blocks[bi].insts[at] else { unreachable!() };
                let lpad = ci.lpad;
                let b = &mut self.blocks[bi];
                let rest = Block {
                    phis: Vec::new(),
                    insts: b.insts.split_off(at + 1),
                    term: std::mem::replace(&mut b.term, Terminator::Jump(new)),
                    loop_depth: b.loop_depth,
                    is_cold: b.is_cold,
                };
                let mut succs = Vec::new();
                rest.for_each_succ(|s| {
                    if !succs.contains(&s) {
                        succs.push(s);
                    }
                });
                self.blocks.push(rest);
                for s in succs {
                    for phi in &mut self.blocks[s.index()].phis {
                        let Some(k) = phi.args.iter().position(|a| a.0 == old) else { continue };
                        if lpad == Some(s) {
                            phi.args.push((new, phi.args[k].1));
                        } else {
                            phi.args[k].0 = new;
                        }
                    }
                }
            }
            bi += 1;
        }
    }

    /// Verifies the function: ids in range and one definition per value (`verify_ids`), then the rules of `verify.rs`
    /// (dominance, phi arguments, types, register classes, slot bounds).
    pub fn verify(&self) -> Result<(), String> {
        self.verify_ids()?;
        crate::verify::check(self, true)
    }

    /// [`verify`](Self::verify) between the steps of a pass, where phis may still have arguments of removed edges.
    pub(crate) fn verify_step(&self) -> Result<(), String> {
        self.verify_ids()?;
        crate::verify::check(self, false)
    }

    fn verify_ids(&self) -> Result<(), String> {
        let nb = self.blocks.len();
        let nv = self.val_ty.len();
        let ns = self.slots.len();
        if nb == 0 {
            return Err("SsaFn::verify: empty function (no entry block)".into());
        }
        let mut defined = vec![false; nv];
        let mut check_def = |v: Val| -> Result<(), String> {
            if v.index() >= nv {
                return Err(format!("SsaFn::verify: def val v{} out of range ({nv})", v.0));
            }
            if defined[v.index()] {
                return Err(format!("SsaFn::verify: duplicate definition of v{}", v.0));
            }
            defined[v.index()] = true;
            Ok(())
        };
        for (bi, b) in self.blocks.iter().enumerate() {
            for phi in &b.phis {
                check_def(phi.dst)?;
                for &(p, v) in &phi.args {
                    if p.index() >= nb {
                        return Err(format!("SsaFn::verify: bb{bi} phi pred bb{} out of range", p.0));
                    }
                    if v.index() >= nv {
                        return Err(format!("SsaFn::verify: bb{bi} phi arg v{} out of range", v.0));
                    }
                }
            }
            let mut saw_non_param = false;
            for inst in &b.insts {
                if bi != 0 {
                    if matches!(inst, Inst::Param { .. }) {
                        if saw_non_param {
                            return Err(format!(
                                "SsaFn::verify: bb{bi} has non-leading Inst::Param after non-Param instruction"
                            ));
                        }
                    } else {
                        saw_non_param = true;
                    }
                }
                let mut err = Ok(());
                inst.for_each_def(|v| {
                    if err.is_ok() {
                        err = check_def(v);
                    }
                });
                err?;
                let mut err = Ok(());
                inst.for_each_use(|v| {
                    if err.is_ok() && v.index() >= nv {
                        err = Err(format!("SsaFn::verify: bb{bi} use val v{} out of range ({nv})", v.0));
                    }
                });
                err?;
                match *inst {
                    Inst::StackAddr { slot, .. } | Inst::SlotLoad { slot, .. } | Inst::SlotStore { slot, .. } => {
                        if slot.index() >= ns {
                            return Err(format!("SsaFn::verify: bb{bi} slot s{} out of range ({ns})", slot.0));
                        }
                    }
                    Inst::SlotCopy { dst_slot, src_slot, .. } => {
                        if dst_slot.index() >= ns || src_slot.index() >= ns {
                            return Err(format!("SsaFn::verify: bb{bi} SlotCopy slot out of range ({ns})"));
                        }
                    }
                    Inst::Call(ref ci) => {
                        if let Some(lp) = ci.lpad
                            && lp.index() >= nb
                        {
                            return Err(format!("SsaFn::verify: bb{bi} call lpad bb{} out of range", lp.0));
                        }
                    }
                    _ => {}
                }
            }
            let mut err = Ok(());
            b.term.for_each_use(|v| {
                if err.is_ok() && v.index() >= nv {
                    err = Err(format!("SsaFn::verify: bb{bi} term use v{} out of range ({nv})", v.0));
                }
            });
            err?;
            let mut err = Ok(());
            b.term.for_each_succ(|s| {
                if err.is_ok() && s.index() >= nb {
                    err = Err(format!("SsaFn::verify: bb{bi} term succ bb{} out of range ({nb})", s.0));
                }
            });
            err?;
        }
        Ok(())
    }
}

/// Cooper-Harvey-Kennedy iterative dominator tree shared across `mem2reg`, `gvn`, `mem_opt`, and `loop_opt`.
#[derive(Clone, Debug)]
pub struct DomTree {
    pub rpo: Vec<BlockId>,
    /// `rpo_idx[bb]` = index in `rpo`, or `u32::MAX` if unreachable.
    pub rpo_idx: Vec<u32>,
    /// `idom[bb]` = immediate dominator block index (`0` for entry, `u32::MAX` if unreachable).
    pub idom: Vec<u32>,
    /// Dominator tree children of each block.
    pub children: Vec<Vec<BlockId>>,
}

impl DomTree {
    pub fn compute(f: &SsaFn) -> Self {
        Self::compute_with_preds(f).0
    }

    /// Computes both the Cooper-Harvey-Kennedy dominator tree and CFG predecessors in one pass
    /// (avoiding duplicate `f.preds()` scans across `mem2reg`, `gvn`, `mem_opt`, and `loop_opt`).
    pub fn compute_with_preds(f: &SsaFn) -> (Self, Vec<Vec<BlockId>>) {
        let _t = crate::timing::scope("analysis: dominators");
        let n = f.blocks.len();
        let rpo = f.rpo();
        let mut rpo_idx = vec![u32::MAX; n];
        for (i, &b) in rpo.iter().enumerate() {
            rpo_idx[b.index()] = i as u32;
        }
        let preds = f.preds();
        let mut idom = vec![u32::MAX; n];
        if n > 0 {
            idom[0] = 0;
        }

        let intersect = |mut b1: u32, mut b2: u32, idom: &[u32], rpo_idx: &[u32]| -> u32 {
            while b1 != b2 {
                while rpo_idx[b1 as usize] > rpo_idx[b2 as usize] {
                    b1 = idom[b1 as usize];
                }
                while rpo_idx[b2 as usize] > rpo_idx[b1 as usize] {
                    b2 = idom[b2 as usize];
                }
            }
            b1
        };

        let mut changed = rpo.len() > 1;
        while changed {
            changed = false;
            for &b in rpo.iter().skip(1) {
                let bi = b.index();
                let mut new_idom = u32::MAX;
                for &p in &preds[bi] {
                    if idom[p.index()] != u32::MAX {
                        new_idom = if new_idom == u32::MAX {
                            p.0
                        } else {
                            intersect(p.0, new_idom, &idom, &rpo_idx)
                        };
                    }
                }
                if new_idom != u32::MAX && idom[bi] != new_idom {
                    idom[bi] = new_idom;
                    changed = true;
                }
            }
        }

        let mut children = vec![Vec::new(); n];
        for &b in rpo.iter().skip(1) {
            let p = idom[b.index()];
            if p != u32::MAX && p != b.0 {
                children[p as usize].push(b);
            }
        }
        (DomTree { rpo, rpo_idx, idom, children }, preds)
    }

    #[inline]
    pub fn is_reachable(&self, b: BlockId) -> bool {
        self.rpo_idx.get(b.index()).is_some_and(|&i| i != u32::MAX)
    }

    /// True if block `a` dominates block `b`.
    #[inline]
    pub fn dominates(&self, a: BlockId, b: BlockId) -> bool {
        if !self.is_reachable(a) || !self.is_reachable(b) {
            return false;
        }
        let mut cur = b.0;
        let target = a.0;
        let target_rpo = self.rpo_idx[target as usize];
        loop {
            if cur == target {
                return true;
            }
            if cur == 0 || self.rpo_idx[cur as usize] < target_rpo {
                return false;
            }
            let next = self.idom[cur as usize];
            if next == cur || next == u32::MAX {
                return false;
            }
            cur = next;
        }
    }

    /// Computes dominance frontiers `df[b]` for every reachable block `b`.
    pub fn frontiers(&self, f: &SsaFn) -> Vec<Vec<BlockId>> {
        let preds = f.preds();
        self.frontiers_with_preds(f.blocks.len(), &preds)
    }

    /// Computes dominance frontiers reusing precomputed `preds` with zero hash-set allocations.
    pub fn frontiers_with_preds(&self, n: usize, preds: &[Vec<BlockId>]) -> Vec<Vec<BlockId>> {
        let _t = crate::timing::scope("analysis: frontiers");
        let mut df: Vec<Vec<BlockId>> = vec![Vec::new(); n];
        let mut last_stamp = vec![u32::MAX; n];
        for &b in &self.rpo {
            let bi = b.index();
            let mut reach_preds = 0usize;
            for &p in &preds[bi] {
                if self.is_reachable(p) {
                    reach_preds += 1;
                }
            }
            if reach_preds < 2 {
                continue;
            }
            let stop = self.idom[bi];
            let stamp = b.0;
            for &p in &preds[bi] {
                if !self.is_reachable(p) {
                    continue;
                }
                let mut runner = p.0;
                while runner != stop && runner != u32::MAX {
                    let ri = runner as usize;
                    if last_stamp[ri] != stamp {
                        last_stamp[ri] = stamp;
                        df[ri].push(b);
                    }
                    if runner == 0 {
                        break;
                    }
                    runner = self.idom[ri];
                }
            }
        }
        for v in &mut df {
            if v.len() > 1 {
                v.sort_unstable();
            }
        }
        df
    }
}
