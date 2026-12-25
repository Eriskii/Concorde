//! Extended Apple Silicon ARM64 + 128-bit NEON SIMD Superoptimizer ISA, Microarchitecture Cost Model,
//! Adversarial Vector Bank, CPU Reference Evaluator, and 128-bit Observational-Equivalence Fingerprinting.
//!
//! Shared foundation for all Wave 65 engines:
//! - Guided E-Graph Equality Saturation (`egraph.rs`)
//! - Observational-Equivalence Enumerator, PUCT MCTS, Parallel Tempering STOKE, Algebraic Synth, SAT Prover
//! - Live Apple Silicon `MAP_JIT` Hardware-in-the-Loop Cycle-Counter Oracle & Lemma DB
//! - Metal GPU 262k-candidate Evaluator & Fingerprinter (`gpu_eval.rs` + `shaders/superopt_eval.metal`)
//! - `concorde-opt` `SsaFn` Bridge & Hours-Scalable `PortfolioRunner` (`ssa_bridge.rs`)

use crate::gpu_eval::{
    GpuSuperCand, GpuSuperInst, GpuSuperVecs, GpuVal128, MAX_SUPER_GPU_CONSTS, MAX_SUPER_GPU_INPUTS,
    MAX_SUPER_GPU_OPS, N_FAST_VECS, SUPER_OP_CONST_POOL, SUPER_OP_CONST_VEC_POOL,
};
use crate::slice::{Inst, Program, Width, op as legacy_op};

/// Maximum live inputs supported by a [`SuperProg`] (scalar 64-bit or 128-bit NEON).
pub const MAX_SUPER_INPUTS: usize = 8;
/// Maximum instructions supported by a [`SuperProg`] (adaptive window widening `4 -> 8 -> 12 -> 16 -> 24`).
pub const MAX_SUPER_OPS: usize = 24;
/// Total virtual register slots (`inputs + insts`).
pub const MAX_SUPER_REGS: usize = MAX_SUPER_INPUTS + MAX_SUPER_OPS;
/// Maximum wide 64-bit constants in a GPU dispatch constant pool.
pub const MAX_CONST_POOL: usize = 8;
/// Maximum adversarial + CEGIS test vectors held by [`VecBank`].
pub const MAX_VEC_BANK: usize = 1024;

/// Value type operated on by a [`SuperProg`]: scalar 8/16/32/64-bit integers or 128-bit ARM64 NEON vectors.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SuperType {
    I8 = 0,
    I16 = 1,
    I32 = 2,
    #[default]
    I64 = 3,
    V128 = 4,
}

impl SuperType {
    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::I8),
            1 => Some(Self::I16),
            2 => Some(Self::I32),
            3 => Some(Self::I64),
            4 => Some(Self::V128),
            _ => None,
        }
    }

    #[inline]
    pub const fn from_width(w: Width) -> Self {
        match w {
            Width::W8 => Self::I8,
            Width::W16 => Self::I16,
            Width::W32 => Self::I32,
            Width::W64 => Self::I64,
        }
    }

    #[inline]
    pub const fn to_width(self) -> Option<Width> {
        match self {
            Self::I8 => Some(Width::W8),
            Self::I16 => Some(Width::W16),
            Self::I32 => Some(Width::W32),
            Self::I64 => Some(Width::W64),
            Self::V128 => None,
        }
    }

    #[inline]
    pub const fn bits(self) -> u32 {
        match self {
            Self::I8 => 8,
            Self::I16 => 16,
            Self::I32 => 32,
            Self::I64 => 64,
            Self::V128 => 128,
        }
    }

    #[inline]
    pub const fn scalar_mask(self) -> u64 {
        match self {
            Self::I8 => 0xFF,
            Self::I16 => 0xFFFF,
            Self::I32 => 0xFFFF_FFFF,
            Self::I64 | Self::V128 => u64::MAX,
        }
    }

    #[inline]
    pub const fn shift_mask(self) -> u32 {
        match self {
            Self::I8 => 7,
            Self::I16 => 15,
            Self::I32 => 31,
            Self::I64 | Self::V128 => 63,
        }
    }

    #[inline]
    pub const fn is_vec(self) -> bool {
        matches!(self, Self::V128)
    }

    #[inline]
    pub const fn is_scalar(self) -> bool {
        !self.is_vec()
    }

    #[inline]
    pub const fn sext_i64(self, v: u64) -> i64 {
        let bits = match self {
            Self::I8 => 8,
            Self::I16 => 16,
            Self::I32 => 32,
            Self::I64 | Self::V128 => 64,
        };
        let sh = 64 - bits;
        ((v << sh) as i64) >> sh
    }
}

/// Unified 128-bit value container (`(lo, hi)`). Scalar values occupy `lo` masked to `ty.scalar_mask()` with `hi == 0`;
/// 128-bit NEON SIMD values occupy the full `(lo, hi)` pair in little-endian lane order.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Val128 {
    pub lo: u64,
    pub hi: u64,
}

impl Val128 {
    pub const ZERO: Self = Self { lo: 0, hi: 0 };
    pub const ALL_ONES: Self = Self { lo: u64::MAX, hi: u64::MAX };

    #[inline]
    pub const fn from_u64(v: u64) -> Self {
        Self { lo: v, hi: 0 }
    }

    #[inline]
    pub const fn new(lo: u64, hi: u64) -> Self {
        Self { lo, hi }
    }

    #[inline]
    pub const fn from_u128(v: u128) -> Self {
        Self { lo: v as u64, hi: (v >> 64) as u64 }
    }

    #[inline]
    pub const fn to_u128(self) -> u128 {
        (self.lo as u128) | ((self.hi as u128) << 64)
    }

    #[inline]
    pub const fn mask_for(self, ty: SuperType) -> Self {
        match ty {
            SuperType::V128 => self,
            _ => Self { lo: self.lo & ty.scalar_mask(), hi: 0 },
        }
    }

    #[inline]
    pub fn to_lanes_u8(self) -> [u8; 16] {
        self.to_u128().to_le_bytes()
    }

    #[inline]
    pub fn from_lanes_u8(lanes: [u8; 16]) -> Self {
        Self::from_u128(u128::from_le_bytes(lanes))
    }

    #[inline]
    pub fn to_lanes_u16(self) -> [u16; 8] {
        let mut out = [0u16; 8];
        for i in 0..4 {
            out[i] = ((self.lo >> (i * 16)) & 0xFFFF) as u16;
            out[4 + i] = ((self.hi >> (i * 16)) & 0xFFFF) as u16;
        }
        out
    }

    #[inline]
    pub fn from_lanes_u16(lanes: [u16; 8]) -> Self {
        let (mut lo, mut hi) = (0u64, 0u64);
        for i in 0..4 {
            lo |= (lanes[i] as u64) << (i * 16);
            hi |= (lanes[4 + i] as u64) << (i * 16);
        }
        Self { lo, hi }
    }

    #[inline]
    pub fn to_lanes_u32(self) -> [u32; 4] {
        [
            self.lo as u32,
            (self.lo >> 32) as u32,
            self.hi as u32,
            (self.hi >> 32) as u32,
        ]
    }

    #[inline]
    pub fn from_lanes_u32(lanes: [u32; 4]) -> Self {
        let lo = (lanes[0] as u64) | ((lanes[1] as u64) << 32);
        let hi = (lanes[2] as u64) | ((lanes[3] as u64) << 32);
        Self { lo, hi }
    }

    #[inline]
    pub const fn to_lanes_u64(self) -> [u64; 2] {
        [self.lo, self.hi]
    }

    #[inline]
    pub const fn from_lanes_u64(lanes: [u64; 2]) -> Self {
        Self { lo: lanes[0], hi: lanes[1] }
    }
}

/// 128-op Apple Silicon ARM64 + 128-bit NEON SIMD Superoptimizer ISA (`0..=127`).
/// Discriminants match `shaders/superopt_eval.metal` 1:1.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SuperOp {
    // ---- Control / Constants (0..=3) ----
    #[default]
    Nop = 0,
    Const = 1,
    Copy = 2,
    ConstVec = 3,

    // ---- Scalar Arithmetic (4..=16) ----
    Add = 4,
    Sub = 5,
    Mul = 6,
    /// `c + a * b`
    MAdd = 7,
    /// `c - a * b`
    MSub = 8,
    /// Signed high half of `a * b`
    SMulH = 9,
    /// Unsigned high half of `a * b`
    UMulH = 10,
    /// Unsigned division (`b == 0 -> 0`, matching ARM64 `udiv`)
    UDiv = 11,
    /// Signed division (`b == 0 -> 0`, `MIN / -1 -> MIN`, matching ARM64 `sdiv`)
    SDiv = 12,
    /// Unsigned remainder (`a - udiv(a, b) * b`)
    URem = 13,
    /// Signed remainder (`a - sdiv(a, b) * b`)
    SRem = 14,
    Neg = 15,
    Abs = 16,

    // ---- Scalar Bitwise (17..=23) ----
    And = 17,
    Or = 18,
    Xor = 19,
    Not = 20,
    /// `a & !b`
    Bic = 21,
    /// `a | !b`
    Orn = 22,
    /// `a ^ !b`
    Eon = 23,

    // ---- Scalar Variable Shifts, Rotate, Extract (24..=28) ----
    Shl = 24,
    LShr = 25,
    AShr = 26,
    Ror = 27,
    /// ARM64 `EXTR`: `(a:b) >> (imm & (bits - 1))`
    Extr = 28,

    // ---- Scalar Immediate ALU & Shifts (29..=37) ----
    AddImm = 29,
    SubImm = 30,
    AndImm = 31,
    OrImm = 32,
    XorImm = 33,
    ShlImm = 34,
    LShrImm = 35,
    AShrImm = 36,
    RorImm = 37,

    // ---- ARM64 1-Cycle Shifted-Register ALU: `a op (b shift imm)` (38..=52) ----
    AddLsl = 38,
    AddLsr = 39,
    AddAsr = 40,
    SubLsl = 41,
    SubLsr = 42,
    SubAsr = 43,
    AndLsl = 44,
    AndLsr = 45,
    AndAsr = 46,
    OrLsl = 47,
    OrLsr = 48,
    OrAsr = 49,
    XorLsl = 50,
    XorLsr = 51,
    XorAsr = 52,

    // ---- Bit-Manipulation, Byte-Swap & Bitfield Ops (53..=63) ----
    Clz = 53,
    /// Count leading sign bits minus 1 (ARM64 `cls`)
    Cls = 54,
    Ctz = 55,
    Rbit = 56,
    Popcnt = 57,
    /// Reverse bytes in each 16-bit halfword (`rev16`)
    Rev16 = 58,
    /// Reverse bytes in each 32-bit word (`rev32`)
    Rev32 = 59,
    /// Full byte-swap across active scalar width (`rev`)
    Rev64 = 60,
    /// Unsigned bitfield extract: `lsb = imm & 63`, `width = (imm >> 8) & 63`
    Ubfx = 61,
    /// Signed bitfield extract: `lsb = imm & 63`, `width = (imm >> 8) & 63`
    Sbfx = 62,
    /// Bitfield insert: insert low `width` bits of `b` into `a` at `lsb` (`lsb = imm & 63`, `width = (imm >> 8) & 63`)
    Bfi = 63,

    // ---- Scalar Comparisons (produce 0 or 1) (64..=71) ----
    ICmpEq = 64,
    ICmpNe = 65,
    ICmpULt = 66,
    ICmpULe = 67,
    ICmpSLt = 68,
    ICmpSLe = 69,
    ICmpEq0 = 70,
    ICmpSGe0 = 71,

    // ---- Conditional Select, Min/Max & Saturating Arithmetic (72..=83) ----
    /// `a != 0 ? b : c`
    CSel = 72,
    /// `a != 0 ? b : c + 1`
    CSInc = 73,
    /// `a != 0 ? b : !c`
    CSInv = 74,
    /// `a != 0 ? b : -c`
    CSNeg = 75,
    MinS = 76,
    MaxS = 77,
    MinU = 78,
    MaxU = 79,
    SatAddU = 80,
    SatSubU = 81,
    SatAddS = 82,
    SatSubS = 83,

    // ---- Width Extensions & Truncations (`imm` = source/dest bit-width in `1..=64`) (84..=86) ----
    SExt = 84,
    ZExt = 85,
    Trunc = 86,

    // ---- 128-bit ARM64 NEON SIMD Lane Ops (87..=127) ----
    VecAdd16B = 87,
    VecAdd8H = 88,
    VecAdd4S = 89,
    VecAdd2D = 90,
    VecSub16B = 91,
    VecSub8H = 92,
    VecSub4S = 93,
    VecSub2D = 94,
    VecMul4S = 95,
    VecMul8H = 96,
    VecAbs4S = 97,
    VecAbs2D = 98,
    VecSMin4S = 99,
    VecSMax4S = 100,
    VecUMin4S = 101,
    VecUMax4S = 102,
    VecSMin16B = 103,
    VecSMax16B = 104,
    VecUMin16B = 105,
    VecUMax16B = 106,
    VecCmEq16B = 107,
    VecCmEq4S = 108,
    VecCmGt4S = 109,
    VecCmGt2D = 110,
    VecAnd = 111,
    VecOr = 112,
    VecXor = 113,
    VecNot = 114,
    VecBic = 115,
    /// Bitwise select: `(a & b) | (!a & c)` (ARM64 `bsl`)
    VecBsl = 116,
    /// Bitwise insert if true: `(c & b) | (!c & a)` (ARM64 `bit`)
    VecBit = 117,
    /// Bitwise insert if false: `(!c & b) | (c & a)` (ARM64 `bif`)
    VecBif = 118,
    VecShl4S = 119,
    VecUShr4S = 120,
    VecSShr4S = 121,
    VecShl2D = 122,
    /// Per-byte population count (`cnt v.16b`)
    VecCnt = 123,
    /// Horizontal sum of 16 unsigned bytes into `lo` (`addv b, v.16b`, zero-extended to `Val128`)
    VecAddv16B = 124,
    /// Horizontal sum of 4 `u32` lanes into `lo` (`addv s, v.4s`, zero-extended to `Val128`)
    VecAddv4S = 125,
    /// 3-way 128-bit XOR: `a ^ b ^ c` (Apple Silicon SHA3 `eor3`, 1 cycle!)
    VecEor3 = 126,
    /// 64x64 -> 128-bit carry-less polynomial multiply of `a.lo` and `b.lo` (`pmull`)
    VecPmull = 127,
}

impl SuperOp {
    pub const COUNT: usize = 128;

    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        if (v as usize) < Self::COUNT {
            // SAFETY: `SuperOp` is `#[repr(u8)]` with contiguous discriminants `0..=127`.
            Some(unsafe { std::mem::transmute::<u8, Self>(v) })
        } else {
            None
        }
    }

    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Number of register operands read (`a`, `b`, `c`).
    #[inline]
    pub const fn arity(self) -> u8 {
        use SuperOp::*;
        match self {
            Nop | Const | ConstVec => 0,
            Copy | Neg | Abs | Not | AddImm | SubImm | AndImm | OrImm | XorImm | ShlImm | LShrImm | AShrImm
            | RorImm | Clz | Cls | Ctz | Rbit | Popcnt | Rev16 | Rev32 | Rev64 | Ubfx | Sbfx | ICmpEq0 | ICmpSGe0
            | SExt | ZExt | Trunc | VecAbs4S | VecAbs2D | VecNot | VecShl4S | VecUShr4S | VecSShr4S | VecShl2D
            | VecCnt | VecAddv16B | VecAddv4S => 1,
            MAdd | MSub | CSel | CSInc | CSInv | CSNeg | VecBsl | VecBit | VecBif | VecEor3 => 3,
            _ => 2,
        }
    }

    /// Whether this instruction interprets its `imm` field.
    #[inline]
    pub const fn uses_imm(self) -> bool {
        use SuperOp::*;
        matches!(
            self,
            Const
                | ConstVec
                | Extr
                | AddImm
                | SubImm
                | AndImm
                | OrImm
                | XorImm
                | ShlImm
                | LShrImm
                | AShrImm
                | RorImm
                | AddLsl
                | AddLsr
                | AddAsr
                | SubLsl
                | SubLsr
                | SubAsr
                | AndLsl
                | AndLsr
                | AndAsr
                | OrLsl
                | OrLsr
                | OrAsr
                | XorLsl
                | XorLsr
                | XorAsr
                | Ubfx
                | Sbfx
                | Bfi
                | SExt
                | ZExt
                | Trunc
                | VecShl4S
                | VecUShr4S
                | VecSShr4S
                | VecShl2D
        )
    }

    #[inline]
    pub const fn is_commutative(self) -> bool {
        use SuperOp::*;
        matches!(
            self,
            Add | Mul
                | SMulH
                | UMulH
                | And
                | Or
                | Xor
                | ICmpEq
                | ICmpNe
                | MinS
                | MaxS
                | MinU
                | MaxU
                | SatAddU
                | SatAddS
                | VecAdd16B
                | VecAdd8H
                | VecAdd4S
                | VecAdd2D
                | VecMul4S
                | VecMul8H
                | VecSMin4S
                | VecSMax4S
                | VecUMin4S
                | VecUMax4S
                | VecSMin16B
                | VecSMax16B
                | VecUMin16B
                | VecUMax16B
                | VecCmEq16B
                | VecCmEq4S
                | VecAnd
                | VecOr
                | VecXor
                | VecEor3
                | VecPmull
        )
    }

    #[inline]
    pub const fn is_vec(self) -> bool {
        (self as u8) >= (SuperOp::VecAdd16B as u8) || matches!(self, SuperOp::ConstVec)
    }

    #[inline]
    pub const fn name(self) -> &'static str {
        use SuperOp::*;
        match self {
            Nop => "nop",
            Const => "const",
            Copy => "copy",
            ConstVec => "const_vec",
            Add => "add",
            Sub => "sub",
            Mul => "mul",
            MAdd => "madd",
            MSub => "msub",
            SMulH => "smulh",
            UMulH => "umulh",
            UDiv => "udiv",
            SDiv => "sdiv",
            URem => "urem",
            SRem => "srem",
            Neg => "neg",
            Abs => "abs",
            And => "and",
            Or => "or",
            Xor => "xor",
            Not => "not",
            Bic => "bic",
            Orn => "orn",
            Eon => "eon",
            Shl => "shl",
            LShr => "lshr",
            AShr => "ashr",
            Ror => "ror",
            Extr => "extr",
            AddImm => "add_imm",
            SubImm => "sub_imm",
            AndImm => "and_imm",
            OrImm => "or_imm",
            XorImm => "xor_imm",
            ShlImm => "shl_imm",
            LShrImm => "lshr_imm",
            AShrImm => "ashr_imm",
            RorImm => "ror_imm",
            AddLsl => "add_lsl",
            AddLsr => "add_lsr",
            AddAsr => "add_asr",
            SubLsl => "sub_lsl",
            SubLsr => "sub_lsr",
            SubAsr => "sub_asr",
            AndLsl => "and_lsl",
            AndLsr => "and_lsr",
            AndAsr => "and_asr",
            OrLsl => "or_lsl",
            OrLsr => "or_lsr",
            OrAsr => "or_asr",
            XorLsl => "xor_lsl",
            XorLsr => "xor_lsr",
            XorAsr => "xor_asr",
            Clz => "clz",
            Cls => "cls",
            Ctz => "ctz",
            Rbit => "rbit",
            Popcnt => "popcnt",
            Rev16 => "rev16",
            Rev32 => "rev32",
            Rev64 => "rev64",
            Ubfx => "ubfx",
            Sbfx => "sbfx",
            Bfi => "bfi",
            ICmpEq => "icmp_eq",
            ICmpNe => "icmp_ne",
            ICmpULt => "icmp_ult",
            ICmpULe => "icmp_ule",
            ICmpSLt => "icmp_slt",
            ICmpSLe => "icmp_sle",
            ICmpEq0 => "icmp_eq0",
            ICmpSGe0 => "icmp_sge0",
            CSel => "csel",
            CSInc => "csinc",
            CSInv => "csinv",
            CSNeg => "csneg",
            MinS => "mins",
            MaxS => "maxs",
            MinU => "minu",
            MaxU => "maxu",
            SatAddU => "sat_addu",
            SatSubU => "sat_subu",
            SatAddS => "sat_adds",
            SatSubS => "sat_subs",
            SExt => "sext",
            ZExt => "zext",
            Trunc => "trunc",
            VecAdd16B => "vadd.16b",
            VecAdd8H => "vadd.8h",
            VecAdd4S => "vadd.4s",
            VecAdd2D => "vadd.2d",
            VecSub16B => "vsub.16b",
            VecSub8H => "vsub.8h",
            VecSub4S => "vsub.4s",
            VecSub2D => "vsub.2d",
            VecMul4S => "vmul.4s",
            VecMul8H => "vmul.8h",
            VecAbs4S => "vabs.4s",
            VecAbs2D => "vabs.2d",
            VecSMin4S => "vsmin.4s",
            VecSMax4S => "vsmax.4s",
            VecUMin4S => "vumin.4s",
            VecUMax4S => "vumax.4s",
            VecSMin16B => "vsmin.16b",
            VecSMax16B => "vsmax.16b",
            VecUMin16B => "vumin.16b",
            VecUMax16B => "vumax.16b",
            VecCmEq16B => "vcmeq.16b",
            VecCmEq4S => "vcmeq.4s",
            VecCmGt4S => "vcmgt.4s",
            VecCmGt2D => "vcmgt.2d",
            VecAnd => "vand.16b",
            VecOr => "vorr.16b",
            VecXor => "veor.16b",
            VecNot => "vnot.16b",
            VecBic => "vbic.16b",
            VecBsl => "vbsl.16b",
            VecBit => "vbit.16b",
            VecBif => "vbif.16b",
            VecShl4S => "vshl.4s",
            VecUShr4S => "vushr.4s",
            VecSShr4S => "vsshr.4s",
            VecShl2D => "vshl.2d",
            VecCnt => "vcnt.16b",
            VecAddv16B => "vaddv.16b",
            VecAddv4S => "vaddv.4s",
            VecEor3 => "veor3.16b",
            VecPmull => "vpmull.1q",
        }
    }
}

/// Core scalar ARM64 op palette for search engines (MCTS / Obs-Equiv / STOKE).
pub const SCALAR_SEARCH_OPS: &[SuperOp] = &[
    SuperOp::Add,
    SuperOp::Sub,
    SuperOp::Mul,
    SuperOp::MAdd,
    SuperOp::MSub,
    SuperOp::SMulH,
    SuperOp::UMulH,
    SuperOp::Neg,
    SuperOp::Abs,
    SuperOp::And,
    SuperOp::Or,
    SuperOp::Xor,
    SuperOp::Not,
    SuperOp::Bic,
    SuperOp::Orn,
    SuperOp::Eon,
    SuperOp::Shl,
    SuperOp::LShr,
    SuperOp::AShr,
    SuperOp::Ror,
    SuperOp::Extr,
    SuperOp::AddImm,
    SuperOp::SubImm,
    SuperOp::AndImm,
    SuperOp::OrImm,
    SuperOp::XorImm,
    SuperOp::ShlImm,
    SuperOp::LShrImm,
    SuperOp::AShrImm,
    SuperOp::RorImm,
    SuperOp::AddLsl,
    SuperOp::AddLsr,
    SuperOp::AddAsr,
    SuperOp::SubLsl,
    SuperOp::SubLsr,
    SuperOp::SubAsr,
    SuperOp::AndLsl,
    SuperOp::AndLsr,
    SuperOp::OrLsl,
    SuperOp::OrLsr,
    SuperOp::XorLsl,
    SuperOp::XorLsr,
    SuperOp::Clz,
    SuperOp::Cls,
    SuperOp::Ctz,
    SuperOp::Rbit,
    SuperOp::Popcnt,
    SuperOp::Rev16,
    SuperOp::Rev32,
    SuperOp::Rev64,
    SuperOp::Ubfx,
    SuperOp::Sbfx,
    SuperOp::Bfi,
    SuperOp::ICmpEq,
    SuperOp::ICmpNe,
    SuperOp::ICmpULt,
    SuperOp::ICmpULe,
    SuperOp::ICmpSLt,
    SuperOp::ICmpSLe,
    SuperOp::ICmpEq0,
    SuperOp::ICmpSGe0,
    SuperOp::CSel,
    SuperOp::CSInc,
    SuperOp::CSInv,
    SuperOp::CSNeg,
    SuperOp::MinS,
    SuperOp::MaxS,
    SuperOp::MinU,
    SuperOp::MaxU,
    SuperOp::SatAddU,
    SuperOp::SatSubU,
    SuperOp::SatAddS,
    SuperOp::SatSubS,
];

/// Focused native x86_64 scalar op palette for STOKE-PT & MCTS (eliminates ~40% wasted mutations on
/// ARM64-only ops like `Rbit`/`Cls`/`Bic`/`CSInc`/`SubLsr`, focusing on 3-op `AddLsl` (`lea`),
/// `CSel` (`cmov`), `Clz`/`Ctz`, `Rev*` (`bswap`), `Ror`, and native ALU/comparisons).
pub const X64_SCALAR_SEARCH_OPS: &[SuperOp] = &[
    SuperOp::Add,
    SuperOp::Sub,
    SuperOp::Mul,
    SuperOp::SMulH,
    SuperOp::UMulH,
    SuperOp::Neg,
    SuperOp::Abs,
    SuperOp::And,
    SuperOp::Or,
    SuperOp::Xor,
    SuperOp::Not,
    SuperOp::Shl,
    SuperOp::LShr,
    SuperOp::AShr,
    SuperOp::Ror,
    SuperOp::AddImm,
    SuperOp::SubImm,
    SuperOp::AndImm,
    SuperOp::OrImm,
    SuperOp::XorImm,
    SuperOp::ShlImm,
    SuperOp::LShrImm,
    SuperOp::AShrImm,
    SuperOp::RorImm,
    SuperOp::AddLsl,
    SuperOp::Clz,
    SuperOp::Ctz,
    SuperOp::Rev16,
    SuperOp::Rev32,
    SuperOp::Rev64,
    SuperOp::ICmpEq,
    SuperOp::ICmpNe,
    SuperOp::ICmpULt,
    SuperOp::ICmpULe,
    SuperOp::ICmpSLt,
    SuperOp::ICmpSLe,
    SuperOp::ICmpEq0,
    SuperOp::ICmpSGe0,
    SuperOp::CSel,
    SuperOp::MinS,
    SuperOp::MaxS,
    SuperOp::MinU,
    SuperOp::MaxU,
];

/// Core 128-bit NEON SIMD op palette for Minotaur-style SIMD synthesis.
pub const NEON_SEARCH_OPS: &[SuperOp] = &[
    SuperOp::VecAdd16B,
    SuperOp::VecAdd8H,
    SuperOp::VecAdd4S,
    SuperOp::VecAdd2D,
    SuperOp::VecSub16B,
    SuperOp::VecSub8H,
    SuperOp::VecSub4S,
    SuperOp::VecSub2D,
    SuperOp::VecMul4S,
    SuperOp::VecMul8H,
    SuperOp::VecAbs4S,
    SuperOp::VecAbs2D,
    SuperOp::VecSMin4S,
    SuperOp::VecSMax4S,
    SuperOp::VecUMin4S,
    SuperOp::VecUMax4S,
    SuperOp::VecSMin16B,
    SuperOp::VecSMax16B,
    SuperOp::VecUMin16B,
    SuperOp::VecUMax16B,
    SuperOp::VecCmEq16B,
    SuperOp::VecCmEq4S,
    SuperOp::VecCmGt4S,
    SuperOp::VecCmGt2D,
    SuperOp::VecAnd,
    SuperOp::VecOr,
    SuperOp::VecXor,
    SuperOp::VecNot,
    SuperOp::VecBic,
    SuperOp::VecBsl,
    SuperOp::VecBit,
    SuperOp::VecBif,
    SuperOp::VecShl4S,
    SuperOp::VecUShr4S,
    SuperOp::VecSShr4S,
    SuperOp::VecShl2D,
    SuperOp::VecCnt,
    SuperOp::VecAddv16B,
    SuperOp::VecAddv4S,
    SuperOp::VecEor3,
    SuperOp::VecPmull,
];

/// Single SSA instruction in a [`SuperProg`]. Instruction `k` writes virtual register `n_inputs + k`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct SuperInst {
    pub op: SuperOp,
    pub a: u8,
    pub b: u8,
    pub c: u8,
    pub imm: u64,
    /// High 64 bits for `SuperOp::ConstVec` (`0` for all scalar ops).
    pub imm_hi: u64,
}

impl SuperInst {
    #[inline]
    pub const fn nop() -> Self {
        Self { op: SuperOp::Nop, a: 0, b: 0, c: 0, imm: 0, imm_hi: 0 }
    }

    #[inline]
    pub const fn konst(imm: u64) -> Self {
        Self { op: SuperOp::Const, a: 0, b: 0, c: 0, imm, imm_hi: 0 }
    }

    #[inline]
    pub const fn konst_vec(lo: u64, hi: u64) -> Self {
        Self { op: SuperOp::ConstVec, a: 0, b: 0, c: 0, imm: lo, imm_hi: hi }
    }

    #[inline]
    pub const fn unary(op: SuperOp, a: u8) -> Self {
        Self { op, a, b: 0, c: 0, imm: 0, imm_hi: 0 }
    }

    #[inline]
    pub const fn binary(op: SuperOp, a: u8, b: u8) -> Self {
        Self { op, a, b, c: 0, imm: 0, imm_hi: 0 }
    }

    #[inline]
    pub const fn ternary(op: SuperOp, a: u8, b: u8, c: u8) -> Self {
        Self { op, a, b, c, imm: 0, imm_hi: 0 }
    }

    #[inline]
    pub const fn reg_imm(op: SuperOp, a: u8, imm: u64) -> Self {
        Self { op, a, b: 0, c: 0, imm, imm_hi: 0 }
    }

    #[inline]
    pub const fn shifted(op: SuperOp, a: u8, b: u8, shift: u8) -> Self {
        Self { op, a, b, c: 0, imm: shift as u64, imm_hi: 0 }
    }

    #[inline]
    pub const fn extr(a: u8, b: u8, lsb: u8) -> Self {
        Self { op: SuperOp::Extr, a, b, c: 0, imm: lsb as u64, imm_hi: 0 }
    }

    #[inline]
    pub const fn bitfield(op: SuperOp, a: u8, lsb: u8, width: u8) -> Self {
        let imm = ((lsb as u64) & 63) | (((width as u64) & 63) << 8);
        Self { op, a, b: 0, c: 0, imm, imm_hi: 0 }
    }

    #[inline]
    pub const fn bfi(a: u8, b: u8, lsb: u8, width: u8) -> Self {
        let imm = ((lsb as u64) & 63) | (((width as u64) & 63) << 8);
        Self { op: SuperOp::Bfi, a, b, c: 0, imm, imm_hi: 0 }
    }

    #[inline]
    pub const fn bf_lsb(self) -> u32 {
        (self.imm & 63) as u32
    }

    #[inline]
    pub const fn bf_width(self) -> u32 {
        ((self.imm >> 8) & 63) as u32
    }
}

/// Complete straight-line SSA superoptimization program (up to 24 ops, up to 8 inputs, scalar or 128-bit NEON).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SuperProg {
    pub ty: SuperType,
    pub n_inputs: u8,
    pub insts: Vec<SuperInst>,
    pub out_reg: u8,
    pub live_in_types: [SuperType; MAX_SUPER_INPUTS],
}

impl SuperProg {
    pub fn new(ty: SuperType, n_inputs: u8, insts: Vec<SuperInst>, out_reg: u8) -> Self {
        Self { ty, n_inputs, insts, out_reg, live_in_types: [ty; MAX_SUPER_INPUTS] }
    }

    /// Validates SSA register bounds (`arity` operands strictly `< n_inputs + k`, `out_reg < total_regs`).
    pub fn is_valid(&self) -> bool {
        let n_in = self.n_inputs as usize;
        if n_in > MAX_SUPER_INPUTS || self.insts.len() > MAX_SUPER_OPS {
            return false;
        }
        let total = n_in + self.insts.len();
        if total == 0 || (self.out_reg as usize) >= total {
            return false;
        }
        for (k, inst) in self.insts.iter().enumerate() {
            let lim = (n_in + k) as u8;
            let ar = inst.op.arity();
            if ar >= 1 && inst.a >= lim {
                return false;
            }
            if ar >= 2 && inst.b >= lim {
                return false;
            }
            if ar >= 3 && inst.c >= lim {
                return false;
            }
        }
        true
    }

    /// Removes dead instructions not reachable from `out_reg` and compacts virtual register indices.
    pub fn dce(&self) -> Self {
        let n_in = self.n_inputs as usize;
        let n_ops = self.insts.len();
        if (self.out_reg as usize) < n_in || n_ops == 0 {
            return Self {
                ty: self.ty,
                n_inputs: self.n_inputs,
                insts: Vec::new(),
                out_reg: self.out_reg,
                live_in_types: self.live_in_types,
            };
        }
        let mut live = vec![false; n_ops];
        let out_idx = (self.out_reg as usize).saturating_sub(n_in);
        if out_idx < n_ops {
            live[out_idx] = true;
        }
        for k in (0..n_ops).rev() {
            if !live[k] {
                continue;
            }
            let inst = &self.insts[k];
            let ar = inst.op.arity();
            for (slot, r) in [(0, inst.a), (1, inst.b), (2, inst.c)] {
                if slot < ar && (r as usize) >= n_in {
                    let idx = (r as usize) - n_in;
                    if idx < k {
                        live[idx] = true;
                    }
                }
            }
        }
        let mut remap = vec![0u8; n_in + n_ops];
        for i in 0..n_in {
            remap[i] = i as u8;
        }
        let mut out_insts = Vec::with_capacity(n_ops);
        for (k, inst) in self.insts.iter().enumerate() {
            if !live[k] {
                continue;
            }
            let mut ni = *inst;
            let ar = ni.op.arity();
            if ar >= 1 {
                ni.a = remap[ni.a as usize];
            }
            if ar >= 2 {
                ni.b = remap[ni.b as usize];
            }
            if ar >= 3 {
                ni.c = remap[ni.c as usize];
            }
            remap[n_in + k] = (n_in + out_insts.len()) as u8;
            out_insts.push(ni);
        }
        Self {
            ty: self.ty,
            n_inputs: self.n_inputs,
            insts: out_insts,
            out_reg: remap[self.out_reg as usize],
            live_in_types: self.live_in_types,
        }
    }

    /// Deterministic 64-bit structural fingerprint of this canonical program.
    pub fn canonical_hash(&self) -> u64 {
        let mut h = 0x517C_C1B7_2722_0A95u64 ^ ((self.ty as u64) << 8) ^ (self.n_inputs as u64);
        h = mix64(h ^ (self.out_reg as u64));
        for inst in &self.insts {
            let packed = (inst.op as u64)
                | ((inst.a as u64) << 8)
                | ((inst.b as u64) << 16)
                | ((inst.c as u64) << 24);
            h = mix64(h ^ packed);
            if inst.op.uses_imm() {
                h = mix64(h ^ inst.imm);
                if inst.op == SuperOp::ConstVec {
                    h = mix64(h ^ inst.imm_hi);
                }
            }
        }
        h
    }

    /// Converts a legacy [`Program`] (`slice.rs`) into a [`SuperProg`].
    pub fn from_legacy(prog: &Program) -> Self {
        let ty = SuperType::from_width(prog.width);
        let mut insts = Vec::with_capacity(prog.insts.len());
        for i in &prog.insts {
            let si = match i.op {
                legacy_op::NOP => SuperInst::nop(),
                legacy_op::CONST => SuperInst::konst(i.imm),
                legacy_op::COPY => SuperInst::unary(SuperOp::Copy, i.a),
                legacy_op::ADD => SuperInst::binary(SuperOp::Add, i.a, i.b),
                legacy_op::SUB => SuperInst::binary(SuperOp::Sub, i.a, i.b),
                legacy_op::MUL => SuperInst::binary(SuperOp::Mul, i.a, i.b),
                legacy_op::AND => SuperInst::binary(SuperOp::And, i.a, i.b),
                legacy_op::OR => SuperInst::binary(SuperOp::Or, i.a, i.b),
                legacy_op::XOR => SuperInst::binary(SuperOp::Xor, i.a, i.b),
                legacy_op::BIC => SuperInst::binary(SuperOp::Bic, i.a, i.b),
                legacy_op::ORN => SuperInst::binary(SuperOp::Orn, i.a, i.b),
                legacy_op::EON => SuperInst::binary(SuperOp::Eon, i.a, i.b),
                legacy_op::LSL => SuperInst::binary(SuperOp::Shl, i.a, i.b),
                legacy_op::LSR => SuperInst::binary(SuperOp::LShr, i.a, i.b),
                legacy_op::ASR => SuperInst::binary(SuperOp::AShr, i.a, i.b),
                legacy_op::ROR => SuperInst::binary(SuperOp::Ror, i.a, i.b),
                legacy_op::NEG => SuperInst::unary(SuperOp::Neg, i.a),
                legacy_op::MVN => SuperInst::unary(SuperOp::Not, i.a),
                legacy_op::CLZ => SuperInst::unary(SuperOp::Clz, i.a),
                legacy_op::RBIT => SuperInst::unary(SuperOp::Rbit, i.a),
                legacy_op::REV => SuperInst::unary(SuperOp::Rev64, i.a),
                legacy_op::MADD => SuperInst::ternary(SuperOp::MAdd, i.a, i.b, i.c),
                legacy_op::MSUB => SuperInst::ternary(SuperOp::MSub, i.a, i.b, i.c),
                legacy_op::CMP_EQ => SuperInst::binary(SuperOp::ICmpEq, i.a, i.b),
                legacy_op::CMP_NE => SuperInst::binary(SuperOp::ICmpNe, i.a, i.b),
                legacy_op::CMP_SLT => SuperInst::binary(SuperOp::ICmpSLt, i.a, i.b),
                legacy_op::CMP_ULT => SuperInst::binary(SuperOp::ICmpULt, i.a, i.b),
                legacy_op::CMP_SLE => SuperInst::binary(SuperOp::ICmpSLe, i.a, i.b),
                legacy_op::CMP_ULE => SuperInst::binary(SuperOp::ICmpULe, i.a, i.b),
                legacy_op::CSEL => SuperInst::ternary(SuperOp::CSel, i.a, i.b, i.c),
                legacy_op::CSINC => SuperInst::ternary(SuperOp::CSInc, i.a, i.b, i.c),
                legacy_op::CSINV => SuperInst::ternary(SuperOp::CSInv, i.a, i.b, i.c),
                legacy_op::CSNEG => SuperInst::ternary(SuperOp::CSNeg, i.a, i.b, i.c),
                legacy_op::ADD_IMM => SuperInst::reg_imm(SuperOp::AddImm, i.a, i.imm),
                legacy_op::SUB_IMM => SuperInst::reg_imm(SuperOp::SubImm, i.a, i.imm),
                legacy_op::AND_IMM => SuperInst::reg_imm(SuperOp::AndImm, i.a, i.imm),
                legacy_op::OR_IMM => SuperInst::reg_imm(SuperOp::OrImm, i.a, i.imm),
                legacy_op::XOR_IMM => SuperInst::reg_imm(SuperOp::XorImm, i.a, i.imm),
                legacy_op::LSL_IMM => SuperInst::reg_imm(SuperOp::ShlImm, i.a, i.imm),
                legacy_op::LSR_IMM => SuperInst::reg_imm(SuperOp::LShrImm, i.a, i.imm),
                legacy_op::ASR_IMM => SuperInst::reg_imm(SuperOp::AShrImm, i.a, i.imm),
                legacy_op::ROR_IMM => SuperInst::reg_imm(SuperOp::RorImm, i.a, i.imm),
                legacy_op::UBFX => SuperInst::bitfield(SuperOp::Ubfx, i.a, i.b, i.c),
                legacy_op::SBFX => SuperInst::bitfield(SuperOp::Sbfx, i.a, i.b, i.c),
                legacy_op::CMP_SGE0 => SuperInst::unary(SuperOp::ICmpSGe0, i.a),
                legacy_op::CMP_EQ0 => SuperInst::unary(SuperOp::ICmpEq0, i.a),
                legacy_op::ADD_LSL => SuperInst::shifted(SuperOp::AddLsl, i.a, i.b, i.c),
                legacy_op::ADD_LSR => SuperInst::shifted(SuperOp::AddLsr, i.a, i.b, i.c),
                legacy_op::SUB_LSL => SuperInst::shifted(SuperOp::SubLsl, i.a, i.b, i.c),
                legacy_op::SUB_LSR => SuperInst::shifted(SuperOp::SubLsr, i.a, i.b, i.c),
                legacy_op::AND_LSL => SuperInst::shifted(SuperOp::AndLsl, i.a, i.b, i.c),
                legacy_op::AND_LSR => SuperInst::shifted(SuperOp::AndLsr, i.a, i.b, i.c),
                legacy_op::OR_LSL => SuperInst::shifted(SuperOp::OrLsl, i.a, i.b, i.c),
                legacy_op::OR_LSR => SuperInst::shifted(SuperOp::OrLsr, i.a, i.b, i.c),
                legacy_op::XOR_LSL => SuperInst::shifted(SuperOp::XorLsl, i.a, i.b, i.c),
                legacy_op::XOR_LSR => SuperInst::shifted(SuperOp::XorLsr, i.a, i.b, i.c),
                _ => SuperInst::nop(),
            };
            insts.push(si);
        }
        Self::new(ty, prog.n_inputs, insts, prog.out_reg)
    }

    /// Down-converts a scalar [`SuperProg`] back into a legacy [`Program`] if all ops fit the legacy subset.
    pub fn to_legacy(&self) -> Option<Program> {
        let width = self.ty.to_width()?;
        if (self.n_inputs as usize) > crate::slice::MAX_INPUTS || self.insts.len() > crate::slice::MAX_WINDOW_INSTS {
            return None;
        }
        let mut insts = Vec::with_capacity(self.insts.len());
        for i in &self.insts {
            let li = match i.op {
                SuperOp::Nop => Inst::default(),
                SuperOp::Const => Inst::konst(i.imm),
                SuperOp::Copy => Inst::unary(legacy_op::COPY, i.a),
                SuperOp::Add => Inst::binary(legacy_op::ADD, i.a, i.b),
                SuperOp::Sub => Inst::binary(legacy_op::SUB, i.a, i.b),
                SuperOp::Mul => Inst::binary(legacy_op::MUL, i.a, i.b),
                SuperOp::And => Inst::binary(legacy_op::AND, i.a, i.b),
                SuperOp::Or => Inst::binary(legacy_op::OR, i.a, i.b),
                SuperOp::Xor => Inst::binary(legacy_op::XOR, i.a, i.b),
                SuperOp::Bic => Inst::binary(legacy_op::BIC, i.a, i.b),
                SuperOp::Orn => Inst::binary(legacy_op::ORN, i.a, i.b),
                SuperOp::Eon => Inst::binary(legacy_op::EON, i.a, i.b),
                SuperOp::Shl => Inst::binary(legacy_op::LSL, i.a, i.b),
                SuperOp::LShr => Inst::binary(legacy_op::LSR, i.a, i.b),
                SuperOp::AShr => Inst::binary(legacy_op::ASR, i.a, i.b),
                SuperOp::Ror => Inst::binary(legacy_op::ROR, i.a, i.b),
                SuperOp::Neg => Inst::unary(legacy_op::NEG, i.a),
                SuperOp::Not => Inst::unary(legacy_op::MVN, i.a),
                SuperOp::Clz => Inst::unary(legacy_op::CLZ, i.a),
                SuperOp::Rbit => Inst::unary(legacy_op::RBIT, i.a),
                SuperOp::Rev64 => Inst::unary(legacy_op::REV, i.a),
                SuperOp::MAdd => Inst::ternary(legacy_op::MADD, i.a, i.b, i.c),
                SuperOp::MSub => Inst::ternary(legacy_op::MSUB, i.a, i.b, i.c),
                SuperOp::ICmpEq => Inst::binary(legacy_op::CMP_EQ, i.a, i.b),
                SuperOp::ICmpNe => Inst::binary(legacy_op::CMP_NE, i.a, i.b),
                SuperOp::ICmpSLt => Inst::binary(legacy_op::CMP_SLT, i.a, i.b),
                SuperOp::ICmpULt => Inst::binary(legacy_op::CMP_ULT, i.a, i.b),
                SuperOp::ICmpSLe => Inst::binary(legacy_op::CMP_SLE, i.a, i.b),
                SuperOp::ICmpULe => Inst::binary(legacy_op::CMP_ULE, i.a, i.b),
                SuperOp::CSel => Inst::ternary(legacy_op::CSEL, i.a, i.b, i.c),
                SuperOp::CSInc => Inst::ternary(legacy_op::CSINC, i.a, i.b, i.c),
                SuperOp::CSInv => Inst::ternary(legacy_op::CSINV, i.a, i.b, i.c),
                SuperOp::CSNeg => Inst::ternary(legacy_op::CSNEG, i.a, i.b, i.c),
                SuperOp::AddImm => Inst::reg_imm(legacy_op::ADD_IMM, i.a, i.imm),
                SuperOp::SubImm => Inst::reg_imm(legacy_op::SUB_IMM, i.a, i.imm),
                SuperOp::AndImm => Inst::reg_imm(legacy_op::AND_IMM, i.a, i.imm),
                SuperOp::OrImm => Inst::reg_imm(legacy_op::OR_IMM, i.a, i.imm),
                SuperOp::XorImm => Inst::reg_imm(legacy_op::XOR_IMM, i.a, i.imm),
                SuperOp::ShlImm => Inst::reg_imm(legacy_op::LSL_IMM, i.a, i.imm),
                SuperOp::LShrImm => Inst::reg_imm(legacy_op::LSR_IMM, i.a, i.imm),
                SuperOp::AShrImm => Inst::reg_imm(legacy_op::ASR_IMM, i.a, i.imm),
                SuperOp::RorImm => Inst::reg_imm(legacy_op::ROR_IMM, i.a, i.imm),
                SuperOp::Ubfx => Inst::bitfield(legacy_op::UBFX, i.a, i.bf_lsb() as u8, i.bf_width() as u8),
                SuperOp::Sbfx => Inst::bitfield(legacy_op::SBFX, i.a, i.bf_lsb() as u8, i.bf_width() as u8),
                SuperOp::ICmpSGe0 => Inst::unary(legacy_op::CMP_SGE0, i.a),
                SuperOp::ICmpEq0 => Inst::unary(legacy_op::CMP_EQ0, i.a),
                SuperOp::AddLsl => Inst::shifted_alu(legacy_op::ADD_LSL, i.a, i.b, i.imm as u8),
                SuperOp::AddLsr => Inst::shifted_alu(legacy_op::ADD_LSR, i.a, i.b, i.imm as u8),
                SuperOp::SubLsl => Inst::shifted_alu(legacy_op::SUB_LSL, i.a, i.b, i.imm as u8),
                SuperOp::SubLsr => Inst::shifted_alu(legacy_op::SUB_LSR, i.a, i.b, i.imm as u8),
                SuperOp::AndLsl => Inst::shifted_alu(legacy_op::AND_LSL, i.a, i.b, i.imm as u8),
                SuperOp::AndLsr => Inst::shifted_alu(legacy_op::AND_LSR, i.a, i.b, i.imm as u8),
                SuperOp::OrLsl => Inst::shifted_alu(legacy_op::OR_LSL, i.a, i.b, i.imm as u8),
                SuperOp::OrLsr => Inst::shifted_alu(legacy_op::OR_LSR, i.a, i.b, i.imm as u8),
                SuperOp::XorLsl => Inst::shifted_alu(legacy_op::XOR_LSL, i.a, i.b, i.imm as u8),
                SuperOp::XorLsr => Inst::shifted_alu(legacy_op::XOR_LSR, i.a, i.b, i.imm as u8),
                _ => return None,
            };
            insts.push(li);
        }
        Some(Program { width, n_inputs: self.n_inputs, insts, out_reg: self.out_reg })
    }
}

// ============================================================================
// Exact CPU Reference Semantics (bit-identical to `shaders/superopt_eval.metal`)
// ============================================================================

#[inline]
fn pmull_u64(a: u64, b: u64) -> Val128 {
    let mut lo = 0u64;
    let mut hi = 0u64;
    let a128 = a as u128;
    let mut acc = 0u128;
    for bit in 0..64u32 {
        if ((b >> bit) & 1) != 0 {
            acc ^= a128 << bit;
        }
    }
    lo ^= acc as u64;
    hi ^= (acc >> 64) as u64;
    Val128 { lo, hi }
}

/// Evaluates a single [`SuperInst`] with exact ARM64 / NEON hardware semantics.
#[inline]
pub fn eval_super_inst(inst: &SuperInst, regs: &[Val128], ty: SuperType) -> Val128 {
    let ra_v = regs.get(inst.a as usize).copied().unwrap_or(Val128::ZERO).mask_for(ty);
    let rb_v = regs.get(inst.b as usize).copied().unwrap_or(Val128::ZERO).mask_for(ty);
    let rc_v = regs.get(inst.c as usize).copied().unwrap_or(Val128::ZERO).mask_for(ty);

    if inst.op.is_vec() {
        return eval_neon_inst(inst, ra_v, rb_v, rc_v);
    }
    if inst.op == SuperOp::Copy {
        return ra_v;
    }

    let bits = ty.bits().min(64);
    let mask = ty.scalar_mask();
    let sm = ty.shift_mask();
    let ra = ra_v.lo & mask;
    let rb = rb_v.lo & mask;
    let rc = rc_v.lo & mask;
    let imm = inst.imm & mask;

    let res: u64 = match inst.op {
        SuperOp::Nop => 0,
        SuperOp::Const => imm,
        SuperOp::Copy => ra,
        SuperOp::Add => ra.wrapping_add(rb),
        SuperOp::Sub => ra.wrapping_sub(rb),
        SuperOp::Mul => ra.wrapping_mul(rb),
        SuperOp::MAdd => rc.wrapping_add(ra.wrapping_mul(rb)),
        SuperOp::MSub => rc.wrapping_sub(ra.wrapping_mul(rb)),
        SuperOp::SMulH => {
            let sa = ty.sext_i64(ra) as i128;
            let sb = ty.sext_i64(rb) as i128;
            ((sa.wrapping_mul(sb)) >> bits) as u64
        }
        SuperOp::UMulH => (((ra as u128).wrapping_mul(rb as u128)) >> bits) as u64,
        SuperOp::UDiv => {
            if rb == 0 {
                0
            } else {
                ra / rb
            }
        }
        SuperOp::SDiv => {
            let sa = ty.sext_i64(ra);
            let sb = ty.sext_i64(rb);
            if sb == 0 {
                0
            } else {
                let min_s = i64::MIN >> (64 - bits);
                if sa == min_s && sb == -1 {
                    min_s as u64
                } else {
                    sa.wrapping_div(sb) as u64
                }
            }
        }
        SuperOp::URem => {
            if rb == 0 {
                ra
            } else {
                ra % rb
            }
        }
        SuperOp::SRem => {
            let sa = ty.sext_i64(ra);
            let sb = ty.sext_i64(rb);
            if sb == 0 {
                ra
            } else {
                let min_s = i64::MIN >> (64 - bits);
                if sa == min_s && sb == -1 {
                    0
                } else {
                    sa.wrapping_rem(sb) as u64
                }
            }
        }
        SuperOp::Neg => 0u64.wrapping_sub(ra),
        SuperOp::Abs => ty.sext_i64(ra).wrapping_abs() as u64,
        SuperOp::And => ra & rb,
        SuperOp::Or => ra | rb,
        SuperOp::Xor => ra ^ rb,
        SuperOp::Not => !ra,
        SuperOp::Bic => ra & !rb,
        SuperOp::Orn => ra | !rb,
        SuperOp::Eon => ra ^ !rb,
        SuperOp::Shl => ra.wrapping_shl((rb as u32) & sm),
        SuperOp::LShr => ra.wrapping_shr((rb as u32) & sm),
        SuperOp::AShr => (ty.sext_i64(ra) >> ((rb as u32) & sm)) as u64,
        SuperOp::Ror => {
            let s = (rb as u32) & sm;
            if s == 0 { ra } else { (ra >> s) | (ra << (bits - s)) }
        }
        SuperOp::Extr => {
            let s = (inst.imm as u32) & sm;
            if s == 0 { rb } else { (rb >> s) | (ra << (bits - s)) }
        }
        SuperOp::AddImm => ra.wrapping_add(imm),
        SuperOp::SubImm => ra.wrapping_sub(imm),
        SuperOp::AndImm => ra & imm,
        SuperOp::OrImm => ra | imm,
        SuperOp::XorImm => ra ^ imm,
        SuperOp::ShlImm => ra.wrapping_shl((inst.imm as u32) & sm),
        SuperOp::LShrImm => ra.wrapping_shr((inst.imm as u32) & sm),
        SuperOp::AShrImm => (ty.sext_i64(ra) >> ((inst.imm as u32) & sm)) as u64,
        SuperOp::RorImm => {
            let s = (inst.imm as u32) & sm;
            if s == 0 { ra } else { (ra >> s) | (ra << (bits - s)) }
        }
        SuperOp::AddLsl => ra.wrapping_add(rb.wrapping_shl((inst.imm as u32) & sm)),
        SuperOp::AddLsr => ra.wrapping_add(rb.wrapping_shr((inst.imm as u32) & sm)),
        SuperOp::AddAsr => ra.wrapping_add((ty.sext_i64(rb) >> ((inst.imm as u32) & sm)) as u64),
        SuperOp::SubLsl => ra.wrapping_sub(rb.wrapping_shl((inst.imm as u32) & sm)),
        SuperOp::SubLsr => ra.wrapping_sub(rb.wrapping_shr((inst.imm as u32) & sm)),
        SuperOp::SubAsr => ra.wrapping_sub((ty.sext_i64(rb) >> ((inst.imm as u32) & sm)) as u64),
        SuperOp::AndLsl => ra & rb.wrapping_shl((inst.imm as u32) & sm),
        SuperOp::AndLsr => ra & rb.wrapping_shr((inst.imm as u32) & sm),
        SuperOp::AndAsr => ra & ((ty.sext_i64(rb) >> ((inst.imm as u32) & sm)) as u64),
        SuperOp::OrLsl => ra | rb.wrapping_shl((inst.imm as u32) & sm),
        SuperOp::OrLsr => ra | rb.wrapping_shr((inst.imm as u32) & sm),
        SuperOp::OrAsr => ra | ((ty.sext_i64(rb) >> ((inst.imm as u32) & sm)) as u64),
        SuperOp::XorLsl => ra ^ rb.wrapping_shl((inst.imm as u32) & sm),
        SuperOp::XorLsr => ra ^ rb.wrapping_shr((inst.imm as u32) & sm),
        SuperOp::XorAsr => ra ^ ((ty.sext_i64(rb) >> ((inst.imm as u32) & sm)) as u64),
        SuperOp::Clz => {
            if ra == 0 {
                bits as u64
            } else {
                (ra.leading_zeros() - (64 - bits)) as u64
            }
        }
        SuperOp::Cls => {
            let sign = (ra >> (bits - 1)) & 1;
            let norm = if sign == 1 { (!ra) & mask } else { ra };
            if norm == 0 {
                (bits - 1) as u64
            } else {
                (norm.leading_zeros() - (64 - bits) - 1) as u64
            }
        }
        SuperOp::Ctz => {
            if ra == 0 {
                bits as u64
            } else {
                ra.trailing_zeros() as u64
            }
        }
        SuperOp::Rbit => ra.reverse_bits() >> (64 - bits),
        SuperOp::Popcnt => ra.count_ones() as u64,
        SuperOp::Rev16 => {
            let mut out = 0u64;
            let n_half = (bits / 16).max(1);
            if bits == 8 {
                ra
            } else {
                for h in 0..n_half {
                    let v = ((ra >> (h * 16)) & 0xFFFF) as u16;
                    out |= (v.swap_bytes() as u64) << (h * 16);
                }
                out
            }
        }
        SuperOp::Rev32 => match bits {
            8 => ra,
            16 => (ra as u16).swap_bytes() as u64,
            32 => (ra as u32).swap_bytes() as u64,
            _ => {
                let lo = (ra as u32).swap_bytes() as u64;
                let hi = ((ra >> 32) as u32).swap_bytes() as u64;
                lo | (hi << 32)
            }
        },
        SuperOp::Rev64 => match bits {
            8 => ra,
            16 => (ra as u16).swap_bytes() as u64,
            32 => (ra as u32).swap_bytes() as u64,
            _ => ra.swap_bytes(),
        },
        SuperOp::Ubfx => {
            let lsb = inst.bf_lsb().min(bits - 1);
            let fw = inst.bf_width().clamp(1, bits - lsb);
            let fmask = if fw == 64 { u64::MAX } else { (1u64 << fw) - 1 };
            (ra >> lsb) & fmask
        }
        SuperOp::Sbfx => {
            let lsb = inst.bf_lsb().min(bits - 1);
            let fw = inst.bf_width().clamp(1, bits - lsb);
            let sh = 64 - fw;
            ((((ra >> lsb) << sh) as i64) >> sh) as u64
        }
        SuperOp::Bfi => {
            let lsb = inst.bf_lsb().min(bits - 1);
            let fw = inst.bf_width().clamp(1, bits - lsb);
            let fmask = if fw == 64 { u64::MAX } else { (1u64 << fw) - 1 };
            (ra & !(fmask << lsb)) | ((rb & fmask) << lsb)
        }
        SuperOp::ICmpEq => u64::from(ra == rb),
        SuperOp::ICmpNe => u64::from(ra != rb),
        SuperOp::ICmpULt => u64::from(ra < rb),
        SuperOp::ICmpULe => u64::from(ra <= rb),
        SuperOp::ICmpSLt => u64::from(ty.sext_i64(ra) < ty.sext_i64(rb)),
        SuperOp::ICmpSLe => u64::from(ty.sext_i64(ra) <= ty.sext_i64(rb)),
        SuperOp::ICmpEq0 => u64::from(ra == 0),
        SuperOp::ICmpSGe0 => u64::from(ty.sext_i64(ra) >= 0),
        SuperOp::CSel => if ra != 0 { rb } else { rc },
        SuperOp::CSInc => if ra != 0 { rb } else { rc.wrapping_add(1) },
        SuperOp::CSInv => if ra != 0 { rb } else { !rc },
        SuperOp::CSNeg => if ra != 0 { rb } else { 0u64.wrapping_sub(rc) },
        SuperOp::MinS => {
            if ty.sext_i64(ra) <= ty.sext_i64(rb) { ra } else { rb }
        }
        SuperOp::MaxS => {
            if ty.sext_i64(ra) >= ty.sext_i64(rb) { ra } else { rb }
        }
        SuperOp::MinU => ra.min(rb),
        SuperOp::MaxU => ra.max(rb),
        SuperOp::SatAddU => {
            let sum = (ra as u128) + (rb as u128);
            sum.min(mask as u128) as u64
        }
        SuperOp::SatSubU => ra.saturating_sub(rb),
        SuperOp::SatAddS => {
            let min_s = -(1i128 << (bits - 1));
            let max_s = (1i128 << (bits - 1)) - 1;
            let sum = (ty.sext_i64(ra) as i128) + (ty.sext_i64(rb) as i128);
            sum.clamp(min_s, max_s) as i64 as u64
        }
        SuperOp::SatSubS => {
            let min_s = -(1i128 << (bits - 1));
            let max_s = (1i128 << (bits - 1)) - 1;
            let diff = (ty.sext_i64(ra) as i128) - (ty.sext_i64(rb) as i128);
            diff.clamp(min_s, max_s) as i64 as u64
        }
        SuperOp::SExt => {
            let from_bits = (inst.imm as u32).clamp(1, bits);
            let sh = 64 - from_bits;
            (((ra << sh) as i64) >> sh) as u64
        }
        SuperOp::ZExt | SuperOp::Trunc => {
            let w = (inst.imm as u32).clamp(1, bits);
            let m = if w == 64 { u64::MAX } else { (1u64 << w) - 1 };
            ra & m
        }
        _ => 0,
    };
    Val128 { lo: res & mask, hi: 0 }
}

#[inline]
fn eval_neon_inst(inst: &SuperInst, a: Val128, b: Val128, c: Val128) -> Val128 {
    use SuperOp::*;
    match inst.op {
        ConstVec => Val128 { lo: inst.imm, hi: inst.imm_hi },
        VecAdd16B => {
            let (la, lb) = (a.to_lanes_u8(), b.to_lanes_u8());
            let mut o = [0u8; 16];
            for i in 0..16 { o[i] = la[i].wrapping_add(lb[i]); }
            Val128::from_lanes_u8(o)
        }
        VecAdd8H => {
            let (la, lb) = (a.to_lanes_u16(), b.to_lanes_u16());
            let mut o = [0u16; 8];
            for i in 0..8 { o[i] = la[i].wrapping_add(lb[i]); }
            Val128::from_lanes_u16(o)
        }
        VecAdd4S => {
            let (la, lb) = (a.to_lanes_u32(), b.to_lanes_u32());
            Val128::from_lanes_u32([
                la[0].wrapping_add(lb[0]),
                la[1].wrapping_add(lb[1]),
                la[2].wrapping_add(lb[2]),
                la[3].wrapping_add(lb[3]),
            ])
        }
        VecAdd2D => Val128 { lo: a.lo.wrapping_add(b.lo), hi: a.hi.wrapping_add(b.hi) },
        VecSub16B => {
            let (la, lb) = (a.to_lanes_u8(), b.to_lanes_u8());
            let mut o = [0u8; 16];
            for i in 0..16 { o[i] = la[i].wrapping_sub(lb[i]); }
            Val128::from_lanes_u8(o)
        }
        VecSub8H => {
            let (la, lb) = (a.to_lanes_u16(), b.to_lanes_u16());
            let mut o = [0u16; 8];
            for i in 0..8 { o[i] = la[i].wrapping_sub(lb[i]); }
            Val128::from_lanes_u16(o)
        }
        VecSub4S => {
            let (la, lb) = (a.to_lanes_u32(), b.to_lanes_u32());
            Val128::from_lanes_u32([
                la[0].wrapping_sub(lb[0]),
                la[1].wrapping_sub(lb[1]),
                la[2].wrapping_sub(lb[2]),
                la[3].wrapping_sub(lb[3]),
            ])
        }
        VecSub2D => Val128 { lo: a.lo.wrapping_sub(b.lo), hi: a.hi.wrapping_sub(b.hi) },
        VecMul4S => {
            let (la, lb) = (a.to_lanes_u32(), b.to_lanes_u32());
            Val128::from_lanes_u32([
                la[0].wrapping_mul(lb[0]),
                la[1].wrapping_mul(lb[1]),
                la[2].wrapping_mul(lb[2]),
                la[3].wrapping_mul(lb[3]),
            ])
        }
        VecMul8H => {
            let (la, lb) = (a.to_lanes_u16(), b.to_lanes_u16());
            let mut o = [0u16; 8];
            for i in 0..8 { o[i] = la[i].wrapping_mul(lb[i]); }
            Val128::from_lanes_u16(o)
        }
        VecAbs4S => {
            let la = a.to_lanes_u32();
            Val128::from_lanes_u32([
                (la[0] as i32).wrapping_abs() as u32,
                (la[1] as i32).wrapping_abs() as u32,
                (la[2] as i32).wrapping_abs() as u32,
                (la[3] as i32).wrapping_abs() as u32,
            ])
        }
        VecAbs2D => Val128 {
            lo: (a.lo as i64).wrapping_abs() as u64,
            hi: (a.hi as i64).wrapping_abs() as u64,
        },
        VecSMin4S => {
            let (la, lb) = (a.to_lanes_u32(), b.to_lanes_u32());
            let mut o = [0u32; 4];
            for i in 0..4 { o[i] = (la[i] as i32).min(lb[i] as i32) as u32; }
            Val128::from_lanes_u32(o)
        }
        VecSMax4S => {
            let (la, lb) = (a.to_lanes_u32(), b.to_lanes_u32());
            let mut o = [0u32; 4];
            for i in 0..4 { o[i] = (la[i] as i32).max(lb[i] as i32) as u32; }
            Val128::from_lanes_u32(o)
        }
        VecUMin4S => {
            let (la, lb) = (a.to_lanes_u32(), b.to_lanes_u32());
            Val128::from_lanes_u32([la[0].min(lb[0]), la[1].min(lb[1]), la[2].min(lb[2]), la[3].min(lb[3])])
        }
        VecUMax4S => {
            let (la, lb) = (a.to_lanes_u32(), b.to_lanes_u32());
            Val128::from_lanes_u32([la[0].max(lb[0]), la[1].max(lb[1]), la[2].max(lb[2]), la[3].max(lb[3])])
        }
        VecSMin16B => {
            let (la, lb) = (a.to_lanes_u8(), b.to_lanes_u8());
            let mut o = [0u8; 16];
            for i in 0..16 { o[i] = (la[i] as i8).min(lb[i] as i8) as u8; }
            Val128::from_lanes_u8(o)
        }
        VecSMax16B => {
            let (la, lb) = (a.to_lanes_u8(), b.to_lanes_u8());
            let mut o = [0u8; 16];
            for i in 0..16 { o[i] = (la[i] as i8).max(lb[i] as i8) as u8; }
            Val128::from_lanes_u8(o)
        }
        VecUMin16B => {
            let (la, lb) = (a.to_lanes_u8(), b.to_lanes_u8());
            let mut o = [0u8; 16];
            for i in 0..16 { o[i] = la[i].min(lb[i]); }
            Val128::from_lanes_u8(o)
        }
        VecUMax16B => {
            let (la, lb) = (a.to_lanes_u8(), b.to_lanes_u8());
            let mut o = [0u8; 16];
            for i in 0..16 { o[i] = la[i].max(lb[i]); }
            Val128::from_lanes_u8(o)
        }
        VecCmEq16B => {
            let (la, lb) = (a.to_lanes_u8(), b.to_lanes_u8());
            let mut o = [0u8; 16];
            for i in 0..16 { o[i] = if la[i] == lb[i] { 0xFF } else { 0 }; }
            Val128::from_lanes_u8(o)
        }
        VecCmEq4S => {
            let (la, lb) = (a.to_lanes_u32(), b.to_lanes_u32());
            let mut o = [0u32; 4];
            for i in 0..4 { o[i] = if la[i] == lb[i] { u32::MAX } else { 0 }; }
            Val128::from_lanes_u32(o)
        }
        VecCmGt4S => {
            let (la, lb) = (a.to_lanes_u32(), b.to_lanes_u32());
            let mut o = [0u32; 4];
            for i in 0..4 { o[i] = if (la[i] as i32) > (lb[i] as i32) { u32::MAX } else { 0 }; }
            Val128::from_lanes_u32(o)
        }
        VecCmGt2D => Val128 {
            lo: if (a.lo as i64) > (b.lo as i64) { u64::MAX } else { 0 },
            hi: if (a.hi as i64) > (b.hi as i64) { u64::MAX } else { 0 },
        },
        VecAnd => Val128 { lo: a.lo & b.lo, hi: a.hi & b.hi },
        VecOr => Val128 { lo: a.lo | b.lo, hi: a.hi | b.hi },
        VecXor => Val128 { lo: a.lo ^ b.lo, hi: a.hi ^ b.hi },
        VecNot => Val128 { lo: !a.lo, hi: !a.hi },
        VecBic => Val128 { lo: a.lo & !b.lo, hi: a.hi & !b.hi },
        VecBsl => Val128 {
            lo: (a.lo & b.lo) | (!a.lo & c.lo),
            hi: (a.hi & b.hi) | (!a.hi & c.hi),
        },
        VecBit => Val128 {
            lo: (c.lo & b.lo) | (!c.lo & a.lo),
            hi: (c.hi & b.hi) | (!c.hi & a.hi),
        },
        VecBif => Val128 {
            lo: (!c.lo & b.lo) | (c.lo & a.lo),
            hi: (!c.hi & b.hi) | (c.hi & a.hi),
        },
        VecShl4S => {
            let s = (inst.imm as u32) & 31;
            let la = a.to_lanes_u32();
            Val128::from_lanes_u32([la[0] << s, la[1] << s, la[2] << s, la[3] << s])
        }
        VecUShr4S => {
            let s = (inst.imm as u32) & 31;
            let la = a.to_lanes_u32();
            Val128::from_lanes_u32([la[0] >> s, la[1] >> s, la[2] >> s, la[3] >> s])
        }
        VecSShr4S => {
            let s = (inst.imm as u32) & 31;
            let la = a.to_lanes_u32();
            Val128::from_lanes_u32([
                ((la[0] as i32) >> s) as u32,
                ((la[1] as i32) >> s) as u32,
                ((la[2] as i32) >> s) as u32,
                ((la[3] as i32) >> s) as u32,
            ])
        }
        VecShl2D => {
            let s = (inst.imm as u32) & 63;
            Val128 { lo: a.lo << s, hi: a.hi << s }
        }
        VecCnt => {
            let la = a.to_lanes_u8();
            let mut o = [0u8; 16];
            for i in 0..16 { o[i] = la[i].count_ones() as u8; }
            Val128::from_lanes_u8(o)
        }
        VecAddv16B => {
            let la = a.to_lanes_u8();
            let mut sum = 0u8;
            for b in la { sum = sum.wrapping_add(b); }
            Val128 { lo: sum as u64, hi: 0 }
        }
        VecAddv4S => {
            let la = a.to_lanes_u32();
            let sum = la[0].wrapping_add(la[1]).wrapping_add(la[2]).wrapping_add(la[3]);
            Val128 { lo: sum as u64, hi: 0 }
        }
        VecEor3 => Val128 { lo: a.lo ^ b.lo ^ c.lo, hi: a.hi ^ b.hi ^ c.hi },
        VecPmull => pmull_u64(a.lo, b.lo),
        _ => Val128::ZERO,
    }
}

/// Evaluates `prog` on a single input tuple `inputs[..prog.n_inputs]`.
#[inline]
pub fn eval_prog_cpu(prog: &SuperProg, inputs: &[Val128]) -> Val128 {
    let mut regs = [Val128::ZERO; MAX_SUPER_REGS];
    let n_in = (prog.n_inputs as usize).min(MAX_SUPER_INPUTS).min(inputs.len());
    for i in 0..n_in {
        regs[i] = inputs[i].mask_for(prog.ty);
    }
    let n_ops = prog.insts.len().min(MAX_SUPER_OPS);
    for k in 0..n_ops {
        regs[n_in + k] = eval_super_inst(&prog.insts[k], &regs[..n_in + k], prog.ty);
    }
    regs.get(prog.out_reg as usize).copied().unwrap_or(Val128::ZERO).mask_for(prog.ty)
}

/// Evaluates `prog` across every vector in `bank`, writing outputs into `out`.
pub fn eval_prog_on_bank(prog: &SuperProg, bank: &VecBank, out: &mut Vec<Val128>) {
    out.clear();
    out.reserve(bank.inputs.len());
    let n_in = (prog.n_inputs as usize).min(MAX_SUPER_INPUTS);
    for inp in &bank.inputs {
        out.push(eval_prog_cpu(prog, &inp[..n_in]));
    }
}

/// Fast early-exit check whether `prog` matches all vectors in `bank`.
pub fn matches_bank(prog: &SuperProg, bank: &VecBank) -> bool {
    let n_in = (prog.n_inputs as usize).min(MAX_SUPER_INPUTS);
    for (inp, &exp) in bank.inputs.iter().zip(&bank.expected) {
        let got = eval_prog_cpu(prog, &inp[..n_in]);
        if got != exp.mask_for(prog.ty) {
            return false;
        }
    }
    true
}

/// Combined Hamming + scaled arithmetic distance over up to `limit_vecs` vectors (used by MCTS & Parallel Tempering STOKE).
pub fn hamming_arith_distance(prog: &SuperProg, bank: &VecBank, limit_vecs: usize) -> u64 {
    let n = bank.inputs.len().min(limit_vecs);
    let n_in = (prog.n_inputs as usize).min(MAX_SUPER_INPUTS);
    let mut dist = 0u64;
    for i in 0..n {
        let got = eval_prog_cpu(prog, &bank.inputs[i][..n_in]);
        let exp = bank.expected[i].mask_for(prog.ty);
        let xor_lo = got.lo ^ exp.lo;
        let xor_hi = got.hi ^ exp.hi;
        let ham = (xor_lo.count_ones() + xor_hi.count_ones()) as u64;
        // Add a smooth log-magnitude arithmetic term for scalar ops so STOKE/MCTS feels algebraic gradients.
        let arith = if prog.ty.is_scalar() {
            let diff = got.lo.wrapping_sub(exp.lo).min(exp.lo.wrapping_sub(got.lo));
            if diff == 0 { 0 } else { (64 - diff.leading_zeros()) as u64 }
        } else {
            0
        };
        dist = dist.saturating_add(ham * 4 + arith);
    }
    dist
}

// ============================================================================
// 128-Bit Observational Equivalence Semantic Fingerprinting
// ============================================================================

#[inline]
const fn mix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Computes a deterministic 128-bit semantic fingerprint of an I/O output vector slice.
/// Used by Observational-Equivalence synthesis (`obs_equiv.rs`) and Metal GPU fingerprinting (`gpu_eval.rs`)
/// for collision-free semantic deduplication (`10^6x` state-space collapse).
#[inline]
pub fn semantic_fingerprint(outputs: &[Val128]) -> u128 {
    let mut h0 = 0x9E37_79B9_7F4A_7C15u64 ^ (outputs.len() as u64);
    let mut h1 = 0xC2B2_AE3D_27D4_EB4Fu64 ^ ((outputs.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    for (idx, v) in outputs.iter().enumerate() {
        let step = (idx as u64).wrapping_add(1).wrapping_mul(0x517C_C1B7_2722_0A95);
        h0 = mix64(h0 ^ v.lo.wrapping_add(step));
        h1 = mix64(h1 ^ v.hi.wrapping_add(v.lo.rotate_left(17)) ^ step.rotate_left(31));
        h0 = h0.wrapping_add(h1);
        h1 = h1.rotate_left(23) ^ h0;
    }
    (h0 as u128) | ((h1 as u128) << 64)
}

/// Computes the 128-bit Observational-Equivalence fingerprint of `prog` over the first `n_vecs` vectors of `bank`.
pub fn prog_fingerprint(prog: &SuperProg, bank: &VecBank, n_vecs: usize) -> u128 {
    let n = bank.inputs.len().min(n_vecs);
    let n_in = (prog.n_inputs as usize).min(MAX_SUPER_INPUTS);
    let mut h0 = 0x9E37_79B9_7F4A_7C15u64 ^ (n as u64);
    let mut h1 = 0xC2B2_AE3D_27D4_EB4Fu64 ^ ((n as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    for idx in 0..n {
        let v = eval_prog_cpu(prog, &bank.inputs[idx][..n_in]);
        let step = (idx as u64).wrapping_add(1).wrapping_mul(0x517C_C1B7_2722_0A95);
        h0 = mix64(h0 ^ v.lo.wrapping_add(step));
        h1 = mix64(h1 ^ v.hi.wrapping_add(v.lo.rotate_left(17)) ^ step.rotate_left(31));
        h0 = h0.wrapping_add(h1);
        h1 = h1.rotate_left(23) ^ h0;
    }
    (h0 as u128) | ((h1 as u128) << 64)
}

// ============================================================================
// Adversarial + CEGIS Test Vector Bank (`64 -> 256 -> 1024` scalable tiers)
// ============================================================================

/// Adversarial + SAT-counterexample test vector bank scaling smoothly from 64 -> 256 -> 1024 vectors.
#[derive(Clone, Debug)]
pub struct VecBank {
    pub ty: SuperType,
    pub n_inputs: u8,
    pub inputs: Vec<[Val128; MAX_SUPER_INPUTS]>,
    pub expected: Vec<Val128>,
    /// Count of SAT counterexamples pinned at the front for ultra-fast rejection.
    pub cegis_count: usize,
}

const ADVERSARIAL_SCALARS: &[u64] = &[
    0,
    1,
    2,
    3,
    4,
    7,
    8,
    15,
    16,
    31,
    32,
    63,
    64,
    127,
    128,
    255,
    u64::MAX,
    u64::MAX - 1,
    u64::MAX - 2,
    0x7FFF_FFFF_FFFF_FFFF,
    0x8000_0000_0000_0000,
    0x7FFF_FFFF,
    0x8000_0000,
    0xFFFF_FFFF,
    0x0000_7FFF,
    0x0000_8000,
    0x0000_FFFF,
    0x5555_5555_5555_5555,
    0xAAAA_AAAA_AAAA_AAAA,
    0x0F0F_0F0F_0F0F_0F0F,
    0xF0F0_F0F0_F0F0_F0F0,
    0x0101_0101_0101_0101,
    0x8080_8080_8080_8080,
    0x00FF_00FF_00FF_00FF,
    0xFF00_FF00_FF00_FF00,
    0x1234_5678_9ABC_DEF0,
    0xFEDC_BA98_7654_3210,
    0xDEAD_BEEF_CAFE_BABE,
];

impl VecBank {
    /// Generates a deterministic adversarial + randomized vector bank of size `n_vecs` (clamped to `1..=1024`).
    pub fn generate_for(spec: &SuperProg, n_vecs: usize, seed: u64) -> Self {
        let mut bank = Self {
            ty: spec.ty,
            n_inputs: spec.n_inputs,
            inputs: Vec::new(),
            expected: Vec::new(),
            cegis_count: 0,
        };
        bank.grow(spec, n_vecs.clamp(1, MAX_VEC_BANK), seed);
        bank
    }

    /// Grows the vector bank up to `target_vecs` (`<= MAX_VEC_BANK`) without disturbing existing CEGIS counterexamples.
    pub fn grow(&mut self, spec: &SuperProg, target_vecs: usize, seed: u64) {
        let target = target_vecs.clamp(1, MAX_VEC_BANK);
        let n_in = (self.n_inputs as usize).min(MAX_SUPER_INPUTS);
        let mut rng = seed ^ ((self.inputs.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) ^ 0xA076_1D64_78BD_642F;
        let next_u64 = |st: &mut u64| -> u64 {
            *st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
            mix64(*st)
        };

        // Harvest up to 8 unique non-zero scalar constants from `spec` (`c`, `c - 1`, `c + 1`) so
        // comparison/tag/mask cones (`x == c`, `x < c`, `(x & m) == k`) test exact boundary inputs inside
        // the 64-vector GPU filter instead of letting `Const(0)` pass 64 random vectors and trigger CEGIS!
        let mut spec_edges: Vec<u64> = Vec::new();
        if self.inputs.is_empty() && self.ty.is_scalar() {
            let mask = self.ty.scalar_mask();
            let mut push_edge = |v: u64| {
                let m = v & mask;
                if m != 0 && !spec_edges.contains(&m) && spec_edges.len() < 16 {
                    spec_edges.push(m);
                }
            };
            for inst in &spec.insts {
                if matches!(
                    inst.op,
                    SuperOp::Const
                        | SuperOp::AddImm
                        | SuperOp::SubImm
                        | SuperOp::AndImm
                        | SuperOp::OrImm
                        | SuperOp::XorImm
                ) {
                    let c = inst.imm & mask;
                    if c > 1 && c != mask {
                        push_edge(c);
                        push_edge(c.wrapping_sub(1));
                        push_edge(c.wrapping_add(1));
                    }
                }
            }
        }

        while self.inputs.len() < target {
            let idx = self.inputs.len();
            let mut row = [Val128::ZERO; MAX_SUPER_INPUTS];
            if idx < ADVERSARIAL_SCALARS.len() {
                for j in 0..n_in {
                    let lo = ADVERSARIAL_SCALARS[(idx + j * 5) % ADVERSARIAL_SCALARS.len()];
                    let hi = if self.ty.is_vec() {
                        ADVERSARIAL_SCALARS[(idx + j * 7 + 11) % ADVERSARIAL_SCALARS.len()]
                    } else {
                        0
                    };
                    row[j] = Val128 { lo, hi }.mask_for(self.ty);
                }
            } else if idx < ADVERSARIAL_SCALARS.len() + spec_edges.len() {
                let e_idx = idx - ADVERSARIAL_SCALARS.len();
                let ev = spec_edges[e_idx];
                for j in 0..n_in {
                    let lo = if j == 0 { ev } else { spec_edges[(e_idx + j) % spec_edges.len()] };
                    row[j] = Val128 { lo, hi: 0 }.mask_for(self.ty);
                }
            } else {
                for j in 0..n_in {
                    let lo = next_u64(&mut rng);
                    let hi = if self.ty.is_vec() { next_u64(&mut rng) } else { 0 };
                    row[j] = Val128 { lo, hi }.mask_for(self.ty);
                }
            }
            let exp = eval_prog_cpu(spec, &row[..n_in]).mask_for(self.ty);
            self.inputs.push(row);
            self.expected.push(exp);
        }
    }

    /// Injects a SAT counterexample at the front of the bank so broken candidates fail on vector 0.
    /// Returns `true` if inserted (not already present).
    pub fn push_counterexample(&mut self, mut inputs: [Val128; MAX_SUPER_INPUTS], expected: Val128) -> bool {
        let n_in = (self.n_inputs as usize).min(MAX_SUPER_INPUTS);
        for v in &mut inputs[..n_in] {
            *v = v.mask_for(self.ty);
        }
        let exp = expected.mask_for(self.ty);
        if self.inputs.iter().any(|r| r[..n_in] == inputs[..n_in]) {
            return false;
        }
        let pos = self.cegis_count.min(self.inputs.len()).min(32);
        if self.inputs.len() >= MAX_VEC_BANK {
            self.inputs.pop();
            self.expected.pop();
        }
        self.inputs.insert(pos, inputs);
        self.expected.insert(pos, exp);
        self.cegis_count = self.cegis_count.saturating_add(1);
        true
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.inputs.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.inputs.is_empty()
    }
}

// ============================================================================
// Apple M-Series Microarchitecture Cost Model (Latency + Throughput + Size + Regs)
// ============================================================================

/// Per-op Apple Silicon execution characteristics (`10` = 1.0 cycle).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OpCostInfo {
    /// Execution latency in tenths of a cycle (`10` = 1 cyc, `30` = 3 cyc).
    pub lat_x10: u16,
    /// Integer ALU uops (Apple M-series: 6-wide integer ALU).
    pub alu_uops: u8,
    /// Integer multiply/MAC uops (Apple M-series: 2-wide IMUL).
    pub mul_uops: u8,
    /// NEON/ASIMD uops (Apple M-series: 4-wide 128-bit NEON).
    pub neon_uops: u8,
    /// Integer divider uops (not fully pipelined; high penalty).
    pub div_uops: u8,
    /// Encoded ARM64 instruction words (`1` word = 4 bytes).
    pub words: u8,
}

/// Complete Apple Silicon cost tuple returned by [`AppleCostModel::cost`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct AppleCost {
    /// Critical-path DAG latency in tenths of a cycle.
    pub crit_lat_x10: u32,
    /// Execution-unit throughput bottleneck in tenths of a cycle.
    pub thru_x10: u32,
    /// Encoded ARM64 machine-code size in bytes.
    pub code_bytes: u32,
    /// Peak simultaneously live virtual registers.
    pub reg_pressure: u8,
    /// Primary comparison score (lower is strictly better).
    pub score: u32,
}

impl AppleCost {
    #[inline]
    pub const fn is_strictly_better_than(self, other: Self) -> bool {
        if self.score != other.score {
            return self.score < other.score;
        }
        if self.crit_lat_x10 != other.crit_lat_x10 {
            return self.crit_lat_x10 < other.crit_lat_x10;
        }
        if self.code_bytes != other.code_bytes {
            return self.code_bytes < other.code_bytes;
        }
        self.reg_pressure < other.reg_pressure
    }
}

/// Target microarchitecture for [`AppleCostModel`] cost-guided extraction and search.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum SuperArch {
    /// Apple Silicon ARM64 (M1/M2/M3/M4: 8-wide decode, 6 ALU, 2 MUL, 4 NEON, fused shifted-ALU & `csinc`/`ubfx`).
    #[default]
    Arm64,
    /// Modern x86_64 (Skylake/Zen4/Rosetta: 3-op `lea`, native `tzcnt`/`lzcnt`/`bswap`/`cmovcc`, 14 GPRs).
    X86_64,
}

/// Target-aware microarchitecture cost model (defaults to Apple M-series ARM64:
/// 8-wide decode/retire, 6 integer ALUs, 2 integer multipliers, 4×128-bit NEON pipes;
/// also models modern x86_64 when `arch == SuperArch::X86_64`).
#[derive(Clone, Copy, Debug, Default)]
pub struct AppleCostModel {
    pub prefer_size: bool,
    pub arch: SuperArch,
}

impl AppleCostModel {
    pub const SPEED: Self = Self { prefer_size: false, arch: SuperArch::Arm64 };
    pub const SIZE: Self = Self { prefer_size: true, arch: SuperArch::Arm64 };
    pub const X64_SPEED: Self = Self { prefer_size: false, arch: SuperArch::X86_64 };
    pub const X64_SIZE: Self = Self { prefer_size: true, arch: SuperArch::X86_64 };

    #[inline]
    pub const fn new(prefer_size: bool) -> Self {
        Self { prefer_size, arch: SuperArch::Arm64 }
    }

    #[inline]
    pub const fn for_arch(prefer_size: bool, arch: SuperArch) -> Self {
        Self { prefer_size, arch }
    }

    /// Estimates how many 4-byte ARM64 words are needed to materialize `val` via `movz`/`movn`/`movk`.
    #[inline]
    pub const fn imm_words(val: u64, ty: SuperType) -> u8 {
        let v = val & ty.scalar_mask();
        let inv = (!v) & ty.scalar_mask();
        let mut nz = 0u8;
        let mut iz = 0u8;
        let chunks = if matches!(ty, SuperType::I64 | SuperType::V128) { 4 } else { 2 };
        let mut k = 0u32;
        while k < chunks {
            if ((v >> (k * 16)) & 0xFFFF) != 0 { nz += 1; }
            if ((inv >> (k * 16)) & 0xFFFF) != 0 { iz += 1; }
            k += 1;
        }
        let w = if nz < iz { nz } else { iz };
        if w == 0 { 1 } else { w }
    }

    /// Returns `true` iff `val` fits in an x86_64 sign-extended 32-bit immediate (`imm32`).
    #[inline]
    pub const fn x64_fits_simm32(val: u64, ty: SuperType) -> bool {
        if !matches!(ty, SuperType::I64 | SuperType::V128) {
            return true;
        }
        let sv = val as i64;
        sv >= (i32::MIN as i64) && sv <= (i32::MAX as i64)
    }

    #[inline]
    pub const fn op_info_self(&self, op: SuperOp, ty: SuperType, imm: u64) -> OpCostInfo {
        Self::op_info_for_arch(self.arch, op, ty, imm)
    }

    #[inline]
    pub const fn op_info_for_arch(arch: SuperArch, op: SuperOp, ty: SuperType, imm: u64) -> OpCostInfo {
        match arch {
            SuperArch::Arm64 => Self::op_info(op, ty, imm),
            SuperArch::X86_64 => Self::op_info_x64(op, ty, imm),
        }
    }

    #[inline]
    pub const fn op_info_x64(op: SuperOp, ty: SuperType, imm: u64) -> OpCostInfo {
        use SuperOp::*;
        match op {
            Nop | Copy => OpCostInfo { lat_x10: 0, alu_uops: 0, mul_uops: 0, neon_uops: 0, div_uops: 0, words: 0 },
            Const => {
                let v = imm & ty.scalar_mask();
                if v == 0 {
                    // `xor eax, eax` — 2 bytes, zero-latency idiom!
                    OpCostInfo { lat_x10: 5, alu_uops: 1, mul_uops: 0, neon_uops: 0, div_uops: 0, words: 1 }
                } else if Self::x64_fits_simm32(v, ty) || v <= (u32::MAX as u64) {
                    OpCostInfo { lat_x10: 10, alu_uops: 1, mul_uops: 0, neon_uops: 0, div_uops: 0, words: 1 }
                } else {
                    // 10-byte `movabs r64, imm64`
                    OpCostInfo { lat_x10: 10, alu_uops: 1, mul_uops: 0, neon_uops: 0, div_uops: 0, words: 3 }
                }
            }
            ConstVec => OpCostInfo { lat_x10: 20, alu_uops: 0, mul_uops: 0, neon_uops: 1, div_uops: 0, words: 2 },
            Add | Sub | Neg | And | Or | Xor | Not | Shl | LShr | AShr | Ror | ShlImm | LShrImm | AShrImm
            | RorImm | Rev16 | Rev32 | Rev64 | SExt | ZExt | Trunc => {
                OpCostInfo { lat_x10: 10, alu_uops: 1, mul_uops: 0, neon_uops: 0, div_uops: 0, words: 1 }
            }
            Clz | Ctz => {
                // Native x86_64 `bsr`/`lzcnt` & `bsf`/`tzcnt` (far cheaper than `rbit + clz`!).
                OpCostInfo { lat_x10: 20, alu_uops: 1, mul_uops: 0, neon_uops: 0, div_uops: 0, words: 1 }
            }
            Popcnt => OpCostInfo { lat_x10: 30, alu_uops: 1, mul_uops: 0, neon_uops: 0, div_uops: 0, words: 1 },
            AddImm | SubImm | AndImm | OrImm | XorImm => {
                let v = imm & ty.scalar_mask();
                if Self::x64_fits_simm32(v, ty) {
                    OpCostInfo { lat_x10: 10, alu_uops: 1, mul_uops: 0, neon_uops: 0, div_uops: 0, words: 1 }
                } else {
                    OpCostInfo { lat_x10: 20, alu_uops: 2, mul_uops: 0, neon_uops: 0, div_uops: 0, words: 3 }
                }
            }
            AddLsl => {
                // 3-operand x86_64 `lea r, [a + b * (1 << s)]` for `s <= 3` is 1 single-cycle uop!
                let s = (imm as u32) & ty.shift_mask();
                if s <= 3 {
                    OpCostInfo { lat_x10: 10, alu_uops: 1, mul_uops: 0, neon_uops: 0, div_uops: 0, words: 1 }
                } else {
                    OpCostInfo { lat_x10: 20, alu_uops: 2, mul_uops: 0, neon_uops: 0, div_uops: 0, words: 2 }
                }
            }
            Bic | Orn | Eon | AddLsr | AddAsr | SubLsl | SubLsr | SubAsr | AndLsl | AndLsr | AndAsr | OrLsl
            | OrLsr | OrAsr | XorLsl | XorLsr | XorAsr => {
                // Baseline x86_64 expands shifted-ALU & inverted-ALU into 2 instructions (`shift/not + op`).
                OpCostInfo { lat_x10: 20, alu_uops: 2, mul_uops: 0, neon_uops: 0, div_uops: 0, words: 2 }
            }
            Ubfx => {
                let lsb = (imm & 63) as u32;
                if lsb == 0 {
                    OpCostInfo { lat_x10: 10, alu_uops: 1, mul_uops: 0, neon_uops: 0, div_uops: 0, words: 1 }
                } else {
                    OpCostInfo { lat_x10: 20, alu_uops: 2, mul_uops: 0, neon_uops: 0, div_uops: 0, words: 2 }
                }
            }
            Sbfx => OpCostInfo { lat_x10: 20, alu_uops: 2, mul_uops: 0, neon_uops: 0, div_uops: 0, words: 2 },
            Extr => OpCostInfo { lat_x10: 30, alu_uops: 3, mul_uops: 0, neon_uops: 0, div_uops: 0, words: 3 },
            Bfi => OpCostInfo { lat_x10: 30, alu_uops: 4, mul_uops: 0, neon_uops: 0, div_uops: 0, words: 4 },
            Cls => OpCostInfo { lat_x10: 40, alu_uops: 4, mul_uops: 0, neon_uops: 0, div_uops: 0, words: 4 },
            Rbit => {
                // No hardware `rbit` on x86_64: expands to bswap + bit-reversal mask cascade!
                OpCostInfo { lat_x10: 60, alu_uops: 6, mul_uops: 0, neon_uops: 0, div_uops: 0, words: 6 }
            }
            Abs | MinS | MaxS | MinU | MaxU => {
                OpCostInfo { lat_x10: 20, alu_uops: 2, mul_uops: 0, neon_uops: 0, div_uops: 0, words: 2 }
            }
            SatAddU | SatSubU | SatAddS | SatSubS => {
                OpCostInfo { lat_x10: 25, alu_uops: 3, mul_uops: 0, neon_uops: 0, div_uops: 0, words: 3 }
            }
            Mul => OpCostInfo { lat_x10: 30, alu_uops: 0, mul_uops: 1, neon_uops: 0, div_uops: 0, words: 1 },
            MAdd | MSub => OpCostInfo { lat_x10: 40, alu_uops: 1, mul_uops: 1, neon_uops: 0, div_uops: 0, words: 2 },
            SMulH | UMulH => OpCostInfo { lat_x10: 40, alu_uops: 0, mul_uops: 1, neon_uops: 0, div_uops: 0, words: 2 },
            UDiv | SDiv | URem | SRem => {
                OpCostInfo { lat_x10: 150, alu_uops: 0, mul_uops: 0, neon_uops: 0, div_uops: 1, words: 2 }
            }
            ICmpEq | ICmpNe | ICmpULt | ICmpULe | ICmpSLt | ICmpSLe | ICmpEq0 | ICmpSGe0 => {
                OpCostInfo { lat_x10: 15, alu_uops: 2, mul_uops: 0, neon_uops: 0, div_uops: 0, words: 2 }
            }
            CSel => OpCostInfo { lat_x10: 20, alu_uops: 2, mul_uops: 0, neon_uops: 0, div_uops: 0, words: 2 },
            CSInc | CSInv | CSNeg => {
                // No fused `csinc`/`csinv`/`csneg` on x86_64: expands to `inc/not/neg + cmp + cmovcc`.
                OpCostInfo { lat_x10: 30, alu_uops: 3, mul_uops: 0, neon_uops: 0, div_uops: 0, words: 3 }
            }
            // ---- 128-bit SSE2 / SSE4.1 SIMD ----
            VecBsl | VecBit | VecBif => {
                // Emulates bitwise select via `pand + pandn + por` on SSE2.
                OpCostInfo { lat_x10: 25, alu_uops: 0, mul_uops: 0, neon_uops: 3, div_uops: 0, words: 3 }
            }
            VecEor3 => OpCostInfo { lat_x10: 20, alu_uops: 0, mul_uops: 0, neon_uops: 2, div_uops: 0, words: 2 },
            VecAdd16B | VecAdd8H | VecAdd4S | VecAdd2D | VecSub16B | VecSub8H | VecSub4S | VecSub2D | VecAbs4S
            | VecAbs2D | VecSMin4S | VecSMax4S | VecUMin4S | VecUMax4S | VecSMin16B | VecSMax16B | VecUMin16B
            | VecUMax16B | VecCmEq16B | VecCmEq4S | VecCmGt4S | VecCmGt2D | VecAnd | VecOr | VecXor | VecNot
            | VecBic | VecShl4S | VecUShr4S | VecSShr4S | VecShl2D => {
                OpCostInfo { lat_x10: 10, alu_uops: 0, mul_uops: 0, neon_uops: 1, div_uops: 0, words: 1 }
            }
            VecMul4S | VecMul8H | VecPmull | VecCnt => {
                OpCostInfo { lat_x10: 30, alu_uops: 0, mul_uops: 0, neon_uops: 1, div_uops: 0, words: 2 }
            }
            VecAddv16B | VecAddv4S => {
                OpCostInfo { lat_x10: 40, alu_uops: 0, mul_uops: 0, neon_uops: 3, div_uops: 0, words: 3 }
            }
        }
    }

    #[inline]
    pub const fn op_info(op: SuperOp, ty: SuperType, imm: u64) -> OpCostInfo {
        use SuperOp::*;
        match op {
            Nop | Copy => OpCostInfo { lat_x10: 0, alu_uops: 0, mul_uops: 0, neon_uops: 0, div_uops: 0, words: 0 },
            Const => {
                let w = Self::imm_words(imm, ty);
                OpCostInfo { lat_x10: (w as u16) * 10, alu_uops: w, mul_uops: 0, neon_uops: 0, div_uops: 0, words: w }
            }
            ConstVec => OpCostInfo { lat_x10: 20, alu_uops: 0, mul_uops: 0, neon_uops: 2, div_uops: 0, words: 2 },
            Add | Sub | Neg | And | Or | Xor | Not | Bic | Orn | Eon | Shl | LShr | AShr | Ror | Extr | ShlImm
            | LShrImm | AShrImm | RorImm | Clz | Cls | Rbit | Rev16 | Rev32 | Rev64 | Ubfx | Sbfx | Bfi | SExt
            | ZExt | Trunc => {
                OpCostInfo { lat_x10: 10, alu_uops: 1, mul_uops: 0, neon_uops: 0, div_uops: 0, words: 1 }
            }
            AddImm | SubImm => {
                let v = imm & ty.scalar_mask();
                let fits12 = v <= 0xFFF || (v & 0xFFF == 0 && (v >> 12) <= 0xFFF);
                if fits12 {
                    OpCostInfo { lat_x10: 10, alu_uops: 1, mul_uops: 0, neon_uops: 0, div_uops: 0, words: 1 }
                } else {
                    let w = Self::imm_words(imm, ty) + 1;
                    OpCostInfo { lat_x10: 20, alu_uops: w, mul_uops: 0, neon_uops: 0, div_uops: 0, words: w }
                }
            }
            AndImm | OrImm | XorImm => {
                // ARM64 logical bitmask immediates encode ANY contiguous run of 1s or 0s (including
                // power-of-2 alignment masks `!(2^s - 1)`, low masks `(2^s - 1)`, and shifted bitfields
                // `((1<<w)-1) << lsb`) in 1 single-cycle instruction; arbitrary masks take movz/movk + alu.
                let mask = ty.scalar_mask();
                let v = imm & mask;
                let inv = (!v) & mask;
                let v_run = if v != 0 && v != mask {
                    let s = v >> v.trailing_zeros();
                    s == u64::MAX || s.wrapping_add(1).is_power_of_two()
                } else {
                    true
                };
                let inv_run = if inv != 0 && inv != mask {
                    let s = inv >> inv.trailing_zeros();
                    s == u64::MAX || s.wrapping_add(1).is_power_of_two()
                } else {
                    true
                };
                let w = if v_run || inv_run { 1 } else { 2 };
                OpCostInfo { lat_x10: (w as u16) * 10, alu_uops: w, mul_uops: 0, neon_uops: 0, div_uops: 0, words: w }
            }
            AddLsl | AddLsr | AddAsr | SubLsl | SubLsr | SubAsr | AndLsl | AndLsr | AndAsr | OrLsl | OrLsr
            | OrAsr | XorLsl | XorLsr | XorAsr => {
                OpCostInfo { lat_x10: 10, alu_uops: 1, mul_uops: 0, neon_uops: 0, div_uops: 0, words: 1 }
            }
            Ctz => OpCostInfo { lat_x10: 20, alu_uops: 2, mul_uops: 0, neon_uops: 0, div_uops: 0, words: 2 },
            Popcnt => OpCostInfo { lat_x10: 40, alu_uops: 1, mul_uops: 0, neon_uops: 2, div_uops: 0, words: 3 },
            Abs | MinS | MaxS | MinU | MaxU => {
                // `cmp + csneg/csel` = 2 words, 2 cycles on Apple Silicon.
                OpCostInfo { lat_x10: 20, alu_uops: 2, mul_uops: 0, neon_uops: 0, div_uops: 0, words: 2 }
            }
            SatAddU | SatSubU | SatAddS | SatSubS => {
                OpCostInfo { lat_x10: 25, alu_uops: 3, mul_uops: 0, neon_uops: 0, div_uops: 0, words: 3 }
            }
            Mul | MAdd | MSub => {
                OpCostInfo { lat_x10: 30, alu_uops: 0, mul_uops: 1, neon_uops: 0, div_uops: 0, words: 1 }
            }
            SMulH | UMulH => {
                OpCostInfo { lat_x10: 40, alu_uops: 0, mul_uops: 1, neon_uops: 0, div_uops: 0, words: 1 }
            }
            UDiv | SDiv => {
                OpCostInfo { lat_x10: 110, alu_uops: 0, mul_uops: 0, neon_uops: 0, div_uops: 1, words: 1 }
            }
            URem | SRem => {
                OpCostInfo { lat_x10: 140, alu_uops: 0, mul_uops: 1, neon_uops: 0, div_uops: 1, words: 2 }
            }
            ICmpEq | ICmpNe | ICmpULt | ICmpULe | ICmpSLt | ICmpSLe | ICmpEq0 | ICmpSGe0 | CSel | CSInc | CSInv
            | CSNeg => {
                // `cmp + cset/csel` (often fused to 1 word when condition is already in flags)
                OpCostInfo { lat_x10: 15, alu_uops: 2, mul_uops: 0, neon_uops: 0, div_uops: 0, words: 2 }
            }
            // ---- 128-bit NEON SIMD (Apple Silicon: 4-wide NEON, 2-cycle ALU, 3-cycle MUL/ADDV/PMULL) ----
            VecAdd16B | VecAdd8H | VecAdd4S | VecAdd2D | VecSub16B | VecSub8H | VecSub4S | VecSub2D | VecAbs4S
            | VecAbs2D | VecSMin4S | VecSMax4S | VecUMin4S | VecUMax4S | VecSMin16B | VecSMax16B | VecUMin16B
            | VecUMax16B | VecCmEq16B | VecCmEq4S | VecCmGt4S | VecCmGt2D | VecAnd | VecOr | VecXor | VecNot
            | VecBic | VecBsl | VecBit | VecBif | VecShl4S | VecUShr4S | VecSShr4S | VecShl2D | VecCnt | VecEor3 => {
                OpCostInfo { lat_x10: 20, alu_uops: 0, mul_uops: 0, neon_uops: 1, div_uops: 0, words: 1 }
            }
            VecMul4S | VecMul8H | VecPmull => {
                OpCostInfo { lat_x10: 30, alu_uops: 0, mul_uops: 0, neon_uops: 1, div_uops: 0, words: 1 }
            }
            VecAddv16B | VecAddv4S => {
                OpCostInfo { lat_x10: 40, alu_uops: 0, mul_uops: 0, neon_uops: 2, div_uops: 0, words: 1 }
            }
        }
    }

    /// Computes exact critical-path latency, execution-port throughput, code size, and peak register pressure.
    pub fn cost(&self, prog: &SuperProg) -> AppleCost {
        let n_in = (prog.n_inputs as usize).min(MAX_SUPER_INPUTS);
        let n_ops = prog.insts.len().min(MAX_SUPER_OPS);
        let total_regs = n_in + n_ops;

        let mut ready = [0u32; MAX_SUPER_REGS];
        let mut total_alu = 0u32;
        let mut total_mul = 0u32;
        let mut total_neon = 0u32;
        let mut total_div = 0u32;
        let mut total_words = 0u32;

        // Backward last-use table for peak register pressure.
        let mut last_use = [0usize; MAX_SUPER_REGS];
        if (prog.out_reg as usize) < total_regs {
            last_use[prog.out_reg as usize] = n_ops;
        }
        for (k, inst) in prog.insts.iter().enumerate().take(n_ops) {
            let ar = inst.op.arity();
            if ar >= 1 && (inst.a as usize) < total_regs {
                last_use[inst.a as usize] = last_use[inst.a as usize].max(k);
            }
            if ar >= 2 && (inst.b as usize) < total_regs {
                last_use[inst.b as usize] = last_use[inst.b as usize].max(k);
            }
            if ar >= 3 && (inst.c as usize) < total_regs {
                last_use[inst.c as usize] = last_use[inst.c as usize].max(k);
            }
        }

        let mut peak_live = 0u8;
        for (k, inst) in prog.insts.iter().enumerate().take(n_ops) {
            let info = self.op_info_self(inst.op, prog.ty, inst.imm);
            let ar = inst.op.arity();
            let mut dep = 0u32;
            if ar >= 1 {
                dep = dep.max(ready[inst.a as usize]);
            }
            if ar >= 2 {
                dep = dep.max(ready[inst.b as usize]);
            }
            if ar >= 3 {
                dep = dep.max(ready[inst.c as usize]);
            }
            ready[n_in + k] = dep + info.lat_x10 as u32;
            total_alu += info.alu_uops as u32;
            total_mul += info.mul_uops as u32;
            total_neon += info.neon_uops as u32;
            total_div += info.div_uops as u32;
            total_words += info.words as u32;

            // Count registers live across instruction `k`.
            let mut live_now = 0u8;
            for r in 0..=(n_in + k) {
                if last_use[r] >= k {
                    live_now = live_now.saturating_add(1);
                }
            }
            if live_now > peak_live {
                peak_live = live_now;
            }
        }

        let crit_lat_x10 = ready.get(prog.out_reg as usize).copied().unwrap_or(0);
        let total_uops = total_alu + total_mul + total_neon + total_div;
        let (decode_w, alu_w, mul_w, neon_w, div_cyc, spill_thresh) = match self.arch {
            // Apple Silicon M-series: 8-wide decode, 6-wide ALU, 2-wide MUL, 4-wide NEON, 6 cyc/div, 28 GPRs.
            SuperArch::Arm64 => (8u32, 6u32, 2u32, 4u32, 60u32, 12u8),
            // Modern x86_64: 6-wide decode, 4-wide ALU, 1-wide MUL, 3-wide SIMD, 8 cyc/div, 14 GPRs.
            SuperArch::X86_64 => (6u32, 4u32, 1u32, 3u32, 80u32, 8u8),
        };
        let decode_x10 = (total_uops * 10).div_ceil(decode_w);
        let alu_x10 = (total_alu * 10).div_ceil(alu_w);
        let mul_x10 = (total_mul * 10).div_ceil(mul_w);
        let neon_x10 = (total_neon * 10).div_ceil(neon_w);
        let div_x10 = total_div * div_cyc;
        let thru_x10 = decode_x10.max(alu_x10).max(mul_x10).max(neon_x10).max(div_x10);

        let code_bytes = total_words * 4;
        let spill_pen = if peak_live > spill_thresh { ((peak_live - spill_thresh) as u32) * 12 } else { 0 };
        let score = if self.prefer_size {
            code_bytes * 16 + crit_lat_x10 + spill_pen
        } else {
            crit_lat_x10.max(thru_x10) * 10 + code_bytes + spill_pen
        };
        AppleCost { crit_lat_x10, thru_x10, code_bytes, reg_pressure: peak_live, score }
    }
}

// ============================================================================
// GPU Packing Bridges (`SuperProg` / `VecBank` -> `GpuSuperCand` / `GpuSuperVecs`)
// ============================================================================

/// Packs a [`SuperProg`] into a 200-byte POD [`GpuSuperCand`] for `Evaluator::eval_super_batch` /
/// `Evaluator::fingerprint_super_batch` / `Evaluator::score_super_batch`, using `consts` for wide 64/128-bit constants.
pub fn pack_super_cand(prog: &SuperProg, consts: &[Val128; MAX_CONST_POOL]) -> Option<GpuSuperCand> {
    pack_super_insts(prog.ty, &prog.insts, prog.out_reg, consts)
}

/// Zero-allocation slice variant of [`pack_super_cand`] for hot inner loops (e.g. GPU Obs-Equiv packing).
pub fn pack_super_insts(
    ty: SuperType,
    insts: &[SuperInst],
    out_reg: u8,
    consts: &[Val128; MAX_CONST_POOL],
) -> Option<GpuSuperCand> {
    // (The kernels know no vector operations in programs of a scalar type.)
    if insts.len() > MAX_SUPER_GPU_OPS || (!ty.is_vec() && insts.iter().any(|i| i.op.is_vec())) {
        return None;
    }
    let mut cand = GpuSuperCand {
        header: (insts.len() as u32) | ((out_reg as u32) << 8),
        pad: 0,
        insts: [GpuSuperInst::default(); MAX_SUPER_GPU_OPS],
    };
    let mask = ty.scalar_mask();
    let sm = ty.shift_mask();
    for (idx, inst) in insts.iter().enumerate() {
        let mut opc = inst.op.as_u8();
        let imm32: u32 = match inst.op {
            SuperOp::Const => {
                let v = inst.imm & mask;
                let sext_rt = ((v as i32) as i64 as u64) & mask;
                if sext_rt == v {
                    v as u32
                } else if let Some(pi) = consts.iter().position(|c| (c.lo & mask) == v) {
                    opc = SUPER_OP_CONST_POOL;
                    pi as u32
                } else {
                    return None;
                }
            }
            SuperOp::ConstVec => {
                let v = Val128 { lo: inst.imm, hi: inst.imm_hi };
                if v.hi == 0 && ((v.lo as i32) as i64 as u64) == v.lo {
                    v.lo as u32
                } else if let Some(pi) = consts.iter().position(|&c| c == v) {
                    opc = SUPER_OP_CONST_VEC_POOL;
                    pi as u32
                } else {
                    return None;
                }
            }
            SuperOp::AddImm | SuperOp::SubImm | SuperOp::AndImm | SuperOp::OrImm | SuperOp::XorImm => {
                let v = inst.imm & mask;
                if (((v as i32) as i64 as u64) & mask) != v {
                    return None;
                }
                v as u32
            }
            SuperOp::ShlImm
            | SuperOp::LShrImm
            | SuperOp::AShrImm
            | SuperOp::RorImm
            | SuperOp::Extr
            | SuperOp::AddLsl
            | SuperOp::AddLsr
            | SuperOp::AddAsr
            | SuperOp::SubLsl
            | SuperOp::SubLsr
            | SuperOp::SubAsr
            | SuperOp::AndLsl
            | SuperOp::AndLsr
            | SuperOp::AndAsr
            | SuperOp::OrLsl
            | SuperOp::OrLsr
            | SuperOp::OrAsr
            | SuperOp::XorLsl
            | SuperOp::XorLsr
            | SuperOp::XorAsr => (inst.imm as u32) & sm,
            SuperOp::Ubfx | SuperOp::Sbfx | SuperOp::Bfi => (inst.imm as u32) & 0x3F3F,
            SuperOp::SExt | SuperOp::ZExt | SuperOp::Trunc => (inst.imm as u32).clamp(1, 64),
            SuperOp::VecShl4S | SuperOp::VecUShr4S | SuperOp::VecSShr4S => (inst.imm as u32) & 31,
            SuperOp::VecShl2D => (inst.imm as u32) & 63,
            _ => 0,
        };
        let word0 = (opc as u32)
            | ((inst.a as u32) << 8)
            | ((inst.b as u32) << 16)
            | ((inst.c as u32) << 24);
        cand.insts[idx] = GpuSuperInst { word0, imm: imm32 };
    }
    Some(cand)
}

/// Losslessly unpacks a [`GpuSuperCand`] back into a [`SuperProg`] using the same `consts` pool.
/// Used by zero-alloc GPU STOKE-PT so only winning/zero-error candidates allocate a `SuperProg`!
pub fn unpack_super_cand(
    cand: &GpuSuperCand,
    ty: SuperType,
    n_inputs: u8,
    consts: &[Val128; MAX_CONST_POOL],
) -> Option<SuperProg> {
    let n_insts = ((cand.header & 0xFF) as usize).min(MAX_SUPER_GPU_OPS);
    let out_reg = ((cand.header >> 8) & 0xFF) as u8;
    let mask = ty.scalar_mask();
    let mut insts = Vec::with_capacity(n_insts);
    for gi in &cand.insts[..n_insts] {
        let raw_op = (gi.word0 & 0xFF) as u8;
        let a = ((gi.word0 >> 8) & 0xFF) as u8;
        let b = ((gi.word0 >> 16) & 0xFF) as u8;
        let c = ((gi.word0 >> 24) & 0xFF) as u8;
        let (op, imm, imm_hi) = if raw_op == SUPER_OP_CONST_POOL {
            (SuperOp::Const, consts[(gi.imm & 7) as usize].lo & mask, 0)
        } else if raw_op == SUPER_OP_CONST_VEC_POOL {
            let v = consts[(gi.imm & 7) as usize];
            (SuperOp::ConstVec, v.lo, v.hi)
        } else {
            let op = SuperOp::from_u8(raw_op)?;
            match op {
                SuperOp::Const
                | SuperOp::AddImm
                | SuperOp::SubImm
                | SuperOp::AndImm
                | SuperOp::OrImm
                | SuperOp::XorImm => (op, ((gi.imm as i32) as i64 as u64) & mask, 0),
                SuperOp::ConstVec => (op, (gi.imm as i32) as i64 as u64, 0),
                _ => (op, gi.imm as u64, 0),
            }
        };
        insts.push(SuperInst { op, a, b, c, imm, imm_hi });
    }
    let prog = SuperProg::new(ty, n_inputs, insts, out_reg);
    prog.is_valid().then_some(prog)
}

/// Packs the first `n_vecs` (`<= 64`) rows of `bank` and `consts` into a [`GpuSuperVecs`] for Metal GPU dispatch.
pub fn pack_super_vecs(bank: &VecBank, consts: &[Val128; MAX_CONST_POOL], n_vecs: usize) -> GpuSuperVecs {
    let n = bank.inputs.len().min(n_vecs).min(N_FAST_VECS);
    let n_in = (bank.n_inputs as usize).min(MAX_SUPER_GPU_INPUTS);
    let mut gv = GpuSuperVecs {
        ty: bank.ty as u32,
        bits: bank.ty.bits(),
        n_vecs: n as u32,
        n_inputs: n_in as u32,
        mask: bank.ty.scalar_mask(),
        pad: 0,
        consts: [GpuVal128::default(); MAX_SUPER_GPU_CONSTS],
        inputs: [[GpuVal128::default(); MAX_SUPER_GPU_INPUTS]; N_FAST_VECS],
        expected: [GpuVal128::default(); N_FAST_VECS],
    };
    for i in 0..MAX_SUPER_GPU_CONSTS {
        gv.consts[i] = GpuVal128 { lo: consts[i].lo, hi: consts[i].hi };
    }
    for v in 0..n {
        for i in 0..n_in {
            gv.inputs[v][i] = GpuVal128 { lo: bank.inputs[v][i].lo, hi: bank.inputs[v][i].hi };
        }
        gv.expected[v] = GpuVal128 { lo: bank.expected[v].lo, hi: bank.expected[v].hi };
    }
    gv
}
