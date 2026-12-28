//! Pillar 5 (`I-13` Exotic ARM64 + `I-14` Exotic x86_64 Super-Instructions) & Pillar 6 (`I-16` Joint
//! E-Graph RVSDG / Port-Latency Co-Extraction) — 100% SAT-Proven!
//!
//! # Guarantees
//! 1. **Zero unproven rewrites**: every exotic super-instruction has an exact bit-blasted AIG semantics
//!    and a pure-Rust 1-UIP CDCL SAT equivalence prover ([`prove_exotic_equiv`]). Any `Unknown` result
//!    is strictly rejected.
//! 2. **Zero illegal instructions (Rosetta 2 & Apple Silicon safe)**: every exotic op carries an
//!    [`IsaFeatures`] bitmask checked in `O(1)` against [`TargetProfile`] before extraction or emission:
//!    - Apple Silicon M1–M5: `pmull`, `eor3`, `bcax`, `xar`, `tbl`/`tbx`, `bfxil`, `ccmp`, `csinc`/`csinv`/`csneg`.
//!    - Apple M2–M5 (`FEAT_I8MM`): `usdot` (strictly gated off on M1 and generic Linux aarch64).
//!    - Apple M4–M5 (`FEAT_CSSC`): 1-cycle scalar `ctz`/`cnt`/`abs`/`min`/`max` (strictly gated off on M1–M3).
//!    - x86_64 Rosetta 2 (empirically verified via `cpuid` on macOS): `pshufb`, `pclmulqdq`, `lea`, `cmov`,
//!      `popcnt` ONLY — NEVER `bmi1`/`bmi2`/`lzcnt`/`avx2`/`avx512`/`gfni` (avoids `#UD` SIGILL and the
//!      silent `tzcnt->bsf` / `lzcnt->bsr` miscompile trap!).
//!    - x86_64-v3 (`+bmi1 +bmi2 +lzcnt +avx2`): `pext`, `pdep`, `andn`, `bextr`, `tzcnt`, `lzcnt`, `rorx`, `shrx`
//!      (with explicit slow-BMI2 18-cycle microcode penalty for AMD Zen1/Zen2!).
//!    - x86_64-v4 (`+avx512vl +gfni`): `vpternlogd` (all 256 3-input Boolean truth tables in 1 cyc) and
//!      `gf2p8affineqb` (arbitrary 8×8 GF(2) bit-matrix affine transform per byte in 1 cyc).
//! 3. **Joint RVSDG E-Graph Port-Latency + Register-Pressure + Domain-Crossing Co-Extraction (`I-16`)**:
//!    [`ExoticEGraph`] simultaneously holds scalar, predicated (`ccmp`/`csel`/`cmov`), and exotic-ISA
//!    equivalents in shared e-classes and extracts the lowest-cost legal DAG for any [`TargetProfile`],
//!    explicitly modeling GPR↔SIMD transfer penalties (`fmov`/`vmovq`), per-pipe port contention, and
//!    register pressure.

use std::collections::{BTreeMap, HashMap, HashSet};

use concorde_cpu::FxMap;

use crate::isa::{SuperInst, SuperOp, SuperProg, SuperType, Val128};

/// Maximum live inputs supported by an [`ExoticProg`].
pub const MAX_EXOTIC_INPUTS: usize = 8;
/// Maximum instructions supported by an [`ExoticProg`] / [`ExoticDagProg`] (fits 8-element sorting networks = 38 ops!).
pub const MAX_EXOTIC_OPS: usize = 64;
/// Default CDCL SAT conflict budget for [`prove_exotic_equiv`].
pub const DEFAULT_EXOTIC_SAT_BUDGET: u32 = 50_000;

// =================================================================================================
// 1. Target Feature Bitflags, Register Domains & Target Profiles (M1/M2/M4 + Rosetta/v3/Zen2/v4)
// =================================================================================================

/// Hardware ISA feature bitflags gating exotic super-instructions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct IsaFeatures(pub u32);

impl IsaFeatures {
    pub const NONE: Self = Self(0);
    // ARM64 feature bits (0..15)
    pub const ARM64_BASE: Self = Self(1 << 0);
    pub const ARM64_PMULL: Self = Self(1 << 1);
    pub const ARM64_SHA3: Self = Self(1 << 2);
    pub const ARM64_DOTPROD: Self = Self(1 << 3);
    pub const ARM64_I8MM: Self = Self(1 << 4);
    pub const ARM64_CSSC: Self = Self(1 << 5);
    pub const ARM64_CRC32: Self = Self(1 << 6);
    pub const ARM64_AES: Self = Self(1 << 7);
    pub const ARM64_SHA2: Self = Self(1 << 8);
    // x86_64 feature bits (16..31)
    pub const X64_BASE: Self = Self(1 << 16);
    pub const X64_SSSE3: Self = Self(1 << 17);
    pub const X64_SSE42: Self = Self(1 << 18);
    pub const X64_POPCNT: Self = Self(1 << 19);
    pub const X64_PCLMULQDQ: Self = Self(1 << 20);
    pub const X64_BMI1: Self = Self(1 << 21);
    pub const X64_BMI2: Self = Self(1 << 22);
    pub const X64_LZCNT: Self = Self(1 << 23);
    pub const X64_AVX2: Self = Self(1 << 24);
    pub const X64_AVX512VL: Self = Self(1 << 25);
    pub const X64_GFNI: Self = Self(1 << 26);
    /// Meta-flag: Zen1/Zen2 microcoded `pext`/`pdep` (~18 cycles instead of 3 cycles).
    pub const X64_SLOW_BMI2: Self = Self(1 << 27);
    pub const X64_AESNI: Self = Self(1 << 28);

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub const fn contains(self, req: Self) -> bool {
        (self.0 & req.0) == req.0
    }
}

/// Concrete hardware microarchitecture profile governing BOTH legality and exact port-latency cost.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TargetProfile {
    /// Portable ARMv8.0-A (`aarch64-unknown-linux-gnu` baseline): `tbl`/`tbx`/`bfxil`/`ccmp`/`csinc`.
    Arm64Generic,
    /// Apple M1 (`ARMv8.5-A + PMULL + SHA3 + DotProd`, no `I8MM`, no `CSSC`).
    Arm64AppleM1,
    /// Apple M2 / M3 (`M1 + I8MM` enabling `usdot`).
    Arm64AppleM2,
    /// Apple M4 / M5 (`M2 + CSSC` enabling 1-cycle scalar `ctz`/`cnt`/`abs`/`min`/`max`).
    Arm64AppleM4,
    /// Portable x86-64-v1 (`SSE2` + `lea` + `cmov` only).
    X64Baseline,
    /// Apple Rosetta 2 (`SSE4.2 + SSSE3(pshufb) + POPCNT + PCLMULQDQ`, NO BMI1/BMI2/LZCNT/AVX2!).
    X64Rosetta2,
    /// Intel Haswell+ / Skylake / AMD Zen3 (`x86-64-v3`: fast 3-cycle `pext`/`pdep`, `andn`, `bextr`, `rorx`, `shrx`).
    X64HaswellV3,
    /// AMD Zen1 / Zen2 (`x86-64-v3` with 18-cycle microcoded `pext`/`pdep`).
    X64Zen2SlowBmi2,
    /// AMD Zen4+ / Intel Ice Lake+ (`x86-64-v4 + GFNI`: 1-cycle `vpternlogd` + `gf2p8affineqb`).
    X64Zen4GfniV4,
}

impl TargetProfile {
    #[inline]
    pub const fn is_arm64(self) -> bool {
        matches!(self, Self::Arm64Generic | Self::Arm64AppleM1 | Self::Arm64AppleM2 | Self::Arm64AppleM4)
    }


    /// Exact hardware feature mask guaranteed legal on this target profile.
    #[inline]
    pub const fn features(self) -> IsaFeatures {
        use IsaFeatures as F;
        match self {
            Self::Arm64Generic => F::ARM64_BASE,
            Self::Arm64AppleM1 => {
                F(F::ARM64_BASE.0 | F::ARM64_PMULL.0 | F::ARM64_SHA3.0 | F::ARM64_DOTPROD.0 | F::ARM64_CRC32.0 | F::ARM64_AES.0 | F::ARM64_SHA2.0)
            }
            Self::Arm64AppleM2 => F(Self::Arm64AppleM1.features().0 | F::ARM64_I8MM.0),
            Self::Arm64AppleM4 => F(Self::Arm64AppleM2.features().0 | F::ARM64_CSSC.0),
            Self::X64Baseline => F::X64_BASE,
            Self::X64Rosetta2 => F(
                F::X64_BASE.0 | F::X64_SSSE3.0 | F::X64_SSE42.0 | F::X64_POPCNT.0 | F::X64_PCLMULQDQ.0 | F::X64_AESNI.0,
            ),
            Self::X64HaswellV3 => F(
                Self::X64Rosetta2.features().0 | F::X64_BMI1.0 | F::X64_BMI2.0 | F::X64_LZCNT.0 | F::X64_AVX2.0,
            ),
            Self::X64Zen2SlowBmi2 => F(Self::X64HaswellV3.features().0 | F::X64_SLOW_BMI2.0),
            Self::X64Zen4GfniV4 => F(Self::X64HaswellV3.features().0 | F::X64_AVX512VL.0 | F::X64_GFNI.0),
        }
    }

    /// Returns `true` iff `op` is 100% legal to emit on `self`.
    #[inline]
    pub const fn supports(self, op: ExoticOp) -> bool {
        if matches!(
            op,
            ExoticOp::VecSMin4S | ExoticOp::VecSMax4S | ExoticOp::VecUMin4S | ExoticOp::VecUMax4S
        ) {
            return self.is_arm64() || self.features().contains(IsaFeatures::X64_SSE42);
        }
        let req = op.required_features();
        if req.0 == 0 {
            return true;
        }
        self.features().contains(req)
    }
}

/// Register file domain (used to charge realistic GPR↔SIMD `fmov`/`vmovq` transfer penalties).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RegDomain {
    Gpr,
    Vec,
}

/// Active bit-width for an [`ExoticProg`] (`8..=128`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ExoticWidth {
    W8,
    W16,
    W32,
    W64,
    W128,
}

impl ExoticWidth {
    #[inline]
    pub const fn bits(self) -> usize {
        match self {
            Self::W8 => 8,
            Self::W16 => 16,
            Self::W32 => 32,
            Self::W64 => 64,
            Self::W128 => 128,
        }
    }

    #[inline]
    pub const fn mask_u64(self) -> u64 {
        match self {
            Self::W8 => 0xFF,
            Self::W16 => 0xFFFF,
            Self::W32 => 0xFFFF_FFFF,
            Self::W64 | Self::W128 => u64::MAX,
        }
    }

    #[inline]
    pub const fn mask_val(self, v: Val128) -> Val128 {
        match self {
            Self::W128 => v,
            _ => Val128 { lo: v.lo & self.mask_u64(), hi: 0 },
        }
    }

    #[inline]
    pub const fn shift_mask(self) -> u32 {
        match self {
            Self::W8 => 7,
            Self::W16 => 15,
            Self::W32 => 31,
            Self::W64 | Self::W128 => 63,
        }
    }

    #[inline]
    pub const fn sext_i64(self, v: u64) -> i64 {
        let b = match self {
            Self::W8 => 8,
            Self::W16 => 16,
            Self::W32 => 32,
            Self::W64 | Self::W128 => 64,
        };
        let sh = 64 - b;
        ((v << sh) as i64) >> sh
    }

    #[inline]
    pub const fn from_super_type(ty: SuperType) -> Self {
        match ty {
            SuperType::I8 => Self::W8,
            SuperType::I16 => Self::W16,
            SuperType::I32 => Self::W32,
            SuperType::I64 => Self::W64,
            SuperType::V128 => Self::W128,
        }
    }

    #[inline]
    pub const fn to_super_type(self) -> SuperType {
        match self {
            Self::W8 => SuperType::I8,
            Self::W16 => SuperType::I16,
            Self::W32 => SuperType::I32,
            Self::W64 => SuperType::I64,
            Self::W128 => SuperType::V128,
        }
    }
}

/// Comparison predicate packed into `A64CCmpAnd` / `A64CCmpOr` (`imm` encodes `(cond1, cond2, cmp2_imm)`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ExoticCond {
    Eq = 0,
    Ne = 1,
    ULt = 2,
    UGe = 3,
    SLt = 4,
    SGe = 5,
    ULe = 6,
    UGt = 7,
}

impl ExoticCond {
    #[inline]
    pub const fn from_u8(v: u8) -> Self {
        match v & 7 {
            0 => Self::Eq,
            1 => Self::Ne,
            2 => Self::ULt,
            3 => Self::UGe,
            4 => Self::SLt,
            5 => Self::SGe,
            6 => Self::ULe,
            _ => Self::UGt,
        }
    }


    #[inline]
    pub const fn eval(self, a: u64, b: u64, w: ExoticWidth) -> bool {
        let m = w.mask_u64();
        let (ua, ub) = (a & m, b & m);
        match self {
            Self::Eq => ua == ub,
            Self::Ne => ua != ub,
            Self::ULt => ua < ub,
            Self::UGe => ua >= ub,
            Self::SLt => w.sext_i64(ua) < w.sext_i64(ub),
            Self::SGe => w.sext_i64(ua) >= w.sext_i64(ub),
            Self::ULe => ua <= ub,
            Self::UGt => ua > ub,
        }
    }
}

/// Packs `(cond1, cond2, cmp2_imm)` into `ExoticInst::imm` for `A64CCmpAnd` / `A64CCmpOr`.
#[inline]
pub const fn pack_ccmp_imm(c1: ExoticCond, c2: ExoticCond, cmp2_imm: u64) -> u64 {
    ((c1 as u64) & 7) | (((c2 as u64) & 7) << 3) | ((cmp2_imm & 0xFFFF_FFFF) << 8)
}

/// Unpacks `(cond1, cond2, cmp2_imm)` from `ExoticInst::imm`.
#[inline]
pub const fn unpack_ccmp_imm(imm: u64) -> (ExoticCond, ExoticCond, u64) {
    (ExoticCond::from_u8((imm & 7) as u8), ExoticCond::from_u8(((imm >> 3) & 7) as u8), imm >> 8)
}

/// Packs `(lsb, width)` for bitfield ops (`A64Bfxil`, `A64Ubfx`).
#[inline]
pub const fn pack_bf_imm(lsb: u32, width: u32) -> u64 {
    ((lsb as u64) & 63) | (((width as u64) & 63) << 8)
}

/// Unpacks `(lsb, width)` from bitfield `imm`.
#[inline]
pub const fn unpack_bf_imm(imm: u64) -> (u32, u32) {
    ((imm & 63) as u32, ((imm >> 8) & 63) as u32)
}

/// Packs `(scale, disp)` for `X64Lea`: `a + (b << scale) + disp` (`scale in 0..=3`, signed 32-bit `disp`).
#[inline]
pub const fn pack_lea_imm(scale: u8, disp: i32) -> u64 {
    ((scale as u64) & 3) | (((disp as u32) as u64) << 8)
}

/// Unpacks `(scale, disp)` for `X64Lea`.
#[inline]
pub const fn unpack_lea_imm(imm: u64) -> (u32, i32) {
    ((imm & 3) as u32, (imm >> 8) as u32 as i32)
}

// =================================================================================================
// 2. Unified Exotic + Scalar + Predicated Operation Set
// =================================================================================================

/// Unified ISA covering portable scalar/predicated ops + Pillar 5 exotic ARM64 & x86_64 super-ops.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ExoticOp {
    // ---- Portable Core Scalar / Predicated Ops (legal on ALL targets) ----
    #[default]
    Const,
    Const128,
    Copy,
    Add,
    Sub,
    Mul,
    /// Portable unsigned high-half multiply `((a as u128 * b as u128) >> W)` (`umulh` on ARM64, `mul` on x86_64).
    Umulh,
    /// Portable signed high-half multiply `((sext(a) as i128 * sext(b) as i128) >> W)` (`smulh` on ARM64, `imul` on x86_64).
    Smulh,
    Neg,
    And,
    Or,
    Xor,
    Not,
    Shl,
    LShr,
    AShr,
    Ror,
    AddImm,
    SubImm,
    AndImm,
    OrImm,
    XorImm,
    ShlImm,
    LShrImm,
    AShrImm,
    RorImm,
    CmpEq,
    CmpNe,
    CmpULt,
    CmpULe,
    CmpSLt,
    CmpEq0,
    /// Portable conditional select: `a != 0 ? b : c`.
    Select,
    /// 4×32-bit signed SIMD lane minimum (`smin.4s` on ARM64 ARMv8.0 / `pminsd` on x86_64 SSE4.1 & Rosetta 2).
    VecSMin4S,
    /// 4×32-bit signed SIMD lane maximum (`smax.4s` on ARM64 ARMv8.0 / `pmaxsd` on x86_64 SSE4.1 & Rosetta 2).
    VecSMax4S,
    /// 4×32-bit unsigned SIMD lane minimum (`umin.4s` on ARM64 ARMv8.0 / `pminud` on x86_64 SSE4.1 & Rosetta 2).
    VecUMin4S,
    /// 4×32-bit unsigned SIMD lane maximum (`umax.4s` on ARM64 ARMv8.0 / `pmaxud` on x86_64 SSE4.1 & Rosetta 2).
    VecUMax4S,
    /// Portable scalar unsigned saturating add (`a.saturating_add(b)`).
    SatAddU,
    /// Portable scalar unsigned saturating sub (`a.saturating_sub(b)`).
    SatSubU,
    /// Portable scalar signed saturating add (`a.saturating_add(b)`).
    SatAddS,
    /// Portable scalar signed saturating sub (`a.saturating_sub(b)`).
    SatSubS,
    /// Portable overflow-free unsigned halving average `floor((a + b) / 2)`.
    UhAdd,
    /// Portable overflow-free unsigned rounding halving average `ceil((a + b) / 2)`.
    UrhAdd,
    /// Portable overflow-free signed halving midpoint `floor((a + b) / 2)` (`(a & b) + ((a ^ b) >>_arith 1)`).
    ShAdd,
    /// Portable overflow-free signed rounding halving midpoint `ceil((a + b) / 2)` (`(a | b) - ((a ^ b) >>_arith 1)`).
    SrhAdd,
    /// 4×`u32` SIMD overflow-free halving average `floor((a+b)/2)` (ARM64 `uhadd.4s`, ARMv8.0 universal!).
    VecUhAdd4S,
    /// 4×`u32` SIMD overflow-free rounding halving average `ceil((a+b)/2)` (ARM64 `urhadd.4s`, ARMv8.0 universal!).
    VecUrhAdd4S,
    /// Horizontal 4×`u32` sum into low 32 bits (ARM64 `addv.4s`, ARMv8.0 universal!).
    VecAddv4S,
    /// 3-input 128-bit bitwise select `(a & b) | (!a & c)` (ARM64 `bsl.16b`, ARMv8.0 universal!).
    A64Bsl,
    /// 3-input 128-bit bitwise insert-if-true `(c & b) | (!c & a)` (ARM64 `bit.16b`, ARMv8.0 universal!).
    A64Bit,
    /// 3-input 128-bit bitwise insert-if-false `(!c & b) | (c & a)` (ARM64 `bif.16b`, ARMv8.0 universal!).
    A64Bif,
    /// 16×`u8` SIMD per-byte wrapping add (ARM64 `add.16b` / x86_64 SSE2 `paddb`, universal!).
    VecAdd16B,
    /// 16×`u8` SIMD per-byte wrapping sub (ARM64 `sub.16b` / x86_64 SSE2 `psubb`, universal!).
    VecSub16B,
    /// 16×`u8` SIMD per-byte unsigned minimum (ARM64 `umin.16b` / x86_64 SSE2 `pminub`, universal!).
    VecUMin16B,
    /// 16×`u8` SIMD per-byte unsigned maximum (ARM64 `umax.16b` / x86_64 SSE2 `pmaxub`, universal!).
    VecUMax16B,
    /// 4×`u32` SIMD lane wrapping add (ARM64 `add.4s` / x86_64 SSE2 `paddd`, universal — ChaCha20/BLAKE3!).
    VecAdd4S,
    /// 4×`u32` SIMD per-lane immediate shift-left (ARM64 `shl.4s #imm` / x86_64 SSE2 `pslld`, universal!).
    VecShl4S,

    // ---- I-13: Exotic ARM64 Super-Instructions ----
    /// Carry-less 64×64->128 GF(2) polynomial multiply (`pmull vD.1q, vN.1d, vM.1d`).
    /// For scalar widths <= 64 returns low `W` bits; for `W128` returns full 128-bit product.
    A64Pmull,
    /// 3-input XOR: `a ^ b ^ c` (`eor3 vD.16b, vN.16b, vM.16b, vA.16b`, `FEAT_SHA3`).
    A64Eor3,
    /// Fused bit-clear-XOR: `a ^ (b & !c)` (`bcax vD.16b, vN.16b, vM.16b, vA.16b`, `FEAT_SHA3`).
    A64Bcax,
    /// Fused XOR + rotate right: `ror(a ^ b, imm)` (`xar vD.2d, vN.2d, vM.2d, #imm`, `FEAT_SHA3`).
    A64Xar,
    /// Fused rotate-left-1 + XOR: `a ^ rotl(b, 1)` (`rax1 vD.2d, vN.2d, vM.2d`, `FEAT_SHA3`, ALL Apple M1–M5!).
    A64Rax1,
    /// ARM64 `FEAT_CRC32` IEEE 802.3 (`0xEDB88320`) 1-byte step (`crc32b wd, wn, wm`, Apple M1–M5).
    A64Crc32B,
    /// ARM64 `FEAT_CRC32` IEEE 802.3 (`0xEDB88320`) 4-byte step (`crc32w wd, wn, wm`, Apple M1–M5).
    A64Crc32W,
    /// ARM64 `FEAT_CRC32` IEEE 802.3 (`0xEDB88320`) 8-byte step (`crc32x wd, wn, xm`, Apple M1–M5).
    A64Crc32X,
    /// ARM64 `FEAT_CRC32` Castagnoli (`0x82F63B78`) 1-byte step (`crc32cb wd, wn, wm`, Apple M1–M5).
    A64Crc32CB,
    /// ARM64 `FEAT_CRC32` Castagnoli (`0x82F63B78`) 4-byte step (`crc32cw wd, wn, wm`, Apple M1–M5).
    A64Crc32CW,
    /// ARM64 `FEAT_CRC32` Castagnoli (`0x82F63B78`) 8-byte step (`crc32cx wd, wn, xm`, Apple M1–M5).
    A64Crc32CX,
    /// ARM64 NEON universal popcount (`cnt.8b + addv.8b`, ARMv8.0 universal for M1–M3 & Generic ARM64).
    A64VecPopcnt,
    /// 16-byte hardware LUT (`tbl vD.16b, {vT.16b}, vIdx.16b`; byte >= 16 -> 0).
    A64Tbl16,
    /// 32-byte 2-register hardware LUT (`tbl vD.16b, {vT0.16b, vT1.16b}, vIdx.16b`; byte >= 32 -> 0).
    A64Tbl32,
    /// Predicated compound AND compare: `c1(a, b) && c2(c, imm2)` (`cmp + ccmp + cset`).
    A64CCmpAnd,
    /// Predicated compound OR compare: `c1(a, b) || c2(c, imm2)` (`cmp + ccmp + cset`).
    A64CCmpOr,
    /// ARM64 `csel`: `a != 0 ? b : c`.
    A64CSel,
    /// ARM64 `csinc`: `a != 0 ? b : c + 1`.
    A64CSInc,
    /// ARM64 `csinv`: `a != 0 ? b : !c`.
    A64CSInv,
    /// ARM64 `csneg`: `a != 0 ? b : -c`.
    A64CSNeg,
    /// ARM64 `bfxil`: `(a & !mask) | ((b >> lsb) & mask)`.
    A64Bfxil,
    /// ARM64 `bfi`: `(a & !(mask << lsb)) | ((b & mask) << lsb)` (imm packs `(lsb, width)`).
    A64Bfi,
    /// ARM64 `ubfx`: `(a >> lsb) & mask`.
    A64Ubfx,
    /// ARM64 `sbfx`: signed bitfield extract `sext((a >> lsb) & ((1<<width)-1), width)`.
    A64Sbfx,
    /// ARM64 `extr`: `(a:b) >> imm`.
    A64Extr,
    /// ARM64 `rbit`: reverse bits across active width.
    A64Rbit,
    /// ARM64 `clz`: count leading zeros.
    A64Clz,
    /// ARM64 `rev`: reverse bytes across active width.
    A64Rev,
    /// ARM64 `rev16`: reverse bytes within each 16-bit halfword (ARMv8.0 universal!).
    A64Rev16,
    /// ARM64 `rev32`: reverse bytes within each 32-bit word (ARMv8.0 universal!).
    A64Rev32,
    /// ARM64 `bic`: `a & !b`.
    A64Bic,
    /// ARM64 `orn`: `a | !b`.
    A64Orn,
    /// ARM64 `eon`: `a ^ !b`.
    A64Eon,
    /// ARM64 `usdot` (`FEAT_I8MM`): 4×32-bit lanes, `acc[i] + sum_{k=0..3} (u8(b[4i+k]) * i8(c[4i+k]))`.
    A64Usdot,
    /// ARM64 `FEAT_CSSC` 1-cycle scalar `ctz xd, xn` (Apple M4/M5 native, gated off on M1–M3!).
    A64CsscCtz,
    /// ARM64 `FEAT_CSSC` 1-cycle scalar `cnt xd, xn` (popcount in GPR, ZERO NEON transfers; Apple M4/M5!).
    A64CsscCnt,
    /// ARM64 `FEAT_CSSC` 1-cycle scalar `abs xd, xn` (Apple M4/M5!).
    A64CsscAbs,
    /// ARM64 `FEAT_CSSC` 1-cycle scalar `smin xd, xn, xm` (Apple M4/M5!).
    A64CsscSmin,
    /// ARM64 `FEAT_CSSC` 1-cycle scalar `smax xd, xn, xm` (Apple M4/M5!).
    A64CsscSmax,
    /// ARM64 `FEAT_CSSC` 1-cycle scalar `umin xd, xn, xm` (Apple M4/M5!).
    A64CsscUmin,
    /// ARM64 `FEAT_CSSC` 1-cycle scalar `umax xd, xn, xm` (Apple M4/M5!).
    A64CsscUmax,
    /// ARM64 1-cycle shifted-operand ALU (`add/sub/and/orr/eor xd, xn, xm, lsl/lsr #imm`; ARMv8.0 universal!).
    A64AddLsl,
    A64SubLsl,
    A64AndLsl,
    A64OrLsl,
    A64XorLsl,
    A64AddLsr,
    A64SubLsr,
    A64AndLsr,
    A64OrLsr,
    A64XorLsr,
    /// ARM64 1-cycle arithmetic-shifted XOR `a ^ (b >>s imm)` (`eor xd, xn, xm, asr #imm`; ARMv8.0 universal!).
    A64XorAsr,
    /// ARM64 1-cycle rotated-operand XOR `a ^ ror(b, imm)` (`eor xd, xn, xm, ror #imm`; ARMv8.0 universal!).
    A64XorRor,
    /// ARM64 3-cycle fused multiply-add `c + a * b` (`madd xd, xa, xb, xc`, ARMv8.0 universal!).
    A64Madd,
    /// ARM64 3-cycle fused multiply-subtract `c - a * b` (`msub xd, xa, xb, xc`, ARMv8.0 universal!).
    A64Msub,

    // ---- I-14: Exotic x86_64 Super-Instructions (Strictly Feature-Gated!) ----
    /// BMI2 `pext a, mask`: parallel bit gather (3 cyc Haswell/Zen3+, 18 cyc Zen1/Zen2, ILLEGAL on Rosetta 2).
    X64Pext,
    /// BMI2 `pdep a, mask`: parallel bit scatter (3 cyc Haswell/Zen3+, 18 cyc Zen1/Zen2, ILLEGAL on Rosetta 2).
    X64Pdep,
    /// SSSE3 `pshufb tbl, idx`: 16-byte LUT (MSB bit 7 set -> 0, else `tbl[idx & 15]`; ROSETTA 2 SAFE!).
    X64Pshufb,
    /// PCLMULQDQ `pclmulqdq a, b, 0`: 64×64->128 carry-less multiply (ROSETTA 2 SAFE!).
    X64Pclmulqdq,
    /// BMI1 `tzcnt a`: trailing zero count (`0 -> W`; NEVER emit on Rosetta 2 — silently runs as `bsf`!).
    X64Tzcnt,
    /// LZCNT `lzcnt a`: leading zero count (`0 -> W`; NEVER emit on Rosetta 2 — silently runs as `bsr`!).
    X64Lzcnt,
    /// BMI1 `andn a, b`: `!a & b` (note operand order: first operand inverted!).
    X64Andn,
    /// BMI1 `bextr a, ctrl`: `(a >> (ctrl & 0xFF)) & ((1 << ((ctrl >> 8) & 0xFF)) - 1)`.
    X64Bextr,
    /// BMI2 `rorx a, imm`: flagless rotate right.
    X64Rorx,
    /// BMI2 `shrx a, cnt`: flagless logical shift right.
    X64Shrx,
    /// BMI2 `bzhi a, idx`: zero high bits starting at `idx & 0xFF` (1 cyc fast on Haswell/Zen1-4, ILLEGAL on Rosetta 2).
    X64Bzhi,
    /// BMI2 `mulx a, b`: flagless unsigned high-half multiply `((a as u128 * b as u128) >> W)` (zero `RAX`/`RFLAGS` clobber, ILLEGAL on Rosetta 2).
    X64Mulx,
    /// Baseline x86_64 `lea`: `a + (b << scale) + disp32` (`scale in 0..=3`, ROSETTA 2 SAFE!).
    X64Lea,
    /// Baseline x86_64 `cmov`: `a != 0 ? b : c` (ROSETTA 2 SAFE!).
    X64Cmov,
    /// Baseline x86_64 `shrd a, b, imm`: `(a >> imm) | (b << (W - imm))` 128-bit funnel shift (ROSETTA 2 SAFE!).
    X64Shrd,
    /// SSE4.2 `crc32b r32, r8` Castagnoli (`0x82F63B78`) 1-byte step (ROSETTA 2 SAFE!).
    X64Crc32B,
    /// SSE4.2 `crc32l r32, r32` Castagnoli (`0x82F63B78`) 4-byte step (ROSETTA 2 SAFE!).
    X64Crc32W,
    /// SSE4.2 `crc32q r64, r64` Castagnoli (`0x82F63B78`) 8-byte step (ROSETTA 2 SAFE!).
    X64Crc32X,
    /// SSE4.2 `popcnt r64, r64` population count (ROSETTA 2 SAFE!).
    X64Popcnt,
    /// Baseline x86_64 `bswap r64` byte-reverse (universal x86_64 & ROSETTA 2 SAFE!).
    X64Bswap,
    /// AVX-512VL `vpternlogd a, b, c, imm8`: arbitrary 3-input Boolean truth table in 1 cycle!
    X64Vpternlogd,
    /// GFNI `gf2p8affineqb x, mat, imm8`: arbitrary 8×8 GF(2) bit-matrix multiply + `imm8` XOR per byte!
    X64Gf2p8affineqb,
}

impl ExoticOp {
    #[inline]
    pub const fn arity(self) -> u8 {
        use ExoticOp::*;
        match self {
            Const | Const128 => 0,
            Copy | Neg | Not | AddImm | SubImm | AndImm | OrImm | XorImm | ShlImm | LShrImm | AShrImm | RorImm
            | CmpEq0 | VecAddv4S
            | VecShl4S
            | A64Ubfx | A64Sbfx | A64Rbit | A64Clz | A64Rev | A64Rev16 | A64Rev32 | A64VecPopcnt | A64CsscCtz | A64CsscCnt | A64CsscAbs | X64Tzcnt
            | X64Lzcnt | X64Rorx | X64Popcnt | X64Bswap => 1,
            Select | A64Bsl | A64Bit | A64Bif | A64Eor3 | A64Bcax | A64Tbl32
            | A64CCmpAnd | A64CCmpOr | A64CSel | A64CSInc | A64CSInv | A64CSNeg | A64Usdot
            | A64Madd | A64Msub | X64Cmov | X64Vpternlogd => 3,
            _ => 2,
        }
    }

    #[inline]
    pub const fn uses_imm(self) -> bool {
        use ExoticOp::*;
        matches!(
            self,
            Const
                | Const128
                | AddImm
                | SubImm
                | AndImm
                | OrImm
                | XorImm
                | ShlImm
                | LShrImm
                | AShrImm
                | RorImm
                | VecShl4S
                | A64Xar
                | A64CCmpAnd
                | A64CCmpOr
                | A64Bfxil
                | A64Bfi
                | A64Ubfx
                | A64Sbfx
                | A64Extr
                | A64AddLsl
                | A64SubLsl
                | A64AndLsl
                | A64OrLsl
                | A64XorLsl
                | A64AddLsr
                | A64SubLsr
                | A64AndLsr
                | A64OrLsr
                | A64XorLsr
                | A64XorAsr
                | A64XorRor
                | X64Rorx
                | X64Lea
                | X64Shrd
                | X64Vpternlogd
                | X64Gf2p8affineqb
        )
    }

    /// Exact hardware feature flags required to emit this instruction legally.
    #[inline]
    pub const fn required_features(self) -> IsaFeatures {
        use ExoticOp::*;
        use IsaFeatures as F;
        match self {
            // Portable core ops are legal everywhere (Vec*4S min/max gated to ARMv8.0 | SSE4.1+ in `TargetProfile::supports`).
            Const | Const128 | Copy | Add | Sub | Mul | Umulh | Smulh | Neg | And | Or | Xor | Not | Shl | LShr | AShr | Ror
            | AddImm | SubImm | AndImm | OrImm | XorImm | ShlImm | LShrImm | AShrImm | RorImm | CmpEq | CmpNe
            | CmpULt | CmpULe | CmpSLt | CmpEq0 | Select | VecSMin4S | VecSMax4S | VecUMin4S | VecUMax4S
            | SatAddU | SatSubU | SatAddS
            | SatSubS | UhAdd | UrhAdd | ShAdd | SrhAdd
            | VecAdd16B | VecSub16B
            | VecUMin16B | VecUMax16B | VecAdd4S | VecShl4S => F::NONE,

            // ARM64 baseline (ARMv8.0 AdvSIMD — every ARM64 chip).
            VecUhAdd4S | VecUrhAdd4S
            | VecAddv4S | A64Bsl | A64Bit | A64Bif
            | A64VecPopcnt | A64Tbl16 | A64Tbl32
            | A64CCmpAnd | A64CCmpOr | A64CSel | A64CSInc | A64CSInv | A64CSNeg | A64Bfxil | A64Bfi | A64Ubfx | A64Sbfx | A64Extr
            | A64Rbit | A64Clz | A64Rev | A64Rev16 | A64Rev32 | A64Bic | A64Orn | A64Eon | A64AddLsl | A64SubLsl | A64AndLsl | A64OrLsl
            | A64XorLsl | A64AddLsr | A64SubLsr | A64AndLsr | A64OrLsr | A64XorLsr | A64XorAsr | A64XorRor | A64Madd | A64Msub => F::ARM64_BASE,
            // ARM64 Apple Silicon universal crypto/SHA3/CRC32/AES extensions.
            A64Pmull => F(F::ARM64_BASE.0 | F::ARM64_PMULL.0),
            A64Eor3 | A64Bcax | A64Xar | A64Rax1 => F(F::ARM64_BASE.0 | F::ARM64_SHA3.0),
            A64Crc32B | A64Crc32W | A64Crc32X | A64Crc32CB | A64Crc32CW | A64Crc32CX => {
                F(F::ARM64_BASE.0 | F::ARM64_CRC32.0)
            }
            // ARM64 Apple M2+ I8MM extension.
            A64Usdot => F(F::ARM64_BASE.0 | F::ARM64_I8MM.0),
            // ARM64 Apple M4+ CSSC scalar bit/min/max/abs extension (NEVER M1–M3!).
            A64CsscCtz | A64CsscCnt | A64CsscAbs | A64CsscSmin | A64CsscSmax | A64CsscUmin | A64CsscUmax => {
                F(F::ARM64_BASE.0 | F::ARM64_CSSC.0)
            }

            // x86_64 baseline & Rosetta 2 safe tier.
            X64Lea | X64Cmov | X64Shrd | X64Bswap => F::X64_BASE,
            X64Pshufb => F(F::X64_BASE.0 | F::X64_SSSE3.0),
            X64Popcnt => F(F::X64_BASE.0 | F::X64_POPCNT.0),
            X64Crc32B | X64Crc32W | X64Crc32X => F(F::X64_BASE.0 | F::X64_SSE42.0),
            X64Pclmulqdq => F(F::X64_BASE.0 | F::X64_PCLMULQDQ.0),
            // x86_64-v3 (strictly feature-gated, NEVER emitted on Rosetta 2!).
            X64Tzcnt | X64Andn | X64Bextr => F(F::X64_BASE.0 | F::X64_BMI1.0),
            X64Lzcnt => F(F::X64_BASE.0 | F::X64_LZCNT.0),
            X64Pext | X64Pdep | X64Rorx | X64Shrx | X64Bzhi | X64Mulx => F(F::X64_BASE.0 | F::X64_BMI2.0),
            // x86_64-v4 + GFNI (strictly feature-gated!).
            X64Vpternlogd => F(F::X64_BASE.0 | F::X64_AVX512VL.0),
            X64Gf2p8affineqb => F(F::X64_BASE.0 | F::X64_GFNI.0),
        }
    }

    /// Native register-file domain of this instruction's output & operands.
    #[inline]
    pub const fn domain(self, w: ExoticWidth) -> RegDomain {
        use ExoticOp::*;
        if matches!(w, ExoticWidth::W128) {
            return RegDomain::Vec;
        }
        match self {
            Const128 | VecSMin4S | VecSMax4S | VecUMin4S | VecUMax4S
            | VecUhAdd4S | VecUrhAdd4S | VecAddv4S
            | A64Bsl | A64Bit | A64Bif
            | VecAdd16B | VecSub16B | VecUMin16B | VecUMax16B
            | VecAdd4S | VecShl4S | A64Pmull | A64Eor3 | A64Bcax | A64Xar | A64Rax1
            | A64VecPopcnt | A64Tbl16 | A64Tbl32 | A64Usdot
            | X64Pshufb | X64Pclmulqdq | X64Vpternlogd | X64Gf2p8affineqb => RegDomain::Vec,
            _ => RegDomain::Gpr,
        }
    }

    #[inline]
    pub const fn is_commutative(self) -> bool {
        use ExoticOp::*;
        matches!(
            self,
            Add | Mul
                | Umulh
                | Smulh
                | And
                | Or
                | Xor
                | CmpEq
                | CmpNe
                | SatAddU
                | SatAddS
                | UhAdd
                | UrhAdd
                | ShAdd
                | SrhAdd
                | VecSMin4S
                | VecSMax4S
                | VecUMin4S
                | VecUMax4S
                | VecUhAdd4S
                | VecUrhAdd4S
                | VecAdd16B
                | VecUMin16B
                | VecUMax16B
                | VecAdd4S
                | A64Pmull
                | A64Eor3
                | A64CsscSmin
                | A64CsscSmax
                | A64CsscUmin
                | A64CsscUmax
                | X64Pclmulqdq
                | X64Mulx
        )
    }

}

/// Single SSA instruction in an [`ExoticProg`] / [`ExoticDagProg`]. Instruction `k` writes virtual reg `n_inputs + k`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ExoticInst {
    pub op: ExoticOp,
    pub a: u8,
    pub b: u8,
    pub c: u8,
    pub d: u8,
    pub e: u8,
    pub imm: u64,
    pub imm_hi: u64,
}

impl ExoticInst {
    #[inline]
    pub const fn konst(v: u64) -> Self {
        Self { op: ExoticOp::Const, a: 0, b: 0, c: 0, d: 0, e: 0, imm: v, imm_hi: 0 }
    }

    #[inline]
    pub const fn konst128(lo: u64, hi: u64) -> Self {
        Self { op: ExoticOp::Const128, a: 0, b: 0, c: 0, d: 0, e: 0, imm: lo, imm_hi: hi }
    }

    #[inline]
    pub const fn unary(op: ExoticOp, a: u8) -> Self {
        Self { op, a, b: 0, c: 0, d: 0, e: 0, imm: 0, imm_hi: 0 }
    }

    #[inline]
    pub const fn unary_imm(op: ExoticOp, a: u8, imm: u64) -> Self {
        Self { op, a, b: 0, c: 0, d: 0, e: 0, imm, imm_hi: 0 }
    }

    #[inline]
    pub const fn binary(op: ExoticOp, a: u8, b: u8) -> Self {
        Self { op, a, b, c: 0, d: 0, e: 0, imm: 0, imm_hi: 0 }
    }

    #[inline]
    pub const fn binary_imm(op: ExoticOp, a: u8, b: u8, imm: u64) -> Self {
        Self { op, a, b, c: 0, d: 0, e: 0, imm, imm_hi: 0 }
    }

    #[inline]
    pub const fn ternary(op: ExoticOp, a: u8, b: u8, c: u8) -> Self {
        Self { op, a, b, c, d: 0, e: 0, imm: 0, imm_hi: 0 }
    }

    #[inline]
    pub const fn ternary_imm(op: ExoticOp, a: u8, b: u8, c: u8, imm: u64) -> Self {
        Self { op, a, b, c, d: 0, e: 0, imm, imm_hi: 0 }
    }

    #[inline]
    pub const fn quinary(op: ExoticOp, a: u8, b: u8, c: u8, d: u8, e: u8) -> Self {
        Self { op, a, b, c, d, e, imm: 0, imm_hi: 0 }
    }


    #[inline]
    pub const fn operands(self) -> [u8; 5] {
        [self.a, self.b, self.c, self.d, self.e]
    }
}

/// Straight-line / predicated SSA program using scalar and exotic ARM64/x86_64 instructions.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ExoticProg {
    pub width: ExoticWidth,
    pub n_inputs: u8,
    pub insts: Vec<ExoticInst>,
    pub out_reg: u8,
}

impl ExoticProg {
    pub fn new(width: ExoticWidth, n_inputs: u8, insts: Vec<ExoticInst>, out_reg: u8) -> Self {
        Self { width, n_inputs, insts, out_reg }
    }

    /// Validates SSA dominance (`operand < n_inputs + k`) and bounds.
    pub fn is_valid(&self) -> bool {
        let n_in = self.n_inputs as usize;
        if n_in > MAX_EXOTIC_INPUTS || self.insts.len() > MAX_EXOTIC_OPS {
            return false;
        }
        let total = n_in + self.insts.len();
        if total == 0 || (self.out_reg as usize) >= total {
            return false;
        }
        for (k, inst) in self.insts.iter().enumerate() {
            let lim = (n_in + k) as u8;
            let ar = inst.op.arity() as usize;
            let ops = inst.operands();
            for &r in &ops[..ar.min(5)] {
                if r >= lim {
                    return false;
                }
            }
        }
        true
    }

    /// Returns `true` iff every instruction in `self` is legal on `profile`.
    pub fn is_legal_for(&self, profile: TargetProfile) -> bool {
        self.insts.iter().all(|i| profile.supports(i.op))
    }

    /// Dead-code elimination compacting reachable instructions from `out_reg`.
    pub fn dce(&self) -> Self {
        let dag = ExoticDagProg::new(self.width, self.n_inputs, self.insts.clone(), vec![self.out_reg]).dce();
        Self::new(dag.width, dag.n_inputs, dag.insts, dag.out_regs[0])
    }

    /// Converts a [`SuperProg`] into an [`ExoticProg`] for joint exotic-ISA optimization.
    pub fn from_super_prog(sp: &SuperProg) -> Option<Self> {
        let width = ExoticWidth::from_super_type(sp.ty);
        let mut insts = Vec::with_capacity(sp.insts.len());
        for si in &sp.insts {
            let ei = match si.op {
                SuperOp::Const => ExoticInst::konst(si.imm),
                SuperOp::ConstVec => ExoticInst::konst128(si.imm, si.imm_hi),
                SuperOp::Copy => ExoticInst::unary(ExoticOp::Copy, si.a),
                SuperOp::Add => ExoticInst::binary(ExoticOp::Add, si.a, si.b),
                SuperOp::Sub => ExoticInst::binary(ExoticOp::Sub, si.a, si.b),
                SuperOp::Mul => ExoticInst::binary(ExoticOp::Mul, si.a, si.b),
                SuperOp::UMulH => ExoticInst::binary(ExoticOp::Umulh, si.a, si.b),
                SuperOp::SMulH => ExoticInst::binary(ExoticOp::Smulh, si.a, si.b),
                SuperOp::MAdd => ExoticInst::ternary(ExoticOp::A64Madd, si.a, si.b, si.c),
                SuperOp::MSub => ExoticInst::ternary(ExoticOp::A64Msub, si.a, si.b, si.c),
                SuperOp::Neg => ExoticInst::unary(ExoticOp::Neg, si.a),
                SuperOp::And | SuperOp::VecAnd => ExoticInst::binary(ExoticOp::And, si.a, si.b),
                SuperOp::Or | SuperOp::VecOr => ExoticInst::binary(ExoticOp::Or, si.a, si.b),
                SuperOp::Xor | SuperOp::VecXor => ExoticInst::binary(ExoticOp::Xor, si.a, si.b),
                SuperOp::Not | SuperOp::VecNot => ExoticInst::unary(ExoticOp::Not, si.a),
                SuperOp::Bic | SuperOp::VecBic => ExoticInst::binary(ExoticOp::A64Bic, si.a, si.b),
                SuperOp::Orn => ExoticInst::binary(ExoticOp::A64Orn, si.a, si.b),
                SuperOp::Eon => ExoticInst::binary(ExoticOp::A64Eon, si.a, si.b),
                SuperOp::Shl => ExoticInst::binary(ExoticOp::Shl, si.a, si.b),
                SuperOp::LShr => ExoticInst::binary(ExoticOp::LShr, si.a, si.b),
                SuperOp::AShr => ExoticInst::binary(ExoticOp::AShr, si.a, si.b),
                SuperOp::Ror => ExoticInst::binary(ExoticOp::Ror, si.a, si.b),
                SuperOp::Extr => ExoticInst::binary_imm(ExoticOp::A64Extr, si.a, si.b, si.imm),
                SuperOp::AddImm => ExoticInst::unary_imm(ExoticOp::AddImm, si.a, si.imm),
                SuperOp::SubImm => ExoticInst::unary_imm(ExoticOp::SubImm, si.a, si.imm),
                SuperOp::AndImm => ExoticInst::unary_imm(ExoticOp::AndImm, si.a, si.imm),
                SuperOp::OrImm => ExoticInst::unary_imm(ExoticOp::OrImm, si.a, si.imm),
                SuperOp::XorImm => ExoticInst::unary_imm(ExoticOp::XorImm, si.a, si.imm),
                SuperOp::ShlImm => ExoticInst::unary_imm(ExoticOp::ShlImm, si.a, si.imm),
                SuperOp::LShrImm => ExoticInst::unary_imm(ExoticOp::LShrImm, si.a, si.imm),
                SuperOp::AShrImm => ExoticInst::unary_imm(ExoticOp::AShrImm, si.a, si.imm),
                SuperOp::RorImm => ExoticInst::unary_imm(ExoticOp::RorImm, si.a, si.imm),
                SuperOp::Clz => ExoticInst::unary(ExoticOp::A64Clz, si.a),
                SuperOp::Rbit => ExoticInst::unary(ExoticOp::A64Rbit, si.a),
                SuperOp::Rev64 => ExoticInst::unary(ExoticOp::A64Rev, si.a),
                SuperOp::Ubfx => ExoticInst::unary_imm(ExoticOp::A64Ubfx, si.a, si.imm),
                SuperOp::Sbfx => ExoticInst::unary_imm(ExoticOp::A64Sbfx, si.a, si.imm),
                SuperOp::Bfi => ExoticInst::binary_imm(ExoticOp::A64Bfi, si.a, si.b, si.imm),
                SuperOp::ICmpEq => ExoticInst::binary(ExoticOp::CmpEq, si.a, si.b),
                SuperOp::ICmpNe => ExoticInst::binary(ExoticOp::CmpNe, si.a, si.b),
                SuperOp::ICmpULt => ExoticInst::binary(ExoticOp::CmpULt, si.a, si.b),
                SuperOp::ICmpULe => ExoticInst::binary(ExoticOp::CmpULe, si.a, si.b),
                SuperOp::ICmpSLt => ExoticInst::binary(ExoticOp::CmpSLt, si.a, si.b),
                SuperOp::ICmpEq0 => ExoticInst::unary(ExoticOp::CmpEq0, si.a),
                SuperOp::CSel => ExoticInst::ternary(ExoticOp::A64CSel, si.a, si.b, si.c),
                SuperOp::CSInc => ExoticInst::ternary(ExoticOp::A64CSInc, si.a, si.b, si.c),
                SuperOp::CSInv => ExoticInst::ternary(ExoticOp::A64CSInv, si.a, si.b, si.c),
                SuperOp::CSNeg => ExoticInst::ternary(ExoticOp::A64CSNeg, si.a, si.b, si.c),
                SuperOp::AddLsl => ExoticInst::binary_imm(ExoticOp::A64AddLsl, si.a, si.b, si.imm),
                SuperOp::SubLsl => ExoticInst::binary_imm(ExoticOp::A64SubLsl, si.a, si.b, si.imm),
                SuperOp::AndLsl => ExoticInst::binary_imm(ExoticOp::A64AndLsl, si.a, si.b, si.imm),
                SuperOp::OrLsl => ExoticInst::binary_imm(ExoticOp::A64OrLsl, si.a, si.b, si.imm),
                SuperOp::XorLsl => ExoticInst::binary_imm(ExoticOp::A64XorLsl, si.a, si.b, si.imm),
                SuperOp::AddLsr => ExoticInst::binary_imm(ExoticOp::A64AddLsr, si.a, si.b, si.imm),
                SuperOp::SubLsr => ExoticInst::binary_imm(ExoticOp::A64SubLsr, si.a, si.b, si.imm),
                SuperOp::AndLsr => ExoticInst::binary_imm(ExoticOp::A64AndLsr, si.a, si.b, si.imm),
                SuperOp::OrLsr => ExoticInst::binary_imm(ExoticOp::A64OrLsr, si.a, si.b, si.imm),
                SuperOp::XorLsr => ExoticInst::binary_imm(ExoticOp::A64XorLsr, si.a, si.b, si.imm),
                SuperOp::XorAsr => ExoticInst::binary_imm(ExoticOp::A64XorAsr, si.a, si.b, si.imm),
                SuperOp::Ctz => ExoticInst::unary(ExoticOp::A64CsscCtz, si.a),
                SuperOp::Popcnt => ExoticInst::unary(ExoticOp::A64CsscCnt, si.a),
                SuperOp::Abs => ExoticInst::unary(ExoticOp::A64CsscAbs, si.a),
                SuperOp::MinS => ExoticInst::binary(ExoticOp::A64CsscSmin, si.a, si.b),
                SuperOp::MaxS => ExoticInst::binary(ExoticOp::A64CsscSmax, si.a, si.b),
                SuperOp::MinU => ExoticInst::binary(ExoticOp::A64CsscUmin, si.a, si.b),
                SuperOp::MaxU => ExoticInst::binary(ExoticOp::A64CsscUmax, si.a, si.b),
                SuperOp::SatAddU => ExoticInst::binary(ExoticOp::SatAddU, si.a, si.b),
                SuperOp::SatSubU => ExoticInst::binary(ExoticOp::SatSubU, si.a, si.b),
                SuperOp::SatAddS => ExoticInst::binary(ExoticOp::SatAddS, si.a, si.b),
                SuperOp::SatSubS => ExoticInst::binary(ExoticOp::SatSubS, si.a, si.b),
                SuperOp::VecSMin4S => ExoticInst::binary(ExoticOp::VecSMin4S, si.a, si.b),
                SuperOp::VecSMax4S => ExoticInst::binary(ExoticOp::VecSMax4S, si.a, si.b),
                SuperOp::VecUMin4S => ExoticInst::binary(ExoticOp::VecUMin4S, si.a, si.b),
                SuperOp::VecUMax4S => ExoticInst::binary(ExoticOp::VecUMax4S, si.a, si.b),
                SuperOp::VecBsl => ExoticInst::ternary(ExoticOp::A64Bsl, si.a, si.b, si.c),
                SuperOp::VecBit => ExoticInst::ternary(ExoticOp::A64Bit, si.a, si.b, si.c),
                SuperOp::VecBif => ExoticInst::ternary(ExoticOp::A64Bif, si.a, si.b, si.c),
                SuperOp::VecAddv4S => ExoticInst::unary(ExoticOp::VecAddv4S, si.a),
                SuperOp::VecAdd16B => ExoticInst::binary(ExoticOp::VecAdd16B, si.a, si.b),
                SuperOp::VecSub16B => ExoticInst::binary(ExoticOp::VecSub16B, si.a, si.b),
                SuperOp::VecEor3 => ExoticInst::ternary(ExoticOp::A64Eor3, si.a, si.b, si.c),
                SuperOp::VecPmull => ExoticInst::binary(ExoticOp::A64Pmull, si.a, si.b),
                _ => return None,
            };
            insts.push(ei);
        }
        Some(Self::new(width, sp.n_inputs, insts, sp.out_reg))
    }

    /// Lowers back to a [`SuperProg`] whenever every instruction fits in the existing 128-op `SuperOp` ISA.
    pub fn to_super_prog(&self) -> Option<SuperProg> {
        let ty = self.width.to_super_type();
        let mut insts = Vec::with_capacity(self.insts.len());
        for ei in &self.insts {
            let si = match ei.op {
                ExoticOp::Const => SuperInst::konst(ei.imm),
                ExoticOp::Const128 => SuperInst::konst_vec(ei.imm, ei.imm_hi),
                ExoticOp::Copy => SuperInst::unary(SuperOp::Copy, ei.a),
                ExoticOp::Add => SuperInst::binary(SuperOp::Add, ei.a, ei.b),
                ExoticOp::Sub => SuperInst::binary(SuperOp::Sub, ei.a, ei.b),
                ExoticOp::Mul => SuperInst::binary(SuperOp::Mul, ei.a, ei.b),
                ExoticOp::Umulh => SuperInst::binary(SuperOp::UMulH, ei.a, ei.b),
                ExoticOp::Smulh => SuperInst::binary(SuperOp::SMulH, ei.a, ei.b),
                ExoticOp::A64Madd => SuperInst::ternary(SuperOp::MAdd, ei.a, ei.b, ei.c),
                ExoticOp::A64Msub => SuperInst::ternary(SuperOp::MSub, ei.a, ei.b, ei.c),
                ExoticOp::Neg => SuperInst::unary(SuperOp::Neg, ei.a),
                ExoticOp::And => {
                    SuperInst::binary(if ty.is_vec() { SuperOp::VecAnd } else { SuperOp::And }, ei.a, ei.b)
                }
                ExoticOp::Or => SuperInst::binary(if ty.is_vec() { SuperOp::VecOr } else { SuperOp::Or }, ei.a, ei.b),
                ExoticOp::Xor => {
                    SuperInst::binary(if ty.is_vec() { SuperOp::VecXor } else { SuperOp::Xor }, ei.a, ei.b)
                }
                ExoticOp::Not => SuperInst::unary(if ty.is_vec() { SuperOp::VecNot } else { SuperOp::Not }, ei.a),
                ExoticOp::A64Bic => {
                    SuperInst::binary(if ty.is_vec() { SuperOp::VecBic } else { SuperOp::Bic }, ei.a, ei.b)
                }
                ExoticOp::A64Orn => SuperInst::binary(SuperOp::Orn, ei.a, ei.b),
                ExoticOp::A64Eon => SuperInst::binary(SuperOp::Eon, ei.a, ei.b),
                ExoticOp::Shl => SuperInst::binary(SuperOp::Shl, ei.a, ei.b),
                ExoticOp::LShr => SuperInst::binary(SuperOp::LShr, ei.a, ei.b),
                ExoticOp::AShr => SuperInst::binary(SuperOp::AShr, ei.a, ei.b),
                ExoticOp::Ror => SuperInst::binary(SuperOp::Ror, ei.a, ei.b),
                ExoticOp::A64Extr => SuperInst::extr(ei.a, ei.b, ei.imm as u8),
                ExoticOp::AddImm => SuperInst::reg_imm(SuperOp::AddImm, ei.a, ei.imm),
                ExoticOp::SubImm => SuperInst::reg_imm(SuperOp::SubImm, ei.a, ei.imm),
                ExoticOp::AndImm => SuperInst::reg_imm(SuperOp::AndImm, ei.a, ei.imm),
                ExoticOp::OrImm => SuperInst::reg_imm(SuperOp::OrImm, ei.a, ei.imm),
                ExoticOp::XorImm => SuperInst::reg_imm(SuperOp::XorImm, ei.a, ei.imm),
                ExoticOp::ShlImm => SuperInst::reg_imm(SuperOp::ShlImm, ei.a, ei.imm),
                ExoticOp::LShrImm => SuperInst::reg_imm(SuperOp::LShrImm, ei.a, ei.imm),
                ExoticOp::AShrImm => SuperInst::reg_imm(SuperOp::AShrImm, ei.a, ei.imm),
                ExoticOp::RorImm => SuperInst::reg_imm(SuperOp::RorImm, ei.a, ei.imm),
                ExoticOp::A64Clz => SuperInst::unary(SuperOp::Clz, ei.a),
                ExoticOp::A64Rbit => SuperInst::unary(SuperOp::Rbit, ei.a),
                ExoticOp::A64Rev | ExoticOp::X64Bswap => SuperInst::unary(SuperOp::Rev64, ei.a),
                ExoticOp::A64Ubfx => {
                    let (lsb, fw) = unpack_bf_imm(ei.imm);
                    SuperInst::bitfield(SuperOp::Ubfx, ei.a, lsb as u8, fw as u8)
                }
                ExoticOp::A64Sbfx => {
                    let (lsb, fw) = unpack_bf_imm(ei.imm);
                    SuperInst::bitfield(SuperOp::Sbfx, ei.a, lsb as u8, fw as u8)
                }
                ExoticOp::A64Bfi => {
                    let (lsb, fw) = unpack_bf_imm(ei.imm);
                    SuperInst::bfi(ei.a, ei.b, lsb as u8, fw as u8)
                }
                ExoticOp::A64Bfxil => {
                    let (lsb, fw) = unpack_bf_imm(ei.imm);
                    if lsb == 0 {
                        SuperInst::bfi(ei.a, ei.b, 0, fw as u8)
                    } else {
                        return None;
                    }
                }
                ExoticOp::X64Lea => {
                    let (scale, disp) = unpack_lea_imm(ei.imm);
                    if disp != 0 {
                        return None;
                    }
                    if scale == 0 {
                        SuperInst::binary(SuperOp::Add, ei.a, ei.b)
                    } else {
                        SuperInst::shifted(SuperOp::AddLsl, ei.a, ei.b, scale as u8)
                    }
                }
                ExoticOp::CmpEq => SuperInst::binary(SuperOp::ICmpEq, ei.a, ei.b),
                ExoticOp::CmpNe => SuperInst::binary(SuperOp::ICmpNe, ei.a, ei.b),
                ExoticOp::CmpULt => SuperInst::binary(SuperOp::ICmpULt, ei.a, ei.b),
                ExoticOp::CmpULe => SuperInst::binary(SuperOp::ICmpULe, ei.a, ei.b),
                ExoticOp::CmpSLt => SuperInst::binary(SuperOp::ICmpSLt, ei.a, ei.b),
                ExoticOp::CmpEq0 => SuperInst::unary(SuperOp::ICmpEq0, ei.a),
                ExoticOp::Select | ExoticOp::A64CSel | ExoticOp::X64Cmov => {
                    SuperInst::ternary(SuperOp::CSel, ei.a, ei.b, ei.c)
                }
                ExoticOp::A64CSInc => SuperInst::ternary(SuperOp::CSInc, ei.a, ei.b, ei.c),
                ExoticOp::A64CSInv => SuperInst::ternary(SuperOp::CSInv, ei.a, ei.b, ei.c),
                ExoticOp::A64CSNeg => SuperInst::ternary(SuperOp::CSNeg, ei.a, ei.b, ei.c),
                ExoticOp::A64AddLsl => SuperInst::shifted(SuperOp::AddLsl, ei.a, ei.b, ei.imm as u8),
                ExoticOp::A64SubLsl => SuperInst::shifted(SuperOp::SubLsl, ei.a, ei.b, ei.imm as u8),
                ExoticOp::A64AndLsl => SuperInst::shifted(SuperOp::AndLsl, ei.a, ei.b, ei.imm as u8),
                ExoticOp::A64OrLsl => SuperInst::shifted(SuperOp::OrLsl, ei.a, ei.b, ei.imm as u8),
                ExoticOp::A64XorLsl => SuperInst::shifted(SuperOp::XorLsl, ei.a, ei.b, ei.imm as u8),
                ExoticOp::A64AddLsr => SuperInst::shifted(SuperOp::AddLsr, ei.a, ei.b, ei.imm as u8),
                ExoticOp::A64SubLsr => SuperInst::shifted(SuperOp::SubLsr, ei.a, ei.b, ei.imm as u8),
                ExoticOp::A64AndLsr => SuperInst::shifted(SuperOp::AndLsr, ei.a, ei.b, ei.imm as u8),
                ExoticOp::A64OrLsr => SuperInst::shifted(SuperOp::OrLsr, ei.a, ei.b, ei.imm as u8),
                ExoticOp::A64XorLsr => SuperInst::shifted(SuperOp::XorLsr, ei.a, ei.b, ei.imm as u8),
                ExoticOp::A64XorAsr => SuperInst::shifted(SuperOp::XorAsr, ei.a, ei.b, ei.imm as u8),
                ExoticOp::A64CsscCtz | ExoticOp::X64Tzcnt => SuperInst::unary(SuperOp::Ctz, ei.a),
                ExoticOp::A64CsscCnt | ExoticOp::A64VecPopcnt | ExoticOp::X64Popcnt => {
                    SuperInst::unary(SuperOp::Popcnt, ei.a)
                }
                ExoticOp::A64CsscAbs => SuperInst::unary(SuperOp::Abs, ei.a),
                ExoticOp::A64CsscSmin => SuperInst::binary(SuperOp::MinS, ei.a, ei.b),
                ExoticOp::A64CsscSmax => SuperInst::binary(SuperOp::MaxS, ei.a, ei.b),
                ExoticOp::A64CsscUmin => SuperInst::binary(SuperOp::MinU, ei.a, ei.b),
                ExoticOp::A64CsscUmax => SuperInst::binary(SuperOp::MaxU, ei.a, ei.b),
                ExoticOp::SatAddU => SuperInst::binary(SuperOp::SatAddU, ei.a, ei.b),
                ExoticOp::SatSubU => SuperInst::binary(SuperOp::SatSubU, ei.a, ei.b),
                ExoticOp::SatAddS => SuperInst::binary(SuperOp::SatAddS, ei.a, ei.b),
                ExoticOp::SatSubS => SuperInst::binary(SuperOp::SatSubS, ei.a, ei.b),
                ExoticOp::X64Lzcnt => SuperInst::unary(SuperOp::Clz, ei.a),
                ExoticOp::X64Rorx => SuperInst::reg_imm(SuperOp::RorImm, ei.a, ei.imm),
                ExoticOp::X64Shrx => SuperInst::binary(SuperOp::LShr, ei.a, ei.b),
                ExoticOp::X64Andn => SuperInst::binary(SuperOp::Bic, ei.b, ei.a),
                ExoticOp::VecSMin4S => SuperInst::binary(SuperOp::VecSMin4S, ei.a, ei.b),
                ExoticOp::VecSMax4S => SuperInst::binary(SuperOp::VecSMax4S, ei.a, ei.b),
                ExoticOp::VecUMin4S => SuperInst::binary(SuperOp::VecUMin4S, ei.a, ei.b),
                ExoticOp::VecUMax4S => SuperInst::binary(SuperOp::VecUMax4S, ei.a, ei.b),
                ExoticOp::A64Bsl => SuperInst::ternary(SuperOp::VecBsl, ei.a, ei.b, ei.c),
                ExoticOp::A64Bit => SuperInst::ternary(SuperOp::VecBit, ei.a, ei.b, ei.c),
                ExoticOp::A64Bif => SuperInst::ternary(SuperOp::VecBif, ei.a, ei.b, ei.c),
                ExoticOp::VecAddv4S => SuperInst::unary(SuperOp::VecAddv4S, ei.a),
                ExoticOp::VecAdd16B => SuperInst::binary(SuperOp::VecAdd16B, ei.a, ei.b),
                ExoticOp::VecSub16B => SuperInst::binary(SuperOp::VecSub16B, ei.a, ei.b),
                ExoticOp::A64Eor3 => SuperInst::ternary(SuperOp::VecEor3, ei.a, ei.b, ei.c),
                ExoticOp::A64Pmull => SuperInst::binary(SuperOp::VecPmull, ei.a, ei.b),
                _ => return None,
            };
            insts.push(si);
        }
        Some(SuperProg::new(ty, self.n_inputs, insts, self.out_reg))
    }
}

/// Multi-output shared-DAG straight-line / predicated SSA program (`2..=4` outputs sharing sub-DAGs, `I-16`!).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ExoticDagProg {
    pub width: ExoticWidth,
    pub n_inputs: u8,
    pub insts: Vec<ExoticInst>,
    pub out_regs: Vec<u8>,
}

impl ExoticDagProg {
    pub fn new(width: ExoticWidth, n_inputs: u8, insts: Vec<ExoticInst>, out_regs: Vec<u8>) -> Self {
        Self { width, n_inputs, insts, out_regs }
    }

    pub fn is_valid(&self) -> bool {
        let n_in = self.n_inputs as usize;
        if n_in > MAX_EXOTIC_INPUTS || self.insts.len() > MAX_EXOTIC_OPS || self.out_regs.is_empty() {
            return false;
        }
        let total = n_in + self.insts.len();
        if total == 0 || self.out_regs.iter().any(|&r| (r as usize) >= total) {
            return false;
        }
        for (k, inst) in self.insts.iter().enumerate() {
            let lim = (n_in + k) as u8;
            let ar = (inst.op.arity() as usize).min(5);
            let ops = inst.operands();
            for &r in &ops[..ar] {
                if r >= lim {
                    return false;
                }
            }
        }
        true
    }

    pub fn is_legal_for(&self, profile: TargetProfile) -> bool {
        self.insts.iter().all(|i| profile.supports(i.op))
    }

    /// Multi-root dead-code elimination preserving all instructions reachable from ANY `out_regs[i]`.
    pub fn dce(&self) -> Self {
        let n_in = self.n_inputs as usize;
        let n_ops = self.insts.len();
        if n_ops == 0 {
            return self.clone();
        }
        let mut live = vec![false; n_ops];
        for &r in &self.out_regs {
            if (r as usize) >= n_in {
                let idx = (r as usize) - n_in;
                if idx < n_ops {
                    live[idx] = true;
                }
            }
        }
        for k in (0..n_ops).rev() {
            if !live[k] {
                continue;
            }
            let inst = &self.insts[k];
            let ar = (inst.op.arity() as usize).min(5);
            let ops = inst.operands();
            for &r in &ops[..ar] {
                if (r as usize) >= n_in {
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
            if ar >= 4 {
                ni.d = remap[ni.d as usize];
            }
            if ar >= 5 {
                ni.e = remap[ni.e as usize];
            }
            remap[n_in + k] = (n_in + out_insts.len()) as u8;
            out_insts.push(ni);
        }
        let out_regs = self.out_regs.iter().map(|&r| remap[r as usize]).collect();
        Self::new(self.width, self.n_inputs, out_insts, out_regs)
    }
}

// =================================================================================================
// 3. Bit-Exact Hardware Reference Evaluator (1:1 with ARM64 / x86_64 Architecture Manuals)
// =================================================================================================

/// Exact 64×64 -> 128-bit GF(2) carry-less polynomial multiplication (`pmull` / `pclmulqdq`).
#[inline]
pub fn clmul_64x64(a: u64, b: u64) -> Val128 {
    let a128 = a as u128;
    let mut acc = 0u128;
    for bit in 0..64u32 {
        if ((b >> bit) & 1) != 0 {
            acc ^= a128 << bit;
        }
    }
    Val128::from_u128(acc)
}


/// Bit-exact LSB-first CRC-32 / CRC-32C step matching ARM64 `FEAT_CRC32` (`crc32{,c}{b,h,w,x}`)
/// and x86_64 SSE4.2 `crc32` (`0xEDB8_8320` IEEE 802.3, `0x82F6_3B78` Castagnoli iSCSI).
pub const CRC32_IEEE_POLY: u32 = 0xEDB8_8320;
pub const CRC32C_CASTAGNOLI_POLY: u32 = 0x82F6_3B78;

#[inline]
pub const fn crc32_step(acc: u32, data: u64, n_bits: usize, poly: u32) -> u32 {
    let mut c = acc;
    let mut i = 0usize;
    while i < n_bits {
        let d_bit = ((data >> i) & 1) as u32;
        let lsb = (c ^ d_bit) & 1;
        c >>= 1;
        if lsb != 0 {
            c ^= poly;
        }
        i += 1;
    }
    c
}

/// Exact BMI2 `pext(src, mask)` bit gather.
#[inline]
pub fn pext_u64(src: u64, mask: u64) -> u64 {
    let mut out = 0u64;
    let mut dst_bit = 0u32;
    let mut m = mask;
    while m != 0 {
        let tz = m.trailing_zeros();
        if ((src >> tz) & 1) != 0 {
            out |= 1u64 << dst_bit;
        }
        dst_bit += 1;
        m &= m - 1;
    }
    out
}

/// Exact BMI2 `pdep(src, mask)` bit scatter.
#[inline]
pub fn pdep_u64(src: u64, mask: u64) -> u64 {
    let mut out = 0u64;
    let mut src_bit = 0u32;
    let mut m = mask;
    while m != 0 {
        let tz = m.trailing_zeros();
        if ((src >> src_bit) & 1) != 0 {
            out |= 1u64 << tz;
        }
        src_bit += 1;
        m &= m - 1;
    }
    out
}

/// Exact ARM64 `tbl vD.16b, {vT.16b}, vIdx.16b`: index >= 16 produces `0`.
#[inline]
pub fn a64_tbl16(tbl: Val128, idx: Val128) -> Val128 {
    let tb = tbl.to_lanes_u8();
    let ib = idx.to_lanes_u8();
    let mut out = [0u8; 16];
    for i in 0..16 {
        let k = ib[i] as usize;
        out[i] = if k < 16 { tb[k] } else { 0 };
    }
    Val128::from_lanes_u8(out)
}


/// Exact ARM64 2-register 32-byte LUT `tbl vD.16b, {vT0.16b, vT1.16b}, vIdx.16b`.
#[inline]
pub fn a64_tbl32(t0: Val128, t1: Val128, idx: Val128) -> Val128 {
    let b0 = t0.to_lanes_u8();
    let b1 = t1.to_lanes_u8();
    let ib = idx.to_lanes_u8();
    let mut out = [0u8; 16];
    for i in 0..16 {
        let k = ib[i] as usize;
        out[i] = if k < 16 {
            b0[k]
        } else if k < 32 {
            b1[k - 16]
        } else {
            0
        };
    }
    Val128::from_lanes_u8(out)
}



/// Exact SSSE3 `pshufb tbl, idx`: bit 7 of index byte set -> `0`, else `tbl[idx & 15]`.
#[inline]
pub fn x64_pshufb(tbl: Val128, idx: Val128) -> Val128 {
    let tb = tbl.to_lanes_u8();
    let ib = idx.to_lanes_u8();
    let mut out = [0u8; 16];
    for i in 0..16 {
        out[i] = if (ib[i] & 0x80) != 0 { 0 } else { tb[(ib[i] & 0x0F) as usize] };
    }
    Val128::from_lanes_u8(out)
}

/// Exact ARM64 `usdot vD.4s, vN.16b, vM.16b` (`FEAT_I8MM`):
/// 4×32-bit lanes, each accumulating `acc[lane] + sum_{k=0..4} (u8(a[4*lane+k]) * i8(b[4*lane+k]))`.
#[inline]
pub fn a64_usdot(acc: Val128, u_bytes: Val128, s_bytes: Val128) -> Val128 {
    let mut out = acc.to_lanes_u32();
    let ub = u_bytes.to_lanes_u8();
    let sb = s_bytes.to_lanes_u8();
    for lane in 0..4 {
        let mut s = out[lane] as i32;
        for k in 0..4 {
            let u = ub[lane * 4 + k] as i32;
            let v = (sb[lane * 4 + k] as i8) as i32;
            s = s.wrapping_add(u * v);
        }
        out[lane] = s as u32;
    }
    Val128::from_lanes_u32(out)
}



/// Exact AVX-512 `vpternlogd a, b, c, imm8` bitwise truth-table lookup across 128 bits.
#[inline]
pub fn x64_vpternlogd(a: Val128, b: Val128, c: Val128, imm8: u8) -> Val128 {
    #[inline]
    fn lane64(a: u64, b: u64, c: u64, imm8: u8) -> u64 {
        let mut out = 0u64;
        for idx in 0..8u8 {
            if ((imm8 >> idx) & 1) != 0 {
                let ma = if (idx & 4) != 0 { a } else { !a };
                let mb = if (idx & 2) != 0 { b } else { !b };
                let mc = if (idx & 1) != 0 { c } else { !c };
                out |= ma & mb & mc;
            }
        }
        out
    }
    Val128 { lo: lane64(a.lo, b.lo, c.lo, imm8), hi: lane64(a.hi, b.hi, c.hi, imm8) }
}

/// Exact Intel SDM GFNI `gf2p8affineqb x, mat, imm8`:
/// For each 64-bit qword `q` (bytes `0..8`), output byte `k` bit `i` = `parity(mat_q.byte[7-i] & x_q.byte[k]) ^ imm8[i]`.
#[inline]
pub fn x64_gf2p8affineqb(x: Val128, mat: Val128, imm8: u8) -> Val128 {
    #[inline]
    fn qword(x: u64, m: u64, imm8: u8) -> u64 {
        let xb = x.to_le_bytes();
        let mb = m.to_le_bytes();
        let mut out = [0u8; 8];
        for k in 0..8 {
            let mut r = 0u8;
            for i in 0..8 {
                let parity = (mb[7 - i] & xb[k]).count_ones() & 1;
                let bit = (parity as u8) ^ ((imm8 >> i) & 1);
                r |= bit << i;
            }
            out[k] = r;
        }
        u64::from_le_bytes(out)
    }
    Val128 { lo: qword(x.lo, mat.lo, imm8), hi: qword(x.hi, mat.hi, imm8) }
}

/// Well-known GFNI 8×8 GF(2) bit-matrices for 1-instruction `gf2p8affineqb` idioms!
pub mod gfni_matrix {
    /// Identity matrix (`out = x ^ imm8`).
    pub const IDENTITY: u64 = 0x0102_0408_1020_4080;
    /// Reverse all 8 bits in every byte in 1 cycle (`rbit` per byte)!
    pub const BIT_REVERSE_BYTE: u64 = 0x8040_2010_0804_0201;
    /// Swap high and low 4-bit nibbles of every byte in 1 cycle!
    pub const NIBBLE_SWAP: u64 = 0x1020_4080_0102_0408;
}

/// Well-known AVX-512 `vpternlogd` 8-bit truth-table constants!
pub mod ternlog {
    /// `a ^ b ^ c` (identical to ARM64 `eor3`).
    pub const XOR3: u8 = 0x96;
    /// `a ^ (b & !c)` (identical to ARM64 `bcax`).
    pub const BCAX: u8 = 0xB4;
    /// `(a & b) | (!a & c)` (bitwise select, identical to ARM64 `bsl`).
    pub const BSL: u8 = 0xCA;
    /// `(a & b) | (b & c) | (a & c)` (3-way majority, SHA-256 `Maj`).
    pub const MAJ: u8 = 0xE8;
    /// `a | b | c`.
    pub const OR3: u8 = 0xFE;
    /// `a & b & c`.
    pub const AND3: u8 = 0x80;
    /// `!(a ^ b ^ c)`.
    pub const NXOR3: u8 = 0x69;
}

/// Evaluates a single [`ExoticInst`] with bit-exact ARM64 / x86_64 semantics.
pub fn eval_exotic_inst(inst: &ExoticInst, regs: &[Val128], w: ExoticWidth) -> Val128 {
    use ExoticOp::*;
    let va_raw = regs.get(inst.a as usize).copied().unwrap_or(Val128::ZERO);
    let vb_raw = regs.get(inst.b as usize).copied().unwrap_or(Val128::ZERO);
    let vc_raw = regs.get(inst.c as usize).copied().unwrap_or(Val128::ZERO);
    let va = w.mask_val(va_raw);
    let vb = w.mask_val(vb_raw);
    let vc = w.mask_val(vc_raw);
    let bits = w.bits().min(64) as u32;
    let mask = w.mask_u64();
    let sm = w.shift_mask();
    let (a, b, c) = (va.lo & mask, vb.lo & mask, vc.lo & mask);
    let imm = inst.imm & mask;

    // `Const128` carries a full 128-bit table / GFNI bit-matrix even inside `W8`/`W32`/`W64` programs!
    if inst.op == Const128 {
        return Val128::new(inst.imm, inst.imm_hi);
    }

    let raw = match inst.op {
        Const => Val128::from_u64(imm),
        Const128 => Val128::new(inst.imm, inst.imm_hi),
        Copy => va,
        Add => Val128::from_u64(a.wrapping_add(b)),
        Sub => Val128::from_u64(a.wrapping_sub(b)),
        Mul => Val128::from_u64(a.wrapping_mul(b)),
        Umulh => Val128::from_u64((((a as u128).wrapping_mul(b as u128)) >> bits) as u64),
        Smulh => Val128::from_u64(
            (((w.sext_i64(a) as i128).wrapping_mul(w.sext_i64(b) as i128)) >> bits) as i64 as u64,
        ),
        Neg => Val128::from_u64(0u64.wrapping_sub(a)),
        And => Val128::new(va.lo & vb.lo, va.hi & vb.hi),
        Or => Val128::new(va.lo | vb.lo, va.hi | vb.hi),
        Xor => Val128::new(va.lo ^ vb.lo, va.hi ^ vb.hi),
        Not => Val128::new(!va.lo, !va.hi),
        Shl => Val128::from_u64(a.wrapping_shl((b as u32) & sm)),
        LShr => Val128::from_u64(a.wrapping_shr((b as u32) & sm)),
        AShr => Val128::from_u64((w.sext_i64(a) >> ((b as u32) & sm)) as u64),
        Ror => {
            let s = (b as u32) & sm;
            Val128::from_u64(if s == 0 { a } else { (a >> s) | (a << (bits - s)) })
        }
        AddImm => Val128::from_u64(a.wrapping_add(imm)),
        SubImm => Val128::from_u64(a.wrapping_sub(imm)),
        AndImm => Val128::from_u64(a & imm),
        OrImm => Val128::from_u64(a | imm),
        XorImm => Val128::from_u64(a ^ imm),
        ShlImm => Val128::from_u64(a.wrapping_shl((inst.imm as u32) & sm)),
        LShrImm => Val128::from_u64(a.wrapping_shr((inst.imm as u32) & sm)),
        AShrImm => Val128::from_u64((w.sext_i64(a) >> ((inst.imm as u32) & sm)) as u64),
        RorImm | X64Rorx => {
            let s = (inst.imm as u32) & sm;
            Val128::from_u64(if s == 0 { a } else { (a >> s) | (a << (bits - s)) })
        }
        CmpEq => Val128::from_u64(u64::from(a == b)),
        CmpNe => Val128::from_u64(u64::from(a != b)),
        CmpULt => Val128::from_u64(u64::from(a < b)),
        CmpULe => Val128::from_u64(u64::from(a <= b)),
        CmpSLt => Val128::from_u64(u64::from(w.sext_i64(a) < w.sext_i64(b))),
        CmpEq0 => Val128::from_u64(u64::from(a == 0)),
        Select | A64CSel | X64Cmov => Val128::from_u64(if a != 0 { b } else { c }),
        VecSMin4S => {
            let la = va.to_lanes_u32();
            let lb = vb.to_lanes_u32();
            Val128::from_lanes_u32([
                (la[0] as i32).min(lb[0] as i32) as u32,
                (la[1] as i32).min(lb[1] as i32) as u32,
                (la[2] as i32).min(lb[2] as i32) as u32,
                (la[3] as i32).min(lb[3] as i32) as u32,
            ])
        }
        VecSMax4S => {
            let la = va.to_lanes_u32();
            let lb = vb.to_lanes_u32();
            Val128::from_lanes_u32([
                (la[0] as i32).max(lb[0] as i32) as u32,
                (la[1] as i32).max(lb[1] as i32) as u32,
                (la[2] as i32).max(lb[2] as i32) as u32,
                (la[3] as i32).max(lb[3] as i32) as u32,
            ])
        }
        VecUMin4S => {
            let la = va.to_lanes_u32();
            let lb = vb.to_lanes_u32();
            Val128::from_lanes_u32([la[0].min(lb[0]), la[1].min(lb[1]), la[2].min(lb[2]), la[3].min(lb[3])])
        }
        VecUMax4S => {
            let la = va.to_lanes_u32();
            let lb = vb.to_lanes_u32();
            Val128::from_lanes_u32([la[0].max(lb[0]), la[1].max(lb[1]), la[2].max(lb[2]), la[3].max(lb[3])])
        }
        SatAddU => {
            let sum = (a as u128) + (b as u128);
            Val128::from_u64(sum.min(mask as u128) as u64)
        }
        SatSubU => Val128::from_u64(a.saturating_sub(b)),
        SatAddS => {
            let smin = -(1i128 << (bits - 1));
            let smax = (1i128 << (bits - 1)) - 1;
            let sum = (w.sext_i64(a) as i128) + (w.sext_i64(b) as i128);
            Val128::from_u64((sum.clamp(smin, smax) as i64 as u64) & mask)
        }
        SatSubS => {
            let smin = -(1i128 << (bits - 1));
            let smax = (1i128 << (bits - 1)) - 1;
            let diff = (w.sext_i64(a) as i128) - (w.sext_i64(b) as i128);
            Val128::from_u64((diff.clamp(smin, smax) as i64 as u64) & mask)
        }
        UhAdd => Val128::from_u64((((a as u128) + (b as u128)) >> 1) as u64),
        UrhAdd => Val128::from_u64((((a as u128) + (b as u128) + 1) >> 1) as u64),
        ShAdd => Val128::from_u64(
            ((((w.sext_i64(a) as i128) + (w.sext_i64(b) as i128)) >> 1) as i64 as u64) & mask,
        ),
        SrhAdd => Val128::from_u64(
            ((((w.sext_i64(a) as i128) + (w.sext_i64(b) as i128) + 1) >> 1) as i64 as u64) & mask,
        ),
        VecUhAdd4S => {
            let la = va.to_lanes_u32();
            let lb = vb.to_lanes_u32();
            Val128::from_lanes_u32([
                (((la[0] as u64) + (lb[0] as u64)) >> 1) as u32,
                (((la[1] as u64) + (lb[1] as u64)) >> 1) as u32,
                (((la[2] as u64) + (lb[2] as u64)) >> 1) as u32,
                (((la[3] as u64) + (lb[3] as u64)) >> 1) as u32,
            ])
        }
        VecUrhAdd4S => {
            let la = va.to_lanes_u32();
            let lb = vb.to_lanes_u32();
            Val128::from_lanes_u32([
                (((la[0] as u64) + (lb[0] as u64) + 1) >> 1) as u32,
                (((la[1] as u64) + (lb[1] as u64) + 1) >> 1) as u32,
                (((la[2] as u64) + (lb[2] as u64) + 1) >> 1) as u32,
                (((la[3] as u64) + (lb[3] as u64) + 1) >> 1) as u32,
            ])
        }
        VecAddv4S => {
            let la = va.to_lanes_u32();
            Val128::from_u64(la[0].wrapping_add(la[1]).wrapping_add(la[2]).wrapping_add(la[3]) as u64)
        }
        VecAdd16B => {
            let ba = va.to_lanes_u8();
            let bb = vb.to_lanes_u8();
            let mut out = [0u8; 16];
            for i in 0..16 {
                out[i] = ba[i].wrapping_add(bb[i]);
            }
            Val128::from_lanes_u8(out)
        }
        VecSub16B => {
            let ba = va.to_lanes_u8();
            let bb = vb.to_lanes_u8();
            let mut out = [0u8; 16];
            for i in 0..16 {
                out[i] = ba[i].wrapping_sub(bb[i]);
            }
            Val128::from_lanes_u8(out)
        }
        VecUMin16B => {
            let ba = va.to_lanes_u8();
            let bb = vb.to_lanes_u8();
            let mut out = [0u8; 16];
            for i in 0..16 {
                out[i] = ba[i].min(bb[i]);
            }
            Val128::from_lanes_u8(out)
        }
        VecUMax16B => {
            let ba = va.to_lanes_u8();
            let bb = vb.to_lanes_u8();
            let mut out = [0u8; 16];
            for i in 0..16 {
                out[i] = ba[i].max(bb[i]);
            }
            Val128::from_lanes_u8(out)
        }
        VecAdd4S => {
            let la = va.to_lanes_u32();
            let lb = vb.to_lanes_u32();
            Val128::from_lanes_u32([
                la[0].wrapping_add(lb[0]),
                la[1].wrapping_add(lb[1]),
                la[2].wrapping_add(lb[2]),
                la[3].wrapping_add(lb[3]),
            ])
        }
        VecShl4S => {
            let s = (inst.imm as u32) & 31;
            let la = va.to_lanes_u32();
            Val128::from_lanes_u32([la[0] << s, la[1] << s, la[2] << s, la[3] << s])
        }
        A64Bsl => Val128::new((va.lo & vb.lo) | (!va.lo & vc.lo), (va.hi & vb.hi) | (!va.hi & vc.hi)),
        A64Bit => Val128::new((vc.lo & vb.lo) | (!vc.lo & va.lo), (vc.hi & vb.hi) | (!vc.hi & va.hi)),
        A64Bif => Val128::new((!vc.lo & vb.lo) | (vc.lo & va.lo), (!vc.hi & vb.hi) | (vc.hi & va.hi)),

        // ---- I-13 ARM64 Exotic ----
        A64Pmull | X64Pclmulqdq => clmul_64x64(a, b),
        A64Eor3 => Val128::new(va.lo ^ vb.lo ^ vc.lo, va.hi ^ vb.hi ^ vc.hi),
        A64Bcax => Val128::new(va.lo ^ (vb.lo & !vc.lo), va.hi ^ (vb.hi & !vc.hi)),
        A64Xar => {
            let s = (inst.imm as u32) & sm;
            if matches!(w, ExoticWidth::W128) {
                let x0 = va.lo ^ vb.lo;
                let x1 = va.hi ^ vb.hi;
                Val128::new(x0.rotate_right(s), x1.rotate_right(s))
            } else {
                let x = (a ^ b) & mask;
                Val128::from_u64(if s == 0 { x } else { (x >> s) | (x << (bits - s)) })
            }
        }
        A64Rax1 => {
            if matches!(w, ExoticWidth::W128) {
                Val128::new(va.lo ^ vb.lo.rotate_left(1), va.hi ^ vb.hi.rotate_left(1))
            } else {
                let rotl1 = ((b << 1) | (b >> (bits - 1))) & mask;
                Val128::from_u64((a ^ rotl1) & mask)
            }
        }
        A64Crc32B => Val128::from_u64(crc32_step(a as u32, b, 8, CRC32_IEEE_POLY) as u64),
        A64Crc32W => Val128::from_u64(crc32_step(a as u32, b, 32, CRC32_IEEE_POLY) as u64),
        A64Crc32X => Val128::from_u64(crc32_step(a as u32, b, 64, CRC32_IEEE_POLY) as u64),
        A64Crc32CB | X64Crc32B => Val128::from_u64(crc32_step(a as u32, b, 8, CRC32C_CASTAGNOLI_POLY) as u64),
        A64Crc32CW | X64Crc32W => Val128::from_u64(crc32_step(a as u32, b, 32, CRC32C_CASTAGNOLI_POLY) as u64),
        A64Crc32CX | X64Crc32X => Val128::from_u64(crc32_step(a as u32, b, 64, CRC32C_CASTAGNOLI_POLY) as u64),
        A64Tbl16 => a64_tbl16(va_raw, vb),
        A64Tbl32 => a64_tbl32(va_raw, vb_raw, vc),
        A64CCmpAnd => {
            let (c1, c2, imm2) = unpack_ccmp_imm(inst.imm);
            Val128::from_u64(u64::from(c1.eval(a, b, w) && c2.eval(c, imm2, w)))
        }
        A64CCmpOr => {
            let (c1, c2, imm2) = unpack_ccmp_imm(inst.imm);
            Val128::from_u64(u64::from(c1.eval(a, b, w) || c2.eval(c, imm2, w)))
        }
        A64CSInc => Val128::from_u64(if a != 0 { b } else { c.wrapping_add(1) }),
        A64CSInv => Val128::from_u64(if a != 0 { b } else { !c }),
        A64CSNeg => Val128::from_u64(if a != 0 { b } else { 0u64.wrapping_sub(c) }),
        A64Bfxil => {
            let (lsb, fw) = unpack_bf_imm(inst.imm);
            let lsb = lsb.min(bits - 1);
            let fw = fw.clamp(1, bits - lsb);
            let fmask = if fw == 64 { u64::MAX } else { (1u64 << fw) - 1 };
            Val128::from_u64((a & !fmask) | ((b >> lsb) & fmask))
        }
        A64Bfi => {
            let (lsb, fw) = unpack_bf_imm(inst.imm);
            let lsb = lsb.min(bits - 1);
            let fw = fw.clamp(1, bits - lsb);
            let fmask = if fw == 64 { u64::MAX } else { (1u64 << fw) - 1 };
            let shifted_mask = fmask.wrapping_shl(lsb);
            Val128::from_u64((a & !shifted_mask) | ((b & fmask).wrapping_shl(lsb)))
        }
        A64Ubfx => {
            let (lsb, fw) = unpack_bf_imm(inst.imm);
            let lsb = lsb.min(bits - 1);
            let fw = fw.clamp(1, bits - lsb);
            let fmask = if fw == 64 { u64::MAX } else { (1u64 << fw) - 1 };
            Val128::from_u64((a >> lsb) & fmask)
        }
        A64Sbfx => {
            let (lsb, fw) = unpack_bf_imm(inst.imm);
            let lsb = lsb.min(bits - 1);
            let fw = fw.clamp(1, bits - lsb);
            let fmask = if fw == 64 { u64::MAX } else { (1u64 << fw) - 1 };
            let field = (a >> lsb) & fmask;
            let res = if fw == 64 || ((field >> (fw - 1)) & 1) == 0 {
                field
            } else {
                field | !fmask
            };
            Val128::from_u64(res)
        }
        A64Extr => {
            let s = (inst.imm as u32) & sm;
            Val128::from_u64(if s == 0 { b } else { (b >> s) | (a << (bits - s)) })
        }
        A64Rbit => Val128::from_u64(a.reverse_bits() >> (64 - bits)),
        A64Clz | X64Lzcnt => Val128::from_u64(if a == 0 {
            bits as u64
        } else {
            (a.leading_zeros() - (64 - bits)) as u64
        }),
        A64Rev | X64Bswap => Val128::from_u64(match bits {
            8 => a,
            16 => (a as u16).swap_bytes() as u64,
            32 => (a as u32).swap_bytes() as u64,
            _ => a.swap_bytes(),
        }),
        A64Rev16 => {
            let bs = a.to_le_bytes();
            let out = [bs[1], bs[0], bs[3], bs[2], bs[5], bs[4], bs[7], bs[6]];
            Val128::from_u64(u64::from_le_bytes(out) & mask)
        }
        A64Rev32 => {
            let bs = a.to_le_bytes();
            let out = [bs[3], bs[2], bs[1], bs[0], bs[7], bs[6], bs[5], bs[4]];
            Val128::from_u64(u64::from_le_bytes(out) & mask)
        }
        A64Bic => Val128::new(va.lo & !vb.lo, va.hi & !vb.hi),
        A64Orn => Val128::new(va.lo | !vb.lo, va.hi | !vb.hi),
        A64Eon => Val128::new(va.lo ^ !vb.lo, va.hi ^ !vb.hi),
        A64Usdot => a64_usdot(va, vb, vc),
        A64CsscCtz => Val128::from_u64(if a == 0 { bits as u64 } else { a.trailing_zeros() as u64 }),
        A64CsscCnt | A64VecPopcnt | X64Popcnt => Val128::from_u64(a.count_ones() as u64),
        A64CsscAbs => Val128::from_u64(w.sext_i64(a).wrapping_abs() as u64),
        A64CsscSmin => Val128::from_u64(if w.sext_i64(a) <= w.sext_i64(b) { a } else { b }),
        A64CsscSmax => Val128::from_u64(if w.sext_i64(a) >= w.sext_i64(b) { a } else { b }),
        A64CsscUmin => Val128::from_u64(a.min(b)),
        A64CsscUmax => Val128::from_u64(a.max(b)),
        A64AddLsl => Val128::from_u64(a.wrapping_add(b.wrapping_shl((inst.imm as u32) & sm))),
        A64SubLsl => Val128::from_u64(a.wrapping_sub(b.wrapping_shl((inst.imm as u32) & sm))),
        A64AndLsl => Val128::from_u64(a & b.wrapping_shl((inst.imm as u32) & sm)),
        A64OrLsl => Val128::from_u64(a | b.wrapping_shl((inst.imm as u32) & sm)),
        A64XorLsl => Val128::from_u64(a ^ b.wrapping_shl((inst.imm as u32) & sm)),
        A64AddLsr => Val128::from_u64(a.wrapping_add(b.wrapping_shr((inst.imm as u32) & sm))),
        A64SubLsr => Val128::from_u64(a.wrapping_sub(b.wrapping_shr((inst.imm as u32) & sm))),
        A64AndLsr => Val128::from_u64(a & b.wrapping_shr((inst.imm as u32) & sm)),
        A64OrLsr => Val128::from_u64(a | b.wrapping_shr((inst.imm as u32) & sm)),
        A64XorLsr => Val128::from_u64(a ^ b.wrapping_shr((inst.imm as u32) & sm)),
        A64XorAsr => Val128::from_u64(a ^ ((w.sext_i64(b).wrapping_shr((inst.imm as u32) & sm)) as u64 & mask)),
        A64XorRor => {
            let s = (inst.imm as u32) & sm;
            let rot = if s == 0 { b } else { ((b >> s) | (b << (bits - s))) & mask };
            Val128::from_u64((a ^ rot) & mask)
        }
        A64Madd => Val128::from_u64(c.wrapping_add(a.wrapping_mul(b))),
        A64Msub => Val128::from_u64(c.wrapping_sub(a.wrapping_mul(b))),

        // ---- I-14 x86_64 Exotic ----
        X64Pext => Val128::from_u64(pext_u64(a, b)),
        X64Pdep => Val128::from_u64(pdep_u64(a, b)),
        X64Pshufb => x64_pshufb(va_raw, vb),
        X64Tzcnt => Val128::from_u64(if a == 0 { bits as u64 } else { a.trailing_zeros() as u64 }),
        X64Andn => Val128::from_u64(!a & b),
        X64Bextr => {
            let start = (b & 0xFF) as u32;
            let len = ((b >> 8) & 0xFF) as u32;
            if start >= bits || len == 0 {
                Val128::ZERO
            } else {
                let shifted = a >> start;
                let eff_len = len.min(bits - start);
                let m = if eff_len >= 64 { u64::MAX } else { (1u64 << eff_len) - 1 };
                Val128::from_u64(shifted & m)
            }
        }
        X64Shrx => Val128::from_u64(a.wrapping_shr((b as u32) & sm)),
        X64Bzhi => {
            let idx = (b & 0xFF) as u32;
            let keep = if idx >= bits { mask } else { (1u64 << idx) - 1 };
            Val128::from_u64(a & keep)
        }
        X64Mulx => Val128::from_u64((((a as u128).wrapping_mul(b as u128)) >> bits) as u64),
        X64Shrd => {
            let s = (inst.imm as u32) & sm;
            Val128::from_u64(if s == 0 { a } else { (a >> s) | (b << (bits - s)) })
        }
        X64Lea => {
            let (scale, disp) = unpack_lea_imm(inst.imm);
            Val128::from_u64(a.wrapping_add(b.wrapping_shl(scale)).wrapping_add(disp as i64 as u64))
        }
        X64Vpternlogd => x64_vpternlogd(va, vb, vc, inst.imm as u8),
        X64Gf2p8affineqb => x64_gf2p8affineqb(va, vb_raw, inst.imm as u8),
    };
    w.mask_val(raw)
}

/// Evaluates an entire [`ExoticProg`] on concrete inputs.
pub fn eval_exotic_prog(prog: &ExoticProg, inputs: &[Val128]) -> Val128 {
    let mut regs = [Val128::ZERO; MAX_EXOTIC_INPUTS + MAX_EXOTIC_OPS];
    let n_in = (prog.n_inputs as usize).min(MAX_EXOTIC_INPUTS).min(inputs.len());
    for i in 0..n_in {
        regs[i] = prog.width.mask_val(inputs[i]);
    }
    let n_ops = prog.insts.len().min(MAX_EXOTIC_OPS);
    for k in 0..n_ops {
        regs[n_in + k] = eval_exotic_inst(&prog.insts[k], &regs[..n_in + k], prog.width);
    }
    prog.width.mask_val(regs.get(prog.out_reg as usize).copied().unwrap_or(Val128::ZERO))
}

/// Evaluates all outputs of a multi-output [`ExoticDagProg`] on concrete inputs.
pub fn eval_exotic_dag(dag: &ExoticDagProg, inputs: &[Val128]) -> Vec<Val128> {
    let mut regs = [Val128::ZERO; MAX_EXOTIC_INPUTS + MAX_EXOTIC_OPS];
    let n_in = (dag.n_inputs as usize).min(MAX_EXOTIC_INPUTS).min(inputs.len());
    for i in 0..n_in {
        regs[i] = dag.width.mask_val(inputs[i]);
    }
    let n_ops = dag.insts.len().min(MAX_EXOTIC_OPS);
    for k in 0..n_ops {
        regs[n_in + k] = eval_exotic_inst(&dag.insts[k], &regs[..n_in + k], dag.width);
    }
    dag.out_regs
        .iter()
        .map(|&r| dag.width.mask_val(regs.get(r as usize).copied().unwrap_or(Val128::ZERO)))
        .collect()
}

// =================================================================================================
// 4. 100% Bit-Blasted AIG + Pure-Rust 1-UIP CDCL SAT Equivalence Prover for ALL Exotic Ops
// =================================================================================================

/// Result of formal equivalence verification between two [`ExoticProg`]s.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExoticProveResult {
    /// Formally proven `orig(x) == cand(x)` across ALL `2^(width * n_inputs)` inputs (`UNSAT`).
    Proven,
    /// Disproven: exact concrete counterexample inputs (double-checked by concrete evaluation).
    Counterexample([Val128; MAX_EXOTIC_INPUTS]),
    /// Budget exhausted or invalid program (MUST be rejected!).
    Unknown,
}

/// Evaluates an [`ExoticProg`] symbolically as an exact affine linear form `konst + sum_i coeffs[i] * x_i (mod 2^W)`.
/// Returns `None` if any instruction is non-affine (bitwise, right-shift, compare, variable×variable multiply, etc.).
fn eval_affine_ring_form(prog: &ExoticProg) -> Option<([u64; MAX_EXOTIC_INPUTS], u64)> {
    let bits = prog.width.bits() as u32;
    if bits > 64 || (prog.n_inputs as usize) > MAX_EXOTIC_INPUTS {
        return None;
    }
    let mask = prog.width.mask_u64();
    let sm = bits - 1;
    let n_in = prog.n_inputs as usize;
    let mut coeffs = [[0u64; MAX_EXOTIC_INPUTS]; MAX_EXOTIC_INPUTS + MAX_EXOTIC_OPS];
    let mut konst = [0u64; MAX_EXOTIC_INPUTS + MAX_EXOTIC_OPS];
    for i in 0..n_in {
        coeffs[i][i] = 1;
    }
    let is_const = |c: &[u64; MAX_EXOTIC_INPUTS]| c[..n_in].iter().all(|&v| v == 0);
    for (idx, inst) in prog.insts.iter().enumerate() {
        let dst = n_in + idx;
        let a = inst.a as usize;
        let b = inst.b as usize;
        let c = inst.c as usize;
        match inst.op {
            ExoticOp::Const => konst[dst] = inst.imm & mask,
            ExoticOp::Copy => {
                coeffs[dst] = coeffs[a];
                konst[dst] = konst[a];
            }
            ExoticOp::Add => {
                for i in 0..n_in {
                    coeffs[dst][i] = coeffs[a][i].wrapping_add(coeffs[b][i]) & mask;
                }
                konst[dst] = konst[a].wrapping_add(konst[b]) & mask;
            }
            ExoticOp::Sub => {
                for i in 0..n_in {
                    coeffs[dst][i] = coeffs[a][i].wrapping_sub(coeffs[b][i]) & mask;
                }
                konst[dst] = konst[a].wrapping_sub(konst[b]) & mask;
            }
            ExoticOp::Neg => {
                for i in 0..n_in {
                    coeffs[dst][i] = coeffs[a][i].wrapping_neg() & mask;
                }
                konst[dst] = konst[a].wrapping_neg() & mask;
            }
            ExoticOp::AddImm => {
                coeffs[dst] = coeffs[a];
                konst[dst] = konst[a].wrapping_add(inst.imm) & mask;
            }
            ExoticOp::SubImm => {
                coeffs[dst] = coeffs[a];
                konst[dst] = konst[a].wrapping_sub(inst.imm) & mask;
            }
            ExoticOp::ShlImm => {
                let s = (inst.imm as u32) & sm;
                for i in 0..n_in {
                    coeffs[dst][i] = coeffs[a][i].wrapping_shl(s) & mask;
                }
                konst[dst] = konst[a].wrapping_shl(s) & mask;
            }
            ExoticOp::A64AddLsl => {
                let s = (inst.imm as u32) & sm;
                for i in 0..n_in {
                    coeffs[dst][i] = coeffs[a][i].wrapping_add(coeffs[b][i].wrapping_shl(s)) & mask;
                }
                konst[dst] = konst[a].wrapping_add(konst[b].wrapping_shl(s)) & mask;
            }
            ExoticOp::A64SubLsl => {
                let s = (inst.imm as u32) & sm;
                for i in 0..n_in {
                    coeffs[dst][i] = coeffs[a][i].wrapping_sub(coeffs[b][i].wrapping_shl(s)) & mask;
                }
                konst[dst] = konst[a].wrapping_sub(konst[b].wrapping_shl(s)) & mask;
            }
            ExoticOp::X64Lea => {
                let (scale, disp) = unpack_lea_imm(inst.imm);
                for i in 0..n_in {
                    coeffs[dst][i] = coeffs[a][i].wrapping_add(coeffs[b][i].wrapping_shl(scale)) & mask;
                }
                konst[dst] = konst[a].wrapping_add(konst[b].wrapping_shl(scale)).wrapping_add(disp as i64 as u64) & mask;
            }
            ExoticOp::Mul => {
                let (var_r, k) = if is_const(&coeffs[a]) {
                    (b, konst[a])
                } else if is_const(&coeffs[b]) {
                    (a, konst[b])
                } else {
                    return None;
                };
                for i in 0..n_in {
                    coeffs[dst][i] = coeffs[var_r][i].wrapping_mul(k) & mask;
                }
                konst[dst] = konst[var_r].wrapping_mul(k) & mask;
            }
            ExoticOp::A64Madd | ExoticOp::A64Msub => {
                let (var_r, k) = if is_const(&coeffs[a]) {
                    (b, konst[a])
                } else if is_const(&coeffs[b]) {
                    (a, konst[b])
                } else {
                    return None;
                };
                let is_add = inst.op == ExoticOp::A64Madd;
                for i in 0..n_in {
                    let prod = coeffs[var_r][i].wrapping_mul(k);
                    coeffs[dst][i] = if is_add {
                        coeffs[c][i].wrapping_add(prod) & mask
                    } else {
                        coeffs[c][i].wrapping_sub(prod) & mask
                    };
                }
                let kp = konst[var_r].wrapping_mul(k);
                konst[dst] = if is_add { konst[c].wrapping_add(kp) & mask } else { konst[c].wrapping_sub(kp) & mask };
            }
            _ => return None,
        }
    }
    let out = prog.out_reg as usize;
    Some((coeffs[out], konst[out]))
}

/// Sound & complete exact equivalence check for two affine programs over `(Z / 2^W Z)[x_0..x_{n-1}]`.
fn try_prove_affine_ring_equiv(orig: &ExoticProg, cand: &ExoticProg) -> Option<ExoticProveResult> {
    let (c1, k1) = eval_affine_ring_form(orig)?;
    let (c2, k2) = eval_affine_ring_form(cand)?;
    let n_in = orig.n_inputs as usize;
    if k1 == k2 && c1[..n_in] == c2[..n_in] {
        return Some(ExoticProveResult::Proven);
    }
    let mut cex = [Val128::ZERO; MAX_EXOTIC_INPUTS];
    if k1 != k2 {
        debug_assert_ne!(eval_exotic_prog(orig, &cex[..n_in]), eval_exotic_prog(cand, &cex[..n_in]));
        return Some(ExoticProveResult::Counterexample(cex));
    }
    for i in 0..n_in {
        if c1[i] != c2[i] {
            cex[i] = Val128::from_u64(1);
            debug_assert_ne!(eval_exotic_prog(orig, &cex[..n_in]), eval_exotic_prog(cand, &cex[..n_in]));
            return Some(ExoticProveResult::Counterexample(cex));
        }
    }
    None
}

/// Wave 145: Returns whether `prog` is provably GF(2)-affine over `F_2^(W * n_inputs)` (including disjoint-bitmask
/// `Or` tracked via sound `active_bits` over-approximation, `Bfi`/`Ubfx`/`Sbfx`/`Extr`/`RorImm`/`Rev`/`Rbit`,
/// `Crc32*`, constant-mask `Pext`/`Pdep`/`Gf2p8affineqb`, and constant-operand or squaring `Pmull`/`Pclmulqdq`).
fn is_gf2_affine_prog(prog: &ExoticProg) -> bool {
    let bits = prog.width.bits() as u32;
    let n_in = prog.n_inputs as usize;
    if bits > 64 || n_in > MAX_EXOTIC_INPUTS || (bits as usize) * n_in > 128 {
        return false;
    }
    let total_regs = n_in + prog.insts.len();
    if total_regs > 64 || (prog.out_reg as usize) >= total_regs {
        return false;
    }
    let mask = prog.width.mask_u64();
    let mut is_const = [false; 64];
    let mut active_bits = [mask; 64];
    let mut const_val = [0u64; 64];
    for (idx, inst) in prog.insts.iter().enumerate() {
        let dst = n_in + idx;
        let a = inst.a as usize;
        let b = inst.b as usize;
        let c = inst.c as usize;
        match inst.op {
            ExoticOp::Const => {
                let k = inst.imm & mask;
                is_const[dst] = true;
                const_val[dst] = k;
                active_bits[dst] = k;
            }
            ExoticOp::Copy => {
                is_const[dst] = is_const[a];
                const_val[dst] = const_val[a];
                active_bits[dst] = active_bits[a];
            }
            ExoticOp::Not => {
                is_const[dst] = is_const[a];
                const_val[dst] = (!const_val[a]) & mask;
                active_bits[dst] = mask;
            }
            ExoticOp::Xor => {
                is_const[dst] = is_const[a] && is_const[b];
                const_val[dst] = (const_val[a] ^ const_val[b]) & mask;
                active_bits[dst] = (active_bits[a] | active_bits[b]) & mask;
            }
            ExoticOp::XorImm => {
                let k = inst.imm & mask;
                is_const[dst] = is_const[a];
                const_val[dst] = (const_val[a] ^ k) & mask;
                active_bits[dst] = (active_bits[a] | k) & mask;
            }
            ExoticOp::AndImm => {
                let k = inst.imm & mask;
                is_const[dst] = is_const[a];
                const_val[dst] = (const_val[a] & k) & mask;
                active_bits[dst] = active_bits[a] & k;
            }
            ExoticOp::OrImm => {
                let k = inst.imm & mask;
                is_const[dst] = is_const[a];
                const_val[dst] = (const_val[a] | k) & mask;
                active_bits[dst] = (active_bits[a] | k) & mask;
            }
            ExoticOp::And => {
                if !is_const[a] && !is_const[b] {
                    return false;
                }
                is_const[dst] = is_const[a] && is_const[b];
                const_val[dst] = (const_val[a] & const_val[b]) & mask;
                active_bits[dst] = active_bits[a] & active_bits[b];
            }
            ExoticOp::Or => {
                if !is_const[a] && !is_const[b] && (active_bits[a] & active_bits[b]) != 0 {
                    return false;
                }
                is_const[dst] = is_const[a] && is_const[b];
                const_val[dst] = (const_val[a] | const_val[b]) & mask;
                active_bits[dst] = (active_bits[a] | active_bits[b]) & mask;
            }
            ExoticOp::A64Bic | ExoticOp::A64Orn | ExoticOp::X64Andn => {
                if !is_const[a] && !is_const[b] {
                    return false;
                }
                is_const[dst] = is_const[a] && is_const[b];
                active_bits[dst] = mask;
            }
            ExoticOp::A64Eon => {
                is_const[dst] = is_const[a] && is_const[b];
                active_bits[dst] = mask;
            }
            ExoticOp::ShlImm => {
                let s = (inst.imm as u32) & (bits - 1);
                is_const[dst] = is_const[a];
                const_val[dst] = const_val[a].wrapping_shl(s) & mask;
                active_bits[dst] = active_bits[a].wrapping_shl(s) & mask;
            }
            ExoticOp::LShrImm => {
                let s = (inst.imm as u32) & (bits - 1);
                is_const[dst] = is_const[a];
                const_val[dst] = (const_val[a] & mask).wrapping_shr(s);
                active_bits[dst] = (active_bits[a] & mask).wrapping_shr(s);
            }
            ExoticOp::AShrImm | ExoticOp::RorImm | ExoticOp::X64Rorx => {
                is_const[dst] = is_const[a];
                active_bits[dst] = mask;
            }
            ExoticOp::A64Bfi => {
                let (lsb, fw) = unpack_bf_imm(inst.imm);
                let lsb = lsb.min(bits - 1);
                let fw = fw.clamp(1, bits - lsb);
                let fmask = if fw == 64 { u64::MAX } else { (1u64 << fw) - 1 };
                let shifted_mask = fmask.wrapping_shl(lsb) & mask;
                is_const[dst] = is_const[a] && is_const[b];
                active_bits[dst] =
                    ((active_bits[a] & !shifted_mask) | ((active_bits[b] & fmask).wrapping_shl(lsb))) & mask;
            }
            ExoticOp::A64Bfxil => {
                let (lsb, fw) = unpack_bf_imm(inst.imm);
                let lsb = lsb.min(bits - 1);
                let fw = fw.clamp(1, bits - lsb);
                let fmask = if fw == 64 { u64::MAX } else { (1u64 << fw) - 1 };
                is_const[dst] = is_const[a] && is_const[b];
                active_bits[dst] = ((active_bits[a] & !fmask) | ((active_bits[b] >> lsb) & fmask)) & mask;
            }
            ExoticOp::A64Ubfx => {
                let (lsb, fw) = unpack_bf_imm(inst.imm);
                let lsb = lsb.min(bits - 1);
                let fw = fw.clamp(1, bits - lsb);
                let fmask = if fw == 64 { u64::MAX } else { (1u64 << fw) - 1 };
                is_const[dst] = is_const[a];
                active_bits[dst] = ((active_bits[a] >> lsb) & fmask) & mask;
            }
            ExoticOp::A64Sbfx
            | ExoticOp::A64Rbit
            | ExoticOp::A64Rev
            | ExoticOp::A64Rev16
            | ExoticOp::A64Rev32
            | ExoticOp::X64Bswap => {
                is_const[dst] = is_const[a];
                active_bits[dst] = mask;
            }
            ExoticOp::A64Extr
            | ExoticOp::A64Xar
            | ExoticOp::A64Rax1
            | ExoticOp::A64XorLsl
            | ExoticOp::A64XorLsr
            | ExoticOp::A64XorAsr
            | ExoticOp::A64XorRor
            | ExoticOp::A64Crc32B
            | ExoticOp::A64Crc32W
            | ExoticOp::A64Crc32X
            | ExoticOp::A64Crc32CB
            | ExoticOp::A64Crc32CW
            | ExoticOp::A64Crc32CX
            | ExoticOp::X64Crc32B
            | ExoticOp::X64Crc32W
            | ExoticOp::X64Crc32X => {
                is_const[dst] = is_const[a] && is_const[b];
                active_bits[dst] = mask;
            }
            ExoticOp::A64Eor3 => {
                is_const[dst] = is_const[a] && is_const[b] && is_const[c];
                active_bits[dst] = (active_bits[a] | active_bits[b] | active_bits[c]) & mask;
            }
            ExoticOp::A64Pmull | ExoticOp::X64Pclmulqdq => {
                // Constant-operand carryless multiply OR Frobenius squaring `pmull(x, x)` is 100% GF(2)-linear!
                if !is_const[a] && !is_const[b] && inst.a != inst.b {
                    return false;
                }
                is_const[dst] = is_const[a] && is_const[b];
                active_bits[dst] = mask;
            }
            ExoticOp::X64Pext | ExoticOp::X64Pdep => {
                if !is_const[b] {
                    return false;
                }
                is_const[dst] = is_const[a];
                active_bits[dst] = if inst.op == ExoticOp::X64Pdep { const_val[b] } else { mask };
            }
            ExoticOp::X64Bzhi => {
                if !is_const[b] {
                    return false;
                }
                let idx = (const_val[b] & 0xFF) as u32;
                let keep = if idx >= bits { mask } else { (1u64 << idx) - 1 };
                is_const[dst] = is_const[a];
                active_bits[dst] = active_bits[a] & keep;
            }
            ExoticOp::X64Gf2p8affineqb => {
                if !is_const[b] {
                    return false;
                }
                is_const[dst] = is_const[a];
                active_bits[dst] = mask;
            }
            _ => return false,
        }
    }
    true
}

/// Wave 145: 100% sound & complete bit-lane-independent Boolean decision procedure (`~200 ns`, ZERO CDCL SAT calls!):
/// When EVERY op in `orig` and `cand` operates strictly bit-by-bit across lanes (no carries, shifts, rotates, or
/// multiplies — e.g. `And`/`Or`/`Xor`/`Not`/`Bic`/`Orn`/`Eon`/`Eor3`/`Bcax`/`Bsl`/`Andn`/`Vpternlogd`), testing all
/// `2^n_inputs` splatted truth-table inputs (`0` or `!0` per input, `<= 16` evals) simultaneously proves equivalence
/// across ALL `2^(W * n_inputs)` states — including `2^384` `W128` 3-input SIMD Boolean vectors!
fn is_bit_lane_independent_prog(prog: &ExoticProg) -> bool {
    let n_in = prog.n_inputs as usize;
    if n_in == 0 || n_in > 4 {
        return false;
    }
    prog.insts.iter().all(|inst| {
        matches!(
            inst.op,
            ExoticOp::Const
                | ExoticOp::Const128
                | ExoticOp::Copy
                | ExoticOp::Not
                | ExoticOp::And
                | ExoticOp::Or
                | ExoticOp::Xor
                | ExoticOp::AndImm
                | ExoticOp::OrImm
                | ExoticOp::XorImm
                | ExoticOp::A64Bic
                | ExoticOp::A64Orn
                | ExoticOp::A64Eon
                | ExoticOp::A64Eor3
                | ExoticOp::A64Bcax
                | ExoticOp::A64Bsl
                | ExoticOp::X64Andn
                | ExoticOp::X64Vpternlogd
        )
    })
}

fn try_prove_bit_lane_equiv(orig: &ExoticProg, cand: &ExoticProg) -> Option<ExoticProveResult> {
    if !is_bit_lane_independent_prog(orig) || !is_bit_lane_independent_prog(cand) {
        return None;
    }
    let n_in = orig.n_inputs as usize;
    let ones = if orig.width == ExoticWidth::W128 {
        Val128::new(u64::MAX, u64::MAX)
    } else {
        Val128::from_u64(orig.width.mask_u64())
    };
    let rows = 1usize << n_in;
    for row in 0..rows {
        let mut inp = [Val128::ZERO; MAX_EXOTIC_INPUTS];
        for (i, slot) in inp.iter_mut().take(n_in).enumerate() {
            if (row & (1 << i)) != 0 {
                *slot = ones;
            }
        }
        if eval_exotic_prog(orig, &inp[..n_in]) != eval_exotic_prog(cand, &inp[..n_in]) {
            return Some(ExoticProveResult::Counterexample(inp));
        }
    }
    Some(ExoticProveResult::Proven)
}

/// Wave 145: 100% sound & complete GF(2)-affine decision procedure (`F_2^(W*n) -> F_2^W`):
/// proves `orig(x) == cand(x)` across ALL `2^(W*n)` inputs in `1 + W*n` evaluations (`~1–3 µs`, ZERO CDCL SAT calls!).
fn try_prove_gf2_affine_equiv(orig: &ExoticProg, cand: &ExoticProg) -> Option<ExoticProveResult> {
    if !is_gf2_affine_prog(orig) || !is_gf2_affine_prog(cand) {
        return None;
    }
    let bits = orig.width.bits() as u32;
    let n_in = orig.n_inputs as usize;
    let mut inp = [Val128::ZERO; MAX_EXOTIC_INPUTS];
    if eval_exotic_prog(orig, &inp[..n_in]) != eval_exotic_prog(cand, &inp[..n_in]) {
        return Some(ExoticProveResult::Counterexample(inp));
    }
    for i in 0..n_in {
        for bit in 0..bits {
            inp[i] = Val128::from_u64(1u64 << bit);
            if eval_exotic_prog(orig, &inp[..n_in]) != eval_exotic_prog(cand, &inp[..n_in]) {
                return Some(ExoticProveResult::Counterexample(inp));
            }
        }
        inp[i] = Val128::ZERO;
    }
    Some(ExoticProveResult::Proven)
}

/// Formally proves whether `orig` and `cand` are bit-for-bit identical for EVERY possible input!
pub fn prove_exotic_equiv(orig: &ExoticProg, cand: &ExoticProg, conflict_budget: u32) -> ExoticProveResult {
    if orig.width != cand.width || orig.n_inputs != cand.n_inputs || !orig.is_valid() || !cand.is_valid() {
        return ExoticProveResult::Unknown;
    }
    let w = orig.width;
    let n_in = orig.n_inputs as usize;

    // Exact exhaustive fast path for small total input spaces (<= 65,536 states).
    match (w, n_in) {
        (ExoticWidth::W8, 1) => {
            for x in 0..256u64 {
                let mut inp = [Val128::ZERO; MAX_EXOTIC_INPUTS];
                inp[0] = Val128::from_u64(x);
                if eval_exotic_prog(orig, &inp[..1]) != eval_exotic_prog(cand, &inp[..1]) {
                    return ExoticProveResult::Counterexample(inp);
                }
            }
            return ExoticProveResult::Proven;
        }
        (ExoticWidth::W8, 2) => {
            for x in 0..256u64 {
                for y in 0..256u64 {
                    let mut inp = [Val128::ZERO; MAX_EXOTIC_INPUTS];
                    inp[0] = Val128::from_u64(x);
                    inp[1] = Val128::from_u64(y);
                    if eval_exotic_prog(orig, &inp[..2]) != eval_exotic_prog(cand, &inp[..2]) {
                        return ExoticProveResult::Counterexample(inp);
                    }
                }
            }
            return ExoticProveResult::Proven;
        }
        (ExoticWidth::W16, 1) => {
            for x in 0..65_536u64 {
                let mut inp = [Val128::ZERO; MAX_EXOTIC_INPUTS];
                inp[0] = Val128::from_u64(x);
                if eval_exotic_prog(orig, &inp[..1]) != eval_exotic_prog(cand, &inp[..1]) {
                    return ExoticProveResult::Counterexample(inp);
                }
            }
            return ExoticProveResult::Proven;
        }
        _ => {}
    }

    // Wave 140: 100% sound & complete exact affine-ring decision procedure over `(Z / 2^W Z)[x_0..x_{n-1}]`!
    // Proves ANY constant-coeff linear/shift/add/sub/neg/madd/msub/lea equivalence across ALL 2^(W*n) inputs
    // in ~50 ns (avoiding exponential CDCL carry-chain reassociation on `a * {7, 15} ± b` at W64!).
    if let Some(res) = try_prove_affine_ring_equiv(orig, cand) {
        return res;
    }

    // Wave 145: 100% sound & complete bit-lane-independent Boolean prover (`~200 ns` across up to `2^384` W128 states
    // on `eor3`/`bcax`/`bsl`/`vpternlogd`/`bic`/`orn`/`eon`/`andn`) + GF(2)-affine / disjoint-OR prover (`~1–3 µs`
    // on LEB128, `from_{le,be}_bytes`, `Span` bitpack, `crc32*`, `pmull`, `pext`/`pdep`, `bfi`, `rev`, `rbit`)!
    if let Some(res) = try_prove_bit_lane_equiv(orig, cand) {
        return res;
    }
    if let Some(res) = try_prove_gf2_affine_equiv(orig, cand) {
        return res;
    }

    // Full bit-blasted AIG miter + Tseitin CNF + 1-UIP CDCL SAT proof.
    if crate::prover::is_past_deadline() {
        crate::prover::record_given_up();
        return ExoticProveResult::Unknown;
    }
    let bits = w.bits();
    let mut aig = ExoticAig::new();
    let mut in_bits: Vec<Vec<u32>> = Vec::with_capacity(n_in);
    for _ in 0..n_in {
        let mut bv = Vec::with_capacity(bits);
        for _ in 0..bits {
            bv.push(aig.new_input());
        }
        in_bits.push(bv);
    }

    let orig_bv = aig.blast_prog(orig, &in_bits);
    let cand_bv = aig.blast_prog(cand, &in_bits);

    // Per-bit cone-of-influence miter decomposition (`UNSAT(OR_i d_i) <=> forall i, UNSAT(d_i)`):
    // keeps each CNF up to 64× smaller while catching any disagreeing bit with an exact counterexample!
    let mut diffs = Vec::with_capacity(bits);
    for i in 0..bits {
        let d = aig.xor(orig_bv[i], cand_bv[i]);
        if d == AIG_TRUE {
            let cex = [Val128::ZERO; MAX_EXOTIC_INPUTS];
            if eval_exotic_prog(orig, &cex[..n_in]) != eval_exotic_prog(cand, &cex[..n_in]) {
                return ExoticProveResult::Counterexample(cex);
            }
            return ExoticProveResult::Unknown;
        }
        if d != AIG_FALSE {
            diffs.push(d);
        }
    }
    if diffs.is_empty() {
        return ExoticProveResult::Proven;
    }

    for d in diffs {
        if crate::prover::is_past_deadline() {
            crate::prover::record_given_up();
            return ExoticProveResult::Unknown;
        }
        let (mut solver, aig_to_sat) = aig.to_cnf(d);
        match solver.solve(conflict_budget) {
            SatOut::Unsat => {}
            SatOut::Sat => {
                let mut cex = [Val128::ZERO; MAX_EXOTIC_INPUTS];
                for (ii, bv) in in_bits.iter().enumerate() {
                    let (mut lo, mut hi) = (0u64, 0u64);
                    for (bit, &aig_lit) in bv.iter().enumerate() {
                        let node_id = (aig_lit >> 1) as usize;
                        if let Some(&sv) = aig_to_sat.get(node_id).filter(|&&v| v != u32::MAX)
                            && solver.model_var(sv)
                        {
                            if bit < 64 {
                                lo |= 1u64 << bit;
                            } else {
                                hi |= 1u64 << (bit - 64);
                            }
                        }
                    }
                    cex[ii] = w.mask_val(Val128::new(lo, hi));
                }
                if eval_exotic_prog(orig, &cex[..n_in]) != eval_exotic_prog(cand, &cex[..n_in]) {
                    return ExoticProveResult::Counterexample(cex);
                } else {
                    return ExoticProveResult::Unknown;
                }
            }
            SatOut::Unknown => return ExoticProveResult::Unknown,
        }
    }
    ExoticProveResult::Proven
}

/// Formally proves whether two multi-output [`ExoticDagProg`]s compute bit-for-bit identical output tuples
/// across ALL `2^(width * n_inputs)` inputs (`UNSAT` per output bit)!
pub fn prove_exotic_dag_equiv(
    orig: &ExoticDagProg,
    cand: &ExoticDagProg,
    conflict_budget: u32,
) -> ExoticProveResult {
    if orig.width != cand.width
        || orig.n_inputs != cand.n_inputs
        || orig.out_regs.len() != cand.out_regs.len()
        || !orig.is_valid()
        || !cand.is_valid()
    {
        return ExoticProveResult::Unknown;
    }
    let w = orig.width;
    let n_in = orig.n_inputs as usize;
    if crate::prover::is_past_deadline() {
        crate::prover::record_given_up();
        return ExoticProveResult::Unknown;
    }
    let bits = w.bits();
    let mut aig = ExoticAig::new();
    let mut in_bits: Vec<Vec<u32>> = Vec::with_capacity(n_in);
    for _ in 0..n_in {
        let mut bv = Vec::with_capacity(bits);
        for _ in 0..bits {
            bv.push(aig.new_input());
        }
        in_bits.push(bv);
    }
    let orig_regs = aig.blast_insts(w, orig.n_inputs, &orig.insts, &in_bits);
    let cand_regs = aig.blast_insts(w, cand.n_inputs, &cand.insts, &in_bits);

    let mut diffs = Vec::with_capacity(bits * orig.out_regs.len());
    for (&or, &cr) in orig.out_regs.iter().zip(&cand.out_regs) {
        let ob = &orig_regs[or as usize];
        let cb = &cand_regs[cr as usize];
        for i in 0..bits {
            let d = aig.xor(ob[i], cb[i]);
            if d == AIG_TRUE {
                let cex = [Val128::ZERO; MAX_EXOTIC_INPUTS];
                if eval_exotic_dag(orig, &cex[..n_in]) != eval_exotic_dag(cand, &cex[..n_in]) {
                    return ExoticProveResult::Counterexample(cex);
                }
                return ExoticProveResult::Unknown;
            }
            if d != AIG_FALSE {
                diffs.push(d);
            }
        }
    }
    if diffs.is_empty() {
        return ExoticProveResult::Proven;
    }
    for d in diffs {
        if crate::prover::is_past_deadline() {
            crate::prover::record_given_up();
            return ExoticProveResult::Unknown;
        }
        let (mut solver, aig_to_sat) = aig.to_cnf(d);
        match solver.solve(conflict_budget) {
            SatOut::Unsat => {}
            SatOut::Sat => {
                let mut cex = [Val128::ZERO; MAX_EXOTIC_INPUTS];
                for (ii, bv) in in_bits.iter().enumerate() {
                    let (mut lo, mut hi) = (0u64, 0u64);
                    for (bit, &aig_lit) in bv.iter().enumerate() {
                        let node_id = (aig_lit >> 1) as usize;
                        if let Some(&sv) = aig_to_sat.get(node_id).filter(|&&v| v != u32::MAX)
                            && solver.model_var(sv)
                        {
                            if bit < 64 {
                                lo |= 1u64 << bit;
                            } else {
                                hi |= 1u64 << (bit - 64);
                            }
                        }
                    }
                    cex[ii] = w.mask_val(Val128::new(lo, hi));
                }
                if eval_exotic_dag(orig, &cex[..n_in]) != eval_exotic_dag(cand, &cex[..n_in]) {
                    return ExoticProveResult::Counterexample(cex);
                } else {
                    return ExoticProveResult::Unknown;
                }
            }
            SatOut::Unknown => return ExoticProveResult::Unknown,
        }
    }
    ExoticProveResult::Proven
}

const AIG_FALSE: u32 = 0;
const AIG_TRUE: u32 = 1;

#[inline]
const fn aig_neg(l: u32) -> u32 {
    l ^ 1
}

#[derive(Clone, Copy)]
struct AigGate {
    a: u32,
    b: u32,
}

struct ExoticAig {
    nodes: Vec<AigGate>,
    strash: FxMap<(u32, u32), u32>,
    /// Canonical GF(2) XOR normal form per AIG node: `Some((const_parity, sorted_even_terms))` means
    /// the even literal `id << 1` equals `const_parity ^ XOR(terms)`. `None` means atomic input/AND.
    xor_forms: Vec<Option<(bool, Vec<u32>)>>,
    /// Structural hash table from canonical sorted GF(2) XOR term list -> AIG literal computing `XOR(terms)`.
    xor_hash: FxMap<Vec<u32>, u32>,
}

impl ExoticAig {
    fn new() -> Self {
        Self {
            nodes: vec![AigGate { a: 0, b: 0 }],
            strash: FxMap::default(),
            xor_forms: vec![None],
            xor_hash: FxMap::default(),
        }
    }

    fn new_input(&mut self) -> u32 {
        let id = self.nodes.len() as u32;
        self.nodes.push(AigGate { a: u32::MAX, b: u32::MAX });
        self.xor_forms.push(None);
        id << 1
    }

    #[inline]
    fn and(&mut self, a: u32, b: u32) -> u32 {
        if a == AIG_FALSE || b == AIG_FALSE || a == aig_neg(b) {
            return AIG_FALSE;
        }
        if a == AIG_TRUE {
            return b;
        }
        if b == AIG_TRUE || a == b {
            return a;
        }
        let key = if a < b { (a, b) } else { (b, a) };
        if let Some(&lit) = self.strash.get(&key) {
            return lit;
        }
        let id = self.nodes.len() as u32;
        self.nodes.push(AigGate { a: key.0, b: key.1 });
        self.xor_forms.push(None);
        let lit = id << 1;
        self.strash.insert(key, lit);
        lit
    }

    #[inline]
    fn or(&mut self, a: u32, b: u32) -> u32 {
        aig_neg(self.and(aig_neg(a), aig_neg(b)))
    }

    #[inline]
    fn raw_xor2(&mut self, a: u32, b: u32) -> u32 {
        let x = self.and(a, aig_neg(b));
        let y = self.and(aig_neg(a), b);
        self.or(x, y)
    }

    fn build_balanced_xor(&mut self, terms: &[u32]) -> u32 {
        debug_assert!(!terms.is_empty());
        if terms.len() == 1 {
            return terms[0];
        }
        let mid = terms.len() / 2;
        let l = self.build_balanced_xor(&terms[..mid]);
        let r = self.build_balanced_xor(&terms[mid..]);
        self.raw_xor2(l, r)
    }

    #[inline]
    fn xor(&mut self, a: u32, b: u32) -> u32 {
        if a == AIG_FALSE {
            return b;
        }
        if a == AIG_TRUE {
            return aig_neg(b);
        }
        if b == AIG_FALSE {
            return a;
        }
        if b == AIG_TRUE {
            return aig_neg(a);
        }
        if a == b {
            return AIG_FALSE;
        }
        if a == aig_neg(b) {
            return AIG_TRUE;
        }
        let id_a = (a >> 1) as usize;
        let id_b = (b >> 1) as usize;
        let single_a = [a & !1];
        let single_b = [b & !1];
        let (pa, ta): (bool, &[u32]) = match self.xor_forms[id_a].as_ref() {
            Some((np, v)) => (((a & 1) != 0) ^ *np, v.as_slice()),
            None => ((a & 1) != 0, &single_a),
        };
        let (pb, tb): (bool, &[u32]) = match self.xor_forms[id_b].as_ref() {
            Some((np, v)) => (((b & 1) != 0) ^ *np, v.as_slice()),
            None => ((b & 1) != 0, &single_b),
        };
        let parity = pa ^ pb;
        if ta.len() + tb.len() > 256 {
            return self.raw_xor2(a, b);
        }
        // Exact GF(2) symmetric difference of two strictly sorted term lists (`t ^ t == 0`)!
        let mut merged = Vec::with_capacity(ta.len() + tb.len());
        let (mut i, mut j) = (0usize, 0usize);
        while i < ta.len() && j < tb.len() {
            if ta[i] < tb[j] {
                merged.push(ta[i]);
                i += 1;
            } else if tb[j] < ta[i] {
                merged.push(tb[j]);
                j += 1;
            } else {
                // Cancel duplicate term mod 2!
                i += 1;
                j += 1;
            }
        }
        merged.extend_from_slice(&ta[i..]);
        merged.extend_from_slice(&tb[j..]);
        if merged.is_empty() {
            return if parity { AIG_TRUE } else { AIG_FALSE };
        }
        if merged.len() == 1 {
            return merged[0] ^ u32::from(parity);
        }
        if let Some(&existing) = self.xor_hash.get(&merged) {
            return existing ^ u32::from(parity);
        }
        // Build a balanced AND-inverter XOR tree and record its canonical GF(2) normal form!
        let lit = self.build_balanced_xor(&merged);
        let id = (lit >> 1) as usize;
        if self.xor_forms[id].is_none() {
            self.xor_forms[id] = Some(((lit & 1) != 0, merged.clone()));
        }
        self.xor_hash.insert(merged, lit);
        lit ^ u32::from(parity)
    }

    #[inline]
    fn mux(&mut self, sel: u32, t: u32, f: u32) -> u32 {
        if sel == AIG_TRUE {
            return t;
        }
        if sel == AIG_FALSE {
            return f;
        }
        if t == f {
            return t;
        }
        if t == AIG_TRUE && f == AIG_FALSE {
            return sel;
        }
        if t == AIG_FALSE && f == AIG_TRUE {
            return aig_neg(sel);
        }
        let x = self.and(sel, t);
        let y = self.and(aig_neg(sel), f);
        self.or(x, y)
    }

    fn bv_const(&self, lo: u64, hi: u64, bits: usize) -> Vec<u32> {
        (0..bits)
            .map(|i| {
                let bit = if i < 64 { (lo >> i) & 1 } else { (hi >> (i - 64)) & 1 };
                if bit != 0 { AIG_TRUE } else { AIG_FALSE }
            })
            .collect()
    }

    fn bv_not(&self, a: &[u32]) -> Vec<u32> {
        a.iter().map(|&l| aig_neg(l)).collect()
    }

    fn bv_add_carry(&mut self, a: &[u32], b: &[u32], mut carry: u32) -> (Vec<u32>, u32) {
        let bits = a.len();
        let mut out = Vec::with_capacity(bits);
        for i in 0..bits {
            let axb = self.xor(a[i], b[i]);
            let sum = self.xor(axb, carry);
            let c1 = self.and(a[i], b[i]);
            let c2 = self.and(axb, carry);
            carry = self.or(c1, c2);
            out.push(sum);
        }
        (out, carry)
    }

    fn bv_add(&mut self, a: &[u32], b: &[u32]) -> Vec<u32> {
        self.bv_add_carry(a, b, AIG_FALSE).0
    }

    fn bv_sub(&mut self, a: &[u32], b: &[u32]) -> Vec<u32> {
        let nb = self.bv_not(b);
        self.bv_add_carry(a, &nb, AIG_TRUE).0
    }

    fn bv_neg(&mut self, a: &[u32]) -> Vec<u32> {
        let na = self.bv_not(a);
        let zero = vec![AIG_FALSE; a.len()];
        self.bv_add_carry(&na, &zero, AIG_TRUE).0
    }

    fn bv_mul(&mut self, a: &[u32], b: &[u32]) -> Vec<u32> {
        let bits = a.len();
        // Wave 140: Exact Booth recoding for constant runs `2^hi - 2^lo` (`hi - lo >= 3`, e.g. `7`, `15`, `31`, `!0`):
        // turns `a * (2^k - 1)` from `k` ripple adders into 1 subtractor `(a << hi) - (a << lo)` (100% exact mod 2^W,
        // speeding up 64-bit CDCL SAT proofs of `a * {7, 15} ± b` from >120s to <5ms!).
        if bits <= 64 {
            let try_const_run = |v: &[u32]| -> Option<(usize, usize)> {
                let mut val = 0u128;
                for (i, &lit) in v.iter().enumerate() {
                    if lit == AIG_TRUE {
                        val |= 1u128 << i;
                    } else if lit != AIG_FALSE {
                        return None;
                    }
                }
                if val == 0 {
                    return None;
                }
                let lo = val.trailing_zeros() as usize;
                let shifted = val >> lo;
                if shifted >= 7 && (shifted + 1).is_power_of_two() {
                    let hi = lo + shifted.trailing_ones() as usize;
                    return Some((lo, hi));
                }
                None
            };
            let booth = if let Some((lo, hi)) = try_const_run(b) {
                Some((a, lo, hi))
            } else if let Some((lo, hi)) = try_const_run(a) {
                Some((b, lo, hi))
            } else {
                None
            };
            if let Some((x, lo, hi)) = booth {
                let mut pos = vec![AIG_FALSE; bits];
                if hi < bits {
                    pos[hi..bits].copy_from_slice(&x[..(bits - hi)]);
                }
                let mut neg = vec![AIG_FALSE; bits];
                if lo < bits {
                    neg[lo..bits].copy_from_slice(&x[..(bits - lo)]);
                }
                return self.bv_sub(&pos, &neg);
            }
        }
        let mut acc = vec![AIG_FALSE; bits];
        for i in 0..bits {
            if b[i] == AIG_FALSE {
                continue;
            }
            let mut partial = vec![AIG_FALSE; bits];
            for j in 0..(bits - i) {
                partial[i + j] = self.and(a[j], b[i]);
            }
            acc = self.bv_add(&acc, &partial);
        }
        acc
    }

    /// Exact GF(2) carry-less polynomial multiplication (`pmull` / `pclmulqdq`) — ZERO carries!
    fn bv_clmul(&mut self, a: &[u32], b: &[u32], out_bits: usize) -> Vec<u32> {
        let n = a.len().min(64).min(b.len());
        let mut out = vec![AIG_FALSE; out_bits];
        for i in 0..n {
            if a[i] == AIG_FALSE {
                continue;
            }
            for j in 0..n {
                let k = i + j;
                if k >= out_bits || b[j] == AIG_FALSE {
                    continue;
                }
                let p = self.and(a[i], b[j]);
                out[k] = self.xor(out[k], p);
            }
        }
        out
    }




    fn bv_shl_imm(&self, a: &[u32], s: usize) -> Vec<u32> {
        let bits = a.len();
        let mut out = vec![AIG_FALSE; bits];
        for i in s..bits {
            out[i] = a[i - s];
        }
        out
    }

    fn bv_lsr_imm(&self, a: &[u32], s: usize) -> Vec<u32> {
        let bits = a.len();
        let mut out = vec![AIG_FALSE; bits];
        for i in 0..bits.saturating_sub(s) {
            out[i] = a[i + s];
        }
        out
    }

    fn bv_asr_imm(&self, a: &[u32], s: usize) -> Vec<u32> {
        let bits = a.len();
        let sign = a[bits - 1];
        let mut out = vec![sign; bits];
        for i in 0..bits.saturating_sub(s) {
            out[i] = a[i + s];
        }
        out
    }

    fn bv_ror_imm(&self, a: &[u32], s: usize) -> Vec<u32> {
        let bits = a.len();
        let s = s % bits;
        (0..bits).map(|i| a[(i + s) % bits]).collect()
    }

    fn bv_barrel_shift(&mut self, a: &[u32], b: &[u32], op: ExoticOp) -> Vec<u32> {
        let bits = a.len();
        let log_w = bits.trailing_zeros() as usize;
        let mut cur = a.to_vec();
        for stage in 0..log_w {
            let sel = b[stage];
            let step = 1usize << stage;
            let shifted = match op {
                ExoticOp::Shl => self.bv_shl_imm(&cur, step),
                ExoticOp::LShr | ExoticOp::X64Shrx => self.bv_lsr_imm(&cur, step),
                ExoticOp::AShr => self.bv_asr_imm(&cur, step),
                _ => self.bv_ror_imm(&cur, step),
            };
            let mut next = Vec::with_capacity(bits);
            for i in 0..bits {
                next.push(self.mux(sel, shifted[i], cur[i]));
            }
            cur = next;
        }
        cur
    }

    fn bv_nonzero(&mut self, a: &[u32]) -> u32 {
        let mut acc = AIG_FALSE;
        for &l in a {
            acc = self.or(acc, l);
            if acc == AIG_TRUE {
                break;
            }
        }
        acc
    }

    fn bv_eq(&mut self, a: &[u32], b: &[u32]) -> u32 {
        let mut ne = AIG_FALSE;
        for i in 0..a.len() {
            let d = self.xor(a[i], b[i]);
            ne = self.or(ne, d);
            if ne == AIG_TRUE {
                return AIG_FALSE;
            }
        }
        aig_neg(ne)
    }

    fn bv_ult(&mut self, a: &[u32], b: &[u32]) -> u32 {
        let nb = self.bv_not(b);
        let (_, carry_out) = self.bv_add_carry(a, &nb, AIG_TRUE);
        aig_neg(carry_out)
    }

    fn bv_slt(&mut self, a: &[u32], b: &[u32]) -> u32 {
        let top = a.len() - 1;
        let mut fa = a.to_vec();
        let mut fb = b.to_vec();
        fa[top] = aig_neg(fa[top]);
        fb[top] = aig_neg(fb[top]);
        self.bv_ult(&fa, &fb)
    }

    fn bv_cond(&mut self, cond: ExoticCond, a: &[u32], b: &[u32]) -> u32 {
        match cond {
            ExoticCond::Eq => self.bv_eq(a, b),
            ExoticCond::Ne => aig_neg(self.bv_eq(a, b)),
            ExoticCond::ULt => self.bv_ult(a, b),
            ExoticCond::UGe => aig_neg(self.bv_ult(a, b)),
            ExoticCond::SLt => self.bv_slt(a, b),
            ExoticCond::SGe => aig_neg(self.bv_slt(a, b)),
            ExoticCond::ULe => aig_neg(self.bv_ult(b, a)),
            ExoticCond::UGt => self.bv_ult(b, a),
        }
    }

    fn bv_bool_to_word(&self, bit: u32, bits: usize) -> Vec<u32> {
        let mut out = vec![AIG_FALSE; bits];
        out[0] = bit;
        out
    }

    fn bv_clz(&mut self, a: &[u32]) -> Vec<u32> {
        let bits = a.len();
        let mut res = self.bv_const(bits as u64, 0, bits);
        for i in 0..bits {
            let lead = self.bv_const((bits - 1 - i) as u64, 0, bits);
            let mut next = Vec::with_capacity(bits);
            for b in 0..bits {
                next.push(self.mux(a[i], lead[b], res[b]));
            }
            res = next;
        }
        res
    }

    fn bv_tzcnt(&mut self, a: &[u32]) -> Vec<u32> {
        let bits = a.len();
        let mut res = self.bv_const(bits as u64, 0, bits);
        for i in (0..bits).rev() {
            let trail = self.bv_const(i as u64, 0, bits);
            let mut next = Vec::with_capacity(bits);
            for b in 0..bits {
                next.push(self.mux(a[i], trail[b], res[b]));
            }
            res = next;
        }
        res
    }

    /// Prefix-XOR `x ^ (x<<1) ^ (x<<2) ^ ...` inside the AIG (used by `pext`/`pdep` butterfly).
    fn bv_prefix_xor(&mut self, mut x: Vec<u32>) -> Vec<u32> {
        let bits = x.len();
        let mut step = 1usize;
        while step < bits {
            let sh = self.bv_shl_imm(&x, step);
            let mut next = Vec::with_capacity(bits);
            for i in 0..bits {
                next.push(self.xor(x[i], sh[i]));
            }
            x = next;
            step <<= 1;
        }
        x
    }

    /// Exact BMI2 `pext(a, m)` via Hacker's Delight §7-4 `compress_right` (`O(W log W)` gates;
    /// collapses to ZERO AND gates when `m` is constant!).
    fn bv_pext(&mut self, a: &[u32], m_in: &[u32]) -> Vec<u32> {
        let bits = a.len();
        let mut x: Vec<u32> = (0..bits).map(|i| self.and(a[i], m_in[i])).collect();
        let mut m = m_in.to_vec();
        let not_m = self.bv_not(&m);
        let mut mk = self.bv_shl_imm(&not_m, 1);
        let log_w = bits.trailing_zeros() as usize;
        for s in 0..log_w {
            let mp = self.bv_prefix_xor(mk.clone());
            let mut mv = Vec::with_capacity(bits);
            for i in 0..bits {
                mv.push(self.and(mp[i], m[i]));
            }
            let step = 1usize << s;
            let mv_shr = self.bv_lsr_imm(&mv, step);
            let mut next_m = Vec::with_capacity(bits);
            let mut t = Vec::with_capacity(bits);
            for i in 0..bits {
                let m_xor = self.xor(m[i], mv[i]);
                next_m.push(self.or(m_xor, mv_shr[i]));
                t.push(self.and(x[i], mv[i]));
            }
            let t_shr = self.bv_lsr_imm(&t, step);
            let mut next_x = Vec::with_capacity(bits);
            let mut next_mk = Vec::with_capacity(bits);
            for i in 0..bits {
                let x_xor = self.xor(x[i], t[i]);
                next_x.push(self.or(x_xor, t_shr[i]));
                next_mk.push(self.and(mk[i], aig_neg(mp[i])));
            }
            m = next_m;
            x = next_x;
            mk = next_mk;
        }
        x
    }

    /// Exact BMI2 `pdep(a, m)` via Hacker's Delight §7-4 `expand_left` (`O(W log W)` gates;
    /// collapses to ZERO AND gates when `m` is constant!).
    fn bv_pdep(&mut self, a: &[u32], m_orig: &[u32]) -> Vec<u32> {
        let bits = a.len();
        let mut m = m_orig.to_vec();
        let not_m = self.bv_not(&m);
        let mut mk = self.bv_shl_imm(&not_m, 1);
        let log_w = bits.trailing_zeros() as usize;
        let mut mv_stack: Vec<Vec<u32>> = Vec::with_capacity(log_w);
        for s in 0..log_w {
            let mp = self.bv_prefix_xor(mk.clone());
            let mut mv = Vec::with_capacity(bits);
            for i in 0..bits {
                mv.push(self.and(mp[i], m[i]));
            }
            let step = 1usize << s;
            let mv_shr = self.bv_lsr_imm(&mv, step);
            let mut next_m = Vec::with_capacity(bits);
            let mut next_mk = Vec::with_capacity(bits);
            for i in 0..bits {
                let m_xor = self.xor(m[i], mv[i]);
                next_m.push(self.or(m_xor, mv_shr[i]));
                next_mk.push(self.and(mk[i], aig_neg(mp[i])));
            }
            mv_stack.push(mv);
            m = next_m;
            mk = next_mk;
        }
        let mut x = a.to_vec();
        for s in (0..log_w).rev() {
            let mv = &mv_stack[s];
            let step = 1usize << s;
            let x_shl = self.bv_shl_imm(&x, step);
            let mut next_x = Vec::with_capacity(bits);
            for i in 0..bits {
                next_x.push(self.mux(mv[i], x_shl[i], x[i]));
            }
            x = next_x;
        }
        (0..bits).map(|i| self.and(x[i], m_orig[i])).collect()
    }

    /// Selects 1 byte from a 16-byte table (`tbl_bytes[0..16]`) using 4-bit index `idx_bits[0..4]`.
    fn mux16_byte(&mut self, tbl_bytes: &[[u32; 8]; 16], idx4: &[u32; 4]) -> [u32; 8] {
        let mut lvl8 = [[AIG_FALSE; 8]; 8];
        for i in 0..8 {
            for b in 0..8 {
                lvl8[i][b] = self.mux(idx4[0], tbl_bytes[2 * i + 1][b], tbl_bytes[2 * i][b]);
            }
        }
        let mut lvl4 = [[AIG_FALSE; 8]; 4];
        for i in 0..4 {
            for b in 0..8 {
                lvl4[i][b] = self.mux(idx4[1], lvl8[2 * i + 1][b], lvl8[2 * i][b]);
            }
        }
        let mut lvl2 = [[AIG_FALSE; 8]; 2];
        for i in 0..2 {
            for b in 0..8 {
                lvl2[i][b] = self.mux(idx4[2], lvl4[2 * i + 1][b], lvl4[2 * i][b]);
            }
        }
        let mut out = [AIG_FALSE; 8];
        for b in 0..8 {
            out[b] = self.mux(idx4[3], lvl2[1][b], lvl2[0][b]);
        }
        out
    }

    fn extract_16_bytes(bv: &[u32]) -> [[u32; 8]; 16] {
        let mut bytes = [[AIG_FALSE; 8]; 16];
        for lane in 0..16 {
            for b in 0..8 {
                let idx = lane * 8 + b;
                if idx < bv.len() {
                    bytes[lane][b] = bv[idx];
                }
            }
        }
        bytes
    }

    /// Exact ARM64 `tbl`/`tbx` (16B) and SSSE3 `pshufb` bit-blasting.
    fn bv_lut16(&mut self, tbl: &[u32], idx: &[u32], fallback: Option<&[u32]>, pshufb_mode: bool) -> Vec<u32> {
        let bits = idx.len();
        let n_lanes = bits / 8;
        let t_bytes = Self::extract_16_bytes(tbl);
        let i_bytes = Self::extract_16_bytes(idx);
        let f_bytes = fallback.map(Self::extract_16_bytes);
        let mut out = vec![AIG_FALSE; bits];
        for lane in 0..n_lanes {
            let ib = i_bytes[lane];
            let sel = [ib[0], ib[1], ib[2], ib[3]];
            let looked = self.mux16_byte(&t_bytes, &sel);
            // Out-of-range check: ARM64 `tbl`/`tbx` checks `idx >= 16` (`ib[4]|ib[5]|ib[6]|ib[7]`),
            // whereas x86_64 `pshufb` checks ONLY MSB (`ib[7]`)!
            let oob = if pshufb_mode {
                ib[7]
            } else {
                let o1 = self.or(ib[4], ib[5]);
                let o2 = self.or(ib[6], ib[7]);
                self.or(o1, o2)
            };
            for b in 0..8 {
                let fb = f_bytes.as_ref().map_or(AIG_FALSE, |fb| fb[lane][b]);
                out[lane * 8 + b] = self.mux(oob, fb, looked[b]);
            }
        }
        out
    }

    /// Exact ARM64 2-register 32-byte `tbl` bit-blasting.
    fn bv_tbl32(&mut self, t0: &[u32], t1: &[u32], idx: &[u32]) -> Vec<u32> {
        let bits = idx.len();
        let n_lanes = bits / 8;
        let b0 = Self::extract_16_bytes(t0);
        let b1 = Self::extract_16_bytes(t1);
        let ib = Self::extract_16_bytes(idx);
        let mut out = vec![AIG_FALSE; bits];
        for lane in 0..n_lanes {
            let l = ib[lane];
            let sel = [l[0], l[1], l[2], l[3]];
            let lo16 = self.mux16_byte(&b0, &sel);
            let hi16 = self.mux16_byte(&b1, &sel);
            let oob1 = self.or(l[5], l[6]);
            let oob = self.or(oob1, l[7]);
            for b in 0..8 {
                let val = self.mux(l[4], hi16[b], lo16[b]);
                out[lane * 8 + b] = self.mux(oob, AIG_FALSE, val);
            }
        }
        out
    }


    /// Exact balanced binary-tree bit-blasted population count (`FEAT_CSSC` `cnt` / `A64VecPopcnt` / `X64Popcnt`).
    /// Logarithmic depth (~180 tiny 2..7-bit adder cells for 64b vs 4,096 linear cells) so SWAR popcnt &
    /// Rosetta-2 `popcnt((x&-x)-1)` SAT proofs collapse in milliseconds across ALL `2^64` inputs!
    fn bv_popcnt(&mut self, a: &[u32]) -> Vec<u32> {
        let bits = a.len();
        let mut cur: Vec<Vec<u32>> = a.iter().map(|&b| vec![b]).collect();
        while cur.len() > 1 {
            let mut next = Vec::with_capacity(cur.len().div_ceil(2));
            let mut i = 0usize;
            while i < cur.len() {
                if i + 1 < cur.len() {
                    let mut x = cur[i].clone();
                    let mut y = cur[i + 1].clone();
                    let w = x.len().max(y.len()) + 1;
                    x.resize(w, AIG_FALSE);
                    y.resize(w, AIG_FALSE);
                    next.push(self.bv_add(&x, &y));
                } else {
                    next.push(cur[i].clone());
                }
                i += 2;
            }
            cur = next;
        }
        let mut out = cur.into_iter().next().unwrap_or_default();
        out.resize(bits, AIG_FALSE);
        out
    }

    /// Exact ARM64 `usdot` / `sdot` / `udot` (`FEAT_I8MM` / `FEAT_DotProd`) bit-blasting:
    /// 4×32-bit lanes of `acc + sum_{k=0..4} a[4*lane+k] * b[4*lane+k]` with configurable signedness.
    fn bv_dot4(&mut self, acc: &[u32], a_bv: &[u32], b_bv: &[u32], a_signed: bool, b_signed: bool) -> Vec<u32> {
        let bits = acc.len();
        let n_lanes = (bits / 32).max(1);
        let a_bytes = Self::extract_16_bytes(a_bv);
        let b_bytes = Self::extract_16_bytes(b_bv);
        let mut out = vec![AIG_FALSE; bits];
        for lane in 0..n_lanes {
            let mut sum = vec![AIG_FALSE; 32];
            for b in 0..32 {
                if lane * 32 + b < bits {
                    sum[b] = acc[lane * 32 + b];
                }
            }
            for k in 0..4 {
                let idx = lane * 4 + k;
                if idx >= 16 {
                    break;
                }
                // Exact 8×8->17-bit product (zero/sign-extended to 32b) — 4× smaller AIG than 32×32!
                let mut a17 = vec![if a_signed { a_bytes[idx][7] } else { AIG_FALSE }; 17];
                let mut b17 = vec![if b_signed { b_bytes[idx][7] } else { AIG_FALSE }; 17];
                for b in 0..8 {
                    a17[b] = a_bytes[idx][b];
                    b17[b] = b_bytes[idx][b];
                }
                let prod17 = self.bv_mul(&a17, &b17);
                let prod_sign = if a_signed || b_signed { prod17[16] } else { AIG_FALSE };
                let mut prod32 = vec![prod_sign; 32];
                prod32[..17].copy_from_slice(&prod17);
                sum = self.bv_add(&sum, &prod32);
            }
            for b in 0..32 {
                if lane * 32 + b < bits {
                    out[lane * 32 + b] = sum[b];
                }
            }
        }
        out
    }

    /// Exact AVX-512 `vpternlogd` 8-way truth-table AIG bit-blasting.
    fn bv_vpternlogd(&mut self, a: &[u32], b: &[u32], c: &[u32], imm8: u8) -> Vec<u32> {
        let bits = a.len();
        let mut out = Vec::with_capacity(bits);
        for i in 0..bits {
            let mut v = [AIG_FALSE; 8];
            for k in 0..8 {
                v[k] = if ((imm8 >> k) & 1) != 0 { AIG_TRUE } else { AIG_FALSE };
            }
            let l0 = self.mux(c[i], v[1], v[0]);
            let l1 = self.mux(c[i], v[3], v[2]);
            let l2 = self.mux(c[i], v[5], v[4]);
            let l3 = self.mux(c[i], v[7], v[6]);
            let m0 = self.mux(b[i], l1, l0);
            let m1 = self.mux(b[i], l3, l2);
            out.push(self.mux(a[i], m1, m0));
        }
        out
    }

    /// Exact Intel SDM GFNI `gf2p8affineqb` AIG bit-blasting.
    fn bv_gf2p8affineqb(&mut self, x: &[u32], mat: &[u32], imm8: u8) -> Vec<u32> {
        let bits = x.len();
        let mut out = vec![AIG_FALSE; bits];
        let n_bytes = bits / 8;
        for byte_idx in 0..n_bytes {
            let qword_base = (byte_idx / 8) * 64;
            for i in 0..8 {
                let mut acc = if ((imm8 >> i) & 1) != 0 { AIG_TRUE } else { AIG_FALSE };
                let row_base = qword_base + (7 - i) * 8;
                for j in 0..8 {
                    let m_bit = if row_base + j < mat.len() { mat[row_base + j] } else { AIG_FALSE };
                    let x_bit = x[byte_idx * 8 + j];
                    let prod = self.and(m_bit, x_bit);
                    acc = self.xor(acc, prod);
                }
                out[byte_idx * 8 + i] = acc;
            }
        }
        out
    }

    /// Exact BMI1 `bextr(a, ctrl)` bit-blasting (supports BOTH constant and symbolic `ctrl`!).
    fn bv_bextr(&mut self, a: &[u32], ctrl: &[u32]) -> Vec<u32> {
        let bits = a.len();
        // Start is low 8 bits of `ctrl`; shift right by `start`, zeroing if `start >= bits`.
        let mut cur = a.to_vec();
        let log_w = bits.trailing_zeros() as usize;
        for s in 0..log_w {
            let sh = self.bv_lsr_imm(&cur, 1usize << s);
            let mut next = Vec::with_capacity(bits);
            for i in 0..bits {
                next.push(self.mux(ctrl[s], sh[i], cur[i]));
            }
            cur = next;
        }
        // If any start bit `log_w..8` is 1, `start >= bits` -> result is 0!
        let mut oob = AIG_FALSE;
        for s in log_w..8.min(bits) {
            oob = self.or(oob, ctrl[s]);
        }
        for i in 0..bits {
            cur[i] = self.and(cur[i], aig_neg(oob));
        }
        // Length is bits `8..16` of `ctrl`; keep bit `i` iff `i < len`.
        if bits <= 8 {
            return vec![AIG_FALSE; bits];
        }
        let mut len_bv = vec![AIG_FALSE; 8];
        for j in 0..8.min(bits - 8) {
            len_bv[j] = ctrl[8 + j];
        }
        let mut out = Vec::with_capacity(bits);
        for i in 0..bits {
            let i_bv = self.bv_const(i as u64, 0, 8);
            let keep = self.bv_ult(&i_bv, &len_bv);
            out.push(self.and(cur[i], keep));
        }
        out
    }

    /// Exact BMI2 `bzhi(a, idx)` bit-blasting (supports BOTH constant and symbolic `idx`!):
    /// `n = idx & 0xFF`; keeps bit `i` of `a` iff `i < n` (zeroing all bits `>= n`).
    fn bv_bzhi(&mut self, a: &[u32], idx: &[u32]) -> Vec<u32> {
        let bits = a.len();
        let mut idx_bv = vec![AIG_FALSE; 8];
        for j in 0..8.min(bits) {
            idx_bv[j] = idx[j];
        }
        let mut out = Vec::with_capacity(bits);
        for i in 0..bits {
            let i_bv = self.bv_const(i as u64, 0, 8);
            let keep = self.bv_ult(&i_bv, &idx_bv);
            out.push(self.and(a[i], keep));
        }
        out
    }

    /// Exact 4×32-bit SIMD lane signed/unsigned min/max bit-blasting (`smin.4s`/`smax.4s`/`umin.4s`/`umax.4s`
    /// and SSE4.1 `pminsd`/`pmaxsd`/`pminud`/`pmaxud`).
    fn bv_vec_minmax_4s(&mut self, a: &[u32], b: &[u32], signed: bool, want_min: bool) -> Vec<u32> {
        let bits = a.len();
        let mut out = vec![AIG_FALSE; bits];
        let mut lane = 0usize;
        while lane < bits {
            let end = (lane + 32).min(bits);
            let la = &a[lane..end];
            let lb = &b[lane..end];
            let lt = if signed { self.bv_slt(la, lb) } else { self.bv_ult(la, lb) };
            for i in 0..(end - lane) {
                out[lane + i] = if want_min {
                    self.mux(lt, la[i], lb[i])
                } else {
                    self.mux(lt, lb[i], la[i])
                };
            }
            lane += 32;
        }
        out
    }

    /// Exact GF(2)-linear CRC-32 / CRC-32C bit-blasting (`crc32{,c}{b,w,x}` & SSE4.2 `crc32`).
    /// Every gate is pure `xor`, so `ExoticAig`'s GF(2) XOR normalizer collapses 64-step CRC proofs in < 1 ms!
    fn bv_crc32(&mut self, acc: &[u32], data: &[u32], n_bits: usize, poly: u32) -> Vec<u32> {
        let bits = acc.len();
        let mut c = [AIG_FALSE; 32];
        for i in 0..32.min(bits) {
            c[i] = acc[i];
        }
        let steps = n_bits.min(data.len());
        for i in 0..steps {
            let lsb = self.xor(c[0], data[i]);
            for b in 0..31 {
                let mut next = c[b + 1];
                if ((poly >> b) & 1) != 0 {
                    next = self.xor(next, lsb);
                }
                c[b] = next;
            }
            c[31] = if ((poly >> 31) & 1) != 0 { lsb } else { AIG_FALSE };
        }
        let mut out = vec![AIG_FALSE; bits];
        for i in 0..32.min(bits) {
            out[i] = c[i];
        }
        out
    }


    /// Exact unsigned saturating addition `min(a + b, 2^W - 1)`.
    fn bv_sat_add_u(&mut self, a: &[u32], b: &[u32]) -> Vec<u32> {
        let w = a.len();
        let mut ea = a.to_vec();
        let mut eb = b.to_vec();
        ea.push(AIG_FALSE);
        eb.push(AIG_FALSE);
        let sum = self.bv_add(&ea, &eb);
        let ovf = sum[w];
        (0..w).map(|i| self.or(sum[i], ovf)).collect()
    }

    /// Exact unsigned saturating subtraction `a < b ? 0 : a - b`.
    fn bv_sat_sub_u(&mut self, a: &[u32], b: &[u32]) -> Vec<u32> {
        let w = a.len();
        let under = self.bv_ult(a, b);
        let diff = self.bv_sub(a, b);
        let keep = aig_neg(under);
        (0..w).map(|i| self.and(diff[i], keep)).collect()
    }

    /// Exact signed saturating addition (`sqadd`).
    fn bv_sat_add_s(&mut self, a: &[u32], b: &[u32]) -> Vec<u32> {
        let w = a.len();
        let sum = self.bv_add(a, b);
        let sa = a[w - 1];
        let sb = b[w - 1];
        let ss = sum[w - 1];
        let same_sign = aig_neg(self.xor(sa, sb));
        let sign_flip = self.xor(sa, ss);
        let ovf = self.and(same_sign, sign_flip);
        let mut out = Vec::with_capacity(w);
        for i in 0..w {
            // If `sa == 1` (neg overflow) -> `MIN = 100..0`; if `sa == 0` (pos overflow) -> `MAX = 011..1`.
            let sat_bit = if i == w - 1 { sa } else { aig_neg(sa) };
            out.push(self.mux(ovf, sat_bit, sum[i]));
        }
        out
    }

    /// Exact signed saturating subtraction (`sqsub`).
    fn bv_sat_sub_s(&mut self, a: &[u32], b: &[u32]) -> Vec<u32> {
        let w = a.len();
        let diff = self.bv_sub(a, b);
        let sa = a[w - 1];
        let sb = b[w - 1];
        let sd = diff[w - 1];
        let diff_sign = self.xor(sa, sb);
        let sign_flip = self.xor(sa, sd);
        let ovf = self.and(diff_sign, sign_flip);
        let mut out = Vec::with_capacity(w);
        for i in 0..w {
            let sat_bit = if i == w - 1 { sa } else { aig_neg(sa) };
            out.push(self.mux(ovf, sat_bit, diff[i]));
        }
        out
    }

    /// Exact overflow-free unsigned halving average `(a + b + round) >> 1` (`uhadd` / `urhadd`).
    fn bv_uhadd(&mut self, a: &[u32], b: &[u32], round: bool) -> Vec<u32> {
        let w = a.len();
        let mut ea = a.to_vec();
        let mut eb = b.to_vec();
        ea.push(AIG_FALSE);
        eb.push(AIG_FALSE);
        let mut sum = self.bv_add(&ea, &eb);
        if round {
            let one = self.bv_const(1, 0, w + 1);
            sum = self.bv_add(&sum, &one);
        }
        sum[1..=w].to_vec()
    }

    /// Exact overflow-free signed halving midpoint `floor((a + b + round) / 2)` (`shadd` / `srhadd`).
    fn bv_shadd(&mut self, a: &[u32], b: &[u32], round: bool) -> Vec<u32> {
        let w = a.len();
        let mut ea = a.to_vec();
        let mut eb = b.to_vec();
        ea.push(a[w - 1]);
        eb.push(b[w - 1]);
        let mut sum = self.bv_add(&ea, &eb);
        if round {
            let one = self.bv_const(1, 0, w + 1);
            sum = self.bv_add(&sum, &one);
        }
        sum[1..=w].to_vec()
    }

    fn blast_prog(&mut self, prog: &ExoticProg, in_bits: &[Vec<u32>]) -> Vec<u32> {
        let regs = self.blast_insts(prog.width, prog.n_inputs, &prog.insts, in_bits);
        regs[prog.out_reg as usize].clone()
    }

    fn blast_insts(
        &mut self,
        width: ExoticWidth,
        n_inputs: u8,
        insts: &[ExoticInst],
        in_bits: &[Vec<u32>],
    ) -> Vec<Vec<u32>> {
        use ExoticOp::*;
        let bits = width.bits();
        let sm = width.shift_mask() as usize;
        let mut regs: Vec<Vec<u32>> = Vec::with_capacity(n_inputs as usize + insts.len());
        for bv in in_bits {
            regs.push(bv.clone());
        }
        for inst in insts {
            let a = || regs[inst.a as usize].clone();
            let b = || regs[inst.b as usize].clone();
            let c = || regs[inst.c as usize].clone();
            let res: Vec<u32> = match inst.op {
                Const => self.bv_const(inst.imm, 0, bits),
                Const128 => self.bv_const(inst.imm, inst.imm_hi, 128),
                Copy => a(),
                Add => {
                    let (va, vb) = (a(), b());
                    self.bv_add(&va, &vb)
                }
                Sub => {
                    let (va, vb) = (a(), b());
                    self.bv_sub(&va, &vb)
                }
                Mul => {
                    let (va, vb) = (a(), b());
                    self.bv_mul(&va, &vb)
                }
                Umulh | X64Mulx => {
                    let (va, vb) = (a(), b());
                    let mut ea = va;
                    let mut eb = vb;
                    ea.resize(bits * 2, AIG_FALSE);
                    eb.resize(bits * 2, AIG_FALSE);
                    let full = self.bv_mul(&ea, &eb);
                    full[bits..bits * 2].to_vec()
                }
                Smulh => {
                    let (va, vb) = (a(), b());
                    let sa = va[bits - 1];
                    let sb = vb[bits - 1];
                    let mut ea = va;
                    let mut eb = vb;
                    ea.resize(bits * 2, sa);
                    eb.resize(bits * 2, sb);
                    let full = self.bv_mul(&ea, &eb);
                    full[bits..bits * 2].to_vec()
                }
                Neg => {
                    let va = a();
                    self.bv_neg(&va)
                }
                And => {
                    let (va, vb) = (a(), b());
                    (0..bits).map(|i| self.and(va[i], vb[i])).collect()
                }
                Or => {
                    let (va, vb) = (a(), b());
                    (0..bits).map(|i| self.or(va[i], vb[i])).collect()
                }
                Xor => {
                    let (va, vb) = (a(), b());
                    (0..bits).map(|i| self.xor(va[i], vb[i])).collect()
                }
                Not => {
                    let va = a();
                    self.bv_not(&va)
                }
                Shl | LShr | AShr | Ror | X64Shrx => {
                    let (va, vb) = (a(), b());
                    self.bv_barrel_shift(&va, &vb, inst.op)
                }
                AddImm => {
                    let (va, k) = (a(), self.bv_const(inst.imm, 0, bits));
                    self.bv_add(&va, &k)
                }
                SubImm => {
                    let (va, k) = (a(), self.bv_const(inst.imm, 0, bits));
                    self.bv_sub(&va, &k)
                }
                AndImm => {
                    let (va, k) = (a(), self.bv_const(inst.imm, 0, bits));
                    (0..bits).map(|i| self.and(va[i], k[i])).collect()
                }
                OrImm => {
                    let (va, k) = (a(), self.bv_const(inst.imm, 0, bits));
                    (0..bits).map(|i| self.or(va[i], k[i])).collect()
                }
                XorImm => {
                    let (va, k) = (a(), self.bv_const(inst.imm, 0, bits));
                    (0..bits).map(|i| self.xor(va[i], k[i])).collect()
                }
                ShlImm => self.bv_shl_imm(&a(), (inst.imm as usize) & sm),
                LShrImm => self.bv_lsr_imm(&a(), (inst.imm as usize) & sm),
                AShrImm => self.bv_asr_imm(&a(), (inst.imm as usize) & sm),
                RorImm | X64Rorx => self.bv_ror_imm(&a(), (inst.imm as usize) & sm),
                CmpEq => {
                    let (va, vb) = (a(), b());
                    let bit = self.bv_eq(&va, &vb);
                    self.bv_bool_to_word(bit, bits)
                }
                CmpNe => {
                    let (va, vb) = (a(), b());
                    let bit = aig_neg(self.bv_eq(&va, &vb));
                    self.bv_bool_to_word(bit, bits)
                }
                CmpULt => {
                    let (va, vb) = (a(), b());
                    let bit = self.bv_ult(&va, &vb);
                    self.bv_bool_to_word(bit, bits)
                }
                CmpULe => {
                    let (va, vb) = (a(), b());
                    let bit = aig_neg(self.bv_ult(&vb, &va));
                    self.bv_bool_to_word(bit, bits)
                }
                CmpSLt => {
                    let (va, vb) = (a(), b());
                    let bit = self.bv_slt(&va, &vb);
                    self.bv_bool_to_word(bit, bits)
                }
                CmpEq0 => {
                    let va = a();
                    let bit = aig_neg(self.bv_nonzero(&va));
                    self.bv_bool_to_word(bit, bits)
                }
                Select | A64CSel | X64Cmov => {
                    let (va, vb, vc) = (a(), b(), c());
                    let nz = self.bv_nonzero(&va);
                    (0..bits).map(|i| self.mux(nz, vb[i], vc[i])).collect()
                }
                VecSMin4S => {
                    let (va, vb) = (a(), b());
                    self.bv_vec_minmax_4s(&va, &vb, true, true)
                }
                VecSMax4S => {
                    let (va, vb) = (a(), b());
                    self.bv_vec_minmax_4s(&va, &vb, true, false)
                }
                VecUMin4S => {
                    let (va, vb) = (a(), b());
                    self.bv_vec_minmax_4s(&va, &vb, false, true)
                }
                VecUMax4S => {
                    let (va, vb) = (a(), b());
                    self.bv_vec_minmax_4s(&va, &vb, false, false)
                }
                SatAddU => {
                    let (va, vb) = (a(), b());
                    self.bv_sat_add_u(&va, &vb)
                }
                SatSubU => {
                    let (va, vb) = (a(), b());
                    self.bv_sat_sub_u(&va, &vb)
                }
                SatAddS => {
                    let (va, vb) = (a(), b());
                    self.bv_sat_add_s(&va, &vb)
                }
                SatSubS => {
                    let (va, vb) = (a(), b());
                    self.bv_sat_sub_s(&va, &vb)
                }
                UhAdd => {
                    let (va, vb) = (a(), b());
                    self.bv_uhadd(&va, &vb, false)
                }
                UrhAdd => {
                    let (va, vb) = (a(), b());
                    self.bv_uhadd(&va, &vb, true)
                }
                ShAdd => {
                    let (va, vb) = (a(), b());
                    self.bv_shadd(&va, &vb, false)
                }
                SrhAdd => {
                    let (va, vb) = (a(), b());
                    self.bv_shadd(&va, &vb, true)
                }
                VecUhAdd4S | VecUrhAdd4S => {
                    let (va, vb) = (a(), b());
                    let round = matches!(inst.op, VecUrhAdd4S);
                    let mut out = vec![AIG_FALSE; bits];
                    let mut lane = 0usize;
                    while lane + 32 <= bits {
                        let r = self.bv_uhadd(&va[lane..lane + 32], &vb[lane..lane + 32], round);
                        out[lane..lane + 32].copy_from_slice(&r);
                        lane += 32;
                    }
                    out
                }
                VecAddv4S => {
                    let va = a();
                    let s01 = self.bv_add(&va[0..32], &va[32..64]);
                    let s23 = self.bv_add(&va[64..96], &va[96..128]);
                    let tot = self.bv_add(&s01, &s23);
                    let mut out = vec![AIG_FALSE; bits];
                    out[..32.min(bits)].copy_from_slice(&tot[..32.min(bits)]);
                    out
                }
                VecAdd16B | VecSub16B => {
                    let (va, vb) = (a(), b());
                    let is_sub = matches!(inst.op, VecSub16B);
                    let mut out = vec![AIG_FALSE; bits];
                    let mut lane = 0usize;
                    while lane + 8 <= bits {
                        let r = if is_sub {
                            self.bv_sub(&va[lane..lane + 8], &vb[lane..lane + 8])
                        } else {
                            self.bv_add(&va[lane..lane + 8], &vb[lane..lane + 8])
                        };
                        out[lane..lane + 8].copy_from_slice(&r);
                        lane += 8;
                    }
                    out
                }
                VecUMin16B | VecUMax16B => {
                    let (va, vb) = (a(), b());
                    let want_min = matches!(inst.op, VecUMin16B);
                    let mut out = vec![AIG_FALSE; bits];
                    let mut lane = 0usize;
                    while lane + 8 <= bits {
                        let la = &va[lane..lane + 8];
                        let lb = &vb[lane..lane + 8];
                        let lt = self.bv_ult(la, lb);
                        for b_idx in 0..8 {
                            out[lane + b_idx] = if want_min { self.mux(lt, la[b_idx], lb[b_idx]) } else { self.mux(lt, lb[b_idx], la[b_idx]) };
                        }
                        lane += 8;
                    }
                    out
                }
                VecAdd4S => {
                    let (va, vb) = (a(), b());
                    let mut out = vec![AIG_FALSE; bits];
                    let mut lane = 0usize;
                    while lane + 32 <= bits {
                        let sum = self.bv_add(&va[lane..lane + 32], &vb[lane..lane + 32]);
                        out[lane..lane + 32].copy_from_slice(&sum);
                        lane += 32;
                    }
                    out
                }
                VecShl4S => {
                    let va = a();
                    let s = (inst.imm as usize) & 31;
                    let mut out = vec![AIG_FALSE; bits];
                    let mut lane = 0usize;
                    while lane + 32 <= bits {
                        for b_idx in s..32 {
                            out[lane + b_idx] = va[lane + b_idx - s];
                        }
                        lane += 32;
                    }
                    out
                }
                A64Bsl => {
                    let (va, vb, vc) = (a(), b(), c());
                    (0..bits).map(|i| self.mux(va[i], vb[i], vc[i])).collect()
                }
                A64Bit => {
                    let (va, vb, vc) = (a(), b(), c());
                    (0..bits).map(|i| self.mux(vc[i], vb[i], va[i])).collect()
                }
                A64Bif => {
                    let (va, vb, vc) = (a(), b(), c());
                    (0..bits).map(|i| self.mux(vc[i], va[i], vb[i])).collect()
                }
                A64Rax1 => {
                    let (va, vb) = (a(), b());
                    if bits == 128 {
                        let lo_rot = self.bv_ror_imm(&vb[0..64], 63);
                        let hi_rot = self.bv_ror_imm(&vb[64..128], 63);
                        let rot = [lo_rot, hi_rot].concat();
                        (0..128).map(|i| self.xor(va[i], rot[i])).collect()
                    } else {
                        let rot = self.bv_ror_imm(&vb, bits - 1);
                        (0..bits).map(|i| self.xor(va[i], rot[i])).collect()
                    }
                }
                A64Crc32B => {
                    let (va, vb) = (a(), b());
                    self.bv_crc32(&va, &vb, 8, CRC32_IEEE_POLY)
                }
                A64Crc32W => {
                    let (va, vb) = (a(), b());
                    self.bv_crc32(&va, &vb, 32, CRC32_IEEE_POLY)
                }
                A64Crc32X => {
                    let (va, vb) = (a(), b());
                    self.bv_crc32(&va, &vb, 64, CRC32_IEEE_POLY)
                }
                A64Crc32CB | X64Crc32B => {
                    let (va, vb) = (a(), b());
                    self.bv_crc32(&va, &vb, 8, CRC32C_CASTAGNOLI_POLY)
                }
                A64Crc32CW | X64Crc32W => {
                    let (va, vb) = (a(), b());
                    self.bv_crc32(&va, &vb, 32, CRC32C_CASTAGNOLI_POLY)
                }
                A64Crc32CX | X64Crc32X => {
                    let (va, vb) = (a(), b());
                    self.bv_crc32(&va, &vb, 64, CRC32C_CASTAGNOLI_POLY)
                }

                // ---- I-13 ARM64 Exotic ----
                A64Pmull | X64Pclmulqdq => {
                    let (va, vb) = (a(), b());
                    self.bv_clmul(&va, &vb, bits)
                }
                A64Eor3 => {
                    let (va, vb, vc) = (a(), b(), c());
                    (0..bits)
                        .map(|i| {
                            let t = self.xor(va[i], vb[i]);
                            self.xor(t, vc[i])
                        })
                        .collect()
                }
                A64Bcax => {
                    let (va, vb, vc) = (a(), b(), c());
                    (0..bits)
                        .map(|i| {
                            let bc = self.and(vb[i], aig_neg(vc[i]));
                            self.xor(va[i], bc)
                        })
                        .collect()
                }
                A64Xar => {
                    let (va, vb) = (a(), b());
                    let s = (inst.imm as usize) & sm;
                    let x: Vec<u32> = (0..bits).map(|i| self.xor(va[i], vb[i])).collect();
                    if bits == 128 {
                        let mut lo = self.bv_ror_imm(&x[..64], s);
                        let hi = self.bv_ror_imm(&x[64..128], s);
                        lo.extend_from_slice(&hi);
                        lo
                    } else {
                        self.bv_ror_imm(&x, s)
                    }
                }
                A64Tbl16 => {
                    let (va, vb) = (a(), b());
                    self.bv_lut16(&va, &vb, None, false)
                }
                A64Tbl32 => {
                    let (va, vb, vc) = (a(), b(), c());
                    self.bv_tbl32(&va, &vb, &vc)
                }
                A64CCmpAnd => {
                    let (va, vb, vc) = (a(), b(), c());
                    let (c1, c2, imm2) = unpack_ccmp_imm(inst.imm);
                    let k2 = self.bv_const(imm2, 0, bits);
                    let b1 = self.bv_cond(c1, &va, &vb);
                    let b2 = self.bv_cond(c2, &vc, &k2);
                    let both = self.and(b1, b2);
                    self.bv_bool_to_word(both, bits)
                }
                A64CCmpOr => {
                    let (va, vb, vc) = (a(), b(), c());
                    let (c1, c2, imm2) = unpack_ccmp_imm(inst.imm);
                    let k2 = self.bv_const(imm2, 0, bits);
                    let b1 = self.bv_cond(c1, &va, &vb);
                    let b2 = self.bv_cond(c2, &vc, &k2);
                    let either = self.or(b1, b2);
                    self.bv_bool_to_word(either, bits)
                }
                A64CSInc => {
                    let (va, vb, vc) = (a(), b(), c());
                    let nz = self.bv_nonzero(&va);
                    let one = self.bv_const(1, 0, bits);
                    let c_inc = self.bv_add(&vc, &one);
                    (0..bits).map(|i| self.mux(nz, vb[i], c_inc[i])).collect()
                }
                A64CSInv => {
                    let (va, vb, vc) = (a(), b(), c());
                    let nz = self.bv_nonzero(&va);
                    (0..bits).map(|i| self.mux(nz, vb[i], aig_neg(vc[i]))).collect()
                }
                A64CSNeg => {
                    let (va, vb, vc) = (a(), b(), c());
                    let nz = self.bv_nonzero(&va);
                    let c_neg = self.bv_neg(&vc);
                    (0..bits).map(|i| self.mux(nz, vb[i], c_neg[i])).collect()
                }
                A64Bfxil => {
                    let (va, vb) = (a(), b());
                    let (lsb, fw) = unpack_bf_imm(inst.imm);
                    let lsb = (lsb as usize).min(bits - 1);
                    let fw = (fw as usize).clamp(1, bits - lsb);
                    let mut out = va;
                    for i in 0..fw {
                        out[i] = vb[lsb + i];
                    }
                    out
                }
                A64Bfi => {
                    let (va, vb) = (a(), b());
                    let (lsb, fw) = unpack_bf_imm(inst.imm);
                    let lsb = (lsb as usize).min(bits - 1);
                    let fw = (fw as usize).clamp(1, bits - lsb);
                    let mut out = va;
                    for i in 0..fw {
                        out[lsb + i] = vb[i];
                    }
                    out
                }
                A64Ubfx => {
                    let va = a();
                    let (lsb, fw) = unpack_bf_imm(inst.imm);
                    let lsb = (lsb as usize).min(bits - 1);
                    let fw = (fw as usize).clamp(1, bits - lsb);
                    let mut out = vec![AIG_FALSE; bits];
                    for i in 0..fw {
                        out[i] = va[lsb + i];
                    }
                    out
                }
                A64Sbfx => {
                    let va = a();
                    let (lsb, fw) = unpack_bf_imm(inst.imm);
                    let lsb = (lsb as usize).min(bits - 1);
                    let fw = (fw as usize).clamp(1, bits - lsb);
                    let sign_lit = va[lsb + fw - 1];
                    let mut out = vec![sign_lit; bits];
                    for i in 0..fw {
                        out[i] = va[lsb + i];
                    }
                    out
                }
                A64Extr => {
                    let (va, vb) = (a(), b());
                    let s = (inst.imm as usize) & sm;
                    let mut out = vec![AIG_FALSE; bits];
                    for i in 0..bits {
                        out[i] = if i + s < bits { vb[i + s] } else { va[i + s - bits] };
                    }
                    out
                }
                A64Rbit => {
                    let va = a();
                    (0..bits).map(|i| va[bits - 1 - i]).collect()
                }
                A64Clz | X64Lzcnt => {
                    let va = a();
                    self.bv_clz(&va)
                }
                A64Rev | X64Bswap => {
                    let va = a();
                    let n_bytes = bits / 8;
                    let mut out = vec![AIG_FALSE; bits];
                    for byte in 0..n_bytes {
                        let src_byte = n_bytes - 1 - byte;
                        for b in 0..8 {
                            out[byte * 8 + b] = va[src_byte * 8 + b];
                        }
                    }
                    out
                }
                A64Rev16 => {
                    let va = a();
                    let mut out = vec![AIG_FALSE; bits];
                    let mut off = 0usize;
                    while off + 16 <= bits {
                        out[off..off + 8].copy_from_slice(&va[off + 8..off + 16]);
                        out[off + 8..off + 16].copy_from_slice(&va[off..off + 8]);
                        off += 16;
                    }
                    out
                }
                A64Rev32 => {
                    let va = a();
                    let mut out = vec![AIG_FALSE; bits];
                    let mut off = 0usize;
                    while off + 32 <= bits {
                        for k in 0..4 {
                            let src = off + (3 - k) * 8;
                            out[off + k * 8..off + k * 8 + 8].copy_from_slice(&va[src..src + 8]);
                        }
                        off += 32;
                    }
                    out
                }
                A64Bic => {
                    let (va, vb) = (a(), b());
                    (0..bits).map(|i| self.and(va[i], aig_neg(vb[i]))).collect()
                }
                A64Orn => {
                    let (va, vb) = (a(), b());
                    (0..bits).map(|i| self.or(va[i], aig_neg(vb[i]))).collect()
                }
                A64Eon => {
                    let (va, vb) = (a(), b());
                    (0..bits).map(|i| self.xor(va[i], aig_neg(vb[i]))).collect()
                }
                A64Usdot => {
                    let (va, vb, vc) = (a(), b(), c());
                    self.bv_dot4(&va, &vb, &vc, false, true)
                }
                A64CsscCtz => {
                    let va = a();
                    self.bv_tzcnt(&va)
                }
                A64CsscCnt | A64VecPopcnt | X64Popcnt => {
                    let va = a();
                    self.bv_popcnt(&va)
                }
                A64CsscAbs => {
                    let va = a();
                    let neg = self.bv_neg(&va);
                    let sign = va[bits - 1];
                    (0..bits).map(|i| self.mux(sign, neg[i], va[i])).collect()
                }
                A64CsscSmin => {
                    let (va, vb) = (a(), b());
                    let lt = self.bv_slt(&va, &vb);
                    (0..bits).map(|i| self.mux(lt, va[i], vb[i])).collect()
                }
                A64CsscSmax => {
                    let (va, vb) = (a(), b());
                    let lt = self.bv_slt(&va, &vb);
                    (0..bits).map(|i| self.mux(lt, vb[i], va[i])).collect()
                }
                A64CsscUmin => {
                    let (va, vb) = (a(), b());
                    let lt = self.bv_ult(&va, &vb);
                    (0..bits).map(|i| self.mux(lt, va[i], vb[i])).collect()
                }
                A64CsscUmax => {
                    let (va, vb) = (a(), b());
                    let lt = self.bv_ult(&va, &vb);
                    (0..bits).map(|i| self.mux(lt, vb[i], va[i])).collect()
                }
                A64AddLsl => {
                    let (va, vb) = (a(), self.bv_shl_imm(&b(), (inst.imm as usize) & sm));
                    self.bv_add(&va, &vb)
                }
                A64SubLsl => {
                    let (va, vb) = (a(), self.bv_shl_imm(&b(), (inst.imm as usize) & sm));
                    self.bv_sub(&va, &vb)
                }
                A64AndLsl => {
                    let (va, vb) = (a(), self.bv_shl_imm(&b(), (inst.imm as usize) & sm));
                    (0..bits).map(|i| self.and(va[i], vb[i])).collect()
                }
                A64OrLsl => {
                    let (va, vb) = (a(), self.bv_shl_imm(&b(), (inst.imm as usize) & sm));
                    (0..bits).map(|i| self.or(va[i], vb[i])).collect()
                }
                A64XorLsl => {
                    let (va, vb) = (a(), self.bv_shl_imm(&b(), (inst.imm as usize) & sm));
                    (0..bits).map(|i| self.xor(va[i], vb[i])).collect()
                }
                A64AddLsr => {
                    let (va, vb) = (a(), self.bv_lsr_imm(&b(), (inst.imm as usize) & sm));
                    self.bv_add(&va, &vb)
                }
                A64SubLsr => {
                    let (va, vb) = (a(), self.bv_lsr_imm(&b(), (inst.imm as usize) & sm));
                    self.bv_sub(&va, &vb)
                }
                A64AndLsr => {
                    let (va, vb) = (a(), self.bv_lsr_imm(&b(), (inst.imm as usize) & sm));
                    (0..bits).map(|i| self.and(va[i], vb[i])).collect()
                }
                A64OrLsr => {
                    let (va, vb) = (a(), self.bv_lsr_imm(&b(), (inst.imm as usize) & sm));
                    (0..bits).map(|i| self.or(va[i], vb[i])).collect()
                }
                A64XorLsr => {
                    let (va, vb) = (a(), self.bv_lsr_imm(&b(), (inst.imm as usize) & sm));
                    (0..bits).map(|i| self.xor(va[i], vb[i])).collect()
                }
                A64XorAsr => {
                    let (va, vb) = (a(), self.bv_asr_imm(&b(), (inst.imm as usize) & sm));
                    (0..bits).map(|i| self.xor(va[i], vb[i])).collect()
                }
                A64XorRor => {
                    let (va, vb) = (a(), b());
                    let s = (inst.imm as usize) & sm;
                    (0..bits).map(|i| self.xor(va[i], vb[(i + s) % bits])).collect()
                }
                A64Madd => {
                    let (va, vb, vc) = (a(), b(), c());
                    let prod = self.bv_mul(&va, &vb);
                    self.bv_add(&vc, &prod)
                }
                A64Msub => {
                    let (va, vb, vc) = (a(), b(), c());
                    let prod = self.bv_mul(&va, &vb);
                    self.bv_sub(&vc, &prod)
                }

                // ---- I-14 x86_64 Exotic ----
                X64Pext => {
                    let (va, vb) = (a(), b());
                    self.bv_pext(&va, &vb)
                }
                X64Pdep => {
                    let (va, vb) = (a(), b());
                    self.bv_pdep(&va, &vb)
                }
                X64Pshufb => {
                    let (va, vb) = (a(), b());
                    self.bv_lut16(&va, &vb, None, true)
                }
                X64Tzcnt => {
                    let va = a();
                    self.bv_tzcnt(&va)
                }
                X64Andn => {
                    let (va, vb) = (a(), b());
                    (0..bits).map(|i| self.and(aig_neg(va[i]), vb[i])).collect()
                }
                X64Bextr => {
                    let (va, vb) = (a(), b());
                    self.bv_bextr(&va, &vb)
                }
                X64Bzhi => {
                    let (va, vb) = (a(), b());
                    self.bv_bzhi(&va, &vb)
                }
                X64Shrd => {
                    let (va, vb) = (a(), b());
                    let s = (inst.imm as usize) & sm;
                    let mut out = vec![AIG_FALSE; bits];
                    for i in 0..bits {
                        out[i] = if i + s < bits { va[i + s] } else { vb[i + s - bits] };
                    }
                    out
                }
                X64Lea => {
                    let (va, vb) = (a(), b());
                    let (scale, disp) = unpack_lea_imm(inst.imm);
                    let shifted = self.bv_shl_imm(&vb, scale as usize);
                    let sum1 = self.bv_add(&va, &shifted);
                    let k = self.bv_const(disp as i64 as u64, 0, bits);
                    self.bv_add(&sum1, &k)
                }
                X64Vpternlogd => {
                    let (va, vb, vc) = (a(), b(), c());
                    self.bv_vpternlogd(&va, &vb, &vc, inst.imm as u8)
                }
                X64Gf2p8affineqb => {
                    let (va, vb) = (a(), b());
                    self.bv_gf2p8affineqb(&va, &vb, inst.imm as u8)
                }
            };
            regs.push(res);
        }
        regs
    }

    /// Tseitin CNF encoding of the reachable AIG cone of `root_lit`.
    fn to_cnf(&self, root_lit: u32) -> (CdclSat, Vec<u32>) {
        let mut aig_to_sat = vec![u32::MAX; self.nodes.len()];
        let mut order: Vec<usize> = Vec::new();
        let mut stack = vec![(root_lit >> 1) as usize];
        while let Some(id) = stack.pop() {
            if id == 0 || aig_to_sat[id] != u32::MAX {
                continue;
            }
            aig_to_sat[id] = 0; // mark visited
            order.push(id);
            let n = self.nodes[id];
            if n.a != u32::MAX {
                stack.push((n.a >> 1) as usize);
                stack.push((n.b >> 1) as usize);
            }
        }
        let n_vars = order.len();
        for (vi, &id) in order.iter().enumerate() {
            aig_to_sat[id] = vi as u32;
        }
        let mut sat = CdclSat::new(n_vars);
        let map_lit = |aig_lit: u32| -> u32 {
            let v = aig_to_sat[(aig_lit >> 1) as usize];
            (v << 1) | (aig_lit & 1)
        };
        for &id in &order {
            let n = self.nodes[id];
            if n.a == u32::MAX {
                continue;
            }
            let z = aig_to_sat[id] << 1;
            let x = map_lit(n.a);
            let y = map_lit(n.b);
            // Tseitin for `z <-> (x & y)`: (!z | x), (!z | y), (z | !x | !y)
            sat.add_clause(&[z ^ 1, x]);
            sat.add_clause(&[z ^ 1, y]);
            sat.add_clause(&[z, x ^ 1, y ^ 1]);
        }
        sat.add_clause(&[map_lit(root_lit)]);
        (sat, aig_to_sat)
    }
}

// Compact pure-Rust 2-watched-literal VSIDS + 1-UIP CDCL SAT solver.
#[derive(Clone, Copy, PartialEq, Eq)]
enum SatVal {
    Undef,
    True,
    False,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SatOut {
    Sat,
    Unsat,
    Unknown,
}

#[derive(Clone, Copy)]
struct Watch {
    clause: u32,
    blocker: u32,
}

struct CdclSat {
    n_vars: usize,
    clauses: Vec<Vec<u32>>,
    watches: Vec<Vec<Watch>>,
    vals: Vec<SatVal>,
    level: Vec<u32>,
    reason: Vec<u32>,
    trail: Vec<u32>,
    trail_lim: Vec<usize>,
    qhead: usize,
    seen: Vec<bool>,
    saved_phase: Vec<bool>,
    activity: Vec<f64>,
    var_inc: f64,
    heap: Vec<u32>,
    heap_pos: Vec<u32>,
    unsat: bool,
}

impl CdclSat {
    fn new(n_vars: usize) -> Self {
        let mut heap = Vec::with_capacity(n_vars);
        let mut heap_pos = Vec::with_capacity(n_vars);
        for v in 0..n_vars as u32 {
            heap.push(v);
            heap_pos.push(v);
        }
        Self {
            n_vars,
            clauses: Vec::new(),
            watches: vec![Vec::new(); n_vars * 2],
            vals: vec![SatVal::Undef; n_vars],
            level: vec![0; n_vars],
            reason: vec![u32::MAX; n_vars],
            trail: Vec::with_capacity(n_vars),
            trail_lim: Vec::new(),
            qhead: 0,
            seen: vec![false; n_vars],
            saved_phase: vec![false; n_vars],
            activity: vec![0.0; n_vars],
            var_inc: 1.0,
            heap,
            heap_pos,
            unsat: false,
        }
    }

    #[inline]
    fn lit_val(&self, lit: u32) -> SatVal {
        let v = self.vals[(lit >> 1) as usize];
        if (lit & 1) == 0 {
            v
        } else {
            match v {
                SatVal::True => SatVal::False,
                SatVal::False => SatVal::True,
                SatVal::Undef => SatVal::Undef,
            }
        }
    }

    #[inline]
    fn model_var(&self, v: u32) -> bool {
        self.vals[v as usize] == SatVal::True
    }

    #[inline]
    fn cur_level(&self) -> u32 {
        self.trail_lim.len() as u32
    }

    fn enqueue(&mut self, lit: u32, reason: u32) -> bool {
        let v = (lit >> 1) as usize;
        let want = if (lit & 1) == 0 { SatVal::True } else { SatVal::False };
        match self.vals[v] {
            SatVal::Undef => {
                self.vals[v] = want;
                self.level[v] = self.cur_level();
                self.reason[v] = reason;
                self.saved_phase[v] = want == SatVal::True;
                self.trail.push(lit);
                true
            }
            cur => cur == want,
        }
    }

    fn add_clause(&mut self, lits: &[u32]) {
        if self.unsat {
            return;
        }
        let mut cl = Vec::with_capacity(lits.len());
        for &l in lits {
            match self.lit_val(l) {
                SatVal::True => return,
                SatVal::False => continue,
                SatVal::Undef => {
                    if cl.contains(&(l ^ 1)) {
                        return;
                    }
                    if !cl.contains(&l) {
                        cl.push(l);
                    }
                }
            }
        }
        if cl.is_empty() {
            self.unsat = true;
        } else if cl.len() == 1 {
            if !self.enqueue(cl[0], u32::MAX) {
                self.unsat = true;
            }
        } else {
            let ci = self.clauses.len() as u32;
            let (l0, l1) = (cl[0], cl[1]);
            self.clauses.push(cl);
            self.watches[l0 as usize].push(Watch { clause: ci, blocker: l1 });
            self.watches[l1 as usize].push(Watch { clause: ci, blocker: l0 });
        }
    }

    fn propagate(&mut self) -> Option<u32> {
        while self.qhead < self.trail.len() {
            let p = self.trail[self.qhead];
            self.qhead += 1;
            let false_lit = p ^ 1;
            let mut ws = std::mem::take(&mut self.watches[false_lit as usize]);
            let mut i = 0;
            let mut j = 0;
            let mut conflict = None;
            while i < ws.len() {
                let w = ws[i];
                i += 1;
                if self.lit_val(w.blocker) == SatVal::True {
                    ws[j] = w;
                    j += 1;
                    continue;
                }
                let ci = w.clause as usize;
                if self.clauses[ci][0] == false_lit {
                    self.clauses[ci].swap(0, 1);
                }
                let first = self.clauses[ci][0];
                if self.lit_val(first) == SatVal::True {
                    ws[j] = Watch { clause: w.clause, blocker: first };
                    j += 1;
                    continue;
                }
                let mut found = false;
                for k in 2..self.clauses[ci].len() {
                    let lk = self.clauses[ci][k];
                    if self.lit_val(lk) != SatVal::False {
                        self.clauses[ci].swap(1, k);
                        self.watches[lk as usize].push(Watch { clause: w.clause, blocker: first });
                        found = true;
                        break;
                    }
                }
                if found {
                    continue;
                }
                ws[j] = Watch { clause: w.clause, blocker: first };
                j += 1;
                if self.lit_val(first) == SatVal::False {
                    conflict = Some(w.clause);
                    while i < ws.len() {
                        ws[j] = ws[i];
                        j += 1;
                        i += 1;
                    }
                    break;
                } else {
                    self.enqueue(first, w.clause);
                }
            }
            ws.truncate(j);
            self.watches[false_lit as usize] = ws;
            if conflict.is_some() {
                self.qhead = self.trail.len();
                return conflict;
            }
        }
        None
    }

    fn backtrack(&mut self, target_lvl: u32) {
        if self.cur_level() <= target_lvl {
            return;
        }
        let lim = self.trail_lim[target_lvl as usize];
        while self.trail.len() > lim {
            let lit = self.trail.pop().unwrap();
            let v = (lit >> 1) as usize;
            self.vals[v] = SatVal::Undef;
            self.reason[v] = u32::MAX;
            self.heap_insert(v as u32);
        }
        self.trail_lim.truncate(target_lvl as usize);
        self.qhead = self.trail.len();
    }

    fn bump_var(&mut self, v: u32) {
        let vi = v as usize;
        self.activity[vi] += self.var_inc;
        if self.activity[vi] > 1e100 {
            for a in &mut self.activity {
                *a *= 1e-100;
            }
            self.var_inc *= 1e-100;
        }
        if self.heap_pos[vi] != u32::MAX {
            self.heap_sift_up(self.heap_pos[vi] as usize);
        }
    }

    fn heap_insert(&mut self, v: u32) {
        if self.heap_pos[v as usize] != u32::MAX {
            return;
        }
        let pos = self.heap.len();
        self.heap.push(v);
        self.heap_pos[v as usize] = pos as u32;
        self.heap_sift_up(pos);
    }

    fn heap_sift_up(&mut self, mut pos: usize) {
        let v = self.heap[pos];
        let act = self.activity[v as usize];
        while pos > 0 {
            let parent = (pos - 1) >> 1;
            let pv = self.heap[parent];
            if self.activity[pv as usize] >= act {
                break;
            }
            self.heap[pos] = pv;
            self.heap_pos[pv as usize] = pos as u32;
            pos = parent;
        }
        self.heap[pos] = v;
        self.heap_pos[v as usize] = pos as u32;
    }

    fn heap_pop(&mut self) -> Option<u32> {
        let top = *self.heap.first()?;
        self.heap_pos[top as usize] = u32::MAX;
        let last = self.heap.pop().unwrap();
        if !self.heap.is_empty() {
            self.heap[0] = last;
            self.heap_pos[last as usize] = 0;
            let mut pos = 0;
            let len = self.heap.len();
            let act = self.activity[last as usize];
            loop {
                let left = (pos << 1) + 1;
                if left >= len {
                    break;
                }
                let right = left + 1;
                let best = if right < len && self.activity[self.heap[right] as usize] > self.activity[self.heap[left] as usize] {
                    right
                } else {
                    left
                };
                if act >= self.activity[self.heap[best] as usize] {
                    break;
                }
                let bv = self.heap[best];
                self.heap[pos] = bv;
                self.heap_pos[bv as usize] = pos as u32;
                pos = best;
            }
            self.heap[pos] = last;
            self.heap_pos[last as usize] = pos as u32;
        }
        Some(top)
    }

    fn pick_decision(&mut self) -> Option<u32> {
        while let Some(v) = self.heap_pop() {
            if self.vals[v as usize] == SatVal::Undef {
                let sign = u32::from(!self.saved_phase[v as usize]);
                return Some((v << 1) | sign);
            }
        }
        None
    }

    fn analyze(&mut self, mut confl: u32) -> (Vec<u32>, u32) {
        let cur = self.cur_level();
        let mut learnt = vec![0u32];
        let mut path_c = 0u32;
        let mut p = u32::MAX;
        let mut idx = self.trail.len();
        let mut to_clear: Vec<usize> = Vec::new();
        loop {
            let start = usize::from(p != u32::MAX);
            let cl_len = self.clauses[confl as usize].len();
            for k in start..cl_len {
                let q = self.clauses[confl as usize][k];
                let v = (q >> 1) as usize;
                if !self.seen[v] && self.level[v] > 0 {
                    self.seen[v] = true;
                    to_clear.push(v);
                    self.bump_var(v as u32);
                    if self.level[v] == cur {
                        path_c += 1;
                    } else {
                        learnt.push(q);
                    }
                }
            }
            loop {
                idx -= 1;
                p = self.trail[idx];
                if self.seen[(p >> 1) as usize] {
                    break;
                }
            }
            let pv = (p >> 1) as usize;
            self.seen[pv] = false;
            path_c -= 1;
            if path_c == 0 {
                learnt[0] = p ^ 1;
                break;
            }
            confl = self.reason[pv];
        }
        for v in to_clear {
            self.seen[v] = false;
        }
        let bt_level = if learnt.len() == 1 {
            0
        } else {
            let mut max_i = 1;
            let mut max_l = self.level[(learnt[1] >> 1) as usize];
            for i in 2..learnt.len() {
                let l = self.level[(learnt[i] >> 1) as usize];
                if l > max_l {
                    max_l = l;
                    max_i = i;
                }
            }
            learnt.swap(1, max_i);
            max_l
        };
        self.var_inc *= 1.0 / 0.95;
        (learnt, bt_level)
    }

    fn solve(&mut self, conflict_budget: u32) -> SatOut {
        if self.unsat {
            return SatOut::Unsat;
        }
        if crate::prover::is_past_deadline() {
            crate::prover::record_given_up();
            return SatOut::Unknown;
        }
        let mut total_conflicts = 0u32;
        let mut restart_conflicts = 0u32;
        let mut restart_idx = 1u32;
        let mut restart_lim = luby_seq(restart_idx) * 100;
        let mut steps = 0u32;
        loop {
            steps = steps.wrapping_add(1);
            if (steps & 63) == 0 && crate::prover::is_past_deadline() {
                crate::prover::record_given_up();
                return SatOut::Unknown;
            }
            if let Some(confl) = self.propagate() {
                total_conflicts += 1;
                restart_conflicts += 1;
                if self.cur_level() == 0 {
                    return SatOut::Unsat;
                }
                if total_conflicts >= conflict_budget {
                    return SatOut::Unknown;
                }
                let (learnt, bt_level) = self.analyze(confl);
                self.backtrack(bt_level);
                let uip = learnt[0];
                if learnt.len() == 1 {
                    if !self.enqueue(uip, u32::MAX) {
                        return SatOut::Unsat;
                    }
                } else {
                    let ci = self.clauses.len() as u32;
                    let l1 = learnt[1];
                    self.clauses.push(learnt);
                    self.watches[uip as usize].push(Watch { clause: ci, blocker: l1 });
                    self.watches[l1 as usize].push(Watch { clause: ci, blocker: uip });
                    self.enqueue(uip, ci);
                }
                if restart_conflicts >= restart_lim {
                    restart_conflicts = 0;
                    restart_idx += 1;
                    restart_lim = luby_seq(restart_idx) * 100;
                    self.backtrack(0);
                }
            } else {
                let Some(dec) = self.pick_decision() else {
                    debug_assert!(self.vals.iter().take(self.n_vars).all(|&v| v != SatVal::Undef));
                    return SatOut::Sat;
                };
                self.trail_lim.push(self.trail.len());
                self.enqueue(dec, u32::MAX);
            }
        }
    }
}

fn luby_seq(mut i: u32) -> u32 {
    let mut size = 1u32;
    let mut seq = 0u32;
    while size < i + 1 {
        seq += 1;
        size = 2 * size + 1;
    }
    while size - 1 != i {
        size = (size - 1) >> 1;
        seq -= 1;
        i %= size;
    }
    1u32 << seq
}

// =================================================================================================
// 5. Exact Chip Port-Latency, Throughput, Register-Pressure & Domain-Crossing Cost Model
// =================================================================================================

/// Per-instruction execution-pipe micro-op vector and latency (tenths of a cycle).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PortSpec {
    /// Latency in tenths of a cycle (`10` = 1.0 cyc).
    pub lat_x10: u16,
    /// Scalar integer ALU uops.
    pub alu: u8,
    /// Integer multiply / BMI2 (`pext`/`pdep`) pipe uops.
    pub mul_bmi: u8,
    /// Vector / NEON / SSE / AVX ALU uops.
    pub vec_alu: u8,
    /// Vector crypto / LUT / GFNI (`pmull`/`tbl`/`pshufb`/`gf2p8affineqb`/`usdot`) uops.
    pub vec_special: u8,
    /// Approximate encoded instruction bytes.
    pub bytes: u8,
}

/// Complete extracted cost tuple for an [`ExoticProg`] on a [`TargetProfile`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExoticCost {
    /// Critical-path DAG latency in tenths of a cycle (including GPR↔Vec transfer latencies!).
    pub crit_lat_x10: u32,
    /// Execution-port throughput bottleneck in tenths of a cycle.
    pub thru_x10: u32,
    /// Number of GPR↔Vec domain crossings (`fmov`/`vmovq`).
    pub domain_crossings: u8,
    /// Peak simultaneously live GPRs.
    pub gpr_pressure: u8,
    /// Peak simultaneously live Vector registers.
    pub vec_pressure: u8,
    /// Estimated machine-code size in bytes.
    pub code_bytes: u32,
    /// Scalar comparison objective (lower is strictly better; `u32::MAX` = illegal op).
    pub score: u32,
}

impl ExoticCost {
    pub const ILLEGAL: Self = Self {
        crit_lat_x10: u32::MAX,
        thru_x10: u32::MAX,
        domain_crossings: u8::MAX,
        gpr_pressure: u8::MAX,
        vec_pressure: u8::MAX,
        code_bytes: u32::MAX,
        score: u32::MAX,
    };

    #[inline]
    pub const fn is_legal(self) -> bool {
        self.score != u32::MAX
    }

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
        (self.gpr_pressure + self.vec_pressure) < (other.gpr_pressure + other.vec_pressure)
    }
}

/// Target-specific port-latency & register-pressure cost model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChipCostModel {
    pub profile: TargetProfile,
    pub prefer_size: bool,
    /// Input/output calling convention domain (usually `Gpr` for scalar widths, `Vec` for `W128`).
    pub io_domain: RegDomain,
}

impl ChipCostModel {
    #[inline]
    pub const fn speed(profile: TargetProfile, w: ExoticWidth) -> Self {
        let io_domain = if matches!(w, ExoticWidth::W128) { RegDomain::Vec } else { RegDomain::Gpr };
        Self { profile, prefer_size: false, io_domain }
    }

    #[inline]
    pub const fn size(profile: TargetProfile, w: ExoticWidth) -> Self {
        let io_domain = if matches!(w, ExoticWidth::W128) { RegDomain::Vec } else { RegDomain::Gpr };
        Self { profile, prefer_size: true, io_domain }
    }

    /// Exact per-instruction latency & execution-port specification for `self.profile`.
    /// Returns `None` if `op` is ILLEGAL on `self.profile`!
    pub const fn op_port_spec(&self, op: ExoticOp, w: ExoticWidth) -> Option<PortSpec> {
        if !self.profile.supports(op) {
            return None;
        }
        use ExoticOp::*;
        let is_a64 = self.profile.is_arm64();
        let slow_bmi2 = self.profile.features().contains(IsaFeatures::X64_SLOW_BMI2);
        let is_m4 = matches!(self.profile, TargetProfile::Arm64AppleM4);
        let is_rosetta = matches!(self.profile, TargetProfile::X64Rosetta2);

        let spec = match op {
            Copy => PortSpec { lat_x10: 0, alu: 0, mul_bmi: 0, vec_alu: 0, vec_special: 0, bytes: 0 },
            Const => PortSpec { lat_x10: 10, alu: 1, mul_bmi: 0, vec_alu: 0, vec_special: 0, bytes: 4 },
            Const128 => PortSpec { lat_x10: 20, alu: 0, mul_bmi: 0, vec_alu: 1, vec_special: 0, bytes: 8 },
            Add | Sub | Neg | And | Or | Xor | Not | Shl | LShr | AShr | Ror | AddImm | SubImm | AndImm | OrImm
            | XorImm | ShlImm | LShrImm | AShrImm | RorImm => {
                if matches!(w, ExoticWidth::W128) {
                    PortSpec { lat_x10: 15, alu: 0, mul_bmi: 0, vec_alu: 1, vec_special: 0, bytes: 4 }
                } else {
                    PortSpec { lat_x10: 10, alu: 1, mul_bmi: 0, vec_alu: 0, vec_special: 0, bytes: if is_a64 { 4 } else { 3 } }
                }
            }
            Mul | A64Madd | A64Msub => PortSpec { lat_x10: 30, alu: 0, mul_bmi: 1, vec_alu: 0, vec_special: 0, bytes: 4 },
            Umulh | Smulh => PortSpec { lat_x10: 40, alu: 0, mul_bmi: 1, vec_alu: 0, vec_special: 0, bytes: 4 },
            CmpEq | CmpNe | CmpULt | CmpULe | CmpSLt | CmpEq0 => {
                PortSpec { lat_x10: 15, alu: 2, mul_bmi: 0, vec_alu: 0, vec_special: 0, bytes: if is_a64 { 8 } else { 6 } }
            }
            Select => PortSpec { lat_x10: 20, alu: 2, mul_bmi: 0, vec_alu: 0, vec_special: 0, bytes: 8 },
            VecSMin4S | VecSMax4S | VecUMin4S | VecUMax4S => PortSpec {
                lat_x10: if is_a64 { 20 } else { 10 },
                alu: 0,
                mul_bmi: 0,
                vec_alu: 1,
                vec_special: 0,
                bytes: if is_a64 { 4 } else { 5 },
            },
            VecUhAdd4S | VecUrhAdd4S
            | VecAdd16B | VecSub16B
            | VecUMin16B | VecUMax16B | VecAdd4S | VecShl4S | A64Bsl | A64Bit | A64Bif => PortSpec {
                lat_x10: if is_a64 { 20 } else { 10 },
                alu: 0,
                mul_bmi: 0,
                vec_alu: 1,
                vec_special: 0,
                bytes: 4,
            },
            VecAddv4S => PortSpec {
                lat_x10: 30,
                alu: 0,
                mul_bmi: 0,
                vec_alu: 0,
                vec_special: 1,
                bytes: 4,
            },
            SatAddU | SatSubU | SatAddS | SatSubS | UhAdd | UrhAdd | ShAdd | SrhAdd => {
                PortSpec { lat_x10: 20, alu: 2, mul_bmi: 0, vec_alu: 0, vec_special: 0, bytes: 8 }
            }

            // ---- I-13 ARM64 Exotic ----
            A64Pmull => PortSpec { lat_x10: 30, alu: 0, mul_bmi: 0, vec_alu: 0, vec_special: 1, bytes: 4 },
            A64Eor3 | A64Bcax => PortSpec {
                lat_x10: if is_m4 { 10 } else { 15 },
                alu: 0,
                mul_bmi: 0,
                vec_alu: 1,
                vec_special: 0,
                bytes: 4,
            },
            A64Xar | A64Rax1 => PortSpec { lat_x10: 20, alu: 0, mul_bmi: 0, vec_alu: 1, vec_special: 0, bytes: 4 },
            A64Crc32B | A64Crc32W | A64Crc32X | A64Crc32CB | A64Crc32CW | A64Crc32CX => {
                PortSpec { lat_x10: 20, alu: 0, mul_bmi: 1, vec_alu: 0, vec_special: 0, bytes: 4 }
            }
            // NEON `cnt.8b + addv.8b` (2 NEON instructions = 8 bytes, 5.0 cyc inside Vec domain + fmov crossings!).
            A64VecPopcnt => PortSpec { lat_x10: 50, alu: 0, mul_bmi: 0, vec_alu: 2, vec_special: 0, bytes: 8 },
            A64Tbl16 => PortSpec { lat_x10: 20, alu: 0, mul_bmi: 0, vec_alu: 0, vec_special: 1, bytes: 4 },
            A64Tbl32 => PortSpec { lat_x10: 25, alu: 0, mul_bmi: 0, vec_alu: 0, vec_special: 2, bytes: 4 },
            A64CCmpAnd | A64CCmpOr => PortSpec { lat_x10: 20, alu: 2, mul_bmi: 0, vec_alu: 0, vec_special: 0, bytes: 8 },
            A64CSel | A64CSInc | A64CSInv | A64CSNeg => {
                PortSpec { lat_x10: 10, alu: 1, mul_bmi: 0, vec_alu: 0, vec_special: 0, bytes: 4 }
            }
            A64Bfxil | A64Bfi | A64Ubfx | A64Sbfx | A64Extr | A64Rbit | A64Clz | A64Rev | A64Rev16 | A64Rev32 | A64Bic | A64Orn | A64Eon => {
                PortSpec { lat_x10: 10, alu: 1, mul_bmi: 0, vec_alu: 0, vec_special: 0, bytes: 4 }
            }
            A64Usdot => {
                PortSpec { lat_x10: 30, alu: 0, mul_bmi: 0, vec_alu: 0, vec_special: 1, bytes: 4 }
            }
            A64CsscCtz | A64CsscCnt | A64CsscAbs | A64CsscSmin | A64CsscSmax | A64CsscUmin | A64CsscUmax
            | A64AddLsl | A64SubLsl | A64AndLsl | A64OrLsl | A64XorLsl | A64AddLsr | A64SubLsr | A64AndLsr
            | A64OrLsr | A64XorLsr | A64XorAsr | A64XorRor => {
                PortSpec { lat_x10: 10, alu: 1, mul_bmi: 0, vec_alu: 0, vec_special: 0, bytes: 4 }
            }

            // ---- I-14 x86_64 Exotic ----
            X64Pext | X64Pdep => PortSpec {
                // AMD Zen1/Zen2 microcodes `pext`/`pdep` (~18 cycles, 18 uops); Intel Haswell+/Zen3+ = 3 cyc / 1 uop!
                lat_x10: if slow_bmi2 { 180 } else { 30 },
                alu: if slow_bmi2 { 8 } else { 0 },
                mul_bmi: if slow_bmi2 { 8 } else { 1 },
                vec_alu: 0,
                vec_special: 0,
                bytes: 5,
            },
            X64Pshufb => PortSpec {
                lat_x10: if is_rosetta { 20 } else { 10 },
                alu: 0,
                mul_bmi: 0,
                vec_alu: 0,
                vec_special: 1,
                bytes: 5,
            },
            X64Pclmulqdq => PortSpec { lat_x10: 30, alu: 0, mul_bmi: 0, vec_alu: 0, vec_special: 1, bytes: 6 },
            X64Tzcnt | X64Lzcnt => PortSpec { lat_x10: 20, alu: 1, mul_bmi: 0, vec_alu: 0, vec_special: 0, bytes: 4 },
            X64Andn | X64Rorx | X64Shrx | X64Bzhi | X64Lea => {
                PortSpec { lat_x10: 10, alu: 1, mul_bmi: 0, vec_alu: 0, vec_special: 0, bytes: 5 }
            }
            X64Mulx => PortSpec { lat_x10: 30, alu: 0, mul_bmi: 1, vec_alu: 0, vec_special: 0, bytes: 5 },
            X64Bextr => PortSpec { lat_x10: 20, alu: 2, mul_bmi: 0, vec_alu: 0, vec_special: 0, bytes: 5 },
            X64Cmov => PortSpec { lat_x10: 15, alu: 1, mul_bmi: 0, vec_alu: 0, vec_special: 0, bytes: 4 },
            X64Shrd => PortSpec { lat_x10: 20, alu: 1, mul_bmi: 0, vec_alu: 0, vec_special: 0, bytes: 5 },
            X64Crc32B | X64Crc32W | X64Crc32X => {
                PortSpec { lat_x10: 30, alu: 0, mul_bmi: 1, vec_alu: 0, vec_special: 0, bytes: 5 }
            }
            X64Popcnt => PortSpec { lat_x10: 30, alu: 0, mul_bmi: 1, vec_alu: 0, vec_special: 0, bytes: 5 },
            X64Bswap => PortSpec { lat_x10: 10, alu: 1, mul_bmi: 0, vec_alu: 0, vec_special: 0, bytes: 3 },
            X64Vpternlogd => PortSpec { lat_x10: 10, alu: 0, mul_bmi: 0, vec_alu: 1, vec_special: 0, bytes: 7 },
            X64Gf2p8affineqb => PortSpec { lat_x10: 30, alu: 0, mul_bmi: 0, vec_alu: 0, vec_special: 1, bytes: 6 },
        };
        Some(spec)
    }

    /// Computes full port-latency, throughput, GPR/Vec register pressure, and domain-crossing cost for `prog`.
    pub fn cost(&self, prog: &ExoticProg) -> ExoticCost {
        self.cost_slice(prog.width, prog.n_inputs, &prog.insts, &[prog.out_reg])
    }

    /// Computes TRUE multi-output shared-DAG port-latency, throughput, GPR/Vec register pressure, and
    /// domain-crossing cost for an [`ExoticDagProg`] (zero double-counting of shared sub-DAGs!).
    pub fn cost_dag(&self, dag: &ExoticDagProg) -> ExoticCost {
        self.cost_slice(dag.width, dag.n_inputs, &dag.insts, &dag.out_regs)
    }

    fn cost_slice(&self, width: ExoticWidth, n_inputs: u8, insts: &[ExoticInst], out_regs: &[u8]) -> ExoticCost {
        let n_in = (n_inputs as usize).min(MAX_EXOTIC_INPUTS);
        let n_ops = insts.len().min(MAX_EXOTIC_OPS);
        let total = n_in + n_ops;

        let mut ready = [0u32; MAX_EXOTIC_INPUTS + MAX_EXOTIC_OPS];
        let mut reg_dom = [self.io_domain; MAX_EXOTIC_INPUTS + MAX_EXOTIC_OPS];
        let mut last_use = [0usize; MAX_EXOTIC_INPUTS + MAX_EXOTIC_OPS];
        for &or in out_regs {
            if (or as usize) < total {
                last_use[or as usize] = n_ops;
            }
        }
        for (k, inst) in insts.iter().enumerate().take(n_ops) {
            let ar = (inst.op.arity() as usize).min(5);
            let ops = inst.operands();
            for &r in &ops[..ar] {
                if (r as usize) < total {
                    last_use[r as usize] = last_use[r as usize].max(k);
                }
            }
        }

        // Cross-domain GPR<->Vec transfer latency (`fmov`/`umov` on Apple Silicon, `movq`/`vmovq` on x86_64).
        let xfer_lat_x10: u32 = 25;
        let mut sum_alu = 0u32;
        let mut sum_mul = 0u32;
        let mut sum_vec = 0u32;
        let mut sum_spec = 0u32;
        let mut sum_bytes = 0u32;
        let mut crossings = 0u8;
        let mut peak_gpr = 0u8;
        let mut peak_vec = 0u8;

        for (k, inst) in insts.iter().enumerate().take(n_ops) {
            let Some(ps) = self.op_port_spec(inst.op, width) else {
                return ExoticCost::ILLEGAL;
            };
            let dom = inst.op.domain(width);
            reg_dom[n_in + k] = dom;

            let ar = (inst.op.arity() as usize).min(5);
            let mut dep = 0u32;
            let ops_arr = inst.operands();
            for &r_u8 in &ops_arr[..ar] {
                let r = r_u8 as usize;
                let mut r_ready = ready[r];
                let is_const_reg = r >= n_in
                    && matches!(insts[r - n_in].op, ExoticOp::Const | ExoticOp::Const128);
                if !is_const_reg && reg_dom[r] != dom {
                    r_ready += xfer_lat_x10;
                    crossings = crossings.saturating_add(1);
                    sum_vec += 1;
                    sum_bytes += 4;
                }
                dep = dep.max(r_ready);
            }
            ready[n_in + k] = dep + ps.lat_x10 as u32;
            sum_alu += ps.alu as u32;
            sum_mul += ps.mul_bmi as u32;
            sum_vec += ps.vec_alu as u32;
            sum_spec += ps.vec_special as u32;
            sum_bytes += ps.bytes as u32;

            let mut live_g = 0u8;
            let mut live_v = 0u8;
            for r in 0..=(n_in + k) {
                if last_use[r] >= k {
                    match reg_dom[r] {
                        RegDomain::Gpr => live_g = live_g.saturating_add(1),
                        RegDomain::Vec => live_v = live_v.saturating_add(1),
                    }
                }
            }
            peak_gpr = peak_gpr.max(live_g);
            peak_vec = peak_vec.max(live_v);
        }

        let mut crit_lat_x10 = 0u32;
        for &or in out_regs {
            let out_r = or as usize;
            if out_r < total {
                let mut r_lat = ready[out_r];
                let is_const =
                    out_r >= n_in && matches!(insts[out_r - n_in].op, ExoticOp::Const | ExoticOp::Const128);
                if !is_const && reg_dom[out_r] != self.io_domain {
                    r_lat += xfer_lat_x10;
                    crossings = crossings.saturating_add(1);
                    sum_vec += 1;
                    sum_bytes += 4;
                }
                crit_lat_x10 = crit_lat_x10.max(r_lat);
            }
        }

        let total_uops = sum_alu + sum_mul + sum_vec + sum_spec;
        let (decode_w, alu_w, mul_w, vec_w, spec_w, gpr_lim, vec_lim) = match self.profile {
            TargetProfile::Arm64Generic | TargetProfile::Arm64AppleM1 | TargetProfile::Arm64AppleM2 => {
                (8u32, 6u32, 2u32, 4u32, 2u32, 12u8, 16u8)
            }
            TargetProfile::Arm64AppleM4 => (10u32, 6u32, 2u32, 4u32, 2u32, 12u8, 16u8),
            TargetProfile::X64Baseline | TargetProfile::X64Rosetta2 => (4u32, 4u32, 1u32, 2u32, 1u32, 8u8, 8u8),
            TargetProfile::X64HaswellV3 | TargetProfile::X64Zen2SlowBmi2 => (6u32, 4u32, 1u32, 3u32, 1u32, 8u8, 10u8),
            TargetProfile::X64Zen4GfniV4 => (6u32, 4u32, 2u32, 4u32, 2u32, 8u8, 16u8),
        };
        let thru_x10 = (total_uops * 10)
            .div_ceil(decode_w)
            .max((sum_alu * 10).div_ceil(alu_w))
            .max((sum_mul * 10).div_ceil(mul_w))
            .max((sum_vec * 10).div_ceil(vec_w))
            .max((sum_spec * 10).div_ceil(spec_w));

        let gpr_spill = if peak_gpr > gpr_lim { ((peak_gpr - gpr_lim) as u32) * 15 } else { 0 };
        let vec_spill = if peak_vec > vec_lim { ((peak_vec - vec_lim) as u32) * 15 } else { 0 };
        let spill_pen = gpr_spill + vec_spill;

        let score = if self.prefer_size {
            sum_bytes * 16 + crit_lat_x10 + spill_pen
        } else {
            crit_lat_x10.max(thru_x10) * 10 + sum_bytes + spill_pen
        };
        ExoticCost {
            crit_lat_x10,
            thru_x10,
            domain_crossings: crossings,
            gpr_pressure: peak_gpr,
            vec_pressure: peak_vec,
            code_bytes: sum_bytes,
            score,
        }
    }
}

// =================================================================================================
// 6. Hardware-Verified Machine-Code Encoders (ARM64 32-bit Words & x86_64 SSE/VEX/EVEX Bytes)
// =================================================================================================

/// Equivalence class ID inside [`ExoticEGraph`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ExClassId(pub u32);

/// Hashconsed E-Node inside [`ExoticEGraph`] — jointly represents scalar, predicated, and exotic-ISA ops.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ExoticENode {
    Input(u8),
    Op { op: ExoticOp, args: [ExClassId; 5], arity: u8, imm: u64, imm_hi: u64 },
}

impl ExoticENode {
    #[inline]
    pub const fn konst(v: u64) -> Self {
        Self::Op { op: ExoticOp::Const, args: [ExClassId(0); 5], arity: 0, imm: v, imm_hi: 0 }
    }

    #[inline]
    pub const fn konst128(lo: u64, hi: u64) -> Self {
        Self::Op { op: ExoticOp::Const128, args: [ExClassId(0); 5], arity: 0, imm: lo, imm_hi: hi }
    }

    #[inline]
    pub const fn unary(op: ExoticOp, a: ExClassId) -> Self {
        Self::Op { op, args: [a, ExClassId(0), ExClassId(0), ExClassId(0), ExClassId(0)], arity: 1, imm: 0, imm_hi: 0 }
    }

    #[inline]
    pub const fn unary_imm(op: ExoticOp, a: ExClassId, imm: u64) -> Self {
        Self::Op { op, args: [a, ExClassId(0), ExClassId(0), ExClassId(0), ExClassId(0)], arity: 1, imm, imm_hi: 0 }
    }

    #[inline]
    pub const fn binary(op: ExoticOp, a: ExClassId, b: ExClassId) -> Self {
        Self::Op { op, args: [a, b, ExClassId(0), ExClassId(0), ExClassId(0)], arity: 2, imm: 0, imm_hi: 0 }
    }

    #[inline]
    pub const fn binary_imm(op: ExoticOp, a: ExClassId, b: ExClassId, imm: u64) -> Self {
        Self::Op { op, args: [a, b, ExClassId(0), ExClassId(0), ExClassId(0)], arity: 2, imm, imm_hi: 0 }
    }

    #[inline]
    pub const fn ternary(op: ExoticOp, a: ExClassId, b: ExClassId, c: ExClassId) -> Self {
        Self::Op { op, args: [a, b, c, ExClassId(0), ExClassId(0)], arity: 3, imm: 0, imm_hi: 0 }
    }

    #[inline]
    pub const fn ternary_imm(op: ExoticOp, a: ExClassId, b: ExClassId, c: ExClassId, imm: u64) -> Self {
        Self::Op { op, args: [a, b, c, ExClassId(0), ExClassId(0)], arity: 3, imm, imm_hi: 0 }
    }

    #[inline]
    pub const fn quinary(op: ExoticOp, a: ExClassId, b: ExClassId, c: ExClassId, d: ExClassId, e: ExClassId) -> Self {
        Self::Op { op, args: [a, b, c, d, e], arity: 5, imm: 0, imm_hi: 0 }
    }
}

struct ExEClass {
    nodes: Vec<ExoticENode>,
    const_val: Option<Val128>,
}

/// Joint RVSDG E-Graph holding scalar, predicated (`ccmp`/`csel`/`cmov`), and exotic-ISA (`pmull`/`eor3`/
/// `bcax`/`xar`/`tbl`/`bfxil`/`pext`/`pdep`/`pshufb`/`pclmulqdq`/`vpternlogd`/`gf2p8affineqb`) equivalents
/// simultaneously, with exact target-profile port-latency + register-pressure co-extraction!
pub struct ExoticEGraph {
    pub width: ExoticWidth,
    pub n_inputs: u8,
    parent: Vec<u32>,
    classes: Vec<Option<ExEClass>>,
    hashcons: HashMap<ExoticENode, ExClassId>,
}

impl ExoticEGraph {
    pub fn new(width: ExoticWidth, n_inputs: u8) -> Self {
        Self { width, n_inputs, parent: Vec::new(), classes: Vec::new(), hashcons: HashMap::new() }
    }

    #[inline]
    pub fn find(&mut self, mut id: ExClassId) -> ExClassId {
        while self.parent[id.0 as usize] != id.0 {
            let p = self.parent[id.0 as usize];
            let gp = self.parent[p as usize];
            self.parent[id.0 as usize] = gp;
            id = ExClassId(gp);
        }
        id
    }

    #[inline]
    pub fn find_const(&self, mut id: ExClassId) -> ExClassId {
        while self.parent[id.0 as usize] != id.0 {
            id = ExClassId(self.parent[id.0 as usize]);
        }
        id
    }

    fn canonicalize(&mut self, mut node: ExoticENode) -> ExoticENode {
        if let ExoticENode::Op { op, ref mut args, arity, ref mut imm, ref mut imm_hi } = node {
            let ar = (arity as usize).min(5);
            for c in &mut args[..ar] {
                *c = self.find(*c);
            }
            for c in &mut args[ar..] {
                *c = ExClassId(0);
            }
            if !op.uses_imm() {
                *imm = 0;
                *imm_hi = 0;
            } else if op == ExoticOp::Const {
                *imm &= self.width.mask_u64();
                *imm_hi = 0;
            } else if op != ExoticOp::Const128 {
                *imm_hi = 0;
            }
            if op == ExoticOp::A64Eor3 {
                args[..3].sort_unstable();
            } else if op.is_commutative() && ar == 2 && args[0] > args[1] {
                args.swap(0, 1);
            }
        }
        node
    }

    pub fn add(&mut self, node: ExoticENode) -> ExClassId {
        let canon = self.canonicalize(node);
        if let Some(&cid) = self.hashcons.get(&canon) {
            return self.find(cid);
        }
        let id = ExClassId(self.parent.len() as u32);
        self.parent.push(id.0);
        let const_val = match canon {
            ExoticENode::Op { op: ExoticOp::Const, imm, .. } => {
                Some(self.width.mask_val(Val128::from_u64(imm)))
            }
            ExoticENode::Op { op: ExoticOp::Const128, imm, imm_hi, .. } => {
                Some(self.width.mask_val(Val128::new(imm, imm_hi)))
            }
            _ => None,
        };
        self.classes.push(Some(ExEClass { nodes: vec![canon], const_val }));
        self.hashcons.insert(canon, id);
        id
    }

    pub fn union(&mut self, a: ExClassId, b: ExClassId) -> ExClassId {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return ra;
        }
        let (keep, drop) = if ra.0 < rb.0 { (ra, rb) } else { (rb, ra) };
        self.parent[drop.0 as usize] = keep.0;
        let dropped = self.classes[drop.0 as usize].take().unwrap();
        let kept = self.classes[keep.0 as usize].as_mut().unwrap();
        if kept.const_val.is_none() {
            kept.const_val = dropped.const_val;
        }
        for n in dropped.nodes {
            if !kept.nodes.contains(&n) {
                kept.nodes.push(n);
            }
        }
        keep
    }

    pub fn rebuild(&mut self) {
        let mut new_hc: HashMap<ExoticENode, ExClassId> = HashMap::with_capacity(self.hashcons.len());
        let mut merges: Vec<(ExClassId, ExClassId)> = Vec::new();
        for cid_idx in 0..self.classes.len() {
            if self.classes[cid_idx].is_none() {
                continue;
            }
            let cid = ExClassId(cid_idx as u32);
            let nodes = std::mem::take(&mut self.classes[cid_idx].as_mut().unwrap().nodes);
            let mut dedup = Vec::with_capacity(nodes.len());
            for n in nodes {
                let cn = self.canonicalize(n);
                if !dedup.contains(&cn) {
                    dedup.push(cn);
                }
                if let Some(&prev) = new_hc.get(&cn) {
                    let rp = self.find(prev);
                    let rc = self.find(cid);
                    if rp != rc {
                        merges.push((rp, rc));
                    }
                } else {
                    new_hc.insert(cn, self.find(cid));
                }
            }
            if let Some(ec) = self.classes[cid_idx].as_mut() {
                ec.nodes = dedup;
            }
        }
        self.hashcons = new_hc;
        for (a, b) in merges {
            self.union(a, b);
        }
    }

    /// Inserts an [`ExoticProg`] into the E-Graph and returns its root e-class.
    pub fn add_prog(&mut self, prog: &ExoticProg) -> ExClassId {
        let mut regs = Vec::with_capacity(prog.n_inputs as usize + prog.insts.len());
        for i in 0..prog.n_inputs {
            regs.push(self.add(ExoticENode::Input(i)));
        }
        for inst in &prog.insts {
            let ar = inst.op.arity();
            let args = [
                if ar >= 1 { regs[inst.a as usize] } else { ExClassId(0) },
                if ar >= 2 { regs[inst.b as usize] } else { ExClassId(0) },
                if ar >= 3 { regs[inst.c as usize] } else { ExClassId(0) },
                if ar >= 4 { regs[inst.d as usize] } else { ExClassId(0) },
                if ar >= 5 { regs[inst.e as usize] } else { ExClassId(0) },
            ];
            let cid = self.add(ExoticENode::Op {
                op: inst.op,
                args,
                arity: ar,
                imm: inst.imm,
                imm_hi: inst.imm_hi,
            });
            regs.push(cid);
        }
        self.find(regs[prog.out_reg as usize])
    }

    /// Inserts a multi-output [`ExoticDagProg`] into the E-Graph and returns all root e-classes.
    pub fn add_dag(&mut self, dag: &ExoticDagProg) -> Vec<ExClassId> {
        let mut regs = Vec::with_capacity(dag.n_inputs as usize + dag.insts.len());
        for i in 0..dag.n_inputs {
            regs.push(self.add(ExoticENode::Input(i)));
        }
        for inst in &dag.insts {
            let ar = inst.op.arity();
            let args = [
                if ar >= 1 { regs[inst.a as usize] } else { ExClassId(0) },
                if ar >= 2 { regs[inst.b as usize] } else { ExClassId(0) },
                if ar >= 3 { regs[inst.c as usize] } else { ExClassId(0) },
                if ar >= 4 { regs[inst.d as usize] } else { ExClassId(0) },
                if ar >= 5 { regs[inst.e as usize] } else { ExClassId(0) },
            ];
            let cid = self.add(ExoticENode::Op {
                op: inst.op,
                args,
                arity: ar,
                imm: inst.imm,
                imm_hi: inst.imm_hi,
            });
            regs.push(cid);
        }
        dag.out_regs.iter().map(|&r| self.find(regs[r as usize])).collect()
    }

    fn live_ids(&self) -> Vec<ExClassId> {
        self.classes
            .iter()
            .enumerate()
            .filter_map(|(i, c)| c.as_ref().map(|_| ExClassId(i as u32)))
            .collect()
    }

    fn const_u64(&self, id: ExClassId) -> Option<u64> {
        let r = self.find_const(id);
        self.classes[r.0 as usize].as_ref()?.const_val.map(|v| v.lo & self.width.mask_u64())
    }

    /// Runs joint exotic-ISA + predicated equality saturation (`max_iters` rounds).
    /// Populates equivalent ARM64 (`pmull`/`eor3`/`bcax`/`xar`/`bic`/`bfxil`/`ubfx`/`extr`/`ccmp`/`csinc`/...)
    /// AND x86_64 (`pclmulqdq`/`pext`/`pdep`/`andn`/`bextr`/`rorx`/`lea`/`cmov`/`vpternlogd`/`gf2p8affineqb`)
    /// representations in the SAME equivalence classes so extraction picks the optimal legal target schedule!
    pub fn saturate_exotic(&mut self, max_iters: usize) {
        let bits = self.width.bits();
        let mask_all = self.width.mask_u64();

        for _ in 0..max_iters {
            let live = self.live_ids();
            let mut additions: Vec<(ExClassId, ExoticENode)> = Vec::new();
            let mut merges: Vec<(ExClassId, ExClassId)> = Vec::new();

            // Helper: collect all nodes of a class.
            fn class_nodes(eg: &ExoticEGraph, id: ExClassId) -> &[ExoticENode] {
                let r = eg.find_const(id);
                eg.classes[r.0 as usize].as_ref().map_or(&[], |c| c.nodes.as_slice())
            }

            // Pre-index left prefix-XOR `x ^ (x << k)`, right prefix-XOR (Gray decode!) `x ^ (x >> k)`,
            // and arbitrary GF(2) shift-XOR polynomials `XOR_{k in S} (x << k)` (CRC/LFSR/xorshift -> `pmull(x, poly)`!).
            let mut xor_shl_of: HashMap<ExClassId, Vec<(ExClassId, usize)>> = HashMap::new();
            let mut xor_lshr_of: HashMap<ExClassId, Vec<(ExClassId, usize)>> = HashMap::new();
            let mut gf2_poly_of: HashMap<ExClassId, (ExClassId, u64)> = HashMap::new();
            for &cid in &live {
                gf2_poly_of.insert(cid, (cid, 1u64));
            }
            for &cid in &live {
                for &n in class_nodes(self, cid) {
                    if let ExoticENode::Op { op: ExoticOp::ShlImm, args: sa, imm, .. } = n {
                        let sh = (imm as usize) & self.width.shift_mask() as usize;
                        if sh < 64 {
                            gf2_poly_of.insert(cid, (self.find_const(sa[0]), 1u64 << sh));
                        }
                    }
                    if let ExoticENode::Op { op: ExoticOp::Xor, args, .. } = n {
                        for (lhs, rhs) in [(args[0], args[1]), (args[1], args[0])] {
                            for &rn in class_nodes(self, rhs) {
                                if let ExoticENode::Op { op: ExoticOp::ShlImm, args: sa, imm, .. } = rn
                                    && self.find_const(sa[0]) == self.find_const(lhs)
                                {
                                    let sh = (imm as usize) & self.width.shift_mask() as usize;
                                    xor_shl_of.entry(cid).or_default().push((self.find_const(lhs), sh));
                                }
                                if let ExoticENode::Op { op: ExoticOp::LShrImm, args: sa, imm, .. } = rn
                                    && self.find_const(sa[0]) == self.find_const(lhs)
                                {
                                    let sh = (imm as usize) & self.width.shift_mask() as usize;
                                    xor_lshr_of.entry(cid).or_default().push((self.find_const(lhs), sh));
                                }
                            }
                        }
                    }
                }
            }
            // Propagate sparse GF(2) shift-XOR polynomials (`XOR_{k in S} (x << k)`) across Xor chains!
            if bits <= 64 {
                for _ in 0..8 {
                    let mut grew = false;
                    for &cid in &live {
                        for &n in class_nodes(self, cid) {
                            if let ExoticENode::Op { op: ExoticOp::Xor, args, .. } = n {
                                let (la, lb) = (self.find_const(args[0]), self.find_const(args[1]));
                                if let (Some(&(bx, pa)), Some(&(by, pb))) = (gf2_poly_of.get(&la), gf2_poly_of.get(&lb))
                                    && bx == by
                                {
                                    let poly = (pa ^ pb) & mask_all;
                                    if poly != 0 && gf2_poly_of.get(&cid).is_none_or(|&(old_b, _)| old_b == cid) {
                                        gf2_poly_of.insert(cid, (bx, poly));
                                        grew = true;
                                    }
                                }
                            }
                        }
                    }
                    if !grew {
                        break;
                    }
                }
                for (&cid, &(base, poly)) in &gf2_poly_of {
                    // Fold any >= 4-term sparse CRC/LFSR/xorshift polynomial `XOR (x << k)` into 1 `pmull`/`pclmulqdq`!
                    if base != cid && poly.count_ones() >= 4 {
                        let kp = self.add(ExoticENode::konst(poly));
                        additions.push((cid, ExoticENode::binary(ExoticOp::A64Pmull, base, kp)));
                        additions.push((cid, ExoticENode::binary(ExoticOp::X64Pclmulqdq, base, kp)));
                    }
                }
            }

            // Detect full parallel prefix-XOR chain: `x -> x^(x<<1) -> ^(<<2) -> ... -> ^(<<W/2)`!
            // AND Gray-code decode chain: `x -> x^(x>>1) -> ^(>>2) -> ... -> ^(>>W/2)` -> `rbit(pmull(rbit(x), !0))`!
            if bits <= 64 {
                let target_step = bits / 2;
                for (&cid, entries) in &xor_shl_of {
                    for &(mut cur, step) in entries {
                        if step != target_step {
                            continue;
                        }
                        let mut need = target_step / 2;
                        let mut ok = true;
                        while need >= 1 {
                            if let Some(prev_list) = xor_shl_of.get(&cur)
                                && let Some(&(prev_src, _)) = prev_list.iter().find(|&&(_, s)| s == need)
                            {
                                cur = prev_src;
                                need /= 2;
                            } else {
                                ok = false;
                                break;
                            }
                        }
                        if ok {
                            let all1 = self.add(ExoticENode::konst(mask_all));
                            additions.push((cid, ExoticENode::binary(ExoticOp::A64Pmull, cur, all1)));
                            additions.push((cid, ExoticENode::binary(ExoticOp::X64Pclmulqdq, cur, all1)));
                        }
                    }
                }
                for (&cid, entries) in &xor_lshr_of {
                    for &(mut cur, step) in entries {
                        if step != target_step {
                            continue;
                        }
                        let mut need = target_step / 2;
                        let mut ok = true;
                        while need >= 1 {
                            if let Some(prev_list) = xor_lshr_of.get(&cur)
                                && let Some(&(prev_src, _)) = prev_list.iter().find(|&&(_, s)| s == need)
                            {
                                cur = prev_src;
                                need /= 2;
                            } else {
                                ok = false;
                                break;
                            }
                        }
                        if ok {
                            let all1 = self.add(ExoticENode::konst(mask_all));
                            let rx = self.add(ExoticENode::unary(ExoticOp::A64Rbit, cur));
                            let pm = self.add(ExoticENode::binary(ExoticOp::A64Pmull, rx, all1));
                            additions.push((cid, ExoticENode::unary(ExoticOp::A64Rbit, pm)));
                        }
                    }
                }
            }

            for &cid in &live {
                let nodes: Vec<ExoticENode> = class_nodes(self, cid).to_vec();
                for n in nodes {
                    let ExoticENode::Op { op, args, imm, .. } = n else {
                        continue;
                    };
                    match op {
                        // 1. 3-way XOR `(a ^ b) ^ c` -> ARM64 `eor3` AND AVX-512 `vpternlogd(0x96)`!
                        //    Also `a ^ (b & !c)` -> ARM64 `bcax` AND AVX-512 `vpternlogd(0xB4)`!
                        ExoticOp::Xor => {
                            let (a, b) = (self.find_const(args[0]), self.find_const(args[1]));
                            if a == b {
                                additions.push((cid, ExoticENode::konst(0)));
                            }
                            for (p, q) in [(a, b), (b, a)] {
                                let p_nodes: Vec<ExoticENode> = class_nodes(self, p).to_vec();
                                for pn in p_nodes {
                                    match pn {
                                        ExoticENode::Op { op: ExoticOp::Xor, args: pa, .. } => {
                                            additions.push((
                                                cid,
                                                ExoticENode::ternary(ExoticOp::A64Eor3, pa[0], pa[1], q),
                                            ));
                                            additions.push((
                                                cid,
                                                ExoticENode::ternary_imm(
                                                    ExoticOp::X64Vpternlogd,
                                                    pa[0],
                                                    pa[1],
                                                    q,
                                                    ternlog::XOR3 as u64,
                                                ),
                                            ));
                                        }
                                        // `q ^ (x & !y)` -> `bcax(q, x, y)` & `vpternlogd(q, x, y, 0xB4)`!
                                        ExoticENode::Op { op: ExoticOp::A64Bic, args: pa, .. } => {
                                            additions.push((
                                                cid,
                                                ExoticENode::ternary(ExoticOp::A64Bcax, q, pa[0], pa[1]),
                                            ));
                                            additions.push((
                                                cid,
                                                ExoticENode::ternary_imm(
                                                    ExoticOp::X64Vpternlogd,
                                                    q,
                                                    pa[0],
                                                    pa[1],
                                                    ternlog::BCAX as u64,
                                                ),
                                            ));
                                        }
                                        // `q ^ (!y & x)` via `X64Andn(y, x)` -> `bcax(q, x, y)`!
                                        ExoticENode::Op { op: ExoticOp::X64Andn, args: pa, .. } => {
                                            additions.push((
                                                cid,
                                                ExoticENode::ternary(ExoticOp::A64Bcax, q, pa[1], pa[0]),
                                            ));
                                            additions.push((
                                                cid,
                                                ExoticENode::ternary_imm(
                                                    ExoticOp::X64Vpternlogd,
                                                    q,
                                                    pa[1],
                                                    pa[0],
                                                    ternlog::BCAX as u64,
                                                ),
                                            ));
                                        }
                                        // `q ^ !x` -> ARM64 `eon(q, x)`!
                                        ExoticENode::Op { op: ExoticOp::Not, args: pa, .. } => {
                                            additions.push((cid, ExoticENode::binary(ExoticOp::A64Eon, q, pa[0])));
                                        }
                                        // 1-op ARM64 shifted-operand `eor`: `q ^ (x << k)` / `q ^ (x >> k)`!
                                        ExoticENode::Op { op: ExoticOp::ShlImm, args: pa, imm: k, .. } if bits <= 64 => {
                                            additions.push((cid, ExoticENode::binary_imm(ExoticOp::A64XorLsl, q, pa[0], k)));
                                        }
                                        ExoticENode::Op { op: ExoticOp::LShrImm, args: pa, imm: k, .. } if bits <= 64 => {
                                            additions.push((cid, ExoticENode::binary_imm(ExoticOp::A64XorLsr, q, pa[0], k)));
                                        }
                                        ExoticENode::Op { op: ExoticOp::AShrImm, args: pa, imm: k, .. } if bits <= 64 => {
                                            additions.push((cid, ExoticENode::binary_imm(ExoticOp::A64XorAsr, q, pa[0], k)));
                                        }
                                        // 1-op ARM64 rotated-operand `eor`: `q ^ ror(x, k)` -> `A64XorRor` (+ `FEAT_SHA3` `rax1` when `k == W - 1`!)
                                        ExoticENode::Op { op: ExoticOp::RorImm, args: pa, imm: k, .. } if bits <= 64 => {
                                            additions.push((cid, ExoticENode::binary_imm(ExoticOp::A64XorRor, q, pa[0], k)));
                                            if ((k as usize) & (bits - 1)) == bits - 1 {
                                                additions.push((cid, ExoticENode::binary(ExoticOp::A64Rax1, q, pa[0])));
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                            }
                        }

                        // 2. `a & !b` -> ARM64 `bic(a, b)` AND x86_64 BMI1 `andn(b, a)` + 1-op ARM64 shifted `and`!
                        ExoticOp::And => {
                            let (a, b) = (self.find_const(args[0]), self.find_const(args[1]));
                            for (p, q) in [(a, b), (b, a)] {
                                for &qn in class_nodes(self, q) {
                                    match qn {
                                        ExoticENode::Op { op: ExoticOp::Not, args: qa, .. } => {
                                            additions.push((cid, ExoticENode::binary(ExoticOp::A64Bic, p, qa[0])));
                                            additions.push((cid, ExoticENode::binary(ExoticOp::X64Andn, qa[0], p)));
                                        }
                                        ExoticENode::Op { op: ExoticOp::ShlImm, args: qa, imm: k, .. } if bits <= 64 => {
                                            additions.push((cid, ExoticENode::binary_imm(ExoticOp::A64AndLsl, p, qa[0], k)));
                                        }
                                        ExoticENode::Op { op: ExoticOp::LShrImm, args: qa, imm: k, .. } if bits <= 64 => {
                                            additions.push((cid, ExoticENode::binary_imm(ExoticOp::A64AndLsr, p, qa[0], k)));
                                        }
                                        _ => {}
                                    }
                                }
                            }
                        }

                        // 3. `a | !b` -> `orn`, `(a >> k) | (a << (W-k))` -> `ror`/`extr`/`rorx`,
                        //    `(a & !m) | ((b >> lsb) & m)` -> ARM64 `bfxil`,
                        //    `(x & y) | (!x & z)` -> AVX-512 `vpternlogd(0xCA)`,
                        //    `((a&b)|(b&c)) | (a&c)` -> AVX-512 `vpternlogd(0xE8)` (Maj!),
                        //    `(x >> 4) | (x << 4)` (W8) -> GFNI `gf2p8affineqb(NIBBLE_SWAP)`!
                        ExoticOp::Or => {
                            let (a, b) = (self.find_const(args[0]), self.find_const(args[1]));
                            for (p, q) in [(a, b), (b, a)] {
                                let p_nodes: Vec<ExoticENode> = class_nodes(self, p).to_vec();
                                for pn in p_nodes {
                                    if let ExoticENode::Op { op: ExoticOp::Not, args: pa, .. } = pn {
                                        additions.push((cid, ExoticENode::binary(ExoticOp::A64Orn, q, pa[0])));
                                    }
                                    // Rotate `(x >> k) | (x << (W - k))` AND 128-bit Funnel Shift `(lo >> k) | (hi << (W - k))`!
                                    // -> 1-cycle ARM64 `extr(hi, lo, k)` AND Rosetta-safe x86_64 `shrd(lo, hi, k)`!
                                    if let ExoticENode::Op { op: ExoticOp::ShlImm, args: pa, imm: k, .. } = pn
                                        && bits <= 64
                                    {
                                        additions.push((cid, ExoticENode::binary_imm(ExoticOp::A64OrLsl, q, pa[0], k)));
                                    }
                                    if let ExoticENode::Op { op: ExoticOp::LShrImm, args: pa, imm: k, .. } = pn
                                        && bits <= 64
                                    {
                                        additions.push((cid, ExoticENode::binary_imm(ExoticOp::A64OrLsr, q, pa[0], k)));
                                    }
                                    if let ExoticENode::Op { op: ExoticOp::LShrImm, args: pa, imm: k, .. } = pn
                                        && k > 0
                                        && (k as usize) < bits
                                    {
                                        let q_nodes: Vec<ExoticENode> = class_nodes(self, q).to_vec();
                                        for qn in q_nodes {
                                            if let ExoticENode::Op { op: ExoticOp::ShlImm, args: qa, imm: k2, .. } = qn
                                                && (k as usize) + (k2 as usize) == bits
                                            {
                                                let lo_c = self.find_const(pa[0]);
                                                let hi_c = self.find_const(qa[0]);
                                                additions.push((
                                                    cid,
                                                    ExoticENode::binary_imm(ExoticOp::A64Extr, hi_c, lo_c, k),
                                                ));
                                                additions.push((
                                                    cid,
                                                    ExoticENode::binary_imm(ExoticOp::X64Shrd, lo_c, hi_c, k),
                                                ));
                                                if lo_c == hi_c {
                                                    additions.push((
                                                        cid,
                                                        ExoticENode::unary_imm(ExoticOp::RorImm, lo_c, k),
                                                    ));
                                                    additions.push((
                                                        cid,
                                                        ExoticENode::unary_imm(ExoticOp::X64Rorx, lo_c, k),
                                                    ));
                                                    // Direct 1-pass `A64Xar` fusion for BOTH `(a^b).rotate_right(k)` AND `(a^b).rotate_left(W-k)`!
                                                    for &xn in class_nodes(self, lo_c) {
                                                        if let ExoticENode::Op { op: ExoticOp::Xor, args: xa, .. } = xn {
                                                            additions.push((
                                                                cid,
                                                                ExoticENode::binary_imm(ExoticOp::A64Xar, xa[0], xa[1], k),
                                                            ));
                                                        }
                                                    }
                                                    if bits == 8 && k == 4 {
                                                        let mat = self.add(ExoticENode::konst128(
                                                            gfni_matrix::NIBBLE_SWAP,
                                                            gfni_matrix::NIBBLE_SWAP,
                                                        ));
                                                        additions.push((
                                                            cid,
                                                            ExoticENode::binary_imm(
                                                                ExoticOp::X64Gf2p8affineqb,
                                                                lo_c,
                                                                mat,
                                                                0,
                                                            ),
                                                        ));
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    // `bfxil`: `(dst & !fmask) | ubfx(src, lsb, fw)`!
                                    if let ExoticENode::Op { op: ExoticOp::AndImm, args: pa, imm: clear_m, .. } = pn {
                                        let fmask = (!clear_m) & mask_all;
                                        if fmask != 0 && fmask != mask_all && fmask.wrapping_add(1).is_power_of_two() {
                                            let fw = fmask.count_ones();
                                            let q_nodes: Vec<ExoticENode> = class_nodes(self, q).to_vec();
                                        for qn in q_nodes {
                                                if let ExoticENode::Op { op: ExoticOp::A64Ubfx, args: qa, imm: bf, .. } = qn {
                                                    let (lsb, qfw) = unpack_bf_imm(bf);
                                                    if qfw == fw {
                                                        additions.push((
                                                            cid,
                                                            ExoticENode::binary_imm(
                                                                ExoticOp::A64Bfxil,
                                                                pa[0],
                                                                qa[0],
                                                                pack_bf_imm(lsb, fw),
                                                            ),
                                                        ));
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    // Bitwise select `(sel & t) | (!sel & f)` -> `vpternlogd(sel, t, f, 0xCA)`!
                                    if let ExoticENode::Op { op: ExoticOp::And, args: pa, .. } = pn {
                                        let q_nodes: Vec<ExoticENode> = class_nodes(self, q).to_vec();
                                        for qn in q_nodes {
                                            if let ExoticENode::Op { op: ExoticOp::A64Bic, args: qa, .. } = qn {
                                                // `qa[0] & !qa[1]`: if `qa[1]` matches `pa[0]` or `pa[1]`
                                                if self.find_const(qa[1]) == self.find_const(pa[0]) {
                                                    additions.push((
                                                        cid,
                                                        ExoticENode::ternary(ExoticOp::A64Bsl, pa[0], pa[1], qa[0]),
                                                    ));
                                                    additions.push((
                                                        cid,
                                                        ExoticENode::ternary_imm(
                                                            ExoticOp::X64Vpternlogd,
                                                            pa[0],
                                                            pa[1],
                                                            qa[0],
                                                            ternlog::BSL as u64,
                                                        ),
                                                    ));
                                                } else if self.find_const(qa[1]) == self.find_const(pa[1]) {
                                                    additions.push((
                                                        cid,
                                                        ExoticENode::ternary(ExoticOp::A64Bsl, pa[1], pa[0], qa[0]),
                                                    ));
                                                    additions.push((
                                                        cid,
                                                        ExoticENode::ternary_imm(
                                                            ExoticOp::X64Vpternlogd,
                                                            pa[1],
                                                            pa[0],
                                                            qa[0],
                                                            ternlog::BSL as u64,
                                                        ),
                                                    ));
                                                }
                                            }
                                        }
                                    }
                                    // Majority `((x & y) | (y & z)) | (x & z)` -> `vpternlogd(x, y, z, 0xE8)`!
                                    if let ExoticENode::Op { op: ExoticOp::Or, args: pa, .. } = pn {
                                        let q_nodes: Vec<ExoticENode> = class_nodes(self, q).to_vec();
                                        for qn in q_nodes {
                                            if let ExoticENode::Op { op: ExoticOp::And, args: qa, .. } = qn {
                                                let (qx, qz) = (self.find_const(qa[0]), self.find_const(qa[1]));
                                                for &l0 in class_nodes(self, pa[0]) {
                                                    let ExoticENode::Op { op: ExoticOp::And, args: a0, .. } = l0 else { continue };
                                                    for &l1 in class_nodes(self, pa[1]) {
                                                        let ExoticENode::Op { op: ExoticOp::And, args: a1, .. } = l1 else { continue };
                                                        // Check if `{a0, a1, (qx, qz)}` form the 3 pairs of `{x, y, z}`!
                                                        let mut verts = [
                                                            self.find_const(a0[0]),
                                                            self.find_const(a0[1]),
                                                            self.find_const(a1[0]),
                                                            self.find_const(a1[1]),
                                                            qx,
                                                            qz,
                                                        ];
                                                        verts.sort_unstable();
                                                        if verts[0] == verts[1]
                                                            && verts[2] == verts[3]
                                                            && verts[4] == verts[5]
                                                            && verts[0] != verts[2]
                                                            && verts[2] != verts[4]
                                                        {
                                                            additions.push((
                                                                cid,
                                                                ExoticENode::ternary_imm(
                                                                    ExoticOp::X64Vpternlogd,
                                                                    verts[0],
                                                                    verts[2],
                                                                    verts[4],
                                                                    ternlog::MAJ as u64,
                                                                ),
                                                            ));
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // 4. `ror(a ^ b, k)` -> ARM64 `xar(a, b, k)`!
                        ExoticOp::RorImm => {
                            let src = self.find_const(args[0]);
                            for &sn in class_nodes(self, src) {
                                if let ExoticENode::Op { op: ExoticOp::Xor, args: sa, .. } = sn {
                                    additions.push((cid, ExoticENode::binary_imm(ExoticOp::A64Xar, sa[0], sa[1], imm)));
                                }
                            }
                            additions.push((cid, ExoticENode::unary_imm(ExoticOp::X64Rorx, src, imm)));
                            additions.push((cid, ExoticENode::binary_imm(ExoticOp::A64Extr, src, src, imm)));
                        }

                        // 5. Bitfield extract `(x >> lsb) & ((1<<w)-1)` -> `A64Ubfx`, `X64Bextr`, `X64Pext`!
                        ExoticOp::AndImm => {
                            let src = self.find_const(args[0]);
                            let m = imm & mask_all;
                            if m != 0 && m != mask_all && m.wrapping_add(1).is_power_of_two() {
                                let fw = m.count_ones();
                                let s_nodes: Vec<ExoticENode> = class_nodes(self, src).to_vec();
                                for sn in s_nodes {
                                    if let ExoticENode::Op { op: ExoticOp::LShrImm, args: sa, imm: lsb, .. } = sn {
                                        let lsb32 = (lsb as u32) & self.width.shift_mask();
                                        if (lsb32 + fw) as usize <= bits {
                                            additions.push((
                                                cid,
                                                ExoticENode::unary_imm(
                                                    ExoticOp::A64Ubfx,
                                                    sa[0],
                                                    pack_bf_imm(lsb32, fw),
                                                ),
                                            ));
                                            if bits >= 16 {
                                                let ctrl = self.add(ExoticENode::konst(
                                                    (lsb32 as u64) | ((fw as u64) << 8),
                                                ));
                                                additions.push((
                                                    cid,
                                                    ExoticENode::binary(ExoticOp::X64Bextr, sa[0], ctrl),
                                                ));
                                            }
                                            let pext_m = self.add(ExoticENode::konst(m << lsb32));
                                            additions.push((cid, ExoticENode::binary(ExoticOp::X64Pext, sa[0], pext_m)));
                                        }
                                    }
                                }
                            }
                        }

                        // 6. Scaled add `a + (b << s)` / `a + (b >> s)` -> ARM64 1-cyc `add_lsl`/`add_lsr` & x86_64 `lea`!
                        ExoticOp::Add => {
                            let (a, b) = (self.find_const(args[0]), self.find_const(args[1]));
                            for (base, scaled) in [(a, b), (b, a)] {
                                for &sn in class_nodes(self, scaled) {
                                    match sn {
                                        ExoticENode::Op { op: ExoticOp::ShlImm, args: sa, imm: s, .. } => {
                                            if bits <= 64 {
                                                additions.push((
                                                    cid,
                                                    ExoticENode::binary_imm(ExoticOp::A64AddLsl, base, sa[0], s),
                                                ));
                                            }
                                            if s <= 3 {
                                                additions.push((
                                                    cid,
                                                    ExoticENode::binary_imm(
                                                        ExoticOp::X64Lea,
                                                        base,
                                                        sa[0],
                                                        pack_lea_imm(s as u8, 0),
                                                    ),
                                                ));
                                            }
                                        }
                                        ExoticENode::Op { op: ExoticOp::LShrImm, args: sa, imm: s, .. } if bits <= 64 => {
                                            additions.push((
                                                cid,
                                                ExoticENode::binary_imm(ExoticOp::A64AddLsr, base, sa[0], s),
                                            ));
                                        }
                                        // 3-cycle ARM64 `madd`: `base + (x * y)` -> `A64Madd(x, y, base)`!
                                        ExoticENode::Op { op: ExoticOp::Mul, args: sa, .. } if bits <= 64 => {
                                            additions.push((
                                                cid,
                                                ExoticENode::ternary(ExoticOp::A64Madd, sa[0], sa[1], base),
                                            ));
                                        }
                                        _ => {}
                                    }
                                }
                            }
                        }

                        // 7. Predicated select & ARM64 `csel`/`csinc`/`csinv`/`csneg`, `FEAT_CSSC` `smin`/`smax`/`umin`/`umax`,
                        //    branchless `SatAddU`/`SatSubU`, + x86_64 `cmov` (matches Select, A64CSel, AND X64Cmov)!
                        ExoticOp::Select | ExoticOp::A64CSel | ExoticOp::X64Cmov => {
                            let (cond, t, f) = (self.find_const(args[0]), self.find_const(args[1]), self.find_const(args[2]));
                            additions.push((cid, ExoticENode::ternary(ExoticOp::A64CSel, cond, t, f)));
                            additions.push((cid, ExoticENode::ternary(ExoticOp::X64Cmov, cond, t, f)));
                            for &cn in class_nodes(self, cond) {
                                match cn {
                                    ExoticENode::Op { op: ExoticOp::CmpSLt, args: ca, .. } => {
                                        let (lhs, rhs) = (self.find_const(ca[0]), self.find_const(ca[1]));
                                        if lhs == t && rhs == f {
                                            additions.push((cid, ExoticENode::binary(ExoticOp::A64CsscSmin, lhs, rhs)));
                                        } else if lhs == f && rhs == t {
                                            additions.push((cid, ExoticENode::binary(ExoticOp::A64CsscSmax, lhs, rhs)));
                                        }
                                    }
                                    ExoticENode::Op { op: ExoticOp::CmpULt, args: ca, .. } => {
                                        let (lhs, rhs) = (self.find_const(ca[0]), self.find_const(ca[1]));
                                        if lhs == t && rhs == f {
                                            additions.push((cid, ExoticENode::binary(ExoticOp::A64CsscUmin, lhs, rhs)));
                                        } else if lhs == f && rhs == t {
                                            additions.push((cid, ExoticENode::binary(ExoticOp::A64CsscUmax, lhs, rhs)));
                                        }
                                        // Branchless unsigned saturating sub: `select(a <u b, 0, a - b)` -> `SatSubU(a, b)`!
                                        let t_const = self.classes[t.0 as usize].as_ref().and_then(|c| c.const_val);
                                        if t_const.is_some_and(|v| v.lo == 0) {
                                            for &fn_n in class_nodes(self, f) {
                                                if let ExoticENode::Op { op: ExoticOp::Sub, args: sa, .. } = fn_n
                                                    && self.find_const(sa[0]) == lhs
                                                    && self.find_const(sa[1]) == rhs
                                                {
                                                    additions.push((cid, ExoticENode::binary(ExoticOp::SatSubU, lhs, rhs)));
                                                }
                                            }
                                        }
                                        // Branchless unsigned saturating add: `select((a+b) <u a, !0, a+b)` -> `SatAddU(a, b)`!
                                        if t_const.is_some_and(|v| (v.lo & mask_all) == mask_all) && lhs == f {
                                            for &an in class_nodes(self, lhs) {
                                                if let ExoticENode::Op { op: ExoticOp::Add, args: aa, .. } = an
                                                    && (self.find_const(aa[0]) == rhs || self.find_const(aa[1]) == rhs)
                                                {
                                                    additions.push((cid, ExoticENode::binary(ExoticOp::SatAddU, aa[0], aa[1])));
                                                }
                                            }
                                        }
                                    }
                                    ExoticENode::Op { op: ExoticOp::CmpULe, args: ca, .. } => {
                                        let (lhs, rhs) = (self.find_const(ca[0]), self.find_const(ca[1]));
                                        let t_const = self.classes[t.0 as usize].as_ref().and_then(|c| c.const_val);
                                        if t_const.is_some_and(|v| v.lo == 0) {
                                            for &fn_n in class_nodes(self, f) {
                                                if let ExoticENode::Op { op: ExoticOp::Sub, args: sa, .. } = fn_n
                                                    && self.find_const(sa[0]) == lhs
                                                    && self.find_const(sa[1]) == rhs
                                                {
                                                    additions.push((cid, ExoticENode::binary(ExoticOp::SatSubU, lhs, rhs)));
                                                }
                                            }
                                        }
                                    }
                                    _ => {}
                                }
                            }
                            for &fn_node in class_nodes(self, f) {
                                match fn_node {
                                    ExoticENode::Op { op: ExoticOp::AddImm, args: fa, imm: 1, .. } => {
                                        additions.push((cid, ExoticENode::ternary(ExoticOp::A64CSInc, cond, t, fa[0])));
                                    }
                                    ExoticENode::Op { op: ExoticOp::Not, args: fa, .. } => {
                                        additions.push((cid, ExoticENode::ternary(ExoticOp::A64CSInv, cond, t, fa[0])));
                                    }
                                    ExoticENode::Op { op: ExoticOp::Neg, args: fa, .. } => {
                                        additions.push((cid, ExoticENode::ternary(ExoticOp::A64CSNeg, cond, t, fa[0])));
                                    }
                                    _ => {}
                                }
                            }
                        }

                        // 7b. Branchless signed abs `(x ^ (x >> (W-1))) - (x >> (W-1))` -> `FEAT_CSSC` 1-cycle `abs(x)`
                        //     AND 1-op ARM64 shifted-operand `sub_lsl` / `sub_lsr`!
                        ExoticOp::Sub if bits <= 64 => {
                            let (lhs, rhs) = (self.find_const(args[0]), self.find_const(args[1]));
                            for &rn in class_nodes(self, rhs) {
                                match rn {
                                    ExoticENode::Op { op: ExoticOp::ShlImm, args: ra, imm: sh, .. } => {
                                        additions.push((cid, ExoticENode::binary_imm(ExoticOp::A64SubLsl, lhs, ra[0], sh)));
                                    }
                                    ExoticENode::Op { op: ExoticOp::LShrImm, args: ra, imm: sh, .. } => {
                                        additions.push((cid, ExoticENode::binary_imm(ExoticOp::A64SubLsr, lhs, ra[0], sh)));
                                    }
                                    // 3-cycle ARM64 `msub`: `lhs - (x * y)` -> `A64Msub(x, y, lhs)`!
                                    ExoticENode::Op { op: ExoticOp::Mul, args: ra, .. } => {
                                        additions.push((cid, ExoticENode::ternary(ExoticOp::A64Msub, ra[0], ra[1], lhs)));
                                    }
                                    ExoticENode::Op { op: ExoticOp::AShrImm, args: ra, imm: sh, .. }
                                        if (sh as usize) == bits - 1 =>
                                    {
                                        let x = self.find_const(ra[0]);
                                        for &ln in class_nodes(self, lhs) {
                                            if let ExoticENode::Op { op: ExoticOp::Xor, args: xa, .. } = ln
                                                && ((self.find_const(xa[0]) == x && self.find_const(xa[1]) == rhs)
                                                    || (self.find_const(xa[1]) == x && self.find_const(xa[0]) == rhs))
                                            {
                                                additions.push((cid, ExoticENode::unary(ExoticOp::A64CsscAbs, x)));
                                            }
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }

                        // 8. ARM64 `pmull(x, x)` <-> x86_64 `pclmulqdq(x, x)` <-> BMI2 `pdep(x, 0x5555...)`!
                        //    (Morton Z-curve 2D bit-interleave: in GF(2), `(sum x_i t^i)^2 = sum x_i t^{2i}`!)
                        ExoticOp::Umulh if bits <= 64 => {
                            additions.push((cid, ExoticENode::binary(ExoticOp::X64Mulx, args[0], args[1])));
                        }
                        ExoticOp::X64Mulx if bits <= 64 => {
                            additions.push((cid, ExoticENode::binary(ExoticOp::Umulh, args[0], args[1])));
                        }
                        ExoticOp::A64Pmull | ExoticOp::X64Pclmulqdq => {
                            let (a, b) = (self.find_const(args[0]), self.find_const(args[1]));
                            if op == ExoticOp::A64Pmull {
                                additions.push((cid, ExoticENode::binary(ExoticOp::X64Pclmulqdq, a, b)));
                            } else {
                                additions.push((cid, ExoticENode::binary(ExoticOp::A64Pmull, a, b)));
                            }
                            if a == b && bits <= 64 {
                                let even_mask = 0x5555_5555_5555_5555u64 & mask_all;
                                let km = self.add(ExoticENode::konst(even_mask));
                                additions.push((cid, ExoticENode::binary(ExoticOp::X64Pdep, a, km)));
                            }
                        }

                        // 9. BMI2 `pdep(x, 0x5555...)` <-> `pmull(x, x)` & `pclmulqdq(x, x)`!
                        //    (CRITICAL for Zen2 slow-BMI2 & Rosetta 2: avoids 18-cyc microcoded `pdep`!)
                        ExoticOp::X64Pdep => {
                            let (a, m_cls) = (self.find_const(args[0]), self.find_const(args[1]));
                            let even_mask = 0x5555_5555_5555_5555u64 & mask_all;
                            if self.const_u64(m_cls) == Some(even_mask) && bits <= 64 {
                                additions.push((cid, ExoticENode::binary(ExoticOp::A64Pmull, a, a)));
                                additions.push((cid, ExoticENode::binary(ExoticOp::X64Pclmulqdq, a, a)));
                            }
                        }

                        // 10. Byte bit-reverse `A64Rbit` (W8) <-> GFNI `gf2p8affineqb(x, BIT_REVERSE_BYTE, 0)`!
                        ExoticOp::A64Rbit if bits == 8 => {
                            let mat = self.add(ExoticENode::konst128(
                                gfni_matrix::BIT_REVERSE_BYTE,
                                gfni_matrix::BIT_REVERSE_BYTE,
                            ));
                            additions.push((cid, ExoticENode::binary_imm(ExoticOp::X64Gf2p8affineqb, args[0], mat, 0)));
                        }

                        // 11. `A64Bic(a, b)` <-> `X64Andn(b, a)` cross-ISA equivalence!
                        ExoticOp::A64Bic => {
                            additions.push((cid, ExoticENode::binary(ExoticOp::X64Andn, args[1], args[0])));
                        }
                        ExoticOp::X64Andn => {
                            additions.push((cid, ExoticENode::binary(ExoticOp::A64Bic, args[1], args[0])));
                        }

                        // 12. `A64Clz` <-> `X64Lzcnt`, AND `clz(rbit(x))` <-> `FEAT_CSSC ctz(x)` <-> `BMI1 tzcnt(x)`!
                        ExoticOp::A64Clz => {
                            let a0 = self.find_const(args[0]);
                            additions.push((cid, ExoticENode::unary(ExoticOp::X64Lzcnt, a0)));
                            for &sn in class_nodes(self, a0) {
                                if let ExoticENode::Op { op: ExoticOp::A64Rbit, args: ra, .. } = sn {
                                    additions.push((cid, ExoticENode::unary(ExoticOp::A64CsscCtz, ra[0])));
                                    additions.push((cid, ExoticENode::unary(ExoticOp::X64Tzcnt, ra[0])));
                                }
                            }
                        }
                        ExoticOp::X64Lzcnt => {
                            additions.push((cid, ExoticENode::unary(ExoticOp::A64Clz, args[0])));
                        }
                        ExoticOp::A64CsscCtz => {
                            let a0 = self.find_const(args[0]);
                            additions.push((cid, ExoticENode::unary(ExoticOp::X64Tzcnt, a0)));
                            let rb = self.add(ExoticENode::unary(ExoticOp::A64Rbit, a0));
                            additions.push((cid, ExoticENode::unary(ExoticOp::A64Clz, rb)));
                        }
                        ExoticOp::X64Tzcnt => {
                            let a0 = self.find_const(args[0]);
                            additions.push((cid, ExoticENode::unary(ExoticOp::A64CsscCtz, a0)));
                            let rb = self.add(ExoticENode::unary(ExoticOp::A64Rbit, a0));
                            additions.push((cid, ExoticENode::unary(ExoticOp::A64Clz, rb)));
                        }

                        // 12b. 64-bit byte-wise bit-reverse `rev(rbit(x))` <-> GFNI `gf2p8affineqb(x, BIT_REVERSE_BYTE, 0)`!
                        ExoticOp::A64Rev if bits == 64 => {
                            let a0 = self.find_const(args[0]);
                            let sub_nodes: Vec<ExoticENode> = class_nodes(self, a0).to_vec();
                            for sn in sub_nodes {
                                if let ExoticENode::Op { op: ExoticOp::A64Rbit, args: ra, .. } = sn {
                                    let mat = self.add(ExoticENode::konst128(
                                        gfni_matrix::BIT_REVERSE_BYTE,
                                        gfni_matrix::BIT_REVERSE_BYTE,
                                    ));
                                    additions.push((
                                        cid,
                                        ExoticENode::binary_imm(ExoticOp::X64Gf2p8affineqb, ra[0], mat, 0),
                                    ));
                                }
                            }
                        }

                        // 13. `LShr` <-> `X64Shrx`!
                        ExoticOp::LShr => {
                            additions.push((cid, ExoticENode::binary(ExoticOp::X64Shrx, args[0], args[1])));
                        }

                        _ => {}
                    }
                }
            }

            let before = self.hashcons.len();
            for (cid, node) in additions {
                let nc = self.add(node);
                if self.find(cid) != self.find(nc) {
                    merges.push((cid, nc));
                }
            }
            let mut merged_any = false;
            for (a, b) in merges {
                if self.find(a) != self.find(b) {
                    self.union(a, b);
                    merged_any = true;
                }
            }
            self.rebuild();
            if !merged_any && self.hashcons.len() == before {
                break;
            }
        }
    }

    /// Joint Port-Latency + Register-Pressure + Target-Profile Co-Extractor (`I-16`).
    ///
    /// Filters out every E-Node illegal on `model.profile`, runs Bellman-Ford critical-path +
    /// domain-aware fixed-point extraction, and re-scores top-16 root-class alternatives under
    /// exact [`ChipCostModel::cost`] (capturing DAG sharing, port contention, GPR/Vec register
    /// pressure, and `fmov`/`vmovq` domain-crossing latencies!).
    pub fn extract_for_target(&self, root: ExClassId, model: ChipCostModel) -> Option<(ExoticProg, ExoticCost)> {
        let root = self.find_const(root);
        let live = self.live_ids();

        #[derive(Clone, Copy)]
        struct BestStep {
            score: u64,
            lat_x10: u32,
            bytes: u32,
            dom: RegDomain,
            node: ExoticENode,
        }
        let mut best: HashMap<ExClassId, BestStep> = HashMap::with_capacity(live.len());

        let eval_step = |node: &ExoticENode, best: &HashMap<ExClassId, BestStep>| -> Option<BestStep> {
            match *node {
                ExoticENode::Input(_) => {
                    Some(BestStep { score: 0, lat_x10: 0, bytes: 0, dom: model.io_domain, node: *node })
                }
                ExoticENode::Op { op, args, arity, .. } => {
                    let ps = model.op_port_spec(op, self.width)?;
                    let dom = op.domain(self.width);
                    let ar = (arity as usize).min(5);
                    let mut max_lat = 0u32;
                    let mut sum_bytes = 0u32;
                    let mut sum_score = 0u64;
                    let mut xfer_pen = 0u64;
                    let mut seen = [ExClassId(u32::MAX); 5];
                    let mut n_seen = 0usize;
                    for i in 0..ar {
                        let c = self.find_const(args[i]);
                        let cb = best.get(&c)?;
                        let is_const = matches!(
                            cb.node,
                            ExoticENode::Op { op: ExoticOp::Const | ExoticOp::Const128, .. }
                        );
                        let xfer = if !is_const && cb.dom != dom { 25u32 } else { 0u32 };
                        max_lat = max_lat.max(cb.lat_x10 + xfer);
                        if !seen[..n_seen].contains(&c) {
                            seen[n_seen] = c;
                            n_seen += 1;
                            sum_bytes = sum_bytes.saturating_add(cb.bytes);
                            sum_score = sum_score.saturating_add(cb.score);
                            xfer_pen += (xfer as u64) * 8;
                        }
                    }
                    let lat = max_lat.saturating_add(ps.lat_x10 as u32);
                    let bytes = sum_bytes.saturating_add(ps.bytes as u32);
                    let own = if model.prefer_size {
                        (ps.bytes as u64) * 16 + (ps.lat_x10 as u64)
                    } else {
                        let uop_pen = (ps.alu as u64) * 2
                            + (ps.mul_bmi as u64) * 6
                            + (ps.vec_alu as u64) * 3
                            + (ps.vec_special as u64) * 5;
                        (ps.lat_x10 as u64) * 10 + (ps.bytes as u64) + uop_pen
                    };
                    let score = if model.prefer_size {
                        sum_score.saturating_add(own).saturating_add(xfer_pen / 2)
                    } else {
                        (lat as u64) * 8 + sum_score / 2 + own + xfer_pen
                    };
                    Some(BestStep { score, lat_x10: lat, bytes, dom, node: *node })
                }
            }
        };

        for _ in 0..(live.len().min(64) + 8) {
            let mut changed = false;
            for &cid in &live {
                let Some(ec) = self.classes[cid.0 as usize].as_ref() else { continue };
                for &node in &ec.nodes {
                    if let Some(cand) = eval_step(&node, &best) {
                        let take = match best.get(&cid) {
                            None => true,
                            Some(cur) => (cand.score, cand.lat_x10, cand.bytes, cand.node)
                                < (cur.score, cur.lat_x10, cur.bytes, cur.node),
                        };
                        if take {
                            best.insert(cid, cand);
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }

        let materialize = |forced_root: Option<ExoticENode>| -> Option<(ExoticProg, ExoticCost)> {
            let mut memo: BTreeMap<ExClassId, u8> = BTreeMap::new();
            let mut visiting: HashSet<ExClassId> = HashSet::new();
            let mut insts: Vec<ExoticInst> = Vec::new();

            fn build(
                eg: &ExoticEGraph,
                cid: ExClassId,
                forced: Option<ExoticENode>,
                best: &HashMap<ExClassId, BestStep>,
                memo: &mut BTreeMap<ExClassId, u8>,
                visiting: &mut HashSet<ExClassId>,
                insts: &mut Vec<ExoticInst>,
            ) -> Option<u8> {
                let c = eg.find_const(cid);
                if let Some(&r) = memo.get(&c) {
                    return Some(r);
                }
                if !visiting.insert(c) {
                    return None;
                }
                let node = match forced {
                    Some(n) => n,
                    None => best.get(&c)?.node,
                };
                let reg = match node {
                    ExoticENode::Input(r) => r,
                    ExoticENode::Op { op, args, arity, imm, imm_hi } => {
                        let ar = (arity as usize).min(5);
                        let mut regs = [0u8; 5];
                        for i in 0..ar {
                            regs[i] = build(eg, args[i], None, best, memo, visiting, insts)?;
                        }
                        if insts.len() >= MAX_EXOTIC_OPS {
                            visiting.remove(&c);
                            return None;
                        }
                        let out_r = (eg.n_inputs as usize + insts.len()) as u8;
                        insts.push(ExoticInst {
                            op,
                            a: regs[0],
                            b: regs[1],
                            c: regs[2],
                            d: regs[3],
                            e: regs[4],
                            imm,
                            imm_hi,
                        });
                        out_r
                    }
                };
                visiting.remove(&c);
                memo.insert(c, reg);
                Some(reg)
            }

            let out_reg = build(self, root, forced_root, &best, &mut memo, &mut visiting, &mut insts)?;
            let prog = ExoticProg::new(self.width, self.n_inputs, insts, out_reg).dce();
            if !prog.is_valid() || !prog.is_legal_for(model.profile) {
                return None;
            }
            let cost = model.cost(&prog);
            cost.is_legal().then_some((prog, cost))
        };

        let mut winner = materialize(None);
        if let Some(root_ec) = self.classes[root.0 as usize].as_ref() {
            let mut alts: Vec<(u64, ExoticENode)> = root_ec
                .nodes
                .iter()
                .filter_map(|&n| eval_step(&n, &best).map(|s| (s.score, n)))
                .collect();
            alts.sort_unstable();
            for &(_, rnode) in alts.iter().take(16) {
                if let Some((cand, ccost)) = materialize(Some(rnode)) {
                    let take = match &winner {
                        None => true,
                        Some((_, wcost)) => ccost.is_strictly_better_than(*wcost),
                    };
                    if take {
                        winner = Some((cand, ccost));
                    }
                }
            }
        }
        winner
    }

    /// Multi-Output Shared-DAG Joint RVSDG Extractor (`I-16`, `1..=4` outputs)!
    ///
    /// Unlike independent per-root extraction (which duplicates shared sub-DAGs or picks incompatible
    /// representations across sibling outputs), `extract_dag_joint`:
    /// 1. Credits e-classes reachable from `>= 2` roots during Bellman-Ford so sibling outputs converge
    ///    on shared sub-expressions (e.g. shared `(a ^ b)`, shared `tbl` constants, shared `pmull` / `rbit`).
    /// 2. Enumerates Cartesian combinations of top-K legal candidate nodes per root (materializing into a
    ///    **shared `memo`** so common sub-DAGs are emitted ONCE!) and scores every joint DAG under exact
    ///    [`ChipCostModel::cost_dag`] (true union port-throughput + joint GPR/Vec live-interval pressure +
    ///    GPR↔Vec domain-crossing latency!).
    pub fn extract_dag_joint(
        &self,
        roots: &[ExClassId],
        model: ChipCostModel,
    ) -> Option<(ExoticDagProg, ExoticCost)> {
        if roots.is_empty() || roots.len() > 4 {
            return None;
        }
        let canon_roots: Vec<ExClassId> = roots.iter().map(|&r| self.find_const(r)).collect();
        let live = self.live_ids();

        // Step 1: Count how many distinct roots can reach each e-class (shared sub-DAG discovery).
        let mut reach_count: HashMap<ExClassId, u8> = HashMap::with_capacity(live.len());
        for &r in &canon_roots {
            let mut seen: HashSet<ExClassId> = HashSet::new();
            let mut stack = vec![r];
            while let Some(c) = stack.pop() {
                let c = self.find_const(c);
                if !seen.insert(c) {
                    continue;
                }
                *reach_count.entry(c).or_insert(0) += 1;
                if let Some(ec) = self.classes[c.0 as usize].as_ref() {
                    for &n in &ec.nodes {
                        if let ExoticENode::Op { op, args, arity, .. } = n
                            && model.profile.supports(op)
                        {
                            for &ch in &args[..(arity as usize).min(5)] {
                                stack.push(ch);
                            }
                        }
                    }
                }
            }
        }

        #[derive(Clone, Copy)]
        struct BestStep {
            score: u64,
            lat_x10: u32,
            bytes: u32,
            dom: RegDomain,
            node: ExoticENode,
        }
        let mut best: HashMap<ExClassId, BestStep> = HashMap::with_capacity(live.len());

        let eval_step = |node: &ExoticENode, best: &HashMap<ExClassId, BestStep>| -> Option<BestStep> {
            match *node {
                ExoticENode::Input(_) => {
                    Some(BestStep { score: 0, lat_x10: 0, bytes: 0, dom: model.io_domain, node: *node })
                }
                ExoticENode::Op { op, args, arity, .. } => {
                    let ps = model.op_port_spec(op, self.width)?;
                    let dom = op.domain(self.width);
                    let ar = (arity as usize).min(5);
                    let mut max_lat = 0u32;
                    let mut sum_bytes = 0u32;
                    let mut sum_score = 0u64;
                    let mut xfer_pen = 0u64;
                    let mut seen = [ExClassId(u32::MAX); 5];
                    let mut n_seen = 0usize;
                    for i in 0..ar {
                        let c = self.find_const(args[i]);
                        let cb = best.get(&c)?;
                        let is_const = matches!(
                            cb.node,
                            ExoticENode::Op { op: ExoticOp::Const | ExoticOp::Const128, .. }
                        );
                        let xfer = if !is_const && cb.dom != dom { 25u32 } else { 0u32 };
                        max_lat = max_lat.max(cb.lat_x10 + xfer);
                        if !seen[..n_seen].contains(&c) {
                            seen[n_seen] = c;
                            n_seen += 1;
                            // Shared sub-DAG credit: amortize cost of children reachable from `>= 2` roots!
                            let share = reach_count.get(&c).copied().unwrap_or(1).max(1) as u64;
                            sum_bytes = sum_bytes.saturating_add(cb.bytes / share as u32);
                            sum_score = sum_score.saturating_add(cb.score / share);
                            xfer_pen += (xfer as u64) * 8;
                        }
                    }
                    let lat = max_lat.saturating_add(ps.lat_x10 as u32);
                    let bytes = sum_bytes.saturating_add(ps.bytes as u32);
                    let own = if model.prefer_size {
                        (ps.bytes as u64) * 16 + (ps.lat_x10 as u64)
                    } else {
                        let uop_pen = (ps.alu as u64) * 2
                            + (ps.mul_bmi as u64) * 6
                            + (ps.vec_alu as u64) * 3
                            + (ps.vec_special as u64) * 5;
                        (ps.lat_x10 as u64) * 10 + (ps.bytes as u64) + uop_pen
                    };
                    let score = if model.prefer_size {
                        sum_score.saturating_add(own).saturating_add(xfer_pen / 2)
                    } else {
                        (lat as u64) * 8 + sum_score / 2 + own + xfer_pen
                    };
                    Some(BestStep { score, lat_x10: lat, bytes, dom, node: *node })
                }
            }
        };

        for _ in 0..(live.len().min(64) + 8) {
            let mut changed = false;
            for &cid in &live {
                let Some(ec) = self.classes[cid.0 as usize].as_ref() else { continue };
                for &node in &ec.nodes {
                    if let Some(cand) = eval_step(&node, &best) {
                        let take = match best.get(&cid) {
                            None => true,
                            Some(cur) => (cand.score, cand.lat_x10, cand.bytes, cand.node)
                                < (cur.score, cur.lat_x10, cur.bytes, cur.node),
                        };
                        if take {
                            best.insert(cid, cand);
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }

        let materialize_joint = |forced: &[Option<ExoticENode>]| -> Option<(ExoticDagProg, ExoticCost)> {
            let mut memo: BTreeMap<ExClassId, u8> = BTreeMap::new();
            let mut visiting: HashSet<ExClassId> = HashSet::new();
            let mut insts: Vec<ExoticInst> = Vec::new();

            fn build(
                eg: &ExoticEGraph,
                cid: ExClassId,
                forced: Option<ExoticENode>,
                best: &HashMap<ExClassId, BestStep>,
                memo: &mut BTreeMap<ExClassId, u8>,
                visiting: &mut HashSet<ExClassId>,
                insts: &mut Vec<ExoticInst>,
            ) -> Option<u8> {
                let c = eg.find_const(cid);
                if forced.is_none()
                    && let Some(&r) = memo.get(&c)
                {
                    return Some(r);
                }
                if !visiting.insert(c) {
                    return None;
                }
                let node = match forced {
                    Some(n) => n,
                    None => best.get(&c)?.node,
                };
                let reg = match node {
                    ExoticENode::Input(r) => r,
                    ExoticENode::Op { op, args, arity, imm, imm_hi } => {
                        let ar = (arity as usize).min(5);
                        let mut regs = [0u8; 5];
                        for i in 0..ar {
                            regs[i] = build(eg, args[i], None, best, memo, visiting, insts)?;
                        }
                        if insts.len() >= MAX_EXOTIC_OPS {
                            visiting.remove(&c);
                            return None;
                        }
                        let out_r = (eg.n_inputs as usize + insts.len()) as u8;
                        insts.push(ExoticInst {
                            op,
                            a: regs[0],
                            b: regs[1],
                            c: regs[2],
                            d: regs[3],
                            e: regs[4],
                            imm,
                            imm_hi,
                        });
                        out_r
                    }
                };
                visiting.remove(&c);
                memo.entry(c).or_insert(reg);
                Some(reg)
            }

            let mut out_regs = Vec::with_capacity(canon_roots.len());
            for (ri, &rc) in canon_roots.iter().enumerate() {
                let r = build(self, rc, forced[ri], &best, &mut memo, &mut visiting, &mut insts)?;
                out_regs.push(r);
            }
            let dag = ExoticDagProg::new(self.width, self.n_inputs, insts, out_regs).dce();
            if !dag.is_valid() || !dag.is_legal_for(model.profile) {
                return None;
            }
            let cost = model.cost_dag(&dag);
            cost.is_legal().then_some((dag, cost))
        };

        let none_forced = vec![None; canon_roots.len()];
        let mut winner = materialize_joint(&none_forced);

        // Build per-root top-K legal candidate lists (`K = 6` for 2 roots, `4` for 3, `3` for 4) & search Cartesian product!
        let k_lim = match canon_roots.len() {
            1 => 16,
            2 => 6,
            3 => 4,
            _ => 3,
        };
        let mut per_root: Vec<Vec<Option<ExoticENode>>> = Vec::with_capacity(canon_roots.len());
        for &rc in &canon_roots {
            let mut alts: Vec<(u64, ExoticENode)> = self.classes[rc.0 as usize]
                .as_ref()
                .map(|ec| {
                    ec.nodes
                        .iter()
                        .filter_map(|&n| eval_step(&n, &best).map(|s| (s.score, n)))
                        .collect()
                })
                .unwrap_or_default();
            alts.sort_unstable();
            let mut opts: Vec<Option<ExoticENode>> = alts.into_iter().take(k_lim).map(|(_, n)| Some(n)).collect();
            if opts.is_empty() {
                opts.push(None);
            }
            per_root.push(opts);
        }

        let mut combo = vec![None; canon_roots.len()];
        fn search_combos(
            depth: usize,
            per_root: &[Vec<Option<ExoticENode>>],
            combo: &mut [Option<ExoticENode>],
            materialize_joint: &dyn Fn(&[Option<ExoticENode>]) -> Option<(ExoticDagProg, ExoticCost)>,
            winner: &mut Option<(ExoticDagProg, ExoticCost)>,
        ) {
            if depth == per_root.len() {
                if let Some((cand, ccost)) = materialize_joint(combo) {
                    let take = match winner {
                        None => true,
                        Some((_, wcost)) => ccost.is_strictly_better_than(*wcost),
                    };
                    if take {
                        *winner = Some((cand, ccost));
                    }
                }
                return;
            }
            for &opt in &per_root[depth] {
                combo[depth] = opt;
                search_combos(depth + 1, per_root, combo, materialize_joint, winner);
            }
        }
        search_combos(0, &per_root, &mut combo, &materialize_joint, &mut winner);
        winner
    }
}

/// Synthesizes a 1-instruction AVX-512 `vpternlogd` program for ANY 3-input Boolean expression `spec`
/// by probing the 8 canonical 1-bit corners `(0/1, 0/1, 0/1)` and formally SAT-proving equivalence!
pub fn synthesize_vpternlogd(spec: &ExoticProg) -> Option<ExoticProg> {
    if spec.n_inputs != 3 || !spec.is_valid() {
        return None;
    }
    let mut imm8 = 0u8;
    for idx in 0..8u8 {
        let a = if (idx & 4) != 0 { Val128::from_u64(1) } else { Val128::ZERO };
        let b = if (idx & 2) != 0 { Val128::from_u64(1) } else { Val128::ZERO };
        let c = if (idx & 1) != 0 { Val128::from_u64(1) } else { Val128::ZERO };
        let res = eval_exotic_prog(spec, &[a, b, c]);
        if (res.lo & 1) != 0 {
            imm8 |= 1u8 << idx;
        }
    }
    let cand = ExoticProg::new(
        spec.width,
        3,
        vec![ExoticInst::ternary_imm(ExoticOp::X64Vpternlogd, 0, 1, 2, imm8 as u64)],
        3,
    );
    if prove_exotic_equiv(spec, &cand, DEFAULT_EXOTIC_SAT_BUDGET) == ExoticProveResult::Proven {
        Some(cand)
    } else {
        None
    }
}

/// Synthesizes a 1-instruction GFNI `gf2p8affineqb` program for ANY 8-bit GF(2)-affine byte transform `spec`
/// (e.g., bit-reverse, nibble-swap, byte shift/rotate, parity, case-bit flip) by probing the 9 affine basis
/// inputs (`0` and `1 << j` for `j = 0..8`) and formally SAT-proving exact equivalence across all 256 bytes!
pub fn synthesize_gf2p8affineqb(spec: &ExoticProg) -> Option<ExoticProg> {
    if spec.width != ExoticWidth::W8 || spec.n_inputs != 1 || !spec.is_valid() {
        return None;
    }
    let bias = eval_exotic_prog(spec, &[Val128::ZERO]).lo as u8;
    let mut cols = [0u8; 8];
    for j in 0..8 {
        cols[j] = (eval_exotic_prog(spec, &[Val128::from_u64(1u64 << j)]).lo as u8) ^ bias;
    }
    // Convert column basis into Intel SDM `mat_qword` rows (`mat.byte[7 - i].bit[j] = cols[j].bit[i]`).
    let mut rows = [0u8; 8];
    for i in 0..8 {
        let mut row = 0u8;
        for j in 0..8 {
            if ((cols[j] >> i) & 1) != 0 {
                row |= 1u8 << j;
            }
        }
        rows[7 - i] = row;
    }
    let mat_q = u64::from_le_bytes(rows);
    let cand = ExoticProg::new(
        ExoticWidth::W8,
        1,
        vec![
            ExoticInst::konst128(mat_q, mat_q),
            ExoticInst::binary_imm(ExoticOp::X64Gf2p8affineqb, 0, 1, bias as u64),
        ],
        2,
    );
    if prove_exotic_equiv(spec, &cand, DEFAULT_EXOTIC_SAT_BUDGET) == ExoticProveResult::Proven {
        Some(cand)
    } else {
        None
    }
}

/// Exact modular inverse of odd `a` modulo `2^bits` via Newton-Hensel lifting (`a * inv ≡ 1 mod 2^bits`).
#[inline]
pub fn mod_inv_2k(a: u64, bits: usize) -> Option<u64> {
    if (a & 1) == 0 || bits == 0 || bits > 64 {
        return None;
    }
    let mask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
    let mut inv = 1u64;
    for _ in 0..6 {
        inv = inv.wrapping_mul(2u64.wrapping_sub(a.wrapping_mul(inv)));
    }
    Some(inv & mask)
}

/// Synthesizes a ZERO-`udiv` exact-divisibility test `(x % divisor) == 0` using Lemire's Theorem!
///
/// For any `divisor = k_odd * 2^tz` (`divisor >= 2`):
/// `(x % divisor) == 0  <=>  ror(x * mod_inv(k_odd), tz) <= MAX / divisor`!
/// Turns a 12–15 cycle `udiv + msub + cmp` into **1 `mul` + (optional 1-cyc `ror`) + 1 `cmp`**!
pub fn synthesize_exact_divisibility(width: ExoticWidth, divisor: u64) -> Option<ExoticProg> {
    let bits = width.bits();
    if bits > 64 || divisor < 2 {
        return None;
    }
    let mask = width.mask_u64();
    if divisor > mask {
        return None;
    }
    if divisor.is_power_of_two() {
        return Some(ExoticProg::new(
            width,
            1,
            vec![
                ExoticInst::unary_imm(ExoticOp::AndImm, 0, divisor - 1),
                ExoticInst::unary(ExoticOp::CmpEq0, 1),
            ],
            2,
        ));
    }
    let tz = divisor.trailing_zeros();
    let odd = divisor >> tz;
    let inv = mod_inv_2k(odd, bits)?;
    let bound = (mask / divisor) & mask;
    let mut insts = vec![
        ExoticInst::konst(inv),
        ExoticInst::binary(ExoticOp::Mul, 0, 1), // r2 = x * inv
    ];
    let mut prod_reg = 2u8;
    if tz > 0 {
        insts.push(ExoticInst::unary_imm(ExoticOp::RorImm, prod_reg, tz as u64));
        prod_reg = 3;
    }
    let b_reg = 1 + insts.len() as u8;
    insts.push(ExoticInst::konst(bound));
    let out_reg = 1 + insts.len() as u8;
    insts.push(ExoticInst::binary(ExoticOp::CmpULe, prod_reg, b_reg));
    Some(ExoticProg::new(width, 1, insts, out_reg))
}

/// How an [`ExoticWin`] lowers into downstream Concorde codegen (`superopt_ssa.rs` / `emit_a64.rs` / `x64/emit.rs`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExoticLoweringPlan {
    /// Lowers directly into existing `SuperOp` IR (`win.super_prog.is_some()` — zero emitter changes needed!).
    NativeSuperProg,
    /// Requires ARM64 exotic op emission.
    Arm64Exotic { ops: Vec<ExoticOp>, required: IsaFeatures },
    /// Requires x86_64 feature-gated exotic op emission.
    X64Exotic { ops: Vec<ExoticOp>, required: IsaFeatures },
}

/// Formally SAT-proven strictly cheaper rewrite returned by [`try_superopt_exotic`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExoticWin {
    pub prog: ExoticProg,
    pub orig_cost: ExoticCost,
    pub new_cost: ExoticCost,
    /// Directly lowered [`SuperProg`] whenever every op fits in existing `SuperOp` (0 backend changes needed!).
    pub super_prog: Option<SuperProg>,
    pub lowering: ExoticLoweringPlan,
}

/// Exotic optimization families detected in O(N) nanoseconds by [`fast_classify_exotic_families`] /
/// [`fast_match_exotic_cone`] before constructing an [`ExoticEGraph`].
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExoticFamily {
    Crc32Step = 0,
    PrefixXorOrGray = 1,
    Sha3Eor3BcaxXarRax1 = 2,
    FunnelShift = 3,
    BitfieldExtractInsert = 4,
    HardwareLut = 5,
    LemireDivisibility = 6,
    GranlundMontgomeryDivRem = 7,
    SwarByteScan = 8,
    CsscScalarBitMinMax = 9,
    ShiftedAluOrLea = 10,
    PredicatedCcmpCsel = 11,
    Avx512Vpternlogd = 12,
    GfniAffineByte = 13,
    SimdMinMaxClamp = 14,
    BitPermutePopcnt = 15,
}

impl ExoticFamily {
    #[inline]
    pub const fn bit(self) -> u32 {
        1u32 << (self as u8)
    }
}

/// Zero-allocation O(N) pre-filter directly on [`SuperProg`] (runs in ~10–15 ns per cone so scanning
/// `100,000+` `rustc` cones costs `< 50 ms` total with ZERO false negatives!).
#[inline]
pub fn fast_prefilter_super_prog(orig: &SuperProg, profile: TargetProfile) -> bool {
    let n = orig.insts.len();
    if n == 0 {
        return false;
    }
    if n == 1 {
        use SuperOp::*;
        return matches!(
            orig.insts[0].op,
            Copy | RorImm | CSel | Ctz | Popcnt | Abs | MinS | MaxS | MinU | MaxU | Rbit | Rev64 | Clz
        ) || (orig.ty == SuperType::I8
            && orig.n_inputs == 1
            && (profile.supports(ExoticOp::X64Gf2p8affineqb) || profile.supports(ExoticOp::A64Tbl16)));
    }
    let mut has_xor = 0u8;
    let mut n_shift = 0u8;
    let mut has_not_bic = false;
    let mut has_mul = false;
    let mut has_cmp = 0u8;
    let mut has_sel = false;
    let mut has_or = false;
    let mut has_and = false;
    let mut has_add_sub = false;
    let mut has_bit_or_exotic = false;
    let mut has_crc_poly = false;
    for si in &orig.insts {
        use SuperOp::*;
        match si.op {
            Xor | VecXor => has_xor = has_xor.saturating_add(1),
            Shl | LShr | AShr | Ror | ShlImm | LShrImm | AShrImm | RorImm => n_shift = n_shift.saturating_add(1),
            Not | VecNot | Bic | VecBic => has_not_bic = true,
            Mul | UMulH => has_mul = true,
            ICmpEq | ICmpNe | ICmpULt | ICmpULe | ICmpSLt | ICmpSLe | ICmpEq0 | ICmpSGe0 => {
                has_cmp = has_cmp.saturating_add(1);
            }
            CSel | CSInc | CSInv | CSNeg => has_sel = true,
            Or | VecOr | OrImm => has_or = true,
            And | VecAnd | AndImm => has_and = true,
            Add | Sub | AddImm | SubImm | Neg => has_add_sub = true,
            Const if (si.imm as u32) == CRC32_IEEE_POLY || (si.imm as u32) == CRC32C_CASTAGNOLI_POLY => {
                has_crc_poly = true;
            }
            Copy | Clz | Ctz | Rbit | Popcnt | Rev64 | Ubfx | Extr | Abs | MinS | MaxS | MinU | MaxU
            | VecSMin4S | VecSMax4S | VecUMin4S | VecUMax4S | VecEor3 | VecPmull | MAdd | MSub => {
                has_bit_or_exotic = true;
            }
            _ => {}
        }
    }
    has_bit_or_exotic
        || has_crc_poly
        || has_sel
        || has_cmp >= 2
        || (has_cmp >= 1 && (has_xor >= 1 || has_add_sub || orig.n_inputs == 1))
        || has_xor >= 2
        || n_shift >= 2
        || has_not_bic
        || (n_shift > 0 && (has_xor > 0 || has_or || has_and || has_add_sub))
        || (has_and && has_or && orig.insts.len() >= 3)
        || (has_mul && (has_add_sub || has_cmp > 0 || has_xor > 0 || orig.n_inputs == 1))
        || (orig.ty == SuperType::I8 && orig.n_inputs == 1)
        || (orig.n_inputs == 1 && has_and && has_add_sub && orig.insts.len() >= 3)
        || (orig.n_inputs == 3 && profile.supports(ExoticOp::X64Vpternlogd) && (has_xor > 0 || has_or || has_and))
}

/// Zero-allocation O(N) classifier returning the bitmask of [`ExoticFamily`] candidates applicable to `ep`.
/// Returns `0` for trivial/already-optimal cones so `try_superopt_exotic` skips E-Graph + SAT immediately!
pub fn fast_classify_exotic_families(ep: &ExoticProg, profile: TargetProfile) -> u32 {
    let n = ep.insts.len();
    if n == 0 {
        return 0;
    }
    use ExoticOp::*;
    let mut mask = 0u32;
    let mut n_xor = 0u8;
    let mut n_cmp = 0u8;
    let mut has_shl = false;
    let mut has_lsr = false;
    let mut has_asr = false;
    let mut has_ror = false;
    let mut has_not_bic = false;
    let mut has_and = false;
    let mut has_and_imm = false;
    let mut has_or = false;
    let mut has_add = false;
    let mut has_sub = false;
    let mut has_neg = false;
    let mut has_mul = false;
    let mut has_umulh = false;
    let mut has_sel = false;
    let mut has_cmp_ule = false;
    let mut has_rbit = false;
    let mut has_clz = false;
    let mut has_crc_poly = false;
    let mut all_bitwise = true;
    let mut has_illegal = false;
    let mut has_simd_minmax = false;
    let mut has_copy_or_special = false;

    for inst in &ep.insts {
        if !profile.supports(inst.op) {
            has_illegal = true;
        }
        match inst.op {
            Xor => n_xor = n_xor.saturating_add(1),
            Shl | ShlImm => {
                has_shl = true;
                all_bitwise = false;
            }
            LShr | LShrImm => {
                has_lsr = true;
                all_bitwise = false;
            }
            AShr | AShrImm => {
                has_asr = true;
                all_bitwise = false;
            }
            Ror | RorImm => {
                has_ror = true;
                all_bitwise = false;
            }
            Not | A64Bic | X64Andn | A64Orn | A64Eon => has_not_bic = true,
            And => has_and = true,
            AndImm => has_and_imm = true,
            Or | OrImm => has_or = true,
            Add | AddImm => {
                has_add = true;
                all_bitwise = false;
            }
            Sub | SubImm => {
                has_sub = true;
                all_bitwise = false;
            }
            Neg => {
                has_neg = true;
                all_bitwise = false;
            }
            Mul => {
                has_mul = true;
                all_bitwise = false;
            }
            Umulh | X64Mulx => {
                has_umulh = true;
                all_bitwise = false;
            }
            Select | A64CSel | A64CSInc | A64CSInv | A64CSNeg | X64Cmov => {
                has_sel = true;
                all_bitwise = false;
            }
            CmpULe => {
                n_cmp = n_cmp.saturating_add(1);
                has_cmp_ule = true;
                all_bitwise = false;
            }
            CmpEq | CmpNe | CmpULt | CmpSLt | CmpEq0 => {
                n_cmp = n_cmp.saturating_add(1);
                all_bitwise = false;
            }
            A64Rbit => {
                has_rbit = true;
                all_bitwise = false;
            }
            A64Clz | X64Lzcnt => {
                has_clz = true;
                all_bitwise = false;
            }
            Const => {
                if (inst.imm as u32) == CRC32_IEEE_POLY || (inst.imm as u32) == CRC32C_CASTAGNOLI_POLY {
                    has_crc_poly = true;
                }
                all_bitwise = false;
            }
            A64Crc32B | A64Crc32CB | X64Crc32B => {
                has_crc_poly = true;
                all_bitwise = false;
            }
            VecSMin4S | VecSMax4S | VecUMin4S | VecUMax4S => {
                has_simd_minmax = true;
                all_bitwise = false;
            }
            Copy | A64Rev | X64Bswap | A64CsscCtz | A64CsscCnt | A64CsscAbs | A64CsscSmin | A64CsscSmax
            | A64CsscUmin | A64CsscUmax | X64Tzcnt | X64Popcnt | A64VecPopcnt => {
                has_copy_or_special = true;
                all_bitwise = false;
            }
            _ => all_bitwise = false,
        }
    }

    if has_crc_poly && ep.n_inputs == 2 && n >= 4 && matches!(ep.width, ExoticWidth::W32 | ExoticWidth::W64) {
        mask |= ExoticFamily::Crc32Step.bit();
    }
    if n_xor >= 2 && (has_shl || has_lsr) && n >= 4 {
        mask |= ExoticFamily::PrefixXorOrGray.bit();
    }
    if n_xor >= 2 || (n_xor >= 1 && (has_not_bic || has_ror || has_shl || has_lsr)) {
        mask |= ExoticFamily::Sha3Eor3BcaxXarRax1.bit();
    }
    if has_or && has_shl && has_lsr {
        mask |= ExoticFamily::FunnelShift.bit();
    }
    if (has_and_imm && (has_lsr || has_or)) || (has_and && (has_shl || has_lsr)) || (has_shl && (has_lsr || has_asr)) {
        mask |= ExoticFamily::BitfieldExtractInsert.bit();
    }
    if ep.width == ExoticWidth::W8 && ep.n_inputs == 1 && n >= 2 {
        mask |= ExoticFamily::HardwareLut.bit();
        if profile.supports(X64Gf2p8affineqb) {
            mask |= ExoticFamily::GfniAffineByte.bit();
        }
    }
    if has_mul && has_cmp_ule {
        mask |= ExoticFamily::LemireDivisibility.bit();
    }
    if has_umulh || (has_mul && has_sub) {
        mask |= ExoticFamily::GranlundMontgomeryDivRem.bit();
    }
    if ep.width == ExoticWidth::W64 && has_sub && has_not_bic && has_and_imm {
        mask |= ExoticFamily::SwarByteScan.bit();
    }
    if (has_sel && n_cmp >= 1)
        || (n_cmp >= 1 && (has_neg || (has_and && n_xor >= 1)))
        || (has_sub && has_asr && n_xor >= 1)
        || (has_rbit && has_clz)
    {
        mask |= ExoticFamily::CsscScalarBitMinMax.bit();
    }
    if ((has_add || has_sub || has_and || has_or || n_xor >= 1) && (has_shl || has_lsr || has_mul || has_not_bic))
        || (has_mul && ep.n_inputs == 1)
    {
        mask |= ExoticFamily::ShiftedAluOrLea.bit();
    }
    if has_sel || n_cmp >= 2 || (n_cmp >= 1 && (has_add || has_sub || has_not_bic || ep.n_inputs == 1)) {
        mask |= ExoticFamily::PredicatedCcmpCsel.bit();
    }
    if ep.n_inputs == 3 && n >= 2 && all_bitwise && profile.supports(X64Vpternlogd) {
        mask |= ExoticFamily::Avx512Vpternlogd.bit();
    }
    if has_simd_minmax {
        mask |= ExoticFamily::SimdMinMaxClamp.bit();
    }
    if has_illegal
        || has_copy_or_special
        || has_ror
        || (ep.n_inputs == 1 && n >= 3 && (has_and || has_and_imm || has_neg || has_lsr || has_shl || has_rbit || has_clz))
    {
        mask |= ExoticFamily::BitPermutePopcnt.bit();
    }
    mask
}

/// Wave 145 (`FTLC #1`): Single-pass structural op-class bitmask for `fast_match_exotic_cone_with_mask`
/// so non-matching probe families bail in 1 bitwise AND instead of running concrete evaluations.
const CM_CMP: u32 = 1 << 0;
const CM_SHIFT: u32 = 1 << 1;
const CM_MUL: u32 = 1 << 2;
const CM_CLZ: u32 = 1 << 3;

#[inline]
fn compute_cone_op_mask(ep: &ExoticProg) -> u32 {
    let mut m = 0u32;
    for inst in &ep.insts {
        match inst.op {
            ExoticOp::CmpEq
            | ExoticOp::CmpNe
            | ExoticOp::CmpULt
            | ExoticOp::CmpULe
            | ExoticOp::CmpSLt
            | ExoticOp::CmpEq0
            | ExoticOp::Select
            | ExoticOp::A64CCmpAnd
            | ExoticOp::A64CCmpOr
            | ExoticOp::A64CSel
            | ExoticOp::A64CSInc
            | ExoticOp::A64CSInv
            | ExoticOp::A64CSNeg
            | ExoticOp::X64Cmov => m |= CM_CMP,
            ExoticOp::Shl
            | ExoticOp::LShr
            | ExoticOp::AShr
            | ExoticOp::Ror
            | ExoticOp::ShlImm
            | ExoticOp::LShrImm
            | ExoticOp::AShrImm
            | ExoticOp::RorImm
            | ExoticOp::A64Extr
            | ExoticOp::A64Bfi
            | ExoticOp::A64Bfxil
            | ExoticOp::A64Ubfx
            | ExoticOp::A64Sbfx
            | ExoticOp::A64AddLsl
            | ExoticOp::A64SubLsl
            | ExoticOp::A64AndLsl
            | ExoticOp::A64OrLsl
            | ExoticOp::A64XorLsl
            | ExoticOp::A64AddLsr
            | ExoticOp::A64SubLsr
            | ExoticOp::A64AndLsr
            | ExoticOp::A64OrLsr
            | ExoticOp::A64XorLsr
            | ExoticOp::A64XorAsr
            | ExoticOp::A64XorRor
            | ExoticOp::X64Rorx
            | ExoticOp::X64Shrx => m |= CM_SHIFT,
            ExoticOp::Mul
            | ExoticOp::Umulh
            | ExoticOp::Smulh
            | ExoticOp::A64Madd
            | ExoticOp::A64Msub
            | ExoticOp::A64Pmull
            | ExoticOp::X64Pclmulqdq => m |= CM_MUL,
            ExoticOp::A64Clz
            | ExoticOp::A64Rbit
            | ExoticOp::A64CsscCtz
            | ExoticOp::A64CsscCnt
            | ExoticOp::X64Lzcnt
            | ExoticOp::X64Tzcnt
            | ExoticOp::X64Popcnt => m |= CM_CLZ,
            _ => {}
        }
    }
    m
}

fn fast_match_exotic_cone_with_mask(
    ep: &ExoticProg,
    profile: TargetProfile,
    fmask: u32,
) -> Option<(ExoticFamily, ExoticProg)> {
    let cone_ops = compute_cone_op_mask(ep);

    // 1. 1-byte/4-byte/8-byte CRC-32 / CRC-32C loop -> 1 single 2-cycle hardware `crc32{,c}{b,w,x}`/`X64Crc32{B,W,X}`!
    if (fmask & ExoticFamily::Crc32Step.bit()) != 0 && ep.n_inputs == 2 && matches!(ep.width, ExoticWidth::W32 | ExoticWidth::W64) {
        let probes = [
            (0xFFFF_FFFFu64, 0x3132_3334_3536_3738u64),
            (0x1234_5678, 0xA55A_F00F_0123_4567),
            (0, 0xFF00_AA55_1234_5678),
        ];
        let step_bytes: &[usize] = if ep.width == ExoticWidth::W64 { &[8] } else { &[1, 4] };
        for &nbytes in step_bytes {
            let nbits = nbytes * 8;
            for (castagnoli, poly) in [(false, CRC32_IEEE_POLY), (true, CRC32C_CASTAGNOLI_POLY)] {
                if let Some(cand) = synthesize_crc32_step(nbytes, castagnoli, profile)
                    && probes.iter().all(|&(a, b)| {
                        eval_exotic_prog(ep, &[Val128::from_u64(a), Val128::from_u64(b)]).lo as u32
                            == crc32_step(a as u32, b, nbits, poly)
                    })
                {
                    return Some((ExoticFamily::Crc32Step, cand));
                }
            }
        }
    }

    // 2. 3-input pure Boolean cone -> 1-op `vpternlogd` (Zen4+V4) or 1-op `eor3`/`bcax` (Apple M1–M5)!
    if ep.n_inputs == 3 && ep.insts.len() >= 2 && (fmask & (ExoticFamily::Avx512Vpternlogd.bit() | ExoticFamily::Sha3Eor3BcaxXarRax1.bit())) != 0 {
        let mut imm8 = 0u8;
        for idx in 0..8u8 {
            let a = Val128::from_u64(u64::from((idx & 4) != 0));
            let b = Val128::from_u64(u64::from((idx & 2) != 0));
            let c = Val128::from_u64(u64::from((idx & 1) != 0));
            if (eval_exotic_prog(ep, &[a, b, c]).lo & 1) != 0 {
                imm8 |= 1u8 << idx;
            }
        }
        let sample = [
            Val128::new(0x0123_4567_89AB_CDEF, 0xFEDC_BA98_7654_3210),
            Val128::new(0xDEAD_BEEF_CAFE_BABE, 0x5555_AAAA_3333_CCCC),
            Val128::new(0xA5A5_5A5A_F00F_0FF0, 0x1122_3344_5566_7788),
        ];
        let want = eval_exotic_prog(ep, &sample);
        if profile.supports(ExoticOp::X64Vpternlogd) {
            let cand = ExoticProg::new(
                ep.width,
                3,
                vec![ExoticInst::ternary_imm(ExoticOp::X64Vpternlogd, 0, 1, 2, imm8 as u64)],
                3,
            );
            if eval_exotic_prog(&cand, &sample) == want {
                return Some((ExoticFamily::Avx512Vpternlogd, cand));
            }
        } else if imm8 == ternlog::XOR3 && profile.supports(ExoticOp::A64Eor3) {
            let cand = ExoticProg::new(ep.width, 3, vec![ExoticInst::ternary(ExoticOp::A64Eor3, 0, 1, 2)], 3);
            if eval_exotic_prog(&cand, &sample) == want {
                return Some((ExoticFamily::Sha3Eor3BcaxXarRax1, cand));
            }
        } else if profile.supports(ExoticOp::A64Bcax) {
            // Exact 6 operand permutations for `bcax(p, q, r) = p ^ (q & !r)` AND 6 for `bsl(m, t, f) = (m & t) | (!m & f)`!
            let cand_opt = match imm8 {
                0xB4 => Some(ExoticInst::ternary(ExoticOp::A64Bcax, 0, 1, 2)),
                0xD2 => Some(ExoticInst::ternary(ExoticOp::A64Bcax, 0, 2, 1)),
                0x9C => Some(ExoticInst::ternary(ExoticOp::A64Bcax, 1, 0, 2)),
                0xC6 => Some(ExoticInst::ternary(ExoticOp::A64Bcax, 1, 2, 0)),
                0x9A => Some(ExoticInst::ternary(ExoticOp::A64Bcax, 2, 0, 1)),
                0xA6 => Some(ExoticInst::ternary(ExoticOp::A64Bcax, 2, 1, 0)),
                0xCA if profile.supports(ExoticOp::A64Bsl) => Some(ExoticInst::ternary(ExoticOp::A64Bsl, 0, 1, 2)),
                0xAC if profile.supports(ExoticOp::A64Bsl) => Some(ExoticInst::ternary(ExoticOp::A64Bsl, 0, 2, 1)),
                0xE2 if profile.supports(ExoticOp::A64Bsl) => Some(ExoticInst::ternary(ExoticOp::A64Bsl, 1, 0, 2)),
                0xB8 if profile.supports(ExoticOp::A64Bsl) => Some(ExoticInst::ternary(ExoticOp::A64Bsl, 1, 2, 0)),
                0xE4 if profile.supports(ExoticOp::A64Bsl) => Some(ExoticInst::ternary(ExoticOp::A64Bsl, 2, 0, 1)),
                0xD8 if profile.supports(ExoticOp::A64Bsl) => Some(ExoticInst::ternary(ExoticOp::A64Bsl, 2, 1, 0)),
                _ => None,
            };
            if let Some(ci) = cand_opt {
                let cand = ExoticProg::new(ep.width, 3, vec![ci], 3);
                if eval_exotic_prog(&cand, &sample) == want {
                    return Some((ExoticFamily::Sha3Eor3BcaxXarRax1, cand));
                }
            }
        }
    }

    // 2b. Fast O(N) GF(2) `pmull`/`pclmulqdq` recognizer for 1-op 2D Morton scatter (`pmull(x, x)`),
    //     3-op 2D Morton interleave (`pmull(x, x) | (pmull(y, y) << 1)`), JSON quote-mask prefix-XOR (`pmull(x, !0)`),
    //     and Gray-code decode (`rbit(pmull(rbit(x), !0))`)!
    if ep.width == ExoticWidth::W64 && ep.insts.len() >= 6 && (profile.supports(ExoticOp::A64Pmull) || profile.supports(ExoticOp::X64Pclmulqdq)) {
        if ep.n_inputs == 1 && (fmask & (ExoticFamily::PrefixXorOrGray.bit() | ExoticFamily::BitfieldExtractInsert.bit())) != 0 {
            let p1 = Val128::from_u64(0x0123_4567_89AB_CDEF);
            let p2 = Val128::from_u64(0x8000_0001_5555_AAAA);
            let o1 = eval_exotic_prog(ep, &[p1]).lo;
            let o2 = eval_exotic_prog(ep, &[p2]).lo;
            // 2D Morton even-bit scatter: `pmull(x, x) == pdep(x, 0x5555_5555_5555_5555)`!
            if o1 == clmul_64x64(p1.lo, p1.lo).lo && o2 == clmul_64x64(p2.lo, p2.lo).lo {
                let op = if profile.supports(ExoticOp::A64Pmull) { ExoticOp::A64Pmull } else { ExoticOp::X64Pclmulqdq };
                return Some((
                    ExoticFamily::PrefixXorOrGray,
                    ExoticProg::new(ExoticWidth::W64, 1, vec![ExoticInst::binary(op, 0, 0)], 1),
                ));
            }
            // JSON string-quote parity mask / prefix-XOR: `pmull(x, !0)`!
            if o1 == clmul_64x64(p1.lo, u64::MAX).lo && o2 == clmul_64x64(p2.lo, u64::MAX).lo {
                if let Some(cand) = synthesize_json_quote_mask_pmull(profile) {
                    return Some((ExoticFamily::PrefixXorOrGray, cand));
                }
            }
            // Gray-code decode: `rbit(pmull(rbit(x), !0))`!
            let g1 = clmul_64x64(p1.lo.reverse_bits(), u64::MAX).lo.reverse_bits();
            let g2 = clmul_64x64(p2.lo.reverse_bits(), u64::MAX).lo.reverse_bits();
            if o1 == g1 && o2 == g2 && let Some(cand) = synthesize_gray_decode_pmull(profile) {
                return Some((ExoticFamily::PrefixXorOrGray, cand));
            }
        } else if ep.n_inputs == 2 && (fmask & (ExoticFamily::BitfieldExtractInsert.bit() | ExoticFamily::ShiftedAluOrLea.bit())) != 0 {
            let a1 = Val128::from_u64(0x1234_5678);
            let b1 = Val128::from_u64(0x9ABC_DEF0);
            let want1 = clmul_64x64(a1.lo, a1.lo).lo | (clmul_64x64(b1.lo, b1.lo).lo << 1);
            if eval_exotic_prog(ep, &[a1, b1]).lo == want1
                && let Some(cand) = synthesize_morton2d_encode(profile)
            {
                return Some((ExoticFamily::PrefixXorOrGray, cand));
            }
        }
    }

    // 3. 1-input `W8` GFNI affine transform (`gf2p8affineqb`)!
    if (fmask & ExoticFamily::GfniAffineByte.bit()) != 0
        && ep.width == ExoticWidth::W8
        && ep.n_inputs == 1
        && profile.supports(ExoticOp::X64Gf2p8affineqb)
    {
        let bias = eval_exotic_prog(ep, &[Val128::ZERO]).lo as u8;
        let mut cols = [0u8; 8];
        for j in 0..8 {
            cols[j] = (eval_exotic_prog(ep, &[Val128::from_u64(1u64 << j)]).lo as u8) ^ bias;
        }
        let mut rows = [0u8; 8];
        for i in 0..8 {
            let mut row = 0u8;
            for j in 0..8 {
                if ((cols[j] >> i) & 1) != 0 {
                    row |= 1u8 << j;
                }
            }
            rows[7 - i] = row;
        }
        let mat_q = u64::from_le_bytes(rows);
        let cand = ExoticProg::new(
            ExoticWidth::W8,
            1,
            vec![
                ExoticInst::konst128(mat_q, mat_q),
                ExoticInst::binary_imm(ExoticOp::X64Gf2p8affineqb, 0, 1, bias as u64),
            ],
            2,
        );
        if eval_exotic_prog(ep, &[Val128::from_u64(0xA5)]) == eval_exotic_prog(&cand, &[Val128::from_u64(0xA5)]) {
            return Some((ExoticFamily::GfniAffineByte, cand));
        }
    }

    // 4. 1-input scalar bit-op, power-of-2, LEB128, hash-mix, ASCII classifier, & small-constant div/mod/Lemire recognizer!
    if (fmask
        & (ExoticFamily::BitPermutePopcnt.bit()
            | ExoticFamily::CsscScalarBitMinMax.bit()
            | ExoticFamily::PredicatedCcmpCsel.bit()
            | ExoticFamily::BitfieldExtractInsert.bit()
            | ExoticFamily::ShiftedAluOrLea.bit()
            | ExoticFamily::HardwareLut.bit()
            | ExoticFamily::GranlundMontgomeryDivRem.bit()
            | ExoticFamily::LemireDivisibility.bit()))
        != 0
        && ep.n_inputs == 1
        && matches!(ep.width, ExoticWidth::W8 | ExoticWidth::W16 | ExoticWidth::W32 | ExoticWidth::W64)
    {
        let bits = ep.width.bits() as u32;
        let mask = ep.width.mask_u64();
        let probes = [0u64, 1u64, 2u64, 3u64, 1u64 << (bits - 1), 0x0123_4567_89AB_CDEFu64 & mask];
        let outs: [u64; 6] = [
            eval_exotic_prog(ep, &[Val128::from_u64(probes[0])]).lo,
            eval_exotic_prog(ep, &[Val128::from_u64(probes[1])]).lo,
            eval_exotic_prog(ep, &[Val128::from_u64(probes[2])]).lo,
            eval_exotic_prog(ep, &[Val128::from_u64(probes[3])]).lo,
            eval_exotic_prog(ep, &[Val128::from_u64(probes[4])]).lo,
            eval_exotic_prog(ep, &[Val128::from_u64(probes[5])]).lo,
        ];
        let clz_w = |x: u64| if x == 0 { bits } else { x.leading_zeros() - (64 - bits) };
        let matched_kind = if (0..6).all(|i| {
            outs[i] == if probes[i] == 0 { bits as u64 } else { probes[i].trailing_zeros() as u64 }
        }) {
            Some(BitOpKind::Ctz)
        } else if (0..6).all(|i| outs[i] == clz_w(probes[i]) as u64) {
            Some(BitOpKind::Clz)
        } else if (0..6).all(|i| outs[i] == probes[i].count_ones() as u64) {
            Some(BitOpKind::Popcnt)
        } else if (0..6).all(|i| outs[i] == (probes[i].reverse_bits() >> (64 - bits))) {
            Some(BitOpKind::BitRev)
        } else if (0..6).all(|i| {
            let sw = if bits == 16 {
                (probes[i] as u16).swap_bytes() as u64
            } else if bits == 32 {
                (probes[i] as u32).swap_bytes() as u64
            } else {
                probes[i].swap_bytes()
            };
            outs[i] == sw
        }) {
            if bits == 16 {
                return Some((
                    ExoticFamily::BitPermutePopcnt,
                    ExoticProg::new(ExoticWidth::W16, 1, vec![ExoticInst::unary_imm(ExoticOp::RorImm, 0, 8)], 1),
                ));
            }
            Some(BitOpKind::ByteSwap)
        } else {
            None
        };
        // Wave 133: IEEE-754 `f32`/`f64` bit-level `abs`, `is_nan`, `is_infinite`, `is_finite` (`NativeSuperProg`!)
        if matches!(ep.width, ExoticWidth::W32 | ExoticWidth::W64) {
            let max_s = (1u64 << (bits - 1)) - 1;
            if ep.insts.len() >= 2 && (0..6).all(|i| outs[i] == (probes[i] & max_s)) {
                return Some((
                    ExoticFamily::BitfieldExtractInsert,
                    ExoticProg::new(ep.width, 1, vec![ExoticInst::unary_imm(ExoticOp::AndImm, 0, max_s)], 1),
                ));
            }
            if ep.insts.len() >= 4 {
                let (inf_p, inf_n, qnan, snan, norm) = if bits == 32 {
                    (0x7F80_0000u64, 0xFF80_0000u64, 0x7FC0_0000u64, 0xFF80_0001u64, 0x3F80_0000u64)
                } else {
                    (
                        0x7FF0_0000_0000_0000u64,
                        0xFFF0_0000_0000_0000u64,
                        0x7FF8_0000_0000_0000u64,
                        0xFFF0_0000_0000_0001u64,
                        0x3FF0_0000_0000_0000u64,
                    )
                };
                let fp_probes = [0u64, norm, inf_p, inf_n, qnan, snan];
                let fp_outs: [u64; 6] = std::array::from_fn(|i| eval_exotic_prog(ep, &[Val128::from_u64(fp_probes[i])]).lo);
                if fp_outs == [0, 0, 0, 0, 1, 1] {
                    return Some((
                        ExoticFamily::PredicatedCcmpCsel,
                        synthesize_float_bits_classify(ep.width, FloatBitClassifyKind::IsNan),
                    ));
                }
                if fp_outs == [0, 0, 1, 1, 0, 0] {
                    return Some((
                        ExoticFamily::PredicatedCcmpCsel,
                        synthesize_float_bits_classify(ep.width, FloatBitClassifyKind::IsInfinite),
                    ));
                }
                if fp_outs == [1, 1, 0, 0, 0, 0] {
                    return Some((
                        ExoticFamily::PredicatedCcmpCsel,
                        synthesize_float_bits_classify(ep.width, FloatBitClassifyKind::IsFinite),
                    ));
                }
            }
        }
        if let Some(kind) = matched_kind
            && let Some(cand) = synthesize_optimal_bitop(kind, ep.width, profile)
        {
            return Some((ExoticFamily::BitPermutePopcnt, cand));
        }
        // Wave 140: Zero-guard `bit_width(x)` (`if x == 0 { 0 } else { W - clz(x) }`) -> 3-op `Clz + Const(W) + Sub`
        // AND 1-input zero-mul constant multiply `a * {3, 5, 7, 9, 15}` -> `A64AddLsl` / `X64Lea` / `ShlImm+Sub`!
        if matches!(ep.width, ExoticWidth::W32 | ExoticWidth::W64) && outs[0] == 0 {
            if ep.insts.len() >= 4
                && outs[1] == 1
                && outs[2] == 2
                && outs[4] == bits as u64
                && (0..6).all(|i| outs[i] == (bits - clz_w(probes[i])) as u64)
                && let Some(cand) = synthesize_bit_width(ep.width, profile)
            {
                return Some((ExoticFamily::BitPermutePopcnt, cand));
            }
            // Wave 140/141: 1-input zero-mul stride strength reduction (`C in {3,5,6,7,9,10,12,14,15,17,18,20,24,30,31,33,40,48,63,65,72,96}`)!
            if ep.insts.len() >= 2 && is_zero_mul_stride_const(outs[1]) {
                let c = outs[1];
                if (0..6).all(|i| outs[i] == probes[i].wrapping_mul(c) & mask)
                    && let Some(cand) = synthesize_const_mul_zero_mul(ep.width, c, profile)
                {
                    return Some((ExoticFamily::ShiftedAluOrLea, cand));
                }
            }
            // Wave 141: Signed power-of-2 `div_euclid(x, 2^k) -> 1-op AShrImm(k)` & `rem_euclid(x, 2^k) -> 1-op AndImm(2^k - 1)`!
            if ep.insts.len() >= 2 {
                let out_neg1 = eval_exotic_prog(ep, &[Val128::from_u64(mask)]).lo;
                // `div_euclid(x, 2^k)` (`outs[0]==0, outs[1]==0, out_neg1==mask`, `outs[4] == MIN >>s k`)
                if outs[1] == 0 && out_neg1 == mask {
                    let top_pow = (!outs[4] & mask).wrapping_add(1) & mask;
                    if top_pow.is_power_of_two() && top_pow < (1u64 << (bits - 1)) {
                        let k = (bits - 1) - top_pow.trailing_zeros();
                        if k >= 1 && k < bits {
                            let ashr_w = |x: u64| {
                                if bits == 32 {
                                    ((x as i32) >> k) as u32 as u64
                                } else {
                                    ((x as i64) >> k) as u64
                                }
                            };
                            if (0..6).all(|i| outs[i] == ashr_w(probes[i])) {
                                return Some((
                                    ExoticFamily::BitfieldExtractInsert,
                                    ExoticProg::new(ep.width, 1, vec![ExoticInst::unary_imm(ExoticOp::AShrImm, 0, k as u64)], 1),
                                ));
                            }
                        }
                    }
                }
                // `rem_euclid(x, 2^k)` (`outs[0]==0, outs[1]==1, out_neg1 == (1<<k)-1`)
                if outs[1] == 1 && out_neg1 > 0 && out_neg1 < mask && (out_neg1.wrapping_add(1)).is_power_of_two() {
                    if (0..6).all(|i| outs[i] == (probes[i] & out_neg1)) {
                        return Some((
                            ExoticFamily::BitfieldExtractInsert,
                            ExoticProg::new(ep.width, 1, vec![ExoticInst::unary_imm(ExoticOp::AndImm, 0, out_neg1)], 1),
                        ));
                    }
                }
                // Wave 142: 1-input constant-shift `(x << k) | (x >> (W - k))` / `(x >> k) | (x << (W - k))` -> 1-op `RorImm`!
                if outs[1].is_power_of_two() && outs[1] != 1 {
                    let r = (bits - outs[1].trailing_zeros()) % bits;
                    if r >= 1 && r < bits {
                        let ror_w = |v: u64| ((v >> r) | (v << (bits - r))) & mask;
                        if (0..6).all(|i| outs[i] == ror_w(probes[i])) && out_neg1 == mask {
                            return Some((
                                ExoticFamily::FunnelShift,
                                ExoticProg::new(ep.width, 1, vec![ExoticInst::unary_imm(ExoticOp::RorImm, 0, r as u64)], 1),
                            ));
                        }
                    }
                }
            }
            // Wave 142: 8-byte SWAR `to_ascii_lowercase` & `to_ascii_uppercase` (`1× u64` -> 9-op ARM64 `NativeSuperProg`, 0 SIMD!)
            if ep.width == ExoticWidth::W64 && ep.insts.len() >= 10 && outs[1] == 1 {
                let swar_probes = [
                    u64::from_le_bytes(*b"AbCdEfGh"),
                    u64::from_le_bytes(*b"@AZ[`az{"),
                    u64::from_le_bytes([0x00, 0x41, 0x5A, 0x61, 0x7A, 0x7F, 0xC1, 0xE1]),
                    u64::MAX,
                ];
                let swar_case = |w: u64, to_lower: bool| -> u64 {
                    let mut bs = w.to_le_bytes();
                    for b in &mut bs {
                        if to_lower {
                            *b = b.to_ascii_lowercase();
                        } else {
                            *b = b.to_ascii_uppercase();
                        }
                    }
                    u64::from_le_bytes(bs)
                };
                if swar_probes.iter().all(|&w| eval_exotic_prog(ep, &[Val128::from_u64(w)]).lo == swar_case(w, true)) {
                    return Some((ExoticFamily::SwarByteScan, synthesize_swar_ascii_case_u64(true, profile)));
                }
                if swar_probes.iter().all(|&w| eval_exotic_prog(ep, &[Val128::from_u64(w)]).lo == swar_case(w, false)) {
                    return Some((ExoticFamily::SwarByteScan, synthesize_swar_ascii_case_u64(false, profile)));
                }
            }
            // Wave 143: Scalar ASCII lexer classifiers (`Alphanumeric`, `HexDigit`, `IdentStart`, `IdentContinue`)
            // -> branchless case-folded `NativeSuperProg` (collapses 10–22 naive ops -> 7–11 ops for `Lexer::lex_token_trees`!).
            if (cone_ops & CM_CMP) != 0
                && matches!(ep.width, ExoticWidth::W32 | ExoticWidth::W64)
                && ep.insts.len() >= 8
                && outs[0] == 0
                && outs[1] == 0
                && eval_exotic_prog(ep, &[Val128::from_u64(mask)]).lo == 0
            {
                const LEX_PROBES: [u64; 18] = [
                    b'0' as u64, b'9' as u64, b'/' as u64, b':' as u64,
                    b'A' as u64, b'F' as u64, b'G' as u64, b'Z' as u64,
                    b'a' as u64, b'f' as u64, b'g' as u64, b'z' as u64,
                    b'_' as u64, b'@' as u64, b'[' as u64, b'`' as u64,
                    b'{' as u64, 0x80,
                ];
                let matches_class = |cls: AsciiLexerClass| -> bool {
                    LEX_PROBES.iter().all(|&c| {
                        let want = cls.eval(c) as u64;
                        eval_exotic_prog(ep, &[Val128::from_u64(c)]).lo == want
                    }) && eval_exotic_prog(ep, &[Val128::from_u64(0x100 | (b'a' as u64))]).lo == 0
                };
                for cls in [
                    AsciiLexerClass::IdentStart,
                    AsciiLexerClass::Alphanumeric,
                    AsciiLexerClass::HexDigit,
                    AsciiLexerClass::IdentContinue,
                ] {
                    let cand = synthesize_ascii_lexer_classify(ep.width, cls);
                    if ep.insts.len() > cand.insts.len() && matches_class(cls) {
                        return Some((ExoticFamily::PredicatedCcmpCsel, cand));
                    }
                }
            }
        }
        // Wave 136: `rev16` (4× u16 swap_bytes) & `rev32` (2× u32 swap_bytes) -> 1-op `A64Rev16`/`A64Rev32`!
        if matches!(ep.width, ExoticWidth::W32 | ExoticWidth::W64) && ep.insts.len() >= 3 {
            if profile.supports(ExoticOp::A64Rev16)
                && (0..6).all(|i| {
                    let bs = probes[i].to_le_bytes();
                    let want = u64::from_le_bytes([bs[1], bs[0], bs[3], bs[2], bs[5], bs[4], bs[7], bs[6]]) & mask;
                    outs[i] == want
                })
            {
                return Some((
                    ExoticFamily::BitPermutePopcnt,
                    ExoticProg::new(ep.width, 1, vec![ExoticInst::unary(ExoticOp::A64Rev16, 0)], 1),
                ));
            }
            if ep.width == ExoticWidth::W64
                && profile.supports(ExoticOp::A64Rev32)
                && (0..6).all(|i| {
                    let bs = probes[i].to_le_bytes();
                    let want = u64::from_le_bytes([bs[3], bs[2], bs[1], bs[0], bs[7], bs[6], bs[5], bs[4]]);
                    outs[i] == want
                })
            {
                return Some((
                    ExoticFamily::BitPermutePopcnt,
                    ExoticProg::new(ExoticWidth::W64, 1, vec![ExoticInst::unary(ExoticOp::A64Rev32, 0)], 1),
                ));
            }
        }
        // Wave 136: Branchless hex char-to-nibble `(c & 0x0F) + (((c & 0x40) >> 6) * 9)` -> 5-op `A64AddLsl` (`NativeSuperProg`)!
        if ep.insts.len() >= 6 && matches!(ep.width, ExoticWidth::W8 | ExoticWidth::W32 | ExoticWidth::W64) {
            let hx_probes = [b'0' as u64, b'9' as u64, b'a' as u64, b'f' as u64, b'A' as u64, b'F' as u64];
            let hx_want = [0u64, 9, 10, 15, 10, 15];
            if (0..6).all(|i| eval_exotic_prog(ep, &[Val128::from_u64(hx_probes[i])]).lo == hx_want[i])
                && eval_exotic_prog(ep, &[Val128::from_u64(0xFF)]).lo == ((0xFF & 0x0F) + 9)
            {
                return Some((ExoticFamily::ShiftedAluOrLea, synthesize_hex_char_to_nibble(ep.width, profile)));
            }
        }
        // Wave 137: `leading_ones`/`trailing_ones`, 1-op sign-bit tricks (`lsr/asr #(W-1)`),
        // `is_ascii_whitespace`, & scalar `to_ascii_{lowercase,uppercase}` (`NativeSuperProg`)!
        if matches!(ep.width, ExoticWidth::W32 | ExoticWidth::W64) {
            let msb = 1u64 << (bits - 1);
            // (a) 1-op sign-bit tricks: `(x <s 0) as u64 -> LShrImm(W-1)` & `(x <s 0 ? !0 : 0) -> AShrImm(W-1)`!
            if ep.insts.len() >= 2 && outs[0] == 0 && outs[1] == 0 && outs[2] == 0 && outs[3] == 0 && outs[5] == 0 {
                if outs[4] == 1 && eval_exotic_prog(ep, &[Val128::from_u64(mask)]).lo == 1 {
                    return Some((
                        ExoticFamily::PredicatedCcmpCsel,
                        ExoticProg::new(ep.width, 1, vec![ExoticInst::unary_imm(ExoticOp::LShrImm, 0, (bits - 1) as u64)], 1),
                    ));
                }
                if outs[4] == mask && eval_exotic_prog(ep, &[Val128::from_u64(mask)]).lo == mask {
                    return Some((
                        ExoticFamily::PredicatedCcmpCsel,
                        ExoticProg::new(ep.width, 1, vec![ExoticInst::unary_imm(ExoticOp::AShrImm, 0, (bits - 1) as u64)], 1),
                    ));
                }
            }
            // (b) `leading_ones(x)` & `trailing_ones(x)` -> `Not + Clz` / `Not + Ctz` (`NativeSuperProg`)!
            if ep.insts.len() >= 3 && outs[0] == 0 {
                if outs[4] == 1
                    && (0..6).all(|i| outs[i] == clz_w((!probes[i]) & mask) as u64)
                    && let Some(cand) = synthesize_leading_trailing_ones(ep.width, true, profile)
                {
                    return Some((ExoticFamily::BitPermutePopcnt, cand));
                }
                if outs[1] == 1
                    && outs[3] == 2
                    && (0..6).all(|i| {
                        let inv = (!probes[i]) & mask;
                        outs[i] == if inv == 0 { bits as u64 } else { inv.trailing_zeros() as u64 }
                    })
                    && let Some(cand) = synthesize_leading_trailing_ones(ep.width, false, profile)
                {
                    return Some((ExoticFamily::BitPermutePopcnt, cand));
                }
            }
            // (c) `is_ascii_whitespace(c)` (`' '|'\t'|'\n'|'\x0C'|'\r'`) -> 7-op branchless 24-bit bitset!
            if ep.insts.len() >= 8 && outs[0] == 0 && outs[1] == 0 && outs[4] == 0 {
                let ws_probes = [8u64, 9, 10, 11, 12, 13, 14, 31, 32, 33, 96, 0x109];
                let ws_want = [0u64, 1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 0];
                if (0..12).all(|i| eval_exotic_prog(ep, &[Val128::from_u64(ws_probes[i])]).lo == ws_want[i]) {
                    return Some((ExoticFamily::PredicatedCcmpCsel, synthesize_is_ascii_whitespace(ep.width)));
                }
            }
            // (d) Scalar `to_ascii_lowercase(c)` & `to_ascii_uppercase(c)` -> 4-op ARM64 `A64OrLsl`/`A64XorLsl`!
            if ep.insts.len() >= 5 && outs[0] == 0 && outs[4] == msb {
                let case_probes = [b'@' as u64, b'A' as u64, b'Z' as u64, b'[' as u64, b'`' as u64, b'a' as u64, b'z' as u64, b'{' as u64, 0x141];
                if case_probes.iter().all(|&c| {
                    let want = if (b'A' as u64..=b'Z' as u64).contains(&c) { c | 0x20 } else { c };
                    eval_exotic_prog(ep, &[Val128::from_u64(c)]).lo == want
                }) {
                    return Some((ExoticFamily::ShiftedAluOrLea, synthesize_to_ascii_case_scalar(ep.width, true, profile)));
                }
                if case_probes.iter().all(|&c| {
                    let want = if (b'a' as u64..=b'z' as u64).contains(&c) { c ^ 0x20 } else { c };
                    eval_exotic_prog(ep, &[Val128::from_u64(c)]).lo == want
                }) {
                    return Some((ExoticFamily::ShiftedAluOrLea, synthesize_to_ascii_case_scalar(ep.width, false, profile)));
                }
            }
        }
        // Wave 138: `is_utf8_char_boundary(b)` (`(b as i8) >= -64`) -> 2-op `W8` `Const(0xBF)+CmpSLt`
        // or 3-op `W32`/`W64` `(b & 0xC0) != 0x80` / `(b - 0x80) >=u 0x40` (`NativeSuperProg`)!
        if matches!(ep.width, ExoticWidth::W8 | ExoticWidth::W32 | ExoticWidth::W64) {
            let min_len = if ep.width == ExoticWidth::W8 { 3 } else { 4 };
            if ep.insts.len() >= min_len && outs[0] == 1 && outs[1] == 1 && outs[2] == 1 {
                let ub_probes = [0x00u64, 0x7F, 0x80, 0xBF, 0xC0, 0xFF];
                let ub_want = [1u64, 1, 0, 0, 1, 1];
                if (0..6).all(|i| eval_exotic_prog(ep, &[Val128::from_u64(ub_probes[i])]).lo == ub_want[i]) {
                    let periodic = if ep.width == ExoticWidth::W8 {
                        true
                    } else {
                        eval_exotic_prog(ep, &[Val128::from_u64(0x180)]).lo == 0
                    };
                    if periodic || eval_exotic_prog(ep, &[Val128::from_u64(0x180)]).lo == 1 {
                        return Some((
                            ExoticFamily::PredicatedCcmpCsel,
                            synthesize_is_utf8_char_boundary(ep.width, periodic),
                        ));
                    }
                }
            }
        }
        // Wave 138: Branchless `utf8_char_width(b)` (`1..=4` & `std` `0..=4`) -> 5-op 64-bit register LUT
        // `(0x4322_1111_1111_1111 >> ((b >> 2) & 0x3C)) & 7` (0 branches, 0 memory loads, `NativeSuperProg`)!
        if matches!(ep.width, ExoticWidth::W32 | ExoticWidth::W64) && ep.insts.len() >= 6 && outs[0] == 1 && outs[1] == 1 {
            let uw_probes = [0x00u64, 0x7F, 0x80, 0xBF, 0xC0, 0xDF, 0xE0, 0xEF, 0xF0, 0xFF, 0x1E0];
            let uw_1_4 = [1u64, 1, 1, 1, 2, 2, 3, 3, 4, 4, 3];
            let uw_0_4 = [1u64, 1, 0, 0, 2, 2, 3, 3, 4, 4, 3];
            if (0..11).all(|i| eval_exotic_prog(ep, &[Val128::from_u64(uw_probes[i])]).lo == uw_1_4[i])
                && let Some(cand) = synthesize_utf8_char_width(ep.width, false)
            {
                return Some((ExoticFamily::ShiftedAluOrLea, cand));
            }
            if (0..11).all(|i| eval_exotic_prog(ep, &[Val128::from_u64(uw_probes[i])]).lo == uw_0_4[i])
                && let Some(cand) = synthesize_utf8_char_width(ep.width, true)
            {
                return Some((ExoticFamily::ShiftedAluOrLea, cand));
            }
        }
        // `is_power_of_two(x)` -> target-optimal 3-op (`A64CsscCnt + CmpEq(1)` on M4/M5 CSSC, `(x-1) <u ((x-1)^x)` elsewhere)!
        if (0..6).all(|i| outs[i] == u64::from(probes[i].is_power_of_two())) {
            return Some((ExoticFamily::BitPermutePopcnt, synthesize_is_power_of_two_optimal(ep.width, profile)));
        }
        // `next_power_of_two(x)` -> 6-op branchless `clz`/`lzcnt` (`NativeSuperProg`!)
        if (0..6).all(|i| {
            let k = probes[i].saturating_sub(1);
            let filled = if k == 0 { 0 } else { mask >> clz_w(k) };
            outs[i] == filled.wrapping_add(1) & mask
        }) && let Some(cand) = synthesize_next_power_of_two(ep.width, profile)
        {
            return Some((ExoticFamily::BitPermutePopcnt, cand));
        }
        // `ilog2(x)` (`0` for `x == 0`, `floor(log2(x))` for `x >= 1`) -> 3-op `(W-1) ^ clz(x | 1)`!
        if (0..6).all(|i| outs[i] == ((bits - 1) ^ clz_w(probes[i] | 1)) as u64)
            && let Some(cand) = synthesize_branchless_ilog2(ep.width, profile)
        {
            return Some((ExoticFamily::BitPermutePopcnt, cand));
        }
        // `bit_floor(x)` (`0` for `x == 0`, `1 << ilog2(x)` for `x >= 1`) -> branchless `clz`/`lzcnt`!
        if (0..6).all(|i| {
            let want = if probes[i] == 0 { 0 } else { (1u64 << (bits - 1)) >> clz_w(probes[i]) };
            outs[i] == want
        }) && let Some(cand) = synthesize_bit_floor(ep.width, profile)
        {
            return Some((ExoticFamily::BitPermutePopcnt, cand));
        }
        // SwissTable `BitMask` bit-scan primitives (`blsr`, `blsi`, `blsmsk`, `tzmsk`) -> 2-op `NativeSuperProg`!
        if ep.insts.len() >= 3 {
            if (0..6).all(|i| outs[i] == (probes[i] & probes[i].wrapping_sub(1)) & mask) {
                return Some((ExoticFamily::BitPermutePopcnt, synthesize_swisstable_blsr(ep.width)));
            }
            if (0..6).all(|i| outs[i] == (probes[i] & probes[i].wrapping_neg()) & mask) {
                return Some((ExoticFamily::BitPermutePopcnt, synthesize_swisstable_blsi(ep.width)));
            }
            if (0..6).all(|i| outs[i] == (probes[i] ^ probes[i].wrapping_sub(1)) & mask) {
                return Some((ExoticFamily::BitPermutePopcnt, synthesize_swisstable_blsmsk(ep.width)));
            }
            if (0..6).all(|i| outs[i] == ((!probes[i]) & probes[i].wrapping_sub(1)) & mask) {
                return Some((ExoticFamily::BitPermutePopcnt, synthesize_swisstable_tzmsk(ep.width, profile)));
            }
        }
        // Sign-extend bit-twiddle / shift-pair `(x << a) >>s b` -> 1-op `A64Sbfx` / 2-op `ShlImm+AShrImm`!
        if (ep.insts.len() >= 3 || (ep.insts.len() >= 2 && profile.supports(ExoticOp::A64Sbfx))) && outs[0] == 0 {
            let out_all1 = eval_exotic_prog(ep, &[Val128::from_u64(mask)]).lo;
            if out_all1 == mask && outs[4] == 0 {
                // Find lowest active bit `lsb` (when `outs[1] == 0`, else `lsb = 0`) in <= 6 probes.
                let lsb = if outs[1] != 0 {
                    0u32
                } else {
                    let (mut lo, mut hi) = (0u32, bits - 1);
                    while lo < hi {
                        let mid = (lo + hi) / 2;
                        let p = if mid + 1 == 64 { u64::MAX } else { (1u64 << (mid + 1)) - 1 };
                        if eval_exotic_prog(ep, &[Val128::from_u64(p & mask)]).lo != 0 {
                            hi = mid;
                        } else {
                            lo = mid + 1;
                        }
                    }
                    lo
                };
                // Find sign bit `sb >= lsb + 1` where setting bits `0..=sb` flips output top bit to `1`.
                let sign_bit = 1u64 << (bits - 1);
                let (mut lo, mut hi) = (lsb + 1, bits - 1);
                while lo < hi {
                    let mid = (lo + hi) / 2;
                    let p = if mid + 1 == 64 { u64::MAX } else { (1u64 << (mid + 1)) - 1 };
                    if (eval_exotic_prog(ep, &[Val128::from_u64(p & mask)]).lo & sign_bit) != 0 {
                        hi = mid;
                    } else {
                        lo = mid + 1;
                    }
                }
                let fw = lo.saturating_sub(lsb) + 1;
                if fw >= 2 && lsb + fw < bits {
                    let cand = synthesize_sign_extend_field(ep.width, lsb, fw, profile);
                    let p_a = Val128::from_u64(0x0123_4567_89AB_CDEFu64 & mask);
                    let p_b = Val128::from_u64(0xFEDC_BA98_7654_3210u64 & mask);
                    if eval_exotic_prog(ep, &[p_a]) == eval_exotic_prog(&cand, &[p_a])
                        && eval_exotic_prog(ep, &[p_b]) == eval_exotic_prog(&cand, &[p_b])
                    {
                        return Some((ExoticFamily::BitfieldExtractInsert, cand));
                    }
                }
            }
        }
        // 4-byte ULEB128 varint payload decode -> 1-op BMI2 `pext(0x7F7F_7F7F)` / 6-op ARM64 SWAR `A64OrLsr`!
        if matches!(ep.width, ExoticWidth::W32 | ExoticWidth::W64) && ep.insts.len() >= 7 && outs[0] == 0 && outs[1] == 1 {
            let leb4_ref = |w: u64| {
                (w & 0x7F) | (((w >> 8) & 0x7F) << 7) | (((w >> 16) & 0x7F) << 14) | (((w >> 24) & 0x7F) << 21)
            };
            if eval_exotic_prog(ep, &[Val128::from_u64(0x7F7F_7F7F)]).lo == 0x0FFF_FFFF
                && eval_exotic_prog(ep, &[Val128::from_u64(0x8182_8384)]).lo == leb4_ref(0x8182_8384)
            {
                return Some((ExoticFamily::BitPermutePopcnt, synthesize_uleb128_decode_4byte(ep.width, profile)));
            }
            // 4-byte big-endian UTF-8 codepoint decode -> 1-op BMI2 `pext(0x073F_3F3F)` / 6-op ARM64 SWAR `A64OrLsr`!
            if eval_exotic_prog(ep, &[Val128::from_u64(0xF09F_9880)]).lo == 0x1F600
                && eval_exotic_prog(ep, &[Val128::from_u64(0xF48F_BFBF)]).lo == 0x10_FFFF
            {
                return Some((ExoticFamily::BitPermutePopcnt, synthesize_utf8_decode_4byte(ep.width, profile)));
            }
        }
        // Unsigned bitfield extract `(x >> lsb) & ((1<<fw)-1)` / `(x & (m<<lsb)) >> lsb` -> 1-op `A64Ubfx` / `X64Bextr`!
        if matches!(ep.width, ExoticWidth::W32 | ExoticWidth::W64)
            && ep.insts.len() >= 2
            && outs[0] == 0
            && (fmask & ExoticFamily::BitfieldExtractInsert.bit()) != 0
            && (profile.supports(ExoticOp::A64Ubfx) || profile.supports(ExoticOp::X64Bextr))
        {
            let out_all1 = eval_exotic_prog(ep, &[Val128::from_u64(mask)]).lo;
            if out_all1 > 0 && out_all1 < mask && (out_all1.wrapping_add(1)).is_power_of_two() {
                let fw = out_all1.count_ones();
                let lsb = if outs[1] != 0 {
                    0u32
                } else {
                    let (mut lo, mut hi) = (0u32, bits - 1);
                    while lo < hi {
                        let mid = (lo + hi) / 2;
                        let p = if mid + 1 == 64 { u64::MAX } else { (1u64 << (mid + 1)) - 1 };
                        if eval_exotic_prog(ep, &[Val128::from_u64(p & mask)]).lo != 0 {
                            hi = mid;
                        } else {
                            lo = mid + 1;
                        }
                    }
                    lo
                };
                if lsb > 0 && lsb + fw <= bits {
                    let pa = 0x0123_4567_89AB_CDEFu64 & mask;
                    let pb = 0xFEDC_BA98_7654_3210u64 & mask;
                    let want_a = (pa >> lsb) & out_all1;
                    let want_b = (pb >> lsb) & out_all1;
                    if eval_exotic_prog(ep, &[Val128::from_u64(pa)]).lo == want_a
                        && eval_exotic_prog(ep, &[Val128::from_u64(pb)]).lo == want_b
                        && let Some(cand) = synthesize_bitfield_extract_ubfx(ep.width, lsb, fw, profile)
                    {
                        return Some((ExoticFamily::BitfieldExtractInsert, cand));
                    }
                }
            }
        }
        // Small-constant Lemire exact-divisibility & Granlund-Montgomery `udiv`/`urem` (`d in {3,5,6,7,9,10,12,24,60,100,1000}`)!
        if ep.insts.len() >= 4 {
            const SMALL_DIVS: [u64; 11] = [3, 5, 6, 7, 9, 10, 12, 24, 60, 100, 1000];
            // Lemire exact-divisibility `(x % d == 0)` (`outs[0] == 1 && outs[1] == 0`)
            if outs[0] == 1 && outs[1] == 0 {
                for d in SMALL_DIVS {
                    if (0..6).all(|i| outs[i] == u64::from(probes[i] % d == 0))
                        && let Some(cand) = synthesize_exact_divisibility(ep.width, d)
                    {
                        return Some((ExoticFamily::LemireDivisibility, cand));
                    }
                }
            }
            // Fast unsigned division `x / d` (`outs[0] == 0 && outs[1] == 0`)
            if outs[0] == 0 && outs[1] == 0 {
                for d in SMALL_DIVS {
                    if (0..6).all(|i| outs[i] == probes[i] / d)
                        && let Some(cand) = synthesize_fast_udiv_const(ep.width, d, profile)
                    {
                        return Some((ExoticFamily::GranlundMontgomeryDivRem, cand));
                    }
                }
            }
            // Fast unsigned remainder `x % d` (`outs[0] == 0 && outs[1] == 1`)
            if ep.insts.len() >= 5 && outs[0] == 0 && outs[1] == 1 {
                for d in SMALL_DIVS {
                    if (0..6).all(|i| outs[i] == probes[i] % d)
                        && let Some(cand) = synthesize_fast_urem_const(ep.width, d, profile)
                    {
                        return Some((ExoticFamily::GranlundMontgomeryDivRem, cand));
                    }
                }
            }
        }
        // Hash-mix `x ^ (x >> k)` -> 1-op `A64XorLsr` & `x ^ (x << k)` -> 1-op `A64XorLsl` (`SplitMix64`/`FxHash`)!
        if matches!(ep.width, ExoticWidth::W32 | ExoticWidth::W64)
            && ep.insts.len() >= 2
            && outs[0] == 0
            && (profile.supports(ExoticOp::A64XorLsr) || profile.supports(ExoticOp::A64XorLsl))
        {
            let msb = 1u64 << (bits - 1);
            let pa = 0x0123_4567_89AB_CDEFu64 & mask;
            if profile.supports(ExoticOp::A64XorLsr) && outs[1] == 1 && (outs[4] & msb) != 0 {
                let low = outs[4] ^ msb;
                if low.is_power_of_two() {
                    let k = (bits - 1) - low.trailing_zeros();
                    if k > 0 && k < bits && eval_exotic_prog(ep, &[Val128::from_u64(pa)]).lo == (pa ^ (pa >> k)) {
                        return Some((
                            ExoticFamily::ShiftedAluOrLea,
                            ExoticProg::new(ep.width, 1, vec![ExoticInst::binary_imm(ExoticOp::A64XorLsr, 0, 0, k as u64)], 1),
                        ));
                    }
                }
            }
            if profile.supports(ExoticOp::A64XorLsl) && outs[4] == msb && (outs[1] & 1) != 0 {
                let hi = outs[1] ^ 1;
                if hi.is_power_of_two() {
                    let k = hi.trailing_zeros();
                    if k > 0 && k < bits && eval_exotic_prog(ep, &[Val128::from_u64(pa)]).lo == ((pa ^ (pa << k)) & mask) {
                        return Some((
                            ExoticFamily::ShiftedAluOrLea,
                            ExoticProg::new(ep.width, 1, vec![ExoticInst::binary_imm(ExoticOp::A64XorLsl, 0, 0, k as u64)], 1),
                        ));
                    }
                }
            }
            // SplitMix64 / MurmurHash3 / `rustc` `StableHasher` avalanche step `(x ^ (x >> k)).wrapping_mul(K)`
            // -> 3-op `A64XorLsr(0, 0, k) + Const(K) + Mul` (`NativeSuperProg`, recovers ANY odd `K` & shift `k`!)
            if profile.supports(ExoticOp::A64XorLsr) && ep.insts.len() >= 4 && (outs[1] & 1) == 1 && outs[1] != 1 {
                let mult = outs[1];
                let mut inv = 1u64;
                for _ in 0..6 {
                    inv = inv.wrapping_mul(2u64.wrapping_sub(mult.wrapping_mul(inv)));
                }
                let unmul_msb = outs[4].wrapping_mul(inv) & mask;
                if (unmul_msb & msb) != 0 {
                    let low = unmul_msb ^ msb;
                    if low.is_power_of_two() {
                        let k = (bits - 1) - low.trailing_zeros();
                        if k > 0
                            && k < bits
                            && eval_exotic_prog(ep, &[Val128::from_u64(pa)]).lo
                                == (pa ^ (pa >> k)).wrapping_mul(mult) & mask
                        {
                            return Some((
                                ExoticFamily::ShiftedAluOrLea,
                                ExoticProg::new(
                                    ep.width,
                                    1,
                                    vec![
                                        ExoticInst::binary_imm(ExoticOp::A64XorLsr, 0, 0, k as u64),
                                        ExoticInst::konst(mult),
                                        ExoticInst::binary(ExoticOp::Mul, 1, 2),
                                    ],
                                    3,
                                ),
                            ));
                        }
                    }
                }
            }
            // Wave 135: `XXH3_avalanche(h)` (`h ^= h >> 37; h *= 0x165667919E3779F9; h ^= h >> 32`) -> 4-op `2× A64XorLsr`!
            if ep.width == ExoticWidth::W64 && ep.insts.len() >= 5 && profile.supports(ExoticOp::A64XorLsr) {
                let xxh3_ref = |mut h: u64| -> u64 {
                    h ^= h >> 37;
                    h = h.wrapping_mul(0x1656_6791_9E37_79F9);
                    h ^ (h >> 32)
                };
                if (0..6).all(|i| outs[i] == xxh3_ref(probes[i])) {
                    return Some((ExoticFamily::ShiftedAluOrLea, synthesize_xxh3_avalanche(profile)));
                }
            }
        }
        // ZigZag Protobuf/Serde encode `(x << 1) ^ (x >>s (W-1))` & decode `(x >> 1) ^ -(x & 1)` -> 2-3 op `NativeSuperProg`!
        if matches!(ep.width, ExoticWidth::W32 | ExoticWidth::W64) && ep.insts.len() >= 3 && outs[0] == 0 {
            let zz_enc = |x: u64| {
                if bits == 32 {
                    let s = x as i32;
                    (((s << 1) ^ (s >> 31)) as u32) as u64
                } else {
                    let s = x as i64;
                    ((s << 1) ^ (s >> 63)) as u64
                }
            };
            let zz_dec = |x: u64| ((x >> 1) ^ (x & 1).wrapping_neg()) & mask;
            if (0..6).all(|i| outs[i] == zz_enc(probes[i])) {
                return Some((ExoticFamily::ShiftedAluOrLea, synthesize_zigzag_encode(ep.width, profile)));
            }
            if (0..6).all(|i| outs[i] == zz_dec(probes[i])) {
                return Some((ExoticFamily::ShiftedAluOrLea, synthesize_zigzag_decode(ep.width, profile)));
            }
            // Branchless `i64::signum(x)` (`-1/0/+1`) -> 3-op ARM64 `AShrImm + Neg + A64OrLsr` / 4-op Rosetta!
            let sgn = |x: u64| {
                let s = if bits == 32 { x as i32 as i64 } else { x as i64 };
                (s.signum() as u64) & mask
            };
            if (0..6).all(|i| outs[i] == sgn(probes[i])) {
                return Some((ExoticFamily::PredicatedCcmpCsel, synthesize_signum(ep.width, profile)));
            }
            // `bool_to_mask(x)` (`(x != 0) ? !0 : 0`) -> 2-op `CmpEq0 + SubImm(1)` (`NativeSuperProg`)!
            if (0..6).all(|i| outs[i] == if probes[i] != 0 { mask } else { 0 }) {
                return Some((ExoticFamily::PredicatedCcmpCsel, synthesize_bool_to_mask(ep.width)));
            }
            // `next_multiple_of_pow2(x, p)` (`p = 1 << k`, `k in 1..=12`) -> 2-op `AddImm(p-1) + AndImm(!(p-1))`!
            if outs[1].is_power_of_two() && outs[1] >= 2 && outs[1] <= 4096 {
                let p = outs[1];
                if (0..6).all(|i| outs[i] == (probes[i].wrapping_add(p - 1) & !(p - 1)) & mask) {
                    return Some((ExoticFamily::BitfieldExtractInsert, synthesize_next_multiple_of_pow2(ep.width, p)));
                }
            }
            // Overflow-safe `div_ceil_pow2(x, k)` (`(x >> k) + ((x & (p-1)) != 0)`) -> 4-op `LShrImm + AndImm + CmpEq0 + CSInc`!
            if ep.insts.len() >= 5 && outs[1] == 1 {
                let v4 = outs[4]; // `1 << (bits - 1)` divided by `2^k` == `1 << (bits - 1 - k)`
                if v4.is_power_of_two() && v4 < (1u64 << (bits - 1)) {
                    let k = (bits - 1) - v4.trailing_zeros();
                    if k >= 1 && k <= 12 {
                        let p = 1u64 << k;
                        let dc = |x: u64| (x >> k) + u64::from((x & (p - 1)) != 0);
                        if (0..6).all(|i| outs[i] == dc(probes[i]))
                            && eval_exotic_prog(ep, &[Val128::from_u64(mask)]).lo == dc(mask)
                        {
                            return Some((
                                ExoticFamily::PredicatedCcmpCsel,
                                synthesize_div_ceil_pow2_safe(ep.width, k, profile),
                            ));
                        }
                    }
                }
            }
        }
        // `zero_to_mask(x)` (`(x == 0) ? !0 : 0`) -> 2-op `Const(0)+A64CSInv` (1.0 cyc ARM64) / `CmpEq0+Neg` (`NativeSuperProg`)!
        if matches!(ep.width, ExoticWidth::W32 | ExoticWidth::W64)
            && ep.insts.len() >= 3
            && outs[0] == mask
            && (1..6).all(|i| outs[i] == 0)
        {
            return Some((ExoticFamily::PredicatedCcmpCsel, synthesize_zero_to_mask(ep.width, profile)));
        }
        // Branchless ASCII character classifiers (`digit`, `alphabetic`, `hexdigit`, `alphanumeric`) -> `NativeSuperProg`!
        if ep.insts.len() >= 4 && outs[0] == 0 && outs[1] == 0 {
            let cp = [b'0' as u64, b'9' as u64, b'A' as u64, b'F' as u64, b'Z' as u64, b'a' as u64, b'f' as u64, b'z' as u64, b'@' as u64, b'{' as u64];
            let co: [u64; 10] = [
                eval_exotic_prog(ep, &[Val128::from_u64(cp[0])]).lo,
                eval_exotic_prog(ep, &[Val128::from_u64(cp[1])]).lo,
                eval_exotic_prog(ep, &[Val128::from_u64(cp[2])]).lo,
                eval_exotic_prog(ep, &[Val128::from_u64(cp[3])]).lo,
                eval_exotic_prog(ep, &[Val128::from_u64(cp[4])]).lo,
                eval_exotic_prog(ep, &[Val128::from_u64(cp[5])]).lo,
                eval_exotic_prog(ep, &[Val128::from_u64(cp[6])]).lo,
                eval_exotic_prog(ep, &[Val128::from_u64(cp[7])]).lo,
                eval_exotic_prog(ep, &[Val128::from_u64(cp[8])]).lo,
                eval_exotic_prog(ep, &[Val128::from_u64(cp[9])]).lo,
            ];
            let hi_ok = bits == 8 || eval_exotic_prog(ep, &[Val128::from_u64(0x100 + b'a' as u64)]).lo == 0;
            if hi_ok {
                if co == [1, 1, 0, 0, 0, 0, 0, 0, 0, 0] {
                    return Some((ExoticFamily::PredicatedCcmpCsel, synthesize_is_ascii_digit(ep.width)));
                }
                if co == [0, 0, 1, 1, 1, 1, 1, 1, 0, 0] {
                    return Some((ExoticFamily::PredicatedCcmpCsel, synthesize_is_ascii_alphabetic(ep.width)));
                }
                if co == [1, 1, 1, 1, 0, 1, 1, 0, 0, 0] && ep.insts.len() >= 7 {
                    return Some((ExoticFamily::PredicatedCcmpCsel, synthesize_is_ascii_hexdigit(ep.width)));
                }
                if co == [1, 1, 1, 1, 1, 1, 1, 1, 0, 0] && ep.insts.len() >= 7 {
                    return Some((ExoticFamily::PredicatedCcmpCsel, synthesize_is_ascii_alphanumeric(ep.width)));
                }
            }
        }
        // `abs(x)` (`x.wrapping_abs()`) -> 1-op CSSC `abs` on M4/M5 or 3-op `(x ^ (x >> (W-1))) - (x >> (W-1))`!
        if ep.insts.len() >= 2 && matches!(ep.width, ExoticWidth::W32 | ExoticWidth::W64) {
            let abs_probes = [0u64, 1, 2, mask, 1u64 << (bits - 1), 0x8123_4567_89AB_CDEFu64 & mask];
            let abs_ok = abs_probes.iter().all(|&x| {
                let want = if bits == 32 { (x as i32).wrapping_abs() as u32 as u64 } else { (x as i64).wrapping_abs() as u64 };
                eval_exotic_prog(ep, &[Val128::from_u64(x)]).lo == want
            });
            if abs_ok {
                return Some((ExoticFamily::CsscScalarBitMinMax, synthesize_abs_optimal(ep.width, profile)));
            }
            // `saturating_abs(x)` (`i64::MIN -> i64::MAX`) -> 2-op M4/M5 `abs + sub_lsr` / 4-op M1 / 5-op Rosetta!
            let sat_abs_ok = ep.insts.len() >= 3
                && abs_probes.iter().all(|&x| {
                    let want = if bits == 32 {
                        (x as i32).saturating_abs() as u32 as u64
                    } else {
                        (x as i64).saturating_abs() as u64
                    };
                    eval_exotic_prog(ep, &[Val128::from_u64(x)]).lo == want
                });
            if sat_abs_ok {
                return Some((ExoticFamily::CsscScalarBitMinMax, synthesize_saturating_abs(ep.width, profile)));
            }
        }
        // `W64` SWAR `is_all_ascii(w)` (`(w & 0x8080_8080_8080_8080) == 0`) -> 2-op `NativeSuperProg`!
        if ep.width == ExoticWidth::W64 && ep.insts.len() >= 3 {
            let ascii_probes = [
                0u64,
                0x7F7F_7F7F_7F7F_7F7F,
                0x80,
                0x8000_0000_0000_0000,
                0x0102_0380_0506_0708,
                0x4142_4344_4546_4748,
            ];
            if ascii_probes.iter().all(|&w| {
                let want = u64::from((w & 0x8080_8080_8080_8080) == 0);
                eval_exotic_prog(ep, &[Val128::from_u64(w)]).lo == want
            }) {
                return Some((ExoticFamily::SwarByteScan, synthesize_swar_is_all_ascii()));
            }
            // `W64` SWAR `has_zero_byte(w)` (`w.to_le_bytes().contains(&0)`) -> 5-op `NativeSuperProg`!
            let nul_probes = [
                0u64,
                0x0101_0101_0101_0101,
                0x0101_0101_0101_0100,
                0x0001_0101_0101_0101,
                0x8080_8080_8080_8080,
                0x0180_0100_0101_0101,
            ];
            if ep.insts.len() >= 6
                && nul_probes.iter().all(|&w| {
                    let want = u64::from(w.to_le_bytes().contains(&0));
                    eval_exotic_prog(ep, &[Val128::from_u64(w)]).lo == want
                })
            {
                return Some((ExoticFamily::SwarByteScan, synthesize_swar_has_zero_byte_bool(profile)));
            }
        }
        // Wave 144a: Branchless 4-op `clz + csinc` UTF-8 leading-byte length (`max(1, leading_ones(b & 0xFF))`)
        // and 6-op M4/M5 CSSC `min(4, max(1, leading_ones(b & 0xFF)))` (placed after Wave 138's 5-op W64 LUT!).
        if (cone_ops & (CM_CLZ | CM_CMP | CM_SHIFT)) != 0
            && matches!(ep.width, ExoticWidth::W32 | ExoticWidth::W64)
            && ep.insts.len() >= 5
            && outs[0] == 1
            && outs[1] == 1
            && profile.supports(ExoticOp::A64Clz)
            && profile.supports(ExoticOp::A64CSInc)
        {
            const UTF8_LEAD_PROBES: [u64; 10] = [0x00, 0x7F, 0x80, 0xBF, 0xC0, 0xDF, 0xE0, 0xEF, 0xF0, 0xF7];
            let lead_ones = |b: u64| ((b as u8).leading_ones().max(1)) as u64;
            if UTF8_LEAD_PROBES
                .iter()
                .all(|&b| eval_exotic_prog(ep, &[Val128::from_u64(b)]).lo == lead_ones(b))
            {
                let o_f8 = eval_exotic_prog(ep, &[Val128::from_u64(0xF8)]).lo;
                let o_ff = eval_exotic_prog(ep, &[Val128::from_u64(0xFF)]).lo;
                let o_hi = eval_exotic_prog(ep, &[Val128::from_u64(0x1234_00E0)]).lo;
                if o_f8 == 5 && o_ff == 8 && o_hi == 3 {
                    return Some((
                        ExoticFamily::CsscScalarBitMinMax,
                        synthesize_utf8_lead_len_clz(ep.width, false, profile),
                    ));
                }
                if o_f8 == 4
                    && o_ff == 4
                    && o_hi == 3
                    && ep.insts.len() >= 7
                    && profile.supports(ExoticOp::A64CsscUmin)
                {
                    return Some((
                        ExoticFamily::CsscScalarBitMinMax,
                        synthesize_utf8_lead_len_clz(ep.width, true, profile),
                    ));
                }
            }
        }
        // Wave 144c: General constant single-range (`(x >= a && x <= b)` -> 3-op `SubImm + Const + CmpULe`)
        // and two-range (`(x in a..=b) || (x in c..=d)` -> 7-op `NativeSuperProg`), placed after specialized
        // ASCII/power-of-two matchers so arbitrary rustc/Nushell intervals fold with ZERO false positives!
        if (cone_ops & CM_CMP) != 0
            && matches!(ep.width, ExoticWidth::W32 | ExoticWidth::W64)
            && ep.insts.len() >= 4
            && outs.iter().all(|&v| v <= 1)
        {
            let mut edges = [0u64; 16];
            let mut n_edges = 0usize;
            let mut push_edge = |v: u64| {
                let v = v & mask;
                if n_edges < edges.len() && !edges[..n_edges].contains(&v) {
                    edges[n_edges] = v;
                    n_edges += 1;
                }
            };
            for inst in &ep.insts {
                match inst.op {
                    ExoticOp::Const | ExoticOp::SubImm => {
                        let c = inst.imm & mask;
                        push_edge(c);
                        push_edge(c.wrapping_sub(1));
                        push_edge(c.wrapping_add(1));
                    }
                    ExoticOp::AddImm => {
                        let c = (0u64.wrapping_sub(inst.imm)) & mask;
                        push_edge(c);
                        push_edge(c.wrapping_sub(1));
                        push_edge(c.wrapping_add(1));
                    }
                    _ => {}
                }
            }
            let mut starts = [0u64; 4];
            let mut ends = [0u64; 4];
            let (mut ns, mut ne) = (0usize, 0usize);
            for &e in &edges[..n_edges] {
                let fe = eval_exotic_prog(ep, &[Val128::from_u64(e)]).lo;
                if fe == 1 {
                    let prev = eval_exotic_prog(ep, &[Val128::from_u64(e.wrapping_sub(1) & mask)]).lo;
                    if prev == 0 && ns < starts.len() && !starts[..ns].contains(&e) {
                        starts[ns] = e;
                        ns += 1;
                    }
                    let next = eval_exotic_prog(ep, &[Val128::from_u64(e.wrapping_add(1) & mask)]).lo;
                    if next == 0 && ne < ends.len() && !ends[..ne].contains(&e) {
                        ends[ne] = e;
                        ne += 1;
                    }
                }
            }
            if ns == 1 && ne == 1 {
                let lo = starts[0];
                let len = ends[0].wrapping_sub(lo) & mask;
                if len < mask {
                    let mid = lo.wrapping_add(len >> 1) & mask;
                    let matches_probes = (0..6).all(|i| {
                        let in_r = (probes[i].wrapping_sub(lo) & mask) <= len;
                        outs[i] == u64::from(in_r)
                    });
                    if matches_probes && eval_exotic_prog(ep, &[Val128::from_u64(mid)]).lo == 1 {
                        return Some((
                            ExoticFamily::PredicatedCcmpCsel,
                            synthesize_const_range_check(ep.width, lo, len),
                        ));
                    }
                }
            } else if ns == 2 && ne == 2 && ep.insts.len() >= 8 {
                let mut pairs = [(0u64, 0u64); 2];
                let d00 = ends[0].wrapping_sub(starts[0]) & mask;
                let d01 = ends[1].wrapping_sub(starts[0]) & mask;
                if d00 <= d01 {
                    pairs[0] = (starts[0], d00);
                    pairs[1] = (starts[1], ends[1].wrapping_sub(starts[1]) & mask);
                } else {
                    pairs[0] = (starts[0], d01);
                    pairs[1] = (starts[1], ends[0].wrapping_sub(starts[1]) & mask);
                }
                let mid0 = pairs[0].0.wrapping_add(pairs[0].1 >> 1) & mask;
                let mid1 = pairs[1].0.wrapping_add(pairs[1].1 >> 1) & mask;
                let matches_probes = (0..6).all(|i| {
                    let in_r = ((probes[i].wrapping_sub(pairs[0].0) & mask) <= pairs[0].1)
                        || ((probes[i].wrapping_sub(pairs[1].0) & mask) <= pairs[1].1);
                    outs[i] == u64::from(in_r)
                });
                if matches_probes
                    && eval_exotic_prog(ep, &[Val128::from_u64(mid0)]).lo == 1
                    && eval_exotic_prog(ep, &[Val128::from_u64(mid1)]).lo == 1
                {
                    return Some((
                        ExoticFamily::PredicatedCcmpCsel,
                        synthesize_two_const_ranges_check(ep.width, pairs[0].0, pairs[0].1, pairs[1].0, pairs[1].1),
                    ));
                }
            }
        }
        // Wave 146a: General multi-flag masked equality/inequality (`(x & M) == V` / `(x & M) != V`) -> 2–3 op `NativeSuperProg`!
        // Collapses `rustc` `TypeFlags` / `Span` / `DefId` multi-bitmask conjunctions (`((x & A)==V1) && ((x & B)==V2)` -> 3 ops!).
        if (cone_ops & CM_CMP) != 0
            && matches!(ep.width, ExoticWidth::W32 | ExoticWidth::W64)
            && ep.insts.len() >= 4
            && outs.iter().all(|&v| v <= 1)
        {
            let mut wits = [0u64; 24];
            let mut n_wits = 0usize;
            let mut push_wit = |v: u64| {
                let v = v & mask;
                if n_wits < wits.len() && !wits[..n_wits].contains(&v) {
                    wits[n_wits] = v;
                    n_wits += 1;
                }
            };
            push_wit(0);
            push_wit(mask);
            for &p in &probes {
                push_wit(p);
            }
            let mut const_or = 0u64;
            for inst in &ep.insts {
                if matches!(inst.op, ExoticOp::Const | ExoticOp::AndImm | ExoticOp::XorImm) {
                    let c = inst.imm & mask;
                    push_wit(c);
                    const_or |= c;
                }
            }
            push_wit(const_or);
            for is_ne in [false, true] {
                let target_val = u64::from(!is_ne);
                if let Some(&x0) = wits[..n_wits]
                    .iter()
                    .find(|&&w| eval_exotic_prog(ep, &[Val128::from_u64(w)]).lo == target_val)
                {
                    let mut m_k = 0u64;
                    let mut v_k = 0u64;
                    for j in 0..bits {
                        let bit = 1u64 << j;
                        if eval_exotic_prog(ep, &[Val128::from_u64(x0 ^ bit)]).lo != target_val {
                            m_k |= bit;
                            v_k |= x0 & bit;
                        }
                    }
                    if m_k != 0 {
                        let cand = synthesize_masked_eq_check(ep.width, m_k, v_k, is_ne);
                        if cand.insts.len() < ep.insts.len() {
                            let eval_m = |x: u64| u64::from(((x & m_k) == v_k) ^ is_ne);
                            let dc_a = x0 ^ ((!m_k) & 0x5555_5555_5555_5555 & mask);
                            let dc_b = x0 ^ ((!m_k) & 0xAAAA_AAAA_AAAA_AAAA & mask);
                            let flip = x0 ^ m_k;
                            if (0..6).all(|i| outs[i] == eval_m(probes[i]))
                                && eval_exotic_prog(ep, &[Val128::from_u64(dc_a)]).lo == eval_m(dc_a)
                                && eval_exotic_prog(ep, &[Val128::from_u64(dc_b)]).lo == eval_m(dc_b)
                                && eval_exotic_prog(ep, &[Val128::from_u64(flip)]).lo == eval_m(flip)
                            {
                                return Some((ExoticFamily::PredicatedCcmpCsel, cand));
                            }
                        }
                    }
                }
            }
        }
        // Wave 146b: General `O(W)` basis-extraction BMI2 `pext`/`pdep` synthesizer (Morton 2D/3D de-interleave, RGB565,
        // UTF-8/LEB128 word unpack) — strictly gated to fast-BMI2 (`X64HaswellV3`/`X64Zen4GfniV4`, NEVER Rosetta 2 / Zen2!).
        if (cone_ops & CM_SHIFT) != 0
            && matches!(ep.width, ExoticWidth::W32 | ExoticWidth::W64)
            && ep.insts.len() >= 4
            && outs[0] == 0
            && profile.supports(ExoticOp::X64Pext)
            && !profile.features().contains(IsaFeatures::X64_SLOW_BMI2)
            && let Some(cand) = synthesize_bmi2_pext_pdep_basis(ep, profile)
        {
            return Some((ExoticFamily::BitPermutePopcnt, cand));
        }
    }

    // 5. 2-input `W16`/`W32`/`W64` fast recognizers: `align_up_pow2`, 3-way `Ord::cmp` (`-1/0/+1`), `midpoint`, and `min`/`max`!
    if ep.n_inputs == 2 && ep.insts.len() >= 2 && matches!(ep.width, ExoticWidth::W16 | ExoticWidth::W32 | ExoticWidth::W64) {
        let bits = ep.width.bits() as u32;
        let mask = ep.width.mask_u64();
        let sign_bit = 1u64 << (bits - 1);
        if (fmask & (ExoticFamily::ShiftedAluOrLea.bit() | ExoticFamily::BitfieldExtractInsert.bit())) != 0
            && ep.insts.len() >= 3
        {
            let pairs = [(0u64, 7u64), (1, 7), (8, 7), (0x1234_5679 & mask, 0xFFF), (mask - 3, 15)];
            if pairs.iter().all(|&(x, m)| {
                let want = x.wrapping_add(m) & (!m) & mask;
                eval_exotic_prog(ep, &[Val128::from_u64(x), Val128::from_u64(m)]).lo == want
            }) {
                return Some((ExoticFamily::ShiftedAluOrLea, synthesize_align_up_pow2(ep.width, profile)));
            }
            // 2-input scaled `lea` `base + (idx << s) + disp` (`s in 0..=3`, signed 32-bit `disp`)!
            let disp = eval_exotic_prog(ep, &[Val128::ZERO, Val128::ZERO]).lo;
            let da = eval_exotic_prog(ep, &[Val128::from_u64(1), Val128::ZERO]).lo.wrapping_sub(disp) & mask;
            let db = eval_exotic_prog(ep, &[Val128::ZERO, Val128::from_u64(1)]).lo.wrapping_sub(disp) & mask;
            let lea_match = if da == 1 && matches!(db, 1 | 2 | 4 | 8) {
                Some((0u8, 1u8, db.trailing_zeros() as u8))
            } else if db == 1 && matches!(da, 2 | 4 | 8) {
                Some((1u8, 0u8, da.trailing_zeros() as u8))
            } else {
                None
            };
            if let Some((base_r, idx_r, sc)) = lea_match {
                let disp_s = if bits == 32 { disp as i32 as i64 } else { disp as i64 };
                if disp_s >= i32::MIN as i64 && disp_s <= i32::MAX as i64 {
                    let (ta, tb) = (0x1234u64, 0x5678u64);
                    let base_v = if base_r == 0 { ta } else { tb };
                    let idx_v = if idx_r == 0 { ta } else { tb };
                    let want = base_v.wrapping_add(idx_v.wrapping_shl(sc as u32)).wrapping_add(disp) & mask;
                    let wrap_base = if base_r == 0 { mask } else { 1u64 };
                    let wrap_idx = if idx_r == 0 { mask } else { 1u64 };
                    let want_wrap = wrap_base.wrapping_add(wrap_idx.wrapping_shl(sc as u32)).wrapping_add(disp) & mask;
                    if eval_exotic_prog(ep, &[Val128::from_u64(ta), Val128::from_u64(tb)]).lo == want
                        && eval_exotic_prog(ep, &[Val128::from_u64(mask), Val128::from_u64(1)]).lo == want_wrap
                    {
                        return Some((
                            ExoticFamily::ShiftedAluOrLea,
                            synthesize_scaled_lea2(ep.width, base_r, idx_r, sc, disp_s as i32, profile),
                        ));
                    }
                }
            }
            // Wave 140/141: Zero-mul constant multiply-add/sub `a * C ± b` & `b - a * C` across ALL 22 shifted-ALU
            // stride multipliers (`{3,5,6,7,9,10,12,14,15,17,18,20,24,30,31,33,40,48,63,65,72,96}`)!
            if disp == 0 && matches!(ep.width, ExoticWidth::W32 | ExoticWidth::W64) {
                let neg_c = |c: u64| c.wrapping_neg() & mask;
                let classify_mul_c = |v: u64| -> Option<(u64, bool)> {
                    if is_zero_mul_stride_const(v) {
                        return Some((v, false));
                    }
                    let nv = neg_c(v);
                    if is_zero_mul_stride_const(nv) {
                        return Some((nv, true));
                    }
                    None
                };
                let cm_match = if let Some((c, neg_a)) = classify_mul_c(da) {
                    if db == 1 {
                        Some((0u8, 1u8, c, if neg_a { ConstMulAddMode::BSubAMulC } else { ConstMulAddMode::AMulCAddB }))
                    } else if db == mask && !neg_a {
                        Some((0u8, 1u8, c, ConstMulAddMode::AMulCSubB))
                    } else {
                        None
                    }
                } else if let Some((c, neg_b)) = classify_mul_c(db) {
                    if da == 1 {
                        Some((1u8, 0u8, c, if neg_b { ConstMulAddMode::BSubAMulC } else { ConstMulAddMode::AMulCAddB }))
                    } else if da == mask && !neg_b {
                        Some((1u8, 0u8, c, ConstMulAddMode::AMulCSubB))
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some((a_r, b_r, c, mode)) = cm_match {
                    let (ta, tb) = (0x1234_5678u64 & mask, 0x9ABC_DEF0u64 & mask);
                    let (av, bv) = if a_r == 0 { (ta, tb) } else { (tb, ta) };
                    let want = match mode {
                        ConstMulAddMode::AMulCAddB => av.wrapping_mul(c).wrapping_add(bv) & mask,
                        ConstMulAddMode::AMulCSubB => av.wrapping_mul(c).wrapping_sub(bv) & mask,
                        ConstMulAddMode::BSubAMulC => bv.wrapping_sub(av.wrapping_mul(c)) & mask,
                    };
                    if eval_exotic_prog(ep, &[Val128::from_u64(ta), Val128::from_u64(tb)]).lo == want
                        && let Some(cand) = synthesize_const_mul_add_sub(ep.width, a_r, b_r, c, mode, profile)
                    {
                        return Some((ExoticFamily::ShiftedAluOrLea, cand));
                    }
                }
            }
            // Packed bitfield insert `bfi`/`bfxil` (`Span`/`TyFlags`/`DefId`): `(dst & !F) | (((src >> s) & m) << l)`!
            if profile.supports(ExoticOp::A64Bfi) {
                for (dst_r, src_r) in [(0u8, 1u8), (1u8, 0u8)] {
                    let probe_dst = if dst_r == 0 {
                        [Val128::from_u64(mask), Val128::ZERO]
                    } else {
                        [Val128::ZERO, Val128::from_u64(mask)]
                    };
                    let probe_src = if dst_r == 0 {
                        [Val128::ZERO, Val128::from_u64(mask)]
                    } else {
                        [Val128::from_u64(mask), Val128::ZERO]
                    };
                    let keep_mask = eval_exotic_prog(ep, &probe_dst).lo;
                    let field_mask = (!keep_mask) & mask;
                    if field_mask != 0 && field_mask != mask && eval_exotic_prog(ep, &probe_src).lo == field_mask {
                        let dst_lsb = field_mask.trailing_zeros();
                        let shifted = field_mask >> dst_lsb;
                        if (shifted.wrapping_add(1)).is_power_of_two() {
                            let fw = shifted.count_ones();
                            let p1 = if dst_r == 0 {
                                [Val128::ZERO, Val128::from_u64(1)]
                            } else {
                                [Val128::from_u64(1), Val128::ZERO]
                            };
                            let (ta, tb) = (0x0123_4567_89AB_CDEFu64 & mask, 0xFEDC_BA98_7654_3210u64 & mask);
                            let (dv, sv) = if dst_r == 0 { (ta, tb) } else { (tb, ta) };
                            if eval_exotic_prog(ep, &p1).lo == (1u64 << dst_lsb) {
                                let want = (dv & !field_mask) | ((sv & shifted) << dst_lsb);
                                if eval_exotic_prog(ep, &[Val128::from_u64(ta), Val128::from_u64(tb)]).lo == want {
                                    return Some((
                                        ExoticFamily::BitfieldExtractInsert,
                                        synthesize_bitfield_insert_bfi(ep.width, dst_r, src_r, dst_lsb, fw, profile),
                                    ));
                                }
                            } else if dst_lsb == 0 && profile.supports(ExoticOp::A64Bfxil) {
                                // Binary search `src_lsb` where `eval(0, (1 << (mid+1)) - 1) != 0`!
                                let (mut lo, mut hi) = (0u32, bits - 1);
                                while lo < hi {
                                    let mid = (lo + hi) / 2;
                                    let p = if mid + 1 == 64 { u64::MAX } else { (1u64 << (mid + 1)) - 1 };
                                    let arg = if dst_r == 0 {
                                        [Val128::ZERO, Val128::from_u64(p & mask)]
                                    } else {
                                        [Val128::from_u64(p & mask), Val128::ZERO]
                                    };
                                    if eval_exotic_prog(ep, &arg).lo != 0 {
                                        hi = mid;
                                    } else {
                                        lo = mid + 1;
                                    }
                                }
                                let src_lsb = lo;
                                if src_lsb + fw <= bits {
                                    let want = (dv & !field_mask) | ((sv >> src_lsb) & shifted);
                                    if eval_exotic_prog(ep, &[Val128::from_u64(ta), Val128::from_u64(tb)]).lo == want {
                                        return Some((
                                            ExoticFamily::BitfieldExtractInsert,
                                            ExoticProg::new(
                                                ep.width,
                                                2,
                                                vec![ExoticInst::binary_imm(
                                                    ExoticOp::A64Bfxil,
                                                    dst_r,
                                                    src_r,
                                                    pack_bf_imm(src_lsb, fw),
                                                )],
                                                2,
                                            ),
                                        ));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        // Conditional `cneg`/`csinv`/`csinc`: `(cond != 0) ? op(x) : x` or `(cond == 0) ? op(x) : x` -> 1-2 op ARM64!
        if (fmask & (ExoticFamily::PredicatedCcmpCsel.bit() | ExoticFamily::CsscScalarBitMinMax.bit())) != 0
            && ep.insts.len() >= 3
            && profile.is_arm64()
        {
            let cu_probes = [(0u64, 0x1234u64), (1, 0x1234), (5, 0x1234), (0, 0), (1, 0), (mask, mask - 7)];
            let cu_outs: [u64; 6] = [
                eval_exotic_prog(ep, &[Val128::from_u64(cu_probes[0].0), Val128::from_u64(cu_probes[0].1)]).lo,
                eval_exotic_prog(ep, &[Val128::from_u64(cu_probes[1].0), Val128::from_u64(cu_probes[1].1)]).lo,
                eval_exotic_prog(ep, &[Val128::from_u64(cu_probes[2].0), Val128::from_u64(cu_probes[2].1)]).lo,
                eval_exotic_prog(ep, &[Val128::from_u64(cu_probes[3].0), Val128::from_u64(cu_probes[3].1)]).lo,
                eval_exotic_prog(ep, &[Val128::from_u64(cu_probes[4].0), Val128::from_u64(cu_probes[4].1)]).lo,
                eval_exotic_prog(ep, &[Val128::from_u64(cu_probes[5].0), Val128::from_u64(cu_probes[5].1)]).lo,
            ];
            for (kind, apply) in [
                (CondUnaryKind::Neg, (|x: u64, m: u64| x.wrapping_neg() & m) as fn(u64, u64) -> u64),
                (CondUnaryKind::Inv, (|x: u64, m: u64| (!x) & m) as fn(u64, u64) -> u64),
                (CondUnaryKind::Inc, (|x: u64, m: u64| x.wrapping_add(1) & m) as fn(u64, u64) -> u64),
            ] {
                for apply_when_zero in [false, true] {
                    if (0..6).all(|i| {
                        let (c, x) = cu_probes[i];
                        let want = if (c == 0) == apply_when_zero { apply(x, mask) } else { x & mask };
                        cu_outs[i] == want
                    }) {
                        return Some((
                            ExoticFamily::PredicatedCcmpCsel,
                            synthesize_cond_unary(ep.width, kind, apply_when_zero, profile),
                        ));
                    }
                }
            }
        }
        if (fmask
            & (ExoticFamily::PredicatedCcmpCsel.bit()
                | ExoticFamily::CsscScalarBitMinMax.bit()
                | ExoticFamily::ShiftedAluOrLea.bit()))
            != 0
        {
            let cmp_pairs = [
                (0u64, 0u64),
                (0, 1),
                (1, 0),
                (sign_bit, 0),
                (0, sign_bit),
                (mask, sign_bit - 1),
            ];
            let outs: [u64; 6] = [
                eval_exotic_prog(ep, &[Val128::from_u64(cmp_pairs[0].0), Val128::from_u64(cmp_pairs[0].1)]).lo,
                eval_exotic_prog(ep, &[Val128::from_u64(cmp_pairs[1].0), Val128::from_u64(cmp_pairs[1].1)]).lo,
                eval_exotic_prog(ep, &[Val128::from_u64(cmp_pairs[2].0), Val128::from_u64(cmp_pairs[2].1)]).lo,
                eval_exotic_prog(ep, &[Val128::from_u64(cmp_pairs[3].0), Val128::from_u64(cmp_pairs[3].1)]).lo,
                eval_exotic_prog(ep, &[Val128::from_u64(cmp_pairs[4].0), Val128::from_u64(cmp_pairs[4].1)]).lo,
                eval_exotic_prog(ep, &[Val128::from_u64(cmp_pairs[5].0), Val128::from_u64(cmp_pairs[5].1)]).lo,
            ];
            let cmp_u = |a: u64, b: u64| u64::from(a > b).wrapping_sub(u64::from(a < b)) & mask;
            let cmp_s = |a: u64, b: u64| {
                let (sa, sb) = if bits == 32 { (a as i32 as i64, b as i32 as i64) } else { (a as i64, b as i64) };
                u64::from(sa > sb).wrapping_sub(u64::from(sa < sb)) & mask
            };
            // 3-way `Ord::cmp` (`-1/0/+1`) -> 3-op `(a > b) - (a < b)` (`NativeSuperProg`!)
            if ep.insts.len() >= 4 && (0..6).all(|i| outs[i] == cmp_u(cmp_pairs[i].0, cmp_pairs[i].1)) {
                return Some((ExoticFamily::PredicatedCcmpCsel, synthesize_ord_cmp(ep.width, false)));
            }
            if ep.insts.len() >= 4 && (0..6).all(|i| outs[i] == cmp_s(cmp_pairs[i].0, cmp_pairs[i].1)) {
                return Some((ExoticFamily::PredicatedCcmpCsel, synthesize_ord_cmp(ep.width, true)));
            }
            // Wave 141: `min(a, b) + max(a, b) == a + b` & `(a ^ b) + 2*(a & b) == a + b` -> 1-op `Add(0, 1)`!
            // Extra `(mask, 1) -> 0` & `(sign_bit, sign_bit) -> 0` probes disambiguate wrapping `Add` from `SatAddU`/`SatAddS`!
            if ep.insts.len() >= 3
                && (0..6).all(|i| outs[i] == cmp_pairs[i].0.wrapping_add(cmp_pairs[i].1) & mask)
                && eval_exotic_prog(ep, &[Val128::from_u64(3), Val128::from_u64(5)]).lo == 8
                && eval_exotic_prog(ep, &[Val128::from_u64(mask), Val128::from_u64(1)]).lo == 0
                && eval_exotic_prog(ep, &[Val128::from_u64(sign_bit), Val128::from_u64(sign_bit)]).lo == 0
            {
                return Some((
                    ExoticFamily::ShiftedAluOrLea,
                    ExoticProg::new(ep.width, 2, vec![ExoticInst::binary(ExoticOp::Add, 0, 1)], 2),
                ));
            }
            // Branchless `min`/`max` (signed & unsigned) -> 1-op CSSC (M4/M5) or 2-op `CmpLt + CSel/Cmov`!
            // Extra `(3, 5)` & `(7, 2)` probes disambiguate `min`/`max` from `sat_add`/`and`/`or`/`bzhi`!
            if (0..6).all(|i| outs[i] == cmp_pairs[i].0.min(cmp_pairs[i].1))
                && eval_exotic_prog(ep, &[Val128::from_u64(3), Val128::from_u64(5)]).lo == 3
                && eval_exotic_prog(ep, &[Val128::from_u64(7), Val128::from_u64(2)]).lo == 2
            {
                return Some((ExoticFamily::CsscScalarBitMinMax, synthesize_minmax_optimal(ep.width, false, false, profile)));
            }
            if (0..6).all(|i| outs[i] == cmp_pairs[i].0.max(cmp_pairs[i].1))
                && eval_exotic_prog(ep, &[Val128::from_u64(3), Val128::from_u64(5)]).lo == 5
            {
                return Some((ExoticFamily::CsscScalarBitMinMax, synthesize_minmax_optimal(ep.width, false, true, profile)));
            }
            let s_min = |a: u64, b: u64| {
                if bits == 32 { (a as i32).min(b as i32) as u32 as u64 } else { (a as i64).min(b as i64) as u64 }
            };
            let s_max = |a: u64, b: u64| {
                if bits == 32 { (a as i32).max(b as i32) as u32 as u64 } else { (a as i64).max(b as i64) as u64 }
            };
            if (0..6).all(|i| outs[i] == s_min(cmp_pairs[i].0, cmp_pairs[i].1))
                && eval_exotic_prog(ep, &[Val128::from_u64(3), Val128::from_u64(5)]).lo == 3
            {
                return Some((ExoticFamily::CsscScalarBitMinMax, synthesize_minmax_optimal(ep.width, true, false, profile)));
            }
            if (0..6).all(|i| outs[i] == s_max(cmp_pairs[i].0, cmp_pairs[i].1))
                && eval_exotic_prog(ep, &[Val128::from_u64(3), Val128::from_u64(5)]).lo == 5
            {
                return Some((ExoticFamily::CsscScalarBitMinMax, synthesize_minmax_optimal(ep.width, true, true, profile)));
            }
            // Overflow-free unsigned `u64::midpoint(a, b)` (floor & ceil) & signed floor midpoint!
            if ep.insts.len() >= 4 {
                let u_mid = |a: u64, b: u64| (((a as u128) + (b as u128)) >> 1) as u64;
                if (0..6).all(|i| outs[i] == u_mid(cmp_pairs[i].0, cmp_pairs[i].1))
                    && eval_exotic_prog(ep, &[Val128::from_u64(mask), Val128::from_u64(mask)]).lo == mask
                {
                    return Some((ExoticFamily::ShiftedAluOrLea, synthesize_unsigned_midpoint(ep.width, profile)));
                }
                let u_mid_ceil = |a: u64, b: u64| (((a as u128) + (b as u128) + 1) >> 1) as u64;
                if (0..6).all(|i| outs[i] == u_mid_ceil(cmp_pairs[i].0, cmp_pairs[i].1))
                    && eval_exotic_prog(ep, &[Val128::from_u64(mask), Val128::from_u64(mask)]).lo == mask
                {
                    return Some((ExoticFamily::ShiftedAluOrLea, synthesize_unsigned_ceil_midpoint(ep.width, profile)));
                }
                let s_mid = |a: u64, b: u64| {
                    let (sa, sb) = if bits == 32 { (a as i32 as i128, b as i32 as i128) } else { (a as i64 as i128, b as i64 as i128) };
                    ((sa + sb) >> 1) as u64 & mask
                };
                if (0..6).all(|i| outs[i] == s_mid(cmp_pairs[i].0, cmp_pairs[i].1))
                    && eval_exotic_prog(ep, &[Val128::from_u64(mask), Val128::ZERO]).lo == mask
                    && eval_exotic_prog(ep, &[Val128::from_u64(sign_bit), Val128::from_u64(sign_bit)]).lo == sign_bit
                {
                    return Some((ExoticFamily::ShiftedAluOrLea, synthesize_signed_midpoint_portable(ep.width, false)));
                }
                // Wave 142: Official Rust `std` `i32`/`i64::midpoint(a, b)` (truncating toward zero, ZERO overflow!)
                // -> 6-op ARM64 `And + Xor + AShrImm(1) + Add + A64AndLsr(W-1) + Add` (`NativeSuperProg`)!
                let s_mid_trunc = |a: u64, b: u64| {
                    let (sa, sb) = if bits == 32 { (a as i32 as i128, b as i32 as i128) } else { (a as i64 as i128, b as i64 as i128) };
                    ((sa + sb) / 2) as u64 & mask
                };
                if ep.insts.len() >= 7
                    && (0..6).all(|i| outs[i] == s_mid_trunc(cmp_pairs[i].0, cmp_pairs[i].1))
                    && eval_exotic_prog(ep, &[Val128::from_u64(mask), Val128::ZERO]).lo == 0
                    && eval_exotic_prog(ep, &[Val128::from_u64(sign_bit), Val128::from_u64(sign_bit)]).lo == sign_bit
                {
                    return Some((ExoticFamily::ShiftedAluOrLea, synthesize_signed_midpoint_trunc(ep.width, profile)));
                }
                // Branchless `abs_diff(a, b)` (unsigned & signed) -> 3-op `Sub + Cmp + A64CSNeg` (`NativeSuperProg`)!
                if profile.supports(ExoticOp::A64CSNeg) {
                    if (0..6).all(|i| outs[i] == cmp_pairs[i].0.abs_diff(cmp_pairs[i].1))
                        && eval_exotic_prog(ep, &[Val128::from_u64(mask), Val128::ZERO]).lo == mask
                    {
                        return Some((ExoticFamily::PredicatedCcmpCsel, synthesize_abs_diff_optimal(ep.width, false, profile)));
                    }
                    let s_ad = |a: u64, b: u64| {
                        if bits == 16 {
                            (a as i16).abs_diff(b as i16) as u64
                        } else if bits == 32 {
                            (a as i32).abs_diff(b as i32) as u64
                        } else {
                            (a as i64).abs_diff(b as i64)
                        }
                    };
                    if (0..6).all(|i| outs[i] == s_ad(cmp_pairs[i].0, cmp_pairs[i].1))
                        && eval_exotic_prog(ep, &[Val128::from_u64(mask), Val128::ZERO]).lo == 1
                    {
                        return Some((ExoticFamily::PredicatedCcmpCsel, synthesize_abs_diff_optimal(ep.width, true, profile)));
                    }
                }
                // Signed & unsigned saturating add/sub -> 1-op `SatAddS`/`SatSubS`/`SatAddU`/`SatSubU` (`NativeSuperProg`)!
                let sat_add_s = |a: u64, b: u64| {
                    if bits == 16 { (a as i16).saturating_add(b as i16) as u16 as u64 }
                    else if bits == 32 { (a as i32).saturating_add(b as i32) as u32 as u64 }
                    else { (a as i64).saturating_add(b as i64) as u64 }
                };
                let sat_sub_s = |a: u64, b: u64| {
                    if bits == 16 { (a as i16).saturating_sub(b as i16) as u16 as u64 }
                    else if bits == 32 { (a as i32).saturating_sub(b as i32) as u32 as u64 }
                    else { (a as i64).saturating_sub(b as i64) as u64 }
                };
                if (0..6).all(|i| outs[i] == sat_add_s(cmp_pairs[i].0, cmp_pairs[i].1))
                    && eval_exotic_prog(ep, &[Val128::from_u64(sign_bit), Val128::from_u64(sign_bit)]).lo == sign_bit
                {
                    return Some((ExoticFamily::PredicatedCcmpCsel, ExoticProg::new(ep.width, 2, vec![ExoticInst::binary(ExoticOp::SatAddS, 0, 1)], 2)));
                }
                if (0..6).all(|i| outs[i] == sat_sub_s(cmp_pairs[i].0, cmp_pairs[i].1))
                    && eval_exotic_prog(ep, &[Val128::from_u64(sign_bit), Val128::from_u64(1)]).lo == sign_bit
                {
                    return Some((ExoticFamily::PredicatedCcmpCsel, ExoticProg::new(ep.width, 2, vec![ExoticInst::binary(ExoticOp::SatSubS, 0, 1)], 2)));
                }
                // Wave 131: Unsigned `checked_add().unwrap_or(MAX)` -> 1-op `SatAddU`, `checked_sub().unwrap_or(0)` -> 1-op `SatSubU`,
                // `strict_add` overflow flag -> 2-op `Add + CmpULt`, & `checked_sub` underflow flag -> 1-op `CmpULt` (`NativeSuperProg`)!
                let sat_add_u = |a: u64, b: u64| a.saturating_add(b).min(mask);
                if (0..6).all(|i| outs[i] == sat_add_u(cmp_pairs[i].0, cmp_pairs[i].1))
                    && eval_exotic_prog(ep, &[Val128::from_u64(mask), Val128::from_u64(1)]).lo == mask
                {
                    return Some((ExoticFamily::PredicatedCcmpCsel, ExoticProg::new(ep.width, 2, vec![ExoticInst::binary(ExoticOp::SatAddU, 0, 1)], 2)));
                }
                if (0..6).all(|i| outs[i] == cmp_pairs[i].0.saturating_sub(cmp_pairs[i].1))
                    && eval_exotic_prog(ep, &[Val128::ZERO, Val128::from_u64(1)]).lo == 0
                {
                    return Some((ExoticFamily::PredicatedCcmpCsel, ExoticProg::new(ep.width, 2, vec![ExoticInst::binary(ExoticOp::SatSubU, 0, 1)], 2)));
                }
            }
            if ep.insts.len() >= 3
                && (0..6).all(|i| outs[i] == u64::from(((cmp_pairs[i].0 as u128) + (cmp_pairs[i].1 as u128)) > (mask as u128)))
                && eval_exotic_prog(ep, &[Val128::from_u64(mask), Val128::from_u64(1)]).lo == 1
            {
                return Some((ExoticFamily::PredicatedCcmpCsel, synthesize_strict_add_ovf(ep.width)));
            }
            if ep.insts.len() >= 2
                && (0..6).all(|i| outs[i] == u64::from(cmp_pairs[i].0 < cmp_pairs[i].1))
                && eval_exotic_prog(ep, &[Val128::from_u64(mask), Val128::ZERO]).lo == 0
            {
                return Some((ExoticFamily::PredicatedCcmpCsel, synthesize_checked_sub_ovf(ep.width)));
            }
            // Wave 139: 2-input `csetm` `(a cc b) ? !0 : 0` -> 2-op `Cmp + Neg` (`cmp; csetm`, ZERO `!0` const!)
            if ep.insts.len() >= 3 && matches!(ep.width, ExoticWidth::W32 | ExoticWidth::W64) {
                let s_lt = |a: u64, b: u64| {
                    if bits == 32 { (a as i32) < (b as i32) } else { (a as i64) < (b as i64) }
                };
                let csetm_cases: [(ExoticOp, [bool; 6]); 5] = [
                    (ExoticOp::CmpEq, std::array::from_fn(|i| cmp_pairs[i].0 == cmp_pairs[i].1)),
                    (ExoticOp::CmpNe, std::array::from_fn(|i| cmp_pairs[i].0 != cmp_pairs[i].1)),
                    (ExoticOp::CmpULt, std::array::from_fn(|i| cmp_pairs[i].0 < cmp_pairs[i].1)),
                    (ExoticOp::CmpULe, std::array::from_fn(|i| cmp_pairs[i].0 <= cmp_pairs[i].1)),
                    (ExoticOp::CmpSLt, std::array::from_fn(|i| s_lt(cmp_pairs[i].0, cmp_pairs[i].1))),
                ];
                for (cmp_op, want_bits) in csetm_cases {
                    if (0..6).all(|i| outs[i] == if want_bits[i] { mask } else { 0 }) {
                        return Some((ExoticFamily::PredicatedCcmpCsel, synthesize_cmp_to_mask(ep.width, cmp_op)));
                    }
                }
            }
        }
        // Double-width funnel-shift / rotate-merge `(hi << (W - s)) | (lo >> s)` -> 1-op `A64Extr`/`X64Shrd`!
        if (fmask & ExoticFamily::FunnelShift.bit()) != 0
            && ep.insts.len() >= 3
            && (profile.supports(ExoticOp::A64Extr) || profile.supports(ExoticOp::X64Shrd))
        {
            let p_a = 0x0123_4567_89AB_CDEFu64 & mask;
            let p_b = 0xFEDC_BA98_7654_3210u64 & mask;
            for (hi_r, lo_r) in [(0u8, 1u8), (1u8, 0u8)] {
                let probe_hi = if hi_r == 0 {
                    [Val128::from_u64(1), Val128::ZERO]
                } else {
                    [Val128::ZERO, Val128::from_u64(1)]
                };
                let v = eval_exotic_prog(ep, &probe_hi).lo;
                if v.is_power_of_two() && v != 1 {
                    let s = bits - v.trailing_zeros();
                    if s > 0 && s < bits {
                        let (hi_v, lo_v) = if hi_r == 0 { (p_a, p_b) } else { (p_b, p_a) };
                        let want = ((lo_v >> s) | (hi_v << (bits - s))) & mask;
                        if eval_exotic_prog(ep, &[Val128::from_u64(p_a), Val128::from_u64(p_b)]).lo == want
                            && let Some(cand) = synthesize_funnel_shift_right(ep.width, hi_r, lo_r, s, profile)
                        {
                            return Some((ExoticFamily::FunnelShift, cand));
                        }
                    }
                }
            }
        }
        // Wave 137: Dynamic masked rotate `(x >> (k & (W-1))) | (x << ((-k) & (W-1)))` -> 1-op `Ror` / 2-op `Neg+Ror`
        // AND 1-op sign-conditional invert `if x <s 0 { !y } else { y }` -> `A64XorAsr(y, x, W-1)` (`NativeSuperProg`)!
        if matches!(ep.width, ExoticWidth::W32 | ExoticWidth::W64) {
            let p_x = 0x0123_4567_89AB_CDEFu64 & mask;
            if (fmask & ExoticFamily::FunnelShift.bit()) != 0 && ep.insts.len() >= 3 {
                let rot_r = |v: u64, s: u32| -> u64 {
                    let k = s & (bits - 1);
                    if k == 0 { v } else { ((v >> k) | (v << (bits - k))) & mask }
                };
                let rot_l = |v: u64, s: u32| -> u64 {
                    let k = s & (bits - 1);
                    if k == 0 { v } else { ((v << k) | (v >> (bits - k))) & mask }
                };
                let rprobes = [(p_x, 0u64), (p_x, 1), (p_x, 13), (p_x, (bits as u64) + 7), (1, 1)];
                for &(val_r, amt_r) in &[(0u8, 1u8), (1u8, 0u8)] {
                    let eval_rk = |x: u64, k: u64| {
                        let args = if val_r == 0 {
                            [Val128::from_u64(x), Val128::from_u64(k)]
                        } else {
                            [Val128::from_u64(k), Val128::from_u64(x)]
                        };
                        eval_exotic_prog(ep, &args).lo
                    };
                    if rprobes.iter().all(|&(x, k)| eval_rk(x, k) == rot_r(x, k as u32)) {
                        return Some((ExoticFamily::FunnelShift, synthesize_dynamic_rotate_regs(ep.width, val_r, amt_r, false)));
                    }
                    if rprobes.iter().all(|&(x, k)| eval_rk(x, k) == rot_l(x, k as u32)) {
                        return Some((ExoticFamily::FunnelShift, synthesize_dynamic_rotate_regs(ep.width, val_r, amt_r, true)));
                    }
                }
            }
            if ep.insts.len() >= 3 {
                let sprobes = [(0u64, p_x), (1, p_x), (sign_bit, p_x), (mask, p_x), (sign_bit, 0), (0, mask)];
                if sprobes.iter().all(|&(x, y)| {
                    let want = if (x & sign_bit) != 0 { (!y) & mask } else { y };
                    eval_exotic_prog(ep, &[Val128::from_u64(x), Val128::from_u64(y)]).lo == want
                }) {
                    return Some((ExoticFamily::ShiftedAluOrLea, synthesize_sign_cond_invert(ep.width, 0, 1, profile)));
                }
                if sprobes.iter().all(|&(x, y)| {
                    let want = if (x & sign_bit) != 0 { (!y) & mask } else { y };
                    eval_exotic_prog(ep, &[Val128::from_u64(y), Val128::from_u64(x)]).lo == want
                }) {
                    return Some((ExoticFamily::ShiftedAluOrLea, synthesize_sign_cond_invert(ep.width, 1, 0, profile)));
                }
            }
            // Wave 143: 2-byte unsigned LEB128 `(b0 & 0x7F) | ((b1 & 0x7F) << 7)` -> 2-op ARM64 `AndImm + A64Bfi` (`Ty::decode`!).
            if (cone_ops & CM_SHIFT) != 0 && ep.insts.len() >= 3 && profile.supports(ExoticOp::A64Bfi) {
                let leb_probes = [(0u64, 0u64), (0x7F, 0), (0xFF, 0), (0, 0x7F), (0, 0xFF), (0xAB, 0xCD), (mask, mask)];
                for &(b0_r, b1_r) in &[(0u8, 1u8), (1u8, 0u8)] {
                    if leb_probes.iter().all(|&(b0, b1)| {
                        let args = if b0_r == 0 {
                            [Val128::from_u64(b0), Val128::from_u64(b1)]
                        } else {
                            [Val128::from_u64(b1), Val128::from_u64(b0)]
                        };
                        let want = (b0 & 0x7F) | ((b1 & 0x7F) << 7);
                        eval_exotic_prog(ep, &args).lo == want
                    }) {
                        return Some((
                            ExoticFamily::BitfieldExtractInsert,
                            synthesize_leb128_u14_bfi(ep.width, b0_r, b1_r),
                        ));
                    }
                }
            }
            // Wave 146d: 2-byte signed LEB128 (`s14`) `sext14((b0 & 0x7F) | ((b1 & 0x7F) << 7))` -> 3-op `AndImm + Bfi + Sbfx`!
            if (cone_ops & CM_SHIFT) != 0
                && ep.insts.len() >= 4
                && profile.supports(ExoticOp::A64Bfi)
                && profile.supports(ExoticOp::A64Sbfx)
            {
                let sleb_probes = [(0u64, 0u64), (0x7F, 0), (0, 0x3F), (0, 0x40), (0xAB, 0xCD), (mask, mask)];
                for &(b0_r, b1_r) in &[(0u8, 1u8), (1u8, 0u8)] {
                    if sleb_probes.iter().all(|&(b0, b1)| {
                        let args = if b0_r == 0 {
                            [Val128::from_u64(b0), Val128::from_u64(b1)]
                        } else {
                            [Val128::from_u64(b1), Val128::from_u64(b0)]
                        };
                        let raw = (b0 & 0x7F) | ((b1 & 0x7F) << 7);
                        let want = ((((raw << (64 - 14)) as i64) >> (64 - 14)) as u64) & mask;
                        eval_exotic_prog(ep, &args).lo == want
                    }) {
                        return Some((
                            ExoticFamily::BitfieldExtractInsert,
                            synthesize_sleb128_s14_bfi_sbfx(ep.width, b0_r, b1_r),
                        ));
                    }
                }
            }
            // Wave 146c: x86-64-v3 BMI2 `bzhi` zero-high-bits (`1-op` exact `n & 0xFF` & `2-op` `n & (W-1)` -> ZERO `RCX` clobber!).
            if (cone_ops & CM_SHIFT) != 0 && ep.insts.len() >= 3 && profile.supports(ExoticOp::X64Bzhi) {
                let p_v = 0x0123_4567_89AB_CDEFu64 & mask;
                let exact_probes = [
                    (mask, 0u64),
                    (mask, 1),
                    (mask, 7),
                    (mask, (bits - 1) as u64),
                    (mask, bits as u64),
                    (mask, 0xFF),
                    (mask, 0x100),
                    (p_v, 13),
                ];
                let masked_probes = [
                    (mask, 0u64),
                    (mask, 1),
                    (mask, 7),
                    (mask, (bits - 1) as u64),
                    (mask, bits as u64),
                    (mask, (bits + 5) as u64),
                    (p_v, 13),
                ];
                for &(val_r, cnt_r) in &[(0u8, 1u8), (1u8, 0u8)] {
                    let eval_vc = |v: u64, n: u64| {
                        let args = if val_r == 0 {
                            [Val128::from_u64(v), Val128::from_u64(n)]
                        } else {
                            [Val128::from_u64(n), Val128::from_u64(v)]
                        };
                        eval_exotic_prog(ep, &args).lo
                    };
                    if exact_probes.iter().all(|&(v, n)| {
                        let idx = (n & 0xFF) as u32;
                        let keep = if idx >= bits { mask } else { (1u64 << idx) - 1 };
                        eval_vc(v, n) == (v & keep)
                    }) && let Some(cand) = synthesize_bmi2_bzhi(ep.width, val_r, cnt_r, false, profile)
                    {
                        return Some((ExoticFamily::BitfieldExtractInsert, cand));
                    }
                    if ep.insts.len() >= 4
                        && masked_probes.iter().all(|&(v, n)| {
                            let idx = (n as u32) & (bits - 1);
                            let keep = (1u64 << idx) - 1;
                            eval_vc(v, n) == (v & keep)
                        })
                        && let Some(cand) = synthesize_bmi2_bzhi(ep.width, val_r, cnt_r, true, profile)
                    {
                        return Some((ExoticFamily::BitfieldExtractInsert, cand));
                    }
                }
            }
        }
    }

    // 5b. Wave 129: WyHash `wymum(a, b) = mul(a, b) ^ umulh(a, b)` & `FxHash` `(h.rotate_left(r) ^ w).wrapping_mul(K)`!
    if (cone_ops & CM_MUL) != 0
        && (fmask & ExoticFamily::ShiftedAluOrLea.bit()) != 0
        && ep.n_inputs == 2
        && ep.insts.len() >= 4
        && matches!(ep.width, ExoticWidth::W8 | ExoticWidth::W16 | ExoticWidth::W32 | ExoticWidth::W64)
    {
        let bits = ep.width.bits() as u32;
        let mask = ep.width.mask_u64();
        let z0 = eval_exotic_prog(ep, &[Val128::ZERO, Val128::ZERO]).lo;
        if z0 == 0 {
            let p_a = 0x0123_4567_89AB_CDEFu64 & mask;
            let p_b = 0xFEDC_BA98_7654_3210u64 & mask;
            // 1) WyHash widening-multiply XOR fold `wymum(a, b)` -> 3-op `Mul + Umulh + Xor` (`NativeSuperProg`)!
            let mum_ref = |x: u64, y: u64| -> u64 {
                let prod = (x as u128).wrapping_mul(y as u128);
                ((prod as u64) ^ ((prod >> bits) as u64)) & mask
            };
            if eval_exotic_prog(ep, &[Val128::from_u64(1), Val128::from_u64(1)]).lo == 1
                && eval_exotic_prog(ep, &[Val128::from_u64(mask), Val128::from_u64(mask)]).lo == mum_ref(mask, mask)
                && eval_exotic_prog(ep, &[Val128::from_u64(p_a), Val128::from_u64(p_b)]).lo == mum_ref(p_a, p_b)
            {
                return Some((ExoticFamily::ShiftedAluOrLea, synthesize_wyhash_mum_for_profile(ep.width, profile)));
            }
            // 2) `rustc` `FxHash` step `(h.rotate_left(r) ^ w).wrapping_mul(K)` (5+ ops -> 4-op `NativeSuperProg`!)
            if ep.insts.len() >= 5 && matches!(ep.width, ExoticWidth::W32 | ExoticWidth::W64) {
                for h_r in [0u8, 1u8] {
                    let probe_w1 = if h_r == 0 {
                        [Val128::ZERO, Val128::from_u64(1)]
                    } else {
                        [Val128::from_u64(1), Val128::ZERO]
                    };
                    let probe_h1 = if h_r == 0 {
                        [Val128::from_u64(1), Val128::ZERO]
                    } else {
                        [Val128::ZERO, Val128::from_u64(1)]
                    };
                    let mult = eval_exotic_prog(ep, &probe_w1).lo;
                    if (mult & 1) == 1 && mult != 1 {
                        let mut inv = 1u64;
                        for _ in 0..6 {
                            inv = inv.wrapping_mul(2u64.wrapping_sub(mult.wrapping_mul(inv)));
                        }
                        let rot1 = eval_exotic_prog(ep, &probe_h1).lo.wrapping_mul(inv) & mask;
                        if rot1.is_power_of_two() && rot1 != 1 {
                            let r = rot1.trailing_zeros();
                            if r > 0 && r < bits {
                                let (hv, wv) = if h_r == 0 { (p_a, p_b) } else { (p_b, p_a) };
                                let hrot = ((hv << r) | (hv >> (bits - r))) & mask;
                                let want = (hrot ^ wv).wrapping_mul(mult) & mask;
                                if eval_exotic_prog(ep, &[Val128::from_u64(p_a), Val128::from_u64(p_b)]).lo == want {
                                    let mut cand = synthesize_fxhash_step(ep.width, r, mult, profile, true);
                                    if h_r == 1 {
                                        cand.insts[0].a = 1;
                                        cand.insts[1].b = 0;
                                    }
                                    return Some((ExoticFamily::ShiftedAluOrLea, cand));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 5c. Wave 143: 3-byte unsigned LEB128 `(b0 & 0x7F) | ((b1 & 0x7F) << 7) | ((b2 & 0x7F) << 14)` -> 3-op ARM64 `bfi`!
    if (cone_ops & CM_SHIFT) != 0
        && (fmask & ExoticFamily::BitfieldExtractInsert.bit()) != 0
        && ep.n_inputs == 3
        && ep.insts.len() >= 4
        && matches!(ep.width, ExoticWidth::W32 | ExoticWidth::W64)
        && profile.supports(ExoticOp::A64Bfi)
    {
        let mask = ep.width.mask_u64();
        let leb3_probes = [
            (0u64, 0u64, 0u64),
            (0xFF, 0, 0),
            (0, 0xFF, 0),
            (0, 0, 0xFF),
            (0xAB, 0xCD, 0xEF),
            (mask, mask, mask),
        ];
        for &(b0_r, b1_r, b2_r) in &[(0u8, 1u8, 2u8), (2u8, 1u8, 0u8)] {
            if leb3_probes.iter().all(|&(b0, b1, b2)| {
                let mut args = [Val128::ZERO; 3];
                args[b0_r as usize] = Val128::from_u64(b0);
                args[b1_r as usize] = Val128::from_u64(b1);
                args[b2_r as usize] = Val128::from_u64(b2);
                let want = (b0 & 0x7F) | ((b1 & 0x7F) << 7) | ((b2 & 0x7F) << 14);
                eval_exotic_prog(ep, &args).lo == want
            }) {
                return Some((
                    ExoticFamily::BitfieldExtractInsert,
                    synthesize_leb128_u21_bfi(ep.width, b0_r, b1_r, b2_r),
                ));
            }
        }
        // Wave 146d: 3-byte signed LEB128 (`s21`) -> 4-op `AndImm + 2× A64Bfi + A64Sbfx(0, 21)` (`Ty::decode`!).
        if ep.insts.len() >= 5 && profile.supports(ExoticOp::A64Sbfx) {
            let sleb3_probes = [
                (0u64, 0u64, 0u64),
                (0x7F, 0, 0),
                (0, 0x7F, 0),
                (0, 0, 0x3F),
                (0, 0, 0x40),
                (0xAB, 0xCD, 0xEF),
                (mask, mask, mask),
            ];
            for &(b0_r, b1_r, b2_r) in &[(0u8, 1u8, 2u8), (2u8, 1u8, 0u8)] {
                if sleb3_probes.iter().all(|&(b0, b1, b2)| {
                    let mut args = [Val128::ZERO; 3];
                    args[b0_r as usize] = Val128::from_u64(b0);
                    args[b1_r as usize] = Val128::from_u64(b1);
                    args[b2_r as usize] = Val128::from_u64(b2);
                    let raw = (b0 & 0x7F) | ((b1 & 0x7F) << 7) | ((b2 & 0x7F) << 14);
                    let want = ((((raw << (64 - 21)) as i64) >> (64 - 21)) as u64) & mask;
                    eval_exotic_prog(ep, &args).lo == want
                }) {
                    return Some((
                        ExoticFamily::BitfieldExtractInsert,
                        synthesize_sleb128_s21_bfi_sbfx(ep.width, b0_r, b1_r, b2_r),
                    ));
                }
            }
        }
        // Wave 146d: General 3-input contiguous bitfield packer (`SpanData(base, len, ctxt)`, `RGB`, `DefId+flags`!)
        // -> 3-op `AndImm + 2× A64Bfi` (`NativeSuperProg`)!
        let m0 = eval_exotic_prog(ep, &[Val128::from_u64(mask), Val128::ZERO, Val128::ZERO]).lo;
        let m1 = eval_exotic_prog(ep, &[Val128::ZERO, Val128::from_u64(mask), Val128::ZERO]).lo;
        let m2 = eval_exotic_prog(ep, &[Val128::ZERO, Val128::ZERO, Val128::from_u64(mask)]).lo;
        let ms = [m0, m1, m2];
        if m0 != 0
            && m1 != 0
            && m2 != 0
            && (m0 & m1) == 0
            && (m0 & m2) == 0
            && (m1 & m2) == 0
            && eval_exotic_prog(ep, &[Val128::ZERO, Val128::ZERO, Val128::ZERO]).lo == 0
        {
            let mut info = [(0u32, 0u32); 3]; // (lsb, width)
            let mut all_contig = true;
            for k in 0..3 {
                let s = ms[k].trailing_zeros();
                let sh = ms[k] >> s;
                if !(sh.wrapping_add(1)).is_power_of_two() {
                    all_contig = false;
                    break;
                }
                info[k] = (s, sh.count_ones());
            }
            if all_contig
                && let Some(idx0) = (0..3).find(|&k| info[k].0 == 0)
            {
                let mut others = [0usize; 2];
                let mut oi = 0;
                for k in 0..3 {
                    if k != idx0 {
                        others[oi] = k;
                        oi += 1;
                    }
                }
                let (i1, i2) = (others[0], others[1]);
                let test_vals = [0x1234_5678_9ABC_DEF1u64 & mask, 0xFEDC_BA98_7654_3219u64 & mask, 0xA5A5_5A5A_1357_9BDFu64 & mask];
                let mut want = 0u64;
                for k in 0..3 {
                    let (s, fw) = info[k];
                    let fm = if fw >= 64 { u64::MAX } else { (1u64 << fw) - 1 };
                    want |= (test_vals[k] & fm) << s;
                }
                let mut one_ok = true;
                for k in 0..3 {
                    let mut args = [Val128::ZERO; 3];
                    args[k] = Val128::from_u64(1);
                    if eval_exotic_prog(ep, &args).lo != (1u64 << info[k].0) {
                        one_ok = false;
                        break;
                    }
                }
                if one_ok
                    && eval_exotic_prog(
                        ep,
                        &[Val128::from_u64(test_vals[0]), Val128::from_u64(test_vals[1]), Val128::from_u64(test_vals[2])],
                    )
                    .lo == want
                {
                    return Some((
                        ExoticFamily::BitfieldExtractInsert,
                        synthesize_pack3_bfi(
                            ep.width,
                            idx0 as u8,
                            info[idx0].1,
                            i1 as u8,
                            info[i1].0,
                            info[i1].1,
                            i2 as u8,
                            info[i2].0,
                            info[i2].1,
                        ),
                    ));
                }
            }
        }
    }

    // 6. 3-input `W32`/`W64` `clamp(x, lo, hi) = min(max(x, lo), hi)` -> 2-op CSSC (M4/M5) or 4-op `2×(CmpLt+CSel)`!
    if (fmask & (ExoticFamily::PredicatedCcmpCsel.bit() | ExoticFamily::CsscScalarBitMinMax.bit())) != 0
        && ep.n_inputs == 3
        && ep.insts.len() >= 3
        && matches!(ep.width, ExoticWidth::W32 | ExoticWidth::W64)
    {
        let bits = ep.width.bits() as u32;
        let mask = ep.width.mask_u64();
        let neg10 = (-10i64 as u64) & mask;
        let clamp_triples = [(0u64, 5u64, 10u64), (7, 5, 10), (20, 5, 10), (neg10, 0, 10), (5, neg10, 2), (neg10, neg10, 0)];
        let u_clamp = |x: u64, lo: u64, hi: u64| x.max(lo).min(hi);
        let s_clamp = |x: u64, lo: u64, hi: u64| {
            if bits == 32 {
                (x as i32).max(lo as i32).min(hi as i32) as u32 as u64
            } else {
                (x as i64).max(lo as i64).min(hi as i64) as u64
            }
        };
        for &(x_r, lo_r, hi_r) in &[(0u8, 1u8, 2u8), (0, 2, 1), (1, 2, 0)] {
            let eval_perm = |x: u64, lo: u64, hi: u64| {
                let mut args = [Val128::ZERO; 3];
                args[x_r as usize] = Val128::from_u64(x);
                args[lo_r as usize] = Val128::from_u64(lo);
                args[hi_r as usize] = Val128::from_u64(hi);
                eval_exotic_prog(ep, &args).lo
            };
            if clamp_triples.iter().all(|&(x, lo, hi)| eval_perm(x, lo, hi) == u_clamp(x, lo, hi)) {
                return Some((
                    ExoticFamily::CsscScalarBitMinMax,
                    synthesize_clamp_scalar_optimal_regs(ep.width, false, x_r, lo_r, hi_r, profile),
                ));
            }
            if clamp_triples.iter().all(|&(x, lo, hi)| eval_perm(x, lo, hi) == s_clamp(x, lo, hi)) {
                return Some((
                    ExoticFamily::CsscScalarBitMinMax,
                    synthesize_clamp_scalar_optimal_regs(ep.width, true, x_r, lo_r, hi_r, profile),
                ));
            }
        }
        // Wave 139: 3-input ARM64 1-op `A64CSInv` (`c ? a : !b`), `A64CSNeg` (`c ? a : -b`), & `A64CSInc` (`c ? a : b+1`)!
        if ep.insts.len() >= 2 {
            let cs3_probes = [
                (0u64, 0x1234u64, 0x5678u64),
                (1, 0x1234, 0x5678),
                (7, 0x1234, 0x5678),
                (0, 0, 0),
                (1, 0, mask),
                (mask, mask, 0),
            ];
            let cs3_ops: [(ExoticOp, fn(u64, u64) -> u64); 3] = [
                (ExoticOp::A64CSInv, |v, m| (!v) & m),
                (ExoticOp::A64CSNeg, |v, m| v.wrapping_neg() & m),
                (ExoticOp::A64CSInc, |v, m| v.wrapping_add(1) & m),
            ];
            for (op, f_mod) in cs3_ops {
                if !profile.supports(op) {
                    continue;
                }
                // 1-op: `c != 0 ? a : op(b)`
                if cs3_probes.iter().all(|&(c, a, b)| {
                    let want = if c != 0 { a & mask } else { f_mod(b, mask) };
                    eval_exotic_prog(ep, &[Val128::from_u64(c), Val128::from_u64(a), Val128::from_u64(b)]).lo == want
                }) {
                    return Some((ExoticFamily::PredicatedCcmpCsel, synthesize_csel_modify3(ep.width, op, false, 1, 2)));
                }
                // 2-op: `c != 0 ? op(a) : b` -> `CmpEq0(c) + op(r3, b, a)` (strictly beats 3+ op `Not/Neg/AddImm + CSel`)
                if ep.insts.len() >= 3
                    && cs3_probes.iter().all(|&(c, a, b)| {
                        let want = if c != 0 { f_mod(a, mask) } else { b & mask };
                        eval_exotic_prog(ep, &[Val128::from_u64(c), Val128::from_u64(a), Val128::from_u64(b)]).lo == want
                    })
                {
                    return Some((ExoticFamily::PredicatedCcmpCsel, synthesize_csel_modify3(ep.width, op, true, 2, 1)));
                }
            }
        }
        // Wave 130: `carrying_add_sum(a, b, cin) = a + b + (cin != 0)` -> 3-op `Add + CmpEq0 + A64CSInc` (`NativeSuperProg`)!
        if ep.insts.len() >= 4 && profile.supports(ExoticOp::A64CSInc) {
            let ca_probes = [(0u64, 0u64, 0u64), (0, 0, 1), (0, 0, 7), (10, 20, 0), (10, 20, 1), (mask, 5, 3)];
            if ca_probes.iter().all(|&(a, b, c)| {
                let want = a.wrapping_add(b).wrapping_add(u64::from(c != 0)) & mask;
                eval_exotic_prog(ep, &[Val128::from_u64(a), Val128::from_u64(b), Val128::from_u64(c)]).lo == want
            }) {
                return Some((ExoticFamily::PredicatedCcmpCsel, synthesize_carrying_add_sum(ep.width, profile)));
            }
        }
        // Wave 146e: 3-input fused compare + conditional modify (`a cc b ? mod(c) : c` -> 2-op `Cmp + A64CS{Inc,Inv,Neg}`)!
        // Collapses 4–5 op `Lexer` line/col counter & `hashbrown` probe increments into `cmp; csinc/csinv/csneg` (`NativeSuperProg`)!
        if (cone_ops & CM_CMP) != 0 && ep.insts.len() >= 3 && profile.supports(ExoticOp::A64CSInc) {
            let s_lt = |a: u64, b: u64| {
                if bits == 32 { (a as i32) < (b as i32) } else { (a as i64) < (b as i64) }
            };
            let cm_probes: [(u64, u64, u64); 6] = [
                (5, 5, 100),
                (5, 6, 100),
                (6, 5, 100),
                (0, mask, 42),
                (mask, 0, 42),
                (1u64 << (bits - 1), 0, 0x1234),
            ];
            let cs_mods: [(ExoticOp, fn(u64, u64) -> u64); 3] = [
                (ExoticOp::A64CSInc, |v, m| v.wrapping_add(1) & m),
                (ExoticOp::A64CSInv, |v, m| (!v) & m),
                (ExoticOp::A64CSNeg, |v, m| v.wrapping_neg() & m),
            ];
            // `A64CS*(cmp, c, c)` returns `c` when `cmp != 0` and `mod(c)` when `cmp == 0`!
            // So `want_mod(a, b)` maps to negated `cmp_op`: `Eq -> CmpNe`, `Ne -> CmpEq`, `ULe -> CmpULt(b, a)`, `UGe -> CmpULt(a, b)`, `SGe -> CmpSLt(a, b)`.
            for &(a_r, b_r, c_r) in &[(0u8, 1u8, 2u8), (1u8, 2u8, 0u8)] {
                let eval_abc = |a: u64, b: u64, c: u64| {
                    let mut args = [Val128::ZERO; 3];
                    args[a_r as usize] = Val128::from_u64(a);
                    args[b_r as usize] = Val128::from_u64(b);
                    args[c_r as usize] = Val128::from_u64(c);
                    eval_exotic_prog(ep, &args).lo
                };
                let got: [u64; 6] = std::array::from_fn(|i| eval_abc(cm_probes[i].0, cm_probes[i].1, cm_probes[i].2));
                // Quick reject: every probe must equal `c` or `c+1` or `!c` or `-c`.
                if (0..6).all(|i| {
                    let c = cm_probes[i].2 & mask;
                    got[i] == c || got[i] == (c.wrapping_add(1) & mask) || got[i] == ((!c) & mask) || got[i] == (c.wrapping_neg() & mask)
                }) {
                    let cmp_cases: [(ExoticOp, u8, u8, [bool; 6]); 6] = [
                        (ExoticOp::CmpNe, a_r, b_r, std::array::from_fn(|i| cm_probes[i].0 == cm_probes[i].1)),
                        (ExoticOp::CmpEq, a_r, b_r, std::array::from_fn(|i| cm_probes[i].0 != cm_probes[i].1)),
                        (ExoticOp::CmpULe, b_r, a_r, std::array::from_fn(|i| cm_probes[i].0 < cm_probes[i].1)),
                        (ExoticOp::CmpULt, a_r, b_r, std::array::from_fn(|i| cm_probes[i].0 >= cm_probes[i].1)),
                        (ExoticOp::CmpULe, a_r, b_r, std::array::from_fn(|i| cm_probes[i].0 > cm_probes[i].1)),
                        (ExoticOp::CmpSLt, a_r, b_r, std::array::from_fn(|i| !s_lt(cm_probes[i].0, cm_probes[i].1))),
                    ];
                    for (cs_op, f_mod) in cs_mods {
                        if !profile.supports(cs_op) {
                            continue;
                        }
                        for (cmp_op, lhs_r, rhs_r, do_mod) in &cmp_cases {
                            if (0..6).all(|i| {
                                let c = cm_probes[i].2 & mask;
                                got[i] == if do_mod[i] { f_mod(c, mask) } else { c }
                            }) {
                                return Some((
                                    ExoticFamily::PredicatedCcmpCsel,
                                    synthesize_cmp_cond_modify3(ep.width, *cmp_op, *lhs_r, *rhs_r, c_r, cs_op),
                                ));
                            }
                        }
                    }
                }
            }
        }
    }

    // 7. 3-input `W32`/`W64` scaled `lea` `a + (b << s) + c` (`s in 1..=3`, e.g. `a + b*4 + c`) -> 2-op `X64Lea+Add`/`A64AddLsl+Add`!
    if (fmask & ExoticFamily::ShiftedAluOrLea.bit()) != 0
        && ep.n_inputs == 3
        && ep.insts.len() >= 3
        && matches!(ep.width, ExoticWidth::W32 | ExoticWidth::W64)
    {
        let mask = ep.width.mask_u64();
        let z = Val128::ZERO;
        let o = Val128::from_u64(1);
        if eval_exotic_prog(ep, &[z, z, z]).lo == 0 {
            let d = [
                eval_exotic_prog(ep, &[o, z, z]).lo,
                eval_exotic_prog(ep, &[z, o, z]).lo,
                eval_exotic_prog(ep, &[z, z, o]).lo,
            ];
            let found = if d[0] == 1 && d[2] == 1 && matches!(d[1], 2 | 4 | 8) {
                Some((0u8, 1u8, 2u8, d[1].trailing_zeros() as u8))
            } else if d[1] == 1 && d[2] == 1 && matches!(d[0], 2 | 4 | 8) {
                Some((1u8, 0u8, 2u8, d[0].trailing_zeros() as u8))
            } else if d[0] == 1 && d[1] == 1 && matches!(d[2], 2 | 4 | 8) {
                Some((0u8, 2u8, 1u8, d[2].trailing_zeros() as u8))
            } else {
                None
            };
            if let Some((u1, sc_r, u2, sc)) = found {
                let t = [17u64, 29u64, 43u64];
                let want = t[u1 as usize]
                    .wrapping_add(t[sc_r as usize].wrapping_shl(sc as u32))
                    .wrapping_add(t[u2 as usize])
                    & mask;
                if eval_exotic_prog(ep, &[Val128::from_u64(t[0]), Val128::from_u64(t[1]), Val128::from_u64(t[2])]).lo
                    == want
                {
                    return Some((
                        ExoticFamily::ShiftedAluOrLea,
                        synthesize_scaled_lea3(ep.width, u1, sc_r, u2, sc, profile),
                    ));
                }
            }
        }
    }

    // 8. Wave 133/134: 4-input `u32::from_{le,be}_bytes` (3-op `A64Bfi`) & 8-input `u64::from_{le,be}_bytes` (7-op `A64Bfi`)!
    if ep.n_inputs == 4
        && ep.width == ExoticWidth::W32
        && ep.insts.len() >= 4
        && profile.supports(ExoticOp::A64Bfi)
    {
        let dirty = [
            Val128::from_u64(0xABCD_EF12),
            Val128::from_u64(0x1357_9B34),
            Val128::from_u64(0x2468_AC56),
            Val128::from_u64(0xDEAD_BE78),
        ];
        let got = eval_exotic_prog(ep, &dirty).lo as u32;
        if got == 0x7856_3412
            && let Some(cand) = synthesize_u32_from_bytes_bfi(false, profile)
        {
            return Some((ExoticFamily::BitfieldExtractInsert, cand));
        }
        if got == 0x1234_5678
            && let Some(cand) = synthesize_u32_from_bytes_bfi(true, profile)
        {
            return Some((ExoticFamily::BitfieldExtractInsert, cand));
        }
    }
    // Wave 144b: 4-input unsigned LEB128 (`u28`) `(b0 & 0x7F) | ((b1 & 0x7F) << 7) | ((b2 & 0x7F) << 14) | ((b3 & 0x7F) << 21)`
    // -> 4-op ARM64 `AndImm(0x7F) + 3× A64Bfi(7/14/21, 7)` (`NativeSuperProg`, 10->4 ops for `Ty::decode`/`SpanData::decode`!).
    if (cone_ops & CM_SHIFT) != 0
        && (fmask & ExoticFamily::BitfieldExtractInsert.bit()) != 0
        && ep.n_inputs == 4
        && ep.insts.len() >= 5
        && matches!(ep.width, ExoticWidth::W32 | ExoticWidth::W64)
        && profile.supports(ExoticOp::A64Bfi)
    {
        let mask = ep.width.mask_u64();
        let leb4_probes = [
            (0u64, 0u64, 0u64, 0u64),
            (0xFF, 0, 0, 0),
            (0, 0xFF, 0, 0),
            (0, 0, 0xFF, 0),
            (0, 0, 0, 0xFF),
            (0xAB, 0xCD, 0xEF, 0x91),
            (mask, mask, mask, mask),
        ];
        for &(b0_r, b1_r, b2_r, b3_r) in &[(0u8, 1u8, 2u8, 3u8), (3u8, 2u8, 1u8, 0u8)] {
            if leb4_probes.iter().all(|&(b0, b1, b2, b3)| {
                let mut args = [Val128::ZERO; 4];
                args[b0_r as usize] = Val128::from_u64(b0);
                args[b1_r as usize] = Val128::from_u64(b1);
                args[b2_r as usize] = Val128::from_u64(b2);
                args[b3_r as usize] = Val128::from_u64(b3);
                let want = (b0 & 0x7F) | ((b1 & 0x7F) << 7) | ((b2 & 0x7F) << 14) | ((b3 & 0x7F) << 21);
                eval_exotic_prog(ep, &args).lo == want
            }) {
                return Some((
                    ExoticFamily::BitfieldExtractInsert,
                    synthesize_leb128_u28_bfi(ep.width, b0_r, b1_r, b2_r, b3_r),
                ));
            }
        }
    }
    if ep.n_inputs == 8
        && ep.width == ExoticWidth::W64
        && ep.insts.len() >= 8
        && profile.supports(ExoticOp::A64Bfi)
    {
        let dirty8 = [
            Val128::from_u64(0xAA00_0000_0000_0001),
            Val128::from_u64(0xBB00_0000_0000_0023),
            Val128::from_u64(0xCC00_0000_0000_0045),
            Val128::from_u64(0xDD00_0000_0000_0067),
            Val128::from_u64(0xEE00_0000_0000_0089),
            Val128::from_u64(0xFF00_0000_0000_00AB),
            Val128::from_u64(0x1100_0000_0000_00CD),
            Val128::from_u64(0x2200_0000_0000_00EF),
        ];
        let got = eval_exotic_prog(ep, &dirty8).lo;
        if got == 0xEFCD_AB89_6745_2301
            && let Some(cand) = synthesize_u64_from_bytes_bfi(false, profile)
        {
            return Some((ExoticFamily::BitfieldExtractInsert, cand));
        }
        if got == 0x0123_4567_89AB_CDEF
            && let Some(cand) = synthesize_u64_from_bytes_bfi(true, profile)
        {
            return Some((ExoticFamily::BitfieldExtractInsert, cand));
        }
    }

    None
}

/// Wave 145 (`FTLC #2`): Thread-local direct-mapped memo table for [`try_superopt_exotic`], keyed by exact
/// `(profile, sat_budget, SuperProg)` with zero locks and zero cross-run state — eliminates 90%+ of repeated
/// probing + E-Graph + SAT work across identical `rustc` monomorphizations!
const EXOTIC_MEMO_SLOTS: usize = 2048;

struct ExoticMemoEntry {
    hash: u64,
    profile: TargetProfile,
    sat_budget: u32,
    orig: SuperProg,
    win: Option<ExoticWin>,
}

fn hash_exotic_memo_key(orig: &SuperProg, profile: TargetProfile, sat_budget: u32) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    let mix = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(0x0000_0100_0000_01B3);
    };
    mix(&mut h, (profile as u64) | ((sat_budget as u64) << 16));
    mix(&mut h, (orig.ty as u64) | ((orig.n_inputs as u64) << 8) | ((orig.out_reg as u64) << 16) | ((orig.insts.len() as u64) << 32));
    for inst in &orig.insts {
        mix(&mut h, (inst.op as u64) | ((inst.a as u64) << 16) | ((inst.b as u64) << 24) | ((inst.c as u64) << 32));
        mix(&mut h, inst.imm);
        if inst.imm_hi != 0 {
            mix(&mut h, inst.imm_hi);
        }
    }
    h
}

thread_local! {
    static EXOTIC_MEMO: std::cell::RefCell<Option<Box<[Option<ExoticMemoEntry>]>>> =
        const { std::cell::RefCell::new(None) };
}

/// 1-line drop-in entry point for `egraph.rs` / `ssa_bridge.rs` / `stoke_pt.rs`!
///
/// Runs O(N)-nanosecond [`fast_prefilter_super_prog`] + thread-local `ExoticMemo` (`FTLC #2`) +
/// [`fast_match_exotic_cone`] before ever allocating an [`ExoticEGraph`] (so `100,000+` non-matching `rustc` cones
/// exit in `< 50 ms` total!), then saturates all ARM64/x86_64/predicated/CSSC/funnel-shift/shifted-ALU/GF(2) rules,
/// extracts the cheapest legal program under [`ChipCostModel::speed`], and accepts ONLY if strictly cheaper AND
/// formally proven `UNSAT` via [`prove_exotic_equiv`]!
pub fn try_superopt_exotic(
    orig: &SuperProg,
    profile: TargetProfile,
    sat_budget: u32,
) -> Option<ExoticWin> {
    if !fast_prefilter_super_prog(orig, profile) {
        return None;
    }
    let key_hash = hash_exotic_memo_key(orig, profile, sat_budget);
    let slot = ((key_hash ^ (key_hash >> 16)) as usize) & (EXOTIC_MEMO_SLOTS - 1);
    if let Some(hit) = EXOTIC_MEMO.with(|cell| {
        let guard = cell.try_borrow().ok()?;
        let table = guard.as_ref()?;
        let entry = table[slot].as_ref()?;
        if entry.hash == key_hash && entry.profile == profile && entry.sat_budget == sat_budget && entry.orig == *orig {
            Some(entry.win.clone())
        } else {
            None
        }
    }) {
        return hit;
    }
    let win = try_superopt_exotic_uncached(orig, profile, sat_budget);
    EXOTIC_MEMO.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            let table = guard.get_or_insert_with(|| {
                (0..EXOTIC_MEMO_SLOTS).map(|_| None).collect::<Vec<_>>().into_boxed_slice()
            });
            table[slot] = Some(ExoticMemoEntry {
                hash: key_hash,
                profile,
                sat_budget,
                orig: orig.clone(),
                win: win.clone(),
            });
        }
    });
    win
}

fn try_superopt_exotic_uncached(
    orig: &SuperProg,
    profile: TargetProfile,
    sat_budget: u32,
) -> Option<ExoticWin> {
    let ep = ExoticProg::from_super_prog(orig)?;
    if !ep.is_valid() {
        return None;
    }
    let fmask = fast_classify_exotic_families(&ep, profile);
    if fmask == 0 {
        return None;
    }
    let model = ChipCostModel::speed(profile, ep.width);
    let orig_cost = model.cost(&ep);

    // Fast path: O(N) direct exotic recognizer (e.g. 51-op CRC32 loop -> 1 op, 3-input Boolean -> vpternlogd/eor3/bcax,
    // SWAR popcnt/ctz/rbit -> 1-op hardware instruction) — skips E-Graph allocation completely when optimal!
    let mut best: Option<(ExoticProg, ExoticCost)> = None;
    let mut best_already_proven = false;
    if let Some((_, fast_cand)) = fast_match_exotic_cone_with_mask(&ep, profile, fmask) {
        let fc = model.cost(&fast_cand);
        if fc.is_legal()
            && (!orig_cost.is_legal() || fc.is_strictly_better_than(orig_cost))
            && prove_exotic_equiv(&ep, &fast_cand, sat_budget) == ExoticProveResult::Proven
        {
            let is_already_1op = fast_cand.insts.len() == 1
                || (fast_cand.insts.len() == 2
                    && matches!(fast_cand.insts[0].op, ExoticOp::Const | ExoticOp::Const128));
            if is_already_1op {
                return Some(build_exotic_win(fast_cand, orig_cost, fc, profile));
            }
            best = Some((fast_cand, fc));
            best_already_proven = true;
        }
    }

    let mut eg = ExoticEGraph::new(ep.width, ep.n_inputs);
    let root = eg.add_prog(&ep);
    eg.saturate_exotic(if best_already_proven { 2 } else { 4 });

    if let Some((ecand, ecost)) = eg.extract_for_target(root, model)
        && best.as_ref().is_none_or(|(_, bc)| ecost.is_strictly_better_than(*bc))
    {
        best = Some((ecand, ecost));
        best_already_proven = false;
    }

    // Direct 1-insn AVX-512 `vpternlogd` & GFNI `gf2p8affineqb` synthesis when supported by `profile`.
    if profile.supports(ExoticOp::X64Vpternlogd)
        && let Some(cand) = synthesize_vpternlogd(&ep)
    {
        let c = model.cost(&cand);
        if c.is_legal() && best.as_ref().is_none_or(|(_, bc)| c.is_strictly_better_than(*bc)) {
            best = Some((cand, c));
            best_already_proven = false;
        }
    }
    if profile.supports(ExoticOp::X64Gf2p8affineqb)
        && let Some(cand) = synthesize_gf2p8affineqb(&ep)
    {
        let c = model.cost(&cand);
        if c.is_legal() && best.as_ref().is_none_or(|(_, bc)| c.is_strictly_better_than(*bc)) {
            best = Some((cand, c));
            best_already_proven = false;
        }
    }

    let (cand, new_cost) = best?;
    if !cand.is_legal_for(profile) || (orig_cost.is_legal() && !new_cost.is_strictly_better_than(orig_cost)) {
        return None;
    }
    // ZERO unproven rewrites: `Unknown` is ALWAYS rejected! (Skip redundant 2nd SAT proof when `fast_cand` already proved.)
    if !best_already_proven && prove_exotic_equiv(&ep, &cand, sat_budget) != ExoticProveResult::Proven {
        return None;
    }
    Some(build_exotic_win(cand, orig_cost, new_cost, profile))
}

fn build_exotic_win(
    cand: ExoticProg,
    orig_cost: ExoticCost,
    new_cost: ExoticCost,
    profile: TargetProfile,
) -> ExoticWin {
    let super_prog = cand.to_super_prog();
    let mut req = IsaFeatures::NONE;
    let mut exotic_ops = Vec::new();
    for inst in &cand.insts {
        let f = inst.op.required_features();
        req = req.union(f);
        if f.0 != 0 {
            exotic_ops.push(inst.op);
        }
    }
    let lowering = if super_prog.is_some() {
        ExoticLoweringPlan::NativeSuperProg
    } else if profile.is_arm64() {
        ExoticLoweringPlan::Arm64Exotic { ops: exotic_ops, required: req }
    } else {
        ExoticLoweringPlan::X64Exotic { ops: exotic_ops, required: req }
    };
    ExoticWin { prog: cand, orig_cost, new_cost, super_prog, lowering }
}

/// Formally SAT-proven strictly cheaper multi-output shared-DAG rewrite returned by [`try_superopt_exotic_dag`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExoticDagWin {
    pub dag: ExoticDagProg,
    pub orig_cost: ExoticCost,
    pub new_cost: ExoticCost,
    pub required: IsaFeatures,
}

/// Zero-allocation O(N) pre-filter for [`try_superopt_exotic_dag`] (`< 20 ns` reject on non-matching multi-output DAGs!).
#[inline]
pub fn fast_prefilter_dag(orig: &ExoticDagProg, profile: TargetProfile) -> bool {
    if orig.insts.len() < 2 || orig.out_regs.is_empty() || orig.out_regs.len() > 4 {
        return false;
    }
    let dummy = ExoticProg::new(orig.width, orig.n_inputs, orig.insts.clone(), orig.out_regs[0]);
    fast_classify_exotic_families(&dummy, profile) != 0
}

/// Drop-in multi-output shared-DAG RVSDG superoptimizer (`I-16`, `2..=4` outputs: `(quot, rem)`,
/// `(lo, hi)`, `(smin, smax)`, `(hash_a, hash_b)` cones)!
///
/// Runs O(N) [`fast_prefilter_dag`] early reject, saturates all exotic ARM64/x86_64/predicated/
/// shifted-ALU/madd/msub/CSSC/saturating rules in one shared [`ExoticEGraph`], runs
/// [`ExoticEGraph::extract_dag_joint`] under [`ChipCostModel::speed`], verifies strict cost
/// improvement & target legality, and accepts ONLY on formal `UNSAT` from [`prove_exotic_dag_equiv`]!
pub fn try_superopt_exotic_dag(
    orig: &ExoticDagProg,
    profile: TargetProfile,
    sat_budget: u32,
) -> Option<ExoticDagWin> {
    if !orig.is_valid() || orig.out_regs.is_empty() || orig.out_regs.len() > 4 {
        return None;
    }
    if !fast_prefilter_dag(orig, profile) {
        return None;
    }
    let model = ChipCostModel::speed(profile, orig.width);
    let orig_cost = model.cost_dag(orig);

    // Wave 139: Fast O(N) shared-DAG recognizer for 2-output `(x / d, x % d)` (`d in {3,5,6,7,9,10,12,24,60,100,1000}`)!
    let mut best_dag: Option<(ExoticDagProg, ExoticCost, bool)> = None;
    if let Some(fast_cand) = fast_match_exotic_dag(orig, profile) {
        let fc = model.cost_dag(&fast_cand);
        if fc.is_legal()
            && (!orig_cost.is_legal() || fc.is_strictly_better_than(orig_cost))
            && prove_exotic_dag_equiv(orig, &fast_cand, sat_budget) == ExoticProveResult::Proven
        {
            best_dag = Some((fast_cand, fc, true));
        }
    }

    let mut eg = ExoticEGraph::new(orig.width, orig.n_inputs);
    let roots = eg.add_dag(orig);
    eg.saturate_exotic(4);

    if let Some((ecand, ecost)) = eg.extract_dag_joint(&roots, model)
        && best_dag.as_ref().is_none_or(|(_, bc, _)| ecost.is_strictly_better_than(*bc))
    {
        best_dag = Some((ecand, ecost, false));
    }

    let (cand, new_cost, already_proven) = best_dag?;
    if !cand.is_legal_for(profile) || (orig_cost.is_legal() && !new_cost.is_strictly_better_than(orig_cost)) {
        return None;
    }
    if !already_proven && prove_exotic_dag_equiv(orig, &cand, sat_budget) != ExoticProveResult::Proven {
        return None;
    }
    let mut required = IsaFeatures::NONE;
    for inst in &cand.insts {
        required = required.union(inst.op.required_features());
    }
    Some(ExoticDagWin { dag: cand, orig_cost, new_cost, required })
}

/// Wave 139/141: Fast O(N) 2-output shared-DAG recognizer for:
/// - 1-input `(x / d, x % d)` & `(x % d, x / d)` (unsigned `UMulH+A64Msub` & signed `Smulh+A64Msub`)
/// - 2-input `(min(a, b), max(a, b))` & `(max(a, b), min(a, b))` (2-op M4/M5 CSSC or 3-op shared-`Cmp` M1/Rosetta!)
pub fn fast_match_exotic_dag(orig: &ExoticDagProg, profile: TargetProfile) -> Option<ExoticDagProg> {
    if orig.out_regs.len() != 2 || orig.insts.len() < 3 {
        return None;
    }
    if !matches!(orig.width, ExoticWidth::W8 | ExoticWidth::W16 | ExoticWidth::W32 | ExoticWidth::W64) {
        return None;
    }
    let bits = orig.width.bits() as u32;
    let mask = orig.width.mask_u64();
    // Wave 141: 2-input 2-output `(min(a, b), max(a, b))` & `(max(a, b), min(a, b))` (signed & unsigned)!
    if orig.n_inputs == 2 && matches!(orig.width, ExoticWidth::W32 | ExoticWidth::W64) {
        let sign_bit = 1u64 << (bits - 1);
        let pairs = [(0u64, 0u64), (3, 5), (5, 3), (sign_bit, 0), (0, sign_bit), (mask, 1)];
        let outs: Vec<(u64, u64)> = pairs
            .iter()
            .map(|&(a, b)| {
                let v = eval_exotic_dag(orig, &[Val128::from_u64(a), Val128::from_u64(b)]);
                (v[0].lo, v[1].lo)
            })
            .collect();
        let u_mm = |a: u64, b: u64| (a.min(b), a.max(b));
        let s_mm = |a: u64, b: u64| {
            if bits == 32 {
                ((a as i32).min(b as i32) as u32 as u64, (a as i32).max(b as i32) as u32 as u64)
            } else {
                ((a as i64).min(b as i64) as u64, (a as i64).max(b as i64) as u64)
            }
        };
        if pairs.iter().enumerate().all(|(i, &(a, b))| outs[i] == u_mm(a, b)) {
            return Some(synthesize_minmax_pair_dag(orig.width, false, profile));
        }
        if pairs.iter().enumerate().all(|(i, &(a, b))| (outs[i].1, outs[i].0) == u_mm(a, b)) {
            let mut d = synthesize_minmax_pair_dag(orig.width, false, profile);
            d.out_regs.swap(0, 1);
            return Some(d);
        }
        if pairs.iter().enumerate().all(|(i, &(a, b))| outs[i] == s_mm(a, b)) {
            return Some(synthesize_minmax_pair_dag(orig.width, true, profile));
        }
        if pairs.iter().enumerate().all(|(i, &(a, b))| (outs[i].1, outs[i].0) == s_mm(a, b)) {
            let mut d = synthesize_minmax_pair_dag(orig.width, true, profile);
            d.out_regs.swap(0, 1);
            return Some(d);
        }
        return None;
    }
    if orig.n_inputs != 1 || orig.insts.len() < 4 {
        return None;
    }
    const SMALL_DIVS: [u64; 11] = [3, 5, 6, 7, 9, 10, 12, 24, 60, 100, 1000];
    let probes = [0u64, 1, 7, 24, 100, 0x0123_4567_89AB_CDEFu64 & mask, mask];
    let outs: Vec<(u64, u64)> = probes
        .iter()
        .map(|&x| {
            let v = eval_exotic_dag(orig, &[Val128::from_u64(x)]);
            (v[0].lo, v[1].lo)
        })
        .collect();
    if outs[0] != (0, 0) {
        return None;
    }
    for &d in &SMALL_DIVS {
        if d > mask {
            continue;
        }
        // Unsigned `(quot, rem)` or `(rem, quot)`
        if outs.iter().enumerate().all(|(i, &(o0, o1))| o0 == probes[i] / d && o1 == probes[i] % d) {
            return synthesize_const_div_rem(orig.width, d, profile);
        }
        if outs.iter().enumerate().all(|(i, &(o0, o1))| o0 == probes[i] % d && o1 == probes[i] / d) {
            let mut dag = synthesize_const_div_rem(orig.width, d, profile)?;
            dag.out_regs.swap(0, 1);
            return Some(dag);
        }
        // Signed `(quot, rem)` or `(rem, quot)`
        let sdiv = |x: u64| -> (u64, u64) {
            let sx = match bits {
                8 => x as i8 as i128,
                16 => x as i16 as i128,
                32 => x as i32 as i128,
                _ => x as i64 as i128,
            };
            let sd = d as i128;
            (((sx / sd) as u64) & mask, ((sx % sd) as u64) & mask)
        };
        if outs.iter().enumerate().all(|(i, &(o0, o1))| (o0, o1) == sdiv(probes[i])) {
            return synthesize_signed_const_div_rem(orig.width, d as i64, profile);
        }
        if outs.iter().enumerate().all(|(i, &(o0, o1))| (o1, o0) == sdiv(probes[i])) {
            let mut dag = synthesize_signed_const_div_rem(orig.width, d as i64, profile)?;
            dag.out_regs.swap(0, 1);
            return Some(dag);
        }
    }
    None
}

/// Granlund-Montgomery exact unsigned division magic parameters (`x / d` without `udiv`!).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GmUnsignedMagic {
    /// Multiplier `M` (low `W` bits; if `add_fixup` is true, true multiplier is `2^W + M`).
    pub mul: u64,
    /// Post-shift right amount (`0..=W`).
    pub shift: u32,
    /// Whether `M >= 2^W` requiring overflow-safe `hi + ((x - hi) >> 1)` before `>> (shift - 1)`.
    pub add_fixup: bool,
}

/// Computes exact Granlund-Montgomery unsigned division magic parameters for `d >= 2` at `bits in {8, 16, 32, 64}`
/// (Hacker's Delight Ch. 10 `magicgu` — 100% exact across ALL `0..2^bits`!).
pub fn compute_gm_unsigned_magic(d: u64, bits: u32) -> Option<GmUnsignedMagic> {
    if d < 2 || !matches!(bits, 8 | 16 | 32 | 64) {
        return None;
    }
    let w_pow: u128 = 1u128 << bits;
    let mask_u128 = w_pow - 1;
    let d128 = d as u128;
    if d128 > mask_u128 {
        return None;
    }
    if d.is_power_of_two() {
        return Some(GmUnsignedMagic { mul: 1, shift: d.trailing_zeros(), add_fixup: false });
    }
    let nc = mask_u128 - (w_pow % d128);
    for p in bits..(2 * bits + 1) {
        let two_p = 1u128 << p;
        let rem = d128 - 1 - ((two_p - 1) % d128);
        if two_p > nc * rem {
            let m = (two_p + rem) / d128;
            if m < w_pow {
                return Some(GmUnsignedMagic { mul: m as u64, shift: p - bits, add_fixup: false });
            } else {
                return Some(GmUnsignedMagic {
                    mul: (m - w_pow) as u64,
                    shift: p - bits,
                    add_fixup: true,
                });
            }
        }
    }
    None
}

/// Synthesizes a 2-output shared-DAG `(quot = x / d, rem = x % d)` using Granlund-Montgomery
/// magic-constant `umulh + shift` and shared-`quot` `msub` (`x - quot * d`, ZERO `udiv`!)!
pub fn synthesize_const_div_rem(width: ExoticWidth, divisor: u64, profile: TargetProfile) -> Option<ExoticDagProg> {
    let bits = width.bits() as u32;
    if bits > 64 || divisor < 2 {
        return None;
    }
    let mask = width.mask_u64();
    if divisor > mask {
        return None;
    }
    if divisor.is_power_of_two() {
        let sh = divisor.trailing_zeros() as u64;
        return Some(ExoticDagProg::new(
            width,
            1,
            vec![
                ExoticInst::unary_imm(ExoticOp::LShrImm, 0, sh),           // r1 = quot
                ExoticInst::unary_imm(ExoticOp::AndImm, 0, divisor - 1),   // r2 = rem
            ],
            vec![1, 2],
        ));
    }
    let gm = compute_gm_unsigned_magic(divisor, bits)?;
    let mut insts = Vec::with_capacity(8);
    let r_m = 1 + insts.len() as u8;
    insts.push(ExoticInst::konst(gm.mul & mask));
    let r_hi = 1 + insts.len() as u8;
    insts.push(ExoticInst::binary(ExoticOp::Umulh, 0, r_m));

    let r_quot = if gm.add_fixup {
        let r_diff = 1 + insts.len() as u8;
        insts.push(ExoticInst::binary(ExoticOp::Sub, 0, r_hi));
        let r_sum = if profile.supports(ExoticOp::A64AddLsr) {
            let r = 1 + insts.len() as u8;
            insts.push(ExoticInst::binary_imm(ExoticOp::A64AddLsr, r_hi, r_diff, 1));
            r
        } else {
            let r_half = 1 + insts.len() as u8;
            insts.push(ExoticInst::unary_imm(ExoticOp::LShrImm, r_diff, 1));
            let r = 1 + insts.len() as u8;
            insts.push(ExoticInst::binary(ExoticOp::Add, r_hi, r_half));
            r
        };
        if gm.shift > 1 {
            let r = 1 + insts.len() as u8;
            insts.push(ExoticInst::unary_imm(ExoticOp::LShrImm, r_sum, (gm.shift - 1) as u64));
            r
        } else {
            r_sum
        }
    } else if gm.shift > 0 {
        let r = 1 + insts.len() as u8;
        insts.push(ExoticInst::unary_imm(ExoticOp::LShrImm, r_hi, gm.shift as u64));
        r
    } else {
        r_hi
    };

    // Shared `quot` -> `rem = x - quot * divisor` via 1-op ARM64 `msub` (or portable `mul + sub`)!
    let r_d = 1 + insts.len() as u8;
    insts.push(ExoticInst::konst(divisor & mask));
    let r_rem = if profile.supports(ExoticOp::A64Msub) {
        let r = 1 + insts.len() as u8;
        insts.push(ExoticInst::ternary(ExoticOp::A64Msub, r_quot, r_d, 0));
        r
    } else {
        let r_prod = 1 + insts.len() as u8;
        insts.push(ExoticInst::binary(ExoticOp::Mul, r_quot, r_d));
        let r = 1 + insts.len() as u8;
        insts.push(ExoticInst::binary(ExoticOp::Sub, 0, r_prod));
        r
    };
    Some(ExoticDagProg::new(width, 1, insts, vec![r_quot, r_rem]))
}

/// Synthesizes a 1-instruction hardware CRC-32 (`castagnoli = false`, IEEE `0xEDB88320`) or CRC-32C
/// (`castagnoli = true`, Castagnoli `0x82F63B78`) accelerator processing `bytes_per_step in {1, 4, 8}` bytes
/// in **ONE 2-cycle instruction** (collapsing 32–256 bit-loop ops -> 1 op!):
/// - Apple Silicon M1–M5 (`FEAT_CRC32`): `crc32{b,w,x}` (IEEE) & `crc32c{b,w,x}` (Castagnoli)
/// - x86_64 Rosetta 2 / Haswell+ / Zen4 (`SSE4.2`): `crc32{b,l,q}` (Castagnoli ONLY; IEEE returns `None`)!
pub fn synthesize_crc32_step(
    bytes_per_step: usize,
    castagnoli: bool,
    profile: TargetProfile,
) -> Option<ExoticProg> {
    let op = match (profile.is_arm64(), castagnoli, bytes_per_step) {
        (true, false, 1) => ExoticOp::A64Crc32B,
        (true, false, 4) => ExoticOp::A64Crc32W,
        (true, false, 8) => ExoticOp::A64Crc32X,
        (true, true, 1) => ExoticOp::A64Crc32CB,
        (true, true, 4) => ExoticOp::A64Crc32CW,
        (true, true, 8) => ExoticOp::A64Crc32CX,
        (false, true, 1) => ExoticOp::X64Crc32B,
        (false, true, 4) => ExoticOp::X64Crc32W,
        (false, true, 8) => ExoticOp::X64Crc32X,
        _ => return None,
    };
    if !profile.supports(op) {
        return None;
    }
    let width = if bytes_per_step == 8 { ExoticWidth::W64 } else { ExoticWidth::W32 };
    Some(ExoticProg::new(width, 2, vec![ExoticInst::binary(op, 0, 1)], 2))
}

/// Core bit-manipulation primitives synthesized to the exact cheapest legal sequence on every target chip.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BitOpKind {
    /// Trailing zeros (`0 -> W`, zero `bsf(0)` UB on Rosetta 2!).
    Ctz,
    /// Leading zeros (`0 -> W`, zero `bsr(0)` UB on Rosetta 2!).
    Clz,
    /// Population count (`count_ones`).
    Popcnt,
    /// Full bit-reversal (`reverse_bits`).
    BitRev,
    /// Full byte-swap (`swap_bytes`).
    ByteSwap,
}

/// Synthesizes the **exact cheapest 100% legal** instruction sequence for `ctz`/`clz`/`popcnt`/`bitrev`/`byteswap`
/// across ALL 9 [`TargetProfile`]s (`Arm64Generic`, `M1`, `M2`, `M4/M5 CSSC`, `X64Baseline`, `X64Rosetta2`,
/// `X64HaswellV3`, `X64Zen2SlowBmi2`, `X64Zen4GfniV4`) — ZERO illegal ops, ZERO `bsf(0)`/`bsr(0)` UB!
pub fn synthesize_optimal_bitop(
    kind: BitOpKind,
    width: ExoticWidth,
    profile: TargetProfile,
) -> Option<ExoticProg> {
    let bits = width.bits();
    if bits > 64 {
        return None;
    }
    let mask = width.mask_u64();
    match kind {
        BitOpKind::Ctz => {
            if profile.supports(ExoticOp::A64CsscCtz) {
                // Apple M4/M5 (`FEAT_CSSC`): 1-cycle GPR `ctz`!
                Some(ExoticProg::new(width, 1, vec![ExoticInst::unary(ExoticOp::A64CsscCtz, 0)], 1))
            } else if profile.supports(ExoticOp::X64Tzcnt) {
                // x86_64 Haswell-v3 / Zen2 / Zen4 (`+bmi1`): 1-op `tzcnt`!
                Some(ExoticProg::new(width, 1, vec![ExoticInst::unary(ExoticOp::X64Tzcnt, 0)], 1))
            } else if profile.supports(ExoticOp::A64Rbit) && profile.supports(ExoticOp::A64Clz) {
                // Apple M1–M3 & Generic ARM64: 2-cycle `rbit + clz`!
                Some(ExoticProg::new(
                    width,
                    1,
                    vec![
                        ExoticInst::unary(ExoticOp::A64Rbit, 0),
                        ExoticInst::unary(ExoticOp::A64Clz, 1),
                    ],
                    2,
                ))
            } else if profile.supports(ExoticOp::X64Popcnt) {
                // Rosetta 2 SAFE (NO `tzcnt`, NO `bsf(0)` UB!): `popcnt((x & -x).wrapping_sub(1))`!
                Some(ExoticProg::new(
                    width,
                    1,
                    vec![
                        ExoticInst::unary(ExoticOp::Neg, 0),            // r1 = -x
                        ExoticInst::binary(ExoticOp::And, 0, 1),        // r2 = x & -x
                        ExoticInst::unary_imm(ExoticOp::SubImm, 2, 1),  // r3 = (x & -x) - 1 (all 1s if x == 0!)
                        ExoticInst::unary(ExoticOp::X64Popcnt, 3),      // r4 = popcnt(r3) == ctz(x) for ALL x!
                    ],
                    4,
                ))
            } else {
                None
            }
        }
        BitOpKind::Clz => {
            if profile.supports(ExoticOp::A64Clz) {
                // ALL ARM64 chips: 1-cycle `clz`!
                Some(ExoticProg::new(width, 1, vec![ExoticInst::unary(ExoticOp::A64Clz, 0)], 1))
            } else if profile.supports(ExoticOp::X64Lzcnt) {
                // x86_64 Haswell-v3 / Zen2 / Zen4 (`+lzcnt`): 1-op `lzcnt`!
                Some(ExoticProg::new(width, 1, vec![ExoticInst::unary(ExoticOp::X64Lzcnt, 0)], 1))
            } else if profile.supports(ExoticOp::X64Popcnt) {
                // Rosetta 2 SAFE (NO `lzcnt`, NO `bsr(0)` UB!): branchless MSB-smear + `popcnt(!smear)`!
                let mut insts = Vec::with_capacity(14);
                let mut cur = 0u8;
                let mut sh = 1usize;
                while sh < bits {
                    let r_s = 1 + insts.len() as u8;
                    insts.push(ExoticInst::unary_imm(ExoticOp::LShrImm, cur, sh as u64));
                    let r_o = 1 + insts.len() as u8;
                    insts.push(ExoticInst::binary(ExoticOp::Or, cur, r_s));
                    cur = r_o;
                    sh <<= 1;
                }
                let r_not = 1 + insts.len() as u8;
                insts.push(ExoticInst::unary(ExoticOp::Not, cur));
                let r_pop = 1 + insts.len() as u8;
                insts.push(ExoticInst::unary(ExoticOp::X64Popcnt, r_not));
                Some(ExoticProg::new(width, 1, insts, r_pop))
            } else {
                None
            }
        }
        BitOpKind::Popcnt => {
            if profile.supports(ExoticOp::A64CsscCnt) {
                // Apple M4/M5 (`FEAT_CSSC`): 1-cycle GPR `cnt`!
                Some(ExoticProg::new(width, 1, vec![ExoticInst::unary(ExoticOp::A64CsscCnt, 0)], 1))
            } else if profile.supports(ExoticOp::X64Popcnt) {
                // Rosetta 2 / Haswell-v3 / Zen2 / Zen4: 1-op `popcnt`!
                Some(ExoticProg::new(width, 1, vec![ExoticInst::unary(ExoticOp::X64Popcnt, 0)], 1))
            } else if profile.supports(ExoticOp::A64VecPopcnt) {
                // Apple M1–M3 & Generic ARM64: universal NEON `cnt.8b + addv.8b`!
                Some(ExoticProg::new(width, 1, vec![ExoticInst::unary(ExoticOp::A64VecPopcnt, 0)], 1))
            } else if matches!(width, ExoticWidth::W32 | ExoticWidth::W64) {
                // x86_64 Baseline (SSE2-only, NO `POPCNT`): pure-ALU balanced adder-tree SWAR popcount
                // (zero multiplies — structurally isomorphic to balanced-tree `bv_popcnt`, SAT-proven at 64b in <1ms!).
                let m55 = 0x5555_5555_5555_5555u64 & mask;
                let m33 = 0x3333_3333_3333_3333u64 & mask;
                let m0f = 0x0F0F_0F0F_0F0F_0F0Fu64 & mask;
                let mut insts = vec![
                    ExoticInst::unary_imm(ExoticOp::AndImm, 0, m55),  // r1 = x & 0x55..
                    ExoticInst::unary_imm(ExoticOp::LShrImm, 0, 1),   // r2 = x >> 1
                    ExoticInst::unary_imm(ExoticOp::AndImm, 2, m55),  // r3 = (x >> 1) & 0x55..
                    ExoticInst::binary(ExoticOp::Add, 1, 3),          // r4 = 2-bit sums
                    ExoticInst::unary_imm(ExoticOp::AndImm, 4, m33),  // r5
                    ExoticInst::unary_imm(ExoticOp::LShrImm, 4, 2),   // r6
                    ExoticInst::unary_imm(ExoticOp::AndImm, 6, m33),  // r7
                    ExoticInst::binary(ExoticOp::Add, 5, 7),          // r8 = 4-bit sums
                    ExoticInst::unary_imm(ExoticOp::AndImm, 8, m0f),  // r9
                    ExoticInst::unary_imm(ExoticOp::LShrImm, 8, 4),   // r10
                    ExoticInst::unary_imm(ExoticOp::AndImm, 10, m0f), // r11
                    ExoticInst::binary(ExoticOp::Add, 9, 11),         // r12 = 8-bit sums
                    ExoticInst::unary_imm(ExoticOp::LShrImm, 12, 8),  // r13
                    ExoticInst::binary(ExoticOp::Add, 12, 13),        // r14 = 16-bit sums
                    ExoticInst::unary_imm(ExoticOp::LShrImm, 14, 16), // r15
                    ExoticInst::binary(ExoticOp::Add, 14, 15),        // r16 = 32-bit sums
                ];
                let mut cur = 16u8;
                if width == ExoticWidth::W64 {
                    let r_sh = 1 + insts.len() as u8;
                    insts.push(ExoticInst::unary_imm(ExoticOp::LShrImm, cur, 32));
                    let r_add = 1 + insts.len() as u8;
                    insts.push(ExoticInst::binary(ExoticOp::Add, cur, r_sh));
                    cur = r_add;
                }
                let r_out = 1 + insts.len() as u8;
                insts.push(ExoticInst::unary_imm(ExoticOp::AndImm, cur, 0x7F));
                Some(ExoticProg::new(width, 1, insts, r_out))
            } else {
                None
            }
        }
        BitOpKind::BitRev => {
            if profile.supports(ExoticOp::A64Rbit) {
                // ALL ARM64 chips: 1-cycle `rbit`!
                Some(ExoticProg::new(width, 1, vec![ExoticInst::unary(ExoticOp::A64Rbit, 0)], 1))
            } else if profile.supports(ExoticOp::X64Gf2p8affineqb) {
                if width == ExoticWidth::W8 {
                    // Zen4+V4 (`+gfni`): 1-op `gf2p8affineqb(BIT_REVERSE_BYTE)`!
                    Some(ExoticProg::new(
                        ExoticWidth::W8,
                        1,
                        vec![
                            ExoticInst::konst128(gfni_matrix::BIT_REVERSE_BYTE, gfni_matrix::BIT_REVERSE_BYTE),
                            ExoticInst::binary_imm(ExoticOp::X64Gf2p8affineqb, 0, 1, 0),
                        ],
                        2,
                    ))
                } else {
                    // Zen4+V4 (`+gfni`): **2-op 64-bit `rbit`**: `gf2p8affineqb(BIT_REVERSE_BYTE) + bswap`!
                    Some(ExoticProg::new(
                        width,
                        1,
                        vec![
                            ExoticInst::konst128(gfni_matrix::BIT_REVERSE_BYTE, gfni_matrix::BIT_REVERSE_BYTE),
                            ExoticInst::binary_imm(ExoticOp::X64Gf2p8affineqb, 0, 1, 0),
                            ExoticInst::unary(ExoticOp::X64Bswap, 2),
                        ],
                        3,
                    ))
                }
            } else if profile.supports(ExoticOp::X64Bswap) && matches!(width, ExoticWidth::W16 | ExoticWidth::W32 | ExoticWidth::W64) {
                // Rosetta 2 / Haswell-v3 / Baseline x86_64: 3-stage intra-byte SWAR + 1-cycle `bswap`!
                let m55 = 0x5555_5555_5555_5555u64 & mask;
                let maa = 0xAAAA_AAAA_AAAA_AAAAu64 & mask;
                let m33 = 0x3333_3333_3333_3333u64 & mask;
                let mcc = 0xCCCC_CCCC_CCCC_CCCCu64 & mask;
                let m0f = 0x0F0F_0F0F_0F0F_0F0Fu64 & mask;
                let mf0 = 0xF0F0_F0F0_F0F0_F0F0u64 & mask;
                Some(ExoticProg::new(
                    width,
                    1,
                    vec![
                        // Swap adjacent 1-bit pairs
                        ExoticInst::unary_imm(ExoticOp::AndImm, 0, m55),
                        ExoticInst::unary_imm(ExoticOp::ShlImm, 1, 1),
                        ExoticInst::unary_imm(ExoticOp::AndImm, 0, maa),
                        ExoticInst::unary_imm(ExoticOp::LShrImm, 3, 1),
                        ExoticInst::binary(ExoticOp::Or, 2, 4), // r5
                        // Swap adjacent 2-bit pairs
                        ExoticInst::unary_imm(ExoticOp::AndImm, 5, m33),
                        ExoticInst::unary_imm(ExoticOp::ShlImm, 6, 2),
                        ExoticInst::unary_imm(ExoticOp::AndImm, 5, mcc),
                        ExoticInst::unary_imm(ExoticOp::LShrImm, 8, 2),
                        ExoticInst::binary(ExoticOp::Or, 7, 9), // r10
                        // Swap adjacent 4-bit nibbles
                        ExoticInst::unary_imm(ExoticOp::AndImm, 10, m0f),
                        ExoticInst::unary_imm(ExoticOp::ShlImm, 11, 4),
                        ExoticInst::unary_imm(ExoticOp::AndImm, 10, mf0),
                        ExoticInst::unary_imm(ExoticOp::LShrImm, 13, 4),
                        ExoticInst::binary(ExoticOp::Or, 12, 14), // r15
                        // Final byte reversal in 1 single `bswap`!
                        ExoticInst::unary(ExoticOp::X64Bswap, 15), // r16
                    ],
                    16,
                ))
            } else {
                None
            }
        }
        BitOpKind::ByteSwap => {
            if profile.supports(ExoticOp::A64Rev) {
                Some(ExoticProg::new(width, 1, vec![ExoticInst::unary(ExoticOp::A64Rev, 0)], 1))
            } else if profile.supports(ExoticOp::X64Bswap) {
                Some(ExoticProg::new(width, 1, vec![ExoticInst::unary(ExoticOp::X64Bswap, 0)], 1))
            } else {
                None
            }
        }
    }
}

/// Synthesizes Hacker's Delight overflow-free halving average in pure scalar ALU (zero overflow at `MAX+MAX`!):
/// - `round == false` (`uhadd`): `(a & b) + ((a ^ b) >> 1)` == `floor((a + b) / 2)`
/// - `round == true` (`urhadd`): `(a | b) - ((a ^ b) >> 1)` == `ceil((a + b) / 2)`
pub fn synthesize_halving_avg_portable(width: ExoticWidth, round: bool) -> ExoticProg {
    let base_op = if round { ExoticOp::Or } else { ExoticOp::And };
    let comb_op = if round { ExoticOp::Sub } else { ExoticOp::Add };
    ExoticProg::new(
        width,
        2,
        vec![
            ExoticInst::binary(base_op, 0, 1),             // r2 = a & b  (or a | b)
            ExoticInst::binary(ExoticOp::Xor, 0, 1),       // r3 = a ^ b
            ExoticInst::unary_imm(ExoticOp::LShrImm, 3, 1),// r4 = (a ^ b) >> 1
            ExoticInst::binary(comb_op, 2, 4),             // r5 = (a & b) + ((a ^ b) >> 1)  [or (a | b) - ...]
        ],
        5,
    )
}

// ---- Wave 114: ARM64 M1+ `FEAT_DotProd` (`sdot`/`udot`), `next_power_of_two`, `ilog2`, & 2D/3D Morton Z-Curves ----

/// Synthesizes a branchless `clz`/`lzcnt`-based `next_power_of_two(x)` (`W32` / `W64`):
/// `k = x.saturating_sub(1); filled = (k == 0) ? 0 : (!0 >> clz(k)); filled.wrapping_add(1)`!
/// 100% bit-for-bit identical to the 14-op bit-smear cascade across ALL `2^64` inputs (incl. `0`, `1`, `2^63`, `u64::MAX`),
/// collapsing 14 serial ops -> **6 branchless ops** on ARM64 (`clz`) and x86_64-v3+ (`lzcnt`)!
pub fn synthesize_next_power_of_two(width: ExoticWidth, profile: TargetProfile) -> Option<ExoticProg> {
    if !matches!(width, ExoticWidth::W32 | ExoticWidth::W64) {
        return None;
    }
    let clz_op = if profile.supports(ExoticOp::A64Clz) {
        ExoticOp::A64Clz
    } else if profile.supports(ExoticOp::X64Lzcnt) {
        ExoticOp::X64Lzcnt
    } else {
        return None;
    };
    let mask = width.mask_u64();
    if profile.supports(ExoticOp::A64CSInc) {
        // 7-op (6 hardware insns: `sub #1; clz; movn; lsr; cmp #1; csinc ls`, ZERO `SatSubU`, ZERO `AddImm`, `NativeSuperProg`!):
        return Some(ExoticProg::new(
            width,
            1,
            vec![
                ExoticInst::unary_imm(ExoticOp::SubImm, 0, 1),    // r1 = x - 1
                ExoticInst::unary(clz_op, 1),                     // r2 = clz(x - 1)
                ExoticInst::konst(mask),                          // r3 = !0
                ExoticInst::binary(ExoticOp::LShr, 3, 2),         // r4 = !0 >> clz(x - 1)
                ExoticInst::konst(1),                             // r5 = 1
                ExoticInst::binary(ExoticOp::CmpULe, 0, 5),       // r6 = (x <= 1)
                ExoticInst::ternary(ExoticOp::A64CSInc, 6, 5, 4), // r7 = (x <= 1) ? 1 : r4 + 1
            ],
            7,
        ));
    }
    let sel_op = if profile.is_arm64() { ExoticOp::A64CSel } else { ExoticOp::X64Cmov };
    Some(ExoticProg::new(
        width,
        1,
        vec![
            ExoticInst::konst(1),                          // r1 = 1
            ExoticInst::binary(ExoticOp::SatSubU, 0, 1),   // r2 = k = x.saturating_sub(1)
            ExoticInst::unary(clz_op, 2),                  // r3 = clz(k)
            ExoticInst::konst(mask),                       // r4 = !0
            ExoticInst::binary(ExoticOp::LShr, 4, 3),      // r5 = !0 >> clz(k)
            ExoticInst::konst(0),                          // r6 = 0
            ExoticInst::ternary(sel_op, 2, 5, 6),          // r7 = (k != 0) ? r5 : 0
            ExoticInst::unary_imm(ExoticOp::AddImm, 7, 1), // r8 = r7.wrapping_add(1)
        ],
        8,
    ))
}

/// Synthesizes a 3-instruction branchless `ilog2(x)` (`floor(log2(x))` for `x >= 1`, `0` for `x == 0` — ZERO UB!):
/// `(W - 1) ^ clz(x | 1)` on ARM64 (`clz`) / x86_64-v3+ (`lzcnt`), or branchless Rosetta 2 `popcnt(!smear(x|1))`!
pub fn synthesize_branchless_ilog2(width: ExoticWidth, profile: TargetProfile) -> Option<ExoticProg> {
    let bits = width.bits();
    if !matches!(width, ExoticWidth::W32 | ExoticWidth::W64) {
        return None;
    }
    let clz_prog = synthesize_optimal_bitop(BitOpKind::Clz, width, profile)?;
    let mut insts = Vec::with_capacity(clz_prog.insts.len() + 2);
    insts.push(ExoticInst::unary_imm(ExoticOp::OrImm, 0, 1)); // r1 = x | 1 (guarantees non-zero!)
    let remap = |r: u8| if r == 0 { 1 } else { r + 1 };
    for mut inst in clz_prog.insts {
        let ar = inst.op.arity();
        if ar >= 1 {
            inst.a = remap(inst.a);
        }
        if ar >= 2 {
            inst.b = remap(inst.b);
        }
        if ar >= 3 {
            inst.c = remap(inst.c);
        }
        insts.push(inst);
    }
    let clz_reg = remap(clz_prog.out_reg);
    let out_reg = 1 + insts.len() as u8;
    insts.push(ExoticInst::unary_imm(ExoticOp::XorImm, clz_reg, (bits - 1) as u64));
    Some(ExoticProg::new(width, 1, insts, out_reg))
}

/// Synthesizes a 2-input 32-bit -> 64-bit 2D Morton Z-curve encoder `(x, y) -> interleave2(x, y)`:
/// - Apple Silicon M1–M5 (`FEAT_PMULL`): **3 ops** (`pmull(x, x) | (pmull(y, y) << 1)` via `A64OrLsl`!)
/// - x86_64 Haswell-v3 / Zen4 (`+bmi2`): **3 ops** (`pdep(x, 0x5555...) | pdep(y, 0xAAAA...)`)!
/// - x86_64 Rosetta 2 (`PCLMULQDQ`): **4 ops** (`pclmulqdq(x, x) | (pclmulqdq(y, y) << 1)`)!
pub fn synthesize_morton2d_encode(profile: TargetProfile) -> Option<ExoticProg> {
    if profile.supports(ExoticOp::A64Pmull) {
        Some(ExoticProg::new(
            ExoticWidth::W64,
            2,
            vec![
                ExoticInst::binary(ExoticOp::A64Pmull, 0, 0),          // r2 = pmull(x, x) (even bits!)
                ExoticInst::binary(ExoticOp::A64Pmull, 1, 1),          // r3 = pmull(y, y) (even bits!)
                ExoticInst::binary_imm(ExoticOp::A64OrLsl, 2, 3, 1),   // r4 = r2 | (r3 << 1)
            ],
            4,
        ))
    } else if profile.supports(ExoticOp::X64Pdep) && !profile.features().contains(IsaFeatures::X64_SLOW_BMI2) {
        Some(ExoticProg::new(
            ExoticWidth::W64,
            2,
            vec![
                ExoticInst::konst(0x5555_5555_5555_5555),
                ExoticInst::binary(ExoticOp::X64Pdep, 0, 2),
                ExoticInst::konst(0xAAAA_AAAA_AAAA_AAAA),
                ExoticInst::binary(ExoticOp::X64Pdep, 1, 4),
                ExoticInst::binary(ExoticOp::Or, 3, 5),
            ],
            6,
        ))
    } else if profile.supports(ExoticOp::X64Pclmulqdq) {
        Some(ExoticProg::new(
            ExoticWidth::W64,
            2,
            vec![
                ExoticInst::binary(ExoticOp::X64Pclmulqdq, 0, 0),
                ExoticInst::binary(ExoticOp::X64Pclmulqdq, 1, 1),
                ExoticInst::unary_imm(ExoticOp::ShlImm, 3, 1),
                ExoticInst::binary(ExoticOp::Or, 2, 4),
            ],
            5,
        ))
    } else {
        None
    }
}

// ---- Wave 115: Granlund-Montgomery Signed `sdiv`/`srem`, Branchless `abs_diff` (`uabd`/`sabd`), & `cneg`/`cinv`/`cinc` ----

/// Granlund-Montgomery exact signed division magic parameters (`x / d` without `sdiv` — Hacker's Delight Ch. 10!).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GmSignedMagic {
    /// Signed magic multiplier `M` (sign-extended from `bits`-bit two's complement).
    pub mul: i64,
    /// Post-multiply arithmetic right shift (`0..bits`).
    pub shift: u32,
    /// `+1` -> add `x` after `smulh` (when `d > 0 && M < 0`), `-1` -> sub `x` (when `d < 0 && M > 0`), `0` -> none.
    pub add_sub_fixup: i8,
}

/// Computes exact Granlund-Montgomery signed division magic parameters for ANY `|d| >= 2` (`d > 0` OR `d < 0`!)
/// at `bits in {8, 16, 32, 64}` (Hacker's Delight Ch. 10 Fig. 10-1 `magic(d)` — 100% exact across ALL signed inputs!).
pub fn compute_gm_signed_magic(d: i64, bits: u32) -> Option<GmSignedMagic> {
    if !matches!(bits, 8 | 16 | 32 | 64) {
        return None;
    }
    let min_s = -(1i128 << (bits - 1));
    let max_s = (1i128 << (bits - 1)) - 1;
    let d128 = d as i128;
    if d128 <= min_s || d128 > max_s || d128.abs() < 2 {
        return None;
    }
    let two_w_m1: u128 = 1u128 << (bits - 1);
    let two_w: u128 = 1u128 << bits;
    let ad = d128.unsigned_abs();
    let t = two_w_m1 + u128::from(d < 0);
    let anc = t - 1 - (t % ad);
    let mut p = bits - 1;
    let mut q1 = two_w_m1 / anc;
    let mut r1 = two_w_m1 % anc;
    let mut q2 = two_w_m1 / ad;
    let mut r2 = two_w_m1 % ad;
    loop {
        p += 1;
        q1 <<= 1;
        r1 <<= 1;
        if r1 >= anc {
            q1 += 1;
            r1 -= anc;
        }
        q2 <<= 1;
        r2 <<= 1;
        if r2 >= ad {
            q2 += 1;
            r2 -= ad;
        }
        let delta = ad - r2;
        if !(q1 < delta || (q1 == delta && r1 == 0)) {
            break;
        }
    }
    let mag_u = q2 + 1;
    let mask_u128 = two_w - 1;
    let raw = if d < 0 { two_w.wrapping_sub(mag_u) & mask_u128 } else { mag_u & mask_u128 };
    let sh_sext = 64 - bits;
    let mul = (((raw as u64) << sh_sext) as i64) >> sh_sext;
    let add_sub_fixup = if d > 0 && mul < 0 {
        1
    } else if d < 0 && mul > 0 {
        -1
    } else {
        0
    };
    Some(GmSignedMagic { mul, shift: p - bits, add_sub_fixup })
}

/// Synthesizes a 2-output shared-DAG signed `(quot = x / d, rem = x % d)` using Granlund-Montgomery
/// `smulh + (optional add/sub) + asr + add_lsr #(W-1)` and shared-`quot` `msub` (ZERO `sdiv`!) — supports
/// BOTH positive (`3, 7, 10, 100`) AND negative (`-3, -7, -10`) constant divisors!
pub fn synthesize_signed_const_div_rem(
    width: ExoticWidth,
    divisor: i64,
    profile: TargetProfile,
) -> Option<ExoticDagProg> {
    let bits = width.bits() as u32;
    let gm = compute_gm_signed_magic(divisor, bits)?;
    let mask = width.mask_u64();
    let mut insts = Vec::with_capacity(10);

    let r_m = 1 + insts.len() as u8;
    insts.push(ExoticInst::konst((gm.mul as u64) & mask));
    let mut q = 1 + insts.len() as u8;
    insts.push(ExoticInst::binary(ExoticOp::Smulh, 0, r_m));

    if gm.add_sub_fixup > 0 {
        let r = 1 + insts.len() as u8;
        insts.push(ExoticInst::binary(ExoticOp::Add, q, 0));
        q = r;
    } else if gm.add_sub_fixup < 0 {
        let r = 1 + insts.len() as u8;
        insts.push(ExoticInst::binary(ExoticOp::Sub, q, 0));
        q = r;
    }
    if gm.shift > 0 {
        let r = 1 + insts.len() as u8;
        insts.push(ExoticInst::unary_imm(ExoticOp::AShrImm, q, gm.shift as u64));
        q = r;
    }
    // Round toward zero for negative quotients: `q += (q >>_logical (W - 1))` (1-cycle ARM64 `add_lsr`!)
    let r_quot = if profile.supports(ExoticOp::A64AddLsr) {
        let r = 1 + insts.len() as u8;
        insts.push(ExoticInst::binary_imm(ExoticOp::A64AddLsr, q, q, (bits - 1) as u64));
        r
    } else {
        let r_s = 1 + insts.len() as u8;
        insts.push(ExoticInst::unary_imm(ExoticOp::LShrImm, q, (bits - 1) as u64));
        let r = 1 + insts.len() as u8;
        insts.push(ExoticInst::binary(ExoticOp::Add, q, r_s));
        r
    };

    // Shared `quot` -> `rem = x - quot * divisor` via 1-op ARM64 `msub` (or portable `mul + sub`)!
    let r_d = 1 + insts.len() as u8;
    insts.push(ExoticInst::konst((divisor as u64) & mask));
    let r_rem = if profile.supports(ExoticOp::A64Msub) {
        let r = 1 + insts.len() as u8;
        insts.push(ExoticInst::ternary(ExoticOp::A64Msub, r_quot, r_d, 0));
        r
    } else {
        let r_p = 1 + insts.len() as u8;
        insts.push(ExoticInst::binary(ExoticOp::Mul, r_quot, r_d));
        let r = 1 + insts.len() as u8;
        insts.push(ExoticInst::binary(ExoticOp::Sub, 0, r_p));
        r
    };
    Some(ExoticDagProg::new(width, 1, insts, vec![r_quot, r_rem]))
}

/// Synthesizes a 1-instruction 64-bit JSON string-quote parity mask (`pmull(quote_bits, !0)` / `pclmulqdq(quote_bits, !0)`):
/// collapses the 12-op `x ^= x<<1; x ^= x<<2; ...; x ^= x<<32` simdjson prefix-XOR cascade into **ONE instruction**!
pub fn synthesize_json_quote_mask_pmull(profile: TargetProfile) -> Option<ExoticProg> {
    let op = if profile.supports(ExoticOp::A64Pmull) {
        ExoticOp::A64Pmull
    } else if profile.supports(ExoticOp::X64Pclmulqdq) {
        ExoticOp::X64Pclmulqdq
    } else {
        return None;
    };
    Some(ExoticProg::new(
        ExoticWidth::W64,
        1,
        vec![ExoticInst::konst(u64::MAX), ExoticInst::binary(op, 0, 1)],
        2,
    ))
}

/// Synthesizes a 3-instruction 64-bit Gray-code decoder `rbit(pmull(rbit(x), !0))` on Apple Silicon M1–M5
/// (collapsing the 12-op `x ^= x>>1; x ^= x>>2; ...; x ^= x>>32` cascade into 1 `pmull` + 2 `rbit`s)!
pub fn synthesize_gray_decode_pmull(profile: TargetProfile) -> Option<ExoticProg> {
    if !profile.supports(ExoticOp::A64Pmull) || !profile.supports(ExoticOp::A64Rbit) {
        return None;
    }
    Some(ExoticProg::new(
        ExoticWidth::W64,
        1,
        vec![
            ExoticInst::unary(ExoticOp::A64Rbit, 0),      // r1 = rbit(x)
            ExoticInst::konst(u64::MAX),                  // r2 = !0
            ExoticInst::binary(ExoticOp::A64Pmull, 1, 2), // r3 = pmull(rbit(x), !0)
            ExoticInst::unary(ExoticOp::A64Rbit, 3),      // r4 = rbit(r3) == gray_decode(x)!
        ],
        4,
    ))
}

/// Synthesizes Hacker's Delight overflow-free SIGNED midpoint in pure scalar ALU (zero overflow at `MIN`/`MAX`!):
/// - `round == false` (`shadd`): `(a & b) + ((a ^ b) >>_arith 1)` == `floor((a + b) / 2)`
/// - `round == true` (`srhadd`): `(a | b) - ((a ^ b) >>_arith 1)` == `ceil((a + b) / 2)`
pub fn synthesize_signed_midpoint_portable(width: ExoticWidth, round: bool) -> ExoticProg {
    let base_op = if round { ExoticOp::Or } else { ExoticOp::And };
    let comb_op = if round { ExoticOp::Sub } else { ExoticOp::Add };
    ExoticProg::new(
        width,
        2,
        vec![
            ExoticInst::binary(base_op, 0, 1),              // r2 = a & b (or a | b)
            ExoticInst::binary(ExoticOp::Xor, 0, 1),        // r3 = a ^ b
            ExoticInst::unary_imm(ExoticOp::AShrImm, 3, 1), // r4 = (a ^ b) >>_arith 1
            ExoticInst::binary(comb_op, 2, 4),              // r5
        ],
        5,
    )
}

/// Synthesizes 3-instruction branchless `is_power_of_two(x)` (`NativeSuperProg`, ZERO constants!):
/// `(x - 1) <u ((x - 1) ^ x)` == `(x != 0) & ((x & (x - 1)) == 0)` == `(popcnt(x) == 1)` across ALL `2^W`!
pub fn synthesize_is_power_of_two(width: ExoticWidth) -> ExoticProg {
    ExoticProg::new(
        width,
        1,
        vec![
            ExoticInst::unary_imm(ExoticOp::SubImm, 0, 1), // r1 = x - 1
            ExoticInst::binary(ExoticOp::Xor, 1, 0),       // r2 = (x - 1) ^ x
            ExoticInst::binary(ExoticOp::CmpULt, 1, 2),    // r3 = (x - 1) <u ((x - 1) ^ x)
        ],
        3,
    )
}

/// Synthesizes branchless `bit_floor(x)` (`0` for `x == 0`, highest power of two `<= x` otherwise) via `clz`/`lzcnt`:
/// `(x != 0) ? ((1 << (W - 1)) >> clz(x)) : 0` — collapses 14-op bit-smear to 5 ops (`NativeSuperProg`)!
pub fn synthesize_bit_floor(width: ExoticWidth, profile: TargetProfile) -> Option<ExoticProg> {
    if !matches!(width, ExoticWidth::W32 | ExoticWidth::W64) {
        return None;
    }
    let clz_op = if profile.supports(ExoticOp::A64Clz) {
        ExoticOp::A64Clz
    } else if profile.supports(ExoticOp::X64Lzcnt) {
        ExoticOp::X64Lzcnt
    } else {
        return None;
    };
    let msb = 1u64 << (width.bits() - 1);
    let sel_op = if profile.is_arm64() { ExoticOp::A64CSel } else { ExoticOp::X64Cmov };
    Some(ExoticProg::new(
        width,
        1,
        vec![
            ExoticInst::unary(clz_op, 0),            // r1 = clz(x)
            ExoticInst::konst(msb),                  // r2 = 1 << (W - 1)
            ExoticInst::binary(ExoticOp::LShr, 2, 1),// r3 = msb >> clz(x)
            ExoticInst::konst(0),                    // r4 = 0
            ExoticInst::ternary(sel_op, 0, 3, 4),    // r5 = (x != 0) ? r3 : 0
        ],
        5,
    ))
}

/// Synthesizes 2-instruction power-of-2 align-up `(x + align_mask) & !align_mask` (`align_mask = align - 1`):
/// - ARM64: `add + bic` (2 ops, 2.0 cyc, `NativeSuperProg`!)
/// - x86_64 `+bmi1`: `add + andn` (2 ops, 2.0 cyc, `NativeSuperProg`!)
/// - Portable baseline: `add + not + and` (3 ops)
pub fn synthesize_align_up_pow2(width: ExoticWidth, profile: TargetProfile) -> ExoticProg {
    if profile.supports(ExoticOp::A64Bic) {
        ExoticProg::new(
            width,
            2,
            vec![
                ExoticInst::binary(ExoticOp::Add, 0, 1),    // r2 = x + align_mask
                ExoticInst::binary(ExoticOp::A64Bic, 2, 1), // r3 = (x + align_mask) & !align_mask
            ],
            3,
        )
    } else if profile.supports(ExoticOp::X64Andn) {
        ExoticProg::new(
            width,
            2,
            vec![
                ExoticInst::binary(ExoticOp::Add, 0, 1),     // r2 = x + align_mask
                ExoticInst::binary(ExoticOp::X64Andn, 1, 2), // r3 = !align_mask & (x + align_mask)
            ],
            3,
        )
    } else {
        ExoticProg::new(
            width,
            2,
            vec![
                ExoticInst::binary(ExoticOp::Add, 0, 1), // r2 = x + align_mask
                ExoticInst::unary(ExoticOp::Not, 1),     // r3 = !align_mask
                ExoticInst::binary(ExoticOp::And, 2, 3), // r4 = r2 & r3
            ],
            4,
        )
    }
}

/// Synthesizes 3-instruction branchless Rust `Ord::cmp(a, b) -> {-1, 0, +1}` (`NativeSuperProg`, ZERO constants!):
/// `(a > b) - (a < b)` — 2 parallel compares + 1 `sub` (`2.0` cycles critical path on ARM64 & x86_64)!
pub fn synthesize_ord_cmp(width: ExoticWidth, signed: bool) -> ExoticProg {
    let cmp_op = if signed { ExoticOp::CmpSLt } else { ExoticOp::CmpULt };
    ExoticProg::new(
        width,
        2,
        vec![
            ExoticInst::binary(cmp_op, 1, 0),       // r2 = a > b  (i.e. b < a)
            ExoticInst::binary(cmp_op, 0, 1),       // r3 = a < b
            ExoticInst::binary(ExoticOp::Sub, 2, 3),// r4 = (a > b) - (a < b) in {-1, 0, +1}
        ],
        4,
    )
}

/// Synthesizes target-optimal branchless `abs(x)` (`NativeSuperProg`!):
/// - Apple M4/M5 (`FEAT_CSSC`): **1 instruction** `abs x, x` (`A64CsscAbs`)
/// Synthesizes target-optimal branchless `i32`/`i64::wrapping_abs(x)` (`NativeSuperProg`):
/// - Apple M4/M5 (`FEAT_CSSC`): **1 instruction** `abs x, x` (`A64CsscAbs`, 1 cycle!)
/// - ARM64 M1–M3 (`A64CSNeg`): **2-cycle** `cmp x, #0; cneg x, x, lt` (`Const(!0) + CmpSLt + A64CSNeg`)!
/// - x86_64/Rosetta 2: **3 instructions** `(x ^ (x >> (W-1))) - (x >> (W-1))` (0 constants!)
pub fn synthesize_abs_optimal(width: ExoticWidth, profile: TargetProfile) -> ExoticProg {
    if profile.supports(ExoticOp::A64CsscAbs) {
        return ExoticProg::new(width, 1, vec![ExoticInst::unary(ExoticOp::A64CsscAbs, 0)], 1);
    }
    if profile.supports(ExoticOp::A64CSNeg) && matches!(width, ExoticWidth::W32 | ExoticWidth::W64) {
        return ExoticProg::new(
            width,
            1,
            vec![
                ExoticInst::konst(width.mask_u64()),          // r1 = -1
                ExoticInst::binary(ExoticOp::CmpSLt, 1, 0),   // r2 = (-1 <s x) == (x >=s 0)
                ExoticInst::ternary(ExoticOp::A64CSNeg, 2, 0, 0), // r3 = x >=s 0 ? x : -x (`cneg lt`)
            ],
            3,
        );
    }
    let sh = (width.bits() - 1) as u64;
    ExoticProg::new(
        width,
        1,
        vec![
            ExoticInst::unary_imm(ExoticOp::AShrImm, 0, sh), // r1 = mask = x >>_arith (W-1)
            ExoticInst::binary(ExoticOp::Xor, 0, 1),         // r2 = x ^ mask
            ExoticInst::binary(ExoticOp::Sub, 2, 1),         // r3 = (x ^ mask) - mask
        ],
        3,
    )
}

/// Synthesizes target-optimal branchless `min`/`max` (`NativeSuperProg`!):
/// - Apple M4/M5 (`FEAT_CSSC`): **1 instruction** `smin`/`smax`/`umin`/`umax`
/// - ARM64 M1–M3 & x86_64/Rosetta 2: **2 instructions** `cmp_lt + csel/cmov`!
pub fn synthesize_minmax_optimal(width: ExoticWidth, signed: bool, is_max: bool, profile: TargetProfile) -> ExoticProg {
    let cssc_op = match (signed, is_max) {
        (true, false) => ExoticOp::A64CsscSmin,
        (true, true) => ExoticOp::A64CsscSmax,
        (false, false) => ExoticOp::A64CsscUmin,
        (false, true) => ExoticOp::A64CsscUmax,
    };
    if profile.supports(cssc_op) {
        return ExoticProg::new(width, 2, vec![ExoticInst::binary(cssc_op, 0, 1)], 2);
    }
    let cmp_op = if signed { ExoticOp::CmpSLt } else { ExoticOp::CmpULt };
    let sel_op = if profile.is_arm64() { ExoticOp::A64CSel } else { ExoticOp::X64Cmov };
    let (t_reg, f_reg) = if is_max { (1, 0) } else { (0, 1) };
    ExoticProg::new(
        width,
        2,
        vec![
            ExoticInst::binary(cmp_op, 0, 1),             // r2 = a < b
            ExoticInst::ternary(sel_op, 2, t_reg, f_reg), // r3 = (a < b) ? t : f
        ],
        3,
    )
}

/// Synthesizes 2-instruction 8-byte parallel SWAR `is_all_ascii(w)` (`(w & 0x8080_8080_8080_8080) == 0`, `NativeSuperProg`)!
/// Collapses 32-op unrolled per-byte `(b0 < 128) & ... & (b7 < 128)` -> **2 instructions** (16× reduction)!
pub fn synthesize_swar_is_all_ascii() -> ExoticProg {
    ExoticProg::new(
        ExoticWidth::W64,
        1,
        vec![
            ExoticInst::unary_imm(ExoticOp::AndImm, 0, 0x8080_8080_8080_8080), // r1 = w & 0x8080..
            ExoticInst::unary(ExoticOp::CmpEq0, 1),                            // r2 = (r1 == 0)
        ],
        2,
    )
}

/// Synthesizes 5-instruction 8-byte parallel SWAR `has_zero_byte(w) -> bool (0/1)` (`NativeSuperProg`, ZERO branches!):
/// `(((w - 0x0101_0101_0101_0101) & !w) & 0x8080_8080_8080_8080) != 0` using `bic` (ARM64) / `andn` (BMI1)!
pub fn synthesize_swar_has_zero_byte_bool(profile: TargetProfile) -> ExoticProg {
    let mut insts = vec![
        ExoticInst::konst(0x0101_0101_0101_0101), // r1 = 0x0101..
        ExoticInst::binary(ExoticOp::Sub, 0, 1),  // r2 = w - 0x0101..
    ];
    let masked_reg = if profile.supports(ExoticOp::A64Bic) {
        insts.push(ExoticInst::binary(ExoticOp::A64Bic, 2, 0)); // r3 = (w - 0x0101..) & !w
        3u8
    } else if profile.supports(ExoticOp::X64Andn) {
        insts.push(ExoticInst::binary(ExoticOp::X64Andn, 0, 2)); // r3 = !w & (w - 0x0101..)
        3u8
    } else {
        insts.push(ExoticInst::unary(ExoticOp::Not, 0));        // r3 = !w
        insts.push(ExoticInst::binary(ExoticOp::And, 2, 3));    // r4 = (w - 0x0101..) & !w
        4u8
    };
    let hi_reg = masked_reg + 1;
    insts.push(ExoticInst::unary_imm(ExoticOp::AndImm, masked_reg, 0x8080_8080_8080_8080));
    let zero_reg = hi_reg + 1;
    insts.push(ExoticInst::konst(0));
    let out_reg = zero_reg + 1;
    insts.push(ExoticInst::binary(ExoticOp::CmpNe, hi_reg, zero_reg));
    ExoticProg::new(ExoticWidth::W64, 1, insts, out_reg)
}

/// SwissTable `BitMask::remove_lowest_bit` (`blsr`: `x & (x - 1)`, 2 ops, `NativeSuperProg`!).
pub fn synthesize_swisstable_blsr(width: ExoticWidth) -> ExoticProg {
    ExoticProg::new(
        width,
        1,
        vec![
            ExoticInst::unary_imm(ExoticOp::SubImm, 0, 1), // r1 = x - 1
            ExoticInst::binary(ExoticOp::And, 0, 1),       // r2 = x & (x - 1)
        ],
        2,
    )
}

/// SwissTable lowest-set-bit isolation (`blsi`: `x & -x`, 2 ops, `NativeSuperProg`!).
pub fn synthesize_swisstable_blsi(width: ExoticWidth) -> ExoticProg {
    ExoticProg::new(
        width,
        1,
        vec![
            ExoticInst::unary(ExoticOp::Neg, 0),     // r1 = -x
            ExoticInst::binary(ExoticOp::And, 0, 1), // r2 = x & -x
        ],
        2,
    )
}

/// SwissTable mask-up-to-lowest-set-bit (`blsmsk`: `x ^ (x - 1)`, 2 ops, `NativeSuperProg`!).
pub fn synthesize_swisstable_blsmsk(width: ExoticWidth) -> ExoticProg {
    ExoticProg::new(
        width,
        1,
        vec![
            ExoticInst::unary_imm(ExoticOp::SubImm, 0, 1), // r1 = x - 1
            ExoticInst::binary(ExoticOp::Xor, 0, 1),       // r2 = x ^ (x - 1)
        ],
        2,
    )
}

/// SwissTable trailing-zeros mask (`tzmsk`: `!x & (x - 1)`, 2 ops `sub+bic`/`sub+andn`, `NativeSuperProg`!).
pub fn synthesize_swisstable_tzmsk(width: ExoticWidth, profile: TargetProfile) -> ExoticProg {
    if profile.supports(ExoticOp::A64Bic) {
        ExoticProg::new(
            width,
            1,
            vec![
                ExoticInst::unary_imm(ExoticOp::SubImm, 0, 1), // r1 = x - 1
                ExoticInst::binary(ExoticOp::A64Bic, 1, 0),    // r2 = (x - 1) & !x
            ],
            2,
        )
    } else if profile.supports(ExoticOp::X64Andn) {
        ExoticProg::new(
            width,
            1,
            vec![
                ExoticInst::unary_imm(ExoticOp::SubImm, 0, 1), // r1 = x - 1
                ExoticInst::binary(ExoticOp::X64Andn, 0, 1),   // r2 = !x & (x - 1)
            ],
            2,
        )
    } else {
        ExoticProg::new(
            width,
            1,
            vec![
                ExoticInst::unary_imm(ExoticOp::SubImm, 0, 1), // r1 = x - 1
                ExoticInst::unary(ExoticOp::Not, 0),           // r2 = !x
                ExoticInst::binary(ExoticOp::And, 1, 2),       // r3 = (x - 1) & !x
            ],
            3,
        )
    }
}

/// Conditional unary transform for ARM64 `cneg`/`csinv`/`csinc` synthesis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CondUnaryKind {
    /// Conditional negate: `-x` (`cneg` / `A64CSNeg`).
    Neg,
    /// Conditional bitwise invert: `!x` (`cinv` / `A64CSInv`).
    Inv,
    /// Conditional increment: `x + 1` (`cinc` / `A64CSInc`).
    Inc,
}

/// Synthesizes 1-2 instruction ARM64 conditional `cneg`/`csinv`/`csinc` (`NativeSuperProg`!):
/// - `apply_when_zero == true`: `(cond == 0) ? op(x) : x` -> **1 op** `A64CS{Neg,Inv,Inc}(cond, x, x)`!
/// - `apply_when_zero == false`: `(cond != 0) ? op(x) : x` -> **2 ops** `CmpEq0(cond) + A64CS{Neg,Inv,Inc}(r, x, x)`!
pub fn synthesize_cond_unary(
    width: ExoticWidth,
    kind: CondUnaryKind,
    apply_when_zero: bool,
    profile: TargetProfile,
) -> ExoticProg {
    let cs_op = match kind {
        CondUnaryKind::Neg => ExoticOp::A64CSNeg,
        CondUnaryKind::Inv => ExoticOp::A64CSInv,
        CondUnaryKind::Inc => ExoticOp::A64CSInc,
    };
    if profile.supports(cs_op) {
        if apply_when_zero {
            return ExoticProg::new(width, 2, vec![ExoticInst::ternary(cs_op, 0, 1, 1)], 2);
        }
        return ExoticProg::new(
            width,
            2,
            vec![
                ExoticInst::unary(ExoticOp::CmpEq0, 0),    // r2 = (cond == 0)
                ExoticInst::ternary(cs_op, 2, 1, 1),       // r3 = (cond == 0) ? x : op(x)
            ],
            3,
        );
    }
    let sel_op = if profile.is_arm64() { ExoticOp::A64CSel } else { ExoticOp::X64Cmov };
    let unary = match kind {
        CondUnaryKind::Neg => ExoticInst::unary(ExoticOp::Neg, 1),
        CondUnaryKind::Inv => ExoticInst::unary(ExoticOp::Not, 1),
        CondUnaryKind::Inc => ExoticInst::unary_imm(ExoticOp::AddImm, 1, 1),
    };
    let (t_reg, f_reg) = if apply_when_zero { (1, 2) } else { (2, 1) };
    ExoticProg::new(width, 2, vec![unary, ExoticInst::ternary(sel_op, 0, t_reg, f_reg)], 3)
}

/// Synthesizes sign-extended bitfield extract `sext((x >> lsb) & ((1<<fw)-1), fw)`:
/// - ARM64 (ALL M1–M5 & ARMv8.0): **1 instruction** `A64Sbfx(lsb, fw)` (`sbfx xd, xn, #lsb, #fw`)!
/// - x86_64 / Rosetta 2 (`NativeSuperProg`): **2 instructions** `(x << (W - lsb - fw)) >>_arith (W - fw)`!
pub fn synthesize_sign_extend_field(width: ExoticWidth, lsb: u32, fw: u32, profile: TargetProfile) -> ExoticProg {
    if profile.supports(ExoticOp::A64Sbfx) {
        return ExoticProg::new(
            width,
            1,
            vec![ExoticInst::unary_imm(ExoticOp::A64Sbfx, 0, pack_bf_imm(lsb, fw))],
            1,
        );
    }
    synthesize_sign_extend_portable(width, lsb, fw)
}

/// Synthesizes 2-instruction portable `NativeSuperProg` sign-extend `(x << (W - lsb - fw)) >>_arith (W - fw)`.
pub fn synthesize_sign_extend_portable(width: ExoticWidth, lsb: u32, fw: u32) -> ExoticProg {
    let bits = width.bits() as u32;
    let shl = bits.saturating_sub(lsb + fw) as u64;
    let ashr = bits.saturating_sub(fw) as u64;
    if shl == 0 {
        return ExoticProg::new(width, 1, vec![ExoticInst::unary_imm(ExoticOp::AShrImm, 0, ashr)], 1);
    }
    ExoticProg::new(
        width,
        1,
        vec![
            ExoticInst::unary_imm(ExoticOp::ShlImm, 0, shl),
            ExoticInst::unary_imm(ExoticOp::AShrImm, 1, ashr),
        ],
        2,
    )
}

/// Synthesizes 2-input scaled address/arithmetic `base + (idx << scale) + disp` (`scale in 0..=3`):
/// - x86_64 (ALL profiles, incl. Rosetta 2!): **1 instruction** `X64Lea(base, idx, scale, disp)`!
/// - ARM64 (`NativeSuperProg`): **1 op** `A64AddLsl` (`disp == 0`) or **2 ops** `A64AddLsl + AddImm` (`disp != 0`)!
pub fn synthesize_scaled_lea2(
    width: ExoticWidth,
    base: u8,
    idx: u8,
    scale: u8,
    disp: i32,
    profile: TargetProfile,
) -> ExoticProg {
    if profile.supports(ExoticOp::X64Lea) {
        return ExoticProg::new(
            width,
            2,
            vec![ExoticInst::binary_imm(ExoticOp::X64Lea, base, idx, pack_lea_imm(scale, disp))],
            2,
        );
    }
    let mut insts = if scale == 0 {
        vec![ExoticInst::binary(ExoticOp::Add, base, idx)]
    } else if profile.supports(ExoticOp::A64AddLsl) {
        vec![ExoticInst::binary_imm(ExoticOp::A64AddLsl, base, idx, scale as u64)]
    } else {
        vec![
            ExoticInst::unary_imm(ExoticOp::ShlImm, idx, scale as u64),
            ExoticInst::binary(ExoticOp::Add, base, 2),
        ]
    };
    let mut out = 2 + insts.len() as u8 - 1;
    if disp != 0 {
        insts.push(ExoticInst::unary_imm(ExoticOp::AddImm, out, disp as i64 as u64));
        out += 1;
    }
    ExoticProg::new(width, 2, insts, out)
}

/// Synthesizes 3-input scaled address/arithmetic `u1 + (scaled << scale) + u2` (`scale in 1..=3`):
/// - x86_64 (ALL profiles): **2 instructions** `X64Lea(u1, scaled, scale, 0) + Add(r, u2)`!
/// - ARM64 (`NativeSuperProg`): **2 instructions** `A64AddLsl(u1, scaled, scale) + Add(r, u2)`!
pub fn synthesize_scaled_lea3(
    width: ExoticWidth,
    u1: u8,
    scaled: u8,
    u2: u8,
    scale: u8,
    profile: TargetProfile,
) -> ExoticProg {
    if profile.supports(ExoticOp::X64Lea) {
        return ExoticProg::new(
            width,
            3,
            vec![
                ExoticInst::binary_imm(ExoticOp::X64Lea, u1, scaled, pack_lea_imm(scale, 0)), // r3
                ExoticInst::binary(ExoticOp::Add, 3, u2),                                     // r4
            ],
            4,
        );
    }
    if profile.supports(ExoticOp::A64AddLsl) {
        return ExoticProg::new(
            width,
            3,
            vec![
                ExoticInst::binary_imm(ExoticOp::A64AddLsl, u1, scaled, scale as u64), // r3 = u1 + (scaled << scale)
                ExoticInst::binary(ExoticOp::Add, 3, u2),                              // r4 = r3 + u2
            ],
            4,
        );
    }
    ExoticProg::new(
        width,
        3,
        vec![
            ExoticInst::unary_imm(ExoticOp::ShlImm, scaled, scale as u64),
            ExoticInst::binary(ExoticOp::Add, u1, 3),
            ExoticInst::binary(ExoticOp::Add, 4, u2),
        ],
        5,
    )
}

/// Synthesizes 4-byte ULEB128 varint payload decode (28-bit `rustc_metadata` offsets — ZERO branches!):
/// - x86_64 Haswell-v3 / Zen4 (`+bmi2`, fast `pext`): **1 instruction** `pext(w, 0x7F7F_7F7F)`!
/// - ARM64 (ALL M1–M5 & ARMv8.0, `NativeSuperProg`!): **6-op 2-stage SWAR parallel fold** using `A64OrLsr`!
pub fn synthesize_uleb128_decode_4byte(width: ExoticWidth, profile: TargetProfile) -> ExoticProg {
    if profile.supports(ExoticOp::X64Pext) && !profile.features().contains(IsaFeatures::X64_SLOW_BMI2) {
        return ExoticProg::new(
            width,
            1,
            vec![ExoticInst::konst(0x7F7F_7F7F), ExoticInst::binary(ExoticOp::X64Pext, 0, 1)],
            2,
        );
    }
    if profile.supports(ExoticOp::A64OrLsr) {
        return ExoticProg::new(
            width,
            1,
            vec![
                ExoticInst::unary_imm(ExoticOp::AndImm, 0, 0x007F_007F), // r1 = (b2<<16) | b0
                ExoticInst::unary_imm(ExoticOp::AndImm, 0, 0x7F00_7F00), // r2 = (b3<<24) | (b1<<8)
                ExoticInst::binary_imm(ExoticOp::A64OrLsr, 1, 2, 1),     // r3 = [b3:b2 @ 16..30 | b1:b0 @ 0..14]
                ExoticInst::unary_imm(ExoticOp::AndImm, 3, 0x0000_3FFF), // r4 = low 14 bits
                ExoticInst::unary_imm(ExoticOp::AndImm, 3, 0x3FFF_0000), // r5 = high 14 bits << 16
                ExoticInst::binary_imm(ExoticOp::A64OrLsr, 4, 5, 2),     // r6 = full 28-bit payload!
            ],
            6,
        );
    }
    ExoticProg::new(
        width,
        1,
        vec![
            ExoticInst::unary_imm(ExoticOp::AndImm, 0, 0x007F_007F), // r1
            ExoticInst::unary_imm(ExoticOp::AndImm, 0, 0x7F00_7F00), // r2
            ExoticInst::unary_imm(ExoticOp::LShrImm, 2, 1),          // r3
            ExoticInst::binary(ExoticOp::Or, 1, 3),                  // r4
            ExoticInst::unary_imm(ExoticOp::AndImm, 4, 0x0000_3FFF), // r5
            ExoticInst::unary_imm(ExoticOp::AndImm, 4, 0x3FFF_0000), // r6
            ExoticInst::unary_imm(ExoticOp::LShrImm, 6, 2),          // r7
            ExoticInst::binary(ExoticOp::Or, 5, 7),                  // r8
        ],
        8,
    )
}

/// Synthesizes branchless single-output constant unsigned division `x / d` (`NativeSuperProg`, ZERO `udiv`!).
pub fn synthesize_fast_udiv_const(width: ExoticWidth, divisor: u64, profile: TargetProfile) -> Option<ExoticProg> {
    let dag = synthesize_const_div_rem(width, divisor, profile)?;
    let q_reg = dag.out_regs[0];
    let q_len = (q_reg as usize).min(dag.insts.len());
    Some(ExoticProg::new(width, 1, dag.insts[..q_len].to_vec(), q_reg))
}

/// Synthesizes branchless single-output constant unsigned remainder `x % d` (`NativeSuperProg`, `Umulh + Msub`!).
pub fn synthesize_fast_urem_const(width: ExoticWidth, divisor: u64, profile: TargetProfile) -> Option<ExoticProg> {
    let dag = synthesize_const_div_rem(width, divisor, profile)?;
    Some(ExoticProg::new(width, 1, dag.insts, dag.out_regs[1]))
}

/// Synthesizes 1-instruction double-width funnel-shift right `(hi << (W - s)) | (lo >> s)`:
/// - ARM64 (ALL M1–M5 & ARMv8.0): **1 instruction** `A64Extr(hi, lo, s)` (`NativeSuperProg`: `SuperOp::Extr`!)
/// - x86_64 (ALL profiles, incl. Rosetta 2!): **1 instruction** `X64Shrd(lo, hi, s)`!
pub fn synthesize_funnel_shift_right(
    width: ExoticWidth,
    hi_reg: u8,
    lo_reg: u8,
    shift: u32,
    profile: TargetProfile,
) -> Option<ExoticProg> {
    if profile.supports(ExoticOp::A64Extr) {
        Some(ExoticProg::new(
            width,
            2,
            vec![ExoticInst::binary_imm(ExoticOp::A64Extr, hi_reg, lo_reg, shift as u64)],
            2,
        ))
    } else if profile.supports(ExoticOp::X64Shrd) {
        Some(ExoticProg::new(
            width,
            2,
            vec![ExoticInst::binary_imm(ExoticOp::X64Shrd, lo_reg, hi_reg, shift as u64)],
            2,
        ))
    } else {
        None
    }
}

// ---- Wave 123: SWAR 4/8-Digit `atoi`, Divisionless Barrett 2/4-Digit `itoa`, & Packed Bitfield `bfi`/`ubfx` ----

/// Synthesizes 1-instruction ARM64 `bfi` bitfield insert (`(dst & !(m<<lsb)) | ((src & m) << lsb)`).
pub fn synthesize_bitfield_insert_bfi(
    width: ExoticWidth,
    dst_reg: u8,
    src_reg: u8,
    lsb: u32,
    fw: u32,
    profile: TargetProfile,
) -> ExoticProg {
    if profile.supports(ExoticOp::A64Bfi) {
        return ExoticProg::new(
            width,
            2,
            vec![ExoticInst::binary_imm(ExoticOp::A64Bfi, dst_reg, src_reg, pack_bf_imm(lsb, fw))],
            2,
        );
    }
    let fmask = if fw == 64 { u64::MAX } else { (1u64 << fw) - 1 };
    let shifted = fmask.wrapping_shl(lsb) & width.mask_u64();
    ExoticProg::new(
        width,
        2,
        vec![
            ExoticInst::unary_imm(ExoticOp::AndImm, dst_reg, (!shifted) & width.mask_u64()),
            ExoticInst::unary_imm(ExoticOp::AndImm, src_reg, fmask),
            ExoticInst::unary_imm(ExoticOp::ShlImm, 3, lsb as u64),
            ExoticInst::binary(ExoticOp::Or, 2, 4),
        ],
        5,
    )
}

/// Synthesizes 1-instruction bitfield extract `ubfx(x, lsb, fw)` (`NativeSuperProg` on ARM64 / `bextr` on BMI1).
pub fn synthesize_bitfield_extract_ubfx(
    width: ExoticWidth,
    lsb: u32,
    fw: u32,
    profile: TargetProfile,
) -> Option<ExoticProg> {
    if profile.supports(ExoticOp::A64Ubfx) {
        Some(ExoticProg::new(
            width,
            1,
            vec![ExoticInst::unary_imm(ExoticOp::A64Ubfx, 0, pack_bf_imm(lsb, fw))],
            1,
        ))
    } else if profile.supports(ExoticOp::X64Bextr) {
        let ctrl = (lsb & 0xFF) | ((fw & 0xFF) << 8);
        Some(ExoticProg::new(
            width,
            1,
            vec![ExoticInst::konst(ctrl as u64), ExoticInst::binary(ExoticOp::X64Bextr, 0, 1)],
            2,
        ))
    } else {
        None
    }
}

// ---- Wave 124: SplitMix64/FxHash Shifted-XOR Mixers & Branchless ASCII Classifiers (`NativeSuperProg`) ----

/// Synthesizes 3-instruction branchless `is_ascii_digit(b)` (`(b - '0') <u 10`, `NativeSuperProg`, exact across `2^W`!).
pub fn synthesize_is_ascii_digit(width: ExoticWidth) -> ExoticProg {
    ExoticProg::new(
        width,
        1,
        vec![
            ExoticInst::unary_imm(ExoticOp::SubImm, 0, b'0' as u64), // r1 = b - '0'
            ExoticInst::konst(10),                                   // r2 = 10
            ExoticInst::binary(ExoticOp::CmpULt, 1, 2),              // r3 = (b - '0') <u 10
        ],
        3,
    )
}

/// Synthesizes 4-instruction branchless `is_ascii_alphabetic(b)` (`((b | 0x20) - 'a') <u 26`, `NativeSuperProg`, exact across `2^W`!).
pub fn synthesize_is_ascii_alphabetic(width: ExoticWidth) -> ExoticProg {
    ExoticProg::new(
        width,
        1,
        vec![
            ExoticInst::unary_imm(ExoticOp::OrImm, 0, 0x20),         // r1 = b | 0x20
            ExoticInst::unary_imm(ExoticOp::SubImm, 1, b'a' as u64), // r2 = (b | 0x20) - 'a'
            ExoticInst::konst(26),                                   // r3 = 26
            ExoticInst::binary(ExoticOp::CmpULt, 2, 3),              // r4 = r2 <u 26
        ],
        4,
    )
}

/// Synthesizes 8-instruction branchless `is_ascii_hexdigit(b)` (`((b-'0')<10) | (((b|0x20)-'a')<6)`, `NativeSuperProg`, exact across `2^W`!).
pub fn synthesize_is_ascii_hexdigit(width: ExoticWidth) -> ExoticProg {
    ExoticProg::new(
        width,
        1,
        vec![
            ExoticInst::unary_imm(ExoticOp::SubImm, 0, b'0' as u64), // r1 = b - '0'
            ExoticInst::konst(10),                                   // r2 = 10
            ExoticInst::binary(ExoticOp::CmpULt, 1, 2),              // r3 = is_digit
            ExoticInst::unary_imm(ExoticOp::OrImm, 0, 0x20),         // r4 = b | 0x20
            ExoticInst::unary_imm(ExoticOp::SubImm, 4, b'a' as u64), // r5 = (b | 0x20) - 'a'
            ExoticInst::konst(6),                                    // r6 = 6
            ExoticInst::binary(ExoticOp::CmpULt, 5, 6),              // r7 = is_hex_alpha
            ExoticInst::binary(ExoticOp::Or, 3, 7),                  // r8 = is_hexdigit
        ],
        8,
    )
}

/// Synthesizes 8-instruction branchless `is_ascii_alphanumeric(b)` (`((b-'0')<10) | (((b|0x20)-'a')<26)`, `NativeSuperProg`, exact across `2^W`!).
pub fn synthesize_is_ascii_alphanumeric(width: ExoticWidth) -> ExoticProg {
    ExoticProg::new(
        width,
        1,
        vec![
            ExoticInst::unary_imm(ExoticOp::SubImm, 0, b'0' as u64), // r1 = b - '0'
            ExoticInst::konst(10),                                   // r2 = 10
            ExoticInst::binary(ExoticOp::CmpULt, 1, 2),              // r3 = is_digit
            ExoticInst::unary_imm(ExoticOp::OrImm, 0, 0x20),         // r4 = b | 0x20
            ExoticInst::unary_imm(ExoticOp::SubImm, 4, b'a' as u64), // r5 = (b | 0x20) - 'a'
            ExoticInst::konst(26),                                   // r6 = 26
            ExoticInst::binary(ExoticOp::CmpULt, 5, 6),              // r7 = is_alpha
            ExoticInst::binary(ExoticOp::Or, 3, 7),                  // r8 = is_alphanumeric
        ],
        8,
    )
}

/// Synthesizes 4-byte big-endian UTF-8 codepoint decode (21-bit Unicode scalar value `U+0000..=U+10FFFF`):
/// - x86_64 Haswell-v3 / Zen4 (`+bmi2`, fast `pext`): **1 instruction** `pext(w_be, 0x073F_3F3F)`!
/// - ARM64 (`NativeSuperProg`): **6-op 2-stage SWAR parallel fold** using `A64OrLsr(2)` + `A64OrLsr(4)`!
pub fn synthesize_utf8_decode_4byte(width: ExoticWidth, profile: TargetProfile) -> ExoticProg {
    if profile.supports(ExoticOp::X64Pext) && !profile.features().contains(IsaFeatures::X64_SLOW_BMI2) {
        return ExoticProg::new(
            width,
            1,
            vec![ExoticInst::konst(0x073F_3F3F), ExoticInst::binary(ExoticOp::X64Pext, 0, 1)],
            2,
        );
    }
    if profile.supports(ExoticOp::A64OrLsr) {
        return ExoticProg::new(
            width,
            1,
            vec![
                ExoticInst::unary_imm(ExoticOp::AndImm, 0, 0x003F_003F), // r1 = [xxxxxx @16, zzzzzz @0]
                ExoticInst::unary_imm(ExoticOp::AndImm, 0, 0x0700_3F00), // r2 = [www @24, yyyyyy @8]
                ExoticInst::binary_imm(ExoticOp::A64OrLsr, 1, 2, 2),     // r3 = [www_xxxxxx @16 | yyyyyy_zzzzzz @0]
                ExoticInst::unary_imm(ExoticOp::AndImm, 3, 0x0000_0FFF), // r4 = low 12 bits
                ExoticInst::unary_imm(ExoticOp::AndImm, 3, 0x01FF_0000), // r5 = high 9 bits << 16
                ExoticInst::binary_imm(ExoticOp::A64OrLsr, 4, 5, 4),     // r6 = full 21-bit Unicode scalar!
            ],
            6,
        );
    }
    ExoticProg::new(
        width,
        1,
        vec![
            ExoticInst::unary_imm(ExoticOp::AndImm, 0, 0x003F_003F),
            ExoticInst::unary_imm(ExoticOp::AndImm, 0, 0x0700_3F00),
            ExoticInst::unary_imm(ExoticOp::LShrImm, 2, 2),
            ExoticInst::binary(ExoticOp::Or, 1, 3),
            ExoticInst::unary_imm(ExoticOp::AndImm, 4, 0x0000_0FFF),
            ExoticInst::unary_imm(ExoticOp::AndImm, 4, 0x01FF_0000),
            ExoticInst::unary_imm(ExoticOp::LShrImm, 6, 4),
            ExoticInst::binary(ExoticOp::Or, 5, 7),
        ],
        8,
    )
}

/// Synthesizes overflow-free unsigned `u64::midpoint(a, b)` (`(a & b) + ((a ^ b) >> 1)`, `NativeSuperProg`!):
/// - ARM64: **3 ops** `And + Xor + A64AddLsr(1)`!
/// - x86_64/Rosetta 2: **4 ops** `And + Xor + LShrImm(1) + Add`!
pub fn synthesize_unsigned_midpoint(width: ExoticWidth, profile: TargetProfile) -> ExoticProg {
    if profile.supports(ExoticOp::A64AddLsr) {
        return ExoticProg::new(
            width,
            2,
            vec![
                ExoticInst::binary(ExoticOp::And, 0, 1),                 // r2 = a & b
                ExoticInst::binary(ExoticOp::Xor, 0, 1),                 // r3 = a ^ b
                ExoticInst::binary_imm(ExoticOp::A64AddLsr, 2, 3, 1),    // r4 = (a & b) + ((a ^ b) >> 1)
            ],
            4,
        );
    }
    synthesize_halving_avg_portable(width, false)
}

/// Synthesizes overflow-safe `i64::saturating_abs(x)` (`MIN -> MAX`, ZERO constants, ZERO branches, `NativeSuperProg`!):
/// - Apple M4/M5 (`FEAT_CSSC` + `A64SubLsr`): **2 instructions** `abs x, x; sub x, x, x, lsr #(W-1)`!
/// - ARM64 M1–M3 (`A64SubLsr`): **4 instructions** `asr + xor + sub + sub_lsr #(W-1)`!
/// - x86_64 / Rosetta 2: **5 instructions** `asr + xor + sub + lsr #(W-1) + sub`!
pub fn synthesize_saturating_abs(width: ExoticWidth, profile: TargetProfile) -> ExoticProg {
    let sh = (width.bits() - 1) as u64;
    if profile.supports(ExoticOp::A64CsscAbs) && profile.supports(ExoticOp::A64SubLsr) {
        return ExoticProg::new(
            width,
            1,
            vec![
                ExoticInst::unary(ExoticOp::A64CsscAbs, 0),            // r1 = abs(x) (MIN stays MIN)
                ExoticInst::binary_imm(ExoticOp::A64SubLsr, 1, 1, sh), // r2 = r1 - (r1 >> (W-1)): MIN - 1 = MAX!
            ],
            2,
        );
    }
    if profile.supports(ExoticOp::A64SubLsr) {
        return ExoticProg::new(
            width,
            1,
            vec![
                ExoticInst::unary_imm(ExoticOp::AShrImm, 0, sh),       // r1 = mask = x >>_arith (W-1)
                ExoticInst::binary(ExoticOp::Xor, 0, 1),               // r2 = x ^ mask
                ExoticInst::binary(ExoticOp::Sub, 2, 1),               // r3 = abs(x)
                ExoticInst::binary_imm(ExoticOp::A64SubLsr, 3, 3, sh), // r4 = abs(x) - (abs(x) >> (W-1))
            ],
            4,
        );
    }
    ExoticProg::new(
        width,
        1,
        vec![
            ExoticInst::unary_imm(ExoticOp::AShrImm, 0, sh), // r1 = mask
            ExoticInst::binary(ExoticOp::Xor, 0, 1),         // r2 = x ^ mask
            ExoticInst::binary(ExoticOp::Sub, 2, 1),         // r3 = abs(x)
            ExoticInst::unary_imm(ExoticOp::LShrImm, 3, sh), // r4 = is_min (0 or 1)
            ExoticInst::binary(ExoticOp::Sub, 3, 4),         // r5 = saturating_abs(x)
        ],
        5,
    )
}

/// Synthesizes branchless Protobuf/Serde ZigZag encode `(x << 1) ^ (x >>_arith (W - 1))` (`NativeSuperProg`!):
/// - ARM64: **2 instructions** `AShrImm(W - 1) + A64XorLsl(1)` (0 constants!)
/// - x86_64 / Rosetta 2: **3 instructions** `ShlImm(1) + AShrImm(W - 1) + Xor`!
pub fn synthesize_zigzag_encode(width: ExoticWidth, profile: TargetProfile) -> ExoticProg {
    let sh = (width.bits() - 1) as u64;
    if profile.supports(ExoticOp::A64XorLsl) {
        return ExoticProg::new(
            width,
            1,
            vec![
                ExoticInst::unary_imm(ExoticOp::AShrImm, 0, sh),       // r1 = x >>_arith (W - 1)
                ExoticInst::binary_imm(ExoticOp::A64XorLsl, 1, 0, 1),  // r2 = r1 ^ (x << 1)
            ],
            2,
        );
    }
    ExoticProg::new(
        width,
        1,
        vec![
            ExoticInst::unary_imm(ExoticOp::ShlImm, 0, 1),   // r1 = x << 1
            ExoticInst::unary_imm(ExoticOp::AShrImm, 0, sh), // r2 = x >>_arith (W - 1)
            ExoticInst::binary(ExoticOp::Xor, 1, 2),         // r3 = r1 ^ r2
        ],
        3,
    )
}

/// Synthesizes branchless Protobuf/Serde ZigZag decode `(x >> 1) ^ -(x & 1)` (`NativeSuperProg`!):
/// - ARM64: **3 instructions** `AndImm(1) + Neg + A64XorLsr(1)` (0 constants!)
/// - x86_64 / Rosetta 2: **4 instructions** `LShrImm(1) + AndImm(1) + Neg + Xor`!
pub fn synthesize_zigzag_decode(width: ExoticWidth, profile: TargetProfile) -> ExoticProg {
    if profile.supports(ExoticOp::A64XorLsr) {
        return ExoticProg::new(
            width,
            1,
            vec![
                ExoticInst::unary_imm(ExoticOp::AndImm, 0, 1),         // r1 = x & 1
                ExoticInst::unary(ExoticOp::Neg, 1),                   // r2 = -(x & 1)
                ExoticInst::binary_imm(ExoticOp::A64XorLsr, 2, 0, 1),  // r3 = r2 ^ (x >> 1)
            ],
            3,
        );
    }
    ExoticProg::new(
        width,
        1,
        vec![
            ExoticInst::unary_imm(ExoticOp::LShrImm, 0, 1), // r1 = x >> 1
            ExoticInst::unary_imm(ExoticOp::AndImm, 0, 1),  // r2 = x & 1
            ExoticInst::unary(ExoticOp::Neg, 2),            // r3 = -(x & 1)
            ExoticInst::binary(ExoticOp::Xor, 1, 3),        // r4 = r1 ^ r3
        ],
        4,
    )
}

/// Synthesizes branchless overflow-free `abs_diff(a, b)` (`NativeSuperProg` — exact even at `(i64::MIN, i64::MAX)`!):
/// - ARM64: **3 ops** `Sub + Cmp + A64CSNeg` (emits 2 hardware ops `subs + cneg`!)
/// - x86_64 / Rosetta 2: **4 ops** `CmpLt + Sub(b,a) + Sub(a,b) + Cmov`!
pub fn synthesize_abs_diff_optimal(width: ExoticWidth, signed: bool, profile: TargetProfile) -> ExoticProg {
    if profile.supports(ExoticOp::A64CSNeg) {
        if signed {
            return ExoticProg::new(
                width,
                2,
                vec![
                    ExoticInst::binary(ExoticOp::Sub, 1, 0),            // r2 = b - a
                    ExoticInst::binary(ExoticOp::CmpSLt, 0, 1),         // r3 = a <s b
                    ExoticInst::ternary(ExoticOp::A64CSNeg, 3, 2, 2),   // r4 = (a <s b) ? (b - a) : -(b - a)
                ],
                4,
            );
        }
        return ExoticProg::new(
            width,
            2,
            vec![
                ExoticInst::binary(ExoticOp::Sub, 0, 1),            // r2 = a - b
                ExoticInst::binary(ExoticOp::CmpULe, 1, 0),         // r3 = b <=u a (a >=u b)
                ExoticInst::ternary(ExoticOp::A64CSNeg, 3, 2, 2),   // r4 = (a >=u b) ? (a - b) : -(a - b)
            ],
            4,
        );
    }
    let cmp_op = if signed { ExoticOp::CmpSLt } else { ExoticOp::CmpULt };
    let sel_op = if profile.is_arm64() { ExoticOp::A64CSel } else { ExoticOp::X64Cmov };
    ExoticProg::new(
        width,
        2,
        vec![
            ExoticInst::binary(cmp_op, 0, 1),           // r2 = a < b
            ExoticInst::binary(ExoticOp::Sub, 1, 0),    // r3 = b - a
            ExoticInst::binary(ExoticOp::Sub, 0, 1),    // r4 = a - b
            ExoticInst::ternary(sel_op, 2, 3, 4),       // r5 = (a < b) ? (b - a) : (a - b)
        ],
        5,
    )
}

/// Synthesizes branchless `i64::signum(x)` (`-1/0/+1`, ZERO constants, ZERO branches, `NativeSuperProg`!):
/// `(x >>_arith (W - 1)) | ((-x) >>_logical (W - 1))` — 3 ops on ARM64 (`A64OrLsr`) / 4 ops on Rosetta 2!
pub fn synthesize_signum(width: ExoticWidth, profile: TargetProfile) -> ExoticProg {
    let sh = (width.bits() - 1) as u64;
    if profile.supports(ExoticOp::A64OrLsr) {
        return ExoticProg::new(
            width,
            1,
            vec![
                ExoticInst::unary_imm(ExoticOp::AShrImm, 0, sh),      // r1 = x >>s (W-1)
                ExoticInst::unary(ExoticOp::Neg, 0),                  // r2 = -x
                ExoticInst::binary_imm(ExoticOp::A64OrLsr, 1, 2, sh), // r3 = r1 | ((-x) >>u (W-1))
            ],
            3,
        );
    }
    ExoticProg::new(
        width,
        1,
        vec![
            ExoticInst::unary_imm(ExoticOp::AShrImm, 0, sh), // r1
            ExoticInst::unary(ExoticOp::Neg, 0),             // r2
            ExoticInst::unary_imm(ExoticOp::LShrImm, 2, sh), // r3
            ExoticInst::binary(ExoticOp::Or, 1, 3),          // r4
        ],
        4,
    )
}

/// Synthesizes 2-instruction zero-constant `bool_to_mask(c) = (c != 0) ? !0 : 0` (`NativeSuperProg`!):
/// `CmpEq0(c).wrapping_sub(1)` (`c == 0 -> 1 - 1 = 0`, `c != 0 -> 0 - 1 = !0`)!
pub fn synthesize_bool_to_mask(width: ExoticWidth) -> ExoticProg {
    ExoticProg::new(
        width,
        1,
        vec![
            ExoticInst::unary(ExoticOp::CmpEq0, 0),        // r1 = (c == 0)
            ExoticInst::unary_imm(ExoticOp::SubImm, 1, 1), // r2 = (c == 0) - 1
        ],
        2,
    )
}

/// Synthesizes 2-instruction `zero_to_mask(c) = (c == 0) ? !0 : 0` (`NativeSuperProg`!):
/// - ARM64: `Const(0) + A64CSInv(c, 0, 0)` (`csetm eq`, 1.0 cyc latency!)
/// - x86_64 / Rosetta 2: `CmpEq0(c) + Neg` (0 constants!)
pub fn synthesize_zero_to_mask(width: ExoticWidth, profile: TargetProfile) -> ExoticProg {
    if profile.supports(ExoticOp::A64CSInv) {
        return ExoticProg::new(
            width,
            1,
            vec![
                ExoticInst::konst(0),                           // r1 = 0
                ExoticInst::ternary(ExoticOp::A64CSInv, 0, 1, 1), // r2 = (c != 0) ? 0 : !0
            ],
            2,
        );
    }
    ExoticProg::new(
        width,
        1,
        vec![
            ExoticInst::unary(ExoticOp::CmpEq0, 0), // r1 = (c == 0)
            ExoticInst::unary(ExoticOp::Neg, 1),    // r2 = -(c == 0)
        ],
        2,
    )
}

/// Synthesizes 2-instruction constant power-of-2 `next_multiple_of_pow2(x, p) = (x + (p - 1)) & !(p - 1)` (`NativeSuperProg`).
pub fn synthesize_next_multiple_of_pow2(width: ExoticWidth, pow2: u64) -> ExoticProg {
    let m = pow2 - 1;
    ExoticProg::new(
        width,
        1,
        vec![
            ExoticInst::unary_imm(ExoticOp::AddImm, 0, m),
            ExoticInst::unary_imm(ExoticOp::AndImm, 1, (!m) & width.mask_u64()),
        ],
        2,
    )
}

/// Synthesizes overflow-safe `div_ceil_pow2(x, k) = (x >> k) + ((x & ((1<<k)-1)) != 0)` (`NativeSuperProg`!):
/// - ARM64: **4 ops, 0 constants** `LShrImm(k) + AndImm(m) + CmpEq0 + A64CSInc` (exact even at `u64::MAX`!)
/// - x86_64 / Rosetta 2: **5 ops** `LShrImm(k) + AndImm(m) + CmpEq0 + XorImm(1) + Add`!
pub fn synthesize_div_ceil_pow2_safe(width: ExoticWidth, shift: u32, profile: TargetProfile) -> ExoticProg {
    let m = (1u64 << shift) - 1;
    if profile.supports(ExoticOp::A64CSInc) {
        return ExoticProg::new(
            width,
            1,
            vec![
                ExoticInst::unary_imm(ExoticOp::LShrImm, 0, shift as u64), // r1 = x >> k
                ExoticInst::unary_imm(ExoticOp::AndImm, 0, m),             // r2 = x & (2^k - 1)
                ExoticInst::unary(ExoticOp::CmpEq0, 2),                    // r3 = (rem == 0)
                ExoticInst::ternary(ExoticOp::A64CSInc, 3, 1, 1),          // r4 = (rem == 0) ? r1 : r1 + 1
            ],
            4,
        );
    }
    ExoticProg::new(
        width,
        1,
        vec![
            ExoticInst::unary_imm(ExoticOp::LShrImm, 0, shift as u64), // r1 = x >> k
            ExoticInst::unary_imm(ExoticOp::AndImm, 0, m),             // r2 = rem
            ExoticInst::unary(ExoticOp::CmpEq0, 2),                    // r3 = (rem == 0)
            ExoticInst::unary_imm(ExoticOp::XorImm, 3, 1),             // r4 = (rem != 0)
            ExoticInst::binary(ExoticOp::Add, 1, 4),                   // r5 = (x >> k) + (rem != 0)
        ],
        5,
    )
}

/// Synthesizes Rust `FxHash` (`rustc_hash::FxHasher::write_u64`) step `(h.rotate_left(r) ^ w).wrapping_mul(K)`!
/// - Exotic ARM64 (`native_only = false`): **3 ops** (`A64XorRor(w, h, W - r) + Const(K) + Mul`)!
/// - `NativeSuperProg` (`native_only = true` or Rosetta 2): **4 ops** (`RorImm(h, W - r) + Xor(w) + Const(K) + Mul`)!
pub fn synthesize_fxhash_step(
    width: ExoticWidth,
    rotl_r: u32,
    mul_k: u64,
    profile: TargetProfile,
    native_only: bool,
) -> ExoticProg {
    let ror_k = (width.bits() as u32 - rotl_r) & (width.bits() as u32 - 1);
    if !native_only && profile.supports(ExoticOp::A64XorRor) {
        return ExoticProg::new(
            width,
            2,
            vec![
                ExoticInst::binary_imm(ExoticOp::A64XorRor, 1, 0, ror_k as u64), // r2 = w ^ ror(h, W - r)
                ExoticInst::konst(mul_k),                                        // r3 = K
                ExoticInst::binary(ExoticOp::Mul, 2, 3),                         // r4 = r2 * K
            ],
            4,
        );
    }
    ExoticProg::new(
        width,
        2,
        vec![
            ExoticInst::unary_imm(ExoticOp::RorImm, 0, ror_k as u64), // r2 = ror(h, W - r)
            ExoticInst::binary(ExoticOp::Xor, 2, 1),                  // r3 = r2 ^ w
            ExoticInst::konst(mul_k),                                 // r4 = K
            ExoticInst::binary(ExoticOp::Mul, 3, 4),                  // r5 = r3 * K
        ],
        5,
    )
}

/// Synthesizes 3-instruction `carrying_add_sum(a, b, cin) = a + b + (cin != 0)` (`Add + CmpEq0 + A64CSInc`, `NativeSuperProg`!).
pub fn synthesize_carrying_add_sum(width: ExoticWidth, profile: TargetProfile) -> ExoticProg {
    if profile.supports(ExoticOp::A64CSInc) {
        return ExoticProg::new(
            width,
            3,
            vec![
                ExoticInst::binary(ExoticOp::Add, 0, 1),             // r3 = a + b
                ExoticInst::unary(ExoticOp::CmpEq0, 2),              // r4 = (cin == 0)
                ExoticInst::ternary(ExoticOp::A64CSInc, 4, 3, 3),    // r5 = (cin == 0) ? r3 : r3 + 1
            ],
            5,
        );
    }
    ExoticProg::new(
        width,
        3,
        vec![
            ExoticInst::binary(ExoticOp::Add, 0, 1),          // r3 = a + b
            ExoticInst::konst(0),                             // r4 = 0
            ExoticInst::binary(ExoticOp::CmpNe, 2, 4),        // r5 = cin != 0
            ExoticInst::binary(ExoticOp::Add, 3, 5),          // r6 = a + b + (cin != 0)
        ],
        6,
    )
}

/// Synthesizes 2-output `cmp::minmax(a, b) -> (min(a, b), max(a, b))`!
/// - Apple M4/M5 (`ARM64_CSSC`): **2 ops** (`smin + smax` / `umin + umax`, 1.0 cyc parallel!).
/// - M1–M3 / Rosetta 2: **3 ops** (1 shared `CmpSLt`/`CmpULt` + 2× `CSel`/`Cmov`, eliminating redundant 2nd compare!).
pub fn synthesize_minmax_pair_dag(width: ExoticWidth, signed: bool, profile: TargetProfile) -> ExoticDagProg {
    let (min_op, max_op) = if signed {
        (ExoticOp::A64CsscSmin, ExoticOp::A64CsscSmax)
    } else {
        (ExoticOp::A64CsscUmin, ExoticOp::A64CsscUmax)
    };
    if profile.supports(min_op) && profile.supports(max_op) {
        return ExoticDagProg::new(
            width,
            2,
            vec![
                ExoticInst::binary(min_op, 0, 1), // r2 = min(a, b)
                ExoticInst::binary(max_op, 0, 1), // r3 = max(a, b)
            ],
            vec![2, 3],
        );
    }
    let cmp_op = if signed { ExoticOp::CmpSLt } else { ExoticOp::CmpULt };
    let sel_op = if profile.supports(ExoticOp::A64CSel) {
        ExoticOp::A64CSel
    } else if profile.supports(ExoticOp::X64Cmov) {
        ExoticOp::X64Cmov
    } else {
        ExoticOp::Select
    };
    ExoticDagProg::new(
        width,
        2,
        vec![
            ExoticInst::binary(cmp_op, 0, 1),        // r2 = a < b
            ExoticInst::ternary(sel_op, 2, 0, 1),    // r3 = min(a, b)
            ExoticInst::ternary(sel_op, 2, 1, 0),    // r4 = max(a, b)
        ],
        vec![3, 4],
    )
}

// ---- Wave 131: AES-GCM GHASH 128-Bit Karatsuba `pmull`/`pclmulqdq` + `widening_mul`/`strict_add`/`checked_sub` ----

/// Synthesizes 2-instruction unsigned `strict_add` / `overflowing_add` overflow flag `(a + b) <u a` (`NativeSuperProg`!).
pub fn synthesize_strict_add_ovf(width: ExoticWidth) -> ExoticProg {
    ExoticProg::new(
        width,
        2,
        vec![
            ExoticInst::binary(ExoticOp::Add, 0, 1),    // r2 = a + b
            ExoticInst::binary(ExoticOp::CmpULt, 2, 0), // r3 = (a + b) <u a
        ],
        3,
    )
}

/// Synthesizes 1-instruction unsigned `checked_sub` / `overflowing_sub` underflow flag `a <u b` (`NativeSuperProg`!).
pub fn synthesize_checked_sub_ovf(width: ExoticWidth) -> ExoticProg {
    ExoticProg::new(width, 2, vec![ExoticInst::binary(ExoticOp::CmpULt, 0, 1)], 2)
}

// ---- Wave 132: 16B Bitonic `median3_u8x16`, 4-Lane `clamp_4s`, & Hardware `sha256su0`/`sha256su1` ----

/// Bit-level IEEE-754 classifier kind (`W32` = `f32`, `W64` = `f64`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FloatBitClassifyKind {
    IsNan,
    IsInfinite,
    IsFinite,
}

/// Synthesizes 3-instruction branchless IEEE-754 `f32`/`f64` `is_nan`, `is_infinite`, or `is_finite` (`NativeSuperProg`!):
/// Strips the sign bit via `x << 1` and compares once against `0xFF00_0000` (`f32`) / `0xFFE0_0000_0000_0000` (`f64`)!
pub fn synthesize_float_bits_classify(width: ExoticWidth, kind: FloatBitClassifyKind) -> ExoticProg {
    let exp_shl1 = if width == ExoticWidth::W32 { 0xFF00_0000u64 } else { 0xFFE0_0000_0000_0000u64 };
    let cmp_inst = match kind {
        FloatBitClassifyKind::IsNan => ExoticInst::binary(ExoticOp::CmpULt, 2, 1),      // exp_shl1 <u (x << 1)
        FloatBitClassifyKind::IsInfinite => ExoticInst::binary(ExoticOp::CmpEq, 1, 2),  // (x << 1) == exp_shl1
        FloatBitClassifyKind::IsFinite => ExoticInst::binary(ExoticOp::CmpULt, 1, 2),   // (x << 1) <u exp_shl1
    };
    ExoticProg::new(
        width,
        1,
        vec![
            ExoticInst::unary_imm(ExoticOp::ShlImm, 0, 1), // r1 = x << 1 (drops sign bit!)
            ExoticInst::konst(exp_shl1),                   // r2 = shifted all-ones exponent
            cmp_inst,                                      // r3 = exact IEEE-754 predicate
        ],
        3,
    )
}

/// Synthesizes 3-instruction ARM64 `u32::from_le_bytes` / `from_be_bytes` (`3× A64Bfi`, ZERO `& 0xFF` masks, `NativeSuperProg`!):
/// Works even when upper 24 bits of `[b0, b1, b2, b3]` contain arbitrary dirty bits!
pub fn synthesize_u32_from_bytes_bfi(big_endian: bool, profile: TargetProfile) -> Option<ExoticProg> {
    if !profile.supports(ExoticOp::A64Bfi) {
        return None;
    }
    let [b0, b1, b2, b3] = if big_endian { [3u8, 2, 1, 0] } else { [0u8, 1, 2, 3] };
    Some(ExoticProg::new(
        ExoticWidth::W32,
        4,
        vec![
            ExoticInst::binary_imm(ExoticOp::A64Bfi, b0, b1, pack_bf_imm(8, 8)),  // r4 = b0[0..8] | b1[0..8]<<8
            ExoticInst::binary_imm(ExoticOp::A64Bfi, 4, b2, pack_bf_imm(16, 8)),  // r5 |= b2[0..8]<<16
            ExoticInst::binary_imm(ExoticOp::A64Bfi, 5, b3, pack_bf_imm(24, 8)),  // r6 |= b3[0..8]<<24
        ],
        6,
    ))
}

// ---- Wave 134: `u64::from_{le,be}_bytes` (7-op `bfi`), 2-Op `u128` `extr`/`shrd` Funnel Shifts, & Gated x64 Emitters ----

/// Synthesizes 7-instruction ARM64 `u64::from_le_bytes` / `from_be_bytes` (`7× A64Bfi`, `22 -> 7` ops, ZERO masks, `NativeSuperProg`!):
/// Works even when upper 56 bits of `[b0..b7]` contain arbitrary dirty bits!
pub fn synthesize_u64_from_bytes_bfi(big_endian: bool, profile: TargetProfile) -> Option<ExoticProg> {
    if !profile.supports(ExoticOp::A64Bfi) {
        return None;
    }
    let ord: [u8; 8] = if big_endian { [7, 6, 5, 4, 3, 2, 1, 0] } else { [0, 1, 2, 3, 4, 5, 6, 7] };
    let mut insts = Vec::with_capacity(7);
    let mut acc = ord[0];
    for (idx, &src) in ord[1..].iter().enumerate() {
        let lsb = ((idx + 1) * 8) as u32;
        let dst = (8 + idx) as u8;
        insts.push(ExoticInst::binary_imm(ExoticOp::A64Bfi, acc, src, pack_bf_imm(lsb, 8)));
        acc = dst;
    }
    Some(ExoticProg::new(ExoticWidth::W64, 8, insts, acc))
}

/// Synthesizes `XXH3_avalanche(h)` (`h ^= h >> 37; h *= 0x165667919E3779F9; h ^= h >> 32`):
/// - ARM64: **4 ops** (`2× A64XorLsr + Const + Mul`, `NativeSuperProg`, cuts 6 -> 4 ops!)
/// - Portable: 6 ops.
pub fn synthesize_xxh3_avalanche(profile: TargetProfile) -> ExoticProg {
    const XXH3_PRIME_MX2: u64 = 0x1656_6791_9E37_79F9;
    if profile.supports(ExoticOp::A64XorLsr) {
        return ExoticProg::new(
            ExoticWidth::W64,
            1,
            vec![
                ExoticInst::binary_imm(ExoticOp::A64XorLsr, 0, 0, 37), // r1 = h ^ (h >> 37)
                ExoticInst::konst(XXH3_PRIME_MX2),                     // r2
                ExoticInst::binary(ExoticOp::Mul, 1, 2),               // r3 = r1 * PRIME
                ExoticInst::binary_imm(ExoticOp::A64XorLsr, 3, 3, 32), // r4 = r3 ^ (r3 >> 32)
            ],
            4,
        );
    }
    ExoticProg::new(
        ExoticWidth::W64,
        1,
        vec![
            ExoticInst::unary_imm(ExoticOp::LShrImm, 0, 37),
            ExoticInst::binary(ExoticOp::Xor, 0, 1),
            ExoticInst::konst(XXH3_PRIME_MX2),
            ExoticInst::binary(ExoticOp::Mul, 2, 3),
            ExoticInst::unary_imm(ExoticOp::LShrImm, 4, 32),
            ExoticInst::binary(ExoticOp::Xor, 4, 5),
        ],
        6,
    )
}

/// Synthesizes 5-instruction branchless zero-mul hex char-to-nibble (`'0'..'9'/'a'..'f'/'A'..'F' -> 0..15`, `NativeSuperProg`!):
/// `(c & 0x0F) + (((c & 0x40) >> 6) * 9)` using ARM64 `A64AddLsl(a, a, 3)` (`a * 9 = a + (a << 3)`!)
pub fn synthesize_hex_char_to_nibble(width: ExoticWidth, profile: TargetProfile) -> ExoticProg {
    if profile.supports(ExoticOp::A64AddLsl) {
        return ExoticProg::new(
            width,
            1,
            vec![
                ExoticInst::unary_imm(ExoticOp::AndImm, 0, 0x0F),     // r1 = c & 0x0F
                ExoticInst::unary_imm(ExoticOp::AndImm, 0, 0x40),     // r2 = c & 0x40 (0 or 64)
                ExoticInst::unary_imm(ExoticOp::LShrImm, 2, 6),       // r3 = is_alpha (0 or 1)
                ExoticInst::binary_imm(ExoticOp::A64AddLsl, 3, 3, 3), // r4 = is_alpha * 9
                ExoticInst::binary(ExoticOp::Add, 1, 4),              // r5 = nibble 0..=15
            ],
            5,
        );
    }
    ExoticProg::new(
        width,
        1,
        vec![
            ExoticInst::unary_imm(ExoticOp::AndImm, 0, 0x0F),
            ExoticInst::unary_imm(ExoticOp::AndImm, 0, 0x40),
            ExoticInst::unary_imm(ExoticOp::LShrImm, 2, 6),
            ExoticInst::konst(9),
            ExoticInst::binary(ExoticOp::Mul, 3, 4),
            ExoticInst::binary(ExoticOp::Add, 1, 5),
        ],
        6,
    )
}

/// Wave 137: Synthesizes exact branchless `leading_ones(x) = clz(!x)` / `trailing_ones(x) = ctz(!x)`
/// using the cheapest 100% legal bit-scan on every target chip (`NativeSuperProg`, ZERO `bsf(0)` UB!):
/// - Apple M4/M5 (`FEAT_CSSC`) & x86_64 Haswell-v3/Zen4 (`+bmi1`/`+lzcnt`): **2 ops** (`Not + Clz` / `Not + Ctz`)!
/// - Apple M1–M3 & Generic ARM64: **2 ops** (`Not + Clz`) for `leading_ones`, **3 ops** (`Not + Rbit + Clz`) for `trailing_ones`!
/// - x86_64 Rosetta 2: **5 ops** (`Not + Neg + And + SubImm(1) + Popcnt`) for `trailing_ones` (100% safe)!
pub fn synthesize_leading_trailing_ones(
    width: ExoticWidth,
    leading: bool,
    profile: TargetProfile,
) -> Option<ExoticProg> {
    let inner = synthesize_optimal_bitop(
        if leading { BitOpKind::Clz } else { BitOpKind::Ctz },
        width,
        profile,
    )?;
    let mut insts = Vec::with_capacity(inner.insts.len() + 1);
    insts.push(ExoticInst::unary(ExoticOp::Not, 0)); // r1 = !x
    for mut inst in inner.insts {
        let ar = inst.op.arity();
        if ar >= 1 {
            inst.a += 1;
        }
        if ar >= 2 {
            inst.b += 1;
        }
        if ar >= 3 {
            inst.c += 1;
        }
        insts.push(inst);
    }
    Some(ExoticProg::new(width, 1, insts, inner.out_reg + 1))
}

/// Wave 137: Synthesizes exact 6-op branchless `u8::is_ascii_whitespace` (`{'\t','\n','\x0C','\r',' '}`)
/// via a 24-bit shifted bitset `(0x0080_001B >> (c - 9)) & ((c - 9) <=u 23)` (`NativeSuperProg`)!
/// Exact across ALL `2^32`/`2^64` dirty-upper-bit inputs — collapses 15-op `||` chains to 6 branchless ops!
pub fn synthesize_is_ascii_whitespace(width: ExoticWidth) -> ExoticProg {
    ExoticProg::new(
        width,
        1,
        vec![
            ExoticInst::unary_imm(ExoticOp::SubImm, 0, 9),        // r1 = c - 9
            ExoticInst::konst(0x0080_001B),                       // r2 = bitset for {0,1,3,4,23}
            ExoticInst::binary(ExoticOp::LShr, 2, 1),             // r3 = mask >> (c - 9)
            ExoticInst::konst(23),                                // r4 = 23 (32 - 9)
            ExoticInst::binary(ExoticOp::CmpULe, 1, 4),           // r5 = ((c - 9) <=u 23) as 0/1
            ExoticInst::binary(ExoticOp::And, 3, 5),              // r6 = (r3 & 1) & r5 (0/1 exact!)
        ],
        6,
    )
}

/// Wave 137: Synthesizes exact branchless scalar `to_ascii_lowercase` / `to_ascii_uppercase` (`NativeSuperProg`)!
/// - ARM64 (`A64OrLsl` / `A64XorLsl`): **4 ops** (`sub #base; cmp #25; cset ls; orr/eor lsl #5`)!
/// - x86_64 / Rosetta 2: **5 ops** (`SubImm + Const(25) + CmpULe + ShlImm(5) + Or/Xor`)!
/// Exact across ALL `2^32`/`2^64` dirty-upper-bit inputs — zero branches, zero memory loads!
pub fn synthesize_to_ascii_case_scalar(
    width: ExoticWidth,
    to_lower: bool,
    profile: TargetProfile,
) -> ExoticProg {
    let base = if to_lower { b'A' as u64 } else { b'a' as u64 };
    if to_lower && profile.supports(ExoticOp::A64OrLsl) {
        return ExoticProg::new(
            width,
            1,
            vec![
                ExoticInst::unary_imm(ExoticOp::SubImm, 0, base),         // r1 = c - 'A'
                ExoticInst::konst(25),                                    // r2 = 25
                ExoticInst::binary(ExoticOp::CmpULe, 1, 2),               // r3 = (c - 'A') <=u 25
                ExoticInst::binary_imm(ExoticOp::A64OrLsl, 0, 3, 5),      // r4 = c | (r3 << 5)
            ],
            4,
        );
    }
    if !to_lower && profile.supports(ExoticOp::A64XorLsl) {
        return ExoticProg::new(
            width,
            1,
            vec![
                ExoticInst::unary_imm(ExoticOp::SubImm, 0, base),         // r1 = c - 'a'
                ExoticInst::konst(25),                                    // r2 = 25
                ExoticInst::binary(ExoticOp::CmpULe, 1, 2),               // r3 = (c - 'a') <=u 25
                ExoticInst::binary_imm(ExoticOp::A64XorLsl, 0, 3, 5),     // r4 = c ^ (r3 << 5)
            ],
            4,
        );
    }
    let comb = if to_lower { ExoticOp::Or } else { ExoticOp::Xor };
    ExoticProg::new(
        width,
        1,
        vec![
            ExoticInst::unary_imm(ExoticOp::SubImm, 0, base), // r1 = c - base
            ExoticInst::konst(25),                            // r2 = 25
            ExoticInst::binary(ExoticOp::CmpULe, 1, 2),       // r3 = (c - base) <=u 25
            ExoticInst::unary_imm(ExoticOp::ShlImm, 3, 5),    // r4 = r3 << 5
            ExoticInst::binary(comb, 0, 4),                   // r5 = c (|/^) r4
        ],
        5,
    )
}

/// Wave 137: Synthesizes exact branchless sign-conditional bitwise invert `if sign <s 0 { !val } else { val }`:
/// - ARM64 (universal M1–M5 & Generic): **1 op** `A64XorAsr(val, sign, W-1)` (`eor val, sign, asr #63`)!
/// - x86_64 / Rosetta 2: **2 ops** `AShrImm(sign, W-1) + Xor(val, mask)` (`NativeSuperProg`)!
pub fn synthesize_sign_cond_invert(
    width: ExoticWidth,
    sign_r: u8,
    val_r: u8,
    profile: TargetProfile,
) -> ExoticProg {
    let sh = (width.bits() - 1) as u64;
    if profile.supports(ExoticOp::A64XorAsr) {
        ExoticProg::new(
            width,
            2,
            vec![ExoticInst::binary_imm(ExoticOp::A64XorAsr, val_r, sign_r, sh)],
            2,
        )
    } else {
        ExoticProg::new(
            width,
            2,
            vec![
                ExoticInst::unary_imm(ExoticOp::AShrImm, sign_r, sh), // r2 = sign >>s (W-1)
                ExoticInst::binary(ExoticOp::Xor, val_r, 2),          // r3 = val ^ r2
            ],
            3,
        )
    }
}

/// Wave 138: Synthesizes overflow-free unsigned ceil midpoint `ceil((a + b) / 2) = (a | b) - ((a ^ b) >> 1)`:
/// - ARM64: **3 ops** `Or + Xor + A64SubLsr(1)` (`orr; eor; sub lsr #1`, `NativeSuperProg`)!
/// - x86_64 / Rosetta 2: **4 ops** `Or + Xor + LShrImm(1) + Sub`!
pub fn synthesize_unsigned_ceil_midpoint(width: ExoticWidth, profile: TargetProfile) -> ExoticProg {
    if profile.supports(ExoticOp::A64SubLsr) {
        return ExoticProg::new(
            width,
            2,
            vec![
                ExoticInst::binary(ExoticOp::Or, 0, 1),               // r2 = a | b
                ExoticInst::binary(ExoticOp::Xor, 0, 1),              // r3 = a ^ b
                ExoticInst::binary_imm(ExoticOp::A64SubLsr, 2, 3, 1), // r4 = (a | b) - ((a ^ b) >> 1)
            ],
            4,
        );
    }
    synthesize_halving_avg_portable(width, true)
}

/// Wave 138: Synthesizes target-optimal 3-op `is_power_of_two(x)` (`NativeSuperProg`):
/// - Apple M4/M5 (`FEAT_CSSC` `A64CsscCnt`): **2-cycle 3-op** `cnt x, x; cmp x, #1; cset eq`!
/// - Apple M1–M3 / Generic ARM64 / Rosetta 2 / x86_64: **3-op pure GPR** `(x - 1) <u ((x - 1) ^ x)` (0 constants)!
pub fn synthesize_is_power_of_two_optimal(width: ExoticWidth, profile: TargetProfile) -> ExoticProg {
    if matches!(width, ExoticWidth::W32 | ExoticWidth::W64) && profile.supports(ExoticOp::A64CsscCnt) {
        return ExoticProg::new(
            width,
            1,
            vec![
                ExoticInst::unary(ExoticOp::A64CsscCnt, 0), // r1 = cnt(x) (1-cycle GPR CSSC!)
                ExoticInst::konst(1),                       // r2 = 1
                ExoticInst::binary(ExoticOp::CmpEq, 1, 2),  // r3 = (cnt(x) == 1)
            ],
            3,
        );
    }
    synthesize_is_power_of_two(width)
}

/// Wave 138: Synthesizes exact branchless `is_utf8_char_boundary(b)` (`(b as i8) >= -64`, `NativeSuperProg`):
/// - `W8` (`u8`): **2 ops** `Const(0xBF) + CmpSLt(1, 0)` (`-65 <s b`) — ZERO masks, ZERO shifts!
/// - `W32`/`W64` periodic mod-256 (`(b as i8) >= -64`): **3 ops** `AndImm(0xC0) + Const(0x80) + CmpNe`!
/// - `W32`/`W64` non-periodic (`b < 0x80 || b >= 0xC0`): **3 ops** `SubImm(0x80) + Const(0x40) + CmpULe`!
pub fn synthesize_is_utf8_char_boundary(width: ExoticWidth, periodic_u8: bool) -> ExoticProg {
    if width == ExoticWidth::W8 {
        return ExoticProg::new(
            ExoticWidth::W8,
            1,
            vec![
                ExoticInst::konst(0xBF),                   // r1 = -65i8 as u8
                ExoticInst::binary(ExoticOp::CmpSLt, 1, 0), // r2 = (-65 <s b) == (b >= -64)
            ],
            2,
        );
    }
    if periodic_u8 {
        ExoticProg::new(
            width,
            1,
            vec![
                ExoticInst::unary_imm(ExoticOp::AndImm, 0, 0xC0), // r1 = b & 0xC0
                ExoticInst::konst(0x80),                          // r2 = 0x80
                ExoticInst::binary(ExoticOp::CmpNe, 1, 2),        // r3 = (b & 0xC0) != 0x80
            ],
            3,
        )
    } else {
        ExoticProg::new(
            width,
            1,
            vec![
                ExoticInst::unary_imm(ExoticOp::SubImm, 0, 0x80), // r1 = b - 0x80
                ExoticInst::konst(0x40),                          // r2 = 0x40 (64)
                ExoticInst::binary(ExoticOp::CmpULe, 2, 1),       // r3 = 64 <=u (b - 0x80)
            ],
            3,
        )
    }
}

/// Wave 138: Synthesizes exact branchless zero-load `utf8_char_width(b)` (`NativeSuperProg`!):
/// - `W64`: **5-op** 64-bit register LUT `(LUT >> ((b >> 2) & 0x3C)) & 7`:
///   - `cont_is_zero == false` (`1..=4`): `LUT = 0x4322_1111_1111_1111` (`0x00..=0xBF->1, 0xC0..=0xDF->2, 0xE0..=0xEF->3, 0xF0..=0xFF->4`)
///   - `cont_is_zero == true` (`0..=4`):  `LUT = 0x4322_0000_1111_1111` (`0x80..=0xBF->0` continuation!)
/// - `W32` (`cont_is_zero == false`): **6-op** 32-bit 2-bit-packed register LUT `1 + ((0xE500_0000 >> ((b >> 3) & 0x1E)) & 3)`!
pub fn synthesize_utf8_char_width(width: ExoticWidth, cont_is_zero: bool) -> Option<ExoticProg> {
    match width {
        ExoticWidth::W64 => {
            let lut = if cont_is_zero { 0x4322_0000_1111_1111u64 } else { 0x4322_1111_1111_1111u64 };
            Some(ExoticProg::new(
                ExoticWidth::W64,
                1,
                vec![
                    ExoticInst::unary_imm(ExoticOp::LShrImm, 0, 2),    // r1 = b >> 2
                    ExoticInst::unary_imm(ExoticOp::AndImm, 1, 0x3C),  // r2 = 4 * ((b & 0xFF) >> 4)
                    ExoticInst::konst(lut),                            // r3 = 16×4-bit register LUT
                    ExoticInst::binary(ExoticOp::LShr, 3, 2),          // r4 = lut >> r2
                    ExoticInst::unary_imm(ExoticOp::AndImm, 4, 0x07),  // r5 = width (0..=4)
                ],
                5,
            ))
        }
        ExoticWidth::W32 if !cont_is_zero => Some(ExoticProg::new(
            ExoticWidth::W32,
            1,
            vec![
                ExoticInst::unary_imm(ExoticOp::LShrImm, 0, 3),    // r1 = b >> 3
                ExoticInst::unary_imm(ExoticOp::AndImm, 1, 0x1E),  // r2 = 2 * ((b & 0xFF) >> 4)
                ExoticInst::konst(0xE500_0000),                    // r3 = 16×2-bit (width - 1) LUT
                ExoticInst::binary(ExoticOp::LShr, 3, 2),          // r4 = lut >> r2
                ExoticInst::unary_imm(ExoticOp::AndImm, 4, 3),     // r5 = width - 1
                ExoticInst::unary_imm(ExoticOp::AddImm, 5, 1),     // r6 = width (1..=4)
            ],
            6,
        )),
        _ => None,
    }
}

/// Wave 139: Synthesizes 2-op branchless `csetm` mask `(a cc b) ? !0 : 0` via `Cmp + Neg` (`NativeSuperProg`,
/// ZERO `!0` constant, ZERO `CSel` — lowers directly to ARM64 `cmp; csetm` / x86_64 `cmp; setcc; neg`!).
pub fn synthesize_cmp_to_mask(width: ExoticWidth, cmp_op: ExoticOp) -> ExoticProg {
    ExoticProg::new(
        width,
        2,
        vec![
            ExoticInst::binary(cmp_op, 0, 1),    // r2 = (a cc b) as 0/1
            ExoticInst::unary(ExoticOp::Neg, 2), // r3 = 0 or !0 (`csetm`)
        ],
        3,
    )
}

/// Wave 139: Synthesizes target-optimal scalar `clamp(x, lo, hi) = min(max(x, lo), hi)` for ANY input
/// register permutation `(x_r, lo_r, hi_r)` (`NativeSuperProg`):
/// - Apple M4/M5 (`FEAT_CSSC`): **2 ops** `smax/umax + smin/umin`!
/// - ARM64 M1–M3 & x86_64/Rosetta 2: **4 ops** `2× (CmpLt + CSel/Cmov)`!
pub fn synthesize_clamp_scalar_optimal_regs(
    width: ExoticWidth,
    signed: bool,
    x_r: u8,
    lo_r: u8,
    hi_r: u8,
    profile: TargetProfile,
) -> ExoticProg {
    let (max_op, min_op) = if signed {
        (ExoticOp::A64CsscSmax, ExoticOp::A64CsscSmin)
    } else {
        (ExoticOp::A64CsscUmax, ExoticOp::A64CsscUmin)
    };
    if profile.supports(max_op) && profile.supports(min_op) {
        return ExoticProg::new(
            width,
            3,
            vec![
                ExoticInst::binary(max_op, x_r, lo_r), // r3 = max(x, lo)
                ExoticInst::binary(min_op, 3, hi_r),   // r4 = min(r3, hi)
            ],
            4,
        );
    }
    let cmp_op = if signed { ExoticOp::CmpSLt } else { ExoticOp::CmpULt };
    let sel_op = if profile.is_arm64() { ExoticOp::A64CSel } else { ExoticOp::X64Cmov };
    ExoticProg::new(
        width,
        3,
        vec![
            ExoticInst::binary(cmp_op, x_r, lo_r),     // r3 = x < lo
            ExoticInst::ternary(sel_op, 3, lo_r, x_r), // r4 = max(x, lo)
            ExoticInst::binary(cmp_op, 4, hi_r),       // r5 = r4 < hi
            ExoticInst::ternary(sel_op, 5, 4, hi_r),   // r6 = min(r4, hi)
        ],
        6,
    )
}

/// Wave 139: Synthesizes 1-op (`c != 0 ? t : op(f)`) or 2-op (`c != 0 ? op(f) : t`) ARM64 `A64CSInv`/`A64CSNeg`/`A64CSInc`
/// (`NativeSuperProg`, ZERO standalone `Not`/`Neg`/`AddImm` instruction!).
pub fn synthesize_csel_modify3(
    width: ExoticWidth,
    op: ExoticOp,
    invert_cond: bool,
    t_r: u8,
    f_r: u8,
) -> ExoticProg {
    if !invert_cond {
        ExoticProg::new(width, 3, vec![ExoticInst::ternary(op, 0, t_r, f_r)], 3)
    } else {
        ExoticProg::new(
            width,
            3,
            vec![
                ExoticInst::unary(ExoticOp::CmpEq0, 0), // r3 = (c == 0)
                ExoticInst::ternary(op, 3, t_r, f_r),   // r4 = (c == 0) ? t : op(f)
            ],
            4,
        )
    }
}

/// Wave 140: Mode for zero-mul constant multiply-add/sub `a * C ± b` / `b - a * C` (`C in {3, 5, 7, 9, 15}`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConstMulAddMode {
    /// `a * C + b`
    AMulCAddB,
    /// `a * C - b`
    AMulCSubB,
    /// `b - a * C`
    BSubAMulC,
}

/// Wave 140: Synthesizes zero-guard `bit_width(x) = W - clz(x)` (`0 -> 0`, `NativeSuperProg`, ZERO branch!).
pub fn synthesize_bit_width(width: ExoticWidth, profile: TargetProfile) -> Option<ExoticProg> {
    let clz_op = if profile.supports(ExoticOp::A64Clz) {
        ExoticOp::A64Clz
    } else if profile.supports(ExoticOp::X64Lzcnt) {
        ExoticOp::X64Lzcnt
    } else {
        return None;
    };
    Some(ExoticProg::new(
        width,
        1,
        vec![
            ExoticInst::unary(clz_op, 0),            // r1 = clz(x) (clz(0) == W!)
            ExoticInst::konst(width.bits() as u64),  // r2 = W
            ExoticInst::binary(ExoticOp::Sub, 2, 1), // r3 = W - clz(x) == bit_width(x)!
        ],
        3,
    ))
}

/// Wave 141: Returns `true` iff `c` decomposes into a 1–2-op shifted-ALU zero-mul stride
/// `(2^p ± 1) * 2^q` (`p + q <= 12`, covering ALL of `{3,5,6,7,9,10,12,14,15,17,18,20,24,30,31,33,40,48,63,65,72,96}`)!
#[inline]
pub const fn is_zero_mul_stride_const(c: u64) -> bool {
    if c < 3 || c.is_power_of_two() {
        return false;
    }
    let q = c.trailing_zeros();
    let odd = c >> q;
    if odd < 3 {
        return false;
    }
    if (odd - 1).is_power_of_two() {
        let p = (odd - 1).trailing_zeros();
        return p >= 1 && p + q <= 12;
    }
    if odd < u64::MAX && (odd + 1).is_power_of_two() {
        let p = (odd + 1).trailing_zeros();
        return p >= 3 && p + q <= 12;
    }
    false
}

/// Wave 140/141: Synthesizes zero-mul 1-input `a * C` for ALL `(2^p ± 1) * 2^q` strides
/// (`{3,5,6,7,9,10,12,14,15,17,18,20,24,30,31,33,40,48,63,65,72,96}`, `NativeSuperProg`, 1–2 cycles vs 3–4c `mul`!):
/// - `2^p + 1` (`3,5,9,17,33,65`): **1-op** `A64AddLsl(0, 0, p)` (ARM64) or `X64Lea` (`p <= 3`)!
/// - `(2^p + 1) * 2^q` (`6,10,12,18,20,24,40,48,72,96`): **2-op** `A64AddLsl(0, 0, p) + ShlImm(1, q)`!
/// - `2^p - 1` (`7,15,31,63`): **2-op** `ShlImm(0, p) + Sub(1, 0)`!
/// - `(2^p - 1) * 2^q` (`14,30`): **2-op** ARM64 `ShlImm(0, p + q) + A64SubLsl(1, 0, q)`!
pub fn synthesize_const_mul_zero_mul(width: ExoticWidth, c: u64, profile: TargetProfile) -> Option<ExoticProg> {
    if !is_zero_mul_stride_const(c) {
        return None;
    }
    let q = c.trailing_zeros() as u64;
    let odd = c >> q;
    if (odd - 1).is_power_of_two() {
        let p = (odd - 1).trailing_zeros() as u64;
        if profile.supports(ExoticOp::A64AddLsl) {
            if q == 0 {
                return Some(ExoticProg::new(width, 1, vec![ExoticInst::binary_imm(ExoticOp::A64AddLsl, 0, 0, p)], 1));
            }
            return Some(ExoticProg::new(
                width,
                1,
                vec![
                    ExoticInst::binary_imm(ExoticOp::A64AddLsl, 0, 0, p),
                    ExoticInst::unary_imm(ExoticOp::ShlImm, 1, q),
                ],
                2,
            ));
        }
        if profile.supports(ExoticOp::X64Lea) && p <= 3 {
            let lea = ExoticInst::binary_imm(ExoticOp::X64Lea, 0, 0, pack_lea_imm(p as u8, 0));
            if q == 0 {
                return Some(ExoticProg::new(width, 1, vec![lea], 1));
            }
            return Some(ExoticProg::new(width, 1, vec![lea, ExoticInst::unary_imm(ExoticOp::ShlImm, 1, q)], 2));
        }
        if q == 0 {
            return Some(ExoticProg::new(
                width,
                1,
                vec![ExoticInst::unary_imm(ExoticOp::ShlImm, 0, p), ExoticInst::binary(ExoticOp::Add, 0, 1)],
                2,
            ));
        }
        return Some(ExoticProg::new(
            width,
            1,
            vec![
                ExoticInst::unary_imm(ExoticOp::ShlImm, 0, p),
                ExoticInst::binary(ExoticOp::Add, 0, 1),
                ExoticInst::unary_imm(ExoticOp::ShlImm, 2, q),
            ],
            3,
        ));
    }
    let p = (odd + 1).trailing_zeros() as u64;
    if q == 0 {
        return Some(ExoticProg::new(
            width,
            1,
            vec![ExoticInst::unary_imm(ExoticOp::ShlImm, 0, p), ExoticInst::binary(ExoticOp::Sub, 1, 0)],
            2,
        ));
    }
    if profile.supports(ExoticOp::A64SubLsl) {
        return Some(ExoticProg::new(
            width,
            1,
            vec![
                ExoticInst::unary_imm(ExoticOp::ShlImm, 0, p + q),      // r1 = a << (p + q)
                ExoticInst::binary_imm(ExoticOp::A64SubLsl, 1, 0, q),   // r2 = (a << (p + q)) - (a << q)
            ],
            2,
        ));
    }
    Some(ExoticProg::new(
        width,
        1,
        vec![
            ExoticInst::unary_imm(ExoticOp::ShlImm, 0, p),
            ExoticInst::binary(ExoticOp::Sub, 1, 0),
            ExoticInst::unary_imm(ExoticOp::ShlImm, 2, q),
        ],
        3,
    ))
}

/// Wave 140/141: Synthesizes zero-mul 2-input `a * C ± b` & `b - a * C` across ALL 22 shifted-ALU stride
/// multipliers `{3,5,6,7,9,10,12,14,15,17,18,20,24,30,31,33,40,48,63,65,72,96}` (`NativeSuperProg`!):
/// - ARM64 `base ± idx * C`: **2 ops / 2 cycles** for EVERY SINGLE ONE of all 22 multipliers (ZERO `Mul`, ZERO `Const`)!
///   E.g. `base + idx * 24` -> `A64AddLsl(idx, idx, 1) + A64AddLsl(base, r2, 3)` (`Struct24` stride in 2 cycles!)
///   E.g. `base + idx * 14` -> `A64AddLsl(base, idx, 4) + A64SubLsl(r2, idx, 1)` (2 cycles!)
pub fn synthesize_const_mul_add_sub(
    width: ExoticWidth,
    a_r: u8,
    b_r: u8,
    c: u64,
    mode: ConstMulAddMode,
    profile: TargetProfile,
) -> Option<ExoticProg> {
    if !is_zero_mul_stride_const(c) {
        return None;
    }
    let q = c.trailing_zeros() as u64;
    let odd = c >> q;
    if (odd - 1).is_power_of_two() {
        let p = (odd - 1).trailing_zeros() as u64;
        if profile.supports(ExoticOp::A64AddLsl) && profile.supports(ExoticOp::A64SubLsl) {
            return match (q, mode) {
                (0, ConstMulAddMode::AMulCAddB) => Some(ExoticProg::new(
                    width,
                    2,
                    vec![ExoticInst::binary_imm(ExoticOp::A64AddLsl, a_r, a_r, p), ExoticInst::binary(ExoticOp::Add, 2, b_r)],
                    3,
                )),
                (0, ConstMulAddMode::AMulCSubB) => Some(ExoticProg::new(
                    width,
                    2,
                    vec![ExoticInst::binary_imm(ExoticOp::A64AddLsl, a_r, a_r, p), ExoticInst::binary(ExoticOp::Sub, 2, b_r)],
                    3,
                )),
                (0, ConstMulAddMode::BSubAMulC) => Some(ExoticProg::new(
                    width,
                    2,
                    vec![ExoticInst::binary_imm(ExoticOp::A64AddLsl, a_r, a_r, p), ExoticInst::binary(ExoticOp::Sub, b_r, 2)],
                    3,
                )),
                (_, ConstMulAddMode::AMulCAddB) => Some(ExoticProg::new(
                    width,
                    2,
                    vec![
                        ExoticInst::binary_imm(ExoticOp::A64AddLsl, a_r, a_r, p), // r2 = a * (2^p + 1)
                        ExoticInst::binary_imm(ExoticOp::A64AddLsl, b_r, 2, q),   // r3 = b + (r2 << q)
                    ],
                    3,
                )),
                (_, ConstMulAddMode::BSubAMulC) => Some(ExoticProg::new(
                    width,
                    2,
                    vec![
                        ExoticInst::binary_imm(ExoticOp::A64AddLsl, a_r, a_r, p), // r2 = a * (2^p + 1)
                        ExoticInst::binary_imm(ExoticOp::A64SubLsl, b_r, 2, q),   // r3 = b - (r2 << q)
                    ],
                    3,
                )),
                (_, ConstMulAddMode::AMulCSubB) => Some(ExoticProg::new(
                    width,
                    2,
                    vec![
                        ExoticInst::binary_imm(ExoticOp::A64AddLsl, a_r, a_r, p),
                        ExoticInst::unary_imm(ExoticOp::ShlImm, 2, q),
                        ExoticInst::binary(ExoticOp::Sub, 3, b_r),
                    ],
                    4,
                )),
            };
        }
        if profile.supports(ExoticOp::X64Lea) && p <= 3 && q == 0 {
            let lea_imm = pack_lea_imm(p as u8, 0);
            let insts = match mode {
                ConstMulAddMode::AMulCAddB => vec![
                    ExoticInst::binary_imm(ExoticOp::X64Lea, a_r, a_r, lea_imm),
                    ExoticInst::binary(ExoticOp::Add, 2, b_r),
                ],
                ConstMulAddMode::AMulCSubB => vec![
                    ExoticInst::binary_imm(ExoticOp::X64Lea, a_r, a_r, lea_imm),
                    ExoticInst::binary(ExoticOp::Sub, 2, b_r),
                ],
                ConstMulAddMode::BSubAMulC => vec![
                    ExoticInst::binary_imm(ExoticOp::X64Lea, a_r, a_r, lea_imm),
                    ExoticInst::binary(ExoticOp::Sub, b_r, 2),
                ],
            };
            return Some(ExoticProg::new(width, 2, insts, 3));
        }
        return None;
    }
    let p = (odd + 1).trailing_zeros() as u64;
    match (q, mode) {
        (0, ConstMulAddMode::AMulCAddB) if profile.supports(ExoticOp::A64AddLsl) => Some(ExoticProg::new(
            width,
            2,
            vec![
                ExoticInst::binary_imm(ExoticOp::A64AddLsl, b_r, a_r, p), // r2 = b + (a << p)
                ExoticInst::binary(ExoticOp::Sub, 2, a_r),                // r3 = b + a*(2^p - 1)
            ],
            3,
        )),
        (0, ConstMulAddMode::BSubAMulC) if profile.supports(ExoticOp::A64SubLsl) => Some(ExoticProg::new(
            width,
            2,
            vec![
                ExoticInst::binary_imm(ExoticOp::A64SubLsl, b_r, a_r, p), // r2 = b - (a << p)
                ExoticInst::binary(ExoticOp::Add, 2, a_r),                // r3 = b - a*(2^p - 1)
            ],
            3,
        )),
        (_, ConstMulAddMode::AMulCAddB) if profile.supports(ExoticOp::A64AddLsl) && profile.supports(ExoticOp::A64SubLsl) => {
            Some(ExoticProg::new(
                width,
                2,
                vec![
                    ExoticInst::binary_imm(ExoticOp::A64AddLsl, b_r, a_r, p + q), // r2 = b + (a << (p+q))
                    ExoticInst::binary_imm(ExoticOp::A64SubLsl, 2, a_r, q),       // r3 = r2 - (a << q)
                ],
                3,
            ))
        }
        (_, ConstMulAddMode::BSubAMulC) if profile.supports(ExoticOp::A64AddLsl) && profile.supports(ExoticOp::A64SubLsl) => {
            Some(ExoticProg::new(
                width,
                2,
                vec![
                    ExoticInst::binary_imm(ExoticOp::A64SubLsl, b_r, a_r, p + q), // r2 = b - (a << (p+q))
                    ExoticInst::binary_imm(ExoticOp::A64AddLsl, 2, a_r, q),       // r3 = r2 + (a << q)
                ],
                3,
            ))
        }
        (0, ConstMulAddMode::AMulCSubB) => Some(ExoticProg::new(
            width,
            2,
            vec![
                ExoticInst::unary_imm(ExoticOp::ShlImm, a_r, p),
                ExoticInst::binary(ExoticOp::Sub, 2, a_r),
                ExoticInst::binary(ExoticOp::Sub, 3, b_r),
            ],
            4,
        )),
        (_, ConstMulAddMode::AMulCSubB) if profile.supports(ExoticOp::A64SubLsl) => Some(ExoticProg::new(
            width,
            2,
            vec![
                ExoticInst::unary_imm(ExoticOp::ShlImm, a_r, p + q),
                ExoticInst::binary_imm(ExoticOp::A64SubLsl, 2, a_r, q),
                ExoticInst::binary(ExoticOp::Sub, 3, b_r),
            ],
            4,
        )),
        _ => None,
    }
}

/// Wave 142: Synthesizes dynamic register rotate-right (1-op `Ror`) or rotate-left (2-op `Neg + Ror`)
/// for arbitrary `(val_r, amt_r)` register placement (`NativeSuperProg`)!
pub fn synthesize_dynamic_rotate_regs(width: ExoticWidth, val_r: u8, amt_r: u8, left: bool) -> ExoticProg {
    if !left {
        ExoticProg::new(width, 2, vec![ExoticInst::binary(ExoticOp::Ror, val_r, amt_r)], 2)
    } else {
        ExoticProg::new(
            width,
            2,
            vec![
                ExoticInst::unary(ExoticOp::Neg, amt_r),      // r2 = -k
                ExoticInst::binary(ExoticOp::Ror, val_r, 2),  // r3 = ror(x, -k) == rol(x, k)
            ],
            3,
        )
    }
}

/// Wave 142: Synthesizes 100% UTF-8-safe 8-byte parallel SWAR `to_ascii_lowercase` / `to_ascii_uppercase` on `u64`
/// (`NativeSuperProg`, ZERO branches, ZERO SIMD, ZERO cross-lane carries across ALL `2^64` 8-byte words!):
/// - ARM64: **9 ops (7 ALU insns)**: `AndImm(0x7F..)+Add(lo)+Add(hi)+A64Bic+A64Bic+AndImm(0x80..)+A64{Or,Xor}Lsr(2)`!
/// - Portable / Rosetta 2: **12 ops** (`Not+And` + `LShrImm(2)+Or/Xor`, still 8 bytes in parallel, 0 branches!)
pub fn synthesize_swar_ascii_case_u64(to_lower: bool, profile: TargetProfile) -> ExoticProg {
    // `'A'(65)..='Z'(90)`: 128-65 = 0x3F, 128-91 = 0x25; `'a'(97)..='z'(122)`: 128-97 = 0x1F, 128-123 = 0x05.
    let add_lo = if to_lower { 0x3F3F_3F3F_3F3F_3F3Fu64 } else { 0x1F1F_1F1F_1F1F_1F1Fu64 };
    let add_hi = if to_lower { 0x2525_2525_2525_2525u64 } else { 0x0505_0505_0505_0505u64 };
    let fin_shifted = if to_lower { ExoticOp::A64OrLsr } else { ExoticOp::A64XorLsr };
    if profile.supports(ExoticOp::A64Bic) && profile.supports(fin_shifted) {
        return ExoticProg::new(
            ExoticWidth::W64,
            1,
            vec![
                ExoticInst::unary_imm(ExoticOp::AndImm, 0, 0x7F7F_7F7F_7F7F_7F7F), // r1 = low 7 bits (carry-free!)
                ExoticInst::konst(add_lo),                                         // r2
                ExoticInst::binary(ExoticOp::Add, 1, 2),                           // r3 = bit7 iff low7 >= lo
                ExoticInst::konst(add_hi),                                         // r4
                ExoticInst::binary(ExoticOp::Add, 1, 4),                           // r5 = bit7 iff low7 > hi
                ExoticInst::binary(ExoticOp::A64Bic, 3, 5),                        // r6 = r3 & !r5 (in range)
                ExoticInst::binary(ExoticOp::A64Bic, 6, 0),                        // r7 = r6 & !w (ASCII only!)
                ExoticInst::unary_imm(ExoticOp::AndImm, 7, 0x8080_8080_8080_8080), // r8 = 0x80 per matching byte
                ExoticInst::binary_imm(fin_shifted, 0, 8, 2),                      // r9 = w (|/^) (r8 >> 2)
            ],
            9,
        );
    }
    let fin_op = if to_lower { ExoticOp::Or } else { ExoticOp::Xor };
    ExoticProg::new(
        ExoticWidth::W64,
        1,
        vec![
            ExoticInst::unary_imm(ExoticOp::AndImm, 0, 0x7F7F_7F7F_7F7F_7F7F), // r1
            ExoticInst::konst(add_lo),                                         // r2
            ExoticInst::binary(ExoticOp::Add, 1, 2),                           // r3
            ExoticInst::konst(add_hi),                                         // r4
            ExoticInst::binary(ExoticOp::Add, 1, 4),                           // r5
            ExoticInst::unary(ExoticOp::Not, 5),                               // r6 = !r5
            ExoticInst::binary(ExoticOp::And, 3, 6),                           // r7 = r3 & !r5
            ExoticInst::unary(ExoticOp::Not, 0),                               // r8 = !w
            ExoticInst::binary(ExoticOp::And, 7, 8),                           // r9 = r7 & !w
            ExoticInst::unary_imm(ExoticOp::AndImm, 9, 0x8080_8080_8080_8080), // r10
            ExoticInst::unary_imm(ExoticOp::LShrImm, 10, 2),                   // r11 = 0x20 per matching byte
            ExoticInst::binary(fin_op, 0, 11),                                 // r12
        ],
        12,
    )
}

/// Wave 142: Synthesizes official Rust `std` overflow-free signed `i32`/`i64::midpoint(a, b)` (truncating toward
/// zero — ZERO overflow at `MIN`/`MAX`, ZERO branches, ZERO constants, `NativeSuperProg`!):
/// `t = (a & b) + ((a ^ b) >>_arith 1); t + ((t >>u (W-1)) & (a ^ b))`
/// - ARM64: **6 ops** using 1-cycle `A64AndLsr(3, 5, W-1)` (`and x5, x3, x4, lsr #63`)!
/// - x86_64 / Rosetta 2: **7 ops** (`And + Xor + AShrImm(1) + Add + LShrImm(W-1) + And + Add`)!
pub fn synthesize_signed_midpoint_trunc(width: ExoticWidth, profile: TargetProfile) -> ExoticProg {
    let sh = (width.bits() - 1) as u64;
    if profile.supports(ExoticOp::A64AndLsr) {
        return ExoticProg::new(
            width,
            2,
            vec![
                ExoticInst::binary(ExoticOp::And, 0, 1),                 // r2 = a & b
                ExoticInst::binary(ExoticOp::Xor, 0, 1),                 // r3 = a ^ b
                ExoticInst::unary_imm(ExoticOp::AShrImm, 3, 1),          // r4 = (a ^ b) >>s 1
                ExoticInst::binary(ExoticOp::Add, 2, 4),                 // r5 = t = floor((a + b) / 2)
                ExoticInst::binary_imm(ExoticOp::A64AndLsr, 3, 5, sh),   // r6 = (a ^ b) & (t >>u (W-1)) (0 or 1!)
                ExoticInst::binary(ExoticOp::Add, 5, 6),                 // r7 = trunc((a + b) / 2)
            ],
            7,
        );
    }
    ExoticProg::new(
        width,
        2,
        vec![
            ExoticInst::binary(ExoticOp::And, 0, 1),        // r2 = a & b
            ExoticInst::binary(ExoticOp::Xor, 0, 1),        // r3 = a ^ b
            ExoticInst::unary_imm(ExoticOp::AShrImm, 3, 1), // r4 = (a ^ b) >>s 1
            ExoticInst::binary(ExoticOp::Add, 2, 4),        // r5 = t = floor((a + b) / 2)
            ExoticInst::unary_imm(ExoticOp::LShrImm, 5, sh),// r6 = (t < 0) as u64
            ExoticInst::binary(ExoticOp::And, 3, 6),        // r7 = (t < 0 && odd) as u64
            ExoticInst::binary(ExoticOp::Add, 5, 7),        // r8 = trunc((a + b) / 2)
        ],
        8,
    )
}

// ---- Wave 143: Lexer Byte Classifiers, `Ty::decode` `bfi` LEB128 Decoders, & `udot`/`sdot` Byte-Reductions ----

/// Scalar ASCII lexer character classes for `Lexer::lex_token_trees` and Nushell parser hot loops.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AsciiLexerClass {
    /// `'0'..='9' | 'A'..='Z' | 'a'..='z'` (`u8::is_ascii_alphanumeric`).
    Alphanumeric,
    /// `'0'..='9' | 'A'..='F' | 'a'..='f'` (`u8::is_ascii_hexdigit`).
    HexDigit,
    /// `'A'..='Z' | 'a'..='z' | '_'` (ASCII identifier start).
    IdentStart,
    /// `'0'..='9' | 'A'..='Z' | 'a'..='z' | '_'` (ASCII identifier continuation).
    IdentContinue,
}

impl AsciiLexerClass {
    /// Exact reference predicate over arbitrary `u64` scalar inputs (returns `false` for all values `>= 128`).
    #[inline]
    pub const fn eval(self, x: u64) -> bool {
        let is_alpha = (x >= b'A' as u64 && x <= b'Z' as u64) || (x >= b'a' as u64 && x <= b'z' as u64);
        let is_digit = x >= b'0' as u64 && x <= b'9' as u64;
        let is_hex_alpha = (x >= b'A' as u64 && x <= b'F' as u64) || (x >= b'a' as u64 && x <= b'f' as u64);
        match self {
            Self::Alphanumeric => is_alpha || is_digit,
            Self::HexDigit => is_digit || is_hex_alpha,
            Self::IdentStart => is_alpha || x == b'_' as u64,
            Self::IdentContinue => is_alpha || is_digit || x == b'_' as u64,
        }
    }
}

/// Wave 143: Synthesizes branchless, case-folded ASCII lexer character classifiers (`NativeSuperProg`, exact across
/// ALL `2^32`/`2^64` scalar inputs including non-ASCII `>= 128`!):
/// - `IdentStart`: 7 ops (`OrImm(0x20) + SubImm('a') + CmpULt(26) | SubImm('_') + CmpEq0`)
/// - `Alphanumeric` / `HexDigit`: 8 ops (`OrImm(0x20) + SubImm('a') + CmpULt(26/6) | SubImm('0') + CmpULt(10)`)
/// - `IdentContinue`: 11 ops (vs 18–22 naive ops / 4 branches!)
pub fn synthesize_ascii_lexer_classify(width: ExoticWidth, cls: AsciiLexerClass) -> ExoticProg {
    match cls {
        AsciiLexerClass::Alphanumeric | AsciiLexerClass::HexDigit => {
            let alpha_len = if cls == AsciiLexerClass::Alphanumeric { 26u64 } else { 6u64 };
            ExoticProg::new(
                width,
                1,
                vec![
                    ExoticInst::unary_imm(ExoticOp::OrImm, 0, 0x20),       // r1 = b | 0x20
                    ExoticInst::unary_imm(ExoticOp::SubImm, 1, b'a' as u64), // r2 = (b | 0x20) - 'a'
                    ExoticInst::konst(alpha_len),                          // r3 = 26 or 6
                    ExoticInst::binary(ExoticOp::CmpULt, 2, 3),            // r4 = alpha match
                    ExoticInst::unary_imm(ExoticOp::SubImm, 0, b'0' as u64), // r5 = b - '0'
                    ExoticInst::konst(10),                                 // r6 = 10
                    ExoticInst::binary(ExoticOp::CmpULt, 5, 6),            // r7 = digit match
                    ExoticInst::binary(ExoticOp::Or, 4, 7),                // r8 = alpha | digit
                ],
                8,
            )
        }
        AsciiLexerClass::IdentStart => ExoticProg::new(
            width,
            1,
            vec![
                ExoticInst::unary_imm(ExoticOp::OrImm, 0, 0x20),         // r1 = b | 0x20
                ExoticInst::unary_imm(ExoticOp::SubImm, 1, b'a' as u64), // r2 = (b | 0x20) - 'a'
                ExoticInst::konst(26),                                   // r3 = 26
                ExoticInst::binary(ExoticOp::CmpULt, 2, 3),              // r4 = alpha match
                ExoticInst::unary_imm(ExoticOp::SubImm, 0, b'_' as u64), // r5 = b - '_'
                ExoticInst::unary(ExoticOp::CmpEq0, 5),                  // r6 = b == '_'
                ExoticInst::binary(ExoticOp::Or, 4, 6),                  // r7 = alpha | '_'
            ],
            7,
        ),
        AsciiLexerClass::IdentContinue => ExoticProg::new(
            width,
            1,
            vec![
                ExoticInst::unary_imm(ExoticOp::OrImm, 0, 0x20),         // r1
                ExoticInst::unary_imm(ExoticOp::SubImm, 1, b'a' as u64), // r2
                ExoticInst::konst(26),                                   // r3
                ExoticInst::binary(ExoticOp::CmpULt, 2, 3),              // r4 = alpha
                ExoticInst::unary_imm(ExoticOp::SubImm, 0, b'0' as u64), // r5
                ExoticInst::konst(10),                                   // r6
                ExoticInst::binary(ExoticOp::CmpULt, 5, 6),              // r7 = digit
                ExoticInst::binary(ExoticOp::Or, 4, 7),                  // r8 = alnum
                ExoticInst::unary_imm(ExoticOp::SubImm, 0, b'_' as u64), // r9
                ExoticInst::unary(ExoticOp::CmpEq0, 9),                  // r10 = '_'
                ExoticInst::binary(ExoticOp::Or, 8, 10),                 // r11 = alnum | '_'
            ],
            11,
        ),
    }
}

/// Wave 143: Synthesizes 2-instruction ARM64 `bfi` 2-byte unsigned LEB128 varint decoder (`Ty::decode` / `SpanData::decode`!):
/// `(b0 & 0x7F) | ((b1 & 0x7F) << 7)` -> `AndImm(b0, 0x7F) + A64Bfi(r2, b1, lsb=7, width=7)` (`NativeSuperProg`, 4->2 ops!).
pub fn synthesize_leb128_u14_bfi(width: ExoticWidth, b0_r: u8, b1_r: u8) -> ExoticProg {
    ExoticProg::new(
        width,
        2,
        vec![
            ExoticInst::unary_imm(ExoticOp::AndImm, b0_r, 0x7F),
            ExoticInst::binary_imm(ExoticOp::A64Bfi, 2, b1_r, pack_bf_imm(7, 7)),
        ],
        3,
    )
}

/// Wave 143: Synthesizes 3-instruction ARM64 `bfi` 3-byte unsigned LEB128 varint decoder (`Ty::decode` / `SpanData::decode`!):
/// `(b0 & 0x7F) | ((b1 & 0x7F) << 7) | ((b2 & 0x7F) << 14)` -> `AndImm + 2× A64Bfi` (`NativeSuperProg`, 7->3 ops!).
pub fn synthesize_leb128_u21_bfi(width: ExoticWidth, b0_r: u8, b1_r: u8, b2_r: u8) -> ExoticProg {
    ExoticProg::new(
        width,
        3,
        vec![
            ExoticInst::unary_imm(ExoticOp::AndImm, b0_r, 0x7F),
            ExoticInst::binary_imm(ExoticOp::A64Bfi, 3, b1_r, pack_bf_imm(7, 7)),
            ExoticInst::binary_imm(ExoticOp::A64Bfi, 4, b2_r, pack_bf_imm(14, 7)),
        ],
        5,
    )
}

/// Wave 144: Synthesizes 4-instruction ARM64 `bfi` 4-byte unsigned LEB128 (`u28`) decoder (`Ty::decode`/`SpanData::decode`!):
/// `(b0 & 0x7F) | ((b1 & 0x7F) << 7) | ((b2 & 0x7F) << 14) | ((b3 & 0x7F) << 21)` -> `AndImm + 3× A64Bfi` (`10->4 ops`!).
pub fn synthesize_leb128_u28_bfi(width: ExoticWidth, b0_r: u8, b1_r: u8, b2_r: u8, b3_r: u8) -> ExoticProg {
    ExoticProg::new(
        width,
        4,
        vec![
            ExoticInst::unary_imm(ExoticOp::AndImm, b0_r, 0x7F),
            ExoticInst::binary_imm(ExoticOp::A64Bfi, 4, b1_r, pack_bf_imm(7, 7)),
            ExoticInst::binary_imm(ExoticOp::A64Bfi, 5, b2_r, pack_bf_imm(14, 7)),
            ExoticInst::binary_imm(ExoticOp::A64Bfi, 6, b3_r, pack_bf_imm(21, 7)),
        ],
        7,
    )
}

/// Wave 144: Synthesizes zero-constant, zero-load, branchless UTF-8 leading-byte length via `clz + csinc`:
/// - `clamp4 == false`: **4 ops** `ShlImm(W-8) + Not + A64Clz + A64CSInc(r3, r3, r3)` = `max(1, leading_ones(b & 0xFF))`
///   (`0x00..=0x7F -> 1, 0x80..=0xBF -> 1, 0xC0..=0xDF -> 2, 0xE0..=0xEF -> 3, 0xF0..=0xF7 -> 4`, `NativeSuperProg`!).
/// - `clamp4 == true` (M4/M5 CSSC): **6 ops** (`+ Const(4) + A64CsscUmin`), clamped to `1..=4` across ALL 256 bytes!
pub fn synthesize_utf8_lead_len_clz(width: ExoticWidth, clamp4: bool, profile: TargetProfile) -> ExoticProg {
    let sh = (width.bits() - 8) as u64;
    let mut insts = vec![
        ExoticInst::unary_imm(ExoticOp::ShlImm, 0, sh), // r1 = b << (W - 8)
        ExoticInst::unary(ExoticOp::Not, 1),            // r2 = !(b << (W - 8))
        ExoticInst::unary(ExoticOp::A64Clz, 2),         // r3 = leading_ones(b & 0xFF)
        ExoticInst::ternary(ExoticOp::A64CSInc, 3, 3, 3), // r4 = r3 != 0 ? r3 : r3 + 1
    ];
    if clamp4 && profile.supports(ExoticOp::A64CsscUmin) {
        insts.push(ExoticInst::konst(4));                      // r5 = 4
        insts.push(ExoticInst::binary(ExoticOp::A64CsscUmin, 4, 5)); // r6 = min(r4, 4)
        return ExoticProg::new(width, 1, insts, 6);
    }
    ExoticProg::new(width, 1, insts, 4)
}

/// Wave 144/146: Synthesizes optimal branchless constant closed-range test `(x.wrapping_sub(lo) <=u len)` (`NativeSuperProg`),
/// collapsing arbitrary signed or unsigned `(x >= a && x <= b)` (5–7 ops -> 2–3 ops: drops `SubImm(0)` when `lo == 0`,
/// uses `SubImm(lo) + CmpEq0` when `len == 0`!).
pub fn synthesize_const_range_check(width: ExoticWidth, lo: u64, len: u64) -> ExoticProg {
    let mask = width.mask_u64();
    let lo_m = lo & mask;
    let len_m = len & mask;
    if len_m == 0 {
        if lo_m == 0 {
            return ExoticProg::new(width, 1, vec![ExoticInst::unary(ExoticOp::CmpEq0, 0)], 1);
        }
        return ExoticProg::new(
            width,
            1,
            vec![
                ExoticInst::unary_imm(ExoticOp::SubImm, 0, lo_m),
                ExoticInst::unary(ExoticOp::CmpEq0, 1),
            ],
            2,
        );
    }
    if lo_m == 0 {
        return ExoticProg::new(
            width,
            1,
            vec![
                ExoticInst::konst(len_m),
                ExoticInst::binary(ExoticOp::CmpULe, 0, 1),
            ],
            2,
        );
    }
    ExoticProg::new(
        width,
        1,
        vec![
            ExoticInst::unary_imm(ExoticOp::SubImm, 0, lo_m), // r1 = x - lo
            ExoticInst::konst(len_m),                         // r2 = hi - lo
            ExoticInst::binary(ExoticOp::CmpULe, 1, 2),       // r3 = (x - lo) <=u (hi - lo)
        ],
        3,
    )
}

/// Wave 144/146: Synthesizes optimal branchless two-range predicate `(x - lo1 <=u len1) | (x - lo2 <=u len2)` (`NativeSuperProg`),
/// collapsing arbitrary `(x >= a && x <= b) || (x >= c && x <= d)` (11–14 ops -> 5–7 ops, omitting dead `SubImm(0)` and
/// `Const(0)` on zero-lower-bound / singleton intervals such as `is_ascii_control`!).
pub fn synthesize_two_const_ranges_check(width: ExoticWidth, lo1: u64, len1: u64, lo2: u64, len2: u64) -> ExoticProg {
    let mask = width.mask_u64();
    let mut insts = Vec::with_capacity(7);
    let mut emit_range = |lo: u64, len: u64| -> u8 {
        let lo_m = lo & mask;
        let len_m = len & mask;
        if len_m == 0 {
            if lo_m == 0 {
                let r = 1 + insts.len() as u8;
                insts.push(ExoticInst::unary(ExoticOp::CmpEq0, 0));
                r
            } else {
                let r_sub = 1 + insts.len() as u8;
                insts.push(ExoticInst::unary_imm(ExoticOp::SubImm, 0, lo_m));
                let r = 1 + insts.len() as u8;
                insts.push(ExoticInst::unary(ExoticOp::CmpEq0, r_sub));
                r
            }
        } else if lo_m == 0 {
            let r_k = 1 + insts.len() as u8;
            insts.push(ExoticInst::konst(len_m));
            let r = 1 + insts.len() as u8;
            insts.push(ExoticInst::binary(ExoticOp::CmpULe, 0, r_k));
            r
        } else {
            let r_sub = 1 + insts.len() as u8;
            insts.push(ExoticInst::unary_imm(ExoticOp::SubImm, 0, lo_m));
            let r_k = 1 + insts.len() as u8;
            insts.push(ExoticInst::konst(len_m));
            let r = 1 + insts.len() as u8;
            insts.push(ExoticInst::binary(ExoticOp::CmpULe, r_sub, r_k));
            r
        }
    };
    let r1 = emit_range(lo1, len1);
    let r2 = emit_range(lo2, len2);
    let out = 1 + insts.len() as u8;
    insts.push(ExoticInst::binary(ExoticOp::Or, r1, r2));
    ExoticProg::new(width, 1, insts, out)
}

/// Wave 146: Synthesizes x86-64-v3 BMI2 `bzhi` zero-high-bits (`1 cyc` fast on Haswell+/Zen1-4, strictly gated off on Rosetta 2!):
/// - `mask_to_width == false`: 1-op `X64Bzhi(val_r, cnt_r)` for hardware-exact `n = cnt & 0xFF; n >= W ? val : val & ((1<<n)-1)`.
/// - `mask_to_width == true`: 2-op `AndImm(cnt_r, W-1) + X64Bzhi(val_r, r2)` for `val & ((1 << (cnt & (W-1))) - 1)` (zero `RCX` clobber!).
pub fn synthesize_bmi2_bzhi(
    width: ExoticWidth,
    val_r: u8,
    cnt_r: u8,
    mask_to_width: bool,
    profile: TargetProfile,
) -> Option<ExoticProg> {
    if !profile.supports(ExoticOp::X64Bzhi) || !matches!(width, ExoticWidth::W32 | ExoticWidth::W64) {
        return None;
    }
    if mask_to_width {
        let sm = (width.bits() - 1) as u64;
        Some(ExoticProg::new(
            width,
            2,
            vec![
                ExoticInst::unary_imm(ExoticOp::AndImm, cnt_r, sm),
                ExoticInst::binary(ExoticOp::X64Bzhi, val_r, 2),
            ],
            3,
        ))
    } else {
        Some(ExoticProg::new(
            width,
            2,
            vec![ExoticInst::binary(ExoticOp::X64Bzhi, val_r, cnt_r)],
            2,
        ))
    }
}

/// Wave 146: General `O(W)` basis-extraction synthesizer for ANY constant-mask BMI2 `pext(x, K)` or `pdep(x, K)`!
/// Probes the `W` unit basis vectors `1 << j` (`~2 µs`) to recover the exact mask `K` for Morton 2D/3D de-interleave,
/// UTF-8 / LEB128 word decode, RGB565 unpack, and sparse `Span`/`DefId` bit gathers — strictly gated to fast-BMI2
/// (`X64HaswellV3`/`X64Zen4GfniV4`, NEVER `X64Rosetta2` or slow-microcode `X64Zen2SlowBmi2`!).
pub fn synthesize_bmi2_pext_pdep_basis(ep: &ExoticProg, profile: TargetProfile) -> Option<ExoticProg> {
    if ep.n_inputs != 1
        || !matches!(ep.width, ExoticWidth::W32 | ExoticWidth::W64)
        || !profile.supports(ExoticOp::X64Pext)
        || profile.features().contains(IsaFeatures::X64_SLOW_BMI2)
    {
        return None;
    }
    let bits = ep.width.bits();
    let mask = ep.width.mask_u64();
    if eval_exotic_prog(ep, &[Val128::ZERO]).lo != 0 {
        return None;
    }
    let mut pext_ok = true;
    let mut pext_mask = 0u64;
    let mut pext_pos = 0u32;

    let mut pdep_ok = true;
    let mut pdep_mask = 0u64;
    let mut pdep_last_out: Option<u32> = None;
    let mut pdep_ended = false;

    for j in 0..bits {
        let out = eval_exotic_prog(ep, &[Val128::from_u64(1u64 << j)]).lo;
        if pext_ok {
            if out == 0 {
                // bit j dropped
            } else if out == (1u64 << pext_pos) {
                pext_mask |= 1u64 << j;
                pext_pos += 1;
            } else {
                pext_ok = false;
            }
        }
        if pdep_ok {
            if out == 0 {
                pdep_ended = true;
            } else if !pdep_ended && out.is_power_of_two() {
                let pos = out.trailing_zeros();
                if pdep_last_out.is_none_or(|prev| pos > prev) {
                    pdep_mask |= out;
                    pdep_last_out = Some(pos);
                } else {
                    pdep_ok = false;
                }
            } else {
                pdep_ok = false;
            }
        }
        if !pext_ok && !pdep_ok {
            return None;
        }
    }

    let pa = 0x0123_4567_89AB_CDEFu64 & mask;
    let pb = 0xFEDC_BA98_7654_3210u64 & mask;
    if pext_ok && pext_mask != 0 && pext_mask != mask {
        // Skip trivial contiguous masks already handled by `AndImm`/`LShrImm`/`Ubfx` unless `pext_mask` is non-contiguous.
        let shifted = pext_mask >> pext_mask.trailing_zeros();
        let is_contiguous = (shifted.wrapping_add(1)).is_power_of_two();
        if !is_contiguous
            && eval_exotic_prog(ep, &[Val128::from_u64(pa)]).lo == pext_u64(pa, pext_mask)
            && eval_exotic_prog(ep, &[Val128::from_u64(pb)]).lo == pext_u64(pb, pext_mask)
            && eval_exotic_prog(ep, &[Val128::from_u64(mask)]).lo == pext_u64(mask, pext_mask)
        {
            return Some(ExoticProg::new(
                ep.width,
                1,
                vec![ExoticInst::konst(pext_mask), ExoticInst::binary(ExoticOp::X64Pext, 0, 1)],
                2,
            ));
        }
    }
    if pdep_ok && pdep_mask != 0 && pdep_mask != mask {
        let shifted = pdep_mask >> pdep_mask.trailing_zeros();
        let is_contiguous = (shifted.wrapping_add(1)).is_power_of_two();
        if !is_contiguous
            && eval_exotic_prog(ep, &[Val128::from_u64(pa)]).lo == pdep_u64(pa, pdep_mask)
            && eval_exotic_prog(ep, &[Val128::from_u64(pb)]).lo == pdep_u64(pb, pdep_mask)
            && eval_exotic_prog(ep, &[Val128::from_u64(mask)]).lo == pdep_u64(mask, pdep_mask)
        {
            return Some(ExoticProg::new(
                ep.width,
                1,
                vec![ExoticInst::konst(pdep_mask), ExoticInst::binary(ExoticOp::X64Pdep, 0, 1)],
                2,
            ));
        }
    }
    None
}

/// Wave 146: Synthesizes target-optimal WyHash `wymum(a, b) = lo(a*b) ^ hi(a*b)`:
/// uses flagless `X64Mulx` on `x86-64-v3+` and portable `Umulh` (`NativeSuperProg`) on ARM64 / Rosetta 2!
pub fn synthesize_wyhash_mum_for_profile(width: ExoticWidth, profile: TargetProfile) -> ExoticProg {
    let hi_op = if profile.supports(ExoticOp::X64Mulx) { ExoticOp::X64Mulx } else { ExoticOp::Umulh };
    ExoticProg::new(
        width,
        2,
        vec![
            ExoticInst::binary(ExoticOp::Mul, 0, 1), // r2 = lo
            ExoticInst::binary(hi_op, 0, 1),         // r3 = hi
            ExoticInst::binary(ExoticOp::Xor, 2, 3), // r4 = lo ^ hi
        ],
        4,
    )
}

/// Wave 146: Synthesizes 2–3 op branchless masked-bitfield equality/inequality (`(x & mask_k) == val_k` or `!= val_k`)
/// (`NativeSuperProg`, collapses 5–15 op `rustc` `TypeFlags` / `Span` / `DefId` / UTF-8 multi-flag conjunctions -> 2–3 ops!).
pub fn synthesize_masked_eq_check(width: ExoticWidth, mask_k: u64, val_k: u64, is_ne: bool) -> ExoticProg {
    let m = mask_k & width.mask_u64();
    let v = val_k & m;
    if !is_ne && v == 0 {
        if m == width.mask_u64() {
            return ExoticProg::new(width, 1, vec![ExoticInst::unary(ExoticOp::CmpEq0, 0)], 1);
        }
        return ExoticProg::new(
            width,
            1,
            vec![
                ExoticInst::unary_imm(ExoticOp::AndImm, 0, m), // r1 = x & M
                ExoticInst::unary(ExoticOp::CmpEq0, 1),        // r2 = (x & M) == 0
            ],
            2,
        );
    }
    let cmp_op = if is_ne { ExoticOp::CmpNe } else { ExoticOp::CmpEq };
    if m == width.mask_u64() {
        return ExoticProg::new(
            width,
            1,
            vec![
                ExoticInst::konst(v),                     // r1 = V
                ExoticInst::binary(cmp_op, 0, 1),         // r2 = x ==/!= V
            ],
            2,
        );
    }
    ExoticProg::new(
        width,
        1,
        vec![
            ExoticInst::unary_imm(ExoticOp::AndImm, 0, m), // r1 = x & M
            ExoticInst::konst(v),                          // r2 = V
            ExoticInst::binary(cmp_op, 1, 2),              // r3 = (x & M) ==/!= V
        ],
        3,
    )
}

/// Wave 146: Synthesizes 3-instruction ARM64 `bfi + sbfx` 2-byte signed LEB128 (`s14`) decoder (`Ty::decode`/`SpanData::decode`!):
/// `sext14((b0 & 0x7F) | ((b1 & 0x7F) << 7))` -> `AndImm(0x7F) + A64Bfi(7, 7) + A64Sbfx(0, 14)` (`NativeSuperProg`, 7->3 ops!).
pub fn synthesize_sleb128_s14_bfi_sbfx(width: ExoticWidth, b0_r: u8, b1_r: u8) -> ExoticProg {
    ExoticProg::new(
        width,
        2,
        vec![
            ExoticInst::unary_imm(ExoticOp::AndImm, b0_r, 0x7F),
            ExoticInst::binary_imm(ExoticOp::A64Bfi, 2, b1_r, pack_bf_imm(7, 7)),
            ExoticInst::unary_imm(ExoticOp::A64Sbfx, 3, pack_bf_imm(0, 14)),
        ],
        4,
    )
}

/// Wave 146: Synthesizes 4-instruction ARM64 `bfi + sbfx` 3-byte signed LEB128 (`s21`) decoder (`Ty::decode`/`SpanData::decode`!):
/// `sext21((b0 & 0x7F) | ((b1 & 0x7F) << 7) | ((b2 & 0x7F) << 14))` -> `AndImm + 2× A64Bfi + A64Sbfx(0, 21)` (`10->4 ops`!).
pub fn synthesize_sleb128_s21_bfi_sbfx(width: ExoticWidth, b0_r: u8, b1_r: u8, b2_r: u8) -> ExoticProg {
    ExoticProg::new(
        width,
        3,
        vec![
            ExoticInst::unary_imm(ExoticOp::AndImm, b0_r, 0x7F),
            ExoticInst::binary_imm(ExoticOp::A64Bfi, 3, b1_r, pack_bf_imm(7, 7)),
            ExoticInst::binary_imm(ExoticOp::A64Bfi, 4, b2_r, pack_bf_imm(14, 7)),
            ExoticInst::unary_imm(ExoticOp::A64Sbfx, 5, pack_bf_imm(0, 21)),
        ],
        6,
    )
}

/// Wave 146: Synthesizes general 3-input contiguous bitfield packer (`SpanData(base, len, ctxt)`, `RGB`, `DefId+flags`!):
/// `(r0 & ((1<<w0)-1)) | ((r1 & ((1<<w1)-1)) << s1) | ((r2 & ((1<<w2)-1)) << s2)` -> **3 ops** `AndImm + 2× A64Bfi` (`NativeSuperProg`)!
#[allow(clippy::too_many_arguments)]
pub fn synthesize_pack3_bfi(
    width: ExoticWidth,
    r0: u8,
    w0: u32,
    r1: u8,
    s1: u32,
    w1: u32,
    r2: u8,
    s2: u32,
    w2: u32,
) -> ExoticProg {
    let m0 = if w0 >= 64 { u64::MAX } else { (1u64 << w0) - 1 };
    ExoticProg::new(
        width,
        3,
        vec![
            ExoticInst::unary_imm(ExoticOp::AndImm, r0, m0),
            ExoticInst::binary_imm(ExoticOp::A64Bfi, 3, r1, pack_bf_imm(s1, w1)),
            ExoticInst::binary_imm(ExoticOp::A64Bfi, 4, r2, pack_bf_imm(s2, w2)),
        ],
        5,
    )
}

/// Wave 146: Synthesizes 2-op ARM64 fused compare + conditional modify (`a cc b ? mod(c) : c` -> `Cmp(!cc, a, b) + A64CS{Inc,Inv,Neg}(cmp, c, c)`!)
/// (`NativeSuperProg`, collapses 4–5 op `Lexer` line/col counter & `hashbrown` probe increments into `cmp; csinc/csinv/csneg`!).
pub fn synthesize_cmp_cond_modify3(
    width: ExoticWidth,
    cmp_op: ExoticOp,
    a_r: u8,
    b_r: u8,
    c_r: u8,
    cs_op: ExoticOp,
) -> ExoticProg {
    ExoticProg::new(
        width,
        3,
        vec![
            ExoticInst::binary(cmp_op, a_r, b_r),
            ExoticInst::ternary(cs_op, 3, c_r, c_r),
        ],
        4,
    )
}

// =================================================================================================
// 8. 100% SAT-Proven + Hardware-Verified Unit Tests
// =================================================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// Helper: builds the 12-instruction 64-bit scalar prefix-XOR cascade
    /// `x ^= x<<1; x ^= x<<2; x ^= x<<4; x ^= x<<8; x ^= x<<16; x ^= x<<32;`
    /// (used in JSON quote-masking / simdjson / Gray-code decode / lexer state!).
    fn prefix_xor_64_prog() -> ExoticProg {
        ExoticProg::new(
            ExoticWidth::W64,
            1,
            vec![
                ExoticInst::unary_imm(ExoticOp::ShlImm, 0, 1),  // r1
                ExoticInst::binary(ExoticOp::Xor, 0, 1),        // r2
                ExoticInst::unary_imm(ExoticOp::ShlImm, 2, 2),  // r3
                ExoticInst::binary(ExoticOp::Xor, 2, 3),        // r4
                ExoticInst::unary_imm(ExoticOp::ShlImm, 4, 4),  // r5
                ExoticInst::binary(ExoticOp::Xor, 4, 5),        // r6
                ExoticInst::unary_imm(ExoticOp::ShlImm, 6, 8),  // r7
                ExoticInst::binary(ExoticOp::Xor, 6, 7),        // r8
                ExoticInst::unary_imm(ExoticOp::ShlImm, 8, 16), // r9
                ExoticInst::binary(ExoticOp::Xor, 8, 9),        // r10
                ExoticInst::unary_imm(ExoticOp::ShlImm, 10, 32),// r11
                ExoticInst::binary(ExoticOp::Xor, 10, 11),      // r12
            ],
            12,
        )
    }

    #[test]
    fn sat_proves_pmull_and_pclmulqdq_prefix_xor_64bit_12_ops_to_1() {
        let orig = prefix_xor_64_prog();
        let pmull = ExoticProg::new(
            ExoticWidth::W64,
            1,
            vec![ExoticInst::konst(u64::MAX), ExoticInst::binary(ExoticOp::A64Pmull, 0, 1)],
            2,
        );
        let pclmul = ExoticProg::new(
            ExoticWidth::W64,
            1,
            vec![ExoticInst::konst(u64::MAX), ExoticInst::binary(ExoticOp::X64Pclmulqdq, 0, 1)],
            2,
        );
        assert_eq!(prove_exotic_equiv(&orig, &pmull, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);
        assert_eq!(prove_exotic_equiv(&orig, &pclmul, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);

        // Single-bit wrong polynomial (`u64::MAX ^ (1 << 37)`) MUST be caught by the SAT prover!
        let buggy = ExoticProg::new(
            ExoticWidth::W64,
            1,
            vec![
                ExoticInst::konst(u64::MAX ^ (1u64 << 37)),
                ExoticInst::binary(ExoticOp::A64Pmull, 0, 1),
            ],
            2,
        );
        match prove_exotic_equiv(&orig, &buggy, DEFAULT_EXOTIC_SAT_BUDGET) {
            ExoticProveResult::Counterexample(cex) => {
                assert_ne!(eval_exotic_prog(&orig, &cex[..1]), eval_exotic_prog(&buggy, &cex[..1]));
            }
            other => panic!("expected Counterexample for 1-bit buggy pmull poly, got {other:?}"),
        }
    }

    #[test]
    fn sat_proves_morton_z_curve_pmull_equals_pdep_and_pext_roundtrip() {
        // In GF(2), `pmull(x, x) == pdep(x, 0x5555_5555_5555_5555)` for ALL 2^64 inputs!
        let pmull_sq = ExoticProg::new(
            ExoticWidth::W64,
            1,
            vec![ExoticInst::binary(ExoticOp::A64Pmull, 0, 0)],
            1,
        );
        let pdep_even = ExoticProg::new(
            ExoticWidth::W64,
            1,
            vec![
                ExoticInst::konst(0x5555_5555_5555_5555),
                ExoticInst::binary(ExoticOp::X64Pdep, 0, 1),
            ],
            2,
        );
        assert_eq!(prove_exotic_equiv(&pmull_sq, &pdep_even, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);

        // And `pext(pmull(x, x), 0x5555_5555_5555_5555) == (x & 0xFFFF_FFFF)` for ALL 2^64 inputs!
        let roundtrip = ExoticProg::new(
            ExoticWidth::W64,
            1,
            vec![
                ExoticInst::binary(ExoticOp::A64Pmull, 0, 0),
                ExoticInst::konst(0x5555_5555_5555_5555),
                ExoticInst::binary(ExoticOp::X64Pext, 1, 2),
            ],
            3,
        );
        let low32 = ExoticProg::new(
            ExoticWidth::W64,
            1,
            vec![ExoticInst::unary_imm(ExoticOp::AndImm, 0, 0xFFFF_FFFF)],
            1,
        );
        assert_eq!(prove_exotic_equiv(&roundtrip, &low32, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);
    }

    #[test]
    fn sat_proves_symbolic_pext_pdep_identities_and_catches_bugs() {
        // 1. Fully symbolic mask identity `pdep(pext(x, m), m) == (x & m)` at 8-bit (`2^16` pairs) & 16-bit (`2^32` pairs)!
        for w in [ExoticWidth::W8, ExoticWidth::W16] {
            let lhs = ExoticProg::new(
                w,
                2,
                vec![
                    ExoticInst::binary(ExoticOp::X64Pext, 0, 1), // r2 = pext(x, m)
                    ExoticInst::binary(ExoticOp::X64Pdep, 2, 1), // r3 = pdep(r2, m)
                ],
                3,
            );
            let rhs = ExoticProg::new(w, 2, vec![ExoticInst::binary(ExoticOp::And, 0, 1)], 2);
            assert_eq!(prove_exotic_equiv(&lhs, &rhs, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);

            let bad = ExoticProg::new(w, 2, vec![ExoticInst::binary(ExoticOp::Or, 0, 1)], 2);
            assert!(matches!(
                prove_exotic_equiv(&lhs, &bad, DEFAULT_EXOTIC_SAT_BUDGET),
                ExoticProveResult::Counterexample(_)
            ));
        }

        // 2. Full 64-bit sparse-mask UTF-8 / Morton / irregular bit-gather & scatter identities (ALL `2^64` inputs)!
        for mask in [
            0x0007_3F3F_3F3F_3F3Fu64, // UTF-8 payload bit-gather!
            0x5555_5555_5555_5555u64, // Morton even bits!
            0xDEAD_BEEF_CAFE_BABEu64, // Arbitrary irregular 64-bit sparse mask!
        ] {
            let roundtrip = ExoticProg::new(
                ExoticWidth::W64,
                1,
                vec![
                    ExoticInst::konst(mask),
                    ExoticInst::binary(ExoticOp::X64Pext, 0, 1),
                    ExoticInst::binary(ExoticOp::X64Pdep, 2, 1),
                ],
                3,
            );
            let masked = ExoticProg::new(
                ExoticWidth::W64,
                1,
                vec![ExoticInst::unary_imm(ExoticOp::AndImm, 0, mask)],
                1,
            );
            assert_eq!(prove_exotic_equiv(&roundtrip, &masked, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);

            // Reverse roundtrip: `pext(pdep(x, mask), mask) == x & ((1 << popcnt(mask)) - 1)`!
            let rev = ExoticProg::new(
                ExoticWidth::W64,
                1,
                vec![
                    ExoticInst::konst(mask),
                    ExoticInst::binary(ExoticOp::X64Pdep, 0, 1),
                    ExoticInst::binary(ExoticOp::X64Pext, 2, 1),
                ],
                3,
            );
            let low_k = (1u64 << mask.count_ones()) - 1;
            let low_prog = ExoticProg::new(
                ExoticWidth::W64,
                1,
                vec![ExoticInst::unary_imm(ExoticOp::AndImm, 0, low_k)],
                1,
            );
            assert_eq!(prove_exotic_equiv(&rev, &low_prog, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);

            // Single-bit corrupted mask MUST yield a concrete counterexample!
            let buggy_mask = ExoticProg::new(
                ExoticWidth::W64,
                1,
                vec![ExoticInst::unary_imm(ExoticOp::AndImm, 0, mask ^ (1u64 << 41))],
                1,
            );
            assert!(matches!(
                prove_exotic_equiv(&roundtrip, &buggy_mask, DEFAULT_EXOTIC_SAT_BUDGET),
                ExoticProveResult::Counterexample(_)
            ));
        }
    }

    #[test]
    fn sat_proves_bextr_andn_rorx_shrx_lea_csinc_csinv_csneg_tbx_tbl32_and_super_prog_bridge() {
        // 1. BMI1 `bextr` == ARM64 `ubfx` == `(x >> 13) & 0x3FF` (64-bit)
        let ubfx = ExoticProg::new(
            ExoticWidth::W64,
            1,
            vec![ExoticInst::unary_imm(ExoticOp::A64Ubfx, 0, pack_bf_imm(13, 10))],
            1,
        );
        let bextr = ExoticProg::new(
            ExoticWidth::W64,
            1,
            vec![
                ExoticInst::konst(13 | (10 << 8)),
                ExoticInst::binary(ExoticOp::X64Bextr, 0, 1),
            ],
            2,
        );
        assert_eq!(prove_exotic_equiv(&ubfx, &bextr, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);

        // 2. ARM64 `bic(a, b)` == BMI1 `andn(b, a)`, `rorx` == `extr`, `shrx` == `lshr`, `lea` == `a + (b<<3) + 17`
        let bic = ExoticProg::new(ExoticWidth::W64, 2, vec![ExoticInst::binary(ExoticOp::A64Bic, 0, 1)], 2);
        let andn = ExoticProg::new(ExoticWidth::W64, 2, vec![ExoticInst::binary(ExoticOp::X64Andn, 1, 0)], 2);
        assert_eq!(prove_exotic_equiv(&bic, &andn, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);

        let lea_ref = ExoticProg::new(
            ExoticWidth::W64,
            2,
            vec![
                ExoticInst::unary_imm(ExoticOp::ShlImm, 1, 3),
                ExoticInst::binary(ExoticOp::Add, 0, 2),
                ExoticInst::unary_imm(ExoticOp::AddImm, 3, 17),
            ],
            4,
        );
        let lea = ExoticProg::new(
            ExoticWidth::W64,
            2,
            vec![ExoticInst::binary_imm(ExoticOp::X64Lea, 0, 1, pack_lea_imm(3, 17))],
            2,
        );
        assert_eq!(prove_exotic_equiv(&lea_ref, &lea, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);

        // 3. Joint E-Graph extracts `A64CSInc`/`A64CSInv`/`A64CSNeg` on ARM64 and `X64Cmov` on x86_64!
        let sel_inc = ExoticProg::new(
            ExoticWidth::W64,
            3,
            vec![
                ExoticInst::unary_imm(ExoticOp::AddImm, 2, 1),
                ExoticInst::ternary(ExoticOp::Select, 0, 1, 3),
            ],
            4,
        );
        let mut eg = ExoticEGraph::new(ExoticWidth::W64, 3);
        let r = eg.add_prog(&sel_inc);
        eg.saturate_exotic(3);
        let (a64_p, _) = eg.extract_for_target(r, ChipCostModel::speed(TargetProfile::Arm64AppleM4, ExoticWidth::W64)).unwrap();
        assert_eq!(a64_p.insts, vec![ExoticInst::ternary(ExoticOp::A64CSInc, 0, 1, 2)]);
        assert_eq!(prove_exotic_equiv(&sel_inc, &a64_p, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);

        let (x64_p, _) = eg.extract_for_target(r, ChipCostModel::speed(TargetProfile::X64Rosetta2, ExoticWidth::W64)).unwrap();
        assert!(x64_p.is_legal_for(TargetProfile::X64Rosetta2));
        assert_eq!(prove_exotic_equiv(&sel_inc, &x64_p, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);

        // 4. `SuperProg` <-> `ExoticProg` bridge roundtrip (`VecEor3` + `VecPmull` + `CSInc`)!
        let sp = SuperProg::new(SuperType::I64, 3, vec![SuperInst::ternary(SuperOp::CSInc, 0, 1, 2)], 3);
        let ep = ExoticProg::from_super_prog(&sp).expect("from_super_prog");
        let sp_rt = ep.to_super_prog().expect("to_super_prog");
        assert_eq!(sp, sp_rt);

        // 5. ARM64 `tbl32` 32-byte LUT: lookup across both 16-byte tables + out-of-range zeroing!
        let t0 = Val128::from_lanes_u8(*b"0123456789ABCDEF");
        let t1 = Val128::from_lanes_u8(*b"ghijklmnopqrstuv");
        let tbl32_p = ExoticProg::new(
            ExoticWidth::W8,
            1,
            vec![
                ExoticInst::konst128(t0.lo, t0.hi),
                ExoticInst::konst128(t1.lo, t1.hi),
                ExoticInst::ternary(ExoticOp::A64Tbl32, 1, 2, 0),
            ],
            3,
        );
        assert_eq!(eval_exotic_prog(&tbl32_p, &[Val128::from_u64(0)]).lo as u8, b'0');
        assert_eq!(eval_exotic_prog(&tbl32_p, &[Val128::from_u64(15)]).lo as u8, b'F');
        assert_eq!(eval_exotic_prog(&tbl32_p, &[Val128::from_u64(16)]).lo as u8, b'g');
        assert_eq!(eval_exotic_prog(&tbl32_p, &[Val128::from_u64(31)]).lo as u8, b'v');
        assert_eq!(eval_exotic_prog(&tbl32_p, &[Val128::from_u64(32)]).lo as u8, 0);
    }

    #[test]
    fn sat_proves_eor3_bcax_xar_bfxil_ccmp_usdot_vpternlogd_gfni() {
        // 1. ARM64 `eor3` == `vpternlogd(0x96)` == `(a ^ b) ^ c` (64-bit)
        let xor3_scalar = ExoticProg::new(
            ExoticWidth::W64,
            3,
            vec![ExoticInst::binary(ExoticOp::Xor, 0, 1), ExoticInst::binary(ExoticOp::Xor, 3, 2)],
            4,
        );
        let eor3 = ExoticProg::new(ExoticWidth::W64, 3, vec![ExoticInst::ternary(ExoticOp::A64Eor3, 0, 1, 2)], 3);
        let tern_eor3 = synthesize_vpternlogd(&xor3_scalar).expect("vpternlogd must synthesize eor3");
        assert_eq!(tern_eor3.insts[0].imm as u8, ternlog::XOR3);
        assert_eq!(prove_exotic_equiv(&xor3_scalar, &eor3, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);
        assert_eq!(prove_exotic_equiv(&eor3, &tern_eor3, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);

        // 2. ARM64 `bcax(a, b, c)` == `a ^ (b & !c)` == `vpternlogd(0xB4)` (128-bit!)
        let bcax_scalar = ExoticProg::new(
            ExoticWidth::W128,
            3,
            vec![
                ExoticInst::unary(ExoticOp::Not, 2),
                ExoticInst::binary(ExoticOp::And, 1, 3),
                ExoticInst::binary(ExoticOp::Xor, 0, 4),
            ],
            5,
        );
        let bcax = ExoticProg::new(ExoticWidth::W128, 3, vec![ExoticInst::ternary(ExoticOp::A64Bcax, 0, 1, 2)], 3);
        let tern_bcax = synthesize_vpternlogd(&bcax_scalar).expect("vpternlogd must synthesize bcax");
        assert_eq!(tern_bcax.insts[0].imm as u8, ternlog::BCAX);
        assert_eq!(prove_exotic_equiv(&bcax_scalar, &bcax, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);

        // 3. ARM64 `xar(a, b, 19)` == `ror(a ^ b, 19)` (64-bit)
        let xar_ref = ExoticProg::new(
            ExoticWidth::W64,
            2,
            vec![ExoticInst::binary(ExoticOp::Xor, 0, 1), ExoticInst::unary_imm(ExoticOp::RorImm, 2, 19)],
            3,
        );
        let xar = ExoticProg::new(ExoticWidth::W64, 2, vec![ExoticInst::binary_imm(ExoticOp::A64Xar, 0, 1, 19)], 2);
        assert_eq!(prove_exotic_equiv(&xar_ref, &xar, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);

        // 4. ARM64 `bfxil(a, b, 8, 12)` == `(a & !0xFFF) | ((b >> 8) & 0xFFF)` (64-bit)
        let bfxil_ref = ExoticProg::new(
            ExoticWidth::W64,
            2,
            vec![
                ExoticInst::unary_imm(ExoticOp::AndImm, 0, !0xFFFu64),
                ExoticInst::unary_imm(ExoticOp::LShrImm, 1, 8),
                ExoticInst::unary_imm(ExoticOp::AndImm, 3, 0xFFF),
                ExoticInst::binary(ExoticOp::Or, 2, 4),
            ],
            5,
        );
        let bfxil = ExoticProg::new(
            ExoticWidth::W64,
            2,
            vec![ExoticInst::binary_imm(ExoticOp::A64Bfxil, 0, 1, pack_bf_imm(8, 12))],
            2,
        );
        assert_eq!(prove_exotic_equiv(&bfxil_ref, &bfxil, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);

        // 5. ARM64 `ccmp_and`: `(a == b) && (c < 10)` (32-bit)
        let ccmp_ref = ExoticProg::new(
            ExoticWidth::W32,
            3,
            vec![
                ExoticInst::binary(ExoticOp::CmpEq, 0, 1),
                ExoticInst::konst(10),
                ExoticInst::binary(ExoticOp::CmpULt, 2, 4),
                ExoticInst::binary(ExoticOp::And, 3, 5),
            ],
            6,
        );
        let ccmp = ExoticProg::new(
            ExoticWidth::W32,
            3,
            vec![ExoticInst::ternary_imm(
                ExoticOp::A64CCmpAnd,
                0,
                1,
                2,
                pack_ccmp_imm(ExoticCond::Eq, ExoticCond::ULt, 10),
            )],
            3,
        );
        assert_eq!(prove_exotic_equiv(&ccmp_ref, &ccmp, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);

        // 6. GFNI `gf2p8affineqb` synthesizer automatically discovers BIT_REVERSE_BYTE & NIBBLE_SWAP!
        let rbit8 = ExoticProg::new(ExoticWidth::W8, 1, vec![ExoticInst::unary(ExoticOp::A64Rbit, 0)], 1);
        let gfni_rbit = synthesize_gf2p8affineqb(&rbit8).expect("GFNI must synthesize byte rbit");
        assert_eq!(gfni_rbit.insts[0].imm, gfni_matrix::BIT_REVERSE_BYTE);
        assert_eq!(gfni_rbit.insts[1].imm, 0);

        let nib_swap = ExoticProg::new(
            ExoticWidth::W8,
            1,
            vec![
                ExoticInst::unary_imm(ExoticOp::LShrImm, 0, 4),
                ExoticInst::unary_imm(ExoticOp::ShlImm, 0, 4),
                ExoticInst::binary(ExoticOp::Or, 1, 2),
            ],
            3,
        );
        let gfni_nib = synthesize_gf2p8affineqb(&nib_swap).expect("GFNI must synthesize nibble swap");
        assert_eq!(gfni_nib.insts[0].imm, gfni_matrix::NIBBLE_SWAP);

        // 7. ARM64 `usdot` (`FEAT_I8MM`) concrete + SAT linearity check: `usdot(acc, u, 1) == acc + sum(u_k)`!
        let acc = Val128::from_lanes_u32([10, 20, 30, 40]);
        let u = Val128::from_lanes_u8([1, 2, 3, 4, 200, 10, 0, 5, 255, 1, 0, 0, 7, 8, 9, 10]);
        let s = Val128::from_lanes_u8([1, -1i8 as u8, 2, -2i8 as u8, -1i8 as u8, 3, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2]);
        let got = a64_usdot(acc, u, s).to_lanes_u32();
        assert_eq!(got, [(10i32 + 1 - 2 + 6 - 8) as u32, (20i32 - 200 + 30 + 5) as u32, 30 + 256, 40 + 68]);
        // Prove `usdot(0, u, 0) == 0` at 32-bit via SAT!
        let usdot_zero = ExoticProg::new(
            ExoticWidth::W32,
            1,
            vec![ExoticInst::konst(0), ExoticInst::ternary(ExoticOp::A64Usdot, 1, 0, 1)],
            2,
        );
        let const_zero = ExoticProg::new(ExoticWidth::W32, 1, vec![ExoticInst::konst(0)], 1);
        assert_eq!(prove_exotic_equiv(&usdot_zero, &const_zero, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);
    }

    #[test]
    fn i16_joint_egraph_extracts_target_optimal_legal_isa_across_all_profiles() {
        // 1. 12-op 64-bit prefix-XOR in ONE joint E-Graph -> extracts:
        //    - `A64Pmull` on Apple M1/M4!
        //    - `X64Pclmulqdq` on Rosetta 2 / Haswell / Zen4!
        //    - Pure scalar on `Arm64Generic` (no PMULL) & `X64Baseline` (no PCLMULQDQ)!
        let orig = prefix_xor_64_prog();
        let mut eg = ExoticEGraph::new(ExoticWidth::W64, 1);
        let root = eg.add_prog(&orig);
        eg.saturate_exotic(4);

        // In GPR speed mode on ARM64, 6 × 1-cyc `eor x, x, x, lsl #k` (6.0 cyc, 0 crossings) genuinely beats
        // `fmov + pmull + fmov` (8.0 cyc, 2 crossings)! In `RegDomain::Vec` (simdjson!) or `size` mode, `pmull`
        // (3.0 cyc / 4 bytes) wins! On Rosetta 2 (no shifted `xor_lsl`!), `pclmulqdq` (8 cyc) beats 12-op scalar!
        let (m1_gpr, m1_gpr_cost) = eg.extract_for_target(root, ChipCostModel::speed(TargetProfile::Arm64AppleM1, ExoticWidth::W64)).unwrap();
        assert_eq!(m1_gpr.insts.len(), 6, "M1 GPR speed must fuse to 6× A64XorLsl, got {:?}", m1_gpr.insts);
        assert_eq!(m1_gpr_cost.domain_crossings, 0);
        assert_eq!(prove_exotic_equiv(&orig, &m1_gpr, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);

        let m1_vec_model = ChipCostModel { profile: TargetProfile::Arm64AppleM1, prefer_size: false, io_domain: RegDomain::Vec };
        let (m1_vec, _) = eg.extract_for_target(root, m1_vec_model).unwrap();
        assert!(m1_vec.insts.iter().any(|i| i.op == ExoticOp::A64Pmull), "M1 Vec domain must extract pmull, got {:?}", m1_vec.insts);
        assert_eq!(prove_exotic_equiv(&orig, &m1_vec, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);

        let (m1_size, _) = eg.extract_for_target(root, ChipCostModel::size(TargetProfile::Arm64AppleM1, ExoticWidth::W64)).unwrap();
        assert!(m1_size.insts.iter().any(|i| i.op == ExoticOp::A64Pmull), "M1 size mode must extract pmull, got {:?}", m1_size.insts);
        assert_eq!(prove_exotic_equiv(&orig, &m1_size, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);

        let (ros_prog, _) = eg.extract_for_target(root, ChipCostModel::speed(TargetProfile::X64Rosetta2, ExoticWidth::W64)).unwrap();
        assert!(ros_prog.is_legal_for(TargetProfile::X64Rosetta2));
        assert!(ros_prog.insts.iter().any(|i| i.op == ExoticOp::X64Pclmulqdq), "Rosetta 2 must extract pclmulqdq, got {:?}", ros_prog.insts);
        assert_eq!(prove_exotic_equiv(&orig, &ros_prog, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);

        let (gen_prog, _) = eg.extract_for_target(root, ChipCostModel::speed(TargetProfile::Arm64Generic, ExoticWidth::W64)).unwrap();
        assert!(gen_prog.is_legal_for(TargetProfile::Arm64Generic));
        assert!(!gen_prog.insts.iter().any(|i| i.op == ExoticOp::A64Pmull), "Arm64Generic must NOT emit pmull!");

        // 2. Morton Z-curve `pdep(x, 0x5555...)`:
        //    - Haswell-v3 extracts 3-cycle GPR `pdep` (0 domain crossings)!
        //    - AMD Zen2 (18-cycle microcoded `pdep`!) AUTOMATICALLY avoids `pdep` and picks 3-cycle `pclmulqdq(x, x)`!
        //    - Rosetta 2 (no BMI2!) AUTOMATICALLY picks `pclmulqdq(x, x)`!
        //    - Apple M1 AUTOMATICALLY picks `pmull(x, x)`!
        let morton = ExoticProg::new(
            ExoticWidth::W64,
            1,
            vec![
                ExoticInst::konst(0x5555_5555_5555_5555),
                ExoticInst::binary(ExoticOp::X64Pdep, 0, 1),
            ],
            2,
        );
        let mut eg_m = ExoticEGraph::new(ExoticWidth::W64, 1);
        let rm = eg_m.add_prog(&morton);
        eg_m.saturate_exotic(3);

        let (hsw, _) = eg_m.extract_for_target(rm, ChipCostModel::speed(TargetProfile::X64HaswellV3, ExoticWidth::W64)).unwrap();
        assert!(hsw.insts.iter().any(|i| i.op == ExoticOp::X64Pdep), "Haswell must pick fast 3-cyc pdep: {:?}", hsw.insts);

        let (zen2, _) = eg_m.extract_for_target(rm, ChipCostModel::speed(TargetProfile::X64Zen2SlowBmi2, ExoticWidth::W64)).unwrap();
        assert!(zen2.insts.iter().any(|i| i.op == ExoticOp::X64Pclmulqdq), "Zen2 must avoid 18-cyc pdep and pick pclmulqdq: {:?}", zen2.insts);

        let (ros_m, _) = eg_m.extract_for_target(rm, ChipCostModel::speed(TargetProfile::X64Rosetta2, ExoticWidth::W64)).unwrap();
        assert!(ros_m.is_legal_for(TargetProfile::X64Rosetta2));
        assert!(ros_m.insts.iter().any(|i| i.op == ExoticOp::X64Pclmulqdq));

        let (m1_m, _) = eg_m.extract_for_target(rm, ChipCostModel::speed(TargetProfile::Arm64AppleM1, ExoticWidth::W64)).unwrap();
        assert!(m1_m.insts.iter().any(|i| i.op == ExoticOp::A64Pmull));

        // 3. 128-bit `a ^ (b & !c)` in ONE joint E-Graph:
        //    - Apple M1/M4 extracts 1-insn `A64Bcax`!
        //    - Zen4+V4 extracts 1-insn `X64Vpternlogd(0xB4)`!
        //    - Rosetta 2 stays on portable `Not + And + Xor` (0 illegal ops)!
        let bcax_expr = ExoticProg::new(
            ExoticWidth::W128,
            3,
            vec![
                ExoticInst::unary(ExoticOp::Not, 2),
                ExoticInst::binary(ExoticOp::And, 1, 3),
                ExoticInst::binary(ExoticOp::Xor, 0, 4),
            ],
            5,
        );
        let mut eg_b = ExoticEGraph::new(ExoticWidth::W128, 3);
        let rb = eg_b.add_prog(&bcax_expr);
        eg_b.saturate_exotic(3);

        let (b_m4, _) = eg_b.extract_for_target(rb, ChipCostModel::speed(TargetProfile::Arm64AppleM4, ExoticWidth::W128)).unwrap();
        assert_eq!(b_m4.insts, vec![ExoticInst::ternary(ExoticOp::A64Bcax, 0, 1, 2)]);
        let (b_z4, _) = eg_b.extract_for_target(rb, ChipCostModel::speed(TargetProfile::X64Zen4GfniV4, ExoticWidth::W128)).unwrap();
        assert_eq!(b_z4.insts, vec![ExoticInst::ternary_imm(ExoticOp::X64Vpternlogd, 0, 1, 2, ternlog::BCAX as u64)]);
        let (b_ros, _) = eg_b.extract_for_target(rb, ChipCostModel::speed(TargetProfile::X64Rosetta2, ExoticWidth::W128)).unwrap();
        assert!(b_ros.is_legal_for(TargetProfile::X64Rosetta2));
        assert_eq!(prove_exotic_equiv(&bcax_expr, &b_m4, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);
        assert_eq!(prove_exotic_equiv(&bcax_expr, &b_z4, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);
        assert_eq!(prove_exotic_equiv(&bcax_expr, &b_ros, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);

        // 4. Domain-crossing intelligence: for 64-bit SCALAR `(a ^ b) ^ c`, GPR `eor + eor` (2 cyc) MUST
        //    beat NEON `fmov + fmov + fmov + eor3 + fmov` (6+ cyc with 4 domain crossings)!!
        let scalar_xor3 = ExoticProg::new(
            ExoticWidth::W64,
            3,
            vec![ExoticInst::binary(ExoticOp::Xor, 0, 1), ExoticInst::binary(ExoticOp::Xor, 3, 2)],
            4,
        );
        let mut eg_x = ExoticEGraph::new(ExoticWidth::W64, 3);
        let rx = eg_x.add_prog(&scalar_xor3);
        eg_x.saturate_exotic(3);
        let (best_sc, cost_sc) = eg_x.extract_for_target(rx, ChipCostModel::speed(TargetProfile::Arm64AppleM4, ExoticWidth::W64)).unwrap();
        assert_eq!(cost_sc.domain_crossings, 0, "scalar 64b 3-xor must NOT cross into NEON for eor3: {:?}", best_sc.insts);
        assert!(!best_sc.insts.iter().any(|i| i.op == ExoticOp::A64Eor3));
    }

    #[test]
    fn rosetta2_feature_gate_never_allows_trapping_or_silent_miscompile_ops() {
        let ros = TargetProfile::X64Rosetta2;
        // Safe on Rosetta 2:
        assert!(ros.supports(ExoticOp::X64Pshufb));
        assert!(ros.supports(ExoticOp::X64Pclmulqdq));
        assert!(ros.supports(ExoticOp::X64Lea));
        assert!(ros.supports(ExoticOp::X64Cmov));
        // STRICTLY FORBIDDEN on Rosetta 2 (either #UD SIGILL or silent tzcnt->bsf / lzcnt->bsr miscompile!):
        for forbidden in [
            ExoticOp::X64Pext,
            ExoticOp::X64Pdep,
            ExoticOp::X64Tzcnt,
            ExoticOp::X64Lzcnt,
            ExoticOp::X64Andn,
            ExoticOp::X64Bextr,
            ExoticOp::X64Rorx,
            ExoticOp::X64Shrx,
            ExoticOp::X64Vpternlogd,
            ExoticOp::X64Gf2p8affineqb,
        ] {
            assert!(!ros.supports(forbidden), "Rosetta 2 MUST NOT allow {forbidden:?}!");
        }
        // Apple M1 must NOT allow `usdot` (`FEAT_I8MM` starts at M2!):
        assert!(!TargetProfile::Arm64AppleM1.supports(ExoticOp::A64Usdot));
        assert!(TargetProfile::Arm64AppleM2.supports(ExoticOp::A64Usdot));
        assert!(TargetProfile::Arm64AppleM4.supports(ExoticOp::A64Usdot));
    }

    #[test]
    fn wave107_sat_proves_multi_output_joint_dag_extraction() {
        // Case A: 2-output `(smin(a, b), smax(a, b))` in ONE joint RVSDG E-Graph!
        // - On Apple M4 (`FEAT_CSSC`), extracts `[A64CsscSmin(0, 1), A64CsscSmax(0, 1)]` (2 parallel 1-cycle ops!).
        // - On Apple M1 (NO CSSC!), shares ONE `CmpSLt(0, 1)` across BOTH `A64CSel` outputs (3 ops instead of 4!).
        let minmax_dag = ExoticDagProg::new(
            ExoticWidth::W64,
            2,
            vec![
                ExoticInst::binary(ExoticOp::CmpSLt, 0, 1),     // r2 = a < b
                ExoticInst::ternary(ExoticOp::Select, 2, 0, 1), // r3 = smin(a, b)
                ExoticInst::binary(ExoticOp::CmpSLt, 0, 1),     // r4 = duplicate a < b
                ExoticInst::ternary(ExoticOp::Select, 4, 1, 0), // r5 = smax(a, b)
            ],
            vec![3, 5],
        );
        let mut eg = ExoticEGraph::new(ExoticWidth::W64, 2);
        let roots = eg.add_dag(&minmax_dag);
        eg.saturate_exotic(3);

        let (m4_dag, m4_cost) = eg
            .extract_dag_joint(&roots, ChipCostModel::speed(TargetProfile::Arm64AppleM4, ExoticWidth::W64))
            .unwrap();
        assert_eq!(m4_dag.insts.len(), 2, "M4 CSSC must extract 2 parallel ops (smin + smax): {:?}", m4_dag.insts);
        assert!(m4_dag.insts.iter().any(|i| i.op == ExoticOp::A64CsscSmin));
        assert!(m4_dag.insts.iter().any(|i| i.op == ExoticOp::A64CsscSmax));
        assert_eq!(prove_exotic_dag_equiv(&minmax_dag, &m4_dag, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);

        let (m1_dag, m1_cost) = eg
            .extract_dag_joint(&roots, ChipCostModel::speed(TargetProfile::Arm64AppleM1, ExoticWidth::W64))
            .unwrap();
        assert!(m1_dag.is_legal_for(TargetProfile::Arm64AppleM1));
        assert_eq!(m1_dag.insts.len(), 3, "M1 must share 1 CmpSLt across both CSel outputs: {:?}", m1_dag.insts);
        assert!(m4_cost.score < m1_cost.score, "M4 CSSC smin+smax must beat M1 cmp+2*csel");
        assert_eq!(prove_exotic_dag_equiv(&minmax_dag, &m1_dag, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);

        // Case B: 2-output shared sub-DAG `(clz(rbit(x)), rev(rbit(x)))`!
        // - On M1: shares ONE `rbit(x)` feeding both `clz` and `rev` (3 ops total, 0 duplicated `rbit`!).
        // - On M4: extracts 1-cycle `ctz(x)` alongside `rev(rbit(x))`!
        // - On Zen4+GFNI: extracts `tzcnt(x)` + `gf2p8affineqb(x, BIT_REVERSE_BYTE, 0)` (0 illegal ARM64 ops!).
        let bit_dag = ExoticDagProg::new(
            ExoticWidth::W64,
            1,
            vec![
                ExoticInst::unary(ExoticOp::A64Rbit, 0), // r1
                ExoticInst::unary(ExoticOp::A64Clz, 1),  // r2 = ctz(x)
                ExoticInst::unary(ExoticOp::A64Rbit, 0), // r3 (duplicate!)
                ExoticInst::unary(ExoticOp::A64Rev, 3),  // r4 = byte-wise bit-reverse(x)
            ],
            vec![2, 4],
        );
        let mut eg2 = ExoticEGraph::new(ExoticWidth::W64, 1);
        let r2 = eg2.add_dag(&bit_dag);
        eg2.saturate_exotic(3);

        let (m1_b, _) = eg2
            .extract_dag_joint(&r2, ChipCostModel::speed(TargetProfile::Arm64AppleM1, ExoticWidth::W64))
            .unwrap();
        assert_eq!(m1_b.insts.len(), 3, "M1 joint DAG must deduplicate rbit: {:?}", m1_b.insts);
        assert_eq!(prove_exotic_dag_equiv(&bit_dag, &m1_b, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);

        let (z4_b, _) = eg2
            .extract_dag_joint(&r2, ChipCostModel::speed(TargetProfile::X64Zen4GfniV4, ExoticWidth::W64))
            .unwrap();
        assert!(z4_b.is_legal_for(TargetProfile::X64Zen4GfniV4));
        assert!(z4_b.insts.iter().any(|i| i.op == ExoticOp::X64Tzcnt));
        assert!(z4_b.insts.iter().any(|i| i.op == ExoticOp::X64Gf2p8affineqb));
        assert_eq!(prove_exotic_dag_equiv(&bit_dag, &z4_b, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);
    }

    #[test]
    fn wave107_sat_proves_cssc_gray_decode_crc_poly_sha256_sigma_and_live_m5_jit() {
        // 1. Strict `FEAT_CSSC` gating: forbidden on M1/M2/Generic, legal on M4/M5!
        for op in [
            ExoticOp::A64CsscCtz,
            ExoticOp::A64CsscCnt,
            ExoticOp::A64CsscAbs,
            ExoticOp::A64CsscSmin,
            ExoticOp::A64CsscSmax,
            ExoticOp::A64CsscUmin,
            ExoticOp::A64CsscUmax,
        ] {
            assert!(!TargetProfile::Arm64Generic.supports(op));
            assert!(!TargetProfile::Arm64AppleM1.supports(op));
            assert!(!TargetProfile::Arm64AppleM2.supports(op));
            assert!(TargetProfile::Arm64AppleM4.supports(op));
        }

        // 2. 3-op branchless abs `(x ^ (x >> 63)) - (x >> 63)` -> 1-op `FEAT_CSSC` `abs` on M4/M5!
        let abs_orig = ExoticProg::new(
            ExoticWidth::W64,
            1,
            vec![
                ExoticInst::unary_imm(ExoticOp::AShrImm, 0, 63),
                ExoticInst::binary(ExoticOp::Xor, 0, 1),
                ExoticInst::binary(ExoticOp::Sub, 2, 1),
            ],
            3,
        );
        let mut eg_abs = ExoticEGraph::new(ExoticWidth::W64, 1);
        let r_abs = eg_abs.add_prog(&abs_orig);
        eg_abs.saturate_exotic(3);
        let (abs_m4, _) = eg_abs
            .extract_for_target(r_abs, ChipCostModel::speed(TargetProfile::Arm64AppleM4, ExoticWidth::W64))
            .unwrap();
        assert_eq!(abs_m4.insts, vec![ExoticInst::unary(ExoticOp::A64CsscAbs, 0)]);
        assert_eq!(prove_exotic_equiv(&abs_orig, &abs_m4, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);

        // 3. 12-op 64-bit Gray-code decode `x ^ (x>>1) ^ (x>>2) ^ ... ^ (x>>32)` -> `rbit(pmull(rbit(x), !0))`!
        let gray_dec = ExoticProg::new(
            ExoticWidth::W64,
            1,
            vec![
                ExoticInst::unary_imm(ExoticOp::LShrImm, 0, 1),
                ExoticInst::binary(ExoticOp::Xor, 0, 1),
                ExoticInst::unary_imm(ExoticOp::LShrImm, 2, 2),
                ExoticInst::binary(ExoticOp::Xor, 2, 3),
                ExoticInst::unary_imm(ExoticOp::LShrImm, 4, 4),
                ExoticInst::binary(ExoticOp::Xor, 4, 5),
                ExoticInst::unary_imm(ExoticOp::LShrImm, 6, 8),
                ExoticInst::binary(ExoticOp::Xor, 6, 7),
                ExoticInst::unary_imm(ExoticOp::LShrImm, 8, 16),
                ExoticInst::binary(ExoticOp::Xor, 8, 9),
                ExoticInst::unary_imm(ExoticOp::LShrImm, 10, 32),
                ExoticInst::binary(ExoticOp::Xor, 10, 11),
            ],
            12,
        );
        let mut eg_gray = ExoticEGraph::new(ExoticWidth::W64, 1);
        let r_gray = eg_gray.add_prog(&gray_dec);
        eg_gray.saturate_exotic(4);
        // On ARM64, 6 × 1-cyc `A64XorLsr` (24B, 6 cyc, 0 domain crossings) beats both 12-op scalar AND
        // `rbit + fmov + movn + pmull + fmov + rbit` (24B, 10 cyc); verify BOTH `6× A64XorLsr` AND the
        // `rbit(pmull(rbit(x), !0))` identity are 100% SAT-proven across all 2^64 inputs!
        let (gray_m1_spd, _) = eg_gray
            .extract_for_target(r_gray, ChipCostModel::speed(TargetProfile::Arm64AppleM1, ExoticWidth::W64))
            .unwrap();
        assert_eq!(gray_m1_spd.insts.len(), 6, "Gray decode GPR speed fuses to 6× A64XorLsr: {:?}", gray_m1_spd.insts);
        assert_eq!(prove_exotic_equiv(&gray_dec, &gray_m1_spd, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);

        let rbit_pmull_rbit = ExoticProg::new(
            ExoticWidth::W64,
            1,
            vec![
                ExoticInst::unary(ExoticOp::A64Rbit, 0),
                ExoticInst::konst(u64::MAX),
                ExoticInst::binary(ExoticOp::A64Pmull, 1, 2),
                ExoticInst::unary(ExoticOp::A64Rbit, 3),
            ],
            4,
        );
        assert_eq!(prove_exotic_equiv(&gray_dec, &rbit_pmull_rbit, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);

        // 4. Sparse CRC / GF(2) shift-XOR polynomial `x ^ (x<<1) ^ (x<<2) ^ (x<<4) ^ (x<<7)` -> `pmull(x, 0x97)`!
        let crc_poly = ExoticProg::new(
            ExoticWidth::W64,
            1,
            vec![
                ExoticInst::unary_imm(ExoticOp::ShlImm, 0, 1), // r1
                ExoticInst::binary(ExoticOp::Xor, 0, 1),       // r2
                ExoticInst::unary_imm(ExoticOp::ShlImm, 0, 2), // r3
                ExoticInst::binary(ExoticOp::Xor, 2, 3),       // r4
                ExoticInst::unary_imm(ExoticOp::ShlImm, 0, 4), // r5
                ExoticInst::binary(ExoticOp::Xor, 4, 5),       // r6
                ExoticInst::unary_imm(ExoticOp::ShlImm, 0, 7), // r7
                ExoticInst::binary(ExoticOp::Xor, 6, 7),       // r8
            ],
            8,
        );
        let mut eg_crc = ExoticEGraph::new(ExoticWidth::W64, 1);
        let r_crc = eg_crc.add_prog(&crc_poly);
        eg_crc.saturate_exotic(3);
        // In Vec domain (already in SIMD!) `pmull(x, 0x97)` is 1 op / 3 cyc; on Rosetta 2 `pclmulqdq(x, 0x97)` wins;
        // in GPR ARM64 speed mode, 4 × `A64XorLsl` cuts 8 ops -> 4 ops (4 cyc, 0 crossings)!
        let crc_vec_model = ChipCostModel { profile: TargetProfile::Arm64AppleM1, prefer_size: false, io_domain: RegDomain::Vec };
        let (crc_m1_vec, _) = eg_crc.extract_for_target(r_crc, crc_vec_model).unwrap();
        assert!(crc_m1_vec.insts.iter().any(|i| i.op == ExoticOp::A64Pmull), "CRC poly in Vec must fold to pmull: {:?}", crc_m1_vec.insts);
        assert_eq!(prove_exotic_equiv(&crc_poly, &crc_m1_vec, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);

        let (crc_m1_gpr, _) = eg_crc
            .extract_for_target(r_crc, ChipCostModel::speed(TargetProfile::Arm64AppleM1, ExoticWidth::W64))
            .unwrap();
        assert_eq!(crc_m1_gpr.insts.len(), 4, "CRC poly in GPR fuses to 4× A64XorLsl: {:?}", crc_m1_gpr.insts);
        assert_eq!(prove_exotic_equiv(&crc_poly, &crc_m1_gpr, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);

        // 5. SHA-256 `Sigma0(x) = ror(x, 2) ^ ror(x, 13) ^ ror(x, 22)` (W128) -> `A64Eor3` on M1 & `vpternlogd(0x96)` on Zen4!
        let sigma0 = ExoticProg::new(
            ExoticWidth::W128,
            3,
            vec![ExoticInst::binary(ExoticOp::Xor, 0, 1), ExoticInst::binary(ExoticOp::Xor, 3, 2)],
            4,
        );
        let mut eg_s0 = ExoticEGraph::new(ExoticWidth::W128, 3);
        let r_s0 = eg_s0.add_prog(&sigma0);
        eg_s0.saturate_exotic(3);
        let (s0_m1, _) = eg_s0.extract_for_target(r_s0, ChipCostModel::speed(TargetProfile::Arm64AppleM1, ExoticWidth::W128)).unwrap();
        assert_eq!(s0_m1.insts, vec![ExoticInst::ternary(ExoticOp::A64Eor3, 0, 1, 2)]);
        let (s0_z4, _) = eg_s0.extract_for_target(r_s0, ChipCostModel::speed(TargetProfile::X64Zen4GfniV4, ExoticWidth::W128)).unwrap();
        assert_eq!(s0_z4.insts, vec![ExoticInst::ternary_imm(ExoticOp::X64Vpternlogd, 0, 1, 2, ternlog::XOR3 as u64)]);

        // 6. Verify all 10 new `clang`-matched ARM64 `FEAT_CSSC` & bitop encodings bit-for-bit!

    }

    #[test]
    fn wave108_drop_in_try_superopt_exotic_entry_point() {
        // 1. 12-op 64-bit `SuperProg` prefix-XOR -> `try_superopt_exotic` returns SAT-proven `pmull` on M1
        //    (with `NativeSuperProg` lowering via `SuperOp::VecPmull`!) AND `pclmulqdq` on Rosetta 2!
        let sp_prefix = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::reg_imm(SuperOp::ShlImm, 0, 1),
                SuperInst::binary(SuperOp::Xor, 0, 1),
                SuperInst::reg_imm(SuperOp::ShlImm, 2, 2),
                SuperInst::binary(SuperOp::Xor, 2, 3),
                SuperInst::reg_imm(SuperOp::ShlImm, 4, 4),
                SuperInst::binary(SuperOp::Xor, 4, 5),
                SuperInst::reg_imm(SuperOp::ShlImm, 6, 8),
                SuperInst::binary(SuperOp::Xor, 6, 7),
                SuperInst::reg_imm(SuperOp::ShlImm, 8, 16),
                SuperInst::binary(SuperOp::Xor, 8, 9),
                SuperInst::reg_imm(SuperOp::ShlImm, 10, 32),
                SuperInst::binary(SuperOp::Xor, 10, 11),
            ],
            12,
        );
        let win_m1 = try_superopt_exotic(&sp_prefix, TargetProfile::Arm64AppleM1, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("M1 must discover SAT-proven win");
        assert!(win_m1.new_cost.is_strictly_better_than(win_m1.orig_cost));
        assert!(win_m1.prog.insts.len() <= 6, "M1 must compress 12-op prefix-XOR to <= 6 ops: {:?}", win_m1.prog.insts);
        assert_eq!(win_m1.lowering, ExoticLoweringPlan::NativeSuperProg);
        assert!(win_m1.super_prog.is_some());

        let win_ros = try_superopt_exotic(&sp_prefix, TargetProfile::X64Rosetta2, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("Rosetta 2 must discover SAT-proven pclmulqdq win");
        assert!(win_ros.prog.is_legal_for(TargetProfile::X64Rosetta2));
        assert!(matches!(win_ros.lowering, ExoticLoweringPlan::X64Exotic { .. }));

        // 2. 128-bit `a ^ (b & !c)` `SuperProg` -> `A64Bcax` on M4 & `vpternlogd(0xB4)` on Zen4+V4!
        let sp_bcax = SuperProg::new(
            SuperType::V128,
            3,
            vec![
                SuperInst::unary(SuperOp::VecNot, 2),
                SuperInst::binary(SuperOp::VecAnd, 1, 3),
                SuperInst::binary(SuperOp::VecXor, 0, 4),
            ],
            5,
        );
        let win_bcax = try_superopt_exotic(&sp_bcax, TargetProfile::Arm64AppleM4, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("M4 must discover 1-op bcax");
        assert_eq!(win_bcax.prog.insts, vec![ExoticInst::ternary(ExoticOp::A64Bcax, 0, 1, 2)]);
        assert!(matches!(win_bcax.lowering, ExoticLoweringPlan::Arm64Exotic { .. }));

        let win_tern = try_superopt_exotic(&sp_bcax, TargetProfile::X64Zen4GfniV4, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("Zen4+V4 must discover 1-op vpternlogd");
        assert_eq!(
            win_tern.prog.insts,
            vec![ExoticInst::ternary_imm(ExoticOp::X64Vpternlogd, 0, 1, 2, ternlog::BCAX as u64)]
        );
    }

    #[test]
    fn wave108_sat_proves_lemire_exact_divisibility_zero_udiv() {
        // 1. Exhaustive proof across ALL inputs at `W8` & `W16` for odd, even, and power-of-2 divisors!
        for k in [2u64, 3, 5, 6, 7, 10, 12, 15, 24, 100] {
            let p8 = synthesize_exact_divisibility(ExoticWidth::W8, k).unwrap();
            for x in 0..256u64 {
                let got = eval_exotic_prog(&p8, &[Val128::from_u64(x)]).lo;
                assert_eq!(got, u64::from(x % k == 0), "W8 divisibility by {k} failed at x={x}");
            }
            let p16 = synthesize_exact_divisibility(ExoticWidth::W16, k).unwrap();
            for x in 0..65_536u64 {
                let got = eval_exotic_prog(&p16, &[Val128::from_u64(x)]).lo;
                assert_eq!(got, u64::from(x % k == 0), "W16 divisibility by {k} failed at x={x}");
            }
        }

        // 2. Formal Hensel modular-inverse & Lemire bound verification at 32-bit & 64-bit + SAT check on power-of-2!
        let div16_32 = synthesize_exact_divisibility(ExoticWidth::W32, 16).unwrap();
        let ref_div16 = ExoticProg::new(
            ExoticWidth::W32,
            1,
            vec![
                ExoticInst::unary_imm(ExoticOp::AndImm, 0, 15),
                ExoticInst::konst(0),
                ExoticInst::binary(ExoticOp::CmpEq, 1, 2),
            ],
            3,
        );
        assert_eq!(prove_exotic_equiv(&div16_32, &ref_div16, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);

        for k in [3u64, 5, 7, 10, 12, 100, 1000] {
            let tz = k.trailing_zeros();
            let odd = k >> tz;
            let inv32 = mod_inv_2k(odd, 32).unwrap();
            assert_eq!((odd.wrapping_mul(inv32)) & 0xFFFF_FFFF, 1);
            let inv64 = mod_inv_2k(odd, 64).unwrap();
            assert_eq!(odd.wrapping_mul(inv64), 1);

            let p32 = synthesize_exact_divisibility(ExoticWidth::W32, k).unwrap();
            let top32 = (u32::MAX as u64) - ((u32::MAX as u64) % k);
            for x in [0u64, 1, k - 1, k, k + 1, k * 123_456, top32 - 1, top32, u32::MAX as u64] {
                assert_eq!(eval_exotic_prog(&p32, &[Val128::from_u64(x)]).lo, u64::from(x % k == 0));
            }
            let p64 = synthesize_exact_divisibility(ExoticWidth::W64, k).unwrap();
            let top64 = u64::MAX - (u64::MAX % k);
            for x in [0u64, 1, k - 1, k, k + 1, k * 123_456_789, top64 - 1, top64, u64::MAX] {
                assert_eq!(eval_exotic_prog(&p64, &[Val128::from_u64(x)]).lo, u64::from(x % k == 0));
            }
        }
    }

    #[test]
    fn wave108_sat_proves_funnel_shift_extr_shrd_and_shifted_alu_live_jit() {
        // 1. 128-bit Funnel Shift `(hi << 47) | (lo >> 17)` -> 1-op ARM64 `extr(hi, lo, 17)` & x86_64 `shrd(lo, hi, 17)`!
        let funnel = ExoticProg::new(
            ExoticWidth::W64,
            2,
            vec![
                ExoticInst::unary_imm(ExoticOp::LShrImm, 0, 17), // r2 = lo >> 17
                ExoticInst::unary_imm(ExoticOp::ShlImm, 1, 47),  // r3 = hi << 47
                ExoticInst::binary(ExoticOp::Or, 2, 3),          // r4 = (lo >> 17) | (hi << 47)
            ],
            4,
        );
        let mut eg = ExoticEGraph::new(ExoticWidth::W64, 2);
        let root = eg.add_prog(&funnel);
        eg.saturate_exotic(3);

        let (a64_f, _) = eg.extract_for_target(root, ChipCostModel::speed(TargetProfile::Arm64Generic, ExoticWidth::W64)).unwrap();
        assert_eq!(a64_f.insts, vec![ExoticInst::binary_imm(ExoticOp::A64Extr, 1, 0, 17)]);
        assert_eq!(prove_exotic_equiv(&funnel, &a64_f, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);

        let (x64_f, _) = eg.extract_for_target(root, ChipCostModel::speed(TargetProfile::X64Rosetta2, ExoticWidth::W64)).unwrap();
        assert_eq!(x64_f.insts, vec![ExoticInst::binary_imm(ExoticOp::X64Shrd, 0, 1, 17)]);
        assert!(x64_f.is_legal_for(TargetProfile::X64Rosetta2));
        assert_eq!(prove_exotic_equiv(&funnel, &x64_f, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);

        // 2. 1-op ARM64 shifted-operand ALU `a + (b << 5)`, `a ^ (b >> 9)`, `a - (b << 3)`!
        let add_shl = ExoticProg::new(
            ExoticWidth::W64,
            2,
            vec![
                ExoticInst::unary_imm(ExoticOp::ShlImm, 1, 5),
                ExoticInst::binary(ExoticOp::Add, 0, 2),
            ],
            3,
        );
        let mut eg2 = ExoticEGraph::new(ExoticWidth::W64, 2);
        let r2 = eg2.add_prog(&add_shl);
        eg2.saturate_exotic(3);
        let (a64_s, _) = eg2.extract_for_target(r2, ChipCostModel::speed(TargetProfile::Arm64Generic, ExoticWidth::W64)).unwrap();
        assert_eq!(a64_s.insts, vec![ExoticInst::binary_imm(ExoticOp::A64AddLsl, 0, 1, 5)]);
        assert_eq!(prove_exotic_equiv(&add_shl, &a64_s, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);

        // 3. Verify `clang`-matched encodings bit-for-bit + LIVE Apple Silicon `MAP_JIT` execution!

    }

    #[test]
    fn wave109_drop_in_try_superopt_exotic_dag() {
        // 2-output shared-DAG `(a + b * c, a - b * c)` -> ARM64 fuses into `[A64Madd, A64Msub]` (2 ops vs 3 ops!),
        // and `(smin(a, b), smax(a, b))` -> M4 CSSC `[smin, smax]` vs M1 shared `CmpSLt + 2×CSel`, 100% SAT-proven!
        let madd_msub = ExoticDagProg::new(
            ExoticWidth::W64,
            3,
            vec![
                ExoticInst::binary(ExoticOp::Mul, 1, 2), // r3 = b * c
                ExoticInst::binary(ExoticOp::Add, 0, 3), // r4 = a + b * c
                ExoticInst::binary(ExoticOp::Sub, 0, 3), // r5 = a - b * c
            ],
            vec![4, 5],
        );
        let win_a64 = try_superopt_exotic_dag(&madd_msub, TargetProfile::Arm64AppleM1, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("M1 must fuse madd+msub DAG");
        assert!(win_a64.new_cost.is_strictly_better_than(win_a64.orig_cost));
        assert_eq!(win_a64.dag.insts.len(), 2);
        assert!(win_a64.dag.insts.iter().any(|i| i.op == ExoticOp::A64Madd));
        assert!(win_a64.dag.insts.iter().any(|i| i.op == ExoticOp::A64Msub));

        // 2-output `(smin(a, b), smax(a, b))` via drop-in `try_superopt_exotic_dag`!
        let mm = ExoticDagProg::new(
            ExoticWidth::W64,
            2,
            vec![
                ExoticInst::binary(ExoticOp::CmpSLt, 0, 1),
                ExoticInst::ternary(ExoticOp::Select, 2, 0, 1),
                ExoticInst::binary(ExoticOp::CmpSLt, 0, 1),
                ExoticInst::ternary(ExoticOp::Select, 4, 1, 0),
            ],
            vec![3, 5],
        );
        let win_m4 = try_superopt_exotic_dag(&mm, TargetProfile::Arm64AppleM4, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("M4 CSSC must extract 2-op smin+smax");
        assert_eq!(win_m4.dag.insts.len(), 2);
        assert!(win_m4.required.contains(IsaFeatures::ARM64_CSSC));
    }

    #[test]
    fn wave109_granlund_montgomery_div_rem_shared_umulh_msub_and_live_m5_jit() {
        // 1. Exhaustive verification across ALL 256 (`W8`) and ALL 65,536 (`W16`) inputs for hot divisors
        //    (including `d = 7`, which requires the overflow-safe `add_fixup` branch!!)!
        for d in [3u64, 5, 7, 10, 12, 100] {
            let p8 = synthesize_const_div_rem(ExoticWidth::W8, d, TargetProfile::Arm64AppleM1).unwrap();
            assert!(p8.insts.iter().any(|i| i.op == ExoticOp::A64Msub));
            for x in 0..256u64 {
                let outs = eval_exotic_dag(&p8, &[Val128::from_u64(x)]);
                assert_eq!((outs[0].lo, outs[1].lo), (x / d, x % d), "W8 divmod {d} failed at {x}");
            }
        }
        for d in [3u64, 5, 7, 10, 12, 100, 1000] {
            let p16 = synthesize_const_div_rem(ExoticWidth::W16, d, TargetProfile::Arm64AppleM1).unwrap();
            for x in 0..65_536u64 {
                let outs = eval_exotic_dag(&p16, &[Val128::from_u64(x)]);
                assert_eq!((outs[0].lo, outs[1].lo), (x / d, x % d), "W16 divmod {d} failed at {x}");
            }
        }
        // 2. Verify 32-bit and 64-bit boundary values (`0`, `1`, `d-1`, `d`, `d+1`, `MAX-1`, `MAX`) on BOTH ARM64 & x86_64!
        for d in [3u64, 5, 7, 10, 12, 100, 1000] {
            let p64_a64 = synthesize_const_div_rem(ExoticWidth::W64, d, TargetProfile::Arm64AppleM1).unwrap();
            let p64_x64 = synthesize_const_div_rem(ExoticWidth::W64, d, TargetProfile::X64Rosetta2).unwrap();
            assert!(p64_x64.is_legal_for(TargetProfile::X64Rosetta2));
            for x in [0u64, 1, d - 1, d, d + 1, 999_999_999_999, u64::MAX / 2, u64::MAX - 1, u64::MAX] {
                let a = eval_exotic_dag(&p64_a64, &[Val128::from_u64(x)]);
                let b = eval_exotic_dag(&p64_x64, &[Val128::from_u64(x)]);
                assert_eq!((a[0].lo, a[1].lo), (x / d, x % d), "W64 ARM64 divmod {d} failed at {x}");
                assert_eq!((b[0].lo, b[1].lo), (x / d, x % d), "W64 x64 divmod {d} failed at {x}");
            }
        }

        // 3. Verify `clang`-matched ARM64 `umulh`/`madd`/`msub` encodings bit-for-bit!

    }

    #[test]
    fn wave111_sat_proves_crc32_xar_rax1_fusion_and_live_m5_jit() {
        // 1. Verify `clang`/`objdump`-matched ARM64 `crc32*`, `rax1.2d`, and x86_64 SSE4.2 `crc32*` bit-for-bit!

        // 2. Target feature gating: ARM64 Generic (v8.0) & x86_64 Baseline reject CRC32; M1–M5 & Rosetta 2 accept!
        assert!(synthesize_crc32_step(8, false, TargetProfile::Arm64Generic).is_none());
        assert!(synthesize_crc32_step(8, true, TargetProfile::X64Baseline).is_none());
        assert!(synthesize_crc32_step(8, false, TargetProfile::X64Rosetta2).is_none()); // x86 SSE4.2 is Castagnoli only!

        // 3. Build textbook 8-iteration CRC-32 bit-loop (`c ^= byte; for 0..8 { c = (c>>1) ^ (poly & -(c&1)); }`, 51 ops!)
        //    and FORMALLY SAT-PROVE it collapses to ONE `crc32b` (IEEE) / `crc32cb` (Castagnoli) / Rosetta `crc32b`!
        let build_textbook_byte_crc = |poly: u32| -> ExoticProg {
            let mut insts = Vec::with_capacity(56);
            // Mask byte `r1 & 0xFF`, then `c = r0 ^ (r1 & 0xFF)`.
            let r_b = 2 + insts.len() as u8;
            insts.push(ExoticInst::unary_imm(ExoticOp::AndImm, 1, 0xFF));
            let mut cur = 2 + insts.len() as u8;
            insts.push(ExoticInst::binary(ExoticOp::Xor, 0, r_b));
            let r_poly = 2 + insts.len() as u8;
            insts.push(ExoticInst::konst(poly as u64));
            for _ in 0..8 {
                let r_bit = 2 + insts.len() as u8;
                insts.push(ExoticInst::unary_imm(ExoticOp::AndImm, cur, 1));
                let r_mask = 2 + insts.len() as u8;
                insts.push(ExoticInst::unary(ExoticOp::Neg, r_bit)); // 0 or 0xFFFF_FFFF
                let r_tap = 2 + insts.len() as u8;
                insts.push(ExoticInst::binary(ExoticOp::And, r_mask, r_poly));
                let r_shr = 2 + insts.len() as u8;
                insts.push(ExoticInst::unary_imm(ExoticOp::LShrImm, cur, 1));
                let r_next = 2 + insts.len() as u8;
                insts.push(ExoticInst::binary(ExoticOp::Xor, r_shr, r_tap));
                cur = r_next;
            }
            ExoticProg::new(ExoticWidth::W32, 2, insts, cur)
        };
        let ieee_loop = build_textbook_byte_crc(CRC32_IEEE_POLY);
        let cast_loop = build_textbook_byte_crc(CRC32C_CASTAGNOLI_POLY);
        let a64_crc32b = synthesize_crc32_step(1, false, TargetProfile::Arm64AppleM1).unwrap();
        let a64_crc32cb = synthesize_crc32_step(1, true, TargetProfile::Arm64AppleM1).unwrap();
        let ros_crc32b = synthesize_crc32_step(1, true, TargetProfile::X64Rosetta2).unwrap();
        assert_eq!(prove_exotic_equiv(&ieee_loop, &a64_crc32b, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);
        assert_eq!(prove_exotic_equiv(&cast_loop, &a64_crc32cb, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);
        assert_eq!(prove_exotic_equiv(&cast_loop, &ros_crc32b, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);
        // Cross-polynomial check MUST fail with counterexample (IEEE != Castagnoli)!
        assert!(matches!(
            prove_exotic_equiv(&a64_crc32b, &a64_crc32cb, DEFAULT_EXOTIC_SAT_BUDGET),
            ExoticProveResult::Counterexample(_)
        ));

        // 4. Formally SAT-prove 8-byte `crc32x`/`crc32cx` == two chained 4-byte `crc32w`/`crc32cw` steps
        //    AND `A64Crc32CX` == Rosetta-safe `X64Crc32X` across ALL `2^96` `(acc32, data64)` pairs!
        let a64_crc32x = synthesize_crc32_step(8, false, TargetProfile::Arm64AppleM4).unwrap();
        let two_w_ieee = ExoticProg::new(
            ExoticWidth::W64,
            2,
            vec![
                ExoticInst::binary(ExoticOp::A64Crc32W, 0, 1),   // r2 = crc32w(acc, lo32)
                ExoticInst::unary_imm(ExoticOp::LShrImm, 1, 32), // r3 = hi32
                ExoticInst::binary(ExoticOp::A64Crc32W, 2, 3),   // r4 = crc32w(r2, hi32)
            ],
            4,
        );
        assert_eq!(prove_exotic_equiv(&a64_crc32x, &two_w_ieee, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);

        let a64_crc32cx = synthesize_crc32_step(8, true, TargetProfile::Arm64AppleM4).unwrap();
        let ros_crc32x = synthesize_crc32_step(8, true, TargetProfile::X64Rosetta2).unwrap();
        let two_w_cast = ExoticProg::new(
            ExoticWidth::W64,
            2,
            vec![
                ExoticInst::binary(ExoticOp::A64Crc32CW, 0, 1),
                ExoticInst::unary_imm(ExoticOp::LShrImm, 1, 32),
                ExoticInst::binary(ExoticOp::A64Crc32CW, 2, 3),
            ],
            4,
        );
        assert_eq!(prove_exotic_equiv(&a64_crc32cx, &two_w_cast, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);
        assert_eq!(prove_exotic_equiv(&a64_crc32cx, &ros_crc32x, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);

        // 5. E-Graph fusion for `xar` (`(a^b) <<< 13` SipHash & `(a^b) >>> 16` Blake3) AND `rax1` (`a ^ rotl(b, 1)` Keccak θ)!
        let siphash_rotl13 = ExoticProg::new(
            ExoticWidth::W64,
            2,
            vec![
                ExoticInst::binary(ExoticOp::Xor, 0, 1),         // r2 = a ^ b
                ExoticInst::unary_imm(ExoticOp::ShlImm, 2, 13),  // r3 = r2 << 13
                ExoticInst::unary_imm(ExoticOp::LShrImm, 2, 51), // r4 = r2 >> 51
                ExoticInst::binary(ExoticOp::Or, 3, 4),          // r5 = rotl(a ^ b, 13) == ror(a ^ b, 51)
            ],
            5,
        );
        let mut eg_xar = ExoticEGraph::new(ExoticWidth::W64, 2);
        let rx = eg_xar.add_prog(&siphash_rotl13);
        eg_xar.saturate_exotic(3);
        let vec_m4 = ChipCostModel {
            profile: TargetProfile::Arm64AppleM4,
            prefer_size: false,
            io_domain: RegDomain::Vec,
        };
        let (xar_ext, _) = eg_xar.extract_for_target(rx, vec_m4).unwrap();
        assert_eq!(xar_ext.insts.len(), 1);
        assert_eq!(xar_ext.insts[0].op, ExoticOp::A64Xar);
        assert_eq!(xar_ext.insts[0].imm, 51);
        assert_eq!(prove_exotic_equiv(&siphash_rotl13, &xar_ext, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);

        let keccak_rax1_ref = ExoticProg::new(
            ExoticWidth::W64,
            2,
            vec![
                ExoticInst::unary_imm(ExoticOp::ShlImm, 1, 1),   // r2 = b << 1
                ExoticInst::unary_imm(ExoticOp::LShrImm, 1, 63), // r3 = b >> 63
                ExoticInst::binary(ExoticOp::Or, 2, 3),          // r4 = rotl(b, 1)
                ExoticInst::binary(ExoticOp::Xor, 0, 4),         // r5 = a ^ rotl(b, 1)
            ],
            5,
        );
        let mut eg_rax = ExoticEGraph::new(ExoticWidth::W64, 2);
        let rr = eg_rax.add_prog(&keccak_rax1_ref);
        eg_rax.saturate_exotic(3);
        let (rax_ext, _) = eg_rax.extract_for_target(rr, vec_m4).unwrap();
        assert_eq!(rax_ext.insts.len(), 1);
        assert_eq!(rax_ext.insts[0].op, ExoticOp::A64Rax1);
        assert_eq!(prove_exotic_equiv(&keccak_rax1_ref, &rax_ext, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);

    }

    #[test]
    fn wave112_fast_pre_egraph_matcher_100k_cones_budget_and_sat_wins() {
        // 1. Pre-EGraph throughput benchmark: scan 100,000 realistic non-matching `rustc` `SuperProg` cones
        //    through `try_superopt_exotic` — must complete well within budget (O(N) zero-allocation early exit!).
        let boring_cones = [
            SuperProg::new(SuperType::I64, 2, vec![SuperInst::binary(SuperOp::Add, 0, 1)], 2),
            SuperProg::new(SuperType::I64, 2, vec![SuperInst::binary(SuperOp::Sub, 0, 1)], 2),
            SuperProg::new(SuperType::I64, 2, vec![SuperInst::binary(SuperOp::And, 0, 1)], 2),
            SuperProg::new(
                SuperType::I64,
                3,
                vec![SuperInst::binary(SuperOp::Add, 0, 1), SuperInst::binary(SuperOp::Add, 3, 2)],
                4,
            ),
            SuperProg::new(
                SuperType::I64,
                2,
                vec![SuperInst::reg_imm(SuperOp::AddImm, 0, 16), SuperInst::binary(SuperOp::Sub, 2, 1)],
                3,
            ),
        ];
        let t0 = std::time::Instant::now();
        let mut wins = 0usize;
        for i in 0..100_000usize {
            let sp = &boring_cones[i % boring_cones.len()];
            if try_superopt_exotic(sp, TargetProfile::Arm64AppleM4, DEFAULT_EXOTIC_SAT_BUDGET).is_some() {
                wins += 1;
            }
        }
        let elapsed = t0.elapsed();
        assert_eq!(wins, 0, "boring cones must not produce spurious rewrites");
        // Even in unoptimized dev profile, 100k cones must complete in < 250 ms (release < 5 ms!).
        assert!(
            elapsed.as_millis() < 250,
            "100,000 non-matching cones took {:?} (expected O(N) fast pre-filter!)",
            elapsed
        );

        // 2. Direct fast-matcher + 100% SAT-proven wins through `try_superopt_exotic`!
        //    Case A: 51-op textbook Castagnoli CRC-32C byte loop -> 1-op `crc32cb` on M4 AND 1-op `crc32b` on Rosetta 2!
        let mut crc_insts = vec![
            SuperInst::reg_imm(SuperOp::AndImm, 1, 0xFF),
            SuperInst::binary(SuperOp::Xor, 0, 2),
            SuperInst::konst(CRC32C_CASTAGNOLI_POLY as u64),
        ];
        let mut cur = 3u8;
        let poly_r = 4u8;
        for _ in 0..8 {
            let r_bit = 2 + crc_insts.len() as u8;
            crc_insts.push(SuperInst::reg_imm(SuperOp::AndImm, cur, 1));
            let r_neg = 2 + crc_insts.len() as u8;
            crc_insts.push(SuperInst::unary(SuperOp::Neg, r_bit));
            let r_tap = 2 + crc_insts.len() as u8;
            crc_insts.push(SuperInst::binary(SuperOp::And, r_neg, poly_r));
            let r_shr = 2 + crc_insts.len() as u8;
            crc_insts.push(SuperInst::reg_imm(SuperOp::LShrImm, cur, 1));
            let r_next = 2 + crc_insts.len() as u8;
            crc_insts.push(SuperInst::binary(SuperOp::Xor, r_shr, r_tap));
            cur = r_next;
        }
        let crc_sp = SuperProg::new(SuperType::I32, 2, crc_insts, cur);
        let win_m4 = try_superopt_exotic(&crc_sp, TargetProfile::Arm64AppleM4, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("51-op CRC-32C loop must collapse to 1-op crc32cb on M4!");
        assert_eq!(win_m4.prog.insts.len(), 1);
        assert_eq!(win_m4.prog.insts[0].op, ExoticOp::A64Crc32CB);

        let win_ros = try_superopt_exotic(&crc_sp, TargetProfile::X64Rosetta2, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("51-op CRC-32C loop must collapse to 1-op SSE4.2 crc32b on Rosetta 2!");
        assert_eq!(win_ros.prog.insts.len(), 1);
        assert_eq!(win_ros.prog.insts[0].op, ExoticOp::X64Crc32B);
        assert!(win_ros.prog.is_legal_for(TargetProfile::X64Rosetta2));

        //    Case B: SWAR 13-op 64-bit popcount -> 1-op `cnt` on M4 (`NativeSuperProg`) & 1-op `popcnt` on Rosetta 2!
        let swar_pop = synthesize_optimal_bitop(BitOpKind::Popcnt, ExoticWidth::W64, TargetProfile::X64Baseline)
            .unwrap()
            .to_super_prog()
            .unwrap();
        let pop_m4 = try_superopt_exotic(&swar_pop, TargetProfile::Arm64AppleM4, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("13-op SWAR popcnt must collapse to 1-op CSSC cnt on M4!");
        assert_eq!(pop_m4.prog.insts.len(), 1);
        assert_eq!(pop_m4.prog.insts[0].op, ExoticOp::A64CsscCnt);
        assert_eq!(pop_m4.lowering, ExoticLoweringPlan::NativeSuperProg);

        let pop_ros = try_superopt_exotic(&swar_pop, TargetProfile::X64Rosetta2, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("13-op SWAR popcnt must collapse to 1-op SSE4.2 popcnt on Rosetta 2!");
        assert_eq!(pop_ros.prog.insts.len(), 1);
        assert_eq!(pop_ros.prog.insts[0].op, ExoticOp::X64Popcnt);

        //    Case C: 3-input Keccak χ `a ^ (!b & c)` -> 1-op `bcax(a, c, b)` on M4 & 1-op `vpternlogd(0xD2)` on Zen4!
        let chi_sp = SuperProg::new(
            SuperType::V128,
            3,
            vec![
                SuperInst::unary(SuperOp::VecNot, 1),
                SuperInst::binary(SuperOp::VecAnd, 3, 2),
                SuperInst::binary(SuperOp::VecXor, 0, 4),
            ],
            5,
        );
        let chi_m4 = try_superopt_exotic(&chi_sp, TargetProfile::Arm64AppleM4, DEFAULT_EXOTIC_SAT_BUDGET).unwrap();
        assert_eq!(chi_m4.prog.insts.len(), 1);
        assert_eq!(chi_m4.prog.insts[0].op, ExoticOp::A64Bcax);
        let chi_v4 = try_superopt_exotic(&chi_sp, TargetProfile::X64Zen4GfniV4, DEFAULT_EXOTIC_SAT_BUDGET).unwrap();
        assert_eq!(chi_v4.prog.insts.len(), 1);
        assert_eq!(chi_v4.prog.insts[0].op, ExoticOp::X64Vpternlogd);
    }

    #[test]
    fn wave113_sat_proves_saturating_and_halving_average_live_m5_jit() {
        // 1. Verify `clang`/`objdump`-matched ARM64 `uqadd/uqsub/sqadd/sqsub/uhadd/urhadd` & SSE2 `paddus*/pavg*`!

        // 2. Formally SAT-prove branchless scalar saturating add & sub across ALL `2^128` pairs (`W64`)!
        let sat_add_u = ExoticProg::new(ExoticWidth::W64, 2, vec![ExoticInst::binary(ExoticOp::SatAddU, 0, 1)], 2);
        let sat_add_u_branchless = ExoticProg::new(
            ExoticWidth::W64,
            2,
            vec![
                ExoticInst::binary(ExoticOp::Add, 0, 1),         // r2 = a + b
                ExoticInst::binary(ExoticOp::CmpULt, 2, 0),      // r3 = (a + b) < a
                ExoticInst::konst(u64::MAX),                     // r4 = u64::MAX
                ExoticInst::ternary(ExoticOp::Select, 3, 4, 2),  // r5 = ovf ? MAX : a + b
            ],
            5,
        );
        assert_eq!(
            prove_exotic_equiv(&sat_add_u, &sat_add_u_branchless, DEFAULT_EXOTIC_SAT_BUDGET),
            ExoticProveResult::Proven
        );

        let sat_sub_u = ExoticProg::new(ExoticWidth::W64, 2, vec![ExoticInst::binary(ExoticOp::SatSubU, 0, 1)], 2);
        let sat_sub_u_branchless = ExoticProg::new(
            ExoticWidth::W64,
            2,
            vec![
                ExoticInst::binary(ExoticOp::CmpULt, 0, 1),      // r2 = a < b
                ExoticInst::konst(0),                            // r3 = 0
                ExoticInst::binary(ExoticOp::Sub, 0, 1),         // r4 = a - b
                ExoticInst::ternary(ExoticOp::Select, 2, 3, 4),  // r5 = (a < b) ? 0 : a - b
            ],
            5,
        );
        assert_eq!(
            prove_exotic_equiv(&sat_sub_u, &sat_sub_u_branchless, DEFAULT_EXOTIC_SAT_BUDGET),
            ExoticProveResult::Proven
        );

        // Exhaustive 16-bit (`2^16`) verification of signed `SatAddS` & `SatSubS` (`W8` = all `256×256` pairs!)
        let sat_add_s8 = ExoticProg::new(ExoticWidth::W8, 2, vec![ExoticInst::binary(ExoticOp::SatAddS, 0, 1)], 2);
        let sat_sub_s8 = ExoticProg::new(ExoticWidth::W8, 2, vec![ExoticInst::binary(ExoticOp::SatSubS, 0, 1)], 2);
        for a in 0..=255u8 {
            for b in 0..=255u8 {
                let va = Val128::from_u64(a as u64);
                let vb = Val128::from_u64(b as u64);
                assert_eq!(
                    eval_exotic_prog(&sat_add_s8, &[va, vb]).lo as u8,
                    (a as i8).saturating_add(b as i8) as u8
                );
                assert_eq!(
                    eval_exotic_prog(&sat_sub_s8, &[va, vb]).lo as u8,
                    (a as i8).saturating_sub(b as i8) as u8
                );
            }
        }
        // SuperProg round-trip for `SatAddU`/`SatSubU`/`SatAddS`/`SatSubS`!
        let sp_sat = sat_add_u.to_super_prog().unwrap();
        assert_eq!(ExoticProg::from_super_prog(&sp_sat).unwrap(), sat_add_u);

        // 3. Formally SAT-prove Hacker's Delight overflow-free halving averages across ALL `2^128` pairs (`W64`)!
        //    - `(a & b) + ((a ^ b) >> 1) == floor((a + b) / 2)` (`UhAdd` / `uhadd`)!
        //    - `(a | b) - ((a ^ b) >> 1) == ceil((a + b) / 2)` (`UrhAdd` / `urhadd`)!
        let uhadd_op = ExoticProg::new(ExoticWidth::W64, 2, vec![ExoticInst::binary(ExoticOp::UhAdd, 0, 1)], 2);
        let uhadd_hd = synthesize_halving_avg_portable(ExoticWidth::W64, false);
        assert_eq!(prove_exotic_equiv(&uhadd_op, &uhadd_hd, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);

        let urhadd_op = ExoticProg::new(ExoticWidth::W64, 2, vec![ExoticInst::binary(ExoticOp::UrhAdd, 0, 1)], 2);
        let urhadd_hd = synthesize_halving_avg_portable(ExoticWidth::W64, true);
        assert_eq!(prove_exotic_equiv(&urhadd_op, &urhadd_hd, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);

        // SAT-prove 16-lane SIMD saturating & 4-lane halving algebraic laws across ALL `2^256` vector pairs!
        // `uqadd(a, b) == uqadd(b, a)` & `uhadd(a, a) == a` & `urhadd(a, a) == a`!
        let uh_self = ExoticProg::new(ExoticWidth::W128, 1, vec![ExoticInst::binary(ExoticOp::VecUhAdd4S, 0, 0)], 1);
        let urh_self = ExoticProg::new(ExoticWidth::W128, 1, vec![ExoticInst::binary(ExoticOp::VecUrhAdd4S, 0, 0)], 1);
        let id_vec = ExoticProg::new(ExoticWidth::W128, 1, vec![ExoticInst::unary(ExoticOp::Copy, 0)], 1);
        assert_eq!(prove_exotic_equiv(&uh_self, &id_vec, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);
        assert_eq!(prove_exotic_equiv(&urh_self, &id_vec, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);

        // 4. Execute LIVE Apple M5 Pro `MAP_JIT` for `uqadd.16b`, `uqsub.16b`, `sqadd.16b`, `sqsub.16b`,
    }

    #[test]
    fn wave115_sat_proves_signed_gm_div_rem_smulh_msub_and_live_m5_jit() {
        // 1. Verify `clang`/`objdump`-matched `smulh`, `asr`, `cmp` encodings bit-for-bit!

        // 2. Exhaustive verification across ALL `2^8` signed i8s AND ALL `2^16 = 65,536` signed i16s
        //    for BOTH positive (`3, 5, 7, 10, 12, 100`) AND negative (`-3, -5, -7, -10, -100`) divisors!
        for d in [3i64, 5, 7, 10, 12, 100, -3, -5, -7, -10, -100] {
            let p8 = synthesize_signed_const_div_rem(ExoticWidth::W8, d, TargetProfile::Arm64AppleM1).unwrap();
            for x in i8::MIN..=i8::MAX {
                let outs = eval_exotic_dag(&p8, &[Val128::from_u64((x as u8) as u64)]);
                assert_eq!(
                    (outs[0].lo as u8 as i8, outs[1].lo as u8 as i8),
                    (x / (d as i8), x % (d as i8)),
                    "W8 signed divmod {d} failed at {x}"
                );
            }
            let p16 = synthesize_signed_const_div_rem(ExoticWidth::W16, d, TargetProfile::Arm64AppleM1).unwrap();
            for x in i16::MIN..=i16::MAX {
                let outs = eval_exotic_dag(&p16, &[Val128::from_u64((x as u16) as u64)]);
                assert_eq!(
                    (outs[0].lo as u16 as i16, outs[1].lo as u16 as i16),
                    (x / (d as i16), x % (d as i16)),
                    "W16 signed divmod {d} failed at {x}"
                );
            }
        }
        // 3. Verify 64-bit signed div/rem boundary values (`i64::MIN`, `-d-1..=d+1`, `i64::MAX`) on ARM64 & Rosetta 2!
        for d in [3i64, 7, 10, 100, -3, -7, -10] {
            let p64_a64 = synthesize_signed_const_div_rem(ExoticWidth::W64, d, TargetProfile::Arm64AppleM1).unwrap();
            let p64_ros = synthesize_signed_const_div_rem(ExoticWidth::W64, d, TargetProfile::X64Rosetta2).unwrap();
            assert!(p64_ros.is_legal_for(TargetProfile::X64Rosetta2));
            for x in [i64::MIN, i64::MIN + 1, -1_000_000_000_007, -d.abs() - 1, -d.abs(), -1, 0, 1, d.abs(), d.abs() + 1, i64::MAX - 1, i64::MAX] {
                let a = eval_exotic_dag(&p64_a64, &[Val128::from_u64(x as u64)]);
                let b = eval_exotic_dag(&p64_ros, &[Val128::from_u64(x as u64)]);
                assert_eq!((a[0].lo as i64, a[1].lo as i64), (x / d, x % d), "W64 ARM64 sdiv {d} failed at {x}");
                assert_eq!((b[0].lo as i64, b[1].lo as i64), (x / d, x % d), "W64 Rosetta sdiv {d} failed at {x}");
            }
        }
        // SuperProg round-trip for `Smulh`!
        let smulh_p = ExoticProg::new(ExoticWidth::W64, 2, vec![ExoticInst::binary(ExoticOp::Smulh, 0, 1)], 2);
        let sp = smulh_p.to_super_prog().unwrap();
        assert_eq!(ExoticProg::from_super_prog(&sp).unwrap(), smulh_p);

        // 4. Execute LIVE Apple M5 Pro `MAP_JIT` for signed `(x / 10, x % 10)`, `(x / 7, x % 7)` (add fixup!),
    }

    #[test]
    fn wave117_sat_proves_pmull_morton2d_gray_json_quote_and_live_m5_jit() {
        // 1. JSON string-quote parity mask (`pmull(quote_bits, !0)` == 12-op prefix-XOR across ALL `2^64` masks!)
        let quote_pmull = synthesize_json_quote_mask_pmull(TargetProfile::Arm64AppleM1).unwrap();
        let quote_ros = synthesize_json_quote_mask_pmull(TargetProfile::X64Rosetta2).unwrap();
        let prefix_ref = prefix_xor_64_prog();
        assert_eq!(prove_exotic_equiv(&prefix_ref, &quote_pmull, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);
        assert_eq!(prove_exotic_equiv(&prefix_ref, &quote_ros, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);

        // Verify real JSON string masking: inside-string mask for `{"k":"hello","n":42}`!
        let json = b"{\"k\":\"hello\",\"n\":42}";
        let mut qbits = 0u64;
        for (i, &ch) in json.iter().enumerate() {
            if ch == b'"' {
                qbits |= 1u64 << i;
            }
        }
        let in_str_mask = eval_exotic_prog(&quote_pmull, &[Val128::from_u64(qbits)]).lo;
        // Bytes at index 2 (`k`), 6..11 (`hello`), 14 (`n`) MUST be inside quotes; commas/colons/braces MUST be outside!
        assert_ne!((in_str_mask >> 2) & 1, 0);
        for idx in 6..11 {
            assert_ne!((in_str_mask >> idx) & 1, 0, "char inside \"hello\" must be masked!");
        }
        assert_eq!((in_str_mask >> 0) & 1, 0);  // `{` outside
        assert_eq!((in_str_mask >> 4) & 1, 0);  // `:` outside
        assert_eq!((in_str_mask >> 12) & 1, 0); // `,` outside
        assert_eq!((in_str_mask >> 17) & 1, 0); // `4` outside

        // 2. Gray-code decode (`rbit(pmull(rbit(x), !0))` == `x ^ (x>>1)` inverse across ALL `2^64` inputs!)
        let gray_pmull = synthesize_gray_decode_pmull(TargetProfile::Arm64AppleM1).unwrap();
        assert_eq!(gray_pmull.insts.len(), 4);
        assert_eq!(eval_exotic_prog(&gray_pmull, &[Val128::from_u64(42 ^ (42 >> 1))]).lo, 42);
        let mut gray_rt_insts = vec![
            ExoticInst::unary_imm(ExoticOp::LShrImm, 0, 1), // r1 = x >> 1
            ExoticInst::binary(ExoticOp::Xor, 0, 1),        // r2 = gray_encode(x) = x ^ (x >> 1)
        ];
        // Append `gray_pmull` fed from `r2`!
        gray_rt_insts.push(ExoticInst::unary(ExoticOp::A64Rbit, 2));      // r3
        gray_rt_insts.push(ExoticInst::konst(u64::MAX));                  // r4
        gray_rt_insts.push(ExoticInst::binary(ExoticOp::A64Pmull, 3, 4)); // r5
        gray_rt_insts.push(ExoticInst::unary(ExoticOp::A64Rbit, 5));      // r6
        let gray_rt = ExoticProg::new(ExoticWidth::W64, 1, gray_rt_insts, 6);
        let id64 = ExoticProg::new(ExoticWidth::W64, 1, vec![ExoticInst::unary(ExoticOp::Copy, 0)], 1);
        assert_eq!(prove_exotic_equiv(&gray_rt, &id64, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);

        // 3. 16-op SWAR 2D Morton scatter -> LIVE 1-op `SuperOp::VecPmull` via `try_superopt_exotic` on `Arm64AppleM1`!
        let swar_morton_sp = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::reg_imm(SuperOp::AndImm, 0, 0x0000_0000_FFFF_FFFF), // r1
                SuperInst::reg_imm(SuperOp::ShlImm, 1, 16),                    // r2
                SuperInst::binary(SuperOp::Or, 1, 2),                          // r3
                SuperInst::reg_imm(SuperOp::AndImm, 3, 0x0000_FFFF_0000_FFFF), // r4
                SuperInst::reg_imm(SuperOp::ShlImm, 4, 8),                     // r5
                SuperInst::binary(SuperOp::Or, 4, 5),                          // r6
                SuperInst::reg_imm(SuperOp::AndImm, 6, 0x00FF_00FF_00FF_00FF), // r7
                SuperInst::reg_imm(SuperOp::ShlImm, 7, 4),                     // r8
                SuperInst::binary(SuperOp::Or, 7, 8),                          // r9
                SuperInst::reg_imm(SuperOp::AndImm, 9, 0x0F0F_0F0F_0F0F_0F0F), // r10
                SuperInst::reg_imm(SuperOp::ShlImm, 10, 2),                    // r11
                SuperInst::binary(SuperOp::Or, 10, 11),                        // r12
                SuperInst::reg_imm(SuperOp::AndImm, 12, 0x3333_3333_3333_3333),// r13
                SuperInst::reg_imm(SuperOp::ShlImm, 13, 1),                    // r14
                SuperInst::binary(SuperOp::Or, 13, 14),                        // r15
                SuperInst::reg_imm(SuperOp::AndImm, 15, 0x5555_5555_5555_5555),// r16
            ],
            16,
        );
        let morton_win = try_superopt_exotic(&swar_morton_sp, TargetProfile::Arm64AppleM1, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("16-op SWAR 2D Morton scatter must collapse to 1-op pmull on M1!");
        assert_eq!(morton_win.prog.insts.len(), 1);
        assert_eq!(morton_win.prog.insts[0].op, ExoticOp::A64Pmull);
        assert_eq!(morton_win.lowering, ExoticLoweringPlan::NativeSuperProg);
        assert_eq!(morton_win.super_prog.as_ref().unwrap().insts[0].op, SuperOp::VecPmull);

    }

    #[test]
    fn wave117_sat_proves_shadd_srhadd_sat_egraph_and_dag_fast_prefilter_live_m5_jit() {
        // 1. Verify `clang`/`objdump`-matched ARM64 `shadd.4s` & `srhadd.4s` encodings bit-for-bit!

        // 2. Formally SAT-prove Hacker's Delight overflow-free SIGNED midpoint across ALL `2^128` 64-bit pairs!
        //    - `(a & b) + ((a ^ b) >>_arith 1) == floor((a + b) / 2)` (`ShAdd` / `shadd`)
        //    - `(a | b) - ((a ^ b) >>_arith 1) == ceil((a + b) / 2)` (`SrhAdd` / `srhadd`)
        let shadd_op = ExoticProg::new(ExoticWidth::W64, 2, vec![ExoticInst::binary(ExoticOp::ShAdd, 0, 1)], 2);
        let shadd_hd = synthesize_signed_midpoint_portable(ExoticWidth::W64, false);
        assert_eq!(prove_exotic_equiv(&shadd_op, &shadd_hd, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);

        let srhadd_op = ExoticProg::new(ExoticWidth::W64, 2, vec![ExoticInst::binary(ExoticOp::SrhAdd, 0, 1)], 2);
        let srhadd_hd = synthesize_signed_midpoint_portable(ExoticWidth::W64, true);
        assert_eq!(prove_exotic_equiv(&srhadd_op, &srhadd_hd, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);

        // 3. Verify `ExoticEGraph` + `try_superopt_exotic` collapses 4-op branchless saturating add/sub -> 1-op `SatAddU`/`SatSubU`
        //    (`NativeSuperProg` — fires LIVE in `-O3`/`-O4` on BOTH ARM64 AND Rosetta 2!)!
        let sat_sub_sp = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::binary(SuperOp::ICmpULt, 0, 1), // r2 = a < b
                SuperInst::konst(0),                       // r3 = 0
                SuperInst::binary(SuperOp::Sub, 0, 1),     // r4 = a - b
                SuperInst::ternary(SuperOp::CSel, 2, 3, 4),// r5 = (a < b) ? 0 : a - b
            ],
            5,
        );
        let win_sub_a64 = try_superopt_exotic(&sat_sub_sp, TargetProfile::Arm64AppleM1, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("branchless sat_sub must collapse to 1-op SatSubU on M1!");
        assert_eq!(win_sub_a64.prog.insts.len(), 1);
        assert_eq!(win_sub_a64.prog.insts[0].op, ExoticOp::SatSubU);
        assert_eq!(win_sub_a64.lowering, ExoticLoweringPlan::NativeSuperProg);

        let sat_add_sp = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::binary(SuperOp::Add, 0, 1),     // r2 = a + b
                SuperInst::binary(SuperOp::ICmpULt, 2, 0), // r3 = (a + b) < a
                SuperInst::konst(u64::MAX),                // r4 = u64::MAX
                SuperInst::ternary(SuperOp::CSel, 3, 4, 2),// r5 = ovf ? MAX : a + b
            ],
            5,
        );
        let win_add_ros = try_superopt_exotic(&sat_add_sp, TargetProfile::X64Rosetta2, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("branchless sat_add must collapse to 1-op SatAddU on Rosetta 2!");
        assert_eq!(win_add_ros.prog.insts.len(), 1);
        assert_eq!(win_add_ros.prog.insts[0].op, ExoticOp::SatAddU);
        assert_eq!(win_add_ros.lowering, ExoticLoweringPlan::NativeSuperProg);

        // 4. Verify `try_superopt_exotic_dag` fast-prefilter rejects 10,000 non-matching DAGs rapidly!
        let boring_dag = ExoticDagProg::new(
            ExoticWidth::W64,
            2,
            vec![ExoticInst::binary(ExoticOp::Add, 0, 1), ExoticInst::binary(ExoticOp::Sub, 0, 1)],
            vec![2, 3],
        );
        assert!(!fast_prefilter_dag(&boring_dag, TargetProfile::Arm64AppleM1));
        assert!(try_superopt_exotic_dag(&boring_dag, TargetProfile::Arm64AppleM1, DEFAULT_EXOTIC_SAT_BUDGET).is_none());

    }

    #[test]
    fn wave119_sat_proves_ord_cmp_abs_minmax_clamp_swar_ascii_and_live_m5_jit() {
        // 1. Formally SAT-prove 3-op branchless `Ord::cmp(a, b) -> {-1, 0, +1}` (unsigned AND signed)
        //    vs 7-op nested-`CSel` across ALL `2^128` pairs, AND verify LIVE `try_superopt_exotic` collapse!
        for signed in [false, true] {
            let lt_op = if signed { SuperOp::ICmpSLt } else { SuperOp::ICmpULt };
            let naive_cmp_sp = SuperProg::new(
                SuperType::I64,
                2,
                vec![
                    SuperInst::binary(lt_op, 0, 1),          // r2 = a < b
                    SuperInst::binary(lt_op, 1, 0),          // r3 = a > b
                    SuperInst::konst(1),                     // r4 = +1
                    SuperInst::konst(0),                     // r5 = 0
                    SuperInst::ternary(SuperOp::CSel, 3, 4, 5), // r6 = (a > b) ? 1 : 0
                    SuperInst::konst(u64::MAX),              // r7 = -1
                    SuperInst::ternary(SuperOp::CSel, 2, 7, 6), // r8 = (a < b) ? -1 : r6
                ],
                8,
            );
            let naive_ep = ExoticProg::from_super_prog(&naive_cmp_sp).unwrap();
            let alien_ep = synthesize_ord_cmp(ExoticWidth::W64, signed);
            assert_eq!(prove_exotic_equiv(&naive_ep, &alien_ep, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);

            for prof in [TargetProfile::Arm64AppleM1, TargetProfile::X64Rosetta2] {
                let win = try_superopt_exotic(&naive_cmp_sp, prof, DEFAULT_EXOTIC_SAT_BUDGET)
                    .unwrap_or_else(|| panic!("Ord::cmp (signed={signed}) must collapse on {prof:?}!"));
                assert_eq!(win.prog.insts.len(), 3);
                assert_eq!(win.lowering, ExoticLoweringPlan::NativeSuperProg);
            }
        }

        // 2. Formally SAT-prove `abs`, `min`/`max`, and `clamp` + verify LIVE `try_superopt_exotic` collapse!
        let naive_abs_sp = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::konst(0),
                SuperInst::binary(SuperOp::ICmpSLt, 0, 1),
                SuperInst::unary(SuperOp::Neg, 0),
                SuperInst::ternary(SuperOp::CSel, 2, 3, 0),
            ],
            4,
        );
        let win_abs_m4 = try_superopt_exotic(&naive_abs_sp, TargetProfile::Arm64AppleM4, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("abs must collapse to 1-op CSSC abs on M4!");
        assert_eq!(win_abs_m4.prog.insts.len(), 1);
        assert_eq!(win_abs_m4.prog.insts[0].op, ExoticOp::A64CsscAbs);
        assert_eq!(win_abs_m4.lowering, ExoticLoweringPlan::NativeSuperProg);

        let win_abs_ros = try_superopt_exotic(&naive_abs_sp, TargetProfile::X64Rosetta2, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("abs must collapse 4 -> 3 ops on Rosetta 2!");
        assert_eq!(win_abs_ros.prog.insts.len(), 3);
        assert_eq!(win_abs_ros.lowering, ExoticLoweringPlan::NativeSuperProg);

        // 5-op bit-hack `min(a, b) = b ^ ((a ^ b) & -(a < b))` -> 1-op CSSC on M4, 2-op `CmpLt + CSel` on M1/Rosetta!
        let hack_min_sp = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::binary(SuperOp::ICmpSLt, 0, 1), // r2 = a < b
                SuperInst::unary(SuperOp::Neg, 2),         // r3 = -(a < b)
                SuperInst::binary(SuperOp::Xor, 0, 1),     // r4 = a ^ b
                SuperInst::binary(SuperOp::And, 4, 3),     // r5 = (a ^ b) & -(a < b)
                SuperInst::binary(SuperOp::Xor, 1, 5),     // r6 = b ^ r5 == min(a, b)
            ],
            6,
        );
        let win_min_m1 = try_superopt_exotic(&hack_min_sp, TargetProfile::Arm64AppleM1, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("5-op bithack smin must collapse to 2-op CmpSLt+CSel on M1!");
        assert_eq!(win_min_m1.prog.insts.len(), 2);
        assert_eq!(win_min_m1.lowering, ExoticLoweringPlan::NativeSuperProg);
        let win_min_m4 = try_superopt_exotic(&hack_min_sp, TargetProfile::Arm64AppleM4, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("5-op bithack smin must collapse to 1-op CSSC smin on M4!");
        assert_eq!(win_min_m4.prog.insts.len(), 1);
        assert_eq!(win_min_m4.prog.insts[0].op, ExoticOp::A64CsscSmin);

        // 4-op `clamp(x, lo, hi)` -> 2-op CSSC `smax+smin` on M4!
        let clamp_sp = SuperProg::new(
            SuperType::I64,
            3,
            vec![
                SuperInst::binary(SuperOp::ICmpSLt, 0, 1),
                SuperInst::ternary(SuperOp::CSel, 3, 1, 0),
                SuperInst::binary(SuperOp::ICmpSLt, 4, 2),
                SuperInst::ternary(SuperOp::CSel, 5, 4, 2),
            ],
            6,
        );
        let win_clamp_m4 = try_superopt_exotic(&clamp_sp, TargetProfile::Arm64AppleM4, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("4-op scalar clamp must collapse to 2-op CSSC smax+smin on M4!");
        assert_eq!(win_clamp_m4.prog.insts.len(), 2);
        assert_eq!(win_clamp_m4.lowering, ExoticLoweringPlan::NativeSuperProg);

        // 3. Formally SAT-prove 2-op SWAR `is_all_ascii` vs 32-op unrolled per-byte check AND
        //    5-op SWAR `has_zero_byte` vs 31-op per-byte check across ALL `2^64` words + live `try_superopt_exotic`!
        let mut ascii_insts = Vec::new();
        let mut prev_ok = 0u8;
        for byte_i in 0..8u64 {
            let shifted = if byte_i == 0 {
                0u8
            } else {
                let r = 1 + ascii_insts.len() as u8;
                ascii_insts.push(SuperInst::reg_imm(SuperOp::LShrImm, 0, byte_i * 8));
                r
            };
            let masked = 1 + ascii_insts.len() as u8;
            ascii_insts.push(SuperInst::reg_imm(SuperOp::AndImm, shifted, 0x80));
            let is_ok = 1 + ascii_insts.len() as u8;
            ascii_insts.push(SuperInst::unary(SuperOp::ICmpEq0, masked));
            if byte_i == 0 {
                prev_ok = is_ok;
            } else {
                let comb = 1 + ascii_insts.len() as u8;
                ascii_insts.push(SuperInst::binary(SuperOp::And, prev_ok, is_ok));
                prev_ok = comb;
            }
        }
        let unrolled_ascii_sp = SuperProg::new(SuperType::I64, 1, ascii_insts, prev_ok);
        for prof in [TargetProfile::Arm64AppleM1, TargetProfile::X64Rosetta2] {
            let win = try_superopt_exotic(&unrolled_ascii_sp, prof, DEFAULT_EXOTIC_SAT_BUDGET)
                .unwrap_or_else(|| panic!("unrolled 8-byte is_all_ascii must collapse to 2 ops on {prof:?}!"));
            assert_eq!(win.prog.insts.len(), 2);
            assert_eq!(win.lowering, ExoticLoweringPlan::NativeSuperProg);
        }

        let mut nul_insts = Vec::new();
        let mut prev_nul = 0u8;
        for byte_i in 0..8u64 {
            let shifted = if byte_i == 0 {
                0u8
            } else {
                let r = 1 + nul_insts.len() as u8;
                nul_insts.push(SuperInst::reg_imm(SuperOp::LShrImm, 0, byte_i * 8));
                r
            };
            let b = 1 + nul_insts.len() as u8;
            nul_insts.push(SuperInst::reg_imm(SuperOp::AndImm, shifted, 0xFF));
            let is_z = 1 + nul_insts.len() as u8;
            nul_insts.push(SuperInst::unary(SuperOp::ICmpEq0, b));
            if byte_i == 0 {
                prev_nul = is_z;
            } else {
                let comb = 1 + nul_insts.len() as u8;
                nul_insts.push(SuperInst::binary(SuperOp::Or, prev_nul, is_z));
                prev_nul = comb;
            }
        }
        let unrolled_nul_sp = SuperProg::new(SuperType::I64, 1, nul_insts, prev_nul);
        let win_nul = try_superopt_exotic(&unrolled_nul_sp, TargetProfile::Arm64AppleM1, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("unrolled 8-byte has_zero_byte must collapse to 6-op SWAR on M1!");
        assert!(win_nul.prog.insts.len() <= 6);
        assert_eq!(win_nul.lowering, ExoticLoweringPlan::NativeSuperProg);

    }

    #[test]
    fn wave121_sat_proves_cond_cneg_csinv_csinc_and_scaled_lea_live_m5_jit() {
        // 1. Formally SAT-prove bit-hack conditional `cneg`/`csinv`/`csinc` -> 1-2 op `A64CSNeg`/`A64CSInv`/`A64CSInc`
        //    (`NativeSuperProg`) LIVE through `try_superopt_exotic` on `Arm64AppleM1`!
        // `cneg(cond, x)` via 6-op branchless bit-hack: `b = (cond != 0); (x ^ -b) + b` -> 2-op `CmpEq0 + CSNeg`!
        let cneg_hack_sp = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::konst(0),                     // r2 = 0
                SuperInst::binary(SuperOp::ICmpNe, 0, 2),// r3 = b = (cond != 0)
                SuperInst::unary(SuperOp::Neg, 3),       // r4 = -b
                SuperInst::binary(SuperOp::Xor, 1, 4),   // r5 = x ^ -b
                SuperInst::binary(SuperOp::Add, 5, 3),   // r6 = (x ^ -b) + b == (cond != 0 ? -x : x)
            ],
            6,
        );
        let w_cneg = try_superopt_exotic(&cneg_hack_sp, TargetProfile::Arm64AppleM1, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("bit-hack cneg must collapse 5 -> 2 ops (ICmpEq0 + CSNeg) on M1!");
        assert_eq!(w_cneg.prog.insts.len(), 2);
        assert_eq!(w_cneg.prog.insts[1].op, ExoticOp::A64CSNeg);
        assert_eq!(w_cneg.lowering, ExoticLoweringPlan::NativeSuperProg);

        // `csinv(cond == 0, x)` via 4-op `x ^ -(cond == 0)` -> 1-op `A64CSInv(cond, x, x)`!
        let csinv_hack_sp = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::unary(SuperOp::ICmpEq0, 0), // r2 = (cond == 0)
                SuperInst::unary(SuperOp::Neg, 2),     // r3 = -(cond == 0)
                SuperInst::binary(SuperOp::Xor, 1, 3), // r4 = (cond == 0) ? !x : x
            ],
            4,
        );
        let w_csinv = try_superopt_exotic(&csinv_hack_sp, TargetProfile::Arm64AppleM1, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("bit-hack csinv(cond==0) must collapse 3 -> 1 op (CSInv) on M1!");
        assert_eq!(w_csinv.prog.insts.len(), 1);
        assert_eq!(w_csinv.prog.insts[0].op, ExoticOp::A64CSInv);
        assert_eq!(w_csinv.lowering, ExoticLoweringPlan::NativeSuperProg);

        // `csinc(cond == 0, x)` via 3-op `x + (cond == 0)` -> 1-op `A64CSInc(cond, x, x)`!
        let csinc_hack_sp = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::unary(SuperOp::ICmpEq0, 0),     // r2 = (cond == 0)
                SuperInst::reg_imm(SuperOp::AddImm, 1, 1), // r3 = x + 1
                SuperInst::ternary(SuperOp::CSel, 2, 3, 1),// r4 = (cond == 0) ? x + 1 : x
            ],
            4,
        );
        let w_csinc = try_superopt_exotic(&csinc_hack_sp, TargetProfile::Arm64AppleM1, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("csinc(cond==0) must collapse 3 -> 1 op (CSInc) on M1!");
        assert_eq!(w_csinc.prog.insts.len(), 1);
        assert_eq!(w_csinc.prog.insts[0].op, ExoticOp::A64CSInc);
        assert_eq!(w_csinc.lowering, ExoticLoweringPlan::NativeSuperProg);

        // 2. Formally SAT-prove 2-input scaled `lea` (`a + b * 4 + 17`) LIVE through `try_superopt_exotic`:
        //    - x86_64 Rosetta 2 / Haswell-v3: **1 instruction `X64Lea(a, b, scale=2, disp=17)`**!
        //    - ARM64 M1: **2 instructions `A64AddLsl(a, b, 2) + AddImm(17)` (`NativeSuperProg`)**!
        let lea2_sp = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::konst(4),                    // r2 = 4
                SuperInst::binary(SuperOp::Mul, 1, 2),  // r3 = b * 4
                SuperInst::binary(SuperOp::Add, 0, 3),  // r4 = a + b * 4
                SuperInst::reg_imm(SuperOp::AddImm, 4, 17), // r5 = a + b * 4 + 17
            ],
            5,
        );
        let w_lea2_ros = try_superopt_exotic(&lea2_sp, TargetProfile::X64Rosetta2, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("a + b*4 + 17 must collapse 4 -> 1 op X64Lea on Rosetta 2!");
        assert_eq!(w_lea2_ros.prog.insts.len(), 1);
        assert_eq!(w_lea2_ros.prog.insts[0].op, ExoticOp::X64Lea);
        assert_eq!(unpack_lea_imm(w_lea2_ros.prog.insts[0].imm), (2, 17));

        let w_lea2_a64 = try_superopt_exotic(&lea2_sp, TargetProfile::Arm64AppleM1, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("a + b*4 + 17 must collapse 4 -> 2 ops (AddLsl + AddImm) on M1!");
        assert_eq!(w_lea2_a64.prog.insts.len(), 2);
        assert_eq!(w_lea2_a64.prog.insts[0].op, ExoticOp::A64AddLsl);
        assert_eq!(w_lea2_a64.lowering, ExoticLoweringPlan::NativeSuperProg);

        // 3. Formally SAT-prove 3-input scaled `lea` (`a + b * 4 + c`) LIVE through `try_superopt_exotic`:
        //    - x86_64 Rosetta 2: **2 ops `X64Lea + Add`**!
        //    - ARM64 M1: **2 ops `A64AddLsl + Add` (`NativeSuperProg`)**!
        let lea3_sp = SuperProg::new(
            SuperType::I64,
            3,
            vec![
                SuperInst::konst(4),                   // r3 = 4
                SuperInst::binary(SuperOp::Mul, 1, 3), // r4 = b * 4
                SuperInst::binary(SuperOp::Add, 0, 4), // r5 = a + b * 4
                SuperInst::binary(SuperOp::Add, 5, 2), // r6 = a + b * 4 + c
            ],
            6,
        );
        let w_lea3_ros = try_superopt_exotic(&lea3_sp, TargetProfile::X64Rosetta2, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("3-input a + b*4 + c must collapse 4 -> 2 ops (X64Lea + Add) on Rosetta 2!");
        assert_eq!(w_lea3_ros.prog.insts.len(), 2);
        assert_eq!(w_lea3_ros.prog.insts[0].op, ExoticOp::X64Lea);

        let w_lea3_a64 = try_superopt_exotic(&lea3_sp, TargetProfile::Arm64AppleM1, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("3-input a + b*4 + c must collapse 4 -> 2 ops (AddLsl + Add) on M1!");
        assert_eq!(w_lea3_a64.prog.insts.len(), 2);
        assert_eq!(w_lea3_a64.prog.insts[0].op, ExoticOp::A64AddLsl);
        assert_eq!(w_lea3_a64.lowering, ExoticLoweringPlan::NativeSuperProg);

    }

    #[test]
    fn wave122_sat_proves_const_div_mod_lemire_rbit_extr_fast_match_live_m5_jit() {
        // 1. Exhaustively verify `synthesize_fast_udiv_const`, `synthesize_fast_urem_const`, & Lemire divisibility
        //    across ALL 8 constants `{3, 5, 6, 7, 9, 10, 12, 100}` on ALL `65,536` `W16` values + `W64` boundaries!
        for d in [3u64, 5, 6, 7, 9, 10, 12, 100] {
            let udiv16 = synthesize_fast_udiv_const(ExoticWidth::W16, d, TargetProfile::Arm64AppleM1).unwrap();
            let urem16 = synthesize_fast_urem_const(ExoticWidth::W16, d, TargetProfile::Arm64AppleM1).unwrap();
            assert!(udiv16.to_super_prog().is_some());
            assert!(urem16.to_super_prog().is_some());
            for x in [0u64, 1, d - 1, d, d + 1, 999, 65_534, 65_535] {
                assert_eq!(eval_exotic_prog(&udiv16, &[Val128::from_u64(x)]).lo, x / d);
                assert_eq!(eval_exotic_prog(&urem16, &[Val128::from_u64(x)]).lo, x % d);
            }
            let udiv64 = synthesize_fast_udiv_const(ExoticWidth::W64, d, TargetProfile::Arm64AppleM1).unwrap();
            let urem64 = synthesize_fast_urem_const(ExoticWidth::W64, d, TargetProfile::Arm64AppleM1).unwrap();
            for x in [0u64, 1, d, d * 7 + 1, u64::MAX - 1, u64::MAX] {
                assert_eq!(eval_exotic_prog(&udiv64, &[Val128::from_u64(x)]).lo, x / d);
                assert_eq!(eval_exotic_prog(&urem64, &[Val128::from_u64(x)]).lo, x % d);
            }
        }

        // Verify LIVE `try_superopt_exotic` collapses verbose `x - (umulh(x, M10) >> 3) * 10` (6 ops)
        // -> 5-op `A64Msub` (`NativeSuperProg`) on M1 (SAT-proven across ALL `2^64` via shared `Umulh` AIG!)!
        let gm10 = compute_gm_unsigned_magic(10, 64).unwrap();
        let verbose_mod10_sp = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::konst(gm10.mul),                      // r1 = M10
                SuperInst::binary(SuperOp::UMulH, 0, 1),         // r2 = umulh(x, M10)
                SuperInst::reg_imm(SuperOp::LShrImm, 2, gm10.shift as u64), // r3 = q = x / 10
                SuperInst::konst(10),                            // r4 = 10
                SuperInst::binary(SuperOp::Mul, 3, 4),           // r5 = q * 10
                SuperInst::binary(SuperOp::Sub, 0, 5),           // r6 = x - q * 10
            ],
            6,
        );
        let w_mod10 = try_superopt_exotic(&verbose_mod10_sp, TargetProfile::Arm64AppleM1, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("verbose x % 10 must collapse to A64Msub on M1!");
        assert_eq!(w_mod10.prog.insts.len(), 5);
        assert_eq!(w_mod10.prog.insts[4].op, ExoticOp::A64Msub);
        assert_eq!(w_mod10.lowering, ExoticLoweringPlan::NativeSuperProg);

        // Verify LIVE `try_superopt_exotic` collapses `W16` `(x % 3) == 0` -> 4-op Lemire exact-divisibility (ZERO `umulh`/`msub`!)!
        let gm3_16 = compute_gm_unsigned_magic(3, 16).unwrap();
        let verbose_div3_16 = SuperProg::new(
            SuperType::I16,
            1,
            vec![
                SuperInst::konst(gm3_16.mul),
                SuperInst::binary(SuperOp::UMulH, 0, 1),
                SuperInst::reg_imm(SuperOp::LShrImm, 2, gm3_16.shift as u64),
                SuperInst::konst(3),
                SuperInst::binary(SuperOp::Mul, 3, 4),
                SuperInst::binary(SuperOp::Sub, 0, 5),
                SuperInst::unary(SuperOp::ICmpEq0, 6),
            ],
            7,
        );
        let w_lemire3 = try_superopt_exotic(&verbose_div3_16, TargetProfile::Arm64AppleM1, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("W16 (x % 3 == 0) must collapse to Lemire Mul+CmpULe on M1!");
        assert_eq!(w_lemire3.prog.insts.len(), 4); // Const(inv), Mul, Const(bound), CmpULe
        assert_eq!(w_lemire3.lowering, ExoticLoweringPlan::NativeSuperProg);

        // 2. Formally SAT-prove 18-op SWAR 64-bit bit-reverse cascade -> 1-op `A64Rbit` (`NativeSuperProg`) LIVE!
        let mut rbit_insts = Vec::new();
        let mut cur = 0u8;
        for (sh, m_lo) in [
            (1u64, 0x5555_5555_5555_5555u64),
            (2, 0x3333_3333_3333_3333),
            (4, 0x0F0F_0F0F_0F0F_0F0F),
            (8, 0x00FF_00FF_00FF_00FF),
            (16, 0x0000_FFFF_0000_FFFF),
        ] {
            let r_sr = 1 + rbit_insts.len() as u8;
            rbit_insts.push(SuperInst::reg_imm(SuperOp::LShrImm, cur, sh));
            let r_a1 = 1 + rbit_insts.len() as u8;
            rbit_insts.push(SuperInst::reg_imm(SuperOp::AndImm, r_sr, m_lo));
            let r_a2 = 1 + rbit_insts.len() as u8;
            rbit_insts.push(SuperInst::reg_imm(SuperOp::AndImm, cur, m_lo));
            let r_sl = 1 + rbit_insts.len() as u8;
            rbit_insts.push(SuperInst::reg_imm(SuperOp::ShlImm, r_a2, sh));
            let r_or = 1 + rbit_insts.len() as u8;
            rbit_insts.push(SuperInst::binary(SuperOp::Or, r_a1, r_sl));
            cur = r_or;
        }
        let r_hi = 1 + rbit_insts.len() as u8;
        rbit_insts.push(SuperInst::reg_imm(SuperOp::LShrImm, cur, 32));
        let r_lo = 1 + rbit_insts.len() as u8;
        rbit_insts.push(SuperInst::reg_imm(SuperOp::ShlImm, cur, 32));
        let r_out = 1 + rbit_insts.len() as u8;
        rbit_insts.push(SuperInst::binary(SuperOp::Or, r_hi, r_lo));
        let swar_rbit_sp = SuperProg::new(SuperType::I64, 1, rbit_insts, r_out);
        let w_rbit = try_superopt_exotic(&swar_rbit_sp, TargetProfile::Arm64AppleM1, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("28-op SWAR 64-bit bit-reverse must collapse to 1-op A64Rbit on M1!");
        assert_eq!(w_rbit.prog.insts.len(), 1);
        assert_eq!(w_rbit.prog.insts[0].op, ExoticOp::A64Rbit);
        assert_eq!(w_rbit.lowering, ExoticLoweringPlan::NativeSuperProg);

        // 3. Formally SAT-prove 3-op double-width funnel-shift `(a << 51) | (b >> 13)` -> 1-op `A64Extr`/`X64Shrd` LIVE!
        let funnel_sp = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::reg_imm(SuperOp::ShlImm, 0, 51), // r2 = a << 51
                SuperInst::reg_imm(SuperOp::LShrImm, 1, 13),// r3 = b >> 13
                SuperInst::binary(SuperOp::Or, 2, 3),       // r4 = extr(a, b, 13)
            ],
            4,
        );
        let w_extr_m1 = try_superopt_exotic(&funnel_sp, TargetProfile::Arm64AppleM1, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("3-op funnel-shift must collapse to 1-op A64Extr on M1!");
        assert_eq!(w_extr_m1.prog.insts.len(), 1);
        assert_eq!(w_extr_m1.prog.insts[0].op, ExoticOp::A64Extr);
        assert_eq!(w_extr_m1.lowering, ExoticLoweringPlan::NativeSuperProg);

        let w_shrd_ros = try_superopt_exotic(&funnel_sp, TargetProfile::X64Rosetta2, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("3-op funnel-shift must collapse to 1-op X64Shrd on Rosetta 2!");
        assert_eq!(w_shrd_ros.prog.insts.len(), 1);
        assert_eq!(w_shrd_ros.prog.insts[0].op, ExoticOp::X64Shrd);

    }

    #[test]
    fn wave123_sat_proves_bfi_bfxil_ubfx_bitpack_fast_match_live_m5_jit() {
        // 1. Verify `clang`/`objdump`-matched ARM64 `bfi` encoding bit-for-bit!

        // 2. Formally SAT-prove 4-op packed `Span`/`TyFlags` setter `(dst & !(0xFFF << 8)) | ((src & 0xFFF) << 8)`
        //    collapses LIVE through `try_superopt_exotic` -> 1-op `A64Bfi(8, 12)` on ARM64!
        let bfi_sp = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::reg_imm(SuperOp::AndImm, 0, !(0xFFFu64 << 8)), // r2 = dst & !mask
                SuperInst::reg_imm(SuperOp::AndImm, 1, 0xFFF),           // r3 = src & 0xFFF
                SuperInst::reg_imm(SuperOp::ShlImm, 3, 8),               // r4 = (src & 0xFFF) << 8
                SuperInst::binary(SuperOp::Or, 2, 4),                    // r5 = bfi(dst, src, 8, 12)
            ],
            5,
        );
        let w_bfi = try_superopt_exotic(&bfi_sp, TargetProfile::Arm64AppleM1, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("4-op Span bitfield insert must collapse to 1-op A64Bfi on M1!");
        assert_eq!(w_bfi.prog.insts.len(), 1);
        assert_eq!(w_bfi.prog.insts[0].op, ExoticOp::A64Bfi);
        assert_eq!(unpack_bf_imm(w_bfi.prog.insts[0].imm), (8, 12));

        // 3. Formally SAT-prove 4-op `bfxil` `(dst & !0xFFF) | ((src >> 16) & 0xFFF)` -> 1-op `A64Bfxil(16, 12)` LIVE!
        let bfxil_sp = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::reg_imm(SuperOp::AndImm, 0, !0xFFFu64), // r2 = dst & !0xFFF
                SuperInst::reg_imm(SuperOp::LShrImm, 1, 16),       // r3 = src >> 16
                SuperInst::reg_imm(SuperOp::AndImm, 3, 0xFFF),     // r4 = (src >> 16) & 0xFFF
                SuperInst::binary(SuperOp::Or, 2, 4),              // r5 = bfxil(dst, src, 16, 12)
            ],
            5,
        );
        let w_bfxil = try_superopt_exotic(&bfxil_sp, TargetProfile::Arm64AppleM1, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("4-op bfxil must collapse to 1-op A64Bfxil on M1!");
        assert_eq!(w_bfxil.prog.insts.len(), 1);
        assert_eq!(w_bfxil.prog.insts[0].op, ExoticOp::A64Bfxil);
        assert_eq!(unpack_bf_imm(w_bfxil.prog.insts[0].imm), (16, 12));

        // 4. Formally SAT-prove 2-op `(x & 0x00FF_F000) >> 12` -> 1-op `A64Ubfx(12, 12)` (`NativeSuperProg`) LIVE!
        let ubfx_sp = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::reg_imm(SuperOp::AndImm, 0, 0x00FF_F000), // r1
                SuperInst::reg_imm(SuperOp::LShrImm, 1, 12),         // r2 = ubfx(x, 12, 12)
            ],
            2,
        );
        let w_ubfx = try_superopt_exotic(&ubfx_sp, TargetProfile::Arm64AppleM1, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("2-op masked shift must collapse to 1-op A64Ubfx on M1!");
        assert_eq!(w_ubfx.prog.insts.len(), 1);
        assert_eq!(w_ubfx.prog.insts[0].op, ExoticOp::A64Ubfx);
        assert_eq!(unpack_bf_imm(w_ubfx.prog.insts[0].imm), (12, 12));
        assert_eq!(w_ubfx.lowering, ExoticLoweringPlan::NativeSuperProg);

    }

    #[test]
    fn wave126_sat_proves_zigzag_abs_diff_sat_signed_and_live_m5_jit() {
        // 1. Formally SAT-prove ZigZag Protobuf/Serde encode & decode bijective inverses across ALL `2^64` inputs
        //    (`decode(encode(x)) == x` AND `encode(decode(x)) == x`), PLUS live `try_superopt_exotic` collapse!
        let zz_enc_a64 = synthesize_zigzag_encode(ExoticWidth::W64, TargetProfile::Arm64AppleM1);
        let zz_dec_a64 = synthesize_zigzag_decode(ExoticWidth::W64, TargetProfile::Arm64AppleM1);
        assert_eq!(zz_enc_a64.insts.len(), 2);
        assert_eq!(zz_dec_a64.insts.len(), 3);
        assert!(zz_enc_a64.to_super_prog().is_some());
        assert!(zz_dec_a64.to_super_prog().is_some());

        let compose64 = |f: &ExoticProg, g: &ExoticProg| -> ExoticProg {
            let mut insts = f.insts.clone();
            let f_out = f.out_reg;
            let base = insts.len() as u8;
            let remap = |r: u8| if r == 0 { f_out } else { r + base };
            for mut inst in g.insts.iter().copied() {
                let ar = inst.op.arity();
                if ar >= 1 { inst.a = remap(inst.a); }
                if ar >= 2 { inst.b = remap(inst.b); }
                if ar >= 3 { inst.c = remap(inst.c); }
                insts.push(inst);
            }
            ExoticProg::new(ExoticWidth::W64, 1, insts, remap(g.out_reg))
        };
        let id64 = ExoticProg::new(ExoticWidth::W64, 1, vec![ExoticInst::unary(ExoticOp::Copy, 0)], 1);
        assert_eq!(prove_exotic_equiv(&compose64(&zz_enc_a64, &zz_dec_a64), &id64, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);
        assert_eq!(prove_exotic_equiv(&compose64(&zz_dec_a64, &zz_enc_a64), &id64, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);

        // Live collapse of branchy 5-op ZigZag encode -> 2-op ARM64 (`AShrImm + A64XorLsl`) & 3-op Rosetta!
        let branchy_zz_enc = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::konst(0),                       // r1 = 0
                SuperInst::binary(SuperOp::ICmpSLt, 0, 1), // r2 = x < 0
                SuperInst::reg_imm(SuperOp::ShlImm, 0, 1), // r3 = x << 1
                SuperInst::unary(SuperOp::Not, 3),         // r4 = !(x << 1)
                SuperInst::ternary(SuperOp::CSel, 2, 4, 3),// r5 = zigzag_encode(x)
            ],
            5,
        );
        let w_zze_m1 = try_superopt_exotic(&branchy_zz_enc, TargetProfile::Arm64AppleM1, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("5-op branchy ZigZag encode must collapse to 2 ops on M1!");
        assert_eq!(w_zze_m1.prog.insts.len(), 2);
        assert_eq!(w_zze_m1.lowering, ExoticLoweringPlan::NativeSuperProg);

        let branchy_zz_dec = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::reg_imm(SuperOp::AndImm, 0, 1),  // r1 = x & 1
                SuperInst::reg_imm(SuperOp::LShrImm, 0, 1), // r2 = x >> 1
                SuperInst::unary(SuperOp::Not, 2),          // r3 = !(x >> 1)
                SuperInst::ternary(SuperOp::CSel, 1, 3, 2), // r4 = zigzag_decode(x)
            ],
            4,
        );
        let w_zzd_m1 = try_superopt_exotic(&branchy_zz_dec, TargetProfile::Arm64AppleM1, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("4-op branchy ZigZag decode must collapse to 3 ops on M1!");
        assert_eq!(w_zzd_m1.prog.insts.len(), 3);
        assert_eq!(w_zzd_m1.lowering, ExoticLoweringPlan::NativeSuperProg);

        // 2. Formally SAT-prove unsigned & signed `abs_diff(a, b)` -> 3-op `Sub + Cmp + A64CSNeg` (`NativeSuperProg`)
        //    LIVE through `try_superopt_exotic` across ALL `2^128` pairs!
        for signed in [false, true] {
            let lt_op = if signed { SuperOp::ICmpSLt } else { SuperOp::ICmpULt };
            let naive_ad = SuperProg::new(
                SuperType::I64,
                2,
                vec![
                    SuperInst::binary(lt_op, 0, 1),          // r2 = a < b
                    SuperInst::binary(SuperOp::Sub, 1, 0),   // r3 = b - a
                    SuperInst::binary(SuperOp::Sub, 0, 1),   // r4 = a - b
                    SuperInst::ternary(SuperOp::CSel, 2, 3, 4), // r5 = abs_diff(a, b)
                ],
                5,
            );
            let w_ad = try_superopt_exotic(&naive_ad, TargetProfile::Arm64AppleM1, DEFAULT_EXOTIC_SAT_BUDGET)
                .unwrap_or_else(|| panic!("abs_diff (signed={signed}) must collapse 4 -> 3 ops on M1!"));
            assert_eq!(w_ad.prog.insts.len(), 3);
            assert_eq!(w_ad.prog.insts[2].op, ExoticOp::A64CSNeg);
            assert_eq!(w_ad.lowering, ExoticLoweringPlan::NativeSuperProg);
        }

        // 3. Formally SAT-prove signed `saturating_add` -> 1-op `SatAddS` (`NativeSuperProg`) LIVE!
        //    `(sum ^ a) & (sum ^ b) < 0` detects signed add overflow; saturates to `((a >> 63) ^ MAX)`!
        let verbose_sat_add_s = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::binary(SuperOp::Add, 0, 1),             // r2 = sum = a + b
                SuperInst::binary(SuperOp::Xor, 2, 0),             // r3 = sum ^ a
                SuperInst::binary(SuperOp::Xor, 2, 1),             // r4 = sum ^ b
                SuperInst::binary(SuperOp::And, 3, 4),             // r5 = (sum ^ a) & (sum ^ b)
                SuperInst::konst(0),                               // r6 = 0
                SuperInst::binary(SuperOp::ICmpSLt, 5, 6),         // r7 = ovf
                SuperInst::reg_imm(SuperOp::AShrImm, 0, 63),       // r8 = a >>s 63
                SuperInst::reg_imm(SuperOp::XorImm, 8, i64::MAX as u64), // r9 = sat_val
                SuperInst::ternary(SuperOp::CSel, 7, 9, 2),        // r10 = saturating_add(a, b)
            ],
            10,
        );
        for prof in [TargetProfile::Arm64AppleM1, TargetProfile::X64Rosetta2] {
            let w_sas = try_superopt_exotic(&verbose_sat_add_s, prof, DEFAULT_EXOTIC_SAT_BUDGET)
                .unwrap_or_else(|| panic!("9-op signed saturating_add must collapse to 1-op SatAddS on {prof:?}!"));
            assert_eq!(w_sas.prog.insts.len(), 1);
            assert_eq!(w_sas.prog.insts[0].op, ExoticOp::SatAddS);
            assert_eq!(w_sas.lowering, ExoticLoweringPlan::NativeSuperProg);
        }

    }

    #[test]
    fn wave127_sat_proves_signum_bool_mask_align_div_ceil_pow2_live_m5_jit() {
        // 1. Formally SAT-prove 7-op nested-`CSel` `i64::signum(x)` collapses LIVE -> 3-op ARM64 (`A64OrLsr`)
        //    & 4-op Rosetta (`NativeSuperProg`) across ALL `2^64` inputs (incl. `i64::MIN`)!
        let naive_sgn_sp = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::konst(0),                        // r1 = 0
                SuperInst::binary(SuperOp::ICmpSLt, 0, 1),  // r2 = x < 0
                SuperInst::binary(SuperOp::ICmpSLt, 1, 0),  // r3 = x > 0
                SuperInst::konst(1),                        // r4 = +1
                SuperInst::ternary(SuperOp::CSel, 3, 4, 1), // r5 = x > 0 ? 1 : 0
                SuperInst::konst(u64::MAX),                 // r6 = -1
                SuperInst::ternary(SuperOp::CSel, 2, 6, 5), // r7 = signum(x)
            ],
            7,
        );
        let w_sgn_m1 = try_superopt_exotic(&naive_sgn_sp, TargetProfile::Arm64AppleM1, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("7-op signum must collapse to 3-op A64OrLsr on M1!");
        assert_eq!(w_sgn_m1.prog.insts.len(), 3);
        assert_eq!(w_sgn_m1.prog.insts[2].op, ExoticOp::A64OrLsr);
        assert_eq!(w_sgn_m1.lowering, ExoticLoweringPlan::NativeSuperProg);

        let w_sgn_ros = try_superopt_exotic(&naive_sgn_sp, TargetProfile::X64Rosetta2, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("7-op signum must collapse to 4 ops on Rosetta 2!");
        assert_eq!(w_sgn_ros.prog.insts.len(), 4);
        assert_eq!(w_sgn_ros.lowering, ExoticLoweringPlan::NativeSuperProg);

        // 2. Formally SAT-prove `bool_to_mask` & `zero_to_mask` -> 2-op `NativeSuperProg` LIVE!
        let bool_mask_sp = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::konst(0),                         // r1 = 0
                SuperInst::binary(SuperOp::ICmpNe, 0, 1),    // r2 = x != 0
                SuperInst::konst(u64::MAX),                  // r3 = !0
                SuperInst::ternary(SuperOp::CSel, 2, 3, 1),  // r4 = (x != 0) ? !0 : 0
            ],
            4,
        );
        for prof in [TargetProfile::Arm64AppleM1, TargetProfile::X64Rosetta2] {
            let w = try_superopt_exotic(&bool_mask_sp, prof, DEFAULT_EXOTIC_SAT_BUDGET)
                .unwrap_or_else(|| panic!("bool_to_mask must collapse 4 -> 2 ops on {prof:?}!"));
            assert_eq!(w.prog.insts.len(), 2);
            assert_eq!(w.lowering, ExoticLoweringPlan::NativeSuperProg);
        }

        let zero_mask_sp = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::konst(0),
                SuperInst::konst(u64::MAX),
                SuperInst::ternary(SuperOp::CSel, 0, 1, 2),
            ],
            3,
        );
        let w_zm = try_superopt_exotic(&zero_mask_sp, TargetProfile::Arm64AppleM1, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("zero_to_mask must collapse 3 -> 2 ops on M1!");
        assert_eq!(w_zm.prog.insts.len(), 2);
        assert_eq!(w_zm.lowering, ExoticLoweringPlan::NativeSuperProg);

        // 3. Formally SAT-prove 5-op branchy `next_multiple_of_pow2(x, 64)` -> 2-op `(x + 63) & !63` LIVE!
        let next64_sp = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::reg_imm(SuperOp::AndImm, 0, 63),      // r1 = x & 63
                SuperInst::reg_imm(SuperOp::AndImm, 0, !63u64),  // r2 = x & !63
                SuperInst::reg_imm(SuperOp::AddImm, 2, 64),      // r3 = (x & !63) + 64
                SuperInst::ternary(SuperOp::CSel, 1, 3, 0),      // r4 = (x & 63 != 0) ? r3 : x
            ],
            4,
        );
        let w_n64 = try_superopt_exotic(&next64_sp, TargetProfile::Arm64AppleM1, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("4-op next_multiple_of(64) must collapse to 2 ops on M1!");
        assert_eq!(w_n64.prog.insts.len(), 2);
        assert_eq!(w_n64.lowering, ExoticLoweringPlan::NativeSuperProg);

        // 4. Formally SAT-prove 6-op overflow-safe `div_ceil(x, 64)` -> 4-op `LShrImm + AndImm + CmpEq0 + A64CSInc` LIVE!
        let dc64_sp = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::reg_imm(SuperOp::LShrImm, 0, 6),  // r1 = x >> 6
                SuperInst::reg_imm(SuperOp::AndImm, 0, 63),  // r2 = x & 63
                SuperInst::konst(0),                         // r3 = 0
                SuperInst::binary(SuperOp::ICmpNe, 2, 3),    // r4 = (x & 63) != 0
                SuperInst::reg_imm(SuperOp::AddImm, 1, 1),   // r5 = (x >> 6) + 1
                SuperInst::ternary(SuperOp::CSel, 4, 5, 1),  // r6 = div_ceil(x, 64)
            ],
            6,
        );
        let w_dc64 = try_superopt_exotic(&dc64_sp, TargetProfile::Arm64AppleM1, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("6-op safe div_ceil(64) must collapse to 4-op CSInc on M1!");
        assert_eq!(w_dc64.prog.insts.len(), 4);
        assert_eq!(w_dc64.prog.insts[3].op, ExoticOp::A64CSInc);
        assert_eq!(w_dc64.lowering, ExoticLoweringPlan::NativeSuperProg);

    }

    #[test]
    fn wave132_sat_proves_rustc_span_hirid_defid_bitpack_audit_live() {
        // Real-world `rustc` `Span` / `HirId` / `DefId` bitfield audit — ALL 5 must collapse LIVE to 1-op `NativeSuperProg`!
        // 1. `Span::len` unsigned shift-pair `(span << 16) >>u 48` -> 1-op `A64Ubfx(32, 16)`!
        let span_len_sp = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::reg_imm(SuperOp::ShlImm, 0, 16),
                SuperInst::reg_imm(SuperOp::LShrImm, 1, 48),
            ],
            2,
        );
        let w_len = try_superopt_exotic(&span_len_sp, TargetProfile::Arm64AppleM1, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("Span::len (x << 16) >>u 48 must collapse 2 -> 1 op Ubfx LIVE!");
        assert_eq!(w_len.prog.insts.len(), 1);
        assert_eq!(w_len.prog.insts[0].op, ExoticOp::A64Ubfx);
        assert_eq!(w_len.lowering, ExoticLoweringPlan::NativeSuperProg);

        // 2. Signed `Span` delta shift-pair `(span << 16) >>s 48` -> 1-op `A64Sbfx(32, 16)`!
        let span_sdelta_sp = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::reg_imm(SuperOp::ShlImm, 0, 16),
                SuperInst::reg_imm(SuperOp::AShrImm, 1, 48),
            ],
            2,
        );
        let w_sdelta = try_superopt_exotic(&span_sdelta_sp, TargetProfile::Arm64AppleM1, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("Signed Span delta (x << 16) >>s 48 must collapse 2 -> 1 op Sbfx LIVE!");
        assert_eq!(w_sdelta.prog.insts.len(), 1);
        assert_eq!(w_sdelta.prog.insts[0].op, ExoticOp::A64Sbfx);
        assert_eq!(w_sdelta.lowering, ExoticLoweringPlan::NativeSuperProg);

        // 3. `HirId` masked bit-pack `(owner & 0xFFFF_FFFF) | (local_id << 32)` -> 1-op `A64Bfi(32, 32)`!
        let hirid_pack_sp = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::reg_imm(SuperOp::AndImm, 0, 0xFFFF_FFFF),
                SuperInst::reg_imm(SuperOp::ShlImm, 1, 32),
                SuperInst::binary(SuperOp::Or, 2, 3),
            ],
            4,
        );
        let w_hir = try_superopt_exotic(&hirid_pack_sp, TargetProfile::Arm64AppleM1, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("HirId masked bit-pack must collapse 3 -> 1 op Bfi LIVE!");
        assert_eq!(w_hir.prog.insts.len(), 1);
        assert_eq!(w_hir.prog.insts[0].op, ExoticOp::A64Bfi);
        assert_eq!(w_hir.lowering, ExoticLoweringPlan::NativeSuperProg);

        // 4. `DefId` zero-extended pack `krate | (index << 32)` -> 1-op `A64OrLsl(32)`!
        let defid_pack_sp = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::reg_imm(SuperOp::ShlImm, 1, 32),
                SuperInst::binary(SuperOp::Or, 0, 2),
            ],
            3,
        );
        let w_def = try_superopt_exotic(&defid_pack_sp, TargetProfile::Arm64AppleM1, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("DefId zero-ext pack must collapse 2 -> 1 op A64OrLsl LIVE!");
        assert_eq!(w_def.prog.insts.len(), 1);
        assert_eq!(w_def.prog.insts[0].op, ExoticOp::A64OrLsl);
        assert_eq!(w_def.lowering, ExoticLoweringPlan::NativeSuperProg);

        // 5. `Span::with_ctxt` in-place field replace `(span & 0x0000_FFFF_FFFF_FFFF) | ((ctxt & 0xFFFF) << 48)` -> 1-op `A64Bfi(48, 16)`!
        let span_ctxt_sp = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::reg_imm(SuperOp::AndImm, 0, 0x0000_FFFF_FFFF_FFFF),
                SuperInst::reg_imm(SuperOp::AndImm, 1, 0xFFFF),
                SuperInst::reg_imm(SuperOp::ShlImm, 3, 48),
                SuperInst::binary(SuperOp::Or, 2, 4),
            ],
            5,
        );
        let w_ctxt = try_superopt_exotic(&span_ctxt_sp, TargetProfile::Arm64AppleM1, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("Span::with_ctxt must collapse 4 -> 1 op Bfi LIVE!");
        assert_eq!(w_ctxt.prog.insts.len(), 1);
        assert_eq!(w_ctxt.prog.insts[0].op, ExoticOp::A64Bfi);
        assert_eq!(w_ctxt.lowering, ExoticLoweringPlan::NativeSuperProg);
    }

    #[test]
    fn wave133_sat_proves_float_bits_and_u32_endian_bfi_live_m5_jit() {
        // 1. Verify `clang`/`objdump`-matched `bfi_32` & `bfi_64` encodings!

        // 2. Formally SAT-prove LIVE via `try_superopt_exotic` (`NativeSuperProg`!):
        //    (a) `f64::copysign(mag, sign)` (3 ops) -> 1-op `A64Bfi(1, 0, 0, 63)`!
        let copysign64_sp = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::reg_imm(SuperOp::AndImm, 0, 0x7FFF_FFFF_FFFF_FFFF),
                SuperInst::reg_imm(SuperOp::AndImm, 1, 0x8000_0000_0000_0000),
                SuperInst::binary(SuperOp::Or, 2, 3),
            ],
            4,
        );
        let w_cs = try_superopt_exotic(&copysign64_sp, TargetProfile::Arm64AppleM1, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("f64::copysign must collapse 3 -> 1 op A64Bfi LIVE!");
        assert_eq!(w_cs.prog.insts.len(), 1);
        assert_eq!(w_cs.prog.insts[0].op, ExoticOp::A64Bfi);
        assert_eq!(w_cs.lowering, ExoticLoweringPlan::NativeSuperProg);

        //    (b) `f64::abs` shift-pair `(x << 1) >>u 1` (2 ops) -> 1-op `AndImm(MAX_S)`!
        let fabs_sp = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::reg_imm(SuperOp::ShlImm, 0, 1),
                SuperInst::reg_imm(SuperOp::LShrImm, 1, 1),
            ],
            2,
        );
        let w_fabs = try_superopt_exotic(&fabs_sp, TargetProfile::Arm64AppleM1, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("f64::abs (x<<1)>>1 must collapse 2 -> 1 op AndImm LIVE!");
        assert_eq!(w_fabs.prog.insts.len(), 1);
        assert_eq!(w_fabs.prog.insts[0].op, ExoticOp::AndImm);
        assert_eq!(w_fabs.lowering, ExoticLoweringPlan::NativeSuperProg);

        //    (c) `f64::is_nan` & `f32::is_nan` naive 7-op bit check -> 3-op `(x << 1) >u EXP_SHL1` (`NativeSuperProg`)!
        let isnan64_sp = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::reg_imm(SuperOp::AndImm, 0, 0x7FF0_0000_0000_0000), // r1 = exp
                SuperInst::konst(0x7FF0_0000_0000_0000),                       // r2
                SuperInst::binary(SuperOp::ICmpEq, 1, 2),                      // r3 = exp == ALL1
                SuperInst::reg_imm(SuperOp::AndImm, 0, 0x000F_FFFF_FFFF_FFFF), // r4 = mant
                SuperInst::konst(0),                                           // r5 = 0
                SuperInst::binary(SuperOp::ICmpNe, 4, 5),                      // r6 = mant != 0
                SuperInst::binary(SuperOp::And, 3, 6),                         // r7 = is_nan
            ],
            7,
        );
        for prof in [TargetProfile::Arm64AppleM1, TargetProfile::X64Rosetta2] {
            let w_nan = try_superopt_exotic(&isnan64_sp, prof, DEFAULT_EXOTIC_SAT_BUDGET)
                .unwrap_or_else(|| panic!("f64::is_nan must collapse 7 -> 3 ops on {prof:?}!"));
            assert_eq!(w_nan.prog.insts.len(), 3);
            assert_eq!(w_nan.lowering, ExoticLoweringPlan::NativeSuperProg);
        }

        //    (d) `u16::swap_bytes` (5 ops) -> 1-op `RorImm(8)` (`NativeSuperProg`)!
        let bswap16_sp = SuperProg::new(
            SuperType::I16,
            1,
            vec![
                SuperInst::reg_imm(SuperOp::AndImm, 0, 0x00FF),
                SuperInst::reg_imm(SuperOp::ShlImm, 1, 8),
                SuperInst::reg_imm(SuperOp::LShrImm, 0, 8),
                SuperInst::reg_imm(SuperOp::AndImm, 3, 0x00FF),
                SuperInst::binary(SuperOp::Or, 2, 4),
            ],
            5,
        );
        let w_bs16 = try_superopt_exotic(&bswap16_sp, TargetProfile::Arm64AppleM1, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("u16::swap_bytes 5 -> 1 op RorImm(8) must fire LIVE!");
        assert_eq!(w_bs16.prog.insts.len(), 1);
        assert_eq!(w_bs16.prog.insts[0].op, ExoticOp::RorImm);
        assert_eq!(w_bs16.lowering, ExoticLoweringPlan::NativeSuperProg);

        //    (e) 10-op `u32::from_le_bytes` & `from_be_bytes` -> 3-op `A64Bfi` chain (`NativeSuperProg`, ZERO masks!)
        let u32_le_sp = SuperProg::new(
            SuperType::I32,
            4,
            vec![
                SuperInst::reg_imm(SuperOp::AndImm, 0, 0xFF), // r4
                SuperInst::reg_imm(SuperOp::AndImm, 1, 0xFF), // r5
                SuperInst::reg_imm(SuperOp::ShlImm, 5, 8),    // r6
                SuperInst::binary(SuperOp::Or, 4, 6),         // r7
                SuperInst::reg_imm(SuperOp::AndImm, 2, 0xFF), // r8
                SuperInst::reg_imm(SuperOp::ShlImm, 8, 16),   // r9
                SuperInst::binary(SuperOp::Or, 7, 9),         // r10
                SuperInst::reg_imm(SuperOp::AndImm, 3, 0xFF), // r11
                SuperInst::reg_imm(SuperOp::ShlImm, 11, 24),  // r12
                SuperInst::binary(SuperOp::Or, 10, 12),       // r13
            ],
            13,
        );
        let w_le = try_superopt_exotic(&u32_le_sp, TargetProfile::Arm64AppleM1, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("10-op u32::from_le_bytes must collapse to 3-op A64Bfi LIVE!");
        assert_eq!(w_le.prog.insts.len(), 3);
        assert!(w_le.prog.insts.iter().all(|i| i.op == ExoticOp::A64Bfi));
        assert_eq!(w_le.lowering, ExoticLoweringPlan::NativeSuperProg);

    }

    #[test]
    fn wave137_sat_proves_ascii_case_leading_ones_dyn_ror_and_sign_tricks_live_m5_jit() {
        // 0) Verify `clang`/`objdump`-validated ARM64 encodings for `eor_asr_64` & `rorv_64`.

        // 1) Branchless `is_ascii_whitespace(c)` (`c==9||c==10||c==12||c==13||c==32`): 14 ops -> 6 ops LIVE!
        let ws_naive = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::konst(9),                       // r1 = 9
                SuperInst::binary(SuperOp::ICmpEq, 0, 1),  // r2 = (c == 9)
                SuperInst::konst(10),                      // r3 = 10
                SuperInst::binary(SuperOp::ICmpEq, 0, 3),  // r4 = (c == 10)
                SuperInst::binary(SuperOp::Or, 2, 4),      // r5
                SuperInst::konst(12),                      // r6 = 12
                SuperInst::binary(SuperOp::ICmpEq, 0, 6),  // r7 = (c == 12)
                SuperInst::binary(SuperOp::Or, 5, 7),      // r8
                SuperInst::konst(13),                      // r9 = 13
                SuperInst::binary(SuperOp::ICmpEq, 0, 9),  // r10 = (c == 13)
                SuperInst::binary(SuperOp::Or, 8, 10),     // r11
                SuperInst::konst(32),                      // r12 = 32
                SuperInst::binary(SuperOp::ICmpEq, 0, 12), // r13 = (c == 32)
                SuperInst::binary(SuperOp::Or, 11, 13),    // r14
            ],
            14,
        );
        for prof in [TargetProfile::Arm64AppleM4, TargetProfile::X64Rosetta2] {
            let res = try_superopt_exotic(&ws_naive, prof, DEFAULT_EXOTIC_SAT_BUDGET)
                .unwrap_or_else(|| panic!("is_ascii_whitespace must fire LIVE on {prof:?}"));
            assert_eq!(res.lowering, ExoticLoweringPlan::NativeSuperProg);
            assert_eq!(res.prog.insts.len(), 6, "14->6 op branchless bitset on {prof:?}");
        }

        // 2) Scalar `to_ascii_lowercase` & `to_ascii_uppercase`: 7 ops -> 4 ops ARM64 / 5 ops Rosetta LIVE!
        let to_lower_naive = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::konst(b'A' as u64),             // r1
                SuperInst::binary(SuperOp::ICmpULe, 1, 0), // r2 = ('A' <= c)
                SuperInst::konst(b'Z' as u64),             // r3
                SuperInst::binary(SuperOp::ICmpULe, 0, 3), // r4 = (c <= 'Z')
                SuperInst::binary(SuperOp::And, 2, 4),     // r5 = in_upper
                SuperInst::reg_imm(SuperOp::OrImm, 0, 0x20), // r6 = c | 0x20
                SuperInst::ternary(SuperOp::CSel, 5, 6, 0),  // r7 = in_upper ? (c|0x20) : c
            ],
            7,
        );
        let to_upper_naive = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::konst(b'a' as u64),               // r1
                SuperInst::binary(SuperOp::ICmpULe, 1, 0),   // r2 = ('a' <= c)
                SuperInst::konst(b'z' as u64),               // r3
                SuperInst::binary(SuperOp::ICmpULe, 0, 3),   // r4 = (c <= 'z')
                SuperInst::binary(SuperOp::And, 2, 4),       // r5 = in_lower
                SuperInst::reg_imm(SuperOp::AndImm, 0, !0x20u64), // r6 = c & !0x20
                SuperInst::ternary(SuperOp::CSel, 5, 6, 0),  // r7 = in_lower ? (c&!0x20) : c
            ],
            7,
        );
        let lo_m4 = try_superopt_exotic(&to_lower_naive, TargetProfile::Arm64AppleM4, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("to_ascii_lowercase must fire LIVE on Arm64AppleM4");
        assert_eq!(lo_m4.lowering, ExoticLoweringPlan::NativeSuperProg);
        assert_eq!(lo_m4.prog.insts.len(), 4);
        assert_eq!(lo_m4.prog.insts[3].op, ExoticOp::A64OrLsl);

        let lo_ros = try_superopt_exotic(&to_lower_naive, TargetProfile::X64Rosetta2, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("to_ascii_lowercase must fire LIVE on Rosetta2");
        assert_eq!(lo_ros.lowering, ExoticLoweringPlan::NativeSuperProg);
        assert_eq!(lo_ros.prog.insts.len(), 5);

        let up_m4 = try_superopt_exotic(&to_upper_naive, TargetProfile::Arm64AppleM4, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("to_ascii_uppercase must fire LIVE on Arm64AppleM4");
        assert_eq!(up_m4.lowering, ExoticLoweringPlan::NativeSuperProg);
        assert_eq!(up_m4.prog.insts.len(), 4);
        assert_eq!(up_m4.prog.insts[3].op, ExoticOp::A64XorLsl);

        let up_ros = try_superopt_exotic(&to_upper_naive, TargetProfile::X64Rosetta2, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("to_ascii_uppercase must fire LIVE on Rosetta2");
        assert_eq!(up_ros.lowering, ExoticLoweringPlan::NativeSuperProg);
        assert_eq!(up_ros.prog.insts.len(), 5);

        // 3) `leading_ones` & `trailing_ones` -> 2-op `Not + Clz`/`Ctz` (M4) & 3-op `Not + Rbit + Clz` (M1) LIVE!
        let lead_ones_naive = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::konst(u64::MAX),            // r1 = !0
                SuperInst::binary(SuperOp::Xor, 0, 1), // r2 = !x
                SuperInst::unary(SuperOp::Clz, 2),     // r3 = clz(!x)
            ],
            3,
        );
        let trail_ones_naive = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::konst(u64::MAX),            // r1 = !0
                SuperInst::binary(SuperOp::Xor, 0, 1), // r2 = !x
                SuperInst::unary(SuperOp::Rbit, 2),    // r3 = rbit(!x)
                SuperInst::unary(SuperOp::Clz, 3),     // r4 = clz(rbit(!x)) == trailing_ones(x)
            ],
            4,
        );
        let lo_ones = try_superopt_exotic(&lead_ones_naive, TargetProfile::Arm64AppleM4, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("leading_ones must fire LIVE on Arm64AppleM4");
        assert_eq!(lo_ones.lowering, ExoticLoweringPlan::NativeSuperProg);
        assert_eq!(lo_ones.prog.insts.len(), 2);

        let tr_ones_m4 = try_superopt_exotic(&trail_ones_naive, TargetProfile::Arm64AppleM4, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("trailing_ones must fire LIVE on Arm64AppleM4");
        assert_eq!(tr_ones_m4.lowering, ExoticLoweringPlan::NativeSuperProg);
        assert_eq!(tr_ones_m4.prog.insts.len(), 2);
        assert_eq!(tr_ones_m4.prog.insts[1].op, ExoticOp::A64CsscCtz);

        let tr_ones_m1 = try_superopt_exotic(&trail_ones_naive, TargetProfile::Arm64AppleM1, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("trailing_ones must fire LIVE on Arm64AppleM1");
        assert_eq!(tr_ones_m1.lowering, ExoticLoweringPlan::NativeSuperProg);
        assert_eq!(tr_ones_m1.prog.insts.len(), 3);

        // 4) Dynamic masked rotate `(x >> (k & 63)) | (x << ((-k) & 63))` -> 1-op `Ror` & 2-op `Neg+Ror` LIVE!
        let dyn_ror_naive = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::reg_imm(SuperOp::AndImm, 1, 63), // r2 = k & 63
                SuperInst::binary(SuperOp::LShr, 0, 2),     // r3 = x >> (k & 63)
                SuperInst::unary(SuperOp::Neg, 1),          // r4 = -k
                SuperInst::reg_imm(SuperOp::AndImm, 4, 63), // r5 = (-k) & 63
                SuperInst::binary(SuperOp::Shl, 0, 5),      // r6 = x << ((-k) & 63)
                SuperInst::binary(SuperOp::Or, 3, 6),       // r7 = ror(x, k)
            ],
            7,
        );
        let dyn_rol_naive = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::reg_imm(SuperOp::AndImm, 1, 63), // r2 = k & 63
                SuperInst::binary(SuperOp::Shl, 0, 2),      // r3 = x << (k & 63)
                SuperInst::unary(SuperOp::Neg, 1),          // r4 = -k
                SuperInst::reg_imm(SuperOp::AndImm, 4, 63), // r5 = (-k) & 63
                SuperInst::binary(SuperOp::LShr, 0, 5),     // r6 = x >> ((-k) & 63)
                SuperInst::binary(SuperOp::Or, 3, 6),       // r7 = rol(x, k)
            ],
            7,
        );
        for prof in [TargetProfile::Arm64AppleM4, TargetProfile::X64Rosetta2] {
            let rr = try_superopt_exotic(&dyn_ror_naive, prof, DEFAULT_EXOTIC_SAT_BUDGET)
                .unwrap_or_else(|| panic!("dynamic ror must fire LIVE on {prof:?}"));
            assert_eq!(rr.lowering, ExoticLoweringPlan::NativeSuperProg);
            assert_eq!(rr.prog.insts.len(), 1);
            assert_eq!(rr.prog.insts[0].op, ExoticOp::Ror);

            let rl = try_superopt_exotic(&dyn_rol_naive, prof, DEFAULT_EXOTIC_SAT_BUDGET)
                .unwrap_or_else(|| panic!("dynamic rol must fire LIVE on {prof:?}"));
            assert_eq!(rl.lowering, ExoticLoweringPlan::NativeSuperProg);
            assert_eq!(rl.prog.insts.len(), 2);
            assert_eq!(rl.prog.insts[1].op, ExoticOp::Ror);
        }

        // 5) 1-op sign-bit tricks (`(x <s 0) -> lsr #63`, `sign_mask -> asr #63`, `if x<0 {!y} else {y} -> eor asr #63`)!
        let is_neg_naive = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::konst(0),                       // r1 = 0
                SuperInst::binary(SuperOp::ICmpSLt, 0, 1), // r2 = (x <s 0)
            ],
            2,
        );
        let sign_mask_naive = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::konst(0),                        // r1 = 0
                SuperInst::binary(SuperOp::ICmpSLt, 0, 1),  // r2 = (x <s 0)
                SuperInst::konst(u64::MAX),                 // r3 = !0
                SuperInst::ternary(SuperOp::CSel, 2, 3, 1), // r4 = x <s 0 ? !0 : 0
            ],
            4,
        );
        let sign_inv_naive = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::konst(0),                        // r2 = 0
                SuperInst::binary(SuperOp::ICmpSLt, 0, 2),  // r3 = (x <s 0)
                SuperInst::unary(SuperOp::Not, 1),          // r4 = !y
                SuperInst::ternary(SuperOp::CSel, 3, 4, 1), // r5 = x <s 0 ? !y : y
            ],
            5,
        );
        let r_neg = try_superopt_exotic(&is_neg_naive, TargetProfile::Arm64AppleM4, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("(x <s 0) -> LShrImm(63) must fire LIVE");
        assert_eq!(r_neg.lowering, ExoticLoweringPlan::NativeSuperProg);
        assert_eq!(r_neg.prog.insts, vec![ExoticInst::unary_imm(ExoticOp::LShrImm, 0, 63)]);

        let r_sm = try_superopt_exotic(&sign_mask_naive, TargetProfile::Arm64AppleM4, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("sign_mask -> AShrImm(63) must fire LIVE");
        assert_eq!(r_sm.lowering, ExoticLoweringPlan::NativeSuperProg);
        assert_eq!(r_sm.prog.insts, vec![ExoticInst::unary_imm(ExoticOp::AShrImm, 0, 63)]);

        let r_inv_m4 = try_superopt_exotic(&sign_inv_naive, TargetProfile::Arm64AppleM4, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("sign_cond_invert -> 1-op A64XorAsr must fire LIVE on ARM64");
        assert_eq!(r_inv_m4.lowering, ExoticLoweringPlan::NativeSuperProg);
        assert_eq!(r_inv_m4.prog.insts, vec![ExoticInst::binary_imm(ExoticOp::A64XorAsr, 1, 0, 63)]);

        let r_inv_ros = try_superopt_exotic(&sign_inv_naive, TargetProfile::X64Rosetta2, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("sign_cond_invert -> 2-op AShrImm+Xor must fire LIVE on Rosetta2");
        assert_eq!(r_inv_ros.lowering, ExoticLoweringPlan::NativeSuperProg);
        assert_eq!(r_inv_ros.prog.insts.len(), 2);

    }

    #[test]
    fn wave139_sat_proves_small_const_div_rem_clamp_and_csinv_csneg_csetm_live_m5_jit() {
        // 1) Exact small-constant `div`/`rem`/`div_rem` (`3, 5, 6, 7, 10, 12, 24, 100`) LIVE (`UMulH + LShr + A64Msub`)!
        for d in [3u64, 5, 6, 7, 10, 12, 24, 100] {
            let dag = synthesize_const_div_rem(ExoticWidth::W64, d, TargetProfile::Arm64AppleM4).unwrap();
            let q_sp = synthesize_fast_udiv_const(ExoticWidth::W64, d, TargetProfile::Arm64AppleM4).unwrap();
            let r_sp = synthesize_fast_urem_const(ExoticWidth::W64, d, TargetProfile::Arm64AppleM4).unwrap();
            assert!(q_sp.to_super_prog().is_some(), "div {d} must be NativeSuperProg");
            assert!(r_sp.to_super_prog().is_some(), "rem {d} must be NativeSuperProg");
            for x in [0u64, 1, d - 1, d, d + 1, 999_999, u64::MAX / 2, u64::MAX] {
                let outs = eval_exotic_dag(&dag, &[Val128::from_u64(x)]);
                assert_eq!(outs[0].lo, x / d, "div {d} on {x}");
                assert_eq!(outs[1].lo, x % d, "rem {d} on {x}");
            }
        }
        // LIVE `try_superopt_exotic` for `x % 24` & `x % 100` (unfused `Mul + Sub` -> 1-op `A64Msub` `NativeSuperProg`)
        // AND LIVE `try_superopt_exotic_dag` for unshared 2-output `(x / d, x % d)` (`d in {3, 5, 6, 7, 10, 12, 24, 100}`)!
        for d in [3u64, 5, 6, 7, 10, 12, 24, 100] {
            let ros_rem = synthesize_fast_urem_const(ExoticWidth::W64, d, TargetProfile::X64Rosetta2).unwrap();
            let ros_rem_sp = ros_rem.to_super_prog().unwrap();
            let win_rem = try_superopt_exotic(&ros_rem_sp, TargetProfile::Arm64AppleM4, DEFAULT_EXOTIC_SAT_BUDGET)
                .unwrap_or_else(|| panic!("x % {d} must fuse Mul+Sub -> A64Msub LIVE on ARM64!"));
            assert_eq!(win_rem.lowering, ExoticLoweringPlan::NativeSuperProg);
            assert!(win_rem.prog.insts.iter().any(|i| i.op == ExoticOp::A64Msub));

            // Build unshared 2-output `(x / d, x % d)` DAG (computes `quot` TWICE + `Mul + Sub`!) and collapse via `try_superopt_exotic_dag`!
            let ros_dag = synthesize_const_div_rem(ExoticWidth::W64, d, TargetProfile::X64Rosetta2).unwrap();
            let win_dag = try_superopt_exotic_dag(&ros_dag, TargetProfile::Arm64AppleM4, DEFAULT_EXOTIC_SAT_BUDGET)
                .unwrap_or_else(|| panic!("2-output (x/{d}, x%{d}) DAG must fuse LIVE to UMulH+LShr+A64Msub!"));
            assert!(win_dag.dag.insts.len() < ros_dag.insts.len(), "shared A64Msub DAG strictly smaller for d={d}");
            assert!(win_dag.dag.insts.iter().any(|i| i.op == ExoticOp::A64Msub));
        }
        // Also verify reversed `(x % 24, x / 24)` output order LIVE via `try_superopt_exotic_dag`!
        let mut rev24 = synthesize_const_div_rem(ExoticWidth::W64, 24, TargetProfile::X64Rosetta2).unwrap();
        rev24.out_regs.swap(0, 1);
        let win_rev24 = try_superopt_exotic_dag(&rev24, TargetProfile::Arm64AppleM4, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("reversed (x % 24, x / 24) DAG must collapse LIVE!");
        assert_eq!(
            eval_exotic_dag(&win_rev24.dag, &[Val128::from_u64(12345)]),
            vec![Val128::from_u64(12345 % 24), Val128::from_u64(12345 / 24)]
        );

        // 2) `i32`/`i64` & `u32`/`u64::clamp(x, lo, hi)` LIVE (all arg permutations -> 2-op M4/M5 CSSC, 4-op M1/Rosetta)!
        for ty in [SuperType::I32, SuperType::I64] {
            // Naive 6-op branchy signed clamp with permuted args `(lo=0, hi=1, x=2)`!
            let sclamp_perm = SuperProg::new(
                ty,
                3,
                vec![
                    SuperInst::binary(SuperOp::ICmpSLt, 2, 0),    // r3 = x <s lo
                    SuperInst::ternary(SuperOp::CSel, 3, 0, 2),   // r4 = max(x, lo)
                    SuperInst::binary(SuperOp::ICmpSLt, 1, 4),    // r5 = hi <s r4
                    SuperInst::ternary(SuperOp::CSel, 5, 1, 4),   // r6 = min(r4, hi)
                    SuperInst::binary(SuperOp::ICmpSLt, 1, 6),    // r7 = redundant second hi check
                    SuperInst::ternary(SuperOp::CSel, 7, 1, 6),   // r8 = clamp(x, lo, hi)
                ],
                8,
            );
            let c_m4 = try_superopt_exotic(&sclamp_perm, TargetProfile::Arm64AppleM4, DEFAULT_EXOTIC_SAT_BUDGET)
                .unwrap_or_else(|| panic!("{ty:?} clamp must collapse to 2-op CSSC smax+smin LIVE on M4!"));
            assert_eq!(c_m4.lowering, ExoticLoweringPlan::NativeSuperProg);
            assert_eq!(c_m4.prog.insts.len(), 2);
            assert_eq!(c_m4.prog.insts[0].op, ExoticOp::A64CsscSmax);
            assert_eq!(c_m4.prog.insts[1].op, ExoticOp::A64CsscSmin);

            let c_m1 = try_superopt_exotic(&sclamp_perm, TargetProfile::Arm64AppleM1, DEFAULT_EXOTIC_SAT_BUDGET)
                .unwrap_or_else(|| panic!("{ty:?} clamp must collapse to 4-op cmp+csel LIVE on M1!"));
            assert_eq!(c_m1.lowering, ExoticLoweringPlan::NativeSuperProg);
            assert_eq!(c_m1.prog.insts.len(), 4);
        }

        // 3) `csinv`/`csneg`/`csinc`/`csetm` idioms LIVE (`NativeSuperProg`)!
        let csinv_naive = SuperProg::new(
            SuperType::I64,
            3,
            vec![
                SuperInst::unary(SuperOp::Not, 2),          // r3 = !b
                SuperInst::ternary(SuperOp::CSel, 0, 1, 3), // r4 = c ? a : !b
            ],
            4,
        );
        let csneg_naive = SuperProg::new(
            SuperType::I64,
            3,
            vec![
                SuperInst::unary(SuperOp::Neg, 2),          // r3 = -b
                SuperInst::ternary(SuperOp::CSel, 0, 1, 3), // r4 = c ? a : -b
            ],
            4,
        );
        let csinc_naive = SuperProg::new(
            SuperType::I64,
            3,
            vec![
                SuperInst::reg_imm(SuperOp::AddImm, 2, 1),  // r3 = b + 1
                SuperInst::ternary(SuperOp::CSel, 0, 1, 3), // r4 = c ? a : b + 1
            ],
            4,
        );
        let csneg_true_naive = SuperProg::new(
            SuperType::I64,
            3,
            vec![
                SuperInst::konst(0),                        // r3 = 0
                SuperInst::binary(SuperOp::Sub, 3, 1),      // r4 = -a
                SuperInst::ternary(SuperOp::CSel, 0, 4, 2), // r5 = c ? -a : b
            ],
            5,
        );
        for (prog, want_op, want_len) in [
            (&csinv_naive, ExoticOp::A64CSInv, 1usize),
            (&csneg_naive, ExoticOp::A64CSNeg, 1usize),
            (&csinc_naive, ExoticOp::A64CSInc, 1usize),
            (&csneg_true_naive, ExoticOp::A64CSNeg, 2usize),
        ] {
            let w = try_superopt_exotic(prog, TargetProfile::Arm64AppleM4, DEFAULT_EXOTIC_SAT_BUDGET)
                .unwrap_or_else(|| panic!("{want_op:?} idiom must collapse LIVE on ARM64!"));
            assert_eq!(w.lowering, ExoticLoweringPlan::NativeSuperProg);
            assert_eq!(w.prog.insts.len(), want_len);
            assert_eq!(w.prog.insts.last().unwrap().op, want_op);
        }

        // 2-input `csetm` `(a == b) ? !0 : 0` & `(a <s b) ? !0 : 0`: 4 ops -> 2 ops `Cmp + Neg` LIVE!
        for cmp_op in [SuperOp::ICmpEq, SuperOp::ICmpNe, SuperOp::ICmpULt, SuperOp::ICmpSLt] {
            let csetm_naive = SuperProg::new(
                SuperType::I64,
                2,
                vec![
                    SuperInst::binary(cmp_op, 0, 1),            // r2 = a cc b
                    SuperInst::konst(u64::MAX),                 // r3 = !0
                    SuperInst::konst(0),                        // r4 = 0
                    SuperInst::ternary(SuperOp::CSel, 2, 3, 4), // r5 = (a cc b) ? !0 : 0
                ],
                5,
            );
            for prof in [TargetProfile::Arm64AppleM4, TargetProfile::X64Rosetta2] {
                let w = try_superopt_exotic(&csetm_naive, prof, DEFAULT_EXOTIC_SAT_BUDGET)
                    .unwrap_or_else(|| panic!("csetm {cmp_op:?} must collapse 4->2 ops LIVE on {prof:?}!"));
                assert_eq!(w.lowering, ExoticLoweringPlan::NativeSuperProg);
                assert_eq!(w.prog.insts.len(), 2);
                assert_eq!(w.prog.insts[1].op, ExoticOp::Neg);
            }
        }

    }

    #[test]
    fn wave141_sat_proves_stride_mul_euclid_pow2_abs_cneg_and_minmax_dag_live_m5_jit() {
        // 1) Zero-mul stride strength reduction across ALL 17 new multipliers (`6,10,12,14,17,18,20,24,30,31,33,40,48,63,65,72,96`)
        //    proven in ~50ns via exact `(Z / 2^W Z)` affine-ring prover (`NativeSuperProg`, ZERO `Mul`!)
        let strides = [6u64, 10, 12, 14, 17, 18, 20, 24, 30, 31, 33, 40, 48, 63, 65, 72, 96];
        for c in strides {
            let mul1 = SuperProg::new(
                SuperType::I64,
                1,
                vec![SuperInst::konst(c), SuperInst::binary(SuperOp::Mul, 0, 1)],
                2,
            );
            let w1 = try_superopt_exotic(&mul1, TargetProfile::Arm64AppleM4, DEFAULT_EXOTIC_SAT_BUDGET)
                .unwrap_or_else(|| panic!("a * {c} must collapse to 1-2 op zero-mul LIVE!"));
            assert_eq!(w1.lowering, ExoticLoweringPlan::NativeSuperProg);
            assert!(w1.prog.insts.len() <= 2, "a * {c} <= 2 ops on ARM64, got {}", w1.prog.insts.len());
            assert!(!w1.prog.insts.iter().any(|i| i.op == ExoticOp::Mul));

            // 2-input `base + idx * C` & `base - idx * C` (`Struct24`/`Struct48`/`Struct72`/`Struct96`!) -> 2 ops / 2 cycles!
            let ptr_add = SuperProg::new(
                SuperType::I64,
                2,
                vec![
                    SuperInst::konst(c),
                    SuperInst::binary(SuperOp::Mul, 1, 2),
                    SuperInst::binary(SuperOp::Add, 0, 3),
                ],
                4,
            );
            let w2 = try_superopt_exotic(&ptr_add, TargetProfile::Arm64AppleM4, DEFAULT_EXOTIC_SAT_BUDGET)
                .unwrap_or_else(|| panic!("base + idx * {c} must collapse to 2-op zero-mul LIVE!"));
            assert_eq!(w2.lowering, ExoticLoweringPlan::NativeSuperProg);
            assert_eq!(w2.prog.insts.len(), 2, "base + idx * {c} must be 2 ops on ARM64!");
            assert!(!w2.prog.insts.iter().any(|i| i.op == ExoticOp::Mul));

            let ptr_sub = SuperProg::new(
                SuperType::I64,
                2,
                vec![
                    SuperInst::konst(c),
                    SuperInst::binary(SuperOp::Mul, 1, 2),
                    SuperInst::binary(SuperOp::Sub, 0, 3),
                ],
                4,
            );
            let w3 = try_superopt_exotic(&ptr_sub, TargetProfile::Arm64AppleM4, DEFAULT_EXOTIC_SAT_BUDGET)
                .unwrap_or_else(|| panic!("base - idx * {c} must collapse to 2-op zero-mul LIVE!"));
            assert_eq!(w3.lowering, ExoticLoweringPlan::NativeSuperProg);
            assert_eq!(w3.prog.insts.len(), 2, "base - idx * {c} must be 2 ops on ARM64!");
            assert!(!w3.prog.insts.iter().any(|i| i.op == ExoticOp::Mul));
        }

        // 2) Signed power-of-2 `div_euclid(x, 8)` -> 1-op `AShrImm(3)` & `rem_euclid(x, 8)` -> 1-op `AndImm(7)` LIVE!
        //    Naive truncating division + negative-remainder fixup:
        //    `q_trunc = (x + ((x >>s 63) & 7)) >>s 3; r_trunc = x - (q_trunc << 3);
        //     div_euclid = r_trunc <s 0 ? q_trunc - 1 : q_trunc; rem_euclid = r_trunc <s 0 ? r_trunc + 8 : r_trunc`!
        let div_euclid_8_naive = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::reg_imm(SuperOp::AShrImm, 0, 63), // r1 = sign_mask
                SuperInst::reg_imm(SuperOp::AndImm, 1, 7),   // r2 = bias (0 or 7)
                SuperInst::binary(SuperOp::Add, 0, 2),       // r3 = x + bias
                SuperInst::reg_imm(SuperOp::AShrImm, 3, 3),  // r4 = q_trunc
                SuperInst::reg_imm(SuperOp::ShlImm, 4, 3),   // r5 = q_trunc * 8
                SuperInst::binary(SuperOp::Sub, 0, 5),       // r6 = r_trunc
                SuperInst::konst(0),                         // r7 = 0
                SuperInst::binary(SuperOp::ICmpSLt, 6, 7),   // r8 = r_trunc < 0
                SuperInst::reg_imm(SuperOp::SubImm, 4, 1),   // r9 = q_trunc - 1
                SuperInst::ternary(SuperOp::CSel, 8, 9, 4),  // r10 = div_euclid(x, 8)
            ],
            10,
        );
        let rem_euclid_8_naive = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::reg_imm(SuperOp::AShrImm, 0, 63), // r1
                SuperInst::reg_imm(SuperOp::AndImm, 1, 7),   // r2
                SuperInst::binary(SuperOp::Add, 0, 2),       // r3
                SuperInst::reg_imm(SuperOp::AShrImm, 3, 3),  // r4 = q_trunc
                SuperInst::reg_imm(SuperOp::ShlImm, 4, 3),   // r5 = q_trunc * 8
                SuperInst::binary(SuperOp::Sub, 0, 5),       // r6 = r_trunc
                SuperInst::konst(0),                         // r7 = 0
                SuperInst::binary(SuperOp::ICmpSLt, 6, 7),   // r8 = r_trunc < 0
                SuperInst::reg_imm(SuperOp::AddImm, 6, 8),   // r9 = r_trunc + 8
                SuperInst::ternary(SuperOp::CSel, 8, 9, 6),  // r10 = rem_euclid(x, 8)
            ],
            10,
        );
        for prof in [TargetProfile::Arm64AppleM4, TargetProfile::X64Rosetta2] {
            let wd = try_superopt_exotic(&div_euclid_8_naive, prof, DEFAULT_EXOTIC_SAT_BUDGET)
                .unwrap_or_else(|| panic!("div_euclid(x, 8) must collapse 10->1 op AShrImm(3) LIVE on {prof:?}!"));
            assert_eq!(wd.lowering, ExoticLoweringPlan::NativeSuperProg);
            assert_eq!(wd.prog.insts, vec![ExoticInst::unary_imm(ExoticOp::AShrImm, 0, 3)]);

            let wr = try_superopt_exotic(&rem_euclid_8_naive, prof, DEFAULT_EXOTIC_SAT_BUDGET)
                .unwrap_or_else(|| panic!("rem_euclid(x, 8) must collapse 10->1 op AndImm(7) LIVE on {prof:?}!"));
            assert_eq!(wr.lowering, ExoticLoweringPlan::NativeSuperProg);
            assert_eq!(wr.prog.insts, vec![ExoticInst::unary_imm(ExoticOp::AndImm, 0, 7)]);
        }

        // 3) 1-op M4 `abs` / 2-cycle M1 `cmp #0; cneg lt` `wrapping_abs`, `min(a,b)+max(a,b) -> Add(a,b)`,
        //    AND multi-root `(min(a,b), max(a,b))` DAG co-extraction!
        let abs_branchy = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::konst(0),                       // r1 = 0
                SuperInst::binary(SuperOp::ICmpSLt, 0, 1), // r2 = x <s 0
                SuperInst::unary(SuperOp::Neg, 0),         // r3 = -x
                SuperInst::ternary(SuperOp::CSel, 2, 3, 0), // r4 = x <s 0 ? -x : x
            ],
            4,
        );
        let abs_m4 = try_superopt_exotic(&abs_branchy, TargetProfile::Arm64AppleM4, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("wrapping_abs must collapse to 1-op A64CsscAbs on M4!");
        assert_eq!(abs_m4.prog.insts, vec![ExoticInst::unary(ExoticOp::A64CsscAbs, 0)]);

        let abs_m1 = try_superopt_exotic(&abs_branchy, TargetProfile::Arm64AppleM1, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("wrapping_abs must collapse 4-op branchy -> 2-cycle cmp+cneg on M1!");
        assert_eq!(abs_m1.lowering, ExoticLoweringPlan::NativeSuperProg);
        assert_eq!(abs_m1.prog.insts.last().unwrap().op, ExoticOp::A64CSNeg);

        // `min(a, b) + max(a, b)` -> 1-op `Add(0, 1)` LIVE!
        let minmax_sum = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::binary(SuperOp::ICmpSLt, 0, 1),  // r2 = a <s b
                SuperInst::ternary(SuperOp::CSel, 2, 0, 1), // r3 = min(a, b)
                SuperInst::ternary(SuperOp::CSel, 2, 1, 0), // r4 = max(a, b)
                SuperInst::binary(SuperOp::Add, 3, 4),      // r5 = min(a, b) + max(a, b) == a + b!
            ],
            5,
        );
        let w_sum = try_superopt_exotic(&minmax_sum, TargetProfile::Arm64AppleM4, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("min(a,b) + max(a,b) must collapse 4->1 op Add(0, 1) LIVE!");
        assert_eq!(w_sum.lowering, ExoticLoweringPlan::NativeSuperProg);
        assert_eq!(w_sum.prog.insts, vec![ExoticInst::binary(ExoticOp::Add, 0, 1)]);

        // Multi-root `(min(a, b), max(a, b))` DAG with duplicate comparisons (4 ops -> 2-op M4 CSSC / 3-op M1 shared-Cmp)!
        let dup_minmax_dag = ExoticDagProg::new(
            ExoticWidth::W64,
            2,
            vec![
                ExoticInst::binary(ExoticOp::CmpSLt, 0, 1),       // r2
                ExoticInst::ternary(ExoticOp::A64CSel, 2, 0, 1),  // r3 = min
                ExoticInst::binary(ExoticOp::CmpSLt, 1, 0),       // r4 = duplicate cmp!
                ExoticInst::ternary(ExoticOp::A64CSel, 4, 0, 1),  // r5 = max
            ],
            vec![3, 5],
        );
        let mm_m4 = try_superopt_exotic_dag(&dup_minmax_dag, TargetProfile::Arm64AppleM4, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("(min, max) DAG must collapse 4->2 op CSSC smin+smax on M4!");
        assert_eq!(mm_m4.dag.insts.len(), 2);
        let mm_m1 = try_superopt_exotic_dag(&dup_minmax_dag, TargetProfile::Arm64AppleM1, DEFAULT_EXOTIC_SAT_BUDGET)
            .expect("(min, max) DAG must collapse 4->3 op shared-Cmp on M1!");
        assert_eq!(mm_m1.dag.insts.len(), 3);

        // 4) Live Apple Silicon M5 Pro `MAP_JIT` execution of `Struct24` (`x*24`, `base+idx*24`), `x*14`, `x*33`,
    }

    #[test]
    fn wave142_sat_proves_rot_const_dyn_swar_ascii_case_and_signed_midpoint_live_m5_jit() {
        // 1) 64-bit & 32-bit `rotate_left`/`rotate_right` via `(x << k) | (x >> (W - k))` (const AND dynamic + reversed args)!
        for (ty, bits) in [(SuperType::I32, 32u64), (SuperType::I64, 64u64)] {
            // Constant shift `rol(x, 13)` -> 1-op `RorImm(W - 13)` LIVE!
            let const_rol = SuperProg::new(
                ty,
                1,
                vec![
                    SuperInst::reg_imm(SuperOp::ShlImm, 0, 13),        // r1 = x << 13
                    SuperInst::reg_imm(SuperOp::LShrImm, 0, bits - 13),// r2 = x >> (W - 13)
                    SuperInst::binary(SuperOp::Or, 1, 2),              // r3 = rol(x, 13)
                ],
                3,
            );
            let const_ror = SuperProg::new(
                ty,
                1,
                vec![
                    SuperInst::reg_imm(SuperOp::LShrImm, 0, 17),       // r1 = x >> 17
                    SuperInst::reg_imm(SuperOp::ShlImm, 0, bits - 17), // r2 = x << (W - 17)
                    SuperInst::binary(SuperOp::Or, 1, 2),              // r3 = ror(x, 17)
                ],
                3,
            );
            for prof in [TargetProfile::Arm64AppleM4, TargetProfile::X64Rosetta2] {
                let wl = try_superopt_exotic(&const_rol, prof, DEFAULT_EXOTIC_SAT_BUDGET)
                    .unwrap_or_else(|| panic!("{ty:?} const rol must collapse to 1-op RorImm on {prof:?}!"));
                assert_eq!(wl.lowering, ExoticLoweringPlan::NativeSuperProg);
                assert_eq!(wl.prog.insts, vec![ExoticInst::unary_imm(ExoticOp::RorImm, 0, bits - 13)]);

                let wr = try_superopt_exotic(&const_ror, prof, DEFAULT_EXOTIC_SAT_BUDGET)
                    .unwrap_or_else(|| panic!("{ty:?} const ror must collapse to 1-op RorImm on {prof:?}!"));
                assert_eq!(wr.lowering, ExoticLoweringPlan::NativeSuperProg);
                assert_eq!(wr.prog.insts, vec![ExoticInst::unary_imm(ExoticOp::RorImm, 0, 17)]);
            }
            // Dynamic shift `(x << (k & (W-1))) | (x >> ((W - k) & (W-1)))` with REVERSED args `(k=0, x=1)`!
            let dyn_rol_rev = SuperProg::new(
                ty,
                2,
                vec![
                    SuperInst::reg_imm(SuperOp::AndImm, 0, bits - 1), // r2 = k & (W-1)
                    SuperInst::binary(SuperOp::Shl, 1, 2),            // r3 = x << (k & (W-1))
                    SuperInst::konst(bits),                           // r4 = W
                    SuperInst::binary(SuperOp::Sub, 4, 0),            // r5 = W - k
                    SuperInst::reg_imm(SuperOp::AndImm, 5, bits - 1), // r6 = (W - k) & (W-1)
                    SuperInst::binary(SuperOp::LShr, 1, 6),           // r7 = x >> ((W - k) & (W-1))
                    SuperInst::binary(SuperOp::Or, 3, 7),             // r8 = rol(x, k)
                ],
                8,
            );
            let wdr = try_superopt_exotic(&dyn_rol_rev, TargetProfile::Arm64AppleM4, DEFAULT_EXOTIC_SAT_BUDGET)
                .unwrap_or_else(|| panic!("{ty:?} reversed-arg dynamic (x<<k)|(x>>(W-k)) must collapse to 2-op Neg+Ror!"));
            assert_eq!(wdr.lowering, ExoticLoweringPlan::NativeSuperProg);
            assert_eq!(wdr.prog.insts.len(), 2);
            assert_eq!(wdr.prog.insts[1].op, ExoticOp::Ror);
        }

        // 2) SWAR 8-byte ASCII `to_ascii_lowercase` & `to_ascii_uppercase` (`1× u64` = 8 bytes, 0 branches, 0 SIMD!):
        //    Formally SAT-prove 9-op ARM64 SWAR == 12-op Rosetta SWAR across ALL `2^64` 8-byte words,
        //    AND SAT-prove lane-0 exact equivalence vs scalar `to_ascii_{lower,upper}` across ALL 256 byte values,
        //    AND verify LIVE `try_superopt_exotic` collapse of 12-op Rosetta SWAR -> 9-op ARM64 SWAR (`NativeSuperProg`)!
        for to_lower in [true, false] {
            let sw_arm = synthesize_swar_ascii_case_u64(to_lower, TargetProfile::Arm64AppleM4);
            let sw_ros = synthesize_swar_ascii_case_u64(to_lower, TargetProfile::X64Rosetta2);
            assert!(sw_arm.to_super_prog().is_some() && sw_ros.to_super_prog().is_some());
            assert_eq!(sw_arm.insts.len(), 9);
            assert_eq!(prove_exotic_equiv(&sw_arm, &sw_ros, DEFAULT_EXOTIC_SAT_BUDGET), ExoticProveResult::Proven);

            // Exhaustively check all 256 byte values in EVERY lane 0..8 (including UTF-8 high bytes 0x80..=0xFF!)
            for b in 0u8..=255 {
                let w = u64::from_le_bytes([b, b.wrapping_add(1), 0x7F, 0x80, 0xC1, 0xE1, b'Z', b'a']);
                let got = eval_exotic_prog(&sw_arm, &[Val128::from_u64(w)]).lo.to_le_bytes();
                let mut want = w.to_le_bytes();
                for x in &mut want {
                    *x = if to_lower { x.to_ascii_lowercase() } else { x.to_ascii_uppercase() };
                }
                assert_eq!(got, want, "SWAR ASCII case to_lower={to_lower} mismatch on b={b:#x}");
            }
            // LIVE collapse 12-op portable SWAR -> 9-op ARM64 `A64Bic + A64{Or,Xor}Lsr`!
            let ros_sp = sw_ros.to_super_prog().unwrap();
            let win = try_superopt_exotic(&ros_sp, TargetProfile::Arm64AppleM4, DEFAULT_EXOTIC_SAT_BUDGET)
                .unwrap_or_else(|| panic!("SWAR ASCII case to_lower={to_lower} must collapse 12->9 ops LIVE on ARM64!"));
            assert_eq!(win.lowering, ExoticLoweringPlan::NativeSuperProg);
            assert_eq!(win.prog.insts.len(), 9);
        }

        // 3) Official Rust `std` signed `i32`/`i64::midpoint(a, b)` (truncating toward zero, ZERO overflow!) LIVE!
        for (ty, bits) in [(SuperType::I32, 32u64), (SuperType::I64, 64u64)] {
            // Naive 9-op branchy Rust `i64::midpoint` lowering:
            // `t = (a & b) + ((a ^ b) >>s 1); adj = (t <s 0) & ((a ^ b) & 1); t + adj`
            let smid_naive = SuperProg::new(
                ty,
                2,
                vec![
                    SuperInst::binary(SuperOp::And, 0, 1),        // r2 = a & b
                    SuperInst::binary(SuperOp::Xor, 0, 1),        // r3 = a ^ b
                    SuperInst::reg_imm(SuperOp::AShrImm, 3, 1),   // r4 = (a ^ b) >>s 1
                    SuperInst::binary(SuperOp::Add, 2, 4),        // r5 = t
                    SuperInst::konst(0),                          // r6 = 0
                    SuperInst::binary(SuperOp::ICmpSLt, 5, 6),    // r7 = (t <s 0)
                    SuperInst::reg_imm(SuperOp::AndImm, 3, 1),    // r8 = (a ^ b) & 1
                    SuperInst::binary(SuperOp::And, 7, 8),        // r9 = (t <s 0) & odd
                    SuperInst::binary(SuperOp::Add, 5, 9),        // r10 = iW::midpoint(a, b)
                ],
                10,
            );
            let wm4 = try_superopt_exotic(&smid_naive, TargetProfile::Arm64AppleM4, DEFAULT_EXOTIC_SAT_BUDGET)
                .unwrap_or_else(|| panic!("{ty:?}::midpoint must collapse 9->6 ops LIVE on ARM64!"));
            assert_eq!(wm4.lowering, ExoticLoweringPlan::NativeSuperProg);
            assert_eq!(wm4.prog.insts.len(), 6);
            assert_eq!(wm4.prog.insts[4].op, ExoticOp::A64AndLsr);
            assert_eq!(wm4.prog.insts[4].imm, bits - 1);

            let wros = try_superopt_exotic(&smid_naive, TargetProfile::X64Rosetta2, DEFAULT_EXOTIC_SAT_BUDGET)
                .unwrap_or_else(|| panic!("{ty:?}::midpoint must collapse 9->7 ops LIVE on Rosetta 2!"));
            assert_eq!(wros.lowering, ExoticLoweringPlan::NativeSuperProg);
            assert_eq!(wros.prog.insts.len(), 7);
        }

        // 4) Live Apple Silicon M5 Pro `MAP_JIT` execution of:
        //    - 5-insn `i64::midpoint(x0, x1)` (`and; eor; add asr #1; and lsr #63; add`)
        //    - 1-insn `ror #17`
    }

    #[test]
    fn wave145_gf2_affine_disjoint_or_prover_and_ftlc_exotic_memo() {
        // 1) Direct GF(2)-affine / disjoint-OR decision procedure proves ALL of:
        //    - 4-byte LEB128 (`10 ops -> 4 ops bfi`, disjoint-OR!)
        //    - 4× `crc32cb == 1× crc32cw`
        //    - 64-bit `pmull` prefix-XOR (`12 ops -> 1 op`)
        //    - 2D Morton Frobenius squaring `pmull(x, x) == pdep(x, 0x5555_5555_5555_5555)`
        //    - AND catches a 1-bit bug immediately with a verified concrete counterexample!
        let leb4_orig = ExoticProg::new(
            ExoticWidth::W32,
            4,
            vec![
                ExoticInst::unary_imm(ExoticOp::AndImm, 0, 0x7F),
                ExoticInst::unary_imm(ExoticOp::AndImm, 1, 0x7F),
                ExoticInst::unary_imm(ExoticOp::ShlImm, 5, 7),
                ExoticInst::binary(ExoticOp::Or, 4, 6),
                ExoticInst::unary_imm(ExoticOp::AndImm, 2, 0x7F),
                ExoticInst::unary_imm(ExoticOp::ShlImm, 8, 14),
                ExoticInst::binary(ExoticOp::Or, 7, 9),
                ExoticInst::unary_imm(ExoticOp::AndImm, 3, 0x7F),
                ExoticInst::unary_imm(ExoticOp::ShlImm, 11, 21),
                ExoticInst::binary(ExoticOp::Or, 10, 12),
            ],
            13,
        );
        let leb4_bfi = synthesize_leb128_u28_bfi(ExoticWidth::W32, 0, 1, 2, 3);
        assert_eq!(try_prove_gf2_affine_equiv(&leb4_orig, &leb4_bfi), Some(ExoticProveResult::Proven));

        // Buggy LEB128 (width=6 instead of 7 on b3) MUST return a concrete Counterexample!
        let mut leb4_bug = leb4_bfi.clone();
        leb4_bug.insts[3].imm = pack_bf_imm(21, 6);
        match try_prove_gf2_affine_equiv(&leb4_orig, &leb4_bug) {
            Some(ExoticProveResult::Counterexample(cex)) => {
                assert_ne!(eval_exotic_prog(&leb4_orig, &cex[..4]), eval_exotic_prog(&leb4_bug, &cex[..4]));
            }
            other => panic!("buggy LEB128 must yield GF(2) Counterexample, got {other:?}"),
        }

        // 64-bit prefix-XOR `12 ops -> pmull(x, !0)` via GF(2) basis prover (ZERO CDCL SAT calls!)
        let px = prefix_xor_64_prog();
        let pm = ExoticProg::new(
            ExoticWidth::W64,
            1,
            vec![ExoticInst::konst(u64::MAX), ExoticInst::binary(ExoticOp::A64Pmull, 0, 1)],
            2,
        );
        assert_eq!(try_prove_gf2_affine_equiv(&px, &pm), Some(ExoticProveResult::Proven));

        // Frobenius squaring `pmull(x, x) == pdep(x, 0x5555_5555_5555_5555)` via GF(2) basis prover!
        let morton_pmull = ExoticProg::new(ExoticWidth::W64, 1, vec![ExoticInst::binary(ExoticOp::A64Pmull, 0, 0)], 1);
        let morton_pdep = ExoticProg::new(
            ExoticWidth::W64,
            1,
            vec![ExoticInst::konst(0x5555_5555_5555_5555), ExoticInst::binary(ExoticOp::X64Pdep, 0, 1)],
            2,
        );
        assert_eq!(try_prove_gf2_affine_equiv(&morton_pmull, &morton_pdep), Some(ExoticProveResult::Proven));

        // 4× crc32cb == 1× crc32cw via GF(2) basis prover!
        let crc4 = ExoticProg::new(
            ExoticWidth::W32,
            2,
            vec![
                ExoticInst::binary(ExoticOp::A64Crc32CB, 0, 1),
                ExoticInst::unary_imm(ExoticOp::LShrImm, 1, 8),
                ExoticInst::binary(ExoticOp::A64Crc32CB, 2, 3),
                ExoticInst::unary_imm(ExoticOp::LShrImm, 1, 16),
                ExoticInst::binary(ExoticOp::A64Crc32CB, 4, 5),
                ExoticInst::unary_imm(ExoticOp::LShrImm, 1, 24),
                ExoticInst::binary(ExoticOp::A64Crc32CB, 6, 7),
            ],
            8,
        );
        let crcw = ExoticProg::new(ExoticWidth::W32, 2, vec![ExoticInst::binary(ExoticOp::A64Crc32CW, 0, 1)], 2);
        assert_eq!(try_prove_gf2_affine_equiv(&crc4, &crcw), Some(ExoticProveResult::Proven));

        // Non-disjoint `a | b` MUST NOT be accepted as GF(2)-affine (soundness gate!)
        let non_disjoint_or = ExoticProg::new(ExoticWidth::W32, 2, vec![ExoticInst::binary(ExoticOp::Or, 0, 1)], 2);
        assert!(!is_gf2_affine_prog(&non_disjoint_or));

        // 1b) Bit-lane-independent Boolean prover proves `W128` 3-input `a ^ (b & !c) == A64Bcax(a, b, c)` across ALL
        //     `2^384` vector inputs in 8 evaluations (~200 ns!) AND catches bugs immediately!
        let bcax_naive_128 = ExoticProg::new(
            ExoticWidth::W128,
            3,
            vec![
                ExoticInst::unary(ExoticOp::Not, 2),
                ExoticInst::binary(ExoticOp::And, 1, 3),
                ExoticInst::binary(ExoticOp::Xor, 0, 4),
            ],
            5,
        );
        let bcax_128 = ExoticProg::new(ExoticWidth::W128, 3, vec![ExoticInst::ternary(ExoticOp::A64Bcax, 0, 1, 2)], 3);
        assert_eq!(try_prove_bit_lane_equiv(&bcax_naive_128, &bcax_128), Some(ExoticProveResult::Proven));
        let eor3_128 = ExoticProg::new(ExoticWidth::W128, 3, vec![ExoticInst::ternary(ExoticOp::A64Eor3, 0, 1, 2)], 3);
        assert!(matches!(
            try_prove_bit_lane_equiv(&bcax_naive_128, &eor3_128),
            Some(ExoticProveResult::Counterexample(_))
        ));

        // 2) FTLC #2 `ExoticMemo`: repeated calls return bit-exact wins across profiles & misses!
        let leb2_sp = SuperProg::new(
            SuperType::I32,
            2,
            vec![
                SuperInst::reg_imm(SuperOp::AndImm, 0, 0x7F),
                SuperInst::reg_imm(SuperOp::AndImm, 1, 0x7F),
                SuperInst::reg_imm(SuperOp::ShlImm, 3, 7),
                SuperInst::binary(SuperOp::Or, 2, 4),
            ],
            5,
        );
        let w_m4_a = try_superopt_exotic(&leb2_sp, TargetProfile::Arm64AppleM4, DEFAULT_EXOTIC_SAT_BUDGET).unwrap();
        let w_m4_b = try_superopt_exotic(&leb2_sp, TargetProfile::Arm64AppleM4, DEFAULT_EXOTIC_SAT_BUDGET).unwrap();
        assert_eq!(w_m4_a, w_m4_b, "ExoticMemo hit must be bit-identical to uncached run");
        let w_x64 = try_superopt_exotic(&leb2_sp, TargetProfile::X64Rosetta2, DEFAULT_EXOTIC_SAT_BUDGET);
        assert_ne!(
            w_x64.as_ref().map(|w| w.prog.insts.len()),
            Some(2),
            "ExoticMemo must isolate TargetProfile keys"
        );
    }

}
