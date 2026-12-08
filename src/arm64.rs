//! Native Apple Silicon ARM64 (AArch64) GPU machine-code backend & `MAP_JIT` executor (Track 3).
//!
//! Lowers flat 64-bit register MIR (`CompiledProgram`) into native Apple Silicon AArch64
//! machine code (`u32[]`) in 3 fully parallel Metal GPU passes with zero linker and zero LLVM:
//!   1. `arm64_measure_insns` (1 GPU thread / MIR insn) — exact AArch64 word count per MIR insn
//!   2. `scan::encode_scan_u32` (hardware-SIMD GPU prefix sum) — exact word offset of every insn & fn
//!   3. `arm64_emit_code` (1 GPU thread / MIR insn) — parallel code emission + exact B/BL relocations
//!
//! Executable code is loaded directly into macOS `MAP_JIT` memory with `pthread_jit_write_protect_np`
//! and `sys_icache_invalidate`, callable directly from Rust via Darwin AAPCS64 (`extern "C" fn`).

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::io::Write as _;
use std::time::Instant;

use crate::bytecode::*;
use crate::compiler::CompiledProgram;
use crate::metal::MetalContext;
use crate::scan::{self, SCAN_KERNELS, SHADER_SCAN};

const SHADER_COMMON: &str = include_str!("shaders/common.metal");

/// Embedded Metal compute shader source for GPU-parallel ARM64 code generation.
pub const SHADER_ARM64: &str = include_str!("shaders/arm64.metal");

/// Metal compute kernel names exported by `SHADER_ARM64`.
pub const ARM64_KERNELS: &[&str] = &["arm64_measure_insns", "arm64_emit_code"];

/// Maximum signed 26-bit branch reach in 32-bit instruction words (±128 MB), with headroom for runtime stubs.
const MAX_ARM64_WORDS: usize = 0x01FF_FF00;

/// Number of runtime builtins in the unified dispatch stub table (`BUILTIN_*` `0..=8`).
pub const RT_NUM_BUILTINS: u32 = 9;

/// Size of each builtin jump stub in 32-bit instruction words (4 words = 16 bytes).
pub const RT_STUB_WORDS: u32 = 4;

/// Total size of the builtin stub table in 32-bit instruction words (36 words = 144 bytes).
pub const RT_TABLE_WORDS: u32 = RT_NUM_BUILTINS * RT_STUB_WORDS;

/// Word offset of the 16-byte-aligned builtin stub table immediately following user code.
#[inline]
pub const fn rt_table_word(total_arm64_words: u32) -> u32 {
    (total_arm64_words + 3) & !3
}

/// Word offset of the 16-byte-aligned read-only data section immediately following the stub table.
#[inline]
pub const fn rodata_word(total_arm64_words: u32) -> u32 {
    rt_table_word(total_arm64_words) + RT_TABLE_WORDS
}

pub const A64_FN_LEAF_FAST: u32 = 0x8000_0000;
pub const A64_FN_NO_ALLOCA: u32 = 0x4000_0000;
pub const A64_FN_SHRINK_WRAP: u32 = 0x2000_0000;
pub const A64_FN_LEAF_20: u32 = 0x1000_0000;
pub const A64_FN_SCRATCH4: u32 = 0x0800_0000;
pub const A64_FN_CALLEE_HW_SHIFT: u32 = 23;
pub const A64_FN_SCRATCH_X0: u32 = 0x0040_0000;
pub const A64_SHORT_FN_MAX: u32 = 16_384;

/// Per-function GPU metadata uploaded to `arm64_measure_insns` and `arm64_emit_code` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Arm64FnMeta {
    pub pc: u32,
    pub code_len: u32,
    pub param_count: u32,
    pub max_regs: u32, // bits 0..15 = effective regs (1..256); bit 31 = A64_FN_LEAF_FAST
}

const _: () = {
    assert!(std::mem::size_of::<Arm64FnMeta>() == 16);
};

/// Pure-Rust AArch64 machine-word encoders mirroring `src/shaders/arm64.metal` 1:1.
#[allow(dead_code)]
pub mod enc {
    pub const COND_EQ: u32 = 0x0;
    pub const COND_NE: u32 = 0x1;
    pub const COND_CS: u32 = 0x2; // carry set / unsigned >= (HS)
    pub const COND_HS: u32 = 0x2; // unsigned >=
    pub const COND_LO: u32 = 0x3; // unsigned < (CC)
    pub const COND_MI: u32 = 0x4; // negative / IEEE-754 f64 <
    pub const COND_PL: u32 = 0x5; // positive or zero / IEEE-754 !(f64 <)
    pub const COND_HI: u32 = 0x8; // unsigned > / IEEE-754 !(f64 <=)
    pub const COND_LS: u32 = 0x9; // unsigned <= / IEEE-754 f64 <=
    pub const COND_GE: u32 = 0xA; // signed >= / IEEE-754 f64 >=
    pub const COND_LT: u32 = 0xB; // signed <
    pub const COND_GT: u32 = 0xC; // signed > / IEEE-754 f64 >
    pub const COND_LE: u32 = 0xD; // signed <=

    #[inline]
    pub const fn stp_off(rt1: u32, rt2: u32, rn: u32, slot_off: i32) -> u32 {
        let imm7 = (slot_off as u32) & 0x7F;
        0xA900_0000 | (imm7 << 15) | ((rt2 & 31) << 10) | ((rn & 31) << 5) | (rt1 & 31)
    }

    #[inline]
    pub const fn ldp_off(rt1: u32, rt2: u32, rn: u32, slot_off: i32) -> u32 {
        let imm7 = (slot_off as u32) & 0x7F;
        0xA940_0000 | (imm7 << 15) | ((rt2 & 31) << 10) | ((rn & 31) << 5) | (rt1 & 31)
    }

    #[inline]
    pub const fn stp_d_off(dt1: u32, dt2: u32, rn: u32, slot_off: i32) -> u32 {
        let imm7 = (slot_off as u32) & 0x7F;
        0x6D00_0000 | (imm7 << 15) | ((dt2 & 31) << 10) | ((rn & 31) << 5) | (dt1 & 31)
    }

    #[inline]
    pub const fn ldp_d_off(dt1: u32, dt2: u32, rn: u32, slot_off: i32) -> u32 {
        let imm7 = (slot_off as u32) & 0x7F;
        0x6D40_0000 | (imm7 << 15) | ((dt2 & 31) << 10) | ((rn & 31) << 5) | (dt1 & 31)
    }

    #[inline]
    pub const fn stp_pre(rt1: u32, rt2: u32, rn: u32, slot_off: i32) -> u32 {
        let imm7 = (slot_off as u32) & 0x7F;
        0xA980_0000 | (imm7 << 15) | ((rt2 & 31) << 10) | ((rn & 31) << 5) | (rt1 & 31)
    }

    #[inline]
    pub const fn stp_post(rt1: u32, rt2: u32, rn: u32, slot_off: i32) -> u32 {
        let imm7 = (slot_off as u32) & 0x7F;
        0xA880_0000 | (imm7 << 15) | ((rt2 & 31) << 10) | ((rn & 31) << 5) | (rt1 & 31)
    }

    #[inline]
    pub const fn ldp_post(rt1: u32, rt2: u32, rn: u32, slot_off: i32) -> u32 {
        let imm7 = (slot_off as u32) & 0x7F;
        0xA8C0_0000 | (imm7 << 15) | ((rt2 & 31) << 10) | ((rn & 31) << 5) | (rt1 & 31)
    }

    #[inline]
    pub const fn str_uoff(rt: u32, rn: u32, slot: u32) -> u32 {
        0xF900_0000 | ((slot & 0xFFF) << 10) | ((rn & 31) << 5) | (rt & 31)
    }

    #[inline]
    pub const fn ldr_uoff(rt: u32, rn: u32, slot: u32) -> u32 {
        0xF940_0000 | ((slot & 0xFFF) << 10) | ((rn & 31) << 5) | (rt & 31)
    }

    #[inline]
    pub const fn strb_uoff(rt: u32, rn: u32, imm12: u32) -> u32 {
        0x3900_0000 | ((imm12 & 0xFFF) << 10) | ((rn & 31) << 5) | (rt & 31)
    }

    #[inline]
    pub const fn ldrb_uoff(rt: u32, rn: u32, imm12: u32) -> u32 {
        0x3940_0000 | ((imm12 & 0xFFF) << 10) | ((rn & 31) << 5) | (rt & 31)
    }

    #[inline]
    pub const fn ldr_lit(rt: u32, rel_words: i32) -> u32 {
        0x5800_0000 | (((rel_words as u32) & 0x7_FFFF) << 5) | (rt & 31)
    }

    #[inline]
    pub const fn str_reg_lsl3(rt: u32, rn: u32, rm: u32) -> u32 {
        0xF820_7800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rt & 31)
    }

    #[inline]
    pub const fn ldr_reg_lsl3(rt: u32, rn: u32, rm: u32) -> u32 {
        0xF860_7800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rt & 31)
    }

    #[inline]
    pub const fn add_imm(rd: u32, rn: u32, imm12: u32, shift12: u32) -> u32 {
        0x9100_0000 | ((shift12 & 1) << 22) | ((imm12 & 0xFFF) << 10) | ((rn & 31) << 5) | (rd & 31)
    }

    #[inline]
    pub const fn sub_imm(rd: u32, rn: u32, imm12: u32, shift12: u32) -> u32 {
        0xD100_0000 | ((shift12 & 1) << 22) | ((imm12 & 0xFFF) << 10) | ((rn & 31) << 5) | (rd & 31)
    }

    #[inline]
    pub const fn mov_sp(rd: u32, rn: u32) -> u32 {
        add_imm(rd, rn, 0, 0)
    }

    #[inline]
    pub const fn add_reg(rd: u32, rn: u32, rm: u32) -> u32 {
        0x8B00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
    }

    #[inline]
    pub const fn sub_reg(rd: u32, rn: u32, rm: u32) -> u32 {
        0xCB00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
    }

    #[inline]
    pub const fn add_ext_sp(rd: u32, rn: u32, rm: u32) -> u32 {
        0x8B20_6000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
    }

    #[inline]
    pub const fn add_sxtw(rd: u32, rn: u32, rm: u32) -> u32 {
        0x8B20_C000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
    }

    #[inline]
    pub const fn sub_ext_sp(rd: u32, rn: u32, rm: u32) -> u32 {
        0xCB20_6000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
    }

    #[inline]
    pub const fn neg_reg(rd: u32, rm: u32) -> u32 {
        sub_reg(rd, 31, rm)
    }

    #[inline]
    pub const fn mul(rd: u32, rn: u32, rm: u32) -> u32 {
        0x9B00_7C00 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
    }

    #[inline]
    pub const fn madd(rd: u32, rn: u32, rm: u32, ra: u32) -> u32 {
        0x9B00_0000 | ((rm & 31) << 16) | ((ra & 31) << 10) | ((rn & 31) << 5) | (rd & 31)
    }

    #[inline]
    pub const fn sdiv(rd: u32, rn: u32, rm: u32) -> u32 {
        0x9AC0_0C00 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
    }

    #[inline]
    pub const fn udiv(rd: u32, rn: u32, rm: u32) -> u32 {
        0x9AC0_0800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
    }

    #[inline]
    pub const fn msub(rd: u32, rn: u32, rm: u32, ra: u32) -> u32 {
        0x9B00_8000 | ((rm & 31) << 16) | ((ra & 31) << 10) | ((rn & 31) << 5) | (rd & 31)
    }

    #[inline]
    pub const fn and_reg(rd: u32, rn: u32, rm: u32) -> u32 {
        0x8A00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
    }

    #[inline]
    pub const fn bic_reg(rd: u32, rn: u32, rm: u32) -> u32 {
        0x8A20_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
    }

    #[inline]
    pub const fn orr_reg(rd: u32, rn: u32, rm: u32) -> u32 {
        0xAA00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
    }

    #[inline]
    pub const fn mov_reg(rd: u32, rm: u32) -> u32 {
        orr_reg(rd, 31, rm)
    }

    #[inline]
    pub const fn mov_w(rd: u32, rm: u32) -> u32 {
        0x2A00_03E0 | ((rm & 31) << 16) | (rd & 31)
    }

    #[inline]
    pub const fn eor_reg(rd: u32, rn: u32, rm: u32) -> u32 {
        0xCA00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
    }

    /// `EOR Xd, Xn, #0x8000_0000_0000_0000` (1-cycle IEEE-754 f64 sign-bit negate in GPR).
    #[inline]
    pub const fn eor_imm_signbit(rd: u32, rn: u32) -> u32 {
        0xD241_0000 | ((rn & 31) << 5) | (rd & 31)
    }

    /// `AND Xd, Xn, #0x7FFF_FFFF_FFFF_FFFF` (1-cycle IEEE-754 f64 abs in GPR).
    #[inline]
    pub const fn and_imm_clear_signbit(rd: u32, rn: u32) -> u32 {
        0x9240_F800 | ((rn & 31) << 5) | (rd & 31)
    }

    #[inline]
    pub const fn mvn_reg(rd: u32, rm: u32) -> u32 {
        0xAA20_0000 | ((rm & 31) << 16) | (31 << 5) | (rd & 31)
    }

    #[inline]
    pub const fn lslv(rd: u32, rn: u32, rm: u32) -> u32 {
        0x9AC0_2000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
    }

    #[inline]
    pub const fn asrv(rd: u32, rn: u32, rm: u32) -> u32 {
        0x9AC0_2800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
    }

    #[inline]
    pub const fn lsrv(rd: u32, rn: u32, rm: u32) -> u32 {
        0x9AC0_2400 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
    }

    #[inline]
    pub const fn lsl_imm(rd: u32, rn: u32, k: u32) -> u32 {
        let s = k & 63;
        let immr = (64 - s) & 63;
        let imms = 63 - s;
        0xD340_0000 | (immr << 16) | (imms << 10) | ((rn & 31) << 5) | (rd & 31)
    }

    #[inline]
    pub const fn asr_imm(rd: u32, rn: u32, k: u32) -> u32 {
        let s = k & 63;
        0x9340_0000 | (s << 16) | (63 << 10) | ((rn & 31) << 5) | (rd & 31)
    }

    #[inline]
    pub const fn lsr_imm(rd: u32, rn: u32, k: u32) -> u32 {
        let s = k & 63;
        0xD340_0000 | (s << 16) | (63 << 10) | ((rn & 31) << 5) | (rd & 31)
    }

    #[inline]
    pub const fn and_mask_imm(rd: u32, rn: u32, k: u32) -> u32 {
        // N=1, immr=0, imms=k-1 encodes low k-bit mask `(1u64 << k) - 1` for k in 1..=63.
        let imms = (k.saturating_sub(1)) & 63;
        0x9240_0000 | (imms << 10) | ((rn & 31) << 5) | (rd & 31)
    }

    #[inline]
    pub const fn ror64_imm(rd: u32, rn: u32, k: u32) -> u32 {
        let s = k & 63;
        0x93C0_0000 | ((rn & 31) << 16) | (s << 10) | ((rn & 31) << 5) | (rd & 31)
    }

    #[inline]
    pub const fn ror32_imm(rd: u32, rn: u32, k: u32) -> u32 {
        let s = k & 31;
        0x1380_0000 | ((rn & 31) << 16) | (s << 10) | ((rn & 31) << 5) | (rd & 31)
    }

    #[inline]
    pub const fn ldrb_reg(rt: u32, rn: u32, rm: u32) -> u32 {
        0x3860_6800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rt & 31)
    }

    #[inline]
    pub const fn strb_reg(rt: u32, rn: u32, rm: u32) -> u32 {
        0x3820_6800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rt & 31)
    }

    #[inline]
    pub const fn fmov_d_x(dd: u32, xn: u32) -> u32 {
        0x9E67_0000 | ((xn & 31) << 5) | (dd & 31)
    }

    #[inline]
    pub const fn fmov_x_d(xd: u32, dn: u32) -> u32 {
        0x9E66_0000 | ((dn & 31) << 5) | (xd & 31)
    }

    #[inline]
    pub const fn fadd(dd: u32, dn: u32, dm: u32) -> u32 {
        0x1E60_2800 | ((dm & 31) << 16) | ((dn & 31) << 5) | (dd & 31)
    }

    #[inline]
    pub const fn fsub(dd: u32, dn: u32, dm: u32) -> u32 {
        0x1E60_3800 | ((dm & 31) << 16) | ((dn & 31) << 5) | (dd & 31)
    }

    #[inline]
    pub const fn fmul(dd: u32, dn: u32, dm: u32) -> u32 {
        0x1E60_0800 | ((dm & 31) << 16) | ((dn & 31) << 5) | (dd & 31)
    }

    #[inline]
    pub const fn fmadd(dd: u32, dn: u32, dm: u32, da: u32) -> u32 {
        0x1F40_0000 | ((dm & 31) << 16) | ((da & 31) << 10) | ((dn & 31) << 5) | (dd & 31)
    }

    #[inline]
    pub const fn fdiv(dd: u32, dn: u32, dm: u32) -> u32 {
        0x1E60_1800 | ((dm & 31) << 16) | ((dn & 31) << 5) | (dd & 31)
    }

    #[inline]
    pub const fn fneg(dd: u32, dn: u32) -> u32 {
        0x1E61_4000 | ((dn & 31) << 5) | (dd & 31)
    }

    #[inline]
    pub const fn fabs(dd: u32, dn: u32) -> u32 {
        0x1E60_C000 | ((dn & 31) << 5) | (dd & 31)
    }

    #[inline]
    pub const fn fmov_d_d(dd: u32, dn: u32) -> u32 {
        0x1E60_4000 | ((dn & 31) << 5) | (dd & 31)
    }

    #[inline]
    pub const fn ldr_d_uoff(dt: u32, rn: u32, uimm12: u32) -> u32 {
        0xFD40_0000 | ((uimm12 & 0xFFF) << 10) | ((rn & 31) << 5) | (dt & 31)
    }

    #[inline]
    pub const fn str_d_uoff(dt: u32, rn: u32, uimm12: u32) -> u32 {
        0xFD00_0000 | ((uimm12 & 0xFFF) << 10) | ((rn & 31) << 5) | (dt & 31)
    }

    #[inline]
    pub const fn fsqrt(dd: u32, dn: u32) -> u32 {
        0x1E61_C000 | ((dn & 31) << 5) | (dd & 31)
    }

    /// `FRINTM Dd, Dn` (IEEE-754 floor: round toward -inf)
    #[inline]
    pub const fn frintm(dd: u32, dn: u32) -> u32 {
        0x1E65_4000 | ((dn & 31) << 5) | (dd & 31)
    }

    /// `FRINTP Dd, Dn` (IEEE-754 ceil: round toward +inf)
    #[inline]
    pub const fn frintp(dd: u32, dn: u32) -> u32 {
        0x1E64_C000 | ((dn & 31) << 5) | (dd & 31)
    }

    /// `FRINTA Dd, Dn` (IEEE-754 round: nearest, ties away from zero — matches Rust `f64::round`)
    #[inline]
    pub const fn frinta(dd: u32, dn: u32) -> u32 {
        0x1E66_4000 | ((dn & 31) << 5) | (dd & 31)
    }

    /// `FRINTZ Dd, Dn` (IEEE-754 trunc: round toward zero)
    #[inline]
    pub const fn frintz(dd: u32, dn: u32) -> u32 {
        0x1E65_C000 | ((dn & 31) << 5) | (dd & 31)
    }

    /// `CSEL Xd, Xn, Xm, cond`
    #[inline]
    pub const fn csel(rd: u32, rn: u32, rm: u32, cond: u32) -> u32 {
        0x9A80_0000 | ((rm & 31) << 16) | ((cond & 15) << 12) | ((rn & 31) << 5) | (rd & 31)
    }

    /// `FCSEL Dd, Dn, Dm, cond`
    #[inline]
    pub const fn fcsel(dd: u32, dn: u32, dm: u32, cond: u32) -> u32 {
        0x1E60_0C00 | ((dm & 31) << 16) | ((cond & 15) << 12) | ((dn & 31) << 5) | (dd & 31)
    }

    /// `CLZ Xd, Xn`
    #[inline]
    pub const fn clz_x(rd: u32, rn: u32) -> u32 {
        0xDAC0_1000 | ((rn & 31) << 5) | (rd & 31)
    }

    /// `CLZ Wd, Wn`
    #[inline]
    pub const fn clz_w(rd: u32, rn: u32) -> u32 {
        0x5AC0_1000 | ((rn & 31) << 5) | (rd & 31)
    }

    /// `RBIT Xd, Xn`
    #[inline]
    pub const fn rbit_x(rd: u32, rn: u32) -> u32 {
        0xDAC0_0000 | ((rn & 31) << 5) | (rd & 31)
    }

    /// `RBIT Wd, Wn`
    #[inline]
    pub const fn rbit_w(rd: u32, rn: u32) -> u32 {
        0x5AC0_0000 | ((rn & 31) << 5) | (rd & 31)
    }

    /// `REV Xd, Xn` (64-bit byte swap)
    #[inline]
    pub const fn rev_x(rd: u32, rn: u32) -> u32 {
        0xDAC0_0C00 | ((rn & 31) << 5) | (rd & 31)
    }

    /// `REV Wd, Wn` (32-bit byte swap, zero-extended to 64 bits)
    #[inline]
    pub const fn rev_w(rd: u32, rn: u32) -> u32 {
        0x5AC0_0800 | ((rn & 31) << 5) | (rd & 31)
    }

    /// `CNT Vd.8B, Vn.8B` (SIMD per-byte population count)
    #[inline]
    pub const fn cnt_8b(vd: u32, vn: u32) -> u32 {
        0x0E20_5800 | ((vn & 31) << 5) | (vd & 31)
    }

    /// `ADDV Bd, Vn.8B` (SIMD horizontal sum of 8 bytes into byte 0)
    #[inline]
    pub const fn addv_8b(vd: u32, vn: u32) -> u32 {
        0x0E31_B800 | ((vn & 31) << 5) | (vd & 31)
    }

    /// `UMOV Wd, Vn.B[0]` (zero-extend SIMD lane 0 byte into 64-bit GPR Xd)
    #[inline]
    pub const fn umov_b0(rd: u32, vn: u32) -> u32 {
        0x0E01_3C00 | ((vn & 31) << 5) | (rd & 31)
    }

    #[inline]
    pub const fn fcmp(dn: u32, dm: u32) -> u32 {
        0x1E60_2000 | ((dm & 31) << 16) | ((dn & 31) << 5)
    }

    #[inline]
    pub const fn scvtf(dd: u32, xn: u32) -> u32 {
        0x9E62_0000 | ((xn & 31) << 5) | (dd & 31)
    }

    #[inline]
    pub const fn ucvtf(dd: u32, xn: u32) -> u32 {
        0x9E63_0000 | ((xn & 31) << 5) | (dd & 31)
    }

    #[inline]
    pub const fn fcvtzs(xd: u32, dn: u32) -> u32 {
        0x9E78_0000 | ((dn & 31) << 5) | (xd & 31)
    }

    #[inline]
    pub const fn fcvtzu(xd: u32, dn: u32) -> u32 {
        0x9E79_0000 | ((dn & 31) << 5) | (xd & 31)
    }

    #[inline]
    pub const fn cmp_reg(rn: u32, rm: u32) -> u32 {
        0xEB00_001F | ((rm & 31) << 16) | ((rn & 31) << 5)
    }

    #[inline]
    pub const fn cmp_imm(rn: u32, imm12: u32) -> u32 {
        0xF100_001F | ((imm12 & 0xFFF) << 10) | ((rn & 31) << 5)
    }

    #[inline]
    pub const fn cmp_imm_sh12(rn: u32, imm12: u32) -> u32 {
        0xF140_001F | ((imm12 & 0xFFF) << 10) | ((rn & 31) << 5)
    }

    #[inline]
    pub const fn cset(rd: u32, cond: u32) -> u32 {
        0x9A9F_07E0 | (((cond ^ 1) & 0xF) << 12) | (rd & 31)
    }

    #[inline]
    pub const fn movz(rd: u32, imm16: u32, hw: u32) -> u32 {
        0xD280_0000 | ((hw & 3) << 21) | ((imm16 & 0xFFFF) << 5) | (rd & 31)
    }

    #[inline]
    pub const fn movn(rd: u32, imm16: u32, hw: u32) -> u32 {
        0x9280_0000 | ((hw & 3) << 21) | ((imm16 & 0xFFFF) << 5) | (rd & 31)
    }

    #[inline]
    pub const fn movk(rd: u32, imm16: u32, hw: u32) -> u32 {
        0xF280_0000 | ((hw & 3) << 21) | ((imm16 & 0xFFFF) << 5) | (rd & 31)
    }

    #[inline]
    pub const fn adr(rd: u32, imm21: i32) -> u32 {
        let u = (imm21 as u32) & 0x1F_FFFF;
        0x1000_0000 | ((u & 3) << 29) | (((u >> 2) & 0x7_FFFF) << 5) | (rd & 31)
    }

    #[inline]
    pub const fn b(rel_words: i32) -> u32 {
        0x1400_0000 | ((rel_words as u32) & 0x03FF_FFFF)
    }

    #[inline]
    pub const fn bl(rel_words: i32) -> u32 {
        0x9400_0000 | ((rel_words as u32) & 0x03FF_FFFF)
    }

    #[inline]
    pub const fn br(rn: u32) -> u32 {
        0xD61F_0000 | ((rn & 31) << 5)
    }

    #[inline]
    pub const fn blr(rn: u32) -> u32 {
        0xD63F_0000 | ((rn & 31) << 5)
    }

    #[inline]
    pub const fn b_cond(cond: u32, rel_words: i32) -> u32 {
        0x5400_0000 | (((rel_words as u32) & 0x7FFFF) << 5) | (cond & 0xF)
    }

    #[inline]
    pub const fn cbz(rt: u32, rel_words: i32) -> u32 {
        0xB400_0000 | (((rel_words as u32) & 0x7FFFF) << 5) | (rt & 31)
    }

    #[inline]
    pub const fn cbnz(rt: u32, rel_words: i32) -> u32 {
        0xB500_0000 | (((rel_words as u32) & 0x7FFFF) << 5) | (rt & 31)
    }

    #[inline]
    pub const fn ret() -> u32 {
        0xD65F_03C0
    }

    #[inline]
    pub const fn nop() -> u32 {
        0xD503_201F
    }

    #[inline]
    pub const fn svc(imm16: u32) -> u32 {
        0xD400_0001 | ((imm16 & 0xFFFF) << 5)
    }

    #[inline]
    pub const fn brk(imm16: u32) -> u32 {
        0xD420_0000 | ((imm16 & 0xFFFF) << 5)
    }
}

/// Metadata for a compiled function inside an `Arm64Binary` / `Arm64Jit`.
#[derive(Debug, Clone)]
pub struct Arm64FnEntry {
    pub name: String,
    pub word_offset: u32,
    pub byte_offset: usize,
    pub param_count: u32,
    pub max_regs: u32,
}

/// Compiled native AArch64 machine code buffer, read-only data & symbol table produced by `Arm64Backend`.
#[derive(Debug, Clone)]
pub struct Arm64Binary {
    pub words: Vec<u32>,
    pub rodata: Vec<u8>,
    pub functions: HashMap<String, Arm64FnEntry>,
    pub gpu_ms: f64,
    pub wall_ms: f64,
}

impl Arm64Binary {
    pub fn word_count(&self) -> usize {
        self.words.len()
    }

    pub fn byte_len(&self) -> usize {
        self.words.len() * std::mem::size_of::<u32>()
    }

    /// Map this binary (with runtime builtin stubs and rodata) into Apple Silicon executable
    /// `MAP_JIT` memory and invalidate icache.
    pub fn into_jit(self) -> Result<Arm64Jit, String> {
        Arm64Jit::from_words_and_rodata(&self.words, &self.rodata, self.functions)
    }

    /// Format a compact hex + symbol dump of the emitted AArch64 words.
    pub fn disassemble_hex(&self) -> String {
        let mut entries: Vec<&Arm64FnEntry> = self.functions.values().collect();
        entries.sort_by_key(|e| e.word_offset);

        let mut out = String::new();
        for (idx, entry) in entries.iter().enumerate() {
            let start = entry.word_offset as usize;
            let end = if idx + 1 < entries.len() { entries[idx + 1].word_offset as usize } else { self.words.len() };
            out.push_str(&format!(
                "fn {} @ +0x{:06x} (word {}, params={}, regs={}):\n",
                entry.name, entry.byte_offset, entry.word_offset, entry.param_count, entry.max_regs
            ));
            for (i, &w) in self.words[start.min(self.words.len())..end.min(self.words.len())].iter().enumerate() {
                out.push_str(&format!("  +0x{:06x}: {:08x}\n", (start + i) * 4, w));
            }
        }
        out
    }
}

/// Metal GPU-parallel ARM64 code generation backend.
pub struct Arm64Backend {
    ctx: MetalContext,
}

impl Arm64Backend {
    /// Initialize a standalone Metal compute context with `scan.metal` and `arm64.metal`.
    pub fn new() -> Result<Self, String> {
        let mut kernels = Vec::with_capacity(SCAN_KERNELS.len() + ARM64_KERNELS.len());
        kernels.extend_from_slice(SCAN_KERNELS);
        kernels.extend_from_slice(ARM64_KERNELS);

        let ctx = MetalContext::new(
            &[("common.metal", SHADER_COMMON), ("scan.metal", SHADER_SCAN), ("arm64.metal", SHADER_ARM64)],
            &kernels,
        )?;
        Ok(Self { ctx })
    }

    pub fn ctx(&self) -> &MetalContext {
        &self.ctx
    }

    /// Lower an entire `CompiledProgram` into native AArch64 machine code completely on the Metal GPU.
    pub fn compile(&self, prog: &CompiledProgram) -> Result<Arm64Binary, String> {
        Self::compile_on_ctx(&self.ctx, prog)
    }

    /// Lower a `CompiledProgram` on any `MetalContext` that has `SCAN_KERNELS` and `ARM64_KERNELS` loaded.
    pub fn compile_on_ctx(ctx: &MetalContext, prog: &CompiledProgram) -> Result<Arm64Binary, String> {
        let wall_t0 = Instant::now();
        let total_insns = prog.code.len();
        if total_insns == 0 {
            return Ok(Arm64Binary {
                words: Vec::new(),
                rodata: prog.rodata.clone(),
                functions: HashMap::new(),
                gpu_ms: 0.0,
                wall_ms: wall_t0.elapsed().as_secs_f64() * 1000.0,
            });
        }

        let fn_metas = build_fn_metas(prog)?;
        let num_fns = fn_metas.len();
        let num_fns_u32 = num_fns as u32;
        let total_insns_u32 = total_insns as u32;

        // Upload MIR instructions and sorted function metadata to unified memory.
        let mir_buf = ctx.upload_slice(&prog.code)?;
        let meta_buf = ctx.upload_slice(&fn_metas)?;
        let counts_buf = ctx.alloc_buffer::<u32>(total_insns)?;
        let offsets_buf = ctx.alloc_buffer::<u32>(total_insns)?;

        // Batch 1: Pass A (measure exact AArch64 word count/insn) + Pass B (SIMD exclusive prefix sum).
        let batch1 = ctx.begin_batch()?;
        batch1.bind_pipeline(ctx.pipeline("arm64_measure_insns"));
        batch1.set_buffer(0, &mir_buf);
        batch1.set_buffer(1, &meta_buf);
        batch1.set_buffer(2, &counts_buf);
        batch1.set_bytes(3, &num_fns_u32);
        batch1.set_bytes(4, &total_insns_u32);
        batch1.dispatch_threads(total_insns, SCAN_TG_SIZE);

        let scan_scratch = scan::encode_scan_u32(ctx, &batch1, &counts_buf, &offsets_buf, total_insns)?;
        let gpu_ms_1 = batch1.commit_and_wait()?;

        let total_arm64_words = scan::scan_u32_total(&scan_scratch) as usize;
        if total_arm64_words > MAX_ARM64_WORDS {
            return Err(format!(
                "ARM64 binary size ({} words) exceeds 26-bit PC-relative branch reach ({} words)",
                total_arm64_words, MAX_ARM64_WORDS
            ));
        }

        // Batch 2: Pass C (parallel AArch64 machine-code scatter + exact B/BL relocation).
        let words_buf = ctx.alloc_buffer::<u32>(total_arm64_words)?;
        let total_words_u32 = total_arm64_words as u32;

        let batch2 = ctx.begin_batch()?;
        batch2.bind_pipeline(ctx.pipeline("arm64_emit_code"));
        batch2.set_buffer(0, &mir_buf);
        batch2.set_buffer(1, &meta_buf);
        batch2.set_buffer(2, &offsets_buf);
        batch2.set_buffer(3, &words_buf);
        batch2.set_bytes(4, &num_fns_u32);
        batch2.set_bytes(5, &total_insns_u32);
        batch2.set_bytes(6, &total_words_u32);
        batch2.dispatch_threads(total_insns, SCAN_TG_SIZE);
        let gpu_ms_2 = batch2.commit_and_wait()?;

        // Zero-copy readback from unified memory.
        let words = words_buf.as_slice().to_vec();
        let offsets = offsets_buf.as_slice();
        let functions = build_fn_table(prog, offsets);

        Ok(Arm64Binary {
            words,
            rodata: prog.rodata.clone(),
            functions,
            gpu_ms: gpu_ms_1 + gpu_ms_2,
            wall_ms: wall_t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    /// Exact 1:1 CPU reference mirror of the 3-pass GPU pipeline (`arm64_measure_insns` ->
    /// prefix sum -> `arm64_emit_code`) for offline differential verification and testing.
    pub fn compile_cpu_reference(prog: &CompiledProgram) -> Result<Arm64Binary, String> {
        let wall_t0 = Instant::now();
        let total_insns = prog.code.len();
        if total_insns == 0 {
            return Ok(Arm64Binary {
                words: Vec::new(),
                rodata: prog.rodata.clone(),
                functions: HashMap::new(),
                gpu_ms: 0.0,
                wall_ms: wall_t0.elapsed().as_secs_f64() * 1000.0,
            });
        }

        let fn_metas = build_fn_metas(prog)?;

        // Pass A: measure exact AArch64 word count per MIR instruction.
        let mut counts = vec![0u32; total_insns];
        for gid in 0..total_insns {
            counts[gid] = cpu_ref::measure_insn(&prog.code, &fn_metas, gid);
        }

        // Pass B: exclusive prefix sum.
        let mut offsets = vec![0u32; total_insns];
        let mut acc = 0u32;
        for gid in 0..total_insns {
            offsets[gid] = acc;
            acc = acc.checked_add(counts[gid]).ok_or_else(|| "ARM64 word offset overflow".to_string())?;
        }
        let total_arm64_words = acc as usize;
        if total_arm64_words > MAX_ARM64_WORDS {
            return Err(format!(
                "ARM64 binary size ({} words) exceeds 26-bit PC-relative branch reach ({} words)",
                total_arm64_words, MAX_ARM64_WORDS
            ));
        }

        // Pass C: emit code & verify exact emitted word count matches Pass A for every single MIR insn.
        let mut words = vec![0u32; total_arm64_words];
        for gid in 0..total_insns {
            let start = offsets[gid] as usize;
            let end = cpu_ref::emit_insn(&prog.code, &fn_metas, &offsets, &mut words, gid);
            let emitted = (end - start) as u32;
            if emitted != counts[gid] {
                return Err(format!(
                    "Internal ARM64 measure/emit mismatch at MIR pc {}: measured {} words, emitted {} words",
                    gid, counts[gid], emitted
                ));
            }
        }

        let functions = build_fn_table(prog, &offsets);
        Ok(Arm64Binary {
            words,
            rodata: prog.rodata.clone(),
            functions,
            gpu_ms: 0.0,
            wall_ms: wall_t0.elapsed().as_secs_f64() * 1000.0,
        })
    }
}

/// Exact iterative backward dataflow liveness over a function's MIR to find `max(r + 1)` over all
/// virtual registers live across any `OP_CALL` or `OP_EXTERN_CALL`. Returns `None` if convergence
/// cap is exceeded (caller falls back to conservative callee-saved allocation).
fn compute_max_live_across_call(insns: &[u64]) -> Option<u32> {
    #[inline]
    fn set_r(bs: &mut [u64; 4], r: u8) {
        bs[(r >> 6) as usize] |= 1u64 << (r & 63);
    }
    #[inline]
    fn clr_r(bs: &mut [u64; 4], r: u8) {
        bs[(r >> 6) as usize] &= !(1u64 << (r & 63));
    }

    let len = insns.len();
    if len == 0 {
        return Some(0);
    }
    let mut live_in = vec![[0u64; 4]; len];
    let mut live_out = vec![[0u64; 4]; len];
    let max_iters = len.saturating_add(16).min(128);
    let mut converged = false;

    for _ in 0..max_iters {
        let mut changed = false;
        for i in (0..len).rev() {
            let w = insns[i];
            let (op, a, b, c, imm) = decode_insn(w);
            let mut out = [0u64; 4];
            if i + 1 < len && !matches!(op, OP_JMP | OP_RET | OP_RET_VOID | OP_TRAP) {
                for k in 0..4 {
                    out[k] |= live_in[i + 1][k];
                }
            }
            if matches!(op, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ) {
                let t = (i as i32) + imm;
                if t >= 0 && (t as usize) < len {
                    for k in 0..4 {
                        out[k] |= live_in[t as usize][k];
                    }
                }
            }

            let mut in_s = out;
            // Clear unconditionally defined register (OP_LOAD_HI32 is a read-modify-write, NOT a full def).
            if !matches!(
                op,
                OP_NOP
                    | OP_LOAD_HI32
                    | OP_JMP
                    | OP_JZ
                    | OP_JNZ
                    | OP_RET
                    | OP_RET_VOID
                    | OP_STORE64
                    | OP_STORE_IDX64
                    | OP_STORE8
                    | OP_BOUNDS_CHK
                    | OP_CMP_JZ
                    | OP_TRAP
                    | OP_STORE_IDX8
            ) {
                clr_r(&mut in_s, a);
            }
            // Add used registers.
            match op {
                OP_NOP | OP_LOAD_IMM | OP_JMP | OP_RET_VOID | OP_ALLOCA | OP_RODATA_ADDR | OP_TRAP => {}
                OP_LOAD_HI32 | OP_JZ | OP_JNZ | OP_RET => set_r(&mut in_s, a),
                OP_MOV | OP_NEG | OP_NOT | OP_BIT_NOT | OP_BOOL_NORM | OP_LOAD64 | OP_LOAD8 | OP_ADD_IMM | OP_FNEG
                | OP_FSQRT | OP_FABS | OP_FFLOOR | OP_FCEIL | OP_FROUND | OP_FTRUNC | OP_I64_TO_F64 | OP_U64_TO_F64
                | OP_F64_TO_I64 | OP_F64_TO_U64 | OP_SHL_IMM | OP_SHR_IMM | OP_LSHR_IMM | OP_AND_MASK | OP_ROR_IMM
                | OP_CLZ | OP_CTZ | OP_BSWAP | OP_POPCNT => set_r(&mut in_s, b),
                OP_STORE64 | OP_STORE8 => {
                    set_r(&mut in_s, a);
                    set_r(&mut in_s, b);
                }
                OP_BOUNDS_CHK => {
                    set_r(&mut in_s, a);
                    if c == 0 {
                        set_r(&mut in_s, b);
                    }
                }
                OP_CMP_JZ => {
                    set_r(&mut in_s, a);
                    if (c & CMP_FLAG_IMM8) == 0 {
                        set_r(&mut in_s, b);
                    }
                }
                OP_STORE_IDX64 => {
                    set_r(&mut in_s, a);
                    set_r(&mut in_s, b);
                    set_r(&mut in_s, c);
                }
                OP_STORE_IDX8 => {
                    set_r(&mut in_s, a);
                    set_r(&mut in_s, b);
                    if imm == 0 {
                        set_r(&mut in_s, c);
                    }
                }
                OP_CALL | OP_EXTERN_CALL => {
                    for k in 0..(c as usize) {
                        if (b as usize) + k < 256 {
                            set_r(&mut in_s, ((b as usize) + k) as u8);
                        }
                    }
                }
                OP_MADD | OP_MSUB | OP_FMADD | OP_SELECT => {
                    set_r(&mut in_s, b);
                    set_r(&mut in_s, c);
                    set_r(&mut in_s, (imm as u32 & 0xFF) as u8);
                }
                OP_CMP_SELECT => {
                    let u = imm as u32;
                    let fl = ((u >> 16) & 0xFF) as u8;
                    set_r(&mut in_s, b);
                    set_r(&mut in_s, c);
                    set_r(&mut in_s, (u & 0xFF) as u8);
                    if (fl & CMP_FLAG_IMM8) == 0 {
                        set_r(&mut in_s, ((u >> 8) & 0xFF) as u8);
                    }
                }
                _ => {
                    set_r(&mut in_s, b);
                    set_r(&mut in_s, c);
                }
            }

            if out != live_out[i] || in_s != live_in[i] {
                live_out[i] = out;
                live_in[i] = in_s;
                changed = true;
            }
        }
        if !changed {
            converged = true;
            break;
        }
    }
    if !converged {
        return None;
    }

    let mut cross = [0u64; 4];
    for i in 0..len {
        let (op, a, _, _, _) = decode_insn(insns[i]);
        if op == OP_CALL || op == OP_EXTERN_CALL {
            let mut after = live_out[i];
            clr_r(&mut after, a); // `a` is written AFTER the call returns
            for k in 0..4 {
                cross[k] |= after[k];
            }
        }
    }
    let mut highest_plus1 = 0u32;
    for word_i in (0..4).rev() {
        let bits = cross[word_i];
        if bits != 0 {
            highest_plus1 = (word_i as u32) * 64 + (64 - bits.leading_zeros());
            break;
        }
    }
    Some(highest_plus1)
}

pub fn build_fn_metas(prog: &CompiledProgram) -> Result<Vec<Arm64FnMeta>, String> {
    if prog.functions.is_empty() {
        return Err("CompiledProgram has no function metadata (use compile(), not compile_fast_bench())".to_string());
    }
    let total_insns = prog.code.len() as u32;
    let mut metas: Vec<Arm64FnMeta> = Vec::with_capacity(prog.functions.len());
    for f in &prog.functions {
        if f.code_len == 0 {
            continue;
        }
        if f.param_count > 256 {
            return Err(format!("Function '{}' has {} parameters (max 256 virtual registers)", f.name, f.param_count));
        }
        if f.pc.saturating_add(f.code_len) > total_insns {
            return Err(format!(
                "Function '{}' MIR range {}..{} exceeds bytecode length {}",
                f.name,
                f.pc,
                f.pc.saturating_add(f.code_len),
                total_insns
            ));
        }
        let start = f.pc as usize;
        let end = start + f.code_len as usize;
        let mut max_used_plus1: u32 = f.param_count;
        let mut has_call = false;
        let mut max_call_argc: u32 = 0;
        let mut has_alloca = false;
        let mut fp_used_mask: u32 = 0;
        let mut int_used_mask: u32 = 0;
        let bit20 = |r: u32| -> u32 { if r < 20 { 1u32 << r } else { 0 } };
        for &word in &prog.code[start..end] {
            let (op, a, b, c, _imm) = decode_insn(word);
            let a_u = a as u32;
            let b_u = b as u32;
            let c_u = c as u32;
            match op {
                OP_NOP | OP_JMP | OP_RET_VOID | OP_TRAP => {}
                OP_LOAD_IMM | OP_RET => {
                    max_used_plus1 = max_used_plus1.max(a_u + 1);
                }
                OP_LOAD_HI32 | OP_JZ | OP_JNZ | OP_RODATA_ADDR => {
                    max_used_plus1 = max_used_plus1.max(a_u + 1);
                    int_used_mask |= bit20(a_u);
                }
                OP_ALLOCA => {
                    has_alloca = true;
                    max_used_plus1 = max_used_plus1.max(a_u + 1);
                    int_used_mask |= bit20(a_u);
                }
                OP_MOV => {
                    max_used_plus1 = max_used_plus1.max(a_u + 1).max(b_u + 1);
                }
                OP_LOAD64 => {
                    max_used_plus1 = max_used_plus1.max(a_u + 1).max(b_u + 1);
                    int_used_mask |= bit20(b_u);
                }
                OP_STORE64 => {
                    max_used_plus1 = max_used_plus1.max(a_u + 1).max(b_u + 1);
                    int_used_mask |= bit20(a_u);
                }
                OP_FNEG | OP_FSQRT | OP_FABS | OP_FFLOOR | OP_FCEIL | OP_FROUND | OP_FTRUNC => {
                    max_used_plus1 = max_used_plus1.max(a_u + 1).max(b_u + 1);
                    fp_used_mask |= bit20(a_u) | bit20(b_u);
                }
                OP_I64_TO_F64 | OP_U64_TO_F64 => {
                    max_used_plus1 = max_used_plus1.max(a_u + 1).max(b_u + 1);
                    fp_used_mask |= bit20(a_u);
                    int_used_mask |= bit20(b_u);
                }
                OP_F64_TO_I64 | OP_F64_TO_U64 => {
                    max_used_plus1 = max_used_plus1.max(a_u + 1).max(b_u + 1);
                    int_used_mask |= bit20(a_u);
                    fp_used_mask |= bit20(b_u);
                }
                OP_FADD | OP_FSUB | OP_FMUL | OP_FDIV => {
                    max_used_plus1 = max_used_plus1.max(a_u + 1).max(b_u + 1).max(c_u + 1);
                    fp_used_mask |= bit20(a_u) | bit20(b_u) | bit20(c_u);
                }
                OP_FMADD => {
                    let d_u = (_imm as u32) & 0xFF;
                    max_used_plus1 = max_used_plus1.max(a_u + 1).max(b_u + 1).max(c_u + 1).max(d_u + 1);
                    fp_used_mask |= bit20(a_u) | bit20(b_u) | bit20(c_u) | bit20(d_u);
                }
                OP_MADD | OP_MSUB => {
                    let d_u = (_imm as u32) & 0xFF;
                    max_used_plus1 = max_used_plus1.max(a_u + 1).max(b_u + 1).max(c_u + 1).max(d_u + 1);
                    int_used_mask |= bit20(a_u) | bit20(b_u) | bit20(c_u) | bit20(d_u);
                }
                OP_SELECT => {
                    let d_u = (_imm as u32) & 0xFF;
                    max_used_plus1 = max_used_plus1.max(a_u + 1).max(b_u + 1).max(c_u + 1).max(d_u + 1);
                    // Only condition `d` is strictly integer; `a, b, c` stay FP-neutral (like OP_MOV) so
                    // pure-FP selects emit hardware `FCSEL Dd, Dn, Dm, NE` with zero GPR transfers!
                    int_used_mask |= bit20(d_u);
                }
                OP_CMP_SELECT => {
                    let u = _imm as u32;
                    let lhs_u = u & 0xFF;
                    let rhs_u = (u >> 8) & 0xFF;
                    let fl = ((u >> 16) & 0xFF) as u8;
                    max_used_plus1 = max_used_plus1.max(a_u + 1).max(b_u + 1).max(c_u + 1).max(lhs_u + 1);
                    if (fl & CMP_FLAG_FLOAT) != 0 {
                        max_used_plus1 = max_used_plus1.max(rhs_u + 1);
                        fp_used_mask |= bit20(lhs_u) | bit20(rhs_u);
                    } else {
                        int_used_mask |= bit20(lhs_u);
                        if (fl & CMP_FLAG_IMM8) == 0 {
                            max_used_plus1 = max_used_plus1.max(rhs_u + 1);
                            int_used_mask |= bit20(rhs_u);
                        }
                    }
                }
                OP_FEQ | OP_FNE | OP_FLT | OP_FLE | OP_FGT | OP_FGE => {
                    max_used_plus1 = max_used_plus1.max(a_u + 1).max(b_u + 1).max(c_u + 1);
                    int_used_mask |= bit20(a_u);
                    fp_used_mask |= bit20(b_u) | bit20(c_u);
                }
                OP_NEG | OP_NOT | OP_BIT_NOT | OP_BOOL_NORM | OP_LOAD8 | OP_STORE8 | OP_ADD_IMM | OP_SHL_IMM
                | OP_SHR_IMM | OP_LSHR_IMM | OP_AND_MASK | OP_ROR_IMM | OP_CLZ | OP_CTZ | OP_BSWAP | OP_POPCNT => {
                    max_used_plus1 = max_used_plus1.max(a_u + 1).max(b_u + 1);
                    int_used_mask |= bit20(a_u) | bit20(b_u);
                }
                OP_STORE_IDX8 => {
                    max_used_plus1 = max_used_plus1.max(a_u + 1).max(b_u + 1);
                    int_used_mask |= bit20(a_u) | bit20(b_u);
                    if _imm == 0 {
                        max_used_plus1 = max_used_plus1.max(c_u + 1);
                        int_used_mask |= bit20(c_u);
                    }
                }
                OP_BOUNDS_CHK => {
                    max_used_plus1 = max_used_plus1.max(a_u + 1);
                    int_used_mask |= bit20(a_u);
                    if c == 0 {
                        max_used_plus1 = max_used_plus1.max(b_u + 1);
                        int_used_mask |= bit20(b_u);
                    }
                }
                OP_CMP_JZ => {
                    max_used_plus1 = max_used_plus1.max(a_u + 1);
                    if (c & CMP_FLAG_FLOAT) != 0 {
                        max_used_plus1 = max_used_plus1.max(b_u + 1);
                        fp_used_mask |= bit20(a_u) | bit20(b_u);
                    } else {
                        int_used_mask |= bit20(a_u);
                        if (c & CMP_FLAG_IMM8) == 0 {
                            max_used_plus1 = max_used_plus1.max(b_u + 1);
                            int_used_mask |= bit20(b_u);
                        }
                    }
                }
                OP_CALL | OP_EXTERN_CALL => {
                    has_call = true;
                    max_call_argc = max_call_argc.max(c_u);
                    max_used_plus1 = max_used_plus1.max(a_u + 1);
                    int_used_mask |= bit20(a_u);
                    if c_u > 0 {
                        max_used_plus1 = max_used_plus1.max(b_u + c_u);
                        for k in 0..c_u {
                            int_used_mask |= bit20(b_u + k);
                        }
                    }
                }
                _ => {
                    max_used_plus1 = max_used_plus1.max(a_u + 1).max(b_u + 1).max(c_u + 1);
                    int_used_mask |= bit20(a_u) | bit20(b_u) | bit20(c_u);
                }
            }
        }
        let eff_regs = f.max_regs.max(f.param_count).max(max_used_plus1).clamp(1, 256);
        let mut flags = 0u32;
        if !has_call && !has_alloca && eff_regs <= 15 && f.param_count <= 8 {
            flags |= A64_FN_LEAF_FAST;
        } else if !has_call && f.param_count <= 8 {
            flags |= A64_FN_LEAF_20;
        } else if has_call && f.param_count <= 8 && (end - start) <= 4096 {
            if let Some(highest_cross) = compute_max_live_across_call(&prog.code[start..end]) {
                if highest_cross <= 8 {
                    let callee_hw = highest_cross.max(f.param_count.saturating_sub(7)).min(eff_regs);
                    flags |= A64_FN_SCRATCH4 | (callee_hw << A64_FN_CALLEE_HW_SHIFT);
                    if max_call_argc <= 1 {
                        flags |= A64_FN_SCRATCH_X0;
                    }
                }
            }
        }
        if !has_alloca {
            flags |= A64_FN_NO_ALLOCA;
        }
        // Promote pure-FP non-param virtual registers directly into zero-prologue caller-saved hardware
        // `d`-registers (`d2..d7, d16..d29`), packed into `param_count >> 9`.
        // Safe for leaf functions (`LEAF_FAST` / `LEAF_23`) AND non-leaf `SCRATCH7` registers strictly
        // above `callee_hw` (proven dead across every `OP_CALL` / `OP_EXTERN_CALL`!).
        let mut fp_mask = 0u32;
        if (flags & (A64_FN_LEAF_FAST | A64_FN_LEAF_20)) != 0 {
            let lim = if (flags & A64_FN_LEAF_FAST) != 0 { eff_regs.min(15) } else { eff_regs.min(20) };
            let pure_fp = fp_used_mask & !int_used_mask;
            for r in f.param_count..lim {
                if ((pure_fp >> r) & 1) != 0 {
                    fp_mask |= 1u32 << r;
                }
            }
        } else if (flags & A64_FN_SCRATCH4) != 0 {
            let callee_hw = ((flags >> A64_FN_CALLEE_HW_SHIFT) & 0xF).min(8);
            let lo = f.param_count.max(callee_hw);
            let lim = eff_regs.min(20);
            let pure_fp = fp_used_mask & !int_used_mask;
            for r in lo..lim {
                if ((pure_fp >> r) & 1) != 0 {
                    fp_mask |= 1u32 << r;
                }
            }
        }
        // Early-exit shrink-wrapping: if insn 0 is `CMP_JZ(param, param/#imm) -> +2` and insn 1 is
        // `RET param` / `RET_VOID`, and no other branch targets insns 0..=2, run insns 0..1 on
        // incoming `x0..x7` BEFORE saving any registers or touching `sp`!
        if (flags & A64_FN_LEAF_FAST) == 0 && f.code_len >= 3 && f.param_count <= 8 {
            let (op0, a0, b0, c0, imm0) = decode_insn(prog.code[start]);
            let (op1, a1, _, _, _) = decode_insn(prog.code[start + 1]);
            let p_lim = f.param_count as u8;
            let guard_ok = op0 == OP_CMP_JZ
                && (c0 & (CMP_FLAG_FLOAT | CMP_FLAG_JNZ)) == 0
                && imm0 == 2
                && a0 < p_lim
                && ((c0 & CMP_FLAG_IMM8) != 0 || b0 < p_lim);
            let ret_ok = (op1 == OP_RET && a1 < p_lim) || op1 == OP_RET_VOID;
            if guard_ok && ret_ok {
                let mut inner_jump_hits_head = false;
                for i in 1..(f.code_len as usize) {
                    let (jop, _, _, _, jimm) = decode_insn(prog.code[start + i]);
                    if matches!(jop, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ) {
                        let t = (i as i32) + jimm;
                        if (0..=2).contains(&t) {
                            inner_jump_hits_head = true;
                            break;
                        }
                    }
                }
                if !inner_jump_hits_head {
                    flags |= A64_FN_SHRINK_WRAP;
                }
            }
        }
        metas.push(Arm64FnMeta {
            pc: f.pc,
            code_len: f.code_len,
            param_count: (f.param_count & 0x1FF) | (fp_mask << 9),
            max_regs: eff_regs | flags,
        });
    }
    metas.sort_by_key(|m| m.pc);
    Ok(metas)
}

fn build_fn_table(prog: &CompiledProgram, offsets: &[u32]) -> HashMap<String, Arm64FnEntry> {
    let mut functions = HashMap::with_capacity(prog.functions.len());
    for f in &prog.functions {
        let word_offset = if (f.pc as usize) < offsets.len() { offsets[f.pc as usize] } else { 0 };
        functions.insert(
            f.name.clone(),
            Arm64FnEntry {
                name: f.name.clone(),
                word_offset,
                byte_offset: (word_offset as usize) * 4,
                param_count: f.param_count,
                max_regs: f.max_regs,
            },
        );
    }
    functions
}

// --- Apple Silicon macOS `MAP_JIT` Native Executable Memory Runner ---

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn pthread_jit_write_protect_np(enabled: libc::c_int);
    fn sys_icache_invalidate(start: *mut c_void, len: usize);
}

#[repr(C, align(16))]
struct JitJumpBuf {
    regs: [u64; 22],
}

thread_local! {
    static JIT_STDOUT_CAPTURE: RefCell<Option<String>> = const { RefCell::new(None) };
    static JIT_HEAP_ALLOCS: RefCell<HashSet<usize>> = RefCell::new(HashSet::new());
    static JIT_EXIT_CTX: Cell<(*const JitJumpBuf, *const c_void)> = const { Cell::new((std::ptr::null(), std::ptr::null())) };
}

fn jit_emit_output(bytes: &[u8]) {
    let captured = JIT_STDOUT_CAPTURE.with(|cell| {
        if let Some(ref mut buf) = *cell.borrow_mut() {
            buf.push_str(&String::from_utf8_lossy(bytes));
            true
        } else {
            false
        }
    });
    if !captured {
        let mut out = std::io::stdout().lock();
        let _ = out.write_all(bytes);
        let _ = out.flush();
    }
}

extern "C" fn jit_print_i64(val: i64) -> i64 {
    let s = format!("{}\n", val);
    jit_emit_output(s.as_bytes());
    0
}

extern "C" fn jit_write_i64(val: i64) -> i64 {
    let s = format!("{}", val);
    jit_emit_output(s.as_bytes());
    0
}

extern "C" fn jit_write_u64(val: i64) -> i64 {
    let s = format!("{}", val as u64);
    jit_emit_output(s.as_bytes());
    0
}

extern "C" fn jit_write_str(ptr: i64, len: i64) -> i64 {
    if ptr == 0 || len <= 0 {
        return 0;
    }
    let n = len as usize;
    let bytes = unsafe { std::slice::from_raw_parts(ptr as *const u8, n) };
    jit_emit_output(bytes);
    n as i64
}

extern "C" fn jit_write_nl() -> i64 {
    jit_emit_output(b"\n");
    0
}

extern "C" fn jit_alloc(bytes: i64) -> i64 {
    let size = (bytes.max(0) as usize).max(16);
    let p = unsafe { libc::calloc(1, size) };
    if p.is_null() {
        return 0;
    }
    let addr = p as usize;
    JIT_HEAP_ALLOCS.with(|set| {
        set.borrow_mut().insert(addr);
    });
    addr as i64
}

extern "C" fn jit_realloc(old_ptr: i64, old_bytes: i64, new_bytes: i64) -> i64 {
    let new_size = (new_bytes.max(0) as usize).max(16);
    let new_p = unsafe { libc::calloc(1, new_size) };
    if new_p.is_null() {
        return 0;
    }
    let copy_len = (old_bytes.max(0) as usize).min(new_size);
    if old_ptr != 0 && copy_len > 0 {
        unsafe {
            std::ptr::copy_nonoverlapping(old_ptr as *const u8, new_p as *mut u8, copy_len);
        }
    }
    if old_ptr != 0 {
        let old_addr = old_ptr as usize;
        let owned = JIT_HEAP_ALLOCS.with(|set| set.borrow_mut().remove(&old_addr));
        if owned {
            unsafe { libc::free(old_ptr as *mut c_void) };
        }
    }
    let new_addr = new_p as usize;
    JIT_HEAP_ALLOCS.with(|set| {
        set.borrow_mut().insert(new_addr);
    });
    new_addr as i64
}

extern "C" fn jit_dealloc(ptr: i64) -> i64 {
    if ptr != 0 {
        let addr = ptr as usize;
        let owned = JIT_HEAP_ALLOCS.with(|set| set.borrow_mut().remove(&addr));
        if owned {
            unsafe { libc::free(ptr as *mut c_void) };
        }
    }
    0
}

extern "C" fn jit_exit(code: i64) -> i64 {
    let (jbuf, longjmp_addr) = JIT_EXIT_CTX.with(|c| c.get());
    if !jbuf.is_null() && !longjmp_addr.is_null() {
        let f: extern "C" fn(*const JitJumpBuf, i64) -> ! = unsafe { std::mem::transmute(longjmp_addr) };
        f(jbuf, code);
    }
    unsafe { libc::_exit(code as i32) };
}

fn jit_builtin_ptrs() -> [u64; RT_NUM_BUILTINS as usize] {
    [
        jit_print_i64 as *const () as usize as u64,
        jit_write_i64 as *const () as usize as u64,
        jit_write_str as *const () as usize as u64,
        jit_write_nl as *const () as usize as u64,
        jit_alloc as *const () as usize as u64,
        jit_realloc as *const () as usize as u64,
        jit_dealloc as *const () as usize as u64,
        jit_exit as *const () as usize as u64,
        jit_write_u64 as *const () as usize as u64,
    ]
}

/// Emit AArch64 `jit_trampoline(x0=fn_ptr, x1=args8_ptr, x2=jbuf_ptr) -> i64`
/// followed immediately by `jit_longjmp(x0=jbuf_ptr, x1=code) -> !`.
/// Returns `(words, longjmp_word_offset)`.
fn build_jit_trampoline_words() -> (Vec<u32>, usize) {
    let mut w = Vec::with_capacity(40);
    // jit_trampoline: save x19..x30, sp, d8..d15 into [x2]
    w.push(enc::stp_off(19, 20, 2, 0));
    w.push(enc::stp_off(21, 22, 2, 2));
    w.push(enc::stp_off(23, 24, 2, 4));
    w.push(enc::stp_off(25, 26, 2, 6));
    w.push(enc::stp_off(27, 28, 2, 8));
    w.push(enc::stp_off(29, 30, 2, 10));
    w.push(enc::mov_sp(9, 31));
    w.push(enc::str_uoff(9, 2, 12));
    w.push(enc::stp_d_off(8, 9, 2, 14));
    w.push(enc::stp_d_off(10, 11, 2, 16));
    w.push(enc::stp_d_off(12, 13, 2, 18));
    w.push(enc::stp_d_off(14, 15, 2, 20));
    w.push(enc::mov_reg(19, 2)); // x19 = jbuf_ptr (callee-saved)
    w.push(enc::mov_reg(16, 0)); // x16 = target fn_ptr
    w.push(enc::mov_reg(9, 1)); // x9  = args8_ptr
    w.push(enc::ldp_off(0, 1, 9, 0));
    w.push(enc::ldp_off(2, 3, 9, 2));
    w.push(enc::ldp_off(4, 5, 9, 4));
    w.push(enc::ldp_off(6, 7, 9, 6));
    w.push(enc::blr(16));
    w.push(enc::ldr_uoff(30, 19, 11));
    w.push(enc::ldr_uoff(19, 19, 0));
    w.push(enc::ret());

    let longjmp_word_off = w.len();
    // jit_longjmp(x0=jbuf_ptr, x1=code) -> !
    w.push(enc::mov_reg(16, 0));
    w.push(enc::mov_reg(0, 1));
    w.push(enc::ldp_off(19, 20, 16, 0));
    w.push(enc::ldp_off(21, 22, 16, 2));
    w.push(enc::ldp_off(23, 24, 16, 4));
    w.push(enc::ldp_off(25, 26, 16, 6));
    w.push(enc::ldp_off(27, 28, 16, 8));
    w.push(enc::ldp_off(29, 30, 16, 10));
    w.push(enc::ldr_uoff(9, 16, 12));
    w.push(enc::mov_sp(31, 9));
    w.push(enc::ldp_d_off(8, 9, 16, 14));
    w.push(enc::ldp_d_off(10, 11, 16, 16));
    w.push(enc::ldp_d_off(12, 13, 16, 18));
    w.push(enc::ldp_d_off(14, 15, 16, 20));
    w.push(enc::ret());
    (w, longjmp_word_off)
}

struct JitExitGuard {
    prev: (*const JitJumpBuf, *const c_void),
}

impl JitExitGuard {
    fn push(jbuf: *const JitJumpBuf, longjmp: *const c_void) -> Self {
        let prev = JIT_EXIT_CTX.with(|c| c.replace((jbuf, longjmp)));
        Self { prev }
    }
}

impl Drop for JitExitGuard {
    fn drop(&mut self) {
        JIT_EXIT_CTX.with(|c| c.set(self.prev));
    }
}

struct JitCaptureGuard {
    prev: Option<String>,
}

impl JitCaptureGuard {
    fn begin() -> Self {
        let prev = JIT_STDOUT_CAPTURE.with(|cell| cell.borrow_mut().replace(String::new()));
        Self { prev }
    }

    fn finish(mut self) -> String {
        let prev = self.prev.take();
        let captured = JIT_STDOUT_CAPTURE.with(|cell| {
            let mut slot = cell.borrow_mut();
            let out = slot.take().unwrap_or_default();
            *slot = prev;
            out
        });
        std::mem::forget(self);
        captured
    }
}

impl Drop for JitCaptureGuard {
    fn drop(&mut self) {
        let prev = self.prev.take();
        JIT_STDOUT_CAPTURE.with(|cell| {
            *cell.borrow_mut() = prev;
        });
    }
}

/// Native Apple Silicon `MAP_JIT` executable code region with direct Rust-to-ARM64 FFI dispatch,
/// 8-entry runtime builtin stub table, read-only data section, and clean `BUILTIN_EXIT` capture.
pub struct Arm64Jit {
    ptr: *mut c_void,
    map_len: usize,
    code_bytes: usize,
    trampoline_off: usize,
    longjmp_off: usize,
    functions: HashMap<String, Arm64FnEntry>,
}

// Immutable executable machine code once mapped; freed exclusively on Drop.
unsafe impl Send for Arm64Jit {}
unsafe impl Sync for Arm64Jit {}

impl Arm64Jit {
    /// Map a compiled `Arm64Binary` (code + runtime builtin stubs + rodata) into `MAP_JIT` memory.
    pub fn from_binary(bin: &Arm64Binary) -> Result<Self, String> {
        Self::from_words_and_rodata(&bin.words, &bin.rodata, bin.functions.clone())
    }

    /// Allocate `MAP_JIT` executable memory on Apple Silicon for raw AArch64 words (empty rodata).
    pub fn from_words(words: &[u32], functions: HashMap<String, Arm64FnEntry>) -> Result<Self, String> {
        Self::from_words_and_rodata(words, &[], functions)
    }

    /// Allocate `MAP_JIT` executable memory containing `[user code][pad][8 builtin stubs][rodata][trampoline]`.
    pub fn from_words_and_rodata(
        words: &[u32],
        rodata: &[u8],
        functions: HashMap<String, Arm64FnEntry>,
    ) -> Result<Self, String> {
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        {
            let _ = (words, rodata, functions);
            return Err("Arm64Jit requires macOS on Apple Silicon (aarch64)".to_string());
        }

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            if words.is_empty() {
                return Ok(Self {
                    ptr: std::ptr::null_mut(),
                    map_len: 0,
                    code_bytes: 0,
                    trampoline_off: 0,
                    longjmp_off: 0,
                    functions,
                });
            }

            let user_words = words.len();
            let code_bytes = user_words * std::mem::size_of::<u32>();
            let stub_start_word = rt_table_word(user_words as u32) as usize;
            let rodata_start_byte = (rodata_word(user_words as u32) as usize) * 4;
            let rodata_end_byte = rodata_start_byte + rodata.len();
            let trampoline_off = (rodata_end_byte + 15) & !15;
            let (tramp_words, longjmp_word_off) = build_jit_trampoline_words();
            let longjmp_off = trampoline_off + longjmp_word_off * 4;
            let total_bytes = trampoline_off + tramp_words.len() * 4;

            // Assemble contiguous image buffer: [user words][NOP pad][8 stubs][rodata][pad][trampoline].
            let mut image = vec![0u8; total_bytes];
            for (i, &w) in words.iter().enumerate() {
                image[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
            for i in user_words..stub_start_word {
                image[i * 4..i * 4 + 4].copy_from_slice(&enc::nop().to_le_bytes());
            }
            let builtin_ptrs = jit_builtin_ptrs();
            for (id, &fn_addr) in builtin_ptrs.iter().enumerate() {
                let base = (stub_start_word + id * (RT_STUB_WORDS as usize)) * 4;
                let stub = [
                    enc::ldr_lit(16, 2), // LDR x16, #8
                    enc::br(16),         // BR x16
                    (fn_addr & 0xFFFF_FFFF) as u32,
                    (fn_addr >> 32) as u32,
                ];
                for (k, &sw) in stub.iter().enumerate() {
                    image[base + k * 4..base + k * 4 + 4].copy_from_slice(&sw.to_le_bytes());
                }
            }
            if !rodata.is_empty() {
                image[rodata_start_byte..rodata_end_byte].copy_from_slice(rodata);
            }
            for (i, &tw) in tramp_words.iter().enumerate() {
                let off = trampoline_off + i * 4;
                image[off..off + 4].copy_from_slice(&tw.to_le_bytes());
            }

            let raw_ps = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
            let page_size = if raw_ps > 0 { raw_ps as usize } else { 16384 };
            let map_len = total_bytes.div_ceil(page_size) * page_size;

            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    map_len,
                    libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
                    libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_JIT,
                    -1,
                    0,
                )
            };
            if ptr == libc::MAP_FAILED || ptr.is_null() {
                return Err(format!("mmap(MAP_JIT, {} bytes) failed: {}", map_len, std::io::Error::last_os_error()));
            }

            // Switch thread JIT protection to RW-, copy image, restore R-X, and invalidate L1 icache.
            unsafe {
                pthread_jit_write_protect_np(0);
                std::ptr::copy_nonoverlapping(image.as_ptr(), ptr as *mut u8, total_bytes);
                pthread_jit_write_protect_np(1);
                sys_icache_invalidate(ptr, total_bytes);
            }

            Ok(Self { ptr, map_len, code_bytes, trampoline_off, longjmp_off, functions })
        }
    }

    pub fn fn_entry(&self, fn_name: &str) -> Option<&Arm64FnEntry> {
        self.functions.get(fn_name)
    }

    pub fn code_bytes(&self) -> usize {
        self.code_bytes
    }

    fn invoke_raw(&self, fn_name: &str, args: &[i64]) -> Result<i64, String> {
        let entry = self
            .functions
            .get(fn_name)
            .ok_or_else(|| format!("Function '{}' not found in ARM64 JIT binary", fn_name))?;
        if args.len() != entry.param_count as usize {
            return Err(format!("Function '{}' expects {} args, got {}", fn_name, entry.param_count, args.len()));
        }
        if args.len() > 8 {
            return Err(format!("Arm64Jit::call supports 0..=8 i64 arguments (got {} for '{}')", args.len(), fn_name));
        }
        if self.ptr.is_null() || entry.byte_offset >= self.code_bytes || (entry.byte_offset & 3) != 0 {
            return Err(format!(
                "Invalid ARM64 entry byte_offset {} for '{}' (code_bytes={})",
                entry.byte_offset, fn_name, self.code_bytes
            ));
        }

        let mut args8 = [0i64; 8];
        args8[..args.len()].copy_from_slice(args);
        let mut jbuf = JitJumpBuf { regs: [0u64; 22] };

        let fn_ptr = unsafe { (self.ptr as *const u8).add(entry.byte_offset) as *const c_void };
        let tramp_ptr = unsafe { (self.ptr as *const u8).add(self.trampoline_off) as *const c_void };
        let longjmp_ptr = unsafe { (self.ptr as *const u8).add(self.longjmp_off) as *const c_void };

        let _exit_guard = JitExitGuard::push(&jbuf as *const JitJumpBuf, longjmp_ptr);
        let tramp: extern "C" fn(*const c_void, *const i64, *mut JitJumpBuf) -> i64 =
            unsafe { std::mem::transmute(tramp_ptr) };
        Ok(tramp(fn_ptr, args8.as_ptr(), &mut jbuf as *mut JitJumpBuf))
    }

    /// Invoke a compiled native ARM64 function directly via Darwin AAPCS64 (`0..=8` `i64` args).
    pub fn call(&self, fn_name: &str, args: &[i64]) -> Result<i64, String> {
        self.invoke_raw(fn_name, args)
    }

    /// Invoke a compiled native ARM64 function while capturing all stdout produced by
    /// `BUILTIN_PRINT_I64`, `BUILTIN_WRITE_I64`, `BUILTIN_WRITE_STR`, and `BUILTIN_WRITE_NL`.
    pub fn call_with_io(&self, fn_name: &str, args: &[i64]) -> Result<(i64, String), String> {
        let capture = JitCaptureGuard::begin();
        let ret = self.invoke_raw(fn_name, args)?;
        let stdout = capture.finish();
        Ok((ret, stdout))
    }
}

impl Drop for Arm64Jit {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.map_len > 0 {
            unsafe {
                libc::munmap(self.ptr, self.map_len);
            }
            self.ptr = std::ptr::null_mut();
            self.map_len = 0;
        }
    }
}

// --- 1:1 CPU Reference Mirror of `src/shaders/arm64.metal` ---
mod cpu_ref {
    use super::enc::*;
    use super::{
        A64_FN_CALLEE_HW_SHIFT, A64_FN_LEAF_20, A64_FN_LEAF_FAST, A64_FN_NO_ALLOCA, A64_FN_SCRATCH_X0, A64_FN_SCRATCH4,
        A64_FN_SHRINK_WRAP, A64_SHORT_FN_MAX, Arm64FnMeta,
    };
    use super::{RT_NUM_BUILTINS, RT_STUB_WORDS, rodata_word, rt_table_word};
    use crate::bytecode::*;

    #[inline]
    fn count_load_u32(u: u32) -> u32 {
        if (u >> 16) == 0 { 1 } else { 2 }
    }

    #[inline]
    fn emit_load_u32(out: &mut [u32], mut pos: usize, rd: u32, u: u32) -> usize {
        let lo16 = u & 0xFFFF;
        let hi16 = u >> 16;
        out[pos] = movz(rd, lo16, 0);
        pos += 1;
        if hi16 != 0 {
            out[pos] = movk(rd, hi16, 1);
            pos += 1;
        }
        pos
    }

    #[inline]
    fn count_load_imm32(imm: i32) -> u32 {
        let u = imm as u32;
        if imm >= 0 {
            return if (u >> 16) == 0 { 1 } else { 2 };
        }
        let inv = !u;
        let inv_lo16 = inv & 0xFFFF;
        let inv_hi16 = inv >> 16;
        if inv_hi16 == 0 || inv_lo16 == 0 { 1 } else { 2 }
    }

    #[inline]
    fn emit_load_imm32(out: &mut [u32], mut pos: usize, rd: u32, imm: i32) -> usize {
        let u = imm as u32;
        if imm >= 0 {
            let lo16 = u & 0xFFFF;
            let hi16 = u >> 16;
            out[pos] = movz(rd, lo16, 0);
            pos += 1;
            if hi16 != 0 {
                out[pos] = movk(rd, hi16, 1);
                pos += 1;
            }
            return pos;
        }
        let inv = !u;
        let inv_lo16 = inv & 0xFFFF;
        let inv_hi16 = inv >> 16;
        if inv_hi16 == 0 {
            out[pos] = movn(rd, inv_lo16, 0);
            pos += 1;
        } else if inv_lo16 == 0 {
            out[pos] = movn(rd, inv_hi16, 1);
            pos += 1;
        } else {
            out[pos] = movn(rd, inv_hi16, 1);
            pos += 1;
            out[pos] = movk(rd, u & 0xFFFF, 0);
            pos += 1;
        }
        pos
    }

    #[inline]
    fn count_adjust_sp(bytes: u32) -> u32 {
        if bytes == 0 {
            return 0;
        }
        if bytes < 4096 {
            return 1;
        }
        if (bytes & 0xFFF) == 0 && (bytes >> 12) < 4096 {
            return 1;
        }
        count_load_u32(bytes) + 1
    }

    #[inline]
    fn emit_sub_sp(out: &mut [u32], mut pos: usize, bytes: u32, tmp: u32) -> usize {
        if bytes == 0 {
            return pos;
        }
        if bytes < 4096 {
            out[pos] = sub_imm(31, 31, bytes, 0);
            return pos + 1;
        }
        if (bytes & 0xFFF) == 0 && (bytes >> 12) < 4096 {
            out[pos] = sub_imm(31, 31, bytes >> 12, 1);
            return pos + 1;
        }
        pos = emit_load_u32(out, pos, tmp, bytes);
        out[pos] = sub_ext_sp(31, 31, tmp);
        pos + 1
    }

    #[inline]
    fn emit_add_sp(out: &mut [u32], mut pos: usize, bytes: u32, tmp: u32) -> usize {
        if bytes == 0 {
            return pos;
        }
        if bytes < 4096 {
            out[pos] = add_imm(31, 31, bytes, 0);
            return pos + 1;
        }
        if (bytes & 0xFFF) == 0 && (bytes >> 12) < 4096 {
            out[pos] = add_imm(31, 31, bytes >> 12, 1);
            return pos + 1;
        }
        pos = emit_load_u32(out, pos, tmp, bytes);
        out[pos] = add_ext_sp(31, 31, tmp);
        pos + 1
    }

    #[inline]
    fn count_add_imm32_reg(dst: u32, src: u32, imm: i32) -> u32 {
        if imm == 0 {
            return if dst == src { 0 } else { 1 };
        }
        if (imm > 0 && imm < 4096) || (imm < 0 && imm > -4096) {
            return 1;
        }
        count_load_imm32(imm) + 1
    }

    #[inline]
    fn emit_add_imm32_reg(out: &mut [u32], mut pos: usize, dst: u32, src: u32, tmp: u32, imm: i32) -> usize {
        if imm == 0 {
            if dst != src {
                out[pos] = mov_reg(dst, src);
                pos += 1;
            }
            return pos;
        }
        if imm > 0 && imm < 4096 {
            out[pos] = add_imm(dst, src, imm as u32, 0);
            return pos + 1;
        }
        if imm < 0 && imm > -4096 {
            out[pos] = sub_imm(dst, src, (-imm) as u32, 0);
            return pos + 1;
        }
        pos = emit_load_imm32(out, pos, tmp, imm);
        out[pos] = add_reg(dst, src, tmp);
        pos + 1
    }

    #[inline]
    fn is_scaled_uoff64(imm: i32) -> bool {
        if imm < 0 {
            return false;
        }
        let u = imm as u32;
        (u & 7) == 0 && (u >> 3) < 4096
    }

    #[inline]
    fn is_uoff8(imm: i32) -> bool {
        imm >= 0 && (imm as u32) < 4096
    }

    #[inline]
    fn alloca_aligned(imm: i32) -> u32 {
        let raw = if imm > 8 { imm as u32 } else { 8 };
        (raw + 15) & !15
    }

    #[inline]
    fn is_leaf_fast(f: Arm64FnMeta) -> bool {
        (f.max_regs & A64_FN_LEAF_FAST) != 0
    }

    #[inline]
    fn is_leaf_20(f: Arm64FnMeta) -> bool {
        !is_leaf_fast(f) && ((f.max_regs & A64_FN_LEAF_20) != 0)
    }

    #[inline]
    fn is_scratch4(f: Arm64FnMeta) -> bool {
        !is_leaf_fast(f) && !is_leaf_20(f) && ((f.max_regs & A64_FN_SCRATCH4) != 0)
    }

    #[inline]
    fn fn_param_count(f: Arm64FnMeta) -> u32 {
        f.param_count & 0x1FF
    }

    #[inline]
    fn is_fp_reg(f: Arm64FnMeta, r: u32) -> bool {
        r < 20 && (((f.param_count >> 9) >> r) & 1) != 0
    }

    #[inline]
    fn fp_hw_reg(r: u32) -> u32 {
        if r < 6 { 2 + r } else { 16 + (r - 6) }
    }

    #[inline]
    fn fn_eff_regs(f: Arm64FnMeta) -> u32 {
        (f.max_regs & 0xFFFF).max(fn_param_count(f)).clamp(1, 256)
    }

    #[inline]
    fn fn_callee_hw(f: Arm64FnMeta) -> u32 {
        if is_leaf_fast(f) {
            return 0;
        }
        let regs = fn_eff_regs(f);
        if is_leaf_20(f) {
            return regs.saturating_sub(15).min(8);
        }
        if is_scratch4(f) {
            let c = ((f.max_regs >> A64_FN_CALLEE_HW_SHIFT) & 0xF).min(8);
            return c.min(regs);
        }
        regs.min(8)
    }

    #[inline]
    fn fn_spill_base(f: Arm64FnMeta) -> u32 {
        if is_leaf_fast(f) {
            15
        } else if is_leaf_20(f) {
            23
        } else if is_scratch4(f) {
            fn_callee_hw(f) + 7
        } else {
            8
        }
    }

    #[inline]
    fn fn_hw_pairs(f: Arm64FnMeta) -> u32 {
        (fn_callee_hw(f) + 1) >> 1
    }

    #[inline]
    fn fn_needs_x19(f: Arm64FnMeta) -> bool {
        fn_eff_regs(f) > fn_spill_base(f)
    }

    #[inline]
    fn fn_spill_bytes(f: Arm64FnMeta) -> u32 {
        let regs = fn_eff_regs(f);
        let sb = fn_spill_base(f);
        if regs <= sb { 0 } else { ((regs - sb) * 8 + 15) & !15 }
    }

    #[inline]
    fn fn_hw_base_slots(f: Arm64FnMeta) -> u32 {
        if fn_needs_x19(f) { 4 } else { 2 }
    }

    #[inline]
    fn fn_save_slots(f: Arm64FnMeta) -> u32 {
        fn_hw_base_slots(f) + fn_hw_pairs(f) * 2
    }

    #[inline]
    fn is_hw(f: Arm64FnMeta, r: u32) -> bool {
        r < fn_spill_base(f)
    }

    #[inline]
    fn hw_reg(f: Arm64FnMeta, r: u32) -> u32 {
        if is_leaf_fast(f) {
            if r < 9 { r } else { r + 3 }
        } else if is_leaf_20(f) {
            if r < 9 {
                r
            } else if r < 15 {
                r + 3
            } else {
                20 + (r - 15)
            }
        } else if is_scratch4(f) {
            let c = fn_callee_hw(f);
            if r < c {
                20 + r
            } else if (f.max_regs & A64_FN_SCRATCH_X0) != 0 {
                if r == c { 0 } else { 12 + (r - c - 1) }
            } else {
                let k = r - c;
                if k < 6 { 12 + k } else { 8 }
            }
        } else {
            20 + r
        }
    }

    #[inline]
    fn count_load_vr(f: Arm64FnMeta, r: u32) -> u32 {
        if is_hw(f, r) { 0 } else { 1 }
    }

    #[inline]
    fn count_store_vr(f: Arm64FnMeta, r: u32) -> u32 {
        if is_hw(f, r) { 0 } else { 1 }
    }

    #[inline]
    fn dst_vr(f: Arm64FnMeta, r: u32, tmp: u32) -> u32 {
        if is_hw(f, r) { hw_reg(f, r) } else { tmp }
    }

    #[inline]
    fn emit_load_vr(out: &mut [u32], pos: &mut usize, f: Arm64FnMeta, r: u32, tmp: u32) -> u32 {
        if is_hw(f, r) {
            return hw_reg(f, r);
        }
        out[*pos] = ldr_uoff(tmp, 19, r - fn_spill_base(f));
        *pos += 1;
        tmp
    }

    #[inline]
    fn emit_store_vr(out: &mut [u32], pos: &mut usize, f: Arm64FnMeta, r: u32, val_reg: u32) {
        if !is_hw(f, r) {
            out[*pos] = str_uoff(val_reg, 19, r - fn_spill_base(f));
            *pos += 1;
        }
    }

    #[inline]
    fn count_load_fp(f: Arm64FnMeta, r: u32) -> u32 {
        if is_fp_reg(f, r) { 0 } else { count_load_vr(f, r) + 1 }
    }

    #[inline]
    fn count_store_fp(f: Arm64FnMeta, r: u32) -> u32 {
        if is_fp_reg(f, r) { 0 } else { 1 + count_store_vr(f, r) }
    }

    #[inline]
    fn dst_fp(f: Arm64FnMeta, r: u32, d_tmp: u32) -> u32 {
        if is_fp_reg(f, r) { fp_hw_reg(r) } else { d_tmp }
    }

    #[inline]
    fn emit_load_fp(out: &mut [u32], pos: &mut usize, f: Arm64FnMeta, r: u32, d_tmp: u32, gpr_tmp: u32) -> u32 {
        if is_fp_reg(f, r) {
            return fp_hw_reg(r);
        }
        let rb = emit_load_vr(out, pos, f, r, gpr_tmp);
        out[*pos] = fmov_d_x(d_tmp, rb);
        *pos += 1;
        d_tmp
    }

    #[inline]
    fn emit_store_fp(out: &mut [u32], pos: &mut usize, f: Arm64FnMeta, r: u32, d_val: u32) {
        if !is_fp_reg(f, r) {
            let ra = dst_vr(f, r, 9);
            out[*pos] = fmov_x_d(ra, d_val);
            *pos += 1;
            emit_store_vr(out, pos, f, r, ra);
        }
    }

    #[inline]
    fn cmp_cond_to_a64(c_flags: u32) -> u32 {
        let cc = (c_flags & 7) as u8;
        let uns = (c_flags & (CMP_FLAG_UNSIGNED as u32)) != 0;
        if uns {
            match cc {
                CMP_COND_EQ => COND_EQ,
                CMP_COND_NE => COND_NE,
                CMP_COND_LT => COND_LO,
                CMP_COND_GE => COND_HS,
                CMP_COND_LE => COND_LS,
                _ => COND_HI,
            }
        } else {
            match cc {
                CMP_COND_EQ => COND_EQ,
                CMP_COND_NE => COND_NE,
                CMP_COND_LT => COND_LT,
                CMP_COND_GE => COND_GE,
                CMP_COND_LE => COND_LE,
                _ => COND_GT,
            }
        }
    }

    /// Exact AArch64 `B.cond` condition code for IEEE-754 `f64` `OP_CMP_JZ` (preserves NaN semantics!).
    #[inline]
    fn cmp_float_jump_cond(c_flags: u32) -> u32 {
        let cc = (c_flags & 7) as u8;
        let is_jnz = (c_flags & (CMP_FLAG_JNZ as u32)) != 0;
        if is_jnz {
            match cc {
                CMP_COND_EQ => COND_EQ,
                CMP_COND_NE => COND_NE,
                CMP_COND_LT => COND_MI,
                CMP_COND_GE => COND_GE,
                CMP_COND_LE => COND_LS,
                _ => COND_GT,
            }
        } else {
            match cc {
                CMP_COND_EQ => COND_NE,
                CMP_COND_NE => COND_EQ,
                CMP_COND_LT => COND_PL,
                CMP_COND_GE => COND_LT,
                CMP_COND_LE => COND_HI,
                _ => COND_LE,
            }
        }
    }

    /// Returns true if an integer `OP_CMP_JZ` compares against `#0` with `EQ`/`NE` and can use 1-insn `CBZ`/`CBNZ`.
    #[inline]
    fn is_cmp_jz_cbz(c_u8: u8, b: u32, short_br: bool) -> bool {
        short_br
            && (c_u8 & (CMP_FLAG_FLOAT | CMP_FLAG_IMM_SH12)) == 0
            && (c_u8 & CMP_FLAG_IMM8) != 0
            && b == 0
            && ((c_u8 & 7) == CMP_COND_EQ || (c_u8 & 7) == CMP_COND_NE)
    }

    #[inline]
    fn fn_fixed_sp(f: Arm64FnMeta) -> bool {
        !fn_needs_x19(f) && ((f.max_regs & A64_FN_NO_ALLOCA) != 0)
    }

    #[inline]
    fn count_prologue(f: Arm64FnMeta) -> u32 {
        if is_leaf_fast(f) {
            return 0;
        }
        let leaf20 = is_leaf_20(f);
        let needs_x19 = fn_needs_x19(f);
        let fixed_sp = fn_fixed_sp(f);
        let hw_pairs = fn_hw_pairs(f);
        let spill_bytes = fn_spill_bytes(f);
        let pcnt = fn_param_count(f);
        let reg_args = if leaf20 { 0 } else { pcnt.min(8) };
        let stack_args = if leaf20 { 0 } else { pcnt.saturating_sub(8) };
        let mut param_movs = 0u32;
        for i in 0..reg_args {
            if hw_reg(f, i) != i {
                param_movs += 1;
            }
        }
        let mut words = (if fixed_sp { 1 } else { 2 }) + hw_pairs + param_movs + stack_args * 2;
        if needs_x19 {
            words += 2 + count_adjust_sp(spill_bytes);
        }
        words
    }

    #[inline]
    fn emit_prologue(out: &mut [u32], mut pos: usize, f: Arm64FnMeta) -> usize {
        if is_leaf_fast(f) {
            return pos;
        }
        let leaf20 = is_leaf_20(f);
        let needs_x19 = fn_needs_x19(f);
        let fixed_sp = fn_fixed_sp(f);
        let hw_pairs = fn_hw_pairs(f);
        let hw_base = fn_hw_base_slots(f);
        let save_slots = fn_save_slots(f);
        let spill_bytes = fn_spill_bytes(f);
        let frame_base = if fixed_sp { 31 } else { 29 };

        out[pos] = stp_pre(29, 30, 31, -(save_slots as i32));
        pos += 1;
        if !fixed_sp {
            out[pos] = mov_sp(29, 31);
            pos += 1;
        }
        if needs_x19 {
            out[pos] = str_uoff(19, 29, 2);
            pos += 1;
        }
        for p in 0..hw_pairs {
            out[pos] = stp_off(20 + p * 2, 21 + p * 2, frame_base, (hw_base + p * 2) as i32);
            pos += 1;
        }
        if needs_x19 {
            pos = emit_sub_sp(out, pos, spill_bytes, 9);
            out[pos] = mov_sp(19, 31);
            pos += 1;
        }
        if !leaf20 {
            let pcnt = fn_param_count(f);
            let reg_args = pcnt.min(8);
            for i in 0..reg_args {
                let dst = hw_reg(f, i);
                if dst != i {
                    out[pos] = mov_reg(dst, i);
                    pos += 1;
                }
            }
            if pcnt > 8 {
                let stack_args = pcnt - 8;
                for j in 0..stack_args {
                    out[pos] = ldr_uoff(9, 29, save_slots + j);
                    pos += 1;
                    out[pos] = str_uoff(9, 19, j);
                    pos += 1;
                }
            }
        }
        pos
    }

    #[inline]
    fn count_epilogue(f: Arm64FnMeta, op: u8, a: u32) -> u32 {
        if is_leaf_fast(f) {
            return if op == OP_RET && !is_fp_reg(f, a) && a == 0 { 1 } else { 2 };
        }
        let hw_pairs = fn_hw_pairs(f);
        let x19_w = u32::from(fn_needs_x19(f));
        let sp_w = u32::from(!fn_fixed_sp(f));
        let ret_w = if op == OP_RET && !is_fp_reg(f, a) && is_hw(f, a) && hw_reg(f, a) == 0 { 0 } else { 1 };
        2 + ret_w + sp_w + hw_pairs + x19_w
    }

    #[inline]
    fn emit_epilogue(out: &mut [u32], mut pos: usize, f: Arm64FnMeta, op: u8, a: u32) -> usize {
        if is_leaf_fast(f) {
            if op == OP_RET {
                if is_fp_reg(f, a) {
                    out[pos] = fmov_x_d(0, fp_hw_reg(a));
                    pos += 1;
                } else {
                    let ra = hw_reg(f, a);
                    if ra != 0 {
                        out[pos] = mov_reg(0, ra);
                        pos += 1;
                    }
                }
            } else {
                out[pos] = movz(0, 0, 0);
                pos += 1;
            }
            out[pos] = ret();
            return pos + 1;
        }
        let needs_x19 = fn_needs_x19(f);
        let fixed_sp = fn_fixed_sp(f);
        let hw_pairs = fn_hw_pairs(f);
        let hw_base = fn_hw_base_slots(f);
        let save_slots = fn_save_slots(f);
        let frame_base = if fixed_sp { 31 } else { 29 };

        if op == OP_RET {
            if is_fp_reg(f, a) {
                out[pos] = fmov_x_d(0, fp_hw_reg(a));
                pos += 1;
            } else if is_hw(f, a) {
                let ra = hw_reg(f, a);
                if ra != 0 {
                    out[pos] = mov_reg(0, ra);
                    pos += 1;
                }
            } else {
                out[pos] = ldr_uoff(0, 19, a - fn_spill_base(f));
                pos += 1;
            }
        } else {
            out[pos] = movz(0, 0, 0);
            pos += 1;
        }
        if !fixed_sp {
            out[pos] = mov_sp(31, 29);
            pos += 1;
        }
        for p in 0..hw_pairs {
            out[pos] = ldp_off(20 + p * 2, 21 + p * 2, frame_base, (hw_base + p * 2) as i32);
            pos += 1;
        }
        if needs_x19 {
            out[pos] = ldr_uoff(19, 29, 2);
            pos += 1;
        }
        out[pos] = ldp_post(29, 30, 31, save_slots as i32);
        pos += 1;
        out[pos] = ret();
        pos + 1
    }

    #[inline]
    fn find_fn(fn_metas: &[Arm64FnMeta], gid: u32) -> Option<usize> {
        let mut lo = 0usize;
        let mut hi = fn_metas.len();
        while lo < hi {
            let mid = (lo + hi) >> 1;
            if fn_metas[mid].pc <= gid {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo > 0 { Some(lo - 1) } else { None }
    }

    pub fn measure_insn(mir_code: &[u64], fn_metas: &[Arm64FnMeta], gid: usize) -> u32 {
        let gid_u32 = gid as u32;
        let mut count = 0u32;
        let mut f = Arm64FnMeta { pc: 0, code_len: u32::MAX, param_count: 0, max_regs: 256 };
        if let Some(fid) = find_fn(fn_metas, gid_u32) {
            f = fn_metas[fid];
            let shrink = (f.max_regs & A64_FN_SHRINK_WRAP) != 0;
            let prolog_gid = if shrink { f.pc + 2 } else { f.pc };
            if gid_u32 == prolog_gid {
                count += count_prologue(f);
            }
            if shrink && gid_u32 < f.pc + 2 {
                f.max_regs |= A64_FN_LEAF_FAST;
            }
        }

        let (op, a_u8, b_u8, c_u8, imm) = decode_insn(mir_code[gid]);
        let a = a_u8 as u32;
        let b = b_u8 as u32;
        let c = c_u8 as u32;
        let short_br = f.code_len <= A64_SHORT_FN_MAX;

        count += match op {
            OP_NOP => 1,
            OP_LOAD_IMM => {
                if is_fp_reg(f, a) {
                    if imm == 0 { 1 } else { count_load_imm32(imm) + 1 }
                } else {
                    count_load_imm32(imm) + count_store_vr(f, a)
                }
            }
            OP_LOAD_HI32 => count_load_vr(f, a) + if imm == 0 { 1 } else { 2 } + count_store_vr(f, a),
            OP_MOV => {
                if a == b {
                    0
                } else if is_fp_reg(f, a) && is_fp_reg(f, b) {
                    1
                } else if is_fp_reg(f, a) {
                    count_load_vr(f, b) + 1
                } else if is_fp_reg(f, b) {
                    1 + count_store_vr(f, a)
                } else if is_hw(f, a) || is_hw(f, b) {
                    1
                } else {
                    2
                }
            }
            OP_ADD | OP_SUB | OP_MUL | OP_DIV | OP_UDIV | OP_BIT_AND | OP_BIT_OR | OP_BIT_XOR | OP_SHL | OP_SHR
            | OP_LSHR => count_load_vr(f, b) + count_load_vr(f, c) + 1 + count_store_vr(f, a),
            OP_MADD | OP_MSUB => {
                let d = (imm as u32) & 0xFF;
                count_load_vr(f, b) + count_load_vr(f, c) + count_load_vr(f, d) + 1 + count_store_vr(f, a)
            }
            OP_SELECT => {
                let d = (imm as u32) & 0xFF;
                if is_fp_reg(f, a) || is_fp_reg(f, b) || is_fp_reg(f, c) {
                    count_load_fp(f, b) + count_load_fp(f, c) + count_load_vr(f, d) + 2 + count_store_fp(f, a)
                } else {
                    count_load_vr(f, b) + count_load_vr(f, c) + count_load_vr(f, d) + 2 + count_store_vr(f, a)
                }
            }
            OP_CMP_SELECT => {
                let u = imm as u32;
                let lhs = u & 0xFF;
                let rhs = (u >> 8) & 0xFF;
                let fl = (u >> 16) & 0xFF;
                let cmp_w = if (fl & (CMP_FLAG_FLOAT as u32)) != 0 {
                    count_load_fp(f, lhs) + count_load_fp(f, rhs) + 1
                } else if (fl & (CMP_FLAG_IMM8 as u32)) != 0 {
                    count_load_vr(f, lhs) + 1
                } else {
                    count_load_vr(f, lhs) + count_load_vr(f, rhs) + 1
                };
                let sel_w = if is_fp_reg(f, a) || is_fp_reg(f, b) || is_fp_reg(f, c) {
                    count_load_fp(f, b) + count_load_fp(f, c) + 1 + count_store_fp(f, a)
                } else {
                    count_load_vr(f, b) + count_load_vr(f, c) + 1 + count_store_vr(f, a)
                };
                cmp_w + sel_w
            }
            OP_MOD | OP_UMOD => count_load_vr(f, b) + count_load_vr(f, c) + 2 + count_store_vr(f, a),
            OP_NEG | OP_BIT_NOT | OP_SHL_IMM | OP_SHR_IMM | OP_LSHR_IMM | OP_AND_MASK | OP_ROR_IMM | OP_CLZ
            | OP_BSWAP => count_load_vr(f, b) + 1 + count_store_vr(f, a),
            OP_CTZ => count_load_vr(f, b) + 2 + count_store_vr(f, a),
            OP_POPCNT => count_load_vr(f, b) + (if c != 0 { 5 } else { 4 }) + count_store_vr(f, a),
            OP_FNEG | OP_FABS => {
                if is_fp_reg(f, a) || is_fp_reg(f, b) {
                    count_load_fp(f, b) + 1 + count_store_fp(f, a)
                } else {
                    count_load_vr(f, b) + 1 + count_store_vr(f, a)
                }
            }
            OP_NOT | OP_BOOL_NORM => count_load_vr(f, b) + 2 + count_store_vr(f, a),
            OP_I64_TO_F64 | OP_U64_TO_F64 => count_load_vr(f, b) + 1 + count_store_fp(f, a),
            OP_F64_TO_I64 | OP_F64_TO_U64 => count_load_fp(f, b) + 1 + count_store_vr(f, a),
            OP_FSQRT | OP_FFLOOR | OP_FCEIL | OP_FROUND | OP_FTRUNC => count_load_fp(f, b) + 1 + count_store_fp(f, a),
            OP_FADD | OP_FSUB | OP_FMUL | OP_FDIV => {
                count_load_fp(f, b) + count_load_fp(f, c) + 1 + count_store_fp(f, a)
            }
            OP_FMADD => {
                let d = (imm as u32) & 0xFF;
                count_load_fp(f, b) + count_load_fp(f, c) + count_load_fp(f, d) + 1 + count_store_fp(f, a)
            }
            OP_FEQ | OP_FNE | OP_FLT | OP_FLE | OP_FGT | OP_FGE => {
                count_load_fp(f, b) + count_load_fp(f, c) + 2 + count_store_vr(f, a)
            }
            OP_EQ | OP_NE | OP_LT | OP_LE | OP_GT | OP_GE | OP_ULT | OP_ULE | OP_UGT | OP_UGE => {
                count_load_vr(f, b) + count_load_vr(f, c) + 2 + count_store_vr(f, a)
            }
            OP_JMP => 1,
            OP_JZ | OP_JNZ => count_load_vr(f, a) + if short_br { 1 } else { 2 },
            OP_CMP_JZ => {
                if (c_u8 & CMP_FLAG_FLOAT) != 0 {
                    count_load_fp(f, a) + count_load_fp(f, b) + 1 + if short_br { 1 } else { 2 }
                } else if is_cmp_jz_cbz(c_u8, b, short_br) {
                    count_load_vr(f, a) + 1
                } else {
                    let cmp_w = if (c_u8 & CMP_FLAG_IMM8) != 0 { 1 } else { count_load_vr(f, b) + 1 };
                    count_load_vr(f, a) + cmp_w + if short_br { 1 } else { 2 }
                }
            }
            OP_BOUNDS_CHK => {
                let cmp_w = if c != 0 {
                    if imm >= 0 && imm < 4096 { 1 } else { count_load_imm32(imm) + 1 }
                } else {
                    count_load_vr(f, b) + 1
                };
                count_load_vr(f, a) + cmp_w + 2
            }
            OP_CALL => {
                let reg_args = c.min(8);
                let stack_args = c.saturating_sub(8);
                let stack_bytes = if stack_args > 0 { (stack_args * 8 + 15) & !15 } else { 0 };
                let sp_adj = if stack_args > 0 { count_adjust_sp(stack_bytes) } else { 0 };
                let mut stack_w = 0u32;
                for j in 0..stack_args {
                    stack_w += if is_hw(f, b + 8 + j) { 1 } else { 2 };
                }
                let mut arg_w = 0u32;
                for i in 0..reg_args {
                    let vr = b + i;
                    if !(is_hw(f, vr) && hw_reg(f, vr) == i) {
                        arg_w += 1;
                    }
                }
                let ret_w = if is_hw(f, a) && hw_reg(f, a) == 0 { 0 } else { 1 };
                sp_adj * 2 + stack_w + arg_w + 1 + ret_w
            }
            OP_RET | OP_RET_VOID => count_epilogue(f, op, a),
            OP_ALLOCA => {
                let aligned = alloca_aligned(imm);
                if aligned == 16 {
                    3 + count_store_vr(f, a)
                } else if aligned == 32 {
                    4 + count_store_vr(f, a)
                } else {
                    6 + count_adjust_sp(aligned)
                }
            }
            OP_LOAD64 => {
                let dst_w = if is_fp_reg(f, a) { 0 } else { count_store_vr(f, a) };
                if is_scaled_uoff64(imm) {
                    count_load_vr(f, b) + 1 + dst_w
                } else {
                    let rb = if is_hw(f, b) { hw_reg(f, b) } else { 9 };
                    count_load_vr(f, b) + count_add_imm32_reg(9, rb, imm) + 1 + dst_w
                }
            }
            OP_STORE64 => {
                let val_w = if is_fp_reg(f, b) { 0 } else { count_load_vr(f, b) };
                if is_scaled_uoff64(imm) {
                    count_load_vr(f, a) + val_w + 1
                } else {
                    let ra = if is_hw(f, a) { hw_reg(f, a) } else { 9 };
                    count_load_vr(f, a) + count_add_imm32_reg(9, ra, imm) + val_w + 1
                }
            }
            OP_LOAD_IDX64 | OP_LOAD_IDX8 => count_load_vr(f, b) + count_load_vr(f, c) + 1 + count_store_vr(f, a),
            OP_STORE_IDX64 => count_load_vr(f, a) + count_load_vr(f, b) + count_load_vr(f, c) + 1,
            OP_STORE_IDX8 => {
                count_load_vr(f, a) + count_load_vr(f, b) + if imm != 0 { 0 } else { count_load_vr(f, c) } + 1
            }
            OP_ADD_IMM => {
                if a == b && imm == 0 {
                    0
                } else {
                    let rb = if is_hw(f, b) { hw_reg(f, b) } else { 9 };
                    let ra = dst_vr(f, a, 9);
                    count_load_vr(f, b) + count_add_imm32_reg(ra, rb, imm) + count_store_vr(f, a)
                }
            }
            OP_EXTERN_CALL => {
                if imm < 0 || (imm as u32) >= RT_NUM_BUILTINS {
                    1
                } else {
                    let reg_args = c.min(8);
                    let mut arg_w = 0u32;
                    for i in 0..reg_args {
                        let vr = b + i;
                        if !(is_hw(f, vr) && hw_reg(f, vr) == i) {
                            arg_w += 1;
                        }
                    }
                    let ret_w = if is_hw(f, a) && hw_reg(f, a) == 0 { 0 } else { 1 };
                    arg_w + 1 + ret_w
                }
            }
            OP_LOAD8 => {
                if is_uoff8(imm) {
                    count_load_vr(f, b) + 1 + count_store_vr(f, a)
                } else {
                    let rb = if is_hw(f, b) { hw_reg(f, b) } else { 9 };
                    count_load_vr(f, b) + count_add_imm32_reg(9, rb, imm) + 1 + count_store_vr(f, a)
                }
            }
            OP_STORE8 => {
                if is_uoff8(imm) {
                    count_load_vr(f, a) + count_load_vr(f, b) + 1
                } else {
                    let ra = if is_hw(f, a) { hw_reg(f, a) } else { 9 };
                    count_load_vr(f, a) + count_add_imm32_reg(9, ra, imm) + count_load_vr(f, b) + 1
                }
            }
            OP_RODATA_ADDR => 4 + count_store_vr(f, a),
            OP_TRAP | _ => 1,
        };
        count
    }

    pub fn emit_insn(
        mir_code: &[u64],
        fn_metas: &[Arm64FnMeta],
        offsets: &[u32],
        out: &mut [u32],
        gid: usize,
    ) -> usize {
        let gid_u32 = gid as u32;
        let total_insns = mir_code.len() as u32;
        let mut pos = offsets[gid] as usize;
        let mut f = Arm64FnMeta { pc: 0, code_len: u32::MAX, param_count: 0, max_regs: 256 };
        let mut fn_pc = u32::MAX;
        let mut fn_prolog_len = 0u32;

        if let Some(fid) = find_fn(fn_metas, gid_u32) {
            f = fn_metas[fid];
            let shrink = (f.max_regs & A64_FN_SHRINK_WRAP) != 0;
            fn_pc = if shrink { u32::MAX } else { f.pc };
            fn_prolog_len = count_prologue(f);
            let prolog_gid = if shrink { f.pc + 2 } else { f.pc };
            if gid_u32 == prolog_gid {
                pos = emit_prologue(out, pos, f);
            }
            if shrink && gid_u32 < f.pc + 2 {
                f.max_regs |= A64_FN_LEAF_FAST;
            }
        }

        let (op, a_u8, b_u8, c_u8, imm) = decode_insn(mir_code[gid]);
        let a = a_u8 as u32;
        let b = b_u8 as u32;
        let c = c_u8 as u32;
        let short_br = f.code_len <= A64_SHORT_FN_MAX;

        match op {
            OP_NOP => {
                out[pos] = nop();
                pos += 1;
            }
            OP_LOAD_IMM => {
                if is_fp_reg(f, a) {
                    let da = fp_hw_reg(a);
                    if imm == 0 {
                        out[pos] = fmov_d_x(da, 31);
                        pos += 1;
                    } else {
                        pos = emit_load_imm32(out, pos, 9, imm);
                        out[pos] = fmov_d_x(da, 9);
                        pos += 1;
                    }
                } else {
                    let ra = dst_vr(f, a, 9);
                    pos = emit_load_imm32(out, pos, ra, imm);
                    emit_store_vr(out, &mut pos, f, a, ra);
                }
            }
            OP_LOAD_HI32 => {
                let hi = imm as u32;
                let ra = emit_load_vr(out, &mut pos, f, a, 9);
                if hi == 0 {
                    out[pos] = mov_w(ra, ra);
                    pos += 1;
                } else {
                    out[pos] = movk(ra, hi & 0xFFFF, 2);
                    pos += 1;
                    out[pos] = movk(ra, hi >> 16, 3);
                    pos += 1;
                }
                emit_store_vr(out, &mut pos, f, a, ra);
            }
            OP_MOV => {
                if a == b {
                    // no-op
                } else if is_fp_reg(f, a) && is_fp_reg(f, b) {
                    out[pos] = fmov_d_d(fp_hw_reg(a), fp_hw_reg(b));
                    pos += 1;
                } else if is_fp_reg(f, a) {
                    let rb = emit_load_vr(out, &mut pos, f, b, 9);
                    out[pos] = fmov_d_x(fp_hw_reg(a), rb);
                    pos += 1;
                } else if is_fp_reg(f, b) {
                    let ra = dst_vr(f, a, 9);
                    out[pos] = fmov_x_d(ra, fp_hw_reg(b));
                    pos += 1;
                    emit_store_vr(out, &mut pos, f, a, ra);
                } else if is_hw(f, a) && is_hw(f, b) {
                    out[pos] = mov_reg(hw_reg(f, a), hw_reg(f, b));
                    pos += 1;
                } else if is_hw(f, a) {
                    out[pos] = ldr_uoff(hw_reg(f, a), 19, b - fn_spill_base(f));
                    pos += 1;
                } else if is_hw(f, b) {
                    out[pos] = str_uoff(hw_reg(f, b), 19, a - fn_spill_base(f));
                    pos += 1;
                } else {
                    let sb = fn_spill_base(f);
                    out[pos] = ldr_uoff(9, 19, b - sb);
                    pos += 1;
                    out[pos] = str_uoff(9, 19, a - sb);
                    pos += 1;
                }
            }
            OP_ADD | OP_SUB | OP_MUL | OP_DIV | OP_UDIV | OP_BIT_AND | OP_BIT_OR | OP_BIT_XOR | OP_SHL | OP_SHR
            | OP_LSHR => {
                let rb = emit_load_vr(out, &mut pos, f, b, 9);
                let rc = emit_load_vr(out, &mut pos, f, c, 10);
                let ra = dst_vr(f, a, 9);
                out[pos] = match op {
                    OP_ADD => add_reg(ra, rb, rc),
                    OP_SUB => sub_reg(ra, rb, rc),
                    OP_MUL => mul(ra, rb, rc),
                    OP_DIV => sdiv(ra, rb, rc),
                    OP_UDIV => udiv(ra, rb, rc),
                    OP_BIT_AND => and_reg(ra, rb, rc),
                    OP_BIT_OR => orr_reg(ra, rb, rc),
                    OP_BIT_XOR => eor_reg(ra, rb, rc),
                    OP_SHL => lslv(ra, rb, rc),
                    OP_SHR => asrv(ra, rb, rc),
                    OP_LSHR => lsrv(ra, rb, rc),
                    _ => unreachable!(),
                };
                pos += 1;
                emit_store_vr(out, &mut pos, f, a, ra);
            }
            OP_MADD | OP_MSUB => {
                let d = (imm as u32) & 0xFF;
                let rb = emit_load_vr(out, &mut pos, f, b, 9);
                let rc = emit_load_vr(out, &mut pos, f, c, 10);
                let rd = emit_load_vr(out, &mut pos, f, d, 11);
                let ra = dst_vr(f, a, 9);
                out[pos] = if op == OP_MADD { madd(ra, rb, rc, rd) } else { msub(ra, rb, rc, rd) };
                pos += 1;
                emit_store_vr(out, &mut pos, f, a, ra);
            }
            OP_SELECT => {
                let d = (imm as u32) & 0xFF;
                if is_fp_reg(f, a) || is_fp_reg(f, b) || is_fp_reg(f, c) {
                    let db = emit_load_fp(out, &mut pos, f, b, 0, 9);
                    let dc = emit_load_fp(out, &mut pos, f, c, 1, 10);
                    let rd = emit_load_vr(out, &mut pos, f, d, 11);
                    let da = dst_fp(f, a, 0);
                    out[pos] = cmp_imm(rd, 0);
                    pos += 1;
                    out[pos] = fcsel(da, db, dc, COND_NE);
                    pos += 1;
                    emit_store_fp(out, &mut pos, f, a, da);
                } else {
                    let rb = emit_load_vr(out, &mut pos, f, b, 9);
                    let rc = emit_load_vr(out, &mut pos, f, c, 10);
                    let rd = emit_load_vr(out, &mut pos, f, d, 11);
                    let ra = dst_vr(f, a, 9);
                    out[pos] = cmp_imm(rd, 0);
                    pos += 1;
                    out[pos] = csel(ra, rb, rc, COND_NE);
                    pos += 1;
                    emit_store_vr(out, &mut pos, f, a, ra);
                }
            }
            OP_CMP_SELECT => {
                let u = imm as u32;
                let lhs = u & 0xFF;
                let rhs = (u >> 8) & 0xFF;
                let fl = (u >> 16) & 0xFF;
                let cond = if (fl & (CMP_FLAG_FLOAT as u32)) != 0 {
                    let dl = emit_load_fp(out, &mut pos, f, lhs, 0, 9);
                    let dr = emit_load_fp(out, &mut pos, f, rhs, 1, 10);
                    out[pos] = fcmp(dl, dr);
                    pos += 1;
                    cmp_float_jump_cond(fl | (CMP_FLAG_JNZ as u32))
                } else {
                    let rl = emit_load_vr(out, &mut pos, f, lhs, 9);
                    if (fl & (CMP_FLAG_IMM8 as u32)) != 0 {
                        out[pos] = if (fl & (CMP_FLAG_IMM_SH12 as u32)) != 0 {
                            cmp_imm_sh12(rl, rhs)
                        } else {
                            cmp_imm(rl, rhs)
                        };
                        pos += 1;
                    } else {
                        let rr = emit_load_vr(out, &mut pos, f, rhs, 10);
                        out[pos] = cmp_reg(rl, rr);
                        pos += 1;
                    }
                    cmp_cond_to_a64(fl)
                };
                if is_fp_reg(f, a) || is_fp_reg(f, b) || is_fp_reg(f, c) {
                    let db = emit_load_fp(out, &mut pos, f, b, 0, 9);
                    let dc = emit_load_fp(out, &mut pos, f, c, 1, 10);
                    let da = dst_fp(f, a, 0);
                    out[pos] = fcsel(da, db, dc, cond);
                    pos += 1;
                    emit_store_fp(out, &mut pos, f, a, da);
                } else {
                    let rb = emit_load_vr(out, &mut pos, f, b, 9);
                    let rc = emit_load_vr(out, &mut pos, f, c, 10);
                    let ra = dst_vr(f, a, 9);
                    out[pos] = csel(ra, rb, rc, cond);
                    pos += 1;
                    emit_store_vr(out, &mut pos, f, a, ra);
                }
            }
            OP_MOD | OP_UMOD => {
                let rb = emit_load_vr(out, &mut pos, f, b, 9);
                let rc = emit_load_vr(out, &mut pos, f, c, 10);
                let ra = dst_vr(f, a, 9);
                out[pos] = if op == OP_MOD { sdiv(11, rb, rc) } else { udiv(11, rb, rc) };
                pos += 1;
                out[pos] = msub(ra, 11, rc, rb);
                pos += 1;
                emit_store_vr(out, &mut pos, f, a, ra);
            }
            OP_FADD | OP_FSUB | OP_FMUL | OP_FDIV => {
                let db = emit_load_fp(out, &mut pos, f, b, 0, 9);
                let dc = emit_load_fp(out, &mut pos, f, c, 1, 10);
                let da = dst_fp(f, a, 0);
                out[pos] = match op {
                    OP_FADD => fadd(da, db, dc),
                    OP_FSUB => fsub(da, db, dc),
                    OP_FMUL => fmul(da, db, dc),
                    OP_FDIV => fdiv(da, db, dc),
                    _ => unreachable!(),
                };
                pos += 1;
                emit_store_fp(out, &mut pos, f, a, da);
            }
            OP_FMADD => {
                let d = (imm as u32) & 0xFF;
                let db = emit_load_fp(out, &mut pos, f, b, 0, 9);
                let dc = emit_load_fp(out, &mut pos, f, c, 1, 10);
                let dd = emit_load_fp(out, &mut pos, f, d, 30, 11);
                let da = dst_fp(f, a, 0);
                out[pos] = fmadd(da, db, dc, dd);
                pos += 1;
                emit_store_fp(out, &mut pos, f, a, da);
            }
            OP_FNEG | OP_FABS => {
                if is_fp_reg(f, a) || is_fp_reg(f, b) {
                    let db = emit_load_fp(out, &mut pos, f, b, 0, 9);
                    let da = dst_fp(f, a, 0);
                    out[pos] = if op == OP_FNEG { fneg(da, db) } else { fabs(da, db) };
                    pos += 1;
                    emit_store_fp(out, &mut pos, f, a, da);
                } else {
                    let rb = emit_load_vr(out, &mut pos, f, b, 9);
                    let ra = dst_vr(f, a, 9);
                    out[pos] = if op == OP_FNEG { eor_imm_signbit(ra, rb) } else { and_imm_clear_signbit(ra, rb) };
                    pos += 1;
                    emit_store_vr(out, &mut pos, f, a, ra);
                }
            }
            OP_FSQRT | OP_FFLOOR | OP_FCEIL | OP_FROUND | OP_FTRUNC => {
                let db = emit_load_fp(out, &mut pos, f, b, 0, 9);
                let da = dst_fp(f, a, 0);
                out[pos] = match op {
                    OP_FSQRT => fsqrt(da, db),
                    OP_FFLOOR => frintm(da, db),
                    OP_FCEIL => frintp(da, db),
                    OP_FROUND => frinta(da, db),
                    OP_FTRUNC => frintz(da, db),
                    _ => unreachable!(),
                };
                pos += 1;
                emit_store_fp(out, &mut pos, f, a, da);
            }
            OP_I64_TO_F64 | OP_U64_TO_F64 => {
                let rb = emit_load_vr(out, &mut pos, f, b, 9);
                let da = dst_fp(f, a, 0);
                out[pos] = if op == OP_I64_TO_F64 { scvtf(da, rb) } else { ucvtf(da, rb) };
                pos += 1;
                emit_store_fp(out, &mut pos, f, a, da);
            }
            OP_F64_TO_I64 | OP_F64_TO_U64 => {
                let db = emit_load_fp(out, &mut pos, f, b, 0, 9);
                let ra = dst_vr(f, a, 9);
                out[pos] = if op == OP_F64_TO_I64 { fcvtzs(ra, db) } else { fcvtzu(ra, db) };
                pos += 1;
                emit_store_vr(out, &mut pos, f, a, ra);
            }
            OP_FEQ | OP_FNE | OP_FLT | OP_FLE | OP_FGT | OP_FGE => {
                let cond = match op {
                    OP_FEQ => COND_EQ,
                    OP_FNE => COND_NE,
                    OP_FLT => COND_MI,
                    OP_FLE => COND_LS,
                    OP_FGT => COND_GT,
                    OP_FGE => COND_GE,
                    _ => unreachable!(),
                };
                let db = emit_load_fp(out, &mut pos, f, b, 0, 9);
                let dc = emit_load_fp(out, &mut pos, f, c, 1, 10);
                let ra = dst_vr(f, a, 9);
                out[pos] = fcmp(db, dc);
                pos += 1;
                out[pos] = cset(ra, cond);
                pos += 1;
                emit_store_vr(out, &mut pos, f, a, ra);
            }
            OP_NEG => {
                let rb = emit_load_vr(out, &mut pos, f, b, 9);
                let ra = dst_vr(f, a, 9);
                out[pos] = neg_reg(ra, rb);
                pos += 1;
                emit_store_vr(out, &mut pos, f, a, ra);
            }
            OP_BIT_NOT => {
                let rb = emit_load_vr(out, &mut pos, f, b, 9);
                let ra = dst_vr(f, a, 9);
                out[pos] = mvn_reg(ra, rb);
                pos += 1;
                emit_store_vr(out, &mut pos, f, a, ra);
            }
            OP_NOT | OP_BOOL_NORM => {
                let rb = emit_load_vr(out, &mut pos, f, b, 9);
                let ra = dst_vr(f, a, 9);
                out[pos] = cmp_imm(rb, 0);
                pos += 1;
                out[pos] = cset(ra, if op == OP_NOT { COND_EQ } else { COND_NE });
                pos += 1;
                emit_store_vr(out, &mut pos, f, a, ra);
            }
            OP_EQ | OP_NE | OP_LT | OP_LE | OP_GT | OP_GE | OP_ULT | OP_ULE | OP_UGT | OP_UGE => {
                let cond = match op {
                    OP_EQ => COND_EQ,
                    OP_NE => COND_NE,
                    OP_LT => COND_LT,
                    OP_LE => COND_LE,
                    OP_GT => COND_GT,
                    OP_GE => COND_GE,
                    OP_ULT => COND_LO,
                    OP_ULE => COND_LS,
                    OP_UGT => COND_HI,
                    OP_UGE => COND_HS,
                    _ => unreachable!(),
                };
                let rb = emit_load_vr(out, &mut pos, f, b, 9);
                let rc = emit_load_vr(out, &mut pos, f, c, 10);
                let ra = dst_vr(f, a, 9);
                out[pos] = cmp_reg(rb, rc);
                pos += 1;
                out[pos] = cset(ra, cond);
                pos += 1;
                emit_store_vr(out, &mut pos, f, a, ra);
            }
            OP_JMP => {
                let target_mir_s = (gid_u32 as i32).wrapping_add(imm);
                let mut target_word = pos as u32;
                if target_mir_s >= 0 && (target_mir_s as u32) < total_insns {
                    let target_mir = target_mir_s as u32;
                    target_word = offsets[target_mir as usize];
                    if target_mir == fn_pc {
                        target_word += fn_prolog_len;
                    }
                }
                let rel = (target_word as i32) - (pos as i32);
                out[pos] = self::b(rel);
                pos += 1;
            }
            OP_JZ | OP_JNZ => {
                let ra = emit_load_vr(out, &mut pos, f, a, 9);
                let target_mir_s = (gid_u32 as i32).wrapping_add(imm);
                let mut target_word = pos as u32;
                if target_mir_s >= 0 && (target_mir_s as u32) < total_insns {
                    let target_mir = target_mir_s as u32;
                    target_word = offsets[target_mir as usize];
                    if target_mir == fn_pc {
                        target_word += fn_prolog_len;
                    }
                }
                if short_br {
                    let rel = (target_word as i32) - (pos as i32);
                    out[pos] = if op == OP_JZ { cbz(ra, rel) } else { cbnz(ra, rel) };
                    pos += 1;
                } else {
                    out[pos] = if op == OP_JZ { cbnz(ra, 2) } else { cbz(ra, 2) };
                    pos += 1;
                    let rel = (target_word as i32) - (pos as i32);
                    out[pos] = self::b(rel);
                    pos += 1;
                }
            }
            OP_CMP_JZ => {
                let target_mir_s = (gid_u32 as i32).wrapping_add(imm);
                let mut target_word = pos as u32;
                if target_mir_s >= 0 && (target_mir_s as u32) < total_insns {
                    let target_mir = target_mir_s as u32;
                    target_word = offsets[target_mir as usize];
                    if target_mir == fn_pc {
                        target_word += fn_prolog_len;
                    }
                }
                if (c_u8 & CMP_FLAG_FLOAT) != 0 {
                    let da = emit_load_fp(out, &mut pos, f, a, 0, 9);
                    let db = emit_load_fp(out, &mut pos, f, b, 1, 10);
                    out[pos] = fcmp(da, db);
                    pos += 1;
                    let jcond = cmp_float_jump_cond(c);
                    if short_br {
                        let rel = (target_word as i32) - (pos as i32);
                        out[pos] = b_cond(jcond, rel);
                        pos += 1;
                    } else {
                        out[pos] = b_cond(jcond ^ 1, 2);
                        pos += 1;
                        let rel = (target_word as i32) - (pos as i32);
                        out[pos] = self::b(rel);
                        pos += 1;
                    }
                } else {
                    let ra = emit_load_vr(out, &mut pos, f, a, 9);
                    if is_cmp_jz_cbz(c_u8, b, short_br) {
                        let rel = (target_word as i32) - (pos as i32);
                        let jump_if_zero = ((c_u8 & 7) == CMP_COND_NE) ^ ((c_u8 & CMP_FLAG_JNZ) != 0);
                        out[pos] = if jump_if_zero { cbz(ra, rel) } else { cbnz(ra, rel) };
                        pos += 1;
                    } else {
                        if (c_u8 & CMP_FLAG_IMM8) != 0 {
                            out[pos] =
                                if (c_u8 & CMP_FLAG_IMM_SH12) != 0 { cmp_imm_sh12(ra, b) } else { cmp_imm(ra, b) };
                            pos += 1;
                        } else {
                            let rb = emit_load_vr(out, &mut pos, f, b, 10);
                            out[pos] = cmp_reg(ra, rb);
                            pos += 1;
                        }
                        let true_cond = cmp_cond_to_a64(c);
                        let jcond = if (c_u8 & CMP_FLAG_JNZ) != 0 { true_cond } else { true_cond ^ 1 };
                        if short_br {
                            let rel = (target_word as i32) - (pos as i32);
                            out[pos] = b_cond(jcond, rel);
                            pos += 1;
                        } else {
                            out[pos] = b_cond(jcond ^ 1, 2);
                            pos += 1;
                            let rel = (target_word as i32) - (pos as i32);
                            out[pos] = self::b(rel);
                            pos += 1;
                        }
                    }
                }
            }
            OP_BOUNDS_CHK => {
                let ra = emit_load_vr(out, &mut pos, f, a, 9);
                if c != 0 {
                    if imm >= 0 && imm < 4096 {
                        out[pos] = cmp_imm(ra, imm as u32);
                        pos += 1;
                    } else {
                        pos = emit_load_imm32(out, pos, 10, imm);
                        out[pos] = cmp_reg(ra, 10);
                        pos += 1;
                    }
                } else {
                    let rb = emit_load_vr(out, &mut pos, f, b, 10);
                    out[pos] = cmp_reg(ra, rb);
                    pos += 1;
                }
                out[pos] = b_cond(COND_LO, 2);
                pos += 1;
                out[pos] = brk(TRAP_BOUNDS as u32);
                pos += 1;
            }
            OP_CALL => {
                let reg_args = c.min(8);
                let stack_args = c.saturating_sub(8);
                let stack_bytes = if stack_args > 0 { (stack_args * 8 + 15) & !15 } else { 0 };
                let sb = fn_spill_base(f);
                if stack_args > 0 {
                    pos = emit_sub_sp(out, pos, stack_bytes, 9);
                    for j in 0..stack_args {
                        let vr = b + 8 + j;
                        if is_hw(f, vr) {
                            out[pos] = str_uoff(hw_reg(f, vr), 31, j);
                            pos += 1;
                        } else {
                            out[pos] = ldr_uoff(9, 19, vr - sb);
                            pos += 1;
                            out[pos] = str_uoff(9, 31, j);
                            pos += 1;
                        }
                    }
                }
                for i in 0..reg_args {
                    let vr = b + i;
                    if is_hw(f, vr) {
                        let src = hw_reg(f, vr);
                        if src != i {
                            out[pos] = mov_reg(i, src);
                            pos += 1;
                        }
                    } else {
                        out[pos] = ldr_uoff(i, 19, vr - sb);
                        pos += 1;
                    }
                }
                let target_mir = imm as u32;
                let target_word = if target_mir < total_insns { offsets[target_mir as usize] } else { pos as u32 };
                let rel = (target_word as i32) - (pos as i32);
                out[pos] = bl(rel);
                pos += 1;
                if stack_args > 0 {
                    pos = emit_add_sp(out, pos, stack_bytes, 9);
                }
                if is_hw(f, a) {
                    let dst = hw_reg(f, a);
                    if dst != 0 {
                        out[pos] = mov_reg(dst, 0);
                        pos += 1;
                    }
                } else {
                    out[pos] = str_uoff(0, 19, a - sb);
                    pos += 1;
                }
            }
            OP_RET | OP_RET_VOID => {
                pos = emit_epilogue(out, pos, f, op, a);
            }
            OP_ALLOCA => {
                let aligned = alloca_aligned(imm);
                if aligned == 16 || aligned == 32 {
                    out[pos] = sub_imm(31, 31, aligned, 0);
                    pos += 1;
                    out[pos] = stp_off(31, 31, 31, 0);
                    pos += 1;
                    if aligned == 32 {
                        out[pos] = stp_off(31, 31, 31, 2);
                        pos += 1;
                    }
                    let ra = dst_vr(f, a, 9);
                    out[pos] = mov_sp(ra, 31);
                    pos += 1;
                    emit_store_vr(out, &mut pos, f, a, ra);
                } else {
                    out[pos] = mov_sp(11, 31);
                    pos += 1;
                    pos = emit_sub_sp(out, pos, aligned, 10);
                    if is_hw(f, a) {
                        let ra = hw_reg(f, a);
                        out[pos] = mov_sp(ra, 31);
                        pos += 1;
                        out[pos] = mov_reg(9, ra);
                        pos += 1;
                    } else {
                        out[pos] = mov_sp(9, 31);
                        pos += 1;
                        out[pos] = str_uoff(9, 19, a - fn_spill_base(f));
                        pos += 1;
                    }
                    out[pos] = stp_post(31, 31, 9, 2);
                    pos += 1;
                    out[pos] = cmp_reg(9, 11);
                    pos += 1;
                    out[pos] = b_cond(COND_LO, -2);
                    pos += 1;
                }
            }
            OP_LOAD64 => {
                if is_fp_reg(f, a) {
                    let da = fp_hw_reg(a);
                    if is_scaled_uoff64(imm) {
                        let rb = emit_load_vr(out, &mut pos, f, b, 9);
                        out[pos] = ldr_d_uoff(da, rb, (imm as u32) >> 3);
                        pos += 1;
                    } else {
                        let rb = emit_load_vr(out, &mut pos, f, b, 9);
                        pos = emit_add_imm32_reg(out, pos, 9, rb, 10, imm);
                        out[pos] = ldr_d_uoff(da, 9, 0);
                        pos += 1;
                    }
                } else if is_scaled_uoff64(imm) {
                    let rb = emit_load_vr(out, &mut pos, f, b, 9);
                    let ra = dst_vr(f, a, 9);
                    out[pos] = ldr_uoff(ra, rb, (imm as u32) >> 3);
                    pos += 1;
                    emit_store_vr(out, &mut pos, f, a, ra);
                } else {
                    let rb = emit_load_vr(out, &mut pos, f, b, 9);
                    pos = emit_add_imm32_reg(out, pos, 9, rb, 10, imm);
                    let ra = dst_vr(f, a, 9);
                    out[pos] = ldr_uoff(ra, 9, 0);
                    pos += 1;
                    emit_store_vr(out, &mut pos, f, a, ra);
                }
            }
            OP_STORE64 => {
                if is_fp_reg(f, b) {
                    let db = fp_hw_reg(b);
                    if is_scaled_uoff64(imm) {
                        let ra = emit_load_vr(out, &mut pos, f, a, 9);
                        out[pos] = str_d_uoff(db, ra, (imm as u32) >> 3);
                        pos += 1;
                    } else {
                        let ra = emit_load_vr(out, &mut pos, f, a, 9);
                        pos = emit_add_imm32_reg(out, pos, 9, ra, 10, imm);
                        out[pos] = str_d_uoff(db, 9, 0);
                        pos += 1;
                    }
                } else if is_scaled_uoff64(imm) {
                    let ra = emit_load_vr(out, &mut pos, f, a, 9);
                    let rb = emit_load_vr(out, &mut pos, f, b, 10);
                    out[pos] = str_uoff(rb, ra, (imm as u32) >> 3);
                    pos += 1;
                } else {
                    let ra = emit_load_vr(out, &mut pos, f, a, 9);
                    pos = emit_add_imm32_reg(out, pos, 9, ra, 10, imm);
                    let rb = emit_load_vr(out, &mut pos, f, b, 10);
                    out[pos] = str_uoff(rb, 9, 0);
                    pos += 1;
                }
            }
            OP_LOAD_IDX64 => {
                let rb = emit_load_vr(out, &mut pos, f, b, 9);
                let rc = emit_load_vr(out, &mut pos, f, c, 10);
                let ra = dst_vr(f, a, 9);
                out[pos] = ldr_reg_lsl3(ra, rb, rc);
                pos += 1;
                emit_store_vr(out, &mut pos, f, a, ra);
            }
            OP_STORE_IDX64 => {
                let ra = emit_load_vr(out, &mut pos, f, a, 9);
                let rb = emit_load_vr(out, &mut pos, f, b, 10);
                let rc = emit_load_vr(out, &mut pos, f, c, 11);
                out[pos] = str_reg_lsl3(rc, ra, rb);
                pos += 1;
            }
            OP_SHL_IMM | OP_SHR_IMM | OP_LSHR_IMM | OP_AND_MASK | OP_ROR_IMM | OP_CLZ | OP_BSWAP => {
                let rb = emit_load_vr(out, &mut pos, f, b, 9);
                let ra = dst_vr(f, a, 9);
                out[pos] = match op {
                    OP_SHL_IMM => lsl_imm(ra, rb, (imm as u32) & 63),
                    OP_SHR_IMM => asr_imm(ra, rb, (imm as u32) & 63),
                    OP_LSHR_IMM => lsr_imm(ra, rb, (imm as u32) & 63),
                    OP_AND_MASK => {
                        let k = (imm as u32).clamp(1, 63);
                        if k == 32 { mov_w(ra, rb) } else { and_mask_imm(ra, rb, k) }
                    }
                    OP_ROR_IMM => {
                        if c != 0 {
                            ror32_imm(ra, rb, (imm as u32) & 31)
                        } else {
                            ror64_imm(ra, rb, (imm as u32) & 63)
                        }
                    }
                    OP_CLZ => {
                        if c != 0 {
                            clz_w(ra, rb)
                        } else {
                            clz_x(ra, rb)
                        }
                    }
                    OP_BSWAP => {
                        if c != 0 {
                            rev_w(ra, rb)
                        } else {
                            rev_x(ra, rb)
                        }
                    }
                    _ => unreachable!(),
                };
                pos += 1;
                emit_store_vr(out, &mut pos, f, a, ra);
            }
            OP_CTZ => {
                let rb = emit_load_vr(out, &mut pos, f, b, 9);
                let ra = dst_vr(f, a, 9);
                out[pos] = if c != 0 { rbit_w(ra, rb) } else { rbit_x(ra, rb) };
                pos += 1;
                out[pos] = if c != 0 { clz_w(ra, ra) } else { clz_x(ra, ra) };
                pos += 1;
                emit_store_vr(out, &mut pos, f, a, ra);
            }
            OP_POPCNT => {
                let rb = emit_load_vr(out, &mut pos, f, b, 9);
                let ra = dst_vr(f, a, 9);
                if c != 0 {
                    out[pos] = mov_w(9, rb);
                    pos += 1;
                    out[pos] = fmov_d_x(0, 9);
                } else {
                    out[pos] = fmov_d_x(0, rb);
                }
                pos += 1;
                out[pos] = cnt_8b(0, 0);
                pos += 1;
                out[pos] = addv_8b(0, 0);
                pos += 1;
                out[pos] = umov_b0(ra, 0);
                pos += 1;
                emit_store_vr(out, &mut pos, f, a, ra);
            }
            OP_LOAD_IDX8 => {
                let rb = emit_load_vr(out, &mut pos, f, b, 9);
                let rc = emit_load_vr(out, &mut pos, f, c, 10);
                let ra = dst_vr(f, a, 9);
                out[pos] = ldrb_reg(ra, rb, rc);
                pos += 1;
                emit_store_vr(out, &mut pos, f, a, ra);
            }
            OP_STORE_IDX8 => {
                let ra = emit_load_vr(out, &mut pos, f, a, 9);
                let rb = emit_load_vr(out, &mut pos, f, b, 10);
                let rc = if imm != 0 { 31 } else { emit_load_vr(out, &mut pos, f, c, 11) };
                out[pos] = strb_reg(rc, ra, rb);
                pos += 1;
            }
            OP_ADD_IMM => {
                if !(a == b && imm == 0) {
                    let rb = emit_load_vr(out, &mut pos, f, b, 9);
                    let ra = dst_vr(f, a, 9);
                    pos = emit_add_imm32_reg(out, pos, ra, rb, 10, imm);
                    emit_store_vr(out, &mut pos, f, a, ra);
                }
            }
            OP_EXTERN_CALL => {
                let total_arm64_words = out.len() as u32;
                if imm < 0 || (imm as u32) >= RT_NUM_BUILTINS {
                    out[pos] = brk(0xFFFE);
                    pos += 1;
                } else {
                    let reg_args = c.min(8);
                    let sb = fn_spill_base(f);
                    for i in 0..reg_args {
                        let vr = b + i;
                        if is_hw(f, vr) {
                            let src = hw_reg(f, vr);
                            if src != i {
                                out[pos] = mov_reg(i, src);
                                pos += 1;
                            }
                        } else {
                            out[pos] = ldr_uoff(i, 19, vr - sb);
                            pos += 1;
                        }
                    }
                    let stub_word = rt_table_word(total_arm64_words) + (imm as u32) * RT_STUB_WORDS;
                    let rel = (stub_word as i32) - (pos as i32);
                    out[pos] = bl(rel);
                    pos += 1;
                    if is_hw(f, a) {
                        let dst = hw_reg(f, a);
                        if dst != 0 {
                            out[pos] = mov_reg(dst, 0);
                            pos += 1;
                        }
                    } else {
                        out[pos] = str_uoff(0, 19, a - sb);
                        pos += 1;
                    }
                }
            }
            OP_LOAD8 => {
                if is_uoff8(imm) {
                    let rb = emit_load_vr(out, &mut pos, f, b, 9);
                    let ra = dst_vr(f, a, 9);
                    out[pos] = ldrb_uoff(ra, rb, imm as u32);
                    pos += 1;
                    emit_store_vr(out, &mut pos, f, a, ra);
                } else {
                    let rb = emit_load_vr(out, &mut pos, f, b, 9);
                    pos = emit_add_imm32_reg(out, pos, 9, rb, 10, imm);
                    let ra = dst_vr(f, a, 9);
                    out[pos] = ldrb_uoff(ra, 9, 0);
                    pos += 1;
                    emit_store_vr(out, &mut pos, f, a, ra);
                }
            }
            OP_STORE8 => {
                if is_uoff8(imm) {
                    let ra = emit_load_vr(out, &mut pos, f, a, 9);
                    let rb = emit_load_vr(out, &mut pos, f, b, 10);
                    out[pos] = strb_uoff(rb, ra, imm as u32);
                    pos += 1;
                } else {
                    let ra = emit_load_vr(out, &mut pos, f, a, 9);
                    pos = emit_add_imm32_reg(out, pos, 9, ra, 10, imm);
                    let rb = emit_load_vr(out, &mut pos, f, b, 10);
                    out[pos] = strb_uoff(rb, 9, 0);
                    pos += 1;
                }
            }
            OP_RODATA_ADDR => {
                let rodata_w = rodata_word(out.len() as u32);
                let delta_u = ((rodata_w - pos as u32).wrapping_mul(4)).wrapping_add(imm as u32);
                let ra = dst_vr(f, a, 9);
                out[pos] = adr(9, 0);
                pos += 1;
                out[pos] = movz(10, delta_u & 0xFFFF, 0);
                pos += 1;
                out[pos] = movk(10, delta_u >> 16, 1);
                pos += 1;
                out[pos] = add_sxtw(ra, 9, 10);
                pos += 1;
                emit_store_vr(out, &mut pos, f, a, ra);
            }
            OP_TRAP => {
                out[pos] = brk((imm as u32) & 0xFFFF);
                pos += 1;
            }
            _ => {
                out[pos] = brk(0xFFFF);
                pos += 1;
            }
        }
        pos
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compiler::{CompileTimings, CompiledFn};
    use crate::vm;

    fn make_program(fns: Vec<(&str, u32, u32, Vec<u64>)>) -> CompiledProgram {
        let mut code = Vec::new();
        let mut functions = Vec::new();
        let mut fn_by_name = HashMap::new();
        for (id, (name, params, max_regs, insns)) in fns.into_iter().enumerate() {
            let pc = code.len() as u32;
            let code_len = insns.len() as u32;
            code.extend(insns);
            fn_by_name.insert(name.to_string(), functions.len());
            functions.push(CompiledFn {
                name: name.to_string(),
                fn_id: id as u32,
                pc,
                code_len,
                param_count: params,
                max_regs,
            });
        }
        CompiledProgram {
            rodata: Vec::new(),
            timings: CompileTimings {
                upload_ms: 0.0,
                lex_gpu_ms: 0.0,
                lex_wall_ms: 0.0,
                index_gpu_ms: 0.0,
                index_wall_ms: 0.0,
                codegen_gpu_ms: 0.0,
                codegen_wall_ms: 0.0,
                pack_gpu_ms: 0.0,
                pack_wall_ms: 0.0,
                total_gpu_ms: 0.0,
                total_wall_ms: 0.0,
                src_bytes: 0,
                num_tokens: 0,
                num_fns: functions.len(),
                total_insns: code.len(),
            },
            code,
            functions,
            fn_by_name,
        }
    }

    #[test]
    fn test_aarch64_bit_encodings() {
        // Prologue & epilogue staples
        assert_eq!(enc::stp_pre(29, 30, 31, -4), 0xA9BE_7BFD); // stp x29, x30, [sp, #-32]!
        assert_eq!(enc::ldp_post(29, 30, 31, 4), 0xA8C2_7BFD); // ldp x29, x30, [sp], #32
        assert_eq!(enc::stp_post(31, 31, 9, 2), 0xA881_7D3F); // stp xzr, xzr, [x9], #16
        assert_eq!(enc::mov_sp(29, 31), 0x9100_03FD); // mov x29, sp
        assert_eq!(enc::mov_sp(31, 29), 0x9100_03BF); // mov sp, x29
        assert_eq!(enc::str_uoff(19, 31, 2), 0xF900_0BF3); // str x19, [sp, #16]
        assert_eq!(enc::ldr_uoff(19, 31, 2), 0xF940_0BF3); // ldr x19, [sp, #16]
        assert_eq!(enc::ret(), 0xD65F_03C0); // ret
        assert_eq!(enc::nop(), 0xD503_201F); // nop

        // Arithmetic & bitops
        assert_eq!(enc::add_reg(0, 0, 1), 0x8B01_0000); // add x0, x0, x1
        assert_eq!(enc::sub_reg(9, 9, 10), 0xCB0A_0129); // sub x9, x9, x10
        assert_eq!(enc::sub_imm(31, 31, 32, 0), 0xD100_83FF); // sub sp, sp, #32
        assert_eq!(enc::sub_ext_sp(31, 31, 9), 0xCB29_63FF); // sub sp, sp, x9, uxtx #0
        assert_eq!(enc::add_ext_sp(31, 31, 9), 0x8B29_63FF); // add sp, sp, x9, uxtx #0
        assert_eq!(enc::neg_reg(9, 9), 0xCB09_03E9); // neg x9, x9
        assert_eq!(enc::mul(0, 0, 1), 0x9B01_7C00); // mul x0, x0, x1
        assert_eq!(enc::madd(0, 1, 2, 3), 0x9B02_0C20); // madd x0, x1, x2, x3
        assert_eq!(enc::sdiv(0, 0, 1), 0x9AC1_0C00); // sdiv x0, x0, x1
        assert_eq!(enc::msub(9, 11, 10, 9), 0x9B0A_A569); // msub x9, x11, x10, x9
        assert_eq!(enc::fmadd(0, 1, 2, 3), 0x1F42_0C20); // fmadd d0, d1, d2, d3
        assert_eq!(enc::fmadd(16, 17, 18, 19), 0x1F52_4E30); // fmadd d16, d17, d18, d19
        assert_eq!(enc::frintm(0, 1), 0x1E65_4020); // frintm d0, d1
        assert_eq!(enc::frintp(0, 1), 0x1E64_C020); // frintp d0, d1
        assert_eq!(enc::frinta(0, 1), 0x1E66_4020); // frinta d0, d1
        assert_eq!(enc::frintz(0, 1), 0x1E65_C020); // frintz d0, d1
        assert_eq!(enc::frintm(16, 17), 0x1E65_4230); // frintm d16, d17
        assert_eq!(enc::frinta(16, 17), 0x1E66_4230); // frinta d16, d17
        assert_eq!(enc::and_reg(0, 0, 1), 0x8A01_0000); // and x0, x0, x1
        assert_eq!(enc::orr_reg(0, 0, 1), 0xAA01_0000); // orr x0, x0, x1
        assert_eq!(enc::eor_reg(0, 0, 1), 0xCA01_0000); // eor x0, x0, x1
        assert_eq!(enc::mvn_reg(9, 9), 0xAA29_03E9); // mvn x9, x9
        assert_eq!(enc::lslv(9, 9, 10), 0x9ACA_2129); // lslv x9, x9, x10
        assert_eq!(enc::asrv(9, 9, 10), 0x9ACA_2929); // asrv x9, x9, x10

        // Comparisons & conditional set
        assert_eq!(enc::cmp_reg(0, 1), 0xEB01_001F); // cmp x0, x1
        assert_eq!(enc::cmp_imm(0, 0), 0xF100_001F); // cmp x0, #0
        assert_eq!(enc::cset(0, enc::COND_EQ), 0x9A9F_17E0); // cset x0, eq
        assert_eq!(enc::cset(0, enc::COND_NE), 0x9A9F_07E0); // cset x0, ne
        assert_eq!(enc::cset(0, enc::COND_LT), 0x9A9F_A7E0); // cset x0, lt
        assert_eq!(enc::cset(0, enc::COND_LE), 0x9A9F_C7E0); // cset x0, le
        assert_eq!(enc::cset(0, enc::COND_GT), 0x9A9F_D7E0); // cset x0, gt
        assert_eq!(enc::cset(0, enc::COND_GE), 0x9A9F_B7E0); // cset x0, ge
        assert_eq!(enc::csel(0, 1, 2, enc::COND_EQ), 0x9A82_0020); // csel x0, x1, x2, eq
        assert_eq!(enc::csel(0, 1, 2, enc::COND_LT), 0x9A82_B020); // csel x0, x1, x2, lt
        assert_eq!(enc::csel(12, 13, 14, enc::COND_NE), 0x9A8E_11AC); // csel x12, x13, x14, ne
        assert_eq!(enc::fcsel(0, 1, 2, enc::COND_MI), 0x1E62_4C20); // fcsel d0, d1, d2, mi
        assert_eq!(enc::clz_x(0, 1), 0xDAC0_1020); // clz x0, x1
        assert_eq!(enc::clz_w(0, 1), 0x5AC0_1020); // clz w0, w1
        assert_eq!(enc::clz_x(12, 13), 0xDAC0_11AC); // clz x12, x13
        assert_eq!(enc::rbit_x(0, 1), 0xDAC0_0020); // rbit x0, x1
        assert_eq!(enc::rbit_w(0, 1), 0x5AC0_0020); // rbit w0, w1
        assert_eq!(enc::rev_x(0, 1), 0xDAC0_0C20); // rev x0, x1
        assert_eq!(enc::rev_w(0, 1), 0x5AC0_0820); // rev w0, w1
        assert_eq!(enc::rev_x(12, 13), 0xDAC0_0DAC); // rev x12, x13
        assert_eq!(enc::cnt_8b(0, 0), 0x0E20_5800); // cnt v0.8b, v0.8b
        assert_eq!(enc::addv_8b(0, 0), 0x0E31_B800); // addv b0, v0.8b
        assert_eq!(enc::umov_b0(0, 0), 0x0E01_3C00); // umov w0, v0.b[0]
        assert_eq!(enc::umov_b0(12, 0), 0x0E01_3C0C); // umov w12, v0.b[0]

        // Move wide
        assert_eq!(enc::movz(0, 0, 0), 0xD280_0000); // movz x0, #0
        assert_eq!(enc::movn(0, 0, 0), 0x9280_0000); // movn x0, #0  (-1)
        assert_eq!(enc::movk(9, 0x1234, 1), 0xF2A2_4689); // movk x9, #0x1234, lsl #16

        // Indexed loads/stores
        assert_eq!(enc::ldr_reg_lsl3(9, 9, 10), 0xF86A_7929); // ldr x9, [x9, x10, lsl #3]
        assert_eq!(enc::str_reg_lsl3(11, 9, 10), 0xF82A_792B); // str x11, [x9, x10, lsl #3]

        // Branches, calls, trap
        assert_eq!(enc::b(2), 0x1400_0002); // b +8
        assert_eq!(enc::b(-1), 0x17FF_FFFF); // b -4
        assert_eq!(enc::bl(1), 0x9400_0001); // bl +4
        assert_eq!(enc::bl(-1), 0x97FF_FFFF); // bl -4
        assert_eq!(enc::br(16), 0xD61F_0200); // br x16
        assert_eq!(enc::blr(16), 0xD63F_0200); // blr x16
        assert_eq!(enc::b_cond(enc::COND_LO, -2), 0x54FF_FFC3); // b.lo -8
        assert_eq!(enc::cbz(9, 2), 0xB400_0049); // cbz x9, +8
        assert_eq!(enc::cbnz(9, 2), 0xB500_0049); // cbnz x9, +8
        assert_eq!(enc::brk(1), 0xD420_0020); // brk #1
        assert_eq!(enc::svc(0x80), 0xD400_1001); // svc #0x80

        // Milestone 3 byte loads/stores, PC-relative rodata, unsigned div, bit clear, literal load
        assert_eq!(enc::ldrb_uoff(9, 9, 0), 0x3940_0129); // ldrb w9, [x9]
        assert_eq!(enc::ldrb_uoff(9, 9, 17), 0x3940_4529); // ldrb w9, [x9, #17]
        assert_eq!(enc::strb_uoff(10, 9, 0), 0x3900_012A); // strb w10, [x9]
        assert_eq!(enc::strb_uoff(10, 9, 255), 0x3903_FD2A); // strb w10, [x9, #255]
        assert_eq!(enc::adr(9, 0), 0x1000_0009); // adr x9, #0
        assert_eq!(enc::add_sxtw(9, 9, 10), 0x8B2A_C129); // add x9, x9, w10, sxtw
        assert_eq!(enc::ldr_lit(16, 2), 0x5800_0050); // ldr x16, #8
        assert_eq!(enc::udiv(13, 0, 12), 0x9ACC_080D); // udiv x13, x0, x12
        assert_eq!(enc::bic_reg(1, 1, 9), 0x8A29_0021); // bic x1, x1, x9
        assert_eq!(enc::stp_off(19, 20, 2, 0), 0xA900_5053); // stp x19, x20, [x2]
        assert_eq!(enc::ldp_off(19, 20, 16, 0), 0xA940_5213); // ldp x19, x20, [x16]
        assert_eq!(enc::stp_d_off(8, 9, 2, 14), 0x6D07_2448); // stp d8, d9, [x2, #112]
        assert_eq!(enc::ldp_d_off(8, 9, 16, 14), 0x6D47_2608); // ldp d8, d9, [x16, #112]
    }

    #[test]
    fn test_measure_emit_exact_parity_all_37_opcodes() {
        // Exercises every opcode 0..=36 and every immediate range branch in measure/emit.
        let insns = vec![
            encode_insn(OP_NOP, 0, 0, 0, 0),
            encode_insn(OP_LOAD_IMM, 0, 0, 0, 0),
            encode_insn(OP_LOAD_IMM, 1, 0, 0, 65535),
            encode_insn(OP_LOAD_IMM, 2, 0, 0, 65536),
            encode_insn(OP_LOAD_IMM, 3, 0, 0, i32::MAX),
            encode_insn(OP_LOAD_IMM, 4, 0, 0, -1),
            encode_insn(OP_LOAD_IMM, 5, 0, 0, -65536),
            encode_insn(OP_LOAD_IMM, 6, 0, 0, -65537),
            encode_insn(OP_LOAD_IMM, 7, 0, 0, -65538),
            encode_insn(OP_LOAD_IMM, 8, 0, 0, i32::MIN),
            encode_insn(OP_LOAD_HI32, 8, 0, 0, 0x1234_5678),
            encode_insn(OP_MOV, 9, 8, 0, 0),
            encode_insn(OP_ADD, 10, 1, 2, 0),
            encode_insn(OP_SUB, 10, 1, 2, 0),
            encode_insn(OP_MUL, 10, 1, 2, 0),
            encode_insn(OP_DIV, 10, 1, 2, 0),
            encode_insn(OP_MOD, 10, 1, 2, 0),
            encode_insn(OP_BIT_AND, 10, 1, 2, 0),
            encode_insn(OP_BIT_OR, 10, 1, 2, 0),
            encode_insn(OP_BIT_XOR, 10, 1, 2, 0),
            encode_insn(OP_SHL, 10, 1, 2, 0),
            encode_insn(OP_SHR, 10, 1, 2, 0),
            encode_insn(OP_NEG, 10, 1, 0, 0),
            encode_insn(OP_NOT, 10, 1, 0, 0),
            encode_insn(OP_BIT_NOT, 10, 1, 0, 0),
            encode_insn(OP_BOOL_NORM, 10, 1, 0, 0),
            encode_insn(OP_EQ, 10, 1, 2, 0),
            encode_insn(OP_NE, 10, 1, 2, 0),
            encode_insn(OP_LT, 10, 1, 2, 0),
            encode_insn(OP_LE, 10, 1, 2, 0),
            encode_insn(OP_GT, 10, 1, 2, 0),
            encode_insn(OP_GE, 10, 1, 2, 0),
            encode_insn(OP_ADD_IMM, 10, 1, 0, 0),
            encode_insn(OP_ADD_IMM, 10, 1, 0, 4095),
            encode_insn(OP_ADD_IMM, 10, 1, 0, -4095),
            encode_insn(OP_ADD_IMM, 10, 1, 0, 4096),
            encode_insn(OP_ADD_IMM, 10, 1, 0, i32::MIN),
            encode_insn(OP_ALLOCA, 11, 0, 0, 0),
            encode_insn(OP_ALLOCA, 11, 0, 0, 24),
            encode_insn(OP_ALLOCA, 11, 0, 0, 4096),
            encode_insn(OP_ALLOCA, 11, 0, 0, 4112),
            encode_insn(OP_ALLOCA, 11, 0, 0, 100_000),
            encode_insn(OP_LOAD64, 12, 11, 0, 0),
            encode_insn(OP_LOAD64, 12, 11, 0, 24),
            encode_insn(OP_LOAD64, 12, 11, 0, 3),
            encode_insn(OP_LOAD64, 12, 11, 0, -8),
            encode_insn(OP_LOAD64, 12, 11, 0, 40000),
            encode_insn(OP_STORE64, 11, 12, 0, 0),
            encode_insn(OP_STORE64, 11, 12, 0, 16),
            encode_insn(OP_STORE64, 11, 12, 0, 5),
            encode_insn(OP_STORE64, 11, 12, 0, -16),
            encode_insn(OP_STORE64, 11, 12, 0, 50000),
            encode_insn(OP_LOAD_IDX64, 12, 11, 1, 0),
            encode_insn(OP_STORE_IDX64, 11, 1, 12, 0),
            encode_insn(OP_JMP, 0, 0, 0, 1),
            encode_insn(OP_JZ, 10, 0, 0, 1),
            encode_insn(OP_JNZ, 10, 0, 0, 1),
            encode_insn(OP_CALL, 13, 0, 0, 0),
            encode_insn(OP_CALL, 13, 0, 8, 0),
            encode_insn(OP_CALL, 13, 0, 11, 0),
            encode_insn(OP_EXTERN_CALL, 14, 0, 0, BUILTIN_WRITE_NL),
            encode_insn(OP_EXTERN_CALL, 14, 0, 1, BUILTIN_PRINT_I64),
            encode_insn(OP_EXTERN_CALL, 14, 0, 2, BUILTIN_WRITE_STR),
            encode_insn(OP_EXTERN_CALL, 14, 0, 3, BUILTIN_REALLOC),
            encode_insn(OP_EXTERN_CALL, 14, 0, 1, 99), // invalid builtin id -> BRK
            encode_insn(OP_LOAD8, 15, 11, 0, 0),
            encode_insn(OP_LOAD8, 15, 11, 0, 4095),
            encode_insn(OP_LOAD8, 15, 11, 0, 4096),
            encode_insn(OP_LOAD8, 15, 11, 0, -1),
            encode_insn(OP_LOAD8, 15, 11, 0, -5000),
            encode_insn(OP_STORE8, 11, 15, 0, 0),
            encode_insn(OP_STORE8, 11, 15, 0, 4095),
            encode_insn(OP_STORE8, 11, 15, 0, 4096),
            encode_insn(OP_STORE8, 11, 15, 0, -1),
            encode_insn(OP_STORE8, 11, 15, 0, -5000),
            encode_insn(OP_RODATA_ADDR, 16, 0, 0, 0),
            encode_insn(OP_RODATA_ADDR, 16, 0, 0, 12345),
            encode_insn(OP_MADD, 10, 1, 2, 3),
            encode_insn(OP_MSUB, 16, 17, 18, 19),
            encode_insn(OP_FMADD, 10, 1, 2, 3),
            encode_insn(OP_FMADD, 16, 17, 18, 19),
            encode_insn(OP_FFLOOR, 10, 1, 0, 0),
            encode_insn(OP_FCEIL, 16, 17, 0, 0),
            encode_insn(OP_FROUND, 10, 1, 0, 0),
            encode_insn(OP_FTRUNC, 16, 17, 0, 0),
            encode_insn(OP_SELECT, 10, 1, 2, 3),
            encode_insn(OP_SELECT, 16, 17, 18, 19),
            encode_insn(OP_CMP_SELECT, 10, 1, 2, 3 | (4 << 8) | ((CMP_COND_LT as i32) << 16)),
            encode_insn(OP_CMP_SELECT, 16, 17, 18, 19 | (5 << 8) | (((CMP_COND_EQ | CMP_FLAG_IMM8) as i32) << 16)),
            encode_insn(OP_CMP_SELECT, 10, 1, 2, 3 | (4 << 8) | (((CMP_COND_LE | CMP_FLAG_FLOAT) as i32) << 16)),
            encode_insn(OP_CLZ, 10, 1, 0, 0),
            encode_insn(OP_CLZ, 16, 17, 1, 0),
            encode_insn(OP_CTZ, 10, 1, 0, 0),
            encode_insn(OP_CTZ, 16, 17, 1, 0),
            encode_insn(OP_BSWAP, 10, 1, 0, 0),
            encode_insn(OP_BSWAP, 16, 17, 1, 0),
            encode_insn(OP_POPCNT, 10, 1, 0, 0),
            encode_insn(OP_POPCNT, 16, 17, 1, 0),
            encode_insn(OP_TRAP, 0, 0, 0, TRAP_BOUNDS),
            encode_insn(OP_RET_VOID, 0, 0, 0, 0),
            encode_insn(OP_RET, 0, 0, 0, 0),
        ];

        let prog = make_program(vec![("all_ops", 11, 20, insns)]);
        let bin = Arm64Backend::compile_cpu_reference(&prog).expect("measure/emit parity must succeed");
        assert!(bin.word_count() > 200);
        assert!(bin.functions.contains_key("all_ops"));
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn test_map_jit_hand_encoded_add_smoke() {
        // Hand-encoded Apple Silicon AArch64: `add x0, x0, x1; ret`
        let words = vec![enc::add_reg(0, 0, 1), enc::ret()];
        let mut fns = HashMap::new();
        fns.insert(
            "add".to_string(),
            Arm64FnEntry { name: "add".to_string(), word_offset: 0, byte_offset: 0, param_count: 2, max_regs: 2 },
        );
        let jit = Arm64Jit::from_words(&words, fns).expect("MAP_JIT allocation must succeed");
        assert_eq!(jit.call("add", &[17, 25]).unwrap(), 42);
        assert_eq!(jit.call("add", &[-100, 37]).unwrap(), -63);
        assert_eq!(jit.call("add", &[i64::MAX, 1]).unwrap(), i64::MIN);
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn test_jit_matches_vm_alu_bitops_imms_and_cmps() {
        // Function testing signed arithmetic, wrapping overflow, div/mod, shifts, bitops,
        // 64-bit immediates, ADD_IMM (all range tiers), NOT/BIT_NOT/BOOL_NORM/NEG, and all 6 cmps.
        let insns = vec![
            // r0 = a, r1 = b
            encode_insn(OP_ADD, 2, 0, 1, 0),         // r2 = a + b
            encode_insn(OP_SUB, 3, 0, 1, 0),         // r3 = a - b
            encode_insn(OP_MUL, 4, 2, 3, 0),         // r4 = (a+b)*(a-b)
            encode_insn(OP_DIV, 5, 4, 1, 0),         // r5 = r4 / b
            encode_insn(OP_MOD, 6, 4, 1, 0),         // r6 = r4 % b
            encode_insn(OP_BIT_AND, 7, 5, 6, 0),     // r7 = r5 & r6
            encode_insn(OP_BIT_OR, 8, 5, 6, 0),      // r8 = r5 | r6
            encode_insn(OP_BIT_XOR, 9, 7, 8, 0),     // r9 = r7 ^ r8
            encode_insn(OP_LOAD_IMM, 10, 0, 0, 3),   // r10 = 3
            encode_insn(OP_SHL, 11, 9, 10, 0),       // r11 = r9 << 3
            encode_insn(OP_SHR, 12, 11, 10, 0),      // r12 = r11 >> 3 (arithmetic!)
            encode_insn(OP_NEG, 13, 12, 0, 0),       // r13 = -r12
            encode_insn(OP_BIT_NOT, 14, 13, 0, 0),   // r14 = !r13
            encode_insn(OP_NOT, 15, 14, 0, 0),       // r15 = (r14 == 0)
            encode_insn(OP_BOOL_NORM, 16, 14, 0, 0), // r16 = (r14 != 0)
            encode_insn(OP_LT, 17, 0, 1, 0),
            encode_insn(OP_LE, 18, 0, 1, 0),
            encode_insn(OP_GT, 19, 0, 1, 0),
            encode_insn(OP_GE, 20, 0, 1, 0),
            encode_insn(OP_EQ, 21, 0, 1, 0),
            encode_insn(OP_NE, 22, 0, 1, 0),
            // Combine all comparison & bool flags into r23
            encode_insn(OP_ADD, 23, 15, 16, 0),
            encode_insn(OP_ADD, 23, 23, 17, 0),
            encode_insn(OP_ADD, 23, 23, 18, 0),
            encode_insn(OP_ADD, 23, 23, 19, 0),
            encode_insn(OP_ADD, 23, 23, 20, 0),
            encode_insn(OP_ADD, 23, 23, 21, 0),
            encode_insn(OP_ADD, 23, 23, 22, 0),
            // Test 64-bit immediate & ADD_IMM across all boundary values
            encode_insn(OP_LOAD_IMM, 24, 0, 0, -65538),
            encode_insn(OP_LOAD_HI32, 24, 0, 0, 0x0123_4567),
            encode_insn(OP_ADD_IMM, 24, 24, 0, 0),
            encode_insn(OP_ADD_IMM, 24, 24, 0, 1234),
            encode_insn(OP_ADD_IMM, 24, 24, 0, -2345),
            encode_insn(OP_ADD_IMM, 24, 24, 0, 100_000),
            encode_insn(OP_ADD_IMM, 24, 24, 0, i32::MIN),
            encode_insn(OP_ADD, 25, 14, 23, 0),
            encode_insn(OP_ADD, 25, 25, 24, 0),
            encode_insn(OP_RET, 25, 0, 0, 0),
        ];

        // Also test i64::MIN / -1 and i64::MIN % -1 wrapping semantics!
        let div_edge = vec![
            encode_insn(OP_DIV, 2, 0, 1, 0),
            encode_insn(OP_MOD, 3, 0, 1, 0),
            encode_insn(OP_ADD, 4, 2, 3, 0),
            encode_insn(OP_RET, 4, 0, 0, 0),
        ];

        let prog = make_program(vec![("alu_mix", 2, 30, insns), ("div_edge", 2, 6, div_edge)]);
        let jit = Arm64Backend::compile_cpu_reference(&prog).unwrap().into_jit().unwrap();

        for &(a, b) in &[(17i64, 5i64), (-100, 7), (42, -9), (-77, -13), (0, 1), (1_000_000_007, 1337)] {
            let expected = vm::execute(&prog, "alu_mix", &[a, b]).unwrap();
            let got = jit.call("alu_mix", &[a, b]).unwrap();
            assert_eq!(got, expected, "alu_mix({}, {}) mismatch", a, b);
        }

        // Signed wrapping division edge case: i64::MIN / -1 == i64::MIN, i64::MIN % -1 == 0
        let expected_edge = vm::execute(&prog, "div_edge", &[i64::MIN, -1]).unwrap();
        let got_edge = jit.call("div_edge", &[i64::MIN, -1]).unwrap();
        assert_eq!(got_edge, expected_edge);
        assert_eq!(got_edge, i64::MIN);
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn test_jit_loop_at_fn_pc_skips_prologue() {
        // Loop starts at local_pc == 0 (fn_pc)! Tests that OP_JMP back to fn_pc skips prologue.
        // fn countdown(n: i64) -> i64 {
        //   loop { if n == 0 { return acc; } ... }
        // }
        // r0 = n, r1 = acc (init via parameter 1)
        let insns = vec![
            // pc 0 (fn_pc!): if r0 == 0 -> pc 5
            encode_insn(OP_JZ, 0, 0, 0, 5),
            // pc 1: r1 = r1 + r0
            encode_insn(OP_ADD, 1, 1, 0, 0),
            // pc 2: r0 = r0 - 1
            encode_insn(OP_ADD_IMM, 0, 0, 0, -1),
            // pc 3: nop
            encode_insn(OP_NOP, 0, 0, 0, 0),
            // pc 4: jump back to pc 0 (fn_pc!)
            encode_insn(OP_JMP, 0, 0, 0, -4),
            // pc 5: return r1
            encode_insn(OP_RET, 1, 0, 0, 0),
        ];

        let prog = make_program(vec![("sum_down", 2, 4, insns)]);
        let jit = Arm64Backend::compile_cpu_reference(&prog).unwrap().into_jit().unwrap();

        for n in [0, 1, 10, 100, 10_000] {
            let expected = vm::execute(&prog, "sum_down", &[n, 0]).unwrap();
            let got = jit.call("sum_down", &[n, 0]).unwrap();
            assert_eq!(got, expected);
            assert_eq!(got, n * (n + 1) / 2);
        }
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn test_jit_recursion_multi_fn_and_10_arg_call() {
        // fn fib(n) at pc 0:
        let fib_pc = 0i32;
        let fib_insns = vec![
            encode_insn(OP_LOAD_IMM, 1, 0, 0, 2),  // 0: r1 = 2
            encode_insn(OP_LT, 2, 0, 1, 0),        // 1: r2 = (n < 2)
            encode_insn(OP_JZ, 2, 0, 0, 2),        // 2: if !r2 goto 4
            encode_insn(OP_RET, 0, 0, 0, 0),       // 3: return n
            encode_insn(OP_ADD_IMM, 3, 0, 0, -1),  // 4: r3 = n - 1
            encode_insn(OP_CALL, 4, 3, 1, fib_pc), // 5: r4 = fib(r3)
            encode_insn(OP_ADD_IMM, 5, 0, 0, -2),  // 6: r5 = n - 2
            encode_insn(OP_CALL, 6, 5, 1, fib_pc), // 7: r6 = fib(r5)
            encode_insn(OP_ADD, 7, 4, 6, 0),       // 8: r7 = r4 + r6
            encode_insn(OP_RET, 7, 0, 0, 0),       // 9: return r7
        ];

        // fn sum10(a0..a9) at pc 10 (tests 8 reg args + 2 Darwin stack args!):
        let sum10_pc = fib_insns.len() as i32;
        let sum10_insns = vec![
            encode_insn(OP_ADD, 0, 0, 1, 0),
            encode_insn(OP_ADD, 0, 0, 2, 0),
            encode_insn(OP_ADD, 0, 0, 3, 0),
            encode_insn(OP_ADD, 0, 0, 4, 0),
            encode_insn(OP_ADD, 0, 0, 5, 0),
            encode_insn(OP_ADD, 0, 0, 6, 0),
            encode_insn(OP_ADD, 0, 0, 7, 0),
            encode_insn(OP_ADD, 0, 0, 8, 0),
            encode_insn(OP_ADD, 0, 0, 9, 0),
            encode_insn(OP_RET, 0, 0, 0, 0),
        ];

        // fn call_sum10(base) -> sum10(base+0, base+1, ..., base+9):
        let caller_insns = vec![
            encode_insn(OP_ADD_IMM, 1, 0, 0, 0),
            encode_insn(OP_ADD_IMM, 2, 0, 0, 1),
            encode_insn(OP_ADD_IMM, 3, 0, 0, 2),
            encode_insn(OP_ADD_IMM, 4, 0, 0, 3),
            encode_insn(OP_ADD_IMM, 5, 0, 0, 4),
            encode_insn(OP_ADD_IMM, 6, 0, 0, 5),
            encode_insn(OP_ADD_IMM, 7, 0, 0, 6),
            encode_insn(OP_ADD_IMM, 8, 0, 0, 7),
            encode_insn(OP_ADD_IMM, 9, 0, 0, 8),
            encode_insn(OP_ADD_IMM, 10, 0, 0, 9),
            encode_insn(OP_CALL, 11, 1, 10, sum10_pc),
            encode_insn(OP_RET, 11, 0, 0, 0),
        ];

        // fn sum8(a0..a7) -> direct external 8-arg AAPCS64 call:
        let sum8_insns = vec![
            encode_insn(OP_ADD, 0, 0, 1, 0),
            encode_insn(OP_ADD, 0, 0, 2, 0),
            encode_insn(OP_ADD, 0, 0, 3, 0),
            encode_insn(OP_ADD, 0, 0, 4, 0),
            encode_insn(OP_ADD, 0, 0, 5, 0),
            encode_insn(OP_ADD, 0, 0, 6, 0),
            encode_insn(OP_ADD, 0, 0, 7, 0),
            encode_insn(OP_RET, 0, 0, 0, 0),
        ];

        let prog = make_program(vec![
            ("fib", 1, 8, fib_insns),
            ("sum10", 10, 10, sum10_insns),
            ("call_sum10", 1, 12, caller_insns),
            ("sum8", 8, 8, sum8_insns),
        ]);
        let jit = Arm64Backend::compile_cpu_reference(&prog).unwrap().into_jit().unwrap();

        for n in [0, 1, 2, 5, 10, 20] {
            let expected = vm::execute(&prog, "fib", &[n]).unwrap();
            let got = jit.call("fib", &[n]).unwrap();
            assert_eq!(got, expected, "fib({}) mismatch", n);
        }
        assert_eq!(jit.call("fib", &[20]).unwrap(), 6765);

        let expected10 = vm::execute(&prog, "call_sum10", &[100]).unwrap();
        let got10 = jit.call("call_sum10", &[100]).unwrap();
        assert_eq!(got10, expected10);
        assert_eq!(got10, 1045);

        let expected8 = vm::execute(&prog, "sum8", &[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        let got8 = jit.call("sum8", &[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        assert_eq!(got8, expected8);
        assert_eq!(got8, 36);
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn test_jit_alloca_memory_and_high_registers() {
        // Tests OP_ALLOCA (including deterministic zero-init & >4096 byte alloca),
        // OP_STORE64/OP_LOAD64 (scaled + negative offset via shifted ptr),
        // OP_STORE_IDX64/OP_LOAD_IDX64, pointer passing to a helper fn, and r255 virtual reg!
        let helper_pc = 0i32;
        // fn read_pair(ptr: i64) -> *(ptr+8) + *(ptr+16)
        let helper_insns = vec![
            encode_insn(OP_LOAD64, 1, 0, 0, 8),
            encode_insn(OP_LOAD64, 2, 0, 0, 16),
            encode_insn(OP_ADD, 3, 1, 2, 0),
            encode_insn(OP_RET, 3, 0, 0, 0),
        ];

        // fn mem_test(val: i64) -> i64
        let mem_insns = vec![
            // Small alloca (64 bytes = 8 i64 slots, zero-initialized)
            encode_insn(OP_ALLOCA, 1, 0, 0, 64),
            // Check zero-initialized slot 5 before writing anything to it!
            encode_insn(OP_LOAD64, 2, 1, 0, 40),
            // Store via OP_STORE64 (scaled offsets 8 and 16)
            encode_insn(OP_STORE64, 1, 0, 0, 8),
            encode_insn(OP_ADD_IMM, 3, 0, 0, 100),
            encode_insn(OP_STORE64, 1, 3, 0, 16),
            // Pass stack pointer to helper function
            encode_insn(OP_MOV, 4, 1, 0, 0),
            encode_insn(OP_CALL, 5, 4, 1, helper_pc), // r5 = val + (val + 100)
            // Test OP_STORE_IDX64 and OP_LOAD_IDX64 at index 6
            encode_insn(OP_LOAD_IMM, 6, 0, 0, 6),
            encode_insn(OP_STORE_IDX64, 1, 6, 5, 0),
            encode_insn(OP_LOAD_IDX64, 7, 1, 6, 0),
            // Test negative offset OP_LOAD64/OP_STORE64 by advancing ptr +24 and loading [ptr - 16] == slot 1
            encode_insn(OP_ADD_IMM, 8, 1, 0, 24),
            encode_insn(OP_LOAD64, 9, 8, 0, -16), // should equal val!
            // Large alloca (> 4096 bytes -> 5000 bytes, aligned to 5008 bytes) + high virtual reg r255
            encode_insn(OP_ALLOCA, 250, 0, 0, 5000),
            encode_insn(OP_LOAD_IMM, 251, 0, 0, 600), // slot 600 = byte 4800
            encode_insn(OP_STORE_IDX64, 250, 251, 9, 0),
            encode_insn(OP_LOAD_IDX64, 255, 250, 251, 0),
            // Combine: r2 (must be 0) + r7 (2*val+100) + r255 (val) = 3*val + 100
            encode_insn(OP_ADD, 255, 255, 7, 0),
            encode_insn(OP_ADD, 255, 255, 2, 0),
            encode_insn(OP_RET, 255, 0, 0, 0),
        ];

        let prog = make_program(vec![("read_pair", 1, 4, helper_insns), ("mem_test", 1, 256, mem_insns)]);
        let jit = Arm64Backend::compile_cpu_reference(&prog).unwrap().into_jit().unwrap();

        for v in [0i64, 7, -42, 123456] {
            let expected = vm::execute(&prog, "mem_test", &[v]).unwrap();
            let got = jit.call("mem_test", &[v]).unwrap();
            assert_eq!(got, expected, "mem_test({}) mismatch", v);
            assert_eq!(got, 3 * v + 100);
        }
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn test_jit_jnz_ret_void_zero_arg_and_large_unaligned_mem_offsets() {
        // fn void_fn() -> 0 (via OP_RET_VOID, 0 params)
        let void_pc = 0i32;
        let void_insns = vec![encode_insn(OP_RET_VOID, 0, 0, 0, 0)];

        // fn jnz_loop(n) -> counts down with OP_JNZ jumping back to fn_pc (local_pc 0!)
        let jnz_insns = vec![
            // pc 0 (fn_pc!): r0 = r0 - 1
            encode_insn(OP_ADD_IMM, 0, 0, 0, -1),
            // pc 1: r1 = r1 + 10 (r1 starts at 0 from caller? Wait: init r1 outside or pass r1 as param)
            encode_insn(OP_ADD_IMM, 1, 1, 0, 10),
            // pc 2: if r0 != 0 goto pc 0 (skips prologue!)
            encode_insn(OP_JNZ, 0, 0, 0, -2),
            // pc 3: call void_fn() -> r2 = 0
            encode_insn(OP_CALL, 2, 0, 0, void_pc),
            // pc 4: r1 = r1 + r2
            encode_insn(OP_ADD, 1, 1, 2, 0),
            // pc 5: return r1
            encode_insn(OP_RET, 1, 0, 0, 0),
        ];

        // fn large_offset_mem(x) -> allocates 40000B, writes & reads at offset 36000 (>32760 slow path)
        // and unaligned offset +4 (slow path)
        let large_mem_insns = vec![
            encode_insn(OP_ALLOCA, 1, 0, 0, 40000),
            encode_insn(OP_STORE64, 1, 0, 0, 36000),
            encode_insn(OP_LOAD64, 2, 1, 0, 36000),
            encode_insn(OP_ADD_IMM, 3, 0, 0, 77),
            encode_insn(OP_STORE64, 1, 3, 0, 4),
            encode_insn(OP_LOAD64, 4, 1, 0, 4),
            encode_insn(OP_ADD, 5, 2, 4, 0),
            encode_insn(OP_RET, 5, 0, 0, 0),
        ];

        let prog = make_program(vec![
            ("void_fn", 0, 1, void_insns),
            ("jnz_loop", 2, 4, jnz_insns),
            ("large_offset_mem", 1, 6, large_mem_insns),
        ]);
        let bin = Arm64Backend::compile_cpu_reference(&prog).unwrap();
        assert!(!bin.disassemble_hex().is_empty());
        let jit = bin.into_jit().unwrap();

        assert_eq!(jit.call("void_fn", &[]).unwrap(), 0);
        assert_eq!(jit.call("jnz_loop", &[5, 0]).unwrap(), vm::execute(&prog, "jnz_loop", &[5, 0]).unwrap());
        assert_eq!(jit.call("jnz_loop", &[5, 0]).unwrap(), 50);

        let expected_mem = vm::execute(&prog, "large_offset_mem", &[123]).unwrap();
        assert_eq!(jit.call("large_offset_mem", &[123]).unwrap(), expected_mem);
        assert_eq!(expected_mem, 323);

        // Arity & unknown function error paths
        assert!(jit.call("void_fn", &[1]).is_err());
        assert!(jit.call("nonexistent", &[]).is_err());
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn test_jit_m3_opcodes_extern_load8_store8_rodata_and_io_capture() {
        let mut prog = make_program(vec![(
            "m3_all",
            1,
            16,
            vec![
                // Print rodata greeting via OP_RODATA_ADDR + BUILTIN_WRITE_STR
                encode_insn(OP_RODATA_ADDR, 1, 0, 0, 0),
                encode_insn(OP_LOAD_IMM, 2, 0, 0, 6),
                encode_insn(OP_EXTERN_CALL, 3, 1, 2, BUILTIN_WRITE_STR), // "hello:"
                encode_insn(OP_EXTERN_CALL, 3, 0, 1, BUILTIN_WRITE_I64), // arg0
                encode_insn(OP_EXTERN_CALL, 3, 0, 0, BUILTIN_WRITE_NL),
                // Stack buffer byte load/store (fast + slow + zero-extend 0xFE)
                encode_insn(OP_ALLOCA, 4, 0, 0, 5000),
                encode_insn(OP_LOAD_IMM, 5, 0, 0, 0x1FE), // truncated to 0xFE = 254 on STORE8
                encode_insn(OP_STORE8, 4, 5, 0, 7),       // fast path
                encode_insn(OP_LOAD8, 6, 4, 0, 7),        // must zero-extend to 254 (not -2!)
                encode_insn(OP_STORE8, 4, 5, 0, 4500),    // slow path >= 4096
                encode_insn(OP_ADD_IMM, 7, 4, 0, 4510),
                encode_insn(OP_LOAD8, 8, 7, 0, -10), // slow path negative -> 254
                // Heap alloc + realloc + dealloc
                encode_insn(OP_LOAD_IMM, 9, 0, 0, 32),
                encode_insn(OP_EXTERN_CALL, 10, 9, 1, BUILTIN_ALLOC),
                encode_insn(OP_STORE8, 10, 6, 0, 3),
                encode_insn(OP_MOV, 11, 10, 0, 0),
                encode_insn(OP_LOAD_IMM, 12, 0, 0, 32),
                encode_insn(OP_LOAD_IMM, 13, 0, 0, 96),
                encode_insn(OP_EXTERN_CALL, 10, 11, 3, BUILTIN_REALLOC),
                encode_insn(OP_LOAD8, 14, 10, 0, 3),  // preserved 254
                encode_insn(OP_LOAD8, 15, 10, 0, 80), // zero-initialized 0
                encode_insn(OP_EXTERN_CALL, 3, 10, 1, BUILTIN_DEALLOC),
                // Read rodata byte at offset 5 (':' = 58)
                encode_insn(OP_LOAD8, 11, 1, 0, 5),
                // Sum = 254 + 254 + 254 + 0 + 58 = 820
                encode_insn(OP_ADD, 6, 6, 8, 0),
                encode_insn(OP_ADD, 6, 6, 14, 0),
                encode_insn(OP_ADD, 6, 6, 15, 0),
                encode_insn(OP_ADD, 6, 6, 11, 0),
                encode_insn(OP_EXTERN_CALL, 3, 6, 1, BUILTIN_PRINT_I64),
                encode_insn(OP_RET, 6, 0, 0, 0),
            ],
        )]);
        prog.rodata = b"hello:".to_vec();

        let (vm_ret, vm_io) = vm::execute_with_io(&prog, "m3_all", &[-99]).unwrap();
        let bin = Arm64Backend::compile_cpu_reference(&prog).unwrap();
        let jit = Arm64Jit::from_binary(&bin).unwrap();
        let (jit_ret, jit_io) = jit.call_with_io("m3_all", &[-99]).unwrap();

        assert_eq!(vm_ret, 820);
        assert_eq!(jit_ret, vm_ret);
        assert_eq!(vm_io, "hello:-99\n820\n");
        assert_eq!(jit_io, vm_io);
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn test_jit_m5_leaf12_shrink_wrap_cmp_jz_bounds_and_hi32_zero() {
        // 1. 12-reg LEAF_FAST function using r0..r11 (x0..x7, x12..x15), OP_LOAD_HI32(0),
        //    OP_LOAD_HI32(nonzero), OP_BOUNDS_CHK (imm<4096, imm>=4096, reg), and all 6 OP_CMP_JZ conds.
        let leaf12_insns = vec![
            encode_insn(OP_LOAD_IMM, 8, 0, 0, -1), // r8 = 0xFFFF_FFFF_FFFF_FFFF
            encode_insn(OP_LOAD_HI32, 8, 0, 0, 0), // r8 = 0x0000_0000_FFFF_FFFF (1-insn MOV Wd,Wd)
            encode_insn(OP_LOAD_IMM, 9, 0, 0, 0x1234_5678u32 as i32),
            encode_insn(OP_LOAD_HI32, 9, 0, 0, 0x0000_0001), // r9 = 0x0000_0001_1234_5678
            encode_insn(OP_ADD_IMM, 10, 0, 0, 100),          // r10 = a + 100
            encode_insn(OP_ADD_IMM, 11, 1, 0, 200),          // r11 = b + 200
            encode_insn(OP_BOUNDS_CHK, 0, 0, 1, 64),         // a <u 64 (imm < 4096)
            encode_insn(OP_BOUNDS_CHK, 0, 0, 1, 10000),      // a <u 10000 (imm >= 4096)
            encode_insn(OP_BOUNDS_CHK, 0, 10, 0, 0),         // a <u r10 (reg len)
            // Exercise CMP_JZ imm8 & reg across conditions: accumulate bitmask in r2
            encode_insn(OP_LOAD_IMM, 2, 0, 0, 0),
            encode_insn(OP_CMP_JZ, 0, 5, CMP_COND_EQ | CMP_FLAG_IMM8, 2),
            encode_insn(OP_ADD_IMM, 2, 2, 0, 1),
            encode_insn(OP_CMP_JZ, 0, 5, CMP_COND_NE | CMP_FLAG_IMM8, 2),
            encode_insn(OP_ADD_IMM, 2, 2, 0, 2),
            encode_insn(OP_CMP_JZ, 0, 1, CMP_COND_LT, 2),
            encode_insn(OP_ADD_IMM, 2, 2, 0, 4),
            encode_insn(OP_CMP_JZ, 0, 1, CMP_COND_LE, 2),
            encode_insn(OP_ADD_IMM, 2, 2, 0, 8),
            encode_insn(OP_CMP_JZ, 0, 1, CMP_COND_GT, 2),
            encode_insn(OP_ADD_IMM, 2, 2, 0, 16),
            encode_insn(OP_CMP_JZ, 0, 1, CMP_COND_GE, 2),
            encode_insn(OP_ADD_IMM, 2, 2, 0, 32),
            // Combine r8, r9, r10, r11, r2 so all 12 regs are live & checked
            encode_insn(OP_ADD, 3, 10, 11, 0),
            encode_insn(OP_ADD, 3, 3, 2, 0),
            encode_insn(OP_BIT_XOR, 3, 3, 8, 0),
            encode_insn(OP_BIT_XOR, 3, 3, 9, 0),
            encode_insn(OP_RET, 3, 0, 0, 0),
        ];

        // 2. Shrink-wrapped recursive function (fib): must set A64_FN_SHRINK_WRAP + A64_FN_NO_ALLOCA
        let shrink_pc = leaf12_insns.len() as i32;
        let shrink_fib = vec![
            encode_insn(OP_CMP_JZ, 0, 2, CMP_COND_LT | CMP_FLAG_IMM8, 2),
            encode_insn(OP_RET, 0, 0, 0, 0),
            encode_insn(OP_ADD_IMM, 2, 0, 0, -1),
            encode_insn(OP_CALL, 1, 2, 1, shrink_pc),
            encode_insn(OP_ADD_IMM, 3, 0, 0, -2),
            encode_insn(OP_CALL, 2, 3, 1, shrink_pc),
            encode_insn(OP_ADD, 1, 1, 2, 0),
            encode_insn(OP_RET, 1, 0, 0, 0),
        ];

        // 3. Spilled non-leaf function (>8 regs) exercising OP_LOAD_HI32(0), OP_BOUNDS_CHK, OP_CMP_JZ on spilled regs
        let spilled_caller = vec![
            encode_insn(OP_LOAD_IMM, 10, 0, 0, -1),
            encode_insn(OP_LOAD_HI32, 10, 0, 0, 0), // spilled r10 = 0xFFFF_FFFF
            encode_insn(OP_MOV, 11, 0, 0, 0),
            encode_insn(OP_BOUNDS_CHK, 11, 0, 1, 100), // spilled idx <u 100
            encode_insn(OP_CMP_JZ, 11, 10, CMP_COND_LT, 2), // spilled vs spilled
            encode_insn(OP_ADD_IMM, 12, 11, 0, 1),
            encode_insn(OP_CALL, 13, 12, 1, shrink_pc), // fib(x + 1)
            encode_insn(OP_BIT_XOR, 13, 13, 10, 0),
            encode_insn(OP_RET, 13, 0, 0, 0),
        ];

        let prog = make_program(vec![
            ("leaf12", 2, 12, leaf12_insns),
            ("shrink_fib", 1, 4, shrink_fib),
            ("spilled_caller", 1, 14, spilled_caller),
        ]);
        let metas = build_fn_metas(&prog).unwrap();
        assert_ne!(metas[0].max_regs & A64_FN_LEAF_FAST, 0, "leaf12 must use LEAF_FAST");
        assert_ne!(metas[1].max_regs & A64_FN_SHRINK_WRAP, 0, "shrink_fib must use SHRINK_WRAP");
        assert_ne!(metas[1].max_regs & A64_FN_NO_ALLOCA, 0, "shrink_fib must use NO_ALLOCA");
        assert_eq!(metas[2].max_regs & A64_FN_LEAF_FAST, 0, "spilled_caller must NOT use LEAF_FAST");

        let bin = Arm64Backend::compile_cpu_reference(&prog).unwrap();
        let jit = bin.into_jit().unwrap();

        for &(a, b) in &[(0, 5), (5, 5), (5, 3), (12, 20), (63, 0)] {
            assert_eq!(
                jit.call("leaf12", &[a, b]).unwrap(),
                vm::execute(&prog, "leaf12", &[a, b]).unwrap(),
                "leaf12 mismatch at ({}, {})",
                a,
                b
            );
        }
        for n in [0, 1, 2, 6, 12] {
            assert_eq!(jit.call("shrink_fib", &[n]).unwrap(), vm::execute(&prog, "shrink_fib", &[n]).unwrap());
            assert_eq!(jit.call("spilled_caller", &[n]).unwrap(), vm::execute(&prog, "spilled_caller", &[n]).unwrap());
        }
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn test_jit_m6_unsigned_and_f64_opcodes_and_nan_semantics() {
        let u64_ops = vec![
            encode_insn(OP_UDIV, 2, 0, 1, 0),
            encode_insn(OP_UMOD, 3, 0, 1, 0),
            encode_insn(OP_LOAD_IMM, 4, 0, 0, 1),
            encode_insn(OP_LSHR, 5, 0, 4, 0),
            encode_insn(OP_ULT, 6, 0, 1, 0),
            encode_insn(OP_ULE, 7, 0, 1, 0),
            encode_insn(OP_UGT, 8, 0, 1, 0),
            encode_insn(OP_UGE, 9, 0, 1, 0),
            encode_insn(OP_LOAD_IMM, 10, 0, 0, 0),
            encode_insn(OP_CMP_JZ, 0, 1, CMP_COND_GT | CMP_FLAG_UNSIGNED, 2),
            encode_insn(OP_ADD_IMM, 10, 10, 0, 100),
            encode_insn(OP_ADD, 2, 2, 3, 0),
            encode_insn(OP_BIT_XOR, 2, 2, 5, 0),
            encode_insn(OP_ADD, 2, 2, 6, 0),
            encode_insn(OP_ADD, 2, 2, 7, 0),
            encode_insn(OP_ADD, 2, 2, 8, 0),
            encode_insn(OP_ADD, 2, 2, 9, 0),
            encode_insn(OP_ADD, 2, 2, 10, 0),
            encode_insn(OP_RET, 2, 0, 0, 0),
        ];

        let f64_ops = vec![
            encode_insn(OP_FADD, 2, 0, 1, 0),
            encode_insn(OP_FSUB, 3, 0, 1, 0),
            encode_insn(OP_FMUL, 4, 2, 3, 0),
            encode_insn(OP_FABS, 4, 4, 0, 0),
            encode_insn(OP_FSQRT, 5, 4, 0, 0),
            encode_insn(OP_FNEG, 6, 5, 0, 0),
            encode_insn(OP_FDIV, 7, 6, 1, 0),
            encode_insn(OP_F64_TO_I64, 8, 7, 0, 0),
            encode_insn(OP_I64_TO_F64, 9, 8, 0, 0),
            encode_insn(OP_F64_TO_U64, 10, 5, 0, 0),
            encode_insn(OP_U64_TO_F64, 11, 10, 0, 0),
            encode_insn(OP_FADD, 2, 9, 11, 0),
            encode_insn(OP_RET, 2, 0, 0, 0),
        ];

        let f64_cmp_mask = vec![
            encode_insn(OP_FEQ, 2, 0, 1, 0),
            encode_insn(OP_FNE, 3, 0, 1, 0),
            encode_insn(OP_FLT, 4, 0, 1, 0),
            encode_insn(OP_FLE, 5, 0, 1, 0),
            encode_insn(OP_FGT, 6, 0, 1, 0),
            encode_insn(OP_FGE, 7, 0, 1, 0),
            encode_insn(OP_LOAD_IMM, 8, 0, 0, 1),
            encode_insn(OP_SHL, 3, 3, 8, 0),
            encode_insn(OP_LOAD_IMM, 8, 0, 0, 2),
            encode_insn(OP_SHL, 4, 4, 8, 0),
            encode_insn(OP_LOAD_IMM, 8, 0, 0, 3),
            encode_insn(OP_SHL, 5, 5, 8, 0),
            encode_insn(OP_LOAD_IMM, 8, 0, 0, 4),
            encode_insn(OP_SHL, 6, 6, 8, 0),
            encode_insn(OP_LOAD_IMM, 8, 0, 0, 5),
            encode_insn(OP_SHL, 7, 7, 8, 0),
            encode_insn(OP_BIT_OR, 2, 2, 3, 0),
            encode_insn(OP_BIT_OR, 2, 2, 4, 0),
            encode_insn(OP_BIT_OR, 2, 2, 5, 0),
            encode_insn(OP_BIT_OR, 2, 2, 6, 0),
            encode_insn(OP_BIT_OR, 2, 2, 7, 0),
            encode_insn(OP_RET, 2, 0, 0, 0),
        ];

        let print_u64 = vec![
            encode_insn(OP_EXTERN_CALL, 1, 0, 1, BUILTIN_WRITE_U64),
            encode_insn(OP_EXTERN_CALL, 1, 0, 0, BUILTIN_WRITE_NL),
            encode_insn(OP_RET_VOID, 0, 0, 0, 0),
        ];

        let prog = make_program(vec![
            ("u64_ops", 2, 11, u64_ops),
            ("f64_ops", 2, 12, f64_ops),
            ("f64_cmp_mask", 2, 9, f64_cmp_mask),
            ("print_u64", 1, 2, print_u64),
        ]);
        let opt_prog = crate::opt::optimize_cpu_reference(&prog);
        let bin = Arm64Backend::compile_cpu_reference(&opt_prog).unwrap();
        let jit = bin.into_jit().unwrap();

        for &(a, b) in &[
            (u64::MAX as i64, 10i64),
            (0x8000_0000_0000_0000u64 as i64, 3i64),
            (5i64, u64::MAX as i64),
            (42i64, 42i64),
        ] {
            assert_eq!(
                jit.call("u64_ops", &[a, b]).unwrap(),
                vm::execute(&prog, "u64_ops", &[a, b]).unwrap(),
                "u64_ops mismatch at ({:#x}, {:#x})",
                a,
                b
            );
        }

        for &(a, b) in &[(5.0f64, 3.0f64), (-7.25, 2.5), (100.0, 0.5)] {
            let ab = a.to_bits() as i64;
            let bb = b.to_bits() as i64;
            assert_eq!(
                jit.call("f64_ops", &[ab, bb]).unwrap(),
                vm::execute(&prog, "f64_ops", &[ab, bb]).unwrap(),
                "f64_ops mismatch at ({}, {})",
                a,
                b
            );
        }

        let cases: &[(f64, f64, i64)] = &[
            (1.0, 2.0, 0b001110),
            (2.0, 2.0, 0b101001),
            (3.0, 2.0, 0b110010),
            (-0.0, 0.0, 0b101001),
            (f64::NAN, 1.0, 0b000010),
            (f64::NAN, f64::NAN, 0b000010),
            (1.0, f64::NAN, 0b000010),
            (f64::INFINITY, 1.0, 0b110010),
        ];
        for &(a, b, expected) in cases {
            let ab = a.to_bits() as i64;
            let bb = b.to_bits() as i64;
            assert_eq!(vm::execute(&prog, "f64_cmp_mask", &[ab, bb]).unwrap(), expected);
            assert_eq!(jit.call("f64_cmp_mask", &[ab, bb]).unwrap(), expected, "f64_cmp_mask({a}, {b})");
        }

        let (_, vm_io) = vm::execute_with_io(&prog, "print_u64", &[u64::MAX as i64]).unwrap();
        let (_, jit_io) = jit.call_with_io("print_u64", &[u64::MAX as i64]).unwrap();
        assert_eq!(vm_io, "18446744073709551615\n");
        assert_eq!(jit_io, "18446744073709551615\n");
    }

    #[test]
    fn test_jit_m8_imm_shift_mask_ror_and_idx8() {
        let prog = make_program(vec![
            (
                "imm_bitops",
                1,
                8,
                vec![
                    encode_insn(OP_SHL_IMM, 1, 0, 0, 7),
                    encode_insn(OP_SHR_IMM, 2, 0, 0, 5),
                    encode_insn(OP_LSHR_IMM, 3, 0, 0, 5),
                    encode_insn(OP_AND_MASK, 4, 0, 0, 8),
                    encode_insn(OP_AND_MASK, 5, 0, 0, 31),
                    encode_insn(OP_AND_MASK, 6, 0, 0, 32),
                    encode_insn(OP_ROR_IMM, 7, 0, 0, 13), // 64-bit ror
                    encode_insn(OP_ROR_IMM, 0, 0, 1, 11), // 32-bit ror (zero-extended)
                    encode_insn(OP_BIT_XOR, 0, 0, 1, 0),
                    encode_insn(OP_BIT_XOR, 0, 0, 2, 0),
                    encode_insn(OP_BIT_XOR, 0, 0, 3, 0),
                    encode_insn(OP_BIT_XOR, 0, 0, 4, 0),
                    encode_insn(OP_BIT_XOR, 0, 0, 5, 0),
                    encode_insn(OP_BIT_XOR, 0, 0, 6, 0),
                    encode_insn(OP_BIT_XOR, 0, 0, 7, 0),
                    encode_insn(OP_RET, 0, 0, 0, 0),
                ],
            ),
            (
                "idx8_mem",
                2,
                8,
                vec![
                    encode_insn(OP_ALLOCA, 2, 0, 0, 16),
                    encode_insn(OP_LOAD_IMM, 3, 0, 0, 3),
                    encode_insn(OP_STORE_IDX8, 2, 3, 0, 0), // buf[3] = arg0 as u8
                    encode_insn(OP_LOAD_IMM, 4, 0, 0, 5),
                    encode_insn(OP_STORE_IDX8, 2, 4, 1, 0), // buf[5] = arg1 as u8
                    encode_insn(OP_LOAD_IDX8, 5, 2, 3, 0),  // r5 = buf[3]
                    encode_insn(OP_STORE_IDX8, 2, 3, 0, 1), // buf[3] = 0 (WZR fast path!)
                    encode_insn(OP_LOAD_IDX8, 6, 2, 3, 0),  // r6 = 0
                    encode_insn(OP_LOAD_IDX8, 7, 2, 4, 0),  // r7 = buf[5]
                    encode_insn(OP_SHL_IMM, 5, 5, 0, 16),
                    encode_insn(OP_SHL_IMM, 6, 6, 0, 8),
                    encode_insn(OP_BIT_OR, 0, 5, 6, 0),
                    encode_insn(OP_BIT_OR, 0, 0, 7, 0),
                    encode_insn(OP_RET, 0, 0, 0, 0),
                ],
            ),
        ]);
        let bin = Arm64Backend::compile_cpu_reference(&prog).unwrap();
        let jit = bin.into_jit().unwrap();
        for &x in &[0i64, 1, -1, 0x1234_5678_9ABC_DEF0u64 as i64, 0xFEDC_BA98_7654_3210u64 as i64, i64::MIN, i64::MAX] {
            assert_eq!(
                jit.call("imm_bitops", &[x]).unwrap(),
                vm::execute(&prog, "imm_bitops", &[x]).unwrap(),
                "imm_bitops({:#x})",
                x
            );
        }
        assert_eq!(
            jit.call("idx8_mem", &[0xAB, 0xCD]).unwrap(),
            vm::execute(&prog, "idx8_mem", &[0xAB, 0xCD]).unwrap()
        );
        assert_eq!(jit.call("idx8_mem", &[0xAB, 0xCD]).unwrap(), 0xAB00CD);
    }

    #[test]
    fn test_jit_m8_leaf20_and_scratch4_liveness_allocation() {
        // 1. leaf20_no_spill: 16 virtual regs, no calls, no alloca -> A64_FN_LEAF_20 (0 spills!)
        let mut leaf20_insns = Vec::new();
        for r in 2u8..16u8 {
            leaf20_insns.push(encode_insn(OP_ADD_IMM, r, r - 1, 0, r as i32));
        }
        for r in 2u8..16u8 {
            leaf20_insns.push(encode_insn(OP_ADD, 0, 0, r, 0));
        }
        leaf20_insns.push(encode_insn(OP_RET, 0, 0, 0, 0));

        // 2. leaf20_spilled_alloca: 24 virtual regs + OP_ALLOCA -> A64_FN_LEAF_20 with r20..r23 spilled
        let mut leaf20_sp = vec![encode_insn(OP_ALLOCA, 2, 0, 0, 32)];
        for r in 3u8..24u8 {
            leaf20_sp.push(encode_insn(OP_ADD_IMM, r, r - 1, 0, 1));
        }
        leaf20_sp.push(encode_insn(OP_STORE64, 2, 23, 0, 0));
        leaf20_sp.push(encode_insn(OP_LOAD64, 22, 2, 0, 0));
        leaf20_sp.push(encode_insn(OP_SUB, 0, 22, 2, 0));
        leaf20_sp.push(encode_insn(OP_RET, 0, 0, 0, 0));

        // 3. scratch4_rec: r0, r1 live across call; r2, r3 NOT live across call -> A64_FN_SCRATCH4 with C=2!
        let rec_pc = (leaf20_insns.len() + leaf20_sp.len()) as i32;
        let scratch4_rec = vec![
            encode_insn(OP_CMP_JZ, 0, 2, CMP_COND_LT | CMP_FLAG_IMM8, 2),
            encode_insn(OP_RET, 0, 0, 0, 0),
            encode_insn(OP_LOAD_IMM, 1, 0, 0, 0),
            encode_insn(OP_ADD_IMM, 3, 0, 0, -1),
            encode_insn(OP_CALL, 2, 3, 1, rec_pc),
            encode_insn(OP_ADD_IMM, 0, 0, 0, -2),
            encode_insn(OP_ADD, 1, 1, 2, 0),
            encode_insn(OP_CMP_JZ, 0, 2, CMP_COND_LT | CMP_FLAG_IMM8, -4),
            encode_insn(OP_ADD, 1, 0, 1, 0),
            encode_insn(OP_RET, 1, 0, 0, 0),
        ];

        let prog = make_program(vec![
            ("leaf20_no_spill", 2, 16, leaf20_insns),
            ("leaf20_spilled_alloca", 1, 24, leaf20_sp),
            ("scratch4_rec", 1, 4, scratch4_rec),
        ]);
        let metas = build_fn_metas(&prog).unwrap();
        assert_ne!(metas[0].max_regs & A64_FN_LEAF_20, 0, "16-reg leaf must use LEAF_20");
        assert_ne!(metas[1].max_regs & A64_FN_LEAF_20, 0, "24-reg alloca leaf must use LEAF_20");
        assert_ne!(metas[2].max_regs & A64_FN_SCRATCH4, 0, "fib-style recursive fn must use SCRATCH4");
        assert_ne!(metas[2].max_regs & A64_FN_SHRINK_WRAP, 0, "fib-style recursive fn must keep SHRINK_WRAP");
        assert_eq!(
            (metas[2].max_regs >> A64_FN_CALLEE_HW_SHIFT) & 0xF,
            2,
            "exact liveness must place only r0,r1 in callee-saved x20..x21 (C=2)"
        );

        let jit = Arm64Backend::compile_cpu_reference(&prog).unwrap().into_jit().unwrap();
        assert_eq!(
            jit.call("leaf20_no_spill", &[10, 5]).unwrap(),
            vm::execute(&prog, "leaf20_no_spill", &[10, 5]).unwrap()
        );
        assert_eq!(jit.call("leaf20_spilled_alloca", &[7]).unwrap(), 21);
        for n in [0, 1, 2, 5, 12, 18] {
            assert_eq!(
                jit.call("scratch4_rec", &[n]).unwrap(),
                vm::execute(&prog, "scratch4_rec", &[n]).unwrap(),
                "scratch4_rec({})",
                n
            );
        }
    }

    #[test]
    fn test_jit_m10_fneg_fabs_fcmp_jz_nan_cbz_and_small_alloca() {
        let fneg_fn = vec![encode_insn(OP_FNEG, 1, 0, 0, 0), encode_insn(OP_RET, 1, 0, 0, 0)];
        let fabs_fn = vec![encode_insn(OP_FABS, 1, 0, 0, 0), encode_insn(OP_RET, 1, 0, 0, 0)];

        let mut fcmp_fns: Vec<(&str, u32, u32, Vec<u64>)> =
            vec![("fneg_fn", 1, 2, fneg_fn), ("fabs_fn", 1, 2, fabs_fn)];
        let cases: [(&str, u8); 12] = [
            ("feq_jz", CMP_COND_EQ | CMP_FLAG_FLOAT),
            ("fne_jz", CMP_COND_NE | CMP_FLAG_FLOAT),
            ("flt_jz", CMP_COND_LT | CMP_FLAG_FLOAT),
            ("fle_jz", CMP_COND_LE | CMP_FLAG_FLOAT),
            ("fgt_jz", CMP_COND_GT | CMP_FLAG_FLOAT),
            ("fge_jz", CMP_COND_GE | CMP_FLAG_FLOAT),
            ("feq_jnz", CMP_COND_EQ | CMP_FLAG_FLOAT | CMP_FLAG_JNZ),
            ("fne_jnz", CMP_COND_NE | CMP_FLAG_FLOAT | CMP_FLAG_JNZ),
            ("flt_jnz", CMP_COND_LT | CMP_FLAG_FLOAT | CMP_FLAG_JNZ),
            ("fle_jnz", CMP_COND_LE | CMP_FLAG_FLOAT | CMP_FLAG_JNZ),
            ("fgt_jnz", CMP_COND_GT | CMP_FLAG_FLOAT | CMP_FLAG_JNZ),
            ("fge_jnz", CMP_COND_GE | CMP_FLAG_FLOAT | CMP_FLAG_JNZ),
        ];
        for (name, flags) in cases {
            fcmp_fns.push((
                name,
                2,
                3,
                vec![
                    encode_insn(OP_CMP_JZ, 0, 1, flags, 3),
                    encode_insn(OP_LOAD_IMM, 2, 0, 0, 1),
                    encode_insn(OP_RET, 2, 0, 0, 0),
                    encode_insn(OP_LOAD_IMM, 2, 0, 0, 100),
                    encode_insn(OP_RET, 2, 0, 0, 0),
                ],
            ));
        }

        fcmp_fns.push((
            "cbz_and_small_alloca",
            1,
            6,
            vec![
                encode_insn(OP_ALLOCA, 1, 0, 0, 16),
                encode_insn(OP_ALLOCA, 2, 0, 0, 32),
                encode_insn(OP_LOAD64, 3, 1, 0, 8),
                encode_insn(OP_LOAD64, 4, 2, 0, 24),
                encode_insn(OP_ADD, 5, 3, 4, 0),
                encode_insn(OP_CMP_JZ, 0, 0, CMP_COND_EQ | CMP_FLAG_IMM8, 3),
                encode_insn(OP_ADD_IMM, 5, 5, 0, 77),
                encode_insn(OP_RET, 5, 0, 0, 0),
                encode_insn(OP_CMP_JZ, 0, 0, CMP_COND_NE | CMP_FLAG_IMM8, 3),
                encode_insn(OP_ADD_IMM, 5, 5, 0, 99),
                encode_insn(OP_RET, 5, 0, 0, 0),
                encode_insn(OP_RET, 5, 0, 0, 0),
            ],
        ));

        let prog = make_program(fcmp_fns);
        let jit = Arm64Backend::compile_cpu_reference(&prog).unwrap().into_jit().unwrap();

        for x in [0.0f64, -0.0, 3.25, -7.5, f64::INFINITY, f64::NEG_INFINITY, f64::NAN, -f64::NAN] {
            let bits = x.to_bits() as i64;
            assert_eq!(jit.call("fneg_fn", &[bits]).unwrap(), (-x).to_bits() as i64);
            assert_eq!(jit.call("fabs_fn", &[bits]).unwrap(), x.abs().to_bits() as i64);
        }

        let pairs = [
            (1.0f64, 2.0f64),
            (2.0, 2.0),
            (3.0, 2.0),
            (-0.0, 0.0),
            (f64::NAN, 1.0),
            (1.0, f64::NAN),
            (f64::NAN, f64::NAN),
        ];
        for (name, _) in cases {
            for (l, r) in pairs {
                let lb = l.to_bits() as i64;
                let rb = r.to_bits() as i64;
                assert_eq!(
                    jit.call(name, &[lb, rb]).unwrap(),
                    vm::execute(&prog, name, &[lb, rb]).unwrap(),
                    "float CMP_JZ mismatch on {}({}, {})",
                    name,
                    l,
                    r
                );
            }
        }

        assert_eq!(jit.call("cbz_and_small_alloca", &[0]).unwrap(), 77);
        assert_eq!(jit.call("cbz_and_small_alloca", &[5]).unwrap(), 99);
        assert_eq!(jit.call("cbz_and_small_alloca", &[-1]).unwrap(), 99);
    }

    #[test]
    fn test_jit_m13_fp_dreg_promotion_and_scratch_x0() {
        // 1. Leaf FP loop with pure-FP virtual regs (r2, r3, r4, r5, r6) promoted directly to hardware `d`-regs!
        // Computes sum_{k=1..=n} sqrt((k as f64) * 2.5 + 0.5) stored/loaded through stack slot.
        let fp_loop = vec![
            encode_insn(OP_ALLOCA, 1, 0, 0, 16),           // r1 = stack slot (int)
            encode_insn(OP_LOAD_IMM, 2, 0, 0, 0),          // r2 = 0.0 (pure FP -> d-reg!)
            encode_insn(OP_STORE64, 1, 2, 0, 0),           // [r1 + 0] = 0.0 (STR d, [x])
            encode_insn(OP_LOAD_IMM, 7, 0, 0, 1),          // r7 = k = 1 (int)
            encode_insn(OP_CMP_JZ, 7, 0, CMP_COND_LE, 14), // if !(k <= n) -> 18
            encode_insn(OP_I64_TO_F64, 3, 7, 0, 0),        // r3 = k as f64 (pure FP -> d-reg!)
            encode_insn(OP_LOAD_IMM, 8, 0, 0, 5),          // r8 = 5 (int)
            encode_insn(OP_I64_TO_F64, 4, 8, 0, 0),        // r4 = 5.0 (pure FP -> d-reg!)
            encode_insn(OP_LOAD_IMM, 9, 0, 0, 2),          // r9 = 2 (int)
            encode_insn(OP_I64_TO_F64, 5, 9, 0, 0),        // r5 = 2.0 (pure FP -> d-reg!)
            encode_insn(OP_FDIV, 4, 4, 5, 0),              // r4 = 2.5
            encode_insn(OP_FMUL, 3, 3, 4, 0),              // r3 = k * 2.5
            encode_insn(OP_FNEG, 6, 3, 0, 0),              // r6 = -(k * 2.5)
            encode_insn(OP_FABS, 6, 6, 0, 0),              // r6 = |-(k * 2.5)|
            encode_insn(OP_FSQRT, 3, 6, 0, 0),             // r3 = sqrt(...)
            encode_insn(OP_LOAD64, 2, 1, 0, 0),            // r2 = [r1 + 0] (LDR d, [x])
            encode_insn(OP_FADD, 2, 2, 3, 0),              // r2 += r3
            encode_insn(OP_STORE64, 1, 2, 0, 0),           // [r1 + 0] = r2
            encode_insn(OP_ADD_IMM, 7, 7, 0, 1),           // k += 1
            encode_insn(OP_JMP, 0, 0, 0, -15),             // -> 4
            encode_insn(OP_LOAD64, 2, 1, 0, 0),            // 20: load final sum
            encode_insn(OP_RET, 2, 0, 0, 0),               // 21: return f64 bits
        ];
        // Fix branch target of CMP_JZ at pc=4 -> pc=20 (+16):
        let mut fp_loop = fp_loop;
        fp_loop[4] = encode_insn(OP_CMP_JZ, 7, 0, CMP_COND_LE, 16);

        // 2. Single-arg recursive function exercising A64_FN_SCRATCH_X0 + zero-MOV CALL!
        let sum_down = vec![
            encode_insn(OP_CMP_JZ, 0, 1, CMP_COND_LT | CMP_FLAG_IMM8, 2),
            encode_insn(OP_RET, 0, 0, 0, 0),
            encode_insn(OP_ADD_IMM, 1, 0, 0, -1),
            encode_insn(OP_CALL, 1, 1, 1, 22), // self-call at pc=22 (`base=r1, dst=r1` -> x0!)
            encode_insn(OP_ADD, 1, 0, 1, 0),
            encode_insn(OP_RET, 1, 0, 0, 0),
        ];

        let prog = make_program(vec![("fp_loop", 1, 10, fp_loop), ("sum_down", 1, 2, sum_down)]);
        let metas = build_fn_metas(&prog).unwrap();
        let fp_mask = metas[0].param_count >> 9;
        assert_ne!(fp_mask & (1 << 2), 0, "r2 must be promoted to hardware FP d-reg");
        assert_ne!(fp_mask & (1 << 3), 0, "r3 must be promoted to hardware FP d-reg");
        assert_ne!(fp_mask & (1 << 4), 0, "r4 must be promoted to hardware FP d-reg");
        assert_ne!(fp_mask & (1 << 5), 0, "r5 must be promoted to hardware FP d-reg");
        assert_ne!(fp_mask & (1 << 6), 0, "r6 must be promoted to hardware FP d-reg");
        assert_eq!(fp_mask & (1 << 7), 0, "integer loop counter r7 must NOT be in fp_mask");
        assert_ne!(metas[1].max_regs & A64_FN_SCRATCH_X0, 0, "sum_down must enable A64_FN_SCRATCH_X0");

        let jit = Arm64Backend::compile_cpu_reference(&prog).unwrap().into_jit().unwrap();
        for n in [0, 1, 5, 25] {
            assert_eq!(
                jit.call("fp_loop", &[n]).unwrap(),
                vm::execute(&prog, "fp_loop", &[n]).unwrap(),
                "fp_loop({}) mismatch",
                n
            );
        }
        for n in [0, 1, 10, 50] {
            assert_eq!(
                jit.call("sum_down", &[n]).unwrap(),
                vm::execute(&prog, "sum_down", &[n]).unwrap(),
                "sum_down({}) mismatch",
                n
            );
        }
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn test_jit_m16_madd_msub_fmadd_leaf15_leaf23_and_nonleaf_fp() {
        // 1. 15-register zero-prologue LEAF_FAST using r0..r14 (x0..x8, x12..x17) + OP_MADD / OP_MSUB!
        let leaf15 = vec![
            encode_insn(OP_ADD_IMM, 8, 0, 0, 1),  // r8  -> x8
            encode_insn(OP_ADD_IMM, 9, 1, 0, 2),  // r9  -> x12
            encode_insn(OP_ADD_IMM, 10, 2, 0, 3), // r10 -> x13
            encode_insn(OP_MADD, 11, 8, 9, 10),   // r11 -> x14 = r8 * r9 + r10
            encode_insn(OP_MSUB, 12, 0, 1, 11),   // r12 -> x15 = r11 - r0 * r1
            encode_insn(OP_ADD, 13, 11, 12, 0),   // r13 -> x16
            encode_insn(OP_MADD, 14, 13, 2, 8),   // r14 -> x17 = r13 * r2 + r8
            encode_insn(OP_RET, 14, 0, 0, 0),
        ];

        // 2. 23-register zero-spill LEAF_23 (r0..r22 -> x0..x8, x12..x17, x20..x27)!
        let mut leaf23 = Vec::new();
        for r in 2..22u8 {
            leaf23.push(encode_insn(OP_ADD_IMM, r, r - 1, 0, r as i32));
        }
        leaf23.push(encode_insn(OP_MADD, 22, 15, 20, 21));
        leaf23.push(encode_insn(OP_ADD, 22, 22, 8, 0));
        leaf23.push(encode_insn(OP_ADD, 22, 22, 14, 0));
        leaf23.push(encode_insn(OP_RET, 22, 0, 0, 0));

        // 3. Exact IEEE-754 single-rounding FMADD test (leaf + spilled non-leaf):
        //    For x = 1.0 + 2^-52, y = 1.0 + 2^-52, z = -(1.0 + 2^-51):
        //    separate x*y + z == 0.0, whereas IEEE-754 x.mul_add(y, z) == 2^-104 != 0.0!
        let fmadd_leaf = vec![
            encode_insn(OP_FMADD, 3, 0, 1, 2), // r3 -> d-reg!
            encode_insn(OP_RET, 3, 0, 0, 0),
        ];

        // 4. Non-leaf SCRATCH7 (callee_hw=1, scratch r1..r7 -> x12..x17, x8) + non-leaf FP d-reg promotion!
        let id2 = vec![encode_insn(OP_ADD, 2, 0, 1, 0), encode_insn(OP_RET, 2, 0, 0, 0)];
        let id2_pc = (leaf15.len() + leaf23.len() + fmadd_leaf.len()) as u32;
        let nonleaf_scratch7_fp = vec![
            // r0 is live across call (callee_hw = 1 -> x20); r1..r7 are scratch (x12..x17, x8)!
            // r9, r10, r11, r12 are pure FP above callee_hw -> promoted to hardware d-regs!
            encode_insn(OP_ALLOCA, 1, 0, 0, 16), // r1 = stack slot (used before call? no, after!)
            encode_insn(OP_MOV, 2, 0, 0, 0),     // arg0
            encode_insn(OP_ADD_IMM, 3, 0, 0, 5), // arg1
            encode_insn(OP_CALL, 4, 2, 2, id2_pc as i32), // r4 = id2(r0, r0+5) = 2*r0+5 (max_call_argc=2 -> NO SCRATCH_X0 -> exercises x8!)
            encode_insn(OP_ADD_IMM, 5, 4, 0, 1),          // r5 -> x16
            encode_insn(OP_ADD_IMM, 6, 5, 0, 2),          // r6 -> x17
            encode_insn(OP_ADD_IMM, 7, 6, 0, 3),          // r7 -> x8!
            encode_insn(OP_I64_TO_F64, 9, 0, 0, 0),       // r9  -> promoted d-reg! (r0 as f64)
            encode_insn(OP_I64_TO_F64, 10, 4, 0, 0),      // r10 -> promoted d-reg!
            encode_insn(OP_I64_TO_F64, 11, 7, 0, 0),      // r11 -> promoted d-reg!
            encode_insn(OP_FMADD, 12, 9, 10, 11),         // r12 -> promoted d-reg! (r9 * r10 + r11)
            encode_insn(OP_ALLOCA, 8, 0, 0, 16),          // stack slot (spilled int reg!)
            encode_insn(OP_STORE64, 8, 12, 0, 0),         // STR d-reg -> [spilled x]
            encode_insn(OP_LOAD64, 12, 8, 0, 0),          // LDR d-reg <- [spilled x]
            encode_insn(OP_F64_TO_I64, 6, 12, 0, 0),
            encode_insn(OP_RET, 6, 0, 0, 0),
        ];

        let prog = make_program(vec![
            ("leaf15", 3, 15, leaf15),
            ("leaf23", 2, 23, leaf23),
            ("fmadd_leaf", 3, 4, fmadd_leaf),
            ("id2", 2, 3, id2),
            ("nonleaf_scratch7_fp", 1, 13, nonleaf_scratch7_fp),
        ]);
        let metas = build_fn_metas(&prog).unwrap();
        assert_ne!(metas[0].max_regs & A64_FN_LEAF_FAST, 0, "15-reg leaf must use LEAF_FAST");
        assert_ne!(metas[1].max_regs & A64_FN_LEAF_20, 0, "23-reg leaf must use LEAF_23");
        assert_ne!(metas[4].max_regs & A64_FN_SCRATCH4, 0, "nonleaf must use SCRATCH7");
        assert_eq!(metas[4].max_regs & A64_FN_SCRATCH_X0, 0, "2-arg call must not set SCRATCH_X0");
        let nl_fp_mask = metas[4].param_count >> 9;
        assert_ne!(nl_fp_mask & (1 << 9), 0, "nonleaf r9 must be promoted to hardware d-reg");
        assert_ne!(nl_fp_mask & (1 << 12), 0, "nonleaf r12 (above spill_base!) must be promoted to hardware d-reg");

        let jit = Arm64Backend::compile_cpu_reference(&prog).unwrap().into_jit().unwrap();
        for (a, b, c) in [(3, 7, 11), (-5, 19, -2), (1000, -333, 42)] {
            assert_eq!(jit.call("leaf15", &[a, b, c]).unwrap(), vm::execute(&prog, "leaf15", &[a, b, c]).unwrap());
            assert_eq!(jit.call("leaf23", &[a, b]).unwrap(), vm::execute(&prog, "leaf23", &[a, b]).unwrap());
        }
        // Single-rounding FMA proof!
        let eps = f64::EPSILON; // 2^-52
        let x = 1.0 + eps;
        let z = -(1.0 + 2.0 * eps);
        let expected_fma = x.mul_add(x, z);
        assert_ne!(expected_fma, 0.0, "IEEE-754 FMA must preserve 2^-104 residual");
        assert_eq!(x * x + z, 0.0, "non-fused mul+add rounds residual away to 0.0");
        let got_bits = jit.call("fmadd_leaf", &[x.to_bits() as i64, x.to_bits() as i64, z.to_bits() as i64]).unwrap();
        assert_eq!(
            got_bits,
            expected_fma.to_bits() as i64,
            "ARM64 FMADD must produce exact single-rounding IEEE-754 bits"
        );
        assert_eq!(
            got_bits,
            vm::execute(&prog, "fmadd_leaf", &[x.to_bits() as i64, x.to_bits() as i64, z.to_bits() as i64]).unwrap()
        );

        for n in [-7, 0, 4, 21] {
            let exp = vm::execute(&prog, "nonleaf_scratch7_fp", &[n]).unwrap();
            assert_eq!(jit.call("nonleaf_scratch7_fp", &[n]).unwrap(), exp, "nonleaf_scratch7_fp({n})");
        }
    }

    #[test]
    fn test_jit_m18_select_csel_and_fcsel() {
        // 1. Integer CSEL (including operand aliasing dst == cond!)
        let int_sel = vec![
            encode_insn(OP_LT, 3, 0, 1, 0),     // r3 = (a < b)
            encode_insn(OP_SELECT, 3, 0, 1, 3), // r3 = if r3 != 0 { a } else { b } (dst == cond!)
            encode_insn(OP_SELECT, 4, 3, 2, 0), // r4 = if a != 0 { r3 } else { c }
            encode_insn(OP_RET, 4, 0, 0, 0),
        ];
        // 2. Pure-FP FCSEL keeping promoted hardware d-regs!
        let fp_sel = vec![
            encode_insn(OP_I64_TO_F64, 3, 0, 0, 0), // r3 -> d-reg!
            encode_insn(OP_I64_TO_F64, 4, 1, 0, 0), // r4 -> d-reg!
            encode_insn(OP_FLT, 5, 3, 4, 0),        // r5 (int) = (r3 < r4)
            encode_insn(OP_SELECT, 6, 3, 4, 5),     // r6 -> d-reg via FCSEL!
            encode_insn(OP_FADD, 6, 6, 3, 0),
            encode_insn(OP_F64_TO_I64, 7, 6, 0, 0),
            encode_insn(OP_RET, 7, 0, 0, 0),
        ];
        let prog = make_program(vec![("int_sel", 3, 5, int_sel), ("fp_sel", 2, 8, fp_sel)]);
        let metas = build_fn_metas(&prog).unwrap();
        let fp_mask = metas[1].param_count >> 9;
        assert_ne!(fp_mask & (1 << 3), 0, "r3 must stay promoted d-reg across OP_SELECT");
        assert_ne!(fp_mask & (1 << 4), 0, "r4 must stay promoted d-reg across OP_SELECT");
        assert_ne!(fp_mask & (1 << 6), 0, "r6 (OP_SELECT dst) must stay promoted d-reg (FCSEL!)");
        assert_eq!(fp_mask & (1 << 5), 0, "r5 (OP_SELECT cond) must stay integer GPR");

        let jit = Arm64Backend::compile_cpu_reference(&prog).unwrap().into_jit().unwrap();
        for (a, b, c) in [(0, 10, 99), (5, 10, 99), (20, 10, 99), (-7, -20, 42)] {
            assert_eq!(jit.call("int_sel", &[a, b, c]).unwrap(), vm::execute(&prog, "int_sel", &[a, b, c]).unwrap());
            assert_eq!(jit.call("fp_sel", &[a, b]).unwrap(), vm::execute(&prog, "fp_sel", &[a, b]).unwrap());
        }
    }

    #[test]
    fn test_jit_m20_hw_bit_intrinsics_clz_ctz_bswap_popcnt() {
        // Test 64-bit & 32-bit CLZ, CTZ, BSWAP, POPCNT + verify SIMD POPCNT preserves promoted FP d-regs!
        let f_clz64 = vec![encode_insn(OP_CLZ, 1, 0, 0, 0), encode_insn(OP_RET, 1, 0, 0, 0)];
        let f_clz32 = vec![encode_insn(OP_CLZ, 1, 0, 1, 0), encode_insn(OP_RET, 1, 0, 0, 0)];
        let f_ctz64 = vec![encode_insn(OP_CTZ, 1, 0, 0, 0), encode_insn(OP_RET, 1, 0, 0, 0)];
        let f_ctz32 = vec![encode_insn(OP_CTZ, 1, 0, 1, 0), encode_insn(OP_RET, 1, 0, 0, 0)];
        let f_rev64 = vec![encode_insn(OP_BSWAP, 1, 0, 0, 0), encode_insn(OP_RET, 1, 0, 0, 0)];
        let f_rev32 = vec![encode_insn(OP_BSWAP, 1, 0, 1, 0), encode_insn(OP_RET, 1, 0, 0, 0)];
        let f_pop64 = vec![encode_insn(OP_POPCNT, 1, 0, 0, 0), encode_insn(OP_RET, 1, 0, 0, 0)];
        let f_pop32 = vec![encode_insn(OP_POPCNT, 1, 0, 1, 0), encode_insn(OP_RET, 1, 0, 0, 0)];
        // Promoted FP d-reg alive across OP_POPCNT (d0 scratch must NEVER clobber d2..d7!)
        let f_pop_fp = vec![
            encode_insn(OP_I64_TO_F64, 2, 1, 0, 0), // r2 -> promoted FP d2!
            encode_insn(OP_POPCNT, 3, 0, 0, 0),
            encode_insn(OP_POPCNT, 4, 0, 1, 0),
            encode_insn(OP_ADD, 3, 3, 4, 0),
            encode_insn(OP_FADD, 2, 2, 2, 0),
            encode_insn(OP_F64_TO_I64, 5, 2, 0, 0),
            encode_insn(OP_ADD, 5, 5, 3, 0),
            encode_insn(OP_RET, 5, 0, 0, 0),
        ];
        let prog = make_program(vec![
            ("clz64", 1, 2, f_clz64),
            ("clz32", 1, 2, f_clz32),
            ("ctz64", 1, 2, f_ctz64),
            ("ctz32", 1, 2, f_ctz32),
            ("rev64", 1, 2, f_rev64),
            ("rev32", 1, 2, f_rev32),
            ("pop64", 1, 2, f_pop64),
            ("pop32", 1, 2, f_pop32),
            ("pop_fp", 2, 6, f_pop_fp),
        ]);
        let metas = build_fn_metas(&prog).unwrap();
        assert_ne!((metas[8].param_count >> 9) & (1 << 2), 0, "r2 must stay promoted FP d-reg across OP_POPCNT");
        let jit = Arm64Backend::compile_cpu_reference(&prog).unwrap().into_jit().unwrap();
        for &v in &[
            0i64,
            1,
            -1,
            i64::MIN,
            i64::MAX,
            0x0000_0000_8000_0000u64 as i64,
            0x0000_0000_FFFF_FFFFu64 as i64,
            0x0123_4567_89AB_CDEFu64 as i64,
            0xDEAD_BEEF_0000_0000u64 as i64,
        ] {
            for name in ["clz64", "clz32", "ctz64", "ctz32", "rev64", "rev32", "pop64", "pop32"] {
                let exp = vm::execute(&prog, name, &[v]).unwrap();
                assert_eq!(jit.call(name, &[v]).unwrap(), exp, "{}({:#x})", name, v as u64);
            }
            let exp_fp = vm::execute(&prog, "pop_fp", &[v, 42]).unwrap();
            assert_eq!(jit.call("pop_fp", &[v, 42]).unwrap(), exp_fp, "pop_fp({:#x})", v as u64);
        }
    }

    #[test]
    fn test_jit_m21_cmp_select_int_imm_and_fp_nan() {
        let pack = |lhs: u8, rhs: u8, fl: u8| -> i32 { (lhs as i32) | ((rhs as i32) << 8) | ((fl as i32) << 16) };
        // 1. Integer reg + imm8 + imm_sh12 + unsigned OP_CMP_SELECT
        let int_cs = vec![
            encode_insn(OP_CMP_SELECT, 4, 2, 3, pack(0, 1, CMP_COND_LT)),
            encode_insn(OP_CMP_SELECT, 5, 4, 2, pack(0, 10, CMP_COND_GE | CMP_FLAG_IMM8)),
            encode_insn(
                OP_CMP_SELECT,
                6,
                5,
                3,
                pack(1, 1, CMP_COND_LT | CMP_FLAG_UNSIGNED | CMP_FLAG_IMM8 | CMP_FLAG_IMM_SH12),
            ),
            encode_insn(OP_RET, 6, 0, 0, 0),
        ];
        // 2. Float NaN-exact OP_CMP_SELECT keeping promoted hardware d-regs (FCMP + FCSEL!)
        let mk_fp_cs = |cc: u8| {
            vec![
                encode_insn(OP_FADD, 4, 0, 0, 0), // r4 = a + a (marks r0, r4 as FP d-regs)
                encode_insn(OP_FADD, 5, 1, 1, 0), // r5 = b + b (marks r1, r5 as FP d-regs)
                encode_insn(OP_CMP_SELECT, 6, 4, 5, pack(0, 1, cc | CMP_FLAG_FLOAT)),
                encode_insn(OP_FADD, 6, 6, 0, 0),
                encode_insn(OP_RET, 6, 0, 0, 0),
            ]
        };
        let prog = make_program(vec![
            ("int_cs", 4, 7, int_cs),
            ("fp_eq", 2, 7, mk_fp_cs(CMP_COND_EQ)),
            ("fp_ne", 2, 7, mk_fp_cs(CMP_COND_NE)),
            ("fp_lt", 2, 7, mk_fp_cs(CMP_COND_LT)),
            ("fp_le", 2, 7, mk_fp_cs(CMP_COND_LE)),
            ("fp_gt", 2, 7, mk_fp_cs(CMP_COND_GT)),
            ("fp_ge", 2, 7, mk_fp_cs(CMP_COND_GE)),
        ]);
        let metas = build_fn_metas(&prog).unwrap();
        assert_ne!((metas[1].param_count >> 9) & (1 << 6), 0, "fp OP_CMP_SELECT dst must stay promoted FP d-reg");
        let jit = Arm64Backend::compile_cpu_reference(&prog).unwrap().into_jit().unwrap();
        for &(a, b, c, d) in &[(-5i64, 3, 100, 200), (12, 3, 100, 200), (12, 5000, 100, 200), (0, -1, 77, 88)] {
            let exp = vm::execute(&prog, "int_cs", &[a, b, c, d]).unwrap();
            assert_eq!(jit.call("int_cs", &[a, b, c, d]).unwrap(), exp);
        }
        let vals = [0.0f64, -0.0, 1.5, -2.5, f64::INFINITY, f64::NEG_INFINITY, f64::NAN];
        for &x in &vals {
            for &y in &vals {
                let xb = x.to_bits() as i64;
                let yb = y.to_bits() as i64;
                for name in ["fp_eq", "fp_ne", "fp_lt", "fp_le", "fp_gt", "fp_ge"] {
                    let exp = vm::execute(&prog, name, &[xb, yb]).unwrap();
                    let got = jit.call(name, &[xb, yb]).unwrap();
                    assert_eq!(got as u64, exp as u64, "{}({}, {})", name, x, y);
                }
            }
        }
    }
}
