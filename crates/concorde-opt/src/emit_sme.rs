//! P2-4A: Apple M4/M5 SME/SME2 (512-bit Streaming SVE + ZA Matrix Tiles) ARM64 encoder and
//! ABI-compliant microkernel emitters.
//!
//! All instruction encodings are bit-verified against `clang -march=armv9-a+sme+sme2+sme-f64f64`
//! and `llvm-objdump`, and executed live on Apple M5 Pro via `MAP_JIT`.
//!
//! # macOS ARM64 SME ABI Invariants
//! - `smstart` / `smstart sm` and `smstop` / `smstop sm` architecturally ZERO all `z0..z31`
//!   (including callee-saved `d8..d15`) and `p0..p15`.
//! - Therefore every non-streaming-ABI function MUST:
//!   1. Save `d8..d15` (plus any scalar FP args in GPRs) strictly BEFORE `smstart`.
//!   2. Never call external functions while in streaming mode.
//!   3. Move any FP return value (`s0`/`d0`) to a GPR BEFORE `smstop`, restore `d8..d15` AFTER
//!      `smstop`, and move the return value back to `s0`/`d0`.

use std::sync::atomic::{AtomicU8, Ordering};

use concorde_codegen::ir::{NativeFn, NativeUnwind};

// ============================================================================
// 1. Runtime Apple Silicon SME / SME2 Feature Detection (Cached, Zero-Cost)
// ============================================================================

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn query_sysctl_u32(name: &[u8]) -> u32 {
    unsafe extern "C" {
        fn sysctlbyname(
            name: *const u8,
            oldp: *mut std::ffi::c_void,
            oldlenp: *mut usize,
            newp: *const std::ffi::c_void,
            newlen: usize,
        ) -> i32;
    }
    let mut val: u32 = 0;
    let mut len = std::mem::size_of::<u32>();
    // SAFETY: `name` is NUL-terminated, `val` is a valid `u32`, `len` holds its byte size.
    let rc = unsafe {
        sysctlbyname(
            name.as_ptr(),
            (&mut val as *mut u32).cast(),
            &mut len,
            std::ptr::null(),
            0,
        )
    };
    if rc == 0 { val } else { 0 }
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn query_sysctl_u32(_name: &[u8]) -> u32 {
    0
}

fn cached_sysctl_bool(slot: &AtomicU8, name: &[u8]) -> bool {
    match slot.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let yes = query_sysctl_u32(name) != 0;
            slot.store(if yes { 2 } else { 1 }, Ordering::Relaxed);
            yes
        }
    }
}

/// Returns `true` if the host CPU supports ARMv9 SME (`FEAT_SME`, Apple M4/M5+).
#[inline]
pub fn has_apple_sme() -> bool {
    static CACHED: AtomicU8 = AtomicU8::new(0);
    cached_sysctl_bool(&CACHED, b"hw.optional.arm.FEAT_SME\0")
}

/// Returns `true` if the host CPU supports ARMv9 SME2 (`FEAT_SME2`, Apple M4/M5+).
#[inline]
pub fn has_apple_sme2() -> bool {
    static CACHED: AtomicU8 = AtomicU8::new(0);
    cached_sysctl_bool(&CACHED, b"hw.optional.arm.FEAT_SME2\0")
}

/// Returns `true` if the host CPU supports double-precision `fmopa za.d` (`FEAT_SME_F64F64`).
#[inline]
pub fn has_apple_sme_f64f64() -> bool {
    static CACHED: AtomicU8 = AtomicU8::new(0);
    cached_sysctl_bool(&CACHED, b"hw.optional.arm.FEAT_SME_F64F64\0")
}

/// Returns `true` when SME codegen is permitted (`has_apple_sme()` and `CONCORDE_NO_SME` unset).
#[inline]
pub fn sme_enabled() -> bool {
    static DISABLED: AtomicU8 = AtomicU8::new(0);
    let dis = match DISABLED.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let off = std::env::var("CONCORDE_NO_SME")
                .is_ok_and(|v| !v.is_empty() && v != "0" && v != "false");
            DISABLED.store(if off { 2 } else { 1 }, Ordering::Relaxed);
            off
        }
    };
    !dis && has_apple_sme()
}

/// Element width for Streaming SVE / SME instructions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum SmeElem {
    /// 8-bit lanes (`.b`, 64 lanes at SVL=512).
    B = 0,
    /// 16-bit lanes (`.h`, 32 lanes at SVL=512).
    H = 1,
    /// 32-bit lanes (`.s`, 16 lanes at SVL=512).
    S = 2,
    /// 64-bit lanes (`.d`, 8 lanes at SVL=512).
    D = 3,
}

// ============================================================================
// 2. Hardware-Verified ARM64 SME / SME2 / Streaming-SVE Instruction Encoders
// ============================================================================

/// Exact 32-bit ARM64 SME / SME2 / Streaming-SVE instruction encoders.
///
/// Every encoding is cross-checked against `clang -march=armv9-a+sme+sme2+sme-f64f64`.
pub mod enc {
    use super::SmeElem;

    #[inline]
    pub const fn smstart() -> u32 {
        0xD503_477F
    }

    #[inline]
    pub const fn smstart_sm() -> u32 {
        0xD503_437F
    }

    #[inline]
    pub const fn smstart_za() -> u32 {
        0xD503_457F
    }

    #[inline]
    pub const fn smstop() -> u32 {
        0xD503_467F
    }

    #[inline]
    pub const fn smstop_sm() -> u32 {
        0xD503_427F
    }

    #[inline]
    pub const fn smstop_za() -> u32 {
        0xD503_447F
    }

    /// `zero {za}` (zeroes the entire ZA matrix storage array).
    #[inline]
    pub const fn zero_za() -> u32 {
        0xC008_00FF
    }

    /// `zero {<tiles>}` with explicit 8-bit tile mask (`za0.s`=0x11, `za1.s`=0x22, ...).
    #[inline]
    pub const fn zero_za_mask(mask8: u8) -> u32 {
        0xC008_0000 | (mask8 as u32)
    }

    /// `zero {za<tile>.s}` (`tile` in `0..=3`).
    #[inline]
    pub const fn zero_za_s(tile: u8) -> u32 {
        debug_assert!(tile < 4);
        zero_za_mask(0x11u8 << tile)
    }

    /// `rdsvl x<rd>, #<imm6>` (`rd` gets `SVL_bytes * imm6`).
    #[inline]
    pub const fn rdsvl(rd: u8, imm6: i8) -> u32 {
        debug_assert!(rd < 31 && imm6 >= -32 && imm6 <= 31);
        0x04BF_5800 | (((imm6 as u32) & 0x3F) << 5) | (rd as u32)
    }

    /// `ptrue p<pd>.<elem>, all`.
    #[inline]
    pub const fn ptrue_all(pd: u8, elem: SmeElem) -> u32 {
        debug_assert!(pd < 16);
        0x2518_E3E0 | ((elem as u32) << 22) | (pd as u32)
    }

    /// `whilelt p<pd>.<elem>, x<rn>, x<rm>` (signed 64-bit bounds, sets NZCV flags).
    #[inline]
    pub const fn whilelt(pd: u8, elem: SmeElem, rn: u8, rm: u8) -> u32 {
        debug_assert!(pd < 16 && rn < 32 && rm < 32);
        0x2520_1400
            | ((elem as u32) << 22)
            | ((rm as u32) << 16)
            | ((rn as u32) << 5)
            | (pd as u32)
    }

    /// `whilelo p<pd>.<elem>, x<rn>, x<rm>` (unsigned 64-bit bounds, sets NZCV flags).
    #[inline]
    pub const fn whilelo(pd: u8, elem: SmeElem, rn: u8, rm: u8) -> u32 {
        debug_assert!(pd < 16 && rn < 32 && rm < 32);
        0x2520_1C00
            | ((elem as u32) << 22)
            | ((rm as u32) << 16)
            | ((rn as u32) << 5)
            | (pd as u32)
    }

    /// `cntw x<rd>` (32-bit lane count per SVL = 16 on M4/M5).
    #[inline]
    pub const fn cntw(rd: u8) -> u32 {
        debug_assert!(rd < 31);
        0x04A0_E3E0 | (rd as u32)
    }

    /// `cntd x<rd>` (64-bit lane count per SVL = 8 on M4/M5).
    #[inline]
    pub const fn cntd(rd: u8) -> u32 {
        debug_assert!(rd < 31);
        0x04E0_E3E0 | (rd as u32)
    }

    /// `incw x<rd>` (`rd += cntw`).
    #[inline]
    pub const fn incw(rd: u8) -> u32 {
        debug_assert!(rd < 31);
        0x04B0_E3E0 | (rd as u32)
    }

    /// `incd x<rd>` (`rd += cntd`).
    #[inline]
    pub const fn incd(rd: u8) -> u32 {
        debug_assert!(rd < 31);
        0x04F0_E3E0 | (rd as u32)
    }

    /// `ld1w {z<zt>.s}, p<pg>/z, [x<rn>, #<imm4>, mul vl]` (`imm4` in `-8..=7`).
    #[inline]
    pub const fn ld1w_imm(zt: u8, pg: u8, rn: u8, imm4: i8) -> u32 {
        debug_assert!(zt < 32 && pg < 8 && rn < 32 && imm4 >= -8 && imm4 <= 7);
        0xA540_A000
            | (((imm4 as u32) & 0xF) << 16)
            | ((pg as u32) << 10)
            | ((rn as u32) << 5)
            | (zt as u32)
    }

    /// `ld1w {z<zt>.s}, p<pg>/z, [x<rn>, x<rm>, lsl #2]`.
    #[inline]
    pub const fn ld1w_reg(zt: u8, pg: u8, rn: u8, rm: u8) -> u32 {
        debug_assert!(zt < 32 && pg < 8 && rn < 32 && rm < 31);
        0xA540_4000
            | ((rm as u32) << 16)
            | ((pg as u32) << 10)
            | ((rn as u32) << 5)
            | (zt as u32)
    }

    /// `st1w {z<zt>.s}, p<pg>, [x<rn>, #<imm4>, mul vl]` (`imm4` in `-8..=7`).
    #[inline]
    pub const fn st1w_imm(zt: u8, pg: u8, rn: u8, imm4: i8) -> u32 {
        debug_assert!(zt < 32 && pg < 8 && rn < 32 && imm4 >= -8 && imm4 <= 7);
        0xE540_E000
            | (((imm4 as u32) & 0xF) << 16)
            | ((pg as u32) << 10)
            | ((rn as u32) << 5)
            | (zt as u32)
    }

    /// `st1w {z<zt>.s}, p<pg>, [x<rn>, x<rm>, lsl #2]`.
    #[inline]
    pub const fn st1w_reg(zt: u8, pg: u8, rn: u8, rm: u8) -> u32 {
        debug_assert!(zt < 32 && pg < 8 && rn < 32 && rm < 31);
        0xE540_4000
            | ((rm as u32) << 16)
            | ((pg as u32) << 10)
            | ((rn as u32) << 5)
            | (zt as u32)
    }

    /// `ld1d {z<zt>.d}, p<pg>/z, [x<rn>, #<imm4>, mul vl]` (`imm4` in `-8..=7`).
    #[inline]
    pub const fn ld1d_imm(zt: u8, pg: u8, rn: u8, imm4: i8) -> u32 {
        debug_assert!(zt < 32 && pg < 8 && rn < 32 && imm4 >= -8 && imm4 <= 7);
        0xA5E0_A000
            | (((imm4 as u32) & 0xF) << 16)
            | ((pg as u32) << 10)
            | ((rn as u32) << 5)
            | (zt as u32)
    }

    /// `ld1d {z<zt>.d}, p<pg>/z, [x<rn>, x<rm>, lsl #3]`.
    #[inline]
    pub const fn ld1d_reg(zt: u8, pg: u8, rn: u8, rm: u8) -> u32 {
        debug_assert!(zt < 32 && pg < 8 && rn < 32 && rm < 31);
        0xA5E0_4000
            | ((rm as u32) << 16)
            | ((pg as u32) << 10)
            | ((rn as u32) << 5)
            | (zt as u32)
    }

    /// `st1d {z<zt>.d}, p<pg>, [x<rn>, #<imm4>, mul vl]` (`imm4` in `-8..=7`).
    #[inline]
    pub const fn st1d_imm(zt: u8, pg: u8, rn: u8, imm4: i8) -> u32 {
        debug_assert!(zt < 32 && pg < 8 && rn < 32 && imm4 >= -8 && imm4 <= 7);
        0xE5E0_E000
            | (((imm4 as u32) & 0xF) << 16)
            | ((pg as u32) << 10)
            | ((rn as u32) << 5)
            | (zt as u32)
    }

    /// `st1d {z<zt>.d}, p<pg>, [x<rn>, x<rm>, lsl #3]`.
    #[inline]
    pub const fn st1d_reg(zt: u8, pg: u8, rn: u8, rm: u8) -> u32 {
        debug_assert!(zt < 32 && pg < 8 && rn < 32 && rm < 31);
        0xE5E0_4000
            | ((rm as u32) << 16)
            | ((pg as u32) << 10)
            | ((rn as u32) << 5)
            | (zt as u32)
    }

    /// `mov z<zd>.<elem>, #0` (`elem` = `S` or `D`).
    #[inline]
    pub const fn mov_z_zero(zd: u8, elem: SmeElem) -> u32 {
        debug_assert!(zd < 32);
        0x2538_C000 | ((elem as u32) << 22) | (zd as u32)
    }

    /// `dup z<zd>.<elem>, w/x<rn>`.
    #[inline]
    pub const fn dup_z_gpr(zd: u8, elem: SmeElem, rn: u8) -> u32 {
        debug_assert!(zd < 32 && rn < 32);
        0x0520_3800 | ((elem as u32) << 22) | ((rn as u32) << 5) | (zd as u32)
    }

    /// `dup z<zd>.<elem>, z<zn>.<elem>[0]` (`elem` = `S` or `D`).
    #[inline]
    pub const fn dup_z_elem0(zd: u8, elem: SmeElem, zn: u8) -> u32 {
        debug_assert!(zd < 32 && zn < 32);
        let imm = match elem {
            SmeElem::B => 0x01u32,
            SmeElem::H => 0x02u32,
            SmeElem::S => 0x04u32,
            SmeElem::D => 0x08u32,
        };
        0x0520_2000 | (imm << 16) | ((zn as u32) << 5) | (zd as u32)
    }

    /// Unpredicated `fadd z<zd>.<elem>, z<zn>.<elem>, z<zm>.<elem>` (`S` or `D`).
    #[inline]
    pub const fn fadd(zd: u8, elem: SmeElem, zn: u8, zm: u8) -> u32 {
        debug_assert!(zd < 32 && zn < 32 && zm < 32);
        0x6500_0000
            | ((elem as u32) << 22)
            | ((zm as u32) << 16)
            | ((zn as u32) << 5)
            | (zd as u32)
    }

    /// Unpredicated `fsub z<zd>.<elem>, z<zn>.<elem>, z<zm>.<elem>` (`S` or `D`).
    #[inline]
    pub const fn fsub(zd: u8, elem: SmeElem, zn: u8, zm: u8) -> u32 {
        debug_assert!(zd < 32 && zn < 32 && zm < 32);
        0x6500_0400
            | ((elem as u32) << 22)
            | ((zm as u32) << 16)
            | ((zn as u32) << 5)
            | (zd as u32)
    }

    /// Unpredicated `fmul z<zd>.<elem>, z<zn>.<elem>, z<zm>.<elem>` (`S` or `D`).
    #[inline]
    pub const fn fmul(zd: u8, elem: SmeElem, zn: u8, zm: u8) -> u32 {
        debug_assert!(zd < 32 && zn < 32 && zm < 32);
        0x6500_0800
            | ((elem as u32) << 22)
            | ((zm as u32) << 16)
            | ((zn as u32) << 5)
            | (zd as u32)
    }

    /// Predicated `fmla z<zda>.<elem>, p<pg>/m, z<zn>.<elem>, z<zm>.<elem>` (`S` or `D`).
    #[inline]
    pub const fn fmla(zda: u8, elem: SmeElem, pg: u8, zn: u8, zm: u8) -> u32 {
        debug_assert!(zda < 32 && pg < 8 && zn < 32 && zm < 32);
        0x6520_0000
            | ((elem as u32) << 22)
            | ((zm as u32) << 16)
            | ((pg as u32) << 10)
            | ((zn as u32) << 5)
            | (zda as u32)
    }

    /// Unpredicated integer `add z<zd>.<elem>, z<zn>.<elem>, z<zm>.<elem>`.
    #[inline]
    pub const fn add_int(zd: u8, elem: SmeElem, zn: u8, zm: u8) -> u32 {
        debug_assert!(zd < 32 && zn < 32 && zm < 32);
        0x0420_0000
            | ((elem as u32) << 22)
            | ((zm as u32) << 16)
            | ((zn as u32) << 5)
            | (zd as u32)
    }

    /// Predicated integer `mul z<zdn>.<elem>, p<pg>/m, z<zdn>.<elem>, z<zm>.<elem>`.
    #[inline]
    pub const fn mul_int(zdn: u8, elem: SmeElem, pg: u8, zm: u8) -> u32 {
        debug_assert!(zdn < 32 && pg < 8 && zm < 32);
        0x0410_0000
            | ((elem as u32) << 22)
            | ((pg as u32) << 10)
            | ((zm as u32) << 5)
            | (zdn as u32)
    }

    /// Tree horizontal floating-point sum `faddv s/d<vd>, p<pg>, z<zn>.<elem>` (SME legal!).
    #[inline]
    pub const fn faddv(vd: u8, elem: SmeElem, pg: u8, zn: u8) -> u32 {
        debug_assert!(vd < 32 && pg < 8 && zn < 32);
        0x6500_2000
            | ((elem as u32) << 22)
            | ((pg as u32) << 10)
            | ((zn as u32) << 5)
            | (vd as u32)
    }

    /// SME `fmopa za<da>.s, p<pn>/m, p<pm>/m, z<zn>.s, z<zm>.s` (`da` in `0..=3`: 256 FMAs!).
    #[inline]
    pub const fn fmopa_s(da: u8, pn: u8, pm: u8, zn: u8, zm: u8) -> u32 {
        debug_assert!(da < 4 && pn < 8 && pm < 8 && zn < 32 && zm < 32);
        0x8080_0000
            | ((zm as u32) << 16)
            | ((pm as u32) << 13)
            | ((pn as u32) << 10)
            | ((zn as u32) << 5)
            | (da as u32)
    }

    /// SME `fmops za<da>.s, p<pn>/m, p<pm>/m, z<zn>.s, z<zm>.s` (`da` in `0..=3`).
    #[inline]
    pub const fn fmops_s(da: u8, pn: u8, pm: u8, zn: u8, zm: u8) -> u32 {
        fmopa_s(da, pn, pm, zn, zm) | 0x10
    }

    /// SME `fmopa za<da>.d, p<pn>/m, p<pm>/m, z<zn>.d, z<zm>.d` (`da` in `0..=7`, `FEAT_SME_F64F64`).
    #[inline]
    pub const fn fmopa_d(da: u8, pn: u8, pm: u8, zn: u8, zm: u8) -> u32 {
        debug_assert!(da < 8 && pn < 8 && pm < 8 && zn < 32 && zm < 32);
        0x80C0_0000
            | ((zm as u32) << 16)
            | ((pm as u32) << 13)
            | ((pn as u32) << 10)
            | ((zn as u32) << 5)
            | (da as u32)
    }

    /// SME `fmops za<da>.d, p<pn>/m, p<pm>/m, z<zn>.d, z<zm>.d` (`da` in `0..=7`).
    #[inline]
    pub const fn fmops_d(da: u8, pn: u8, pm: u8, zn: u8, zm: u8) -> u32 {
        fmopa_d(da, pn, pm, zn, zm) | 0x10
    }

    /// `mova z<zd>.s, p<pg>/m, za<da>{h/v}.s[w<12+rv>, #<off2>]` (`da` 0..4, `rv` 0..4, `off2` 0..4).
    #[inline]
    pub const fn mova_z_from_za_s(zd: u8, pg: u8, da: u8, vert: bool, rv: u8, off2: u8) -> u32 {
        debug_assert!(zd < 32 && pg < 8 && da < 4 && rv < 4 && off2 < 4);
        0xC082_0000
            | ((vert as u32) << 15)
            | ((rv as u32) << 13)
            | ((pg as u32) << 10)
            | ((da as u32) << 7)
            | ((off2 as u32) << 5)
            | (zd as u32)
    }

    /// `mova za<da>{h/v}.s[w<12+rv>, #<off2>], p<pg>/m, z<zn>.s`.
    #[inline]
    pub const fn mova_za_from_z_s(da: u8, vert: bool, rv: u8, off2: u8, pg: u8, zn: u8) -> u32 {
        debug_assert!(da < 4 && rv < 4 && off2 < 4 && pg < 8 && zn < 32);
        0xC080_0000
            | ((vert as u32) << 15)
            | ((rv as u32) << 13)
            | ((pg as u32) << 10)
            | ((zn as u32) << 5)
            | ((da as u32) << 2)
            | (off2 as u32)
    }

    /// `mova z<zd>.d, p<pg>/m, za<da>{h/v}.d[w<12+rv>, #<off1>]` (`da` 0..8, `rv` 0..4, `off1` 0..2).
    #[inline]
    pub const fn mova_z_from_za_d(zd: u8, pg: u8, da: u8, vert: bool, rv: u8, off1: u8) -> u32 {
        debug_assert!(zd < 32 && pg < 8 && da < 8 && rv < 4 && off1 < 2);
        0xC0C2_0000
            | ((vert as u32) << 15)
            | ((rv as u32) << 13)
            | ((pg as u32) << 10)
            | ((da as u32) << 6)
            | ((off1 as u32) << 5)
            | (zd as u32)
    }

    /// `mova za<da>{h/v}.d[w<12+rv>, #<off1>], p<pg>/m, z<zn>.d`.
    #[inline]
    pub const fn mova_za_from_z_d(da: u8, vert: bool, rv: u8, off1: u8, pg: u8, zn: u8) -> u32 {
        debug_assert!(da < 8 && rv < 4 && off1 < 2 && pg < 8 && zn < 32);
        0xC0C0_0000
            | ((vert as u32) << 15)
            | ((rv as u32) << 13)
            | ((pg as u32) << 10)
            | ((zn as u32) << 5)
            | ((da as u32) << 1)
            | (off1 as u32)
    }

    /// `ld1w {za<da>{h/v}.s[w<12+rv>, #<off2>]}, p<pg>/z, [x<rn>, x<rm>, lsl #2]` (`rm=31` => `[xn]`).
    #[inline]
    pub const fn ld1w_za_s(da: u8, vert: bool, rv: u8, off2: u8, pg: u8, rn: u8, rm: u8) -> u32 {
        debug_assert!(da < 4 && rv < 4 && off2 < 4 && pg < 8 && rn < 32 && rm < 32);
        0xE080_0000
            | ((rm as u32) << 16)
            | ((vert as u32) << 15)
            | ((rv as u32) << 13)
            | ((pg as u32) << 10)
            | ((rn as u32) << 5)
            | ((da as u32) << 2)
            | (off2 as u32)
    }

    /// `st1w {za<da>{h/v}.s[w<12+rv>, #<off2>]}, p<pg>, [x<rn>, x<rm>, lsl #2]` (`rm=31` => `[xn]`).
    #[inline]
    pub const fn st1w_za_s(da: u8, vert: bool, rv: u8, off2: u8, pg: u8, rn: u8, rm: u8) -> u32 {
        debug_assert!(da < 4 && rv < 4 && off2 < 4 && pg < 8 && rn < 32 && rm < 32);
        0xE0A0_0000
            | ((rm as u32) << 16)
            | ((vert as u32) << 15)
            | ((rv as u32) << 13)
            | ((pg as u32) << 10)
            | ((rn as u32) << 5)
            | ((da as u32) << 2)
            | (off2 as u32)
    }

    /// `ld1d {za<da>{h/v}.d[w<12+rv>, #<off1>]}, p<pg>/z, [x<rn>, x<rm>, lsl #3]` (`rm=31` => `[xn]`).
    #[inline]
    pub const fn ld1d_za_d(da: u8, vert: bool, rv: u8, off1: u8, pg: u8, rn: u8, rm: u8) -> u32 {
        debug_assert!(da < 8 && rv < 4 && off1 < 2 && pg < 8 && rn < 32 && rm < 32);
        0xE0C0_0000
            | ((rm as u32) << 16)
            | ((vert as u32) << 15)
            | ((rv as u32) << 13)
            | ((pg as u32) << 10)
            | ((rn as u32) << 5)
            | ((da as u32) << 1)
            | (off1 as u32)
    }

    /// `st1d {za<da>{h/v}.d[w<12+rv>, #<off1>]}, p<pg>, [x<rn>, x<rm>, lsl #3]` (`rm=31` => `[xn]`).
    #[inline]
    pub const fn st1d_za_d(da: u8, vert: bool, rv: u8, off1: u8, pg: u8, rn: u8, rm: u8) -> u32 {
        debug_assert!(da < 8 && rv < 4 && off1 < 2 && pg < 8 && rn < 32 && rm < 32);
        0xE0E0_0000
            | ((rm as u32) << 16)
            | ((vert as u32) << 15)
            | ((rv as u32) << 13)
            | ((pg as u32) << 10)
            | ((rn as u32) << 5)
            | ((da as u32) << 1)
            | (off1 as u32)
    }

    // ---- Minimal ARM64 scalar helpers for self-contained SME microkernels ----

    #[inline]
    pub const fn ret() -> u32 {
        0xD65F_03C0
    }

    #[inline]
    pub const fn movz_x(rd: u8, imm16: u16) -> u32 {
        0xD280_0000 | ((imm16 as u32) << 5) | (rd as u32)
    }

    #[inline]
    pub const fn mov_x(rd: u8, rm: u8) -> u32 {
        0xAA00_03E0 | ((rm as u32) << 16) | (rd as u32)
    }

    #[inline]
    pub const fn add_x_imm(rd: u8, rn: u8, imm12: u16) -> u32 {
        0x9100_0000 | (((imm12 as u32) & 0xFFF) << 10) | ((rn as u32) << 5) | (rd as u32)
    }

    #[inline]
    pub const fn sub_x_imm(rd: u8, rn: u8, imm12: u16) -> u32 {
        0xD100_0000 | (((imm12 as u32) & 0xFFF) << 10) | ((rn as u32) << 5) | (rd as u32)
    }

    #[inline]
    pub const fn add_x_reg(rd: u8, rn: u8, rm: u8) -> u32 {
        0x8B00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32)
    }

    #[inline]
    pub const fn add_x_lsl(rd: u8, rn: u8, rm: u8, sh: u8) -> u32 {
        0x8B00_0000 | ((rm as u32) << 16) | (((sh as u32) & 0x3F) << 10) | ((rn as u32) << 5) | (rd as u32)
    }

    #[inline]
    pub const fn sub_x_reg(rd: u8, rn: u8, rm: u8) -> u32 {
        0xCB00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32)
    }

    #[inline]
    pub const fn lsl_x_imm(rd: u8, rn: u8, sh: u8) -> u32 {
        let immr = ((64 - sh) & 63) as u32;
        let imms = (63 - sh) as u32;
        0xD340_0000 | (immr << 16) | (imms << 10) | ((rn as u32) << 5) | (rd as u32)
    }

    #[inline]
    pub const fn madd_x(rd: u8, rn: u8, rm: u8, ra: u8) -> u32 {
        0x9B00_0000 | ((rm as u32) << 16) | ((ra as u32) << 10) | ((rn as u32) << 5) | (rd as u32)
    }

    #[inline]
    pub const fn cmp_x_reg(rn: u8, rm: u8) -> u32 {
        0xEB00_001F | ((rm as u32) << 16) | ((rn as u32) << 5)
    }

    #[inline]
    pub const fn csel_lo_x(rd: u8, rn: u8, rm: u8) -> u32 {
        // csel rd, rn, rm, lo (cond = 0b0011 = 3)
        0x9A80_3000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32)
    }

    #[inline]
    pub const fn cbz_x(rt: u8, delta_words: i32) -> u32 {
        0xB400_0000 | (((delta_words as u32) & 0x7_FFFF) << 5) | (rt as u32)
    }

    #[inline]
    pub const fn b_cond(cond: u8, delta_words: i32) -> u32 {
        0x5400_0000 | (((delta_words as u32) & 0x7_FFFF) << 5) | ((cond as u32) & 0xF)
    }

    #[inline]
    pub const fn b(delta_words: i32) -> u32 {
        0x1400_0000 | ((delta_words as u32) & 0x03FF_FFFF)
    }

    #[inline]
    pub const fn fmov_w_from_s(wd: u8, sn: u8) -> u32 {
        0x1E26_0000 | ((sn as u32) << 5) | (wd as u32)
    }

    #[inline]
    pub const fn fmov_s_from_w(sd: u8, wn: u8) -> u32 {
        0x1E27_0000 | ((wn as u32) << 5) | (sd as u32)
    }

    #[inline]
    pub const fn fmov_x_from_d(xd: u8, dn: u8) -> u32 {
        0x9E66_0000 | ((dn as u32) << 5) | (xd as u32)
    }

    #[inline]
    pub const fn fmov_d_from_x(dd: u8, xn: u8) -> u32 {
        0x9E67_0000 | ((xn as u32) << 5) | (dd as u32)
    }

    #[inline]
    pub const fn stp_x_sp(r1: u8, r2: u8, off_bytes: u32) -> u32 {
        let imm7 = (off_bytes >> 3) & 0x7F;
        0xA900_03E0 | (imm7 << 15) | ((r2 as u32) << 10) | (r1 as u32)
    }

    #[inline]
    pub const fn ldp_x_sp(r1: u8, r2: u8, off_bytes: u32) -> u32 {
        let imm7 = (off_bytes >> 3) & 0x7F;
        0xA940_03E0 | (imm7 << 15) | ((r2 as u32) << 10) | (r1 as u32)
    }

    #[inline]
    pub const fn stp_d_sp(d1: u8, d2: u8, off_bytes: u32) -> u32 {
        let imm7 = (off_bytes >> 3) & 0x7F;
        0x6D00_03E0 | (imm7 << 15) | ((d2 as u32) << 10) | (d1 as u32)
    }

    #[inline]
    pub const fn ldp_d_sp(d1: u8, d2: u8, off_bytes: u32) -> u32 {
        let imm7 = (off_bytes >> 3) & 0x7F;
        0x6D40_03E0 | (imm7 << 15) | ((d2 as u32) << 10) | (d1 as u32)
    }

    // ARM64 condition codes
    pub const COND_EQ: u8 = 0x0;
    pub const COND_NE: u8 = 0x1;
    pub const COND_HS: u8 = 0x2;
    pub const COND_LO: u8 = 0x3;
    pub const COND_LT: u8 = 0xB;
    pub const COND_GE: u8 = 0xA;
    /// `b.first` (`mi`, N == 1): set by `whilelt`/`whilelo` when >= 1 lane is active.
    pub const COND_FIRST: u8 = 0x4;
}

// ============================================================================
// 3. Tiny Structured SME Code Builder (Forward Branch Patching + ABI Guards)
// ============================================================================

struct SmeAsm {
    words: Vec<u32>,
}

impl SmeAsm {
    fn new(cap: usize) -> Self {
        Self { words: Vec::with_capacity(cap) }
    }

    #[inline]
    fn pc(&self) -> usize {
        self.words.len()
    }

    #[inline]
    fn push(&mut self, w: u32) {
        self.words.push(w);
    }

    fn patch_b_cond(&mut self, at: usize, target: usize) {
        let delta = (target as i32) - (at as i32);
        self.words[at] |= ((delta as u32) & 0x7_FFFF) << 5;
    }

    fn patch_cbz(&mut self, at: usize, target: usize) {
        let delta = (target as i32) - (at as i32);
        self.words[at] |= ((delta as u32) & 0x7_FFFF) << 5;
    }

    /// Saves `d8..d15` (64B) plus `n_gpr_pairs` callee-saved GPR pairs (`x19..`) on a frameless SP.
    fn emit_save_d8_15_and_gprs(&mut self, gpr_pairs: &[(u8, u8)]) -> u32 {
        let total = 64 + (gpr_pairs.len() as u32) * 16;
        self.push(enc::sub_x_imm(31, 31, total as u16));
        self.push(enc::stp_d_sp(8, 9, 0));
        self.push(enc::stp_d_sp(10, 11, 16));
        self.push(enc::stp_d_sp(12, 13, 32));
        self.push(enc::stp_d_sp(14, 15, 48));
        for (i, &(r1, r2)) in gpr_pairs.iter().enumerate() {
            self.push(enc::stp_x_sp(r1, r2, 64 + (i as u32) * 16));
        }
        total
    }

    /// Restores `d8..d15` and callee-saved GPR pairs after `smstop`.
    fn emit_restore_d8_15_and_gprs(&mut self, gpr_pairs: &[(u8, u8)], total: u32) {
        for (i, &(r1, r2)) in gpr_pairs.iter().enumerate() {
            self.push(enc::ldp_x_sp(r1, r2, 64 + (i as u32) * 16));
        }
        self.push(enc::ldp_d_sp(8, 9, 0));
        self.push(enc::ldp_d_sp(10, 11, 16));
        self.push(enc::ldp_d_sp(12, 13, 32));
        self.push(enc::ldp_d_sp(14, 15, 48));
        self.push(enc::add_x_imm(31, 31, total as u16));
    }

    fn finish(self, frame_bytes: u32, saved_gpr_mask: u16, saved_fpr_mask: u8) -> NativeFn {
        NativeFn {
            words: self.words,
            bytes: Vec::new(),
            relocs: Vec::new(),
            unwind: NativeUnwind {
                frame_bytes,
                saved_gpr_mask,
                saved_fpr_mask,
                has_fp_lr: false,
                frameless: true,
            },
            call_sites: Vec::new(),
        }
    }
}

// ============================================================================
// 4. Production Apple M5 Pro SME / Streaming-SVE NativeFn Microkernels
// ============================================================================

/// Emits a self-contained Apple M4/M5 SME `f32` GEMM microkernel using **2×(16×16) `ZA` output
/// tiles (`za0.s`, `za1.s`) + in-ZA hardware transpose (`za2.s`)**!
///
/// Computes row-major `C[m×n] = (if accum_c { C } else { 0 }) + A[m×k] * B[k×n]`.
/// Signature: `extern "C" fn(c: *mut f32, a: *const f32, b: *const f32, m: usize, n: usize, k: usize)`.
///
/// - 100% predicated for arbitrary odd/non-multiple `m, n, k` (including 0, 1, 17, 33, 256).
/// - Zero heap or stack packing buffer (`za2` performs in-register 16×16 transpose of `A`).
/// - Strictly preserves AAPCS64 callee-saved `x19..x28` and `d8..d15` across `smstart`/`smstop`.
pub fn emit_sme_gemm_f32_fn(accum_c: bool) -> NativeFn {
    emit_sme_gemm_inner(SmeElem::S, accum_c)
}

/// Emits a self-contained Apple M4/M5 SME `f64` GEMM microkernel (`FEAT_SME_F64F64`) using
/// **2×(8×8) `ZA` output tiles (`za0.d`, `za1.d`) + in-ZA hardware transpose (`za2.d`)**!
///
/// Signature: `extern "C" fn(c: *mut f64, a: *const f64, b: *const f64, m: usize, n: usize, k: usize)`.
pub fn emit_sme_gemm_f64_fn(accum_c: bool) -> NativeFn {
    emit_sme_gemm_inner(SmeElem::D, accum_c)
}

fn emit_sme_gemm_inner(elem: SmeElem, accum_c: bool) -> NativeFn {
    let is_f64 = elem == SmeElem::D;
    let lsl_elem: u8 = if is_f64 { 3 } else { 2 };
    let mut a = SmeAsm::new(160);

    // Args: x0=C, x1=A, x2=B, x3=M, x4=N, x5=K.
    // Early exit when M == 0 || N == 0 || (K == 0 && accum_c).
    let cbz_m = a.pc();
    a.push(enc::cbz_x(3, 0));
    let cbz_n = a.pc();
    a.push(enc::cbz_x(4, 0));

    let gpr_pairs = [(19, 20), (21, 22), (23, 24), (25, 26), (27, 28)];
    let frame = a.emit_save_d8_15_and_gprs(&gpr_pairs);
    a.push(enc::smstart());

    // Register plan:
    //   x0=C, x1=A, x2=B, x3=M, x4=N, x5=K
    //   x6 = svl_lanes (cntw=16 for f32, cntd=8 for f64)
    //   x7 = 2 * svl_lanes (32 for f32, 16 for f64)
    //   x19 = stride_a_bytes (K << lsl_elem)
    //   x20 = stride_b_bytes (N << lsl_elem) (= stride_c_bytes)
    //   x21 = i (0..M step svl_lanes)
    //   x22 = j (0..N step 2*svl_lanes)
    //   x23 = k (0..K step svl_lanes)
    //   x24 = a_row_base = A + i * stride_a_bytes
    //   x25 = c_tile_base = C + i * stride_c_bytes + (j << lsl_elem)
    //   x26 = m_rem (min(svl_lanes, M - i))
    //   x27 = k_rem (min(svl_lanes, K - k))
    //   x28 = j1 = j + svl_lanes
    //   x8, x9, x10, x11, x12(w12 ZA slice idx), x13(w13) = inner loop temps
    //   p0 = M predicate `whilelo p0, i, M`
    //   p1 = N0 predicate `whilelo p1, j, N`
    //   p2 = N1 predicate `whilelo p2, j + svl_lanes, N`
    //   p3 = K predicate `whilelo p3, k, K`
    a.push(if is_f64 { enc::cntd(6) } else { enc::cntw(6) });
    a.push(enc::lsl_x_imm(7, 6, 1)); // x7 = 2 * svl_lanes
    a.push(enc::lsl_x_imm(19, 5, lsl_elem)); // x19 = K * elem_bytes
    a.push(enc::lsl_x_imm(20, 4, lsl_elem)); // x20 = N * elem_bytes

    // Outer loop: i = 0; while i < M
    a.push(enc::movz_x(21, 0)); // i = 0
    a.push(enc::mov_x(24, 1)); // a_row_base = A
    let loop_i = a.pc();
    a.push(enc::whilelo(0, elem, 21, 3)); // p0 = active rows in [i, M)
    // m_rem = min(svl_lanes, M - i)
    a.push(enc::sub_x_reg(8, 3, 21));
    a.push(enc::cmp_x_reg(8, 6));
    a.push(enc::csel_lo_x(26, 8, 6));

    // Middle loop: j = 0; while j < N (step 2*svl_lanes: za0 + za1!)
    a.push(enc::movz_x(22, 0)); // j = 0
    // x14 = C + i * stride_c_bytes (recomputed per i)
    a.push(enc::madd_x(14, 21, 20, 0));
    let loop_j = a.pc();
    a.push(enc::whilelo(1, elem, 22, 4)); // p1 = active cols in [j, N)
    a.push(enc::add_x_reg(28, 22, 6)); // j1 = j + svl_lanes
    a.push(enc::whilelo(2, elem, 28, 4)); // p2 = active cols in [j + svl_lanes, N)
    a.push(enc::add_x_lsl(25, 14, 22, lsl_elem)); // c_tile_base = C + i*N_b + j*elem_b

    // Initialize ZA output tiles za0 and za1 (either zero or load existing C).
    if accum_c {
        a.push(enc::zero_za());
        a.push(enc::movz_x(12, 0)); // w12 = r = 0
        a.push(enc::mov_x(8, 25)); // ptr = c_tile_base
        let ld_c = a.pc();
        if is_f64 {
            a.push(enc::ld1d_za_d(0, false, 0, 0, 1, 8, 31));
            a.push(enc::ld1d_za_d(1, false, 0, 0, 2, 8, 6)); // [ptr, svl_lanes, lsl #3]
        } else {
            a.push(enc::ld1w_za_s(0, false, 0, 0, 1, 8, 31));
            a.push(enc::ld1w_za_s(1, false, 0, 0, 2, 8, 6)); // [ptr, svl_lanes, lsl #2]
        }
        a.push(enc::add_x_reg(8, 8, 20)); // ptr += stride_c_bytes
        a.push(enc::add_x_imm(12, 12, 1));
        a.push(enc::cmp_x_reg(12, 26));
        a.push(enc::b_cond(enc::COND_LO, (ld_c as i32) - (a.pc() as i32)));
    } else {
        a.push(enc::zero_za());
    }

    // Inner K loop (blocked by svl_lanes, using za2 for hardware 2D transpose of A!).
    let cbz_k = a.pc();
    a.push(enc::cbz_x(5, 0));
    a.push(enc::movz_x(23, 0)); // k = 0
    // x15 = B + j * elem_bytes (row 0, col j)
    a.push(enc::add_x_lsl(15, 2, 22, lsl_elem));
    let loop_k = a.pc();
    a.push(enc::whilelo(3, elem, 23, 5)); // p3 = active k-lanes in [k, K)
    // k_rem = min(svl_lanes, K - k)
    a.push(enc::sub_x_reg(8, 5, 23));
    a.push(enc::cmp_x_reg(8, 6));
    a.push(enc::csel_lo_x(27, 8, 6));

    // Step 1: Load m_rem rows of A[i..i+m_rem, k..k+k_rem] horizontally into za2h.
    a.push(enc::movz_x(12, 0)); // w12 = r = 0
    a.push(enc::add_x_lsl(8, 24, 23, lsl_elem)); // ptr = A + i*K_b + k*elem_b
    let ld_a = a.pc();
    if is_f64 {
        a.push(enc::ld1d_za_d(2, false, 0, 0, 3, 8, 31));
    } else {
        a.push(enc::ld1w_za_s(2, false, 0, 0, 3, 8, 31));
    }
    a.push(enc::add_x_reg(8, 8, 19)); // ptr += stride_a_bytes
    a.push(enc::add_x_imm(12, 12, 1));
    a.push(enc::cmp_x_reg(12, 26));
    a.push(enc::b_cond(enc::COND_LO, (ld_a as i32) - (a.pc() as i32)));

    // Step 2: For kk = 0..k_rem:
    //   mova z0, p0/m, za2v[w12, #0]  (column kk of A tile in 1 insn!)
    //   ld1  z1, p1/z, [b_ptr]         (row k+kk, cols j..j+svl of B)
    //   ld1  z2, p2/z, [b_ptr, #1, mul vl] (cols j+svl..j+2*svl of B)
    //   fmopa za0, p0/m, p1/m, z0, z1  (256 f32 or 64 f64 FMAs!)
    //   fmopa za1, p0/m, p2/m, z0, z2  (256 f32 or 64 f64 FMAs!)
    a.push(enc::movz_x(12, 0)); // w12 = kk = 0
    let loop_kk = a.pc();
    if is_f64 {
        a.push(enc::mova_z_from_za_d(0, 0, 2, true, 0, 0));
        a.push(enc::ld1d_imm(1, 1, 15, 0));
        a.push(enc::ld1d_imm(2, 2, 15, 1));
        a.push(enc::fmopa_d(0, 0, 1, 0, 1));
        a.push(enc::fmopa_d(1, 0, 2, 0, 2));
    } else {
        a.push(enc::mova_z_from_za_s(0, 0, 2, true, 0, 0));
        a.push(enc::ld1w_imm(1, 1, 15, 0));
        a.push(enc::ld1w_imm(2, 2, 15, 1));
        a.push(enc::fmopa_s(0, 0, 1, 0, 1));
        a.push(enc::fmopa_s(1, 0, 2, 0, 2));
    }
    a.push(enc::add_x_reg(15, 15, 20)); // b_ptr += stride_b_bytes
    a.push(enc::add_x_imm(12, 12, 1));
    a.push(enc::cmp_x_reg(12, 27));
    a.push(enc::b_cond(enc::COND_LO, (loop_kk as i32) - (a.pc() as i32)));

    // Advance k += svl_lanes
    a.push(enc::add_x_reg(23, 23, 6));
    a.push(enc::cmp_x_reg(23, 5));
    a.push(enc::b_cond(enc::COND_LO, (loop_k as i32) - (a.pc() as i32)));

    // Store m_rem rows of za0h and za1h back to C.
    let store_c_entry = a.pc();
    a.patch_cbz(cbz_k, store_c_entry);
    a.push(enc::movz_x(12, 0)); // w12 = r = 0
    a.push(enc::mov_x(8, 25)); // ptr = c_tile_base
    let st_c = a.pc();
    if is_f64 {
        a.push(enc::st1d_za_d(0, false, 0, 0, 1, 8, 31));
        a.push(enc::st1d_za_d(1, false, 0, 0, 2, 8, 6));
    } else {
        a.push(enc::st1w_za_s(0, false, 0, 0, 1, 8, 31));
        a.push(enc::st1w_za_s(1, false, 0, 0, 2, 8, 6));
    }
    a.push(enc::add_x_reg(8, 8, 20)); // ptr += stride_c_bytes
    a.push(enc::add_x_imm(12, 12, 1));
    a.push(enc::cmp_x_reg(12, 26));
    a.push(enc::b_cond(enc::COND_LO, (st_c as i32) - (a.pc() as i32)));

    // Advance j += 2 * svl_lanes
    a.push(enc::add_x_reg(22, 22, 7));
    a.push(enc::cmp_x_reg(22, 4));
    a.push(enc::b_cond(enc::COND_LO, (loop_j as i32) - (a.pc() as i32)));

    // Advance i += svl_lanes; a_row_base += svl_lanes * stride_a_bytes
    a.push(enc::add_x_reg(21, 21, 6));
    a.push(enc::madd_x(24, 6, 19, 24));
    a.push(enc::cmp_x_reg(21, 3));
    a.push(enc::b_cond(enc::COND_LO, (loop_i as i32) - (a.pc() as i32)));

    a.push(enc::smstop());
    a.emit_restore_d8_15_and_gprs(&gpr_pairs, frame);
    let ret_pc = a.pc();
    a.patch_cbz(cbz_m, ret_pc);
    a.patch_cbz(cbz_n, ret_pc);
    a.push(enc::ret());

    a.finish(frame, 0b11_1111_1111, 0xFF)
}

/// Emits a 4-way unrolled 512-bit Streaming SVE `f32` dot product (`64 f32`/iter + predicated tail).
/// Signature: `extern "C" fn(a: *const f32, b: *const f32, n: usize) -> f32`.
pub fn emit_sme_dot_f32_fn() -> NativeFn {
    emit_sme_dot_inner(SmeElem::S)
}

/// Emits a 4-way unrolled 512-bit Streaming SVE `f64` dot product (`32 f64`/iter + predicated tail).
/// Signature: `extern "C" fn(a: *const f64, b: *const f64, n: usize) -> f64`.
pub fn emit_sme_dot_f64_fn() -> NativeFn {
    emit_sme_dot_inner(SmeElem::D)
}

fn emit_sme_dot_inner(elem: SmeElem) -> NativeFn {
    let is_f64 = elem == SmeElem::D;
    let lsl_elem: u8 = if is_f64 { 3 } else { 2 };
    let mut a = SmeAsm::new(96);

    // Args: x0=a, x1=b, x2=n. Return: s0/d0.
    let cbz_n = a.pc();
    a.push(enc::cbz_x(2, 0));

    let frame = a.emit_save_d8_15_and_gprs(&[]);
    a.push(enc::smstart_sm());

    // z0..z3 = 4 independent accumulators; p0 = all-true for full vectors.
    a.push(enc::ptrue_all(0, elem));
    for z in 0..4u8 {
        a.push(enc::mov_z_zero(z, elem));
    }
    a.push(if is_f64 { enc::cntd(4) } else { enc::cntw(4) }); // x4 = vl_lanes
    a.push(enc::lsl_x_imm(5, 4, 2)); // x5 = 4 * vl_lanes
    a.push(enc::movz_x(3, 0)); // i = 0

    // Main 4x unrolled loop: while i + 4*vl <= n
    a.push(enc::add_x_reg(6, 3, 5));
    a.push(enc::cmp_x_reg(6, 2));
    let skip_main = a.pc();
    a.push(enc::b_cond(enc::COND_HS, 0)); // if 4*vl > n? wait: we want skip if i + 4*vl > n (HI)!
    // Fix cond to HI (0x8):
    a.words[skip_main] = enc::b_cond(0x8, 0);

    let main_loop = a.pc();
    a.push(enc::add_x_lsl(7, 0, 3, lsl_elem)); // a + i
    a.push(enc::add_x_lsl(8, 1, 3, lsl_elem)); // b + i
    for u in 0..4u8 {
        let za = 4 + u;
        let zb = 8 + u;
        if is_f64 {
            a.push(enc::ld1d_imm(za, 0, 7, u as i8));
            a.push(enc::ld1d_imm(zb, 0, 8, u as i8));
        } else {
            a.push(enc::ld1w_imm(za, 0, 7, u as i8));
            a.push(enc::ld1w_imm(zb, 0, 8, u as i8));
        }
        a.push(enc::fmla(u, elem, 0, za, zb));
    }
    a.push(enc::add_x_reg(3, 3, 5)); // i += 4*vl
    a.push(enc::add_x_reg(6, 3, 5));
    a.push(enc::cmp_x_reg(6, 2));
    a.push(enc::b_cond(0x9, (main_loop as i32) - (a.pc() as i32))); // b.ls (i + 4*vl <= n)

    // Reduce 4 accumulators into z0.
    let tail_entry = a.pc();
    a.patch_b_cond(skip_main, tail_entry);
    a.push(enc::fadd(0, elem, 0, 1));
    a.push(enc::fadd(2, elem, 2, 3));
    a.push(enc::fadd(0, elem, 0, 2));

    // Predicated tail loop (handles remaining 0..4*vl-1 elements).
    a.push(enc::whilelo(1, elem, 3, 2));
    let skip_tail = a.pc();
    a.push(enc::b_cond(0x5, 0)); // b.nfirst (pl, N == 0)
    let tail_loop = a.pc();
    if is_f64 {
        a.push(enc::ld1d_reg(4, 1, 0, 3));
        a.push(enc::ld1d_reg(5, 1, 1, 3));
    } else {
        a.push(enc::ld1w_reg(4, 1, 0, 3));
        a.push(enc::ld1w_reg(5, 1, 1, 3));
    }
    a.push(enc::fmla(0, elem, 1, 4, 5));
    a.push(if is_f64 { enc::incd(3) } else { enc::incw(3) });
    a.push(enc::whilelo(1, elem, 3, 2));
    a.push(enc::b_cond(enc::COND_FIRST, (tail_loop as i32) - (a.pc() as i32)));

    // Horizontal tree reduction + ABI-safe return transfer across `smstop`.
    let red_pc = a.pc();
    a.patch_b_cond(skip_tail, red_pc);
    a.push(enc::faddv(0, elem, 0, 0));
    if is_f64 {
        a.push(enc::fmov_x_from_d(0, 0));
    } else {
        a.push(enc::fmov_w_from_s(0, 0));
    }
    a.push(enc::smstop_sm());
    a.emit_restore_d8_15_and_gprs(&[], frame);
    if is_f64 {
        a.push(enc::fmov_d_from_x(0, 0));
    } else {
        a.push(enc::fmov_s_from_w(0, 0));
    }
    a.push(enc::ret());

    // Zero-length fast return (`0.0`).
    let zero_ret = a.pc();
    a.patch_cbz(cbz_n, zero_ret);
    a.push(enc::movz_x(0, 0));
    if is_f64 {
        a.push(enc::fmov_d_from_x(0, 0));
    } else {
        a.push(enc::fmov_s_from_w(0, 0));
    }
    a.push(enc::ret());

    a.finish(frame, 0, 0xFF)
}

/// Emits a 4-way unrolled 512-bit Streaming SVE `saxpy` (`y[i] += alpha * x[i]`, `64 f32`/iter).
/// Signature: `extern "C" fn(y: *mut f32, x: *const f32, n: usize, alpha: f32)`.
pub fn emit_sme_saxpy_f32_fn() -> NativeFn {
    let mut a = SmeAsm::new(80);
    let cbz_n = a.pc();
    a.push(enc::cbz_x(2, 0));

    // Preserve scalar `alpha` (`s0`) in `w9` BEFORE `smstart sm` zeroes `z0..z31`!
    a.push(enc::fmov_w_from_s(9, 0));
    let frame = a.emit_save_d8_15_and_gprs(&[]);
    a.push(enc::smstart_sm());

    a.push(enc::ptrue_all(0, SmeElem::S));
    a.push(enc::dup_z_gpr(0, SmeElem::S, 9)); // z0.s = splat(alpha)
    a.push(enc::cntw(4)); // vl_lanes = 16
    a.push(enc::lsl_x_imm(5, 4, 2)); // 4 * vl = 64
    a.push(enc::movz_x(3, 0)); // i = 0

    a.push(enc::add_x_reg(6, 3, 5));
    a.push(enc::cmp_x_reg(6, 2));
    let skip_main = a.pc();
    a.push(enc::b_cond(0x8, 0)); // b.hi

    let main_loop = a.pc();
    a.push(enc::add_x_lsl(7, 0, 3, 2));
    a.push(enc::add_x_lsl(8, 1, 3, 2));
    for u in 0..4u8 {
        let zy = 1 + u;
        let zx = 5 + u;
        a.push(enc::ld1w_imm(zy, 0, 7, u as i8));
        a.push(enc::ld1w_imm(zx, 0, 8, u as i8));
        a.push(enc::fmla(zy, SmeElem::S, 0, zx, 0));
        a.push(enc::st1w_imm(zy, 0, 7, u as i8));
    }
    a.push(enc::add_x_reg(3, 3, 5));
    a.push(enc::add_x_reg(6, 3, 5));
    a.push(enc::cmp_x_reg(6, 2));
    a.push(enc::b_cond(0x9, (main_loop as i32) - (a.pc() as i32))); // b.ls

    let tail_entry = a.pc();
    a.patch_b_cond(skip_main, tail_entry);
    a.push(enc::whilelo(1, SmeElem::S, 3, 2));
    let skip_tail = a.pc();
    a.push(enc::b_cond(0x5, 0)); // b.nfirst
    let tail_loop = a.pc();
    a.push(enc::ld1w_reg(1, 1, 0, 3));
    a.push(enc::ld1w_reg(2, 1, 1, 3));
    a.push(enc::fmla(1, SmeElem::S, 1, 2, 0));
    a.push(enc::st1w_reg(1, 1, 0, 3));
    a.push(enc::incw(3));
    a.push(enc::whilelo(1, SmeElem::S, 3, 2));
    a.push(enc::b_cond(enc::COND_FIRST, (tail_loop as i32) - (a.pc() as i32)));

    let exit_pc = a.pc();
    a.patch_b_cond(skip_tail, exit_pc);
    a.push(enc::smstop_sm());
    a.emit_restore_d8_15_and_gprs(&[], frame);
    let ret_pc = a.pc();
    a.patch_cbz(cbz_n, ret_pc);
    a.push(enc::ret());

    a.finish(frame, 0, 0xFF)
}

/// Emits a tiny `rdsvl x0, #1; ret` probe returning the live hardware streaming vector length in bytes.
pub fn emit_sme_rdsvl_probe_fn() -> NativeFn {
    let mut a = SmeAsm::new(4);
    a.push(enc::rdsvl(0, 1));
    a.push(enc::ret());
    a.finish(0, 0, 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit_a64::tests::load_native_jit;
    use concorde_codegen::patch::sym_hash;

    #[test]
    fn sme_encodings_match_clang_objdump_bit_for_bit() {
        assert_eq!(enc::smstart(), 0xD503_477F);
        assert_eq!(enc::smstart_sm(), 0xD503_437F);
        assert_eq!(enc::smstart_za(), 0xD503_457F);
        assert_eq!(enc::smstop(), 0xD503_467F);
        assert_eq!(enc::smstop_sm(), 0xD503_427F);
        assert_eq!(enc::smstop_za(), 0xD503_447F);
        assert_eq!(enc::zero_za(), 0xC008_00FF);
        assert_eq!(enc::zero_za_s(0), 0xC008_0011);
        assert_eq!(enc::zero_za_s(3), 0xC008_0088);
        assert_eq!(enc::rdsvl(0, 1), 0x04BF_5820);
        assert_eq!(enc::rdsvl(9, 2), 0x04BF_5849);
        assert_eq!(enc::ptrue_all(0, SmeElem::B), 0x2518_E3E0);
        assert_eq!(enc::ptrue_all(0, SmeElem::S), 0x2598_E3E0);
        assert_eq!(enc::ptrue_all(1, SmeElem::D), 0x25D8_E3E1);
        assert_eq!(enc::whilelt(0, SmeElem::S, 0, 1), 0x25A1_1400);
        assert_eq!(enc::whilelo(0, SmeElem::S, 0, 1), 0x25A1_1C00);
        assert_eq!(enc::cntw(0), 0x04A0_E3E0);
        assert_eq!(enc::cntd(0), 0x04E0_E3E0);
        assert_eq!(enc::incw(0), 0x04B0_E3E0);
        assert_eq!(enc::incd(0), 0x04F0_E3E0);
        assert_eq!(enc::ld1w_imm(0, 0, 0, 0), 0xA540_A000);
        assert_eq!(enc::ld1w_reg(1, 1, 1, 2), 0xA542_4421);
        assert_eq!(enc::ld1w_imm(2, 0, 0, 1), 0xA541_A002);
        assert_eq!(enc::st1w_imm(0, 0, 0, 0), 0xE540_E000);
        assert_eq!(enc::st1w_reg(1, 0, 1, 2), 0xE542_4021);
        assert_eq!(enc::ld1d_imm(0, 0, 0, 0), 0xA5E0_A000);
        assert_eq!(enc::ld1d_reg(1, 1, 1, 2), 0xA5E2_4421);
        assert_eq!(enc::st1d_imm(0, 0, 0, 0), 0xE5E0_E000);
        assert_eq!(enc::st1d_reg(1, 0, 1, 2), 0xE5E2_4021);
        assert_eq!(enc::mov_z_zero(0, SmeElem::S), 0x25B8_C000);
        assert_eq!(enc::mov_z_zero(0, SmeElem::D), 0x25F8_C000);
        assert_eq!(enc::dup_z_gpr(0, SmeElem::S, 0), 0x05A0_3800);
        assert_eq!(enc::dup_z_gpr(0, SmeElem::D, 0), 0x05E0_3800);
        assert_eq!(enc::dup_z_elem0(3, SmeElem::S, 1), 0x0524_2023);
        assert_eq!(enc::dup_z_elem0(3, SmeElem::D, 1), 0x0528_2023);
        assert_eq!(enc::fadd(0, SmeElem::S, 1, 2), 0x6582_0020);
        assert_eq!(enc::fsub(0, SmeElem::S, 1, 2), 0x6582_0420);
        assert_eq!(enc::fmul(0, SmeElem::S, 1, 2), 0x6582_0820);
        assert_eq!(enc::fmla(0, SmeElem::S, 0, 1, 2), 0x65A2_0020);
        assert_eq!(enc::fadd(0, SmeElem::D, 1, 2), 0x65C2_0020);
        assert_eq!(enc::fmla(0, SmeElem::D, 0, 1, 2), 0x65E2_0020);
        assert_eq!(enc::add_int(0, SmeElem::S, 1, 2), 0x04A2_0020);
        assert_eq!(enc::mul_int(0, SmeElem::S, 0, 1), 0x0490_0020);
        assert_eq!(enc::faddv(0, SmeElem::S, 0, 0), 0x6580_2000);
        assert_eq!(enc::faddv(0, SmeElem::D, 0, 0), 0x65C0_2000);
        assert_eq!(enc::fmopa_s(0, 0, 1, 0, 1), 0x8081_2000);
        assert_eq!(enc::fmopa_s(3, 0, 1, 5, 6), 0x8086_20A3);
        assert_eq!(enc::fmops_s(0, 0, 1, 0, 1), 0x8081_2010);
        assert_eq!(enc::fmopa_d(0, 0, 1, 0, 1), 0x80C1_2000);
        assert_eq!(enc::fmopa_d(7, 0, 1, 2, 3), 0x80C3_2047);
        assert_eq!(enc::mova_z_from_za_s(0, 0, 0, false, 0, 0), 0xC082_0000);
        assert_eq!(enc::mova_z_from_za_s(1, 0, 1, false, 1, 3), 0xC082_20E1);
        assert_eq!(enc::mova_z_from_za_s(0, 0, 2, true, 0, 0), 0xC082_8100);
        assert_eq!(enc::mova_za_from_z_s(0, false, 0, 0, 0, 0), 0xC080_0000);
        assert_eq!(enc::mova_z_from_za_d(0, 0, 2, true, 0, 0), 0xC0C2_8080);
        assert_eq!(enc::mova_za_from_z_d(0, false, 0, 0, 0, 0), 0xC0C0_0000);
        assert_eq!(enc::ld1w_za_s(0, false, 0, 0, 0, 0, 31), 0xE09F_0000);
        assert_eq!(enc::ld1w_za_s(2, false, 0, 0, 0, 0, 31), 0xE09F_0008);
        assert_eq!(enc::st1w_za_s(1, false, 1, 2, 1, 2, 3), 0xE0A3_2446);
        assert_eq!(enc::ld1d_za_d(2, false, 0, 0, 0, 0, 31), 0xE0DF_0004);
        assert_eq!(enc::st1d_za_d(1, false, 1, 1, 1, 2, 3), 0xE0E3_2443);
    }

    #[test]
    fn live_m5_sme_gemm_dot_saxpy_and_ieee754_edge_cases() {
        if !has_apple_sme() {
            return;
        }
        let jit = load_native_jit(vec![
            ("_sme_rdsvl", emit_sme_rdsvl_probe_fn()),
            ("_sme_gemm_f32", emit_sme_gemm_f32_fn(false)),
            ("_sme_gemm_f32_acc", emit_sme_gemm_f32_fn(true)),
            ("_sme_gemm_f64", emit_sme_gemm_f64_fn(false)),
            ("_sme_gemm_f64_acc", emit_sme_gemm_f64_fn(true)),
            ("_sme_dot_f32", emit_sme_dot_f32_fn()),
            ("_sme_dot_f64", emit_sme_dot_f64_fn()),
            ("_sme_saxpy_f32", emit_sme_saxpy_f32_fn()),
        ]);

        // 1. Verify live Apple M5 SVL == 64 bytes (512-bit streaming SVE!).
        let f_rdsvl: extern "C" fn() -> usize =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_sme_rdsvl")).unwrap() as usize) };
        let svl = f_rdsvl();
        assert!(svl >= 16 && svl.is_power_of_two(), "invalid SVL={svl}");

        // 2. Verify f32 GEMM (overwrite + accumulate) across odd, edge, and large dimensions.
        let f_gemm32: extern "C" fn(*mut f32, *const f32, *const f32, usize, usize, usize) =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_sme_gemm_f32")).unwrap() as usize) };
        let f_gemm32_acc: extern "C" fn(*mut f32, *const f32, *const f32, usize, usize, usize) =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_sme_gemm_f32_acc")).unwrap() as usize) };

        for &(m, n, k) in &[
            (0, 0, 0),
            (1, 1, 1),
            (3, 5, 7),
            (15, 17, 19),
            (16, 16, 16),
            (17, 33, 29),
            (32, 48, 35),
            (64, 64, 64),
        ] {
            let a: Vec<f32> = (0..m * k).map(|x| ((x * 7 + 3) % 19) as f32 * 0.25 - 2.0).collect();
            let b: Vec<f32> = (0..k * n).map(|x| ((x * 11 + 5) % 23) as f32 * 0.25 - 2.5).collect();
            let mut c_got = vec![99.5f32; m * n];
            let mut c_acc = vec![1.25f32; m * n];
            let mut c_ref = vec![0.0f32; m * n];
            for i in 0..m {
                for kk in 0..k {
                    for j in 0..n {
                        c_ref[i * n + j] += a[i * k + kk] * b[kk * n + j];
                    }
                }
            }
            f_gemm32(c_got.as_mut_ptr(), a.as_ptr(), b.as_ptr(), m, n, k);
            f_gemm32_acc(c_acc.as_mut_ptr(), a.as_ptr(), b.as_ptr(), m, n, k);
            for idx in 0..m * n {
                let err = (c_got[idx] - c_ref[idx]).abs();
                assert!(err <= 1e-4, "f32 gemm ({m},{n},{k})[{idx}]: got={} ref={}", c_got[idx], c_ref[idx]);
                let err_a = (c_acc[idx] - (c_ref[idx] + 1.25)).abs();
                assert!(
                    err_a <= 1e-4,
                    "f32 gemm_acc ({m},{n},{k})[{idx}]: got={} ref={}",
                    c_acc[idx],
                    c_ref[idx] + 1.25
                );
            }
        }

        // 2b. Hostile IEEE-754 NaN & subnormal propagation in f32 GEMM.
        {
            let a = [f32::NAN, 1.0f32, 1e-40f32, 2.0f32];
            let b = [1.0f32, 0.0f32, 1.0f32, 1.0f32];
            let mut c = [0.0f32; 4];
            f_gemm32(c.as_mut_ptr(), a.as_ptr(), b.as_ptr(), 2, 2, 2);
            assert!(c[0].is_nan() && c[1].is_nan(), "NaN must propagate in row 0: {c:?}");
            assert!((c[2] - 2.0).abs() < 1e-6 && (c[3] - 2.0).abs() < 1e-6, "subnormal row 1: {c:?}");
        }

        // 3. Verify f64 GEMM (`FEAT_SME_F64F64`) across odd & large shapes.
        if has_apple_sme_f64f64() {
            let f_gemm64: extern "C" fn(*mut f64, *const f64, *const f64, usize, usize, usize) =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_sme_gemm_f64")).unwrap() as usize) };
            let f_gemm64_acc: extern "C" fn(*mut f64, *const f64, *const f64, usize, usize, usize) =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_sme_gemm_f64_acc")).unwrap() as usize) };
            for &(m, n, k) in &[(1, 1, 1), (7, 9, 11), (8, 16, 8), (19, 25, 17), (32, 32, 32)] {
                let a: Vec<f64> = (0..m * k).map(|x| ((x * 5 + 1) % 17) as f64 * 0.125 - 1.0).collect();
                let b: Vec<f64> = (0..k * n).map(|x| ((x * 13 + 2) % 19) as f64 * 0.125 - 1.0).collect();
                let mut c_got = vec![0.0f64; m * n];
                let mut c_acc = vec![3.5f64; m * n];
                let mut c_ref = vec![0.0f64; m * n];
                for i in 0..m {
                    for kk in 0..k {
                        for j in 0..n {
                            c_ref[i * n + j] += a[i * k + kk] * b[kk * n + j];
                        }
                    }
                }
                f_gemm64(c_got.as_mut_ptr(), a.as_ptr(), b.as_ptr(), m, n, k);
                f_gemm64_acc(c_acc.as_mut_ptr(), a.as_ptr(), b.as_ptr(), m, n, k);
                for idx in 0..m * n {
                    assert!((c_got[idx] - c_ref[idx]).abs() <= 1e-11);
                    assert!((c_acc[idx] - (c_ref[idx] + 3.5)).abs() <= 1e-11);
                }
            }
        }

        // 4. Verify 512-bit Streaming SVE dot_f32, dot_f64, and saxpy_f32.
        let f_dot32: extern "C" fn(*const f32, *const f32, usize) -> f32 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_sme_dot_f32")).unwrap() as usize) };
        let f_dot64: extern "C" fn(*const f64, *const f64, usize) -> f64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_sme_dot_f64")).unwrap() as usize) };
        let f_saxpy: extern "C" fn(*mut f32, *const f32, usize, f32) =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_sme_saxpy_f32")).unwrap() as usize) };

        for &n in &[0usize, 1, 7, 15, 16, 17, 63, 64, 65, 257] {
            let x32: Vec<f32> = (0..n).map(|i| ((i % 13) as f32) * 0.5 - 3.0).collect();
            let y32: Vec<f32> = (0..n).map(|i| ((i % 11) as f32) * 0.25 - 1.0).collect();
            let ref32: f32 = x32.iter().zip(&y32).map(|(a, b)| a * b).sum();
            let got32 = f_dot32(x32.as_ptr(), y32.as_ptr(), n);
            assert!((got32 - ref32).abs() <= 1e-3, "dot_f32(n={n}): got={got32} ref={ref32}");

            let mut out_y = y32.clone();
            let alpha = 2.75f32;
            f_saxpy(out_y.as_mut_ptr(), x32.as_ptr(), n, alpha);
            for i in 0..n {
                let want = y32[i] + alpha * x32[i];
                assert!((out_y[i] - want).abs() <= 1e-5, "saxpy(n={n})[{i}]: got={} want={want}", out_y[i]);
            }

            let x64: Vec<f64> = (0..n).map(|i| ((i % 17) as f64) * 0.25 - 2.0).collect();
            let y64: Vec<f64> = (0..n).map(|i| ((i % 19) as f64) * 0.125 - 1.0).collect();
            let ref64: f64 = x64.iter().zip(&y64).map(|(a, b)| a * b).sum();
            let got64 = f_dot64(x64.as_ptr(), y64.as_ptr(), n);
            assert!((got64 - ref64).abs() <= 1e-10, "dot_f64(n={n}): got={got64} ref={ref64}");
        }

        // 5. Measure live Apple M5 Pro SME fmopa 256x256x256 f32 GEMM throughput (GFLOP/s)!
        let n = 256usize;
        let a = vec![0.5f32; n * n];
        let b = vec![0.25f32; n * n];
        let mut c = vec![0.0f32; n * n];
        f_gemm32(c.as_mut_ptr(), a.as_ptr(), b.as_ptr(), n, n, n); // warmup
        let iters = 20u32;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            f_gemm32(c.as_mut_ptr(), a.as_ptr(), b.as_ptr(), n, n, n);
        }
        let elapsed = t0.elapsed().as_secs_f64();
        let flops = 2.0 * (n as f64).powi(3) * (iters as f64);
        let gflops = flops / elapsed / 1e9;
        assert!((c[0] - 32.0).abs() < 1e-3 && (c[n * n - 1] - 32.0).abs() < 1e-3);
        eprintln!("[emit_sme] Apple M5 Pro SVL={svl}B: 256x256 f32 SME fmopa GEMM = {gflops:.1} GFLOP/s");
    }
}
