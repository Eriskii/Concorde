//! Pure-Rust AArch64 machine-word encoders mirroring `src/shaders/arm64/encode.metal` 1:1.

#![allow(dead_code)]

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
pub const fn stur(rt: u32, rn: u32, simm9: i32) -> u32 {
    0xF800_0000 | (((simm9 as u32) & 0x1FF) << 12) | ((rn & 31) << 5) | (rt & 31)
}

#[inline]
pub const fn ldur(rt: u32, rn: u32, simm9: i32) -> u32 {
    0xF840_0000 | (((simm9 as u32) & 0x1FF) << 12) | ((rn & 31) << 5) | (rt & 31)
}

#[inline]
pub const fn stur_d(dt: u32, rn: u32, simm9: i32) -> u32 {
    0xFC00_0000 | (((simm9 as u32) & 0x1FF) << 12) | ((rn & 31) << 5) | (dt & 31)
}

#[inline]
pub const fn ldur_d(dt: u32, rn: u32, simm9: i32) -> u32 {
    0xFC40_0000 | (((simm9 as u32) & 0x1FF) << 12) | ((rn & 31) << 5) | (dt & 31)
}

#[inline]
pub const fn sturb(rt: u32, rn: u32, simm9: i32) -> u32 {
    0x3800_0000 | (((simm9 as u32) & 0x1FF) << 12) | ((rn & 31) << 5) | (rt & 31)
}

#[inline]
pub const fn ldurb(rt: u32, rn: u32, simm9: i32) -> u32 {
    0x3840_0000 | (((simm9 as u32) & 0x1FF) << 12) | ((rn & 31) << 5) | (rt & 31)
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
pub const fn add_reg_lsl(rd: u32, rn: u32, rm: u32, sh: u32) -> u32 {
    0x8B00_0000 | ((rm & 31) << 16) | ((sh & 63) << 10) | ((rn & 31) << 5) | (rd & 31)
}

#[inline]
pub const fn sub_reg_lsl(rd: u32, rn: u32, rm: u32, sh: u32) -> u32 {
    0xCB00_0000 | ((rm & 31) << 16) | ((sh & 63) << 10) | ((rn & 31) << 5) | (rd & 31)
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

/// `UMULH Xd, Xn, Xm` (high 64 bits of unsigned 64x64 -> 128-bit product)
#[inline]
pub const fn umulh(rd: u32, rn: u32, rm: u32) -> u32 {
    0x9BC0_7C00 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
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

/// `EOR Xd/Wd, Xn/Wn, Xm/Wm, LSL|LSR|ASR|ROR #sh` (`shift_type`: 0=LSL, 1=LSR, 2=ASR, 3=ROR)
#[inline]
pub const fn eor_shift_reg(rd: u32, rn: u32, rm: u32, shift_type: u32, sh: u32, is32: bool) -> u32 {
    let base = if is32 { 0x4A00_0000 } else { 0xCA00_0000 };
    let amt = if is32 { sh & 31 } else { sh & 63 };
    base | ((shift_type & 3) << 22) | ((rm & 31) << 16) | (amt << 10) | ((rn & 31) << 5) | (rd & 31)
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

/// `FMOV Dd, #imm8` (8-bit AArch64 modified IEEE-754 double immediate)
#[inline]
pub const fn fmov_d_imm(dd: u32, imm8: u32) -> u32 {
    0x1E60_1000 | ((imm8 & 0xFF) << 13) | (dd & 31)
}

/// Encode an IEEE-754 `f64` bit pattern as an AArch64 8-bit FP immediate (`FMOV Dd, #imm8`).
/// Matches all 256 values `(-1)^s * (16 + m)/16 * 2^e` for `e in -3..=4, m in 0..16`.
#[inline]
pub const fn encode_f64_imm8(bits: u64) -> Option<u8> {
    if (bits & 0x0000_FFFF_FFFF_FFFF) != 0 {
        return None;
    }
    let exp = ((bits >> 52) & 0x7FF) as u32;
    if exp < 1020 || exp > 1027 {
        return None;
    }
    let sign = ((bits >> 63) & 1) as u8;
    let bcd = ((exp - 1020) as u8) ^ 4;
    let mant4 = ((bits >> 48) & 0xF) as u8;
    Some((sign << 7) | (bcd << 4) | mant4)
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

/// `CSINC Xd, Xn, Xm, cond` (`Xd = cond ? Xn : Xm + 1`)
#[inline]
pub const fn csinc(rd: u32, rn: u32, rm: u32, cond: u32) -> u32 {
    0x9A80_0400 | ((rm & 31) << 16) | ((cond & 15) << 12) | ((rn & 31) << 5) | (rd & 31)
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

/// `FCMP Dn, #0.0` (1-insn IEEE-754 f64 compare against exact zero, preserving NaN flags).
#[inline]
pub const fn fcmp_zero(dn: u32) -> u32 {
    0x1E60_2008 | ((dn & 31) << 5)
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

/// `TBZ Xt, #bit, rel14` (test bit `bit` in 0..=63 and branch if zero; ±32 KB reach)
#[inline]
pub const fn tbz(rt: u32, bit: u32, rel_words: i32) -> u32 {
    let b5 = (bit >> 5) & 1;
    let b40 = bit & 0x1F;
    0x3600_0000 | (b5 << 31) | (b40 << 19) | (((rel_words as u32) & 0x3FFF) << 5) | (rt & 31)
}

/// `TBNZ Xt, #bit, rel14` (test bit `bit` in 0..=63 and branch if non-zero; ±32 KB reach)
#[inline]
pub const fn tbnz(rt: u32, bit: u32, rel_words: i32) -> u32 {
    let b5 = (bit >> 5) & 1;
    let b40 = bit & 0x1F;
    0x3700_0000 | (b5 << 31) | (b40 << 19) | (((rel_words as u32) & 0x3FFF) << 5) | (rt & 31)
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
