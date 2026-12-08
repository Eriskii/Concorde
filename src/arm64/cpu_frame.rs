//! CPU reference compound helpers, HW register promotion, prologue/epilogue, and Pass A `measure_insn` (1:1 mirror of `frame.metal` + `measure.metal`).

use super::enc::*;
use super::{
    A64_FN_CALLEE_HW_SHIFT, A64_FN_LEAF_20, A64_FN_LEAF_FAST, A64_FN_NO_ALLOCA, A64_FN_SCRATCH_X0, A64_FN_SCRATCH4,
    A64_FN_SHORT_TBZ, A64_FN_SHRINK_WRAP, A64_SHORT_FN_MAX, Arm64FnMeta, RT_NUM_BUILTINS,
};
use crate::bytecode::*;

pub(super) fn count_load_u32(u: u32) -> u32 {
    if (u >> 16) == 0 { 1 } else { 2 }
}

#[inline]
pub(super) fn emit_load_u32(out: &mut [u32], mut pos: usize, rd: u32, u: u32) -> usize {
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

/// Pure-64-bit exact unsigned magic reciprocal `(m, sh)` for `3 <= d <= 0x7FFF_FFFF`
/// and all dividends `0 <= n < 2^63`: `floor(n / d) == umulh(n, m) >> sh`.
#[inline]
pub(super) fn magic_div63(d_raw: u32) -> (u64, u32) {
    let d = d_raw.max(3);
    let l = 32u32 - (d - 1).leading_zeros();
    let sh = l - 1;
    let hi = 1u64 << sh;
    let d64 = d as u64;
    let t1 = hi << 32;
    let q_hi = t1 / d64;
    let rem1 = t1 % d64;
    let t2 = rem1 << 32;
    let q_lo = t2 / d64;
    let rem2 = t2 % d64;
    let m = ((q_hi << 32) | q_lo) + u64::from(rem2 != 0);
    (m, sh)
}

#[inline]
pub(super) fn count_load_u64(u: u64) -> u32 {
    let mut cnt = 0u32;
    for hw in 0..4u32 {
        if ((u >> (hw * 16)) & 0xFFFF) != 0 {
            cnt += 1;
        }
    }
    cnt.max(1)
}

#[inline]
pub(super) fn emit_load_u64(out: &mut [u32], mut pos: usize, rd: u32, u: u64) -> usize {
    let mut first = true;
    for hw in 0..4u32 {
        let chunk = ((u >> (hw * 16)) & 0xFFFF) as u32;
        if chunk != 0 {
            out[pos] = if first { movz(rd, chunk, hw) } else { movk(rd, chunk, hw) };
            pos += 1;
            first = false;
        }
    }
    if first {
        out[pos] = movz(rd, 0, 0);
        pos += 1;
    }
    pos
}

#[inline]
pub(super) fn count_load_imm32(imm: i32) -> u32 {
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
pub(super) fn emit_load_imm32(out: &mut [u32], mut pos: usize, rd: u32, imm: i32) -> usize {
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
pub(super) fn count_adjust_sp(bytes: u32) -> u32 {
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
pub(super) fn emit_sub_sp(out: &mut [u32], mut pos: usize, bytes: u32, tmp: u32) -> usize {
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
pub(super) fn emit_add_sp(out: &mut [u32], mut pos: usize, bytes: u32, tmp: u32) -> usize {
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
pub(super) fn count_add_imm32_reg(dst: u32, src: u32, imm: i32) -> u32 {
    if imm == 0 {
        return if dst == src { 0 } else { 1 };
    }
    if (imm > 0 && imm < 4096) || (imm < 0 && imm > -4096) {
        return 1;
    }
    count_load_imm32(imm) + 1
}

#[inline]
pub(super) fn emit_add_imm32_reg(out: &mut [u32], mut pos: usize, dst: u32, src: u32, tmp: u32, imm: i32) -> usize {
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
pub(super) fn is_scaled_uoff64(imm: i32) -> bool {
    if imm < 0 {
        return false;
    }
    let u = imm as u32;
    (u & 7) == 0 && (u >> 3) < 4096
}

#[inline]
pub(super) fn is_uoff8(imm: i32) -> bool {
    imm >= 0 && (imm as u32) < 4096
}

#[inline]
pub(super) fn alloca_aligned(imm: i32) -> u32 {
    let raw = if imm > 8 { imm as u32 } else { 8 };
    (raw + 15) & !15
}

#[inline]
pub(super) fn is_leaf_fast(f: Arm64FnMeta) -> bool {
    (f.max_regs & A64_FN_LEAF_FAST) != 0
}

#[inline]
pub(super) fn is_leaf_20(f: Arm64FnMeta) -> bool {
    !is_leaf_fast(f) && ((f.max_regs & A64_FN_LEAF_20) != 0)
}

#[inline]
pub(super) fn is_scratch4(f: Arm64FnMeta) -> bool {
    !is_leaf_fast(f) && !is_leaf_20(f) && ((f.max_regs & A64_FN_SCRATCH4) != 0)
}

#[inline]
pub(super) fn fn_param_count(f: Arm64FnMeta) -> u32 {
    f.param_count & 0x1FF
}

#[inline]
pub(super) fn is_fp_reg(f: Arm64FnMeta, r: u32) -> bool {
    r < 20 && (((f.param_count >> 9) >> r) & 1) != 0
}

#[inline]
pub(super) fn fp_hw_reg(r: u32) -> u32 {
    if r < 6 { 2 + r } else { 16 + (r - 6) }
}

#[inline]
pub(super) fn fn_eff_regs(f: Arm64FnMeta) -> u32 {
    (f.max_regs & 0xFFFF).max(fn_param_count(f)).clamp(1, 256)
}

#[inline]
pub(super) fn fn_callee_hw(f: Arm64FnMeta) -> u32 {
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
pub(super) fn fn_spill_base(f: Arm64FnMeta) -> u32 {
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
pub(super) fn fn_hw_pairs(f: Arm64FnMeta) -> u32 {
    (fn_callee_hw(f) + 1) >> 1
}

#[inline]
pub(super) fn fn_needs_x19(f: Arm64FnMeta) -> bool {
    fn_eff_regs(f) > fn_spill_base(f)
}

#[inline]
pub(super) fn fn_spill_bytes(f: Arm64FnMeta) -> u32 {
    let regs = fn_eff_regs(f);
    let sb = fn_spill_base(f);
    if regs <= sb { 0 } else { ((regs - sb) * 8 + 15) & !15 }
}

#[inline]
pub(super) fn fn_hw_base_slots(f: Arm64FnMeta) -> u32 {
    if fn_needs_x19(f) { 4 } else { 2 }
}

#[inline]
pub(super) fn fn_save_slots(f: Arm64FnMeta) -> u32 {
    fn_hw_base_slots(f) + fn_hw_pairs(f) * 2
}

#[inline]
pub(super) fn is_hw(f: Arm64FnMeta, r: u32) -> bool {
    r < fn_spill_base(f)
}

#[inline]
pub(super) fn hw_reg(f: Arm64FnMeta, r: u32) -> u32 {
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
pub(super) fn count_load_vr(f: Arm64FnMeta, r: u32) -> u32 {
    if is_hw(f, r) { 0 } else { 1 }
}

#[inline]
pub(super) fn count_store_vr(f: Arm64FnMeta, r: u32) -> u32 {
    if is_hw(f, r) { 0 } else { 1 }
}

#[inline]
pub(super) fn dst_vr(f: Arm64FnMeta, r: u32, tmp: u32) -> u32 {
    if is_hw(f, r) { hw_reg(f, r) } else { tmp }
}

#[inline]
pub(super) fn emit_load_vr(out: &mut [u32], pos: &mut usize, f: Arm64FnMeta, r: u32, tmp: u32) -> u32 {
    if is_hw(f, r) {
        return hw_reg(f, r);
    }
    out[*pos] = ldr_uoff(tmp, 19, r - fn_spill_base(f));
    *pos += 1;
    tmp
}

#[inline]
pub(super) fn emit_store_vr(out: &mut [u32], pos: &mut usize, f: Arm64FnMeta, r: u32, val_reg: u32) {
    if !is_hw(f, r) {
        out[*pos] = str_uoff(val_reg, 19, r - fn_spill_base(f));
        *pos += 1;
    }
}

#[inline]
pub(super) fn count_load_fp(f: Arm64FnMeta, r: u32) -> u32 {
    if is_fp_reg(f, r) { 0 } else { count_load_vr(f, r) + 1 }
}

#[inline]
pub(super) fn count_store_fp(f: Arm64FnMeta, r: u32) -> u32 {
    if is_fp_reg(f, r) { 0 } else { 1 + count_store_vr(f, r) }
}

#[inline]
pub(super) fn dst_fp(f: Arm64FnMeta, r: u32, d_tmp: u32) -> u32 {
    if is_fp_reg(f, r) { fp_hw_reg(r) } else { d_tmp }
}

#[inline]
pub(super) fn emit_load_fp(out: &mut [u32], pos: &mut usize, f: Arm64FnMeta, r: u32, d_tmp: u32, gpr_tmp: u32) -> u32 {
    if is_fp_reg(f, r) {
        return fp_hw_reg(r);
    }
    let rb = emit_load_vr(out, pos, f, r, gpr_tmp);
    out[*pos] = fmov_d_x(d_tmp, rb);
    *pos += 1;
    d_tmp
}

#[inline]
pub(super) fn emit_store_fp(out: &mut [u32], pos: &mut usize, f: Arm64FnMeta, r: u32, d_val: u32) {
    if !is_fp_reg(f, r) {
        let ra = dst_vr(f, r, 9);
        out[*pos] = fmov_x_d(ra, d_val);
        *pos += 1;
        emit_store_vr(out, pos, f, r, ra);
    }
}

#[inline]
pub(super) fn cmp_cond_to_a64(c_flags: u32) -> u32 {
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
pub(super) fn cmp_float_jump_cond(c_flags: u32) -> u32 {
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
pub(super) fn is_cmp_jz_cbz(c_u8: u8, b: u32, short_br: bool) -> bool {
    short_br
        && (c_u8 & (CMP_FLAG_FLOAT | CMP_FLAG_IMM_SH12)) == 0
        && (c_u8 & CMP_FLAG_IMM8) != 0
        && b == 0
        && ((c_u8 & 7) == CMP_COND_EQ || (c_u8 & 7) == CMP_COND_NE)
}

#[inline]
pub(super) fn fn_fixed_sp(f: Arm64FnMeta) -> bool {
    !fn_needs_x19(f) && ((f.max_regs & A64_FN_NO_ALLOCA) != 0)
}

#[inline]
pub(super) fn count_prologue(f: Arm64FnMeta) -> u32 {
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
pub(super) fn emit_prologue(out: &mut [u32], mut pos: usize, f: Arm64FnMeta) -> usize {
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
pub(super) fn count_epilogue(f: Arm64FnMeta, op: u8, a: u32) -> u32 {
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
pub(super) fn emit_epilogue(out: &mut [u32], mut pos: usize, f: Arm64FnMeta, op: u8, a: u32) -> usize {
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
pub(super) fn find_fn(fn_metas: &[Arm64FnMeta], gid: u32) -> Option<usize> {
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

pub(super) fn measure_insn(mir_code: &[u64], fn_metas: &[Arm64FnMeta], gid: usize) -> u32 {
    let gid_u32 = gid as u32;
    let total_insns = mir_code.len() as u32;
    let mut count = 0u32;
    let mut f = Arm64FnMeta { pc: 0, code_len: u32::MAX, param_count: 0, max_regs: 256 };
    let mut shrink = false;
    if let Some(fid) = find_fn(fn_metas, gid_u32) {
        f = fn_metas[fid];
        shrink = (f.max_regs & A64_FN_SHRINK_WRAP) != 0;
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
    let fn_end = if f.code_len == u32::MAX { total_insns } else { f.pc + f.code_len };

    count += match op {
        OP_NOP => 1,
        OP_LOAD_IMM => {
            let next_hi = gid_u32 + 1 < fn_end
                && (!shrink || gid_u32 + 1 != f.pc + 2)
                && ((mir_code[gid + 1] & 0xFF) as u8) == OP_LOAD_HI32
                && (((mir_code[gid + 1] >> 8) & 0xFF) as u32) == a;
            if next_hi {
                let hi = (mir_code[gid + 1] >> 32) as u32;
                let bits = (imm as u32 as u64) | ((hi as u64) << 32);
                if is_fp_reg(f, a) {
                    if bits == 0 || encode_f64_imm8(bits).is_some() { 1 } else { count_load_u64(bits) + 1 }
                } else {
                    count_load_u64(bits) + count_store_vr(f, a)
                }
            } else if is_fp_reg(f, a) {
                if imm == 0 { 1 } else { count_load_imm32(imm) + 1 }
            } else {
                count_load_imm32(imm) + count_store_vr(f, a)
            }
        }
        OP_LOAD_HI32 => {
            let prev_imm = gid_u32 > f.pc
                && (!shrink || gid_u32 != f.pc + 2)
                && ((mir_code[gid - 1] & 0xFF) as u8) == OP_LOAD_IMM
                && (((mir_code[gid - 1] >> 8) & 0xFF) as u32) == a;
            if prev_imm { 0 } else { count_load_vr(f, a) + if imm == 0 { 1 } else { 2 } + count_store_vr(f, a) }
        }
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
        | OP_LSHR | OP_BIT_BIC | OP_ADD_SHL => count_load_vr(f, b) + count_load_vr(f, c) + 1 + count_store_vr(f, a),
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
        OP_UDIV_IMM => {
            let (m, sh) = magic_div63(imm as u32);
            count_load_vr(f, b) + count_load_u64(m) + 1 + u32::from(sh != 0) + count_store_vr(f, a)
        }
        OP_UMOD_IMM => {
            let d = (imm as u32).max(3);
            let (m, sh) = magic_div63(d);
            count_load_vr(f, b)
                + count_load_u64(m)
                + 1
                + u32::from(sh != 0)
                + count_load_u32(d)
                + 1
                + count_store_vr(f, a)
        }
        OP_NEG | OP_BIT_NOT | OP_SHL_IMM | OP_SHR_IMM | OP_LSHR_IMM | OP_AND_MASK | OP_ROR_IMM | OP_CLZ | OP_BSWAP => {
            count_load_vr(f, b) + 1 + count_store_vr(f, a)
        }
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
        OP_FADD | OP_FSUB | OP_FMUL | OP_FDIV => count_load_fp(f, b) + count_load_fp(f, c) + 1 + count_store_fp(f, a),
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
        OP_TBZ => {
            let short_tbz = (f.max_regs & A64_FN_SHORT_TBZ) != 0;
            count_load_vr(f, a) + if short_tbz { 1 } else { 2 }
        }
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
        OP_LDP64 => {
            let (fp_a, fp_c) = (is_fp_reg(f, a), is_fp_reg(f, c));
            if fp_a && fp_c {
                count_load_vr(f, b) + 1
            } else if !fp_a && !fp_c {
                count_load_vr(f, b) + 1 + count_store_vr(f, a) + count_store_vr(f, c)
            } else {
                count_load_vr(f, b) + 2 + if fp_a { count_store_vr(f, c) } else { count_store_vr(f, a) }
            }
        }
        OP_STP64 => {
            let (fp_b, fp_c) = (is_fp_reg(f, b), is_fp_reg(f, c));
            if fp_b && fp_c {
                count_load_vr(f, a) + 1
            } else if !fp_b && !fp_c {
                count_load_vr(f, a) + count_load_vr(f, b) + count_load_vr(f, c) + 1
            } else {
                count_load_vr(f, a) + 2 + if fp_b { count_load_vr(f, c) } else { count_load_vr(f, b) }
            }
        }
        OP_LOAD_IDX64 | OP_LOAD_IDX8 => count_load_vr(f, b) + count_load_vr(f, c) + 1 + count_store_vr(f, a),
        OP_STORE_IDX64 => count_load_vr(f, a) + count_load_vr(f, b) + count_load_vr(f, c) + 1,
        OP_STORE_IDX8 => count_load_vr(f, a) + count_load_vr(f, b) + if imm != 0 { 0 } else { count_load_vr(f, c) } + 1,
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
