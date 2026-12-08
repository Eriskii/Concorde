//! CPU reference Pass C emitter for memory, bit-manipulation, alloca, extern-call, and rodata opcodes
//! (1:1 mirror of the corresponding `emit.metal` switch arms).

use super::cpu_frame::*;
use super::enc::*;
use super::{Arm64FnMeta, RT_NUM_BUILTINS, RT_STUB_WORDS, rodata_word, rt_table_word};
use crate::bytecode::*;

pub(super) fn emit_mem_and_misc_insn(
    out: &mut [u32],
    mut pos: usize,
    f: Arm64FnMeta,
    op: u8,
    a: u32,
    b: u32,
    c: u32,
    imm: i32,
) -> usize {
    match op {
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
                } else if is_simm9(imm) {
                    let rb = emit_load_vr(out, &mut pos, f, b, 9);
                    out[pos] = ldur_d(da, rb, imm);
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
            } else if is_simm9(imm) {
                let rb = emit_load_vr(out, &mut pos, f, b, 9);
                let ra = dst_vr(f, a, 9);
                out[pos] = ldur(ra, rb, imm);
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
                } else if is_simm9(imm) {
                    let ra = emit_load_vr(out, &mut pos, f, a, 9);
                    out[pos] = stur_d(db, ra, imm);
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
            } else if is_simm9(imm) {
                let ra = emit_load_vr(out, &mut pos, f, a, 9);
                let rb = emit_load_vr(out, &mut pos, f, b, 10);
                out[pos] = stur(rb, ra, imm);
                pos += 1;
            } else {
                let ra = emit_load_vr(out, &mut pos, f, a, 9);
                pos = emit_add_imm32_reg(out, pos, 9, ra, 10, imm);
                let rb = emit_load_vr(out, &mut pos, f, b, 10);
                out[pos] = str_uoff(rb, 9, 0);
                pos += 1;
            }
        }
        OP_LDP64 => {
            let rb = emit_load_vr(out, &mut pos, f, b, 11);
            let slot = (imm >> 3) as i32;
            let (fp_a, fp_c) = (is_fp_reg(f, a), is_fp_reg(f, c));
            if fp_a && fp_c {
                out[pos] = ldp_d_off(fp_hw_reg(a), fp_hw_reg(c), rb, slot);
                pos += 1;
            } else if !fp_a && !fp_c {
                let ra = dst_vr(f, a, 9);
                let rc = dst_vr(f, c, 10);
                out[pos] = ldp_off(ra, rc, rb, slot);
                pos += 1;
                emit_store_vr(out, &mut pos, f, a, ra);
                emit_store_vr(out, &mut pos, f, c, rc);
            } else if fp_a {
                out[pos] = ldr_d_uoff(fp_hw_reg(a), rb, slot as u32);
                pos += 1;
                let rc = dst_vr(f, c, 10);
                out[pos] = ldr_uoff(rc, rb, (slot as u32) + 1);
                pos += 1;
                emit_store_vr(out, &mut pos, f, c, rc);
            } else {
                let ra = dst_vr(f, a, 9);
                out[pos] = ldr_uoff(ra, rb, slot as u32);
                pos += 1;
                out[pos] = ldr_d_uoff(fp_hw_reg(c), rb, (slot as u32) + 1);
                pos += 1;
                emit_store_vr(out, &mut pos, f, a, ra);
            }
        }
        OP_STP64 => {
            let ra = emit_load_vr(out, &mut pos, f, a, 11);
            let slot = (imm >> 3) as i32;
            let (fp_b, fp_c) = (is_fp_reg(f, b), is_fp_reg(f, c));
            if fp_b && fp_c {
                out[pos] = stp_d_off(fp_hw_reg(b), fp_hw_reg(c), ra, slot);
                pos += 1;
            } else if !fp_b && !fp_c {
                let rb = emit_load_vr(out, &mut pos, f, b, 9);
                let rc = emit_load_vr(out, &mut pos, f, c, 10);
                out[pos] = stp_off(rb, rc, ra, slot);
                pos += 1;
            } else if fp_b {
                let rc = emit_load_vr(out, &mut pos, f, c, 10);
                out[pos] = str_d_uoff(fp_hw_reg(b), ra, slot as u32);
                pos += 1;
                out[pos] = str_uoff(rc, ra, (slot as u32) + 1);
                pos += 1;
            } else {
                let rb = emit_load_vr(out, &mut pos, f, b, 9);
                out[pos] = str_uoff(rb, ra, slot as u32);
                pos += 1;
                out[pos] = str_d_uoff(fp_hw_reg(c), ra, (slot as u32) + 1);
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
            let rc = if imm != 0 { 31 } else { emit_load_vr(out, &mut pos, f, c, 11) };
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
            } else if is_simm9(imm) {
                let rb = emit_load_vr(out, &mut pos, f, b, 9);
                let ra = dst_vr(f, a, 9);
                out[pos] = ldurb(ra, rb, imm);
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
                let rb = if c != 0 { 31 } else { emit_load_vr(out, &mut pos, f, b, 10) };
                out[pos] = strb_uoff(rb, ra, imm as u32);
                pos += 1;
            } else if is_simm9(imm) {
                let ra = emit_load_vr(out, &mut pos, f, a, 9);
                let rb = if c != 0 { 31 } else { emit_load_vr(out, &mut pos, f, b, 10) };
                out[pos] = sturb(rb, ra, imm);
                pos += 1;
            } else {
                let ra = emit_load_vr(out, &mut pos, f, a, 9);
                pos = emit_add_imm32_reg(out, pos, 9, ra, 10, imm);
                let rb = if c != 0 { 31 } else { emit_load_vr(out, &mut pos, f, b, 10) };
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
        OP_XOR_SHIFT => {
            let rb = emit_load_vr(out, &mut pos, f, b, 9);
            let rc = emit_load_vr(out, &mut pos, f, c, 10);
            let ra = dst_vr(f, a, 9);
            let u = imm as u32;
            let st = (u >> 6) & 3;
            let is32 = ((u >> 8) & 1) != 0;
            out[pos] = eor_shift_reg(ra, rb, rc, st, u & 63, is32);
            pos += 1;
            emit_store_vr(out, &mut pos, f, a, ra);
        }
        OP_CINC => {
            let rb = emit_load_vr(out, &mut pos, f, b, 9);
            let rc = emit_load_vr(out, &mut pos, f, c, 10);
            let ra = dst_vr(f, a, 9);
            out[pos] = cmp_imm(rc, 0);
            pos += 1;
            out[pos] = csinc(ra, rb, rb, if imm != 0 { COND_NE } else { COND_EQ });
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
