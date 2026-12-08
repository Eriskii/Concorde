//! CPU reference Pass C `emit_insn` machine-code emitter & branch/call relocator (1:1 mirror of `emit.metal`).

use super::cpu_frame::*;
use super::enc::*;
use super::{
    A64_FN_LEAF_FAST, A64_FN_SHORT_TBZ, A64_FN_SHRINK_WRAP, A64_SHORT_FN_MAX, Arm64FnMeta, RT_NUM_BUILTINS,
    RT_STUB_WORDS, rodata_word, rt_table_word,
};
use crate::bytecode::*;

pub(super) fn emit_insn(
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
    let mut shrink = false;

    if let Some(fid) = find_fn(fn_metas, gid_u32) {
        f = fn_metas[fid];
        shrink = (f.max_regs & A64_FN_SHRINK_WRAP) != 0;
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
    let fn_end = if f.code_len == u32::MAX { total_insns } else { f.pc + f.code_len };

    match op {
        OP_NOP => {
            out[pos] = nop();
            pos += 1;
        }
        OP_LOAD_IMM => {
            let next_hi = gid_u32 + 1 < fn_end
                && (!shrink || gid_u32 + 1 != f.pc + 2)
                && ((mir_code[gid + 1] & 0xFF) as u8) == OP_LOAD_HI32
                && (((mir_code[gid + 1] >> 8) & 0xFF) as u32) == a;
            if next_hi {
                let hi = (mir_code[gid + 1] >> 32) as u32;
                let bits = (imm as u32 as u64) | ((hi as u64) << 32);
                if is_fp_reg(f, a) {
                    let da = fp_hw_reg(a);
                    if bits == 0 {
                        out[pos] = fmov_d_x(da, 31);
                        pos += 1;
                    } else if let Some(imm8) = encode_f64_imm8(bits) {
                        out[pos] = fmov_d_imm(da, imm8 as u32);
                        pos += 1;
                    } else {
                        pos = emit_load_u64(out, pos, 9, bits);
                        out[pos] = fmov_d_x(da, 9);
                        pos += 1;
                    }
                } else {
                    let ra = dst_vr(f, a, 9);
                    pos = emit_load_u64(out, pos, ra, bits);
                    emit_store_vr(out, &mut pos, f, a, ra);
                }
            } else if is_fp_reg(f, a) {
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
            let prev_imm = gid_u32 > f.pc
                && (!shrink || gid_u32 != f.pc + 2)
                && ((mir_code[gid - 1] & 0xFF) as u8) == OP_LOAD_IMM
                && (((mir_code[gid - 1] >> 8) & 0xFF) as u32) == a;
            if !prev_imm {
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
        | OP_LSHR | OP_BIT_BIC | OP_ADD_SHL => {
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
                OP_BIT_BIC => bic_reg(ra, rb, rc),
                OP_ADD_SHL => {
                    let sh = (imm as u32) & 63;
                    if ((imm as u32) & 0x100) != 0 { sub_reg_lsl(ra, rb, rc, sh) } else { add_reg_lsl(ra, rb, rc, sh) }
                }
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
                    out[pos] =
                        if (fl & (CMP_FLAG_IMM_SH12 as u32)) != 0 { cmp_imm_sh12(rl, rhs) } else { cmp_imm(rl, rhs) };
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
        OP_UDIV_IMM => {
            let (m, sh) = magic_div63(imm as u32);
            let rb = emit_load_vr(out, &mut pos, f, b, 9);
            let ra = dst_vr(f, a, 9);
            pos = emit_load_u64(out, pos, 10, m);
            out[pos] = umulh(ra, rb, 10);
            pos += 1;
            if sh != 0 {
                out[pos] = lsr_imm(ra, ra, sh);
                pos += 1;
            }
            emit_store_vr(out, &mut pos, f, a, ra);
        }
        OP_UMOD_IMM => {
            let d = (imm as u32).max(3);
            let (m, sh) = magic_div63(d);
            let rb = emit_load_vr(out, &mut pos, f, b, 9);
            let ra = dst_vr(f, a, 9);
            pos = emit_load_u64(out, pos, 10, m);
            out[pos] = umulh(11, rb, 10);
            pos += 1;
            if sh != 0 {
                out[pos] = lsr_imm(11, 11, sh);
                pos += 1;
            }
            pos = emit_load_u32(out, pos, 10, d);
            out[pos] = msub(ra, 11, 10, rb);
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
        OP_TBZ => {
            let ra = emit_load_vr(out, &mut pos, f, a, 9);
            let bit = b & 63;
            let short_tbz = (f.max_regs & A64_FN_SHORT_TBZ) != 0;
            let target_mir_s = (gid_u32 as i32).wrapping_add(imm);
            let mut target_word = pos as u32;
            if target_mir_s >= 0 && (target_mir_s as u32) < total_insns {
                let target_mir = target_mir_s as u32;
                target_word = offsets[target_mir as usize];
                if target_mir == fn_pc {
                    target_word += fn_prolog_len;
                }
            }
            if short_tbz {
                let rel = (target_word as i32) - (pos as i32);
                out[pos] = if c != 0 { tbnz(ra, bit, rel) } else { tbz(ra, bit, rel) };
                pos += 1;
            } else {
                out[pos] = if c != 0 { tbz(ra, bit, 2) } else { tbnz(ra, bit, 2) };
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
                        out[pos] = if (c_u8 & CMP_FLAG_IMM_SH12) != 0 { cmp_imm_sh12(ra, b) } else { cmp_imm(ra, b) };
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
