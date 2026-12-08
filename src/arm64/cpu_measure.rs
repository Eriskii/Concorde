//! CPU reference Pass A: exact AArch64 word count per MIR instruction (1:1 mirror of `measure.metal`).

use super::cpu_frame::*;
use super::enc::encode_f64_imm8;
use super::{A64_FN_LEAF_FAST, A64_FN_SHORT_TBZ, A64_FN_SHRINK_WRAP, A64_SHORT_FN_MAX, Arm64FnMeta, RT_NUM_BUILTINS};
use crate::bytecode::*;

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
        | OP_LSHR | OP_BIT_BIC | OP_ADD_SHL | OP_XOR_SHIFT => {
            count_load_vr(f, b) + count_load_vr(f, c) + 1 + count_store_vr(f, a)
        }
        OP_CINC => count_load_vr(f, b) + count_load_vr(f, c) + 2 + count_store_vr(f, a),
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
                count_load_fp(f, lhs) + if (fl & (CMP_FLAG_IMM8 as u32)) != 0 { 0 } else { count_load_fp(f, rhs) } + 1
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
                let rhs_w = if (c_u8 & CMP_FLAG_IMM8) != 0 { 0 } else { count_load_fp(f, b) };
                count_load_fp(f, a) + rhs_w + 1 + if short_br { 1 } else { 2 }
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
            if is_scaled_uoff64(imm) || is_simm9(imm) {
                count_load_vr(f, b) + 1 + dst_w
            } else {
                let rb = if is_hw(f, b) { hw_reg(f, b) } else { 9 };
                count_load_vr(f, b) + count_add_imm32_reg(9, rb, imm) + 1 + dst_w
            }
        }
        OP_STORE64 => {
            let val_w = if is_fp_reg(f, b) { 0 } else { count_load_vr(f, b) };
            if is_scaled_uoff64(imm) || is_simm9(imm) {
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
        OP_STORE_IDX64 | OP_STORE_IDX8 => {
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
            if is_uoff8(imm) || is_simm9(imm) {
                count_load_vr(f, b) + 1 + count_store_vr(f, a)
            } else {
                let rb = if is_hw(f, b) { hw_reg(f, b) } else { 9 };
                count_load_vr(f, b) + count_add_imm32_reg(9, rb, imm) + 1 + count_store_vr(f, a)
            }
        }
        OP_STORE8 => {
            let val_w = if c != 0 { 0 } else { count_load_vr(f, b) };
            if is_uoff8(imm) || is_simm9(imm) {
                count_load_vr(f, a) + val_w + 1
            } else {
                let ra = if is_hw(f, a) { hw_reg(f, a) } else { 9 };
                count_load_vr(f, a) + count_add_imm32_reg(9, ra, imm) + val_w + 1
            }
        }
        OP_RODATA_ADDR => 4 + count_store_vr(f, a),
        OP_TRAP | _ => 1,
    };
    count
}
