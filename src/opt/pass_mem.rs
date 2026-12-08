//! Pass 2b (Memory): Load/store address folding, load-store forwarding, and redundant-load CSE (1:1 mirror of `pass_mem_cfg.metal`).

use super::OPT_TRACK_REGS;
use super::analysis::{OptIterState, invalidate_reg};
use super::inline_pass::{is_bit, set_bit, val_bit_width};
use crate::bytecode::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn step_mem(
    scratch_code: &mut [u64],
    base: usize,
    pc: usize,
    mut op: u8,
    mut a: u8,
    mut b: u8,
    mut c: u8,
    mut imm: i32,
    mod_stamp: u16,
    st: &mut OptIterState,
) -> bool {
    // Fold constant-index indexed loads/stores into scaled immediate offset loads/stores
    // (`LDR/STR [base, #off]`), freeing the index register and enabling load/store forwarding.
    if op == OP_LOAD_IDX64 && (c as usize) < OPT_TRACK_REGS && is_bit(&st.const_bits, c as usize) {
        let cv = st.const_val[c as usize];
        if (0..4096).contains(&cv) {
            op = OP_LOAD64;
            imm = (cv * 8) as i32;
            scratch_code[base + pc] = encode_insn(OP_LOAD64, a, b, 0, imm);
        }
    } else if op == OP_STORE_IDX64 && imm == 0 && (b as usize) < OPT_TRACK_REGS && is_bit(&st.const_bits, b as usize) {
        let bv = st.const_val[b as usize];
        if (0..4096).contains(&bv) {
            op = OP_STORE64;
            b = c;
            imm = (bv * 8) as i32;
            scratch_code[base + pc] = encode_insn(OP_STORE64, a, b, 0, imm);
        }
    } else if op == OP_LOAD_IDX8 && (c as usize) < OPT_TRACK_REGS && is_bit(&st.const_bits, c as usize) {
        let cv = st.const_val[c as usize];
        if (0..4096).contains(&cv) {
            op = OP_LOAD8;
            imm = cv as i32;
            scratch_code[base + pc] = encode_insn(OP_LOAD8, a, b, 0, imm);
        }
    } else if op == OP_STORE_IDX8 && (b as usize) < OPT_TRACK_REGS && is_bit(&st.const_bits, b as usize) {
        let bv = st.const_val[b as usize];
        if (0..4096).contains(&bv) {
            op = OP_STORE8;
            if imm != 0 {
                b = 0;
                c = 1;
            } else {
                b = c;
                c = 0;
            }
            imm = bv as i32;
            scratch_code[base + pc] = encode_insn(OP_STORE8, a, b, c, imm);
        }
    }

    if op == OP_LOAD64 {
        let bu = b as usize;
        if bu < OPT_TRACK_REGS
            && is_bit(&st.mem.add_imm_bits, bu)
            && (st.mem.add_imm_src[bu] as usize) < OPT_TRACK_REGS
            && st.last_mod_pc[st.mem.add_imm_src[bu] as usize] == st.mem.add_imm_src_mod[bu]
        {
            let new_off = (imm as i64) + (st.mem.add_imm_off[bu] as i64);
            if (0..32768).contains(&new_off) && (new_off & 7) == 0 {
                b = st.mem.add_imm_src[bu];
                imm = new_off as i32;
                scratch_code[base + pc] = encode_insn(OP_LOAD64, a, b, 0, imm);
            }
        }
        if let Some(prev_r) = st.mem.lookup_load(b, 0xFF, imm, 0) {
            if prev_r == a {
                scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
            } else {
                let pu = prev_r as usize;
                let p_const = pu < OPT_TRACK_REGS && is_bit(&st.const_bits, pu);
                let pv = if p_const { st.const_val[pu] } else { 0 };
                let p_zh = if pu < OPT_TRACK_REGS { st.zero_hi[pu] } else { 0 };
                scratch_code[base + pc] = encode_insn(OP_MOV, a, prev_r, 0, 0);
                invalidate_reg(
                    &mut st.const_bits,
                    &mut st.copy_bits,
                    &st.copy_src,
                    &mut st.ub_bits,
                    &mut st.zero_hi,
                    &mut st.shift_kind,
                    &mut st.add_bits,
                    &mut st.last_mod_pc,
                    &mut st.mem,
                    a,
                    mod_stamp,
                );
                let au = a as usize;
                if au < OPT_TRACK_REGS {
                    if p_const {
                        set_bit(&mut st.const_bits, au);
                        st.const_val[au] = pv;
                        st.zero_hi[au] = val_bit_width(pv);
                    } else if pu < OPT_TRACK_REGS {
                        set_bit(&mut st.copy_bits, au);
                        st.copy_src[au] = prev_r;
                        st.zero_hi[au] = p_zh;
                    }
                }
            }
            return true;
        }
        invalidate_reg(
            &mut st.const_bits,
            &mut st.copy_bits,
            &st.copy_src,
            &mut st.ub_bits,
            &mut st.zero_hi,
            &mut st.shift_kind,
            &mut st.add_bits,
            &mut st.last_mod_pc,
            &mut st.mem,
            a,
            mod_stamp,
        );
        if a != b {
            st.mem.record_load(b, 0xFF, imm, a, 0);
        }
        return true;
    }

    if op == OP_STORE64 {
        let au = a as usize;
        if au < OPT_TRACK_REGS
            && is_bit(&st.mem.add_imm_bits, au)
            && (st.mem.add_imm_src[au] as usize) < OPT_TRACK_REGS
            && st.last_mod_pc[st.mem.add_imm_src[au] as usize] == st.mem.add_imm_src_mod[au]
        {
            let new_off = (imm as i64) + (st.mem.add_imm_off[au] as i64);
            if (0..32768).contains(&new_off) && (new_off & 7) == 0 {
                a = st.mem.add_imm_src[au];
                imm = new_off as i32;
                scratch_code[base + pc] = encode_insn(OP_STORE64, a, b, 0, imm);
            }
        }
        st.mem.clear_loads();
        st.mem.record_load(a, 0xFF, imm, b, 0);
        return true;
    }

    if op == OP_LOAD8 {
        let mut fused_idx8 = false;
        let bu = b as usize;
        if imm == 0 && bu < OPT_TRACK_REGS && is_bit(&st.add_bits, bu) {
            let lhs = st.add_lhs[bu] as usize;
            let rhs = st.add_rhs[bu] as usize;
            if lhs < OPT_TRACK_REGS
                && rhs < OPT_TRACK_REGS
                && st.last_mod_pc[lhs] == st.add_lhs_mod[bu]
                && st.last_mod_pc[rhs] == st.add_rhs_mod[bu]
            {
                scratch_code[base + pc] = encode_insn(OP_LOAD_IDX8, a, lhs as u8, rhs as u8, 0);
                fused_idx8 = true;
            }
        }
        if !fused_idx8 {
            if bu < OPT_TRACK_REGS
                && is_bit(&st.mem.add_imm_bits, bu)
                && (st.mem.add_imm_src[bu] as usize) < OPT_TRACK_REGS
                && st.last_mod_pc[st.mem.add_imm_src[bu] as usize] == st.mem.add_imm_src_mod[bu]
            {
                let new_off = (imm as i64) + (st.mem.add_imm_off[bu] as i64);
                if (0..4096).contains(&new_off) {
                    b = st.mem.add_imm_src[bu];
                    imm = new_off as i32;
                    scratch_code[base + pc] = encode_insn(OP_LOAD8, a, b, 0, imm);
                }
            }
            if let Some(prev_r) = st.mem.lookup_load(b, 0xFF, imm, 1) {
                if prev_r == a {
                    scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                } else {
                    let pu = prev_r as usize;
                    let p_const = pu < OPT_TRACK_REGS && is_bit(&st.const_bits, pu);
                    let pv = if p_const { st.const_val[pu] & 0xFF } else { 0 };
                    scratch_code[base + pc] = encode_insn(OP_MOV, a, prev_r, 0, 0);
                    invalidate_reg(
                        &mut st.const_bits,
                        &mut st.copy_bits,
                        &st.copy_src,
                        &mut st.ub_bits,
                        &mut st.zero_hi,
                        &mut st.shift_kind,
                        &mut st.add_bits,
                        &mut st.last_mod_pc,
                        &mut st.mem,
                        a,
                        mod_stamp,
                    );
                    let au = a as usize;
                    if au < OPT_TRACK_REGS {
                        if p_const {
                            set_bit(&mut st.const_bits, au);
                            st.const_val[au] = pv;
                            st.zero_hi[au] = val_bit_width(pv);
                        } else {
                            if pu < OPT_TRACK_REGS {
                                set_bit(&mut st.copy_bits, au);
                                st.copy_src[au] = prev_r;
                            }
                            st.zero_hi[au] = 8;
                        }
                    }
                }
                return true;
            }
        }
        invalidate_reg(
            &mut st.const_bits,
            &mut st.copy_bits,
            &st.copy_src,
            &mut st.ub_bits,
            &mut st.zero_hi,
            &mut st.shift_kind,
            &mut st.add_bits,
            &mut st.last_mod_pc,
            &mut st.mem,
            a,
            mod_stamp,
        );
        if (a as usize) < OPT_TRACK_REGS {
            st.zero_hi[a as usize] = 8;
        }
        if !fused_idx8 && a != b {
            st.mem.record_load(b, 0xFF, imm, a, 1);
        }
        return true;
    }

    if op == OP_STORE8 {
        let mut fused_idx8 = false;
        let au = a as usize;
        let b_zero = c != 0
            || ((b as usize) < OPT_TRACK_REGS
                && ((is_bit(&st.const_bits, b as usize) && st.const_val[b as usize] == 0)
                    || (is_bit(&st.single_const_bits, b as usize) && st.single_const_val[b as usize] == 0)));
        if imm == 0 && au < OPT_TRACK_REGS && is_bit(&st.add_bits, au) {
            let lhs = st.add_lhs[au] as usize;
            let rhs = st.add_rhs[au] as usize;
            if lhs < OPT_TRACK_REGS
                && rhs < OPT_TRACK_REGS
                && st.last_mod_pc[lhs] == st.add_lhs_mod[au]
                && st.last_mod_pc[rhs] == st.add_rhs_mod[au]
            {
                scratch_code[base + pc] =
                    encode_insn(OP_STORE_IDX8, lhs as u8, rhs as u8, if b_zero { 0 } else { b }, i32::from(b_zero));
                fused_idx8 = true;
            }
        }
        if !fused_idx8 {
            let mut rewrite_s8 = false;
            if c == 0 && b_zero {
                b = 0;
                c = 1;
                rewrite_s8 = true;
            }
            if au < OPT_TRACK_REGS
                && is_bit(&st.mem.add_imm_bits, au)
                && (st.mem.add_imm_src[au] as usize) < OPT_TRACK_REGS
                && st.last_mod_pc[st.mem.add_imm_src[au] as usize] == st.mem.add_imm_src_mod[au]
            {
                let new_off = (imm as i64) + (st.mem.add_imm_off[au] as i64);
                if (0..4096).contains(&new_off) {
                    a = st.mem.add_imm_src[au];
                    imm = new_off as i32;
                    rewrite_s8 = true;
                }
            }
            if rewrite_s8 {
                scratch_code[base + pc] = encode_insn(OP_STORE8, a, b, c, imm);
            }
        }
        st.mem.clear_loads();
        if !fused_idx8
            && c == 0
            && (b as usize) < OPT_TRACK_REGS
            && st.zero_hi[b as usize] > 0
            && st.zero_hi[b as usize] <= 8
        {
            st.mem.record_load(a, 0xFF, imm, b, 1);
        }
        return true;
    }

    if op == OP_STORE_IDX64 || op == OP_STORE_IDX8 {
        if imm == 0
            && (c as usize) < OPT_TRACK_REGS
            && ((is_bit(&st.const_bits, c as usize) && st.const_val[c as usize] == 0)
                || (is_bit(&st.single_const_bits, c as usize) && st.single_const_val[c as usize] == 0))
        {
            scratch_code[base + pc] = encode_insn(op, a, b, 0, 1);
        }
        st.mem.clear_loads();
        return true;
    }

    if op == OP_LOAD_IDX64 || op == OP_LOAD_IDX8 {
        let kind = if op == OP_LOAD_IDX64 { 2u8 } else { 3u8 };
        let (sym_i, sym_off) = st.mem.resolve_sym_idx(&st.last_mod_pc, c);
        if let Some(prev_r) = st.mem.lookup_load(b, sym_i, sym_off, kind) {
            if prev_r == a {
                scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
            } else {
                let pu = prev_r as usize;
                let p_const = pu < OPT_TRACK_REGS && is_bit(&st.const_bits, pu);
                let pv = if p_const { if kind == 3 { st.const_val[pu] & 0xFF } else { st.const_val[pu] } } else { 0 };
                let p_zh = if pu < OPT_TRACK_REGS { st.zero_hi[pu] } else { 0 };
                scratch_code[base + pc] = encode_insn(OP_MOV, a, prev_r, 0, 0);
                invalidate_reg(
                    &mut st.const_bits,
                    &mut st.copy_bits,
                    &st.copy_src,
                    &mut st.ub_bits,
                    &mut st.zero_hi,
                    &mut st.shift_kind,
                    &mut st.add_bits,
                    &mut st.last_mod_pc,
                    &mut st.mem,
                    a,
                    mod_stamp,
                );
                let au = a as usize;
                if au < OPT_TRACK_REGS {
                    if p_const {
                        set_bit(&mut st.const_bits, au);
                        st.const_val[au] = pv;
                        st.zero_hi[au] = val_bit_width(pv);
                    } else {
                        if pu < OPT_TRACK_REGS {
                            set_bit(&mut st.copy_bits, au);
                            st.copy_src[au] = prev_r;
                        }
                        st.zero_hi[au] = if kind == 3 { 8 } else { p_zh };
                    }
                }
            }
            return true;
        }
        invalidate_reg(
            &mut st.const_bits,
            &mut st.copy_bits,
            &st.copy_src,
            &mut st.ub_bits,
            &mut st.zero_hi,
            &mut st.shift_kind,
            &mut st.add_bits,
            &mut st.last_mod_pc,
            &mut st.mem,
            a,
            mod_stamp,
        );
        if kind == 3 && (a as usize) < OPT_TRACK_REGS {
            st.zero_hi[a as usize] = 8;
        }
        if a != b && a != sym_i {
            st.mem.record_load(b, sym_i, sym_off, a, kind);
        }
        return true;
    }

    if op == OP_LDP64 {
        invalidate_reg(
            &mut st.const_bits,
            &mut st.copy_bits,
            &st.copy_src,
            &mut st.ub_bits,
            &mut st.zero_hi,
            &mut st.shift_kind,
            &mut st.add_bits,
            &mut st.last_mod_pc,
            &mut st.mem,
            a,
            mod_stamp,
        );
        invalidate_reg(
            &mut st.const_bits,
            &mut st.copy_bits,
            &st.copy_src,
            &mut st.ub_bits,
            &mut st.zero_hi,
            &mut st.shift_kind,
            &mut st.add_bits,
            &mut st.last_mod_pc,
            &mut st.mem,
            c,
            mod_stamp,
        );
        return true;
    }

    if op == OP_STP64 {
        st.mem.clear_loads();
        return true;
    }
    false
}
