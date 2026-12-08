//! Pass 2b (CFG/BCE/If-Conv) + 2c (DCE): Branch fusion, diamond/tail-return if-conversion, BCE, and DCE.

use super::OPT_TRACK_REGS;
use super::analysis::{
    OptIterState, cmp_op_to_cond, count_uses, fcmp_op_to_cond, insn_def, invalidate_reg, is_dead_from, is_pure_def,
    match_select_diamond, resolve_copy, swap_cmp_cond, try_cmp_jz_imm,
};
use super::inline_pass::{is_bit, set_bit, val_bit_width};
use crate::bytecode::*;

#[inline]
fn is_const_fp_zero(st: &OptIterState, r: u8) -> bool {
    let ru = r as usize;
    ru < OPT_TRACK_REGS
        && ((is_bit(&st.const_bits, ru) && (st.const_val[ru] == 0 || st.const_val[ru] == i64::MIN))
            || (is_bit(&st.single_const_bits, ru) && st.single_const_val[ru] == 0))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn step_cfg(
    scratch_code: &mut [u64],
    base: usize,
    n: usize,
    pc_ref: &mut usize,
    op: u8,
    a: u8,
    b: u8,
    c: u8,
    imm: i32,
    w: u64,
    mod_stamp: u16,
    st: &mut OptIterState,
) -> bool {
    let pc = *pc_ref;
    if op == OP_CMP_JZ {
        // Opt v13-E: Fold float `OP_CMP_JZ` against constant `±0.0` into 1-insn ARM64 `FCMP Dn, #0.0`.
        if (c & CMP_FLAG_FLOAT) != 0 && (c & CMP_FLAG_IMM8) == 0 {
            if is_const_fp_zero(st, b) {
                scratch_code[base + pc] = encode_insn(OP_CMP_JZ, a, 0, c | CMP_FLAG_IMM8, imm);
                return false;
            } else if is_const_fp_zero(st, a) {
                let nc = (c & !7) | swap_cmp_cond(c & 7) | CMP_FLAG_IMM8;
                scratch_code[base + pc] = encode_insn(OP_CMP_JZ, b, 0, nc, imm);
                return false;
            }
        }
        // Branchless if-conversion: `CMP_JZ !(a != #0 | a == #0) -> tgt` wrapping a single
        // `ADD_IMM rd, rd, ±1` (ignoring intervening OP_NOPs) becomes `BOOL_NORM/NOT; ADD/SUB`!
        if imm >= 2
            && (pc as i32) + imm <= n as i32
            && (c & CMP_FLAG_FLOAT) == 0
            && (c & CMP_FLAG_IMM8) != 0
            && (c & CMP_FLAG_IMM_SH12) == 0
            && b == 0
            && ((c & 7) == CMP_COND_NE || (c & 7) == CMP_COND_EQ)
        {
            let tgt = ((pc as i32) + imm) as usize;
            let mut body_pc = pc + 1;
            while body_pc < tgt
                && (scratch_code[base + body_pc] & 0xFF) as u8 == OP_NOP
                && !is_bit(&st.target_bits, body_pc)
            {
                body_pc += 1;
            }
            let mut tail_all_nop = body_pc < tgt && !is_bit(&st.target_bits, body_pc);
            if tail_all_nop {
                for q in (body_pc + 1)..tgt {
                    if (scratch_code[base + q] & 0xFF) as u8 != OP_NOP || is_bit(&st.target_bits, q) {
                        tail_all_nop = false;
                        break;
                    }
                }
            }
            if tail_all_nop {
                let (nop, na, nb, _, nimm) = decode_insn(scratch_code[base + body_pc]);
                if nop == OP_ADD_IMM
                    && na == nb
                    && na != a
                    && (nimm == 1 || nimm == -1)
                    && (st.use_cnt[a as usize] == 1 || is_dead_from(scratch_code, base, n, &st.leader_bits, tgt, a))
                {
                    let inc_nz = ((c & 7) == CMP_COND_NE) != ((c & CMP_FLAG_JNZ) != 0);
                    let a_is_bool = (a as usize) < OPT_TRACK_REGS && st.zero_hi[a as usize] == 1;
                    if nimm == 1 && !(inc_nz && a_is_bool) {
                        scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                        scratch_code[base + body_pc] = encode_insn(OP_CINC, na, na, a, if inc_nz { 0 } else { 1 });
                    } else {
                        if inc_nz {
                            scratch_code[base + pc] = if a_is_bool {
                                encode_insn(OP_NOP, 0, 0, 0, 0)
                            } else {
                                encode_insn(OP_BOOL_NORM, a, a, 0, 0)
                            };
                        } else {
                            scratch_code[base + pc] = encode_insn(OP_NOT, a, a, 0, 0);
                        }
                        scratch_code[base + body_pc] =
                            encode_insn(if nimm == 1 { OP_ADD } else { OP_SUB }, na, na, a, 0);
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
                            st.zero_hi[a as usize] = 1;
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
                        na,
                        (body_pc + 1) as u16,
                    );
                    *pc_ref = tgt;
                    return true;
                }
            }
        }
        if (c & (CMP_FLAG_FLOAT | CMP_FLAG_JNZ)) == 0 && (c & CMP_FLAG_UNSIGNED) != 0 {
            let cc_k = c & 7;
            if cc_k == CMP_COND_LT && (c & CMP_FLAG_IMM8) == 0 {
                st.mem.record_chk(a, 0, b, 0, 0);
            }
            if (a as usize) < OPT_TRACK_REGS && (cc_k == CMP_COND_LT || cc_k == CMP_COND_LE) {
                let kval = if (c & CMP_FLAG_IMM8) != 0 {
                    Some(if (c & CMP_FLAG_IMM_SH12) != 0 { (b as u64) << 12 } else { b as u64 })
                } else if (b as usize) < OPT_TRACK_REGS
                    && is_bit(&st.const_bits, b as usize)
                    && st.const_val[b as usize] >= 0
                {
                    Some(st.const_val[b as usize] as u64)
                } else if (b as usize) < OPT_TRACK_REGS && is_bit(&st.single_const_bits, b as usize) {
                    Some(st.single_const_val[b as usize])
                } else {
                    None
                };
                if let Some(k) = kval {
                    if k < 0x7FFF_FFFF {
                        let excl = if cc_k == CMP_COND_LT { k } else { k + 1 };
                        if !is_bit(&st.ub_bits, a as usize) || excl < st.ub_excl[a as usize] {
                            set_bit(&mut st.ub_bits, a as usize);
                            st.ub_excl[a as usize] = excl;
                        }
                    }
                }
            }
        }
        return false;
    }

    if (op >= OP_EQ && op <= OP_GE) || (op >= OP_ULT && op <= OP_UGE) {
        let bc = (b as usize) < OPT_TRACK_REGS && is_bit(&st.const_bits, b as usize);
        let cc = (c as usize) < OPT_TRACK_REGS && is_bit(&st.const_bits, c as usize);
        let bv = if bc { st.const_val[b as usize] } else { 0 };
        let cv = if cc { st.const_val[c as usize] } else { 0 };

        let mut next_pc = pc + 1;
        while next_pc < n && (scratch_code[base + next_pc] & 0xFF) as u8 == OP_NOP && !is_bit(&st.leader_bits, next_pc)
        {
            next_pc += 1;
        }
        if next_pc < n && !is_bit(&st.leader_bits, next_pc) {
            let (nop, na, _, _, jrel) = decode_insn(scratch_code[base + next_pc]);
            if (nop == OP_JZ || nop == OP_JNZ)
                && na == a
                && match_select_diamond(scratch_code, base, n, &st.target_bits, next_pc).is_none()
            {
                let jtgt = (next_pc as i32) + jrel;
                let dead_after = st.use_cnt[a as usize] == 1
                    || (jtgt >= 0
                        && (jtgt as usize) < n
                        && is_dead_from(scratch_code, base, n, &st.leader_bits, next_pc + 1, a)
                        && is_dead_from(scratch_code, base, n, &st.leader_bits, jtgt as usize, a));
                if dead_after {
                    let mut cond = cmp_op_to_cond(op);
                    if nop == OP_JNZ {
                        cond ^= 1;
                    }
                    let (f_a, f_b, f_c) = if let Some((ib, fc)) = if cc { try_cmp_jz_imm(cond, cv) } else { None } {
                        (b, ib, fc)
                    } else if let Some((ib, fc)) = if bc { try_cmp_jz_imm(swap_cmp_cond(cond), bv) } else { None } {
                        (c, ib, fc)
                    } else {
                        (b, c, cond)
                    };
                    scratch_code[base + next_pc] = encode_insn(OP_CMP_JZ, f_a, f_b, f_c, jrel);
                    scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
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
                    if (f_c & CMP_FLAG_UNSIGNED) != 0 {
                        let cc_k = f_c & 7;
                        if cc_k == CMP_COND_LT && (f_c & CMP_FLAG_IMM8) == 0 {
                            st.mem.record_chk(f_a, 0, f_b, 0, 0);
                        }
                        if (f_a as usize) < OPT_TRACK_REGS && (cc_k == CMP_COND_LT || cc_k == CMP_COND_LE) {
                            let kval = if (f_c & CMP_FLAG_IMM8) != 0 {
                                Some(if (f_c & CMP_FLAG_IMM_SH12) != 0 { (f_b as u64) << 12 } else { f_b as u64 })
                            } else if (f_b as usize) < OPT_TRACK_REGS
                                && is_bit(&st.const_bits, f_b as usize)
                                && st.const_val[f_b as usize] >= 0
                            {
                                Some(st.const_val[f_b as usize] as u64)
                            } else if (f_b as usize) < OPT_TRACK_REGS && is_bit(&st.single_const_bits, f_b as usize) {
                                Some(st.single_const_val[f_b as usize])
                            } else {
                                None
                            };
                            if let Some(k) = kval {
                                if k < 0x7FFF_FFFF {
                                    let excl = if cc_k == CMP_COND_LT { k } else { k + 1 };
                                    if !is_bit(&st.ub_bits, f_a as usize) || excl < st.ub_excl[f_a as usize] {
                                        set_bit(&mut st.ub_bits, f_a as usize);
                                        st.ub_excl[f_a as usize] = excl;
                                    }
                                }
                            }
                        }
                    }
                    *pc_ref = next_pc + 1;
                    return true;
                }
            } else if nop == OP_SELECT && !(bc && cc) {
                let (_, sa, sb, sc, simm) = decode_insn(scratch_code[base + next_pc]);
                let scond = (simm as u32 & 0xFF) as u8;
                if scond == a && sb != a && sc != a {
                    let dead_after = st.use_cnt[a as usize] == 1
                        || (next_pc + 1 < n && is_dead_from(scratch_code, base, n, &st.leader_bits, next_pc + 1, a));
                    if dead_after {
                        let cond = cmp_op_to_cond(op);
                        let (f_lhs, f_rhs, f_fl) = if let Some((ib, fc)) =
                            if cc { try_cmp_jz_imm(cond, cv) } else { None }
                        {
                            (b, ib, fc)
                        } else if let Some((ib, fc)) = if bc { try_cmp_jz_imm(swap_cmp_cond(cond), bv) } else { None } {
                            (c, ib, fc)
                        } else {
                            (b, c, cond)
                        };
                        let packed = (f_lhs as i32) | ((f_rhs as i32) << 8) | ((f_fl as i32) << 16);
                        scratch_code[base + next_pc] = encode_insn(OP_CMP_SELECT, sa, sb, sc, packed);
                        scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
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
                        *pc_ref = next_pc;
                        return true;
                    }
                }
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
        if bc && cc {
            let bu = bv as u64;
            let cu = cv as u64;
            let rv = match op {
                OP_EQ => i64::from(bv == cv),
                OP_NE => i64::from(bv != cv),
                OP_LT => i64::from(bv < cv),
                OP_LE => i64::from(bv <= cv),
                OP_GT => i64::from(bv > cv),
                OP_GE => i64::from(bv >= cv),
                OP_ULT => i64::from(bu < cu),
                OP_ULE => i64::from(bu <= cu),
                OP_UGT => i64::from(bu > cu),
                _ => i64::from(bu >= cu),
            };
            scratch_code[base + pc] = encode_insn(OP_LOAD_IMM, a, 0, 0, rv as i32);
            if (a as usize) < OPT_TRACK_REGS {
                set_bit(&mut st.const_bits, a as usize);
                st.const_val[a as usize] = rv;
                st.zero_hi[a as usize] = 1;
            }
        } else if (a as usize) < OPT_TRACK_REGS {
            st.zero_hi[a as usize] = 1;
        }
        return false;
    }

    if (OP_FEQ..=OP_FGE).contains(&op) {
        let mut next_pc = pc + 1;
        while next_pc < n && (scratch_code[base + next_pc] & 0xFF) as u8 == OP_NOP && !is_bit(&st.leader_bits, next_pc)
        {
            next_pc += 1;
        }
        if next_pc < n && !is_bit(&st.leader_bits, next_pc) {
            let (nop, na, _, _, jrel) = decode_insn(scratch_code[base + next_pc]);
            if (nop == OP_JZ || nop == OP_JNZ)
                && na == a
                && match_select_diamond(scratch_code, base, n, &st.target_bits, next_pc).is_none()
            {
                let jtgt = (next_pc as i32) + jrel;
                let dead_after = st.use_cnt[a as usize] == 1
                    || (jtgt >= 0
                        && (jtgt as usize) < n
                        && is_dead_from(scratch_code, base, n, &st.leader_bits, next_pc + 1, a)
                        && is_dead_from(scratch_code, base, n, &st.leader_bits, jtgt as usize, a));
                if dead_after {
                    let (flhs, frhs, fcc, fimm) = if is_const_fp_zero(st, c) {
                        (b, 0, fcmp_op_to_cond(op), CMP_FLAG_IMM8)
                    } else if is_const_fp_zero(st, b) {
                        (c, 0, swap_cmp_cond(fcmp_op_to_cond(op)), CMP_FLAG_IMM8)
                    } else {
                        (b, c, fcmp_op_to_cond(op), 0)
                    };
                    let fcond = fcc | CMP_FLAG_FLOAT | fimm | if nop == OP_JNZ { CMP_FLAG_JNZ } else { 0 };
                    scratch_code[base + next_pc] = encode_insn(OP_CMP_JZ, flhs, frhs, fcond, jrel);
                    scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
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
                    *pc_ref = next_pc + 1;
                    return true;
                }
            } else if nop == OP_SELECT {
                let (_, sa, sb, sc, simm) = decode_insn(scratch_code[base + next_pc]);
                let scond = (simm as u32 & 0xFF) as u8;
                if scond == a && sb != a && sc != a {
                    let dead_after = st.use_cnt[a as usize] == 1
                        || (next_pc + 1 < n && is_dead_from(scratch_code, base, n, &st.leader_bits, next_pc + 1, a));
                    if dead_after {
                        let (flhs, frhs, fcc, fimm) = if is_const_fp_zero(st, c) {
                            (b, 0, fcmp_op_to_cond(op), CMP_FLAG_IMM8)
                        } else if is_const_fp_zero(st, b) {
                            (c, 0, swap_cmp_cond(fcmp_op_to_cond(op)), CMP_FLAG_IMM8)
                        } else {
                            (b, c, fcmp_op_to_cond(op), 0)
                        };
                        let ffl = fcc | CMP_FLAG_FLOAT | fimm;
                        let packed = (flhs as i32) | ((frhs as i32) << 8) | ((ffl as i32) << 16);
                        scratch_code[base + next_pc] = encode_insn(OP_CMP_SELECT, sa, sb, sc, packed);
                        scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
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
                        *pc_ref = next_pc;
                        return true;
                    }
                }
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
            st.zero_hi[a as usize] = 1;
        }
        return false;
    }

    if op == OP_JZ || op == OP_JNZ {
        if let Some(sm) = match_select_diamond(scratch_code, base, n, &st.target_bits, pc) {
            let tv = resolve_copy(&st.copy_bits, &st.copy_src, sm.true_v);
            let fv = resolve_copy(&st.copy_bits, &st.copy_src, sm.false_v);
            let cond_const = (a as usize) < OPT_TRACK_REGS && is_bit(&st.const_bits, a as usize);
            if sm.jmp_pc == usize::MAX - 1 {
                // Tail-return select: `OP_SELECT dst, tv, fv, a; OP_RET dst`
                let (sel_w, ret_r) = if tv == fv {
                    (encode_insn(OP_NOP, 0, 0, 0, 0), tv)
                } else if cond_const {
                    let chosen = if st.const_val[a as usize] != 0 { tv } else { fv };
                    (encode_insn(OP_NOP, 0, 0, 0, 0), chosen)
                } else {
                    (encode_insn(OP_SELECT, tv, tv, fv, a as i32), tv)
                };
                scratch_code[base + pc] = sel_w;
                scratch_code[base + sm.t_pc] = encode_insn(OP_RET, ret_r, 0, 0, 0);
                let clear_end = if sm.fv_pc != usize::MAX { sm.fv_pc + 1 } else { sm.m_pc };
                for q in (sm.t_pc + 1)..clear_end {
                    scratch_code[base + q] = encode_insn(OP_NOP, 0, 0, 0, 0);
                }
                st.clear_forward_state();
                *pc_ref = sm.m_pc;
                return true;
            }
            let sel_w = if tv == fv {
                if sm.dst == tv { encode_insn(OP_NOP, 0, 0, 0, 0) } else { encode_insn(OP_MOV, sm.dst, tv, 0, 0) }
            } else if cond_const {
                let chosen = if st.const_val[a as usize] != 0 { tv } else { fv };
                if sm.dst == chosen {
                    encode_insn(OP_NOP, 0, 0, 0, 0)
                } else {
                    encode_insn(OP_MOV, sm.dst, chosen, 0, 0)
                }
            } else {
                encode_insn(OP_SELECT, sm.dst, tv, fv, a as i32)
            };
            scratch_code[base + pc] = sel_w;
            scratch_code[base + sm.t_pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
            if sm.jmp_pc != usize::MAX {
                scratch_code[base + sm.jmp_pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                scratch_code[base + sm.fv_pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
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
                sm.dst,
                mod_stamp,
            );
            *pc_ref = sm.m_pc;
            return true;
        }
        return false;
    }

    if op == OP_SELECT {
        let d = (imm as u32 & 0xFF) as u8;
        let dc = (d as usize) < OPT_TRACK_REGS && is_bit(&st.const_bits, d as usize);
        let chosen = if b == c {
            Some(b)
        } else if dc {
            Some(if st.const_val[d as usize] != 0 { b } else { c })
        } else {
            None
        };
        if let Some(ch) = chosen {
            if ch == a {
                scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                return false;
            }
            scratch_code[base + pc] = encode_insn(OP_MOV, a, ch, 0, 0);
            let cu = ch as usize;
            let ch_const = cu < OPT_TRACK_REGS && is_bit(&st.const_bits, cu);
            let ch_cv = if ch_const { st.const_val[cu] } else { 0 };
            let ch_zh = if cu < OPT_TRACK_REGS { st.zero_hi[cu] } else { 0 };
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
                if ch_const {
                    set_bit(&mut st.const_bits, au);
                    st.const_val[au] = ch_cv;
                    st.zero_hi[au] = val_bit_width(ch_cv);
                } else {
                    if cu < OPT_TRACK_REGS {
                        set_bit(&mut st.copy_bits, au);
                        st.copy_src[au] = ch;
                    }
                    st.zero_hi[au] = ch_zh;
                }
            }
            return false;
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
        return false;
    }

    if op == OP_CMP_SELECT {
        let u = imm as u32;
        let lhs = (u & 0xFF) as u8;
        let rhs = ((u >> 8) & 0xFF) as u8;
        let fl = ((u >> 16) & 0xFF) as u8;
        let mut chosen: Option<u8> = None;
        if b == c {
            chosen = Some(b);
        } else if (fl & CMP_FLAG_FLOAT) == 0 {
            let lc = (lhs as usize) < OPT_TRACK_REGS && is_bit(&st.const_bits, lhs as usize);
            let rc =
                (fl & CMP_FLAG_IMM8) != 0 || ((rhs as usize) < OPT_TRACK_REGS && is_bit(&st.const_bits, rhs as usize));
            if lc && rc {
                let lv = st.const_val[lhs as usize];
                let rv = if (fl & CMP_FLAG_IMM8) != 0 {
                    if (fl & CMP_FLAG_IMM_SH12) != 0 { (rhs as i64) << 12 } else { rhs as i64 }
                } else {
                    st.const_val[rhs as usize]
                };
                let cc_k = fl & 7;
                let cond_t = if (fl & CMP_FLAG_UNSIGNED) != 0 {
                    let lu = lv as u64;
                    let ru = rv as u64;
                    match cc_k {
                        CMP_COND_EQ => lu == ru,
                        CMP_COND_NE => lu != ru,
                        CMP_COND_LT => lu < ru,
                        CMP_COND_GE => lu >= ru,
                        CMP_COND_LE => lu <= ru,
                        _ => lu > ru,
                    }
                } else {
                    match cc_k {
                        CMP_COND_EQ => lv == rv,
                        CMP_COND_NE => lv != rv,
                        CMP_COND_LT => lv < rv,
                        CMP_COND_GE => lv >= rv,
                        CMP_COND_LE => lv <= rv,
                        _ => lv > rv,
                    }
                };
                chosen = Some(if cond_t { b } else { c });
            }
        } else if (fl & CMP_FLAG_IMM8) == 0 {
            if is_const_fp_zero(st, rhs) {
                let packed = (lhs as i32) | (((fl | CMP_FLAG_IMM8) as i32) << 16);
                scratch_code[base + pc] = encode_insn(OP_CMP_SELECT, a, b, c, packed);
            } else if is_const_fp_zero(st, lhs) {
                let nfl = (fl & !7) | swap_cmp_cond(fl & 7) | CMP_FLAG_IMM8;
                let packed = (rhs as i32) | ((nfl as i32) << 16);
                scratch_code[base + pc] = encode_insn(OP_CMP_SELECT, a, b, c, packed);
            }
        }
        if let Some(ch) = chosen {
            if ch == a {
                scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                return false;
            }
            scratch_code[base + pc] = encode_insn(OP_MOV, a, ch, 0, 0);
            let cu = ch as usize;
            let ch_const = cu < OPT_TRACK_REGS && is_bit(&st.const_bits, cu);
            let ch_cv = if ch_const { st.const_val[cu] } else { 0 };
            let ch_zh = if cu < OPT_TRACK_REGS { st.zero_hi[cu] } else { 0 };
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
                if ch_const {
                    set_bit(&mut st.const_bits, au);
                    st.const_val[au] = ch_cv;
                    st.zero_hi[au] = val_bit_width(ch_cv);
                } else {
                    if cu < OPT_TRACK_REGS {
                        set_bit(&mut st.copy_bits, au);
                        st.copy_src[au] = ch;
                    }
                    st.zero_hi[au] = ch_zh;
                }
            }
            return false;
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
        return false;
    }

    if op == OP_BOUNDS_CHK {
        let ac = (a as usize) < OPT_TRACK_REGS && is_bit(&st.const_bits, a as usize);
        let av = if ac { st.const_val[a as usize] } else { 0 };
        let lc = c != 0 || ((b as usize) < OPT_TRACK_REGS && is_bit(&st.const_bits, b as usize));
        let lv = if c != 0 {
            imm as i64
        } else if lc {
            st.const_val[b as usize]
        } else {
            0
        };
        let eff_const = c != 0 || (lc && lv >= 0 && lv <= i32::MAX as i64);
        let eff_imm = if c != 0 { imm } else { lv as i32 };
        let (sym_a, sym_off) = st.mem.resolve_sym_idx(&st.last_mod_pc, a);
        if ac && lc && av >= 0 && lv > av {
            scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
        } else if lc
            && lv > 0
            && (a as usize) < OPT_TRACK_REGS
            && is_bit(&st.ub_bits, a as usize)
            && st.ub_excl[a as usize] <= (lv as u64)
        {
            scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
        } else if st.mem.has_chk(a, 0, b, eff_imm, u8::from(eff_const))
            || (sym_a != a && st.mem.has_chk(sym_a, sym_off, b, eff_imm, u8::from(eff_const)))
            || (c == 0 && (st.has_entry_chk(a, b) || st.has_transitive_entry_chk(a, b)))
        {
            scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
        } else {
            if c == 0 && lc && lv >= 0 && lv <= i32::MAX as i64 {
                scratch_code[base + pc] = encode_insn(OP_BOUNDS_CHK, a, 0, 1, lv as i32);
            }
            if !eff_const || eff_imm >= 0 {
                st.mem.record_chk(a, 0, b, eff_imm, u8::from(eff_const));
                if sym_a != a {
                    st.mem.record_chk(sym_a, sym_off, b, eff_imm, u8::from(eff_const));
                }
            }
            if c == 0
                && !st.backedge_to_0
                && pc < st.entry_end_pc
                && (a as usize) < OPT_TRACK_REGS
                && (b as usize) < OPT_TRACK_REGS
                && (st.last_def_pc[a as usize] as usize) <= pc
                && (st.last_def_pc[b as usize] as usize) <= pc
            {
                st.record_entry_chk(a, b);
            }
        }
        return false;
    }

    if matches!(op, OP_CALL | OP_EXTERN_CALL | OP_JMP | OP_RET | OP_RET_VOID | OP_TRAP) {
        st.clear_forward_state();
        return false;
    }

    if let Some(def_r) = insn_def(w) {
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
            def_r,
            mod_stamp,
        );
    }
    false
}

pub(super) fn pass_dce(scratch_code: &mut [u64], base: usize, n: usize, st: &mut OptIterState) {
    // 2c. Single-use temp-MOV destination folding & dead pure-op elimination.
    count_uses(scratch_code, base, n, &st.leader_bits, &mut st.use_cnt);
    let mut pc = 0usize;
    while pc < n {
        let w = scratch_code[base + pc];
        let op = (w & 0xFF) as u8;
        if op == OP_NOP {
            pc += 1;
            continue;
        }

        if op == OP_LOAD_IMM && pc + 1 < n && !is_bit(&st.leader_bits, pc + 1) {
            let hw = scratch_code[base + pc + 1];
            let (hop, ha, _, _, _) = decode_insn(hw);
            let r = ((w >> 8) & 0xFF) as u8;
            if hop == OP_LOAD_HI32 && ha == r {
                let mut next_pc = pc + 2;
                while next_pc < n
                    && (scratch_code[base + next_pc] & 0xFF) as u8 == OP_NOP
                    && !is_bit(&st.leader_bits, next_pc)
                {
                    next_pc += 1;
                }
                if next_pc < n && !is_bit(&st.leader_bits, next_pc) {
                    let (nop, na, nb, _, _) = decode_insn(scratch_code[base + next_pc]);
                    if nop == OP_MOV
                        && nb == r
                        && na != r
                        && is_dead_from(scratch_code, base, n, &st.leader_bits, next_pc + 1, r)
                    {
                        scratch_code[base + pc] = (w & !0xFF00) | ((na as u64) << 8);
                        scratch_code[base + pc + 1] = (hw & !0xFF00) | ((na as u64) << 8);
                        scratch_code[base + next_pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                        pc += 2;
                        continue;
                    }
                }
            }
        }

        if let Some(def_r) = insn_def(w) {
            let mut next_pc = pc + 1;
            while next_pc < n
                && (scratch_code[base + next_pc] & 0xFF) as u8 == OP_NOP
                && !is_bit(&st.leader_bits, next_pc)
            {
                next_pc += 1;
            }
            if next_pc < n && !is_bit(&st.leader_bits, next_pc) {
                let (nop, na, nb, _, _) = decode_insn(scratch_code[base + next_pc]);
                if nop == OP_MOV && nb == def_r && na != def_r {
                    let dead_t = st.use_cnt[def_r as usize] == 1
                        || is_dead_from(scratch_code, base, n, &st.leader_bits, next_pc + 1, def_r);
                    if dead_t {
                        let rewritten = (w & !0xFF00) | ((na as u64) << 8);
                        scratch_code[base + pc] = rewritten;
                        scratch_code[base + next_pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                        pc += 1;
                        continue;
                    }
                }
            }
        }

        if is_pure_def(op) {
            let r = ((w >> 8) & 0xFF) as u8;
            if op == OP_LOAD_IMM && pc + 1 < n && !is_bit(&st.leader_bits, pc + 1) {
                let (nop, na, _, _, _) = decode_insn(scratch_code[base + pc + 1]);
                if nop == OP_LOAD_HI32 && na == r {
                    if st.use_cnt[r as usize] == 0 || is_dead_from(scratch_code, base, n, &st.leader_bits, pc + 2, r) {
                        scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                        scratch_code[base + pc + 1] = encode_insn(OP_NOP, 0, 0, 0, 0);
                    }
                    pc += 2;
                    continue;
                }
            }
            if st.use_cnt[r as usize] == 0 || is_dead_from(scratch_code, base, n, &st.leader_bits, pc + 1, r) {
                scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
            }
        }
        pc += 1;
    }
}
