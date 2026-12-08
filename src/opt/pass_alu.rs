//! Pass 2a + 2b (ALU): Copy prop, constant folding, strength reduction, bit intrinsics, MADD/ROR fusion (1:1 mirror of `pass_alu.metal`).

use super::OPT_TRACK_REGS;
use super::analysis::{OptIterState, invalidate_reg, is_dead_from, resolve_copy};
use super::inline_pass::{fits_i32, is_bit, set_bit, val_bit_width};
use super::state::{is_and_mask_redundant, try_fuse_cinc, try_fuse_tbz, try_fuse_xor_shift};
use crate::bytecode::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn step_alu(
    scratch_code: &mut [u64],
    base: usize,
    n: usize,
    pc: &mut usize,
    op: u8,
    a: &mut u8,
    b: &mut u8,
    c: &mut u8,
    imm: &mut i32,
    w: &mut u64,
    mod_stamp: u16,
    st: &mut OptIterState,
) -> bool {
    let (mut a_v, mut b_v, mut c_v, mut imm_v, mut w_v) = (*a, *b, *c, *imm, *w);
    let handled = step_alu_inner(
        scratch_code,
        base,
        n,
        pc,
        op,
        &mut a_v,
        &mut b_v,
        &mut c_v,
        &mut imm_v,
        &mut w_v,
        mod_stamp,
        st,
    );
    *a = a_v;
    *b = b_v;
    *c = c_v;
    *imm = imm_v;
    *w = w_v;
    handled
}

#[allow(clippy::too_many_arguments)]
fn step_alu_inner(
    scratch_code: &mut [u64],
    base: usize,
    n: usize,
    pc_ref: &mut usize,
    op: u8,
    a_ref: &mut u8,
    b_ref: &mut u8,
    c_ref: &mut u8,
    imm_ref: &mut i32,
    w_ref: &mut u64,
    mod_stamp: u16,
    st: &mut OptIterState,
) -> bool {
    let mut pc = *pc_ref;
    let mut a = *a_ref;
    let mut b = *b_ref;
    let mut c = *c_ref;
    let mut imm = *imm_ref;
    let mut w = *w_ref;
    let ret = (|| -> bool {
        // 2a. Copy propagation into non-CALL scalar operands.
        let mut changed_ops = false;
        match op {
            OP_MOV | OP_NEG | OP_NOT | OP_BIT_NOT | OP_BOOL_NORM | OP_LOAD64 | OP_LDP64 | OP_LOAD8 | OP_ADD_IMM
            | OP_FNEG | OP_FSQRT | OP_FABS | OP_FFLOOR | OP_FCEIL | OP_FROUND | OP_FTRUNC | OP_I64_TO_F64
            | OP_U64_TO_F64 | OP_F64_TO_I64 | OP_F64_TO_U64 | OP_SHL_IMM | OP_SHR_IMM | OP_LSHR_IMM | OP_AND_MASK
            | OP_ROR_IMM | OP_CLZ | OP_CTZ | OP_BSWAP | OP_POPCNT | OP_UDIV_IMM | OP_UMOD_IMM => {
                let nb = resolve_copy(&st.copy_bits, &st.copy_src, b);
                if nb != b {
                    b = nb;
                    changed_ops = true;
                }
            }
            OP_STP64 => {
                let na = resolve_copy(&st.copy_bits, &st.copy_src, a);
                let nb = resolve_copy(&st.copy_bits, &st.copy_src, b);
                let nc = resolve_copy(&st.copy_bits, &st.copy_src, c);
                if na != a || nb != b || nc != c {
                    a = na;
                    b = nb;
                    c = nc;
                    changed_ops = true;
                }
            }
            OP_STORE64 => {
                let na = resolve_copy(&st.copy_bits, &st.copy_src, a);
                let nb = resolve_copy(&st.copy_bits, &st.copy_src, b);
                if na != a || nb != b {
                    a = na;
                    b = nb;
                    changed_ops = true;
                }
            }
            OP_STORE8 => {
                let na = resolve_copy(&st.copy_bits, &st.copy_src, a);
                let nb = if c == 0 { resolve_copy(&st.copy_bits, &st.copy_src, b) } else { b };
                if na != a || nb != b {
                    a = na;
                    b = nb;
                    changed_ops = true;
                }
            }
            OP_STORE_IDX64 | OP_STORE_IDX8 => {
                let na = resolve_copy(&st.copy_bits, &st.copy_src, a);
                let nb = resolve_copy(&st.copy_bits, &st.copy_src, b);
                let nc = if imm == 0 { resolve_copy(&st.copy_bits, &st.copy_src, c) } else { c };
                if na != a || nb != b || nc != c {
                    a = na;
                    b = nb;
                    c = nc;
                    changed_ops = true;
                }
            }
            OP_BOUNDS_CHK => {
                let na = resolve_copy(&st.copy_bits, &st.copy_src, a);
                let nb = if c == 0 { resolve_copy(&st.copy_bits, &st.copy_src, b) } else { b };
                if na != a || nb != b {
                    a = na;
                    b = nb;
                    changed_ops = true;
                }
            }
            OP_CMP_JZ => {
                let na = resolve_copy(&st.copy_bits, &st.copy_src, a);
                let nb = if (c & CMP_FLAG_IMM8) == 0 { resolve_copy(&st.copy_bits, &st.copy_src, b) } else { b };
                if na != a || nb != b {
                    a = na;
                    b = nb;
                    changed_ops = true;
                }
            }
            OP_JZ | OP_JNZ | OP_TBZ | OP_RET => {
                let na = resolve_copy(&st.copy_bits, &st.copy_src, a);
                if na != a {
                    a = na;
                    changed_ops = true;
                }
            }
            OP_MADD | OP_MSUB | OP_FMADD | OP_SELECT => {
                let d = (imm as u32 & 0xFF) as u8;
                let nb = resolve_copy(&st.copy_bits, &st.copy_src, b);
                let nc = resolve_copy(&st.copy_bits, &st.copy_src, c);
                let nd = resolve_copy(&st.copy_bits, &st.copy_src, d);
                if nb != b || nc != c || nd != d {
                    b = nb;
                    c = nc;
                    imm = nd as i32;
                    changed_ops = true;
                }
            }
            OP_CMP_SELECT => {
                let u = imm as u32;
                let lhs = (u & 0xFF) as u8;
                let rhs = ((u >> 8) & 0xFF) as u8;
                let fl = ((u >> 16) & 0xFF) as u8;
                let nb = resolve_copy(&st.copy_bits, &st.copy_src, b);
                let nc = resolve_copy(&st.copy_bits, &st.copy_src, c);
                let nl = resolve_copy(&st.copy_bits, &st.copy_src, lhs);
                let nr = if (fl & CMP_FLAG_IMM8) == 0 { resolve_copy(&st.copy_bits, &st.copy_src, rhs) } else { rhs };
                if nb != b || nc != c || nl != lhs || nr != rhs {
                    b = nb;
                    c = nc;
                    imm = (nl as i32) | ((nr as i32) << 8) | ((fl as i32) << 16);
                    changed_ops = true;
                }
            }
            _ if (op >= OP_ADD && op <= OP_SHR)
                || (op >= OP_EQ && op <= OP_GE)
                || op == OP_LOAD_IDX64
                || op == OP_LOAD_IDX8
                || op == OP_BIT_BIC
                || op == OP_ADD_SHL
                || op == OP_XOR_SHIFT
                || op == OP_CINC
                || (op >= OP_UDIV && op <= OP_FDIV)
                || (op >= OP_FEQ && op <= OP_FGE) =>
            {
                let nb = resolve_copy(&st.copy_bits, &st.copy_src, b);
                let nc = resolve_copy(&st.copy_bits, &st.copy_src, c);
                if nb != b || nc != c {
                    b = nb;
                    c = nc;
                    changed_ops = true;
                }
            }
            _ => {}
        }
        if changed_ops {
            w = encode_insn(op, a, b, c, imm);
            scratch_code[base + pc] = w;
        }

        // 2b. Constant folding, strength reduction, ROR/IDX8 fusion, BCE, CMP_JZ fusion.
        if op == OP_LOAD_IMM {
            let mut v = imm as i64;
            let next_is_hi32 = pc + 1 < n && !is_bit(&st.leader_bits, pc + 1) && {
                let (nop, na, _, _, _) = decode_insn(scratch_code[base + pc + 1]);
                nop == OP_LOAD_HI32 && na == a
            };
            if !next_is_hi32
                && (a as usize) < OPT_TRACK_REGS
                && is_bit(&st.const_bits, a as usize)
                && st.const_val[a as usize] == v
            {
                scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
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
            if pc + 1 < n && !is_bit(&st.leader_bits, pc + 1) {
                let (nop, na, _, _, nimm) = decode_insn(scratch_code[base + pc + 1]);
                if nop == OP_LOAD_HI32 && na == a {
                    let lo32 = (imm as u32) as u64;
                    let hi32 = (nimm as u32) as u64;
                    v = (lo32 | (hi32 << 32)) as i64;
                    if (a as usize) < OPT_TRACK_REGS {
                        set_bit(&mut st.const_bits, a as usize);
                        st.const_val[a as usize] = v;
                        st.zero_hi[a as usize] = val_bit_width(v);
                        st.last_mod_pc[a as usize] = (pc + 2) as u16;
                    }
                    pc += 1;
                    return true;
                }
            }
            if (a as usize) < OPT_TRACK_REGS {
                set_bit(&mut st.const_bits, a as usize);
                st.const_val[a as usize] = v;
                st.zero_hi[a as usize] = val_bit_width(v);
            }
            return true;
        }

        if op == OP_LOAD_HI32 {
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
            if imm == 0 && (a as usize) < OPT_TRACK_REGS {
                st.zero_hi[a as usize] = 32;
            }
            return true;
        }

        if op == OP_MOV {
            if a == b {
                scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                return true;
            }
            let bu = b as usize;
            let au = a as usize;
            let b_const = bu < OPT_TRACK_REGS && is_bit(&st.const_bits, bu);
            let bv = if b_const { st.const_val[bu] } else { 0 };
            let b_zh = if bu < OPT_TRACK_REGS { st.zero_hi[bu] } else { 0 };
            let b_sk = if bu < OPT_TRACK_REGS { st.shift_kind[bu] } else { 0 };
            let b_ss = if bu < OPT_TRACK_REGS { st.shift_src[bu] } else { 0 };
            let b_sa = if bu < OPT_TRACK_REGS { st.shift_amt[bu] } else { 0 };
            let b_sm = if bu < OPT_TRACK_REGS { st.shift_src_mod[bu] } else { 0 };
            let b_ub = bu < OPT_TRACK_REGS && is_bit(&st.ub_bits, bu);
            let b_ube = if b_ub { st.ub_excl[bu] } else { 0 };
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
            if b_const {
                if fits_i32(bv) {
                    scratch_code[base + pc] = encode_insn(OP_LOAD_IMM, a, 0, 0, bv as i32);
                }
                if au < OPT_TRACK_REGS {
                    set_bit(&mut st.const_bits, au);
                    st.const_val[au] = bv;
                    st.zero_hi[au] = val_bit_width(bv);
                }
            } else if au < OPT_TRACK_REGS {
                if bu < OPT_TRACK_REGS {
                    set_bit(&mut st.copy_bits, au);
                    st.copy_src[au] = b;
                }
                st.zero_hi[au] = b_zh;
                if b_sk != 0 {
                    st.shift_kind[au] = b_sk;
                    st.shift_src[au] = b_ss;
                    st.shift_amt[au] = b_sa;
                    st.shift_src_mod[au] = b_sm;
                }
                if b_ub {
                    set_bit(&mut st.ub_bits, au);
                    st.ub_excl[au] = b_ube;
                }
            }
            return true;
        }

        if op == OP_ADD_IMM {
            let bu = b as usize;
            let au = a as usize;
            let b_const = bu < OPT_TRACK_REGS && is_bit(&st.const_bits, bu);
            let bv = if b_const { st.const_val[bu] } else { 0 };
            let b_mod = if bu < OPT_TRACK_REGS { st.last_mod_pc[bu] } else { 0 };
            let b_has_ai = !b_const
                && bu < OPT_TRACK_REGS
                && is_bit(&st.mem.add_imm_bits, bu)
                && (st.mem.add_imm_src[bu] as usize) < OPT_TRACK_REGS
                && st.last_mod_pc[st.mem.add_imm_src[bu] as usize] == st.mem.add_imm_src_mod[bu];
            let (ai_src, ai_off, ai_mod) = if b_has_ai {
                (st.mem.add_imm_src[bu], (st.mem.add_imm_off[bu] as i64) + (imm as i64), st.mem.add_imm_src_mod[bu])
            } else {
                (b, imm as i64, b_mod)
            };
            // Opt v7-C: Clobbered-temp symbolic `ADD_IMM a, b, imm; LOAD_IDX64/8 na, [nb + a]` CSE!
            if !b_const && (ai_src as usize) < OPT_TRACK_REGS && fits_i32(ai_off) {
                let mut np = pc + 1;
                while np < n && (scratch_code[base + np] & 0xFF) as u8 == OP_NOP && !is_bit(&st.leader_bits, np) {
                    np += 1;
                }
                if np < n && !is_bit(&st.leader_bits, np) {
                    let (nop, na, nb, nc, _) = decode_insn(scratch_code[base + np]);
                    if (nop == OP_LOAD_IDX64 || nop == OP_LOAD_IDX8) && nc == a && nb != a {
                        let is8 = if nop == OP_LOAD_IDX8 { 3 } else { 2 };
                        if let Some(prev_r) = st.mem.lookup_load(nb, ai_src, ai_off as i32, is8) {
                            if na == a || is_dead_from(scratch_code, base, n, &st.leader_bits, np + 1, a) {
                                scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                                scratch_code[base + np] = if na == prev_r {
                                    encode_insn(OP_NOP, 0, 0, 0, 0)
                                } else {
                                    encode_insn(OP_MOV, na, prev_r, 0, 0)
                                };
                                return true;
                            }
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
            if b_const {
                let rv = bv.wrapping_add(imm as i64);
                if fits_i32(rv) {
                    scratch_code[base + pc] = encode_insn(OP_LOAD_IMM, a, 0, 0, rv as i32);
                    if au < OPT_TRACK_REGS {
                        set_bit(&mut st.const_bits, au);
                        st.const_val[au] = rv;
                        st.zero_hi[au] = val_bit_width(rv);
                    }
                }
            } else if imm == 0 {
                if a == b {
                    scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                } else {
                    scratch_code[base + pc] = encode_insn(OP_MOV, a, b, 0, 0);
                    if au < OPT_TRACK_REGS && bu < OPT_TRACK_REGS {
                        set_bit(&mut st.copy_bits, au);
                        st.copy_src[au] = b;
                    }
                }
            } else {
                if b_has_ai && (-4095..=4095).contains(&ai_off) {
                    if ai_off == 0 {
                        if a == ai_src {
                            scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                        } else {
                            scratch_code[base + pc] = encode_insn(OP_MOV, a, ai_src, 0, 0);
                            if au < OPT_TRACK_REGS && (ai_src as usize) < OPT_TRACK_REGS {
                                set_bit(&mut st.copy_bits, au);
                                st.copy_src[au] = ai_src;
                            }
                        }
                        return true;
                    } else {
                        scratch_code[base + pc] = encode_insn(OP_ADD_IMM, a, ai_src, 0, ai_off as i32);
                    }
                }
                if au < OPT_TRACK_REGS && (ai_src as usize) < OPT_TRACK_REGS && a != ai_src && fits_i32(ai_off) {
                    set_bit(&mut st.mem.add_imm_bits, au);
                    st.mem.add_imm_src[au] = ai_src;
                    st.mem.add_imm_off[au] = ai_off as i32;
                    st.mem.add_imm_src_mod[au] = ai_mod;
                }
            }
            return true;
        }

        if matches!(op, OP_SHL_IMM | OP_SHR_IMM | OP_LSHR_IMM | OP_AND_MASK | OP_ROR_IMM) {
            let bu = b as usize;
            let au = a as usize;
            let b_const = bu < OPT_TRACK_REGS && is_bit(&st.const_bits, bu);
            let bv = if b_const { st.const_val[bu] } else { 0 };
            let b_zh = if bu < OPT_TRACK_REGS { st.zero_hi[bu] } else { 0 };
            let b_sk = if bu < OPT_TRACK_REGS { st.shift_kind[bu] } else { 0 };
            let b_ss = if bu < OPT_TRACK_REGS { st.shift_src[bu] } else { 0 };
            let b_sa = if bu < OPT_TRACK_REGS { st.shift_amt[bu] } else { 0 };
            let b_sm = if bu < OPT_TRACK_REGS { st.shift_src_mod[bu] } else { 0 };
            let b_mod = if bu < OPT_TRACK_REGS { st.last_mod_pc[bu] } else { 0 };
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

            let uimm = imm as u32;
            if b_const {
                let bu64 = bv as u64;
                let rv = match op {
                    OP_SHL_IMM => (bu64 << (uimm & 63)) as i64,
                    OP_SHR_IMM => bv >> (uimm & 63),
                    OP_LSHR_IMM => (bu64 >> (uimm & 63)) as i64,
                    OP_AND_MASK => {
                        let k = uimm.clamp(1, 63);
                        (bu64 & ((1u64 << k) - 1)) as i64
                    }
                    _ => {
                        if c != 0 {
                            ((bu64 as u32).rotate_right(uimm & 31)) as u64 as i64
                        } else {
                            (bu64.rotate_right(uimm & 63)) as i64
                        }
                    }
                };
                if fits_i32(rv) {
                    scratch_code[base + pc] = encode_insn(OP_LOAD_IMM, a, 0, 0, rv as i32);
                    if au < OPT_TRACK_REGS {
                        set_bit(&mut st.const_bits, au);
                        st.const_val[au] = rv;
                        st.zero_hi[au] = val_bit_width(rv);
                    }
                    return true;
                }
            }

            match op {
                OP_AND_MASK => {
                    let k = uimm.clamp(1, 63);
                    let mask_redundant =
                        (b_zh != 0 && (b_zh as u32) <= k) || is_and_mask_redundant(scratch_code, base, n, pc, a, k, st);
                    if mask_redundant {
                        if a == b {
                            scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                        } else {
                            scratch_code[base + pc] = encode_insn(OP_MOV, a, b, 0, 0);
                            if au < OPT_TRACK_REGS && bu < OPT_TRACK_REGS {
                                set_bit(&mut st.copy_bits, au);
                                st.copy_src[au] = b;
                            }
                        }
                        if au < OPT_TRACK_REGS {
                            st.zero_hi[au] = b_zh;
                            if b_sk != 0 {
                                st.shift_kind[au] = b_sk;
                                st.shift_src[au] = b_ss;
                                st.shift_amt[au] = b_sa;
                                st.shift_src_mod[au] = b_sm;
                            }
                        }
                    } else {
                        if k == 1 {
                            if let Some(next_pc) = try_fuse_tbz(scratch_code, base, n, pc, a, b, 0, st) {
                                pc = next_pc;
                                return true;
                            }
                        }
                        if au < OPT_TRACK_REGS {
                            st.zero_hi[au] = k as u8;
                            if k == 32 && b_sk == 3 && b_ss != a {
                                st.shift_kind[au] = 4;
                                st.shift_src[au] = b_ss;
                                st.shift_amt[au] = b_sa;
                                st.shift_src_mod[au] = b_sm;
                            } else if k == 32 && bu < OPT_TRACK_REGS && a != b {
                                st.shift_kind[au] = 5;
                                st.shift_src[au] = b;
                                st.shift_amt[au] = 0;
                                st.shift_src_mod[au] = b_mod;
                            }
                        }
                    }
                }
                OP_SHL_IMM => {
                    let s = uimm & 63;
                    if s > 0 {
                        let mut np = pc + 1;
                        while np < n && (scratch_code[base + np] & 0xFF) as u8 == OP_NOP && !is_bit(&st.leader_bits, np)
                        {
                            np += 1;
                        }
                        if np < n && !is_bit(&st.leader_bits, np) {
                            let (nop, na, nb, nc, nimm) = decode_insn(scratch_code[base + np]);
                            let fused = if nimm == 0 && nop == OP_ADD && ((nb == a && nc != a) || (nc == a && nb != a))
                            {
                                Some((if nb == a { nc } else { nb }, s as i32))
                            } else if nimm == 0 && nop == OP_SUB && nc == a && nb != a {
                                Some((nb, (s | 0x100) as i32))
                            } else {
                                None
                            };
                            if let Some((other, fimm)) = fused
                                && (na == a || is_dead_from(scratch_code, base, n, &st.leader_bits, np + 1, a))
                            {
                                scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                                scratch_code[base + np] = encode_insn(OP_ADD_SHL, na, other, b, fimm);
                                return true;
                            }
                        }
                        if try_fuse_xor_shift(scratch_code, base, n, pc, a, b, 0, s, false, b_zh, st) {
                            return true;
                        }
                    }
                    if au < OPT_TRACK_REGS && s > 0 && bu < OPT_TRACK_REGS && a != b {
                        st.shift_kind[au] = 3;
                        st.shift_src[au] = b;
                        st.shift_amt[au] = s as u8;
                        st.shift_src_mod[au] = b_mod;
                    }
                }
                OP_LSHR_IMM => {
                    let s = uimm & 63;
                    if s > 0 && try_fuse_xor_shift(scratch_code, base, n, pc, a, b, 1, s, false, b_zh, st) {
                        return true;
                    }
                    if au < OPT_TRACK_REGS {
                        if b_zh != 0 {
                            st.zero_hi[au] = if (b_zh as u32) > s { (b_zh as u32 - s) as u8 } else { 1 };
                        } else if s > 0 {
                            st.zero_hi[au] = (64 - s) as u8;
                        }
                        if s > 0 && bu < OPT_TRACK_REGS && a != b {
                            st.shift_kind[au] = 1;
                            st.shift_src[au] = b;
                            st.shift_amt[au] = s as u8;
                            st.shift_src_mod[au] = b_mod;
                        }
                    }
                }
                OP_SHR_IMM => {
                    let s = uimm & 63;
                    if s > 0 && try_fuse_xor_shift(scratch_code, base, n, pc, a, b, 2, s, false, b_zh, st) {
                        return true;
                    }
                    if au < OPT_TRACK_REGS && b_zh != 0 && b_zh < 64 {
                        st.zero_hi[au] = if (b_zh as u32) > s { (b_zh as u32 - s) as u8 } else { 1 };
                        if s > 0 && b_zh <= 32 && bu < OPT_TRACK_REGS && a != b {
                            st.shift_kind[au] = 2;
                            st.shift_src[au] = b;
                            st.shift_amt[au] = s as u8;
                            st.shift_src_mod[au] = b_mod;
                        }
                    }
                }
                OP_ROR_IMM => {
                    let src = if c != 0
                        && b_sk == 5
                        && (b_ss as usize) < OPT_TRACK_REGS
                        && st.last_mod_pc[b_ss as usize] == b_sm
                    {
                        b_ss
                    } else {
                        b
                    };
                    let s = if c != 0 { uimm & 31 } else { uimm & 63 };
                    if try_fuse_xor_shift(scratch_code, base, n, pc, a, src, 3, s, c != 0, b_zh, st) {
                        return true;
                    }
                    if c != 0 {
                        if src != b {
                            scratch_code[base + pc] = encode_insn(OP_ROR_IMM, a, src, c, imm);
                        }
                        if au < OPT_TRACK_REGS {
                            st.zero_hi[au] = 32;
                        }
                    }
                }
                _ => {}
            }
            return true;
        }

        if matches!(op, OP_CLZ | OP_CTZ | OP_BSWAP | OP_POPCNT) {
            let bu = b as usize;
            let au = a as usize;
            let b_const = bu < OPT_TRACK_REGS && is_bit(&st.const_bits, bu);
            let bv = if b_const { st.const_val[bu] } else { 0 };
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
            if b_const {
                let bu64 = bv as u64;
                let rv = match op {
                    OP_CLZ => {
                        if c != 0 {
                            (bu64 as u32).leading_zeros() as i64
                        } else {
                            bu64.leading_zeros() as i64
                        }
                    }
                    OP_CTZ => {
                        if c != 0 {
                            (bu64 as u32).trailing_zeros() as i64
                        } else {
                            bu64.trailing_zeros() as i64
                        }
                    }
                    OP_BSWAP => {
                        if c != 0 {
                            (bu64 as u32).swap_bytes() as u64 as i64
                        } else {
                            bu64.swap_bytes() as i64
                        }
                    }
                    _ => {
                        if c != 0 {
                            (bu64 as u32).count_ones() as i64
                        } else {
                            bu64.count_ones() as i64
                        }
                    }
                };
                if fits_i32(rv) {
                    scratch_code[base + pc] = encode_insn(OP_LOAD_IMM, a, 0, 0, rv as i32);
                    if au < OPT_TRACK_REGS {
                        set_bit(&mut st.const_bits, au);
                        st.const_val[au] = rv;
                        st.zero_hi[au] = val_bit_width(rv);
                    }
                    return true;
                }
            }
            if au < OPT_TRACK_REGS {
                if op == OP_BSWAP {
                    if c != 0 {
                        st.zero_hi[au] = 32;
                    }
                } else {
                    st.zero_hi[au] = 7; // 0..=64 fits in 7 bits
                }
            }
            return true;
        }

        if matches!(op, OP_FNEG | OP_FABS) {
            let bu = b as usize;
            let au = a as usize;
            let b_const = bu < OPT_TRACK_REGS && is_bit(&st.const_bits, bu);
            let mut rv_known = b_const;
            let mut rv = if b_const {
                if op == OP_FNEG {
                    ((st.const_val[bu] as u64) ^ 0x8000_0000_0000_0000u64) as i64
                } else {
                    ((st.const_val[bu] as u64) & 0x7FFF_FFFF_FFFF_FFFFu64) as i64
                }
            } else {
                0
            };
            if pc >= 2 && !is_bit(&st.leader_bits, pc) && !is_bit(&st.leader_bits, pc - 1) {
                let (p0op, p0a, _, _, p0imm) = decode_insn(scratch_code[base + pc - 2]);
                let (p1op, p1a, _, _, p1imm) = decode_insn(scratch_code[base + pc - 1]);
                if p0op == OP_LOAD_IMM
                    && p0a == b
                    && p1op == OP_LOAD_HI32
                    && p1a == b
                    && (a == b || is_dead_from(scratch_code, base, n, &st.leader_bits, pc + 1, b))
                {
                    let new_hi = if op == OP_FNEG {
                        ((p1imm as u32) ^ 0x8000_0000) as i32
                    } else {
                        ((p1imm as u32) & 0x7FFF_FFFF) as i32
                    };
                    scratch_code[base + pc - 2] = encode_insn(OP_LOAD_IMM, a, 0, 0, p0imm);
                    scratch_code[base + pc - 1] = encode_insn(OP_LOAD_HI32, a, 0, 0, new_hi);
                    scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                    rv = ((p0imm as u32 as u64) | ((new_hi as u32 as u64) << 32)) as i64;
                    rv_known = true;
                    if a != b {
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
                            b,
                            mod_stamp,
                        );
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
            if rv_known && au < OPT_TRACK_REGS {
                set_bit(&mut st.const_bits, au);
                st.const_val[au] = rv;
                st.zero_hi[au] = val_bit_width(rv);
            }
            return true;
        }

        if matches!(op, OP_NEG | OP_NOT | OP_BIT_NOT | OP_BOOL_NORM) {
            let b_const = (b as usize) < OPT_TRACK_REGS && is_bit(&st.const_bits, b as usize);
            let bv = if b_const { st.const_val[b as usize] } else { 0 };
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
            if b_const {
                let rv = match op {
                    OP_NEG => bv.wrapping_neg(),
                    OP_NOT => i64::from(bv == 0),
                    OP_BIT_NOT => !bv,
                    _ => i64::from(bv != 0),
                };
                if fits_i32(rv) {
                    scratch_code[base + pc] = encode_insn(OP_LOAD_IMM, a, 0, 0, rv as i32);
                    if (a as usize) < OPT_TRACK_REGS {
                        set_bit(&mut st.const_bits, a as usize);
                        st.const_val[a as usize] = rv;
                        st.zero_hi[a as usize] = val_bit_width(rv);
                    }
                }
            } else if op == OP_BIT_NOT {
                let mut np = pc + 1;
                while np < n && (scratch_code[base + np] & 0xFF) as u8 == OP_NOP && !is_bit(&st.leader_bits, np) {
                    np += 1;
                }
                if np < n && !is_bit(&st.leader_bits, np) {
                    let (nop, na, nb, nc, nimm) = decode_insn(scratch_code[base + np]);
                    if nop == OP_BIT_AND
                        && ((nb == a && nc != a) || (nc == a && nb != a))
                        && (na == a || is_dead_from(scratch_code, base, n, &st.leader_bits, np + 1, a))
                    {
                        let other = if nb == a { nc } else { nb };
                        scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                        scratch_code[base + np] = encode_insn(OP_BIT_BIC, na, other, b, nimm);
                    }
                }
            } else if matches!(op, OP_NOT | OP_BOOL_NORM) {
                if !try_fuse_cinc(scratch_code, base, n, pc, op, a, b, st) && (a as usize) < OPT_TRACK_REGS {
                    st.zero_hi[a as usize] = 1;
                }
            }
            return true;
        }

        if matches!(op, OP_UDIV_IMM | OP_UMOD_IMM) {
            let bu = b as usize;
            let au = a as usize;
            let b_const = bu < OPT_TRACK_REGS && is_bit(&st.const_bits, bu);
            let bv = if b_const { st.const_val[bu] } else { 0 };
            let b_zh = if bu < OPT_TRACK_REGS { st.zero_hi[bu] } else { 0 };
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
            let d = (imm as u32) as u64;
            if b_const && d > 0 {
                let bu64 = bv as u64;
                let rv = if op == OP_UDIV_IMM { (bu64 / d) as i64 } else { (bu64 % d) as i64 };
                if fits_i32(rv) {
                    scratch_code[base + pc] = encode_insn(OP_LOAD_IMM, a, 0, 0, rv as i32);
                    if au < OPT_TRACK_REGS {
                        set_bit(&mut st.const_bits, au);
                        st.const_val[au] = rv;
                        st.zero_hi[au] = val_bit_width(rv);
                    }
                    return true;
                }
            }
            if au < OPT_TRACK_REGS && d > 0 {
                if op == OP_UMOD_IMM {
                    st.zero_hi[au] = val_bit_width((d - 1) as i64);
                } else if b_zh != 0 {
                    st.zero_hi[au] = b_zh;
                }
            }
            return true;
        }

        if (op >= OP_ADD && op <= OP_SHR)
            || (op >= OP_UDIV && op <= OP_LSHR)
            || op == OP_BIT_BIC
            || op == OP_ADD_SHL
            || op == OP_XOR_SHIFT
            || op == OP_CINC
        {
            if let Some(next_pc) =
                super::pass_alu_bin::step_alu_binop(scratch_code, base, n, pc, op, a, b, c, imm, mod_stamp, st)
            {
                pc = next_pc;
            }
            return true;
        }
        false
    })();
    *pc_ref = pc;
    *a_ref = a;
    *b_ref = b;
    *c_ref = c;
    *imm_ref = imm;
    *w_ref = w;
    ret
}
