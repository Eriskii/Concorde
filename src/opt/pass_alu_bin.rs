//! Pass 2b (Binary ALU): ROR32 fusion, MADD/MSUB fusion, algebraic folding, strength reduction, and zero-hi32 propagation.

use super::OPT_TRACK_REGS;
use super::analysis::{OptIterState, invalidate_reg, is_dead_from};
use super::inline_pass::{fits_i32, is_bit, low_mask_bits, pow2_shift, set_bit, val_bit_width};
use super::state::{is_alu32_op, try_fuse_alu32, try_fuse_tbz};
use crate::bytecode::*;

#[inline]
fn mul_add_shl_k(v: i64) -> u32 {
    match v {
        3 => 1,
        5 => 2,
        9 => 3,
        17 => 4,
        33 => 5,
        65 => 6,
        _ => 0,
    }
}

/// Opt v12-B: Bitwise distributive factoring:
/// `(a & b) ^ (a & c) -> a & (b ^ c)` and `(a & b) | (a & c) -> a & (b | c)` (64-bit & ALU32).
#[allow(clippy::too_many_arguments)]
fn try_factor_bitwise_dist(
    scratch_code: &mut [u64],
    base: usize,
    n: usize,
    pc: usize,
    d0: u8,
    x0: u8,
    y0: u8,
    imm0: i32,
    st: &OptIterState,
) -> bool {
    if (imm0 != 0 && imm0 != 1) || pc + 2 >= n {
        return false;
    }
    let mut p1 = usize::MAX;
    for q in (pc + 1)..n {
        if is_bit(&st.leader_bits, q) {
            break;
        }
        if (scratch_code[base + q] & 0xFF) as u8 != OP_NOP {
            p1 = q;
            break;
        }
    }
    if p1 == usize::MAX {
        return false;
    }
    let (op1, d1, x1, y1, imm1) = decode_insn(scratch_code[base + p1]);
    if op1 != OP_BIT_AND || imm1 != imm0 || d1 == d0 || x1 == d0 || y1 == d0 {
        return false;
    }
    let mut p2 = usize::MAX;
    for q in (p1 + 1)..n {
        if is_bit(&st.leader_bits, q) {
            break;
        }
        if (scratch_code[base + q] & 0xFF) as u8 != OP_NOP {
            p2 = q;
            break;
        }
    }
    if p2 == usize::MAX {
        return false;
    }
    let (op2, d2, s0, s1, imm2) = decode_insn(scratch_code[base + p2]);
    if (op2 != OP_BIT_XOR && op2 != OP_BIT_OR)
        || (imm2 != 0 && imm2 != 1)
        || !((s0 == d0 && s1 == d1) || (s0 == d1 && s1 == d0))
    {
        return false;
    }
    let (common, o0, o1) = if x0 == x1 {
        (x0, y0, y1)
    } else if x0 == y1 {
        (x0, y0, x1)
    } else if y0 == x1 {
        (y0, x0, y1)
    } else if y0 == y1 {
        (y0, x0, x1)
    } else {
        return false;
    };
    if (d2 != d0 && !is_dead_from(scratch_code, base, n, &st.leader_bits, p2 + 1, d0))
        || (d2 != d1 && !is_dead_from(scratch_code, base, n, &st.leader_bits, p2 + 1, d1))
    {
        return false;
    }
    let tmp = if d1 != common { d1 } else { d0 };
    let imm_out = imm0 | imm2;
    scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
    scratch_code[base + p1] = encode_insn(op2, tmp, o0, o1, 0);
    scratch_code[base + p2] = encode_insn(OP_BIT_AND, d2, common, tmp, imm_out);
    true
}

#[allow(clippy::too_many_arguments)]
pub(super) fn step_alu_binop(
    scratch_code: &mut [u64],
    base: usize,
    n: usize,
    pc: usize,
    op: u8,
    a: u8,
    b: u8,
    c: u8,
    imm: i32,
    mod_stamp: u16,
    st: &mut OptIterState,
) -> Option<usize> {
    let au = a as usize;
    let bu = b as usize;
    let cu = c as usize;
    let bc = bu < OPT_TRACK_REGS && is_bit(&st.const_bits, bu);
    let cc = cu < OPT_TRACK_REGS && is_bit(&st.const_bits, cu);
    let bv = if bc { st.const_val[bu] } else { 0 };
    let cv = if cc { st.const_val[cu] } else { 0 };
    let b_zh = if bu < OPT_TRACK_REGS { st.zero_hi[bu] } else { 0 };
    let c_zh = if cu < OPT_TRACK_REGS { st.zero_hi[cu] } else { 0 };
    let b_sk = if bu < OPT_TRACK_REGS { st.shift_kind[bu] } else { 0 };
    let c_sk = if cu < OPT_TRACK_REGS { st.shift_kind[cu] } else { 0 };
    let b_ss = if bu < OPT_TRACK_REGS { st.shift_src[bu] } else { 0 };
    let c_ss = if cu < OPT_TRACK_REGS { st.shift_src[cu] } else { 0 };
    let b_sa = if bu < OPT_TRACK_REGS { st.shift_amt[bu] } else { 0 };
    let c_sa = if cu < OPT_TRACK_REGS { st.shift_amt[cu] } else { 0 };
    let b_sm = if bu < OPT_TRACK_REGS { st.shift_src_mod[bu] } else { 0 };
    let c_sm = if cu < OPT_TRACK_REGS { st.shift_src_mod[cu] } else { 0 };
    let b_mod = if bu < OPT_TRACK_REGS { st.last_mod_pc[bu] } else { 0 };
    let c_mod = if cu < OPT_TRACK_REGS { st.last_mod_pc[cu] } else { 0 };

    let mut fused_ror = false;
    let mut ror_src = 0u8;
    let mut ror_amt = 0i32;
    let mut ror_is32 = 0u8;
    if op == OP_BIT_OR && imm == 0 && b_sk != 0 && c_sk != 0 {
        let pair = if (b_sk == 1 || b_sk == 2) && (c_sk == 3 || c_sk == 4) {
            Some((b_sk, b_ss, b_sa, b_sm, c_sk, c_ss, c_sa, c_sm))
        } else if (c_sk == 1 || c_sk == 2) && (b_sk == 3 || b_sk == 4) {
            Some((c_sk, c_ss, c_sa, c_sm, b_sk, b_ss, b_sa, b_sm))
        } else {
            None
        };
        if let Some((rk, r_s, r_a, r_m, lk, l_s, l_a, l_m)) = pair {
            let rsu = r_s as usize;
            if r_s == l_s && rsu < OPT_TRACK_REGS && st.last_mod_pc[rsu] == r_m && st.last_mod_pc[rsu] == l_m {
                if rk == 1 && lk == 3 && (r_a as u32) + (l_a as u32) == 64 {
                    fused_ror = true;
                    ror_src = r_s;
                    ror_amt = r_a as i32;
                    ror_is32 = 0;
                } else if (rk == 1 || rk == 2)
                    && lk == 4
                    && (r_a as u32) + (l_a as u32) == 32
                    && st.zero_hi[rsu] != 0
                    && st.zero_hi[rsu] <= 32
                {
                    fused_ror = true;
                    ror_src = r_s;
                    if st.shift_kind[rsu] == 5 {
                        let orig = st.shift_src[rsu] as usize;
                        if orig < OPT_TRACK_REGS && st.last_mod_pc[orig] == st.shift_src_mod[rsu] {
                            ror_src = orig as u8;
                        }
                    }
                    ror_amt = r_a as i32;
                    ror_is32 = 1;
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

    if fused_ror {
        scratch_code[base + pc] = encode_insn(OP_ROR_IMM, a, ror_src, ror_is32, ror_amt);
        if ror_is32 != 0 && au < OPT_TRACK_REGS {
            st.zero_hi[au] = 32;
        }
        return None;
    }

    if bc && cc {
        let mut ok = true;
        let bu64 = bv as u64;
        let cu64 = cv as u64;
        let rv = match op {
            OP_ADD => bv.wrapping_add(cv),
            OP_SUB => bv.wrapping_sub(cv),
            OP_MUL => bv.wrapping_mul(cv),
            OP_DIV => {
                if cv == 0 || (bv == i64::MIN && cv == -1) {
                    ok = false;
                    0
                } else {
                    bv / cv
                }
            }
            OP_MOD => {
                if cv == 0 || (bv == i64::MIN && cv == -1) {
                    ok = false;
                    0
                } else {
                    bv % cv
                }
            }
            OP_UDIV => {
                if cu64 == 0 {
                    ok = false;
                    0
                } else {
                    (bu64 / cu64) as i64
                }
            }
            OP_UMOD => {
                if cu64 == 0 {
                    ok = false;
                    0
                } else {
                    (bu64 % cu64) as i64
                }
            }
            OP_BIT_AND => bv & cv,
            OP_BIT_OR => bv | cv,
            OP_BIT_XOR => bv ^ cv,
            OP_BIT_BIC => bv & !cv,
            OP_ADD_SHL => {
                let sh = (imm as u32) & 63;
                let shifted = cu64 << sh;
                if ((imm as u32) & 0x100) != 0 {
                    bu64.wrapping_sub(shifted) as i64
                } else {
                    bu64.wrapping_add(shifted) as i64
                }
            }
            OP_SHL => (bu64 << ((cu64 as u32) & 63)) as i64,
            OP_LSHR => (bu64 >> ((cu64 as u32) & 63)) as i64,
            OP_XOR_SHIFT => {
                let u = imm as u32;
                let st_c = (u >> 6) & 3;
                if ((u >> 8) & 1) != 0 {
                    let sh = u & 31;
                    let b32 = bu64 as u32;
                    let c32 = cu64 as u32;
                    let sc = match st_c {
                        0 => c32.wrapping_shl(sh),
                        1 => c32.wrapping_shr(sh),
                        2 => (c32 as i32).wrapping_shr(sh) as u32,
                        _ => c32.rotate_right(sh),
                    };
                    (b32 ^ sc) as u64 as i64
                } else {
                    let sh = u & 63;
                    let sc = match st_c {
                        0 => cu64.wrapping_shl(sh),
                        1 => cu64.wrapping_shr(sh),
                        2 => (cv >> sh) as u64,
                        _ => cu64.rotate_right(sh),
                    };
                    (bu64 ^ sc) as i64
                }
            }
            OP_CINC => {
                let inc = if imm != 0 { i64::from(cv == 0) } else { i64::from(cv != 0) };
                bv.wrapping_add(inc)
            }
            _ => bv >> ((cu64 as u32) & 63),
        };
        let rv = if is_alu32_op(op) && imm == 1 { ((rv as u64) & 0xFFFF_FFFF) as i64 } else { rv };
        if ok && fits_i32(rv) {
            scratch_code[base + pc] = encode_insn(OP_LOAD_IMM, a, 0, 0, rv as i32);
            if au < OPT_TRACK_REGS {
                set_bit(&mut st.const_bits, au);
                st.const_val[au] = rv;
                st.zero_hi[au] = val_bit_width(rv);
            }
            return None;
        }
    }

    if is_alu32_op(op) && imm == 1 {
        if au < OPT_TRACK_REGS {
            st.zero_hi[au] = 32;
        }
        return None;
    }

    match op {
        OP_ADD => {
            if cc && cv == 0 {
                scratch_code[base + pc] =
                    if a == b { encode_insn(OP_NOP, 0, 0, 0, 0) } else { encode_insn(OP_MOV, a, b, 0, 0) };
            } else if bc && bv == 0 {
                scratch_code[base + pc] =
                    if a == c { encode_insn(OP_NOP, 0, 0, 0, 0) } else { encode_insn(OP_MOV, a, c, 0, 0) };
            } else if cc && fits_i32(cv) {
                scratch_code[base + pc] = encode_insn(OP_ADD_IMM, a, b, 0, cv as i32);
            } else if bc && fits_i32(bv) {
                scratch_code[base + pc] = encode_insn(OP_ADD_IMM, a, c, 0, bv as i32);
            } else if st.prev_mul_pc != u32::MAX
                && ((b == st.prev_mul_dst && c != st.prev_mul_dst) || (c == st.prev_mul_dst && b != st.prev_mul_dst))
                && (a == st.prev_mul_dst
                    || is_dead_from(scratch_code, base, n, &st.leader_bits, pc + 1, st.prev_mul_dst))
            {
                let acc = if b == st.prev_mul_dst { c } else { b };
                scratch_code[base + st.prev_mul_pc as usize] = encode_insn(OP_NOP, 0, 0, 0, 0);
                scratch_code[base + pc] = encode_insn(OP_MADD, a, st.prev_mul_b, st.prev_mul_c, acc as i32);
            } else if au < OPT_TRACK_REGS && bu < OPT_TRACK_REGS && cu < OPT_TRACK_REGS && a != b && a != c {
                set_bit(&mut st.add_bits, au);
                st.add_lhs[au] = b;
                st.add_rhs[au] = c;
                st.add_lhs_mod[au] = b_mod;
                st.add_rhs_mod[au] = c_mod;
            }
        }
        OP_SUB => {
            if cc && cv == 0 {
                scratch_code[base + pc] =
                    if a == b { encode_insn(OP_NOP, 0, 0, 0, 0) } else { encode_insn(OP_MOV, a, b, 0, 0) };
            } else if cc && cv > i32::MIN as i64 && cv <= i32::MAX as i64 {
                scratch_code[base + pc] = encode_insn(OP_ADD_IMM, a, b, 0, (-cv) as i32);
            } else if st.prev_mul_pc != u32::MAX
                && c == st.prev_mul_dst
                && b != st.prev_mul_dst
                && (a == st.prev_mul_dst
                    || is_dead_from(scratch_code, base, n, &st.leader_bits, pc + 1, st.prev_mul_dst))
            {
                scratch_code[base + st.prev_mul_pc as usize] = encode_insn(OP_NOP, 0, 0, 0, 0);
                scratch_code[base + pc] = encode_insn(OP_MSUB, a, st.prev_mul_b, st.prev_mul_c, b as i32);
            }
        }
        OP_MUL => {
            if (cc && cv == 0) || (bc && bv == 0) {
                scratch_code[base + pc] = encode_insn(OP_LOAD_IMM, a, 0, 0, 0);
                if au < OPT_TRACK_REGS {
                    set_bit(&mut st.const_bits, au);
                    st.const_val[au] = 0;
                    st.zero_hi[au] = 1;
                }
            } else if cc && cv == 1 {
                scratch_code[base + pc] =
                    if a == b { encode_insn(OP_NOP, 0, 0, 0, 0) } else { encode_insn(OP_MOV, a, b, 0, 0) };
            } else if bc && bv == 1 {
                scratch_code[base + pc] =
                    if a == c { encode_insn(OP_NOP, 0, 0, 0, 0) } else { encode_insn(OP_MOV, a, c, 0, 0) };
            } else if cc && pow2_shift(cv as u64) != 0 {
                let k = pow2_shift(cv as u64);
                scratch_code[base + pc] = encode_insn(OP_SHL_IMM, a, b, 0, k as i32);
            } else if bc && pow2_shift(bv as u64) != 0 {
                let k = pow2_shift(bv as u64);
                scratch_code[base + pc] = encode_insn(OP_SHL_IMM, a, c, 0, k as i32);
            } else if cc && mul_add_shl_k(cv) != 0 {
                scratch_code[base + pc] = encode_insn(OP_ADD_SHL, a, b, b, mul_add_shl_k(cv) as i32);
            } else if bc && mul_add_shl_k(bv) != 0 {
                scratch_code[base + pc] = encode_insn(OP_ADD_SHL, a, c, c, mul_add_shl_k(bv) as i32);
            } else {
                st.last_mul_pc = pc as u32;
                st.last_mul_dst = a;
                st.last_mul_b = b;
                st.last_mul_c = c;
            }
        }
        OP_DIV | OP_UDIV => {
            let non_neg = op == OP_UDIV || (b_zh != 0 && b_zh <= 63);
            if cc && cv == 1 {
                scratch_code[base + pc] =
                    if a == b { encode_insn(OP_NOP, 0, 0, 0, 0) } else { encode_insn(OP_MOV, a, b, 0, 0) };
                if au < OPT_TRACK_REGS {
                    st.zero_hi[au] = b_zh;
                }
            } else if non_neg && cc && cv >= 2 && pow2_shift(cv as u64) != 0 {
                let k = pow2_shift(cv as u64);
                scratch_code[base + pc] = encode_insn(OP_LSHR_IMM, a, b, 0, k as i32);
                if au < OPT_TRACK_REGS {
                    st.zero_hi[au] = if b_zh != 0 {
                        if (b_zh as u32) > k { (b_zh as u32 - k) as u8 } else { 1 }
                    } else {
                        (64 - k) as u8
                    };
                }
            } else if b_zh != 0 && b_zh <= 63 && cc && cv >= 3 && cv <= 0x7FFF_FFFF {
                scratch_code[base + pc] = encode_insn(OP_UDIV_IMM, a, b, 0, cv as i32);
                if au < OPT_TRACK_REGS {
                    st.zero_hi[au] = b_zh;
                }
            }
        }
        OP_MOD | OP_UMOD => {
            let non_neg = op == OP_UMOD || (b_zh != 0 && b_zh <= 63);
            if non_neg && cc && cv == 1 {
                scratch_code[base + pc] = encode_insn(OP_LOAD_IMM, a, 0, 0, 0);
                if au < OPT_TRACK_REGS {
                    set_bit(&mut st.const_bits, au);
                    st.const_val[au] = 0;
                    st.zero_hi[au] = 1;
                }
            } else if non_neg && cc && cv >= 2 && pow2_shift(cv as u64) != 0 {
                let k = pow2_shift(cv as u64);
                scratch_code[base + pc] = encode_insn(OP_AND_MASK, a, b, 0, k as i32);
                if au < OPT_TRACK_REGS {
                    st.zero_hi[au] = k as u8;
                }
            } else if b_zh != 0 && b_zh <= 63 && cc && cv >= 3 && cv <= 0x7FFF_FFFF {
                scratch_code[base + pc] = encode_insn(OP_UMOD_IMM, a, b, 0, cv as i32);
                if au < OPT_TRACK_REGS {
                    st.zero_hi[au] = val_bit_width(cv - 1);
                }
            }
        }
        OP_BIT_AND => {
            if (cc && cv == 0) || (bc && bv == 0) {
                scratch_code[base + pc] = encode_insn(OP_LOAD_IMM, a, 0, 0, 0);
                if au < OPT_TRACK_REGS {
                    set_bit(&mut st.const_bits, au);
                    st.const_val[au] = 0;
                    st.zero_hi[au] = 1;
                }
            } else if cc && cv == -1 {
                scratch_code[base + pc] =
                    if a == b { encode_insn(OP_NOP, 0, 0, 0, 0) } else { encode_insn(OP_MOV, a, b, 0, 0) };
            } else if bc && bv == -1 {
                scratch_code[base + pc] =
                    if a == c { encode_insn(OP_NOP, 0, 0, 0, 0) } else { encode_insn(OP_MOV, a, c, 0, 0) };
            } else if cc && low_mask_bits(cv as u64) != 0 {
                let k = low_mask_bits(cv as u64);
                if b_zh != 0 && (b_zh as u32) <= k {
                    scratch_code[base + pc] =
                        if a == b { encode_insn(OP_NOP, 0, 0, 0, 0) } else { encode_insn(OP_MOV, a, b, 0, 0) };
                    if au < OPT_TRACK_REGS {
                        st.zero_hi[au] = b_zh;
                        if a != b && bu < OPT_TRACK_REGS {
                            set_bit(&mut st.copy_bits, au);
                            st.copy_src[au] = b;
                        }
                    }
                } else {
                    if k == 1 {
                        if let Some(next_pc) = try_fuse_tbz(scratch_code, base, n, pc, a, b, 0, st) {
                            return Some(next_pc);
                        }
                    }
                    scratch_code[base + pc] = encode_insn(OP_AND_MASK, a, b, 0, k as i32);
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
            } else if bc && low_mask_bits(bv as u64) != 0 {
                let k = low_mask_bits(bv as u64);
                if c_zh != 0 && (c_zh as u32) <= k {
                    scratch_code[base + pc] =
                        if a == c { encode_insn(OP_NOP, 0, 0, 0, 0) } else { encode_insn(OP_MOV, a, c, 0, 0) };
                    if au < OPT_TRACK_REGS {
                        st.zero_hi[au] = c_zh;
                        if a != c && cu < OPT_TRACK_REGS {
                            set_bit(&mut st.copy_bits, au);
                            st.copy_src[au] = c;
                        }
                    }
                } else {
                    if k == 1 {
                        if let Some(next_pc) = try_fuse_tbz(scratch_code, base, n, pc, a, c, 0, st) {
                            return Some(next_pc);
                        }
                    }
                    scratch_code[base + pc] = encode_insn(OP_AND_MASK, a, c, 0, k as i32);
                    if au < OPT_TRACK_REGS {
                        st.zero_hi[au] = k as u8;
                        if k == 32 && c_sk == 3 && c_ss != a {
                            st.shift_kind[au] = 4;
                            st.shift_src[au] = c_ss;
                            st.shift_amt[au] = c_sa;
                            st.shift_src_mod[au] = c_sm;
                        } else if k == 32 && cu < OPT_TRACK_REGS && a != c {
                            st.shift_kind[au] = 5;
                            st.shift_src[au] = c;
                            st.shift_amt[au] = 0;
                            st.shift_src_mod[au] = c_mod;
                        }
                    }
                }
            } else if cc && pow2_shift(cv as u64) != 0 {
                let bit = pow2_shift(cv as u64) as u8;
                if let Some(next_pc) = try_fuse_tbz(scratch_code, base, n, pc, a, b, bit, st) {
                    return Some(next_pc);
                }
                if au < OPT_TRACK_REGS && b_zh != 0 && c_zh != 0 {
                    st.zero_hi[au] = b_zh.min(c_zh);
                }
            } else if bc && pow2_shift(bv as u64) != 0 {
                let bit = pow2_shift(bv as u64) as u8;
                if let Some(next_pc) = try_fuse_tbz(scratch_code, base, n, pc, a, c, bit, st) {
                    return Some(next_pc);
                }
                if au < OPT_TRACK_REGS && b_zh != 0 && c_zh != 0 {
                    st.zero_hi[au] = b_zh.min(c_zh);
                }
            } else if au < OPT_TRACK_REGS && b_zh != 0 && c_zh != 0 {
                st.zero_hi[au] = b_zh.min(c_zh);
            }
        }
        OP_BIT_OR | OP_BIT_XOR => {
            if cc && cv == 0 {
                scratch_code[base + pc] =
                    if a == b { encode_insn(OP_NOP, 0, 0, 0, 0) } else { encode_insn(OP_MOV, a, b, 0, 0) };
                if au < OPT_TRACK_REGS {
                    st.zero_hi[au] = b_zh;
                }
            } else if bc && bv == 0 {
                scratch_code[base + pc] =
                    if a == c { encode_insn(OP_NOP, 0, 0, 0, 0) } else { encode_insn(OP_MOV, a, c, 0, 0) };
                if au < OPT_TRACK_REGS {
                    st.zero_hi[au] = c_zh;
                }
            } else if au < OPT_TRACK_REGS && b_zh != 0 && c_zh != 0 {
                st.zero_hi[au] = b_zh.max(c_zh);
            }
        }
        OP_SHL | OP_SHR | OP_LSHR => {
            if cc {
                let s = (cv as u64 as u32) & 63;
                if s == 0 {
                    scratch_code[base + pc] =
                        if a == b { encode_insn(OP_NOP, 0, 0, 0, 0) } else { encode_insn(OP_MOV, a, b, 0, 0) };
                    if au < OPT_TRACK_REGS {
                        st.zero_hi[au] = b_zh;
                    }
                } else {
                    let iop = match op {
                        OP_SHL => OP_SHL_IMM,
                        OP_SHR => OP_SHR_IMM,
                        _ => OP_LSHR_IMM,
                    };
                    scratch_code[base + pc] = encode_insn(iop, a, b, 0, s as i32);
                    if au < OPT_TRACK_REGS {
                        if iop == OP_SHL_IMM && bu < OPT_TRACK_REGS && a != b {
                            st.shift_kind[au] = 3;
                            st.shift_src[au] = b;
                            st.shift_amt[au] = s as u8;
                            st.shift_src_mod[au] = b_mod;
                        } else if iop == OP_LSHR_IMM {
                            st.zero_hi[au] = if b_zh != 0 {
                                if (b_zh as u32) > s { (b_zh as u32 - s) as u8 } else { 1 }
                            } else {
                                (64 - s) as u8
                            };
                            if bu < OPT_TRACK_REGS && a != b {
                                st.shift_kind[au] = 1;
                                st.shift_src[au] = b;
                                st.shift_amt[au] = s as u8;
                                st.shift_src_mod[au] = b_mod;
                            }
                        } else if iop == OP_SHR_IMM && b_zh != 0 && b_zh < 64 {
                            st.zero_hi[au] = if (b_zh as u32) > s { (b_zh as u32 - s) as u8 } else { 1 };
                            if b_zh <= 32 && bu < OPT_TRACK_REGS && a != b {
                                st.shift_kind[au] = 2;
                                st.shift_src[au] = b;
                                st.shift_amt[au] = s as u8;
                                st.shift_src_mod[au] = b_mod;
                            }
                        }
                    }
                }
            }
        }
        OP_BIT_BIC => {
            if b == c || (bc && bv == 0) || (cc && cv == -1) {
                scratch_code[base + pc] = encode_insn(OP_LOAD_IMM, a, 0, 0, 0);
                if au < OPT_TRACK_REGS {
                    set_bit(&mut st.const_bits, au);
                    st.const_val[au] = 0;
                    st.zero_hi[au] = 1;
                }
            } else if cc && cv == 0 {
                scratch_code[base + pc] =
                    if a == b { encode_insn(OP_NOP, 0, 0, 0, 0) } else { encode_insn(OP_MOV, a, b, 0, 0) };
                if au < OPT_TRACK_REGS {
                    st.zero_hi[au] = b_zh;
                }
            } else if au < OPT_TRACK_REGS && b_zh != 0 {
                st.zero_hi[au] = b_zh;
            }
        }
        OP_ADD_SHL => {
            if cc && cv == 0 {
                scratch_code[base + pc] =
                    if a == b { encode_insn(OP_NOP, 0, 0, 0, 0) } else { encode_insn(OP_MOV, a, b, 0, 0) };
                if au < OPT_TRACK_REGS {
                    st.zero_hi[au] = b_zh;
                }
            } else if bc && bv == 0 && ((imm as u32) & 0x100) == 0 {
                scratch_code[base + pc] = encode_insn(OP_SHL_IMM, a, c, 0, ((imm as u32) & 63) as i32);
            }
        }
        OP_XOR_SHIFT => {
            let u = imm as u32;
            let st_c = (u >> 6) & 3;
            let is32 = ((u >> 8) & 1) != 0;
            if is32 {
                if au < OPT_TRACK_REGS {
                    st.zero_hi[au] = 32;
                }
            } else {
                let sh = u & 63;
                if cc && cv == 0 {
                    scratch_code[base + pc] =
                        if a == b { encode_insn(OP_NOP, 0, 0, 0, 0) } else { encode_insn(OP_MOV, a, b, 0, 0) };
                    if au < OPT_TRACK_REGS {
                        st.zero_hi[au] = b_zh;
                    }
                } else if bc && bv == 0 {
                    let iop = match st_c {
                        0 => OP_SHL_IMM,
                        1 => OP_LSHR_IMM,
                        2 => OP_SHR_IMM,
                        _ => OP_ROR_IMM,
                    };
                    scratch_code[base + pc] = encode_insn(iop, a, c, 0, sh as i32);
                } else if au < OPT_TRACK_REGS && b_zh != 0 {
                    let c_sh_zh = match st_c {
                        1 => {
                            if c_zh != 0 {
                                if (c_zh as u32) > sh { (c_zh as u32 - sh) as u8 } else { 1 }
                            } else if sh > 0 {
                                (64 - sh) as u8
                            } else {
                                0
                            }
                        }
                        0 if c_zh != 0 && (c_zh as u32) + sh <= 64 => ((c_zh as u32) + sh) as u8,
                        2 if c_zh != 0 && c_zh < 64 => {
                            if (c_zh as u32) > sh {
                                (c_zh as u32 - sh) as u8
                            } else {
                                1
                            }
                        }
                        _ => 0,
                    };
                    if c_sh_zh != 0 {
                        st.zero_hi[au] = b_zh.max(c_sh_zh);
                    }
                }
            }
        }
        OP_CINC => {
            if cc {
                let take = if imm != 0 { cv == 0 } else { cv != 0 };
                scratch_code[base + pc] = if take {
                    encode_insn(OP_ADD_IMM, a, b, 0, 1)
                } else if a == b {
                    encode_insn(OP_NOP, 0, 0, 0, 0)
                } else {
                    encode_insn(OP_MOV, a, b, 0, 0)
                };
            }
        }
        _ => {}
    }
    if (scratch_code[base + pc] & 0xFF) as u8 == op {
        if op == OP_BIT_AND && try_factor_bitwise_dist(scratch_code, base, n, pc, a, b, c, imm, st) {
            return None;
        }
        if let Some(npc) = try_fuse_alu32(scratch_code, base, n, pc, op, a, b, c, mod_stamp, st) {
            return Some(npc);
        }
    }
    None
}
