//! Opt v12-C/D: `MUL`-guarded loop BCE (`i * i <= K`), duplicate `MUL` CSE & dominating inner
//! guard elimination, 2-insn `MUL + CMP_JZ` backedge inversion, post-inversion constant entry-branch
//! & post-loop counted IV folding, and loop-invariant `STORE_IDX64`/`STORE_IDX8` `#0` fusion
//! (1:1 mirror of `opt_mul_loop_bce_and_invert` / `opt_fold_const_branches` in `pass_loop_sr.metal`).

use super::OPT_MAX_FN_INSNS;
use super::analysis::{insn_def, insn_reads, is_dead_from};
use super::inline_pass::is_bit;
use super::pass_loop_sr::{build_tgt_and_leader_bits, find_straight_load_imm_nonneg, is_branch_op, modifies_reg};
use super::post_helpers::compact_nops;
use crate::bytecode::*;

/// Find the PC of a straight-line dominating `OP_LOAD_IMM r, 0` immediately preceding `pos`.
fn find_straight_load_imm_zero_pc(code: &[u64], base: usize, tgt_bits: &[u32; 64], pos: usize, r: u8) -> Option<usize> {
    if pos == 0 {
        return None;
    }
    for k in 0..pos {
        let p = (pos - 1) - k;
        let w = code[base + p];
        let (op, a, _, _, imm) = decode_insn(w);
        if is_branch_op(op) || matches!(op, OP_RET | OP_RET_VOID | OP_TRAP) {
            break;
        }
        if op == OP_LOAD_IMM && a == r {
            let has_hi = p + 1 < pos
                && ((code[base + p + 1] & 0xFF) as u8) == OP_LOAD_HI32
                && (((code[base + p + 1] >> 8) & 0xFF) as u8) == r;
            if !has_hi && imm == 0 {
                return Some(p);
            }
            break;
        }
        if modifies_reg(w, r) || is_bit(tgt_bits, p) {
            break;
        }
    }
    None
}

/// Phase 1b (Opt v12-C): `MUL`-guarded loop BCE (`i * i <= K`), duplicate `MUL` CSE + dominating
/// guard elimination, and 2-insn `MUL + CMP_JZ` backedge inversion (`run_sieve`!).
pub(super) fn opt_mul_loop_bce_and_invert(
    code: &mut [u64],
    base: usize,
    mut live: usize,
    scratch_cap: usize,
    max_reg_plus1: &mut u32,
    old_to_new: &mut [u16; OPT_MAX_FN_INSNS],
) -> usize {
    if live < 6 || live > OPT_MAX_FN_INSNS {
        return live;
    }
    let mut tgt_bits = [0u32; 64];
    let mut leader_bits = [0u32; 64];
    build_tgt_and_leader_bits(code, base, live, &mut tgt_bits, &mut leader_bits);
    let mut did_nop = false;
    for back in 4..live {
        let (jop, _, _, _, jimm) = decode_insn(code[base + back]);
        if jop != OP_JMP {
            continue;
        }
        let hdr_i = (back as i32) + jimm;
        if hdr_i < 1 || (hdr_i as usize) + 3 >= back {
            continue;
        }
        let hdr = hdr_i as usize;
        let (mop, mut r_sq, mb, mc, mimm) = decode_insn(code[base + hdr]);
        let (hop, ha, hb, hc, himm) = decode_insn(code[base + hdr + 1]);
        let (iop, ia, ib, _, iimm) = decode_insn(code[base + back - 1]);
        let hcc = hc & 7;
        if mop != OP_MUL
            || mimm != 0
            || mb != mc
            || r_sq == mb
            || hop != OP_CMP_JZ
            || ha != r_sq
            || (hc & (CMP_FLAG_FLOAT | CMP_FLAG_JNZ)) != 0
            || (hc & CMP_FLAG_IMM8) == 0
            || (hcc != CMP_COND_LE && hcc != CMP_COND_LT)
            || ((hdr + 1) as i32) + himm != (back as i32) + 1
            || is_bit(&tgt_bits, hdr + 1)
            || iop != OP_ADD_IMM
            || ia != mb
            || ib != mb
            || iimm != 1
        {
            continue;
        }
        let iv = mb;
        let mut shape_ok = true;
        for q in (hdr + 2)..(back - 1) {
            if modifies_reg(code[base + q], iv) {
                shape_ok = false;
                break;
            }
        }
        for j in 0..live {
            if !shape_ok {
                break;
            }
            if j == back {
                continue;
            }
            let (bop, _, _, _, bimm) = decode_insn(code[base + j]);
            if is_branch_op(bop) {
                let t = (j as i32) + bimm;
                if t == (hdr as i32) || ((j < hdr || j > back) && t > (hdr as i32) && t <= (back as i32)) {
                    shape_ok = false;
                }
            }
        }
        if !shape_ok {
            continue;
        }
        let lo = find_straight_load_imm_nonneg(code, base, &tgt_bits, hdr, iv, true);
        if !(0..=65535).contains(&lo) {
            continue;
        }
        let hi_imm = if (hc & CMP_FLAG_IMM_SH12) != 0 { (hb as i64) << 12 } else { hb as i64 };
        let hi_max = if hcc == CMP_COND_LE { hi_imm } else { hi_imm - 1 };
        if hi_max < 0 {
            continue;
        }
        let mut r_sq_clobbered = false;
        for q in (hdr + 2)..(back - 1) {
            let qw = code[base + q];
            let (qop, qa, qb, qc, qimm) = decode_insn(qw);
            if qop == OP_BOUNDS_CHK && qc != 0 && qa == iv && qimm > 0 {
                let m = qimm as u64;
                if m >= 65536 || m * m > (hi_max as u64) {
                    code[base + q] = encode_insn(OP_NOP, 0, 0, 0, 0);
                    did_nop = true;
                    continue;
                }
            }
            if qop == OP_MUL && qimm == 0 && qb == iv && qc == iv {
                if q + 1 < back - 1 && !is_bit(&tgt_bits, q + 1) {
                    let (nop, na, nb, nc, _) = decode_insn(code[base + q + 1]);
                    let ncc = nc & 7;
                    if nop == OP_CMP_JZ
                        && na == qa
                        && (nc & (CMP_FLAG_FLOAT | CMP_FLAG_JNZ)) == 0
                        && (nc & CMP_FLAG_IMM8) != 0
                    {
                        let nhi = if (nc & CMP_FLAG_IMM_SH12) != 0 { (nb as i64) << 12 } else { nb as i64 };
                        if (ncc == CMP_COND_LE && nhi >= hi_max) || (ncc == CMP_COND_LT && nhi > hi_max) {
                            code[base + q + 1] = encode_insn(OP_NOP, 0, 0, 0, 0);
                            did_nop = true;
                        }
                    }
                }
                if !r_sq_clobbered {
                    code[base + q] =
                        if qa == r_sq { encode_insn(OP_NOP, 0, 0, 0, 0) } else { encode_insn(OP_MOV, qa, r_sq, 0, 0) };
                    if qa == r_sq {
                        did_nop = true;
                    }
                } else if *max_reg_plus1 < 15 && is_dead_from(code, base, live, &leader_bits, hdr + 2, r_sq) {
                    let r_keep = *max_reg_plus1 as u8;
                    *max_reg_plus1 += 1;
                    code[base + hdr] = encode_insn(OP_MUL, r_keep, iv, iv, 0);
                    code[base + hdr + 1] = encode_insn(OP_CMP_JZ, r_keep, hb, hc, himm);
                    code[base + q] = encode_insn(OP_MOV, qa, r_keep, 0, 0);
                    r_sq = r_keep;
                    r_sq_clobbered = false;
                }
            }
            if modifies_reg(code[base + q], r_sq) {
                r_sq_clobbered = true;
            }
        }
    }
    if did_nop {
        live = compact_nops(code, base, live, old_to_new);
    }

    for _round in 0..2 {
        if live < 6 || live + 1 > scratch_cap || live + 1 > OPT_MAX_FN_INSNS {
            break;
        }
        build_tgt_and_leader_bits(code, base, live, &mut tgt_bits, &mut leader_bits);
        let mut inverted = false;
        for back in 4..live {
            let (jop, _, _, _, jimm) = decode_insn(code[base + back]);
            if jop != OP_JMP {
                continue;
            }
            let hdr_i = (back as i32) + jimm;
            if hdr_i < 0 || (hdr_i as usize) + 3 >= back {
                continue;
            }
            let hdr = hdr_i as usize;
            let (mop, r_k, mb, mc, mimm) = decode_insn(code[base + hdr]);
            let (hop, ha, hb, hc, himm) = decode_insn(code[base + hdr + 1]);
            if mop != OP_MUL
                || mimm != 0
                || mb != mc
                || r_k == mb
                || hop != OP_CMP_JZ
                || ha != r_k
                || (hc & (CMP_FLAG_FLOAT | CMP_FLAG_JNZ)) != 0
                || ((hdr + 1) as i32) + himm != (back as i32) + 1
                || is_bit(&tgt_bits, hdr + 1)
            {
                continue;
            }
            let mut only_back = true;
            for j in 0..live {
                if j == back {
                    continue;
                }
                let (bop, _, _, _, bimm) = decode_insn(code[base + j]);
                if is_branch_op(bop) && (j as i32) + bimm == (hdr as i32) {
                    only_back = false;
                    break;
                }
            }
            if !only_back {
                continue;
            }
            let tail_cnt = live - (back + 1);
            for k in 0..tail_cnt {
                let dst = live - k;
                code[base + dst] = code[base + dst - 1];
            }
            code[base + back] = encode_insn(OP_MUL, r_k, mb, mb, 0);
            code[base + back + 1] =
                encode_insn(OP_CMP_JZ, r_k, hb, hc ^ CMP_FLAG_JNZ, ((hdr + 2) as i32) - ((back + 1) as i32));
            live += 1;
            for np in 0..live {
                if np == back || np == back + 1 {
                    continue;
                }
                let w = code[base + np];
                let (op, a, b, c, imm) = decode_insn(w);
                if is_branch_op(op) {
                    let old_pc = if np < back { np } else { np - 1 };
                    let old_t = (old_pc as i32) + imm;
                    let new_t = if old_t > (back as i32) { old_t + 1 } else { old_t };
                    code[base + np] = encode_insn(op, a, b, c, new_t - (np as i32));
                }
            }
            inverted = true;
            break;
        }
        if !inverted {
            break;
        }
    }
    live
}

/// Phase 3 (Opt v12-D): Post-inversion straight-line constant folding for `MUL` and `CMP_JZ`,
/// exact post-loop IV exit propagation across sequential counted loops, and loop-invariant
/// `OP_STORE_IDX64`/`OP_STORE_IDX8` `#0` (`XZR`/`WZR`) fusion for `[0; N]` fill loops.
pub(super) fn opt_fold_const_branches(
    code: &mut [u64],
    base: usize,
    mut live: usize,
    old_to_new: &mut [u16; OPT_MAX_FN_INSNS],
) -> usize {
    let mut tgt_bits = [0u32; 64];
    let mut leader_bits = [0u32; 64];
    for _pass in 0..2 {
        if live < 3 || live > OPT_MAX_FN_INSNS {
            break;
        }
        build_tgt_and_leader_bits(code, base, live, &mut tgt_bits, &mut leader_bits);
        let mut const_valid = 0u64;
        let mut const_val = [0i64; 64];
        let mut did_change = false;
        for pc in 0..live {
            if is_bit(&tgt_bits, pc) {
                const_valid = 0;
            }
            let w = code[base + pc];
            let (op, a, b, c, imm) = decode_insn(w);
            match op {
                OP_LOAD_IMM => {
                    if a < 64 {
                        const_valid &= !(1u64 << a);
                        let has_hi = pc + 1 < live
                            && !is_bit(&tgt_bits, pc + 1)
                            && ((code[base + pc + 1] & 0xFF) as u8) == OP_LOAD_HI32
                            && (((code[base + pc + 1] >> 8) & 0xFF) as u8) == a;
                        if !has_hi {
                            const_valid |= 1u64 << a;
                            const_val[a as usize] = imm as i64;
                        }
                    }
                }
                OP_MOV => {
                    if a < 64 {
                        if b < 64 && ((const_valid >> b) & 1) != 0 {
                            const_val[a as usize] = const_val[b as usize];
                            const_valid |= 1u64 << a;
                        } else {
                            const_valid &= !(1u64 << a);
                        }
                    }
                }
                OP_ADD_IMM => {
                    if a < 64 {
                        if b < 64 && ((const_valid >> b) & 1) != 0 {
                            const_val[a as usize] = const_val[b as usize].wrapping_add(imm as i64);
                            const_valid |= 1u64 << a;
                        } else {
                            const_valid &= !(1u64 << a);
                        }
                    }
                }
                OP_MUL => {
                    if imm == 0 && b < 64 && c < 64 && ((const_valid >> b) & 1) != 0 && ((const_valid >> c) & 1) != 0 {
                        let bv = const_val[b as usize];
                        let cv = const_val[c as usize];
                        if (-46340..=46340).contains(&bv) && (-46340..=46340).contains(&cv) {
                            let prod = bv * cv;
                            code[base + pc] = encode_insn(OP_LOAD_IMM, a, 0, 0, prod as i32);
                            if a < 64 {
                                const_val[a as usize] = prod;
                                const_valid |= 1u64 << a;
                            }
                        } else if a < 64 {
                            const_valid &= !(1u64 << a);
                        }
                    } else if a < 64 {
                        const_valid &= !(1u64 << a);
                    }
                }
                OP_CMP_JZ => {
                    let mut folded = false;
                    if (c & CMP_FLAG_FLOAT) == 0 && a < 64 && ((const_valid >> a) & 1) != 0 {
                        let (has_rhs, rhs) = if (c & CMP_FLAG_IMM8) != 0 {
                            (true, if (c & CMP_FLAG_IMM_SH12) != 0 { (b as i64) << 12 } else { b as i64 })
                        } else if b < 64 && ((const_valid >> b) & 1) != 0 {
                            (true, const_val[b as usize])
                        } else {
                            (false, 0)
                        };
                        let cc = c & 7;
                        if has_rhs && cc <= CMP_COND_GT {
                            let lhs = const_val[a as usize];
                            let uns = (c & CMP_FLAG_UNSIGNED) != 0;
                            let cond_true = match cc {
                                CMP_COND_EQ => lhs == rhs,
                                CMP_COND_NE => lhs != rhs,
                                CMP_COND_LT => {
                                    if uns {
                                        (lhs as u64) < (rhs as u64)
                                    } else {
                                        lhs < rhs
                                    }
                                }
                                CMP_COND_GE => {
                                    if uns {
                                        (lhs as u64) >= (rhs as u64)
                                    } else {
                                        lhs >= rhs
                                    }
                                }
                                CMP_COND_LE => {
                                    if uns {
                                        (lhs as u64) <= (rhs as u64)
                                    } else {
                                        lhs <= rhs
                                    }
                                }
                                _ => {
                                    if uns {
                                        (lhs as u64) > (rhs as u64)
                                    } else {
                                        lhs > rhs
                                    }
                                }
                            };
                            let taken = if (c & CMP_FLAG_JNZ) != 0 { cond_true } else { !cond_true };
                            if !taken {
                                code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                            } else {
                                code[base + pc] = encode_insn(OP_JMP, 0, 0, 0, imm);
                                const_valid = 0;
                            }
                            did_change = true;
                            folded = true;
                        }
                    }
                    // On an inverted single-entry loop backedge: fuse loop-invariant `#0` stores + propagate exit IV.
                    if !folded && imm < 0 {
                        let body_i = (pc as i32) + imm;
                        if body_i >= 1 && (body_i as usize) < pc {
                            let body = body_i as usize;
                            let mut single_entry = true;
                            for j in 0..live {
                                if j == pc {
                                    continue;
                                }
                                let (bop, _, _, _, bimm) = decode_insn(code[base + j]);
                                if is_branch_op(bop) {
                                    let t = (j as i32) + bimm;
                                    if t == (body as i32)
                                        || ((j < body || j > pc) && t > (body as i32) && t <= (pc as i32))
                                    {
                                        single_entry = false;
                                        break;
                                    }
                                }
                            }
                            if single_entry {
                                // Loop-invariant `STORE_IDX64`/`STORE_IDX8` `#0` (`XZR`/`WZR`) fusion!
                                for q in body..pc {
                                    let (qop, qa, qb, qc, qimm) = decode_insn(code[base + q]);
                                    if (qop == OP_STORE_IDX64 || qop == OP_STORE_IDX8) && qimm == 0 {
                                        let mut qc_inv = true;
                                        for m in body..=pc {
                                            if modifies_reg(code[base + m], qc) {
                                                qc_inv = false;
                                                break;
                                            }
                                        }
                                        if qc_inv {
                                            if let Some(lpc) =
                                                find_straight_load_imm_zero_pc(code, base, &tgt_bits, body, qc)
                                            {
                                                code[base + q] = encode_insn(qop, qa, qb, 0, 1);
                                                let mut dead_in_loop = true;
                                                for m in (lpc + 1)..=pc {
                                                    let mw = code[base + m];
                                                    let (mop, _, _, _, mimm) = decode_insn(mw);
                                                    if insn_reads(mw, qc)
                                                        || matches!(mop, OP_RET | OP_RET_VOID | OP_TRAP)
                                                    {
                                                        dead_in_loop = false;
                                                        break;
                                                    }
                                                    if is_branch_op(mop) {
                                                        let t = (m as i32) + mimm;
                                                        if t < (body as i32) || t > (pc as i32) + 1 {
                                                            dead_in_loop = false;
                                                            break;
                                                        }
                                                    }
                                                }
                                                if dead_in_loop
                                                    && (pc + 1 >= live
                                                        || is_dead_from(code, base, live, &leader_bits, pc + 1, qc))
                                                {
                                                    code[base + lpc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                                                    did_change = true;
                                                }
                                            }
                                        }
                                    }
                                }
                                // Exact counted-loop exit IV propagation (`iv == hi_excl`) to untargeted fallthrough.
                                if pc + 1 < live
                                    && !is_bit(&tgt_bits, pc + 1)
                                    && a < 64
                                    && (c & CMP_FLAG_FLOAT) == 0
                                    && (c & CMP_FLAG_JNZ) != 0
                                    && (c & CMP_FLAG_IMM8) != 0
                                    && ((c & 7) == CMP_COND_LT || (c & 7) == CMP_COND_LE)
                                {
                                    let (iop, ia, ib, _, iimm) = decode_insn(code[base + pc - 1]);
                                    if iop == OP_ADD_IMM && ia == a && ib == a && iimm == 1 {
                                        let mut iv_inv = true;
                                        for q in body..(pc - 1) {
                                            if modifies_reg(code[base + q], a) {
                                                iv_inv = false;
                                                break;
                                            }
                                        }
                                        if iv_inv {
                                            let hi_imm =
                                                if (c & CMP_FLAG_IMM_SH12) != 0 { (b as i64) << 12 } else { b as i64 };
                                            let hi_excl = if (c & 7) == CMP_COND_LT { hi_imm } else { hi_imm + 1 };
                                            let lo =
                                                find_straight_load_imm_nonneg(code, base, &tgt_bits, body, a, true);
                                            if lo >= 0 && lo < hi_excl {
                                                const_valid = 1u64 << a;
                                                const_val[a as usize] = hi_excl;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                OP_JMP | OP_RET | OP_RET_VOID | OP_TRAP => const_valid = 0,
                _ => {
                    if let Some(d) = insn_def(w) {
                        if d < 64 {
                            const_valid &= !(1u64 << d);
                        }
                    }
                    if op == OP_LOAD_HI32 && a < 64 {
                        const_valid &= !(1u64 << a);
                    } else if op == OP_LDP64 && c < 64 {
                        const_valid &= !(1u64 << c);
                    }
                }
            }
        }
        if did_change {
            live = compact_nops(code, base, live, old_to_new);
        } else {
            break;
        }
    }
    live
}

fn is_same_or_straight_mov_src(
    code: &[u64],
    base: usize,
    tgt_bits: &[u32; 64],
    before_pc: usize,
    dst_r: u8,
    cand_r: u8,
) -> bool {
    if dst_r == cand_r {
        return true;
    }
    for k in 0..before_pc {
        let p = (before_pc - 1) - k;
        let w = code[base + p];
        let (op, a, b, _, _) = decode_insn(w);
        if is_branch_op(op) || matches!(op, OP_RET | OP_RET_VOID | OP_TRAP) {
            return false;
        }
        if op == OP_MOV && a == dst_r && b == cand_r {
            return true;
        }
        if modifies_reg(w, dst_r) || modifies_reg(w, cand_r) || is_bit(tgt_bits, p) {
            return false;
        }
    }
    false
}

/// Opt v13-B: Self-recursive early-exit base-case guard specialization (`fib`, `quicksort`, etc.).
/// When a function begins with `0: CMP_JZ(params) -> +2; 1: RET_VOID | RET r_p`, insert the inverted
/// 1-insn guard right before self-recursive `OP_CALL` sites whose destination already holds the
/// base-case return value (or is dead for void calls), eliminating base-case `BL`+`RET` calls!
pub(super) fn opt_guard_self_recursive_calls(
    code: &mut [u64],
    base: usize,
    mut live: usize,
    old_pc: u32,
    param_count: u32,
    scratch_cap: usize,
) -> usize {
    if live < 4 || param_count == 0 || param_count > 8 || live >= OPT_MAX_FN_INSNS {
        return live;
    }
    let (op0, a0, b0, c0, imm0) = decode_insn(code[base]);
    let (op1, a1, _, _, _) = decode_insn(code[base + 1]);
    let p_lim = param_count as u8;
    if op0 != OP_CMP_JZ || imm0 != 2 || a0 >= p_lim || ((c0 & CMP_FLAG_IMM8) == 0 && b0 >= p_lim) {
        return live;
    }
    let is_void = op1 == OP_RET_VOID;
    if !is_void && !(op1 == OP_RET && a1 < p_lim) {
        return live;
    }
    for q in 1..live {
        let (qop, _, _, _, qimm) = decode_insn(code[base + q]);
        if is_branch_op(qop) && (q as i32) + qimm == 0 {
            return live;
        }
    }

    let mut tgt_bits = [0u32; 64];
    let mut leader_bits = [0u32; 64];
    let mut inserted = 0usize;
    for _round in 0..2 {
        if live + 1 > scratch_cap || live + 1 > OPT_MAX_FN_INSNS {
            break;
        }
        build_tgt_and_leader_bits(code, base, live, &mut tgt_bits, &mut leader_bits);
        let mut did_one = false;
        for pc in 2..live {
            let (cop, ca, cb, cc, cimm) = decode_insn(code[base + pc]);
            if cop != OP_CALL {
                continue;
            }
            if (cimm as u32) != old_pc || (cc as u32) != param_count || (cb as u32) + (cc as u32) > 255 {
                continue;
            }
            if is_void {
                if pc + 1 < live && !is_dead_from(code, base, live, &leader_bits, pc + 1, ca) {
                    continue;
                }
            } else if ca != cb.wrapping_add(a1) {
                continue;
            }
            let ga = cb.wrapping_add(a0);
            let gb = if (c0 & CMP_FLAG_IMM8) != 0 { b0 } else { cb.wrapping_add(b0) };
            let gc = c0 ^ CMP_FLAG_JNZ;
            let guard_w = encode_insn(OP_CMP_JZ, ga, gb, gc, 2);
            if code[base + pc - 1] == guard_w {
                continue;
            }
            // If Round 2 copy-propagated an existing guard right before `pc`, canonicalize in-place
            // instead of inserting a duplicate guard!
            let (pop, pa, pb, pc_fl, pimm) = decode_insn(code[base + pc - 1]);
            if pop == OP_CMP_JZ
                && pc_fl == gc
                && pimm == 2
                && is_same_or_straight_mov_src(code, base, &tgt_bits, pc - 1, ga, pa)
                && (((c0 & CMP_FLAG_IMM8) != 0 && pb == gb)
                    || ((c0 & CMP_FLAG_IMM8) == 0
                        && is_same_or_straight_mov_src(code, base, &tgt_bits, pc - 1, gb, pb)))
            {
                code[base + pc - 1] = guard_w;
                continue;
            }
            let tail_cnt = live - pc;
            for k in 0..tail_cnt {
                let dst = live - k;
                code[base + dst] = code[base + dst - 1];
            }
            code[base + pc] = guard_w;
            live += 1;
            for np in 0..live {
                if np == pc {
                    continue;
                }
                let nw = code[base + np];
                let (nop, na, nb, nc, nimm) = decode_insn(nw);
                if is_branch_op(nop) {
                    let old_q = if np < pc { np } else { np - 1 };
                    let old_t = (old_q as i32) + nimm;
                    let new_t = if old_t > (pc as i32) { old_t + 1 } else { old_t };
                    code[base + np] = encode_insn(nop, na, nb, nc, new_t - (np as i32));
                }
            }
            inserted += 1;
            did_one = true;
            break;
        }
        if !did_one || inserted >= 2 {
            break;
        }
    }
    live
}

/// Opt v13-C: Non-escaping single-block small-`ALLOCA` SROA (<= 64 bytes) with `OP_LOAD_IMM` /
/// `OP_RODATA_ADDR` / live-register slot forwarding (`&str` literals, `Option`/`Result` temporaries, `Vec3`).
pub(super) fn opt_sroa_local_alloca(
    code: &mut [u64],
    base: usize,
    mut live: usize,
    param_count: u32,
    old_to_new: &mut [u16; OPT_MAX_FN_INSNS],
) -> usize {
    if live < 3 || live > OPT_MAX_FN_INSNS {
        return live;
    }
    let mut tgt_bits = [0u32; 64];
    let mut leader_bits = [0u32; 64];
    build_tgt_and_leader_bits(code, base, live, &mut tgt_bits, &mut leader_bits);
    let mut did_any = false;
    let mut def_kind = [0u8; 64];
    let mut def_imm = [0i32; 64];
    let mut reg_ver = [0u16; 64];
    let mut slot_kind = [0u8; 8];
    let mut slot_imm = [0i32; 8];
    let mut slot_reg = [0u8; 8];
    let mut slot_ver = [0u16; 8];

    for ap in 0..live {
        let (op, ra, _, _, sz) = decode_insn(code[base + ap]);
        if op != OP_ALLOCA || sz <= 0 || sz > 64 || (ra as u32) < param_count || ra >= 64 {
            continue;
        }
        let mut blk_end = live;
        let mut redefined = false;
        let mut ok = true;
        for q in (ap + 1)..live {
            if is_bit(&tgt_bits, q) {
                blk_end = q;
                break;
            }
            let qw = code[base + q];
            let (qop, qa, qb, qc, qimm) = decode_insn(qw);
            if is_branch_op(qop) || matches!(qop, OP_RET | OP_RET_VOID | OP_TRAP) {
                if insn_reads(qw, ra) {
                    ok = false;
                }
                blk_end = q;
                break;
            }
            if qop == OP_STORE64 && qa == ra {
                if qb == ra || qimm < 0 || qimm > 56 || qimm + 8 > sz || (qimm & 7) != 0 {
                    ok = false;
                    break;
                }
            } else if qop == OP_STP64 && qa == ra {
                if qb == ra || qc == ra || qimm < 0 || qimm > 48 || qimm + 16 > sz || (qimm & 7) != 0 {
                    ok = false;
                    break;
                }
            } else if qop == OP_LOAD64 && qb == ra {
                if qimm < 0 || qimm > 56 || qimm + 8 > sz || (qimm & 7) != 0 {
                    ok = false;
                    break;
                }
                if qa == ra {
                    redefined = true;
                    blk_end = q + 1;
                    break;
                }
            } else if insn_reads(qw, ra) {
                ok = false;
                break;
            } else if modifies_reg(qw, ra) {
                redefined = true;
                blk_end = q;
                break;
            }
        }
        if !ok {
            continue;
        }
        if !redefined && blk_end < live && !is_dead_from(code, base, live, &leader_bits, blk_end, ra) {
            continue;
        }

        for pass_idx in 0..2 {
            def_kind.fill(0);
            reg_ver.fill(0);
            // `OP_ALLOCA` deterministically zero-initializes all `[0..sz)` bytes in VM & ARM64.
            slot_kind.fill(1);
            slot_imm.fill(0);
            for q in (ap + 1)..blk_end {
                let qw = code[base + q];
                let (qop, qa, qb, qc, qimm) = decode_insn(qw);
                if qop == OP_STORE64 && qa == ra {
                    let s = (qimm as usize) >> 3;
                    let qbu = qb as usize;
                    if qbu >= 64 {
                        ok = false;
                        break;
                    }
                    if def_kind[qbu] != 0 {
                        slot_kind[s] = def_kind[qbu];
                        slot_imm[s] = def_imm[qbu];
                    } else {
                        slot_kind[s] = 3;
                        slot_reg[s] = qb;
                        slot_ver[s] = reg_ver[qbu];
                    }
                    if pass_idx == 1 {
                        code[base + q] = encode_insn(OP_NOP, 0, 0, 0, 0);
                    }
                } else if qop == OP_STP64 && qa == ra {
                    let s0 = (qimm as usize) >> 3;
                    let qbu = qb as usize;
                    let qcu = qc as usize;
                    if qbu >= 64 || qcu >= 64 {
                        ok = false;
                        break;
                    }
                    if def_kind[qbu] != 0 {
                        slot_kind[s0] = def_kind[qbu];
                        slot_imm[s0] = def_imm[qbu];
                    } else {
                        slot_kind[s0] = 3;
                        slot_reg[s0] = qb;
                        slot_ver[s0] = reg_ver[qbu];
                    }
                    if def_kind[qcu] != 0 {
                        slot_kind[s0 + 1] = def_kind[qcu];
                        slot_imm[s0 + 1] = def_imm[qcu];
                    } else {
                        slot_kind[s0 + 1] = 3;
                        slot_reg[s0 + 1] = qc;
                        slot_ver[s0 + 1] = reg_ver[qcu];
                    }
                    if pass_idx == 1 {
                        code[base + q] = encode_insn(OP_NOP, 0, 0, 0, 0);
                    }
                } else if qop == OP_LOAD64 && qb == ra {
                    let s = (qimm as usize) >> 3;
                    match slot_kind[s] {
                        1 => {
                            if pass_idx == 1 {
                                code[base + q] = encode_insn(OP_LOAD_IMM, qa, 0, 0, slot_imm[s]);
                            }
                        }
                        2 => {
                            if pass_idx == 1 {
                                code[base + q] = encode_insn(OP_RODATA_ADDR, qa, 0, 0, slot_imm[s]);
                            }
                        }
                        3 => {
                            let sr = slot_reg[s];
                            if reg_ver[sr as usize] != slot_ver[s] {
                                ok = false;
                                break;
                            }
                            if pass_idx == 1 {
                                code[base + q] = if qa == sr {
                                    encode_insn(OP_NOP, 0, 0, 0, 0)
                                } else {
                                    encode_insn(OP_MOV, qa, sr, 0, 0)
                                };
                            }
                        }
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                    if (qa as usize) < 64 {
                        def_kind[qa as usize] = 0;
                        reg_ver[qa as usize] = (q + 1) as u16;
                    }
                } else {
                    if qop == OP_LOAD_IMM && (qa as usize) < 64 {
                        let has_hi = q + 1 < blk_end
                            && (code[base + q + 1] & 0xFF) as u8 == OP_LOAD_HI32
                            && (((code[base + q + 1] >> 8) & 0xFF) as u8) == qa;
                        def_kind[qa as usize] = if has_hi { 0 } else { 1 };
                        def_imm[qa as usize] = qimm;
                        reg_ver[qa as usize] = (q + 1) as u16;
                    } else if qop == OP_RODATA_ADDR && (qa as usize) < 64 {
                        def_kind[qa as usize] = 2;
                        def_imm[qa as usize] = qimm;
                        reg_ver[qa as usize] = (q + 1) as u16;
                    } else {
                        if let Some(d) = insn_def(qw) {
                            if (d as usize) < 64 {
                                def_kind[d as usize] = 0;
                                reg_ver[d as usize] = (q + 1) as u16;
                            }
                        }
                        if qop == OP_LOAD_HI32 && (qa as usize) < 64 {
                            def_kind[qa as usize] = 0;
                            reg_ver[qa as usize] = (q + 1) as u16;
                        } else if qop == OP_LDP64 {
                            if (qa as usize) < 64 {
                                def_kind[qa as usize] = 0;
                                reg_ver[qa as usize] = (q + 1) as u16;
                            }
                            if (qc as usize) < 64 {
                                def_kind[qc as usize] = 0;
                                reg_ver[qc as usize] = (q + 1) as u16;
                            }
                        }
                    }
                }
            }
            if !ok {
                break;
            }
            if pass_idx == 1 {
                code[base + ap] = encode_insn(OP_NOP, 0, 0, 0, 0);
                // Clean up newly dead single-word `LOAD_IMM` / `RODATA_ADDR` producers in `(ap+1)..blk_end`.
                for q in (ap + 1)..blk_end {
                    let (qop, qa, _, _, _) = decode_insn(code[base + q]);
                    if qop == OP_RODATA_ADDR || qop == OP_LOAD_IMM {
                        let has_hi = qop == OP_LOAD_IMM
                            && q + 1 < live
                            && !is_bit(&tgt_bits, q + 1)
                            && (code[base + q + 1] & 0xFF) as u8 == OP_LOAD_HI32
                            && (((code[base + q + 1] >> 8) & 0xFF) as u8) == qa;
                        if !has_hi && q + 1 < live && is_dead_from(code, base, live, &leader_bits, q + 1, qa) {
                            code[base + q] = encode_insn(OP_NOP, 0, 0, 0, 0);
                        }
                    }
                }
                did_any = true;
            }
        }
    }

    if did_any {
        live = compact_nops(code, base, live, old_to_new);
    }
    live
}
