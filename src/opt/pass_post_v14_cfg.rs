//! Opt v14 CFG & loop passes (1:1 mirror of `pass_post_v14_cfg.metal`):
//! - 14-F1: Post-LICM constant-branch folding (entry single-def `LOAD_IMM` vs straight-line `LOAD_IMM`).
//! - 14-F2: Dominating incoming-edge redundant `OP_CMP_JZ` elimination (`quicksort`).
//! - 14-F3: Post-loop monotonic sub-IV `OP_BOUNDS_CHK` elimination (`quicksort` Lomuto pivot swap).
//! - 14-F4: Tail-recursion loop invariant `OP_LDP64` + `OP_BOUNDS_CHK` backedge retargeting.

use super::OPT_MAX_FN_INSNS;
use super::analysis::{insn_def, insn_reads, is_dead_from, replace_reg_reads};
use super::inline_pass::{is_bit, set_bit};
use super::pass_loop_sr::{build_tgt_and_leader_bits, is_branch_op, modifies_reg};
use super::post_helpers::compact_nops;
use crate::bytecode::*;

/// Returns true iff every incoming CFG edge to block leader `l_pc` proves integer condition `(a, b, fl)`
/// (where `fl` has `FLOAT=0, IMM8=0, JNZ=0`).
fn all_incoming_prove_cmp(code: &[u64], base: usize, live: usize, l_pc: usize, a: u8, b: u8, fl: u8) -> bool {
    if l_pc == 0 {
        return false;
    }
    let mut edge_cnt = 0u32;
    let (pop, pa, pb, pfl, _) = decode_insn(code[base + l_pc - 1]);
    if !matches!(pop, OP_JMP | OP_RET | OP_RET_VOID | OP_TRAP) {
        let fall_ok = pop == OP_CMP_JZ
            && pa == a
            && pb == b
            && (pfl == fl || ((pfl & CMP_FLAG_JNZ) != 0 && (pfl & !CMP_FLAG_JNZ) == (fl ^ 1)));
        if !fall_ok {
            return false;
        }
        edge_cnt += 1;
    }
    for j in 0..live {
        let (jop, ja, jb, jfl, jimm) = decode_insn(code[base + j]);
        if is_branch_op(jop) && (j as i32) + jimm == (l_pc as i32) {
            let br_ok = jop == OP_CMP_JZ
                && ja == a
                && jb == b
                && (jfl == (fl | CMP_FLAG_JNZ) || ((jfl & CMP_FLAG_JNZ) == 0 && jfl == (fl ^ 1)));
            if !br_ok {
                return false;
            }
            edge_cnt += 1;
        }
    }
    edge_cnt > 0
}

#[inline]
fn eval_int_cmp(va: i64, vb: i64, cc: u8, uns: bool) -> bool {
    if uns {
        let (ua, ub) = (va as u64, vb as u64);
        match cc {
            CMP_COND_EQ => ua == ub,
            CMP_COND_NE => ua != ub,
            CMP_COND_LT => ua < ub,
            CMP_COND_GE => ua >= ub,
            CMP_COND_LE => ua <= ub,
            _ => ua > ub,
        }
    } else {
        match cc {
            CMP_COND_EQ => va == vb,
            CMP_COND_NE => va != vb,
            CMP_COND_LT => va < vb,
            CMP_COND_GE => va >= vb,
            CMP_COND_LE => va <= vb,
            _ => va > vb,
        }
    }
}

/// Opt v14-F1..3: Post-LICM const-branch fold, dominating incoming-edge redundant `CMP_JZ` elim,
/// and post-loop monotonic sub-IV `BOUNDS_CHK` elimination (`run_sieve`, `quicksort`).
pub(super) fn opt_post_v14_quicksort_and_const_br(
    code: &mut [u64],
    base: usize,
    mut live: usize,
    param_count: u32,
    old_to_new: &mut [u16; OPT_MAX_FN_INSNS],
) -> usize {
    if live < 4 || live > OPT_MAX_FN_INSNS {
        return live;
    }
    let mut tgt_bits = [0u32; 64];
    let mut leader_bits = [0u32; 64];
    build_tgt_and_leader_bits(code, base, live, &mut tgt_bits, &mut leader_bits);

    let mut def_cnt = [0u8; 64];
    let mut sdef_pc = [0u16; 64];
    let mut sdef_val = [0i32; 64];
    let mut entry_end = live;
    for pc in 0..live {
        if pc > 0 && is_bit(&tgt_bits, pc) {
            entry_end = pc;
            break;
        }
        let op = (code[base + pc] & 0xFF) as u8;
        if is_branch_op(op) || matches!(op, OP_RET | OP_RET_VOID | OP_TRAP) {
            entry_end = pc;
            break;
        }
    }
    for r in 0..64 {
        def_cnt[r] = if (r as u32) < param_count { 2 } else { 0 };
    }
    for pc in 0..live {
        let w = code[base + pc];
        let (op, a, _, c, imm) = decode_insn(w);
        if op == OP_LOAD_HI32 {
            if (a as usize) < 64 {
                def_cnt[a as usize] = 2;
            }
        } else if op == OP_LDP64 {
            if (a as usize) < 64 {
                def_cnt[a as usize] = 2;
            }
            if (c as usize) < 64 {
                def_cnt[c as usize] = 2;
            }
        } else if let Some(d) = insn_def(w) {
            let du = d as usize;
            if du < 64 {
                if def_cnt[du] == 0 && op == OP_LOAD_IMM && pc < entry_end {
                    def_cnt[du] = 1;
                    sdef_pc[du] = pc as u16;
                    sdef_val[du] = imm;
                } else {
                    def_cnt[du] = 2;
                }
            }
        }
    }

    let mut changed = false;
    for pc in 1..live {
        let (op, a, b, fl, imm) = decode_insn(code[base + pc]);
        if op != OP_CMP_JZ || (fl & CMP_FLAG_FLOAT) != 0 {
            continue;
        }
        let mut a_val_ok = (a as usize) < 64 && def_cnt[a as usize] == 1 && (sdef_pc[a as usize] as usize) < pc;
        let mut a_val = if a_val_ok { sdef_val[a as usize] as i64 } else { 0 };
        let mut b_val_ok = (fl & CMP_FLAG_IMM8) != 0
            || ((b as usize) < 64 && def_cnt[b as usize] == 1 && (sdef_pc[b as usize] as usize) < pc);
        let mut b_val = if (fl & CMP_FLAG_IMM8) != 0 {
            if (fl & CMP_FLAG_IMM_SH12) != 0 { (b as i64) << 12 } else { b as i64 }
        } else if b_val_ok {
            sdef_val[b as usize] as i64
        } else {
            0
        };
        if !is_bit(&tgt_bits, pc) {
            let mut a_mod = false;
            let mut b_mod = (fl & CMP_FLAG_IMM8) != 0;
            for k in 0..pc {
                let p = (pc - 1) - k;
                let pw = code[base + p];
                let (pop, pa, _, _, pimm) = decode_insn(pw);
                if is_branch_op(pop) || matches!(pop, OP_RET | OP_RET_VOID | OP_TRAP) {
                    break;
                }
                if !a_mod && !a_val_ok && pop == OP_LOAD_IMM && pa == a {
                    let has_hi = p + 1 < pc
                        && (code[base + p + 1] & 0xFF) as u8 == OP_LOAD_HI32
                        && (((code[base + p + 1] >> 8) & 0xFF) as u8) == a;
                    if !has_hi {
                        a_val_ok = true;
                        a_val = pimm as i64;
                    }
                    a_mod = true;
                } else if modifies_reg(pw, a) {
                    a_mod = true;
                }
                if !b_mod && !b_val_ok && pop == OP_LOAD_IMM && pa == b {
                    let has_hi = p + 1 < pc
                        && (code[base + p + 1] & 0xFF) as u8 == OP_LOAD_HI32
                        && (((code[base + p + 1] >> 8) & 0xFF) as u8) == b;
                    if !has_hi {
                        b_val_ok = true;
                        b_val = pimm as i64;
                    }
                    b_mod = true;
                } else if (fl & CMP_FLAG_IMM8) == 0 && modifies_reg(pw, b) {
                    b_mod = true;
                }
                if is_bit(&tgt_bits, p) {
                    break;
                }
            }
        }
        if a_val_ok && b_val_ok {
            let cond_t = eval_int_cmp(a_val, b_val, fl & 7, (fl & CMP_FLAG_UNSIGNED) != 0);
            let taken = if (fl & CMP_FLAG_JNZ) != 0 { cond_t } else { !cond_t };
            code[base + pc] = if taken { encode_insn(OP_JMP, 0, 0, 0, imm) } else { encode_insn(OP_NOP, 0, 0, 0, 0) };
            changed = true;
            continue;
        }
        if (fl & (CMP_FLAG_IMM8 | CMP_FLAG_JNZ)) == 0 {
            let mut l_pc = pc;
            let mut ab_clean = true;
            if !is_bit(&tgt_bits, pc) {
                for k in 0..pc {
                    let p = (pc - 1) - k;
                    let pw = code[base + p];
                    let pop = (pw & 0xFF) as u8;
                    if is_branch_op(pop) || matches!(pop, OP_RET | OP_RET_VOID | OP_TRAP) {
                        l_pc = p + 1;
                        break;
                    }
                    if modifies_reg(pw, a) || modifies_reg(pw, b) {
                        ab_clean = false;
                        break;
                    }
                    if is_bit(&tgt_bits, p) {
                        l_pc = p;
                        break;
                    }
                    if p == 0 {
                        ab_clean = false;
                        break;
                    }
                }
            }
            if ab_clean && l_pc > 0 && all_incoming_prove_cmp(code, base, live, l_pc, a, b, fl) {
                code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                changed = true;
            }
        }
    }
    if changed {
        live = compact_nops(code, base, live, old_to_new);
        build_tgt_and_leader_bits(code, base, live, &mut tgt_bits, &mut leader_bits);
    }

    let mut bce_changed = false;
    for back in 2..live {
        if back + 1 >= live {
            continue;
        }
        let (bop, iv, hi_r, bfl, bimm) = decode_insn(code[base + back]);
        if bop != OP_CMP_JZ
            || (bfl & (CMP_FLAG_FLOAT | CMP_FLAG_IMM8)) != 0
            || (bfl & CMP_FLAG_JNZ) == 0
            || (bfl & CMP_FLAG_UNSIGNED) == 0
            || (bfl & 7) != CMP_COND_LT
        {
            continue;
        }
        let body_i = (back as i32) + bimm;
        if body_i < 1 || (body_i as usize) >= back {
            continue;
        }
        let body = body_i as usize;
        let (iop, ia, ib, _, iimm) = decode_insn(code[base + back - 1]);
        if iop != OP_ADD_IMM || ia != iv || ib != iv || iimm != 1 {
            continue;
        }
        let mut loop_ok = true;
        for q in body..(back - 1) {
            let qw = code[base + q];
            if modifies_reg(qw, iv) || modifies_reg(qw, hi_r) {
                loop_ok = false;
                break;
            }
            let (qop, _, _, _, qimm) = decode_insn(qw);
            if is_branch_op(qop) && qimm <= 0 {
                loop_ok = false;
                break;
            }
        }
        if !loop_ok {
            continue;
        }
        let mut pre_end = body;
        let (pop, pa, pb, pfl, pimm) = decode_insn(code[base + body - 1]);
        if pop == OP_CMP_JZ
            && pa == iv
            && pb == hi_r
            && pfl == (bfl ^ CMP_FLAG_JNZ)
            && ((body - 1) as i32) + pimm == (back as i32) + 1
        {
            pre_end = body - 1;
        }
        for j in 0..live {
            if j == back || (j >= pre_end && j <= back) {
                continue;
            }
            let (jop, _, _, _, jimm) = decode_insn(code[base + j]);
            if is_branch_op(jop) {
                let t = (j as i32) + jimm;
                if t >= (body as i32) && t <= (back as i32) {
                    loop_ok = false;
                    break;
                }
            }
        }
        if !loop_ok {
            continue;
        }
        let mut iv_init_reg = 0xFFu8;
        let mut iv_init_imm = -1i64;
        let mut len_reg = 0xFFu8;
        let mut iv_seen = false;
        let mut mod_after = [0u32; 8];
        let mut pre_l = 0usize;
        if pre_end > 0 {
            for k in 0..pre_end {
                let p = (pre_end - 1) - k;
                let pw = code[base + p];
                let (op, a, b, c, imm) = decode_insn(pw);
                if is_branch_op(op) || matches!(op, OP_RET | OP_RET_VOID | OP_TRAP) {
                    pre_l = p + 1;
                    break;
                }
                if !iv_seen {
                    if op == OP_MOV && a == iv && !is_bit(&mod_after, b as usize) {
                        iv_init_reg = b;
                        iv_seen = true;
                    } else if op == OP_LOAD_IMM && a == iv && imm >= 0 {
                        iv_init_imm = imm as i64;
                        iv_seen = true;
                    } else if modifies_reg(pw, iv) {
                        iv_seen = true;
                    }
                }
                if op == OP_BOUNDS_CHK && c == 0 && a == hi_r && !is_bit(&mod_after, hi_r as usize) {
                    if len_reg == 0xFF && !is_bit(&mod_after, b as usize) {
                        len_reg = b;
                    }
                }
                if let Some(d) = insn_def(pw) {
                    set_bit(&mut mod_after, d as usize);
                }
                if op == OP_LOAD_HI32 {
                    set_bit(&mut mod_after, a as usize);
                } else if op == OP_LDP64 {
                    set_bit(&mut mod_after, c as usize);
                }
                if is_bit(&tgt_bits, p) {
                    pre_l = p;
                    break;
                }
            }
        }
        if len_reg == 0xFF || (iv_init_reg == 0xFF && iv_init_imm < 0) {
            continue;
        }
        let mut len_inv = true;
        for q in body..back {
            if modifies_reg(code[base + q], len_reg) {
                len_inv = false;
                break;
            }
        }
        if !len_inv {
            continue;
        }
        let init_le_hi = if iv_init_imm == 0 {
            true
        } else if iv_init_reg != 0xFF
            && pre_l > 0
            && !is_bit(&mod_after, iv_init_reg as usize)
            && !is_bit(&mod_after, hi_r as usize)
        {
            all_incoming_prove_cmp(code, base, live, pre_l, iv_init_reg, hi_r, CMP_COND_LT | CMP_FLAG_UNSIGNED)
        } else {
            false
        };
        if !init_le_hi {
            continue;
        }
        for q in (back + 1)..live {
            if is_bit(&tgt_bits, q) {
                break;
            }
            let qw = code[base + q];
            let (qop, sub_r, qb, qc, _) = decode_insn(qw);
            if qop == OP_BOUNDS_CHK && qc == 0 && qb == len_reg && sub_r != iv {
                let mut sub_ok = false;
                let mut init_mod = false;
                for k in 0..pre_end {
                    let p = (pre_end - 1) - k;
                    let pw = code[base + p];
                    let (op, a, b, _, imm) = decode_insn(pw);
                    if is_branch_op(op) || matches!(op, OP_RET | OP_RET_VOID | OP_TRAP) {
                        break;
                    }
                    if op == OP_MOV && a == sub_r {
                        if (iv_init_reg != 0xFF && b == iv_init_reg && !init_mod) || b == iv {
                            sub_ok = true;
                        }
                        break;
                    } else if op == OP_LOAD_IMM && a == sub_r && iv_init_imm >= 0 && (imm as i64) == iv_init_imm {
                        sub_ok = true;
                        break;
                    } else if modifies_reg(pw, sub_r) {
                        break;
                    }
                    if iv_init_reg != 0xFF && modifies_reg(pw, iv_init_reg) {
                        init_mod = true;
                    }
                    if is_bit(&tgt_bits, p) {
                        break;
                    }
                }
                if sub_ok {
                    let mut defs_ok = true;
                    for m in (back + 1)..q {
                        if modifies_reg(code[base + m], sub_r) {
                            defs_ok = false;
                            break;
                        }
                    }
                    let mut def_c = 0u32;
                    for m in body..(back - 1) {
                        let mw = code[base + m];
                        if modifies_reg(mw, sub_r) {
                            def_c += 1;
                            let (mop, ma, mb, _, mimm) = decode_insn(mw);
                            if def_c > 1 || mop != OP_ADD_IMM || ma != sub_r || mb != sub_r || mimm != 1 {
                                defs_ok = false;
                                break;
                            }
                        }
                    }
                    if defs_ok {
                        code[base + q] = encode_insn(OP_NOP, 0, 0, 0, 0);
                        bce_changed = true;
                    }
                }
            }
            if is_branch_op(qop) || matches!(qop, OP_CALL | OP_EXTERN_CALL | OP_RET | OP_RET_VOID | OP_TRAP) {
                break;
            }
            if modifies_reg(qw, len_reg) {
                break;
            }
        }
    }
    if bce_changed {
        live = compact_nops(code, base, live, old_to_new);
    }
    live
}

/// Opt v14-F4: Retarget tail-recursion loop backedge `back -> H` past invariant
/// `H: LDP64 ptr, len, [param+0]` (+ optional `H+1: BOUNDS_CHK hi <u len` when `len` is dead after).
pub(super) fn opt_hoist_tail_loop_ldp_bce(
    code: &mut [u64],
    base: usize,
    live: usize,
    fn_old_pc: u32,
    param_count: u32,
    max_reg_plus1: &mut u32,
) {
    if live < 5 || live > OPT_MAX_FN_INSNS || param_count == 0 {
        return;
    }
    let mut tgt_bits = [0u32; 64];
    let mut leader_bits = [0u32; 64];
    build_tgt_and_leader_bits(code, base, live, &mut tgt_bits, &mut leader_bits);

    for back in 3..live {
        let (bop, ba, bb, bc, bimm) = decode_insn(code[base + back]);
        if !matches!(bop, OP_JMP | OP_CMP_JZ) || bimm >= -2 {
            continue;
        }
        let h_i = (back as i32) + bimm;
        if h_i < 0 || (h_i as usize) + 2 >= back {
            continue;
        }
        let h = h_i as usize;
        let (hop, ptr, param, len_r, himm) = decode_insn(code[base + h]);
        if hop != OP_LDP64 || himm != 0 || (param as u32) >= param_count || ptr == param || len_r == param {
            continue;
        }
        if is_bit(&tgt_bits, h + 1) {
            continue;
        }
        let mut skip = 1usize;
        let mut chk_hi = 0xFFu8;
        let (nop, na, nb, nc, _) = decode_insn(code[base + h + 1]);
        if nop == OP_BOUNDS_CHK && nc == 0 && nb == len_r && !is_bit(&tgt_bits, h + 2) {
            skip = 2;
            chk_hi = na;
        }
        let mut param_ro = true;
        for q in 0..live {
            let qw = code[base + q];
            let (qop, qa, qb, qc, qimm) = decode_insn(qw);
            if modifies_reg(qw, param) {
                param_ro = false;
                break;
            }
            if insn_reads(qw, param) {
                let mut ok_use = (qop == OP_LDP64 && qb == param && qimm == 0)
                    || (qop == OP_LOAD64 && qb == param && (qimm == 0 || qimm == 8))
                    || (qop == OP_CALL && (qimm as u32) == fn_old_pc && qc > param && qa != param);
                if !ok_use && qop == OP_MOV && qb == param && qa != param {
                    let mut mv_ok = false;
                    for m in (q + 1)..live {
                        if is_bit(&tgt_bits, m) {
                            break;
                        }
                        let mw = code[base + m];
                        let (mop, ma, mb, mc, mimm) = decode_insn(mw);
                        if insn_reads(mw, qa) {
                            if !(mop == OP_CALL
                                && (mimm as u32) == fn_old_pc
                                && mc > param
                                && (mb as u32) + (param as u32) == (qa as u32))
                            {
                                break;
                            }
                            if ma == qa || is_dead_from(code, base, live, &leader_bits, m + 1, qa) {
                                mv_ok = true;
                                break;
                            }
                        } else if modifies_reg(mw, qa) {
                            mv_ok = true;
                            break;
                        } else if mop == OP_CMP_JZ
                            && mimm == 2
                            && m + 2 <= live
                            && is_dead_from(code, base, live, &leader_bits, m + 2, qa)
                        {
                            continue;
                        } else if is_branch_op(mop) || matches!(mop, OP_RET | OP_RET_VOID | OP_TRAP) {
                            break;
                        }
                    }
                    ok_use = mv_ok;
                }
                if !ok_use {
                    param_ro = false;
                    break;
                }
            }
        }
        if !param_ro {
            continue;
        }
        let mut loop_ok = true;
        let mut len_mod = false;
        let mut first_ptr_mod = usize::MAX;
        let mut last_ptr_read = 0usize;
        for q in (h + skip)..=back {
            let qw = code[base + q];
            let (qop, _, _, _, qimm) = decode_insn(qw);
            if qop == OP_EXTERN_CALL || (qop == OP_CALL && (qimm as u32) != fn_old_pc) {
                loop_ok = false;
                break;
            }
            if first_ptr_mod == usize::MAX {
                if insn_reads(qw, ptr) {
                    if qop == OP_CALL {
                        loop_ok = false;
                        break;
                    }
                    last_ptr_read = q;
                }
                if modifies_reg(qw, ptr) {
                    if insn_reads(qw, ptr) {
                        loop_ok = false;
                        break;
                    }
                    first_ptr_mod = q;
                }
            }
            if chk_hi != 0xFF && modifies_reg(qw, chk_hi) {
                loop_ok = false;
                break;
            }
            if modifies_reg(qw, len_r) {
                len_mod = true;
            }
        }
        if !loop_ok {
            continue;
        }
        if len_mod && !is_dead_from(code, base, live, &leader_bits, h + skip, len_r) {
            continue;
        }
        for j in h..live {
            if j == back {
                continue;
            }
            let (jop, _, _, _, jimm) = decode_insn(code[base + j]);
            if is_branch_op(jop) && (j as i32) + jimm == (h as i32) {
                loop_ok = false;
                break;
            }
        }
        if !loop_ok {
            continue;
        }
        if first_ptr_mod != usize::MAX {
            // `ptr` is later repurposed (e.g. call arg base in `quicksort`): promote `ptr` to a fresh HW reg < 15.
            if *max_reg_plus1 >= 15 || last_ptr_read < h + skip {
                continue;
            }
            if !is_dead_from(code, base, live, &leader_bits, last_ptr_read + 1, ptr) {
                continue;
            }
            let mut back_into_span = false;
            for j in (last_ptr_read + 1)..live {
                if j == back {
                    continue;
                }
                let (jop, _, _, _, jimm) = decode_insn(code[base + j]);
                if is_branch_op(jop) {
                    let t = (j as i32) + jimm;
                    if t >= (h as i32) && t <= (last_ptr_read as i32) {
                        back_into_span = true;
                        break;
                    }
                }
            }
            if back_into_span {
                continue;
            }
            let h_ptr = *max_reg_plus1 as u8;
            *max_reg_plus1 += 1;
            code[base + h] = encode_insn(OP_LDP64, h_ptr, param, len_r, 0);
            for q in (h + skip)..=last_ptr_read {
                code[base + q] = replace_reg_reads(code[base + q], ptr, h_ptr);
            }
        }
        code[base + back] = encode_insn(bop, ba, bb, bc, ((h + skip) as i32) - (back as i32));
    }
}
