//! Opt v14 straight-line & memory passes (1:1 mirror of `pass_post_v14.metal`):
//! - 14-C: Branch-over-`OP_JMP` inversion (`CMP_JZ/JZ/JNZ/TBZ -> +2; JMP T` -> inverted branch -> `T`).
//! - 14-D: Read-only 1-qword box `OP_ALLOCA` SROA (`ALLOCA ra, 8; STORE64 [ra+0], val; MOV val, ra`).
//! - 14-E: Straight-line basic-block `LOAD_IMM + MADD` base-pointer CSE (`bodies[i].*`, `bodies[j].*`).

use super::OPT_MAX_FN_INSNS;
use super::analysis::{insn_def, insn_reads, is_dead_from, replace_reg_reads};
use super::inline_pass::is_bit;
use super::pass_loop_sr::{build_tgt_and_leader_bits, is_branch_op, modifies_reg};
use super::post_helpers::compact_nops;
use crate::bytecode::*;

/// Opt v14-C: Fold `pc: COND_BR -> +2; pc+1: JMP -> T` into `pc: !COND_BR -> T` (NaN-exact via `CMP_FLAG_JNZ`).
pub(super) fn opt_invert_branch_over_jmp(
    code: &mut [u64],
    base: usize,
    mut live: usize,
    old_to_new: &mut [u16; OPT_MAX_FN_INSNS],
) -> usize {
    if live < 3 || live > OPT_MAX_FN_INSNS {
        return live;
    }
    let mut tgt_bits = [0u32; 64];
    let mut leader_bits = [0u32; 64];
    build_tgt_and_leader_bits(code, base, live, &mut tgt_bits, &mut leader_bits);
    let mut changed = false;
    let mut pc = 0usize;
    while pc + 1 < live {
        if is_bit(&tgt_bits, pc + 1) {
            pc += 1;
            continue;
        }
        let (op, a, b, c, imm) = decode_insn(code[base + pc]);
        let (jop, _, _, _, jimm) = decode_insn(code[base + pc + 1]);
        if imm == 2 && jop == OP_JMP && matches!(op, OP_CMP_JZ | OP_JZ | OP_JNZ | OP_TBZ) {
            if jimm == 1 {
                code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                code[base + pc + 1] = encode_insn(OP_NOP, 0, 0, 0, 0);
            } else {
                let new_rel = 1 + jimm;
                code[base + pc] = match op {
                    OP_CMP_JZ => encode_insn(OP_CMP_JZ, a, b, c ^ CMP_FLAG_JNZ, new_rel),
                    OP_JZ => encode_insn(OP_JNZ, a, 0, 0, new_rel),
                    OP_JNZ => encode_insn(OP_JZ, a, 0, 0, new_rel),
                    _ => encode_insn(OP_TBZ, a, b, c ^ 1, new_rel),
                };
                code[base + pc + 1] = encode_insn(OP_NOP, 0, 0, 0, 0);
            }
            changed = true;
            pc += 2;
            continue;
        }
        pc += 1;
    }
    if changed {
        live = compact_nops(code, base, live, old_to_new);
    }
    live
}

/// Opt v14-D: Eliminate read-only entry-block 1-qword box `ALLOCA ra, 8; STORE64 [ra+0], val; MOV val, ra`
/// when `ra` is dead after `ap+2` and every subsequent read of `val` is `LOAD64 dst, [val+0]`.
pub(super) fn opt_sroa_readonly_box_alloca(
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
    let mut changed = false;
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
    let mut ap = 0usize;
    while ap + 2 < entry_end {
        let (op0, ra, _, _, sz) = decode_insn(code[base + ap]);
        let (op1, s_a, val, _, s_imm) = decode_insn(code[base + ap + 1]);
        let (op2, m_a, m_b, _, _) = decode_insn(code[base + ap + 2]);
        if op0 == OP_ALLOCA
            && sz == 8
            && (ra as u32) >= param_count
            && op1 == OP_STORE64
            && s_a == ra
            && val != ra
            && s_imm == 0
            && op2 == OP_MOV
            && m_a == val
            && m_b == ra
        {
            let mut ok = !is_bit(&tgt_bits, 0);
            if ok {
                for j in 0..live {
                    let (jop, _, _, _, jimm) = decode_insn(code[base + j]);
                    if is_branch_op(jop) && (j as i32) + jimm <= (ap as i32) + 2 {
                        ok = false;
                        break;
                    }
                }
            }
            if ok && !is_dead_from(code, base, live, &leader_bits, ap + 3, ra) {
                ok = false;
            }
            if ok {
                for q in (ap + 3)..live {
                    let qw = code[base + q];
                    let (qop, qa, qb, _, qimm) = decode_insn(qw);
                    if modifies_reg(qw, val) {
                        ok = false;
                        break;
                    }
                    if insn_reads(qw, val) && !(qop == OP_LOAD64 && qb == val && qimm == 0 && qa != val) {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                code[base + ap] = encode_insn(OP_NOP, 0, 0, 0, 0);
                code[base + ap + 1] = encode_insn(OP_NOP, 0, 0, 0, 0);
                code[base + ap + 2] = encode_insn(OP_NOP, 0, 0, 0, 0);
                // Pass 1: rewrite all original unbox loads `LOAD64 qa, [val+0]` -> `MOV qa, val`.
                for q in (ap + 3)..live {
                    let (qop, qa, qb, _, qimm) = decode_insn(code[base + q]);
                    if qop == OP_LOAD64 && qb == val && qimm == 0 {
                        code[base + q] = encode_insn(OP_MOV, qa, val, 0, 0);
                    }
                }
                // Pass 2: locally forward those `MOV qa, val` copies without re-matching field-0 loads.
                for q in (ap + 3)..live {
                    let (qop, qa, qb, _, _) = decode_insn(code[base + q]);
                    if qop == OP_MOV && qb == val && qa != val {
                        let mut end_m = live;
                        let mut redef_qa = false;
                        let mut can_fwd = true;
                        for m in (q + 1)..live {
                            if is_bit(&tgt_bits, m) {
                                end_m = m;
                                break;
                            }
                            let mw = code[base + m];
                            let (mop, ma, _, _, _) = decode_insn(mw);
                            if matches!(mop, OP_CALL | OP_EXTERN_CALL) {
                                if insn_reads(mw, qa) {
                                    can_fwd = false;
                                }
                                end_m = m;
                                break;
                            }
                            if mop == OP_LOAD_HI32 && ma == qa {
                                can_fwd = false;
                                break;
                            }
                            if modifies_reg(mw, qa) {
                                redef_qa = true;
                                end_m = m + 1;
                                break;
                            }
                            if matches!(mop, OP_RET | OP_RET_VOID | OP_TRAP) {
                                redef_qa = true;
                                end_m = m + 1;
                                break;
                            }
                            if is_branch_op(mop) {
                                if insn_reads(mw, qa) {
                                    can_fwd = false;
                                }
                                end_m = m;
                                break;
                            }
                        }
                        if can_fwd
                            && (redef_qa || (end_m <= live && is_dead_from(code, base, live, &leader_bits, end_m, qa)))
                        {
                            for m in (q + 1)..end_m {
                                code[base + m] = replace_reg_reads(code[base + m], qa, val);
                            }
                            code[base + q] = encode_insn(OP_NOP, 0, 0, 0, 0);
                        }
                    }
                }
                changed = true;
                ap += 3;
                continue;
            }
        }
        ap += 1;
    }
    if changed {
        live = compact_nops(code, base, live, old_to_new);
    }
    live
}

#[inline]
fn find_block_def_span(
    code: &[u64],
    base: usize,
    live: usize,
    leader_bits: &[u32; 64],
    def_pc: usize,
    blk_end: usize,
    dst: u8,
) -> Option<usize> {
    for m in (def_pc + 1)..blk_end {
        let mw = code[base + m];
        let (mop, ma, _, _, _) = decode_insn(mw);
        if mop == OP_LOAD_HI32 && ma == dst {
            return None;
        }
        if modifies_reg(mw, dst) {
            return Some(m + 1);
        }
    }
    if is_dead_from(code, base, live, leader_bits, blk_end, dst) { Some(blk_end) } else { None }
}

#[inline]
fn step_blk_consts(code: &[u64], base: usize, pc: usize, blk_end: usize, c_mask: &mut u64, c_val: &mut [i32; 64]) {
    let w = code[base + pc];
    let (op, a, _, c, imm) = decode_insn(w);
    if op == OP_LOAD_IMM && (a as usize) < 64 {
        let has_hi = pc + 1 < blk_end
            && (code[base + pc + 1] & 0xFF) as u8 == OP_LOAD_HI32
            && (((code[base + pc + 1] >> 8) & 0xFF) as u8) == a;
        if has_hi {
            *c_mask &= !(1u64 << a);
        } else {
            *c_mask |= 1u64 << a;
            c_val[a as usize] = imm;
        }
        return;
    }
    if let Some(d) = insn_def(w) {
        if (d as usize) < 64 {
            *c_mask &= !(1u64 << d);
        }
    }
    if op == OP_LOAD_HI32 && (a as usize) < 64 {
        *c_mask &= !(1u64 << a);
    } else if op == OP_LDP64 {
        if (a as usize) < 64 {
            *c_mask &= !(1u64 << a);
        }
        if (c as usize) < 64 {
            *c_mask &= !(1u64 << c);
        }
    }
}

#[inline]
fn madd_key(w: u64, c_mask: u64, c_val: &[i32; 64]) -> Option<(u8, u8, i32, u8)> {
    let (op, a, b, c, imm) = decode_insn(w);
    if op != OP_MADD {
        return None;
    }
    let br = (imm as u32 & 0xFF) as u8;
    let b_c = (b as usize) < 64 && ((c_mask >> b) & 1) != 0;
    let c_c = (c as usize) < 64 && ((c_mask >> c) & 1) != 0;
    let (idx, stride) = if b_c && !c_c {
        (c, c_val[b as usize])
    } else if c_c && !b_c {
        (b, c_val[c as usize])
    } else {
        return None;
    };
    if stride != 0 && idx != br && a != idx && a != br { Some((a, idx, stride, br)) } else { None }
}

/// Opt v14-E: Basic-block CSE for repeated `LOAD_IMM k, stride; MADD dst, idx, k, base` base pointers.
pub(super) fn opt_cse_madd_base_ptrs(
    code: &mut [u64],
    base: usize,
    mut live: usize,
    max_reg_plus1: &mut u32,
    old_to_new: &mut [u16; OPT_MAX_FN_INSNS],
) -> usize {
    if live < 6 || live > OPT_MAX_FN_INSNS {
        return live;
    }
    let mut fn_has_call = false;
    for pc in 0..live {
        let op = (code[base + pc] & 0xFF) as u8;
        if op == OP_CALL || op == OP_EXTERN_CALL {
            fn_has_call = true;
            break;
        }
    }
    let reg_cap: u32 = if fn_has_call { 15 } else { 25 };
    let mut tgt_bits = [0u32; 64];
    let mut leader_bits = [0u32; 64];

    for _round in 0..4 {
        if *max_reg_plus1 >= reg_cap || live < 6 {
            break;
        }
        build_tgt_and_leader_bits(code, base, live, &mut tgt_bits, &mut leader_bits);
        let mut did_cse = false;
        let mut blk_start = 0usize;
        while blk_start < live && !did_cse {
            let mut blk_end = blk_start;
            while blk_end < live {
                if blk_end > blk_start && is_bit(&tgt_bits, blk_end) {
                    break;
                }
                let op = (code[base + blk_end] & 0xFF) as u8;
                if is_branch_op(op) || matches!(op, OP_CALL | OP_EXTERN_CALL | OP_RET | OP_RET_VOID | OP_TRAP) {
                    break;
                }
                blk_end += 1;
            }
            if blk_end >= blk_start + 5 {
                let mut c_mask = 0u64;
                let mut c_val = [0i32; 64];
                for p in blk_start..blk_end {
                    let pw = code[base + p];
                    if let Some((a, idx, stride, br)) = madd_key(pw, c_mask, &c_val) {
                        if let Some(end0) = find_block_def_span(code, base, live, &leader_bits, p, blk_end, a) {
                            let mut cm2 = c_mask & !(if (a as usize) < 64 { 1u64 << a } else { 0 });
                            let mut cv2 = c_val;
                            let mut match_cnt = 0u32;
                            let mut stop_pc = blk_end;
                            for q in (p + 1)..blk_end {
                                let qw = code[base + q];
                                if modifies_reg(qw, idx) || modifies_reg(qw, br) {
                                    stop_pc = q;
                                    break;
                                }
                                if let Some((qa, qidx, qstr, qbr)) = madd_key(qw, cm2, &cv2) {
                                    if qidx == idx
                                        && qstr == stride
                                        && qbr == br
                                        && find_block_def_span(code, base, live, &leader_bits, q, blk_end, qa).is_some()
                                    {
                                        match_cnt += 1;
                                    }
                                }
                                step_blk_consts(code, base, q, blk_end, &mut cm2, &mut cv2);
                            }
                            if match_cnt >= 1 {
                                let hreg = *max_reg_plus1 as u8;
                                *max_reg_plus1 += 1;
                                let (_, _, b, c, imm) = decode_insn(pw);
                                let mut cm3 = c_mask & !(if (a as usize) < 64 { 1u64 << a } else { 0 });
                                let mut cv3 = c_val;
                                code[base + p] = encode_insn(OP_MADD, hreg, b, c, imm);
                                for m in (p + 1)..end0 {
                                    code[base + m] = replace_reg_reads(code[base + m], a, hreg);
                                }
                                for q in (p + 1)..stop_pc {
                                    let qw = code[base + q];
                                    if let Some((qa, qidx, qstr, qbr)) = madd_key(qw, cm3, &cv3) {
                                        if qidx == idx && qstr == stride && qbr == br {
                                            if let Some(end_q) =
                                                find_block_def_span(code, base, live, &leader_bits, q, blk_end, qa)
                                            {
                                                code[base + q] = encode_insn(OP_NOP, 0, 0, 0, 0);
                                                for m in (q + 1)..end_q {
                                                    code[base + m] = replace_reg_reads(code[base + m], qa, hreg);
                                                }
                                            }
                                        }
                                    }
                                    step_blk_consts(code, base, q, blk_end, &mut cm3, &mut cv3);
                                }
                                for q in blk_start..blk_end {
                                    let (qop, qa, _, _, _) = decode_insn(code[base + q]);
                                    if qop == OP_LOAD_IMM {
                                        let has_hi = q + 1 < live
                                            && !is_bit(&tgt_bits, q + 1)
                                            && (code[base + q + 1] & 0xFF) as u8 == OP_LOAD_HI32
                                            && (((code[base + q + 1] >> 8) & 0xFF) as u8) == qa;
                                        if !has_hi
                                            && q + 1 < live
                                            && is_dead_from(code, base, live, &leader_bits, q + 1, qa)
                                        {
                                            code[base + q] = encode_insn(OP_NOP, 0, 0, 0, 0);
                                        }
                                    }
                                }
                                did_cse = true;
                                break;
                            }
                        }
                    }
                    step_blk_consts(code, base, p, blk_end, &mut c_mask, &mut c_val);
                }
            }
            blk_start = if blk_end < live { blk_end + 1 } else { live };
        }
        if !did_cse {
            break;
        }
        live = compact_nops(code, base, live, old_to_new);
    }
    live
}
