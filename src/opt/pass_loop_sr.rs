//! Opt v11-B: Induction-variable range-offset BCE (`iv + delta <u N`), monotonic sub-IV BCE
//! (`i <= j < hi <u len` for Lomuto partition/retain/dedup), and indexed-offset base-pointer
//! strength reduction (`ADD_SHL ptr = base + iv << 3` + 1-word `LDUR` `[ptr + delta*8]`)
//! (1:1 mirror of `pass_loop_sr.metal`).

use super::OPT_MAX_FN_INSNS;
use super::analysis::{insn_def, is_dead_from};
use super::inline_pass::{is_bit, set_bit};
use super::pass_loop_ext::{opt_fold_const_branches, opt_mul_loop_bce_and_invert};
use super::post_helpers::compact_nops;
use crate::bytecode::*;

#[inline]
pub(super) fn modifies_reg(w: u64, r: u8) -> bool {
    let (op, a, _, c, _) = decode_insn(w);
    insn_def(w) == Some(r) || (op == OP_LOAD_HI32 && a == r) || (op == OP_LDP64 && (a == r || c == r))
}

#[inline]
pub(super) fn is_branch_op(op: u8) -> bool {
    matches!(op, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ | OP_TBZ)
}

pub(super) fn build_tgt_and_leader_bits(
    code: &[u64],
    base: usize,
    live: usize,
    tgt_bits: &mut [u32; 64],
    leader_bits: &mut [u32; 64],
) {
    tgt_bits.fill(0);
    leader_bits.fill(0);
    set_bit(leader_bits, 0);
    for pc in 0..live {
        let (op, _, _, _, imm) = decode_insn(code[base + pc]);
        if is_branch_op(op) {
            let t = (pc as i32) + imm;
            if t >= 0 && (t as usize) < live {
                set_bit(tgt_bits, t as usize);
                set_bit(leader_bits, t as usize);
            }
            if pc + 1 < live {
                set_bit(leader_bits, pc + 1);
            }
        }
    }
}

/// Find a straight-line dominating `OP_LOAD_IMM iv, C >= 0` immediately preceding `pos` (without
/// crossing branches or merge points above a non-defining instruction). When `allow_pos_tgt` is
/// true, `pos` itself may be targeted (e.g. a single-backedge loop header).
pub(super) fn find_straight_load_imm_nonneg(
    code: &[u64],
    base: usize,
    tgt_bits: &[u32; 64],
    pos: usize,
    iv: u8,
    allow_pos_tgt: bool,
) -> i64 {
    if pos == 0 || (!allow_pos_tgt && is_bit(tgt_bits, pos)) {
        return -1;
    }
    for k in 0..pos {
        let p = (pos - 1) - k;
        let w = code[base + p];
        let (op, a, _, _, imm) = decode_insn(w);
        if is_branch_op(op) || matches!(op, OP_RET | OP_RET_VOID | OP_TRAP) {
            break;
        }
        if op == OP_LOAD_IMM && a == iv {
            let has_hi = p + 1 < pos
                && ((code[base + p + 1] & 0xFF) as u8) == OP_LOAD_HI32
                && (((code[base + p + 1] >> 8) & 0xFF) as u8) == iv;
            if !has_hi && imm >= 0 {
                return imm as i64;
            }
            break;
        }
        if modifies_reg(w, iv) || is_bit(tgt_bits, p) {
            break;
        }
    }
    -1
}

/// Prove a lower bound `lo >= 0` on `iv` at canonical loop header `hdr`, supporting both
/// direct `LOAD_IMM iv, C >= 0` preheaders and immediately preceding counted loops on `iv`.
fn find_iv_lower_bound(code: &[u64], base: usize, live: usize, tgt_bits: &[u32; 64], hdr: usize, iv: u8) -> i64 {
    if hdr >= 3 {
        let pback = hdr - 1;
        let (pop, pa, pb, pc, pimm) = decode_insn(code[base + pback]);
        let pcc = pc & 7;
        if pop == OP_CMP_JZ
            && pa == iv
            && (pc & CMP_FLAG_FLOAT) == 0
            && (pc & CMP_FLAG_JNZ) != 0
            && (pc & CMP_FLAG_IMM8) != 0
            && (pcc == CMP_COND_LT || pcc == CMP_COND_LE)
        {
            let pbody_i = (pback as i32) + pimm;
            if pbody_i >= 1 && (pbody_i as usize) < pback {
                let pbody = pbody_i as usize;
                let phdr = pbody - 1;
                let (hop, ha, hb, hc, himm) = decode_insn(code[base + phdr]);
                let (iop, ia, ib, _, iimm) = decode_insn(code[base + pback - 1]);
                if hop == OP_CMP_JZ
                    && ha == iv
                    && hb == pb
                    && hc == (pc ^ CMP_FLAG_JNZ)
                    && (phdr as i32) + himm == (hdr as i32)
                    && iop == OP_ADD_IMM
                    && ia == iv
                    && ib == iv
                    && iimm == 1
                {
                    let mut only_phdr_targets_hdr = true;
                    for j in 0..live {
                        if j == phdr {
                            continue;
                        }
                        let (jop, _, _, _, jimm) = decode_insn(code[base + j]);
                        if is_branch_op(jop) && (j as i32) + jimm == (hdr as i32) {
                            only_phdr_targets_hdr = false;
                            break;
                        }
                    }
                    if only_phdr_targets_hdr
                        && find_straight_load_imm_nonneg(code, base, tgt_bits, phdr, iv, false) >= 0
                    {
                        let p_hi = if (pc & CMP_FLAG_IMM_SH12) != 0 { (pb as i64) << 12 } else { pb as i64 };
                        return if pcc == CMP_COND_LT { p_hi } else { p_hi + 1 };
                    }
                }
            }
        }
    }
    find_straight_load_imm_nonneg(code, base, tgt_bits, hdr, iv, false)
}

/// Returns `Some((hdr, body, iv, bb, bc, has_inner_backedge))` if `back` is the inverted backedge of
/// a canonical single-entry counted loop `hdr: CMP_JZ !(iv <|<= hi) -> back+1; ...; iv+=1; back: CMP_JZ -> body`.
fn match_canonical_loop(
    code: &[u64],
    base: usize,
    live: usize,
    back: usize,
) -> Option<(usize, usize, u8, u8, u8, bool)> {
    if back < 2 {
        return None;
    }
    let (bop, ba, bb, bc, bimm) = decode_insn(code[base + back]);
    let cc = bc & 7;
    if bop != OP_CMP_JZ
        || (bc & CMP_FLAG_FLOAT) != 0
        || (bc & CMP_FLAG_JNZ) == 0
        || (cc != CMP_COND_LT && cc != CMP_COND_LE)
    {
        return None;
    }
    let body_i = (back as i32) + bimm;
    if body_i < 1 || (body_i as usize) >= back {
        return None;
    }
    let body = body_i as usize;
    let hdr = body - 1;
    let (hop, ha, hb, hc, himm) = decode_insn(code[base + hdr]);
    if hop != OP_CMP_JZ || ha != ba || hb != bb || hc != (bc ^ CMP_FLAG_JNZ) || (hdr as i32) + himm != (back as i32) + 1
    {
        return None;
    }
    let (iop, ia, ib, _, iimm) = decode_insn(code[base + back - 1]);
    if iop != OP_ADD_IMM || ia != ba || ib != ba || iimm != 1 {
        return None;
    }
    let mut has_inner_back = false;
    for q in body..(back - 1) {
        let w = code[base + q];
        if modifies_reg(w, ba) {
            return None;
        }
        let (qop, _, _, _, qimm) = decode_insn(w);
        if is_branch_op(qop) && qimm <= 0 {
            has_inner_back = true;
        }
    }
    for j in 0..live {
        if j >= hdr && j <= back {
            continue;
        }
        let (jop, _, _, _, jimm) = decode_insn(code[base + j]);
        if is_branch_op(jop) {
            let t = (j as i32) + jimm;
            if t >= (body as i32) && t <= (back as i32) {
                return None;
            }
        }
    }
    Some((hdr, body, ba, bb, bc, has_inner_back))
}

/// Run Opt v11-B + v12-C/D: IV/MUL-loop BCE, base-pointer SR, 2-insn backedge inversion, and const-branch fold.
pub(super) fn opt_loop_bce_and_sr(
    code: &mut [u64],
    base: usize,
    mut live: usize,
    scratch_cap: usize,
    max_reg_plus1: &mut u32,
    old_to_new: &mut [u16; OPT_MAX_FN_INSNS],
) -> usize {
    if live < 5 || live > OPT_MAX_FN_INSNS {
        return live;
    }
    let mut tgt_bits = [0u32; 64];
    let mut leader_bits = [0u32; 64];
    build_tgt_and_leader_bits(code, base, live, &mut tgt_bits, &mut leader_bits);

    // Phase 1: IV range-offset BCE (11-B1) + Monotonic sub-IV BCE (11-B2).
    let mut eliminated_bce = false;
    for back in 2..live {
        let Some((hdr, body, iv, bb, bc, has_inner_back)) = match_canonical_loop(code, base, live, back) else {
            continue;
        };
        let cc = bc & 7;
        if (bc & CMP_FLAG_IMM8) != 0 {
            let hi_imm = if (bc & CMP_FLAG_IMM_SH12) != 0 { (bb as i64) << 12 } else { bb as i64 };
            let hi_excl = if cc == CMP_COND_LT { hi_imm } else { hi_imm + 1 };
            let lo = find_iv_lower_bound(code, base, live, &tgt_bits, hdr, iv);
            if lo >= 0 && hi_excl > lo {
                for q in body..(back - 1) {
                    let (qop, qa, qb, qc, qimm) = decode_insn(code[base + q]);
                    if qop == OP_BOUNDS_CHK && qc != 0 && qa == iv && qimm > 0 && hi_excl <= (qimm as i64) {
                        code[base + q] = encode_insn(OP_NOP, 0, 0, 0, 0);
                        eliminated_bce = true;
                    } else if qop == OP_ADD_IMM && qb == iv && q + 1 < back - 1 && !is_bit(&tgt_bits, q + 1) {
                        let (nop, na, _, nc, nimm) = decode_insn(code[base + q + 1]);
                        if nop == OP_BOUNDS_CHK && nc != 0 && na == qa && nimm > 0 {
                            let d = qimm as i64;
                            if lo + d >= 0 && (hi_excl - 1) + d < (nimm as i64) {
                                code[base + q + 1] = encode_insn(OP_NOP, 0, 0, 0, 0);
                                eliminated_bce = true;
                            }
                        }
                    }
                }
            }
        } else if cc == CMP_COND_LT {
            let hi_r = bb;
            let mut hi_inv = true;
            for q in body..back {
                if modifies_reg(code[base + q], hi_r) {
                    hi_inv = false;
                    break;
                }
            }
            if !hi_inv {
                continue;
            }
            // Opt v14-B: Canonical loop IV BCE (`iv < hi_r` with `iv >= 0` or unsigned) — works even
            // for outer loops containing nested inner loops (`has_inner_back == true`), eliminating
            // inner-loop reloads of outer-IV `OP_BOUNDS_CHK iv <u len` (e.g. `step_nbody`, `nbody_energy`).
            if (bc & CMP_FLAG_UNSIGNED) != 0 || find_iv_lower_bound(code, base, live, &tgt_bits, hdr, iv) >= 0 {
                for q in body..(back - 1) {
                    let (qop, qa, qb, qc, _) = decode_insn(code[base + q]);
                    if qop == OP_BOUNDS_CHK && qc == 0 && qa == iv && qb == hi_r {
                        code[base + q] = encode_insn(OP_NOP, 0, 0, 0, 0);
                        eliminated_bce = true;
                    }
                }
            }
            if has_inner_back || is_bit(&tgt_bits, hdr) {
                continue;
            }
            // Scan straight-line preheader backward from `hdr - 1` tracking `mod_after` (regs written in `(p+1)..hdr`).
            let mut iv_init_reg = 0xFFu8;
            let mut iv_init_imm = -1i64;
            let mut len_reg = 0xFFu8;
            let mut len_imm = -1i64;
            let mut mod_after = [0u32; 8];
            let mut iv_seen = false;
            for k in 0..hdr {
                let p = (hdr - 1) - k;
                let w = code[base + p];
                let (op, a, b, c, imm) = decode_insn(w);
                if is_branch_op(op) || matches!(op, OP_RET | OP_RET_VOID | OP_TRAP) {
                    break;
                }
                if !iv_seen {
                    if op == OP_MOV && a == iv && !is_bit(&mod_after, b as usize) {
                        iv_init_reg = b;
                        iv_seen = true;
                    } else if op == OP_LOAD_IMM && a == iv && imm >= 0 {
                        iv_init_imm = imm as i64;
                        iv_seen = true;
                    } else if modifies_reg(w, iv) {
                        iv_seen = true;
                    }
                }
                if op == OP_BOUNDS_CHK && a == hi_r && !is_bit(&mod_after, hi_r as usize) {
                    if c == 0 && len_reg == 0xFF && !is_bit(&mod_after, b as usize) {
                        len_reg = b;
                    } else if c != 0 && imm > 0 && len_imm < 0 {
                        len_imm = imm as i64;
                    }
                }
                if let Some(d) = insn_def(w) {
                    set_bit(&mut mod_after, d as usize);
                }
                if op == OP_LOAD_HI32 {
                    set_bit(&mut mod_after, a as usize);
                } else if op == OP_LDP64 {
                    set_bit(&mut mod_after, c as usize);
                }
                if is_bit(&tgt_bits, p) {
                    break;
                }
            }
            if len_reg != 0xFF {
                for q in body..back {
                    if modifies_reg(code[base + q], len_reg) {
                        len_reg = 0xFF;
                        break;
                    }
                }
            }
            let init_ok = (bc & CMP_FLAG_UNSIGNED) != 0 || iv_init_imm >= 0;
            if !init_ok || (iv_init_reg == 0xFF && iv_init_imm < 0) {
                continue;
            }
            for q in body..(back - 1) {
                let (qop, sub_r, qb, qc, qimm) = decode_insn(code[base + q]);
                if qop != OP_BOUNDS_CHK || sub_r == iv {
                    continue;
                }
                let bound_ok = if qc == 0 {
                    qb == hi_r || (len_reg != 0xFF && qb == len_reg)
                } else {
                    len_imm > 0 && (qimm as i64) >= len_imm
                };
                if !bound_ok {
                    continue;
                }
                // Check `sub_r` initialized identically to `iv` in straight-line preheader.
                let mut sub_matches = false;
                let mut init_r_mod = false;
                for k in 0..hdr {
                    let p = (hdr - 1) - k;
                    let w = code[base + p];
                    let (op, a, b, _, imm) = decode_insn(w);
                    if is_branch_op(op) || matches!(op, OP_RET | OP_RET_VOID | OP_TRAP) {
                        break;
                    }
                    if op == OP_MOV && a == sub_r {
                        if (iv_init_reg != 0xFF && b == iv_init_reg && !init_r_mod) || b == iv {
                            sub_matches = true;
                        }
                        break;
                    } else if op == OP_LOAD_IMM && a == sub_r && iv_init_imm >= 0 && (imm as i64) == iv_init_imm {
                        sub_matches = true;
                        break;
                    } else if modifies_reg(w, sub_r) {
                        break;
                    }
                    if iv_init_reg != 0xFF && modifies_reg(w, iv_init_reg) {
                        init_r_mod = true;
                    }
                    if is_bit(&tgt_bits, p) {
                        break;
                    }
                }
                if !sub_matches {
                    continue;
                }
                // Verify `sub_r` is modified at most once inside `body..(back-1)`, and only by
                // `ADD_IMM sub_r, sub_r, +1` strictly AFTER `q`.
                let mut def_cnt = 0u32;
                let mut defs_ok = true;
                for m in body..(back - 1) {
                    let mw = code[base + m];
                    if modifies_reg(mw, sub_r) {
                        def_cnt += 1;
                        let (mop, ma, mb, _, mimm) = decode_insn(mw);
                        if def_cnt > 1 || m <= q || mop != OP_ADD_IMM || ma != sub_r || mb != sub_r || mimm != 1 {
                            defs_ok = false;
                            break;
                        }
                    }
                }
                if defs_ok {
                    code[base + q] = encode_insn(OP_NOP, 0, 0, 0, 0);
                    eliminated_bce = true;
                }
            }
        }
    }
    if eliminated_bce {
        live = compact_nops(code, base, live, old_to_new);
    }

    // Phase 2 (11-B3): Indexed-offset base-pointer strength reduction:
    // >= 2 pairs `(ADD_IMM tmp, iv, delta; LOAD_IDX64 dst, [base + tmp*8])` with `-32 <= delta <= 31`
    // -> 1x `ADD_SHL ptr, base + (iv << 3)` + `LOAD64 dst, [ptr + delta*8]` (1-word ARM64 `LDUR`!).
    for _round in 0..4 {
        if live < 5 || *max_reg_plus1 >= 63 {
            break;
        }
        build_tgt_and_leader_bits(code, base, live, &mut tgt_bits, &mut leader_bits);
        let mut did_sr = false;
        for back in 2..live {
            let Some((_hdr, body, iv, _bb, _bc, has_inner_back)) = match_canonical_loop(code, base, live, back) else {
                continue;
            };
            if has_inner_back || *max_reg_plus1 >= 63 {
                continue;
            }
            let mut entry_end = back - 1;
            for q in body..(back - 1) {
                if q > body && is_bit(&tgt_bits, q) {
                    entry_end = q;
                    break;
                }
                if is_branch_op((code[base + q] & 0xFF) as u8) {
                    entry_end = q;
                    break;
                }
            }
            // Scan for first eligible pair in the loop entry block to choose `base_r`.
            let mut cand_base = 0xFFu8;
            let mut first_p = 0usize;
            for p in body..entry_end {
                if p + 1 >= back - 1 || is_bit(&tgt_bits, p + 1) {
                    continue;
                }
                let (op0, tmp, b0, _, delta) = decode_insn(code[base + p]);
                let (op1, dst1, br, idx1, _) = decode_insn(code[base + p + 1]);
                if op0 != OP_ADD_IMM
                    || b0 != iv
                    || !(-32..=31).contains(&delta)
                    || op1 != OP_LOAD_IDX64
                    || idx1 != tmp
                    || tmp == iv
                    || tmp == br
                    || br == iv
                {
                    continue;
                }
                if dst1 != tmp && !is_dead_from(code, base, live, &leader_bits, p + 2, tmp) {
                    continue;
                }
                let mut base_inv = true;
                for q in body..back {
                    if modifies_reg(code[base + q], br) {
                        base_inv = false;
                        break;
                    }
                }
                if !base_inv {
                    continue;
                }
                let mut cnt = 1u32;
                let mut q = p + 2;
                while q + 1 < back - 1 {
                    if !is_bit(&tgt_bits, q + 1) {
                        let (qop0, qt, qb0, _, qd) = decode_insn(code[base + q]);
                        let (qop1, qdst, qbr, qidx, _) = decode_insn(code[base + q + 1]);
                        if qop0 == OP_ADD_IMM
                            && qb0 == iv
                            && (-32..=31).contains(&qd)
                            && qop1 == OP_LOAD_IDX64
                            && qbr == br
                            && qidx == qt
                            && qt != iv
                            && qt != br
                            && (qdst == qt || is_dead_from(code, base, live, &leader_bits, q + 2, qt))
                        {
                            cnt += 1;
                            q += 2;
                            continue;
                        }
                    }
                    q += 1;
                }
                if cnt >= 2 {
                    cand_base = br;
                    first_p = p;
                    break;
                }
            }
            if cand_base == 0xFF {
                continue;
            }
            let ptr = *max_reg_plus1 as u8;
            *max_reg_plus1 += 1;
            let (_, _, _, _, d0) = decode_insn(code[base + first_p]);
            let (_, dst0, _, _, _) = decode_insn(code[base + first_p + 1]);
            code[base + first_p] = encode_insn(OP_ADD_SHL, ptr, cand_base, iv, 3);
            code[base + first_p + 1] = encode_insn(OP_LOAD64, dst0, ptr, 0, d0 * 8);
            let mut q = first_p + 2;
            while q < back - 1 {
                if q + 1 < back - 1 && !is_bit(&tgt_bits, q + 1) {
                    let (qop0, qt, qb0, _, qd) = decode_insn(code[base + q]);
                    let (qop1, qdst, qbr, qidx, _) = decode_insn(code[base + q + 1]);
                    if qop0 == OP_ADD_IMM
                        && qb0 == iv
                        && (-32..=31).contains(&qd)
                        && qop1 == OP_LOAD_IDX64
                        && qbr == cand_base
                        && qidx == qt
                        && qt != iv
                        && qt != cand_base
                        && (qdst == qt || is_dead_from(code, base, live, &leader_bits, q + 2, qt))
                    {
                        code[base + q] = encode_insn(OP_NOP, 0, 0, 0, 0);
                        code[base + q + 1] = encode_insn(OP_LOAD64, qdst, ptr, 0, qd * 8);
                        q += 2;
                        continue;
                    }
                }
                let (qop, qa, qb, qc, qimm) = decode_insn(code[base + q]);
                if qop == OP_STORE_IDX64 && qimm == 0 && qa == cand_base && qb == iv {
                    code[base + q] = encode_insn(OP_STORE64, ptr, qc, 0, 0);
                } else if qop == OP_LOAD_IDX64 && qb == cand_base && qc == iv {
                    code[base + q] = encode_insn(OP_LOAD64, qa, ptr, 0, 0);
                }
                q += 1;
            }
            live = compact_nops(code, base, live, old_to_new);
            did_sr = true;
            break;
        }
        if !did_sr {
            break;
        }
    }

    // Phase 1b (Opt v12-C): `MUL`-guarded loop BCE (`i * i <= K`), duplicate `MUL` CSE + dominating
    // guard elimination, and 2-insn `MUL + CMP_JZ` backedge inversion (`run_sieve`!).
    live = opt_mul_loop_bce_and_invert(code, base, live, scratch_cap, max_reg_plus1, old_to_new);

    // Phase 3 (Opt v12-D): Post-inversion constant entry-branch & post-loop counted IV folding.
    opt_fold_const_branches(code, base, live, old_to_new)
}
