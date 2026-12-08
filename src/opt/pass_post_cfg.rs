//! Pass 3: NOP compaction, loop-invariant alloca hoisting, TRE, post-TRE cleanup, call coalescing, and backedge inversion (1:1 mirror of `pass_post_cfg.metal`).

use super::analysis::{
    OptIterState, count_uses, insn_def, insn_reads, is_dead_from, is_pure_def, replace_reg_reads, resolve_copy,
};
use super::inline_pass::{clr_bit, is_bit, scan_max_reg_plus1, set_bit, shift_regs_ge};
use super::pass_loop_sr::opt_loop_bce_and_sr;
use super::post_helpers::{
    coalesce_call_arg_runs, fold_loop_header_cmp_imm, fuse_ldp_stp, hoist_loop_consts, is_ret_x0_coalesce_op,
    normalize_void_shrink_wrap,
};
use super::{OPT_MAX_FN_INSNS, OPT_TRACK_REGS, OPT_TRE_SLACK, OptFnMeta};
use crate::bytecode::*;

#[inline]
fn is_reg_escaped_by(w: u64, reg: u8) -> bool {
    let (wop, wa, wb, wc, wimm) = decode_insn(w);
    (wop == OP_RET && wa == reg)
        || (wop == OP_STORE64 && wb == reg)
        || (wop == OP_STORE8 && wc == 0 && wb == reg)
        || ((wop == OP_STORE_IDX64 || wop == OP_STORE_IDX8) && wimm == 0 && wc == reg)
}

#[inline]
fn is_safe_ptr_read(w: u64, reg: u8) -> bool {
    let (wop, wa, wb, wc, wimm) = decode_insn(w);
    match wop {
        OP_LOAD64 | OP_LOAD8 => wb == reg,
        OP_LOAD_IDX64 | OP_LOAD_IDX8 => wb == reg && wc != reg,
        OP_STORE64 => wa == reg && wb != reg,
        OP_STORE8 => wa == reg && (wc != 0 || wb != reg),
        OP_STORE_IDX64 | OP_STORE_IDX8 => wa == reg && wb != reg && (wimm != 0 || wc != reg),
        OP_CALL | OP_EXTERN_CALL => true,
        _ => false,
    }
}

#[inline]
fn hoist_insn_to_entry(scratch_code: &mut [u64], base: usize, live: usize, apc: usize, word: u64) {
    let mut carry = word;
    for i in 0..=apc {
        let tmp = scratch_code[base + i];
        scratch_code[base + i] = carry;
        carry = tmp;
    }
    for new_pc in 1..live {
        let w = scratch_code[base + new_pc];
        let (op, a, b, c, imm) = decode_insn(w);
        if matches!(op, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ | OP_TBZ) {
            let old_pc = if new_pc <= apc { new_pc - 1 } else { new_pc };
            let old_t = (old_pc as i32) + imm;
            let new_t = if old_t < (apc as i32) {
                old_t + 1
            } else if old_t == (apc as i32) {
                (apc as i32) + 1
            } else {
                old_t
            };
            scratch_code[base + new_pc] = encode_insn(op, a, b, c, new_t - (new_pc as i32));
        }
    }
}

pub(super) fn pass_post_cfg(
    scratch_code: &mut [u64],
    base: usize,
    n: usize,
    fn_meta: OptFnMeta,
    st: &mut OptIterState,
) -> (usize, u32, bool) {
    let mut leader_bits = [0u32; 64];
    let mut copy_src = [0u8; OPT_TRACK_REGS];
    let mut use_cnt = [0u16; 256];
    let _ = st;
    // 3. Compact OP_NOPs, remap relative jumps, and compute tight `max_regs`.
    let mut old_to_new = [0u16; OPT_MAX_FN_INSNS];
    let mut live = 0usize;
    for pc in 0..n {
        old_to_new[pc] = live as u16;
        if (scratch_code[base + pc] & 0xFF) as u8 != OP_NOP {
            live += 1;
        }
    }
    if live == 0 {
        scratch_code[base] = encode_insn(OP_RET_VOID, 0, 0, 0, 0);
        return (1, fn_meta.param_count.max(1), true);
    }

    let mut has_alloca = false;
    let mut out_pc = 0usize;
    for pc in 0..n {
        let mut w = scratch_code[base + pc];
        let (op, a, b, c, imm) = decode_insn(w);
        if op == OP_NOP {
            continue;
        }
        if op == OP_ALLOCA {
            has_alloca = true;
        }
        if matches!(op, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ | OP_TBZ) {
            let old_t = (pc as i32) + imm;
            let new_t = if old_t >= 0 && (old_t as usize) < n { old_to_new[old_t as usize] as usize } else { live };
            let new_rel = (new_t as i32) - (out_pc as i32);
            w = encode_insn(op, a, b, c, new_rel);
        }
        scratch_code[base + out_pc] = w;
        out_pc += 1;
    }
    let mut max_reg_plus1 = scan_max_reg_plus1(scratch_code, base, live, fn_meta.param_count);

    // 3a. Loop-invariant OP_ALLOCA hoisting when immediately overwritten by a full `[val; N]` loop
    //     OR straight-line `OP_STORE64` writes covering all qwords (enables `A64_FN_FIXED_SP`!).
    if has_alloca && live >= 6 && live <= OPT_MAX_FN_INSNS {
        let mut hoisted = 0usize;
        for apc in 1..live {
            if hoisted >= 4 {
                break;
            }
            let (aop, aa, _, _, asz) = decode_insn(scratch_code[base + apc]);
            if aop != OP_ALLOCA || asz <= 0 || (aa as u32) < fn_meta.param_count {
                continue;
            }
            let mut in_loop = false;
            leader_bits.fill(0);
            for j in 0..live {
                let (jop, _, _, _, jimm) = decode_insn(scratch_code[base + j]);
                if matches!(jop, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ | OP_TBZ) {
                    let t = (j as i32) + jimm;
                    if t >= 0 && (t as usize) < live {
                        set_bit(&mut leader_bits, t as usize);
                        if j > apc && (t as usize) <= apc {
                            in_loop = true;
                        }
                    }
                }
            }
            if !in_loop {
                continue;
            }
            let mut reg_ok = true;
            let mut escapes = false;
            for pc in 0..live {
                if pc == apc {
                    continue;
                }
                let w = scratch_code[base + pc];
                let (wop, wa, _, _, _) = decode_insn(w);
                if is_reg_escaped_by(w, aa) {
                    escapes = true;
                }
                if insn_def(w) == Some(aa) || (wop == OP_LOAD_HI32 && wa == aa) {
                    reg_ok = false;
                }
                if pc < apc && insn_reads(w, aa) {
                    reg_ok = false;
                }
            }
            if reg_ok && !escapes {
                let mut c_reg = [0u8; 16];
                let mut c_val = [0i64; 16];
                let mut c_valid = 0u32;
                let mut c_cnt = 0usize;
                let mut full_overwrite = false;
                let nq = if asz <= 64 && (asz & 7) == 0 { (asz / 8) as u32 } else { 0 };
                let need_mask = if nq > 0 { (1u32 << nq) - 1 } else { 0 };
                let mut st_mask = 0u32;
                let scan_end = live.min(apc + 12);
                for q in (apc + 1)..scan_end {
                    let qw = scratch_code[base + q];
                    let (qop, qa, qb, qc, qimm) = decode_insn(qw);
                    if qop != OP_CMP_JZ && is_bit(&leader_bits, q) {
                        break;
                    }
                    if qop == OP_STORE64 && qa == aa && qb != aa && nq > 0 && qimm >= 0 && (qimm & 7) == 0 {
                        let slot = (qimm / 8) as u32;
                        if slot < nq {
                            st_mask |= 1u32 << slot;
                            if st_mask == need_mask {
                                full_overwrite = true;
                                break;
                            }
                            continue;
                        }
                    }
                    if qop == OP_CMP_JZ {
                        if q + 3 < live
                            && (qc & (CMP_FLAG_FLOAT | CMP_FLAG_JNZ)) == 0
                            && qimm == 4
                            && ((qc & 7) == CMP_COND_LT || (qc & 7) == CMP_COND_LE)
                        {
                            let (sop, sa, sb, _, _) = decode_insn(scratch_code[base + q + 1]);
                            let (iop, ia, ib, _, iimm) = decode_insn(scratch_code[base + q + 2]);
                            let (jop, _, _, _, jimm) = decode_insn(scratch_code[base + q + 3]);
                            if (sop == OP_STORE_IDX64 || sop == OP_STORE_IDX8)
                                && sa == aa
                                && sb == qa
                                && iop == OP_ADD_IMM
                                && ia == qa
                                && ib == qa
                                && iimm == 1
                                && jop == OP_JMP
                                && jimm == -3
                            {
                                let elem_bytes = if sop == OP_STORE_IDX64 { 8i64 } else { 1i64 };
                                let mut idx_is_zero = false;
                                for ci in 0..c_cnt {
                                    if (c_valid & (1u32 << ci)) != 0 && c_reg[ci] == qa && c_val[ci] == 0 {
                                        idx_is_zero = true;
                                        break;
                                    }
                                }
                                let mut bound_ok = false;
                                let mut k_val = 0i64;
                                if (qc & CMP_FLAG_IMM8) != 0 {
                                    k_val = if (qc & CMP_FLAG_IMM_SH12) != 0 { (qb as i64) << 12 } else { qb as i64 };
                                    bound_ok = true;
                                } else {
                                    for ci in 0..c_cnt {
                                        if (c_valid & (1u32 << ci)) != 0 && c_reg[ci] == qb {
                                            k_val = c_val[ci];
                                            bound_ok = true;
                                            break;
                                        }
                                    }
                                }
                                if idx_is_zero && bound_ok {
                                    let excl = if (qc & 7) == CMP_COND_LT { k_val } else { k_val + 1 };
                                    if excl > 0 && excl * elem_bytes >= (asz as i64) {
                                        full_overwrite = true;
                                    }
                                }
                            }
                        }
                        break;
                    }
                    if is_pure_def(qop) && !insn_reads(qw, aa) {
                        for ci in 0..c_cnt {
                            if (c_valid & (1u32 << ci)) != 0 && c_reg[ci] == qa {
                                c_valid &= !(1u32 << ci);
                            }
                        }
                        let next_hi32 = q + 1 < live
                            && ((scratch_code[base + q + 1] & 0xFF) as u8) == OP_LOAD_HI32
                            && (((scratch_code[base + q + 1] >> 8) & 0xFF) as u8) == qa;
                        if qop == OP_LOAD_IMM && !next_hi32 && c_cnt < 16 {
                            c_reg[c_cnt] = qa;
                            c_val[c_cnt] = qimm as i64;
                            c_valid |= 1u32 << c_cnt;
                            c_cnt += 1;
                        }
                    } else {
                        break;
                    }
                }
                if full_overwrite {
                    let aw = scratch_code[base + apc];
                    hoist_insn_to_entry(scratch_code, base, live, apc, aw);
                    hoisted += 1;
                }
            } else if !reg_ok && max_reg_plus1 < 60 && asz <= 64 && (asz & 7) == 0 {
                // Opt v7-D: Straight-line fully-overwritten fixed-size ALLOCA whose temp reg `aa` is
                // redefined in the same basic block (`ALLOCA r8, 16; STORE64 [r8+0], ...; MOV r7, r8; LOAD_IMM r8, 0`).
                let nq = (asz / 8) as u32;
                let need_mask = (1u32 << nq) - 1;
                let mut st_mask = 0u32;
                let mut redef_pc = usize::MAX;
                let mut ok = true;
                let mut copied_regs = [0u8; 4];
                let mut copied_pcs = [0usize; 4];
                let mut copied_cnt = 0usize;
                for q in (apc + 1)..live.min(apc + 16) {
                    if is_bit(&leader_bits, q) {
                        ok = false;
                        break;
                    }
                    let qw = scratch_code[base + q];
                    let (qop, qa, qb, _qc, qimm) = decode_insn(qw);
                    if insn_def(qw) == Some(aa) && !insn_reads(qw, aa) {
                        redef_pc = q;
                        break;
                    }
                    if matches!(
                        qop,
                        OP_JMP
                            | OP_JZ
                            | OP_JNZ
                            | OP_CMP_JZ
                            | OP_TBZ
                            | OP_RET
                            | OP_RET_VOID
                            | OP_TRAP
                            | OP_CALL
                            | OP_EXTERN_CALL
                    ) {
                        ok = false;
                        break;
                    }
                    if is_reg_escaped_by(qw, aa) {
                        ok = false;
                        break;
                    }
                    if st_mask != need_mask {
                        if qop == OP_STORE64 && qa == aa && qb != aa && qimm >= 0 && (qimm & 7) == 0 {
                            let slot = (qimm / 8) as u32;
                            if slot < nq {
                                st_mask |= 1u32 << slot;
                                continue;
                            }
                        }
                        if insn_reads(qw, aa) {
                            ok = false;
                            break;
                        }
                    } else if qop == OP_MOV && qb == aa {
                        if copied_cnt >= 4 {
                            ok = false;
                            break;
                        }
                        copied_regs[copied_cnt] = qa;
                        copied_pcs[copied_cnt] = q;
                        copied_cnt += 1;
                    } else if insn_reads(qw, aa) && !is_safe_ptr_read(qw, aa) {
                        ok = false;
                        break;
                    }
                }
                if ok && st_mask == need_mask && redef_pc != usize::MAX {
                    for ci in 0..copied_cnt {
                        let cr = copied_regs[ci];
                        let mut redef_cr = false;
                        for q in (copied_pcs[ci] + 1)..live {
                            if is_bit(&leader_bits, q) {
                                break;
                            }
                            let qw = scratch_code[base + q];
                            let qop = (qw & 0xFF) as u8;
                            if insn_reads(qw, cr) && !is_safe_ptr_read(qw, cr) {
                                ok = false;
                                break;
                            }
                            if insn_def(qw) == Some(cr) || matches!(qop, OP_RET_VOID | OP_TRAP) {
                                redef_cr = true;
                                break;
                            }
                            if matches!(qop, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ | OP_TBZ | OP_RET) {
                                break;
                            }
                        }
                        if !ok || !redef_cr {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok && st_mask == need_mask && redef_pc != usize::MAX {
                    let hreg = max_reg_plus1 as u8;
                    max_reg_plus1 += 1;
                    for q in (apc + 1)..redef_pc {
                        scratch_code[base + q] = replace_reg_reads(scratch_code[base + q], aa, hreg);
                    }
                    hoist_insn_to_entry(scratch_code, base, live, apc, encode_insn(OP_ALLOCA, hreg, 0, 0, asz));
                    hoisted += 1;
                }
            }
        }
    }

    // 3b. Tail-Recursion Elimination (only when no OP_ALLOCA).
    let scratch_cap = (fn_meta.old_len as usize) + OPT_TRE_SLACK;
    let mut did_tre = false;
    if !has_alloca && fn_meta.param_count <= 4 && live >= 3 {
        let mut tail_idx: Option<(usize, u8)> = None;
        if live >= 2 {
            let (cop, ca, _, cc, cimm) = decode_insn(scratch_code[base + live - 2]);
            if cop == OP_CALL && (cimm as u32) == (base as u32) && (cc as u32) == fn_meta.param_count {
                let (lop, la, _, _, _) = decode_insn(scratch_code[base + live - 1]);
                if lop == OP_RET_VOID || (lop == OP_RET && la == ca) {
                    tail_idx = Some((live - 2, lop));
                }
            }
        }
        if let Some((tidx, tail_lop)) = tail_idx {
            let (_, _, arg_base, _, _) = decode_insn(scratch_code[base + tidx]);
            let argc = fn_meta.param_count as usize;
            if (arg_base as usize) >= argc || arg_base == 0 {
                let mut ret_targeted = false;
                for pc in 0..live {
                    let (op, _, _, _, imm) = decode_insn(scratch_code[base + pc]);
                    if matches!(op, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ | OP_TBZ)
                        && (pc as i32) + imm == (tidx + 1) as i32
                    {
                        ret_targeted = true;
                        break;
                    }
                }
                if !ret_targeted && tidx + argc + 1 <= scratch_cap {
                    let mut wp = tidx;
                    for k in 0..(argc as u8) {
                        if arg_base + k != k {
                            scratch_code[base + wp] = encode_insn(OP_MOV, k, arg_base + k, 0, 0);
                            wp += 1;
                        }
                    }
                    scratch_code[base + wp] = encode_insn(OP_JMP, 0, 0, 0, -(wp as i32));
                    live = wp + 1;
                    did_tre = true;
                } else if ret_targeted && tail_lop == OP_RET_VOID && tidx + argc + 2 <= scratch_cap {
                    let mut wp = tidx;
                    for k in 0..(argc as u8) {
                        if arg_base + k != k {
                            scratch_code[base + wp] = encode_insn(OP_MOV, k, arg_base + k, 0, 0);
                            wp += 1;
                        }
                    }
                    scratch_code[base + wp] = encode_insn(OP_JMP, 0, 0, 0, -(wp as i32));
                    let new_ret_pc = wp + 1;
                    scratch_code[base + new_ret_pc] = encode_insn(OP_RET_VOID, 0, 0, 0, 0);
                    for pc in 0..tidx {
                        let (op, a, b, c, imm) = decode_insn(scratch_code[base + pc]);
                        if matches!(op, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ | OP_TBZ)
                            && (pc as i32) + imm == (tidx + 1) as i32
                        {
                            scratch_code[base + pc] = encode_insn(op, a, b, c, (new_ret_pc as i32) - (pc as i32));
                        }
                    }
                    live = new_ret_pc + 1;
                    did_tre = true;
                }
            }
        } else if live >= 6
            && live <= 64
            && fn_meta.param_count >= 1
            && live + (fn_meta.param_count as usize) + 3 <= scratch_cap
            && max_reg_plus1 < 254
        {
            let (op0, a0, b0, c0, imm0) = decode_insn(scratch_code[base]);
            let (op1, a1, _, _, _) = decode_insn(scratch_code[base + 1]);
            let (cop, ca, cb, cc, cimm) = decode_insn(scratch_code[base + live - 3]);
            let (aop, oa, ob, oc, aimm) = decode_insn(scratch_code[base + live - 2]);
            let (rop, ra, _, _, _) = decode_insn(scratch_code[base + live - 1]);
            let assoc_ok = aimm == 0 && matches!(aop, OP_ADD | OP_MUL | OP_BIT_OR | OP_BIT_XOR);
            let p_lim = fn_meta.param_count as u8;
            let head_ok = op0 == OP_CMP_JZ
                && imm0 == 2
                && a0 < p_lim
                && ((c0 & CMP_FLAG_IMM8) != 0 || b0 < p_lim)
                && op1 == OP_RET
                && a1 < p_lim;
            let tail_ok = cop == OP_CALL
                && (cimm as u32) == (base as u32)
                && cc == p_lim
                && (cb >= p_lim || cb == 0)
                && assoc_ok
                && rop == OP_RET
                && ra == oa;
            let r_other = if tail_ok {
                if ob == ca && oc != ca {
                    Some(oc)
                } else if oc == ca && ob != ca {
                    Some(ob)
                } else {
                    None
                }
            } else {
                None
            };
            if head_ok && tail_ok {
                if let Some(ro) = r_other {
                    let mut body_ok = true;
                    for pc in 2..(live - 1) {
                        let (op, _, b, c, imm) = decode_insn(scratch_code[base + pc]);
                        if matches!(op, OP_RET | OP_RET_VOID) {
                            body_ok = false;
                            break;
                        }
                        if matches!(op, OP_CALL | OP_EXTERN_CALL) && c > 0 && b < p_lim {
                            body_ok = false;
                            break;
                        }
                        if matches!(op, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ | OP_TBZ) {
                            let t = (pc as i32) + imm;
                            if t <= 2 || t >= (live as i32) - 2 {
                                body_ok = false;
                                break;
                            }
                        }
                    }
                    if body_ok {
                        let body_len = (live - 3) - 2;
                        let mut tmp_body = [0u64; 64];
                        for k in 0..body_len {
                            tmp_body[k] = shift_regs_ge(scratch_code[base + 2 + k], p_lim);
                        }
                        let r_acc = p_lim;
                        let r_other_s = if ro >= p_lim { ro + 1 } else { ro };
                        let id_val = if aop == OP_MUL { 1 } else { 0 };
                        scratch_code[base + 2] = encode_insn(OP_LOAD_IMM, r_acc, 0, 0, id_val);
                        for k in 0..body_len {
                            scratch_code[base + 3 + k] = tmp_body[k];
                        }
                        let mut wp = 3 + body_len;
                        let arg_base = if cb >= p_lim { cb + 1 } else { cb };
                        if r_other_s >= p_lim {
                            for k in 0..p_lim {
                                if arg_base + k != k {
                                    scratch_code[base + wp] = encode_insn(OP_MOV, k, arg_base + k, 0, 0);
                                    wp += 1;
                                }
                            }
                            scratch_code[base + wp] = encode_insn(aop, r_acc, r_acc, r_other_s, 0);
                            wp += 1;
                        } else {
                            scratch_code[base + wp] = encode_insn(aop, r_acc, r_acc, r_other_s, 0);
                            wp += 1;
                            for k in 0..p_lim {
                                if arg_base + k != k {
                                    scratch_code[base + wp] = encode_insn(OP_MOV, k, arg_base + k, 0, 0);
                                    wp += 1;
                                }
                            }
                        }
                        scratch_code[base + wp] = encode_insn(OP_CMP_JZ, a0, b0, c0, 3 - (wp as i32));
                        wp += 1;
                        scratch_code[base + wp] = encode_insn(aop, r_acc, a1, r_acc, 0);
                        wp += 1;
                        scratch_code[base + wp] = encode_insn(OP_RET, r_acc, 0, 0, 0);
                        wp += 1;
                        live = wp;
                        max_reg_plus1 += 1;
                        did_tre = true;
                    }
                }
            }
        }
    }

    // 3c. Post-TRE local copy-prop + dead-MOV + adjacent temp-MOV folding & re-compaction.
    if did_tre && live <= OPT_MAX_FN_INSNS {
        leader_bits.fill(0);
        set_bit(&mut leader_bits, 0);
        for pc in 0..live {
            let (op, _, _, _, imm) = decode_insn(scratch_code[base + pc]);
            if matches!(op, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ | OP_TBZ) {
                let t = (pc as i32) + imm;
                if t >= 0 && (t as usize) < live {
                    set_bit(&mut leader_bits, t as usize);
                }
                if pc + 1 < live {
                    set_bit(&mut leader_bits, pc + 1);
                }
            }
        }
        let mut copy_bits = [0u32; 2];
        for pc in 0..live {
            if is_bit(&leader_bits, pc) {
                copy_bits = [0; 2];
            }
            let w = scratch_code[base + pc];
            let (op, a, b, _, _) = decode_insn(w);
            if op == OP_NOP {
                continue;
            }
            if op == OP_MOV {
                let rb = resolve_copy(&copy_bits, &copy_src, b);
                if a == rb {
                    scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                } else {
                    scratch_code[base + pc] = encode_insn(OP_MOV, a, rb, 0, 0);
                    if (a as usize) < OPT_TRACK_REGS {
                        clr_bit(&mut copy_bits, a as usize);
                    }
                    for k in 0..OPT_TRACK_REGS {
                        if is_bit(&copy_bits, k) && copy_src[k] == a {
                            clr_bit(&mut copy_bits, k);
                        }
                    }
                    if (a as usize) < OPT_TRACK_REGS && (rb as usize) < OPT_TRACK_REGS {
                        set_bit(&mut copy_bits, a as usize);
                        copy_src[a as usize] = rb;
                    }
                }
            } else if op == OP_CALL || op == OP_EXTERN_CALL {
                copy_bits = [0; 2];
            } else if let Some(dr) = insn_def(w) {
                if (dr as usize) < OPT_TRACK_REGS {
                    clr_bit(&mut copy_bits, dr as usize);
                }
                for k in 0..OPT_TRACK_REGS {
                    if is_bit(&copy_bits, k) && copy_src[k] == dr {
                        clr_bit(&mut copy_bits, k);
                    }
                }
            }
        }
        count_uses(scratch_code, base, live, &leader_bits, &mut use_cnt);
        for pc in 0..live {
            let w = scratch_code[base + pc];
            let (op, r, _, _, _) = decode_insn(w);
            if op != OP_MOV {
                continue;
            }
            let mut dead = use_cnt[r as usize] == 0 || is_dead_from(scratch_code, base, live, &leader_bits, pc + 1, r);
            if !dead && (r as u32) >= fn_meta.param_count {
                for q in (pc + 1)..live {
                    if q > pc + 1 && is_bit(&leader_bits, q) {
                        break;
                    }
                    let qw = scratch_code[base + q];
                    let (qop, _, _, _, qimm) = decode_insn(qw);
                    if qop == OP_NOP {
                        continue;
                    }
                    if insn_reads(qw, r) {
                        break;
                    }
                    if qop == OP_JMP && (q as i32) + qimm == 0 {
                        dead = true;
                        break;
                    }
                    if matches!(qop, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ | OP_TBZ | OP_RET | OP_RET_VOID) {
                        break;
                    }
                    if insn_def(qw) == Some(r) {
                        dead = true;
                        break;
                    }
                }
            }
            if dead {
                scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
            }
        }
        count_uses(scratch_code, base, live, &leader_bits, &mut use_cnt);
        for pc in 0..live {
            let w = scratch_code[base + pc];
            let op = (w & 0xFF) as u8;
            if op == OP_NOP {
                continue;
            }
            if let Some(def_r) = insn_def(w) {
                let mut next_pc = pc + 1;
                while next_pc < live
                    && (scratch_code[base + next_pc] & 0xFF) as u8 == OP_NOP
                    && !is_bit(&leader_bits, next_pc)
                {
                    next_pc += 1;
                }
                if next_pc < live && !is_bit(&leader_bits, next_pc) {
                    let (nop, na, nb, _, _) = decode_insn(scratch_code[base + next_pc]);
                    if nop == OP_MOV && nb == def_r && na != def_r {
                        let mut dead_t = use_cnt[def_r as usize] == 1
                            || is_dead_from(scratch_code, base, live, &leader_bits, next_pc + 1, def_r);
                        if !dead_t && (def_r as u32) >= fn_meta.param_count {
                            for q in (next_pc + 1)..live {
                                if q > next_pc + 1 && is_bit(&leader_bits, q) {
                                    break;
                                }
                                let qw = scratch_code[base + q];
                                let (qop, _, _, _, qimm) = decode_insn(qw);
                                if qop == OP_NOP {
                                    continue;
                                }
                                if insn_reads(qw, def_r) {
                                    break;
                                }
                                if qop == OP_JMP && (q as i32) + qimm == 0 {
                                    dead_t = true;
                                    break;
                                }
                                if matches!(qop, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ | OP_TBZ | OP_RET | OP_RET_VOID) {
                                    break;
                                }
                                if insn_def(qw) == Some(def_r) {
                                    dead_t = true;
                                    break;
                                }
                            }
                        }
                        if dead_t {
                            scratch_code[base + pc] = (w & !0xFF00) | ((na as u64) << 8);
                            scratch_code[base + next_pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                        }
                    }
                }
            }
        }
        let mut live2 = 0usize;
        for pc in 0..live {
            old_to_new[pc] = live2 as u16;
            if (scratch_code[base + pc] & 0xFF) as u8 != OP_NOP {
                live2 += 1;
            }
        }
        let mut out2 = 0usize;
        for pc in 0..live {
            let mut w = scratch_code[base + pc];
            let (op, a, b, c, imm) = decode_insn(w);
            if op == OP_NOP {
                continue;
            }
            if matches!(op, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ | OP_TBZ) {
                let old_t = (pc as i32) + imm;
                let new_t =
                    if old_t >= 0 && (old_t as usize) < live { old_to_new[old_t as usize] as usize } else { live2 };
                w = encode_insn(op, a, b, c, (new_t as i32) - (out2 as i32));
            }
            scratch_code[base + out2] = w;
            out2 += 1;
        }
        live = live2;
        max_reg_plus1 = scan_max_reg_plus1(scratch_code, base, live, fn_meta.param_count);
    }

    // 3d. Single-arg OP_CALL dst/arg coalescing (`CALL a = f(b)` -> `CALL b = f(b)` when `b > a`
    // and `a`'s entire live range is a straight-line post-call segment) so `A64_FN_SCRATCH_X0`
    // keeps both arg0 and return value directly in `x0` with ZERO MOVs around `BL`!
    if live >= 2 && live <= OPT_MAX_FN_INSNS {
        let mut tgt_bits = [0u32; 64];
        let mut has_multi_arg_call = false;
        for pc in 0..live {
            let (op, _, _, c, imm) = decode_insn(scratch_code[base + pc]);
            if (op == OP_CALL || op == OP_EXTERN_CALL) && c > 1 {
                has_multi_arg_call = true;
            }
            if matches!(op, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ | OP_TBZ) {
                let t = (pc as i32) + imm;
                if t >= 0 && (t as usize) < live {
                    set_bit(&mut tgt_bits, t as usize);
                }
            }
        }
        let mut x0_ret_reg = 0xFFu8;
        for pc in 0..live {
            let (op, a, b, c, imm) = decode_insn(scratch_code[base + pc]);
            if op == OP_CALL && c == 1 && a == b && (b as u32) >= fn_meta.param_count {
                if x0_ret_reg == 0xFF || b < x0_ret_reg {
                    x0_ret_reg = b;
                }
                continue;
            }
            if op != OP_CALL
                || c != 1
                || a == b
                || b <= a
                || (a as u32) < fn_meta.param_count
                || (b as u32) < fn_meta.param_count
            {
                continue;
            }
            // Find straight-line post-call segment where `a` is read.
            let seg_lim = live.min(pc + 9);
            let mut last_use_a = 0usize;
            for q in (pc + 1)..seg_lim {
                if is_bit(&tgt_bits, q) {
                    break;
                }
                let qw = scratch_code[base + q];
                let (qop, qa, _, _, _) = decode_insn(qw);
                if matches!(
                    qop,
                    OP_CALL | OP_EXTERN_CALL | OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ | OP_TBZ | OP_RET_VOID | OP_TRAP
                ) {
                    break;
                }
                if insn_reads(qw, a) {
                    last_use_a = q;
                }
                if insn_def(qw) == Some(b) || (qop == OP_LOAD_HI32 && qa == b) {
                    break;
                }
                if qop == OP_RET {
                    break;
                }
            }
            if last_use_a == 0 {
                continue;
            }
            // Verify `a` is only defined at `pc` and only read in `(pc + 1)..=last_use_a`,
            // and `b` is never read anywhere except `pc` and never defined in `(pc + 1)..=last_use_a`.
            let mut ok = true;
            for q in 0..live {
                if q == pc {
                    continue;
                }
                let qw = scratch_code[base + q];
                let (qop, qa, _, _, _) = decode_insn(qw);
                if insn_def(qw) == Some(a) || (qop == OP_LOAD_HI32 && qa == a) {
                    ok = false;
                    break;
                }
                if insn_reads(qw, b) {
                    ok = false;
                    break;
                }
                if (q <= pc || q > last_use_a) && insn_reads(qw, a) {
                    ok = false;
                    break;
                }
                if q > pc && q <= last_use_a && (insn_def(qw) == Some(b) || (qop == OP_LOAD_HI32 && qa == b)) {
                    ok = false;
                    break;
                }
            }
            if ok {
                scratch_code[base + pc] = encode_insn(OP_CALL, b, b, 1, imm);
                for q in (pc + 1)..=last_use_a {
                    scratch_code[base + q] = replace_reg_reads(scratch_code[base + q], a, b);
                }
                if x0_ret_reg == 0xFF || b < x0_ret_reg {
                    x0_ret_reg = b;
                }
            }
        }
        // Opt v9-B: Coalesce `q: ALU dst=d; q+1: RET d` -> `dst=x0_ret_reg; RET x0_ret_reg` for SCRATCH_X0 fns!
        if !has_multi_arg_call && x0_ret_reg != 0xFF && live >= 4 {
            for q in 2..(live - 1) {
                if is_bit(&tgt_bits, q + 1) {
                    continue;
                }
                let (rop, ra, _, _, _) = decode_insn(scratch_code[base + q + 1]);
                if rop != OP_RET || ra == x0_ret_reg {
                    continue;
                }
                let qw = scratch_code[base + q];
                let (qop, qa, _, _, _) = decode_insn(qw);
                if qa == ra && is_ret_x0_coalesce_op(qop) {
                    scratch_code[base + q] = (qw & !0xFF00) | ((x0_ret_reg as u64) << 8);
                    scratch_code[base + q + 1] = encode_insn(OP_RET, x0_ret_reg, 0, 0, 0);
                }
            }
        }
    }

    // 3d1. Opt v10-C: Contiguous call-arg copy-run coalescing (1:1 mirror of `opt_coalesce_call_arg_runs`).
    live = coalesce_call_arg_runs(scratch_code, base, live, &mut old_to_new);

    // 3d1b. Opt v14-C: Invert `COND_BR -> +2; JMP T` -> `!COND_BR -> T` before LICM & backedge inversion.
    live = super::pass_post_v14::opt_invert_branch_over_jmp(scratch_code, base, live, &mut old_to_new);

    // 3d2. Inner-loop multi-word `OP_LOAD_IMM` / `OP_LOAD_HI32` LICM (1:1 mirror of `opt_hoist_loop_consts`).
    if live >= 5 && live <= OPT_MAX_FN_INSNS {
        hoist_loop_consts(scratch_code, base, live, fn_meta.param_count, &mut max_reg_plus1);
    }

    // 3e. Zero-growth loop-backedge inversion (1:1 mirror of opt.metal):
    // Replace `jpc: OP_JMP -> hdr` with inverted `OP_CMP_JZ(ha, hb, hc ^ CMP_FLAG_JNZ) -> (hdr + 1)`
    // whenever `hdr` is `OP_CMP_JZ -> (jpc + 1)`, eliminating 1 unconditional branch per iteration.
    for jpc in 2..live {
        let (jop, _, _, _, jimm) = decode_insn(scratch_code[base + jpc]);
        if jop != OP_JMP || jpc + 1 >= live {
            continue;
        }
        let hdr_i = (jpc as i32) + jimm;
        if hdr_i < 0 {
            continue;
        }
        let hdr = hdr_i as usize;
        if hdr + 1 >= jpc {
            continue;
        }
        let (hop, ha, hb, hc, himm) = decode_insn(scratch_code[base + hdr]);
        if hop == OP_CMP_JZ && (hdr as i32) + himm == (jpc as i32) + 1 {
            let inv_hc = hc ^ CMP_FLAG_JNZ;
            let new_rel = ((hdr + 1) as i32) - (jpc as i32);
            scratch_code[base + jpc] = encode_insn(OP_CMP_JZ, ha, hb, inv_hc, new_rel);
        } else if hop == OP_TBZ && (hdr as i32) + himm == (jpc as i32) + 1 {
            let new_rel = ((hdr + 1) as i32) - (jpc as i32);
            scratch_code[base + jpc] = encode_insn(OP_TBZ, ha, hb, hc ^ 1, new_rel);
        }
    }

    // 3e2. Opt v10-D: Preheader LOAD_IMM fold into header & inverted backedge OP_CMP_JZ.
    live = fold_loop_header_cmp_imm(scratch_code, base, live, &mut old_to_new);

    // 3e3. Opt v11-B + v12-C/D: IV/MUL-loop BCE, base-ptr SR, 2-insn backedge inversion, and const-branch folding.
    live = opt_loop_bce_and_sr(scratch_code, base, live, scratch_cap, &mut max_reg_plus1, &mut old_to_new);

    // 3e4. Opt v12-A: Normalize void early-exit entry guard to `0: CMP_JZ -> +2; 1: RET_VOID` for shrink-wrapping.
    live = normalize_void_shrink_wrap(scratch_code, base, live, fn_meta.param_count, scratch_cap);

    // 3e5. Opt v13-B: Self-recursive early-exit base-case guard specialization (`fib`, `quicksort`, etc.).
    live = super::pass_loop_ext::opt_guard_self_recursive_calls(
        scratch_code,
        base,
        live,
        fn_meta.old_pc,
        fn_meta.param_count,
        scratch_cap,
    );

    // 3e5b. Opt v14-F1..3 + 14-D: Post-LICM const-branch fold, redundant guard/post-loop BCE, and read-only box SROA.
    live = super::pass_post_v14_cfg::opt_post_v14_quicksort_and_const_br(
        scratch_code,
        base,
        live,
        fn_meta.param_count,
        &mut old_to_new,
    );
    live = super::pass_post_v14::opt_sroa_readonly_box_alloca(
        scratch_code,
        base,
        live,
        fn_meta.param_count,
        &mut old_to_new,
    );

    // 3e6. Opt v13-C / v15-F: Non-escaping small-`ALLOCA` SROA w/ `LDP64`/`STP64` & scalar-slot promotion.
    live = super::pass_sroa::opt_sroa_local_alloca(
        scratch_code,
        base,
        live,
        fn_meta.param_count,
        scratch_cap,
        &mut max_reg_plus1,
        &mut old_to_new,
    );

    // 3e7. Opt v14-E: Basic-block CSE for repeated `LOAD_IMM + MADD` base pointers (unlocks `LDP64`/`STP64`).
    live = super::pass_post_v14::opt_cse_madd_base_ptrs(scratch_code, base, live, &mut max_reg_plus1, &mut old_to_new);

    // 3e8. Opt v15: Post-SROA copy-prop, `FMUL 2.0 -> FADD`, zero-growth loop-inv hoisting, & gap `LDP64` fusion.
    live = super::pass_post_v15::opt_post_v15_passes(scratch_code, base, live, &mut max_reg_plus1, &mut old_to_new);

    // 3f. Opt v9-C: Adjacent LOAD64/STORE64 -> OP_LDP64/OP_STP64 fusion (1:1 mirror of `opt_fuse_ldp_stp`).
    live = fuse_ldp_stp(scratch_code, base, live, &mut old_to_new);

    // 3g. Opt v14-F4: Tail-recursion loop invariant `OP_LDP64` + `OP_BOUNDS_CHK` backedge retargeting.
    super::pass_post_v14_cfg::opt_hoist_tail_loop_ldp_bce(
        scratch_code,
        base,
        live,
        fn_meta.old_pc,
        fn_meta.param_count,
        &mut max_reg_plus1,
    );
    (live, max_reg_plus1, false)
}
