//! Opt v15 post-SROA straight-line, FP, LICM, and gap-LDP64 passes (1:1 mirror of `pass_post_v15.metal`):
//! - 15-B: Post-SROA basic-block copy propagation (`MOV dst, src` -> `STORE64`/`STP64`/ALU) + dead/self-`MOV` elim.
//! - 15-C: IEEE-754 bit-exact `FMUL x, 2.0` -> `FADD x, x` strength reduction + dead constant cleanup.
//! - 15-D: Zero-growth in-place loop-invariant hoisting (innermost-first: 64-bit FP consts, non-zero `LOAD_IMM`
//!         w/ constant-reg reuse, invariant `MADD`/`ADD_SHL`/`ADD`/`SUB`/`MUL`, & store-free loop `LOAD64`).
//! - 15-E: Basic-block gap-aware `LOAD64` pair fusion -> 1-insn `OP_LDP64` across pure non-clobbering ALU.

use super::OPT_MAX_FN_INSNS;
use super::analysis::{insn_def, insn_reads, is_dead_from, replace_reg_reads};
use super::inline_pass::is_bit;
use super::pass_loop_sr::{build_tgt_and_leader_bits, is_branch_op, modifies_reg};
use super::post_helpers::compact_nops;
use crate::bytecode::*;

const F64_TWO_HI32: i32 = 0x4000_0000; // IEEE-754 +2.0: hi=0x4000_0000, lo=0

#[inline]
fn is_mem_store_or_call(op: u8) -> bool {
    matches!(op, OP_STORE64 | OP_STORE8 | OP_STP64 | OP_STORE_IDX64 | OP_STORE_IDX8 | OP_CALL | OP_EXTERN_CALL)
}

#[inline]
fn invalidate_alias_reg(valid: &mut u64, alias: &[u8; 64], r: u8) {
    if (r as usize) < 64 {
        *valid &= !(1u64 << r);
    }
    for k in 0..64usize {
        if ((*valid >> k) & 1) != 0 && alias[k] == r {
            *valid &= !(1u64 << k);
        }
    }
}

/// Opt v15-B: Basic-block forward copy propagation (`MOV a, b`) into reads (unlocks `STP64` after SROA)
/// plus dead/self-`OP_MOV` cleanup.
pub(super) fn opt_post_v15_copy_prop(
    code: &mut [u64],
    base: usize,
    mut live: usize,
    old_to_new: &mut [u16; OPT_MAX_FN_INSNS],
) -> usize {
    if live < 2 || live > OPT_MAX_FN_INSNS {
        return live;
    }
    let mut tgt_bits = [0u32; 64];
    let mut leader_bits = [0u32; 64];
    build_tgt_and_leader_bits(code, base, live, &mut tgt_bits, &mut leader_bits);

    let mut alias_valid: u64 = 0;
    let mut alias_src = [0u8; 64];
    let mut changed = false;

    for pc in 0..live {
        if is_bit(&leader_bits, pc) {
            alias_valid = 0;
        }
        let mut w = code[base + pc];
        let (op, a, b, c, _) = decode_insn(w);
        if op == OP_NOP {
            continue;
        }
        if op == OP_CALL || op == OP_EXTERN_CALL {
            alias_valid = 0;
            continue;
        }
        if op != OP_LOAD_HI32 {
            // Rewrite read operands using active single-block MOV aliases (up to 4 hops via stored root).
            let mut nw = w;
            for k in 0..64u8 {
                if ((alias_valid >> k) & 1) != 0 && insn_reads(nw, k) {
                    nw = replace_reg_reads(nw, k, alias_src[k as usize]);
                }
            }
            if nw != w {
                w = nw;
                code[base + pc] = w;
                changed = true;
            }
        }
        let (op2, a2, b2, c2, _) = decode_insn(w);
        if op2 == OP_MOV {
            if a2 == b2 {
                code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                changed = true;
                continue;
            }
            let src = if (b2 as usize) < 64 && ((alias_valid >> b2) & 1) != 0 { alias_src[b2 as usize] } else { b2 };
            invalidate_alias_reg(&mut alias_valid, &alias_src, a2);
            if (a2 as usize) < 64 && (src as usize) < 64 && a2 != src {
                alias_valid |= 1u64 << a2;
                alias_src[a2 as usize] = src;
            }
        } else if is_branch_op(op2) || matches!(op2, OP_RET | OP_RET_VOID | OP_TRAP) {
            alias_valid = 0;
        } else {
            if let Some(dr) = insn_def(w) {
                invalidate_alias_reg(&mut alias_valid, &alias_src, dr);
            }
            if op2 == OP_LOAD_HI32 {
                invalidate_alias_reg(&mut alias_valid, &alias_src, a2);
            } else if op2 == OP_LDP64 {
                invalidate_alias_reg(&mut alias_valid, &alias_src, a2);
                invalidate_alias_reg(&mut alias_valid, &alias_src, c2);
            }
            let _ = (a, b, c);
        }
    }

    // Delete dead `OP_MOV` instructions exposed by forwarding.
    for pc in 0..live {
        let (op, a, b, _, _) = decode_insn(code[base + pc]);
        if op == OP_MOV && (a == b || is_dead_from(code, base, live, &leader_bits, pc + 1, a)) {
            code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
            changed = true;
        }
    }
    if changed {
        live = compact_nops(code, base, live, old_to_new);
    }
    live
}

/// Opt v15-C: IEEE-754 bit-exact `FMUL a, x, 2.0` -> `FADD a, x, x` (saves 1 cycle & frees the `2.0` reg).
pub(super) fn opt_fmul_two_to_fadd(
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

    // Track single-definition `+2.0` registers (valid globally across all blocks) AND block-local `+2.0` regs.
    let mut def_cnt = [0u8; 64];
    let mut global_two: u64 = 0;
    let mut pc = 0usize;
    while pc < live {
        let w = code[base + pc];
        let (op, a, _, c, imm) = decode_insn(w);
        if op == OP_LOAD_IMM
            && imm == 0
            && (a as usize) < 64
            && pc + 1 < live
            && !is_bit(&tgt_bits, pc + 1)
            && (code[base + pc + 1] & 0xFF) as u8 == OP_LOAD_HI32
        {
            let (_, ha, _, _, himm) = decode_insn(code[base + pc + 1]);
            if ha == a && himm == F64_TWO_HI32 {
                if def_cnt[a as usize] == 0 {
                    def_cnt[a as usize] = 1;
                    global_two |= 1u64 << a;
                } else {
                    def_cnt[a as usize] = 2;
                    global_two &= !(1u64 << a);
                }
                pc += 2;
                continue;
            }
        }
        if let Some(d) = insn_def(w) {
            if (d as usize) < 64 {
                def_cnt[d as usize] = 2;
                global_two &= !(1u64 << d);
            }
        }
        if op == OP_LOAD_HI32 && (a as usize) < 64 {
            def_cnt[a as usize] = 2;
            global_two &= !(1u64 << a);
        } else if op == OP_LDP64 {
            if (a as usize) < 64 {
                def_cnt[a as usize] = 2;
                global_two &= !(1u64 << a);
            }
            if (c as usize) < 64 {
                def_cnt[c as usize] = 2;
                global_two &= !(1u64 << c);
            }
        }
        pc += 1;
    }

    let mut changed = false;
    let mut blk_two: u64 = 0;
    pc = 0;
    while pc < live {
        if is_bit(&leader_bits, pc) {
            blk_two = 0;
        }
        let w = code[base + pc];
        let (op, a, b, c, imm) = decode_insn(w);
        if op == OP_LOAD_IMM
            && imm == 0
            && (a as usize) < 64
            && pc + 1 < live
            && !is_bit(&tgt_bits, pc + 1)
            && (code[base + pc + 1] & 0xFF) as u8 == OP_LOAD_HI32
        {
            let (_, ha, _, _, himm) = decode_insn(code[base + pc + 1]);
            if ha == a && himm == F64_TWO_HI32 {
                blk_two |= 1u64 << a;
                pc += 2;
                continue;
            }
        }
        let two_mask = global_two | blk_two;
        if op == OP_FMUL {
            if (b as usize) < 64 && ((two_mask >> b) & 1) != 0 {
                code[base + pc] = encode_insn(OP_FADD, a, c, c, 0);
                changed = true;
            } else if (c as usize) < 64 && ((two_mask >> c) & 1) != 0 {
                code[base + pc] = encode_insn(OP_FADD, a, b, b, 0);
                changed = true;
            }
        }
        if let Some(d) = insn_def(w) {
            if (d as usize) < 64 {
                blk_two &= !(1u64 << d);
            }
        }
        if op == OP_LOAD_HI32 && (a as usize) < 64 {
            blk_two &= !(1u64 << a);
        } else if op == OP_LDP64 {
            if (a as usize) < 64 {
                blk_two &= !(1u64 << a);
            }
            if (c as usize) < 64 {
                blk_two &= !(1u64 << c);
            }
        }
        pc += 1;
    }

    if changed {
        // Delete newly dead `+2.0` `LOAD_IMM`+`LOAD_HI32` pairs.
        pc = 0;
        while pc + 1 < live {
            let (op0, a0, _, _, imm0) = decode_insn(code[base + pc]);
            let (op1, a1, _, _, imm1) = decode_insn(code[base + pc + 1]);
            if op0 == OP_LOAD_IMM
                && imm0 == 0
                && !is_bit(&tgt_bits, pc + 1)
                && op1 == OP_LOAD_HI32
                && a1 == a0
                && imm1 == F64_TWO_HI32
                && is_dead_from(code, base, live, &leader_bits, pc + 2, a0)
            {
                code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                code[base + pc + 1] = encode_insn(OP_NOP, 0, 0, 0, 0);
                pc += 2;
                continue;
            }
            pc += 1;
        }
        live = compact_nops(code, base, live, old_to_new);
    }
    live
}

#[inline]
fn find_hoist_span(
    code: &[u64],
    base: usize,
    live: usize,
    tgt_bits: &[u32; 64],
    leader_bits: &[u32; 64],
    hdr: usize,
    back_pc: usize,
    p: usize,
    ins_len: usize,
    a: u8,
) -> Option<(usize, bool)> {
    // Mode A: straight-line local def-to-redef in header block (no branch/target/call reading `a`).
    for m in (p + ins_len)..=back_pc {
        if is_bit(tgt_bits, m) {
            break;
        }
        let mw = code[base + m];
        let (mop, ma, _, _, _) = decode_insn(mw);
        if matches!(mop, OP_CALL | OP_EXTERN_CALL) {
            if insn_reads(mw, a) {
                return None;
            }
            break;
        }
        if mop == OP_LOAD_HI32 && ma == a {
            return None;
        }
        if modifies_reg(mw, a) {
            return Some((m + 1, false));
        }
        if is_branch_op(mop) || matches!(mop, OP_RET | OP_RET_VOID | OP_TRAP) {
            if !insn_reads(mw, a) && is_dead_from(code, base, live, leader_bits, m, a) {
                return Some((m, false));
            }
            break;
        }
    }
    // Mode B: single definition of `a` across the entire loop `[hdr..=back_pc]` and dead on all exits.
    for m in hdr..=back_pc {
        if m >= p && m < p + ins_len {
            continue;
        }
        let mw = code[base + m];
        let (mop, ma, _, _, mimm) = decode_insn(mw);
        if (m < p && insn_reads(mw, a)) || modifies_reg(mw, a) || (mop == OP_LOAD_HI32 && ma == a) {
            return None;
        }
        if matches!(mop, OP_CALL | OP_EXTERN_CALL) && insn_reads(mw, a) {
            return None;
        }
        if is_branch_op(mop) {
            let t = (m as i32) + mimm;
            if t < (hdr as i32) || t > (back_pc as i32) {
                if t >= 0 && (t as usize) < live && !is_dead_from(code, base, live, leader_bits, t as usize, a) {
                    return None;
                }
            }
        }
    }
    let back_op = (code[base + back_pc] & 0xFF) as u8;
    if back_op != OP_JMP && back_pc + 1 < live && !is_dead_from(code, base, live, leader_bits, back_pc + 1, a) {
        return None;
    }
    Some((back_pc + 1, true))
}

#[inline]
fn rotate_hoist_in_place(
    code: &mut [u64],
    base: usize,
    hdr: usize,
    back_pc: usize,
    p: usize,
    w0: u64,
    w1: u64,
    ins_len: usize,
) {
    // Shift `code[hdr..p]` right by `ins_len` using strictly forward-striding index `k` (AGX-safe!).
    let shift_cnt = p - hdr;
    for k in 0..shift_cnt {
        let src = p - 1 - k;
        code[base + src + ins_len] = code[base + src];
    }
    code[base + hdr] = w0;
    if ins_len == 2 {
        code[base + hdr + 1] = w1;
    }
    // Retarget loop backedges inside `[hdr + ins_len ..= back_pc]` that jump to `hdr` -> `hdr + ins_len`.
    for q in (hdr + ins_len)..=back_pc {
        let qw = code[base + q];
        let (qop, qa, qb, qc, qimm) = decode_insn(qw);
        if is_branch_op(qop) && (q as i32) + qimm == (hdr as i32) {
            code[base + q] = encode_insn(qop, qa, qb, qc, qimm + (ins_len as i32));
        }
    }
}

/// Opt v15-D: Zero-growth in-place loop-invariant hoisting (innermost-first):
/// hoists 64-bit FP constants, non-zero `LOAD_IMM` (with constant-reg reuse), pure invariant ALU
/// (`MADD`/`ADD_SHL`/`ADD`/`SUB`/`MUL`), and store-free loop-invariant `LOAD64` out of loop bodies.
pub(super) fn opt_hoist_loop_inv_v15(
    code: &mut [u64],
    base: usize,
    mut live: usize,
    max_reg_plus1: &mut u32,
    old_to_new: &mut [u16; OPT_MAX_FN_INSNS],
) -> usize {
    if live < 5 || live > OPT_MAX_FN_INSNS {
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
    let mut did_nop = false;

    for _round in 0..16 {
        build_tgt_and_leader_bits(code, base, live, &mut tgt_bits, &mut leader_bits);

        // Collect unique single-entry loops `(hdr, max_back_pc)` sorted innermost-first (smallest span).
        let mut loop_hdrs = [0u16; 32];
        let mut loop_backs = [0u16; 32];
        let mut num_loops = 0usize;
        for q in 1..live {
            let (qop, _, _, _, qimm) = decode_insn(code[base + q]);
            if !is_branch_op(qop) || qimm >= 0 {
                continue;
            }
            let h_i = (q as i32) + qimm;
            if h_i < 0 {
                continue;
            }
            let h = h_i as usize;
            if h >= q {
                continue;
            }
            let mut found = false;
            for li in 0..num_loops {
                if loop_hdrs[li] as usize == h {
                    if q > loop_backs[li] as usize {
                        loop_backs[li] = q as u16;
                    }
                    found = true;
                    break;
                }
            }
            if !found && num_loops < 32 {
                loop_hdrs[num_loops] = h as u16;
                loop_backs[num_loops] = q as u16;
                num_loops += 1;
            }
        }
        if num_loops == 0 {
            break;
        }

        // Try loops in ascending span order (innermost first).
        let mut used_loop = [false; 32];
        let mut hoisted_this_round = false;
        for _pick in 0..num_loops {
            let mut best = 32usize;
            let mut best_span = usize::MAX;
            for li in 0..num_loops {
                if !used_loop[li] {
                    let sp = (loop_backs[li] as usize) - (loop_hdrs[li] as usize);
                    if sp < best_span {
                        best_span = sp;
                        best = li;
                    }
                }
            }
            if best == 32 {
                break;
            }
            used_loop[best] = true;
            let hdr = loop_hdrs[best] as usize;
            let back_pc = loop_backs[best] as usize;

            // Preserve entry shrink-wrap guard at PC 0 (`0: CMP_JZ -> +2; 1: RET/RET_VOID`).
            if hdr == 0 {
                let (op0, _, _, _, imm0) = decode_insn(code[base]);
                let op1 = (code[base + 1] & 0xFF) as u8;
                if op0 == OP_CMP_JZ && imm0 == 2 && (op1 == OP_RET || op1 == OP_RET_VOID) {
                    continue;
                }
            }

            // Verify single-entry loop (no branch from outside `[hdr..=back_pc]` targets inside `(hdr..=back_pc]`).
            let mut single_entry = true;
            for q in 0..live {
                if q >= hdr && q <= back_pc {
                    continue;
                }
                let (qop, _, _, _, qimm) = decode_insn(code[base + q]);
                if is_branch_op(qop) {
                    let t = (q as i32) + qimm;
                    if t > (hdr as i32) && t <= (back_pc as i32) {
                        single_entry = false;
                        break;
                    }
                }
            }
            if !single_entry {
                continue;
            }

            // Compute modified regs, store/call flags, and header basic-block end.
            let mut mod_mask: u64 = 0;
            let mut loop_has_store_or_call = false;
            for q in hdr..=back_pc {
                let qw = code[base + q];
                let (qop, qa, _, qc, _) = decode_insn(qw);
                if is_mem_store_or_call(qop) || qop == OP_ALLOCA {
                    loop_has_store_or_call = true;
                }
                if let Some(d) = insn_def(qw) {
                    if (d as usize) < 64 {
                        mod_mask |= 1u64 << d;
                    }
                }
                if qop == OP_LOAD_HI32 && (qa as usize) < 64 {
                    mod_mask |= 1u64 << qa;
                } else if qop == OP_LDP64 {
                    if (qa as usize) < 64 {
                        mod_mask |= 1u64 << qa;
                    }
                    if (qc as usize) < 64 {
                        mod_mask |= 1u64 << qc;
                    }
                }
            }

            let mut hdr_blk_end = back_pc;
            for q in hdr..back_pc {
                if q > hdr && is_bit(&tgt_bits, q) {
                    hdr_blk_end = q;
                    break;
                }
                let qop = (code[base + q] & 0xFF) as u8;
                if is_branch_op(qop) || matches!(qop, OP_RET | OP_RET_VOID | OP_TRAP | OP_BOUNDS_CHK) {
                    hdr_blk_end = q;
                    break;
                }
            }
            if hdr_blk_end <= hdr {
                continue;
            }

            // Collect pre-loop already-available single-def constants immediately preceding `hdr` (when no external
            // branch bypasses the fallthrough preheader into `hdr`) so duplicate constants like `40` reuse 1 HW reg!
            let mut has_ext_branch_to_hdr = false;
            for r in 0..live {
                if r >= hdr && r <= back_pc {
                    continue;
                }
                let (rop, _, _, _, rimm) = decode_insn(code[base + r]);
                if is_branch_op(rop) && (r as i32) + rimm == (hdr as i32) {
                    has_ext_branch_to_hdr = true;
                    break;
                }
            }
            let mut pre_imm_cnt = 0usize;
            let mut pre_imm_reg = [0u8; 8];
            let mut pre_imm_lo = [0i32; 8];
            let mut pre_imm_hi = [0i32; 8];
            let mut pre_imm_is64 = [false; 8];
            let pre_lo = hdr.saturating_sub(12);
            let mut q = if has_ext_branch_to_hdr { hdr } else { pre_lo };
            while q < hdr && pre_imm_cnt < 8 {
                let (qop, qa, _, _, qimm) = decode_insn(code[base + q]);
                if qop == OP_LOAD_IMM && (qa as usize) < 64 && ((mod_mask >> qa) & 1) == 0 {
                    let is64 = q + 1 < hdr
                        && !is_bit(&tgt_bits, q + 1)
                        && (code[base + q + 1] & 0xFF) as u8 == OP_LOAD_HI32
                        && (((code[base + q + 1] >> 8) & 0xFF) as u8) == qa;
                    let qhi = if is64 { (code[base + q + 1] >> 32) as i32 } else { 0 };
                    let step = if is64 { 2 } else { 1 };
                    let mut intact = true;
                    for r in (q + step)..hdr {
                        let rw = code[base + r];
                        let rop = (rw & 0xFF) as u8;
                        if matches!(rop, OP_JMP | OP_RET | OP_RET_VOID | OP_TRAP)
                            || is_bit(&tgt_bits, r)
                            || modifies_reg(rw, qa)
                        {
                            intact = false;
                            break;
                        }
                    }
                    if intact {
                        pre_imm_reg[pre_imm_cnt] = qa;
                        pre_imm_lo[pre_imm_cnt] = qimm;
                        pre_imm_hi[pre_imm_cnt] = qhi;
                        pre_imm_is64[pre_imm_cnt] = is64;
                        pre_imm_cnt += 1;
                    }
                    q += step;
                    continue;
                }
                q += 1;
            }

            // Scan header block for the first hoistable invariant instruction.
            let mut p = hdr;
            while p < hdr_blk_end {
                let w = code[base + p];
                let (op, a, b, c, imm) = decode_insn(w);
                if op == OP_NOP || (a as usize) >= 64 {
                    p += 1;
                    continue;
                }

                // Case 1: 64-bit `LOAD_IMM` + `LOAD_HI32` pair.
                if op == OP_LOAD_IMM
                    && p + 1 < hdr_blk_end
                    && !is_bit(&tgt_bits, p + 1)
                    && (code[base + p + 1] & 0xFF) as u8 == OP_LOAD_HI32
                    && (((code[base + p + 1] >> 8) & 0xFF) as u8) == a
                {
                    let hi = (code[base + p + 1] >> 32) as i32;
                    let mut reuse: u8 = 0xFF;
                    for ci in 0..pre_imm_cnt {
                        if pre_imm_is64[ci] && pre_imm_lo[ci] == imm && pre_imm_hi[ci] == hi {
                            reuse = pre_imm_reg[ci];
                            break;
                        }
                    }
                    if reuse != 0xFF || *max_reg_plus1 < reg_cap {
                        if let Some((span_end, _)) =
                            find_hoist_span(code, base, live, &tgt_bits, &leader_bits, hdr, back_pc, p, 2, a)
                        {
                            let h = if reuse != 0xFF {
                                reuse
                            } else {
                                let nr = *max_reg_plus1 as u8;
                                *max_reg_plus1 += 1;
                                nr
                            };
                            for m in (p + 2)..span_end {
                                code[base + m] = replace_reg_reads(code[base + m], a, h);
                            }
                            if reuse != 0xFF {
                                code[base + p] = encode_insn(OP_NOP, 0, 0, 0, 0);
                                code[base + p + 1] = encode_insn(OP_NOP, 0, 0, 0, 0);
                                did_nop = true;
                            } else {
                                let nw0 = encode_insn(OP_LOAD_IMM, h, 0, 0, imm);
                                let nw1 = encode_insn(OP_LOAD_HI32, h, 0, 0, hi);
                                rotate_hoist_in_place(code, base, hdr, back_pc, p, nw0, nw1, 2);
                            }
                            hoisted_this_round = true;
                            break;
                        }
                    }
                    p += 2;
                    continue;
                }

                // Case 2: Non-zero single-word `LOAD_IMM` (skips paired `LOAD_HI32` and `imm == 0`).
                if op == OP_LOAD_IMM && imm != 0 {
                    let mut reuse: u8 = 0xFF;
                    for ci in 0..pre_imm_cnt {
                        if !pre_imm_is64[ci] && pre_imm_lo[ci] == imm {
                            reuse = pre_imm_reg[ci];
                            break;
                        }
                    }
                    if reuse != 0xFF || *max_reg_plus1 < reg_cap {
                        if let Some((span_end, _)) =
                            find_hoist_span(code, base, live, &tgt_bits, &leader_bits, hdr, back_pc, p, 1, a)
                        {
                            let h = if reuse != 0xFF {
                                reuse
                            } else {
                                let nr = *max_reg_plus1 as u8;
                                *max_reg_plus1 += 1;
                                nr
                            };
                            for m in (p + 1)..span_end {
                                code[base + m] = replace_reg_reads(code[base + m], a, h);
                            }
                            if reuse != 0xFF {
                                code[base + p] = encode_insn(OP_NOP, 0, 0, 0, 0);
                                did_nop = true;
                            } else {
                                let nw = encode_insn(OP_LOAD_IMM, h, 0, 0, imm);
                                rotate_hoist_in_place(code, base, hdr, back_pc, p, nw, 0, 1);
                            }
                            hoisted_this_round = true;
                            break;
                        }
                    }
                    p += 1;
                    continue;
                }

                // Case 3: Loop-invariant pure ALU (`MADD`/`ADD_SHL`/`ADD`/`SUB`/`MUL`).
                let is_inv_alu = match op {
                    OP_MADD => {
                        let d = (imm as u32 & 0xFF) as u8;
                        (b as usize) < 64
                            && (c as usize) < 64
                            && (d as usize) < 64
                            && ((mod_mask >> b) & 1) == 0
                            && ((mod_mask >> c) & 1) == 0
                            && ((mod_mask >> d) & 1) == 0
                    }
                    OP_ADD_SHL | OP_ADD | OP_SUB | OP_MUL => {
                        (b as usize) < 64
                            && (c as usize) < 64
                            && ((mod_mask >> b) & 1) == 0
                            && ((mod_mask >> c) & 1) == 0
                    }
                    _ => false,
                };
                if is_inv_alu && *max_reg_plus1 < reg_cap {
                    if let Some((span_end, _)) =
                        find_hoist_span(code, base, live, &tgt_bits, &leader_bits, hdr, back_pc, p, 1, a)
                    {
                        let h = *max_reg_plus1 as u8;
                        *max_reg_plus1 += 1;
                        for m in (p + 1)..span_end {
                            code[base + m] = replace_reg_reads(code[base + m], a, h);
                        }
                        let nw = encode_insn(op, h, b, c, imm);
                        rotate_hoist_in_place(code, base, hdr, back_pc, p, nw, 0, 1);
                        hoisted_this_round = true;
                        break;
                    }
                }

                // Case 4: Store-free or stride-disjoint `MADD` loop-invariant `LOAD64 a, [b + off]`.
                if op == OP_LOAD64
                    && (b as usize) < 64
                    && ((mod_mask >> b) & 1) == 0
                    && *max_reg_plus1 < reg_cap
                    && (!loop_has_store_or_call
                        || super::pass_post_v16::opt_v16_load_disjoint_from_stores(
                            code,
                            base,
                            &tgt_bits,
                            hdr,
                            back_pc,
                            mod_mask,
                            has_ext_branch_to_hdr,
                            pre_imm_cnt,
                            &pre_imm_reg,
                            &pre_imm_lo,
                            &pre_imm_is64,
                            b,
                            imm,
                        ))
                {
                    if let Some((span_end, _)) =
                        find_hoist_span(code, base, live, &tgt_bits, &leader_bits, hdr, back_pc, p, 1, a)
                    {
                        let h = *max_reg_plus1 as u8;
                        *max_reg_plus1 += 1;
                        for m in (p + 1)..span_end {
                            code[base + m] = replace_reg_reads(code[base + m], a, h);
                        }
                        let nw = encode_insn(OP_LOAD64, h, b, 0, imm);
                        rotate_hoist_in_place(code, base, hdr, back_pc, p, nw, 0, 1);
                        hoisted_this_round = true;
                        break;
                    }
                }

                p += 1;
            }
            if hoisted_this_round {
                break;
            }
        }
        if did_nop {
            live = compact_nops(code, base, live, old_to_new);
            did_nop = false;
        }
        if !hoisted_this_round {
            break;
        }
    }
    live
}

/// Opt v15-E: Gap-aware basic-block `LOAD64` pair fusion (`LOAD64 d1, [p+off]; <pure non-clobbering>;
/// LOAD64 d2, [p+off±8]` -> 1-insn `OP_LDP64`).
pub(super) fn opt_fuse_gap_ldp64(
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
    let mut p = 0usize;
    while p + 1 < live {
        let (op1, d1, b1, _, off1) = decode_insn(code[base + p]);
        if op1 != OP_LOAD64 || d1 == b1 || off1 < 0 || off1 > 504 || (off1 & 7) != 0 {
            p += 1;
            continue;
        }
        let lim = live.min(p + 8);
        for q in (p + 1)..lim {
            if is_bit(&tgt_bits, q) {
                break;
            }
            let qw = code[base + q];
            let (op2, d2, b2, _, off2) = decode_insn(qw);
            if op2 == OP_LOAD64
                && b2 == b1
                && d2 != d1
                && d2 != b1
                && ((off2 == off1 + 8 && off1 <= 496) || (off1 == off2 + 8 && off2 >= 0 && off2 <= 496))
            {
                let mut safe = true;
                for m in (p + 1)..q {
                    let mw = code[base + m];
                    if insn_reads(mw, d2) || modifies_reg(mw, d2) {
                        safe = false;
                        break;
                    }
                }
                if safe {
                    code[base + p] = if off2 == off1 + 8 {
                        encode_insn(OP_LDP64, d1, b1, d2, off1)
                    } else {
                        encode_insn(OP_LDP64, d2, b1, d1, off2)
                    };
                    code[base + q] = encode_insn(OP_NOP, 0, 0, 0, 0);
                    changed = true;
                    break;
                }
            }
            if is_mem_store_or_call(op2)
                || op2 == OP_ALLOCA
                || is_branch_op(op2)
                || matches!(op2, OP_RET | OP_RET_VOID | OP_TRAP)
                || modifies_reg(qw, b1)
            {
                break;
            }
        }
        p += 1;
    }
    if changed {
        live = compact_nops(code, base, live, old_to_new);
    }
    live
}

/// Combined Opt v15 + v16 post-pass entry point called from `pass_post_cfg` (1:1 mirror of `opt_post_v15_passes`).
pub(super) fn opt_post_v15_passes(
    code: &mut [u64],
    base: usize,
    mut live: usize,
    max_reg_plus1: &mut u32,
    old_to_new: &mut [u16; OPT_MAX_FN_INSNS],
) -> usize {
    live = super::pass_post_v16::opt_elim_unreachable(code, base, live, old_to_new);
    live = opt_post_v15_copy_prop(code, base, live, old_to_new);
    live = super::pass_post_v16::opt_thread_const_jumps(code, base, live, old_to_new);
    live = super::pass_post_v16::opt_post_v16_load_fwd(code, base, live, old_to_new);
    live = opt_post_v15_copy_prop(code, base, live, old_to_new);
    live = opt_fmul_two_to_fadd(code, base, live, old_to_new);
    live = opt_hoist_loop_inv_v15(code, base, live, max_reg_plus1, old_to_new);
    live = opt_fuse_gap_ldp64(code, base, live, old_to_new);
    live
}
