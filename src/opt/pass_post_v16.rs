//! Opt v16 post-SROA & post-CSE optimization passes (1:1 mirror of `pass_post_v16.metal`):
//! - 16-B1 (`opt_elim_unreachable`): delete unreachable instructions after unconditional terminators.
//! - 16-B2 (`opt_thread_const_jumps`): thread `LOAD_IMM a, C; ...; JMP t` through `t: CMP_JZ a, #b`,
//!         fold exposed straight-line constant `CMP_JZ`, and clean up dead single-word `LOAD_IMM`s.
//! - 16-C  (`opt_post_v16_load_fwd`): basic-block redundant `LOAD64` forwarding across `LOAD64`/`LDP64`/
//!         `STORE64`/`STP64` (runs before `opt_post_v15_copy_prop` & `opt_fuse_gap_ldp64`).
//! - 16-D  (`opt_v16_load_disjoint_from_stores`): stride-disjoint `MADD` field-offset non-aliasing proof
//!         enabling `OP_LOAD64` hoisting out of loops containing disjoint `STORE64`/`STP64` stores.

use super::OPT_MAX_FN_INSNS;
use super::analysis::{insn_def, is_dead_from};
use super::inline_pass::is_bit;
use super::pass_loop_sr::{build_tgt_and_leader_bits, is_branch_op, modifies_reg};
use super::post_helpers::compact_nops;
use crate::bytecode::*;

#[inline]
fn v16_is_store_or_call(op: u8) -> bool {
    matches!(op, OP_STORE64 | OP_STORE8 | OP_STP64 | OP_STORE_IDX64 | OP_STORE_IDX8 | OP_CALL | OP_EXTERN_CALL)
}

#[inline]
fn v16_eval_int_cmp(va: i64, vb: i64, cc: u8, uns: bool) -> bool {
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

/// Opt v16-B1: Delete unreachable instructions immediately after `OP_JMP`/`OP_RET`/`OP_RET_VOID`/`OP_TRAP`
/// up to the next branch target (`tgt_bits`).
pub(super) fn opt_elim_unreachable(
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
    while p < live {
        let op = (code[base + p] & 0xFF) as u8;
        if matches!(op, OP_JMP | OP_RET | OP_RET_VOID | OP_TRAP) {
            let mut q = p + 1;
            while q < live && !is_bit(&tgt_bits, q) {
                if (code[base + q] & 0xFF) as u8 != OP_NOP {
                    code[base + q] = encode_insn(OP_NOP, 0, 0, 0, 0);
                    changed = true;
                }
                q += 1;
            }
            p = q;
        } else {
            p += 1;
        }
    }
    if changed {
        live = compact_nops(code, base, live, old_to_new);
    }
    live
}

/// Search backward in the same straight-line block before `pc` (up to 8 insns) for a single-word
/// `OP_LOAD_IMM reg, C`. Returns `(true, C)` if found.
#[inline]
fn find_block_const_i32(code: &[u64], base: usize, tgt_bits: &[u32; 64], pc: usize, reg: u8) -> (bool, i32) {
    let mut cur = reg;
    let lim = pc.min(8);
    for back in 1..=lim {
        if is_bit(tgt_bits, pc + 1 - back) {
            break;
        }
        let q = pc - back;
        let qw = code[base + q];
        let (qop, qa, qb, _, qimm) = decode_insn(qw);
        if qop == OP_LOAD_IMM && qa == cur {
            let has_hi = q + 1 < pc
                && (code[base + q + 1] & 0xFF) as u8 == OP_LOAD_HI32
                && (((code[base + q + 1] >> 8) & 0xFF) as u8) == cur;
            return (!has_hi, qimm);
        }
        if qop == OP_MOV && qa == cur {
            cur = qb;
            continue;
        }
        if modifies_reg(qw, cur)
            || is_branch_op(qop)
            || matches!(qop, OP_RET | OP_RET_VOID | OP_TRAP | OP_CALL | OP_EXTERN_CALL)
        {
            break;
        }
    }
    (false, 0)
}

/// Opt v16-B2: Thread constant `OP_JMP -> OP_CMP_JZ a, #imm`, fold exposed straight-line constant
/// `OP_CMP_JZ`, delete newly unreachable blocks, and eliminate dead single-word `OP_LOAD_IMM`s.
pub(super) fn opt_thread_const_jumps(
    code: &mut [u64],
    base: usize,
    mut live: usize,
    old_to_new: &mut [u16; OPT_MAX_FN_INSNS],
) -> usize {
    if live < 4 || live > OPT_MAX_FN_INSNS {
        return live;
    }
    let mut tgt_bits = [0u32; 64];
    let mut leader_bits = [0u32; 64];

    for _round in 0..2 {
        build_tgt_and_leader_bits(code, base, live, &mut tgt_bits, &mut leader_bits);
        let mut threaded = false;

        // Part A: Thread `LOAD_IMM ta, C; ...; pc: JMP tu` through `tu: CMP_JZ ta, #tb`.
        for pc in 0..live {
            let (op, _, _, _, imm) = decode_insn(code[base + pc]);
            if op != OP_JMP {
                continue;
            }
            let t = (pc as i32) + imm;
            if t < 0 || (t as usize) >= live {
                continue;
            }
            let tu = t as usize;
            if tu == pc {
                continue;
            }
            let (top, ta, tb, tfl, timm) = decode_insn(code[base + tu]);
            if top != OP_CMP_JZ || (tfl & CMP_FLAG_FLOAT) != 0 || (tfl & CMP_FLAG_IMM8) == 0 {
                continue;
            }
            let (found, val) = find_block_const_i32(code, base, &tgt_bits, pc, ta);
            if !found {
                continue;
            }
            let b_val = if (tfl & CMP_FLAG_IMM_SH12) != 0 { (tb as i64) << 12 } else { tb as i64 };
            let cond_t = v16_eval_int_cmp(val as i64, b_val, tfl & 7, (tfl & CMP_FLAG_UNSIGNED) != 0);
            let taken = if (tfl & CMP_FLAG_JNZ) != 0 { cond_t } else { !cond_t };
            let new_t = if taken { (tu as i32) + timm } else { (tu as i32) + 1 };
            if new_t >= 0 && (new_t as usize) < live && (new_t as usize) != pc {
                code[base + pc] = encode_insn(OP_JMP, 0, 0, 0, new_t - (pc as i32));
                threaded = true;
            }
        }

        if threaded {
            build_tgt_and_leader_bits(code, base, live, &mut tgt_bits, &mut leader_bits);
        }

        // Part B: Fold straight-line `LOAD_IMM a, C; ...; CMP_JZ a, #b` (newly exposed after Part A).
        let mut folded = false;
        for pc in 1..live {
            if is_bit(&tgt_bits, pc) {
                continue;
            }
            let (op, a, b, fl, imm) = decode_insn(code[base + pc]);
            if op != OP_CMP_JZ || (fl & CMP_FLAG_FLOAT) != 0 || (fl & CMP_FLAG_IMM8) == 0 {
                continue;
            }
            let (found, val) = find_block_const_i32(code, base, &tgt_bits, pc, a);
            if !found {
                continue;
            }
            let b_val = if (fl & CMP_FLAG_IMM_SH12) != 0 { (b as i64) << 12 } else { b as i64 };
            let cond_t = v16_eval_int_cmp(val as i64, b_val, fl & 7, (fl & CMP_FLAG_UNSIGNED) != 0);
            let taken = if (fl & CMP_FLAG_JNZ) != 0 { cond_t } else { !cond_t };
            code[base + pc] = if taken { encode_insn(OP_JMP, 0, 0, 0, imm) } else { encode_insn(OP_NOP, 0, 0, 0, 0) };
            folded = true;
        }

        if !threaded && !folded {
            break;
        }
        if folded {
            live = compact_nops(code, base, live, old_to_new);
        }
        live = opt_elim_unreachable(code, base, live, old_to_new);

        // Part C: Eliminate newly dead `OP_MOV`s & single-word `OP_LOAD_IMM`s, forward branches over
        // `OP_JMP` trampolines, drop `JMP +1`, invert `BR +2; JMP T`, and strip unreachable blocks.
        build_tgt_and_leader_bits(code, base, live, &mut tgt_bits, &mut leader_bits);
        let mut cleaned_mov = false;
        for q in 0..live {
            let (qop, qa, qb, _, _) = decode_insn(code[base + q]);
            if qop == OP_MOV && (qa == qb || (q + 1 < live && is_dead_from(code, base, live, &leader_bits, q + 1, qa)))
            {
                code[base + q] = encode_insn(OP_NOP, 0, 0, 0, 0);
                cleaned_mov = true;
            }
        }
        if cleaned_mov {
            live = compact_nops(code, base, live, old_to_new);
            build_tgt_and_leader_bits(code, base, live, &mut tgt_bits, &mut leader_bits);
        }
        let mut cleaned = false;
        for q in 0..live {
            let (qop, qa, _, _, _) = decode_insn(code[base + q]);
            if qop == OP_LOAD_IMM && q + 1 < live {
                let has_hi = !is_bit(&tgt_bits, q + 1)
                    && (code[base + q + 1] & 0xFF) as u8 == OP_LOAD_HI32
                    && (((code[base + q + 1] >> 8) & 0xFF) as u8) == qa;
                if !has_hi && is_dead_from(code, base, live, &leader_bits, q + 1, qa) {
                    code[base + q] = encode_insn(OP_NOP, 0, 0, 0, 0);
                    cleaned = true;
                }
            }
        }
        if cleaned {
            live = compact_nops(code, base, live, old_to_new);
        }
        let mut jmp_simp = false;
        for pc in 0..live {
            let (op, a, b, c, imm) = decode_insn(code[base + pc]);
            if op == OP_JMP && imm == 1 {
                code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                jmp_simp = true;
            } else if is_branch_op(op) {
                let t = (pc as i32) + imm;
                if t >= 0 && (t as usize) < live && (t as usize) != pc {
                    let tu = t as usize;
                    let (top, _, _, _, timm) = decode_insn(code[base + tu]);
                    if top == OP_JMP {
                        let t2 = (tu as i32) + timm;
                        if t2 >= 0 && (t2 as usize) < live && (t2 as usize) != tu && (t2 as usize) != pc {
                            code[base + pc] = encode_insn(op, a, b, c, t2 - (pc as i32));
                            jmp_simp = true;
                        }
                    }
                }
            }
        }
        if jmp_simp {
            live = compact_nops(code, base, live, old_to_new);
            live = opt_elim_unreachable(code, base, live, old_to_new);
        }
        live = super::pass_post_v14::opt_invert_branch_over_jmp(code, base, live, old_to_new);
        let mut drop_fall_jmp = false;
        for pc in 0..live {
            let (op, _, _, _, imm) = decode_insn(code[base + pc]);
            if op == OP_JMP && imm == 1 {
                code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                drop_fall_jmp = true;
            }
        }
        if drop_fall_jmp {
            live = compact_nops(code, base, live, old_to_new);
        }
    }
    live
}

/// Opt v16-C: Post-CSE basic-block redundant `LOAD64` forwarding across `LOAD64`/`LDP64`/`STORE64`/`STP64`.
pub(super) fn opt_post_v16_load_fwd(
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

    let mut c_valid = [false; 8];
    let mut c_base = [0u8; 8];
    let mut c_off = [0i32; 8];
    let mut c_val = [0u8; 8];
    let mut evict = 0usize;
    let mut changed = false;

    for pc in 0..live {
        if is_bit(&tgt_bits, pc) {
            c_valid.fill(false);
        }
        let w = code[base + pc];
        let (op, a, b, c, imm) = decode_insn(w);
        if op == OP_NOP {
            continue;
        }
        if op == OP_LOAD64 {
            let mut hit: usize = 8;
            for k in 0..8 {
                if c_valid[k] && c_base[k] == b && c_off[k] == imm {
                    hit = k;
                    break;
                }
            }
            if hit < 8 {
                let v = c_val[hit];
                code[base + pc] = if a == v { encode_insn(OP_NOP, 0, 0, 0, 0) } else { encode_insn(OP_MOV, a, v, 0, 0) };
                changed = true;
                if a != v {
                    for k in 0..8 {
                        if c_valid[k] && (c_base[k] == a || c_val[k] == a) {
                            c_valid[k] = false;
                        }
                    }
                }
            } else {
                for k in 0..8 {
                    if c_valid[k] && (c_base[k] == a || c_val[k] == a) {
                        c_valid[k] = false;
                    }
                }
                if a != b {
                    let mut slot = 8usize;
                    for k in 0..8 {
                        if !c_valid[k] {
                            slot = k;
                            break;
                        }
                    }
                    if slot == 8 {
                        slot = evict;
                        evict = (evict + 1) & 7;
                    }
                    c_valid[slot] = true;
                    c_base[slot] = b;
                    c_off[slot] = imm;
                    c_val[slot] = a;
                }
            }
        } else if op == OP_LDP64 {
            for k in 0..8 {
                if c_valid[k] && (c_base[k] == a || c_val[k] == a || c_base[k] == c || c_val[k] == c) {
                    c_valid[k] = false;
                }
            }
            if a != b && c != b && a != c {
                let mut s0 = 8usize;
                for k in 0..8 {
                    if !c_valid[k] {
                        s0 = k;
                        break;
                    }
                }
                if s0 == 8 {
                    s0 = evict;
                    evict = (evict + 1) & 7;
                }
                c_valid[s0] = true;
                c_base[s0] = b;
                c_off[s0] = imm;
                c_val[s0] = a;

                let mut s1 = 8usize;
                for k in 0..8 {
                    if !c_valid[k] {
                        s1 = k;
                        break;
                    }
                }
                if s1 == 8 {
                    s1 = evict;
                    evict = (evict + 1) & 7;
                }
                c_valid[s1] = true;
                c_base[s1] = b;
                c_off[s1] = imm + 8;
                c_val[s1] = c;
            }
        } else if op == OP_STORE64 {
            c_valid.fill(false);
            c_valid[0] = true;
            c_base[0] = a;
            c_off[0] = imm;
            c_val[0] = b;
        } else if op == OP_STP64 {
            c_valid.fill(false);
            c_valid[0] = true;
            c_base[0] = a;
            c_off[0] = imm;
            c_val[0] = b;
            c_valid[1] = true;
            c_base[1] = a;
            c_off[1] = imm + 8;
            c_val[1] = c;
        } else if v16_is_store_or_call(op)
            || op == OP_ALLOCA
            || is_branch_op(op)
            || matches!(op, OP_RET | OP_RET_VOID | OP_TRAP)
        {
            c_valid.fill(false);
        } else {
            let def = if op == OP_LOAD_HI32 { Some(a) } else { insn_def(w) };
            if let Some(d) = def {
                for k in 0..8 {
                    if c_valid[k] && (c_base[k] == d || c_val[k] == d) {
                        c_valid[k] = false;
                    }
                }
            }
        }
    }

    if changed {
        live = compact_nops(code, base, live, old_to_new);
    }
    live
}

/// Resolve constant i32 `LOAD_IMM` value for `reg` at `at_pc` (straight-line block scan up to 24 insns,
/// falling back to preheader `pre_imm_*` table when `reg` is loop-invariant).
#[inline]
fn resolve_stride_const(
    code: &[u64],
    base: usize,
    tgt_bits: &[u32; 64],
    at_pc: usize,
    reg: u8,
    mod_mask: u64,
    pre_imm_cnt: usize,
    pre_imm_reg: &[u8; 8],
    pre_imm_lo: &[i32; 8],
    pre_imm_is64: &[bool; 8],
) -> i32 {
    let lim = at_pc.min(64);
    for back in 1..=lim {
        if is_bit(tgt_bits, at_pc + 1 - back) {
            break;
        }
        let q = at_pc - back;
        let qw = code[base + q];
        let (qop, qa, _, _, qimm) = decode_insn(qw);
        if qop == OP_LOAD_IMM && qa == reg {
            let has_hi = q + 1 < at_pc
                && (code[base + q + 1] & 0xFF) as u8 == OP_LOAD_HI32
                && (((code[base + q + 1] >> 8) & 0xFF) as u8) == reg;
            return if !has_hi && qimm >= 16 && (qimm & 7) == 0 { qimm } else { 0 };
        }
        if modifies_reg(qw, reg) || is_branch_op(qop) || matches!(qop, OP_RET | OP_RET_VOID | OP_TRAP) {
            break;
        }
    }
    if (reg as usize) < 64 && ((mod_mask >> reg) & 1) == 0 {
        for ci in 0..pre_imm_cnt {
            if !pre_imm_is64[ci] && pre_imm_reg[ci] == reg {
                let v = pre_imm_lo[ci];
                return if v >= 16 && (v & 7) == 0 { v } else { 0 };
            }
        }
    }
    0
}

/// Opt v16-D: Stride-disjoint `MADD` field-offset non-aliasing proof for `OP_LOAD64 a, [b + load_off]`
/// inside `[hdr..=back_pc]`. Returns `true` iff every store in the loop is strictly disjoint from
/// `[b + load_off .. b + load_off + 8)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn opt_v16_load_disjoint_from_stores(
    code: &[u64],
    base: usize,
    tgt_bits: &[u32; 64],
    hdr: usize,
    back_pc: usize,
    mod_mask: u64,
    has_ext_branch_to_hdr: bool,
    pre_imm_cnt: usize,
    pre_imm_reg: &[u8; 8],
    pre_imm_lo: &[i32; 8],
    pre_imm_is64: &[bool; 8],
    load_base: u8,
    load_off: i32,
) -> bool {
    if load_off < 0 || load_off > 4096 || (load_off & 7) != 0 {
        return false;
    }
    let mut need_madd = false;
    for sq in hdr..=back_pc {
        let (sop, sa, _, _, soff) = decode_insn(code[base + sq]);
        if matches!(sop, OP_CALL | OP_EXTERN_CALL | OP_ALLOCA | OP_STORE8 | OP_STORE_IDX64 | OP_STORE_IDX8) {
            return false;
        }
        if sop == OP_STORE64 || sop == OP_STP64 {
            let ssz = if sop == OP_STP64 { 16 } else { 8 };
            if soff < 0 || soff > 4096 || (soff & 7) != 0 {
                return false;
            }
            // Offset ranges must be strictly disjoint.
            if !(soff + ssz <= load_off || load_off + 8 <= soff) {
                return false;
            }
            if sa != load_base {
                need_madd = true;
            }
        }
    }
    if !need_madd {
        return true;
    }
    if has_ext_branch_to_hdr || hdr == 0 {
        return false;
    }

    // Resolve `load_base = MADD(_, stride_S, arr_base)` in the fallthrough preheader before `hdr`.
    let mut arr_base: u8 = 0xFF;
    let mut stride_s: i32 = 0;
    let mut madd_pc: usize = 0;
    let scan_lim = hdr.min(64);
    for back in 1..=scan_lim {
        if back > 1 && is_bit(tgt_bits, hdr + 1 - back) {
            break;
        }
        let q = hdr - back;
        let qw = code[base + q];
        let (qop, qa, qb, qc, qimm) = decode_insn(qw);
        if qop == OP_MADD && qa == load_base {
            let ab = (qimm as u32 & 0xFF) as u8;
            if (ab as usize) >= 64 || ((mod_mask >> ab) & 1) != 0 {
                return false;
            }
            let s_b = resolve_stride_const(
                code,
                base,
                tgt_bits,
                q,
                qb,
                mod_mask,
                pre_imm_cnt,
                pre_imm_reg,
                pre_imm_lo,
                pre_imm_is64,
            );
            let s_c = resolve_stride_const(
                code,
                base,
                tgt_bits,
                q,
                qc,
                mod_mask,
                pre_imm_cnt,
                pre_imm_reg,
                pre_imm_lo,
                pre_imm_is64,
            );
            let s = if s_b != 0 && s_c == 0 {
                s_b
            } else if s_c != 0 && s_b == 0 {
                s_c
            } else {
                0
            };
            if s >= 16 && load_off + 8 <= s {
                arr_base = ab;
                stride_s = s;
                madd_pc = q;
            }
            break;
        }
        if modifies_reg(qw, load_base) || matches!(qop, OP_JMP | OP_RET | OP_RET_VOID | OP_TRAP) {
            break;
        }
    }
    if arr_base == 0xFF || stride_s < 16 {
        return false;
    }
    for r in (madd_pc + 1)..hdr {
        if modifies_reg(code[base + r], arr_base) {
            return false;
        }
    }

    // Verify every store with `sa != load_base` uses `MADD sa, _, stride_s, arr_base` with `soff + ssz <= stride_s`.
    for sq in hdr..=back_pc {
        let (sop, sa, _, _, soff) = decode_insn(code[base + sq]);
        if sop != OP_STORE64 && sop != OP_STP64 {
            continue;
        }
        let ssz = if sop == OP_STP64 { 16 } else { 8 };
        if soff + ssz > stride_s {
            return false;
        }
        if sa == load_base {
            continue;
        }
        let mut store_ok = false;
        let slen = (sq - hdr).min(96);
        for back in 1..=slen {
            if is_bit(tgt_bits, sq + 1 - back) {
                break;
            }
            let q = sq - back;
            let qw = code[base + q];
            let (qop, qa, qb, qc, qimm) = decode_insn(qw);
            if qop == OP_MADD && qa == sa {
                let ab = (qimm as u32 & 0xFF) as u8;
                if ab == arr_base {
                    let s_b = resolve_stride_const(
                        code,
                        base,
                        tgt_bits,
                        q,
                        qb,
                        mod_mask,
                        pre_imm_cnt,
                        pre_imm_reg,
                        pre_imm_lo,
                        pre_imm_is64,
                    );
                    let s_c = resolve_stride_const(
                        code,
                        base,
                        tgt_bits,
                        q,
                        qc,
                        mod_mask,
                        pre_imm_cnt,
                        pre_imm_reg,
                        pre_imm_lo,
                        pre_imm_is64,
                    );
                    if (s_b == stride_s && s_c == 0) || (s_c == stride_s && s_b == 0) {
                        store_ok = true;
                    }
                }
                break;
            }
            if modifies_reg(qw, sa) || is_branch_op(qop) || matches!(qop, OP_RET | OP_RET_VOID | OP_TRAP) {
                break;
            }
        }
        if !store_ok {
            return false;
        }
    }
    true
}
