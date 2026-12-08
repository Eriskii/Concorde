//! Pass 4: Exact 64-reg liveness + interference-graph coloring & frequency-guided register compaction
//! (1:1 mirror of `pass_regalloc.metal`).

use super::OptFnMeta;
use super::analysis::insn_def;
use super::inline_pass::{is_bit, set_bit};
use crate::bytecode::*;

#[inline]
fn bit64(r: u8) -> u64 {
    if r < 64 { 1u64 << r } else { 0 }
}

#[inline]
fn insn_def_mask64(w: u64) -> u64 {
    let (op, a, _, c, _) = decode_insn(w);
    match op {
        OP_LDP64 => bit64(a) | bit64(c),
        OP_LOAD_HI32 => bit64(a),
        _ => insn_def(w).map_or(0, bit64),
    }
}

#[inline]
fn insn_use_mask64(w: u64) -> u64 {
    let (op, a, b, c, imm) = decode_insn(w);
    match op {
        OP_NOP | OP_LOAD_IMM | OP_JMP | OP_RET_VOID | OP_ALLOCA | OP_RODATA_ADDR | OP_TRAP => 0,
        OP_LOAD_HI32 | OP_JZ | OP_JNZ | OP_TBZ | OP_RET => bit64(a),
        OP_MOV | OP_NEG | OP_NOT | OP_BIT_NOT | OP_BOOL_NORM | OP_LOAD64 | OP_LOAD8 | OP_LDP64 | OP_ADD_IMM
        | OP_FNEG | OP_FSQRT | OP_FABS | OP_FFLOOR | OP_FCEIL | OP_FROUND | OP_FTRUNC | OP_I64_TO_F64
        | OP_U64_TO_F64 | OP_F64_TO_I64 | OP_F64_TO_U64 | OP_SHL_IMM | OP_SHR_IMM | OP_LSHR_IMM | OP_AND_MASK
        | OP_ROR_IMM | OP_CLZ | OP_CTZ | OP_BSWAP | OP_POPCNT | OP_UDIV_IMM | OP_UMOD_IMM => bit64(b),
        OP_STORE64 => bit64(a) | bit64(b),
        OP_STORE8 => bit64(a) | if c == 0 { bit64(b) } else { 0 },
        OP_STP64 => bit64(a) | bit64(b) | bit64(c),
        OP_BOUNDS_CHK => bit64(a) | if c == 0 { bit64(b) } else { 0 },
        OP_CMP_JZ => bit64(a) | if (c & CMP_FLAG_IMM8) == 0 { bit64(b) } else { 0 },
        OP_STORE_IDX64 | OP_STORE_IDX8 => bit64(a) | bit64(b) | if imm == 0 { bit64(c) } else { 0 },
        OP_CALL | OP_EXTERN_CALL => {
            let mut m = 0u64;
            for ak in 0..(c as usize) {
                let r = (b as usize) + ak;
                if r < 64 {
                    m |= 1u64 << r;
                }
            }
            m
        }
        OP_MADD | OP_MSUB | OP_FMADD | OP_SELECT => bit64(b) | bit64(c) | bit64((imm as u32 & 0xFF) as u8),
        OP_CMP_SELECT => {
            let u = imm as u32;
            let lhs = (u & 0xFF) as u8;
            let rhs = ((u >> 8) & 0xFF) as u8;
            let fl = ((u >> 16) & 0xFF) as u8;
            bit64(b) | bit64(c) | bit64(lhs) | if (fl & CMP_FLAG_IMM8) == 0 { bit64(rhs) } else { 0 }
        }
        _ => bit64(b) | bit64(c),
    }
}

#[inline]
fn accum_fp_int_masks64(w: u64, fp_used: &mut u64, int_used: &mut u64) {
    let (op, a, b, c, imm) = decode_insn(w);
    match op {
        OP_NOP | OP_JMP | OP_RET_VOID | OP_TRAP | OP_LOAD_IMM | OP_RET | OP_MOV => {}
        OP_LOAD_HI32 | OP_JZ | OP_JNZ | OP_TBZ | OP_RODATA_ADDR | OP_ALLOCA => *int_used |= bit64(a),
        OP_LOAD64 | OP_LDP64 => *int_used |= bit64(b),
        OP_STORE64 | OP_STP64 => *int_used |= bit64(a),
        OP_FNEG | OP_FSQRT | OP_FABS | OP_FFLOOR | OP_FCEIL | OP_FROUND | OP_FTRUNC => {
            *fp_used |= bit64(a) | bit64(b);
        }
        OP_I64_TO_F64 | OP_U64_TO_F64 => {
            *fp_used |= bit64(a);
            *int_used |= bit64(b);
        }
        OP_F64_TO_I64 | OP_F64_TO_U64 => {
            *int_used |= bit64(a);
            *fp_used |= bit64(b);
        }
        OP_FADD | OP_FSUB | OP_FMUL | OP_FDIV => *fp_used |= bit64(a) | bit64(b) | bit64(c),
        OP_FMADD => *fp_used |= bit64(a) | bit64(b) | bit64(c) | bit64((imm as u32 & 0xFF) as u8),
        OP_MADD | OP_MSUB => *int_used |= bit64(a) | bit64(b) | bit64(c) | bit64((imm as u32 & 0xFF) as u8),
        OP_SELECT => *int_used |= bit64((imm as u32 & 0xFF) as u8),
        OP_CMP_SELECT => {
            let u = imm as u32;
            let lhs = (u & 0xFF) as u8;
            let rhs = ((u >> 8) & 0xFF) as u8;
            let fl = ((u >> 16) & 0xFF) as u8;
            if (fl & CMP_FLAG_FLOAT) != 0 {
                *fp_used |= bit64(lhs);
                if (fl & CMP_FLAG_IMM8) == 0 {
                    *fp_used |= bit64(rhs);
                }
            } else {
                *int_used |= bit64(lhs);
                if (fl & CMP_FLAG_IMM8) == 0 {
                    *int_used |= bit64(rhs);
                }
            }
        }
        OP_FEQ | OP_FNE | OP_FLT | OP_FLE | OP_FGT | OP_FGE => {
            *int_used |= bit64(a);
            *fp_used |= bit64(b) | bit64(c);
        }
        OP_NEG | OP_NOT | OP_BIT_NOT | OP_BOOL_NORM | OP_LOAD8 | OP_ADD_IMM | OP_SHL_IMM | OP_SHR_IMM | OP_LSHR_IMM
        | OP_AND_MASK | OP_ROR_IMM | OP_CLZ | OP_CTZ | OP_BSWAP | OP_POPCNT | OP_UDIV_IMM | OP_UMOD_IMM => {
            *int_used |= bit64(a) | bit64(b)
        }
        OP_STORE8 | OP_BOUNDS_CHK => *int_used |= bit64(a) | if c == 0 { bit64(b) } else { 0 },
        OP_STORE_IDX64 | OP_STORE_IDX8 => *int_used |= bit64(a) | bit64(b) | if imm == 0 { bit64(c) } else { 0 },
        OP_CMP_JZ => {
            if (c & CMP_FLAG_FLOAT) != 0 {
                *fp_used |= bit64(a) | if (c & CMP_FLAG_IMM8) == 0 { bit64(b) } else { 0 };
            } else {
                *int_used |= bit64(a) | if (c & CMP_FLAG_IMM8) == 0 { bit64(b) } else { 0 };
            }
        }
        OP_CALL | OP_EXTERN_CALL => {
            *int_used |= bit64(a);
            for ak in 0..(c as usize) {
                let r = (b as usize) + ak;
                if r < 64 {
                    *int_used |= 1u64 << r;
                }
            }
        }
        _ => *int_used |= bit64(a) | bit64(b) | bit64(c),
    }
}

#[inline]
fn live_out_at(scratch_code: &[u64], base: usize, live: usize, i: usize, live_in: &[u64; 256]) -> u64 {
    let (op, _, _, _, imm) = decode_insn(scratch_code[base + i]);
    let mut out = 0u64;
    if op == OP_JMP {
        let t = (i as i32) + imm;
        if t >= 0 && (t as usize) < live {
            out |= live_in[t as usize];
        }
    } else if matches!(op, OP_JZ | OP_JNZ | OP_CMP_JZ | OP_TBZ) {
        if i + 1 < live {
            out |= live_in[i + 1];
        }
        let t = (i as i32) + imm;
        if t >= 0 && (t as usize) < live {
            out |= live_in[t as usize];
        }
    } else if !matches!(op, OP_RET | OP_RET_VOID | OP_TRAP) && i + 1 < live {
        out |= live_in[i + 1];
    }
    out
}

pub(super) fn pass_regalloc(
    scratch_code: &mut [u64],
    base: usize,
    live: usize,
    mut max_reg_plus1: u32,
    fn_meta: OptFnMeta,
) -> u32 {
    // 4. Loop-depth weighting + exact 64-reg liveness/interference coloring (1:1 mirror of `pass_regalloc.metal`).
    let mut loop_lo = [0u16; 16];
    let mut loop_hi = [0u16; 16];
    let mut loop_cnt = 0usize;
    let mut has_call = false;
    for pc in 0..live {
        let (op, _, _, _, imm) = decode_insn(scratch_code[base + pc]);
        if op == OP_CALL || op == OP_EXTERN_CALL {
            has_call = true;
        }
        if matches!(op, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ | OP_TBZ) {
            let t = (pc as i32) + imm;
            if t >= 0 && (t as usize) <= pc && loop_cnt < 16 {
                loop_lo[loop_cnt] = t as u16;
                loop_hi[loop_cnt] = pc as u16;
                loop_cnt += 1;
            }
        }
    }

    let mut pinned_bits = [0u32; 8];
    let mut used_bits = [0u32; 8];
    let mut reg_weight = [0u16; 256];
    for r in 0..(fn_meta.param_count as usize).min(256) {
        set_bit(&mut pinned_bits, r);
        set_bit(&mut used_bits, r);
    }
    let add_w = |weights: &mut [u16; 256], r: usize, w_pc: u16| {
        let sum = (weights[r] as u32) + (w_pc as u32);
        weights[r] = if sum > 65000 { 65000 } else { sum as u16 };
    };
    for pc in 0..live {
        let mut depth = 0u32;
        for lk in 0..loop_cnt {
            if (loop_lo[lk] as usize) <= pc && pc <= (loop_hi[lk] as usize) {
                depth += 1;
            }
        }
        let d = depth.min(3);
        let w_pc = (1u32 << (d * 3)) as u16;
        let (op, a, b, c, imm) = decode_insn(scratch_code[base + pc]);
        if op == OP_CALL || op == OP_EXTERN_CALL {
            if c >= 2 {
                for k in 0..(c as usize) {
                    if (b as usize) + k < 256 {
                        set_bit(&mut pinned_bits, (b as usize) + k);
                        set_bit(&mut used_bits, (b as usize) + k);
                        add_w(&mut reg_weight, (b as usize) + k, w_pc);
                    }
                }
            } else if c == 1 {
                set_bit(&mut used_bits, b as usize);
                add_w(&mut reg_weight, b as usize, w_pc);
            }
        }
        match op {
            OP_JMP | OP_RET_VOID | OP_TRAP => {}
            OP_LOAD_IMM | OP_LOAD_HI32 | OP_JZ | OP_JNZ | OP_TBZ | OP_RET | OP_ALLOCA | OP_RODATA_ADDR => {
                set_bit(&mut used_bits, a as usize);
                add_w(&mut reg_weight, a as usize, w_pc);
            }
            OP_MOV | OP_NEG | OP_NOT | OP_BIT_NOT | OP_BOOL_NORM | OP_LOAD64 | OP_STORE64 | OP_LOAD8 | OP_ADD_IMM
            | OP_FNEG | OP_FSQRT | OP_FABS | OP_FFLOOR | OP_FCEIL | OP_FROUND | OP_FTRUNC | OP_I64_TO_F64
            | OP_U64_TO_F64 | OP_F64_TO_I64 | OP_F64_TO_U64 | OP_SHL_IMM | OP_SHR_IMM | OP_LSHR_IMM | OP_AND_MASK
            | OP_ROR_IMM | OP_CLZ | OP_CTZ | OP_BSWAP | OP_POPCNT | OP_UDIV_IMM | OP_UMOD_IMM => {
                set_bit(&mut used_bits, a as usize);
                set_bit(&mut used_bits, b as usize);
                add_w(&mut reg_weight, a as usize, w_pc);
                add_w(&mut reg_weight, b as usize, w_pc);
            }
            OP_STORE8 | OP_BOUNDS_CHK => {
                set_bit(&mut used_bits, a as usize);
                add_w(&mut reg_weight, a as usize, w_pc);
                if c == 0 {
                    set_bit(&mut used_bits, b as usize);
                    add_w(&mut reg_weight, b as usize, w_pc);
                }
            }
            OP_CMP_JZ => {
                set_bit(&mut used_bits, a as usize);
                add_w(&mut reg_weight, a as usize, w_pc);
                if (c & CMP_FLAG_IMM8) == 0 {
                    set_bit(&mut used_bits, b as usize);
                    add_w(&mut reg_weight, b as usize, w_pc);
                }
            }
            OP_STORE_IDX64 | OP_STORE_IDX8 => {
                set_bit(&mut used_bits, a as usize);
                set_bit(&mut used_bits, b as usize);
                add_w(&mut reg_weight, a as usize, w_pc);
                add_w(&mut reg_weight, b as usize, w_pc);
                if imm == 0 {
                    set_bit(&mut used_bits, c as usize);
                    add_w(&mut reg_weight, c as usize, w_pc);
                }
            }
            OP_CALL | OP_EXTERN_CALL => {
                set_bit(&mut used_bits, a as usize);
                add_w(&mut reg_weight, a as usize, w_pc);
            }
            OP_MADD | OP_MSUB | OP_FMADD | OP_SELECT => {
                let d = (imm as u32 & 0xFF) as usize;
                set_bit(&mut used_bits, a as usize);
                set_bit(&mut used_bits, b as usize);
                set_bit(&mut used_bits, c as usize);
                set_bit(&mut used_bits, d);
                add_w(&mut reg_weight, a as usize, w_pc);
                add_w(&mut reg_weight, b as usize, w_pc);
                add_w(&mut reg_weight, c as usize, w_pc);
                add_w(&mut reg_weight, d, w_pc);
            }
            OP_CMP_SELECT => {
                let u = imm as u32;
                let lhs = (u & 0xFF) as usize;
                let rhs = ((u >> 8) & 0xFF) as usize;
                let fl = ((u >> 16) & 0xFF) as u8;
                set_bit(&mut used_bits, a as usize);
                set_bit(&mut used_bits, b as usize);
                set_bit(&mut used_bits, c as usize);
                set_bit(&mut used_bits, lhs);
                add_w(&mut reg_weight, a as usize, w_pc);
                add_w(&mut reg_weight, b as usize, w_pc);
                add_w(&mut reg_weight, c as usize, w_pc);
                add_w(&mut reg_weight, lhs, w_pc);
                if (fl & CMP_FLAG_IMM8) == 0 {
                    set_bit(&mut used_bits, rhs);
                    add_w(&mut reg_weight, rhs, w_pc);
                }
            }
            _ => {
                set_bit(&mut used_bits, a as usize);
                set_bit(&mut used_bits, b as usize);
                set_bit(&mut used_bits, c as usize);
                add_w(&mut reg_weight, a as usize, w_pc);
                add_w(&mut reg_weight, b as usize, w_pc);
                add_w(&mut reg_weight, c as usize, w_pc);
            }
        }
    }

    let mut remap = [0u8; 256];
    for r in 0..256usize {
        remap[r] = r as u8;
    }
    let mut compact_max_plus1 = fn_meta.param_count.max(1);
    let mut any_remapped = false;
    let mut colored = false;

    // Exact 64-reg liveness + interference-graph coloring (reuses disjoint live ranges while
    // preserving pinned params/multi-arg calls, cross-call callee-saved partition, & pure-FP d-regs).
    if live <= 256 && max_reg_plus1 <= 64 {
        let mut live_in = [0u64; 256];
        let mut converged = false;
        for _iter in 0..24 {
            let mut changed = false;
            for k in 0..live {
                let i = (live - 1) - k;
                let w = scratch_code[base + i];
                let out = live_out_at(scratch_code, base, live, i, &live_in);
                let in_s = (out & !insn_def_mask64(w)) | insn_use_mask64(w);
                if in_s != live_in[i] {
                    live_in[i] = in_s;
                    changed = true;
                }
            }
            if !changed {
                converged = true;
                break;
            }
        }
        if converged {
            let mut cross_mask = 0u64;
            let mut fp_used = 0u64;
            let mut int_used = 0u64;
            for i in 0..live {
                let w = scratch_code[base + i];
                let (op, a, _, _, _) = decode_insn(w);
                accum_fp_int_masks64(w, &mut fp_used, &mut int_used);
                if op == OP_CALL || op == OP_EXTERN_CALL {
                    let out = if i + 1 < live { live_in[i + 1] } else { 0 };
                    cross_mask |= out & !bit64(a);
                }
            }
            let pure_fp_mask = fp_used & !int_used;
            let mut adj = [0u64; 64];
            let p_lim = (fn_meta.param_count as usize).min(64);
            let param_mask = if p_lim >= 64 { u64::MAX } else { (1u64 << p_lim) - 1 };
            let entry_live = live_in[0] | param_mask;
            for r in 0..64usize {
                if ((entry_live >> r) & 1) != 0 {
                    adj[r] |= entry_live & !(1u64 << r);
                }
            }
            for i in 0..live {
                let w = scratch_code[base + i];
                let (op, _, b, _, _) = decode_insn(w);
                let in_m = live_in[i];
                for r in 0..64usize {
                    if ((in_m >> r) & 1) != 0 {
                        adj[r] |= in_m & !(1u64 << r);
                    }
                }
                let def_m = insn_def_mask64(w);
                if def_m != 0 {
                    let out_m = live_out_at(scratch_code, base, live, i, &live_in);
                    let eff_out = (if op == OP_MOV { out_m & !bit64(b) } else { out_m }) | def_m;
                    for d in 0..64usize {
                        if ((def_m >> d) & 1) != 0 {
                            adj[d] |= eff_out & !(1u64 << d);
                        }
                    }
                    for u in 0..64usize {
                        if ((eff_out >> u) & 1) != 0 {
                            adj[u] |= def_m & !(1u64 << u);
                        }
                    }
                }
            }

            let mut color_members = [0u64; 64];
            let mut color_fp = 0u64;
            let mut color_nonfp = 0u64;
            let mut color_cross = 0u64;
            let mut color_noncross = 0u64;
            let mut done_mask = 0u64;
            let mut unpinned_cnt = 0usize;
            for r in 0..64usize {
                if !is_bit(&used_bits, r) {
                    continue;
                }
                if is_bit(&pinned_bits, r) {
                    done_mask |= 1u64 << r;
                    color_members[r] |= 1u64 << r;
                    if ((pure_fp_mask >> r) & 1) != 0 {
                        color_fp |= 1u64 << r;
                    } else {
                        color_nonfp |= 1u64 << r;
                    }
                    if has_call {
                        if ((cross_mask >> r) & 1) != 0 {
                            color_cross |= 1u64 << r;
                        } else {
                            color_noncross |= 1u64 << r;
                        }
                    }
                    compact_max_plus1 = compact_max_plus1.max((r + 1) as u32);
                } else {
                    unpinned_cnt += 1;
                }
            }
            for _step in 0..unpinned_cnt {
                let mut best_r = 64usize;
                let mut best_cross = false;
                let mut best_w = 0u16;
                for r in 0..64usize {
                    if !is_bit(&used_bits, r) || ((done_mask >> r) & 1) != 0 {
                        continue;
                    }
                    let rc = has_call && (((cross_mask >> r) & 1) != 0);
                    let rw = reg_weight[r];
                    if best_r == 64 || (rc && !best_cross) || (rc == best_cross && rw > best_w) {
                        best_r = r;
                        best_cross = rc;
                        best_w = rw;
                    }
                }
                if best_r >= 64 {
                    break;
                }
                let r_fp = ((pure_fp_mask >> best_r) & 1) != 0;
                let mut chosen = 64usize;
                for c in 0..64usize {
                    if (adj[best_r] & color_members[c]) != 0 {
                        continue;
                    }
                    if r_fp && ((color_nonfp >> c) & 1) != 0 {
                        continue;
                    }
                    if !r_fp && ((color_fp >> c) & 1) != 0 {
                        continue;
                    }
                    if has_call {
                        if best_cross && ((color_noncross >> c) & 1) != 0 {
                            continue;
                        }
                        if !best_cross && ((color_cross >> c) & 1) != 0 {
                            continue;
                        }
                        if !best_cross && r_fp && (c as u32) < fn_meta.param_count {
                            continue;
                        }
                    }
                    chosen = c;
                    break;
                }
                if chosen >= 64 {
                    chosen = best_r;
                }
                done_mask |= 1u64 << best_r;
                color_members[chosen] |= 1u64 << best_r;
                if r_fp {
                    color_fp |= 1u64 << chosen;
                } else {
                    color_nonfp |= 1u64 << chosen;
                }
                if has_call {
                    if best_cross {
                        color_cross |= 1u64 << chosen;
                    } else {
                        color_noncross |= 1u64 << chosen;
                    }
                }
                remap[best_r] = chosen as u8;
                if chosen != best_r {
                    any_remapped = true;
                }
                compact_max_plus1 = compact_max_plus1.max((chosen + 1) as u32);
            }
            colored = true;
        }
    }

    if !colored {
        // Fallback frequency-ordered bijection for large functions (`live > 256 || max_reg_plus1 > 64`).
        let mut done_bits = pinned_bits;
        let mut taken_slots = pinned_bits;
        let mut unpinned_cnt = 0usize;
        for r in 0..256usize {
            if is_bit(&used_bits, r) {
                if is_bit(&pinned_bits, r) {
                    compact_max_plus1 = compact_max_plus1.max((r + 1) as u32);
                } else {
                    unpinned_cnt += 1;
                }
            }
        }
        let mut next_free = 0usize;
        for _step in 0..unpinned_cnt {
            let mut best_r = 256usize;
            let mut best_w = 0u16;
            for r in 0..256usize {
                if !is_bit(&used_bits, r) || is_bit(&done_bits, r) {
                    continue;
                }
                let rw = reg_weight[r];
                if best_r == 256 || rw > best_w {
                    best_r = r;
                    best_w = rw;
                }
            }
            if best_r >= 256 {
                break;
            }
            while next_free < 256 && is_bit(&taken_slots, next_free) {
                next_free += 1;
            }
            if next_free >= 256 {
                break;
            }
            let nr = next_free;
            set_bit(&mut done_bits, best_r);
            set_bit(&mut taken_slots, nr);
            next_free += 1;
            remap[best_r] = nr as u8;
            if nr != best_r {
                any_remapped = true;
            }
            compact_max_plus1 = compact_max_plus1.max((nr + 1) as u32);
        }
    }

    if any_remapped || compact_max_plus1 < max_reg_plus1 {
        for pc in 0..live {
            let (op, mut a, mut b, mut c, mut imm) = decode_insn(scratch_code[base + pc]);
            match op {
                OP_JMP | OP_RET_VOID | OP_TRAP => {}
                OP_LOAD_IMM | OP_LOAD_HI32 | OP_JZ | OP_JNZ | OP_TBZ | OP_RET | OP_ALLOCA | OP_RODATA_ADDR => {
                    a = remap[a as usize];
                }
                OP_MOV | OP_NEG | OP_NOT | OP_BIT_NOT | OP_BOOL_NORM | OP_LOAD64 | OP_STORE64 | OP_LOAD8
                | OP_ADD_IMM | OP_FNEG | OP_FSQRT | OP_FABS | OP_FFLOOR | OP_FCEIL | OP_FROUND | OP_FTRUNC
                | OP_I64_TO_F64 | OP_U64_TO_F64 | OP_F64_TO_I64 | OP_F64_TO_U64 | OP_SHL_IMM | OP_SHR_IMM
                | OP_LSHR_IMM | OP_AND_MASK | OP_ROR_IMM | OP_CLZ | OP_CTZ | OP_BSWAP | OP_POPCNT | OP_UDIV_IMM
                | OP_UMOD_IMM => {
                    a = remap[a as usize];
                    b = remap[b as usize];
                }
                OP_STORE8 | OP_BOUNDS_CHK => {
                    a = remap[a as usize];
                    if c == 0 {
                        b = remap[b as usize];
                    }
                }
                OP_CMP_JZ => {
                    a = remap[a as usize];
                    if (c & CMP_FLAG_IMM8) == 0 {
                        b = remap[b as usize];
                    }
                }
                OP_STORE_IDX64 | OP_STORE_IDX8 => {
                    a = remap[a as usize];
                    b = remap[b as usize];
                    if imm == 0 {
                        c = remap[c as usize];
                    }
                }
                OP_CALL | OP_EXTERN_CALL => {
                    a = remap[a as usize];
                    if c == 1 {
                        b = remap[b as usize];
                    }
                }
                OP_MADD | OP_MSUB | OP_FMADD | OP_SELECT => {
                    a = remap[a as usize];
                    b = remap[b as usize];
                    c = remap[c as usize];
                    imm = remap[(imm as u32 & 0xFF) as usize] as i32;
                }
                OP_CMP_SELECT => {
                    let u = imm as u32;
                    let lhs = remap[(u & 0xFF) as usize] as u32;
                    let rhs_raw = ((u >> 8) & 0xFF) as usize;
                    let fl = (u >> 16) & 0xFF;
                    let rhs = if (fl & (CMP_FLAG_IMM8 as u32)) == 0 { remap[rhs_raw] as u32 } else { rhs_raw as u32 };
                    a = remap[a as usize];
                    b = remap[b as usize];
                    c = remap[c as usize];
                    imm = (lhs | (rhs << 8) | (fl << 16)) as i32;
                }
                _ => {
                    a = remap[a as usize];
                    b = remap[b as usize];
                    c = remap[c as usize];
                }
            }
            scratch_code[base + pc] = encode_insn(op, a, b, c, imm);
        }
        max_reg_plus1 = compact_max_plus1;
    }

    max_reg_plus1.min(256)
}
