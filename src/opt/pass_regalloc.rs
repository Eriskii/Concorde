//! Pass 4: Pinned-aware frequency + cross-call liveness guided register compaction (1:1 mirror of `pass_regalloc.metal`).

use super::OptFnMeta;
use super::analysis::insn_def;
use super::inline_pass::{is_bit, set_bit};
use crate::bytecode::*;

pub(super) fn pass_regalloc(
    scratch_code: &mut [u64],
    base: usize,
    live: usize,
    mut max_reg_plus1: u32,
    fn_meta: OptFnMeta,
) -> u32 {
    // 4. Pinned-aware frequency + cross-call liveness guided register compaction (1:1 mirror of opt.metal).
    let mut loop_lo = [0u16; 16];
    let mut loop_hi = [0u16; 16];
    let mut loop_cnt = 0usize;
    let mut has_user_call = false;
    let mut has_call = false;
    for pc in 0..live {
        let (op, _, _, _, imm) = decode_insn(scratch_code[base + pc]);
        if op == OP_CALL {
            has_user_call = true;
            has_call = true;
        } else if op == OP_EXTERN_CALL {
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
            OP_MOV | OP_NEG | OP_NOT | OP_BIT_NOT | OP_BOOL_NORM | OP_LOAD64 | OP_STORE64 | OP_LOAD8 | OP_STORE8
            | OP_ADD_IMM | OP_FNEG | OP_FSQRT | OP_FABS | OP_FFLOOR | OP_FCEIL | OP_FROUND | OP_FTRUNC
            | OP_I64_TO_F64 | OP_U64_TO_F64 | OP_F64_TO_I64 | OP_F64_TO_U64 | OP_SHL_IMM | OP_SHR_IMM | OP_LSHR_IMM
            | OP_AND_MASK | OP_ROR_IMM | OP_CLZ | OP_CTZ | OP_BSWAP | OP_POPCNT | OP_UDIV_IMM | OP_UMOD_IMM => {
                set_bit(&mut used_bits, a as usize);
                set_bit(&mut used_bits, b as usize);
                add_w(&mut reg_weight, a as usize, w_pc);
                add_w(&mut reg_weight, b as usize, w_pc);
            }
            OP_BOUNDS_CHK => {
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
            OP_STORE_IDX8 => {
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

    // Exact cross-call liveness for small non-leaf functions (`live <= 64, max_reg_plus1 <= 32`)
    // so callee-saved hardware regs `x20..x27` pack densely at the bottom and caller-saved regs
    // land in zero-prologue `SCRATCH4` (`x12..x15`) while preserving VM `OP_CALL` `fp + b` safety!
    let mut cross_mask = 0u32;
    let mut live_in = [0u32; 64];
    let mut liveness_ok = false;
    if has_call && live <= 64 && max_reg_plus1 <= 32 {
        let mut converged = false;
        for _iter in 0..16 {
            let mut changed = false;
            for k in 0..live {
                let i = (live - 1) - k;
                let w = scratch_code[base + i];
                let (op, a, b, c, imm) = decode_insn(w);
                let mut out = 0u32;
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
                let mut in_s = out;
                if let Some(d) = insn_def(w) {
                    if d < 32 {
                        in_s &= !(1u32 << d);
                    }
                }
                match op {
                    OP_NOP | OP_LOAD_IMM | OP_JMP | OP_RET_VOID | OP_ALLOCA | OP_RODATA_ADDR | OP_TRAP => {}
                    OP_LOAD_HI32 | OP_JZ | OP_JNZ | OP_TBZ | OP_RET => {
                        if a < 32 {
                            in_s |= 1u32 << a;
                        }
                    }
                    OP_MOV | OP_NEG | OP_NOT | OP_BIT_NOT | OP_BOOL_NORM | OP_LOAD64 | OP_LOAD8 | OP_ADD_IMM
                    | OP_FNEG | OP_FSQRT | OP_FABS | OP_FFLOOR | OP_FCEIL | OP_FROUND | OP_FTRUNC | OP_I64_TO_F64
                    | OP_U64_TO_F64 | OP_F64_TO_I64 | OP_F64_TO_U64 | OP_SHL_IMM | OP_SHR_IMM | OP_LSHR_IMM
                    | OP_AND_MASK | OP_ROR_IMM | OP_CLZ | OP_CTZ | OP_BSWAP | OP_POPCNT | OP_UDIV_IMM | OP_UMOD_IMM => {
                        if b < 32 {
                            in_s |= 1u32 << b;
                        }
                    }
                    OP_STORE64 | OP_STORE8 => {
                        if a < 32 {
                            in_s |= 1u32 << a;
                        }
                        if b < 32 {
                            in_s |= 1u32 << b;
                        }
                    }
                    OP_BOUNDS_CHK => {
                        if a < 32 {
                            in_s |= 1u32 << a;
                        }
                        if c == 0 && b < 32 {
                            in_s |= 1u32 << b;
                        }
                    }
                    OP_CMP_JZ => {
                        if a < 32 {
                            in_s |= 1u32 << a;
                        }
                        if (c & CMP_FLAG_IMM8) == 0 && b < 32 {
                            in_s |= 1u32 << b;
                        }
                    }
                    OP_STORE_IDX64 => {
                        if a < 32 {
                            in_s |= 1u32 << a;
                        }
                        if b < 32 {
                            in_s |= 1u32 << b;
                        }
                        if c < 32 {
                            in_s |= 1u32 << c;
                        }
                    }
                    OP_STORE_IDX8 => {
                        if a < 32 {
                            in_s |= 1u32 << a;
                        }
                        if b < 32 {
                            in_s |= 1u32 << b;
                        }
                        if imm == 0 && c < 32 {
                            in_s |= 1u32 << c;
                        }
                    }
                    OP_CALL | OP_EXTERN_CALL => {
                        for ak in 0..(c as usize) {
                            let r = (b as usize) + ak;
                            if r < 32 {
                                in_s |= 1u32 << r;
                            }
                        }
                    }
                    OP_MADD | OP_MSUB | OP_FMADD | OP_SELECT => {
                        let d = (imm as u32 & 0xFF) as u8;
                        if b < 32 {
                            in_s |= 1u32 << b;
                        }
                        if c < 32 {
                            in_s |= 1u32 << c;
                        }
                        if d < 32 {
                            in_s |= 1u32 << d;
                        }
                    }
                    OP_CMP_SELECT => {
                        let u = imm as u32;
                        let lhs = (u & 0xFF) as u8;
                        let rhs = ((u >> 8) & 0xFF) as u8;
                        let fl = ((u >> 16) & 0xFF) as u8;
                        if b < 32 {
                            in_s |= 1u32 << b;
                        }
                        if c < 32 {
                            in_s |= 1u32 << c;
                        }
                        if lhs < 32 {
                            in_s |= 1u32 << lhs;
                        }
                        if (fl & CMP_FLAG_IMM8) == 0 && rhs < 32 {
                            in_s |= 1u32 << rhs;
                        }
                    }
                    _ => {
                        if b < 32 {
                            in_s |= 1u32 << b;
                        }
                        if c < 32 {
                            in_s |= 1u32 << c;
                        }
                    }
                }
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
            liveness_ok = true;
            for i in 0..live {
                let (op, a, _, _, _) = decode_insn(scratch_code[base + i]);
                if op == OP_CALL || op == OP_EXTERN_CALL {
                    let out = if i + 1 < live { live_in[i + 1] } else { 0 };
                    let after = if a < 32 { out & !(1u32 << a) } else { out };
                    cross_mask |= after;
                }
            }
        }
    }

    let mut remap = [0u8; 256];
    let mut compact_max_plus1 = fn_meta.param_count.max(1);
    let mut any_remapped = false;
    let mut use_freq_order = !has_user_call || liveness_ok;

    if use_freq_order {
        let mut done_bits = pinned_bits;
        let mut taken_slots = pinned_bits;
        let mut unpinned_cnt = 0usize;
        for r in 0..256usize {
            remap[r] = r as u8;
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
            let mut best_cross = false;
            let mut best_w = 0u16;
            for r in 0..256usize {
                if !is_bit(&used_bits, r) || is_bit(&done_bits, r) {
                    continue;
                }
                let rc = r < 32 && ((cross_mask >> r) & 1) != 0;
                let rw = reg_weight[r];
                if best_r == 256 || (rc && !best_cross) || (rc == best_cross && rw > best_w) {
                    best_r = r;
                    best_cross = rc;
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
        if has_user_call {
            // Verify VM sliding-window invariant: every register live across an `OP_CALL(base=b)`
            // must remain strictly `< new_b` so the callee frame `fp + new_b` never clobbers it!
            for i in 0..live {
                let (op, a, b, c, _) = decode_insn(scratch_code[base + i]);
                if op == OP_CALL {
                    let out = if i + 1 < live { live_in[i + 1] } else { 0 };
                    let after = if a < 32 { out & !(1u32 << a) } else { out };
                    let new_b = if c == 1 { remap[b as usize] } else { b };
                    for r in 0..32usize {
                        if ((after >> r) & 1) != 0 && remap[r] >= new_b {
                            use_freq_order = false;
                            break;
                        }
                    }
                    if !use_freq_order {
                        break;
                    }
                }
            }
        }
    }

    if !use_freq_order {
        // Safe monotone downward-only compaction with all `OP_CALL` bases pinned so `remap[r] <= r < b`.
        let mut mono_pinned = pinned_bits;
        for pc in 0..live {
            let (op, _, b, c, _) = decode_insn(scratch_code[base + pc]);
            if op == OP_CALL && c == 1 {
                set_bit(&mut mono_pinned, b as usize);
            }
        }
        let mut next_free = 0usize;
        compact_max_plus1 = fn_meta.param_count.max(1);
        any_remapped = false;
        for r in 0..256usize {
            if !is_bit(&used_bits, r) {
                remap[r] = r as u8;
            } else if is_bit(&mono_pinned, r) {
                remap[r] = r as u8;
                compact_max_plus1 = compact_max_plus1.max((r + 1) as u32);
            } else {
                while next_free < 256 && is_bit(&mono_pinned, next_free) {
                    next_free += 1;
                }
                let nr = if next_free < r { next_free } else { r };
                set_bit(&mut mono_pinned, nr);
                if nr == next_free {
                    next_free += 1;
                }
                remap[r] = nr as u8;
                if nr != r {
                    any_remapped = true;
                }
                compact_max_plus1 = compact_max_plus1.max((nr + 1) as u32);
            }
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
                | OP_STORE8 | OP_ADD_IMM | OP_FNEG | OP_FSQRT | OP_FABS | OP_FFLOOR | OP_FCEIL | OP_FROUND
                | OP_FTRUNC | OP_I64_TO_F64 | OP_U64_TO_F64 | OP_F64_TO_I64 | OP_F64_TO_U64 | OP_SHL_IMM
                | OP_SHR_IMM | OP_LSHR_IMM | OP_AND_MASK | OP_ROR_IMM | OP_CLZ | OP_CTZ | OP_BSWAP | OP_POPCNT
                | OP_UDIV_IMM | OP_UMOD_IMM => {
                    a = remap[a as usize];
                    b = remap[b as usize];
                }
                OP_BOUNDS_CHK => {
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
                OP_STORE_IDX8 => {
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
                    let lhs = remap[(u & 0xFF) as usize];
                    let rhs_raw = ((u >> 8) & 0xFF) as u8;
                    let fl = ((u >> 16) & 0xFF) as u8;
                    let rhs = if (fl & CMP_FLAG_IMM8) == 0 { remap[rhs_raw as usize] } else { rhs_raw };
                    a = remap[a as usize];
                    b = remap[b as usize];
                    c = remap[c as usize];
                    imm = (lhs as i32) | ((rhs as i32) << 8) | ((fl as i32) << 16);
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
