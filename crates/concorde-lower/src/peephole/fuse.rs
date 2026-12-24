//! Intra-BB instruction fusion & destination-copy coalescing passes (`fuse_ovf_jmp`, `coalesce_dest_copies`,
//! `fuse_icmp_jmp`, `fuse_ptridx_mem`).

use concorde_codegen::ir::Op;
use concorde_codegen::opcodes::*;

use super::classify::{
    cmp_imm_ok, ends_bb, eval_const_cmp, is_ovf_cand_op, is_scalar_ovf_op, is_slotless_op, load_store_off_ok,
    op_accesses, op_writes_single_scalar_d, reach, slot_mut, slot_of, tsz,
};
use super::{BB_VAL_ADDI, MAX_SLOT_TABLE, NOP, Scratch};

/// Verifies that the overflow target block starting at `start` diverges (`OP_TRAP`) within a few ops without reading
/// `dst`, so coalescing `OP_ADDOVF/SUBOVF(sub=2|3).d = dst` across `OP_BR_OVF` never clobbers a value live in the
/// overflow handler (e.g., user `overflowing_add` returning `a` on overflow stays untouched!).
fn block_traps_without_reading(ops: &[Op], start: usize, dst: u32) -> bool {
    let lim = (start + 8).min(ops.len());
    for op in &ops[start..lim] {
        if op.code == OP_NOP {
            continue;
        }
        if op.code == OP_TRAP {
            return true;
        }
        let (acc, n) = op_accesses(op);
        for a in &acc[..n] {
            if a.input && slot_of(op, a.field) == dst {
                return false;
            }
        }
        if matches!(
            op.code,
            OP_BR
                | OP_JMPNZ
                | OP_JMPZ
                | OP_JMP_EQ..=OP_JMP_SLE
                | OP_BR_OVF
                | OP_RET
                | OP_RETI
                | OP_TAILCALL
                | OP_TAILCALLIND
        ) {
            return false;
        }
    }
    false
}

/// Pass A0 (runs BEFORE Pass A alias scanning): fuses `OP_ADDOVF_{U,S}` / `OP_SUBOVF_{U,S}` (`TY_I32 | TY_I64`,
/// `sub = 0`, `d = pair_off`) + immediately following `OP_JMPNZ(a = pair_off + sz, b = panic_blk)` into scalar-dest
/// flag-setting `sub = 2` + hardware-`NZCV` `OP_BR_OVF` when `pair_off + sz` has zero other touches anywhere in the fn.
pub(super) fn fuse_ovf_jmp(sc: &mut Scratch, ops: &mut [Op], max_off: usize) -> bool {
    let len = ops.len();
    let mut stack_cands = [(0usize, 0u32); 8];
    let mut n_stack = 0usize;
    let mut spill_cands: Vec<(usize, u32)> = Vec::new();
    for i in 1..len.saturating_sub(1) {
        let op = ops[i];
        if !is_ovf_cand_op(&op) {
            continue;
        }
        let sz = tsz(op.ty);
        let ovf_slot = op.d.saturating_add(sz);
        if sc.is_target[i + 1]
            || (ovf_slot as usize) >= max_off
            || !op.d.is_multiple_of(sz)
            || op.d.saturating_add(sz) > reach(sz)
        {
            continue;
        }
        let next = ops[i + 1];
        if next.code != OP_JMPNZ || next.ty != TY_I8 || next.a != ovf_slot {
            continue;
        }
        if spill_cands.is_empty() && n_stack < stack_cands.len() {
            stack_cands[n_stack] = (i, ovf_slot);
            n_stack += 1;
        } else {
            if spill_cands.is_empty() {
                spill_cands.extend_from_slice(&stack_cands[..n_stack]);
            }
            spill_cands.push((i, ovf_slot));
        }
    }
    if n_stack == 0 && spill_cands.is_empty() {
        return false;
    }
    let cands: &[(usize, u32)] = if spill_cands.is_empty() { &stack_cands[..n_stack] } else { &spill_cands };
    let mut stack_cnt = [0u8; 8];
    let mut spill_cnt: Vec<u8> = Vec::new();
    let counts: &mut [u8] = if spill_cands.is_empty() {
        &mut stack_cnt[..n_stack]
    } else {
        spill_cnt.resize(cands.len(), 0);
        &mut spill_cnt
    };
    let mut min_s = u32::MAX;
    let mut max_s = 0u32;
    for &(_, s) in cands {
        min_s = min_s.min(s);
        max_s = max_s.max(s);
    }
    let bump_range = |lo: u32, hi: u32, add: u8, counts: &mut [u8]| {
        if hi <= min_s || lo > max_s {
            return;
        }
        for (ci, &(_, s)) in cands.iter().enumerate() {
            if s >= lo && s < hi {
                counts[ci] = counts[ci].saturating_add(add);
            }
        }
    };
    for op in ops.iter() {
        match op.code {
            OP_FRAMEADDR => {
                let lo = op.a;
                let hi = op.a.saturating_add(32);
                bump_range(lo, hi, 255, counts);
            }
            OP_COPYN => {
                let n = op.b.max(1);
                bump_range(op.d, op.d.saturating_add(n), 255, counts);
                bump_range(op.a, op.a.saturating_add(n), 255, counts);
            }
            _ => {}
        }
        let (acc, n) = op_accesses(op);
        for a in &acc[..n] {
            let lo = slot_of(op, a.field);
            let hi = lo.saturating_add(a.size as u32);
            bump_range(lo, hi, 1, counts);
        }
    }
    let mut fused_any = false;
    for (&(i, _), &cnt) in cands.iter().zip(counts.iter()) {
        if cnt != 2 {
            continue;
        }
        let op = ops[i];
        let next = ops[i + 1];
        ops[i].flags = (ops[i].flags & !7) | 2;
        let ovf_sub = match op.code {
            OP_ADDOVF_U => 0,
            OP_SUBOVF_U => 1,
            _ => 2,
        };
        ops[i + 1] = Op { code: OP_BR_OVF, ty: TY_I8, flags: ovf_sub, d: 0, a: 0, b: next.b };
        fused_any = true;
    }
    fused_any
}

#[inline]
fn next_non_nop(ops: &[Op], stop: &[bool], from: usize) -> Option<usize> {
    for j in from..ops.len() {
        if stop[j] {
            return None;
        }
        if ops[j].code != OP_NOP {
            return Some(j);
        }
    }
    None
}

/// Coalesces intra-BB `t = expr; dst = copy t` (and `t = OP_ADDOVF/SUBOVF(sub=2|3); OP_BR_OVF panic_blk; dst = copy t`
/// when `panic_blk` traps without reading `dst`) into `dst = expr; NOP`.
pub(super) fn coalesce_dest_copies(
    sc: &mut Scratch,
    ops: &mut [Op],
    block_first_ops: &[u32],
    fn_start: usize,
    max_off: usize,
) {
    let len = ops.len();
    for i in 1..len {
        if ops[i].code == OP_NOP || ends_bb(ops[i].code) || !op_writes_single_scalar_d(&ops[i]) {
            continue;
        }
        let d1 = ops[i].d;
        let d1_sz = sc.clean_size(d1, max_off);
        if d1_sz == 0 || sc.slots[d1 as usize].reads != 1 {
            continue;
        }
        let Some(j) = next_non_nop(ops, &sc.is_head, i + 1) else { continue };
        // Fallthrough copy after `OP_ADDOVF/SUBOVF(sub=2|3); OP_BR_OVF panic_blk; dst = copy t`.
        let copy_idx = if is_scalar_ovf_op(&ops[i]) && ops[j].code == OP_BR_OVF {
            let Some(m) = next_non_nop(ops, &sc.is_target, j + 1) else { continue };
            if ops[m].code != OP_COPY || ops[m].a != d1 || ops[m].d == d1 || sc.clean_size(ops[m].d, max_off) != d1_sz {
                continue;
            }
            let Some(pb_start) = sc
                .resolve_block_op(ops[j].b, block_first_ops)
                .filter(|&raw| (raw as usize) >= fn_start && (raw as usize) < fn_start + len)
                .map(|raw| raw as usize - fn_start)
            else {
                continue;
            };
            if !block_traps_without_reading(ops, pb_start, ops[m].d) {
                continue;
            }
            m
        } else {
            if ops[j].code != OP_COPY || ops[j].a != d1 || ops[j].d == d1 {
                continue;
            }
            j
        };
        let (acc, _) = op_accesses(&ops[i]);
        let d2 = ops[copy_idx].d;
        let acc_sz = acc[0].size as u32;
        if acc_sz != d1_sz as u32
            || acc_sz != tsz(ops[copy_idx].ty)
            || !d2.is_multiple_of(acc_sz)
            || d2.saturating_add(acc_sz) > acc[0].lim()
        {
            continue;
        }
        ops[i].d = d2;
        ops[copy_idx] = NOP;
        sc.slots[d1 as usize].reads = 0;
        sc.slots[d1 as usize].writes = sc.slots[d1 as usize].writes.saturating_sub(1);
        if ops[i].code == OP_COPY && ops[i].d == ops[i].a {
            ops[i] = NOP;
            let d2i = d2 as usize;
            if d2i < max_off {
                sc.slots[d2i].reads = sc.slots[d2i].reads.saturating_sub(1);
                sc.slots[d2i].writes = sc.slots[d2i].writes.saturating_sub(1);
            }
        }
    }
}

/// Fuses intra-BB `OP_ICMP_*` (clean single-read bool `d`, `sub = 0` or `sub = 1`) + `OP_JMPZ`/`OP_JMPNZ` into
/// `OP_JMP_EQ..=OP_JMP_SLE`, also folding swapped LHS constants (e.g. `10 <= x` + `JMPZ` -> `OP_JMP_ULT sub=1 #10`).
pub(super) fn fuse_icmp_jmp(sc: &mut Scratch, ops: &mut [Op], max_off: usize) {
    let len = ops.len();
    for i in 1..len {
        let (code, sub, d) = (ops[i].code, ops[i].flags & 7, ops[i].d);
        if !(OP_ICMP_EQ..=OP_ICMP_SLE).contains(&code)
            || !matches!(ops[i].ty, TY_I8..=TY_I64 | TY_PTR)
            || sub > 1
            || sc.clean_size(d, max_off) != 1
            || sc.slots[d as usize].reads != 1
        {
            continue;
        }
        let Some(j) = next_non_nop(ops, &sc.is_head, i + 1) else { continue };
        let jcode = ops[j].code;
        let (jmp_idx, zext_kill, jump_if_true, blk) = if matches!(jcode, OP_JMPNZ | OP_JMPZ) && ops[j].a == d {
            (j, None, jcode == OP_JMPNZ, ops[j].b)
        } else if jcode == OP_ZEXT
            && ops[j].ty == TY_I64
            && (ops[j].flags & 7) == TY_I8 as u16
            && ops[j].a == d
            && sc.clean_size(ops[j].d, max_off) == 8
            && sc.slots[ops[j].d as usize].reads == 1
        {
            // Fold `OP_ICMP_* -> OP_ZEXT(I8->I64) -> OP_JMP_EQ/NE sub=1 #0/#1` (niche 2-variant `Option` checks).
            let z = ops[j].d;
            let Some(k) = ((j + 1)..len).take_while(|&k| !sc.is_head[k]).find(|&k| {
                let kc = ops[k].code;
                kc != OP_NOP
                    && !(kc == OP_CONST && sc.clean_size(ops[k].d, max_off) != 0 && sc.slots[ops[k].d as usize].reads == 0)
            }) else {
                continue;
            };
            if !matches!(ops[k].code, OP_JMP_EQ | OP_JMP_NE)
                || (ops[k].flags & 7) != 1
                || ops[k].ty != TY_I64
                || ops[k].a != z
                || ops[k].b > 1
            {
                continue;
            }
            (k, Some((j, z)), (ops[k].code == OP_JMP_EQ) == (ops[k].b == 1), ops[k].d)
        } else {
            continue;
        };
        let cmp_ty = if ops[i].ty == TY_PTR { TY_I64 } else { ops[i].ty };
        let (a, b) = (ops[i].a, ops[i].b);
        let (fused_code, mut fused_flags, lhs, mut rhs) = if jump_if_true {
            (OP_JMP_EQ + (code - OP_ICMP_EQ), sub, a, b)
        } else if sub == 1 {
            match code {
                OP_ICMP_EQ => (OP_JMP_NE, 1, a, b),
                OP_ICMP_NE => (OP_JMP_EQ, 1, a, b),
                // `!(a <=u 0)` and `!(a <u 1)` are both `a != 0`.
                OP_ICMP_ULE if b == 0 => (OP_JMP_NE, 1, a, 0),
                OP_ICMP_ULT if b == 1 => (OP_JMP_NE, 1, a, 0),
                _ => continue,
            }
        } else {
            match code {
                OP_ICMP_EQ => (OP_JMP_NE, 0, a, b),
                OP_ICMP_NE => (OP_JMP_EQ, 0, a, b),
                OP_ICMP_ULT => (OP_JMP_ULE, 0, b, a),
                OP_ICMP_ULE => (OP_JMP_ULT, 0, b, a),
                OP_ICMP_SLT => (OP_JMP_SLE, 0, b, a),
                _ => (OP_JMP_SLT, 0, b, a),
            }
        };
        // If `OP_JMPZ` swapped a former LHS constant onto `rhs`, fold directly to `OP_JMP_* sub=1`.
        if fused_flags == 0
            && (rhs as usize) < max_off
            && sc.clean_size(rhs, max_off) == tsz(cmp_ty) as u8
            && sc.slots[rhs as usize].writes == 1
        {
            for k in (1..i).rev() {
                if sc.is_head[k + 1] {
                    break;
                }
                if ops[k].code == OP_CONST
                    && ops[k].d == rhs
                    && matches!(ops[k].ty, TY_I8..=TY_I64 | TY_PTR)
                    && tsz(ops[k].ty) == tsz(cmp_ty)
                {
                    let v = ops[k].a as u64 | ((ops[k].b as u64) << 32);
                    if cmp_imm_ok(fused_code, cmp_ty, v) {
                        sc.slots[rhs as usize].reads = sc.slots[rhs as usize].reads.saturating_sub(1);
                        fused_flags = 1;
                        rhs = v as u32;
                    }
                    break;
                }
            }
        }
        ops[i] = NOP;
        sc.slots[d as usize].reads = 0;
        sc.slots[d as usize].writes = sc.slots[d as usize].writes.saturating_sub(1);
        if let Some((zi, z)) = zext_kill {
            ops[zi] = NOP;
            sc.slots[z as usize].reads = 0;
            sc.slots[z as usize].writes = sc.slots[z as usize].writes.saturating_sub(1);
        }
        ops[jmp_idx] = Op { code: fused_code, ty: cmp_ty, flags: fused_flags, d: blk, a: lhs, b: rhs };
    }
}

/// Fuses intra-BB `t = OP_PTRIDX(TY_I64, sh, base, idx)` with a following single-use `OP_LOAD(ty, t, 0)` or
/// `OP_STORE(ty, d=t, a=val, b=0)` (clean single-read `t`, non-128 `ty`, `sh in 0..=4`) into `OP_LOAD_IDX` /
/// `OP_STORE_IDX` + `NOP` when neither `t`, `base`, nor `idx` is clobbered between them.
pub(super) fn fuse_ptridx_mem(sc: &mut Scratch, ops: &mut [Op], max_off: usize) {
    let len = ops.len();
    for i in 1..len {
        let op = ops[i];
        if op.code != OP_PTRIDX || op.ty != TY_I64 {
            continue;
        }
        let sh = op.flags & 7;
        if sh > 4 {
            continue;
        }
        let t = op.d;
        if sc.clean_size(t, max_off) != 8 || sc.slots[t as usize].reads != 1 {
            continue;
        }
        let base = op.a;
        let idx = op.b;
        if !base.is_multiple_of(8) || base + 8 > reach(8) || !idx.is_multiple_of(8) || idx + 8 > reach(8) {
            continue;
        }
        let both_clean = sc.clean_size(base, max_off) == 8 && sc.clean_size(idx, max_off) == 8;
        for j in (i + 1)..len {
            if sc.is_head[j] {
                break;
            }
            let next = ops[j];
            if next.code == OP_NOP {
                continue;
            }
            let fused = if (next.flags & 7) == 0
                && next.b == 0
                && matches!(next.ty, TY_I8 | TY_I16 | TY_I32 | TY_I64 | TY_F32 | TY_F64 | TY_PTR)
            {
                if next.code == OP_LOAD && next.a == t {
                    Some(Op { code: OP_LOAD_IDX, ty: next.ty, flags: sh, d: next.d, a: base, b: idx })
                } else if next.code == OP_STORE && next.d == t && next.a != t {
                    Some(Op { code: OP_STORE_IDX, ty: next.ty, flags: sh, d: base, a: next.a, b: idx })
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(fop) = fused {
                ops[j] = fop;
                ops[i] = NOP;
                sc.slots[t as usize].reads = 0;
                sc.slots[t as usize].writes = sc.slots[t as usize].writes.saturating_sub(1);
                break;
            }
            if ends_bb(next.code) {
                break;
            }
            let (acc, n) = op_accesses(&next);
            let mut hazard = false;
            for a in &acc[..n] {
                let s = slot_of(&next, a.field);
                if a.input {
                    if s == t {
                        hazard = true;
                        break;
                    }
                } else {
                    let s_end = s.saturating_add(a.size as u32);
                    if (s < t + 8 && s_end > t)
                        || (s < base + 8 && s_end > base)
                        || (s < idx + 8 && s_end > idx)
                    {
                        hazard = true;
                        break;
                    }
                }
            }
            if hazard {
                break;
            }
            if !both_clean
                && matches!(
                    next.code,
                    OP_STORE
                        | OP_STORE_IDX
                        | OP_MEMCPY
                        | OP_COPYN
                        | OP_ATOMIC_STORE
                        | OP_ATOMIC_XCHG
                        | OP_ATOMIC_CAS
                        | OP_FETCH_ADD..=OP_FETCH_NAND
                        | OP_VST
                        | OP_ZST
                        | OP_INSN
                        | OP_TLSADDR
                )
            {
                break;
            }
        }
    }
}


/// Pass B: Intra-BB copy propagation, `OP_ADDI` pointer-offset folding into `OP_LOAD`/`OP_STORE`, and `OP_CONST` ->
/// immediate arithmetic, pow2 strength reduction, and constant-branch folding. Returns `true` if any op changed.
/// `step_ty`: the type of the `OP_ADDI` that replaces an `OP_PTRIDX`, `TY_PTR` if `concorde-opt` reads it.
pub(super) fn pass_b_copy_const_fold(
    sc: &mut Scratch,
    ops: &mut [Op],
    max_off: usize,
    has_copy: &mut bool,
    step_ty: u8,
) -> bool {
    let len = ops.len();
    let mut pass_b_changed = false;
    sc.begin_bb();
    let mut dead_tail = false;
    for i in 1..len {
        if sc.is_target[i] {
            dead_tail = false;
        }
        if sc.is_head[i] {
            sc.begin_bb();
        }
        let bb_ep = sc.bb_epoch;
        let op = &mut ops[i];
        if op.code == OP_NOP {
            continue;
        }
        if dead_tail {
            if !matches!(op.code, OP_CALL | OP_CALLIND | OP_CALLEXT) {
                *op = NOP;
                pass_b_changed = true;
            }
            continue;
        }
        if is_slotless_op(op.code) {
            continue;
        }
        // Rewrite read operands through `copy_src`.
        let (acc, n) = op_accesses(op);
        if !sc.copy_active.is_empty() {
            for a in &acc[..n] {
                if a.input {
                    let s = slot_of(op, a.field) as usize;
                    if s < max_off && sc.bb[s].copy_ep == bb_ep {
                        let csz = sc.slots[s].sz as u32;
                        let asz = a.size as u32;
                        let src = sc.bb[s].copy_src as u32;
                        if csz == asz && src.is_multiple_of(asz) && src + asz <= a.lim() {
                            *slot_mut(op, a.field) = src;
                            pass_b_changed = true;
                        }
                    }
                }
            }
        }
        // Self-copy collapses immediately to `OP_NOP`.
        if op.code == OP_COPY && op.d == op.a {
            *op = NOP;
            pass_b_changed = true;
            continue;
        }
        // Fold intra-BB `p1 = OP_ADDI(base, off1)` directly into `OP_LOAD [p1 + off2]` / `OP_STORE [p1 + off2]`.
        if matches!(op.code, OP_LOAD | OP_STORE) && !sc.addi_active.is_empty() {
            let pf = if op.code == OP_LOAD { 1 } else { 0 };
            let pi = slot_of(op, pf) as usize;
            if pi < max_off
                && let Some(aidx) = sc.bb[pi].addi_idx(bb_ep)
            {
                let (base_u16, aoff) = sc.addi_vals[aidx];
                let base = base_u16 as u32;
                let new_off = (op.b as u64).saturating_add(aoff as u64);
                if base.is_multiple_of(8) && base + 8 <= reach(8) && load_store_off_ok(op.ty, new_off) {
                    *slot_mut(op, pf) = base;
                    op.b = new_off as u32;
                    pass_b_changed = true;
                }
            }
        }
        // Fold `OP_CONST`, algebraic identities, unary/binary constant evaluation, chained `OP_ADDI`, and constant-index
        // `OP_PTRIDX` (`TY_I8..=TY_I64 | TY_PTR`).
        let (orig_code, orig_flags, orig_a, orig_b) = (op.code, op.flags, op.a, op.b);
        if matches!(op.ty, TY_I8..=TY_I64 | TY_PTR) {
            let sz = tsz(op.ty) as u8;
            let bits = (sz as u32) * 8;
            let mask = if sz >= 8 { u64::MAX } else { (1u64 << bits) - 1 };
            let get_const = |s: u32| -> Option<u64> {
                let si = s as usize;
                (si < max_off && sc.slots[si].sz == sz)
                    .then(|| sc.bb[si].const_idx(bb_ep))
                    .flatten()
                    .map(|idx| sc.const_vals[idx])
            };
            let copy_or_nop = |d: u32, a: u32, ty: u8| {
                if d == a { NOP } else { Op { code: OP_COPY, ty, flags: 0, d, a, b: 0 } }
            };
            let make_const = |d: u32, ty: u8, v: u64, m: u64| {
                let mv = v & m;
                Op { code: OP_CONST, ty, flags: 0, d, a: mv as u32, b: (mv >> 32) as u32 }
            };
            let sext_val = |v: u64, b: u32| -> i64 {
                let sh = 64 - b;
                ((v << sh) as i64) >> sh
            };
            match op.code {
                OP_ADD if op.ty != TY_PTR => {
                    match (get_const(op.a), get_const(op.b)) {
                        (Some(va), Some(vb)) => *op = make_const(op.d, op.ty, va.wrapping_add(vb), mask),
                        (None, Some(v)) if (v & mask) == 0 => *op = copy_or_nop(op.d, op.a, op.ty),
                        (Some(v), None) if (v & mask) == 0 => *op = copy_or_nop(op.d, op.b, op.ty),
                        (None, Some(v)) if v <= u32::MAX as u64 => {
                            *op = Op { code: OP_ADDI, ty: op.ty, flags: 0, d: op.d, a: op.a, b: v as u32 };
                        }
                        (Some(v), None) if v <= u32::MAX as u64 => {
                            *op = Op { code: OP_ADDI, ty: op.ty, flags: 0, d: op.d, a: op.b, b: v as u32 };
                        }
                        _ => {}
                    }
                }
                OP_SUB if op.ty != TY_PTR => {
                    if op.a == op.b {
                        *op = make_const(op.d, op.ty, 0, mask);
                    } else {
                        match (get_const(op.a), get_const(op.b)) {
                            (Some(va), Some(vb)) => *op = make_const(op.d, op.ty, va.wrapping_sub(vb), mask),
                            (None, Some(v)) if (v & mask) == 0 => *op = copy_or_nop(op.d, op.a, op.ty),
                            (None, Some(v)) if v <= u32::MAX as u64 => {
                                *op = Op { code: OP_SUBI, ty: op.ty, flags: 0, d: op.d, a: op.a, b: v as u32 };
                            }
                            _ => {}
                        }
                    }
                }
                OP_AND | OP_OR | OP_XOR if op.ty != TY_PTR => {
                    if op.a == op.b {
                        *op = if op.code == OP_XOR {
                            make_const(op.d, op.ty, 0, mask)
                        } else {
                            copy_or_nop(op.d, op.a, op.ty)
                        };
                    } else {
                        let lim = if op.ty == TY_I8 { 256u64 } else { 65536u64 };
                        let imm_code = match op.code {
                            OP_AND => OP_ANDI,
                            OP_OR => OP_ORI,
                            _ => OP_XORI,
                        };
                        match (get_const(op.a), get_const(op.b)) {
                            (Some(va), Some(vb)) => {
                                let res = match op.code {
                                    OP_AND => va & vb,
                                    OP_OR => va | vb,
                                    _ => va ^ vb,
                                };
                                *op = make_const(op.d, op.ty, res, mask);
                            }
                            (ca, cb) => {
                                let one = cb
                                    .map(|x| (x & mask, op.a))
                                    .or_else(|| ca.map(|x| (x & mask, op.b)));
                                if let Some((v, other)) = one {
                                    if op.code == OP_AND && v == 0 {
                                        *op = make_const(op.d, op.ty, 0, mask);
                                    } else if (op.code == OP_AND && v == mask)
                                        || (matches!(op.code, OP_OR | OP_XOR) && v == 0)
                                    {
                                        *op = copy_or_nop(op.d, other, op.ty);
                                    } else if op.code == OP_OR && v == mask {
                                        *op = make_const(op.d, op.ty, mask, mask);
                                    } else if v < lim {
                                        *op = Op { code: imm_code, ty: op.ty, flags: 0, d: op.d, a: other, b: v as u32 };
                                    }
                                }
                            }
                        }
                    }
                }
                OP_SHL | OP_LSHR | OP_ASHR if op.ty != TY_PTR => {
                    if let Some(vb) = get_const(op.b).map(|x| x & mask).filter(|&v| v < bits as u64) {
                        if let Some(va) = get_const(op.a) {
                            let res = match op.code {
                                OP_SHL => va << vb,
                                OP_LSHR => (va & mask) >> vb,
                                _ => (sext_val(va, bits) >> vb) as u64,
                            };
                            *op = make_const(op.d, op.ty, res, mask);
                        } else if vb == 0 {
                            *op = copy_or_nop(op.d, op.a, op.ty);
                        } else {
                            let code = match op.code {
                                OP_SHL => OP_SHLI,
                                OP_LSHR => OP_LSHRI,
                                _ => OP_ASHRI,
                            };
                            *op = Op { code, ty: op.ty, flags: 0, d: op.d, a: op.a, b: vb as u32 };
                        }
                    }
                }
                OP_UDIV if op.ty != TY_PTR => {
                    if let Some(vb) = get_const(op.b).map(|x| x & mask).filter(|&v| v > 0) {
                        if let Some(va) = get_const(op.a) {
                            *op = make_const(op.d, op.ty, (va & mask) / vb, mask);
                        } else if vb.is_power_of_two() {
                            *op = if vb == 1 {
                                copy_or_nop(op.d, op.a, op.ty)
                            } else {
                                Op { code: OP_LSHRI, ty: op.ty, flags: 0, d: op.d, a: op.a, b: vb.trailing_zeros() }
                            };
                        }
                    }
                }
                OP_UREM if op.ty != TY_PTR => {
                    if let Some(vb) = get_const(op.b).map(|x| x & mask).filter(|&v| v > 0) {
                        if let Some(va) = get_const(op.a) {
                            *op = make_const(op.d, op.ty, (va & mask) % vb, mask);
                        } else if vb.is_power_of_two() {
                            if vb == 1 {
                                *op = make_const(op.d, op.ty, 0, mask);
                            } else if vb - 1 < 65536 {
                                *op = Op { code: OP_ANDI, ty: op.ty, flags: 0, d: op.d, a: op.a, b: (vb - 1) as u32 };
                            }
                        }
                    }
                }
                OP_MUL if op.ty != TY_PTR => {
                    if let (Some(va), Some(vb)) = (get_const(op.a), get_const(op.b)) {
                        *op = make_const(op.d, op.ty, va.wrapping_mul(vb), mask);
                    } else {
                        let pow2 = get_const(op.b)
                            .map(|x| (x & mask, op.a))
                            .filter(|&(v, _)| v == 0 || v.is_power_of_two())
                            .or_else(|| {
                                get_const(op.a).map(|x| (x & mask, op.b)).filter(|&(v, _)| v == 0 || v.is_power_of_two())
                            });
                        if let Some((v, other)) = pow2 {
                            *op = match v {
                                0 => make_const(op.d, op.ty, 0, mask),
                                1 => copy_or_nop(op.d, other, op.ty),
                                _ => Op { code: OP_SHLI, ty: op.ty, flags: 0, d: op.d, a: other, b: v.trailing_zeros() },
                            };
                        }
                    }
                }
                OP_ADDI => {
                    if op.b == 0 {
                        *op = copy_or_nop(op.d, op.a, op.ty);
                    } else if let Some(va) = get_const(op.a) {
                        *op = make_const(op.d, op.ty, va.wrapping_add(op.b as u64), mask);
                    } else if matches!(op.ty, TY_I64 | TY_PTR)
                        && !sc.addi_active.is_empty()
                        && (op.a as usize) < max_off
                        && let Some(aidx) = sc.bb[op.a as usize].addi_idx(bb_ep)
                    {
                        let (base_u16, off1) = sc.addi_vals[aidx];
                        let base = base_u16 as u32;
                        if let Some(sum) = off1.checked_add(op.b)
                            && base.is_multiple_of(8)
                            && base + 8 <= reach(8)
                        {
                            *op = Op { code: OP_ADDI, ty: op.ty, flags: 0, d: op.d, a: base, b: sum };
                        }
                    }
                }
                OP_SUBI => {
                    if op.b == 0 {
                        *op = copy_or_nop(op.d, op.a, op.ty);
                    } else if let Some(va) = get_const(op.a) {
                        *op = make_const(op.d, op.ty, va.wrapping_sub(op.b as u64), mask);
                    } else if matches!(op.ty, TY_I64 | TY_PTR)
                        && !sc.addi_active.is_empty()
                        && (op.a as usize) < max_off
                        && let Some(aidx) = sc.bb[op.a as usize].addi_idx(bb_ep)
                    {
                        let (base_u16, off1) = sc.addi_vals[aidx];
                        let base = base_u16 as u32;
                        if base.is_multiple_of(8) && base + 8 <= reach(8) {
                            *op = if off1 == op.b {
                                copy_or_nop(op.d, base, op.ty)
                            } else if off1 > op.b {
                                Op { code: OP_ADDI, ty: op.ty, flags: 0, d: op.d, a: base, b: off1 - op.b }
                            } else {
                                Op { code: OP_SUBI, ty: op.ty, flags: 0, d: op.d, a: base, b: op.b - off1 }
                            };
                        }
                    }
                }
                OP_ANDI if op.ty != TY_PTR => {
                    let imm = (op.b as u64) & mask;
                    if imm == 0 {
                        *op = make_const(op.d, op.ty, 0, mask);
                    } else if imm == mask {
                        *op = copy_or_nop(op.d, op.a, op.ty);
                    } else if let Some(va) = get_const(op.a) {
                        *op = make_const(op.d, op.ty, va & imm, mask);
                    }
                }
                OP_ORI if op.ty != TY_PTR => {
                    let imm = (op.b as u64) & mask;
                    if imm == 0 {
                        *op = copy_or_nop(op.d, op.a, op.ty);
                    } else if imm == mask {
                        *op = make_const(op.d, op.ty, mask, mask);
                    } else if let Some(va) = get_const(op.a) {
                        *op = make_const(op.d, op.ty, va | imm, mask);
                    }
                }
                OP_XORI if op.ty != TY_PTR => {
                    let imm = (op.b as u64) & mask;
                    if imm == 0 {
                        *op = copy_or_nop(op.d, op.a, op.ty);
                    } else if let Some(va) = get_const(op.a) {
                        *op = make_const(op.d, op.ty, va ^ imm, mask);
                    }
                }
                OP_SHLI | OP_LSHRI | OP_ASHRI if op.ty != TY_PTR => {
                    if op.b == 0 {
                        *op = copy_or_nop(op.d, op.a, op.ty);
                    } else if op.b < bits
                        && let Some(va) = get_const(op.a)
                    {
                        let res = match op.code {
                            OP_SHLI => va << op.b,
                            OP_LSHRI => (va & mask) >> op.b,
                            _ => (sext_val(va, bits) >> op.b) as u64,
                        };
                        *op = make_const(op.d, op.ty, res, mask);
                    }
                }
                OP_NEG | OP_NOT if op.ty != TY_PTR => {
                    if let Some(va) = get_const(op.a) {
                        let res = if op.code == OP_NEG { 0u64.wrapping_sub(va) } else { !va };
                        *op = make_const(op.d, op.ty, res, mask);
                    }
                }
                OP_ZEXT | OP_SEXT => {
                    let src_ty = (op.flags & 7) as u8;
                    if matches!(src_ty, TY_I8..=TY_I64) {
                        let src_sz = tsz(src_ty) as u8;
                        let ai = op.a as usize;
                        if src_sz <= sz
                            && ai < max_off
                            && sc.slots[ai].sz == src_sz
                            && let Some(cidx) = sc.bb[ai].const_idx(bb_ep)
                        {
                            let va = sc.const_vals[cidx];
                            let src_bits = (src_sz as u32) * 8;
                            let src_mask = if src_bits >= 64 { u64::MAX } else { (1u64 << src_bits) - 1 };
                            let res = if op.code == OP_ZEXT { va & src_mask } else { sext_val(va, src_bits) as u64 };
                            *op = make_const(op.d, op.ty, res, mask);
                        }
                    }
                }
                OP_TRUNC => {
                    if let Some(va) = get_const(op.a) {
                        *op = make_const(op.d, op.ty, va, mask);
                    }
                }
                OP_PTRIDX if op.ty == TY_I64 && (op.flags & 7) < 5 => {
                    if let Some(vb) = get_const(op.b)
                        && let Some(byte_off) = vb.checked_shl((op.flags & 7) as u32)
                    {
                        if let Some(va) = get_const(op.a) {
                            *op = make_const(op.d, TY_I64, va.wrapping_add(byte_off), u64::MAX);
                        } else if byte_off == 0 {
                            *op = copy_or_nop(op.d, op.a, TY_I64);
                        } else if byte_off <= u32::MAX as u64 {
                            let bo = byte_off as u32;
                            if !sc.addi_active.is_empty()
                                && (op.a as usize) < max_off
                                && let Some(aidx) = sc.bb[op.a as usize].addi_idx(bb_ep)
                                && let (base_u16, off1) = sc.addi_vals[aidx]
                                && let base = base_u16 as u32
                                && let Some(sum) = off1.checked_add(bo)
                                && base.is_multiple_of(8)
                                && base + 8 <= reach(8)
                            {
                                *op = Op { code: OP_ADDI, ty: step_ty, flags: 0, d: op.d, a: base, b: sum };
                            } else {
                                *op = Op { code: OP_ADDI, ty: step_ty, flags: 0, d: op.d, a: op.a, b: bo };
                            }
                        }
                    }
                }
                OP_ICMP_EQ..=OP_ICMP_SLE | OP_JMP_EQ..=OP_JMP_SLE if matches!(op.flags & 7, 0 | 1) => {
                    let (is_imm, is_jmp) = ((op.flags & 7) == 1, op.code >= OP_JMP_EQ);
                    let kind = if is_jmp { op.code - OP_JMP_EQ } else { op.code - OP_ICMP_EQ };
                    let (va, vb) = (get_const(op.a), if is_imm { Some(op.b as u64) } else { get_const(op.b) });
                    if !is_imm && op.a == op.b {
                        let res = matches!(kind, 0 | 3 | 5); // EQ, ULE, SLE
                        if !is_jmp {
                            *op = Op { code: OP_CONST, ty: TY_I8, flags: 0, d: op.d, a: res as u32, b: 0 };
                        } else if res {
                            *op = Op { code: OP_BR, ty: TY_I8, flags: 0, d: 0, a: op.d, b: 0 };
                            dead_tail = true;
                        } else {
                            *op = NOP;
                            if i + 1 < len && !sc.is_target[i + 1] {
                                sc.is_head[i + 1] = false;
                            }
                        }
                    } else if let (Some(va), Some(vb)) = (va, vb) {
                        let res = eval_const_cmp(kind, op.ty, va, vb, is_imm);
                        if !is_jmp {
                            *op = Op { code: OP_CONST, ty: TY_I8, flags: 0, d: op.d, a: res as u32, b: 0 };
                        } else if res {
                            *op = Op { code: OP_BR, ty: TY_I8, flags: 0, d: 0, a: op.d, b: 0 };
                            dead_tail = true;
                        } else {
                            *op = NOP;
                            if i + 1 < len && !sc.is_target[i + 1] {
                                sc.is_head[i + 1] = false;
                            }
                        }
                    } else if let Some(v) = vb.map(|x| if is_imm { x } else { x & mask }) {
                        // Unsigned boundary identities (`x <u 0` -> false, `x <=u 0` / `x <u 1` -> `x == 0`) enable
                        // `fuse_icmp_jmp` to fuse inverted `OP_JMPZ` branches (`!(x <=u 0)` -> `OP_JMP_NE #0`).
                        if v == 0 && matches!(op.code, OP_ICMP_ULT | OP_JMP_ULT) {
                            if !is_jmp {
                                *op = Op { code: OP_CONST, ty: TY_I8, flags: 0, d: op.d, a: 0, b: 0 };
                            } else {
                                *op = NOP;
                                if i + 1 < len && !sc.is_target[i + 1] {
                                    sc.is_head[i + 1] = false;
                                }
                            }
                        } else if (v == 0 && matches!(op.code, OP_ICMP_ULE | OP_JMP_ULE))
                            || (v == 1 && matches!(op.code, OP_ICMP_ULT | OP_JMP_ULT))
                        {
                            op.code = if is_jmp { OP_JMP_EQ } else { OP_ICMP_EQ };
                            op.flags = (op.flags & !7) | 1;
                            op.b = 0;
                        } else if !is_imm && cmp_imm_ok(op.code, op.ty, v) {
                            op.flags = (op.flags & !7) | 1;
                            op.b = v as u32;
                        }
                    } else if !is_imm
                        && let Some(v) = va.map(|x| x & mask)
                    {
                        if matches!(op.code, OP_ICMP_EQ | OP_ICMP_NE | OP_JMP_EQ | OP_JMP_NE)
                            && cmp_imm_ok(op.code, op.ty, v)
                        {
                            op.a = op.b;
                            op.b = v as u32;
                            op.flags = (op.flags & !7) | 1;
                        } else if v == 0 && matches!(op.code, OP_ICMP_ULT | OP_JMP_ULT) {
                            // `0 <u x` (Rust `x > 0`) === `x != 0`: unlocks `OP_JMP_EQ #0` fusion on `if x > 0`!
                            op.code = if is_jmp { OP_JMP_NE } else { OP_ICMP_NE };
                            op.a = op.b;
                            op.b = 0;
                            op.flags = (op.flags & !7) | 1;
                        } else if v == 0 && matches!(op.code, OP_ICMP_ULE | OP_JMP_ULE) {
                            // `0 <=u x` is unconditionally true.
                            if !is_jmp {
                                *op = Op { code: OP_CONST, ty: TY_I8, flags: 0, d: op.d, a: 1, b: 0 };
                            } else {
                                *op = Op { code: OP_BR, ty: TY_I8, flags: 0, d: 0, a: op.d, b: 0 };
                                dead_tail = true;
                            }
                        }
                    }
                }
                OP_JMPZ | OP_JMPNZ if op.ty == TY_I8 => {
                    if let Some(va) = get_const(op.a) {
                        if (op.code == OP_JMPZ) == ((va & 0xff) == 0) {
                            *op = Op { code: OP_BR, ty: TY_I8, flags: 0, d: 0, a: op.b, b: 0 };
                            dead_tail = true;
                        } else {
                            *op = NOP;
                            if i + 1 < len && !sc.is_target[i + 1] {
                                sc.is_head[i + 1] = false;
                            }
                        }
                    }
                }
                OP_ADDOVF_U | OP_ADDOVF_S | OP_SUBOVF_U | OP_SUBOVF_S
                    if (op.flags & 7) == 2 && matches!(op.ty, TY_I32 | TY_I64) =>
                {
                    if let Some(v) = get_const(op.b).filter(|&v| v < 4096) {
                        op.flags = (op.flags & !7) | 3;
                        op.b = v as u32;
                    } else if matches!(op.code, OP_ADDOVF_U | OP_ADDOVF_S)
                        && let Some(v) = get_const(op.a).filter(|&v| v < 4096)
                    {
                        op.a = op.b;
                        op.b = v as u32;
                        op.flags = (op.flags & !7) | 3;
                    }
                }
                _ => {}
            }
        }
        // Invalidate overwritten slots (reuse `acc` when Pass B did not rewrite `op.code`/`op.flags`).
        let (acc2, n2) = if op.code == orig_code && op.flags == orig_flags {
            if op.a != orig_a || op.b != orig_b {
                pass_b_changed = true;
            }
            (acc, n)
        } else {
            pass_b_changed = true;
            if op.code == OP_COPY {
                *has_copy = true;
            }
            op_accesses(op)
        };
        for a in &acc2[..n2] {
            if !a.input {
                let w = slot_of(op, a.field);
                let wi = w as usize;
                if wi < max_off {
                    let b = &mut sc.bb[wi];
                    b.copy_ep = 0;
                    b.val_ep = 0;
                }
                if !sc.copy_active.is_empty() {
                    let w16 = w as u16;
                    sc.copy_active.retain(|&k| {
                        let ki = k as usize;
                        let b = &mut sc.bb[ki];
                        if b.copy_ep != bb_ep {
                            false
                        } else if b.copy_src == w16 && w < MAX_SLOT_TABLE as u32 {
                            b.copy_ep = 0;
                            false
                        } else {
                            true
                        }
                    });
                }
                if !sc.addi_active.is_empty() {
                    let w16 = w as u16;
                    sc.addi_active.retain(|&k| {
                        let ki = k as usize;
                        let b = &mut sc.bb[ki];
                        match b.addi_idx(bb_ep) {
                            None => false,
                            Some(aidx) if sc.addi_vals[aidx].0 == w16 && w < MAX_SLOT_TABLE as u32 => {
                                b.val_ep = 0;
                                false
                            }
                            Some(_) => true,
                        }
                    });
                }
            }
        }
        // Record new intra-BB copy / constant / pointer-offset facts on clean scalar slots.
        if op.code == OP_COPY && op.d != op.a {
            let dsz = sc.clean_size(op.d, max_off);
            if dsz != 0 && sc.clean_size(op.a, max_off) == dsz {
                let di = op.d as usize;
                let ai = op.a as usize;
                let a_bb = sc.bb[ai];
                let d_bb = &mut sc.bb[di];
                if d_bb.copy_ep != bb_ep {
                    sc.copy_active.push(op.d as u16);
                }
                d_bb.copy_ep = bb_ep;
                d_bb.copy_src = op.a as u16;
                if let Some(cidx) = a_bb.const_idx(bb_ep) {
                    d_bb.val_ep = bb_ep;
                    d_bb.val_tag_idx = cidx as u16;
                } else if dsz == 8
                    && let Some(aidx) = a_bb.addi_idx(bb_ep)
                {
                    if d_bb.addi_idx(bb_ep).is_none() {
                        sc.addi_active.push(op.d as u16);
                    }
                    d_bb.val_ep = bb_ep;
                    d_bb.val_tag_idx = BB_VAL_ADDI | (aidx as u16);
                }
            }
        } else if op.code == OP_CONST && matches!(op.ty, TY_I8..=TY_I64 | TY_PTR) {
            let dsz = sc.clean_size(op.d, max_off);
            if dsz != 0 && dsz == tsz(op.ty) as u8 && sc.const_vals.len() < BB_VAL_ADDI as usize {
                let di = op.d as usize;
                let idx = sc.const_vals.len() as u16;
                sc.const_vals.push(op.a as u64 | ((op.b as u64) << 32));
                sc.bb[di].val_ep = bb_ep;
                sc.bb[di].val_tag_idx = idx;
            }
        } else if op.code == OP_ADDI && matches!(op.ty, TY_I64 | TY_PTR) && op.d != op.a {
            if sc.clean_size(op.d, max_off) == 8
                && sc.clean_size(op.a, max_off) == 8
                && sc.addi_vals.len() < BB_VAL_ADDI as usize
            {
                let di = op.d as usize;
                let ai = op.a as usize;
                let (base, off) = if let Some(aidx) = sc.bb[ai].addi_idx(bb_ep) {
                    let (ab, ao) = sc.addi_vals[aidx];
                    match ao.checked_add(op.b) {
                        Some(sum) => (ab, sum),
                        None => (op.a as u16, op.b),
                    }
                } else {
                    (op.a as u16, op.b)
                };
                if base as u32 != op.d {
                    if sc.bb[di].addi_idx(bb_ep).is_none() {
                        sc.addi_active.push(op.d as u16);
                    }
                    let idx = sc.addi_vals.len() as u16;
                    sc.addi_vals.push((base, off));
                    sc.bb[di].val_ep = bb_ep;
                    sc.bb[di].val_tag_idx = BB_VAL_ADDI | idx;
                }
            }
        }
    }
    pass_b_changed
}
