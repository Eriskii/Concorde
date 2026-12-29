//! Per-function Passes A–G driver (`optimize_ops_inner`), whole-function callee-saved pinning (Pass D2),
//! intra-BB 4-register caching (Pass F), and frameless leaf promotion (Pass G).

use concorde_codegen::ir::Op;
use concorde_codegen::opcodes::*;

use super::classify::{
    aligned_and_in_reach, classify_slots_fused, count_slot_reads, ends_bb, exact_can_forward, exact_can_forward_x9,
    exact_can_skip_store, exact_forward_b_mov, gpr_cons_a_kind, gpr_cons_b_kind, gpr_fill_d_kind, gpr_fwd_prod_kind,
    int_kind_1_4, is_ovf_cand_op, is_pure_scalar_def, is_slotless_op, mark_block_targets, narrow_bitwise_direct_ok,
    op_accesses, op_writes_single_scalar_d, slot_of, store_idx_cons_fd_ok, sz_to_kind,
};
use super::compact::{compact_clean_scalar_slots, trim_unused_out_args};
use super::fuse::{coalesce_dest_copies, fuse_icmp_jmp, fuse_ovf_jmp, fuse_ptridx_mem, pass_b_copy_const_fold};
use super::{
    BbDefInfo, BbUseSlot, MAX_SLOT_TABLE, NOP, NORMAL_MAX_OPS, PIN_TAGS, PinSlot, SCRATCH_TAGS, Scratch, is_scratch_tag,
};

#[inline]
fn branch_target_block(op: &Op) -> Option<u32> {
    match op.code {
        OP_BR => Some(op.a),
        OP_JMPNZ | OP_JMPZ | OP_BR_OVF => Some(op.b),
        OP_JMP_EQ..=OP_JMP_SLE => Some(op.d),
        _ => None,
    }
}

/// Computes O(L) back-edge loop nesting depths (`0..=3`) into `sc.loop_depth[..new_len]` when `mid_opt` did not
/// supply loop depths (e.g. `-O0` / `DEFAULT`). Returns `true` iff at least one backward branch exists.
fn compute_backedge_loop_depth(
    sc: &mut Scratch,
    ops: &[Op],
    block_first_ops: &[u32],
    fn_start: usize,
    new_len: usize,
) -> bool {
    let mut any_back = false;
    for (idx, op) in ops.iter().enumerate().take(new_len).skip(1) {
        if let Some(bid) = branch_target_block(op)
            && let Some(raw) = sc.resolve_block_op(bid, block_first_ops)
        {
            let raw = raw as usize;
            if raw > fn_start && raw <= fn_start + idx {
                let t = raw - fn_start;
                if !any_back {
                    sc.loop_diff.clear();
                    sc.loop_diff.resize(new_len + 1, 0);
                    any_back = true;
                }
                sc.loop_diff[t] = sc.loop_diff[t].saturating_add(1);
                sc.loop_diff[idx + 1] = sc.loop_diff[idx + 1].saturating_sub(1);
            }
        }
    }
    if !any_back {
        return false;
    }
    sc.loop_depth.clear();
    sc.loop_depth.resize(new_len, 0);
    let mut depth = 0i16;
    for i in 1..new_len {
        depth = depth.saturating_add(sc.loop_diff[i]);
        sc.loop_depth[i] = depth.clamp(0, 3) as u8;
    }
    true
}

/// Pass D2: Whole-function callee-saved `x19..x26` (`k in PIN_TAGS`) scalar slot pinning for multi-BB / call-crossing
/// functions. Allocates the minimal callee-saved pair tier (`1..=2` -> 1 pair `+16B`, `3..=4` -> 2 pairs `+32B`,
/// `5..=6` -> 3 pairs `+48B`, `7..=8` -> 4 pairs `+64B`). Sets `FLAG_REG_ONLY_D` whenever 100% of reads are cached
/// (and never read-before-write in BB0), eliminating dead write-through `[sp, #...]` stores across all BBs.
#[allow(clippy::too_many_arguments)]
pub(super) fn pin_callee_saved_slots(
    sc: &mut Scratch,
    ops: &mut [Op],
    block_first_ops: &[u32],
    fn_start: usize,
    new_len: usize,
    max_off: usize,
    unlimited: bool,
    after_b_finish: bool,
    is_x86: bool,
    loop_depth: Option<&[u8]>,
) {
    if !after_b_finish || (!unlimited && new_len > NORMAL_MAX_OPS) || new_len < 4 {
        return;
    }
    let old_a = ops[0].a;
    if ops[0].code != OP_PROLOGUE
        || ops[0].ty != TY_I64
        || (ops[0].flags & 7) != 0
        || (old_a & 15) != 0
        || old_a >= 16384 - 64
        || (old_a as usize) < max_off
    {
        return;
    }
    let has_sc_depth =
        loop_depth.is_none() && compute_backedge_loop_depth(sc, ops, block_first_ops, fn_start, new_len);
    if sc.pin.len() < max_off {
        let cap = max_off.next_multiple_of(1024).min(16384);
        sc.pin.resize(cap, PinSlot::default());
    }
    let ep = sc.epoch;
    for &s_u32 in &sc.clean_heads {
        let s = s_u32 as usize;
        if s < max_off {
            let p = &mut sc.pin[s];
            p.cached = 0;
            p.seg = 0;
            p.bb0 = 0;
            p.max_depth = 0;
        }
    }
    // Single fused pass over `ops[1..new_len]`: checks eligibility (`worth_frame` / no tailcalls / valid ret),
    // tracks `in_bb0` (exact entry dominator prefix `1..bb0_end`), and gathers `pin.{seg, cached, bad, bb0}`.
    let mut has_multi_bb = false;
    let mut worth_frame = false;
    let mut in_bb0 = true;
    let mut seg_id = 1u16;
    for (idx, op) in ops.iter().enumerate().take(new_len).skip(1) {
        if idx > 1 && sc.is_head[idx] {
            has_multi_bb = true;
            worth_frame = true;
            seg_id = seg_id.saturating_add(1).min(u16::MAX - 1);
            if sc.is_target[idx] {
                in_bb0 = false;
            }
        }
        match op.code {
            OP_TAILCALL | OP_TAILCALLIND | OP_INSN | OP_RAW_A64 => return,
            OP_RET if (op.flags & 7) != 0 || op.ty != TY_I8 => return,
            OP_RETI
                if (op.flags & 7) != 0
                    || !matches!(op.ty, TY_I8 | TY_I16 | TY_I32 | TY_I64 | TY_PTR | TY_I128) =>
            {
                return;
            }
            OP_CALL | OP_CALLIND | OP_CALLEXT | OP_TLSADDR | OP_FRAMEADDR | OP_COPYN | OP_MEMCPY | OP_PARAMSTK
            | OP_ARGSTK => {
                worth_frame = true;
            }
            _ => {}
        }
        if !matches!(op.code, OP_NOP | OP_BR | OP_RET | OP_TRAP | OP_CALL | OP_CALLEXT) {
            let (acc, n) = op_accesses(op);
            for a in &acc[..n] {
                let s = slot_of(op, a.field);
                let si = s as usize;
                if si >= max_off {
                    continue;
                }
                let sz = sc.clean_size(s, max_off);
                if sz == 0 {
                    continue;
                }
                let p = &mut sc.pin[si];
                let d = if let Some(ld) = loop_depth {
                    ld.get(idx).copied().unwrap_or(0)
                } else if has_sc_depth {
                    sc.loop_depth[idx]
                } else {
                    0
                };
                if d > p.max_depth {
                    p.max_depth = d;
                }
                if p.seg == 0 {
                    p.seg = seg_id;
                } else if p.seg != seg_id {
                    p.seg = u16::MAX;
                }
                let kind = sz_to_kind(sz);
                if !a.input {
                    let is_scalar_d_write = op.code == OP_PARAM || op_writes_single_scalar_d(op);
                    if a.field != 0
                        || !is_scalar_d_write
                        || gpr_fill_d_kind(op) != kind
                        || !aligned_and_in_reach(s, kind)
                    {
                        p.bad = ep;
                    } else if in_bb0 && p.bb0 == 0 {
                        p.bb0 = 1;
                    }
                } else if in_bb0 && p.bb0 == 0 {
                    p.bb0 = 2;
                }
            }
            let mut bump_cached = |slot: u32, kind: u8| {
                let s = slot as usize;
                if kind != 0
                    && s < max_off
                    && sc.clean_size(slot, max_off) == (1u8 << (kind - 1))
                    && aligned_and_in_reach(slot, kind)
                {
                    sc.pin[s].cached = sc.pin[s].cached.saturating_add(1);
                }
            };
            bump_cached(op.a, gpr_cons_a_kind(op));
            let (cbk, cbf) = gpr_cons_b_kind(op);
            bump_cached(slot_of(op, cbf), cbk);
            if store_idx_cons_fd_ok(op) {
                bump_cached(op.b, 4);
            }
        }
        if op.code == OP_TLSADDR {
            seg_id = seg_id.saturating_add(1).min(u16::MAX - 1);
        }
        if in_bb0
            && ends_bb(op.code)
            && !(matches!(op.code, OP_CALL | OP_CALLIND | OP_CALLEXT) && op.b == 0)
        {
            in_bb0 = false;
        }
    }
    // Single-BB call-free pure scalar leaves stay framed=0 so Pass F (`x12..x14`) + Pass G promote them to 0-word leaves.
    if !worth_frame {
        return;
    }

    let min_ops = if has_multi_bb { 3u32 } else { 4u32 };
    sc.pin_cands.clear();
    for &s_u32 in &sc.clean_heads {
        let s = s_u32 as usize;
        let sm = sc.slots[s];
        let pm = sc.pin[s];
        if sm.epoch != ep || pm.bad == ep || pm.seg != u16::MAX {
            continue;
        }
        let kind = sz_to_kind(sm.sz);
        if kind == 0 {
            continue;
        }
        let (writes, reads, cached) = (sm.writes as u32, sm.reads as u32, pm.cached as u32);
        let in_loop = pm.max_depth > 0;
        if writes == 0
            || !aligned_and_in_reach(s as u32, kind)
            || if in_loop {
                cached < 1
            } else {
                cached < 2 || writes.saturating_add(cached) < min_ops
            }
        {
            continue;
        }
        // When 100% of reads across the entire function are served from the pinned callee-saved register (`cached ==
        // reads`) and every write updates it (`pm.bad != ep`) on an unaliased clean slot (never read-before-write in
        // BB0), zero instructions ever read `[sp, #s]`, so write-through stores are provably dead even for BB1+ defs.
        let reg_only = cached == reads && pm.bb0 != 2;
        let base_score = cached.saturating_mul(2).saturating_add(if reg_only { writes } else { 0 });
        let mult = match pm.max_depth {
            0 => 1u32,
            1 => 10,
            2 => 100,
            _ => 1000,
        };
        let score = base_score.saturating_mul(mult);
        sc.pin_cands.push((score, s as u32, kind, reg_only));
    }
    if sc.pin_cands.is_empty() {
        return;
    }
    sc.pin_cands.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    // x86_64 has 5 callee-saved cache registers (`PIN_TAGS[..5] = [4, 5, 6, 7, 9]` -> `rbx, r12..r15`);
    // AArch64 has 8 (`x19..x26`).
    let max_pin = if is_x86 { 5 } else { PIN_TAGS.len() };
    let n_pin = sc.pin_cands.len().min(max_pin);
    let mut pinned = [(u32::MAX, 0u8, false); 8];
    for i in 0..n_pin {
        let (_, slot, kind, reg_only) = sc.pin_cands[i];
        pinned[i] = (slot, kind, reg_only);
    }

    let (add_bytes, pty, pflags, ret_sub) = match n_pin {
        1..=2 => (16, if old_a + 16 < 4096 { TY_I64 } else { TY_PTR }, if old_a + 16 < 4096 { 5 } else { 3 }, 2u16),
        3..=4 => (32, TY_I64, if old_a + 32 < 4096 { 6 } else { 7 }, 3),
        5..=6 => (48, TY_PTR, if old_a + 48 < 4096 { 5 } else { 4 }, 4),
        _ => (64, TY_PTR, if old_a + 64 < 4096 { 6 } else { 7 }, 5),
    };
    ops[0].a = old_a + add_bytes;
    ops[0].ty = pty;
    ops[0].flags = pflags;

    let find_pin = |slot: u32, want_kind: u8| -> Option<(u16, bool)> {
        (want_kind != 0)
            .then(|| pinned[..n_pin].iter().position(|&(s, k, _)| s == slot && k == want_kind))
            .flatten()
            .map(|idx| (PIN_TAGS[idx], pinned[idx].2))
    };
    for op in &mut ops[1..new_len] {
        if matches!(op.code, OP_RET | OP_RETI) {
            op.flags = (op.flags & !7) | ret_sub;
        }
        if let Some((tag, _)) = find_pin(op.a, gpr_cons_a_kind(op)) {
            op.flags |= pack_ca(tag);
        }
        let (cbk, cbf) = gpr_cons_b_kind(op);
        if let Some((tag, _)) = find_pin(slot_of(op, cbf), cbk) {
            op.flags |= pack_cb(tag);
        }
        if store_idx_cons_fd_ok(op)
            && let Some((tag, _)) = find_pin(op.b, 4)
        {
            op.flags |= pack_fd(tag);
        }
        if (op.code == OP_PARAM || op_writes_single_scalar_d(op))
            && let Some((tag, reg_only)) = find_pin(op.d, gpr_fill_d_kind(op))
        {
            op.flags |= pack_fd(tag);
            if reg_only {
                op.flags |= FLAG_REG_ONLY_D;
            }
        }
    }
}

/// Promotes a 100% register-only leaf function (`0` stack writes, `0` stack reads, no calls/stack-ops, using only
/// caller-saved `x12..x15` `k in SCRATCH_TAGS` + `OP_PARAM 0..=7`) to frameless execution: `OP_PROLOGUE(sub=4)` (`0`
/// words) and `OP_RET`/`OP_RETI(sub=1)` (`1`-word `ret` / `2`-word `ldv+ret`).
fn promote_frameless_leaf(
    ops: &mut [Op],
    is_head: &[bool],
    new_len: usize,
    max_off: usize,
    after_b_finish: bool,
    is_x86: bool,
) {
    if new_len < 2 || ops[0].code != OP_PROLOGUE || (ops[0].flags & 7) != 0 {
        return;
    }
    // Before `FuncBuilder::finish`, guard frame size so `finish` cannot overwrite `flags = 4` with a stack probe.
    if !after_b_finish && (max_off >= 8192 || new_len > 64) {
        return;
    }
    let max_param = if is_x86 { 5 } else { 7 };
    for i in 1..new_len {
        let op = &ops[i];
        if !matches!(op.ty, TY_I8 | TY_I16 | TY_I32 | TY_I64 | TY_PTR) {
            return;
        }
        let allowed = match op.code {
            OP_CONST | OP_COPY | OP_TRUNC | OP_ZEXT | OP_SEXT | OP_GLOBALADDR | OP_FUNCADDR | OP_LOAD | OP_LOAD_IDX
            | OP_STORE | OP_PTRIDX | OP_ADD..=OP_SREM | OP_ADDI..=OP_ASHRI | OP_XORI | OP_NEG | OP_NOT
            | OP_ICMP_EQ..=OP_ICMP_SLE | OP_BR | OP_JMPNZ | OP_JMPZ | OP_JMP_EQ..=OP_JMP_SLE | OP_BR_OVF | OP_RET
            | OP_RETI => true,
            OP_STORE_IDX => store_idx_cons_fd_ok(op),
            OP_ADDOVF_U | OP_ADDOVF_S | OP_SUBOVF_U | OP_SUBOVF_S => {
                matches!(op.flags & 7, 2 | 3) && matches!(op.ty, TY_I32 | TY_I64)
            }
            OP_PARAM => (op.flags & 7) <= max_param,
            _ => false,
        };
        if !allowed {
            return;
        }
        let (acc, n) = op_accesses(op);
        // 1. Verify zero stack writes: any output slot must be provably elided by `FLAG_REG_ONLY_D` or `can_skip_store`.
        if n > 0 && !acc[0].input {
            let fd = unpack_fd(op.flags);
            let reg_only_ok = is_scratch_tag(fd)
                && (op.flags & FLAG_REG_ONLY_D) != 0
                && (gpr_fill_d_kind(op) != 0 || narrow_bitwise_direct_ok(op));
            let skip_ok = i + 1 < new_len && !is_head[i + 1] && exact_can_skip_store(op, &ops[i + 1]);
            if !reg_only_ok && !skip_ok {
                return;
            }
        }
        // 2. Verify zero stack reads: every input slot must be served from `x12..x15` (`CA`/`CB`/`FD`) or adjacent forwarding.
        let ca = unpack_ca(op.flags);
        let cb = unpack_cb(op.flags);
        let prev_ok = i > 1 && !is_head[i];
        for a in &acc[..n] {
            if !a.input {
                continue;
            }
            let ok = match a.field {
                1 => {
                    if op.code == OP_LOAD {
                        (is_scratch_tag(ca) && aligned_and_in_reach(op.a, 4))
                            || (prev_ok && exact_can_forward_x9(&ops[i - 1], op) == 1)
                    } else if op.code == OP_LOAD_IDX {
                        (is_scratch_tag(ca) && aligned_and_in_reach(op.a, 4))
                            || (prev_ok && exact_can_forward_x9(&ops[i - 1], op) == 3)
                    } else if matches!(op.code, OP_STORE | OP_STORE_IDX) {
                        let ak = gpr_cons_a_kind(op);
                        is_scratch_tag(ca) && ak != 0 && aligned_and_in_reach(op.a, ak)
                    } else {
                        let ak = gpr_cons_a_kind(op);
                        (is_scratch_tag(ca) && ak != 0 && aligned_and_in_reach(op.a, ak))
                            || (prev_ok && exact_can_forward(&ops[i - 1], op))
                    }
                }
                2 => {
                    if store_idx_cons_fd_ok(op) {
                        is_scratch_tag(unpack_fd(op.flags)) && aligned_and_in_reach(op.b, 4)
                    } else {
                        let (bk, bf) = gpr_cons_b_kind(op);
                        bf == 2
                            && bk != 0
                            && aligned_and_in_reach(op.b, bk)
                            && (is_scratch_tag(cb) || (prev_ok && exact_forward_b_mov(&ops[i - 1], op)))
                    }
                }
                0 => {
                    matches!(op.code, OP_STORE | OP_STORE_IDX)
                        && aligned_and_in_reach(op.d, 4)
                        && (is_scratch_tag(cb) || (prev_ok && exact_can_forward_x9(&ops[i - 1], op) == 2))
                }
                _ => false,
            };
            if !ok {
                return;
            }
        }
    }
    ops[0].flags = 4;
    ops[0].a = 0;
    for op in &mut ops[1..new_len] {
        if matches!(op.code, OP_RET | OP_RETI) {
            op.flags = (op.flags & !7) | 1;
        }
    }
}

/// Pure slice implementation of Passes A–G (unit-testable without `MetalContext`); returns compacted `new_len`.
#[cfg(test)]
pub(crate) fn optimize_ops(
    sc: &mut Scratch,
    ops: &mut [Op],
    block_first_ops: &mut [u32],
    fn_start: usize,
    unlimited: bool,
    after_b_finish: bool,
    is_x86: bool,
    compact_cfg: Option<(u32, u32)>,
) -> usize {
    optimize_ops_inner(
        sc,
        ops,
        block_first_ops,
        fn_start,
        unlimited,
        after_b_finish,
        is_x86,
        compact_cfg,
        None,
        None,
        false,
    )
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn optimize_ops_with_depth(
    sc: &mut Scratch,
    ops: &mut [Op],
    block_first_ops: &mut [u32],
    fn_start: usize,
    unlimited: bool,
    after_b_finish: bool,
    is_x86: bool,
    compact_cfg: Option<(u32, u32)>,
    loop_depth: Option<&[u8]>,
) -> usize {
    optimize_ops_inner(
        sc,
        ops,
        block_first_ops,
        fn_start,
        unlimited,
        after_b_finish,
        is_x86,
        compact_cfg,
        None,
        loop_depth,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn optimize_ops_inner(
    sc: &mut Scratch,
    ops: &mut [Op],
    block_first_ops: &mut [u32],
    fn_start: usize,
    unlimited: bool,
    after_b_finish: bool,
    is_x86: bool,
    compact_cfg: Option<(u32, u32)>,
    known_ovf_cand: Option<bool>,
    loop_depth: Option<&[u8]>,
    skip_stencil_regalloc: bool,
) -> usize {
    let len = ops.len();
    if len <= 2 || (!unlimited && len > NORMAL_MAX_OPS) {
        return len;
    }

    // --- Pass A: Mark BB targets, optional Pass A0 ovf fusion, fused slot classification & ceiling discovery ---
    let has_ovf_cand = known_ovf_cand.unwrap_or_else(|| ops.iter().any(is_ovf_cand_op));
    let init_cap = (ops[0].a as usize).clamp(256, MAX_SLOT_TABLE);
    sc.begin_fn(init_cap, len);
    mark_block_targets(sc, block_first_ops, fn_start, len);
    // Pass A0: fuse checked `OP_ADDOVF/SUBOVF(sub=0)` + `OP_JMPNZ` -> scalar-dest `sub=2` + `OP_BR_OVF` before Pass A.
    let fused_ovf = has_ovf_cand && fuse_ovf_jmp(sc, ops, MAX_SLOT_TABLE);
    let pa = classify_slots_fused(sc, ops);
    let mut max_off = pa.max_off;
    if max_off == 0 {
        return len;
    }
    let mut has_copy = pa.has_copy;
    let has_icmp = pa.has_icmp;
    let has_ptridx = pa.has_ptridx;
    // Pre-copy-prop destination coalescing so loop updates (`tmp = addi i, 1; i = copy tmp; cmp i, n`) coalesce
    // directly into `i = addi i, 1` before copy-prop forwards `i -> tmp` into subsequent uses in the same BB.
    if has_copy {
        coalesce_dest_copies(sc, ops, block_first_ops, fn_start, max_off);
    }

    // --- Pass B: Intra-BB copy propagation + `OP_CONST` -> immediate arithmetic, pow2 strength reduction & const-branch folding ---
    let pass_b_changed = (has_copy || pa.has_const || pa.has_addi)
        && pass_b_copy_const_fold(sc, ops, max_off, &mut has_copy, if skip_stencil_regalloc { TY_PTR } else { TY_I64 });

    // --- Pass C: Exact read/write counts + backward pure-scalar DCE + destination copy coalescing ---
    if fused_ovf || pass_b_changed {
        for &s_u32 in &sc.clean_heads {
            let sm = &mut sc.slots[s_u32 as usize];
            sm.reads = 0;
            sm.writes = 0;
        }
        for op in ops.iter().skip(1) {
            if is_slotless_op(op.code) {
                continue;
            }
            let (acc, n) = op_accesses(op);
            for a in &acc[..n] {
                let s = slot_of(op, a.field) as usize;
                if s < max_off {
                    if a.input {
                        sc.slots[s].reads = sc.slots[s].reads.saturating_add(1);
                    } else {
                        sc.slots[s].writes = sc.slots[s].writes.saturating_add(1);
                    }
                }
            }
        }
    }
    // Fuse `OP_ICMP_*` + `OP_JMPZ`/`OP_JMPNZ` (incl. `sub=1` `#imm12` and swapped LHS constants) and
    // `OP_PTRIDX` + `OP_LOAD`/`OP_STORE` -> `OP_LOAD_IDX`/`OP_STORE_IDX` BEFORE backward DCE so dead intermediates
    // compact out too.
    if has_copy && pass_b_changed {
        coalesce_dest_copies(sc, ops, block_first_ops, fn_start, max_off);
    }
    if has_icmp {
        fuse_icmp_jmp(sc, ops, max_off);
    }
    if has_ptridx {
        fuse_ptridx_mem(sc, ops, max_off);
    }
    // Backward pure-scalar DCE.
    let mut dce_any = false;
    for i in (1..len).rev() {
        let op = ops[i];
        if !is_pure_scalar_def(&op) || sc.clean_size(op.d, max_off) == 0 {
            continue;
        }
        let di = op.d as usize;
        if sc.slots[di].reads == 0 {
            let (acc, n) = op_accesses(&op);
            for a in &acc[..n] {
                if a.input {
                    let s = slot_of(&op, a.field) as usize;
                    if s < max_off {
                        sc.slots[s].reads = sc.slots[s].reads.saturating_sub(1);
                    }
                }
            }
            sc.slots[di].writes = sc.slots[di].writes.saturating_sub(1);
            ops[i] = NOP;
            dce_any = true;
        }
    }
    // Second coalescing sweep for any `t = expr; dst = copy t` pairs newly exposed by DCE.
    if has_copy && dce_any {
        coalesce_dest_copies(sc, ops, block_first_ops, fn_start, max_off);
    }

    // --- Pass D: In-place `OP_NOP` compaction + `block_first_op` remapping ---
    let mut remapped_ld: Vec<u8> = Vec::new();
    let new_len = if ops[1..len].iter().any(|o| o.code == OP_NOP) {
        sc.remap.clear();
        sc.remap.resize(len + 1, 0);
        if loop_depth.is_some() {
            remapped_ld.reserve(len);
        }
        let mut w = 0usize;
        for r in 0..len {
            sc.remap[r] = w as u32;
            if ops[r].code != OP_NOP {
                if w != r {
                    ops[w] = ops[r];
                }
                if let Some(ld) = loop_depth {
                    remapped_ld.push(ld.get(r).copied().unwrap_or(0));
                }
                w += 1;
            }
        }
        sc.remap[len] = w as u32;
        for b in block_first_ops.iter_mut() {
            let raw = *b as usize;
            if raw >= fn_start && raw <= fn_start + len {
                *b = (fn_start + sc.remap[raw - fn_start] as usize) as u32;
            }
        }
        if !skip_stencil_regalloc {
            sc.is_head[..w].fill(false);
            sc.is_target[..w].fill(false);
            mark_block_targets(sc, block_first_ops, fn_start, w);
            for i in 0..w.saturating_sub(1) {
                if ends_bb(ops[i].code) {
                    sc.is_head[i + 1] = true;
                }
            }
        }
        w
    } else {
        len
    };
    let eff_loop_depth = if !remapped_ld.is_empty() { Some(remapped_ld.as_slice()) } else { loop_depth };
    if new_len <= 2 {
        return new_len;
    }

    if skip_stencil_regalloc {
        // Under `-O1+` SSA compilation (`concorde-opt`), skip Pass D1.5 (`compact_clean_scalar_slots`) AND stencil
        // regalloc Passes D2–G: `concorde-opt` lifts exact per-local `m.func_frame_objs` (which Pass D1.5's frame
        // shrink/remapping would invalidate on `>= 4 KiB` frames!) and builds its own minimal stack frame + RA.
        return new_len;
    }

    // --- Pass D1.5: Clean scalar frame compaction + unused outgoing-arg trimming ---
    // Compact from `>= 1024 B` on both ARM64 and x86_64 so deep recursive `-O0` parsers (`askama_parser`,
    // `rustc-demangle::v0::Printer`, `regex-syntax::ParserI`) reuse dead temporary stack slots and stay well inside
    // 2 MiB test thread stacks. For smaller frames (or functions above the 4096-op liveness cap), run the O(n_ops)
    // zero-alloc `trim_unused_out_args` pass to reclaim unused outgoing stack-argument reservation (`192 B` / `256 B`).
    const COMPACT_MIN: u32 = 1024;
    if let Some((far_base, far_align)) = compact_cfg
        && after_b_finish
        && ops[0].code == OP_PROLOGUE
        && ops[0].ty == TY_I64
        && matches!(ops[0].flags & 7, 0 | 1)
        && ops[0].b == 0
        && ops[0].a <= MAX_SLOT_TABLE as u32
    {
        let prev_frame = ops[0].a;
        if ops[0].a >= COMPACT_MIN && (unlimited || new_len <= 4096) {
            max_off = compact_clean_scalar_slots(
                sc,
                ops,
                new_len,
                block_first_ops,
                fn_start,
                max_off,
                far_base,
                far_align,
            );
        }
        if ops[0].a == prev_frame && ops[0].a >= 16 {
            max_off = trim_unused_out_args(sc, ops, new_len, max_off, far_align);
        }
        if max_off == 0 {
            return new_len;
        }
    }

    // --- Pass D2: Whole-function callee-saved (`x19..x26` on ARM64, `rbx, r12..r15` on x86_64) pinning ---
    // Single-BB frameless-eligible leaves have `worth_frame == false` and skip Pass D2 directly.
    if !(pa.can_be_frameless && !pa.has_multi_bb) {
        pin_callee_saved_slots(
            sc,
            ops,
            block_first_ops,
            fn_start,
            new_len,
            max_off,
            unlimited,
            after_b_finish,
            is_x86,
            eff_loop_depth,
        );
    }

    // --- Pass E: Adjacent single-use `FLAG_DEAD_D` (`0x8000` with `fd_lo == 0`) stamping ---
    for i in 1..new_len - 1 {
        if sc.is_head[i + 1] || !op_writes_single_scalar_d(&ops[i]) || unpack_fd(ops[i].flags) != 0 {
            continue;
        }
        if ops[i].code == OP_FRAMEADDR && ops[i].a >= (1 << 24) {
            continue;
        }
        // `OP_CONST` zero emits `str xzr, [sp, #d]` (`const_zero_store`), so it never forwards via `r0`;
        // leave `FLAG_DEAD_D` clear so Pass F can cache it into `x12..x15` with `FLAG_REG_ONLY_D`.
        if ops[i].code == OP_CONST && ops[i].a == 0 && ops[i].b == 0 {
            continue;
        }
        if matches!(ops[i].code, OP_SELECT | OP_MULHU | OP_MULHS | OP_MADD | OP_MSUB | OP_BITOP | OP_SIMD64) {
            continue;
        }
        // Non-`x0` / narrow `OP_PARAM`, `OP_RETVAL`, and `TY_I8`/`TY_I16` bitwise/shift ops cannot forward via `r0`;
        // leave clean for Pass F (`x12..x15`) + `FLAG_REG_ONLY_D` (`1w` direct-reg synthesis).
        if matches!(
            ops[i].code,
            OP_PARAM | OP_RETVAL | OP_AND | OP_OR | OP_XOR | OP_ANDI | OP_ORI | OP_XORI | OP_LSHRI
        ) && gpr_fwd_prod_kind(&ops[i]) == 0
        {
            continue;
        }
        let d = ops[i].d;
        // Do not stamp `FLAG_DEAD_D` when consumed as `OP_STORE_IDX.b`: `OP_STORE_IDX` does not forward `r0` to `b`,
        // so leaving it for Pass F lets `b` get `x12..x15` + `FLAG_REG_ONLY_D` and `1w` direct-reg `OP_STORE_IDX` (`FD`).
        if store_idx_cons_fd_ok(&ops[i + 1]) && ops[i + 1].b == d {
            continue;
        }
        if sc.clean_size(d, max_off) != 0 && sc.slots[d as usize].reads == 1 && count_slot_reads(&ops[i + 1], d) == 1 {
            ops[i].flags |= FLAG_DEAD_D;
        }
    }

    // --- Pass F: Intra-BB 4-register (`x12..x15` / `w12..w15`, `k in SCRATCH_TAGS`) caching + pinned `FLAG_REG_ONLY_D` ---
    // Pass F uses an O(BB_LEN) backward summary (`sc.bb_use`), so normal builds cover the full `NORMAL_MAX_OPS`
    // (`<= 4096`) function budget and basic blocks up to `<= 512` ops in linear time.
    if !unlimited && new_len > NORMAL_MAX_OPS {
        return new_len;
    }
    cache_bb_scratch_regs(sc, ops, new_len, max_off, unlimited, is_x86);

    // --- Pass G: Frameless register-only leaf promotion (`OP_PROLOGUE sub=4` + `OP_RET`/`OP_RETI sub=1`) ---
    if !pa.has_call && (pa.can_be_frameless || pass_b_changed || dce_any) {
        promote_frameless_leaf(ops, &sc.is_head, new_len, max_off, after_b_finish, is_x86);
    }

    new_len
}


/// Pass F: Intra-BB 4-register (`x12..x15` / `w12..w15`, `k in SCRATCH_TAGS`) caching + pinned `FLAG_REG_ONLY_D`.
fn cache_bb_scratch_regs(
    sc: &mut Scratch,
    ops: &mut [Op],
    new_len: usize,
    max_off: usize,
    unlimited: bool,
    is_x86: bool,
) {
    // On x86_64, scratch tags `1` (`r8`) and `2` (`r9`) overlap SysV incoming `OP_PARAM 4/5` and outgoing
    // `OP_ARG`/`OP_ARGS 4/5`; protect `r8`/`r9` until `OP_PARAM 4/5` have been read and flush before `OP_ARG 4/5`.
    let (mut last_p4, mut last_p5) = (0usize, 0usize);
    if is_x86 {
        for (idx, op) in ops.iter().enumerate().take(new_len).skip(1) {
            if op.code == OP_PARAM {
                match op.flags & 7 {
                    4 => last_p4 = idx,
                    5 => last_p5 = idx,
                    _ => {}
                }
            }
        }
    }
    let is_barrier = |op: &Op| {
        op.code == OP_TLSADDR
            || op.code == OP_INSN
            || op.code == OP_RAW_A64
            || (is_x86
                && ((matches!(op.code, OP_ARG | OP_ARGS) && (op.flags & 7) >= 4)
                    || (matches!(op.code, OP_ARGSTK | OP_PARAMSTK) && op.ty == TY_I128)))
    };
    let op_slot_rw = |oj: &Op, slot: u32| -> (u32, bool) {
        if oj.d != slot && oj.a != slot && oj.b != slot {
            return (0, false);
        }
        let (acc, n) = op_accesses(oj);
        let (mut r, mut w) = (0u32, false);
        for a in &acc[..n] {
            if slot_of(oj, a.field) == slot {
                if a.input { r += 1; } else { w = true; }
            }
        }
        (r, w)
    };
    let (mut reg_slot, mut reg_kind, mut reg_pinned_until, mut reg_first_use, mut reg_last_use) =
        ([u32::MAX; 4], [0u8; 4], [0usize; 4], [0usize; 4], [0usize; 4]);
    let (mut cur_bb_start, mut cur_bb_end, mut skip_bb) = (1usize, 1usize, false);
    for i in 1..new_len {
        if sc.is_head[i] || i >= cur_bb_end {
            (reg_slot, reg_kind, reg_pinned_until, reg_first_use, reg_last_use) =
                ([u32::MAX; 4], [0u8; 4], [0usize; 4], [0usize; 4], [0usize; 4]);
            let mut e = i;
            while e < new_len && !(e > i && sc.is_head[e]) {
                if is_barrier(&ops[e]) {
                    break;
                }
                let c = ops[e].code;
                e += 1;
                if ends_bb(c) {
                    break;
                }
            }
            cur_bb_start = i;
            cur_bb_end = e.max(i + 1);
            let bb_len = cur_bb_end - cur_bb_start;
            skip_bb = !unlimited && bb_len > 512;
            if !skip_bb {
                sc.bb_def_info.clear();
                sc.bb_def_info.resize(bb_len, BbDefInfo::default());
                if bb_len > 1 {
                    let use_ep = sc.begin_bb_use();
                    for j in (cur_bb_start..cur_bb_end).rev() {
                        let oj = &ops[j];
                        if matches!(
                            oj.code,
                            OP_NOP | OP_PROLOGUE | OP_BR | OP_BR_OVF | OP_RET | OP_CALL | OP_CALLEXT | OP_TAILCALL
                                | OP_TRAP
                        ) {
                            continue;
                        }
                        let (acc, n) = op_accesses(oj);
                        if n == 0 {
                            continue;
                        }
                        if !acc[0].input {
                            let d = oj.d;
                            let di = d as usize;
                            if sc.clean_size(d, max_off) != 0 {
                                let u = &mut sc.bb_use[di];
                                if u.ep == use_ep {
                                    sc.bb_def_info[j - cur_bb_start] = BbDefInfo {
                                        uses: u.uses,
                                        cacheable: u.cacheable,
                                        first_use: u.first_use,
                                        last_use: u.last_use,
                                        redefined: u.redefined != 0,
                                    };
                                }
                                *u = BbUseSlot {
                                    ep: use_ep,
                                    redefined: 1,
                                    _pad: 0,
                                    uses: 0,
                                    cacheable: 0,
                                    first_use: u32::MAX,
                                    last_use: 0,
                                };
                            }
                        }
                        let cons_a = gpr_cons_a_kind(oj);
                        let (jbk, jbf) = gpr_cons_b_kind(oj);
                        let st_idx_fd = store_idx_cons_fd_ok(oj);
                        for a in &acc[..n] {
                            if !a.input {
                                continue;
                            }
                            let s = slot_of(oj, a.field);
                            let sz = sc.clean_size(s, max_off);
                            if sz == 0 {
                                continue;
                            }
                            let kind = sz_to_kind(sz);
                            let cach = match a.field {
                                1 => cons_a == kind,
                                0 => jbf == 0 && jbk == kind,
                                _ => (jbf == 2 && jbk == kind) || (kind == 4 && st_idx_fd),
                            };
                            let u = &mut sc.bb_use[s as usize];
                            if u.ep != use_ep {
                                *u = BbUseSlot {
                                    ep: use_ep,
                                    redefined: 0,
                                    _pad: 0,
                                    uses: 1,
                                    cacheable: u32::from(cach),
                                    first_use: j as u32,
                                    last_use: j as u32,
                                };
                            } else {
                                u.uses += 1;
                                u.cacheable += u32::from(cach);
                                u.first_use = j as u32;
                                if u.last_use == 0 {
                                    u.last_use = j as u32;
                                }
                            }
                        }
                    }
                }
            }
        }
        if skip_bb {
            continue;
        }
        if is_barrier(&ops[i]) {
            (reg_slot, reg_kind, reg_pinned_until, reg_first_use, reg_last_use) =
                ([u32::MAX; 4], [0u8; 4], [0usize; 4], [0usize; 4], [0usize; 4]);
            continue;
        }
        // 1. Satisfy `CA`/`CB`/`OP_STORE_IDX.b` (`FD`) from `x12..x15`, preserving Pass D2 `x19..x26` tags.
        let find_scratch = |slot: u32, want_kind: u8| -> Option<u16> {
            (want_kind != 0)
                .then(|| (0..4).find(|&k| reg_slot[k] == slot && reg_kind[k] == want_kind))
                .flatten()
                .map(|k| SCRATCH_TAGS[k])
        };
        if unpack_ca(ops[i].flags) == 0
            && let Some(tag) = find_scratch(ops[i].a, gpr_cons_a_kind(&ops[i]))
        {
            ops[i].flags |= pack_ca(tag);
        }
        if unpack_cb(ops[i].flags) == 0 {
            let (cb_kind, cb_field) = gpr_cons_b_kind(&ops[i]);
            if let Some(tag) = find_scratch(slot_of(&ops[i], cb_field), cb_kind) {
                ops[i].flags |= pack_cb(tag);
            }
        }
        if store_idx_cons_fd_ok(&ops[i])
            && unpack_fd(ops[i].flags) == 0
            && let Some(tag) = find_scratch(ops[i].b, 4)
        {
            ops[i].flags |= pack_fd(tag);
        }
        // 2. Invalidate any cached scratch register whose slot is written by `ops[i]` (skip pure-read/control ops).
        if !matches!(
            ops[i].code,
            OP_NOP
                | OP_PROLOGUE
                | OP_BR
                | OP_BR_OVF
                | OP_JMPNZ
                | OP_JMPZ
                | OP_JMP_EQ..=OP_JMP_SLE
                | OP_STORE
                | OP_STORE_IDX
                | OP_MEMCPY
                | OP_ARG
                | OP_ARGS
                | OP_ARGF
                | OP_ARGSTK
                | OP_RET
                | OP_RETI
                | OP_CALL
                | OP_CALLEXT
                | OP_CALLIND
                | OP_TAILCALL
                | OP_TAILCALLIND
                | OP_TRAP
                | OP_VST
                | OP_ZST
        ) {
            let (acc, n) = op_accesses(&ops[i]);
            for a in &acc[..n] {
                if !a.input {
                    let w = slot_of(&ops[i], a.field);
                    for k in 0..4 {
                        if reg_slot[k] == w {
                            (reg_slot[k], reg_kind[k], reg_pinned_until[k], reg_first_use[k], reg_last_use[k]) =
                                (u32::MAX, 0, 0, 0, 0);
                        }
                    }
                }
            }
        }
        if ends_bb(ops[i].code) {
            (reg_slot, reg_kind, reg_pinned_until, reg_first_use, reg_last_use) =
                ([u32::MAX; 4], [0u8; 4], [0usize; 4], [0usize; 4], [0usize; 4]);
            continue;
        }
        // 3. Allocate a scratch cache register (`x12..x15`) for `ops[i].d` when not pinned to `x19..x26`.
        //    If `ops[i]` carries `FLAG_DEAD_D` for an adjacent `ops[i+1].b` consumer whose `ops[i+1].a` is ALREADY
        //    cached in a register, `Tables::forward_b_mov` will NOT fire (`patch_ra_reg != 0`), so allow Pass F to
        //    replace the dead `FLAG_DEAD_D` with a `FLAG_REG_ONLY_D` scratch register whenever one is available!
        if unpack_fd(ops[i].flags) != 0 {
            continue;
        }
        let had_dead_d = has_dead_d(ops[i].flags);
        if had_dead_d {
            let blocked_b_fwd = i + 1 < cur_bb_end
                && !sc.is_head[i + 1]
                && ops[i + 1].a != ops[i].d
                && ops[i + 1].b == ops[i].d
                && {
                    let ak = gpr_cons_a_kind(&ops[i + 1]);
                    ak != 0
                        && (unpack_ca(ops[i + 1].flags) != 0
                            || (0..4).any(|k| reg_slot[k] == ops[i + 1].a && reg_kind[k] == ak))
                };
            if !blocked_b_fwd {
                continue;
            }
        }
        let mut prod = gpr_fill_d_kind(&ops[i]);
        let require_reg_only = prod == 0 && narrow_bitwise_direct_ok(&ops[i]);
        if require_reg_only {
            prod = int_kind_1_4(ops[i].ty);
        }
        let d = ops[i].d;
        if prod == 0 || sc.clean_size(d, max_off) == 0 || sc.slots[d as usize].reads == 0 {
            continue;
        }
        let info = sc.bb_def_info[i - cur_bb_start];
        if info.cacheable == 0 {
            continue;
        }
        let slot_meta = sc.slots[d as usize];
        let (bb_uses, bb_cacheable, first_use, last_use, redefined_in_bb) =
            (info.uses, info.cacheable, info.first_use as usize, info.last_use as usize, info.redefined);
        // `FLAG_REG_ONLY_D` omits `str` only when every read of this def is served from the pinned register.
        let single_bb_fn = cur_bb_start == 1
            && cur_bb_end == new_len
            && matches!(ops[new_len - 1].code, OP_RET | OP_RETI | OP_TRAP | OP_TAILCALL | OP_TAILCALLIND);
        let reg_only = bb_uses == bb_cacheable
            && (redefined_in_bb || single_bb_fn || (slot_meta.writes == 1 && bb_uses == slot_meta.reads as u32));
        if (require_reg_only || had_dead_d) && !reg_only {
            continue;
        }
        // Pick a free register, else an unpinned dead register, else the unpinned register with the furthest next use.
        let allow_k = |k: usize| !is_x86 || ((k != 0 || i >= last_p4) && (k != 1 || i >= last_p5));
        let mut chosen = (0..4).find(|&k| allow_k(k) && reg_slot[k] == u32::MAX);
        if chosen.is_none() {
            let (mut best_k, mut best_next) = (None, 0usize);
            for k in 0..4 {
                if !allow_k(k) || i < reg_pinned_until[k] {
                    continue;
                }
                let next_use = if i >= reg_last_use[k] {
                    usize::MAX
                } else if i < reg_first_use[k] {
                    reg_first_use[k]
                } else {
                    let s = reg_slot[k];
                    let lim = (reg_last_use[k] + 1).min(cur_bb_end).min(i + 65);
                    let mut nu = if lim <= reg_last_use[k] { lim } else { usize::MAX };
                    for j in (i + 1)..lim {
                        let (r, w) = op_slot_rw(&ops[j], s);
                        if r > 0 {
                            nu = j;
                            break;
                        }
                        if w {
                            nu = usize::MAX;
                            break;
                        }
                    }
                    nu
                };
                if next_use > best_next {
                    (best_next, best_k) = (next_use, Some(k));
                    if next_use == usize::MAX {
                        break;
                    }
                }
            }
            // Only evict a still-live register if `d` is needed sooner (or `reg_only` saves a store + >=2 loads).
            if let Some(k) = best_k
                && (best_next == usize::MAX || first_use < best_next || (reg_only && bb_cacheable >= 2))
            {
                chosen = Some(k);
            }
        }
        if let Some(k) = chosen {
            if had_dead_d {
                ops[i].flags &= !FLAG_DEAD_D;
            }
            (reg_slot[k], reg_kind[k], reg_pinned_until[k], reg_first_use[k], reg_last_use[k]) =
                (d, prod, if reg_only { last_use } else { 0 }, first_use, last_use);
            ops[i].flags |= pack_fd(SCRATCH_TAGS[k]) | if reg_only { FLAG_REG_ONLY_D } else { 0 };
        }
    }
}
