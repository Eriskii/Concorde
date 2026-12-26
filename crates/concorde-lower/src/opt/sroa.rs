//! Mid-end Scalar Replacement of Aggregates (SROA), `OP_COPYN` scalarization,
//! non-escaping `OP_FRAMEADDR` promotion, and post-opt copy-prop + DCE cleanup.
//!
//! Runs strictly on `-O1`/`-O2`/`-O3`/`-Os`/`-Oz`/`-O4+` (`OptCfg::enable_sroa == true`),
//! with **ZERO overhead** on `DEFAULT -O0` and `FAST --fast`.
//!
//! Why this pass exists:
//! Rust IR is dominated by small aggregate copies (`Symbol`, `DefId`, `LocalDefId`, `Ty`, `Span`,
//! `&[T]`, `Option<u64>`, `u128`) emitted as `OP_COPYN(len = 1|2|4|8|16)` and inlined `&self`/`&mut self`
//! local borrows emitted as `OP_FRAMEADDR -> OP_ADDI -> OP_COPY -> OP_LOAD`/`OP_STORE`. Both poison
//! frame slots in GVN (`SlotInfo`) and `peephole::classify`, blocking GVN, LICM, copy-prop, TCO,
//! and `x19..x26` `FLAG_REG_ONLY_D` register pinning. Scalarizing them first unlocks the entire
//! downstream mid-end and register allocator.

use concorde_codegen::ir::Op;
use concorde_codegen::opcodes::*;

use crate::peephole::classify::{
    ends_bb, is_pure_scalar_def, op_accesses, reach, slot_mut, slot_of, tsz,
};

use super::gvn::SlotInfo;

const NOP: Op = Op { code: OP_NOP, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 };

/// Thread-local pooled scratch buffers for `promote_non_escaping_frameaddr` and `copy_prop_and_dce` (zero per-function
/// heap allocations across 100k+ functions in `optimize_and_prune_reachable`).
#[derive(Default)]
struct SroaScratch {
    writes: Vec<u16>,
    bad_temp: Vec<bool>,
    bad_copy: Vec<bool>,
    ptr_off: Vec<u32>,
    ptr_root: Vec<u32>,
    reads: Vec<u32>,
    is_head: Vec<bool>,
    bb0_ssa: Vec<bool>,
    global_alias: Vec<u32>,
    bb_alias: Vec<u32>,
    active: Vec<u32>,
}

thread_local! {
    static SROA_SCRATCH: std::cell::RefCell<SroaScratch> = std::cell::RefCell::new(SroaScratch::default());
}

/// Maps a scalar byte length (`1, 2, 4, 8`) to its integer IR type for `OP_COPY`/`OP_LOAD`/`OP_STORE`.
#[inline]
fn scalar_int_ty(n: u32) -> Option<u8> {
    match n {
        1 => Some(TY_I8),
        2 => Some(TY_I16),
        4 => Some(TY_I32),
        8 => Some(TY_I64),
        _ => None,
    }
}

/// Whether `ty` is a direct scalar type supported by `OP_COPY` (`1..=8` B, excluding `TY_I128`).
#[inline]
fn is_copy_scalar_ty(ty: u8) -> bool {
    matches!(ty, TY_I8 | TY_I16 | TY_I32 | TY_I64 | TY_PTR | TY_F32 | TY_F64)
}

/// Whether `off` is aligned to `sz` and within direct frame reach `reach(sz)` and `lim`.
#[inline]
fn direct_slot_ok(off: u32, sz: u32, lim: u32) -> bool {
    sz > 0
        && sz <= 8
        && off.is_multiple_of(sz)
        && off.checked_add(sz).is_some_and(|hi| hi <= reach(sz) && hi <= lim)
}

/// Sub-pass 1A: Scalarize small `OP_COPYN` ops (`0, 1, 2, 4, 8`, and `16` when fitting within `cap`).
///
/// - `b == 0` or `d == a` -> `OP_NOP`.
/// - `b in {1, 2, 4, 8}` (aligned, direct reach) -> `OP_COPY(TY_I8|I16|I32|I64, d, a)`.
/// - `b == 16` (8B-aligned, non-overlapping, direct reach, `new_len <= cap`) -> two `OP_COPY(TY_I64)`.
///
/// Returns `Some(new_len)` if any op changed (updating `fn_block_ops` when expanded).
pub fn scalarize_copyn(
    ops: &mut [Op],
    len: usize,
    cap: usize,
    fn_block_ops: &mut [u32],
    fn_start: usize,
) -> Option<usize> {
    let mut changed_in_place = false;
    let mut n_expand16 = 0usize;
    let lim = if ops[0].code == OP_PROLOGUE && ops[0].a > 0 { ops[0].a } else { 32768 };

    for op in &mut ops[1..len] {
        if op.code != OP_COPYN {
            continue;
        }
        let n = op.b;
        if n == 0 || op.d == op.a {
            *op = NOP;
            changed_in_place = true;
            continue;
        }
        if let Some(ty) = scalar_int_ty(n)
            && direct_slot_ok(op.d, n, lim)
            && direct_slot_ok(op.a, n, lim)
        {
            *op = Op { code: OP_COPY, ty, flags: 0, d: op.d, a: op.a, b: 0 };
            changed_in_place = true;
        } else if n == 16
            && (op.d & 7) == 0
            && (op.a & 7) == 0
            && op.d.checked_add(16).is_some_and(|hi| hi <= reach(8) && hi <= lim)
            && op.a.checked_add(16).is_some_and(|hi| hi <= reach(8) && hi <= lim)
            && (op.d.saturating_add(16) <= op.a || op.a.saturating_add(16) <= op.d)
        {
            n_expand16 += 1;
        }
    }

    if n_expand16 == 0 || len >= cap {
        return changed_in_place.then_some(len);
    }

    let max_expands = cap - len;
    let mut expanded = 0usize;
    let mut out = Vec::with_capacity((len + n_expand16.min(max_expands)).min(cap));
    let mut remap = vec![0u32; len + 1];
    out.push(ops[0]);
    remap[0] = 0;

    for (i, &op) in ops.iter().enumerate().take(len).skip(1) {
        remap[i] = out.len() as u32;
        if op.code == OP_COPYN
            && op.b == 16
            && expanded < max_expands
            && (op.d & 7) == 0
            && (op.a & 7) == 0
            && op.d.checked_add(16).is_some_and(|hi| hi <= reach(8) && hi <= lim)
            && op.a.checked_add(16).is_some_and(|hi| hi <= reach(8) && hi <= lim)
            && (op.d.saturating_add(16) <= op.a || op.a.saturating_add(16) <= op.d)
        {
            out.push(Op { code: OP_COPY, ty: TY_I64, flags: 0, d: op.d, a: op.a, b: 0 });
            out.push(Op { code: OP_COPY, ty: TY_I64, flags: 0, d: op.d + 8, a: op.a + 8, b: 0 });
            expanded += 1;
        } else {
            out.push(op);
        }
    }
    remap[len] = out.len() as u32;

    if expanded == 0 {
        return changed_in_place.then_some(len);
    }
    let new_len = out.len();
    debug_assert!(new_len <= cap);
    ops[..new_len].copy_from_slice(&out);
    for b in fn_block_ops.iter_mut() {
        let raw = *b as usize;
        if raw >= fn_start && raw <= fn_start + len {
            *b = (fn_start + remap[raw - fn_start] as usize) as u32;
        }
    }
    Some(new_len)
}

/// Sub-pass 1B: Promote SSA `OP_FRAMEADDR` (+ `OP_COPY`/`OP_ADDI` chains) feeding `OP_LOAD`/`OP_STORE`/`OP_MEMCPY`
/// directly into `OP_COPY` on `[sp + base + off]`, then backward-DCE dead pointer chains and non-escaping `OP_FRAMEADDR`s.
///
/// Soundness invariants:
/// - Only targets `Base::Fr` offsets strictly below `scalar_lim` (`far_base` when `Base::Far` is present, else `ops[0].a`),
///   never crossing into `Base::Far` so `compact_clean_scalar_slots` stays 100% consistent.
/// - Only tracks pointer slots `p` that are 8-byte aligned, written ONCE in the entire function (`writes[p] == 1`),
///   never accessed at non-8B widths, never touched by `OP_COPYN`, and never overlapped by any `OP_FRAMEADDR`.
/// - Only deletes `OP_FRAMEADDR`/`OP_ADDI`/`OP_COPY` when its pointer slot has **0 remaining reads** across the
///   entire function (because all `Base::Fr` objects are `<= 32` B and Pass A/GVN poison 32 B per surviving `OP_FRAMEADDR`).
pub fn promote_non_escaping_frameaddr(ops: &mut [Op], scalar_lim: u32) -> bool {
    let len = ops.len();
    if len <= 2 || ops[0].code != OP_PROLOGUE || ops[0].a == 0 {
        return false;
    }
    let lim = scalar_lim.min(ops[0].a).min(32768);
    if lim == 0 {
        return false;
    }
    if !ops[1..len]
        .iter()
        .any(|o| o.code == OP_FRAMEADDR && o.ty == TY_PTR && (o.flags & 7) == 0 && o.a < lim)
    {
        return false;
    }
    SROA_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        promote_non_escaping_frameaddr_with(ops, lim, &mut sc)
    })
}

fn promote_non_escaping_frameaddr_with(ops: &mut [Op], lim: u32, sc: &mut SroaScratch) -> bool {
    let len = ops.len();
    let lim_usize = lim as usize;

    // 1. Identify clean single-write (SSA) 8-byte pointer slots that are never aliased themselves.
    //    - `bad_temp`: non-8B overlap, `OP_COPYN` overlap, or an `OP_FRAMEADDR` pointing directly into `[p, p + 8)`.
    //      Applies to compiler-synthesized `OP_FRAMEADDR.d` and `OP_ADDI.d` temporaries (which are never struct fields
    //      at an interior offset of another local, even when allocated right after a 4/8 B local whose address is taken).
    //    - `bad_copy`: also poisoned across `[fa.a, fa.a + 32)` for any `OP_FRAMEADDR` so an `OP_COPY` into a struct
    //      field whose enclosing aggregate escaped via `OP_FRAMEADDR` is never falsely assumed SSA-immutable.
    sc.writes.clear();
    sc.writes.resize(lim_usize, 0);
    sc.bad_temp.clear();
    sc.bad_temp.resize(lim_usize, false);
    sc.bad_copy.clear();
    sc.bad_copy.resize(lim_usize, false);
    let writes = &mut sc.writes;
    let bad_temp = &mut sc.bad_temp;
    let bad_copy = &mut sc.bad_copy;
    let mark_bad = |bad: &mut [bool], lo: usize, n: usize| {
        let hi = lo.saturating_add(n).min(bad.len());
        for b in &mut bad[lo.min(hi)..hi] {
            *b = true;
        }
    };

    for op in &ops[1..len] {
        match op.code {
            OP_FRAMEADDR => {
                mark_bad(bad_temp, op.a as usize, 1);
                mark_bad(bad_copy, op.a as usize, 64);
            }
            OP_COPYN => {
                let n = op.b.max(1) as usize;
                mark_bad(bad_temp, op.d as usize, n);
                mark_bad(bad_temp, op.a as usize, n);
                mark_bad(bad_copy, op.d as usize, n);
                mark_bad(bad_copy, op.a as usize, n);
            }
            _ => {}
        }
        let (acc, n) = op_accesses(op);
        for a in &acc[..n] {
            let off = slot_of(op, a.field) as usize;
            let asz = a.size as usize;
            if off >= lim_usize {
                continue;
            }
            if asz != 8 || (off & 7) != 0 || off + 8 > lim_usize {
                mark_bad(bad_temp, off, asz.max(1));
                mark_bad(bad_copy, off, asz.max(1));
                continue;
            }
            if !a.input {
                writes[off] = writes[off].saturating_add(1);
            }
        }
    }

    let is_ssa_ptr = |s: u32, writes: &[u16], bad: &[bool]| -> bool {
        let i = s as usize;
        i + 8 <= lim_usize && (i & 7) == 0 && writes[i] == 1 && !bad[i..i + 8].iter().any(|&b| b)
    };

    // 2. Seed known constant frame offsets + root `OP_FRAMEADDR` id, then propagate through `OP_COPY` and `OP_ADDI`.
    sc.ptr_off.clear();
    sc.ptr_off.resize(lim_usize, u32::MAX);
    sc.ptr_root.clear();
    sc.ptr_root.resize(lim_usize, u32::MAX);
    let ptr_off = &mut sc.ptr_off;
    let ptr_root = &mut sc.ptr_root;
    let mut roots: Vec<(usize, u32)> = Vec::new();
    let mut untracked_fa: Vec<u32> = Vec::new();
    for (i, op) in ops.iter().enumerate().take(len).skip(1) {
        if op.code == OP_FRAMEADDR {
            if op.ty == TY_PTR
                && (op.flags & 7) == 0
                && op.a < lim
                && is_ssa_ptr(op.d, &writes, &bad_temp)
            {
                let rid = roots.len() as u32;
                roots.push((i, op.a));
                ptr_off[op.d as usize] = op.a;
                ptr_root[op.d as usize] = rid;
            } else {
                untracked_fa.push(op.a);
            }
        }
    }
    if roots.is_empty() {
        return false;
    }

    for _ in 0..8 {
        let mut grew = false;
        for op in &ops[1..len] {
            match op.code {
                OP_COPY if matches!(op.ty, TY_I64 | TY_PTR) && (op.flags & 7) == 0 => {
                    let src = op.a as usize;
                    let dst = op.d as usize;
                    if src < lim_usize
                        && ptr_off[src] != u32::MAX
                        && is_ssa_ptr(op.d, &writes, &bad_copy)
                        && ptr_off[dst] == u32::MAX
                    {
                        ptr_off[dst] = ptr_off[src];
                        ptr_root[dst] = ptr_root[src];
                        grew = true;
                    }
                }
                OP_ADDI if matches!(op.ty, TY_I64 | TY_PTR) && (op.flags & 7) == 0 => {
                    let src = op.a as usize;
                    let dst = op.d as usize;
                    if src < lim_usize
                        && ptr_off[src] != u32::MAX
                        && is_ssa_ptr(op.d, &writes, &bad_temp)
                        && ptr_off[dst] == u32::MAX
                        && let Some(new_off) = ptr_off[src].checked_add(op.b)
                        && new_off < lim
                    {
                        ptr_off[dst] = new_off;
                        ptr_root[dst] = ptr_root[src];
                        grew = true;
                    }
                }
                _ => {}
            }
        }
        if !grew {
            break;
        }
    }

    // 2.5. Strict whole-tree non-escape analysis per root `OP_FRAMEADDR`.
    //      A root is promotable ONLY if 100% of uses of EVERY pointer slot in its derived tree are promotable
    //      (`OP_COPY`/`OP_ADDI` into the same tree, aligned direct-reach `OP_LOAD`/`OP_STORE`, or small `OP_MEMCPY`),
    //      so an escaping `OP_FRAMEADDR` (e.g. `&mut big_struct` passed to a call) is NEVER partially rewritten!
    let mut root_escaped = vec![false; roots.len()];
    let mut root_bounds = vec![(u32::MAX, 0u32); roots.len()];
    let note_target = |bounds: &mut [(u32, u32)], rid: usize, lo: u32, hi: u32| {
        bounds[rid].0 = bounds[rid].0.min(lo);
        bounds[rid].1 = bounds[rid].1.max(hi);
    };

    for op in &ops[1..len] {
        if op.code == OP_NOP {
            continue;
        }
        let (acc, n) = op_accesses(op);
        let mut touches_tracked = false;
        for a in &acc[..n] {
            if a.input {
                let s = slot_of(op, a.field) as usize;
                if s < lim_usize && ptr_root[s] != u32::MAX {
                    touches_tracked = true;
                    break;
                }
            }
        }
        if !touches_tracked {
            continue;
        }
        let mark_all_inputs_escaped = |op: &Op, acc: &[crate::peephole::classify::Access], root_escaped: &mut [bool]| {
            for a in acc {
                if a.input {
                    let s = slot_of(op, a.field) as usize;
                    if s < lim_usize && ptr_root[s] != u32::MAX {
                        root_escaped[ptr_root[s] as usize] = true;
                    }
                }
            }
        };
        match op.code {
            OP_COPY if matches!(op.ty, TY_I64 | TY_PTR) && (op.flags & 7) == 0 => {
                let src = op.a as usize;
                let dst = op.d as usize;
                if src < lim_usize && ptr_root[src] != u32::MAX {
                    let rid = ptr_root[src];
                    if !(dst < lim_usize && ptr_root[dst] == rid) {
                        root_escaped[rid as usize] = true;
                    }
                }
            }
            OP_ADDI if matches!(op.ty, TY_I64 | TY_PTR) && (op.flags & 7) == 0 => {
                let src = op.a as usize;
                let dst = op.d as usize;
                if src < lim_usize && ptr_root[src] != u32::MAX {
                    let rid = ptr_root[src];
                    if !(dst < lim_usize && ptr_root[dst] == rid) {
                        root_escaped[rid as usize] = true;
                    }
                }
            }
            OP_LOAD if (op.flags & 7) == 0 && is_copy_scalar_ty(op.ty) => {
                let p = op.a as usize;
                let rid = ptr_root[p] as usize;
                let sz = tsz(op.ty);
                if let Some(target) = ptr_off[p].checked_add(op.b)
                    && direct_slot_ok(target, sz, lim)
                    && direct_slot_ok(op.d, sz, lim)
                {
                    note_target(&mut root_bounds, rid, target, target + sz);
                } else {
                    root_escaped[rid] = true;
                }
            }
            OP_STORE if (op.flags & 7) == 0 && is_copy_scalar_ty(op.ty) => {
                // If a tracked pointer is stored as the *value* (`op.a`), that pointer escapes to memory!
                let val = op.a as usize;
                if val < lim_usize && ptr_root[val] != u32::MAX {
                    root_escaped[ptr_root[val] as usize] = true;
                }
                let p = op.d as usize;
                if p < lim_usize && ptr_root[p] != u32::MAX {
                    let rid = ptr_root[p] as usize;
                    let sz = tsz(op.ty);
                    if let Some(target) = ptr_off[p].checked_add(op.b)
                        && direct_slot_ok(target, sz, lim)
                        && direct_slot_ok(op.a, sz, lim)
                        && op.a != op.d
                    {
                        note_target(&mut root_bounds, rid, target, target + sz);
                    } else {
                        root_escaped[rid] = true;
                    }
                }
            }
            OP_MEMCPY if (op.flags & 7) == 0 => {
                let n = op.b;
                if n != 0 {
                    let ok_sz = scalar_int_ty(n).is_some();
                    let d_idx = op.d as usize;
                    let a_idx = op.a as usize;
                    let d_rid = (d_idx < lim_usize).then(|| ptr_root[d_idx]).filter(|&r| r != u32::MAX);
                    let a_rid = (a_idx < lim_usize).then(|| ptr_root[a_idx]).filter(|&r| r != u32::MAX);
                    if let Some(rid) = d_rid {
                        if ok_sz && direct_slot_ok(ptr_off[d_idx], n, lim) {
                            note_target(&mut root_bounds, rid as usize, ptr_off[d_idx], ptr_off[d_idx] + n);
                        } else {
                            root_escaped[rid as usize] = true;
                        }
                    }
                    if let Some(rid) = a_rid {
                        if ok_sz && direct_slot_ok(ptr_off[a_idx], n, lim) {
                            note_target(&mut root_bounds, rid as usize, ptr_off[a_idx], ptr_off[a_idx] + n);
                        } else {
                            root_escaped[rid as usize] = true;
                        }
                    }
                }
            }
            _ => mark_all_inputs_escaped(op, &acc[..n], &mut root_escaped),
        }
    }

    // Reject any root whose promoted target range overlaps any surviving escaping `OP_FRAMEADDR` `[esc_a, esc_a + 64)`.
    let mut esc_ranges: Vec<(u32, u32)> = Vec::new();
    for &a in &untracked_fa {
        esc_ranges.push((a, a.saturating_add(64)));
    }
    for (rid, &(_, a)) in roots.iter().enumerate() {
        if root_escaped[rid] {
            esc_ranges.push((a, a.saturating_add(64)));
        }
    }
    if !esc_ranges.is_empty() {
        for (rid, &(lo, hi)) in root_bounds.iter().enumerate() {
            if !root_escaped[rid] && lo < hi {
                if esc_ranges.iter().any(|&(elo, ehi)| lo < ehi && elo < hi) {
                    root_escaped[rid] = true;
                }
            }
        }
    }
    if root_escaped.iter().all(|&e| e) {
        return false;
    }

    // Clear `ptr_off` for all escaped roots so Step 3 & Step 4 touch strictly 100% non-escaping roots.
    for s in 0..lim_usize {
        let rid = ptr_root[s];
        if rid != u32::MAX && root_escaped[rid as usize] {
            ptr_off[s] = u32::MAX;
            ptr_root[s] = u32::MAX;
        }
    }

    // 3. Rewrite `OP_LOAD`, `OP_STORE`, and small `OP_MEMCPY` through known frame pointers into direct scalar ops.
    let mut changed = false;
    for op in &mut ops[1..len] {
        match op.code {
            OP_LOAD if (op.flags & 7) == 0 && is_copy_scalar_ty(op.ty) => {
                let p = op.a as usize;
                if p < lim_usize && ptr_off[p] != u32::MAX {
                    let sz = tsz(op.ty);
                    if let Some(target) = ptr_off[p].checked_add(op.b)
                        && direct_slot_ok(target, sz, lim)
                        && direct_slot_ok(op.d, sz, lim)
                    {
                        *op = if op.d == target {
                            NOP
                        } else {
                            Op { code: OP_COPY, ty: op.ty, flags: 0, d: op.d, a: target, b: 0 }
                        };
                        changed = true;
                    }
                }
            }
            OP_STORE if (op.flags & 7) == 0 && is_copy_scalar_ty(op.ty) => {
                let p = op.d as usize;
                if p < lim_usize && ptr_off[p] != u32::MAX {
                    let sz = tsz(op.ty);
                    if let Some(target) = ptr_off[p].checked_add(op.b)
                        && direct_slot_ok(target, sz, lim)
                        && direct_slot_ok(op.a, sz, lim)
                    {
                        *op = if target == op.a {
                            NOP
                        } else {
                            Op { code: OP_COPY, ty: op.ty, flags: 0, d: target, a: op.a, b: 0 }
                        };
                        changed = true;
                    }
                }
            }
            OP_MEMCPY if (op.flags & 7) == 0 => {
                let n = op.b;
                if n == 0 {
                    *op = NOP;
                    changed = true;
                    continue;
                }
                let Some(ty) = scalar_int_ty(n) else { continue };
                let dp = (op.d as usize)
                    .lt(&lim_usize)
                    .then(|| ptr_off[op.d as usize])
                    .filter(|&o| o != u32::MAX && direct_slot_ok(o, n, lim));
                let sp = (op.a as usize)
                    .lt(&lim_usize)
                    .then(|| ptr_off[op.a as usize])
                    .filter(|&o| o != u32::MAX && direct_slot_ok(o, n, lim));
                match (dp, sp) {
                    (Some(d_off), Some(s_off)) => {
                        *op = if d_off == s_off {
                            NOP
                        } else {
                            Op { code: OP_COPY, ty, flags: 0, d: d_off, a: s_off, b: 0 }
                        };
                        changed = true;
                    }
                    (Some(d_off), None) => {
                        *op = Op { code: OP_LOAD, ty, flags: 0, d: d_off, a: op.a, b: 0 };
                        changed = true;
                    }
                    (None, Some(s_off)) => {
                        *op = Op { code: OP_STORE, ty, flags: 0, d: op.d, a: s_off, b: 0 };
                        changed = true;
                    }
                    (None, None) => {}
                }
            }
            _ => {}
        }
    }

    // 4. Backward DCE of dead tracked pointer chains (`OP_COPY`, `OP_ADDI`, and root `OP_FRAMEADDR`).
    sc.reads.clear();
    sc.reads.resize(lim_usize, 0);
    let reads = &mut sc.reads;
    for op in &ops[1..len] {
        if op.code == OP_NOP {
            continue;
        }
        let (acc, n) = op_accesses(op);
        for a in &acc[..n] {
            if a.input {
                let s = slot_of(op, a.field) as usize;
                if s < lim_usize {
                    reads[s] = reads[s].saturating_add(1);
                }
            }
        }
    }

    loop {
        let mut killed = false;
        for i in (1..len).rev() {
            let op = ops[i];
            if !matches!(op.code, OP_FRAMEADDR | OP_COPY | OP_ADDI) {
                continue;
            }
            let d = op.d as usize;
            if d < lim_usize && ptr_off[d] != u32::MAX && reads[d] == 0 {
                if matches!(op.code, OP_COPY | OP_ADDI) {
                    let s = op.a as usize;
                    if s < lim_usize {
                        reads[s] = reads[s].saturating_sub(1);
                    }
                }
                ops[i] = NOP;
                ptr_off[d] = u32::MAX;
                killed = true;
                changed = true;
            }
        }
        if !killed {
            break;
        }
    }

    changed
}

/// Sub-pass 1C: Lightweight intra-BB + entry-BB0 SSA copy propagation and backward pure-scalar DCE.
///
/// Cleans up copy chains exposed by SROA, GVN, LICM, and unrolling so downstream `peephole` Pass D2
/// (`x19..x26` pinning) and Pass F (`x12..x15` caching) operate on minimal clean scalar slots.
pub fn copy_prop_and_dce(ops: &mut [Op], fn_block_ops: &[u32], fn_start: usize) -> bool {
    if ops.len() <= 2 {
        return false;
    }
    SROA_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        copy_prop_and_dce_with(ops, fn_block_ops, fn_start, &mut sc)
    })
}

fn copy_prop_and_dce_with(ops: &mut [Op], fn_block_ops: &[u32], fn_start: usize, sc: &mut SroaScratch) -> bool {
    let len = ops.len();
    let slots = SlotInfo::analyze(ops);
    let cap = slots.sz.len();
    if cap == 0 {
        return false;
    }

    // Mark BB heads (including targets and fallthroughs after terminators).
    sc.is_head.clear();
    sc.is_head.resize(len, false);
    let is_head = &mut sc.is_head;
    is_head[1] = true;
    for &raw in fn_block_ops {
        let r = raw as usize;
        if r > fn_start && r < fn_start + len {
            is_head[r - fn_start] = true;
        }
    }
    for i in 1..len.saturating_sub(1) {
        if ends_bb(ops[i].code) {
            is_head[i + 1] = true;
        }
    }

    // Identify clean SSA slots defined in entry BB0 (`OP_PARAM` / `OP_CONST` / `OP_GLOBALADDR` / `OP_FUNCADDR`),
    // which execute strictly once at function entry and can never be overwritten across loop backedges.
    sc.bb0_ssa.clear();
    sc.bb0_ssa.resize(cap, false);
    let bb0_ssa = &mut sc.bb0_ssa;
    let entry_is_target = fn_block_ops.iter().any(|&raw| raw as usize == fn_start + 1);
    if !entry_is_target {
        for i in 1..len {
            if i > 1 && is_head[i] {
                break;
            }
            let op = ops[i];
            if matches!(op.code, OP_PARAM | OP_CONST | OP_GLOBALADDR | OP_FUNCADDR)
                && slots.is_ssa(op.d)
                && (op.d as usize) < cap
            {
                bb0_ssa[op.d as usize] = true;
            }
        }
    }

    // Persistent SSA alias table for copies from immutable entry-BB0 SSA slots (`d = copy a` where both SSA and `a` in BB0).
    sc.global_alias.clear();
    sc.global_alias.resize(cap, u32::MAX);
    let global_alias = &mut sc.global_alias;
    let mut changed = false;

    // Intra-BB active copy map: `bb_alias[d] = src`, tracked via `active` list for O(active) reset/invalidation.
    sc.bb_alias.clear();
    sc.bb_alias.resize(cap, u32::MAX);
    let bb_alias = &mut sc.bb_alias;
    sc.active.clear();
    let active = &mut sc.active;
    let clear_bb = |bb_alias: &mut [u32], active: &mut Vec<u32>| {
        for &d in active.iter() {
            bb_alias[d as usize] = u32::MAX;
        }
        active.clear();
    };
    let invalidate = |slot: u32, bb_alias: &mut [u32], active: &mut Vec<u32>| {
        let mut i = 0;
        while i < active.len() {
            let d = active[i];
            if d == slot || bb_alias[d as usize] == slot {
                bb_alias[d as usize] = u32::MAX;
                active.swap_remove(i);
            } else {
                i += 1;
            }
        }
    };

    for i in 1..len {
        if is_head[i] {
            clear_bb(bb_alias, active);
        }
        let op = ops[i];
        if op.code == OP_NOP {
            continue;
        }
        if op.code == OP_COPY && op.d == op.a {
            ops[i] = NOP;
            changed = true;
            continue;
        }

        // 1. Rewrite input operands through active intra-BB or entry-BB0 SSA copy aliases.
        let (acc, n) = op_accesses(&ops[i]);
        for a in &acc[..n] {
            if !a.input {
                continue;
            }
            // Never rewrite multi-slot pair operands (`OP_SELECT sub=0 .b`, `OP_MADD`/`OP_MSUB .a`, `OP_ATOMIC_CAS .b`).
            if (op.code == OP_SELECT && (op.flags & 7) == 0 && a.field == 2)
                || (matches!(op.code, OP_MADD | OP_MSUB) && a.field == 1)
                || (op.code == OP_ATOMIC_CAS && a.field == 2)
            {
                continue;
            }
            let cur = slot_of(&ops[i], a.field);
            let ci = cur as usize;
            if ci >= cap || slots.sz[ci] != a.size || a.size == 0 || a.size > 8 || !a.size.is_power_of_two() {
                continue;
            }
            let repl = if bb_alias[ci] != u32::MAX {
                bb_alias[ci]
            } else if global_alias[ci] != u32::MAX {
                global_alias[ci]
            } else {
                u32::MAX
            };
            if repl != u32::MAX
                && repl != cur
                && (repl as usize) < cap
                && slots.sz[repl as usize] == a.size
                && repl.is_multiple_of(a.size as u32)
                && repl.saturating_add(a.size as u32) <= a.lim()
            {
                *slot_mut(&mut ops[i], a.field) = repl;
                changed = true;
            }
        }

        // Self-copy newly exposed by substitution (`d = copy d`).
        if ops[i].code == OP_COPY && ops[i].d == ops[i].a {
            ops[i] = NOP;
            changed = true;
            continue;
        }

        // 2. Update alias state on writes / calls.
        let op = ops[i];
        if matches!(op.code, OP_CALL | OP_CALLIND | OP_CALLEXT | OP_TLSADDR | OP_INSN | OP_RAW_A64) {
            clear_bb(bb_alias, active);
            continue;
        }
        let (acc2, n2) = op_accesses(&op);
        for a in &acc2[..n2] {
            if !a.input {
                let w = slot_of(&op, a.field);
                if (w as usize) < cap {
                    invalidate(w, bb_alias, active);
                }
            }
        }
        if op.code == OP_COPY
            && (op.flags & 7) == 0
            && is_copy_scalar_ty(op.ty)
            && op.d != op.a
            && (op.d as usize) < cap
            && (op.a as usize) < cap
        {
            let sz = tsz(op.ty) as u8;
            if slots.sz[op.d as usize] == sz && slots.sz[op.a as usize] == sz {
                // Chase through any existing alias so `a` is the root.
                let root = if bb_alias[op.a as usize] != u32::MAX {
                    bb_alias[op.a as usize]
                } else if global_alias[op.a as usize] != u32::MAX {
                    global_alias[op.a as usize]
                } else {
                    op.a
                };
                if root != op.d {
                    if bb_alias[op.d as usize] == u32::MAX {
                        active.push(op.d);
                    }
                    bb_alias[op.d as usize] = root;
                    if slots.is_ssa(op.d) && (root as usize) < cap && bb0_ssa[root as usize] {
                        global_alias[op.d as usize] = root;
                    }
                }
            }
        }
    }

    // 3. Recompute exact read counts and run backward pure-scalar DCE (eliminates dead copies & dead temps).
    sc.reads.clear();
    sc.reads.resize(cap, 0);
    let reads = &mut sc.reads;
    for op in &ops[1..len] {
        if op.code == OP_NOP {
            continue;
        }
        let (acc, n) = op_accesses(op);
        for a in &acc[..n] {
            if a.input {
                let s = slot_of(op, a.field) as usize;
                if s < cap {
                    reads[s] = reads[s].saturating_add(1);
                }
            }
        }
    }

    for i in (1..len).rev() {
        let op = ops[i];
        if op.code == OP_NOP || !is_pure_scalar_def(&op) {
            continue;
        }
        let d = op.d as usize;
        if d < cap && slots.sz[d] != 0 && reads[d] == 0 {
            let (acc, n) = op_accesses(&op);
            for a in &acc[..n] {
                if a.input {
                    let s = slot_of(&op, a.field) as usize;
                    if s < cap {
                        reads[s] = reads[s].saturating_sub(1);
                    }
                }
            }
            ops[i] = NOP;
            changed = true;
        }
    }

    changed
}

/// Runs the full SROA front-end (`scalarize_copyn` -> `promote_non_escaping_frameaddr` -> `copy_prop_and_dce`),
/// with a second `OP_COPYN(16)` pass once compaction frees op capacity inside `fops[..cap]`.
pub fn run_sroa(
    fops: &mut [Op],
    len: usize,
    fn_block_ops: &mut [u32],
    fn_start: usize,
    scalar_lim: u32,
) -> (usize, bool) {
    let cap = fops.len();
    if len <= 2 || fops[1..len].iter().any(|o| matches!(o.code, OP_INSN | OP_RAW_A64)) {
        return (len, false);
    }
    let mut cur_len = len;
    let mut any = false;

    if let Some(nl) = scalarize_copyn(fops, cur_len, cap, fn_block_ops, fn_start) {
        cur_len = nl;
        any = true;
    }
    let promoted_fa = promote_non_escaping_frameaddr(&mut fops[..cur_len], scalar_lim);
    if promoted_fa {
        any = true;
    }
    if copy_prop_and_dce(&mut fops[..cur_len], fn_block_ops, fn_start) {
        any = true;
    }
    if any {
        cur_len = super::compact_nops(fops, cur_len, fn_block_ops, fn_start);
    }

    // Second sweep: only re-run if compaction freed slack for `OP_COPYN(len = 16)` OR round 1 actually promoted an
    // outer `OP_FRAMEADDR` exposing a nested `&&T` / `&mut &mut T` pointer copy (avoids re-scanning escaping
    // `OP_FRAMEADDR`s that round 1 already rejected).
    let want_copyn16 = cur_len < cap && fops[1..cur_len].iter().any(|o| o.code == OP_COPYN && o.b == 16);
    let want_nested_fa = promoted_fa && fops[1..cur_len].iter().any(|o| o.code == OP_FRAMEADDR);
    if any && (want_copyn16 || want_nested_fa) {
        let mut round2 = false;
        if want_copyn16 && let Some(nl) = scalarize_copyn(fops, cur_len, cap, fn_block_ops, fn_start) {
            cur_len = nl;
            round2 = true;
        }
        if (round2 || want_nested_fa) && promote_non_escaping_frameaddr(&mut fops[..cur_len], scalar_lim) {
            round2 = true;
        }
        if round2 {
            let _ = copy_prop_and_dce(&mut fops[..cur_len], fn_block_ops, fn_start);
            cur_len = super::compact_nops(fops, cur_len, fn_block_ops, fn_start);
        }
    }

    (cur_len, any)
}
