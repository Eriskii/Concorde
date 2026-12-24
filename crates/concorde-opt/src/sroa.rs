//! Scalar Replacement of Aggregates (SROA) on [`SsaFn`] stack slots.
//!
//! Runs in four clean phases:
//! 1. **Direct `StackAddr` dereference rewriting**: traces `StackAddr` through `Copy`, `Bitcast`, `IntBinImm(Add/Sub)`,
//!    and constant `PtrIdx`/`IntBin(Add)`, rewriting constant-offset `Load`/`Store`/`MemCpy` into direct
//!    `SlotLoad`/`SlotStore`/`SlotCopy`, then DCEs unused address computations so non-escaping borrows vanish.
//! 2. **Boundary-aware `SlotCopy` scalarization**: expands non-overlapping `SlotCopy` up to 128 B into field-aligned
//!    `SlotLoad`+`SlotStore` pairs (splitting at actual accessed field offsets so `Option<T>` / `Result` / structs
//!    align cleanly without mixed-width conflicts).
//! 3. **Mixed-width `SlotLoad`/`SlotStore` decomposition**: decomposes wide integer/pointer/float accesses spanning
//!    finer sub-fields (e.g. `I64` over `2×I32` `Span`/`DefId`/`Option<u32>`, or `I32` over `2×I16`/`I8`s) into
//!    shifted/OR'd sub-loads and truncated sub-stores so every sub-field becomes an independent scalar slot.
//! 4. **Exact escape analysis & aggregate slot splitting**: marks genuinely escaping `StackSlot`s and splits every
//!    clean scalar field strictly below `min_esc_off` (or anywhere in non-escaping slots) into its own scalar
//!    `StackSlot` ready for `mem2reg` SSA promotion.

use concorde_cpu::FxMap;

use crate::attrs::FnAttrs;
use crate::ir::*;
use crate::mem_opt;

/// Maximum byte length of a non-overlapping `SlotCopy` eligible for scalarization.
const MAX_SCALARIZE_COPY_BYTES: u32 = 128;
/// Maximum byte length of an overlapping `SlotCopy` or one-sided `MemCpy` (`slot <-> ptr`) eligible for scalarization.
const MAX_SCALARIZE_MEMCPY_BYTES: u32 = 64;
/// Maximum number of scalar load+store pairs emitted per scalarized `SlotCopy`.
const MAX_SCALARIZE_CHUNKS: usize = 24;
/// Maximum number of scalar load+store pairs emitted per scalarized one-sided `MemCpy`.
const MAX_SCALARIZE_MEMCPY_CHUNKS: usize = 16;

/// Runs SROA on `f`. Returns the number of newly created scalar slots (or scalarized/promoted ops).
pub fn run(f: &mut SsaFn) -> usize {
    run_with_attrs(f, None)
}

/// Runs SROA on `f`, invoking `mem_opt::elide_copies(f, attrs)` right between Phase 1 (`StackAddr` deref
/// rewriting) and Phase 2 (`SlotCopy`/`MemCpy` scalarization) so temporary `33..=128 B` stack bounces
/// (`src -> local_slot -> dst`, e.g. `middle::Arena::alloc` 56B `Predicate` / 64B `TyKind`) collapse to a single
/// direct copy BEFORE scalarization can shred them into scalar loads/stores.
pub fn run_with_attrs(f: &mut SsaFn, attrs: Option<&[FnAttrs]>) -> usize {
    crate::check::pass(f, "sroa", |f| run_with_attrs_pass(f, attrs))
}

fn run_with_attrs_pass(f: &mut SsaFn, attrs: Option<&[FnAttrs]>) -> usize {
    if f.slots.is_empty() || f.blocks.is_empty() {
        return 0;
    }

    let mut progress = 0usize;
    let (p1, mut ptr_origin) = rewrite_stack_addr_derefs(f);
    progress += p1;
    if mem_opt::elide_copies(f, attrs) {
        progress += 1;
        let (p1b, po2) = rewrite_stack_addr_derefs(f);
        progress += p1b;
        if p1b == 0 {
            dce_dead_pure_addr_ops(f, &po2);
        }
        ptr_origin = po2;
    }
    progress += scalarize_slot_copies(f, &ptr_origin);
    progress += decompose_mixed_width_slots(f);
    progress += split_aggregate_slots(f);
    progress
}

/// Phase 1: Rewrites `Load`/`Store`/`MemCpy` through constant-offset `StackAddr` pointer trees (including
/// intra-block `SlotStore` -> `SlotLoad` pointer temps emitted by `lift.rs`) into direct
/// `SlotLoad`/`SlotStore`/`SlotCopy`, then eliminates dead pointer-temp stores and dead address calculations.
fn rewrite_stack_addr_derefs(f: &mut SsaFn) -> (usize, Vec<Option<(SlotId, i64)>>) {
    if !f.blocks.iter().any(|b| b.insts.iter().any(|i| matches!(i, Inst::StackAddr { .. }))) {
        return (0, Vec::new());
    }
    let nv = f.val_ty.len();
    let mut const_val: Vec<Option<u64>> = vec![None; nv];
    let mut ptr_origin: Vec<Option<(SlotId, i64)>> = vec![None; nv];

    // Collect constant values + `StackAddr`-derived pointer origins AND rewrite `Load`/`Store`/`LoadIdx`/`StoreIdx`/`MemCpy`
    // inline in RPO order, propagating `slot_ptr`/`slot_const` across single-predecessor non-lpad edges AND across
    // loops/multi-pred merges via single-write dominated slot forwarding (`LockGuard`/`RawTable::find`/`Option<&T>`).
    let (dom, preds) = DomTree::compute_with_preds(f);
    let rpo = &dom.rpo;
    let nb = f.blocks.len();
    let ns = f.slots.len();
    let mut is_lpad = vec![false; nb];
    let mut min_addr_off = vec![u32::MAX; ns];
    let mut slot_has_copy_dst = vec![false; ns];
    let mut slot_store_ranges: Vec<Vec<(u32, u32)>> = vec![Vec::new(); ns];
    let mut has_neg_ptr_off = false;
    for &bb in rpo {
        let bi = bb.index();
        for inst in &f.blocks[bi].insts {
            match *inst {
                Inst::Call(ref ci) => {
                    if let Some(lp) = ci.lpad {
                        is_lpad[lp.index()] = true;
                    }
                }
                Inst::StackAddr { slot, off, .. } => {
                    let si = slot.index();
                    let eo = if off < 0 { 0 } else { off as u32 };
                    if eo < min_addr_off[si] {
                        min_addr_off[si] = eo;
                    }
                }
                Inst::SlotCopy { dst_slot, .. } => {
                    slot_has_copy_dst[dst_slot.index()] = true;
                }
                Inst::SlotStore { ty, slot, off, .. } => {
                    let si = slot.index();
                    if !slot_has_copy_dst[si] {
                        if slot_store_ranges[si].len() < 256 {
                            slot_store_ranges[si].push((off, off.saturating_add(ty.bytes())));
                        } else {
                            slot_has_copy_dst[si] = true;
                        }
                    }
                }
                Inst::Store { off, .. } if off < 0 => has_neg_ptr_off = true,
                Inst::IntBinImm { op: IntBinOp::Sub, .. } => has_neg_ptr_off = true,
                _ => {}
            }
        }
    }
    let is_sole_8b_write = |slot: SlotId, off: u32| -> bool {
        let si = slot.index();
        if slot_has_copy_dst[si] {
            return false;
        }
        let end = off.saturating_add(8);
        let safe_from_addr = if has_neg_ptr_off {
            min_addr_off[si] == u32::MAX
        } else {
            end <= min_addr_off[si]
        };
        if !safe_from_addr {
            return false;
        }
        let mut overlaps = 0u32;
        for &(lo, hi) in &slot_store_ranges[si] {
            if lo < end && off < hi {
                if lo != off || hi != end {
                    return false;
                }
                overlaps += 1;
                if overlaps > 1 {
                    return false;
                }
            }
        }
        overlaps == 1
    };

    let mut out_ptr: Vec<Option<FxMap<(u32, u32), (SlotId, i64)>>> = vec![None; nb];
    let mut out_const: Vec<Option<FxMap<(u32, u32), u64>>> = vec![None; nb];
    let mut sole_slot_ptr: FxMap<(u32, u32), (BlockId, usize, (SlotId, i64))> = FxMap::default();
    let mut sole_slot_const: FxMap<(u32, u32), (BlockId, usize, u64)> = FxMap::default();
    let mut visited = vec![false; nb];
    let mut slot_ptr: FxMap<(u32, u32), (SlotId, i64)> = FxMap::default();
    let mut slot_const: FxMap<(u32, u32), u64> = FxMap::default();
    let mut rewrites = 0usize;
    for &bb in rpo {
        let bi = bb.index();
        slot_ptr.clear();
        slot_const.clear();
        if bi != 0 && !is_lpad[bi] && preds[bi].len() == 1 {
            let pi = preds[bi][0].index();
            if visited[pi] {
                if let Some(m) = &out_ptr[pi] {
                    slot_ptr.clone_from(m);
                }
                if let Some(m) = &out_const[pi] {
                    slot_const.clone_from(m);
                }
            }
        }
        // Propagate uniform `ptr_origin` / `const_val` through `Phi`s (e.g. post-inline `&self`/`&mut acc` merges).
        for phi in &f.blocks[bb.index()].phis {
            let mut same_ptr: Option<(SlotId, i64)> = None;
            let mut ptr_ok = !phi.args.is_empty();
            let mut same_const: Option<u64> = None;
            let mut const_ok = !phi.args.is_empty();
            for &(_, av) in &phi.args {
                if av == phi.dst {
                    continue;
                }
                if ptr_ok {
                    match (same_ptr, ptr_origin[av.index()]) {
                        (None, Some(o)) => same_ptr = Some(o),
                        (Some(p), Some(o)) if p == o => {}
                        _ => ptr_ok = false,
                    }
                }
                if const_ok {
                    match (same_const, const_val[av.index()]) {
                        (None, Some(c)) => same_const = Some(c),
                        (Some(p), Some(c)) if p == c => {}
                        _ => const_ok = false,
                    }
                }
            }
            if ptr_ok
                && let Some(o) = same_ptr
            {
                ptr_origin[phi.dst.index()] = Some(o);
            }
            if const_ok
                && let Some(c) = same_const
            {
                const_val[phi.dst.index()] = Some(c);
            }
        }
        for (ii, inst) in f.blocks[bb.index()].insts.iter_mut().enumerate() {
            match *inst {
                Inst::Const { dst, val, .. } => {
                    const_val[dst.index()] = Some(val);
                }
                Inst::StackAddr { dst, slot, off } => {
                    ptr_origin[dst.index()] = Some((slot, off as i64));
                }
                Inst::Copy { dst, src, .. } | Inst::Bitcast { dst, src, .. } => {
                    if let Some(c) = const_val[src.index()] {
                        const_val[dst.index()] = Some(c);
                    }
                    if let Some(o) = ptr_origin[src.index()] {
                        ptr_origin[dst.index()] = Some(o);
                    }
                }
                Inst::Select { dst, tval, fval, .. } => {
                    if let (Some(o1), Some(o2)) = (ptr_origin[tval.index()], ptr_origin[fval.index()])
                        && o1 == o2
                    {
                        ptr_origin[dst.index()] = Some(o1);
                    }
                }
                Inst::SlotStore { ty, slot, off, val } => {
                    let lo = off;
                    let hi = off.saturating_add(ty.bytes());
                    slot_ptr.retain(|&(s, o), _| s != slot.0 || o + 8 <= lo || o >= hi);
                    slot_const.retain(|&(s, o), _| s != slot.0 || o + 8 <= lo || o >= hi);
                    if ty.bytes() == 8 {
                        let sole = is_sole_8b_write(slot, off);
                        if let Some(orig) = ptr_origin[val.index()] {
                            slot_ptr.insert((slot.0, off), orig);
                            if sole {
                                sole_slot_ptr.insert((slot.0, off), (bb, ii, orig));
                            }
                        }
                        if let Some(c) = const_val[val.index()] {
                            slot_const.insert((slot.0, off), c);
                            if sole {
                                sole_slot_const.insert((slot.0, off), (bb, ii, c));
                            }
                        }
                    }
                }
                Inst::SlotLoad { dst, ty, slot, off } => {
                    if ty.bytes() == 8 {
                        if let Some(&orig) = slot_ptr.get(&(slot.0, off)) {
                            ptr_origin[dst.index()] = Some(orig);
                        } else if let Some(&(w_bb, w_ii, orig)) = sole_slot_ptr.get(&(slot.0, off))
                            && ((w_bb == bb && w_ii < ii) || (w_bb != bb && dom.dominates(w_bb, bb)))
                        {
                            ptr_origin[dst.index()] = Some(orig);
                        }
                        if let Some(&c) = slot_const.get(&(slot.0, off)) {
                            const_val[dst.index()] = Some(c);
                        } else if let Some(&(w_bb, w_ii, c)) = sole_slot_const.get(&(slot.0, off))
                            && ((w_bb == bb && w_ii < ii) || (w_bb != bb && dom.dominates(w_bb, bb)))
                        {
                            const_val[dst.index()] = Some(c);
                        }
                    }
                }
                Inst::SlotCopy { dst_slot, dst_off, src_slot, src_off, len } => {
                    let slo = src_off;
                    let shi = src_off.saturating_add(len);
                    let snap_ptr: Vec<(u32, (SlotId, i64))> = slot_ptr
                        .iter()
                        .filter_map(|(&(s, o), &orig)| {
                            (s == src_slot.0 && o >= slo && o.saturating_add(8) <= shi)
                                .then_some((dst_off.saturating_add(o - slo), orig))
                        })
                        .collect();
                    let snap_const: Vec<(u32, u64)> = slot_const
                        .iter()
                        .filter_map(|(&(s, o), &c)| {
                            (s == src_slot.0 && o >= slo && o.saturating_add(8) <= shi)
                                .then_some((dst_off.saturating_add(o - slo), c))
                        })
                        .collect();
                    let lo = dst_off;
                    let hi = dst_off.saturating_add(len);
                    slot_ptr.retain(|&(s, o), _| s != dst_slot.0 || o + 8 <= lo || o >= hi);
                    slot_const.retain(|&(s, o), _| s != dst_slot.0 || o + 8 <= lo || o >= hi);
                    for (no, orig) in snap_ptr {
                        slot_ptr.insert((dst_slot.0, no), orig);
                    }
                    for (no, c) in snap_const {
                        slot_const.insert((dst_slot.0, no), c);
                    }
                }
                Inst::Load { dst, ty, ptr, off } => {
                    if let Some((slot, base)) = ptr_origin[ptr.index()]
                        && let Some(total) = base.checked_add(off as i64)
                        && total >= 0
                        && (total as u64).saturating_add(ty.bytes() as u64) <= f.slots[slot.index()].size as u64
                    {
                        let rel = total as u32;
                        *inst = Inst::SlotLoad { dst, ty, slot, off: rel };
                        rewrites += 1;
                        if ty.bytes() == 8 {
                            if let Some(&orig) = slot_ptr.get(&(slot.0, rel)) {
                                ptr_origin[dst.index()] = Some(orig);
                            } else if let Some(&(w_bb, w_ii, orig)) = sole_slot_ptr.get(&(slot.0, rel))
                                && ((w_bb == bb && w_ii < ii) || (w_bb != bb && dom.dominates(w_bb, bb)))
                            {
                                ptr_origin[dst.index()] = Some(orig);
                            }
                            if let Some(&c) = slot_const.get(&(slot.0, rel)) {
                                const_val[dst.index()] = Some(c);
                            } else if let Some(&(w_bb, w_ii, c)) = sole_slot_const.get(&(slot.0, rel))
                                && ((w_bb == bb && w_ii < ii) || (w_bb != bb && dom.dominates(w_bb, bb)))
                            {
                                const_val[dst.index()] = Some(c);
                            }
                        }
                    }
                }
                Inst::Store { ty, ptr, off, val } => {
                    if let Some((slot, base)) = ptr_origin[ptr.index()]
                        && let Some(total) = base.checked_add(off as i64)
                        && total >= 0
                        && (total as u64).saturating_add(ty.bytes() as u64) <= f.slots[slot.index()].size as u64
                    {
                        let rel = total as u32;
                        *inst = Inst::SlotStore { ty, slot, off: rel, val };
                        rewrites += 1;
                        let lo = rel;
                        let hi = rel.saturating_add(ty.bytes());
                        slot_ptr.retain(|&(s, o), _| s != slot.0 || o + 8 <= lo || o >= hi);
                        slot_const.retain(|&(s, o), _| s != slot.0 || o + 8 <= lo || o >= hi);
                        if ty.bytes() == 8 {
                            if let Some(orig) = ptr_origin[val.index()] {
                                slot_ptr.insert((slot.0, rel), orig);
                            }
                            if let Some(c) = const_val[val.index()] {
                                slot_const.insert((slot.0, rel), c);
                            }
                        }
                    } else {
                        slot_ptr.clear();
                        slot_const.clear();
                    }
                }
                Inst::MemCpy { dst, src, len } => {
                    if let Some((ds, doff)) = ptr_origin[dst.index()]
                        && let Some((ss, soff)) = ptr_origin[src.index()]
                        && doff >= 0
                        && soff >= 0
                        && (doff as u64).saturating_add(len as u64) <= f.slots[ds.index()].size as u64
                        && (soff as u64).saturating_add(len as u64) <= f.slots[ss.index()].size as u64
                    {
                        let drel = doff as u32;
                        let srel = soff as u32;
                        *inst = Inst::SlotCopy {
                            dst_slot: ds,
                            dst_off: drel,
                            src_slot: ss,
                            src_off: srel,
                            len,
                        };
                        rewrites += 1;
                        let shi = srel.saturating_add(len);
                        let snap_ptr: Vec<(u32, (SlotId, i64))> = slot_ptr
                            .iter()
                            .filter_map(|(&(s, o), &orig)| {
                                (s == ss.0 && o >= srel && o.saturating_add(8) <= shi)
                                    .then_some((drel.saturating_add(o - srel), orig))
                            })
                            .collect();
                        let snap_const: Vec<(u32, u64)> = slot_const
                            .iter()
                            .filter_map(|(&(s, o), &c)| {
                                (s == ss.0 && o >= srel && o.saturating_add(8) <= shi)
                                    .then_some((drel.saturating_add(o - srel), c))
                            })
                            .collect();
                        let hi = drel.saturating_add(len);
                        slot_ptr.retain(|&(s, o), _| s != ds.0 || o + 8 <= drel || o >= hi);
                        slot_const.retain(|&(s, o), _| s != ds.0 || o + 8 <= drel || o >= hi);
                        for (no, orig) in snap_ptr {
                            slot_ptr.insert((ds.0, no), orig);
                        }
                        for (no, c) in snap_const {
                            slot_const.insert((ds.0, no), c);
                        }
                    } else {
                        slot_ptr.clear();
                        slot_const.clear();
                    }
                }
                Inst::LoadIdx { dst, ty, base, idx, scale } => {
                    if let Some((slot, base_off)) = ptr_origin[base.index()]
                        && let Some(c) = const_val[idx.index()]
                        && let Some(delta) = (c as i64).checked_shl(scale as u32)
                        && let Some(total) = base_off.checked_add(delta)
                        && total >= 0
                        && (total as u64).saturating_add(ty.bytes() as u64) <= f.slots[slot.index()].size as u64
                    {
                        let rel = total as u32;
                        *inst = Inst::SlotLoad { dst, ty, slot, off: rel };
                        rewrites += 1;
                        if ty.bytes() == 8 {
                            if let Some(&orig) = slot_ptr.get(&(slot.0, rel)) {
                                ptr_origin[dst.index()] = Some(orig);
                            }
                            if let Some(&cv) = slot_const.get(&(slot.0, rel)) {
                                const_val[dst.index()] = Some(cv);
                            }
                        }
                    }
                }
                Inst::StoreIdx { ty, base, idx, scale, val } => {
                    if let Some((slot, base_off)) = ptr_origin[base.index()]
                        && let Some(c) = const_val[idx.index()]
                        && let Some(delta) = (c as i64).checked_shl(scale as u32)
                        && let Some(total) = base_off.checked_add(delta)
                        && total >= 0
                        && (total as u64).saturating_add(ty.bytes() as u64) <= f.slots[slot.index()].size as u64
                    {
                        let rel = total as u32;
                        *inst = Inst::SlotStore { ty, slot, off: rel, val };
                        rewrites += 1;
                        let lo = rel;
                        let hi = rel.saturating_add(ty.bytes());
                        slot_ptr.retain(|&(s, o), _| s != slot.0 || o + 8 <= lo || o >= hi);
                        slot_const.retain(|&(s, o), _| s != slot.0 || o + 8 <= lo || o >= hi);
                        if ty.bytes() == 8 {
                            if let Some(orig) = ptr_origin[val.index()] {
                                slot_ptr.insert((slot.0, rel), orig);
                            }
                            if let Some(cv) = const_val[val.index()] {
                                slot_const.insert((slot.0, rel), cv);
                            }
                        }
                    } else {
                        slot_ptr.clear();
                        slot_const.clear();
                    }
                }
                Inst::Call(_)
                | Inst::AtomicStore { .. }
                | Inst::AtomicRmw { .. }
                | Inst::AtomicCas { .. }
                | Inst::Fence { .. }
                | Inst::VecStore { .. } => {
                    slot_ptr.clear();
                    slot_const.clear();
                }
                Inst::IntBinImm { dst, op: IntBinOp::Add, lhs, imm, .. } => {
                    if let Some((slot, off)) = ptr_origin[lhs.index()]
                        && let Some(no) = off.checked_add(imm as i64)
                    {
                        ptr_origin[dst.index()] = Some((slot, no));
                    }
                }
                Inst::IntBinImm { dst, op: IntBinOp::Sub, lhs, imm, .. } => {
                    if let Some((slot, off)) = ptr_origin[lhs.index()]
                        && let Some(no) = off.checked_sub(imm as i64)
                    {
                        ptr_origin[dst.index()] = Some((slot, no));
                    }
                }
                Inst::IntBin { dst, op: IntBinOp::Add, lhs, rhs, .. } => {
                    if let Some((slot, off)) = ptr_origin[lhs.index()]
                        && let Some(c) = const_val[rhs.index()]
                        && let Some(no) = off.checked_add(c as i64)
                    {
                        ptr_origin[dst.index()] = Some((slot, no));
                    } else if let Some((slot, off)) = ptr_origin[rhs.index()]
                        && let Some(c) = const_val[lhs.index()]
                        && let Some(no) = off.checked_add(c as i64)
                    {
                        ptr_origin[dst.index()] = Some((slot, no));
                    }
                }
                Inst::PtrIdx { dst, base, idx, scale } => {
                    if let Some((slot, off)) = ptr_origin[base.index()]
                        && let Some(c) = const_val[idx.index()]
                        && let Some(delta) = (c as i64).checked_shl(scale as u32)
                        && let Some(no) = off.checked_add(delta)
                    {
                        ptr_origin[dst.index()] = Some((slot, no));
                    }
                }
                _ => {}
            }
        }
        visited[bi] = true;
        if !slot_ptr.is_empty() {
            out_ptr[bi] = Some(slot_ptr.clone());
        }
        if !slot_const.is_empty() {
            out_const[bi] = Some(slot_const.clone());
        }
    }

    if rewrites == 0 {
        return (0, ptr_origin);
    }

    // Iteratively DCE dead pure pointer ops, dead `SlotLoad`s, and provably-dead pointer-temp `SlotStore`s so
    // non-escaping `StackAddr`s stored into `frame_slot` pointer temps vanish cleanly!
    dce_dead_pure_addr_ops(f, &ptr_origin);
    (rewrites, ptr_origin)
}

fn dce_dead_pure_addr_ops(f: &mut SsaFn, ptr_origin: &[Option<(SlotId, i64)>]) {
    let nv = f.val_ty.len();
    let ns = f.slots.len();
    let mut uses = vec![0u32; nv];
    for b in &f.blocks {
        for phi in &b.phis {
            for &(_, v) in &phi.args {
                uses[v.index()] = uses[v.index()].saturating_add(1);
            }
        }
        for inst in &b.insts {
            inst.for_each_use(|v| uses[v.index()] = uses[v.index()].saturating_add(1));
        }
        b.term.for_each_use(|v| uses[v.index()] = uses[v.index()].saturating_add(1));
    }

    let mut changed = true;
    while changed {
        changed = false;
        // 1. Delete dead pure address ops and dead `SlotLoad`s (0 uses).
        for b in &mut f.blocks {
            let mut i = b.insts.len();
            while i > 0 {
                i -= 1;
                let is_dead_pure = match b.insts[i] {
                    Inst::StackAddr { dst, .. }
                    | Inst::SlotLoad { dst, .. }
                    | Inst::Copy { dst, .. }
                    | Inst::Bitcast { dst, .. }
                    | Inst::IntBinImm { dst, op: IntBinOp::Add | IntBinOp::Sub, .. }
                    | Inst::IntBin { dst, op: IntBinOp::Add, .. }
                    | Inst::PtrIdx { dst, .. } => uses[dst.index()] == 0,
                    _ => false,
                };
                if is_dead_pure {
                    b.insts[i].for_each_use(|v| uses[v.index()] = uses[v.index()].saturating_sub(1));
                    b.insts.remove(i);
                    changed = true;
                }
            }
        }

        // 2. Delete `SlotStore(s, off, ptr_val)` where `ptr_val` is `StackAddr`-derived, NO live `SlotLoad`/`SlotCopy`
        //    reads `[off, off + 8)` on `s`, AND no truly-escaping `StackAddr(s, e)` with `e <= off` exists!
        //    Compute `esc_val` starting ONLY from real escapes (calls, terminators, phis, unknown loads/stores,
        //    non-offset arithmetic, and `SlotCopy`-read bytes) and propagate backward through pure pointer ops AND
        //    through `(SlotLoad -> SlotStore)` chains ONLY when the `SlotLoad`'s `dst` is itself `esc_val`!
        let mut live_reads: Vec<Vec<(u32, u32)>> = vec![Vec::new(); ns];
        let mut copy_reads: Vec<Vec<(u32, u32)>> = vec![Vec::new(); ns];
        let mut esc_val = vec![false; nv];
        for b in &f.blocks {
            for phi in &b.phis {
                for &(_, v) in &phi.args {
                    esc_val[v.index()] = true;
                }
            }
            b.term.for_each_use(|v| esc_val[v.index()] = true);
            for inst in &b.insts {
                match *inst {
                    Inst::SlotLoad { ty, slot, off, .. } => {
                        live_reads[slot.index()].push((off, off.saturating_add(ty.bytes())));
                    }
                    Inst::SlotCopy { src_slot, src_off, len, .. } => {
                        let range = (src_off, src_off.saturating_add(len));
                        live_reads[src_slot.index()].push(range);
                        copy_reads[src_slot.index()].push(range);
                    }
                    Inst::StackAddr { .. }
                    | Inst::Copy { .. }
                    | Inst::Bitcast { .. }
                    | Inst::IntBinImm { op: IntBinOp::Add | IntBinOp::Sub, .. }
                    | Inst::IntBin { op: IntBinOp::Add, .. }
                    | Inst::PtrIdx { .. }
                    | Inst::SlotStore { .. } => {}
                    _ => {
                        inst.for_each_use(|v| esc_val[v.index()] = true);
                    }
                }
            }
        }
        let is_read = |si: usize, lo: u32, hi: u32| -> bool {
            live_reads[si].iter().any(|&(rlo, rhi)| rlo < hi && lo < rhi)
        };
        let is_copy_read = |si: usize, lo: u32, hi: u32| -> bool {
            copy_reads[si].iter().any(|&(rlo, rhi)| rlo < hi && lo < rhi)
        };
        // Propagate `esc_val` backward through pure ptr ops, `SlotStore`s feeding escaping `SlotLoad`s / `SlotCopy`s,
        // AND `SlotStore`s into bytes visible through any escaping `StackAddr(slot, eo)` (`hi > min_real_esc[slot]`),
        // iterating to a fixed point so multi-hop pointer chains (`slot_name -> p_name -> slot_pred -> p_pred ->
        // slot_env -> p_env -> Call`) are never falsely deleted.
        let mut min_real_esc = vec![u32::MAX; ns];
        let mut prop = true;
        while prop {
            prop = false;
            min_real_esc.fill(u32::MAX);
            for (vi, &esc) in esc_val.iter().enumerate() {
                if esc
                    && let Some((slot, off)) = ptr_origin.get(vi).copied().flatten()
                {
                    let eo = if off < 0 { 0 } else { off as u32 };
                    if eo < min_real_esc[slot.index()] {
                        min_real_esc[slot.index()] = eo;
                    }
                }
            }
            let mut esc_reads: Vec<Vec<(u32, u32)>> = vec![Vec::new(); ns];
            for b in &f.blocks {
                for inst in &b.insts {
                    match *inst {
                        Inst::StackAddr { dst, slot, off } if esc_val[dst.index()] => {
                            let eo = if off < 0 { 0 } else { off as u32 };
                            if eo < min_real_esc[slot.index()] {
                                min_real_esc[slot.index()] = eo;
                            }
                        }
                        Inst::SlotLoad { dst, ty, slot, off } if esc_val[dst.index()] => {
                            esc_reads[slot.index()].push((off, off.saturating_add(ty.bytes())));
                        }
                        _ => {}
                    }
                }
            }
            for b in &f.blocks {
                for inst in &b.insts {
                    if let Inst::SlotStore { ty, slot, off, val } = *inst {
                        let lo = off;
                        let hi = off.saturating_add(ty.bytes());
                        let feeds_esc = hi > min_real_esc[slot.index()]
                            || is_copy_read(slot.index(), lo, hi)
                            || esc_reads[slot.index()].iter().any(|&(rlo, rhi)| rlo < hi && lo < rhi);
                        if feeds_esc && !esc_val[val.index()] {
                            esc_val[val.index()] = true;
                            prop = true;
                        }
                    } else if let Some(d) = inst.dst()
                        && esc_val[d.index()]
                    {
                        inst.for_each_use(|u| {
                            if !esc_val[u.index()] {
                                esc_val[u.index()] = true;
                                prop = true;
                            }
                        });
                    }
                }
            }
        }

        // Now remove dead unread `SlotStore`s strictly below `min_real_esc[slot]` with 0 overlapping reads!
        // Clamp `min_real_esc[s] = 0` if any dynamic `IntBin`/`PtrIdx` uses a pointer into `s` (could step negatively).
        for b in &f.blocks {
            for inst in &b.insts {
                if matches!(inst, Inst::IntBin { .. } | Inst::PtrIdx { .. }) {
                    inst.for_each_use(|v| {
                        if let Some((s, _)) = ptr_origin.get(v.index()).copied().flatten() {
                            min_real_esc[s.index()] = 0;
                        }
                    });
                }
            }
        }
        for b in &mut f.blocks {
            let mut i = b.insts.len();
            while i > 0 {
                i -= 1;
                if let Inst::SlotStore { ty, slot, off, val } = b.insts[i]
                    && off.saturating_add(ty.bytes()) <= min_real_esc[slot.index()]
                    && !is_read(slot.index(), off, off.saturating_add(ty.bytes()))
                {
                    uses[val.index()] = uses[val.index()].saturating_sub(1);
                    b.insts.remove(i);
                    changed = true;
                }
            }
        }
    }
}

/// Computes a boundary-respecting scalar chunk plan `Vec<(rel_off, Ty)>` covering `[0..len)` capped at `max_chunks`.
fn plan_copy_chunks(len: u32, cuts: &[u32], max_chunks: usize) -> Option<Vec<(u32, Ty)>> {
    let mut bounds: Vec<u32> = Vec::with_capacity(cuts.len() + 2);
    bounds.push(0);
    for &c in cuts {
        if c > 0 && c < len {
            bounds.push(c);
        }
    }
    bounds.push(len);
    bounds.sort_unstable();
    bounds.dedup();

    let mut chunks: Vec<(u32, Ty)> = Vec::new();
    for w in bounds.windows(2) {
        let mut cur = w[0];
        let end = w[1];
        while cur < end {
            let rem = end - cur;
            let (sz, ty) = if rem >= 8 && (cur & 7) == 0 {
                (8, Ty::I64)
            } else if rem >= 4 && (cur & 3) == 0 {
                (4, Ty::I32)
            } else if rem >= 2 && (cur & 1) == 0 {
                (2, Ty::I16)
            } else {
                (1, Ty::I8)
            };
            chunks.push((cur, ty));
            if chunks.len() > max_chunks {
                return None;
            }
            cur += sz;
        }
    }
    Some(chunks)
}

/// Phase 2: Scalarizes small `SlotCopy` instructions (non-overlapping `<= 128 B` and overlapping `<= 64 B`) AND
/// small one-sided `MemCpy` instructions (`slot <-> ptr`, `<= 64 B`) using load-all-then-store-all field-aligned
/// scalar pairs so `Option<T>` / `Result<T, E>` / `SpanData` / sret struct temps dissolve straight into registers.
fn scalarize_slot_copies(f: &mut SsaFn, ptr_origin: &[Option<(SlotId, i64)>]) -> usize {
    let mut has_copy_or_memcpy = false;
    for b in &f.blocks {
        if b.insts.iter().any(|i| matches!(i, Inst::SlotCopy { .. } | Inst::MemCpy { .. })) {
            has_copy_or_memcpy = true;
            break;
        }
    }
    if !has_copy_or_memcpy {
        return 0;
    }

    let ns = f.slots.len();
    // Collect per-slot known scalar access boundaries `(off, off + sz)` AND track slots that escape outside `MemCpy`.
    let mut slot_bounds: Vec<Vec<(u32, u32)>> = vec![Vec::new(); ns];
    let mut slot_copies: Vec<(SlotId, u32, SlotId, u32, u32)> = Vec::new();
    let mut has_non_memcpy_escape = vec![false; ns];
    let mark_esc_val = |v: Val, esc: &mut [bool]| {
        if let Some((s, _)) = ptr_origin.get(v.index()).copied().flatten() {
            esc[s.index()] = true;
        }
    };
    for b in &f.blocks {
        for phi in &b.phis {
            for &(_, v) in &phi.args {
                mark_esc_val(v, &mut has_non_memcpy_escape);
            }
        }
        b.term.for_each_use(|v| mark_esc_val(v, &mut has_non_memcpy_escape));
        for inst in &b.insts {
            match *inst {
                Inst::SlotLoad { ty, slot, off, .. } | Inst::SlotStore { ty, slot, off, .. } => {
                    slot_bounds[slot.index()].push((off, off.saturating_add(ty.bytes())));
                }
                Inst::SlotCopy { dst_slot, dst_off, src_slot, src_off, len } => {
                    slot_copies.push((dst_slot, dst_off, src_slot, src_off, len));
                }
                Inst::MemCpy { .. }
                | Inst::StackAddr { .. }
                | Inst::Copy { .. }
                | Inst::Bitcast { .. }
                | Inst::IntBinImm { op: IntBinOp::Add | IntBinOp::Sub, .. }
                | Inst::IntBin { op: IntBinOp::Add, .. }
                | Inst::PtrIdx { .. } => {}
                _ => {
                    inst.for_each_use(|v| mark_esc_val(v, &mut has_non_memcpy_escape));
                }
            }
        }
    }
    // Propagate field boundaries transitively across `SlotCopy` chains (2 passes) so multi-hop temp copies
    // (`s0 -> s1 -> s2`) split at identical field offsets with zero mixed-width conflicts!
    for _ in 0..2 {
        let mut added = false;
        for &(ds, doff, ss, soff, len) in &slot_copies {
            if ds == ss || len == 0 || len > MAX_SCALARIZE_COPY_BYTES {
                continue;
            }
            let mut from_src: Vec<(u32, u32)> = Vec::new();
            for &(lo, hi) in &slot_bounds[ss.index()] {
                if lo >= soff && hi <= soff.saturating_add(len) {
                    from_src.push((doff + (lo - soff), doff + (hi - soff)));
                }
            }
            let mut from_dst: Vec<(u32, u32)> = Vec::new();
            for &(lo, hi) in &slot_bounds[ds.index()] {
                if lo >= doff && hi <= doff.saturating_add(len) {
                    from_dst.push((soff + (lo - doff), soff + (hi - doff)));
                }
            }
            for bnd in from_src {
                if !slot_bounds[ds.index()].contains(&bnd) {
                    slot_bounds[ds.index()].push(bnd);
                    added = true;
                }
            }
            for bnd in from_dst {
                if !slot_bounds[ss.index()].contains(&bnd) {
                    slot_bounds[ss.index()].push(bnd);
                    added = true;
                }
            }
        }
        if !added {
            break;
        }
    }

    let mut scalarized = 0usize;
    let nb = f.blocks.len();
    for bi in 0..nb {
        if !f.blocks[bi].insts.iter().any(|i| matches!(i, Inst::SlotCopy { .. } | Inst::MemCpy { .. })) {
            continue;
        }
        let old = std::mem::take(&mut f.blocks[bi].insts);
        let mut new_insts = Vec::with_capacity(old.len());
        let mut cuts = Vec::new();
        let mut temps: Vec<(u32, Ty, Val)> = Vec::new();
        for inst in old {
            match inst {
                Inst::SlotCopy { dst_slot, dst_off, src_slot, src_off, len } => {
                    if len == 0 || (dst_slot == src_slot && dst_off == src_off) {
                        scalarized += 1;
                        continue;
                    }
                    let non_overlap = dst_slot != src_slot
                        || dst_off.saturating_add(len) <= src_off
                        || src_off.saturating_add(len) <= dst_off;
                    let max_len = if non_overlap { MAX_SCALARIZE_COPY_BYTES } else { MAX_SCALARIZE_MEMCPY_BYTES };
                    // For `33..=128 B` opaque pass-through copies (e.g. `hir::Arena::alloc<Expr>` 64B / `Predicate` 56B)
                    // with ZERO scalar field accesses on either side, keep compact NEON `SlotCopy` (`ldp/stp q`) intact
                    // instead of exploding into 8..=16 GPRs that spill into callee-saved `x20..x27` across calls!
                    let has_scalar_access = len <= 32
                        || slot_bounds[src_slot.index()]
                            .iter()
                            .any(|&(lo, hi)| lo < src_off.saturating_add(len) && src_off < hi)
                        || slot_bounds[dst_slot.index()]
                            .iter()
                            .any(|&(lo, hi)| lo < dst_off.saturating_add(len) && dst_off < hi);
                    if len <= max_len && has_scalar_access {
                        cuts.clear();
                        for &(lo, hi) in &slot_bounds[src_slot.index()] {
                            if lo >= src_off && hi <= src_off + len {
                                cuts.push(lo - src_off);
                                cuts.push(hi - src_off);
                            }
                        }
                        for &(lo, hi) in &slot_bounds[dst_slot.index()] {
                            if lo >= dst_off && hi <= dst_off + len {
                                cuts.push(lo - dst_off);
                                cuts.push(hi - dst_off);
                            }
                        }
                        if let Some(chunks) = plan_copy_chunks(len, &cuts, MAX_SCALARIZE_CHUNKS) {
                            // Load-all-then-store-all: 100% sound even for overlapping `dst_slot == src_slot`!
                            temps.clear();
                            for (rel, ty) in chunks {
                                let tmp = f.new_val(ty);
                                new_insts.push(Inst::SlotLoad { dst: tmp, ty, slot: src_slot, off: src_off + rel });
                                temps.push((rel, ty, tmp));
                            }
                            for &(rel, ty, tmp) in &temps {
                                new_insts.push(Inst::SlotStore { ty, slot: dst_slot, off: dst_off + rel, val: tmp });
                            }
                            scalarized += 1;
                            continue;
                        }
                    }
                }
                Inst::MemCpy { dst, src, len } => {
                    if len == 0 {
                        scalarized += 1;
                        continue;
                    }
                    if len <= MAX_SCALARIZE_MEMCPY_BYTES {
                        let d_orig = ptr_origin.get(dst.index()).copied().flatten();
                        let s_orig = ptr_origin.get(src.index()).copied().flatten();
                        match (d_orig, s_orig) {
                            // One-sided `MemCpy(sret/out_ptr, &src_slot[soff], len)`:
                            // For `33..=64 B` opaque pass-through slots with ZERO scalar field accesses (e.g.
                            // standalone `middle::Arena::alloc`'s 56B value temp), keep compact NEON `MemCpy` intact
                            // instead of shredding into 7+ scalar loads/stores that spill across cold `grow` calls!
                            (None, Some((ss, soff)))
                                if soff >= 0
                                    && (soff as u64).saturating_add(len as u64) <= f.slots[ss.index()].size as u64
                                    && (len <= 32
                                        || (!has_non_memcpy_escape[ss.index()]
                                            && slot_bounds[ss.index()]
                                                .iter()
                                                .any(|&(lo, hi)| lo < (soff as u32) + len && (soff as u32) < hi))) =>
                            {
                                let soff = soff as u32;
                                cuts.clear();
                                for &(lo, hi) in &slot_bounds[ss.index()] {
                                    if lo >= soff && hi <= soff + len {
                                        cuts.push(lo - soff);
                                        cuts.push(hi - soff);
                                    }
                                }
                                if let Some(chunks) = plan_copy_chunks(len, &cuts, MAX_SCALARIZE_MEMCPY_CHUNKS) {
                                    temps.clear();
                                    for (rel, ty) in chunks {
                                        let tmp = f.new_val(ty);
                                        new_insts.push(Inst::SlotLoad { dst: tmp, ty, slot: ss, off: soff + rel });
                                        temps.push((rel, ty, tmp));
                                    }
                                    for &(rel, ty, tmp) in &temps {
                                        new_insts.push(Inst::Store { ty, ptr: dst, off: rel as i32, val: tmp });
                                    }
                                    scalarized += 1;
                                    continue;
                                }
                            }
                            // One-sided `MemCpy(&dst_slot[doff], src_ptr, len)`:
                            (Some((ds, doff)), None)
                                if doff >= 0
                                    && (doff as u64).saturating_add(len as u64) <= f.slots[ds.index()].size as u64
                                    && (len <= 32
                                        || (!has_non_memcpy_escape[ds.index()]
                                            && slot_bounds[ds.index()]
                                                .iter()
                                                .any(|&(lo, hi)| lo < (doff as u32) + len && (doff as u32) < hi))) =>
                            {
                                let doff = doff as u32;
                                cuts.clear();
                                for &(lo, hi) in &slot_bounds[ds.index()] {
                                    if lo >= doff && hi <= doff + len {
                                        cuts.push(lo - doff);
                                        cuts.push(hi - doff);
                                    }
                                }
                                if let Some(chunks) = plan_copy_chunks(len, &cuts, MAX_SCALARIZE_MEMCPY_CHUNKS) {
                                    temps.clear();
                                    for (rel, ty) in chunks {
                                        let tmp = f.new_val(ty);
                                        new_insts.push(Inst::Load { dst: tmp, ty, ptr: src, off: rel as i32 });
                                        temps.push((rel, ty, tmp));
                                    }
                                    for &(rel, ty, tmp) in &temps {
                                        new_insts.push(Inst::SlotStore { ty, slot: ds, off: doff + rel, val: tmp });
                                    }
                                    scalarized += 1;
                                    continue;
                                }
                            }
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
            new_insts.push(inst);
        }
        f.blocks[bi].insts = new_insts;
    }

    if scalarized > 0 {
        // Delete now-unused `StackAddr`s and dead unread `SlotStore`s from scalarized `SlotCopy`/`MemCpy`s
        // BEFORE Phase 3/4 checks `min_esc_off`, unlocking immediate `mem2reg` promotion!
        dce_dead_pure_addr_ops(f, ptr_origin);
    }

    scalarized
}

/// Phase 3: Decomposes mixed-width `SlotLoad`/`SlotStore` accesses strictly below `min_esc_off` (e.g. `I64` over
/// `2×I32` for `Span`/`DefId`/`Option<u32>`, `I32` over `2×I16`/`I8`s, `I16` over `2×I8`) into shifted/OR'd sub-loads
/// and truncated sub-stores on a fine-grained non-overlapping sub-chunk partition so `split_aggregate_slots` +
/// `mem2reg` promote every sub-field directly into registers!
fn decompose_mixed_width_slots(f: &mut SsaFn) -> usize {
    let ns = f.slots.len();
    let mut min_esc_off = vec![u32::MAX; ns];
    // `(lo, hi, kind, ty)`: `0 = load`, `1 = store`, `2 = copy`.
    let mut accesses: Vec<Vec<(u32, u32, u8, Ty)>> = vec![Vec::new(); ns];

    for b in &f.blocks {
        for inst in &b.insts {
            match *inst {
                Inst::StackAddr { slot, off, .. } => {
                    let si = slot.index();
                    let eo = if off < 0 { 0 } else { off as u32 };
                    if eo < min_esc_off[si] {
                        min_esc_off[si] = eo;
                    }
                }
                Inst::SlotLoad { ty, slot, off, .. } => {
                    accesses[slot.index()].push((off, off.saturating_add(ty.bytes()), 0, ty));
                }
                Inst::SlotStore { ty, slot, off, .. } => {
                    accesses[slot.index()].push((off, off.saturating_add(ty.bytes()), 1, ty));
                }
                Inst::SlotCopy { dst_slot, dst_off, src_slot, src_off, len } => {
                    accesses[dst_slot.index()].push((dst_off, dst_off.saturating_add(len), 2, Ty::I8));
                    accesses[src_slot.index()].push((src_off, src_off.saturating_add(len), 2, Ty::I8));
                }
                _ => {}
            }
        }
    }

    // Per-slot list of decomposed components: `(comp_lo, comp_hi, abs_chunks[(off, ty)])`.
    let mut decomp_map: FxMap<u32, Vec<(u32, u32, Vec<(u32, Ty)>)>> = FxMap::default();
    let mut rel_cuts: Vec<u32> = Vec::new();

    for si in 0..ns {
        if f.slots[si].dead || accesses[si].len() < 2 {
            continue;
        }
        let esc_lim = min_esc_off[si];
        let mut ivs = std::mem::take(&mut accesses[si]);
        ivs.sort_unstable_by_key(|&(lo, hi, kind, _)| (lo, hi, kind));

        let mut i = 0usize;
        while i < ivs.len() {
            let comp_lo = ivs[i].0;
            let mut comp_hi = ivs[i].1;
            let mut j = i + 1;
            while j < ivs.len() && ivs[j].0 < comp_hi {
                if ivs[j].1 > comp_hi {
                    comp_hi = ivs[j].1;
                }
                j += 1;
            }
            let comp = &ivs[i..j];
            i = j;

            // Only decompose components strictly below any escaping `StackAddr` offset, sized 2..=16 bytes,
            // with no `SlotCopy` and not already directly promotable by `split_aggregate_slots`.
            if comp_hi > esc_lim {
                continue;
            }
            let sz = comp_hi.saturating_sub(comp_lo);
            if !(2..=16).contains(&sz) || comp.iter().any(|&(_, _, kind, _)| kind == 2) {
                continue;
            }
            let already_promotable = matches!(sz, 1 | 2 | 4 | 8 | 16)
                && comp.iter().all(|&(lo, hi, kind, _)| {
                    lo == comp_lo && (hi == comp_hi || (kind == 0 && sz <= 8 && hi < comp_hi))
                });
            if already_promotable {
                continue;
            }

            rel_cuts.clear();
            for &(lo, hi, _, _) in comp {
                rel_cuts.push(lo - comp_lo);
                rel_cuts.push(hi - comp_lo);
            }
            let Some(rel_chunks) = plan_copy_chunks(sz, &rel_cuts, 8) else {
                continue;
            };

            let mut has_wide = false;
            let mut max_span = 1usize;
            let mut wide_accesses = 0usize;
            let mut all_ok = true;
            for &(lo, hi, _, ty) in comp {
                let rlo = lo - comp_lo;
                let rhi = hi - comp_lo;
                let first = rel_chunks.iter().position(|&(c, _)| c == rlo);
                let end = rel_chunks.iter().position(|&(c, ct)| c + ct.bytes() == rhi).map(|p| p + 1);
                let (Some(first), Some(end)) = (first, end) else {
                    all_ok = false;
                    break;
                };
                if first >= end {
                    all_ok = false;
                    break;
                }
                let span = end - first;
                if span >= 2 {
                    if span > 4
                        || !matches!(ty, Ty::I16 | Ty::I32 | Ty::I64 | Ty::Ptr | Ty::F32 | Ty::F64)
                        || ty.bytes() != rhi - rlo
                    {
                        all_ok = false;
                        break;
                    }
                    has_wide = true;
                    wide_accesses += 1;
                    if span > max_span {
                        max_span = span;
                    }
                } else if rel_chunks[first].1.bytes() != ty.bytes() {
                    all_ok = false;
                    break;
                }
            }
            // Guard against 10-20x instruction blowup in huge match functions (`lift_fn_from_view`, `emit_a64::emit_inst`)
            // where a heavily reused frame-slot word gets shredded into 3-4 sub-byte chunks across dozens of arms.
            if !has_wide || !all_ok || (max_span >= 3 && wide_accesses > 12) {
                continue;
            }

            let abs_chunks: Vec<(u32, Ty)> = rel_chunks.into_iter().map(|(r, t)| (comp_lo + r, t)).collect();
            decomp_map.entry(si as u32).or_default().push((comp_lo, comp_hi, abs_chunks));
        }
    }

    if decomp_map.is_empty() {
        return 0;
    }

    let find_sub_chunks = |slot: SlotId, off: u32, len: u32| -> Option<Vec<(u32, Ty)>> {
        let comps = decomp_map.get(&slot.0)?;
        let hi = off.saturating_add(len);
        for (clo, chi, chunks) in comps {
            if off >= *clo && hi <= *chi {
                let first = chunks.iter().position(|&(c, _)| c == off)?;
                let end = chunks.iter().position(|&(c, ct)| c + ct.bytes() == hi).map(|p| p + 1)?;
                if end > first + 1 {
                    return Some(chunks[first..end].to_vec());
                }
                return None;
            }
        }
        None
    };

    let wide_int_ty_of = |ty: Ty| -> Ty {
        match ty {
            Ty::I16 => Ty::I16,
            Ty::I32 | Ty::F32 => Ty::I32,
            Ty::I64 | Ty::Ptr | Ty::F64 => Ty::I64,
            _ => unreachable!("validated decomposable type"),
        }
    };

    let mut rewrites = 0usize;
    let nb = f.blocks.len();
    for bi in 0..nb {
        let has_cand = f.blocks[bi].insts.iter().any(|inst| match *inst {
            Inst::SlotLoad { slot, .. } | Inst::SlotStore { slot, .. } => decomp_map.contains_key(&slot.0),
            _ => false,
        });
        if !has_cand {
            continue;
        }
        let old = std::mem::take(&mut f.blocks[bi].insts);
        let mut new_insts = Vec::with_capacity(old.len() + 8);
        for inst in old {
            match inst {
                Inst::SlotLoad { dst, ty, slot, off } => {
                    if let Some(sub_chunks) = find_sub_chunks(slot, off, ty.bytes()) {
                        let wide_ty = wide_int_ty_of(ty);
                        let mut acc: Option<Val> = None;
                        let n = sub_chunks.len();
                        for (idx, &(c_off, c_ty)) in sub_chunks.iter().enumerate() {
                            let sub_v = f.new_val(c_ty);
                            new_insts.push(Inst::SlotLoad { dst: sub_v, ty: c_ty, slot, off: c_off });
                            let ext_v = f.new_val(wide_ty);
                            new_insts.push(Inst::ZExt { dst: ext_v, dst_ty: wide_ty, src_ty: c_ty, src: sub_v });
                            let shift_bits = (c_off - off) * 8;
                            let part_v = if shift_bits > 0 {
                                let sh = f.new_val(wide_ty);
                                new_insts.push(Inst::IntBinImm {
                                    dst: sh,
                                    ty: wide_ty,
                                    op: IntBinOp::Shl,
                                    lhs: ext_v,
                                    imm: shift_bits as u64,
                                });
                                sh
                            } else {
                                ext_v
                            };
                            match acc {
                                None => acc = Some(part_v),
                                Some(prev) => {
                                    let is_final_direct = idx + 1 == n && ty == wide_ty;
                                    let out_v = if is_final_direct { dst } else { f.new_val(wide_ty) };
                                    new_insts.push(Inst::IntBin {
                                        dst: out_v,
                                        ty: wide_ty,
                                        op: IntBinOp::Or,
                                        lhs: prev,
                                        rhs: part_v,
                                    });
                                    acc = Some(out_v);
                                }
                            }
                        }
                        if ty != wide_ty {
                            new_insts.push(Inst::Bitcast { dst, dst_ty: ty, src: acc.unwrap() });
                        }
                        rewrites += 1;
                        continue;
                    }
                    new_insts.push(inst);
                }
                Inst::SlotStore { ty, slot, off, val } => {
                    if let Some(sub_chunks) = find_sub_chunks(slot, off, ty.bytes()) {
                        let wide_ty = wide_int_ty_of(ty);
                        let wide_val = if ty == wide_ty {
                            val
                        } else {
                            let bc = f.new_val(wide_ty);
                            new_insts.push(Inst::Bitcast { dst: bc, dst_ty: wide_ty, src: val });
                            bc
                        };
                        for &(c_off, c_ty) in &sub_chunks {
                            let shift_bits = (c_off - off) * 8;
                            let shifted = if shift_bits > 0 {
                                let sh = f.new_val(wide_ty);
                                new_insts.push(Inst::IntBinImm {
                                    dst: sh,
                                    ty: wide_ty,
                                    op: IntBinOp::LShr,
                                    lhs: wide_val,
                                    imm: shift_bits as u64,
                                });
                                sh
                            } else {
                                wide_val
                            };
                            let part = f.new_val(c_ty);
                            new_insts.push(Inst::Trunc {
                                dst: part,
                                dst_ty: c_ty,
                                src_ty: wide_ty,
                                src: shifted,
                            });
                            new_insts.push(Inst::SlotStore { ty: c_ty, slot, off: c_off, val: part });
                        }
                        rewrites += 1;
                        continue;
                    }
                    new_insts.push(inst);
                }
                _ => new_insts.push(inst),
            }
        }
        f.blocks[bi].insts = new_insts;
    }

    rewrites
}

/// Phase 4: Computes exact `min_esc_off` per `StackSlot` from remaining `StackAddr` instructions, then splits every
/// clean disjoint scalar field strictly below `min_esc_off` into its own non-escaping scalar `StackSlot`.
fn split_aggregate_slots(f: &mut SsaFn) -> usize {
    let ns = f.slots.len();
    let mut min_esc_off = vec![u32::MAX; ns];
    let mut slot_used = vec![false; ns];
    // `(lo, hi, kind)`: `0 = load`, `1 = store`, `2 = copy`.
    let mut accesses: Vec<Vec<(u32, u32, u8)>> = vec![Vec::new(); ns];

    for b in &f.blocks {
        for inst in &b.insts {
            match *inst {
                Inst::StackAddr { slot, off, .. } => {
                    let si = slot.index();
                    slot_used[si] = true;
                    let eo = if off < 0 { 0 } else { off as u32 };
                    if eo < min_esc_off[si] {
                        min_esc_off[si] = eo;
                    }
                }
                Inst::SlotLoad { ty, slot, off, .. } => {
                    let si = slot.index();
                    slot_used[si] = true;
                    accesses[si].push((off, off.saturating_add(ty.bytes()), 0));
                }
                Inst::SlotStore { ty, slot, off, .. } => {
                    let si = slot.index();
                    slot_used[si] = true;
                    accesses[si].push((off, off.saturating_add(ty.bytes()), 1));
                }
                Inst::SlotCopy { dst_slot, dst_off, src_slot, src_off, len } => {
                    let dsi = dst_slot.index();
                    let ssi = src_slot.index();
                    slot_used[dsi] = true;
                    slot_used[ssi] = true;
                    accesses[dsi].push((dst_off, dst_off.saturating_add(len), 2));
                    accesses[ssi].push((src_off, src_off.saturating_add(len), 2));
                }
                _ => {}
            }
        }
    }

    for si in 0..ns {
        f.slots[si].escaped = min_esc_off[si] != u32::MAX;
        if !slot_used[si] {
            f.slots[si].dead = true;
        }
    }

    // For each slot with accesses strictly below `min_esc_off`, partition into disjoint components and split clean
    // scalar components `(sz in {1, 2, 4, 8, 16})` into fresh scalar `StackSlot`s.
    let mut split_map: FxMap<(u32, u32), SlotId> = FxMap::default();
    let mut created = 0usize;

    for si in 0..ns {
        if f.slots[si].dead || accesses[si].is_empty() {
            continue;
        }
        let esc_lim = min_esc_off[si];
        let mut ivs = std::mem::take(&mut accesses[si]);
        ivs.sort_unstable();

        let mut i = 0usize;
        while i < ivs.len() {
            let comp_lo = ivs[i].0;
            let mut comp_hi = ivs[i].1;
            let mut j = i + 1;
            while j < ivs.len() && ivs[j].0 < comp_hi {
                if ivs[j].1 > comp_hi {
                    comp_hi = ivs[j].1;
                }
                j += 1;
            }
            let comp = &ivs[i..j];
            i = j;

            // Only split components strictly below any escaping `StackAddr` offset!
            if comp_hi > esc_lim {
                continue;
            }
            let sz = comp_hi.saturating_sub(comp_lo);
            if !matches!(sz, 1 | 2 | 4 | 8 | 16) {
                continue;
            }
            // Soundness: all accesses start at `comp_lo`, no `SlotCopy`, every `SlotStore` writes the full `sz` bytes,
            // and any narrower `SlotLoad` (`hi < comp_hi`) is only allowed for `sz <= 8` (`mem2reg` -> `Inst::Trunc`).
            let promotable = comp.iter().all(|&(lo, hi, kind)| {
                lo == comp_lo
                    && kind != 2
                    && (hi == comp_hi || (kind == 0 && sz <= 8 && hi < comp_hi))
            });
            if !promotable {
                continue;
            }
            // Already a single clean non-escaping scalar slot at offset 0: nothing to split.
            if !f.slots[si].escaped && comp_lo == 0 && f.slots[si].size == sz {
                continue;
            }
            let orig = f.slots[si].orig_off;
            let new_orig = if orig == u32::MAX { u32::MAX } else { orig.saturating_add(comp_lo) };
            let new_sid = f.new_slot(sz, sz, new_orig);
            split_map.insert((si as u32, comp_lo), new_sid);
            created += 1;
        }
    }

    if created == 0 {
        return 0;
    }

    // Rewrite `SlotLoad` / `SlotStore` to the newly split scalar slots and recompute dead flags on original slots.
    let mut old_still_used = vec![false; ns];
    for b in &mut f.blocks {
        for inst in &mut b.insts {
            match inst {
                Inst::SlotLoad { slot, off, .. } | Inst::SlotStore { slot, off, .. } => {
                    if let Some(&new_sid) = split_map.get(&(slot.0, *off)) {
                        *slot = new_sid;
                        *off = 0;
                    } else if slot.index() < ns {
                        old_still_used[slot.index()] = true;
                    }
                }
                Inst::StackAddr { slot, .. } => {
                    if slot.index() < ns {
                        old_still_used[slot.index()] = true;
                    }
                }
                Inst::SlotCopy { dst_slot, src_slot, .. } => {
                    if dst_slot.index() < ns {
                        old_still_used[dst_slot.index()] = true;
                    }
                    if src_slot.index() < ns {
                        old_still_used[src_slot.index()] = true;
                    }
                }
                _ => {}
            }
        }
    }
    for si in 0..ns {
        if !old_still_used[si] {
            f.slots[si].dead = true;
        }
    }

    created
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Exact `#1844` `try_gate_cfg` regression: a 3-hop pointer-to-pointer-to-pointer chain
    /// (`slot_name <- x0; p_name = &slot_name; slot_pred <- p_name; p_pred = &slot_pred; slot_env <- p_pred;
    /// p_env = &slot_env; Call(p_env)`) MUST NOT have `SlotStore(slot_pred, 0, p_name)` deleted by SROA's
    /// dead pointer-temp DCE when another `StackAddr` load in the same function triggers `dce_dead_pure_addr_ops`.
    #[test]
    fn sroa_preserves_3hop_transitive_escaping_pointer_chain() {
        let mut f = SsaFn::new(0, "_try_gate_cfg_repro".into());
        let b0 = f.new_block();
        let x0 = f.new_val(Ty::I64);
        f.params.push((AbiReg::Gpr(0), Ty::I64, x0));

        let slot_tmp = f.new_slot(8, 8, 0);
        let slot_name = f.new_slot(8, 8, 16);
        let slot_pred = f.new_slot(8, 8, 32);
        let slot_env = f.new_slot(8, 8, 48);

        let p_tmp = f.new_val(Ty::Ptr);
        let v_tmp = f.new_val(Ty::I64);
        let p_name = f.new_val(Ty::Ptr);
        let p_pred = f.new_val(Ty::Ptr);
        let p_env = f.new_val(Ty::Ptr);
        let call_ret = f.new_val(Ty::I64);
        let out = f.new_val(Ty::I64);

        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: x0, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            // Non-escaping local load via `StackAddr` to force `rewrites > 0` and exercise `dce_dead_pure_addr_ops`.
            Inst::SlotStore { ty: Ty::I64, slot: slot_tmp, off: 0, val: x0 },
            Inst::StackAddr { dst: p_tmp, slot: slot_tmp, off: 0 },
            Inst::Load { dst: v_tmp, ty: Ty::I64, ptr: p_tmp, off: 0 },
            // 3-hop transitive escape chain into `Call(p_env)`:
            Inst::SlotStore { ty: Ty::I64, slot: slot_name, off: 0, val: x0 },
            Inst::StackAddr { dst: p_name, slot: slot_name, off: 0 },
            Inst::SlotStore { ty: Ty::Ptr, slot: slot_pred, off: 0, val: p_name },
            Inst::StackAddr { dst: p_pred, slot: slot_pred, off: 0 },
            Inst::SlotStore { ty: Ty::Ptr, slot: slot_env, off: 0, val: p_pred },
            Inst::StackAddr { dst: p_env, slot: slot_env, off: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_env)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, call_ret)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBin { dst: out, ty: Ty::I64, op: IntBinOp::Add, lhs: call_ret, rhs: v_tmp },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);

        let rewrites = run(&mut f);
        assert!(rewrites > 0, "expected slot_tmp StackAddr load to be rewritten");
        f.verify().expect("SSA valid after SROA");

        let has_store_to = |sid: SlotId| {
            f.blocks[b0.index()]
                .insts
                .iter()
                .any(|inst| matches!(*inst, Inst::SlotStore { slot, off: 0, .. } if slot == sid))
        };
        assert!(has_store_to(slot_name), "slot_name store must survive (reachable via 3-hop escape)");
        assert!(has_store_to(slot_pred), "slot_pred store must survive (reachable via 2-hop escape)");
        assert!(has_store_to(slot_env), "slot_env store must survive (reachable via 1-hop escape)");
    }

    #[test]
    fn sroa_propagates_uniform_phi_stack_addr_into_slot_load() {
        let mut f = SsaFn::new(0, "phi_sroa".into());
        let b0 = f.new_block();
        let b1 = f.new_block();
        let b2 = f.new_block();
        let b3 = f.new_block();
        let cond = f.new_val(Ty::I8);
        let x = f.new_val(Ty::I64);
        let p1 = f.new_val(Ty::Ptr);
        let p2 = f.new_val(Ty::Ptr);
        let pm = f.new_val(Ty::Ptr);
        let ld = f.new_val(Ty::I64);
        let sl = f.new_slot(16, 8, 0);
        f.params = vec![(AbiReg::Gpr(0), Ty::I8, cond), (AbiReg::Gpr(1), Ty::I64, x)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: cond, ty: Ty::I8, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::SlotStore { ty: Ty::I64, slot: sl, off: 8, val: x },
        ];
        f.blocks[b0.index()].term = Terminator::BrIf { cond, then_bb: b1, else_bb: b2 };
        f.blocks[b1.index()].insts = vec![Inst::StackAddr { dst: p1, slot: sl, off: 8 }];
        f.blocks[b1.index()].term = Terminator::Jump(b3);
        f.blocks[b2.index()].insts = vec![Inst::StackAddr { dst: p2, slot: sl, off: 8 }];
        f.blocks[b2.index()].term = Terminator::Jump(b3);
        f.blocks[b3.index()].phis = vec![Phi { dst: pm, ty: Ty::Ptr, args: vec![(b1, p1), (b2, p2)] }];
        f.blocks[b3.index()].insts = vec![Inst::Load { dst: ld, ty: Ty::I64, ptr: pm, off: 0 }];
        f.blocks[b3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ld)]);

        assert!(run(&mut f) > 0);
        f.verify().expect("valid SSA after Phi StackAddr SROA");
        assert!(f.blocks[b3.index()].insts.iter().any(|i| matches!(i, Inst::SlotLoad { dst, .. } if *dst == ld)));
    }

    #[test]
    fn sroa_scalarizes_24b_32b_slotcopy_and_sret_memcpy_to_zero_stack_bytes_and_executes_jit() {
        // Part A: `SsaFn` 32B struct temp copied via `SlotCopy` (`s0 -> s1`), overlapping self-`SlotCopy`
        // (`s1[8..24] <- s1[0..16]`), and one-sided sret `MemCpy(out_ptr, &s1, 32)` dissolves to 0 stack bytes!
        let mut f = SsaFn::new(0, "sret_32b_elision".into());
        let b0 = f.new_block();
        let out_ptr = f.new_val(Ty::Ptr);
        let a = f.new_val(Ty::I64);
        let b = f.new_val(Ty::I64);
        let c = f.new_val(Ty::I64);
        let d = f.new_val(Ty::I64);
        let p_s1 = f.new_val(Ty::Ptr);
        let s0 = f.new_slot(32, 8, 0);
        let s1 = f.new_slot(32, 8, 32);
        f.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, out_ptr),
            (AbiReg::Gpr(1), Ty::I64, a),
            (AbiReg::Gpr(2), Ty::I64, b),
            (AbiReg::Gpr(3), Ty::I64, c),
            (AbiReg::Gpr(4), Ty::I64, d),
        ];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: out_ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: b, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: c, ty: Ty::I64, reg: AbiReg::Gpr(3) },
            Inst::Param { dst: d, ty: Ty::I64, reg: AbiReg::Gpr(4) },
            Inst::SlotStore { ty: Ty::I64, slot: s0, off: 0, val: a },
            Inst::SlotStore { ty: Ty::I64, slot: s0, off: 8, val: b },
            Inst::SlotStore { ty: Ty::I64, slot: s0, off: 16, val: c },
            Inst::SlotStore { ty: Ty::I64, slot: s0, off: 24, val: d },
            Inst::SlotCopy { dst_slot: s1, dst_off: 0, src_slot: s0, src_off: 0, len: 32 },
            // Overlapping self-copy: `[8..24] <- [0..16]`, leaving `[a, a, b, d]`!
            Inst::SlotCopy { dst_slot: s1, dst_off: 8, src_slot: s1, src_off: 0, len: 16 },
            Inst::StackAddr { dst: p_s1, slot: s1, off: 0 },
            Inst::MemCpy { dst: out_ptr, src: p_s1, len: 32 },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![]);

        assert!(run(&mut f) > 0);
        crate::mem2reg::run(&mut f);
        crate::mem_opt::run(&mut f);
        f.verify().expect("valid SSA after 32B SlotCopy + sret MemCpy SROA");
        assert!(
            !f.blocks[0].insts.iter().any(|i| matches!(
                i,
                Inst::SlotCopy { .. } | Inst::MemCpy { .. } | Inst::SlotLoad { .. } | Inst::SlotStore { .. } | Inst::StackAddr { .. }
            )),
            "all temp stack ops must dissolve to direct Stores: {:?}",
            f.blocks[0].insts
        );
        assert!(f.slots.iter().all(|s| s.dead), "all stack slots must be dead (0 stack bytes!)");
        let stores: Vec<(i32, Val)> = f.blocks[0]
            .insts
            .iter()
            .filter_map(|i| match *i {
                Inst::Store { ty: Ty::I64, ptr, off, val } if ptr == out_ptr => Some((off, val)),
                _ => None,
            })
            .collect();
        assert_eq!(stores, vec![(0, a), (8, a), (16, b), (24, d)]);

        // Part B: End-to-end live Apple Silicon `MAP_JIT` execution of a 24B struct copied through a temp slot
        // and returned via sret `OP_COPYN` -> 0-byte stack frame & bit-exact output!
        #[cfg(target_arch = "aarch64")]
        {
            use concorde_codegen::builder::FuncBuilder;
            use concorde_codegen::ir::{Caps, ModuleBuf};
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::opcodes::*;
            use concorde_codegen::patch::sym_hash;
            use concorde_gpu::MetalContext;

            let ctx = MetalContext::host_only();
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 2, blocks: 8 }).unwrap();
            let fid = m.declare_func();
            m.entry_func = fid.0;
            m.names = vec!["_w67_sret24".into()];
            m.exports = vec![("_w67_sret24".into(), fid.0)];
            {
                let mut b = FuncBuilder::new(&mut m, fid, 0);
                let out_p = b.param(TY_PTR, 0);
                let x = b.param(TY_I64, 1);
                let y = b.param(TY_I64, 2);
                let z = b.param(TY_I64, 3);
                let tmp0 = b.slot_bytes(24, 8);
                let tmp1 = b.slot_bytes(24, 8);
                let p0 = b.slot(TY_PTR);
                let p1 = b.slot(TY_PTR);
                b.frame_addr(p0, tmp0);
                b.frame_addr(p1, tmp1);
                b.store(TY_I64, p0, x, 0);
                b.store(TY_I64, p0, y, 8);
                b.store(TY_I64, p0, z, 16);
                b.op(OP_COPYN, TY_I8, 0, tmp1, tmp0, 24);
                b.op(OP_MEMCPY, TY_I8, 0, out_p, p1, 24);
                b.ret();
                b.finish();
            }

            let stats = crate::optimize_module(&mut m, crate::OptConfig::for_mode(3));
            assert_eq!(stats.native_fns, 1);
            let nf = m.native_fns[0].as_ref().expect("native fn");
            // Frameless leaf: 0 stack bytes allocated!
            assert!(
                nf.unwind.frameless && !nf.words.iter().any(|&w| (w & 0xFF00_03FF) == 0xD100_03FF),
                "24B temp SlotCopy + sret MemCpy must dissolve to 0 stack bytes! words={:08x?}",
                nf.words
            );

            let jit = JitImage::load(&m, JitConfig::default()).expect("JIT load");
            let addr = jit.fn_addr(sym_hash("_w67_sret24")).expect("sym");
            let fptr: extern "C" fn(*mut [u64; 3], u64, u64, u64) = unsafe { std::mem::transmute(addr as *const ()) };
            let mut buf = [0u64; 3];
            fptr(&mut buf, 0x1111_2222_3333_4444, 0x5555_6666_7777_8888, 0x9999_AAAA_BBBB_CCCC);
            assert_eq!(buf, [0x1111_2222_3333_4444, 0x5555_6666_7777_8888, 0x9999_AAAA_BBBB_CCCC]);
        }
    }

    #[test]
    fn wave71_mixed_width_span_option_sroa_promotes_to_zero_stack_bytes_live_jit() {
        // Part A: `SsaFn` mixed-width `4B + 4B -> 8B` (`Span` pack) and `8B -> 4B + 2B + 2B` (unpack) dissolves
        // completely to 0 stack slots via `decompose_mixed_width_slots` + `split_aggregate_slots` + `mem2reg`!
        let mut f = SsaFn::new(0, "w71_mixed_width_span".into());
        let b0 = f.new_block();
        let lo = f.new_val(Ty::I32);
        let hi = f.new_val(Ty::I32);
        let packed = f.new_val(Ty::I64);
        let out_lo = f.new_val(Ty::I32);
        let out_hi_lo16 = f.new_val(Ty::I16);
        let out_hi_hi16 = f.new_val(Ty::I16);
        let z0 = f.new_val(Ty::I64);
        let z1 = f.new_val(Ty::I64);
        let z2 = f.new_val(Ty::I64);
        let sh1 = f.new_val(Ty::I64);
        let sh2 = f.new_val(Ty::I64);
        let t1 = f.new_val(Ty::I64);
        let res = f.new_val(Ty::I64);
        let s_pack = f.new_slot(8, 8, 0);
        let s_unpack = f.new_slot(8, 8, 8);
        f.params = vec![(AbiReg::Gpr(0), Ty::I32, lo), (AbiReg::Gpr(1), Ty::I32, hi)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: lo, ty: Ty::I32, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: hi, ty: Ty::I32, reg: AbiReg::Gpr(1) },
            Inst::SlotStore { ty: Ty::I32, slot: s_pack, off: 0, val: lo },
            Inst::SlotStore { ty: Ty::I32, slot: s_pack, off: 4, val: hi },
            Inst::SlotLoad { dst: packed, ty: Ty::I64, slot: s_pack, off: 0 },
            Inst::SlotStore { ty: Ty::I64, slot: s_unpack, off: 0, val: packed },
            Inst::SlotLoad { dst: out_lo, ty: Ty::I32, slot: s_unpack, off: 0 },
            Inst::SlotLoad { dst: out_hi_lo16, ty: Ty::I16, slot: s_unpack, off: 4 },
            Inst::SlotLoad { dst: out_hi_hi16, ty: Ty::I16, slot: s_unpack, off: 6 },
            Inst::ZExt { dst: z0, dst_ty: Ty::I64, src_ty: Ty::I32, src: out_lo },
            Inst::ZExt { dst: z1, dst_ty: Ty::I64, src_ty: Ty::I16, src: out_hi_lo16 },
            Inst::ZExt { dst: z2, dst_ty: Ty::I64, src_ty: Ty::I16, src: out_hi_hi16 },
            Inst::IntBinImm { dst: sh1, ty: Ty::I64, op: IntBinOp::Shl, lhs: z1, imm: 32 },
            Inst::IntBinImm { dst: sh2, ty: Ty::I64, op: IntBinOp::Shl, lhs: z2, imm: 48 },
            Inst::IntBin { dst: t1, ty: Ty::I64, op: IntBinOp::Or, lhs: z0, rhs: sh1 },
            Inst::IntBin { dst: res, ty: Ty::I64, op: IntBinOp::Or, lhs: t1, rhs: sh2 },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res)]);

        assert!(run(&mut f) > 0);
        crate::mem2reg::run(&mut f);
        crate::gvn::run(&mut f, 3);
        crate::mem_opt::run(&mut f);
        f.verify().expect("valid SSA after mixed-width SROA + mem2reg + gvn");
        assert!(
            !f.blocks[0]
                .insts
                .iter()
                .any(|i| matches!(i, Inst::SlotLoad { .. } | Inst::SlotStore { .. } | Inst::StackAddr { .. })),
            "mixed-width Span/Option slots must promote completely to registers: {:?}",
            f.blocks[0].insts
        );
        assert!(f.slots.iter().all(|s| s.dead), "all mixed-width stack slots must be dead (0 stack bytes!)");

        // Part B: End-to-end live Apple Silicon `MAP_JIT` execution of a mixed-width `4B + 4B + 8B` `Span`/`Option<u32>`
        // function -> 0 stack bytes (`frameless`, 0 `sub sp`) & bit-exact output!
        #[cfg(target_arch = "aarch64")]
        {
            use concorde_codegen::builder::FuncBuilder;
            use concorde_codegen::ir::{Caps, ModuleBuf};
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::opcodes::*;
            use concorde_codegen::patch::sym_hash;
            use concorde_gpu::MetalContext;

            let ctx = MetalContext::host_only();
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 2, blocks: 8 }).unwrap();
            let fid = m.declare_func();
            m.entry_func = fid.0;
            m.names = vec!["_w71_mixed_width_span".into()];
            m.exports = vec![("_w71_mixed_width_span".into(), fid.0)];
            {
                let mut b = FuncBuilder::new(&mut m, fid, 0);
                let lo = b.param(TY_I32, 0);
                let hi = b.param(TY_I32, 1);
                let mask = b.param(TY_I32, 2);
                let tag8 = b.param(TY_I8, 3);
                // Slot 0 (`Span`): store `lo: u32` @+0, `hi: u32` @+4, load packed `u64` @+0.
                let s_span = b.slot_bytes(8, 8);
                let p_span = b.slot(TY_PTR);
                b.frame_addr(p_span, s_span);
                b.store(TY_I32, p_span, lo, 0);
                b.store(TY_I32, p_span, hi, 4);
                let packed = b.slot(TY_I64);
                b.load(TY_I64, packed, p_span, 0);
                // Slot 1 (`Option<u32>` / unpacked `Span`): store packed `u64` @+0, overwrite low byte with `tag8`,
                // read back `u32` @+0 and `u32` @+4, transform, and repack as `u64`!
                let s_opt = b.slot_bytes(8, 8);
                let p_opt = b.slot(TY_PTR);
                b.frame_addr(p_opt, s_opt);
                b.store(TY_I64, p_opt, packed, 0);
                b.store(TY_I8, p_opt, tag8, 0);
                let u_lo = b.slot(TY_I32);
                let u_hi = b.slot(TY_I32);
                b.load(TY_I32, u_lo, p_opt, 0);
                b.load(TY_I32, u_hi, p_opt, 4);
                let x_lo = b.bin_new(OP_XOR, TY_I32, u_lo, mask);
                let x_hi = b.bin_new(OP_ADD, TY_I32, u_hi, mask);
                let s_out = b.slot_bytes(8, 8);
                let p_out = b.slot(TY_PTR);
                b.frame_addr(p_out, s_out);
                b.store(TY_I32, p_out, x_lo, 0);
                b.store(TY_I32, p_out, x_hi, 4);
                let out64 = b.slot(TY_I64);
                b.load(TY_I64, out64, p_out, 0);
                b.ret_val(TY_I64, out64);
                b.finish();
            }

            let stats = crate::optimize_module(&mut m, crate::OptConfig::for_mode(3));
            assert_eq!(stats.native_fns, 1);
            let nf = m.native_fns[0].as_ref().expect("native fn");
            assert!(
                nf.unwind.frameless && !nf.words.iter().any(|&w| (w & 0xFF00_03FF) == 0xD100_03FF),
                "mixed-width 4B+4B+8B Span/Option function must promote to 0 stack bytes! words={:08x?}",
                nf.words
            );

            let jit = JitImage::load(&m, JitConfig::default()).expect("JIT load");
            let addr = jit.fn_addr(sym_hash("_w71_mixed_width_span")).expect("sym");
            let fptr: extern "C" fn(u32, u32, u32, u8) -> u64 =
                unsafe { std::mem::transmute(addr as *const ()) };
            for &(lo_v, hi_v, mask_v, tag_v) in &[
                (0x1234_5678u32, 0x9ABC_DEF0u32, 0x0F0F_F0F0u32, 0xAAu8),
                (0xFFFF_FFFFu32, 0x8000_0001u32, 0xDEAD_BEEFu32, 0x00u8),
                (0x0000_00FFu32, 0x0000_0000u32, 0x1357_9BDFu32, 0x7Fu8),
            ] {
                let mut patched_lo = (lo_v & !0xFF) | (tag_v as u32);
                patched_lo ^= mask_v;
                let expected_hi = hi_v.wrapping_add(mask_v);
                let expected = (patched_lo as u64) | ((expected_hi as u64) << 32);
                assert_eq!(
                    fptr(lo_v, hi_v, mask_v, tag_v),
                    expected,
                    "bit-exact mismatch for ({lo_v:#x}, {hi_v:#x}, {mask_v:#x}, {tag_v:#x})"
                );
            }
        }
    }

    /// Wave 75: verifies 56B `middle::Arena::alloc` double-copy (`slot_A -> slot_B -> dst_ptr`) collapses BEFORE
    /// SROA scalarization shreds `slot_B` into 7+ scalar spills, leaving ZERO stack frame bytes and executing
    /// bit-exact live on Apple Silicon `MAP_JIT`!
    #[test]
    fn wave75_arena_alloc_56b_copy_elides_stack_bounce_before_sroa_live_jit() {
        let mut f = SsaFn::new(0, "_w75_arena_56b".into());
        let b0 = f.new_block();
        let dst_ptr = f.new_val(Ty::Ptr);
        let x0 = f.new_val(Ty::I64);
        let x1 = f.new_val(Ty::I64);
        f.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, dst_ptr),
            (AbiReg::Gpr(1), Ty::I64, x0),
            (AbiReg::Gpr(2), Ty::I64, x1),
        ];
        let slot_a = f.new_slot(56, 8, 0);
        let slot_b = f.new_slot(56, 8, 56);
        let p_a = f.new_val(Ty::Ptr);
        let p_b = f.new_val(Ty::Ptr);

        let mut insts = vec![
            Inst::Param { dst: dst_ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: x0, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: x1, ty: Ty::I64, reg: AbiReg::Gpr(2) },
        ];
        // Write 7 I64 fields into `slot_a` (like `intern_predicate` constructing a 56B `Predicate`).
        for k in 0..7u32 {
            let v = f.new_val(Ty::I64);
            let base = if (k & 1) == 0 { x0 } else { x1 };
            insts.push(Inst::IntBinImm { dst: v, ty: Ty::I64, op: IntBinOp::Add, lhs: base, imm: (k as u64) * 10 });
            insts.push(Inst::SlotStore { ty: Ty::I64, slot: slot_a, off: k * 8, val: v });
        }
        // Bounce `slot_a -> slot_b` (56B) then `slot_b -> dst_ptr` (56B) like inlined `middle::Arena::alloc`!
        insts.push(Inst::StackAddr { dst: p_a, slot: slot_a, off: 0 });
        insts.push(Inst::StackAddr { dst: p_b, slot: slot_b, off: 0 });
        insts.push(Inst::MemCpy { dst: p_b, src: p_a, len: 56 });
        insts.push(Inst::MemCpy { dst: dst_ptr, src: p_b, len: 56 });
        f.blocks[b0.index()].insts = insts;
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, dst_ptr)]);

        assert!(run_with_attrs(&mut f, None) > 0);
        crate::mem2reg::run(&mut f);
        crate::gvn::run(&mut f, 3);
        f.verify().expect("valid SSA after Wave 75 56B copy-elision + SROA");

        assert!(f.slots[slot_b.index()].dead, "bounce slot_b (56B) must be completely eliminated!");
        assert!(
            !f.blocks[0].insts.iter().any(|i| matches!(i, Inst::MemCpy { .. } | Inst::SlotCopy { .. })),
            "both 56B copies must collapse straight into direct dst stores: {:?}",
            f.blocks[0].insts
        );

        #[cfg(target_arch = "aarch64")]
        {
            use concorde_codegen::ir::{Caps, ModuleBuf};
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::patch::sym_hash;
            use concorde_gpu::MetalContext;

            let nf = crate::emit_a64::compile_fn(&f).expect("compile _w75_arena_56b");
            assert!(
                nf.unwind.frameless && nf.unwind.frame_bytes == 0,
                "56B Arena::alloc copy-elision must produce 0-byte frameless leaf! frame={}",
                nf.unwind.frame_bytes
            );
            let ctx = MetalContext::host_only();
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 8, funcs: 1, blocks: 1 }).unwrap();
            m.n_funcs = 1;
            m.names = vec!["_w75_arena_56b".into()];
            m.exports = vec![("_w75_arena_56b".into(), 0)];
            m.native_fns = vec![Some(nf)];
            let jit = JitImage::load(&m, JitConfig::default()).expect("JIT load");
            let fun: extern "C" fn(*mut u64, u64, u64) -> *mut u64 =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w75_arena_56b")).unwrap() as usize) };
            let mut out = [0u64; 7];
            let ret = fun(out.as_mut_ptr(), 100, 1000);
            assert_eq!(ret, out.as_mut_ptr());
            assert_eq!(out, [100, 1010, 120, 1030, 140, 1050, 160]);
        }
    }

    #[test]
    fn wave76_preserves_opaque_64b_slotcopy_without_gpr_explosion() {
        // Opaque 64B `SlotCopy(s1, 0, s0, 0, 64)` with zero scalar field accesses MUST stay a compact NEON
        // `SlotCopy` instead of exploding into 8 scalar `I64` loads+stores that spill callee-saved `x20..x27`!
        let mut f = SsaFn::new(0, "_w76_opaque_64b".into());
        let b0 = f.new_block();
        let src_p = f.new_val(Ty::Ptr);
        let dst_p = f.new_val(Ty::Ptr);
        let s0 = f.new_slot(64, 8, 0);
        let s1 = f.new_slot(64, 8, 64);
        let p0 = f.new_val(Ty::Ptr);
        let p1 = f.new_val(Ty::Ptr);
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, src_p), (AbiReg::Gpr(1), Ty::Ptr, dst_p)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: src_p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: dst_p, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::StackAddr { dst: p0, slot: s0, off: 0 },
            Inst::StackAddr { dst: p1, slot: s1, off: 0 },
            // Escaping call keeps s0/s1 opaque across call so copy-elision cannot eliminate s1.
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p0)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::SlotCopy { dst_slot: s1, dst_off: 0, src_slot: s0, src_off: 0, len: 64 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p1), (AbiReg::Gpr(1), Ty::Ptr, dst_p)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![]);

        let _ = run(&mut f);
        f.verify().expect("valid SSA");
        assert!(
            f.blocks[0].insts.iter().any(|i| matches!(*i, Inst::SlotCopy { len: 64, .. })),
            "opaque 64B SlotCopy must NOT be shredded into 8 scalar GPRs: {:?}",
            f.blocks[0].insts
        );
    }

    #[test]
    fn wave83_cross_block_ptr_temp_and_const_loadidx_storeidx_dissolve_slots() {
        // 1. Cross-block `slot_ptr` forwarding across single-pred branch (`Option`/`&self` temp pattern) +
        // 2. Constant-index `StoreIdx`/`LoadIdx` on a local `[u64; 2]` stack array slot.
        let mut f = SsaFn::new(0, "_w83_sroa_xblock_loadidx".into());
        let b0 = f.new_block();
        let b1 = f.new_block();
        let b2 = f.new_block();
        let cond = f.new_val(Ty::I64);
        let x = f.new_val(Ty::I64);
        let c1 = f.new_val(Ty::I64);
        let s_opt = f.new_slot(16, 8, 0);
        let s_ptr_tmp = f.new_slot(8, 8, 16);
        let s_arr = f.new_slot(16, 8, 24);
        let p_opt = f.new_val(Ty::Ptr);
        let p_arr = f.new_val(Ty::Ptr);
        let p_loaded = f.new_val(Ty::Ptr);
        let v_opt = f.new_val(Ty::I64);
        let v_arr = f.new_val(Ty::I64);
        let sum = f.new_val(Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::I64, cond), (AbiReg::Gpr(1), Ty::I64, x)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: cond, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: c1, ty: Ty::I64, val: 1 },
            Inst::SlotStore { ty: Ty::I64, slot: s_opt, off: 8, val: x },
            Inst::StackAddr { dst: p_opt, slot: s_opt, off: 0 },
            Inst::SlotStore { ty: Ty::Ptr, slot: s_ptr_tmp, off: 0, val: p_opt },
            Inst::StackAddr { dst: p_arr, slot: s_arr, off: 0 },
            Inst::StoreIdx { ty: Ty::I64, base: p_arr, idx: c1, scale: 3, val: x },
        ];
        f.blocks[b0.index()].term =
            Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Ne, lhs: cond, imm: 0, then_bb: b1, else_bb: b2 };
        f.blocks[b1.index()].insts = vec![
            Inst::SlotLoad { dst: p_loaded, ty: Ty::Ptr, slot: s_ptr_tmp, off: 0 },
            Inst::Load { dst: v_opt, ty: Ty::I64, ptr: p_loaded, off: 8 },
            Inst::LoadIdx { dst: v_arr, ty: Ty::I64, base: p_arr, idx: c1, scale: 3 },
            Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: v_opt, rhs: v_arr },
        ];
        f.blocks[b1.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);
        f.blocks[b2.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, x)]);

        assert!(run(&mut f) > 0);
        f.verify().expect("valid SSA after SROA");
        assert!(
            !f.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, Inst::StackAddr { .. })),
            "both s_opt (via cross-block ptr temp) and s_arr (via const LoadIdx/StoreIdx) must dissolve with 0 StackAddr: {:?}",
            f.blocks
        );
        let promoted = crate::mem2reg::run(&mut f);
        assert!(promoted >= 2, "expected both s_opt[8] and s_arr[8] to promote in mem2reg, got {promoted}");
        f.verify().expect("valid SSA after mem2reg");
    }

    #[test]
    fn wave84_single_write_ptr_temp_dissolves_across_loop_and_diamond() {
        // Single-write pointer temp (`LockGuard`/`RawTable::find` pattern): `s_ptr_tmp = StackAddr(s_data)` in `b0`,
        // loaded inside a 2-pred loop `b_hdr` AND after a multi-pred diamond `b_exit` -> dissolves completely!
        let mut f = SsaFn::new(0, "_w84_sole_ptr_temp_loop".into());
        let b0 = f.new_block();
        let b_hdr = f.new_block();
        let b_body = f.new_block();
        let b_exit = f.new_block();
        let n = f.new_val(Ty::I64);
        let init_x = f.new_val(Ty::I64);
        let c0 = f.new_val(Ty::I64);
        let iv = f.new_val(Ty::I64);
        let acc = f.new_val(Ty::I64);
        let next_iv = f.new_val(Ty::I64);
        let next_acc = f.new_val(Ty::I64);
        let s_data = f.new_slot(16, 8, 0);
        let s_ptr_tmp = f.new_slot(8, 8, 16);
        let p_data = f.new_val(Ty::Ptr);
        let p_in_loop = f.new_val(Ty::Ptr);
        let v_in_loop = f.new_val(Ty::I64);
        let p_at_exit = f.new_val(Ty::Ptr);
        let v_at_exit = f.new_val(Ty::I64);
        let ret_v = f.new_val(Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::I64, n), (AbiReg::Gpr(1), Ty::I64, init_x)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: init_x, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
            Inst::SlotStore { ty: Ty::I64, slot: s_data, off: 8, val: init_x },
            Inst::StackAddr { dst: p_data, slot: s_data, off: 0 },
            Inst::SlotStore { ty: Ty::Ptr, slot: s_ptr_tmp, off: 0, val: p_data },
        ];
        f.blocks[b0.index()].term = Terminator::Jump(b_hdr);
        f.blocks[b_hdr.index()].phis = vec![
            Phi { dst: iv, ty: Ty::I64, args: vec![(b0, c0), (b_body, next_iv)] },
            Phi { dst: acc, ty: Ty::I64, args: vec![(b0, c0), (b_body, next_acc)] },
        ];
        f.blocks[b_hdr.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: n, then_bb: b_body, else_bb: b_exit };
        f.blocks[b_body.index()].insts = vec![
            Inst::SlotLoad { dst: p_in_loop, ty: Ty::Ptr, slot: s_ptr_tmp, off: 0 },
            Inst::Load { dst: v_in_loop, ty: Ty::I64, ptr: p_in_loop, off: 8 },
            Inst::IntBin { dst: next_acc, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: v_in_loop },
            Inst::IntBinImm { dst: next_iv, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
        ];
        f.blocks[b_body.index()].term = Terminator::Jump(b_hdr);
        f.blocks[b_exit.index()].insts = vec![
            Inst::SlotLoad { dst: p_at_exit, ty: Ty::Ptr, slot: s_ptr_tmp, off: 0 },
            Inst::Load { dst: v_at_exit, ty: Ty::I64, ptr: p_at_exit, off: 8 },
            Inst::IntBin { dst: ret_v, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: v_at_exit },
        ];
        f.blocks[b_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ret_v)]);

        assert!(run(&mut f) > 0);
        f.verify().expect("valid SSA after SROA");
        assert!(
            !f.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, Inst::StackAddr { .. })),
            "single-write pointer temp across loop header must dissolve all StackAddrs: {:?}",
            f.blocks
        );
        let promoted = crate::mem2reg::run(&mut f);
        assert!(promoted >= 1, "s_data[8] must promote in mem2reg after loop ptr-temp dissolves");
        f.verify().expect("valid SSA after mem2reg");
    }

    #[test]
    fn wave91_sroa_propagates_ptr_origin_across_slotcopy_and_promotes_target() {
        // Struct holding `(&local_data, tag)` copied via `SlotCopy(s_dst, 0, s_src, 0, 16)`:
        // `sroa` must propagate `slot_ptr` across `SlotCopy` so `SlotLoad(s_dst, 0); Load(p, 0)` dissolves into
        // `SlotLoad(s_data, 0)` and promotes cleanly to zero StackAddrs!
        let mut f = SsaFn::new(0, "_w91_slotcopy_ptr_prop".into());
        let b0 = f.new_block();
        let s_data = f.new_slot(8, 8, 0);
        let s_src = f.new_slot(16, 8, 8);
        let s_dst = f.new_slot(16, 8, 24);
        let x = f.new_val(Ty::I64);
        let tag = f.new_val(Ty::I64);
        let p_data = f.new_val(Ty::Ptr);
        let p_loaded = f.new_val(Ty::Ptr);
        let val = f.new_val(Ty::I64);
        let out = f.new_val(Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::I64, x), (AbiReg::Gpr(1), Ty::I64, tag)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: tag, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::SlotStore { ty: Ty::I64, slot: s_data, off: 0, val: x },
            Inst::StackAddr { dst: p_data, slot: s_data, off: 0 },
            Inst::SlotStore { ty: Ty::Ptr, slot: s_src, off: 0, val: p_data },
            Inst::SlotStore { ty: Ty::I64, slot: s_src, off: 8, val: tag },
            Inst::SlotCopy { dst_slot: s_dst, dst_off: 0, src_slot: s_src, src_off: 0, len: 16 },
            Inst::SlotLoad { dst: p_loaded, ty: Ty::Ptr, slot: s_dst, off: 0 },
            Inst::Load { dst: val, ty: Ty::I64, ptr: p_loaded, off: 0 },
            Inst::IntBin { dst: out, ty: Ty::I64, op: IntBinOp::Add, lhs: val, rhs: tag },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);

        assert!(run(&mut f) > 0);
        f.verify().expect("valid SSA after SROA");
        assert!(
            !f.blocks[b0.index()].insts.iter().any(|i| matches!(i, Inst::StackAddr { .. } | Inst::Load { .. })),
            "SlotCopy must propagate ptr_origin so Load dissolves to SlotLoad and StackAddr vanishes: {:?}",
            f.blocks[b0.index()].insts
        );
    }
}
