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

use concorde_cpu::{FxMap, FxSet};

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
    let mut cfg_cache = None;
    run_with_attrs_cached(f, attrs, &mut cfg_cache)
}

pub(crate) fn run_with_attrs_cached(
    f: &mut SsaFn,
    attrs: Option<&[FnAttrs]>,
    cfg_cache: &mut Option<(DomTree, Vec<Vec<BlockId>>)>,
) -> usize {
    if f.slots.is_empty() || f.blocks.is_empty() {
        return 0;
    }
    crate::check::pass(f, "sroa", |f| run_with_attrs_pass(f, attrs, cfg_cache))
}

fn run_with_attrs_pass(
    f: &mut SsaFn,
    attrs: Option<&[FnAttrs]>,
    dom_preds: &mut Option<(DomTree, Vec<Vec<BlockId>>)>,
) -> usize {
    if f.slots.is_empty() || f.blocks.is_empty() {
        return 0;
    }

    let mut progress = 0usize;
    let (p1, mut ptr_origin) = rewrite_stack_addr_derefs(f, dom_preds, false);
    progress += p1;
    let p_realign = elide_unobserved_stack_realign(f, dom_preds);
    if p_realign > 0 {
        progress += p_realign;
        let (p1a, po_a) = rewrite_stack_addr_derefs(f, dom_preds, true);
        progress += p1a;
        ptr_origin = po_a;
    }
    let p_ro = elide_readonly_rodata_slot_copies(f, attrs, dom_preds);
    if p_ro > 0 {
        progress += p_ro;
        let (p1r, po_r) = rewrite_stack_addr_derefs(f, dom_preds, true);
        progress += p1r;
        ptr_origin = po_r;
    }
    if mem_opt::elide_copies_cached(f, attrs, dom_preds) {
        progress += 1;
        let (p1b, po2) = rewrite_stack_addr_derefs(f, dom_preds, true);
        progress += p1b;
        ptr_origin = po2;
    }
    let rpo_opt = dom_preds.as_ref().and_then(|(d, _)| (d.idom.len() == f.blocks.len()).then_some(d.rpo.as_slice()));
    progress += scalarize_slot_copies(f, &ptr_origin, attrs, rpo_opt);
    let esc_ranges = compute_slot_esc_ranges(f, attrs, true, rpo_opt);
    let p3 = decompose_mixed_width_slots(f, &esc_ranges);
    progress += p3;
    // `decompose_mixed_width_slots` only rewrites unescaped `SlotLoad`/`SlotStore`s and never changes
    // `StackAddr`/`Load`/`Store`/`MemCpy`/`Call`, so `esc_ranges` stays valid for `split_aggregate_slots`.
    progress += split_aggregate_slots(f, &esc_ranges);
    // Phase 5 (Stage-2 / `-O2+` only when interprocedural `FnAttrs` are available — zero Stage-1 `lift` overhead!):
    // Promote hot scalar fields of uncaptured escaped structs (e.g. `MetadataDecodeContext.opaque.current` in
    // `provide_extern::generics_of` & `Ty::decode`, or `Vec.len` in `Lexer::lex_token_trees`) into non-escaping
    // shadow slots synced ONLY around `no_capture` calls/sync ops so `mem2reg` promotes every diamond & loop to GPRs!
    if let Some(fa) = attrs {
        progress += promote_uncaptured_escaped_fields(f, fa, &esc_ranges, rpo_opt);
    }
    progress
}

#[inline]
fn overlaps_esc(ranges: &[(u32, u32)], lo: u32, hi: u32) -> bool {
    ranges.iter().any(|&(elo, ehi)| lo < ehi && elo < hi)
}

/// Wave 105 (`#2441` §1): Computes exact escaped byte-interval sets `esc_ranges[si]: Vec<(u32, u32)>` per `StackSlot`
/// (instead of a single `min_esc_off` watermark!) using `FnAttrs::arg_access_max_bytes` (`no_capture` `Gpr(0)`/`Gpr(8)`
/// bounded calls), `MemCpy`, and direct `Load`/`Store` extents! Any local variable in a shared `lift.rs` stack frame
/// disjoint from every escaped interval (e.g. above a bounded `sret`/`LockGuard`/`&mut self`/`MemCpy` temp) splits out
/// cleanly and promotes to SSA registers via `mem2reg`!
fn compute_slot_esc_ranges(
    f: &SsaFn,
    attrs: Option<&[FnAttrs]>,
    include_memcpy: bool,
    rpo_hint: Option<&[BlockId]>,
) -> Vec<Vec<(u32, u32)>> {
    let ns = f.slots.len();
    let mut esc: Vec<Vec<(u32, u32)>> = vec![Vec::new(); ns];
    if ns == 0 || !f.blocks.iter().any(|b| b.insts.iter().any(|i| matches!(i, Inst::StackAddr { .. }))) {
        return esc;
    }

    let owned_rpo;
    let rpo: &[BlockId] = match rpo_hint {
        Some(r) => r,
        None => {
            owned_rpo = f.rpo();
            &owned_rpo
        }
    };
    let nv = f.val_ty.len();
    let mut const_val: Vec<Option<i64>> = vec![None; nv];
    // `(slot, orig_off, cur_off)`: `orig_off` is the minimum `StackAddr` base offset (never increases across
    // positive pointer arithmetic like `Add(base, +56)` in reversed loops!), while `cur_off` is the exact
    // current byte offset for direct `Load`/`Store`/`VecLoad`/`VecStore`/`MemCpy`/bounded-`Call` accesses.
    let mut ptr_origin: Vec<Option<(SlotId, i64, i64)>> = vec![None; nv];
    // Track `StackAddr` slot provenance across `SlotStore -> SlotLoad` hops lazily (0 allocations in the 99% case
    // where no `StackAddr` is stored into a slot) so dynamic/negative `PtrIdx`/`IntBin` on a reloaded stack pointer
    // still conservatively poisons `[0..u32::MAX)` on the origin slot!
    let mut slot_stored_origins: Vec<Vec<SlotId>> = Vec::new();
    let mut loaded_origins: Vec<Vec<SlotId>> = Vec::new();
    let push_uniq = |dst: &mut Vec<SlotId>, s: SlotId| {
        if !dst.contains(&s) {
            dst.push(s);
        }
    };
    let collect_origins = |v: Val, po: &[Option<(SlotId, i64, i64)>], lo: &[Vec<SlotId>], out: &mut Vec<SlotId>| {
        if let Some((s, _, _)) = po[v.index()] {
            push_uniq(out, s);
        }
        if !lo.is_empty() {
            for &s in &lo[v.index()] {
                push_uniq(out, s);
            }
        }
    };
    for &b in rpo {
        for inst in &f.blocks[b.index()].insts {
            match *inst {
                Inst::Const { dst, val, .. } => {
                    const_val[dst.index()] = Some(val as i64);
                }
                Inst::StackAddr { dst, slot, off } => {
                    ptr_origin[dst.index()] = Some((slot, off as i64, off as i64));
                }
                Inst::Copy { dst, src, .. } => {
                    ptr_origin[dst.index()] = ptr_origin[src.index()];
                    const_val[dst.index()] = const_val[src.index()];
                    if !loaded_origins.is_empty() && !loaded_origins[src.index()].is_empty() {
                        loaded_origins[dst.index()] = loaded_origins[src.index()].clone();
                    }
                }
                Inst::Bitcast { dst, dst_ty, src }
                    if matches!(dst_ty, Ty::Ptr | Ty::I64)
                        && matches!(f.val_ty[src.index()], Ty::Ptr | Ty::I64) =>
                {
                    ptr_origin[dst.index()] = ptr_origin[src.index()];
                    const_val[dst.index()] = const_val[src.index()];
                    if !loaded_origins.is_empty() && !loaded_origins[src.index()].is_empty() {
                        loaded_origins[dst.index()] = loaded_origins[src.index()].clone();
                    }
                }
                Inst::IntBinImm { dst, ty, op: IntBinOp::Add, lhs, imm } if matches!(ty, Ty::Ptr | Ty::I64) => {
                    if let Some((s, orig, off)) = ptr_origin[lhs.index()] {
                        let cur = off.wrapping_add(imm as i64);
                        ptr_origin[dst.index()] = Some((s, orig.min(cur), cur));
                    }
                    if !loaded_origins.is_empty() && !loaded_origins[lhs.index()].is_empty() {
                        loaded_origins[dst.index()] = loaded_origins[lhs.index()].clone();
                    }
                }
                Inst::IntBinImm { dst, ty, op: IntBinOp::Sub, lhs, imm } if matches!(ty, Ty::Ptr | Ty::I64) => {
                    if let Some((s, orig, off)) = ptr_origin[lhs.index()] {
                        let cur = off.wrapping_sub(imm as i64);
                        ptr_origin[dst.index()] = Some((s, orig.min(cur), cur));
                    }
                    if !loaded_origins.is_empty() && !loaded_origins[lhs.index()].is_empty() {
                        loaded_origins[dst.index()] = loaded_origins[lhs.index()].clone();
                    }
                }
                Inst::IntBin { dst, ty, op: IntBinOp::Add, lhs, rhs } if matches!(ty, Ty::Ptr | Ty::I64) => {
                    if let (Some((s, orig, off)), Some(k)) = (ptr_origin[lhs.index()], const_val[rhs.index()]) {
                        let cur = off.wrapping_add(k);
                        ptr_origin[dst.index()] = Some((s, orig.min(cur), cur));
                    } else if let (Some(k), Some((s, orig, off))) = (const_val[lhs.index()], ptr_origin[rhs.index()]) {
                        let cur = off.wrapping_add(k);
                        ptr_origin[dst.index()] = Some((s, orig.min(cur), cur));
                    }
                    if ptr_origin[dst.index()].is_none()
                        && (ptr_origin[lhs.index()].is_some()
                            || ptr_origin[rhs.index()].is_some()
                            || (!loaded_origins.is_empty()
                                && (!loaded_origins[lhs.index()].is_empty()
                                    || !loaded_origins[rhs.index()].is_empty())))
                    {
                        let mut tmp = Vec::new();
                        collect_origins(lhs, &ptr_origin, &loaded_origins, &mut tmp);
                        collect_origins(rhs, &ptr_origin, &loaded_origins, &mut tmp);
                        if !tmp.is_empty() {
                            if loaded_origins.is_empty() {
                                loaded_origins.resize(nv, Vec::new());
                            }
                            loaded_origins[dst.index()] = tmp;
                        }
                    }
                }
                Inst::PtrIdx { dst, base, idx, scale } => {
                    if let (Some((s, orig, off)), Some(iv)) = (ptr_origin[base.index()], const_val[idx.index()])
                        && scale <= 4
                    {
                        let cur = off.wrapping_add(iv.wrapping_shl(scale as u32));
                        ptr_origin[dst.index()] = Some((s, orig.min(cur), cur));
                    } else if !loaded_origins.is_empty() && !loaded_origins[base.index()].is_empty() {
                        loaded_origins[dst.index()] = loaded_origins[base.index()].clone();
                    }
                }
                Inst::SlotStore { ty, slot, val, .. } if matches!(ty, Ty::Ptr | Ty::I64) => {
                    if ptr_origin[val.index()].is_some()
                        || (!loaded_origins.is_empty() && !loaded_origins[val.index()].is_empty())
                    {
                        let mut tmp = Vec::new();
                        collect_origins(val, &ptr_origin, &loaded_origins, &mut tmp);
                        if !tmp.is_empty() {
                            if slot_stored_origins.is_empty() {
                                slot_stored_origins.resize(ns, Vec::new());
                            }
                            for s in tmp {
                                push_uniq(&mut slot_stored_origins[slot.index()], s);
                            }
                        }
                    }
                }
                Inst::SlotLoad { dst, ty, slot, .. }
                    if matches!(ty, Ty::Ptr | Ty::I64)
                        && !slot_stored_origins.is_empty()
                        && !slot_stored_origins[slot.index()].is_empty() =>
                {
                    if loaded_origins.is_empty() {
                        loaded_origins.resize(nv, Vec::new());
                    }
                    loaded_origins[dst.index()] = slot_stored_origins[slot.index()].clone();
                }
                _ => {}
            }
        }
    }

    let add_range = |esc: &mut [Vec<(u32, u32)>], s: SlotId, lo: u32, hi: u32| {
        if lo >= hi {
            return;
        }
        let v = &mut esc[s.index()];
        if v.len() == 1 && v[0] == (0, u32::MAX) {
            return;
        }
        if lo == 0 && hi == u32::MAX {
            v.clear();
            v.push((0, u32::MAX));
            return;
        }
        v.push((lo, hi));
    };

    let mark_unbounded = |esc: &mut [Vec<(u32, u32)>], v: Val| {
        if let Some((s, orig, cur)) = ptr_origin.get(v.index()).copied().flatten() {
            let min_off = orig.min(cur);
            let lo = if min_off < 0 { 0u32 } else { (min_off as u64).min(u32::MAX as u64) as u32 };
            add_range(esc, s, lo, u32::MAX);
        }
    };

    for b in &f.blocks {
        for phi in &b.phis {
            for &(_, v) in &phi.args {
                mark_unbounded(&mut esc, v);
            }
        }
        b.term.for_each_use(|v| mark_unbounded(&mut esc, v));
        for inst in &b.insts {
            match *inst {
                Inst::StackAddr { .. } => {}
                Inst::Copy { dst, .. }
                | Inst::Bitcast { dst, .. }
                | Inst::IntBinImm { dst, op: IntBinOp::Add | IntBinOp::Sub, .. }
                    if ptr_origin[dst.index()].is_some() => {}
                Inst::IntBin { dst, op: IntBinOp::Add, .. } | Inst::PtrIdx { dst, .. }
                    if ptr_origin[dst.index()].is_some() => {}
                Inst::IntBin { lhs, rhs, .. } | Inst::PtrIdx { base: lhs, idx: rhs, .. } => {
                    // Dynamic pointer arithmetic (unknown sign): conservatively poison whole slot `[0..u32::MAX)`.
                    if let Some((s, _, _)) = ptr_origin.get(lhs.index()).copied().flatten() {
                        add_range(&mut esc, s, 0, u32::MAX);
                    }
                    if let Some((s, _, _)) = ptr_origin.get(rhs.index()).copied().flatten() {
                        add_range(&mut esc, s, 0, u32::MAX);
                    }
                    if !loaded_origins.is_empty() {
                        for &s in &loaded_origins[lhs.index()] {
                            add_range(&mut esc, s, 0, u32::MAX);
                        }
                        for &s in &loaded_origins[rhs.index()] {
                            add_range(&mut esc, s, 0, u32::MAX);
                        }
                    }
                }
                Inst::LoadIdx { base, idx, .. } => {
                    if let Some((s, _, _)) = ptr_origin.get(base.index()).copied().flatten() {
                        add_range(&mut esc, s, 0, u32::MAX);
                    }
                    if !loaded_origins.is_empty() {
                        for &s in &loaded_origins[base.index()] {
                            add_range(&mut esc, s, 0, u32::MAX);
                        }
                    }
                    mark_unbounded(&mut esc, idx);
                }
                Inst::StoreIdx { base, idx, val, .. } => {
                    if let Some((s, _, _)) = ptr_origin.get(base.index()).copied().flatten() {
                        add_range(&mut esc, s, 0, u32::MAX);
                    }
                    if !loaded_origins.is_empty() {
                        for &s in &loaded_origins[base.index()] {
                            add_range(&mut esc, s, 0, u32::MAX);
                        }
                    }
                    mark_unbounded(&mut esc, idx);
                    mark_unbounded(&mut esc, val);
                }
                Inst::MemCpy { dst, src, len } => {
                    if include_memcpy && len > 0 {
                        for p in [dst, src] {
                            if let Some((s, _, off)) = ptr_origin.get(p.index()).copied().flatten() {
                                if off >= 0 && (off as u64) < u32::MAX as u64 {
                                    let lo = off as u32;
                                    add_range(&mut esc, s, lo, lo.saturating_add(len));
                                } else {
                                    add_range(&mut esc, s, 0, u32::MAX);
                                }
                            }
                        }
                    }
                }
                Inst::Load { ty, ptr, off, .. } => {
                    if let Some((s, _, bo)) = ptr_origin.get(ptr.index()).copied().flatten() {
                        let tot = bo.saturating_add(off as i64);
                        if tot >= 0 && (tot as u64) < u32::MAX as u64 {
                            let lo = tot as u32;
                            add_range(&mut esc, s, lo, lo.saturating_add(ty.bytes()));
                        } else {
                            add_range(&mut esc, s, 0, u32::MAX);
                        }
                    }
                }
                Inst::Store { ty, ptr, off, val } => {
                    mark_unbounded(&mut esc, val);
                    if let Some((s, _, bo)) = ptr_origin.get(ptr.index()).copied().flatten() {
                        let tot = bo.saturating_add(off as i64);
                        if tot >= 0 && (tot as u64) < u32::MAX as u64 {
                            let lo = tot as u32;
                            add_range(&mut esc, s, lo, lo.saturating_add(ty.bytes()));
                        } else {
                            add_range(&mut esc, s, 0, u32::MAX);
                        }
                    }
                }
                Inst::VecLoad { ptr, off, .. } => {
                    if let Some((s, _, bo)) = ptr_origin.get(ptr.index()).copied().flatten() {
                        let tot = bo.saturating_add(off as i64);
                        if tot >= 0 && (tot as u64) < u32::MAX as u64 {
                            let lo = tot as u32;
                            add_range(&mut esc, s, lo, lo.saturating_add(16));
                        } else {
                            add_range(&mut esc, s, 0, u32::MAX);
                        }
                    }
                }
                Inst::VecStore { ptr, off, val } => {
                    mark_unbounded(&mut esc, val);
                    if let Some((s, _, bo)) = ptr_origin.get(ptr.index()).copied().flatten() {
                        let tot = bo.saturating_add(off as i64);
                        if tot >= 0 && (tot as u64) < u32::MAX as u64 {
                            let lo = tot as u32;
                            add_range(&mut esc, s, lo, lo.saturating_add(16));
                        } else {
                            add_range(&mut esc, s, 0, u32::MAX);
                        }
                    }
                }
                Inst::Call(ref ci) => {
                    if let CallTarget::Indirect(fp) = ci.target {
                        mark_unbounded(&mut esc, fp);
                    }
                    let callee_a = match ci.target {
                        CallTarget::Direct(cid) => attrs.and_then(|a| a.get(cid as usize)).copied(),
                        _ => None,
                    };
                    for &(reg, _, a) in &ci.args {
                        if let Some((s, orig, bo)) = ptr_origin.get(a.index()).copied().flatten() {
                            if bo >= 0
                                && (bo as u64) < u32::MAX as u64
                                && let (Some(ca), AbiReg::Gpr(r)) = (callee_a, reg)
                                && ca.arg_no_capture(r)
                                && let Some(max_b) = ca.arg_access_max_bytes(r)
                            {
                                if max_b > 0 {
                                    let lo = bo as u32;
                                    add_range(&mut esc, s, lo, lo.saturating_add(max_b));
                                }
                            } else {
                                let min_off = orig.min(bo);
                                let lo = if min_off < 0 { 0u32 } else { (min_off as u64).min(u32::MAX as u64) as u32 };
                                add_range(&mut esc, s, lo, u32::MAX);
                            }
                        }
                    }
                }
                _ => {
                    inst.for_each_use(|v| mark_unbounded(&mut esc, v));
                }
            }
        }
    }

    for ranges in &mut esc {
        if ranges.len() > 1 {
            ranges.sort_unstable();
            let mut w = 0usize;
            for i in 0..ranges.len() {
                let (lo, hi) = ranges[i];
                if w > 0 && lo <= ranges[w - 1].1 {
                    if hi > ranges[w - 1].1 {
                        ranges[w - 1].1 = hi;
                    }
                } else {
                    ranges[w] = (lo, hi);
                    w += 1;
                }
            }
            ranges.truncate(w);
        }
    }
    esc
}

/// Wave 122 (`#3274`/`#3276`): Eliminates read-only `MemCpy(dst_slot[lo..hi), rodata_ptr, len)` copies where
/// `rodata_ptr` is derived strictly from `GlobalAddr(GlobalKind::Rodata(_))` (immutable forever!) and every access to
/// `dst_slot[lo..hi)` is a dominated read (`SlotLoad`, `SlotCopy.src`, or read-only `StackAddr` -> `Load`/`VecLoad`/
/// `LoadIdx`/`MemCpy.src`). Rewrites all reads to read directly from `rodata_ptr` and deletes the `MemCpy`; iterates
/// up to 4 rounds so chained copies (e.g. `blake3`'s `MSG_SCHEDULE` `896 B -> 128 B` per round) vanish completely!
fn elide_readonly_rodata_slot_copies(
    f: &mut SsaFn,
    attrs: Option<&[FnAttrs]>,
    dom_preds: &mut Option<(DomTree, Vec<Vec<BlockId>>)>,
) -> usize {
    let mut has_rodata = false;
    let mut has_memcpy = false;
    for b in &f.blocks {
        for inst in &b.insts {
            match *inst {
                Inst::GlobalAddr { kind: GlobalKind::Rodata(_), .. } => has_rodata = true,
                Inst::MemCpy { len, .. } if len > 0 => has_memcpy = true,
                _ => {}
            }
            if has_rodata && has_memcpy {
                break;
            }
        }
        if has_rodata && has_memcpy {
            break;
        }
    }
    if !has_rodata || !has_memcpy {
        return 0;
    }

    #[derive(Clone, Copy)]
    struct CandCopy {
        bb: BlockId,
        ii: usize,
        dst_slot: SlotId,
        lo: u32,
        hi: u32,
        src: Val,
        dst_val: Val,
    }

    #[inline]
    fn strictly_dom(dom: &DomTree, def_bb: BlockId, def_ii: usize, use_bb: BlockId, use_ii: usize) -> bool {
        (def_bb == use_bb && def_ii < use_ii) || (def_bb != use_bb && dom.dominates(def_bb, use_bb))
    }

    let mut total_elided = 0usize;

    for _round in 0..4 {
        if dom_preds.as_ref().is_none_or(|(d, _)| d.idom.len() != f.blocks.len()) {
            *dom_preds = Some(DomTree::compute_with_preds(f));
        }
        let dom = &dom_preds.as_ref().unwrap().0;
        let rpo = &dom.rpo;
        let nv = f.val_ty.len();
        let ns = f.slots.len();

        let mut const_val: Vec<Option<i64>> = vec![None; nv];
        // Exact constant offset from a `StackAddr`.
        let mut ptr_origin: Vec<Option<(SlotId, i64)>> = vec![None; nv];
        // Any value derived from a `StackAddr`: `(slot, root_sa_val, root_sa_off, has_sub_or_neg)`.
        let mut ptr_root: Vec<Option<(SlotId, Val, i32, bool)>> = vec![None; nv];
        let mut is_rodata_ptr: Vec<bool> = vec![false; nv];
        let mut def_loc: Vec<Option<(BlockId, usize)>> = vec![None; nv];
        let mut cands: Vec<CandCopy> = Vec::new();

        for &bb in rpo {
            for (ii, inst) in f.blocks[bb.index()].insts.iter().enumerate() {
                if let Some(d) = inst.dst() {
                    def_loc[d.index()] = Some((bb, ii));
                }
                match *inst {
                    Inst::Const { dst, val, .. } => {
                        const_val[dst.index()] = Some(val as i64);
                    }
                    Inst::GlobalAddr { dst, kind: GlobalKind::Rodata(_) } => {
                        is_rodata_ptr[dst.index()] = true;
                    }
                    Inst::StackAddr { dst, slot, off } => {
                        ptr_origin[dst.index()] = Some((slot, off as i64));
                        ptr_root[dst.index()] = Some((slot, dst, off, off < 0));
                    }
                    Inst::Copy { dst, src, .. } => {
                        const_val[dst.index()] = const_val[src.index()];
                        ptr_origin[dst.index()] = ptr_origin[src.index()];
                        ptr_root[dst.index()] = ptr_root[src.index()];
                        is_rodata_ptr[dst.index()] = is_rodata_ptr[src.index()];
                    }
                    Inst::Bitcast { dst, dst_ty, src }
                        if matches!(dst_ty, Ty::Ptr | Ty::I64)
                            && matches!(f.val_ty[src.index()], Ty::Ptr | Ty::I64) =>
                    {
                        const_val[dst.index()] = const_val[src.index()];
                        ptr_origin[dst.index()] = ptr_origin[src.index()];
                        ptr_root[dst.index()] = ptr_root[src.index()];
                        is_rodata_ptr[dst.index()] = is_rodata_ptr[src.index()];
                    }
                    Inst::IntBinImm { dst, ty, op: IntBinOp::Add, lhs, imm } if matches!(ty, Ty::Ptr | Ty::I64) => {
                        if let Some((s, off)) = ptr_origin[lhs.index()]
                            && let Some(no) = off.checked_add(imm as i64)
                        {
                            ptr_origin[dst.index()] = Some((s, no));
                        }
                        if let Some((s, r, ro, neg)) = ptr_root[lhs.index()] {
                            ptr_root[dst.index()] = Some((s, r, ro, neg || (imm as i64) < 0));
                        }
                        if is_rodata_ptr[lhs.index()] {
                            is_rodata_ptr[dst.index()] = true;
                        }
                    }
                    Inst::IntBinImm { dst, ty, op: IntBinOp::Sub, lhs, imm } if matches!(ty, Ty::Ptr | Ty::I64) => {
                        if let Some((s, off)) = ptr_origin[lhs.index()]
                            && let Some(no) = off.checked_sub(imm as i64)
                        {
                            ptr_origin[dst.index()] = Some((s, no));
                        }
                        if let Some((s, r, ro, _)) = ptr_root[lhs.index()] {
                            ptr_root[dst.index()] = Some((s, r, ro, true));
                        }
                        if is_rodata_ptr[lhs.index()] {
                            is_rodata_ptr[dst.index()] = true;
                        }
                    }
                    Inst::IntBin { dst, ty, op: IntBinOp::Add, lhs, rhs } if matches!(ty, Ty::Ptr | Ty::I64) => {
                        if let (Some((s, off)), Some(k)) = (ptr_origin[lhs.index()], const_val[rhs.index()])
                            && let Some(no) = off.checked_add(k)
                        {
                            ptr_origin[dst.index()] = Some((s, no));
                        } else if let (Some(k), Some((s, off))) = (const_val[lhs.index()], ptr_origin[rhs.index()])
                            && let Some(no) = off.checked_add(k)
                        {
                            ptr_origin[dst.index()] = Some((s, no));
                        }
                        match (ptr_root[lhs.index()], ptr_root[rhs.index()]) {
                            (Some((s, r, ro, neg)), None) => {
                                let k_neg = const_val[rhs.index()].is_some_and(|k| k < 0);
                                ptr_root[dst.index()] = Some((s, r, ro, neg || k_neg));
                            }
                            (None, Some((s, r, ro, neg))) => {
                                let k_neg = const_val[lhs.index()].is_some_and(|k| k < 0);
                                ptr_root[dst.index()] = Some((s, r, ro, neg || k_neg));
                            }
                            _ => {}
                        }
                        if (is_rodata_ptr[lhs.index()] && ptr_root[rhs.index()].is_none())
                            || (is_rodata_ptr[rhs.index()] && ptr_root[lhs.index()].is_none())
                        {
                            is_rodata_ptr[dst.index()] = true;
                        }
                    }
                    Inst::PtrIdx { dst, base, idx, scale } => {
                        if let (Some((s, off)), Some(iv)) = (ptr_origin[base.index()], const_val[idx.index()])
                            && scale <= 4
                            && let Some(delta) = iv.checked_shl(scale as u32)
                            && let Some(no) = off.checked_add(delta)
                        {
                            ptr_origin[dst.index()] = Some((s, no));
                        }
                        if let Some((s, r, ro, neg)) = ptr_root[base.index()] {
                            ptr_root[dst.index()] = Some((s, r, ro, neg));
                        }
                        if is_rodata_ptr[base.index()] {
                            is_rodata_ptr[dst.index()] = true;
                        }
                    }
                    Inst::Select { dst, tval, fval, .. } => {
                        if is_rodata_ptr[tval.index()] && is_rodata_ptr[fval.index()] {
                            is_rodata_ptr[dst.index()] = true;
                        }
                    }
                    Inst::MemCpy { dst, src, len } => {
                        if len > 0
                            && len <= i32::MAX as u32
                            && is_rodata_ptr[src.index()]
                            && f.val_ty[src.index()] == Ty::Ptr
                            && let Some((ds, doff)) = ptr_origin[dst.index()]
                            && !f.slots[ds.index()].dead
                            && doff >= 0
                            && (doff as u64).saturating_add(len as u64) <= f.slots[ds.index()].size as u64
                        {
                            cands.push(CandCopy {
                                bb,
                                ii,
                                dst_slot: ds,
                                lo: doff as u32,
                                hi: (doff as u32).saturating_add(len),
                                src,
                                dst_val: dst,
                            });
                        }
                    }
                    _ => {}
                }
            }
        }

        if cands.is_empty() {
            break;
        }

        let mut cand_ok = vec![true; cands.len()];
        let mut slot_cands: Vec<Vec<usize>> = vec![Vec::new(); ns];
        for (ci, c) in cands.iter().enumerate() {
            slot_cands[c.dst_slot.index()].push(ci);
        }

        // Reject any two candidates on the same slot with overlapping destination ranges.
        for list in &slot_cands {
            for a in 0..list.len() {
                let ca = cands[list[a]];
                for b in (a + 1)..list.len() {
                    let cb = cands[list[b]];
                    if ca.lo < cb.hi && cb.lo < ca.hi {
                        cand_ok[list[a]] = false;
                        cand_ok[list[b]] = false;
                    }
                }
            }
        }

        // Compute direct use counts and `dst_chain` membership for each candidate's `dst_val` so we distinguish
        // pure `MemCpy.dst`-only address ops (which vanish when `MemCpy` is deleted!) from real read uses.
        let mut use_locs: Vec<Vec<(BlockId, usize, bool)>> = vec![Vec::new(); nv]; // `(bb, ii, is_non_inst)`
        for (bi, b) in f.blocks.iter().enumerate() {
            let bb = BlockId(bi as u32);
            for phi in &b.phis {
                for &(_, v) in &phi.args {
                    if ptr_root[v.index()].is_some() {
                        use_locs[v.index()].push((bb, usize::MAX, true));
                    }
                }
            }
            b.term.for_each_use(|v| {
                if ptr_root[v.index()].is_some() {
                    use_locs[v.index()].push((bb, usize::MAX, true));
                }
            });
            for (ii, inst) in b.insts.iter().enumerate() {
                inst.for_each_use(|v| {
                    if ptr_root[v.index()].is_some() {
                        use_locs[v.index()].push((bb, ii, false));
                    }
                });
            }
        }

        // Mark values whose ONLY transitive use is a single candidate's `MemCpy.dst` (`dst_only_for[v] = Some(ci)`).
        let mut dst_only_for: Vec<Option<usize>> = vec![None; nv];
        for (ci, c) in cands.iter().enumerate() {
            if !cand_ok[ci] {
                continue;
            }
            let mut cur = c.dst_val;
            for _ in 0..16 {
                let locs = &use_locs[cur.index()];
                let all_for_this = !locs.is_empty()
                    && locs.iter().all(|&(ubb, uii, non_inst)| {
                        if non_inst {
                            return false;
                        }
                        if ubb == c.bb && uii == c.ii {
                            return true;
                        }
                        f.blocks[ubb.index()].insts[uii]
                            .dst()
                            .is_some_and(|ud| dst_only_for[ud.index()] == Some(ci))
                    });
                if !all_for_this {
                    break;
                }
                dst_only_for[cur.index()] = Some(ci);
                let Some((dbb, dii)) = def_loc[cur.index()] else {
                    break;
                };
                match f.blocks[dbb.index()].insts[dii] {
                    Inst::Copy { src, .. }
                    | Inst::Bitcast { src, .. }
                    | Inst::IntBinImm { op: IntBinOp::Add | IntBinOp::Sub, lhs: src, .. } => {
                        cur = src;
                    }
                    _ => break,
                }
            }
        }

        let reject_overlap = |cand_ok: &mut [bool], slot: SlotId, lo: u32, hi: u32| {
            if lo >= hi {
                return;
            }
            for &ci in &slot_cands[slot.index()] {
                let c = cands[ci];
                if lo < c.hi && c.lo < hi {
                    cand_ok[ci] = false;
                }
            }
        };
        let check_load = |ptr: Val, off: i32, bytes: u32, cand_ok: &mut [bool], bb: BlockId, ii: usize| {
            let Some((s, _, ro, neg)) = ptr_root[ptr.index()] else { return };
            if let Some((_, bo)) = ptr_origin[ptr.index()] {
                if let Some(tot) = bo.checked_add(off as i64)
                    && tot >= 0
                    && (tot as u64).saturating_add(bytes as u64) <= u32::MAX as u64
                {
                    let (rlo, rhi) = (tot as u32, (tot as u32).saturating_add(bytes));
                    for &ci in &slot_cands[s.index()] {
                        if !cand_ok[ci] { continue; }
                        let c = cands[ci];
                        if rlo < c.hi && c.lo < rhi
                            && (ro < 0 || (ro as u32) < c.lo || (ro as u32) >= c.hi || rlo < c.lo || rhi > c.hi || !strictly_dom(dom, c.bb, c.ii, bb, ii))
                        {
                            cand_ok[ci] = false;
                        }
                    }
                } else {
                    reject_overlap(cand_ok, s, 0, u32::MAX);
                }
            } else {
                for &ci in &slot_cands[s.index()] {
                    if !cand_ok[ci] { continue; }
                    let c = cands[ci];
                    if ro < 0 || (ro as u32) < c.lo || (ro as u32) >= c.hi || neg || off < 0 || !strictly_dom(dom, c.bb, c.ii, bb, ii) {
                        cand_ok[ci] = false;
                    }
                }
            }
        };
        let check_store = |ptr: Val, off: i32, bytes: u32, val: Val, cand_ok: &mut [bool]| {
            if let Some((s, _, ro, neg)) = ptr_root[val.index()] {
                reject_overlap(cand_ok, s, if neg || ro < 0 { 0 } else { ro as u32 }, u32::MAX);
            }
            if let Some((s, _, _, _)) = ptr_root[ptr.index()] {
                if let Some((_, bo)) = ptr_origin[ptr.index()]
                    && let Some(tot) = bo.checked_add(off as i64)
                    && tot >= 0
                    && (tot as u64).saturating_add(bytes as u64) <= u32::MAX as u64
                {
                    let wlo = tot as u32;
                    reject_overlap(cand_ok, s, wlo, wlo.saturating_add(bytes));
                } else {
                    reject_overlap(cand_ok, s, 0, u32::MAX);
                }
            }
        };

        // Track which `StackAddr`s inside `[c.lo, c.hi)` actually have dominated read uses and need rewriting!
        // `sa_rewrite[ci]` maps `sa_val -> (sa_bb, sa_ii, sa_off)`.
        let mut sa_to_rewrite: Vec<Vec<(Val, BlockId, usize, u32)>> = vec![Vec::new(); cands.len()];

        // Full function audit for writes, escapes, partial overlaps, and dominance!
        for (bi, b) in f.blocks.iter().enumerate() {
            let bb = BlockId(bi as u32);
            for phi in &b.phis {
                for &(_, v) in &phi.args {
                    if let Some((s, _, ro, neg)) = ptr_root[v.index()] {
                        let lo = if neg || ro < 0 { 0 } else { ro as u32 };
                        reject_overlap(&mut cand_ok, s, lo, u32::MAX);
                    }
                }
            }
            b.term.for_each_use(|v| {
                if let Some((s, _, ro, neg)) = ptr_root[v.index()] {
                    let lo = if neg || ro < 0 { 0 } else { ro as u32 };
                    reject_overlap(&mut cand_ok, s, lo, u32::MAX);
                }
            });
            for (ii, inst) in b.insts.iter().enumerate() {
                match *inst {
                    Inst::SlotStore { ty, slot, off, val } => {
                        reject_overlap(&mut cand_ok, slot, off, off.saturating_add(ty.bytes()));
                        if let Some((s, _, ro, neg)) = ptr_root[val.index()] {
                            let lo = if neg || ro < 0 { 0 } else { ro as u32 };
                            reject_overlap(&mut cand_ok, s, lo, u32::MAX);
                        }
                    }
                    Inst::SlotLoad { ty, slot, off, .. } => {
                        let rlo = off;
                        let rhi = off.saturating_add(ty.bytes());
                        for &ci in &slot_cands[slot.index()] {
                            if !cand_ok[ci] {
                                continue;
                            }
                            let c = cands[ci];
                            if rlo < c.hi && c.lo < rhi {
                                // Must be fully contained in `[c.lo, c.hi)` and strictly dominated by `MemCpy`.
                                if rlo < c.lo
                                    || rhi > c.hi
                                    || !strictly_dom(dom, c.bb, c.ii, bb, ii)
                                {
                                    cand_ok[ci] = false;
                                }
                            }
                        }
                    }
                    Inst::SlotCopy { dst_slot, dst_off, src_slot, src_off, len } => {
                        reject_overlap(&mut cand_ok, dst_slot, dst_off, dst_off.saturating_add(len));
                        let rlo = src_off;
                        let rhi = src_off.saturating_add(len);
                        for &ci in &slot_cands[src_slot.index()] {
                            if !cand_ok[ci] {
                                continue;
                            }
                            let c = cands[ci];
                            if rlo < c.hi && c.lo < rhi {
                                if rlo < c.lo
                                    || rhi > c.hi
                                    || dst_off > i32::MAX as u32
                                    || !strictly_dom(dom, c.bb, c.ii, bb, ii)
                                {
                                    cand_ok[ci] = false;
                                }
                            }
                        }
                    }
                    Inst::StackAddr { .. } => {}
                    Inst::Copy { dst, src, .. }
                    | Inst::Bitcast { dst, src, .. }
                    | Inst::IntBinImm { dst, op: IntBinOp::Add | IntBinOp::Sub, lhs: src, .. } => {
                        if let Some((s, r, ro, neg)) = ptr_root[src.index()] {
                            if ptr_root[dst.index()].is_none() {
                                let lo = if neg || ro < 0 { 0 } else { ro as u32 };
                                reject_overlap(&mut cand_ok, s, lo, u32::MAX);
                            } else {
                                // If this op is NOT a `MemCpy.dst`-only op AND its `root` is inside `[c.lo, c.hi)`,
                                // reject `Sub` / negative offset and enforce dominance for derived ops from a
                                // pre-`MemCpy` `StackAddr`!
                                for &ci in &slot_cands[s.index()] {
                                    if !cand_ok[ci] || dst_only_for[dst.index()] == Some(ci) {
                                        continue;
                                    }
                                    let c = cands[ci];
                                    if ro >= 0 && (ro as u32) >= c.lo && (ro as u32) < c.hi {
                                        if matches!(*inst, Inst::IntBinImm { op: IntBinOp::Sub, .. })
                                            || matches!(*inst, Inst::IntBinImm { op: IntBinOp::Add, imm, .. } if (imm as i64) < 0)
                                        {
                                            cand_ok[ci] = false;
                                        } else if src == r && !strictly_dom(dom, c.bb, c.ii, bb, ii) {
                                            cand_ok[ci] = false;
                                        }
                                    } else if neg && (ro < 0 || (ro as u32) >= c.hi) {
                                        // Negative step from above could reach into `[c.lo, c.hi)`.
                                        cand_ok[ci] = false;
                                    }
                                }
                            }
                        }
                    }
                    Inst::IntBin { dst, op: IntBinOp::Add, lhs, rhs, .. } => {
                        for p in [lhs, rhs] {
                            if let Some((s, r, ro, neg)) = ptr_root[p.index()] {
                                if ptr_root[dst.index()].is_none() {
                                    reject_overlap(&mut cand_ok, s, 0, u32::MAX);
                                } else {
                                    for &ci in &slot_cands[s.index()] {
                                        if !cand_ok[ci] || dst_only_for[dst.index()] == Some(ci) {
                                            continue;
                                        }
                                        let c = cands[ci];
                                        if ro >= 0 && (ro as u32) >= c.lo && (ro as u32) < c.hi {
                                            if neg || (p == r && !strictly_dom(dom, c.bb, c.ii, bb, ii)) {
                                                cand_ok[ci] = false;
                                            }
                                        } else {
                                            // Dynamic add on another part of the same slot could cross into `[c.lo, c.hi)`.
                                            cand_ok[ci] = false;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    Inst::PtrIdx { dst, base, idx, .. } => {
                        if let Some((s, _, _, _)) = ptr_root[idx.index()] {
                            reject_overlap(&mut cand_ok, s, 0, u32::MAX);
                        }
                        if let Some((s, r, ro, neg)) = ptr_root[base.index()] {
                            if ptr_root[dst.index()].is_none() {
                                reject_overlap(&mut cand_ok, s, 0, u32::MAX);
                            } else {
                                for &ci in &slot_cands[s.index()] {
                                    if !cand_ok[ci] || dst_only_for[dst.index()] == Some(ci) {
                                        continue;
                                    }
                                    let c = cands[ci];
                                    if ro >= 0 && (ro as u32) >= c.lo && (ro as u32) < c.hi {
                                        if neg || (base == r && !strictly_dom(dom, c.bb, c.ii, bb, ii)) {
                                            cand_ok[ci] = false;
                                        }
                                    } else {
                                        cand_ok[ci] = false;
                                    }
                                }
                            }
                        }
                    }
                    Inst::Load { ty, ptr, off, .. } => {
                        check_load(ptr, off, ty.bytes(), &mut cand_ok, bb, ii);
                    }
                    Inst::VecLoad { ptr, off, .. } => {
                        check_load(ptr, off, 16, &mut cand_ok, bb, ii);
                    }
                    Inst::LoadIdx { base, idx, .. } => {
                        if let Some((s, _, _, _)) = ptr_root[idx.index()] {
                            reject_overlap(&mut cand_ok, s, 0, u32::MAX);
                        }
                        if let Some((s, _, ro, neg)) = ptr_root[base.index()] {
                            for &ci in &slot_cands[s.index()] {
                                if !cand_ok[ci] { continue; }
                                let c = cands[ci];
                                if ro < 0 || (ro as u32) < c.lo || (ro as u32) >= c.hi || neg || !strictly_dom(dom, c.bb, c.ii, bb, ii) {
                                    cand_ok[ci] = false;
                                }
                            }
                        }
                    }
                    Inst::Store { ty, ptr, off, val } => {
                        check_store(ptr, off, ty.bytes(), val, &mut cand_ok);
                    }
                    Inst::VecStore { ptr, off, val } => {
                        check_store(ptr, off, 16, val, &mut cand_ok);
                    }
                    Inst::MemCpy { dst, src, len } => {
                        if let Some((s, _, _, _)) = ptr_root[dst.index()] {
                            if let Some((_, doff)) = ptr_origin[dst.index()]
                                && doff >= 0
                                && (doff as u64).saturating_add(len as u64) <= u32::MAX as u64
                            {
                                let wlo = doff as u32;
                                let whi = wlo.saturating_add(len);
                                for &ci in &slot_cands[s.index()] {
                                    let c = cands[ci];
                                    if c.bb == bb && c.ii == ii {
                                        continue;
                                    }
                                    if wlo < c.hi && c.lo < whi {
                                        cand_ok[ci] = false;
                                    }
                                }
                            } else {
                                for &ci in &slot_cands[s.index()] {
                                    let c = cands[ci];
                                    if c.bb == bb && c.ii == ii {
                                        continue;
                                    }
                                    cand_ok[ci] = false;
                                }
                            }
                        }
                        if let Some((s, _, ro, neg)) = ptr_root[src.index()] {
                            if let Some((_, soff)) = ptr_origin[src.index()] {
                                if soff >= 0 && (soff as u64).saturating_add(len as u64) <= u32::MAX as u64 {
                                    let rlo = soff as u32;
                                    let rhi = rlo.saturating_add(len);
                                    for &ci in &slot_cands[s.index()] {
                                        if !cand_ok[ci] {
                                            continue;
                                        }
                                        let c = cands[ci];
                                        if rlo < c.hi && c.lo < rhi {
                                            if (c.bb == bb && c.ii == ii)
                                                || ro < 0
                                                || (ro as u32) < c.lo
                                                || (ro as u32) >= c.hi
                                                || rlo < c.lo
                                                || rhi > c.hi
                                                || !strictly_dom(dom, c.bb, c.ii, bb, ii)
                                            {
                                                cand_ok[ci] = false;
                                            }
                                        }
                                    }
                                } else {
                                    reject_overlap(&mut cand_ok, s, 0, u32::MAX);
                                }
                            } else {
                                for &ci in &slot_cands[s.index()] {
                                    if !cand_ok[ci] {
                                        continue;
                                    }
                                    let c = cands[ci];
                                    if ro >= 0 && (ro as u32) >= c.lo && (ro as u32) < c.hi {
                                        if neg
                                            || (c.bb == bb && c.ii == ii)
                                            || !strictly_dom(dom, c.bb, c.ii, bb, ii)
                                        {
                                            cand_ok[ci] = false;
                                        }
                                    } else {
                                        cand_ok[ci] = false;
                                    }
                                }
                            }
                        }
                    }
                    Inst::Call(ref ci) => {
                        if let CallTarget::Indirect(fp) = ci.target
                            && let Some((s, _, ro, neg)) = ptr_root[fp.index()]
                        {
                            let lo = if neg || ro < 0 { 0 } else { ro as u32 };
                            reject_overlap(&mut cand_ok, s, lo, u32::MAX);
                        }
                        let callee_a = match ci.target {
                            CallTarget::Direct(cid) => attrs.and_then(|a| a.get(cid as usize)).copied(),
                            _ => None,
                        };
                        for &(reg, _, a) in &ci.args {
                            if let Some((s, _, ro, neg)) = ptr_root[a.index()] {
                                if let Some((_, bo)) = ptr_origin[a.index()]
                                    && bo >= 0
                                    && (bo as u64) < u32::MAX as u64
                                    && let (Some(ca), AbiReg::Gpr(r)) = (callee_a, reg)
                                    && ca.arg_no_capture(r)
                                    && let Some(max_b) = ca.arg_access_max_bytes(r)
                                {
                                    if max_b > 0 {
                                        let lo = bo as u32;
                                        reject_overlap(&mut cand_ok, s, lo, lo.saturating_add(max_b));
                                    }
                                } else {
                                    let lo = if neg || ro < 0 { 0 } else { ro as u32 };
                                    reject_overlap(&mut cand_ok, s, lo, u32::MAX);
                                }
                            }
                        }
                    }
                    _ => {
                        inst.for_each_use(|v| {
                            if let Some((s, _, ro, neg)) = ptr_root[v.index()] {
                                let lo = if neg || ro < 0 { 0 } else { ro as u32 };
                                reject_overlap(&mut cand_ok, s, lo, u32::MAX);
                            }
                        });
                    }
                }
            }
        }

        // Collect every `StackAddr` inside `[c.lo, c.hi)` for surviving candidates and classify whether it is
        // dominated by `MemCpy` (in-place rewrite) or precedes `MemCpy` (emit base at `MemCpy` + remap dominated uses).
        for (bi, b) in f.blocks.iter().enumerate() {
            let bb = BlockId(bi as u32);
            for (ii, inst) in b.insts.iter().enumerate() {
                if let Inst::StackAddr { dst, slot, off } = *inst
                    && off >= 0
                {
                    let uo = off as u32;
                    for &ci in &slot_cands[slot.index()] {
                        if !cand_ok[ci] || dst_only_for[dst.index()] == Some(ci) {
                            continue;
                        }
                        let c = cands[ci];
                        if uo >= c.lo && uo < c.hi {
                            // Verify every non-`dst_only_for[ci]` direct use of `dst` is strictly dominated by `MemCpy`.
                            let all_reads_dom = use_locs[dst.index()].iter().all(|&(ubb, uii, non_inst)| {
                                if non_inst {
                                    return false;
                                }
                                if ubb == c.bb && uii == c.ii {
                                    return true;
                                }
                                if f.blocks[ubb.index()].insts[uii]
                                    .dst()
                                    .is_some_and(|ud| dst_only_for[ud.index()] == Some(ci))
                                {
                                    return true;
                                }
                                strictly_dom(dom, c.bb, c.ii, ubb, uii)
                            });
                            if !all_reads_dom {
                                cand_ok[ci] = false;
                            } else {
                                sa_to_rewrite[ci].push((dst, bb, ii, uo));
                            }
                        }
                    }
                }
            }
        }

        let live_cands: Vec<usize> = (0..cands.len()).filter(|&ci| cand_ok[ci]).collect();
        if live_cands.is_empty() {
            break;
        }

        // Map `(bb, ii)` of deleted `MemCpy`s -> `ci` and in-place `StackAddr` rewrites `(sa_bb, sa_ii)` -> `(src, delta)`.
        let mut del_memcpy: FxMap<(BlockId, usize), usize> = FxMap::default();
        let mut inplace_sa: FxMap<(BlockId, usize), (Val, u32)> = FxMap::default();
        // Pre-`MemCpy` `StackAddr`s that need a replacement value emitted at `(c.bb, c.ii)`:
        // `pre_sa_emit[ci]` holds `(old_sa_val, new_rodata_val, delta_from_src)`.
        let mut pre_sa_emit: Vec<Vec<(Val, Val, u32)>> = vec![Vec::new(); cands.len()];
        // `(copy_bb, copy_ii, old_val, new_val)` for remapping strictly dominated uses of pre-`MemCpy` `StackAddr`s.
        let mut dom_remaps: Vec<(BlockId, usize, Val, Val)> = Vec::new();
        let mut live_slot_cands: Vec<Vec<usize>> = vec![Vec::new(); ns];

        for &ci in &live_cands {
            let c = cands[ci];
            del_memcpy.insert((c.bb, c.ii), ci);
            live_slot_cands[c.dst_slot.index()].push(ci);
            for &(sa_val, sa_bb, sa_ii, sa_off) in &sa_to_rewrite[ci] {
                let delta = sa_off - c.lo;
                if strictly_dom(dom, c.bb, c.ii, sa_bb, sa_ii) {
                    inplace_sa.insert((sa_bb, sa_ii), (c.src, delta));
                } else {
                    let new_v = if delta == 0 { c.src } else { f.new_val(Ty::Ptr) };
                    if delta != 0 {
                        pre_sa_emit[ci].push((sa_val, new_v, delta));
                    }
                    dom_remaps.push((c.bb, c.ii, sa_val, new_v));
                }
            }
        }

        // Rewrite blocks in one clean forward pass preserving exact original instruction indices for dominance!
        let nb = f.blocks.len();
        for bi in 0..nb {
            let bb = BlockId(bi as u32);
            let old = std::mem::take(&mut f.blocks[bi].insts);
            let mut out = Vec::with_capacity(old.len() + 4);
            for (orig_ii, mut inst) in old.into_iter().enumerate() {
                if let Some(&ci) = del_memcpy.get(&(bb, orig_ii)) {
                    let c = cands[ci];
                    for &(_, new_v, delta) in &pre_sa_emit[ci] {
                        out.push(Inst::IntBinImm {
                            dst: new_v,
                            ty: Ty::Ptr,
                            op: IntBinOp::Add,
                            lhs: c.src,
                            imm: delta as u64,
                        });
                    }
                    total_elided += 1;
                    continue;
                }
                if let Some(&(ro_src, delta)) = inplace_sa.get(&(bb, orig_ii)) {
                    if let Inst::StackAddr { dst, .. } = inst {
                        if delta == 0 {
                            out.push(Inst::Copy { dst, ty: Ty::Ptr, src: ro_src });
                        } else {
                            out.push(Inst::IntBinImm {
                                dst,
                                ty: Ty::Ptr,
                                op: IntBinOp::Add,
                                lhs: ro_src,
                                imm: delta as u64,
                            });
                        }
                        continue;
                    }
                }
                if !dom_remaps.is_empty() {
                    inst.remap_uses(|v| {
                        for &(cbb, cii, old_v, new_v) in &dom_remaps {
                            if *v == old_v && strictly_dom(dom, cbb, cii, bb, orig_ii) {
                                *v = new_v;
                                break;
                            }
                        }
                    });
                }
                match inst {
                    Inst::SlotLoad { dst, ty, slot, off } if !live_slot_cands[slot.index()].is_empty() => {
                        let mut replaced = false;
                        for &ci in &live_slot_cands[slot.index()] {
                            let c = cands[ci];
                            if off >= c.lo && off.saturating_add(ty.bytes()) <= c.hi {
                                let rel = (off - c.lo) as i32;
                                if ty == Ty::V128 {
                                    out.push(Inst::VecLoad { dst, ptr: c.src, off: rel });
                                } else {
                                    out.push(Inst::Load { dst, ty, ptr: c.src, off: rel });
                                }
                                replaced = true;
                                break;
                            }
                        }
                        if !replaced {
                            out.push(inst);
                        }
                    }
                    Inst::SlotCopy { dst_slot, dst_off, src_slot, src_off, len }
                        if !live_slot_cands[src_slot.index()].is_empty() =>
                    {
                        let mut replaced = false;
                        for &ci in &live_slot_cands[src_slot.index()] {
                            let c = cands[ci];
                            if src_off >= c.lo && src_off.saturating_add(len) <= c.hi {
                                let d_ptr = f.new_val(Ty::Ptr);
                                out.push(Inst::StackAddr { dst: d_ptr, slot: dst_slot, off: dst_off as i32 });
                                let delta = src_off - c.lo;
                                let s_ptr = if delta == 0 {
                                    c.src
                                } else {
                                    let p = f.new_val(Ty::Ptr);
                                    out.push(Inst::IntBinImm {
                                        dst: p,
                                        ty: Ty::Ptr,
                                        op: IntBinOp::Add,
                                        lhs: c.src,
                                        imm: delta as u64,
                                    });
                                    p
                                };
                                out.push(Inst::MemCpy { dst: d_ptr, src: s_ptr, len });
                                replaced = true;
                                break;
                            }
                        }
                        if !replaced {
                            out.push(inst);
                        }
                    }
                    _ => out.push(inst),
                }
            }
            f.blocks[bi].insts = out;
        }
    }

    total_elided
}

/// Wave 135 (`#4199`/`#4203` `base64-simd` `#[repr(align(32))]` `V256`):
/// Elides unobserved dynamic stack realignment `(StackAddr(s, base_off) + mask) & !mask` (where `align = mask + 1`
/// is a power of two in `16..=4096`) when EVERY transitive use of that aligned pointer (including through a single-
/// write unescaped `ptr_slot` `SlotStore -> SlotLoad` emitted by `concorde-lower/src/fx.rs` before `mem2reg`) is a
/// strictly non-escaping constant-offset memory access (`Load`/`Store`/`VecLoad`/`VecStore`/`MemCpy`/const `LoadIdx`/
/// `StoreIdx`) within `[0 .. s.size - base_off - mask]` AND zero competing accesses/escapes on `s` overlap
/// `[base_off .. base_off + max_hi + mask)`.
///
/// Rewrites non-escaping aligned roots back to `StackAddr(s, base_off)`, converts their `VecLoad`/`VecStore`s to
/// `SlotLoad`/`SlotStore(Ty::V128)`, and cleans dead `raw_p`/`sum` temp stores so `rewrite_stack_addr_derefs` +
/// `split_aggregate_slots` + `mem2reg` promote value-only `V256` locals to registers BEFORE `inline`, while keeping
/// every escaping over-aligned local (`&Aligned64` passed to calls or `as usize % 64`) 100% dynamically aligned!
fn elide_unobserved_stack_realign(
    f: &mut SsaFn,
    dom_preds: &mut Option<(DomTree, Vec<Vec<BlockId>>)>,
) -> usize {
    let mut has_sa = false;
    let mut has_and = false;
    for b in &f.blocks {
        for inst in &b.insts {
            match *inst {
                Inst::StackAddr { .. } => has_sa = true,
                Inst::IntBin { op: IntBinOp::And, ty: Ty::I64 | Ty::Ptr, .. }
                | Inst::IntBinImm { op: IntBinOp::And, ty: Ty::I64 | Ty::Ptr, .. } => has_and = true,
                _ => {}
            }
            if has_sa && has_and {
                break;
            }
        }
        if has_sa && has_and {
            break;
        }
    }
    if !has_sa || !has_and {
        return 0;
    }

    #[inline]
    fn is_valid_realign_mask(m: u64) -> bool {
        m >= 15 && m <= 4095 && (m + 1).is_power_of_two()
    }

    #[derive(Clone, Copy)]
    struct RealignRoot {
        bb: BlockId,
        ii: usize,
        dst: Val,
        dst_ty: Ty,
        slot: SlotId,
        base_off: u32,
        raw_sa_val: Val,
        group: usize,
    }

    let (dom, _) = dom_preds.get_or_insert_with(|| DomTree::compute_with_preds(f));
    let rpo = dom.rpo.clone();
    let nv = f.val_ty.len();
    let ns = f.slots.len();

    // Step 1: Identify all `(StackAddr(slot, base_off) + mask) & !mask` roots (supporting both direct SSA and
    // intra-block `SlotStore -> SlotLoad` temp forwarding emitted by `lift.rs` before `mem2reg`).
    let mut const_val: Vec<Option<u64>> = vec![None; nv];
    let mut raw_sa: Vec<Option<(SlotId, i64, Val)>> = vec![None; nv];
    let mut add_realign: Vec<Option<(SlotId, i64, u64, Val)>> = vec![None; nv];
    let mut roots: Vec<RealignRoot> = Vec::new();
    let mut group_map: FxMap<(u32, u32, u32), usize> = FxMap::default();
    let mut groups: Vec<(SlotId, u32, u32)> = Vec::new();
    let mut chain_vals: FxSet<u32> = FxSet::default();
    let mut blk_const: FxMap<(u32, u32), u64> = FxMap::default();
    let mut blk_raw_sa: FxMap<(u32, u32), (SlotId, i64, Val)> = FxMap::default();
    let mut blk_add_realign: FxMap<(u32, u32), (SlotId, i64, u64, Val)> = FxMap::default();

    for &bb in &rpo {
        blk_const.clear();
        blk_raw_sa.clear();
        blk_add_realign.clear();
        for (ii, inst) in f.blocks[bb.index()].insts.iter().enumerate() {
            match *inst {
                Inst::Const { dst, ty, val } if matches!(ty, Ty::I64 | Ty::Ptr) => {
                    const_val[dst.index()] = Some(val);
                }
                Inst::StackAddr { dst, slot, off } => {
                    raw_sa[dst.index()] = Some((slot, off as i64, dst));
                }
                Inst::Copy { dst, src, .. } => {
                    const_val[dst.index()] = const_val[src.index()];
                    raw_sa[dst.index()] = raw_sa[src.index()];
                    add_realign[dst.index()] = add_realign[src.index()];
                }
                Inst::Bitcast { dst, dst_ty, src }
                    if matches!(dst_ty, Ty::Ptr | Ty::I64)
                        && matches!(f.val_ty[src.index()], Ty::Ptr | Ty::I64) =>
                {
                    const_val[dst.index()] = const_val[src.index()];
                    raw_sa[dst.index()] = raw_sa[src.index()];
                    add_realign[dst.index()] = add_realign[src.index()];
                }
                Inst::SlotStore { ty, slot, off, val } => {
                    let lo = off;
                    let hi = off.saturating_add(ty.bytes());
                    blk_const.retain(|&(s, o), _| s != slot.0 || o + 8 <= lo || o >= hi);
                    blk_raw_sa.retain(|&(s, o), _| s != slot.0 || o + 8 <= lo || o >= hi);
                    blk_add_realign.retain(|&(s, o), _| s != slot.0 || o + 8 <= lo || o >= hi);
                    if ty.bytes() == 8 {
                        if let Some(c) = const_val[val.index()] {
                            blk_const.insert((slot.0, off), c);
                        }
                        if let Some(r) = raw_sa[val.index()] {
                            blk_raw_sa.insert((slot.0, off), r);
                        }
                        if let Some(a) = add_realign[val.index()] {
                            blk_add_realign.insert((slot.0, off), a);
                        }
                    }
                }
                Inst::SlotLoad { dst, ty, slot, off } if ty.bytes() == 8 => {
                    if let Some(&c) = blk_const.get(&(slot.0, off)) {
                        const_val[dst.index()] = Some(c);
                    }
                    if let Some(&r) = blk_raw_sa.get(&(slot.0, off)) {
                        raw_sa[dst.index()] = Some(r);
                    }
                    if let Some(&a) = blk_add_realign.get(&(slot.0, off)) {
                        add_realign[dst.index()] = Some(a);
                    }
                }
                Inst::SlotCopy { dst_slot, dst_off, len, .. } => {
                    let lo = dst_off;
                    let hi = dst_off.saturating_add(len);
                    blk_const.retain(|&(s, o), _| s != dst_slot.0 || o + 8 <= lo || o >= hi);
                    blk_raw_sa.retain(|&(s, o), _| s != dst_slot.0 || o + 8 <= lo || o >= hi);
                    blk_add_realign.retain(|&(s, o), _| s != dst_slot.0 || o + 8 <= lo || o >= hi);
                }
                Inst::Store { .. }
                | Inst::StoreIdx { .. }
                | Inst::VecStore { .. }
                | Inst::MemCpy { .. }
                | Inst::Call(_)
                | Inst::AtomicStore { .. }
                | Inst::AtomicRmw { .. }
                | Inst::AtomicCas { .. }
                | Inst::Fence { .. } => {
                    blk_const.clear();
                    blk_raw_sa.clear();
                    blk_add_realign.clear();
                }
                Inst::IntBinImm { dst, ty: Ty::I64 | Ty::Ptr, op: IntBinOp::Add, lhs, imm }
                    if is_valid_realign_mask(imm) =>
                {
                    if let Some((slot, bo, sa_v)) = raw_sa[lhs.index()] {
                        add_realign[dst.index()] = Some((slot, bo, imm, sa_v));
                        chain_vals.insert(lhs.0);
                        chain_vals.insert(dst.0);
                    }
                }
                Inst::IntBin { dst, ty: Ty::I64 | Ty::Ptr, op: IntBinOp::Add, lhs, rhs } => {
                    let hit = raw_sa[lhs.index()]
                        .zip(const_val[rhs.index()])
                        .or_else(|| raw_sa[rhs.index()].zip(const_val[lhs.index()]));
                    if let Some(((slot, bo, sa_v), m)) = hit
                        && is_valid_realign_mask(m)
                    {
                        add_realign[dst.index()] = Some((slot, bo, m, sa_v));
                        chain_vals.insert(lhs.0);
                        chain_vals.insert(rhs.0);
                        chain_vals.insert(dst.0);
                    }
                }
                Inst::IntBinImm { dst, ty, op: IntBinOp::And, lhs, imm }
                    if matches!(ty, Ty::I64 | Ty::Ptr) =>
                {
                    if let Some((slot, bo, m, sa_v)) = add_realign[lhs.index()]
                        && bo >= 0
                        && bo <= i32::MAX as i64
                        && imm == !m
                    {
                        let key = (slot.0, bo as u32, m as u32);
                        let gid = *group_map.entry(key).or_insert_with(|| {
                            let id = groups.len();
                            groups.push((slot, bo as u32, m as u32));
                            id
                        });
                        chain_vals.insert(lhs.0);
                        roots.push(RealignRoot {
                            bb,
                            ii,
                            dst,
                            dst_ty: ty,
                            slot,
                            base_off: bo as u32,
                            raw_sa_val: sa_v,
                            group: gid,
                        });
                    }
                }
                Inst::IntBin { dst, ty, op: IntBinOp::And, lhs, rhs }
                    if matches!(ty, Ty::I64 | Ty::Ptr) =>
                {
                    let hit = add_realign[lhs.index()]
                        .zip(const_val[rhs.index()])
                        .or_else(|| add_realign[rhs.index()].zip(const_val[lhs.index()]));
                    if let Some(((slot, bo, m, sa_v), k)) = hit
                        && bo >= 0
                        && bo <= i32::MAX as i64
                        && k == !m
                    {
                        let key = (slot.0, bo as u32, m as u32);
                        let gid = *group_map.entry(key).or_insert_with(|| {
                            let id = groups.len();
                            groups.push((slot, bo as u32, m as u32));
                            id
                        });
                        chain_vals.insert(lhs.0);
                        chain_vals.insert(rhs.0);
                        roots.push(RealignRoot {
                            bb,
                            ii,
                            dst,
                            dst_ty: ty,
                            slot,
                            base_off: bo as u32,
                            raw_sa_val: sa_v,
                            group: gid,
                        });
                    }
                }
                _ => {}
            }
        }
    }
    if roots.is_empty() {
        return 0;
    }

    // Step 2: Classify clean sole-write 8-byte `ptr_slot`s (`SlotStore(ps, po, p_al)` -> dominated 8-byte
    // `SlotLoad(ps, po)`) using `O(1)` per-offset maps + `min_addr_off` (supporting BOTH dedicated 8B slots
    // AND monolithic `lift.rs` frame slots like `s2172` where `ptr_slot`/`s_raw`/`s_sum` live below `min_addr_off`!).
    let mut min_addr_off = vec![u32::MAX; ns];
    let mut has_neg_ptr_off = false;
    let mut exact8_writes: FxMap<(u32, u32), u32> = FxMap::default();
    let mut exact8_loads: FxMap<(u32, u32), Vec<(BlockId, usize)>> = FxMap::default();
    let mut other_mem_ranges: Vec<Vec<(u32, u32)>> = vec![Vec::new(); ns];
    for (bi, b) in f.blocks.iter().enumerate() {
        let bb = BlockId(bi as u32);
        for (ii, inst) in b.insts.iter().enumerate() {
            match *inst {
                Inst::StackAddr { slot, off, .. } => {
                    let eo = if off < 0 { 0 } else { off as u32 };
                    if eo < min_addr_off[slot.index()] {
                        min_addr_off[slot.index()] = eo;
                    }
                }
                Inst::Store { off, .. } | Inst::Load { off, .. } if off < 0 => has_neg_ptr_off = true,
                Inst::IntBinImm { op: IntBinOp::Sub, ty: Ty::Ptr | Ty::I64, .. } => has_neg_ptr_off = true,
                Inst::SlotCopy { dst_slot, dst_off, src_slot, src_off, len } => {
                    other_mem_ranges[dst_slot.index()].push((dst_off, dst_off.saturating_add(len)));
                    other_mem_ranges[src_slot.index()].push((src_off, src_off.saturating_add(len)));
                }
                Inst::SlotStore { ty, slot, off, .. } => {
                    if ty.bytes() == 8 && (off & 7) == 0 {
                        *exact8_writes.entry((slot.0, off)).or_insert(0) += 1;
                    } else {
                        other_mem_ranges[slot.index()].push((off, off.saturating_add(ty.bytes())));
                    }
                }
                Inst::SlotLoad { ty, slot, off, .. } => {
                    if ty.bytes() == 8 && (off & 7) == 0 {
                        exact8_loads.entry((slot.0, off)).or_default().push((bb, ii));
                    } else {
                        other_mem_ranges[slot.index()].push((off, off.saturating_add(ty.bytes())));
                    }
                }
                _ => {}
            }
        }
    }
    let dom_ref = &dom_preds.as_ref().unwrap().0;
    let is_clean_ptr_slot = |ps: SlotId, po: u32, w_bb: BlockId, w_ii: usize| -> bool {
        if (po & 7) != 0 {
            return false;
        }
        let si = ps.index();
        let end = po.saturating_add(8);
        let safe_from_addr = if has_neg_ptr_off {
            min_addr_off[si] == u32::MAX
        } else {
            end <= min_addr_off[si]
        };
        if !safe_from_addr {
            return false;
        }
        if exact8_writes.get(&(ps.0, po)).copied().unwrap_or(0) != 1 {
            return false;
        }
        if other_mem_ranges[si].iter().any(|&(lo, hi)| lo < end && po < hi) {
            return false;
        }
        if let Some(loads) = exact8_loads.get(&(ps.0, po)) {
            for &(l_bb, l_ii) in loads {
                let dom_ok = (w_bb == l_bb && w_ii < l_ii) || (w_bb != l_bb && dom_ref.dominates(w_bb, l_bb));
                if !dom_ok {
                    return false;
                }
            }
        }
        true
    };

    // Step 3: Propagate `aligned_origin[v] -> Option<(group_id, rel_off)>` across pure pointer ops & clean `ptr_slot`s.
    let ng = groups.len();
    let mut group_ok = vec![true; ng];
    let mut group_max_hi = vec![0u64; ng];
    let mut aligned_origin: Vec<Option<(usize, i64)>> = vec![None; nv];
    let mut root_sa_vals: FxSet<u32> = FxSet::default();
    for r in &roots {
        aligned_origin[r.dst.index()] = Some((r.group, 0));
        root_sa_vals.insert(r.raw_sa_val.0);
    }
    let mut clean_ptr_slots: FxMap<(u32, u32), (usize, i64)> = FxMap::default();

    for &bb in &rpo {
        let bi = bb.index();
        for phi in &f.blocks[bi].phis {
            let mut same: Option<(usize, i64)> = None;
            let mut ok = !phi.args.is_empty();
            let mut any_al = false;
            for &(_, av) in &phi.args {
                if av == phi.dst {
                    continue;
                }
                if let Some(o) = aligned_origin[av.index()] {
                    any_al = true;
                    match same {
                        None => same = Some(o),
                        Some(p) if p == o => {}
                        _ => ok = false,
                    }
                } else {
                    ok = false;
                }
            }
            if ok && let Some(o) = same {
                aligned_origin[phi.dst.index()] = Some(o);
            } else if any_al {
                for &(_, av) in &phi.args {
                    if let Some((g, _)) = aligned_origin[av.index()] {
                        group_ok[g] = false;
                    }
                }
            }
        }
        for (ii, inst) in f.blocks[bi].insts.iter().enumerate() {
            match *inst {
                Inst::Copy { dst, src, .. } => {
                    if let Some(o) = aligned_origin[src.index()] {
                        aligned_origin[dst.index()] = Some(o);
                    }
                }
                Inst::Bitcast { dst, dst_ty, src } => {
                    if let Some((g, rel)) = aligned_origin[src.index()] {
                        if matches!(dst_ty, Ty::Ptr | Ty::I64) {
                            aligned_origin[dst.index()] = Some((g, rel));
                        } else {
                            group_ok[g] = false;
                        }
                    }
                }
                Inst::IntBinImm { dst, ty, op: op @ (IntBinOp::Add | IntBinOp::Sub), lhs, imm } => {
                    if let Some((g, rel)) = aligned_origin[lhs.index()] {
                        if matches!(ty, Ty::Ptr | Ty::I64) {
                            let no = if op == IntBinOp::Add {
                                rel.checked_add(imm as i64)
                            } else {
                                rel.checked_sub(imm as i64)
                            };
                            if let Some(v) = no {
                                aligned_origin[dst.index()] = Some((g, v));
                            } else {
                                group_ok[g] = false;
                            }
                        } else {
                            group_ok[g] = false;
                        }
                    }
                }
                Inst::IntBin { dst, ty, op: IntBinOp::Add, lhs, rhs } => {
                    if let Some((g, rel)) = aligned_origin[lhs.index()] {
                        if matches!(ty, Ty::Ptr | Ty::I64)
                            && let Some(c) = const_val[rhs.index()]
                            && let Some(v) = rel.checked_add(c as i64)
                        {
                            aligned_origin[dst.index()] = Some((g, v));
                        } else {
                            group_ok[g] = false;
                        }
                    } else if let Some((g, rel)) = aligned_origin[rhs.index()] {
                        if matches!(ty, Ty::Ptr | Ty::I64)
                            && let Some(c) = const_val[lhs.index()]
                            && let Some(v) = rel.checked_add(c as i64)
                        {
                            aligned_origin[dst.index()] = Some((g, v));
                        } else {
                            group_ok[g] = false;
                        }
                    }
                }
                Inst::PtrIdx { dst, base, idx, scale } => {
                    if let Some((g, _)) = aligned_origin[idx.index()] {
                        group_ok[g] = false;
                    }
                    if let Some((g, rel)) = aligned_origin[base.index()] {
                        if scale <= 4
                            && let Some(c) = const_val[idx.index()]
                            && let Some(delta) = (c as i64).checked_shl(scale as u32)
                            && let Some(v) = rel.checked_add(delta)
                        {
                            aligned_origin[dst.index()] = Some((g, v));
                        } else {
                            group_ok[g] = false;
                        }
                    }
                }
                Inst::SlotStore { ty, slot, off, val } => {
                    if let Some((g, rel)) = aligned_origin[val.index()] {
                        if ty.bytes() == 8 && is_clean_ptr_slot(slot, off, bb, ii) {
                            clean_ptr_slots.insert((slot.0, off), (g, rel));
                        } else {
                            group_ok[g] = false;
                        }
                    }
                }
                Inst::SlotLoad { dst, ty, slot, off } if ty.bytes() == 8 => {
                    if let Some(&orig) = clean_ptr_slots.get(&(slot.0, off)) {
                        aligned_origin[dst.index()] = Some(orig);
                    }
                }
                _ => {}
            }
        }
    }

    // Step 4: Exhaustively verify EVERY use of EVERY aligned-origin value is a strictly non-escaping
    // in-bounds memory access within `[0 .. slot.size - base_off - mask]`.
    let record_access = |g: usize, rel: i64, bytes: u32, group_ok: &mut [bool], group_max_hi: &mut [u64]| {
        let (slot, base_off, mask) = groups[g];
        let Some(hi) = rel.checked_add(bytes as i64) else {
            group_ok[g] = false;
            return;
        };
        if rel < 0 || hi < 0 {
            group_ok[g] = false;
            return;
        }
        let hi_u = hi as u64;
        let max_allowed = (f.slots[slot.index()].size as u64)
            .saturating_sub(base_off as u64)
            .saturating_sub(mask as u64);
        if hi_u > max_allowed {
            group_ok[g] = false;
            return;
        }
        if hi_u > group_max_hi[g] {
            group_max_hi[g] = hi_u;
        }
    };

    for b in &f.blocks {
        for phi in &b.phis {
            if aligned_origin[phi.dst.index()].is_none() {
                for &(_, av) in &phi.args {
                    if let Some((g, _)) = aligned_origin[av.index()] {
                        group_ok[g] = false;
                    }
                }
            }
        }
        b.term.for_each_use(|v| {
            if let Some((g, _)) = aligned_origin[v.index()] {
                group_ok[g] = false;
            }
        });
        for inst in &b.insts {
            match *inst {
                Inst::Copy { dst, .. }
                | Inst::Bitcast { dst, .. }
                | Inst::IntBinImm { dst, op: IntBinOp::Add | IntBinOp::Sub, .. }
                | Inst::IntBin { dst, op: IntBinOp::Add, .. }
                | Inst::PtrIdx { dst, .. }
                    if aligned_origin[dst.index()].is_some() => {}
                Inst::SlotStore { slot, off, val, .. } => {
                    if let Some((g, _)) = aligned_origin[val.index()]
                        && !clean_ptr_slots.contains_key(&(slot.0, off))
                    {
                        group_ok[g] = false;
                    }
                }
                Inst::Load { ty, ptr, off, .. } => {
                    if let Some((g, rel)) = aligned_origin[ptr.index()] {
                        if let Some(tot) = rel.checked_add(off as i64) {
                            record_access(g, tot, ty.bytes(), &mut group_ok, &mut group_max_hi);
                        } else {
                            group_ok[g] = false;
                        }
                    }
                }
                Inst::Store { ty, ptr, off, val } => {
                    if let Some((g, _)) = aligned_origin[val.index()] {
                        group_ok[g] = false;
                    }
                    if let Some((g, rel)) = aligned_origin[ptr.index()] {
                        if let Some(tot) = rel.checked_add(off as i64) {
                            record_access(g, tot, ty.bytes(), &mut group_ok, &mut group_max_hi);
                        } else {
                            group_ok[g] = false;
                        }
                    }
                }
                Inst::VecLoad { ptr, off, .. } => {
                    if let Some((g, rel)) = aligned_origin[ptr.index()] {
                        if let Some(tot) = rel.checked_add(off as i64) {
                            record_access(g, tot, 16, &mut group_ok, &mut group_max_hi);
                        } else {
                            group_ok[g] = false;
                        }
                    }
                }
                Inst::VecStore { ptr, off, val } => {
                    if let Some((g, _)) = aligned_origin[val.index()] {
                        group_ok[g] = false;
                    }
                    if let Some((g, rel)) = aligned_origin[ptr.index()] {
                        if let Some(tot) = rel.checked_add(off as i64) {
                            record_access(g, tot, 16, &mut group_ok, &mut group_max_hi);
                        } else {
                            group_ok[g] = false;
                        }
                    }
                }
                Inst::MemCpy { dst, src, len } => {
                    for p in [dst, src] {
                        if let Some((g, rel)) = aligned_origin[p.index()] {
                            record_access(g, rel, len, &mut group_ok, &mut group_max_hi);
                        }
                    }
                }
                Inst::LoadIdx { ty, base, idx, scale, .. } => {
                    if let Some((g, _)) = aligned_origin[idx.index()] {
                        group_ok[g] = false;
                    }
                    if let Some((g, rel)) = aligned_origin[base.index()] {
                        if scale <= 4
                            && let Some(c) = const_val[idx.index()]
                            && let Some(delta) = (c as i64).checked_shl(scale as u32)
                            && let Some(tot) = rel.checked_add(delta)
                        {
                            record_access(g, tot, ty.bytes(), &mut group_ok, &mut group_max_hi);
                        } else {
                            group_ok[g] = false;
                        }
                    }
                }
                Inst::StoreIdx { ty, base, idx, scale, val } => {
                    if let Some((g, _)) = aligned_origin[idx.index()] {
                        group_ok[g] = false;
                    }
                    if let Some((g, _)) = aligned_origin[val.index()] {
                        group_ok[g] = false;
                    }
                    if let Some((g, rel)) = aligned_origin[base.index()] {
                        if scale <= 4
                            && let Some(c) = const_val[idx.index()]
                            && let Some(delta) = (c as i64).checked_shl(scale as u32)
                            && let Some(tot) = rel.checked_add(delta)
                        {
                            record_access(g, tot, ty.bytes(), &mut group_ok, &mut group_max_hi);
                        } else {
                            group_ok[g] = false;
                        }
                    }
                }
                _ => {
                    inst.for_each_use(|v| {
                        if let Some((g, _)) = aligned_origin[v.index()] {
                            group_ok[g] = false;
                        }
                    });
                }
            }
        }
    }

    // Step 5: Disjointness & side-use verification on each target slot:
    // - No two groups on the same slot may overlap `[base_off .. base_off + max_hi + mask)`.
    // - No direct `SlotLoad`/`SlotStore`/`SlotCopy` on `slot` may overlap a surviving group's range.
    // - No other `StackAddr` on `slot` (outside this group's realign roots) may exist on `slot` unless
    //   it belongs to another non-overlapping group, AND each root's `raw_sa_val` must have ZERO uses
    //   outside the realign chain (ignoring unescaped write-only temp slots).
    let mut group_ranges: Vec<(u64, u64)> = Vec::with_capacity(ng);
    for g in 0..ng {
        let (slot, base_off, mask) = groups[g];
        let lo = base_off as u64;
        let hi = lo.saturating_add(group_max_hi[g].max(1)).saturating_add(mask as u64);
        if hi > f.slots[slot.index()].size as u64 {
            group_ok[g] = false;
        }
        group_ranges.push((lo, hi));
    }
    for g1 in 0..ng {
        for g2 in (g1 + 1)..ng {
            if groups[g1].0 == groups[g2].0 {
                let (l1, h1) = group_ranges[g1];
                let (l2, h2) = group_ranges[g2];
                if l1 < h2 && l2 < h1 {
                    group_ok[g1] = false;
                    group_ok[g2] = false;
                }
            }
        }
    }
    let mut slot_groups: FxMap<u32, Vec<usize>> = FxMap::default();
    for g in 0..ng {
        if group_ok[g] {
            slot_groups.entry(groups[g].0.0).or_default().push(g);
        }
    }
    if slot_groups.is_empty() {
        return 0;
    }

    // Track unescaped/below-min_addr temp slots that hold `raw_sa` / `add_realign` intermediates, plus identify
    // dead write-only `StackAddr`s (stored only into unread clean slots) so they never poison sibling groups!
    let mut temp_sa_slots: FxSet<(u32, u32)> = FxSet::default();
    let mut non_realign_sa_live: FxSet<u32> = FxSet::default();
    for (bi, b) in f.blocks.iter().enumerate() {
        let bb = BlockId(bi as u32);
        for (ii, inst) in b.insts.iter().enumerate() {
            if let Inst::SlotStore { ty, slot, off, val } = *inst
                && ty.bytes() == 8
                && (raw_sa[val.index()].is_some() || add_realign[val.index()].is_some())
                && is_clean_ptr_slot(slot, off, bb, ii)
            {
                temp_sa_slots.insert((slot.0, off));
                let has_read = exact8_loads.get(&(slot.0, off)).is_some_and(|v| !v.is_empty());
                if has_read && raw_sa[val.index()].is_some() && !root_sa_vals.contains(&val.0) {
                    non_realign_sa_live.insert(val.0);
                }
            } else {
                inst.for_each_use(|v| {
                    if raw_sa[v.index()].is_some() && !root_sa_vals.contains(&v.0) {
                        non_realign_sa_live.insert(v.0);
                    }
                });
            }
        }
        for phi in &b.phis {
            for &(_, v) in &phi.args {
                if raw_sa[v.index()].is_some() && !root_sa_vals.contains(&v.0) {
                    non_realign_sa_live.insert(v.0);
                }
            }
        }
        b.term.for_each_use(|v| {
            if raw_sa[v.index()].is_some() && !root_sa_vals.contains(&v.0) {
                non_realign_sa_live.insert(v.0);
            }
        });
    }
    let mut allowed_sa_use_vals: FxSet<u32> = FxSet::default();
    for r in &roots {
        allowed_sa_use_vals.insert(r.dst.0);
    }

    for b in &f.blocks {
        for phi in &b.phis {
            for &(_, av) in &phi.args {
                if let Some((s, _, _)) = raw_sa[av.index()]
                    && let Some(gs) = slot_groups.get(&s.0)
                {
                    for &g in gs {
                        group_ok[g] = false;
                    }
                }
            }
        }
        b.term.for_each_use(|v| {
            if let Some((s, _, _)) = raw_sa[v.index()]
                && let Some(gs) = slot_groups.get(&s.0)
            {
                for &g in gs {
                    group_ok[g] = false;
                }
            }
        });
        for inst in &b.insts {
            match *inst {
                Inst::StackAddr { dst, slot, off } => {
                    if !root_sa_vals.contains(&dst.0)
                        && non_realign_sa_live.contains(&dst.0)
                        && let Some(gs) = slot_groups.get(&slot.0)
                    {
                        for &g in gs {
                            let (_, gh) = group_ranges[g];
                            if has_neg_ptr_off || off < 0 || (off as u64) < gh {
                                group_ok[g] = false;
                            }
                        }
                    }
                }
                Inst::SlotLoad { ty, slot, off, .. } => {
                    if let Some(gs) = slot_groups.get(&slot.0) {
                        let lo = off as u64;
                        let hi = lo.saturating_add(ty.bytes() as u64);
                        for &g in gs {
                            let (gl, gh) = group_ranges[g];
                            if lo < gh && gl < hi {
                                group_ok[g] = false;
                            }
                        }
                    }
                }
                Inst::SlotStore { ty, slot, off, val } => {
                    if let Some(gs) = slot_groups.get(&slot.0) {
                        let lo = off as u64;
                        let hi = lo.saturating_add(ty.bytes() as u64);
                        for &g in gs {
                            let (gl, gh) = group_ranges[g];
                            if lo < gh && gl < hi {
                                group_ok[g] = false;
                            }
                        }
                    }
                    if let Some((s, _, _)) = raw_sa[val.index()]
                        && !temp_sa_slots.contains(&(slot.0, off))
                        && let Some(gs) = slot_groups.get(&s.0)
                    {
                        for &g in gs {
                            group_ok[g] = false;
                        }
                    }
                }
                Inst::SlotCopy { dst_slot, dst_off, src_slot, src_off, len } => {
                    for (slot, off) in [(dst_slot, dst_off), (src_slot, src_off)] {
                        if let Some(gs) = slot_groups.get(&slot.0) {
                            let lo = off as u64;
                            let hi = lo.saturating_add(len as u64);
                            for &g in gs {
                                let (gl, gh) = group_ranges[g];
                                if lo < gh && gl < hi {
                                    group_ok[g] = false;
                                }
                            }
                        }
                    }
                }
                Inst::Copy { dst, .. } | Inst::Bitcast { dst, .. }
                    if raw_sa[dst.index()].is_some() || add_realign[dst.index()].is_some() => {}
                Inst::IntBinImm { dst, op: IntBinOp::Add, .. } | Inst::IntBin { dst, op: IntBinOp::Add, .. }
                    if add_realign[dst.index()].is_some() => {}
                Inst::IntBinImm { dst, op: IntBinOp::And, .. } | Inst::IntBin { dst, op: IntBinOp::And, .. }
                    if allowed_sa_use_vals.contains(&dst.0) => {}
                _ => {
                    inst.for_each_use(|v| {
                        if let Some((s, _, _)) = raw_sa[v.index()]
                            && let Some(gs) = slot_groups.get(&s.0)
                        {
                            for &g in gs {
                                group_ok[g] = false;
                            }
                        }
                    });
                }
            }
        }
    }

    if !group_ok.iter().any(|&ok| ok) {
        return 0;
    }

    // Step 6: Rewrite surviving aligned roots -> `StackAddr(slot, base_off)` (and `VecLoad`/`VecStore` ->
    // `SlotLoad`/`SlotStore(Ty::V128)`), then clean up dead `raw_sa`/`add_realign` chain ops & write-only temp stores!
    let mut rewrites = 0usize;
    let mut root_sites: FxMap<(u32, usize), usize> = FxMap::default();
    for (ri, r) in roots.iter().enumerate() {
        if group_ok[r.group] {
            root_sites.insert((r.bb.0, r.ii), ri);
        }
    }

    for bi in 0..f.blocks.len() {
        let bb_u32 = bi as u32;
        let blk_needs = (0..f.blocks[bi].insts.len()).any(|ii| root_sites.contains_key(&(bb_u32, ii)))
            || f.blocks[bi].insts.iter().any(|inst| match *inst {
                Inst::VecLoad { ptr, .. } | Inst::VecStore { ptr, .. } => {
                    aligned_origin[ptr.index()].is_some_and(|(g, _)| group_ok[g])
                }
                _ => false,
            });
        if !blk_needs {
            continue;
        }
        let old = std::mem::take(&mut f.blocks[bi].insts);
        let mut out = Vec::with_capacity(old.len() + 4);
        for (ii, inst) in old.into_iter().enumerate() {
            if let Some(&ri) = root_sites.get(&(bb_u32, ii)) {
                let r = roots[ri];
                if r.dst_ty == Ty::Ptr {
                    out.push(Inst::StackAddr { dst: r.dst, slot: r.slot, off: r.base_off as i32 });
                } else {
                    let tmp = f.new_val(Ty::Ptr);
                    out.push(Inst::StackAddr { dst: tmp, slot: r.slot, off: r.base_off as i32 });
                    out.push(Inst::Bitcast { dst: r.dst, dst_ty: r.dst_ty, src: tmp });
                }
                rewrites += 1;
                continue;
            }
            match inst {
                Inst::VecLoad { dst, ptr, off }
                    if aligned_origin[ptr.index()].is_some_and(|(g, _)| group_ok[g]) =>
                {
                    let (g, rel) = aligned_origin[ptr.index()].unwrap();
                    let (slot, base_off, _) = groups[g];
                    let eff = (base_off as i64 + rel + off as i64) as u32;
                    out.push(Inst::SlotLoad { dst, ty: Ty::V128, slot, off: eff });
                    rewrites += 1;
                }
                Inst::VecStore { ptr, off, val }
                    if aligned_origin[ptr.index()].is_some_and(|(g, _)| group_ok[g]) =>
                {
                    let (g, rel) = aligned_origin[ptr.index()].unwrap();
                    let (slot, base_off, _) = groups[g];
                    let eff = (base_off as i64 + rel + off as i64) as u32;
                    out.push(Inst::SlotStore { ty: Ty::V128, slot, off: eff, val });
                    rewrites += 1;
                }
                other => out.push(other),
            }
        }
        f.blocks[bi].insts = out;
    }

    // Step 7: Immediately clean dead realign-chain ops & unescaped write-only `temp_sa_slots` stores so the
    // original `raw_p = StackAddr(slot, base_off)` dies BEFORE `compute_slot_esc_ranges` / `split_aggregate_slots`!
    for _ in 0..4 {
        let mut use_cnt = vec![0u32; f.val_ty.len()];
        let mut slot_read: FxSet<(u32, u32)> = FxSet::default();
        for b in &f.blocks {
            for phi in &b.phis {
                for &(_, v) in &phi.args {
                    if v.is_valid() {
                        use_cnt[v.index()] = use_cnt[v.index()].saturating_add(1);
                    }
                }
            }
            for inst in &b.insts {
                inst.for_each_use(|v| {
                    if v.is_valid() {
                        use_cnt[v.index()] = use_cnt[v.index()].saturating_add(1);
                    }
                });
                if let Inst::SlotLoad { slot, off, .. } = *inst {
                    slot_read.insert((slot.0, off));
                }
            }
            b.term.for_each_use(|v| {
                if v.is_valid() {
                    use_cnt[v.index()] = use_cnt[v.index()].saturating_add(1);
                }
            });
        }
        let mut removed = false;
        for b in &mut f.blocks {
            let before = b.insts.len();
            b.insts.retain(|inst| match *inst {
                Inst::SlotStore { slot, off, .. }
                    if temp_sa_slots.contains(&(slot.0, off)) && !slot_read.contains(&(slot.0, off)) =>
                {
                    false
                }
                Inst::StackAddr { dst, .. }
                    if (root_sa_vals.contains(&dst.0) || !non_realign_sa_live.contains(&dst.0))
                        && use_cnt[dst.index()] == 0 =>
                {
                    false
                }
                Inst::Copy { dst, .. }
                | Inst::Bitcast { dst, .. }
                | Inst::IntBin { dst, .. }
                | Inst::IntBinImm { dst, .. }
                | Inst::SlotLoad { dst, .. }
                    if chain_vals.contains(&dst.0) && use_cnt[dst.index()] == 0 =>
                {
                    false
                }
                _ => true,
            });
            if b.insts.len() != before {
                removed = true;
            }
        }
        if !removed {
            break;
        }
    }

    rewrites
}

/// Phase 1: Rewrites `Load`/`Store`/`MemCpy` through constant-offset `StackAddr` pointer trees (including
/// intra-block `SlotStore` -> `SlotLoad` pointer temps emitted by `lift.rs`) into direct
/// `SlotLoad`/`SlotStore`/`SlotCopy`, then eliminates dead pointer-temp stores and dead address calculations.
fn rewrite_stack_addr_derefs(
    f: &mut SsaFn,
    dom_preds: &mut Option<(DomTree, Vec<Vec<BlockId>>)>,
    force_dce: bool,
) -> (usize, Vec<Option<(SlotId, i64)>>) {
    if !f.blocks.iter().any(|b| b.insts.iter().any(|i| matches!(i, Inst::StackAddr { .. }))) {
        return (0, Vec::new());
    }
    let nv = f.val_ty.len();
    let mut const_val: Vec<Option<u64>> = vec![None; nv];
    let mut ptr_origin: Vec<Option<(SlotId, i64)>> = vec![None; nv];

    // Collect constant values + `StackAddr`-derived pointer origins AND rewrite `Load`/`Store`/`LoadIdx`/`StoreIdx`/`MemCpy`
    // inline in RPO order, propagating `slot_ptr`/`slot_const` across single-predecessor non-lpad edges AND across
    // loops/multi-pred merges via single-write dominated slot forwarding (`LockGuard`/`RawTable::find`/`Option<&T>`).
    let (dom, preds) = dom_preds.get_or_insert_with(|| DomTree::compute_with_preds(f));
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
    let mut ptr_slot_stores: Vec<(SlotId, u32)> = Vec::new();
    let mut dyn_stack_ptr: Vec<bool> = Vec::new();
    let mut direct_esc_off: Vec<u32> = vec![u32::MAX; ns];
    let mark_direct_esc = |deo: &mut [u32], orig: Option<(SlotId, i64)>| {
        if let Some((s, off)) = orig {
            let eo = if off < 0 { 0 } else { (off as u64).min(u32::MAX as u64) as u32 };
            if eo < deo[s.index()] {
                deo[s.index()] = eo;
            }
        }
    };
    let mark_dyn_ptr = |dsp: &mut Vec<bool>, nv: usize, dst: Val| {
        if dsp.is_empty() {
            dsp.resize(nv, false);
        }
        dsp[dst.index()] = true;
    };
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
                    } else if !dyn_stack_ptr.is_empty() && dyn_stack_ptr[src.index()] {
                        dyn_stack_ptr[dst.index()] = true;
                    }
                }
                Inst::Select { dst, tval, fval, .. } => {
                    if let (Some(o1), Some(o2)) = (ptr_origin[tval.index()], ptr_origin[fval.index()])
                        && o1 == o2
                    {
                        ptr_origin[dst.index()] = Some(o1);
                    } else if ptr_origin[tval.index()].is_some()
                        || ptr_origin[fval.index()].is_some()
                        || (!dyn_stack_ptr.is_empty() && (dyn_stack_ptr[tval.index()] || dyn_stack_ptr[fval.index()]))
                    {
                        mark_dyn_ptr(&mut dyn_stack_ptr, nv, dst);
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
                            ptr_slot_stores.push((slot, off.saturating_add(8)));
                            slot_ptr.insert((slot.0, off), orig);
                            if sole {
                                sole_slot_ptr.insert((slot.0, off), (bb, ii, orig));
                            }
                        } else if !dyn_stack_ptr.is_empty() && dyn_stack_ptr[val.index()] {
                            ptr_slot_stores.push((slot, off.saturating_add(8)));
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
                                .then(|| (dst_off.saturating_add(o - slo), orig))
                        })
                        .collect();
                    let snap_const: Vec<(u32, u64)> = slot_const
                        .iter()
                        .filter_map(|(&(s, o), &c)| {
                            (s == src_slot.0 && o >= slo && o.saturating_add(8) <= shi)
                                .then(|| (dst_off.saturating_add(o - slo), c))
                        })
                        .collect();
                    let lo = dst_off;
                    let hi = dst_off.saturating_add(len);
                    slot_ptr.retain(|&(s, o), _| s != dst_slot.0 || o + 8 <= lo || o >= hi);
                    slot_const.retain(|&(s, o), _| s != dst_slot.0 || o + 8 <= lo || o >= hi);
                    for (no, orig) in snap_ptr {
                        ptr_slot_stores.push((dst_slot, no.saturating_add(8)));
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
                    } else {
                        mark_direct_esc(&mut direct_esc_off, ptr_origin[ptr.index()]);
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
                                ptr_slot_stores.push((slot, rel.saturating_add(8)));
                                slot_ptr.insert((slot.0, rel), orig);
                            } else if !dyn_stack_ptr.is_empty() && dyn_stack_ptr[val.index()] {
                                ptr_slot_stores.push((slot, rel.saturating_add(8)));
                            }
                            if let Some(c) = const_val[val.index()] {
                                slot_const.insert((slot.0, rel), c);
                            }
                        }
                    } else {
                        mark_direct_esc(&mut direct_esc_off, ptr_origin[ptr.index()]);
                        mark_direct_esc(&mut direct_esc_off, ptr_origin[val.index()]);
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
                                    .then(|| (drel.saturating_add(o - srel), orig))
                            })
                            .collect();
                        let snap_const: Vec<(u32, u64)> = slot_const
                            .iter()
                            .filter_map(|(&(s, o), &c)| {
                                (s == ss.0 && o >= srel && o.saturating_add(8) <= shi)
                                    .then(|| (drel.saturating_add(o - srel), c))
                            })
                            .collect();
                        let hi = drel.saturating_add(len);
                        slot_ptr.retain(|&(s, o), _| s != ds.0 || o + 8 <= drel || o >= hi);
                        slot_const.retain(|&(s, o), _| s != ds.0 || o + 8 <= drel || o >= hi);
                        for (no, orig) in snap_ptr {
                            ptr_slot_stores.push((ds, no.saturating_add(8)));
                            slot_ptr.insert((ds.0, no), orig);
                        }
                        for (no, c) in snap_const {
                            slot_const.insert((ds.0, no), c);
                        }
                    } else {
                        mark_direct_esc(&mut direct_esc_off, ptr_origin[dst.index()]);
                        mark_direct_esc(&mut direct_esc_off, ptr_origin[src.index()]);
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
                    } else {
                        mark_direct_esc(&mut direct_esc_off, ptr_origin[base.index()]);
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
                                ptr_slot_stores.push((slot, rel.saturating_add(8)));
                                slot_ptr.insert((slot.0, rel), orig);
                            } else if !dyn_stack_ptr.is_empty() && dyn_stack_ptr[val.index()] {
                                ptr_slot_stores.push((slot, rel.saturating_add(8)));
                            }
                            if let Some(cv) = const_val[val.index()] {
                                slot_const.insert((slot.0, rel), cv);
                            }
                        }
                    } else {
                        mark_direct_esc(&mut direct_esc_off, ptr_origin[base.index()]);
                        mark_direct_esc(&mut direct_esc_off, ptr_origin[val.index()]);
                        slot_ptr.clear();
                        slot_const.clear();
                    }
                }
                Inst::Call(ref ci) => {
                    for &(_, _, a) in &ci.args {
                        mark_direct_esc(&mut direct_esc_off, ptr_origin[a.index()]);
                    }
                    slot_ptr.clear();
                    slot_const.clear();
                }
                Inst::AtomicStore { val, .. } | Inst::AtomicRmw { val, .. } => {
                    mark_direct_esc(&mut direct_esc_off, ptr_origin[val.index()]);
                    slot_ptr.clear();
                    slot_const.clear();
                }
                Inst::AtomicCas { expected, desired, .. } => {
                    mark_direct_esc(&mut direct_esc_off, ptr_origin[expected.index()]);
                    mark_direct_esc(&mut direct_esc_off, ptr_origin[desired.index()]);
                    slot_ptr.clear();
                    slot_const.clear();
                }
                Inst::Fence { .. } | Inst::VecStore { .. } => {
                    slot_ptr.clear();
                    slot_const.clear();
                }
                Inst::IntBinImm { dst, op: IntBinOp::Add, lhs, imm, .. } => {
                    if let Some((slot, off)) = ptr_origin[lhs.index()]
                        && let Some(no) = off.checked_add(imm as i64)
                    {
                        ptr_origin[dst.index()] = Some((slot, no));
                    } else if !dyn_stack_ptr.is_empty() && dyn_stack_ptr[lhs.index()] {
                        dyn_stack_ptr[dst.index()] = true;
                    }
                }
                Inst::IntBinImm { dst, op: IntBinOp::Sub, lhs, imm, .. } => {
                    if let Some((slot, off)) = ptr_origin[lhs.index()]
                        && let Some(no) = off.checked_sub(imm as i64)
                    {
                        ptr_origin[dst.index()] = Some((slot, no));
                    } else if !dyn_stack_ptr.is_empty() && dyn_stack_ptr[lhs.index()] {
                        dyn_stack_ptr[dst.index()] = true;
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
                    } else if ptr_origin[lhs.index()].is_some()
                        || ptr_origin[rhs.index()].is_some()
                        || (!dyn_stack_ptr.is_empty() && (dyn_stack_ptr[lhs.index()] || dyn_stack_ptr[rhs.index()]))
                    {
                        mark_dyn_ptr(&mut dyn_stack_ptr, nv, dst);
                    }
                }
                Inst::PtrIdx { dst, base, idx, scale } => {
                    if let Some((slot, off)) = ptr_origin[base.index()]
                        && let Some(c) = const_val[idx.index()]
                        && let Some(delta) = (c as i64).checked_shl(scale as u32)
                        && let Some(no) = off.checked_add(delta)
                    {
                        ptr_origin[dst.index()] = Some((slot, no));
                    } else if ptr_origin[base.index()].is_some()
                        || (!dyn_stack_ptr.is_empty() && dyn_stack_ptr[base.index()])
                    {
                        mark_dyn_ptr(&mut dyn_stack_ptr, nv, dst);
                    }
                }
                _ => {}
            }
        }
        f.blocks[bi].term.for_each_use(|v| mark_direct_esc(&mut direct_esc_off, ptr_origin[v.index()]));
        visited[bi] = true;
        if !slot_ptr.is_empty() {
            out_ptr[bi] = Some(slot_ptr.clone());
        }
        if !slot_const.is_empty() {
            out_const[bi] = Some(slot_const.clone());
        }
    }

    // Wave 113: Dissolve `VecStore` / `VecLoad` on unescaped `<= 64 B` stack slots (e.g. `memset(slot, 0, 32..=64)`
    // and `memmove(slot, src, 16..=64)` lowered by `mem_opt::lower_mem_intrinsics`!) into `2× I64` `SlotStore`/`SlotLoad`
    // so `StackAddr` dies and SROA + `mem2reg` promote the entire struct to pure registers (0 stack bytes!).
    rewrites += dissolve_vec_slot_ops(f, &mut ptr_origin, &const_val);

    // Iteratively DCE dead pure pointer ops, dead `SlotLoad`s, and (ONLY when a stack-derived pointer was stored
    // into a `SlotStore` strictly below any directly-escaping `StackAddr` on that slot!) provably-dead pointer-temp
    // `SlotStore`s. Skips Step 2's fixed-point escape analysis on 99.5%+ of `rustc` functions while keeping `vsimd`
    // dead `tc(&a)` frame dissolution 100% intact! Only bump `rewrites` by 1 when `rewrites == 0 && dissolved > 0`
    // so we never inflate SROA site counts!
    let has_cand_ptr_slot_store =
        !ptr_slot_stores.is_empty() && ptr_slot_stores.iter().any(|&(s, hi)| hi <= direct_esc_off[s.index()]);
    if force_dce || rewrites > 0 || has_cand_ptr_slot_store {
        let dissolved = dce_dead_pure_addr_ops(f, &ptr_origin, has_cand_ptr_slot_store);
        if rewrites == 0 && dissolved > 0 {
            rewrites += 1;
        }
    }
    (rewrites, ptr_origin)
}

fn dissolve_vec_slot_ops(
    f: &mut SsaFn,
    ptr_origin: &mut Vec<Option<(SlotId, i64)>>,
    const_val: &[Option<u64>],
) -> usize {
    use crate::ir::VecElem;

    let ns = f.slots.len();
    let mut cand_slot = vec![false; ns];
    let mut any_cand = false;

    for b in &f.blocks {
        for inst in &b.insts {
            let (ptr, off) = match *inst {
                Inst::VecLoad { ptr, off, .. } | Inst::VecStore { ptr, off, .. } => (ptr, off),
                _ => continue,
            };
            if let Some((slot, base)) = ptr_origin.get(ptr.index()).copied().flatten()
                && !f.slots[slot.index()].dead
                && f.slots[slot.index()].size <= 64
                && let Some(total) = base.checked_add(off as i64)
                && total >= 0
                && (total as u64).saturating_add(16) <= f.slots[slot.index()].size as u64
            {
                cand_slot[slot.index()] = true;
                any_cand = true;
            }
        }
    }
    if !any_cand {
        return 0;
    }

    // Profitability & escape guard: ONLY dissolve `VecLoad`/`VecStore` for slots whose remaining `StackAddr`-derived
    // uses are ALL pure address ops or in-bounds `VecLoad`/`VecStore` (so genuinely escaped 32B/64B slots keep fast
    // NEON `stp q, q` untouched!).
    let slot_of = |v: Val| -> Option<usize> {
        ptr_origin.get(v.index()).copied().flatten().map(|(s, _)| s.index())
    };
    for b in &f.blocks {
        for phi in &b.phis {
            if ptr_origin.get(phi.dst.index()).copied().flatten().is_none() {
                for &(_, v) in &phi.args {
                    if let Some(si) = slot_of(v) {
                        cand_slot[si] = false;
                    }
                }
            }
        }
        for inst in &b.insts {
            match *inst {
                Inst::StackAddr { .. } => {}
                Inst::Copy { dst, src, .. }
                | Inst::Bitcast { dst, src, .. }
                | Inst::IntBinImm { dst, op: IntBinOp::Add | IntBinOp::Sub, lhs: src, .. } => {
                    if ptr_origin.get(dst.index()).copied().flatten().is_none()
                        && let Some(si) = slot_of(src)
                    {
                        cand_slot[si] = false;
                    }
                }
                Inst::IntBin { dst, op: IntBinOp::Add, lhs, rhs, .. } => {
                    if ptr_origin.get(dst.index()).copied().flatten().is_none() {
                        if let Some(si) = slot_of(lhs) {
                            cand_slot[si] = false;
                        }
                        if let Some(si) = slot_of(rhs) {
                            cand_slot[si] = false;
                        }
                    }
                }
                Inst::PtrIdx { dst, base, idx, .. } => {
                    if let Some(si) = slot_of(idx) {
                        cand_slot[si] = false;
                    }
                    if ptr_origin.get(dst.index()).copied().flatten().is_none()
                        && let Some(si) = slot_of(base)
                    {
                        cand_slot[si] = false;
                    }
                }
                Inst::Select { dst, cond, tval, fval, .. } => {
                    if let Some(si) = slot_of(cond) {
                        cand_slot[si] = false;
                    }
                    if ptr_origin.get(dst.index()).copied().flatten().is_none() {
                        if let Some(si) = slot_of(tval) {
                            cand_slot[si] = false;
                        }
                        if let Some(si) = slot_of(fval) {
                            cand_slot[si] = false;
                        }
                    }
                }
                Inst::VecLoad { ptr, off, .. } => {
                    if let Some((slot, base)) = ptr_origin.get(ptr.index()).copied().flatten()
                        && cand_slot[slot.index()]
                    {
                        let ok = base
                            .checked_add(off as i64)
                            .is_some_and(|t| t >= 0 && (t as u64).saturating_add(16) <= f.slots[slot.index()].size as u64);
                        if !ok {
                            cand_slot[slot.index()] = false;
                        }
                    }
                }
                Inst::VecStore { ptr, off, val } => {
                    if let Some(si) = slot_of(val) {
                        cand_slot[si] = false;
                    }
                    if let Some((slot, base)) = ptr_origin.get(ptr.index()).copied().flatten()
                        && cand_slot[slot.index()]
                    {
                        let ok = base
                            .checked_add(off as i64)
                            .is_some_and(|t| t >= 0 && (t as u64).saturating_add(16) <= f.slots[slot.index()].size as u64);
                        if !ok {
                            cand_slot[slot.index()] = false;
                        }
                    }
                }
                _ => {
                    inst.for_each_use(|v| {
                        if let Some(si) = slot_of(v) {
                            cand_slot[si] = false;
                        }
                    });
                }
            }
        }
        b.term.for_each_use(|v| {
            if let Some(si) = slot_of(v) {
                cand_slot[si] = false;
            }
        });
    }

    if !cand_slot.iter().any(|&c| c) {
        return 0;
    }

    // Collect constant `V128` splats/consts (`memset(slot, 0, 32)` -> zero `VecExtract`!).
    let mut vec_const_i64: Vec<Option<(u64, u64)>> = vec![None; f.val_ty.len()];
    for b in &f.blocks {
        for inst in &b.insts {
            match *inst {
                Inst::VecConst { dst, lo, hi } => {
                    vec_const_i64[dst.index()] = Some((lo, hi));
                }
                Inst::VecSplat { dst, elem, src } => {
                    if let Some(c) = const_val.get(src.index()).copied().flatten() {
                        let w = match elem {
                            VecElem::I8 => u64::from_ne_bytes([c as u8; 8]),
                            VecElem::I16 => {
                                let b2 = (c as u16).to_ne_bytes();
                                u64::from_ne_bytes([b2[0], b2[1], b2[0], b2[1], b2[0], b2[1], b2[0], b2[1]])
                            }
                            VecElem::I32 | VecElem::F32 => {
                                let w32 = (c as u32) as u64;
                                w32 | (w32 << 32)
                            }
                            VecElem::I64 | VecElem::F64 => c,
                        };
                        vec_const_i64[dst.index()] = Some((w, w));
                    }
                }
                _ => {}
            }
        }
    }

    let mut rewrites = 0usize;
    for bi in 0..f.blocks.len() {
        let has_hit = f.blocks[bi].insts.iter().any(|i| match *i {
            Inst::VecLoad { ptr, .. } | Inst::VecStore { ptr, .. } => {
                ptr_origin.get(ptr.index()).copied().flatten().is_some_and(|(s, _)| cand_slot[s.index()])
            }
            _ => false,
        });
        if !has_hit {
            continue;
        }
        let old = std::mem::take(&mut f.blocks[bi].insts);
        let mut out = Vec::with_capacity(old.len() + 8);
        for inst in old {
            match inst {
                Inst::VecStore { ptr, off, val } => {
                    if let Some((slot, base)) = ptr_origin.get(ptr.index()).copied().flatten()
                        && cand_slot[slot.index()]
                        && let Some(total) = base.checked_add(off as i64)
                    {
                        let rel = total as u32;
                        if let Some((lo_c, hi_c)) = vec_const_i64.get(val.index()).copied().flatten() {
                            let c_lo = f.new_val(Ty::I64);
                            out.push(Inst::Const { dst: c_lo, ty: Ty::I64, val: lo_c });
                            let c_hi = if hi_c == lo_c {
                                c_lo
                            } else {
                                let v = f.new_val(Ty::I64);
                                out.push(Inst::Const { dst: v, ty: Ty::I64, val: hi_c });
                                v
                            };
                            out.push(Inst::SlotStore { ty: Ty::I64, slot, off: rel, val: c_lo });
                            out.push(Inst::SlotStore { ty: Ty::I64, slot, off: rel + 8, val: c_hi });
                        } else {
                            let lo = f.new_val(Ty::I64);
                            let hi = f.new_val(Ty::I64);
                            out.push(Inst::VecExtract { dst: lo, dst_ty: Ty::I64, elem: VecElem::I64, vec: val, lane: 0 });
                            out.push(Inst::VecExtract { dst: hi, dst_ty: Ty::I64, elem: VecElem::I64, vec: val, lane: 1 });
                            out.push(Inst::SlotStore { ty: Ty::I64, slot, off: rel, val: lo });
                            out.push(Inst::SlotStore { ty: Ty::I64, slot, off: rel + 8, val: hi });
                        }
                        rewrites += 1;
                        continue;
                    }
                    out.push(inst);
                }
                Inst::VecLoad { dst, ptr, off } => {
                    if let Some((slot, base)) = ptr_origin.get(ptr.index()).copied().flatten()
                        && cand_slot[slot.index()]
                        && let Some(total) = base.checked_add(off as i64)
                    {
                        let rel = total as u32;
                        let lo = f.new_val(Ty::I64);
                        let hi = f.new_val(Ty::I64);
                        let v0 = f.new_val(Ty::V128);
                        out.push(Inst::SlotLoad { dst: lo, ty: Ty::I64, slot, off: rel });
                        out.push(Inst::SlotLoad { dst: hi, ty: Ty::I64, slot, off: rel + 8 });
                        out.push(Inst::VecSplat { dst: v0, elem: VecElem::I64, src: lo });
                        out.push(Inst::VecInsert { dst, elem: VecElem::I64, vec: v0, lane: 1, val: hi });
                        rewrites += 1;
                        continue;
                    }
                    out.push(inst);
                }
                _ => out.push(inst),
            }
        }
        f.blocks[bi].insts = out;
    }

    ptr_origin.resize(f.val_ty.len(), None);
    rewrites
}

#[inline]
fn merge_sorted_intervals(v: &mut Vec<(u32, u32)>) {
    if v.len() <= 1 {
        return;
    }
    v.sort_unstable();
    let mut w = 0usize;
    for r in 1..v.len() {
        let (lo, hi) = v[r];
        if lo <= v[w].1 {
            if hi > v[w].1 {
                v[w].1 = hi;
            }
        } else {
            w += 1;
            v[w] = (lo, hi);
        }
    }
    v.truncate(w + 1);
}

#[inline]
fn overlaps_merged(v: &[(u32, u32)], lo: u32, hi: u32) -> bool {
    if v.len() <= 8 {
        for &(rlo, rhi) in v {
            if rlo >= hi {
                return false;
            }
            if rhi > lo {
                return true;
            }
        }
        return false;
    }
    let idx = v.partition_point(|&(rlo, _)| rlo < hi);
    idx > 0 && v[idx - 1].1 > lo
}

/// Iteratively DCEs dead pure address ops (Step 1, O(N) compaction) and, when `run_step2` is true, dead unread
/// `SlotStore`s holding non-escaping `StackAddr` pointer temps (Step 2, O(N) compaction + merged read intervals).
/// Returns ONLY the number of dissolved `Inst::StackAddr` instructions so ordinary scalar DCE never inflates SROA
/// site counts or triggers redundant `sroa`/`mem2reg` rounds!
fn dce_dead_pure_addr_ops(f: &mut SsaFn, ptr_origin: &[Option<(SlotId, i64)>], run_step2: bool) -> usize {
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

    let mut deleted_stack_addrs = 0usize;
    let mut keep: Vec<bool> = Vec::new();
    let mut live_reads: Vec<Vec<(u32, u32)>> = Vec::new();
    let mut copy_reads: Vec<Vec<(u32, u32)>> = Vec::new();
    let mut esc_reads: Vec<Vec<(u32, u32)>> = Vec::new();
    let mut dyn_esc_reads: Vec<Vec<(u32, u32)>> = Vec::new();
    let mut esc_val: Vec<bool> = Vec::new();
    let mut dyn_esc_val: Vec<bool> = Vec::new();
    let mut min_real_esc: Vec<u32> = Vec::new();

    let mut changed = true;
    while changed {
        changed = false;
        // 1. Delete dead pure address ops and dead `SlotLoad`s (0 uses) via O(N) backward mark + forward compact!
        for b in &mut f.blocks {
            let len = b.insts.len();
            if len == 0 {
                continue;
            }
            let mut any_dead = false;
            keep.clear();
            keep.resize(len, true);
            for i in (0..len).rev() {
                let is_dead_pure = match b.insts[i] {
                    Inst::StackAddr { dst, .. }
                    | Inst::SlotLoad { dst, .. }
                    | Inst::Copy { dst, .. }
                    | Inst::Bitcast { dst, .. }
                    | Inst::IntBinImm { dst, op: IntBinOp::Add | IntBinOp::Sub, .. }
                    | Inst::IntBin { dst, op: IntBinOp::Add, .. }
                    | Inst::PtrIdx { dst, .. }
                    | Inst::VecSplat { dst, .. }
                    | Inst::VecConst { dst, .. } => uses[dst.index()] == 0,
                    _ => false,
                };
                if is_dead_pure {
                    if matches!(b.insts[i], Inst::StackAddr { .. }) {
                        deleted_stack_addrs += 1;
                    }
                    b.insts[i].for_each_use(|v| uses[v.index()] = uses[v.index()].saturating_sub(1));
                    keep[i] = false;
                    any_dead = true;
                    changed = true;
                }
            }
            if any_dead {
                let mut idx = 0usize;
                b.insts.retain(|_| {
                    let k = keep[idx];
                    idx += 1;
                    k
                });
            }
        }
        if !run_step2 {
            continue;
        }

        // 2. Delete `SlotStore(s, off, ptr_val)` where NO live `SlotLoad`/`SlotCopy` reads `[off, off + sz)` on `s`
        //    AND no truly-escaping `StackAddr(s, e)` with `e <= off` exists!
        //    Compute `esc_val` starting ONLY from real escapes (calls, terminators, phis, unknown loads/stores,
        //    non-offset arithmetic, and `SlotCopy`-read bytes) and propagate backward through pure pointer ops AND
        //    through `(SlotLoad -> SlotStore)` chains ONLY when the `SlotLoad`'s `dst` is itself `esc_val`!
        //    Also track `dyn_esc_val` for escaping dynamic/negative pointer steps (`IntBin`/`PtrIdx`/`IntBinImm(Sub)`):
        //    an escaping `PtrIdx` clamps `min_real_esc[slot] = 0` inside the fixed-point loop (even across multi-hop
        //    `SlotStore -> SlotLoad`), while a dead `!esc_val` `PtrIdx` (e.g. dead `vsimd` `V256` branches!) never
        //    poisons the slot!
        if live_reads.is_empty() {
            live_reads.resize_with(ns, Vec::new);
            copy_reads.resize_with(ns, Vec::new);
            esc_reads.resize_with(ns, Vec::new);
            dyn_esc_reads.resize_with(ns, Vec::new);
            esc_val.resize(nv, false);
            dyn_esc_val.resize(nv, false);
            min_real_esc.resize(ns, u32::MAX);
        } else {
            for v in &mut live_reads {
                v.clear();
            }
            for v in &mut copy_reads {
                v.clear();
            }
            esc_val.fill(false);
            dyn_esc_val.fill(false);
        }

        let mut any_slot_store = false;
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
                    Inst::SlotStore { .. } => {
                        any_slot_store = true;
                    }
                    Inst::StackAddr { .. }
                    | Inst::Copy { .. }
                    | Inst::Bitcast { .. }
                    | Inst::IntBinImm { op: IntBinOp::Add | IntBinOp::Sub, .. }
                    | Inst::IntBin { op: IntBinOp::Add, .. }
                    | Inst::PtrIdx { .. } => {}
                    _ => {
                        let is_dyn = matches!(inst, Inst::IntBin { .. });
                        inst.for_each_use(|v| {
                            esc_val[v.index()] = true;
                            if is_dyn {
                                dyn_esc_val[v.index()] = true;
                            }
                        });
                    }
                }
            }
        }
        if !any_slot_store {
            continue;
        }
        for si in 0..ns {
            merge_sorted_intervals(&mut live_reads[si]);
            merge_sorted_intervals(&mut copy_reads[si]);
        }

        // Propagate `esc_val` & `dyn_esc_val` backward through pure ptr ops, `SlotStore`s feeding escaping
        // `SlotLoad`s / `SlotCopy`s, AND `SlotStore`s into bytes visible through any escaping `StackAddr(slot, eo)`
        // (`hi > min_real_esc[slot]`), iterating to a fixed point so multi-hop pointer chains (`slot_name -> p_name
        // -> slot_pred -> p_pred -> slot_env -> p_env -> Call`) are never falsely deleted.
        let mut prop = true;
        while prop {
            prop = false;
            min_real_esc.fill(u32::MAX);
            for (vi, &esc) in esc_val.iter().enumerate() {
                if esc
                    && let Some((slot, off)) = ptr_origin.get(vi).copied().flatten()
                {
                    let eo = if dyn_esc_val[vi] || off < 0 { 0 } else { off as u32 };
                    if eo < min_real_esc[slot.index()] {
                        min_real_esc[slot.index()] = eo;
                    }
                }
            }
            for v in &mut esc_reads {
                v.clear();
            }
            for v in &mut dyn_esc_reads {
                v.clear();
            }
            for b in &f.blocks {
                for inst in &b.insts {
                    match *inst {
                        Inst::StackAddr { dst, slot, off } if esc_val[dst.index()] => {
                            let eo = if dyn_esc_val[dst.index()] || off < 0 { 0 } else { off as u32 };
                            if eo < min_real_esc[slot.index()] {
                                min_real_esc[slot.index()] = eo;
                            }
                        }
                        Inst::SlotLoad { dst, ty, slot, off } if esc_val[dst.index()] => {
                            let r = (off, off.saturating_add(ty.bytes()));
                            esc_reads[slot.index()].push(r);
                            if dyn_esc_val[dst.index()] {
                                dyn_esc_reads[slot.index()].push(r);
                            }
                        }
                        _ => {}
                    }
                }
            }
            for si in 0..ns {
                merge_sorted_intervals(&mut esc_reads[si]);
                merge_sorted_intervals(&mut dyn_esc_reads[si]);
            }
            for b in &f.blocks {
                for inst in &b.insts {
                    if let Inst::SlotStore { ty, slot, off, val } = *inst {
                        let lo = off;
                        let hi = off.saturating_add(ty.bytes());
                        let si = slot.index();
                        let feeds_esc = hi > min_real_esc[si]
                            || overlaps_merged(&copy_reads[si], lo, hi)
                            || overlaps_merged(&esc_reads[si], lo, hi);
                        if feeds_esc && !esc_val[val.index()] {
                            esc_val[val.index()] = true;
                            prop = true;
                        }
                        if overlaps_merged(&dyn_esc_reads[si], lo, hi) && !dyn_esc_val[val.index()] {
                            dyn_esc_val[val.index()] = true;
                            prop = true;
                        }
                    } else if let Some(d) = inst.dst()
                        && esc_val[d.index()]
                    {
                        let is_dyn_step = matches!(
                            inst,
                            Inst::IntBin { .. } | Inst::PtrIdx { .. } | Inst::IntBinImm { op: IntBinOp::Sub, .. }
                        );
                        let prop_dyn = dyn_esc_val[d.index()] || is_dyn_step;
                        inst.for_each_use(|u| {
                            if !esc_val[u.index()] {
                                esc_val[u.index()] = true;
                                prop = true;
                            }
                            if prop_dyn && !dyn_esc_val[u.index()] {
                                dyn_esc_val[u.index()] = true;
                                prop = true;
                            }
                        });
                    }
                }
            }
        }

        // Now remove dead unread `SlotStore`s strictly below `min_real_esc[slot]` with 0 overlapping reads (O(N))!
        for b in &mut f.blocks {
            let len = b.insts.len();
            if len == 0 {
                continue;
            }
            let mut any_dead = false;
            keep.clear();
            keep.resize(len, true);
            for (i, inst) in b.insts.iter().enumerate() {
                if let Inst::SlotStore { ty, slot, off, val } = *inst
                    && off.saturating_add(ty.bytes()) <= min_real_esc[slot.index()]
                    && !overlaps_merged(&live_reads[slot.index()], off, off.saturating_add(ty.bytes()))
                {
                    uses[val.index()] = uses[val.index()].saturating_sub(1);
                    keep[i] = false;
                    any_dead = true;
                    changed = true;
                }
            }
            if any_dead {
                let mut idx = 0usize;
                b.insts.retain(|_| {
                    let k = keep[idx];
                    idx += 1;
                    k
                });
            }
        }
    }
    deleted_stack_addrs
}

/// Computes a boundary-respecting scalar chunk plan `Vec<(rel_off, Ty)>` covering `[0..len)` capped at `max_chunks`.
/// When `aligned` is true (memory copies), enforces natural alignment `(cur & (sz-1)) == 0`; when `aligned` is false
/// (non-escaping mixed-width SROA where each sub-chunk splits to an offset-0 register-promoted scalar slot), packs
/// greedily without odd-offset fragmentation (e.g. `Result<[u8; N], TryFromSliceError>` `+0` tag + `+1` payload).
fn plan_chunks(len: u32, cuts: &[u32], max_chunks: usize, aligned: bool) -> Option<Vec<(u32, Ty)>> {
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
            let (sz, ty) = if rem >= 8 && (!aligned || (cur & 7) == 0) {
                (8, Ty::I64)
            } else if rem >= 4 && (!aligned || (cur & 3) == 0) {
                (4, Ty::I32)
            } else if rem >= 2 && (!aligned || (cur & 1) == 0) {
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

#[inline]
fn plan_copy_chunks(len: u32, cuts: &[u32], max_chunks: usize) -> Option<Vec<(u32, Ty)>> {
    plan_chunks(len, cuts, max_chunks, true)
}

/// Phase 2: Scalarizes small `SlotCopy` instructions (non-overlapping `<= 128 B` and overlapping `<= 64 B`) AND
/// small one-sided `MemCpy` instructions (`slot <-> ptr`, `<= 64 B`) using load-all-then-store-all field-aligned
/// scalar pairs so `Option<T>` / `Result<T, E>` / `SpanData` / sret struct temps dissolve straight into registers.
fn scalarize_slot_copies(
    f: &mut SsaFn,
    ptr_origin: &[Option<(SlotId, i64)>],
    attrs: Option<&[FnAttrs]>,
    rpo_hint: Option<&[BlockId]>,
) -> usize {
    let mut has_copy_or_memcpy = false;
    let mut need_esc_ranges = false;
    for b in &f.blocks {
        for inst in &b.insts {
            match *inst {
                Inst::SlotCopy { len, .. } => {
                    has_copy_or_memcpy = true;
                    if len > 32 && len <= MAX_SCALARIZE_COPY_BYTES {
                        need_esc_ranges = true;
                    }
                }
                Inst::MemCpy { len, .. } => {
                    has_copy_or_memcpy = true;
                    if len > 32 && len <= MAX_SCALARIZE_MEMCPY_BYTES {
                        need_esc_ranges = true;
                    }
                }
                _ => {}
            }
        }
    }
    if !has_copy_or_memcpy {
        return 0;
    }

    let ns = f.slots.len();
    // Collect per-slot known scalar access boundaries `(off, off + sz)` AND exact non-`MemCpy` escaped
    // intervals (`esc_ranges`, computed lazily ONLY when a `33..=128 B` `SlotCopy` or `33..=64 B` `MemCpy`
    // exists!) so a bounded escape at offset 0 in a monolithic `lift.rs` frame slot never blocks scalarizing
    // disjoint non-escaping temps above it!
    let mut slot_bounds: Vec<Vec<(u32, u32)>> = vec![Vec::new(); ns];
    let mut slot_copies: Vec<(SlotId, u32, SlotId, u32, u32)> = Vec::new();
    let esc_ranges = if need_esc_ranges {
        compute_slot_esc_ranges(f, attrs, false, rpo_hint)
    } else {
        Vec::new()
    };
    for b in &f.blocks {
        for inst in &b.insts {
            match *inst {
                Inst::SlotLoad { ty, slot, off, .. } | Inst::SlotStore { ty, slot, off, .. } => {
                    slot_bounds[slot.index()].push((off, off.saturating_add(ty.bytes())));
                }
                Inst::SlotCopy { dst_slot, dst_off, src_slot, src_off, len } => {
                    slot_copies.push((dst_slot, dst_off, src_slot, src_off, len));
                }
                _ => {}
            }
        }
    }
    for bnds in &mut slot_bounds {
        bnds.sort_unstable();
        bnds.dedup();
    }
    slot_copies.sort_unstable();
    slot_copies.dedup();

    // Propagate field boundaries transitively across non-overlapping `SlotCopy` chains (including disjoint
    // sub-objects inside a monolithic `lift.rs` frame slot, e.g. `#9 closure_captures` `Option<ErasedData<[u8; 56]>>`
    // `[sp+0x78] -> [sp+0x39] -> [sp+0]`) in `O(log N + k)` per copy using sorted `slot_bounds` + strict size caps!
    const MAX_PROP_COPIES: usize = 256;
    const MAX_PROP_BOUNDS_PER_SLOT: usize = 512;
    if !slot_copies.is_empty() && slot_copies.len() <= MAX_PROP_COPIES {
        let mut pending: Vec<Vec<(u32, u32)>> = vec![Vec::new(); ns];
        for _ in 0..4 {
            let mut added = false;
            for &(ds, doff, ss, soff, len) in &slot_copies {
                let overlaps_self =
                    ds == ss && doff < soff.saturating_add(len) && soff < doff.saturating_add(len);
                if overlaps_self || len == 0 || len > MAX_SCALARIZE_COPY_BYTES {
                    continue;
                }
                let s_hi = soff.saturating_add(len);
                let d_hi = doff.saturating_add(len);
                if slot_bounds[ds.index()].len() < MAX_PROP_BOUNDS_PER_SLOT {
                    let sb = &slot_bounds[ss.index()];
                    let start = sb.partition_point(|&(lo, _)| lo < soff);
                    for &(lo, hi) in &sb[start..] {
                        if lo >= s_hi {
                            break;
                        }
                        if hi <= s_hi {
                            let bnd = (doff + (lo - soff), doff + (hi - soff));
                            if slot_bounds[ds.index()].binary_search(&bnd).is_err() {
                                pending[ds.index()].push(bnd);
                                added = true;
                            }
                        }
                    }
                }
                if slot_bounds[ss.index()].len() < MAX_PROP_BOUNDS_PER_SLOT {
                    let db = &slot_bounds[ds.index()];
                    let start = db.partition_point(|&(lo, _)| lo < doff);
                    for &(lo, hi) in &db[start..] {
                        if lo >= d_hi {
                            break;
                        }
                        if hi <= d_hi {
                            let bnd = (soff + (lo - doff), soff + (hi - doff));
                            if slot_bounds[ss.index()].binary_search(&bnd).is_err() {
                                pending[ss.index()].push(bnd);
                                added = true;
                            }
                        }
                    }
                }
            }
            if !added {
                break;
            }
            for (si, p) in pending.iter_mut().enumerate() {
                if !p.is_empty() {
                    let bnds = &mut slot_bounds[si];
                    let rem = MAX_PROP_BOUNDS_PER_SLOT.saturating_sub(bnds.len());
                    if rem > 0 {
                        p.sort_unstable();
                        p.dedup();
                        bnds.extend(p.iter().copied().take(rem));
                        bnds.sort_unstable();
                        bnds.dedup();
                    }
                    p.clear();
                }
            }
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
                    // For `33..=128 B` copies (`QueryResponse` 88B, `Canonical<QueryResponse>` 104B, `SmallVec` 72B/88B),
                    // ONLY scalarize when:
                    //   1. There is an actual scalar field access overlapping `src` or `dst`, AND
                    //   2. At least one side is UNESCAPED (`off + len <= min_non_memcpy_esc_off`) so `mem2reg`/forwarding
                    //      can actually promote or dissolve the scalarized fields!
                    // Shredding a `33..=128 B` copy between two escaped regions cannot be promoted by `mem2reg` —
                    // it only explodes a compact 6-insn NEON `ldp/stp q` `SlotCopy` into 22..28 scalar `[sp]` ops
                    // and destroys `mem_opt` copy elision (`#2363` §2)!
                    let has_scalar_access = len <= 32
                        || (len <= max_len
                            && (!overlaps_esc(
                                &esc_ranges[src_slot.index()],
                                src_off,
                                src_off.saturating_add(len),
                            ) || !overlaps_esc(
                                &esc_ranges[dst_slot.index()],
                                dst_off,
                                dst_off.saturating_add(len),
                            ))
                            && (slot_bounds[src_slot.index()]
                                .iter()
                                .any(|&(lo, hi)| lo < src_off.saturating_add(len) && src_off < hi)
                                || slot_bounds[dst_slot.index()]
                                    .iter()
                                    .any(|&(lo, hi)| lo < dst_off.saturating_add(len) && dst_off < hi)));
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
                                        || (!overlaps_esc(
                                            &esc_ranges[ss.index()],
                                            soff as u32,
                                            (soff as u32).saturating_add(len),
                                        ) && slot_bounds[ss.index()]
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
                                        || (!overlaps_esc(
                                            &esc_ranges[ds.index()],
                                            doff as u32,
                                            (doff as u32).saturating_add(len),
                                        ) && slot_bounds[ds.index()]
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
        // Delete now-unused `StackAddr`s from scalarized `SlotCopy`/`MemCpy`s BEFORE Phase 3/4 checks
        // `esc_ranges` (Step 1 only; if any dead pointer-temp `SlotStore` remains, the next `sroa` round's
        // `rewrite_stack_addr_derefs` runs Step 2!).
        let _ = dce_dead_pure_addr_ops(f, ptr_origin, false);
    }

    scalarized
}

/// Phase 3: Decomposes mixed-width `SlotLoad`/`SlotStore` accesses strictly below `min_esc_off` (e.g. `I64` over
/// `2×I32` for `Span`/`DefId`/`Option<u32>`, `I32` over `2×I16`/`I8`s, `I16` over `2×I8`) into shifted/OR'd sub-loads
/// and truncated sub-stores on a fine-grained non-overlapping sub-chunk partition so `split_aggregate_slots` +
/// `mem2reg` promote every sub-field directly into registers!
fn interval_component<T>(ivs: &[T], start: usize, lo_hi: impl Fn(&T) -> (u32, u32)) -> (u32, u32, usize) {
    let (comp_lo, mut comp_hi) = lo_hi(&ivs[start]);
    let mut j = start + 1;
    while j < ivs.len() {
        let (lo, hi) = lo_hi(&ivs[j]);
        if lo >= comp_hi { break; }
        comp_hi = comp_hi.max(hi);
        j += 1;
    }
    (comp_lo, comp_hi, j)
}

fn decompose_mixed_width_slots(f: &mut SsaFn, esc_ranges: &[Vec<(u32, u32)>]) -> usize {
    let ns = f.slots.len();
    // `(lo, hi, kind, ty)`: `0 = load`, `1 = store`, `2 = copy`.
    let mut accesses: Vec<Vec<(u32, u32, u8, Ty)>> = vec![Vec::new(); ns];

    for b in &f.blocks {
        for inst in &b.insts {
            match *inst {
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
    // Wave 102 (`#2402`/`#2404`): Whole-word-stored components (`Span`/`Ident`/`Option<u32>`, `sz in {2,4,8}`) where
    // EVERY store is full-width `full_ty` and narrow accesses are strictly read-only loads at any sub-offset:
    // keep the whole-word `SlotStore`/`SlotLoad` intact (1 register, 1 Phi, 0 re-pack `orr`s!) and rewrite ONLY the
    // narrow loads into `Trunc(SlotLoad(full_ty, comp_lo) >> ((off - comp_lo)*8))` so `mem2reg` promotes cleanly!
    let mut read_extract_map: FxMap<u32, Vec<(u32, u32, Ty)>> = FxMap::default();
    let mut rel_cuts: Vec<u32> = Vec::new();

    for si in 0..ns {
        if f.slots[si].dead || accesses[si].len() < 2 {
            continue;
        }
        let mut ivs = std::mem::take(&mut accesses[si]);
        ivs.sort_unstable_by_key(|&(lo, hi, kind, _)| (lo, hi, kind));

        let mut i = 0usize;
        while i < ivs.len() {
            let (comp_lo, comp_hi, j) = interval_component(&ivs, i, |&(lo, hi, _, _)| (lo, hi));
            let comp = &ivs[i..j];
            i = j;

            // Only decompose components disjoint from every escaped byte range, sized 2..=32 bytes
            // (Wave 122 #C: widened 16 -> 32 B for multi-word 24B/32B `Option`/`Result` non-escaping field splitting!),
            // with no `SlotCopy` and not already directly promotable by `split_aggregate_slots`.
            if overlaps_esc(&esc_ranges[si], comp_lo, comp_hi) {
                continue;
            }
            let sz = comp_hi.saturating_sub(comp_lo);
            if !(2..=32).contains(&sz) || comp.iter().any(|&(_, _, kind, _)| kind == 2) {
                continue;
            }
            let already_promotable = matches!(sz, 1 | 2 | 4 | 8 | 16)
                && comp.iter().all(|&(lo, hi, kind, _)| {
                    lo == comp_lo && (hi == comp_hi || (kind == 0 && sz <= 8 && hi < comp_hi))
                });
            if already_promotable {
                continue;
            }
            if matches!(sz, 2 | 4 | 8) {
                let full_ty = match sz {
                    2 => Ty::I16,
                    4 => Ty::I32,
                    8 => Ty::I64,
                    _ => unreachable!(),
                };
                let mut has_store = false;
                let mut has_narrow_load = false;
                let mut whole_store_only = true;
                for &(lo, hi, kind, ty) in comp {
                    if kind == 1 {
                        has_store = true;
                        if lo != comp_lo || hi != comp_hi || ty != full_ty {
                            whole_store_only = false;
                            break;
                        }
                    } else if lo == comp_lo && hi == comp_hi {
                        if ty != full_ty {
                            whole_store_only = false;
                            break;
                        }
                    } else if ty.is_scalar_gpr()
                        && ty != Ty::Ptr
                        && lo >= comp_lo
                        && hi <= comp_hi
                        && hi - lo == ty.bytes()
                    {
                        has_narrow_load = true;
                    } else {
                        whole_store_only = false;
                        break;
                    }
                }
                if whole_store_only && has_store && has_narrow_load {
                    read_extract_map.entry(si as u32).or_default().push((comp_lo, comp_hi, full_ty));
                    continue;
                }
            }

            rel_cuts.clear();
            for &(lo, hi, _, ty) in comp {
                rel_cuts.push(lo - comp_lo);
                rel_cuts.push(hi - comp_lo);
                // Ensure `Ty::V128` / `Ty::I128` (16 B) splits cleanly across its 8-byte lane midpoint (`lo + 8`) so
                // every sub-chunk lies strictly inside `[0..8)` or `[8..16)`!
                if matches!(ty, Ty::V128 | Ty::I128) && hi - lo == 16 {
                    rel_cuts.push((lo - comp_lo) + 8);
                }
            }
            let max_chunks = if sz <= 16 { 8 } else { 12 };
            let Some(rel_chunks) = plan_chunks(sz, &rel_cuts, max_chunks, false) else {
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
                    let wide128_ok = matches!(ty, Ty::V128 | Ty::I128)
                        && rhi - rlo == 16
                        && span <= 8
                        && rel_chunks[first..end].iter().all(|&(c, ct)| {
                            let rel = c - rlo;
                            rel + ct.bytes() <= 8 || rel >= 8
                        });
                    let scalar_ok = span <= 8
                        && matches!(ty, Ty::I16 | Ty::I32 | Ty::I64 | Ty::Ptr | Ty::F32 | Ty::F64)
                        && ty.bytes() == rhi - rlo;
                    if !scalar_ok && !wide128_ok {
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
            // where a heavily reused frame-slot word gets shredded into 3-4 sub-byte chunks across dozens of arms,
            // while allowing small `Result<[u8; 4..=16], TryFromSliceError>` slots (1-4 wide accesses, span <= 8) to
            // dissolve completely to registers and fold their constant `Ok` tag checks!
            if !has_wide
                || !all_ok
                || (max_span >= 5 && wide_accesses > 4)
                || (max_span >= 3 && wide_accesses > 12)
            {
                continue;
            }

            let abs_chunks: Vec<(u32, Ty)> = rel_chunks.into_iter().map(|(r, t)| (comp_lo + r, t)).collect();
            decomp_map.entry(si as u32).or_default().push((comp_lo, comp_hi, abs_chunks));
        }
    }

    if decomp_map.is_empty() && read_extract_map.is_empty() {
        return 0;
    }

    let find_read_extract = |slot: SlotId, off: u32, len: u32| -> Option<(u32, Ty)> {
        let comps = read_extract_map.get(&slot.0)?;
        let hi = off.saturating_add(len);
        for &(clo, chi, full_ty) in comps {
            if off >= clo && hi <= chi && len < full_ty.bytes() {
                return Some((clo, full_ty));
            }
        }
        None
    };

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
            Inst::SlotLoad { slot, .. } => {
                decomp_map.contains_key(&slot.0) || read_extract_map.contains_key(&slot.0)
            }
            Inst::SlotStore { slot, .. } => decomp_map.contains_key(&slot.0),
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
                    if let Some((comp_lo, full_ty)) = find_read_extract(slot, off, ty.bytes()) {
                        let wv = f.new_val(full_ty);
                        new_insts.push(Inst::SlotLoad { dst: wv, ty: full_ty, slot, off: comp_lo });
                        let shift_bits = (off - comp_lo) * 8;
                        let shifted = if shift_bits > 0 {
                            let sv = f.new_val(full_ty);
                            new_insts.push(Inst::IntBinImm {
                                dst: sv,
                                ty: full_ty,
                                op: IntBinOp::LShr,
                                lhs: wv,
                                imm: shift_bits as u64,
                            });
                            sv
                        } else {
                            wv
                        };
                        new_insts.push(Inst::Trunc { dst, dst_ty: ty, src_ty: full_ty, src: shifted });
                        rewrites += 1;
                        continue;
                    } else if let Some(sub_chunks) = find_sub_chunks(slot, off, ty.bytes()) {
                        if matches!(ty, Ty::V128 | Ty::I128) {
                            // Reassemble `Ty::V128` or `Ty::I128` from `[0..8)` and `[8..16)` scalar sub-chunks!
                            let mut lanes = [Val::INVALID; 2];
                            for lane in 0u32..2 {
                                let base_off = off + lane * 8;
                                let mut acc: Option<Val> = None;
                                for &(c_off, c_ty) in &sub_chunks {
                                    if c_off < base_off || c_off >= base_off + 8 {
                                        continue;
                                    }
                                    let sub_v = f.new_val(c_ty);
                                    new_insts.push(Inst::SlotLoad { dst: sub_v, ty: c_ty, slot, off: c_off });
                                    let ext_v = if c_ty == Ty::I64 {
                                        sub_v
                                    } else {
                                        let z = f.new_val(Ty::I64);
                                        new_insts.push(Inst::ZExt { dst: z, dst_ty: Ty::I64, src_ty: c_ty, src: sub_v });
                                        z
                                    };
                                    let shift_bits = (c_off - base_off) * 8;
                                    let part_v = if shift_bits > 0 {
                                        let sh = f.new_val(Ty::I64);
                                        new_insts.push(Inst::IntBinImm {
                                            dst: sh,
                                            ty: Ty::I64,
                                            op: IntBinOp::Shl,
                                            lhs: ext_v,
                                            imm: shift_bits as u64,
                                        });
                                        sh
                                    } else {
                                        ext_v
                                    };
                                    acc = Some(match acc {
                                        None => part_v,
                                        Some(prev) => {
                                            let or_v = f.new_val(Ty::I64);
                                            new_insts.push(Inst::IntBin {
                                                dst: or_v,
                                                ty: Ty::I64,
                                                op: IntBinOp::Or,
                                                lhs: prev,
                                                rhs: part_v,
                                            });
                                            or_v
                                        }
                                    });
                                }
                                lanes[lane as usize] = acc.unwrap();
                            }
                            if ty == Ty::V128 {
                                let zvec = f.new_val(Ty::V128);
                                let v_lo = f.new_val(Ty::V128);
                                new_insts.push(Inst::VecConst { dst: zvec, lo: 0, hi: 0 });
                                new_insts.push(Inst::VecInsert {
                                    dst: v_lo,
                                    elem: VecElem::I64,
                                    vec: zvec,
                                    val: lanes[0],
                                    lane: 0,
                                });
                                new_insts.push(Inst::VecInsert {
                                    dst,
                                    elem: VecElem::I64,
                                    vec: v_lo,
                                    val: lanes[1],
                                    lane: 1,
                                });
                            } else {
                                let lo128 = f.new_val(Ty::I128);
                                let hi128 = f.new_val(Ty::I128);
                                let hi_sh = f.new_val(Ty::I128);
                                new_insts.push(Inst::ZExt {
                                    dst: lo128,
                                    dst_ty: Ty::I128,
                                    src_ty: Ty::I64,
                                    src: lanes[0],
                                });
                                new_insts.push(Inst::ZExt {
                                    dst: hi128,
                                    dst_ty: Ty::I128,
                                    src_ty: Ty::I64,
                                    src: lanes[1],
                                });
                                new_insts.push(Inst::IntBinImm {
                                    dst: hi_sh,
                                    ty: Ty::I128,
                                    op: IntBinOp::Shl,
                                    lhs: hi128,
                                    imm: 64,
                                });
                                new_insts.push(Inst::IntBin {
                                    dst,
                                    ty: Ty::I128,
                                    op: IntBinOp::Or,
                                    lhs: lo128,
                                    rhs: hi_sh,
                                });
                            }
                            rewrites += 1;
                            continue;
                        }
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
                        if matches!(ty, Ty::V128 | Ty::I128) {
                            // Decompose `SlotStore(V128 | I128)` into `[0..8)` and `[8..16)` scalar sub-stores!
                            let lo64 = f.new_val(Ty::I64);
                            let hi64 = f.new_val(Ty::I64);
                            if ty == Ty::V128 {
                                new_insts.push(Inst::VecExtract {
                                    dst: lo64,
                                    dst_ty: Ty::I64,
                                    elem: VecElem::I64,
                                    vec: val,
                                    lane: 0,
                                });
                                new_insts.push(Inst::VecExtract {
                                    dst: hi64,
                                    dst_ty: Ty::I64,
                                    elem: VecElem::I64,
                                    vec: val,
                                    lane: 1,
                                });
                            } else {
                                let hi_sh = f.new_val(Ty::I128);
                                new_insts.push(Inst::Trunc {
                                    dst: lo64,
                                    dst_ty: Ty::I64,
                                    src_ty: Ty::I128,
                                    src: val,
                                });
                                new_insts.push(Inst::IntBinImm {
                                    dst: hi_sh,
                                    ty: Ty::I128,
                                    op: IntBinOp::LShr,
                                    lhs: val,
                                    imm: 64,
                                });
                                new_insts.push(Inst::Trunc {
                                    dst: hi64,
                                    dst_ty: Ty::I64,
                                    src_ty: Ty::I128,
                                    src: hi_sh,
                                });
                            }
                            for &(c_off, c_ty) in &sub_chunks {
                                let rel = c_off - off;
                                let (lane_v, lane_rel) = if rel < 8 { (lo64, rel) } else { (hi64, rel - 8) };
                                let shift_bits = lane_rel * 8;
                                let shifted = if shift_bits > 0 {
                                    let sh = f.new_val(Ty::I64);
                                    new_insts.push(Inst::IntBinImm {
                                        dst: sh,
                                        ty: Ty::I64,
                                        op: IntBinOp::LShr,
                                        lhs: lane_v,
                                        imm: shift_bits as u64,
                                    });
                                    sh
                                } else {
                                    lane_v
                                };
                                let part = if c_ty == Ty::I64 {
                                    shifted
                                } else {
                                    let t = f.new_val(c_ty);
                                    new_insts.push(Inst::Trunc { dst: t, dst_ty: c_ty, src_ty: Ty::I64, src: shifted });
                                    t
                                };
                                new_insts.push(Inst::SlotStore { ty: c_ty, slot, off: c_off, val: part });
                            }
                            rewrites += 1;
                            continue;
                        }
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

/// Phase 4: Computes exact escaped byte-interval sets per `StackSlot` (using `FnAttrs::arg_access_max_bytes`
/// and `MemCpy` extents), then splits every clean disjoint scalar field that does not overlap any escaped interval
/// into its own non-escaping scalar `StackSlot` ready for `mem2reg`!
fn split_aggregate_slots(f: &mut SsaFn, esc_ranges: &[Vec<(u32, u32)>]) -> usize {
    let ns = f.slots.len();
    let mut has_stack_addr = vec![false; ns];
    let mut slot_used = vec![false; ns];
    // `(lo, hi, kind)`: `0 = load`, `1 = store`, `2 = copy`.
    let mut accesses: Vec<Vec<(u32, u32, u8)>> = vec![Vec::new(); ns];

    for b in &f.blocks {
        for inst in &b.insts {
            match *inst {
                Inst::StackAddr { slot, .. } => {
                    let si = slot.index();
                    slot_used[si] = true;
                    has_stack_addr[si] = true;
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
        f.slots[si].escaped = has_stack_addr[si];
        if !slot_used[si] {
            f.slots[si].dead = true;
        }
    }

    // For each slot, partition into disjoint components and split every clean scalar component
    // `(sz in {1, 2, 4, 8, 16})` disjoint from every escaped interval into a fresh scalar `StackSlot`.
    let mut split_map: FxMap<(u32, u32), SlotId> = FxMap::default();
    let mut created = 0usize;

    for si in 0..ns {
        if f.slots[si].dead || accesses[si].is_empty() {
            continue;
        }
        let mut ivs = std::mem::take(&mut accesses[si]);
        ivs.sort_unstable();

        let mut i = 0usize;
        while i < ivs.len() {
            let (comp_lo, comp_hi, j) = interval_component(&ivs, i, |&(lo, hi, _)| (lo, hi));
            let comp = &ivs[i..j];
            i = j;

            // Only split components disjoint from every escaped byte interval!
            if overlaps_esc(&esc_ranges[si], comp_lo, comp_hi) {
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

/// Wave 125 (`#3560` #6/#8, `#3564` #2): Shadow-register promotion for hot scalar fields of **uncaptured**
/// escaped stack slots (`MetadataDecodeContext.opaque.current`, `Lexer` / `Vec` headers, `serde_json` parsers).
///
/// When an escaped slot `s` is never captured into memory on normal execution paths (only passed to `no_capture`
/// direct calls or synced via exact `MemCpy`/`Load`/`Store`/`SlotCopy`), any heavily-accessed uniform scalar field
/// `(s, off, ty)` overlapping `esc_ranges[s]` is redirected to a fresh non-escaping shadow slot `shadow` (which
/// `mem2reg` immediately promotes to pure GPRs + `Phi`s across all diamonds and LEB128/push loops!), emitting
/// minimal writebacks before and reloads after the few sync points that actually observe/mutate `[off, off + sz)`.
fn promote_uncaptured_escaped_fields(
    f: &mut SsaFn,
    attrs: &[FnAttrs],
    esc_ranges: &[Vec<(u32, u32)>],
    rpo_hint: Option<&[BlockId]>,
) -> usize {
    const MAX_SHADOW_FIELDS: usize = 4;
    const MAX_TOTAL_SYNC_OPS: u32 = 24;
    let ns = f.slots.len();
    let nb = f.blocks.len();
    if ns == 0 || nb == 0 || nb > 512 {
        return 0;
    }
    if !f.slots.iter().any(|s| !s.dead && s.escaped) {
        return 0;
    }

    // 1. Identify unwind-only landing-pad blocks (`lpad_reach`) and blocks reaching a normal `Ret`/`TailCall`
    //    (`reach_normal_exit`). Bail conservatively if any catching landing pad exists or any `lpad` block reaches
    //    a normal exit. Strictly diverging cold panic blocks (`!reach_normal_exit[bi] && !lpad_reach[bi]`, e.g.
    //    `panic_bounds_check`/`panic_fmt(&fmt_args)`) can NEVER return into normal execution, so they get full
    //    pre-call writebacks without poisoning capture bounds on hot normal-path fields!
    let mut lpad_reach = vec![false; nb];
    let mut wl: Vec<usize> = Vec::new();
    for blk in &f.blocks {
        for inst in &blk.insts {
            if let Inst::Call(ref ci) = *inst
                && let Some(lp) = ci.lpad
            {
                if ci.lpad_catch {
                    return 0;
                }
                let li = lp.index();
                if li < nb && !lpad_reach[li] {
                    lpad_reach[li] = true;
                    wl.push(li);
                }
            }
        }
    }
    while let Some(bi) = wl.pop() {
        if matches!(f.blocks[bi].term, Terminator::Ret(_) | Terminator::TailCall { .. }) {
            return 0;
        }
        f.blocks[bi].for_each_succ(|s| {
            let si = s.index();
            if si < nb && !lpad_reach[si] {
                lpad_reach[si] = true;
                wl.push(si);
            }
        });
    }

    let owned_rpo;
    let rpo: &[BlockId] = match rpo_hint {
        Some(r) if !r.is_empty() => r,
        _ => {
            owned_rpo = f.rpo();
            &owned_rpo
        }
    };
    let mut rpo_pos = vec![u32::MAX; nb];
    for (idx, &bb) in rpo.iter().enumerate() {
        rpo_pos[bb.index()] = idx as u32;
    }
    // Lightweight predecessor lists (for `reach_normal_exit` backward BFS) + unique pred + loop-block detector.
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); nb];
    let mut pred_cnt = vec![0u32; nb];
    let mut sole_pred = vec![BlockId(u32::MAX); nb];
    let mut in_loop = vec![false; nb];
    let mut reach_normal_exit = vec![false; nb];
    let mut rwl: Vec<usize> = Vec::new();
    for &bb in rpo {
        let bi = bb.index();
        let bp = rpo_pos[bi];
        if !lpad_reach[bi] && matches!(f.blocks[bi].term, Terminator::Ret(_) | Terminator::TailCall { .. }) {
            reach_normal_exit[bi] = true;
            rwl.push(bi);
        }
        f.blocks[bi].for_each_succ(|s| {
            let si = s.index();
            if si < nb {
                preds[si].push(bi);
                pred_cnt[si] = pred_cnt[si].saturating_add(1);
                sole_pred[si] = bb;
                if rpo_pos[si] <= bp {
                    in_loop[bi] = true;
                    in_loop[si] = true;
                }
            }
        });
    }
    while let Some(bi) = rwl.pop() {
        for &p in &preds[bi] {
            if !lpad_reach[p] && !reach_normal_exit[p] {
                reach_normal_exit[p] = true;
                rwl.push(p);
            }
        }
    }

    // 2. Single RPO pass tracking exact `(slot, orig_off, cur_off)` origins of `StackAddr`-derived values +
    //    byte-offset `slot_min_cap[si]` on `reach_normal_exit` paths (so a captured object at a higher offset in a
    //    monolithic `lift.rs` frame slot never poisons uncaptured hot fields below it, and cold diverging panic
    //    blocks never poison hot normal paths!), plus `slot_used_in_lpad` on unwind-only landing-pad blocks.
    let nv = f.val_ty.len();
    let mut const_val: Vec<Option<i64>> = vec![None; nv];
    let mut ptr_origin: Vec<Option<(SlotId, i64, i64)>> = vec![None; nv];
    let mut slot_min_cap: Vec<u32> = f
        .slots
        .iter()
        .map(|s| if s.dead || !s.escaped { 0 } else { u32::MAX })
        .collect();
    let mut slot_used_in_lpad = vec![false; ns];
    let mark_cap = |smc: &mut [u32], s: SlotId, orig_off: i64| {
        let co = if orig_off < 0 { 0 } else { (orig_off as u64).min(u32::MAX as u64) as u32 };
        if co < smc[s.index()] {
            smc[s.index()] = co;
        }
    };

    for &bb in rpo {
        let bi = bb.index();
        let is_lp = lpad_reach[bi];
        let normal = reach_normal_exit[bi];
        for inst in &f.blocks[bi].insts {
            if is_lp {
                match *inst {
                    Inst::StackAddr { slot, .. } | Inst::SlotLoad { slot, .. } | Inst::SlotStore { slot, .. } => {
                        slot_used_in_lpad[slot.index()] = true;
                    }
                    Inst::SlotCopy { dst_slot, src_slot, .. } => {
                        slot_used_in_lpad[dst_slot.index()] = true;
                        slot_used_in_lpad[src_slot.index()] = true;
                    }
                    _ => {}
                }
                continue;
            }
            match *inst {
                Inst::Const { dst, val, .. } => {
                    const_val[dst.index()] = Some(val as i64);
                }
                Inst::StackAddr { dst, slot, off } => {
                    ptr_origin[dst.index()] = Some((slot, off as i64, off as i64));
                }
                Inst::Copy { dst, src, .. } => {
                    const_val[dst.index()] = const_val[src.index()];
                    ptr_origin[dst.index()] = ptr_origin[src.index()];
                }
                Inst::Bitcast { dst, dst_ty, src }
                    if matches!(dst_ty, Ty::Ptr | Ty::I64)
                        && matches!(f.val_ty[src.index()], Ty::Ptr | Ty::I64) =>
                {
                    const_val[dst.index()] = const_val[src.index()];
                    ptr_origin[dst.index()] = ptr_origin[src.index()];
                }
                Inst::IntBinImm { dst, ty, op: IntBinOp::Add, lhs, imm } if matches!(ty, Ty::Ptr | Ty::I64) => {
                    if let Some((s, orig, off)) = ptr_origin[lhs.index()] {
                        if let Some(no) = off.checked_add(imm as i64) {
                            ptr_origin[dst.index()] = Some((s, orig.min(no), no));
                        } else if normal {
                            slot_min_cap[s.index()] = 0;
                        }
                    }
                }
                Inst::IntBinImm { dst, ty, op: IntBinOp::Sub, lhs, imm } if matches!(ty, Ty::Ptr | Ty::I64) => {
                    if let Some((s, orig, off)) = ptr_origin[lhs.index()] {
                        if let Some(no) = off.checked_sub(imm as i64) {
                            ptr_origin[dst.index()] = Some((s, orig.min(no), no));
                        } else if normal {
                            slot_min_cap[s.index()] = 0;
                        }
                    }
                }
                Inst::IntBin { dst, ty, op: IntBinOp::Add, lhs, rhs } if matches!(ty, Ty::Ptr | Ty::I64) => {
                    if let (Some((s, orig, off)), Some(k)) = (ptr_origin[lhs.index()], const_val[rhs.index()]) {
                        if let Some(no) = off.checked_add(k) {
                            ptr_origin[dst.index()] = Some((s, orig.min(no), no));
                        } else if normal {
                            slot_min_cap[s.index()] = 0;
                        }
                    } else if let (Some(k), Some((s, orig, off))) = (const_val[lhs.index()], ptr_origin[rhs.index()]) {
                        if let Some(no) = off.checked_add(k) {
                            ptr_origin[dst.index()] = Some((s, orig.min(no), no));
                        } else if normal {
                            slot_min_cap[s.index()] = 0;
                        }
                    } else if normal {
                        if let Some((s, _, _)) = ptr_origin[lhs.index()] {
                            slot_min_cap[s.index()] = 0;
                        }
                        if let Some((s, _, _)) = ptr_origin[rhs.index()] {
                            slot_min_cap[s.index()] = 0;
                        }
                    }
                }
                Inst::PtrIdx { dst, base, idx, scale } => {
                    if normal
                        && let Some((s, _, _)) = ptr_origin[idx.index()]
                    {
                        slot_min_cap[s.index()] = 0;
                    }
                    if let Some((s, orig, off)) = ptr_origin[base.index()] {
                        if let Some(iv) = const_val[idx.index()]
                            && scale <= 4
                            && let Some(delta) = iv.checked_shl(scale as u32)
                            && let Some(no) = off.checked_add(delta)
                        {
                            ptr_origin[dst.index()] = Some((s, orig.min(no), no));
                        } else if normal {
                            slot_min_cap[s.index()] = 0;
                        }
                    }
                }
                _ => {}
            }
        }
    }

    // Wave 127 (`#3636`): Also mark `slot_used_in_lpad[s]` whenever an unwind landing-pad block uses a
    // `ptr_origin`-tracked pointer hoisted into a dominating normal block by GVN (e.g. `v95 = StackAddr(s, 0)`
    // defined in a normal block and passed to `drop_in_place(v95)` inside an `lpad` block with no local `StackAddr`!).
    for &bb in rpo {
        let bi = bb.index();
        if !lpad_reach[bi] {
            continue;
        }
        let blk = &f.blocks[bi];
        for phi in &blk.phis {
            for &(_, v) in &phi.args {
                if let Some((s, _, _)) = ptr_origin[v.index()] {
                    slot_used_in_lpad[s.index()] = true;
                }
            }
        }
        for inst in &blk.insts {
            inst.for_each_use(|v| {
                if let Some((s, _, _)) = ptr_origin[v.index()] {
                    slot_used_in_lpad[s.index()] = true;
                }
            });
        }
        blk.term.for_each_use(|v| {
            if let Some((s, _, _)) = ptr_origin[v.index()] {
                slot_used_in_lpad[s.index()] = true;
            }
        });
    }

    // Verify capture bounds on `reach_normal_exit` paths (strictly diverging panic blocks `!reach_normal_exit`
    // can never return to normal paths and receive full pre-call writebacks in Step 5!).
    for &bb in rpo {
        let bi = bb.index();
        if lpad_reach[bi] || !reach_normal_exit[bi] {
            continue;
        }
        let blk = &f.blocks[bi];
        for phi in &blk.phis {
            for &(_, v) in &phi.args {
                if let Some((s, orig, _)) = ptr_origin[v.index()] {
                    mark_cap(&mut slot_min_cap, s, orig);
                }
            }
        }
        blk.term.for_each_use(|v| {
            if let Some((s, orig, _)) = ptr_origin[v.index()] {
                mark_cap(&mut slot_min_cap, s, orig);
            }
        });
        for inst in &blk.insts {
            match *inst {
                Inst::StackAddr { .. }
                | Inst::SlotLoad { .. }
                | Inst::SlotCopy { .. }
                | Inst::Copy { .. }
                | Inst::Bitcast { .. }
                | Inst::IntBinImm { op: IntBinOp::Add | IntBinOp::Sub, .. }
                | Inst::IntBin { op: IntBinOp::Add, .. }
                | Inst::PtrIdx { .. }
                | Inst::ICmp { .. }
                | Inst::ICmpImm { .. } => {}
                Inst::SlotStore { val, .. } => {
                    if let Some((s, orig, _)) = ptr_origin[val.index()] {
                        mark_cap(&mut slot_min_cap, s, orig);
                    }
                }
                Inst::Load { .. } | Inst::VecLoad { .. } | Inst::MemCpy { .. } => {}
                Inst::Store { val, .. } | Inst::VecStore { val, .. } => {
                    if let Some((s, orig, _)) = ptr_origin[val.index()] {
                        mark_cap(&mut slot_min_cap, s, orig);
                    }
                }
                Inst::Call(ref ci) => match ci.target {
                    CallTarget::Direct(cid) if (cid as usize) < attrs.len() => {
                        let ca = attrs[cid as usize];
                        let lpad_cont_ok = ci.lpad.is_none()
                            || matches!(
                                blk.term,
                                Terminator::Jump(cont)
                                    if cont.index() != 0
                                        && cont.index() < nb
                                        && pred_cnt[cont.index()] == 1
                                        && !lpad_reach[cont.index()]
                                        && cont != bb
                            );
                        for &(reg, _, v) in &ci.args {
                            if let Some((s, orig, _)) = ptr_origin[v.index()] {
                                let ok_nc = matches!(reg, AbiReg::Gpr(r) if r <= 8 && ca.arg_no_capture(r));
                                let needs_rl_maybe = !ca.is_readonly()
                                    && !ca.is_nomem()
                                    && !matches!(reg, AbiReg::Gpr(r) if ca.arg_readonly(r));
                                if !ok_nc || (needs_rl_maybe && !lpad_cont_ok) {
                                    mark_cap(&mut slot_min_cap, s, orig);
                                }
                            }
                        }
                    }
                    _ => {
                        if let CallTarget::Indirect(fp) = ci.target
                            && let Some((s, orig, _)) = ptr_origin[fp.index()]
                        {
                            mark_cap(&mut slot_min_cap, s, orig);
                        }
                        for &(_, _, v) in &ci.args {
                            if let Some((s, orig, _)) = ptr_origin[v.index()] {
                                mark_cap(&mut slot_min_cap, s, orig);
                            }
                        }
                    }
                },
                _ => {
                    inst.for_each_use(|v| {
                        if let Some((s, orig, _)) = ptr_origin[v.index()] {
                            mark_cap(&mut slot_min_cap, s, orig);
                        }
                    });
                }
            }
        }
    }

    if slot_min_cap.iter().all(|&c| c == 0) {
        return 0;
    }

    // 3. Collect uniform-width scalar `(slot, off, ty)` field accesses on uncaptured subranges of escaped slots
    //    (allowing mixed `Ty::Ptr` / `Ty::I64` on the same 8-byte pointer field since `mem2reg` bridges them!).
    let mut slot_accs: Vec<Vec<(u32, u32, Ty, bool)>> = vec![Vec::new(); ns]; // (off, hi, ty, is_store)
    for blk in &f.blocks {
        for inst in &blk.insts {
            match *inst {
                Inst::SlotLoad { ty, slot, off, .. } if slot_min_cap[slot.index()] > 0 => {
                    slot_accs[slot.index()].push((off, off.saturating_add(ty.bytes()), ty, false));
                }
                Inst::SlotStore { ty, slot, off, .. } if slot_min_cap[slot.index()] > 0 => {
                    slot_accs[slot.index()].push((off, off.saturating_add(ty.bytes()), ty, true));
                }
                _ => {}
            }
        }
    }

    #[derive(Clone, Copy)]
    struct FieldCand {
        slot: SlotId,
        off: u32,
        ty: Ty,
        loads: u32,
        stores: u32,
        non_sync: u32,
        hot_sync_wb: u32,
        hot_sync_rl: u32,
        total_sync: u32,
        in_loop_non_sync: bool,
        bad_lpad_reload: bool,
        shadow: SlotId,
    }

    // Helper: returns `(needs_writeback_before, needs_reload_after)` for instruction `inst` w.r.t. `(slot, off, sz)`.
    // On strictly diverging blocks (`!normal_block`), EVERY `Call` writes back (so `panic_fmt`/unwind pads see live
    // values), and only non-`lpad` mutating calls reload!
    let sync_kind = |inst: &Inst, slot: SlotId, off: u32, sz: u32, normal_block: bool| -> (bool, bool) {
        let lo = off as u64;
        let hi = lo.saturating_add(sz as u64);
        match *inst {
            Inst::Call(ref ci) => {
                if !normal_block {
                    let rl = ci.lpad.is_none()
                        && !matches!(
                            ci.target,
                            CallTarget::Direct(cid)
                                if attrs.get(cid as usize).is_some_and(|ca| ca.is_readonly() || ca.is_nomem())
                        );
                    return (true, rl);
                }
                let mut wb = ci.lpad.is_some() && slot_used_in_lpad[slot.index()];
                let mut rl = false;
                if let CallTarget::Direct(cid) = ci.target
                    && let Some(&ca) = attrs.get(cid as usize)
                {
                    for &(reg, _, v) in &ci.args {
                        if let Some((s, _, aoff)) = ptr_origin[v.index()]
                            && s == slot
                            && let AbiReg::Gpr(r) = reg
                        {
                            if !ca.is_nomem() {
                                let disjoint = ca.arg_access_max_bytes(r).is_some_and(|m| {
                                    aoff >= 0
                                        && ((aoff as u64).saturating_add(m as u64) <= lo || (aoff as u64) >= hi)
                                });
                                if !disjoint {
                                    wb = true;
                                }
                            }
                            if !ca.is_readonly() && !ca.is_nomem() && !ca.arg_readonly(r) {
                                let disjoint = ca.arg_write_max_bytes(r).is_some_and(|m| {
                                    aoff >= 0
                                        && ((aoff as u64).saturating_add(m as u64) <= lo || (aoff as u64) >= hi)
                                });
                                if !disjoint {
                                    rl = true;
                                }
                            }
                        }
                    }
                }
                (wb, rl)
            }
            Inst::SlotCopy { dst_slot, dst_off, src_slot, src_off, len } => {
                let wb = src_slot == slot
                    && (src_off as u64) < hi
                    && lo < (src_off as u64).saturating_add(len as u64);
                let rl = dst_slot == slot
                    && (dst_off as u64) < hi
                    && lo < (dst_off as u64).saturating_add(len as u64);
                (wb, rl)
            }
            Inst::MemCpy { dst, src, len } => {
                let wb = ptr_origin[src.index()].is_some_and(|(s, _, soff)| {
                    s == slot
                        && (soff < 0
                            || ((soff as u64) < hi && lo < (soff as u64).saturating_add(len as u64)))
                });
                let rl = ptr_origin[dst.index()].is_some_and(|(s, _, doff)| {
                    s == slot
                        && (doff < 0
                            || ((doff as u64) < hi && lo < (doff as u64).saturating_add(len as u64)))
                });
                (wb, rl)
            }
            Inst::Load { ty, ptr, off: ioff, .. } => {
                let wb = ptr_origin[ptr.index()].is_some_and(|(s, _, boff)| {
                    if s != slot {
                        return false;
                    }
                    match boff.checked_add(ioff as i64) {
                        Some(t) if t >= 0 => (t as u64) < hi && lo < (t as u64).saturating_add(ty.bytes() as u64),
                        _ => true,
                    }
                });
                (wb, false)
            }
            Inst::VecLoad { ptr, off: ioff, .. } => {
                let wb = ptr_origin[ptr.index()].is_some_and(|(s, _, boff)| {
                    if s != slot {
                        return false;
                    }
                    match boff.checked_add(ioff as i64) {
                        Some(t) if t >= 0 => (t as u64) < hi && lo < (t as u64).saturating_add(16),
                        _ => true,
                    }
                });
                (wb, false)
            }
            Inst::Store { ty, ptr, off: ioff, .. } => {
                let rl = ptr_origin[ptr.index()].is_some_and(|(s, _, boff)| {
                    if s != slot {
                        return false;
                    }
                    match boff.checked_add(ioff as i64) {
                        Some(t) if t >= 0 => (t as u64) < hi && lo < (t as u64).saturating_add(ty.bytes() as u64),
                        _ => true,
                    }
                });
                (false, rl)
            }
            Inst::VecStore { ptr, off: ioff, .. } => {
                let rl = ptr_origin[ptr.index()].is_some_and(|(s, _, boff)| {
                    if s != slot {
                        return false;
                    }
                    match boff.checked_add(ioff as i64) {
                        Some(t) if t >= 0 => (t as u64) < hi && lo < (t as u64).saturating_add(16),
                        _ => true,
                    }
                });
                (false, rl)
            }
            _ => (false, false),
        }
    };

    let mut cands: Vec<FieldCand> = Vec::new();
    for si in 0..ns {
        let min_cap = slot_min_cap[si];
        if min_cap == 0 || slot_accs[si].len() < 3 {
            continue;
        }
        let ivs = &mut slot_accs[si];
        ivs.sort_unstable_by_key(|&(lo, hi, _, _)| (lo, hi));
        let mut i = 0usize;
        while i < ivs.len() {
            let (comp_lo, comp_hi, j) = interval_component(ivs, i, |&(lo, hi, _, _)| (lo, hi));
            let comp = &ivs[i..j];
            i = j;

            // Field must sit strictly below `slot_min_cap[si]` (uncaptured subrange)!
            if comp_hi > min_cap {
                continue;
            }
            let sz = comp_hi.saturating_sub(comp_lo);
            let first_ty = comp[0].2;
            if !matches!(sz, 1 | 2 | 4 | 8)
                || !matches!(first_ty, Ty::I8 | Ty::I16 | Ty::I32 | Ty::I64 | Ty::Ptr | Ty::F32 | Ty::F64)
            {
                continue;
            }
            // Must overlap `esc_ranges[si]` (non-overlapping fields were already split by Phase 4!).
            if !overlaps_esc(&esc_ranges[si], comp_lo, comp_hi) {
                continue;
            }
            let compat_ty = |t: Ty| {
                t == first_ty || (matches!(first_ty, Ty::Ptr | Ty::I64) && matches!(t, Ty::Ptr | Ty::I64))
            };
            if !comp.iter().all(|&(lo, hi, t, _)| lo == comp_lo && hi == comp_hi && compat_ty(t)) {
                continue;
            }
            // Prefer `Ty::Ptr` when mixed `Ptr`/`I64` (matches `mem2reg::prefer`!).
            let ty = if comp.iter().any(|&(_, _, t, _)| t == Ty::Ptr) { Ty::Ptr } else { first_ty };
            let mut loads = 0u32;
            let mut stores = 0u32;
            for &(_, _, _, is_st) in comp {
                if is_st {
                    stores += 1;
                } else {
                    loads += 1;
                }
            }
            if loads == 0 || stores == 0 || loads + stores < 3 {
                continue;
            }
            cands.push(FieldCand {
                slot: SlotId(si as u32),
                off: comp_lo,
                ty,
                loads: 0,
                stores: 0,
                non_sync: 0,
                hot_sync_wb: 0,
                hot_sync_rl: 0,
                total_sync: 0,
                in_loop_non_sync: false,
                bad_lpad_reload: false,
                shadow: SlotId(u32::MAX),
            });
        }
    }
    if cands.is_empty() {
        return 0;
    }

    // 4. Measure exact normal-path accesses, sync-boundary ops (for guaranteed 1-round termination!), and hot/total sync counts.
    for &bb in rpo {
        let bi = bb.index();
        if lpad_reach[bi] {
            continue;
        }
        let normal = reach_normal_exit[bi];
        let is_hot = normal && !f.blocks[bi].is_cold;
        let insts = &f.blocks[bi].insts;
        let is_entry = bb == BlockId::ENTRY;
        let blk_loop = in_loop[bi];
        let lpad_cont_ok = matches!(
            f.blocks[bi].term,
            Terminator::Jump(cont)
                if cont.index() != 0
                    && cont.index() < nb
                    && pred_cnt[cont.index()] == 1
                    && !lpad_reach[cont.index()]
                    && cont != bb
        );
        for c in &mut cands {
            let sz = c.ty.bytes();
            for (ii, inst) in insts.iter().enumerate() {
                match *inst {
                    Inst::SlotLoad { slot, off, .. } if normal && slot == c.slot && off == c.off => {
                        c.loads += 1;
                        // Check if this load is a sync-boundary reload (immediately after a reload-sync or ENTRY params).
                        let mut k = ii;
                        while k > 0 && matches!(insts[k - 1], Inst::SlotLoad { slot: s2, .. } if s2 == c.slot) {
                            k -= 1;
                        }
                        let is_sync_rl = if k > 0 {
                            sync_kind(&insts[k - 1], c.slot, c.off, sz, true).1
                                || (is_entry && insts[..k].iter().all(|x| matches!(x, Inst::Param { .. })))
                        } else if is_entry {
                            true
                        } else if pred_cnt[bi] == 1 {
                            let pbi = sole_pred[bi].index();
                            let p_norm = reach_normal_exit[pbi];
                            f.blocks[pbi].insts.last().is_some_and(|li| {
                                matches!(li, Inst::Call(ci) if ci.lpad.is_some())
                                    && sync_kind(li, c.slot, c.off, sz, p_norm).1
                            })
                        } else {
                            false
                        };
                        if !is_sync_rl {
                            c.non_sync += 1;
                            if blk_loop {
                                c.in_loop_non_sync = true;
                            }
                        }
                    }
                    Inst::SlotStore { slot, off, .. } if normal && slot == c.slot && off == c.off => {
                        c.stores += 1;
                        // Check if this store is a sync-boundary writeback (immediately before a writeback-sync).
                        let mut k = ii + 1;
                        while k < insts.len() && matches!(insts[k], Inst::SlotStore { slot: s2, .. } if s2 == c.slot) {
                            k += 1;
                        }
                        let is_sync_wb = k < insts.len() && sync_kind(&insts[k], c.slot, c.off, sz, true).0;
                        if !is_sync_wb {
                            c.non_sync += 1;
                            if blk_loop {
                                c.in_loop_non_sync = true;
                            }
                        }
                    }
                    Inst::SlotLoad { .. } | Inst::SlotStore { .. } => {}
                    _ => {
                        let (wb, rl) = sync_kind(inst, c.slot, c.off, sz, normal);
                        if wb {
                            c.total_sync += 1;
                            if is_hot {
                                c.hot_sync_wb += 1;
                            }
                        }
                        if rl {
                            // Wave 127 (`#3636`): An unwinding `Call` (`lpad.is_some()`) that requires a post-call
                            // reload can ONLY defer that reload into `cont` when `pred_cnt[cont] == 1`! Prepending a
                            // reload into a multi-pred merge block would clobber the shadow slot with stale/uninit
                            // stack memory along any predecessor edge that did NOT write back before the call!
                            if matches!(inst, Inst::Call(ci) if ci.lpad.is_some()) && !lpad_cont_ok {
                                c.bad_lpad_reload = true;
                            }
                            c.total_sync += 1;
                            if is_hot {
                                c.hot_sync_rl += 1;
                            }
                        }
                    }
                }
            }
        }
    }

    cands.retain(|c| {
        !c.bad_lpad_reload
            && c.non_sync >= 2
            && c.loads >= 1
            && c.stores >= 1
            && c.total_sync <= MAX_TOTAL_SYNC_OPS
            && (c.in_loop_non_sync || c.total_sync <= (c.loads + c.stores).saturating_mul(2))
            && (c.loads + c.stores >= c.hot_sync_wb + c.hot_sync_rl + 3
                || (c.in_loop_non_sync && c.hot_sync_wb + c.hot_sync_rl <= 4))
    });
    if cands.is_empty() {
        return 0;
    }

    cands.sort_unstable_by(|a, b| {
        let sa = (a.loads + a.stores) as i64 - (a.hot_sync_wb + a.hot_sync_rl) as i64
            + if a.in_loop_non_sync { 8 } else { 0 };
        let sb = (b.loads + b.stores) as i64 - (b.hot_sync_wb + b.hot_sync_rl) as i64
            + if b.in_loop_non_sync { 8 } else { 0 };
        sb.cmp(&sa).then_with(|| a.slot.0.cmp(&b.slot.0)).then_with(|| a.off.cmp(&b.off))
    });
    cands.truncate(MAX_SHADOW_FIELDS);

    // 5. Allocate non-escaping shadow scalar slots and rewrite normal-path + diverging-block accesses & syncs.
    for c in &mut cands {
        let sz = c.ty.bytes();
        c.shadow = f.new_slot(sz, sz, u32::MAX);
    }

    // Initialize every shadow slot from `(s, off)` right after leading `Inst::Param`s in `BlockId::ENTRY`.
    {
        let entry = &mut f.blocks[BlockId::ENTRY.index()].insts;
        let param_end = entry.iter().take_while(|i| matches!(i, Inst::Param { .. })).count();
        let mut init_insts = Vec::with_capacity(cands.len() * 2);
        for c in &cands {
            let init_v = f.new_val(c.ty);
            init_insts.push(Inst::SlotLoad { dst: init_v, ty: c.ty, slot: c.slot, off: c.off });
            init_insts.push(Inst::SlotStore { ty: c.ty, slot: c.shadow, off: 0, val: init_v });
        }
        let tail = f.blocks[BlockId::ENTRY.index()].insts.split_off(param_end);
        f.blocks[BlockId::ENTRY.index()].insts.extend(init_insts);
        f.blocks[BlockId::ENTRY.index()].insts.extend(tail);
    }

    // Rewrite every non-`lpad_reach` block in one clean pass. For unwinding `Call`s (`lpad.is_some()`),
    // `SsaFn::verify` requires the `Call` to remain the final instruction of its block, so post-call reloads are
    // deferred into `deferred_reloads[cont_bb]` and prepended to the single-pred normal continuation block!
    let mut deferred_reloads: Vec<Vec<usize>> = vec![Vec::new(); nb];
    for bi in 0..nb {
        if lpad_reach[bi] || rpo_pos[bi] == u32::MAX {
            continue;
        }
        let normal = reach_normal_exit[bi];
        let is_entry = bi == BlockId::ENTRY.index();
        let skip_init = if is_entry {
            let p = f.blocks[bi].insts.iter().take_while(|i| matches!(i, Inst::Param { .. })).count();
            p + cands.len() * 2
        } else {
            0
        };
        let cont_bb_opt = match f.blocks[bi].term {
            Terminator::Jump(cont) if cont.index() < nb => Some(cont.index()),
            _ => None,
        };
        let old = std::mem::take(&mut f.blocks[bi].insts);
        let mut out = Vec::with_capacity(old.len() + 8);
        for (idx, inst) in old.into_iter().enumerate() {
            if idx < skip_init {
                out.push(inst);
                continue;
            }
            match inst {
                Inst::SlotLoad { dst, ty, slot, off } => {
                    if let Some(c) = cands.iter().find(|c| c.slot == slot && c.off == off) {
                        out.push(Inst::SlotLoad { dst, ty, slot: c.shadow, off: 0 });
                    } else {
                        out.push(Inst::SlotLoad { dst, ty, slot, off });
                    }
                }
                Inst::SlotStore { ty, slot, off, val } => {
                    if let Some(c) = cands.iter().find(|c| c.slot == slot && c.off == off) {
                        out.push(Inst::SlotStore { ty, slot: c.shadow, off: 0, val });
                    } else {
                        out.push(Inst::SlotStore { ty, slot, off, val });
                    }
                }
                other => {
                    let is_lpad_call = matches!(other, Inst::Call(ref ci) if ci.lpad.is_some());
                    let mut reloads: [bool; MAX_SHADOW_FIELDS] = [false; MAX_SHADOW_FIELDS];
                    let mut any_rl = false;
                    for (ci, c) in cands.iter().enumerate() {
                        let (wb, rl) = sync_kind(&other, c.slot, c.off, c.ty.bytes(), normal);
                        if wb {
                            let wb_v = f.new_val(c.ty);
                            out.push(Inst::SlotLoad { dst: wb_v, ty: c.ty, slot: c.shadow, off: 0 });
                            out.push(Inst::SlotStore { ty: c.ty, slot: c.slot, off: c.off, val: wb_v });
                        }
                        if rl {
                            reloads[ci] = true;
                            any_rl = true;
                        }
                    }
                    out.push(other);
                    if any_rl {
                        if is_lpad_call
                            && let Some(cbi) = cont_bb_opt
                        {
                            debug_assert_eq!(
                                pred_cnt[cbi], 1,
                                "deferred reload after lpad call must target single-pred continuation block"
                            );
                            for (ci, &r) in reloads.iter().enumerate().take(cands.len()) {
                                if r {
                                    deferred_reloads[cbi].push(ci);
                                }
                            }
                        } else if !is_lpad_call {
                            for (ci, c) in cands.iter().enumerate() {
                                if reloads[ci] {
                                    let rl_v = f.new_val(c.ty);
                                    out.push(Inst::SlotLoad { dst: rl_v, ty: c.ty, slot: c.slot, off: c.off });
                                    out.push(Inst::SlotStore { ty: c.ty, slot: c.shadow, off: 0, val: rl_v });
                                }
                            }
                        }
                    }
                }
            }
        }
        f.blocks[bi].insts = out;
    }
    for (bi, rls) in deferred_reloads.into_iter().enumerate() {
        if rls.is_empty() {
            continue;
        }
        let mut pre = Vec::with_capacity(rls.len() * 2 + f.blocks[bi].insts.len());
        for ci in rls {
            let c = cands[ci];
            let rl_v = f.new_val(c.ty);
            pre.push(Inst::SlotLoad { dst: rl_v, ty: c.ty, slot: c.slot, off: c.off });
            pre.push(Inst::SlotStore { ty: c.ty, slot: c.shadow, off: 0, val: rl_v });
        }
        pre.append(&mut f.blocks[bi].insts);
        f.blocks[bi].insts = pre;
    }

    cands.len()
}
#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(target_arch = "aarch64")]
    fn jit_load_natives(fns: Vec<(&str, concorde_codegen::ir::NativeFn)>) -> concorde_codegen::jit::JitImage {
        use concorde_codegen::{ir::{Caps, ModuleBuf}, jit::{JitConfig, JitImage}};
        let ctx = concorde_gpu::MetalContext::host_only();
        let n = fns.len();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 8, funcs: n.max(1), blocks: n.max(1) }).unwrap();
        m.n_funcs = n;
        for (i, (name, nf)) in fns.into_iter().enumerate() {
            m.names.push(name.into());
            m.exports.push((name.into(), i as u32));
            m.native_fns.push(Some(nf));
        }
        JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).expect("JIT load")
    }
    use crate::ir::CallInfo;
    fn new_blocks<const N: usize>(f: &mut SsaFn) -> [BlockId; N] { core::array::from_fn(|_| f.new_block()) }
    fn new_vals<const N: usize>(f: &mut SsaFn, ty: Ty) -> [Val; N] { core::array::from_fn(|_| f.new_val(ty)) }
    fn mk_call(target: CallTarget, args: Vec<(AbiReg, Ty, Val)>, rets: Vec<(AbiReg, Ty, Val)>) -> Inst {
        Inst::Call(Box::new(CallInfo { target, args, rets, lpad: None, lpad_catch: false }))
    }
    fn mk_call_lp(target: CallTarget, args: Vec<(AbiReg, Ty, Val)>, rets: Vec<(AbiReg, Ty, Val)>, lpad: BlockId, lpad_catch: bool) -> Inst {
        Inst::Call(Box::new(CallInfo { target, args, rets, lpad: Some(lpad), lpad_catch }))
    }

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
        let (slot_tmp, slot_name, slot_pred) = (f.new_slot(8, 8, 0), f.new_slot(8, 8, 16), f.new_slot(8, 8, 32));
        let slot_env = f.new_slot(8, 8, 48);
        let (p_tmp, v_tmp) = (f.new_val(Ty::Ptr), f.new_val(Ty::I64));
        let [p_name, p_pred, p_env] = new_vals(&mut f, Ty::Ptr);
        let [call_ret, out] = new_vals(&mut f, Ty::I64);
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: x0, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::SlotStore { ty: Ty::I64, slot: slot_tmp, off: 0, val: x0 },
            Inst::StackAddr { dst: p_tmp, slot: slot_tmp, off: 0 },
            Inst::Load { dst: v_tmp, ty: Ty::I64, ptr: p_tmp, off: 0 },
            Inst::SlotStore { ty: Ty::I64, slot: slot_name, off: 0, val: x0 },
            Inst::StackAddr { dst: p_name, slot: slot_name, off: 0 },
            Inst::SlotStore { ty: Ty::Ptr, slot: slot_pred, off: 0, val: p_name },
            Inst::StackAddr { dst: p_pred, slot: slot_pred, off: 0 },
            Inst::SlotStore { ty: Ty::Ptr, slot: slot_env, off: 0, val: p_pred },
            Inst::StackAddr { dst: p_env, slot: slot_env, off: 0 },
            mk_call(CallTarget::Direct(1), vec![(AbiReg::Gpr(0), Ty::Ptr, p_env)], vec![(AbiReg::Gpr(0), Ty::I64, call_ret)]),
            Inst::IntBin { dst: out, ty: Ty::I64, op: IntBinOp::Add, lhs: call_ret, rhs: v_tmp },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);
        let rewrites = run(&mut f);
        assert!(rewrites > 0, "expected slot_tmp StackAddr load to be rewritten");
        f.verify().expect("SSA valid after SROA");
        let has_store_to = |sid: SlotId| { f.blocks[b0.index()] .insts .iter() .any(|inst| matches!(*inst, Inst::SlotStore { slot, off: 0, .. } if slot == sid)) };
        assert!(has_store_to(slot_name), "slot_name store must survive (reachable via 3-hop escape)");
        assert!(has_store_to(slot_pred), "slot_pred store must survive (reachable via 2-hop escape)");
        assert!(has_store_to(slot_env), "slot_env store must survive (reachable via 1-hop escape)");
    }

    #[test]
    fn sroa_propagates_uniform_phi_stack_addr_into_slot_load() {
        let mut f = SsaFn::new(0, "phi_sroa".into());
        let [b0, b1, b2, b3] = new_blocks(&mut f);
        let (cond, x) = (f.new_val(Ty::I8), f.new_val(Ty::I64));
        let [p1, p2, pm] = new_vals(&mut f, Ty::Ptr);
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
        let mut f = SsaFn::new(0, "sret_32b_elision".into());
        let b0 = f.new_block();
        let out_ptr = f.new_val(Ty::Ptr);
        let [a, b, c, d] = new_vals(&mut f, Ty::I64);
        let p_s1 = f.new_val(Ty::Ptr);
        let (s0, s1) = (f.new_slot(32, 8, 0), f.new_slot(32, 8, 32));
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, out_ptr), (AbiReg::Gpr(1), Ty::I64, a), (AbiReg::Gpr(2), Ty::I64, b), (AbiReg::Gpr(3), Ty::I64, c), (AbiReg::Gpr(4), Ty::I64, d)];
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
            !f.blocks[0].insts.iter().any(|i| matches!(i, Inst::SlotCopy { .. } | Inst::MemCpy { .. } | Inst::SlotLoad { .. } | Inst::SlotStore { .. } | Inst::StackAddr { .. })),
            "all temp stack ops must dissolve to direct Stores: {:?}",
            f.blocks[0].insts
        );
        assert!(f.slots.iter().all(|s| s.dead), "all stack slots must be dead (0 stack bytes!)");
        let stores: Vec<(i32, Val)> = f.blocks[0].insts.iter().filter_map(|i| match *i { Inst::Store { ty: Ty::I64, ptr, off, val } if ptr == out_ptr => Some((off, val)), _ => None, }).collect();
        assert_eq!(stores, vec![(0, a), (8, a), (16, b), (24, d)]);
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
            assert!(nf.unwind.frameless && !nf.words.iter().any(|&w| (w & 0xFF00_03FF) == 0xD100_03FF), "24B temp SlotCopy + sret MemCpy must dissolve to 0 stack bytes! words={:08x?}", nf.words);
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
        let mut f = SsaFn::new(0, "w71_mixed_width_span".into());
        let b0 = f.new_block();
        let [lo, hi] = new_vals(&mut f, Ty::I32);
        let (packed, out_lo) = (f.new_val(Ty::I64), f.new_val(Ty::I32));
        let [out_hi_lo16, out_hi_hi16] = new_vals(&mut f, Ty::I16);
        let [z0, z1, z2, sh1, sh2, t1, res] = new_vals(&mut f, Ty::I64);
        let (s_pack, s_unpack) = (f.new_slot(8, 8, 0), f.new_slot(8, 8, 8));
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
        assert!(!f.blocks[0] .insts .iter() .any(|i| matches!(i, Inst::SlotLoad { .. } | Inst::SlotStore { .. } | Inst::StackAddr { .. })), "mixed-width Span/Option slots must promote completely to registers: {:?}", f.blocks[0].insts);
        assert!(f.slots.iter().all(|s| s.dead), "all mixed-width stack slots must be dead (0 stack bytes!)");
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
                let s_span = b.slot_bytes(8, 8);
                let p_span = b.slot(TY_PTR);
                b.frame_addr(p_span, s_span);
                b.store(TY_I32, p_span, lo, 0);
                b.store(TY_I32, p_span, hi, 4);
                let packed = b.slot(TY_I64);
                b.load(TY_I64, packed, p_span, 0);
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
            assert!(nf.unwind.frameless && !nf.words.iter().any(|&w| (w & 0xFF00_03FF) == 0xD100_03FF), "mixed-width 4B+4B+8B Span/Option function must promote to 0 stack bytes! words={:08x?}", nf.words);
            let jit = JitImage::load(&m, JitConfig::default()).expect("JIT load");
            let addr = jit.fn_addr(sym_hash("_w71_mixed_width_span")).expect("sym");
            let fptr: extern "C" fn(u32, u32, u32, u8) -> u64 = unsafe { std::mem::transmute(addr as *const ()) };
            for &(lo_v, hi_v, mask_v, tag_v) in &[
                (0x1234_5678u32, 0x9ABC_DEF0u32, 0x0F0F_F0F0u32, 0xAAu8),
                (0xFFFF_FFFFu32, 0x8000_0001u32, 0xDEAD_BEEFu32, 0x00u8),
                (0x0000_00FFu32, 0x0000_0000u32, 0x1357_9BDFu32, 0x7Fu8),
            ] {
                let mut patched_lo = (lo_v & !0xFF) | (tag_v as u32);
                patched_lo ^= mask_v;
                let expected_hi = hi_v.wrapping_add(mask_v);
                let expected = (patched_lo as u64) | ((expected_hi as u64) << 32);
                assert_eq!(fptr(lo_v, hi_v, mask_v, tag_v), expected, "bit-exact mismatch for ({lo_v:#x}, {hi_v:#x}, {mask_v:#x}, {tag_v:#x})");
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
        let [x0, x1] = new_vals(&mut f, Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, dst_ptr), (AbiReg::Gpr(1), Ty::I64, x0), (AbiReg::Gpr(2), Ty::I64, x1)];
        let (slot_a, slot_b) = (f.new_slot(56, 8, 0), f.new_slot(56, 8, 56));
        let [p_a, p_b] = new_vals(&mut f, Ty::Ptr);
        let mut insts = vec![
            Inst::Param { dst: dst_ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: x0, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: x1, ty: Ty::I64, reg: AbiReg::Gpr(2) },
        ];
        for k in 0..7u32 {
            let v = f.new_val(Ty::I64);
            let base = if (k & 1) == 0 { x0 } else { x1 };
            insts.push(Inst::IntBinImm { dst: v, ty: Ty::I64, op: IntBinOp::Add, lhs: base, imm: (k as u64) * 10 });
            insts.push(Inst::SlotStore { ty: Ty::I64, slot: slot_a, off: k * 8, val: v });
        }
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
        assert!(!f.blocks[0].insts.iter().any(|i| matches!(i, Inst::MemCpy { .. } | Inst::SlotCopy { .. })), "both 56B copies must collapse straight into direct dst stores: {:?}", f.blocks[0].insts);
        #[cfg(target_arch = "aarch64")]
        {
            use concorde_codegen::patch::sym_hash;
            let nf = crate::emit_a64::compile_fn(&f).expect("compile _w75_arena_56b");
            assert!(nf.unwind.frameless && nf.unwind.frame_bytes == 0, "56B Arena::alloc copy-elision must produce 0-byte frameless leaf! frame={}", nf.unwind.frame_bytes);
            let jit = jit_load_natives(vec![("_w75_arena_56b", nf)]);
            let fun: extern "C" fn(*mut u64, u64, u64) -> *mut u64 = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w75_arena_56b")).unwrap() as usize) };
            let mut out = [0u64; 7];
            let ret = fun(out.as_mut_ptr(), 100, 1000);
            assert_eq!(ret, out.as_mut_ptr());
            assert_eq!(out, [100, 1010, 120, 1030, 140, 1050, 160]);
        }
    }

    #[test]
    fn wave76_preserves_opaque_64b_slotcopy_without_gpr_explosion() {
        let mut f = SsaFn::new(0, "_w76_opaque_64b".into());
        let b0 = f.new_block();
        let [src_p, dst_p] = new_vals(&mut f, Ty::Ptr);
        let (s0, s1) = (f.new_slot(64, 8, 0), f.new_slot(64, 8, 64));
        let [p0, p1] = new_vals(&mut f, Ty::Ptr);
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, src_p), (AbiReg::Gpr(1), Ty::Ptr, dst_p)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: src_p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: dst_p, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::StackAddr { dst: p0, slot: s0, off: 0 },
            Inst::StackAddr { dst: p1, slot: s1, off: 0 },
            mk_call(CallTarget::Direct(1), vec![(AbiReg::Gpr(0), Ty::Ptr, p0)], vec![]),
            Inst::SlotCopy { dst_slot: s1, dst_off: 0, src_slot: s0, src_off: 0, len: 64 },
            mk_call(CallTarget::Direct(2), vec![(AbiReg::Gpr(0), Ty::Ptr, p1), (AbiReg::Gpr(1), Ty::Ptr, p0), (AbiReg::Gpr(2), Ty::Ptr, dst_p)], vec![]),
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![]);
        let _ = run(&mut f);
        f.verify().expect("valid SSA");
        assert!(f.blocks[0].insts.iter().any(|i| matches!(*i, Inst::SlotCopy { len: 64, .. })), "opaque 64B SlotCopy must NOT be shredded into 8 scalar GPRs: {:?}", f.blocks[0].insts);
    }

    #[test]
    fn wave83_cross_block_ptr_temp_and_const_loadidx_storeidx_dissolve_slots() {
        let mut f = SsaFn::new(0, "_w83_sroa_xblock_loadidx".into());
        let [b0, b1, b2] = new_blocks(&mut f);
        let [cond, x, c1] = new_vals(&mut f, Ty::I64);
        let (s_opt, s_ptr_tmp, s_arr) = (f.new_slot(16, 8, 0), f.new_slot(8, 8, 16), f.new_slot(16, 8, 24));
        let [p_opt, p_arr, p_loaded] = new_vals(&mut f, Ty::Ptr);
        let [v_opt, v_arr, sum] = new_vals(&mut f, Ty::I64);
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
        f.blocks[b0.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Ne, lhs: cond, imm: 0, then_bb: b1, else_bb: b2 };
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
        assert!(!f.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, Inst::StackAddr { .. })), "both s_opt (via cross-block ptr temp) and s_arr (via const LoadIdx/StoreIdx) must dissolve with 0 StackAddr: {:?}", f.blocks);
        let promoted = crate::mem2reg::run(&mut f);
        assert!(promoted >= 2, "expected both s_opt[8] and s_arr[8] to promote in mem2reg, got {promoted}");
        f.verify().expect("valid SSA after mem2reg");
    }

    #[test]
    fn wave84_single_write_ptr_temp_dissolves_across_loop_and_diamond() {
        let mut f = SsaFn::new(0, "_w84_sole_ptr_temp_loop".into());
        let [b0, b_hdr, b_body, b_exit] = new_blocks(&mut f);
        let [n, init_x, c0, iv, acc, next_iv, next_acc] = new_vals(&mut f, Ty::I64);
        let (s_data, s_ptr_tmp) = (f.new_slot(16, 8, 0), f.new_slot(8, 8, 16));
        let [p_data, p_in_loop] = new_vals(&mut f, Ty::Ptr);
        let (v_in_loop, p_at_exit) = (f.new_val(Ty::I64), f.new_val(Ty::Ptr));
        let [v_at_exit, ret_v] = new_vals(&mut f, Ty::I64);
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
        f.blocks[b_hdr.index()].phis = vec![Phi { dst: iv, ty: Ty::I64, args: vec![(b0, c0), (b_body, next_iv)] }, Phi { dst: acc, ty: Ty::I64, args: vec![(b0, c0), (b_body, next_acc)] }];
        f.blocks[b_hdr.index()].term = Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: n, then_bb: b_body, else_bb: b_exit };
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
        assert!(!f.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, Inst::StackAddr { .. })), "single-write pointer temp across loop header must dissolve all StackAddrs: {:?}", f.blocks);
        let promoted = crate::mem2reg::run(&mut f);
        assert!(promoted >= 1, "s_data[8] must promote in mem2reg after loop ptr-temp dissolves");
        f.verify().expect("valid SSA after mem2reg");
    }

    #[test]
    fn wave91_sroa_propagates_ptr_origin_across_slotcopy_and_promotes_target() {
        let mut f = SsaFn::new(0, "_w91_slotcopy_ptr_prop".into());
        let b0 = f.new_block();
        let (s_data, s_src, s_dst) = (f.new_slot(8, 8, 0), f.new_slot(16, 8, 8), f.new_slot(16, 8, 24));
        let [x, tag] = new_vals(&mut f, Ty::I64);
        let [p_data, p_loaded] = new_vals(&mut f, Ty::Ptr);
        let [val, out] = new_vals(&mut f, Ty::I64);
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
        assert!(!f.blocks[b0.index()].insts.iter().any(|i| matches!(i, Inst::StackAddr { .. } | Inst::Load { .. })), "SlotCopy must propagate ptr_origin so Load dissolves to SlotLoad and StackAddr vanishes: {:?}", f.blocks[b0.index()].insts);
    }

    #[test]
    fn wave98_triple_56b_option_erased_copy_in_monolithic_slot_collapses_to_single_load() {
        let mut f = SsaFn::new(0, "_w98_triple_56b_erased".into());
        let b0 = f.new_block();
        let s0 = f.new_slot(0x100, 8, 0);
        f.slots[s0.index()].escaped = true;
        let [src, p_hi, p_78] = new_vals(&mut f, Ty::Ptr);
        let res = f.new_val(Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, src)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: src, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::StackAddr { dst: p_hi, slot: s0, off: 0xC0 },
            Inst::Call(Box::new(crate::ir::CallInfo { target: crate::ir::CallTarget::Ext(0), args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_hi)], rets: vec![], lpad: None, lpad_catch: false })),
            Inst::StackAddr { dst: p_78, slot: s0, off: 0x78 },
            Inst::MemCpy { dst: p_78, src, len: 56 },
            Inst::SlotCopy { dst_slot: s0, dst_off: 0x39, src_slot: s0, src_off: 0x78, len: 56 },
            Inst::SlotCopy { dst_slot: s0, dst_off: 0, src_slot: s0, src_off: 0x39, len: 56 },
            Inst::SlotLoad { dst: res, ty: Ty::I64, slot: s0, off: 8 },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res)]);
        f.verify().unwrap();
        assert!(run(&mut f) > 0, "SROA must scalarize same-slot 56B Option<ErasedData> chain");
        crate::mem_opt::run(&mut f);
        crate::gvn::run(&mut f, 2);
        f.verify().unwrap();
        let n_bulk = f.blocks[b0.index()].insts.iter().filter(|i| matches!(i, Inst::MemCpy { .. } | Inst::SlotCopy { .. })).count();
        let n_loads = f.blocks[b0.index()].insts.iter().filter(|i| matches!(i, Inst::Load { .. } | Inst::SlotLoad { .. })).count();
        assert_eq!(n_bulk, 0, "all 3 56B copies must dissolve completely: {:?}", f.blocks[b0.index()].insts);
        assert_eq!(n_loads, 1, "only the single Load(src, 8) should remain: {:?}", f.blocks[b0.index()].insts);
    }

    #[test]
    fn wave98_monolithic_slot_100_chained_slotcopies_completes_fast() {
        let mut f = SsaFn::new(0, "_w98_fast_chain".into());
        let b0 = f.new_block();
        let s0 = f.new_slot(16_384, 8, 0);
        let c1 = f.new_val(Ty::I64);
        let mut insts = vec![Inst::Const { dst: c1, ty: Ty::I64, val: 7 }];
        for i in 0..1000u32 { insts.push(Inst::SlotStore { ty: Ty::I64, slot: s0, off: (i % 64) * 8, val: c1 }); }
        for i in 0..100u32 { insts.push(Inst::SlotCopy { dst_slot: s0, dst_off: 4096 + (i + 1) * 56, src_slot: s0, src_off: 4096 + i * 56, len: 56 }); }
        let out = f.new_val(Ty::I64);
        insts.push(Inst::SlotLoad { dst: out, ty: Ty::I64, slot: s0, off: 4096 + 100 * 56 + 8 });
        f.blocks[b0.index()].insts = insts;
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);
        f.verify().unwrap();
        let t0 = std::time::Instant::now();
        run(&mut f);
        let elapsed = t0.elapsed();
        f.verify().unwrap();
        assert!(elapsed.as_millis() < 200, "SROA same-slot propagation took too long: {elapsed:?}");
    }

    #[test]
    fn wave100_preserves_escaped_88b_slotcopy_without_scalar_shredding() {
        let mut f = SsaFn::new(0, "_w100_escaped_88b_copy".into());
        let b0 = f.new_block();
        let (s1, s2) = (f.new_slot(88, 8, 0), f.new_slot(88, 8, 88));
        f.slots[s1.index()].escaped = true;
        f.slots[s2.index()].escaped = true;
        let [p1, p2] = new_vals(&mut f, Ty::Ptr);
        let tag = f.new_val(Ty::I64);
        f.blocks[b0.index()].insts = vec![
            Inst::StackAddr { dst: p1, slot: s1, off: 0 },
            Inst::StackAddr { dst: p2, slot: s2, off: 0 },
            Inst::Call(Box::new(crate::ir::CallInfo { target: crate::ir::CallTarget::Direct(1), args: vec![(AbiReg::Gpr(0), Ty::Ptr, p1)], rets: vec![], lpad: None, lpad_catch: false })),
            Inst::SlotLoad { dst: tag, ty: Ty::I64, slot: s1, off: 0 },
            Inst::SlotCopy { dst_slot: s2, dst_off: 0, src_slot: s1, src_off: 0, len: 88 },
            Inst::Call(Box::new(crate::ir::CallInfo {
                target: crate::ir::CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p2), (AbiReg::Gpr(1), Ty::Ptr, p1)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, tag)]);
        f.verify().unwrap();
        let _ = run(&mut f);
        f.verify().unwrap();
        assert!(f.blocks[0].insts.iter().any(|i| matches!(*i, Inst::SlotCopy { len: 88, .. })), "escaped 88B SlotCopy must NOT be shredded into 11 scalar loads+stores: {:?}", f.blocks[0].insts);
    }

    #[test]
    fn wave102_whole_word_span_read_extract_avoids_shredding_and_repack() {
        let mut f = SsaFn::new(0, "_w102_span_read_extract".into());
        let [b0, b1, b2] = new_blocks(&mut f);
        let s0 = f.new_slot(8, 8, 0);
        let cond = f.new_val(Ty::I8);
        let [sp_in, sp_call] = new_vals(&mut f, Ty::I64);
        let ctxt = f.new_val(Ty::I16);
        let [sp_out, ctxt64, sum] = new_vals(&mut f, Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::I8, cond), (AbiReg::Gpr(1), Ty::I64, sp_in)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: cond, ty: Ty::I8, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: sp_in, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::SlotStore { ty: Ty::I64, slot: s0, off: 0, val: sp_in },
        ];
        f.blocks[b0.index()].term = Terminator::BrIf { cond, then_bb: b1, else_bb: b2 };
        f.blocks[b1.index()].insts = vec![
            Inst::Call(Box::new(crate::ir::CallInfo {
                target: crate::ir::CallTarget::Ext(0),
                args: vec![(AbiReg::Gpr(0), Ty::I64, sp_in)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, sp_call)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::SlotStore { ty: Ty::I64, slot: s0, off: 0, val: sp_call },
        ];
        f.blocks[b1.index()].term = Terminator::Jump(b2);
        f.blocks[b2.index()].insts = vec![
            Inst::SlotLoad { dst: ctxt, ty: Ty::I16, slot: s0, off: 6 },
            Inst::SlotLoad { dst: sp_out, ty: Ty::I64, slot: s0, off: 0 },
            Inst::ZExt { dst: ctxt64, dst_ty: Ty::I64, src_ty: Ty::I16, src: ctxt },
            Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: sp_out, rhs: ctxt64 },
        ];
        f.blocks[b2.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);
        f.verify().unwrap();
        assert!(run(&mut f) > 0);
        crate::mem2reg::run(&mut f);
        crate::gvn::run(&mut f, 3);
        f.verify().unwrap();
        assert_eq!(f.blocks[b2.index()].phis.len(), 1, "Span must stay 1 I64 Phi (not 2+ shredded Phis!): {}", crate::dump::text(&f));
        assert_eq!(f.blocks[b2.index()].phis[0].ty, Ty::I64);
        assert!(!f.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, Inst::IntBin { op: IntBinOp::Or, .. })), "whole-word Span must NEVER be re-packed with Or: {}", crate::dump::text(&f));
        assert!(f.blocks[b2.index()].insts.iter().any(|i| matches!(i, Inst::IntBinImm { op: IntBinOp::LShr, imm: 48, .. })), "narrow +6 I16 read must extract via LShr #48 right at the read site: {}", crate::dump::text(&f));
    }

    #[test]
    fn wave105_exact_esc_ranges_promotes_locals_above_bounded_sret_and_memcpy_and_guards_unbounded() {
        let mut bounded_a = FnAttrs::from_bits(FnAttrs::NO_UNWIND);
        bounded_a.no_capture = FnAttrs::ALL_NC_MASK;
        bounded_a.arg_access_bounds = 3 | (3 << 4);
        let unbounded_a = FnAttrs::from_bits(FnAttrs::NO_UNWIND);
        let attrs = vec![bounded_a, unbounded_a];
        let build = |callee_id: u32| -> SsaFn {
            let mut f = SsaFn::new(2, format!("_w105_esc_{callee_id}"));
            let b0 = f.new_block();
            let s0 = f.new_slot(64, 8, 0);
            let [x, y] = new_vals(&mut f, Ty::I64);
            let [p0, p32] = new_vals(&mut f, Ty::Ptr);
            let [r0, r16, r48, t1, t2] = new_vals(&mut f, Ty::I64);
            f.params = vec![(AbiReg::Gpr(0), Ty::I64, x), (AbiReg::Gpr(1), Ty::I64, y)];
            f.blocks[b0.index()].insts = vec![
                Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: y, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::SlotStore { ty: Ty::I64, slot: s0, off: 0, val: x },
                Inst::SlotStore { ty: Ty::I64, slot: s0, off: 16, val: x },
                Inst::SlotStore { ty: Ty::I64, slot: s0, off: 48, val: y },
                Inst::StackAddr { dst: p0, slot: s0, off: 0 },
                Inst::StackAddr { dst: p32, slot: s0, off: 32 },
                mk_call(CallTarget::Direct(callee_id), vec![(AbiReg::Gpr(8), Ty::Ptr, p0), (AbiReg::Gpr(0), Ty::Ptr, p32)], vec![]),
                Inst::SlotLoad { dst: r0, ty: Ty::I64, slot: s0, off: 0 },
                Inst::SlotLoad { dst: r16, ty: Ty::I64, slot: s0, off: 16 },
                Inst::SlotLoad { dst: r48, ty: Ty::I64, slot: s0, off: 48 },
                Inst::IntBin { dst: t1, ty: Ty::I64, op: IntBinOp::Add, lhs: r0, rhs: r16 },
                Inst::IntBin { dst: t2, ty: Ty::I64, op: IntBinOp::Add, lhs: t1, rhs: r48 },
            ];
            f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, t2)]);
            f.verify().unwrap();
            f
        };
        let mut f_pos = build(0);
        assert!(run_with_attrs(&mut f_pos, Some(&attrs)) > 0);
        crate::mem2reg::run(&mut f_pos);
        f_pos.verify().unwrap();
        let rem_loads: Vec<(SlotId, u32)> = f_pos.blocks[0].insts.iter().filter_map(|i| match *i { Inst::SlotLoad { slot, off, .. } => Some((slot, off)), _ => None, }).collect();
        assert_eq!(rem_loads, vec![(SlotId(0), 0)], "locals at +16 and +48 must split & promote to registers while +0 stays on stack: {}", crate::dump::text(&f_pos));
        let mut f_neg = build(1);
        run_with_attrs(&mut f_neg, Some(&attrs));
        crate::mem2reg::run(&mut f_neg);
        f_neg.verify().unwrap();
        let neg_loads = f_neg.blocks[0].insts.iter().filter(|i| matches!(i, Inst::SlotLoad { .. })).count();
        assert_eq!(neg_loads, 3, "unbounded call at offset 0 must NOT split +16 or +48: {}", crate::dump::text(&f_neg));
    }

    #[test]
    fn wave113_sroa_dissolves_vecstore_memset_and_memmove_on_unescaped_slots_to_zero_stack_live_jit() {
        use crate::ir::VecElem;
        let mut f_zero = SsaFn::new(0, "_w113_memset32_sroa".into());
        let b0 = f_zero.new_block();
        let s = f_zero.new_slot(32, 8, 0);
        let (x, p, z8, zv) = (f_zero.new_val(Ty::I64), f_zero.new_val(Ty::Ptr), f_zero.new_val(Ty::I8), f_zero.new_val(Ty::V128));
        let [a, b, c, d, s1, s2, s3] = new_vals(&mut f_zero, Ty::I64);
        f_zero.params = vec![(AbiReg::Gpr(0), Ty::I64, x)];
        f_zero.blocks[b0.index()].insts = vec![
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::StackAddr { dst: p, slot: s, off: 0 },
            Inst::Const { dst: z8, ty: Ty::I8, val: 0 },
            Inst::VecSplat { dst: zv, elem: VecElem::I8, src: z8 },
            Inst::VecStore { ptr: p, off: 0, val: zv },
            Inst::VecStore { ptr: p, off: 16, val: zv },
            Inst::Store { ty: Ty::I64, ptr: p, off: 8, val: x },
            Inst::Load { dst: a, ty: Ty::I64, ptr: p, off: 0 },
            Inst::Load { dst: b, ty: Ty::I64, ptr: p, off: 8 },
            Inst::Load { dst: c, ty: Ty::I64, ptr: p, off: 16 },
            Inst::Load { dst: d, ty: Ty::I64, ptr: p, off: 24 },
            Inst::IntBin { dst: s1, ty: Ty::I64, op: IntBinOp::Add, lhs: a, rhs: b },
            Inst::IntBin { dst: s2, ty: Ty::I64, op: IntBinOp::Add, lhs: s1, rhs: c },
            Inst::IntBin { dst: s3, ty: Ty::I64, op: IntBinOp::Add, lhs: s2, rhs: d },
        ];
        f_zero.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, s3)]);
        f_zero.verify().unwrap();
        assert!(run(&mut f_zero) > 0, "SROA must dissolve VecStore(0) on unescaped 32B slot!");
        crate::mem2reg::run(&mut f_zero);
        crate::sccp::run(&mut f_zero);
        crate::gvn::run(&mut f_zero, 3);
        f_zero.verify().unwrap();
        assert!(f_zero.slots.iter().all(|sl| sl.dead), "all 32B stack slots must become dead after SROA + mem2reg:\n{}", crate::dump::text(&f_zero));
        assert!(!f_zero.blocks[0].insts.iter().any(|i| matches!(i, Inst::VecStore { .. } | Inst::Load { .. } | Inst::Store { .. })), "zero memory ops must remain:\n{}", crate::dump::text(&f_zero));
        let mut f_mv = SsaFn::new(1, "_w113_memmove16_sroa".into());
        let mb = f_mv.new_block();
        let ms = f_mv.new_slot(16, 8, 0);
        let [src, mp] = new_vals(&mut f_mv, Ty::Ptr);
        let mv = f_mv.new_val(Ty::V128);
        let [w0, w1, sum] = new_vals(&mut f_mv, Ty::I64);
        f_mv.params = vec![(AbiReg::Gpr(0), Ty::Ptr, src)];
        f_mv.blocks[mb.index()].insts = vec![
            Inst::Param { dst: src, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::StackAddr { dst: mp, slot: ms, off: 0 },
            Inst::VecLoad { dst: mv, ptr: src, off: 0 },
            Inst::VecStore { ptr: mp, off: 0, val: mv },
            Inst::Load { dst: w0, ty: Ty::I64, ptr: mp, off: 0 },
            Inst::Load { dst: w1, ty: Ty::I64, ptr: mp, off: 8 },
            Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: w0, rhs: w1 },
        ];
        f_mv.blocks[mb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);
        f_mv.verify().unwrap();
        assert!(run(&mut f_mv) > 0, "SROA must dissolve dynamic VecStore on unescaped 16B slot!");
        crate::mem2reg::run(&mut f_mv);
        f_mv.verify().unwrap();
        assert!(f_mv.slots.iter().all(|sl| sl.dead), "16B memmove temp slot must be 100% dead!");
        let mut f_esc = SsaFn::new(2, "_w113_escaped_vec".into());
        let eb = f_esc.new_block();
        let es = f_esc.new_slot(32, 8, 0);
        let (ep, ez8, ezv) = (f_esc.new_val(Ty::Ptr), f_esc.new_val(Ty::I8), f_esc.new_val(Ty::V128));
        f_esc.blocks[eb.index()].insts = vec![
            Inst::StackAddr { dst: ep, slot: es, off: 0 },
            Inst::Const { dst: ez8, ty: Ty::I8, val: 0 },
            Inst::VecSplat { dst: ezv, elem: VecElem::I8, src: ez8 },
            Inst::VecStore { ptr: ep, off: 0, val: ezv },
            Inst::VecStore { ptr: ep, off: 16, val: ezv },
            Inst::Call(Box::new(crate::ir::CallInfo { target: CallTarget::Ext(0), args: vec![(AbiReg::Gpr(0), Ty::Ptr, ep)], rets: vec![], lpad: None, lpad_catch: false })),
        ];
        f_esc.blocks[eb.index()].term = Terminator::Ret(vec![]);
        f_esc.verify().unwrap();
        let _ = run(&mut f_esc);
        assert_eq!(f_esc.blocks[0].insts.iter().filter(|i| matches!(i, Inst::VecStore { .. })).count(), 2, "escaped 32B slot MUST keep fast NEON VecStores untouched!");
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            use concorde_codegen::patch::sym_hash;
            let jit = jit_load_natives(vec![("_w113_memset32_sroa", crate::emit_a64::compile_fn(&f_zero).expect("compile f_zero")), ("_w113_memmove16_sroa", crate::emit_a64::compile_fn(&f_mv).expect("compile f_mv"))]);
            let fn_zero: extern "C" fn(u64) -> u64 = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w113_memset32_sroa")).unwrap() as usize) };
            let fn_mv: extern "C" fn(*const [u64; 2]) -> u64 = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w113_memmove16_sroa")).unwrap() as usize) };
            assert_eq!(fn_zero(0xDEAD_BEEF_1234_5678), 0xDEAD_BEEF_1234_5678);
            let pair = [100u64, 234u64];
            assert_eq!(fn_mv(&pair), 334);
        }
    }

    #[test]
    fn wave116_sroa_esc_ranges_tracks_negative_off_vecstore_and_derived_ptr_origin_live_jit() {
        let mut f = SsaFn::new(0, "_w116_neg_vecstore_sroa".into());
        let b0 = f.new_block();
        let s = f.new_slot(128, 8, 0);
        let [x, z0] = new_vals(&mut f, Ty::I64);
        let [base, p56] = new_vals(&mut f, Ty::Ptr);
        let (vx, res) = (f.new_val(Ty::V128), f.new_val(Ty::I64));
        f.params = vec![(AbiReg::Gpr(0), Ty::I64, x)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
            Inst::SlotStore { ty: Ty::I64, slot: s, off: 0, val: z0 },
            Inst::StackAddr { dst: base, slot: s, off: 0 },
            Inst::IntBinImm { dst: p56, ty: Ty::Ptr, op: IntBinOp::Add, lhs: base, imm: 56 },
            Inst::VecSplat { dst: vx, elem: crate::ir::VecElem::I64, src: x },
            Inst::VecStore { ptr: p56, off: -56, val: vx },
            Inst::SlotLoad { dst: res, ty: Ty::I64, slot: s, off: 0 },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res)]);
        f.verify().unwrap();
        let _ = run(&mut f);
        crate::mem2reg::run(&mut f);
        f.verify().unwrap();
        assert!(f.blocks[0].insts.iter().any(|i| matches!(i, Inst::SlotLoad { slot, off: 0, .. } if *slot == s)), "SlotLoad(s, 0) must stay on slot s (not split away from VecStore(p+56, -56)):\n{}", crate::dump::text(&f));
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            use concorde_codegen::patch::sym_hash;
            let jit = jit_load_natives(vec![("_w116_neg_vecstore", crate::emit_a64::compile_fn(&f).expect("compile f"))]);
            let fn_neg: extern "C" fn(u64) -> u64 = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w116_neg_vecstore")).unwrap() as usize) };
            assert_eq!(fn_neg(0xCAFE_BABE_1234_5678), 0xCAFE_BABE_1234_5678);
        }
    }

    /// Wave 122 (`#2925` §2): Multi-word 32-byte `Option<(u64, u64, u64)>` non-escaping stack slot
    /// initialized with `V128` zero-stores (`[0..16)` + `[16..32)`) + overlapping `I8` tag `@0` and `I64` fields
    /// `@8/@16/@24` splits cleanly via `decompose_mixed_width_slots` (`2..=32 B` + `V128`) and dissolves to
    /// 0 live stack bytes after `mem2reg` + `gvn`, verified live on Apple Silicon `MAP_JIT`!
    #[test]
    fn wave122_sroa_splits_24b_32b_option_result_with_v128_and_overlapping_fields_live_jit() {
        let mut f = SsaFn::new(0, "_w122_opt32_sroa".into());
        let [b0, b_some, b_merge, b_hit, b_ret] = new_blocks(&mut f);
        let [flag, a, b, c] = new_vals(&mut f, Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::I64, flag), (AbiReg::Gpr(1), Ty::I64, a), (AbiReg::Gpr(2), Ty::I64, b), (AbiReg::Gpr(3), Ty::I64, c)];
        let s = f.new_slot(32, 8, 0);
        let (zv, k1, k0) = (f.new_val(Ty::V128), f.new_val(Ty::I8), f.new_val(Ty::I64));
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: flag, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: b, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: c, ty: Ty::I64, reg: AbiReg::Gpr(3) },
            Inst::VecConst { dst: zv, lo: 0, hi: 0 },
            Inst::Const { dst: k0, ty: Ty::I64, val: 0 },
            Inst::SlotStore { ty: Ty::V128, slot: s, off: 0, val: zv },
            Inst::SlotStore { ty: Ty::V128, slot: s, off: 16, val: zv },
        ];
        f.blocks[b0.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Ne, lhs: flag, imm: 0, then_bb: b_some, else_bb: b_merge };
        f.blocks[b_some.index()].insts = vec![
            Inst::Const { dst: k1, ty: Ty::I8, val: 1 },
            Inst::SlotStore { ty: Ty::I8, slot: s, off: 0, val: k1 },
            Inst::SlotStore { ty: Ty::I64, slot: s, off: 8, val: a },
            Inst::SlotStore { ty: Ty::I64, slot: s, off: 16, val: b },
            Inst::SlotStore { ty: Ty::I64, slot: s, off: 24, val: c },
        ];
        f.blocks[b_some.index()].term = Terminator::Jump(b_merge);
        let tag = f.new_val(Ty::I8);
        f.blocks[b_merge.index()].insts = vec![Inst::SlotLoad { dst: tag, ty: Ty::I8, slot: s, off: 0 }];
        f.blocks[b_merge.index()].term = Terminator::BrICmpImm { ty: Ty::I8, op: ICmpOp::Ne, lhs: tag, imm: 0, then_bb: b_hit, else_bb: b_ret };
        let [la, lb, lc, s1, s2] = new_vals(&mut f, Ty::I64);
        f.blocks[b_hit.index()].insts = vec![
            Inst::SlotLoad { dst: la, ty: Ty::I64, slot: s, off: 8 },
            Inst::SlotLoad { dst: lb, ty: Ty::I64, slot: s, off: 16 },
            Inst::SlotLoad { dst: lc, ty: Ty::I64, slot: s, off: 24 },
            Inst::IntBin { dst: s1, ty: Ty::I64, op: IntBinOp::Add, lhs: la, rhs: lb },
            Inst::IntBin { dst: s2, ty: Ty::I64, op: IntBinOp::Add, lhs: s1, rhs: lc },
        ];
        f.blocks[b_hit.index()].term = Terminator::Jump(b_ret);
        let rv = f.new_val(Ty::I64);
        f.blocks[b_ret.index()].phis = vec![Phi { dst: rv, ty: Ty::I64, args: vec![(b_merge, k0), (b_hit, s2)] }];
        f.blocks[b_ret.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, rv)]);
        f.verify().unwrap();
        assert!(run(&mut f) > 0, "SROA must split 32-byte V128+Option slot!");
        crate::mem2reg::run(&mut f);
        crate::gvn::run(&mut f, 3);
        f.verify().unwrap();
        let live_stack_bytes: u32 = f.slots.iter().filter(|sl| !sl.dead).map(|sl| sl.size).sum();
        assert_eq!(live_stack_bytes, 0, "32-byte Option<(u64, u64, u64)> with V128 zero-init must dissolve to 0 stack bytes:\n{}", crate::dump::text(&f));
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            use concorde_codegen::patch::sym_hash;
            let jit = jit_load_natives(vec![("_w122_opt32_sroa", crate::emit_a64::compile_fn(&f).expect("compile _w122_opt32_sroa"))]);
            let f_jit: extern "C" fn(u64, u64, u64, u64) -> u64 = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w122_opt32_sroa")).unwrap() as usize) };
            assert_eq!(f_jit(0, 10, 20, 30), 0);
            assert_eq!(f_jit(1, 10, 20, 30), 60);
            assert_eq!(f_jit(99, 100, 200, 300), 600);
        }
    }

    /// Wave 127 (`#3190` / `#3192`): `mem_opt::elide_copies` invokes `sink_hot_copy_to_cold_branch` (`Diamond`
    /// with `split_cont: true`), which moves post-copy instructions (including the ONLY `StackAddr(s_pair)` escape!)
    /// OUT of `b_merge` into a freshly created `cont_bb = f.new_block()`. `sroa::run_with_attrs` MUST invalidate
    /// `dom_preds = None` after `elide_copies` so `compute_slot_esc_ranges` visits `cont_bb` and NEVER shreds `s_pair`!
    #[test]
    fn wave127_sroa_invalidates_dom_preds_after_sink_hot_copy_preserving_new_block_escapes() {
        let mut f = SsaFn::new(0, "_w127_sroa_sink_copy_esc".into());
        let [b0, b_slow, b_lpad, b_merge] = new_blocks(&mut f);
        f.blocks[b_slow.index()].is_cold = true;
        let (s_arg, s_pair) = (f.new_slot(896, 8, 0), f.new_slot(16, 8, 896));
        f.slots[s_arg.index()].escaped = true;
        f.slots[s_pair.index()].escaped = true;
        let [arena_hdr, param_val] = new_vals(&mut f, Ty::Ptr);
        let [a_in, b_in] = new_vals(&mut f, Ty::I64);
        let [p_arg_w, p_fast, p_end, p_next, p_slow, p_drop, ptr, p_arg_r, p_pair] = new_vals(&mut f, Ty::Ptr);
        let [pair_f0, pair_f1, pair_sum] = new_vals(&mut f, Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, arena_hdr), (AbiReg::Gpr(1), Ty::Ptr, param_val), (AbiReg::Gpr(2), Ty::I64, a_in), (AbiReg::Gpr(3), Ty::I64, b_in)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: arena_hdr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: param_val, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: a_in, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: b_in, ty: Ty::I64, reg: AbiReg::Gpr(3) },
            Inst::SlotStore { ty: Ty::I64, slot: s_pair, off: 0, val: a_in },
            Inst::SlotStore { ty: Ty::I64, slot: s_pair, off: 8, val: b_in },
            Inst::StackAddr { dst: p_arg_w, slot: s_arg, off: 0 },
            Inst::MemCpy { dst: p_arg_w, src: param_val, len: 896 },
            Inst::Load { dst: p_fast, ty: Ty::Ptr, ptr: arena_hdr, off: 0 },
            Inst::Load { dst: p_end, ty: Ty::Ptr, ptr: arena_hdr, off: 8 },
            Inst::IntBinImm { dst: p_next, ty: Ty::Ptr, op: IntBinOp::Add, lhs: p_fast, imm: 896 },
        ];
        f.blocks[b0.index()].term = Terminator::BrICmp { ty: Ty::Ptr, op: ICmpOp::UGt, lhs: p_next, rhs: p_end, then_bb: b_slow, else_bb: b_merge };
        f.blocks[b_slow.index()].insts = vec![mk_call_lp(CallTarget::Direct(10), vec![(AbiReg::Gpr(0), Ty::Ptr, arena_hdr)], vec![(AbiReg::Gpr(0), Ty::Ptr, p_slow)], b_lpad, false)];
        f.blocks[b_slow.index()].term = Terminator::Jump(b_merge);
        f.blocks[b_lpad.index()].insts = vec![Inst::StackAddr { dst: p_drop, slot: s_arg, off: 0 }, mk_call(CallTarget::Direct(11), vec![(AbiReg::Gpr(0), Ty::Ptr, p_drop)], vec![])];
        f.blocks[b_lpad.index()].term = Terminator::Unreachable;
        f.blocks[b_merge.index()].phis = vec![Phi { dst: ptr, ty: Ty::Ptr, args: vec![(b0, p_fast), (b_slow, p_slow)] }];
        f.blocks[b_merge.index()].insts = vec![
            Inst::StackAddr { dst: p_arg_r, slot: s_arg, off: 0 },
            Inst::MemCpy { dst: ptr, src: p_arg_r, len: 896 },
            Inst::StackAddr { dst: p_pair, slot: s_pair, off: 0 },
            Inst::Store { ty: Ty::Ptr, ptr: arena_hdr, off: 16, val: p_pair },
            Inst::SlotLoad { dst: pair_f0, ty: Ty::I64, slot: s_pair, off: 0 },
            Inst::SlotLoad { dst: pair_f1, ty: Ty::I64, slot: s_pair, off: 8 },
            Inst::IntBin { dst: pair_sum, ty: Ty::I64, op: IntBinOp::Add, lhs: pair_f0, rhs: pair_f1 },
        ];
        f.blocks[b_merge.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, pair_sum)]);
        let blocks_before = f.blocks.len();
        f.verify().unwrap();
        assert!(run(&mut f) > 0, "SROA + elide_copies must fire on 896B Diamond split_cont copy");
        f.verify().unwrap();
        assert!(f.blocks.len() > blocks_before, "sink_hot_copy_to_cold_branch must have created new split block(s) during sroa::run:\n{}", crate::dump::text(&f));
        let stores_to_s_pair = f.blocks.iter().flat_map(|b| &b.insts).filter(|i| matches!(i, Inst::SlotStore { slot, .. } if *slot == s_pair)).count();
        assert_eq!(stores_to_s_pair, 2, "escaped `s_pair` MUST keep BOTH SlotStores intact and never be shredded due to stale RPO:\n{}", crate::dump::text(&f));
        assert!(!f.slots[s_pair.index()].dead, "escaped `s_pair` must remain live!");
    }

    /// Wave 122 (`#3278`): `hashbrown-0.17.2` / `foldhash` `u128` mixed-width SROA:
    /// All 4 `Ty::I128` <-> `Ty::I64` slot patterns (`2×I64 -> I128`, `I128 -> 2×I64`, `I128 -> lo I64 only`,
    /// `I128 -> hi I64 only`) must decompose into `2×I64` scalar slots and promote to pure SSA registers via
    /// `mem2reg`, leaving ZERO live stack slots and ZERO `SlotLoad`/`SlotStore` instructions!
    #[test]
    fn sroa_decomposes_i128_mixed_width_foldhash_slots() {
        let mut f = SsaFn::new(0, "foldhash_i128".into());
        let b0 = f.new_block();
        let s_init = f.new_slot(16, 16, 0); // 2×I64 store -> I128 load
        let s_zext = f.new_slot(16, 16, 16); // I128 store -> 2×I64 load
        let s_lo = f.new_slot(16, 16, 32); // I128 store -> lo I64 load only
        let s_hi = f.new_slot(16, 16, 48); // I128 store -> hi I64 load only
        let [p_seed, p_key, c_zero] = new_vals(&mut f, Ty::I64);
        let [v_init128, v_key128] = new_vals(&mut f, Ty::I128);
        let [v_klo, v_khi] = new_vals(&mut f, Ty::I64);
        let [v_or128, v_prod128] = new_vals(&mut f, Ty::I128);
        let [v_lo, v_hi, v_res, v_mix] = new_vals(&mut f, Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::I64, p_seed), (AbiReg::Gpr(1), Ty::I64, p_key)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p_seed, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: p_key, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: c_zero, ty: Ty::I64, val: 0 },
            Inst::SlotStore { ty: Ty::I64, slot: s_init, off: 0, val: p_seed },
            Inst::SlotStore { ty: Ty::I64, slot: s_init, off: 8, val: c_zero },
            Inst::SlotLoad { dst: v_init128, ty: Ty::I128, slot: s_init, off: 0 },
            Inst::ZExt { dst: v_key128, dst_ty: Ty::I128, src_ty: Ty::I64, src: p_key },
            Inst::SlotStore { ty: Ty::I128, slot: s_zext, off: 0, val: v_key128 },
            Inst::SlotLoad { dst: v_klo, ty: Ty::I64, slot: s_zext, off: 0 },
            Inst::SlotLoad { dst: v_khi, ty: Ty::I64, slot: s_zext, off: 8 },
            Inst::IntBin { dst: v_or128, ty: Ty::I128, op: IntBinOp::Or, lhs: v_init128, rhs: v_key128 },
            Inst::IntBin { dst: v_prod128, ty: Ty::I128, op: IntBinOp::Mul, lhs: v_or128, rhs: v_key128 },
            Inst::SlotStore { ty: Ty::I128, slot: s_lo, off: 0, val: v_prod128 },
            Inst::SlotLoad { dst: v_lo, ty: Ty::I64, slot: s_lo, off: 0 },
            Inst::SlotStore { ty: Ty::I128, slot: s_hi, off: 0, val: v_prod128 },
            Inst::SlotLoad { dst: v_hi, ty: Ty::I64, slot: s_hi, off: 8 },
            Inst::IntBin { dst: v_mix, ty: Ty::I64, op: IntBinOp::Xor, lhs: v_lo, rhs: v_hi },
            Inst::IntBin { dst: v_res, ty: Ty::I64, op: IntBinOp::Xor, lhs: v_mix, rhs: v_klo },
            Inst::IntBin { dst: v_mix, ty: Ty::I64, op: IntBinOp::Xor, lhs: v_res, rhs: v_khi },
        ];
        let v_final = f.new_val(Ty::I64);
        f.blocks[b0.index()].insts.pop();
        f.blocks[b0.index()].insts.push(Inst::IntBin { dst: v_final, ty: Ty::I64, op: IntBinOp::Xor, lhs: v_res, rhs: v_khi });
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, v_final)]);
        f.verify().unwrap();
        assert!(run(&mut f) > 0, "SROA must decompose all 4 Ty::I128 mixed-width slots");
        f.verify().unwrap();
        assert!(crate::mem2reg::run(&mut f) > 0, "mem2reg must promote decomposed I64 slots");
        f.verify().unwrap();
        let remaining_slot_ops = f.blocks.iter().flat_map(|b| &b.insts).filter(|i| matches!(i, Inst::SlotLoad { .. } | Inst::SlotStore { .. } | Inst::StackAddr { .. })).count();
        assert_eq!(remaining_slot_ops, 0, "all Ty::I128 foldhash slots must promote with 0 stack ops:\n{}", crate::dump::text(&f) );
        assert!(f.slots.iter().all(|s| s.dead), "all stack slots must be dead");
    }

    /// Wave 122 (`#3274`/`#3276`): `blake3` `MSG_SCHEDULE` chained read-only `Rodata -> stack (896B) -> stack (128B)`
    /// copy elimination for BOTH dynamic (`PtrIdx(round, 7)`) and constant (`SlotCopy`) indexing!
    #[test]
    fn sroa_elides_chained_blake3_rodata_memcpy_static_and_dynamic() {
        let mut f = SsaFn::new(0, "blake3_rodata".into());
        let b0 = f.new_block();
        let (s_table, s_sched_dyn, s_sched_const) = (f.new_slot(896, 8, 0), f.new_slot(128, 8, 896), f.new_slot(128, 8, 1024));
        let [p_round, ro, a_table, p_row, a_sdyn] = new_vals(&mut f, Ty::Ptr);
        let [v_dyn0, v_const3, v_sum] = new_vals(&mut f, Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p_round)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p_round, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::GlobalAddr { dst: ro, kind: GlobalKind::Rodata(7) },
            Inst::StackAddr { dst: a_table, slot: s_table, off: 0 },
            Inst::MemCpy { dst: a_table, src: ro, len: 896 },
            Inst::PtrIdx { dst: p_row, base: a_table, idx: p_round, scale: 4 },
            Inst::StackAddr { dst: a_sdyn, slot: s_sched_dyn, off: 0 },
            Inst::MemCpy { dst: a_sdyn, src: p_row, len: 128 },
            Inst::SlotLoad { dst: v_dyn0, ty: Ty::I64, slot: s_sched_dyn, off: 0 },
            Inst::SlotCopy { dst_slot: s_sched_const, dst_off: 0, src_slot: s_table, src_off: 256, len: 128 },
            Inst::SlotLoad { dst: v_const3, ty: Ty::I64, slot: s_sched_const, off: 24 },
            Inst::IntBin { dst: v_sum, ty: Ty::I64, op: IntBinOp::Add, lhs: v_dyn0, rhs: v_const3 },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, v_sum)]);
        f.verify().unwrap();
        assert!(run(&mut f) > 0, "SROA must elide chained Rodata MemCpy/SlotCopy");
        f.verify().unwrap();
        let memcpys = f.blocks.iter().flat_map(|b| &b.insts).filter(|i| matches!(i, Inst::MemCpy { .. } | Inst::SlotCopy { .. } | Inst::SlotLoad { .. })).count();
        assert_eq!(memcpys, 0, "all 896B + 128B + 128B rodata copies and slot loads must vanish:\n{}", crate::dump::text(&f) );
        assert!(f.slots.iter().all(|s| s.dead), "all 3 temporary schedule slots must be dead");
    }

    /// Soundness guard for `elide_readonly_rodata_slot_copies`: NEVER elide when the slot is later mutated,
    /// its address escapes to a call, or a read is NOT dominated by the `MemCpy`.
    #[test]
    fn sroa_rodata_memcpy_elision_preserves_written_escaping_and_undominated_slots() {
        let mut f = SsaFn::new(0, "rodata_soundness".into());
        let [b0, b_then, b_merge] = new_blocks(&mut f);
        let (s_mut, s_esc, s_cond) = (f.new_slot(128, 8, 0), f.new_slot(128, 8, 128), f.new_slot(128, 8, 256));
        let (p_flag, p_v) = (f.new_val(Ty::I8), f.new_val(Ty::I64));
        let [ro, a_mut, a_esc, a_cond] = new_vals(&mut f, Ty::Ptr);
        let [r1, r2, sum] = new_vals(&mut f, Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::I8, p_flag), (AbiReg::Gpr(1), Ty::I64, p_v)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p_flag, ty: Ty::I8, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: p_v, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::GlobalAddr { dst: ro, kind: GlobalKind::Rodata(1) },
            Inst::StackAddr { dst: a_mut, slot: s_mut, off: 0 },
            Inst::MemCpy { dst: a_mut, src: ro, len: 128 },
            Inst::SlotStore { ty: Ty::I64, slot: s_mut, off: 16, val: p_v },
            Inst::StackAddr { dst: a_esc, slot: s_esc, off: 0 },
            Inst::MemCpy { dst: a_esc, src: ro, len: 128 },
            mk_call(CallTarget::Direct(42), vec![(AbiReg::Gpr(0), Ty::Ptr, a_esc)], vec![]),
        ];
        f.blocks[b0.index()].term = Terminator::BrIf { cond: p_flag, then_bb: b_then, else_bb: b_merge };
        f.blocks[b_then.index()].insts = vec![Inst::StackAddr { dst: a_cond, slot: s_cond, off: 0 }, Inst::MemCpy { dst: a_cond, src: ro, len: 128 }];
        f.blocks[b_then.index()].term = Terminator::Jump(b_merge);
        f.blocks[b_merge.index()].insts = vec![
            Inst::SlotLoad { dst: r1, ty: Ty::I64, slot: s_mut, off: 0 },
            Inst::SlotLoad { dst: r2, ty: Ty::I64, slot: s_cond, off: 0 },
            Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: r1, rhs: r2 },
        ];
        f.blocks[b_merge.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);
        f.verify().unwrap();
        let _ = run(&mut f);
        f.verify().unwrap();
        let memcpys = f.blocks.iter().flat_map(|b| &b.insts).filter(|i| matches!(i, Inst::MemCpy { .. })).count();
        assert_eq!(memcpys, 3, "all 3 non-readonly/escaping/undominated MemCpys must be preserved:\n{}", crate::dump::text(&f) );
    }

    #[test]
    fn sroa_dissolves_vsimd_dead_tc_stack_frame_and_preserves_escaping_ptridx() {
        let mut f = SsaFn::new(0, "_vsimd_unified_and_v128".into());
        let s0 = f.new_slot(3776, 16, 0);
        let [b0, b_v256, b_v128] = new_blocks(&mut f);
        let (p0, p1, p2, p3) = (f.new_val(Ty::I64), f.new_val(Ty::I64), f.new_val(Ty::I64), f.new_val(Ty::I64));
        let [c_false, f1, f2, cond] = new_vals(&mut f, Ty::I8);
        f.params = vec![(AbiReg::Gpr(0), Ty::I64, p0), (AbiReg::Gpr(1), Ty::I64, p1), (AbiReg::Gpr(2), Ty::I64, p2), (AbiReg::Gpr(3), Ty::I64, p3)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p0, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: p1, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: p2, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: p3, ty: Ty::I64, reg: AbiReg::Gpr(3) },
            Inst::SlotStore { ty: Ty::I64, slot: s0, off: 0, val: p0 },
            Inst::SlotStore { ty: Ty::I64, slot: s0, off: 8, val: p1 },
            Inst::SlotStore { ty: Ty::I64, slot: s0, off: 16, val: p2 },
            Inst::SlotStore { ty: Ty::I64, slot: s0, off: 24, val: p3 },
            Inst::Const { dst: c_false, ty: Ty::I8, val: 0 },
            Inst::SlotStore { ty: Ty::I8, slot: s0, off: 65, val: c_false },
            Inst::SlotLoad { dst: f1, ty: Ty::I8, slot: s0, off: 65 },
            Inst::SlotStore { ty: Ty::I8, slot: s0, off: 64, val: f1 },
            Inst::SlotLoad { dst: f2, ty: Ty::I8, slot: s0, off: 64 },
            Inst::SlotStore { ty: Ty::I8, slot: s0, off: 66, val: f2 },
            Inst::SlotLoad { dst: cond, ty: Ty::I8, slot: s0, off: 66 },
        ];
        f.blocks[b0.index()].term = Terminator::BrIf { cond, then_bb: b_v256, else_bb: b_v128 };
        let [sa_dead, ld_ptr] = new_vals(&mut f, Ty::Ptr);
        let (idx_k, stepped, r_dead) = (f.new_val(Ty::I64), f.new_val(Ty::Ptr), f.new_val(Ty::I64));
        f.blocks[b_v256.index()].insts = vec![
            Inst::StackAddr { dst: sa_dead, slot: s0, off: 0 },
            Inst::SlotStore { ty: Ty::Ptr, slot: s0, off: 272, val: sa_dead },
            Inst::SlotLoad { dst: ld_ptr, ty: Ty::Ptr, slot: s0, off: 272 },
            Inst::Const { dst: idx_k, ty: Ty::I64, val: 1 },
            Inst::PtrIdx { dst: stepped, base: ld_ptr, idx: idx_k, scale: 4 },
            Inst::SlotStore { ty: Ty::Ptr, slot: s0, off: 280, val: stepped },
            Inst::SlotLoad { dst: r_dead, ty: Ty::I64, slot: s0, off: 0 },
        ];
        f.blocks[b_v256.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r_dead), (AbiReg::Gpr(1), Ty::I64, r_dead)]);
        let [sa_a, sa_b] = new_vals(&mut f, Ty::Ptr);
        let (a0, a1, b0v, b1v, o0, o1) = (f.new_val(Ty::I64), f.new_val(Ty::I64), f.new_val(Ty::I64), f.new_val(Ty::I64), f.new_val(Ty::I64), f.new_val(Ty::I64));
        f.blocks[b_v128.index()].insts = vec![
            Inst::StackAddr { dst: sa_a, slot: s0, off: 0 },
            Inst::SlotStore { ty: Ty::Ptr, slot: s0, off: 2688, val: sa_a },
            Inst::StackAddr { dst: sa_b, slot: s0, off: 16 },
            Inst::SlotStore { ty: Ty::Ptr, slot: s0, off: 2704, val: sa_b },
            Inst::SlotLoad { dst: a0, ty: Ty::I64, slot: s0, off: 0 },
            Inst::SlotLoad { dst: a1, ty: Ty::I64, slot: s0, off: 8 },
            Inst::SlotLoad { dst: b0v, ty: Ty::I64, slot: s0, off: 16 },
            Inst::SlotLoad { dst: b1v, ty: Ty::I64, slot: s0, off: 24 },
            Inst::IntBin { dst: o0, ty: Ty::I64, op: IntBinOp::And, lhs: a0, rhs: b0v },
            Inst::IntBin { dst: o1, ty: Ty::I64, op: IntBinOp::And, lhs: a1, rhs: b1v },
        ];
        f.blocks[b_v128.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, o0), (AbiReg::Gpr(1), Ty::I64, o1)]);
        f.verify().unwrap();
        let p = run(&mut f);
        assert!(p > 0, "SROA must dissolve dead tc(&a) StackAddrs and split s0");
        crate::mem2reg::run(&mut f);
        crate::sccp::run(&mut f);
        crate::gvn::run(&mut f, 3);
        f.verify().unwrap();
        let live_slots = f.slots.iter().filter(|s| !s.dead).count();
        let stack_addrs = f.blocks.iter().flat_map(|b| &b.insts).filter(|i| matches!(i, Inst::StackAddr { .. })).count();
        let total_insts: usize = f.blocks.iter().map(|b| b.insts.len()).sum();
        assert_eq!(live_slots, 0, "3776B vsimd frame must vanish to 0 live slots:\n{}", crate::dump::text(&f));
        assert_eq!(stack_addrs, 0, "all dead tc(&a) StackAddrs must vanish:\n{}", crate::dump::text(&f));
        assert_eq!(f.blocks.len(), 1, "dead V256 branch must fold pre-inline:\n{}", crate::dump::text(&f));
        assert!(total_insts <= 6, "must collapse to 4 Params + 2 Ands (got {total_insts}):\n{}", crate::dump::text(&f));
        let mut g = SsaFn::new(1, "_escaping_neg_ptridx_guard".into());
        let sg = g.new_slot(32, 8, 0);
        let gb = g.new_block();
        let (val_in, neg_idx) = (g.new_val(Ty::I64), g.new_val(Ty::I64));
        let (sa16, p_ld, p_neg, out_v) = (g.new_val(Ty::Ptr), g.new_val(Ty::Ptr), g.new_val(Ty::Ptr), g.new_val(Ty::I64));
        g.params = vec![(AbiReg::Gpr(0), Ty::I64, val_in), (AbiReg::Gpr(1), Ty::I64, neg_idx)];
        g.blocks[gb.index()].insts = vec![
            Inst::Param { dst: val_in, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: neg_idx, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::SlotStore { ty: Ty::I64, slot: sg, off: 0, val: val_in },
            Inst::StackAddr { dst: sa16, slot: sg, off: 16 },
            Inst::SlotStore { ty: Ty::Ptr, slot: sg, off: 24, val: sa16 },
            Inst::SlotLoad { dst: p_ld, ty: Ty::Ptr, slot: sg, off: 24 },
            Inst::PtrIdx { dst: p_neg, base: p_ld, idx: neg_idx, scale: 3 },
            Inst::Load { dst: out_v, ty: Ty::I64, ptr: p_neg, off: 0 },
        ];
        g.blocks[gb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out_v)]);
        g.verify().unwrap();
        let _ = run(&mut g);
        g.verify().unwrap();
        assert!(g.blocks[gb.index()] .insts .iter() .any(|i| matches!(i, Inst::SlotStore { slot, off: 0, .. } if *slot == sg)), "SlotStore at off=0 reachable via escaping negative PtrIdx must NOT be deleted:\n{}", crate::dump::text(&g));
    }

    /// Wave 125 (`#3560` #6/#8, `#3564` #2): Exact `provide_extern::generics_of` / `Ty::decode` decoder-cursor
    /// shadow-register promotion test + `lpad` writeback soundness + capture rejection + 1-round termination!
    #[test]
    fn wave125_promote_uncaptured_escaped_decoder_cursor_and_lpad_soundness() {
        let mut ca_nc = FnAttrs::default();
        ca_nc.no_capture = 1 << 0;
        let ca_cap = FnAttrs::default();
        let attrs = vec![FnAttrs::default(), ca_nc, ca_cap];
        let build_decoder = |callee_id: u32, with_lpad: bool| -> (SsaFn, SlotId, BlockId, BlockId, BlockId) {
            let mut f = SsaFn::new(0, "_w125_generics_of_cursor".into());
            let [b_entry, b_slow1, b_join1, b_slow2, b_join2, b_after_call, b_lpad] = new_blocks(&mut f);
            let s_ctx = f.new_slot(64, 8, 0);
            let p0 = f.new_val(Ty::Ptr);
            let [cond, c1, c0] = new_vals(&mut f, Ty::I64);
            let ctx_addr = f.new_val(Ty::Ptr);
            let [cur0, cur1, cur2, cur3, cur4, cur5, cur6, cur_end] = new_vals(&mut f, Ty::I64);
            let lp_addr = f.new_val(Ty::Ptr);
            f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p0), (AbiReg::Gpr(1), Ty::I64, cond)];
            f.blocks[b_entry.index()].insts = vec![
                Inst::Param { dst: p0, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: cond, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Const { dst: c1, ty: Ty::I64, val: 1 },
                Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
                Inst::StackAddr { dst: ctx_addr, slot: s_ctx, off: 0 },
                Inst::SlotStore { ty: Ty::I64, slot: s_ctx, off: 8, val: c0 },
                Inst::SlotLoad { dst: cur0, ty: Ty::I64, slot: s_ctx, off: 8 },
                Inst::IntBin { dst: cur1, ty: Ty::I64, op: IntBinOp::Add, lhs: cur0, rhs: c1 },
                Inst::SlotStore { ty: Ty::I64, slot: s_ctx, off: 8, val: cur1 },
            ];
            f.blocks[b_entry.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Ne, lhs: cond, imm: 0, then_bb: b_slow1, else_bb: b_join1 };
            f.blocks[b_slow1.index()].insts = vec![
                Inst::SlotLoad { dst: cur2, ty: Ty::I64, slot: s_ctx, off: 8 },
                Inst::IntBin { dst: cur3, ty: Ty::I64, op: IntBinOp::Add, lhs: cur2, rhs: c1 },
                Inst::SlotStore { ty: Ty::I64, slot: s_ctx, off: 8, val: cur3 },
            ];
            f.blocks[b_slow1.index()].term = Terminator::Jump(b_join1);
            f.blocks[b_join1.index()].insts = vec![
                Inst::SlotLoad { dst: cur4, ty: Ty::I64, slot: s_ctx, off: 8 },
                Inst::IntBin { dst: cur5, ty: Ty::I64, op: IntBinOp::Add, lhs: cur4, rhs: c1 },
                Inst::SlotStore { ty: Ty::I64, slot: s_ctx, off: 8, val: cur5 },
            ];
            f.blocks[b_join1.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Ne, lhs: cond, imm: 1, then_bb: b_slow2, else_bb: b_join2 };
            f.blocks[b_slow2.index()].insts = vec![Inst::SlotLoad { dst: cur6, ty: Ty::I64, slot: s_ctx, off: 8 }, Inst::SlotStore { ty: Ty::I64, slot: s_ctx, off: 8, val: cur6 }];
            f.blocks[b_slow2.index()].term = Terminator::Jump(b_join2);
            f.blocks[b_join2.index()].insts = vec![Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(callee_id),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, ctx_addr)],
                rets: vec![],
                lpad: with_lpad.then_some(b_lpad),
                lpad_catch: false,
            }))];
            f.blocks[b_join2.index()].term = Terminator::Jump(b_after_call);
            f.blocks[b_after_call.index()].insts = vec![Inst::SlotLoad { dst: cur_end, ty: Ty::I64, slot: s_ctx, off: 8 }];
            f.blocks[b_after_call.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, cur_end)]);
            f.blocks[b_lpad.index()].insts = vec![Inst::StackAddr { dst: lp_addr, slot: s_ctx, off: 0 }, mk_call(CallTarget::Direct(2), vec![(AbiReg::Gpr(0), Ty::Ptr, lp_addr)], vec![])];
            f.blocks[b_lpad.index()].term = Terminator::Trap;
            (f, s_ctx, b_join1, b_join2, b_lpad)
        };
        let (mut f, s_ctx, b_join1, b_join2, b_lpad) = build_decoder(1, true);
        f.verify().unwrap();
        let p1 = run_with_attrs(&mut f, Some(&attrs));
        assert!(p1 > 0, "must shadow-promote hot cursor field on uncaptured escaped struct");
        let _ = crate::mem2reg::run(&mut f);
        f.verify().unwrap();
        assert!(
            !f.blocks[b_join1.index()]
                .insts
                .iter()
                .any(|i| matches!(i, Inst::SlotLoad { slot, off: 8, .. } | Inst::SlotStore { slot, off: 8, .. } if *slot == s_ctx)),
            "b_join1 must have ZERO [s_ctx + 8] stack loads/stores after shadow promotion + mem2reg:\n{}",
            crate::dump::text(&f)
        );
        let j2 = &f.blocks[b_join2.index()].insts;
        let call_pos = j2.iter().position(|i| matches!(i, Inst::Call(_))).unwrap();
        assert!(j2[..call_pos].iter().any(|i| matches!(i, Inst::SlotStore { slot, off: 8, .. } if *slot == s_ctx)), "must write back cursor to [s_ctx + 8] BEFORE Call(decode, &s_ctx):\n{}", crate::dump::text(&f));
        assert!(f.blocks[b_lpad.index()].phis.is_empty(), "unwind-only lpad must never receive shadow Phi nodes:\n{}", crate::dump::text(&f) );
        let p2 = run_with_attrs(&mut f, Some(&attrs));
        assert_eq!(p2, 0, "Round 2 of sroa::run_with_attrs must terminate cleanly with 0:\n{}", crate::dump::text(&f));
        let (mut f_cap, s_cap, b_join1_cap, _, _) = build_decoder(2, false);
        f_cap.verify().unwrap();
        let _ = run_with_attrs(&mut f_cap, Some(&attrs));
        let _ = crate::mem2reg::run(&mut f_cap);
        f_cap.verify().unwrap();
        assert!(f_cap.blocks[b_join1_cap.index()] .insts .iter() .any(|i| matches!(i, Inst::SlotLoad { slot, off: 8, .. } if *slot == s_cap)), "capturing callee MUST block shadow-promotion of [s_cap + 8]:\n{}", crate::dump::text(&f_cap));
    }

    /// Wave 126 (`#3611`): Verifies monolithic `SlotId(0)` shadow promotion with:
    /// 1. Mixed `Ty::Ptr` loads + `Ty::I64` stores on the same 8-byte cursor `[s + 8]`,
    /// 2. Cold diverging `panic_fmt` block (`!reach_normal_exit`, `Terminator::Trap`) capturing `&s[0]`
    ///    without poisoning hot normal-path promotion (while still writing back `[s + 8]` before `panic_fmt`!),
    /// 3. Higher-offset captured object `[s + 32]` (`slot_min_cap == 32`) allowing `[s + 8]` (`16 <= 32`)
    ///    to promote while soundly blocking `[s + 40]` (`48 > 32`), plus guaranteed 1-round termination!
    #[test]
    fn wave126_shadow_promote_mixed_ptr_i64_cold_panic_and_subrange_min_cap() {
        let mut ca_nc = FnAttrs::default();
        ca_nc.no_capture = 1 << 0;
        let ca_cap = FnAttrs::default();
        let attrs = vec![FnAttrs::default(), ca_nc, ca_cap];
        let mut f = SsaFn::new(0, "_w126_monolithic_decoder_cursor".into());
        let [b_entry, b_panic, b_slow, b_join, b_after] = new_blocks(&mut f);
        f.blocks[b_panic.index()].is_cold = true;
        let s = f.new_slot(64, 8, 0);
        let (p_in, cond) = (f.new_val(Ty::Ptr), f.new_val(Ty::I64));
        let [p_dec, p_hi, p_pan] = new_vals(&mut f, Ty::Ptr);
        let (c1, cur0) = (f.new_val(Ty::I64), f.new_val(Ty::Ptr));
        let [cur0_i, cur1] = new_vals(&mut f, Ty::I64);
        let cur2 = f.new_val(Ty::Ptr);
        let [cur2_i, cur3] = new_vals(&mut f, Ty::I64);
        let cur4 = f.new_val(Ty::Ptr);
        let [hi0, hi1, hi2, hi3] = new_vals(&mut f, Ty::I64);
        let cur_end = f.new_val(Ty::Ptr);
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p_in), (AbiReg::Gpr(1), Ty::I64, cond)];
        f.blocks[b_entry.index()].insts = vec![
            Inst::Param { dst: p_in, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: cond, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: c1, ty: Ty::I64, val: 1 },
            Inst::StackAddr { dst: p_dec, slot: s, off: 0 },
            Inst::StackAddr { dst: p_hi, slot: s, off: 32 },
            Inst::SlotStore { ty: Ty::Ptr, slot: s, off: 8, val: p_in },
            Inst::SlotLoad { dst: cur0, ty: Ty::Ptr, slot: s, off: 8 },
            Inst::Bitcast { dst: cur0_i, dst_ty: Ty::I64, src: cur0 },
            Inst::IntBin { dst: cur1, ty: Ty::I64, op: IntBinOp::Add, lhs: cur0_i, rhs: c1 },
            Inst::SlotStore { ty: Ty::I64, slot: s, off: 8, val: cur1 },
            Inst::SlotStore { ty: Ty::I64, slot: s, off: 40, val: cond },
            Inst::SlotLoad { dst: hi0, ty: Ty::I64, slot: s, off: 40 },
            Inst::IntBin { dst: hi1, ty: Ty::I64, op: IntBinOp::Add, lhs: hi0, rhs: c1 },
            Inst::SlotStore { ty: Ty::I64, slot: s, off: 40, val: hi1 },
        ];
        f.blocks[b_entry.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: cond, imm: 99, then_bb: b_panic, else_bb: b_slow };
        f.blocks[b_panic.index()].insts = vec![
            Inst::StackAddr { dst: p_pan, slot: s, off: 0 },
            Inst::SlotStore { ty: Ty::Ptr, slot: s, off: 16, val: p_pan },
            mk_call(CallTarget::Direct(2), vec![(AbiReg::Gpr(0), Ty::Ptr, p_pan)], vec![]),
        ];
        f.blocks[b_panic.index()].term = Terminator::Trap;
        f.blocks[b_slow.index()].insts = vec![
            Inst::SlotLoad { dst: cur2, ty: Ty::Ptr, slot: s, off: 8 },
            Inst::Bitcast { dst: cur2_i, dst_ty: Ty::I64, src: cur2 },
            Inst::IntBin { dst: cur3, ty: Ty::I64, op: IntBinOp::Add, lhs: cur2_i, rhs: c1 },
            Inst::SlotStore { ty: Ty::I64, slot: s, off: 8, val: cur3 },
            Inst::SlotLoad { dst: hi2, ty: Ty::I64, slot: s, off: 40 },
            Inst::IntBin { dst: hi3, ty: Ty::I64, op: IntBinOp::Add, lhs: hi2, rhs: c1 },
            Inst::SlotStore { ty: Ty::I64, slot: s, off: 40, val: hi3 },
        ];
        f.blocks[b_slow.index()].term = Terminator::Jump(b_join);
        f.blocks[b_join.index()].insts = vec![
            Inst::SlotLoad { dst: cur4, ty: Ty::Ptr, slot: s, off: 8 },
            Inst::SlotStore { ty: Ty::Ptr, slot: s, off: 8, val: cur4 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1), // no_capture(0) on [0..32)
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_dec)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2), // capturing on [32..64)
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_hi)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f.blocks[b_join.index()].term = Terminator::Jump(b_after);
        f.blocks[b_after.index()].insts = vec![Inst::SlotLoad { dst: cur_end, ty: Ty::Ptr, slot: s, off: 8 }];
        f.blocks[b_after.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, cur_end)]);
        f.verify().unwrap();
        let p1 = run_with_attrs(&mut f, Some(&attrs));
        assert!(p1 > 0, "mixed Ptr/I64 cursor at [s+8] below min_cap=32 with cold panic_fmt MUST promote");
        let _ = crate::mem2reg::run(&mut f);
        f.verify().unwrap();
        assert!(
            !f.blocks[b_slow.index()]
                .insts
                .iter()
                .any(|i| matches!(i, Inst::SlotLoad { slot, off: 8, .. } | Inst::SlotStore { slot, off: 8, .. } if *slot == s)),
            "b_slow must have ZERO [s + 8] stack ops after mixed Ptr/I64 shadow promotion:\n{}",
            crate::dump::text(&f)
        );
        let pan_insts = &f.blocks[b_panic.index()].insts;
        let pan_call = pan_insts.iter().position(|i| matches!(i, Inst::Call(_))).unwrap();
        assert!(pan_insts[..pan_call].iter().any(|i| matches!(i, Inst::SlotStore { slot, off: 8, .. } if *slot == s)), "b_panic must write back [s + 8] BEFORE panic_fmt:\n{}", crate::dump::text(&f));
        assert!(f.blocks[b_slow.index()] .insts .iter() .any(|i| matches!(i, Inst::SlotLoad { slot, off: 40, .. } if *slot == s)), "captured upper field [s + 40] above min_cap=32 MUST NOT be shadow-promoted:\n{}", crate::dump::text(&f));
        let p2 = run_with_attrs(&mut f, Some(&attrs));
        assert_eq!(p2, 0, "Round 2 must terminate cleanly with 0:\n{}", crate::dump::text(&f));
    }

    /// Wave 127 (`#3636` `crossbeam-channel` `ready::timeout` P0 SIGABRT):
    /// 1. When an unwinding `Call` (`lpad.is_some()`) on an upper subrange (`StackAddr(s, 40)`) needs a post-call
    ///    reload for a lower field `[s + 0]` (because callee has unknown `arg_write_max_bytes`), AND its normal
    ///    continuation `b_merge` has `pred_cnt > 1` (e.g. `b_entry -> b_merge` bypasses the cold `b_grow -> b_merge`
    ///    call!), Phase 5 MUST reject `[s + 0]` instead of prepending a deferred reload into `b_merge` (which would
    ///    clobber the shadow slot with uninitialized stack memory along the `b_entry -> b_merge` edge!).
    /// 2. When `v_p = StackAddr(s, 0)` is hoisted into a dominating normal block and used inside an `lpad` block
    ///    (with NO local `StackAddr` inside the `lpad`), `slot_used_in_lpad[s]` MUST still be `true` so every
    ///    unwinding call writes back the shadow slot before calling!
    #[test]
    fn wave127_shadow_promote_rejects_multipred_lpad_reload_and_tracks_hoisted_lpad_use() {
        let mut nc_unknown = FnAttrs::default();
        nc_unknown.no_capture = 1;
        let opaque = FnAttrs::default();
        let mut nc_ro = FnAttrs::default();
        nc_ro.no_capture = 1;
        nc_ro.arg_readonly = 1;
        let attrs = vec![FnAttrs::default(), nc_unknown, opaque, nc_ro];
        {
            let mut f = SsaFn::new(0, "cb_multipred_lpad_reload".into());
            let s = f.new_slot(80, 16, 0);
            f.slots[s.index()].escaped = true;
            let [b_entry, b_grow, b_merge, b_lpad] = new_blocks(&mut f);
            let [cond, c4, c1] = new_vals(&mut f, Ty::I64);
            let [p0, p40] = new_vals(&mut f, Ty::Ptr);
            let [v1, v2, v3, v4, v_ret] = new_vals(&mut f, Ty::I64);
            let exn = f.new_val(Ty::Ptr);
            f.params.push((AbiReg::Gpr(0), Ty::I64, cond));
            f.blocks[b_entry.index()].insts = vec![
                Inst::Param { dst: cond, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Const { dst: c4, ty: Ty::I64, val: 4 },
                Inst::Const { dst: c1, ty: Ty::I64, val: 1 },
                Inst::StackAddr { dst: p0, slot: s, off: 0 },
                Inst::StackAddr { dst: p40, slot: s, off: 40 },
                Inst::SlotStore { ty: Ty::I64, slot: s, off: 0, val: c4 },
                Inst::SlotLoad { dst: v1, ty: Ty::I64, slot: s, off: 0 },
                Inst::IntBin { dst: v2, ty: Ty::I64, op: IntBinOp::Add, lhs: v1, rhs: c1 },
                Inst::SlotStore { ty: Ty::I64, slot: s, off: 0, val: v2 },
                Inst::SlotLoad { dst: v3, ty: Ty::I64, slot: s, off: 0 },
                Inst::IntBin { dst: v4, ty: Ty::I64, op: IntBinOp::Add, lhs: v3, rhs: c1 },
                Inst::SlotStore { ty: Ty::I64, slot: s, off: 0, val: v4 },
            ];
            f.blocks[b_entry.index()].term = Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Ne, lhs: cond, imm: 0, then_bb: b_merge, else_bb: b_grow };
            f.blocks[b_grow.index()].is_cold = true;
            f.blocks[b_grow.index()].insts = vec![mk_call_lp(CallTarget::Direct(1), vec![(AbiReg::Gpr(0), Ty::Ptr, p40)], vec![], b_lpad, false)];
            f.blocks[b_grow.index()].term = Terminator::Jump(b_merge);
            f.blocks[b_merge.index()].insts = vec![Inst::SlotLoad { dst: v_ret, ty: Ty::I64, slot: s, off: 0 }];
            f.blocks[b_merge.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, v_ret)]);
            f.blocks[b_lpad.index()].is_cold = true;
            f.blocks[b_lpad.index()].insts = vec![Inst::Param { dst: exn, ty: Ty::Ptr, reg: AbiReg::Gpr(0) }, mk_call(CallTarget::Direct(2), vec![(AbiReg::Gpr(0), Ty::Ptr, p0)], vec![])];
            f.blocks[b_lpad.index()].term = Terminator::Trap;
            f.verify().unwrap();
            let p1 = run_with_attrs(&mut f, Some(&attrs));
            f.verify().unwrap();
            assert_eq!(p1, 0, "multi-pred lpad continuation block must reject shadow promotion of [s + 0]:\n{}", crate::dump::text(&f) );
            assert!(f.blocks[b_entry.index()] .insts .iter() .any(|i| matches!(i, Inst::SlotStore { slot, off: 0, .. } if *slot == s)), "b_entry must keep direct SlotStore(s, 0):\n{}", crate::dump::text(&f));
        }
        {
            let mut f = SsaFn::new(0, "hoisted_lpad_ptr_writeback".into());
            let s = f.new_slot(32, 16, 0);
            f.slots[s.index()].escaped = true;
            let [b_entry, b_cont, b_lpad] = new_blocks(&mut f);
            let [x, c1] = new_vals(&mut f, Ty::I64);
            let p0 = f.new_val(Ty::Ptr);
            let [v1, v2, v3, v4, v_end] = new_vals(&mut f, Ty::I64);
            let exn = f.new_val(Ty::Ptr);
            f.params.push((AbiReg::Gpr(0), Ty::I64, x));
            f.blocks[b_entry.index()].insts = vec![
                Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Const { dst: c1, ty: Ty::I64, val: 1 },
                Inst::StackAddr { dst: p0, slot: s, off: 0 }, // hoisted out of `b_lpad`!
                Inst::SlotStore { ty: Ty::I64, slot: s, off: 0, val: x },
                Inst::SlotLoad { dst: v1, ty: Ty::I64, slot: s, off: 0 },
                Inst::IntBin { dst: v2, ty: Ty::I64, op: IntBinOp::Add, lhs: v1, rhs: c1 },
                Inst::SlotStore { ty: Ty::I64, slot: s, off: 0, val: v2 },
                Inst::SlotLoad { dst: v3, ty: Ty::I64, slot: s, off: 0 },
                Inst::IntBin { dst: v4, ty: Ty::I64, op: IntBinOp::Add, lhs: v3, rhs: c1 },
                Inst::SlotStore { ty: Ty::I64, slot: s, off: 0, val: v4 },
                mk_call_lp(CallTarget::Direct(3), vec![], vec![], b_lpad, false),
            ];
            f.blocks[b_entry.index()].term = Terminator::Jump(b_cont);
            f.blocks[b_cont.index()].insts = vec![Inst::SlotLoad { dst: v_end, ty: Ty::I64, slot: s, off: 0 }];
            f.blocks[b_cont.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, v_end)]);
            f.blocks[b_lpad.index()].is_cold = true;
            f.blocks[b_lpad.index()].insts = vec![Inst::Param { dst: exn, ty: Ty::Ptr, reg: AbiReg::Gpr(0) }, mk_call(CallTarget::Direct(2), vec![(AbiReg::Gpr(0), Ty::Ptr, p0)], vec![])];
            f.blocks[b_lpad.index()].term = Terminator::Trap;
            f.verify().unwrap();
            let p1 = run_with_attrs(&mut f, Some(&attrs));
            assert!(p1 > 0, "single-pred unwinding call with hoisted lpad use should still promote");
            let _ = crate::mem2reg::run(&mut f);
            f.verify().unwrap();
            let ent = &f.blocks[b_entry.index()].insts;
            let call_pos = ent.iter().position(|i| matches!(i, Inst::Call(_))).unwrap();
            assert!(ent[..call_pos].iter().any(|i| matches!(i, Inst::SlotStore { slot, off: 0, .. } if *slot == s)), "b_entry must write back [s + 0] before unwinding call when lpad uses hoisted StackAddr:\n{}", crate::dump::text(&f));
        }
    }

    /// Wave 128: Unaligned non-escaping `Result<[u8; N], TryFromSliceError>` slots (from `SerializedDepGraph::decode`,
    /// `NodeInfo::encode`, and `DepGraphData::try_mark_previous_green`) must decompose via unaligned `plan_sroa_chunks`
    /// without alignment fragmentation, promote to 0 stack slots, and constant-fold their `Ok` (`0`) tag check!
    #[test]
    fn wave128_unaligned_result_try_into_slots_promote_to_zero_stack_bytes() {
        {
            let mut f = SsaFn::new(0, "w128_res7".into());
            let b0 = f.new_block();
            let s = f.new_slot(8, 8, u32::MAX);
            let (a, b, c) = (f.new_val(Ty::I32), f.new_val(Ty::I16), f.new_val(Ty::I8));
            f.params.extend([(AbiReg::Gpr(0), Ty::I32, a), (AbiReg::Gpr(1), Ty::I16, b), (AbiReg::Gpr(2), Ty::I8, c)]);
            let z0 = f.new_val(Ty::I8);
            let [w, tag, pay, out] = new_vals(&mut f, Ty::I64);
            f.blocks[b0.index()].insts = vec![
                Inst::Param { dst: a, ty: Ty::I32, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: b, ty: Ty::I16, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: c, ty: Ty::I8, reg: AbiReg::Gpr(2) },
                Inst::Const { dst: z0, ty: Ty::I8, val: 0 },
                Inst::SlotStore { ty: Ty::I32, slot: s, off: 1, val: a },
                Inst::SlotStore { ty: Ty::I16, slot: s, off: 5, val: b },
                Inst::SlotStore { ty: Ty::I8, slot: s, off: 7, val: c },
                Inst::SlotStore { ty: Ty::I8, slot: s, off: 0, val: z0 },
                Inst::SlotLoad { dst: w, ty: Ty::I64, slot: s, off: 0 },
                Inst::IntBinImm { dst: tag, ty: Ty::I64, op: IntBinOp::And, lhs: w, imm: 0xFF },
                Inst::IntBinImm { dst: pay, ty: Ty::I64, op: IntBinOp::LShr, lhs: w, imm: 8 },
                Inst::IntBin { dst: out, ty: Ty::I64, op: IntBinOp::Add, lhs: tag, rhs: pay },
            ];
            f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);
            assert!(run(&mut f) > 0, "Case A must decompose odd-offset Result<[u8; 7]> slot");
            crate::mem2reg::run(&mut f);
            crate::gvn::run(&mut f, 3);
            f.verify().unwrap();
            assert!(!f.blocks[0].insts.iter().any(|i| matches!(i, Inst::SlotLoad { .. } | Inst::SlotStore { .. })), "Case A must promote to 0 stack ops:\n{}", crate::dump::text(&f));
            assert!(f.slots.iter().all(|sl| sl.dead), "Case A must leave 0 live stack slots");
        }
        {
            let mut f = SsaFn::new(1, "w128_res4".into());
            let [b0, b_ok, b_panic] = new_blocks(&mut f);
            let s = f.new_slot(8, 8, u32::MAX);
            let (b_0, w_1, b_3) = (f.new_val(Ty::I8), f.new_val(Ty::I16), f.new_val(Ty::I8));
            f.params.extend([(AbiReg::Gpr(0), Ty::I8, b_0), (AbiReg::Gpr(1), Ty::I16, w_1), (AbiReg::Gpr(2), Ty::I8, b_3)]);
            let [z64, w, tag] = new_vals(&mut f, Ty::I64);
            let (is_err, pay) = (f.new_val(Ty::I8), f.new_val(Ty::I64));
            f.blocks[b0.index()].insts = vec![
                Inst::Param { dst: b_0, ty: Ty::I8, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: w_1, ty: Ty::I16, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: b_3, ty: Ty::I8, reg: AbiReg::Gpr(2) },
                Inst::Const { dst: z64, ty: Ty::I64, val: 0 },
                Inst::SlotStore { ty: Ty::I64, slot: s, off: 0, val: z64 },
                Inst::SlotStore { ty: Ty::I8, slot: s, off: 1, val: b_0 },
                Inst::SlotStore { ty: Ty::I16, slot: s, off: 2, val: w_1 },
                Inst::SlotStore { ty: Ty::I8, slot: s, off: 4, val: b_3 },
                Inst::SlotLoad { dst: w, ty: Ty::I64, slot: s, off: 0 },
                Inst::IntBinImm { dst: tag, ty: Ty::I64, op: IntBinOp::And, lhs: w, imm: 0xFF },
                Inst::ICmpImm { dst: is_err, ty: Ty::I64, op: ICmpOp::Ne, lhs: tag, imm: 0 },
            ];
            f.blocks[b0.index()].term = Terminator::BrIf { cond: is_err, then_bb: b_panic, else_bb: b_ok };
            f.blocks[b_panic.index()].term = Terminator::Trap;
            f.blocks[b_ok.index()].insts = vec![Inst::IntBinImm { dst: pay, ty: Ty::I64, op: IntBinOp::LShr, lhs: w, imm: 8 }];
            f.blocks[b_ok.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, pay)]);
            assert!(run(&mut f) > 0, "Case B must decompose span-6 Result<[u8; 4]> slot");
            crate::mem2reg::run(&mut f);
            crate::sccp::run(&mut f);
            crate::gvn::run(&mut f, 3);
            f.verify().unwrap();
            assert!(!f.blocks .iter() .flat_map(|b| &b.insts) .any(|i| matches!(i, Inst::SlotLoad { .. } | Inst::SlotStore { .. })), "Case B must promote to 0 stack ops:\n{}", crate::dump::text(&f));
            assert!(!matches!(f.blocks[0].term, Terminator::BrIf { .. } | Terminator::BrICmpImm { .. }), "Case B must constant-fold the Ok (0) tag check and eliminate the panic branch:\n{}", crate::dump::text(&f));
        }
    }

    /// Wave 135 (`#4199`/`#4203` `base64-simd` `V256`):
    /// Unobserved dynamic stack realignment `(StackAddr(s, 0) + 31) & !31` (including Stage-1 `ptr_slot`/
    /// `s_raw`/`s_sum` temp slots + `VecStore`/`VecLoad`) MUST elide and promote value-only `V256` locals to
    /// 0 stack bytes, while escaping `&Aligned64` locals (passed to external calls or observing `ptr & 63`)
    /// MUST preserve dynamic 64-byte alignment bit-exact!
    #[test]
    fn wave135_elide_unobserved_stack_realign_v256_and_preserve_escaped_align64_live_jit() {
        // Case 1: Stage-1 `fx.rs` `over_aligned` V256 (`size=32, align=32 -> 63B slot`) with `s_raw`/`s_sum`/
        // `s_ptr` temp slots + `VecStore`/`VecLoad` -> MUST promote to 0 live stack slots!
        let mut f_v256 = SsaFn::new(0, "_w135_realign_v256_promote".into());
        let [b0, b1] = new_blocks(&mut f_v256);
        let s_v256 = f_v256.new_slot(63, 16, 0);
        let s_raw = f_v256.new_slot(8, 8, 64);
        let s_sum = f_v256.new_slot(8, 8, 72);
        let s_ptr = f_v256.new_slot(8, 8, 80);
        f_v256.slots[s_v256.index()].escaped = true;
        let [pin, pout, raw_p, ld_raw_p, p_al_ptr, p_use] = new_vals(&mut f_v256, Ty::Ptr);
        let [raw_i, sum, ld_sum, mask_k, p_al] = new_vals(&mut f_v256, Ty::I64);
        let [v0, v1, r0, r1] = new_vals(&mut f_v256, Ty::V128);
        f_v256.params = vec![(AbiReg::Gpr(0), Ty::Ptr, pin), (AbiReg::Gpr(1), Ty::Ptr, pout)];
        f_v256.blocks[b0.index()].insts = vec![
            Inst::Param { dst: pin, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: pout, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::StackAddr { dst: raw_p, slot: s_v256, off: 0 },
            Inst::SlotStore { ty: Ty::Ptr, slot: s_raw, off: 0, val: raw_p },
            Inst::SlotLoad { dst: ld_raw_p, ty: Ty::Ptr, slot: s_raw, off: 0 },
            Inst::Bitcast { dst: raw_i, dst_ty: Ty::I64, src: ld_raw_p },
            Inst::IntBinImm { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: raw_i, imm: 31 },
            Inst::SlotStore { ty: Ty::I64, slot: s_sum, off: 0, val: sum },
            Inst::SlotLoad { dst: ld_sum, ty: Ty::I64, slot: s_sum, off: 0 },
            Inst::Const { dst: mask_k, ty: Ty::I64, val: !31u64 },
            Inst::IntBin { dst: p_al, ty: Ty::I64, op: IntBinOp::And, lhs: ld_sum, rhs: mask_k },
            Inst::Bitcast { dst: p_al_ptr, dst_ty: Ty::Ptr, src: p_al },
            Inst::SlotStore { ty: Ty::Ptr, slot: s_ptr, off: 0, val: p_al_ptr },
        ];
        f_v256.blocks[b0.index()].term = Terminator::Jump(b1);
        f_v256.blocks[b1.index()].insts = vec![
            Inst::VecLoad { dst: v0, ptr: pin, off: 0 },
            Inst::VecLoad { dst: v1, ptr: pin, off: 16 },
            Inst::SlotLoad { dst: p_use, ty: Ty::Ptr, slot: s_ptr, off: 0 },
            Inst::VecStore { ptr: p_use, off: 0, val: v0 },
            Inst::VecStore { ptr: p_use, off: 16, val: v1 },
            Inst::VecLoad { dst: r0, ptr: p_use, off: 0 },
            Inst::VecLoad { dst: r1, ptr: p_use, off: 16 },
            Inst::VecStore { ptr: pout, off: 0, val: r1 },
            Inst::VecStore { ptr: pout, off: 16, val: r0 },
        ];
        f_v256.blocks[b1.index()].term = Terminator::Ret(vec![]);

        assert!(run(&mut f_v256) > 0, "SROA must elide unobserved V256 dynamic realign!");
        crate::mem2reg::run(&mut f_v256);
        f_v256.verify().unwrap();
        assert!(
            !f_v256.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, Inst::StackAddr { .. })),
            "value-only V256 realign must leave zero StackAddr!\n{}",
            crate::dump::text(&f_v256)
        );
        assert!(
            f_v256.slots.iter().all(|sl| sl.dead),
            "value-only V256 + temp slots must all be dead!\n{}",
            crate::dump::text(&f_v256)
        );

        // Case 2 (Hostile Negative 1): Escaped `&Aligned64` passed to external Call MUST keep dynamic alignment!
        let mut f_esc = SsaFn::new(1, "_w135_realign_esc_call_neg".into());
        let eb0 = f_esc.new_block();
        let s_al = f_esc.new_slot(127, 16, 0);
        f_esc.slots[s_al.index()].escaped = true;
        let [eraw, epal] = new_vals(&mut f_esc, Ty::Ptr);
        let [ei, esum, emask, eand] = new_vals(&mut f_esc, Ty::I64);
        f_esc.blocks[eb0.index()].insts = vec![
            Inst::StackAddr { dst: eraw, slot: s_al, off: 0 },
            Inst::Bitcast { dst: ei, dst_ty: Ty::I64, src: eraw },
            Inst::IntBinImm { dst: esum, ty: Ty::I64, op: IntBinOp::Add, lhs: ei, imm: 63 },
            Inst::Const { dst: emask, ty: Ty::I64, val: !63u64 },
            Inst::IntBin { dst: eand, ty: Ty::I64, op: IntBinOp::And, lhs: esum, rhs: emask },
            Inst::Bitcast { dst: epal, dst_ty: Ty::Ptr, src: eand },
            Inst::Call(Box::new(crate::ir::CallInfo {
                target: CallTarget::Ext(0),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, epal)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f_esc.blocks[eb0.index()].term = Terminator::Ret(vec![]);
        run(&mut f_esc);
        f_esc.verify().unwrap();
        assert!(
            f_esc.blocks[0].insts.iter().any(|i| matches!(i, Inst::IntBin { op: IntBinOp::And, .. })),
            "escaped &Aligned64 passed to Call MUST keep dynamic alignment!"
        );

        // Case 3 (Hostile Negative 2): Observing `ptr as usize & 63` MUST preserve dynamic alignment and return 0!
        let mut f_obs = SsaFn::new(2, "_w135_realign_obs_align64".into());
        let ob0 = f_obs.new_block();
        let s_obs = f_obs.new_slot(127, 16, 0);
        f_obs.slots[s_obs.index()].escaped = true;
        let oraw = f_obs.new_val(Ty::Ptr);
        let [oi, osum, omask, oand, orem] = new_vals(&mut f_obs, Ty::I64);
        f_obs.blocks[ob0.index()].insts = vec![
            Inst::StackAddr { dst: oraw, slot: s_obs, off: 0 },
            Inst::Bitcast { dst: oi, dst_ty: Ty::I64, src: oraw },
            Inst::IntBinImm { dst: osum, ty: Ty::I64, op: IntBinOp::Add, lhs: oi, imm: 63 },
            Inst::Const { dst: omask, ty: Ty::I64, val: !63u64 },
            Inst::IntBin { dst: oand, ty: Ty::I64, op: IntBinOp::And, lhs: osum, rhs: omask },
            Inst::IntBinImm { dst: orem, ty: Ty::I64, op: IntBinOp::And, lhs: oand, imm: 63 },
        ];
        f_obs.blocks[ob0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, orem)]);
        run(&mut f_obs);
        f_obs.verify().unwrap();
        assert!(
            f_obs.blocks[0].insts.iter().any(|i| matches!(i, Inst::IntBin { op: IntBinOp::And, .. })),
            "alignment-observing (ptr & 63) MUST NOT elide dynamic alignment!"
        );

        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            use concorde_codegen::patch::sym_hash;
            let nf_v = crate::emit_a64::compile_fn(&f_v256).expect("compile _w135_realign_v256_promote");
            let nf_o = crate::emit_a64::compile_fn(&f_obs).expect("compile _w135_realign_obs_align64");
            let jit = jit_load_natives(vec![
                ("_w135_realign_v256_promote", nf_v),
                ("_w135_realign_obs_align64", nf_o),
            ]);
            let fv: extern "C" fn(*const u8, *mut u8) = unsafe {
                std::mem::transmute(jit.fn_addr(sym_hash("_w135_realign_v256_promote")).unwrap() as usize)
            };
            let inp: [u8; 32] = std::array::from_fn(|i| (i as u8).wrapping_mul(7).wrapping_add(1));
            let mut out = [0u8; 32];
            fv(inp.as_ptr(), out.as_mut_ptr());
            assert_eq!(&out[..16], &inp[16..]);
            assert_eq!(&out[16..], &inp[..16]);

            let fo: extern "C" fn() -> u64 = unsafe {
                std::mem::transmute(jit.fn_addr(sym_hash("_w135_realign_obs_align64")).unwrap() as usize)
            };
            assert_eq!(fo(), 0, "dynamically aligned 64B local MUST have (ptr & 63) == 0 at runtime!");
        }

        // Case 4: Monolithic `lift.rs` frame slot (`s2172` shape in `base64-simd::decode_simd<SSSE3>`) where
        // `ptr_slot`, `s_raw`, `s_sum`, `mask_k` live below `min_addr_off`, dead `StackAddr`s sit in write-only
        // temps, and two non-overlapping `V256` buffers live at `off=2960` & `off=3024` inside ONE slot!
        let mut f_mono = SsaFn::new(3, "_w135_realign_monolithic_s2172".into());
        let mb0 = f_mono.new_block();
        let sm = f_mono.new_slot(4096, 16, 0);
        f_mono.slots[sm.index()].escaped = true;
        let [mpin, mpout, dead_sa, sa0, sa1, p0, p1] = new_vals(&mut f_mono, Ty::Ptr);
        let [mk, r0, a0, s0_ld, m0_ld, al0, r1, a1, s1_ld, m1_ld, al1, w0, w1, ld0, ld1] =
            new_vals(&mut f_mono, Ty::I64);
        f_mono.params = vec![(AbiReg::Gpr(0), Ty::Ptr, mpin), (AbiReg::Gpr(1), Ty::Ptr, mpout)];
        f_mono.blocks[mb0.index()].insts = vec![
            Inst::Param { dst: mpin, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: mpout, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::StackAddr { dst: dead_sa, slot: sm, off: 2320 },
            Inst::SlotStore { ty: Ty::Ptr, slot: sm, off: 1856, val: dead_sa },
            Inst::Const { dst: mk, ty: Ty::I64, val: !31u64 },
            Inst::SlotStore { ty: Ty::I64, slot: sm, off: 1864, val: mk },
            Inst::StackAddr { dst: sa0, slot: sm, off: 2960 },
            Inst::SlotStore { ty: Ty::Ptr, slot: sm, off: 2024, val: sa0 },
            Inst::SlotLoad { dst: r0, ty: Ty::I64, slot: sm, off: 2024 },
            Inst::IntBinImm { dst: a0, ty: Ty::I64, op: IntBinOp::Add, lhs: r0, imm: 31 },
            Inst::SlotStore { ty: Ty::I64, slot: sm, off: 2032, val: a0 },
            Inst::SlotLoad { dst: s0_ld, ty: Ty::I64, slot: sm, off: 2032 },
            Inst::SlotLoad { dst: m0_ld, ty: Ty::I64, slot: sm, off: 1864 },
            Inst::IntBin { dst: al0, ty: Ty::I64, op: IntBinOp::And, lhs: s0_ld, rhs: m0_ld },
            Inst::SlotStore { ty: Ty::I64, slot: sm, off: 184, val: al0 },
            Inst::StackAddr { dst: sa1, slot: sm, off: 3024 },
            Inst::SlotStore { ty: Ty::Ptr, slot: sm, off: 2040, val: sa1 },
            Inst::SlotLoad { dst: r1, ty: Ty::I64, slot: sm, off: 2040 },
            Inst::IntBinImm { dst: a1, ty: Ty::I64, op: IntBinOp::Add, lhs: r1, imm: 31 },
            Inst::SlotStore { ty: Ty::I64, slot: sm, off: 2048, val: a1 },
            Inst::SlotLoad { dst: s1_ld, ty: Ty::I64, slot: sm, off: 2048 },
            Inst::SlotLoad { dst: m1_ld, ty: Ty::I64, slot: sm, off: 1864 },
            Inst::IntBin { dst: al1, ty: Ty::I64, op: IntBinOp::And, lhs: s1_ld, rhs: m1_ld },
            Inst::SlotStore { ty: Ty::I64, slot: sm, off: 208, val: al1 },
            Inst::Load { dst: w0, ty: Ty::I64, ptr: mpin, off: 0 },
            Inst::Load { dst: w1, ty: Ty::I64, ptr: mpin, off: 8 },
            Inst::SlotLoad { dst: p0, ty: Ty::Ptr, slot: sm, off: 184 },
            Inst::SlotLoad { dst: p1, ty: Ty::Ptr, slot: sm, off: 208 },
            Inst::Store { ty: Ty::I64, ptr: p0, off: 0, val: w0 },
            Inst::Store { ty: Ty::I64, ptr: p1, off: 0, val: w1 },
            Inst::Load { dst: ld0, ty: Ty::I64, ptr: p0, off: 0 },
            Inst::Load { dst: ld1, ty: Ty::I64, ptr: p1, off: 0 },
            Inst::Store { ty: Ty::I64, ptr: mpout, off: 0, val: ld1 },
            Inst::Store { ty: Ty::I64, ptr: mpout, off: 8, val: ld0 },
        ];
        f_mono.blocks[mb0.index()].term = Terminator::Ret(vec![]);
        assert!(run(&mut f_mono) > 0, "monolithic s2172 V256 realign MUST elide!");
        crate::mem2reg::run(&mut f_mono);
        f_mono.verify().unwrap();
        assert!(
            f_mono.slots.iter().all(|sl| sl.dead),
            "monolithic 4096B s2172 frame slot must dissolve to 0 live stack slots!\n{}",
            crate::dump::text(&f_mono)
        );
    }
}
