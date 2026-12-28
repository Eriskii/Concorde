//! Whole-program cross-crate SSA Fat-LTO inlining & cold-function detection (owned by Lane 4 `@front-lex`).
//!
//! Operates over ALL lifted functions across every crate (`std` + deps + `rustc_*` + user) in one closed call graph:
//! 1. [`mark_cold_fns`]: identifies panic/trap/abort/expect/bounds-check/fmt-error functions by both mangled symbol
//!    name and diverging CFG structure (with 1-hop propagation), keeping `entry_func`, exports, and personality hot.
//! 2. [`run`]: builds the whole-program call graph (accounting for exported, address-taken, and unlifted callers),
//!    computes bottom-up SCC topological levels via iterative Tarjan's algorithm, and runs **level-parallel** cross-crate
//!    SSA inlining across `concorde_cpu::shared_pool()` with exact AAPCS64 ABI argument/return matching, landing-pad
//!    preservation, single-caller internal inlining, loop-depth boosting, and constant/fn-ptr specialization.

use std::sync::atomic::{AtomicUsize, Ordering};

use concorde_codegen::ir::{
    FN_HINT_COLD, FN_HINT_INLINE, FN_HINT_INLINE_ALWAYS, FN_HINT_INLINE_NEVER, ModuleBuf, RelocTarget,
};
use concorde_codegen::opcodes::{OP_CALL, OP_FUNCADDR, OP_PROLOGUE, OP_TAILCALL};
use concorde_cpu::{FxMap, shared_pool};

use crate::OptConfig;
use crate::ir::{
    AbiReg, BlockId, CallInfo, CallTarget, GlobalKind, Inst, Phi, SlotId, SsaFn, Terminator, Ty, Val, VecElem,
};

struct DisjointMut<T>(*mut T);
// SAFETY: Level-parallel inlining reads only strictly lower SCC levels (immutable) and mutates only disjoint `fid`s.
unsafe impl<T: Send> Sync for DisjointMut<T> {}

impl<T> DisjointMut<T> {
    #[inline]
    fn new(slice: &mut [T]) -> Self {
        DisjointMut(slice.as_mut_ptr())
    }
    #[inline]
    unsafe fn get_mut(&self, i: usize) -> &mut T {
        unsafe { &mut *self.0.add(i) }
    }
}

/// Substrings in Rust mangled symbol names that reliably identify cold panic/error/abort/OOM/slow-path routines.
const COLD_NAME_PATTERNS: &[&str] = &[
    "panic_bounds_check",
    "panic_const",
    "panic_fmt",
    "panic_explicit",
    "panic_nounwind",
    "panic_cold_explicit",
    "panic_in_cleanup",
    "panic_misaligned_pointer_dereference",
    "panic_null_pointer_dereference",
    "panic_already_borrowed",
    "panic_already_mutably_borrowed",
    "panic_access_error",
    "9panicking5panic",
    "::panicking::panic",
    "decoder_exhausted",
    "11rustc_arena7outline",
    "21rustc_data_structures7outline",
    "9lock_held",
    "::lock_held",
    "precondition_check",
    "unreachable_unchecked",
    "begin_panic",
    "rust_begin_unwind",
    "expect_failed",
    "unwrap_failed",
    "slice_index_order_fail",
    "slice_end_index_len_fail",
    "slice_start_index_len_fail",
    "assert_failed",
    "capacity_overflow",
    "handle_alloc_error",
    "out_of_memory",
    "abort_internal",
    "cold_path",
    // Slow-path allocation / hash-table rehash / contended-lock helpers (unlocking hot-path inlining of
    // `TypedArena::alloc`, `DroplessArena::alloc`, `SmallVec::push`, `Sharded::lock_shard_by_index`, `RawTable`, `Vec::push`).
    "grow_one",
    "grow_amortized",
    "grow_for_insertion",
    "grow_slow",
    "try_grow",
    "alloc_slow",
    "alloc_raw_slow",
    "alloc_new_chunk",
    "reserve_rehash",
    "lock_contended",
    "lock_slow",
    "unlock_slow",
    "unlock_contended",
    "unlock_fair",
    "unpark_one",
    "wake_one",
    "wake_all",
    "park_slow",
];

/// Imported C/runtime symbol names that never return (cold abort/exit/panic).
const COLD_EXT_NAMES: &[&str] = &["_abort", "_exit", "__exit", "_rust_panic", "___assert_rtn", "__Unwind_Resume"];

/// Returns true if a mangled symbol name indicates a cold panic/abort/error/slow-path routine.
#[inline]
pub(crate) fn is_cold_symbol_name(name: &str) -> bool {
    if name.is_empty() || name.contains("reserve_rehash_inner") {
        return false;
    }
    COLD_NAME_PATTERNS.iter().any(|pat| name.contains(pat))
        || name.contains("4grow")
        || name.ends_with("::grow")
        || name == "grow"
        || name.ends_with("::outline")
}

/// Substrings identifying cold diagnostic/lint/pretty-print/error-reporting callers where aggressive `-O3` inlining
/// bloats `__text` by multi-MiB without improving warning-free compile speed (capped to `is_tiny_leaf()` in R1 and
/// skipped in Round 2; also placed in warm-cold Tier 2 by `layout.rs`!).
const COLD_DIAG_CALLER_PATTERNS: &[&str] = &[
    "emit_diagnostic",
    "emit_lint",
    "into_diag",
    "DecorateLint",
    "Subdiagnostic",
    "struct_err",
    "struct_span_err",
    "DiagCtxt",
    "diagnostics",
    "error_reporting",
    "TypeErrCtxt",
    "error_msg",
    "suggestions",
    "DynCompatibilityViolation",
    "pretty_print",
    "hir_pretty",
    "ast_pretty",
    "5print6pretty",
    "graphviz",
    "schemars",
    "jiff",
    "strtime",
    "rustc_errors",
    "rustc_lint",
    "Debug3fmt",
    "Display3fmt",
    "Write9write_fmt",
    "Write9write_str",
    "Formatter",
    "ErrorGuaranteed",
];

#[inline]
pub(crate) fn is_cold_diag_caller_name(name: &str) -> bool {
    !name.is_empty() && COLD_DIAG_CALLER_PATTERNS.iter().any(|pat| name.contains(pat))
}

/// Computes exact `[start, end)` op ranges for every function in `m` using ALL `OP_PROLOGUE` offsets in `m.ops`
/// (including dead prologues left behind by `strip::fold_identical`!) so no function's range ever spans across
/// another function's prologue.
pub(crate) fn compute_fn_op_ranges(m: &ModuleBuf) -> Vec<(u32, u32)> {
    let n_funcs = m.n_funcs;
    let ops = m.ops.as_slice();
    let ops_len = m.n_ops.min(ops.len());
    let ffo = m.func_first_op.as_slice();
    let scan_n = n_funcs.min(ffo.len());
    let plan_opt = m.strip_plan.as_deref().filter(|p| !p.of_id.is_empty() && !p.live.is_empty());

    let mut all_prologues: Vec<u32> = Vec::with_capacity(n_funcs);
    for (idx, op) in ops[..ops_len].iter().enumerate() {
        if op.code == OP_PROLOGUE {
            all_prologues.push(idx as u32);
        }
    }

    let mut starts: Vec<(u32, u32)> = Vec::with_capacity(scan_n);
    for (fid, &st) in ffo[..scan_n].iter().enumerate() {
        if let Some(plan) = plan_opt {
            let is_live = plan
                .of_id
                .get(fid)
                .copied()
                .filter(|&idx| idx != u32::MAX)
                .and_then(|idx| plan.live.get(idx as usize).copied())
                .unwrap_or(false);
            if !is_live {
                continue;
            }
        }
        let s = st as usize;
        if s < ops_len && ops[s].code == OP_PROLOGUE {
            starts.push((st, fid as u32));
        }
    }
    starts.sort_unstable();
    let mut fn_ranges = vec![(0u32, 0u32); n_funcs];
    let mut last_st = u32::MAX;
    for (st, fid) in starts {
        if st == last_st {
            continue;
        }
        last_st = st;
        let next_idx = all_prologues.partition_point(|&p| p <= st);
        let end = if next_idx < all_prologues.len() { all_prologues[next_idx] } else { ops_len as u32 };
        if end > st {
            fn_ranges[fid as usize] = (st, end);
        }
    }
    fn_ranges
}

/// Maps every `FuncId` sharing a valid `OP_PROLOGUE` start (from pre-opt `strip::fold_identical`) to its
/// canonical lifted `FuncId`, matching [`crate::lift::LiftView::canon_of`] 1:1.
pub(crate) fn compute_canon_of(m: &ModuleBuf, fns: &[Option<SsaFn>]) -> Vec<u32> {
    let n = fns.len().min(m.n_funcs);
    let mut canon_of: Vec<u32> = (0..fns.len() as u32).collect();
    if n == 0 || m.n_ops == 0 {
        return canon_of;
    }
    let ops = m.ops.as_slice();
    let ops_len = m.n_ops.min(ops.len());
    let ffo = m.func_first_op.as_slice();
    let scan_n = n.min(ffo.len());
    let plan_of_id = m.strip_plan.as_deref().filter(|p| !p.of_id.is_empty()).map(|p| p.of_id.as_slice());

    let mut by_st: FxMap<u32, u32> = FxMap::default();
    for (fid, &st) in ffo[..scan_n].iter().enumerate() {
        let s = st as usize;
        if s >= ops_len || ops[s].code != OP_PROLOGUE {
            continue;
        }
        if let Some(of_id) = plan_of_id
            && of_id.get(fid).copied().is_none_or(|r| r == u32::MAX)
        {
            continue;
        }
        let fid_u32 = fid as u32;
        by_st
            .entry(st)
            .and_modify(|cur| {
                // Prefer a lifted canonical representative (`fns[fid].is_some()`); break ties by lowest `FuncId`.
                let cur_lifted = fns[*cur as usize].is_some();
                let new_lifted = fns[fid].is_some();
                if (!cur_lifted && new_lifted) || (cur_lifted == new_lifted && fid_u32 < *cur) {
                    *cur = fid_u32;
                }
            })
            .or_insert(fid_u32);
    }
    for (fid, &st) in ffo[..scan_n].iter().enumerate() {
        let s = st as usize;
        if s >= ops_len || ops[s].code != OP_PROLOGUE {
            continue;
        }
        if let Some(of_id) = plan_of_id
            && of_id.get(fid).copied().is_none_or(|r| r == u32::MAX)
        {
            continue;
        }
        if let Some(&c) = by_st.get(&st) {
            canon_of[fid] = c;
        }
    }
    canon_of
}

#[inline]
fn is_unwind_resume_target(target: CallTarget, imports: &[String]) -> bool {
    match target {
        CallTarget::Ext(imp) => imports
            .get(imp as usize)
            .is_some_and(|s| s == "__Unwind_Resume" || s == "_Unwind_Resume"),
        _ => false,
    }
}

#[inline]
pub(crate) fn is_cold_ext_import(imports: &[String], import_idx: u32) -> bool {
    imports.get(import_idx as usize).is_some_and(|s| COLD_EXT_NAMES.iter().any(|&c| s == c))
}

/// Returns true if an external import is a C bulk memory intrinsic (`memcpy`/`memmove`/`memset`/`bzero`)
/// lowered inline by `mem_opt::lower_mem_intrinsics` (so wrappers like `core::ptr::write::<T>` remain leaf!).
#[inline]
fn is_mem_intrinsic_ext(imports: &[String], import_idx: u32) -> bool {
    imports.get(import_idx as usize).is_some_and(|s| {
        matches!(
            s.as_str(),
            "memcpy" | "_memcpy" | "memmove" | "_memmove" | "memset" | "_memset" | "bzero" | "_bzero" | "__bzero"
        )
    })
}

/// Returns true if an external import is a tiny `NO_UNWIND` OS lock/unlock primitive (`os_unfair_lock_*` /
/// `pthread_mutex_*`) so 1-call `LockGuard::drop` / `MutexGuard::drop` wrappers inline cleanly on both hot
/// exit paths and cleanup landing pads (collapsing dead lpads & shrinking `intern_*` frames!).
#[inline]
fn is_thin_lock_ext(imports: &[String], import_idx: u32) -> bool {
    imports.get(import_idx as usize).is_some_and(|s| {
        let base = s.strip_prefix('_').unwrap_or(s);
        matches!(
            base,
            "os_unfair_lock_lock" | "os_unfair_lock_unlock" | "pthread_mutex_lock" | "pthread_mutex_unlock"
        )
    })
}

#[inline]
fn is_lock_guard_drop_name(name: &str) -> bool {
    name.contains("LockGuard")
        || name.contains("MutexGuard")
        || name.contains("RwLockReadGuard")
        || name.contains("RwLockWriteGuard")
}

/// Wave 119 (#A): Returns true if `name` identifies a Rust closure / `FnOnce` / `FnMut` / `TypeVisitor`
/// predicate or callback (demangled, legacy-mangled, or Rust v0-mangled) that should inline aggressively
/// at `-O3` when tiny (`<= 40` hot insns), even across Round-2/3 wrapper layers where `addr_ref[cid]` is true!
#[inline]
fn is_closure_callee_name(name: &str) -> bool {
    if name.is_empty() {
        return false;
    }
    name.contains("{closure")
        || name.contains("u7b$closure")
        || name.contains("call_once")
        || name.contains("call_mut")
        || name.contains("NCNv")
        || name.contains("NCNt")
        || name.contains("NCIN")
        || name.contains("NCNs")
        || name.contains("TypeVisitor")
        || name.contains("TypeFolder")
}

/// Returns true if `name` identifies one of Rust's standard allocator trampoline wrappers
/// (`__rdl_alloc`, `__rdl_dealloc`, `__rdl_realloc`, `__rdl_alloc_zeroed`, `__rust_alloc`, etc.).
/// Inlining these into callers (especially with constant `align <= 16`) folds away the alignment check
/// and emits a direct 1-insn `bl _malloc`/`bl _free`/`bl _realloc`/`bl _calloc` right in the caller,
/// preserving exact per-callsite `lr` for macOS `xzone` type-segregation (`#2364`/`#2365`)!
/// Allocator wrapper classification (Wave 100–101, `#2364`/`#2388`/`#2389`):
/// - `1`: Direct Rust allocator shim (`__rdl_*` / `__rust_*`) -> folds constant `align <= 16` into `bl _malloc`/`_free`/`_realloc`/`_calloc`.
/// - `2`: `alloc::alloc::Global::{alloc_impl, grow_impl, alloc_impl_runtime, grow_impl_runtime}` -> folds constant `zeroed`/`align` and exposes `__rdl_*` inside `RawVecInner::{finish_grow, try_allocate_in}`.
/// - `3`: `hashbrown::raw::RawTableInner::new_uninitialized` -> folds constant `elem_size`/`ctrl_align`/`fallibility` and exposes `__rdl_alloc` inside each `RawTable<K,V>::{reserve_rehash, fallible_with_capacity}`!
#[inline]
fn rust_alloc_wrapper_kind(name: &str) -> u8 {
    if name.ends_with("__rdl_alloc")
        || name.ends_with("__rdl_dealloc")
        || name.ends_with("__rdl_realloc")
        || name.ends_with("__rdl_alloc_zeroed")
        || name.ends_with("__rust_alloc")
        || name.ends_with("__rust_dealloc")
        || name.ends_with("__rust_realloc")
        || name.ends_with("__rust_alloc_zeroed")
    {
        1
    } else if (name.contains("6Global") || name.contains("Global::"))
        && (name.contains("alloc_impl") || name.contains("grow_impl"))
    {
        2
    } else if name.contains("RawTableInner") && name.contains("new_uninitialized") {
        3
    } else if name.contains("RawTableInner")
        && (name.contains("reserve_rehash_inner")
            || name.contains("resize_inner")
            || name.contains("prepare_resize"))
    {
        4
    } else {
        0
    }
}

/// Cold allocation slow-path callers (`RawVecInner::finish_grow`, `Vec::grow_one`, `RawTable::reserve_rehash`,
/// `SmallVec::try_grow`) that are marked `is_cold` for hot-path discounting, yet still perform 43% of all `rustc`
/// `malloc`/`realloc` calls and MUST inline `alloc_wrapper_kind > 0` so macOS `xzone` gets per-type `lr`s!
#[inline]
fn is_alloc_grow_caller_name(name: &str) -> bool {
    name.contains("reserve_rehash")
        || name.contains("resize_inner")
        || name.contains("prepare_resize")
        || name.contains("fallible_with_capacity")
        || name.contains("finish_grow")
        || name.contains("grow_one")
        || name.contains("grow_amortized")
        || name.contains("grow_for_insertion")
        || name.contains("try_grow")
        || name.contains("grow_slow")
        || name.contains("try_allocate_in")
}

/// Returns true if `name` identifies `core::hint::unreachable_unchecked` (Rust v0, legacy `_ZN`, or pretty `::` form),
/// excluding nested `precondition_check` helpers.
#[inline]
fn is_unreachable_unchecked_name(name: &str) -> bool {
    if !name.contains("unreachable_unchecked") || name.contains("precondition_check") {
        return false;
    }
    if let Some((_, rest)) = name.split_once("4core4hint21unreachable_unchecked") {
        return rest.is_empty()
            || rest.starts_with('.')
            || rest.starts_with("17h")
            || rest == "E"
            || rest.starts_with('C');
    }
    name == "core::hint::unreachable_unchecked" || name.ends_with("::core::hint::unreachable_unchecked")
}

/// Wave 123 (`#3385` `base64-simd` / `uuid-simd`): Intra-block `SlotStore(const) -> SlotLoad -> BrIf/BrICmp/Switch`
/// branch folding on functions with escaped slots BEFORE Tarjan SCC builds the call graph!
/// `vsimd::unified::{and, or, lt, add, sub_sat}` store `is_pod_type!(V, V256) == false` through an escaped mega-slot
/// (`s0: 3776B`, escaped by `tc(&a)`), leaving a dead `if false` branch with a self-recursive call to `unified::*`
/// alive during Stage 2 so Tarjan SCC falsely marks them recursive and blocks `#[inline(always)]` inlining.
fn fold_pre_scc_const_slot_branches(fns: &mut [Option<SsaFn>], cgscc: Option<&CgsccCtx<'_>>) {
    let n = fns.len();
    if n == 0 {
        return;
    }
    let fns_raw = DisjointMut::new(fns);
    shared_pool().for_each_claimed(n, 32, |fid| {
        // SAFETY: each `fid` in `0..n` is claimed by at most one worker thread.
        let slot = unsafe { fns_raw.get_mut(fid) };
        let Some(f) = slot.as_mut() else { return };
        if f.is_cold || f.blocks.len() <= 1 || !f.slots.iter().any(|s| !s.dead && s.escaped) {
            return;
        }
        let mut any_folded = false;
        for _ in 0..3 {
            if !fold_const_slot_branches_in_fn(f) {
                break;
            }
            any_folded = true;
            if let Some(ctx) = cgscc {
                if !ctx.skip_sccp {
                    crate::sccp::run_with_all_data(f, ctx.vt_opt, ctx.rodata_opt, ctx.ro_data_opt);
                }
                if !ctx.skip_sroa && f.slots.iter().any(|s| !s.dead) {
                    let s = crate::sroa::run_with_attrs(f, ctx.fn_attrs_opt);
                    if s > 0 && !ctx.skip_mem2reg {
                        crate::mem2reg::run(f);
                    }
                }
            } else {
                crate::sccp::run_with_module_data(f, None, None);
            }
            if f.blocks.len() <= 1 {
                break;
            }
        }
        let _ = any_folded;
    });
}

/// Sound intra-block `SlotStore(const) -> SlotLoad` constant propagation strictly within a single basic block
/// (valid even on `escaped` slots because NO intervening `Store`/`Call`/`SlotCopy`/`MemCpy`/`Atomic`/`Fence`
/// can alias the slot between the `SlotStore` and `SlotLoad`), folding constant `BrIf`/`BrICmp`/`BrICmpImm`/`Switch`
/// terminators to `Terminator::Jump` and cleaning dropped successor Phis. Strictly restricted to `ty.is_scalar_gpr()`
/// so 128-bit (`Ty::I128`) or vector/float values are never truncated.
fn fold_const_slot_branches_in_fn(f: &mut SsaFn) -> bool {
    let mut folded_edges: Vec<(BlockId, Vec<BlockId>)> = Vec::new();
    let mut const_map: FxMap<u32, (Ty, u64)> = FxMap::default();
    let mut slot_consts: Vec<(SlotId, u32, u32, Ty, u64)> = Vec::new();
    for bi in 0..f.blocks.len() {
        let has_cond_term = matches!(
            f.blocks[bi].term,
            Terminator::BrIf { .. }
                | Terminator::BrICmp { .. }
                | Terminator::BrICmpImm { .. }
                | Terminator::Switch { .. }
        );
        if !has_cond_term
            || !f.blocks[bi].insts.iter().any(|i| matches!(i, Inst::SlotLoad { .. }))
        {
            continue;
        }
        const_map.clear();
        slot_consts.clear();
        for inst in &f.blocks[bi].insts {
            match *inst {
                Inst::Const { dst, ty, val } if ty.is_scalar_gpr() => {
                    const_map.insert(dst.0, (ty, val & ty.mask_u64()));
                }
                Inst::Copy { dst, ty, src } if ty.is_scalar_gpr() => {
                    if let Some(&(_, v)) = const_map.get(&src.0) {
                        const_map.insert(dst.0, (ty, v & ty.mask_u64()));
                    }
                }
                Inst::ZExt { dst, dst_ty, src_ty, src }
                    if dst_ty.is_scalar_gpr() && src_ty.is_scalar_gpr() =>
                {
                    if let Some(&(_, v)) = const_map.get(&src.0) {
                        const_map.insert(dst.0, (dst_ty, (v & src_ty.mask_u64()) & dst_ty.mask_u64()));
                    }
                }
                Inst::SExt { dst, dst_ty, src_ty, src }
                    if dst_ty.is_scalar_gpr() && src_ty.is_scalar_gpr() =>
                {
                    if let Some(&(_, v)) = const_map.get(&src.0) {
                        let bits = src_ty.bits();
                        let sh = 64u32.saturating_sub(bits);
                        let sext = (((v & src_ty.mask_u64()) << sh) as i64 >> sh) as u64;
                        const_map.insert(dst.0, (dst_ty, sext & dst_ty.mask_u64()));
                    }
                }
                Inst::Trunc { dst, dst_ty, src_ty, src }
                    if dst_ty.is_scalar_gpr() && src_ty.is_scalar_gpr() =>
                {
                    if let Some(&(_, v)) = const_map.get(&src.0) {
                        const_map.insert(dst.0, (dst_ty, v & dst_ty.mask_u64()));
                    }
                }
                Inst::IntBin { dst, ty, op, lhs, rhs } if ty.is_scalar_gpr() => {
                    if let (Some(&(_, lv)), Some(&(_, rv))) = (const_map.get(&lhs.0), const_map.get(&rhs.0))
                        && let Some(res) = crate::sccp::fold_int_bin(ty, op, lv, rv)
                    {
                        const_map.insert(dst.0, (ty, res & ty.mask_u64()));
                    }
                }
                Inst::IntBinImm { dst, ty, op, lhs, imm } if ty.is_scalar_gpr() => {
                    if let Some(&(_, lv)) = const_map.get(&lhs.0)
                        && let Some(res) = crate::sccp::fold_int_bin(ty, op, lv, imm)
                    {
                        const_map.insert(dst.0, (ty, res & ty.mask_u64()));
                    }
                }
                Inst::ICmp { dst, ty, op, lhs, rhs } if ty.is_scalar_gpr() => {
                    if let (Some(&(_, lv)), Some(&(_, rv))) = (const_map.get(&lhs.0), const_map.get(&rhs.0))
                        && let Some(res) = crate::sccp::fold_icmp(ty, op, lv, rv)
                    {
                        const_map.insert(dst.0, (Ty::I8, res & 1));
                    }
                }
                Inst::ICmpImm { dst, ty, op, lhs, imm } if ty.is_scalar_gpr() => {
                    if let Some(&(_, lv)) = const_map.get(&lhs.0)
                        && let Some(res) = crate::sccp::fold_icmp(ty, op, lv, imm)
                    {
                        const_map.insert(dst.0, (Ty::I8, res & 1));
                    }
                }
                Inst::SlotStore { ty, slot, off, val } => {
                    let sz = ty.bytes() as u32;
                    let end = off.saturating_add(sz);
                    slot_consts.retain(|&(s, o, l, _, _)| s != slot || end <= o || o.saturating_add(l) <= off);
                    if ty.is_scalar_gpr()
                        && let Some(&(_, v)) = const_map.get(&val.0)
                        && slot_consts.len() < 32
                    {
                        slot_consts.push((slot, off, sz, ty, v & ty.mask_u64()));
                    }
                }
                Inst::SlotLoad { dst, ty, slot, off } if ty.is_scalar_gpr() => {
                    let sz = ty.bytes() as u32;
                    if let Some(&(_, _, _, _, v)) =
                        slot_consts.iter().find(|&&(s, o, l, t, _)| s == slot && o == off && l == sz && t == ty)
                    {
                        const_map.insert(dst.0, (ty, v));
                    }
                }
                // Whitelist strictly non-memory-writing ops; every store/call/copy/atomic/fence clears `slot_consts`.
                Inst::Const { .. }
                | Inst::Const128 { .. }
                | Inst::Copy { .. }
                | Inst::Param { .. }
                | Inst::StackAddr { .. }
                | Inst::GlobalAddr { .. }
                | Inst::ParamAddr { .. }
                | Inst::IntBin { .. }
                | Inst::IntBinImm { .. }
                | Inst::IntUn { .. }
                | Inst::FltBin { .. }
                | Inst::FltUn { .. }
                | Inst::MAdd { .. }
                | Inst::ICmp { .. }
                | Inst::ICmpImm { .. }
                | Inst::FCmp { .. }
                | Inst::Select { .. }
                | Inst::ZExt { .. }
                | Inst::SExt { .. }
                | Inst::Trunc { .. }
                | Inst::IntToFlt { .. }
                | Inst::FltToInt { .. }
                | Inst::FpExt { .. }
                | Inst::FpTrunc { .. }
                | Inst::Bitcast { .. }
                | Inst::IntOvf { .. }
                | Inst::PtrIdx { .. }
                | Inst::Load { .. }
                | Inst::LoadIdx { .. }
                | Inst::SlotLoad { .. }
                | Inst::Prefetch { .. }
                | Inst::VecSplat { .. }
                | Inst::VecConst { .. }
                | Inst::VecLoad { .. }
                | Inst::VecBin { .. }
                | Inst::VecUn { .. }
                | Inst::VecBsl { .. }
                | Inst::VecExtract { .. } => {}
                _ => {
                    slot_consts.clear();
                }
            }
        }
        let target_opt: Option<(BlockId, Vec<BlockId>)> = match &f.blocks[bi].term {
            Terminator::BrIf { cond, then_bb, else_bb } => const_map.get(&cond.0).map(|&(_, c)| {
                let (keep, drop) = if c != 0 { (*then_bb, *else_bb) } else { (*else_bb, *then_bb) };
                (keep, if drop != keep { vec![drop] } else { Vec::new() })
            }),
            Terminator::BrICmp { ty, op, lhs, rhs, then_bb, else_bb } if ty.is_scalar_gpr() => {
                if let (Some(&(_, lv)), Some(&(_, rv))) = (const_map.get(&lhs.0), const_map.get(&rhs.0))
                    && let Some(res) = crate::sccp::fold_icmp(*ty, *op, lv, rv)
                {
                    let (keep, drop) = if res != 0 { (*then_bb, *else_bb) } else { (*else_bb, *then_bb) };
                    Some((keep, if drop != keep { vec![drop] } else { Vec::new() }))
                } else {
                    None
                }
            }
            Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb } if ty.is_scalar_gpr() => {
                if let Some(&(_, lv)) = const_map.get(&lhs.0)
                    && let Some(res) = crate::sccp::fold_icmp(*ty, *op, lv, *imm)
                {
                    let (keep, drop) = if res != 0 { (*then_bb, *else_bb) } else { (*else_bb, *then_bb) };
                    Some((keep, if drop != keep { vec![drop] } else { Vec::new() }))
                } else {
                    None
                }
            }
            Terminator::Switch { val, ty, cases, default } if ty.is_scalar_gpr() => {
                const_map.get(&val.0).map(|&(_, c)| {
                    let c = c & ty.mask_u64();
                    let keep = cases.iter().find(|&&(k, _)| (k & ty.mask_u64()) == c).map_or(*default, |&(_, t)| t);
                    let mut drops = Vec::new();
                    for &(_, t) in cases {
                        if t != keep && !drops.contains(&t) {
                            drops.push(t);
                        }
                    }
                    if *default != keep && !drops.contains(default) {
                        drops.push(*default);
                    }
                    (keep, drops)
                })
            }
            _ => None,
        };
        if let Some((keep, drops)) = target_opt {
            f.blocks[bi].term = Terminator::Jump(keep);
            folded_edges.push((BlockId(bi as u32), drops));
        }
    }
    if folded_edges.is_empty() {
        return false;
    }
    for (pred, drops) in folded_edges {
        for drop_bb in drops {
            if drop_bb.index() < f.blocks.len() {
                for phi in &mut f.blocks[drop_bb.index()].phis {
                    phi.args.retain(|&(b, _)| b != pred);
                }
            }
        }
    }
    true
}

/// Lowers every direct call/tail-call to `core::hint::unreachable_unchecked` into `Terminator::Unreachable`
/// (truncating the block cleanly and updating dropped successor Phis) and folds single-sided branches to pure
/// `Unreachable` blocks straight into `Terminator::Jump(live_bb)`.
fn lower_unreachable_unchecked(fns: &mut [Option<SsaFn>], m: &ModuleBuf, canon_of: &[u32]) -> usize {
    let n = fns.len();
    if n == 0 {
        return 0;
    }
    let mut is_unreach_fn = vec![false; n];
    let mut any_unreach = false;
    for fid in 0..n {
        let name_hit = m.names.get(fid).is_some_and(|s| is_unreachable_unchecked_name(s))
            || fns[fid].as_ref().is_some_and(|f| is_unreachable_unchecked_name(&f.name));
        if name_hit {
            is_unreach_fn[fid] = true;
            let c = canon_of.get(fid).copied().unwrap_or(fid as u32) as usize;
            if c < n {
                is_unreach_fn[c] = true;
            }
            any_unreach = true;
        }
    }
    if !any_unreach {
        return 0;
    }
    for fid in 0..n {
        let c = canon_of.get(fid).copied().unwrap_or(fid as u32) as usize;
        if c < n && is_unreach_fn[c] {
            is_unreach_fn[fid] = true;
        }
    }

    let is_unreach_ref: &[bool] = &is_unreach_fn;
    let lowered_tot = AtomicUsize::new(0);
    let fns_raw = DisjointMut::new(fns);
    shared_pool().for_each_claimed(n, 32, |fid| {
        if is_unreach_ref[fid] {
            return;
        }
        // SAFETY: disjoint per-fid access.
        let Some(f) = (unsafe { fns_raw.get_mut(fid) }).as_mut() else { return };
        let nb = f.blocks.len();
        if nb == 0 {
            return;
        }
        let mut lowered_here = 0usize;
        let mut dropped_succs: Vec<BlockId> = Vec::new();
        for bi in 0..nb {
            let bb = BlockId(bi as u32);
            let call_pos = f.blocks[bi].insts.iter().position(|inst| {
                matches!(
                    inst,
                    Inst::Call(ci)
                        if matches!(ci.target, CallTarget::Direct(c) if (c as usize) < n && is_unreach_ref[c as usize])
                )
            });
            let tail_hit = matches!(
                f.blocks[bi].term,
                Terminator::TailCall { target: CallTarget::Direct(c), .. }
                    if (c as usize) < n && is_unreach_ref[c as usize]
            );
            if call_pos.is_none() && !tail_hit {
                continue;
            }
            dropped_succs.clear();
            let old_term = std::mem::replace(&mut f.blocks[bi].term, Terminator::Unreachable);
            old_term.for_each_succ(|s| dropped_succs.push(s));
            if let Some(idx) = call_pos {
                for inst in &f.blocks[bi].insts[idx..] {
                    if let Inst::Call(ci) = inst
                        && let Some(lp) = ci.lpad
                    {
                        dropped_succs.push(lp);
                    }
                }
                f.blocks[bi].insts.truncate(idx);
            }
            if bi != 0 {
                f.blocks[bi].is_cold = true;
            }
            // Remove `(bb, _)` from Phis of every dropped successor that is no longer targeted by any surviving lpad.
            for &succ in &dropped_succs {
                if succ.index() >= nb {
                    continue;
                }
                let still_lpad = f.blocks[bi]
                    .insts
                    .iter()
                    .any(|inst| matches!(inst, Inst::Call(ci) if ci.lpad == Some(succ)));
                if !still_lpad {
                    for phi in &mut f.blocks[succ.index()].phis {
                        phi.args.retain(|&(pred, _)| pred != bb);
                    }
                }
            }
            lowered_here += 1;
        }

        if lowered_here > 0 {
            // Fold conditional branches whose one target is a pure side-effect-free `Unreachable` block directly to
            // `Jump(live_bb)` (deleting dead `unreachable_unchecked` branches before inlining & cost estimation!).
            let pure_unreach: Vec<bool> = f
                .blocks
                .iter()
                .map(|b| {
                    b.phis.is_empty()
                        && b.term == Terminator::Unreachable
                        && b.insts.iter().all(|i| {
                            matches!(
                                i,
                                Inst::Const { .. }
                                    | Inst::Const128 { .. }
                                    | Inst::Copy { .. }
                                    | Inst::Bitcast { .. }
                                    | Inst::StackAddr { .. }
                                    | Inst::GlobalAddr { .. }
                            )
                        })
                })
                .collect();
            for bi in 0..nb {
                let fold_target = match f.blocks[bi].term {
                    Terminator::BrIf { then_bb, else_bb, .. }
                    | Terminator::BrICmp { then_bb, else_bb, .. }
                    | Terminator::BrICmpImm { then_bb, else_bb, .. }
                        if then_bb != else_bb =>
                    {
                        let t_u = then_bb.index() < nb && pure_unreach[then_bb.index()];
                        let e_u = else_bb.index() < nb && pure_unreach[else_bb.index()];
                        match (t_u, e_u) {
                            (true, false) => Some(else_bb),
                            (false, true) => Some(then_bb),
                            _ => None,
                        }
                    }
                    _ => None,
                };
                if let Some(live_bb) = fold_target {
                    f.blocks[bi].term = Terminator::Jump(live_bb);
                }
            }
            lowered_tot.fetch_add(lowered_here, Ordering::Relaxed);
        }
    });
    lowered_tot.load(Ordering::Relaxed)
}

/// Detects cold functions across the whole module using mangled symbol names + diverging CFG analysis (+ 1-hop
/// cold-call propagation) and marks exported / entry / personality roots.
pub fn mark_cold_fns(fns: &mut [Option<SsaFn>], m: &ModuleBuf) {
    let n = fns.len();
    if n == 0 {
        return;
    }

    let mut protected = vec![false; n];
    if (m.entry_func as usize) < n {
        protected[m.entry_func as usize] = true;
    }
    for &(_, fid) in &m.exports {
        if (fid as usize) < n {
            protected[fid as usize] = true;
        }
    }
    if let Some((pf, _)) = m.personality
        && (pf.0 as usize) < n
    {
        protected[pf.0 as usize] = true;
    }

    // Pass 1: Parallel per-function name + `#[cold]` hint + structural diverging CFG detection.
    let names = &m.names;
    let imports = &m.imports;
    let fn_hints = &m.fn_hints;
    let fns_raw = DisjointMut::new(fns);
    let protected_ref = &protected;
    let mut has_reachable_ret = vec![false; n];
    let has_ret_raw = DisjointMut::new(&mut has_reachable_ret);
    shared_pool().for_each_claimed(n, 64, |fid| {
        // SAFETY: each `fid` is claimed by at most one worker.
        let Some(f) = (unsafe { fns_raw.get_mut(fid) }).as_mut() else { return };
        if protected_ref[fid] {
            f.is_exported = true;
            f.is_cold = false;
            return;
        }
        let mod_name = names.get(fid).map(|s| s.as_ref()).unwrap_or("");
        let hint = fn_hints.get(fid).copied().unwrap_or(0);
        if (hint & FN_HINT_COLD) != 0 || is_cold_symbol_name(&f.name) || is_cold_symbol_name(mod_name) {
            f.is_cold = true;
            return;
        }
        if f.blocks.is_empty() {
            return;
        }
        match f.blocks[0].term {
            Terminator::Trap | Terminator::Unreachable => {
                f.is_cold = true;
                return;
            }
            Terminator::Ret(_) => {
                // SAFETY: disjoint per-fid write.
                unsafe { *has_ret_raw.get_mut(fid) = true };
                return;
            }
            _ => {}
        }
        // Check if every reachable block diverges (zero `Ret` and zero non-cold `TailCall`).
        let owned_rpo;
        let single_entry = [BlockId::ENTRY];
        let rpo: &[BlockId] = if f.blocks.len() == 1 {
            &single_entry
        } else {
            owned_rpo = f.rpo();
            &owned_rpo
        };
        let mut has_normal_exit = false;
        let mut calls_cold_ext = false;
        let mut has_trap = false;
        for &bb in rpo {
            let b = &f.blocks[bb.index()];
            for inst in &b.insts {
                if let Inst::Call(ci) = inst
                    && let CallTarget::Ext(imp) = ci.target
                    && is_cold_ext_import(imports, imp)
                {
                    calls_cold_ext = true;
                }
            }
            match &b.term {
                Terminator::Ret(_) => {
                    // SAFETY: disjoint per-fid write.
                    unsafe { *has_ret_raw.get_mut(fid) = true };
                    has_normal_exit = true;
                    break;
                }
                Terminator::TailCall { target, .. } => match *target {
                    CallTarget::Ext(imp) if is_cold_ext_import(imports, imp) => {
                        calls_cold_ext = true;
                    }
                    _ => {
                        has_normal_exit = true;
                        break;
                    }
                },
                Terminator::Trap => has_trap = true,
                _ => {}
            }
        }
        if !has_normal_exit && (calls_cold_ext || has_trap) {
            f.is_cold = true;
        }
    });

    // Pass 2: 1-hop propagation for tiny wrappers that only tail-call or call a cold function and never return.
    let cold_snapshot: Vec<bool> = (0..n)
        .map(|fid| {
            fns[fid]
                .as_ref()
                .map_or_else(|| names.get(fid).is_some_and(|s| is_cold_symbol_name(s)), |f| f.is_cold)
        })
        .collect();
    let has_ret_ref: &[bool] = &has_reachable_ret;
    let fns_raw = DisjointMut::new(fns);
    shared_pool().for_each_claimed(n, 64, |fid| {
        if has_ret_ref[fid] {
            return;
        }
        // SAFETY: disjoint per-fid access.
        let Some(f) = (unsafe { fns_raw.get_mut(fid) }).as_mut() else { return };
        if f.is_cold || f.is_exported || protected_ref[fid] || f.blocks.is_empty() {
            return;
        }
        let owned_rpo;
        let single_entry = [BlockId::ENTRY];
        let rpo: &[BlockId] = if f.blocks.len() == 1 {
            &single_entry
        } else {
            owned_rpo = f.rpo();
            &owned_rpo
        };
        let mut has_non_cold_exit = false;
        let mut reaches_cold = false;
        for &bb in rpo {
            let b = &f.blocks[bb.index()];
            for inst in &b.insts {
                if let Inst::Call(ci) = inst {
                    match ci.target {
                        CallTarget::Direct(c) if (c as usize) < n && cold_snapshot[c as usize] => reaches_cold = true,
                        CallTarget::Ext(imp) if is_cold_ext_import(imports, imp) => reaches_cold = true,
                        _ => {}
                    }
                }
            }
            match &b.term {
                Terminator::Ret(_) => {
                    has_non_cold_exit = true;
                    break;
                }
                Terminator::TailCall { target, .. } => match *target {
                    CallTarget::Direct(c) if (c as usize) < n && cold_snapshot[c as usize] => reaches_cold = true,
                    CallTarget::Ext(imp) if is_cold_ext_import(imports, imp) => reaches_cold = true,
                    _ => {
                        has_non_cold_exit = true;
                        break;
                    }
                },
                Terminator::Trap => reaches_cold = true,
                _ => {}
            }
        }
        if !has_non_cold_exit && reaches_cold {
            f.is_cold = true;
        }
    });

    // Pass 3: Persist per-block `is_cold` flags for non-entry blocks that call cold slow-path/panic functions
    // (`grow`, `alloc_raw_slow`, `lock_contended`, `reserve_rehash`, `panic_*`) so inlining, block layout,
    // `regalloc`, and `peep_a64` all sink those slow paths out of the hot straight-line path!
    let final_cold: Vec<bool> = (0..n)
        .map(|fid| {
            fns[fid]
                .as_ref()
                .map_or_else(|| names.get(fid).is_some_and(|s| is_cold_symbol_name(s)), |f| f.is_cold)
        })
        .collect();
    let final_cold_ref: &[bool] = &final_cold;
    let fns_raw = DisjointMut::new(fns);
    shared_pool().for_each_claimed(n, 64, |fid| {
        // SAFETY: disjoint per-fid access.
        let Some(f) = (unsafe { fns_raw.get_mut(fid) }).as_mut() else { return };
        if f.is_cold || f.blocks.len() <= 1 {
            return;
        }
        let cold_blks = compute_cold_blocks(f, final_cold_ref, imports);
        for (bi, &is_c) in cold_blks.iter().enumerate().skip(1) {
            if is_c {
                f.blocks[bi].is_cold = true;
            }
        }
    });
}

/// Per-mode inlining policy parameters.
#[derive(Clone, Copy)]
struct InlineBudget {
    tiny_always: usize,
    single_caller_max: usize,
    hot_loop_max: usize,
    nested_loop_bonus: usize,
    normal_max: usize,
    const_arg_bonus: usize,
    const_arg_bonus_cap: usize,
    spec_arg_bonus: usize,
    spec_ceiling: usize,
    stack_arg_bonus: usize,
    leaf_bonus: usize,
    inline_hint_bonus: usize,
    inline_always_bonus: usize,
    always_folded_max: usize,
    always_raw_max: usize,
    hot_small_helper_max: usize,
    max_caller_insts: usize,
    max_caller_slot_bytes: u32,
    max_inlines_per_caller: usize,
    is_round2: bool,
}

impl InlineBudget {
    fn for_mode(opt_mode: u8) -> Self {
        match opt_mode {
            // `-O1`: genuinely fast dev-opt tier (`~12-13s` S1 — tiny/small `<= 16` + single-caller `<= 80`
            // + constant-folded atomics, keeping `-O1 < -O2 < -O3 < -O4` cleanly monotonic!).
            1 => InlineBudget {
                tiny_always: 10,
                single_caller_max: 80,
                hot_loop_max: 24,
                nested_loop_bonus: 8,
                normal_max: 16,
                const_arg_bonus: 12,
                const_arg_bonus_cap: 24,
                spec_arg_bonus: 24,
                spec_ceiling: 80,
                stack_arg_bonus: 4,
                leaf_bonus: 8,
                inline_hint_bonus: 16,
                inline_always_bonus: 48,
                always_folded_max: 48,
                always_raw_max: 400,
                hot_small_helper_max: 24,
                max_caller_insts: 700,
                max_caller_slot_bytes: 12_288,
                max_inlines_per_caller: 20,
                is_round2: false,
            },
            // `-Os`: size-strict (inline tiny wrappers + single-caller internal functions + collapsed atomics).
            5 => InlineBudget {
                tiny_always: 9,
                single_caller_max: 220,
                hot_loop_max: 16,
                nested_loop_bonus: 8,
                normal_max: 9,
                const_arg_bonus: 8,
                const_arg_bonus_cap: 16,
                spec_arg_bonus: 24,
                spec_ceiling: 64,
                stack_arg_bonus: 4,
                leaf_bonus: 4,
                inline_hint_bonus: 12,
                inline_always_bonus: 36,
                always_folded_max: 24,
                always_raw_max: 400,
                hot_small_helper_max: 18,
                max_caller_insts: 1000,
                max_caller_slot_bytes: 16_384,
                max_inlines_per_caller: 48,
                is_round2: false,
            },
            // `-Oz`: size-first with zero/negative-size-growth single-caller & small hot-wrapper inlining
            // (eliminating a single-caller internal callee deletes its prologue/epilogue + call setup!).
            6 => InlineBudget {
                tiny_always: 9,
                single_caller_max: 300,
                hot_loop_max: 20,
                nested_loop_bonus: 12,
                normal_max: 9,
                const_arg_bonus: 10,
                const_arg_bonus_cap: 20,
                spec_arg_bonus: 28,
                spec_ceiling: 64,
                stack_arg_bonus: 3,
                leaf_bonus: 5,
                inline_hint_bonus: 12,
                inline_always_bonus: 36,
                always_folded_max: 24,
                always_raw_max: 400,
                hot_small_helper_max: 18,
                max_caller_insts: 1250,
                max_caller_slot_bytes: 16_384,
                max_inlines_per_caller: 56,
                is_round2: false,
            },
            // `-O3` / `-O4`: strict superset of `-O2` on every Round-1 parameter, paired with true bottom-up
            // CGSCC `inline -> simplify`, aggressive closure devirtualization (`spec_arg_bonus: 240`, ceiling `320`
            // tapered at `>= 500`/`>= 900`), constant-arg branch-collapse atomics (`always_folded_max: 120`, raw `<= 600`),
            // and I-cache-disciplined multi-caller caps (`max_caller_insts: 1850`, `max_inlines_per_caller: 50`) so
            // `-O3` strictly beats `-O2` on large multi-crate binaries (`rustc` Stage-2) as well as hot kernels!
            3 | 4 => InlineBudget {
                tiny_always: 18,
                single_caller_max: 260,
                hot_loop_max: 100,
                nested_loop_bonus: 24,
                normal_max: 40,
                const_arg_bonus: 34,
                const_arg_bonus_cap: 85,
                spec_arg_bonus: 240,
                spec_ceiling: 320,
                stack_arg_bonus: 14,
                leaf_bonus: 20,
                inline_hint_bonus: 48,
                inline_always_bonus: 80,
                always_folded_max: 120,
                always_raw_max: 600,
                hot_small_helper_max: 80,
                max_caller_insts: 1850,
                max_caller_slot_bytes: 36_864,
                max_inlines_per_caller: 50,
                is_round2: false,
            },
            // `-O2` (and default): strong balanced 1-round Fat-LTO + constant-arg atomic collapse.
            _ => InlineBudget {
                tiny_always: 18,
                single_caller_max: 220,
                hot_loop_max: 90,
                nested_loop_bonus: 20,
                normal_max: 40,
                const_arg_bonus: 30,
                const_arg_bonus_cap: 75,
                spec_arg_bonus: 120,
                spec_ceiling: 200,
                stack_arg_bonus: 12,
                leaf_bonus: 18,
                inline_hint_bonus: 45,
                inline_always_bonus: 64,
                always_folded_max: 120,
                always_raw_max: 600,
                hot_small_helper_max: 64,
                max_caller_insts: 1800,
                max_caller_slot_bytes: 32_768,
                max_inlines_per_caller: 48,
                is_round2: false,
            },
        }
    }

    /// Surgical Round-2 `-O3`/`-O4` budget: Round-1 CGSCC already ran the full `-O3 >= -O2` budget,
    /// so Round-2 targets: (a) newly devirtualized `VAL_FLAG_SPEC` closure/vtable calls (`<= 240`, tapered
    /// at `>= 500`/`>= 900`), (b) `#[inline(always)]` (`folded <= 120`) & hot `#[inline]` helpers (`<= 64`,
    /// tapered to `36` at `>= 800`), (c) `loop_depth >= 1` inner loops (`<= 88`), and (d) single-caller (`<= 100`),
    /// while capping `[4K..16K)` caller growth!
    fn for_mode_round2(mode: u8) -> Self {
        match mode {
            3 | 4 => InlineBudget {
                tiny_always: 0,
                single_caller_max: 100,
                hot_loop_max: 88,
                nested_loop_bonus: 20,
                normal_max: 0,
                const_arg_bonus: 0,
                const_arg_bonus_cap: 0,
                spec_arg_bonus: 200,
                spec_ceiling: 240,
                stack_arg_bonus: 0,
                leaf_bonus: 16,
                inline_hint_bonus: 0,
                inline_always_bonus: 0,
                always_folded_max: 120,
                always_raw_max: 600,
                hot_small_helper_max: 48,
                max_caller_insts: 1150,
                max_caller_slot_bytes: 24_576,
                max_inlines_per_caller: 10,
                is_round2: true,
            },
            _ => Self::for_mode(mode),
        }
    }
}

const TINY_LEAF_MAX_COST: usize = 8;
/// Explicit `#[inline]` / `#[inline(always)]` leaf wrappers (e.g. `core::ptr::write::<TraitItem>` for large structs,
/// `core::ptr::read::<T>`, `SmallVec` accessors) qualify for tiny-leaf bypass up to 14 hot cost points.
const TINY_INLINE_LEAF_MAX_COST: usize = 14;
/// Small `LockGuard::drop` / `MutexGuard::drop` wrappers (`casalb` fast unlock + 1 cold `RawMutex::unlock_slow`)
/// have ~15–20 hot SSA ops and qualify for tiny-leaf inlining on hot exits and medium-caller cleanup pads.
const TINY_DROP_HELPER_MAX_COST: usize = 22;
const TINY_LEAF_MAX_TOTAL_INSTS: usize = 64;
const TINY_LEAF_MAX_DEPTH: u8 = 12;
const TINY_LEAF_MAX_CALLER_INSTS: usize = 12_000;
const TINY_LEAF_MAX_INLINES_PER_CALLER: usize = 256;
/// Cap chained cleanup landing-pad inlining (`ci.lpad.is_some() && sum.has_lpad`) on giant callers so hot medium
/// functions (`intern_predicate`/`intern_ty`/`mk_args`/`mk_type_list`) inline `TypedArena::alloc` while 2,000-insn
/// visitors (`FnCtxt::resolve_type_vars_in_body`) don't absorb 20+ drop pads and bloat `__text`!
const CHAINED_LPAD_MAX_CALLER_INSTS: usize = 900;
const CHAINED_LPAD_MAX_PER_CALLER: usize = 6;
const CHAINED_LPAD_SMALL_INLINE_MAX_PER_CALLER: usize = 10;
const INLINE_SMALL_MAX_COST: usize = 48;

/// Precomputed summary for one candidate callee (recomputed after its SCC level finishes).
#[derive(Clone, Copy, Default)]
struct CalleeSummary {
    eligible: bool,
    is_leaf: bool,
    is_small_drop_helper: bool,
    /// Wave 119 (#A): Tiny (`<= 40` hot insns, loop-free, lpad-free) closure / `FnOnce` / `FnMut` / `TypeVisitor`
    /// callback that inlines aggressively at `-O3` even through 2–3 wrapper layers and in Round 2!
    is_tiny_closure: bool,
    alloc_wrapper_kind: u8,
    has_lpad: bool,
    n_lpad_blks: u8,
    has_catch_lpad: bool,
    has_loop: bool,
    /// True (when `has_loop`) if entry block `0` can reach a normal `Ret`/`TailCall` via non-cold blocks without
    /// entering any loop header (e.g. `Option<DefId>::decode` / `NodeId::decode` / `leb128` 1-byte fast path).
    has_loop_bypass: bool,
    /// True if the callee touches any float (`F32`/`F64`) or 128-bit SIMD (`V128`) SSA values.
    has_vec_or_fp: bool,
    /// Rust item attribute hints (`FN_HINT_*` from `ModuleBuf::fn_hints`).
    hint: u8,
    /// Hot-path cost (cold panic/landing-pad/error blocks are discounted to 1 flat point each so `slice[i]`,
    /// `unwrap()`, `Vec::push`, and `RawTable::find` are judged on their tiny hot fast path!).
    eff_cost: usize,
    /// Wave 116: Exact instruction+phi count of NON-cold blocks only (cold panic/fmt/grow/lpad tails excluded).
    hot_insts: usize,
    /// Total raw instructions (including cold blocks) used to cap caller growth (`max_caller_insts`).
    total_insts: usize,
    slot_bytes: u32,
}

impl CalleeSummary {
    /// True for tiny 1–6 insn leaf helpers (`f64::to_bits`, `needs_drop`, `Layout::size`, `with_addr`,
    /// `align_to`, `align_down`, `checked_sub`), `#[inline]` leaf wrappers up to 14 hot insns, AND tiny
    /// `NO_UNWIND` `LockGuard::drop` / `drop_in_place` wrappers where replacing `bl` with inline ops shrinks
    /// AND speeds up even large callers and cleanup landing pads!
    #[inline]
    fn is_tiny_leaf(self) -> bool {
        let cost_limit = if self.is_small_drop_helper {
            TINY_DROP_HELPER_MAX_COST
        } else if (self.hint & (FN_HINT_INLINE | FN_HINT_INLINE_ALWAYS)) != 0 {
            TINY_INLINE_LEAF_MAX_COST
        } else {
            TINY_LEAF_MAX_COST
        };
        self.eligible
            && (self.hint & FN_HINT_INLINE_NEVER) == 0
            && (self.is_leaf
                || self.is_small_drop_helper
                || (self.alloc_wrapper_kind == 1 && self.total_insts <= 6))
            && !self.has_loop
            && self.eff_cost <= cost_limit
            && self.total_insts <= TINY_LEAF_MAX_TOTAL_INSTS
    }
}

/// Fast RPO back-edge check returning `(has_hot_loop, has_loop_bypass)`:
/// - `has_hot_loop`: true if any non-cold block has an RPO back-edge.
/// - `has_loop_bypass`: true (when `has_hot_loop`) iff entry block `0` can reach a normal `Ret`/`TailCall`
///   via non-cold blocks WITHOUT entering any hot loop header (e.g. `Option<DefId>::decode` / `NodeId::decode`
///   1-byte LEB128 fast path, vs `compute_bench` kernels whose loop post-dominates entry).
fn fn_hot_loop_info(f: &SsaFn, cold_blks: &[bool]) -> (bool, bool) {
    let nb = f.blocks.len();
    if nb == 0 {
        return (false, false);
    }
    if nb == 1 {
        let mut self_loop = false;
        f.blocks[0].for_each_succ(|s| {
            if s.0 == 0 {
                self_loop = true;
            }
        });
        return (self_loop, false);
    }
    if !crate::has_possible_cycle(f) {
        return (false, false);
    }
    let rpo = f.rpo();
    let mut rpo_idx = vec![u32::MAX; nb];
    for (i, &b) in rpo.iter().enumerate() {
        rpo_idx[b.index()] = i as u32;
    }
    let mut is_loop_hdr = vec![false; nb];
    let mut has_loop = false;
    for &b in &rpo {
        let bi = b.index();
        if cold_blks[bi] {
            continue;
        }
        let my_rpo = rpo_idx[bi];
        f.blocks[bi].for_each_succ(|s| {
            let si = s.index();
            if si < nb && rpo_idx[si] <= my_rpo {
                has_loop = true;
                is_loop_hdr[si] = true;
            }
        });
    }
    if !has_loop || is_loop_hdr[0] {
        return (has_loop, false);
    }
    let mut seen = vec![false; nb];
    let mut stack = Vec::with_capacity(nb.min(32));
    seen[0] = true;
    stack.push(0usize);
    let mut has_bypass = false;
    while let Some(u) = stack.pop() {
        match &f.blocks[u].term {
            Terminator::Ret(_) | Terminator::TailCall { .. } => {
                has_bypass = true;
                break;
            }
            _ => {
                f.blocks[u].for_each_succ(|s| {
                    let si = s.index();
                    if si < nb && !seen[si] && !cold_blks[si] && !is_loop_hdr[si] {
                        seen[si] = true;
                        stack.push(si);
                    }
                });
            }
        }
    }
    (true, has_bypass)
}

/// Identifies cold blocks inside `f` (landing pads, `Trap`/`Unreachable`, cold panic/abort calls, plus 2-pass
/// backward propagation for blocks whose every successor is cold — e.g. panic formatting setup blocks).
fn compute_cold_blocks(f: &SsaFn, cold_fns: &[bool], imports: &[String]) -> Vec<bool> {
    let nb = f.blocks.len();
    let mut cold = vec![false; nb];
    if nb == 0 {
        return cold;
    }
    let n_fns = cold_fns.len();
    for (bi, b) in f.blocks.iter().enumerate() {
        if b.is_cold || matches!(b.term, Terminator::Trap | Terminator::Unreachable) {
            cold[bi] = true;
        }
        for inst in &b.insts {
            if let Inst::Call(ci) = inst {
                if let Some(lp) = ci.lpad
                    && lp.index() < nb
                {
                    cold[lp.index()] = true;
                }
                let calls_cold = match ci.target {
                    CallTarget::Direct(c) => (c as usize) < n_fns && cold_fns[c as usize],
                    CallTarget::Ext(imp) => is_cold_ext_import(imports, imp),
                    CallTarget::Indirect(_) => false,
                };
                if calls_cold {
                    // Any block invoking a cold panic/abort/OOM/grow-error function is cold!
                    cold[bi] = true;
                }
            }
        }
        if let Terminator::TailCall { target, .. } = &b.term {
            let tail_cold = match *target {
                CallTarget::Direct(c) => (c as usize) < n_fns && cold_fns[c as usize],
                CallTarget::Ext(imp) => is_cold_ext_import(imports, imp),
                CallTarget::Indirect(_) => false,
            };
            if tail_cold {
                cold[bi] = true;
            }
        }
    }
    // Never mark entry block 0 cold inside a non-cold function.
    cold[0] = false;
    // Multi-pass backward propagation: if every successor of `bi > 0` is cold (and `bi` has at least one succ,
    // i.e., not `Ret`), `bi` is cold — covers multi-field cleanup/drop chains ending in `__Unwind_Resume` + `Trap`!
    for _ in 0..8 {
        let mut changed = false;
        for bi in (1..nb).rev() {
            if cold[bi] {
                continue;
            }
            if matches!(f.blocks[bi].term, Terminator::Ret(_) | Terminator::TailCall { .. }) {
                continue;
            }
            let mut has_succ = false;
            let mut all_cold = true;
            f.blocks[bi].term.for_each_succ(|s| {
                has_succ = true;
                if s.index() >= nb || !cold[s.index()] {
                    all_cold = false;
                }
            });
            if has_succ && all_cold {
                cold[bi] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    cold
}

fn summarize_callee(f: &SsaFn, hint: u8, cold_fns: &[bool], imports: &[String]) -> CalleeSummary {
    if f.is_cold
        || (hint & (FN_HINT_INLINE_NEVER | FN_HINT_COLD)) != 0
        || f.blocks.is_empty()
        || !f.blocks[0].phis.is_empty()
    {
        return CalleeSummary::default();
    }
    let cold_blks = compute_cold_blocks(f, cold_fns, imports);
    let mut is_leaf = true;
    let mut hot_lock_calls = 0usize;
    let mut hot_other_calls = 0usize;
    let mut has_lpad = false;
    let mut n_lpad_blks: u8 = 0;
    let mut seen_lpad_blks: [u32; 8] = [u32::MAX; 8];
    let mut has_catch_lpad = false;
    let mut eff_cost = 0usize;
    let mut hot_insts = 0usize;
    let mut total_insts = 0usize;
    for (bi, b) in f.blocks.iter().enumerate() {
        let blk_cold = cold_blks[bi];
        let blk_n = b.insts.len() + b.phis.len();
        total_insts += blk_n;
        if !blk_cold {
            hot_insts += blk_n;
            eff_cost += b.phis.len();
        } else {
            // 1 flat point per cold block so hot-path cost reflects the actual fast path!
            eff_cost += 1;
        }
        for inst in &b.insts {
            match inst {
                Inst::ParamAddr { .. } => return CalleeSummary::default(),
                Inst::Param { .. } | Inst::Copy { .. } => {}
                Inst::Const { .. } | Inst::Const128 { .. } => {
                    if !blk_cold {
                        eff_cost += 1;
                    }
                }
                Inst::Call(ci) => {
                    if let Some(lp) = ci.lpad {
                        has_lpad = true;
                        let lp0 = lp.0;
                        let k = (n_lpad_blks as usize).min(seen_lpad_blks.len());
                        if !seen_lpad_blks[..k].contains(&lp0) {
                            if k < seen_lpad_blks.len() {
                                seen_lpad_blks[k] = lp0;
                            }
                            n_lpad_blks = n_lpad_blks.saturating_add(1);
                        }
                        if ci.lpad_catch {
                            has_catch_lpad = true;
                        }
                    }
                    if !blk_cold {
                        let is_mem_intr =
                            matches!(ci.target, CallTarget::Ext(imp) if is_mem_intrinsic_ext(imports, imp));
                        let is_thin_lock =
                            matches!(ci.target, CallTarget::Ext(imp) if is_thin_lock_ext(imports, imp));
                        if is_mem_intr {
                            // `memcpy`/`memmove`/`memset`/`bzero` are lowered inline by `mem_opt::lower_mem_intrinsics`,
                            // so single-`MemCpy` wrappers like `core::ptr::write::<TraitItem>` remain true leaves!
                            eff_cost += 1;
                        } else if is_thin_lock {
                            hot_lock_calls += 1;
                            eff_cost += 1;
                            if hot_lock_calls > 1 {
                                is_leaf = false;
                            }
                        } else {
                            is_leaf = false;
                            hot_other_calls += 1;
                            eff_cost += 2;
                        }
                    }
                }
                _ => {
                    if !blk_cold {
                        eff_cost += 1;
                    }
                }
            }
        }
        match &b.term {
            Terminator::TailCall { target, .. } => {
                if !blk_cold {
                    let is_thin_lock =
                        matches!(*target, CallTarget::Ext(imp) if is_thin_lock_ext(imports, imp));
                    if is_thin_lock && hot_lock_calls == 0 {
                        hot_lock_calls += 1;
                        eff_cost += 1;
                    } else {
                        is_leaf = false;
                        hot_other_calls += 1;
                        eff_cost += 2;
                    }
                }
            }
            Terminator::Jump(_) | Terminator::Ret(_) | Terminator::Unreachable => {}
            _ => {
                if !blk_cold {
                    eff_cost += 1;
                }
            }
        }
    }
    let (has_loop, has_loop_bypass) = fn_hot_loop_info(f, &cold_blks);
    let has_vec_or_fp = f.val_ty.iter().any(|t| t.is_float() || t.is_vec());
    let slot_bytes: u32 = f.slots.iter().filter(|s| !s.dead).map(|s| s.size).fold(0u32, u32::saturating_add);
    let is_small_drop_helper = !has_lpad
        && !has_loop
        && total_insts <= 48
        && eff_cost <= TINY_DROP_HELPER_MAX_COST
        && hot_other_calls == 0
        && (is_lock_guard_drop_name(&f.name) || (f.name.contains("drop_in_place") && eff_cost <= 12 && is_leaf));
    let is_tiny_closure = !has_lpad
        && !has_loop
        && eff_cost <= 40
        && hot_insts <= 40
        && total_insts <= 72
        && is_closure_callee_name(&f.name);
    let raw_alloc_kind = rust_alloc_wrapper_kind(&f.name);
    let alloc_max_insts = match raw_alloc_kind {
        1 => 96,
        2 => 120,
        3 => 200,
        4 => 600,
        _ => 0,
    };
    let alloc_wrapper_kind = if raw_alloc_kind != 0
        && total_insts <= alloc_max_insts
        && (if raw_alloc_kind == 4 { !has_catch_lpad && n_lpad_blks <= 2 } else { !has_lpad && !has_loop })
    {
        raw_alloc_kind
    } else {
        0
    };
    CalleeSummary {
        eligible: true,
        is_leaf,
        is_small_drop_helper,
        is_tiny_closure,
        alloc_wrapper_kind,
        has_lpad,
        n_lpad_blks,
        has_catch_lpad,
        has_loop,
        has_loop_bypass,
        has_vec_or_fp,
        hint,
        eff_cost,
        hot_insts,
        total_insts,
        slot_bytes,
    }
}

/// Optional bottom-up CGSCC simplification context passed from `optimize_module_with_hook` into `inline.rs`.
/// At `-O3`/`-O4` (`full_cgscc = true`), every modified callee in SCC level `lv` that has callers at higher levels
/// immediately runs `mem2reg -> lower_mem_intrinsics -> (sroa -> mem2reg)x2 -> sccp -> gvn(1)` and refreshes its
/// `CalleeSummary` BEFORE level `lv + 1` costs it!
pub(crate) struct CgsccCtx<'a> {
    pub(crate) vt_opt: Option<&'a FxMap<u32, u32>>,
    pub(crate) rodata_opt: Option<&'a [u8]>,
    pub(crate) ro_data_opt: Option<&'a crate::sccp::ReadOnlyData<'a>>,
    pub(crate) fn_attrs_opt: Option<&'a [crate::attrs::FnAttrs]>,
    pub(crate) mem_ids: crate::mem_opt::MemImportIds,
    pub(crate) opt_mode: u8,
    pub(crate) full_cgscc: bool,
    pub(crate) skip_mem2reg: bool,
    pub(crate) skip_sroa: bool,
    pub(crate) skip_sccp: bool,
    pub(crate) skip_gvn: bool,
    pub(crate) skip_mem_opt: bool,
}

/// Runs whole-program cross-crate bottom-up SCC Fat-LTO inlining across `fns` and returns total calls inlined.
pub fn run(fns: &mut [Option<SsaFn>], m: &ModuleBuf, cfg: &OptConfig) -> usize {
    run_with_ranges(fns, m, cfg, None).0
}

/// Whole-program bottom-up Fat-LTO inlining reusing precomputed `fn_ranges` (avoiding redundant scans of `m.ops`),
/// returning `(total_inlined, modified_fns)` so subsequent passes can skip functions untouched by inlining.
#[allow(dead_code)]
pub(crate) fn run_with_ranges(
    fns: &mut [Option<SsaFn>],
    m: &ModuleBuf,
    cfg: &OptConfig,
    fn_ranges_hint: Option<&[(u32, u32)]>,
) -> (usize, Vec<bool>) {
    let (tot, mod_fns, _) = run_with_budget(fns, m, cfg, fn_ranges_hint, InlineBudget::for_mode(cfg.opt_mode), None);
    (tot, mod_fns)
}

/// Whole-program bottom-up CGSCC Fat-LTO inlining, returning `(total_inlined, modified_fns, cgscc_simplified_fns)`.
pub(crate) fn run_with_cgscc(
    fns: &mut [Option<SsaFn>],
    m: &ModuleBuf,
    cfg: &OptConfig,
    fn_ranges_hint: Option<&[(u32, u32)]>,
    cgscc: Option<&CgsccCtx<'_>>,
) -> (usize, Vec<bool>, Vec<bool>) {
    run_with_budget(fns, m, cfg, fn_ranges_hint, InlineBudget::for_mode(cfg.opt_mode), cgscc)
}

/// Targeted Round-2 Fat-LTO inlining (`-O3`/`-O4`) using the lean Round-2 budget so newly devirtualized closures
/// and shrunk hot-loop helpers inline without adding depth-0 multi-caller I-cache bloat.
#[allow(dead_code)]
pub(crate) fn run_round2_with_ranges(
    fns: &mut [Option<SsaFn>],
    m: &ModuleBuf,
    cfg: &OptConfig,
    fn_ranges_hint: Option<&[(u32, u32)]>,
) -> (usize, Vec<bool>) {
    let (tot, mod_fns, _) =
        run_with_budget(fns, m, cfg, fn_ranges_hint, InlineBudget::for_mode_round2(cfg.opt_mode), None);
    (tot, mod_fns)
}

/// Targeted Round-2 Fat-LTO inlining with vtable/rodata specialization context.
pub(crate) fn run_round2_with_cgscc(
    fns: &mut [Option<SsaFn>],
    m: &ModuleBuf,
    cfg: &OptConfig,
    fn_ranges_hint: Option<&[(u32, u32)]>,
    cgscc: Option<&CgsccCtx<'_>>,
) -> (usize, Vec<bool>) {
    let (tot, mod_fns, _) =
        run_with_budget(fns, m, cfg, fn_ranges_hint, InlineBudget::for_mode_round2(cfg.opt_mode), cgscc);
    (tot, mod_fns)
}

fn run_with_budget(
    fns: &mut [Option<SsaFn>],
    m: &ModuleBuf,
    cfg: &OptConfig,
    fn_ranges_hint: Option<&[(u32, u32)]>,
    budget: InlineBudget,
    cgscc: Option<&CgsccCtx<'_>>,
) -> (usize, Vec<bool>, Vec<bool>) {
    let n = fns.len();
    if n == 0 || cfg.opt_mode == 0 {
        return (0, vec![false; n], vec![false; n]);
    }

    // 1. Build whole-program call graph, total direct call-site counts, and address-taken / exported flags in parallel.
    let mut callees: Vec<Vec<u32>> = vec![Vec::new(); n];
    let call_counts: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
    let caller_fn_counts: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
    let addr_taken: Vec<std::sync::atomic::AtomicBool> = (0..n).map(|_| std::sync::atomic::AtomicBool::new(false)).collect();

    let canon_of = compute_canon_of(m, fns);
    // Lower `core::hint::unreachable_unchecked` calls/branches to `Terminator::Unreachable` before building the
    // call graph & callee summaries (deletes `bl unreachable_unchecked` and dead branches across all of `rustc`!).
    lower_unreachable_unchecked(fns, m, &canon_of);
    // Wave 123 (`#3385` `base64-simd` / `uuid-simd` `vsimd::unified::*`): Fold intra-block `SlotStore(const) ->
    // SlotLoad -> BrIf/BrICmp/Switch` branches on escaped slots BEFORE Tarjan SCC builds the call graph!
    // `vsimd::unified::{and, or, lt, add, sub_sat}` store `is_pod_type!(V, V256) == false` through an escaped mega-slot
    // (`s0: 3776B`, escaped by `tc(&a)`), leaving a dead `if false` branch with a self-recursive call to `unified::*`
    // alive during Stage 2 so Tarjan SCC falsely marks them recursive and blocks all `#[inline(always)]` inlining!
    if !budget.is_round2 && cfg.opt_mode >= 2 {
        fold_pre_scc_const_slot_branches(fns, cgscc);
    }
    let canon_of_ref: &[u32] = &canon_of;
    let resolve_canon = |id: u32| -> u32 { canon_of_ref.get(id as usize).copied().unwrap_or(id) };

    if (m.entry_func as usize) < n {
        addr_taken[m.entry_func as usize].store(true, Ordering::Relaxed);
        addr_taken[resolve_canon(m.entry_func) as usize].store(true, Ordering::Relaxed);
    }
    for &(_, fid) in &m.exports {
        if (fid as usize) < n {
            addr_taken[fid as usize].store(true, Ordering::Relaxed);
            addr_taken[resolve_canon(fid) as usize].store(true, Ordering::Relaxed);
        }
    }
    if let Some((pf, _)) = m.personality
        && (pf.0 as usize) < n
    {
        addr_taken[pf.0 as usize].store(true, Ordering::Relaxed);
        addr_taken[resolve_canon(pf.0) as usize].store(true, Ordering::Relaxed);
    }
    for r in m.relocs.iter().chain(m.tdata_relocs.iter()) {
        if let RelocTarget::Func(fid) = r.target
            && (fid.0 as usize) < n
        {
            addr_taken[fid.0 as usize].store(true, Ordering::Relaxed);
            addr_taken[resolve_canon(fid.0) as usize].store(true, Ordering::Relaxed);
        }
    }

    let ops = m.ops.as_slice();
    let owned_ranges: Vec<(u32, u32)>;
    let fn_ranges_ref: &[(u32, u32)] = match fn_ranges_hint {
        Some(r) => r,
        None => {
            owned_ranges = compute_fn_op_ranges(m);
            &owned_ranges
        }
    };
    let fn_hints_ref: &[u8] = &m.fn_hints;
    let hint_of = |fid: u32| -> u8 { fn_hints_ref.get(fid as usize).copied().unwrap_or(0) };
    let fns_ref: &[Option<SsaFn>] = fns;
    let callees_raw = DisjointMut::new(&mut callees);
    shared_pool().for_each_claimed(n, 32, |fid| {
        let mut edges: Vec<u32> = Vec::new();
        let mut all_callees: Vec<u32> = Vec::new();
        if let Some(f) = fns_ref[fid].as_ref() {
            if f.is_exported {
                addr_taken[fid].store(true, Ordering::Relaxed);
            }
            // Wave 122: Exclude provably non-inlinable cold/`#[inline(never)]` edges from the SCC callgraph
            // (while STILL updating `call_counts`, `caller_fn_counts` & `addr_taken` identically so `is_single_caller`
            // and `is_sole_caller_fn_leaf` stay 100% exact!) — shatters fake `hot_fn -> panic!/Diagnostic/#[inline(never)]
            // -> Debug::fmt -> hot_fn` SCC cycles so hot callees drop into true bottom-up CGSCC topological levels!
            let caller_is_alloc_grow = is_alloc_grow_caller_name(&f.name);
            let caller_can_inline = (!f.is_cold || caller_is_alloc_grow) && !f.blocks.is_empty();
            let caller_alloc_grow_only = f.is_cold && caller_is_alloc_grow;
            let callee_can_inline = |raw_c: u32, c: u32| -> bool {
                if !caller_can_inline
                    || (hint_of(raw_c) & FN_HINT_INLINE_NEVER) != 0
                    || (hint_of(c) & (FN_HINT_INLINE_NEVER | FN_HINT_COLD)) != 0
                {
                    return false;
                }
                let Some(cf) = fns_ref[c as usize].as_ref() else {
                    return false;
                };
                !cf.is_cold
                    && (!caller_alloc_grow_only
                        || rust_alloc_wrapper_kind(&cf.name) != 0
                        || is_closure_callee_name(&cf.name))
            };
            for b in &f.blocks {
                for inst in &b.insts {
                    match inst {
                        Inst::Call(ci) => {
                            if let CallTarget::Direct(raw_c) = ci.target
                                && (raw_c as usize) < n
                            {
                                let c = canon_of_ref[raw_c as usize];
                                call_counts[c as usize].fetch_add(1, Ordering::Relaxed);
                                all_callees.push(c);
                                if callee_can_inline(raw_c, c) {
                                    edges.push(c);
                                }
                            }
                        }
                        Inst::GlobalAddr { kind: GlobalKind::Func(raw_c), .. } => {
                            if (*raw_c as usize) < n {
                                let c = canon_of_ref[*raw_c as usize];
                                addr_taken[c as usize].store(true, Ordering::Relaxed);
                            }
                        }
                        _ => {}
                    }
                }
                if let Terminator::TailCall { target: CallTarget::Direct(raw_c), .. } = b.term
                    && (raw_c as usize) < n
                {
                    let c = canon_of_ref[raw_c as usize];
                    call_counts[c as usize].fetch_add(1, Ordering::Relaxed);
                    all_callees.push(c);
                    if callee_can_inline(raw_c, c) {
                        edges.push(c);
                    }
                }
            }
        } else if let Some(&(st, en)) = fn_ranges_ref.get(fid)
            && en > st
        {
            // Unlifted fallback function: scan `m.ops[st..en]` so its callees are never falsely seen as single-caller!
            for op in &ops[st as usize..en as usize] {
                match op.code {
                    OP_CALL | OP_TAILCALL => {
                        let raw_c = op.a as usize;
                        if raw_c < n {
                            let c = canon_of_ref[raw_c] as usize;
                            call_counts[c].fetch_add(1, Ordering::Relaxed);
                            all_callees.push(c as u32);
                            addr_taken[c].store(true, Ordering::Relaxed);
                        }
                    }
                    OP_FUNCADDR => {
                        let raw_c = op.a as usize;
                        if raw_c < n {
                            let c = canon_of_ref[raw_c] as usize;
                            addr_taken[c].store(true, Ordering::Relaxed);
                        }
                    }
                    _ => {}
                }
            }
        }
        if all_callees.len() > 1 {
            all_callees.sort_unstable();
            all_callees.dedup();
        }
        for &c in &all_callees {
            caller_fn_counts[c as usize].fetch_add(1, Ordering::Relaxed);
        }
        if edges.len() > 1 {
            edges.sort_unstable();
            edges.dedup();
        }
        // SAFETY: disjoint `fid` per worker.
        unsafe {
            *callees_raw.get_mut(fid) = edges;
        }
    });

    // 2. Iterative Tarjan SCC decomposition (callees appear in lower SCCs than callers).
    let (scc_of, n_sccs) = tarjan_sccs(n, &callees);

    // Compute bottom-up DAG level per SCC (`level[s] = 0` for leaves, `1 + max(level[callee_scc])` for callers).
    // Tarjan emits SCCs in reverse topological order (callees first!), so one linear pass computes exact levels!
    let mut scc_members: Vec<Vec<u32>> = vec![Vec::new(); n_sccs];
    for (fid, &sid) in scc_of.iter().enumerate() {
        scc_members[sid as usize].push(fid as u32);
    }
    let mut scc_level = vec![0u32; n_sccs];
    let mut max_level = 0u32;
    for sid in 0..n_sccs {
        let mut lv = 0u32;
        for &u in &scc_members[sid] {
            for &v in &callees[u as usize] {
                let vs = scc_of[v as usize] as usize;
                if vs != sid {
                    lv = lv.max(scc_level[vs] + 1);
                }
            }
        }
        scc_level[sid] = lv;
        max_level = max_level.max(lv);
    }

    // Group lifted functions by level (skipping level 0? Wait: level 0 has only leaves/self-SCCs so no cross-SCC calls!).
    let mut by_level: Vec<Vec<u32>> = vec![Vec::new(); (max_level + 1) as usize];
    for (fid, f_opt) in fns.iter().enumerate() {
        if f_opt.is_some() {
            by_level[scc_level[scc_of[fid] as usize] as usize].push(fid as u32);
        }
    }

    // Snapshot cold functions across the whole module so `summarize_callee` discounts cold panic/error/grow blocks!
    let mut cold_fns: Vec<bool> = (0..n)
        .map(|fid| {
            let hint_cold = (m.fn_hint(fid as u32) & FN_HINT_COLD) != 0;
            let name_cold_grow = m.names.get(fid).is_some_and(|s| is_alloc_grow_caller_name(s));
            hint_cold
                || name_cold_grow
                || fns[fid].as_ref().map_or_else(
                    || m.names.get(fid).is_some_and(|s| is_cold_symbol_name(s)),
                    |f| f.is_cold || is_alloc_grow_caller_name(&f.name),
                )
        })
        .collect();
    for fid in 0..n {
        let c = canon_of[fid] as usize;
        if c < n && cold_fns[c] {
            cold_fns[fid] = true;
        }
    }
    let cold_fns_ref: &[bool] = &cold_fns;
    let imports_ref: &[String] = &m.imports;

    // Precompute initial summaries in parallel for all lifted functions.
    let mut summaries = vec![CalleeSummary::default(); n];
    let sum_raw = DisjointMut::new(&mut summaries);
    let fns_ref: &[Option<SsaFn>] = fns;
    shared_pool().for_each_claimed(n, 32, |fid| {
        if let Some(f) = fns_ref[fid].as_ref() {
            // SAFETY: disjoint `fid`.
            unsafe {
                *sum_raw.get_mut(fid) = summarize_callee(f, hint_of(fid as u32), cold_fns_ref, imports_ref);
            }
        }
    });

    let call_cnt_plain: Vec<usize> = call_counts.iter().map(|a| a.load(Ordering::Relaxed)).collect();
    let caller_fn_cnt_plain: Vec<usize> = caller_fn_counts.iter().map(|a| a.load(Ordering::Relaxed)).collect();
    let addr_plain: Vec<bool> = addr_taken.iter().map(|a| a.load(Ordering::Relaxed)).collect();

    // Precompute which functions actually have a caller at a strictly higher SCC level so CGSCC mid-inline
    // simplification only runs on callees that higher levels will inspect!
    let mut has_higher_caller = vec![false; n];
    for caller_fid in 0..n {
        let caller_lv = scc_level[scc_of[caller_fid] as usize];
        for &c in &callees[caller_fid] {
            let ci = c as usize;
            if ci < n && scc_level[scc_of[ci] as usize] < caller_lv {
                has_higher_caller[ci] = true;
            }
        }
    }
    let has_higher_caller_ref: &[bool] = &has_higher_caller;
    let vt_opt = cgscc.and_then(|cx| cx.vt_opt);

    // 3. Level-parallel bottom-up Fat-LTO / CGSCC inlining (with bounded thread-safe intra-SCC inlining)!
    // Functions at `lv` read callees at strictly lower levels `< lv` directly AND read compact eligible same-SCC
    // peers from an immutable pre-cloned snapshot `scc_clones`, so every function at `lv` runs in parallel with
    // 100% determinism and zero cycles!
    const INTRA_SCC_MAX_DEPTH: u8 = 2;
    const INTRA_SCC_MAX_PER_CALLER: usize = 16;
    let total_inlined = AtomicUsize::new(0);
    let mut modified_fns = vec![false; n];
    let mut cgscc_simplified = vec![false; n];
    let callees_ref: &[Vec<u32>] = &callees;
    for lv in 0..=max_level as usize {
        let work = &by_level[lv];
        if work.is_empty() {
            continue;
        }
        // Snapshot compact eligible members of non-trivial SCCs (`len >= 2`) at level `lv` so mutually-recursive
        // decoder/visitor/folder SCCs (`SpanData::decode` <-> `Option<SyntaxContext>::unwrap_or_else` <-> closure)
        // inline tiny/single-caller peers without data races or infinite expansion!
        let mut scc_clones: FxMap<u32, SsaFn> = FxMap::default();
        let mut scc_summaries: FxMap<u32, CalleeSummary> = FxMap::default();
        for &fid in work {
            let sid = scc_of[fid as usize] as usize;
            if scc_members[sid].len() < 2 {
                continue;
            }
            let sum = summaries[fid as usize];
            if !sum.eligible || (sum.hint & FN_HINT_INLINE_NEVER) != 0 {
                continue;
            }
            let is_sc = call_cnt_plain[fid as usize] == 1 && !addr_plain[fid as usize];
            let compact_peer = (sum.eff_cost <= 64 && sum.total_insts <= 180)
                || (is_sc
                    && ((sum.eff_cost <= 110 && sum.total_insts <= 260)
                        || ((budget.single_caller_max >= 260 || budget.is_round2)
                            && scc_members[sid].len() <= 8
                            && !sum.has_catch_lpad
                            && sum.n_lpad_blks <= 4
                            && sum.eff_cost <= 360
                            && sum.total_insts <= 800)));
            if compact_peer
                && let Some(f) = fns[fid as usize].as_ref()
                && !f.is_cold
            {
                scc_clones.insert(fid, f.clone());
                scc_summaries.insert(fid, sum);
            }
        }
        if lv == 0 && scc_clones.is_empty() {
            continue;
        }
        let scc_clones_ref = &scc_clones;
        let scc_summaries_ref = &scc_summaries;
        let fns_ptr = DisjointMut::new(fns);
        let sum_ptr = DisjointMut::new(&mut summaries);
        let mod_ptr = DisjointMut::new(&mut modified_fns);
        let cgscc_simp_ptr = DisjointMut::new(&mut cgscc_simplified);
        let scc_of_ref = &scc_of;
        let scc_level_ref = &scc_level;
        let call_cnt_ref = &call_cnt_plain;
        let caller_fn_cnt_ref = &caller_fn_cnt_plain;
        let addr_ref = &addr_plain;

        let run_one = |fid: u32| {
            // SAFETY: `fid` is unique inside `by_level[lv]`. Cross-SCC callees have `scc_level < lv` (immutable
            // during `lv`); same-SCC peers are read strictly from immutable `scc_clones_ref` / `scc_summaries_ref`.
            let caller = match unsafe { fns_ptr.get_mut(fid as usize) }.as_mut() {
                Some(f) => f,
                None => return,
            };
            let _t = crate::timing::function("inline", caller);
            let caller_is_alloc_grow = is_alloc_grow_caller_name(&caller.name);
            let caller_alloc_grow_only = caller.is_cold && caller_is_alloc_grow;
            if (caller.is_cold && !caller_alloc_grow_only)
                || caller.blocks.is_empty()
                || (budget.is_round2 && is_cold_diag_caller_name(&caller.name))
            {
                return;
            }
            let my_scc = scc_of_ref[fid as usize];
            let my_lv = lv as u32;
            // Fast early-exit BEFORE `estimate_loop_info` / `compute_cold_blocks` / `val_flags` when `caller` has
            // zero eligible lower-level or same-SCC callees!
            let has_any_eligible_callee = callees_ref[fid as usize].iter().any(|&c| {
                let ci = c as usize;
                if ci >= n || c == fid {
                    return false;
                }
                if scc_of_ref[ci] != my_scc {
                    scc_level_ref[scc_of_ref[ci] as usize] < my_lv && unsafe { *sum_ptr.get_mut(ci) }.eligible
                } else {
                    scc_clones_ref.contains_key(&c)
                }
            });
            if !has_any_eligible_callee || !crate::check::allows(fid, "inline") {
                return;
            }
            let mut inlined_here = 0usize;
            let mut normal_inlines = 0usize;
            let mut tiny_inlines = 0usize;
            let mut intra_scc_inlines = 0usize;
            let mut chained_lpad_inlines = 0usize;
            let mut did_const_collapse = false;
            let mut fold_scratch = FoldScratch::default();

            // Count non-cold calls in `caller` so we don't inline unhinted loop-bearing callees into non-loop
            // multi-call orchestrators like `main()` (which would spill loop regs / NEON `Q` regs across sibling calls).
            let caller_hot_calls: usize = {
                let mut cnt = 0usize;
                for b in &caller.blocks {
                    if b.is_cold || matches!(b.term, Terminator::Trap | Terminator::Unreachable) {
                        continue;
                    }
                    for inst in &b.insts {
                        if let Inst::Call(ci) = inst {
                            let is_cold_call = match ci.target {
                                CallTarget::Direct(c) => (c as usize) < n && cold_fns_ref[c as usize],
                                CallTarget::Ext(imp) => is_cold_ext_import(imports_ref, imp),
                                CallTarget::Indirect(_) => false,
                            };
                            if !is_cold_call {
                                cnt += 1;
                            }
                        }
                    }
                    if let Terminator::TailCall { target, .. } = &b.term {
                        let is_cold_call = match *target {
                            CallTarget::Direct(c) => (c as usize) < n && cold_fns_ref[c as usize],
                            CallTarget::Ext(imp) => is_cold_ext_import(imports_ref, imp),
                            CallTarget::Indirect(_) => false,
                        };
                        if !is_cold_call {
                            cnt += 1;
                        }
                    }
                }
                cnt
            };

            // Compute approximate loop depth + whether each loop shares sibling calls (e.g. `main`'s outer loop
            // calling `black_box` + `clamp_select_loop`, where inlining a loop callee would force NEON `Q` regs to
            // spill across the sibling call!), plus cold-block flags inside `caller`.
            let (mut blk_depth, mut blk_loop_sibling_call) =
                estimate_loop_info(caller, cold_fns_ref, imports_ref, n);
            let mut blk_cold = compute_cold_blocks(caller, cold_fns_ref, imports_ref);
            let caller_diag_tiny_only = is_cold_diag_caller_name(&caller.name);
            let mut blk_inline_depth: Vec<u8> = vec![0; caller.blocks.len()];
            let mut blk_scc_depth: Vec<u8> = vec![0; caller.blocks.len()];
            let mut blk_scc_origin: Vec<u32> = vec![fid; caller.blocks.len()];
            let mut caller_insts: usize = caller
                .blocks
                .iter()
                .enumerate()
                .map(|(b_i, b)| {
                    let bn = b.insts.len() + b.phis.len();
                    if blk_cold[b_i] { (bn + 3) / 4 } else { bn }
                })
                .sum();
            let mut raw_caller_insts: usize = caller.inst_count();
            let mut caller_slot_bytes: u32 =
                caller.slots.iter().filter(|s| !s.dead).map(|s| s.size).fold(0u32, u32::saturating_add);

            // Track constants (including exact u64 integer values for branch-collapse cost folding!),
            // fn-ptr/vtable/rodata specialization args (propagated across local stack slots for closure captures!),
            // and `StackAddr`s defined in `caller`.
            let (mut val_flags, mut const_vals, mut val_slot, mut slot_spec) =
                collect_const_and_stack_vals(caller, vt_opt);

            let mut bi = 0usize;
            while bi < caller.blocks.len() {
                let normal_budget_ok =
                    caller_insts < budget.max_caller_insts && normal_inlines < budget.max_inlines_per_caller;
                let always_cap = budget.max_caller_insts.max(2200);
                let always_budget_ok =
                    caller_insts < always_cap && normal_inlines < budget.max_inlines_per_caller.max(64);
                let tiny_budget_ok =
                    caller_insts < TINY_LEAF_MAX_CALLER_INSTS && tiny_inlines < TINY_LEAF_MAX_INLINES_PER_CALLER;
                if !normal_budget_ok && !always_budget_ok && !tiny_budget_ok {
                    break;
                }
                let cur_in_depth = blk_inline_depth[bi];
                let cur_scc_depth = blk_scc_depth[bi];
                let cur_scc_origin = blk_scc_origin[bi];
                let bi_is_cold = blk_cold[bi] || caller_diag_tiny_only;
                let loop_d = blk_depth[bi];
                let loop_sib_call = blk_loop_sibling_call[bi];
                let allow_normal = normal_budget_ok && cur_in_depth <= 2 && !bi_is_cold && !caller_alloc_grow_only;
                let allow_always = (normal_budget_ok || (always_budget_ok && (!budget.is_round2 || loop_d > 0)))
                    && cur_in_depth <= 4
                    && (!bi_is_cold || caller_alloc_grow_only);
                let allow_tiny = tiny_budget_ok && cur_in_depth < TINY_LEAF_MAX_DEPTH && !caller_alloc_grow_only;
                // Wave 122 / Wave 126: Pure-leaf sole-caller-fn kernel budget (e.g. `sha256_digest_round_x2` 32× inside
                // `sha256_digest_block_u32`, `blake3::portable::round` 7× `#[inline(always)]` inside `compress_pre` so
                // `[u32; 16]` state promotes to registers via SROA): ZERO cross-binary fanout (`caller_fn_cnt == 1 &&
                // !addr_taken` dead-strips the callee once all sites inline!).
                let sole_leaf_budget_ok = !bi_is_cold
                    && !caller_alloc_grow_only
                    && cur_in_depth <= 2
                    && caller_insts < 4096
                    && normal_inlines < 72
                    && budget.hot_small_helper_max >= 80;
                if !allow_normal && !allow_always && !allow_tiny && !sole_leaf_budget_ok {
                    bi += 1;
                    continue;
                }

                // Scan instructions of `caller.blocks[bi]` for the first eligible direct `Call`.
                let mut found_call: Option<(usize, u32, bool, bool, bool, bool, Vec<BlockId>, Option<usize>)> = None;
                for (ii, inst) in caller.blocks[bi].insts.iter().enumerate() {
                    let Inst::Call(ci) = inst else { continue };
                    let CallTarget::Direct(raw_callee) = ci.target else { continue };
                    if (raw_callee as usize) >= n {
                        continue;
                    }
                    if (hint_of(raw_callee) & FN_HINT_INLINE_NEVER) != 0 {
                        continue;
                    }
                    let callee_id = canon_of_ref[raw_callee as usize];
                    let cid = callee_id as usize;
                    if cid >= n || callee_id == fid {
                        continue;
                    }
                    let callee_scc = scc_of_ref[cid];
                    let is_same_scc = callee_scc == my_scc;
                    let (sum, cal) = if is_same_scc {
                        if cur_scc_depth >= INTRA_SCC_MAX_DEPTH
                            || intra_scc_inlines >= INTRA_SCC_MAX_PER_CALLER
                            || cur_scc_origin == callee_id
                        {
                            continue;
                        }
                        let (Some(&s), Some(c)) =
                            (scc_summaries_ref.get(&callee_id), scc_clones_ref.get(&callee_id))
                        else {
                            continue;
                        };
                        (s, c)
                    } else {
                        if scc_level_ref[callee_scc as usize] >= my_lv {
                            continue;
                        }
                        // SAFETY: `callee_id` has strictly lower `scc_level < my_lv`, immutable during level `lv`.
                        let s = unsafe { *sum_ptr.get_mut(cid) };
                        if !s.eligible {
                            continue;
                        }
                        let Some(c) = (unsafe { fns_ptr.get_mut(cid) }).as_ref() else { continue };
                        (s, c)
                    };
                    let grow_tiny_clos = sum.is_tiny_closure && caller_insts < 1000;
                    if caller_alloc_grow_only && sum.alloc_wrapper_kind == 0 && !grow_tiny_clos {
                        continue;
                    }
                    // Allow inlining callees with internal cleanup landing pads (`TypedArena::alloc`, `Vec::push`,
                    // `RawTable::insert`, `Box::new`) into callers with a cleanup `ci.lpad` ONLY up to
                    // `CHAINED_LPAD_MAX_CALLER_INSTS` (900) and `CHAINED_LPAD_MAX_PER_CALLER` (6), staying conservative
                    // on `catch_unwind` pads and giant visitors (`FnCtxt::resolve_type_vars_in_body`)!
                    let is_chained_lpad = ci.lpad.is_some() && sum.has_lpad;
                    let small_inline_lpad =
                        sum.eff_cost <= 30 && (sum.hint & (FN_HINT_INLINE | FN_HINT_INLINE_ALWAYS)) != 0;
                    let lpad_max_cnt = if small_inline_lpad {
                        CHAINED_LPAD_SMALL_INLINE_MAX_PER_CALLER
                    } else {
                        CHAINED_LPAD_MAX_PER_CALLER
                    };
                    if is_chained_lpad
                        && (ci.lpad_catch
                            || sum.has_catch_lpad
                            || caller_insts >= CHAINED_LPAD_MAX_CALLER_INSTS
                            || chained_lpad_inlines >= lpad_max_cnt)
                    {
                        continue;
                    }
                    let is_always_hint = (sum.hint & FN_HINT_INLINE_ALWAYS) != 0;
                    let is_inline_small = (sum.hint & FN_HINT_INLINE) != 0 && sum.eff_cost <= INLINE_SMALL_MAX_COST;
                    let is_single_caller = call_cnt_ref[cid] == 1 && !addr_ref[cid];
                    let r2_tiny_ok = !budget.is_round2
                        || (!bi_is_cold
                            && caller_insts < budget.max_caller_insts
                            && (loop_d > 0
                                || is_single_caller
                                || is_always_hint
                                || (sum.hint & FN_HINT_INLINE) != 0
                                || sum.is_small_drop_helper
                                || sum.is_tiny_closure
                                || sum.alloc_wrapper_kind != 0));
                    let cold_tiny_ok = !bi_is_cold
                        || sum.total_insts <= 12
                        || (sum.is_small_drop_helper && caller_insts < 1200)
                        || (sum.alloc_wrapper_kind == 1 && sum.total_insts <= 6);
                    let use_tiny_bypass = sum.is_tiny_leaf()
                        && allow_tiny
                        && r2_tiny_ok
                        && cold_tiny_ok
                        && (sum.eff_cost <= TINY_LEAF_MAX_COST || caller_insts < 2400);
                    let mut has_spec_arg = false;
                    let mut has_int_const_arg = false;
                    let n_const_args: usize = ci
                        .args
                        .iter()
                        .map(|(_, _, v)| {
                            let fl = val_flags.get(v.index()).copied().unwrap_or(0);
                            if (fl & VAL_FLAG_INT_CONST) != 0 {
                                has_int_const_arg = true;
                            }
                            if (fl & VAL_FLAG_SPEC) != 0 {
                                has_spec_arg = true;
                                2
                            } else if (fl & VAL_FLAG_CONST) != 0 {
                                1
                            } else {
                                0
                            }
                        })
                        .sum();
                    let has_stack_arg = ci
                        .args
                        .iter()
                        .any(|(_, _, v)| (val_flags.get(v.index()).copied().unwrap_or(0) & VAL_FLAG_STACK) != 0);
                    let is_sole_caller_fn_leaf = sole_leaf_budget_ok
                        && caller_fn_cnt_ref[cid] == 1
                        && !addr_ref[cid]
                        && sum.is_leaf
                        && !sum.has_loop
                        && !sum.has_lpad
                        && ((call_cnt_ref[cid] <= 40 && sum.eff_cost <= 96 && sum.total_insts <= 140)
                            || (is_always_hint
                                && (has_stack_arg || has_int_const_arg)
                                && call_cnt_ref[cid] <= 12
                                && sum.eff_cost <= 480
                                && sum.total_insts <= 720));
                    let allow_here = allow_normal
                        || is_sole_caller_fn_leaf
                        || ((is_always_hint
                            || has_spec_arg
                            || has_int_const_arg
                            || sum.is_tiny_closure
                            || sum.alloc_wrapper_kind != 0
                            || (budget.is_round2
                                && call_cnt_ref[cid] == 1
                                && loop_d >= 1
                                && !sum.has_lpad
                                && sum.total_insts <= 450)
                            || (is_inline_small && (normal_budget_ok || loop_d > 0)))
                            && allow_always);
                    if !allow_here && !use_tiny_bypass {
                        continue;
                    }
                    let mut cal_rpo_opt: Option<Vec<BlockId>> = None;
                    let mut eff_sum = sum;
                    let mut folded_insts_opt: Option<usize> = None;
                    if !use_tiny_bypass
                        && has_int_const_arg
                        && cal.blocks.len() > 1
                        && cal.blocks.len() <= 200
                        && sum.total_insts <= 800
                        && (sum.eff_cost > 12 || is_always_hint || sum.alloc_wrapper_kind != 0)
                    {
                        let rpo = cal.rpo();
                        if let Some(fc) = estimate_folded_cost_with_args(
                            cal,
                            &rpo,
                            &ci.args,
                            &val_flags,
                            &const_vals,
                            cold_fns_ref,
                            imports_ref,
                            &mut fold_scratch,
                        ) && fc.eff_cost < sum.eff_cost
                        {
                            eff_sum.eff_cost = fc.eff_cost;
                            eff_sum.total_insts = fc.total_insts.min(sum.total_insts);
                            eff_sum.hot_insts = eff_sum.hot_insts.min(eff_sum.total_insts);
                            eff_sum.has_loop = fc.has_loop;
                            if fc.eff_cost * 2 <= sum.eff_cost || sum.total_insts >= 40 {
                                folded_insts_opt = Some(eff_sum.total_insts);
                            }
                        }
                        cal_rpo_opt = Some(rpo);
                    }
                    let alloc_wrapper_ok = alloc_wrapper_should_inline(
                        sum,
                        eff_sum,
                        &ci.args,
                        &val_flags,
                        &const_vals,
                        n_const_args,
                        call_cnt_ref[cid],
                        loop_d,
                        caller_insts,
                        caller_is_alloc_grow,
                        &budget,
                    );
                    if caller_alloc_grow_only && !alloc_wrapper_ok && !grow_tiny_clos {
                        continue;
                    }
                    let sole_loop_closure_r2 = budget.is_round2
                        && call_cnt_ref[cid] == 1
                        && loop_d >= 1
                        && !sum.has_lpad
                        && sum.total_insts <= 450
                        && eff_sum.eff_cost <= 350;
                    let max_cap = if use_tiny_bypass {
                        TINY_LEAF_MAX_CALLER_INSTS
                    } else if is_sole_caller_fn_leaf {
                        budget.max_caller_insts.max(4096)
                    } else if is_always_hint
                        || alloc_wrapper_ok
                        || folded_insts_opt.is_some()
                        || sole_loop_closure_r2
                        || (is_inline_small && loop_d > 0)
                    {
                        always_cap
                    } else if is_single_caller || (call_cnt_ref[cid] <= 3 && loop_d >= 1 && !sum.has_lpad) {
                        budget.max_caller_insts + 256
                    } else {
                        budget.max_caller_insts
                    };
                    let eff_hot = eff_sum.hot_insts.min(eff_sum.total_insts);
                    let eff_weighted = eff_hot + (eff_sum.total_insts.saturating_sub(eff_hot) + 3) / 4;
                    let slot_cap = if is_always_hint && sum.is_leaf && eff_sum.eff_cost <= 48 {
                        budget.max_caller_slot_bytes.max(131_072)
                    } else {
                        budget.max_caller_slot_bytes
                    };
                    if caller_insts + eff_weighted > max_cap
                        || raw_caller_insts + eff_sum.total_insts > max_cap.saturating_mul(3)
                        || caller_slot_bytes.saturating_add(sum.slot_bytes) > slot_cap
                    {
                        continue;
                    }
                    if !use_tiny_bypass
                        && !alloc_wrapper_ok
                        && !is_sole_caller_fn_leaf
                        && !should_inline_with_raw(
                            eff_sum,
                            sum.total_insts,
                            is_single_caller,
                            call_cnt_ref[cid],
                            loop_d,
                            loop_sib_call,
                            caller_hot_calls,
                            caller_insts,
                            n_const_args,
                            has_spec_arg,
                            has_stack_arg,
                            &budget,
                        )
                    {
                        continue;
                    }
                    let cal_rpo = cal_rpo_opt.unwrap_or_else(|| cal.rpo());
                    if !abi_can_inline_call(ci, cal, &cal_rpo) {
                        continue;
                    }
                    if let Some(lp) = ci.lpad
                        && sum.has_lpad
                        && !can_chain_cleanup_lpad(caller, BlockId(bi as u32), lp, cal, &cal_rpo, imports_ref)
                    {
                        continue;
                    }
                    let keep_depth = is_tiny_or_hint(use_tiny_bypass, n_const_args > 0 || has_stack_arg, sum.hint);
                    found_call = Some((
                        ii,
                        callee_id,
                        use_tiny_bypass,
                        keep_depth,
                        is_chained_lpad,
                        is_same_scc,
                        cal_rpo,
                        folded_insts_opt,
                    ));
                    break;
                }

                if let Some((
                    call_idx,
                    callee_id,
                    is_tiny,
                    had_const_arg,
                    is_chained_lpad,
                    is_same_scc,
                    cal_rpo,
                    folded_insts_opt,
                )) = found_call
                {
                    let cal = if is_same_scc {
                        scc_clones_ref.get(&callee_id).unwrap()
                    } else {
                        // SAFETY: `callee_id` is read-only (`scc_level < my_lv`).
                        unsafe { fns_ptr.get_mut(callee_id as usize) }.as_ref().unwrap()
                    };
                    let before_blks = caller.blocks.len();
                    let before_slots = caller.slots.len();
                    let before_vals = caller.val_ty.len();
                    let before_bi_insts = caller.blocks[bi].insts.len();
                    if let Some(cont_bb) =
                        inline_normal_call(caller, BlockId(bi as u32), call_idx, cal, &cal_rpo, imports_ref)
                    {
                        inlined_here += 1;
                        if is_tiny {
                            tiny_inlines += 1;
                        } else {
                            normal_inlines += 1;
                        }
                        if is_same_scc {
                            intra_scc_inlines += 1;
                        }
                        if is_chained_lpad {
                            chained_lpad_inlines += 1;
                        }
                        let new_blks = caller.blocks.len();
                        let child_depth =
                            if is_tiny || had_const_arg || is_same_scc { cur_in_depth.saturating_add(1) } else { 3 };
                        let child_scc_depth = if is_same_scc { cur_scc_depth.saturating_add(1) } else { cur_scc_depth };
                        let child_scc_origin = if is_same_scc { callee_id } else { cur_scc_origin };
                        blk_depth.resize(new_blks, loop_d);
                        blk_loop_sibling_call.resize(new_blks, loop_sib_call);
                        blk_cold.resize(new_blks, bi_is_cold);
                        blk_inline_depth.resize(new_blks, child_depth);
                        blk_scc_depth.resize(new_blks, child_scc_depth);
                        blk_scc_origin.resize(new_blks, child_scc_origin);
                        // Continuation block stays at the caller's own inline depth so remaining calls in `bi` run!
                        blk_inline_depth[cont_bb.index()] = cur_in_depth;
                        blk_scc_depth[cont_bb.index()] = cur_scc_depth;
                        blk_scc_origin[cont_bb.index()] = cur_scc_origin;
                        blk_depth[cont_bb.index()] = loop_d;
                        blk_loop_sibling_call[cont_bb.index()] = loop_sib_call;
                        blk_cold[cont_bb.index()] = bi_is_cold;
                        val_flags.resize(caller.val_ty.len(), 0);
                        const_vals.resize(caller.val_ty.len(), 0);
                        val_slot.resize(caller.val_ty.len(), u32::MAX);
                        slot_spec.resize(caller.slots.len(), false);
                        // Mark statically dead folded branches FIRST so return-Phi & const propagation ignore them!
                        if folded_insts_opt.is_some() {
                            did_const_collapse = true;
                            for (idx, &old_b) in cal_rpo.iter().enumerate() {
                                let mapped = before_blks + 1 + idx;
                                if mapped < new_blks
                                    && !fold_scratch.reachable.get(old_b.index()).copied().unwrap_or(true)
                                {
                                    blk_cold[mapped] = true;
                                    blk_inline_depth[mapped] = u8::MAX;
                                }
                            }
                        }
                        // Also scan `caller.blocks[bi]` for any `emit_ty_convert` instructions appended to `call_bb`!
                        record_const_and_stack_in_block(
                            &caller.blocks[bi],
                            &mut val_flags,
                            &mut const_vals,
                            before_vals,
                            vt_opt,
                        );
                        let cont_idx = cont_bb.index();
                        let bi_after = caller.blocks[bi].insts.len();
                        let mut delta_insts = if bi_is_cold { (bi_after + 3) / 4 } else { bi_after };
                        let mut raw_delta_insts = bi_after;
                        // Wave 122: Scan cloned callee blocks BEFORE `cont_bb` so return values defined in the
                        // callee carry exact `VAL_FLAG_{CONST,INT_CONST,SPEC,STACK}` when `cont_bb` binds `orig_dst`!
                        for b in before_blks..new_blks {
                            let bn = caller.blocks[b].insts.len();
                            raw_delta_insts += bn;
                            if b != cont_idx {
                                blk_depth[b] = caller.blocks[b].loop_depth.max(loop_d);
                                blk_cold[b] = bi_is_cold || caller.blocks[b].is_cold || blk_inline_depth[b] == u8::MAX;
                            }
                            // Wave 116: Cold blocks cloned from a callee are split into `.text.cold` by `layout.rs`;
                            // charge 1/4 weight against `caller_insts` (preserving IR-size safety while preventing
                            // cold grow/panic tails from starving hot-path inlining!).
                            delta_insts += if blk_cold[b] { (bn + 3) / 4 } else { bn };
                            if b != cont_idx && blk_inline_depth[b] != u8::MAX {
                                record_const_and_stack_in_block(
                                    &caller.blocks[b],
                                    &mut val_flags,
                                    &mut const_vals,
                                    before_vals,
                                    vt_opt,
                                );
                            }
                        }
                        propagate_slot_spec_in_range(
                            caller,
                            bi,
                            (before_blks + 1)..new_blks,
                            &mut val_flags,
                            &mut val_slot,
                            &mut slot_spec,
                        );
                        // Wave 122: Propagate callee return constants/specs/stack-ptrs into `orig_dst` (`< before_vals`)
                        // bound via `Phi` or `Copy`/`Const` in `cont_bb` so chained calls (`Layout::new -> alloc`,
                        // `make_closure -> find`) fold and devirtualize in Round 1!
                        let vlen = val_flags.len().min(const_vals.len()).min(val_slot.len());
                        for phi in &caller.blocks[cont_idx].phis {
                            let di = phi.dst.index();
                            if di >= vlen {
                                continue;
                            }
                            let mut any_live = false;
                            let mut common_flags = VAL_FLAG_CONST | VAL_FLAG_INT_CONST | VAL_FLAG_SPEC | VAL_FLAG_STACK;
                            let mut agreed_const: Option<u64> = None;
                            let mut agreed_slot: Option<u32> = None;
                            let mut slot_ok = true;
                            for &(pred, pv) in &phi.args {
                                let pi = pred.index();
                                if pi < blk_inline_depth.len() && blk_inline_depth[pi] == u8::MAX {
                                    continue;
                                }
                                let pvi = pv.index();
                                if pvi >= vlen {
                                    common_flags = 0;
                                    slot_ok = false;
                                    break;
                                }
                                any_live = true;
                                common_flags &= val_flags[pvi];
                                if (common_flags & VAL_FLAG_INT_CONST) != 0 && phi.ty.is_scalar_gpr() {
                                    let v = const_vals[pvi] & phi.ty.mask_u64();
                                    match agreed_const {
                                        None => agreed_const = Some(v),
                                        Some(prev) if prev == v => {}
                                        Some(_) => common_flags &= !VAL_FLAG_INT_CONST,
                                    }
                                } else {
                                    common_flags &= !VAL_FLAG_INT_CONST;
                                }
                                if slot_ok {
                                    let s = val_slot[pvi];
                                    if s == u32::MAX {
                                        slot_ok = false;
                                    } else {
                                        match agreed_slot {
                                            None => agreed_slot = Some(s),
                                            Some(prev) if prev == s => {}
                                            Some(_) => slot_ok = false,
                                        }
                                    }
                                }
                            }
                            if any_live {
                                val_flags[di] |= common_flags;
                                if (common_flags & VAL_FLAG_INT_CONST) != 0
                                    && let Some(v) = agreed_const
                                {
                                    const_vals[di] = v;
                                }
                                if slot_ok && let Some(s) = agreed_slot {
                                    val_slot[di] = s;
                                }
                            }
                        }
                        record_const_and_stack_in_block(
                            &caller.blocks[cont_idx],
                            &mut val_flags,
                            &mut const_vals,
                            0,
                            vt_opt,
                        );
                        propagate_slot_spec_in_range(
                            caller,
                            cont_idx,
                            cont_idx..cont_idx,
                            &mut val_flags,
                            &mut val_slot,
                            &mut slot_spec,
                        );
                        let before_bi_w = if bi_is_cold { (before_bi_insts + 3) / 4 } else { before_bi_insts };
                        if let Some(folded_tot) = folded_insts_opt {
                            caller_insts = caller_insts.saturating_add(folded_tot);
                        } else {
                            caller_insts = caller_insts.saturating_sub(before_bi_w) + delta_insts;
                        }
                        raw_caller_insts = raw_caller_insts.saturating_sub(before_bi_insts) + raw_delta_insts;
                        for s in &caller.slots[before_slots..] {
                            if !s.dead {
                                caller_slot_bytes = caller_slot_bytes.saturating_add(s.size);
                            }
                        }
                    }
                    bi += 1;
                    continue;
                }

                // Also check `Terminator::TailCall { target: Direct(callee_id), args }`!
                let tail_cand = match &caller.blocks[bi].term {
                    Terminator::TailCall { target: CallTarget::Direct(raw_callee), args }
                        if (*raw_callee as usize) < n =>
                    {
                        let callee_id = canon_of_ref[*raw_callee as usize];
                        let cid = callee_id as usize;
                        let tail_info = if (hint_of(*raw_callee) & FN_HINT_INLINE_NEVER) == 0
                            && cid < n
                            && callee_id != fid
                        {
                            let callee_scc = scc_of_ref[cid];
                            let is_same_scc = callee_scc == my_scc;
                            if is_same_scc {
                                if cur_scc_depth < INTRA_SCC_MAX_DEPTH
                                    && intra_scc_inlines < INTRA_SCC_MAX_PER_CALLER
                                    && cur_scc_origin != callee_id
                                {
                                    scc_summaries_ref
                                        .get(&callee_id)
                                        .zip(scc_clones_ref.get(&callee_id))
                                        .map(|(&s, c)| (s, c, true))
                                } else {
                                    None
                                }
                            } else if scc_level_ref[callee_scc as usize] < my_lv {
                                // SAFETY: lower level is read-only.
                                let s = unsafe { *sum_ptr.get_mut(cid) };
                                unsafe { fns_ptr.get_mut(cid) }.as_ref().map(|c| (s, c, false))
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        if let Some((sum, cal, is_same_scc)) = tail_info {
                            let is_always_hint = (sum.hint & FN_HINT_INLINE_ALWAYS) != 0;
                            let is_inline_small = (sum.hint & FN_HINT_INLINE) != 0 && sum.eff_cost <= INLINE_SMALL_MAX_COST;
                            let is_single_caller = call_cnt_ref[cid] == 1 && !addr_ref[cid];
                            let r2_tiny_ok = !budget.is_round2
                                || (caller_insts < budget.max_caller_insts
                                    && (loop_d > 0
                                        || is_single_caller
                                        || is_always_hint
                                        || (sum.hint & FN_HINT_INLINE) != 0
                                        || sum.is_small_drop_helper
                                        || sum.is_tiny_closure
                                        || sum.alloc_wrapper_kind != 0));
                            let use_tiny_bypass = sum.is_tiny_leaf() && allow_tiny && r2_tiny_ok;
                            let mut has_spec_arg = false;
                            let mut has_int_const_arg = false;
                            let n_const_args: usize = args
                                .iter()
                                .map(|(_, _, v)| {
                                    let fl = val_flags.get(v.index()).copied().unwrap_or(0);
                                    if (fl & VAL_FLAG_INT_CONST) != 0 {
                                        has_int_const_arg = true;
                                    }
                                    if (fl & VAL_FLAG_SPEC) != 0 {
                                        has_spec_arg = true;
                                        2
                                    } else if (fl & VAL_FLAG_CONST) != 0 {
                                        1
                                    } else {
                                        0
                                    }
                                })
                                .sum();
                            let has_stack_arg = args
                                .iter()
                                .any(|(_, _, v)| (val_flags.get(v.index()).copied().unwrap_or(0) & VAL_FLAG_STACK) != 0);
                            let allow_here = allow_normal
                                || ((is_always_hint
                                    || has_spec_arg
                                    || has_int_const_arg
                                    || sum.is_tiny_closure
                                    || sum.alloc_wrapper_kind != 0
                                    || is_inline_small)
                                    && allow_always);
                            let grow_tiny_clos = sum.is_tiny_closure && caller_insts < 1000;
                            if sum.eligible
                                && (!caller_alloc_grow_only || sum.alloc_wrapper_kind != 0 || grow_tiny_clos)
                                && (allow_here || use_tiny_bypass)
                            {
                                let mut cal_rpo_opt: Option<Vec<BlockId>> = None;
                                let mut eff_sum = sum;
                                let mut folded_insts_opt: Option<usize> = None;
                                if !use_tiny_bypass
                                    && has_int_const_arg
                                    && cal.blocks.len() > 1
                                    && cal.blocks.len() <= 200
                                    && sum.total_insts <= 800
                                    && (sum.eff_cost > 12 || is_always_hint || sum.alloc_wrapper_kind != 0)
                                {
                                    let rpo = cal.rpo();
                                    if let Some(fc) = estimate_folded_cost_with_args(
                                        cal,
                                        &rpo,
                                        args,
                                        &val_flags,
                                        &const_vals,
                                        cold_fns_ref,
                                        imports_ref,
                                        &mut fold_scratch,
                                    ) && fc.eff_cost < sum.eff_cost
                                    {
                                        eff_sum.eff_cost = fc.eff_cost;
                                        eff_sum.total_insts = fc.total_insts.min(sum.total_insts);
                                        eff_sum.hot_insts = eff_sum.hot_insts.min(eff_sum.total_insts);
                                        eff_sum.has_loop = fc.has_loop;
                                        if fc.eff_cost * 2 <= sum.eff_cost || sum.total_insts >= 40 {
                                            folded_insts_opt = Some(eff_sum.total_insts);
                                        }
                                    }
                                    cal_rpo_opt = Some(rpo);
                                }
                                let alloc_wrapper_ok = alloc_wrapper_should_inline(
                                    sum,
                                    eff_sum,
                                    args,
                                    &val_flags,
                                    &const_vals,
                                    n_const_args,
                                    call_cnt_ref[cid],
                                    loop_d,
                                    caller_insts,
                                    caller_is_alloc_grow,
                                    &budget,
                                );
                                let max_cap = if use_tiny_bypass {
                                    TINY_LEAF_MAX_CALLER_INSTS
                                } else if is_always_hint
                                    || alloc_wrapper_ok
                                    || folded_insts_opt.is_some()
                                    || (is_inline_small && loop_d > 0)
                                {
                                    always_cap
                                } else if is_single_caller || (call_cnt_ref[cid] <= 3 && loop_d >= 1 && !sum.has_lpad) {
                                    budget.max_caller_insts + 256
                                } else {
                                    budget.max_caller_insts
                                };
                                let eff_hot = eff_sum.hot_insts.min(eff_sum.total_insts);
                                let eff_weighted = eff_hot + (eff_sum.total_insts.saturating_sub(eff_hot) + 3) / 4;
                                let slot_cap = if is_always_hint && sum.is_leaf && eff_sum.eff_cost <= 48 {
                                    budget.max_caller_slot_bytes.max(131_072)
                                } else {
                                    budget.max_caller_slot_bytes
                                };
                                if (!caller_alloc_grow_only || alloc_wrapper_ok || grow_tiny_clos)
                                    && caller_insts + eff_weighted <= max_cap
                                    && raw_caller_insts + eff_sum.total_insts <= max_cap.saturating_mul(3)
                                    && caller_slot_bytes.saturating_add(sum.slot_bytes) <= slot_cap
                                    && (use_tiny_bypass
                                        || alloc_wrapper_ok
                                        || should_inline_with_raw(
                                            eff_sum,
                                            sum.total_insts,
                                            is_single_caller,
                                            call_cnt_ref[cid],
                                            loop_d,
                                            loop_sib_call,
                                            caller_hot_calls,
                                            caller_insts,
                                            n_const_args,
                                            has_spec_arg,
                                            has_stack_arg,
                                            &budget,
                                        ))
                                    && abi_can_inline_tail(args, cal)
                                {
                                    Some((
                                        callee_id,
                                        use_tiny_bypass,
                                        is_tiny_or_hint(use_tiny_bypass, n_const_args > 0 || has_stack_arg, sum.hint),
                                        is_same_scc,
                                        cal_rpo_opt,
                                        folded_insts_opt,
                                    ))
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                if let Some((callee_id, is_tiny, had_const_arg, is_same_scc, cal_rpo_opt, folded_insts_opt)) = tail_cand {
                    let cal = if is_same_scc {
                        scc_clones_ref.get(&callee_id).unwrap()
                    } else {
                        // SAFETY: lower level is read-only.
                        unsafe { fns_ptr.get_mut(callee_id as usize) }.as_ref().unwrap()
                    };
                    let before_blks = caller.blocks.len();
                    let before_slots = caller.slots.len();
                    let before_vals = caller.val_ty.len();
                    let before_bi_insts = caller.blocks[bi].insts.len();
                    if inline_tail_call_with_rpo(caller, BlockId(bi as u32), cal, cal_rpo_opt.as_deref()) {
                        inlined_here += 1;
                        if is_tiny {
                            tiny_inlines += 1;
                        } else {
                            normal_inlines += 1;
                        }
                        if is_same_scc {
                            intra_scc_inlines += 1;
                        }
                        let new_blks = caller.blocks.len();
                        let child_depth =
                            if is_tiny || had_const_arg || is_same_scc { cur_in_depth.saturating_add(1) } else { 3 };
                        let child_scc_depth = if is_same_scc { cur_scc_depth.saturating_add(1) } else { cur_scc_depth };
                        let child_scc_origin = if is_same_scc { callee_id } else { cur_scc_origin };
                        blk_depth.resize(new_blks, loop_d);
                        blk_loop_sibling_call.resize(new_blks, loop_sib_call);
                        blk_cold.resize(new_blks, bi_is_cold);
                        blk_inline_depth.resize(new_blks, child_depth);
                        blk_scc_depth.resize(new_blks, child_scc_depth);
                        blk_scc_origin.resize(new_blks, child_scc_origin);
                        val_flags.resize(caller.val_ty.len(), 0);
                        const_vals.resize(caller.val_ty.len(), 0);
                        val_slot.resize(caller.val_ty.len(), u32::MAX);
                        slot_spec.resize(caller.slots.len(), false);
                        if folded_insts_opt.is_some()
                            && let Some(ref rpo) = cal_rpo_opt
                        {
                            did_const_collapse = true;
                            for (idx, &old_b) in rpo.iter().enumerate() {
                                let mapped = before_blks + idx;
                                if mapped < new_blks
                                    && !fold_scratch.reachable.get(old_b.index()).copied().unwrap_or(true)
                                {
                                    blk_cold[mapped] = true;
                                    blk_inline_depth[mapped] = u8::MAX;
                                }
                            }
                        }
                        record_const_and_stack_in_block(
                            &caller.blocks[bi],
                            &mut val_flags,
                            &mut const_vals,
                            before_vals,
                            vt_opt,
                        );
                        let bi_after = caller.blocks[bi].insts.len();
                        let mut delta_insts = if bi_is_cold { (bi_after + 3) / 4 } else { bi_after };
                        let mut raw_delta_insts = bi_after;
                        for b in before_blks..new_blks {
                            let bn = caller.blocks[b].insts.len();
                            raw_delta_insts += bn;
                            blk_depth[b] = caller.blocks[b].loop_depth.max(loop_d);
                            blk_cold[b] = bi_is_cold || caller.blocks[b].is_cold || blk_inline_depth[b] == u8::MAX;
                            delta_insts += if blk_cold[b] { (bn + 3) / 4 } else { bn };
                            if blk_inline_depth[b] != u8::MAX {
                                record_const_and_stack_in_block(
                                    &caller.blocks[b],
                                    &mut val_flags,
                                    &mut const_vals,
                                    before_vals,
                                    vt_opt,
                                );
                            }
                        }
                        propagate_slot_spec_in_range(
                            caller,
                            bi,
                            before_blks..new_blks,
                            &mut val_flags,
                            &mut val_slot,
                            &mut slot_spec,
                        );
                        let before_bi_w = if bi_is_cold { (before_bi_insts + 3) / 4 } else { before_bi_insts };
                        if let Some(folded_tot) = folded_insts_opt {
                            did_const_collapse = true;
                            caller_insts = caller_insts.saturating_add(folded_tot);
                        } else {
                            caller_insts = caller_insts.saturating_sub(before_bi_w) + delta_insts;
                        }
                        raw_caller_insts = raw_caller_insts.saturating_sub(before_bi_insts) + raw_delta_insts;
                        for s in &caller.slots[before_slots..] {
                            if !s.dead {
                                caller_slot_bytes = caller_slot_bytes.saturating_add(s.size);
                            }
                        }
                    }
                }
                bi += 1;
            }

            if inlined_here > 0 {
                quick_copy_prop(caller);
                caller.cut_after_unwinding_calls();
                crate::check::made(caller, "inline");
                // True Bottom-Up CGSCC simplification (`-O3`/`-O4`): immediately simplify modified callees that have
                // higher-level callers (`mem2reg -> lower_mem_intrinsics -> sroa -> mem2reg -> sccp -> gvn(1)`) BEFORE
                // refreshing `CalleeSummary`, so collapsed atomics (`casab`), `Sharded`, `RawTable`, `DroplessArena`,
                // `Option::decode`, and `leb128` shrink 2-5x before level `lv + 1` costs them!
                let mut ran_full_cgscc = false;
                let caller_hot_insts: usize = caller
                    .blocks
                    .iter()
                    .filter(|b| !b.is_cold && !matches!(b.term, Terminator::Trap | Terminator::Unreachable))
                    .map(|b| b.insts.len() + b.phis.len())
                    .sum();
                if has_higher_caller_ref[fid as usize]
                    && !caller.is_cold
                    && !is_cold_diag_caller_name(&caller.name)
                    && caller_hot_insts <= 600
                    && caller.inst_count() <= 1200
                {
                    if let Some(cx) = cgscc {
                        if cx.full_cgscc {
                            let has_live_slots = caller.slots.iter().any(|s| !s.dead);
                            let mut cfg_cache: Option<(crate::ir::DomTree, Vec<Vec<BlockId>>)> = None;
                            if !cx.skip_mem2reg && has_live_slots {
                                crate::mem2reg::run(caller);
                            }
                            if !cx.skip_mem_opt {
                                crate::mem_opt::lower_mem_intrinsics(caller, cx.mem_ids, cx.opt_mode);
                            }
                            if !cx.skip_sroa && has_live_slots {
                                for _ in 0..2 {
                                    if crate::sroa::run_with_attrs_cached(caller, cx.fn_attrs_opt, &mut cfg_cache) == 0 {
                                        break;
                                    }
                                    if cx.skip_mem2reg {
                                        break;
                                    }
                                    if crate::mem2reg::run(caller) == 0 {
                                        break;
                                    }
                                    cfg_cache = None;
                                }
                            }
                            if !cx.skip_sccp
                                && crate::sccp::run_with_all_data(caller, cx.vt_opt, cx.rodata_opt, cx.ro_data_opt)
                            {
                                cfg_cache = None;
                            }
                            if !cx.skip_gvn && caller.inst_count() <= 1400 {
                                if crate::gvn::run_with_attrs_cached(caller, 1, cx.fn_attrs_opt, &mut cfg_cache)
                                    && !cx.skip_sccp
                                {
                                    crate::sccp::run_with_all_data(caller, cx.vt_opt, cx.rodata_opt, cx.ro_data_opt);
                                }
                            }
                            ran_full_cgscc = true;
                        } else if did_const_collapse && !cx.skip_sccp {
                            crate::sccp::run_with_all_data(caller, cx.vt_opt, cx.rodata_opt, cx.ro_data_opt);
                        }
                    } else if did_const_collapse {
                        crate::sccp::run(caller);
                    }
                }
                // Update summary so callers at higher levels (`> lv`) see our post-simplified size & eligibility!
                // SAFETY: disjoint `fid`.
                unsafe {
                    *sum_ptr.get_mut(fid as usize) = summarize_callee(caller, hint_of(fid), cold_fns_ref, imports_ref);
                    *mod_ptr.get_mut(fid as usize) = true;
                    if ran_full_cgscc {
                        *cgscc_simp_ptr.get_mut(fid as usize) = true;
                    }
                }
                total_inlined.fetch_add(inlined_here, Ordering::Relaxed);
            }
        };

        let is_full_cgscc = cgscc.is_some_and(|cx| cx.full_cgscc);
        let par_min = if is_full_cgscc { 4 } else { 16 };
        if work.len() < par_min {
            for &fid in work {
                run_one(fid);
            }
        } else {
            // LPT largest-first ordering per call-graph level eliminates 15-core tail-straggler stalls at level barriers!
            let mut work_lpt: Vec<(usize, u32)> = work
                .iter()
                .map(|&fid| {
                    // SAFETY: read-only size inspection before parallel dispatch on this level.
                    let sz = unsafe { fns_ptr.get_mut(fid as usize) }
                        .as_ref()
                        .map_or(0, |f| f.inst_count());
                    (sz, fid)
                })
                .collect();
            work_lpt.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let chunk = if is_full_cgscc && work_lpt.len() < 128 {
                1
            } else if is_full_cgscc && work_lpt.len() < 512 {
                2
            } else {
                4
            };
            shared_pool().for_each_claimed(work_lpt.len(), chunk, |i| run_one(work_lpt[i].1));
        }
    }

    (total_inlined.load(Ordering::Relaxed), modified_fns, cgscc_simplified)
}

#[inline]
#[allow(clippy::too_many_arguments)]
#[allow(dead_code)]
fn should_inline(
    sum: CalleeSummary,
    is_single_caller: bool,
    call_cnt: usize,
    loop_depth: u16,
    loop_has_sibling_call: bool,
    caller_hot_calls: usize,
    caller_insts: usize,
    n_const_args: usize,
    has_spec_arg: bool,
    has_stack_arg: bool,
    b: &InlineBudget,
) -> bool {
    should_inline_with_raw(
        sum,
        sum.total_insts,
        is_single_caller,
        call_cnt,
        loop_depth,
        loop_has_sibling_call,
        caller_hot_calls,
        caller_insts,
        n_const_args,
        has_spec_arg,
        has_stack_arg,
        b,
    )
}

/// Wave 100 (`#2364`/`#2365` Priority #1): Inline Rust allocator trampoline wrappers (`__rdl_alloc`,
/// `__rdl_alloc_zeroed`, `__rdl_realloc`, `__rdl_dealloc`, `__rust_*`) at `-O2`/`-O3`/`-O4` when `align` is
/// a constant power-of-two `<= 16` so callers emit a direct 1-insn `bl _malloc`/`bl _calloc`/`bl _realloc`/
/// `bl _free` with exact per-callsite `lr` (restoring macOS `xzone` type-segregation and beating Stock's
/// 3-hop `libstd.dylib` trampoline!).
#[allow(clippy::too_many_arguments)]
fn alloc_wrapper_should_inline(
    sum: CalleeSummary,
    eff_sum: CalleeSummary,
    args: &[(AbiReg, Ty, Val)],
    val_flags: &[u8],
    const_vals: &[u64],
    n_const_args: usize,
    call_cnt: usize,
    loop_d: u16,
    caller_insts: usize,
    is_alloc_grow_caller: bool,
    b: &InlineBudget,
) -> bool {
    if sum.alloc_wrapper_kind == 0 || (sum.hint & FN_HINT_INLINE_NEVER) != 0 {
        return false;
    }
    if !(b.is_round2 || b.hot_small_helper_max >= 64) {
        return false;
    }
    match sum.alloc_wrapper_kind {
        1 => {
            if eff_sum.total_insts <= 14 {
                return true;
            }
            let align_reg = if args.len() >= 4 { AbiReg::Gpr(2) } else { AbiReg::Gpr(1) };
            let align_const = args.iter().find_map(|&(r, _, v)| {
                if r == align_reg && (val_flags.get(v.index()).copied().unwrap_or(0) & VAL_FLAG_INT_CONST) != 0 {
                    const_vals.get(v.index()).copied()
                } else {
                    None
                }
            });
            let Some(al) = align_const else {
                return false;
            };
            if al == 0 || al > 16 || !al.is_power_of_two() {
                return false;
            }
            call_cnt <= 256 || loop_d > 0 || al == 1 || caller_insts < 500
        }
        // `Global::{alloc_impl, grow_impl, alloc_impl_runtime, grow_impl_runtime}`:
        // folds constant `zeroed` / `align` and exposes direct `__rdl_alloc`/`__rdl_realloc` -> `bl _malloc`/`_realloc`.
        2 => eff_sum.total_insts <= 64 || (caller_insts < 500 && n_const_args >= 1),
        // `RawTableInner::new_uninitialized`: constant `(elem_size, ctrl_align, fallibility)` folds overflow math and
        // exposes per-table `bl _malloc` inside `RawTable<K,V>::{reserve_rehash, fallible_with_capacity}`, AND
        // type-erased `std` `RawTableInner::{resize_inner, prepare_resize}` (`is_alloc_grow_caller`, `call_cnt >> 2`,
        // runtime `table_layout`) inlines it unconditionally up to `< 1000` insts (`97,959 -> 0` calls)!
        3 => {
            (n_const_args >= 2 && caller_insts < 500)
                || (call_cnt <= 2 && caller_insts < 900)
                || (is_alloc_grow_caller && caller_insts < 1000)
        }
        // Wave 125 (`#3564`): `RawTableInner::{reserve_rehash_inner, resize_inner, prepare_resize}` are
        // `#[inline(always)]`/`#[inline]` type-erased helpers called by `#[cold] RawTable<T>::reserve_rehash`
        // with compile-time constant `TableLayout { size, ctrl_align }` + `&dyn Fn` hasher. Inlining them
        // into `is_alloc_grow_caller` constant-folds `layout.size` (`8`/`16` B -> `ldr`/`str`/`ldp`/`stp`),
        // eliminating `451,200` (`58.4%`) of all `_memcpy` calls in `rustc-main` with zero hot `__text` bloat.
        4 => {
            is_alloc_grow_caller
                && caller_insts < 1200
                && eff_sum.total_insts <= 600
                && (n_const_args >= 1 || (sum.hint & (FN_HINT_INLINE | FN_HINT_INLINE_ALWAYS)) != 0)
        }
        _ => false,
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn should_inline_with_raw(
    sum: CalleeSummary,
    raw_total_insts: usize,
    is_single_caller: bool,
    call_cnt: usize,
    loop_depth: u16,
    loop_has_sibling_call: bool,
    caller_hot_calls: usize,
    caller_insts: usize,
    n_const_args: usize,
    has_spec_arg: bool,
    has_stack_arg: bool,
    b: &InlineBudget,
) -> bool {
    if (sum.hint & FN_HINT_INLINE_NEVER) != 0 {
        return false;
    }
    let is_always_hint = (sum.hint & FN_HINT_INLINE_ALWAYS) != 0;
    let is_inline_hint = (sum.hint & FN_HINT_INLINE) != 0 || sum.is_small_drop_helper;
    // Protect unhinted standalone loop kernels (`compute_bench` `clamp_select_loop`/`f32_dot` called beside
    // `black_box` in `main()`) from spilling NEON `Q` regs across sibling calls, while NEVER blocking:
    // - `#[inline(always)]` or `VAL_FLAG_SPEC` closure-devirt loops (`RawTableInner::find_or_find_insert_index_inner`),
    // - compact `#[inline]` loops (`leb128`, `DroplessArena::alloc_from_iter`, `RawMutex::lock`),
    // - stack-arg pure-integer leaf loops (`Size::hash_slice`/`LocalDefId::hash_slice` SROA-promoting `&mut FxHasher`),
    // - non-FP fast-path-bypassing loops (`Option<DefId>::decode`, `NodeId::decode` 1-byte LEB128 fast path), OR
    // - depth-0 single-caller stack-arg non-FP helpers (`Arena::alloc_from_iter::<SmallVec>` with 1 cleanup pad!),
    //   while EXCLUDING heavy multi-lpad (`n_lpad_blks >= 3`) sorting beasts (`SortedIndexMultiMap::from_iter`
    //   into `associated_items`)!
    let sole_loop_closure_r2 = b.is_round2
        && call_cnt == 1
        && loop_depth >= 1
        && !sum.has_lpad
        && caller_insts < 1800
        && raw_total_insts <= 450
        && sum.eff_cost <= 350;
    // Pure-leaf `#[inline]` hash-probe helpers (`Sharded::intern_ref -> table_entry` for `mk_args` / `mk_type_list`:
    // `is_leaf == true`, `!has_lpad`, `157i..160i`, `bls = []`, uses NEON V128 for SwissTable ctrl-group match!)
    // into compact callers (`caller_insts <= 380`).
    let compact_leaf_probe_helper = is_inline_hint
        && sum.is_leaf
        && !sum.has_lpad
        && raw_total_insts <= 360
        && sum.eff_cost <= 240
        && (b.is_round2 || b.hot_small_helper_max >= 80)
        && (caller_insts <= 380
            || (!sum.has_vec_or_fp
                && sum.has_loop
                && raw_total_insts <= 260
                && sum.eff_cost <= 185
                && ((call_cnt <= 8 && caller_insts <= 680)
                    || (loop_depth >= 1 && call_cnt <= 8 && caller_insts <= 850))));
    let loop_exempt_non_fp = sole_loop_closure_r2
        || compact_leaf_probe_helper
        || (!sum.has_vec_or_fp
            && ((has_stack_arg && sum.is_leaf && sum.eff_cost <= 48)
                || (sum.has_loop_bypass
                    && !sum.has_lpad
                    && sum.eff_cost <= if sum.is_leaf { 128 } else { 90 })
                || (b.is_round2
                    && loop_depth >= 1
                    && !sum.has_lpad
                    && call_cnt <= 3
                    && caller_insts < 850
                    && raw_total_insts <= 360
                    && sum.eff_cost <= 260)
                || (loop_depth == 0
                    && is_single_caller
                    && (has_stack_arg || is_inline_hint)
                    && sum.n_lpad_blks <= 2
                    && sum.eff_cost <= b.single_caller_max)));
    // Wave 118 (`#2755` §2): Sole-caller `#[inline]` loop-bearing helpers (`Sharded::intern` called by
    // `CtxtInterners::intern_ty` / `intern_predicate` / `mk_args`, `<= 56` insts even with a sibling `hash_one`
    // call at `loop_depth == 0`). Strictly NEGATIVE net `__text` (deletes wrapper call hop & dead-strips callee)
    // while keeping non-`#[inline]` benchmark kernels out of `main()`/`bench()`!
    if is_single_caller
        && is_inline_hint
        && loop_depth == 0
        && caller_insts <= 56
        && (b.single_caller_max >= 200 || b.is_round2)
        && sum.eff_cost <= 600
        && raw_total_insts <= 900
    {
        return true;
    }
    if sum.has_loop
        && !is_always_hint
        && !has_spec_arg
        && !(is_inline_hint && sum.eff_cost <= 150 && !(sum.n_lpad_blks >= 3 && raw_total_insts > 160))
        && !loop_exempt_non_fp
        && ((loop_depth == 0 && caller_hot_calls >= 2) || (loop_depth > 0 && loop_has_sibling_call))
    {
        return false;
    }
    // Wave 96 (`#2259` §2): Thin-wrapper single-caller inlining (`<= 24` insts calling a sole non-address-taken
    // callee). Net `__text` size is strictly NEGATIVE (deletes wrapper prologue/epilogue + `bl`, dead-strips callee).
    if is_single_caller
        && caller_insts <= 24
        && (b.single_caller_max >= 200 || b.is_round2)
        && sum.eff_cost <= 600
        && raw_total_insts <= 900
    {
        return true;
    }
    // True `#[inline(always)]` rule: always inline whenever folded cost `<= always_folded_max` (`120` at -O2/-O3/-O4)
    // and raw pre-fold size `<= always_raw_max` (`600`), collapsing 25-branch `atomic_compare_exchange` -> 1 `casab`!
    if is_always_hint && sum.eff_cost <= b.always_folded_max && raw_total_insts <= b.always_raw_max {
        return true;
    }
    // Wave 98–103 (`#2305` §3, `#2388`/`#2418`): Compact fast-path-bypassing integer decoders
    // (`Option<DefId>::decode`, `has_loop_bypass == true`, `is_leaf == true`, `!has_vec_or_fp`, `!has_lpad`) have a
    // 1-byte fast path that returns immediately without entering their 2 LEB128 loops (`eff_cost ~ 100..115`, `80i`
    // ARM64). Strictly monotone: disabled at `-O1`/`-Os`/`-Oz`, `<= 72` at `-O2`, `<= 128` at `-O3`/`-O4` for leaf
    // decoders, inlining into all 6 `< 1200`-inst callers (`ExpnData::decode`, `generics_of`, `explicit_clauses_of`)!
    let fast_bypass_cap = if b.is_round2 || b.hot_small_helper_max >= 80 {
        if sum.is_leaf { 128 } else { 88 }
    } else if b.hot_small_helper_max >= 64 {
        72
    } else {
        0
    };
    let fast_bypass_caller_cap = if sum.is_leaf && raw_total_insts <= 184 {
        1200
    } else {
        400
    };
    let is_fast_bypass_decoder = sum.has_loop_bypass
        && !sum.has_vec_or_fp
        && !sum.has_lpad
        && fast_bypass_cap > 0
        && sum.eff_cost <= fast_bypass_cap
        && raw_total_insts <= if sum.is_leaf { 184 } else { 132 }
        && caller_insts < fast_bypass_caller_cap;
    // Wave 116 (`#2658` §2): Cold-Path-Aware Inlining for tiny fast-path wrappers (`Vec::push`, `SmallVec::push`,
    // `RawTable`/`Interned` fast-path checks, checked bounds wrappers) whose hot path is `<= 32` insts (`eff_cost <= 44`)
    // and whose remaining instructions are cold grow/panic/fmt/cleanup blocks (split into `.text.cold` by `layout.rs`).
    // Only enabled at `-O2`/`-O3`/`-O4` (`b.hot_small_helper_max >= 64` or Round 2) with strict anti-bloat cap (`<= 220` raw).
    let tiny_fast_path_cold_tail = sum.hot_insts > 0
        && sum.hot_insts <= 32
        && sum.eff_cost <= 44
        && !sum.has_loop
        && !sum.has_catch_lpad
        && sum.n_lpad_blks <= 1
        && raw_total_insts <= 220
        && raw_total_insts >= sum.hot_insts + 24
        && (b.is_round2 || b.hot_small_helper_max >= 64)
        && ((loop_depth >= 1 && caller_insts < 900) || caller_insts < 600);
    if is_fast_bypass_decoder || compact_leaf_probe_helper {
        return true;
    }
    // Wave 119 (#A): Tiny `<= 40`-insn Rust closures (`FnOnce`/`FnMut`/`RawTable::find` predicates,
    // `TypeVisitor` callbacks) inline aggressively at `-O3`/`-O4` (both Round 1 and Round 2!) even when
    // `addr_ref[cid]` is true or `loop_depth == 0`, eliminating residual devirtualized callback overhead.
    if sum.is_tiny_closure && (b.is_round2 || b.hot_small_helper_max >= 80) && caller_insts < 1600 {
        return true;
    }
    if b.is_round2 {
        // Guard multi-caller 2+-lpad TLS/mutex beasts (`SpanLowerer::lower`) in Round 2 as well as Round 1!
        if !is_single_caller
            && !is_always_hint
            && !has_spec_arg
            && loop_depth == 0
            && call_cnt >= 2
            && caller_insts > 24
            && sum.n_lpad_blks >= 2
            && raw_total_insts > 120
        {
            return false;
        }
        // Surgical `-O3`/`-O4` Round-2 gate: Round-1 CGSCC already ran the full `-O3 >= -O2` budget,
        // so Round-2 targets: (a) newly devirtualized `VAL_FLAG_SPEC` calls, (b) `loop_depth >= 1` inner loops,
        // (c) tapered `#[inline]` hot helpers with stack/const/loop/low-fanout benefit (preventing high-fanout
        // depth-0 I-cache bloat!), and (d) tapered single-caller helpers + devirtualized `call_cnt == 1` loop-inner
        // non-lpad closures (`intern_predicate` eq closure `{closure#0}` `132i`, `eff_cost ~ 170`, `call_cnt == 1`!).
        if is_inline_hint {
            let helper_cap = if caller_insts >= 800 { b.hot_small_helper_max.min(48) } else { b.hot_small_helper_max };
            let r2_context_ok = loop_depth > 0 || is_single_caller || has_stack_arg || n_const_args > 0 || call_cnt <= 4;
            if r2_context_ok && (raw_total_insts <= 110 || tiny_fast_path_cold_tail) && sum.eff_cost <= helper_cap {
                return true;
            }
        }
        if tiny_fast_path_cold_tail && (loop_depth >= 1 || is_single_caller || has_stack_arg || call_cnt <= 6) {
            return true;
        }
        if call_cnt == 1
            && loop_depth >= 1
            && !sum.has_lpad
            && caller_insts < 1800
            && raw_total_insts <= 450
            && sum.eff_cost <= 350
        {
            return true;
        }
        if is_single_caller
            || (call_cnt <= 3 && loop_depth >= 1 && !sum.has_lpad && caller_insts < 850 && raw_total_insts <= 360)
        {
            let sc_max = if caller_insts >= 850 {
                56
            } else if loop_depth >= 1 && !sum.has_lpad && caller_insts < 850 && raw_total_insts <= 360 {
                260
            } else if caller_insts >= 800 {
                56
            } else {
                b.single_caller_max
            };
            return sum.eff_cost <= sc_max;
        }
        if has_spec_arg {
            let spec_cap = if caller_insts >= 900 {
                56
            } else if caller_insts >= 500 {
                110
            } else {
                (b.hot_loop_max + b.spec_arg_bonus).min(b.spec_ceiling)
            };
            return sum.eff_cost <= spec_cap;
        }
        if loop_depth >= 1 {
            // Wave 121: Guard against cloning large unhinted non-leaf callees across 16+ outer loops,
            // while rewarding compact `#[inline]` / leaf / stack-arg / const-arg hot-loop helpers!
            if loop_depth == 1 && !is_inline_hint && !sum.is_leaf && call_cnt >= 16 && raw_total_insts > 240 {
                return false;
            }
            let bonus = if raw_total_insts <= 200 {
                (if is_inline_hint { 24 } else { 0 })
                    + (if has_stack_arg { 16 } else { 0 })
                    + (if n_const_args > 0 { 16 } else { 0 })
            } else {
                0
            };
            let max_cap = if loop_depth >= 2 { 160 } else { 140 };
            let base_loop = (b.hot_loop_max
                + if sum.is_leaf { b.leaf_bonus } else { 0 }
                + if loop_depth >= 2 { b.nested_loop_bonus } else { 0 }
                + bonus)
                .min(max_cap);
            let loop_cap = if caller_insts >= 900 {
                if !sum.has_lpad && (sum.is_leaf || is_inline_hint) { 72 } else { 64 }
            } else {
                base_loop
            };
            return sum.eff_cost <= loop_cap;
        }
        return false;
    }
    // Guard against cloning large-cold-body multi-caller callees at `loop_depth == 0` into many callers
    // (including 2+-lpad TLS/mutex beasts like `SpanLowerer::lower` `~145` SSA insts, while `caller_insts > 24`
    // preserves 2-lpad `Sharded::intern_ref` inlining into thin `mk_args` / `mk_type_list`!).
    if !is_single_caller && !is_always_hint && !has_spec_arg && loop_depth == 0 && !tiny_fast_path_cold_tail {
        if (call_cnt >= 16
            && raw_total_insts > 96
            && !(sum.is_leaf && raw_total_insts <= 120)
            && !is_fast_bypass_decoder)
            || (call_cnt >= 6 && raw_total_insts > 136)
            || (call_cnt >= 3 && raw_total_insts > 192)
            || (call_cnt >= 2 && caller_insts > 24 && sum.n_lpad_blks >= 2 && raw_total_insts > 120)
        {
            return false;
        }
    }
    // Fanout pressure at `loop_depth == 0`: applies to unhinted multi-caller functions (curbing L1i bloat on
    // high-fanout 40+-inst non-`#[inline]` callees), while preserving hot `#[inline]` helpers in small/medium
    // callers (`< 400 -> 80`, `400..600 -> 64`, `>= 600 -> 48`, stopping `stable_hash` `[4K..16K)` explosion!).
    let eff_hot_helper_max = if caller_insts >= 600 {
        b.hot_small_helper_max.min(48)
    } else if caller_insts >= 300 && call_cnt >= 8 && !has_stack_arg && n_const_args == 0 {
        b.hot_small_helper_max.min(48)
    } else if caller_insts >= 400 {
        b.hot_small_helper_max.min(64)
    } else {
        b.hot_small_helper_max
    };
    let is_hot_small_helper = (is_inline_hint && sum.eff_cost <= eff_hot_helper_max) || is_fast_bypass_decoder;
    let high_fanout_cold_ctx = !is_single_caller
        && loop_depth == 0
        && !has_spec_arg
        && n_const_args < 2
        && !is_always_hint
        && !is_hot_small_helper;
    if sum.eff_cost <= b.tiny_always
        && (!high_fanout_cold_ctx || sum.is_leaf || call_cnt < 12 || sum.eff_cost <= 12)
    {
        return true;
    }
    if is_single_caller {
        let sc_max = if caller_insts >= 900 {
            b.single_caller_max.min(64)
        } else if loop_depth >= 1
            && b.single_caller_max >= 260
            && !sum.has_catch_lpad
            && sum.n_lpad_blks <= 4
            && raw_total_insts <= 800
        {
            360
        } else if caller_insts >= 500 {
            b.single_caller_max.min(120)
        } else {
            b.single_caller_max
        };
        if sum.eff_cost <= sc_max {
            return true;
        }
    }
    let mut threshold = if loop_depth > 0 {
        b.hot_loop_max + if loop_depth >= 2 { b.nested_loop_bonus } else { 0 }
    } else if high_fanout_cold_ctx && call_cnt >= 8 {
        (b.normal_max / 2).max(b.tiny_always)
    } else if high_fanout_cold_ctx && call_cnt >= 4 {
        ((b.normal_max * 3) / 4).max(b.tiny_always)
    } else {
        b.normal_max
    };
    if is_always_hint {
        threshold += b.inline_always_bonus;
    } else if is_inline_hint {
        threshold += if high_fanout_cold_ctx && call_cnt >= 12 {
            b.inline_hint_bonus / 2
        } else {
            b.inline_hint_bonus
        };
    }
    if sum.is_leaf {
        threshold += if high_fanout_cold_ctx && call_cnt >= 8 { b.leaf_bonus / 2 } else { b.leaf_bonus };
    }
    if has_spec_arg {
        threshold = (threshold + b.spec_arg_bonus).min(b.spec_ceiling);
    }
    if n_const_args > 0 {
        threshold += (n_const_args * b.const_arg_bonus).min(b.const_arg_bonus_cap);
    }
    if has_stack_arg {
        threshold += if high_fanout_cold_ctx && call_cnt >= 8 {
            b.stack_arg_bonus / 2
        } else {
            b.stack_arg_bonus
        };
    }
    // Wave 121: Guard against cloning heavy 2+-lpad multi-caller callees across 16+ outer loops (`loop_depth == 1`).
    if !is_single_caller
        && !is_always_hint
        && !has_spec_arg
        && loop_depth == 1
        && call_cnt >= 16
        && sum.n_lpad_blks >= 2
        && raw_total_insts > 220
    {
        return false;
    }
    // Caller-size taper (`#2233` (c)): keeps `< 400`-inst hot callers (`intern_ty`, `mk_args`, `SpanData::decode`)
    // at full power while slicing `[4K..16K)` CGSCC bloat in giant `stable_hash`, `deriving`, `Map::fold` callers!
    if caller_insts >= 800 {
        let cap = if is_always_hint {
            b.always_folded_max
        } else if has_spec_arg {
            if caller_insts >= 900 { b.spec_ceiling.min(64) } else { b.spec_ceiling.min(140) }
        } else if is_hot_small_helper {
            eff_hot_helper_max
        } else if loop_depth > 0 {
            if !sum.has_lpad && (loop_depth >= 2 || (sum.is_leaf && has_stack_arg)) {
                b.hot_loop_max.min(84)
            } else {
                b.hot_loop_max.min(64)
            }
        } else {
            b.normal_max.min(32)
        };
        threshold = threshold.min(cap);
    } else if caller_insts >= 400 {
        let cap = if is_always_hint {
            b.always_folded_max
        } else if has_spec_arg {
            if caller_insts >= 500 { b.spec_ceiling.min(140) } else { b.spec_ceiling }
        } else if is_hot_small_helper {
            eff_hot_helper_max
        } else if loop_depth > 0 {
            b.hot_loop_max.min(88)
        } else {
            b.normal_max.min(40)
        };
        threshold = threshold.min(cap);
    } else if loop_depth == 0
        && !is_single_caller
        && !is_always_hint
        && !has_spec_arg
        && !is_inline_hint
        && !is_fast_bypass_decoder
        && call_cnt >= 16
    {
        threshold = threshold.min(b.normal_max.min(60));
    }
    sum.eff_cost <= threshold
}

/// Iterative Tarjan's SCC algorithm (`O(V + E)`, zero recursion, safe on 340k+ functions).
/// Emits SCCs in reverse topological order (callees before callers).
fn tarjan_sccs(n: usize, adj: &[Vec<u32>]) -> (Vec<u32>, usize) {
    let mut index = vec![u32::MAX; n];
    let mut low = vec![0u32; n];
    let mut on_stack = vec![false; n];
    let mut tarjan_stack: Vec<u32> = Vec::with_capacity(n.min(4096));
    let mut dfs_stack: Vec<(u32, usize)> = Vec::with_capacity(n.min(4096));
    let mut scc_of = vec![u32::MAX; n];
    let mut cur_idx = 0u32;
    let mut n_sccs = 0u32;

    for start in 0..n {
        if index[start] != u32::MAX {
            continue;
        }
        index[start] = cur_idx;
        low[start] = cur_idx;
        cur_idx += 1;
        on_stack[start] = true;
        tarjan_stack.push(start as u32);
        dfs_stack.push((start as u32, 0));

        while let Some((u, edge_i)) = dfs_stack.last_mut() {
            let ui = *u as usize;
            if *edge_i < adj[ui].len() {
                let v = adj[ui][*edge_i] as usize;
                *edge_i += 1;
                if index[v] == u32::MAX {
                    index[v] = cur_idx;
                    low[v] = cur_idx;
                    cur_idx += 1;
                    on_stack[v] = true;
                    tarjan_stack.push(v as u32);
                    dfs_stack.push((v as u32, 0));
                } else if on_stack[v] && index[v] < low[ui] {
                    low[ui] = index[v];
                }
            } else {
                let u_done = *u;
                dfs_stack.pop();
                if let Some(&(parent, _)) = dfs_stack.last()
                    && low[u_done as usize] < low[parent as usize]
                {
                    low[parent as usize] = low[u_done as usize];
                }
                if low[u_done as usize] == index[u_done as usize] {
                    loop {
                        let w = tarjan_stack.pop().unwrap();
                        on_stack[w as usize] = false;
                        scc_of[w as usize] = n_sccs;
                        if w == u_done {
                            break;
                        }
                    }
                    n_sccs += 1;
                }
            }
        }
    }
    (scc_of, n_sccs as usize)
}

/// Fast RPO back-edge loop depth + sibling-call detector (runs BEFORE `loop_opt` so inlining knows which calls
/// are in hot loops AND whether an enclosing loop already contains sibling calls that would clobber NEON `Q` regs).
fn estimate_loop_info(f: &SsaFn, cold_fns: &[bool], imports: &[String], n: usize) -> (Vec<u16>, Vec<bool>) {
    let nb = f.blocks.len();
    let mut depth = vec![0u16; nb];
    let mut loop_has_sibling_call = vec![false; nb];
    if nb == 0 || !crate::has_possible_cycle(f) {
        return (depth, loop_has_sibling_call);
    }
    let blk_hot_calls: Vec<u16> = f
        .blocks
        .iter()
        .map(|b| {
            if b.is_cold || matches!(b.term, Terminator::Trap | Terminator::Unreachable) {
                return 0;
            }
            let mut c = 0u16;
            for inst in &b.insts {
                if let Inst::Call(ci) = inst {
                    let is_cold_call = match ci.target {
                        CallTarget::Direct(cid) => (cid as usize) < n && cold_fns[cid as usize],
                        CallTarget::Ext(imp) => is_cold_ext_import(imports, imp),
                        CallTarget::Indirect(_) => false,
                    };
                    if !is_cold_call {
                        c = c.saturating_add(1);
                    }
                }
            }
            c
        })
        .collect();

    let rpo = f.rpo();
    let mut rpo_idx = vec![u32::MAX; nb];
    for (i, &b) in rpo.iter().enumerate() {
        rpo_idx[b.index()] = i as u32;
    }
    let preds = f.preds();
    let mut work: Vec<usize> = Vec::new();
    let mut in_loop = vec![false; nb];
    let mut loop_blks: Vec<usize> = Vec::new();
    for &b in &rpo {
        let bi = b.index();
        let my_rpo = rpo_idx[bi];
        let mut back_preds = Vec::new();
        f.blocks[bi].for_each_succ(|s| {
            let si = s.index();
            if si < nb && rpo_idx[si] <= my_rpo {
                back_preds.push((si, bi));
            }
        });
        for (header, latch) in back_preds {
            in_loop.fill(false);
            loop_blks.clear();
            in_loop[header] = true;
            loop_blks.push(header);
            depth[header] = depth[header].saturating_add(1);
            if latch != header {
                in_loop[latch] = true;
                loop_blks.push(latch);
                depth[latch] = depth[latch].saturating_add(1);
                work.clear();
                work.push(latch);
                while let Some(cur) = work.pop() {
                    for &p in &preds[cur] {
                        let pi = p.index();
                        if !in_loop[pi] && rpo_idx[pi] != u32::MAX && rpo_idx[pi] >= rpo_idx[header] {
                            in_loop[pi] = true;
                            loop_blks.push(pi);
                            depth[pi] = depth[pi].saturating_add(1);
                            work.push(pi);
                        }
                    }
                }
            }
            let total_loop_calls: u32 = loop_blks.iter().map(|&idx| blk_hot_calls[idx] as u32).sum();
            if total_loop_calls >= 2 {
                for &idx in &loop_blks {
                    loop_has_sibling_call[idx] = true;
                }
            }
        }
    }
    (depth, loop_has_sibling_call)
}

const VAL_FLAG_CONST: u8 = 1 << 0;
const VAL_FLAG_SPEC: u8 = 1 << 1;
const VAL_FLAG_STACK: u8 = 1 << 2;
const VAL_FLAG_INT_CONST: u8 = 1 << 3;

fn collect_const_and_stack_vals(
    f: &SsaFn,
    vt_opt: Option<&FxMap<u32, u32>>,
) -> (Vec<u8>, Vec<u64>, Vec<u32>, Vec<bool>) {
    let mut flags = vec![0u8; f.val_ty.len()];
    let mut const_vals = vec![0u64; f.val_ty.len()];
    let mut val_slot = vec![u32::MAX; f.val_ty.len()];
    let mut slot_spec = vec![false; f.slots.len()];
    for b in &f.blocks {
        record_const_and_stack_in_block(b, &mut flags, &mut const_vals, 0, vt_opt);
    }
    propagate_slot_spec_in_range(f, usize::MAX, 0..f.blocks.len(), &mut flags, &mut val_slot, &mut slot_spec);
    (flags, const_vals, val_slot, slot_spec)
}

/// Wave 119 (#A): Propagate `VAL_FLAG_SPEC` across local stack slots (`SlotStore`/`Store(StackAddr)`/`SlotCopy`/
/// `MemCpy` -> `StackAddr`/`SlotLoad`/`Load(StackAddr)`) so closure captures and `&dyn FnMut` structs passed
/// through 2–3 stack-allocated wrapper layers keep `has_spec_arg = true` at every layer!
fn propagate_slot_spec_in_range(
    f: &SsaFn,
    extra_blk: usize,
    blk_range: std::ops::Range<usize>,
    flags: &mut [u8],
    val_slot: &mut [u32],
    slot_spec: &mut [bool],
) {
    let vlen = flags.len().min(val_slot.len());
    let slen = slot_spec.len();
    if slen == 0 || vlen == 0 {
        return;
    }
    let scan_blk = |b: &crate::ir::Block,
                    flags: &mut [u8],
                    val_slot: &mut [u32],
                    slot_spec: &mut [bool],
                    changed: &mut bool| {
        for inst in &b.insts {
            match *inst {
                Inst::StackAddr { dst, slot, .. } => {
                    let di = dst.index();
                    let si = slot.0 as usize;
                    if di < vlen && si < slen {
                        val_slot[di] = slot.0;
                        if slot_spec[si] && (flags[di] & VAL_FLAG_SPEC) == 0 {
                            flags[di] |= VAL_FLAG_SPEC;
                            *changed = true;
                        }
                    }
                }
                Inst::Copy { dst, src, .. } | Inst::Bitcast { dst, src, .. } => {
                    let di = dst.index();
                    let si = src.index();
                    if di < vlen && si < vlen {
                        if val_slot[si] != u32::MAX {
                            val_slot[di] = val_slot[si];
                        }
                        if (flags[si] & VAL_FLAG_SPEC) != 0 && (flags[di] & VAL_FLAG_SPEC) == 0 {
                            flags[di] |= VAL_FLAG_SPEC;
                            *changed = true;
                        }
                    }
                }
                Inst::IntBinImm { dst, op: crate::ir::IntBinOp::Add | crate::ir::IntBinOp::Sub, lhs, .. } => {
                    let di = dst.index();
                    let li = lhs.index();
                    if di < vlen && li < vlen {
                        if val_slot[li] != u32::MAX {
                            val_slot[di] = val_slot[li];
                        }
                        if (flags[li] & VAL_FLAG_SPEC) != 0 && (flags[di] & VAL_FLAG_SPEC) == 0 {
                            flags[di] |= VAL_FLAG_SPEC;
                            *changed = true;
                        }
                    }
                }
                Inst::SlotStore { slot, val, .. } => {
                    let vi = val.index();
                    let si = slot.0 as usize;
                    if vi < vlen && si < slen && (flags[vi] & VAL_FLAG_SPEC) != 0 && !slot_spec[si] {
                        slot_spec[si] = true;
                        *changed = true;
                    }
                }
                Inst::Store { ptr, val, .. } => {
                    let pi = ptr.index();
                    let vi = val.index();
                    if pi < vlen && vi < vlen && (flags[vi] & VAL_FLAG_SPEC) != 0 {
                        let s = val_slot[pi];
                        if s != u32::MAX && (s as usize) < slen && !slot_spec[s as usize] {
                            slot_spec[s as usize] = true;
                            *changed = true;
                        }
                    }
                }
                Inst::SlotCopy { dst_slot, src_slot, .. } => {
                    let di = dst_slot.0 as usize;
                    let si = src_slot.0 as usize;
                    if di < slen && si < slen && slot_spec[si] && !slot_spec[di] {
                        slot_spec[di] = true;
                        *changed = true;
                    }
                }
                Inst::MemCpy { dst, src, .. } => {
                    let di = dst.index();
                    let si = src.index();
                    if di < vlen && si < vlen {
                        let ds = val_slot[di];
                        let ss = val_slot[si];
                        if ds != u32::MAX
                            && ss != u32::MAX
                            && (ds as usize) < slen
                            && (ss as usize) < slen
                            && slot_spec[ss as usize]
                            && !slot_spec[ds as usize]
                        {
                            slot_spec[ds as usize] = true;
                            *changed = true;
                        }
                    }
                }
                Inst::SlotLoad { dst, slot, .. } => {
                    let di = dst.index();
                    let si = slot.0 as usize;
                    if di < vlen && si < slen && slot_spec[si] && (flags[di] & VAL_FLAG_SPEC) == 0 {
                        flags[di] |= VAL_FLAG_SPEC;
                        *changed = true;
                    }
                }
                Inst::Load { dst, ptr, .. } => {
                    let di = dst.index();
                    let pi = ptr.index();
                    if di < vlen && pi < vlen {
                        let s = val_slot[pi];
                        if s != u32::MAX
                            && (s as usize) < slen
                            && slot_spec[s as usize]
                            && (flags[di] & VAL_FLAG_SPEC) == 0
                        {
                            flags[di] |= VAL_FLAG_SPEC;
                            *changed = true;
                        }
                    }
                }
                _ => {}
            }
        }
    };
    for _pass in 0..2 {
        let mut changed = false;
        if extra_blk < f.blocks.len() {
            scan_blk(&f.blocks[extra_blk], flags, val_slot, slot_spec, &mut changed);
        }
        for bi in blk_range.clone() {
            if bi < f.blocks.len() && bi != extra_blk {
                scan_blk(&f.blocks[bi], flags, val_slot, slot_spec, &mut changed);
            }
        }
        if !changed {
            break;
        }
    }
}

fn record_const_and_stack_in_block(
    b: &crate::ir::Block,
    flags: &mut [u8],
    const_vals: &mut [u64],
    min_val: usize,
    vt_opt: Option<&FxMap<u32, u32>>,
) {
    let len = flags.len().min(const_vals.len());
    for inst in &b.insts {
        match *inst {
            Inst::Const { dst, ty, val } => {
                let di = dst.index();
                if di >= min_val && di < len {
                    flags[di] |= VAL_FLAG_CONST;
                    if ty.is_scalar_gpr() {
                        flags[di] |= VAL_FLAG_INT_CONST;
                        const_vals[di] = val & ty.mask_u64();
                    }
                }
            }
            Inst::Const128 { dst, .. } => {
                let di = dst.index();
                if di >= min_val && di < len {
                    flags[di] |= VAL_FLAG_CONST;
                }
            }
            Inst::GlobalAddr { dst, kind: GlobalKind::Data(off) } => {
                let di = dst.index();
                if di >= min_val && di < len {
                    flags[di] |= VAL_FLAG_CONST;
                    // Rust `&dyn FnMut`/`&dyn Fn` vtables live in `m.data` with method 0 at `+24` (`slot 3`)!
                    if vt_opt.is_some_and(|vt| {
                        vt.contains_key(&off.saturating_add(24)) || vt.contains_key(&off.saturating_add(32))
                    }) {
                        flags[di] |= VAL_FLAG_SPEC;
                    }
                }
            }
            Inst::GlobalAddr { dst, kind: GlobalKind::Func(_) | GlobalKind::Rodata(_) } => {
                let di = dst.index();
                if di >= min_val && di < len {
                    flags[di] |= VAL_FLAG_CONST | VAL_FLAG_SPEC;
                }
            }
            Inst::Copy { dst, ty, src } | Inst::Bitcast { dst, dst_ty: ty, src } => {
                let di = dst.index();
                let si = src.index();
                if di >= min_val && di < len && si < len {
                    flags[di] |= flags[si];
                    if (flags[si] & VAL_FLAG_INT_CONST) != 0 && ty.is_scalar_gpr() {
                        const_vals[di] = const_vals[si] & ty.mask_u64();
                    } else if !ty.is_scalar_gpr() {
                        flags[di] &= !VAL_FLAG_INT_CONST;
                    }
                }
            }
            Inst::ZExt { dst, dst_ty, src_ty, src } => {
                let di = dst.index();
                let si = src.index();
                if di >= min_val && di < len && si < len && (flags[si] & VAL_FLAG_INT_CONST) != 0 {
                    flags[di] |= VAL_FLAG_CONST | VAL_FLAG_INT_CONST;
                    const_vals[di] = (const_vals[si] & src_ty.mask_u64()) & dst_ty.mask_u64();
                }
            }
            Inst::Trunc { dst, dst_ty, src, .. } => {
                let di = dst.index();
                let si = src.index();
                if di >= min_val && di < len && si < len && (flags[si] & VAL_FLAG_INT_CONST) != 0 {
                    flags[di] |= VAL_FLAG_CONST | VAL_FLAG_INT_CONST;
                    const_vals[di] = const_vals[si] & dst_ty.mask_u64();
                }
            }
            Inst::SExt { dst, dst_ty, src_ty, src } => {
                let di = dst.index();
                let si = src.index();
                if di >= min_val && di < len && si < len && (flags[si] & VAL_FLAG_INT_CONST) != 0 {
                    flags[di] |= VAL_FLAG_CONST | VAL_FLAG_INT_CONST;
                    const_vals[di] = (crate::sccp::sext_i64(src_ty, const_vals[si]) as u64) & dst_ty.mask_u64();
                }
            }
            Inst::StackAddr { dst, .. } => {
                let di = dst.index();
                if di >= min_val && di < len {
                    flags[di] |= VAL_FLAG_STACK;
                }
            }
            _ => {}
        }
    }
}

/// Reusable zero-allocation scratch buffers for [`estimate_folded_cost_with_args`].
#[derive(Default)]
struct FoldScratch {
    known: Vec<bool>,
    vals: Vec<u64>,
    /// Wave 122: Track up to 2 8-byte words (`off == 0` and `off == 8`) per stack slot (`size <= 16`)
    /// so 16B Rust `Layout { size, align }`, `Option<usize>`, `Result`, and `&[T]` fold cleanly!
    slot_known: [[bool; 2]; 16],
    slot_vals: [[u64; 2]; 16],
    rpo_pos: Vec<u32>,
    is_loop_hdr: Vec<bool>,
    reachable: Vec<bool>,
}

#[derive(Clone, Copy)]
struct FoldedCost {
    eff_cost: usize,
    total_insts: usize,
    has_loop: bool,
}

/// Fast reachable-block constant-arg branch-collapse cost estimator (`<= 48` reachable blocks, RPO single pass).
/// Given constant integer arguments at a call site (e.g. `core::sync::atomic::Ordering`, `Layout`, `Option`/`Result`
/// tags), evaluates constant arithmetic/comparisons/switches and follows ONLY statically taken branches — folding
/// 25-branch `atomic_compare_exchange` (~250 ops raw) down to `~2-4` ops (`casab`) before `should_inline` runs!
#[allow(clippy::too_many_arguments)]
fn estimate_folded_cost_with_args(
    cal: &SsaFn,
    cal_rpo: &[BlockId],
    call_args: &[(AbiReg, Ty, Val)],
    caller_flags: &[u8],
    caller_consts: &[u64],
    cold_fns: &[bool],
    imports: &[String],
    sc: &mut FoldScratch,
) -> Option<FoldedCost> {
    let nb = cal.blocks.len();
    let nv = cal.val_ty.len();
    if nb == 0 || cal_rpo.is_empty() {
        return None;
    }
    sc.known.clear();
    sc.known.resize(nv, false);
    sc.vals.clear();
    sc.vals.resize(nv, 0);
    sc.slot_known = [[false; 2]; 16];
    sc.slot_vals = [[0; 2]; 16];
    sc.rpo_pos.clear();
    sc.rpo_pos.resize(nb, u32::MAX);
    sc.is_loop_hdr.clear();
    sc.is_loop_hdr.resize(nb, false);
    sc.reachable.clear();
    sc.reachable.resize(nb, false);

    for (pos, &bb) in cal_rpo.iter().enumerate() {
        sc.rpo_pos[bb.index()] = pos as u32;
    }
    for (pos, &bb) in cal_rpo.iter().enumerate() {
        let bi = bb.index();
        cal.blocks[bi].for_each_succ(|s| {
            let si = s.index();
            if si < nb && sc.rpo_pos[si] <= pos as u32 {
                sc.is_loop_hdr[si] = true;
            }
        });
    }

    // Seed entry-block `Inst::Param` constants from the caller's known constant integer arguments.
    let mut seeded_any = false;
    for inst in &cal.blocks[0].insts {
        if let Inst::Param { dst, ty, reg } = *inst
            && ty.is_scalar_gpr()
            && let Some((arg_reg, arg_ty, arg_val)) = find_abi_arg(call_args, reg)
            && (caller_flags.get(arg_val.index()).copied().unwrap_or(0) & VAL_FLAG_INT_CONST) != 0
        {
            let raw = caller_consts.get(arg_val.index()).copied().unwrap_or(0);
            let converted = if arg_ty.bytes() < ty.bytes()
                && (matches!(arg_reg, AbiReg::GprSext(_)) || matches!(reg, AbiReg::GprSext(_)))
            {
                (crate::sccp::sext_i64(arg_ty, raw) as u64) & ty.mask_u64()
            } else {
                (raw & arg_ty.mask_u64()) & ty.mask_u64()
            };
            sc.known[dst.index()] = true;
            sc.vals[dst.index()] = converted;
            seeded_any = true;
        }
    }
    if !seeded_any {
        return None;
    }

    sc.reachable[0] = true;
    let mut visited_cnt = 0usize;
    let mut eff_cost = 0usize;
    let mut total_insts = 0usize;
    let mut has_loop = false;
    let n_fns = cold_fns.len();

    for (cur_pos, &bb) in cal_rpo.iter().enumerate() {
        let bi = bb.index();
        if !sc.reachable[bi] {
            continue;
        }
        visited_cnt += 1;
        if visited_cnt > 48 {
            return None;
        }
        let b = &cal.blocks[bi];
        let mut blk_cold = b.is_cold || matches!(b.term, Terminator::Trap | Terminator::Unreachable);
        if !blk_cold {
            for inst in &b.insts {
                if let Inst::Call(ci) = inst {
                    let is_c = match ci.target {
                        CallTarget::Direct(c) => (c as usize) < n_fns && cold_fns[c as usize],
                        CallTarget::Ext(imp) => is_cold_ext_import(imports, imp),
                        CallTarget::Indirect(_) => false,
                    };
                    if is_c {
                        blk_cold = true;
                        break;
                    }
                }
            }
            if !blk_cold
                && let Terminator::TailCall { target, .. } = b.term
            {
                let is_c = match target {
                    CallTarget::Direct(c) => (c as usize) < n_fns && cold_fns[c as usize],
                    CallTarget::Ext(imp) => is_cold_ext_import(imports, imp),
                    CallTarget::Indirect(_) => false,
                };
                if is_c {
                    blk_cold = true;
                }
            }
        }
        if blk_cold {
            eff_cost += 1;
            total_insts += 1;
            continue;
        }

        // Propagate single-value constant Phis across non-loop merges.
        for phi in &b.phis {
            let mut folded_phi = false;
            if !sc.is_loop_hdr[bi] && phi.ty.is_scalar_gpr() {
                let mut agreed: Option<u64> = None;
                let mut ok = true;
                for &(pred, pv) in &phi.args {
                    if pred.index() < nb && sc.reachable[pred.index()] {
                        if sc.known[pv.index()] {
                            let v = sc.vals[pv.index()] & phi.ty.mask_u64();
                            match agreed {
                                None => agreed = Some(v),
                                Some(prev) if prev == v => {}
                                Some(_) => {
                                    ok = false;
                                    break;
                                }
                            }
                        } else {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok && let Some(v) = agreed {
                    sc.known[phi.dst.index()] = true;
                    sc.vals[phi.dst.index()] = v;
                    folded_phi = true;
                }
            }
            if !folded_phi {
                eff_cost += 1;
                total_insts += 1;
            }
        }

        for inst in &b.insts {
            match *inst {
                Inst::Param { .. } => {}
                Inst::Const { dst, ty, val } => {
                    if ty.is_scalar_gpr() {
                        sc.known[dst.index()] = true;
                        sc.vals[dst.index()] = val & ty.mask_u64();
                    }
                }
                Inst::Const128 { .. } => {
                    eff_cost += 1;
                    total_insts += 1;
                }
                Inst::Copy { dst, ty, src } | Inst::Bitcast { dst, dst_ty: ty, src } => {
                    if ty.is_scalar_gpr() && sc.known[src.index()] {
                        sc.known[dst.index()] = true;
                        sc.vals[dst.index()] = sc.vals[src.index()] & ty.mask_u64();
                    }
                }
                Inst::ZExt { dst, dst_ty, src_ty, src } => {
                    if sc.known[src.index()] {
                        sc.known[dst.index()] = true;
                        sc.vals[dst.index()] = (sc.vals[src.index()] & src_ty.mask_u64()) & dst_ty.mask_u64();
                    } else {
                        eff_cost += 1;
                        total_insts += 1;
                    }
                }
                Inst::Trunc { dst, dst_ty, src, .. } => {
                    if sc.known[src.index()] {
                        sc.known[dst.index()] = true;
                        sc.vals[dst.index()] = sc.vals[src.index()] & dst_ty.mask_u64();
                    } else {
                        eff_cost += 1;
                        total_insts += 1;
                    }
                }
                Inst::SExt { dst, dst_ty, src_ty, src } => {
                    if sc.known[src.index()] {
                        sc.known[dst.index()] = true;
                        sc.vals[dst.index()] =
                            (crate::sccp::sext_i64(src_ty, sc.vals[src.index()]) as u64) & dst_ty.mask_u64();
                    } else {
                        eff_cost += 1;
                        total_insts += 1;
                    }
                }
                Inst::IntBin { dst, ty, op, lhs, rhs } => {
                    if sc.known[lhs.index()]
                        && sc.known[rhs.index()]
                        && let Some(v) = crate::sccp::fold_int_bin(ty, op, sc.vals[lhs.index()], sc.vals[rhs.index()])
                    {
                        sc.known[dst.index()] = true;
                        sc.vals[dst.index()] = v;
                    } else {
                        eff_cost += 1;
                        total_insts += 1;
                    }
                }
                Inst::IntBinImm { dst, ty, op, lhs, imm } => {
                    if sc.known[lhs.index()]
                        && let Some(v) = crate::sccp::fold_int_bin(ty, op, sc.vals[lhs.index()], imm)
                    {
                        sc.known[dst.index()] = true;
                        sc.vals[dst.index()] = v;
                    } else {
                        eff_cost += 1;
                        total_insts += 1;
                    }
                }
                Inst::IntUn { dst, ty, op, src } => {
                    if sc.known[src.index()]
                        && let Some(v) = crate::sccp::fold_int_un(ty, op, sc.vals[src.index()])
                    {
                        sc.known[dst.index()] = true;
                        sc.vals[dst.index()] = v;
                    } else {
                        eff_cost += 1;
                        total_insts += 1;
                    }
                }
                Inst::ICmp { dst, ty, op, lhs, rhs } => {
                    if sc.known[lhs.index()]
                        && sc.known[rhs.index()]
                        && let Some(v) = crate::sccp::fold_icmp(ty, op, sc.vals[lhs.index()], sc.vals[rhs.index()])
                    {
                        sc.known[dst.index()] = true;
                        sc.vals[dst.index()] = v;
                    } else {
                        eff_cost += 1;
                        total_insts += 1;
                    }
                }
                Inst::ICmpImm { dst, ty, op, lhs, imm } => {
                    if sc.known[lhs.index()]
                        && let Some(v) = crate::sccp::fold_icmp(ty, op, sc.vals[lhs.index()], imm)
                    {
                        sc.known[dst.index()] = true;
                        sc.vals[dst.index()] = v;
                    } else {
                        eff_cost += 1;
                        total_insts += 1;
                    }
                }
                Inst::Select { dst, ty, cond, tval, fval } => {
                    if sc.known[cond.index()] {
                        let pick = if sc.vals[cond.index()] != 0 { tval } else { fval };
                        if ty.is_scalar_gpr() && sc.known[pick.index()] {
                            sc.known[dst.index()] = true;
                            sc.vals[dst.index()] = sc.vals[pick.index()] & ty.mask_u64();
                        }
                    } else {
                        eff_cost += 1;
                        total_insts += 1;
                    }
                }
                Inst::IntOvf { dst_val, dst_ovf, ty, op, lhs, rhs } => {
                    if sc.known[lhs.index()]
                        && sc.known[rhs.index()]
                        && let Some((v, ovf)) =
                            crate::sccp::fold_int_ovf(ty, op, sc.vals[lhs.index()], sc.vals[rhs.index()])
                    {
                        sc.known[dst_val.index()] = true;
                        sc.vals[dst_val.index()] = v;
                        sc.known[dst_ovf.index()] = true;
                        sc.vals[dst_ovf.index()] = ovf;
                    } else {
                        eff_cost += 1;
                        total_insts += 1;
                    }
                }
                Inst::SlotStore { ty, slot, off, val } => {
                    let si = slot.index();
                    if si < 16 {
                        if cal.slots[si].size <= 16 && ty.bytes() <= 8 && (off == 0 || off == 8) {
                            let w = (off as usize) >> 3;
                            if sc.known[val.index()] {
                                sc.slot_known[si][w] = true;
                                sc.slot_vals[si][w] = sc.vals[val.index()];
                            } else {
                                sc.slot_known[si][w] = false;
                            }
                        } else {
                            sc.slot_known[si] = [false; 2];
                        }
                    }
                    eff_cost += 1;
                    total_insts += 1;
                }
                Inst::SlotLoad { dst, ty, slot, off } => {
                    let si = slot.index();
                    if si < 16
                        && cal.slots[si].size <= 16
                        && (off == 0 || off == 8)
                        && sc.slot_known[si][(off as usize) >> 3]
                        && ty.is_scalar_gpr()
                    {
                        sc.known[dst.index()] = true;
                        sc.vals[dst.index()] = sc.slot_vals[si][(off as usize) >> 3] & ty.mask_u64();
                    } else {
                        eff_cost += 1;
                        total_insts += 1;
                    }
                }
                Inst::StackAddr { slot, .. } => {
                    if slot.index() < 16 {
                        sc.slot_known[slot.index()] = [false; 2];
                    }
                    eff_cost += 1;
                    total_insts += 1;
                }
                Inst::SlotCopy { dst_slot, src_slot, dst_off, src_off, len } => {
                    let dsi = dst_slot.index();
                    if dsi < 16 {
                        if dst_off == 0 && src_off == 0 && len == cal.slots[dsi].size && src_slot.index() < 16 {
                            sc.slot_known[dsi] = sc.slot_known[src_slot.index()];
                            sc.slot_vals[dsi] = sc.slot_vals[src_slot.index()];
                        } else {
                            sc.slot_known[dsi] = [false; 2];
                        }
                    }
                    eff_cost += 1;
                    total_insts += 1;
                }
                Inst::Call(ref ci) => {
                    sc.slot_known = [[false; 2]; 16];
                    let is_mem_or_lock = matches!(
                        ci.target,
                        CallTarget::Ext(imp) if is_mem_intrinsic_ext(imports, imp) || is_thin_lock_ext(imports, imp)
                    );
                    eff_cost += if is_mem_or_lock { 1 } else { 2 };
                    total_insts += 1;
                }
                Inst::Store { .. } | Inst::MemCpy { .. } | Inst::AtomicStore { .. } | Inst::AtomicRmw { .. } | Inst::AtomicCas { .. } => {
                    sc.slot_known = [[false; 2]; 16];
                    eff_cost += 1;
                    total_insts += 1;
                }
                _ => {
                    eff_cost += 1;
                    total_insts += 1;
                }
            }
        }

        let mut mark_succ = |s: BlockId| {
            let si = s.index();
            if si < nb {
                sc.reachable[si] = true;
                if sc.rpo_pos[si] <= cur_pos as u32 {
                    has_loop = true;
                }
            }
        };

        match &b.term {
            Terminator::Jump(t) => mark_succ(*t),
            Terminator::BrIf { cond, then_bb, else_bb } => {
                if sc.known[cond.index()] {
                    mark_succ(if sc.vals[cond.index()] != 0 { *then_bb } else { *else_bb });
                } else {
                    eff_cost += 1;
                    total_insts += 1;
                    mark_succ(*then_bb);
                    mark_succ(*else_bb);
                }
            }
            Terminator::BrICmp { ty, op, lhs, rhs, then_bb, else_bb } => {
                if sc.known[lhs.index()]
                    && sc.known[rhs.index()]
                    && let Some(v) = crate::sccp::fold_icmp(*ty, *op, sc.vals[lhs.index()], sc.vals[rhs.index()])
                {
                    mark_succ(if v != 0 { *then_bb } else { *else_bb });
                } else {
                    eff_cost += 1;
                    total_insts += 1;
                    mark_succ(*then_bb);
                    mark_succ(*else_bb);
                }
            }
            Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb } => {
                if sc.known[lhs.index()]
                    && let Some(v) = crate::sccp::fold_icmp(*ty, *op, sc.vals[lhs.index()], *imm)
                {
                    mark_succ(if v != 0 { *then_bb } else { *else_bb });
                } else {
                    eff_cost += 1;
                    total_insts += 1;
                    mark_succ(*then_bb);
                    mark_succ(*else_bb);
                }
            }
            Terminator::Switch { ty, val, default, cases } => {
                if sc.known[val.index()] {
                    let needle = sc.vals[val.index()] & ty.mask_u64();
                    let tgt = cases.iter().find(|&&(c, _)| c == needle).map_or(*default, |&(_, t)| t);
                    mark_succ(tgt);
                } else {
                    eff_cost += 1;
                    total_insts += 1;
                    mark_succ(*default);
                    for &(_, t) in cases {
                        mark_succ(t);
                    }
                }
            }
            Terminator::TailCall { target, .. } => {
                let is_thin = matches!(*target, CallTarget::Ext(imp) if is_thin_lock_ext(imports, imp));
                eff_cost += if is_thin { 1 } else { 2 };
                total_insts += 1;
            }
            Terminator::Ret(_) | Terminator::Trap | Terminator::Unreachable => {}
        }
    }

    Some(FoldedCost { eff_cost, total_insts: total_insts.max(1), has_loop })
}

/// Checks if two ABI registers refer to the same physical slot/register.
#[inline]
fn abi_reg_matches(a: AbiReg, b: AbiReg) -> bool {
    match (a, b) {
        (AbiReg::Gpr(x) | AbiReg::GprSext(x), AbiReg::Gpr(y) | AbiReg::GprSext(y)) => x == y,
        (AbiReg::Fpr(x), AbiReg::Fpr(y)) => x == y,
        (AbiReg::Stack { off: x, .. }, AbiReg::Stack { off: y, .. }) => x == y,
        _ => false,
    }
}

/// Checks if a value of type `from` can be cleanly converted to `to` without ABI mismatch.
#[inline]
fn can_convert_ty(from: Ty, to: Ty) -> bool {
    if from == to {
        return true;
    }
    if from.bytes() == to.bytes() && from != Ty::V128 && to != Ty::V128 {
        return true;
    }
    from.is_scalar_gpr() && to.is_scalar_gpr()
}

/// Emits a conversion from `src` (`from_ty`) to `to_ty` (appending to `out_insts`), returning the resulting `Val`.
fn emit_ty_convert(
    caller: &mut SsaFn,
    out_insts: &mut Vec<Inst>,
    src: Val,
    from_ty: Ty,
    to_ty: Ty,
    sext: bool,
) -> Val {
    if from_ty == to_ty {
        return src;
    }
    let dst = caller.new_val(to_ty);
    if from_ty.bytes() == to_ty.bytes() {
        if from_ty.is_scalar_gpr() && to_ty.is_scalar_gpr() {
            out_insts.push(Inst::Copy { dst, ty: to_ty, src });
        } else {
            out_insts.push(Inst::Bitcast { dst, dst_ty: to_ty, src });
        }
    } else if from_ty.bytes() > to_ty.bytes() {
        out_insts.push(Inst::Trunc { dst, dst_ty: to_ty, src_ty: from_ty, src });
    } else if sext {
        out_insts.push(Inst::SExt { dst, dst_ty: to_ty, src_ty: from_ty, src });
    } else {
        out_insts.push(Inst::ZExt { dst, dst_ty: to_ty, src_ty: from_ty, src });
    }
    dst
}

fn find_abi_arg(args: &[(AbiReg, Ty, Val)], want: AbiReg) -> Option<(AbiReg, Ty, Val)> {
    args.iter().copied().find(|&(r, _, _)| abi_reg_matches(r, want))
}

/// True iff any block in `cal` invokes a foreign `CallTarget::Ext` or a `Terminator::TailCall`
/// (e.g. `lower_foreign_shim` for `extern "C-unwind" { fn objc_msgSend(); }`, or variadic C shims).
/// Such callees rely on out-of-line ABI register passthrough when called via a transmuted fn pointer
/// with more arguments than `cal.params` declares — inlining them would silently drop unbound args!
fn has_ext_call_or_tail(cal: &SsaFn, blocks: Option<&[BlockId]>) -> bool {
    let check_blk = |b: &crate::ir::Block| -> bool {
        matches!(b.term, Terminator::TailCall { .. })
            || b.insts.iter().any(|i| matches!(i, Inst::Call(ci) if matches!(ci.target, CallTarget::Ext(_))))
    };
    match blocks {
        Some(rpo) => rpo.iter().any(|&bb| check_blk(&cal.blocks[bb.index()])),
        None => cal.blocks.iter().any(check_blk),
    }
}

/// Verifies every entry-block `Inst::Param` and every reachable `Ret` in `cal` matches `ci`'s ABI cleanly,
/// and never drops unbound caller arguments on transmuted `CallTarget::Ext` / `TailCall` shims (`objc_msgSend`).
fn abi_can_inline_call(ci: &CallInfo, cal: &SsaFn, cal_rpo: &[BlockId]) -> bool {
    if has_ext_call_or_tail(cal, Some(cal_rpo)) {
        for &(arg_reg, _, _) in &ci.args {
            if !cal.params.iter().any(|&(pr, _, _)| abi_reg_matches(pr, arg_reg)) {
                return false;
            }
        }
    }
    for &bb in cal_rpo {
        let b = &cal.blocks[bb.index()];
        if bb == BlockId::ENTRY {
            for inst in &b.insts {
                if let Inst::Param { ty, reg, .. } = *inst {
                    let Some((_, arg_ty, _)) = find_abi_arg(&ci.args, reg) else { return false };
                    if !can_convert_ty(arg_ty, ty) {
                        return false;
                    }
                }
            }
        }
        if let Terminator::Ret(rets) = &b.term {
            for &(want_reg, want_ty, _) in &ci.rets {
                let Some((_, got_ty, _)) = find_abi_arg(rets, want_reg) else { return false };
                if !can_convert_ty(got_ty, want_ty) {
                    return false;
                }
            }
        }
    }
    true
}

/// Verifies every entry-block `Inst::Param` in `cal` matches a tail-call's `args`, and never drops
/// unbound caller arguments on transmuted `CallTarget::Ext` / `TailCall` shims (`objc_msgSend`).
fn abi_can_inline_tail(args: &[(AbiReg, Ty, Val)], cal: &SsaFn) -> bool {
    if has_ext_call_or_tail(cal, None) {
        for &(arg_reg, _, _) in args {
            if !cal.params.iter().any(|&(pr, _, _)| abi_reg_matches(pr, arg_reg)) {
                return false;
            }
        }
    }
    if let Some(b) = cal.blocks.first() {
        for inst in &b.insts {
            if let Inst::Param { ty, reg, .. } = *inst {
                let Some((_, arg_ty, _)) = find_abi_arg(args, reg) else { return false };
                if !can_convert_ty(arg_ty, ty) {
                    return false;
                }
            }
        }
    }
    true
}

#[inline]
fn is_tiny_or_hint(is_tiny: bool, had_const_arg: bool, hint: u8) -> bool {
    is_tiny || had_const_arg || (hint & (FN_HINT_INLINE | FN_HINT_INLINE_ALWAYS)) != 0
}

/// Verifies that inlining `cal` (which has internal cleanup landing pads) into `caller` at `(call_bb, caller_lp)`
/// can soundly chain every callee `__Unwind_Resume(exc)` into `caller_lp`.
fn can_chain_cleanup_lpad(
    caller: &SsaFn,
    call_bb: BlockId,
    caller_lp: BlockId,
    cal: &SsaFn,
    cal_rpo: &[BlockId],
    imports: &[String],
) -> bool {
    if caller_lp == BlockId::ENTRY || caller_lp == call_bb || caller_lp.index() >= caller.blocks.len() {
        return false;
    }
    let lp_blk = &caller.blocks[caller_lp.index()];
    // `caller_lp` must not loop back to itself directly.
    let mut self_edge = false;
    lp_blk.for_each_succ(|s| {
        if s == caller_lp {
            self_edge = true;
        }
    });
    if self_edge {
        return false;
    }
    // Every `Phi` in `caller_lp` must have an entry for `call_bb`.
    if lp_blk.phis.iter().any(|phi| !phi.args.iter().any(|&(p, _)| p == call_bb)) {
        return false;
    }
    // `caller_lp` may have at most one `Inst::Param`, at index 0, capturing `Gpr(0)` (`Ty::Ptr`).
    for (idx, inst) in lp_blk.insts.iter().enumerate() {
        if let Inst::Param { ty, reg, .. } = *inst
            && (idx != 0 || reg != AbiReg::Gpr(0) || ty != Ty::Ptr)
        {
            return false;
        }
    }
    // Every reachable `__Unwind_Resume` in `cal` must pass `Gpr(0)` as a `Ty::Ptr`/`Ty::I64` exception pointer.
    for &bb in cal_rpo {
        let b = &cal.blocks[bb.index()];
        for inst in &b.insts {
            if let Inst::Call(ci) = inst
                && is_unwind_resume_target(ci.target, imports)
            {
                let Some((_, arg_ty, _)) = find_abi_arg(&ci.args, AbiReg::Gpr(0)) else {
                    return false;
                };
                if !can_convert_ty(arg_ty, Ty::Ptr) {
                    return false;
                }
            }
        }
        if let Terminator::TailCall { target, args } = &b.term
            && is_unwind_resume_target(*target, imports)
        {
            let Some((_, arg_ty, _)) = find_abi_arg(args, AbiReg::Gpr(0)) else {
                return false;
            };
            if !can_convert_ty(arg_ty, Ty::Ptr) {
                return false;
            }
        }
    }
    true
}

/// Inlines normal `Inst::Call` at `(call_bb, call_idx)` into `caller`. Returns `Some(cont_bb)` on success.
fn inline_normal_call(
    caller: &mut SsaFn,
    call_bb: BlockId,
    call_idx: usize,
    cal: &SsaFn,
    cal_rpo: &[BlockId],
    imports: &[String],
) -> Option<BlockId> {
    if cal_rpo.is_empty() {
        return None;
    }

    // Extract the `CallInfo` and split `call_bb` into `(call_bb, cont_bb)`.
    let tail_insts = caller.blocks[call_bb.index()].insts.split_off(call_idx + 1);
    let call_inst = caller.blocks[call_bb.index()].insts.pop().unwrap();
    let Inst::Call(ci) = call_inst else { unreachable!() };
    let old_term = std::mem::replace(&mut caller.blocks[call_bb.index()].term, Terminator::Unreachable);
    let caller_loop_depth = caller.blocks[call_bb.index()].loop_depth;
    let caller_is_cold = caller.blocks[call_bb.index()].is_cold;

    // Snapshot any incoming `(call_bb, v)` entries in `ci.lpad`'s Phi nodes BEFORE splitting `call_bb`.
    let lpad_phi_vals: Vec<Option<Val>> = match ci.lpad {
        Some(lp) if !caller.blocks[lp.index()].phis.is_empty() => caller.blocks[lp.index()]
            .phis
            .iter()
            .map(|phi| phi.args.iter().find(|&&(p, _)| p == call_bb).map(|&(_, v)| v))
            .collect(),
        _ => Vec::new(),
    };

    let cont_bb = caller.new_block();
    caller.blocks[cont_bb.index()].insts = tail_insts;
    caller.blocks[cont_bb.index()].term = old_term;
    caller.blocks[cont_bb.index()].loop_depth = caller_loop_depth;
    caller.blocks[cont_bb.index()].is_cold = caller_is_cold;

    // Fix `Phi` predecessors in every successor now reached from `cont_bb` instead of `call_bb`!
    fix_phis_after_split(caller, call_bb, cont_bb);

    // If `ci.lpad` had Phi nodes and neither `call_bb` nor `cont_bb` still targets `lp`, drop stale `(call_bb, _)`.
    if let Some(lp) = ci.lpad
        && !lpad_phi_vals.is_empty()
    {
        let call_has_lp = caller.blocks[call_bb.index()]
            .insts
            .iter()
            .any(|i| matches!(i, Inst::Call(c) if c.lpad == Some(lp)));
        if !call_has_lp {
            for phi in &mut caller.blocks[lp.index()].phis {
                phi.args.retain(|&(p, _)| p != call_bb);
            }
        }
    }

    // Clone slots and update `out_args`.
    let slot_map = clone_slots(caller, cal);
    caller.out_args = caller.out_args.max(cal.out_args);

    // Allocate caller blocks for every reachable block of `cal`.
    let mut blk_map = vec![BlockId::INVALID; cal.blocks.len()];
    for &old_b in cal_rpo {
        let nb = caller.new_block();
        blk_map[old_b.index()] = nb;
        caller.blocks[nb.index()].loop_depth = caller_loop_depth.saturating_add(cal.blocks[old_b.index()].loop_depth);
        caller.blocks[nb.index()].is_cold = caller_is_cold || cal.blocks[old_b.index()].is_cold;
    }

    // Allocate `val_map` for all params (mapped to caller args) and all defs in reachable callee blocks.
    let mut val_map = vec![Val::INVALID; cal.val_ty.len()];
    let mut conv_insts = Vec::new();
    for &old_b in cal_rpo {
        let b = &cal.blocks[old_b.index()];
        for phi in &b.phis {
            val_map[phi.dst.index()] = caller.new_val(phi.ty);
        }
        for inst in &b.insts {
            if old_b == BlockId::ENTRY
                && let Inst::Param { dst, ty, reg } = *inst
            {
                let (arg_reg, arg_ty, arg_val) = find_abi_arg(&ci.args, reg).unwrap();
                let sext = matches!(arg_reg, AbiReg::GprSext(_)) || matches!(reg, AbiReg::GprSext(_));
                val_map[dst.index()] = emit_ty_convert(caller, &mut conv_insts, arg_val, arg_ty, ty, sext);
            } else {
                inst.for_each_def(|v| {
                    val_map[v.index()] = caller.new_val(cal.val_ty(v));
                });
            }
        }
    }
    clone_nonnull(caller, cal, &mut val_map, &mut conv_insts);
    caller.blocks[call_bb.index()].insts.extend(conv_insts);
    caller.blocks[call_bb.index()].term = Terminator::Jump(blk_map[BlockId::ENTRY.index()]);

    // Clone instructions, phis, and terminators of every reachable callee block.
    // When `ci.lpad == Some(caller_lp)`, intercept any callee `__Unwind_Resume(exc)` so it chains directly into
    // `caller_lp` instead of unwinding past the caller's cleanup pads (unlocking `TypedArena::alloc`, `Vec::push`, etc.!).
    let mut returns: Vec<(BlockId, Vec<Val>)> = Vec::new();
    let mut resume_sites: Vec<(BlockId, Val)> = Vec::new();
    for &old_b in cal_rpo {
        let new_b = blk_map[old_b.index()];
        let src_b = &cal.blocks[old_b.index()];

        // Clone Phis (retaining only reachable predecessors).
        let mut new_phis = Vec::with_capacity(src_b.phis.len());
        for phi in &src_b.phis {
            let mut args = Vec::with_capacity(phi.args.len());
            for &(p, v) in &phi.args {
                let np = blk_map[p.index()];
                if np != BlockId::INVALID {
                    args.push((np, map_val(v, &val_map)));
                }
            }
            new_phis.push(Phi { dst: val_map[phi.dst.index()], ty: phi.ty, args });
        }

        // Clone instructions (skipping entry-block `Inst::Param`, preserving landing-pad `x0` capture `Inst::Param`).
        let mut new_insts = Vec::with_capacity(src_b.insts.len());
        let mut chained_resume = false;
        for inst in &src_b.insts {
            if old_b == BlockId::ENTRY && matches!(inst, Inst::Param { .. }) {
                continue;
            }
            if ci.lpad.is_some()
                && let Inst::Call(inner_ci) = inst
                && is_unwind_resume_target(inner_ci.target, imports)
                && let Some((_, arg_ty, arg_val)) = find_abi_arg(&inner_ci.args, AbiReg::Gpr(0))
            {
                let mapped_exc = map_val(arg_val, &val_map);
                let exc_ptr = emit_ty_convert(caller, &mut new_insts, mapped_exc, arg_ty, Ty::Ptr, false);
                resume_sites.push((new_b, exc_ptr));
                chained_resume = true;
                break;
            }
            let cloned = clone_inst(inst, &val_map, &slot_map, &blk_map, ci.lpad, ci.lpad_catch);
            new_insts.push(cloned);
        }

        // Clone terminator (converting `Ret` / `TailCall` to jump into `cont_bb`, or chaining `__Unwind_Resume`).
        let new_term = if chained_resume {
            Terminator::Unreachable
        } else {
            match &src_b.term {
                Terminator::Ret(ret_vals) => {
                    let mut matched = Vec::with_capacity(ci.rets.len());
                    for &(want_reg, want_ty, _) in &ci.rets {
                        let (got_reg, got_ty, got_val) = find_abi_arg(ret_vals, want_reg).unwrap();
                        let mapped_v = map_val(got_val, &val_map);
                        let sext = matches!(got_reg, AbiReg::GprSext(_)) || matches!(want_reg, AbiReg::GprSext(_));
                        matched.push(emit_ty_convert(caller, &mut new_insts, mapped_v, got_ty, want_ty, sext));
                    }
                    returns.push((new_b, matched));
                    Terminator::Jump(cont_bb)
                }
                Terminator::TailCall { target, args }
                    if ci.lpad.is_some() && is_unwind_resume_target(*target, imports) =>
                {
                    let (_, arg_ty, arg_val) = find_abi_arg(args, AbiReg::Gpr(0)).unwrap();
                    let mapped_exc = map_val(arg_val, &val_map);
                    let exc_ptr = emit_ty_convert(caller, &mut new_insts, mapped_exc, arg_ty, Ty::Ptr, false);
                    resume_sites.push((new_b, exc_ptr));
                    Terminator::Unreachable
                }
                Terminator::TailCall { target, args } => {
                    let mapped_target = match *target {
                        CallTarget::Direct(f) => CallTarget::Direct(f),
                        CallTarget::Ext(e) => CallTarget::Ext(e),
                        CallTarget::Indirect(v) => CallTarget::Indirect(map_val(v, &val_map)),
                    };
                    let mapped_args: Vec<(AbiReg, Ty, Val)> =
                        args.iter().map(|&(r, t, v)| (r, t, map_val(v, &val_map))).collect();
                    let mut call_rets = Vec::with_capacity(ci.rets.len());
                    let mut matched = Vec::with_capacity(ci.rets.len());
                    for &(want_reg, want_ty, _) in &ci.rets {
                        let rv = caller.new_val(want_ty);
                        call_rets.push((want_reg, want_ty, rv));
                        matched.push(rv);
                    }
                    new_insts.push(Inst::Call(Box::new(CallInfo {
                        target: mapped_target,
                        args: mapped_args,
                        rets: call_rets,
                        lpad: ci.lpad,
                        lpad_catch: ci.lpad_catch,
                    })));
                    returns.push((new_b, matched));
                    Terminator::Jump(cont_bb)
                }
                other => clone_term(other, &val_map, &blk_map),
            }
        };

        caller.blocks[new_b.index()].phis = new_phis;
        caller.blocks[new_b.index()].insts = new_insts;
        caller.blocks[new_b.index()].term = new_term;
    }

    // If `ci.lpad` had Phi nodes, add `(new_b, orig_v)` for every cloned callee block that now invokes `lp`.
    if let Some(lp) = ci.lpad
        && !lpad_phi_vals.is_empty()
    {
        let mut lpad_callers: Vec<BlockId> = Vec::new();
        for &old_b in cal_rpo {
            let new_b = blk_map[old_b.index()];
            if caller.blocks[new_b.index()]
                .insts
                .iter()
                .any(|i| matches!(i, Inst::Call(c) if c.lpad == Some(lp)))
            {
                lpad_callers.push(new_b);
            }
        }
        if !lpad_callers.is_empty() {
            for (phi, orig_v) in caller.blocks[lp.index()].phis.iter_mut().zip(lpad_phi_vals.iter()) {
                if let Some(v) = *orig_v {
                    for &nb in &lpad_callers {
                        if !phi.args.iter().any(|&(p, _)| p == nb) {
                            phi.args.push((nb, v));
                        }
                    }
                }
            }
        }
    }

    // Chain intercepted callee `__Unwind_Resume(exc)` blocks directly into `caller_lp`:
    // split `lp` into `(lp [libunwind Param(x0) -> Jump(lp_body)], lp_body [Phi(exc) + Phi(orig_phis) + body])`
    // so both libunwind throws to `lp` AND resumed cleanup jumps from `cal` share `lp_body` cleanly in valid SSA!
    if let Some(lp) = ci.lpad
        && !resume_sites.is_empty()
    {
        let lp_idx = lp.index();
        let lp_has_preds = caller.blocks.iter().enumerate().any(|(bi, b)| {
            if bi == lp_idx {
                return false;
            }
            let mut hits = false;
            b.for_each_succ(|s| {
                if s == lp {
                    hits = true;
                }
            });
            hits
        });

        let lp_body = caller.new_block();
        let lp_loop_d = caller.blocks[lp_idx].loop_depth;
        caller.blocks[lp_body.index()].loop_depth = lp_loop_d;
        caller.blocks[lp_body.index()].is_cold = true;

        let old_lp_phis = std::mem::take(&mut caller.blocks[lp_idx].phis);
        let mut old_lp_insts = std::mem::take(&mut caller.blocks[lp_idx].insts);
        let old_lp_term = std::mem::replace(
            &mut caller.blocks[lp_idx].term,
            if lp_has_preds { Terminator::Jump(lp_body) } else { Terminator::Unreachable },
        );

        let lead_exc_param = match old_lp_insts.first() {
            Some(&Inst::Param { dst, ty: Ty::Ptr, reg: AbiReg::Gpr(0) }) => {
                old_lp_insts.remove(0);
                Some(dst)
            }
            _ => None,
        };

        caller.blocks[lp_body.index()].insts = old_lp_insts;
        caller.blocks[lp_body.index()].term = old_lp_term;
        fix_phis_after_split(caller, lp, lp_body);

        if lp_has_preds {
            if let Some(orig_exc_dst) = lead_exc_param {
                let exc_u = caller.new_val(Ty::Ptr);
                caller.blocks[lp_idx].insts.push(Inst::Param { dst: exc_u, ty: Ty::Ptr, reg: AbiReg::Gpr(0) });
                let mut args = Vec::with_capacity(1 + resume_sites.len());
                args.push((lp, exc_u));
                for &(rb, rexc) in &resume_sites {
                    args.push((rb, rexc));
                }
                caller.blocks[lp_body.index()].phis.push(Phi { dst: orig_exc_dst, ty: Ty::Ptr, args });
            }
            for (phi, orig_v) in old_lp_phis.into_iter().zip(lpad_phi_vals.iter()) {
                let phi_u = caller.new_val(phi.ty);
                let orig_dst = phi.dst;
                let phi_ty = phi.ty;
                caller.blocks[lp_idx].phis.push(Phi { dst: phi_u, ty: phi_ty, args: phi.args });
                let mut body_args = Vec::with_capacity(1 + resume_sites.len());
                body_args.push((lp, phi_u));
                if let Some(v) = *orig_v {
                    for &(rb, _) in &resume_sites {
                        body_args.push((rb, v));
                    }
                }
                caller.blocks[lp_body.index()].phis.push(Phi { dst: orig_dst, ty: phi_ty, args: body_args });
            }
        } else {
            if let Some(orig_exc_dst) = lead_exc_param {
                let args: Vec<(BlockId, Val)> = resume_sites.iter().copied().collect();
                caller.blocks[lp_body.index()].phis.push(Phi { dst: orig_exc_dst, ty: Ty::Ptr, args });
            }
            for (phi, orig_v) in old_lp_phis.into_iter().zip(lpad_phi_vals.iter()) {
                if let Some(v) = *orig_v {
                    let body_args: Vec<(BlockId, Val)> = resume_sites.iter().map(|&(rb, _)| (rb, v)).collect();
                    caller.blocks[lp_body.index()].phis.push(Phi { dst: phi.dst, ty: phi.ty, args: body_args });
                }
            }
        }

        for &(rb, _) in &resume_sites {
            caller.blocks[rb.index()].term = Terminator::Jump(lp_body);
        }
    }

    // Bind `ci.rets` into `cont_bb` via `Phi` (multiple returns), `Copy` (single return), or `Const 0` (diverging).
    if !ci.rets.is_empty() {
        if returns.is_empty() {
            let mut prefix = Vec::with_capacity(ci.rets.len());
            for &(_, dst_ty, orig_dst) in &ci.rets {
                if dst_ty == Ty::I128 {
                    prefix.push(Inst::Const128 { dst: orig_dst, lo: 0, hi: 0 });
                } else if dst_ty == Ty::V128 {
                    let z = caller.new_val(Ty::I64);
                    prefix.push(Inst::Const { dst: z, ty: Ty::I64, val: 0 });
                    prefix.push(Inst::VecSplat { dst: orig_dst, elem: VecElem::I64, src: z });
                } else {
                    prefix.push(Inst::Const { dst: orig_dst, ty: dst_ty, val: 0 });
                }
            }
            prefix.extend(std::mem::take(&mut caller.blocks[cont_bb.index()].insts));
            caller.blocks[cont_bb.index()].insts = prefix;
        } else if returns.len() == 1 {
            let mut prefix = Vec::with_capacity(ci.rets.len());
            for (ri, &(_, dst_ty, orig_dst)) in ci.rets.iter().enumerate() {
                prefix.push(Inst::Copy { dst: orig_dst, ty: dst_ty, src: returns[0].1[ri] });
            }
            prefix.extend(std::mem::take(&mut caller.blocks[cont_bb.index()].insts));
            caller.blocks[cont_bb.index()].insts = prefix;
        } else {
            for (ri, &(_, dst_ty, orig_dst)) in ci.rets.iter().enumerate() {
                let args: Vec<(BlockId, Val)> = returns.iter().map(|(b, vs)| (*b, vs[ri])).collect();
                caller.blocks[cont_bb.index()].phis.push(Phi { dst: orig_dst, ty: dst_ty, args });
            }
        }
    }

    Some(cont_bb)
}

/// Inlines a `Terminator::TailCall` directly at `call_bb` (returns stay `Ret`, tail calls stay `TailCall`).
#[allow(dead_code)]
fn inline_tail_call(caller: &mut SsaFn, call_bb: BlockId, cal: &SsaFn) -> bool {
    inline_tail_call_with_rpo(caller, call_bb, cal, None)
}

fn inline_tail_call_with_rpo(
    caller: &mut SsaFn,
    call_bb: BlockId,
    cal: &SsaFn,
    cal_rpo_hint: Option<&[BlockId]>,
) -> bool {
    let owned_rpo;
    let cal_rpo: &[BlockId] = match cal_rpo_hint {
        Some(h) => h,
        None => {
            owned_rpo = cal.rpo();
            &owned_rpo
        }
    };
    if cal_rpo.is_empty() {
        return false;
    }
    let old_term = std::mem::replace(&mut caller.blocks[call_bb.index()].term, Terminator::Unreachable);
    let Terminator::TailCall { args: call_args, .. } = old_term else {
        caller.blocks[call_bb.index()].term = old_term;
        return false;
    };
    let caller_loop_depth = caller.blocks[call_bb.index()].loop_depth;
    let caller_is_cold = caller.blocks[call_bb.index()].is_cold;

    let slot_map = clone_slots(caller, cal);
    caller.out_args = caller.out_args.max(cal.out_args);

    let mut blk_map = vec![BlockId::INVALID; cal.blocks.len()];
    for &old_b in cal_rpo {
        let nb = caller.new_block();
        blk_map[old_b.index()] = nb;
        caller.blocks[nb.index()].loop_depth = caller_loop_depth.saturating_add(cal.blocks[old_b.index()].loop_depth);
        caller.blocks[nb.index()].is_cold = caller_is_cold || cal.blocks[old_b.index()].is_cold;
    }

    let mut val_map = vec![Val::INVALID; cal.val_ty.len()];
    let mut conv_insts = Vec::new();
    for &old_b in cal_rpo {
        let b = &cal.blocks[old_b.index()];
        for phi in &b.phis {
            val_map[phi.dst.index()] = caller.new_val(phi.ty);
        }
        for inst in &b.insts {
            if old_b == BlockId::ENTRY
                && let Inst::Param { dst, ty, reg } = *inst
            {
                let (arg_reg, arg_ty, arg_val) = find_abi_arg(&call_args, reg).unwrap();
                let sext = matches!(arg_reg, AbiReg::GprSext(_)) || matches!(reg, AbiReg::GprSext(_));
                val_map[dst.index()] = emit_ty_convert(caller, &mut conv_insts, arg_val, arg_ty, ty, sext);
            } else {
                inst.for_each_def(|v| {
                    val_map[v.index()] = caller.new_val(cal.val_ty(v));
                });
            }
        }
    }
    clone_nonnull(caller, cal, &mut val_map, &mut conv_insts);
    caller.blocks[call_bb.index()].insts.extend(conv_insts);
    caller.blocks[call_bb.index()].term = Terminator::Jump(blk_map[BlockId::ENTRY.index()]);

    for &old_b in cal_rpo {
        let new_b = blk_map[old_b.index()];
        let src_b = &cal.blocks[old_b.index()];
        let mut new_phis = Vec::with_capacity(src_b.phis.len());
        for phi in &src_b.phis {
            let mut args = Vec::with_capacity(phi.args.len());
            for &(p, v) in &phi.args {
                let np = blk_map[p.index()];
                if np != BlockId::INVALID {
                    args.push((np, map_val(v, &val_map)));
                }
            }
            new_phis.push(Phi { dst: val_map[phi.dst.index()], ty: phi.ty, args });
        }
        let mut new_insts = Vec::with_capacity(src_b.insts.len());
        for inst in &src_b.insts {
            if old_b == BlockId::ENTRY && matches!(inst, Inst::Param { .. }) {
                continue;
            }
            new_insts.push(clone_inst(inst, &val_map, &slot_map, &blk_map, None, false));
        }
        let new_term = clone_term(&src_b.term, &val_map, &blk_map);
        caller.blocks[new_b.index()].phis = new_phis;
        caller.blocks[new_b.index()].insts = new_insts;
        caller.blocks[new_b.index()].term = new_term;
    }
    true
}

fn fix_phis_after_split(caller: &mut SsaFn, call_bb: BlockId, cont_bb: BlockId) {
    let mut cont_succs = Vec::new();
    caller.blocks[cont_bb.index()].for_each_succ(|s| {
        if !cont_succs.contains(&s) {
            cont_succs.push(s);
        }
    });
    let mut call_still_succs = Vec::new();
    for inst in &caller.blocks[call_bb.index()].insts {
        if let Inst::Call(ci) = inst
            && let Some(lp) = ci.lpad
            && !call_still_succs.contains(&lp)
        {
            call_still_succs.push(lp);
        }
    }
    for succ in cont_succs {
        let still_from_call = call_still_succs.contains(&succ);
        for phi in &mut caller.blocks[succ.index()].phis {
            if still_from_call {
                if let Some(&(_, v)) = phi.args.iter().find(|&&(p, _)| p == call_bb) {
                    phi.args.push((cont_bb, v));
                }
            } else {
                for (p, _) in &mut phi.args {
                    if *p == call_bb {
                        *p = cont_bb;
                    }
                }
            }
        }
    }
}

/// Takes over what `cal.nonnull` says about the values of the inlined body. A parameter that is never 0 says it about the
/// argument, from the call on: a `Copy` there stands for it.
fn clone_nonnull(caller: &mut SsaFn, cal: &SsaFn, val_map: &mut [Val], at_call: &mut Vec<Inst>) {
    for v in cal.nonnull.iter() {
        let mut new = val_map[v.index()];
        if !new.is_valid() {
            continue;
        }
        if let Some(&(_, ty, _)) = cal.params.iter().find(|p| p.2 == v) {
            if caller.nonnull.contains(new) {
                continue;
            }
            let src = new;
            new = caller.new_val(ty);
            at_call.push(Inst::Copy { dst: new, ty, src });
            val_map[v.index()] = new;
        }
        caller.nonnull.insert(new);
    }
}

fn clone_slots(caller: &mut SsaFn, cal: &SsaFn) -> Vec<SlotId> {
    let mut map = Vec::with_capacity(cal.slots.len());
    for s in &cal.slots {
        let id = caller.new_slot(s.size, s.align, u32::MAX);
        caller.slots[id.index()].escaped = s.escaped;
        caller.slots[id.index()].dead = s.dead;
        map.push(id);
    }
    map
}

#[inline]
fn map_val(v: Val, val_map: &[Val]) -> Val {
    if v.is_valid() { val_map[v.index()] } else { Val::INVALID }
}

fn clone_inst(
    inst: &Inst,
    val_map: &[Val],
    slot_map: &[SlotId],
    blk_map: &[BlockId],
    caller_lpad: Option<BlockId>,
    caller_lpad_catch: bool,
) -> Inst {
    let mut c = inst.clone();
    // Remap definitions.
    match &mut c {
        Inst::Const { dst, .. }
        | Inst::Const128 { dst, .. }
        | Inst::Copy { dst, .. }
        | Inst::Param { dst, .. }
        | Inst::StackAddr { dst, .. }
        | Inst::GlobalAddr { dst, .. }
        | Inst::ParamAddr { dst, .. }
        | Inst::IntBin { dst, .. }
        | Inst::IntBinImm { dst, .. }
        | Inst::IntUn { dst, .. }
        | Inst::FltBin { dst, .. }
        | Inst::FltUn { dst, .. }
        | Inst::MAdd { dst, .. }
        | Inst::ICmp { dst, .. }
        | Inst::ICmpImm { dst, .. }
        | Inst::FCmp { dst, .. }
        | Inst::Select { dst, .. }
        | Inst::ZExt { dst, .. }
        | Inst::SExt { dst, .. }
        | Inst::Trunc { dst, .. }
        | Inst::IntToFlt { dst, .. }
        | Inst::FltToInt { dst, .. }
        | Inst::FpExt { dst, .. }
        | Inst::FpTrunc { dst, .. }
        | Inst::Bitcast { dst, .. }
        | Inst::PtrIdx { dst, .. }
        | Inst::Load { dst, .. }
        | Inst::LoadIdx { dst, .. }
        | Inst::SlotLoad { dst, .. }
        | Inst::AtomicLoad { dst, .. }
        | Inst::AtomicRmw { dst, .. }
        | Inst::VecSplat { dst, .. }
        | Inst::VecLoad { dst, .. }
        | Inst::VecBin { dst, .. }
        | Inst::VecUn { dst, .. }
        | Inst::VecBsl { dst, .. }
        | Inst::VecExtract { dst, .. }
        | Inst::VecInsert { dst, .. }
        | Inst::VecLow { dst, .. }
        | Inst::VecReduceAdd { dst, .. }
        | Inst::VecConst { dst, .. }
        | Inst::VecReduce { dst, .. }
        | Inst::VecAnyTrue { dst, .. }
        | Inst::VecFirstTrue { dst, .. }
        | Inst::VecExt { dst, .. }
        | Inst::VecTbl { dst, .. } => *dst = map_val(*dst, val_map),
        Inst::IntOvf { dst_val, dst_ovf, .. } => {
            *dst_val = map_val(*dst_val, val_map);
            *dst_ovf = map_val(*dst_ovf, val_map);
        }
        Inst::AtomicCas { dst_old, dst_ok, .. } => {
            *dst_old = map_val(*dst_old, val_map);
            *dst_ok = map_val(*dst_ok, val_map);
        }
        Inst::Call(ci) => {
            for (_, _, v) in &mut ci.rets {
                *v = map_val(*v, val_map);
            }
            if let Some(lp) = &mut ci.lpad {
                *lp = blk_map[lp.index()];
            } else if caller_lpad.is_some() {
                ci.lpad = caller_lpad;
                ci.lpad_catch = caller_lpad_catch;
            }
        }
        Inst::Store { .. }
        | Inst::StoreIdx { .. }
        | Inst::SlotStore { .. }
        | Inst::SlotCopy { .. }
        | Inst::MemCpy { .. }
        | Inst::AtomicStore { .. }
        | Inst::Fence { .. }
        | Inst::Prefetch { .. }
        | Inst::VecStore { .. } => {}
    }
    // Remap slots.
    match &mut c {
        Inst::StackAddr { slot, .. } | Inst::SlotLoad { slot, .. } | Inst::SlotStore { slot, .. } => {
            *slot = slot_map[slot.index()];
        }
        Inst::SlotCopy { dst_slot, src_slot, .. } => {
            *dst_slot = slot_map[dst_slot.index()];
            *src_slot = slot_map[src_slot.index()];
        }
        _ => {}
    }
    // Remap uses.
    c.remap_uses(|v| *v = map_val(*v, val_map));
    c
}

fn clone_term(term: &Terminator, val_map: &[Val], blk_map: &[BlockId]) -> Terminator {
    let mut c = term.clone();
    c.remap_uses(|v| *v = map_val(*v, val_map));
    c.remap_succs(|s| *s = blk_map[s.index()]);
    c
}

/// Lightweight O(N) post-inline `Inst::Copy` propagation so higher-level callers see folded constants & smaller cost.
/// A copy that says its value is never 0 (`clone_nonnull`) stays, unless that is plain anyway.
fn quick_copy_prop(f: &mut SsaFn) {
    let mut repl: FxMap<u32, Val> = FxMap::default();
    let mut sure = f.nonnull.clone();
    for b in f.blocks.iter().filter(|_| !f.nonnull.is_empty()) {
        for inst in &b.insts {
            if let Inst::StackAddr { dst, .. } | Inst::GlobalAddr { dst, .. } = *inst {
                sure.insert(dst);
            }
        }
    }
    for b in &f.blocks {
        for inst in &b.insts {
            if let Inst::Copy { dst, src, .. } = *inst
                && dst != src
                && (!f.nonnull.contains(dst) || sure.contains(src))
                && f.val_ty(dst) == f.val_ty(src)
            {
                let mut root = src;
                let mut steps = 0;
                while let Some(&next) = repl.get(&root.0) {
                    if next == root || steps > 16 {
                        break;
                    }
                    root = next;
                    steps += 1;
                }
                repl.insert(dst.0, root);
            }
        }
    }
    if repl.is_empty() {
        return;
    }
    let resolve = |v: &mut Val| {
        let mut cur = *v;
        let mut steps = 0;
        while let Some(&next) = repl.get(&cur.0) {
            if next == cur || steps > 16 {
                break;
            }
            cur = next;
            steps += 1;
        }
        *v = cur;
    };
    for b in &mut f.blocks {
        for phi in &mut b.phis {
            for (_, v) in &mut phi.args {
                resolve(v);
            }
        }
        for inst in &mut b.insts {
            inst.remap_uses(resolve);
        }
        b.term.remap_uses(resolve);
        b.insts.retain(|inst| !matches!(inst, Inst::Copy { dst, .. } if repl.contains_key(&dst.0)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{Block, IntBinOp};

    fn empty_mod(n_funcs: usize, entry: u32) -> ModuleBuf {
        let ctx = concorde_gpu::MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, concorde_codegen::ir::Caps { ops: 16, funcs: n_funcs.max(1), blocks: 4 })
            .expect("ModuleBuf::new");
        m.n_funcs = n_funcs;
        m.entry_func = entry;
        m.names = (0..n_funcs).map(|i| format!("_fn_{i}").into_boxed_str()).collect();
        m
    }

    fn make_add_one(fid: u32) -> SsaFn {
        let mut f = SsaFn::new(fid, format!("_add_one_{fid}"));
        let bb = f.new_block();
        let p = f.new_val(Ty::I64);
        let c1 = f.new_val(Ty::I64);
        let r = f.new_val(Ty::I64);
        f.params.push((AbiReg::Gpr(0), Ty::I64, p));
        f.blocks[bb.index()] = Block {
            phis: vec![],
            insts: vec![
                Inst::Param { dst: p, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Const { dst: c1, ty: Ty::I64, val: 1 },
                Inst::IntBin { dst: r, ty: Ty::I64, op: IntBinOp::Add, lhs: p, rhs: c1 },
            ],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r)]),
            loop_depth: 0,
            is_cold: false,
        };
        f
    }

    #[test]
    fn mark_cold_detects_panic_names_and_traps_and_protects_entry() {
        let mut m = empty_mod(4, 0);
        m.names[0] = "_main".into();
        m.names[1] = "_ZN4core9panicking18panic_bounds_check17h1234E".into();
        m.names[2] = "_trapper".into();
        m.names[3] = "_cold_wrapper".into();

        let mut f0 = make_add_one(0);
        f0.name = "_main".into();
        let mut f1 = make_add_one(1);
        f1.name = m.names[1].to_string();

        let mut f2 = SsaFn::new(2, "_trapper".into());
        let b2 = f2.new_block();
        f2.blocks[b2.index()].term = Terminator::Trap;

        let mut f3 = SsaFn::new(3, "_cold_wrapper".into());
        let b3 = f3.new_block();
        f3.blocks[b3.index()].term = Terminator::TailCall { target: CallTarget::Direct(2), args: vec![] };

        let mut fns = vec![Some(f0), Some(f1), Some(f2), Some(f3)];
        mark_cold_fns(&mut fns, &m);
        assert!(!fns[0].as_ref().unwrap().is_cold, "entry must stay hot");
        assert!(fns[0].as_ref().unwrap().is_exported);
        assert!(fns[1].as_ref().unwrap().is_cold, "panic_bounds_check name must be cold");
        assert!(fns[2].as_ref().unwrap().is_cold, "trap-only fn must be cold");
        assert!(fns[3].as_ref().unwrap().is_cold, "1-hop cold tail-call wrapper must be cold");
    }

    #[test]
    fn fat_lto_inlines_bottom_up_chain_and_preserves_ssa_and_skips_cold_and_recursion() {
        let m = empty_mod(4, 0);
        // fn 2: leaf `add_one(x) -> x + 1`
        let f2 = make_add_one(2);

        // fn 1: calls fn 2 twice (multi-return diamond inside? keep simple: calls fn 2 then tail-calls fn 2!)
        let mut f1 = SsaFn::new(1, "_add_two".into());
        let b1 = f1.new_block();
        let p1 = f1.new_val(Ty::I64);
        let r1 = f1.new_val(Ty::I64);
        f1.params.push((AbiReg::Gpr(0), Ty::I64, p1));
        f1.blocks[b1.index()].insts = vec![
            Inst::Param { dst: p1, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::I64, p1)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r1)],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f1.blocks[b1.index()].term = Terminator::TailCall {
            target: CallTarget::Direct(2),
            args: vec![(AbiReg::Gpr(0), Ty::I64, r1)],
        };

        // fn 0: entry calls fn 1 and also calls fn 3 (cold, must NOT inline!)
        let mut f0 = SsaFn::new(0, "_main".into());
        let b0 = f0.new_block();
        let c40 = f0.new_val(Ty::I64);
        let r0 = f0.new_val(Ty::I64);
        f0.blocks[b0.index()].insts = vec![
            Inst::Const { dst: c40, ty: Ty::I64, val: 40 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::I64, c40)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r0)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(3),
                args: vec![],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f0.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r0)]);

        // fn 3: cold trap
        let mut f3 = SsaFn::new(3, "_panic_cold".into());
        let b3 = f3.new_block();
        f3.blocks[b3.index()].term = Terminator::Trap;

        let mut fns = vec![Some(f0), Some(f1), Some(f2), Some(f3)];
        mark_cold_fns(&mut fns, &m);
        let inlined = run(&mut fns, &m, &OptConfig::for_mode(3));
        assert!(inlined >= 3, "expected bottom-up cascade (>= 3 calls inlined), got {inlined}");

        for f in fns.iter().flatten() {
            f.verify().expect("SSA verify after inlining");
        }
        // Verify fn 0 has zero calls to fn 1 or fn 2 left, while still calling cold fn 3!
        let f0_after = fns[0].as_ref().unwrap();
        let mut calls_to = Vec::new();
        for b in &f0_after.blocks {
            for inst in &b.insts {
                if let Inst::Call(ci) = inst
                    && let CallTarget::Direct(c) = ci.target
                {
                    calls_to.push(c);
                }
            }
        }
        assert_eq!(calls_to, vec![3], "hot chain 0->1->2 must fully inline while cold fn 3 stays out-of-line");
    }

    #[test]
    fn inline_multi_return_callee_creates_valid_phi_and_fixes_split_phis() {
        let m = empty_mod(2, 0);
        // fn 1: `abs_or_zero(x)`: two `Ret` blocks -> requires Phi insertion in caller `cont_bb`!
        let mut f1 = SsaFn::new(1, "_branchy".into());
        let b_ent = f1.new_block();
        let b_t = f1.new_block();
        let b_f = f1.new_block();
        let p = f1.new_val(Ty::I64);
        let c10 = f1.new_val(Ty::I64);
        let c20 = f1.new_val(Ty::I64);
        f1.params.push((AbiReg::Gpr(0), Ty::I64, p));
        f1.blocks[b_ent.index()].insts = vec![Inst::Param { dst: p, ty: Ty::I64, reg: AbiReg::Gpr(0) }];
        f1.blocks[b_ent.index()].term =
            Terminator::BrICmpImm { ty: Ty::I64, op: crate::ir::ICmpOp::Ne, lhs: p, imm: 0, then_bb: b_t, else_bb: b_f };
        f1.blocks[b_t.index()].insts = vec![Inst::Const { dst: c10, ty: Ty::I64, val: 10 }];
        f1.blocks[b_t.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c10)]);
        f1.blocks[b_f.index()].insts = vec![Inst::Const { dst: c20, ty: Ty::I64, val: 20 }];
        f1.blocks[b_f.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c20)]);

        // fn 0: diamond caller whose merge block has a Phi referencing `call_bb` (tests `fix_phis_after_split`!)
        let mut f0 = SsaFn::new(0, "_caller".into());
        let c_ent = f0.new_block();
        let c_call = f0.new_block();
        let c_alt = f0.new_block();
        let c_merge = f0.new_block();
        let p0 = f0.new_val(Ty::I64);
        let r_call = f0.new_val(Ty::I64);
        let c_alt_v = f0.new_val(Ty::I64);
        let phi_v = f0.new_val(Ty::I64);
        f0.params.push((AbiReg::Gpr(0), Ty::I64, p0));
        f0.blocks[c_ent.index()].insts = vec![Inst::Param { dst: p0, ty: Ty::I64, reg: AbiReg::Gpr(0) }];
        f0.blocks[c_ent.index()].term =
            Terminator::BrICmpImm { ty: Ty::I64, op: crate::ir::ICmpOp::Ne, lhs: p0, imm: 0, then_bb: c_call, else_bb: c_alt };
        f0.blocks[c_call.index()].insts = vec![Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(1),
            args: vec![(AbiReg::Gpr(0), Ty::I64, p0)],
            rets: vec![(AbiReg::Gpr(0), Ty::I64, r_call)],
            lpad: None,
            lpad_catch: false,
        }))];
        f0.blocks[c_call.index()].term = Terminator::Jump(c_merge);
        f0.blocks[c_alt.index()].insts = vec![Inst::Const { dst: c_alt_v, ty: Ty::I64, val: 99 }];
        f0.blocks[c_alt.index()].term = Terminator::Jump(c_merge);
        f0.blocks[c_merge.index()].phis = vec![Phi {
            dst: phi_v,
            ty: Ty::I64,
            args: vec![(c_call, r_call), (c_alt, c_alt_v)],
        }];
        f0.blocks[c_merge.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, phi_v)]);

        let mut fns = vec![Some(f0), Some(f1)];
        let inlined = run(&mut fns, &m, &OptConfig::for_mode(2));
        assert_eq!(inlined, 1);
        let f0_after = fns[0].as_ref().unwrap();
        f0_after.verify().expect("SSA verify after multi-return + split-phi inlining");
        // Verify `c_merge`'s Phi predecessor was updated from `c_call` to `cont_bb` (the actual predecessor of `c_merge`)!
        let preds = f0_after.preds();
        for &(p, _) in &f0_after.blocks[c_merge.index()].phis[0].args {
            assert!(
                preds[c_merge.index()].contains(&p),
                "c_merge phi pred bb{} must be an actual predecessor {:?}",
                p.0,
                preds[c_merge.index()]
            );
        }
    }

    /// Builds a leaf function with `n_ops` sequential `Add` instructions (`eff_cost ~ n_ops + 1`).
    fn make_chain_leaf(fid: u32, n_ops: usize) -> SsaFn {
        let mut f = SsaFn::new(fid, format!("_chain_{fid}"));
        let bb = f.new_block();
        let p = f.new_val(Ty::I64);
        let c1 = f.new_val(Ty::I64);
        f.params.push((AbiReg::Gpr(0), Ty::I64, p));
        let mut insts = vec![
            Inst::Param { dst: p, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: c1, ty: Ty::I64, val: 1 },
        ];
        let mut cur = p;
        for _ in 0..n_ops {
            let nxt = f.new_val(Ty::I64);
            insts.push(Inst::IntBin { dst: nxt, ty: Ty::I64, op: IntBinOp::Add, lhs: cur, rhs: c1 });
            cur = nxt;
        }
        f.blocks[bb.index()].insts = insts;
        f.blocks[bb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, cur)]);
        f
    }

    #[test]
    fn single_caller_internal_vs_addr_taken_and_size_modes() {
        let m = empty_mod(3, 0);
        // fn 1: 90-inst leaf, called ONLY once from fn 0 (not address-taken) -> single-caller inlined at -O2 & -Os!
        // fn 2: 90-inst leaf, called once from fn 0 AND address-taken (`GlobalAddr(Func(2))`) -> NOT single-caller!
        let f1 = make_chain_leaf(1, 90);
        let f2 = make_chain_leaf(2, 90);

        let mut f0 = SsaFn::new(0, "_main".into());
        let b0 = f0.new_block();
        let p0 = f0.new_val(Ty::I64);
        let r1 = f0.new_val(Ty::I64);
        let r2 = f0.new_val(Ty::I64);
        let fp2 = f0.new_val(Ty::Ptr);
        let sum = f0.new_val(Ty::I64);
        f0.params.push((AbiReg::Gpr(0), Ty::I64, p0));
        f0.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p0, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::GlobalAddr { dst: fp2, kind: GlobalKind::Func(2) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::I64, p0)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r1)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::I64, p0)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r2)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: r1, rhs: r2 },
        ];
        f0.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);

        let mut fns = vec![Some(f0), Some(f1), Some(f2)];
        let inlined = run(&mut fns, &m, &OptConfig::for_mode(2));
        assert_eq!(inlined, 1, "only non-addr-taken single-caller fn 1 should inline");
        fns[0].as_ref().unwrap().verify().expect("SSA verify");
        // Verify call to fn 2 remains, call to fn 1 is gone.
        let remaining: Vec<u32> = fns[0]
            .as_ref()
            .unwrap()
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter_map(|i| match i {
                Inst::Call(ci) => match ci.target {
                    CallTarget::Direct(c) => Some(c),
                    _ => None,
                },
                _ => None,
            })
            .collect();
        assert_eq!(remaining, vec![2]);
    }

    #[test]
    fn mutual_and_self_recursion_terminate_cleanly() {
        let m = empty_mod(3, 0);
        // fn 0 -> fn 1 -> fn 2 -> fn 1 (mutual SCC {1, 2}) and fn 0 -> fn 0 (self-recursion).
        let make_rec = |fid: u32, target: u32| {
            let mut f = SsaFn::new(fid, format!("_rec_{fid}"));
            let bb = f.new_block();
            let p = f.new_val(Ty::I64);
            let r = f.new_val(Ty::I64);
            f.params.push((AbiReg::Gpr(0), Ty::I64, p));
            f.blocks[bb.index()].insts = vec![
                Inst::Param { dst: p, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(target),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, p)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, r)],
                    lpad: None,
                    lpad_catch: false,
                })),
            ];
            f.blocks[bb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r)]);
            f
        };
        let mut f0 = make_rec(0, 0);
        let r_m = f0.new_val(Ty::I64);
        let p0 = f0.params[0].2;
        f0.blocks[0].insts.push(Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(1),
            args: vec![(AbiReg::Gpr(0), Ty::I64, p0)],
            rets: vec![(AbiReg::Gpr(0), Ty::I64, r_m)],
            lpad: None,
            lpad_catch: false,
        })));
        let f1 = make_rec(1, 2);
        let f2 = make_rec(2, 1);

        let mut fns = vec![Some(f0), Some(f1), Some(f2)];
        let _ = run(&mut fns, &m, &OptConfig::for_mode(3));
        for f in fns.iter().flatten() {
            f.verify().expect("SSA verify on recursive graph");
        }
    }

    #[test]
    fn inline_propagates_catch_unwind_lpad_to_inlined_inner_calls() {
        let m = empty_mod(2, 0);
        // fn 1: wrapper calling ext import 0 (no lpad of its own)
        let mut f1 = SsaFn::new(1, "_throwing_helper".into());
        let b1 = f1.new_block();
        let p1 = f1.new_val(Ty::I64);
        let r1 = f1.new_val(Ty::I64);
        f1.params.push((AbiReg::Gpr(0), Ty::I64, p1));
        f1.blocks[b1.index()].insts = vec![
            Inst::Param { dst: p1, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(0),
                args: vec![(AbiReg::Gpr(0), Ty::I64, p1)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r1)],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f1.blocks[b1.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r1)]);

        // fn 0: calls fn 1 with `lpad = Some(b_catch), lpad_catch = true` and a Phi in `b_catch`
        let mut f0 = SsaFn::new(0, "_catcher".into());
        let b_ent = f0.new_block();
        let b_catch = f0.new_block();
        let p0 = f0.new_val(Ty::I64);
        let r0 = f0.new_val(Ty::I64);
        let caught = f0.new_val(Ty::I64);
        f0.params.push((AbiReg::Gpr(0), Ty::I64, p0));
        f0.blocks[b_ent.index()].insts = vec![
            Inst::Param { dst: p0, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::I64, p0)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r0)],
                lpad: Some(b_catch),
                lpad_catch: true,
            })),
        ];
        f0.blocks[b_ent.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r0)]);
        f0.blocks[b_catch.index()].phis = vec![Phi { dst: caught, ty: Ty::I64, args: vec![(b_ent, p0)] }];
        f0.blocks[b_catch.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, caught)]);

        let mut fns = vec![Some(f0), Some(f1)];
        let inlined = run(&mut fns, &m, &OptConfig::for_mode(2));
        assert_eq!(inlined, 1);
        let f0_after = fns[0].as_ref().unwrap();
        f0_after.verify().expect("SSA verify after lpad inlining");
        let (call_blk_idx, ext_call) = f0_after
            .blocks
            .iter()
            .enumerate()
            .find_map(|(bi, b)| {
                b.insts.iter().find_map(|i| match i {
                    Inst::Call(ci) if matches!(ci.target, CallTarget::Ext(0)) => Some((bi, ci)),
                    _ => None,
                })
            })
            .expect("inlined ext call present");
        assert_eq!(ext_call.lpad, Some(b_catch), "caller lpad must propagate to inlined inner call");
        assert!(ext_call.lpad_catch, "lpad_catch flag must propagate");
        assert_eq!(
            f0_after.blocks[b_catch.index()].phis[0].args,
            vec![(BlockId(call_blk_idx as u32), p0)],
            "lpad Phi predecessor must move from split caller block to cloned invoking block"
        );
    }

    #[test]
    fn non_monotonic_func_first_op_and_stubbed_funcs_never_panic() {
        use concorde_codegen::builder::FuncBuilder;
        use concorde_codegen::opcodes::{OP_RET, TY_I8};

        let ctx = concorde_gpu::MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, concorde_codegen::ir::Caps { ops: 32, funcs: 4, blocks: 8 })
            .expect("ModuleBuf");
        let f0 = m.declare_func();
        let f1 = m.declare_func();
        let f2 = m.declare_func();
        let f3 = m.declare_func();
        // Deliberately emit functions OUT OF `FuncId` order (f3 first, then f1, then f0, leaving f2 stubbed at 0)!
        {
            let mut fb = FuncBuilder::new(&mut m, f3, 0);
            fb.op(OP_RET, TY_I8, 0, 0, 0, 0);
            fb.finish();
        }
        {
            let mut fb = FuncBuilder::new(&mut m, f1, 0);
            fb.op(OP_CALL, TY_I8, 0, 0, f3.0, 0);
            fb.op(OP_RET, TY_I8, 0, 0, 0, 0);
            fb.finish();
        }
        {
            let mut fb = FuncBuilder::new(&mut m, f0, 0);
            fb.op(OP_CALL, TY_I8, 0, 0, f1.0, 0);
            fb.op(OP_RET, TY_I8, 0, 0, 0, 0);
            fb.finish();
        }
        let _ = f2;
        m.names = vec!["_f0".into(), "_f1".into(), "_f2_stub".into(), "_f3".into()];
        m.entry_func = 0;

        // Leave all 4 as `None` (unlifted fallback) so BOTH `inline::run` and `layout::compute_func_order` scan `m.ops`!
        let mut fns: Vec<Option<SsaFn>> = vec![None, None, None, None];
        assert_eq!(run(&mut fns, &m, &OptConfig::for_mode(3)), 0);
        let order = crate::layout::compute_func_order(&fns, &m);
        assert_eq!(order, vec![0, 1, 3, 2], "BOLT layout must follow out-of-order m.ops call chain 0 -> 1 -> 3");
    }

    #[test]
    fn cold_panic_blocks_discounted_from_callee_cost_unlocking_slice_index_inlining() {
        // Callee `f1` mimics `slice[i]`: tiny 3-insn hot path + huge 90-insn cold panic block calling `f2` (`panic_bounds_check`).
        // Caller `f0` calls `f1` twice (so NOT single-caller!); cold-block discounting MUST inline BOTH calls at `-O2`!
        let mut m = empty_mod(3, 0);
        m.names = vec!["main".into(), "slice_get".into(), "_ZN4core9panicking18panic_bounds_checkE".into()];

        let mut f2 = SsaFn::new(2, "_ZN4core9panicking18panic_bounds_checkE".into());
        let p_b0 = f2.new_block();
        f2.blocks[p_b0.index()].term = Terminator::Trap;

        let mut f1 = SsaFn::new(1, "slice_get".into());
        let c_b0 = f1.new_block();
        let c_ok = f1.new_block();
        let c_oob = f1.new_block();
        let ptr = f1.new_val(Ty::Ptr);
        let len = f1.new_val(Ty::I64);
        let idx = f1.new_val(Ty::I64);
        let elem = f1.new_val(Ty::I64);
        f1.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, ptr),
            (AbiReg::Gpr(1), Ty::I64, len),
            (AbiReg::Gpr(2), Ty::I64, idx),
        ];
        f1.blocks[c_b0.index()].insts = vec![
            Inst::Param { dst: ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: idx, ty: Ty::I64, reg: AbiReg::Gpr(2) },
        ];
        f1.blocks[c_b0.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: crate::ir::ICmpOp::ULt,
            lhs: idx,
            rhs: len,
            then_bb: c_ok,
            else_bb: c_oob,
        };
        f1.blocks[c_ok.index()].insts = vec![Inst::LoadIdx { dst: elem, ty: Ty::I64, base: ptr, idx, scale: 3 }];
        f1.blocks[c_ok.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, elem)]);
        // Stuff 90 setup instructions into cold panic block `c_oob`!
        let mut prev = idx;
        for k in 0..90u64 {
            let t = f1.new_val(Ty::I64);
            f1.blocks[c_oob.index()].insts.push(Inst::IntBinImm {
                dst: t,
                ty: Ty::I64,
                op: crate::ir::IntBinOp::Add,
                lhs: prev,
                imm: k + 1,
            });
            prev = t;
        }
        f1.blocks[c_oob.index()].insts.push(Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(2),
            args: vec![(AbiReg::Gpr(0), Ty::I64, prev)],
            rets: vec![],
            lpad: None,
            lpad_catch: false,
        })));
        f1.blocks[c_oob.index()].term = Terminator::Trap;

        let mut f0 = SsaFn::new(0, "main".into());
        let m_b0 = f0.new_block();
        let mp = f0.new_val(Ty::Ptr);
        let ml = f0.new_val(Ty::I64);
        let mi = f0.new_val(Ty::I64);
        let r1 = f0.new_val(Ty::I64);
        let r2 = f0.new_val(Ty::I64);
        let sum = f0.new_val(Ty::I64);
        f0.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, mp),
            (AbiReg::Gpr(1), Ty::I64, ml),
            (AbiReg::Gpr(2), Ty::I64, mi),
        ];
        f0.blocks[m_b0.index()].insts = vec![
            Inst::Param { dst: mp, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: ml, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: mi, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![
                    (AbiReg::Gpr(0), Ty::Ptr, mp),
                    (AbiReg::Gpr(1), Ty::I64, ml),
                    (AbiReg::Gpr(2), Ty::I64, mi),
                ],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r1)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![
                    (AbiReg::Gpr(0), Ty::Ptr, mp),
                    (AbiReg::Gpr(1), Ty::I64, ml),
                    (AbiReg::Gpr(2), Ty::I64, mi),
                ],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r2)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBin { dst: sum, ty: Ty::I64, op: crate::ir::IntBinOp::Add, lhs: r1, rhs: r2 },
        ];
        f0.blocks[m_b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);

        let mut fns = vec![Some(f0), Some(f1), Some(f2)];
        mark_cold_fns(&mut fns, &m);
        assert!(fns[2].as_ref().unwrap().is_cold);
        let cold_snap = [false, false, true];
        let sum1 = summarize_callee(fns[1].as_ref().unwrap(), 0, &cold_snap, &m.imports);
        assert!(sum1.is_leaf, "cold panic call must NOT disqualify hot-path leaf status");
        assert!(sum1.eff_cost <= 10, "90-insn cold panic block must be discounted, got eff_cost={}", sum1.eff_cost);

        let inl = run(&mut fns, &m, &OptConfig::for_mode(2));
        assert_eq!(inl, 2, "both slice_get calls must inline at -O2 once cold panic path is discounted!");
        fns[0].as_ref().unwrap().verify().expect("valid SSA after cold-discounted inline");
    }

    #[test]
    fn tiny_leaf_helper_inlines_past_max_caller_insts_and_inline_depth() {
        // Build:
        //   fn 0 (big_caller): > max_caller_insts (at -O1 max_caller_insts=700; 760 insts) calling:
        //     - fn 1 (tiny_leaf, eff_cost=1: `f64::to_bits`-like Bitcast) -> MUST inline via tiny-leaf bypass!
        //     - fn 2 (medium_leaf, eff_cost=12) -> MUST NOT inline (caller past max_caller_insts)!
        //   fn 3 (deep_caller): calls fn 4 (mid_wrapper, non-const arg -> child_depth=3) which calls fn 1 (tiny_leaf)
        //     -> fn 1 MUST still inline at child_depth=3 (< TINY_LEAF_MAX_DEPTH=12)!
        let mut m = empty_mod(5, 0);
        m.names = vec![
            "big_caller".into(),
            "tiny_leaf".into(),
            "medium_leaf".into(),
            "deep_caller".into(),
            "mid_wrapper".into(),
        ];

        // fn 1: tiny_leaf(x: F64) -> I64 { Bitcast(x) }
        let mut f1 = SsaFn::new(1, "tiny_leaf".into());
        let b = f1.new_block();
        let x = f1.new_val(Ty::F64);
        let r = f1.new_val(Ty::I64);
        f1.params = vec![(AbiReg::Fpr(0), Ty::F64, x)];
        f1.blocks[b.index()].insts = vec![
            Inst::Param { dst: x, ty: Ty::F64, reg: AbiReg::Fpr(0) },
            Inst::Bitcast { dst: r, dst_ty: Ty::I64, src: x },
        ];
        f1.blocks[b.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r)]);

        // fn 2: medium_leaf(a: I64) -> I64 (12 ALU ops -> eff_cost = 12 > TINY_LEAF_MAX_COST)
        let mut f2 = SsaFn::new(2, "medium_leaf".into());
        let b = f2.new_block();
        let a = f2.new_val(Ty::I64);
        f2.params = vec![(AbiReg::Gpr(0), Ty::I64, a)];
        f2.blocks[b.index()].insts.push(Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(0) });
        let mut cur = a;
        for k in 1..=12u64 {
            let t = f2.new_val(Ty::I64);
            f2.blocks[b.index()].insts.push(Inst::IntBinImm {
                dst: t,
                ty: Ty::I64,
                op: crate::ir::IntBinOp::Xor,
                lhs: cur,
                imm: k,
            });
            cur = t;
        }
        f2.blocks[b.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, cur)]);

        // fn 0: big_caller(x: F64, a: I64) -> I64 with 2500 insts (> -O2 max_caller_insts = 2400)
        let mut f0 = SsaFn::new(0, "big_caller".into());
        let b = f0.new_block();
        let fx = f0.new_val(Ty::F64);
        let fa = f0.new_val(Ty::I64);
        f0.params = vec![(AbiReg::Fpr(0), Ty::F64, fx), (AbiReg::Gpr(0), Ty::I64, fa)];
        f0.blocks[b.index()].insts.push(Inst::Param { dst: fx, ty: Ty::F64, reg: AbiReg::Fpr(0) });
        f0.blocks[b.index()].insts.push(Inst::Param { dst: fa, ty: Ty::I64, reg: AbiReg::Gpr(0) });
        let mut acc = fa;
        for k in 1..=2500u64 {
            let t = f0.new_val(Ty::I64);
            f0.blocks[b.index()].insts.push(Inst::IntBinImm {
                dst: t,
                ty: Ty::I64,
                op: crate::ir::IntBinOp::Add,
                lhs: acc,
                imm: k & 15,
            });
            acc = t;
        }
        let r_tiny = f0.new_val(Ty::I64);
        let r_med = f0.new_val(Ty::I64);
        let out = f0.new_val(Ty::I64);
        f0.blocks[b.index()].insts.push(Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(1),
            args: vec![(AbiReg::Fpr(0), Ty::F64, fx)],
            rets: vec![(AbiReg::Gpr(0), Ty::I64, r_tiny)],
            lpad: None,
            lpad_catch: false,
        })));
        f0.blocks[b.index()].insts.push(Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(2),
            args: vec![(AbiReg::Gpr(0), Ty::I64, acc)],
            rets: vec![(AbiReg::Gpr(0), Ty::I64, r_med)],
            lpad: None,
            lpad_catch: false,
        })));
        f0.blocks[b.index()].insts.push(Inst::IntBin {
            dst: out,
            ty: Ty::I64,
            op: crate::ir::IntBinOp::Add,
            lhs: r_tiny,
            rhs: r_med,
        });
        f0.blocks[b.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);

        // fn 4: mid_wrapper(x: F64) -> I64 calls fn 1 (tiny_leaf)
        let mut f4 = SsaFn::new(4, "mid_wrapper".into());
        let b = f4.new_block();
        let wx = f4.new_val(Ty::F64);
        let wr = f4.new_val(Ty::I64);
        let w2 = f4.new_val(Ty::I64);
        f4.params = vec![(AbiReg::Fpr(0), Ty::F64, wx)];
        f4.blocks[b.index()].insts = vec![
            Inst::Param { dst: wx, ty: Ty::F64, reg: AbiReg::Fpr(0) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Fpr(0), Ty::F64, wx)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, wr)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBinImm { dst: w2, ty: Ty::I64, op: crate::ir::IntBinOp::Xor, lhs: wr, imm: 1 },
        ];
        f4.blocks[b.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, w2)]);

        // fn 3: deep_caller(x: F64) -> I64 calls fn 4 with non-const arg
        let mut f3 = SsaFn::new(3, "deep_caller".into());
        let b = f3.new_block();
        let dx = f3.new_val(Ty::F64);
        let dr = f3.new_val(Ty::I64);
        f3.params = vec![(AbiReg::Fpr(0), Ty::F64, dx)];
        f3.blocks[b.index()].insts = vec![
            Inst::Param { dst: dx, ty: Ty::F64, reg: AbiReg::Fpr(0) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(4),
                args: vec![(AbiReg::Fpr(0), Ty::F64, dx)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, dr)],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f3.blocks[b.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, dr)]);

        let mut fns = vec![Some(f0), Some(f1), Some(f2), Some(f3), Some(f4)];
        let _inl = run(&mut fns, &m, &OptConfig::for_mode(2));

        let big = fns[0].as_ref().unwrap();
        big.verify().expect("valid SSA for big_caller");
        let calls_tiny = big.blocks.iter().flat_map(|b| b.insts.iter()).any(|i| {
            matches!(i, Inst::Call(ci) if ci.target == CallTarget::Direct(1))
        });
        let calls_med = big.blocks.iter().flat_map(|b| b.insts.iter()).any(|i| {
            matches!(i, Inst::Call(ci) if ci.target == CallTarget::Direct(2))
        });
        assert!(!calls_tiny, "tiny leaf helper MUST inline even past max_caller_insts!");
        assert!(calls_med, "non-tiny callee MUST stay outlined past max_caller_insts");

        let deep = fns[3].as_ref().unwrap();
        deep.verify().expect("valid SSA for deep_caller");
        let deep_has_any_call = deep
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .any(|i| matches!(i, Inst::Call(_)));
        assert!(!deep_has_any_call, "tiny leaf inside mid_wrapper must also inline cleanly");
    }

    #[test]
    fn loop_bearing_callee_is_not_inlined_into_non_loop_multi_call_caller() {
        // Models `compute_bench::main()` (`loop_depth == 0`, calling a loop-bearing single-caller kernel +
        // `black_box`): the loop-bearing kernel MUST NOT inline into `main()`, whereas a single-call wrapper
        // (`caller_hot_calls == 1`) calling its own loop-bearing kernel CAN still inline it!
        let mut m = empty_mod(5, 0);
        m.names = vec!["main".into(), "loop_kernel_a".into(), "black_box".into(), "single_wrap".into(), "loop_kernel_b".into()];

        let make_loop_kernel = |fid: u32, name: &str| {
            let mut f = SsaFn::new(fid, name.into());
            let b0 = f.new_block();
            let bh = f.new_block();
            let bb = f.new_block();
            let be = f.new_block();
            let n = f.new_val(Ty::I64);
            let z = f.new_val(Ty::I64);
            let iv = f.new_val(Ty::I64);
            let acc = f.new_val(Ty::I64);
            let acc_n = f.new_val(Ty::I64);
            let iv_n = f.new_val(Ty::I64);
            f.params = vec![(AbiReg::Gpr(0), Ty::I64, n)];
            f.blocks[b0.index()].insts = vec![
                Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Const { dst: z, ty: Ty::I64, val: 0 },
            ];
            f.blocks[b0.index()].term = Terminator::Jump(bh);
            f.blocks[bh.index()].phis = vec![
                crate::ir::Phi { dst: iv, ty: Ty::I64, args: vec![(b0, z), (bb, iv_n)] },
                crate::ir::Phi { dst: acc, ty: Ty::I64, args: vec![(b0, z), (bb, acc_n)] },
            ];
            f.blocks[bh.index()].term = Terminator::BrICmp {
                ty: Ty::I64,
                op: crate::ir::ICmpOp::ULt,
                lhs: iv,
                rhs: n,
                then_bb: bb,
                else_bb: be,
            };
            f.blocks[bb.index()].insts = vec![
                Inst::IntBin { dst: acc_n, ty: Ty::I64, op: crate::ir::IntBinOp::Xor, lhs: acc, rhs: iv },
                Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: crate::ir::IntBinOp::Add, lhs: iv, imm: 1 },
            ];
            f.blocks[bb.index()].term = Terminator::Jump(bh);
            f.blocks[be.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);
            f
        };

        let f1 = make_loop_kernel(1, "loop_kernel_a");
        let f4 = make_loop_kernel(4, "loop_kernel_b");

        // fn 2: opaque external-like black_box (not lifted -> `None`)
        // fn 0: main() calls loop_kernel_a (fn 1) and black_box (fn 2) at loop_depth == 0!
        let mut f0 = SsaFn::new(0, "main".into());
        let b0 = f0.new_block();
        let n = f0.new_val(Ty::I64);
        let r1 = f0.new_val(Ty::I64);
        let r2 = f0.new_val(Ty::I64);
        f0.params = vec![(AbiReg::Gpr(0), Ty::I64, n)];
        f0.blocks[b0.index()].insts = vec![
            Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::I64, n)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r1)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::I64, r1)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r2)],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f0.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r2)]);

        // fn 3: single_wrap(n) calls ONLY loop_kernel_b (caller_hot_calls == 1 -> allowed to inline!)
        let mut f3 = SsaFn::new(3, "single_wrap".into());
        let b3 = f3.new_block();
        let wn = f3.new_val(Ty::I64);
        let wr = f3.new_val(Ty::I64);
        f3.params = vec![(AbiReg::Gpr(0), Ty::I64, wn)];
        f3.blocks[b3.index()].insts = vec![
            Inst::Param { dst: wn, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(4),
                args: vec![(AbiReg::Gpr(0), Ty::I64, wn)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, wr)],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f3.blocks[b3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, wr)]);

        let mut fns = vec![Some(f0), Some(f1), None, Some(f3), Some(f4)];
        let _inl = run(&mut fns, &m, &OptConfig::for_mode(3));

        let main_fn = fns[0].as_ref().unwrap();
        main_fn.verify().expect("valid SSA for main");
        let main_still_calls_kernel = main_fn
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .any(|i| matches!(i, Inst::Call(ci) if ci.target == CallTarget::Direct(1)));
        assert!(
            main_still_calls_kernel,
            "loop-bearing kernel must NOT inline into non-loop multi-call main()!"
        );

        let wrap_fn = fns[3].as_ref().unwrap();
        wrap_fn.verify().expect("valid SSA for single_wrap");
        let wrap_still_calls_kernel = wrap_fn
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .any(|i| matches!(i, Inst::Call(ci) if ci.target == CallTarget::Direct(4)));
        assert!(
            !wrap_still_calls_kernel,
            "single-call wrapper (caller_hot_calls == 1) may still inline its loop-bearing kernel"
        );
    }

    /// Wave 66 Lane 1 (`#1878`): a loop-bearing callee (`clamp_select_loop`) MUST NOT inline into an outer caller
    /// loop that ALREADY calls a sibling function (like `black_box`), keeping the inner kernel's NEON `Q` regs 100%
    /// spill-free while still allowing a single-call outer loop to inline cleanly.
    #[test]
    fn loop_callee_stays_outlined_when_caller_loop_has_sibling_call() {
        let m = empty_mod(4, 0);
        // Helper to build a tiny loop-bearing callee (`fn loop_k(n) -> n`).
        let mk_loop_callee = |fid: u32, name: &str| {
            let mut f = SsaFn::new(fid, name.into());
            let b0 = f.new_block();
            let b1 = f.new_block();
            let b2 = f.new_block();
            let n = f.new_val(Ty::I64);
            let z = f.new_val(Ty::I64);
            let i = f.new_val(Ty::I64);
            let i1 = f.new_val(Ty::I64);
            f.params = vec![(AbiReg::Gpr(0), Ty::I64, n)];
            f.blocks[b0.index()].insts = vec![
                Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Const { dst: z, ty: Ty::I64, val: 0 },
            ];
            f.blocks[b0.index()].term = Terminator::Jump(b1);
            f.blocks[b1.index()].phis = vec![Phi { dst: i, ty: Ty::I64, args: vec![(b0, z), (b1, i1)] }];
            f.blocks[b1.index()].insts = vec![Inst::IntBinImm {
                dst: i1,
                ty: Ty::I64,
                op: crate::ir::IntBinOp::Add,
                lhs: i,
                imm: 1,
            }];
            f.blocks[b1.index()].term = Terminator::BrICmp {
                ty: Ty::I64,
                op: crate::ir::ICmpOp::ULt,
                lhs: i1,
                rhs: n,
                then_bb: b1,
                else_bb: b2,
            };
            f.blocks[b2.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, i1)]);
            f
        };

        let f1 = mk_loop_callee(1, "clamp_select_loop");
        let f3 = mk_loop_callee(3, "solo_loop_callee");

        // fn 0: outer loop calling BOTH unlifted sibling `fn 2` (`black_box`) AND loop callee `fn 1`.
        let mut f0 = SsaFn::new(0, "bench_main".into());
        let b0 = f0.new_block();
        let b1 = f0.new_block();
        let b2 = f0.new_block();
        let n = f0.new_val(Ty::I64);
        let z = f0.new_val(Ty::I64);
        let i = f0.new_val(Ty::I64);
        let r1 = f0.new_val(Ty::I64);
        let r2 = f0.new_val(Ty::I64);
        let i1 = f0.new_val(Ty::I64);
        f0.params = vec![(AbiReg::Gpr(0), Ty::I64, n)];
        f0.blocks[b0.index()].insts = vec![
            Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: z, ty: Ty::I64, val: 0 },
        ];
        f0.blocks[b0.index()].term = Terminator::Jump(b1);
        f0.blocks[b1.index()].phis = vec![Phi { dst: i, ty: Ty::I64, args: vec![(b0, z), (b1, i1)] }];
        f0.blocks[b1.index()].insts = vec![
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::I64, n)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r1)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::I64, r1)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r2)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBinImm { dst: i1, ty: Ty::I64, op: crate::ir::IntBinOp::Add, lhs: i, imm: 1 },
        ];
        f0.blocks[b1.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: crate::ir::ICmpOp::ULt,
            lhs: i1,
            rhs: n,
            then_bb: b1,
            else_bb: b2,
        };
        f0.blocks[b2.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r2)]);

        let mut fns = vec![Some(f0), Some(f1), None, Some(f3)];
        let inl = run(&mut fns, &m, &OptConfig::for_mode(3));
        assert_eq!(inl, 0, "loop callee must NOT inline into caller loop that shares a sibling call (black_box)");
        let still_calls_1 = fns[0]
            .as_ref()
            .unwrap()
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .any(|i| matches!(i, Inst::Call(ci) if ci.target == CallTarget::Direct(1)));
        assert!(still_calls_1);
    }

    #[test]
    fn o3_inliner_curbs_high_fanout_depth0_bloat_while_inlining_hot_loop_and_const_arg() {
        // Callee `fn 0`: medium 40-inst pure leaf (above high-fanout depth-0 cap `22 + 10 = 32`,
        // well below `-O3` hot-loop cap `170 + 20 = 190` and const-arg cap `44 + 20 + 40 = 104`).
        // Callers `1..=8`: depth-0 non-const callers (high fanout `call_cnt = 10 >= 8` -> stays outlined!).
        // Caller `9`: `loop_depth >= 1` hot-loop caller -> MUST inline!
        // Caller `10`: depth-0 caller passing a constant argument -> MUST inline!
        let m = empty_mod(11, 0);

        let mut f0 = SsaFn::new(0, "med_leaf".into());
        let b0 = f0.new_block();
        let x = f0.new_val(Ty::I64);
        f0.params = vec![(AbiReg::Gpr(0), Ty::I64, x)];
        f0.blocks[b0.index()].insts.push(Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) });
        let mut cur = x;
        for step in 0..40u64 {
            let nxt = f0.new_val(Ty::I64);
            f0.blocks[b0.index()].insts.push(Inst::IntBinImm {
                dst: nxt,
                ty: Ty::I64,
                op: if step % 2 == 0 { crate::ir::IntBinOp::Xor } else { crate::ir::IntBinOp::Add },
                lhs: cur,
                imm: step * 7 + 3,
            });
            cur = nxt;
        }
        f0.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, cur)]);

        let mut fns: Vec<Option<SsaFn>> = vec![Some(f0)];
        for fid in 1..=8u32 {
            let mut fc = SsaFn::new(fid, format!("cold_d0_{fid}"));
            let bb = fc.new_block();
            let px = fc.new_val(Ty::I64);
            let r = fc.new_val(Ty::I64);
            let r2 = fc.new_val(Ty::I64);
            fc.params = vec![(AbiReg::Gpr(0), Ty::I64, px)];
            fc.blocks[bb.index()].insts = vec![
                Inst::Param { dst: px, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(0),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, px)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, r)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::IntBinImm { dst: r2, ty: Ty::I64, op: crate::ir::IntBinOp::Add, lhs: r, imm: fid as u64 },
            ];
            fc.blocks[bb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r2)]);
            fns.push(Some(fc));
        }

        // fn 9: hot loop calling fn 0 at `loop_depth = 1`.
        let mut f9 = SsaFn::new(9, "hot_loop_caller".into());
        let b_e = f9.new_block();
        let b_h = f9.new_block();
        let b_x = f9.new_block();
        let n = f9.new_val(Ty::I64);
        let z = f9.new_val(Ty::I64);
        let iv = f9.new_val(Ty::I64);
        let acc = f9.new_val(Ty::I64);
        let r = f9.new_val(Ty::I64);
        let iv1 = f9.new_val(Ty::I64);
        f9.params = vec![(AbiReg::Gpr(0), Ty::I64, n)];
        f9.blocks[b_e.index()].insts = vec![
            Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: z, ty: Ty::I64, val: 0 },
        ];
        f9.blocks[b_e.index()].term = Terminator::Jump(b_h);
        f9.blocks[b_h.index()].phis = vec![
            Phi { dst: iv, ty: Ty::I64, args: vec![(b_e, z), (b_h, iv1)] },
            Phi { dst: acc, ty: Ty::I64, args: vec![(b_e, z), (b_h, r)] },
        ];
        f9.blocks[b_h.index()].insts = vec![
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0),
                args: vec![(AbiReg::Gpr(0), Ty::I64, acc)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBinImm { dst: iv1, ty: Ty::I64, op: crate::ir::IntBinOp::Add, lhs: iv, imm: 1 },
        ];
        f9.blocks[b_h.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: crate::ir::ICmpOp::ULt,
            lhs: iv1,
            rhs: n,
            then_bb: b_h,
            else_bb: b_x,
        };
        f9.blocks[b_x.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r)]);
        fns.push(Some(f9));

        // fn 10: depth-0 caller passing a constant argument to fn 0.
        let mut f10 = SsaFn::new(10, "const_arg_caller".into());
        let b10 = f10.new_block();
        let c42 = f10.new_val(Ty::I64);
        let r10 = f10.new_val(Ty::I64);
        f10.blocks[b10.index()].insts = vec![
            Inst::Const { dst: c42, ty: Ty::I64, val: 42 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0),
                args: vec![(AbiReg::Gpr(0), Ty::I64, c42)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r10)],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f10.blocks[b10.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r10)]);
        fns.push(Some(f10));

        let _inl = run(&mut fns, &m, &OptConfig::for_mode(3));

        let calls_f0 = |f: &SsaFn| {
            f.blocks
                .iter()
                .flat_map(|b| b.insts.iter())
                .any(|i| matches!(i, Inst::Call(ci) if ci.target == CallTarget::Direct(0)))
        };
        for fid in 1..=8usize {
            let f = fns[fid].as_ref().unwrap();
            f.verify().expect("valid SSA");
            assert!(
                calls_f0(f),
                "high-fanout depth-0 non-const caller {fid} must keep 40-inst med_leaf outlined to prevent L1i bloat"
            );
        }
        assert!(!calls_f0(fns[9].as_ref().unwrap()), "hot-loop caller MUST still inline med_leaf at -O3!");
        assert!(!calls_f0(fns[10].as_ref().unwrap()), "const-arg caller MUST still inline med_leaf at -O3!");
    }

    #[test]
    fn arena_grow_and_lock_contended_slow_paths_marked_cold_unlock_hot_inlining() {
        // Models `TypedArena::alloc` (fast bump path + cold `grow` call) and `Sharded::lock_shard_by_index`
        // (fast path + cold `lock_contended` call): cold slow-path calls are discounted to 1 point and keep
        // `is_leaf == true`, unlocking hot inlining into callers while keeping the slow-path block `is_cold = true`!
        let mut m = empty_mod(5, 0);
        m.names = vec![
            "_ZN12rustc_middle2ty15intern_predicateE".into(),
            "_ZN11rustc_arena10TypedArena5allocE".into(),
            "_ZN11rustc_arena10TypedArena4grow17h1234567890abcdefE".into(),
            "_ZN13rustc_data_st7Sharded20lock_shard_by_indexE".into(),
            "_ZN13rustc_data_st5Mutex14lock_contendedE".into(),
        ];

        // fn 2: `TypedArena::grow` (returns, not diverging — recognized by cold symbol name!).
        let mut f_grow = SsaFn::new(2, m.names[2].to_string());
        let bg = f_grow.new_block();
        let gp = f_grow.new_val(Ty::I64);
        f_grow.params = vec![(AbiReg::Gpr(0), Ty::I64, gp)];
        f_grow.blocks[bg.index()].insts = vec![Inst::Param { dst: gp, ty: Ty::I64, reg: AbiReg::Gpr(0) }];
        f_grow.blocks[bg.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, gp)]);

        // fn 4: `Mutex::lock_contended` (returns, recognized by cold symbol name!).
        let mut f_cont = SsaFn::new(4, m.names[4].to_string());
        let bc = f_cont.new_block();
        let cp = f_cont.new_val(Ty::I64);
        f_cont.params = vec![(AbiReg::Gpr(0), Ty::I64, cp)];
        f_cont.blocks[bc.index()].insts = vec![Inst::Param { dst: cp, ty: Ty::I64, reg: AbiReg::Gpr(0) }];
        f_cont.blocks[bc.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, cp)]);

        // fn 1: `TypedArena::alloc` — 4-inst fast bump path + bulky 30-inst slow path calling `grow`!
        let make_fast_slow = |fid: u32, name: &str, slow_callee: u32| {
            let mut f = SsaFn::new(fid, name.into());
            let b_fast = f.new_block();
            let b_slow = f.new_block();
            let b_ret = f.new_block();
            let x = f.new_val(Ty::I64);
            let bumped = f.new_val(Ty::I64);
            let slow_r = f.new_val(Ty::I64);
            let out = f.new_val(Ty::I64);
            f.params = vec![(AbiReg::Gpr(0), Ty::I64, x)];
            f.blocks[b_fast.index()].insts = vec![
                Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::IntBinImm { dst: bumped, ty: Ty::I64, op: crate::ir::IntBinOp::Add, lhs: x, imm: 8 },
            ];
            f.blocks[b_fast.index()].term = Terminator::BrICmpImm {
                ty: Ty::I64,
                op: crate::ir::ICmpOp::Eq,
                lhs: x,
                imm: 0,
                then_bb: b_slow,
                else_bb: b_ret,
            };
            let mut cur = x;
            for step in 0..30u64 {
                let nxt = f.new_val(Ty::I64);
                f.blocks[b_slow.index()].insts.push(Inst::IntBinImm {
                    dst: nxt,
                    ty: Ty::I64,
                    op: crate::ir::IntBinOp::Xor,
                    lhs: cur,
                    imm: step + 1,
                });
                cur = nxt;
            }
            f.blocks[b_slow.index()].insts.push(Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(slow_callee),
                args: vec![(AbiReg::Gpr(0), Ty::I64, cur)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, slow_r)],
                lpad: None,
                lpad_catch: false,
            })));
            f.blocks[b_slow.index()].term = Terminator::Jump(b_ret);
            f.blocks[b_ret.index()].phis = vec![Phi { dst: out, ty: Ty::I64, args: vec![(b_fast, bumped), (b_slow, slow_r)] }];
            f.blocks[b_ret.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);
            f
        };

        let f_alloc = make_fast_slow(1, &m.names[1], 2);
        let f_lock = make_fast_slow(3, &m.names[3], 4);

        // fn 0: `intern_predicate` calling both `f_lock` and `f_alloc`.
        let mut f_intern = SsaFn::new(0, m.names[0].to_string());
        let b0 = f_intern.new_block();
        let px = f_intern.new_val(Ty::I64);
        let r1 = f_intern.new_val(Ty::I64);
        let r2 = f_intern.new_val(Ty::I64);
        f_intern.params = vec![(AbiReg::Gpr(0), Ty::I64, px)];
        f_intern.blocks[b0.index()].insts = vec![
            Inst::Param { dst: px, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(3),
                args: vec![(AbiReg::Gpr(0), Ty::I64, px)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r1)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::I64, r1)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r2)],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f_intern.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r2)]);

        let mut fns = vec![Some(f_intern), Some(f_alloc), Some(f_grow), Some(f_lock), Some(f_cont)];
        mark_cold_fns(&mut fns, &m);
        assert!(fns[2].as_ref().unwrap().is_cold, "TypedArena::grow must be cold");
        assert!(fns[4].as_ref().unwrap().is_cold, "Mutex::lock_contended must be cold");
        assert!(fns[1].as_ref().unwrap().blocks[1].is_cold, "slow grow block inside alloc must be marked is_cold");
        assert!(fns[3].as_ref().unwrap().blocks[1].is_cold, "slow lock_contended block must be marked is_cold");

        let cold_flags: Vec<bool> = fns.iter().map(|o| o.as_ref().is_some_and(|f| f.is_cold)).collect();
        let sum_alloc = summarize_callee(fns[1].as_ref().unwrap(), m.fn_hint(1), &cold_flags, &m.imports);
        assert!(sum_alloc.is_leaf, "TypedArena::alloc must see is_leaf=true after discounting cold grow()");
        assert!(sum_alloc.eff_cost <= 6, "TypedArena::alloc hot eff_cost must be <= 6, got {}", sum_alloc.eff_cost);

        let inl = run(&mut fns, &m, &OptConfig::for_mode(3));
        assert_eq!(inl, 2, "both TypedArena::alloc and Sharded::lock_shard_by_index must inline into intern_predicate!");
        let intern = fns[0].as_ref().unwrap();
        intern.verify().expect("valid SSA");
        // Both inlined slow-path blocks (`grow` and `lock_contended`) must stay marked `is_cold = true` inside caller!
        let cold_slow_calls = intern
            .blocks
            .iter()
            .filter(|b| {
                b.is_cold
                    && b.insts
                        .iter()
                        .any(|i| matches!(i, Inst::Call(ci) if matches!(ci.target, CallTarget::Direct(2 | 4))))
            })
            .count();
        assert_eq!(cold_slow_calls, 2, "both inlined cold slow-path blocks must preserve is_cold=true");
    }

    #[test]
    fn fn_hints_honor_inline_never_cold_inline_and_inline_always() {
        // Verifies all 4 Rust `m.fn_hints` bits:
        // - fn 1 (`FN_HINT_INLINE_NEVER`): tiny 1-inst leaf MUST NOT inline!
        // - fn 2 (`FN_HINT_COLD`): marked `is_cold = true` & MUST NOT inline!
        // - fn 3 (`FN_HINT_INLINE_ALWAYS`): 90-inst leaf MUST inline at depth-0 multi-caller!
        // - fn 4 (`FN_HINT_INLINE`): 24-inst leaf called 8× at depth-0 non-const MUST inline (exempt from high-fanout penalty)!
        let mut m = empty_mod(13, 0);
        m.set_fn_hint(1, FN_HINT_INLINE_NEVER);
        m.set_fn_hint(2, FN_HINT_COLD);
        m.set_fn_hint(3, FN_HINT_INLINE_ALWAYS);
        m.set_fn_hint(4, FN_HINT_INLINE);

        let mk_leaf = |fid: u32, name: &str, steps: usize| {
            let mut f = SsaFn::new(fid, name.into());
            let b = f.new_block();
            let x = f.new_val(Ty::I64);
            f.params = vec![(AbiReg::Gpr(0), Ty::I64, x)];
            f.blocks[b.index()].insts.push(Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) });
            let mut cur = x;
            for s in 0..steps as u64 {
                let nxt = f.new_val(Ty::I64);
                f.blocks[b.index()].insts.push(Inst::IntBinImm {
                    dst: nxt,
                    ty: Ty::I64,
                    op: crate::ir::IntBinOp::Xor,
                    lhs: cur,
                    imm: s + 1,
                });
                cur = nxt;
            }
            f.blocks[b.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, cur)]);
            f
        };

        let f1 = mk_leaf(1, "never_tiny", 1);
        let f2 = mk_leaf(2, "cold_tiny", 1);
        let f3 = mk_leaf(3, "always_big", 90);
        let f4 = mk_leaf(4, "inline_arena_like", 24);

        // fn 0: calls fn 1 (never), fn 2 (cold), fn 3 (always), fn 4 (inline).
        let mut f0 = SsaFn::new(0, "main_caller".into());
        let b0 = f0.new_block();
        let x0 = f0.new_val(Ty::I64);
        let r1 = f0.new_val(Ty::I64);
        let r2 = f0.new_val(Ty::I64);
        let r3 = f0.new_val(Ty::I64);
        let r4 = f0.new_val(Ty::I64);
        f0.params = vec![(AbiReg::Gpr(0), Ty::I64, x0)];
        f0.blocks[b0.index()].insts = vec![
            Inst::Param { dst: x0, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::I64, x0)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r1)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::I64, r1)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r2)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(3),
                args: vec![(AbiReg::Gpr(0), Ty::I64, r2)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r3)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(4),
                args: vec![(AbiReg::Gpr(0), Ty::I64, r3)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r4)],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f0.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r4)]);

        let mut fns: Vec<Option<SsaFn>> = vec![Some(f0), Some(f1), Some(f2), Some(f3), Some(f4)];
        // Add 8 extra depth-0 non-const callers of fn 3 & fn 4 to create high fanout (`call_cnt = 9 >= 8`).
        for fid in 5..13u32 {
            let mut fc = SsaFn::new(fid, format!("fanout_{fid}"));
            let bb = fc.new_block();
            let px = fc.new_val(Ty::I64);
            let a = fc.new_val(Ty::I64);
            let b = fc.new_val(Ty::I64);
            fc.params = vec![(AbiReg::Gpr(0), Ty::I64, px)];
            fc.blocks[bb.index()].insts = vec![
                Inst::Param { dst: px, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(3),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, px)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, a)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(4),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, a)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, b)],
                    lpad: None,
                    lpad_catch: false,
                })),
            ];
            fc.blocks[bb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, b)]);
            fns.push(Some(fc));
        }

        mark_cold_fns(&mut fns, &m);
        assert!(fns[2].as_ref().unwrap().is_cold, "FN_HINT_COLD must mark fn 2 cold");
        let _inl = run(&mut fns, &m, &OptConfig::for_mode(3));

        let main = fns[0].as_ref().unwrap();
        main.verify().expect("valid SSA");
        let calls = |target: u32| {
            main.blocks
                .iter()
                .flat_map(|b| b.insts.iter())
                .any(|i| matches!(i, Inst::Call(ci) if ci.target == CallTarget::Direct(target)))
        };
        assert!(calls(1), "FN_HINT_INLINE_NEVER must NEVER inline even a 1-inst leaf!");
        assert!(calls(2), "FN_HINT_COLD must NEVER inline!");
        assert!(!calls(3), "FN_HINT_INLINE_ALWAYS (90i) MUST inline even at high-fanout depth-0!");
        assert!(!calls(4), "FN_HINT_INLINE (24i <= 28) MUST inline even at high-fanout depth-0!");
    }

    #[test]
    fn chained_lpad_inlining_preserves_ssa_with_multiple_callers_and_phis() {
        // Inlines TWO `has_lpad` callees (each with internal cleanup pad calling `__Unwind_Resume`) into the SAME
        // caller sharing one `caller_lp` that has a live `Phi` + a 3rd un-inlined call targeting `caller_lp`!
        let mut m = empty_mod(5, 0);
        m.imports = vec!["__Unwind_Resume".into()];
        m.names = vec![
            "_w71_caller".into(),
            "_w71_arena_alloc".into(),
            "_ZN11rustc_arena10TypedArena4grow17habcdE".into(),
            "_w71_drop_t".into(),
            "_w71_unlock".into(),
        ];
        m.set_fn_hint(1, FN_HINT_INLINE);

        // fn 1: `arena_alloc(x)` -> fast path returns `x + 8`; cold path calls `grow` (fid 2) with cleanup `lpad`
        // that captures `x0`, calls `drop_t` (fid 3), and calls `__Unwind_Resume(exc)`.
        let mut f_alloc = SsaFn::new(1, m.names[1].to_string());
        let b_fast = f_alloc.new_block();
        let b_grow = f_alloc.new_block();
        let b_join = f_alloc.new_block();
        let b_lp = f_alloc.new_block();
        let ax = f_alloc.new_val(Ty::I64);
        let fast_v = f_alloc.new_val(Ty::I64);
        let grow_v = f_alloc.new_val(Ty::I64);
        let ret_v = f_alloc.new_val(Ty::I64);
        let cal_exc = f_alloc.new_val(Ty::Ptr);
        f_alloc.params = vec![(AbiReg::Gpr(0), Ty::I64, ax)];
        f_alloc.blocks[b_fast.index()].insts = vec![
            Inst::Param { dst: ax, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::IntBinImm { dst: fast_v, ty: Ty::I64, op: crate::ir::IntBinOp::Add, lhs: ax, imm: 8 },
        ];
        f_alloc.blocks[b_fast.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: crate::ir::ICmpOp::Eq,
            lhs: ax,
            imm: 0,
            then_bb: b_grow,
            else_bb: b_join,
        };
        f_alloc.blocks[b_grow.index()].insts = vec![Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(2),
            args: vec![(AbiReg::Gpr(0), Ty::I64, ax)],
            rets: vec![(AbiReg::Gpr(0), Ty::I64, grow_v)],
            lpad: Some(b_lp),
            lpad_catch: false,
        }))];
        f_alloc.blocks[b_grow.index()].term = Terminator::Jump(b_join);
        f_alloc.blocks[b_join.index()].phis =
            vec![Phi { dst: ret_v, ty: Ty::I64, args: vec![(b_fast, fast_v), (b_grow, grow_v)] }];
        f_alloc.blocks[b_join.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ret_v)]);
        f_alloc.blocks[b_lp.index()].is_cold = true;
        f_alloc.blocks[b_lp.index()].insts = vec![
            Inst::Param { dst: cal_exc, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(3),
                args: vec![(AbiReg::Gpr(0), Ty::I64, ax)],
                rets: Vec::new(),
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(0),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, cal_exc)],
                rets: Vec::new(),
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f_alloc.blocks[b_lp.index()].term = Terminator::Trap;

        // fn 0: `caller(x, y)` calls `arena_alloc(x)` twice + `grow(y)` once, all targeting shared `caller_lp` with Phi!
        let mut f_caller = SsaFn::new(0, m.names[0].to_string());
        let b0 = f_caller.new_block();
        let b1 = f_caller.new_block();
        let b2 = f_caller.new_block();
        let b_done = f_caller.new_block();
        let b_clp = f_caller.new_block();
        let cx = f_caller.new_val(Ty::I64);
        let cy = f_caller.new_val(Ty::I64);
        let r1 = f_caller.new_val(Ty::I64);
        let r2 = f_caller.new_val(Ty::I64);
        let r3 = f_caller.new_val(Ty::I64);
        let sum = f_caller.new_val(Ty::I64);
        let lp_phi = f_caller.new_val(Ty::I64);
        let c_exc = f_caller.new_val(Ty::Ptr);
        f_caller.params = vec![(AbiReg::Gpr(0), Ty::I64, cx), (AbiReg::Gpr(1), Ty::I64, cy)];
        f_caller.blocks[b0.index()].insts = vec![
            Inst::Param { dst: cx, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: cy, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::I64, cx)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r1)],
                lpad: Some(b_clp),
                lpad_catch: false,
            })),
        ];
        f_caller.blocks[b0.index()].term = Terminator::Jump(b1);
        f_caller.blocks[b1.index()].insts = vec![Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(1),
            args: vec![(AbiReg::Gpr(0), Ty::I64, r1)],
            rets: vec![(AbiReg::Gpr(0), Ty::I64, r2)],
            lpad: Some(b_clp),
            lpad_catch: false,
        }))];
        f_caller.blocks[b1.index()].term = Terminator::Jump(b2);
        f_caller.blocks[b2.index()].insts = vec![Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(2),
            args: vec![(AbiReg::Gpr(0), Ty::I64, cy)],
            rets: vec![(AbiReg::Gpr(0), Ty::I64, r3)],
            lpad: Some(b_clp),
            lpad_catch: false,
        }))];
        f_caller.blocks[b2.index()].term = Terminator::Jump(b_done);
        f_caller.blocks[b_done.index()].insts =
            vec![Inst::IntBin { dst: sum, ty: Ty::I64, op: crate::ir::IntBinOp::Add, lhs: r2, rhs: r3 }];
        f_caller.blocks[b_done.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);
        f_caller.blocks[b_clp.index()].is_cold = true;
        f_caller.blocks[b_clp.index()].phis = vec![Phi {
            dst: lp_phi,
            ty: Ty::I64,
            args: vec![(b0, cx), (b1, r1), (b2, r2)],
        }];
        f_caller.blocks[b_clp.index()].insts = vec![
            Inst::Param { dst: c_exc, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(4),
                args: vec![(AbiReg::Gpr(0), Ty::I64, lp_phi)],
                rets: Vec::new(),
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(0),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, c_exc)],
                rets: Vec::new(),
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f_caller.blocks[b_clp.index()].term = Terminator::Trap;

        let mut fns = vec![Some(f_caller), Some(f_alloc), None, None, None];
        mark_cold_fns(&mut fns, &m);
        let inl = run(&mut fns, &m, &OptConfig::for_mode(3));
        assert_eq!(inl, 2, "BOTH guarded calls to has_lpad TypedArena::alloc must inline!");

        let caller = fns[0].as_mut().unwrap();
        caller.verify().expect("valid SSA immediately after chained lpad inlining");
        // Neither call to `arena_alloc` (fid 1) remains, and only ONE `__Unwind_Resume` (the caller's!) remains!
        let alloc_calls = caller
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter(|i| matches!(i, Inst::Call(ci) if ci.target == CallTarget::Direct(1)))
            .count();
        let resume_calls = caller
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter(|i| matches!(i, Inst::Call(ci) if ci.target == CallTarget::Ext(0)))
            .count();
        assert_eq!(alloc_calls, 0);
        assert_eq!(resume_calls, 1, "callee __Unwind_Resume calls must chain into caller_lp (leaving only 1 resume)!");
        crate::sccp::run(caller);
        caller.verify().expect("valid SSA after post-inline SCCP/simplify_cfg");
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn typed_arena_alloc_with_internal_cleanup_lpad_inlines_into_guarded_caller_live_jit() {
        use concorde_codegen::builder::FuncBuilder;
        use concorde_codegen::ir::{Caps, ModuleBuf, NativeReloc};
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::opcodes::*;
        use concorde_codegen::patch::sym_hash;
        use concorde_gpu::MetalContext;

        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 512, funcs: 6, blocks: 32 }).unwrap();
        let imp_resume = m.import("__Unwind_Resume");
        let f_main = m.declare_func();
        let f_alloc = m.declare_func();
        let f_grow = m.declare_func();
        let f_drop = m.declare_func();
        let f_unlock = m.declare_func();
        m.entry_func = f_main.0;
        m.names = vec![
            "_w71_intern_guarded".into(),
            "_ZN11rustc_arena10TypedArena5allocE".into(),
            "_ZN11rustc_arena10TypedArena4grow17h1234E".into(),
            "_w71_drop_val".into(),
            "_w71_unlock_guard".into(),
        ];
        m.exports = vec![("_w71_intern_guarded".into(), f_main.0)];
        m.set_fn_hint(f_alloc.0, FN_HINT_INLINE);
        m.set_fn_hint(f_grow.0, FN_HINT_INLINE_NEVER);
        m.set_fn_hint(f_drop.0, FN_HINT_INLINE_NEVER);
        m.set_fn_hint(f_unlock.0, FN_HINT_INLINE_NEVER);

        // `f_grow(val) -> val + 1000` (slow path; conditional `__Unwind_Resume` call keeps `NO_UNWIND` off even
        // after Wave 127 `NO_UNWIND` Trap preservation, so `f_alloc`'s internal cleanup `lpad` stays live all the way
        // into `inline::run`, exercising real chained-lpad inlining!).
        {
            let mut b = FuncBuilder::new(&mut m, f_grow, 0);
            let v = b.param(TY_I64, 0);
            let b_oom = b.new_block();
            let b_ok = b.new_block();
            let maxv = b.konst_new(TY_I64, u64::MAX);
            b.jmp_cmp(OP_JMP_EQ, TY_I64, v, maxv, b_oom);
            b.br(b_ok);
            b.place(b_oom);
            b.call_ext(imp_resume, &[(TY_PTR, v)], None);
            b.trap();
            b.place(b_ok);
            let k = b.konst_new(TY_I64, 1000);
            let r = b.bin_new(OP_ADD, TY_I64, v, k);
            b.ret_val(TY_I64, r);
            b.finish();
        }
        // `f_drop(x)` & `f_unlock(x)`: no-op cleanup helpers (kept outlined via `FN_HINT_INLINE_NEVER`).
        for f_noop in [f_drop, f_unlock] {
            let mut b = FuncBuilder::new(&mut m, f_noop, 0);
            let _ = b.param(TY_I64, 0);
            b.ret();
            b.finish();
        }
        // `f_alloc(cur, limit, val) -> u64`: fast path `cur < limit` returns `cur + val`; slow path calls `f_grow(val)`
        // with an internal cleanup landing pad (`OP_RETVAL` -> `f_drop` -> `__Unwind_Resume` -> `OP_TRAP`)!
        {
            let mut b = FuncBuilder::new(&mut m, f_alloc, 0);
            let cur = b.param(TY_I64, 0);
            let lim = b.param(TY_I64, 1);
            let val = b.param(TY_I64, 2);
            let b_slow = b.new_block();
            let b_lp = b.new_block();
            let b_fast = b.new_block();
            b.jmp_cmp(OP_JMP_ULT, TY_I64, cur, lim, b_fast);
            b.br(b_slow);
            b.place(b_fast);
            let fast_r = b.bin_new(OP_ADD, TY_I64, cur, val);
            b.ret_val(TY_I64, fast_r);
            b.place(b_slow);
            b.unwind = b_lp.0 + 1;
            let slow_r = b.call(f_grow, &[(TY_I64, val)], Some(TY_I64)).unwrap();
            b.unwind = 0;
            b.ret_val(TY_I64, slow_r);
            b.place(b_lp);
            let exc = b.slot(TY_PTR);
            b.op(OP_RETVAL, TY_PTR, 0, exc, 0, 0);
            b.call(f_drop, &[(TY_I64, val)], None);
            b.call_ext(imp_resume, &[(TY_PTR, exc)], None);
            b.trap();
            b.finish();
        }
        // `f_main(cur, lim, val)` calls `f_alloc(cur, lim, val)` WITH a caller guard cleanup `lpad`!
        {
            let mut b = FuncBuilder::new(&mut m, f_main, 0);
            let cur = b.param(TY_I64, 0);
            let lim = b.param(TY_I64, 1);
            let val = b.param(TY_I64, 2);
            let b_clp = b.new_block();
            b.unwind = b_clp.0 + 1;
            let r = b.call(f_alloc, &[(TY_I64, cur), (TY_I64, lim), (TY_I64, val)], Some(TY_I64)).unwrap();
            b.unwind = 0;
            let k = b.konst_new(TY_I64, 7);
            let out = b.bin_new(OP_ADD, TY_I64, r, k);
            b.ret_val(TY_I64, out);
            b.place(b_clp);
            let exc = b.slot(TY_PTR);
            b.op(OP_RETVAL, TY_PTR, 0, exc, 0, 0);
            b.call(f_unlock, &[(TY_I64, cur)], None);
            b.call_ext(imp_resume, &[(TY_PTR, exc)], None);
            b.trap();
            b.finish();
        }

        let stats = crate::optimize_module(&mut m, crate::OptConfig::for_mode(3));
        assert!(stats.inlined_calls >= 1, "expected TypedArena::alloc with cleanup lpad to inline!");
        let nf = m.native_fns[f_main.0 as usize].as_ref().expect("main must compile native");
        assert!(
            !nf.relocs.iter().any(|r| matches!(r, NativeReloc::CallFunc { func, .. } if *func == f_alloc.0)),
            "f_main must NOT call f_alloc out-of-line after Wave 71 cleanup-lpad inlining! relocs={:?}",
            nf.relocs
        );
        assert!(
            nf.relocs.iter().any(|r| matches!(r, NativeReloc::CallFunc { func, .. } if *func == f_drop.0))
                && nf.relocs.iter().any(|r| matches!(r, NativeReloc::CallFunc { func, .. } if *func == f_unlock.0)),
            "chained cleanup pads must preserve BOTH callee f_drop AND caller f_unlock! relocs={:?}",
            nf.relocs
        );
        assert!(
            !nf.call_sites.is_empty(),
            "inlined cold f_grow call must retain its LSDA unwind call_site entry!"
        );

        let jit = JitImage::load(&m, JitConfig::default()).expect("JIT load");
        let addr = jit.fn_addr(sym_hash("_w71_intern_guarded")).expect("sym");
        let func: extern "C" fn(u64, u64, u64) -> u64 = unsafe { std::mem::transmute(addr as *const ()) };
        // Fast path (`cur < lim`): `(cur + val) + 7`.
        assert_eq!(func(10, 100, 32), 49);
        assert_eq!(func(0, 1, 99), 106);
        // Slow `grow` path (`cur >= lim`): `(val + 1000) + 7`.
        assert_eq!(func(100, 100, 32), 1039);
        assert_eq!(func(500, 10, 42), 1049);
    }

    #[test]
    fn wave72_chained_lpad_giant_cap_ptr_write_tiny_leaf_and_unreachable_unchecked_live_jit() {
        // 0. Exact `is_unreachable_unchecked_name` matcher verification (v0, legacy, pretty, negative cases).
        assert!(is_unreachable_unchecked_name("__RNvNtC4core4hint21unreachable_unchecked"));
        assert!(is_unreachable_unchecked_name("__RNvNtCs123ab_4core4hint21unreachable_unchecked"));
        assert!(is_unreachable_unchecked_name("__RNvNtCs123ab_4core4hint21unreachable_uncheckedC12rustc_middle"));
        assert!(is_unreachable_unchecked_name("_ZN4core4hint21unreachable_unchecked17h0123456789abcdefE"));
        assert!(is_unreachable_unchecked_name("core::hint::unreachable_unchecked"));
        assert!(!is_unreachable_unchecked_name(
            "__RNvNvNtCs123_4core4hint21unreachable_unchecked18precondition_check"
        ));
        assert!(!is_unreachable_unchecked_name("my_crate::test_unreachable_unchecked"));

        // 1. Chained-lpad giant-caller cap (`caller_insts >= 900`) + `core::ptr::write::<TraitItem>` tiny-leaf bypass
        //    (even in a 3,000-insn `rustc_hir` caller!) + `#[inline]` `Arena::alloc` (`eff_cost ~ 35`, cold `try_grow`).
        {
            let mut m = empty_mod(18, 6);
            let imp_resume = m.import("__Unwind_Resume").0;
            let imp_memcpy = m.import("memcpy").0;
            // fid 0: `f_grow` (cold slow path)
            // fid 1: `f_try_grow` (cold slow path for SmallVec/Arena)
            // fid 2: `f_precond` (cold `precondition_check`)
            // fid 3: `f_alloc_lpad` (callee with internal cleanup lpad)
            // fid 4: `f_ptr_write` (`#[inline]` `core::ptr::write::<TraitItem>` with `Ext(memcpy)` + cold `precond`)
            // fid 5: `f_arena_alloc` (`#[inline]` 36-inst fast path + cold `f_try_grow`, called 9× at high fanout!)
            // fid 6: `f_medium_guarded` (`intern_predicate`, < 900 insts, cleanup lpad -> MUST inline `f_alloc_lpad`)
            // fid 7: `f_giant_guarded` (`resolve_type_vars_in_body`, ~950 insts, cleanup lpad -> MUST NOT inline `f_alloc_lpad`)
            // fid 8: `f_giant_hir` (~3,000 insts -> MUST STILL inline `f_ptr_write` via `is_tiny_leaf()`!)
            // fid 9..17: 9 normal callers of `f_arena_alloc` (high fanout `call_cnt = 9 >= 8` -> MUST inline `f_arena_alloc`!)
            m.names = vec![
                "_ZN11rustc_arena10TypedArena4grow17h1E".into(),
                "_ZN8smallvec8SmallVec8try_grow17h2E".into(),
                "_ZN4core9ub_checks18precondition_check17h3E".into(),
                "_ZN11rustc_arena10TypedArena5allocE".into(),
                "_ZN4core3ptr5write17h4E".into(),
                "_ZN9rustc_hir5arena5Arena5allocE".into(),
                "intern_predicate".into(),
                "resolve_type_vars_in_body".into(),
                "lower_trait_item".into(),
            ];
            for i in 0..9 {
                m.names.push(format!("hir_caller_{i}").into());
            }
            m.set_fn_hint(3, FN_HINT_INLINE);
            m.set_fn_hint(4, FN_HINT_INLINE);
            m.set_fn_hint(5, FN_HINT_INLINE);

            // fid 3: `f_alloc_lpad(x)` -> fast `x + 1`; slow calls `f_grow(x)` with cleanup lpad -> `__Unwind_Resume`.
            let f_alloc_lpad = {
                let mut f = SsaFn::new(3, m.names[3].to_string());
                let b0 = f.new_block();
                let b_fast = f.new_block();
                let b_slow = f.new_block();
                let b_lp = f.new_block();
                let x = f.new_val(Ty::I64);
                let c0 = f.new_val(Ty::I64);
                let r_fast = f.new_val(Ty::I64);
                let r_slow = f.new_val(Ty::I64);
                let exc = f.new_val(Ty::Ptr);
                f.params = vec![(AbiReg::Gpr(0), Ty::I64, x)];
                f.blocks[b0.index()].insts = vec![
                    Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                    Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
                ];
                f.blocks[b0.index()].term = Terminator::BrICmp {
                    op: crate::ir::ICmpOp::Ne,
                    ty: Ty::I64,
                    lhs: x,
                    rhs: c0,
                    then_bb: b_fast,
                    else_bb: b_slow,
                };
                f.blocks[b_fast.index()].insts = vec![Inst::IntBinImm {
                    dst: r_fast,
                    ty: Ty::I64,
                    op: crate::ir::IntBinOp::Add,
                    lhs: x,
                    imm: 1,
                }];
                f.blocks[b_fast.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r_fast)]);
                f.blocks[b_slow.index()].insts = vec![Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(0),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, x)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, r_slow)],
                    lpad: Some(b_lp),
                    lpad_catch: false,
                }))];
                f.blocks[b_slow.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r_slow)]);
                f.blocks[b_lp.index()].insts = vec![
                    Inst::Param { dst: exc, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                    Inst::Call(Box::new(CallInfo {
                        target: CallTarget::Ext(imp_resume),
                        args: vec![(AbiReg::Gpr(0), Ty::Ptr, exc)],
                        rets: vec![],
                        lpad: None,
                        lpad_catch: false,
                    })),
                ];
                f.blocks[b_lp.index()].term = Terminator::Trap;
                f
            };

            // fid 4: `core::ptr::write::<TraitItem>(dst, src)` with cold `precondition_check` + `Ext(memcpy, 128)`!
            let f_ptr_write = {
                let mut f = SsaFn::new(4, m.names[4].to_string());
                let b0 = f.new_block();
                let b_bad = f.new_block();
                let b_ok = f.new_block();
                let dst = f.new_val(Ty::Ptr);
                let src = f.new_val(Ty::Ptr);
                let sz = f.new_val(Ty::I64);
                let one = f.new_val(Ty::I64);
                let bytes = f.new_val(Ty::I64);
                f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, dst), (AbiReg::Gpr(1), Ty::Ptr, src)];
                f.blocks[b0.index()].insts = vec![
                    Inst::Param { dst, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                    Inst::Param { dst: src, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
                ];
                f.blocks[b0.index()].term = Terminator::BrICmpImm {
                    op: crate::ir::ICmpOp::Eq,
                    ty: Ty::Ptr,
                    lhs: dst,
                    imm: 0,
                    then_bb: b_bad,
                    else_bb: b_ok,
                };
                f.blocks[b_bad.index()].insts = vec![Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(2),
                    args: vec![],
                    rets: vec![],
                    lpad: None,
                    lpad_catch: false,
                }))];
                f.blocks[b_bad.index()].term = Terminator::Trap;
                f.blocks[b_ok.index()].insts = vec![
                    Inst::Const { dst: sz, ty: Ty::I64, val: 128 },
                    Inst::Const { dst: one, ty: Ty::I64, val: 1 },
                    Inst::IntBin { dst: bytes, ty: Ty::I64, op: crate::ir::IntBinOp::Mul, lhs: one, rhs: sz },
                    Inst::Call(Box::new(CallInfo {
                        target: CallTarget::Ext(imp_memcpy),
                        args: vec![
                            (AbiReg::Gpr(0), Ty::Ptr, dst),
                            (AbiReg::Gpr(1), Ty::Ptr, src),
                            (AbiReg::Gpr(2), Ty::I64, bytes),
                        ],
                        rets: vec![],
                        lpad: None,
                        lpad_catch: false,
                    })),
                ];
                f.blocks[b_ok.index()].term = Terminator::Ret(vec![]);
                f
            };

            // fid 5: `#[inline]` `Arena::alloc::<LetExpr>` (~36 hot insts + cold `try_grow` slow path).
            let f_arena_alloc = {
                let mut f = SsaFn::new(5, m.names[5].to_string());
                let b0 = f.new_block();
                let b_slow = f.new_block();
                let b_fast = f.new_block();
                let mut cur = f.new_val(Ty::I64);
                let slow_r = f.new_val(Ty::I64);
                f.params = vec![(AbiReg::Gpr(0), Ty::I64, cur)];
                f.blocks[b0.index()].insts = vec![Inst::Param { dst: cur, ty: Ty::I64, reg: AbiReg::Gpr(0) }];
                f.blocks[b0.index()].term = Terminator::BrICmpImm {
                    op: crate::ir::ICmpOp::Eq,
                    ty: Ty::I64,
                    lhs: cur,
                    imm: 0,
                    then_bb: b_slow,
                    else_bb: b_fast,
                };
                f.blocks[b_slow.index()].insts = vec![Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(1),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, cur)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, slow_r)],
                    lpad: None,
                    lpad_catch: false,
                }))];
                f.blocks[b_slow.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, slow_r)]);
                for i in 0..34 {
                    let nxt = f.new_val(Ty::I64);
                    f.blocks[b_fast.index()].insts.push(Inst::IntBinImm {
                        dst: nxt,
                        ty: Ty::I64,
                        op: crate::ir::IntBinOp::Add,
                        lhs: cur,
                        imm: (i + 1) as u64,
                    });
                    cur = nxt;
                }
                f.blocks[b_fast.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, cur)]);
                f
            };

            let make_guarded_caller = |fid: u32, name: String, pad_insts: usize| -> SsaFn {
                let mut f = SsaFn::new(fid, name);
                let b0 = f.new_block();
                let b_lp = f.new_block();
                let mut cur = f.new_val(Ty::I64);
                let rv = f.new_val(Ty::I64);
                let exc = f.new_val(Ty::Ptr);
                f.params = vec![(AbiReg::Gpr(0), Ty::I64, cur)];
                f.blocks[b0.index()].insts.push(Inst::Param { dst: cur, ty: Ty::I64, reg: AbiReg::Gpr(0) });
                for i in 0..pad_insts {
                    let nxt = f.new_val(Ty::I64);
                    f.blocks[b0.index()].insts.push(Inst::IntBinImm {
                        dst: nxt,
                        ty: Ty::I64,
                        op: crate::ir::IntBinOp::Add,
                        lhs: cur,
                        imm: (i as u64) & 7,
                    });
                    cur = nxt;
                }
                f.blocks[b0.index()].insts.push(Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(3),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, cur)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, rv)],
                    lpad: Some(b_lp),
                    lpad_catch: false,
                })));
                f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, rv)]);
                f.blocks[b_lp.index()].insts = vec![
                    Inst::Param { dst: exc, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                    Inst::Call(Box::new(CallInfo {
                        target: CallTarget::Ext(imp_resume),
                        args: vec![(AbiReg::Gpr(0), Ty::Ptr, exc)],
                        rets: vec![],
                        lpad: None,
                        lpad_catch: false,
                    })),
                ];
                f.blocks[b_lp.index()].term = Terminator::Trap;
                f
            };

            let f_medium_guarded = make_guarded_caller(6, m.names[6].to_string(), 20);
            let f_giant_guarded = make_guarded_caller(7, m.names[7].to_string(), 950);

            // fid 8: giant 3,000-insn `rustc_hir` caller calling `f_ptr_write(dst, src)`!
            let f_giant_hir = {
                let mut f = SsaFn::new(8, m.names[8].to_string());
                let b0 = f.new_block();
                let dst = f.new_val(Ty::Ptr);
                let src = f.new_val(Ty::Ptr);
                let mut acc = f.new_val(Ty::I64);
                f.params = vec![
                    (AbiReg::Gpr(0), Ty::Ptr, dst),
                    (AbiReg::Gpr(1), Ty::Ptr, src),
                    (AbiReg::Gpr(2), Ty::I64, acc),
                ];
                f.blocks[b0.index()].insts.extend([
                    Inst::Param { dst, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                    Inst::Param { dst: src, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
                    Inst::Param { dst: acc, ty: Ty::I64, reg: AbiReg::Gpr(2) },
                ]);
                for i in 0..3000 {
                    let nxt = f.new_val(Ty::I64);
                    f.blocks[b0.index()].insts.push(Inst::IntBinImm {
                        dst: nxt,
                        ty: Ty::I64,
                        op: crate::ir::IntBinOp::Add,
                        lhs: acc,
                        imm: (i as u64) & 7,
                    });
                    acc = nxt;
                }
                f.blocks[b0.index()].insts.push(Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(4),
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, dst), (AbiReg::Gpr(1), Ty::Ptr, src)],
                    rets: vec![],
                    lpad: None,
                    lpad_catch: false,
                })));
                f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);
                f
            };

            let mut fns: Vec<Option<SsaFn>> = vec![
                None,
                None,
                None,
                Some(f_alloc_lpad),
                Some(f_ptr_write),
                Some(f_arena_alloc),
                Some(f_medium_guarded),
                Some(f_giant_guarded),
                Some(f_giant_hir),
            ];
            for cid in 9..18u32 {
                let mut f = SsaFn::new(cid, m.names[cid as usize].to_string());
                let b0 = f.new_block();
                let x = f.new_val(Ty::I64);
                let r = f.new_val(Ty::I64);
                f.params = vec![(AbiReg::Gpr(0), Ty::I64, x)];
                f.blocks[b0.index()].insts = vec![
                    Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                    Inst::Call(Box::new(CallInfo {
                        target: CallTarget::Direct(5),
                        args: vec![(AbiReg::Gpr(0), Ty::I64, x)],
                        rets: vec![(AbiReg::Gpr(0), Ty::I64, r)],
                        lpad: None,
                        lpad_catch: false,
                    })),
                ];
                f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r)]);
                fns.push(Some(f));
            }

            mark_cold_fns(&mut fns, &m);
            let inl = run(&mut fns, &m, &OptConfig::for_mode(3));
            assert!(inl >= 11, "expected medium guarded + giant ptr::write + 9 Arena::alloc inlines, got {inl}");

            let calls_fid = |f: &SsaFn, target: u32| -> bool {
                f.blocks.iter().any(|b| {
                    b.insts
                        .iter()
                        .any(|i| matches!(i, Inst::Call(ci) if ci.target == CallTarget::Direct(target)))
                })
            };
            assert!(
                !calls_fid(fns[6].as_ref().unwrap(), 3),
                "medium caller (< 900 insts) MUST inline chained-lpad TypedArena::alloc!"
            );
            assert!(
                calls_fid(fns[7].as_ref().unwrap(), 3),
                "giant caller (>= 900 insts) MUST NOT absorb chained-lpad drop pads!"
            );
            assert!(
                !calls_fid(fns[8].as_ref().unwrap(), 4),
                "core::ptr::write::<TraitItem> MUST qualify as is_tiny_leaf() and inline even into 3,000-insn caller!"
            );
            assert!(
                !calls_fid(fns[9].as_ref().unwrap(), 5),
                "#[inline] Arena::alloc (36 hot insts + cold try_grow) MUST inline at high fanout!"
            );
            for f in fns.iter().flatten() {
                f.verify().expect("valid SSA after Wave 72 inline rules");
            }
        }

        // 2. Live Apple Silicon `MAP_JIT` test: `core::hint::unreachable_unchecked` lowers to `Terminator::Unreachable`,
        //    folds the guarding conditional branch away completely (0 `bl unreachable_unchecked` relocs, 0 `cbz`/`b.cc`),
        //    and executes bit-exact!
        #[cfg(target_arch = "aarch64")]
        {
            use concorde_codegen::builder::FuncBuilder;
            use concorde_codegen::ir::{Caps, ModuleBuf, NativeReloc};
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::opcodes::*;
            use concorde_codegen::patch::sym_hash;
            use concorde_gpu::MetalContext;

            let ctx = MetalContext::host_only();
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 4, blocks: 16 }).unwrap();
            let f_main = m.declare_func();
            let f_unreach = m.declare_func();
            m.entry_func = f_main.0;
            m.names = vec![
                "_w72_unwrap_unchecked".into(),
                "__RNvNtCs42_4core4hint21unreachable_unchecked".into(),
            ];
            m.exports = vec![("_w72_unwrap_unchecked".into(), f_main.0)];
            {
                let mut b = FuncBuilder::new(&mut m, f_unreach, 0);
                b.trap();
                b.finish();
            }
            {
                let mut b = FuncBuilder::new(&mut m, f_main, 0);
                let tag = b.param(TY_I64, 0);
                let val = b.param(TY_I64, 1);
                let b_none = b.new_block();
                let b_some = b.new_block();
                let zero = b.konst_new(TY_I64, 0);
                b.jmp_cmp(OP_JMP_EQ, TY_I64, tag, zero, b_none);
                b.br(b_some);
                b.place(b_none);
                b.call(f_unreach, &[], None);
                b.trap();
                b.place(b_some);
                let k3 = b.konst_new(TY_I64, 3);
                let k7 = b.konst_new(TY_I64, 7);
                let mul = b.bin_new(OP_MUL, TY_I64, val, k3);
                let res = b.bin_new(OP_ADD, TY_I64, mul, k7);
                b.ret_val(TY_I64, res);
                b.finish();
            }

            let stats = crate::optimize_module(&mut m, crate::OptConfig::for_mode(3));
            assert_eq!(stats.native_fns, 2);
            let nf = m.native_fns[f_main.0 as usize].as_ref().expect("native main");
            assert!(
                !nf.relocs.iter().any(|r| matches!(r, NativeReloc::CallFunc { func, .. } if *func == f_unreach.0)),
                "bl core::hint::unreachable_unchecked MUST be eliminated! relocs={:?}",
                nf.relocs
            );
            assert!(
                nf.unwind.frameless && nf.words.len() <= 6,
                "branch to unreachable_unchecked must fold completely into straight-line leaf! words={:08x?}",
                nf.words
            );

            let jit = JitImage::load(&m, JitConfig::default()).expect("JIT load");
            let addr = jit.fn_addr(sym_hash("_w72_unwrap_unchecked")).expect("sym");
            let func: extern "C" fn(u64, u64) -> u64 = unsafe { std::mem::transmute(addr as *const ()) };
            assert_eq!(func(1, 10), 37);
            assert_eq!(func(1, 0), 7);
            assert_eq!(func(1, 100), 307);
        }
    }

    #[test]
    fn wave76_inlines_lock_guard_drop_and_prunes_dead_lpad() {
        use concorde_codegen::ir::Caps;
        use concorde_gpu::MetalContext;

        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 16, funcs: 3, blocks: 8 }).unwrap();
        let imp_unlock = m.import("_os_unfair_lock_unlock").0;
        let imp_unwind = m.import("__Unwind_Resume").0;

        // f0: `LockGuard::drop(&mut self)` (NO #[inline] hint!) calling `_os_unfair_lock_unlock`!
        let mut f_drop = SsaFn::new(0, "_ZN22rustc_data_structures4sync9LockGuard4dropE".into());
        let d0 = f_drop.new_block();
        let gp = f_drop.new_val(Ty::Ptr);
        let lp = f_drop.new_val(Ty::Ptr);
        f_drop.params.push((AbiReg::Gpr(0), Ty::Ptr, gp));
        f_drop.blocks[d0.index()].insts = vec![
            Inst::Param { dst: gp, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Load { dst: lp, ty: Ty::Ptr, ptr: gp, off: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(imp_unlock),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, lp)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f_drop.blocks[d0.index()].term = Terminator::Ret(vec![]);

        let cold_fns = vec![false; 3];
        let sum = summarize_callee(&f_drop, 0, &cold_fns, &m.imports);
        assert!(sum.is_small_drop_helper, "LockGuard::drop must be classified as small drop helper");
        assert!(sum.is_tiny_leaf(), "1-call os_unfair_lock_unlock LockGuard::drop must qualify as tiny leaf");

        // f1: `intern_ty` calling `LockGuard::drop` with a cleanup lpad!
        let mut f_caller = SsaFn::new(1, "intern_ty".into());
        let c0 = f_caller.new_block();
        let c_lp = f_caller.new_block();
        let p = f_caller.new_val(Ty::Ptr);
        let exc = f_caller.new_val(Ty::Ptr);
        f_caller.params.push((AbiReg::Gpr(0), Ty::Ptr, p));
        f_caller.blocks[c0.index()].insts = vec![
            Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p)],
                rets: vec![],
                lpad: Some(c_lp),
                lpad_catch: false,
            })),
        ];
        f_caller.blocks[c0.index()].term = Terminator::Ret(vec![]);
        f_caller.blocks[c_lp.index()].is_cold = true;
        f_caller.blocks[c_lp.index()].insts = vec![
            Inst::Param { dst: exc, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(imp_unwind),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, exc)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f_caller.blocks[c_lp.index()].term = Terminator::Trap;

        m.n_funcs = 2;
        m.names = vec![f_drop.name.clone().into(), f_caller.name.clone().into()];
        let mut fns = vec![Some(f_drop), Some(f_caller)];
        let (attrs, pruned) = crate::attrs::analyze_and_prune(&mut fns, &m);
        assert!(attrs[0].is_nounwind(), "LockGuard::drop calling os_unfair_lock_unlock must be NO_UNWIND");
        assert_eq!(pruned, 1, "caller dead cleanup lpad around LockGuard::drop must be pruned");
        let inlined = run(&mut fns, &m, &OptConfig::for_mode(3));
        assert_eq!(inlined, 1, "LockGuard::drop must inline directly into intern_ty");
        let caller_after = fns[1].as_ref().unwrap();
        assert!(
            caller_after.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(
                i,
                Inst::Call(ci) if ci.target == CallTarget::Ext(imp_unlock) && ci.lpad.is_none()
            )),
            "inlined os_unfair_lock_unlock call must have no lpad"
        );
    }

    #[test]
    fn wave77_inlines_parking_lot_lock_guard_drop_with_cold_unlock_slow() {
        // Models the real `rustc_data_structures::sync::lock::LockGuard<...>::drop` (`~16` hot SSA ops:
        // mode check + `casalb` fast unlock + 1 cold `parking_lot::raw_mutex::RawMutex::unlock_slow` call)
        // called from BOTH the hot exit and cold cleanup lpad of `intern_predicate`!
        let mut m = empty_mod(3, 0);
        m.imports = vec!["__Unwind_Resume".into()];
        m.names = vec![
            "_RNvMNtCshk5HL9kDoL5_11parking_lot9raw_mutexNtB2_8RawMutex11unlock_slow".into(),
            "_RNvXNtNtCs5SJw5VuUosZ_21rustc_data_structures4sync4lockINtB2_9LockGuardINtNtNtCsdA1OrTXo2NQ_13rustc_type_ir12search_graph12global_cache11GlobalCacheEE4Drop4drop".into(),
            "_RNvMNtNtCsb0CFnKkqkmz_12rustc_middle2ty7contextNtB2_13CtxtInterners16intern_predicate".into(),
        ];

        // f1: 16-hot-insn `LockGuard::drop` + cold `unlock_slow` + `brk`!
        let mut f_drop = SsaFn::new(1, m.names[1].to_string());
        let d0 = f_drop.new_block();
        let d_st = f_drop.new_block();
        let d_mt = f_drop.new_block();
        let d_cas = f_drop.new_block();
        let d_slow = f_drop.new_block();
        let d_trap = f_drop.new_block();
        let d_ret = f_drop.new_block();
        let gp = f_drop.new_val(Ty::Ptr);
        let mode = f_drop.new_val(Ty::I8);
        let lp1 = f_drop.new_val(Ty::Ptr);
        let z8 = f_drop.new_val(Ty::I8);
        let lp2 = f_drop.new_val(Ty::Ptr);
        let one = f_drop.new_val(Ty::I8);
        let zero = f_drop.new_val(Ty::I8);
        let lock_addr = f_drop.new_val(Ty::Ptr);
        let old_v = f_drop.new_val(Ty::I8);
        let ok_v = f_drop.new_val(Ty::I8);
        let z_arg = f_drop.new_val(Ty::I8);
        let extra1 = f_drop.new_val(Ty::I64);
        let extra2 = f_drop.new_val(Ty::I64);
        f_drop.params.push((AbiReg::Gpr(0), Ty::Ptr, gp));
        f_drop.blocks[d0.index()].insts = vec![
            Inst::Param { dst: gp, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Load { dst: mode, ty: Ty::I8, ptr: gp, off: 8 },
            Inst::Const { dst: extra1, ty: Ty::I64, val: 0 },
            Inst::IntBinImm { dst: extra2, ty: Ty::I64, op: crate::ir::IntBinOp::Add, lhs: extra1, imm: 1 },
        ];
        f_drop.blocks[d0.index()].term = Terminator::BrIf { cond: mode, then_bb: d_mt, else_bb: d_st };
        f_drop.blocks[d_st.index()].insts = vec![
            Inst::Load { dst: lp1, ty: Ty::Ptr, ptr: gp, off: 0 },
            Inst::Const { dst: z8, ty: Ty::I8, val: 0 },
            Inst::Store { ty: Ty::I8, ptr: lp1, off: 0x20, val: z8 },
        ];
        f_drop.blocks[d_st.index()].term = Terminator::Jump(d_ret);
        f_drop.blocks[d_mt.index()].term = Terminator::BrICmpImm {
            ty: Ty::I8,
            op: crate::ir::ICmpOp::Eq,
            lhs: mode,
            imm: 1,
            then_bb: d_cas,
            else_bb: d_trap,
        };
        f_drop.blocks[d_cas.index()].insts = vec![
            Inst::Load { dst: lp2, ty: Ty::Ptr, ptr: gp, off: 0 },
            Inst::Const { dst: one, ty: Ty::I8, val: 1 },
            Inst::Const { dst: zero, ty: Ty::I8, val: 0 },
            Inst::IntBinImm { dst: lock_addr, ty: Ty::Ptr, op: crate::ir::IntBinOp::Add, lhs: lp2, imm: 0x20 },
            Inst::AtomicCas {
                dst_old: old_v,
                dst_ok: ok_v,
                ty: Ty::I8,
                ptr: lock_addr,
                expected: one,
                desired: zero,
                ord: crate::ir::AtomicOrd::AcqRel,
            },
        ];
        f_drop.blocks[d_cas.index()].term = Terminator::BrIf { cond: ok_v, then_bb: d_ret, else_bb: d_slow };
        f_drop.blocks[d_slow.index()].insts = vec![
            Inst::Const { dst: z_arg, ty: Ty::I8, val: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, lock_addr), (AbiReg::Gpr(1), Ty::I8, z_arg)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f_drop.blocks[d_slow.index()].term = Terminator::Jump(d_ret);
        f_drop.blocks[d_trap.index()].term = Terminator::Trap;
        f_drop.blocks[d_ret.index()].term = Terminator::Ret(vec![]);

        // f2: `intern_predicate` calling `LockGuard::drop` in BOTH hot exit and cold cleanup lpad!
        let mut f_caller = SsaFn::new(2, m.names[2].to_string());
        let c0 = f_caller.new_block();
        let c_lp = f_caller.new_block();
        f_caller.blocks[c_lp.index()].is_cold = true;
        let cp = f_caller.new_val(Ty::Ptr);
        let exc = f_caller.new_val(Ty::Ptr);
        f_caller.params.push((AbiReg::Gpr(0), Ty::Ptr, cp));
        f_caller.blocks[c0.index()].insts = vec![
            Inst::Param { dst: cp, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, cp)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f_caller.blocks[c0.index()].term = Terminator::Ret(vec![]);
        f_caller.blocks[c_lp.index()].insts = vec![
            Inst::Param { dst: exc, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, cp)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(0),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, exc)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f_caller.blocks[c_lp.index()].term = Terminator::Trap;

        let mut fns = vec![None, Some(f_drop), Some(f_caller)];
        mark_cold_fns(&mut fns, &m);
        let inlined = run(&mut fns, &m, &OptConfig::for_mode(3));
        assert_eq!(inlined, 2, "BOTH hot and cold-lpad LockGuard::drop calls must inline!");
        let caller = fns[2].as_ref().unwrap();
        caller.verify().expect("valid SSA after LockGuard::drop inlining");
        let remaining_lock_drop = caller
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|i| matches!(i, Inst::Call(ci) if ci.target == CallTarget::Direct(1)))
            .count();
        assert_eq!(remaining_lock_drop, 0, "zero out-of-line LockGuard::drop calls may remain!");
    }

    #[test]
    fn wave79_o3_round2_lean_budget_curbs_depth0_bloat_while_inlining_hot_loop_and_spec_devirt() {
        use concorde_codegen::ir::ModuleBuf;
        use concorde_gpu::MetalContext;

        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, concorde_codegen::ir::Caps { ops: 8, funcs: 16, blocks: 16 }).unwrap();
        m.n_funcs = 12;

        // fn 0: medium 36-inst leaf (`eff_cost = 36 > Round-2 depth-0 cap 18 + 10 = 28`,
        //       but `<= Round-2 hot_loop_max = 110` AND `<= Round-2 spec devirt 18 + 10 + 88 = 116`).
        let mut f_med = SsaFn::new(0, "med_helper".into());
        let mb = f_med.new_block();
        let mp = f_med.new_val(Ty::I64);
        f_med.params.push((AbiReg::Gpr(0), Ty::I64, mp));
        f_med.blocks[mb.index()].insts.push(Inst::Param { dst: mp, ty: Ty::I64, reg: AbiReg::Gpr(0) });
        let mut cur = mp;
        for k in 1..=36u64 {
            let nxt = f_med.new_val(Ty::I64);
            f_med.blocks[mb.index()].insts.push(Inst::IntBinImm {
                dst: nxt,
                ty: Ty::I64,
                op: IntBinOp::Add,
                lhs: cur,
                imm: k,
            });
            cur = nxt;
        }
        f_med.blocks[mb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, cur)]);

        // fn 1: depth-0 non-const caller (must NOT inline in Round 2!)
        let mk_depth0 = |fid: u32| {
            let mut fc = SsaFn::new(fid, format!("d0_{fid}"));
            let b0 = fc.new_block();
            let a = fc.new_val(Ty::I64);
            let r = fc.new_val(Ty::I64);
            fc.params.push((AbiReg::Gpr(0), Ty::I64, a));
            fc.blocks[b0.index()].insts = vec![
                Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(0),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, a)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, r)],
                    lpad: None,
                    lpad_catch: false,
                })),
            ];
            fc.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r)]);
            fc
        };

        // fn 2: depth-0 devirtualizable `GlobalAddr(Func)` caller (`VAL_FLAG_SPEC` -> MUST inline in Round 2!)
        let mut f_spec = SsaFn::new(2, "spec_caller".into());
        let sb = f_spec.new_block();
        let fp = f_spec.new_val(Ty::Ptr);
        let fp_i = f_spec.new_val(Ty::I64);
        let sr = f_spec.new_val(Ty::I64);
        f_spec.blocks[sb.index()].insts = vec![
            Inst::GlobalAddr { dst: fp, kind: GlobalKind::Func(0) },
            Inst::Bitcast { dst: fp_i, dst_ty: Ty::I64, src: fp },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0),
                args: vec![(AbiReg::Gpr(0), Ty::I64, fp_i)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, sr)],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f_spec.blocks[sb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sr)]);

        // fn 3: hot-loop caller (`loop_depth = 1` -> MUST inline in Round 2!)
        let mut f_loop = SsaFn::new(3, "loop_caller".into());
        let lb0 = f_loop.new_block();
        let lb_hdr = f_loop.new_block();
        let lb_exit = f_loop.new_block();
        let ln = f_loop.new_val(Ty::I64);
        let l0 = f_loop.new_val(Ty::I64);
        let liv = f_loop.new_val(Ty::I64);
        let lres = f_loop.new_val(Ty::I64);
        let lnext = f_loop.new_val(Ty::I64);
        f_loop.params.push((AbiReg::Gpr(0), Ty::I64, ln));
        f_loop.blocks[lb0.index()].insts = vec![
            Inst::Param { dst: ln, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: l0, ty: Ty::I64, val: 0 },
        ];
        f_loop.blocks[lb0.index()].term = Terminator::Jump(lb_hdr);
        f_loop.blocks[lb_hdr.index()].phis.push(Phi {
            dst: liv,
            ty: Ty::I64,
            args: vec![(lb0, l0), (lb_hdr, lnext)],
        });
        f_loop.blocks[lb_hdr.index()].insts = vec![
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0),
                args: vec![(AbiReg::Gpr(0), Ty::I64, liv)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, lres)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBinImm { dst: lnext, ty: Ty::I64, op: IntBinOp::Add, lhs: liv, imm: 1 },
        ];
        f_loop.blocks[lb_hdr.index()].term =
            Terminator::BrICmp {
                ty: Ty::I64,
                op: crate::ir::ICmpOp::ULt,
                lhs: lnext,
                rhs: ln,
                then_bb: lb_hdr,
                else_bb: lb_exit,
            };
        f_loop.blocks[lb_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, lres)]);

        let mut fns: Vec<Option<SsaFn>> = vec![Some(f_med), Some(mk_depth0(1)), Some(f_spec), Some(f_loop)];
        for fid in 4..12u32 {
            fns.push(Some(mk_depth0(fid)));
        }

        let (inlined, _) = run_round2_with_ranges(&mut fns, &m, &OptConfig::for_mode(3), None);
        assert_eq!(inlined, 2, "Round-2 lean budget must inline ONLY spec_caller + loop_caller (not depth-0 multi-callers!)");
        let has_call0 = |f: &SsaFn| {
            f.blocks
                .iter()
                .flat_map(|b| &b.insts)
                .any(|i| matches!(i, Inst::Call(ci) if ci.target == CallTarget::Direct(0)))
        };
        assert!(has_call0(fns[1].as_ref().unwrap()), "depth-0 multi-caller must stay outlined in Round 2!");
        assert!(!has_call0(fns[2].as_ref().unwrap()), "VAL_FLAG_SPEC devirt site must inline in Round 2!");
        assert!(!has_call0(fns[3].as_ref().unwrap()), "hot-loop site must inline in Round 2!");
    }

    #[test]
    fn wave83_o1_oz_and_o3_round2_inlining_budgets() {
        // 1. `-O1` now enables fast tightly-capped Fat-LTO inlining + hot/cold layout.
        let o1_cfg = OptConfig::for_mode(1);
        assert!(o1_cfg.fat_lto_inline && o1_cfg.hot_cold_layout, "-O1 must enable fast Fat-LTO inline & layout");
        let b_o1 = InlineBudget::for_mode(1);
        let b_oz = InlineBudget::for_mode(6);
        let b_r2 = InlineBudget::for_mode_round2(3);

        let tiny = CalleeSummary { eligible: true, is_leaf: true, eff_cost: 8, total_insts: 8, ..Default::default() };
        assert!(should_inline(tiny, false, 10, 0, false, 1, 50, 0, false, false, &b_o1), "-O1 must inline tiny helper");
        assert!(should_inline(tiny, false, 10, 0, false, 1, 50, 0, false, false, &b_oz), "-Oz must inline 8-op wrapper");

        // 2. `-Oz` inlines single-caller internal 200-inst helpers (negative net code size after dead-strip!).
        let single_200 =
            CalleeSummary { eligible: true, is_leaf: false, eff_cost: 200, total_insts: 200, ..Default::default() };
        assert!(
            should_inline(single_200, true, 1, 0, false, 1, 100, 0, false, false, &b_oz),
            "-Oz must inline single-caller internal helper up to 260 cost"
        );
        assert!(
            !should_inline(single_200, false, 4, 0, false, 1, 100, 0, false, false, &b_oz),
            "-Oz must NOT inline 200-cost multi-caller helper"
        );

        // 3. Wave 94 surgical `-O3` Round-2 discipline: rejects unhinted depth-0 multi-caller bloat,
        //    while inlining: (a) `VAL_FLAG_SPEC` closure devirt (`<= 240`, tapered at `>= 500`/`>= 900`),
        //    (b) `loop_depth >= 1` (`<= 88`, +16 leaf, +24 nested), (c) tapered `#[inline]` hot helpers,
        //    and (d) tapered single-caller (`<= 100`)!
        let med_30 = CalleeSummary { eligible: true, is_leaf: true, eff_cost: 30, total_insts: 30, ..Default::default() };
        assert!(
            !should_inline(med_30, false, 5, 0, false, 1, 200, 1, false, false, &b_r2),
            "Round-2 -O3 must NOT inline depth-0 multi-caller 30-cost helper even with 1 const arg"
        );
        assert!(
            !should_inline(tiny, false, 5, 0, false, 1, 200, 0, false, false, &b_r2),
            "Round-2 -O3 must NOT inline unhinted depth-0 multi-caller tiny helper (Round-1 already ran!)"
        );
        let loop_88 =
            CalleeSummary { eligible: true, is_leaf: false, eff_cost: 88, total_insts: 88, ..Default::default() };
        let loop_100_nonleaf =
            CalleeSummary { eligible: true, is_leaf: false, eff_cost: 100, total_insts: 100, ..Default::default() };
        let loop_100_leaf =
            CalleeSummary { eligible: true, is_leaf: true, eff_cost: 100, total_insts: 100, ..Default::default() };
        assert!(
            should_inline(loop_88, false, 5, 1, false, 1, 200, 0, false, false, &b_r2),
            "88-cost helper must inline inside loop (depth >= 1, cap 88) in Round-2 -O3"
        );
        assert!(
            !should_inline(loop_100_nonleaf, false, 5, 1, false, 1, 200, 0, false, false, &b_r2),
            "100-cost non-leaf helper exceeds Wave 94 Round-2 depth-1 loop cap (88)"
        );
        assert!(
            should_inline(loop_100_leaf, false, 5, 1, false, 1, 200, 0, false, false, &b_r2),
            "100-cost leaf helper must inline inside depth-1 loop (cap 88 + 16 leaf bonus = 104) in Round-2 -O3"
        );
        assert!(
            should_inline(loop_100_nonleaf, false, 5, 2, false, 1, 200, 0, false, false, &b_r2),
            "100-cost helper must inline inside nested loop (depth >= 2, cap 88 + 24 = 112) in Round-2 -O3"
        );
        assert!(
            should_inline(loop_88, true, 1, 0, false, 1, 200, 0, false, false, &b_r2),
            "single-caller 88-cost helper must inline in Round-2 -O3"
        );

        // 4. Strict `-O1 < -O2 < -O3` monotonicity + Wave 94 `[4K..16K)` bloat tapering + leaf-loop/spec devirt!
        let b_o2 = InlineBudget::for_mode(2);
        let b_o3 = InlineBudget::for_mode(3);
        assert!(b_o2.max_caller_insts > b_o1.max_caller_insts && b_o3.max_caller_insts > b_o2.max_caller_insts);
        assert!(b_o2.max_inlines_per_caller > b_o1.max_inlines_per_caller && b_o3.max_inlines_per_caller > b_o2.max_inlines_per_caller);
        assert!(b_o2.hot_loop_max > b_o1.hot_loop_max && b_o3.hot_loop_max > b_o2.hot_loop_max);
        assert!(b_o2.single_caller_max > b_o1.single_caller_max && b_o3.single_caller_max > b_o2.single_caller_max);
        assert!(b_o2.spec_arg_bonus > b_o1.spec_arg_bonus && b_o3.spec_arg_bonus > b_o2.spec_arg_bonus);
        assert!(b_o3.max_caller_slot_bytes >= b_o2.max_caller_slot_bytes);
        assert!(b_o3.const_arg_bonus >= b_o2.const_arg_bonus);
        assert!(b_o3.stack_arg_bonus >= b_o2.stack_arg_bonus);
        let lock_shard = CalleeSummary {
            eligible: true,
            is_leaf: false,
            hint: FN_HINT_INLINE,
            eff_cost: 48,
            total_insts: 60,
            ..Default::default()
        };
        assert!(
            should_inline(lock_shard, false, 50, 0, false, 4, 1100, 0, false, true, &b_o3),
            "Sharded::lock_shard_by_index (cost=48, #[inline], call_cnt=50) MUST inline at -O3 R1!"
        );
        assert!(
            should_inline(lock_shard, false, 50, 0, false, 4, 1100, 0, false, true, &b_r2),
            "Sharded::lock_shard_by_index (cost=48, #[inline], call_cnt=50) MUST ALSO inline at -O3 R2!"
        );
        // Giant `stable_hash` (`caller_insts >= 800`) must taper 80-cost `#[inline]` helpers to prevent `[4K..16K)` bloat!
        let hash_stable_80 = CalleeSummary {
            eligible: true,
            is_leaf: false,
            hint: FN_HINT_INLINE,
            eff_cost: 80,
            total_insts: 90,
            ..Default::default()
        };
        assert!(
            should_inline(hash_stable_80, false, 12, 0, false, 3, 250, 0, false, false, &b_o3),
            "small (<400) caller must inline 80-cost #[inline] Option::decode helper!"
        );
        assert!(
            !should_inline(hash_stable_80, false, 12, 0, false, 20, 900, 0, false, false, &b_o3),
            "giant (>=800) stable_hash caller must taper 80-cost #[inline] helper to cap [4K..16K) bloat!"
        );
        // Wave 97B (`M7`): high-fanout depth-0 callee with large cold body (`eff_cost = 40`, `total_insts = 160`)
        // must NOT clone across 20 callers at depth 0 (while still inlining inside loops or with spec args)!
        let cold_heavy_callee = CalleeSummary {
            eligible: true,
            is_leaf: false,
            hint: FN_HINT_INLINE,
            eff_cost: 40,
            total_insts: 160,
            ..Default::default()
        };
        assert!(
            !should_inline(cold_heavy_callee, false, 20, 0, false, 4, 200, 0, false, false, &b_o3),
            "high-fanout depth-0 cold-heavy callee must not bloat __text at -O3 R1!"
        );
        assert!(
            !should_inline(cold_heavy_callee, false, 20, 0, false, 4, 200, 0, false, false, &b_r2),
            "high-fanout depth-0 cold-heavy callee must not bloat __text at -O3 R2!"
        );
        assert!(
            should_inline(cold_heavy_callee, false, 20, 1, false, 4, 200, 0, false, false, &b_o3),
            "hot-loop call site must still inline cold-heavy callee at -O3!"
        );
        assert!(
            should_inline(cold_heavy_callee, false, 20, 0, false, 4, 200, 0, true, false, &b_o3),
            "spec-arg devirt call site must still inline cold-heavy callee at -O3!"
        );
        // Compact `#[inline]` leaf loop (`DroplessArena::write_from_iter` `192B` ~ 45 ops) must inline into depth-0 caller!
        let arena_write_44 = CalleeSummary {
            eligible: true,
            is_leaf: true,
            has_loop: true,
            hint: FN_HINT_INLINE,
            eff_cost: 44,
            total_insts: 48,
            ..Default::default()
        };
        assert!(
            should_inline(arena_write_44, false, 6, 0, false, 3, 200, 0, false, false, &b_o3),
            "compact #[inline] leaf loop (DroplessArena::write_from_iter, cost=44) must inline at depth 0 in -O3!"
        );
        let cold_bloat_95 = CalleeSummary {
            eligible: true,
            is_leaf: false,
            hint: 0,
            eff_cost: 95,
            total_insts: 110,
            ..Default::default()
        };
        assert!(
            !should_inline(cold_bloat_95, false, 20, 0, false, 4, 1100, 1, false, true, &b_o3),
            "95-cost unhinted depth-0 multi-caller bloat in large caller must stay outlined at -O3!"
        );
        let probe_loop_260 = CalleeSummary {
            eligible: true,
            is_leaf: false,
            has_loop: true,
            hint: FN_HINT_INLINE,
            eff_cost: 260,
            total_insts: 280,
            ..Default::default()
        };
        assert!(
            should_inline(probe_loop_260, false, 8, 0, false, 4, 380, 2, true, false, &b_o3),
            "Wave 94: RawTableInner/try_fold loop (cost=260, VAL_FLAG_SPEC) MUST inline into <500-inst caller to devirtualize eq closure!"
        );
        assert!(
            !should_inline(probe_loop_260, false, 8, 0, false, 4, 950, 2, true, false, &b_o3),
            "Wave 94: giant (>=900) Map::fold caller must taper 260-cost spec callee to stop 24KiB explosion!"
        );
        assert!(
            !should_inline(probe_loop_260, false, 8, 0, false, 4, 380, 0, false, false, &b_o3),
            "260-cost non-spec loop in multi-call caller must stay outlined!"
        );
    }

    #[test]
    fn wave93_const_ordering_atomic_25branch_collapse_and_cgscc_cascade() {
        // Models the exact Wave 93 Gap #1 + Gap #4 cascade from `#2213`:
        // - fn 0 (`atomic_compare_exchange`, `FN_HINT_INLINE_ALWAYS`): 25-branch `Switch` over `(success*5 + failure)`
        //   (~260 raw ops, 27 blocks) where each branch executes an `AtomicCas` with a distinct ordering!
        // - fn 1 (`raw_mutex_lock`, `FN_HINT_INLINE`): calls `atomic_compare_exchange(ptr, 0, 1, Acquire=2, Relaxed=0)`
        //   and returns `ok` (has a local stack slot + ~15 ops).
        // - fn 2 (`sharded_lock`, `FN_HINT_INLINE`): calls `raw_mutex_lock(ptr)` inside a spin check!
        // - fn 3 (`intern_ty`): top-level caller calling `sharded_lock(ptr)`!
        // - fn 4 (`dynamic_ordering_caller`): calls `atomic_compare_exchange` with NON-constant runtime `Ordering` args
        //   (must NOT inline the 260-op un-folded body!).
        let mut m = empty_mod(5, 0);
        m.fn_hints = vec![FN_HINT_INLINE_ALWAYS, FN_HINT_INLINE, FN_HINT_INLINE, 0, 0];
        m.names = vec![
            "_ZN4core4sync6atomic23atomic_compare_exchangeE".into(),
            "_ZN11parking_lot9raw_mutex8RawMutex4lockE".into(),
            "_ZN21rustc_data_structures4sync7Sharded4lockE".into(),
            "_ZN12rustc_middle2ty13CtxtInterners9intern_tyE".into(),
            "_dynamic_ordering_caller".into(),
        ];

        // fn 0: 25-branch `atomic_compare_exchange(ptr, exp, des, succ, fail) -> i8` (~260 raw ops!)
        let mut f_cas = SsaFn::new(0, m.names[0].to_string());
        let b_ent = f_cas.new_block();
        let b_merge = f_cas.new_block();
        let b_trap = f_cas.new_block();
        let p_ptr = f_cas.new_val(Ty::Ptr);
        let p_exp = f_cas.new_val(Ty::I8);
        let p_des = f_cas.new_val(Ty::I8);
        let p_succ = f_cas.new_val(Ty::I8);
        let p_fail = f_cas.new_val(Ty::I8);
        f_cas.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, p_ptr),
            (AbiReg::Gpr(1), Ty::I8, p_exp),
            (AbiReg::Gpr(2), Ty::I8, p_des),
            (AbiReg::Gpr(3), Ty::I8, p_succ),
            (AbiReg::Gpr(4), Ty::I8, p_fail),
        ];
        let v_s5 = f_cas.new_val(Ty::I8);
        let v_key = f_cas.new_val(Ty::I8);
        f_cas.blocks[b_ent.index()].insts = vec![
            Inst::Param { dst: p_ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: p_exp, ty: Ty::I8, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: p_des, ty: Ty::I8, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: p_succ, ty: Ty::I8, reg: AbiReg::Gpr(3) },
            Inst::Param { dst: p_fail, ty: Ty::I8, reg: AbiReg::Gpr(4) },
            Inst::IntBinImm { dst: v_s5, ty: Ty::I8, op: IntBinOp::Mul, lhs: p_succ, imm: 5 },
            Inst::IntBin { dst: v_key, ty: Ty::I8, op: IntBinOp::Add, lhs: v_s5, rhs: p_fail },
        ];
        let mut cases = Vec::new();
        let mut phi_args = Vec::new();
        for s in 0..5u64 {
            for f in 0..5u64 {
                let cb = f_cas.new_block();
                let mut prev = p_exp;
                // Add 9 dummy ops per ordering arm (`25 * 10 = 250+` raw ops — well over raw threshold!).
                for pad in 0..9u64 {
                    let tmp = f_cas.new_val(Ty::I8);
                    f_cas.blocks[cb.index()].insts.push(Inst::IntBinImm {
                        dst: tmp,
                        ty: Ty::I8,
                        op: IntBinOp::Xor,
                        lhs: prev,
                        imm: if pad == 8 { 0 } else { 0 },
                    });
                    prev = tmp;
                }
                let old_v = f_cas.new_val(Ty::I8);
                let ok_v = f_cas.new_val(Ty::I8);
                let ord = match s {
                    0 => crate::ir::AtomicOrd::Relaxed,
                    1 => crate::ir::AtomicOrd::Release,
                    2 => crate::ir::AtomicOrd::Acquire,
                    _ => crate::ir::AtomicOrd::AcqRel,
                };
                f_cas.blocks[cb.index()].insts.push(Inst::AtomicCas {
                    dst_old: old_v,
                    dst_ok: ok_v,
                    ty: Ty::I8,
                    ptr: p_ptr,
                    expected: prev,
                    desired: p_des,
                    ord,
                });
                f_cas.blocks[cb.index()].term = Terminator::Jump(b_merge);
                cases.push((s * 5 + f, cb));
                phi_args.push((cb, ok_v));
            }
        }
        f_cas.blocks[b_ent.index()].term = Terminator::Switch { ty: Ty::I8, val: v_key, default: b_trap, cases };
        f_cas.blocks[b_trap.index()].term = Terminator::Trap;
        let phi_ok = f_cas.new_val(Ty::I8);
        f_cas.blocks[b_merge.index()].phis.push(Phi { dst: phi_ok, ty: Ty::I8, args: phi_args });
        f_cas.blocks[b_merge.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I8, phi_ok)]);

        // fn 1: `RawMutex::lock(ptr) -> i8` passes constant `Acquire(2), Relaxed(0)` to `atomic_compare_exchange`!
        let mut f_mutex = SsaFn::new(1, m.names[1].to_string());
        let mb = f_mutex.new_block();
        let mp = f_mutex.new_val(Ty::Ptr);
        let c0 = f_mutex.new_val(Ty::I8);
        let c1 = f_mutex.new_val(Ty::I8);
        let c_acq = f_mutex.new_val(Ty::I8);
        let c_rlx = f_mutex.new_val(Ty::I8);
        let m_ok = f_mutex.new_val(Ty::I8);
        f_mutex.params.push((AbiReg::Gpr(0), Ty::Ptr, mp));
        f_mutex.blocks[mb.index()].insts = vec![
            Inst::Param { dst: mp, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: c0, ty: Ty::I8, val: 0 },
            Inst::Const { dst: c1, ty: Ty::I8, val: 1 },
            Inst::Const { dst: c_acq, ty: Ty::I8, val: 2 },
            Inst::Const { dst: c_rlx, ty: Ty::I8, val: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0),
                args: vec![
                    (AbiReg::Gpr(0), Ty::Ptr, mp),
                    (AbiReg::Gpr(1), Ty::I8, c0),
                    (AbiReg::Gpr(2), Ty::I8, c1),
                    (AbiReg::Gpr(3), Ty::I8, c_acq),
                    (AbiReg::Gpr(4), Ty::I8, c_rlx),
                ],
                rets: vec![(AbiReg::Gpr(0), Ty::I8, m_ok)],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f_mutex.blocks[mb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I8, m_ok)]);

        // fn 2: `Sharded::lock(ptr) -> i8` calls `RawMutex::lock(ptr)`!
        let mut f_shard = SsaFn::new(2, m.names[2].to_string());
        let sb = f_shard.new_block();
        let sp = f_shard.new_val(Ty::Ptr);
        let s_ok = f_shard.new_val(Ty::I8);
        f_shard.params.push((AbiReg::Gpr(0), Ty::Ptr, sp));
        f_shard.blocks[sb.index()].insts = vec![
            Inst::Param { dst: sp, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, sp)],
                rets: vec![(AbiReg::Gpr(0), Ty::I8, s_ok)],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f_shard.blocks[sb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I8, s_ok)]);

        // fn 3: `intern_ty(ptr) -> i8` calls `Sharded::lock(ptr)`!
        let mut f_intern = SsaFn::new(3, m.names[3].to_string());
        let ib = f_intern.new_block();
        let ip = f_intern.new_val(Ty::Ptr);
        let i_ok = f_intern.new_val(Ty::I8);
        f_intern.params.push((AbiReg::Gpr(0), Ty::Ptr, ip));
        f_intern.blocks[ib.index()].insts = vec![
            Inst::Param { dst: ip, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, ip)],
                rets: vec![(AbiReg::Gpr(0), Ty::I8, i_ok)],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f_intern.blocks[ib.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I8, i_ok)]);

        // fn 4: `dynamic_ordering_caller` passes NON-constant `Ordering` args -> must NOT inline 260-op fn 0!
        let mut f_dyn = SsaFn::new(4, m.names[4].to_string());
        let db = f_dyn.new_block();
        let dp = f_dyn.new_val(Ty::Ptr);
        let de = f_dyn.new_val(Ty::I8);
        let dd = f_dyn.new_val(Ty::I8);
        let ds = f_dyn.new_val(Ty::I8);
        let df = f_dyn.new_val(Ty::I8);
        let dr = f_dyn.new_val(Ty::I8);
        f_dyn.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, dp),
            (AbiReg::Gpr(1), Ty::I8, de),
            (AbiReg::Gpr(2), Ty::I8, dd),
            (AbiReg::Gpr(3), Ty::I8, ds),
            (AbiReg::Gpr(4), Ty::I8, df),
        ];
        f_dyn.blocks[db.index()].insts = vec![
            Inst::Param { dst: dp, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: de, ty: Ty::I8, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: dd, ty: Ty::I8, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: ds, ty: Ty::I8, reg: AbiReg::Gpr(3) },
            Inst::Param { dst: df, ty: Ty::I8, reg: AbiReg::Gpr(4) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0),
                args: vec![
                    (AbiReg::Gpr(0), Ty::Ptr, dp),
                    (AbiReg::Gpr(1), Ty::I8, de),
                    (AbiReg::Gpr(2), Ty::I8, dd),
                    (AbiReg::Gpr(3), Ty::I8, ds),
                    (AbiReg::Gpr(4), Ty::I8, df),
                ],
                rets: vec![(AbiReg::Gpr(0), Ty::I8, dr)],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f_dyn.blocks[db.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I8, dr)]);

        let mut fns = vec![Some(f_cas), Some(f_mutex), Some(f_shard), Some(f_intern), Some(f_dyn)];
        let cgscc = CgsccCtx {
            vt_opt: None,
            rodata_opt: None,
            ro_data_opt: None,
            fn_attrs_opt: None,
            mem_ids: crate::mem_opt::MemImportIds::default(),
            opt_mode: 3,
            full_cgscc: true,
            skip_mem2reg: false,
            skip_sroa: false,
            skip_sccp: false,
            skip_gvn: false,
            skip_mem_opt: false,
        };
        let (inlined, _, cgscc_simp) = run_with_cgscc(&mut fns, &m, &OptConfig::for_mode(3), None, Some(&cgscc));
        assert_eq!(inlined, 3, "must inline all 3 levels (atomic -> mutex -> sharded -> intern_ty) and skip dynamic caller!");
        assert!(cgscc_simp[1] && cgscc_simp[2], "CGSCC must simplify intermediate levels 1 & 2 before higher levels cost them!");

        // Verify `RawMutex::lock` collapsed all 25 branches to 1 single `AtomicCas(Acquire)`!
        let mutex_f = fns[1].as_ref().unwrap();
        mutex_f.verify().expect("valid SSA after CGSCC atomic collapse");
        let mutex_cas: Vec<crate::ir::AtomicOrd> = mutex_f
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter_map(|i| match *i {
                Inst::AtomicCas { ord, .. } => Some(ord),
                _ => None,
            })
            .collect();
        assert_eq!(mutex_cas, vec![crate::ir::AtomicOrd::Acquire], "25-branch switch must collapse to single Acquire CAS!");
        assert_eq!(mutex_f.blocks.len(), 1, "collapsed RawMutex::lock must shrink to 1 single block!");

        // Verify `intern_ty` inlined ALL 3 levels with ZERO remaining calls and 1 single `AtomicCas(Acquire)`!
        let intern_f = fns[3].as_ref().unwrap();
        intern_f.verify().expect("valid SSA in intern_ty after 3-level CGSCC cascade");
        assert!(
            !intern_f.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, Inst::Call(_))),
            "intern_ty must have 0 remaining calls after 3-level CGSCC cascade!"
        );
        let intern_cas_cnt = intern_f
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|i| matches!(i, Inst::AtomicCas { ord: crate::ir::AtomicOrd::Acquire, .. }))
            .count();
        assert_eq!(intern_cas_cnt, 1, "intern_ty must directly execute 1 Acquire AtomicCas!");

        // Verify `dynamic_ordering_caller` did NOT inline the 260-op un-folded body!
        let dyn_f = fns[4].as_ref().unwrap();
        assert!(
            dyn_f.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, Inst::Call(ci) if ci.target == CallTarget::Direct(0))),
            "non-constant Ordering caller must NOT inline 260-op un-folded atomic_compare_exchange!"
        );
    }

    #[test]
    fn wave96_intra_scc_inlines_unwrap_or_else_and_closure_without_cycle() {
        // Models the exact Wave 95 mutual-recursion SCC discovered in `rustc-main`:
        //   fn 0 (`SpanData::decode`) -> fn 1 (`Option<SyntaxContext>::unwrap_or_else`, 12i, #[inline])
        //     -> fn 2 (`SpanData::decode::{closure}`, 4i, #[inline])
        //     -> fn 3 (`decode_syntax_context`, 220i, non-compact)
        //     -> fn 0 (`SpanData::decode`)!
        // Bounded intra-SCC inlining MUST inline fn 1 + fn 2 into fn 0 so fn 0 calls fn 3 directly,
        // without ever unrolling fn 3 or creating an infinite cycle!
        let mut m = empty_mod(4, 0);
        m.names = vec![
            "SpanData::decode".into(),
            "Option::unwrap_or_else".into(),
            "SpanData::decode::closure".into(),
            "decode_syntax_context".into(),
        ];
        m.fn_hints = vec![0, FN_HINT_INLINE, FN_HINT_INLINE, 0];

        // fn 0: SpanData::decode(d, tag) -> calls fn 1(d, tag)
        let mut f0 = SsaFn::new(0, m.names[0].to_string());
        let b0 = f0.new_block();
        let p0 = f0.new_val(Ty::I64);
        let p1 = f0.new_val(Ty::I64);
        let r0 = f0.new_val(Ty::I64);
        f0.params = vec![(AbiReg::Gpr(0), Ty::I64, p0), (AbiReg::Gpr(1), Ty::I64, p1)];
        f0.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p0, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: p1, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::I64, p0), (AbiReg::Gpr(1), Ty::I64, p1)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r0)],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f0.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r0)]);

        // fn 1: Option::unwrap_or_else(d, opt) -> if opt != 0 { opt } else { fn 2(d) }
        let mut f1 = SsaFn::new(1, m.names[1].to_string());
        let b1_e = f1.new_block();
        let b1_none = f1.new_block();
        let b1_ret = f1.new_block();
        let u_d = f1.new_val(Ty::I64);
        let u_opt = f1.new_val(Ty::I64);
        let u_z = f1.new_val(Ty::I64);
        let u_call = f1.new_val(Ty::I64);
        let u_phi = f1.new_val(Ty::I64);
        f1.params = vec![(AbiReg::Gpr(0), Ty::I64, u_d), (AbiReg::Gpr(1), Ty::I64, u_opt)];
        f1.blocks[b1_e.index()].insts = vec![
            Inst::Param { dst: u_d, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: u_opt, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: u_z, ty: Ty::I64, val: 0 },
        ];
        f1.blocks[b1_e.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: crate::ir::ICmpOp::Eq,
            lhs: u_opt,
            rhs: u_z,
            then_bb: b1_none,
            else_bb: b1_ret,
        };
        f1.blocks[b1_none.index()].insts = vec![Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(2),
            args: vec![(AbiReg::Gpr(0), Ty::I64, u_d)],
            rets: vec![(AbiReg::Gpr(0), Ty::I64, u_call)],
            lpad: None,
            lpad_catch: false,
        }))];
        f1.blocks[b1_none.index()].term = Terminator::Jump(b1_ret);
        f1.blocks[b1_ret.index()].phis = vec![Phi {
            dst: u_phi,
            ty: Ty::I64,
            args: vec![(b1_e, u_opt), (b1_none, u_call)],
        }];
        f1.blocks[b1_ret.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, u_phi)]);

        // fn 2: tiny 4-op closure(d) -> tail-calls fn 3(d)
        let mut f2 = SsaFn::new(2, m.names[2].to_string());
        let b2 = f2.new_block();
        let c_d = f2.new_val(Ty::I64);
        let c_r = f2.new_val(Ty::I64);
        f2.params = vec![(AbiReg::Gpr(0), Ty::I64, c_d)];
        f2.blocks[b2.index()].insts = vec![
            Inst::Param { dst: c_d, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(3),
                args: vec![(AbiReg::Gpr(0), Ty::I64, c_d)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, c_r)],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f2.blocks[b2.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c_r)]);

        // fn 3: large 220-op decode_syntax_context(d) -> calls fn 0(d, acc) (closes the SCC!)
        let mut f3 = SsaFn::new(3, m.names[3].to_string());
        let b3 = f3.new_block();
        let d_p = f3.new_val(Ty::I64);
        f3.params = vec![(AbiReg::Gpr(0), Ty::I64, d_p)];
        f3.blocks[b3.index()].insts.push(Inst::Param { dst: d_p, ty: Ty::I64, reg: AbiReg::Gpr(0) });
        let mut cur = d_p;
        for i in 0..220u64 {
            let nxt = f3.new_val(Ty::I64);
            f3.blocks[b3.index()].insts.push(Inst::IntBinImm {
                dst: nxt,
                ty: Ty::I64,
                op: crate::ir::IntBinOp::Add,
                lhs: cur,
                imm: (i & 7) + 1,
            });
            cur = nxt;
        }
        let d_r = f3.new_val(Ty::I64);
        f3.blocks[b3.index()].insts.push(Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(0),
            args: vec![(AbiReg::Gpr(0), Ty::I64, d_p), (AbiReg::Gpr(1), Ty::I64, cur)],
            rets: vec![(AbiReg::Gpr(0), Ty::I64, d_r)],
            lpad: None,
            lpad_catch: false,
        })));
        f3.blocks[b3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, d_r)]);

        let mut fns = vec![Some(f0), Some(f1), Some(f2), Some(f3)];
        let inlined = run(&mut fns, &m, &OptConfig::for_mode(3));
        assert!(inlined >= 2, "must inline both unwrap_or_else and closure inside the SCC! got {inlined}");
        for f in fns.iter().flatten() {
            f.verify().expect("valid SSA after bounded intra-SCC inlining");
        }
        let span_f = fns[0].as_ref().unwrap();
        let span_targets: Vec<u32> = span_f
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter_map(|i| match i {
                Inst::Call(ci) => match ci.target {
                    CallTarget::Direct(c) => Some(c),
                    _ => None,
                },
                _ => None,
            })
            .collect();
        assert_eq!(
            span_targets,
            vec![3],
            "SpanData::decode must inline unwrap_or_else + closure and call decode_syntax_context directly!"
        );
    }

    #[test]
    fn wave96_cold_discount_thin_wrapper_and_loop_bypass_inlining() {
        // 1. Exact v0 mangled cold rustc/std symbols must be classified cold!
        for sym in [
            "__RNvMNtCs5VpiG22lsbs_15rustc_serialize6opaqueNtB2_10MemDecoder17decoder_exhausted",
            "__RNvNtC4core9panicking5panic",
            "__RNvNtNtC3std6thread5local18panic_access_error",
            "__RNvNvMNtNtCsaesaZtS9uaZ_21rustc_data_structures4sync4lockINtB4_4LockpE11lock_assume9lock_held",
            "__RINvCshEbbCWQk7ZO_11rustc_arena7outlineNCfooE",
            "__RINvCsaesaZtS9uaZ_21rustc_data_structures7outlineNCbarE",
        ] {
            assert!(is_cold_symbol_name(sym), "expected cold symbol classification for {sym}");
        }

        // 2. Thin-wrapper single-caller (`CtxtInterners::intern_ty` 9i -> `Sharded::intern` 280i):
        //    MUST inline at -O2, -O3 R1, -O3 R2, -Oz, while staying outlined at -O1!
        let sharded_intern = CalleeSummary {
            eligible: true,
            is_leaf: false,
            has_loop: true,
            eff_cost: 280,
            total_insts: 340,
            ..Default::default()
        };
        let b_o1 = InlineBudget::for_mode(1);
        let b_o2 = InlineBudget::for_mode(2);
        let b_o3 = InlineBudget::for_mode(3);
        let b_r2 = InlineBudget::for_mode_round2(3);
        let b_oz = InlineBudget::for_mode(6);
        assert!(
            !should_inline(sharded_intern, true, 1, 0, false, 1, 9, 0, false, false, &b_o1),
            "-O1 must stay conservative on 280-op single-caller thin wrapper!"
        );
        for (label, b) in [("-O2", &b_o2), ("-O3 R1", &b_o3), ("-O3 R2", &b_r2), ("-Oz", &b_oz)] {
            assert!(
                should_inline(sharded_intern, true, 1, 0, false, 1, 9, 0, false, false, b),
                "{label} must inline sole 280-op Sharded::intern into 9-op thin wrapper intern_ty!"
            );
        }

        // 3. Pure-integer stack-arg leaf loop (`Size::hash_slice`, eff_cost=24) & LEB128 bypass loop
        //    (`Option<DefId>::decode`, has_loop_bypass=true, eff_cost=48) MUST inline in multi-call caller,
        //    while FP/NEON loop (`has_vec_or_fp=true`) MUST stay protected!
        let size_hash_slice = CalleeSummary {
            eligible: true,
            is_leaf: true,
            has_loop: true,
            has_vec_or_fp: false,
            eff_cost: 24,
            total_insts: 28,
            ..Default::default()
        };
        assert!(
            should_inline(size_hash_slice, false, 4, 0, false, 5, 220, 0, false, true, &b_o3),
            "Size::hash_slice (non-FP leaf loop with &mut FxHasher stack arg) must inline into mk_type_list!"
        );
        let fp_loop = CalleeSummary { has_vec_or_fp: true, ..size_hash_slice };
        assert!(
            !should_inline(fp_loop, false, 4, 0, false, 5, 220, 0, false, true, &b_o3),
            "FP/NEON loop kernel must remain protected from multi-call caller spilling!"
        );
        let opt_defid_decode = CalleeSummary {
            eligible: true,
            is_leaf: true,
            has_loop: true,
            has_loop_bypass: true,
            has_vec_or_fp: false,
            eff_cost: 48,
            total_insts: 60,
            ..Default::default()
        };
        assert!(
            should_inline(opt_defid_decode, false, 3, 0, false, 4, 240, 0, false, false, &b_o3),
            "Option<DefId>::decode (non-FP loop bypassed by 1-byte/None fast path) must inline!"
        );

        // 4. Verify `fn_hot_loop_info` detects `has_loop_bypass == true` on LEB128-style CFG
        //    and `has_loop_bypass == false` on mandatory loop CFG!
        let mut f_leb = SsaFn::new(0, "leb_decode".into());
        let b_ent = f_leb.new_block();
        let b_hdr = f_leb.new_block();
        let b_ret = f_leb.new_block();
        let v_x = f_leb.new_val(Ty::I64);
        let v_z = f_leb.new_val(Ty::I64);
        let v_i = f_leb.new_val(Ty::I64);
        let v_i1 = f_leb.new_val(Ty::I64);
        let v_out = f_leb.new_val(Ty::I64);
        f_leb.params = vec![(AbiReg::Gpr(0), Ty::I64, v_x)];
        f_leb.blocks[b_ent.index()].insts = vec![
            Inst::Param { dst: v_x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: v_z, ty: Ty::I64, val: 128 },
        ];
        f_leb.blocks[b_ent.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: crate::ir::ICmpOp::ULt,
            lhs: v_x,
            rhs: v_z,
            then_bb: b_ret,
            else_bb: b_hdr,
        };
        f_leb.blocks[b_hdr.index()].phis = vec![Phi { dst: v_i, ty: Ty::I64, args: vec![(b_ent, v_x), (b_hdr, v_i1)] }];
        f_leb.blocks[b_hdr.index()].insts = vec![Inst::IntBinImm {
            dst: v_i1,
            ty: Ty::I64,
            op: crate::ir::IntBinOp::Sub,
            lhs: v_i,
            imm: 1,
        }];
        f_leb.blocks[b_hdr.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: crate::ir::ICmpOp::UGt,
            lhs: v_i1,
            rhs: v_z,
            then_bb: b_hdr,
            else_bb: b_ret,
        };
        f_leb.blocks[b_ret.index()].phis = vec![Phi { dst: v_out, ty: Ty::I64, args: vec![(b_ent, v_x), (b_hdr, v_i1)] }];
        f_leb.blocks[b_ret.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, v_out)]);
        let sum_leb = summarize_callee(&f_leb, 0, &[], &[]);
        assert!(sum_leb.has_loop && sum_leb.has_loop_bypass && !sum_leb.has_vec_or_fp);
    }

    #[test]
    fn wave98_fast_bypass_decoder_inlines_and_callee_readonly_never_leaks() {
        // 1. High-fanout `Option<DefId>::decode` (`336B` ~ 120 raw insts, `eff_cost = 64`, `has_loop_bypass = true`,
        //    `call_cnt = 24`, `!is_leaf`) MUST inline into `< 400`-inst callers at `-O3` & Round-2,
        //    while remaining blocked in giant `>= 400`-inst callers and at `-O1`!
        let b_o1 = InlineBudget::for_mode(1);
        let b_o3 = InlineBudget::for_mode(3);
        let b_r2 = InlineBudget::for_mode_round2(3);
        let opt_defid_decode_hi = CalleeSummary {
            eligible: true,
            is_leaf: false,
            has_loop: true,
            has_loop_bypass: true,
            has_vec_or_fp: false,
            eff_cost: 64,
            total_insts: 120,
            ..Default::default()
        };
        assert!(
            should_inline(opt_defid_decode_hi, false, 24, 0, false, 4, 240, 0, false, false, &b_o3),
            "high-fanout Option<DefId>::decode must inline into <400-inst caller at -O3"
        );
        assert!(
            should_inline(opt_defid_decode_hi, false, 24, 0, false, 4, 240, 0, false, false, &b_r2),
            "high-fanout Option<DefId>::decode must inline into <400-inst caller in Round-2"
        );
        assert!(
            !should_inline(opt_defid_decode_hi, false, 24, 0, false, 4, 500, 0, false, false, &b_o3),
            "high-fanout Option<DefId>::decode must NOT bloat >=400-inst giant caller at -O3"
        );
        assert!(
            !should_inline(opt_defid_decode_hi, false, 24, 0, false, 4, 240, 0, false, false, &b_o1),
            "Option<DefId>::decode must stay out-of-line at -O1"
        );

        // 2. Negative soundness test: inlining a `PARAM_READONLY` callee `read_ref(&u64)` into a caller
        //    that mutates its own param `p: &mut u64` between two calls MUST NOT leak `param_readonly`
        //    onto `caller`'s param `p`!
        let mut callee = SsaFn::new(1, "read_ref".into());
        let cb0 = callee.new_block();
        let cx = callee.new_val(Ty::Ptr);
        let cv = callee.new_val(Ty::I64);
        callee.params = vec![(AbiReg::Gpr(0), Ty::Ptr, cx)];
        callee.param_readonly.insert(cx);
        callee.param_noalias.insert(cx);
        callee.blocks[cb0.index()].insts = vec![
            Inst::Param { dst: cx, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Load { dst: cv, ty: Ty::I64, ptr: cx, off: 0 },
        ];
        callee.blocks[cb0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, cv)]);
        callee.verify().unwrap();

        let mut caller = SsaFn::new(0, "mutate_between_calls".into());
        let b0 = caller.new_block();
        let p = caller.new_val(Ty::Ptr);
        let c99 = caller.new_val(Ty::I64);
        let r1 = caller.new_val(Ty::I64);
        let r2 = caller.new_val(Ty::I64);
        let sum = caller.new_val(Ty::I64);
        caller.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p)];
        caller.param_noalias.insert(p); // `&mut u64` — NOT `param_readonly`!
        caller.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: c99, ty: Ty::I64, val: 99 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r1)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Store { ty: Ty::I64, ptr: p, off: 0, val: c99 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r2)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: r1, rhs: r2 },
        ];
        caller.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);
        caller.verify().unwrap();

        let mut fns = vec![Some(caller), Some(callee)];
        let ctx = concorde_gpu::MetalContext::host_only();
        let m_empty = concorde_codegen::ir::ModuleBuf::new(
            &ctx,
            concorde_codegen::ir::Caps { ops: 16, funcs: 2, blocks: 4 },
        )
        .unwrap();
        let cfg = OptConfig::for_mode(3);
        run(&mut fns, &m_empty, &cfg);
        let caller_opt = fns[0].as_mut().unwrap();
        assert!(
            !caller_opt.param_readonly.contains(p),
            "callee PARAM_READONLY MUST NEVER leak onto caller's mutable param!"
        );
        crate::mem_opt::run(caller_opt);
        crate::gvn::run(caller_opt, 3);
        caller_opt.verify().unwrap();

        // After inlining + mem_opt + gvn: `r1` loads old `*p`, `Store(p, 99)` writes 99, `r2` forwards to `99`
        // (NOT to `r1`!), so return MUST be `old + 99` (verified live on ARM64)!
        #[cfg(target_arch = "aarch64")]
        {
            use concorde_codegen::builder::FuncBuilder;
            use concorde_codegen::ir::{Caps, ModuleBuf};
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::opcodes::{OP_RET, TY_I8};
            use concorde_codegen::patch::sym_hash;
            use concorde_gpu::MetalContext;

            let nf = crate::emit_a64::compile_fn(caller_opt).expect("compile mutate_between_calls");
            let ctx = MetalContext::host_only();
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 32, funcs: 1, blocks: 4 }).unwrap();
            let fid = m.declare_func();
            let mut fb = FuncBuilder::new(&mut m, fid, 0);
            fb.op(OP_RET, TY_I8, 0, 0, 0, 0);
            fb.finish();
            m.names = vec!["_w98_inline_noleak".into()];
            m.native_fns = vec![Some(nf)];
            let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).unwrap();

            let mut val: u64 = 10;
            let got = jit.call_i64(sym_hash("_w98_inline_noleak"), (&mut val as *mut u64) as i64, 0).unwrap();
            assert_eq!(got, 10 + 99, "inlined PARAM_READONLY callee must NOT prevent caller from observing Store(p, 99)!");
            assert_eq!(val, 99);
        }
    }

    #[test]
    fn wave98_transmuted_foreign_shim_objc_msgsend_never_inlines_and_drops_args() {
        // Exact `#2322` regression: `extern "C-unwind" { fn objc_msgSend(); }` lowers as a 0-param
        // trampoline (`Call(Ext)` or `TailCall(Ext)`). When devirtualized from an immutable static via
        // `immut_data_items` and invoked with 4 transmuted args `(cmd, sel, event, value)`, `inline.rs`
        // MUST NOT inline the shim (which would silently drop all 4 args!).
        let mut shim_call = SsaFn::new(1, "objc_msgSend_call".into());
        let sb1 = shim_call.new_block();
        shim_call.blocks[sb1.index()].insts = vec![Inst::Call(Box::new(CallInfo {
            target: CallTarget::Ext(0),
            args: vec![],
            rets: vec![],
            lpad: None,
            lpad_catch: false,
        }))];
        shim_call.blocks[sb1.index()].term = Terminator::Ret(vec![]);
        shim_call.verify().unwrap();

        let mut shim_tail = SsaFn::new(2, "objc_msgSend_tail".into());
        let sb2 = shim_tail.new_block();
        shim_tail.blocks[sb2.index()].term = Terminator::TailCall { target: CallTarget::Ext(0), args: vec![] };
        shim_tail.verify().unwrap();

        let mut caller = SsaFn::new(0, "begin_batch".into());
        let b0 = caller.new_block();
        let a0 = caller.new_val(Ty::Ptr);
        let a1 = caller.new_val(Ty::Ptr);
        let a2 = caller.new_val(Ty::Ptr);
        let a3 = caller.new_val(Ty::I64);
        let r0 = caller.new_val(Ty::Ptr);
        caller.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, a0),
            (AbiReg::Gpr(1), Ty::Ptr, a1),
            (AbiReg::Gpr(2), Ty::Ptr, a2),
            (AbiReg::Gpr(3), Ty::I64, a3),
        ];
        caller.blocks[b0.index()].insts = vec![
            Inst::Param { dst: a0, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: a1, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: a2, ty: Ty::Ptr, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: a3, ty: Ty::I64, reg: AbiReg::Gpr(3) },
            // Void 4-arg call to 0-param `Call(Ext)` shim:
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![
                    (AbiReg::Gpr(0), Ty::Ptr, a0),
                    (AbiReg::Gpr(1), Ty::Ptr, a1),
                    (AbiReg::Gpr(2), Ty::Ptr, a2),
                    (AbiReg::Gpr(3), Ty::I64, a3),
                ],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
            // Non-void 4-arg call to 0-param `TailCall(Ext)` shim:
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![
                    (AbiReg::Gpr(0), Ty::Ptr, a0),
                    (AbiReg::Gpr(1), Ty::Ptr, a1),
                    (AbiReg::Gpr(2), Ty::Ptr, a2),
                    (AbiReg::Gpr(3), Ty::I64, a3),
                ],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, r0)],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        caller.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, r0)]);
        caller.verify().unwrap();

        let mut fns = vec![Some(caller), Some(shim_call), Some(shim_tail)];
        let ctx = concorde_gpu::MetalContext::host_only();
        let m_empty = concorde_codegen::ir::ModuleBuf::new(
            &ctx,
            concorde_codegen::ir::Caps { ops: 16, funcs: 3, blocks: 4 },
        )
        .unwrap();
        let cfg = OptConfig::for_mode(3);
        run(&mut fns, &m_empty, &cfg);

        let caller_opt = fns[0].as_ref().unwrap();
        caller_opt.verify().unwrap();
        let calls: Vec<&CallInfo> = caller_opt.blocks[0]
            .insts
            .iter()
            .filter_map(|i| match i {
                Inst::Call(ci) => Some(ci.as_ref()),
                _ => None,
            })
            .collect();
        assert_eq!(calls.len(), 2, "both foreign shim calls must stay out-of-line: {calls:?}");
        assert!(matches!(calls[0].target, CallTarget::Direct(1)) && calls[0].args.len() == 4);
        assert!(matches!(calls[1].target, CallTarget::Direct(2)) && calls[1].args.len() == 4);
    }

    #[test]
    fn wave100_inlines_rdl_alloc_and_rdl_dealloc_to_direct_malloc_free() {
        // `#2364`/`#2365` Priority #1: `__rdl_alloc(size, 4)` + `__rdl_dealloc(ptr, size, 4)` MUST inline at `-O3`
        // so callers emit direct `bl _malloc` / `bl _free` (preserving exact per-callsite `lr` for `xzone`!).
        let mut f_alloc = SsaFn::new(1, "__RNvC7___rustc11___rdl_alloc".into());
        let ab0 = f_alloc.new_block();
        let ab_chk2 = f_alloc.new_block();
        let ab_fast = f_alloc.new_block();
        let ab_slow = f_alloc.new_block();
        let a_sz = f_alloc.new_val(Ty::I64);
        let a_al = f_alloc.new_val(Ty::I64);
        let a_p1 = f_alloc.new_val(Ty::Ptr);
        let a_p2 = f_alloc.new_val(Ty::Ptr);
        f_alloc.params = vec![(AbiReg::Gpr(0), Ty::I64, a_sz), (AbiReg::Gpr(1), Ty::I64, a_al)];
        f_alloc.blocks[ab0.index()].insts = vec![
            Inst::Param { dst: a_sz, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: a_al, ty: Ty::I64, reg: AbiReg::Gpr(1) },
        ];
        f_alloc.blocks[ab0.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64, op: crate::ir::ICmpOp::ULe, lhs: a_al, imm: 16, then_bb: ab_chk2, else_bb: ab_slow,
        };
        f_alloc.blocks[ab_chk2.index()].term = Terminator::BrICmp {
            ty: Ty::I64, op: crate::ir::ICmpOp::ULe, lhs: a_al, rhs: a_sz, then_bb: ab_fast, else_bb: ab_slow,
        };
        f_alloc.blocks[ab_fast.index()].insts = vec![Inst::Call(Box::new(CallInfo {
            target: CallTarget::Ext(0),
            args: vec![(AbiReg::Gpr(0), Ty::I64, a_sz)],
            rets: vec![(AbiReg::Gpr(0), Ty::Ptr, a_p1)],
            lpad: None,
            lpad_catch: false,
        }))];
        f_alloc.blocks[ab_fast.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, a_p1)]);
        f_alloc.blocks[ab_slow.index()].insts = vec![Inst::Call(Box::new(CallInfo {
            target: CallTarget::Ext(1),
            args: vec![(AbiReg::Gpr(0), Ty::I64, a_sz), (AbiReg::Gpr(1), Ty::I64, a_al)],
            rets: vec![(AbiReg::Gpr(0), Ty::Ptr, a_p2)],
            lpad: None,
            lpad_catch: false,
        }))];
        f_alloc.blocks[ab_slow.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, a_p2)]);
        f_alloc.verify().unwrap();

        let mut f_dealloc = SsaFn::new(2, "__RNvC7___rustc13___rdl_dealloc".into());
        let db0 = f_dealloc.new_block();
        let d_ptr = f_dealloc.new_val(Ty::Ptr);
        let d_sz = f_dealloc.new_val(Ty::I64);
        let d_al = f_dealloc.new_val(Ty::I64);
        f_dealloc.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, d_ptr),
            (AbiReg::Gpr(1), Ty::I64, d_sz),
            (AbiReg::Gpr(2), Ty::I64, d_al),
        ];
        f_dealloc.blocks[db0.index()].insts = vec![
            Inst::Param { dst: d_ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: d_sz, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: d_al, ty: Ty::I64, reg: AbiReg::Gpr(2) },
        ];
        f_dealloc.blocks[db0.index()].term = Terminator::TailCall {
            target: CallTarget::Ext(2),
            args: vec![(AbiReg::Gpr(0), Ty::Ptr, d_ptr)],
        };
        f_dealloc.verify().unwrap();

        let mut caller = SsaFn::new(0, "_w100_alloc_caller".into());
        let cb0 = caller.new_block();
        let cb1 = caller.new_block();
        let cb_z = caller.new_block();
        let n = caller.new_val(Ty::I64);
        let sz = caller.new_val(Ty::I64);
        let al = caller.new_val(Ty::I64);
        let ptr = caller.new_val(Ty::Ptr);
        caller.params = vec![(AbiReg::Gpr(0), Ty::I64, n)];
        caller.blocks[cb0.index()].insts = vec![
            Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::IntBinImm { dst: sz, ty: Ty::I64, op: crate::ir::IntBinOp::Shl, lhs: n, imm: 2 },
        ];
        caller.blocks[cb0.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64, op: crate::ir::ICmpOp::Eq, lhs: sz, imm: 0, then_bb: cb_z, else_bb: cb1,
        };
        caller.blocks[cb1.index()].insts = vec![
            Inst::Const { dst: al, ty: Ty::I64, val: 4 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::I64, sz), (AbiReg::Gpr(1), Ty::I64, al)],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, ptr)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, ptr), (AbiReg::Gpr(1), Ty::I64, sz), (AbiReg::Gpr(2), Ty::I64, al)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        caller.blocks[cb1.index()].term = Terminator::Ret(vec![]);
        caller.blocks[cb_z.index()].term = Terminator::Ret(vec![]);
        caller.verify().unwrap();

        let mut fns = vec![Some(caller), Some(f_alloc), Some(f_dealloc)];
        let ctx = concorde_gpu::MetalContext::host_only();
        let mut m = concorde_codegen::ir::ModuleBuf::new(
            &ctx,
            concorde_codegen::ir::Caps { ops: 16, funcs: 3, blocks: 8 },
        )
        .unwrap();
        m.imports = vec!["_malloc".into(), "_posix_memalign".into(), "_free".into()];
        let cfg = OptConfig::for_mode(3);
        let inl = run(&mut fns, &m, &cfg);
        assert_eq!(inl, 2, "both __rdl_alloc and __rdl_dealloc must inline!");

        let c = fns[0].as_mut().unwrap();
        crate::sccp::run(c);
        crate::gvn::run(c, 3);
        c.verify().unwrap();
        let ext_targets: Vec<u32> = c.blocks.iter().flat_map(|b| &b.insts).filter_map(|i| match i {
            Inst::Call(ci) => match ci.target { CallTarget::Ext(e) => Some(e), _ => None },
            _ => None,
        }).collect();
        assert!(ext_targets.contains(&0), "direct _malloc call must be present: {ext_targets:?}");
        assert!(ext_targets.contains(&2), "direct _free call must be present: {ext_targets:?}");
        assert!(!ext_targets.contains(&1), "slow _posix_memalign must fold completely away: {}", crate::dump::text(c));
    }

    #[test]
    fn wave101_alloc_grow_cold_caller_table_entry_decoder_and_lpad_guards() {
        assert_eq!(rust_alloc_wrapper_kind("__RNvC7___rustc11___rdl_alloc"), 1);
        assert_eq!(rust_alloc_wrapper_kind("__RNvMNtC5alloc5allocNtB2_6Global18alloc_impl_runtime"), 2);
        assert_eq!(rust_alloc_wrapper_kind("__RNvMNtC5alloc5allocNtB2_6Global17grow_impl_runtime"), 2);
        assert_eq!(
            rust_alloc_wrapper_kind("__RINvMNtC9hashbrown3rawNtB3_13RawTableInner17new_uninitializedNtNtC5alloc5alloc6GlobalE"),
            3
        );
        assert!(is_alloc_grow_caller_name("__RINvMNtC9hashbrown3rawNtB3_8RawTable14reserve_rehashE"));
        assert!(is_alloc_grow_caller_name("__RINvMNtC9hashbrown3rawNtB3_13RawTableInner12resize_innerE"));
        assert!(is_alloc_grow_caller_name("__RNvMNtC5alloc7raw_vecNtB2_11RawVecInner11finish_grow"));

        // Policy unit checks at `-O3`:
        let b3 = InlineBudget::for_mode(3);
        let b3_r2 = InlineBudget::for_mode_round2(3);

        // 1. Single-caller 1-lpad stack-arg `Arena::alloc_from_iter::<SmallVec>` MUST inline into `into_generic_args`!
        let sum_alloc_from_iter = CalleeSummary {
            eligible: true,
            is_leaf: false,
            has_loop: true,
            has_lpad: true,
            n_lpad_blks: 1,
            hint: FN_HINT_INLINE,
            eff_cost: 145,
            total_insts: 190,
            ..Default::default()
        };
        assert!(
            should_inline_with_raw(sum_alloc_from_iter, 190, true, 1, 0, false, 4, 150, 0, false, true, &b3),
            "single-caller 1-lpad Arena::alloc_from_iter must inline into into_generic_args!"
        );

        // 2. 6-lpad loop `SortedIndexMultiMap::from_iter` MUST NOT inline into multi-call `associated_items`!
        let sum_from_iter = CalleeSummary {
            eligible: true,
            is_leaf: false,
            has_loop: true,
            has_lpad: true,
            n_lpad_blks: 6,
            hint: FN_HINT_INLINE,
            eff_cost: 140,
            total_insts: 210,
            ..Default::default()
        };
        assert!(
            !should_inline_with_raw(sum_from_iter, 210, true, 1, 0, false, 4, 120, 0, false, true, &b3),
            "6-lpad loop SortedIndexMultiMap::from_iter must NOT bloat associated_items!"
        );

        // 3. Multi-caller 2+-lpad `SpanLowerer::lower` (`call_cnt = 2, raw = 145`) MUST NOT bloat non-wrapper callers
        //    in Round 1 OR Round 2, while 2-lpad `Sharded::intern_ref` (`call_cnt = 2`) MUST STILL inline into thin
        //    `mk_args` (`caller = 20`)!
        let sum_span_lower = CalleeSummary {
            eligible: true,
            is_leaf: false,
            has_loop: false,
            has_lpad: true,
            n_lpad_blks: 2,
            hint: FN_HINT_INLINE,
            eff_cost: 70,
            total_insts: 145,
            ..Default::default()
        };
        assert!(
            !should_inline_with_raw(sum_span_lower, 145, false, 2, 0, false, 3, 120, 0, false, true, &b3),
            "multi-caller 2-lpad SpanLowerer::lower must NOT bloat pat_ident_binding_mode in R1!"
        );
        assert!(
            !should_inline_with_raw(sum_span_lower, 145, false, 2, 0, false, 3, 120, 0, false, true, &b3_r2),
            "multi-caller 2-lpad SpanLowerer::lower must NOT bloat pat_ident_binding_mode in R2!"
        );
        let sum_intern_ref = CalleeSummary {
            eligible: true,
            is_leaf: false,
            has_loop: true,
            has_lpad: true,
            n_lpad_blks: 2,
            hint: FN_HINT_INLINE,
            eff_cost: 90,
            total_insts: 185,
            ..Default::default()
        };
        assert!(
            should_inline_with_raw(sum_intern_ref, 185, false, 2, 0, false, 1, 20, 0, false, true, &b3),
            "2-lpad Sharded::intern_ref must STILL inline into thin mk_args / mk_type_list!"
        );

        // 4. Leaf `Option<DefId>::decode` (`has_loop_bypass`, `eff_cost = 110`, `raw = 155`) MUST inline into
        //    `< 1200`-inst callers (`ExpnData::decode`, `generics_of`, `explicit_clauses_of`) at `-O3`!
        let sum_opt_defid = CalleeSummary {
            eligible: true,
            is_leaf: true,
            has_loop: true,
            has_loop_bypass: true,
            has_lpad: false,
            eff_cost: 110,
            total_insts: 155,
            ..Default::default()
        };
        assert!(
            should_inline_with_raw(sum_opt_defid, 155, false, 40, 0, false, 3, 950, 0, false, false, &b3),
            "Option<DefId>::decode leaf decoder (eff_cost=110) must inline into 950-inst ExpnData::decode at -O3!"
        );

        // 5. Round-2 devirtualized `call_cnt <= 3` (`is_single_caller == false` due to dead vtable or 2 probe loops!)
        //    non-lpad loop-inner `eq` closure (`eff_cost = 240`, `raw = 310`, `has_loop = true`, sibling calls!)
        //    MUST inline into `intern_predicate` (`caller = 720`), AND `RawTableInner::resize_inner` (`call_cnt = 25`,
        //    `n_const_args = 1`, `is_alloc_grow_caller = true`) MUST inline `RawTableInner::new_uninitialized`!
        let sum_eq_closure = CalleeSummary {
            eligible: true,
            is_leaf: false,
            has_loop: true,
            has_lpad: false,
            eff_cost: 240,
            total_insts: 310,
            ..Default::default()
        };
        assert!(
            should_inline_with_raw(sum_eq_closure, 310, false, 2, 1, true, 3, 720, 0, false, false, &b3_r2),
            "Round-2 loop-inner eq closure (call_cnt=2, has_loop=true, eff_cost=240, caller=720) must inline into intern_predicate!"
        );
        let sum_new_uninit = CalleeSummary {
            eligible: true,
            alloc_wrapper_kind: 3,
            eff_cost: 60,
            total_insts: 95,
            ..Default::default()
        };
        assert!(
            alloc_wrapper_should_inline(sum_new_uninit, sum_new_uninit, &[], &[], &[], 1, 25, 0, 700, true, &b3),
            "type-erased std RawTableInner::resize_inner (call_cnt=25, n_const_args=1) must inline RawTableInner::new_uninitialized!"
        );
        // 5b. Wave 105–106: Sole-caller (`call_cnt == 1`) Round-2 loop-inner eq closure (`eff_cost = 290`, `raw = 380`,
        //     `has_vec_or_fp = true`, `caller = 1200`) MUST inline into `intern_predicate`, AND pure-leaf `#[inline]`
        //     SwissTable probe helper `table_entry` (`call_cnt = 89`, `is_leaf = true`, `has_loop = true`,
        //     `has_vec_or_fp = true`, `eff_cost = 210`) MUST inline into compact `Sharded::intern_ref` (`caller = 260`)!
        let sum_eq_sole = CalleeSummary {
            eligible: true,
            is_leaf: false,
            has_loop: true,
            has_lpad: false,
            has_vec_or_fp: true,
            eff_cost: 290,
            total_insts: 380,
            ..Default::default()
        };
        assert!(
            should_inline_with_raw(sum_eq_sole, 380, false, 1, 1, true, 3, 1200, 0, false, false, &b3_r2),
            "Round-2 sole-caller V128 loop-inner eq closure (eff_cost=290, caller=1200) must inline into intern_predicate!"
        );
        let sum_table_entry_leaf = CalleeSummary {
            eligible: true,
            is_leaf: true,
            has_loop: true,
            has_lpad: false,
            has_vec_or_fp: true,
            hint: FN_HINT_INLINE,
            eff_cost: 210,
            total_insts: 260,
            ..Default::default()
        };
        assert!(
            should_inline_with_raw(sum_table_entry_leaf, 260, false, 89, 0, false, 3, 260, 0, false, false, &b3),
            "pure-leaf #[inline] SwissTable table_entry (call_cnt=89, eff_cost=210) must inline into compact Sharded::intern_ref!"
        );

        // 6. End-to-end: cold `RawTable::reserve_rehash` (`is_cold = true`) inlines `Global::alloc_impl_runtime` -> `__rdl_alloc`!
        let mut f_rdl = SsaFn::new(2, "__RNvC7___rustc11___rdl_alloc".into());
        let rb = f_rdl.new_block();
        let r_sz = f_rdl.new_val(Ty::I64);
        let r_al = f_rdl.new_val(Ty::I64);
        let r_p = f_rdl.new_val(Ty::Ptr);
        f_rdl.params = vec![(AbiReg::Gpr(0), Ty::I64, r_sz), (AbiReg::Gpr(1), Ty::I64, r_al)];
        f_rdl.blocks[rb.index()].insts = vec![
            Inst::Param { dst: r_sz, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: r_al, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(0),
                args: vec![(AbiReg::Gpr(0), Ty::I64, r_sz)],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, r_p)],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f_rdl.blocks[rb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, r_p)]);
        f_rdl.verify().unwrap();

        let mut f_glob = SsaFn::new(1, "__RNvMNtC5alloc5allocNtB2_6Global18alloc_impl_runtime".into());
        let gb = f_glob.new_block();
        let g_al = f_glob.new_val(Ty::I64);
        let g_sz = f_glob.new_val(Ty::I64);
        let g_z = f_glob.new_val(Ty::I8);
        let g_p = f_glob.new_val(Ty::Ptr);
        f_glob.params = vec![
            (AbiReg::Gpr(0), Ty::I64, g_al),
            (AbiReg::Gpr(1), Ty::I64, g_sz),
            (AbiReg::Gpr(2), Ty::I8, g_z),
        ];
        f_glob.blocks[gb.index()].insts = vec![
            Inst::Param { dst: g_al, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: g_sz, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: g_z, ty: Ty::I8, reg: AbiReg::Gpr(2) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::I64, g_sz), (AbiReg::Gpr(1), Ty::I64, g_al)],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, g_p)],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f_glob.blocks[gb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, g_p)]);
        f_glob.verify().unwrap();

        let mut f_rehash = SsaFn::new(0, "__RINvMNtC9hashbrown3rawNtB3_8RawTable14reserve_rehashE".into());
        f_rehash.is_cold = true;
        let hb = f_rehash.new_block();
        let h_sz = f_rehash.new_val(Ty::I64);
        let h_al = f_rehash.new_val(Ty::I64);
        let h_z = f_rehash.new_val(Ty::I8);
        let h_p = f_rehash.new_val(Ty::Ptr);
        f_rehash.params = vec![(AbiReg::Gpr(0), Ty::I64, h_sz)];
        f_rehash.blocks[hb.index()].insts = vec![
            Inst::Param { dst: h_sz, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: h_al, ty: Ty::I64, val: 8 },
            Inst::Const { dst: h_z, ty: Ty::I8, val: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![
                    (AbiReg::Gpr(0), Ty::I64, h_al),
                    (AbiReg::Gpr(1), Ty::I64, h_sz),
                    (AbiReg::Gpr(2), Ty::I8, h_z),
                ],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, h_p)],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f_rehash.blocks[hb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, h_p)]);
        f_rehash.verify().unwrap();

        let mut fns = vec![Some(f_rehash), Some(f_glob), Some(f_rdl)];
        let ctx = concorde_gpu::MetalContext::host_only();
        let mut m = concorde_codegen::ir::ModuleBuf::new(
            &ctx,
            concorde_codegen::ir::Caps { ops: 16, funcs: 3, blocks: 8 },
        )
        .unwrap();
        m.imports = vec!["_malloc".into()];
        let cfg = OptConfig::for_mode(3);
        let inl = run(&mut fns, &m, &cfg);
        assert!(inl >= 2, "cold reserve_rehash must inline Global::alloc_impl_runtime -> __rdl_alloc!");
        let r = fns[0].as_ref().unwrap();
        r.verify().unwrap();
        let has_malloc = r
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .any(|i| matches!(i, Inst::Call(ci) if ci.target == CallTarget::Ext(0)));
        assert!(has_malloc, "cold reserve_rehash must end up calling _malloc directly: {}", crate::dump::text(r));
    }

    #[test]
    fn wave116_cold_path_aware_inlining_inlines_tiny_fast_path_with_cold_grow_tail_across_many_callers() {
        // Callee 0: cold `grow_one` slow path.
        let mut f_grow = SsaFn::new(0, "alloc::raw_vec::RawVecInner::grow_one".into());
        f_grow.is_cold = true;
        let gb = f_grow.new_block();
        let gp = f_grow.new_val(Ty::Ptr);
        f_grow.params = vec![(AbiReg::Gpr(0), Ty::Ptr, gp)];
        f_grow.blocks[gb.index()].insts = vec![
            Inst::Param { dst: gp, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(0),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, gp)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f_grow.blocks[gb.index()].term = Terminator::Ret(vec![]);

        // Callee 1: `Vec::push` fast-path wrapper (`hot_insts ~ 10`, plus a 130-inst cold `grow_one` tail so
        // `total_insts ~ 142` > old `call_cnt >= 16 && raw_total_insts > 96` cliff!).
        let mut f_push = SsaFn::new(1, "w116_vec_push".into());
        let b_ent = f_push.new_block();
        let b_cold = f_push.new_block();
        let b_done = f_push.new_block();
        let pv = f_push.new_val(Ty::Ptr);
        let xv = f_push.new_val(Ty::I64);
        let len = f_push.new_val(Ty::I64);
        let cap = f_push.new_val(Ty::I64);
        let len1 = f_push.new_val(Ty::I64);
        f_push.params = vec![(AbiReg::Gpr(0), Ty::Ptr, pv), (AbiReg::Gpr(1), Ty::I64, xv)];
        f_push.blocks[b_ent.index()].insts = vec![
            Inst::Param { dst: pv, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: xv, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Load { dst: len, ty: Ty::I64, ptr: pv, off: 0 },
            Inst::Load { dst: cap, ty: Ty::I64, ptr: pv, off: 8 },
        ];
        f_push.blocks[b_ent.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: crate::ir::ICmpOp::Eq,
            lhs: len,
            rhs: cap,
            then_bb: b_cold,
            else_bb: b_done,
        };
        let mut cold_insts = Vec::new();
        let mut acc = xv;
        for k in 0..120u64 {
            let nv = f_push.new_val(Ty::I64);
            cold_insts.push(Inst::IntBinImm { dst: nv, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, imm: k + 1 });
            acc = nv;
        }
        cold_insts.push(Inst::Store { ty: Ty::I64, ptr: pv, off: 16, val: acc });
        cold_insts.push(Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(0),
            args: vec![(AbiReg::Gpr(0), Ty::Ptr, pv)],
            rets: vec![],
            lpad: None,
            lpad_catch: false,
        })));
        f_push.blocks[b_cold.index()].insts = cold_insts;
        f_push.blocks[b_cold.index()].term = Terminator::Jump(b_done);
        f_push.blocks[b_done.index()].insts = vec![
            Inst::IntBinImm { dst: len1, ty: Ty::I64, op: IntBinOp::Add, lhs: len, imm: 1 },
            Inst::Store { ty: Ty::I64, ptr: pv, off: 0, val: len1 },
        ];
        f_push.blocks[b_done.index()].term = Terminator::Ret(vec![]);
        f_push.verify().unwrap();

        // 20 callers so `call_cnt == 20 >= 16`!
        let mut fns: Vec<Option<SsaFn>> = vec![Some(f_grow), Some(f_push)];
        for cid in 2..22u32 {
            let mut fc = SsaFn::new(cid, format!("w116_caller_{cid}"));
            let cb = fc.new_block();
            let cp = fc.new_val(Ty::Ptr);
            let cx = fc.new_val(Ty::I64);
            fc.params = vec![(AbiReg::Gpr(0), Ty::Ptr, cp), (AbiReg::Gpr(1), Ty::I64, cx)];
            fc.blocks[cb.index()].insts = vec![
                Inst::Param { dst: cp, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: cx, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(1),
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, cp), (AbiReg::Gpr(1), Ty::I64, cx)],
                    rets: vec![],
                    lpad: None,
                    lpad_catch: false,
                })),
            ];
            fc.blocks[cb.index()].term = Terminator::Ret(vec![]);
            fns.push(Some(fc));
        }

        let mut m = empty_mod(fns.len(), 2);
        m.names[0] = "alloc::raw_vec::RawVecInner::grow_one".into();
        m.imports = vec!["_opaque_grow".into()];
        let sum = summarize_callee(fns[1].as_ref().unwrap(), 0, &[true, false], &m.imports);
        assert!(sum.hot_insts <= 12, "hot_insts must exclude 122-inst cold grow tail, got {}", sum.hot_insts);
        assert!(sum.total_insts >= 125, "total_insts must still reflect raw size, got {}", sum.total_insts);

        let inl = run(&mut fns, &m, &OptConfig::for_mode(3));
        assert_eq!(inl, 20, "all 20 hot callers must inline tiny-fast-path cold-tail Vec::push!");
    }

    #[test]
    fn wave118_thin_wrapper_single_caller_inlines_looped_sharded_intern_despite_sibling_hash_call() {
        // Wave 118 (`#2755` §2): `CtxtInterners::intern_ty` (~36 insts, calls `hash_one` + sole-caller looped
        // `Sharded::intern` ~180 insts) MUST inline `Sharded::intern` (thin-wrapper single-caller check runs BEFORE
        // the `sum.has_loop && caller_hot_calls >= 2` rejection -> negative net `__text`!).
        let mut f_hash = SsaFn::new(0, "hash_one".into());
        let hb = f_hash.new_block();
        let hx = f_hash.new_val(Ty::I64);
        f_hash.params = vec![(AbiReg::Gpr(0), Ty::I64, hx)];
        let mut hinsts = vec![Inst::Param { dst: hx, ty: Ty::I64, reg: AbiReg::Gpr(0) }];
        let mut hcur = hx;
        for _ in 0..80 {
            let nxt = f_hash.new_val(Ty::I64);
            hinsts.push(Inst::IntBinImm { dst: nxt, ty: Ty::I64, op: IntBinOp::Xor, lhs: hcur, imm: 0x9E37 });
            hcur = nxt;
        }
        f_hash.blocks[hb.index()].insts = hinsts;
        f_hash.blocks[hb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, hcur)]);

        // Sole-caller looped callee `Sharded::intern` (~180 insts, has a probe loop).
        let mut f_intern = SsaFn::new(1, "Sharded::intern".into());
        let ib0 = f_intern.new_block();
        let ilp = f_intern.new_block();
        let iex = f_intern.new_block();
        let ih = f_intern.new_val(Ty::I64);
        f_intern.params = vec![(AbiReg::Gpr(0), Ty::I64, ih)];
        f_intern.blocks[ib0.index()].insts = vec![Inst::Param { dst: ih, ty: Ty::I64, reg: AbiReg::Gpr(0) }];
        f_intern.blocks[ib0.index()].term = Terminator::Jump(ilp);
        let iphi = f_intern.new_val(Ty::I64);
        let mut icur = iphi;
        let mut linsts = Vec::new();
        for _ in 0..160 {
            let nxt = f_intern.new_val(Ty::I64);
            linsts.push(Inst::IntBinImm { dst: nxt, ty: Ty::I64, op: IntBinOp::Add, lhs: icur, imm: 1 });
            icur = nxt;
        }
        f_intern.blocks[ilp.index()].phis = vec![Phi { dst: iphi, ty: Ty::I64, args: vec![(ib0, ih), (ilp, icur)] }];
        f_intern.blocks[ilp.index()].insts = linsts;
        f_intern.blocks[ilp.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: crate::ir::ICmpOp::ULt,
            lhs: icur,
            imm: 1000,
            then_bb: ilp,
            else_bb: iex,
        };
        f_intern.blocks[iex.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, icur)]);

        // Caller `CtxtInterners::intern_ty` (~34 insts, calls BOTH `hash_one` and sole-caller `Sharded::intern`!).
        let mut f_caller = SsaFn::new(2, "CtxtInterners::intern_ty".into());
        f_caller.is_exported = true;
        let cb = f_caller.new_block();
        let cx = f_caller.new_val(Ty::I64);
        f_caller.params = vec![(AbiReg::Gpr(0), Ty::I64, cx)];
        let mut cinsts = vec![Inst::Param { dst: cx, ty: Ty::I64, reg: AbiReg::Gpr(0) }];
        let mut ccur = cx;
        for _ in 0..28 {
            let nxt = f_caller.new_val(Ty::I64);
            cinsts.push(Inst::IntBinImm { dst: nxt, ty: Ty::I64, op: IntBinOp::Add, lhs: ccur, imm: 3 });
            ccur = nxt;
        }
        let hv = f_caller.new_val(Ty::I64);
        let rv = f_caller.new_val(Ty::I64);
        cinsts.push(Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(0),
            args: vec![(AbiReg::Gpr(0), Ty::I64, ccur)],
            rets: vec![(AbiReg::Gpr(0), Ty::I64, hv)],
            lpad: None,
            lpad_catch: false,
        })));
        cinsts.push(Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(1),
            args: vec![(AbiReg::Gpr(0), Ty::I64, hv)],
            rets: vec![(AbiReg::Gpr(0), Ty::I64, rv)],
            lpad: None,
            lpad_catch: false,
        })));
        f_caller.blocks[cb.index()].insts = cinsts;
        f_caller.blocks[cb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, rv)]);

        // Give `hash_one` a second caller so `hash_one` stays outlined while `Sharded::intern` is single-caller!
        let mut f_other = SsaFn::new(3, "other_hasher".into());
        f_other.is_exported = true;
        let ob = f_other.new_block();
        let ox = f_other.new_val(Ty::I64);
        let orv = f_other.new_val(Ty::I64);
        f_other.params = vec![(AbiReg::Gpr(0), Ty::I64, ox)];
        f_other.blocks[ob.index()].insts = vec![
            Inst::Param { dst: ox, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0),
                args: vec![(AbiReg::Gpr(0), Ty::I64, ox)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, orv)],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f_other.blocks[ob.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, orv)]);

        let mut fns = vec![Some(f_hash), Some(f_intern), Some(f_caller), Some(f_other)];
        let mut m = empty_mod(fns.len(), 2);
        m.fn_hints.resize(fns.len(), 0);
        m.fn_hints[1] = concorde_codegen::ir::FN_HINT_INLINE;
        let inl = run(&mut fns, &m, &OptConfig::for_mode(3));
        assert!(inl >= 1, "intern_ty must inline sole-caller looped Sharded::intern!");
        let still_calls_intern = fns[2].as_ref().unwrap().blocks.iter().any(|b| {
            b.insts.iter().any(|i| matches!(i, Inst::Call(ci) if ci.target == CallTarget::Direct(1)))
        });
        assert!(!still_calls_intern, "Sharded::intern call must be inlined into intern_ty!");
    }

    /// Wave 119 (#A): Tiny `<= 40`-insn closures (`{closure#0}`/`FnMut`/`TypeVisitor`) inline aggressively at `-O3`
    /// even when unhinted, address-taken (`addr_ref = true`), at `loop_depth == 0`, in Round 2, AND through 3
    /// stack-allocated wrapper layers (`caller -> wrap1 -> wrap2 -> wrap3 -> {closure#0}`) via `slot_spec`!
    #[test]
    fn wave119_tiny_closure_inlines_through_three_wrapper_layers_via_stack_spec_and_round2() {
        use crate::ir::{AbiReg, CallInfo, CallTarget, GlobalKind, IntBinOp, SlotId};
        let b_o3 = InlineBudget::for_mode(3);
        let b_r2 = InlineBudget::for_mode_round2(3);

        // 0. Unhinted 30-insn `{closure#0}` predicate (address-taken, multi-caller, loop_depth == 0).
        let mut f_clos = SsaFn::new(0, "rustc_middle::ty::RawTable::find::{closure#0}".into());
        let cb = f_clos.new_block();
        let cp = f_clos.new_val(Ty::I64);
        f_clos.params = vec![(AbiReg::Gpr(0), Ty::I64, cp)];
        let mut cinsts = vec![Inst::Param { dst: cp, ty: Ty::I64, reg: AbiReg::Gpr(0) }];
        let mut ccur = cp;
        for k in 1..=28u64 {
            let nxt = f_clos.new_val(Ty::I64);
            cinsts.push(Inst::IntBinImm { dst: nxt, ty: Ty::I64, op: IntBinOp::Xor, lhs: ccur, imm: k });
            ccur = nxt;
        }
        f_clos.blocks[cb.index()].insts = cinsts;
        f_clos.blocks[cb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ccur)]);

        let clos_sum = summarize_callee(&f_clos, 0, &[false; 6], &[]);
        assert!(clos_sum.is_tiny_closure, "30-insn closure must classify as is_tiny_closure");
        assert!(
            should_inline(clos_sum, false, 12, 0, false, 0, 500, 0, false, false, &b_o3),
            "tiny closure must inline at -O3 R1 even at depth 0 with addr_ref/multi-caller!"
        );
        assert!(
            should_inline(clos_sum, false, 12, 0, false, 0, 500, 0, false, false, &b_r2),
            "tiny closure must ALSO inline at -O3 R2 even at depth 0 with addr_ref/multi-caller!"
        );

        // Helper to build a 55-insn unhinted wrapper `fid` that stores `arg0` into a local stack slot and calls `next_fid`.
        let make_wrapper = |fid: u32, name: &str, next_fid: u32, calls_clos_with_i64: bool| -> SsaFn {
            let mut f = SsaFn::new(fid, name.into());
            let b = f.new_block();
            let p0 = f.new_val(Ty::Ptr);
            let x0 = f.new_val(Ty::I64);
            f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p0), (AbiReg::Gpr(1), Ty::I64, x0)];
            let mut insts = vec![
                Inst::Param { dst: p0, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: x0, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            ];
            let mut acc = x0;
            for k in 1..=52u64 {
                let nxt = f.new_val(Ty::I64);
                insts.push(Inst::IntBinImm { dst: nxt, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, imm: k });
                acc = nxt;
            }
            let rv = f.new_val(Ty::I64);
            if calls_clos_with_i64 {
                insts.push(Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(next_fid),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, acc)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, rv)],
                    lpad: None,
                    lpad_catch: false,
                })));
            } else {
                let s = f.new_slot(8, 8, 0);
                let sa = f.new_val(Ty::Ptr);
                insts.push(Inst::StackAddr { dst: sa, slot: s, off: 0 });
                insts.push(Inst::Store { ptr: sa, val: p0, ty: Ty::Ptr, off: 0 });
                insts.push(Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(next_fid),
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, sa), (AbiReg::Gpr(1), Ty::I64, acc)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, rv)],
                    lpad: None,
                    lpad_catch: false,
                })));
            }
            f.blocks[b.index()].insts = insts;
            f.blocks[b.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, rv)]);
            f
        };

        let f_w3 = make_wrapper(1, "hashbrown::raw::find_or_find_insert_index_inner", 0, true);
        let f_w2 = make_wrapper(2, "hashbrown::raw::RawTableInner::find_inner", 1, false);
        let f_w1 = make_wrapper(3, "hashbrown::raw::RawTable::find", 2, false);

        // Caller stores `GlobalAddr(Func(0))` (closure fn ptr -> `VAL_FLAG_SPEC`) into a stack slot BEFORE calling `w1`!
        let mut f_caller = SsaFn::new(4, "lookup_entry".into());
        f_caller.is_exported = true;
        let eb = f_caller.new_block();
        let ex = f_caller.new_val(Ty::I64);
        f_caller.params = vec![(AbiReg::Gpr(0), Ty::I64, ex)];
        let s0: SlotId = f_caller.new_slot(8, 8, 0);
        let sa0 = f_caller.new_val(Ty::Ptr);
        let fn_addr = f_caller.new_val(Ty::Ptr);
        let rv = f_caller.new_val(Ty::I64);
        f_caller.blocks[eb.index()].insts = vec![
            Inst::Param { dst: ex, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::StackAddr { dst: sa0, slot: s0, off: 0 },
            Inst::GlobalAddr { dst: fn_addr, kind: GlobalKind::Func(0) },
            Inst::Store { ptr: sa0, val: fn_addr, ty: Ty::Ptr, off: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(3),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, sa0), (AbiReg::Gpr(1), Ty::I64, ex)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, rv)],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f_caller.blocks[eb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, rv)]);

        // Second caller calls w1/w2/w3/clos so none of them is single-caller!
        let mut f_other = SsaFn::new(5, "other_user".into());
        f_other.is_exported = true;
        let ob = f_other.new_block();
        let op = f_other.new_val(Ty::Ptr);
        let ox = f_other.new_val(Ty::I64);
        let r1 = f_other.new_val(Ty::I64);
        let r2 = f_other.new_val(Ty::I64);
        let r3 = f_other.new_val(Ty::I64);
        let r4 = f_other.new_val(Ty::I64);
        f_other.params = vec![(AbiReg::Gpr(0), Ty::Ptr, op), (AbiReg::Gpr(1), Ty::I64, ox)];
        f_other.blocks[ob.index()].insts = vec![
            Inst::Param { dst: op, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: ox, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(3),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, op), (AbiReg::Gpr(1), Ty::I64, ox)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r1)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, op), (AbiReg::Gpr(1), Ty::I64, r1)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r2)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, op), (AbiReg::Gpr(1), Ty::I64, r2)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r3)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0),
                args: vec![(AbiReg::Gpr(0), Ty::I64, r3)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r4)],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f_other.blocks[ob.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r4)]);

        let mut fns = vec![Some(f_clos), Some(f_w3), Some(f_w2), Some(f_w1), Some(f_caller), Some(f_other)];
        let mut m = empty_mod(fns.len(), 4);
        m.fn_hints.resize(fns.len(), 0);
        let inl = run(&mut fns, &m, &OptConfig::for_mode(3));
        assert!(inl >= 4, "expected all 3 wrapper layers + closure to inline (got {inl})");
        let caller_calls: usize = fns[4]
            .as_ref()
            .unwrap()
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter(|i| matches!(i, Inst::Call(_)))
            .count();
        assert_eq!(caller_calls, 0, "all 3 wrappers + tiny closure must inline cleanly into lookup_entry!");
    }

    /// Wave 121 (`#2907` §2): Hot-loop multi-caller scoring in Round 1 & Round 2 rewards compact `#[inline]` /
    /// leaf / stack-arg helpers inside loops while guarding against cloning heavy 2+-lpad multi-caller callees
    /// across 16+ outer loops.
    #[test]
    fn wave121_hot_loop_multi_caller_scoring_rewards_compact_inline_and_caps_heavy_lpad_fanout() {
        let b_o3 = InlineBudget::for_mode(3);
        let b_r2 = InlineBudget::for_mode_round2(3);

        // 1. Compact `#[inline]` stack-arg helper (`eff_cost = 112`, `raw = 140`, `call_cnt = 12`) in R2 hot loop
        //    must inline (`88 + 24 + 16 = 128 >= 112`), whereas an unhinted 260-raw high-fanout callee must NOT!
        let loop_helper = CalleeSummary {
            eligible: true,
            is_leaf: false,
            hint: FN_HINT_INLINE,
            eff_cost: 112,
            total_insts: 140,
            ..Default::default()
        };
        assert!(
            should_inline_with_raw(loop_helper, 140, false, 12, 1, false, 2, 400, 0, false, true, &b_r2),
            "compact #[inline] stack-arg loop helper (cost=112) must inline in R2 hot loop!"
        );
        let heavy_r2 = CalleeSummary {
            eligible: true,
            is_leaf: false,
            eff_cost: 80,
            total_insts: 260,
            ..Default::default()
        };
        assert!(
            !should_inline_with_raw(heavy_r2, 260, false, 20, 1, false, 2, 400, 0, false, false, &b_r2),
            "unhinted 260-raw high-fanout callee must NOT clone across 20 outer loops in R2!"
        );

        // 2. Round 1: 2-lpad 240-raw high-fanout callee (`call_cnt = 20`) must NOT clone into outer loop,
        //    while a leaf stack-arg helper (`eff_cost = 78`) in a giant (`900`-inst) caller's hot loop MUST inline!
        let heavy_lpad_r1 = CalleeSummary {
            eligible: true,
            is_leaf: false,
            has_lpad: true,
            n_lpad_blks: 2,
            eff_cost: 90,
            total_insts: 240,
            ..Default::default()
        };
        assert!(
            !should_inline_with_raw(heavy_lpad_r1, 240, false, 20, 1, false, 2, 400, 0, false, false, &b_o3),
            "2-lpad 240-raw high-fanout callee must NOT clone across 20 outer loops in R1!"
        );
        let leaf_stack_giant = CalleeSummary {
            eligible: true,
            is_leaf: true,
            eff_cost: 78,
            total_insts: 90,
            ..Default::default()
        };
        assert!(
            should_inline_with_raw(leaf_stack_giant, 90, false, 8, 1, false, 2, 900, 0, false, true, &b_o3),
            "leaf stack-arg loop helper (cost=78) must inline inside a 900-inst caller's hot loop!"
        );
    }

    /// Wave 122 (`#3264` + `#3274` `sha2`): Verifies all 5 zero-bloat `-O3` Fat-LTO inlining wins:
    /// 1. Shattering fake cold/panic SCC cycles so hot callees drop into true bottom-up topological levels.
    /// 2. Return-value constant propagation across `inline_normal_call` (`cont_bb` `Copy` -> `orig_dst < before_vals`)
    ///    so chained `make_const() -> switch_callee(c)` folds & inlines in Round 1.
    /// 3. 16-byte 2-word `SlotStore`/`SlotLoad` (`off == 0 | 8`) + `Inst::IntOvf` folding in `estimate_folded_cost_with_args`.
    /// 4. Consistent `1/4`-weight cold-block accounting in `caller_insts` (cold panic tails don't starve hot inlining).
    /// 5. `sole_caller_fn_leaf` (`caller_fn_cnt == 1 && !addr_taken`, pure leaf `<= 96` cost) inlining all 32 sites
    ///    of an unrolled kernel (`sha256_digest_round_x2` shape) while keeping multi-caller (`caller_fn_cnt >= 16`) outlined!
    #[test]
    fn wave122_cold_scc_shatter_ret_const_prop_16b_ovf_fold_cold_weight_and_sole_caller_leaf() {
        use crate::ir::{ICmpOp, IntBinOp, OvfOp};

        // 1. Cold/panic SCC shatter:
        //    fn 0 (hot_caller) -> calls fn 1 (hot_helper, single-caller, eff_cost ~ 100, raw ~ 105 > compact_peer 64)
        //    fn 1 (hot_helper) -> cold block calls fn 2 (cold_panic)
        //    fn 2 (cold_panic, is_cold = true) -> calls fn 0 (creating a 3-node fake SCC if cold edges are kept!).
        let m1 = empty_mod(3, 0);
        let mut f0 = SsaFn::new(0, "_w122_hot_caller".into());
        let b0 = f0.new_block();
        let p0 = f0.new_val(Ty::I64);
        let r0 = f0.new_val(Ty::I64);
        f0.params.push((AbiReg::Gpr(0), Ty::I64, p0));
        f0.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p0, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::I64, p0)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r0)],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f0.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r0)]);

        let mut f1 = SsaFn::new(1, "_w122_hot_helper".into());
        let b1_hot = f1.new_block();
        let b1_cold = f1.new_block();
        f1.blocks[b1_cold.index()].is_cold = true;
        let p1 = f1.new_val(Ty::I64);
        f1.params.push((AbiReg::Gpr(0), Ty::I64, p1));
        f1.blocks[b1_hot.index()].insts.push(Inst::Param { dst: p1, ty: Ty::I64, reg: AbiReg::Gpr(0) });
        let mut acc = p1;
        // ~120 hot ALU ops (> compact_peer `eff_cost <= 110` for same-SCC, well below single-caller `260` across SCCs!).
        for k in 1..=120u64 {
            let nxt = f1.new_val(Ty::I64);
            f1.blocks[b1_hot.index()].insts.push(Inst::IntBinImm {
                dst: nxt,
                ty: Ty::I64,
                op: IntBinOp::Add,
                lhs: acc,
                imm: k,
            });
            acc = nxt;
        }
        let b1_ret = f1.new_block();
        f1.blocks[b1_hot.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Eq,
            lhs: p1,
            imm: 0xDEAD,
            then_bb: b1_cold,
            else_bb: b1_ret,
        };
        f1.blocks[b1_ret.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);
        let c_r = f1.new_val(Ty::I64);
        f1.blocks[b1_cold.index()].insts.push(Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(2),
            args: vec![(AbiReg::Gpr(0), Ty::I64, p1)],
            rets: vec![(AbiReg::Gpr(0), Ty::I64, c_r)],
            lpad: None,
            lpad_catch: false,
        })));
        f1.blocks[b1_cold.index()].term = Terminator::Trap;

        let mut f2 = SsaFn::new(2, "_w122_cold_panic".into());
        f2.is_cold = true;
        let b2 = f2.new_block();
        let p2 = f2.new_val(Ty::I64);
        let r2 = f2.new_val(Ty::I64);
        f2.params.push((AbiReg::Gpr(0), Ty::I64, p2));
        f2.blocks[b2.index()].insts = vec![
            Inst::Param { dst: p2, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0),
                args: vec![(AbiReg::Gpr(0), Ty::I64, p2)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r2)],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f2.blocks[b2.index()].term = Terminator::Trap;

        let mut fns1 = vec![Some(f0), Some(f1), Some(f2)];
        let (inl1, _) = run_with_ranges(&mut fns1, &m1, &OptConfig::for_mode(3), None);
        assert!(inl1 >= 1, "shattering cold SCC must allow fn 1 (cost 120) to inline into fn 0!");
        let still_calls_1 = fns1[0].as_ref().unwrap().blocks.iter().flat_map(|b| &b.insts).any(|i| {
            matches!(i, Inst::Call(ci) if ci.target == CallTarget::Direct(1))
        });
        assert!(!still_calls_1, "fn 1 must be fully inlined into fn 0 once cold SCC cycle is shattered!");

        // 2 & 3. Return-value constant propagation across `inline_normal_call` (`cont_bb` Copy -> orig_dst)
        //        + 16B 2-word `SlotStore`/`SlotLoad` + `IntOvf` folding in `estimate_folded_cost_with_args`!
        let m2 = empty_mod(3, 0);
        // fn 1: `make_align() -> 8`
        let mut f_const = SsaFn::new(1, "_w122_make_align".into());
        let bc = f_const.new_block();
        let c8 = f_const.new_val(Ty::I64);
        f_const.blocks[bc.index()].insts.push(Inst::Const { dst: c8, ty: Ty::I64, val: 8 });
        f_const.blocks[bc.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c8)]);

        // fn 2: `layout_check(align, x)` — stores `(24, align)` into a 16B slot, reloads `off=8`, runs `IntOvf(Mul, 24, align)`,
        //        branches on `ovf != 0` into a huge 140-inst slow block (so raw cost ~ 150 > normal_max, ONLY inlines if
        //        `align = 8` propagated from `make_align()` AND 16B slot + `IntOvf` folded the overflow branch away!).
        let mut f_lay = SsaFn::new(2, "_w122_layout_check".into());
        let slot16 = f_lay.new_slot(16, 8, 0);
        let bl0 = f_lay.new_block();
        let bl_ok = f_lay.new_block();
        let bl_slow = f_lay.new_block();
        let pal = f_lay.new_val(Ty::I64);
        let px = f_lay.new_val(Ty::I64);
        let c24 = f_lay.new_val(Ty::I64);
        let ld_sz = f_lay.new_val(Ty::I64);
        let ld_al = f_lay.new_val(Ty::I64);
        let prod = f_lay.new_val(Ty::I64);
        let ovf = f_lay.new_val(Ty::I8);
        let res_ok = f_lay.new_val(Ty::I64);
        f_lay.params.push((AbiReg::Gpr(0), Ty::I64, pal));
        f_lay.params.push((AbiReg::Gpr(1), Ty::I64, px));
        f_lay.blocks[bl0.index()].insts = vec![
            Inst::Param { dst: pal, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: px, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: c24, ty: Ty::I64, val: 24 },
            Inst::SlotStore { ty: Ty::I64, slot: slot16, off: 0, val: c24 },
            Inst::SlotStore { ty: Ty::I64, slot: slot16, off: 8, val: pal },
            Inst::SlotLoad { dst: ld_sz, ty: Ty::I64, slot: slot16, off: 0 },
            Inst::SlotLoad { dst: ld_al, ty: Ty::I64, slot: slot16, off: 8 },
            Inst::IntOvf { dst_val: prod, dst_ovf: ovf, ty: Ty::I64, op: OvfOp::MulU, lhs: ld_sz, rhs: ld_al },
        ];
        f_lay.blocks[bl0.index()].term = Terminator::BrIf { cond: ovf, then_bb: bl_slow, else_bb: bl_ok };
        f_lay.blocks[bl_ok.index()].insts.push(Inst::IntBin {
            dst: res_ok,
            ty: Ty::I64,
            op: IntBinOp::Add,
            lhs: px,
            rhs: prod,
        });
        f_lay.blocks[bl_ok.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res_ok)]);
        let mut slow_v = px;
        for k in 1..=140u64 {
            let nxt = f_lay.new_val(Ty::I64);
            f_lay.blocks[bl_slow.index()].insts.push(Inst::IntBinImm {
                dst: nxt,
                ty: Ty::I64,
                op: IntBinOp::Xor,
                lhs: slow_v,
                imm: k,
            });
            slow_v = nxt;
        }
        f_lay.blocks[bl_slow.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, slow_v)]);

        // Make fn 2 called from 2 sites so it's NOT single-caller (MUST rely on const-return + 16B slot + IntOvf fold!).
        let mut f_chain = SsaFn::new(0, "_w122_chain_caller".into());
        let bch = f_chain.new_block();
        let pch = f_chain.new_val(Ty::I64);
        let al1 = f_chain.new_val(Ty::I64);
        let o1 = f_chain.new_val(Ty::I64);
        let o2 = f_chain.new_val(Ty::I64);
        f_chain.params.push((AbiReg::Gpr(0), Ty::I64, pch));
        f_chain.blocks[bch.index()].insts = vec![
            Inst::Param { dst: pch, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, al1)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::I64, al1), (AbiReg::Gpr(1), Ty::I64, pch)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, o1)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::I64, al1), (AbiReg::Gpr(1), Ty::I64, o1)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, o2)],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f_chain.blocks[bch.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, o2)]);

        let mut fns2 = vec![Some(f_chain), Some(f_const), Some(f_lay)];
        let _ = run_with_ranges(&mut fns2, &m2, &OptConfig::for_mode(3), None);
        let calls_lay = fns2[0].as_ref().unwrap().blocks.iter().flat_map(|b| &b.insts).any(|i| {
            matches!(i, Inst::Call(ci) if ci.target == CallTarget::Direct(2))
        });
        assert!(
            !calls_lay,
            "return-value const prop (make_align -> 8) + 16B slot + IntOvf fold must inline BOTH calls to fn 2 in Round 1!"
        );

        // 5. `sole_caller_fn_leaf`: 70-insn unhinted pure-leaf helper called 32 times from 1 caller (`sha256_digest_round_x2` shape)
        //    MUST inline all 32 sites at `-O3`, whereas the exact same helper called from 16 distinct callers stays outlined!
        let make_leaf70 = |fid: u32, name: &str| -> SsaFn {
            let mut f = SsaFn::new(fid, name.into());
            let b = f.new_block();
            let p = f.new_val(Ty::I64);
            f.params.push((AbiReg::Gpr(0), Ty::I64, p));
            f.blocks[b.index()].insts.push(Inst::Param { dst: p, ty: Ty::I64, reg: AbiReg::Gpr(0) });
            let mut v = p;
            for k in 1..=70u64 {
                let nxt = f.new_val(Ty::I64);
                f.blocks[b.index()].insts.push(Inst::IntBinImm {
                    dst: nxt,
                    ty: Ty::I64,
                    op: IntBinOp::Xor,
                    lhs: v,
                    imm: k * 3 + 1,
                });
                v = nxt;
            }
            f.blocks[b.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, v)]);
            f
        };

        // 5a. 32 calls from ONE caller (`caller_fn_cnt == 1`, `call_cnt == 32`): ALL 32 MUST inline!
        let m_sha = empty_mod(2, 0);
        let mut f_blk = SsaFn::new(0, "_w122_sha256_block".into());
        let bblk = f_blk.new_block();
        let pb = f_blk.new_val(Ty::I64);
        f_blk.params.push((AbiReg::Gpr(0), Ty::I64, pb));
        f_blk.blocks[bblk.index()].insts.push(Inst::Param { dst: pb, ty: Ty::I64, reg: AbiReg::Gpr(0) });
        let mut cur = pb;
        for _ in 0..32 {
            let nxt = f_blk.new_val(Ty::I64);
            f_blk.blocks[bblk.index()].insts.push(Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::I64, cur)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, nxt)],
                lpad: None,
                lpad_catch: false,
            })));
            cur = nxt;
        }
        f_blk.blocks[bblk.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, cur)]);
        let mut fns_sha = vec![Some(f_blk), Some(make_leaf70(1, "_w122_round_x2"))];
        let (inl_sha, _) = run_with_ranges(&mut fns_sha, &m_sha, &OptConfig::for_mode(3), None);
        assert_eq!(inl_sha, 32, "all 32 sole-caller-fn pure-leaf calls (sha256_digest_round_x2 shape) must inline!");

        // 5b. Same 70-insn helper called from 16 DIFFERENT callers (`caller_fn_cnt == 16`): MUST stay outlined!
        let m_multi = empty_mod(17, 0);
        let mut fns_multi: Vec<Option<SsaFn>> = Vec::with_capacity(17);
        for cid in 0..16u32 {
            let mut fc = SsaFn::new(cid, format!("_w122_multi_{cid}"));
            let bc = fc.new_block();
            let pc = fc.new_val(Ty::I64);
            let rc = fc.new_val(Ty::I64);
            fc.params.push((AbiReg::Gpr(0), Ty::I64, pc));
            fc.blocks[bc.index()].insts = vec![
                Inst::Param { dst: pc, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(16),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, pc)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, rc)],
                    lpad: None,
                    lpad_catch: false,
                })),
            ];
            fc.blocks[bc.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, rc)]);
            fns_multi.push(Some(fc));
        }
        fns_multi.push(Some(make_leaf70(16, "_w122_shared_leaf70")));
        let (inl_multi, _) = run_with_ranges(&mut fns_multi, &m_multi, &OptConfig::for_mode(3), None);
        assert_eq!(inl_multi, 0, "70-insn unhinted leaf shared across 16 callers must stay outlined!");
    }

    #[test]
    fn wave123_vsimd_escaped_slot_const_branch_shatters_fake_self_recursion_and_inlines() {
        // Mirrors `vsimd::unified::and<NEON, V128>` (`#3385` `base64-simd` / `uuid-simd`):
        // - fn 1 (`#[inline(always)]`) has an escaped 3776B mega-slot `s0`, stores `0u8` (`is_pod_type!(V128, V256)`)
        //   through `s0+65 -> s0+64 -> s0+66`, and branches on it:
        //   - dead `bb1` calls fn 1 recursively (`and::<NEON, V128>` inside dead `V256` branch -> fake self-recursion!)
        //   - live `bb2` computes `a & b` and returns!
        // - fn 0 (`encode_simd`) calls fn 1 12 times (`12 * 3776B = 45,312B > 36,864B` default slot cap).
        // Pre-SCC const-slot branch folding MUST delete dead `bb1`, shatter fake self-recursion, and inline ALL 12 calls!
        let mut m = empty_mod(2, 0);
        m.set_fn_hint(1, FN_HINT_INLINE_ALWAYS);

        let mut f_cal = SsaFn::new(1, "_w123_vsimd_unified_and".into());
        let s0 = f_cal.new_slot(3776, 16, 0);
        f_cal.slots[s0.index()].escaped = true;
        let b0 = f_cal.new_block();
        let b1 = f_cal.new_block();
        let b2 = f_cal.new_block();
        let p0 = f_cal.new_val(Ty::I64);
        let p1 = f_cal.new_val(Ty::I64);
        f_cal.params.push((AbiReg::Gpr(0), Ty::I64, p0));
        f_cal.params.push((AbiReg::Gpr(1), Ty::I64, p1));
        let c0 = f_cal.new_val(Ty::I8);
        let v5 = f_cal.new_val(Ty::I8);
        let v6 = f_cal.new_val(Ty::I8);
        let v7 = f_cal.new_val(Ty::I8);
        f_cal.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p0, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: p1, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: c0, ty: Ty::I8, val: 0 },
            Inst::SlotStore { ty: Ty::I8, slot: s0, off: 65, val: c0 },
            Inst::SlotLoad { dst: v5, ty: Ty::I8, slot: s0, off: 65 },
            Inst::SlotStore { ty: Ty::I8, slot: s0, off: 64, val: v5 },
            Inst::SlotLoad { dst: v6, ty: Ty::I8, slot: s0, off: 64 },
            Inst::SlotStore { ty: Ty::I8, slot: s0, off: 66, val: v6 },
            Inst::SlotLoad { dst: v7, ty: Ty::I8, slot: s0, off: 66 },
        ];
        f_cal.blocks[b0.index()].term = Terminator::BrIf { cond: v7, then_bb: b1, else_bb: b2 };
        let rec_r = f_cal.new_val(Ty::I64);
        f_cal.blocks[b1.index()].insts = vec![Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(1),
            args: vec![(AbiReg::Gpr(0), Ty::I64, p0), (AbiReg::Gpr(1), Ty::I64, p1)],
            rets: vec![(AbiReg::Gpr(0), Ty::I64, rec_r)],
            lpad: None,
            lpad_catch: false,
        }))];
        f_cal.blocks[b1.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, rec_r)]);
        let addr = f_cal.new_val(Ty::Ptr);
        let res = f_cal.new_val(Ty::I64);
        f_cal.blocks[b2.index()].insts = vec![
            Inst::StackAddr { dst: addr, slot: s0, off: 0 },
            Inst::SlotStore { ty: Ty::Ptr, slot: s0, off: 2688, val: addr },
            Inst::IntBin { dst: res, ty: Ty::I64, op: IntBinOp::And, lhs: p0, rhs: p1 },
        ];
        f_cal.blocks[b2.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res)]);

        let mut f_caller = SsaFn::new(0, "_w123_encode_simd".into());
        let bc = f_caller.new_block();
        let x0 = f_caller.new_val(Ty::I64);
        let x1 = f_caller.new_val(Ty::I64);
        f_caller.params.push((AbiReg::Gpr(0), Ty::I64, x0));
        f_caller.params.push((AbiReg::Gpr(1), Ty::I64, x1));
        f_caller.blocks[bc.index()].insts = vec![
            Inst::Param { dst: x0, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: x1, ty: Ty::I64, reg: AbiReg::Gpr(1) },
        ];
        let mut cur = x0;
        for _ in 0..12 {
            let nxt = f_caller.new_val(Ty::I64);
            f_caller.blocks[bc.index()].insts.push(Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::I64, cur), (AbiReg::Gpr(1), Ty::I64, x1)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, nxt)],
                lpad: None,
                lpad_catch: false,
            })));
            cur = nxt;
        }
        f_caller.blocks[bc.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, cur)]);

        let mut fns = vec![Some(f_caller), Some(f_cal)];
        let (inl, _) = run_with_ranges(&mut fns, &m, &OptConfig::for_mode(3), None);
        assert_eq!(
            inl, 12,
            "all 12 calls to vsimd-style #[inline(always)] leaf with dead self-recursive V256 branch must inline!"
        );

        // Negative soundness check: an intervening `Store` to an escaped pointer MUST invalidate `slot_consts`!
        let mut f_store = SsaFn::new(0, "_w123_store_invalidates_escaped_slot".into());
        let se = f_store.new_slot(16, 8, 0);
        f_store.slots[se.index()].escaped = true;
        let bs0 = f_store.new_block();
        let bs1 = f_store.new_block();
        let bs2 = f_store.new_block();
        let ptr = f_store.new_val(Ty::Ptr);
        let z = f_store.new_val(Ty::I8);
        let one = f_store.new_val(Ty::I8);
        let ld = f_store.new_val(Ty::I8);
        f_store.params.push((AbiReg::Gpr(0), Ty::Ptr, ptr));
        f_store.blocks[bs0.index()].insts = vec![
            Inst::Param { dst: ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: z, ty: Ty::I8, val: 0 },
            Inst::Const { dst: one, ty: Ty::I8, val: 1 },
            Inst::SlotStore { ty: Ty::I8, slot: se, off: 0, val: z },
            Inst::Store { ty: Ty::I8, ptr, off: 0, val: one },
            Inst::SlotLoad { dst: ld, ty: Ty::I8, slot: se, off: 0 },
        ];
        f_store.blocks[bs0.index()].term = Terminator::BrIf { cond: ld, then_bb: bs1, else_bb: bs2 };
        f_store.blocks[bs1.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I8, one)]);
        f_store.blocks[bs2.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I8, z)]);
        assert!(
            !fold_const_slot_branches_in_fn(&mut f_store),
            "intervening Store to unknown pointer must invalidate escaped slot_consts!"
        );
    }

    /// Wave 125 (`#3564`): `RawTable<T>::reserve_rehash` (`#[cold] #[inline(never)]`) must stay cold (never
    /// inlining into `RawTable::insert`), while `#[inline(always)] RawTableInner::{reserve_rehash_inner,
    /// resize_inner}` must NOT be marked cold and MUST inline into `RawTable<T>::reserve_rehash` so constant
    /// `table_layout.size` folds and eliminates `451,200` dynamic `_memcpy` calls!
    #[test]
    fn wave125_reserve_rehash_inlines_inner_and_resize_inner() {
        let mut m = empty_mod(4, 0);
        m.names = vec![
            "_ZN9hashbrown3raw12RawTable6insertE".into(),
            "_ZN9hashbrown3raw12RawTable14reserve_rehashE".into(),
            "_ZN9hashbrown3raw13RawTableInner20reserve_rehash_innerE".into(),
            "_ZN9hashbrown3raw13RawTableInner12resize_innerE".into(),
        ];
        m.set_fn_hint(1, FN_HINT_COLD | FN_HINT_INLINE_NEVER);
        m.set_fn_hint(2, FN_HINT_INLINE_ALWAYS);
        m.set_fn_hint(3, FN_HINT_INLINE_ALWAYS);
        m.exports = vec![("insert".into(), 0)];

        // fid 3: RawTableInner::resize_inner(self, cap, layout_size) -> i64 (has a bucket-rehash loop + const layout_size)
        let mut f_resize = SsaFn::new(3, m.names[3].to_string());
        let br = f_resize.new_block();
        let br_lp = f_resize.new_block();
        let br_ex = f_resize.new_block();
        let rp0 = f_resize.new_val(Ty::I64);
        let rp1 = f_resize.new_val(Ty::I64);
        let rp2 = f_resize.new_val(Ty::I64);
        let rphi = f_resize.new_val(Ty::I64);
        f_resize.params = vec![
            (AbiReg::Gpr(0), Ty::I64, rp0),
            (AbiReg::Gpr(1), Ty::I64, rp1),
            (AbiReg::Gpr(2), Ty::I64, rp2),
        ];
        f_resize.blocks[br.index()].insts = vec![
            Inst::Param { dst: rp0, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: rp1, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: rp2, ty: Ty::I64, reg: AbiReg::Gpr(2) },
        ];
        f_resize.blocks[br.index()].term = Terminator::Jump(br_lp);
        let mut acc = rphi;
        for _ in 0..24 {
            let nxt = f_resize.new_val(Ty::I64);
            f_resize.blocks[br_lp.index()].insts.push(Inst::IntBin {
                dst: nxt,
                ty: Ty::I64,
                op: IntBinOp::Add,
                lhs: acc,
                rhs: rp2,
            });
            acc = nxt;
        }
        f_resize.blocks[br_lp.index()].phis = vec![Phi { dst: rphi, ty: Ty::I64, args: vec![(br, rp0), (br_lp, acc)] }];
        f_resize.blocks[br_lp.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: crate::ir::ICmpOp::ULt,
            lhs: acc,
            imm: 1000,
            then_bb: br_lp,
            else_bb: br_ex,
        };
        f_resize.blocks[br_ex.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);

        // fid 2: RawTableInner::reserve_rehash_inner(self, add, layout_size) -> TailCall resize_inner
        let mut f_rri = SsaFn::new(2, m.names[2].to_string());
        let b2 = f_rri.new_block();
        let p0 = f_rri.new_val(Ty::I64);
        let p1 = f_rri.new_val(Ty::I64);
        let p2 = f_rri.new_val(Ty::I64);
        f_rri.params = vec![
            (AbiReg::Gpr(0), Ty::I64, p0),
            (AbiReg::Gpr(1), Ty::I64, p1),
            (AbiReg::Gpr(2), Ty::I64, p2),
        ];
        f_rri.blocks[b2.index()].insts = vec![
            Inst::Param { dst: p0, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: p1, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: p2, ty: Ty::I64, reg: AbiReg::Gpr(2) },
        ];
        f_rri.blocks[b2.index()].term = Terminator::TailCall {
            target: CallTarget::Direct(3),
            args: vec![(AbiReg::Gpr(0), Ty::I64, p0), (AbiReg::Gpr(1), Ty::I64, p1), (AbiReg::Gpr(2), Ty::I64, p2)],
        };

        // fid 1: RawTable<T>::reserve_rehash(self, add) -> TailCall reserve_rehash_inner(self, add, 16)
        let mut f_rr = SsaFn::new(1, m.names[1].to_string());
        let b1 = f_rr.new_block();
        let q0 = f_rr.new_val(Ty::I64);
        let q1 = f_rr.new_val(Ty::I64);
        let c16 = f_rr.new_val(Ty::I64);
        f_rr.params = vec![(AbiReg::Gpr(0), Ty::I64, q0), (AbiReg::Gpr(1), Ty::I64, q1)];
        f_rr.blocks[b1.index()].insts = vec![
            Inst::Param { dst: q0, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: q1, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: c16, ty: Ty::I64, val: 16 },
        ];
        f_rr.blocks[b1.index()].term = Terminator::TailCall {
            target: CallTarget::Direct(2),
            args: vec![(AbiReg::Gpr(0), Ty::I64, q0), (AbiReg::Gpr(1), Ty::I64, q1), (AbiReg::Gpr(2), Ty::I64, c16)],
        };

        // fid 0: RawTable<T>::insert -> calls cold reserve_rehash
        let mut f_ins = SsaFn::new(0, m.names[0].to_string());
        let b0 = f_ins.new_block();
        let i0 = f_ins.new_val(Ty::I64);
        let i1 = f_ins.new_val(Ty::I64);
        let ir = f_ins.new_val(Ty::I64);
        f_ins.params = vec![(AbiReg::Gpr(0), Ty::I64, i0), (AbiReg::Gpr(1), Ty::I64, i1)];
        f_ins.blocks[b0.index()].insts = vec![
            Inst::Param { dst: i0, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: i1, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::I64, i0), (AbiReg::Gpr(1), Ty::I64, i1)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, ir)],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f_ins.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ir)]);

        let mut fns = vec![Some(f_ins), Some(f_rr), Some(f_rri), Some(f_resize)];
        mark_cold_fns(&mut fns, &m);
        assert!(fns[1].as_ref().unwrap().is_cold, "RawTable::reserve_rehash must remain cold");
        assert!(!fns[2].as_ref().unwrap().is_cold, "RawTableInner::reserve_rehash_inner must NOT be marked cold");

        let (inl, _) = run_with_ranges(&mut fns, &m, &OptConfig::for_mode(3), None);
        assert!(
            inl >= 2,
            "resize_inner -> reserve_rehash_inner -> reserve_rehash must inline (got {inl}; rr_term={:?}, rri_term={:?})",
            fns[1].as_ref().unwrap().blocks.iter().map(|b| &b.term).collect::<Vec<_>>(),
            fns[2].as_ref().unwrap().blocks.iter().map(|b| &b.term).collect::<Vec<_>>(),
        );
        let rr_has_direct_call = fns[1].as_ref().unwrap().blocks.iter().any(|b| {
            matches!(b.term, Terminator::TailCall { target: CallTarget::Direct(_), .. })
                || b.insts.iter().any(|i| matches!(i, Inst::Call(ci) if matches!(ci.target, CallTarget::Direct(_))))
        });
        assert!(!rr_has_direct_call, "RawTable::reserve_rehash must have inlined reserve_rehash_inner + resize_inner!");
        let ins_still_calls_rr = fns[0].as_ref().unwrap().blocks.iter().any(|b| {
            b.insts.iter().any(|i| matches!(i, Inst::Call(ci) if ci.target == CallTarget::Direct(1)))
        });
        assert!(ins_still_calls_rr, "RawTable::insert must NOT inline cold RawTable::reserve_rehash!");
    }

    /// Wave 125 (`#3560 #6`): 2-node mutually-recursive SCC (`lex_token_trees <-> lex_token_tree`) where the
    /// sole-caller peer (`call_cnt == 1 && !addr_taken`, ~160 insts) is called inside the main token loop must
    /// inline at `-O3`, turning mutual recursion into direct self-recursion with zero code duplication!
    #[test]
    fn wave125_small_mutual_scc_inlines_single_caller_loop_peer() {
        let mut m = empty_mod(2, 0);
        m.names = vec!["Lexer::lex_token_trees".into(), "Lexer::lex_token_tree".into()];
        m.exports = vec![("lex_token_trees".into(), 0)];

        // fid 0: lex_token_trees(n) — loop calling fid 1 (lex_token_tree)
        let mut f0 = SsaFn::new(0, m.names[0].to_string());
        let b0 = f0.new_block();
        let b_loop = f0.new_block();
        let b_exit = f0.new_block();
        let p0 = f0.new_val(Ty::I64);
        let phi = f0.new_val(Ty::I64);
        let r1 = f0.new_val(Ty::I64);
        let next = f0.new_val(Ty::I64);
        f0.params = vec![(AbiReg::Gpr(0), Ty::I64, p0)];
        f0.blocks[b0.index()].insts = vec![Inst::Param { dst: p0, ty: Ty::I64, reg: AbiReg::Gpr(0) }];
        f0.blocks[b0.index()].term = Terminator::Jump(b_loop);
        f0.blocks[b_loop.index()].phis = vec![Phi { dst: phi, ty: Ty::I64, args: vec![(b0, p0), (b_loop, next)] }];
        f0.blocks[b_loop.index()].insts = vec![
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::I64, phi)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r1)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBinImm { dst: next, ty: Ty::I64, op: IntBinOp::Sub, lhs: r1, imm: 1 },
        ];
        f0.blocks[b_loop.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: crate::ir::ICmpOp::UGt,
            lhs: next,
            imm: 1,
            then_bb: b_loop,
            else_bb: b_exit,
        };
        f0.blocks[b_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, next)]);

        // fid 1: lex_token_tree(x) — ~160 insts + recursive branch calling fid 0 on OpenDelim
        let mut f1 = SsaFn::new(1, m.names[1].to_string());
        let e1 = f1.new_block();
        let b_rec = f1.new_block();
        let b_tok = f1.new_block();
        let q0 = f1.new_val(Ty::I64);
        f1.params = vec![(AbiReg::Gpr(0), Ty::I64, q0)];
        f1.blocks[e1.index()].insts = vec![Inst::Param { dst: q0, ty: Ty::I64, reg: AbiReg::Gpr(0) }];
        let mut acc = q0;
        for _ in 0..150 {
            let nxt = f1.new_val(Ty::I64);
            f1.blocks[e1.index()].insts.push(Inst::IntBinImm {
                dst: nxt,
                ty: Ty::I64,
                op: IntBinOp::Add,
                lhs: acc,
                imm: 1,
            });
            acc = nxt;
        }
        f1.blocks[e1.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: crate::ir::ICmpOp::Eq,
            lhs: acc,
            imm: 0,
            then_bb: b_rec,
            else_bb: b_tok,
        };
        let r0 = f1.new_val(Ty::I64);
        f1.blocks[b_rec.index()].insts = vec![Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(0),
            args: vec![(AbiReg::Gpr(0), Ty::I64, acc)],
            rets: vec![(AbiReg::Gpr(0), Ty::I64, r0)],
            lpad: None,
            lpad_catch: false,
        }))];
        f1.blocks[b_rec.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r0)]);
        f1.blocks[b_tok.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);

        let mut fns = vec![Some(f0), Some(f1)];
        let (inl, _) = run_with_ranges(&mut fns, &m, &OptConfig::for_mode(3), None);
        assert!(inl >= 1, "sole-caller 160-inst peer lex_token_tree in 2-node SCC must inline at -O3 (got {inl})");
        let calls_f1 = fns[0].as_ref().unwrap().blocks.iter().any(|b| {
            b.insts.iter().any(|i| matches!(i, Inst::Call(ci) if ci.target == CallTarget::Direct(1)))
        });
        assert!(!calls_f1, "lex_token_trees must have inlined lex_token_tree!");
    }

    /// Wave 125 (`#3560 #5`): Low-fanout (`call_cnt <= 8`) pure-leaf `#[inline]` integer search helper
    /// (`TyCtxt::hir_body_owned_by` ~160 insts) must inline into medium callers (~500 insts) at `-O3`,
    /// while high-fanout (`call_cnt >= 16`) medium callers stay gated against I-cache bloat.
    #[test]
    fn wave125_compact_leaf_probe_helper_low_fanout_medium_caller() {
        let sum = CalleeSummary {
            eligible: true,
            is_leaf: true,
            has_loop: true,
            has_vec_or_fp: false,
            has_lpad: false,
            hint: FN_HINT_INLINE,
            eff_cost: 170,
            hot_insts: 170,
            total_insts: 230,
            ..CalleeSummary::default()
        };
        let b_o3 = InlineBudget::for_mode(3);
        let b_o2 = InlineBudget::for_mode(2);
        assert!(
            should_inline_with_raw(sum, 230, false, 6, 0, false, 3, 520, 0, false, false, &b_o3),
            "low-fanout (call_cnt=6) #[inline] pure-leaf integer probe helper must inline into 520-inst caller at -O3"
        );
        assert!(
            !should_inline_with_raw(sum, 230, false, 20, 0, false, 3, 520, 0, false, false, &b_o3),
            "high-fanout (call_cnt=20) helper must NOT inline into 520-inst depth-0 caller"
        );
        assert!(
            !should_inline_with_raw(sum, 230, false, 6, 0, false, 3, 520, 0, false, false, &b_o2),
            "monotone: -O2 must stay conservative on 230-inst multi-caller loop helper"
        );
        // Wave 128 (`#3689`): large (220-eff / 320-raw) or non-loop leaf helpers must NOT clone into 600-inst
        // multi-caller hot `__text` callers.
        let non_loop_big = CalleeSummary { has_loop: false, eff_cost: 220, hot_insts: 220, total_insts: 320, ..sum };
        assert!(
            !should_inline_with_raw(non_loop_big, 320, false, 6, 0, false, 3, 600, 0, false, false, &b_o3),
            "320-inst non-loop leaf must NOT bloat 600-inst hot caller"
        );
    }

    /// Wave 126 (`#3569` / `#3611` `blake3::portable::round`): A `#[inline(always)]` pure-leaf computational kernel
    /// (~320 hot insts) called 7× solely from one caller (`compress_pre`) with a stack state ptr & const round index
    /// must inline all 7 calls at `-O3` so `[u32; 16]` state promotes to registers via SROA, while the same kernel
    /// shared across 2 callers stays outlined.
    #[test]
    fn wave126_sole_caller_always_leaf_inlines_blake3_round_7x() {
        let make_round = |fid: u32| -> SsaFn {
            let mut f = SsaFn::new(fid, "blake3::portable::round".into());
            let b = f.new_block();
            let p_state = f.new_val(Ty::Ptr);
            let p_round = f.new_val(Ty::I64);
            f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p_state), (AbiReg::Gpr(1), Ty::I64, p_round)];
            f.blocks[b.index()].insts = vec![
                Inst::Param { dst: p_state, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: p_round, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            ];
            let mut acc = p_round;
            for _ in 0..310 {
                let nxt = f.new_val(Ty::I64);
                f.blocks[b.index()].insts.push(Inst::IntBinImm {
                    dst: nxt,
                    ty: Ty::I64,
                    op: IntBinOp::Add,
                    lhs: acc,
                    imm: 1,
                });
                acc = nxt;
            }
            f.blocks[b.index()].insts.push(Inst::Store { ty: Ty::I64, ptr: p_state, off: 0, val: acc });
            f.blocks[b.index()].term = Terminator::Ret(vec![]);
            f
        };

        let mut m = empty_mod(2, 0);
        m.set_fn_hint(1, FN_HINT_INLINE_ALWAYS);
        m.exports = vec![("compress_pre".into(), 0)];
        let mut f_caller = SsaFn::new(0, "blake3::portable::compress_pre".into());
        let slot = f_caller.new_slot(64, 4, 0);
        let b = f_caller.new_block();
        let sp = f_caller.new_val(Ty::Ptr);
        f_caller.blocks[b.index()].insts.push(Inst::StackAddr { dst: sp, slot, off: 0 });
        for r in 0..7u64 {
            let rc = f_caller.new_val(Ty::I64);
            f_caller.blocks[b.index()].insts.push(Inst::Const { dst: rc, ty: Ty::I64, val: r });
            f_caller.blocks[b.index()].insts.push(Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, sp), (AbiReg::Gpr(1), Ty::I64, rc)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })));
        }
        f_caller.blocks[b.index()].term = Terminator::Ret(vec![]);

        let mut fns = vec![Some(f_caller), Some(make_round(1))];
        let (inl, _) = run_with_ranges(&mut fns, &m, &OptConfig::for_mode(3), None);
        assert_eq!(inl, 7, "all 7 blake3::portable::round calls must inline into sole caller compress_pre!");
    }
}
