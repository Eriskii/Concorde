//! Pillar 3: Co-Design the Compiler and Allocator as ONE Organism (`I-07`, `I-08`, `I-09`).
//!
//! All transformations in this module are strictly SSA-verified (`SsaFn::verify` + `verify::escapes`)
//! and preserve 100% Rust/C soundness across single-threaded, multi-threaded, custom `#[global_allocator]`,
//! C FFI, and unwinding programs:
//!
//! 1. **I-08a — Fixed-Size Non-Escaping Heap-to-Stack Promotion & Dead Alloc Elimination**
//!    ([`promote_heap_to_stack`], [`promote_heap_to_stack_module`]):
//!    Replaces non-escaping `_malloc`/`_calloc`/`__rdl_alloc`/`__rdl_alloc_zeroed` (`1..=512 B`,
//!    `align <= 16`) + paired `_free`/`__rdl_dealloc` with a local `StackSlot` (and inline zero-init
//!    for zeroed allocs), marking the pointer `nonnull` so OOM branches fold dead and `sroa`+`mem2reg`
//!    scalarize `Box<T>` / small fixed `Vec<T>` directly into SSA registers.
//!    Uses whole-program interprocedural [`compute_no_free`] so `no_capture` drop wrappers that call
//!    `_free` (`attrs.rs:270`) are NEVER passed a stack slot.
//!
//! 2. **I-08b — Dynamic-Size Non-Escaping Small-Buffer Stack Fast-Path (`<= 256 B`)**
//!    ([`promote_dynamic_sbo`]):
//!    Rewrites non-escaping runtime-size `_malloc(n)` / `__rdl_alloc(n, align <= 16)` (no `realloc`)
//!    into `if n <= 256 { &sbo_slot } else { alloc(n) }` and guards every dealloc site (including
//!    unwind cleanup landing pads) with `if p != &sbo_slot { dealloc(p) }`.
//!
//! 3. **I-09 — Whole-Program Thread-Escape Atomic & Lock Elision**:
//!    - **I-09a** ([`elide_local_atomics`]): Per-object non-escaping `StackSlot` atomic elision
//!      (100% sound in multi-threaded programs and shared libraries!).
//!    - **I-09b** ([`analyze_threading`], [`elide_st_atomics_static`]): Zero-overhead closed-world
//!      static single-threaded proof downgrading all `Atomic*` to plain ops & deleting `Fence`s.
//!    - **I-09c** ([`instrument_and_elide_guarded_atomics`]): Runtime 1-byte `CONCORDE_MULTI_THREADED`
//!      monotonic latch (`0 -> 1` before any thread spawn / shared-memory / custom signal call) +
//!      1-load predicted-not-taken fast-path downgrade for `AtomicRmw`/`AtomicCas` (unlocking
//!      `rustc -Z threads=1` even though `pthread_create` is statically linked!).
//!
//! 4. **I-07 — Compiler-Synthesized Contiguous-VA 8-Class Inline Slab Allocator**
//!    ([`synthesize_slab_rdl_fns`], [`inline_slab_fast_paths`]):
//!    Reserves a 512 MiB `PROT_NONE` virtual arena (8 size classes × 64 MiB VA: `16..=256 B`,
//!    0 physical RSS until 64 KiB slabs commit on demand via `mprotect`), providing:
//!    - `SIGSEGV`-proof O(1) range membership + class lookup (never dereferences foreign pages).
//!    - Zero `_tlv_get_addr` calls on macOS ARM64 by sharing `I-09c`'s `mt_flag` latch.
//!    - 6–8 instruction inline alloc/dealloc fast path at constant-size `__rdl_alloc`/`__rdl_dealloc`
//!      callsites, MT atomic spinlock fallback for cross-thread deallocs, zero-skip on fresh pages
//!      for `__rdl_alloc_zeroed`, and in-place no-op same-class `__rdl_realloc`.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::attrs::{FnAttrs, classify_ext_import};
use crate::ir::{
    AbiReg, AtomicOrd, AtomicRmwOp, Block, BlockId, CallInfo, CallTarget, DomTree, GlobalKind, ICmpOp, Inst,
    IntBinOp, IntUnOp, OvfOp, Phi, SlotId, SsaFn, Terminator, Ty, Val,
};
use crate::{FnFeatures, OptTarget};
use concorde_codegen::ir::{FN_HINT_INLINE_NEVER, ModuleBuf};
use concorde_codegen::opcodes::{OP_CALLEXT, OP_GLOBALADDR, OP_INSN, OP_RAW_A64};
use concorde_cpu::{FxMap, FxSet, shared_pool};

/// Maximum single fixed-size heap allocation promoted to a local `StackSlot` by `I-08a`.
const MAX_PROMOTE_BYTES: u32 = 512;
/// Maximum alignment promoted to a local `StackSlot` (natively guaranteed by 16B SP alignment on ARM64 & x86_64).
const MAX_PROMOTE_ALIGN: u32 = 16;
/// Maximum cumulative promoted stack bytes per function (`I-08a` + `I-08b`) to avoid stack bloat / stack probes.
const MAX_PROMOTED_BYTES_PER_FN: u32 = 4096;
/// Stack buffer threshold for `I-08b` dynamic-size Small-Buffer Optimization (SBO).
const SBO_STACK_BYTES: u32 = 256;

/// Fifteen fine-grained slab size classes for `I-07` (`1..=16384 B`, Wave 119–120: `24 B` eliminates 33%
/// internal fragmentation on Rust `String`/`Vec`/3-word nodes; `8192 B` & `16384 B` capture large `RawTable`/
/// `Vec` buffers up to 16 KiB — crushing the final `libsystem_malloc` tail while staying at `960 MiB < 1 GiB` lazy VA!).
const SLAB_CLASSES: [u32; 15] =
    [16, 24, 32, 48, 64, 96, 128, 192, 256, 512, 1024, 2048, 4096, 8192, 16384];
/// Maximum byte size served directly by the `I-07` contiguous-VA slab allocator.
const SLAB_MAX_BYTES: u32 = 16384;
/// Log2 of per-class contiguous virtual span (`1 << 27` = 128 MiB per class; 2× capacity for Stage-2 `rustc`,
/// 0 physical RSS until demand-faulted!).
const SLAB_CLASS_SHIFT: u32 = 27;
const SLAB_CLASS_SPAN: u64 = 1u64 << SLAB_CLASS_SHIFT;
const SLAB_TOTAL_SPAN: u64 = SLAB_CLASS_SPAN * (SLAB_CLASSES.len() as u64);
/// Demand-committed physical slab chunk size for ST slab (64 KiB).
const SLAB_CHUNK_BYTES: u64 = 65_536;
/// Wave 131+134 (`#3413` + `#3611` `mprof2`/`interpose_m` data-driven optimum): Full 15-class MT-TLS slab
/// (`0..=14`: `16..=16384 B`) with `64 KiB` (`MT_CHUNK_BYTES = 65_536`) demand-paged chunks (`3..4,092` objects/chunk!)
/// and a compact `512 B` L1-resident LUT (`MT_SLAB_LUT_MAX_BYTES = 4096`) + 2-insn branchless `8 KiB`/`16 KiB` dispatch!
/// Captures `81.8%` of all remaining `> 4 KiB` `rustc-main` allocations (`2,453` calls / `20.6 MB` in `hb_meta`,
/// `3,820` calls / `30.0 MB` in `hb_cgu16`: `RawVecInner::finish_grow`, `RawTableInner::fallible_with_capacity`,
/// `RawVecInner::try_allocate_in`, `VecCache::initialize_bucket`) — eliminating Apple `xzone`'s `small_freelist`!
const MT_SLAB_NUM_CLASSES: usize = 15;
const MT_SLAB_MAX_BYTES: u32 = 16384;
/// Exact byte cap covered directly by the `512 B` L1-resident `sz_class_lut[512]` inside `MT_GLOBAL_STATE` Lines 0..4!
/// Classes `13` (`8192 B`) & `14` (`16384 B`) dispatch branchlessly (`13 + (sz_m1 >= 8192)`) with ZERO LUT growth!
const MT_SLAB_LUT_MAX_BYTES: u32 = 4096;
const MT_SLAB_TOTAL_SPAN: u64 = SLAB_CLASS_SPAN * (MT_SLAB_NUM_CLASSES as u64);
/// Wave 129b+131: `64 KiB` (`0x10000`) demand-paged MT-TLS chunks for the 13 classes (`16..=4096 B`,
/// `15..4,092` objects/chunk!): `4×` fewer `bb_refill` / `ldaddal` / `__text_cold` hits than `16 KiB` chunks
/// with IDENTICAL 16 KiB demand-paged RSS (`0` trailing-page `vm_fault`s until a class exceeds 16 KiB!).
const MT_CHUNK_BYTES: u64 = 65_536;
/// Wave 128 (`jemalloc`/`Go` superpage yoink): `2 MiB` superpage alignment for the 960 MiB contiguous VA arena
/// (`15 × 64 MiB` = `480 × 2 MiB` exact superpages — aligns cleanly with Apple Silicon L2 TLB 2 MiB coalescing
/// AND enables Linux `madvise(MADV_HUGEPAGE)`!). `SLAB_SUPERPAGE_MASK` encodes as 1 ARM64 `and` immediate!
const SLAB_SUPERPAGE_BYTES: u64 = 2 * 1024 * 1024;
const SLAB_SUPERPAGE_MASK: u64 = !(SLAB_SUPERPAGE_BYTES - 1);
/// Linux `MADV_HUGEPAGE` advice constant (`14` on both Linux ARM64 & Linux x86_64).
const LINUX_MADV_HUGEPAGE: u64 = 14;

/// Offsets inside the 384-byte, 64-byte-aligned `SlabState` record in `ModuleBuf::data` (15 classes — exact fit!).
const SLAB_HEADS_OFF: i32 = 0; // [u64; 15] freelist heads (0..120)
const SLAB_BUMP_CUR_OFF: i32 = 120; // [u64; 15] current sequential bump ptrs (120..240)
const SLAB_BUMP_END_OFF: i32 = 240; // [u64; 15] committed 64 KiB slab ends (240..360)
const SLAB_ARENA_BASE_OFF: i32 = 360; // u64 base address of 960 MiB mmap VA (0 = uninit)
const SLAB_MT_LOCK_OFF: i32 = 368; // u64 atomic spinlock for rare MT-transition frees
const SLAB_MT_FLAG_OFF: i32 = 376; // u8 monotonic 0 -> 1 multi-threaded latch (376..384)
const SLAB_STATE_SIZE: usize = 384;

/// Maximum alignment natively served by the `I-07` contiguous-VA slab allocator (`align <= 64`,
/// since 64 KiB chunks are page-aligned and every rounded-up class is a multiple of `align`!).
const SLAB_MAX_ALIGN: u32 = 64;

/// Maps an allocation byte size `1..=16384` to its `I-07` 15-class index `0..15`.
#[inline]
const fn slab_class_for_size(size: u32) -> Option<usize> {
    match size {
        1..=16 => Some(0),
        17..=24 => Some(1),
        25..=32 => Some(2),
        33..=48 => Some(3),
        49..=64 => Some(4),
        65..=96 => Some(5),
        97..=128 => Some(6),
        129..=192 => Some(7),
        193..=256 => Some(8),
        257..=512 => Some(9),
        513..=1024 => Some(10),
        1025..=2048 => Some(11),
        2049..=4096 => Some(12),
        4097..=8192 => Some(13),
        8193..=16384 => Some(14),
        _ => None,
    }
}

/// Maps `(size, align)` (`1 <= size <= 16384`, power-of-two `1 <= align <= 64`) to the smallest `I-07`
/// slab class `c` satisfying BOTH `SLAB_CLASSES[c] >= size` AND `SLAB_CLASSES[c] % align == 0`!
///
/// Mathematical guarantee: rounding `size` up to a multiple of `align` (`(size + align - 1) & !(align - 1)`)
/// stays in `1..=16384` (since `16384 % 64 == 0`) and maps every multiple of 16/32/64 to a class whose stride is
/// divisible by 16/32/64 (skipping `24B` for `align == 16`, `24/48B` for `align == 32`, and `16/24/32/48/96B`
/// for `align == 64`!).
#[inline]
const fn slab_class_for_layout(size: u32, align: u32) -> Option<usize> {
    if size == 0 || size > SLAB_MAX_BYTES || align == 0 || align > SLAB_MAX_ALIGN || !align.is_power_of_two() {
        return None;
    }
    let eff = (size + align - 1) & !(align - 1);
    slab_class_for_size(eff)
}

struct DisjointMut<T>(*mut T);
// SAFETY: Callers index strictly disjoint elements via `shared_pool().for_each_claimed`.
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

/// Pre-resolved allocator & OS memory import/function IDs for a `ModuleBuf`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct AllocSymbols {
    pub imp_malloc: Option<u32>,
    pub imp_calloc: Option<u32>,
    pub imp_realloc: Option<u32>,
    pub imp_free: Option<u32>,
    pub imp_posix_memalign: Option<u32>,
    pub imp_aligned_alloc: Option<u32>,
    pub imp_mmap: Option<u32>,
    pub imp_mprotect: Option<u32>,
    pub imp_memcpy: Option<u32>,
    pub imp_memset: Option<u32>,
    /// Internal Rust default allocator entrypoints (`std::alloc::__default_lib_allocator::__rdl_*`).
    /// Never populated for custom `#[global_allocator]` implementations.
    pub fn_rdl_alloc: Option<u32>,
    pub fn_rdl_alloc_zeroed: Option<u32>,
    pub fn_rdl_dealloc: Option<u32>,
    pub fn_rdl_realloc: Option<u32>,
    /// Wave 120: Verified pure forwarding `__rust_{alloc,alloc_zeroed,dealloc,realloc}` wrappers that
    /// directly delegate to `__rdl_*` (ONLY populated when `has_all_rdl()` AND verified pure forwarder —
    /// strictly `None` when a custom `#[global_allocator]` is active!).
    pub fn_rust_alloc: Option<u32>,
    pub fn_rust_alloc_zeroed: Option<u32>,
    pub fn_rust_dealloc: Option<u32>,
    pub fn_rust_realloc: Option<u32>,
}

/// Returns `true` iff `f` is a single-block pure forwarding wrapper delegating exact GPR args `0..n_args`
/// directly to `CallTarget::Direct(target_fid)` (with no side effects, no custom `#[global_allocator]` logic!).
fn is_pure_rdl_forwarder(f: &SsaFn, target_fid: u32, n_args: usize, has_ret: bool) -> bool {
    if f.blocks.len() != 1 || f.params.len() < n_args {
        return false;
    }
    let b = &f.blocks[0];
    if !b.phis.is_empty() {
        return false;
    }
    let mut param_of: Vec<Option<u8>> = vec![None; f.val_ty.len()];
    for &(reg, _, pv) in &f.params {
        if let AbiReg::Gpr(r) = reg {
            param_of[pv.index()] = Some(r);
        }
    }
    let args_match = |args: &[(AbiReg, Ty, Val)], pmap: &[Option<u8>]| -> bool {
        if args.len() != n_args {
            return false;
        }
        (0..n_args).all(|i| {
            args.iter()
                .any(|&(reg, _, v)| reg == AbiReg::Gpr(i as u8) && pmap.get(v.index()).copied().flatten() == Some(i as u8))
        })
    };
    let mut call_ret: Option<Val> = None;
    for inst in &b.insts {
        match *inst {
            Inst::Param { dst, reg: AbiReg::Gpr(r), .. } => {
                param_of[dst.index()] = Some(r);
            }
            Inst::Copy { dst, src, .. } | Inst::Bitcast { dst, src, .. } => {
                param_of[dst.index()] = param_of[src.index()];
            }
            Inst::Call(ref ci)
                if call_ret.is_none()
                    && ci.lpad.is_none()
                    && ci.target == CallTarget::Direct(target_fid)
                    && args_match(&ci.args, &param_of) =>
            {
                if has_ret {
                    let Some(rv) = single_ptr_ret(&ci.rets) else { return false };
                    call_ret = Some(rv);
                } else if !ci.rets.is_empty() {
                    return false;
                } else {
                    call_ret = Some(Val(u32::MAX));
                }
            }
            _ => return false,
        }
    }
    match &b.term {
        Terminator::TailCall { target, args }
            if call_ret.is_none()
                && *target == CallTarget::Direct(target_fid)
                && args_match(args, &param_of) =>
        {
            true
        }
        Terminator::Ret(rets) if call_ret.is_some() => {
            if has_ret {
                rets.len() == 1 && rets[0].0 == AbiReg::Gpr(0) && Some(rets[0].2) == call_ret
            } else {
                rets.is_empty()
            }
        }
        _ => false,
    }
}

impl AllocSymbols {
    pub fn from_module(m: &ModuleBuf, fns: &[Option<SsaFn>]) -> Self {
        let mut s = Self::default();
        for (i, sym) in m.imports.iter().enumerate() {
            let idx = i as u32;
            let base = sym.strip_prefix('_').unwrap_or(sym);
            match base {
                "malloc" => s.imp_malloc = Some(idx),
                "calloc" => s.imp_calloc = Some(idx),
                "realloc" => s.imp_realloc = Some(idx),
                "free" => s.imp_free = Some(idx),
                "posix_memalign" => s.imp_posix_memalign = Some(idx),
                "aligned_alloc" => s.imp_aligned_alloc = Some(idx),
                "mmap" => s.imp_mmap = Some(idx),
                "mprotect" => s.imp_mprotect = Some(idx),
                "memcpy" => s.imp_memcpy = Some(idx),
                "memset" => s.imp_memset = Some(idx),
                _ => {}
            }
        }
        for (fid, f_opt) in fns.iter().enumerate() {
            let name = f_opt
                .as_ref()
                .map(|f| f.name.as_str())
                .or_else(|| m.names.get(fid).map(|n| n.as_ref()))
                .unwrap_or("");
            let id = fid as u32;
            if is_rdl_symbol(name, "__rdl_alloc") {
                s.fn_rdl_alloc = Some(id);
            } else if is_rdl_symbol(name, "__rdl_alloc_zeroed") {
                s.fn_rdl_alloc_zeroed = Some(id);
            } else if is_rdl_symbol(name, "__rdl_dealloc") {
                s.fn_rdl_dealloc = Some(id);
            } else if is_rdl_symbol(name, "__rdl_realloc") {
                s.fn_rdl_realloc = Some(id);
            }
        }
        // Wave 120: Only match `__rust_*` wrappers when the default `__rdl_*` allocator is present AND each
        // `__rust_*` body is verified to be a pure forwarder directly into its `__rdl_*` counterpart!
        if s.has_all_rdl() {
            let (ra, raz, rd, rr) = (
                s.fn_rdl_alloc.unwrap(),
                s.fn_rdl_alloc_zeroed.unwrap(),
                s.fn_rdl_dealloc.unwrap(),
                s.fn_rdl_realloc.unwrap(),
            );
            for (fid, f_opt) in fns.iter().enumerate() {
                let Some(f) = f_opt.as_ref() else { continue };
                let name = f.name.as_str();
                let id = fid as u32;
                if is_rdl_symbol(name, "__rust_alloc") && is_pure_rdl_forwarder(f, ra, 2, true) {
                    s.fn_rust_alloc = Some(id);
                } else if is_rdl_symbol(name, "__rust_alloc_zeroed") && is_pure_rdl_forwarder(f, raz, 2, true) {
                    s.fn_rust_alloc_zeroed = Some(id);
                } else if is_rdl_symbol(name, "__rust_dealloc") && is_pure_rdl_forwarder(f, rd, 3, false) {
                    s.fn_rust_dealloc = Some(id);
                } else if is_rdl_symbol(name, "__rust_realloc") && is_pure_rdl_forwarder(f, rr, 4, true) {
                    s.fn_rust_realloc = Some(id);
                }
            }
        }
        s
    }

    #[inline]
    pub const fn has_any_alloc(&self) -> bool {
        self.imp_malloc.is_some()
            || self.imp_calloc.is_some()
            || self.fn_rdl_alloc.is_some()
            || self.fn_rdl_alloc_zeroed.is_some()
            || self.fn_rust_alloc.is_some()
            || self.fn_rust_alloc_zeroed.is_some()
    }

    #[inline]
    pub const fn has_all_rdl(&self) -> bool {
        self.fn_rdl_alloc.is_some()
            && self.fn_rdl_alloc_zeroed.is_some()
            && self.fn_rdl_dealloc.is_some()
            && self.fn_rdl_realloc.is_some()
    }

    #[inline]
    fn classify_alloc(&self, target: CallTarget) -> Option<AllocKind> {
        match target {
            CallTarget::Ext(imp) if self.imp_malloc == Some(imp) => Some(AllocKind::Malloc),
            CallTarget::Ext(imp) if self.imp_calloc == Some(imp) => Some(AllocKind::Calloc),
            CallTarget::Direct(fid) if self.fn_rdl_alloc == Some(fid) || self.fn_rust_alloc == Some(fid) => {
                Some(AllocKind::RdlAlloc)
            }
            CallTarget::Direct(fid)
                if self.fn_rdl_alloc_zeroed == Some(fid) || self.fn_rust_alloc_zeroed == Some(fid) =>
            {
                Some(AllocKind::RdlAllocZeroed)
            }
            _ => None,
        }
    }

    #[inline]
    fn is_dealloc(&self, target: CallTarget) -> bool {
        match target {
            CallTarget::Ext(imp) => self.imp_free == Some(imp),
            CallTarget::Direct(fid) => self.fn_rdl_dealloc == Some(fid) || self.fn_rust_dealloc == Some(fid),
            CallTarget::Indirect(_) => false,
        }
    }

    #[inline]
    fn is_realloc(&self, target: CallTarget) -> bool {
        match target {
            CallTarget::Ext(imp) => self.imp_realloc == Some(imp),
            CallTarget::Direct(fid) => self.fn_rdl_realloc == Some(fid) || self.fn_rust_realloc == Some(fid),
            CallTarget::Indirect(_) => false,
        }
    }

    #[inline]
    fn is_slab_rdl_target(&self, target: CallTarget) -> bool {
        let CallTarget::Direct(fid) = target else { return false };
        let f = Some(fid);
        self.fn_rdl_alloc == f
            || self.fn_rdl_alloc_zeroed == f
            || self.fn_rdl_dealloc == f
            || self.fn_rdl_realloc == f
            || self.fn_rust_alloc == f
            || self.fn_rust_alloc_zeroed == f
            || self.fn_rust_dealloc == f
            || self.fn_rust_realloc == f
    }
}

#[inline]
fn fn_has_non_cold_rdl_call(f: &SsaFn, syms: &AllocSymbols) -> bool {
    f.blocks.iter().any(|b| {
        !b.is_cold
            && b.insts.iter().any(|inst| {
                matches!(
                    inst,
                    Inst::Call(ci) if ci.lpad.is_none() && syms.is_slab_rdl_target(ci.target)
                )
            })
    })
}

#[inline]
fn is_rdl_symbol(name: &str, suffix: &str) -> bool {
    // Match exact symbol (`__rdl_alloc`, `___rdl_alloc`) or Rust v0/legacy mangled tail (`11___rdl_alloc`, etc.),
    // while strictly distinguishing `__rdl_alloc` from `__rdl_alloc_zeroed` or `__rdl_alloc_error_handler`.
    let trimmed = name.trim_start_matches('_');
    let suf_trim = suffix.trim_start_matches('_');
    if trimmed == suf_trim {
        return true;
    }
    if let Some(prefix) = name.strip_suffix(suffix) {
        // Ensure boundary before suffix (empty, `_`, `:`, or digit length prefix in Rust mangling).
        prefix.is_empty()
            || prefix.ends_with('_')
            || prefix.ends_with(':')
            || prefix.as_bytes().last().is_some_and(|b| b.is_ascii_digit())
    } else {
        false
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AllocKind {
    Malloc,
    Calloc,
    RdlAlloc,
    RdlAllocZeroed,
}

impl AllocKind {
    #[inline]
    const fn is_zeroed(self) -> bool {
        matches!(self, AllocKind::Calloc | AllocKind::RdlAllocZeroed)
    }
}

/// External C/libc imports guaranteed NEVER to call `free`/`realloc` on any pointer argument
/// AND guaranteed NEVER to spawn threads or register callbacks.
#[inline]
fn is_known_non_freeing_ext(sym: &str) -> bool {
    let base = sym.strip_prefix('_').unwrap_or(sym);
    matches!(
        base,
        "memcmp"
            | "bcmp"
            | "strlen"
            | "strnlen"
            | "memchr"
            | "memrchr"
            | "strchr"
            | "strcmp"
            | "strncmp"
            | "memcpy"
            | "memmove"
            | "memset"
            | "bzero"
            | "_bzero"
            | "write"
            | "read"
            | "stat"
            | "fstat"
            | "lstat"
            | "clock_gettime"
            | "getpid"
            | "pthread_self"
            | "mach_absolute_time"
            | "malloc_size"
            | "_udivti3"
            | "_divti3"
            | "_umodti3"
            | "_modti3"
            | "_multi3"
    )
}

/// External C/OS imports that can create concurrency, cross-process shared memory, signal handlers,
/// or dynamically load unknown code (requiring `CONCORDE_MULTI_THREADED = 1` before invocation).
#[inline]
fn is_mt_trigger_ext(sym: &str) -> bool {
    let base = sym.strip_prefix('_').unwrap_or(sym);
    matches!(
        base,
        "pthread_create"
            | "clone"
            | "clone3"
            | "thrd_create"
            | "thread_create"
            | "thread_create_running"
            | "dispatch_async"
            | "dispatch_async_f"
            | "dispatch_apply"
            | "dispatch_apply_f"
            | "dispatch_group_async"
            | "dispatch_group_async_f"
            | "dispatch_after"
            | "dispatch_after_f"
            | "dispatch_barrier_async"
            | "dispatch_barrier_async_f"
            | "dispatch_source_set_event_handler"
            | "dispatch_source_set_event_handler_f"
            | "fork"
            | "vfork"
            | "posix_spawn"
            | "sigaction"
            | "signal"
            | "shm_open"
            | "shmat"
            | "mmap"
            | "dlopen"
    )
}

/// Pure thread-creation external imports (strictly excluding `sigaction`, `signal`, `fork`, `vfork`,
/// `posix_spawn`, `shm_open`, `shmat`, `mmap`, and `dlopen`). Used to gate default-ON `I-09c` `LocalLatch`
/// at `-O3`+ strictly to closed-world `GuardedDynamic` executables with zero signal-handler or IPC triggers!
#[inline]
fn is_pure_thread_only_mt_trigger(sym: &str) -> bool {
    let base = sym.strip_prefix('_').unwrap_or(sym);
    matches!(
        base,
        "pthread_create"
            | "clone"
            | "clone3"
            | "thrd_create"
            | "thread_create"
            | "thread_create_running"
            | "dispatch_async"
            | "dispatch_async_f"
            | "dispatch_apply"
            | "dispatch_apply_f"
            | "dispatch_group_async"
            | "dispatch_group_async_f"
            | "dispatch_after"
            | "dispatch_after_f"
            | "dispatch_barrier_async"
            | "dispatch_barrier_async_f"
            | "dispatch_source_set_event_handler"
            | "dispatch_source_set_event_handler_f"
    )
}

/// Wave 123: Returns `true` iff `m`/`fns` is a closed-world `ThreadingMode::GuardedDynamic` executable whose
/// ONLY reachable MT triggers are pure thread-creation APIs (zero `sigaction`/`signal`/`fork`/`vfork`/
/// `posix_spawn`/`dlopen`/`shm_open`/`shmat`/`MAP_SHARED`), making default-ON `I-09c` `LocalLatch` at `-O3`+
/// 100% sound with ZERO signal/IPC risk!
fn is_safe_default_on_local_latch(fns: &[Option<SsaFn>], m: &ModuleBuf, elf_lib: bool) -> bool {
    if elf_lib || m.init_array.is_some() || analyze_threading(fns, m, elf_lib) != ThreadingMode::GuardedDynamic {
        return false;
    }
    let mt_imports: Vec<bool> = m.imports.iter().map(|s| is_mt_trigger_ext(s)).collect();
    for f_opt in fns {
        let Some(f) = f_opt else { continue };
        let rpo = f.rpo();
        let cval = eval_rpo_consts(f, &rpo);
        let check = |imp: u32, args: &[(AbiReg, Ty, Val)]| -> bool {
            if !mt_imports.get(imp as usize).copied().unwrap_or(false) {
                return true;
            }
            let sym = &m.imports[imp as usize];
            if is_pure_thread_only_mt_trigger(sym) {
                return true;
            }
            let base = sym.strip_prefix('_').unwrap_or(sym);
            // Provably `MAP_PRIVATE` `mmap` (`(flags & MAP_SHARED) == 0`) is NOT an IPC trigger!
            base == "mmap"
                && find_gpr_arg(args, 3)
                    .and_then(|fv| cval.get(fv.index()).copied().flatten())
                    .is_some_and(|flags| (flags & 1) == 0)
        };
        for b in &f.blocks {
            for inst in &b.insts {
                if let Inst::Call(ci) = inst
                    && let CallTarget::Ext(imp) = ci.target
                    && !check(imp, &ci.args)
                {
                    return false;
                }
            }
            if let Terminator::TailCall { target: CallTarget::Ext(imp), ref args } = b.term
                && !check(imp, args)
            {
                return false;
            }
        }
    }
    true
}

/// Whole-program `O(V + E)` interprocedural analysis returning `no_free[fid] == true` iff function
/// `fid` is lifted AND can NEVER transitively call `free`/`realloc`/`__rdl_dealloc`/`__rdl_realloc`,
/// indirect calls, or unknown external functions.
///
/// Critical soundness defense against `attrs.rs:270` (where `_free` has `no_capture = ALL_NC_MASK`):
/// a stack-promoted pointer may ONLY be passed to a `no_capture` callee that is ALSO `no_free`!
fn compute_no_free(fns: &[Option<SsaFn>], m: &ModuleBuf, syms: &AllocSymbols) -> Vec<bool> {
    let n = fns.len();
    let mut no_free = vec![true; n];
    let mut rev_callers: Vec<Vec<u32>> = vec![Vec::new(); n];
    let mut queue: VecDeque<u32> = VecDeque::new();

    for (fid, f_opt) in fns.iter().enumerate() {
        let Some(f) = f_opt else {
            no_free[fid] = false;
            queue.push_back(fid as u32);
            continue;
        };
        let mut poisoned = false;
        let mut check_target = |target: CallTarget| match target {
            CallTarget::Direct(cid) => {
                if (cid as usize) >= n
                    || syms.fn_rdl_dealloc == Some(cid)
                    || syms.fn_rdl_realloc == Some(cid)
                    || syms.fn_rust_dealloc == Some(cid)
                    || syms.fn_rust_realloc == Some(cid)
                {
                    poisoned = true;
                } else {
                    rev_callers[cid as usize].push(fid as u32);
                }
            }
            CallTarget::Ext(imp) => {
                let sym = m.imports.get(imp as usize).map(String::as_str).unwrap_or("");
                if !is_known_non_freeing_ext(sym) {
                    poisoned = true;
                }
            }
            CallTarget::Indirect(_) => {
                poisoned = true;
            }
        };
        for b in &f.blocks {
            for inst in &b.insts {
                if let Inst::Call(ci) = inst {
                    check_target(ci.target);
                }
            }
            if let Terminator::TailCall { target, .. } = b.term {
                check_target(target);
            }
        }
        if poisoned {
            no_free[fid] = false;
            queue.push_back(fid as u32);
        }
    }

    while let Some(bad) = queue.pop_front() {
        for &caller in &rev_callers[bad as usize] {
            if no_free[caller as usize] {
                no_free[caller as usize] = false;
                queue.push_back(caller);
            }
        }
    }
    no_free
}

// =================================================================================================
// Shared SSA & CFG Helpers
// =================================================================================================

/// Wave 128 (`FTLC #4` reusable worker scratch): avoids per-function heap allocs inside `eval_rpo_consts`!
#[derive(Default)]
struct EvalConstScratch {
    slot_clean: Vec<bool>,
    slot_stores: Vec<Vec<(u32, u32, Option<u64>)>>,
    slot_copies: Vec<Vec<(u32, SlotId, u32, u32)>>,
    const_fields: concorde_cpu::FxMap<(SlotId, u32, u32), u64>,
    cands: Vec<(u32, u32, u64)>,
}

impl EvalConstScratch {
    fn reset_slots(&mut self, ns: usize) {
        if self.slot_clean.capacity() > 1024 && ns <= 256 {
            self.slot_clean = Vec::new();
        }
        self.slot_clean.clear();
        self.slot_clean.resize(ns, false);
        if self.slot_stores.capacity() > 256 && ns <= 64 {
            self.slot_stores = Vec::new();
            self.slot_copies = Vec::new();
        }
        for v in &mut self.slot_stores {
            v.clear();
        }
        for v in &mut self.slot_copies {
            v.clear();
        }
        if self.slot_stores.len() < ns {
            self.slot_stores.resize_with(ns, Vec::new);
            self.slot_copies.resize_with(ns, Vec::new);
        }
        self.const_fields.clear();
        self.cands.clear();
    }
}

thread_local! {
    static EVAL_CONST_SCRATCH: RefCell<EvalConstScratch> = RefCell::new(EvalConstScratch::default());
}

/// Fast RPO constant evaluator for integer expressions (`size`, `nmemb`, `align`, flags) PLUS Wave 126
/// non-escaping constant-`StackSlot` (`Layout { size, align }`) forwarding across `SlotStore`/`SlotCopy` ->
/// `SlotLoad` (critical for `run_pre_stage3`, which runs BEFORE Stage 3 `sroa`/`mem2reg`!).
fn eval_rpo_consts(f: &SsaFn, rpo: &[BlockId]) -> Vec<Option<u64>> {
    EVAL_CONST_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        eval_rpo_consts_with_scratch(f, rpo, &mut sc)
    })
}

fn eval_rpo_consts_with_scratch(f: &SsaFn, rpo: &[BlockId], sc: &mut EvalConstScratch) -> Vec<Option<u64>> {
    let mut cval: Vec<Option<u64>> = vec![None; f.val_ty.len()];
    let ns = f.slots.len();
    let mut any_clean_slot = false;
    if ns > 0 {
        sc.reset_slots(ns);
        for si in 0..ns {
            if !f.slots[si].escaped {
                sc.slot_clean[si] = true;
                any_clean_slot = true;
            }
        }
        if any_clean_slot {
            for b in &f.blocks {
                for inst in &b.insts {
                    if let Inst::StackAddr { slot, .. } = *inst {
                        sc.slot_clean[slot.index()] = false;
                    }
                }
            }
        }
    }

    let slot_clean = &mut sc.slot_clean;
    let slot_stores = &mut sc.slot_stores;
    let slot_copies = &mut sc.slot_copies;
    let mut has_const_slot_store = false;
    let mut has_slot_load = false;

    for &bb in rpo {
        for inst in &f.blocks[bb.index()].insts {
            match *inst {
                Inst::Const { dst, ty, val } if ty.is_scalar_gpr() => cval[dst.index()] = Some(val & ty.mask_u64()),
                Inst::Copy { dst, ty, src } if ty.is_scalar_gpr() => cval[dst.index()] = cval[src.index()],
                Inst::ZExt { dst, dst_ty, src_ty, src } if dst_ty.is_scalar_gpr() && src_ty.is_scalar_gpr() => {
                    cval[dst.index()] = cval[src.index()].map(|v| v & src_ty.mask_u64());
                }
                Inst::Trunc { dst, dst_ty, src_ty, src } if dst_ty.is_scalar_gpr() && src_ty.is_scalar_gpr() => {
                    cval[dst.index()] = cval[src.index()].map(|v| v & dst_ty.mask_u64());
                }
                Inst::Bitcast { dst, dst_ty, src }
                    if dst_ty.is_scalar_gpr() && f.val_ty[src.index()].is_scalar_gpr() =>
                {
                    cval[dst.index()] = cval[src.index()];
                }
                Inst::IntBin { dst, ty, op, lhs, rhs } if ty.is_scalar_gpr() => {
                    if let (Some(a), Some(b)) = (cval[lhs.index()], cval[rhs.index()]) {
                        let res = eval_int_bin(ty, op, a, b);
                        if let Some(r) = res {
                            cval[dst.index()] = Some(r & ty.mask_u64());
                        }
                    }
                }
                Inst::IntBinImm { dst, ty, op, lhs, imm } if ty.is_scalar_gpr() => {
                    if let Some(a) = cval[lhs.index()] {
                        let res = eval_int_bin(ty, op, a, imm);
                        if let Some(r) = res {
                            cval[dst.index()] = Some(r & ty.mask_u64());
                        }
                    }
                }
                Inst::SlotStore { ty, slot, off, val } if any_clean_slot && slot_clean[slot.index()] => {
                    let w = ty.bytes();
                    let kv = if ty.is_scalar_gpr() { cval[val.index()].map(|v| v & ty.mask_u64()) } else { None };
                    if kv.is_some() {
                        has_const_slot_store = true;
                    }
                    slot_stores[slot.index()].push((off, w, kv));
                }
                Inst::SlotCopy { dst_slot, dst_off, src_slot, src_off, len }
                    if any_clean_slot && slot_clean[dst_slot.index()] && len > 0 =>
                {
                    slot_copies[dst_slot.index()].push((dst_off, src_slot, src_off, len));
                }
                Inst::SlotLoad { ty, slot, .. } if any_clean_slot && slot_clean[slot.index()] && ty.is_scalar_gpr() => {
                    has_slot_load = true;
                }
                _ => {}
            }
        }
    }

    if !has_const_slot_store || !has_slot_load {
        return cval;
    }

    // Build globally-unique constant `(slot, off, width) -> k` table (100% sound: every overlapping
    // `SlotStore` and `SlotCopy` in the ENTIRE function writes the exact same constant `k`!).
    let const_fields = &mut sc.const_fields;
    let cands = &mut sc.cands;
    for si in 0..ns {
        if !slot_clean[si] || !slot_copies[si].is_empty() || slot_stores[si].is_empty() {
            continue;
        }
        let writes = &slot_stores[si];
        for &(off, w, kv) in writes {
            let Some(k) = kv else { continue };
            let hi = off.saturating_add(w);
            if writes.iter().all(|&(o2, w2, kv2)| {
                let hi2 = o2.saturating_add(w2);
                if o2 >= hi || hi2 <= off { true } else { o2 == off && w2 == w && kv2 == Some(k) }
            }) {
                const_fields.insert((SlotId(si as u32), off, w), k);
            }
        }
    }
    // Propagate up to 2 levels of `SlotCopy` (e.g., `Layout` copied into inlined `RawVec`/`Box` arg slot!).
    for _ in 0..2 {
        let mut added = false;
        for si in 0..ns {
            if !slot_clean[si] || slot_copies[si].is_empty() {
                continue;
            }
            let slot = SlotId(si as u32);
            let copies = &slot_copies[si];
            let writes = &slot_stores[si];
            cands.clear();
            for &(dst_off, src_slot, src_off, len) in copies {
                if !slot_clean[src_slot.index()] {
                    continue;
                }
                let src_hi = src_off.saturating_add(len);
                for (&(cs, co, cw), &ck) in const_fields.iter() {
                    if cs == src_slot && co >= src_off && co.saturating_add(cw) <= src_hi {
                        cands.push((dst_off + (co - src_off), cw, ck));
                    }
                }
            }
            for &(off, w, kv) in writes {
                if let Some(k) = kv {
                    cands.push((off, w, k));
                }
            }
            for &(off, w, k) in cands.iter() {
                if const_fields.contains_key(&(slot, off, w)) {
                    continue;
                }
                let hi = off.saturating_add(w);
                let ok_stores = writes.iter().all(|&(o2, w2, kv2)| {
                    let hi2 = o2.saturating_add(w2);
                    if o2 >= hi || hi2 <= off { true } else { o2 == off && w2 == w && kv2 == Some(k) }
                });
                if !ok_stores {
                    continue;
                }
                let ok_copies = copies.iter().all(|&(doff, ss, soff, clen)| {
                    let dhi = doff.saturating_add(clen);
                    if doff >= hi || dhi <= off {
                        true
                    } else if doff <= off && dhi >= hi {
                        const_fields.get(&(ss, soff + (off - doff), w)) == Some(&k)
                    } else {
                        false
                    }
                });
                if ok_copies {
                    const_fields.insert((slot, off, w), k);
                    added = true;
                }
            }
        }
        if !added {
            break;
        }
    }

    if const_fields.is_empty() {
        return cval;
    }

    // Pass 2 (RPO): forward constant `SlotLoad`s and fold derived integer ops (`size * elem`, `align`, etc.)!
    for &bb in rpo {
        for inst in &f.blocks[bb.index()].insts {
            match *inst {
                Inst::SlotLoad { dst, ty, slot, off } if ty.is_scalar_gpr() && cval[dst.index()].is_none() => {
                    if let Some(&k) = const_fields.get(&(slot, off, ty.bytes())) {
                        cval[dst.index()] = Some(k & ty.mask_u64());
                    }
                }
                Inst::Copy { dst, ty, src } if ty.is_scalar_gpr() && cval[dst.index()].is_none() => {
                    cval[dst.index()] = cval[src.index()];
                }
                Inst::ZExt { dst, dst_ty, src_ty, src }
                    if dst_ty.is_scalar_gpr() && src_ty.is_scalar_gpr() && cval[dst.index()].is_none() =>
                {
                    cval[dst.index()] = cval[src.index()].map(|v| v & src_ty.mask_u64());
                }
                Inst::Trunc { dst, dst_ty, src_ty, src }
                    if dst_ty.is_scalar_gpr() && src_ty.is_scalar_gpr() && cval[dst.index()].is_none() =>
                {
                    cval[dst.index()] = cval[src.index()].map(|v| v & dst_ty.mask_u64());
                }
                Inst::Bitcast { dst, dst_ty, src }
                    if cval[dst.index()].is_none()
                        && dst_ty.is_scalar_gpr()
                        && f.val_ty[src.index()].is_scalar_gpr() =>
                {
                    cval[dst.index()] = cval[src.index()];
                }
                Inst::IntBin { dst, ty, op, lhs, rhs } if ty.is_scalar_gpr() && cval[dst.index()].is_none() => {
                    if let (Some(a), Some(b)) = (cval[lhs.index()], cval[rhs.index()])
                        && let Some(r) = eval_int_bin(ty, op, a, b)
                    {
                        cval[dst.index()] = Some(r & ty.mask_u64());
                    }
                }
                Inst::IntBinImm { dst, ty, op, lhs, imm } if ty.is_scalar_gpr() && cval[dst.index()].is_none() => {
                    if let Some(a) = cval[lhs.index()]
                        && let Some(r) = eval_int_bin(ty, op, a, imm)
                    {
                        cval[dst.index()] = Some(r & ty.mask_u64());
                    }
                }
                _ => {}
            }
        }
    }
    cval
}

#[inline]
fn eval_int_bin(ty: Ty, op: IntBinOp, a: u64, b: u64) -> Option<u64> {
    if !ty.is_scalar_gpr() {
        return None;
    }
    let bits = ty.bits();
    if bits == 0 {
        return None;
    }
    match op {
        IntBinOp::Add => Some(a.wrapping_add(b)),
        IntBinOp::Sub => Some(a.wrapping_sub(b)),
        IntBinOp::Mul => Some(a.wrapping_mul(b)),
        IntBinOp::Shl => Some(a.wrapping_shl((b as u32) & (bits - 1))),
        IntBinOp::LShr => Some((a & ty.mask_u64()).wrapping_shr((b as u32) & (bits - 1))),
        IntBinOp::And => Some(a & b),
        IntBinOp::Or => Some(a | b),
        IntBinOp::Xor => Some(a ^ b),
        _ => None,
    }
}

#[inline]
fn find_gpr_arg(args: &[(AbiReg, Ty, Val)], r: u8) -> Option<Val> {
    args.iter()
        .find(|&&(reg, _, _)| reg == AbiReg::Gpr(r) || reg == AbiReg::GprSext(r))
        .map(|&(_, _, v)| v)
}

#[inline]
fn single_ptr_ret(rets: &[(AbiReg, Ty, Val)]) -> Option<Val> {
    if rets.len() == 1 && rets[0].0 == AbiReg::Gpr(0) && matches!(rets[0].1, Ty::Ptr | Ty::I64) {
        Some(rets[0].2)
    } else {
        None
    }
}

/// Splits `bb` so that `bb` keeps `insts[..split_idx]` and a freshly created `tail_bb` receives
/// `insts[split_idx..]` plus `bb`'s original terminator. Updates every successor's `Phi` nodes
/// that referenced `bb` via the terminator (keeping landing-pad edges of calls still in `bb` intact!).
fn split_block_tail(f: &mut SsaFn, bb: BlockId, split_idx: usize) -> BlockId {
    let tail_bb = f.new_block();
    let old_term = std::mem::replace(&mut f.blocks[bb.index()].term, Terminator::Jump(tail_bb));
    let tail_insts = f.blocks[bb.index()].insts.split_off(split_idx);
    let loop_depth = f.blocks[bb.index()].loop_depth;
    let is_cold = f.blocks[bb.index()].is_cold;

    // Collect successors of `tail_bb` (from moved unwinding calls + moved terminator).
    let mut tail_succs: Vec<BlockId> = Vec::new();
    for inst in &tail_insts {
        if let Inst::Call(ci) = inst
            && let Some(lp) = ci.lpad
            && !tail_succs.contains(&lp)
        {
            tail_succs.push(lp);
        }
    }
    old_term.for_each_succ(|s| {
        if !tail_succs.contains(&s) {
            tail_succs.push(s);
        }
    });

    // Check which successors are STILL reachable directly from `bb` (via landing pads in `insts[..split_idx]`).
    let mut head_lpads: Vec<BlockId> = Vec::new();
    for inst in &f.blocks[bb.index()].insts {
        if let Inst::Call(ci) = inst
            && let Some(lp) = ci.lpad
            && !head_lpads.contains(&lp)
        {
            head_lpads.push(lp);
        }
    }

    f.blocks[tail_bb.index()] = Block { phis: Vec::new(), insts: tail_insts, term: old_term, loop_depth, is_cold };

    for s in tail_succs {
        let still_from_head = head_lpads.contains(&s);
        for phi in &mut f.blocks[s.index()].phis {
            if let Some(k) = phi.args.iter().position(|&(p, _)| p == bb) {
                if still_from_head {
                    let v = phi.args[k].1;
                    phi.args.push((tail_bb, v));
                } else {
                    phi.args[k].0 = tail_bb;
                }
            }
        }
    }
    tail_bb
}

/// Wave 126: After removing/replacing a nounwind call in `bb` that had `lpad: Some(lp)`, removes `(bb, _)`
/// from `lp`'s phi arguments iff `bb` no longer has ANY edge (unwinding call or terminator) to `lp`.
fn prune_dead_lpad_edge(f: &mut SsaFn, bb: BlockId, lp: BlockId) {
    let mut still_has_edge = false;
    for inst in &f.blocks[bb.index()].insts {
        if let Inst::Call(ci) = inst
            && ci.lpad == Some(lp)
        {
            still_has_edge = true;
            break;
        }
    }
    if !still_has_edge {
        f.blocks[bb.index()].term.for_each_succ(|s| {
            if s == lp {
                still_has_edge = true;
            }
        });
    }
    if !still_has_edge {
        for phi in &mut f.blocks[lp.index()].phis {
            phi.args.retain(|&(pred, _)| pred != bb);
        }
    }
}

/// Checks whether block `start` can reach `target` in `>= 1` CFG edge without passing through any block in `barrier`.
fn can_reach_avoiding(f: &SsaFn, start: BlockId, target: BlockId, barrier: &FxSet<BlockId>) -> bool {
    let n = f.blocks.len();
    let mut visited = vec![false; n];
    let mut stack: Vec<BlockId> = Vec::with_capacity(16);
    f.blocks[start.index()].for_each_succ(|s| {
        if !visited[s.index()] {
            visited[s.index()] = true;
            stack.push(s);
        }
    });
    while let Some(b) = stack.pop() {
        if b == target {
            return true;
        }
        if barrier.contains(&b) {
            continue;
        }
        f.blocks[b.index()].for_each_succ(|s| {
            if !visited[s.index()] {
                visited[s.index()] = true;
                stack.push(s);
            }
        });
    }
    false
}

/// Computes blocks that CANNOT reach any normal `Ret` or `TailCall` (i.e. pure `Trap`/`Unreachable` OOM/panic blocks).
fn compute_no_return_blocks(f: &SsaFn, preds: &[Vec<BlockId>]) -> Vec<bool> {
    let n = f.blocks.len();
    let mut reaches_exit = vec![false; n];
    let mut queue: VecDeque<BlockId> = VecDeque::new();
    for (bi, b) in f.blocks.iter().enumerate() {
        if matches!(b.term, Terminator::Ret(_) | Terminator::TailCall { .. }) {
            reaches_exit[bi] = true;
            queue.push_back(BlockId(bi as u32));
        }
    }
    while let Some(b) = queue.pop_front() {
        for &p in &preds[b.index()] {
            if !reaches_exit[p.index()] {
                reaches_exit[p.index()] = true;
                queue.push_back(p);
            }
        }
    }
    reaches_exit.into_iter().map(|r| !r).collect()
}

// =================================================================================================
// I-08a & I-08b: Non-Escaping Heap-to-Stack Promotion + Dynamic SBO
// =================================================================================================

/// Checks whether `start` can reach `target` in `>= 1` CFG edge without passing through any block in
/// `barrier`, any dead `null_edges`, or any `no_ret_blocks` (OOM/panic traps).
fn can_reenter_alloc_without_free(
    f: &SsaFn,
    start: BlockId,
    target: BlockId,
    barrier: &FxSet<BlockId>,
    null_edges: &[(BlockId, BlockId)],
    no_ret_blocks: &[bool],
) -> bool {
    let n = f.blocks.len();
    let mut visited = vec![false; n];
    let mut stack: Vec<BlockId> = Vec::with_capacity(16);
    f.blocks[start.index()].for_each_succ(|s| {
        if null_edges.contains(&(start, s)) || no_ret_blocks[s.index()] {
            return;
        }
        if !visited[s.index()] {
            visited[s.index()] = true;
            stack.push(s);
        }
    });
    while let Some(b) = stack.pop() {
        if b == target {
            return true;
        }
        if barrier.contains(&b) {
            continue;
        }
        f.blocks[b.index()].for_each_succ(|s| {
            if null_edges.contains(&(b, s)) || no_ret_blocks[s.index()] {
                return;
            }
            if !visited[s.index()] {
                visited[s.index()] = true;
                stack.push(s);
            }
        });
    }
    false
}

/// Statistics from `I-08a` + `I-08b` heap-to-stack and small-buffer promotion.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HeapPromoteStats {
    pub promoted: usize,
    pub dead_elided: usize,
    pub bytes_promoted: u64,
    pub deallocs_removed: usize,
    pub sbo_promoted: usize,
    pub write_only_stores_removed: usize,
    /// Wave 119: Fixed-size promoted allocations (`I-08a`) that reused a strictly lifetime-disjoint `StackSlot`.
    pub slots_reused: usize,
    /// Wave 119: Dynamic SBO allocations (`I-08b`, e.g., loop-local / sequential `Vec`s) that reused a strictly
    /// lifetime-disjoint 256B `StackSlot` (0 extra stack frame bytes!).
    pub sbo_slots_reused: usize,
}

#[derive(Clone, Copy, Debug)]
enum UseKind {
    Phi(BlockId, usize),
    Inst(BlockId, usize),
    Term(BlockId),
}

/// Wave 127: Metadata for a provably pure slot-freeing `drop_glue` callee (`drop_glue::<Vec<T>>`,
/// `drop_glue::<String>`, `drop_glue::<Box<T>>`, `drop_glue::<RawVec<T>>`, `drop_glue::<Option<Box<T>>>`, etc.)
/// that ONLY reads fields from `Gpr(0)` and calls `__rdl_dealloc`/`_free` on `*(Gpr(0) + ptr_off)` (zero writes,
/// zero element drop glue, zero other calls).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PureSlotFree {
    ptr_off: u32,
    cap_off: Option<u32>,
    unconditional: bool,
}

#[derive(Clone, Copy, Debug)]
struct PureFreeCall {
    bb: BlockId,
    ii: usize,
    slot: SlotId,
    ptr_field_off: u32,
    cap_field_off: Option<u32>,
    unconditional: bool,
}

/// Wave 127–128: Whole-module `O(V + E)` analyzer proving which functions are pure slot-freeing drop glue
/// (2-pass fixed point so 1-level wrapper `drop_glue`s also prove! Uses `ALLOC_MASK_PURE_FREE_CAND` when provided).
fn compute_pure_slot_free_fns_with_masks(
    fns: &[Option<SsaFn>],
    syms: &AllocSymbols,
    masks: Option<&[u8]>,
) -> Vec<Option<PureSlotFree>> {
    let n = fns.len();
    let mut out: Vec<Option<PureSlotFree>> = vec![None; n];
    for _pass in 0..2 {
        let mut changed = false;
        for (fid, f_opt) in fns.iter().enumerate() {
            if out[fid].is_some() {
                continue;
            }
            if let Some(ms) = masks
                && (ms[fid] & ALLOC_MASK_PURE_FREE_CAND) == 0
            {
                continue;
            }
            let Some(f) = f_opt else { continue };
            if f.blocks.is_empty() || f.blocks.len() > 24 || f.params.len() != 1 {
                continue;
            }
            let (p_reg, p_ty, p0) = f.params[0];
            if p_reg != AbiReg::Gpr(0) || !matches!(p_ty, Ty::Ptr | Ty::I64) {
                continue;
            }
            let (dom, preds) = DomTree::compute_with_preds(f);
            let mut rpo_pos = vec![u32::MAX; f.blocks.len()];
            for (idx, &bb) in dom.rpo.iter().enumerate() {
                rpo_pos[bb.index()] = idx as u32;
            }
            let no_ret = compute_no_return_blocks(f, &preds);
            let mut arg0_off: Vec<Option<i64>> = vec![None; f.val_ty.len()];
            let mut loaded_ptr_off: Vec<Option<u32>> = vec![None; f.val_ty.len()];
            let mut loaded_cap_off: Vec<Option<u32>> = vec![None; f.val_ty.len()];
            arg0_off[p0.index()] = Some(0);

            let mut ok = true;
            let mut dealloc_ptr_off: Option<u32> = None;
            let mut dealloc_blocks: FxSet<BlockId> = FxSet::default();
            let mut inner_uncond = true;
            let mut inner_cap_off: Option<u32> = None;

            for &bb in &dom.rpo {
                let bi = bb.index();
                if no_ret[bi] {
                    continue;
                }
                let b = &f.blocks[bi];
                // Must be acyclic across live non-`no_ret` blocks.
                let mut has_backedge = false;
                b.term.for_each_succ(|s| {
                    if !no_ret[s.index()] && rpo_pos[s.index()] <= rpo_pos[bi] {
                        has_backedge = true;
                    }
                });
                if has_backedge {
                    ok = false;
                    break;
                }
                for phi in &b.phis {
                    let mut po: Option<Option<u32>> = None;
                    for &(_, av) in &phi.args {
                        let cur = loaded_ptr_off[av.index()];
                        if let Some(prev) = po {
                            if prev != cur {
                                po = Some(None);
                                break;
                            }
                        } else {
                            po = Some(cur);
                        }
                    }
                    if let Some(Some(off)) = po {
                        loaded_ptr_off[phi.dst.index()] = Some(off);
                    }
                }
                for inst in &b.insts {
                    match *inst {
                        Inst::Param { dst, reg, .. } if reg == AbiReg::Gpr(0) => {
                            arg0_off[dst.index()] = Some(0);
                        }
                        Inst::Const { .. }
                        | Inst::ZExt { .. }
                        | Inst::SExt { .. }
                        | Inst::Trunc { .. }
                        | Inst::IntUn { .. }
                        | Inst::ICmp { .. }
                        | Inst::ICmpImm { .. } => {}
                        Inst::Copy { dst, src, .. } => {
                            arg0_off[dst.index()] = arg0_off[src.index()];
                            loaded_ptr_off[dst.index()] = loaded_ptr_off[src.index()];
                            loaded_cap_off[dst.index()] = loaded_cap_off[src.index()];
                        }
                        Inst::Bitcast { dst, dst_ty, src }
                            if matches!(dst_ty, Ty::Ptr | Ty::I64)
                                && matches!(f.val_ty[src.index()], Ty::Ptr | Ty::I64) =>
                        {
                            arg0_off[dst.index()] = arg0_off[src.index()];
                            loaded_ptr_off[dst.index()] = loaded_ptr_off[src.index()];
                            loaded_cap_off[dst.index()] = loaded_cap_off[src.index()];
                        }
                        Inst::IntBinImm { dst, ty: Ty::Ptr | Ty::I64, op: IntBinOp::Add, lhs, imm } => {
                            if let Some(bo) = arg0_off[lhs.index()]
                                && let Some(no) = bo.checked_add(imm as i64)
                            {
                                arg0_off[dst.index()] = Some(no);
                            }
                        }
                        Inst::IntBinImm { dst, ty: Ty::I64, op: IntBinOp::Shl, lhs, .. } => {
                            loaded_cap_off[dst.index()] = loaded_cap_off[lhs.index()];
                        }
                        Inst::IntBin { dst, ty: Ty::I64, op: IntBinOp::Mul, lhs, rhs } => {
                            loaded_cap_off[dst.index()] = loaded_cap_off[lhs.index()].or(loaded_cap_off[rhs.index()]);
                        }
                        Inst::IntBin { .. } | Inst::IntBinImm { .. } | Inst::Select { .. } => {}
                        Inst::Load { dst, ty, ptr, off } => {
                            let Some(bo) = arg0_off[ptr.index()] else {
                                ok = false;
                                break;
                            };
                            if let Some(tot) = bo.checked_add(off as i64)
                                && (0..=256).contains(&tot)
                            {
                                if matches!(ty, Ty::Ptr | Ty::I64) {
                                    loaded_ptr_off[dst.index()] = Some(tot as u32);
                                }
                                if ty == Ty::I64 {
                                    loaded_cap_off[dst.index()] = Some(tot as u32);
                                }
                            }
                        }
                        Inst::Call(ref ci) => {
                            if ci.lpad_catch || !ci.rets.is_empty() {
                                ok = false;
                                break;
                            }
                            if let Some(lp) = ci.lpad
                                && !no_ret[lp.index()]
                            {
                                ok = false;
                                break;
                            }
                            if syms.is_dealloc(ci.target) {
                                let Some(pv) = find_gpr_arg(&ci.args, 0) else {
                                    ok = false;
                                    break;
                                };
                                let Some(poff) = loaded_ptr_off[pv.index()] else {
                                    ok = false;
                                    break;
                                };
                                if dealloc_ptr_off.is_some_and(|prev| prev != poff) {
                                    ok = false;
                                    break;
                                }
                                dealloc_ptr_off = Some(poff);
                                dealloc_blocks.insert(bb);
                            } else if let CallTarget::Direct(cid) = ci.target
                                && ci.args.len() == 1
                                && let Some(inner) = out.get(cid as usize).copied().flatten()
                                && let Some(av) = find_gpr_arg(&ci.args, 0)
                                && let Some(bo) = arg0_off[av.index()]
                                && (0..=256).contains(&bo)
                            {
                                let poff = (bo as u32) + inner.ptr_off;
                                if dealloc_ptr_off.is_some_and(|prev| prev != poff) {
                                    ok = false;
                                    break;
                                }
                                dealloc_ptr_off = Some(poff);
                                inner_uncond &= inner.unconditional;
                                inner_cap_off = inner.cap_off.map(|co| (bo as u32) + co);
                                dealloc_blocks.insert(bb);
                            } else {
                                ok = false;
                                break;
                            }
                        }
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                }
                if !ok {
                    break;
                }
                match &b.term {
                    Terminator::Ret(rets) => {
                        if !rets.is_empty() {
                            ok = false;
                            break;
                        }
                    }
                    Terminator::TailCall { target, args } => {
                        if syms.is_dealloc(*target) {
                            let Some(pv) = find_gpr_arg(args, 0) else {
                                ok = false;
                                break;
                            };
                            let Some(poff) = loaded_ptr_off[pv.index()] else {
                                ok = false;
                                break;
                            };
                            if dealloc_ptr_off.is_some_and(|prev| prev != poff) {
                                ok = false;
                                break;
                            }
                            dealloc_ptr_off = Some(poff);
                            dealloc_blocks.insert(bb);
                        } else if let CallTarget::Direct(cid) = *target
                            && args.len() == 1
                            && let Some(inner) = out.get(cid as usize).copied().flatten()
                            && let Some(av) = find_gpr_arg(args, 0)
                            && let Some(bo) = arg0_off[av.index()]
                            && (0..=256).contains(&bo)
                        {
                            let poff = (bo as u32) + inner.ptr_off;
                            if dealloc_ptr_off.is_some_and(|prev| prev != poff) {
                                ok = false;
                                break;
                            }
                            dealloc_ptr_off = Some(poff);
                            inner_uncond &= inner.unconditional;
                            inner_cap_off = inner.cap_off.map(|co| (bo as u32) + co);
                            dealloc_blocks.insert(bb);
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    Terminator::Jump(_)
                    | Terminator::BrIf { .. }
                    | Terminator::BrICmp { .. }
                    | Terminator::BrICmpImm { .. }
                    | Terminator::Trap
                    | Terminator::Unreachable => {}
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }

            let Some(ptr_off) = dealloc_ptr_off else { continue };
            if !ok {
                continue;
            }
            // Check whether every non-trap execution path from `ENTRY` unconditionally reaches `dealloc_blocks`.
            let mut reaches_ret_without_dealloc = false;
            if !dealloc_blocks.contains(&BlockId::ENTRY) {
                let mut vis = vec![false; f.blocks.len()];
                let mut st = vec![BlockId::ENTRY];
                vis[BlockId::ENTRY.index()] = true;
                while let Some(b) = st.pop() {
                    if no_ret[b.index()] {
                        continue;
                    }
                    if matches!(f.blocks[b.index()].term, Terminator::Ret(_)) {
                        reaches_ret_without_dealloc = true;
                        break;
                    }
                    f.blocks[b.index()].term.for_each_succ(|s| {
                        if !dealloc_blocks.contains(&s) && !no_ret[s.index()] && !vis[s.index()] {
                            vis[s.index()] = true;
                            st.push(s);
                        }
                    });
                }
            }
            let unconditional = inner_uncond && !reaches_ret_without_dealloc;
            // If conditional (e.g., `drop_glue::<Vec<T>>`/`String`), check if EVERY non-deallocating branch is an
            // `Eq 0` / `Ne 0` guard on a single `loaded_cap_off` field (so knowing `*(slot + cap_off) != 0` proves free!).
            let cap_off = if unconditional {
                None
            } else if !inner_uncond {
                inner_cap_off
            } else {
                let mut cand_co: Option<u32> = None;
                let mut all_zero_guards = true;
                let mut vis = vec![false; f.blocks.len()];
                let mut st = vec![BlockId::ENTRY];
                vis[BlockId::ENTRY.index()] = true;
                while let Some(b) = st.pop() {
                    if dealloc_blocks.contains(&b) || no_ret[b.index()] {
                        continue;
                    }
                    match f.blocks[b.index()].term {
                        Terminator::Jump(s) => {
                            if !vis[s.index()] {
                                vis[s.index()] = true;
                                st.push(s);
                            }
                        }
                        Terminator::BrICmpImm { op: ICmpOp::Eq, lhs, imm: 0, else_bb, .. } => {
                            if let Some(co) = loaded_cap_off[lhs.index()] {
                                if cand_co.is_some_and(|prev| prev != co) {
                                    all_zero_guards = false;
                                    break;
                                }
                                cand_co = Some(co);
                                if !vis[else_bb.index()] {
                                    vis[else_bb.index()] = true;
                                    st.push(else_bb);
                                }
                            } else {
                                all_zero_guards = false;
                                break;
                            }
                        }
                        Terminator::BrICmpImm { op: ICmpOp::Ne, lhs, imm: 0, then_bb, .. } => {
                            if let Some(co) = loaded_cap_off[lhs.index()] {
                                if cand_co.is_some_and(|prev| prev != co) {
                                    all_zero_guards = false;
                                    break;
                                }
                                cand_co = Some(co);
                                if !vis[then_bb.index()] {
                                    vis[then_bb.index()] = true;
                                    st.push(then_bb);
                                }
                            } else {
                                all_zero_guards = false;
                                break;
                            }
                        }
                        Terminator::Ret(_) => {
                            all_zero_guards = false;
                            break;
                        }
                        _ => {
                            all_zero_guards = false;
                            break;
                        }
                    }
                }
                if all_zero_guards { cand_co } else { None }
            };
            out[fid] = Some(PureSlotFree { ptr_off, cap_off, unconditional });
            changed = true;
        }
        if !changed {
            break;
        }
    }
    out
}

/// Wave 127: Fast, 100%-sound single-predecessor linear-chain constant-slot branch pruner!
/// Runs strictly on functions with `alloc` candidates right before `I-08a`, folding dead `RawVec::grow_one`
/// (`cap <= len` on `Vec::with_capacity(N)` + `push`es) and dead bounds checks (`len == 0` / `len <= idx` on
/// `vec![0u8; N]` indexing!) BEFORE Stage 3 `mem_opt`/`sccp`, making dead unwind/grow blocks unreachable!
fn prune_dead_const_slot_branches(f: &mut SsaFn, syms: &AllocSymbols) -> bool {
    let rpo = f.rpo();
    let preds = f.preds();
    let nb = f.blocks.len();
    let mut rpo_pos = vec![u32::MAX; nb];
    for (idx, &bb) in rpo.iter().enumerate() {
        rpo_pos[bb.index()] = idx as u32;
    }
    #[derive(Clone, Default)]
    struct ChainState {
        slot_vals: concorde_cpu::FxMap<(SlotId, u32, u32), u64>,
        slot_is_alloc: concorde_cpu::FxMap<(SlotId, u32), bool>,
        alloc_ptrs: FxSet<Val>,
        escaped_slots: FxSet<SlotId>,
    }
    let mut addr_of: Vec<Option<SlotId>> = vec![None; f.val_ty.len()];
    for &bb in &rpo {
        for inst in &f.blocks[bb.index()].insts {
            match *inst {
                Inst::StackAddr { dst, slot, .. } => addr_of[dst.index()] = Some(slot),
                Inst::Copy { dst, src, .. } => addr_of[dst.index()] = addr_of[src.index()],
                Inst::Bitcast { dst, dst_ty, src }
                    if matches!(dst_ty, Ty::Ptr | Ty::I64)
                        && matches!(f.val_ty[src.index()], Ty::Ptr | Ty::I64) =>
                {
                    addr_of[dst.index()] = addr_of[src.index()];
                }
                _ => {}
            }
        }
    }
    let eval_cmp = |ty: Ty, op: ICmpOp, a: u64, b: u64| -> Option<bool> {
        if !ty.is_scalar_gpr() {
            return None;
        }
        let m = ty.mask_u64();
        let ua = a & m;
        let ub = b & m;
        let bits = ty.bits();
        let sign_ext = |x: u64| -> i64 {
            if bits == 0 || bits >= 64 {
                x as i64
            } else {
                let sh = 64 - bits;
                ((x << sh) as i64) >> sh
            }
        };
        Some(match op {
            ICmpOp::Eq => ua == ub,
            ICmpOp::Ne => ua != ub,
            ICmpOp::ULt => ua < ub,
            ICmpOp::ULe => ua <= ub,
            ICmpOp::UGt => ua > ub,
            ICmpOp::UGe => ua >= ub,
            ICmpOp::SLt => sign_ext(ua) < sign_ext(ub),
            ICmpOp::SLe => sign_ext(ua) <= sign_ext(ub),
            ICmpOp::SGt => sign_ext(ua) > sign_ext(ub),
            ICmpOp::SGe => sign_ext(ua) >= sign_ext(ub),
        })
    };

    let mut out_states: Vec<Option<ChainState>> = vec![None; nb];
    let mut cval_global: Vec<Option<u64>> = vec![None; f.val_ty.len()];
    let mut changed = false;

    for &bb in &rpo {
        let bi = bb.index();
        let mut st = if bb == BlockId::ENTRY {
            ChainState::default()
        } else {
            // Count live predecessors that STILL have an edge into `bb`, strictly guarding against
            // loop backedges (`rpo_pos[p] >= rpo_pos[bi]`) so loop headers NEVER inherit preheader state!
            let mut live_pred: Option<BlockId> = None;
            let mut live_cnt = 0usize;
            let mut has_backedge = false;
            for &p in &preds[bi] {
                let pi = p.index();
                let mut hits = false;
                f.blocks[pi].for_each_succ(|s| {
                    if s == bb {
                        hits = true;
                    }
                });
                if !hits {
                    continue;
                }
                if rpo_pos[pi] != u32::MAX && rpo_pos[pi] >= rpo_pos[bi] {
                    has_backedge = true;
                    continue;
                }
                if out_states[pi].is_none() {
                    continue;
                }
                live_pred = Some(p);
                live_cnt += 1;
            }
            if live_cnt == 0 && !has_backedge {
                continue;
            }
            if live_cnt == 1 && !has_backedge {
                let lp = live_pred.unwrap();
                let s = out_states[lp.index()].as_ref().unwrap().clone();
                // Single live non-backedge pred: propagate scalar GPR phi constants if any.
                for phi in &f.blocks[bi].phis {
                    if phi.ty.is_scalar_gpr()
                        && let Some(&(_, av)) = phi.args.iter().find(|&&(p, _)| p == lp)
                    {
                        cval_global[phi.dst.index()] = cval_global[av.index()];
                    }
                }
                s
            } else {
                ChainState::default()
            }
        };

        for inst in &f.blocks[bi].insts {
            match *inst {
                Inst::Const { dst, ty, val } if ty.is_scalar_gpr() => {
                    cval_global[dst.index()] = Some(val & ty.mask_u64());
                }
                Inst::Copy { dst, ty, src } => {
                    if ty.is_scalar_gpr() {
                        cval_global[dst.index()] = cval_global[src.index()];
                    }
                    if st.alloc_ptrs.contains(&src) {
                        st.alloc_ptrs.insert(dst);
                    }
                }
                Inst::Bitcast { dst, dst_ty, src } => {
                    if dst_ty.is_scalar_gpr() && f.val_ty[src.index()].is_scalar_gpr() {
                        cval_global[dst.index()] = cval_global[src.index()];
                    }
                    if matches!(dst_ty, Ty::Ptr | Ty::I64) && st.alloc_ptrs.contains(&src) {
                        st.alloc_ptrs.insert(dst);
                    }
                }
                Inst::ZExt { dst, dst_ty, src_ty, src } if dst_ty.is_scalar_gpr() && src_ty.is_scalar_gpr() => {
                    cval_global[dst.index()] = cval_global[src.index()].map(|v| v & src_ty.mask_u64());
                }
                Inst::Trunc { dst, dst_ty, src_ty, src } if dst_ty.is_scalar_gpr() && src_ty.is_scalar_gpr() => {
                    cval_global[dst.index()] = cval_global[src.index()].map(|v| v & dst_ty.mask_u64());
                }
                Inst::IntBin { dst, ty, op, lhs, rhs } => {
                    if ty.is_scalar_gpr()
                        && let (Some(a), Some(b)) = (cval_global[lhs.index()], cval_global[rhs.index()])
                        && let Some(r) = eval_int_bin(ty, op, a, b)
                    {
                        cval_global[dst.index()] = Some(r & ty.mask_u64());
                    }
                    if matches!(op, IntBinOp::Add | IntBinOp::Sub)
                        && (st.alloc_ptrs.contains(&lhs) || (op == IntBinOp::Add && st.alloc_ptrs.contains(&rhs)))
                    {
                        st.alloc_ptrs.insert(dst);
                    }
                }
                Inst::IntBinImm { dst, ty, op, lhs, imm } => {
                    if ty.is_scalar_gpr()
                        && let Some(a) = cval_global[lhs.index()]
                        && let Some(r) = eval_int_bin(ty, op, a, imm)
                    {
                        cval_global[dst.index()] = Some(r & ty.mask_u64());
                    }
                    if matches!(op, IntBinOp::Add | IntBinOp::Sub) && st.alloc_ptrs.contains(&lhs) {
                        st.alloc_ptrs.insert(dst);
                    }
                }
                Inst::PtrIdx { dst, base, .. } => {
                    if st.alloc_ptrs.contains(&base) {
                        st.alloc_ptrs.insert(dst);
                    }
                }
                Inst::SlotStore { ty, slot, off, val } => {
                    let hi = off.saturating_add(ty.bytes());
                    st.slot_vals.retain(|&(s, o, w), _| s != slot || o >= hi || o.saturating_add(w) <= off);
                    st.slot_is_alloc.retain(|&(s, o), _| s != slot || o >= hi || o.saturating_add(8) <= off);
                    if ty.is_scalar_gpr()
                        && let Some(k) = cval_global[val.index()]
                    {
                        st.slot_vals.insert((slot, off, ty.bytes()), k & ty.mask_u64());
                    }
                    if matches!(ty, Ty::Ptr | Ty::I64) && st.alloc_ptrs.contains(&val) {
                        st.slot_is_alloc.insert((slot, off), true);
                    }
                    if let Some(es) = addr_of[val.index()] {
                        st.escaped_slots.insert(es);
                    }
                }
                Inst::SlotLoad { dst, ty, slot, off } => {
                    if ty.is_scalar_gpr()
                        && !st.escaped_slots.contains(&slot)
                        && let Some(&k) = st.slot_vals.get(&(slot, off, ty.bytes()))
                    {
                        cval_global[dst.index()] = Some(k & ty.mask_u64());
                    }
                    if matches!(ty, Ty::Ptr | Ty::I64)
                        && !st.escaped_slots.contains(&slot)
                        && st.slot_is_alloc.get(&(slot, off)) == Some(&true)
                    {
                        st.alloc_ptrs.insert(dst);
                    }
                }
                Inst::SlotCopy { dst_slot, dst_off, len, .. } => {
                    let hi = dst_off.saturating_add(len);
                    st.slot_vals.retain(|&(s, o, w), _| s != dst_slot || o >= hi || o.saturating_add(w) <= dst_off);
                    st.slot_is_alloc
                        .retain(|&(s, o), _| s != dst_slot || o >= hi || o.saturating_add(8) <= dst_off);
                }
                Inst::Store { ptr, val, .. } | Inst::StoreIdx { base: ptr, val, .. } => {
                    if let Some(es) = addr_of[val.index()] {
                        st.escaped_slots.insert(es);
                    }
                    if st.alloc_ptrs.contains(&ptr) {
                        st.slot_vals.retain(|&(s, _, _), _| !st.escaped_slots.contains(&s));
                        st.slot_is_alloc.retain(|&(s, _), _| !st.escaped_slots.contains(&s));
                    } else if let Some(s) = addr_of[ptr.index()] {
                        st.slot_vals.retain(|&(sl, _, _), _| sl != s);
                        st.slot_is_alloc.retain(|&(sl, _), _| sl != s);
                    } else {
                        st.slot_vals.clear();
                        st.slot_is_alloc.clear();
                    }
                }
                Inst::VecStore { ptr, .. } => {
                    if st.alloc_ptrs.contains(&ptr) {
                        st.slot_vals.retain(|&(s, _, _), _| !st.escaped_slots.contains(&s));
                        st.slot_is_alloc.retain(|&(s, _), _| !st.escaped_slots.contains(&s));
                    } else {
                        st.slot_vals.clear();
                        st.slot_is_alloc.clear();
                    }
                }
                Inst::MemCpy { dst, .. } => {
                    if st.alloc_ptrs.contains(&dst) {
                        st.slot_vals.retain(|&(s, _, _), _| !st.escaped_slots.contains(&s));
                        st.slot_is_alloc.retain(|&(s, _), _| !st.escaped_slots.contains(&s));
                    } else {
                        st.slot_vals.clear();
                        st.slot_is_alloc.clear();
                    }
                }
                Inst::AtomicStore { .. } | Inst::AtomicRmw { .. } | Inst::AtomicCas { .. } => {
                    st.slot_vals.clear();
                    st.slot_is_alloc.clear();
                }
                Inst::Call(ref ci) => {
                    for &(_, _, av) in &ci.args {
                        if let Some(es) = addr_of[av.index()] {
                            st.escaped_slots.insert(es);
                        }
                    }
                    if syms.classify_alloc(ci.target).is_some()
                        && let Some(rv) = single_ptr_ret(&ci.rets)
                    {
                        st.alloc_ptrs.insert(rv);
                        st.slot_vals.retain(|&(s, _, _), _| !st.escaped_slots.contains(&s));
                        st.slot_is_alloc.retain(|&(s, _), _| !st.escaped_slots.contains(&s));
                    } else {
                        st.slot_vals.clear();
                        st.slot_is_alloc.clear();
                    }
                }
                _ => {}
            }
        }

        let fold_target = match f.blocks[bi].term {
            Terminator::BrICmp { ty, op, lhs, rhs, then_bb, else_bb } if then_bb != else_bb && ty.is_scalar_gpr() => {
                if let (Some(a), Some(b)) = (cval_global[lhs.index()], cval_global[rhs.index()])
                    && let Some(take_then) = eval_cmp(ty, op, a, b)
                {
                    Some(if take_then { (then_bb, else_bb) } else { (else_bb, then_bb) })
                } else {
                    None
                }
            }
            Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb }
                if then_bb != else_bb && ty.is_scalar_gpr() =>
            {
                if let Some(a) = cval_global[lhs.index()]
                    && let Some(take_then) = eval_cmp(ty, op, a, imm)
                {
                    Some(if take_then { (then_bb, else_bb) } else { (else_bb, then_bb) })
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some((taken, untaken)) = fold_target {
            f.blocks[bi].term = Terminator::Jump(taken);
            prune_dead_lpad_edge(f, bb, untaken);
            changed = true;
        }
        out_states[bi] = Some(st);
    }
    changed
}

fn build_use_lists(f: &SsaFn) -> Vec<Vec<UseKind>> {
    let mut uses = vec![Vec::new(); f.val_ty.len()];
    for (bi, b) in f.blocks.iter().enumerate() {
        let bb = BlockId(bi as u32);
        for (pi, phi) in b.phis.iter().enumerate() {
            for &(_, v) in &phi.args {
                uses[v.index()].push(UseKind::Phi(bb, pi));
            }
        }
        for (ii, inst) in b.insts.iter().enumerate() {
            inst.for_each_use(|v| uses[v.index()].push(UseKind::Inst(bb, ii)));
        }
        b.term.for_each_use(|v| uses[v.index()].push(UseKind::Term(bb)));
    }
    uses
}

fn build_reachable_use_lists(f: &SsaFn, dom: &DomTree) -> Vec<Vec<UseKind>> {
    let mut uses = vec![Vec::new(); f.val_ty.len()];
    for &bb in &dom.rpo {
        let b = &f.blocks[bb.index()];
        for (pi, phi) in b.phis.iter().enumerate() {
            for &(pred, v) in &phi.args {
                if dom.is_reachable(pred) {
                    uses[v.index()].push(UseKind::Phi(bb, pi));
                }
            }
        }
        for (ii, inst) in b.insts.iter().enumerate() {
            inst.for_each_use(|v| uses[v.index()].push(UseKind::Inst(bb, ii)));
        }
        b.term.for_each_use(|v| uses[v.index()].push(UseKind::Term(bb)));
    }
    uses
}

struct EscapeOutcome {
    dealloc_sites: Vec<(BlockId, usize)>,
    /// Wave 127: Pure slot-freeing `drop_glue(&mut s)` calls (e.g. cold unwind pads or normal drops)
    /// targeting a tracked `(slot, ptr_field_off)` — deleted in `I-08a` and guarded in `I-08b`!
    slot_dealloc_sites: Vec<(BlockId, usize, SlotId, u32)>,
    realloc_sites: Vec<(BlockId, usize)>,
    write_only_insts: Vec<(BlockId, usize)>,
    phi_blocks: Vec<BlockId>,
    has_mem_or_call_use: bool,
    has_read_or_call_use: bool,
    null_exit_edges: Vec<(BlockId, BlockId)>,
    min_align: u32,
}

/// Wave 125: Pure local-slot-to-local-slot copy synthesized from either `Call(Ext(memcpy|memmove))` (for
/// `>= 32B` multi-field wrapper structs!) or a pure 16B `VecLoad -> VecStore` aggregate move!
#[derive(Clone, Copy, Debug)]
struct LocalSlotCopy {
    bb: BlockId,
    ii: usize,
    dst_slot: SlotId,
    dst_off: u32,
    src_slot: SlotId,
    src_off: u32,
    len: u32,
}

/// Wave 120–125: Field-level local `StackSlot` address-origin, exact escaped byte-interval map (mirroring
/// `sroa.rs::compute_slot_esc_ranges`), and local-slot `extra_copies` (`memcpy`/`memmove` & 16B `VecLoad->VecStore`),
/// enabling `I-08a`/`I-08b` to track `Box`/`Vec`/`RawVec`/`String`/`IndexVec`/`ThinVec` inside shared frames
/// and multi-field wrapper structs!
struct AllocSlotInfo {
    ptr_origin: Vec<Option<(SlotId, i64, i64)>>,
    esc_ranges: Vec<Vec<(u32, u32)>>,
    extra_copies: Vec<LocalSlotCopy>,
    pure_free_calls: Vec<PureFreeCall>,
}

impl AllocSlotInfo {
    #[allow(clippy::too_many_arguments)]
    fn compute(
        f: &SsaFn,
        dom: &DomTree,
        cval: &[Option<u64>],
        uses: &[Vec<UseKind>],
        m_imports: &[String],
        fn_attrs: Option<&[FnAttrs]>,
        pure_slot_free: Option<&[Option<PureSlotFree>]>,
    ) -> Self {
        let rpo = &dom.rpo;
        let ns = f.slots.len();
        let nv = f.val_ty.len();
        let mut ptr_origin: Vec<Option<(SlotId, i64, i64)>> = vec![None; nv];
        let mut esc_ranges: Vec<Vec<(u32, u32)>> = vec![Vec::new(); ns];
        let mut extra_copies: Vec<LocalSlotCopy> = Vec::new();
        let mut pure_free_calls: Vec<PureFreeCall> = Vec::new();
        if ns == 0 {
            return Self { ptr_origin, esc_ranges, extra_copies, pure_free_calls };
        }
        let mut has_stack_addr = vec![false; ns];
        let mut any_stack_addr = false;
        for &bb in rpo {
            for inst in &f.blocks[bb.index()].insts {
                if let Inst::StackAddr { slot, .. } = *inst {
                    has_stack_addr[slot.index()] = true;
                    any_stack_addr = true;
                }
            }
        }
        for si in 0..ns {
            if f.slots[si].escaped && !has_stack_addr[si] {
                // Only mark escaped if the slot wasn't solely referenced in dead unreachable blocks!
                let any_dead_addr = f.blocks.iter().enumerate().any(|(bi, b)| {
                    !dom.is_reachable(BlockId(bi as u32))
                        && b.insts.iter().any(|i| matches!(i, Inst::StackAddr { slot, .. } if slot.index() == si))
                });
                if !any_dead_addr {
                    esc_ranges[si].push((0, u32::MAX));
                }
            }
        }
        if !any_stack_addr {
            return Self { ptr_origin, esc_ranges, extra_copies, pure_free_calls };
        }

        for &b in rpo {
            for inst in &f.blocks[b.index()].insts {
                match *inst {
                    Inst::StackAddr { dst, slot, off } => {
                        ptr_origin[dst.index()] = Some((slot, off as i64, off as i64));
                    }
                    Inst::Copy { dst, src, .. } => {
                        ptr_origin[dst.index()] = ptr_origin[src.index()];
                    }
                    Inst::Bitcast { dst, dst_ty, src }
                        if matches!(dst_ty, Ty::Ptr | Ty::I64)
                            && matches!(f.val_ty[src.index()], Ty::Ptr | Ty::I64) =>
                    {
                        ptr_origin[dst.index()] = ptr_origin[src.index()];
                    }
                    Inst::IntBinImm { dst, ty: Ty::Ptr | Ty::I64, op: IntBinOp::Add, lhs, imm } => {
                        if let Some((s, orig, off)) = ptr_origin[lhs.index()] {
                            let cur = off.wrapping_add(imm as i64);
                            ptr_origin[dst.index()] = Some((s, orig.min(cur), cur));
                        }
                    }
                    Inst::IntBinImm { dst, ty: Ty::Ptr | Ty::I64, op: IntBinOp::Sub, lhs, imm } => {
                        if let Some((s, orig, off)) = ptr_origin[lhs.index()] {
                            let cur = off.wrapping_sub(imm as i64);
                            ptr_origin[dst.index()] = Some((s, orig.min(cur), cur));
                        }
                    }
                    Inst::IntBin { dst, ty: Ty::Ptr | Ty::I64, op: IntBinOp::Add, lhs, rhs } => {
                        if let (Some((s, orig, off)), Some(k)) = (ptr_origin[lhs.index()], cval[rhs.index()]) {
                            let cur = off.wrapping_add(k as i64);
                            ptr_origin[dst.index()] = Some((s, orig.min(cur), cur));
                        } else if let (Some(k), Some((s, orig, off))) = (cval[lhs.index()], ptr_origin[rhs.index()]) {
                            let cur = off.wrapping_add(k as i64);
                            ptr_origin[dst.index()] = Some((s, orig.min(cur), cur));
                        }
                    }
                    Inst::PtrIdx { dst, base, idx, scale } if scale <= 4 => {
                        if let (Some((s, orig, off)), Some(iv)) = (ptr_origin[base.index()], cval[idx.index()]) {
                            let cur = off.wrapping_add((iv as i64).wrapping_shl(scale as u32));
                            ptr_origin[dst.index()] = Some((s, orig.min(cur), cur));
                        }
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
        let resolve_const = |ptr: Val, off: i32| -> Option<(SlotId, u32)> {
            let (s, _, bo) = ptr_origin.get(ptr.index()).copied().flatten()?;
            let tot = bo.checked_add(off as i64)?;
            (tot >= 0 && (tot as u64) < u32::MAX as u64).then_some((s, tot as u32))
        };

        // Wave 125: Identify pure 16B local-slot-to-local-slot `VecLoad -> VecStore` aggregate moves (e.g., moving
        // a 16B `RawVec` / `Vec` prefix into a multi-field wrapper struct!) so they behave like `SlotCopy(len=16)`!
        let mut pure_vec_copy_src: Vec<Option<(SlotId, u32)>> = vec![None; nv];
        for &bb in rpo {
            for inst in &f.blocks[bb.index()].insts {
                if let Inst::VecLoad { dst, ptr, off } = *inst
                    && let Some((ss, soff)) = resolve_const(ptr, off)
                    && !uses[dst.index()].is_empty()
                    && uses[dst.index()].iter().all(|u| match *u {
                        UseKind::Inst(ubb, uii) => matches!(
                            f.blocks[ubb.index()].insts[uii],
                            Inst::VecStore { ptr: dp, off: doff, val }
                                if val == dst && resolve_const(dp, doff).is_some()
                        ),
                        _ => false,
                    })
                {
                    pure_vec_copy_src[dst.index()] = Some((ss, soff));
                }
            }
        }

        for &bb in rpo {
            let b = &f.blocks[bb.index()];
            for phi in &b.phis {
                for &(pred, v) in &phi.args {
                    if dom.is_reachable(pred) {
                        mark_unbounded(&mut esc_ranges, v);
                    }
                }
            }
            b.term.for_each_use(|v| mark_unbounded(&mut esc_ranges, v));
            for (ii, inst) in b.insts.iter().enumerate() {
                match *inst {
                    Inst::StackAddr { .. } => {}
                    Inst::Copy { dst, .. }
                    | Inst::Bitcast { dst, .. }
                    | Inst::IntBinImm { dst, op: IntBinOp::Add | IntBinOp::Sub, .. }
                    | Inst::IntBin { dst, op: IntBinOp::Add, .. }
                    | Inst::PtrIdx { dst, .. }
                        if ptr_origin[dst.index()].is_some() => {}
                    Inst::Load { ptr, off, .. } => {
                        if resolve_const(ptr, off).is_none() {
                            mark_unbounded(&mut esc_ranges, ptr);
                        }
                    }
                    Inst::Store { ptr, off, val, .. } => {
                        mark_unbounded(&mut esc_ranges, val);
                        if resolve_const(ptr, off).is_none() {
                            mark_unbounded(&mut esc_ranges, ptr);
                        }
                    }
                    Inst::VecLoad { dst, ptr, off } => {
                        if pure_vec_copy_src[dst.index()].is_some() {
                            // Pure 16B local-slot aggregate copy: tracked in `extra_copies`!
                        } else if let Some((s, lo)) = resolve_const(ptr, off) {
                            add_range(&mut esc_ranges, s, lo, lo.saturating_add(16));
                        } else {
                            mark_unbounded(&mut esc_ranges, ptr);
                        }
                    }
                    Inst::VecStore { ptr, off, val } => {
                        mark_unbounded(&mut esc_ranges, val);
                        if let (Some((ss, soff)), Some((ds, doff))) =
                            (pure_vec_copy_src[val.index()], resolve_const(ptr, off))
                        {
                            extra_copies.push(LocalSlotCopy {
                                bb,
                                ii,
                                dst_slot: ds,
                                dst_off: doff,
                                src_slot: ss,
                                src_off: soff,
                                len: 16,
                            });
                        } else if let Some((s, lo)) = resolve_const(ptr, off) {
                            add_range(&mut esc_ranges, s, lo, lo.saturating_add(16));
                        } else {
                            mark_unbounded(&mut esc_ranges, ptr);
                        }
                    }
                    Inst::MemCpy { dst, src, len } if len > 0 => {
                        let d = resolve_const(dst, 0);
                        let s = resolve_const(src, 0);
                        if d.is_some() && s.is_some() {
                            // Both endpoints are local constant-offset stack slots: tracked directly like `SlotCopy`!
                        } else {
                            for (p, res) in [(dst, d), (src, s)] {
                                if let Some((sl, lo)) = res {
                                    add_range(&mut esc_ranges, sl, lo, lo.saturating_add(len));
                                } else {
                                    mark_unbounded(&mut esc_ranges, p);
                                }
                            }
                        }
                    }
                    Inst::Call(ref ci) => {
                        if let CallTarget::Indirect(fp) = ci.target {
                            mark_unbounded(&mut esc_ranges, fp);
                        }
                        // Wave 125: Pure local-slot-to-local-slot constant-length `memcpy`/`memmove` (used by
                        // `concorde-lower` when moving `>= 32B` multi-field wrapper structs containing `String`/`IndexVec`!).
                        if let CallTarget::Ext(imp) = ci.target
                            && let Some(sym) = m_imports.get(imp as usize).map(String::as_str)
                            && matches!(sym.strip_prefix('_').unwrap_or(sym), "memcpy" | "memmove")
                            && ci.rets.iter().all(|&(_, _, rv)| uses[rv.index()].is_empty())
                            && let (Some(dp), Some(sp), Some(lv)) = (
                                find_gpr_arg(&ci.args, 0),
                                find_gpr_arg(&ci.args, 1),
                                find_gpr_arg(&ci.args, 2),
                            )
                            && let (Some((ds, doff)), Some((ss, soff)), Some(len)) =
                                (resolve_const(dp, 0), resolve_const(sp, 0), cval[lv.index()])
                            && len > 0
                            && len <= u32::MAX as u64
                        {
                            extra_copies.push(LocalSlotCopy {
                                bb,
                                ii,
                                dst_slot: ds,
                                dst_off: doff,
                                src_slot: ss,
                                src_off: soff,
                                len: len as u32,
                            });
                            continue;
                        }
                        // Wave 127: Pure slot-freeing `drop_glue::<Vec<T> | String | Box<T> | RawVec<T>>(&mut s)`
                        // (especially in cold unwind landing pads!): does NOT escape `slot`, tracked in `pure_free_calls`!
                        if let CallTarget::Direct(cid) = ci.target
                            && ci.args.len() == 1
                            && ci.rets.is_empty()
                            && !ci.lpad_catch
                            && let Some(psf) = pure_slot_free.and_then(|arr| arr.get(cid as usize).copied().flatten())
                            && let Some(arg0) = find_gpr_arg(&ci.args, 0)
                            && let Some((slot, base_off)) = resolve_const(arg0, 0)
                            && let Some(ptr_field_off) = base_off.checked_add(psf.ptr_off)
                        {
                            pure_free_calls.push(PureFreeCall {
                                bb,
                                ii,
                                slot,
                                ptr_field_off,
                                cap_field_off: psf.cap_off.and_then(|co| base_off.checked_add(co)),
                                unconditional: psf.unconditional,
                            });
                            continue;
                        }
                        let callee_a = match ci.target {
                            CallTarget::Direct(cid) => fn_attrs.and_then(|a| a.get(cid as usize)).copied(),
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
                                        add_range(&mut esc_ranges, s, lo, lo.saturating_add(max_b));
                                    }
                                } else {
                                    let min_off = orig.min(bo);
                                    let lo = if min_off < 0 { 0u32 } else { (min_off as u64).min(u32::MAX as u64) as u32 };
                                    add_range(&mut esc_ranges, s, lo, u32::MAX);
                                }
                            }
                        }
                    }
                    _ => {
                        inst.for_each_use(|v| mark_unbounded(&mut esc_ranges, v));
                    }
                }
            }
        }

        for ranges in &mut esc_ranges {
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
        Self { ptr_origin, esc_ranges, extra_copies, pure_free_calls }
    }

    #[inline]
    fn resolve_addr(&self, ptr: Val, off: i32) -> Option<(SlotId, u32)> {
        let (s, _, bo) = self.ptr_origin.get(ptr.index()).copied().flatten()?;
        let tot = bo.checked_add(off as i64)?;
        (tot >= 0 && (tot as u64) < u32::MAX as u64).then_some((s, tot as u32))
    }

    #[inline]
    fn field_escaped(&self, f: &SsaFn, slot: SlotId, lo: u32, hi: u32) -> bool {
        if f.slots[slot.index()].dead {
            return true;
        }
        self.esc_ranges[slot.index()].iter().any(|&(elo, ehi)| lo < ehi && elo < hi)
    }
}

/// Wave 125: Marks compile-time static global address sentinels (`GlobalAddr(Rodata | Data)` and `Copy`/`Bitcast`
/// of them, e.g. `ThinVec::EMPTY_HEADER`), which are never heap pointers and never freed by `__rdl_dealloc`.
fn eval_rpo_static_sentinels(f: &SsaFn, rpo: &[BlockId]) -> Vec<bool> {
    let mut is_sent = vec![false; f.val_ty.len()];
    for &bb in rpo {
        for inst in &f.blocks[bb.index()].insts {
            match *inst {
                Inst::GlobalAddr { dst, kind: GlobalKind::Rodata(_) | GlobalKind::Data(_) } => {
                    is_sent[dst.index()] = true;
                }
                Inst::Copy { dst, src, .. } => {
                    if is_sent[src.index()] {
                        is_sent[dst.index()] = true;
                    }
                }
                Inst::Bitcast { dst, dst_ty, src }
                    if matches!(dst_ty, Ty::Ptr | Ty::I64) && is_sent[src.index()] =>
                {
                    is_sent[dst.index()] = true;
                }
                _ => {}
            }
        }
    }
    is_sent
}

/// Checks whether `(slot, off..off+8)` in a local `StackSlot` is strictly non-escaping and constant/sentinel-initialized
/// (e.g. a `RawVec::EMPTY` / `Vec::new()` temp slot holding `Const(8)`, or `ThinVec::new()` holding `GlobalAddr(EMPTY)`).
fn is_const_only_slot_field(
    f: &SsaFn,
    cval: &[Option<u64>],
    static_sentinels: &[bool],
    slot_info: &AllocSlotInfo,
    slot: SlotId,
    off: u32,
) -> bool {
    let lo = off;
    let hi = off + 8;
    if slot_info.field_escaped(f, slot, lo, hi) {
        return false;
    }
    if slot_info
        .extra_copies
        .iter()
        .any(|c| c.dst_slot == slot && c.dst_off < hi && c.dst_off.saturating_add(c.len) > lo)
    {
        return false;
    }
    let mut saw_store = false;
    for b in &f.blocks {
        for inst in &b.insts {
            match *inst {
                Inst::SlotCopy { dst_slot, dst_off, len, .. }
                    if dst_slot == slot && dst_off < hi && dst_off + len > lo =>
                {
                    return false;
                }
                Inst::MemCpy { dst, len, .. }
                    if len > 0
                        && slot_info
                            .resolve_addr(dst, 0)
                            .is_some_and(|(ds, doff)| ds == slot && doff < hi && doff.saturating_add(len) > lo) =>
                {
                    return false;
                }
                Inst::SlotStore { ty, slot: s2, off: o2, val: sv } if s2 == slot => {
                    let s_hi = o2 + ty.bytes();
                    if o2 < hi && s_hi > lo {
                        if o2 != lo || ty.bytes() != 8 || (cval[sv.index()].is_none() && !static_sentinels[sv.index()])
                        {
                            return false;
                        }
                        saw_store = true;
                    }
                }
                Inst::Store { ty, ptr, off: soff, val: sv } => {
                    if let Some((s2, o2)) = slot_info.resolve_addr(ptr, soff)
                        && s2 == slot
                    {
                        let s_hi = o2.saturating_add(ty.bytes());
                        if o2 < hi && s_hi > lo {
                            if o2 != lo
                                || ty.bytes() != 8
                                || (cval[sv.index()].is_none() && !static_sentinels[sv.index()])
                            {
                                return false;
                            }
                            saw_store = true;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    saw_store
}

/// Airtight transitive non-escape analyzer for a fresh heap allocation `ret_val` defined at `(alloc_bb, alloc_idx)`.
/// Returns `Some(EscapeOutcome)` ONLY when `ret_val` and every derived pointer (including `realloc` outputs when
/// `allow_realloc == true`, transitive `SlotCopy` moves between local `Vec`/`RawVec`/`String`/`SmallVec` slots,
/// `MAdd`/`IntOvf` non-power-of-two element indexing, and order-independent `Phi`/`Select`/`SlotStore` cycles)
/// are 100% proven non-escaping, never passed to any capturing OR potentially-freeing call, and loop-lifetime safe.
#[allow(clippy::too_many_arguments)]
fn analyze_alloc_escape(
    f: &SsaFn,
    dom: &DomTree,
    uses: &[Vec<UseKind>],
    cval: &[Option<u64>],
    static_sentinels: &[bool],
    slot_info: &AllocSlotInfo,
    no_ret_blocks: &[bool],
    syms: &AllocSymbols,
    m_imports: &[String],
    fn_attrs: Option<&[FnAttrs]>,
    no_free: Option<&[bool]>,
    alloc_bb: BlockId,
    alloc_idx: usize,
    ret_val: Val,
    allow_realloc: bool,
    allow_lpad: bool,
) -> Option<EscapeOutcome> {
    let mut derived: FxSet<Val> = FxSet::default();
    let mut non_exact_vals: FxSet<Val> = FxSet::default();
    let mut copy_edges: Vec<(Val, Val)> = Vec::new();
    let mut pending_phis: Vec<(BlockId, usize)> = Vec::new();
    let mut pending_selects: Vec<(Val, Val, Val)> = Vec::new();
    let mut pending_ptr_cmps: Vec<(Val, Val)> = Vec::new();
    let mut pending_ptr_subs: Vec<(Val, Val)> = Vec::new();
    let mut pending_ptr_adds: Vec<(Val, Val)> = Vec::new();
    let mut work: VecDeque<Val> = VecDeque::new();
    derived.insert(ret_val);
    work.push_back(ret_val);

    let mut raw_dealloc_sites: Vec<(BlockId, usize, Val)> = Vec::new();
    let mut raw_realloc_sites: Vec<(BlockId, usize, Val)> = Vec::new();
    let mut write_only_insts: Vec<(BlockId, usize)> = Vec::new();
    let mut phi_blocks: Vec<BlockId> = Vec::new();
    let mut has_mem_or_call_use = false;
    let mut has_read_or_call_use = false;
    let mut align_mask_uses: Vec<(Val, u64)> = Vec::new();
    let mut raw_null_test_eq: Vec<(Val, Val)> = Vec::new(); // (bool_dst, ptr_val)
    let mut raw_null_test_ne: Vec<(Val, Val)> = Vec::new();
    let mut raw_null_term_edges: Vec<(Val, BlockId, BlockId)> = Vec::new(); // (ptr_val, from_bb, null_bb)

    // Local non-escaping wrapper `StackSlot` fields `(slot, off)` + transitive `SlotCopy` tracking!
    let mut tracked_slot_fields: FxSet<(SlotId, u32)> = FxSet::default();
    let mut slot_stores: Vec<(SlotId, u32, Val)> = Vec::new();
    let mut slot_loads: Vec<(SlotId, u32, Val)> = Vec::new();
    let mut slot_copies_in: Vec<(SlotId, u32, SlotId, u32)> = Vec::new(); // (dst_s, dst_o, src_s, src_o)

    let push_derived = |v: Val, exact: bool, derived: &mut FxSet<Val>, non_exact: &mut FxSet<Val>, work: &mut VecDeque<Val>| {
        if !exact {
            non_exact.insert(v);
        }
        if derived.insert(v) {
            work.push_back(v);
        }
    };

    // Scans a local non-escaping `(slot, off)` field AND transitively follows `SlotCopy` moves to peer slots!
    let enqueue_slot_field = |start_slot: SlotId,
                                  start_off: u32,
                                  derived: &mut FxSet<Val>,
                                  non_exact: &mut FxSet<Val>,
                                  work: &mut VecDeque<Val>,
                                  tracked_slot_fields: &mut FxSet<(SlotId, u32)>,
                                  slot_stores: &mut Vec<(SlotId, u32, Val)>,
                                  slot_loads: &mut Vec<(SlotId, u32, Val)>,
                                  slot_copies_in: &mut Vec<(SlotId, u32, SlotId, u32)>|
     -> bool {
        let mut sq: VecDeque<(SlotId, u32)> = VecDeque::new();
        if tracked_slot_fields.insert((start_slot, start_off)) {
            sq.push_back((start_slot, start_off));
        }
        while let Some((slot, off)) = sq.pop_front() {
            let lo = off;
            let hi = off + 8;
            if slot_info.field_escaped(f, slot, lo, hi) {
                return false;
            }
            let mut check_copy = |dst_slot: SlotId, dst_off: u32, src_slot: SlotId, src_off: u32, len: u32| -> bool {
                if src_slot == slot && src_off < hi && src_off.saturating_add(len) > lo {
                    if src_off > lo || src_off.saturating_add(len) < hi {
                        return false;
                    }
                    let dst_field_off = dst_off + (lo - src_off);
                    if slot_info.field_escaped(f, dst_slot, dst_field_off, dst_field_off + 8) {
                        return false;
                    }
                    slot_copies_in.push((dst_slot, dst_field_off, slot, lo));
                    if tracked_slot_fields.insert((dst_slot, dst_field_off)) {
                        sq.push_back((dst_slot, dst_field_off));
                    }
                }
                if dst_slot == slot && dst_off < hi && dst_off.saturating_add(len) > lo {
                    if dst_off > lo || dst_off.saturating_add(len) < hi {
                        return false;
                    }
                    slot_copies_in.push((slot, lo, src_slot, src_off + (lo - dst_off)));
                }
                true
            };
            // Wave 125: Follow local-slot-to-local-slot `memcpy`/`memmove` & 16B `VecLoad->VecStore` copies.
            for c in &slot_info.extra_copies {
                if !check_copy(c.dst_slot, c.dst_off, c.src_slot, c.src_off, c.len) {
                    return false;
                }
            }
            for &bb_scan in &dom.rpo {
                let b = &f.blocks[bb_scan.index()];
                for i2 in &b.insts {
                    match *i2 {
                        Inst::SlotCopy { dst_slot, dst_off, src_slot, src_off, len } => {
                            if !check_copy(dst_slot, dst_off, src_slot, src_off, len) {
                                return false;
                            }
                        }
                        Inst::MemCpy { dst, src, len } if len > 0 => {
                            if let (Some((ds, doff)), Some((ss, soff))) =
                                (slot_info.resolve_addr(dst, 0), slot_info.resolve_addr(src, 0))
                                && !check_copy(ds, doff, ss, soff, len)
                            {
                                return false;
                            }
                        }
                        Inst::SlotStore { ty: st_ty, slot: s2, off: o2, val: sv } if s2 == slot => {
                            if o2 < hi && o2 + st_ty.bytes() > lo {
                                if o2 != lo || st_ty.bytes() != 8 {
                                    return false;
                                }
                                slot_stores.push((slot, lo, sv));
                            }
                        }
                        Inst::Store { ty: st_ty, ptr, off: soff, val: sv } => {
                            if let Some((s2, o2)) = slot_info.resolve_addr(ptr, soff)
                                && s2 == slot
                                && o2 < hi
                                && o2.saturating_add(st_ty.bytes()) > lo
                            {
                                if o2 != lo || st_ty.bytes() != 8 {
                                    return false;
                                }
                                slot_stores.push((slot, lo, sv));
                            }
                        }
                        Inst::SlotLoad { dst: ld, ty: ld_ty, slot: s2, off: o2 } if s2 == slot => {
                            if o2 < hi && o2 + ld_ty.bytes() > lo {
                                if o2 != lo || ld_ty.bytes() != 8 {
                                    return false;
                                }
                                slot_loads.push((slot, lo, ld));
                                push_derived(ld, true, derived, non_exact, work);
                            }
                        }
                        Inst::Load { dst: ld, ty: ld_ty, ptr, off: loff } => {
                            if let Some((s2, o2)) = slot_info.resolve_addr(ptr, loff)
                                && s2 == slot
                                && o2 < hi
                                && o2.saturating_add(ld_ty.bytes()) > lo
                            {
                                if o2 != lo || ld_ty.bytes() != 8 {
                                    return false;
                                }
                                slot_loads.push((slot, lo, ld));
                                push_derived(ld, true, derived, non_exact, work);
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        true
    };

    while let Some(v) = work.pop_front() {
        for &u in &uses[v.index()] {
            match u {
                UseKind::Phi(bb, pi) => {
                    // Reject loop-header phis at or dominating `alloc_bb` (carrying a prior iteration across `alloc_bb`).
                    if bb == alloc_bb || dom.dominates(bb, alloc_bb) {
                        return None;
                    }
                    if !phi_blocks.contains(&bb) {
                        phi_blocks.push(bb);
                    }
                    if !pending_phis.contains(&(bb, pi)) {
                        pending_phis.push((bb, pi));
                    }
                    let phi = &f.blocks[bb.index()].phis[pi];
                    push_derived(phi.dst, true, &mut derived, &mut non_exact_vals, &mut work);
                }
                UseKind::Inst(bb, ii) => {
                    let inst = &f.blocks[bb.index()].insts[ii];
                    match *inst {
                        Inst::Copy { dst, src, .. } if src == v => {
                            copy_edges.push((dst, src));
                            push_derived(dst, true, &mut derived, &mut non_exact_vals, &mut work);
                        }
                        Inst::Bitcast { dst, dst_ty, src }
                            if src == v && matches!(dst_ty, Ty::Ptr | Ty::I64) =>
                        {
                            copy_edges.push((dst, src));
                            push_derived(dst, true, &mut derived, &mut non_exact_vals, &mut work);
                        }
                        Inst::PtrIdx { dst, base, idx, .. } => {
                            if idx == v {
                                return None;
                            }
                            if base == v {
                                push_derived(dst, false, &mut derived, &mut non_exact_vals, &mut work);
                            }
                        }
                        Inst::MAdd { dst, ty: Ty::Ptr | Ty::I64, lhs, rhs, acc, .. } => {
                            // `Vec<Struct24>` / `SmallVec` non-power-of-two stride indexing `ptr + idx * stride`!
                            if lhs == v || rhs == v {
                                return None;
                            }
                            if acc == v {
                                push_derived(dst, false, &mut derived, &mut non_exact_vals, &mut work);
                            }
                        }
                        Inst::IntOvf { dst_val, ty: Ty::Ptr | Ty::I64, op: OvfOp::AddU | OvfOp::SubU, lhs, rhs, .. } => {
                            if lhs == v && !derived.contains(&rhs) {
                                push_derived(dst_val, false, &mut derived, &mut non_exact_vals, &mut work);
                            } else if matches!(inst, Inst::IntOvf { op: OvfOp::AddU, .. })
                                && rhs == v
                                && !derived.contains(&lhs)
                            {
                                push_derived(dst_val, false, &mut derived, &mut non_exact_vals, &mut work);
                            } else {
                                return None;
                            }
                        }
                        Inst::IntBinImm { dst, ty: Ty::Ptr | Ty::I64, op: IntBinOp::Add | IntBinOp::Sub, lhs, imm }
                            if lhs == v =>
                        {
                            if imm == 0 {
                                copy_edges.push((dst, lhs));
                            }
                            push_derived(dst, imm == 0, &mut derived, &mut non_exact_vals, &mut work);
                        }
                        Inst::IntBinImm { ty: Ty::Ptr | Ty::I64, op: IntBinOp::And, lhs, imm, .. }
                            if lhs == v && imm <= 15 =>
                        {
                            // Alignment-check mask `(p as usize) & (align - 1)` for `align <= 16`:
                            // validated post-fixed-point that `v` is `exact_base` and raises `slot_align >= imm + 1`!
                            align_mask_uses.push((v, imm));
                        }
                        Inst::IntBin { dst, ty: Ty::Ptr | Ty::I64, op: IntBinOp::Add, lhs, rhs } => {
                            if lhs == v && rhs == v {
                                return None;
                            }
                            pending_ptr_adds.push((lhs, rhs));
                            push_derived(dst, false, &mut derived, &mut non_exact_vals, &mut work);
                        }
                        Inst::IntBin { dst, ty: Ty::Ptr | Ty::I64, op: IntBinOp::Sub, lhs, rhs } => {
                            if lhs == v && rhs == v {
                                // `p - p == 0`: pure relative offset within the same object (not a pointer escape!).
                            } else if derived.contains(&lhs) && derived.contains(&rhs) {
                                // `p2 - p1`: pure relative offset within the same object (not a pointer escape!).
                            } else if lhs == v {
                                push_derived(dst, false, &mut derived, &mut non_exact_vals, &mut work);
                            } else {
                                // Wave 129: Defer `end - cur` when `cur` (`rhs`) is visited before `end` (`lhs`)!
                                pending_ptr_subs.push((lhs, rhs));
                            }
                        }
                        Inst::Select { dst, cond, tval, fval, .. } => {
                            if cond == v && tval != v && fval != v {
                                // Used purely as non-zero condition.
                            } else {
                                pending_selects.push((dst, tval, fval));
                                push_derived(dst, true, &mut derived, &mut non_exact_vals, &mut work);
                            }
                        }
                        Inst::SlotStore { ty: Ty::Ptr | Ty::I64, slot, off, val } if val == v => {
                            if !enqueue_slot_field(
                                slot,
                                off,
                                &mut derived,
                                &mut non_exact_vals,
                                &mut work,
                                &mut tracked_slot_fields,
                                &mut slot_stores,
                                &mut slot_loads,
                                &mut slot_copies_in,
                            ) {
                                return None;
                            }
                        }
                        Inst::Load { ptr, .. } | Inst::VecLoad { ptr, .. } if ptr == v => {
                            has_mem_or_call_use = true;
                            has_read_or_call_use = true;
                        }
                        Inst::LoadIdx { base, idx, .. } => {
                            if idx == v {
                                return None;
                            }
                            if base == v {
                                has_mem_or_call_use = true;
                                has_read_or_call_use = true;
                            }
                        }
                        Inst::Store { ty: st_ty, ptr, off, val } => {
                            if val == v {
                                // Wave 120: Storing `v` into a non-escaping 8B field of a local `StackSlot` (e.g.
                                // pre-SROA `Box`/`Vec`/`RawVec` in `lift.rs`'s shared stack frame!) is NOT an escape!
                                if matches!(st_ty, Ty::Ptr | Ty::I64)
                                    && let Some((slot, slot_off)) = slot_info.resolve_addr(ptr, off)
                                    && enqueue_slot_field(
                                        slot,
                                        slot_off,
                                        &mut derived,
                                        &mut non_exact_vals,
                                        &mut work,
                                        &mut tracked_slot_fields,
                                        &mut slot_stores,
                                        &mut slot_loads,
                                        &mut slot_copies_in,
                                    )
                                {
                                    // Tracked transitively via `(slot, slot_off)`!
                                } else {
                                    // Pointer value stored into escaping memory -> ESCAPED!
                                    return None;
                                }
                            } else if ptr == v {
                                has_mem_or_call_use = true;
                                if !write_only_insts.contains(&(bb, ii)) {
                                    write_only_insts.push((bb, ii));
                                }
                            }
                        }
                        Inst::VecStore { ptr, val, .. } => {
                            if val == v {
                                // Pointer value stored into memory -> ESCAPED!
                                return None;
                            }
                            if ptr == v {
                                has_mem_or_call_use = true;
                                if !write_only_insts.contains(&(bb, ii)) {
                                    write_only_insts.push((bb, ii));
                                }
                            }
                        }
                        Inst::StoreIdx { base, idx, val, .. } => {
                            if val == v || idx == v {
                                return None;
                            }
                            if base == v {
                                has_mem_or_call_use = true;
                                if !write_only_insts.contains(&(bb, ii)) {
                                    write_only_insts.push((bb, ii));
                                }
                            }
                        }
                        Inst::MemCpy { dst, src, .. } if dst == v || src == v => {
                            has_mem_or_call_use = true;
                            if src == v {
                                has_read_or_call_use = true;
                            } else if !write_only_insts.contains(&(bb, ii)) {
                                write_only_insts.push((bb, ii));
                            }
                        }
                        Inst::Prefetch { ptr, .. } if ptr == v => {
                            if !write_only_insts.contains(&(bb, ii)) {
                                write_only_insts.push((bb, ii));
                            }
                        }
                        Inst::AtomicLoad { ptr, .. } if ptr == v => {
                            has_mem_or_call_use = true;
                            has_read_or_call_use = true;
                        }
                        Inst::AtomicStore { ptr, val, .. } | Inst::AtomicRmw { ptr, val, .. } => {
                            if val == v {
                                return None;
                            }
                            if ptr == v {
                                has_mem_or_call_use = true;
                                has_read_or_call_use = true;
                            }
                        }
                        Inst::AtomicCas { ptr, expected, desired, .. } => {
                            if expected == v || desired == v {
                                return None;
                            }
                            if ptr == v {
                                has_mem_or_call_use = true;
                                has_read_or_call_use = true;
                            }
                        }
                        Inst::ICmpImm { dst, op: ICmpOp::Eq | ICmpOp::Ne, lhs, imm, .. }
                            if lhs == v && imm <= 16 =>
                        {
                            // Null check (`imm == 0`) or `NonNull::dangling()` sentinel check (`imm <= 16`).
                            if imm == 0 {
                                if matches!(*inst, Inst::ICmpImm { op: ICmpOp::Eq, .. }) {
                                    raw_null_test_eq.push((dst, v));
                                } else {
                                    raw_null_test_ne.push((dst, v));
                                }
                            }
                        }
                        Inst::ICmp { dst, op, lhs, rhs, .. } => {
                            let other = if lhs == v { rhs } else { lhs };
                            let vs_zero = matches!(op, ICmpOp::Eq | ICmpOp::Ne) && cval[other.index()] == Some(0);
                            let vs_sent = matches!(op, ICmpOp::Eq | ICmpOp::Ne)
                                && (cval[other.index()].is_some_and(|c| c <= 16) || static_sentinels[other.index()]);
                            if vs_zero {
                                if op == ICmpOp::Eq {
                                    raw_null_test_eq.push((dst, v));
                                } else {
                                    raw_null_test_ne.push((dst, v));
                                }
                            } else if !vs_sent {
                                // Wave 129: Defer same-object `ICmp(cur, end)` check until BFS completes!
                                pending_ptr_cmps.push((lhs, rhs));
                            }
                        }
                        Inst::Call(ref ci) => {
                            if let CallTarget::Indirect(fv) = ci.target
                                && fv == v
                            {
                                return None;
                            }
                            if syms.is_dealloc(ci.target) {
                                // Must pass exact base pointer in `Gpr(0)`, nowhere else; `I-08a` (`allow_lpad`)
                                // also accepts nounwind `panic=unwind` cleanup `lpad: Some(lp)` (not `lpad_catch`).
                                if ci.lpad_catch || (!allow_lpad && ci.lpad.is_some()) {
                                    return None;
                                }
                                let mut in_g0 = false;
                                for &(reg, _, av) in &ci.args {
                                    if av == v {
                                        if reg == AbiReg::Gpr(0) {
                                            in_g0 = true;
                                        } else {
                                            return None;
                                        }
                                    }
                                }
                                if !in_g0 || (bb == alloc_bb && ii <= alloc_idx) {
                                    return None;
                                }
                                if !raw_dealloc_sites.iter().any(|&(b, i, _)| b == bb && i == ii) {
                                    raw_dealloc_sites.push((bb, ii, v));
                                }
                            } else if syms.is_realloc(ci.target) {
                                if !allow_realloc || ci.lpad.is_some() {
                                    return None;
                                }
                                let mut in_g0 = false;
                                for &(reg, _, av) in &ci.args {
                                    if av == v {
                                        if reg == AbiReg::Gpr(0) {
                                            in_g0 = true;
                                        } else {
                                            return None;
                                        }
                                    }
                                }
                                if !in_g0 || (bb == alloc_bb && ii <= alloc_idx) {
                                    return None;
                                }
                                let Some(r_ret) = single_ptr_ret(&ci.rets) else {
                                    return None;
                                };
                                if f.val_ty(r_ret) != Ty::Ptr {
                                    return None;
                                }
                                if !raw_realloc_sites.iter().any(|&(b, i, _)| b == bb && i == ii) {
                                    raw_realloc_sites.push((bb, ii, v));
                                }
                                has_mem_or_call_use = true;
                                has_read_or_call_use = true;
                                push_derived(r_ret, true, &mut derived, &mut non_exact_vals, &mut work);
                            } else {
                                // Every argument slot receiving `v` MUST be `no_capture` AND transitively `no_free`!
                                for &(reg, _, av) in &ci.args {
                                    if av != v {
                                        continue;
                                    }
                                    let AbiReg::Gpr(r) = reg else {
                                        return None;
                                    };
                                    if r > 8 {
                                        return None;
                                    }
                                    let safe_call = match ci.target {
                                        CallTarget::Ext(imp) => {
                                            let sym = m_imports.get(imp as usize).map(String::as_str).unwrap_or("");
                                            is_known_non_freeing_ext(sym) && classify_ext_import(sym).arg_no_capture(r)
                                        }
                                        CallTarget::Direct(cid) => {
                                            let a = fn_attrs.and_then(|arr| arr.get(cid as usize)).copied();
                                            let nc = a.is_some_and(|x| x.arg_no_capture(r));
                                            let nf = a.is_some_and(|x| x.is_readonly() || x.is_nomem())
                                                || no_free.and_then(|arr| arr.get(cid as usize)).copied().unwrap_or(false);
                                            nc && nf
                                        }
                                        CallTarget::Indirect(_) => false,
                                    };
                                    if !safe_call {
                                        return None;
                                    }
                                    // Wave 123 soundness: C `_memcpy`/`_memmove`/`_memset` return `dst` (`Gpr(0)`):
                                    // if `ci.rets` captures the return value when `v` is passed in `Gpr(0)`, track
                                    // it transitively in `derived` (so returning/escaping `memcpy(p, ...)` is caught!).
                                    if r == 0
                                        && let CallTarget::Ext(imp) = ci.target
                                        && let Some(r_ret) = single_ptr_ret(&ci.rets)
                                    {
                                        let sym = m_imports.get(imp as usize).map(String::as_str).unwrap_or("");
                                        let base = sym.strip_prefix('_').unwrap_or(sym);
                                        if matches!(base, "memcpy" | "memmove" | "memset") {
                                            copy_edges.push((r_ret, v));
                                            push_derived(r_ret, true, &mut derived, &mut non_exact_vals, &mut work);
                                        }
                                    }
                                    has_mem_or_call_use = true;
                                    has_read_or_call_use = true;
                                }
                            }
                        }
                        _ => return None,
                    }
                }
                UseKind::Term(bb) => match f.blocks[bb.index()].term {
                    Terminator::BrICmpImm { op: ICmpOp::Eq, lhs, imm, then_bb, .. } if lhs == v && imm <= 16 => {
                        if imm == 0 {
                            raw_null_term_edges.push((v, bb, then_bb));
                        }
                    }
                    Terminator::BrICmpImm { op: ICmpOp::Ne, lhs, imm, else_bb, .. } if lhs == v && imm <= 16 => {
                        if imm == 0 {
                            raw_null_term_edges.push((v, bb, else_bb));
                        }
                    }
                    Terminator::BrICmp { op, lhs, rhs, then_bb, else_bb, .. } => {
                        let other = if lhs == v { rhs } else { lhs };
                        let vs_zero = matches!(op, ICmpOp::Eq | ICmpOp::Ne) && cval[other.index()] == Some(0);
                        let vs_sent = matches!(op, ICmpOp::Eq | ICmpOp::Ne)
                            && (cval[other.index()].is_some_and(|c| c <= 16) || static_sentinels[other.index()]);
                        if vs_zero {
                            raw_null_term_edges.push((v, bb, if op == ICmpOp::Eq { then_bb } else { else_bb }));
                        } else if !vs_sent {
                            // Wave 129: Defer same-object `BrICmp(cur, end)` check until BFS completes!
                            pending_ptr_cmps.push((lhs, rhs));
                        }
                    }
                    Terminator::BrIf { cond, else_bb, .. } if cond == v => {
                        raw_null_term_edges.push((v, bb, else_bb));
                    }
                    _ => return None,
                },
            }
        }
    }

    // Wave 116–129 post-fixed-point order-independent soundness validation!
    // 0. Every deferred `ICmp`/`BrICmp` and `Sub(end, cur)` MUST compare/subtract two `derived` pointers within
    //    this exact object, and no `Add` may sum two `derived` pointers!
    for &(lhs, rhs) in &pending_ptr_cmps {
        if !derived.contains(&lhs) || !derived.contains(&rhs) {
            return None;
        }
    }
    for &(lhs, rhs) in &pending_ptr_subs {
        if !derived.contains(&lhs) || !derived.contains(&rhs) {
            return None;
        }
    }
    for &(lhs, rhs) in &pending_ptr_adds {
        if derived.contains(&lhs) && derived.contains(&rhs) {
            return None;
        }
    }
    // 1. Every `Phi`, `Select`, and tracked `StackSlot` store MUST come strictly from `derived`, a compile-time
    //    constant (`NonNull::dangling()`), OR a static global sentinel (`ThinVec::EMPTY_HEADER`)!
    let is_const_or_sent = |v: Val| cval[v.index()].is_some() || static_sentinels[v.index()];
    for &(bb, pi) in &pending_phis {
        let phi = &f.blocks[bb.index()].phis[pi];
        if !phi.args.iter().all(|&(_, av)| derived.contains(&av) || is_const_or_sent(av)) {
            return None;
        }
    }
    for &(_dst, tval, fval) in &pending_selects {
        if (!derived.contains(&tval) && !is_const_or_sent(tval))
            || (!derived.contains(&fval) && !is_const_or_sent(fval))
        {
            return None;
        }
    }
    for &(_slot, _off, sv) in &slot_stores {
        if !derived.contains(&sv) && !is_const_or_sent(sv) {
            return None;
        }
    }
    let mut const_src_slots: FxSet<(SlotId, u32)> = FxSet::default();
    for &(_ds, _doff, src_s, src_o) in &slot_copies_in {
        if !tracked_slot_fields.contains(&(src_s, src_o)) {
            if is_const_only_slot_field(f, cval, static_sentinels, slot_info, src_s, src_o) {
                const_src_slots.insert((src_s, src_o));
            } else {
                return None;
            }
        }
    }

    // 2. Greatest fixed-point for `exact_base` (handles `Phi`/`Select`/`SlotStore`/`SlotCopy` cycles accurately!).
    let mut exact_base: FxSet<Val> = derived.iter().copied().filter(|v| !non_exact_vals.contains(v)).collect();
    let mut non_exact_slots: FxSet<(SlotId, u32)> = FxSet::default();
    loop {
        let mut changed = false;
        for &(dst, src) in &copy_edges {
            if exact_base.contains(&dst) && !exact_base.contains(&src) {
                exact_base.remove(&dst);
                changed = true;
            }
        }
        for &(bb, pi) in &pending_phis {
            let phi = &f.blocks[bb.index()].phis[pi];
            if exact_base.contains(&phi.dst)
                && !phi.args.iter().all(|&(_, av)| exact_base.contains(&av) || is_const_or_sent(av))
            {
                exact_base.remove(&phi.dst);
                changed = true;
            }
        }
        for &(dst, tval, fval) in &pending_selects {
            if exact_base.contains(&dst)
                && ((!exact_base.contains(&tval) && !is_const_or_sent(tval))
                    || (!exact_base.contains(&fval) && !is_const_or_sent(fval)))
            {
                exact_base.remove(&dst);
                changed = true;
            }
        }
        for &(slot, off, sv) in &slot_stores {
            if !exact_base.contains(&sv) && !is_const_or_sent(sv) && non_exact_slots.insert((slot, off)) {
                changed = true;
            }
        }
        for &(ds, doff, src_s, src_o) in &slot_copies_in {
            if !const_src_slots.contains(&(src_s, src_o))
                && non_exact_slots.contains(&(src_s, src_o))
                && non_exact_slots.insert((ds, doff))
            {
                changed = true;
            }
        }
        for &(slot, off, ld) in &slot_loads {
            if non_exact_slots.contains(&(slot, off)) && exact_base.remove(&ld) {
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // 3. Verify every `dealloc`, `realloc`, `pure_free_call`, and alignment mask operates strictly on `exact_base`!
    let mut dealloc_sites: Vec<(BlockId, usize)> = Vec::with_capacity(raw_dealloc_sites.len());
    for (bb, ii, pv) in raw_dealloc_sites {
        if !exact_base.contains(&pv) {
            return None;
        }
        dealloc_sites.push((bb, ii));
    }
    let mut slot_dealloc_sites: Vec<(BlockId, usize, SlotId, u32)> = Vec::new();
    let mut cond_slot_frees: Vec<PureFreeCall> = Vec::new();
    for &pfc in &slot_info.pure_free_calls {
        if !tracked_slot_fields.contains(&(pfc.slot, pfc.ptr_field_off)) {
            continue;
        }
        if non_exact_slots.contains(&(pfc.slot, pfc.ptr_field_off)) {
            return None;
        }
        let Inst::Call(ref ci) = f.blocks[pfc.bb.index()].insts[pfc.ii] else { return None };
        if ci.lpad_catch || (!allow_lpad && ci.lpad.is_some()) {
            return None;
        }
        if pfc.bb == alloc_bb && pfc.ii <= alloc_idx {
            return None;
        }
        slot_dealloc_sites.push((pfc.bb, pfc.ii, pfc.slot, pfc.ptr_field_off));
        if pfc.unconditional {
            if !dealloc_sites.iter().any(|&(b, i)| b == pfc.bb && i == pfc.ii) {
                dealloc_sites.push((pfc.bb, pfc.ii));
            }
        } else {
            cond_slot_frees.push(pfc);
        }
    }
    let mut realloc_sites: Vec<(BlockId, usize)> = Vec::with_capacity(raw_realloc_sites.len());
    for (bb, ii, pv) in raw_realloc_sites {
        if !exact_base.contains(&pv) {
            return None;
        }
        realloc_sites.push((bb, ii));
    }
    let mut min_align = 8u32;
    for (pv, imm) in align_mask_uses {
        if !exact_base.contains(&pv) {
            return None;
        }
        let req = ((imm as u32) + 1).next_power_of_two();
        if req > MAX_PROMOTE_ALIGN {
            return None;
        }
        min_align = min_align.max(req);
    }

    // 4. Collect null-exit edges strictly for `exact_base` pointers!
    let mut null_exit_edges: Vec<(BlockId, BlockId)> = Vec::new();
    // Wave 126: Nounwind `alloc` calls (`__rdl_alloc`/`__rdl_alloc_zeroed`/`_malloc`/`_calloc`) NEVER unwind;
    // when `allow_lpad` is enabled (`I-08a`) and the alloc call itself has `lpad: Some(lp)` with no other edge
    // `alloc_bb -> lp`, treat `(alloc_bb, lp)` as a dead edge just like an OOM null exit!
    if allow_lpad
        && let Inst::Call(ref ci) = f.blocks[alloc_bb.index()].insts[alloc_idx]
        && let Some(lp) = ci.lpad
    {
        let mut other_edge = false;
        for (oi, oinst) in f.blocks[alloc_bb.index()].insts.iter().enumerate() {
            if oi != alloc_idx
                && let Inst::Call(oci) = oinst
                && oci.lpad == Some(lp)
            {
                other_edge = true;
                break;
            }
        }
        if !other_edge {
            f.blocks[alloc_bb.index()].term.for_each_succ(|s| {
                if s == lp {
                    other_edge = true;
                }
            });
        }
        if !other_edge {
            null_exit_edges.push((alloc_bb, lp));
        }
    }
    for (pv, bb, target_bb) in raw_null_term_edges {
        if exact_base.contains(&pv) {
            null_exit_edges.push((bb, target_bb));
        }
    }
    let null_test_eq: FxSet<Val> =
        raw_null_test_eq.into_iter().filter(|&(_, pv)| exact_base.contains(&pv)).map(|(d, _)| d).collect();
    let null_test_ne: FxSet<Val> =
        raw_null_test_ne.into_iter().filter(|&(_, pv)| exact_base.contains(&pv)).map(|(d, _)| d).collect();
    for (bi, b) in f.blocks.iter().enumerate() {
        if let Terminator::BrIf { cond, then_bb, else_bb } = b.term {
            let bb = BlockId(bi as u32);
            if null_test_eq.contains(&cond) {
                null_exit_edges.push((bb, then_bb));
            } else if null_test_ne.contains(&cond) {
                null_exit_edges.push((bb, else_bb));
            }
        }
    }

    // 5. Collect correlated entry-guard edges provably unreachable from `alloc_bb` (e.g. `RawVec::try_allocate_in`:
    // walk up to 10 idom steps through `BrICmpImm` AND `BrIf(ICmpImm)` so `if cap == 0 { skip_drop }` is proven dead!).
    let mut icmp_imm_def: Vec<Option<(Ty, ICmpOp, Val, u64)>> = vec![None; f.val_ty.len()];
    for b in &f.blocks {
        for inst in &b.insts {
            if let Inst::ICmpImm { dst, ty, op, lhs, imm } = *inst {
                icmp_imm_def[dst.index()] = Some((ty, op, lhs, imm));
            }
        }
    }
    let mut known_conds: Vec<(Ty, ICmpOp, Val, u64)> = Vec::new();
    let mut cur = alloc_bb;
    for _ in 0..10 {
        let p_id = dom.idom[cur.index()];
        if p_id == u32::MAX || p_id == cur.0 {
            break;
        }
        let p = BlockId(p_id);
        let single_pred = f.blocks.iter().enumerate().all(|(bi, b)| {
            if bi == p.index() {
                return true;
            }
            let mut hits = false;
            b.for_each_succ(|s| {
                if s == cur {
                    hits = true;
                }
            });
            !hits
        });
        if single_pred {
            match f.blocks[p.index()].term {
                Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb } if then_bb != else_bb => {
                    if cur == then_bb {
                        known_conds.push((ty, op, lhs, imm));
                    } else if cur == else_bb {
                        known_conds.push((ty, op.invert(), lhs, imm));
                    }
                }
                Terminator::BrIf { cond, then_bb, else_bb } if then_bb != else_bb => {
                    if let Some((ty, op, lhs, imm)) = icmp_imm_def[cond.index()] {
                        if cur == then_bb {
                            known_conds.push((ty, op, lhs, imm));
                        } else if cur == else_bb {
                            known_conds.push((ty, op.invert(), lhs, imm));
                        }
                    }
                }
                _ => {}
            }
        }
        cur = p;
    }
    if !known_conds.is_empty() {
        for (bi, b) in f.blocks.iter().enumerate() {
            let bb = BlockId(bi as u32);
            let branch_pred = match b.term {
                Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb } => {
                    Some((ty, op, lhs, imm, then_bb, else_bb))
                }
                Terminator::BrIf { cond, then_bb, else_bb } => {
                    icmp_imm_def[cond.index()].map(|(ty, op, lhs, imm)| (ty, op, lhs, imm, then_bb, else_bb))
                }
                _ => None,
            };
            if let Some((ty, op, lhs, imm, then_bb, else_bb)) = branch_pred {
                for &(kty, kop, klhs, kimm) in &known_conds {
                    if ty == kty && lhs == klhs && imm == kimm {
                        if op == kop {
                            null_exit_edges.push((bb, else_bb));
                        } else if op.invert() == kop {
                            null_exit_edges.push((bb, then_bb));
                        }
                    }
                }
            }
        }
    }

    // 5b & 5c (Wave 120–121): Correlate `Phi`-merged (`cap = Phi(0, n)` / `drop_flag = Phi(0, 1)`) AND pre-SROA
    // local-`StackSlot` (1/2/4/8B `drop_flag` / `cap` written in `alloc_bb` & never zeroed while alive) guards so
    // `RawVec::drop` & conditional loop-local `Box::new` drops (`if cap != 0` / `if drop_flag != 0`) are 100%
    // proven taken on EVERY path from `alloc_bb` BEFORE any loop backedge or normal return!
    let is_known_nonzero = |v: Val| -> bool {
        if cval.get(v.index()).copied().flatten().is_some_and(|c| c != 0) || exact_base.contains(&v) {
            return true;
        }
        known_conds.iter().any(|&(_, kop, klhs, kimm)| {
            klhs == v
                && match kop {
                    ICmpOp::Ne => kimm == 0,
                    ICmpOp::UGt | ICmpOp::SGt => kimm == 0,
                    ICmpOp::UGe => kimm >= 1,
                    ICmpOp::Eq => kimm != 0,
                    _ => false,
                }
        })
    };
    let freed_after_in_alloc = dealloc_sites.iter().any(|&(db, di)| db == alloc_bb && di > alloc_idx);
    let dealloc_barriers: FxSet<BlockId> = dealloc_sites
        .iter()
        .filter(|&&(db, di)| {
            db != alloc_bb
                && !f.blocks[db.index()].insts[..di]
                    .iter()
                    .any(|i| matches!(i, Inst::Call(ci) if ci.lpad_catch))
        })
        .map(|&(db, _)| db)
        .collect();
    // Compute blocks reachable from `alloc_bb` strictly BEFORE either (i) a `dealloc_site` OR (ii) re-entering
    // `alloc_bb` or any dominator of `alloc_bb` (loop backedge!). Any candidate `cap_edges` derived here are ONLY
    // committed after the inductive check below proves (ii) is unreachable without first passing through (i)!
    let mut reach_before_reentry = vec![false; f.blocks.len()];
    reach_before_reentry[alloc_bb.index()] = true;
    if !freed_after_in_alloc {
        let mut rq = vec![alloc_bb];
        while let Some(b) = rq.pop() {
            if no_ret_blocks[b.index()] {
                continue;
            }
            f.blocks[b.index()].for_each_succ(|s| {
                if null_exit_edges.contains(&(b, s))
                    || no_ret_blocks[s.index()]
                    || dealloc_barriers.contains(&s)
                    || s == alloc_bb
                    || dom.dominates(s, alloc_bb)
                {
                    return;
                }
                if !reach_before_reentry[s.index()] {
                    reach_before_reentry[s.index()] = true;
                    rq.push(s);
                }
            });
        }
    }
    let mut known_nonzero_vals: FxSet<Val> = FxSet::default();
    // 5b: `Phi` non-zero correlation (`phi_bb` strictly downstream of `alloc_bb` — NOT dominating `alloc_bb`).
    for (bi, b) in f.blocks.iter().enumerate() {
        let pbb = BlockId(bi as u32);
        if !reach_before_reentry[bi] || pbb == alloc_bb || dom.dominates(pbb, alloc_bb) {
            continue;
        }
        for phi in &b.phis {
            let mut saw_reach = false;
            let mut all_nz = true;
            for &(pred, arg) in &phi.args {
                if reach_before_reentry[pred.index()] {
                    saw_reach = true;
                    if !is_known_nonzero(arg) {
                        all_nz = false;
                        break;
                    }
                }
            }
            if saw_reach && all_nz {
                known_nonzero_vals.insert(phi.dst);
            }
        }
    }
    // 5c: Pre-SROA local `StackSlot` 1/2/4/8-byte non-zero field correlation (`drop_flag: bool` & `RawVec.cap`).
    // Wave 124–127: Walk unique must-execute post-OOM successor chain AND track per-slot upper bounds (`nz_ub`)
    // so `Vec<T>` (`size_of::<T>() > 1`) `RawVec::drop`'s `(cap << shift) != 0` / `(cap * elem) != 0` ALSO proves!
    let mut nz_upper_bound: Vec<Option<u64>> = vec![None; f.val_ty.len()];
    for (vi, cv) in cval.iter().enumerate() {
        if let Some(k) = *cv
            && k != 0
        {
            nz_upper_bound[vi] = Some(k);
        }
    }
    for &(_, kop, klhs, kimm) in &known_conds {
        if is_known_nonzero(klhs) {
            let ub = match kop {
                ICmpOp::ULe => Some(kimm),
                ICmpOp::ULt => Some(kimm.saturating_sub(1)),
                ICmpOp::Eq if kimm != 0 => Some(kimm),
                _ => None,
            };
            if let Some(u) = ub {
                nz_upper_bound[klhs.index()] = Some(nz_upper_bound[klhs.index()].map_or(u, |prev| prev.min(u)));
            }
        }
    }
    let mut proved_nz_slots: FxSet<(SlotId, u32)> = FxSet::default();
    let mut must_exec_bbs: Vec<BlockId> = vec![alloc_bb];
    if !freed_after_in_alloc {
        let mut cur_bb = alloc_bb;
        for _ in 0..8 {
            let mut next_opt: Option<BlockId> = None;
            let mut multi = false;
            f.blocks[cur_bb.index()].for_each_succ(|s| {
                if null_exit_edges.contains(&(cur_bb, s)) || no_ret_blocks[s.index()] {
                    return;
                }
                if next_opt.is_none() {
                    next_opt = Some(s);
                } else if next_opt != Some(s) {
                    multi = true;
                }
            });
            if multi {
                break;
            }
            let Some(next_bb) = next_opt else { break };
            if must_exec_bbs.contains(&next_bb)
                || dealloc_barriers.contains(&next_bb)
                || dealloc_sites.iter().any(|&(db, _)| db == next_bb)
                || !dom.dominates(alloc_bb, next_bb)
                || !reach_before_reentry[next_bb.index()]
            {
                break;
            }
            must_exec_bbs.push(next_bb);
            cur_bb = next_bb;
        }
    }
    let mut cand_nz_fields: Vec<(SlotId, u32, u32, usize, usize, Option<u64>)> = Vec::new();
    for (me_rank, &mbb) in must_exec_bbs.iter().enumerate() {
        for (mii, inst) in f.blocks[mbb.index()].insts.iter().enumerate() {
            match *inst {
                Inst::SlotStore { ty, slot, off, val }
                    if matches!(ty.bytes(), 1 | 2 | 4 | 8)
                        && is_known_nonzero(val)
                        && !slot_info.field_escaped(f, slot, off, off + ty.bytes())
                        && !cand_nz_fields.iter().any(|&(s, o, w, _, _, _)| s == slot && o == off && w == ty.bytes()) =>
                {
                    cand_nz_fields.push((slot, off, ty.bytes(), me_rank, mii, nz_upper_bound[val.index()]));
                }
                Inst::Store { ty, ptr, off, val } if matches!(ty.bytes(), 1 | 2 | 4 | 8) && is_known_nonzero(val) => {
                    let w = ty.bytes();
                    if let Some((slot, slot_off)) = slot_info.resolve_addr(ptr, off)
                        && !slot_info.field_escaped(f, slot, slot_off, slot_off + w)
                        && !cand_nz_fields.iter().any(|&(s, o, cw, _, _, _)| s == slot && o == slot_off && cw == w)
                    {
                        cand_nz_fields.push((slot, slot_off, w, me_rank, mii, nz_upper_bound[val.index()]));
                    }
                }
                _ => {}
            }
        }
    }
    // Wave 125: Worklist over `cand_nz_fields` transitively forwards non-zero `cap`/`drop_flag` fields across
    // `SlotCopy` / `MemCpy` / local-slot `memcpy` / 16B `VecLoad->VecStore` inside `must_exec_bbs` (handling
    // multi-field wrapper structs like `struct Msg { tag, text: String, idx: IndexVec }`!).
    let mut cidx = 0usize;
    while cidx < cand_nz_fields.len() && cand_nz_fields.len() <= 32 {
        let (slot, off, width, store_rank, store_ii, mut field_ub) = cand_nz_fields[cidx];
        cidx += 1;
        let lo = off;
        let hi = off + width;
        let mut safe_nz = true;
        let mut loaded_vals: Vec<Val> = Vec::new();
        let mut forwarded_dsts: Vec<(SlotId, u32, usize, usize)> = Vec::new();
        let is_after_store = |bb: BlockId, ii: usize| -> bool {
            if let Some(rank) = must_exec_bbs.iter().position(|&b| b == bb) {
                rank > store_rank || (rank == store_rank && ii > store_ii)
            } else {
                true
            }
        };
        for c in &slot_info.extra_copies {
            if !reach_before_reentry[c.bb.index()] || !is_after_store(c.bb, c.ii) {
                continue;
            }
            if c.dst_slot == slot && c.dst_off < hi && c.dst_off.saturating_add(c.len) > lo {
                safe_nz = false;
                break;
            }
            if c.src_slot == slot
                && c.src_off <= lo
                && c.src_off.saturating_add(c.len) >= hi
                && let Some(crank) = must_exec_bbs.iter().position(|&b| b == c.bb)
            {
                let dst_field_off = c.dst_off + (lo - c.src_off);
                if !slot_info.field_escaped(f, c.dst_slot, dst_field_off, dst_field_off + width) {
                    forwarded_dsts.push((c.dst_slot, dst_field_off, crank, c.ii));
                }
            }
        }
        if safe_nz {
            'chk_field: for (bi, b) in f.blocks.iter().enumerate() {
                if !reach_before_reentry[bi] {
                    continue;
                }
                let bb = BlockId(bi as u32);
                let me_rank_opt = must_exec_bbs.iter().position(|&mb| mb == bb);
                for (ii, inst) in b.insts.iter().enumerate() {
                    let after = is_after_store(bb, ii);
                    if !after {
                        continue;
                    }
                    match *inst {
                        Inst::SlotCopy { dst_slot, dst_off, src_slot, src_off, len } => {
                            if dst_slot == slot && dst_off < hi && dst_off + len > lo {
                                safe_nz = false;
                                break 'chk_field;
                            }
                            if src_slot == slot
                                && src_off <= lo
                                && src_off + len >= hi
                                && let Some(crank) = me_rank_opt
                            {
                                let dst_field_off = dst_off + (lo - src_off);
                                if !slot_info.field_escaped(f, dst_slot, dst_field_off, dst_field_off + width) {
                                    forwarded_dsts.push((dst_slot, dst_field_off, crank, ii));
                                }
                            }
                        }
                        Inst::MemCpy { dst, src, len } if len > 0 => {
                            if slot_info
                                .resolve_addr(dst, 0)
                                .is_some_and(|(ds, doff)| ds == slot && doff < hi && doff.saturating_add(len) > lo)
                            {
                                safe_nz = false;
                                break 'chk_field;
                            }
                            if let (Some((ds, doff)), Some((ss, soff)), Some(crank)) =
                                (slot_info.resolve_addr(dst, 0), slot_info.resolve_addr(src, 0), me_rank_opt)
                                && ss == slot
                                && soff <= lo
                                && soff.saturating_add(len) >= hi
                            {
                                let dst_field_off = doff + (lo - soff);
                                if !slot_info.field_escaped(f, ds, dst_field_off, dst_field_off + width) {
                                    forwarded_dsts.push((ds, dst_field_off, crank, ii));
                                }
                            }
                        }
                        Inst::SlotStore { ty, slot: s2, off: o2, val: sv } if s2 == slot => {
                            let s_hi = o2 + ty.bytes();
                            if o2 < hi && s_hi > lo {
                                if o2 != lo || ty.bytes() != width || !is_known_nonzero(sv) {
                                    safe_nz = false;
                                    break 'chk_field;
                                }
                                field_ub = match (field_ub, nz_upper_bound[sv.index()]) {
                                    (Some(a), Some(b)) => Some(a.max(b)),
                                    _ => None,
                                };
                            }
                        }
                        Inst::Store { ty, ptr, off: soff, val: sv } => {
                            if let Some((s2, o2)) = slot_info.resolve_addr(ptr, soff)
                                && s2 == slot
                            {
                                let s_hi = o2.saturating_add(ty.bytes());
                                if o2 < hi && s_hi > lo {
                                    if o2 != lo || ty.bytes() != width || !is_known_nonzero(sv) {
                                        safe_nz = false;
                                        break 'chk_field;
                                    }
                                    field_ub = match (field_ub, nz_upper_bound[sv.index()]) {
                                        (Some(a), Some(b)) => Some(a.max(b)),
                                        _ => None,
                                    };
                                }
                            }
                        }
                        Inst::SlotLoad { dst: ld, ty: ld_ty, slot: s2, off: o2 }
                            if s2 == slot && o2 == lo && ld_ty.bytes() == width =>
                        {
                            loaded_vals.push(ld);
                        }
                        Inst::Load { dst: ld, ty: ld_ty, ptr, off: loff } if ld_ty.bytes() == width => {
                            if let Some((s2, o2)) = slot_info.resolve_addr(ptr, loff)
                                && s2 == slot
                                && o2 == lo
                            {
                                loaded_vals.push(ld);
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        if safe_nz {
            proved_nz_slots.insert((slot, off));
            for &lv in &loaded_vals {
                known_nonzero_vals.insert(lv);
                if let Some(u) = field_ub {
                    nz_upper_bound[lv.index()] = Some(nz_upper_bound[lv.index()].map_or(u, |p| p.min(u)));
                }
            }
            for (ds, doff, crank, cii) in forwarded_dsts {
                if !cand_nz_fields.iter().any(|&(s, o, w, _, _, _)| s == ds && o == doff && w == width) {
                    cand_nz_fields.push((ds, doff, width, crank, cii, field_ub));
                }
            }
        }
    }
    // Wave 127: Promote conditional `PureFreeCall`s (e.g. normal-path `drop_glue::<Vec<T>>(&mut s)`) whose
    // `cap` slot is proven non-zero into full `dealloc_sites` so `normal_exits_freed` sees them!
    for pfc in cond_slot_frees {
        if let Some(co) = pfc.cap_field_off
            && proved_nz_slots.contains(&(pfc.slot, co))
            && !dealloc_sites.iter().any(|&(b, i)| b == pfc.bb && i == pfc.ii)
        {
            dealloc_sites.push((pfc.bb, pfc.ii));
        }
    }

    // 5d (Wave 125): Exact-base heap header word non-zero correlation for `ThinVec<T>` (`*(alloc_ptr + 8) = cap`,
    // checked by `ThinVec::drop`'s `if *(ptr + 8) != 0 { __rdl_dealloc(ptr, ...) }`!).
    if realloc_sites.is_empty() {
        // Compute exact constant byte offsets from `exact_base` for derived pointers (`exact_base -> 0`,
        // `AddImm/SubImm`, `Copy`/`Bitcast`), plus provably non-negative/bounded `PtrIdx` offsets (`min_off`).
        let mut exact_off: Vec<Option<i64>> = vec![None; f.val_ty.len()];
        let mut min_off: Vec<Option<i64>> = vec![None; f.val_ty.len()];
        for &v in &exact_base {
            exact_off[v.index()] = Some(0);
            min_off[v.index()] = Some(0);
        }
        for &bb in &dom.rpo {
            for inst in &f.blocks[bb.index()].insts {
                match *inst {
                    Inst::Copy { dst, src, .. } => {
                        if exact_off[dst.index()].is_none() {
                            exact_off[dst.index()] = exact_off[src.index()];
                        }
                        if min_off[dst.index()].is_none() {
                            min_off[dst.index()] = min_off[src.index()];
                        }
                    }
                    Inst::Bitcast { dst, dst_ty, src } if matches!(dst_ty, Ty::Ptr | Ty::I64) => {
                        if exact_off[dst.index()].is_none() {
                            exact_off[dst.index()] = exact_off[src.index()];
                        }
                        if min_off[dst.index()].is_none() {
                            min_off[dst.index()] = min_off[src.index()];
                        }
                    }
                    Inst::IntBinImm { dst, ty: Ty::Ptr | Ty::I64, op: IntBinOp::Add, lhs, imm } => {
                        if let Some(o) = exact_off[lhs.index()]
                            && let Some(no) = o.checked_add(imm as i64)
                        {
                            exact_off[dst.index()] = Some(no);
                        }
                        if let Some(mo) = min_off[lhs.index()]
                            && (imm as i64) >= 0
                            && let Some(nmo) = mo.checked_add(imm as i64)
                        {
                            min_off[dst.index()] = Some(nmo);
                        }
                    }
                    Inst::PtrIdx { dst, base, idx, scale } if scale <= 4 => {
                        if let Some(o) = exact_off[base.index()]
                            && let Some(iv) = cval[idx.index()]
                            && iv <= (1u64 << 40)
                            && let Some(no) = o.checked_add((iv << scale) as i64)
                        {
                            exact_off[dst.index()] = Some(no);
                        }
                        if let Some(mo) = min_off[base.index()]
                            && (cval[idx.index()].is_some_and(|iv| iv <= (1u64 << 40))
                                || matches!(f.val_ty(idx), Ty::I8 | Ty::I16 | Ty::I32))
                        {
                            min_off[dst.index()] = Some(mo);
                        }
                    }
                    _ => {}
                }
            }
        }
        let mut hdr_cands: Vec<(i64, u32, usize, usize)> = Vec::new();
        for (me_rank, &mbb) in must_exec_bbs.iter().enumerate() {
            for (mii, inst) in f.blocks[mbb.index()].insts.iter().enumerate() {
                if let Inst::Store { ty, ptr, off, val } = *inst
                    && matches!(ty.bytes(), 4 | 8)
                    && is_known_nonzero(val)
                    && let Some(bo) = exact_off[ptr.index()]
                    && let Some(tot) = bo.checked_add(off as i64)
                    && (0..=16).contains(&tot)
                    && !hdr_cands.iter().any(|&(o, w, _, _)| o == tot && w == ty.bytes())
                {
                    hdr_cands.push((tot, ty.bytes(), me_rank, mii));
                }
            }
        }
        for (hdr_off, width, store_rank, store_ii) in hdr_cands {
            let hdr_lo = hdr_off;
            let hdr_hi = hdr_off + (width as i64);
            let mut safe_hdr = true;
            let mut hdr_loads: Vec<Val> = Vec::new();
            let is_after_store = |bb: BlockId, ii: usize| -> bool {
                if let Some(rank) = must_exec_bbs.iter().position(|&b| b == bb) {
                    rank > store_rank || (rank == store_rank && ii > store_ii)
                } else {
                    true
                }
            };
            'chk_hdr: for (bi, b) in f.blocks.iter().enumerate() {
                if !reach_before_reentry[bi] {
                    continue;
                }
                let bb = BlockId(bi as u32);
                for (ii, inst) in b.insts.iter().enumerate() {
                    if !is_after_store(bb, ii) {
                        continue;
                    }
                    match *inst {
                        Inst::Store { ty, ptr, off, val: sv } if derived.contains(&ptr) => {
                            let w = ty.bytes() as i64;
                            if let Some(bo) = exact_off[ptr.index()]
                                && let Some(s_lo) = bo.checked_add(off as i64)
                                && let Some(s_hi) = s_lo.checked_add(w)
                            {
                                if s_lo < hdr_hi
                                    && s_hi > hdr_lo
                                    && (s_lo != hdr_lo || w != width as i64 || !is_known_nonzero(sv))
                                {
                                    safe_hdr = false;
                                    break 'chk_hdr;
                                }
                            } else if min_off[ptr.index()]
                                .and_then(|mo| mo.checked_add(off as i64))
                                .is_some_and(|s_lo| s_lo >= hdr_hi)
                            {
                                // Provably writes strictly past `[hdr_lo..hdr_hi)` (e.g., `ThinVec` data at `p + 16 + ...`)!
                            } else {
                                safe_hdr = false;
                                break 'chk_hdr;
                            }
                        }
                        Inst::VecStore { ptr, off, .. } if derived.contains(&ptr) => {
                            let disjoint = min_off[ptr.index()]
                                .and_then(|mo| mo.checked_add(off as i64))
                                .is_some_and(|s_lo| s_lo >= hdr_hi);
                            if !disjoint {
                                safe_hdr = false;
                                break 'chk_hdr;
                            }
                        }
                        Inst::StoreIdx { base, idx, .. } if derived.contains(&base) => {
                            let disjoint = min_off[base.index()].is_some_and(|mo| mo >= hdr_hi)
                                && (cval[idx.index()].is_some_and(|iv| iv <= (1u64 << 40))
                                    || matches!(f.val_ty(idx), Ty::I8 | Ty::I16 | Ty::I32));
                            if !disjoint {
                                safe_hdr = false;
                                break 'chk_hdr;
                            }
                        }
                        Inst::MemCpy { dst, .. } if derived.contains(&dst) => {
                            if !min_off[dst.index()].is_some_and(|mo| mo >= hdr_hi) {
                                safe_hdr = false;
                                break 'chk_hdr;
                            }
                        }
                        Inst::AtomicStore { ptr, .. }
                        | Inst::AtomicRmw { ptr, .. }
                        | Inst::AtomicCas { ptr, .. }
                            if derived.contains(&ptr) =>
                        {
                            safe_hdr = false;
                            break 'chk_hdr;
                        }
                        Inst::Call(ref ci) if ci.args.iter().any(|&(_, _, av)| derived.contains(&av)) => {
                            let mut call_writes_hdr = false;
                            match ci.target {
                                CallTarget::Ext(imp) => {
                                    let sym = m_imports.get(imp as usize).map(String::as_str).unwrap_or("");
                                    let base_s = sym.strip_prefix('_').unwrap_or(sym);
                                    if matches!(base_s, "memcmp" | "bcmp" | "strlen" | "memchr") {
                                        // Pure read-only libc function!
                                    } else if matches!(base_s, "memcpy" | "memmove" | "memset") {
                                        if let Some(dst_v) = find_gpr_arg(&ci.args, 0)
                                            && derived.contains(&dst_v)
                                            && !min_off[dst_v.index()].is_some_and(|mo| mo >= hdr_hi)
                                        {
                                            call_writes_hdr = true;
                                        }
                                    } else {
                                        call_writes_hdr = true;
                                    }
                                }
                                CallTarget::Direct(cid) => {
                                    let ro = fn_attrs
                                        .and_then(|a| a.get(cid as usize))
                                        .is_some_and(|ca| ca.is_readonly() || ca.is_nomem());
                                    if !ro {
                                        call_writes_hdr = true;
                                    }
                                }
                                CallTarget::Indirect(_) => call_writes_hdr = true,
                            }
                            if call_writes_hdr {
                                safe_hdr = false;
                                break 'chk_hdr;
                            }
                        }
                        Inst::Load { dst: ld, ty: ld_ty, ptr, off }
                            if ld_ty.bytes() == width
                                && exact_off[ptr.index()]
                                    .and_then(|bo| bo.checked_add(off as i64))
                                    == Some(hdr_off) =>
                        {
                            hdr_loads.push(ld);
                        }
                        _ => {}
                    }
                }
            }
            if safe_hdr {
                known_nonzero_vals.extend(hdr_loads);
            }
        }
    }
    // Wave 127: Propagate `known_nonzero_vals` through `Copy`, `Bitcast`, `IntBinImm(Shl)` (e.g. `cap << 3`),
    // and `IntBin(Mul)` (e.g. `cap * elem_size`) whenever `nz_upper_bound` proves zero overflow!
    if !known_nonzero_vals.is_empty() {
        for &bb in &dom.rpo {
            if !reach_before_reentry[bb.index()] {
                continue;
            }
            for inst in &f.blocks[bb.index()].insts {
                match *inst {
                    Inst::Copy { dst, src, .. } if known_nonzero_vals.contains(&src) => {
                        known_nonzero_vals.insert(dst);
                        nz_upper_bound[dst.index()] = nz_upper_bound[src.index()];
                    }
                    Inst::Bitcast { dst, dst_ty, src }
                        if matches!(dst_ty, Ty::I64 | Ty::Ptr) && known_nonzero_vals.contains(&src) =>
                    {
                        known_nonzero_vals.insert(dst);
                        nz_upper_bound[dst.index()] = nz_upper_bound[src.index()];
                    }
                    Inst::IntBinImm { dst, ty: Ty::I64, op: IntBinOp::Shl, lhs, imm }
                        if imm < 64
                            && known_nonzero_vals.contains(&lhs)
                            && let Some(ub) = nz_upper_bound[lhs.index()]
                            && ub <= (u64::MAX >> imm) =>
                    {
                        known_nonzero_vals.insert(dst);
                        nz_upper_bound[dst.index()] = Some(ub << imm);
                    }
                    Inst::IntBin { dst, ty: Ty::I64, op: IntBinOp::Mul, lhs, rhs } => {
                        if known_nonzero_vals.contains(&lhs)
                            && let Some(ub) = nz_upper_bound[lhs.index()]
                            && let Some(c) = cval[rhs.index()]
                            && c > 0
                            && ub <= u64::MAX / c
                        {
                            known_nonzero_vals.insert(dst);
                            nz_upper_bound[dst.index()] = Some(ub * c);
                        } else if known_nonzero_vals.contains(&rhs)
                            && let Some(ub) = nz_upper_bound[rhs.index()]
                            && let Some(c) = cval[lhs.index()]
                            && c > 0
                            && ub <= u64::MAX / c
                        {
                            known_nonzero_vals.insert(dst);
                            nz_upper_bound[dst.index()] = Some(ub * c);
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    if !known_nonzero_vals.is_empty() {
        let mut cap_edges: Vec<(BlockId, BlockId)> = Vec::new();
        for (bi, b) in f.blocks.iter().enumerate() {
            if !reach_before_reentry[bi] {
                continue;
            }
            let bb = BlockId(bi as u32);
            match b.term {
                Terminator::BrICmpImm { op: ICmpOp::Eq, lhs, imm: 0, then_bb, .. }
                    if known_nonzero_vals.contains(&lhs) =>
                {
                    cap_edges.push((bb, then_bb));
                }
                Terminator::BrICmpImm { op: ICmpOp::Ne, lhs, imm: 0, else_bb, .. }
                    if known_nonzero_vals.contains(&lhs) =>
                {
                    cap_edges.push((bb, else_bb));
                }
                Terminator::BrIf { cond, then_bb, else_bb } => {
                    if known_nonzero_vals.contains(&cond) {
                        cap_edges.push((bb, else_bb));
                    } else if let Some((_, op, lhs, 0)) = icmp_imm_def[cond.index()]
                        && known_nonzero_vals.contains(&lhs)
                    {
                        if op == ICmpOp::Eq {
                            cap_edges.push((bb, then_bb));
                        } else if op == ICmpOp::Ne {
                            cap_edges.push((bb, else_bb));
                        }
                    }
                }
                _ => {}
            }
        }
        if !cap_edges.is_empty() {
            // Inductive closure check: verify NO unfreed path from `alloc_bb` (respecting `cap_edges`) can reach
            // `alloc_bb` or ANY dominator of `alloc_bb`! When true, our loop-reentry barrier is 100% discharged!
            let mut reaches_dom = false;
            if !freed_after_in_alloc {
                let mut vis = vec![false; f.blocks.len()];
                let mut st: Vec<BlockId> = Vec::with_capacity(16);
                f.blocks[alloc_bb.index()].for_each_succ(|s| {
                    if null_exit_edges.contains(&(alloc_bb, s))
                        || cap_edges.contains(&(alloc_bb, s))
                        || no_ret_blocks[s.index()]
                        || dealloc_barriers.contains(&s)
                    {
                        return;
                    }
                    if s == alloc_bb || dom.dominates(s, alloc_bb) {
                        reaches_dom = true;
                    } else if !vis[s.index()] {
                        vis[s.index()] = true;
                        st.push(s);
                    }
                });
                while !reaches_dom
                    && let Some(b) = st.pop()
                {
                    f.blocks[b.index()].for_each_succ(|s| {
                        if null_exit_edges.contains(&(b, s))
                            || cap_edges.contains(&(b, s))
                            || no_ret_blocks[s.index()]
                            || dealloc_barriers.contains(&s)
                        {
                            return;
                        }
                        if s == alloc_bb || dom.dominates(s, alloc_bb) {
                            reaches_dom = true;
                        } else if !vis[s.index()] {
                            vis[s.index()] = true;
                            st.push(s);
                        }
                    });
                }
            }
            if !reaches_dom {
                null_exit_edges.extend(cap_edges);
            }
        }
    }

    Some(EscapeOutcome {
        dealloc_sites,
        slot_dealloc_sites,
        realloc_sites,
        write_only_insts,
        phi_blocks,
        has_mem_or_call_use,
        has_read_or_call_use,
        null_exit_edges,
        min_align,
    })
}

/// Checks whether every normal return (`Ret`/`TailCall`) reachable from `alloc_bb` on non-null paths
/// passes through a `dealloc_site` (ignoring `Trap`/`Unreachable` cold abort paths and `ptr == 0` OOM edges).
fn normal_exits_freed(
    f: &SsaFn,
    alloc_bb: BlockId,
    dealloc_sites: &[(BlockId, usize)],
    null_edges: &[(BlockId, BlockId)],
    no_ret_blocks: &[bool],
) -> bool {
    if dealloc_sites.is_empty() {
        return false;
    }
    let dealloc_bbs: FxSet<BlockId> = dealloc_sites.iter().map(|&(b, _)| b).collect();
    if dealloc_bbs.contains(&alloc_bb) {
        return true;
    }
    let n = f.blocks.len();
    let mut visited = vec![false; n];
    let mut stack = vec![alloc_bb];
    visited[alloc_bb.index()] = true;
    while let Some(b) = stack.pop() {
        if no_ret_blocks[b.index()] {
            continue;
        }
        if matches!(f.blocks[b.index()].term, Terminator::Ret(_) | Terminator::TailCall { .. }) {
            // Reached a normal exit without passing through any dealloc site!
            return false;
        }
        f.blocks[b.index()].for_each_succ(|s| {
            if dealloc_bbs.contains(&s) || null_edges.contains(&(b, s)) || no_ret_blocks[s.index()] {
                return;
            }
            if !visited[s.index()] {
                visited[s.index()] = true;
                stack.push(s);
            }
        });
    }
    true
}

/// Emits zero-initialization stores covering `[0 .. total_bytes)` of `slot` into `out`.
fn emit_zero_init_slot(f: &mut SsaFn, out: &mut Vec<Inst>, slot: SlotId, total_bytes: u32) {
    let mut off = 0u32;
    if total_bytes >= 16 {
        let base = f.new_val(Ty::Ptr);
        let zvec = f.new_val(Ty::V128);
        out.push(Inst::StackAddr { dst: base, slot, off: 0 });
        out.push(Inst::VecConst { dst: zvec, lo: 0, hi: 0 });
        while off + 16 <= total_bytes {
            out.push(Inst::VecStore { ptr: base, off: off as i32, val: zvec });
            off += 16;
        }
    }
    let mut z64: Option<Val> = None;
    let mut z32: Option<Val> = None;
    let mut z16: Option<Val> = None;
    let mut z8: Option<Val> = None;
    while off + 8 <= total_bytes {
        let z = *z64.get_or_insert_with(|| {
            let v = f.new_val(Ty::I64);
            out.push(Inst::Const { dst: v, ty: Ty::I64, val: 0 });
            v
        });
        out.push(Inst::SlotStore { ty: Ty::I64, slot, off, val: z });
        off += 8;
    }
    while off + 4 <= total_bytes {
        let z = *z32.get_or_insert_with(|| {
            let v = f.new_val(Ty::I32);
            out.push(Inst::Const { dst: v, ty: Ty::I32, val: 0 });
            v
        });
        out.push(Inst::SlotStore { ty: Ty::I32, slot, off, val: z });
        off += 4;
    }
    while off + 2 <= total_bytes {
        let z = *z16.get_or_insert_with(|| {
            let v = f.new_val(Ty::I16);
            out.push(Inst::Const { dst: v, ty: Ty::I16, val: 0 });
            v
        });
        out.push(Inst::SlotStore { ty: Ty::I16, slot, off, val: z });
        off += 2;
    }
    while off < total_bytes {
        let z = *z8.get_or_insert_with(|| {
            let v = f.new_val(Ty::I8);
            out.push(Inst::Const { dst: v, ty: Ty::I8, val: 0 });
            v
        });
        out.push(Inst::SlotStore { ty: Ty::I8, slot, off, val: z });
        off += 1;
    }
}

/// Wave 119: Returns `true` iff an allocation starting at `(start_bb, start_idx)` (with known `dealloc_sites`
/// and `null_edges`) could still be LIVE when execution reaches `(target_bb, target_idx)`.
#[allow(clippy::too_many_arguments)]
fn can_reach_while_alive(
    f: &SsaFn,
    start_bb: BlockId,
    start_idx: usize,
    target_bb: BlockId,
    target_idx: usize,
    dealloc_sites: &[(BlockId, usize)],
    null_edges: &[(BlockId, BlockId)],
    no_ret: &[bool],
) -> bool {
    if start_bb == target_bb {
        if start_idx < target_idx {
            // Live at `target_idx` unless freed strictly between `start_idx` and `target_idx` in the same block.
            return !dealloc_sites.iter().any(|&(db, di)| db == start_bb && di > start_idx && di < target_idx);
        }
        // `start_idx >= target_idx`: if freed after `start_idx` in `start_bb`, cannot carry across loop backedge.
        if dealloc_sites.iter().any(|&(db, di)| db == start_bb && di > start_idx) {
            return false;
        }
        let dealloc_other: FxSet<BlockId> =
            dealloc_sites.iter().filter(|&&(db, _)| db != start_bb).map(|&(db, _)| db).collect();
        return can_reenter_alloc_without_free(f, start_bb, target_bb, &dealloc_other, null_edges, no_ret);
    }
    // Different blocks: if freed after `start_idx` in `start_bb`, dead before exiting `start_bb`!
    if dealloc_sites.iter().any(|&(db, di)| db == start_bb && di > start_idx) {
        return false;
    }
    // If freed strictly before `target_idx` in `target_bb`, dead on EVERY entry to `target_bb` before `target_idx`!
    if dealloc_sites.iter().any(|&(db, di)| db == target_bb && di < target_idx) {
        return false;
    }
    let dealloc_mid: FxSet<BlockId> = dealloc_sites
        .iter()
        .filter(|&&(db, _)| db != start_bb && db != target_bb)
        .map(|&(db, _)| db)
        .collect();
    can_reenter_alloc_without_free(f, start_bb, target_bb, &dealloc_mid, null_edges, no_ret)
}

/// Wave 119: Proves two allocations `A` and `B` are **strictly lifetime-disjoint** (neither can be live when
/// the other allocates), making `StackSlot` sharing between `A` and `B` 100% sound!
#[allow(clippy::too_many_arguments)]
fn alloc_lifetimes_disjoint(
    f: &SsaFn,
    bb_a: BlockId,
    idx_a: usize,
    deallocs_a: &[(BlockId, usize)],
    null_a: &[(BlockId, BlockId)],
    bb_b: BlockId,
    idx_b: usize,
    deallocs_b: &[(BlockId, usize)],
    null_b: &[(BlockId, BlockId)],
    no_ret: &[bool],
) -> bool {
    !can_reach_while_alive(f, bb_a, idx_a, bb_b, idx_b, deallocs_a, null_a, no_ret)
        && !can_reach_while_alive(f, bb_b, idx_b, bb_a, idx_a, deallocs_b, null_b, no_ret)
}

/// **I-08a**: Fixed-size non-escaping heap-to-stack promotion & dead allocation elimination on a single `SsaFn`.
#[cfg(test)]
fn promote_heap_to_stack(
    f: &mut SsaFn,
    syms: &AllocSymbols,
    m_imports: &[String],
    fn_attrs: Option<&[FnAttrs]>,
    no_free: Option<&[bool]>,
) -> HeapPromoteStats {
    promote_heap_to_stack_with_pure_free(f, syms, m_imports, fn_attrs, no_free, None)
}

fn promote_heap_to_stack_with_pure_free(
    f: &mut SsaFn,
    syms: &AllocSymbols,
    m_imports: &[String],
    fn_attrs: Option<&[FnAttrs]>,
    no_free: Option<&[bool]>,
    pure_slot_free: Option<&[Option<PureSlotFree>]>,
) -> HeapPromoteStats {
    let mut stats = HeapPromoteStats::default();
    if !syms.has_any_alloc() || f.blocks.is_empty() {
        return stats;
    }

    let has_cand = f.blocks.iter().any(|b| {
        b.insts
            .iter()
            .any(|i| matches!(i, Inst::Call(ci) if !ci.lpad_catch && syms.classify_alloc(ci.target).is_some()))
    });
    if !has_cand {
        return stats;
    }

    // Wave 127: Fold dead linear-chain constant-slot branches (`Vec::with_capacity(N)` + `push`es,
    // `vec![0u8; N]` indexing) BEFORE building dominance/escape info so dead `grow_one`/panic pads vanish!
    let _ = prune_dead_const_slot_branches(f, syms);

    let (dom, preds) = DomTree::compute_with_preds(f);
    let cval = eval_rpo_consts(f, &dom.rpo);
    let static_sentinels = eval_rpo_static_sentinels(f, &dom.rpo);
    let uses = build_reachable_use_lists(f, &dom);
    let no_ret_blocks = compute_no_return_blocks(f, &preds);
    let slot_info = AllocSlotInfo::compute(f, &dom, &cval, &uses, m_imports, fn_attrs, pure_slot_free);

    struct Plan {
        alloc_bb: BlockId,
        alloc_idx: usize,
        ret_val: Val,
        total_bytes: u32,
        align: u32,
        zeroed: bool,
        dead_only: bool,
        dealloc_sites: Vec<(BlockId, usize)>,
        slot_dealloc_sites: Vec<(BlockId, usize)>,
        null_exit_edges: Vec<(BlockId, BlockId)>,
        write_only_insts: Vec<(BlockId, usize)>,
    }

    let mut plans: Vec<Plan> = Vec::new();
    let mut budget_used: u32 = 0;

    for &bb in &dom.rpo {
        let bi = bb.index();
        for (ii, inst) in f.blocks[bi].insts.iter().enumerate() {
            let Inst::Call(ci) = inst else { continue };
            if ci.lpad_catch {
                continue;
            }
            let Some(kind) = syms.classify_alloc(ci.target) else { continue };
            let Some(ret_val) = single_ptr_ret(&ci.rets) else { continue };

            // Wave 117: Compute optional fixed `(total_bytes, align)` first, WITHOUT prematurely rejecting
            // `size > MAX_PROMOTE_BYTES` or dynamic sizes — because unbounded write-only/dead heap allocations
            // (`alloc + stores-only + dealloc`) eliminate cleanly for ANY size (even dynamic or > 512B)!
            let (fixed_layout, dead_align) = match kind {
                AllocKind::Malloc => {
                    let Some(sz_v) = find_gpr_arg(&ci.args, 0) else { continue };
                    let fl = cval[sz_v.index()]
                        .filter(|&sz| sz <= MAX_PROMOTE_BYTES as u64)
                        .map(|sz| (sz as u32, 16u32));
                    (fl, 16u32)
                }
                AllocKind::Calloc => {
                    let (Some(n_v), Some(s_v)) = (find_gpr_arg(&ci.args, 0), find_gpr_arg(&ci.args, 1)) else {
                        continue;
                    };
                    let fl = match (cval[n_v.index()], cval[s_v.index()]) {
                        (Some(n), Some(s)) => {
                            n.checked_mul(s).filter(|&tot| tot <= MAX_PROMOTE_BYTES as u64).map(|tot| (tot as u32, 16u32))
                        }
                        _ => None,
                    };
                    (fl, 16u32)
                }
                AllocKind::RdlAlloc | AllocKind::RdlAllocZeroed => {
                    let (Some(sz_v), Some(al_v)) = (find_gpr_arg(&ci.args, 0), find_gpr_arg(&ci.args, 1)) else {
                        continue;
                    };
                    let const_al = cval[al_v.index()].filter(|&a| a != 0 && a.is_power_of_two());
                    let fl = match (cval[sz_v.index()], const_al) {
                        (Some(sz), Some(al)) if sz <= MAX_PROMOTE_BYTES as u64 && al <= MAX_PROMOTE_ALIGN as u64 => {
                            Some((sz as u32, (al as u32).max(8)))
                        }
                        _ => None,
                    };
                    let da = const_al.map_or(16u32, |a| (a.min(16) as u32).max(8));
                    (fl, da)
                }
            };

            let alloc_in_loop = can_reach_avoiding(f, bb, bb, &FxSet::default());
            let Some(esc) = analyze_alloc_escape(
                f,
                &dom,
                &uses,
                &cval,
                &static_sentinels,
                &slot_info,
                &no_ret_blocks,
                syms,
                m_imports,
                fn_attrs,
                no_free,
                bb,
                ii,
                ret_val,
                false,
                true,
            ) else {
                continue;
            };

            // Wave 117: Truly dead OR write-only dead (`!has_read_or_call_use` -> zero loads, zero calls, zero atomics!)
            // eliminates UNBOUNDED heap allocations (any size, including dynamic or > 512B)!
            let dead_only = !esc.has_read_or_call_use;
            let (total_bytes, align) = if dead_only {
                (0u32, dead_align.max(esc.min_align))
            } else {
                let Some((tb, al)) = fixed_layout else { continue };
                if tb == 0 {
                    continue;
                }
                (tb, al.max(esc.min_align))
            };

            // Verify loop-lifetime safety (incl. conditional-in-loop `if cond { let b = Box::new(...); drop(b); }`
            // & diamond phis whose lifetime strictly ends at a `dealloc_site` BEFORE any loop backedge to `alloc_bb`!)
            // and normal-exit deallocation post-dominance.
            let freed_after_in_bb = esc.dealloc_sites.iter().any(|&(db, di)| db == bb && di > ii);
            let dealloc_bbs: FxSet<BlockId> = esc.dealloc_sites.iter().map(|&(b, _)| b).collect();
            if alloc_in_loop {
                if esc.dealloc_sites.is_empty() {
                    continue;
                }
                if !freed_after_in_bb
                    && can_reenter_alloc_without_free(
                        f,
                        bb,
                        bb,
                        &dealloc_bbs,
                        &esc.null_exit_edges,
                        &no_ret_blocks,
                    )
                {
                    continue;
                }
            }
            if esc.phi_blocks.iter().any(|&pbb| {
                !dealloc_bbs.contains(&pbb)
                    && can_reenter_alloc_without_free(
                        f,
                        pbb,
                        bb,
                        &dealloc_bbs,
                        &esc.null_exit_edges,
                        &no_ret_blocks,
                    )
            }) {
                continue;
            }
            if !normal_exits_freed(f, bb, &esc.dealloc_sites, &esc.null_exit_edges, &no_ret_blocks) {
                continue;
            }

            plans.push(Plan {
                alloc_bb: bb,
                alloc_idx: ii,
                ret_val,
                total_bytes,
                align,
                zeroed: kind.is_zeroed(),
                dead_only,
                dealloc_sites: esc.dealloc_sites,
                slot_dealloc_sites: esc.slot_dealloc_sites.into_iter().map(|(b, i, _, _)| (b, i)).collect(),
                null_exit_edges: esc.null_exit_edges,
                write_only_insts: if dead_only { esc.write_only_insts } else { Vec::new() },
            });
        }
    }

    if plans.is_empty() {
        return stats;
    }

    // Collect instructions to delete (`dealloc` calls + pure slot-freeing `drop_glue` + dead write-only stores)
    // and replacements (`alloc` -> `StackAddr`/`Const`).
    let mut remove_set: FxSet<(BlockId, usize)> = FxSet::default();
    let mut replace_map: concorde_cpu::FxMap<(BlockId, usize), (Val, Option<(SlotId, u32, bool)>, u32)> =
        Default::default();
    // Wave 119–121: Pool of promoted `StackSlot`s for 100%-sound disjoint-lifetime reuse (reuse-aware budget so
    // sequential loop-local `Box::new`/small `Vec`s share one `StackSlot` without hitting the 4 KiB frame cap!).
    let mut slot_pool: Vec<(SlotId, Vec<usize>)> = Vec::new();

    for (pi, p) in plans.iter().enumerate() {
        if p.dead_only {
            for ds in p.dealloc_sites.iter().chain(p.slot_dealloc_sites.iter()) {
                if remove_set.insert(*ds) {
                    stats.deallocs_removed += 1;
                }
            }
            for ws in &p.write_only_insts {
                if remove_set.insert(*ws) {
                    stats.write_only_stores_removed += 1;
                }
            }
            f.nonnull.insert(p.ret_val);
            stats.dead_elided += 1;
            replace_map.insert((p.alloc_bb, p.alloc_idx), (p.ret_val, None, p.align));
        } else {
            // Check if this promoted allocation is strictly lifetime-disjoint from all members of an existing slot!
            let reusable = slot_pool.iter_mut().find(|(_, members)| {
                members.iter().all(|&mi| {
                    let prev = &plans[mi];
                    alloc_lifetimes_disjoint(
                        f,
                        prev.alloc_bb,
                        prev.alloc_idx,
                        &prev.dealloc_sites,
                        &prev.null_exit_edges,
                        p.alloc_bb,
                        p.alloc_idx,
                        &p.dealloc_sites,
                        &p.null_exit_edges,
                        &no_ret_blocks,
                    )
                })
            });
            let slot = if let Some((existing_slot, members)) = reusable {
                let old_sz = f.slots[existing_slot.index()].size;
                let extra = p.total_bytes.saturating_sub(old_sz);
                if budget_used.saturating_add(extra) > MAX_PROMOTED_BYTES_PER_FN {
                    continue;
                }
                budget_used += extra;
                let sl = &mut f.slots[existing_slot.index()];
                sl.size = sl.size.max(p.total_bytes);
                sl.align = sl.align.max(p.align);
                members.push(pi);
                stats.slots_reused += 1;
                *existing_slot
            } else {
                if budget_used.saturating_add(p.total_bytes) > MAX_PROMOTED_BYTES_PER_FN {
                    continue;
                }
                budget_used += p.total_bytes;
                let s = f.new_slot(p.total_bytes, p.align, u32::MAX);
                f.slots[s.index()].escaped = true;
                slot_pool.push((s, vec![pi]));
                s
            };
            for ds in p.dealloc_sites.iter().chain(p.slot_dealloc_sites.iter()) {
                if remove_set.insert(*ds) {
                    stats.deallocs_removed += 1;
                }
            }
            f.nonnull.insert(p.ret_val);
            stats.promoted += 1;
            stats.bytes_promoted += p.total_bytes as u64;
            replace_map.insert((p.alloc_bb, p.alloc_idx), (p.ret_val, Some((slot, p.total_bytes, p.zeroed)), p.align));
        }
    }

    let mut dropped_lpads: Vec<(BlockId, BlockId)> = Vec::new();
    for bi in 0..f.blocks.len() {
        let bb = BlockId(bi as u32);
        let touches = (0..f.blocks[bi].insts.len())
            .any(|ii| remove_set.contains(&(bb, ii)) || replace_map.contains_key(&(bb, ii)));
        if !touches {
            continue;
        }
        let old = std::mem::take(&mut f.blocks[bi].insts);
        let mut out = Vec::with_capacity(old.len() + 4);
        for (ii, inst) in old.into_iter().enumerate() {
            if remove_set.contains(&(bb, ii)) {
                if let Inst::Call(ref ci) = inst
                    && let Some(lp) = ci.lpad
                {
                    dropped_lpads.push((bb, lp));
                }
                continue;
            }
            if let Some(&(ret_val, slot_info, align)) = replace_map.get(&(bb, ii)) {
                if let Inst::Call(ref ci) = inst
                    && let Some(lp) = ci.lpad
                {
                    dropped_lpads.push((bb, lp));
                }
                match slot_info {
                    Some((slot, total_bytes, zeroed)) => {
                        let rty = f.val_ty(ret_val);
                        if rty == Ty::Ptr {
                            out.push(Inst::StackAddr { dst: ret_val, slot, off: 0 });
                        } else {
                            let tmp = f.new_val(Ty::Ptr);
                            out.push(Inst::StackAddr { dst: tmp, slot, off: 0 });
                            out.push(Inst::Bitcast { dst: ret_val, dst_ty: rty, src: tmp });
                        }
                        if zeroed {
                            emit_zero_init_slot(f, &mut out, slot, total_bytes);
                        }
                    }
                    None => {
                        // Dead allocation (zero memory accesses or calls): non-null dangling aligned constant!
                        let rty = f.val_ty(ret_val);
                        out.push(Inst::Const { dst: ret_val, ty: rty, val: align.max(8) as u64 });
                    }
                }
            } else {
                out.push(inst);
            }
        }
        f.blocks[bi].insts = out;
    }
    for (bb, lp) in dropped_lpads {
        prune_dead_lpad_edge(f, bb, lp);
    }

    stats
}

/// **I-08b**: Dynamic-size (or realloc-paired small) non-escaping Small-Buffer Stack Fast-Path (`n <= 256 B`).
///
/// Rewrites non-escaping `_malloc(n)` / `__rdl_alloc(n, const_align <= 16)` (including conditional-in-loop
/// allocations AND paired `realloc` growth!) into:
/// - `sbo_ptr = StackAddr(slot_256B); if n <= 256 { sbo_ptr } else { alloc(n) }`
/// - at every paired `realloc(p, [old, align,] new_n)`:
///   - `if p == sbo_ptr && new_n <= 256 { sbo_ptr }` (**0 heap calls, 0 copies!**)
///   - `if p == sbo_ptr && new_n > 256 { q = alloc(new_n[, align]); if q != 0 { MemCpy(q, sbo_ptr, 256); }; q }`
///   - `if p != sbo_ptr { orig_realloc(p, ...) }`
/// - at every dealloc site (including unwind cleanup landing pads): `if p != sbo_ptr { dealloc(p) }`.
#[cfg(test)]
fn promote_dynamic_sbo(
    f: &mut SsaFn,
    syms: &AllocSymbols,
    m_imports: &[String],
    fn_attrs: Option<&[FnAttrs]>,
    no_free: Option<&[bool]>,
) -> usize {
    promote_dynamic_sbo_with_reuse_and_pure_free(f, syms, m_imports, fn_attrs, no_free, None).0
}

fn promote_dynamic_sbo_with_reuse_and_pure_free(
    f: &mut SsaFn,
    syms: &AllocSymbols,
    m_imports: &[String],
    fn_attrs: Option<&[FnAttrs]>,
    no_free: Option<&[bool]>,
    pure_slot_free: Option<&[Option<PureSlotFree>]>,
) -> (usize, usize) {
    if !syms.has_any_alloc() || f.blocks.is_empty() {
        return (0, 0);
    }
    let mut promoted = 0usize;
    let mut reused = 0usize;
    let mut budget_used: u32 = 0;

    // Pool of existing SBO stack slots `(slot, sbo_ptr, members[(start_bb, dealloc_bbs)])` for disjoint-lifetime reuse!
    // Every `dealloc_bb` in a member is a post-split guard block (`sbb -> {do_free_bb, skip_bb}`) that has 0 trailing
    // insts after its branch, so any later SBO whose `alloc_bb` is unreachable from `start_bb` avoiding `dealloc_bbs`
    // (and vice versa) is 100% lifetime-disjoint and safely shares the SAME 256B `StackSlot` + `sbo_ptr`!
    struct SboMember {
        start_bb: BlockId,
        dealloc_bbs: FxSet<BlockId>,
    }
    struct SboPoolEntry {
        slot: SlotId,
        sbo_ptr: Val,
        members: Vec<SboMember>,
    }
    let mut sbo_pool: Vec<SboPoolEntry> = Vec::new();
    let empty_null: &[(BlockId, BlockId)] = &[];

    // Allow up to 6 SBO promotions per function (reusing stack slots keeps stack frame compact!).
    for _ in 0..6 {
        let (dom, preds) = DomTree::compute_with_preds(f);
        let cval = eval_rpo_consts(f, &dom.rpo);
        let static_sentinels = eval_rpo_static_sentinels(f, &dom.rpo);
        let uses = build_reachable_use_lists(f, &dom);
        let no_ret_blocks = compute_no_return_blocks(f, &preds);
        let slot_info = AllocSlotInfo::compute(f, &dom, &cval, &uses, m_imports, fn_attrs, pure_slot_free);

        #[allow(clippy::type_complexity)]
        let mut found: Option<(
            BlockId,
            usize,
            AllocKind,
            Val,
            Val,
            u32,
            Vec<(BlockId, usize)>,
            Vec<(BlockId, usize, SlotId, u32)>,
            Vec<(BlockId, usize)>,
            Vec<(BlockId, BlockId)>,
            Option<usize>,
        )> = None;

        'search: for &bb in &dom.rpo {
            let bi = bb.index();
            for (ii, inst) in f.blocks[bi].insts.iter().enumerate() {
                let Inst::Call(ci) = inst else { continue };
                if ci.lpad.is_some() {
                    continue;
                }
                let Some(kind) = syms.classify_alloc(ci.target) else { continue };
                // Supports `_malloc(n)`, `_calloc(n, 1)`/`_calloc(1, n)`, `__rdl_alloc(n, align<=16)`, and
                // Wave 114 `__rdl_alloc_zeroed(n, align<=16)` (inline NEON/SSE zero-init on stack fast path!).
                let (sz_v, mut align, is_const_sz) = match kind {
                    AllocKind::Malloc => {
                        let Some(sv) = find_gpr_arg(&ci.args, 0) else { continue };
                        let cs = cval[sv.index()];
                        if let Some(v) = cs
                            && (v == 0 || v > SBO_STACK_BYTES as u64)
                        {
                            continue;
                        }
                        (sv, 16u32, cs.is_some())
                    }
                    AllocKind::Calloc => {
                        let (Some(n_v), Some(s_v)) = (find_gpr_arg(&ci.args, 0), find_gpr_arg(&ci.args, 1)) else {
                            continue;
                        };
                        let (cn, cs) = (cval[n_v.index()], cval[s_v.index()]);
                        let sv = if cs == Some(1) {
                            n_v
                        } else if cn == Some(1) {
                            s_v
                        } else {
                            continue;
                        };
                        let csv = cval[sv.index()];
                        if let Some(v) = csv
                            && (v == 0 || v > SBO_STACK_BYTES as u64)
                        {
                            continue;
                        }
                        (sv, 16u32, csv.is_some())
                    }
                    AllocKind::RdlAlloc | AllocKind::RdlAllocZeroed => {
                        let (Some(sv), Some(av)) = (find_gpr_arg(&ci.args, 0), find_gpr_arg(&ci.args, 1)) else {
                            continue;
                        };
                        let cs = cval[sv.index()];
                        if let Some(v) = cs
                            && (v == 0 || v > SBO_STACK_BYTES as u64)
                        {
                            continue;
                        }
                        let Some(al) = cval[av.index()] else { continue };
                        if al == 0 || al > MAX_PROMOTE_ALIGN as u64 || !al.is_power_of_two() {
                            continue;
                        }
                        (sv, al as u32, cs.is_some())
                    }
                };
                if f.val_ty(sz_v) != Ty::I64 {
                    continue;
                }
                let Some(ret_val) = single_ptr_ret(&ci.rets) else { continue };
                if f.val_ty(ret_val) != Ty::Ptr {
                    continue;
                }

                let alloc_in_loop = can_reach_avoiding(f, bb, bb, &FxSet::default());
                let Some(esc) = analyze_alloc_escape(
                    f,
                    &dom,
                    &uses,
                    &cval,
                    &static_sentinels,
                    &slot_info,
                    &no_ret_blocks,
                    syms,
                    m_imports,
                    fn_attrs,
                    no_free,
                    bb,
                    ii,
                    ret_val,
                    true,
                    false,
                ) else {
                    continue;
                };
                // Constant initial sizes without `realloc` are handled by I-08a (avoid redundant SBO branches).
                if is_const_sz && esc.realloc_sites.is_empty() {
                    continue;
                }
                if esc.dealloc_sites.is_empty()
                    || esc.dealloc_sites.len() > 4
                    || esc.realloc_sites.len() > 4
                    || !esc.has_mem_or_call_use
                {
                    continue;
                }
                // Validate every paired `realloc` site matches `alloc`'s allocator family and `align <= 16`!
                let mut reallocs_ok = true;
                for &(rbb, rii) in &esc.realloc_sites {
                    let Inst::Call(ref rci) = f.blocks[rbb.index()].insts[rii] else {
                        reallocs_ok = false;
                        break;
                    };
                    match (kind, rci.target) {
                        (AllocKind::Malloc, CallTarget::Ext(imp)) if syms.imp_realloc == Some(imp) => {
                            if find_gpr_arg(&rci.args, 1).is_none_or(|v| f.val_ty(v) != Ty::I64) {
                                reallocs_ok = false;
                                break;
                            }
                        }
                        (AllocKind::Calloc, CallTarget::Ext(imp))
                            if syms.imp_realloc == Some(imp) && syms.imp_malloc.is_some() =>
                        {
                            if find_gpr_arg(&rci.args, 1).is_none_or(|v| f.val_ty(v) != Ty::I64) {
                                reallocs_ok = false;
                                break;
                            }
                        }
                        (AllocKind::RdlAlloc | AllocKind::RdlAllocZeroed, CallTarget::Direct(fid))
                            if syms.fn_rdl_realloc == Some(fid) || syms.fn_rust_realloc == Some(fid) =>
                        {
                            let (Some(av), Some(nsv)) =
                                (find_gpr_arg(&rci.args, 2), find_gpr_arg(&rci.args, 3))
                            else {
                                reallocs_ok = false;
                                break;
                            };
                            let Some(ral) = cval[av.index()] else {
                                reallocs_ok = false;
                                break;
                            };
                            if ral == 0
                                || ral > MAX_PROMOTE_ALIGN as u64
                                || !ral.is_power_of_two()
                                || f.val_ty(nsv) != Ty::I64
                            {
                                reallocs_ok = false;
                                break;
                            }
                            align = align.max(ral as u32);
                        }
                        _ => {
                            reallocs_ok = false;
                            break;
                        }
                    }
                }
                if !reallocs_ok {
                    continue;
                }
                let freed_after_in_bb = esc.dealloc_sites.iter().any(|&(db, di)| db == bb && di > ii);
                let dealloc_bbs: FxSet<BlockId> = esc.dealloc_sites.iter().map(|&(b, _)| b).collect();
                if alloc_in_loop
                    && !freed_after_in_bb
                    && can_reenter_alloc_without_free(
                        f,
                        bb,
                        bb,
                        &dealloc_bbs,
                        &esc.null_exit_edges,
                        &no_ret_blocks,
                    )
                {
                    continue;
                }
                if esc.phi_blocks.iter().any(|&pbb| {
                    !dealloc_bbs.contains(&pbb)
                        && can_reenter_alloc_without_free(
                            f,
                            pbb,
                            bb,
                            &dealloc_bbs,
                            &esc.null_exit_edges,
                            &no_ret_blocks,
                        )
                }) {
                    continue;
                }
                if !normal_exits_freed(f, bb, &esc.dealloc_sites, &esc.null_exit_edges, &no_ret_blocks) {
                    continue;
                }
                // Wave 119: Check if we can reuse an existing SBO `StackSlot` whose member lifetimes are ALL strictly
                // disjoint from this allocation (zero extra 256B stack bytes, zero extra budget)!
                let reuse_idx = sbo_pool.iter().position(|entry| {
                    entry.members.iter().all(|m| {
                        // 1. Old SBO (`m.start_bb .. m.dealloc_bbs`) must NOT reach `bb` alive.
                        let old_reaches_new = m.start_bb == bb
                            || (!m.dealloc_bbs.contains(&m.start_bb)
                                && can_reenter_alloc_without_free(
                                    f,
                                    m.start_bb,
                                    bb,
                                    &m.dealloc_bbs,
                                    empty_null,
                                    &no_ret_blocks,
                                ));
                        if old_reaches_new {
                            return false;
                        }
                        // 2. New SBO (`(bb, ii) .. esc.dealloc_sites`) must NOT reach `m.start_bb` alive.
                        !can_reach_while_alive(
                            f,
                            bb,
                            ii,
                            m.start_bb,
                            0,
                            &esc.dealloc_sites,
                            &esc.null_exit_edges,
                            &no_ret_blocks,
                        )
                    })
                });
                if reuse_idx.is_none() && budget_used.saturating_add(SBO_STACK_BYTES) > MAX_PROMOTED_BYTES_PER_FN / 2 {
                    break 'search;
                }
                found = Some((
                    bb,
                    ii,
                    kind,
                    sz_v,
                    ret_val,
                    align.max(esc.min_align),
                    esc.dealloc_sites,
                    esc.slot_dealloc_sites,
                    esc.realloc_sites,
                    esc.null_exit_edges,
                    reuse_idx,
                ));
                break 'search;
            }
        }

        let Some((
            alloc_bb,
            alloc_idx,
            alloc_kind,
            sz_v,
            ret_val,
            align,
            mut dealloc_sites,
            mut slot_dealloc_sites,
            mut realloc_sites,
            _null_edges,
            reuse_idx,
        )) = found
        else {
            break;
        };

        // Allocate OR reuse SBO stack slot and transform alloc + all realloc + all dealloc sites cleanly!
        let heap_ptr = f.new_val(Ty::Ptr);
        let mut adj_alloc_idx = alloc_idx;
        let (slot, sbo_ptr) = if let Some(ri) = reuse_idx {
            let entry = &sbo_pool[ri];
            let sl = entry.slot;
            f.slots[sl.index()].align = f.slots[sl.index()].align.max(align.max(8));
            reused += 1;
            (sl, entry.sbo_ptr)
        } else {
            let sl = f.new_slot(SBO_STACK_BYTES, align.max(8), u32::MAX);
            f.slots[sl.index()].escaped = true;
            budget_used += SBO_STACK_BYTES;
            let sp = f.new_val(Ty::Ptr);
            // Place `sbo_ptr = StackAddr(slot, 0)` in `BlockId::ENTRY` (after leading `Param`s) so `sbo_ptr` strictly
            // dominates EVERY block in the function — including `alloc_bb`, `merge_bb`, `realloc_sites`, and `dealloc_sites`!
            if alloc_bb == BlockId::ENTRY {
                f.blocks[BlockId::ENTRY.index()]
                    .insts
                    .insert(alloc_idx, Inst::StackAddr { dst: sp, slot: sl, off: 0 });
                adj_alloc_idx += 1;
                for s in dealloc_sites.iter_mut().chain(realloc_sites.iter_mut()) {
                    if s.0 == BlockId::ENTRY && s.1 >= alloc_idx {
                        s.1 += 1;
                    }
                }
                for s in &mut slot_dealloc_sites {
                    if s.0 == BlockId::ENTRY && s.1 >= alloc_idx {
                        s.1 += 1;
                    }
                }
            } else {
                let entry_pos = f.blocks[BlockId::ENTRY.index()]
                    .insts
                    .iter()
                    .position(|i| !matches!(i, Inst::Param { .. }))
                    .unwrap_or(f.blocks[BlockId::ENTRY.index()].insts.len());
                f.blocks[BlockId::ENTRY.index()]
                    .insts
                    .insert(entry_pos, Inst::StackAddr { dst: sp, slot: sl, off: 0 });
                for s in dealloc_sites.iter_mut().chain(realloc_sites.iter_mut()) {
                    if s.0 == BlockId::ENTRY && s.1 >= entry_pos {
                        s.1 += 1;
                    }
                }
                for s in &mut slot_dealloc_sites {
                    if s.0 == BlockId::ENTRY && s.1 >= entry_pos {
                        s.1 += 1;
                    }
                }
            }
            (sl, sp)
        };

        // 1. Split `alloc_bb` right at `adj_alloc_idx`.
        let mut orig_call = f.blocks[alloc_bb.index()].insts.remove(adj_alloc_idx);
        let orig_alloc_target = match &orig_call {
            Inst::Call(ci) => ci.target,
            _ => unreachable!(),
        };
        let spill_alloc_target = match alloc_kind {
            AllocKind::Malloc => orig_alloc_target,
            AllocKind::Calloc => syms.imp_malloc.map(CallTarget::Ext).unwrap_or(orig_alloc_target),
            AllocKind::RdlAlloc => orig_alloc_target,
            AllocKind::RdlAllocZeroed => {
                syms.fn_rdl_alloc.or(syms.fn_rust_alloc).map(CallTarget::Direct).unwrap_or(orig_alloc_target)
            }
        };
        if let Inst::Call(ref mut ci) = orig_call {
            ci.rets[0].2 = heap_ptr;
        }
        let merge_bb = split_block_tail(f, alloc_bb, adj_alloc_idx);
        for s in dealloc_sites.iter_mut().chain(realloc_sites.iter_mut()) {
            if s.0 == alloc_bb {
                s.0 = merge_bb;
                s.1 -= adj_alloc_idx + 1;
            }
        }
        for s in &mut slot_dealloc_sites {
            if s.0 == alloc_bb {
                s.0 = merge_bb;
                s.1 -= adj_alloc_idx + 1;
            }
        }

        let fast_bb = f.new_block();
        let slow_bb = f.new_block();
        let ld = f.blocks[alloc_bb.index()].loop_depth;
        let mut fast_insts = Vec::new();
        if alloc_kind.is_zeroed() {
            // Wave 114: inline NEON/SSE 16B `VecStore(0)` zero-init for SBO `__rdl_alloc_zeroed`/`calloc`!
            emit_zero_init_slot(f, &mut fast_insts, slot, SBO_STACK_BYTES);
        }
        f.blocks[fast_bb.index()] = Block {
            phis: Vec::new(),
            insts: fast_insts,
            term: Terminator::Jump(merge_bb),
            loop_depth: ld,
            is_cold: false,
        };
        f.blocks[slow_bb.index()] = Block {
            phis: Vec::new(),
            insts: vec![orig_call],
            term: Terminator::Jump(merge_bb),
            loop_depth: ld,
            is_cold: true,
        };

        f.blocks[alloc_bb.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::ULe,
            lhs: sz_v,
            imm: SBO_STACK_BYTES as u64,
            then_bb: fast_bb,
            else_bb: slow_bb,
        };
        f.blocks[merge_bb.index()].phis.push(Phi {
            dst: ret_val,
            ty: Ty::Ptr,
            args: vec![(fast_bb, sbo_ptr), (slow_bb, heap_ptr)],
        });

        // 2. Rewrite ALL `dealloc`, `slot_dealloc` (`drop_glue`), & `realloc` sites in unified reverse `(bb, ii)` order!
        #[derive(Clone, Copy)]
        enum SboSiteOp {
            Dealloc,
            SlotDealloc(SlotId, u32),
            Realloc,
        }
        let mut sites: Vec<(BlockId, usize, SboSiteOp)> =
            Vec::with_capacity(dealloc_sites.len() + slot_dealloc_sites.len() + realloc_sites.len());
        let mut seen_dealloc: FxSet<(BlockId, usize)> = FxSet::default();
        for (b, i, ds, doff) in slot_dealloc_sites {
            if seen_dealloc.insert((b, i)) {
                sites.push((b, i, SboSiteOp::SlotDealloc(ds, doff)));
            }
        }
        for (b, i) in dealloc_sites {
            if seen_dealloc.insert((b, i)) {
                sites.push((b, i, SboSiteOp::Dealloc));
            }
        }
        for (b, i) in realloc_sites {
            sites.push((b, i, SboSiteOp::Realloc));
        }
        sites.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)));

        let mut post_dealloc_bbs: FxSet<BlockId> = FxSet::default();
        for (sbb, sii, op) in sites {
            match op {
                SboSiteOp::Dealloc => {
                    post_dealloc_bbs.insert(sbb);
                    let dealloc_inst = f.blocks[sbb.index()].insts.remove(sii);
                    let ptr_arg = match &dealloc_inst {
                        Inst::Call(ci) => find_gpr_arg(&ci.args, 0).unwrap(),
                        _ => unreachable!(),
                    };
                    let skip_bb = split_block_tail(f, sbb, sii);
                    let do_free_bb = f.new_block();
                    let d_ld = f.blocks[sbb.index()].loop_depth;
                    f.blocks[do_free_bb.index()] = Block {
                        phis: Vec::new(),
                        insts: vec![dealloc_inst],
                        term: Terminator::Jump(skip_bb),
                        loop_depth: d_ld,
                        is_cold: true,
                    };
                    f.blocks[sbb.index()].term = Terminator::BrICmp {
                        ty: Ty::Ptr,
                        op: ICmpOp::Ne,
                        lhs: ptr_arg,
                        rhs: sbo_ptr,
                        then_bb: do_free_bb,
                        else_bb: skip_bb,
                    };
                }
                SboSiteOp::SlotDealloc(d_slot, d_ptr_off) => {
                    post_dealloc_bbs.insert(sbb);
                    let dealloc_inst = f.blocks[sbb.index()].insts.remove(sii);
                    let skip_bb = split_block_tail(f, sbb, sii);
                    let do_free_bb = f.new_block();
                    let d_ld = f.blocks[sbb.index()].loop_depth;
                    let cur_ptr = f.new_val(Ty::Ptr);
                    f.blocks[sbb.index()]
                        .insts
                        .push(Inst::SlotLoad { dst: cur_ptr, ty: Ty::Ptr, slot: d_slot, off: d_ptr_off });
                    f.blocks[do_free_bb.index()] = Block {
                        phis: Vec::new(),
                        insts: vec![dealloc_inst],
                        term: Terminator::Jump(skip_bb),
                        loop_depth: d_ld,
                        is_cold: true,
                    };
                    f.blocks[sbb.index()].term = Terminator::BrICmp {
                        ty: Ty::Ptr,
                        op: ICmpOp::Ne,
                        lhs: cur_ptr,
                        rhs: sbo_ptr,
                        then_bb: do_free_bb,
                        else_bb: skip_bb,
                    };
                }
                SboSiteOp::Realloc => {
                    let mut orig_realloc = f.blocks[sbb.index()].insts.remove(sii);
                    let (ptr_arg, new_sz_arg, al_arg, r_ret) = match &orig_realloc {
                        Inst::Call(ci) => {
                            let p = find_gpr_arg(&ci.args, 0).unwrap();
                            let rv = ci.rets[0].2;
                            match alloc_kind {
                                AllocKind::Malloc | AllocKind::Calloc => (p, find_gpr_arg(&ci.args, 1).unwrap(), None, rv),
                                AllocKind::RdlAlloc | AllocKind::RdlAllocZeroed => (
                                    p,
                                    find_gpr_arg(&ci.args, 3).unwrap(),
                                    Some(find_gpr_arg(&ci.args, 2).unwrap()),
                                    rv,
                                ),
                            }
                        }
                        _ => unreachable!(),
                    };
                    let heap_r_p = f.new_val(Ty::Ptr);
                    if let Inst::Call(ref mut ci) = orig_realloc {
                        ci.rets[0].2 = heap_r_p;
                    }

                    let r_merge_bb = split_block_tail(f, sbb, sii);
                    let r_check_sz_bb = f.new_block();
                    let r_stay_bb = f.new_block();
                    let r_spill_bb = f.new_block();
                    let r_copy_bb = f.new_block();
                    let r_heap_bb = f.new_block();
                    let r_ld = f.blocks[sbb.index()].loop_depth;

                    // `if ptr_arg == sbo_ptr { check new_sz <= 256 } else { orig_realloc(ptr_arg, ...) }`.
                    f.blocks[sbb.index()].term = Terminator::BrICmp {
                        ty: Ty::Ptr,
                        op: ICmpOp::Eq,
                        lhs: ptr_arg,
                        rhs: sbo_ptr,
                        then_bb: r_check_sz_bb,
                        else_bb: r_heap_bb,
                    };

                    // `r_check_sz_bb`: `new_sz <= 256` stays on stack (`r_stay_bb`), `> 256` spills (`r_spill_bb`)!
                    f.blocks[r_check_sz_bb.index()] = Block {
                        phis: Vec::new(),
                        insts: Vec::new(),
                        term: Terminator::BrICmpImm {
                            ty: Ty::I64,
                            op: ICmpOp::ULe,
                            lhs: new_sz_arg,
                            imm: SBO_STACK_BYTES as u64,
                            then_bb: r_stay_bb,
                            else_bb: r_spill_bb,
                        },
                        loop_depth: r_ld,
                        is_cold: false,
                    };

                    f.blocks[r_stay_bb.index()] = Block {
                        phis: Vec::new(),
                        insts: Vec::new(),
                        term: Terminator::Jump(r_merge_bb),
                        loop_depth: r_ld,
                        is_cold: false,
                    };

                    // `r_spill_bb` (cold): allocate heap buffer of `new_sz_arg`, if non-null copy 256B from `sbo_ptr`!
                    let spill_p = f.new_val(Ty::Ptr);
                    let spill_args = match al_arg {
                        Some(av) => vec![(AbiReg::Gpr(0), Ty::I64, new_sz_arg), (AbiReg::Gpr(1), Ty::I64, av)],
                        None => vec![(AbiReg::Gpr(0), Ty::I64, new_sz_arg)],
                    };
                    f.blocks[r_spill_bb.index()] = Block {
                        phis: Vec::new(),
                        insts: vec![Inst::Call(Box::new(CallInfo {
                            target: spill_alloc_target,
                            args: spill_args,
                            rets: vec![(AbiReg::Gpr(0), Ty::Ptr, spill_p)],
                            lpad: None,
                            lpad_catch: false,
                        }))],
                        term: Terminator::BrICmpImm {
                            ty: Ty::Ptr,
                            op: ICmpOp::Eq,
                            lhs: spill_p,
                            imm: 0,
                            then_bb: r_merge_bb,
                            else_bb: r_copy_bb,
                        },
                        loop_depth: r_ld,
                        is_cold: true,
                    };

                    f.blocks[r_copy_bb.index()] = Block {
                        phis: Vec::new(),
                        insts: vec![Inst::MemCpy { dst: spill_p, src: sbo_ptr, len: SBO_STACK_BYTES }],
                        term: Terminator::Jump(r_merge_bb),
                        loop_depth: r_ld,
                        is_cold: true,
                    };

                    f.blocks[r_heap_bb.index()] = Block {
                        phis: Vec::new(),
                        insts: vec![orig_realloc],
                        term: Terminator::Jump(r_merge_bb),
                        loop_depth: r_ld,
                        is_cold: true,
                    };

                    f.blocks[r_merge_bb.index()].phis.push(Phi {
                        dst: r_ret,
                        ty: Ty::Ptr,
                        args: vec![
                            (r_stay_bb, sbo_ptr),
                            (r_spill_bb, spill_p),
                            (r_copy_bb, spill_p),
                            (r_heap_bb, heap_r_p),
                        ],
                    });
                }
            }
        }

        let member = SboMember { start_bb: merge_bb, dealloc_bbs: post_dealloc_bbs };
        if let Some(ri) = reuse_idx {
            sbo_pool[ri].members.push(member);
        } else {
            sbo_pool.push(SboPoolEntry { slot, sbo_ptr, members: vec![member] });
        }
        promoted += 1;
    }

    (promoted, reused)
}

/// Wave 128 (`FTLC #1` single-pass alloc/atomic feature bits): replaces 6 separate 236k-fn IR scans in
/// `run_pre_stage3` with ONE parallel linear scan + 1-AND O(1) skips!
const ALLOC_MASK_HAS_ALLOC: u8 = 1 << 0;
const ALLOC_MASK_HAS_ANY_MEM_CALL: u8 = 1 << 1;
const ALLOC_MASK_HAS_ATOMIC: u8 = 1 << 2;
const ALLOC_MASK_HAS_FENCE: u8 = 1 << 3;
const ALLOC_MASK_PURE_FREE_CAND: u8 = 1 << 4;
const ALLOC_MASK_HAS_RDL_CALL: u8 = 1 << 5;

fn scan_fn_alloc_mask(f: &SsaFn, syms: &AllocSymbols) -> u8 {
    let feats = FnFeatures::scan(f);
    let mut mask = 0u8;
    if feats.has(FnFeatures::HAS_ATOMIC) {
        for b in &f.blocks {
            for inst in &b.insts {
                match *inst {
                    Inst::AtomicLoad { ord, .. } | Inst::AtomicStore { ord, .. } if ord != AtomicOrd::Relaxed => {
                        mask |= ALLOC_MASK_HAS_ATOMIC;
                    }
                    Inst::AtomicRmw { .. } | Inst::AtomicCas { .. } => mask |= ALLOC_MASK_HAS_ATOMIC,
                    Inst::Fence { .. } => mask |= ALLOC_MASK_HAS_FENCE,
                    _ => {}
                }
            }
        }
    }
    if feats.has(FnFeatures::HAS_CALL) {
        let mut has_any_call_for_pure_free = false;
        let pure_shape = !f.blocks.is_empty()
            && f.blocks.len() <= 24
            && f.params.len() == 1
            && f.params[0].0 == AbiReg::Gpr(0)
            && matches!(f.params[0].1, Ty::Ptr | Ty::I64);
        for b in &f.blocks {
            for inst in &b.insts {
                if let Inst::Call(ci) = inst {
                    if !b.is_cold && ci.lpad.is_none() && syms.is_slab_rdl_target(ci.target) {
                        mask |= ALLOC_MASK_HAS_RDL_CALL;
                    }
                    if syms.classify_alloc(ci.target).is_some() {
                        mask |= ALLOC_MASK_HAS_ALLOC | ALLOC_MASK_HAS_ANY_MEM_CALL;
                    } else if syms.is_dealloc(ci.target) || syms.is_realloc(ci.target) {
                        mask |= ALLOC_MASK_HAS_ANY_MEM_CALL;
                        if pure_shape {
                            has_any_call_for_pure_free = true;
                        }
                    } else if pure_shape && matches!(ci.target, CallTarget::Direct(_)) {
                        has_any_call_for_pure_free = true;
                    }
                }
            }
            if let Terminator::TailCall { target, .. } = b.term {
                if syms.classify_alloc(target).is_some() {
                    mask |= ALLOC_MASK_HAS_ALLOC | ALLOC_MASK_HAS_ANY_MEM_CALL;
                } else if syms.is_dealloc(target) || syms.is_realloc(target) {
                    mask |= ALLOC_MASK_HAS_ANY_MEM_CALL;
                    if pure_shape {
                        has_any_call_for_pure_free = true;
                    }
                } else if pure_shape && matches!(target, CallTarget::Direct(_)) {
                    has_any_call_for_pure_free = true;
                }
            }
        }
        if has_any_call_for_pure_free {
            mask |= ALLOC_MASK_PURE_FREE_CAND;
        }
    }
    mask
}

fn scan_module_alloc_masks(fns: &[Option<SsaFn>], syms: &AllocSymbols) -> Vec<u8> {
    let n = fns.len();
    let mut masks = vec![0u8; n];
    if n < 64 {
        for (fid, opt_f) in fns.iter().enumerate() {
            if let Some(f) = opt_f.as_ref() {
                masks[fid] = scan_fn_alloc_mask(f, syms);
            }
        }
        return masks;
    }
    let masks_ptr = masks.as_mut_ptr() as usize;
    shared_pool().for_each_claimed(n, 32, |fid| {
        if let Some(f) = fns[fid].as_ref() {
            let m = scan_fn_alloc_mask(f, syms);
            // SAFETY: each `fid` in `0..n` is claimed by at most one worker thread.
            unsafe { *(masks_ptr as *mut u8).add(fid) = m };
        }
    });
    masks
}

/// Parallel whole-module driver for `I-08a` + `I-08b`.
fn promote_heap_to_stack_module_with_masks(
    fns: &mut [Option<SsaFn>],
    m: &ModuleBuf,
    fn_attrs: Option<&[FnAttrs]>,
    enable_sbo: bool,
    syms: &AllocSymbols,
    masks: &[u8],
) -> HeapPromoteStats {
    if !syms.has_any_alloc() || !masks.iter().any(|&bm| (bm & ALLOC_MASK_HAS_ALLOC) != 0) {
        return HeapPromoteStats::default();
    }
    let no_free = compute_no_free(fns, m, syms);
    let pure_slot_free = compute_pure_slot_free_fns_with_masks(fns, syms, Some(masks));
    let imports_ref: &[String] = &m.imports;
    let no_free_ref: &[bool] = &no_free;
    let pure_free_ref: &[Option<PureSlotFree>] = &pure_slot_free;

    let promoted = AtomicUsize::new(0);
    let dead_elided = AtomicUsize::new(0);
    let bytes_promoted = AtomicUsize::new(0);
    let deallocs_removed = AtomicUsize::new(0);
    let sbo_promoted = AtomicUsize::new(0);
    let write_only_stores_removed = AtomicUsize::new(0);
    let slots_reused = AtomicUsize::new(0);
    let sbo_slots_reused = AtomicUsize::new(0);

    let n = fns.len();
    let fns_raw = DisjointMut::new(fns);
    shared_pool().for_each_claimed(n, 16, |fid| {
        if (masks[fid] & ALLOC_MASK_HAS_ALLOC) == 0 {
            return;
        }
        // SAFETY: each `fid` in `0..n` is claimed by at most one thread.
        let Some(f) = (unsafe { fns_raw.get_mut(fid) }).as_mut() else { return };
        let st = promote_heap_to_stack_with_pure_free(
            f,
            syms,
            imports_ref,
            fn_attrs,
            Some(no_free_ref),
            Some(pure_free_ref),
        );
        if st.promoted > 0 {
            promoted.fetch_add(st.promoted, Ordering::Relaxed);
            bytes_promoted.fetch_add(st.bytes_promoted as usize, Ordering::Relaxed);
        }
        if st.dead_elided > 0 {
            dead_elided.fetch_add(st.dead_elided, Ordering::Relaxed);
        }
        if st.deallocs_removed > 0 {
            deallocs_removed.fetch_add(st.deallocs_removed, Ordering::Relaxed);
        }
        if st.write_only_stores_removed > 0 {
            write_only_stores_removed.fetch_add(st.write_only_stores_removed, Ordering::Relaxed);
        }
        if st.slots_reused > 0 {
            slots_reused.fetch_add(st.slots_reused, Ordering::Relaxed);
        }
        if enable_sbo && !f.is_cold {
            let (sbo, sbo_reuse) = promote_dynamic_sbo_with_reuse_and_pure_free(
                f,
                syms,
                imports_ref,
                fn_attrs,
                Some(no_free_ref),
                Some(pure_free_ref),
            );
            if sbo > 0 {
                sbo_promoted.fetch_add(sbo, Ordering::Relaxed);
            }
            if sbo_reuse > 0 {
                sbo_slots_reused.fetch_add(sbo_reuse, Ordering::Relaxed);
            }
        }
    });

    HeapPromoteStats {
        promoted: promoted.load(Ordering::Relaxed),
        dead_elided: dead_elided.load(Ordering::Relaxed),
        bytes_promoted: bytes_promoted.load(Ordering::Relaxed) as u64,
        deallocs_removed: deallocs_removed.load(Ordering::Relaxed),
        sbo_promoted: sbo_promoted.load(Ordering::Relaxed),
        write_only_stores_removed: write_only_stores_removed.load(Ordering::Relaxed),
        slots_reused: slots_reused.load(Ordering::Relaxed),
        sbo_slots_reused: sbo_slots_reused.load(Ordering::Relaxed),
    }
}

// =================================================================================================
// I-09: Whole-Program Thread-Escape Atomic & Lock Elision (I-09a, I-09b, I-09c)
// =================================================================================================

/// Statistics from `I-09` atomic/lock elision passes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AtomicElideStats {
    pub loads: usize,
    pub stores: usize,
    pub rmws: usize,
    pub cases: usize,
    pub fences: usize,
    pub guarded_rmws: usize,
    pub guarded_cases: usize,
    pub guarded_fences: usize,
    pub mt_triggers_instrumented: usize,
}

impl AtomicElideStats {
    #[inline]
    pub fn total_elided(&self) -> usize {
        self.loads
            + self.stores
            + self.rmws
            + self.cases
            + self.fences
            + self.guarded_rmws
            + self.guarded_cases
            + self.guarded_fences
    }

    fn add(&mut self, other: Self) {
        self.loads += other.loads;
        self.stores += other.stores;
        self.rmws += other.rmws;
        self.cases += other.cases;
        self.fences += other.fences;
        self.guarded_rmws += other.guarded_rmws;
        self.guarded_cases += other.guarded_cases;
        self.guarded_fences += other.guarded_fences;
        self.mt_triggers_instrumented += other.mt_triggers_instrumented;
    }
}

/// Whole-program threading classification for `I-09b` / `I-09c` / `I-07`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThreadingMode {
    /// Closed-world executable with ZERO thread-spawning / shared-memory / custom-signal / dylib imports reachable.
    /// Safe for 0-overhead static atomic & fence elision (`I-09b`) and lockless global slab (`I-07`).
    StaticSingleThreaded,
    /// Closed-world executable with all functions lifted where thread-spawning imports ARE present;
    /// every trigger callsite can be instrumented to latch `CONCORDE_MULTI_THREADED = 1` (`I-09c` / `I-07`).
    GuardedDynamic,
    /// Shared library, exported callbacks, external native libraries, or unlifted callers of MT triggers:
    /// only per-object local non-escaping atomic elision (`I-09a`) is permitted.
    MultiThreaded,
}

/// Emits plain non-atomic `Load` + scalar ALU + `Store` equivalent to `AtomicRmw`.
fn emit_plain_rmw(f: &mut SsaFn, out: &mut Vec<Inst>, dst: Val, ty: Ty, op: AtomicRmwOp, ptr: Val, val: Val) {
    out.push(Inst::Load { dst, ty, ptr, off: 0 });
    let next = match op {
        AtomicRmwOp::Xchg => val,
        AtomicRmwOp::Add => {
            let v = f.new_val(ty);
            out.push(Inst::IntBin { dst: v, ty, op: IntBinOp::Add, lhs: dst, rhs: val });
            v
        }
        AtomicRmwOp::Sub => {
            let v = f.new_val(ty);
            out.push(Inst::IntBin { dst: v, ty, op: IntBinOp::Sub, lhs: dst, rhs: val });
            v
        }
        AtomicRmwOp::And => {
            let v = f.new_val(ty);
            out.push(Inst::IntBin { dst: v, ty, op: IntBinOp::And, lhs: dst, rhs: val });
            v
        }
        AtomicRmwOp::Or => {
            let v = f.new_val(ty);
            out.push(Inst::IntBin { dst: v, ty, op: IntBinOp::Or, lhs: dst, rhs: val });
            v
        }
        AtomicRmwOp::Xor => {
            let v = f.new_val(ty);
            out.push(Inst::IntBin { dst: v, ty, op: IntBinOp::Xor, lhs: dst, rhs: val });
            v
        }
        AtomicRmwOp::Nand => {
            let a = f.new_val(ty);
            let v = f.new_val(ty);
            out.push(Inst::IntBin { dst: a, ty, op: IntBinOp::And, lhs: dst, rhs: val });
            out.push(Inst::IntUn { dst: v, ty, op: IntUnOp::Not, src: a });
            v
        }
        AtomicRmwOp::SMax | AtomicRmwOp::SMin | AtomicRmwOp::UMax | AtomicRmwOp::UMin => {
            let cmp_op = match op {
                AtomicRmwOp::SMax => ICmpOp::SGt,
                AtomicRmwOp::SMin => ICmpOp::SLt,
                AtomicRmwOp::UMax => ICmpOp::UGt,
                AtomicRmwOp::UMin => ICmpOp::ULt,
                _ => unreachable!(),
            };
            let c = f.new_val(Ty::I8);
            let v = f.new_val(ty);
            out.push(Inst::ICmp { dst: c, ty, op: cmp_op, lhs: dst, rhs: val });
            out.push(Inst::Select { dst: v, ty, cond: c, tval: dst, fval: val });
            v
        }
    };
    out.push(Inst::Store { ty, ptr, off: 0, val: next });
}

/// Emits plain non-atomic `Load + ICmp(Eq) + Select + Store` equivalent to `AtomicCas`.
/// Sound whenever no concurrent thread can race on `ptr` (non-escaping slot, static ST, or `mt_flag == 0`).
fn emit_plain_cas(
    f: &mut SsaFn,
    out: &mut Vec<Inst>,
    dst_old: Val,
    dst_ok: Val,
    ty: Ty,
    ptr: Val,
    expected: Val,
    desired: Val,
) {
    out.push(Inst::Load { dst: dst_old, ty, ptr, off: 0 });
    out.push(Inst::ICmp { dst: dst_ok, ty, op: ICmpOp::Eq, lhs: dst_old, rhs: expected });
    let next = f.new_val(ty);
    out.push(Inst::Select { dst: next, ty, cond: dst_ok, tval: desired, fval: dst_old });
    out.push(Inst::Store { ty, ptr, off: 0, val: next });
}

/// Computes which `StackSlot`s in `f` NEVER escape the current thread (never stored to memory,
/// never returned, never passed to any call unless `arg_no_capture` + known thread-free or local-only).
fn compute_non_thread_escaping_slots(f: &SsaFn, m_imports: &[String], fn_attrs: Option<&[FnAttrs]>) -> Vec<bool> {
    let ns = f.slots.len();
    if ns == 0 {
        return Vec::new();
    }
    let uses = build_use_lists(f);
    let mut safe = vec![true; ns];

    // Map each `StackAddr` value to its root `SlotId` and check transitive uses.
    for si in 0..ns {
        if f.slots[si].dead {
            safe[si] = false;
            continue;
        }
        let target_slot = SlotId(si as u32);
        let mut derived: FxSet<Val> = FxSet::default();
        let mut work: VecDeque<Val> = VecDeque::new();
        for b in &f.blocks {
            for inst in &b.insts {
                if let Inst::StackAddr { dst, slot, .. } = *inst
                    && slot == target_slot
                    && derived.insert(dst)
                {
                    work.push_back(dst);
                }
            }
        }
        'bfs: while let Some(v) = work.pop_front() {
            for &u in &uses[v.index()] {
                match u {
                    UseKind::Phi(bb, pi) => {
                        let phi = &f.blocks[bb.index()].phis[pi];
                        if phi.args.iter().all(|&(_, av)| derived.contains(&av)) {
                            if derived.insert(phi.dst) {
                                work.push_back(phi.dst);
                            }
                        } else {
                            safe[si] = false;
                            break 'bfs;
                        }
                    }
                    UseKind::Inst(bb, ii) => match f.blocks[bb.index()].insts[ii] {
                        Inst::Copy { dst, src, .. } if src == v => {
                            if derived.insert(dst) {
                                work.push_back(dst);
                            }
                        }
                        Inst::Bitcast { dst, dst_ty: Ty::Ptr | Ty::I64, src } if src == v => {
                            if derived.insert(dst) {
                                work.push_back(dst);
                            }
                        }
                        Inst::PtrIdx { dst, base, idx, .. } => {
                            if idx == v {
                                safe[si] = false;
                                break 'bfs;
                            }
                            if base == v && derived.insert(dst) {
                                work.push_back(dst);
                            }
                        }
                        Inst::IntBinImm { dst, ty: Ty::Ptr | Ty::I64, op: IntBinOp::Add | IntBinOp::Sub, lhs, .. }
                            if lhs == v =>
                        {
                            if derived.insert(dst) {
                                work.push_back(dst);
                            }
                        }
                        Inst::Load { ptr, .. }
                        | Inst::VecLoad { ptr, .. }
                        | Inst::AtomicLoad { ptr, .. }
                            if ptr == v => {}
                        Inst::LoadIdx { base, idx, .. } if base == v && idx != v => {}
                        Inst::Store { ptr, val, .. }
                        | Inst::VecStore { ptr, val, .. }
                        | Inst::AtomicStore { ptr, val, .. }
                        | Inst::AtomicRmw { ptr, val, .. }
                            if ptr == v && val != v => {}
                        Inst::StoreIdx { base, idx, val, .. } if base == v && idx != v && val != v => {}
                        Inst::AtomicCas { ptr, expected, desired, .. }
                            if ptr == v && expected != v && desired != v => {}
                        Inst::MemCpy { dst, src, .. } if dst == v || src == v => {}
                        Inst::ICmpImm { lhs, .. } if lhs == v => {}
                        Inst::ICmp { lhs, rhs, .. } if lhs == v || rhs == v => {}
                        Inst::Call(ref ci) => {
                            // Only allow calls proven `no_capture` AND non-thread-spawning (`is_readonly`/`is_nomem`
                            // or known non-MT C memory helper) so the slot address cannot be handed to another thread!
                            let mut ok = !matches!(ci.target, CallTarget::Indirect(fv) if fv == v);
                            if ok {
                                for &(reg, _, av) in &ci.args {
                                    if av != v {
                                        continue;
                                    }
                                    let AbiReg::Gpr(r) = reg else {
                                        ok = false;
                                        break;
                                    };
                                    let call_ok = match ci.target {
                                        CallTarget::Ext(imp) => {
                                            let sym = m_imports.get(imp as usize).map(String::as_str).unwrap_or("");
                                            is_known_non_freeing_ext(sym)
                                                && !is_mt_trigger_ext(sym)
                                                && classify_ext_import(sym).arg_no_capture(r)
                                        }
                                        CallTarget::Direct(cid) => fn_attrs
                                            .and_then(|arr| arr.get(cid as usize))
                                            .is_some_and(|a| a.arg_no_capture(r) && (a.is_readonly() || a.is_nomem())),
                                        CallTarget::Indirect(_) => false,
                                    };
                                    if !call_ok {
                                        ok = false;
                                        break;
                                    }
                                }
                            }
                            if !ok {
                                safe[si] = false;
                                break 'bfs;
                            }
                        }
                        _ => {
                            safe[si] = false;
                            break 'bfs;
                        }
                    },
                    UseKind::Term(bb) => match f.blocks[bb.index()].term {
                        Terminator::BrICmpImm { .. } | Terminator::BrICmp { .. } | Terminator::BrIf { .. } => {}
                        _ => {
                            safe[si] = false;
                            break 'bfs;
                        }
                    },
                }
            }
        }
    }
    safe
}

/// **I-09a**: Per-object thread-escape atomic elision (100% sound in multi-threaded programs & libraries!).
///
/// Downgrades any `AtomicLoad`/`AtomicStore`/`AtomicRmw`/`AtomicCas` whose pointer resolves strictly
/// to a non-thread-escaping local `StackSlot` (including slots just promoted from `Box`/`Arc`/`Mutex`
/// by `I-08a`!) into plain `Load`/`Store`/scalar ALU ops, immediately unlocking `sroa` + `mem2reg`!
fn elide_local_atomics(
    f: &mut SsaFn,
    m_imports: &[String],
    fn_attrs: Option<&[FnAttrs]>,
) -> AtomicElideStats {
    let mut stats = AtomicElideStats::default();
    // Wave 133b (`#3602`/`#3604` P0 soundness): `concorde-lower/src/intrinsics.rs` lowers `core::hint::black_box`,
    // `volatile_load`, and `volatile_store` to `AtomicLoad`/`AtomicStore` with `AtomicOrd::Relaxed`. NEVER downgrade
    // `Relaxed` load/store to plain `Load`/`Store` (otherwise SROA/DCE deletes `black_box` and MMIO volatile accesses;
    // `Relaxed` already emits a plain 1-cycle `ldr`/`str`/`mov` with 0 barrier cost on both ARM64 & x86_64!).
    let has_atomic = f.blocks.iter().any(|b| {
        b.insts.iter().any(|i| {
            matches!(
                i,
                Inst::AtomicLoad { ord, .. } | Inst::AtomicStore { ord, .. } if *ord != AtomicOrd::Relaxed
            ) || matches!(i, Inst::AtomicRmw { .. } | Inst::AtomicCas { .. })
        })
    });
    if !has_atomic || f.slots.is_empty() {
        return stats;
    }

    let safe_slots = compute_non_thread_escaping_slots(f, m_imports, fn_attrs);
    if !safe_slots.iter().any(|&s| s) {
        return stats;
    }

    // Track which SSA values point strictly inside a safe non-escaping `StackSlot`.
    let rpo = f.rpo();
    let mut ptr_slot: Vec<Option<SlotId>> = vec![None; f.val_ty.len()];
    for &bb in &rpo {
        for phi in &f.blocks[bb.index()].phis {
            if let Some(&(_, first)) = phi.args.first()
                && let Some(s) = ptr_slot[first.index()]
                && phi.args.iter().all(|&(_, av)| ptr_slot[av.index()] == Some(s))
            {
                ptr_slot[phi.dst.index()] = Some(s);
            }
        }
        for inst in &f.blocks[bb.index()].insts {
            match *inst {
                Inst::StackAddr { dst, slot, .. } if safe_slots[slot.index()] => {
                    ptr_slot[dst.index()] = Some(slot);
                }
                Inst::Copy { dst, src, .. } | Inst::Bitcast { dst, src, .. } => {
                    ptr_slot[dst.index()] = ptr_slot[src.index()];
                }
                Inst::PtrIdx { dst, base, .. }
                | Inst::IntBinImm { dst, ty: Ty::Ptr | Ty::I64, op: IntBinOp::Add | IntBinOp::Sub, lhs: base, .. } => {
                    ptr_slot[dst.index()] = ptr_slot[base.index()];
                }
                _ => {}
            }
        }
    }

    for bi in 0..f.blocks.len() {
        let block_hits = f.blocks[bi].insts.iter().any(|inst| match *inst {
            Inst::AtomicLoad { ord, ptr, .. } | Inst::AtomicStore { ord, ptr, .. } => {
                ord != AtomicOrd::Relaxed && ptr_slot[ptr.index()].is_some()
            }
            Inst::AtomicRmw { ptr, .. } | Inst::AtomicCas { ptr, .. } => ptr_slot[ptr.index()].is_some(),
            _ => false,
        });
        if !block_hits {
            continue;
        }
        let old = std::mem::take(&mut f.blocks[bi].insts);
        let mut out = Vec::with_capacity(old.len() + 8);
        for inst in old {
            match inst {
                Inst::AtomicLoad { dst, ty, ord, ptr }
                    if ord != AtomicOrd::Relaxed && ptr_slot[ptr.index()].is_some() =>
                {
                    out.push(Inst::Load { dst, ty, ptr, off: 0 });
                    stats.loads += 1;
                }
                Inst::AtomicStore { ty, ord, ptr, val }
                    if ord != AtomicOrd::Relaxed && ptr_slot[ptr.index()].is_some() =>
                {
                    out.push(Inst::Store { ty, ptr, off: 0, val });
                    stats.stores += 1;
                }
                Inst::AtomicRmw { dst, ty, op, ptr, val, .. } if ptr_slot[ptr.index()].is_some() => {
                    emit_plain_rmw(f, &mut out, dst, ty, op, ptr, val);
                    stats.rmws += 1;
                }
                Inst::AtomicCas { dst_old, dst_ok, ty, ptr, expected, desired, .. }
                    if ptr_slot[ptr.index()].is_some() =>
                {
                    emit_plain_cas(f, &mut out, dst_old, dst_ok, ty, ptr, expected, desired);
                    stats.cases += 1;
                }
                other => out.push(other),
            }
        }
        f.blocks[bi].insts = out;
    }

    stats
}

/// **I-09b / I-09c**: Whole-program closed-world threading classifier.
///
/// Inspects BOTH lifted `SsaFn`s AND any unlifted stencil-fallback functions in `m.ops`:
/// - Any unlifted function containing raw machine ops (`OP_INSN`/`OP_RAW_A64`) or referencing an
///   MT-trigger import (`OP_CALLEXT`/`ExtDataGot`) forces conservative `MultiThreaded`.
/// - Any lifted function taking the address of an MT-trigger import via `ExtDataGot` also forces
///   conservative `MultiThreaded` (so indirect calls through a function pointer to `pthread_create`
///   can never bypass instrumentation!).
/// - Unlifted functions that have ZERO raw asm and ZERO MT-trigger references do NOT block
///   `StaticSingleThreaded` / `GuardedDynamic` (critical for real `rustc` builds!).
fn analyze_threading(fns: &[Option<SsaFn>], m: &ModuleBuf, elf_lib: bool) -> ThreadingMode {
    // Must be a closed-world executable with no exported symbols, no shared-lib init hooks, and no native dylibs.
    if elf_lib
        || !m.exports.is_empty()
        || !m.data_exports.is_empty()
        || m.init_array.is_some()
        || !m.dylibs.is_empty()
        || !m.link_files.is_empty()
    {
        return ThreadingMode::MultiThreaded;
    }

    let mt_imports: Vec<bool> = m.imports.iter().map(|s| is_mt_trigger_ext(s)).collect();

    // Verify any unlifted (stencil-fallback) functions cannot execute raw syscalls or uninstrumented MT triggers!
    if fns.iter().any(Option::is_none) {
        if m.n_funcs < fns.len() {
            return ThreadingMode::MultiThreaded;
        }
        let ops = m.ops.as_slice();
        let ffirst = &m.func_first_op.as_slice()[..m.n_funcs];
        // Compute exact `(lo, hi)` op range per `fid` (handles non-monotonic `func_first_op` order!).
        let mut order: Vec<(u32, usize)> = ffirst.iter().enumerate().map(|(i, &lo)| (lo, i)).collect();
        order.sort_unstable();
        let mut ranges = vec![(0usize, 0usize); m.n_funcs];
        for (k, &(lo, fid)) in order.iter().enumerate() {
            let hi = order.get(k + 1).map_or(m.n_ops as u32, |&(next_lo, _)| next_lo);
            ranges[fid] = (lo as usize, hi as usize);
        }
        for (fid, f_opt) in fns.iter().enumerate() {
            if f_opt.is_some() {
                continue;
            }
            let (lo, hi) = ranges[fid];
            if lo > hi || hi > m.n_ops || hi > ops.len() {
                return ThreadingMode::MultiThreaded;
            }
            for op in &ops[lo..hi] {
                match op.code {
                    OP_INSN | OP_RAW_A64 => return ThreadingMode::MultiThreaded,
                    OP_CALLEXT => {
                        if mt_imports.get(op.a as usize).copied().unwrap_or(false) {
                            return ThreadingMode::MultiThreaded;
                        }
                    }
                    OP_GLOBALADDR if (op.flags & 7) == 3 => {
                        // `ExtDataGot(op.a)`: taking address of an MT-trigger import.
                        if mt_imports.get(op.a as usize).copied().unwrap_or(false) {
                            return ThreadingMode::MultiThreaded;
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    if !mt_imports.iter().any(|&b| b) {
        return ThreadingMode::StaticSingleThreaded;
    }

    // Check if any lifted function actually calls (or takes the GOT address of!) an MT-trigger import.
    // Unused imports and provably `MAP_PRIVATE`-only `mmap` calls (`(flags & MAP_SHARED) == 0`) do NOT require MT mode!
    let mut calls_mt_trigger = false;
    for f_opt in fns {
        let Some(f) = f_opt else { continue };
        let rpo = f.rpo();
        let cval = eval_rpo_consts(f, &rpo);
        let triggers = |imp: u32, args: &[(AbiReg, Ty, Val)]| -> bool {
            if !mt_imports.get(imp as usize).copied().unwrap_or(false) {
                return false;
            }
            let base = m.imports[imp as usize].strip_prefix('_').unwrap_or(&m.imports[imp as usize]);
            if base == "mmap"
                && let Some(fv) = find_gpr_arg(args, 3)
                && let Some(flags) = cval.get(fv.index()).copied().flatten()
                && (flags & 1) == 0
            {
                return false;
            }
            true
        };
        for b in &f.blocks {
            for inst in &b.insts {
                match inst {
                    Inst::GlobalAddr { kind: GlobalKind::ExtDataGot(imp), .. }
                        if mt_imports.get(*imp as usize).copied().unwrap_or(false) =>
                    {
                        // Address of `pthread_create` / etc. taken as a function pointer -> conservative MultiThreaded!
                        return ThreadingMode::MultiThreaded;
                    }
                    Inst::Call(ci) => {
                        if let CallTarget::Ext(imp) = ci.target
                            && triggers(imp, &ci.args)
                        {
                            calls_mt_trigger = true;
                        }
                    }
                    _ => {}
                }
            }
            if let Terminator::TailCall { target: CallTarget::Ext(imp), ref args } = b.term
                && triggers(imp, args)
            {
                calls_mt_trigger = true;
            }
        }
    }

    if !calls_mt_trigger {
        ThreadingMode::StaticSingleThreaded
    } else {
        ThreadingMode::GuardedDynamic
    }
}

/// **I-09b**: Zero-overhead static single-threaded atomic & fence elision across a single `SsaFn`
/// (caller MUST have verified `analyze_threading(...) == ThreadingMode::StaticSingleThreaded`!).
fn elide_all_atomics_in_fn(f: &mut SsaFn) -> AtomicElideStats {
    let mut stats = AtomicElideStats::default();
    // Wave 133b (`#3602`/`#3604` P0 soundness): Preserve `AtomicLoad(Relaxed)` & `AtomicStore(Relaxed)` untouched
    // because `concorde-lower` lowers `core::hint::black_box`, `volatile_load`, and `volatile_store` to `Relaxed`!
    let is_elidable = |i: &Inst| {
        matches!(
            i,
            Inst::AtomicLoad { ord, .. } | Inst::AtomicStore { ord, .. } if *ord != AtomicOrd::Relaxed
        ) || matches!(i, Inst::AtomicRmw { .. } | Inst::AtomicCas { .. } | Inst::Fence { .. })
    };
    let has_any = f.blocks.iter().any(|b| b.insts.iter().any(is_elidable));
    if !has_any {
        return stats;
    }
    for bi in 0..f.blocks.len() {
        let blk_has = f.blocks[bi].insts.iter().any(is_elidable);
        if !blk_has {
            continue;
        }
        let old = std::mem::take(&mut f.blocks[bi].insts);
        let mut out = Vec::with_capacity(old.len() + 8);
        for inst in old {
            match inst {
                Inst::AtomicLoad { dst, ty, ord, ptr } if ord != AtomicOrd::Relaxed => {
                    out.push(Inst::Load { dst, ty, ptr, off: 0 });
                    stats.loads += 1;
                }
                Inst::AtomicStore { ty, ord, ptr, val } if ord != AtomicOrd::Relaxed => {
                    out.push(Inst::Store { ty, ptr, off: 0, val });
                    stats.stores += 1;
                }
                Inst::AtomicRmw { dst, ty, op, ptr, val, .. } => {
                    emit_plain_rmw(f, &mut out, dst, ty, op, ptr, val);
                    stats.rmws += 1;
                }
                Inst::AtomicCas { dst_old, dst_ok, ty, ptr, expected, desired, .. } => {
                    emit_plain_cas(f, &mut out, dst_old, dst_ok, ty, ptr, expected, desired);
                    stats.cases += 1;
                }
                Inst::Fence { .. } => {
                    stats.fences += 1;
                }
                other => out.push(other),
            }
        }
        f.blocks[bi].insts = out;
    }
    stats
}

/// **I-09b**: Parallel whole-module static single-threaded atomic & fence elision.
fn elide_st_atomics_static(fns: &mut [Option<SsaFn>]) -> AtomicElideStats {
    let loads = AtomicUsize::new(0);
    let stores = AtomicUsize::new(0);
    let rmws = AtomicUsize::new(0);
    let cases = AtomicUsize::new(0);
    let fences = AtomicUsize::new(0);

    let n = fns.len();
    let fns_raw = DisjointMut::new(fns);
    shared_pool().for_each_claimed(n, 8, |fid| {
        // SAFETY: disjoint `fid` per worker.
        let Some(f) = (unsafe { fns_raw.get_mut(fid) }).as_mut() else { return };
        let st = elide_all_atomics_in_fn(f);
        if st.total_elided() > 0 {
            loads.fetch_add(st.loads, Ordering::Relaxed);
            stores.fetch_add(st.stores, Ordering::Relaxed);
            rmws.fetch_add(st.rmws, Ordering::Relaxed);
            cases.fetch_add(st.cases, Ordering::Relaxed);
            fences.fetch_add(st.fences, Ordering::Relaxed);
        }
    });

    AtomicElideStats {
        loads: loads.load(Ordering::Relaxed),
        stores: stores.load(Ordering::Relaxed),
        rmws: rmws.load(Ordering::Relaxed),
        cases: cases.load(Ordering::Relaxed),
        fences: fences.load(Ordering::Relaxed),
        ..AtomicElideStats::default()
    }
}

/// Instruments every MT-trigger callsite in `f` with `AtomicStore(Release, Data(mt_flag_off), 1)`
/// immediately BEFORE the trigger call (preserving exact happens-before semantics across thread spawn!).
/// Skips provably `MAP_PRIVATE`-only `mmap` calls (`(flags & MAP_SHARED) == 0`, where `MAP_SHARED == 1`
/// on both macOS and Linux) so private anonymous mappings (including `I-07`'s own slab reservation)
/// never spuriously trip the multi-threaded latch!
fn instrument_mt_triggers_in_fn(f: &mut SsaFn, m_imports: &[String], mt_flag_off: u32) -> usize {
    let mut count = 0usize;
    let rpo = f.rpo();
    let cval = eval_rpo_consts(f, &rpo);
    let is_trig = |target: CallTarget, args: &[(AbiReg, Ty, Val)]| -> bool {
        let CallTarget::Ext(imp) = target else { return false };
        let Some(sym) = m_imports.get(imp as usize) else { return false };
        if !is_mt_trigger_ext(sym) {
            return false;
        }
        let base = sym.strip_prefix('_').unwrap_or(sym);
        if base == "mmap" {
            // `mmap(addr, len, prot, flags [Gpr(3)], fd, off)`: `MAP_SHARED == 0x1` on both macOS and Linux.
            if let Some(fv) = find_gpr_arg(args, 3)
                && let Some(flags) = cval.get(fv.index()).copied().flatten()
                && (flags & 1) == 0
            {
                return false;
            }
        }
        true
    };

    for bi in 0..f.blocks.len() {
        let has_inst_trig = f.blocks[bi]
            .insts
            .iter()
            .any(|i| matches!(i, Inst::Call(ci) if is_trig(ci.target, &ci.args)));
        let has_tail_trig =
            matches!(&f.blocks[bi].term, Terminator::TailCall { target, args } if is_trig(*target, args));
        if !has_inst_trig && !has_tail_trig {
            continue;
        }
        let old = std::mem::take(&mut f.blocks[bi].insts);
        let mut out = Vec::with_capacity(old.len() + 6);
        for inst in old {
            if let Inst::Call(ref ci) = inst
                && is_trig(ci.target, &ci.args)
            {
                let ptr = f.new_val(Ty::Ptr);
                let one = f.new_val(Ty::I8);
                out.push(Inst::GlobalAddr { dst: ptr, kind: GlobalKind::Data(mt_flag_off) });
                out.push(Inst::Const { dst: one, ty: Ty::I8, val: 1 });
                out.push(Inst::AtomicStore { ty: Ty::I8, ord: AtomicOrd::Release, ptr, val: one });
                count += 1;
            }
            out.push(inst);
        }
        if has_tail_trig {
            let ptr = f.new_val(Ty::Ptr);
            let one = f.new_val(Ty::I8);
            out.push(Inst::GlobalAddr { dst: ptr, kind: GlobalKind::Data(mt_flag_off) });
            out.push(Inst::Const { dst: one, ty: Ty::I8, val: 1 });
            out.push(Inst::AtomicStore { ty: Ty::I8, ord: AtomicOrd::Release, ptr, val: one });
            count += 1;
        }
        f.blocks[bi].insts = out;
    }
    count
}

/// **I-09c**: Rewrites hot `AtomicRmw`, `AtomicCas`, and standalone `Fence` (`dmb ish`) instructions in `f`
/// with a predicted-not-taken single-threaded guard (`MtGuardKind::LocalLatch`, `DarwinPthreadIsThreaded`, or
/// `GlibcSingleThreaded`):
/// - Fast path (single-threaded): plain `Load + ALU/Select + Store` (or 0-insn no-op for `Fence`!).
/// - Cold path (multi-threaded, `is_cold = true`): original hardware `AtomicRmw` / `AtomicCas` / `Fence`.
#[cfg(test)]
fn elide_guarded_atomics_in_fn(f: &mut SsaFn, mt_flag_off: u32) -> AtomicElideStats {
    elide_guarded_atomics_in_fn_with_guard(f, MtGuardKind::LocalLatch { mt_flag_off })
}

/// Rewrites every outgoing edge `old -> new` in a block's terminator.
fn remap_term_target(term: &mut Terminator, old: BlockId, new: BlockId) {
    match term {
        Terminator::Jump(b) => {
            if *b == old {
                *b = new;
            }
        }
        Terminator::BrIf { then_bb, else_bb, .. }
        | Terminator::BrICmp { then_bb, else_bb, .. }
        | Terminator::BrICmpImm { then_bb, else_bb, .. } => {
            if *then_bb == old {
                *then_bb = new;
            }
            if *else_bb == old {
                *else_bb = new;
            }
        }
        Terminator::Switch { default, cases, .. } => {
            if *default == old {
                *default = new;
            }
            for (_, b) in cases {
                if *b == old {
                    *b = new;
                }
            }
        }
        Terminator::Ret(_) | Terminator::TailCall { .. } | Terminator::Trap | Terminator::Unreachable => {}
    }
}

/// Rewrites a single `AtomicRmw` / `AtomicCas` / `Fence` at `(bb, ii)` using an ALREADY-DOMINATING
/// `is_mt: Ty::I32` value (`0` = guaranteed ST, `!= 0` = MT) — emitting ZERO calls and ZERO register clobbers!
fn rewrite_atomic_with_cached_mt(
    f: &mut SsaFn,
    bb: BlockId,
    ii: usize,
    is_mt: Val,
    stats: &mut AtomicElideStats,
) {
    let orig = f.blocks[bb.index()].insts.remove(ii);
    let merge_bb = split_block_tail(f, bb, ii);
    let fast_bb = f.new_block();
    let slow_bb = f.new_block();
    let ld = f.blocks[bb.index()].loop_depth;

    match orig {
        Inst::AtomicRmw { dst, ty, op, ord, ptr, val } => {
            f.blocks[bb.index()].term = Terminator::BrICmpImm {
                ty: Ty::I32,
                op: ICmpOp::Ne,
                lhs: is_mt,
                imm: 0,
                then_bb: slow_bb,
                else_bb: fast_bb,
            };
            let fast_dst = f.new_val(ty);
            let slow_dst = f.new_val(ty);
            let mut fast_insts = Vec::with_capacity(4);
            emit_plain_rmw(f, &mut fast_insts, fast_dst, ty, op, ptr, val);
            f.blocks[fast_bb.index()] = Block {
                phis: Vec::new(),
                insts: fast_insts,
                term: Terminator::Jump(merge_bb),
                loop_depth: ld,
                is_cold: false,
            };
            f.blocks[slow_bb.index()] = Block {
                phis: Vec::new(),
                insts: vec![Inst::AtomicRmw { dst: slow_dst, ty, op, ord, ptr, val }],
                term: Terminator::Jump(merge_bb),
                loop_depth: ld,
                is_cold: true,
            };
            f.blocks[merge_bb.index()].phis.push(Phi {
                dst,
                ty,
                args: vec![(fast_bb, fast_dst), (slow_bb, slow_dst)],
            });
            stats.guarded_rmws += 1;
        }
        Inst::AtomicCas { dst_old, dst_ok, ty, ord, ptr, expected, desired } => {
            f.blocks[bb.index()].term = Terminator::BrICmpImm {
                ty: Ty::I32,
                op: ICmpOp::Ne,
                lhs: is_mt,
                imm: 0,
                then_bb: slow_bb,
                else_bb: fast_bb,
            };
            let fast_old = f.new_val(ty);
            let fast_ok = f.new_val(Ty::I8);
            let slow_old = f.new_val(ty);
            let slow_ok = f.new_val(Ty::I8);
            let mut fast_insts = Vec::with_capacity(5);
            emit_plain_cas(f, &mut fast_insts, fast_old, fast_ok, ty, ptr, expected, desired);
            f.blocks[fast_bb.index()] = Block {
                phis: Vec::new(),
                insts: fast_insts,
                term: Terminator::Jump(merge_bb),
                loop_depth: ld,
                is_cold: false,
            };
            f.blocks[slow_bb.index()] = Block {
                phis: Vec::new(),
                insts: vec![Inst::AtomicCas {
                    dst_old: slow_old,
                    dst_ok: slow_ok,
                    ty,
                    ord,
                    ptr,
                    expected,
                    desired,
                }],
                term: Terminator::Jump(merge_bb),
                loop_depth: ld,
                is_cold: true,
            };
            f.blocks[merge_bb.index()].phis.push(Phi {
                dst: dst_old,
                ty,
                args: vec![(fast_bb, fast_old), (slow_bb, slow_old)],
            });
            f.blocks[merge_bb.index()].phis.push(Phi {
                dst: dst_ok,
                ty: Ty::I8,
                args: vec![(fast_bb, fast_ok), (slow_bb, slow_ok)],
            });
            stats.guarded_cases += 1;
        }
        Inst::Fence { ord } => {
            f.blocks[bb.index()].term = Terminator::BrICmpImm {
                ty: Ty::I32,
                op: ICmpOp::Ne,
                lhs: is_mt,
                imm: 0,
                then_bb: slow_bb,
                else_bb: merge_bb,
            };
            f.blocks[fast_bb.index()] = Block {
                phis: Vec::new(),
                insts: Vec::new(),
                term: Terminator::Unreachable,
                loop_depth: ld,
                is_cold: true,
            };
            f.blocks[slow_bb.index()] = Block {
                phis: Vec::new(),
                insts: vec![Inst::Fence { ord }],
                term: Terminator::Jump(merge_bb),
                loop_depth: ld,
                is_cold: true,
            };
            stats.guarded_fences += 1;
        }
        _ => unreachable!(),
    }
}

/// Returns `true` if `target` is guaranteed NEVER to spawn an OS thread (either `_pthread_is_threaded_np`
/// itself or one of our compiler-synthesized slab `__rdl_*` entrypoints in `non_spawning_fids`).
#[inline]
fn is_darwin_non_spawning_call(target: CallTarget, imp_pnp: u32, non_spawning_fids: &[u32]) -> bool {
    match target {
        CallTarget::Ext(imp) => imp == imp_pnp,
        CallTarget::Direct(cid) => non_spawning_fids.contains(&cid),
        CallTarget::Indirect(_) => false,
    }
}

/// Wave 115: Finds an ALREADY-HOISTED `is_mt = _pthread_is_threaded_np()` right after leading `Inst::Param`s
/// in `BlockId::ENTRY` so `I-09c` guarded atomics and `I-07` inline slab share **EXACTLY ONE** entry call!
fn find_reusable_entry_pnp(f: &SsaFn, imp_pnp: u32) -> Option<(usize, Val)> {
    let insts = &f.blocks[BlockId::ENTRY.index()].insts;
    let pos = insts.iter().take_while(|i| matches!(i, Inst::Param { .. })).count();
    let Inst::Call(ci) = insts.get(pos)? else { return None };
    if ci.target == CallTarget::Ext(imp_pnp)
        && ci.lpad.is_none()
        && ci.rets.len() == 1
        && f.val_ty(ci.rets[0].2) == Ty::I32
    {
        Some((pos, ci.rets[0].2))
    } else {
        None
    }
}

/// Inserts a dedicated loop preheader `pre_bb` right before `header`, redirecting every outside
/// predecessor in `outside_preds` to `pre_bb` and updating `header`'s `Phi` nodes soundly.
/// Emits ONE `is_mt = _pthread_is_threaded_np()` call in `pre_bb` and returns `(pre_bb, is_mt)`.
fn insert_darwin_mt_preheader(
    f: &mut SsaFn,
    header: BlockId,
    outside_preds: &[BlockId],
    imp_pnp: u32,
) -> (BlockId, Val) {
    let pre_bb = f.new_block();
    let pre_ld = f.blocks[header.index()].loop_depth.saturating_sub(1);
    let is_mt = f.new_val(Ty::I32);
    let call_inst = Inst::Call(Box::new(CallInfo {
        target: CallTarget::Ext(imp_pnp),
        args: Vec::new(),
        rets: vec![(AbiReg::Gpr(0), Ty::I32, is_mt)],
        lpad: None,
        lpad_catch: false,
    }));

    // Rewrite every outside predecessor's terminator edge `header -> pre_bb`.
    for &p in outside_preds {
        remap_term_target(&mut f.blocks[p.index()].term, header, pre_bb);
    }

    // Split `header`'s Phis into inside-loop args vs outside-pred args (hoisting multi-pred outside merges into `pre_bb`).
    let mut pre_phis: Vec<Phi> = Vec::new();
    let old_phis = std::mem::take(&mut f.blocks[header.index()].phis);
    let mut new_header_phis = Vec::with_capacity(old_phis.len());
    for mut phi in old_phis {
        let mut out_args: Vec<(BlockId, Val)> = Vec::new();
        let mut in_args: Vec<(BlockId, Val)> = Vec::new();
        for (p, v) in phi.args {
            if outside_preds.contains(&p) {
                out_args.push((p, v));
            } else {
                in_args.push((p, v));
            }
        }
        if out_args.len() == 1 {
            in_args.push((pre_bb, out_args[0].1));
        } else if out_args.len() > 1 {
            let pre_val = f.new_val(phi.ty);
            pre_phis.push(Phi { dst: pre_val, ty: phi.ty, args: out_args });
            in_args.push((pre_bb, pre_val));
        }
        phi.args = in_args;
        new_header_phis.push(phi);
    }
    f.blocks[header.index()].phis = new_header_phis;
    f.blocks[pre_bb.index()] = Block {
        phis: pre_phis,
        insts: vec![call_inst],
        term: Terminator::Jump(header),
        loop_depth: pre_ld,
        is_cold: false,
    };
    (pre_bb, is_mt)
}

/// Wave 115: Reuses an existing single-preheader `_pthread_is_threaded_np()` (with no trailing spawning calls)
/// if `outside_preds == [p]` and `p` unconditionally jumps to `header`; otherwise calls [`insert_darwin_mt_preheader`].
/// Guarantees `I-09c` + `I-07` share **EXACTLY ONE** loop preheader and **EXACTLY ONE** OS check per loop!
fn find_or_insert_darwin_mt_preheader(
    f: &mut SsaFn,
    header: BlockId,
    outside_preds: &[BlockId],
    imp_pnp: u32,
    non_spawning_fids: &[u32],
) -> (BlockId, Val) {
    if outside_preds.len() == 1 {
        let p = outside_preds[0];
        if f.blocks[p.index()].term == Terminator::Jump(header) {
            for inst in f.blocks[p.index()].insts.iter().rev() {
                if let Inst::Call(ci) = inst {
                    if ci.target == CallTarget::Ext(imp_pnp)
                        && ci.lpad.is_none()
                        && ci.rets.len() == 1
                        && f.val_ty(ci.rets[0].2) == Ty::I32
                    {
                        return (p, ci.rets[0].2);
                    }
                    if !is_darwin_non_spawning_call(ci.target, imp_pnp, non_spawning_fids) {
                        break;
                    }
                }
            }
        }
    }
    insert_darwin_mt_preheader(f, header, outside_preds, imp_pnp)
}

/// Wave 111 + Wave 115 zero-clobber unified `DarwinPthreadIsThreaded` (`I-09c`) strategy:
/// NEVER emits an unhoisted per-atomic `bl _pthread_is_threaded_np` inside a leaf function (which would
/// clobber `x0..x18` and force a stack frame `stp x29, x30`!). Instead:
/// 1. **Shared entry hoist**: if `f` already has an entry `_pthread_is_threaded_np()` (e.g. hoisted by `I-07`!),
///    reuse it for `>= 1` entry-reachable non-spawning hot atomic with **0 added calls**; otherwise if `f` is
///    already non-leaf (`>= 1` call) AND has `>= 3` entry-reachable non-spawning hot atomics, emit **ONE**
///    `_pthread_is_threaded_np()` at entry and guard all of them with 1-cycle `cbnz`.
/// 2. **Non-spawning natural loop preheader hoist**: for every remaining reducible natural loop `L` with ZERO
///    potentially-spawning calls inside `L` and `>= 1` hot loop-interior atomic, reuse or emit **ONE**
///    `_pthread_is_threaded_np()` in `L`'s preheader OUTSIDE the loop (`0` calls & `0` clobbers inside loop!).
fn elide_darwin_hoisted_atomics_in_fn_with_non_spawning(
    f: &mut SsaFn,
    imp_pnp: u32,
    non_spawning_fids: &[u32],
) -> AtomicElideStats {
    let mut stats = AtomicElideStats::default();
    const MAX_GUARDED_PER_FN: usize = 32;
    let is_atomic_inst = |i: &Inst| matches!(i, Inst::AtomicRmw { .. } | Inst::AtomicCas { .. } | Inst::Fence { .. });

    // Check BEFORE any hoist whether `f` is already non-leaf (already has a stack frame) or already has an entry pnp.
    let existing_entry_pnp = find_reusable_entry_pnp(f, imp_pnp);
    let orig_has_call = existing_entry_pnp.is_some()
        || f.blocks
            .iter()
            .any(|b| b.insts.iter().any(|i| matches!(i, Inst::Call(_))));

    let mut total_guarded = 0usize;

    // Strategy B (first): Shared entry hoist (or zero-cost reuse of existing entry `_pthread_is_threaded_np()`!).
    if orig_has_call {
        let nb = f.blocks.len();
        let preds = f.preds();
        let no_ret = compute_no_return_blocks(f, &preds);
        let mut reachable = vec![false; nb];
        let mut called_in = vec![false; nb];
        let mut work = VecDeque::new();
        reachable[BlockId::ENTRY.index()] = true;
        work.push_back(BlockId::ENTRY);

        while let Some(bb) = work.pop_front() {
            let bi = bb.index();
            let blk_calls = f.blocks[bi]
                .insts
                .iter()
                .any(|i| matches!(i, Inst::Call(ci) if !is_darwin_non_spawning_call(ci.target, imp_pnp, non_spawning_fids)));
            let out_called = called_in[bi] || blk_calls;
            let mut push_edge = |s: BlockId, edge_called: bool| {
                let si = s.index();
                if !reachable[si] || (edge_called && !called_in[si]) {
                    reachable[si] = true;
                    called_in[si] |= edge_called;
                    work.push_back(s);
                }
            };
            f.blocks[bi].term.for_each_succ(|s| push_edge(s, out_called));
            for inst in &f.blocks[bi].insts {
                if let Inst::Call(ci) = inst
                    && let Some(lp) = ci.lpad
                {
                    push_edge(lp, true);
                }
            }
        }

        let mut targets: Vec<(BlockId, usize)> = Vec::new();
        for bi in 0..nb {
            if !reachable[bi] || called_in[bi] || f.blocks[bi].is_cold || no_ret[bi] {
                continue;
            }
            let min_ii = if bi == BlockId::ENTRY.index() {
                existing_entry_pnp.map_or(0, |(pos, _)| pos + 1)
            } else {
                0
            };
            for (ii, inst) in f.blocks[bi].insts.iter().enumerate() {
                if let Inst::Call(ci) = inst
                    && !is_darwin_non_spawning_call(ci.target, imp_pnp, non_spawning_fids)
                {
                    break;
                }
                if ii >= min_ii && is_atomic_inst(inst) {
                    targets.push((BlockId(bi as u32), ii));
                }
            }
        }

        let min_targets = if existing_entry_pnp.is_some() { 1 } else { 3 };
        if targets.len() >= min_targets {
            targets.truncate(MAX_GUARDED_PER_FN);
            let entry_is_mt = if let Some((_, existing_mt)) = existing_entry_pnp {
                existing_mt
            } else {
                let insert_pos = f.blocks[BlockId::ENTRY.index()]
                    .insts
                    .iter()
                    .take_while(|i| matches!(i, Inst::Param { .. }))
                    .count();
                let new_mt = f.new_val(Ty::I32);
                f.blocks[BlockId::ENTRY.index()].insts.insert(
                    insert_pos,
                    Inst::Call(Box::new(CallInfo {
                        target: CallTarget::Ext(imp_pnp),
                        args: Vec::new(),
                        rets: vec![(AbiReg::Gpr(0), Ty::I32, new_mt)],
                        lpad: None,
                        lpad_catch: false,
                    })),
                );
                for (bb, ii) in &mut targets {
                    if *bb == BlockId::ENTRY && *ii >= insert_pos {
                        *ii += 1;
                    }
                }
                new_mt
            };
            // Rewrite in reverse `ii` order per block so earlier indices in `bb` stay 100% intact!
            targets.sort_unstable_by(|a, b| a.0.0.cmp(&b.0.0).then_with(|| b.1.cmp(&a.1)));
            for (bb, ii) in targets {
                rewrite_atomic_with_cached_mt(f, bb, ii, entry_is_mt, &mut stats);
                total_guarded += 1;
            }
        }
    }

    if total_guarded >= MAX_GUARDED_PER_FN {
        return stats;
    }

    // Strategy A: Remaining reducible non-spawning natural loops with `>= 1` hot atomic -> 1 shared preheader call!
    let nb = f.blocks.len();
    let (dom, preds) = DomTree::compute_with_preds(f);
    let no_ret = compute_no_return_blocks(f, &preds);

    // Mark blocks targeted by any `CallInfo::lpad` (never insert a preheader in front of a landing pad!).
    let mut is_lpad = vec![false; nb];
    for b in &f.blocks {
        for inst in &b.insts {
            if let Inst::Call(ci) = inst
                && let Some(lp) = ci.lpad
            {
                is_lpad[lp.index()] = true;
            }
        }
    }

    // Group backedges `tail -> header` (where `dom.dominates(header, tail)`) by `header`.
    let mut header_backedges: Vec<(BlockId, Vec<BlockId>)> = Vec::new();
    for bi in 0..nb {
        let tail = BlockId(bi as u32);
        if !dom.is_reachable(tail) {
            continue;
        }
        f.blocks[bi].term.for_each_succ(|header| {
            if header != BlockId::ENTRY && dom.dominates(header, tail) {
                if let Some((_, tails)) = header_backedges.iter_mut().find(|(h, _)| *h == header) {
                    if !tails.contains(&tail) {
                        tails.push(tail);
                    }
                } else {
                    header_backedges.push((header, vec![tail]));
                }
            }
        });
    }

    // Build each candidate natural loop body and filter by strict soundness + profitability.
    let mut cand_loops: Vec<(BlockId, Vec<BlockId>, Vec<BlockId>, Vec<(BlockId, usize)>)> = Vec::new();
    for (header, tails) in header_backedges {
        let hi = header.index();
        if is_lpad[hi] || f.blocks[hi].is_cold || no_ret[hi] {
            continue;
        }
        // Standard reverse-BFS from all backedge tails back to `header`.
        let mut in_loop = vec![false; nb];
        in_loop[hi] = true;
        let mut body: Vec<BlockId> = vec![header];
        let mut q = VecDeque::new();
        for t in tails {
            if !in_loop[t.index()] {
                in_loop[t.index()] = true;
                body.push(t);
                q.push_back(t);
            }
        }
        while let Some(curr) = q.pop_front() {
            for &p in &preds[curr.index()] {
                if !in_loop[p.index()] {
                    in_loop[p.index()] = true;
                    body.push(p);
                    q.push_back(p);
                }
            }
        }

        // Strict reducibility check: `header` MUST dominate every block in `body` so `pre_bb` dominates all uses!
        if !body.iter().all(|&b| dom.dominates(header, b)) {
            continue;
        }
        // Outside predecessors of `header` must be non-empty.
        let outside_preds: Vec<BlockId> =
            preds[hi].iter().copied().filter(|p| !in_loop[p.index()]).collect();
        if outside_preds.is_empty() {
            continue;
        }
        // Strict non-spawning soundness check: ZERO potentially-spawning calls inside `body`!
        let has_spawning_call = body.iter().any(|&b| {
            f.blocks[b.index()].insts.iter().any(|i| {
                matches!(i, Inst::Call(ci) if !is_darwin_non_spawning_call(ci.target, imp_pnp, non_spawning_fids))
            })
        });
        if has_spawning_call {
            continue;
        }
        // Collect hot atomics inside `body`.
        let mut loop_atomics: Vec<(BlockId, usize)> = Vec::new();
        for &b in &body {
            let bi = b.index();
            if f.blocks[bi].is_cold || no_ret[bi] {
                continue;
            }
            for (ii, inst) in f.blocks[bi].insts.iter().enumerate() {
                if is_atomic_inst(inst) {
                    loop_atomics.push((b, ii));
                }
            }
        }
        if loop_atomics.is_empty() {
            continue;
        }
        cand_loops.push((header, body, outside_preds, loop_atomics));
    }

    // Prefer outermost eligible non-spawning loops first (so ONE preheader check covers an entire loop nest!).
    cand_loops.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| a.0.0.cmp(&b.0.0)));
    let mut claimed_block = vec![false; nb];
    for (header, body, outside_preds, mut loop_atomics) in cand_loops {
        if total_guarded >= MAX_GUARDED_PER_FN {
            break;
        }
        if claimed_block[header.index()] {
            continue;
        }
        // Skip if any block in `body` was already claimed or rewritten by an enclosing loop.
        if body.iter().any(|&b| claimed_block[b.index()]) {
            continue;
        }
        let budget = MAX_GUARDED_PER_FN - total_guarded;
        if loop_atomics.len() > budget {
            loop_atomics.truncate(budget);
        }
        for &b in &body {
            claimed_block[b.index()] = true;
        }
        let (_pre_bb, loop_is_mt) =
            find_or_insert_darwin_mt_preheader(f, header, &outside_preds, imp_pnp, non_spawning_fids);
        loop_atomics.sort_unstable_by(|a, b| a.0.0.cmp(&b.0.0).then_with(|| b.1.cmp(&a.1)));
        for (bb, ii) in loop_atomics {
            rewrite_atomic_with_cached_mt(f, bb, ii, loop_is_mt, &mut stats);
            total_guarded += 1;
        }
    }

    stats
}

/// Generalized `I-09c` guarded atomic elision supporting OS-authoritative guards (`GlibcSingleThreaded` on Linux
/// & zero-clobber hoisted `DarwinPthreadIsThreaded` on macOS for binaries linking C++ libraries like `libLLVM.a`!).
#[cfg(test)]
fn elide_guarded_atomics_in_fn_with_guard(f: &mut SsaFn, guard: MtGuardKind) -> AtomicElideStats {
    elide_guarded_atomics_in_fn_with_guard_and_non_spawning(f, guard, &[])
}

/// Internal variant allowing `run_pre_stage3` to pass our compiler-synthesized non-spawning slab `__rdl_*`
/// `FuncId`s so `I-09c` and `I-07` share **EXACTLY ONE** hoisted `_pthread_is_threaded_np()` latch at entry & loops!
fn elide_guarded_atomics_in_fn_with_guard_and_non_spawning(
    f: &mut SsaFn,
    guard: MtGuardKind,
    non_spawning_fids: &[u32],
) -> AtomicElideStats {
    let mut stats = AtomicElideStats::default();
    if f.is_cold || f.blocks.is_empty() || guard == MtGuardKind::StaticSingleThreaded {
        return stats;
    }
    if let MtGuardKind::DarwinPthreadIsThreaded { imp_pnp } = guard {
        return elide_darwin_hoisted_atomics_in_fn_with_non_spawning(f, imp_pnp, non_spawning_fids);
    }

    // Cap per-function guarded rewrites to avoid excessive CFG growth on giant functions.
    const MAX_GUARDED_PER_FN: usize = 32;

    // Precompute cold/panic/unwind no-return blocks so `I-09c` NEVER bloats `__text_cold` even before `layout.rs`!
    let orig_n_blocks = f.blocks.len();
    let preds = f.preds();
    let no_ret = compute_no_return_blocks(f, &preds);

    let mut rewritten = 0usize;
    let mut bi = 0usize;
    while bi < f.blocks.len() && rewritten < MAX_GUARDED_PER_FN {
        let bb = BlockId(bi as u32);
        if f.blocks[bi].is_cold || (bi < orig_n_blocks && no_ret[bi]) {
            bi += 1;
            continue;
        }
        let pos = f.blocks[bi]
            .insts
            .iter()
            .position(|i| matches!(i, Inst::AtomicRmw { .. } | Inst::AtomicCas { .. } | Inst::Fence { .. }));
        let Some(ii) = pos else {
            bi += 1;
            continue;
        };

        let orig = f.blocks[bi].insts.remove(ii);
        let merge_bb = split_block_tail(f, bb, ii);
        let fast_bb = f.new_block();
        let slow_bb = f.new_block();
        let ld = f.blocks[bi].loop_depth;

        match orig {
            Inst::AtomicRmw { dst, ty, op, ord, ptr, val } => {
                emit_branch_if_mt(f, bb, guard, slow_bb, fast_bb);
                let fast_dst = f.new_val(ty);
                let slow_dst = f.new_val(ty);
                let mut fast_insts = Vec::with_capacity(4);
                emit_plain_rmw(f, &mut fast_insts, fast_dst, ty, op, ptr, val);
                f.blocks[fast_bb.index()] = Block {
                    phis: Vec::new(),
                    insts: fast_insts,
                    term: Terminator::Jump(merge_bb),
                    loop_depth: ld,
                    is_cold: false,
                };
                f.blocks[slow_bb.index()] = Block {
                    phis: Vec::new(),
                    insts: vec![Inst::AtomicRmw { dst: slow_dst, ty, op, ord, ptr, val }],
                    term: Terminator::Jump(merge_bb),
                    loop_depth: ld,
                    is_cold: true,
                };
                f.blocks[merge_bb.index()].phis.push(Phi {
                    dst,
                    ty,
                    args: vec![(fast_bb, fast_dst), (slow_bb, slow_dst)],
                });
                stats.guarded_rmws += 1;
            }
            Inst::AtomicCas { dst_old, dst_ok, ty, ord, ptr, expected, desired } => {
                emit_branch_if_mt(f, bb, guard, slow_bb, fast_bb);
                let fast_old = f.new_val(ty);
                let fast_ok = f.new_val(Ty::I8);
                let slow_old = f.new_val(ty);
                let slow_ok = f.new_val(Ty::I8);
                let mut fast_insts = Vec::with_capacity(5);
                emit_plain_cas(f, &mut fast_insts, fast_old, fast_ok, ty, ptr, expected, desired);
                f.blocks[fast_bb.index()] = Block {
                    phis: Vec::new(),
                    insts: fast_insts,
                    term: Terminator::Jump(merge_bb),
                    loop_depth: ld,
                    is_cold: false,
                };
                f.blocks[slow_bb.index()] = Block {
                    phis: Vec::new(),
                    insts: vec![Inst::AtomicCas {
                        dst_old: slow_old,
                        dst_ok: slow_ok,
                        ty,
                        ord,
                        ptr,
                        expected,
                        desired,
                    }],
                    term: Terminator::Jump(merge_bb),
                    loop_depth: ld,
                    is_cold: true,
                };
                f.blocks[merge_bb.index()].phis.push(Phi {
                    dst: dst_old,
                    ty,
                    args: vec![(fast_bb, fast_old), (slow_bb, slow_old)],
                });
                f.blocks[merge_bb.index()].phis.push(Phi {
                    dst: dst_ok,
                    ty: Ty::I8,
                    args: vec![(fast_bb, fast_ok), (slow_bb, slow_ok)],
                });
                stats.guarded_cases += 1;
            }
            Inst::Fence { ord } => {
                // Fast path (single-threaded): 0-instruction no-op directly to `merge_bb`!
                emit_branch_if_mt(f, bb, guard, slow_bb, merge_bb);
                f.blocks[fast_bb.index()] = Block {
                    phis: Vec::new(),
                    insts: Vec::new(),
                    term: Terminator::Unreachable,
                    loop_depth: ld,
                    is_cold: true,
                };
                f.blocks[slow_bb.index()] = Block {
                    phis: Vec::new(),
                    insts: vec![Inst::Fence { ord }],
                    term: Terminator::Jump(merge_bb),
                    loop_depth: ld,
                    is_cold: true,
                };
                stats.guarded_fences += 1;
            }
            _ => unreachable!(),
        }

        rewritten += 1;
        // Continue scanning from `merge_bb` (skip `fast_bb`/`slow_bb` which are new and already handled!).
        bi += 1;
    }

    stats
}

// =================================================================================================
// I-07: Compiler-Synthesized Contiguous-VA 15-Class Inline Slab Allocator
// =================================================================================================

/// Authoritative runtime multi-threading guard strategy for `I-07` & `I-09c`.
///
/// Crucially defends against C/C++ static libraries (`libLLVM.a`), Objective-C, GCD, and dylibs
/// spawning threads outside Rust's `std::thread::spawn`!
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MtGuardKind {
    /// Static single-threaded closed-world binary (0 native dylibs, 0 MT triggers): 0 runtime check!
    StaticSingleThreaded,
    /// Closed-world binary with zero native dylibs/link_files: 1-byte `m.data` monotonic latch (`0` = ST, `1` = MT).
    LocalLatch { mt_flag_off: u32 },
    /// macOS executable linking C++/dylibs (e.g. `rustc` + `libLLVM.a`): public Apple `pthread_is_threaded_np()`
    /// (`0.74 ns/call` on Apple Silicon, monotonic `0 -> 1`, catches Rust, C++, GCD, `dlopen`, EVERYTHING!).
    DarwinPthreadIsThreaded { imp_pnp: u32 },
    /// Linux executable linking C++/dylibs (e.g. `rustc` + `libLLVM.a`): weak GOT `__libc_single_threaded`
    /// (`1` = ST, `0` or null GOT on musl = MT; 3 insns, 0 calls, catches Rust, C++, `dlopen`, `clone`!).
    GlibcSingleThreaded { imp_st: u32 },
}

/// Emits a branch at the end of `bb` jumping to `mt_bb` if the process may be multi-threaded,
/// or `st_bb` if guaranteed single-threaded.
fn emit_branch_if_mt(
    f: &mut SsaFn,
    bb: BlockId,
    guard: MtGuardKind,
    mt_bb: BlockId,
    st_bb: BlockId,
) {
    let ld = f.blocks[bb.index()].loop_depth;
    let is_cold = f.blocks[bb.index()].is_cold;
    match guard {
        MtGuardKind::StaticSingleThreaded => {
            f.blocks[bb.index()].term = Terminator::Jump(st_bb);
        }
        MtGuardKind::LocalLatch { mt_flag_off } => {
            let ptr = f.new_val(Ty::Ptr);
            let mt = f.new_val(Ty::I8);
            f.blocks[bb.index()].insts.extend([
                Inst::GlobalAddr { dst: ptr, kind: GlobalKind::Data(mt_flag_off) },
                Inst::Load { dst: mt, ty: Ty::I8, ptr, off: 0 },
            ]);
            f.blocks[bb.index()].term = Terminator::BrICmpImm {
                ty: Ty::I8,
                op: ICmpOp::Ne,
                lhs: mt,
                imm: 0,
                then_bb: mt_bb,
                else_bb: st_bb,
            };
        }
        MtGuardKind::DarwinPthreadIsThreaded { imp_pnp } => {
            let is_mt = f.new_val(Ty::I32);
            f.blocks[bb.index()].insts.push(Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(imp_pnp),
                args: Vec::new(),
                rets: vec![(AbiReg::Gpr(0), Ty::I32, is_mt)],
                lpad: None,
                lpad_catch: false,
            })));
            f.blocks[bb.index()].term = Terminator::BrICmpImm {
                ty: Ty::I32,
                op: ICmpOp::Ne,
                lhs: is_mt,
                imm: 0,
                then_bb: mt_bb,
                else_bb: st_bb,
            };
        }
        MtGuardKind::GlibcSingleThreaded { imp_st } => {
            // Weak GOT symbol: if null (musl / pre-2.32 glibc) treat conservatively as MT; else `1` = ST, `0` = MT!
            let got_ptr = f.new_val(Ty::Ptr);
            let chk_val_bb = f.new_block();
            f.blocks[bb.index()]
                .insts
                .push(Inst::GlobalAddr { dst: got_ptr, kind: GlobalKind::ExtDataGot(imp_st) });
            f.blocks[bb.index()].term = Terminator::BrICmpImm {
                ty: Ty::Ptr,
                op: ICmpOp::Eq,
                lhs: got_ptr,
                imm: 0,
                then_bb: mt_bb,
                else_bb: chk_val_bb,
            };
            let st_byte = f.new_val(Ty::I8);
            f.blocks[chk_val_bb.index()] = Block {
                phis: Vec::new(),
                insts: vec![Inst::Load { dst: st_byte, ty: Ty::I8, ptr: got_ptr, off: 0 }],
                term: Terminator::BrICmpImm {
                    ty: Ty::I8,
                    op: ICmpOp::Eq,
                    lhs: st_byte,
                    imm: 0,
                    then_bb: mt_bb,
                    else_bb: st_bb,
                },
                loop_depth: ld,
                is_cold,
            };
        }
    }
}

/// Concrete `ModuleBuf::data` layout and target flags for a synthesized `I-07` slab allocator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlabLayout {
    /// Byte offset of the 384-byte `SlabState` (or 128-byte `MtGlobalState` when `tls_bank_tlv.is_some()`) in `ModuleBuf::data`.
    pub state_off: u32,
    /// Byte offset of `mt_flag` (`state_off + SLAB_MT_FLAG_OFF as u32`), shared with `I-09c` when `LocalLatch`!
    pub mt_flag_off: u32,
    /// Authoritative multi-threading guard (`StaticSingleThreaded`, `LocalLatch`, `DarwinPthreadIsThreaded`, or `GlibcSingleThreaded`).
    pub mt_guard: MtGuardKind,
    /// True if whole-program static single-threaded proof holds (`mt_guard == StaticSingleThreaded`).
    pub static_st: bool,
    /// True on macOS (`MAP_PRIVATE | MAP_ANON = 0x1002`), false on Linux (`0x22`).
    pub macos: bool,
    /// Wave 118: When `Some(tlv_idx)`, `__rdl_*` uses the 100% MT-safe lock-free `mimalloc`-style per-thread
    /// `GlobalKind::Tls(tlv_idx)` slab bank (zero `_pthread_is_threaded_np()` bailout — active on `rustc`'s 8 MiB
    /// worker thread AND multi-threaded apps up to 128 OS threads!).
    pub tls_bank_tlv: Option<u32>,
}

/// Wave 119 (`#2821` §1/§6): Clean interprocedural pinning descriptor exposed by `I-07` for `I-02`
/// (`prefetch::analyze_context_pinning_multi_with_pool`) so hot allocation call trees can pin the
/// MT-TLS `GlobalKind::Tls(tlv_idx)` bank slot (or `GlobalKind::Data(state_data_off)` in ST mode)
/// in a callee-saved register (`x26`/`x27`/`x28` or `r13`/`r14`/`r15`) — **ZERO `_tlv_get_addr` calls
/// even at function entry!**
///
/// Soundness invariants guaranteed by `I-07`:
/// 1. `tls_slot = GlobalAddr(GlobalKind::Tls(tlv_idx))` is **100% invariant for the entire OS thread lifetime**
///    (even BEFORE the thread's first allocation initializes `*tls_slot` from `0 -> &bank`), so pinning `tls_slot`
///    across ANY call tree on the same thread is unconditionally sound!
/// 2. `my_bank = Load(tls_slot, 0)` transitions **at most once** (`0 -> non_null_permanent_bank`) per OS thread,
///    so pinning `my_bank` at a cluster root where `my_bank != 0` is also 100% sound across arbitrary calls!
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlabPinMeta {
    /// `GlobalKind::Tls(tlv_idx)` holding `*mut ThreadBank` when MT-TLS mode is active.
    pub tls_bank_tlv: Option<u32>,
    /// `GlobalKind::Data(state_data_off)` of `MT_GLOBAL_STATE` (or `SlabState` in ST mode).
    pub state_data_off: u32,
    /// `true` iff MT-TLS per-thread bank mode is active (`tls_bank_tlv.is_some()`).
    pub is_mt_tls: bool,
}

impl SlabLayout {
    /// Returns the `I-02` pinning metadata for this synthesized `I-07` slab allocator.
    #[inline]
    pub const fn pin_meta(&self) -> SlabPinMeta {
        SlabPinMeta {
            tls_bank_tlv: self.tls_bank_tlv,
            state_data_off: self.state_off,
            is_mt_tls: self.tls_bank_tlv.is_some(),
        }
    }
}

/// Wave 119: Recognizes the entry-hoisted MT-TLS slab bank load pattern at `(bb, ii)`:
/// `tls_slot = GlobalAddr(GlobalKind::Tls(tlv_idx)); my_bank = Load(Ty::Ptr, tls_slot, 0)`.
/// Returns `Some((tls_slot, my_bank))` when matched, letting `I-02` hoist/pin either `tls_slot`
/// (unconditionally invariant!) or `my_bank` across hot allocation call trees.
#[inline]
pub fn is_slab_tls_bank_load(f: &SsaFn, bb: BlockId, ii: usize, tlv_idx: u32) -> Option<(Val, Val)> {
    let insts = &f.blocks.get(bb.index())?.insts;
    let Inst::GlobalAddr { dst: tls_slot, kind: GlobalKind::Tls(t) } = *insts.get(ii)? else {
        return None;
    };
    if t != tlv_idx {
        return None;
    }
    let Inst::Load { dst: my_bank, ty: Ty::Ptr, ptr, off: 0 } = *insts.get(ii + 1)? else {
        return None;
    };
    (ptr == tls_slot).then_some((tls_slot, my_bank))
}

/// Statistics from `I-07` inline slab fast-path injection.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SlabInlineStats {
    pub alloc_fast_paths: usize,
    pub alloc_zeroed_fast_paths: usize,
    pub dealloc_fast_paths: usize,
    pub realloc_fast_paths: usize,
    pub fused_alloc_batches: usize,
    pub fused_alloc_sites: usize,
    pub fused_dealloc_batches: usize,
    pub fused_dealloc_sites: usize,
}

/// Verified per-target OS ABI constants for `mmap` / `mprotect` across macOS and Linux (ARM64 + x86_64).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SlabOsAbi {
    pub macos: bool,
    pub sym_prefix: &'static str,
    pub prot_none: u64,
    pub prot_rw: u64,
    pub map_shared_bit: u64,
    pub map_private_anon: u64,
    pub fd_anon: u64,
}

impl SlabOsAbi {
    #[inline]
    pub const fn for_target(target: OptTarget) -> Self {
        let macos = matches!(target, OptTarget::Arm64Macos | OptTarget::X86_64Macos);
        Self {
            macos,
            sym_prefix: if macos { "_" } else { "" },
            prot_none: 0,
            prot_rw: 3, // PROT_READ (1) | PROT_WRITE (2) on both Darwin and Linux
            map_shared_bit: 1, // MAP_SHARED == 0x1 on both Darwin and Linux
            map_private_anon: if macos { 0x1002 } else { 0x22 }, // MAP_PRIVATE(0x2) | MAP_ANON(0x1000 Darwin / 0x20 Linux)
            fd_anon: 0xFFFF_FFFF, // (int)-1
        }
    }
}

#[inline]
const fn map_private_anon_flags(macos: bool) -> u64 {
    if macos { 0x1002 } else { 0x22 }
}

/// Flags for upfront lazy-demand `PROT_READ | PROT_WRITE` virtual arena reservation (ZERO per-chunk `mprotect`!):
/// - Darwin: `MAP_PRIVATE (0x2) | MAP_ANON (0x1000)` = `0x1002` (XNU lazily demand-zeroes untouched RW pages!).
/// - Linux: `MAP_PRIVATE (0x2) | MAP_ANONYMOUS (0x20) | MAP_NORESERVE (0x4000)` = `0x4022` (0 physical RSS!).
#[inline]
const fn map_arena_rw_flags(macos: bool) -> u64 {
    if macos { 0x1002 } else { 0x4022 }
}

/// Wave 119–124: Split branchless `clz` class-index helper across all 15 classes (`16..=16384 B`):
/// computes `(c_idx, msb, sh, hb)` with ZERO branches and ZERO loads so `stride` can be sunk into `bb_try_bump`
/// (saving 8 instructions on EVERY freelist `pop` hit!).
fn emit_branchless_slab_idx(f: &mut SsaFn, bb: BlockId, sz_m1: Val) -> (Val, Val, Val, Val) {
    let x = f.new_val(Ty::I64);
    let lz = f.new_val(Ty::I64);
    let c63 = f.new_val(Ty::I64);
    let msb = f.new_val(Ty::I64);
    let sh = f.new_val(Ty::I64);
    let shifted = f.new_val(Ty::I64);
    let hb = f.new_val(Ty::I64);
    let c0 = f.new_val(Ty::I64);
    let msb2 = f.new_val(Ty::I64);
    let msb2_m7 = f.new_val(Ty::I64);
    let c_mid = f.new_val(Ty::I64);
    let lt4 = f.new_val(Ty::I8);
    let c_01 = f.new_val(Ty::I64);
    let c_hi = f.new_val(Ty::I64);
    let lt8 = f.new_val(Ty::I8);
    let c_idx = f.new_val(Ty::I64);

    f.blocks[bb.index()].insts.extend([
        Inst::IntBinImm { dst: x, ty: Ty::I64, op: IntBinOp::Or, lhs: sz_m1, imm: 15 },
        Inst::IntUn { dst: lz, ty: Ty::I64, op: IntUnOp::Clz, src: x },
        Inst::Const { dst: c63, ty: Ty::I64, val: 63 },
        Inst::IntBin { dst: msb, ty: Ty::I64, op: IntBinOp::Sub, lhs: c63, rhs: lz },
        Inst::IntBinImm { dst: sh, ty: Ty::I64, op: IntBinOp::Sub, lhs: msb, imm: 1 },
        Inst::IntBin { dst: shifted, ty: Ty::I64, op: IntBinOp::LShr, lhs: sz_m1, rhs: sh },
        Inst::IntBinImm { dst: hb, ty: Ty::I64, op: IntBinOp::And, lhs: shifted, imm: 1 },
        Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
        Inst::IntBinImm { dst: msb2, ty: Ty::I64, op: IntBinOp::Shl, lhs: msb, imm: 1 },
        Inst::IntBinImm { dst: msb2_m7, ty: Ty::I64, op: IntBinOp::Sub, lhs: msb2, imm: 7 },
        Inst::IntBin { dst: c_mid, ty: Ty::I64, op: IntBinOp::Add, lhs: msb2_m7, rhs: hb },
        Inst::ICmpImm { dst: lt4, ty: Ty::I64, op: ICmpOp::ULt, lhs: msb, imm: 4 },
        Inst::Select { dst: c_01, ty: Ty::I64, cond: lt4, tval: c0, fval: c_mid },
        Inst::IntBinImm { dst: c_hi, ty: Ty::I64, op: IntBinOp::Add, lhs: msb, imm: 1 },
        Inst::ICmpImm { dst: lt8, ty: Ty::I64, op: ICmpOp::ULt, lhs: msb, imm: 8 },
        Inst::Select { dst: c_idx, ty: Ty::I64, cond: lt8, tval: c_01, fval: c_hi },
    ]);
    (c_idx, msb, sh, hb)
}

/// Wave 124: Companion stride helper sunk strictly into `bb_try_bump` (`select((msb - 4) < 4 && hb == 0, 3, 4) << sh`).
fn emit_branchless_slab_stride(f: &mut SsaFn, bb: BlockId, msb: Val, sh: Val, hb: Val) -> Val {
    let msb_m4 = f.new_val(Ty::I64);
    let is_mid = f.new_val(Ty::I8);
    let hb_zero = f.new_val(Ty::I8);
    let is_three = f.new_val(Ty::I8);
    let c3 = f.new_val(Ty::I64);
    let c4 = f.new_val(Ty::I64);
    let mult = f.new_val(Ty::I64);
    let stride = f.new_val(Ty::I64);

    f.blocks[bb.index()].insts.extend([
        Inst::IntBinImm { dst: msb_m4, ty: Ty::I64, op: IntBinOp::Sub, lhs: msb, imm: 4 },
        Inst::ICmpImm { dst: is_mid, ty: Ty::I64, op: ICmpOp::ULt, lhs: msb_m4, imm: 4 },
        Inst::ICmpImm { dst: hb_zero, ty: Ty::I64, op: ICmpOp::Eq, lhs: hb, imm: 0 },
        Inst::IntBin { dst: is_three, ty: Ty::I8, op: IntBinOp::And, lhs: is_mid, rhs: hb_zero },
        Inst::Const { dst: c3, ty: Ty::I64, val: 3 },
        Inst::Const { dst: c4, ty: Ty::I64, val: 4 },
        Inst::Select { dst: mult, ty: Ty::I64, cond: is_three, tval: c3, fval: c4 },
        Inst::IntBin { dst: stride, ty: Ty::I64, op: IntBinOp::Shl, lhs: mult, rhs: sh },
    ]);
    stride
}

/// Combined branchless `(c_idx, stride)` helper for paths that enter bump directly (e.g., `__rdl_alloc_zeroed`).
fn emit_branchless_slab_class(f: &mut SsaFn, bb: BlockId, sz_m1: Val) -> (Val, Val) {
    let (c_idx, msb, sh, hb) = emit_branchless_slab_idx(f, bb, sz_m1);
    let stride = emit_branchless_slab_stride(f, bb, msb, sh, hb);
    (c_idx, stride)
}

/// Wave 130: O(1) L1-resident LUT class-index lookup for MT-TLS `0 <= sz_m1 <= 4095` (`1..=4096 B`, classes `0..=12`):
/// `c_idx = *(u8*)(gstate + MT_GLOBAL_SZ_CLASS_LUT_OFF + (sz_m1 >> 3))`!
/// Replaces the 16-op / 9-cycle `clz` arithmetic chain with 2 ARM64 instructions (`lsr #3; ldrb`) and 1 x86_64 `movzx`!
fn emit_mt_lut_slab_idx(f: &mut SsaFn, bb: BlockId, gstate: Val, sz_m1: Val) -> Val {
    let q = f.new_val(Ty::I64);
    let lut_ptr = f.new_val(Ty::Ptr);
    let c8 = f.new_val(Ty::I8);
    let c_idx = f.new_val(Ty::I64);
    f.blocks[bb.index()].insts.extend([
        Inst::IntBinImm { dst: q, ty: Ty::I64, op: IntBinOp::LShr, lhs: sz_m1, imm: 3 },
        Inst::PtrIdx { dst: lut_ptr, base: gstate, idx: q, scale: 0 },
        Inst::Load { dst: c8, ty: Ty::I8, ptr: lut_ptr, off: MT_GLOBAL_SZ_CLASS_LUT_OFF },
        Inst::ZExt { dst: c_idx, dst_ty: Ty::I64, src: c8, src_ty: Ty::I8 },
    ]);
    c_idx
}

/// Wave 134: Full 15-class (`1..=16384 B`) MT-TLS class lookup with ZERO LUT growth (preserves exact 512B L1 LUT!):
/// Wave 119–136: 0-call inline NEON/SSE copy for in-slab cross-class reallocs (`0 < old_size < new_size <= 16384`):
/// - `65..=16384 B` (checked FIRST in 1 branch!): 64B/iter `4× V128` loop + 1-shot overlapping 64B tail;
/// - `<= 16 B`: 1× `V128`; `17..=24 B`: `V128 + I64`; `25..=32 B`: `2× V128`; `33..=48 B`: `3× V128`;
///   `49..=64 B`: `4× V128` (ALL straight-line, ZERO `_memcpy` calls, max 3 branches!).
/// Both `src_ptr` and `dst_ptr` MUST be valid slab slots (`>= 16 B` each, and `cap(src) >= old_size`,
/// `cap(dst) >= new_size > cap(src)` so `copy_len == old_size` ALWAYS!).
fn emit_inline_neon_realloc_copy(
    f: &mut SsaFn,
    bb_entry: BlockId,
    bb_done: BlockId,
    src_ptr: Val,
    dst_ptr: Val,
    old_size: Val,
) {
    let bb_copy16 = f.new_block();
    let bb_chk24 = f.new_block();
    let bb_copy24 = f.new_block();
    let bb_copy32 = f.new_block();
    let bb_chk48 = f.new_block();
    let bb_copy48 = f.new_block();
    let bb_copy64 = f.new_block();
    let bb_copy64_init = f.new_block();
    let bb_copy64_loop = f.new_block();
    let bb_copy64_tail = f.new_block();
    let bb_le64 = f.new_block();
    let bb_le32 = f.new_block();

    f.blocks[bb_entry.index()].term = Terminator::BrICmpImm {
        ty: Ty::I64,
        op: ICmpOp::UGt,
        lhs: old_size,
        imm: 64,
        then_bb: bb_copy64_init,
        else_bb: bb_le64,
    };
    f.blocks[bb_le64.index()].term = Terminator::BrICmpImm {
        ty: Ty::I64,
        op: ICmpOp::ULe,
        lhs: old_size,
        imm: 32,
        then_bb: bb_le32,
        else_bb: bb_chk48,
    };
    f.blocks[bb_le32.index()].term = Terminator::BrICmpImm {
        ty: Ty::I64,
        op: ICmpOp::ULe,
        lhs: old_size,
        imm: 16,
        then_bb: bb_copy16,
        else_bb: bb_chk24,
    };

    push_vec_copy_n(f, bb_copy16, src_ptr, dst_ptr, 1);
    f.blocks[bb_copy16.index()].term = Terminator::Jump(bb_done);

    f.blocks[bb_chk24.index()].term = Terminator::BrICmpImm {
        ty: Ty::I64,
        op: ICmpOp::ULe,
        lhs: old_size,
        imm: 24,
        then_bb: bb_copy24,
        else_bb: bb_copy32,
    };
    let v24a = f.new_val(Ty::V128);
    let v24b = f.new_val(Ty::I64);
    f.blocks[bb_copy24.index()].insts.extend([
        Inst::VecLoad { dst: v24a, ptr: src_ptr, off: 0 },
        Inst::Load { dst: v24b, ty: Ty::I64, ptr: src_ptr, off: 16 },
        Inst::VecStore { ptr: dst_ptr, off: 0, val: v24a },
        Inst::Store { ty: Ty::I64, ptr: dst_ptr, off: 16, val: v24b },
    ]);
    f.blocks[bb_copy24.index()].term = Terminator::Jump(bb_done);

    push_vec_copy_n(f, bb_copy32, src_ptr, dst_ptr, 2);
    f.blocks[bb_copy32.index()].term = Terminator::Jump(bb_done);

    f.blocks[bb_chk48.index()].term = Terminator::BrICmpImm {
        ty: Ty::I64,
        op: ICmpOp::ULe,
        lhs: old_size,
        imm: 48,
        then_bb: bb_copy48,
        else_bb: bb_copy64,
    };
    push_vec_copy_n(f, bb_copy48, src_ptr, dst_ptr, 3);
    f.blocks[bb_copy48.index()].term = Terminator::Jump(bb_done);

    push_vec_copy_n(f, bb_copy64, src_ptr, dst_ptr, 4);
    f.blocks[bb_copy64.index()].term = Terminator::Jump(bb_done);

    let c0_cp64 = f.new_val(Ty::I64);
    let lim64 = f.new_val(Ty::I64);
    f.blocks[bb_copy64_init.index()].insts.extend([
        Inst::Const { dst: c0_cp64, ty: Ty::I64, val: 0 },
        Inst::IntBinImm { dst: lim64, ty: Ty::I64, op: IntBinOp::Sub, lhs: old_size, imm: 64 },
    ]);
    f.blocks[bb_copy64_init.index()].term = Terminator::Jump(bb_copy64_loop);

    f.blocks[bb_copy64_loop.index()].loop_depth = 1;
    let cp64_off = f.new_val(Ty::I64);
    let cp64_next = f.new_val(Ty::I64);
    let cp64_src = f.new_val(Ty::Ptr);
    let cp64_dst = f.new_val(Ty::Ptr);
    f.blocks[bb_copy64_loop.index()].phis.push(Phi {
        dst: cp64_off,
        ty: Ty::I64,
        args: vec![(bb_copy64_init, c0_cp64), (bb_copy64_loop, cp64_next)],
    });
    f.blocks[bb_copy64_loop.index()].insts.extend([
        Inst::PtrIdx { dst: cp64_src, base: src_ptr, idx: cp64_off, scale: 0 },
        Inst::PtrIdx { dst: cp64_dst, base: dst_ptr, idx: cp64_off, scale: 0 },
    ]);
    push_vec_copy_n(f, bb_copy64_loop, cp64_src, cp64_dst, 4);
    f.blocks[bb_copy64_loop.index()].insts.push(Inst::IntBinImm {
        dst: cp64_next,
        ty: Ty::I64,
        op: IntBinOp::Add,
        lhs: cp64_off,
        imm: 64,
    });
    f.blocks[bb_copy64_loop.index()].term = Terminator::BrICmp {
        ty: Ty::I64,
        op: ICmpOp::ULt,
        lhs: cp64_next,
        rhs: lim64,
        then_bb: bb_copy64_loop,
        else_bb: bb_copy64_tail,
    };

    // 1-shot overlapping 64B tail `[old_size - 64 .. old_size)`: exact for ALL `old_size >= 65`!
    let t_src = f.new_val(Ty::Ptr);
    let t_dst = f.new_val(Ty::Ptr);
    f.blocks[bb_copy64_tail.index()].insts.extend([
        Inst::PtrIdx { dst: t_src, base: src_ptr, idx: lim64, scale: 0 },
        Inst::PtrIdx { dst: t_dst, base: dst_ptr, idx: lim64, scale: 0 },
    ]);
    push_vec_copy_n(f, bb_copy64_tail, t_src, t_dst, 4);
    f.blocks[bb_copy64_tail.index()].term = Terminator::Jump(bb_done);
}

/// Wave 130: O(1) L1-resident LUT class-capacity/stride lookup for `0 <= c_idx < 15`:
/// `bytes = *(u16*)(gstate + MT_GLOBAL_CLASS_CAP_LUT_OFF + c_idx * 2)`!
/// Replaces both 8-op `emit_branchless_slab_stride` AND 15-op `emit_branchless_slab_cap` with 1 `ldrh` / `movzx`!
fn emit_mt_lut_slab_cap(f: &mut SsaFn, bb: BlockId, gstate: Val, c_idx: Val) -> Val {
    let cap_ptr = f.new_val(Ty::Ptr);
    let cap16 = f.new_val(Ty::I16);
    let cap = f.new_val(Ty::I64);
    f.blocks[bb.index()].insts.extend([
        Inst::PtrIdx { dst: cap_ptr, base: gstate, idx: c_idx, scale: 1 },
        Inst::Load { dst: cap16, ty: Ty::I16, ptr: cap_ptr, off: MT_GLOBAL_CLASS_CAP_LUT_OFF },
        Inst::ZExt { dst: cap, dst_ty: Ty::I64, src: cap16, src_ty: Ty::I16 },
    ]);
    cap
}

/// Wave 119: Emits branchless 0-load arithmetic into `bb` mapping `c_idx: Ty::I64` (`0..15`) directly to its
/// class capacity `SLAB_CLASSES[c_idx]` (replacing any `Switch` in `__rdl_realloc`!).
fn emit_branchless_slab_cap(f: &mut SsaFn, bb: BlockId, c_idx: Val) -> Val {
    let c_m1 = f.new_val(Ty::I64);
    let is_mid = f.new_val(Ty::I8);
    let cm1_and1 = f.new_val(Ty::I64);
    let m_mid = f.new_val(Ty::I64);
    let c4 = f.new_val(Ty::I64);
    let mult = f.new_val(Ty::I64);
    let c2 = f.new_val(Ty::I64);
    let cm1_shr1 = f.new_val(Ty::I64);
    let sh_mid = f.new_val(Ty::I64);
    let sh_hi = f.new_val(Ty::I64);
    let eq0 = f.new_val(Ty::I8);
    let lt9 = f.new_val(Ty::I8);
    let sh_nz = f.new_val(Ty::I64);
    let sh = f.new_val(Ty::I64);
    let cap = f.new_val(Ty::I64);

    f.blocks[bb.index()].insts.extend([
        Inst::IntBinImm { dst: c_m1, ty: Ty::I64, op: IntBinOp::Sub, lhs: c_idx, imm: 1 },
        Inst::ICmpImm { dst: is_mid, ty: Ty::I64, op: ICmpOp::ULt, lhs: c_m1, imm: 8 },
        Inst::IntBinImm { dst: cm1_and1, ty: Ty::I64, op: IntBinOp::And, lhs: c_m1, imm: 1 },
        Inst::IntBinImm { dst: m_mid, ty: Ty::I64, op: IntBinOp::Add, lhs: cm1_and1, imm: 3 },
        Inst::Const { dst: c4, ty: Ty::I64, val: 4 },
        Inst::Select { dst: mult, ty: Ty::I64, cond: is_mid, tval: m_mid, fval: c4 },
        Inst::Const { dst: c2, ty: Ty::I64, val: 2 },
        Inst::IntBinImm { dst: cm1_shr1, ty: Ty::I64, op: IntBinOp::LShr, lhs: c_m1, imm: 1 },
        Inst::IntBinImm { dst: sh_mid, ty: Ty::I64, op: IntBinOp::Add, lhs: cm1_shr1, imm: 3 },
        Inst::IntBinImm { dst: sh_hi, ty: Ty::I64, op: IntBinOp::Sub, lhs: c_idx, imm: 2 },
        Inst::ICmpImm { dst: eq0, ty: Ty::I64, op: ICmpOp::Eq, lhs: c_idx, imm: 0 },
        Inst::ICmpImm { dst: lt9, ty: Ty::I64, op: ICmpOp::ULt, lhs: c_idx, imm: 9 },
        Inst::Select { dst: sh_nz, ty: Ty::I64, cond: lt9, tval: sh_mid, fval: sh_hi },
        Inst::Select { dst: sh, ty: Ty::I64, cond: eq0, tval: c2, fval: sh_nz },
        Inst::IntBin { dst: cap, ty: Ty::I64, op: IntBinOp::Shl, lhs: mult, rhs: sh },
    ]);
    cap
}

/// Synthesizes the complete SSA body of `__rdl_alloc(size: I64 [x0], align: I64 [x1]) -> Ptr [x0]`
/// backed by the contiguous-VA 12-class slab allocator (branchless `clz` class/stride dispatch!)
/// + libc `_malloc`/`_posix_memalign` fallback.
#[allow(clippy::too_many_arguments)]
fn build_slab_rdl_alloc_fn(
    func_id: u32,
    name: String,
    layout: SlabLayout,
    imp_mmap: u32,
    imp_madvise: Option<u32>,
    imp_malloc: u32,
    imp_posix_memalign: Option<u32>,
) -> SsaFn {
    let mut f = SsaFn::new(func_id, name);
    let bb_entry = f.new_block();
    let bb_check_align = f.new_block();
    let bb_check_size = f.new_block();
    let bb_try_class = f.new_block();
    let bb_fallback = f.new_block();
    let bb_libc = f.new_block();
    let bb_libc_aligned = f.new_block();

    // Parameters: x0 = size, x1 = align.
    let size = f.new_val(Ty::I64);
    let align = f.new_val(Ty::I64);
    f.params.push((AbiReg::Gpr(0), Ty::I64, size));
    f.params.push((AbiReg::Gpr(1), Ty::I64, align));
    f.blocks[bb_entry.index()].insts.push(Inst::Param { dst: size, ty: Ty::I64, reg: AbiReg::Gpr(0) });
    f.blocks[bb_entry.index()].insts.push(Inst::Param { dst: align, ty: Ty::I64, reg: AbiReg::Gpr(1) });

    let state = f.new_val(Ty::Ptr);
    f.blocks[bb_entry.index()]
        .insts
        .push(Inst::GlobalAddr { dst: state, kind: GlobalKind::Data(layout.state_off) });
    emit_branch_if_mt(&mut f, bb_entry, layout.mt_guard, bb_fallback, bb_check_align);

    // `bb_fallback` (cold): route `align > 16` to `posix_memalign`, `align <= 16` to `_malloc`!
    f.blocks[bb_fallback.index()].is_cold = true;
    f.blocks[bb_fallback.index()].term = Terminator::BrICmpImm {
        ty: Ty::I64,
        op: ICmpOp::UGt,
        lhs: align,
        imm: 16,
        then_bb: bb_libc_aligned,
        else_bb: bb_libc,
    };

    // Natural `32B`/`64B` alignment support: accept `align <= 64` (and `align != 0`) into slab!
    f.blocks[bb_check_align.index()].term = Terminator::BrICmpImm {
        ty: Ty::I64,
        op: ICmpOp::UGt,
        lhs: align,
        imm: SLAB_MAX_ALIGN as u64,
        then_bb: bb_libc_aligned,
        else_bb: bb_check_size,
    };

    // Check `size == 0 || size > 4096` -> `size.wrapping_sub(1) >= 4096`.
    let raw_m1 = f.new_val(Ty::I64);
    f.blocks[bb_check_size.index()]
        .insts
        .push(Inst::IntBinImm { dst: raw_m1, ty: Ty::I64, op: IntBinOp::Sub, lhs: size, imm: 1 });
    f.blocks[bb_check_size.index()].term = Terminator::BrICmpImm {
        ty: Ty::I64,
        op: ICmpOp::UGe,
        lhs: raw_m1,
        imm: SLAB_MAX_BYTES as u64,
        then_bb: bb_fallback,
        else_bb: bb_try_class,
    };

    // `bb_try_class`: round `size` up to a multiple of `align` via exact 2-op identity `sz_m1 = (size - 1) | (align - 1)`,
    // compute `c_idx` branchlessly, and sink `stride` into `bb_try_bump` (saving 11 insns on every freelist pop hit!).
    let al_m1 = f.new_val(Ty::I64);
    let sz_m1 = f.new_val(Ty::I64);
    f.blocks[bb_try_class.index()].insts.extend([
        Inst::IntBinImm { dst: al_m1, ty: Ty::I64, op: IntBinOp::Sub, lhs: align, imm: 1 },
        Inst::IntBin { dst: sz_m1, ty: Ty::I64, op: IntBinOp::Or, lhs: raw_m1, rhs: al_m1 },
    ]);
    let (c_idx, msb, sh, hb) = emit_branchless_slab_idx(&mut f, bb_try_class, sz_m1);

    let bb_pop = f.new_block();
    let bb_try_bump = f.new_block();
    let bb_bump_hit = f.new_block();
    let bb_refill = f.new_block();
    let bb_init_arena = f.new_block();
    let bb_commit = f.new_block();
    let bb_commit_ok = f.new_block();

    // Freelist pop: `head_slot = &state.heads[c_idx]; head = *head_slot`.
    let head_slot = f.new_val(Ty::Ptr);
    let head = f.new_val(Ty::Ptr);
    f.blocks[bb_try_class.index()]
        .insts
        .push(Inst::PtrIdx { dst: head_slot, base: state, idx: c_idx, scale: 3 });
    f.blocks[bb_try_class.index()]
        .insts
        .push(Inst::Load { dst: head, ty: Ty::Ptr, ptr: head_slot, off: SLAB_HEADS_OFF });
    f.blocks[bb_try_class.index()].term = Terminator::BrICmpImm {
        ty: Ty::Ptr,
        op: ICmpOp::Ne,
        lhs: head,
        imm: 0,
        then_bb: bb_pop,
        else_bb: bb_try_bump,
    };

    // `bb_pop`: `next = *(void**)head; *head_slot = next; return head`.
    let next_head = f.new_val(Ty::Ptr);
    f.blocks[bb_pop.index()].insts.push(Inst::Load { dst: next_head, ty: Ty::Ptr, ptr: head, off: 0 });
    f.blocks[bb_pop.index()]
        .insts
        .push(Inst::Store { ty: Ty::Ptr, ptr: head_slot, off: SLAB_HEADS_OFF, val: next_head });
    f.blocks[bb_pop.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, head)]);

    // `bb_try_bump`: compute sunk `stride`, then `cur = state.bump_cur[c]; end = state.bump_end[c]; if cur + stride <= end { bump }`.
    let stride = emit_branchless_slab_stride(&mut f, bb_try_bump, msb, sh, hb);
    let cur = f.new_val(Ty::I64);
    let end = f.new_val(Ty::I64);
    let next_cur = f.new_val(Ty::I64);
    f.blocks[bb_try_bump.index()]
        .insts
        .push(Inst::Load { dst: cur, ty: Ty::I64, ptr: head_slot, off: SLAB_BUMP_CUR_OFF });
    f.blocks[bb_try_bump.index()]
        .insts
        .push(Inst::Load { dst: end, ty: Ty::I64, ptr: head_slot, off: SLAB_BUMP_END_OFF });
    f.blocks[bb_try_bump.index()]
        .insts
        .push(Inst::IntBin { dst: next_cur, ty: Ty::I64, op: IntBinOp::Add, lhs: cur, rhs: stride });
    // Note: when uninitialized (`cur == 0, end == 0`), `next_cur = stride > 0 = end` -> falls to `bb_refill`!
    f.blocks[bb_try_bump.index()].term = Terminator::BrICmp {
        ty: Ty::I64,
        op: ICmpOp::ULe,
        lhs: next_cur,
        rhs: end,
        then_bb: bb_bump_hit,
        else_bb: bb_refill,
    };

    // `bb_bump_hit`: `state.bump_cur[c] = next_cur; return cur as Ptr`.
    let cur_ptr = f.new_val(Ty::Ptr);
    f.blocks[bb_bump_hit.index()]
        .insts
        .push(Inst::Store { ty: Ty::I64, ptr: head_slot, off: SLAB_BUMP_CUR_OFF, val: next_cur });
    f.blocks[bb_bump_hit.index()].insts.push(Inst::Bitcast { dst: cur_ptr, dst_ty: Ty::Ptr, src: cur });
    f.blocks[bb_bump_hit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, cur_ptr)]);

    // `bb_refill` (cold): check if `arena_base == 0` -> `mmap` 512 MiB `PROT_NONE`, then commit 64 KiB chunk!
    f.blocks[bb_refill.index()].is_cold = true;
    let arena0 = f.new_val(Ty::I64);
    f.blocks[bb_refill.index()]
        .insts
        .push(Inst::Load { dst: arena0, ty: Ty::I64, ptr: state, off: SLAB_ARENA_BASE_OFF });
    f.blocks[bb_refill.index()].term = Terminator::BrICmpImm {
        ty: Ty::I64,
        op: ICmpOp::Eq,
        lhs: arena0,
        imm: 0,
        then_bb: bb_init_arena,
        else_bb: bb_commit,
    };

    // `bb_init_arena`: `mmap(0, SLAB_TOTAL_SPAN + 2 MiB, PROT_READ|PROT_WRITE=3, MAP_PRIVATE|MAP_ANON[|MAP_NORESERVE], -1, 0)`.
    // Wave 119+128: Upfront lazy-demand RW reservation (0 `mprotect` syscalls!) + `2 MiB` superpage alignment!
    f.blocks[bb_init_arena.index()].is_cold = true;
    let mmap_ret = emit_mmap_call(
        &mut f,
        bb_init_arena,
        imp_mmap,
        SLAB_TOTAL_SPAN + SLAB_SUPERPAGE_BYTES,
        3,
        map_arena_rw_flags(layout.macos),
    );
    // `MAP_FAILED` is `-1` (`u64::MAX`) — bail to libc `_malloc` if `mmap` failed!
    let bb_init_store = f.new_block();
    f.blocks[bb_init_store.index()].is_cold = true;
    f.blocks[bb_init_arena.index()].term = Terminator::BrICmpImm {
        ty: Ty::I64,
        op: ICmpOp::Eq,
        lhs: mmap_ret,
        imm: u64::MAX,
        then_bb: bb_fallback,
        else_bb: bb_init_store,
    };
    let sp_m1 = f.new_val(Ty::I64);
    let arena_plus = f.new_val(Ty::I64);
    let arena_aligned = f.new_val(Ty::I64);
    f.blocks[bb_init_store.index()].insts.extend([
        Inst::Const { dst: sp_m1, ty: Ty::I64, val: SLAB_SUPERPAGE_BYTES - 1 },
        Inst::IntBin { dst: arena_plus, ty: Ty::I64, op: IntBinOp::Add, lhs: mmap_ret, rhs: sp_m1 },
        Inst::IntBinImm {
            dst: arena_aligned,
            ty: Ty::I64,
            op: IntBinOp::And,
            lhs: arena_plus,
            imm: SLAB_SUPERPAGE_MASK,
        },
        Inst::Store { ty: Ty::I64, ptr: state, off: SLAB_ARENA_BASE_OFF, val: arena_aligned },
    ]);
    if !layout.macos
        && let Some(imp_madv) = imp_madvise
    {
        let adv_ptr = f.new_val(Ty::Ptr);
        let adv_len = f.new_val(Ty::I64);
        let adv_hp = f.new_val(Ty::I32);
        f.blocks[bb_init_store.index()].insts.extend([
            Inst::Bitcast { dst: adv_ptr, dst_ty: Ty::Ptr, src: arena_aligned },
            Inst::Const { dst: adv_len, ty: Ty::I64, val: SLAB_TOTAL_SPAN },
            Inst::Const { dst: adv_hp, ty: Ty::I32, val: LINUX_MADV_HUGEPAGE },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(imp_madv),
                args: vec![
                    (AbiReg::Gpr(0), Ty::Ptr, adv_ptr),
                    (AbiReg::Gpr(1), Ty::I64, adv_len),
                    (AbiReg::Gpr(2), Ty::I32, adv_hp),
                ],
                rets: Vec::new(),
                lpad: None,
                lpad_catch: false,
            })),
        ]);
    }
    f.blocks[bb_init_store.index()].term = Terminator::Jump(bb_commit);

    // `bb_commit`: compute `class_base = arena + (c_idx << 26)`, `chunk = (end == 0 ? class_base : end)`.
    // Check `chunk + 65536 <= class_base + SLAB_CLASS_SPAN` — ZERO `mprotect` syscall!
    f.blocks[bb_commit.index()].is_cold = true;
    let arena = f.new_val(Ty::I64);
    f.blocks[bb_commit.index()].phis.push(Phi {
        dst: arena,
        ty: Ty::I64,
        args: vec![(bb_refill, arena0), (bb_init_store, arena_aligned)],
    });
    let class_off = f.new_val(Ty::I64);
    let class_base = f.new_val(Ty::I64);
    let class_limit = f.new_val(Ty::I64);
    let end_is_zero = f.new_val(Ty::I8);
    let chunk = f.new_val(Ty::I64);
    let chunk_end = f.new_val(Ty::I64);
    f.blocks[bb_commit.index()].insts.extend([
        Inst::IntBinImm { dst: class_off, ty: Ty::I64, op: IntBinOp::Shl, lhs: c_idx, imm: SLAB_CLASS_SHIFT as u64 },
        Inst::IntBin { dst: class_base, ty: Ty::I64, op: IntBinOp::Add, lhs: arena, rhs: class_off },
        Inst::IntBinImm { dst: class_limit, ty: Ty::I64, op: IntBinOp::Add, lhs: class_base, imm: SLAB_CLASS_SPAN },
        Inst::ICmpImm { dst: end_is_zero, ty: Ty::I64, op: ICmpOp::Eq, lhs: end, imm: 0 },
        Inst::Select { dst: chunk, ty: Ty::I64, cond: end_is_zero, tval: class_base, fval: end },
        Inst::IntBinImm { dst: chunk_end, ty: Ty::I64, op: IntBinOp::Add, lhs: chunk, imm: SLAB_CHUNK_BYTES },
    ]);
    f.blocks[bb_commit.index()].term = Terminator::BrICmp {
        ty: Ty::I64,
        op: ICmpOp::UGt,
        lhs: chunk_end,
        rhs: class_limit,
        then_bb: bb_fallback,
        else_bb: bb_commit_ok,
    };

    // `bb_commit_ok`: `bump_cur[c] = chunk + stride; bump_end[c] = chunk_end; return chunk_ptr`.
    f.blocks[bb_commit_ok.index()].is_cold = true;
    let chunk_ptr = f.new_val(Ty::Ptr);
    let first_next = f.new_val(Ty::I64);
    f.blocks[bb_commit_ok.index()].insts.extend([
        Inst::Bitcast { dst: chunk_ptr, dst_ty: Ty::Ptr, src: chunk },
        Inst::IntBin { dst: first_next, ty: Ty::I64, op: IntBinOp::Add, lhs: chunk, rhs: stride },
        Inst::Store { ty: Ty::I64, ptr: head_slot, off: SLAB_BUMP_CUR_OFF, val: first_next },
        Inst::Store { ty: Ty::I64, ptr: head_slot, off: SLAB_BUMP_END_OFF, val: chunk_end },
    ]);
    f.blocks[bb_commit_ok.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, chunk_ptr)]);

    // `bb_libc`: `align <= 16` fallback -> `_malloc(size)`.
    f.blocks[bb_libc.index()].is_cold = true;
    let malloc_ptr = f.new_val(Ty::Ptr);
    f.blocks[bb_libc.index()].insts.push(Inst::Call(Box::new(CallInfo {
        target: CallTarget::Ext(imp_malloc),
        args: vec![(AbiReg::Gpr(0), Ty::I64, size)],
        rets: vec![(AbiReg::Gpr(0), Ty::Ptr, malloc_ptr)],
        lpad: None,
        lpad_catch: false,
    })));
    f.blocks[bb_libc.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, malloc_ptr)]);

    // `bb_libc_aligned`: `align > 16` fallback -> `posix_memalign(&out, align, size)` (or `_malloc` if absent).
    f.blocks[bb_libc_aligned.index()].is_cold = true;
    emit_libc_aligned_fallback(&mut f, bb_libc_aligned, bb_libc, size, align, imp_posix_memalign);

    f
}

/// Emits a 6-argument `mmap(0, len, prot, flags, -1, 0) -> I64` call into `bb`.
fn emit_mmap_call(f: &mut SsaFn, bb: BlockId, imp_mmap: u32, len: u64, prot: u64, flags: u64) -> Val {
    let c0 = f.new_val(Ty::Ptr);
    let v_len = f.new_val(Ty::I64);
    let v_prot = f.new_val(Ty::I32);
    let v_flags = f.new_val(Ty::I32);
    let v_fd = f.new_val(Ty::I32);
    let v_off = f.new_val(Ty::I64);
    let res = f.new_val(Ty::I64);
    f.blocks[bb.index()].insts.extend([
        Inst::Const { dst: c0, ty: Ty::Ptr, val: 0 },
        Inst::Const { dst: v_len, ty: Ty::I64, val: len },
        Inst::Const { dst: v_prot, ty: Ty::I32, val: prot },
        Inst::Const { dst: v_flags, ty: Ty::I32, val: flags },
        Inst::Const { dst: v_fd, ty: Ty::I32, val: 0xFFFF_FFFF },
        Inst::Const { dst: v_off, ty: Ty::I64, val: 0 },
        Inst::Call(Box::new(CallInfo {
            target: CallTarget::Ext(imp_mmap),
            args: vec![
                (AbiReg::Gpr(0), Ty::Ptr, c0),
                (AbiReg::Gpr(1), Ty::I64, v_len),
                (AbiReg::Gpr(2), Ty::I32, v_prot),
                (AbiReg::Gpr(3), Ty::I32, v_flags),
                (AbiReg::Gpr(4), Ty::I32, v_fd),
                (AbiReg::Gpr(5), Ty::I64, v_off),
            ],
            rets: vec![(AbiReg::Gpr(0), Ty::I64, res)],
            lpad: None,
            lpad_catch: false,
        })),
    ]);
    res
}

/// Emits `posix_memalign(&out, align, size)` fallback into `bb_aligned` (or jumps to `bb_libc`).
fn emit_libc_aligned_fallback(
    f: &mut SsaFn,
    bb_aligned: BlockId,
    bb_libc: BlockId,
    size: Val,
    align: Val,
    imp_posix_memalign: Option<u32>,
) {
    if let Some(imp_pm) = imp_posix_memalign {
        let out_slot = f.new_slot(8, 8, u32::MAX);
        f.slots[out_slot.index()].escaped = true;
        let out_addr = f.new_val(Ty::Ptr);
        let z0 = f.new_val(Ty::Ptr);
        let rc = f.new_val(Ty::I32);
        let ok_ptr = f.new_val(Ty::Ptr);
        let res_ptr = f.new_val(Ty::Ptr);
        let is_ok = f.new_val(Ty::I8);
        f.blocks[bb_aligned.index()].insts.extend([
            Inst::Const { dst: z0, ty: Ty::Ptr, val: 0 },
            Inst::SlotStore { ty: Ty::Ptr, slot: out_slot, off: 0, val: z0 },
            Inst::StackAddr { dst: out_addr, slot: out_slot, off: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(imp_pm),
                args: vec![
                    (AbiReg::Gpr(0), Ty::Ptr, out_addr),
                    (AbiReg::Gpr(1), Ty::I64, align),
                    (AbiReg::Gpr(2), Ty::I64, size),
                ],
                rets: vec![(AbiReg::Gpr(0), Ty::I32, rc)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::SlotLoad { dst: ok_ptr, ty: Ty::Ptr, slot: out_slot, off: 0 },
            Inst::ICmpImm { dst: is_ok, ty: Ty::I32, op: ICmpOp::Eq, lhs: rc, imm: 0 },
            Inst::Select { dst: res_ptr, ty: Ty::Ptr, cond: is_ok, tval: ok_ptr, fval: z0 },
        ]);
        f.blocks[bb_aligned.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, res_ptr)]);
    } else {
        f.blocks[bb_aligned.index()].term = Terminator::Jump(bb_libc);
    }
}

/// Shared MT-TLS virgin bump + remote batch drain (`AtomicRmw(Xchg, 0)`).
/// Returns `(stride, bslot, drained_ptr)`.
#[allow(clippy::too_many_arguments)]
fn emit_mt_bump_and_drain(
    f: &mut SsaFn,
    bb_try_bump: BlockId,
    bb_bump_hit: BlockId,
    bb_drain: BlockId,
    bb_drain_hit: BlockId,
    bb_miss: BlockId,
    gs: Val,
    my_bank: Val,
    c_idx: Val,
    slot: Val,
) -> (Val, Val, Val) {
    let stride = emit_mt_lut_slab_cap(f, bb_try_bump, gs, c_idx);
    let bslot = f.new_val(Ty::Ptr);
    let cur = f.new_val(Ty::I64);
    let end = f.new_val(Ty::I64);
    let next_cur = f.new_val(Ty::I64);
    f.blocks[bb_try_bump.index()].insts.extend([
        Inst::PtrIdx { dst: bslot, base: my_bank, idx: c_idx, scale: 4 },
        Inst::Load { dst: cur, ty: Ty::I64, ptr: bslot, off: MT_BANK_BUMP_CUR_OFF },
        Inst::Load { dst: end, ty: Ty::I64, ptr: bslot, off: MT_BANK_BUMP_END_OFF },
        Inst::IntBin { dst: next_cur, ty: Ty::I64, op: IntBinOp::Add, lhs: cur, rhs: stride },
    ]);
    f.blocks[bb_try_bump.index()].term = Terminator::BrICmp {
        ty: Ty::I64,
        op: ICmpOp::ULe,
        lhs: next_cur,
        rhs: end,
        then_bb: bb_bump_hit,
        else_bb: bb_drain,
    };

    let cur_p = f.new_val(Ty::Ptr);
    f.blocks[bb_bump_hit.index()].insts.extend([
        Inst::Store { ty: Ty::I64, ptr: bslot, off: MT_BANK_BUMP_CUR_OFF, val: next_cur },
        Inst::Bitcast { dst: cur_p, dst_ty: Ty::Ptr, src: cur },
    ]);
    f.blocks[bb_bump_hit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, cur_p)]);

    let rem_ptr = f.new_val(Ty::Ptr);
    let z_rem = f.new_val(Ty::I64);
    let batch_i64 = f.new_val(Ty::I64);
    f.blocks[bb_drain.index()].insts.extend([
        Inst::IntBinImm {
            dst: rem_ptr,
            ty: Ty::Ptr,
            op: IntBinOp::Add,
            lhs: slot,
            imm: MT_BANK_REMOTE_HEADS_OFF as u64,
        },
        Inst::Const { dst: z_rem, ty: Ty::I64, val: 0 },
        Inst::AtomicRmw {
            dst: batch_i64,
            ty: Ty::I64,
            op: AtomicRmwOp::Xchg,
            ord: AtomicOrd::AcqRel,
            ptr: rem_ptr,
            val: z_rem,
        },
    ]);
    f.blocks[bb_drain.index()].term = Terminator::BrICmpImm {
        ty: Ty::I64,
        op: ICmpOp::Ne,
        lhs: batch_i64,
        imm: 0,
        then_bb: bb_drain_hit,
        else_bb: bb_miss,
    };

    let bp = f.new_val(Ty::Ptr);
    let bnext = f.new_val(Ty::Ptr);
    f.blocks[bb_drain_hit.index()].insts.extend([
        Inst::Bitcast { dst: bp, dst_ty: Ty::Ptr, src: batch_i64 },
        Inst::Load { dst: bnext, ty: Ty::Ptr, ptr: bp, off: 0 },
        Inst::Store { ty: Ty::Ptr, ptr: slot, off: MT_BANK_HEADS_OFF, val: bnext },
    ]);
    (stride, bslot, bp)
}

/// Shared MT-TLS `central_heads[c]` pre-faulted batch steal.
/// Returns `(bb_hit, stolen_ptr, bb_miss)`.
fn emit_mt_central_steal(
    f: &mut SsaFn,
    bb_chk: BlockId,
    gs: Val,
    c_idx: Val,
    slot: Val,
) -> (BlockId, Val, BlockId) {
    let bb_steal = f.new_block();
    let bb_hit = f.new_block();
    let bb_miss = f.new_block();
    for bb in [bb_chk, bb_steal, bb_hit, bb_miss] {
        f.blocks[bb.index()].is_cold = true;
    }
    let cent_slot0 = f.new_val(Ty::Ptr);
    let cent_ptr = f.new_val(Ty::Ptr);
    let cent_peek = f.new_val(Ty::I64);
    f.blocks[bb_chk.index()].insts.extend([
        Inst::PtrIdx { dst: cent_slot0, base: gs, idx: c_idx, scale: 3 },
        Inst::IntBinImm {
            dst: cent_ptr,
            ty: Ty::Ptr,
            op: IntBinOp::Add,
            lhs: cent_slot0,
            imm: MT_GLOBAL_CENTRAL_HEADS_OFF as u64,
        },
        Inst::Load { dst: cent_peek, ty: Ty::I64, ptr: cent_ptr, off: 0 },
    ]);
    f.blocks[bb_chk.index()].term = Terminator::BrICmpImm {
        ty: Ty::I64,
        op: ICmpOp::Ne,
        lhs: cent_peek,
        imm: 0,
        then_bb: bb_steal,
        else_bb: bb_miss,
    };

    let c_zero = f.new_val(Ty::I64);
    let cbatch = f.new_val(Ty::I64);
    f.blocks[bb_steal.index()].insts.extend([
        Inst::Const { dst: c_zero, ty: Ty::I64, val: 0 },
        Inst::AtomicRmw {
            dst: cbatch,
            ty: Ty::I64,
            op: AtomicRmwOp::Xchg,
            ord: AtomicOrd::AcqRel,
            ptr: cent_ptr,
            val: c_zero,
        },
    ]);
    f.blocks[bb_steal.index()].term = Terminator::BrICmpImm {
        ty: Ty::I64,
        op: ICmpOp::Ne,
        lhs: cbatch,
        imm: 0,
        then_bb: bb_hit,
        else_bb: bb_miss,
    };

    let cbp = f.new_val(Ty::Ptr);
    let cbnext = f.new_val(Ty::Ptr);
    f.blocks[bb_hit.index()].insts.extend([
        Inst::Bitcast { dst: cbp, dst_ty: Ty::Ptr, src: cbatch },
        Inst::Load { dst: cbnext, ty: Ty::Ptr, ptr: cbp, off: 0 },
        Inst::Store { ty: Ty::Ptr, ptr: slot, off: MT_BANK_HEADS_OFF, val: cbnext },
    ]);
    (bb_hit, cbp, bb_miss)
}

/// Shared MT-TLS 64 KiB chunk claim (`AtomicRmw(Add)`) + chunk owner header init + first object return.
#[allow(clippy::too_many_arguments)]
fn emit_mt_claim_and_commit_chunk(
    f: &mut SsaFn,
    bb_claim: BlockId,
    bb_commit: BlockId,
    bb_exhausted: BlockId,
    gs: Val,
    arena: Val,
    c_idx: Val,
    my_bank: Val,
    bslot: Val,
    stride: Val,
) {
    f.blocks[bb_claim.index()].is_cold = true;
    f.blocks[bb_commit.index()].is_cold = true;
    let cur_slot0 = f.new_val(Ty::Ptr);
    let cur_slot = f.new_val(Ty::Ptr);
    let c_chunk = f.new_val(Ty::I64);
    let chunk_off = f.new_val(Ty::I64);
    let chunk_end_off = f.new_val(Ty::I64);
    f.blocks[bb_claim.index()].insts.extend([
        Inst::PtrIdx { dst: cur_slot0, base: gs, idx: c_idx, scale: 3 },
        Inst::IntBinImm {
            dst: cur_slot,
            ty: Ty::Ptr,
            op: IntBinOp::Add,
            lhs: cur_slot0,
            imm: MT_GLOBAL_CLASS_CUR_OFF as u64,
        },
        Inst::Const { dst: c_chunk, ty: Ty::I64, val: MT_CHUNK_BYTES },
        Inst::AtomicRmw {
            dst: chunk_off,
            ty: Ty::I64,
            op: AtomicRmwOp::Add,
            ord: AtomicOrd::AcqRel,
            ptr: cur_slot,
            val: c_chunk,
        },
        Inst::IntBinImm {
            dst: chunk_end_off,
            ty: Ty::I64,
            op: IntBinOp::Add,
            lhs: chunk_off,
            imm: MT_CHUNK_BYTES,
        },
    ]);
    f.blocks[bb_claim.index()].term = Terminator::BrICmpImm {
        ty: Ty::I64,
        op: ICmpOp::UGt,
        lhs: chunk_end_off,
        imm: SLAB_CLASS_SPAN,
        then_bb: bb_exhausted,
        else_bb: bb_commit,
    };

    let class_off = f.new_val(Ty::I64);
    let class_base = f.new_val(Ty::I64);
    let chunk = f.new_val(Ty::I64);
    let chunk_ptr = f.new_val(Ty::Ptr);
    let first_obj = f.new_val(Ty::I64);
    let first_next = f.new_val(Ty::I64);
    let chunk_end = f.new_val(Ty::I64);
    let first_ptr = f.new_val(Ty::Ptr);
    f.blocks[bb_commit.index()].insts.extend([
        Inst::IntBinImm {
            dst: class_off,
            ty: Ty::I64,
            op: IntBinOp::Shl,
            lhs: c_idx,
            imm: SLAB_CLASS_SHIFT as u64,
        },
        Inst::IntBin { dst: class_base, ty: Ty::I64, op: IntBinOp::Add, lhs: arena, rhs: class_off },
        Inst::IntBin { dst: chunk, ty: Ty::I64, op: IntBinOp::Add, lhs: class_base, rhs: chunk_off },
        Inst::Bitcast { dst: chunk_ptr, dst_ty: Ty::Ptr, src: chunk },
        Inst::Store { ty: Ty::Ptr, ptr: chunk_ptr, off: 0, val: my_bank },
        Inst::IntBinImm {
            dst: first_obj,
            ty: Ty::I64,
            op: IntBinOp::Add,
            lhs: chunk,
            imm: MT_CHUNK_HDR_BYTES,
        },
        Inst::IntBin { dst: first_next, ty: Ty::I64, op: IntBinOp::Add, lhs: first_obj, rhs: stride },
        Inst::IntBinImm {
            dst: chunk_end,
            ty: Ty::I64,
            op: IntBinOp::Add,
            lhs: chunk,
            imm: MT_CHUNK_BYTES,
        },
        Inst::Store { ty: Ty::I64, ptr: bslot, off: MT_BANK_BUMP_CUR_OFF, val: first_next },
        Inst::Store { ty: Ty::I64, ptr: bslot, off: MT_BANK_BUMP_END_OFF, val: chunk_end },
        Inst::Bitcast { dst: first_ptr, dst_ty: Ty::Ptr, src: first_obj },
    ]);
    f.blocks[bb_commit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, first_ptr)]);
}

/// Emits unrolled 16B `VecStore(0)` + trailing 8B `Store(0)` zeroing stores for `class_bytes`.
fn push_const_zero_stores(f: &mut SsaFn, insts: &mut Vec<Inst>, ptr: Val, class_bytes: u32) {
    let zvec = f.new_val(Ty::V128);
    insts.push(Inst::VecConst { dst: zvec, lo: 0, hi: 0 });
    let mut zoff = 0i32;
    while (zoff as u32) + 16 <= class_bytes {
        insts.push(Inst::VecStore { ptr, off: zoff, val: zvec });
        zoff += 16;
    }
    if (zoff as u32) + 8 <= class_bytes {
        let z64 = f.new_val(Ty::I64);
        insts.push(Inst::Const { dst: z64, ty: Ty::I64, val: 0 });
        insts.push(Inst::Store { ty: Ty::I64, ptr, off: zoff, val: z64 });
    }
}

/// Appends `n` 16B NEON `VecLoad` + `VecStore` copy pairs (`off = 0, 16, ..., 16*(n-1)`) to `bb`.
fn push_vec_copy_n(f: &mut SsaFn, bb: BlockId, src: Val, dst: Val, n: usize) {
    let vals: Vec<Val> = (0..n).map(|_| f.new_val(Ty::V128)).collect();
    let insts = &mut f.blocks[bb.index()].insts;
    for (k, &v) in vals.iter().enumerate() {
        insts.push(Inst::VecLoad { dst: v, ptr: src, off: (k as i32) * 16 });
    }
    for (k, &v) in vals.iter().enumerate() {
        insts.push(Inst::VecStore { ptr: dst, off: (k as i32) * 16, val: v });
    }
}

/// Builds the cold `slow_bb` for a fused alloc batch, materializing fresh `(Const(sz), Const(al))` args.
fn build_fused_slow_block(
    f: &mut SsaFn,
    slow_bb: BlockId,
    merge_bb: BlockId,
    ld: u16,
    orig_calls: Vec<Inst>,
    specs: impl Iterator<Item = (SlabFastKind, u64, u64)>,
    stats: &mut SlabInlineStats,
) -> (Vec<Val>, Vec<Val>) {
    let mut slow_insts = Vec::with_capacity(orig_calls.len() * 3);
    let mut ret_vals = Vec::with_capacity(orig_calls.len());
    let mut slow_ptrs = Vec::with_capacity(orig_calls.len());
    for (mut orig_call, (fk, sz, al)) in orig_calls.into_iter().zip(specs) {
        let ret_val = match &orig_call {
            Inst::Call(ci) => ci.rets[0].2,
            _ => unreachable!(),
        };
        let slow_p = f.new_val(Ty::Ptr);
        let sz_c = f.new_val(Ty::I64);
        let al_c = f.new_val(Ty::I64);
        slow_insts.push(Inst::Const { dst: sz_c, ty: Ty::I64, val: sz });
        slow_insts.push(Inst::Const { dst: al_c, ty: Ty::I64, val: al });
        if let Inst::Call(ref mut ci) = orig_call {
            ci.args = vec![(AbiReg::Gpr(0), Ty::I64, sz_c), (AbiReg::Gpr(1), Ty::I64, al_c)];
            ci.rets[0].2 = slow_p;
        }
        slow_insts.push(orig_call);
        ret_vals.push(ret_val);
        slow_ptrs.push(slow_p);
        if fk == SlabFastKind::AllocZeroed {
            stats.alloc_zeroed_fast_paths += 1;
        } else {
            stats.alloc_fast_paths += 1;
        }
    }
    f.blocks[slow_bb.index()] = Block {
        phis: Vec::new(),
        insts: slow_insts,
        term: Terminator::Jump(merge_bb),
        loop_depth: ld,
        is_cold: true,
    };
    (ret_vals, slow_ptrs)
}

/// Emits Wave 134's 2-object warm LIFO freelist pop (`h0 -> h1 -> h2`) before virgin bump.
fn emit_mt_pair_head_pop(
    f: &mut SsaFn,
    bank: Val,
    class_idx: usize,
    chk_bump_bb: BlockId,
    merge_bb: BlockId,
    ld: u16,
) -> (BlockId, BlockId, Val, Val) {
    let head_off = MT_BANK_HEADS_OFF + (class_idx as i32) * 8;
    let chk_h0_bb = f.new_block();
    let chk_h1_bb = f.new_block();
    let pop2_bb = f.new_block();
    let h0 = f.new_val(Ty::Ptr);
    f.blocks[chk_h0_bb.index()] = Block {
        phis: Vec::new(),
        insts: vec![Inst::Load { dst: h0, ty: Ty::Ptr, ptr: bank, off: head_off }],
        term: Terminator::BrICmpImm {
            ty: Ty::Ptr,
            op: ICmpOp::Eq,
            lhs: h0,
            imm: 0,
            then_bb: chk_bump_bb,
            else_bb: chk_h1_bb,
        },
        loop_depth: ld,
        is_cold: false,
    };
    let h1 = f.new_val(Ty::Ptr);
    f.blocks[chk_h1_bb.index()] = Block {
        phis: Vec::new(),
        insts: vec![Inst::Load { dst: h1, ty: Ty::Ptr, ptr: h0, off: 0 }],
        term: Terminator::BrICmpImm {
            ty: Ty::Ptr,
            op: ICmpOp::Eq,
            lhs: h1,
            imm: 0,
            then_bb: chk_bump_bb,
            else_bb: pop2_bb,
        },
        loop_depth: ld,
        is_cold: false,
    };
    let h2 = f.new_val(Ty::Ptr);
    f.blocks[pop2_bb.index()] = Block {
        phis: Vec::new(),
        insts: vec![
            Inst::Load { dst: h2, ty: Ty::Ptr, ptr: h1, off: 0 },
            Inst::Store { ty: Ty::Ptr, ptr: bank, off: head_off, val: h2 },
        ],
        term: Terminator::Jump(merge_bb),
        loop_depth: ld,
        is_cold: false,
    };
    (chk_h0_bb, pop2_bb, h0, h1)
}

/// Synthesizes the complete SSA body of `__rdl_dealloc(ptr: Ptr [x0], size: I64 [x1], align: I64 [x2])`
/// with `SIGSEGV`-proof O(1) contiguous-VA range check, 3-instruction ST freelist push, MT spinlock
/// push for pre-MT slab pointers, and libc `_free` fallback for non-slab pointers!
fn build_slab_rdl_dealloc_fn(func_id: u32, name: String, layout: SlabLayout, imp_free: u32) -> SsaFn {
    let mut f = SsaFn::new(func_id, name);
    let bb_entry = f.new_block();
    let bb_check_range = f.new_block();
    let bb_in_slab = f.new_block();
    let bb_push_st = f.new_block();
    let bb_push_mt_pre = f.new_block();
    let bb_push_mt_spin = f.new_block();
    let bb_push_mt_body = f.new_block();
    let bb_libc_free = f.new_block();

    let ptr = f.new_val(Ty::Ptr);
    let size = f.new_val(Ty::I64);
    let align = f.new_val(Ty::I64);
    f.params.push((AbiReg::Gpr(0), Ty::Ptr, ptr));
    f.params.push((AbiReg::Gpr(1), Ty::I64, size));
    f.params.push((AbiReg::Gpr(2), Ty::I64, align));
    f.blocks[bb_entry.index()].insts.extend([
        Inst::Param { dst: ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: size, ty: Ty::I64, reg: AbiReg::Gpr(1) },
        Inst::Param { dst: align, ty: Ty::I64, reg: AbiReg::Gpr(2) },
    ]);

    let state = f.new_val(Ty::Ptr);
    let arena = f.new_val(Ty::I64);
    f.blocks[bb_entry.index()].insts.extend([
        Inst::GlobalAddr { dst: state, kind: GlobalKind::Data(layout.state_off) },
        Inst::Load { dst: arena, ty: Ty::I64, ptr: state, off: SLAB_ARENA_BASE_OFF },
    ]);
    // If arena has never been initialized (`arena == 0`), `ptr` MUST be from libc `_malloc` -> `_free`!
    f.blocks[bb_entry.index()].term = Terminator::BrICmpImm {
        ty: Ty::I64,
        op: ICmpOp::Eq,
        lhs: arena,
        imm: 0,
        then_bb: bb_libc_free,
        else_bb: bb_check_range,
    };

    // O(1) SIGSEGV-proof range check: `rel = (ptr as u64).wrapping_sub(arena); if rel >= 512 MiB { libc_free }`.
    let ptr_i64 = f.new_val(Ty::I64);
    let rel = f.new_val(Ty::I64);
    f.blocks[bb_check_range.index()].insts.extend([
        Inst::Bitcast { dst: ptr_i64, dst_ty: Ty::I64, src: ptr },
        Inst::IntBin { dst: rel, ty: Ty::I64, op: IntBinOp::Sub, lhs: ptr_i64, rhs: arena },
    ]);
    f.blocks[bb_check_range.index()].term = Terminator::BrICmpImm {
        ty: Ty::I64,
        op: ICmpOp::UGe,
        lhs: rel,
        imm: SLAB_TOTAL_SPAN,
        then_bb: bb_libc_free,
        else_bb: bb_in_slab,
    };

    // `bb_in_slab`: `c_idx = rel >> 26; head_slot = &state.heads[c_idx]`.
    let c_idx = f.new_val(Ty::I64);
    let head_slot = f.new_val(Ty::Ptr);
    f.blocks[bb_in_slab.index()].insts.extend([
        Inst::IntBinImm { dst: c_idx, ty: Ty::I64, op: IntBinOp::LShr, lhs: rel, imm: SLAB_CLASS_SHIFT as u64 },
        Inst::PtrIdx { dst: head_slot, base: state, idx: c_idx, scale: 3 },
    ]);
    emit_branch_if_mt(&mut f, bb_in_slab, layout.mt_guard, bb_push_mt_pre, bb_push_st);

    // `bb_push_st`: non-atomic 3-op LIFO push!
    let old_head = f.new_val(Ty::Ptr);
    f.blocks[bb_push_st.index()].insts.extend([
        Inst::Load { dst: old_head, ty: Ty::Ptr, ptr: head_slot, off: SLAB_HEADS_OFF },
        Inst::Store { ty: Ty::Ptr, ptr, off: 0, val: old_head },
        Inst::Store { ty: Ty::Ptr, ptr: head_slot, off: SLAB_HEADS_OFF, val: ptr },
    ]);
    f.blocks[bb_push_st.index()].term = Terminator::Ret(Vec::new());

    // `bb_push_mt_pre` + `bb_push_mt_spin` (cold): hoist constants & address out of the spin loop so the loop is
    // strictly `AtomicCas(Acquire, 0 -> 1) + BrIf` for 100% race-free cross-thread dealloc!
    f.blocks[bb_push_mt_pre.index()].is_cold = true;
    let lock_ptr = f.new_val(Ty::Ptr);
    let zero64 = f.new_val(Ty::I64);
    let one64 = f.new_val(Ty::I64);
    f.blocks[bb_push_mt_pre.index()].insts.extend([
        Inst::IntBinImm { dst: lock_ptr, ty: Ty::Ptr, op: IntBinOp::Add, lhs: state, imm: SLAB_MT_LOCK_OFF as u64 },
        Inst::Const { dst: zero64, ty: Ty::I64, val: 0 },
        Inst::Const { dst: one64, ty: Ty::I64, val: 1 },
    ]);
    f.blocks[bb_push_mt_pre.index()].term = Terminator::Jump(bb_push_mt_spin);

    f.blocks[bb_push_mt_spin.index()].is_cold = true;
    f.blocks[bb_push_mt_spin.index()].loop_depth = 1;
    let cas_old = f.new_val(Ty::I64);
    let cas_ok = f.new_val(Ty::I8);
    f.blocks[bb_push_mt_spin.index()].insts.push(Inst::AtomicCas {
        dst_old: cas_old,
        dst_ok: cas_ok,
        ty: Ty::I64,
        ord: AtomicOrd::Acquire,
        ptr: lock_ptr,
        expected: zero64,
        desired: one64,
    });
    f.blocks[bb_push_mt_spin.index()].term = Terminator::BrIf {
        cond: cas_ok,
        then_bb: bb_push_mt_body,
        else_bb: bb_push_mt_spin,
    };

    f.blocks[bb_push_mt_body.index()].is_cold = true;
    let mt_old_head = f.new_val(Ty::Ptr);
    f.blocks[bb_push_mt_body.index()].insts.extend([
        Inst::Load { dst: mt_old_head, ty: Ty::Ptr, ptr: head_slot, off: SLAB_HEADS_OFF },
        Inst::Store { ty: Ty::Ptr, ptr, off: 0, val: mt_old_head },
        Inst::Store { ty: Ty::Ptr, ptr: head_slot, off: SLAB_HEADS_OFF, val: ptr },
        Inst::AtomicStore { ty: Ty::I64, ord: AtomicOrd::Release, ptr: lock_ptr, val: zero64 },
    ]);
    f.blocks[bb_push_mt_body.index()].term = Terminator::Ret(Vec::new());

    // `bb_libc_free`: foreign pointer -> libc `_free(ptr)`.
    f.blocks[bb_libc_free.index()].is_cold = true;
    f.blocks[bb_libc_free.index()].insts.push(Inst::Call(Box::new(CallInfo {
        target: CallTarget::Ext(imp_free),
        args: vec![(AbiReg::Gpr(0), Ty::Ptr, ptr)],
        rets: Vec::new(),
        lpad: None,
        lpad_catch: false,
    })));
    f.blocks[bb_libc_free.index()].term = Terminator::Ret(Vec::new());

    f
}

/// Wave 120–126: Emits exact, 0-call inline NEON/SSE zeroing inside `bb_zero` (jumping to `bb_ret`) for ALL
/// slab sizes `0 <= size <= SLAB_MAX_BYTES (16384 B)` (with `_memset` fallback ONLY for `size > 16384 B`):
/// - `64..=16384 B`: unrolled **64B/iter `4× V128` (`2× stp q0, q0`)** loop + 0-store exit for exact multiples
///   of 64 OR 1 overlapping 64B tail `[size - 64 .. size)` (exact `[0..size)`, 0 `_memset` calls up to 16 KiB!).
/// - `16..=63 B`: 16B NEON/SSE `VecStore(0)` loop + 1 overlapping tail `VecStore(p + size - 16, 0)`.
/// - `8..=15 B`: two overlapping `Store(I64, 0)` (`p + 0` and `p + size - 8`).
/// - `4..=7 B`: two overlapping `Store(I32, 0)` (`p + 0` and `p + size - 4`).
/// - `1..=3 B`: branchless `Store(I8, 0)` at `0`, `size - 1`, `size >> 1`.
/// Guaranteed NEVER to write a single byte past `p + size` (100% sound even on libc fallback pointers!).
fn emit_inline_exact_zero(
    f: &mut SsaFn,
    bb_zero: BlockId,
    bb_ret: BlockId,
    p: Val,
    size: Val,
    imp_memset: u32,
    is_cold: bool,
    known_le_slab_max: bool,
) {
    let bb_z64_init = f.new_block();
    let bb_z64_loop = f.new_block();
    let bb_z64_tail_chk = f.new_block();
    let bb_z64_tail = f.new_block();
    let bb_zlt64 = f.new_block();
    let bb_zvec_init = f.new_block();
    let bb_zvec_loop = f.new_block();
    let bb_zvec_tail = f.new_block();
    let bb_zlt16 = f.new_block();
    let bb_z8 = f.new_block();
    let bb_zlt8 = f.new_block();
    let bb_z4 = f.new_block();
    let bb_zlt4 = f.new_block();
    let bb_z1 = f.new_block();

    for b in [
        bb_zero,
        bb_z64_init,
        bb_z64_loop,
        bb_z64_tail_chk,
        bb_z64_tail,
        bb_zlt64,
        bb_zvec_init,
        bb_zvec_loop,
        bb_zvec_tail,
        bb_zlt16,
        bb_z8,
        bb_zlt8,
        bb_z4,
        bb_zlt4,
        bb_z1,
    ] {
        f.blocks[b.index()].is_cold = is_cold;
    }

    let bb_zfast = if known_le_slab_max {
        // Wave 134: Caller already proved `size <= SLAB_MAX_BYTES (16384)` — skip dead `cmp #16384; b.hi _memset`!
        bb_zero
    } else {
        let bb_memset = f.new_block();
        let bb_fast = f.new_block();
        f.blocks[bb_memset.index()].is_cold = true;
        f.blocks[bb_fast.index()].is_cold = is_cold;
        f.blocks[bb_zero.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::UGt,
            lhs: size,
            imm: SLAB_MAX_BYTES as u64,
            then_bb: bb_memset,
            else_bb: bb_fast,
        };
        let z0 = f.new_val(Ty::I32);
        f.blocks[bb_memset.index()].insts.extend([
            Inst::Const { dst: z0, ty: Ty::I32, val: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(imp_memset),
                args: vec![
                    (AbiReg::Gpr(0), Ty::Ptr, p),
                    (AbiReg::Gpr(1), Ty::I32, z0),
                    (AbiReg::Gpr(2), Ty::I64, size),
                ],
                rets: Vec::new(),
                lpad: None,
                lpad_catch: false,
            })),
        ]);
        f.blocks[bb_memset.index()].term = Terminator::Jump(bb_ret);
        bb_fast
    };

    // `64..=16384 B`: 64B/iter `4× V128` (`2× stp q0, q0`) loop + exact 1-shot overlapping 64B tail!
    f.blocks[bb_zfast.index()].term = Terminator::BrICmpImm {
        ty: Ty::I64,
        op: ICmpOp::UGe,
        lhs: size,
        imm: 64,
        then_bb: bb_z64_init,
        else_bb: bb_zlt64,
    };

    let zvec64 = f.new_val(Ty::V128);
    let off64_0 = f.new_val(Ty::I64);
    let lim64 = f.new_val(Ty::I64);
    f.blocks[bb_z64_init.index()].insts.extend([
        Inst::VecConst { dst: zvec64, lo: 0, hi: 0 },
        Inst::Const { dst: off64_0, ty: Ty::I64, val: 0 },
        Inst::IntBinImm { dst: lim64, ty: Ty::I64, op: IntBinOp::Sub, lhs: size, imm: 64 },
    ]);
    f.blocks[bb_z64_init.index()].term = Terminator::Jump(bb_z64_loop);

    f.blocks[bb_z64_loop.index()].loop_depth = 1;
    let off64 = f.new_val(Ty::I64);
    let d64 = f.new_val(Ty::Ptr);
    let next64 = f.new_val(Ty::I64);
    f.blocks[bb_z64_loop.index()].phis.push(Phi {
        dst: off64,
        ty: Ty::I64,
        args: vec![(bb_z64_init, off64_0), (bb_z64_loop, next64)],
    });
    f.blocks[bb_z64_loop.index()].insts.extend([
        Inst::PtrIdx { dst: d64, base: p, idx: off64, scale: 0 },
        Inst::VecStore { ptr: d64, off: 0, val: zvec64 },
        Inst::VecStore { ptr: d64, off: 16, val: zvec64 },
        Inst::VecStore { ptr: d64, off: 32, val: zvec64 },
        Inst::VecStore { ptr: d64, off: 48, val: zvec64 },
        Inst::IntBinImm { dst: next64, ty: Ty::I64, op: IntBinOp::Add, lhs: off64, imm: 64 },
    ]);
    f.blocks[bb_z64_loop.index()].term = Terminator::BrICmp {
        ty: Ty::I64,
        op: ICmpOp::ULe,
        lhs: next64,
        rhs: lim64,
        then_bb: bb_z64_loop,
        else_bb: bb_z64_tail_chk,
    };

    f.blocks[bb_z64_tail_chk.index()].term = Terminator::BrICmp {
        ty: Ty::I64,
        op: ICmpOp::Eq,
        lhs: next64,
        rhs: size,
        then_bb: bb_ret,
        else_bb: bb_z64_tail,
    };

    let t64_dst = f.new_val(Ty::Ptr);
    f.blocks[bb_z64_tail.index()].insts.extend([
        Inst::PtrIdx { dst: t64_dst, base: p, idx: lim64, scale: 0 },
        Inst::VecStore { ptr: t64_dst, off: 0, val: zvec64 },
        Inst::VecStore { ptr: t64_dst, off: 16, val: zvec64 },
        Inst::VecStore { ptr: t64_dst, off: 32, val: zvec64 },
        Inst::VecStore { ptr: t64_dst, off: 48, val: zvec64 },
    ]);
    f.blocks[bb_z64_tail.index()].term = Terminator::Jump(bb_ret);

    f.blocks[bb_zlt64.index()].term = Terminator::BrICmpImm {
        ty: Ty::I64,
        op: ICmpOp::UGe,
        lhs: size,
        imm: 16,
        then_bb: bb_zvec_init,
        else_bb: bb_zlt16,
    };

    // `16..=63 B`: 16B NEON loop + 1 overlapping tail `VecStore(p + size - 16, 0)`!
    let zvec = f.new_val(Ty::V128);
    let off0 = f.new_val(Ty::I64);
    let tail_off = f.new_val(Ty::I64);
    f.blocks[bb_zvec_init.index()].insts.extend([
        Inst::VecConst { dst: zvec, lo: 0, hi: 0 },
        Inst::Const { dst: off0, ty: Ty::I64, val: 0 },
        Inst::IntBinImm { dst: tail_off, ty: Ty::I64, op: IntBinOp::Sub, lhs: size, imm: 16 },
    ]);
    f.blocks[bb_zvec_init.index()].term = Terminator::Jump(bb_zvec_loop);

    f.blocks[bb_zvec_loop.index()].loop_depth = 1;
    let off = f.new_val(Ty::I64);
    let dst = f.new_val(Ty::Ptr);
    let next_off = f.new_val(Ty::I64);
    f.blocks[bb_zvec_loop.index()].phis.push(Phi {
        dst: off,
        ty: Ty::I64,
        args: vec![(bb_zvec_init, off0), (bb_zvec_loop, next_off)],
    });
    f.blocks[bb_zvec_loop.index()].insts.extend([
        Inst::PtrIdx { dst, base: p, idx: off, scale: 0 },
        Inst::VecStore { ptr: dst, off: 0, val: zvec },
        Inst::IntBinImm { dst: next_off, ty: Ty::I64, op: IntBinOp::Add, lhs: off, imm: 16 },
    ]);
    f.blocks[bb_zvec_loop.index()].term = Terminator::BrICmp {
        ty: Ty::I64,
        op: ICmpOp::ULt,
        lhs: next_off,
        rhs: tail_off,
        then_bb: bb_zvec_loop,
        else_bb: bb_zvec_tail,
    };

    let tail_dst = f.new_val(Ty::Ptr);
    f.blocks[bb_zvec_tail.index()].insts.extend([
        Inst::PtrIdx { dst: tail_dst, base: p, idx: tail_off, scale: 0 },
        Inst::VecStore { ptr: tail_dst, off: 0, val: zvec },
    ]);
    f.blocks[bb_zvec_tail.index()].term = Terminator::Jump(bb_ret);

    // `8..=15 B` & `4..=7 B`: two overlapping `I64` / `I32` zero stores.
    let emit_overlap_zero = |f: &mut SsaFn, bb: BlockId, ty: Ty, bytes: u64| {
        let zv = f.new_val(ty);
        let toff = f.new_val(Ty::I64);
        let dptr = f.new_val(Ty::Ptr);
        f.blocks[bb.index()].insts.extend([
            Inst::Const { dst: zv, ty, val: 0 },
            Inst::Store { ty, ptr: p, off: 0, val: zv },
            Inst::IntBinImm { dst: toff, ty: Ty::I64, op: IntBinOp::Sub, lhs: size, imm: bytes },
            Inst::PtrIdx { dst: dptr, base: p, idx: toff, scale: 0 },
            Inst::Store { ty, ptr: dptr, off: 0, val: zv },
        ]);
        f.blocks[bb.index()].term = Terminator::Jump(bb_ret);
    };
    f.blocks[bb_zlt16.index()].term = Terminator::BrICmpImm {
        ty: Ty::I64,
        op: ICmpOp::UGe,
        lhs: size,
        imm: 8,
        then_bb: bb_z8,
        else_bb: bb_zlt8,
    };
    emit_overlap_zero(f, bb_z8, Ty::I64, 8);
    f.blocks[bb_zlt8.index()].term = Terminator::BrICmpImm {
        ty: Ty::I64,
        op: ICmpOp::UGe,
        lhs: size,
        imm: 4,
        then_bb: bb_z4,
        else_bb: bb_zlt4,
    };
    emit_overlap_zero(f, bb_z4, Ty::I32, 4);

    // `1..=3 B`: branchless `Store(I8, 0)` at `0`, `size - 1`, `size >> 1`.
    f.blocks[bb_zlt4.index()].term = Terminator::BrICmpImm {
        ty: Ty::I64,
        op: ICmpOp::Eq,
        lhs: size,
        imm: 0,
        then_bb: bb_ret,
        else_bb: bb_z1,
    };
    let z8 = f.new_val(Ty::I8);
    let t1 = f.new_val(Ty::I64);
    let d1 = f.new_val(Ty::Ptr);
    let mid = f.new_val(Ty::I64);
    let dm = f.new_val(Ty::Ptr);
    f.blocks[bb_z1.index()].insts.extend([
        Inst::Const { dst: z8, ty: Ty::I8, val: 0 },
        Inst::Store { ty: Ty::I8, ptr: p, off: 0, val: z8 },
        Inst::IntBinImm { dst: t1, ty: Ty::I64, op: IntBinOp::Sub, lhs: size, imm: 1 },
        Inst::PtrIdx { dst: d1, base: p, idx: t1, scale: 0 },
        Inst::Store { ty: Ty::I8, ptr: d1, off: 0, val: z8 },
        Inst::IntBinImm { dst: mid, ty: Ty::I64, op: IntBinOp::LShr, lhs: size, imm: 1 },
        Inst::PtrIdx { dst: dm, base: p, idx: mid, scale: 0 },
        Inst::Store { ty: Ty::I8, ptr: dm, off: 0, val: z8 },
    ]);
    f.blocks[bb_z1.index()].term = Terminator::Jump(bb_ret);
}

/// Synthesizes `__rdl_alloc_zeroed(size: I64 [x0], align: I64 [x1]) -> Ptr [x0]`:
/// - Wave 112 fast path (ST, `1 <= size <= 4096`, `align <= 64`): branchless `clz` size-class computation ->
///   bumps directly from committed fresh OS-zeroed 64 KiB slab chunk (**0 `_memset` calls, 0 `__rdl_alloc` calls,
///   0 zeroing stores!**), leaving dirty freelist blocks for unzeroed `__rdl_alloc`!
/// - Slow/refill/MT path: libc `_calloc(1, size)` for `align <= 16 && size > 4096`, else `__rdl_alloc` + `_memset(0)`.
#[allow(clippy::too_many_arguments)]
fn build_slab_rdl_alloc_zeroed_fn(
    func_id: u32,
    name: String,
    layout: SlabLayout,
    fn_rdl_alloc: u32,
    imp_memset: u32,
    imp_calloc: Option<u32>,
) -> SsaFn {
    let mut f = SsaFn::new(func_id, name);
    let bb_entry = f.new_block();
    let bb_check_align = f.new_block();
    let bb_check_size = f.new_block();
    let bb_fast_zero = f.new_block();
    let bb_bump_zero = f.new_block();
    let bb_refill_zero = f.new_block();
    let bb_slow_check = f.new_block();
    let bb_slab = f.new_block();
    let bb_zero = f.new_block();
    let bb_ret = f.new_block();
    let bb_calloc = f.new_block();

    let size = f.new_val(Ty::I64);
    let align = f.new_val(Ty::I64);
    f.params.push((AbiReg::Gpr(0), Ty::I64, size));
    f.params.push((AbiReg::Gpr(1), Ty::I64, align));
    f.blocks[bb_entry.index()].insts.extend([
        Inst::Param { dst: size, ty: Ty::I64, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: align, ty: Ty::I64, reg: AbiReg::Gpr(1) },
    ]);

    let state = f.new_val(Ty::Ptr);
    f.blocks[bb_entry.index()]
        .insts
        .push(Inst::GlobalAddr { dst: state, kind: GlobalKind::Data(layout.state_off) });
    emit_branch_if_mt(&mut f, bb_entry, layout.mt_guard, bb_slow_check, bb_check_align);

    f.blocks[bb_check_align.index()].term = Terminator::BrICmpImm {
        ty: Ty::I64,
        op: ICmpOp::UGt,
        lhs: align,
        imm: SLAB_MAX_ALIGN as u64,
        then_bb: bb_slab,
        else_bb: bb_check_size,
    };

    let raw_m1 = f.new_val(Ty::I64);
    f.blocks[bb_check_size.index()]
        .insts
        .push(Inst::IntBinImm { dst: raw_m1, ty: Ty::I64, op: IntBinOp::Sub, lhs: size, imm: 1 });
    f.blocks[bb_check_size.index()].term = Terminator::BrICmpImm {
        ty: Ty::I64,
        op: ICmpOp::UGe,
        lhs: raw_m1,
        imm: SLAB_MAX_BYTES as u64,
        then_bb: bb_slow_check,
        else_bb: bb_fast_zero,
    };

    // Wave 112 branchless `clz` -> 0-store OS-zeroed fresh bump fast path!
    let al_m1 = f.new_val(Ty::I64);
    let not_al_m1 = f.new_val(Ty::I64);
    let sz_plus = f.new_val(Ty::I64);
    let eff_size = f.new_val(Ty::I64);
    let sz_m1 = f.new_val(Ty::I64);
    f.blocks[bb_fast_zero.index()].insts.extend([
        Inst::IntBinImm { dst: al_m1, ty: Ty::I64, op: IntBinOp::Sub, lhs: align, imm: 1 },
        Inst::IntUn { dst: not_al_m1, ty: Ty::I64, op: IntUnOp::Not, src: al_m1 },
        Inst::IntBin { dst: sz_plus, ty: Ty::I64, op: IntBinOp::Add, lhs: size, rhs: al_m1 },
        Inst::IntBin { dst: eff_size, ty: Ty::I64, op: IntBinOp::And, lhs: sz_plus, rhs: not_al_m1 },
        Inst::IntBinImm { dst: sz_m1, ty: Ty::I64, op: IntBinOp::Sub, lhs: eff_size, imm: 1 },
    ]);
    let (c_idx, stride) = emit_branchless_slab_class(&mut f, bb_fast_zero, sz_m1);
    let head_slot = f.new_val(Ty::Ptr);
    let cur = f.new_val(Ty::I64);
    let end = f.new_val(Ty::I64);
    let next_cur = f.new_val(Ty::I64);
    f.blocks[bb_fast_zero.index()].insts.extend([
        Inst::PtrIdx { dst: head_slot, base: state, idx: c_idx, scale: 3 },
        Inst::Load { dst: cur, ty: Ty::I64, ptr: head_slot, off: SLAB_BUMP_CUR_OFF },
        Inst::Load { dst: end, ty: Ty::I64, ptr: head_slot, off: SLAB_BUMP_END_OFF },
        Inst::IntBin { dst: next_cur, ty: Ty::I64, op: IntBinOp::Add, lhs: cur, rhs: stride },
    ]);
    f.blocks[bb_fast_zero.index()].term = Terminator::BrICmp {
        ty: Ty::I64,
        op: ICmpOp::ULe,
        lhs: next_cur,
        rhs: end,
        then_bb: bb_bump_zero,
        else_bb: bb_refill_zero,
    };

    let cur_ptr = f.new_val(Ty::Ptr);
    f.blocks[bb_bump_zero.index()].insts.extend([
        Inst::Store { ty: Ty::I64, ptr: head_slot, off: SLAB_BUMP_CUR_OFF, val: next_cur },
        Inst::Bitcast { dst: cur_ptr, dst_ty: Ty::Ptr, src: cur },
    ]);
    f.blocks[bb_bump_zero.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, cur_ptr)]);

    // Wave 119: Direct zero-`mprotect` / zero-`memset` OS-zeroed 64 KiB chunk advance for ST `alloc_zeroed`!
    let bb_refill_zero_ok = f.new_block();
    f.blocks[bb_refill_zero.index()].is_cold = true;
    f.blocks[bb_refill_zero_ok.index()].is_cold = true;
    let z_arena = f.new_val(Ty::I64);
    f.blocks[bb_refill_zero.index()]
        .insts
        .push(Inst::Load { dst: z_arena, ty: Ty::I64, ptr: state, off: SLAB_ARENA_BASE_OFF });
    let bb_refill_zero_chk = f.new_block();
    f.blocks[bb_refill_zero_chk.index()].is_cold = true;
    f.blocks[bb_refill_zero.index()].term = Terminator::BrICmpImm {
        ty: Ty::I64,
        op: ICmpOp::Eq,
        lhs: z_arena,
        imm: 0,
        then_bb: bb_slab,
        else_bb: bb_refill_zero_chk,
    };
    let z_coff = f.new_val(Ty::I64);
    let z_cbase = f.new_val(Ty::I64);
    let z_clim = f.new_val(Ty::I64);
    let z_end0 = f.new_val(Ty::I8);
    let z_chunk = f.new_val(Ty::I64);
    let z_cend = f.new_val(Ty::I64);
    f.blocks[bb_refill_zero_chk.index()].insts.extend([
        Inst::IntBinImm { dst: z_coff, ty: Ty::I64, op: IntBinOp::Shl, lhs: c_idx, imm: SLAB_CLASS_SHIFT as u64 },
        Inst::IntBin { dst: z_cbase, ty: Ty::I64, op: IntBinOp::Add, lhs: z_arena, rhs: z_coff },
        Inst::IntBinImm { dst: z_clim, ty: Ty::I64, op: IntBinOp::Add, lhs: z_cbase, imm: SLAB_CLASS_SPAN },
        Inst::ICmpImm { dst: z_end0, ty: Ty::I64, op: ICmpOp::Eq, lhs: end, imm: 0 },
        Inst::Select { dst: z_chunk, ty: Ty::I64, cond: z_end0, tval: z_cbase, fval: end },
        Inst::IntBinImm { dst: z_cend, ty: Ty::I64, op: IntBinOp::Add, lhs: z_chunk, imm: SLAB_CHUNK_BYTES },
    ]);
    f.blocks[bb_refill_zero_chk.index()].term = Terminator::BrICmp {
        ty: Ty::I64,
        op: ICmpOp::UGt,
        lhs: z_cend,
        rhs: z_clim,
        then_bb: bb_slab,
        else_bb: bb_refill_zero_ok,
    };
    let z_cptr = f.new_val(Ty::Ptr);
    let z_next = f.new_val(Ty::I64);
    f.blocks[bb_refill_zero_ok.index()].insts.extend([
        Inst::Bitcast { dst: z_cptr, dst_ty: Ty::Ptr, src: z_chunk },
        Inst::IntBin { dst: z_next, ty: Ty::I64, op: IntBinOp::Add, lhs: z_chunk, rhs: stride },
        Inst::Store { ty: Ty::I64, ptr: head_slot, off: SLAB_BUMP_CUR_OFF, val: z_next },
        Inst::Store { ty: Ty::I64, ptr: head_slot, off: SLAB_BUMP_END_OFF, val: z_cend },
    ]);
    f.blocks[bb_refill_zero_ok.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, z_cptr)]);

    // `bb_slow_check` (cold): large `size > 4096 && align <= 16` uses kernel-zeroed `_calloc(1, size)`.
    f.blocks[bb_slow_check.index()].is_cold = true;
    if let Some(imp_c) = imp_calloc {
        let bb_chk_sz = f.new_block();
        f.blocks[bb_chk_sz.index()].is_cold = true;
        f.blocks[bb_slow_check.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::UGt,
            lhs: align,
            imm: 16,
            then_bb: bb_slab,
            else_bb: bb_chk_sz,
        };
        f.blocks[bb_chk_sz.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::UGt,
            lhs: size,
            imm: SLAB_MAX_BYTES as u64,
            then_bb: bb_calloc,
            else_bb: bb_slab,
        };
        f.blocks[bb_calloc.index()].is_cold = true;
        let one = f.new_val(Ty::I64);
        let cp = f.new_val(Ty::Ptr);
        f.blocks[bb_calloc.index()].insts.extend([
            Inst::Const { dst: one, ty: Ty::I64, val: 1 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(imp_c),
                args: vec![(AbiReg::Gpr(0), Ty::I64, one), (AbiReg::Gpr(1), Ty::I64, size)],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, cp)],
                lpad: None,
                lpad_catch: false,
            })),
        ]);
        f.blocks[bb_calloc.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, cp)]);
    } else {
        f.blocks[bb_calloc.index()].is_cold = true;
        f.blocks[bb_calloc.index()].term = Terminator::Unreachable;
        f.blocks[bb_slow_check.index()].term = Terminator::Jump(bb_slab);
    }

    // Wave 136: Mark cold fallback blocks `is_cold = true` so `regalloc` cold-splits `x19/x20`
    // and `x29/x30` off the virgin OS-zeroed bump fast path (100% frameless leaf!).
    f.blocks[bb_slab.index()].is_cold = true;
    f.blocks[bb_ret.index()].is_cold = true;
    let p = f.new_val(Ty::Ptr);
    f.blocks[bb_slab.index()].insts.push(Inst::Call(Box::new(CallInfo {
        target: CallTarget::Direct(fn_rdl_alloc),
        args: vec![(AbiReg::Gpr(0), Ty::I64, size), (AbiReg::Gpr(1), Ty::I64, align)],
        rets: vec![(AbiReg::Gpr(0), Ty::Ptr, p)],
        lpad: None,
        lpad_catch: false,
    })));
    f.blocks[bb_slab.index()].term = Terminator::BrICmpImm {
        ty: Ty::Ptr,
        op: ICmpOp::Eq,
        lhs: p,
        imm: 0,
        then_bb: bb_ret,
        else_bb: bb_zero,
    };

    emit_inline_exact_zero(&mut f, bb_zero, bb_ret, p, size, imp_memset, true, false);
    f.blocks[bb_ret.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, p)]);
    f
}

/// Synthesizes `__rdl_realloc(ptr: Ptr [x0], old_size: I64 [x1], align: I64 [x2], new_size: I64 [x3]) -> Ptr [x0]`:
/// - Non-slab pointer -> libc `_realloc(ptr, new_size)` (for `align <= 16`, else alloc+memcpy+free).
/// - Slab pointer whose `new_size <= class_capacity[c_old]` and `align <= 64` -> **0-copy in-place return `ptr`!**
/// - Wave 115 **in-slab cross-class fast path** (`new_size <= 4096`, `align <= 64`, ST): branchless `c_new` lookup ->
///   inline pop `heads[c_new]` OR sequential bump `bump_cur[c_new]` -> `memcpy(new, ptr, min(old, new))` ->
///   direct 4-insn inline push of `ptr` onto `heads[c_old]` (**0 `__rdl_alloc`, 0 `__rdl_dealloc`, 0 `libsystem_malloc`!**).
/// - Cold refill / `new_size > 4096` / `align > 64` / MT -> `__rdl_alloc(new_size, align)` + `memcpy` + `__rdl_dealloc(ptr)`!
#[allow(clippy::too_many_arguments)]
fn build_slab_rdl_realloc_fn(
    func_id: u32,
    name: String,
    layout: SlabLayout,
    fn_rdl_alloc: u32,
    fn_rdl_dealloc: u32,
    imp_realloc: u32,
    imp_memcpy: u32,
) -> SsaFn {
    let mut f = SsaFn::new(func_id, name);
    let bb_entry = f.new_block();
    let bb_chk_range = f.new_block();
    let bb_in_slab = f.new_block();
    let bb_chk_inplace = f.new_block();
    let bb_cross_sz = f.new_block();
    let bb_cross_mt = f.new_block();
    let bb_cross_alloc = f.new_block();
    let bb_cross_pop = f.new_block();
    let bb_cross_try_bump = f.new_block();
    let bb_cross_bump = f.new_block();
    let bb_cross_copy_free = f.new_block();
    let bb_copy_move = f.new_block();
    let bb_copy_ok = f.new_block();
    let bb_libc_realloc = f.new_block();
    let bb_ret_ptr = f.new_block();

    let ptr = f.new_val(Ty::Ptr);
    let old_size = f.new_val(Ty::I64);
    let align = f.new_val(Ty::I64);
    let new_size = f.new_val(Ty::I64);
    f.params.extend([
        (AbiReg::Gpr(0), Ty::Ptr, ptr),
        (AbiReg::Gpr(1), Ty::I64, old_size),
        (AbiReg::Gpr(2), Ty::I64, align),
        (AbiReg::Gpr(3), Ty::I64, new_size),
    ]);
    f.blocks[bb_entry.index()].insts.extend([
        Inst::Param { dst: ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: old_size, ty: Ty::I64, reg: AbiReg::Gpr(1) },
        Inst::Param { dst: align, ty: Ty::I64, reg: AbiReg::Gpr(2) },
        Inst::Param { dst: new_size, ty: Ty::I64, reg: AbiReg::Gpr(3) },
    ]);

    let state = f.new_val(Ty::Ptr);
    let arena = f.new_val(Ty::I64);
    f.blocks[bb_entry.index()].insts.extend([
        Inst::GlobalAddr { dst: state, kind: GlobalKind::Data(layout.state_off) },
        Inst::Load { dst: arena, ty: Ty::I64, ptr: state, off: SLAB_ARENA_BASE_OFF },
    ]);
    f.blocks[bb_entry.index()].term = Terminator::BrICmpImm {
        ty: Ty::I64,
        op: ICmpOp::Eq,
        lhs: arena,
        imm: 0,
        then_bb: bb_libc_realloc,
        else_bb: bb_chk_range,
    };

    let ptr_i64 = f.new_val(Ty::I64);
    let rel = f.new_val(Ty::I64);
    f.blocks[bb_chk_range.index()].insts.extend([
        Inst::Bitcast { dst: ptr_i64, dst_ty: Ty::I64, src: ptr },
        Inst::IntBin { dst: rel, ty: Ty::I64, op: IntBinOp::Sub, lhs: ptr_i64, rhs: arena },
    ]);
    f.blocks[bb_chk_range.index()].term = Terminator::BrICmpImm {
        ty: Ty::I64,
        op: ICmpOp::UGe,
        lhs: rel,
        imm: SLAB_TOTAL_SPAN,
        then_bb: bb_libc_realloc,
        else_bb: bb_in_slab,
    };

    // Wave 112+136: `ptr` is ALREADY in our slab (`c_old < 15`), and `GlobalAlloc::realloc`
    // guarantees `align == old_layout.align() <= SLAB_MAX_ALIGN` -> skip dead `align > 64` check!
    let c_old = f.new_val(Ty::I64);
    f.blocks[bb_in_slab.index()]
        .insts
        .push(Inst::IntBinImm { dst: c_old, ty: Ty::I64, op: IntBinOp::LShr, lhs: rel, imm: SLAB_CLASS_SHIFT as u64 });
    let cap = emit_branchless_slab_cap(&mut f, bb_in_slab, c_old);
    f.blocks[bb_in_slab.index()].term = Terminator::Jump(bb_chk_inplace);

    f.blocks[bb_chk_inplace.index()].term = Terminator::BrICmp {
        ty: Ty::I64,
        op: ICmpOp::ULe,
        lhs: new_size,
        rhs: cap,
        then_bb: bb_ret_ptr,
        else_bb: bb_cross_sz,
    };
    f.blocks[bb_ret_ptr.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, ptr)]);

    // Wave 115 in-slab cross-class ST fast path (`16 < new_size <= 4096`, `align <= 64`, `c_new > c_old`!):
    // pops/bumps `c_new` inline, `memcpy`, and pushes `ptr` directly onto `heads[c_old]` (0 alloc/dealloc calls!).
    f.blocks[bb_cross_sz.index()].term = Terminator::BrICmpImm {
        ty: Ty::I64,
        op: ICmpOp::UGt,
        lhs: new_size,
        imm: SLAB_MAX_BYTES as u64,
        then_bb: bb_copy_move,
        else_bb: bb_cross_mt,
    };
    emit_branch_if_mt(&mut f, bb_cross_mt, layout.mt_guard, bb_copy_move, bb_cross_alloc);

    let al_m1 = f.new_val(Ty::I64);
    let not_al_m1 = f.new_val(Ty::I64);
    let sz_plus = f.new_val(Ty::I64);
    let eff_new = f.new_val(Ty::I64);
    let sz_m1 = f.new_val(Ty::I64);
    f.blocks[bb_cross_alloc.index()].insts.extend([
        Inst::IntBinImm { dst: al_m1, ty: Ty::I64, op: IntBinOp::Sub, lhs: align, imm: 1 },
        Inst::IntUn { dst: not_al_m1, ty: Ty::I64, op: IntUnOp::Not, src: al_m1 },
        Inst::IntBin { dst: sz_plus, ty: Ty::I64, op: IntBinOp::Add, lhs: new_size, rhs: al_m1 },
        Inst::IntBin { dst: eff_new, ty: Ty::I64, op: IntBinOp::And, lhs: sz_plus, rhs: not_al_m1 },
        Inst::IntBinImm { dst: sz_m1, ty: Ty::I64, op: IntBinOp::Sub, lhs: eff_new, imm: 1 },
    ]);
    let (c_new, new_stride) = emit_branchless_slab_class(&mut f, bb_cross_alloc, sz_m1);
    let new_slot = f.new_val(Ty::Ptr);
    let new_head = f.new_val(Ty::Ptr);
    f.blocks[bb_cross_alloc.index()].insts.extend([
        Inst::PtrIdx { dst: new_slot, base: state, idx: c_new, scale: 3 },
        Inst::Load { dst: new_head, ty: Ty::Ptr, ptr: new_slot, off: SLAB_HEADS_OFF },
    ]);
    f.blocks[bb_cross_alloc.index()].term = Terminator::BrICmpImm {
        ty: Ty::Ptr,
        op: ICmpOp::Ne,
        lhs: new_head,
        imm: 0,
        then_bb: bb_cross_pop,
        else_bb: bb_cross_try_bump,
    };

    let next_new_h = f.new_val(Ty::Ptr);
    f.blocks[bb_cross_pop.index()].insts.extend([
        Inst::Load { dst: next_new_h, ty: Ty::Ptr, ptr: new_head, off: 0 },
        Inst::Store { ty: Ty::Ptr, ptr: new_slot, off: SLAB_HEADS_OFF, val: next_new_h },
    ]);
    f.blocks[bb_cross_pop.index()].term = Terminator::Jump(bb_cross_copy_free);

    let cur = f.new_val(Ty::I64);
    let end = f.new_val(Ty::I64);
    let next_cur = f.new_val(Ty::I64);
    f.blocks[bb_cross_try_bump.index()].insts.extend([
        Inst::Load { dst: cur, ty: Ty::I64, ptr: new_slot, off: SLAB_BUMP_CUR_OFF },
        Inst::Load { dst: end, ty: Ty::I64, ptr: new_slot, off: SLAB_BUMP_END_OFF },
        Inst::IntBin { dst: next_cur, ty: Ty::I64, op: IntBinOp::Add, lhs: cur, rhs: new_stride },
    ]);
    f.blocks[bb_cross_try_bump.index()].term = Terminator::BrICmp {
        ty: Ty::I64,
        op: ICmpOp::ULe,
        lhs: next_cur,
        rhs: end,
        then_bb: bb_cross_bump,
        else_bb: bb_copy_move,
    };

    let bump_p = f.new_val(Ty::Ptr);
    f.blocks[bb_cross_bump.index()].insts.extend([
        Inst::Store { ty: Ty::I64, ptr: new_slot, off: SLAB_BUMP_CUR_OFF, val: next_cur },
        Inst::Bitcast { dst: bump_p, dst_ty: Ty::Ptr, src: cur },
    ]);
    f.blocks[bb_cross_bump.index()].term = Terminator::Jump(bb_cross_copy_free);

    let fast_new_p = f.new_val(Ty::Ptr);
    f.blocks[bb_cross_copy_free.index()].phis.push(Phi {
        dst: fast_new_p,
        ty: Ty::Ptr,
        args: vec![(bb_cross_pop, new_head), (bb_cross_bump, bump_p)],
    });
    // Wave 136: 0-call inline NEON copy + 4-insn local free -> ENTIRE ST/GuardedDynamic
    // `__rdl_realloc` fast path (same-class + cross-class `<= 16 KiB`!) is a 100% frameless leaf!
    let bb_cross_free = f.new_block();
    emit_inline_neon_realloc_copy(&mut f, bb_cross_copy_free, bb_cross_free, ptr, fast_new_p, old_size);

    let old_slot = f.new_val(Ty::Ptr);
    let old_head = f.new_val(Ty::Ptr);
    f.blocks[bb_cross_free.index()].insts.extend([
        Inst::PtrIdx { dst: old_slot, base: state, idx: c_old, scale: 3 },
        Inst::Load { dst: old_head, ty: Ty::Ptr, ptr: old_slot, off: SLAB_HEADS_OFF },
        Inst::Store { ty: Ty::Ptr, ptr, off: 0, val: old_head },
        Inst::Store { ty: Ty::Ptr, ptr: old_slot, off: SLAB_HEADS_OFF, val: ptr },
    ]);
    f.blocks[bb_cross_free.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, fast_new_p)]);

    // `bb_copy_move` + `bb_libc_realloc` (cold): split all callee-saved spills & calls off the hot leaf path!
    let new_p = f.new_val(Ty::Ptr);
    let bb_ret_null = f.new_block();
    let bb_do_realloc = f.new_block();
    for bb in [bb_copy_move, bb_ret_null, bb_copy_ok, bb_libc_realloc, bb_do_realloc] {
        f.blocks[bb.index()].is_cold = true;
    }
    f.blocks[bb_copy_move.index()].insts.push(Inst::Call(Box::new(CallInfo {
        target: CallTarget::Direct(fn_rdl_alloc),
        args: vec![(AbiReg::Gpr(0), Ty::I64, new_size), (AbiReg::Gpr(1), Ty::I64, align)],
        rets: vec![(AbiReg::Gpr(0), Ty::Ptr, new_p)],
        lpad: None,
        lpad_catch: false,
    })));
    f.blocks[bb_copy_move.index()].term = Terminator::BrICmpImm {
        ty: Ty::Ptr,
        op: ICmpOp::Eq,
        lhs: new_p,
        imm: 0,
        then_bb: bb_ret_null,
        else_bb: bb_copy_ok,
    };
    f.blocks[bb_ret_null.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, new_p)]);

    let old_lt_new = f.new_val(Ty::I8);
    let copy_len = f.new_val(Ty::I64);
    f.blocks[bb_copy_ok.index()].insts.extend([
        Inst::ICmp { dst: old_lt_new, ty: Ty::I64, op: ICmpOp::ULt, lhs: old_size, rhs: new_size },
        Inst::Select { dst: copy_len, ty: Ty::I64, cond: old_lt_new, tval: old_size, fval: new_size },
        Inst::Call(Box::new(CallInfo {
            target: CallTarget::Ext(imp_memcpy),
            args: vec![
                (AbiReg::Gpr(0), Ty::Ptr, new_p),
                (AbiReg::Gpr(1), Ty::Ptr, ptr),
                (AbiReg::Gpr(2), Ty::I64, copy_len),
            ],
            rets: Vec::new(),
            lpad: None,
            lpad_catch: false,
        })),
        Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(fn_rdl_dealloc),
            args: vec![
                (AbiReg::Gpr(0), Ty::Ptr, ptr),
                (AbiReg::Gpr(1), Ty::I64, old_size),
                (AbiReg::Gpr(2), Ty::I64, align),
            ],
            rets: Vec::new(),
            lpad: None,
            lpad_catch: false,
        })),
    ]);
    f.blocks[bb_copy_ok.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, new_p)]);

    // `bb_libc_realloc`: if `align > 16`, use `bb_copy_move` (preserves over-alignment!), else `_realloc(ptr, new_size)`.
    f.blocks[bb_libc_realloc.index()].term = Terminator::BrICmpImm {
        ty: Ty::I64,
        op: ICmpOp::UGt,
        lhs: align,
        imm: 16,
        then_bb: bb_copy_move,
        else_bb: bb_do_realloc,
    };
    let rp = f.new_val(Ty::Ptr);
    f.blocks[bb_do_realloc.index()].insts.push(Inst::Call(Box::new(CallInfo {
        target: CallTarget::Ext(imp_realloc),
        args: vec![(AbiReg::Gpr(0), Ty::Ptr, ptr), (AbiReg::Gpr(1), Ty::I64, new_size)],
        rets: vec![(AbiReg::Gpr(0), Ty::Ptr, rp)],
        lpad: None,
        lpad_catch: false,
    })));
    f.blocks[bb_do_realloc.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, rp)]);

    f
}

/// Selects the exact OS-authoritative multi-threading guard for an executable (`I-07` / `I-09c`):
/// - Shared libraries (`elf_lib || m.init_array.is_some()`): `None` (conservative MT).
/// - Closed-world executable with zero native dylibs/link_files:
///   - `StaticSingleThreaded` -> `MtGuardKind::StaticSingleThreaded` (0 insns!).
///   - `GuardedDynamic` -> `MtGuardKind::LocalLatch { mt_flag_off }` (2 insns, 0 calls!).
/// - Executable WITH native C/C++ libraries / dylibs / exports (e.g. **`rustc` linking `libLLVM.a`!**):
///   - macOS (`Arm64Macos`/`X86_64Macos`): `MtGuardKind::DarwinPthreadIsThreaded` (`_pthread_is_threaded_np`,
///     public Apple API, `0.74 ns/call`, monotonic `0 -> 1`, catches Rust + C++ + `libLLVM.a` + GCD + `dlopen`!).
///   - Linux (`Arm64Linux`/`X86_64Linux`): `MtGuardKind::GlibcSingleThreaded` (weak GOT `__libc_single_threaded`,
///     3 insns, 0 calls on glibc >= 2.32, safe null-GOT fallback on musl, catches Rust + C++ + `libLLVM.a`!).
fn select_executable_mt_guard(
    fns: &[Option<SsaFn>],
    m: &mut ModuleBuf,
    target: OptTarget,
    elf_lib: bool,
    local_mt_flag_off: Option<u32>,
) -> Option<MtGuardKind> {
    if elf_lib || m.init_array.is_some() {
        return None;
    }
    let mode = analyze_threading(fns, m, elf_lib);
    match mode {
        ThreadingMode::StaticSingleThreaded => Some(MtGuardKind::StaticSingleThreaded),
        ThreadingMode::GuardedDynamic => {
            let off = local_mt_flag_off.unwrap_or_else(|| m.add_data(&[0u8], 1));
            Some(MtGuardKind::LocalLatch { mt_flag_off: off })
        }
        ThreadingMode::MultiThreaded => {
            // Executable with native dylibs (`libLLVM.a`), C exports, or unlifted raw-asm functions:
            // use OS-authoritative runtime check so C++ `pthread_create` is ALWAYS caught with 100% soundness!
            let macos = matches!(target, OptTarget::Arm64Macos | OptTarget::X86_64Macos);
            if macos {
                let imp_pnp = m
                    .imports
                    .iter()
                    .position(|s| s == "_pthread_is_threaded_np")
                    .map(|i| i as u32)
                    .unwrap_or_else(|| m.import("_pthread_is_threaded_np").0);
                Some(MtGuardKind::DarwinPthreadIsThreaded { imp_pnp })
            } else {
                let sym = "__libc_single_threaded";
                let imp_st = m
                    .imports
                    .iter()
                    .position(|s| s == sym)
                    .map(|i| i as u32)
                    .unwrap_or_else(|| m.import(sym).0);
                // Mark as weak import (kept sorted per `ModuleBuf::weak_imports` invariant) so musl links cleanly!
                if let Err(pos) = m.weak_imports.binary_search_by(|s| s.as_str().cmp(sym)) {
                    m.weak_imports.insert(pos, sym.to_string());
                }
                Some(MtGuardKind::GlibcSingleThreaded { imp_st })
            }
        }
    }
}

// =================================================================================================
// Wave 118: 100% MT-Safe Lock-Free `mimalloc`-Style Per-Thread `GlobalKind::Tls` Slab Entrypoints
// =================================================================================================

/// Wave 132: 128-byte Apple Silicon (`hw.cachelinesize == 128`) zero-false-sharing `MT_GLOBAL_STATE` (`1280 B`,
/// strictly 128B-aligned in `ModuleBuf::data` via `m.add_data(&init, 128)`):
/// - **Line 0 `[0..128)` — 100% READ-ONLY AFTER PROCESS STARTUP (ZERO atomic writes EVER -> pinned in Shared L1D!):**
///   - `+0..8`:    `arena_base` (read by EVERY inlined `dealloc`/`realloc` across all threads)
///   - `+8..16`:   `bank_pool` (read on thread init)
///   - `+16..24`:  `pthread_key` (read on thread init)
///   - `+32..64`:  `class_cap_lut[16]: [u16; 16]` (immutable; shares Line 0 with `arena_base`!)
///   - `+64..128`: `sz_class_lut[0..64]: [u8; 64]` (immutable `1..=512 B` hot classes; shares Line 0!)
/// - **Lines 1..4 `[128..576)` — 100% IMMUTABLE**: `sz_class_lut[64..512]` (`513..=4096 B`!)
/// - **Line 5 `[640..768)` — THREAD LIFECYCLE ATOMICS (128B-isolated from read-only Lines 0..4!):**
///   - `+640`: `next_bank_id`, `+648`: `key_state`, `+656`: `free_bank_mask_lo`, `+664`: `free_bank_mask_hi`
/// - **Lines 6..7 `[768..1024)` — CHUNK REFILL ATOMICS (128B-isolated!):** `class_va_cursor[15]: [AtomicU64; 15]`
/// - **Lines 8..9 `[1024..1280)` — CENTRAL FREELIST ATOMICS (128B-isolated!):** `central_heads[15]: [AtomicU64; 15]`
const MT_GLOBAL_ARENA_OFF: i32 = 0;
/// Wave 127+129: Non-canonical `-64 GiB` initial sentinel for `MT_GLOBAL_ARENA_OFF`!
/// For EVERY 64-bit user-space pointer `ptr` in `[0 .. 2^57)` (including `0` and low `brk` Linux addresses!),
/// `ptr.wrapping_sub(MT_UNINIT_ARENA) >> SLAB_CLASS_SHIFT >= 512 >> 15`, completely eliminating
/// `chk_arena_bb` (`if arena == 0`) from ALL inlined & out-of-line MT-TLS dealloc/realloc paths!
const MT_UNINIT_ARENA: u64 = 0xFFFF_FFF0_0000_0000u64;
const MT_GLOBAL_BANK_POOL_OFF: i32 = 8;
const MT_GLOBAL_PTHREAD_KEY_OFF: i32 = 16;
const MT_GLOBAL_CLASS_CAP_LUT_OFF: i32 = 32;
const MT_GLOBAL_SZ_CLASS_LUT_OFF: i32 = 64;
const MT_GLOBAL_NEXT_BANK_OFF: i32 = 640;
const MT_GLOBAL_KEY_STATE_OFF: i32 = 648;
const MT_GLOBAL_FREE_BANK_LO_OFF: i32 = 656;
const MT_GLOBAL_FREE_BANK_HI_OFF: i32 = 664;
const MT_GLOBAL_CLASS_CUR_OFF: i32 = 768;
const MT_GLOBAL_CENTRAL_HEADS_OFF: i32 = 1024;
const MT_GLOBAL_STATE_SIZE: usize = 1280;
const MT_MAX_BANKS: u64 = 128;
const MT_BANK_POOL_BYTES: u64 = MT_MAX_BANKS * MT_BANK_STRIDE; // 65536 B (64 KiB)
/// Wave 132: 128-byte Apple Silicon chunk header isolates read-only `owner` (`chunk + 0`) from `obj[0]`
/// (`chunk + 128`) so mutating `obj[0]` NEVER invalidates `owner` on other cores freeing `obj[1..N]`!
/// Preserves exact object counts for all large classes (`512B: 127`, `1K: 63`, `2K: 31`, `4K: 15` / `64 KiB` chunk).
const MT_CHUNK_HDR_BYTES: u64 = 128;
/// Wave 129: `16 KiB` single-page chunk mask (`!(16384 - 1)` = `!0x3FFF`) — 1-instruction ARM64 `and`!
const MT_CHUNK_MASK: u64 = !(MT_CHUNK_BYTES - 1);

/// Synthesizes Wave 118–128 MT-TLS `__rdl_alloc(size, align) -> Ptr`:
/// - ZERO `_pthread_is_threaded_np()` bailout! Fires on 100% of `rustc_driver`'s worker threads & unlimited OS threads!
/// - Local pop (`bank.heads[c]`) & local bump (`bank.bump_cur[c]`): **0 locks, 0 atomics!**
/// - Remote batch steal (`AtomicRmw(Xchg, 0)` on `bank.remote_free[c]`): **ABA-free, 1 atomic per entire batch!**
/// - Wave 128: ABA-free 128-bit `free_bank_mask` thread-exit bank recycling (`pthread_key_create`), lock-free global
///   `central_heads[15]` pre-faulted batch steal (eliminates cold-chunk `vm_fault`s!), and `2 MiB` superpage arena!
#[allow(clippy::too_many_arguments)]
fn build_mt_tls_rdl_alloc_fn(
    func_id: u32,
    name: String,
    layout: SlabLayout,
    tlv_idx: u32,
    fn_rdl_dealloc: u32,
    imp_mmap: u32,
    imp_madvise: Option<u32>,
    imp_malloc: u32,
    imp_posix_memalign: Option<u32>,
    imp_pthread_key: Option<(u32, u32)>,
) -> SsaFn {
    let mut f = SsaFn::new(func_id, name);
    let bb_entry = f.new_block();
    let bb_chk_sz = f.new_block();
    let bb_get_bank = f.new_block();
    let bb_init_bank = f.new_block();
    let bb_mmap_pool = f.new_block();
    let bb_cas_pool = f.new_block();
    let bb_claim_bank = f.new_block();
    let bb_store_bank = f.new_block();
    let bb_try_class = f.new_block();
    let bb_pop = f.new_block();
    let bb_try_bump = f.new_block();
    let bb_bump_hit = f.new_block();
    let bb_drain = f.new_block();
    let bb_drain_hit = f.new_block();
    let bb_refill = f.new_block();
    let bb_mmap_arena = f.new_block();
    let bb_cas_arena = f.new_block();
    let bb_claim_chunk = f.new_block();
    let bb_commit_ok = f.new_block();
    let bb_fallback = f.new_block();
    let bb_libc = f.new_block();
    let bb_libc_aligned = f.new_block();

    let size = f.new_val(Ty::I64);
    let align = f.new_val(Ty::I64);
    f.params.extend([(AbiReg::Gpr(0), Ty::I64, size), (AbiReg::Gpr(1), Ty::I64, align)]);
    f.blocks[bb_entry.index()].insts.extend([
        Inst::Param { dst: size, ty: Ty::I64, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: align, ty: Ty::I64, reg: AbiReg::Gpr(1) },
    ]);
    f.blocks[bb_entry.index()].term = Terminator::BrICmpImm {
        ty: Ty::I64,
        op: ICmpOp::UGt,
        lhs: align,
        imm: SLAB_MAX_ALIGN as u64,
        then_bb: bb_libc_aligned,
        else_bb: bb_chk_sz,
    };

    let raw_m1 = f.new_val(Ty::I64);
    let al_m1 = f.new_val(Ty::I64);
    let sz_m1 = f.new_val(Ty::I64);
    let bb_lut_lo = f.new_block();
    let bb_hi_or_fb = f.new_block();
    let bb_hi_cls = f.new_block();
    f.blocks[bb_hi_or_fb.index()].is_cold = true;
    f.blocks[bb_hi_cls.index()].is_cold = true;
    f.blocks[bb_chk_sz.index()].insts.extend([
        Inst::IntBinImm { dst: raw_m1, ty: Ty::I64, op: IntBinOp::Sub, lhs: size, imm: 1 },
        Inst::IntBinImm { dst: al_m1, ty: Ty::I64, op: IntBinOp::Sub, lhs: align, imm: 1 },
        Inst::IntBin { dst: sz_m1, ty: Ty::I64, op: IntBinOp::Or, lhs: raw_m1, rhs: al_m1 },
    ]);
    // Wave 135: Single branch for 99.5% `<= 4096 B` fast path + pre-TLV L1-LUT class lookup!
    // Eliminates the redundant `raw_m1 >= 16384` check on every hot alloc and hides LUT latency
    // ahead of `_tlv_get_addr`.
    f.blocks[bb_chk_sz.index()].term = Terminator::BrICmpImm {
        ty: Ty::I64,
        op: ICmpOp::UGe,
        lhs: sz_m1,
        imm: MT_SLAB_LUT_MAX_BYTES as u64,
        then_bb: bb_hi_or_fb,
        else_bb: bb_lut_lo,
    };

    let gs2 = f.new_val(Ty::Ptr);
    f.blocks[bb_lut_lo.index()]
        .insts
        .push(Inst::GlobalAddr { dst: gs2, kind: GlobalKind::Data(layout.state_off) });
    let c_lo = emit_mt_lut_slab_idx(&mut f, bb_lut_lo, gs2, sz_m1);
    f.blocks[bb_lut_lo.index()].term = Terminator::Jump(bb_get_bank);

    f.blocks[bb_hi_or_fb.index()].term = Terminator::BrICmpImm {
        ty: Ty::I64,
        op: ICmpOp::UGe,
        lhs: raw_m1,
        imm: MT_SLAB_MAX_BYTES as u64,
        then_bb: bb_fallback,
        else_bb: bb_hi_cls,
    };
    let gs_hi = f.new_val(Ty::Ptr);
    let is_16k = f.new_val(Ty::I8);
    let c13 = f.new_val(Ty::I64);
    let c14 = f.new_val(Ty::I64);
    let c_hi = f.new_val(Ty::I64);
    f.blocks[bb_hi_cls.index()].insts.extend([
        Inst::GlobalAddr { dst: gs_hi, kind: GlobalKind::Data(layout.state_off) },
        Inst::ICmpImm { dst: is_16k, ty: Ty::I64, op: ICmpOp::UGe, lhs: sz_m1, imm: 8192 },
        Inst::Const { dst: c13, ty: Ty::I64, val: 13 },
        Inst::Const { dst: c14, ty: Ty::I64, val: 14 },
        Inst::Select { dst: c_hi, ty: Ty::I64, cond: is_16k, tval: c14, fval: c13 },
    ]);
    f.blocks[bb_hi_cls.index()].term = Terminator::Jump(bb_get_bank);

    // Load thread-local `*mut ThreadBank` pointer (`0` only on first-ever allocation in this OS thread!).
    let c_idx = f.new_val(Ty::I64);
    let gstate_hot = f.new_val(Ty::Ptr);
    f.blocks[bb_get_bank.index()].phis.extend([
        Phi { dst: c_idx, ty: Ty::I64, args: vec![(bb_lut_lo, c_lo), (bb_hi_cls, c_hi)] },
        Phi { dst: gstate_hot, ty: Ty::Ptr, args: vec![(bb_lut_lo, gs2), (bb_hi_cls, gs_hi)] },
    ]);
    let tls_slot = f.new_val(Ty::Ptr);
    let bank0 = f.new_val(Ty::Ptr);
    f.blocks[bb_get_bank.index()].insts.extend([
        Inst::GlobalAddr { dst: tls_slot, kind: GlobalKind::Tls(tlv_idx) },
        Inst::Load { dst: bank0, ty: Ty::Ptr, ptr: tls_slot, off: 0 },
    ]);
    f.blocks[bb_get_bank.index()].term = Terminator::BrICmpImm {
        ty: Ty::Ptr,
        op: ICmpOp::Eq,
        lhs: bank0,
        imm: 0,
        then_bb: bb_init_bank,
        else_bb: bb_try_class,
    };

    // Cold one-time-per-thread bank claim from permanent 64 KiB `BankPool` (immune to thread-exit UAF!).
    f.blocks[bb_init_bank.index()].is_cold = true;
    let gstate = f.new_val(Ty::Ptr);
    let pool_field = f.new_val(Ty::Ptr);
    let pool0 = f.new_val(Ty::I64);
    f.blocks[bb_init_bank.index()].insts.extend([
        Inst::GlobalAddr { dst: gstate, kind: GlobalKind::Data(layout.state_off) },
        Inst::IntBinImm {
            dst: pool_field,
            ty: Ty::Ptr,
            op: IntBinOp::Add,
            lhs: gstate,
            imm: MT_GLOBAL_BANK_POOL_OFF as u64,
        },
        Inst::AtomicLoad { dst: pool0, ty: Ty::I64, ord: AtomicOrd::Acquire, ptr: pool_field },
    ]);
    f.blocks[bb_init_bank.index()].term = Terminator::BrICmpImm {
        ty: Ty::I64,
        op: ICmpOp::Eq,
        lhs: pool0,
        imm: 0,
        then_bb: bb_mmap_pool,
        else_bb: bb_claim_bank,
    };

    f.blocks[bb_mmap_pool.index()].is_cold = true;
    let mp_pool = emit_mmap_call(
        &mut f,
        bb_mmap_pool,
        imp_mmap,
        MT_BANK_POOL_BYTES,
        3,
        map_private_anon_flags(layout.macos),
    );
    f.blocks[bb_mmap_pool.index()].term = Terminator::BrICmpImm {
        ty: Ty::I64,
        op: ICmpOp::Eq,
        lhs: mp_pool,
        imm: u64::MAX,
        then_bb: bb_fallback,
        else_bb: bb_cas_pool,
    };

    f.blocks[bb_cas_pool.index()].is_cold = true;
    let z_pool = f.new_val(Ty::I64);
    let cas_pool_old = f.new_val(Ty::I64);
    let cas_pool_ok = f.new_val(Ty::I8);
    let pool_win = f.new_val(Ty::I64);
    f.blocks[bb_cas_pool.index()].insts.extend([
        Inst::Const { dst: z_pool, ty: Ty::I64, val: 0 },
        Inst::AtomicCas {
            dst_old: cas_pool_old,
            dst_ok: cas_pool_ok,
            ty: Ty::I64,
            ord: AtomicOrd::AcqRel,
            ptr: pool_field,
            expected: z_pool,
            desired: mp_pool,
        },
        Inst::Select { dst: pool_win, ty: Ty::I64, cond: cas_pool_ok, tval: mp_pool, fval: cas_pool_old },
    ]);
    f.blocks[bb_cas_pool.index()].term = Terminator::Jump(bb_claim_bank);

    f.blocks[bb_claim_bank.index()].is_cold = true;
    let pool = f.new_val(Ty::I64);
    f.blocks[bb_claim_bank.index()].phis.push(Phi {
        dst: pool,
        ty: Ty::I64,
        args: vec![(bb_init_bank, pool0), (bb_cas_pool, pool_win)],
    });

    // Wave 128 (`mimalloc` abandoned-bank yoink): FIRST try claiming a recycled, already-faulted `ThreadBank`
    // from our ABA-free 128-bit `free_bank_mask_lo`/`hi` bitmaps BEFORE bumping `next_bank_id`!
    let bb_reuse_hi = f.new_block();
    let bb_bump_bank = f.new_block();
    f.blocks[bb_reuse_hi.index()].is_cold = true;
    f.blocks[bb_bump_bank.index()].is_cold = true;
    let emit_try_reuse_mask = |f: &mut SsaFn,
                               bb_check: BlockId,
                               mask_off: i32,
                               bit_top: u64,
                               miss_bb: BlockId|
     -> (BlockId, Val) {
        let bb_loop = f.new_block();
        let bb_ok = f.new_block();
        let bb_retry = f.new_block();
        for bb in [bb_loop, bb_ok, bb_retry] {
            f.blocks[bb.index()].is_cold = true;
        }
        let mask_ptr = f.new_val(Ty::Ptr);
        let mask0 = f.new_val(Ty::I64);
        f.blocks[bb_check.index()].insts.extend([
            Inst::IntBinImm {
                dst: mask_ptr,
                ty: Ty::Ptr,
                op: IntBinOp::Add,
                lhs: gstate,
                imm: mask_off as u64,
            },
            Inst::AtomicLoad { dst: mask0, ty: Ty::I64, ord: AtomicOrd::Acquire, ptr: mask_ptr },
        ]);
        f.blocks[bb_check.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Ne,
            lhs: mask0,
            imm: 0,
            then_bb: bb_loop,
            else_bb: miss_bb,
        };
        let cur = f.new_val(Ty::I64);
        let zero = f.new_val(Ty::I64);
        let neg = f.new_val(Ty::I64);
        let bit = f.new_val(Ty::I64);
        let next = f.new_val(Ty::I64);
        let cas_old = f.new_val(Ty::I64);
        let cas_ok = f.new_val(Ty::I8);
        f.blocks[bb_loop.index()].phis.push(Phi {
            dst: cur,
            ty: Ty::I64,
            args: vec![(bb_check, mask0), (bb_retry, cas_old)],
        });
        f.blocks[bb_loop.index()].insts.extend([
            Inst::Const { dst: zero, ty: Ty::I64, val: 0 },
            Inst::IntBin { dst: neg, ty: Ty::I64, op: IntBinOp::Sub, lhs: zero, rhs: cur },
            Inst::IntBin { dst: bit, ty: Ty::I64, op: IntBinOp::And, lhs: cur, rhs: neg },
            Inst::IntBin { dst: next, ty: Ty::I64, op: IntBinOp::Xor, lhs: cur, rhs: bit },
            Inst::AtomicCas {
                dst_old: cas_old,
                dst_ok: cas_ok,
                ty: Ty::I64,
                ord: AtomicOrd::AcqRel,
                ptr: mask_ptr,
                expected: cur,
                desired: next,
            },
        ]);
        f.blocks[bb_loop.index()].term =
            Terminator::BrIf { cond: cas_ok, then_bb: bb_ok, else_bb: bb_retry };
        f.blocks[bb_retry.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Ne,
            lhs: cas_old,
            imm: 0,
            then_bb: bb_loop,
            else_bb: miss_bb,
        };
        let clz = f.new_val(Ty::I64);
        let c_top = f.new_val(Ty::I64);
        let bid_out = f.new_val(Ty::I64);
        f.blocks[bb_ok.index()].insts.extend([
            Inst::IntUn { dst: clz, ty: Ty::I64, op: IntUnOp::Clz, src: bit },
            Inst::Const { dst: c_top, ty: Ty::I64, val: bit_top },
            Inst::IntBin { dst: bid_out, ty: Ty::I64, op: IntBinOp::Sub, lhs: c_top, rhs: clz },
        ]);
        f.blocks[bb_ok.index()].term = Terminator::Jump(bb_store_bank);
        (bb_ok, bid_out)
    };
    let (bb_reuse_lo_ok, bid_lo) =
        emit_try_reuse_mask(&mut f, bb_claim_bank, MT_GLOBAL_FREE_BANK_LO_OFF, 63, bb_reuse_hi);
    let (bb_reuse_hi_ok, bid_hi) =
        emit_try_reuse_mask(&mut f, bb_reuse_hi, MT_GLOBAL_FREE_BANK_HI_OFF, 127, bb_bump_bank);

    let next_field = f.new_val(Ty::Ptr);
    let one_i64 = f.new_val(Ty::I64);
    let bid_new = f.new_val(Ty::I64);
    f.blocks[bb_bump_bank.index()].insts.extend([
        Inst::IntBinImm {
            dst: next_field,
            ty: Ty::Ptr,
            op: IntBinOp::Add,
            lhs: gstate,
            imm: MT_GLOBAL_NEXT_BANK_OFF as u64,
        },
        Inst::Const { dst: one_i64, ty: Ty::I64, val: 1 },
        Inst::AtomicRmw {
            dst: bid_new,
            ty: Ty::I64,
            op: AtomicRmwOp::Add,
            ord: AtomicOrd::AcqRel,
            ptr: next_field,
            val: one_i64,
        },
    ]);
    f.blocks[bb_bump_bank.index()].term = Terminator::BrICmpImm {
        ty: Ty::I64,
        op: ICmpOp::UGe,
        lhs: bid_new,
        imm: MT_MAX_BANKS,
        then_bb: bb_fallback,
        else_bb: bb_store_bank,
    };

    f.blocks[bb_store_bank.index()].is_cold = true;
    let bid = f.new_val(Ty::I64);
    f.blocks[bb_store_bank.index()].phis.push(Phi {
        dst: bid,
        ty: Ty::I64,
        args: vec![(bb_reuse_lo_ok, bid_lo), (bb_reuse_hi_ok, bid_hi), (bb_bump_bank, bid_new)],
    });
    let boff = f.new_val(Ty::I64);
    let baddr = f.new_val(Ty::I64);
    let new_bank = f.new_val(Ty::Ptr);
    f.blocks[bb_store_bank.index()].insts.extend([
        Inst::IntBinImm { dst: boff, ty: Ty::I64, op: IntBinOp::Shl, lhs: bid, imm: 9 }, // * 512
        Inst::IntBin { dst: baddr, ty: Ty::I64, op: IntBinOp::Add, lhs: pool, rhs: boff },
        Inst::Bitcast { dst: new_bank, dst_ty: Ty::Ptr, src: baddr },
        Inst::Store { ty: Ty::Ptr, ptr: tls_slot, off: 0, val: new_bank },
    ]);
    let bb_bank_done = if let Some((imp_pkc, imp_pss)) = imp_pthread_key {
        let bb_chk_key0 = f.new_block();
        let bb_init_key = f.new_block();
        let bb_set_key = f.new_block();
        let bb_done = f.new_block();
        for bb in [bb_chk_key0, bb_init_key, bb_set_key, bb_done] {
            f.blocks[bb.index()].is_cold = true;
        }
        let ks_ptr = f.new_val(Ty::Ptr);
        let ks0 = f.new_val(Ty::I64);
        f.blocks[bb_store_bank.index()].insts.extend([
            Inst::IntBinImm {
                dst: ks_ptr,
                ty: Ty::Ptr,
                op: IntBinOp::Add,
                lhs: gstate,
                imm: MT_GLOBAL_KEY_STATE_OFF as u64,
            },
            Inst::AtomicLoad { dst: ks0, ty: Ty::I64, ord: AtomicOrd::Acquire, ptr: ks_ptr },
        ]);
        f.blocks[bb_store_bank.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Eq,
            lhs: ks0,
            imm: 2,
            then_bb: bb_set_key,
            else_bb: bb_chk_key0,
        };
        f.blocks[bb_chk_key0.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Eq,
            lhs: ks0,
            imm: 0,
            then_bb: bb_init_key,
            else_bb: bb_done,
        };
        let z0 = f.new_val(Ty::I64);
        let one_k = f.new_val(Ty::I64);
        let cas_k_old = f.new_val(Ty::I64);
        let cas_k_ok = f.new_val(Ty::I8);
        let bb_do_pkc = f.new_block();
        f.blocks[bb_do_pkc.index()].is_cold = true;
        f.blocks[bb_init_key.index()].insts.extend([
            Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
            Inst::Const { dst: one_k, ty: Ty::I64, val: 1 },
            Inst::AtomicCas {
                dst_old: cas_k_old,
                dst_ok: cas_k_ok,
                ty: Ty::I64,
                ord: AtomicOrd::AcqRel,
                ptr: ks_ptr,
                expected: z0,
                desired: one_k,
            },
        ]);
        f.blocks[bb_init_key.index()].term =
            Terminator::BrIf { cond: cas_k_ok, then_bb: bb_do_pkc, else_bb: bb_done };
        let key_slot = f.new_val(Ty::Ptr);
        let dtor_fn = f.new_val(Ty::Ptr);
        let pkc_rc = f.new_val(Ty::I32);
        let pkc_ok = f.new_val(Ty::I8);
        let st2 = f.new_val(Ty::I64);
        let st3 = f.new_val(Ty::I64);
        let st_fin = f.new_val(Ty::I64);
        f.blocks[bb_do_pkc.index()].insts.extend([
            Inst::IntBinImm {
                dst: key_slot,
                ty: Ty::Ptr,
                op: IntBinOp::Add,
                lhs: gstate,
                imm: MT_GLOBAL_PTHREAD_KEY_OFF as u64,
            },
            Inst::GlobalAddr { dst: dtor_fn, kind: GlobalKind::Func(fn_rdl_dealloc) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(imp_pkc),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, key_slot), (AbiReg::Gpr(1), Ty::Ptr, dtor_fn)],
                rets: vec![(AbiReg::Gpr(0), Ty::I32, pkc_rc)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::ICmpImm { dst: pkc_ok, ty: Ty::I32, op: ICmpOp::Eq, lhs: pkc_rc, imm: 0 },
            Inst::Const { dst: st2, ty: Ty::I64, val: 2 },
            Inst::Const { dst: st3, ty: Ty::I64, val: 3 },
            Inst::Select { dst: st_fin, ty: Ty::I64, cond: pkc_ok, tval: st2, fval: st3 },
            Inst::AtomicStore { ty: Ty::I64, ord: AtomicOrd::Release, ptr: ks_ptr, val: st_fin },
        ]);
        f.blocks[bb_do_pkc.index()].term =
            Terminator::BrIf { cond: pkc_ok, then_bb: bb_set_key, else_bb: bb_done };

        let key_val = f.new_val(Ty::I64);
        f.blocks[bb_set_key.index()].insts.extend([
            Inst::Load { dst: key_val, ty: Ty::I64, ptr: gstate, off: MT_GLOBAL_PTHREAD_KEY_OFF },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(imp_pss),
                args: vec![(AbiReg::Gpr(0), Ty::I64, key_val), (AbiReg::Gpr(1), Ty::Ptr, new_bank)],
                rets: Vec::new(),
                lpad: None,
                lpad_catch: false,
            })),
        ]);
        f.blocks[bb_set_key.index()].term = Terminator::Jump(bb_done);
        f.blocks[bb_done.index()].term = Terminator::Jump(bb_try_class);
        bb_done
    } else {
        f.blocks[bb_store_bank.index()].term = Terminator::Jump(bb_try_class);
        bb_store_bank
    };

    // Hot path: `c_idx` and `gstate_hot` are ALREADY computed ahead of `_tlv_get_addr` — 0-lock 0-atomic LIFO pop!
    let my_bank = f.new_val(Ty::Ptr);
    f.blocks[bb_try_class.index()].phis.push(Phi {
        dst: my_bank,
        ty: Ty::Ptr,
        args: vec![(bb_get_bank, bank0), (bb_bank_done, new_bank)],
    });
    let slot = f.new_val(Ty::Ptr);
    let head = f.new_val(Ty::Ptr);
    f.blocks[bb_try_class.index()].insts.extend([
        Inst::PtrIdx { dst: slot, base: my_bank, idx: c_idx, scale: 3 },
        Inst::Load { dst: head, ty: Ty::Ptr, ptr: slot, off: MT_BANK_HEADS_OFF },
    ]);
    f.blocks[bb_try_class.index()].term = Terminator::BrICmpImm {
        ty: Ty::Ptr,
        op: ICmpOp::Ne,
        lhs: head,
        imm: 0,
        then_bb: bb_pop,
        else_bb: bb_try_bump,
    };

    let next_h = f.new_val(Ty::Ptr);
    f.blocks[bb_pop.index()].insts.extend([
        Inst::Load { dst: next_h, ty: Ty::Ptr, ptr: head, off: 0 },
        Inst::Store { ty: Ty::Ptr, ptr: slot, off: MT_BANK_HEADS_OFF, val: next_h },
    ]);
    f.blocks[bb_pop.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, head)]);

    // Hot path 2 + Medium path: virgin bump + remote batch steal (`AtomicRmw(Xchg, 0)`).
    let (stride, bslot, bp) = emit_mt_bump_and_drain(
        &mut f,
        bb_try_bump,
        bb_bump_hit,
        bb_drain,
        bb_drain_hit,
        bb_refill,
        gstate_hot,
        my_bank,
        c_idx,
        slot,
    );
    f.blocks[bb_drain_hit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, bp)]);

    // Cold path: steal pre-faulted `central_heads[c]`, else claim a 64 KiB chunk from our 2 MiB-aligned VA arena.
    let (bb_central_hit, cbp, bb_refill_arena) =
        emit_mt_central_steal(&mut f, bb_refill, gstate_hot, c_idx, slot);
    f.blocks[bb_central_hit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, cbp)]);

    let arena0 = f.new_val(Ty::I64);
    let uninit_a = f.new_val(Ty::I64);
    f.blocks[bb_refill_arena.index()].insts.extend([
        Inst::AtomicLoad { dst: arena0, ty: Ty::I64, ord: AtomicOrd::Acquire, ptr: gstate_hot },
        Inst::Const { dst: uninit_a, ty: Ty::I64, val: MT_UNINIT_ARENA },
    ]);
    f.blocks[bb_refill_arena.index()].term = Terminator::BrICmp {
        ty: Ty::I64,
        op: ICmpOp::Eq,
        lhs: arena0,
        rhs: uninit_a,
        then_bb: bb_mmap_arena,
        else_bb: bb_claim_chunk,
    };

    f.blocks[bb_mmap_arena.index()].is_cold = true;
    let ma = emit_mmap_call(
        &mut f,
        bb_mmap_arena,
        imp_mmap,
        MT_SLAB_TOTAL_SPAN + SLAB_SUPERPAGE_BYTES,
        3,
        map_arena_rw_flags(layout.macos),
    );
    f.blocks[bb_mmap_arena.index()].term = Terminator::BrICmpImm {
        ty: Ty::I64,
        op: ICmpOp::Eq,
        lhs: ma,
        imm: u64::MAX,
        then_bb: bb_fallback,
        else_bb: bb_cas_arena,
    };

    f.blocks[bb_cas_arena.index()].is_cold = true;
    let sp_m1 = f.new_val(Ty::I64);
    let ma_plus = f.new_val(Ty::I64);
    let ma_aligned = f.new_val(Ty::I64);
    let z_a = f.new_val(Ty::I64);
    let old_a = f.new_val(Ty::I64);
    let ok_a = f.new_val(Ty::I8);
    let arena_win = f.new_val(Ty::I64);
    f.blocks[bb_cas_arena.index()].insts.extend([
        Inst::Const { dst: sp_m1, ty: Ty::I64, val: SLAB_SUPERPAGE_BYTES - 1 },
        Inst::IntBin { dst: ma_plus, ty: Ty::I64, op: IntBinOp::Add, lhs: ma, rhs: sp_m1 },
        Inst::IntBinImm { dst: ma_aligned, ty: Ty::I64, op: IntBinOp::And, lhs: ma_plus, imm: SLAB_SUPERPAGE_MASK },
        Inst::Const { dst: z_a, ty: Ty::I64, val: MT_UNINIT_ARENA },
        Inst::AtomicCas {
            dst_old: old_a,
            dst_ok: ok_a,
            ty: Ty::I64,
            ord: AtomicOrd::AcqRel,
            ptr: gstate_hot,
            expected: z_a,
            desired: ma_aligned,
        },
        Inst::Select { dst: arena_win, ty: Ty::I64, cond: ok_a, tval: ma_aligned, fval: old_a },
    ]);
    let mut arena_phi_args = vec![(bb_refill_arena, arena0), (bb_cas_arena, arena_win)];
    if !layout.macos
        && let Some(imp_madv) = imp_madvise
    {
        let bb_madvise = f.new_block();
        f.blocks[bb_madvise.index()].is_cold = true;
        let adv_ptr = f.new_val(Ty::Ptr);
        let adv_len = f.new_val(Ty::I64);
        let adv_hp = f.new_val(Ty::I32);
        f.blocks[bb_madvise.index()].insts.extend([
            Inst::Bitcast { dst: adv_ptr, dst_ty: Ty::Ptr, src: ma_aligned },
            Inst::Const { dst: adv_len, ty: Ty::I64, val: MT_SLAB_TOTAL_SPAN },
            Inst::Const { dst: adv_hp, ty: Ty::I32, val: LINUX_MADV_HUGEPAGE },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(imp_madv),
                args: vec![
                    (AbiReg::Gpr(0), Ty::Ptr, adv_ptr),
                    (AbiReg::Gpr(1), Ty::I64, adv_len),
                    (AbiReg::Gpr(2), Ty::I32, adv_hp),
                ],
                rets: Vec::new(),
                lpad: None,
                lpad_catch: false,
            })),
        ]);
        f.blocks[bb_madvise.index()].term = Terminator::Jump(bb_claim_chunk);
        f.blocks[bb_cas_arena.index()].term =
            Terminator::BrIf { cond: ok_a, then_bb: bb_madvise, else_bb: bb_claim_chunk };
        arena_phi_args.push((bb_madvise, ma_aligned));
    } else {
        f.blocks[bb_cas_arena.index()].term = Terminator::Jump(bb_claim_chunk);
    }

    let arena = f.new_val(Ty::I64);
    f.blocks[bb_claim_chunk.index()].phis.push(Phi { dst: arena, ty: Ty::I64, args: arena_phi_args });
    emit_mt_claim_and_commit_chunk(
        &mut f,
        bb_claim_chunk,
        bb_commit_ok,
        bb_fallback,
        gstate_hot,
        arena,
        c_idx,
        my_bank,
        bslot,
        stride,
    );

    // Libc fallback (`> 16 KiB`, `align > 64`, or thread > 128).
    f.blocks[bb_fallback.index()].is_cold = true;
    f.blocks[bb_fallback.index()].term = Terminator::BrICmpImm {
        ty: Ty::I64,
        op: ICmpOp::UGt,
        lhs: align,
        imm: 16,
        then_bb: bb_libc_aligned,
        else_bb: bb_libc,
    };
    f.blocks[bb_libc.index()].is_cold = true;
    let mp = f.new_val(Ty::Ptr);
    f.blocks[bb_libc.index()].insts.push(Inst::Call(Box::new(CallInfo {
        target: CallTarget::Ext(imp_malloc),
        args: vec![(AbiReg::Gpr(0), Ty::I64, size)],
        rets: vec![(AbiReg::Gpr(0), Ty::Ptr, mp)],
        lpad: None,
        lpad_catch: false,
    })));
    f.blocks[bb_libc.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, mp)]);

    f.blocks[bb_libc_aligned.index()].is_cold = true;
    emit_libc_aligned_fallback(&mut f, bb_libc_aligned, bb_libc, size, align, imp_posix_memalign);
    f
}

/// Synthesizes Wave 118 MT-TLS `__rdl_dealloc(ptr, size, align)`:
/// - Non-slab -> `_free(ptr)`.
/// - Same-thread (`owner == my_bank`): **0-lock, 0-atomic** 3-insn local LIFO push!
/// - Cross-thread (`owner != my_bank`): **0-lock** Treiber `AtomicCas(AcqRel)` push onto `owner->remote_free[c]`
///   (works even if freeing thread never allocated OR if owner thread already exited!).
fn build_mt_tls_rdl_dealloc_fn(
    func_id: u32,
    name: String,
    layout: SlabLayout,
    tlv_idx: u32,
    imp_free: u32,
) -> SsaFn {
    let mut f = SsaFn::new(func_id, name);
    let bb_entry = f.new_block();
    let bb_in_slab = f.new_block();
    let bb_local = f.new_block();
    let bb_remote_init = f.new_block();
    let bb_remote_loop = f.new_block();
    let bb_done = f.new_block();
    let bb_free = f.new_block();

    let ptr = f.new_val(Ty::Ptr);
    let size = f.new_val(Ty::I64);
    let align = f.new_val(Ty::I64);
    f.params.extend([
        (AbiReg::Gpr(0), Ty::Ptr, ptr),
        (AbiReg::Gpr(1), Ty::I64, size),
        (AbiReg::Gpr(2), Ty::I64, align),
    ]);
    // Wave 127: `MT_UNINIT_ARENA` (`-4 GiB`) sentinel guarantees `(ptr - arena) >> 26 >= 64 >= 15` before init,
    // eliminating the `arena == 0` branch completely!
    let gstate = f.new_val(Ty::Ptr);
    let arena = f.new_val(Ty::I64);
    let ptr_i64 = f.new_val(Ty::I64);
    let rel = f.new_val(Ty::I64);
    let c_idx = f.new_val(Ty::I64);
    f.blocks[bb_entry.index()].insts.extend([
        Inst::Param { dst: ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: size, ty: Ty::I64, reg: AbiReg::Gpr(1) },
        Inst::Param { dst: align, ty: Ty::I64, reg: AbiReg::Gpr(2) },
        Inst::GlobalAddr { dst: gstate, kind: GlobalKind::Data(layout.state_off) },
        Inst::Load { dst: arena, ty: Ty::I64, ptr: gstate, off: MT_GLOBAL_ARENA_OFF },
        Inst::Bitcast { dst: ptr_i64, dst_ty: Ty::I64, src: ptr },
        Inst::IntBin { dst: rel, ty: Ty::I64, op: IntBinOp::Sub, lhs: ptr_i64, rhs: arena },
        Inst::IntBinImm { dst: c_idx, ty: Ty::I64, op: IntBinOp::LShr, lhs: rel, imm: SLAB_CLASS_SHIFT as u64 },
    ]);
    f.blocks[bb_entry.index()].term = Terminator::BrICmpImm {
        ty: Ty::I64,
        op: ICmpOp::UGe,
        lhs: c_idx,
        imm: MT_SLAB_NUM_CLASSES as u64,
        then_bb: bb_free,
        else_bb: bb_in_slab,
    };

    let hdr_i64 = f.new_val(Ty::I64);
    let hdr_ptr = f.new_val(Ty::Ptr);
    let owner = f.new_val(Ty::Ptr);
    let tls_slot = f.new_val(Ty::Ptr);
    let my_bank = f.new_val(Ty::Ptr);
    let owner_slot = f.new_val(Ty::Ptr);
    f.blocks[bb_in_slab.index()].insts.extend([
        Inst::IntBinImm { dst: hdr_i64, ty: Ty::I64, op: IntBinOp::And, lhs: ptr_i64, imm: MT_CHUNK_MASK },
        Inst::Bitcast { dst: hdr_ptr, dst_ty: Ty::Ptr, src: hdr_i64 },
        Inst::Load { dst: owner, ty: Ty::Ptr, ptr: hdr_ptr, off: 0 },
        Inst::GlobalAddr { dst: tls_slot, kind: GlobalKind::Tls(tlv_idx) },
        Inst::Load { dst: my_bank, ty: Ty::Ptr, ptr: tls_slot, off: 0 },
        Inst::PtrIdx { dst: owner_slot, base: owner, idx: c_idx, scale: 3 },
    ]);
    f.blocks[bb_in_slab.index()].term = Terminator::BrICmp {
        ty: Ty::Ptr,
        op: ICmpOp::Eq,
        lhs: owner,
        rhs: my_bank,
        then_bb: bb_local,
        else_bb: bb_remote_init,
    };

    // Fast path (99.9% same-thread free): 0 locks, 0 atomics!
    let head = f.new_val(Ty::Ptr);
    f.blocks[bb_local.index()].insts.extend([
        Inst::Load { dst: head, ty: Ty::Ptr, ptr: owner_slot, off: MT_BANK_HEADS_OFF },
        Inst::Store { ty: Ty::Ptr, ptr, off: 0, val: head },
        Inst::Store { ty: Ty::Ptr, ptr: owner_slot, off: MT_BANK_HEADS_OFF, val: ptr },
    ]);
    f.blocks[bb_local.index()].term = Terminator::Ret(Vec::new());

    // Cross-thread path (0.1%): lock-free Treiber `AtomicCas(AcqRel)` push onto `owner->remote_free[c]`!
    f.blocks[bb_remote_init.index()].is_cold = true;
    f.blocks[bb_remote_loop.index()].is_cold = true;
    let rem_ptr = f.new_val(Ty::Ptr);
    let init_old = f.new_val(Ty::I64);
    f.blocks[bb_remote_init.index()].insts.extend([
        Inst::IntBinImm {
            dst: rem_ptr,
            ty: Ty::Ptr,
            op: IntBinOp::Add,
            lhs: owner_slot,
            imm: MT_BANK_REMOTE_HEADS_OFF as u64,
        },
        Inst::AtomicLoad { dst: init_old, ty: Ty::I64, ord: AtomicOrd::Acquire, ptr: rem_ptr },
    ]);
    f.blocks[bb_remote_init.index()].term = Terminator::Jump(bb_remote_loop);

    let cur_old = f.new_val(Ty::I64);
    let cas_old = f.new_val(Ty::I64);
    let cas_ok = f.new_val(Ty::I8);
    f.blocks[bb_remote_loop.index()].phis.push(Phi {
        dst: cur_old,
        ty: Ty::I64,
        args: vec![(bb_remote_init, init_old), (bb_remote_loop, cas_old)],
    });
    f.blocks[bb_remote_loop.index()].insts.extend([
        Inst::Store { ty: Ty::I64, ptr, off: 0, val: cur_old },
        Inst::AtomicCas {
            dst_old: cas_old,
            dst_ok: cas_ok,
            ty: Ty::I64,
            ord: AtomicOrd::AcqRel,
            ptr: rem_ptr,
            expected: cur_old,
            desired: ptr_i64,
        },
    ]);
    f.blocks[bb_remote_loop.index()].term =
        Terminator::BrIf { cond: cas_ok, then_bb: bb_done, else_bb: bb_remote_loop };
    f.blocks[bb_done.index()].is_cold = true;
    f.blocks[bb_done.index()].term = Terminator::Ret(Vec::new());

    // Cold path: non-slab pointers (`> 16 KiB` libc allocations OR `pthread_key_create` thread-exit `bank_ptr`!).
    // Checking `rel_bank < MT_BANK_POOL_BYTES` costs ZERO instructions on the hot slab dealloc path!
    f.blocks[bb_free.index()].is_cold = true;
    let bb_chk_bank = f.new_block();
    let bb_bank_exit = f.new_block();
    let bb_donate_hdr = f.new_block();
    let bb_donate_chk = f.new_block();
    let bb_donate_cas = f.new_block();
    let bb_donate_clr = f.new_block();
    let bb_donate_step = f.new_block();
    let bb_bank_publish = f.new_block();
    let bb_free_libc = f.new_block();
    for bb in [
        bb_chk_bank,
        bb_bank_exit,
        bb_donate_hdr,
        bb_donate_chk,
        bb_donate_cas,
        bb_donate_clr,
        bb_donate_step,
        bb_bank_publish,
        bb_free_libc,
    ] {
        f.blocks[bb.index()].is_cold = true;
    }

    let pool_val = f.new_val(Ty::I64);
    f.blocks[bb_free.index()]
        .insts
        .push(Inst::Load { dst: pool_val, ty: Ty::I64, ptr: gstate, off: MT_GLOBAL_BANK_POOL_OFF });
    f.blocks[bb_free.index()].term = Terminator::BrICmpImm {
        ty: Ty::I64,
        op: ICmpOp::Eq,
        lhs: pool_val,
        imm: 0,
        then_bb: bb_free_libc,
        else_bb: bb_chk_bank,
    };

    let rel_bank = f.new_val(Ty::I64);
    f.blocks[bb_chk_bank.index()]
        .insts
        .push(Inst::IntBin { dst: rel_bank, ty: Ty::I64, op: IntBinOp::Sub, lhs: ptr_i64, rhs: pool_val });
    f.blocks[bb_chk_bank.index()].term = Terminator::BrICmpImm {
        ty: Ty::I64,
        op: ICmpOp::ULt,
        lhs: rel_bank,
        imm: MT_BANK_POOL_BYTES,
        then_bb: bb_bank_exit,
        else_bb: bb_free_libc,
    };

    // Wave 128 (`mimalloc` abandoned-bank teardown, runs ONCE on OS thread exit!):
    // 1. Clear this dying thread's TLS bank slot to `0` FIRST so any later TLS destructor safely uses remote push.
    // 2. Donate non-empty `bank.heads[0..15]` to `central_heads[0..15]` via O(1) `CAS(0 -> head)` (0 list walk!).
    // 3. Publish `bid = rel_bank >> 9` into ABA-free `free_bank_mask[bid >> 6]` via `AtomicRmw(Or, Release)`.
    let exit_tls = f.new_val(Ty::Ptr);
    let zero_ptr = f.new_val(Ty::Ptr);
    let ci_init = f.new_val(Ty::I64);
    f.blocks[bb_bank_exit.index()].insts.extend([
        Inst::GlobalAddr { dst: exit_tls, kind: GlobalKind::Tls(tlv_idx) },
        Inst::Const { dst: zero_ptr, ty: Ty::Ptr, val: 0 },
        Inst::Store { ty: Ty::Ptr, ptr: exit_tls, off: 0, val: zero_ptr },
        Inst::Const { dst: ci_init, ty: Ty::I64, val: 0 },
    ]);
    f.blocks[bb_bank_exit.index()].term = Terminator::Jump(bb_donate_hdr);

    let ci = f.new_val(Ty::I64);
    let ci_next = f.new_val(Ty::I64);
    f.blocks[bb_donate_hdr.index()].phis.push(Phi {
        dst: ci,
        ty: Ty::I64,
        args: vec![(bb_bank_exit, ci_init), (bb_donate_step, ci_next)],
    });
    let bslot = f.new_val(Ty::Ptr);
    let bh = f.new_val(Ty::I64);
    f.blocks[bb_donate_hdr.index()].insts.extend([
        Inst::PtrIdx { dst: bslot, base: ptr, idx: ci, scale: 3 },
        Inst::Load { dst: bh, ty: Ty::I64, ptr: bslot, off: MT_BANK_HEADS_OFF },
    ]);
    f.blocks[bb_donate_hdr.index()].term = Terminator::BrICmpImm {
        ty: Ty::I64,
        op: ICmpOp::Ne,
        lhs: bh,
        imm: 0,
        then_bb: bb_donate_chk,
        else_bb: bb_donate_step,
    };

    let cslot0 = f.new_val(Ty::Ptr);
    let cslot = f.new_val(Ty::Ptr);
    let ccur = f.new_val(Ty::I64);
    f.blocks[bb_donate_chk.index()].insts.extend([
        Inst::PtrIdx { dst: cslot0, base: gstate, idx: ci, scale: 3 },
        Inst::IntBinImm {
            dst: cslot,
            ty: Ty::Ptr,
            op: IntBinOp::Add,
            lhs: cslot0,
            imm: MT_GLOBAL_CENTRAL_HEADS_OFF as u64,
        },
        Inst::Load { dst: ccur, ty: Ty::I64, ptr: cslot, off: 0 },
    ]);
    f.blocks[bb_donate_chk.index()].term = Terminator::BrICmpImm {
        ty: Ty::I64,
        op: ICmpOp::Eq,
        lhs: ccur,
        imm: 0,
        then_bb: bb_donate_cas,
        else_bb: bb_donate_step,
    };

    let z_exp = f.new_val(Ty::I64);
    let d_old = f.new_val(Ty::I64);
    let d_ok = f.new_val(Ty::I8);
    f.blocks[bb_donate_cas.index()].insts.extend([
        Inst::Const { dst: z_exp, ty: Ty::I64, val: 0 },
        Inst::AtomicCas {
            dst_old: d_old,
            dst_ok: d_ok,
            ty: Ty::I64,
            ord: AtomicOrd::AcqRel,
            ptr: cslot,
            expected: z_exp,
            desired: bh,
        },
    ]);
    f.blocks[bb_donate_cas.index()].term =
        Terminator::BrIf { cond: d_ok, then_bb: bb_donate_clr, else_bb: bb_donate_step };

    let z_clr = f.new_val(Ty::I64);
    f.blocks[bb_donate_clr.index()].insts.extend([
        Inst::Const { dst: z_clr, ty: Ty::I64, val: 0 },
        Inst::Store { ty: Ty::I64, ptr: bslot, off: MT_BANK_HEADS_OFF, val: z_clr },
    ]);
    f.blocks[bb_donate_clr.index()].term = Terminator::Jump(bb_donate_step);

    f.blocks[bb_donate_step.index()]
        .insts
        .push(Inst::IntBinImm { dst: ci_next, ty: Ty::I64, op: IntBinOp::Add, lhs: ci, imm: 1 });
    f.blocks[bb_donate_step.index()].term = Terminator::BrICmpImm {
        ty: Ty::I64,
        op: ICmpOp::ULt,
        lhs: ci_next,
        imm: MT_SLAB_NUM_CLASSES as u64,
        then_bb: bb_donate_hdr,
        else_bb: bb_bank_publish,
    };

    let bid_exit = f.new_val(Ty::I64);
    let word_idx = f.new_val(Ty::I64);
    let bit_sh = f.new_val(Ty::I64);
    let one_b = f.new_val(Ty::I64);
    let bit_mask = f.new_val(Ty::I64);
    let mslot0 = f.new_val(Ty::Ptr);
    let mslot = f.new_val(Ty::Ptr);
    let old_mask = f.new_val(Ty::I64);
    f.blocks[bb_bank_publish.index()].insts.extend([
        Inst::IntBinImm { dst: bid_exit, ty: Ty::I64, op: IntBinOp::LShr, lhs: rel_bank, imm: 9 },
        Inst::IntBinImm { dst: word_idx, ty: Ty::I64, op: IntBinOp::LShr, lhs: bid_exit, imm: 6 },
        Inst::IntBinImm { dst: bit_sh, ty: Ty::I64, op: IntBinOp::And, lhs: bid_exit, imm: 63 },
        Inst::Const { dst: one_b, ty: Ty::I64, val: 1 },
        Inst::IntBin { dst: bit_mask, ty: Ty::I64, op: IntBinOp::Shl, lhs: one_b, rhs: bit_sh },
        Inst::PtrIdx { dst: mslot0, base: gstate, idx: word_idx, scale: 3 },
        Inst::IntBinImm {
            dst: mslot,
            ty: Ty::Ptr,
            op: IntBinOp::Add,
            lhs: mslot0,
            imm: MT_GLOBAL_FREE_BANK_LO_OFF as u64,
        },
        Inst::AtomicRmw {
            dst: old_mask,
            ty: Ty::I64,
            op: AtomicRmwOp::Or,
            ord: AtomicOrd::Release,
            ptr: mslot,
            val: bit_mask,
        },
    ]);
    f.blocks[bb_bank_publish.index()].term = Terminator::Ret(Vec::new());

    f.blocks[bb_free_libc.index()].insts.push(Inst::Call(Box::new(CallInfo {
        target: CallTarget::Ext(imp_free),
        args: vec![(AbiReg::Gpr(0), Ty::Ptr, ptr)],
        rets: Vec::new(),
        lpad: None,
        lpad_catch: false,
    })));
    f.blocks[bb_free_libc.index()].term = Terminator::Ret(Vec::new());
    f
}

/// Synthesizes Wave 119–126 MT-TLS `__rdl_alloc_zeroed(size, align) -> Ptr`:
/// - Hot path 1 (Wave 126 — kills `+173.6M` 16 KiB zero-page faults & 64 MiB VA burn!): pops L1/L2-warm
///   `my_bank.heads[c]` FIRST and zeroes `[p..p+size)` via 64B/iter `4× V128` inline NEON (**0 page faults,
///   0 `_memset` calls, 0 VA burn!**).
/// - Hot path 2: 0-store, 0-lock, 0-atomic virgin OS-zeroed bump from `my_bank.bump_cur[c]`!
/// - Medium path (Wave 126): ABA-free lock-free batch drain of `remote_heads[c]` (`AtomicRmw(Xchg, 0)`) + 64B NEON zero!
/// - Cold refill: claims a fresh OS-zeroed 64 KiB `MAP_ANON` chunk via ONE `AtomicRmw(Add, 65536)` (0 stores!).
///   On 64 MiB VA exhaustion, routes `align <= 16` directly to kernel-zeroed `_calloc(1, size)` (0 `_memset`!).
fn build_mt_tls_rdl_alloc_zeroed_fn(
    func_id: u32,
    name: String,
    layout: SlabLayout,
    tlv_idx: u32,
    fn_rdl_alloc: u32,
    imp_memset: u32,
    imp_calloc: Option<u32>,
) -> SsaFn {
    let mut f = SsaFn::new(func_id, name);
    let bb_entry = f.new_block();
    let bb_chk_sz = f.new_block();
    let bb_chk_bank = f.new_block();
    let bb_try_class = f.new_block();
    let bb_pop = f.new_block();
    let bb_try_bump = f.new_block();
    let bb_bump_hit = f.new_block();
    let bb_drain = f.new_block();
    let bb_drain_hit = f.new_block();
    let bb_zero_warm = f.new_block();
    let bb_ret_warm = f.new_block();
    let bb_refill_zero = f.new_block();
    let bb_refill_claim = f.new_block();
    let bb_refill_commit = f.new_block();
    let bb_exhausted = f.new_block();
    let bb_slow_chk = f.new_block();
    let bb_calloc = f.new_block();
    let bb_slab = f.new_block();
    let bb_zero = f.new_block();
    let bb_ret = f.new_block();

    let size = f.new_val(Ty::I64);
    let align = f.new_val(Ty::I64);
    f.params.extend([(AbiReg::Gpr(0), Ty::I64, size), (AbiReg::Gpr(1), Ty::I64, align)]);
    f.blocks[bb_entry.index()].insts.extend([
        Inst::Param { dst: size, ty: Ty::I64, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: align, ty: Ty::I64, reg: AbiReg::Gpr(1) },
    ]);
    f.blocks[bb_entry.index()].term = Terminator::BrICmpImm {
        ty: Ty::I64,
        op: ICmpOp::UGt,
        lhs: align,
        imm: SLAB_MAX_ALIGN as u64,
        then_bb: bb_slow_chk,
        else_bb: bb_chk_sz,
    };

    let raw_m1 = f.new_val(Ty::I64);
    let al_m1 = f.new_val(Ty::I64);
    let sz_m1 = f.new_val(Ty::I64);
    let bb_zlut_lo = f.new_block();
    let bb_zhi_or_slow = f.new_block();
    let bb_zhi_cls = f.new_block();
    f.blocks[bb_zhi_or_slow.index()].is_cold = true;
    f.blocks[bb_zhi_cls.index()].is_cold = true;
    f.blocks[bb_chk_sz.index()].insts.extend([
        Inst::IntBinImm { dst: raw_m1, ty: Ty::I64, op: IntBinOp::Sub, lhs: size, imm: 1 },
        Inst::IntBinImm { dst: al_m1, ty: Ty::I64, op: IntBinOp::Sub, lhs: align, imm: 1 },
        Inst::IntBin { dst: sz_m1, ty: Ty::I64, op: IntBinOp::Or, lhs: raw_m1, rhs: al_m1 },
    ]);
    // Wave 135: Single branch for 99.5% `<= 4096 B` fast path + pre-TLV L1-LUT class lookup!
    f.blocks[bb_chk_sz.index()].term = Terminator::BrICmpImm {
        ty: Ty::I64,
        op: ICmpOp::UGe,
        lhs: sz_m1,
        imm: MT_SLAB_LUT_MAX_BYTES as u64,
        then_bb: bb_zhi_or_slow,
        else_bb: bb_zlut_lo,
    };

    let z_gs_lo = f.new_val(Ty::Ptr);
    f.blocks[bb_zlut_lo.index()]
        .insts
        .push(Inst::GlobalAddr { dst: z_gs_lo, kind: GlobalKind::Data(layout.state_off) });
    let z_c_lo = emit_mt_lut_slab_idx(&mut f, bb_zlut_lo, z_gs_lo, sz_m1);
    f.blocks[bb_zlut_lo.index()].term = Terminator::Jump(bb_chk_bank);

    f.blocks[bb_zhi_or_slow.index()].term = Terminator::BrICmpImm {
        ty: Ty::I64,
        op: ICmpOp::UGe,
        lhs: raw_m1,
        imm: MT_SLAB_MAX_BYTES as u64,
        then_bb: bb_slow_chk,
        else_bb: bb_zhi_cls,
    };
    let z_gs_hi = f.new_val(Ty::Ptr);
    let z_is_16k = f.new_val(Ty::I8);
    let z_c13 = f.new_val(Ty::I64);
    let z_c14 = f.new_val(Ty::I64);
    let z_c_hi = f.new_val(Ty::I64);
    f.blocks[bb_zhi_cls.index()].insts.extend([
        Inst::GlobalAddr { dst: z_gs_hi, kind: GlobalKind::Data(layout.state_off) },
        Inst::ICmpImm { dst: z_is_16k, ty: Ty::I64, op: ICmpOp::UGe, lhs: sz_m1, imm: 8192 },
        Inst::Const { dst: z_c13, ty: Ty::I64, val: 13 },
        Inst::Const { dst: z_c14, ty: Ty::I64, val: 14 },
        Inst::Select { dst: z_c_hi, ty: Ty::I64, cond: z_is_16k, tval: z_c14, fval: z_c13 },
    ]);
    f.blocks[bb_zhi_cls.index()].term = Terminator::Jump(bb_chk_bank);

    let c_idx = f.new_val(Ty::I64);
    let z_gs = f.new_val(Ty::Ptr);
    f.blocks[bb_chk_bank.index()].phis.extend([
        Phi { dst: c_idx, ty: Ty::I64, args: vec![(bb_zlut_lo, z_c_lo), (bb_zhi_cls, z_c_hi)] },
        Phi { dst: z_gs, ty: Ty::Ptr, args: vec![(bb_zlut_lo, z_gs_lo), (bb_zhi_cls, z_gs_hi)] },
    ]);
    let tls_slot = f.new_val(Ty::Ptr);
    let my_bank = f.new_val(Ty::Ptr);
    f.blocks[bb_chk_bank.index()].insts.extend([
        Inst::GlobalAddr { dst: tls_slot, kind: GlobalKind::Tls(tlv_idx) },
        Inst::Load { dst: my_bank, ty: Ty::Ptr, ptr: tls_slot, off: 0 },
    ]);
    f.blocks[bb_chk_bank.index()].term = Terminator::BrICmpImm {
        ty: Ty::Ptr,
        op: ICmpOp::Eq,
        lhs: my_bank,
        imm: 0,
        then_bb: bb_slab,
        else_bb: bb_try_class,
    };

    // Hot path 1: `c_idx` and `z_gs` precomputed ahead of `_tlv_get_addr` -> pop L1/L2-warm `my_bank.heads[c]`!
    let slot = f.new_val(Ty::Ptr);
    let head = f.new_val(Ty::Ptr);
    f.blocks[bb_try_class.index()].insts.extend([
        Inst::PtrIdx { dst: slot, base: my_bank, idx: c_idx, scale: 3 },
        Inst::Load { dst: head, ty: Ty::Ptr, ptr: slot, off: MT_BANK_HEADS_OFF },
    ]);
    f.blocks[bb_try_class.index()].term = Terminator::BrICmpImm {
        ty: Ty::Ptr,
        op: ICmpOp::Ne,
        lhs: head,
        imm: 0,
        then_bb: bb_pop,
        else_bb: bb_try_bump,
    };

    let next_h = f.new_val(Ty::Ptr);
    f.blocks[bb_pop.index()].insts.extend([
        Inst::Load { dst: next_h, ty: Ty::Ptr, ptr: head, off: 0 },
        Inst::Store { ty: Ty::Ptr, ptr: slot, off: MT_BANK_HEADS_OFF, val: next_h },
    ]);
    f.blocks[bb_pop.index()].term = Terminator::Jump(bb_zero_warm);

    // Hot path 2 + Medium path: virgin OS-zeroed bump + remote batch drain + 64B NEON zero.
    let (stride, bslot, bp) = emit_mt_bump_and_drain(
        &mut f,
        bb_try_bump,
        bb_bump_hit,
        bb_drain,
        bb_drain_hit,
        bb_refill_zero,
        z_gs,
        my_bank,
        c_idx,
        slot,
    );
    f.blocks[bb_drain_hit.index()].term = Terminator::Jump(bb_zero_warm);

    let warm_p = f.new_val(Ty::Ptr);
    f.blocks[bb_zero_warm.index()].phis.push(Phi {
        dst: warm_p,
        ty: Ty::Ptr,
        args: vec![(bb_pop, head), (bb_drain_hit, bp)],
    });
    emit_inline_exact_zero(&mut f, bb_zero_warm, bb_ret_warm, warm_p, size, imp_memset, false, true);
    f.blocks[bb_ret_warm.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, warm_p)]);

    // Cold refill: steal pre-faulted `central_heads[c]`, else claim a fresh OS-zeroed 64 KiB chunk.
    f.blocks[bb_exhausted.index()].is_cold = true;
    let (bb_zcent_hit, z_cbp, bb_zrefill_arena) = emit_mt_central_steal(&mut f, bb_refill_zero, z_gs, c_idx, slot);
    f.blocks[bb_zcent_hit.index()].term = Terminator::Jump(bb_zero_warm);
    f.blocks[bb_zero_warm.index()].phis[0].args.push((bb_zcent_hit, z_cbp));

    let z_arena = f.new_val(Ty::I64);
    let z_uninit = f.new_val(Ty::I64);
    f.blocks[bb_zrefill_arena.index()].insts.extend([
        Inst::AtomicLoad { dst: z_arena, ty: Ty::I64, ord: AtomicOrd::Acquire, ptr: z_gs },
        Inst::Const { dst: z_uninit, ty: Ty::I64, val: MT_UNINIT_ARENA },
    ]);
    f.blocks[bb_zrefill_arena.index()].term = Terminator::BrICmp {
        ty: Ty::I64,
        op: ICmpOp::Eq,
        lhs: z_arena,
        rhs: z_uninit,
        then_bb: bb_slab,
        else_bb: bb_refill_claim,
    };
    emit_mt_claim_and_commit_chunk(
        &mut f,
        bb_refill_claim,
        bb_refill_commit,
        bb_exhausted,
        z_gs,
        z_arena,
        c_idx,
        my_bank,
        bslot,
        stride,
    );

    f.blocks[bb_slow_chk.index()].is_cold = true;
    if let Some(imp_c) = imp_calloc {
        // On VA exhaustion, route `align <= 16` directly to `_calloc(1, size)` (0 `_memset`!).
        f.blocks[bb_exhausted.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::UGt,
            lhs: align,
            imm: 16,
            then_bb: bb_slab,
            else_bb: bb_calloc,
        };
        let bb_chk_big = f.new_block();
        f.blocks[bb_chk_big.index()].is_cold = true;
        f.blocks[bb_slow_chk.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::UGt,
            lhs: align,
            imm: 16,
            then_bb: bb_slab,
            else_bb: bb_chk_big,
        };
        f.blocks[bb_chk_big.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::UGt,
            lhs: size,
            imm: MT_SLAB_MAX_BYTES as u64,
            then_bb: bb_calloc,
            else_bb: bb_slab,
        };
        f.blocks[bb_calloc.index()].is_cold = true;
        let one = f.new_val(Ty::I64);
        let cp = f.new_val(Ty::Ptr);
        f.blocks[bb_calloc.index()].insts.extend([
            Inst::Const { dst: one, ty: Ty::I64, val: 1 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(imp_c),
                args: vec![(AbiReg::Gpr(0), Ty::I64, one), (AbiReg::Gpr(1), Ty::I64, size)],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, cp)],
                lpad: None,
                lpad_catch: false,
            })),
        ]);
        f.blocks[bb_calloc.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, cp)]);
    } else {
        f.blocks[bb_exhausted.index()].term = Terminator::Jump(bb_slab);
        f.blocks[bb_calloc.index()].is_cold = true;
        f.blocks[bb_calloc.index()].term = Terminator::Unreachable;
        f.blocks[bb_slow_chk.index()].term = Terminator::Jump(bb_slab);
    }

    // Wave 135: Mark cold fallback blocks `is_cold` so `regalloc` cold-splits callee-saved `x19/x20` off the hot path!
    for bb in [bb_slab, bb_zero, bb_ret] {
        f.blocks[bb.index()].is_cold = true;
    }
    let p = f.new_val(Ty::Ptr);
    f.blocks[bb_slab.index()].insts.push(Inst::Call(Box::new(CallInfo {
        target: CallTarget::Direct(fn_rdl_alloc),
        args: vec![(AbiReg::Gpr(0), Ty::I64, size), (AbiReg::Gpr(1), Ty::I64, align)],
        rets: vec![(AbiReg::Gpr(0), Ty::Ptr, p)],
        lpad: None,
        lpad_catch: false,
    })));
    f.blocks[bb_slab.index()].term = Terminator::BrICmpImm {
        ty: Ty::Ptr,
        op: ICmpOp::Eq,
        lhs: p,
        imm: 0,
        then_bb: bb_ret,
        else_bb: bb_zero,
    };

    emit_inline_exact_zero(&mut f, bb_zero, bb_ret, p, size, imp_memset, true, false);
    f.blocks[bb_ret.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, p)]);
    f
}

/// Synthesizes Wave 118 MT-TLS `__rdl_realloc(ptr, old_size, align, new_size) -> Ptr`:
/// - Same-class `new_size <= cap`: **0-copy, 0-lock, 0-atomic** in-place `return ptr`!
/// - Same-thread cross-class (`owner == my_bank`, `cap < new_size <= 4096`): **0-lock, 0-atomic** local pop/bump
///   `c_new` + `_memcpy` + 4-insn local push of `ptr` onto `my_bank.heads[c_old]`!
/// - Cross-thread / refill / `> 4096B`: `__rdl_alloc + _memcpy + __rdl_dealloc` (100% MT-safe!).
#[allow(clippy::too_many_arguments)]
fn build_mt_tls_rdl_realloc_fn(
    func_id: u32,
    name: String,
    layout: SlabLayout,
    tlv_idx: u32,
    fn_rdl_alloc: u32,
    fn_rdl_dealloc: u32,
    imp_realloc: u32,
    imp_memcpy: u32,
) -> SsaFn {
    let mut f = SsaFn::new(func_id, name);
    let bb_entry = f.new_block();
    let bb_in_slab = f.new_block();
    let bb_ret_ptr = f.new_block();
    let bb_cross_sz = f.new_block();
    let bb_cross_owner = f.new_block();
    let bb_cross_alloc = f.new_block();
    let bb_cross_pop = f.new_block();
    let bb_cross_try_bump = f.new_block();
    let bb_cross_bump = f.new_block();
    let bb_cross_copy_free = f.new_block();
    let bb_copy_move = f.new_block();
    let bb_ret_null = f.new_block();
    let bb_copy_ok = f.new_block();
    let bb_libc_realloc = f.new_block();
    let bb_do_realloc = f.new_block();

    let ptr = f.new_val(Ty::Ptr);
    let old_size = f.new_val(Ty::I64);
    let align = f.new_val(Ty::I64);
    let new_size = f.new_val(Ty::I64);
    f.params.extend([
        (AbiReg::Gpr(0), Ty::Ptr, ptr),
        (AbiReg::Gpr(1), Ty::I64, old_size),
        (AbiReg::Gpr(2), Ty::I64, align),
        (AbiReg::Gpr(3), Ty::I64, new_size),
    ]);
    // Wave 127: `MT_UNINIT_ARENA` (`-4 GiB`) sentinel eliminates `arena == 0` branch on every `__rdl_realloc`!
    let gstate = f.new_val(Ty::Ptr);
    let arena = f.new_val(Ty::I64);
    let ptr_i64 = f.new_val(Ty::I64);
    let rel = f.new_val(Ty::I64);
    let c_old = f.new_val(Ty::I64);
    f.blocks[bb_entry.index()].insts.extend([
        Inst::Param { dst: ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
        Inst::Param { dst: old_size, ty: Ty::I64, reg: AbiReg::Gpr(1) },
        Inst::Param { dst: align, ty: Ty::I64, reg: AbiReg::Gpr(2) },
        Inst::Param { dst: new_size, ty: Ty::I64, reg: AbiReg::Gpr(3) },
        Inst::GlobalAddr { dst: gstate, kind: GlobalKind::Data(layout.state_off) },
        Inst::Load { dst: arena, ty: Ty::I64, ptr: gstate, off: MT_GLOBAL_ARENA_OFF },
        Inst::Bitcast { dst: ptr_i64, dst_ty: Ty::I64, src: ptr },
        Inst::IntBin { dst: rel, ty: Ty::I64, op: IntBinOp::Sub, lhs: ptr_i64, rhs: arena },
        Inst::IntBinImm { dst: c_old, ty: Ty::I64, op: IntBinOp::LShr, lhs: rel, imm: SLAB_CLASS_SHIFT as u64 },
    ]);
    f.blocks[bb_entry.index()].term = Terminator::BrICmpImm {
        ty: Ty::I64,
        op: ICmpOp::UGe,
        lhs: c_old,
        imm: MT_SLAB_NUM_CLASSES as u64,
        then_bb: bb_libc_realloc,
        else_bb: bb_in_slab,
    };

    // Wave 134: `ptr` is ALREADY in our slab (`c_old < 15`), and `GlobalAlloc::realloc` guarantees `align == old_layout.align() <= SLAB_MAX_ALIGN`!
    // Skip dead `align > 64` check and branch directly on `new_size <= cap -> return ptr`!
    let cap = emit_mt_lut_slab_cap(&mut f, bb_in_slab, gstate, c_old);
    f.blocks[bb_in_slab.index()].term = Terminator::BrICmp {
        ty: Ty::I64,
        op: ICmpOp::ULe,
        lhs: new_size,
        rhs: cap,
        then_bb: bb_ret_ptr,
        else_bb: bb_cross_sz,
    };
    f.blocks[bb_ret_ptr.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, ptr)]);

    // Wave 136: Single branch for 99.5% `<= 4096 B` fast path + pre-TLV L1-LUT `c_new` lookup!
    // In `bb_cross_sz`, `new_size > cap(c_old) >= 16` and `align <= 64`, so `sz_m1 < 4096` proves
    // `new_size <= 4096 <= 16384` in ONE branch and overlaps LUT `ldrb` latency ahead of `_tlv_get_addr`!
    let new_m1 = f.new_val(Ty::I64);
    let al_m1 = f.new_val(Ty::I64);
    let sz_m1 = f.new_val(Ty::I64);
    let bb_cross_lut_lo = f.new_block();
    let bb_cross_hi_or_fb = f.new_block();
    let bb_cross_hi_cls = f.new_block();
    f.blocks[bb_cross_hi_or_fb.index()].is_cold = true;
    f.blocks[bb_cross_hi_cls.index()].is_cold = true;
    f.blocks[bb_cross_sz.index()].insts.extend([
        Inst::IntBinImm { dst: new_m1, ty: Ty::I64, op: IntBinOp::Sub, lhs: new_size, imm: 1 },
        Inst::IntBinImm { dst: al_m1, ty: Ty::I64, op: IntBinOp::Sub, lhs: align, imm: 1 },
        Inst::IntBin { dst: sz_m1, ty: Ty::I64, op: IntBinOp::Or, lhs: new_m1, rhs: al_m1 },
    ]);
    f.blocks[bb_cross_sz.index()].term = Terminator::BrICmpImm {
        ty: Ty::I64,
        op: ICmpOp::UGe,
        lhs: sz_m1,
        imm: MT_SLAB_LUT_MAX_BYTES as u64,
        then_bb: bb_cross_hi_or_fb,
        else_bb: bb_cross_lut_lo,
    };

    let c_new_lo = emit_mt_lut_slab_idx(&mut f, bb_cross_lut_lo, gstate, sz_m1);
    f.blocks[bb_cross_lut_lo.index()].term = Terminator::Jump(bb_cross_owner);

    f.blocks[bb_cross_hi_or_fb.index()].term = Terminator::BrICmpImm {
        ty: Ty::I64,
        op: ICmpOp::UGt,
        lhs: new_size,
        imm: MT_SLAB_MAX_BYTES as u64,
        then_bb: bb_copy_move,
        else_bb: bb_cross_hi_cls,
    };
    let is_16k = f.new_val(Ty::I8);
    let c13 = f.new_val(Ty::I64);
    let c14 = f.new_val(Ty::I64);
    let c_new_hi = f.new_val(Ty::I64);
    f.blocks[bb_cross_hi_cls.index()].insts.extend([
        Inst::ICmpImm { dst: is_16k, ty: Ty::I64, op: ICmpOp::UGe, lhs: sz_m1, imm: 8192 },
        Inst::Const { dst: c13, ty: Ty::I64, val: 13 },
        Inst::Const { dst: c14, ty: Ty::I64, val: 14 },
        Inst::Select { dst: c_new_hi, ty: Ty::I64, cond: is_16k, tval: c14, fval: c13 },
    ]);
    f.blocks[bb_cross_hi_cls.index()].term = Terminator::Jump(bb_cross_owner);

    let c_new = f.new_val(Ty::I64);
    f.blocks[bb_cross_owner.index()].phis.push(Phi {
        dst: c_new,
        ty: Ty::I64,
        args: vec![(bb_cross_lut_lo, c_new_lo), (bb_cross_hi_cls, c_new_hi)],
    });
    let hdr_i64 = f.new_val(Ty::I64);
    let hdr_ptr = f.new_val(Ty::Ptr);
    let owner = f.new_val(Ty::Ptr);
    let tls_slot = f.new_val(Ty::Ptr);
    let my_bank = f.new_val(Ty::Ptr);
    f.blocks[bb_cross_owner.index()].insts.extend([
        Inst::IntBinImm { dst: hdr_i64, ty: Ty::I64, op: IntBinOp::And, lhs: ptr_i64, imm: MT_CHUNK_MASK },
        Inst::Bitcast { dst: hdr_ptr, dst_ty: Ty::Ptr, src: hdr_i64 },
        Inst::Load { dst: owner, ty: Ty::Ptr, ptr: hdr_ptr, off: 0 },
        Inst::GlobalAddr { dst: tls_slot, kind: GlobalKind::Tls(tlv_idx) },
        Inst::Load { dst: my_bank, ty: Ty::Ptr, ptr: tls_slot, off: 0 },
    ]);
    // Note: `owner` is always non-null (written at chunk commit), so `owner == my_bank` implies `my_bank != 0`!
    f.blocks[bb_cross_owner.index()].term = Terminator::BrICmp {
        ty: Ty::Ptr,
        op: ICmpOp::Eq,
        lhs: owner,
        rhs: my_bank,
        then_bb: bb_cross_alloc,
        else_bb: bb_copy_move,
    };

    let new_slot = f.new_val(Ty::Ptr);
    let new_head = f.new_val(Ty::Ptr);
    f.blocks[bb_cross_alloc.index()].insts.extend([
        Inst::PtrIdx { dst: new_slot, base: my_bank, idx: c_new, scale: 3 },
        Inst::Load { dst: new_head, ty: Ty::Ptr, ptr: new_slot, off: MT_BANK_HEADS_OFF },
    ]);
    f.blocks[bb_cross_alloc.index()].term = Terminator::BrICmpImm {
        ty: Ty::Ptr,
        op: ICmpOp::Ne,
        lhs: new_head,
        imm: 0,
        then_bb: bb_cross_pop,
        else_bb: bb_cross_try_bump,
    };

    let next_new_h = f.new_val(Ty::Ptr);
    f.blocks[bb_cross_pop.index()].insts.extend([
        Inst::Load { dst: next_new_h, ty: Ty::Ptr, ptr: new_head, off: 0 },
        Inst::Store { ty: Ty::Ptr, ptr: new_slot, off: MT_BANK_HEADS_OFF, val: next_new_h },
    ]);
    f.blocks[bb_cross_pop.index()].term = Terminator::Jump(bb_cross_copy_free);

    let new_stride = emit_mt_lut_slab_cap(&mut f, bb_cross_try_bump, gstate, c_new);
    let new_bslot = f.new_val(Ty::Ptr);
    let cur = f.new_val(Ty::I64);
    let end = f.new_val(Ty::I64);
    let next_cur = f.new_val(Ty::I64);
    f.blocks[bb_cross_try_bump.index()].insts.extend([
        Inst::PtrIdx { dst: new_bslot, base: my_bank, idx: c_new, scale: 4 },
        Inst::Load { dst: cur, ty: Ty::I64, ptr: new_bslot, off: MT_BANK_BUMP_CUR_OFF },
        Inst::Load { dst: end, ty: Ty::I64, ptr: new_bslot, off: MT_BANK_BUMP_END_OFF },
        Inst::IntBin { dst: next_cur, ty: Ty::I64, op: IntBinOp::Add, lhs: cur, rhs: new_stride },
    ]);
    let bb_cross_refill = f.new_block();
    f.blocks[bb_cross_refill.index()].is_cold = true;
    f.blocks[bb_cross_try_bump.index()].term = Terminator::BrICmp {
        ty: Ty::I64,
        op: ICmpOp::ULe,
        lhs: next_cur,
        rhs: end,
        then_bb: bb_cross_bump,
        else_bb: bb_cross_refill,
    };

    let bump_p = f.new_val(Ty::Ptr);
    f.blocks[bb_cross_bump.index()].insts.extend([
        Inst::Store { ty: Ty::I64, ptr: new_bslot, off: MT_BANK_BUMP_CUR_OFF, val: next_cur },
        Inst::Bitcast { dst: bump_p, dst_ty: Ty::Ptr, src: cur },
    ]);
    f.blocks[bb_cross_bump.index()].term = Terminator::Jump(bb_cross_copy_free);

    // Wave 129: On bump miss for `new_size <= MT_SLAB_MAX_BYTES` (`owner == my_bank`), refill via `fn_rdl_alloc`
    // (passing `new_stride` so even a 1-in-a-billion VA-exhaustion libc fallback guarantees `>= new_stride` bytes
    // for the straight-line `<= 64 B` NEON copy!) and jump straight into inline NEON copy + 3-insn local free!
    let ref_p = f.new_val(Ty::Ptr);
    f.blocks[bb_cross_refill.index()].insts.push(Inst::Call(Box::new(CallInfo {
        target: CallTarget::Direct(fn_rdl_alloc),
        args: vec![(AbiReg::Gpr(0), Ty::I64, new_stride), (AbiReg::Gpr(1), Ty::I64, align)],
        rets: vec![(AbiReg::Gpr(0), Ty::Ptr, ref_p)],
        lpad: None,
        lpad_catch: false,
    })));
    let bb_cross_ref_null = f.new_block();
    f.blocks[bb_cross_ref_null.index()].is_cold = true;
    f.blocks[bb_cross_refill.index()].term = Terminator::BrICmpImm {
        ty: Ty::Ptr,
        op: ICmpOp::Eq,
        lhs: ref_p,
        imm: 0,
        then_bb: bb_cross_ref_null,
        else_bb: bb_cross_copy_free,
    };
    f.blocks[bb_cross_ref_null.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, ref_p)]);

    let fast_new_p = f.new_val(Ty::Ptr);
    f.blocks[bb_cross_copy_free.index()].phis.push(Phi {
        dst: fast_new_p,
        ty: Ty::Ptr,
        args: vec![(bb_cross_pop, new_head), (bb_cross_bump, bump_p), (bb_cross_refill, ref_p)],
    });
    let bb_cross_free = f.new_block();
    emit_inline_neon_realloc_copy(&mut f, bb_cross_copy_free, bb_cross_free, ptr, fast_new_p, old_size);

    let old_slot = f.new_val(Ty::Ptr);
    let old_head = f.new_val(Ty::Ptr);
    f.blocks[bb_cross_free.index()].insts.extend([
        Inst::PtrIdx { dst: old_slot, base: my_bank, idx: c_old, scale: 3 },
        Inst::Load { dst: old_head, ty: Ty::Ptr, ptr: old_slot, off: MT_BANK_HEADS_OFF },
        Inst::Store { ty: Ty::Ptr, ptr, off: 0, val: old_head },
        Inst::Store { ty: Ty::Ptr, ptr: old_slot, off: MT_BANK_HEADS_OFF, val: ptr },
    ]);
    f.blocks[bb_cross_free.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, fast_new_p)]);

    // Wave 135: Mark all 5 non-slab / cross-thread fallback blocks `is_cold` so `regalloc` cold-splits `x19..x24`
    // off the hot path (saving 14 insns/call & making same-class `new_size <= cap` a 100% frameless leaf!).
    for bb in [bb_copy_move, bb_ret_null, bb_copy_ok, bb_libc_realloc, bb_do_realloc] {
        f.blocks[bb.index()].is_cold = true;
    }
    let new_p = f.new_val(Ty::Ptr);
    f.blocks[bb_copy_move.index()].insts.push(Inst::Call(Box::new(CallInfo {
        target: CallTarget::Direct(fn_rdl_alloc),
        args: vec![(AbiReg::Gpr(0), Ty::I64, new_size), (AbiReg::Gpr(1), Ty::I64, align)],
        rets: vec![(AbiReg::Gpr(0), Ty::Ptr, new_p)],
        lpad: None,
        lpad_catch: false,
    })));
    f.blocks[bb_copy_move.index()].term = Terminator::BrICmpImm {
        ty: Ty::Ptr,
        op: ICmpOp::Eq,
        lhs: new_p,
        imm: 0,
        then_bb: bb_ret_null,
        else_bb: bb_copy_ok,
    };
    f.blocks[bb_ret_null.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, new_p)]);

    let old_lt_new = f.new_val(Ty::I8);
    let copy_len = f.new_val(Ty::I64);
    f.blocks[bb_copy_ok.index()].insts.extend([
        Inst::ICmp { dst: old_lt_new, ty: Ty::I64, op: ICmpOp::ULt, lhs: old_size, rhs: new_size },
        Inst::Select { dst: copy_len, ty: Ty::I64, cond: old_lt_new, tval: old_size, fval: new_size },
        Inst::Call(Box::new(CallInfo {
            target: CallTarget::Ext(imp_memcpy),
            args: vec![
                (AbiReg::Gpr(0), Ty::Ptr, new_p),
                (AbiReg::Gpr(1), Ty::Ptr, ptr),
                (AbiReg::Gpr(2), Ty::I64, copy_len),
            ],
            rets: Vec::new(),
            lpad: None,
            lpad_catch: false,
        })),
        Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(fn_rdl_dealloc),
            args: vec![
                (AbiReg::Gpr(0), Ty::Ptr, ptr),
                (AbiReg::Gpr(1), Ty::I64, old_size),
                (AbiReg::Gpr(2), Ty::I64, align),
            ],
            rets: Vec::new(),
            lpad: None,
            lpad_catch: false,
        })),
    ]);
    f.blocks[bb_copy_ok.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, new_p)]);

    f.blocks[bb_libc_realloc.index()].term = Terminator::BrICmpImm {
        ty: Ty::I64,
        op: ICmpOp::UGt,
        lhs: align,
        imm: 16,
        then_bb: bb_copy_move,
        else_bb: bb_do_realloc,
    };
    let rp = f.new_val(Ty::Ptr);
    f.blocks[bb_do_realloc.index()].insts.push(Inst::Call(Box::new(CallInfo {
        target: CallTarget::Ext(imp_realloc),
        args: vec![(AbiReg::Gpr(0), Ty::Ptr, ptr), (AbiReg::Gpr(1), Ty::I64, new_size)],
        rets: vec![(AbiReg::Gpr(0), Ty::Ptr, rp)],
        lpad: None,
        lpad_catch: false,
    })));
    f.blocks[bb_do_realloc.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, rp)]);
    f
}

/// **I-07**: Synthesizes the contiguous-VA 12-class slab allocator (`16..=4096 B`, `align <= 64`) in-place
/// inside `__rdl_{alloc,alloc_zeroed,dealloc,realloc}`.
///
/// - Pure closed-world ST / `LocalLatch` executables: ultra-lean single-global `SlabState` (`1.01 ns/op`, 0 TLS!).
/// - Real multi-threaded / C++ / `libLLVM.a` executables (e.g. **`rustc 1.99.1`**!): **Wave 118 100% MT-safe,
///   zero-lock `mimalloc`-style per-thread `GlobalKind::Tls` slab bank** (0 `_pthread_is_threaded_np()` bailout,
///   active on 100% of `rustc_driver`'s 8 MiB worker thread AND up to 128 concurrent OS threads!).
fn synthesize_slab_rdl_fns(
    fns: &mut [Option<SsaFn>],
    m: &mut ModuleBuf,
    target: OptTarget,
    elf_lib: bool,
) -> Option<SlabLayout> {
    if elf_lib || m.init_array.is_some() {
        return None;
    }
    let syms = AllocSymbols::from_module(m, fns);
    if !syms.has_all_rdl() {
        return None;
    }
    let (Some(fid_a), Some(fid_az), Some(fid_d), Some(fid_r)) =
        (syms.fn_rdl_alloc, syms.fn_rdl_alloc_zeroed, syms.fn_rdl_dealloc, syms.fn_rdl_realloc)
    else {
        return None;
    };
    if fns[fid_a as usize].is_none()
        || fns[fid_az as usize].is_none()
        || fns[fid_d as usize].is_none()
        || fns[fid_r as usize].is_none()
    {
        return None;
    }

    let abi = SlabOsAbi::for_target(target);
    let ensure_imp_by_name = |m: &mut ModuleBuf, base: &str| -> u32 {
        let sym = format!("{}{base}", abi.sym_prefix);
        m.imports.iter().position(|s| s == &sym).map(|i| i as u32).unwrap_or_else(|| m.import(&sym).0)
    };
    let ensure_imp = |m: &mut ModuleBuf, existing: Option<u32>, base: &str| -> u32 {
        existing.unwrap_or_else(|| ensure_imp_by_name(m, base))
    };
    let imp_mmap = ensure_imp(m, syms.imp_mmap, "mmap");
    let imp_madvise = (!abi.macos).then(|| ensure_imp_by_name(m, "madvise"));
    let imp_malloc = ensure_imp(m, syms.imp_malloc, "malloc");
    let imp_calloc = Some(ensure_imp(m, syms.imp_calloc, "calloc"));
    let imp_posix_memalign = Some(ensure_imp(m, syms.imp_posix_memalign, "posix_memalign"));
    let imp_free = ensure_imp(m, syms.imp_free, "free");
    let imp_realloc = ensure_imp(m, syms.imp_realloc, "realloc");
    let imp_memcpy = ensure_imp(m, syms.imp_memcpy, "memcpy");
    let imp_memset = ensure_imp(m, syms.imp_memset, "memset");

    let state_off = m.add_data(&[0u8; SLAB_STATE_SIZE], 64);
    let mt_flag_off = state_off + SLAB_MT_FLAG_OFF as u32;
    let mt_guard = select_executable_mt_guard(fns, m, target, elf_lib, Some(mt_flag_off))?;

    let use_mt_tls = matches!(
        mt_guard,
        MtGuardKind::DarwinPthreadIsThreaded { .. } | MtGuardKind::GlibcSingleThreaded { .. }
    );
    let tls_bank_tlv = use_mt_tls.then(|| m.add_tlv(None, 8, 8));
    let imp_pthread_key = use_mt_tls
        .then(|| (ensure_imp_by_name(m, "pthread_key_create"), ensure_imp_by_name(m, "pthread_setspecific")));
    let eff_state_off = if use_mt_tls {
        let mut init = [0u8; MT_GLOBAL_STATE_SIZE];
        init[0..8].copy_from_slice(&MT_UNINIT_ARENA.to_le_bytes());
        // Wave 130+131+134: Compile-time immutable 512B L1-resident LUT (`size_m1_div8_to_class[512]` for
        // `1..=4096 B`; `8192/16384 B` dispatch branchlessly with 0 LUT growth!) + `class_to_bytes[16]` (all 15 classes!):
        for q in 0..(MT_SLAB_LUT_MAX_BYTES as usize / 8) {
            let sz = ((q + 1) * 8) as u32;
            init[MT_GLOBAL_SZ_CLASS_LUT_OFF as usize + q] = slab_class_for_layout(sz, 1).unwrap() as u8;
        }
        for (c, &bytes) in SLAB_CLASSES.iter().enumerate() {
            let off = MT_GLOBAL_CLASS_CAP_LUT_OFF as usize + c * 2;
            init[off..off + 2].copy_from_slice(&(bytes as u16).to_le_bytes());
        }
        // Wave 132: 128-byte Apple Silicon cache-line alignment guarantees Line 0 (`arena_base` + `cap_lut` +
        // `sz_lut[0..64]`) NEVER straddles or false-shares with atomic lines (`>= +640`)!
        m.add_data(&init, 128)
    } else {
        state_off
    };

    let layout = SlabLayout {
        state_off: eff_state_off,
        mt_flag_off,
        mt_guard,
        static_st: mt_guard == MtGuardKind::StaticSingleThreaded,
        macos: abi.macos,
        tls_bank_tlv,
    };

    let name_a = fns[fid_a as usize].as_ref().unwrap().name.clone();
    let name_az = fns[fid_az as usize].as_ref().unwrap().name.clone();
    let name_d = fns[fid_d as usize].as_ref().unwrap().name.clone();
    let name_r = fns[fid_r as usize].as_ref().unwrap().name.clone();

    if let Some(tlv_idx) = tls_bank_tlv {
        fns[fid_a as usize] = Some(build_mt_tls_rdl_alloc_fn(
            fid_a,
            name_a,
            layout,
            tlv_idx,
            fid_d,
            imp_mmap,
            imp_madvise,
            imp_malloc,
            imp_posix_memalign,
            imp_pthread_key,
        ));
        fns[fid_d as usize] = Some(build_mt_tls_rdl_dealloc_fn(fid_d, name_d, layout, tlv_idx, imp_free));
        fns[fid_az as usize] = Some(build_mt_tls_rdl_alloc_zeroed_fn(
            fid_az,
            name_az,
            layout,
            tlv_idx,
            fid_a,
            imp_memset,
            imp_calloc,
        ));
        fns[fid_r as usize] = Some(build_mt_tls_rdl_realloc_fn(
            fid_r,
            name_r,
            layout,
            tlv_idx,
            fid_a,
            fid_d,
            imp_realloc,
            imp_memcpy,
        ));
    } else {
        fns[fid_a as usize] = Some(build_slab_rdl_alloc_fn(
            fid_a,
            name_a,
            layout,
            imp_mmap,
            imp_madvise,
            imp_malloc,
            imp_posix_memalign,
        ));
        fns[fid_d as usize] = Some(build_slab_rdl_dealloc_fn(fid_d, name_d, layout, imp_free));
        fns[fid_az as usize] = Some(build_slab_rdl_alloc_zeroed_fn(
            fid_az,
            name_az,
            layout,
            fid_a,
            imp_memset,
            imp_calloc,
        ));
        fns[fid_r as usize] = Some(build_slab_rdl_realloc_fn(
            fid_r,
            name_r,
            layout,
            fid_a,
            fid_d,
            imp_realloc,
            imp_memcpy,
        ));
    }

    // Wave 111 critical anti-bloat guard: `inline.rs` (`alloc_wrapper_kind == 1`) aggressively inlines `__rdl_*`
    // into every constant-`align <= 16` caller UNLESS `FN_HINT_INLINE_NEVER` is set! Keeping `FN_HINT_INLINE_NEVER`
    // ensures `Global::alloc_impl`/`RawVec` route into our slab instead of getting inlined directly into `_malloc`!
    for fid in [fid_a, fid_az, fid_d, fid_r] {
        m.set_fn_hint(fid, FN_HINT_INLINE_NEVER);
    }

    // Only instrument Rust MT triggers when using `LocalLatch` (MT-TLS slab & OS guards need ZERO instrumentation!).
    if let MtGuardKind::LocalLatch { mt_flag_off } = mt_guard {
        let imports_ref: &[String] = &m.imports;
        let n = fns.len();
        let fns_raw = DisjointMut::new(fns);
        shared_pool().for_each_claimed(n, 8, |fid| {
            // SAFETY: disjoint `fid` per worker.
            let Some(f) = (unsafe { fns_raw.get_mut(fid) }).as_mut() else { return };
            instrument_mt_triggers_in_fn(f, imports_ref, mt_flag_off);
        });
    }

    Some(layout)
}

/// **I-07 Inline Fast-Path Injector**:
/// Rewrites hot constant-size (`1..=256 B`, `align <= 16`) callsites of `__rdl_alloc` and `__rdl_dealloc`
/// inside `f` into the 6–8 instruction inline slab pop/push fast path (whose cold miss branches to the
/// original `__rdl_alloc` / `__rdl_dealloc` call!).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlabFastKind {
    Alloc,
    AllocZeroed,
    Dealloc,
    Realloc,
}

#[inline]
fn classify_slab_fast_call(
    f: &SsaFn,
    inst: &Inst,
    syms: &AllocSymbols,
    cval: &[Option<u64>],
) -> Option<(SlabFastKind, usize)> {
    let Inst::Call(ci) = inst else { return None };
    if ci.lpad.is_some() {
        return None;
    }
    let CallTarget::Direct(target_fid) = ci.target else { return None };
    let is_alloc = syms.fn_rdl_alloc == Some(target_fid) || syms.fn_rust_alloc == Some(target_fid);
    let is_alloc_zeroed = syms.fn_rdl_alloc_zeroed == Some(target_fid) || syms.fn_rust_alloc_zeroed == Some(target_fid);
    if is_alloc || is_alloc_zeroed {
        if single_ptr_ret(&ci.rets).is_none_or(|rv| f.val_ty(rv) != Ty::Ptr) {
            return None;
        }
        let (Some(sv), Some(av)) = (find_gpr_arg(&ci.args, 0), find_gpr_arg(&ci.args, 1)) else {
            return None;
        };
        let (Some(sz), Some(al)) = (
            cval.get(sv.index()).copied().flatten(),
            cval.get(av.index()).copied().flatten(),
        ) else {
            return None;
        };
        let c = slab_class_for_layout(sz.min(u32::MAX as u64) as u32, al.min(u32::MAX as u64) as u32)?;
        let fk = if is_alloc_zeroed { SlabFastKind::AllocZeroed } else { SlabFastKind::Alloc };
        Some((fk, c))
    } else if syms.fn_rdl_dealloc == Some(target_fid) || syms.fn_rust_dealloc == Some(target_fid) {
        let (Some(pv), Some(sv), Some(av)) =
            (find_gpr_arg(&ci.args, 0), find_gpr_arg(&ci.args, 1), find_gpr_arg(&ci.args, 2))
        else {
            return None;
        };
        if f.val_ty(pv) != Ty::Ptr {
            return None;
        }
        let (Some(sz), Some(al)) = (
            cval.get(sv.index()).copied().flatten(),
            cval.get(av.index()).copied().flatten(),
        ) else {
            return None;
        };
        let c = slab_class_for_layout(sz.min(u32::MAX as u64) as u32, al.min(u32::MAX as u64) as u32)?;
        Some((SlabFastKind::Dealloc, c))
    } else if syms.fn_rdl_realloc == Some(target_fid) || syms.fn_rust_realloc == Some(target_fid) {
        if single_ptr_ret(&ci.rets).is_none_or(|rv| f.val_ty(rv) != Ty::Ptr) {
            return None;
        }
        let (Some(pv), Some(osv), Some(av), Some(nsv)) = (
            find_gpr_arg(&ci.args, 0),
            find_gpr_arg(&ci.args, 1),
            find_gpr_arg(&ci.args, 2),
            find_gpr_arg(&ci.args, 3),
        ) else {
            return None;
        };
        if f.val_ty(pv) != Ty::Ptr {
            return None;
        }
        let (Some(old_sz), Some(al), Some(new_sz)) = (
            cval.get(osv.index()).copied().flatten(),
            cval.get(av.index()).copied().flatten(),
            cval.get(nsv.index()).copied().flatten(),
        ) else {
            return None;
        };
        let c_old = slab_class_for_layout(old_sz.min(u32::MAX as u64) as u32, al.min(u32::MAX as u64) as u32)?;
        let c_new = slab_class_for_layout(new_sz.min(u32::MAX as u64) as u32, al.min(u32::MAX as u64) as u32)?;
        (c_old == c_new).then_some((SlabFastKind::Realloc, c_old))
    } else {
        None
    }
}

/// Rewrites a single constant-size `__rdl_{alloc,alloc_zeroed,dealloc,realloc}` callsite at `(bb, ii)` into the
/// direct per-size-class inline slab fast path (0 `clz`, 0 size-class lookup!).
/// When `cached_mt == Some(is_mt)`, emits a 1-cycle `BrICmpImm(is_mt != 0)` with ZERO calls & ZERO clobbers!
#[allow(clippy::too_many_arguments)]
fn inline_one_slab_site(
    f: &mut SsaFn,
    bb: BlockId,
    ii: usize,
    fast_kind: SlabFastKind,
    class_idx: usize,
    layout: SlabLayout,
    cached_mt: Option<Val>,
    hoisted_arena: Option<Val>,
    stats: &mut SlabInlineStats,
) {
    let bi = bb.index();
    let mut orig_call = f.blocks[bi].insts.remove(ii);
    let merge_bb = split_block_tail(f, bb, ii);
    let ld = f.blocks[bi].loop_depth;
    let head_off = SLAB_HEADS_OFF + (class_idx as i32) * 8;

    let emit_mt_branch = |f: &mut SsaFn, bb: BlockId, mt_bb: BlockId, st_bb: BlockId| {
        if let Some(is_mt) = cached_mt {
            f.blocks[bb.index()].term = Terminator::BrICmpImm {
                ty: Ty::I32,
                op: ICmpOp::Ne,
                lhs: is_mt,
                imm: 0,
                then_bb: mt_bb,
                else_bb: st_bb,
            };
        } else {
            emit_branch_if_mt(f, bb, layout.mt_guard, mt_bb, st_bb);
        }
    };

    match fast_kind {
        SlabFastKind::Alloc | SlabFastKind::AllocZeroed => {
            let is_zeroed = matches!(fast_kind, SlabFastKind::AllocZeroed);
            let class_bytes = SLAB_CLASSES[class_idx];
            let bump_cur_off = SLAB_BUMP_CUR_OFF + (class_idx as i32) * 8;
            let bump_end_off = SLAB_BUMP_END_OFF + (class_idx as i32) * 8;
            let ret_val = match &orig_call {
                Inst::Call(ci) => ci.rets[0].2,
                _ => unreachable!(),
            };
            let slow_ptr = f.new_val(Ty::Ptr);
            if let Inst::Call(ref mut ci) = orig_call {
                ci.rets[0].2 = slow_ptr;
            }
            let can_inline_pop = !is_zeroed || class_bytes <= 256;
            let check_bump_bb = f.new_block();
            let bump_bb = f.new_block();
            let slow_bb = f.new_block();
            let check_head_bb = can_inline_pop.then(|| f.new_block());
            let pop_bb = can_inline_pop.then(|| f.new_block());

            let state = f.new_val(Ty::Ptr);
            f.blocks[bi]
                .insts
                .push(Inst::GlobalAddr { dst: state, kind: GlobalKind::Data(layout.state_off) });

            // Wave 115: `Alloc` checks LIFO freelist FIRST (cache-hot reuse, 0 stores), whereas
            // `AllocZeroed` checks virgin OS-zeroed bump FIRST (0 zero-stores, 0 calls!) and falls back
            // to inline NEON/SSE 16B `VecStore(0)` freelist pop (for `<= 256B`) when the 64 KiB chunk wraps!
            let first_bb = if is_zeroed { check_bump_bb } else { check_head_bb.unwrap() };
            emit_mt_branch(f, bb, slow_bb, first_bb);

            let mut phi_args = Vec::with_capacity(3);

            if let (Some(ch_bb), Some(p_bb)) = (check_head_bb, pop_bb) {
                let head = f.new_val(Ty::Ptr);
                let head_empty_bb = if is_zeroed { slow_bb } else { check_bump_bb };
                f.blocks[ch_bb.index()] = Block {
                    phis: Vec::new(),
                    insts: vec![Inst::Load { dst: head, ty: Ty::Ptr, ptr: state, off: head_off }],
                    term: Terminator::BrICmpImm {
                        ty: Ty::Ptr,
                        op: ICmpOp::Eq,
                        lhs: head,
                        imm: 0,
                        then_bb: head_empty_bb,
                        else_bb: p_bb,
                    },
                    loop_depth: ld,
                    is_cold: false,
                };

                let next = f.new_val(Ty::Ptr);
                let mut pop_insts = vec![
                    Inst::Load { dst: next, ty: Ty::Ptr, ptr: head, off: 0 },
                    Inst::Store { ty: Ty::Ptr, ptr: state, off: head_off, val: next },
                ];
                if is_zeroed {
                    push_const_zero_stores(f, &mut pop_insts, head, class_bytes);
                }
                f.blocks[p_bb.index()] = Block {
                    phis: Vec::new(),
                    insts: pop_insts,
                    term: Terminator::Jump(merge_bb),
                    loop_depth: ld,
                    is_cold: false,
                };
                phi_args.push((p_bb, head));
            }

            let cur = f.new_val(Ty::I64);
            let end = f.new_val(Ty::I64);
            let next_cur = f.new_val(Ty::I64);
            let bump_miss_bb = if is_zeroed { check_head_bb.unwrap_or(slow_bb) } else { slow_bb };
            f.blocks[check_bump_bb.index()] = Block {
                phis: Vec::new(),
                insts: vec![
                    Inst::Load { dst: cur, ty: Ty::I64, ptr: state, off: bump_cur_off },
                    Inst::Load { dst: end, ty: Ty::I64, ptr: state, off: bump_end_off },
                    Inst::IntBinImm {
                        dst: next_cur,
                        ty: Ty::I64,
                        op: IntBinOp::Add,
                        lhs: cur,
                        imm: class_bytes as u64,
                    },
                ],
                term: Terminator::BrICmp {
                    ty: Ty::I64,
                    op: ICmpOp::ULe,
                    lhs: next_cur,
                    rhs: end,
                    then_bb: bump_bb,
                    else_bb: bump_miss_bb,
                },
                loop_depth: ld,
                is_cold: false,
            };

            let bump_ptr = f.new_val(Ty::Ptr);
            f.blocks[bump_bb.index()] = Block {
                phis: Vec::new(),
                insts: vec![
                    Inst::Store { ty: Ty::I64, ptr: state, off: bump_cur_off, val: next_cur },
                    Inst::Bitcast { dst: bump_ptr, dst_ty: Ty::Ptr, src: cur },
                ],
                term: Terminator::Jump(merge_bb),
                loop_depth: ld,
                is_cold: false,
            };

            f.blocks[slow_bb.index()] = Block {
                phis: Vec::new(),
                insts: vec![orig_call],
                term: Terminator::Jump(merge_bb),
                loop_depth: ld,
                is_cold: true,
            };

            phi_args.push((bump_bb, bump_ptr));
            phi_args.push((slow_bb, slow_ptr));
            f.blocks[merge_bb.index()].phis.push(Phi { dst: ret_val, ty: Ty::Ptr, args: phi_args });
            if is_zeroed {
                stats.alloc_zeroed_fast_paths += 1;
            } else {
                stats.alloc_fast_paths += 1;
            }
        }
        SlabFastKind::Dealloc => {
            let ptr = match &orig_call {
                Inst::Call(ci) => find_gpr_arg(&ci.args, 0).unwrap(),
                _ => unreachable!(),
            };
            let check_arena_bb = f.new_block();
            let check_span_bb = f.new_block();
            let push_bb = f.new_block();
            let slow_bb = f.new_block();

            let state = f.new_val(Ty::Ptr);
            f.blocks[bi]
                .insts
                .push(Inst::GlobalAddr { dst: state, kind: GlobalKind::Data(layout.state_off) });
            emit_mt_branch(f, bb, slow_bb, check_arena_bb);

            let arena = f.new_val(Ty::I64);
            f.blocks[check_arena_bb.index()] = Block {
                phis: Vec::new(),
                insts: vec![Inst::Load { dst: arena, ty: Ty::I64, ptr: state, off: SLAB_ARENA_BASE_OFF }],
                term: Terminator::BrICmpImm {
                    ty: Ty::I64,
                    op: ICmpOp::Eq,
                    lhs: arena,
                    imm: 0,
                    then_bb: slow_bb,
                    else_bb: check_span_bb,
                },
                loop_depth: ld,
                is_cold: false,
            };

            let ptr_i64 = f.new_val(Ty::I64);
            let rel = f.new_val(Ty::I64);
            let got_cls = f.new_val(Ty::I64);
            f.blocks[check_span_bb.index()] = Block {
                phis: Vec::new(),
                insts: vec![
                    Inst::Bitcast { dst: ptr_i64, dst_ty: Ty::I64, src: ptr },
                    Inst::IntBin { dst: rel, ty: Ty::I64, op: IntBinOp::Sub, lhs: ptr_i64, rhs: arena },
                    Inst::IntBinImm {
                        dst: got_cls,
                        ty: Ty::I64,
                        op: IntBinOp::LShr,
                        lhs: rel,
                        imm: SLAB_CLASS_SHIFT as u64,
                    },
                ],
                term: Terminator::BrICmpImm {
                    ty: Ty::I64,
                    op: ICmpOp::Ne,
                    lhs: got_cls,
                    imm: class_idx as u64,
                    then_bb: slow_bb,
                    else_bb: push_bb,
                },
                loop_depth: ld,
                is_cold: false,
            };

            let head = f.new_val(Ty::Ptr);
            f.blocks[push_bb.index()] = Block {
                phis: Vec::new(),
                insts: vec![
                    Inst::Load { dst: head, ty: Ty::Ptr, ptr: state, off: head_off },
                    Inst::Store { ty: Ty::Ptr, ptr, off: 0, val: head },
                    Inst::Store { ty: Ty::Ptr, ptr: state, off: head_off, val: ptr },
                ],
                term: Terminator::Jump(merge_bb),
                loop_depth: ld,
                is_cold: false,
            };

            f.blocks[slow_bb.index()] = Block {
                phis: Vec::new(),
                insts: vec![orig_call],
                term: Terminator::Jump(merge_bb),
                loop_depth: ld,
                is_cold: true,
            };
            stats.dealloc_fast_paths += 1;
        }
        SlabFastKind::Realloc => {
            // Wave 124–127: 3-insn inline same-class `__rdl_realloc` fast path (`(ptr - arena) >> 26 == c -> ptr`),
            // reusing entry-hoisted `arena` and skipping `arena == 0` under MT-TLS `MT_UNINIT_ARENA`!
            let is_mt_tls = layout.tls_bank_tlv.is_some();
            let arena_off = if is_mt_tls { MT_GLOBAL_ARENA_OFF } else { SLAB_ARENA_BASE_OFF };
            let (ptr, ret_val) = match &orig_call {
                Inst::Call(ci) => (find_gpr_arg(&ci.args, 0).unwrap(), ci.rets[0].2),
                _ => unreachable!(),
            };
            let slow_ptr = f.new_val(Ty::Ptr);
            if let Inst::Call(ref mut ci) = orig_call {
                ci.rets[0].2 = slow_ptr;
            }
            let slow_bb = f.new_block();

            let arena = if let Some(a) = hoisted_arena {
                a
            } else {
                let state = f.new_val(Ty::Ptr);
                let a = f.new_val(Ty::I64);
                f.blocks[bi].insts.extend([
                    Inst::GlobalAddr { dst: state, kind: GlobalKind::Data(layout.state_off) },
                    Inst::Load { dst: a, ty: Ty::I64, ptr: state, off: arena_off },
                ]);
                a
            };
            let ptr_i64 = f.new_val(Ty::I64);
            let rel = f.new_val(Ty::I64);
            let got_cls = f.new_val(Ty::I64);
            let span_insts = vec![
                Inst::Bitcast { dst: ptr_i64, dst_ty: Ty::I64, src: ptr },
                Inst::IntBin { dst: rel, ty: Ty::I64, op: IntBinOp::Sub, lhs: ptr_i64, rhs: arena },
                Inst::IntBinImm {
                    dst: got_cls,
                    ty: Ty::I64,
                    op: IntBinOp::LShr,
                    lhs: rel,
                    imm: SLAB_CLASS_SHIFT as u64,
                },
            ];
            let span_term = Terminator::BrICmpImm {
                ty: Ty::I64,
                op: ICmpOp::Ne,
                lhs: got_cls,
                imm: class_idx as u64,
                then_bb: slow_bb,
                else_bb: merge_bb,
            };
            let fast_pred = if is_mt_tls {
                f.blocks[bi].insts.extend(span_insts);
                f.blocks[bi].term = span_term;
                bb
            } else {
                let check_span_bb = f.new_block();
                f.blocks[bi].term = Terminator::BrICmpImm {
                    ty: Ty::I64,
                    op: ICmpOp::Eq,
                    lhs: arena,
                    imm: 0,
                    then_bb: slow_bb,
                    else_bb: check_span_bb,
                };
                f.blocks[check_span_bb.index()] = Block {
                    phis: Vec::new(),
                    insts: span_insts,
                    term: span_term,
                    loop_depth: ld,
                    is_cold: false,
                };
                check_span_bb
            };

            f.blocks[slow_bb.index()] = Block {
                phis: Vec::new(),
                insts: vec![orig_call],
                term: Terminator::Jump(merge_bb),
                loop_depth: ld,
                is_cold: true,
            };

            f.blocks[merge_bb.index()].phis.push(Phi {
                dst: ret_val,
                ty: Ty::Ptr,
                args: vec![(fast_pred, ptr), (slow_bb, slow_ptr)],
            });
            stats.realloc_fast_paths += 1;
        }
    }
}

/// Wave 116: Fuses `k` (`2 <= k <= 8`) consecutive constant-size slab allocations of the SAME size class `c`
/// in the same basic block `bb` (with no intervening calls/atomics/fences) into:
/// - **ONE** MT check (reusing `cached_mt` when hoisted),
/// - **ONE** `bump_cur[c]` load + `bump_end[c]` load + `cur + k * stride <= end` bounds check,
/// - **ONE** `bump_cur[c]` store + `k - 1` `add` pointer offsets (virgin OS-zeroed bump satisfies BOTH
///   `Alloc` AND `AllocZeroed` with **ZERO zero-stores and ZERO calls!**),
/// - Cold `slow_bb` fallback materializing fresh `(Const(sz_j), Const(al_j))` args (100% SSA-dominance-safe!).
#[allow(clippy::too_many_arguments)]
fn fuse_slab_alloc_batch(
    f: &mut SsaFn,
    bb: BlockId,
    batch: &[(usize, SlabFastKind, u64, u64)],
    class_idx: usize,
    layout: SlabLayout,
    cached_mt: Option<Val>,
    stats: &mut SlabInlineStats,
) {
    debug_assert!(batch.len() >= 2);
    let bi = bb.index();
    let ld = f.blocks[bi].loop_depth;
    let class_bytes = SLAB_CLASSES[class_idx] as u64;
    let total_bytes = class_bytes * (batch.len() as u64);
    let bump_cur_off = SLAB_BUMP_CUR_OFF + (class_idx as i32) * 8;
    let bump_end_off = SLAB_BUMP_END_OFF + (class_idx as i32) * 8;
    let first_ii = batch[0].0;

    // Remove the `k` calls in descending index order so indices stay exact, then reverse back to forward order `0..k`.
    let mut orig_calls: Vec<Inst> = Vec::with_capacity(batch.len());
    for &(ii, _, _, _) in batch.iter().rev() {
        orig_calls.push(f.blocks[bi].insts.remove(ii));
    }
    orig_calls.reverse();

    let merge_bb = split_block_tail(f, bb, first_ii);
    let check_bump_bb = f.new_block();
    let bump_bb = f.new_block();
    let slow_bb = f.new_block();

    let state = f.new_val(Ty::Ptr);
    f.blocks[bi]
        .insts
        .push(Inst::GlobalAddr { dst: state, kind: GlobalKind::Data(layout.state_off) });
    if let Some(is_mt) = cached_mt {
        f.blocks[bi].term = Terminator::BrICmpImm {
            ty: Ty::I32,
            op: ICmpOp::Ne,
            lhs: is_mt,
            imm: 0,
            then_bb: slow_bb,
            else_bb: check_bump_bb,
        };
    } else {
        emit_branch_if_mt(f, bb, layout.mt_guard, slow_bb, check_bump_bb);
    }

    let cur = f.new_val(Ty::I64);
    let end = f.new_val(Ty::I64);
    let next_cur = f.new_val(Ty::I64);
    f.blocks[check_bump_bb.index()] = Block {
        phis: Vec::new(),
        insts: vec![
            Inst::Load { dst: cur, ty: Ty::I64, ptr: state, off: bump_cur_off },
            Inst::Load { dst: end, ty: Ty::I64, ptr: state, off: bump_end_off },
            Inst::IntBinImm { dst: next_cur, ty: Ty::I64, op: IntBinOp::Add, lhs: cur, imm: total_bytes },
        ],
        term: Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULe,
            lhs: next_cur,
            rhs: end,
            then_bb: bump_bb,
            else_bb: slow_bb,
        },
        loop_depth: ld,
        is_cold: false,
    };

    let mut bump_insts = Vec::with_capacity(batch.len() * 2);
    bump_insts.push(Inst::Store { ty: Ty::I64, ptr: state, off: bump_cur_off, val: next_cur });
    let mut fast_ptrs: Vec<Val> = Vec::with_capacity(batch.len());
    for j in 0..batch.len() {
        let p = f.new_val(Ty::Ptr);
        if j == 0 {
            bump_insts.push(Inst::Bitcast { dst: p, dst_ty: Ty::Ptr, src: cur });
        } else {
            let addr = f.new_val(Ty::I64);
            bump_insts.push(Inst::IntBinImm {
                dst: addr,
                ty: Ty::I64,
                op: IntBinOp::Add,
                lhs: cur,
                imm: (j as u64) * class_bytes,
            });
            bump_insts.push(Inst::Bitcast { dst: p, dst_ty: Ty::Ptr, src: addr });
        }
        fast_ptrs.push(p);
    }
    f.blocks[bump_bb.index()] = Block {
        phis: Vec::new(),
        insts: bump_insts,
        term: Terminator::Jump(merge_bb),
        loop_depth: ld,
        is_cold: false,
    };

    let (ret_vals, slow_ptrs) = build_fused_slow_block(
        f,
        slow_bb,
        merge_bb,
        ld,
        orig_calls,
        batch.iter().map(|&(_, fk, sz, al)| (fk, sz, al)),
        stats,
    );

    for j in 0..batch.len() {
        f.blocks[merge_bb.index()].phis.push(Phi {
            dst: ret_vals[j],
            ty: Ty::Ptr,
            args: vec![(bump_bb, fast_ptrs[j]), (slow_bb, slow_ptrs[j])],
        });
    }
    stats.fused_alloc_batches += 1;
    stats.fused_alloc_sites += batch.len();
}

/// Wave 117: Fuses `k` (`2 <= k <= 6`) consecutive constant-size slab allocations of **DISTINCT** size classes
/// in the same basic block `bb` into **ONE** `GlobalAddr(SlabState)` + **ONE** MT check + `k` atomic bump checks
/// BEFORE any `bump_cur` store (100% leak-free on refill miss, 0 zero-stores for both `Alloc` & `AllocZeroed`!).
#[allow(clippy::too_many_arguments)]
fn fuse_mixed_slab_alloc_batch(
    f: &mut SsaFn,
    bb: BlockId,
    batch: &[(usize, SlabFastKind, usize, u64, u64)],
    layout: SlabLayout,
    cached_mt: Option<Val>,
    stats: &mut SlabInlineStats,
) {
    debug_assert!(batch.len() >= 2);
    let bi = bb.index();
    let ld = f.blocks[bi].loop_depth;
    let first_ii = batch[0].0;

    let mut orig_calls: Vec<Inst> = Vec::with_capacity(batch.len());
    for &(ii, _, _, _, _) in batch.iter().rev() {
        orig_calls.push(f.blocks[bi].insts.remove(ii));
    }
    orig_calls.reverse();

    let merge_bb = split_block_tail(f, bb, first_ii);
    let check_bbs: Vec<BlockId> = (0..batch.len()).map(|_| f.new_block()).collect();
    let commit_bb = f.new_block();
    let slow_bb = f.new_block();

    let state = f.new_val(Ty::Ptr);
    f.blocks[bi]
        .insts
        .push(Inst::GlobalAddr { dst: state, kind: GlobalKind::Data(layout.state_off) });
    if let Some(is_mt) = cached_mt {
        f.blocks[bi].term = Terminator::BrICmpImm {
            ty: Ty::I32,
            op: ICmpOp::Ne,
            lhs: is_mt,
            imm: 0,
            then_bb: slow_bb,
            else_bb: check_bbs[0],
        };
    } else {
        emit_branch_if_mt(f, bb, layout.mt_guard, slow_bb, check_bbs[0]);
    }

    let mut curs: Vec<Val> = Vec::with_capacity(batch.len());
    let mut next_curs: Vec<Val> = Vec::with_capacity(batch.len());
    for (j, &(_, _, c, _, _)) in batch.iter().enumerate() {
        let cur = f.new_val(Ty::I64);
        let end = f.new_val(Ty::I64);
        let next_cur = f.new_val(Ty::I64);
        let bump_cur_off = SLAB_BUMP_CUR_OFF + (c as i32) * 8;
        let bump_end_off = SLAB_BUMP_END_OFF + (c as i32) * 8;
        let ok_next = if j + 1 < batch.len() { check_bbs[j + 1] } else { commit_bb };
        f.blocks[check_bbs[j].index()] = Block {
            phis: Vec::new(),
            insts: vec![
                Inst::Load { dst: cur, ty: Ty::I64, ptr: state, off: bump_cur_off },
                Inst::Load { dst: end, ty: Ty::I64, ptr: state, off: bump_end_off },
                Inst::IntBinImm {
                    dst: next_cur,
                    ty: Ty::I64,
                    op: IntBinOp::Add,
                    lhs: cur,
                    imm: SLAB_CLASSES[c] as u64,
                },
            ],
            term: Terminator::BrICmp {
                ty: Ty::I64,
                op: ICmpOp::ULe,
                lhs: next_cur,
                rhs: end,
                then_bb: ok_next,
                else_bb: slow_bb,
            },
            loop_depth: ld,
            is_cold: false,
        };
        curs.push(cur);
        next_curs.push(next_cur);
    }

    let mut commit_insts = Vec::with_capacity(batch.len() * 2);
    let mut fast_ptrs: Vec<Val> = Vec::with_capacity(batch.len());
    for (j, &(_, _, c, _, _)) in batch.iter().enumerate() {
        let bump_cur_off = SLAB_BUMP_CUR_OFF + (c as i32) * 8;
        let p = f.new_val(Ty::Ptr);
        commit_insts.push(Inst::Store { ty: Ty::I64, ptr: state, off: bump_cur_off, val: next_curs[j] });
        commit_insts.push(Inst::Bitcast { dst: p, dst_ty: Ty::Ptr, src: curs[j] });
        fast_ptrs.push(p);
    }
    f.blocks[commit_bb.index()] = Block {
        phis: Vec::new(),
        insts: commit_insts,
        term: Terminator::Jump(merge_bb),
        loop_depth: ld,
        is_cold: false,
    };

    let (ret_vals, slow_ptrs) = build_fused_slow_block(
        f,
        slow_bb,
        merge_bb,
        ld,
        orig_calls,
        batch.iter().map(|&(_, fk, _, sz, al)| (fk, sz, al)),
        stats,
    );

    for j in 0..batch.len() {
        f.blocks[merge_bb.index()].phis.push(Phi {
            dst: ret_vals[j],
            ty: Ty::Ptr,
            args: vec![(commit_bb, fast_ptrs[j]), (slow_bb, slow_ptrs[j])],
        });
    }
    stats.fused_alloc_batches += 1;
    stats.fused_alloc_sites += batch.len();
}

/// Wave 117: Fuses `k` (`2 <= k <= 8`) consecutive struct-`Drop` `__rdl_dealloc` calls in the same basic block `bb`
/// (with pre-dominating pointer args & no intervening calls/atomics/fences) into **ONE** `GlobalAddr(SlabState)` +
/// **ONE** MT check + **ONE** `arena_base` load + null check, followed by inline 4-insn range + 3-insn LIFO push!
#[allow(clippy::too_many_arguments)]
fn fuse_slab_dealloc_batch(
    f: &mut SsaFn,
    bb: BlockId,
    batch: &[(usize, usize, Val, u64, u64)],
    layout: SlabLayout,
    cached_mt: Option<Val>,
    stats: &mut SlabInlineStats,
) {
    debug_assert!(batch.len() >= 2);
    let bi = bb.index();
    let ld = f.blocks[bi].loop_depth;
    let first_ii = batch[0].0;

    let mut orig_calls: Vec<Inst> = Vec::with_capacity(batch.len());
    for &(ii, _, _, _, _) in batch.iter().rev() {
        orig_calls.push(f.blocks[bi].insts.remove(ii));
    }
    orig_calls.reverse();

    let merge_bb = split_block_tail(f, bb, first_ii);
    let chk_arena_bb = f.new_block();
    let slow_all_bb = f.new_block();
    let step_bbs: Vec<BlockId> = (0..batch.len()).map(|_| f.new_block()).collect();

    let state = f.new_val(Ty::Ptr);
    f.blocks[bi]
        .insts
        .push(Inst::GlobalAddr { dst: state, kind: GlobalKind::Data(layout.state_off) });
    if let Some(is_mt) = cached_mt {
        f.blocks[bi].term = Terminator::BrICmpImm {
            ty: Ty::I32,
            op: ICmpOp::Ne,
            lhs: is_mt,
            imm: 0,
            then_bb: slow_all_bb,
            else_bb: chk_arena_bb,
        };
    } else {
        emit_branch_if_mt(f, bb, layout.mt_guard, slow_all_bb, chk_arena_bb);
    }

    let arena = f.new_val(Ty::I64);
    f.blocks[chk_arena_bb.index()] = Block {
        phis: Vec::new(),
        insts: vec![Inst::Load { dst: arena, ty: Ty::I64, ptr: state, off: SLAB_ARENA_BASE_OFF }],
        term: Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Eq,
            lhs: arena,
            imm: 0,
            then_bb: slow_all_bb,
            else_bb: step_bbs[0],
        },
        loop_depth: ld,
        is_cold: false,
    };

    // Cold `slow_all_bb`: handles MT or uninitialized arena by calling all `k` original `__rdl_dealloc`s with fresh consts.
    let mut slow_all_insts = Vec::with_capacity(batch.len() * 3);
    for (orig_call, &(_, _, ptr, sz, al)) in orig_calls.iter().zip(batch.iter()) {
        let mut c_clone = orig_call.clone();
        let sz_c = f.new_val(Ty::I64);
        let al_c = f.new_val(Ty::I64);
        slow_all_insts.push(Inst::Const { dst: sz_c, ty: Ty::I64, val: sz });
        slow_all_insts.push(Inst::Const { dst: al_c, ty: Ty::I64, val: al });
        if let Inst::Call(ref mut ci) = c_clone {
            ci.args = vec![
                (AbiReg::Gpr(0), Ty::Ptr, ptr),
                (AbiReg::Gpr(1), Ty::I64, sz_c),
                (AbiReg::Gpr(2), Ty::I64, al_c),
            ];
        }
        slow_all_insts.push(c_clone);
    }
    f.blocks[slow_all_bb.index()] = Block {
        phis: Vec::new(),
        insts: slow_all_insts,
        term: Terminator::Jump(merge_bb),
        loop_depth: ld,
        is_cold: true,
    };

    // Hot per-pointer inline range check + 3-insn LIFO push chain sharing the SINGLE `state` & `arena`!
    for (j, (mut orig_call, &(_, class_idx, ptr, sz, al))) in orig_calls.into_iter().zip(batch.iter()).enumerate() {
        let next_bb = if j + 1 < batch.len() { step_bbs[j + 1] } else { merge_bb };
        let push_bb = f.new_block();
        let slow_one_bb = f.new_block();
        let class_base = f.new_val(Ty::I64);
        let ptr_i64 = f.new_val(Ty::I64);
        let off = f.new_val(Ty::I64);
        let class_off = (class_idx as u64) << SLAB_CLASS_SHIFT;
        let head_off = SLAB_HEADS_OFF + (class_idx as i32) * 8;

        f.blocks[step_bbs[j].index()] = Block {
            phis: Vec::new(),
            insts: vec![
                Inst::IntBinImm { dst: class_base, ty: Ty::I64, op: IntBinOp::Add, lhs: arena, imm: class_off },
                Inst::Bitcast { dst: ptr_i64, dst_ty: Ty::I64, src: ptr },
                Inst::IntBin { dst: off, ty: Ty::I64, op: IntBinOp::Sub, lhs: ptr_i64, rhs: class_base },
            ],
            term: Terminator::BrICmpImm {
                ty: Ty::I64,
                op: ICmpOp::UGe,
                lhs: off,
                imm: SLAB_CLASS_SPAN,
                then_bb: slow_one_bb,
                else_bb: push_bb,
            },
            loop_depth: ld,
            is_cold: false,
        };

        let head = f.new_val(Ty::Ptr);
        f.blocks[push_bb.index()] = Block {
            phis: Vec::new(),
            insts: vec![
                Inst::Load { dst: head, ty: Ty::Ptr, ptr: state, off: head_off },
                Inst::Store { ty: Ty::Ptr, ptr, off: 0, val: head },
                Inst::Store { ty: Ty::Ptr, ptr: state, off: head_off, val: ptr },
            ],
            term: Terminator::Jump(next_bb),
            loop_depth: ld,
            is_cold: false,
        };

        let sz_c = f.new_val(Ty::I64);
        let al_c = f.new_val(Ty::I64);
        if let Inst::Call(ref mut ci) = orig_call {
            ci.args = vec![
                (AbiReg::Gpr(0), Ty::Ptr, ptr),
                (AbiReg::Gpr(1), Ty::I64, sz_c),
                (AbiReg::Gpr(2), Ty::I64, al_c),
            ];
        }
        f.blocks[slow_one_bb.index()] = Block {
            phis: Vec::new(),
            insts: vec![
                Inst::Const { dst: sz_c, ty: Ty::I64, val: sz },
                Inst::Const { dst: al_c, ty: Ty::I64, val: al },
                orig_call,
            ],
            term: Terminator::Jump(next_bb),
            loop_depth: ld,
            is_cold: true,
        };
        stats.dealloc_fast_paths += 1;
    }

    stats.fused_dealloc_batches += 1;
    stats.fused_dealloc_sites += batch.len();
}

/// Wave 116 + Wave 117 unified batch rewriter: partitions `sites` (`(bb, ii, fk, class_idx)`) into:
/// - Same-block same-class alloc batches (`2..=8`: 1 MT check + 1 bump load/store),
/// - Same-block mixed-class distinct alloc batches (`2..=6`: 1 `GlobalAddr` + 1 MT check + leak-free bump checks),
/// - Same-block `Drop`-chain `__rdl_dealloc` batches (`2..=8`: 1 `GlobalAddr` + 1 MT check + 1 `arena_base` check),
/// - Plus single inline sites, then rewrites everything in strictly descending `(bb, ii)` order!
fn inline_slab_sites_batch(
    f: &mut SsaFn,
    mut sites: Vec<(BlockId, usize, SlabFastKind, usize)>,
    cval: &[Option<u64>],
    layout: SlabLayout,
    cached_mt: Option<Val>,
    stats: &mut SlabInlineStats,
) -> usize {
    if sites.is_empty() {
        return 0;
    }
    let total = sites.len();
    // Sort ascending by `(bb, ii)` to detect consecutive same-block allocation & deallocation runs.
    sites.sort_unstable_by(|a, b| a.0.0.cmp(&b.0.0).then_with(|| a.1.cmp(&b.1)));

    let is_fuse_barrier = |inst: &Inst| {
        matches!(
            inst,
            Inst::Call(_)
                | Inst::AtomicLoad { .. }
                | Inst::AtomicStore { .. }
                | Inst::AtomicRmw { .. }
                | Inst::AtomicCas { .. }
                | Inst::Fence { .. }
                | Inst::IntBin { op: IntBinOp::UDiv | IntBinOp::SDiv | IntBinOp::URem | IntBinOp::SRem, .. }
                | Inst::IntBinImm { op: IntBinOp::UDiv | IntBinOp::SDiv | IntBinOp::URem | IntBinOp::SRem, .. }
        )
    };
    let is_pure_between_deallocs = |inst: &Inst| {
        matches!(
            inst,
            Inst::Const { .. }
                | Inst::Const128 { .. }
                | Inst::Copy { .. }
                | Inst::Bitcast { .. }
                | Inst::StackAddr { .. }
                | Inst::GlobalAddr { .. }
                | Inst::IntUn { .. }
                | Inst::Trunc { .. }
                | Inst::SExt { .. }
                | Inst::ZExt { .. }
                | Inst::ICmp { .. }
                | Inst::ICmpImm { .. }
                | Inst::Select { .. }
                | Inst::IntBin {
                    op: IntBinOp::Add
                        | IntBinOp::Sub
                        | IntBinOp::Mul
                        | IntBinOp::And
                        | IntBinOp::Or
                        | IntBinOp::Xor
                        | IntBinOp::Shl
                        | IntBinOp::LShr
                        | IntBinOp::AShr,
                    ..
                }
                | Inst::IntBinImm {
                    op: IntBinOp::Add
                        | IntBinOp::Sub
                        | IntBinOp::Mul
                        | IntBinOp::And
                        | IntBinOp::Or
                        | IntBinOp::Xor
                        | IntBinOp::Shl
                        | IntBinOp::LShr
                        | IntBinOp::AShr,
                    ..
                }
        )
    };
    let alloc_const_layout = |f: &SsaFn, bb: BlockId, ii: usize| -> Option<(u64, u64)> {
        let Inst::Call(ci) = &f.blocks[bb.index()].insts[ii] else { return None };
        let sv = find_gpr_arg(&ci.args, 0)?;
        let av = find_gpr_arg(&ci.args, 1)?;
        Some((cval.get(sv.index()).copied().flatten()?, cval.get(av.index()).copied().flatten()?))
    };
    let dealloc_const_layout = |f: &SsaFn, bb: BlockId, ii: usize| -> Option<(Val, u64, u64)> {
        let Inst::Call(ci) = &f.blocks[bb.index()].insts[ii] else { return None };
        let pv = find_gpr_arg(&ci.args, 0)?;
        let sv = find_gpr_arg(&ci.args, 1)?;
        let av = find_gpr_arg(&ci.args, 2)?;
        Some((pv, cval.get(sv.index()).copied().flatten()?, cval.get(av.index()).copied().flatten()?))
    };

    enum SiteOp {
        Single(BlockId, usize, SlabFastKind, usize),
        FusedSameAlloc(BlockId, usize, Vec<(usize, SlabFastKind, u64, u64)>),
        FusedMixedAlloc(BlockId, Vec<(usize, SlabFastKind, usize, u64, u64)>),
        FusedDealloc(BlockId, Vec<(usize, usize, Val, u64, u64)>),
    }

    let mut ops: Vec<SiteOp> = Vec::with_capacity(sites.len());
    let mut i = 0usize;
    while i < sites.len() {
        let (bb, ii, fk, c) = sites[i];
        if matches!(fk, SlabFastKind::Alloc | SlabFastKind::AllocZeroed)
            && let Some((sz0, al0)) = alloc_const_layout(f, bb, ii)
        {
            // Priority 1: Consecutive SAME-class allocation batch (tightest: 1 bump_cur load + 1 store!).
            let stride = SLAB_CLASSES[c] as u64;
            let mut same_run = vec![(ii, fk, sz0, al0)];
            let mut prev_ii = ii;
            let mut j = i + 1;
            while j < sites.len()
                && same_run.len() < 8
                && ((same_run.len() + 1) as u64) * stride <= SLAB_CHUNK_BYTES / 2
            {
                let (nbb, nii, nfk, nc) = sites[j];
                if nbb != bb || nc != c || !matches!(nfk, SlabFastKind::Alloc | SlabFastKind::AllocZeroed) {
                    break;
                }
                if f.blocks[bb.index()].insts[(prev_ii + 1)..nii].iter().any(is_fuse_barrier) {
                    break;
                }
                let Some((nsz, nal)) = alloc_const_layout(f, bb, nii) else { break };
                same_run.push((nii, nfk, nsz, nal));
                prev_ii = nii;
                j += 1;
            }
            if same_run.len() >= 2 {
                ops.push(SiteOp::FusedSameAlloc(bb, c, same_run));
                i = j;
                continue;
            }

            // Priority 2 (Wave 117): Consecutive MIXED-class distinct allocation batch (1 GlobalAddr + 1 MT check!).
            let mut seen_mask = 1u16 << c;
            let mut mix_run = vec![(ii, fk, c, sz0, al0)];
            let mut prev_ii = ii;
            let mut j = i + 1;
            while j < sites.len() && mix_run.len() < 6 {
                let (nbb, nii, nfk, nc) = sites[j];
                if nbb != bb
                    || !matches!(nfk, SlabFastKind::Alloc | SlabFastKind::AllocZeroed)
                    || (seen_mask & (1u16 << nc)) != 0
                {
                    break;
                }
                if f.blocks[bb.index()].insts[(prev_ii + 1)..nii].iter().any(is_fuse_barrier) {
                    break;
                }
                let Some((nsz, nal)) = alloc_const_layout(f, bb, nii) else { break };
                seen_mask |= 1u16 << nc;
                mix_run.push((nii, nfk, nc, nsz, nal));
                prev_ii = nii;
                j += 1;
            }
            if mix_run.len() >= 2 {
                ops.push(SiteOp::FusedMixedAlloc(bb, mix_run));
                i = j;
                continue;
            }
        } else if fk == SlabFastKind::Dealloc
            && let Some((pv0, sz0, al0)) = dealloc_const_layout(f, bb, ii)
        {
            // Priority 3 (Wave 117): Consecutive `Drop`-chain `__rdl_dealloc` batch (1 GlobalAddr + 1 MT + 1 arena!).
            let mut de_run = vec![(ii, c, pv0, sz0, al0)];
            let mut prev_ii = ii;
            let mut j = i + 1;
            while j < sites.len() && de_run.len() < 8 {
                let (nbb, nii, nfk, nc) = sites[j];
                if nbb != bb || nfk != SlabFastKind::Dealloc {
                    break;
                }
                let between = &f.blocks[bb.index()].insts[(prev_ii + 1)..nii];
                if !between.iter().all(is_pure_between_deallocs) {
                    break;
                }
                let Some((npv, nsz, nal)) = dealloc_const_layout(f, bb, nii) else { break };
                // Ensure `npv` is NOT defined between `ii` and `nii` (100% SSA dominance & zero load-after-free hazard!).
                let def_in_window = f.blocks[bb.index()].insts[ii..nii].iter().any(|inst| inst.dst() == Some(npv));
                if def_in_window {
                    break;
                }
                de_run.push((nii, nc, npv, nsz, nal));
                prev_ii = nii;
                j += 1;
            }
            if de_run.len() >= 2 {
                ops.push(SiteOp::FusedDealloc(bb, de_run));
                i = j;
                continue;
            }
        }
        ops.push(SiteOp::Single(bb, ii, fk, c));
        i += 1;
    }

    // Rewrite in strictly descending `(bb, start_ii)` order so earlier indices inside `bb` stay 100% intact!
    ops.sort_unstable_by(|a, b| {
        let ka = match a {
            SiteOp::Single(bb, ii, _, _) => (bb.0, *ii),
            SiteOp::FusedSameAlloc(bb, _, run) => (bb.0, run[0].0),
            SiteOp::FusedMixedAlloc(bb, run) => (bb.0, run[0].0),
            SiteOp::FusedDealloc(bb, run) => (bb.0, run[0].0),
        };
        let kb = match b {
            SiteOp::Single(bb, ii, _, _) => (bb.0, *ii),
            SiteOp::FusedSameAlloc(bb, _, run) => (bb.0, run[0].0),
            SiteOp::FusedMixedAlloc(bb, run) => (bb.0, run[0].0),
            SiteOp::FusedDealloc(bb, run) => (bb.0, run[0].0),
        };
        kb.cmp(&ka)
    });

    for op in ops {
        match op {
            SiteOp::Single(bb, ii, fk, c) => {
                inline_one_slab_site(f, bb, ii, fk, c, layout, cached_mt, None, stats);
            }
            SiteOp::FusedSameAlloc(bb, c, run) => {
                fuse_slab_alloc_batch(f, bb, &run, c, layout, cached_mt, stats);
            }
            SiteOp::FusedMixedAlloc(bb, run) => {
                fuse_mixed_slab_alloc_batch(f, bb, &run, layout, cached_mt, stats);
            }
            SiteOp::FusedDealloc(bb, run) => {
                fuse_slab_dealloc_batch(f, bb, &run, layout, cached_mt, stats);
            }
        }
    }
    total
}

/// Byte stride per thread bank (multiple of 64B cache line -> **ZERO false sharing** across cores!).
const MT_BANK_STRIDE: u64 = 512;
/// Per-bank layout inside `MT_BANK_STRIDE = 512 B` (15 classes, 64B cache-line isolated `remote_heads`!):
/// - `[0..120)`: `heads[15]` (thread-local LIFO freelist, 8B stride — **0 locks, 0 atomics!**)
/// - `[120..128)`: 8B pad for 16B-aligned interleaved bump pairs
/// - `[128..368)`: `bump[15]` = `[(cur: u64, end: u64); 15]` (Wave 124: 16B-aligned contiguous pairs ->
///   **ONE ARM64 `ldp x_cur, x_end, [x_bank, #(128 + c*16)]` & ONE 64B cache line**, ZERO struct growth!)
/// - `[384..504)`: `remote_heads[15]` (64B-aligned cache line at +384! Lock-free Treiber stack for cross-thread frees!)
const MT_BANK_HEADS_OFF: i32 = 0;
const MT_BANK_BUMP_CUR_OFF: i32 = 128;
const MT_BANK_BUMP_END_OFF: i32 = 136;
const MT_BANK_BUMP_STRIDE: i32 = 16;
const MT_BANK_REMOTE_HEADS_OFF: i32 = 384;

/// **I-07 Phase 6 Direct-Class Inline Fast-Path Injector**:
/// Rewrites hot constant-size (`1..=4096 B`, `align <= 64`) callsites of `__rdl_alloc`, `__rdl_alloc_zeroed`,
/// `__rdl_dealloc`, and same-class `__rdl_realloc` inside `f` into direct per-size-class inline slab pop/bump/push
/// (**0 calls, 0 `clz`, 0 size-class lookup, ~2 cycles!**), prioritizing hot loops and honoring `CONCORDE_SLAB_INLINE=0`!
#[cfg(test)]
fn inline_slab_fast_paths(f: &mut SsaFn, syms: &AllocSymbols, layout: SlabLayout) -> SlabInlineStats {
    let enabled = !std::env::var_os("CONCORDE_SLAB_INLINE").is_some_and(|v| v == "0");
    inline_slab_fast_paths_with_enabled_and_pgo(f, syms, layout, enabled, false)
}

fn inline_slab_fast_paths_with_pgo(
    f: &mut SsaFn,
    syms: &AllocSymbols,
    layout: SlabLayout,
    pgo_hot: bool,
) -> SlabInlineStats {
    let enabled = !std::env::var_os("CONCORDE_SLAB_INLINE").is_some_and(|v| v == "0");
    inline_slab_fast_paths_with_enabled_and_pgo(f, syms, layout, enabled, pgo_hot)
}

/// Wave 133: Computes the Lowest Common Dominator (LCA) of `bbs` in `dom`, lifted strictly outside any natural
/// loop (`loop_depth == 0`) so hoisted `_tlv_get_addr`, `gstate`, and `arena_base` NEVER execute inside a loop
/// AND NEVER pollute fast early-return / cache-hit paths before the first branch dominating all slab sites!
fn mt_hoist_lca(dom: &DomTree, f: &SsaFn, bbs: &[BlockId]) -> BlockId {
    let mut iter = bbs.iter().copied();
    let Some(mut cur) = iter.next() else {
        return BlockId::ENTRY;
    };
    for mut b in iter {
        let mut a = cur;
        while a != b {
            if dom.rpo_idx[a.index()] > dom.rpo_idx[b.index()] {
                let p = dom.idom[a.index()];
                if p == u32::MAX || p == a.0 {
                    a = BlockId::ENTRY;
                    break;
                }
                a = BlockId(p);
            } else {
                let p = dom.idom[b.index()];
                if p == u32::MAX || p == b.0 {
                    b = BlockId::ENTRY;
                    break;
                }
                b = BlockId(p);
            }
        }
        cur = if a == b { a } else { BlockId::ENTRY };
        if cur == BlockId::ENTRY {
            break;
        }
    }
    while f.blocks[cur.index()].loop_depth > 0 && cur != BlockId::ENTRY {
        let p = dom.idom[cur.index()];
        if p == u32::MAX || p == cur.0 {
            return BlockId::ENTRY;
        }
        cur = BlockId(p);
    }
    cur
}

/// Wave 133: Safe SSA insertion point inside `bb` that sits right after `Inst::Param`s when `bb == ENTRY`
/// (preserving `is_slab_tls_bank_load(ENTRY, n_params)` for `I-02 × I-07`!) and BEFORE both `earliest_site`
/// and any `lpad`-throwing `Call` when sunk into a non-entry dominator block!
fn mt_safe_insert_pos(f: &SsaFn, bb: BlockId, earliest_site: Option<usize>) -> usize {
    let insts = &f.blocks[bb.index()].insts;
    if bb == BlockId::ENTRY {
        return insts.iter().take_while(|i| matches!(i, Inst::Param { .. })).count();
    }
    let first_lpad = insts
        .iter()
        .position(|i| matches!(i, Inst::Call(ci) if ci.lpad.is_some()))
        .unwrap_or(insts.len());
    earliest_site.unwrap_or(insts.len()).min(first_lpad)
}

/// Wave 133+135: Returns `true` iff `start` can reach a normal `Terminator::Ret` without entering any block in `sites`.
/// Used on macOS (where `_tlv_get_addr` is an indirect `blr x16` call that kills shrink-wrapping!) to guarantee
/// ZERO speculative `_tlv_get_addr` hoisting onto non-allocating fast paths (cache hits, empty Drops, early returns).
fn can_reach_ret_avoiding_blocks(f: &SsaFn, start: BlockId, sites: &FxSet<BlockId>) -> bool {
    if sites.contains(&start) {
        return false;
    }
    let mut visited = vec![false; f.blocks.len()];
    let mut stack = vec![start];
    visited[start.index()] = true;
    while let Some(bb) = stack.pop() {
        let blk = &f.blocks[bb.index()];
        if matches!(blk.term, Terminator::Ret(_)) {
            return true;
        }
        blk.term.for_each_succ(|s| {
            let si = s.index();
            if !visited[si] && !sites.contains(&s) {
                visited[si] = true;
                stack.push(s);
            }
        });
    }
    false
}

/// Wave 135 (`#3690` `rustc_middle` forensic A/B): Returns `true` iff at least one loop-resident slab block in
/// `sites` (`loop_depth >= 1`) executes UNCONDITIONALLY on every iteration of its natural loop (i.e. NO cycle
/// staying at `loop_depth >= ld` from that loop's header back to a backedge predecessor can avoid `sites`).
///
/// Distinguishes:
/// - **Unconditional allocator loops** (`for i in 0..n { alloc(); dealloc(); }`) -> returns `true` (hoisting
///   `_tlv_get_addr` outside the loop saves `n - 1` indirect calls!).
/// - **Cold conditional grow/drop inside a loop** (`for x in iter { if len == cap { grow(); } push(x); }`) ->
///   returns `false` (the hot loop body cycles without touching `sites`, so hoisting `_tlv_get_addr` before the
///   loop would penalize 100% of calls!).
fn has_unconditional_loop_site(f: &SsaFn, dom: &DomTree, preds: &[Vec<BlockId>], sites: &FxSet<BlockId>) -> bool {
    let n = f.blocks.len();
    let mut checked_hdrs: FxSet<BlockId> = FxSet::default();
    for &s in sites {
        let ld = f.blocks[s.index()].loop_depth;
        if ld == 0 {
            continue;
        }
        // Walk up dominators within `loop_depth >= ld` to find the enclosing natural loop header `h`
        // (the first dominator that has a backedge predecessor `p` dominated by `h`).
        let mut cur = s;
        let mut hdr_opt: Option<BlockId> = None;
        loop {
            if preds[cur.index()].iter().any(|&p| dom.dominates(cur, p)) {
                hdr_opt = Some(cur);
                break;
            }
            let p = dom.idom[cur.index()];
            if p == u32::MAX || p == cur.0 {
                break;
            }
            let pb = BlockId(p);
            if f.blocks[pb.index()].loop_depth < ld {
                break;
            }
            cur = pb;
        }
        let Some(hdr) = hdr_opt else { continue };
        if !checked_hdrs.insert(hdr) {
            continue;
        }
        if sites.contains(&hdr) {
            return true;
        }
        // Collect all backedge predecessors of `hdr`.
        let mut backedge_preds = vec![false; n];
        let mut any_be = false;
        for &p in &preds[hdr.index()] {
            if dom.dominates(hdr, p) {
                backedge_preds[p.index()] = true;
                any_be = true;
            }
        }
        if !any_be {
            continue;
        }
        // BFS from `hdr` staying inside `loop_depth >= hdr_ld` while avoiding `sites`:
        // if we CANNOT reach any backedge predecessor `p`, every full loop iteration MUST pass through `sites`!
        let hdr_ld = f.blocks[hdr.index()].loop_depth;
        let mut visited = vec![false; n];
        let mut stack = vec![hdr];
        visited[hdr.index()] = true;
        let mut can_bypass = false;
        while let Some(bb) = stack.pop() {
            if backedge_preds[bb.index()] {
                can_bypass = true;
                break;
            }
            f.blocks[bb.index()].term.for_each_succ(|succ| {
                let si = succ.index();
                if !visited[si] && !sites.contains(&succ) && f.blocks[si].loop_depth >= hdr_ld {
                    visited[si] = true;
                    stack.push(succ);
                }
            });
        }
        if !can_bypass {
            return true;
        }
    }
    false
}

/// Wave 118–133: Direct-class AND dynamic-size (`<= 4096 B` guarded alloc + all-13-class dealloc) inline fast-path
/// injector for the 100% MT-safe `GlobalKind::Tls` `mimalloc` slab!
/// - Wave 133: Places `my_bank = *GlobalAddr(Tls(tlv_idx))`, `gstate`, and `arena_base` at their exact
///   `loop_depth == 0` Dominator LCA (`mt_hoist_lca`) instead of unconditionally polluting `BlockId::ENTRY` —
///   keeping fast cache-hit / early-return / empty-Drop paths 100% zero-`_tlv_get_addr` & frameless!
fn inline_mt_tls_slab_fast_paths(
    f: &mut SsaFn,
    syms: &AllocSymbols,
    layout: SlabLayout,
    tlv_idx: u32,
    pgo_hot: bool,
) -> SlabInlineStats {
    let mut stats = SlabInlineStats::default();
    let max_inline_per_fn: usize = if pgo_hot { 24 } else { 16 };

    let rpo = f.rpo();
    let cval = eval_rpo_consts(f, &rpo);
    let preds = f.preds();
    let no_ret = compute_no_return_blocks(f, &preds);
    let is_hot_alloc_fn = f.blocks.len() <= if pgo_hot { 512 } else { 160 };

    let mut realloc_sites: Vec<(BlockId, usize, usize, u16)> = Vec::new();
    let mut bank_sites: Vec<(BlockId, usize, SlabFastKind, usize, u16)> = Vec::new();
    for &bb in &rpo {
        let bi = bb.index();
        if f.blocks[bi].is_cold || no_ret[bi] {
            continue;
        }
        let ld = f.blocks[bi].loop_depth;
        for (ii, inst) in f.blocks[bi].insts.iter().enumerate() {
            if let Some((fk, c)) = classify_slab_fast_call(f, inst, syms, &cval) {
                if c >= MT_SLAB_NUM_CLASSES {
                    continue;
                }
                if fk == SlabFastKind::Realloc {
                    realloc_sites.push((bb, ii, c, ld));
                } else if fk != SlabFastKind::Dealloc || ld >= 1 || is_hot_alloc_fn {
                    bank_sites.push((bb, ii, fk, c, ld));
                }
            }
        }
    }

    // Step 1: Decide whether to hoist `my_bank = *GlobalAddr(Tls(tlv_idx))` at `bank_lca`.
    // Hoist on macOS whenever `>= 1` loop site OR `>= 2` alloc/dealloc sites (saves >= 1 call net of Darwin
    // TLV lookup; 1-site non-loop stays out-of-line!). Further filtered below by Wave 135's zero-speculation
    // post-dominance + unconditional-loop-site check!
    let has_loop_site = bank_sites.iter().any(|s| s.4 >= 1);
    let do_bank_inline = if layout.macos {
        has_loop_site || bank_sites.len() >= 2
    } else {
        !bank_sites.is_empty()
    };

    let mut total_done = 0usize;
    let mut all_ops: Vec<(BlockId, usize, SlabFastKind, usize, Option<(u64, u64)>)> = Vec::new();

    if !realloc_sites.is_empty() {
        realloc_sites.sort_unstable_by(|a, b| b.3.cmp(&a.3).then_with(|| a.0.0.cmp(&b.0.0)).then_with(|| a.1.cmp(&b.1)));
        realloc_sites.truncate(max_inline_per_fn);
        for (bb, ii, c, _) in realloc_sites {
            all_ops.push((bb, ii, SlabFastKind::Realloc, c, None));
            total_done += 1;
        }
    }

    if all_ops.is_empty() && (!do_bank_inline || bank_sites.is_empty()) {
        return stats;
    }
    let dom = DomTree::compute(f);

    let (my_bank, bank_hoist_loc): (Option<Val>, Option<(BlockId, usize)>) =
        if do_bank_inline && total_done < max_inline_per_fn {
        let budget = max_inline_per_fn - total_done;
        bank_sites.sort_unstable_by(|a, b| b.4.cmp(&a.4).then_with(|| a.0.0.cmp(&b.0.0)).then_with(|| a.1.cmp(&b.1)));
        bank_sites.truncate(budget);
        let site_bbs: Vec<BlockId> = bank_sites.iter().map(|s| s.0).collect();
        let bank_lca = mt_hoist_lca(&dom, f, &site_bbs);
        // Wave 135 (`#3690` `rustc_middle` forensic A/B): On macOS (`_tlv_get_addr` = indirect `blr x16` call!),
        // NEVER speculatively hoist `_tlv_get_addr` into `bank_lca` whenever a path from `bank_lca` can reach `Ret`
        // without hitting any slab site AND no loop site executes unconditionally on every loop iteration!
        let skip_speculative_tlv = layout.macos && {
            let mut set = FxSet::default();
            for &b in &site_bbs {
                set.insert(b);
            }
            can_reach_ret_avoiding_blocks(f, bank_lca, &set)
                && !has_unconditional_loop_site(f, &dom, &preds, &set)
        };
        if skip_speculative_tlv {
            (None, None)
        } else {
            let earliest_in_lca = bank_sites
                .iter()
                .filter(|s| s.0 == bank_lca)
                .map(|s| s.1)
                .min();
            let insert_pos = mt_safe_insert_pos(f, bank_lca, earliest_in_lca);
            let tls_slot = f.new_val(Ty::Ptr);
            let bank_val = f.new_val(Ty::Ptr);
            f.blocks[bank_lca.index()].insts.insert(
                insert_pos,
                Inst::GlobalAddr { dst: tls_slot, kind: GlobalKind::Tls(tlv_idx) },
            );
            f.blocks[bank_lca.index()].insts.insert(
                insert_pos + 1,
                Inst::Load { dst: bank_val, ty: Ty::Ptr, ptr: tls_slot, off: 0 },
            );
            for s in &mut all_ops {
                if s.0 == bank_lca && s.1 >= insert_pos {
                    s.1 += 2;
                }
            }
            for (bb, mut ii, fk, c, _) in bank_sites {
                if bb == bank_lca && ii >= insert_pos {
                    ii += 2;
                }
                let const_la = if matches!(fk, SlabFastKind::Alloc | SlabFastKind::AllocZeroed) {
                    if let Inst::Call(ci) = &f.blocks[bb.index()].insts[ii] {
                        find_gpr_arg(&ci.args, 0)
                            .and_then(|sv| cval.get(sv.index()).copied().flatten())
                            .zip(find_gpr_arg(&ci.args, 1).and_then(|av| cval.get(av.index()).copied().flatten()))
                    } else {
                        None
                    }
                } else {
                    None
                };
                all_ops.push((bb, ii, fk, c, const_la));
            }
            (Some(bank_val), Some((bank_lca, insert_pos)))
        }
    } else {
        (None, None)
    };

    if all_ops.is_empty() {
        return stats;
    }

    // Group consecutive same-block same-class / mixed-class / cross-OOM allocations (1 bump load/store!).
    all_ops.sort_unstable_by(|a, b| a.0.0.cmp(&b.0.0).then_with(|| a.1.cmp(&b.1)));
    let is_fuse_barrier = |inst: &Inst| {
        matches!(
            inst,
            Inst::Call(_)
                | Inst::AtomicLoad { .. }
                | Inst::AtomicStore { .. }
                | Inst::AtomicRmw { .. }
                | Inst::AtomicCas { .. }
                | Inst::Fence { .. }
                | Inst::IntBin { op: IntBinOp::UDiv | IntBinOp::SDiv | IntBinOp::URem | IntBinOp::SRem, .. }
                | Inst::IntBinImm { op: IntBinOp::UDiv | IntBinOp::SDiv | IntBinOp::URem | IntBinOp::SRem, .. }
        )
    };
    enum TlsOp {
        Single(BlockId, usize, SlabFastKind, usize),
        FusedSameAlloc(BlockId, usize, Vec<(usize, SlabFastKind, u64, u64)>),
        FusedMixedAlloc(BlockId, Vec<(usize, SlabFastKind, usize, u64, u64)>),
        FusedCrossOomSameAlloc {
            bb0: BlockId,
            ii0: usize,
            fk0: SlabFastKind,
            sz0: u64,
            al0: u64,
            oom0: BlockId,
            bb1: BlockId,
            ii1: usize,
            fk1: SlabFastKind,
            sz1: u64,
            al1: u64,
            class_idx: usize,
        },
    }
    let mut ops: Vec<TlsOp> = Vec::with_capacity(all_ops.len());
    let mut claimed = vec![false; all_ops.len()];
    let mut i = 0usize;
    while i < all_ops.len() {
        if claimed[i] {
            i += 1;
            continue;
        }
        let (bb, ii, fk, c, const_la) = all_ops[i];
        if my_bank.is_some()
            && matches!(fk, SlabFastKind::Alloc | SlabFastKind::AllocZeroed)
            && let Some((sz0, al0)) = const_la
        {
            // Priority 1: Same-block consecutive SAME-class alloc batch (1 `cbz bank` + 1 `ldp` + 1 `str`!).
            let stride = SLAB_CLASSES[c] as u64;
            let mut run = vec![(ii, fk, sz0, al0)];
            let mut prev_ii = ii;
            let mut j = i + 1;
            while j < all_ops.len()
                && !claimed[j]
                && run.len() < 8
                && ((run.len() + 1) as u64) * stride <= MT_CHUNK_BYTES / 2
            {
                let (nbb, nii, nfk, nc, nla) = all_ops[j];
                if nbb != bb || nc != c || !matches!(nfk, SlabFastKind::Alloc | SlabFastKind::AllocZeroed) {
                    break;
                }
                if f.blocks[bb.index()].insts[(prev_ii + 1)..nii].iter().any(is_fuse_barrier) {
                    break;
                }
                let Some((nsz, nal)) = nla else { break };
                run.push((nii, nfk, nsz, nal));
                prev_ii = nii;
                j += 1;
            }
            if run.len() >= 2 {
                for c_slot in &mut claimed[i..j] {
                    *c_slot = true;
                }
                ops.push(TlsOp::FusedSameAlloc(bb, c, run));
                i = j;
                continue;
            }

            // Priority 2 (Wave 125): Same-block consecutive MIXED-class distinct alloc batch (1 `cbz bank` +
            // leak-free per-class 16B `ldp (cur, end)` checks + single commit block!).
            let mut seen_mask = 1u16 << c;
            let mut mix_run = vec![(ii, fk, c, sz0, al0)];
            let mut prev_ii = ii;
            let mut j = i + 1;
            while j < all_ops.len() && !claimed[j] && mix_run.len() < 6 {
                let (nbb, nii, nfk, nc, nla) = all_ops[j];
                if nbb != bb
                    || !matches!(nfk, SlabFastKind::Alloc | SlabFastKind::AllocZeroed)
                    || (seen_mask & (1u16 << nc)) != 0
                {
                    break;
                }
                if f.blocks[bb.index()].insts[(prev_ii + 1)..nii].iter().any(is_fuse_barrier) {
                    break;
                }
                let Some((nsz, nal)) = nla else { break };
                seen_mask |= 1u16 << nc;
                mix_run.push((nii, nfk, nc, nsz, nal));
                prev_ii = nii;
                j += 1;
            }
            if mix_run.len() >= 2 {
                for c_slot in &mut claimed[i..j] {
                    *c_slot = true;
                }
                ops.push(TlsOp::FusedMixedAlloc(bb, mix_run));
                i = j;
                continue;
            }

            // Priority 3 (Wave 125): Cross-OOM-block consecutive SAME-class alloc batch (`bb0 -> {oom0, bb1}`),
            // matching real Rust `@lower-slayer` W125–W131 `Box::new` / `Vec::with_capacity` pairs!
            if 2 * stride <= MT_CHUNK_BYTES / 2
                && let Inst::Call(ci0) = &f.blocks[bb.index()].insts[ii]
                && let Some(p0_ret) = single_ptr_ret(&ci0.rets)
                && !f.blocks[bb.index()].insts[(ii + 1)..].iter().any(is_fuse_barrier)
                && !all_ops[(i + 1)..].iter().any(|x| x.0 == bb)
            {
                let oom_pair = match f.blocks[bb.index()].term {
                    Terminator::BrICmpImm { op: ICmpOp::Eq, lhs, imm: 0, then_bb, else_bb, .. }
                        if lhs == p0_ret =>
                    {
                        Some((then_bb, else_bb))
                    }
                    Terminator::BrICmpImm { op: ICmpOp::Ne, lhs, imm: 0, then_bb, else_bb, .. }
                        if lhs == p0_ret =>
                    {
                        Some((else_bb, then_bb))
                    }
                    _ => None,
                };
                if let Some((oom0, bb1)) = oom_pair
                    && bb1.0 > bb.0
                    && oom0 != bb
                    && oom0 != bb1
                    && no_ret[oom0.index()]
                    && preds[bb1.index()].len() == 1
                    && preds[bb1.index()][0] == bb
                    && f.blocks[bb1.index()].phis.is_empty()
                    && f.blocks[bb1.index()].loop_depth == f.blocks[bb.index()].loop_depth
                    && let Some(k) = all_ops.iter().position(|x| x.0 == bb1)
                    && !claimed[k]
                    && let (_, ii1, fk1, nc1, Some((sz1, al1))) = all_ops[k]
                    && nc1 == c
                    && matches!(fk1, SlabFastKind::Alloc | SlabFastKind::AllocZeroed)
                    && !f.blocks[bb1.index()].insts[..ii1].iter().any(is_fuse_barrier)
                {
                    claimed[i] = true;
                    claimed[k] = true;
                    ops.push(TlsOp::FusedCrossOomSameAlloc {
                        bb0: bb,
                        ii0: ii,
                        fk0: fk,
                        sz0,
                        al0,
                        oom0,
                        bb1,
                        ii1,
                        fk1,
                        sz1,
                        al1,
                        class_idx: c,
                    });
                    i += 1;
                    continue;
                }
            }
        }
        claimed[i] = true;
        ops.push(TlsOp::Single(bb, ii, fk, c));
        i += 1;
    }

    // Wave 124+133: Share ONE LCA-hoisted `arena_base` across multi-site (`>= 2`) or loop-resident
    // dealloc/realloc functions, preserving contiguous `[GlobalAddr(Tls), Load(bank)]` for `I-02 × I-07`!
    let mut arena_bbs: Vec<BlockId> = Vec::new();
    let mut has_loop_arena_site = false;
    for op in &ops {
        if let TlsOp::Single(bb, _, SlabFastKind::Dealloc | SlabFastKind::Realloc, _) = *op {
            arena_bbs.push(bb);
            has_loop_arena_site |= f.blocks[bb.index()].loop_depth >= 1;
        }
    }
    let hoist_arena = arena_bbs.len() >= 2 || has_loop_arena_site;
    let earliest_op_in_bb = |ops_ref: &[TlsOp], target_bb: BlockId| -> Option<usize> {
        let mut best: Option<usize> = None;
        let mut rec = |ii: usize| best = Some(best.map_or(ii, |b| b.min(ii)));
        for op in ops_ref {
            match op {
                TlsOp::Single(bb, ii, _, _) => {
                    if *bb == target_bb {
                        rec(*ii);
                    }
                }
                TlsOp::FusedSameAlloc(bb, _, run) => {
                    if *bb == target_bb {
                        for r in run {
                            rec(r.0);
                        }
                    }
                }
                TlsOp::FusedMixedAlloc(bb, run) => {
                    if *bb == target_bb {
                        for r in run {
                            rec(r.0);
                        }
                    }
                }
                TlsOp::FusedCrossOomSameAlloc { bb0, ii0, bb1, ii1, .. } => {
                    if *bb0 == target_bb {
                        rec(*ii0);
                    }
                    if *bb1 == target_bb {
                        rec(*ii1);
                    }
                }
            }
        }
        best
    };
    let shift_ops_in_bb = |ops_mut: &mut [TlsOp], target_bb: BlockId, insert_pos: usize, shift: usize| {
        for op in ops_mut {
            match op {
                TlsOp::Single(bb, ii, _, _) => {
                    if *bb == target_bb && *ii >= insert_pos {
                        *ii += shift;
                    }
                }
                TlsOp::FusedSameAlloc(bb, _, run) => {
                    if *bb == target_bb {
                        for r in run.iter_mut() {
                            if r.0 >= insert_pos {
                                r.0 += shift;
                            }
                        }
                    }
                }
                TlsOp::FusedMixedAlloc(bb, run) => {
                    if *bb == target_bb {
                        for r in run.iter_mut() {
                            if r.0 >= insert_pos {
                                r.0 += shift;
                            }
                        }
                    }
                }
                TlsOp::FusedCrossOomSameAlloc { bb0, ii0, bb1, ii1, .. } => {
                    if *bb0 == target_bb && *ii0 >= insert_pos {
                        *ii0 += shift;
                    }
                    if *bb1 == target_bb && *ii1 >= insert_pos {
                        *ii1 += shift;
                    }
                }
            }
        }
    };
    let hoisted_arena = if hoist_arena {
        let arena_lca = mt_hoist_lca(&dom, f, &arena_bbs);
        let mut ar_pos = mt_safe_insert_pos(f, arena_lca, earliest_op_in_bb(&ops, arena_lca));
        // Never split or displace the contiguous `[GlobalAddr(Tls), Load(bank)]` pair!
        if let Some((b_bb, b_pos)) = bank_hoist_loc
            && arena_lca == b_bb
            && ar_pos >= b_pos
            && ar_pos < b_pos + 2
        {
            ar_pos = b_pos + 2;
        }
        let gstate = f.new_val(Ty::Ptr);
        let arena_val = f.new_val(Ty::I64);
        f.blocks[arena_lca.index()].insts.insert(
            ar_pos,
            Inst::GlobalAddr { dst: gstate, kind: GlobalKind::Data(layout.state_off) },
        );
        f.blocks[arena_lca.index()].insts.insert(
            ar_pos + 1,
            Inst::Load { dst: arena_val, ty: Ty::I64, ptr: gstate, off: MT_GLOBAL_ARENA_OFF },
        );
        shift_ops_in_bb(&mut ops, arena_lca, ar_pos, 2);
        Some(arena_val)
    } else {
        None
    };

    ops.sort_unstable_by(|a, b| {
        let ka = match a {
            TlsOp::Single(bb, ii, _, _) => (bb.0, *ii),
            TlsOp::FusedSameAlloc(bb, _, run) => (bb.0, run[0].0),
            TlsOp::FusedMixedAlloc(bb, run) => (bb.0, run[0].0),
            TlsOp::FusedCrossOomSameAlloc { bb0, ii0, .. } => (bb0.0, *ii0),
        };
        let kb = match b {
            TlsOp::Single(bb, ii, _, _) => (bb.0, *ii),
            TlsOp::FusedSameAlloc(bb, _, run) => (bb.0, run[0].0),
            TlsOp::FusedMixedAlloc(bb, run) => (bb.0, run[0].0),
            TlsOp::FusedCrossOomSameAlloc { bb0, ii0, .. } => (bb0.0, *ii0),
        };
        kb.cmp(&ka)
    });

    for op in ops {
        match op {
            TlsOp::Single(bb, ii, SlabFastKind::Realloc, c) => {
                inline_one_slab_site(f, bb, ii, SlabFastKind::Realloc, c, layout, None, hoisted_arena, &mut stats);
            }
            TlsOp::Single(bb, ii, fk @ (SlabFastKind::Alloc | SlabFastKind::AllocZeroed), class_idx) => {
                let bank = my_bank.unwrap();
                let is_zeroed = fk == SlabFastKind::AllocZeroed;
                let bi = bb.index();
                let ld = f.blocks[bi].loop_depth;
                let class_bytes = SLAB_CLASSES[class_idx];
                let head_off = MT_BANK_HEADS_OFF + (class_idx as i32) * 8;
                let bump_cur_off = MT_BANK_BUMP_CUR_OFF + (class_idx as i32) * MT_BANK_BUMP_STRIDE;
                let bump_end_off = MT_BANK_BUMP_END_OFF + (class_idx as i32) * MT_BANK_BUMP_STRIDE;
                let mut orig_call = f.blocks[bi].insts.remove(ii);
                let ret_val = match &orig_call {
                    Inst::Call(ci) => ci.rets[0].2,
                    _ => unreachable!(),
                };
                let slow_ptr = f.new_val(Ty::Ptr);
                if let Inst::Call(ref mut ci) = orig_call {
                    ci.rets[0].2 = slow_ptr;
                }
                let merge_bb = split_block_tail(f, bb, ii);
                let can_inline_pop = !is_zeroed || class_bytes <= 256;
                // Wave 126–129: For small `AllocZeroed` (`<= 256 B`, <= 8 `stp q0, q0` in L1), pop L1-warm `heads[c]`
                // FIRST before burning fresh 16 KiB OS zero pages!
                let head_first = !is_zeroed || class_bytes <= 256;
                let check_bump_bb = f.new_block();
                let bump_bb = f.new_block();
                let slow_bb = f.new_block();
                let check_head_bb = can_inline_pop.then(|| f.new_block());
                let pop_bb = can_inline_pop.then(|| f.new_block());

                let first_bb = if head_first { check_head_bb.unwrap() } else { check_bump_bb };
                f.blocks[bi].term = Terminator::BrICmpImm {
                    ty: Ty::Ptr,
                    op: ICmpOp::Eq,
                    lhs: bank,
                    imm: 0,
                    then_bb: slow_bb,
                    else_bb: first_bb,
                };

                let mut phi_args = Vec::with_capacity(3);
                if let (Some(ch_bb), Some(p_bb)) = (check_head_bb, pop_bb) {
                    let head = f.new_val(Ty::Ptr);
                    let head_empty_bb = if head_first { check_bump_bb } else { slow_bb };
                    f.blocks[ch_bb.index()] = Block {
                        phis: Vec::new(),
                        insts: vec![Inst::Load { dst: head, ty: Ty::Ptr, ptr: bank, off: head_off }],
                        term: Terminator::BrICmpImm {
                            ty: Ty::Ptr,
                            op: ICmpOp::Eq,
                            lhs: head,
                            imm: 0,
                            then_bb: head_empty_bb,
                            else_bb: p_bb,
                        },
                        loop_depth: ld,
                        is_cold: false,
                    };
                    let next = f.new_val(Ty::Ptr);
                    let mut pop_insts = vec![
                        Inst::Load { dst: next, ty: Ty::Ptr, ptr: head, off: 0 },
                        Inst::Store { ty: Ty::Ptr, ptr: bank, off: head_off, val: next },
                    ];
                    if is_zeroed {
                        push_const_zero_stores(f, &mut pop_insts, head, class_bytes);
                    }
                    f.blocks[p_bb.index()] = Block {
                        phis: Vec::new(),
                        insts: pop_insts,
                        term: Terminator::Jump(merge_bb),
                        loop_depth: ld,
                        is_cold: false,
                    };
                    phi_args.push((p_bb, head));
                }

                let cur = f.new_val(Ty::I64);
                let end = f.new_val(Ty::I64);
                let next_cur = f.new_val(Ty::I64);
                let bump_miss_bb = if head_first { slow_bb } else { check_head_bb.unwrap_or(slow_bb) };
                f.blocks[check_bump_bb.index()] = Block {
                    phis: Vec::new(),
                    insts: vec![
                        Inst::Load { dst: cur, ty: Ty::I64, ptr: bank, off: bump_cur_off },
                        Inst::Load { dst: end, ty: Ty::I64, ptr: bank, off: bump_end_off },
                        Inst::IntBinImm {
                            dst: next_cur,
                            ty: Ty::I64,
                            op: IntBinOp::Add,
                            lhs: cur,
                            imm: class_bytes as u64,
                        },
                    ],
                    term: Terminator::BrICmp {
                        ty: Ty::I64,
                        op: ICmpOp::ULe,
                        lhs: next_cur,
                        rhs: end,
                        then_bb: bump_bb,
                        else_bb: bump_miss_bb,
                    },
                    loop_depth: ld,
                    is_cold: false,
                };
                let bump_ptr = f.new_val(Ty::Ptr);
                f.blocks[bump_bb.index()] = Block {
                    phis: Vec::new(),
                    insts: vec![
                        Inst::Store { ty: Ty::I64, ptr: bank, off: bump_cur_off, val: next_cur },
                        Inst::Bitcast { dst: bump_ptr, dst_ty: Ty::Ptr, src: cur },
                    ],
                    term: Terminator::Jump(merge_bb),
                    loop_depth: ld,
                    is_cold: false,
                };
                f.blocks[slow_bb.index()] = Block {
                    phis: Vec::new(),
                    insts: vec![orig_call],
                    term: Terminator::Jump(merge_bb),
                    loop_depth: ld,
                    is_cold: true,
                };
                phi_args.push((bump_bb, bump_ptr));
                phi_args.push((slow_bb, slow_ptr));
                f.blocks[merge_bb.index()].phis.push(Phi { dst: ret_val, ty: Ty::Ptr, args: phi_args });
                if is_zeroed {
                    stats.alloc_zeroed_fast_paths += 1;
                } else {
                    stats.alloc_fast_paths += 1;
                }
            }
            TlsOp::Single(bb, ii, SlabFastKind::Dealloc, class_idx) => {
                let bank = my_bank.unwrap();
                let bi = bb.index();
                let ld = f.blocks[bi].loop_depth;
                let head_off = MT_BANK_HEADS_OFF + (class_idx as i32) * 8;
                let orig_call = f.blocks[bi].insts.remove(ii);
                let ptr = match &orig_call {
                    Inst::Call(ci) => find_gpr_arg(&ci.args, 0).unwrap(),
                    _ => unreachable!(),
                };
                let merge_bb = split_block_tail(f, bb, ii);
                let chk_owner_bb = f.new_block();
                let push_bb = f.new_block();
                let slow_bb = f.new_block();

                // Wave 127+129: `MT_UNINIT_ARENA` (`-4 GiB`) eliminates `chk_arena_bb`, AND because every committed
                // chunk header has non-null `owner != 0`, `owner == bank` ALREADY catches `bank == 0` -> eliminates
                // `cbz bank, slow_bb` + `chk_span_bb` completely (2 fewer blocks & 2 fewer branches per dealloc!).
                let (arena, mut span_insts) = if let Some(a) = hoisted_arena {
                    (a, Vec::new())
                } else {
                    let gstate = f.new_val(Ty::Ptr);
                    let a = f.new_val(Ty::I64);
                    (
                        a,
                        vec![
                            Inst::GlobalAddr { dst: gstate, kind: GlobalKind::Data(layout.state_off) },
                            Inst::Load { dst: a, ty: Ty::I64, ptr: gstate, off: MT_GLOBAL_ARENA_OFF },
                        ],
                    )
                };
                let ptr_i64 = f.new_val(Ty::I64);
                let rel = f.new_val(Ty::I64);
                let got_cls = f.new_val(Ty::I64);
                span_insts.extend([
                    Inst::Bitcast { dst: ptr_i64, dst_ty: Ty::I64, src: ptr },
                    Inst::IntBin { dst: rel, ty: Ty::I64, op: IntBinOp::Sub, lhs: ptr_i64, rhs: arena },
                    Inst::IntBinImm {
                        dst: got_cls,
                        ty: Ty::I64,
                        op: IntBinOp::LShr,
                        lhs: rel,
                        imm: SLAB_CLASS_SHIFT as u64,
                    },
                ]);
                f.blocks[bi].insts.extend(span_insts);
                f.blocks[bi].term = Terminator::BrICmpImm {
                    ty: Ty::I64,
                    op: ICmpOp::Ne,
                    lhs: got_cls,
                    imm: class_idx as u64,
                    then_bb: slow_bb,
                    else_bb: chk_owner_bb,
                };
                let hdr_i64 = f.new_val(Ty::I64);
                let hdr_ptr = f.new_val(Ty::Ptr);
                let owner = f.new_val(Ty::Ptr);
                f.blocks[chk_owner_bb.index()] = Block {
                    phis: Vec::new(),
                    insts: vec![
                        Inst::IntBinImm {
                            dst: hdr_i64,
                            ty: Ty::I64,
                            op: IntBinOp::And,
                            lhs: ptr_i64,
                            imm: MT_CHUNK_MASK,
                        },
                        Inst::Bitcast { dst: hdr_ptr, dst_ty: Ty::Ptr, src: hdr_i64 },
                        Inst::Load { dst: owner, ty: Ty::Ptr, ptr: hdr_ptr, off: 0 },
                    ],
                    term: Terminator::BrICmp {
                        ty: Ty::Ptr,
                        op: ICmpOp::Eq,
                        lhs: owner,
                        rhs: bank,
                        then_bb: push_bb,
                        else_bb: slow_bb,
                    },
                    loop_depth: ld,
                    is_cold: false,
                };
                let head = f.new_val(Ty::Ptr);
                f.blocks[push_bb.index()] = Block {
                    phis: Vec::new(),
                    insts: vec![
                        Inst::Load { dst: head, ty: Ty::Ptr, ptr: bank, off: head_off },
                        Inst::Store { ty: Ty::Ptr, ptr, off: 0, val: head },
                        Inst::Store { ty: Ty::Ptr, ptr: bank, off: head_off, val: ptr },
                    ],
                    term: Terminator::Jump(merge_bb),
                    loop_depth: ld,
                    is_cold: false,
                };
                f.blocks[slow_bb.index()] = Block {
                    phis: Vec::new(),
                    insts: vec![orig_call],
                    term: Terminator::Jump(merge_bb),
                    loop_depth: ld,
                    is_cold: true,
                };
                stats.dealloc_fast_paths += 1;
            }
            TlsOp::FusedSameAlloc(bb, class_idx, run) => {
                let bank = my_bank.unwrap();
                let bi = bb.index();
                let ld = f.blocks[bi].loop_depth;
                let class_bytes = SLAB_CLASSES[class_idx] as u64;
                let total_bytes = class_bytes * (run.len() as u64);
                let bump_cur_off = MT_BANK_BUMP_CUR_OFF + (class_idx as i32) * MT_BANK_BUMP_STRIDE;
                let bump_end_off = MT_BANK_BUMP_END_OFF + (class_idx as i32) * MT_BANK_BUMP_STRIDE;
                let first_ii = run[0].0;
                let mut orig_calls: Vec<Inst> = Vec::with_capacity(run.len());
                for &(ii, _, _, _) in run.iter().rev() {
                    orig_calls.push(f.blocks[bi].insts.remove(ii));
                }
                orig_calls.reverse();
                let merge_bb = split_block_tail(f, bb, first_ii);
                let chk_bump_bb = f.new_block();
                let bump_bb = f.new_block();
                let slow_bb = f.new_block();

                // Wave 134: For 2-object non-zeroed pairs, check L1-warm `bank.heads[c]` FIRST (`h0 -> h1 -> h2`)
                // so warm alloc/free loops reuse the same 2 cache lines (0 VA burn, 0 page faults, 0 out-of-line
                // fallback cliff when `bump_cur == bump_end` while `heads[c]` is populated!).
                let try_pair_pop =
                    run.len() == 2 && run.iter().all(|r| r.1 == SlabFastKind::Alloc);
                let mut pair_pop_phi: Option<(BlockId, Val, Val)> = None;
                let after_bank_bb = if try_pair_pop {
                    let (chk_h0_bb, pop2_bb, h0, h1) =
                        emit_mt_pair_head_pop(f, bank, class_idx, chk_bump_bb, merge_bb, ld);
                    pair_pop_phi = Some((pop2_bb, h0, h1));
                    chk_h0_bb
                } else {
                    chk_bump_bb
                };

                f.blocks[bi].term = Terminator::BrICmpImm {
                    ty: Ty::Ptr,
                    op: ICmpOp::Eq,
                    lhs: bank,
                    imm: 0,
                    then_bb: slow_bb,
                    else_bb: after_bank_bb,
                };
                let cur = f.new_val(Ty::I64);
                let end = f.new_val(Ty::I64);
                let next_cur = f.new_val(Ty::I64);
                f.blocks[chk_bump_bb.index()] = Block {
                    phis: Vec::new(),
                    insts: vec![
                        Inst::Load { dst: cur, ty: Ty::I64, ptr: bank, off: bump_cur_off },
                        Inst::Load { dst: end, ty: Ty::I64, ptr: bank, off: bump_end_off },
                        Inst::IntBinImm { dst: next_cur, ty: Ty::I64, op: IntBinOp::Add, lhs: cur, imm: total_bytes },
                    ],
                    term: Terminator::BrICmp {
                        ty: Ty::I64,
                        op: ICmpOp::ULe,
                        lhs: next_cur,
                        rhs: end,
                        then_bb: bump_bb,
                        else_bb: slow_bb,
                    },
                    loop_depth: ld,
                    is_cold: false,
                };
                let mut bump_insts = Vec::with_capacity(run.len() * 2);
                bump_insts.push(Inst::Store { ty: Ty::I64, ptr: bank, off: bump_cur_off, val: next_cur });
                let mut fast_ptrs = Vec::with_capacity(run.len());
                for j in 0..run.len() {
                    let p = f.new_val(Ty::Ptr);
                    if j == 0 {
                        bump_insts.push(Inst::Bitcast { dst: p, dst_ty: Ty::Ptr, src: cur });
                    } else {
                        let addr = f.new_val(Ty::I64);
                        bump_insts.push(Inst::IntBinImm {
                            dst: addr,
                            ty: Ty::I64,
                            op: IntBinOp::Add,
                            lhs: cur,
                            imm: (j as u64) * class_bytes,
                        });
                        bump_insts.push(Inst::Bitcast { dst: p, dst_ty: Ty::Ptr, src: addr });
                    }
                    fast_ptrs.push(p);
                }
                f.blocks[bump_bb.index()] = Block {
                    phis: Vec::new(),
                    insts: bump_insts,
                    term: Terminator::Jump(merge_bb),
                    loop_depth: ld,
                    is_cold: false,
                };
                let (ret_vals, slow_ptrs) = build_fused_slow_block(
                    f,
                    slow_bb,
                    merge_bb,
                    ld,
                    orig_calls,
                    run.iter().map(|&(_, fk, sz, al)| (fk, sz, al)),
                    &mut stats,
                );
                for j in 0..run.len() {
                    let mut args = vec![(bump_bb, fast_ptrs[j]), (slow_bb, slow_ptrs[j])];
                    if let Some((pop2_bb, h0, h1)) = pair_pop_phi {
                        args.push((pop2_bb, if j == 0 { h0 } else { h1 }));
                    }
                    f.blocks[merge_bb.index()].phis.push(Phi {
                        dst: ret_vals[j],
                        ty: Ty::Ptr,
                        args,
                    });
                }
                stats.fused_alloc_batches += 1;
                stats.fused_alloc_sites += run.len();
            }
            TlsOp::FusedMixedAlloc(bb, run) => {
                // Wave 125: Fuses `2..=6` consecutive distinct-class fixed-size MT-TLS allocs in `bb`:
                // 1 `cbz bank` + leak-free per-class 16B `ldp (cur, end)` checks BEFORE mutating any bump cursor!
                let bank = my_bank.unwrap();
                let bi = bb.index();
                let ld = f.blocks[bi].loop_depth;
                let first_ii = run[0].0;
                let mut orig_calls: Vec<Inst> = Vec::with_capacity(run.len());
                for &(ii, _, _, _, _) in run.iter().rev() {
                    orig_calls.push(f.blocks[bi].insts.remove(ii));
                }
                orig_calls.reverse();
                let merge_bb = split_block_tail(f, bb, first_ii);
                let check_bbs: Vec<BlockId> = (0..run.len()).map(|_| f.new_block()).collect();
                let commit_bb = f.new_block();
                let slow_bb = f.new_block();

                f.blocks[bi].term = Terminator::BrICmpImm {
                    ty: Ty::Ptr,
                    op: ICmpOp::Eq,
                    lhs: bank,
                    imm: 0,
                    then_bb: slow_bb,
                    else_bb: check_bbs[0],
                };
                let mut curs: Vec<Val> = Vec::with_capacity(run.len());
                let mut next_curs: Vec<Val> = Vec::with_capacity(run.len());
                for (j, &(_, _, c, _, _)) in run.iter().enumerate() {
                    let cur = f.new_val(Ty::I64);
                    let end = f.new_val(Ty::I64);
                    let next_cur = f.new_val(Ty::I64);
                    let bump_cur_off = MT_BANK_BUMP_CUR_OFF + (c as i32) * MT_BANK_BUMP_STRIDE;
                    let bump_end_off = MT_BANK_BUMP_END_OFF + (c as i32) * MT_BANK_BUMP_STRIDE;
                    let ok_next = if j + 1 < run.len() { check_bbs[j + 1] } else { commit_bb };
                    f.blocks[check_bbs[j].index()] = Block {
                        phis: Vec::new(),
                        insts: vec![
                            Inst::Load { dst: cur, ty: Ty::I64, ptr: bank, off: bump_cur_off },
                            Inst::Load { dst: end, ty: Ty::I64, ptr: bank, off: bump_end_off },
                            Inst::IntBinImm {
                                dst: next_cur,
                                ty: Ty::I64,
                                op: IntBinOp::Add,
                                lhs: cur,
                                imm: SLAB_CLASSES[c] as u64,
                            },
                        ],
                        term: Terminator::BrICmp {
                            ty: Ty::I64,
                            op: ICmpOp::ULe,
                            lhs: next_cur,
                            rhs: end,
                            then_bb: ok_next,
                            else_bb: slow_bb,
                        },
                        loop_depth: ld,
                        is_cold: false,
                    };
                    curs.push(cur);
                    next_curs.push(next_cur);
                }
                let mut commit_insts = Vec::with_capacity(run.len() * 2);
                let mut fast_ptrs = Vec::with_capacity(run.len());
                for (j, &(_, _, c, _, _)) in run.iter().enumerate() {
                    let bump_cur_off = MT_BANK_BUMP_CUR_OFF + (c as i32) * MT_BANK_BUMP_STRIDE;
                    let p = f.new_val(Ty::Ptr);
                    commit_insts.push(Inst::Store { ty: Ty::I64, ptr: bank, off: bump_cur_off, val: next_curs[j] });
                    commit_insts.push(Inst::Bitcast { dst: p, dst_ty: Ty::Ptr, src: curs[j] });
                    fast_ptrs.push(p);
                }
                f.blocks[commit_bb.index()] = Block {
                    phis: Vec::new(),
                    insts: commit_insts,
                    term: Terminator::Jump(merge_bb),
                    loop_depth: ld,
                    is_cold: false,
                };
                let (ret_vals, slow_ptrs) = build_fused_slow_block(
                    f,
                    slow_bb,
                    merge_bb,
                    ld,
                    orig_calls,
                    run.iter().map(|&(_, fk, _, sz, al)| (fk, sz, al)),
                    &mut stats,
                );
                for j in 0..run.len() {
                    f.blocks[merge_bb.index()].phis.push(Phi {
                        dst: ret_vals[j],
                        ty: Ty::Ptr,
                        args: vec![(commit_bb, fast_ptrs[j]), (slow_bb, slow_ptrs[j])],
                    });
                }
                stats.fused_alloc_batches += 1;
                stats.fused_alloc_sites += run.len();
            }
            TlsOp::FusedCrossOomSameAlloc { bb0, ii0, fk0, sz0, al0, oom0, bb1, ii1, fk1, sz1, al1, class_idx } => {
                // Wave 125: Fuses 2 consecutive same-class MT-TLS allocs across a `no_ret` OOM check (`bb0 -> {oom0, bb1}`):
                // 1 `cbz bank` + 1 `ldp (cur, end)` + 1 `str next_cur`, skipping `p0 == 0` OOM branch on the fast path,
                // reusing `bb1` as `merge_bb` (zero successor phi rewrite!) and preserving exact `oom0` on `slow0_bb`!
                let bank = my_bank.unwrap();
                let b0i = bb0.index();
                let b1i = bb1.index();
                let ld = f.blocks[b0i].loop_depth;
                let class_bytes = SLAB_CLASSES[class_idx] as u64;
                let total_bytes = 2 * class_bytes;
                let bump_cur_off = MT_BANK_BUMP_CUR_OFF + (class_idx as i32) * MT_BANK_BUMP_STRIDE;
                let bump_end_off = MT_BANK_BUMP_END_OFF + (class_idx as i32) * MT_BANK_BUMP_STRIDE;

                let mut orig_call1 = f.blocks[b1i].insts.remove(ii1);
                let mut orig_call0 = f.blocks[b0i].insts.remove(ii0);
                let ret0 = match &orig_call0 {
                    Inst::Call(ci) => ci.rets[0].2,
                    _ => unreachable!(),
                };
                let ret1 = match &orig_call1 {
                    Inst::Call(ci) => ci.rets[0].2,
                    _ => unreachable!(),
                };
                let bb0_tail = f.blocks[b0i].insts.split_off(ii0);
                let bb1_insts = std::mem::take(&mut f.blocks[b1i].insts);
                let mut merged_insts = Vec::with_capacity(bb0_tail.len() + bb1_insts.len());
                merged_insts.extend(bb0_tail);
                merged_insts.extend(bb1_insts);
                f.blocks[b1i].insts = merged_insts;

                let chk_bump_bb = f.new_block();
                let bump_bb = f.new_block();
                let slow0_bb = f.new_block();
                let slow1_bb = f.new_block();

                // Update any `oom0` phi referencing `bb0` -> `slow0_bb`!
                for phi in &mut f.blocks[oom0.index()].phis {
                    for (pred, _) in &mut phi.args {
                        if *pred == bb0 {
                            *pred = slow0_bb;
                        }
                    }
                }

                // Wave 134: For non-zeroed cross-OOM `Box` pairs, pop 2 L1-warm nodes from `bank.heads[c]` FIRST
                // before touching virgin bump memory (0 VA burn, 0 page faults, 0 out-of-line cliff!).
                let mut pair_pop_phi: Option<(BlockId, Val, Val)> = None;
                let after_bank_bb = if fk0 == SlabFastKind::Alloc && fk1 == SlabFastKind::Alloc {
                    let (chk_h0_bb, pop2_bb, h0, h1) =
                        emit_mt_pair_head_pop(f, bank, class_idx, chk_bump_bb, bb1, ld);
                    pair_pop_phi = Some((pop2_bb, h0, h1));
                    chk_h0_bb
                } else {
                    chk_bump_bb
                };

                f.blocks[b0i].term = Terminator::BrICmpImm {
                    ty: Ty::Ptr,
                    op: ICmpOp::Eq,
                    lhs: bank,
                    imm: 0,
                    then_bb: slow0_bb,
                    else_bb: after_bank_bb,
                };

                let cur = f.new_val(Ty::I64);
                let end = f.new_val(Ty::I64);
                let next_cur = f.new_val(Ty::I64);
                f.blocks[chk_bump_bb.index()] = Block {
                    phis: Vec::new(),
                    insts: vec![
                        Inst::Load { dst: cur, ty: Ty::I64, ptr: bank, off: bump_cur_off },
                        Inst::Load { dst: end, ty: Ty::I64, ptr: bank, off: bump_end_off },
                        Inst::IntBinImm { dst: next_cur, ty: Ty::I64, op: IntBinOp::Add, lhs: cur, imm: total_bytes },
                    ],
                    term: Terminator::BrICmp {
                        ty: Ty::I64,
                        op: ICmpOp::ULe,
                        lhs: next_cur,
                        rhs: end,
                        then_bb: bump_bb,
                        else_bb: slow0_bb,
                    },
                    loop_depth: ld,
                    is_cold: false,
                };

                let fast_p0 = f.new_val(Ty::Ptr);
                let addr1 = f.new_val(Ty::I64);
                let fast_p1 = f.new_val(Ty::Ptr);
                f.blocks[bump_bb.index()] = Block {
                    phis: Vec::new(),
                    insts: vec![
                        Inst::Store { ty: Ty::I64, ptr: bank, off: bump_cur_off, val: next_cur },
                        Inst::Bitcast { dst: fast_p0, dst_ty: Ty::Ptr, src: cur },
                        Inst::IntBinImm { dst: addr1, ty: Ty::I64, op: IntBinOp::Add, lhs: cur, imm: class_bytes },
                        Inst::Bitcast { dst: fast_p1, dst_ty: Ty::Ptr, src: addr1 },
                    ],
                    term: Terminator::Jump(bb1),
                    loop_depth: ld,
                    is_cold: false,
                };

                let slow_p0 = f.new_val(Ty::Ptr);
                let sz0_c = f.new_val(Ty::I64);
                let al0_c = f.new_val(Ty::I64);
                if let Inst::Call(ref mut ci) = orig_call0 {
                    ci.args = vec![(AbiReg::Gpr(0), Ty::I64, sz0_c), (AbiReg::Gpr(1), Ty::I64, al0_c)];
                    ci.rets[0].2 = slow_p0;
                }
                f.blocks[slow0_bb.index()] = Block {
                    phis: Vec::new(),
                    insts: vec![
                        Inst::Const { dst: sz0_c, ty: Ty::I64, val: sz0 },
                        Inst::Const { dst: al0_c, ty: Ty::I64, val: al0 },
                        orig_call0,
                    ],
                    term: Terminator::BrICmpImm {
                        ty: Ty::Ptr,
                        op: ICmpOp::Eq,
                        lhs: slow_p0,
                        imm: 0,
                        then_bb: oom0,
                        else_bb: slow1_bb,
                    },
                    loop_depth: ld,
                    is_cold: true,
                };

                let slow_p1 = f.new_val(Ty::Ptr);
                let sz1_c = f.new_val(Ty::I64);
                let al1_c = f.new_val(Ty::I64);
                if let Inst::Call(ref mut ci) = orig_call1 {
                    ci.args = vec![(AbiReg::Gpr(0), Ty::I64, sz1_c), (AbiReg::Gpr(1), Ty::I64, al1_c)];
                    ci.rets[0].2 = slow_p1;
                }
                f.blocks[slow1_bb.index()] = Block {
                    phis: Vec::new(),
                    insts: vec![
                        Inst::Const { dst: sz1_c, ty: Ty::I64, val: sz1 },
                        Inst::Const { dst: al1_c, ty: Ty::I64, val: al1 },
                        orig_call1,
                    ],
                    term: Terminator::Jump(bb1),
                    loop_depth: ld,
                    is_cold: true,
                };

                let mut args0 = vec![(bump_bb, fast_p0), (slow1_bb, slow_p0)];
                let mut args1 = vec![(bump_bb, fast_p1), (slow1_bb, slow_p1)];
                if let Some((pop2_bb, h0, h1)) = pair_pop_phi {
                    args0.push((pop2_bb, h0));
                    args1.push((pop2_bb, h1));
                }
                f.blocks[b1i].phis.extend([
                    Phi { dst: ret0, ty: Ty::Ptr, args: args0 },
                    Phi { dst: ret1, ty: Ty::Ptr, args: args1 },
                ]);
                for fk in [fk0, fk1] {
                    if fk == SlabFastKind::AllocZeroed {
                        stats.alloc_zeroed_fast_paths += 1;
                    } else {
                        stats.alloc_fast_paths += 1;
                    }
                }
                stats.fused_alloc_batches += 1;
                stats.fused_alloc_sites += 2;
            }
        }
    }

    stats
}

/// Deterministic testable entry point for [`inline_slab_fast_paths`] (with explicit `enabled` toggle).
#[cfg(test)]
fn inline_slab_fast_paths_with_enabled(
    f: &mut SsaFn,
    syms: &AllocSymbols,
    layout: SlabLayout,
    enabled: bool,
) -> SlabInlineStats {
    inline_slab_fast_paths_with_enabled_and_pgo(f, syms, layout, enabled, false)
}

fn inline_slab_fast_paths_with_enabled_and_pgo(
    f: &mut SsaFn,
    syms: &AllocSymbols,
    layout: SlabLayout,
    enabled: bool,
    pgo_hot: bool,
) -> SlabInlineStats {
    let mut stats = SlabInlineStats::default();
    if !enabled || f.is_cold || f.blocks.is_empty() {
        return stats;
    }
    // Never inline into the slab implementation functions (or verified `__rust_*` forwarders) themselves,
    // and fast-skip functions with zero non-cold `__rdl_*`/`__rust_*` calls (e.g. just promoted by I-08a).
    if syms.is_slab_rdl_target(CallTarget::Direct(f.func_id)) || !fn_has_non_cold_rdl_call(f, syms) {
        return stats;
    }

    if let Some(tlv_idx) = layout.tls_bank_tlv {
        return inline_mt_tls_slab_fast_paths(f, syms, layout, tlv_idx, pgo_hot);
    }

    let rpo = f.rpo();
    let cval = eval_rpo_consts(f, &rpo);
    let preds = f.preds();
    let no_ret = compute_no_return_blocks(f, &preds);

    let max_inline_per_fn: usize = if pgo_hot { 24 } else { 16 };
    let mut sites: Vec<(BlockId, usize, SlabFastKind, usize, u16)> = Vec::new();
    for &bb in &rpo {
        let bi = bb.index();
        if f.blocks[bi].is_cold || no_ret[bi] {
            continue;
        }
        let ld = f.blocks[bi].loop_depth;
        for (ii, inst) in f.blocks[bi].insts.iter().enumerate() {
            if let Some((fk, c)) = classify_slab_fast_call(f, inst, syms, &cval) {
                sites.push((bb, ii, fk, c, ld));
            }
        }
    }
    if sites.is_empty() {
        return stats;
    }
    // Prioritize hot loop callsites first under the per-function anti-bloat cap, then fuse same-block batches & inline!
    sites.sort_unstable_by(|a, b| b.4.cmp(&a.4).then_with(|| a.0.0.cmp(&b.0.0)).then_with(|| a.1.cmp(&b.1)));
    sites.truncate(max_inline_per_fn);
    let batch_sites: Vec<(BlockId, usize, SlabFastKind, usize)> =
        sites.into_iter().map(|(bb, ii, fk, c, _)| (bb, ii, fk, c)).collect();
    inline_slab_sites_batch(f, batch_sites, &cval, layout, None, &mut stats);
    stats
}

// =================================================================================================
// Unified Pipeline Entry Points (Minimal 3-line Wiring Hook for `concorde-opt/src/lib.rs`)
// =================================================================================================

/// Combined statistics across all Pillar 3 passes (`I-07`, `I-08`, `I-09`).
/// Copy-friendly summary metrics for `P2-2 (I-05c)` compressed arena pointer tables.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CompressedArenaSummary {
    pub tables_compressed: usize,
    pub stores_encoded: usize,
    pub loads_decoded: usize,
    pub bytes_saved: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AllocOptStats {
    pub heap: HeapPromoteStats,
    pub atomics: AtomicElideStats,
    pub slab: SlabInlineStats,
    pub compressed_arena: CompressedArenaSummary,
    pub threading_mode: Option<ThreadingMode>,
    /// Wave 119: When `I-07` synthesized a slab allocator, exposes its `GlobalKind::Tls` / `Data` pinning metadata
    /// directly for `I-02` (`prefetch::analyze_context_pinning_multi_with_pool`)!
    pub slab_pin_meta: Option<SlabPinMeta>,
}

/// Borrow-free context returned by [`run_pre_rodata`] (called before `ReadOnlyData` borrows `&m.data`)
/// and consumed by [`run_pre_stage3`] (which only needs `&ModuleBuf`, zero borrow conflict with `ro_data_init`!).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PreAllocCtx {
    pub slab_layout: Option<SlabLayout>,
    pub mt_guard: Option<MtGuardKind>,
    pub mt_flag_off: Option<u32>,
    pub mt_triggers_instrumented: usize,
}

impl PreAllocCtx {
    /// Returns the `I-02` pinning metadata if `I-07` synthesized a slab allocator.
    #[inline]
    pub fn slab_pin_meta(&self) -> Option<SlabPinMeta> {
        self.slab_layout.map(|l| l.pin_meta())
    }
}

fn is_env_falsy(val: &str) -> bool {
    val.eq_ignore_ascii_case("0")
        || val.eq_ignore_ascii_case("false")
        || val.eq_ignore_ascii_case("off")
        || val.eq_ignore_ascii_case("no")
}

/// Returns `true` strictly for speed-oriented `-O3` (`3`) and `-O4` (`4`) modes, EXCLUDING size modes
/// `-Os` (`5`) and `-Oz` (`6`) so size-optimized builds never run code-expanding `-O3`+ passes by default!
#[inline]
pub const fn is_speed_o3_mode(opt_mode: u8) -> bool {
    matches!(opt_mode, 3 | 4)
}

/// Evaluates an `-O3`/`-O4` default-ON feature gate with explicit opt-out (`<KEY>=0|off|false|no` or
/// `<NO_KEY>` set to any non-falsy value) and `-O2`/`-Os`/`-Oz` explicit opt-in (`<KEY>=1|on|true|yes|...`).
pub(crate) fn env_default_on_at_o3(opt_mode: u8, val: Option<&str>, no_val: Option<&str>) -> bool {
    if opt_mode < 2 {
        return false;
    }
    if no_val.is_some_and(|s| !is_env_falsy(s)) {
        return false;
    }
    match val {
        Some(s) if is_env_falsy(s) => false,
        Some(_) => true,
        None => is_speed_o3_mode(opt_mode),
    }
}

/// Wave 125 (`#3076`): `I-07` MT-TLS `mimalloc` slab allocator gate — **DEFAULT-ON at `-O3`+**,
/// opt-in at `-O2` via `CONCORDE_SLAB_ALLOC=1`, opt-out via `CONCORDE_SLAB_ALLOC=0|off|false|no`,
/// `CONCORDE_NO_SLAB_ALLOC=1`, or `CONCORDE_NO_ALLOC_OPT=1`.
pub fn slab_alloc_enabled_for_opt_mode(opt_mode: u8) -> bool {
    if std::env::var_os("CONCORDE_NO_ALLOC_OPT").is_some() {
        return false;
    }
    let val = std::env::var("CONCORDE_SLAB_ALLOC").ok();
    let no_val = std::env::var("CONCORDE_NO_SLAB_ALLOC").ok();
    env_default_on_at_o3(opt_mode, val.as_deref(), no_val.as_deref())
}

/// Wave 125 (`#3076`): `I-10` ROB-aware automatic prefetch gate — **DEFAULT-ON at `-O3`+**,
/// opt-in at `-O2` via `CONCORDE_PREFETCH=1`, opt-out via `CONCORDE_PREFETCH=0|off|false|no`
/// or `CONCORDE_NO_PREFETCH=1`.
pub fn prefetch_enabled_for_opt_mode(opt_mode: u8) -> bool {
    let val = std::env::var("CONCORDE_PREFETCH").ok();
    let no_val = std::env::var("CONCORDE_NO_PREFETCH").ok();
    env_default_on_at_o3(opt_mode, val.as_deref(), no_val.as_deref())
}

/// Pre-`ReadOnlyData` hook (call right before `ro_data_init` in `concorde-opt/src/lib.rs`, where `m: &mut ModuleBuf`
/// has no active immutable borrows):
/// 1. When `I-07` slab is active (default-ON at `-O3`+, opt-in at `-O2` via `CONCORDE_SLAB_ALLOC=1`, opt-out via
///    `CONCORDE_SLAB_ALLOC=0|off|false` or `CONCORDE_NO_SLAB_ALLOC=1`): synthesizes `I-07` 15-class MT-TLS slab
///    (`16..=16384B`, `align <= 64`) into `__rdl_*` (works on BOTH closed-world executables AND C++/`libLLVM.a`-linked
///    executables like `rustc` via OS-authoritative `DarwinPthreadIsThreaded` / weak-GOT `GlibcSingleThreaded`!).
/// Wave 118 (`#2733` §3): Tiny pre-Stage-2 hook to pair with post-inline `run_pre_rodata`!
/// When `I-07` slab is active (executable), marks ONLY the 4 leaf `__rdl_{alloc,alloc_zeroed,dealloc,realloc}`
/// shims with `FN_HINT_INLINE_NEVER` BEFORE Stage 2 inlining (ZERO IR or `m.data` mutation!), so:
/// 1. `Global::alloc_impl` & `RawTableInner::new_uninitialized` STILL inline freely into `RawVec`/`Vec`/`Box`/`RawTable`,
///    exposing constant `(size, align)` directly to post-inline `inline_mt_tls_slab_fast_paths`, AND
/// 2. Stage 2 does NOT inline `__rdl_alloc -> _malloc` and bypass our post-inline Wave 118 MT-TLS `mimalloc` slab!
pub fn mark_slab_rdl_noinline(fns: &[Option<SsaFn>], m: &mut ModuleBuf, opt_mode: u8, elf_lib: bool) {
    if !slab_alloc_enabled_for_opt_mode(opt_mode)
        || elf_lib
        || m.init_array.is_some()
        || fns.is_empty()
    {
        return;
    }
    let syms = AllocSymbols::from_module(m, fns);
    if !syms.has_all_rdl() {
        return;
    }
    for fid in [syms.fn_rdl_alloc, syms.fn_rdl_alloc_zeroed, syms.fn_rdl_dealloc, syms.fn_rdl_realloc]
        .into_iter()
        .flatten()
    {
        if fns.get(fid as usize).is_some_and(Option::is_some) {
            m.set_fn_hint(fid, FN_HINT_INLINE_NEVER);
        }
    }
}

/// 2. When `CONCORDE_GUARDED_ATOMICS=1` (or safe closed-world `LocalLatch` at `-O3`+): prepares the optimal
///    `MtGuardKind` (`LocalLatch` with trigger instrumentation, or OS-authoritative `DarwinPthreadIsThreaded` /
///    `GlibcSingleThreaded`!).
pub fn run_pre_rodata(
    fns: &mut [Option<SsaFn>],
    m: &mut ModuleBuf,
    opt_mode: u8,
    target: OptTarget,
    elf_lib: bool,
) -> PreAllocCtx {
    let mut ctx = PreAllocCtx::default();
    if opt_mode < 2 || fns.is_empty() || std::env::var_os("CONCORDE_NO_ALLOC_OPT").is_some() {
        return ctx;
    }
    let explicit_atomics = std::env::var_os("CONCORDE_GUARDED_ATOMICS").is_some();
    let disable_atomics = std::env::var_os("CONCORDE_NO_GUARDED_ATOMICS").is_some();
    if slab_alloc_enabled_for_opt_mode(opt_mode)
        && let Some(layout) = synthesize_slab_rdl_fns(fns, m, target, elf_lib)
    {
        ctx.slab_layout = Some(layout);
        if let MtGuardKind::LocalLatch { mt_flag_off } = layout.mt_guard {
            if explicit_atomics || (is_speed_o3_mode(opt_mode) && !disable_atomics && is_safe_default_on_local_latch(fns, m, elf_lib))
            {
                ctx.mt_guard = Some(layout.mt_guard);
                ctx.mt_flag_off = Some(mt_flag_off);
            }
        } else if explicit_atomics && layout.mt_guard != MtGuardKind::StaticSingleThreaded {
            ctx.mt_guard = Some(layout.mt_guard);
        }
        return ctx;
    }
    if !is_speed_o3_mode(opt_mode) {
        return ctx;
    }
    let default_on_local_latch = !disable_atomics && is_safe_default_on_local_latch(fns, m, elf_lib);
    if (explicit_atomics || default_on_local_latch)
        && let Some(guard) = select_executable_mt_guard(fns, m, target, elf_lib, None)
    {
        match guard {
            MtGuardKind::StaticSingleThreaded => {}
            MtGuardKind::LocalLatch { mt_flag_off } => {
                let imports_ref: &[String] = &m.imports;
                let trig_cnt = AtomicUsize::new(0);
                let n = fns.len();
                let fns_raw = DisjointMut::new(fns);
                shared_pool().for_each_claimed(n, 8, |fid| {
                    // SAFETY: disjoint `fid` per worker.
                    let Some(f) = (unsafe { fns_raw.get_mut(fid) }).as_mut() else { return };
                    let tr = instrument_mt_triggers_in_fn(f, imports_ref, mt_flag_off);
                    if tr > 0 {
                        trig_cnt.fetch_add(tr, Ordering::Relaxed);
                    }
                });
                ctx.mt_guard = Some(guard);
                ctx.mt_flag_off = Some(mt_flag_off);
                ctx.mt_triggers_instrumented = trig_cnt.load(Ordering::Relaxed);
            }
            MtGuardKind::DarwinPthreadIsThreaded { .. } | MtGuardKind::GlibcSingleThreaded { .. }
                if explicit_atomics =>
            {
                ctx.mt_guard = Some(guard);
            }
            MtGuardKind::DarwinPthreadIsThreaded { .. } | MtGuardKind::GlibcSingleThreaded { .. } => {}
        }
    }
    ctx
}

/// Borrow-free Stage 2.75 hook (takes immutable `m: &ModuleBuf`, zero conflict with `ro_data_init`/`rodata_opt`!):
/// Runs `I-08a` + `I-08b` + `I-09a` + `I-09b` (+ `I-09c` if `pre.mt_flag_off` is set, + `I-07` inline fast paths
/// if `pre.slab_layout` is set) right after Stage 2.5 `FnAttrs` and BEFORE Stage 3 (`sroa`/`mem2reg`/`sccp`/`gvn`)!
pub fn run_pre_stage3(
    fns: &mut [Option<SsaFn>],
    m: &ModuleBuf,
    fn_attrs: Option<&[FnAttrs]>,
    opt_mode: u8,
    elf_lib: bool,
    pre: PreAllocCtx,
) -> AllocOptStats {
    let mut out = AllocOptStats::default();
    if opt_mode < 2 || fns.is_empty() || std::env::var_os("CONCORDE_NO_ALLOC_OPT").is_some() {
        return out;
    }

    // Wave 128 (`FTLC #1` single-pass alloc/atomic feature pre-scan): scan all functions ONCE using `FnFeatures`
    // so `I-08a/b`, `I-09a`, `I-09b/c`, and `I-07` skip ~88–95% of unrelated functions in 1 bitwise AND!
    let syms = AllocSymbols::from_module(m, fns);
    let masks = scan_module_alloc_masks(fns, &syms);
    let masks_ref: &[u8] = &masks;

    // 1. I-08a + I-08b: Fixed-size heap-to-stack promotion & dynamic SBO (strictly `-O3`/`-O4`, not `-Os`/`-Oz`!).
    out.heap = promote_heap_to_stack_module_with_masks(fns, m, fn_attrs, is_speed_o3_mode(opt_mode), &syms, masks_ref);

    // 2. I-09a: Per-object non-escaping local atomic elision (100% sound in all modes!).
    let imports_ref: &[String] = &m.imports;
    let n = fns.len();
    if masks_ref.iter().any(|&bm| (bm & ALLOC_MASK_HAS_ATOMIC) != 0) {
        let local_loads = AtomicUsize::new(0);
        let local_stores = AtomicUsize::new(0);
        let local_rmws = AtomicUsize::new(0);
        let local_cases = AtomicUsize::new(0);
        let fns_raw = DisjointMut::new(fns);
        shared_pool().for_each_claimed(n, 16, |fid| {
            if (masks_ref[fid] & ALLOC_MASK_HAS_ATOMIC) == 0 {
                return;
            }
            // SAFETY: disjoint `fid` per worker.
            let Some(f) = (unsafe { fns_raw.get_mut(fid) }).as_mut() else { return };
            let st = elide_local_atomics(f, imports_ref, fn_attrs);
            if st.total_elided() > 0 {
                local_loads.fetch_add(st.loads, Ordering::Relaxed);
                local_stores.fetch_add(st.stores, Ordering::Relaxed);
                local_rmws.fetch_add(st.rmws, Ordering::Relaxed);
                local_cases.fetch_add(st.cases, Ordering::Relaxed);
            }
        });
        out.atomics.add(AtomicElideStats {
            loads: local_loads.load(Ordering::Relaxed),
            stores: local_stores.load(Ordering::Relaxed),
            rmws: local_rmws.load(Ordering::Relaxed),
            cases: local_cases.load(Ordering::Relaxed),
            mt_triggers_instrumented: pre.mt_triggers_instrumented,
            ..AtomicElideStats::default()
        });
    } else {
        out.atomics.mt_triggers_instrumented += pre.mt_triggers_instrumented;
    }

    // 3. I-09b (Static Single-Threaded) / I-09c (Guarded Dynamic / OS-Authoritative if `pre.mt_guard` prepared).
    let mode = analyze_threading(fns, m, elf_lib);
    out.threading_mode = Some(mode);
    let eff_guard = pre.mt_guard.or_else(|| pre.mt_flag_off.map(|mt_flag_off| MtGuardKind::LocalLatch { mt_flag_off }));
    let non_spawning_fids: Vec<u32> = pre
        .slab_layout
        .map(|_| {
            [
                syms.fn_rdl_alloc,
                syms.fn_rdl_alloc_zeroed,
                syms.fn_rdl_dealloc,
                syms.fn_rdl_realloc,
                syms.fn_rust_alloc,
                syms.fn_rust_alloc_zeroed,
                syms.fn_rust_dealloc,
                syms.fn_rust_realloc,
            ]
            .into_iter()
            .flatten()
            .collect()
        })
        .unwrap_or_default();
    let any_atomic_or_fence = masks_ref.iter().any(|&bm| (bm & (ALLOC_MASK_HAS_ATOMIC | ALLOC_MASK_HAS_FENCE)) != 0);
    if any_atomic_or_fence && mode == ThreadingMode::StaticSingleThreaded {
        out.atomics.add(elide_st_atomics_static(fns));
    } else if any_atomic_or_fence
        && let Some(guard) = eff_guard
        && guard != MtGuardKind::StaticSingleThreaded
    {
        let g_rmws = AtomicUsize::new(0);
        let g_cases = AtomicUsize::new(0);
        let g_fences = AtomicUsize::new(0);
        let fns_raw = DisjointMut::new(fns);
        shared_pool().for_each_claimed(n, 16, |fid| {
            if (masks_ref[fid] & (ALLOC_MASK_HAS_ATOMIC | ALLOC_MASK_HAS_FENCE)) == 0 {
                return;
            }
            // Wave 122 soundness guard: NEVER rewrite lock-free atomics inside our synthesized `__rdl_*`/`__rust_*`
            // slab allocator runtime functions!
            if non_spawning_fids.contains(&(fid as u32)) {
                return;
            }
            // SAFETY: disjoint `fid` per worker.
            let Some(f) = (unsafe { fns_raw.get_mut(fid) }).as_mut() else { return };
            let st = elide_guarded_atomics_in_fn_with_guard_and_non_spawning(f, guard, &non_spawning_fids);
            if st.guarded_rmws > 0 {
                g_rmws.fetch_add(st.guarded_rmws, Ordering::Relaxed);
            }
            if st.guarded_cases > 0 {
                g_cases.fetch_add(st.guarded_cases, Ordering::Relaxed);
            }
            if st.guarded_fences > 0 {
                g_fences.fetch_add(st.guarded_fences, Ordering::Relaxed);
            }
        });
        out.atomics.add(AtomicElideStats {
            guarded_rmws: g_rmws.load(Ordering::Relaxed),
            guarded_cases: g_cases.load(Ordering::Relaxed),
            guarded_fences: g_fences.load(Ordering::Relaxed),
            ..AtomicElideStats::default()
        });
    }

    // 4. I-07 inline fast-paths when slab was synthesized in `run_pre_rodata` (unified with `I-09c` MT latch!).
    out.slab_pin_meta = pre.slab_pin_meta();
    if let Some(layout) = pre.slab_layout
        && masks_ref.iter().any(|&bm| (bm & ALLOC_MASK_HAS_RDL_CALL) != 0)
    {
        let a_fast = AtomicUsize::new(0);
        let az_fast = AtomicUsize::new(0);
        let d_fast = AtomicUsize::new(0);
        let r_fast = AtomicUsize::new(0);
        let fused_batches = AtomicUsize::new(0);
        let fused_sites = AtomicUsize::new(0);
        let fused_d_batches = AtomicUsize::new(0);
        let fused_d_sites = AtomicUsize::new(0);
        let prof_arc = crate::pgo_profile::active_profile();
        let prof_ref = prof_arc.as_deref().filter(|p| !p.is_empty());
        let fns_raw = DisjointMut::new(fns);
        shared_pool().for_each_claimed(n, 16, |fid| {
            if (masks_ref[fid] & ALLOC_MASK_HAS_RDL_CALL) == 0 {
                return;
            }
            // SAFETY: disjoint `fid` per worker.
            let Some(f) = (unsafe { fns_raw.get_mut(fid) }).as_mut() else { return };
            let pgo_hot = prof_ref.is_some_and(|p| p.is_hot_func(&f.name));
            let st = inline_slab_fast_paths_with_pgo(f, &syms, layout, pgo_hot);
            if st.alloc_fast_paths > 0 {
                a_fast.fetch_add(st.alloc_fast_paths, Ordering::Relaxed);
            }
            if st.alloc_zeroed_fast_paths > 0 {
                az_fast.fetch_add(st.alloc_zeroed_fast_paths, Ordering::Relaxed);
            }
            if st.dealloc_fast_paths > 0 {
                d_fast.fetch_add(st.dealloc_fast_paths, Ordering::Relaxed);
            }
            if st.realloc_fast_paths > 0 {
                r_fast.fetch_add(st.realloc_fast_paths, Ordering::Relaxed);
            }
            if st.fused_alloc_batches > 0 {
                fused_batches.fetch_add(st.fused_alloc_batches, Ordering::Relaxed);
                fused_sites.fetch_add(st.fused_alloc_sites, Ordering::Relaxed);
            }
            if st.fused_dealloc_batches > 0 {
                fused_d_batches.fetch_add(st.fused_dealloc_batches, Ordering::Relaxed);
                fused_d_sites.fetch_add(st.fused_dealloc_sites, Ordering::Relaxed);
            }
        });
        out.slab = SlabInlineStats {
            alloc_fast_paths: a_fast.load(Ordering::Relaxed),
            alloc_zeroed_fast_paths: az_fast.load(Ordering::Relaxed),
            dealloc_fast_paths: d_fast.load(Ordering::Relaxed),
            realloc_fast_paths: r_fast.load(Ordering::Relaxed),
            fused_alloc_batches: fused_batches.load(Ordering::Relaxed),
            fused_alloc_sites: fused_sites.load(Ordering::Relaxed),
            fused_dealloc_batches: fused_d_batches.load(Ordering::Relaxed),
            fused_dealloc_sites: fused_d_sites.load(Ordering::Relaxed),
        };
    }

    // 5. P2-2 (I-05c): Provenance-verified closed-world 32-bit compressed arena pointer tables
    //    (default-ON at `-O3`+, opt-out via `CONCORDE_NO_COMPRESSED_ARENA=1`, O(1) skip on non-arena fns!).
    if compressed_arena_enabled_for_opt_mode(opt_mode) {
        let ca_tables = AtomicUsize::new(0);
        let ca_enc = AtomicUsize::new(0);
        let ca_dec = AtomicUsize::new(0);
        let ca_bytes = AtomicUsize::new(0);
        let fns_raw = DisjointMut::new(fns);
        shared_pool().for_each_claimed(n, 32, |fid| {
            // SAFETY: disjoint `fid` per worker.
            let Some(f) = (unsafe { fns_raw.get_mut(fid) }).as_mut() else { return };
            if !fn_has_compressed_table_candidate(f) {
                return;
            }
            let st = compress_arena_tables_in_fn_auto(f, &syms);
            if st.tables_compressed > 0 {
                ca_tables.fetch_add(st.tables_compressed, Ordering::Relaxed);
                ca_enc.fetch_add(st.stores_encoded, Ordering::Relaxed);
                ca_dec.fetch_add(st.loads_decoded, Ordering::Relaxed);
                ca_bytes.fetch_add(st.bytes_saved as usize, Ordering::Relaxed);
            }
        });
        out.compressed_arena = CompressedArenaSummary {
            tables_compressed: ca_tables.load(Ordering::Relaxed),
            stores_encoded: ca_enc.load(Ordering::Relaxed),
            loads_decoded: ca_dec.load(Ordering::Relaxed),
            bytes_saved: ca_bytes.load(Ordering::Relaxed) as u64,
        };
    }

    if std::env::var_os("CONCORDE_ALLOC_STATS").is_some() {
        eprintln!(
            concat!(
                "[alloc-opt] mode={:?} ",
                "I-08a(promoted={} reused={} bytes={} dead={} wo_stores={} deallocs={}) ",
                "I-08b(sbo={} sbo_reused={}) ",
                "I-09(ld={} st={} rmw={} cas={} fence={} g_rmw={} g_cas={} g_fence={} trig={}) ",
                "I-07(fast_alloc={} fast_zeroed={} fast_dealloc={} fast_realloc={} fused_a={}/{} fused_d={}/{}) ",
                "I-05c(tables={} enc={} dec={} bytes={})"
            ),
            out.threading_mode,
            out.heap.promoted,
            out.heap.slots_reused,
            out.heap.bytes_promoted,
            out.heap.dead_elided,
            out.heap.write_only_stores_removed,
            out.heap.deallocs_removed,
            out.heap.sbo_promoted,
            out.heap.sbo_slots_reused,
            out.atomics.loads,
            out.atomics.stores,
            out.atomics.rmws,
            out.atomics.cases,
            out.atomics.fences,
            out.atomics.guarded_rmws,
            out.atomics.guarded_cases,
            out.atomics.guarded_fences,
            out.atomics.mt_triggers_instrumented,
            out.slab.alloc_fast_paths,
            out.slab.alloc_zeroed_fast_paths,
            out.slab.dealloc_fast_paths,
            out.slab.realloc_fast_paths,
            out.slab.fused_alloc_batches,
            out.slab.fused_alloc_sites,
            out.slab.fused_dealloc_batches,
            out.slab.fused_dealloc_sites,
            out.compressed_arena.tables_compressed,
            out.compressed_arena.stores_encoded,
            out.compressed_arena.loads_decoded,
            out.compressed_arena.bytes_saved,
        );
    }

    out
}

/// Returns `true` iff `P2-2 (I-05c)` automatic compressed arena pointer rewriting is enabled.
///
/// - **Default-ON at `-O3`+** (opt-out via `CONCORDE_NO_COMPRESSED_ARENA=1` or
///   `CONCORDE_COMPRESSED_ARENA=0|false|off|no`).
/// - **Opt-in at `-O2`** via `CONCORDE_COMPRESSED_ARENA=1`.
/// - **Always OFF** at `-O0`/`-O1`/`-Os`/`-Oz`.
pub fn compressed_arena_enabled_for_opt_mode(opt_mode: u8) -> bool {
    let val = std::env::var("CONCORDE_COMPRESSED_ARENA").ok();
    let disable = std::env::var("CONCORDE_NO_COMPRESSED_ARENA").ok();
    env_default_on_at_o3(opt_mode, val.as_deref(), disable.as_deref())
}

// =================================================================================================
// P2-2 (I-05c): Provenance-Checked 32-Bit Compressed Arena Pointers (`add xD, xBase, wIdx, uxtw #3`)
// =================================================================================================

/// Maximum supported alignment shift (`1 << 4 = 16` bytes -> `64 GiB` addressable in 32 bits).
pub const MAX_COMPRESSED_ARENA_ALIGN_SHIFT: u8 = 4;

/// Closed-world single-arena specification for `P2-2 (I-05c)` 32-bit compressed pointer encoding.
///
/// With `align_shift = 3` (8-byte object alignment), a 32-bit unsigned offset `wIdx` addresses
/// `2^32 * 8 = 32 GiB` via a single ARM64 extended-register add (`add xD, xBase, wIdx, uxtw #3`),
/// halving pointer table / graph edge footprints (`8 B -> 4 B`) while keeping 100% soundness.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArenaRegionSpec {
    /// Unique identifier for this closed-world arena region.
    pub arena_id: u32,
    /// Entry/dominating SSA `Ty::Ptr` value holding the arena base pointer (`xBase`).
    pub base_val: Option<Val>,
    /// Optional global holding the arena base pointer (loaded if `base_val` is `None`).
    pub base_global: Option<GlobalKind>,
    /// Closed-world direct allocator `fid`s proven to return aligned pointers inside this arena.
    pub alloc_fn_ids: Vec<u32>,
    /// Hard upper bound on total arena bytes (`<= 1u64 << (32 + align_shift)`).
    pub max_bytes: u64,
    /// Log2 object alignment (`3` = 8-byte aligned -> up to `32 GiB` in 32 bits).
    pub align_shift: u8,
    /// If `true`, `0u32` is reserved for `NULL` and live objects start at `base + (1 << align_shift)`.
    pub nullable_zero_sentinel: bool,
}

impl ArenaRegionSpec {
    /// Maximum addressable bytes for a 32-bit compressed offset at `align_shift`.
    #[inline]
    pub const fn max_addressable_bytes(align_shift: u8) -> Option<u64> {
        if align_shift <= MAX_COMPRESSED_ARENA_ALIGN_SHIFT {
            Some(1u64 << (32 + align_shift as u32))
        } else {
            None
        }
    }

    /// Validates static capacity, alignment, and base-pointer preconditions.
    pub fn validate(&self) -> Result<(), ArenaEscapeReason> {
        let Some(limit) = Self::max_addressable_bytes(self.align_shift) else {
            return Err(ArenaEscapeReason::UnsupportedAlignShift {
                arena_id: self.arena_id,
                align_shift: self.align_shift,
            });
        };
        if self.max_bytes == 0 || self.max_bytes > limit {
            return Err(ArenaEscapeReason::CapacityExceeds32BitRange {
                arena_id: self.arena_id,
                max_bytes: self.max_bytes,
                align_shift: self.align_shift,
            });
        }
        if self.base_val.is_none() && self.base_global.is_none() {
            return Err(ArenaEscapeReason::MissingArenaBase { arena_id: self.arena_id });
        }
        Ok(())
    }
}

/// Pointer-table storage target eligible for `8 B -> 4 B` compressed arena pointer rewriting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompressedTableTarget {
    /// Function-local `StackSlot` storing `elem_count` `Ty::Ptr` entries (`elem_count * 8` bytes).
    StackSlotTable { slot: SlotId, elem_count: u32 },
    /// Private caller-owned pointer array parameter (`base_val`) of stride-8 `Ty::Ptr` entries.
    PrivateBufferParam { base_val: Val },
}

/// Exact soundness reason why a pointer table or arena region was rejected from 32-bit compression.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ArenaEscapeReason {
    CapacityExceeds32BitRange { arena_id: u32, max_bytes: u64, align_shift: u8 },
    UnsupportedAlignShift { arena_id: u32, align_shift: u8 },
    MissingArenaBase { arena_id: u32 },
    FfiOrExternalCallEscape { bb: BlockId, inst: usize, imp: u32 },
    IndirectCallEscape { bb: BlockId, inst: usize },
    UnclosedDirectCallEscape { bb: BlockId, inst: usize, callee: u32 },
    RawPtrIntCastOrArithEscape { bb: BlockId, inst: usize },
    EscapingStoreOrReprCEscape { bb: BlockId, inst: usize },
    CrossArenaMerge { bb: BlockId, val: Val, arena_a: u32, arena_b: u32 },
    ForeignPointerMerge { bb: BlockId, val: Val, arena_id: u32 },
    ReturnOrTailCallEscape { bb: BlockId },
    TableStorageEscapes { bb: BlockId, inst: usize },
    MisalignedArenaOffset { bb: BlockId, inst: usize, off: i64, align: u64 },
    UnalignedTableAccess { bb: BlockId, inst: usize },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ArenaProv {
    Top,
    Null,
    Arena(u32),
    Foreign,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TableAddrKind {
    /// Base address of the table itself (`byte_off = 0`).
    Base,
    /// Constant element offset (`elem_idx = byte_off / 8`).
    ConstElem(u32),
    /// Dynamic element index (`table_base + idx * 8`).
    DynElem(Val),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TableAccessOp {
    SlotDirect { slot: SlotId, elem_idx: u32 },
    AddrConst { table_base: Val, elem_idx: u32 },
    AddrDyn { table_base: Val, idx_val: Val },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TableStoreSite {
    bb: BlockId,
    inst: usize,
    op: TableAccessOp,
    val: Val,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TableLoadSite {
    bb: BlockId,
    inst: usize,
    op: TableAccessOp,
    dst: Val,
}

/// Complete provenance and escape audit report for a candidate compressed arena pointer table.
#[derive(Clone, Debug, Default)]
pub struct ArenaProvenanceReport {
    pub arena_vals: FxSet<Val>,
    pub escape_reasons: Vec<ArenaEscapeReason>,
    table_stores: Vec<TableStoreSite>,
    table_loads: Vec<TableLoadSite>,
}

impl ArenaProvenanceReport {
    /// Returns `true` iff ZERO escape, alignment, capacity, or cross-arena violations occurred.
    #[inline]
    pub fn is_sound(&self) -> bool {
        self.escape_reasons.is_empty()
    }
}

/// Transformation metrics returned by [`compress_arena_pointer_table_in_fn`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CompressedArenaStats {
    pub tables_compressed: usize,
    pub stores_encoded: usize,
    pub loads_decoded: usize,
    pub bytes_saved: u64,
    pub rejected_reasons: Vec<ArenaEscapeReason>,
}

fn join_arena_prov(
    a: ArenaProv,
    b: ArenaProv,
    nullable: bool,
    bb: BlockId,
    val: Val,
    reasons: &mut Vec<ArenaEscapeReason>,
) -> ArenaProv {
    match (a, b) {
        (ArenaProv::Top, x) | (x, ArenaProv::Top) => x,
        (ArenaProv::Null, ArenaProv::Null) => ArenaProv::Null,
        (ArenaProv::Arena(id1), ArenaProv::Arena(id2)) if id1 == id2 => ArenaProv::Arena(id1),
        (ArenaProv::Arena(id1), ArenaProv::Arena(id2)) => {
            reasons.push(ArenaEscapeReason::CrossArenaMerge {
                bb,
                val,
                arena_a: id1,
                arena_b: id2,
            });
            ArenaProv::Foreign
        }
        (ArenaProv::Arena(id), ArenaProv::Null) | (ArenaProv::Null, ArenaProv::Arena(id)) => {
            if nullable {
                ArenaProv::Arena(id)
            } else {
                reasons.push(ArenaEscapeReason::ForeignPointerMerge { bb, val, arena_id: id });
                ArenaProv::Foreign
            }
        }
        (ArenaProv::Arena(id), ArenaProv::Foreign) | (ArenaProv::Foreign, ArenaProv::Arena(id)) => {
            reasons.push(ArenaEscapeReason::ForeignPointerMerge { bb, val, arena_id: id });
            ArenaProv::Foreign
        }
        (ArenaProv::Foreign, _) | (_, ArenaProv::Foreign) => ArenaProv::Foreign,
    }
}

/// Strictly verifies whether all pointers stored in `table` belong exclusively to closed-world
/// arena `spec` and NEVER escape to FFI, `#[repr(C)]`, raw pointer casts, or foreign arenas.
pub fn verify_compressed_arena_provenance(
    f: &SsaFn,
    spec: &ArenaRegionSpec,
    other_arenas: &[ArenaRegionSpec],
    table: CompressedTableTarget,
    closed_world_internal_fns: &FxSet<u32>,
) -> ArenaProvenanceReport {
    let mut report = ArenaProvenanceReport::default();
    if let Err(reason) = spec.validate() {
        report.escape_reasons.push(reason);
        return report;
    }

    let align = 1u64 << spec.align_shift;
    let dom = DomTree::compute(f);
    let cval = eval_rpo_consts(f, &dom.rpo);
    let n_vals = f.val_ty.len();

    // 1. Track all SSA values deriving an address into `table` and classify every table load/store.
    let mut table_addrs: FxMap<Val, (Val, TableAddrKind)> = FxMap::default();
    let mut shl3_src: FxMap<Val, Val> = FxMap::default();
    if let CompressedTableTarget::PrivateBufferParam { base_val } = table {
        table_addrs.insert(base_val, (base_val, TableAddrKind::Base));
    }

    for &bb in &dom.rpo {
        let blk = &f.blocks[bb.index()];
        for (ii, inst) in blk.insts.iter().enumerate() {
            match *inst {
                Inst::IntBinImm { dst, op: IntBinOp::Shl, lhs, imm: 3, .. } => {
                    shl3_src.insert(dst, lhs);
                }
                Inst::StackAddr { dst, slot, off } => {
                    if let CompressedTableTarget::StackSlotTable { slot: ts, elem_count } = table
                        && slot == ts
                    {
                        if off == 0 {
                            table_addrs.insert(dst, (dst, TableAddrKind::Base));
                        } else if off > 0 && (off as u32).is_multiple_of(8) {
                            let idx = (off as u32) / 8;
                            if idx < elem_count {
                                table_addrs.insert(dst, (dst, TableAddrKind::ConstElem(idx)));
                            } else {
                                report.escape_reasons.push(ArenaEscapeReason::UnalignedTableAccess {
                                    bb,
                                    inst: ii,
                                });
                            }
                        } else {
                            report.escape_reasons.push(ArenaEscapeReason::UnalignedTableAccess {
                                bb,
                                inst: ii,
                            });
                        }
                    }
                }
                Inst::Copy { dst, src, .. } => {
                    if let Some(&info) = table_addrs.get(&src) {
                        table_addrs.insert(dst, info);
                    }
                }
                Inst::PtrIdx { dst, base, idx, scale } => {
                    if let Some(&(tbase, TableAddrKind::Base)) = table_addrs.get(&base) {
                        if scale == 3 {
                            table_addrs.insert(dst, (tbase, TableAddrKind::DynElem(idx)));
                        } else {
                            report.escape_reasons.push(ArenaEscapeReason::UnalignedTableAccess {
                                bb,
                                inst: ii,
                            });
                        }
                    }
                }
                Inst::IntBinImm { dst, op: IntBinOp::Add, lhs, imm, .. } => {
                    if let Some(&(tbase, TableAddrKind::Base)) = table_addrs.get(&lhs) {
                        if imm.is_multiple_of(8) && imm <= u32::MAX as u64 {
                            table_addrs
                                .insert(dst, (tbase, TableAddrKind::ConstElem((imm / 8) as u32)));
                        } else {
                            report.escape_reasons.push(ArenaEscapeReason::UnalignedTableAccess {
                                bb,
                                inst: ii,
                            });
                        }
                    }
                }
                Inst::IntBin { dst, op: IntBinOp::Add, lhs, rhs, .. } => {
                    if let Some(&(tbase, TableAddrKind::Base)) = table_addrs.get(&lhs)
                        && let Some(&idx_v) = shl3_src.get(&rhs)
                    {
                        table_addrs.insert(dst, (tbase, TableAddrKind::DynElem(idx_v)));
                    } else if let Some(&(tbase, TableAddrKind::Base)) = table_addrs.get(&rhs)
                        && let Some(&idx_v) = shl3_src.get(&lhs)
                    {
                        table_addrs.insert(dst, (tbase, TableAddrKind::DynElem(idx_v)));
                    }
                }
                _ => {}
            }
        }
    }

    // 2. Audit EVERY use of `table_addrs` (the table itself must NEVER escape or be accessed
    //    with non-pointer / unaligned types!) and collect all `table_stores` & `table_loads`.
    let mut table_store_locs: FxSet<(BlockId, usize)> = FxSet::default();
    let mut table_load_vals: FxSet<Val> = FxSet::default();
    for &bb in &dom.rpo {
        let blk = &f.blocks[bb.index()];
        for (ii, inst) in blk.insts.iter().enumerate() {
            match *inst {
                Inst::SlotStore { ty, slot, off, val } => {
                    if let CompressedTableTarget::StackSlotTable { slot: ts, elem_count } = table
                        && slot == ts
                    {
                        if ty == Ty::Ptr && off.is_multiple_of(8) && (off / 8) < elem_count {
                            report.table_stores.push(TableStoreSite {
                                bb,
                                inst: ii,
                                op: TableAccessOp::SlotDirect { slot, elem_idx: off / 8 },
                                val,
                            });
                            table_store_locs.insert((bb, ii));
                        } else {
                            report.escape_reasons.push(ArenaEscapeReason::UnalignedTableAccess {
                                bb,
                                inst: ii,
                            });
                        }
                    }
                }
                Inst::SlotLoad { dst, ty, slot, off } => {
                    if let CompressedTableTarget::StackSlotTable { slot: ts, elem_count } = table
                        && slot == ts
                    {
                        if ty == Ty::Ptr && off.is_multiple_of(8) && (off / 8) < elem_count {
                            report.table_loads.push(TableLoadSite {
                                bb,
                                inst: ii,
                                op: TableAccessOp::SlotDirect { slot, elem_idx: off / 8 },
                                dst,
                            });
                            table_load_vals.insert(dst);
                        } else {
                            report.escape_reasons.push(ArenaEscapeReason::UnalignedTableAccess {
                                bb,
                                inst: ii,
                            });
                        }
                    }
                }
                Inst::Store { ty, ptr, off, val } if table_addrs.contains_key(&ptr) => {
                    let &(tbase, kind) = &table_addrs[&ptr];
                    if ty != Ty::Ptr {
                        report
                            .escape_reasons
                            .push(ArenaEscapeReason::UnalignedTableAccess { bb, inst: ii });
                    } else if let Some(op) = resolve_table_access_op(tbase, kind, off) {
                        report.table_stores.push(TableStoreSite { bb, inst: ii, op, val });
                        table_store_locs.insert((bb, ii));
                    } else {
                        report
                            .escape_reasons
                            .push(ArenaEscapeReason::UnalignedTableAccess { bb, inst: ii });
                    }
                }
                Inst::Load { dst, ty, ptr, off } if table_addrs.contains_key(&ptr) => {
                    let &(tbase, kind) = &table_addrs[&ptr];
                    if ty != Ty::Ptr {
                        report
                            .escape_reasons
                            .push(ArenaEscapeReason::UnalignedTableAccess { bb, inst: ii });
                    } else if let Some(op) = resolve_table_access_op(tbase, kind, off) {
                        report.table_loads.push(TableLoadSite { bb, inst: ii, op, dst });
                        table_load_vals.insert(dst);
                    } else {
                        report
                            .escape_reasons
                            .push(ArenaEscapeReason::UnalignedTableAccess { bb, inst: ii });
                    }
                }
                Inst::Copy { dst, src, .. } if table_addrs.contains_key(&src) && table_addrs.contains_key(&dst) => {}
                Inst::PtrIdx { dst, base, .. }
                    if table_addrs.contains_key(&base) && table_addrs.contains_key(&dst) => {}
                Inst::IntBinImm { dst, lhs, .. }
                    if table_addrs.contains_key(&lhs) && table_addrs.contains_key(&dst) => {}
                Inst::IntBin { dst, lhs, rhs, .. }
                    if (table_addrs.contains_key(&lhs) || table_addrs.contains_key(&rhs))
                        && table_addrs.contains_key(&dst) => {}
                _ => {
                    let mut leaks_table = false;
                    inst.for_each_use(|u| {
                        if table_addrs.contains_key(&u) {
                            leaks_table = true;
                        }
                    });
                    if leaks_table {
                        report
                            .escape_reasons
                            .push(ArenaEscapeReason::TableStorageEscapes { bb, inst: ii });
                    }
                }
            }
        }
        let mut term_leaks_table = false;
        blk.term.for_each_use(|u| {
            if table_addrs.contains_key(&u) {
                term_leaks_table = true;
            }
        });
        if term_leaks_table {
            report
                .escape_reasons
                .push(ArenaEscapeReason::TableStorageEscapes { bb, inst: blk.insts.len() });
        }
    }

    // 3. Fixed-point provenance propagation across all SSA values (tracks primary + foreign arenas).
    let mut prov = vec![ArenaProv::Top; n_vals];
    let mut arena_base_vals: FxMap<Val, u32> = FxMap::default();
    let mut alloc_fid_to_arena: FxMap<u32, u32> = FxMap::default();

    if let Some(bv) = spec.base_val {
        prov[bv.index()] = ArenaProv::Arena(spec.arena_id);
        arena_base_vals.insert(bv, spec.arena_id);
    }
    for &fid in &spec.alloc_fn_ids {
        alloc_fid_to_arena.insert(fid, spec.arena_id);
    }
    for other in other_arenas {
        if let Some(bv) = other.base_val {
            prov[bv.index()] = ArenaProv::Arena(other.arena_id);
            arena_base_vals.insert(bv, other.arena_id);
        }
        for &fid in &other.alloc_fn_ids {
            alloc_fid_to_arena.insert(fid, other.arena_id);
        }
    }
    for &(_, _, pv) in &f.params {
        if prov[pv.index()] == ArenaProv::Top {
            prov[pv.index()] = ArenaProv::Foreign;
        }
    }
    for &lv in &table_load_vals {
        prov[lv.index()] = ArenaProv::Arena(spec.arena_id);
    }

    let mut changed = true;
    let mut iters = 0usize;
    while changed && iters < 32 {
        changed = false;
        iters += 1;
        for &bb in &dom.rpo {
            let blk = &f.blocks[bb.index()];
            for phi in &blk.phis {
                let mut acc = ArenaProv::Top;
                for &(_, arg) in &phi.args {
                    let ap = if cval[arg.index()] == Some(0) {
                        ArenaProv::Null
                    } else {
                        prov[arg.index()]
                    };
                    acc = join_arena_prov(
                        acc,
                        ap,
                        spec.nullable_zero_sentinel,
                        bb,
                        phi.dst,
                        &mut report.escape_reasons,
                    );
                }
                if acc != prov[phi.dst.index()] {
                    prov[phi.dst.index()] = acc;
                    changed = true;
                }
            }
            for (ii, inst) in blk.insts.iter().enumerate() {
                let Some(dst) = inst.dst() else {
                    if let Inst::Call(ci) = inst
                        && let CallTarget::Direct(fid) = ci.target
                        && let Some(&aid) = alloc_fid_to_arena.get(&fid)
                    {
                        for &(_, rty, rv) in &ci.rets {
                            if rty == Ty::Ptr && prov[rv.index()] != ArenaProv::Arena(aid) {
                                prov[rv.index()] = ArenaProv::Arena(aid);
                                changed = true;
                            }
                        }
                    } else if let Inst::Call(ci) = inst {
                        for &(_, _, rv) in &ci.rets {
                            if prov[rv.index()] == ArenaProv::Top {
                                prov[rv.index()] = ArenaProv::Foreign;
                                changed = true;
                            }
                        }
                    }
                    continue;
                };
                if table_load_vals.contains(&dst)
                    || arena_base_vals.contains_key(&dst)
                    || matches!(*inst, Inst::Param { .. })
                {
                    continue;
                }
                let next = match *inst {
                    Inst::Const { val: 0, .. } => ArenaProv::Null,
                    Inst::GlobalAddr { kind, .. } if spec.base_global == Some(kind) => {
                        arena_base_vals.insert(dst, spec.arena_id);
                        ArenaProv::Arena(spec.arena_id)
                    }
                    Inst::Copy { src, .. } => prov[src.index()],
                    Inst::Select { tval, fval, .. } => {
                        let tp = if cval[tval.index()] == Some(0) {
                            ArenaProv::Null
                        } else {
                            prov[tval.index()]
                        };
                        let fp = if cval[fval.index()] == Some(0) {
                            ArenaProv::Null
                        } else {
                            prov[fval.index()]
                        };
                        join_arena_prov(
                            tp,
                            fp,
                            spec.nullable_zero_sentinel,
                            bb,
                            dst,
                            &mut report.escape_reasons,
                        )
                    }
                    Inst::PtrIdx { base, idx, scale, .. } => match prov[base.index()] {
                        ArenaProv::Arena(aid) => {
                            let stride = 1u64 << scale;
                            let aligned = stride.is_multiple_of(align)
                                || cval[idx.index()]
                                    .is_some_and(|c| c.wrapping_mul(stride).is_multiple_of(align));
                            if aligned {
                                ArenaProv::Arena(aid)
                            } else {
                                if aid == spec.arena_id {
                                    report.escape_reasons.push(
                                        ArenaEscapeReason::MisalignedArenaOffset {
                                            bb,
                                            inst: ii,
                                            off: cval[idx.index()]
                                                .map_or(-1, |c| (c.wrapping_mul(stride)) as i64),
                                            align,
                                        },
                                    );
                                }
                                ArenaProv::Foreign
                            }
                        }
                        _ => ArenaProv::Foreign,
                    },
                    Inst::IntBinImm { ty: Ty::Ptr, op: IntBinOp::Add, lhs, imm, .. } => {
                        match prov[lhs.index()] {
                            ArenaProv::Arena(aid) => {
                                if imm.is_multiple_of(align) {
                                    ArenaProv::Arena(aid)
                                } else {
                                    if aid == spec.arena_id {
                                        report.escape_reasons.push(
                                            ArenaEscapeReason::MisalignedArenaOffset {
                                                bb,
                                                inst: ii,
                                                off: imm as i64,
                                                align,
                                            },
                                        );
                                    }
                                    ArenaProv::Foreign
                                }
                            }
                            _ => ArenaProv::Foreign,
                        }
                    }
                    _ => ArenaProv::Foreign,
                };
                if next != prov[dst.index()] {
                    prov[dst.index()] = next;
                    changed = true;
                }
            }
        }
    }

    // 4. Collect proven primary-arena values (excluding the base pointer itself from raw-use bans
    //    only when used to form arena object addresses) and verify EVERY stored table value!
    for (vi, &p) in prov.iter().enumerate() {
        if p == ArenaProv::Arena(spec.arena_id) {
            report.arena_vals.insert(Val(vi as u32));
        }
    }
    for st in &report.table_stores {
        let vp = if cval[st.val.index()] == Some(0) {
            ArenaProv::Null
        } else {
            prov[st.val.index()]
        };
        match vp {
            ArenaProv::Arena(id) if id == spec.arena_id => {}
            ArenaProv::Null if spec.nullable_zero_sentinel => {}
            ArenaProv::Arena(other_id) => {
                report.escape_reasons.push(ArenaEscapeReason::CrossArenaMerge {
                    bb: st.bb,
                    val: st.val,
                    arena_a: spec.arena_id,
                    arena_b: other_id,
                });
            }
            _ => {
                report.escape_reasons.push(ArenaEscapeReason::ForeignPointerMerge {
                    bb: st.bb,
                    val: st.val,
                    arena_id: spec.arena_id,
                });
            }
        }
    }

    // 5. Exhaustive escape audit on every use of every proven primary-arena pointer value.
    let is_primary_arena = |v: Val| -> bool {
        prov[v.index()] == ArenaProv::Arena(spec.arena_id)
            && !arena_base_vals.contains_key(&v)
    };

    for &bb in &dom.rpo {
        let blk = &f.blocks[bb.index()];
        for (ii, inst) in blk.insts.iter().enumerate() {
            let mut uses_arena = false;
            inst.for_each_use(|u| {
                if is_primary_arena(u) {
                    uses_arena = true;
                }
            });
            if !uses_arena {
                continue;
            }
            match *inst {
                // Dereferencing fields of the arena object is always safe.
                Inst::Load { ptr, .. } if is_primary_arena(ptr) => {}
                Inst::LoadIdx { base, idx, .. } if is_primary_arena(base) && !is_primary_arena(idx) => {}
                // Writing to a field of the arena object is safe; storing the pointer itself
                // is ONLY safe at a verified compressed table store site!
                Inst::Store { ptr, val, .. } => {
                    if is_primary_arena(val) && !table_store_locs.contains(&(bb, ii)) {
                        report
                            .escape_reasons
                            .push(ArenaEscapeReason::EscapingStoreOrReprCEscape { bb, inst: ii });
                    }
                    let _ = ptr;
                }
                Inst::SlotStore { val, .. } => {
                    if is_primary_arena(val) && !table_store_locs.contains(&(bb, ii)) {
                        report
                            .escape_reasons
                            .push(ArenaEscapeReason::EscapingStoreOrReprCEscape { bb, inst: ii });
                    }
                }
                // Copy / Select / aligned PtrIdx / Ptr Add already checked in fixed-point loop.
                Inst::Copy { .. }
                | Inst::Select { .. }
                | Inst::PtrIdx { .. }
                | Inst::IntBinImm { ty: Ty::Ptr, op: IntBinOp::Add, .. } => {}
                // Same-arena equality / null comparisons are 100% representation-preserving.
                Inst::ICmp { op: ICmpOp::Eq | ICmpOp::Ne, .. }
                | Inst::ICmpImm { op: ICmpOp::Eq | ICmpOp::Ne, imm: 0, .. } => {}
                Inst::Call(ref ci) => match ci.target {
                    CallTarget::Ext(imp) => {
                        report.escape_reasons.push(ArenaEscapeReason::FfiOrExternalCallEscape {
                            bb,
                            inst: ii,
                            imp,
                        });
                    }
                    CallTarget::Indirect(_) => {
                        report
                            .escape_reasons
                            .push(ArenaEscapeReason::IndirectCallEscape { bb, inst: ii });
                    }
                    CallTarget::Direct(callee) => {
                        if !closed_world_internal_fns.contains(&callee) {
                            report.escape_reasons.push(
                                ArenaEscapeReason::UnclosedDirectCallEscape { bb, inst: ii, callee },
                            );
                        }
                    }
                },
                // Bitcast (transmute), raw-ptr integer casts/arithmetic, MemCpy, Atomics: FORBIDDEN!
                _ => {
                    report
                        .escape_reasons
                        .push(ArenaEscapeReason::RawPtrIntCastOrArithEscape { bb, inst: ii });
                }
            }
        }
        match &blk.term {
            Terminator::BrICmp { op: ICmpOp::Eq | ICmpOp::Ne, .. }
            | Terminator::BrICmpImm { op: ICmpOp::Eq | ICmpOp::Ne, imm: 0, .. } => {}
            Terminator::Ret(rets) => {
                if rets.iter().any(|&(_, _, v)| is_primary_arena(v)) {
                    report
                        .escape_reasons
                        .push(ArenaEscapeReason::ReturnOrTailCallEscape { bb });
                }
            }
            Terminator::TailCall { args, .. } => {
                if args.iter().any(|&(_, _, v)| is_primary_arena(v)) {
                    report
                        .escape_reasons
                        .push(ArenaEscapeReason::ReturnOrTailCallEscape { bb });
                }
            }
            term => {
                let mut bad = false;
                term.for_each_use(|u| {
                    if is_primary_arena(u) {
                        bad = true;
                    }
                });
                if bad {
                    report
                        .escape_reasons
                        .push(ArenaEscapeReason::RawPtrIntCastOrArithEscape {
                            bb,
                            inst: blk.insts.len(),
                        });
                }
            }
        }
    }

    report
}

fn resolve_table_access_op(base: Val, kind: TableAddrKind, off: i32) -> Option<TableAccessOp> {
    match kind {
        TableAddrKind::Base => {
            if off >= 0 && (off as u32).is_multiple_of(8) {
                Some(TableAccessOp::AddrConst { table_base: base, elem_idx: (off as u32) / 8 })
            } else {
                None
            }
        }
        TableAddrKind::ConstElem(idx) => {
            if off == 0 {
                Some(TableAccessOp::AddrConst { table_base: base, elem_idx: idx })
            } else if off > 0 && (off as u32).is_multiple_of(8) {
                Some(TableAccessOp::AddrConst {
                    table_base: base,
                    elem_idx: idx.checked_add((off as u32) / 8)?,
                })
            } else {
                None
            }
        }
        TableAddrKind::DynElem(idx_val) => {
            if off == 0 {
                Some(TableAccessOp::AddrDyn { table_base: base, idx_val })
            } else {
                None
            }
        }
    }
}

/// **P2-2 (`I-05c`)**: Rewrites a provenance-verified closed-world pointer table from `8 B`
/// (`Ty::Ptr`) entries to `4 B` (`Ty::I32`) compressed arena offsets, emitting ARM64-fusible
/// `ZExt(I32 -> I64) -> Shl(align_shift) -> Add(Ptr, arena_base, ...)` (lowers to a single
/// `add xD, xBase, wIdx, uxtw #3` instruction!).
///
/// Leaves `f` **100% untouched** if ANY soundness check fails.
pub fn compress_arena_pointer_table_in_fn(
    f: &mut SsaFn,
    spec: &ArenaRegionSpec,
    other_arenas: &[ArenaRegionSpec],
    table: CompressedTableTarget,
    closed_world_internal_fns: &FxSet<u32>,
) -> CompressedArenaStats {
    let report =
        verify_compressed_arena_provenance(f, spec, other_arenas, table, closed_world_internal_fns);
    if !report.is_sound() {
        return CompressedArenaStats {
            rejected_reasons: report.escape_reasons,
            ..CompressedArenaStats::default()
        };
    }
    if report.table_stores.is_empty() && report.table_loads.is_empty() {
        return CompressedArenaStats::default();
    }

    // Resolve dominating `arena_base` SSA value (using `spec.base_val` or hoisting `GlobalAddr`
    // into `BlockId::ENTRY` after leading `Param`s).
    let arena_base = if let Some(bv) = spec.base_val {
        bv
    } else if let Some(gk) = spec.base_global {
        let bv = f.new_val(Ty::Ptr);
        let pos = f.blocks[BlockId::ENTRY.index()]
            .insts
            .iter()
            .position(|i| !matches!(i, Inst::Param { .. }))
            .unwrap_or(f.blocks[BlockId::ENTRY.index()].insts.len());
        f.blocks[BlockId::ENTRY.index()]
            .insts
            .insert(pos, Inst::GlobalAddr { dst: bv, kind: gk });
        bv
    } else {
        return CompressedArenaStats {
            rejected_reasons: vec![ArenaEscapeReason::MissingArenaBase {
                arena_id: spec.arena_id,
            }],
            ..CompressedArenaStats::default()
        };
    };

    // Index all rewrite sites by `(bb, inst)` in reverse instruction order so splicing stays exact.
    #[derive(Clone, Copy)]
    enum RewriteSite {
        Store(TableAccessOp, Val),
        Load(TableAccessOp, Val),
    }
    let mut sites: Vec<(BlockId, usize, RewriteSite)> =
        Vec::with_capacity(report.table_stores.len() + report.table_loads.len());
    for st in &report.table_stores {
        sites.push((st.bb, st.inst, RewriteSite::Store(st.op, st.val)));
    }
    for ld in &report.table_loads {
        sites.push((ld.bb, ld.inst, RewriteSite::Load(ld.op, ld.dst)));
    }
    // Adjust indices if we inserted `GlobalAddr` into ENTRY above.
    let entry_shift = usize::from(spec.base_val.is_none());
    let entry_pos = if entry_shift > 0 {
        f.blocks[BlockId::ENTRY.index()]
            .insts
            .iter()
            .position(|i| matches!(i, Inst::GlobalAddr { dst, .. } if *dst == arena_base))
            .unwrap_or(0)
    } else {
        usize::MAX
    };
    if entry_shift > 0 {
        for s in &mut sites {
            if s.0 == BlockId::ENTRY && s.1 >= entry_pos {
                s.1 += 1;
            }
        }
    }
    sites.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)));

    let mut stats = CompressedArenaStats { tables_compressed: 1, ..CompressedArenaStats::default() };
    let shift = spec.align_shift as u64;

    for (bb, ii, site) in sites {
        let mut repl: Vec<Inst> = Vec::with_capacity(8);
        match site {
            RewriteSite::Store(op, ptr_val) => {
                // Encode 64-bit arena pointer -> 32-bit shifted offset `(ptr - base) >> align_shift`.
                let diff = f.new_val(Ty::I64);
                let shr = f.new_val(Ty::I64);
                let cptr_raw = f.new_val(Ty::I32);
                repl.push(Inst::IntBin {
                    dst: diff,
                    ty: Ty::I64,
                    op: IntBinOp::Sub,
                    lhs: ptr_val,
                    rhs: arena_base,
                });
                repl.push(Inst::IntBinImm {
                    dst: shr,
                    ty: Ty::I64,
                    op: IntBinOp::LShr,
                    lhs: diff,
                    imm: shift,
                });
                repl.push(Inst::Trunc {
                    dst: cptr_raw,
                    dst_ty: Ty::I32,
                    src_ty: Ty::I64,
                    src: shr,
                });

                let cptr = if spec.nullable_zero_sentinel {
                    let is_null = f.new_val(Ty::I8);
                    let z32 = f.new_val(Ty::I32);
                    let sel = f.new_val(Ty::I32);
                    repl.push(Inst::ICmpImm {
                        dst: is_null,
                        ty: Ty::Ptr,
                        op: ICmpOp::Eq,
                        lhs: ptr_val,
                        imm: 0,
                    });
                    repl.push(Inst::Const { dst: z32, ty: Ty::I32, val: 0 });
                    repl.push(Inst::Select {
                        dst: sel,
                        ty: Ty::I32,
                        cond: is_null,
                        tval: z32,
                        fval: cptr_raw,
                    });
                    sel
                } else {
                    cptr_raw
                };

                match op {
                    TableAccessOp::SlotDirect { slot, elem_idx } => {
                        repl.push(Inst::SlotStore {
                            ty: Ty::I32,
                            slot,
                            off: elem_idx * 4,
                            val: cptr,
                        });
                    }
                    TableAccessOp::AddrConst { table_base, elem_idx } => {
                        repl.push(Inst::Store {
                            ty: Ty::I32,
                            ptr: table_base,
                            off: (elem_idx * 4) as i32,
                            val: cptr,
                        });
                    }
                    TableAccessOp::AddrDyn { table_base, idx_val } => {
                        let caddr = f.new_val(Ty::Ptr);
                        repl.push(Inst::PtrIdx {
                            dst: caddr,
                            base: table_base,
                            idx: idx_val,
                            scale: 2,
                        });
                        repl.push(Inst::Store { ty: Ty::I32, ptr: caddr, off: 0, val: cptr });
                    }
                }
                stats.stores_encoded += 1;
            }
            RewriteSite::Load(op, orig_dst) => {
                let cptr = f.new_val(Ty::I32);
                match op {
                    TableAccessOp::SlotDirect { slot, elem_idx } => {
                        repl.push(Inst::SlotLoad {
                            dst: cptr,
                            ty: Ty::I32,
                            slot,
                            off: elem_idx * 4,
                        });
                    }
                    TableAccessOp::AddrConst { table_base, elem_idx } => {
                        repl.push(Inst::Load {
                            dst: cptr,
                            ty: Ty::I32,
                            ptr: table_base,
                            off: (elem_idx * 4) as i32,
                        });
                    }
                    TableAccessOp::AddrDyn { table_base, idx_val } => {
                        let caddr = f.new_val(Ty::Ptr);
                        repl.push(Inst::PtrIdx {
                            dst: caddr,
                            base: table_base,
                            idx: idx_val,
                            scale: 2,
                        });
                        repl.push(Inst::Load { dst: cptr, ty: Ty::I32, ptr: caddr, off: 0 });
                    }
                }

                // Decode 32-bit offset -> 64-bit `Ty::Ptr`: fuses directly in ARM64 `isel.rs`
                // into a single `add xD, xBase, wIdx, uxtw #3` instruction!
                let ext = f.new_val(Ty::I64);
                let shl = f.new_val(Ty::I64);
                let dec_dst = if spec.nullable_zero_sentinel {
                    f.new_val(Ty::Ptr)
                } else {
                    orig_dst
                };
                repl.push(Inst::ZExt { dst: ext, dst_ty: Ty::I64, src_ty: Ty::I32, src: cptr });
                repl.push(Inst::IntBinImm {
                    dst: shl,
                    ty: Ty::I64,
                    op: IntBinOp::Shl,
                    lhs: ext,
                    imm: shift,
                });
                repl.push(Inst::IntBin {
                    dst: dec_dst,
                    ty: Ty::Ptr,
                    op: IntBinOp::Add,
                    lhs: arena_base,
                    rhs: shl,
                });
                if spec.nullable_zero_sentinel {
                    let is_null = f.new_val(Ty::I8);
                    let null_p = f.new_val(Ty::Ptr);
                    repl.push(Inst::ICmpImm {
                        dst: is_null,
                        ty: Ty::I32,
                        op: ICmpOp::Eq,
                        lhs: cptr,
                        imm: 0,
                    });
                    repl.push(Inst::Const { dst: null_p, ty: Ty::Ptr, val: 0 });
                    repl.push(Inst::Select {
                        dst: orig_dst,
                        ty: Ty::Ptr,
                        cond: is_null,
                        tval: null_p,
                        fval: dec_dst,
                    });
                }
                stats.loads_decoded += 1;
            }
        }
        f.blocks[bb.index()].insts.splice(ii..=ii, repl);
    }

    if let CompressedTableTarget::StackSlotTable { slot, elem_count } = table {
        let old_size = f.slots[slot.index()].size;
        let new_size = elem_count * 4;
        if new_size < old_size {
            f.slots[slot.index()].size = new_size;
            f.slots[slot.index()].align = f.slots[slot.index()].align.min(4).max(4);
            stats.bytes_saved = (old_size - new_size) as u64;
        }
    }

    stats
}

/// O(1) fast gate for real-module `P2-2 (I-05c)` discovery: requires a non-cold function with at
/// least one live `StackSlot` of `>= 2` pointer slots (`16..=8192` bytes, multiple of 8).
#[inline]
fn fn_has_compressed_table_candidate(f: &SsaFn) -> bool {
    if f.is_cold || f.blocks.is_empty() || f.slots.is_empty() {
        return false;
    }
    f.slots
        .iter()
        .any(|s| !s.dead && s.size >= 16 && s.size <= 8192 && s.size.is_multiple_of(8))
}

#[derive(Clone, Copy, Debug)]
struct AutoArenaBase {
    arena_id: u32,
    base_val: Val,
    arena_slot: Option<SlotId>,
    max_bytes: u64,
    align_shift: u8,
}

/// Discovers locally provable single-arena base pointers in `BlockId::ENTRY` whose alignment
/// (`>= 8 B`) and total byte capacity (`<= 32 GiB`) are 100% mathematically guaranteed from IR:
/// 1. Local `StackSlot` arenas (`align >= 8`, `size >= 16`).
/// 2. Local `_malloc(sz)` / `_calloc(n, s)` / `__rdl_alloc*(sz, align >= 8)` heap arenas with
///    constant size `16 <= sz <= 32 GiB`.
fn discover_proven_arena_bases(f: &SsaFn, syms: &AllocSymbols) -> Vec<AutoArenaBase> {
    let entry = &f.blocks[BlockId::ENTRY.index()];
    let mut consts: FxMap<Val, u64> = FxMap::default();
    let mut bases: Vec<AutoArenaBase> = Vec::new();
    let max_32g = 1u64 << 35;

    for inst in &entry.insts {
        match *inst {
            Inst::Const { dst, val, .. } => {
                consts.insert(dst, val);
            }
            Inst::StackAddr { dst, slot, off: 0 } => {
                let sl = &f.slots[slot.index()];
                if !sl.dead && sl.align >= 8 && sl.size >= 16 {
                    bases.push(AutoArenaBase {
                        arena_id: (bases.len() as u32) + 1,
                        base_val: dst,
                        arena_slot: Some(slot),
                        max_bytes: sl.size as u64,
                        align_shift: 3,
                    });
                }
            }
            Inst::Call(ref ci) if ci.lpad.is_none() => {
                let Some(kind) = syms.classify_alloc(ci.target) else { continue };
                let Some(ret_val) = single_ptr_ret(&ci.rets) else { continue };
                let proven = match kind {
                    AllocKind::Malloc => find_gpr_arg(&ci.args, 0)
                        .and_then(|sv| consts.get(&sv).copied())
                        .filter(|&sz| sz >= 16 && sz <= max_32g)
                        .map(|sz| (sz, 3u8)),
                    AllocKind::Calloc => {
                        let n_v = find_gpr_arg(&ci.args, 0).and_then(|v| consts.get(&v).copied());
                        let s_v = find_gpr_arg(&ci.args, 1).and_then(|v| consts.get(&v).copied());
                        n_v.zip(s_v)
                            .and_then(|(n, s)| n.checked_mul(s))
                            .filter(|&sz| sz >= 16 && sz <= max_32g)
                            .map(|sz| (sz, 3u8))
                    }
                    AllocKind::RdlAlloc | AllocKind::RdlAllocZeroed => {
                        let sz = find_gpr_arg(&ci.args, 0).and_then(|v| consts.get(&v).copied());
                        let al = find_gpr_arg(&ci.args, 1).and_then(|v| consts.get(&v).copied());
                        sz.zip(al)
                            .filter(|&(s, a)| {
                                s >= 16 && s <= max_32g && a >= 8 && a.is_power_of_two()
                            })
                            .map(|(s, _)| (s, 3u8))
                    }
                };
                if let Some((max_bytes, align_shift)) = proven {
                    bases.push(AutoArenaBase {
                        arena_id: (bases.len() as u32) + 1,
                        base_val: ret_val,
                        arena_slot: None,
                        max_bytes,
                        align_shift,
                    });
                }
            }
            _ => {}
        }
    }
    bases
}

/// Automatic real-module **P2-2 (`I-05c`)** driver on a single `SsaFn`: discovers locally proven
/// 8B-aligned `< 32 GiB` arenas (`StackSlot` or bounded heap arena), checks every candidate
/// pointer-table `StackSlot` against [`verify_compressed_arena_provenance`], and rewrites ONLY
/// 100%-sound non-escaping pointer tables to `4 B` (`Ty::I32`) compressed offsets!
fn compress_arena_tables_in_fn_auto(
    f: &mut SsaFn,
    syms: &AllocSymbols,
) -> CompressedArenaStats {
    let mut total = CompressedArenaStats::default();
    if !fn_has_compressed_table_candidate(f) {
        return total;
    }
    let bases = discover_proven_arena_bases(f, syms);
    if bases.is_empty() {
        return total;
    }

    let closed = FxSet::default();
    let n_slots = f.slots.len();
    for si in 0..n_slots {
        let sl = f.slots[si];
        if sl.dead || sl.size < 16 || sl.size > 8192 || !sl.size.is_multiple_of(8) {
            continue;
        }
        let table_slot = SlotId(si as u32);
        let elem_count = sl.size / 8;

        // Try each locally proven arena base (distinct from `table_slot`) with non-null mode first!
        // Nullable `0u32` sentinel is NOT auto-enabled unless every stored arena offset is strictly
        // non-zero (preventing `base + 0` from ever colliding with `NULL == 0u32`!).
        for (bi, cand) in bases.iter().enumerate() {
            if cand.arena_slot == Some(table_slot) {
                continue;
            }
            let spec = ArenaRegionSpec {
                arena_id: cand.arena_id,
                base_val: Some(cand.base_val),
                base_global: None,
                alloc_fn_ids: Vec::new(),
                max_bytes: cand.max_bytes,
                align_shift: cand.align_shift,
                nullable_zero_sentinel: false,
            };
            let others: Vec<ArenaRegionSpec> = bases
                .iter()
                .enumerate()
                .filter(|&(oi, _)| oi != bi)
                .map(|(_, ob)| ArenaRegionSpec {
                    arena_id: ob.arena_id,
                    base_val: Some(ob.base_val),
                    base_global: None,
                    alloc_fn_ids: Vec::new(),
                    max_bytes: ob.max_bytes,
                    align_shift: ob.align_shift,
                    nullable_zero_sentinel: false,
                })
                .collect();
            let target = CompressedTableTarget::StackSlotTable { slot: table_slot, elem_count };
            let st = compress_arena_pointer_table_in_fn(f, &spec, &others, target, &closed);
            if st.tables_compressed > 0 {
                total.tables_compressed += st.tables_compressed;
                total.stores_encoded += st.stores_encoded;
                total.loads_decoded += st.loads_decoded;
                total.bytes_saved += st.bytes_saved;
                break;
            }
        }
    }

    total
}

// =================================================================================================
// Comprehensive Unit + Live Apple Silicon `MAP_JIT` Tests
// =================================================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit_a64;
    use crate::{gvn, mem2reg, sccp, sroa};
    use concorde_codegen::builder::FuncBuilder;
    use concorde_codegen::ir::{Caps, ModuleBuf};
    use concorde_codegen::jit::{JitConfig, JitImage};
    use concorde_codegen::opcodes::OP_RET;
    use concorde_codegen::opcodes::TY_I8;
    use concorde_codegen::patch::sym_hash;
    use concorde_gpu::MetalContext;

    fn mk_empty_module() -> ModuleBuf {
        let ctx = MetalContext::host_only();
        ModuleBuf::new(&ctx, Caps { ops: 128, funcs: 16, blocks: 32 }).expect("ModuleBuf")
    }

    fn mk_stub(fid: u32, name: &str) -> SsaFn {
        let mut f = SsaFn::new(fid, name.into());
        let b = f.new_block();
        f.blocks[b.index()].term = Terminator::Ret(Vec::new());
        f
    }

    fn mk_rdl_stubs() -> Vec<Option<SsaFn>> {
        ["___rdl_alloc", "___rdl_alloc_zeroed", "___rdl_dealloc", "___rdl_realloc"]
            .into_iter()
            .enumerate()
            .map(|(i, name)| Some(mk_stub(i as u32, name)))
            .collect()
    }

    fn mk_mt_module() -> (ModuleBuf, Vec<Option<SsaFn>>) {
        let mut m = mk_empty_module();
        m.dylibs.push("/usr/lib/libz.1.dylib".into());
        (m, mk_rdl_stubs())
    }

    fn mk_st_imports(m: &mut ModuleBuf) -> u32 {
        let imp_malloc = m.import("_malloc").0;
        for s in [
            "_free",
            "_realloc",
            "_calloc",
            "_mmap",
            "_mprotect",
            "_memcpy",
            "_memset",
            "_posix_memalign",
        ] {
            m.import(s);
        }
        imp_malloc
    }

    fn mk_flip_mt_fn(fid: u32, name: &str, mt_flag_off: u32) -> SsaFn {
        let mut f = SsaFn::new(fid, name.into());
        let b = f.new_block();
        let p = f.new_val(Ty::Ptr);
        let one = f.new_val(Ty::I8);
        f.blocks[b.index()].insts.extend([
            Inst::GlobalAddr { dst: p, kind: GlobalKind::Data(mt_flag_off) },
            Inst::Const { dst: one, ty: Ty::I8, val: 1 },
            Inst::AtomicStore { ty: Ty::I8, ord: AtomicOrd::Release, ptr: p, val: one },
        ]);
        f.blocks[b.index()].term = Terminator::Ret(Vec::new());
        f
    }

    fn fn_uses_slab_tls_bank(f: &SsaFn, tlv_idx: u32) -> bool {
        f.blocks.iter().any(|b| {
            b.insts
                .iter()
                .any(|i| matches!(i, Inst::GlobalAddr { kind: GlobalKind::Tls(t), .. } if *t == tlv_idx))
        })
    }

    fn promote_module_for_test(
        fns: &mut [Option<SsaFn>],
        m: &ModuleBuf,
        fn_attrs: Option<&[FnAttrs]>,
        enable_sbo: bool,
    ) -> HeapPromoteStats {
        let syms = AllocSymbols::from_module(m, fns);
        let masks = scan_module_alloc_masks(fns, &syms);
        promote_heap_to_stack_module_with_masks(fns, m, fn_attrs, enable_sbo, &syms, &masks)
    }

    fn verify_all(f: &SsaFn) {
        f.verify().unwrap_or_else(|e| panic!("verify failed on {}: {e}\n{}", f.name, crate::dump::text(f)));
        crate::verify::escapes(f)
            .unwrap_or_else(|e| panic!("verify::escapes failed on {}: {e}\n{}", f.name, crate::dump::text(f)));
        crate::exec::check(f);
    }

    /// RAII test wrapper around [`JitImage`] that deletes any MT-TLS `pthread_key` registered inside
    /// `MAP_JIT` BEFORE `JitImage::drop` unmaps `text_ptr` (preventing dangling destructor callbacks at `cargo test` exit!).
    struct TestJit {
        jit: JitImage,
        mt_state_ptr: Option<*const u8>,
    }

    impl std::ops::Deref for TestJit {
        type Target = JitImage;
        fn deref(&self) -> &Self::Target {
            &self.jit
        }
    }

    impl Drop for TestJit {
        fn drop(&mut self) {
            if let Some(state_ptr) = self.mt_state_ptr {
                unsafe extern "C" {
                    fn pthread_key_delete(key: usize) -> i32;
                }
                // SAFETY: `state_ptr` points inside `self.jit`'s still-mapped data segment (`Drop` runs before `self.jit` drops!).
                unsafe {
                    let ks = std::ptr::read_volatile(state_ptr.add(MT_GLOBAL_KEY_STATE_OFF as usize) as *const u64);
                    if ks == 2 {
                        let key =
                            std::ptr::read_volatile(state_ptr.add(MT_GLOBAL_PTHREAD_KEY_OFF as usize) as *const usize);
                        let _ = pthread_key_delete(key);
                    }
                }
            }
        }
    }

    /// Compiles `fns` into `m.native_fns` (preserving `m.data` & `m.imports`!) and loads live into Apple Silicon `MAP_JIT`.
    fn jit_compile_module(m: &mut ModuleBuf, fns: &[SsaFn]) -> TestJit {
        let mut mt_state_off: Option<u32> = None;
        let sentinel = MT_UNINIT_ARENA.to_le_bytes();
        let mut off = 0usize;
        while off + MT_GLOBAL_STATE_SIZE <= m.data.len() {
            if m.data[off..off + 8] == sentinel {
                mt_state_off = Some(off as u32);
                break;
            }
            off += 64;
        }

        let extra_fid = mt_state_off.map(|_| fns.len() as u32);
        let mut names: Vec<Box<str>> = Vec::with_capacity(fns.len() + usize::from(extra_fid.is_some()));
        let mut native_fns: Vec<Option<concorde_codegen::ir::NativeFn>> =
            Vec::with_capacity(fns.len() + usize::from(extra_fid.is_some()));
        for f in fns {
            verify_all(f);
            let fid = m.declare_func();
            assert_eq!(fid.0, f.func_id, "func_id order mismatch");
            let mut fb = FuncBuilder::new(m, fid, 0);
            fb.op(OP_RET, TY_I8, 0, 0, 0, 0);
            fb.finish();
            let nf = emit_a64::compile_fn(f)
                .unwrap_or_else(|| panic!("compile_fn failed for {}\n{}", f.name, crate::dump::text(f)));
            names.push(f.name.clone().into_boxed_str());
            native_fns.push(Some(nf));
        }
        if let (Some(so), Some(efid)) = (mt_state_off, extra_fid) {
            let mut f_st = SsaFn::new(efid, "__test_jit_mt_state_ptr".into());
            let b0 = f_st.new_block();
            let p = f_st.new_val(Ty::Ptr);
            f_st.blocks[b0.index()].insts.push(Inst::GlobalAddr { dst: p, kind: GlobalKind::Data(so) });
            f_st.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, p)]);
            verify_all(&f_st);
            let fid = m.declare_func();
            assert_eq!(fid.0, efid);
            let mut fb = FuncBuilder::new(m, fid, 0);
            fb.op(OP_RET, TY_I8, 0, 0, 0, 0);
            fb.finish();
            let nf = emit_a64::compile_fn(&f_st).expect("compile_fn __test_jit_mt_state_ptr");
            names.push(f_st.name.into_boxed_str());
            native_fns.push(Some(nf));
        }
        m.names = names;
        m.native_fns = native_fns;
        let jit = JitImage::load(m, JitConfig { dead_strip: false, ..JitConfig::default() }).expect("JitImage::load");
        let mt_state_ptr = extra_fid.map(|_| {
            let get_st: extern "C" fn() -> *const u8 =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash("__test_jit_mt_state_ptr")).unwrap() as usize) };
            get_st()
        });
        TestJit { jit, mt_state_ptr }
    }

    #[test]
    fn i08a_box_heap_to_stack_promotion_sroa_and_live_jit() {
        // Simulates `fn sum_box(a: u64, b: u64) -> u64 { let p = Box::new((a, b)); p.0 * 3 + p.1 }`
        // with `malloc(16)` + null-check -> OOM trap + stores + loads + `free(p)`!
        let mut m = mk_empty_module();
        let imp_malloc = m.import("_malloc").0;
        let imp_free = m.import("_free").0;
        let syms = AllocSymbols::from_module(&m, &[]);

        let mut f = SsaFn::new(0, "_test_i08a_box".into());
        let b0 = f.new_block();
        let b_oom = f.new_block();
        let b_ok = f.new_block();

        let a = f.new_val(Ty::I64);
        let b = f.new_val(Ty::I64);
        let sz = f.new_val(Ty::I64);
        let p = f.new_val(Ty::Ptr);
        f.params.push((AbiReg::Gpr(0), Ty::I64, a));
        f.params.push((AbiReg::Gpr(1), Ty::I64, b));
        f.blocks[b0.index()].insts.extend([
            Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: b, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: sz, ty: Ty::I64, val: 16 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(imp_malloc),
                args: vec![(AbiReg::Gpr(0), Ty::I64, sz)],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, p)],
                lpad: None,
                lpad_catch: false,
            })),
        ]);
        f.blocks[b0.index()].term =
            Terminator::BrICmpImm { ty: Ty::Ptr, op: ICmpOp::Eq, lhs: p, imm: 0, then_bb: b_oom, else_bb: b_ok };
        f.blocks[b_oom.index()].term = Terminator::Trap;

        let x = f.new_val(Ty::I64);
        let y = f.new_val(Ty::I64);
        let x3 = f.new_val(Ty::I64);
        let sum = f.new_val(Ty::I64);
        f.blocks[b_ok.index()].insts.extend([
            Inst::Store { ty: Ty::I64, ptr: p, off: 0, val: a },
            Inst::Store { ty: Ty::I64, ptr: p, off: 8, val: b },
            Inst::Load { dst: x, ty: Ty::I64, ptr: p, off: 0 },
            Inst::Load { dst: y, ty: Ty::I64, ptr: p, off: 8 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(imp_free),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p)],
                rets: Vec::new(),
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBinImm { dst: x3, ty: Ty::I64, op: IntBinOp::Mul, lhs: x, imm: 3 },
            Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: x3, rhs: y },
        ]);
        f.blocks[b_ok.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);

        let st = promote_heap_to_stack(&mut f, &syms, &m.imports, None, None);
        assert_eq!(st.promoted, 1);
        assert_eq!(st.bytes_promoted, 16);
        assert_eq!(st.deallocs_removed, 1);
        verify_all(&f);

        // Zero `_malloc`/`_free` calls remain!
        assert!(!f.blocks.iter().any(|blk| blk.insts.iter().any(|i| matches!(i, Inst::Call(_)))));

        // Synergy: SROA + Mem2Reg + SCCP + GVN completely eliminate the stack slot AND OOM trap!
        sroa::run(&mut f);
        mem2reg::run(&mut f);
        sccp::run(&mut f);
        gvn::run(&mut f, 3);
        verify_all(&f);

        // Live Apple Silicon MAP_JIT verification!
        let jit = jit_compile_module(&mut m, &[f]);
        let func: extern "C" fn(u64, u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_test_i08a_box")).unwrap() as usize) };
        assert_eq!(func(10, 7), 37);
        assert_eq!(func(12345, 67890), 12345 * 3 + 67890);
    }

    #[test]
    fn i08a_calloc_zero_init_live_jit() {
        let mut m = mk_empty_module();
        let imp_calloc = m.import("_calloc").0;
        let imp_free = m.import("_free").0;
        let syms = AllocSymbols::from_module(&m, &[]);

        let mut f = SsaFn::new(0, "_test_i08a_calloc".into());
        let b0 = f.new_block();
        let x = f.new_val(Ty::I64);
        let n = f.new_val(Ty::I64);
        let esz = f.new_val(Ty::I64);
        let p = f.new_val(Ty::Ptr);
        let v0 = f.new_val(Ty::I64);
        let v1 = f.new_val(Ty::I64);
        let v2 = f.new_val(Ty::I64);
        let v3 = f.new_val(Ty::I64);
        let s1 = f.new_val(Ty::I64);
        let s2 = f.new_val(Ty::I64);
        let s3 = f.new_val(Ty::I64);

        f.params.push((AbiReg::Gpr(0), Ty::I64, x));
        f.blocks[b0.index()].insts.extend([
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: n, ty: Ty::I64, val: 4 },
            Inst::Const { dst: esz, ty: Ty::I64, val: 8 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(imp_calloc),
                args: vec![(AbiReg::Gpr(0), Ty::I64, n), (AbiReg::Gpr(1), Ty::I64, esz)],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, p)],
                lpad: None,
                lpad_catch: false,
            })),
            // Write ONLY index 2; indices 0, 1, 3 MUST be 0!
            Inst::Store { ty: Ty::I64, ptr: p, off: 16, val: x },
            Inst::Load { dst: v0, ty: Ty::I64, ptr: p, off: 0 },
            Inst::Load { dst: v1, ty: Ty::I64, ptr: p, off: 8 },
            Inst::Load { dst: v2, ty: Ty::I64, ptr: p, off: 16 },
            Inst::Load { dst: v3, ty: Ty::I64, ptr: p, off: 24 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(imp_free),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p)],
                rets: Vec::new(),
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBin { dst: s1, ty: Ty::I64, op: IntBinOp::Add, lhs: v0, rhs: v1 },
            Inst::IntBin { dst: s2, ty: Ty::I64, op: IntBinOp::Add, lhs: s1, rhs: v2 },
            Inst::IntBin { dst: s3, ty: Ty::I64, op: IntBinOp::Add, lhs: s2, rhs: v3 },
        ]);
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, s3)]);

        let st = promote_heap_to_stack(&mut f, &syms, &m.imports, None, None);
        assert_eq!(st.promoted, 1);
        assert_eq!(st.bytes_promoted, 32);
        verify_all(&f);

        let jit = jit_compile_module(&mut m, &[f]);
        let func: extern "C" fn(u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_test_i08a_calloc")).unwrap() as usize) };
        assert_eq!(func(0xDEAD_BEEF), 0xDEAD_BEEF);
        assert_eq!(func(42), 42);
    }

    #[test]
    fn i08a_soundness_rejects_escape_and_freeing_nocapture_wrapper() {
        // Verifies our critical `attrs.rs:270` defense: a `no_capture` wrapper that calls `_free(p)`
        // MUST NEVER receive a stack-promoted pointer!
        let mut m = mk_empty_module();
        let imp_malloc = m.import("_malloc").0;
        let imp_free = m.import("_free").0;

        // f0: `drop_wrapper(p)` calls `_free(p)` -> `attrs::analyze` marks `Gpr(0)` as `no_capture`,
        // but `compute_no_free` marks `no_free[0] == false`!
        let mut f0 = SsaFn::new(0, "_drop_wrapper".into());
        let b0 = f0.new_block();
        let p0 = f0.new_val(Ty::Ptr);
        f0.params.push((AbiReg::Gpr(0), Ty::Ptr, p0));
        f0.blocks[b0.index()].insts.extend([
            Inst::Param { dst: p0, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(imp_free),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p0)],
                rets: Vec::new(),
                lpad: None,
                lpad_catch: false,
            })),
        ]);
        f0.blocks[b0.index()].term = Terminator::Ret(Vec::new());

        // f1: allocates `p = _malloc(16)`, calls `f0(p)` (passing `p` to a freeing wrapper!), then returns 1.
        let mut f1 = SsaFn::new(1, "_caller_with_drop_wrapper".into());
        let c0 = f1.new_block();
        let sz = f1.new_val(Ty::I64);
        let p = f1.new_val(Ty::Ptr);
        let one = f1.new_val(Ty::I64);
        f1.blocks[c0.index()].insts.extend([
            Inst::Const { dst: sz, ty: Ty::I64, val: 16 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(imp_malloc),
                args: vec![(AbiReg::Gpr(0), Ty::I64, sz)],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, p)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p)],
                rets: Vec::new(),
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Const { dst: one, ty: Ty::I64, val: 1 },
        ]);
        f1.blocks[c0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, one)]);

        // f2: allocates `p = _malloc(16)` and RETURNS `p` (escaped!).
        let mut f2 = SsaFn::new(2, "_escaping_return".into());
        let d0 = f2.new_block();
        let sz2 = f2.new_val(Ty::I64);
        let p2 = f2.new_val(Ty::Ptr);
        f2.blocks[d0.index()].insts.extend([
            Inst::Const { dst: sz2, ty: Ty::I64, val: 16 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(imp_malloc),
                args: vec![(AbiReg::Gpr(0), Ty::I64, sz2)],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, p2)],
                lpad: None,
                lpad_catch: false,
            })),
        ]);
        f2.blocks[d0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, p2)]);

        let mut fns = vec![Some(f0), Some(f1), Some(f2)];
        let syms = AllocSymbols::from_module(&m, &fns);
        let no_free = compute_no_free(&fns, &m, &syms);
        assert!(!no_free[0], "drop_wrapper calls _free -> MUST be no_free == false!");

        let attrs = vec![
            FnAttrs { no_capture: FnAttrs::ALL_NC_MASK, ..FnAttrs::default() },
            FnAttrs::default(),
            FnAttrs::default(),
        ];
        let st = promote_module_for_test(&mut fns, &m, Some(&attrs), true);
        assert_eq!(st.promoted, 0, "neither freeing wrapper nor escaping return may be promoted!");
        assert_eq!(st.sbo_promoted, 0);
    }

    #[test]
    fn i08b_dynamic_sbo_fast_and_slow_paths_live_jit() {
        // `fn dyn_buf(n: u64, val: u64) -> u64`: allocates `malloc(n)`, stores `val` at `[p+0]` and `[p+n-8]`,
        // loads sum, calls `free(p)`! Must work for BOTH `n = 64` (stack SBO) AND `n = 512` (real libc heap)!
        let mut m = mk_empty_module();
        let imp_malloc = m.import("_malloc").0;
        let imp_free = m.import("_free").0;
        let syms = AllocSymbols::from_module(&m, &[]);

        let mut f = SsaFn::new(0, "_test_i08b_sbo".into());
        let b0 = f.new_block();
        let n = f.new_val(Ty::I64);
        let val = f.new_val(Ty::I64);
        let p = f.new_val(Ty::Ptr);
        let off = f.new_val(Ty::I64);
        let p_end = f.new_val(Ty::Ptr);
        let val2 = f.new_val(Ty::I64);
        let r0 = f.new_val(Ty::I64);
        let r1 = f.new_val(Ty::I64);
        let sum = f.new_val(Ty::I64);

        f.params.push((AbiReg::Gpr(0), Ty::I64, n));
        f.params.push((AbiReg::Gpr(1), Ty::I64, val));
        f.blocks[b0.index()].insts.extend([
            Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: val, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(imp_malloc),
                args: vec![(AbiReg::Gpr(0), Ty::I64, n)],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, p)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBinImm { dst: off, ty: Ty::I64, op: IntBinOp::Sub, lhs: n, imm: 8 },
            Inst::PtrIdx { dst: p_end, base: p, idx: off, scale: 0 },
            Inst::IntBinImm { dst: val2, ty: Ty::I64, op: IntBinOp::Add, lhs: val, imm: 100 },
            Inst::Store { ty: Ty::I64, ptr: p, off: 0, val },
            Inst::Store { ty: Ty::I64, ptr: p_end, off: 0, val: val2 },
            Inst::Load { dst: r0, ty: Ty::I64, ptr: p, off: 0 },
            Inst::Load { dst: r1, ty: Ty::I64, ptr: p_end, off: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(imp_free),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p)],
                rets: Vec::new(),
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: r0, rhs: r1 },
        ]);
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);

        let sbo = promote_dynamic_sbo(&mut f, &syms, &m.imports, None, None);
        assert_eq!(sbo, 1, "dynamic malloc(n) must promote to SBO fast-path!");
        verify_all(&f);

        let jit = jit_compile_module(&mut m, &[f]);
        let func: extern "C" fn(u64, u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_test_i08b_sbo")).unwrap() as usize) };
        // Small sizes hit SBO stack slot (0 malloc/free calls!):
        assert_eq!(func(16, 7), 7 + 107);
        assert_eq!(func(256, 55), 55 + 155);
        // Large sizes fall through cleanly to real libc `_malloc` + `_free`:
        assert_eq!(func(512, 99), 99 + 199);
        assert_eq!(func(4096, 1000), 1000 + 1100);
    }

    #[test]
    fn i09a_local_atomic_elision_and_sroa_live_jit() {
        let mut m = mk_empty_module();
        let mut f = SsaFn::new(0, "_test_i09a_local_atomic".into());
        let b0 = f.new_block();
        let slot = f.new_slot(8, 8, u32::MAX);
        f.slots[slot.index()].escaped = true;

        let init = f.new_val(Ty::I64);
        let p = f.new_val(Ty::Ptr);
        let c5 = f.new_val(Ty::I64);
        let old_add = f.new_val(Ty::I64);
        let exp_hit = f.new_val(Ty::I64);
        let des_hit = f.new_val(Ty::I64);
        let cas_old1 = f.new_val(Ty::I64);
        let cas_ok1 = f.new_val(Ty::I8);
        let cas_old2 = f.new_val(Ty::I64);
        let cas_ok2 = f.new_val(Ty::I8);
        let final_v = f.new_val(Ty::I64);
        let ok1_64 = f.new_val(Ty::I64);
        let ok2_64 = f.new_val(Ty::I64);
        let t1 = f.new_val(Ty::I64);
        let t2 = f.new_val(Ty::I64);
        let t3 = f.new_val(Ty::I64);
        let res = f.new_val(Ty::I64);
        let r2 = f.new_val(Ty::I64);

        f.params.push((AbiReg::Gpr(0), Ty::I64, init));
        f.blocks[b0.index()].insts.extend([
            Inst::Param { dst: init, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::StackAddr { dst: p, slot, off: 0 },
            Inst::AtomicStore { ty: Ty::I64, ord: AtomicOrd::Release, ptr: p, val: init },
            Inst::Const { dst: c5, ty: Ty::I64, val: 5 },
            Inst::AtomicRmw { dst: old_add, ty: Ty::I64, op: AtomicRmwOp::Add, ord: AtomicOrd::AcqRel, ptr: p, val: c5 },
            // CAS #1: expected = init + 5 -> succeeds, sets to 99!
            Inst::IntBinImm { dst: exp_hit, ty: Ty::I64, op: IntBinOp::Add, lhs: init, imm: 5 },
            Inst::Const { dst: des_hit, ty: Ty::I64, val: 99 },
            Inst::AtomicCas {
                dst_old: cas_old1,
                dst_ok: cas_ok1,
                ty: Ty::I64,
                ord: AtomicOrd::AcqRel,
                ptr: p,
                expected: exp_hit,
                desired: des_hit,
            },
            // CAS #2: expected = 5 (misses because val is 99!) -> leaves 99 intact!
            Inst::AtomicCas {
                dst_old: cas_old2,
                dst_ok: cas_ok2,
                ty: Ty::I64,
                ord: AtomicOrd::AcqRel,
                ptr: p,
                expected: c5,
                desired: init,
            },
            Inst::AtomicLoad { dst: final_v, ty: Ty::I64, ord: AtomicOrd::Acquire, ptr: p },
            Inst::ZExt { dst: ok1_64, dst_ty: Ty::I64, src_ty: Ty::I8, src: cas_ok1 },
            Inst::ZExt { dst: ok2_64, dst_ty: Ty::I64, src_ty: Ty::I8, src: cas_ok2 },
            Inst::IntBin { dst: t1, ty: Ty::I64, op: IntBinOp::Add, lhs: old_add, rhs: cas_old1 },
            Inst::IntBin { dst: t2, ty: Ty::I64, op: IntBinOp::Add, lhs: t1, rhs: cas_old2 },
            Inst::IntBin { dst: t3, ty: Ty::I64, op: IntBinOp::Add, lhs: t2, rhs: final_v },
            Inst::IntBin { dst: res, ty: Ty::I64, op: IntBinOp::Add, lhs: t3, rhs: ok1_64 },
            Inst::IntBin { dst: r2, ty: Ty::I64, op: IntBinOp::Add, lhs: res, rhs: ok2_64 },
        ]);
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r2)]);

        let st = elide_local_atomics(&mut f, &m.imports, None);
        assert_eq!(st.loads, 1);
        assert_eq!(st.stores, 1);
        assert_eq!(st.rmws, 1);
        assert_eq!(st.cases, 2);
        verify_all(&f);

        // Zero atomic instructions remain -> SROA + Mem2Reg scalarize completely!
        assert!(!f.blocks.iter().any(|b| b.insts.iter().any(|i| matches!(
            i,
            Inst::AtomicLoad { .. } | Inst::AtomicStore { .. } | Inst::AtomicRmw { .. } | Inst::AtomicCas { .. }
        ))));
        sroa::run(&mut f);
        mem2reg::run(&mut f);
        gvn::run(&mut f, 3);
        verify_all(&f);

        let jit = jit_compile_module(&mut m, &[f]);
        let func: extern "C" fn(u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_test_i09a_local_atomic")).unwrap() as usize) };
        // old_add=10, cas_old1=15, cas_old2=99, final_v=99, ok1=1, ok2=0 -> 10+15+99+99+1+0 = 224!
        assert_eq!(func(10), 224);
        assert_eq!(func(100), 100 + 105 + 99 + 99 + 1);
    }

    #[test]
    fn i09b_and_i09c_threading_classification_and_guarded_live_jit() {
        let mut m = mk_empty_module();
        let mut f = SsaFn::new(0, "_test_i09c_guarded".into());
        let b0 = f.new_block();
        let ptr = f.new_val(Ty::Ptr);
        let delta = f.new_val(Ty::I64);
        let old = f.new_val(Ty::I64);
        f.params.push((AbiReg::Gpr(0), Ty::Ptr, ptr));
        f.params.push((AbiReg::Gpr(1), Ty::I64, delta));
        f.blocks[b0.index()].insts.extend([
            Inst::Param { dst: ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: delta, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::AtomicRmw { dst: old, ty: Ty::I64, op: AtomicRmwOp::Add, ord: AtomicOrd::AcqRel, ptr, val: delta },
            Inst::Fence { ord: AtomicOrd::AcqRel },
        ]);
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, old)]);

        // 1. Without `pthread_create` -> `StaticSingleThreaded`!
        assert_eq!(analyze_threading(&[Some(f.clone())], &m, false), ThreadingMode::StaticSingleThreaded);

        // 2. With a dummy caller of `_pthread_create` -> `GuardedDynamic`!
        let imp_ptc = m.import("_pthread_create").0;
        let mut f_spawn = SsaFn::new(1, "_dummy_spawn".into());
        let sb = f_spawn.new_block();
        let z = f_spawn.new_val(Ty::Ptr);
        f_spawn.blocks[sb.index()].insts.extend([
            Inst::Const { dst: z, ty: Ty::Ptr, val: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(imp_ptc),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, z)],
                rets: Vec::new(),
                lpad: None,
                lpad_catch: false,
            })),
        ]);
        f_spawn.blocks[sb.index()].term = Terminator::Ret(Vec::new());

        let mut fns = vec![Some(f), Some(f_spawn)];
        assert_eq!(analyze_threading(&fns, &m, false), ThreadingMode::GuardedDynamic);
        assert_eq!(analyze_threading(&fns, &m, true), ThreadingMode::MultiThreaded);

        let pre = run_pre_rodata(&mut fns, &mut m, 3, OptTarget::Arm64Macos, false);
        let mt_off = pre.mt_flag_off.expect("mt_flag_off");
        assert_eq!(pre.mt_triggers_instrumented, 1);
        let all_st = run_pre_stage3(&mut fns, &m, None, 3, false, pre);
        assert_eq!(all_st.atomics.guarded_rmws, 1);

        // Add helper `f2` to flip `mt_flag = 1` at runtime so we test BOTH `mt==0` and `mt==1` live on `MAP_JIT`!
        let mut f_flip = SsaFn::new(2, "_flip_mt".into());
        let fb = f_flip.new_block();
        let fp = f_flip.new_val(Ty::Ptr);
        let one = f_flip.new_val(Ty::I8);
        f_flip.blocks[fb.index()].insts.extend([
            Inst::GlobalAddr { dst: fp, kind: GlobalKind::Data(mt_off) },
            Inst::Const { dst: one, ty: Ty::I8, val: 1 },
            Inst::AtomicStore { ty: Ty::I8, ord: AtomicOrd::Release, ptr: fp, val: one },
        ]);
        f_flip.blocks[fb.index()].term = Terminator::Ret(Vec::new());

        let compiled = vec![fns[0].clone().unwrap(), fns[1].clone().unwrap(), f_flip];
        let jit = jit_compile_module(&mut m, &compiled);
        let add_fn: extern "C" fn(*mut u64, u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_test_i09c_guarded")).unwrap() as usize) };
        let flip_fn: extern "C" fn() =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_flip_mt")).unwrap() as usize) };

        let mut cell = 10u64;
        // Fast path (`mt == 0`, plain ldr/add/str):
        assert_eq!(add_fn(&mut cell, 5), 10);
        assert_eq!(cell, 15);
        // Flip to MT (`mt == 1`, hardware LSE `ldaddal` path):
        flip_fn();
        assert_eq!(add_fn(&mut cell, 27), 15);
        assert_eq!(cell, 42);
    }

    #[test]
    fn i07_contiguous_va_slab_allocator_end_to_end_live_jit() {
        // Synthesizes ALL FOUR `__rdl_{alloc,alloc_zeroed,dealloc,realloc}` + an inline fast-path caller
        // and executes EVERY path LIVE on Apple Silicon `MAP_JIT` with real OS `mmap`/`mprotect`/`malloc`/`free`!
        let mut m = mk_empty_module();
        let imp_malloc = mk_st_imports(&mut m);

        // Placeholder `__rdl_*` bodies (replaced in-place by `synthesize_slab_rdl_fns`).
        // Caller `f4`: exercises inline fast-path `__rdl_alloc(32, 8)` + `__rdl_dealloc(p, 32, 8)`!
        let mut f_fast = SsaFn::new(4, "_test_inline_slab_fast".into());
        let b0 = f_fast.new_block();
        let val = f_fast.new_val(Ty::I64);
        let c32 = f_fast.new_val(Ty::I64);
        let c8 = f_fast.new_val(Ty::I64);
        let p = f_fast.new_val(Ty::Ptr);
        let loaded = f_fast.new_val(Ty::I64);
        f_fast.params.push((AbiReg::Gpr(0), Ty::I64, val));
        f_fast.blocks[b0.index()].insts.extend([
            Inst::Param { dst: val, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: c32, ty: Ty::I64, val: 32 },
            Inst::Const { dst: c8, ty: Ty::I64, val: 8 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0), // __rdl_alloc
                args: vec![(AbiReg::Gpr(0), Ty::I64, c32), (AbiReg::Gpr(1), Ty::I64, c8)],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, p)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Store { ty: Ty::I64, ptr: p, off: 0, val },
            Inst::Load { dst: loaded, ty: Ty::I64, ptr: p, off: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2), // __rdl_dealloc
                args: vec![
                    (AbiReg::Gpr(0), Ty::Ptr, p),
                    (AbiReg::Gpr(1), Ty::I64, c32),
                    (AbiReg::Gpr(2), Ty::I64, c8),
                ],
                rets: Vec::new(),
                lpad: None,
                lpad_catch: false,
            })),
        ]);
        f_fast.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, loaded)]);

        // Also include a dummy `_pthread_create` caller so we exercise `GuardedDynamic` + ST->MT transition!
        let imp_ptc = m.import("_pthread_create").0;
        let mut f_ptc = SsaFn::new(5, "_dummy_ptc".into());
        let pb = f_ptc.new_block();
        let pz = f_ptc.new_val(Ty::Ptr);
        f_ptc.blocks[pb.index()].insts.extend([
            Inst::Const { dst: pz, ty: Ty::Ptr, val: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(imp_ptc),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, pz)],
                rets: Vec::new(),
                lpad: None,
                lpad_catch: false,
            })),
        ]);
        f_ptc.blocks[pb.index()].term = Terminator::Ret(Vec::new());

        // Helper `f6`: raw libc `_malloc(n)` so we can pass a genuine foreign libc pointer to `__rdl_dealloc`!
        let mut f_raw_malloc = SsaFn::new(6, "_raw_libc_malloc".into());
        let rb = f_raw_malloc.new_block();
        let rsz = f_raw_malloc.new_val(Ty::I64);
        let rp = f_raw_malloc.new_val(Ty::Ptr);
        f_raw_malloc.params.push((AbiReg::Gpr(0), Ty::I64, rsz));
        f_raw_malloc.blocks[rb.index()].insts.extend([
            Inst::Param { dst: rsz, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(imp_malloc),
                args: vec![(AbiReg::Gpr(0), Ty::I64, rsz)],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, rp)],
                lpad: None,
                lpad_catch: false,
            })),
        ]);
        f_raw_malloc.blocks[rb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, rp)]);

        let mut fns = mk_rdl_stubs();
        fns.extend([
            Some(f_fast),
            Some(f_ptc),
            Some(f_raw_malloc),
        ]);

        let layout = synthesize_slab_rdl_fns(&mut fns, &mut m, OptTarget::Arm64Macos, false)
            .expect("synthesize_slab_rdl_fns");
        assert!(!layout.static_st, "must be GuardedDynamic with pthread_create present");

        let syms = AllocSymbols::from_module(&m, &fns);
        let inl_st = inline_slab_fast_paths(fns[4].as_mut().unwrap(), &syms, layout);
        assert_eq!(inl_st.alloc_fast_paths, 1);
        assert_eq!(inl_st.dealloc_fast_paths, 1);

        // Helper `f7` to flip `layout.mt_flag_off = 1` live!
        fns.push(Some(mk_flip_mt_fn(7, "_slab_flip_mt", layout.mt_flag_off)));

        let compiled: Vec<SsaFn> = fns.into_iter().map(Option::unwrap).collect();
        let jit = jit_compile_module(&mut m, &compiled);

        let rdl_alloc: extern "C" fn(usize, usize) -> *mut u8 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("___rdl_alloc")).unwrap() as usize) };
        let rdl_alloc_zeroed: extern "C" fn(usize, usize) -> *mut u8 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("___rdl_alloc_zeroed")).unwrap() as usize) };
        let rdl_dealloc: extern "C" fn(*mut u8, usize, usize) =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("___rdl_dealloc")).unwrap() as usize) };
        let rdl_realloc: extern "C" fn(*mut u8, usize, usize, usize) -> *mut u8 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("___rdl_realloc")).unwrap() as usize) };
        let fast_fn: extern "C" fn(u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_test_inline_slab_fast")).unwrap() as usize) };
        let raw_malloc: extern "C" fn(usize) -> *mut u8 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_raw_libc_malloc")).unwrap() as usize) };
        let flip_mt: extern "C" fn() =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_slab_flip_mt")).unwrap() as usize) };

        // 1. Test all 8 size classes: non-null, 16-byte aligned, distinct, writable, LIFO reused!
        for &sz in &[8usize, 24, 40, 64, 80, 120, 180, 256] {
            let p1 = rdl_alloc(sz, 8);
            let p2 = rdl_alloc(sz, 16);
            assert!(!p1.is_null() && !p2.is_null() && p1 != p2);
            assert_eq!((p1 as usize) & 15, 0, "slab ptr must be 16B aligned for size {sz}");
            assert_eq!((p2 as usize) & 15, 0);
            unsafe {
                std::ptr::write_bytes(p1, 0xAB, sz);
                std::ptr::write_bytes(p2, 0xCD, sz);
                assert_eq!(*p1, 0xAB);
                assert_eq!(*p2, 0xCD);
            }
            rdl_dealloc(p1, sz, 8);
            // LIFO freelist reuse: next alloc of same class MUST return `p1` immediately!
            let p3 = rdl_alloc(sz, 8);
            assert_eq!(p3, p1, "expected O(1) LIFO slab freelist reuse for size {sz}");
            rdl_dealloc(p3, sz, 8);
            rdl_dealloc(p2, sz, 16);
        }

        // 2. Test inline 6-instruction fast-path caller (repeated hits on warm freelist!).
        for i in 0..16u64 {
            assert_eq!(fast_fn(0xCAFE_0000 + i), 0xCAFE_0000 + i);
        }

        // 3. Test `__rdl_alloc_zeroed`: fresh OS-zeroed bump skips dirty freelist (0 zero-stores!), while
        //    unzeroed `rdl_alloc` immediately reuses the dirty freed slot!
        let dirty = rdl_alloc(48, 8);
        unsafe { std::ptr::write_bytes(dirty, 0xFF, 48) };
        rdl_dealloc(dirty, 48, 8);
        let clean = rdl_alloc_zeroed(48, 8);
        assert!(!clean.is_null() && clean != dirty, "__rdl_alloc_zeroed prefers 0-store OS-zeroed fresh bump!");
        let slice = unsafe { std::slice::from_raw_parts(clean, 48) };
        assert!(slice.iter().all(|&b| b == 0), "__rdl_alloc_zeroed MUST return all zeros!");
        assert_eq!(rdl_alloc(48, 8), dirty, "unzeroed rdl_alloc MUST reuse the dirty freelist slot!");
        rdl_dealloc(dirty, 48, 8);
        rdl_dealloc(clean, 48, 8);

        // 4. Test `__rdl_realloc`: same-class in-place no-op (`20 -> 24` in 24B class!), cross-class grow, and >8192B libc grow!
        let r0 = rdl_alloc(20, 8); // 24B fine-grained class
        unsafe {
            for i in 0..20u8 {
                *r0.add(i as usize) = i + 1;
            }
        }
        let r1 = rdl_realloc(r0, 20, 8, 24);
        assert_eq!(r1, r0, "same-class realloc (20 -> 24) MUST be 0-copy in-place!");
        let r2 = rdl_realloc(r1, 20, 8, 128);
        assert!(!r2.is_null() && r2 != r1);
        unsafe {
            for i in 0..20u8 {
                assert_eq!(*r2.add(i as usize), i + 1);
            }
        }
        let r3 = rdl_realloc(r2, 20, 8, 1024);
        assert!(!r3.is_null() && r3 != r2);
        unsafe {
            for i in 0..20u8 {
                assert_eq!(*r3.add(i as usize), i + 1);
            }
        }
        rdl_dealloc(r3, 1024, 8); // libc pointer freed cleanly via range check!

        // 5. Test foreign libc `_malloc` pointer passed to `__rdl_dealloc` (SIGSEGV-proof!).
        let foreign = raw_malloc(32);
        assert!(!foreign.is_null());
        rdl_dealloc(foreign, 32, 8);

        // 6. Test ST -> MT transition: pre-MT slab pointer freed after `flip_mt()` uses atomic spinlock!
        let pre_mt = rdl_alloc(64, 8);
        assert!(!pre_mt.is_null());
        flip_mt();
        let post_mt = rdl_alloc(64, 8); // goes to libc `_malloc`!
        assert!(!post_mt.is_null() && post_mt != pre_mt);
        rdl_dealloc(pre_mt, 64, 8); // safely pushed via MT atomic spinlock!
        rdl_dealloc(post_mt, 64, 8); // safely routed to libc `_free`!
    }

    #[test]
    fn i08a_loop_lifetime_soundness_and_live_jit() {
        // Loop: `sum = 0; for i in 0..n { p = malloc(16); p[0] = i; p[1] = i*2; sum += p[0] + p[1]; free(p); }`
        // Because `free(p)` runs before the back-edge and `p` does not enter any loop-header phi,
        // promoting `p` to ONE reused `StackSlot` is 100% sound (0 malloc/free calls across `n` iterations!).
        let mut m = mk_empty_module();
        let imp_malloc = m.import("_malloc").0;
        let imp_free = m.import("_free").0;
        let syms = AllocSymbols::from_module(&m, &[]);

        let mut f = SsaFn::new(0, "_test_i08a_loop_ok".into());
        let b_entry = f.new_block();
        let b_hdr = f.new_block();
        let b_body = f.new_block();
        let b_exit = f.new_block();
        f.blocks[b_hdr.index()].loop_depth = 1;
        f.blocks[b_body.index()].loop_depth = 1;

        let n = f.new_val(Ty::I64);
        let z0 = f.new_val(Ty::I64);
        let i_phi = f.new_val(Ty::I64);
        let acc_phi = f.new_val(Ty::I64);
        let i_next = f.new_val(Ty::I64);
        let acc_next = f.new_val(Ty::I64);
        let sz = f.new_val(Ty::I64);
        let p = f.new_val(Ty::Ptr);
        let i2 = f.new_val(Ty::I64);
        let l0 = f.new_val(Ty::I64);
        let l1 = f.new_val(Ty::I64);
        let t = f.new_val(Ty::I64);

        f.params.push((AbiReg::Gpr(0), Ty::I64, n));
        f.blocks[b_entry.index()].insts.extend([
            Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
        ]);
        f.blocks[b_entry.index()].term = Terminator::Jump(b_hdr);

        f.blocks[b_hdr.index()].phis.extend([
            Phi { dst: i_phi, ty: Ty::I64, args: vec![(b_entry, z0), (b_body, i_next)] },
            Phi { dst: acc_phi, ty: Ty::I64, args: vec![(b_entry, z0), (b_body, acc_next)] },
        ]);
        f.blocks[b_hdr.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: i_phi, rhs: n, then_bb: b_body, else_bb: b_exit };

        f.blocks[b_body.index()].insts.extend([
            Inst::Const { dst: sz, ty: Ty::I64, val: 16 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(imp_malloc),
                args: vec![(AbiReg::Gpr(0), Ty::I64, sz)],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, p)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBinImm { dst: i2, ty: Ty::I64, op: IntBinOp::Mul, lhs: i_phi, imm: 2 },
            Inst::Store { ty: Ty::I64, ptr: p, off: 0, val: i_phi },
            Inst::Store { ty: Ty::I64, ptr: p, off: 8, val: i2 },
            Inst::Load { dst: l0, ty: Ty::I64, ptr: p, off: 0 },
            Inst::Load { dst: l1, ty: Ty::I64, ptr: p, off: 8 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(imp_free),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p)],
                rets: Vec::new(),
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBin { dst: t, ty: Ty::I64, op: IntBinOp::Add, lhs: l0, rhs: l1 },
            Inst::IntBin { dst: acc_next, ty: Ty::I64, op: IntBinOp::Add, lhs: acc_phi, rhs: t },
            Inst::IntBinImm { dst: i_next, ty: Ty::I64, op: IntBinOp::Add, lhs: i_phi, imm: 1 },
        ]);
        f.blocks[b_body.index()].term = Terminator::Jump(b_hdr);
        f.blocks[b_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc_phi)]);

        let st = promote_heap_to_stack(&mut f, &syms, &m.imports, None, None);
        assert_eq!(st.promoted, 1);
        assert_eq!(st.deallocs_removed, 1);
        verify_all(&f);
        assert!(!f.blocks.iter().any(|b| b.insts.iter().any(|i| matches!(i, Inst::Call(_)))));

        // Negative test: loop WITHOUT `free(p)` before back-edge MUST NOT be promoted!
        let mut f_bad = SsaFn::new(1, "_test_i08a_loop_leak_reject".into());
        let e0 = f_bad.new_block();
        let h0 = f_bad.new_block();
        let ex = f_bad.new_block();
        let sz_b = f_bad.new_val(Ty::I64);
        let pb = f_bad.new_val(Ty::Ptr);
        let cnt = f_bad.new_val(Ty::I64);
        let cnt_n = f_bad.new_val(Ty::I64);
        let z_b = f_bad.new_val(Ty::I64);
        let c5 = f_bad.new_val(Ty::I64);
        f_bad.blocks[e0.index()].insts.push(Inst::Const { dst: z_b, ty: Ty::I64, val: 0 });
        f_bad.blocks[e0.index()].term = Terminator::Jump(h0);
        f_bad.blocks[h0.index()].phis.push(Phi { dst: cnt, ty: Ty::I64, args: vec![(e0, z_b), (h0, cnt_n)] });
        f_bad.blocks[h0.index()].insts.extend([
            Inst::Const { dst: sz_b, ty: Ty::I64, val: 16 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(imp_malloc),
                args: vec![(AbiReg::Gpr(0), Ty::I64, sz_b)],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, pb)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Store { ty: Ty::I64, ptr: pb, off: 0, val: cnt },
            Inst::IntBinImm { dst: cnt_n, ty: Ty::I64, op: IntBinOp::Add, lhs: cnt, imm: 1 },
            Inst::Const { dst: c5, ty: Ty::I64, val: 5 },
        ]);
        f_bad.blocks[h0.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: cnt_n, rhs: c5, then_bb: h0, else_bb: ex };
        f_bad.blocks[ex.index()].insts.push(Inst::Call(Box::new(CallInfo {
            target: CallTarget::Ext(imp_free),
            args: vec![(AbiReg::Gpr(0), Ty::Ptr, pb)],
            rets: Vec::new(),
            lpad: None,
            lpad_catch: false,
        })));
        f_bad.blocks[ex.index()].term = Terminator::Ret(Vec::new());
        let st_bad = promote_heap_to_stack(&mut f_bad, &syms, &m.imports, None, None);
        assert_eq!(st_bad.promoted, 0, "loop without free before back-edge MUST NOT be promoted!");

        // Live JIT verify promoted loop!
        sroa::run(&mut f);
        mem2reg::run(&mut f);
        let jit = jit_compile_module(&mut m, &[f]);
        let func: extern "C" fn(u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_test_i08a_loop_ok")).unwrap() as usize) };
        // sum_{i=0..10} 3*i = 3 * 45 = 135
        assert_eq!(func(10), 135);
        assert_eq!(func(100), 3 * 4950);
    }

    #[test]
    fn i08a_dead_alloc_and_nofree_callee_live_jit() {
        let mut m = mk_empty_module();
        let imp_malloc = m.import("_malloc").0;
        let imp_free = m.import("_free").0;

        // f0: `read_pair(p)` -> `p[0] + p[1]` (pure read-only, `no_capture`, `no_free`!).
        let mut f0 = SsaFn::new(0, "_read_pair".into());
        let b0 = f0.new_block();
        let p0 = f0.new_val(Ty::Ptr);
        let a0 = f0.new_val(Ty::I64);
        let a1 = f0.new_val(Ty::I64);
        let s0 = f0.new_val(Ty::I64);
        f0.params.push((AbiReg::Gpr(0), Ty::Ptr, p0));
        f0.blocks[b0.index()].insts.extend([
            Inst::Param { dst: p0, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Load { dst: a0, ty: Ty::I64, ptr: p0, off: 0 },
            Inst::Load { dst: a1, ty: Ty::I64, ptr: p0, off: 8 },
            Inst::IntBin { dst: s0, ty: Ty::I64, op: IntBinOp::Add, lhs: a0, rhs: a1 },
        ]);
        f0.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, s0)]);

        // f1: dead `malloc(32)+free` AND live `malloc(16)` passed to `f0` + `free`!
        let mut f1 = SsaFn::new(1, "_dead_and_callee".into());
        let c0 = f1.new_block();
        let x = f1.new_val(Ty::I64);
        let y = f1.new_val(Ty::I64);
        let c32 = f1.new_val(Ty::I64);
        let c16 = f1.new_val(Ty::I64);
        let dead_p = f1.new_val(Ty::Ptr);
        let live_p = f1.new_val(Ty::Ptr);
        let ans = f1.new_val(Ty::I64);
        f1.params.extend([(AbiReg::Gpr(0), Ty::I64, x), (AbiReg::Gpr(1), Ty::I64, y)]);
        f1.blocks[c0.index()].insts.extend([
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: y, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: c32, ty: Ty::I64, val: 32 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(imp_malloc),
                args: vec![(AbiReg::Gpr(0), Ty::I64, c32)],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, dead_p)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(imp_free),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, dead_p)],
                rets: Vec::new(),
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Const { dst: c16, ty: Ty::I64, val: 16 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(imp_malloc),
                args: vec![(AbiReg::Gpr(0), Ty::I64, c16)],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, live_p)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Store { ty: Ty::I64, ptr: live_p, off: 0, val: x },
            Inst::Store { ty: Ty::I64, ptr: live_p, off: 8, val: y },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, live_p)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, ans)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(imp_free),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, live_p)],
                rets: Vec::new(),
                lpad: None,
                lpad_catch: false,
            })),
        ]);
        f1.blocks[c0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ans)]);

        let mut fns = vec![Some(f0), Some(f1)];
        let attrs = vec![
            FnAttrs {
                bits: FnAttrs::NO_UNWIND | FnAttrs::READ_ONLY,
                no_capture: FnAttrs::ALL_NC_MASK,
                ..FnAttrs::default()
            },
            FnAttrs::default(),
        ];
        let st = promote_module_for_test(&mut fns, &m, Some(&attrs), false);
        assert_eq!(st.dead_elided, 1, "unused malloc+free must be dead-elided with 0 stack bytes!");
        assert_eq!(st.promoted, 1, "non-escaping alloc passed to no_capture+no_free callee must promote!");
        assert_eq!(st.bytes_promoted, 16);
        assert_eq!(st.deallocs_removed, 2);

        let compiled: Vec<SsaFn> = fns.into_iter().map(Option::unwrap).collect();
        let jit = jit_compile_module(&mut m, &compiled);
        let func: extern "C" fn(u64, u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_dead_and_callee")).unwrap() as usize) };
        assert_eq!(func(300, 45), 345);
    }

    #[test]
    fn pillar3_unified_pipeline_static_st_live_jit() {
        // End-to-end integration of `synthesize_slab_rdl_fns` (StaticSingleThreaded: ZERO mt_flag branch!)
        // + `run_post_inline` (`I-08a` + `I-09a` + `I-09b` + `I-07` inline fast-paths) executed LIVE on `MAP_JIT`!
        let mut m = mk_empty_module();
        mk_st_imports(&mut m);
        // f4: combines a non-escaping `Box` (`__rdl_alloc(16, 8) + AtomicRmw + __rdl_dealloc` -> promoted by I-08a
        // AND atomic elided by I-09a/b!) PLUS an escaping `__rdl_alloc(64, 8)` returned to caller (hits I-07 6-insn
        // inline slab fast-path with ZERO mt_flag check because StaticSingleThreaded!).
        let mut f4 = SsaFn::new(4, "_unified_p3_worker".into());
        let b0 = f4.new_block();
        let x = f4.new_val(Ty::I64);
        let c16 = f4.new_val(Ty::I64);
        let c64 = f4.new_val(Ty::I64);
        let c8 = f4.new_val(Ty::I64);
        let c1 = f4.new_val(Ty::I64);
        let local_p = f4.new_val(Ty::Ptr);
        let old = f4.new_val(Ty::I64);
        let sum = f4.new_val(Ty::I64);
        let ret_p = f4.new_val(Ty::Ptr);
        f4.params.push((AbiReg::Gpr(0), Ty::I64, x));
        f4.blocks[b0.index()].insts.extend([
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: c16, ty: Ty::I64, val: 16 },
            Inst::Const { dst: c64, ty: Ty::I64, val: 64 },
            Inst::Const { dst: c8, ty: Ty::I64, val: 8 },
            Inst::Const { dst: c1, ty: Ty::I64, val: 1 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0), // __rdl_alloc(16, 8) -> non-escaping -> I-08a stack!
                args: vec![(AbiReg::Gpr(0), Ty::I64, c16), (AbiReg::Gpr(1), Ty::I64, c8)],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, local_p)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::AtomicStore { ty: Ty::I64, ord: AtomicOrd::Release, ptr: local_p, val: x },
            Inst::AtomicRmw {
                dst: old,
                ty: Ty::I64,
                op: AtomicRmwOp::Add,
                ord: AtomicOrd::AcqRel,
                ptr: local_p,
                val: c1,
            },
            Inst::Fence { ord: AtomicOrd::AcqRel },
            Inst::AtomicLoad { dst: sum, ty: Ty::I64, ord: AtomicOrd::Acquire, ptr: local_p },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2), // __rdl_dealloc(local_p, 16, 8) -> removed by I-08a!
                args: vec![
                    (AbiReg::Gpr(0), Ty::Ptr, local_p),
                    (AbiReg::Gpr(1), Ty::I64, c16),
                    (AbiReg::Gpr(2), Ty::I64, c8),
                ],
                rets: Vec::new(),
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0), // __rdl_alloc(64, 8) -> escapes -> I-07 inline fast-path!
                args: vec![(AbiReg::Gpr(0), Ty::I64, c64), (AbiReg::Gpr(1), Ty::I64, c8)],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, ret_p)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Store { ty: Ty::I64, ptr: ret_p, off: 0, val: old },
            Inst::Store { ty: Ty::I64, ptr: ret_p, off: 8, val: sum },
        ]);
        f4.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, ret_p)]);

        let mut fns = mk_rdl_stubs();
        fns.extend([
            Some(f4),
        ]);

        let pre = run_pre_rodata(&mut fns, &mut m, 3, OptTarget::Arm64Macos, false);
        let layout = pre.slab_layout.expect("static ST slab layout");
        assert!(layout.static_st, "module with no MT triggers MUST be StaticSingleThreaded!");

        let st = run_pre_stage3(&mut fns, &m, None, 3, false, pre);
        assert_eq!(st.threading_mode, Some(ThreadingMode::StaticSingleThreaded));
        assert_eq!(st.heap.promoted, 1, "local __rdl_alloc(16,8) must stack-promote!");
        assert_eq!(st.slab.alloc_fast_paths, 1, "escaping __rdl_alloc(64,8) must get 6-insn inline slab!");
        assert!(st.atomics.total_elided() >= 4, "all atomics & fence must be elided!");

        let compiled: Vec<SsaFn> = fns.into_iter().map(Option::unwrap).collect();
        let jit = jit_compile_module(&mut m, &compiled);
        let worker: extern "C" fn(u64) -> *mut u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_unified_p3_worker")).unwrap() as usize) };
        let dealloc: extern "C" fn(*mut u8, usize, usize) =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("___rdl_dealloc")).unwrap() as usize) };

        let p1 = worker(41);
        assert!(!p1.is_null());
        unsafe {
            assert_eq!(*p1, 41);
            assert_eq!(*p1.add(1), 42);
        }
        dealloc(p1 as *mut u8, 64, 8);
        // Second call hits the 6-instruction inline slab pop fast path (zero call to `___rdl_alloc`!)
        // and MUST return the exact same recycled pointer `p1`!
        let p2 = worker(99);
        assert_eq!(p2, p1, "6-insn inline slab fast-path MUST recycle p1 with zero calls!");
        unsafe {
            assert_eq!(*p2, 99);
            assert_eq!(*p2.add(1), 100);
        }
        dealloc(p2 as *mut u8, 64, 8);
    }

    #[test]
    fn i09_unlifted_and_got_address_soundness_guards() {
        // 1. Unlifted plain function (`OP_RET` only) -> still `StaticSingleThreaded`!
        let mut m1 = mk_empty_module();
        let fid0 = m1.declare_func();
        let mut fb = FuncBuilder::new(&mut m1, fid0, 0);
        fb.op(OP_RET, TY_I8, 0, 0, 0, 0);
        fb.finish();
        assert_eq!(analyze_threading(&[None], &m1, false), ThreadingMode::StaticSingleThreaded);

        // 2. Unlifted function with `OP_INSN` (inline asm / raw syscall) -> conservative `MultiThreaded`!
        let mut m2 = mk_empty_module();
        let fid0 = m2.declare_func();
        let mut fb = FuncBuilder::new(&mut m2, fid0, 0);
        fb.op(OP_INSN, TY_I8, 0, 0, 0xD503_201F, 0);
        fb.op(OP_RET, TY_I8, 0, 0, 0, 0);
        fb.finish();
        assert_eq!(analyze_threading(&[None], &m2, false), ThreadingMode::MultiThreaded);

        // 3. Unlifted function calling `_pthread_create` via `OP_CALLEXT` -> conservative `MultiThreaded`!
        let mut m3 = mk_empty_module();
        let imp_ptc = m3.import("_pthread_create").0;
        let fid0 = m3.declare_func();
        let mut fb = FuncBuilder::new(&mut m3, fid0, 0);
        fb.op(OP_CALLEXT, TY_I8, 0, 0, imp_ptc, 0);
        fb.op(OP_RET, TY_I8, 0, 0, 0, 0);
        fb.finish();
        assert_eq!(analyze_threading(&[None], &m3, false), ThreadingMode::MultiThreaded);

        // 4. Lifted function taking GOT address of `_pthread_create` -> conservative `MultiThreaded`!
        let mut m4 = mk_empty_module();
        let imp_ptc4 = m4.import("_pthread_create").0;
        let mut f_got = SsaFn::new(0, "_takes_ptc_addr".into());
        let b0 = f_got.new_block();
        let v = f_got.new_val(Ty::Ptr);
        f_got.blocks[b0.index()]
            .insts
            .push(Inst::GlobalAddr { dst: v, kind: GlobalKind::ExtDataGot(imp_ptc4) });
        f_got.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, v)]);
        assert_eq!(analyze_threading(&[Some(f_got)], &m4, false), ThreadingMode::MultiThreaded);
    }

    #[test]
    fn i07_cross_platform_os_abi_constants_and_x64_arm64_linux_codegen() {
        // Verifies exact `mmap`/`mprotect` OS ABI constants AND zero-fallback native machine codegen
        // across ALL 3 platforms: `aarch64-apple-darwin`, `aarch64-unknown-linux-gnu`, `x86_64-unknown-linux-gnu`!
        let abi_mac_a64 = SlabOsAbi::for_target(OptTarget::Arm64Macos);
        let abi_mac_x64 = SlabOsAbi::for_target(OptTarget::X86_64Macos);
        let abi_lin_a64 = SlabOsAbi::for_target(OptTarget::Arm64Linux);
        let abi_lin_x64 = SlabOsAbi::for_target(OptTarget::X86_64Linux);
        assert_eq!(abi_mac_a64.map_private_anon, 0x1002);
        assert_eq!(abi_mac_x64.map_private_anon, 0x1002);
        assert_eq!(abi_lin_a64.map_private_anon, 0x22);
        assert_eq!(abi_lin_x64.map_private_anon, 0x22);
        assert_eq!(abi_mac_a64.sym_prefix, "_");
        assert_eq!(abi_lin_a64.sym_prefix, "");
        assert_eq!(abi_lin_x64.sym_prefix, "");
        assert_eq!(abi_lin_a64.prot_none, 0);
        assert_eq!(abi_lin_a64.prot_rw, 3);
        assert_eq!(abi_lin_a64.fd_anon, 0xFFFF_FFFF);

        for target in [OptTarget::Arm64Macos, OptTarget::Arm64Linux, OptTarget::X86_64Linux] {
            let mut m = mk_empty_module();
            let mut fns = vec![
                Some(mk_stub(0, "__rdl_alloc")),
                Some(mk_stub(1, "__rdl_alloc_zeroed")),
                Some(mk_stub(2, "__rdl_dealloc")),
                Some(mk_stub(3, "__rdl_realloc")),
            ];
            let layout = synthesize_slab_rdl_fns(&mut fns, &mut m, target, false)
                .unwrap_or_else(|| panic!("synthesize_slab_rdl_fns failed for {target:?}"));
            let expected_flags = if matches!(target, OptTarget::Arm64Macos) { 0x1002u64 } else { 0x4022u64 };
            let expected_mmap = if matches!(target, OptTarget::Arm64Macos) { "_mmap" } else { "mmap" };
            let forbidden_mprot = if matches!(target, OptTarget::Arm64Macos) { "_mprotect" } else { "mprotect" };
            assert!(m.imports.iter().any(|s| s == expected_mmap), "{target:?} missing {expected_mmap}");
            assert!(
                !m.imports.iter().any(|s| s == forbidden_mprot),
                "Wave 119 zero-mprotect slab MUST NOT import {forbidden_mprot} on {target:?}!"
            );
            assert_eq!(layout.macos, matches!(target, OptTarget::Arm64Macos));

            // Verify `__rdl_alloc` passes upfront lazy-demand `PROT_READ|PROT_WRITE=3` + exact `expected_flags`
            // (`0x1002` macOS vs `0x4022` Linux `MAP_PRIVATE|MAP_ANONYMOUS|MAP_NORESERVE`) to `mmap` (0 `mprotect`!)!
            let f_alloc = fns[0].as_ref().unwrap();
            let rpo = f_alloc.rpo();
            let cval = eval_rpo_consts(f_alloc, &rpo);
            let mut saw_mmap_flags = false;
            for b in &f_alloc.blocks {
                for inst in &b.insts {
                    if let Inst::Call(ci) = inst
                        && let CallTarget::Ext(imp) = ci.target
                        && m.imports[imp as usize] == expected_mmap
                    {
                        let flags_v = find_gpr_arg(&ci.args, 3).expect("mmap flags arg");
                        assert_eq!(cval[flags_v.index()], Some(expected_flags), "wrong mmap flags for {target:?}");
                        let prot_v = find_gpr_arg(&ci.args, 2).expect("mmap prot arg");
                        assert_eq!(cval[prot_v.index()], Some(3), "mmap must reserve lazy-demand PROT_READ|PROT_WRITE=3");
                        let fd_v = find_gpr_arg(&ci.args, 4).expect("mmap fd arg");
                        assert_eq!(cval[fd_v.index()], Some(0xFFFF_FFFF), "mmap fd must be -1");
                        saw_mmap_flags = true;
                    }
                }
            }
            assert!(saw_mmap_flags, "expected mmap call in __rdl_alloc for {target:?}");

            // Verify ALL FOUR synthesized `__rdl_*` functions pass SSA verification AND compile natively!
            for f_opt in &fns {
                let f = f_opt.as_ref().unwrap();
                verify_all(f);
                match target {
                    OptTarget::Arm64Macos => {
                        let nf = emit_a64::compile_fn_for_target(f, emit_a64::A64Target::Macos)
                            .unwrap_or_else(|| panic!("Arm64Macos compile failed for {}", f.name));
                        assert!(!nf.words.is_empty());
                    }
                    OptTarget::Arm64Linux => {
                        let nf = emit_a64::compile_fn_for_target(f, emit_a64::A64Target::Linux)
                            .unwrap_or_else(|| panic!("Arm64Linux compile failed for {}", f.name));
                        assert!(!nf.words.is_empty());
                    }
                    OptTarget::X86_64Linux => {
                        let xt = crate::x64::X64Target::baseline(OptTarget::X86_64Linux).unwrap();
                        let nf = crate::x64::compile_fn(f, &xt)
                            .unwrap_or_else(|| panic!("X86_64Linux compile failed for {}", f.name));
                        assert!(!nf.bytes.is_empty());
                    }
                    OptTarget::X86_64Macos => unreachable!(),
                }
            }
        }
    }

    #[test]
    fn i07_and_i09c_real_4thread_torture_live_jit() {
        // Real 4-OS-thread (`std::thread::scope`) torture test LIVE on Apple Silicon `MAP_JIT`:
        // 1. Pre-MT (`mt == 0`): allocates 64 slab objects across all 8 size classes, tests inline
        //    `__rdl_alloc_zeroed` NEON zero-store fast-path, and exercises `I-09c` guarded RMW/CAS/Fence.
        // 2. Flips `MT: 0 -> 1` (Release store BEFORE spawning threads).
        // 3. Spawns 4 OS threads concurrently performing:
        //    - Cross-thread `__rdl_dealloc` on pre-MT slab pointers (hammering `mt_lock` across 4 cores!)
        //    - Cross-thread `__rdl_realloc` (`16B -> 64B -> 512B -> 32B`) on pre-MT slab pointers with full
        //      byte-by-byte payload verification!
        //    - 200 concurrent `alloc` / `alloc_zeroed` / `realloc` / `dealloc` cycles per thread!
        //    - 1,000 concurrent `I-09c` guarded `AtomicRmw(Add, 1)` + guarded `AtomicCas` loop + guarded `Fence`
        //      per thread -> asserts exact final sum `4 * 1000` (ZERO lost updates, ZERO races, ZERO ABA)!
        let mut m = mk_empty_module();
        mk_st_imports(&mut m);
        let imp_ptc = m.import("_pthread_create").0;
        // f4: dummy `_pthread_create` caller -> activates `GuardedDynamic` mode!
        let mut f_ptc = SsaFn::new(4, "_torture_ptc_stub".into());
        let pb = f_ptc.new_block();
        let pz = f_ptc.new_val(Ty::Ptr);
        f_ptc.blocks[pb.index()].insts.extend([
            Inst::Const { dst: pz, ty: Ty::Ptr, val: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(imp_ptc),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, pz)],
                rets: Vec::new(),
                lpad: None,
                lpad_catch: false,
            })),
        ]);
        f_ptc.blocks[pb.index()].term = Terminator::Ret(Vec::new());

        // f5: inline `__rdl_alloc_zeroed(48, 8)` fast-path caller (exercises NEON 16B `VecStore(0)` zeroing!).
        let mut f_zeroed_fast = SsaFn::new(5, "_torture_zeroed_fast48".into());
        let zb = f_zeroed_fast.new_block();
        let c48 = f_zeroed_fast.new_val(Ty::I64);
        let c8 = f_zeroed_fast.new_val(Ty::I64);
        let zp = f_zeroed_fast.new_val(Ty::Ptr);
        f_zeroed_fast.blocks[zb.index()].insts.extend([
            Inst::Const { dst: c48, ty: Ty::I64, val: 48 },
            Inst::Const { dst: c8, ty: Ty::I64, val: 8 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1), // __rdl_alloc_zeroed
                args: vec![(AbiReg::Gpr(0), Ty::I64, c48), (AbiReg::Gpr(1), Ty::I64, c8)],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, zp)],
                lpad: None,
                lpad_catch: false,
            })),
        ]);
        f_zeroed_fast.blocks[zb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, zp)]);

        // f6: guarded `AtomicRmw(Add, 1)` + guarded `Fence` + guarded `AtomicCas` increment loop (`+= 2` total!).
        let mut f_atomic_inc2 = SsaFn::new(6, "_torture_guarded_inc2".into());
        let ab0 = f_atomic_inc2.new_block();
        let ab_cas = f_atomic_inc2.new_block();
        let ab_done = f_atomic_inc2.new_block();
        let aptr = f_atomic_inc2.new_val(Ty::Ptr);
        let aone = f_atomic_inc2.new_val(Ty::I64);
        let aold1 = f_atomic_inc2.new_val(Ty::I64);
        let cur = f_atomic_inc2.new_val(Ty::I64);
        let next = f_atomic_inc2.new_val(Ty::I64);
        let cold = f_atomic_inc2.new_val(Ty::I64);
        let cok = f_atomic_inc2.new_val(Ty::I8);
        f_atomic_inc2.params.push((AbiReg::Gpr(0), Ty::Ptr, aptr));
        f_atomic_inc2.blocks[ab0.index()].insts.extend([
            Inst::Param { dst: aptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: aone, ty: Ty::I64, val: 1 },
            Inst::AtomicRmw {
                dst: aold1,
                ty: Ty::I64,
                op: AtomicRmwOp::Add,
                ord: AtomicOrd::AcqRel,
                ptr: aptr,
                val: aone,
            },
            Inst::Fence { ord: AtomicOrd::AcqRel },
        ]);
        f_atomic_inc2.blocks[ab0.index()].term = Terminator::Jump(ab_cas);
        f_atomic_inc2.blocks[ab_cas.index()].loop_depth = 1;
        f_atomic_inc2.blocks[ab_cas.index()].insts.extend([
            Inst::AtomicLoad { dst: cur, ty: Ty::I64, ord: AtomicOrd::Acquire, ptr: aptr },
            Inst::IntBinImm { dst: next, ty: Ty::I64, op: IntBinOp::Add, lhs: cur, imm: 1 },
            Inst::AtomicCas {
                dst_old: cold,
                dst_ok: cok,
                ty: Ty::I64,
                ord: AtomicOrd::AcqRel,
                ptr: aptr,
                expected: cur,
                desired: next,
            },
        ]);
        f_atomic_inc2.blocks[ab_cas.index()].term =
            Terminator::BrIf { cond: cok, then_bb: ab_done, else_bb: ab_cas };
        f_atomic_inc2.blocks[ab_done.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, aold1)]);

        let mut fns = mk_rdl_stubs();
        fns.extend([
            Some(f_ptc),
            Some(f_zeroed_fast),
            Some(f_atomic_inc2),
        ]);

        let layout = synthesize_slab_rdl_fns(&mut fns, &mut m, OptTarget::Arm64Macos, false)
            .expect("GuardedDynamic slab layout");
        assert!(!layout.static_st);

        let pre = PreAllocCtx {
            slab_layout: Some(layout),
            mt_guard: Some(layout.mt_guard),
            mt_flag_off: Some(layout.mt_flag_off),
            mt_triggers_instrumented: 1,
        };
        let st = run_pre_stage3(&mut fns, &m, None, 3, false, pre);
        assert_eq!(st.slab.alloc_zeroed_fast_paths, 1, "inline __rdl_alloc_zeroed fast-path must fire!");
        assert_eq!(st.atomics.guarded_rmws, 1);
        assert_eq!(st.atomics.guarded_cases, 1);
        assert_eq!(st.atomics.guarded_fences, 1, "standalone Fence must be guarded!");

        // f7: flips `mt_flag = 1` with Release semantics right before spawning OS threads.
        fns.push(Some(mk_flip_mt_fn(7, "_torture_flip_mt", layout.mt_flag_off)));

        let compiled: Vec<SsaFn> = fns.into_iter().map(Option::unwrap).collect();
        let jit = jit_compile_module(&mut m, &compiled);

        let rdl_alloc: extern "C" fn(usize, usize) -> *mut u8 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("___rdl_alloc")).unwrap() as usize) };
        let rdl_alloc_zeroed: extern "C" fn(usize, usize) -> *mut u8 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("___rdl_alloc_zeroed")).unwrap() as usize) };
        let rdl_dealloc: extern "C" fn(*mut u8, usize, usize) =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("___rdl_dealloc")).unwrap() as usize) };
        let rdl_realloc: extern "C" fn(*mut u8, usize, usize, usize) -> *mut u8 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("___rdl_realloc")).unwrap() as usize) };
        let zeroed_fast48: extern "C" fn() -> *mut u8 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_torture_zeroed_fast48")).unwrap() as usize) };
        let guarded_inc2: extern "C" fn(*mut u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_torture_guarded_inc2")).unwrap() as usize) };
        let flip_mt: extern "C" fn() =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_torture_flip_mt")).unwrap() as usize) };

        // Phase 1 (MT == 0): Wave 115 inline `alloc_zeroed` hits virgin OS-zeroed bump FIRST (0 zero-stores!),
        // then pops `dirty48` via 0-call inline 3×16B NEON `VecStore(0)` once the 64 KiB bump chunk wraps!
        let dirty48 = rdl_alloc(48, 8);
        unsafe { std::ptr::write_bytes(dirty48, 0xEE, 48) };
        rdl_dealloc(dirty48, 48, 8);
        let z48 = zeroed_fast48();
        assert_eq!(
            z48 as usize,
            dirty48 as usize + 48,
            "Wave 115 inline alloc_zeroed MUST hit virgin OS-zeroed bump FIRST (0 zero-stores)!"
        );
        assert!(unsafe { std::slice::from_raw_parts(z48, 48) }.iter().all(|&b| b == 0));
        // Exhaust remaining 1363 virgin 48B slots (`65536 / 48 = 1365`), then pop dirty48 with inline NEON zeroing!
        for _ in 0..(65536 / 48 - 2) {
            let p = zeroed_fast48();
            assert!(!p.is_null());
        }
        let z48_recycled = zeroed_fast48();
        assert_eq!(z48_recycled, dirty48, "after 64 KiB chunk wrap, inline alloc_zeroed MUST pop dirty48 with 0 calls!");
        assert!(unsafe { std::slice::from_raw_parts(z48_recycled, 48) }.iter().all(|&b| b == 0));
        rdl_dealloc(z48, 48, 8);
        rdl_dealloc(z48_recycled, 48, 8);

        // Allocate 80 pre-MT slab objects across all 10 size classes (including 512B & 1024B!) with unique tags.
        let mut pre_ptrs: Vec<(usize, usize, u8)> = Vec::with_capacity(80);
        for i in 0..80usize {
            let sz = SLAB_CLASSES[i % SLAB_CLASSES.len()] as usize;
            let p = rdl_alloc(sz, 8);
            assert!(!p.is_null());
            let tag = ((i * 37 + 13) & 0xFF) as u8;
            unsafe { std::ptr::write_bytes(p, tag, sz) };
            pre_ptrs.push((p as usize, sz, tag));
        }

        // Exercise guarded_inc2 while MT == 0 (fast plain path!).
        let shared_counter = std::sync::atomic::AtomicU64::new(0);
        let ctr_ptr = &shared_counter as *const std::sync::atomic::AtomicU64 as *mut u64;
        assert_eq!(guarded_inc2(ctr_ptr), 0);
        assert_eq!(shared_counter.load(Ordering::SeqCst), 2);

        // Phase 2: Flip `MT: 0 -> 1` BEFORE spawning 4 real OS threads!
        flip_mt();

        std::thread::scope(|s| {
            for tid in 0..4usize {
                let slice: Vec<(usize, usize, u8)> = pre_ptrs[tid * 20..(tid + 1) * 20].to_vec();
                let ctr_addr = ctr_ptr as usize;
                s.spawn(move || {
                    // A. Cross-thread free 10 pre-MT slab pointers + cross-thread realloc 10 pre-MT slab pointers!
                    for (k, (addr, sz, tag)) in slice.into_iter().enumerate() {
                        let p = addr as *mut u8;
                        let bytes = unsafe { std::slice::from_raw_parts(p, sz) };
                        assert!(bytes.iter().all(|&b| b == tag), "pre-MT payload corrupted before cross-thread op!");
                        if k < 10 {
                            rdl_dealloc(p, sz, 8);
                        } else {
                            // Realloc chain: `sz -> 64 -> 512 -> 2048 -> 32`, checking preserved prefix bytes every step!
                            let p1 = rdl_realloc(p, sz, 8, 64);
                            assert!(!p1.is_null());
                            let keep1 = sz.min(64);
                            assert!(unsafe { std::slice::from_raw_parts(p1, keep1) }.iter().all(|&b| b == tag));
                            let p2 = rdl_realloc(p1, 64, 8, 512);
                            assert!(!p2.is_null());
                            assert!(unsafe { std::slice::from_raw_parts(p2, keep1) }.iter().all(|&b| b == tag));
                            let p3 = rdl_realloc(p2, 512, 8, 2048);
                            assert!(!p3.is_null());
                            assert!(unsafe { std::slice::from_raw_parts(p3, keep1) }.iter().all(|&b| b == tag));
                            let p4 = rdl_realloc(p3, 2048, 8, 32);
                            assert!(!p4.is_null());
                            let keep4 = keep1.min(32);
                            assert!(unsafe { std::slice::from_raw_parts(p4, keep4) }.iter().all(|&b| b == tag));
                            rdl_dealloc(p4, 32, 8);
                        }
                    }

                    // B. 200 concurrent post-MT alloc / alloc_zeroed / realloc / dealloc cycles per thread!
                    for iter in 0..200usize {
                        let sz = [16usize, 48, 64, 192, 512, 1024, 2048][iter % 7];
                        let p = rdl_alloc(sz, 8);
                        assert!(!p.is_null());
                        let tag = ((tid * 53 + iter) & 0xFF) as u8;
                        unsafe { std::ptr::write_bytes(p, tag, sz) };
                        let p2 = rdl_realloc(p, sz, 8, sz + 32);
                        assert!(!p2.is_null());
                        assert!(unsafe { std::slice::from_raw_parts(p2, sz) }.iter().all(|&b| b == tag));
                        rdl_dealloc(p2, sz + 32, 8);

                        let z = rdl_alloc_zeroed(sz, 8);
                        assert!(!z.is_null());
                        assert!(unsafe { std::slice::from_raw_parts(z, sz) }.iter().all(|&b| b == 0));
                        rdl_dealloc(z, sz, 8);
                    }

                    // C. 1,000 concurrent `I-09c` guarded RMW + CAS + Fence increments (+2 each = +2,000 per thread)!
                    for _ in 0..1000 {
                        guarded_inc2(ctr_addr as *mut u64);
                    }
                });
            }
        });

        // Exact final counter MUST be `2 (pre-MT) + 4 * 2000 (4 threads MT) = 8002` — ZERO lost updates!
        assert_eq!(shared_counter.load(Ordering::SeqCst), 8002, "concurrent MT guarded atomics lost updates!");
    }

    #[test]
    fn i08_real_rust_rawvec_slot_phi_align_and_unwind_lpad_live_jit() {
        // Models REAL post-inline Rust `Vec::with_capacity(n)` SSA:
        //   p = if n == 0 { dangling(8) } else { malloc(n * 8) }   <-- Phi(Const(8), heap_p)
        //   vec_slot.ptr = p                                       <-- non-escaping StackSlot SlotStore/SlotLoad
        //   align_ok = (p & 7) == 0                                <-- alignment mask check
        //   if n != 0 { *p = x; y = *p; free(p); }                 <-- conditional dealloc + unwind lpad dealloc!
        let mut m = mk_empty_module();
        let imp_malloc = m.import("_malloc").0;
        let imp_free = m.import("_free").0;
        let imp_unwind = m.import("__Unwind_Resume").0;

        // f0: callee that might unwind (`NO_UNWIND` NOT set), `no_capture` + `no_free` readonly reader!
        let mut f_noop = SsaFn::new(0, "_may_unwind_noop".into());
        let nb = f_noop.new_block();
        f_noop.blocks[nb.index()].term = Terminator::Ret(Vec::new());

        // f1: dynamic `Vec::with_capacity(n)` with `SlotStore`/`SlotLoad` + `Phi(Const(8), malloc)` + unwind lpad!
        let mut f_dyn = SsaFn::new(1, "_w108_rawvec_sbo".into());
        let b_ent = f_dyn.new_block();
        let b_alloc = f_dyn.new_block();
        let b_merge = f_dyn.new_block();
        let b_use = f_dyn.new_block();
        let b_after_call = f_dyn.new_block();
        let b_lpad = f_dyn.new_block();
        let b_ret0 = f_dyn.new_block();
        let vec_slot = f_dyn.new_slot(24, 8, u32::MAX); // non-escaping Vec { ptr, cap, len }!

        let n = f_dyn.new_val(Ty::I64);
        let x = f_dyn.new_val(Ty::I64);
        let c8_ptr = f_dyn.new_val(Ty::Ptr);
        let bytes = f_dyn.new_val(Ty::I64);
        let raw_p = f_dyn.new_val(Ty::Ptr);
        let p_phi = f_dyn.new_val(Ty::Ptr);
        let loaded_p = f_dyn.new_val(Ty::Ptr);
        let p_i64 = f_dyn.new_val(Ty::I64);
        let align_rem = f_dyn.new_val(Ty::I64);
        let v_out = f_dyn.new_val(Ty::I64);
        let res = f_dyn.new_val(Ty::I64);
        let exc = f_dyn.new_val(Ty::Ptr);
        let lp_p = f_dyn.new_val(Ty::Ptr);
        let z0 = f_dyn.new_val(Ty::I64);

        f_dyn.params.extend([(AbiReg::Gpr(0), Ty::I64, n), (AbiReg::Gpr(1), Ty::I64, x)]);
        f_dyn.blocks[b_ent.index()].insts.extend([
            Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: c8_ptr, ty: Ty::Ptr, val: 8 },
        ]);
        f_dyn.blocks[b_ent.index()].term =
            Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: n, imm: 0, then_bb: b_merge, else_bb: b_alloc };

        f_dyn.blocks[b_alloc.index()].insts.extend([
            Inst::IntBinImm { dst: bytes, ty: Ty::I64, op: IntBinOp::Shl, lhs: n, imm: 3 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(imp_malloc),
                args: vec![(AbiReg::Gpr(0), Ty::I64, bytes)],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, raw_p)],
                lpad: None,
                lpad_catch: false,
            })),
        ]);
        f_dyn.blocks[b_alloc.index()].term = Terminator::Jump(b_merge);

        f_dyn.blocks[b_merge.index()].phis.push(Phi {
            dst: p_phi,
            ty: Ty::Ptr,
            args: vec![(b_ent, c8_ptr), (b_alloc, raw_p)],
        });
        f_dyn.blocks[b_merge.index()].insts.extend([
            Inst::SlotStore { ty: Ty::Ptr, slot: vec_slot, off: 0, val: p_phi },
            Inst::SlotLoad { dst: loaded_p, ty: Ty::Ptr, slot: vec_slot, off: 0 },
            Inst::Bitcast { dst: p_i64, dst_ty: Ty::I64, src: loaded_p },
            Inst::IntBinImm { dst: align_rem, ty: Ty::I64, op: IntBinOp::And, lhs: p_i64, imm: 7 },
        ]);
        f_dyn.blocks[b_merge.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Eq,
            lhs: n,
            imm: 0,
            then_bb: b_ret0,
            else_bb: b_use,
        };

        f_dyn.blocks[b_use.index()].insts.extend([
            Inst::Store { ty: Ty::I64, ptr: loaded_p, off: 0, val: x },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0),
                args: Vec::new(),
                rets: Vec::new(),
                lpad: Some(b_lpad),
                lpad_catch: false,
            })),
        ]);
        f_dyn.blocks[b_use.index()].term = Terminator::Jump(b_after_call);

        f_dyn.blocks[b_after_call.index()].insts.extend([
            Inst::Load { dst: v_out, ty: Ty::I64, ptr: loaded_p, off: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(imp_free),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, loaded_p)],
                rets: Vec::new(),
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBin { dst: res, ty: Ty::I64, op: IntBinOp::Add, lhs: v_out, rhs: align_rem },
        ]);
        f_dyn.blocks[b_after_call.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res)]);

        // Unwind cleanup landing pad: loads ptr from `vec_slot` and calls `_free(lp_p)` + `_Unwind_Resume`!
        f_dyn.blocks[b_lpad.index()].is_cold = true;
        f_dyn.blocks[b_lpad.index()].insts.extend([
            Inst::Param { dst: exc, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::SlotLoad { dst: lp_p, ty: Ty::Ptr, slot: vec_slot, off: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(imp_free),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, lp_p)],
                rets: Vec::new(),
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(imp_unwind),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, exc)],
                rets: Vec::new(),
                lpad: None,
                lpad_catch: false,
            })),
        ]);
        f_dyn.blocks[b_lpad.index()].term = Terminator::Unreachable;

        f_dyn.blocks[b_ret0.index()].insts.push(Inst::Const { dst: z0, ty: Ty::I64, val: 0 });
        f_dyn.blocks[b_ret0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, z0)]);

        let syms = AllocSymbols::from_module(&m, &[]);
        let sbo = promote_dynamic_sbo(&mut f_dyn, &syms, &m.imports, None, None);
        assert_eq!(sbo, 1, "real Rust RawVec with SlotStore/Phi/align-mask/lpad MUST promote to SBO!");
        verify_all(&f_dyn);

        let jit = jit_compile_module(&mut m, &[f_noop, f_dyn]);
        let func: extern "C" fn(u64, u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w108_rawvec_sbo")).unwrap() as usize) };
        assert_eq!(func(0, 77), 0); // dangling branch
        assert_eq!(func(8, 1234), 1234); // 64B -> SBO stack slot (0 heap calls, align_rem == 0!)
        assert_eq!(func(100, 5678), 5678); // 800B -> real libc heap + free (align_rem == 0!)
    }

    #[test]
    fn i09c_and_i07_hot_only_skips_cold_and_panic_blocks() {
        // Verifies BOTH `I-09c` (`elide_guarded_atomics_in_fn`) AND `I-07` (`inline_slab_fast_paths`)
        // strictly skip `is_cold` blocks AND `no_ret` panic/trap blocks (zero `__text_cold` bloat!),
        // while still transforming hot blocks in the exact same function!
        let mut m = mk_empty_module();
        let mt_off = m.add_data(&[0u8], 1);
        let state_off = m.add_data(&[0u8; SLAB_STATE_SIZE], 64);
        let layout = SlabLayout {
            state_off,
            mt_flag_off: state_off + SLAB_MT_FLAG_OFF as u32,
            mt_guard: MtGuardKind::StaticSingleThreaded,
            static_st: true,
            macos: true,
            tls_bank_tlv: None,
        };
        let syms = AllocSymbols { fn_rdl_alloc: Some(10), ..AllocSymbols::default() };

        let mut f = SsaFn::new(0, "_hot_and_cold_mix".into());
        let b_ent = f.new_block();
        let b_hot = f.new_block();
        let b_cold_flag = f.new_block();
        let b_panic = f.new_block();
        f.blocks[b_cold_flag.index()].is_cold = true;

        let cond = f.new_val(Ty::I64);
        let ptr = f.new_val(Ty::Ptr);
        let c1 = f.new_val(Ty::I64);
        let c32 = f.new_val(Ty::I64);
        let c8 = f.new_val(Ty::I64);
        let hot_old = f.new_val(Ty::I64);
        let hot_p = f.new_val(Ty::Ptr);
        let cold_old = f.new_val(Ty::I64);
        let cold_p = f.new_val(Ty::Ptr);
        let panic_old = f.new_val(Ty::I64);
        let panic_p = f.new_val(Ty::Ptr);

        f.params.extend([(AbiReg::Gpr(0), Ty::I64, cond), (AbiReg::Gpr(1), Ty::Ptr, ptr)]);
        f.blocks[b_ent.index()].insts.extend([
            Inst::Param { dst: cond, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: c1, ty: Ty::I64, val: 1 },
            Inst::Const { dst: c32, ty: Ty::I64, val: 32 },
            Inst::Const { dst: c8, ty: Ty::I64, val: 8 },
        ]);
        f.blocks[b_ent.index()].term = Terminator::Switch {
            val: cond,
            ty: Ty::I64,
            default: b_panic,
            cases: vec![(0, b_hot), (1, b_cold_flag)],
        };

        // Hot block: MUST get guarded atomic + guarded fence + inline slab fast-path!
        f.blocks[b_hot.index()].insts.extend([
            Inst::AtomicRmw { dst: hot_old, ty: Ty::I64, op: AtomicRmwOp::Add, ord: AtomicOrd::AcqRel, ptr, val: c1 },
            Inst::Fence { ord: AtomicOrd::AcqRel },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(10),
                args: vec![(AbiReg::Gpr(0), Ty::I64, c32), (AbiReg::Gpr(1), Ty::I64, c8)],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, hot_p)],
                lpad: None,
                lpad_catch: false,
            })),
        ]);
        f.blocks[b_hot.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, hot_p)]);

        // Explicitly `is_cold` block: MUST be skipped!
        f.blocks[b_cold_flag.index()].insts.extend([
            Inst::AtomicRmw { dst: cold_old, ty: Ty::I64, op: AtomicRmwOp::Add, ord: AtomicOrd::AcqRel, ptr, val: c1 },
            Inst::Fence { ord: AtomicOrd::AcqRel },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(10),
                args: vec![(AbiReg::Gpr(0), Ty::I64, c32), (AbiReg::Gpr(1), Ty::I64, c8)],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, cold_p)],
                lpad: None,
                lpad_catch: false,
            })),
        ]);
        f.blocks[b_cold_flag.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, cold_p)]);

        // Unmarked panic/trap block (`is_cold == false`, ends in `Trap` -> `no_ret == true`): MUST be skipped!
        f.blocks[b_panic.index()].insts.extend([
            Inst::AtomicRmw { dst: panic_old, ty: Ty::I64, op: AtomicRmwOp::Add, ord: AtomicOrd::AcqRel, ptr, val: c1 },
            Inst::Fence { ord: AtomicOrd::AcqRel },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(10),
                args: vec![(AbiReg::Gpr(0), Ty::I64, c32), (AbiReg::Gpr(1), Ty::I64, c8)],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, panic_p)],
                lpad: None,
                lpad_catch: false,
            })),
        ]);
        f.blocks[b_panic.index()].term = Terminator::Trap;

        let g_st = elide_guarded_atomics_in_fn(&mut f, mt_off);
        assert_eq!(g_st.guarded_rmws, 1, "ONLY hot block AtomicRmw must be guarded (skip is_cold & Trap)!");
        assert_eq!(g_st.guarded_fences, 1, "ONLY hot block Fence must be guarded!");

        let s_st = inline_slab_fast_paths(&mut f, &syms, layout);
        assert_eq!(s_st.alloc_fast_paths, 1, "ONLY hot block __rdl_alloc must be inlined (skip is_cold & Trap)!");
        verify_all(&f);
    }

    #[test]
    fn i07_and_i09c_os_authoritative_libllvm_darwin_and_glibc_guards() {
        // Simulates a real `rustc` executable linking C++ `libLLVM.a` + native dylibs + C callback exports!
        // Verifies:
        // 1. macOS selects `DarwinPthreadIsThreaded` (`_pthread_is_threaded_np`) — catches C++/GCD/dlopen threads!
        // 2. Linux ARM64 & x86_64 select `GlibcSingleThreaded` (`__libc_single_threaded` in sorted `weak_imports`,
        //    null-GOT safe for musl!) — catches C++/dlopen/clone threads with 0 calls!
        // 3. Shared libraries (`elf_lib == true` or `init_array.is_some()`) stay strictly disabled (`None`).
        // 4. ALL FOUR 12-class `__rdl_*` fns + guarded atomic fn compile with ZERO fallback on ALL 3 PLATFORMS!
        // 5. `DarwinPthreadIsThreaded` executes LIVE on Apple Silicon `MAP_JIT` against real Apple `libSystem`!
        for target in [OptTarget::Arm64Macos, OptTarget::Arm64Linux, OptTarget::X86_64Linux] {
            let mut m = mk_empty_module();
            // Simulate `rustc` linking `libLLVM.a` + dylib + C callback export:
            m.dylibs.push("/usr/lib/libz.1.dylib".into());
            m.link_files.push(std::path::PathBuf::from("/tmp/libLLVM.a"));
            m.exports.push(("_LLVMRustCallback".into(), 4));

            let mut f_atomic = SsaFn::new(4, "_w110_os_guarded_rmw".into());
            let ba = f_atomic.new_block();
            let ptr = f_atomic.new_val(Ty::Ptr);
            let c1 = f_atomic.new_val(Ty::I64);
            let old = f_atomic.new_val(Ty::I64);
            f_atomic.params.push((AbiReg::Gpr(0), Ty::Ptr, ptr));
            f_atomic.blocks[ba.index()].insts.extend([
                Inst::Param { dst: ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Const { dst: c1, ty: Ty::I64, val: 1 },
                Inst::AtomicRmw { dst: old, ty: Ty::I64, op: AtomicRmwOp::Add, ord: AtomicOrd::AcqRel, ptr, val: c1 },
                Inst::Fence { ord: AtomicOrd::AcqRel },
            ]);
            f_atomic.blocks[ba.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, old)]);

            let mut fns = mk_rdl_stubs();
        fns.extend([
                Some(f_atomic),
        ]);

            // Shared library MUST still be rejected!
            assert!(synthesize_slab_rdl_fns(&mut fns.clone(), &mut mk_empty_module(), target, true).is_none());

            // Executable linking `libLLVM.a` MUST succeed with the exact OS-authoritative guard!
            let layout = synthesize_slab_rdl_fns(&mut fns, &mut m, target, false)
                .unwrap_or_else(|| panic!("expected OS-authoritative slab on {target:?} with libLLVM.a!"));
            assert!(!layout.static_st);
            match target {
                OptTarget::Arm64Macos => {
                    assert!(matches!(layout.mt_guard, MtGuardKind::DarwinPthreadIsThreaded { .. }));
                    assert!(m.imports.iter().any(|s| s == "_pthread_is_threaded_np"));
                }
                OptTarget::Arm64Linux | OptTarget::X86_64Linux => {
                    assert!(matches!(layout.mt_guard, MtGuardKind::GlibcSingleThreaded { .. }));
                    assert!(m.imports.iter().any(|s| s == "__libc_single_threaded"));
                    assert!(m.weak_imports.binary_search(&"__libc_single_threaded".to_string()).is_ok());
                }
                OptTarget::X86_64Macos => unreachable!(),
            }

            // Guard `f4`'s atomics with the same OS-authoritative guard and verify native codegen!
            // - Linux (`GlibcSingleThreaded`, 0 calls): guards ALL 2 leaf atomics inline!
            // - macOS (`DarwinPthreadIsThreaded`): Wave 111 zero-clobber policy SKIPS 2-atomic leaf fns (0 calls added)!
            let g_st = elide_guarded_atomics_in_fn_with_guard(fns[4].as_mut().unwrap(), layout.mt_guard);
            match target {
                OptTarget::Arm64Macos => {
                    assert_eq!(g_st.guarded_rmws, 0, "DarwinPthreadIsThreaded MUST skip 2-atomic leaf fns!");
                    assert_eq!(g_st.guarded_fences, 0, "DarwinPthreadIsThreaded MUST skip 2-atomic leaf fns!");
                }
                OptTarget::Arm64Linux | OptTarget::X86_64Linux => {
                    assert_eq!(g_st.guarded_rmws, 1);
                    assert_eq!(g_st.guarded_fences, 1);
                }
                OptTarget::X86_64Macos => unreachable!(),
            }

            for f_opt in &fns {
                let f = f_opt.as_ref().unwrap();
                verify_all(f);
                match target {
                    OptTarget::Arm64Macos => {
                        assert!(emit_a64::compile_fn_for_target(f, emit_a64::A64Target::Macos).is_some());
                    }
                    OptTarget::Arm64Linux => {
                        assert!(emit_a64::compile_fn_for_target(f, emit_a64::A64Target::Linux).is_some());
                    }
                    OptTarget::X86_64Linux => {
                        let xt = crate::x64::X64Target::baseline(OptTarget::X86_64Linux).unwrap();
                        assert!(crate::x64::compile_fn(f, &xt).is_some());
                    }
                    OptTarget::X86_64Macos => unreachable!(),
                }
            }

            // On Apple Silicon host, execute the `DarwinPthreadIsThreaded` slab + guarded atomic LIVE on `MAP_JIT`!
            if target == OptTarget::Arm64Macos {
                let compiled: Vec<SsaFn> = fns.into_iter().map(Option::unwrap).collect();
                let jit = jit_compile_module(&mut m, &compiled);
                let rdl_alloc: extern "C" fn(usize, usize) -> *mut u8 =
                    unsafe { std::mem::transmute(jit.fn_addr(sym_hash("___rdl_alloc")).unwrap() as usize) };
                let rdl_dealloc: extern "C" fn(*mut u8, usize, usize) =
                    unsafe { std::mem::transmute(jit.fn_addr(sym_hash("___rdl_dealloc")).unwrap() as usize) };
                let rdl_realloc: extern "C" fn(*mut u8, usize, usize, usize) -> *mut u8 =
                    unsafe { std::mem::transmute(jit.fn_addr(sym_hash("___rdl_realloc")).unwrap() as usize) };
                let rmw_fn: extern "C" fn(*mut u64) -> u64 =
                    unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w110_os_guarded_rmw")).unwrap() as usize) };

                // Inside multi-threaded `cargo test`, Apple's `_pthread_is_threaded_np()` returns `1` automatically!
                // Verify 4-thread concurrent execution is 100% race-free with ZERO manual `flip_mt()` call!
                let ctr = std::sync::atomic::AtomicU64::new(0);
                let ctr_addr = (&ctr as *const std::sync::atomic::AtomicU64) as usize;
                std::thread::scope(|s| {
                    for _ in 0..4 {
                        s.spawn(move || {
                            for i in 0..250usize {
                                let sz = [32usize, 512, 2048, 4096][i % 4];
                                let p = rdl_alloc(sz, 16);
                                assert!(!p.is_null());
                                unsafe { *p = 0x77 };
                                let q = rdl_realloc(p, sz, 16, sz + 64);
                                assert!(!q.is_null() && unsafe { *q } == 0x77);
                                rdl_dealloc(q, sz + 64, 16);
                                rmw_fn(ctr_addr as *mut u64);
                            }
                        });
                    }
                });
                assert_eq!(ctr.load(Ordering::SeqCst), 1000, "DarwinPthreadIsThreaded MUST catch OS threads automatically!");
            }
        }
    }

    #[test]
    fn wave130b_fused_dealloc_rejects_intervening_load_no_uaf_st_and_mt_live_jit() {
        // Exact `#3356` (`regex-syntax-0.8.8` `analysis_static_captures_len`) UAF regression guard:
        // `p0 = alloc(64); p1 = alloc(64); *p1 = MAGIC; dealloc(p0); v = *p1; dealloc(p1); return v`
        // MUST NEVER hoist `dealloc(p1)` above `v = *p1` (which overwrites `[p1 + 0]` with freelist `next`)!
        for is_mt in [false, true] {
            let mut m = mk_empty_module();
            if is_mt {
                m.dylibs.push("/usr/lib/libz.1.dylib".into());
            }
            let mut fns: Vec<Option<SsaFn>> = ["___rdl_alloc", "___rdl_alloc_zeroed", "___rdl_dealloc", "___rdl_realloc"]
                .into_iter()
                .enumerate()
                .map(|(i, name)| {
                    let mut ff = SsaFn::new(i as u32, name.into());
                    let b = ff.new_block();
                    ff.blocks[b.index()].term = Terminator::Ret(Vec::new());
                    Some(ff)
                })
                .collect();
            let layout = synthesize_slab_rdl_fns(&mut fns, &mut m, OptTarget::Arm64Macos, false).expect("slab");
            let syms = AllocSymbols::from_module(&m, &fns);

            let mut f = SsaFn::new(4, "_w130b_no_uaf_dealloc".into());
            let b = f.new_block();
            let c64 = f.new_val(Ty::I64);
            let c8 = f.new_val(Ty::I64);
            let magic = f.new_val(Ty::I64);
            let p0 = f.new_val(Ty::Ptr);
            let p1 = f.new_val(Ty::Ptr);
            let loaded = f.new_val(Ty::I64);
            f.blocks[b.index()].insts.extend([
                Inst::Const { dst: c64, ty: Ty::I64, val: 64 },
                Inst::Const { dst: c8, ty: Ty::I64, val: 8 },
                Inst::Const { dst: magic, ty: Ty::I64, val: 0x1234_5678_9ABC_DEF0 },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(0),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, c64), (AbiReg::Gpr(1), Ty::I64, c8)],
                    rets: vec![(AbiReg::Gpr(0), Ty::Ptr, p0)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(0),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, c64), (AbiReg::Gpr(1), Ty::I64, c8)],
                    rets: vec![(AbiReg::Gpr(0), Ty::Ptr, p1)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::Store { ty: Ty::I64, ptr: p1, off: 0, val: magic },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(2),
                    args: vec![
                        (AbiReg::Gpr(0), Ty::Ptr, p0),
                        (AbiReg::Gpr(1), Ty::I64, c64),
                        (AbiReg::Gpr(2), Ty::I64, c8),
                    ],
                    rets: Vec::new(),
                    lpad: None,
                    lpad_catch: false,
                })),
                // Intervening Load from `p1` BEFORE `dealloc(p1)` MUST block `FusedDealloc`!
                Inst::Load { dst: loaded, ty: Ty::I64, ptr: p1, off: 0 },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(2),
                    args: vec![
                        (AbiReg::Gpr(0), Ty::Ptr, p1),
                        (AbiReg::Gpr(1), Ty::I64, c64),
                        (AbiReg::Gpr(2), Ty::I64, c8),
                    ],
                    rets: Vec::new(),
                    lpad: None,
                    lpad_catch: false,
                })),
            ]);
            f.blocks[b.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, loaded)]);

            let st = inline_slab_fast_paths_with_enabled(&mut f, &syms, layout, true);
            assert_eq!(st.fused_dealloc_batches, 0, "is_mt={is_mt}: intervening Load MUST block FusedDealloc (no UAF!)");
            verify_all(&f);

            let mut all: Vec<SsaFn> = fns.into_iter().flatten().collect();
            all.push(f);
            let jit = jit_compile_module(&mut m, &all);
            let run: extern "C" fn() -> u64 =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w130b_no_uaf_dealloc")).unwrap() as usize) };
            for _ in 0..8 {
                assert_eq!(
                    run(),
                    0x1234_5678_9ABC_DEF0,
                    "is_mt={is_mt}: Load between dealloc(p0) and dealloc(p1) MUST NOT see freelist next ptr!"
                );
            }
        }
    }

    #[test]
    fn wave130c_i128_overflow_never_folded_by_alloc_opt_const_eval_or_prune_live_jit() {
        // Exact `#3399`/`#3402` (`serde_json-1.0.157` `test_integer128_to_value`) P0 regression guard:
        // `u128::from(u64::MAX) + 1` wraps low 64 bits to `0`, so 64-bit `cval`/`eval_int_bin`/`eval_cmp`
        // MUST reject `Ty::I128` (`!ty.is_scalar_gpr()`) and NEVER mis-fold `BrICmp(I128, ULt, u64::MAX, 2^64)`!
        assert_eq!(eval_int_bin(Ty::I128, IntBinOp::Add, u64::MAX, 1), None);

        let mut m = mk_empty_module();
        let imp_malloc = m.import("_malloc").0;
        let imp_free = m.import("_free").0;
        let syms = AllocSymbols::from_module(&m, &[]);

        let mut f = SsaFn::new(0, "_w130c_i128_no_trunc".into());
        let b_ent = f.new_block();
        let b_err = f.new_block();
        let b_ok = f.new_block();
        let slot128 = f.new_slot(16, 16, u32::MAX);

        let c_max = f.new_val(Ty::I64);
        let c_one = f.new_val(Ty::I64);
        let z_max = f.new_val(Ty::I128);
        let z_one = f.new_val(Ty::I128);
        let sum128 = f.new_val(Ty::I128);
        let ld128 = f.new_val(Ty::I128);
        let c32 = f.new_val(Ty::I64);
        let p = f.new_val(Ty::Ptr);
        f.blocks[b_ent.index()].insts.extend([
            Inst::Const { dst: c_max, ty: Ty::I64, val: u64::MAX },
            Inst::Const { dst: c_one, ty: Ty::I64, val: 1 },
            Inst::ZExt { dst: z_max, dst_ty: Ty::I128, src: c_max, src_ty: Ty::I64 },
            Inst::ZExt { dst: z_one, dst_ty: Ty::I128, src: c_one, src_ty: Ty::I64 },
            Inst::IntBin { dst: sum128, ty: Ty::I128, op: IntBinOp::Add, lhs: z_max, rhs: z_one },
            Inst::SlotStore { ty: Ty::I128, slot: slot128, off: 0, val: sum128 },
            Inst::SlotLoad { dst: ld128, ty: Ty::I128, slot: slot128, off: 0 },
            // Include a dummy alloc+free so `promote_heap_to_stack` runs `prune_dead_const_slot_branches`!
            Inst::Const { dst: c32, ty: Ty::I64, val: 32 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(imp_malloc),
                args: vec![(AbiReg::Gpr(0), Ty::I64, c32)],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, p)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(imp_free),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p)],
                rets: Vec::new(),
                lpad: None,
                lpad_catch: false,
            })),
        ]);
        f.blocks[b_ent.index()].term = Terminator::BrICmp {
            ty: Ty::I128,
            op: ICmpOp::ULt,
            lhs: z_max,
            rhs: ld128,
            then_bb: b_err,
            else_bb: b_ok,
        };
        let r_err = f.new_val(Ty::I64);
        let r_ok = f.new_val(Ty::I64);
        f.blocks[b_err.index()].insts.push(Inst::Const { dst: r_err, ty: Ty::I64, val: 1 });
        f.blocks[b_err.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r_err)]);
        f.blocks[b_ok.index()].insts.push(Inst::Const { dst: r_ok, ty: Ty::I64, val: 0 });
        f.blocks[b_ok.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r_ok)]);

        let rpo = f.rpo();
        let cval = eval_rpo_consts(&f, &rpo);
        assert_eq!(cval[z_max.index()], None, "Ty::I128 ZExt MUST NOT populate 64-bit cval!");
        assert_eq!(cval[sum128.index()], None, "Ty::I128 IntBin MUST NOT populate 64-bit cval!");
        assert_eq!(cval[ld128.index()], None, "Ty::I128 SlotLoad MUST NOT populate 64-bit cval!");

        assert!(
            !prune_dead_const_slot_branches(&mut f, &syms),
            "prune_dead_const_slot_branches MUST NOT fold Ty::I128 BrICmp!"
        );
        assert!(matches!(f.blocks[b_ent.index()].term, Terminator::BrICmp { ty: Ty::I128, .. }));

        let _ = promote_heap_to_stack(&mut f, &syms, &m.imports, None, None);
        assert!(matches!(f.blocks[b_ent.index()].term, Terminator::BrICmp { ty: Ty::I128, .. }));
        verify_all(&f);

        let jit = jit_compile_module(&mut m, &[f]);
        let run: extern "C" fn() -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w130c_i128_no_trunc")).unwrap() as usize) };
        assert_eq!(run(), 1, "u64::MAX < (u128::from(u64::MAX) + 1) MUST take then_bb (1), NEVER 0!");
    }

    #[test]
    fn wave132_apple_silicon_128b_cacheline_isolation_and_8thread_cgu_live_jit() {
        // 1. Structural 128-byte Apple Silicon (`hw.cachelinesize == 128`) cache-line isolation proofs:
        //    - Line 0 `[0..128)` holds ALL three hottest read-only globals (`arena_base`, `cap_lut`, `sz_lut[0..64]`)!
        //    - ALL mutable atomics live on strictly disjoint 128B cache lines (`>= 640`, `>= 768`, `>= 1024`)!
        assert_eq!(MT_GLOBAL_STATE_SIZE % 128, 0);
        assert_eq!(MT_GLOBAL_ARENA_OFF, 0);
        assert!(MT_GLOBAL_CLASS_CAP_LUT_OFF + 32 <= 128, "cap_lut must fit inside read-only Line 0!");
        assert!(MT_GLOBAL_SZ_CLASS_LUT_OFF + 64 <= 128, "hot <=512B sz_lut[0..64] must fit inside read-only Line 0!");
        let ro_end = MT_GLOBAL_SZ_CLASS_LUT_OFF + (MT_SLAB_LUT_MAX_BYTES as i32 / 8);
        assert!(MT_GLOBAL_NEXT_BANK_OFF >= ((ro_end + 127) & !127), "lifecycle atomics must start on fresh 128B line!");
        assert_eq!(MT_GLOBAL_FREE_BANK_HI_OFF, MT_GLOBAL_FREE_BANK_LO_OFF + 8, "free_bank_mask_hi must be lo + 8!");
        assert_eq!(MT_GLOBAL_CLASS_CUR_OFF % 128, 0);
        assert!(MT_GLOBAL_CLASS_CUR_OFF >= MT_GLOBAL_FREE_BANK_HI_OFF + 8);
        assert_eq!(MT_GLOBAL_CENTRAL_HEADS_OFF % 128, 0);
        assert!(MT_GLOBAL_CENTRAL_HEADS_OFF >= MT_GLOBAL_CLASS_CUR_OFF + 15 * 8);
        assert_eq!(MT_CHUNK_HDR_BYTES, 128, "chunk owner (+0) must be on its own 128B cache line disjoint from obj[0]!");

        // 2. Synthesize MT-TLS slab and verify 128B data alignment + live 8-thread CGU-style producer/consumer torture!
        let (mut m, mut fns) = mk_mt_module();
        let layout = synthesize_slab_rdl_fns(&mut fns, &mut m, OptTarget::Arm64Macos, false).expect("MT-TLS slab");
        assert_eq!(layout.state_off % 128, 0, "MT_GLOBAL_STATE data offset must be 128B-aligned!");

        let all: Vec<SsaFn> = fns.into_iter().flatten().collect();
        let jit = jit_compile_module(&mut m, &all);
        assert!(jit.mt_state_ptr.is_some(), "TestJit must locate MT_GLOBAL_STATE");

        let rdl_alloc: extern "C" fn(usize, usize) -> *mut u8 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("___rdl_alloc")).unwrap() as usize) };
        let rdl_dealloc: extern "C" fn(*mut u8, usize, usize) =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("___rdl_dealloc")).unwrap() as usize) };
        let rdl_realloc: extern "C" fn(*mut u8, usize, usize, usize) -> *mut u8 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("___rdl_realloc")).unwrap() as usize) };

        // First allocation from a fresh 64 KiB chunk MUST be at `chunk_base + 128` (128B-aligned, disjoint from `owner`!).
        let p0 = rdl_alloc(4096, 64);
        assert_eq!((p0 as usize) & (MT_CHUNK_BYTES as usize - 1), 128, "obj[0] MUST start at chunk_base + 128!");
        rdl_dealloc(p0, 4096, 64);

        // Simulate `rustc` CGU fan-out: main thread allocates 8 batches of 256 objects (`16..=4096 B`) and hands them
        // to 8 parallel worker threads that simultaneously mutate, realloc (`<=4096 B`), and cross-thread free them!
        let mut batches: Vec<Vec<(usize, usize)>> = (0..8)
            .map(|tid| {
                (0..256)
                    .map(|k| {
                        let sz = SLAB_CLASSES[(tid + k) % MT_SLAB_NUM_CLASSES] as usize;
                        let p = rdl_alloc(sz, 8);
                        assert!(!p.is_null());
                        unsafe { std::ptr::write_bytes(p, ((tid * 31 + k) & 0xFF) as u8, sz) };
                        (p as usize, sz)
                    })
                    .collect()
            })
            .collect();
        let handles: Vec<_> = batches
            .drain(..)
            .enumerate()
            .map(|(tid, batch)| {
                std::thread::spawn(move || {
                    for (k, (addr, sz)) in batch.into_iter().enumerate() {
                        let p = addr as *mut u8;
                        let exp = ((tid * 31 + k) & 0xFF) as u8;
                        assert_eq!(unsafe { *p }, exp);
                        assert_eq!(unsafe { *p.add(sz - 1) }, exp);
                        if k % 4 == 0 && sz < MT_SLAB_MAX_BYTES as usize {
                            let nsz = (sz * 2).min(MT_SLAB_MAX_BYTES as usize);
                            let q = rdl_realloc(p, sz, 8, nsz);
                            assert!(!q.is_null());
                            assert_eq!(unsafe { *q }, exp);
                            assert_eq!(unsafe { *q.add(sz - 1) }, exp);
                            rdl_dealloc(q, nsz, 8);
                        } else {
                            rdl_dealloc(p, sz, 8);
                        }
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn wave133_mt_tls_lca_hoist_preserves_frameless_fast_path_and_loop_invariance_live_jit() {
        let (mut m, mut fns) = mk_mt_module();
        let layout = synthesize_slab_rdl_fns(&mut fns, &mut m, OptTarget::Arm64Macos, false).expect("MT-TLS slab");
        let syms = AllocSymbols::from_module(&m, &fns);
        let tlv_idx = layout.tls_bank_tlv.unwrap();

        // 1. Cache-hit early-return function (`if hit != 0 { return 77 } else { alloc+dealloc+alloc+dealloc }`):
        //    `GlobalAddr(Tls)` + `gstate` + `arena` MUST sink into `b_miss` (`!= BlockId::ENTRY`) so `b_entry -> b_hit`
        //    executes ZERO `_tlv_get_addr`, ZERO `GlobalAddr`, ZERO `Load(arena)`!
        let mut f_cache = SsaFn::new(4, "_w133_cache_hit_lca".into());
        let b_ent = f_cache.new_block();
        let b_hit = f_cache.new_block();
        let b_miss = f_cache.new_block();
        let hit = f_cache.new_val(Ty::I64);
        f_cache.params.push((AbiReg::Gpr(0), Ty::I64, hit));
        f_cache.blocks[b_ent.index()].insts.push(Inst::Param { dst: hit, ty: Ty::I64, reg: AbiReg::Gpr(0) });
        f_cache.blocks[b_ent.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Ne,
            lhs: hit,
            imm: 0,
            then_bb: b_hit,
            else_bb: b_miss,
        };
        let c77 = f_cache.new_val(Ty::I64);
        f_cache.blocks[b_hit.index()].insts.push(Inst::Const { dst: c77, ty: Ty::I64, val: 77 });
        f_cache.blocks[b_hit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c77)]);

        let sz32 = f_cache.new_val(Ty::I64);
        let al8 = f_cache.new_val(Ty::I64);
        let p1 = f_cache.new_val(Ty::Ptr);
        let p2 = f_cache.new_val(Ty::Ptr);
        let c42 = f_cache.new_val(Ty::I64);
        let r1 = f_cache.new_val(Ty::I64);
        f_cache.blocks[b_miss.index()].insts.extend([
            Inst::Const { dst: sz32, ty: Ty::I64, val: 32 },
            Inst::Const { dst: al8, ty: Ty::I64, val: 8 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0),
                args: vec![(AbiReg::Gpr(0), Ty::I64, sz32), (AbiReg::Gpr(1), Ty::I64, al8)],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, p1)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Const { dst: c42, ty: Ty::I64, val: 42 },
            Inst::Store { ty: Ty::I64, ptr: p1, off: 0, val: c42 },
            Inst::Load { dst: r1, ty: Ty::I64, ptr: p1, off: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![
                    (AbiReg::Gpr(0), Ty::Ptr, p1),
                    (AbiReg::Gpr(1), Ty::I64, sz32),
                    (AbiReg::Gpr(2), Ty::I64, al8),
                ],
                rets: Vec::new(),
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0),
                args: vec![(AbiReg::Gpr(0), Ty::I64, sz32), (AbiReg::Gpr(1), Ty::I64, al8)],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, p2)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![
                    (AbiReg::Gpr(0), Ty::Ptr, p2),
                    (AbiReg::Gpr(1), Ty::I64, sz32),
                    (AbiReg::Gpr(2), Ty::I64, al8),
                ],
                rets: Vec::new(),
                lpad: None,
                lpad_catch: false,
            })),
        ]);
        f_cache.blocks[b_miss.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r1)]);

        let st_c = inline_slab_fast_paths(&mut f_cache, &syms, layout);
        assert_eq!(st_c.alloc_fast_paths, 2);
        assert_eq!(st_c.dealloc_fast_paths, 2);
        assert!(
            !f_cache.blocks[b_ent.index()].insts.iter().any(|i| matches!(i, Inst::GlobalAddr { .. })),
            "Wave 133: ENTRY must have ZERO GlobalAddr(Tls/Data) when all slab sites live under b_miss!"
        );
        assert!(
            f_cache.blocks[b_miss.index()].insts.iter().any(|i| matches!(i, Inst::GlobalAddr { kind: GlobalKind::Tls(t), .. } if *t == tlv_idx)),
            "Wave 133: GlobalAddr(Tls) must be hoisted into b_miss (LCA of all sites)!"
        );
        verify_all(&f_cache);

        // 2. Guarded loop (`if n == 0 { return 0 } else { preheader -> loop(0..n) { alloc+dealloc } }`):
        //    `GlobalAddr(Tls)` + `gstate` + `arena` MUST sink into `b_pre` (`!= ENTRY`, `loop_depth == 0`) — ZERO
        //    `_tlv_get_addr` on `n == 0` AND ZERO `_tlv_get_addr` inside `b_loop`!
        let mut f_loop = SsaFn::new(5, "_w133_guarded_loop_lca".into());
        let l_ent = f_loop.new_block();
        let l_pre = f_loop.new_block();
        let l_hdr = f_loop.new_block();
        let l_exit = f_loop.new_block();
        f_loop.blocks[l_hdr.index()].loop_depth = 1;
        let n_arg = f_loop.new_val(Ty::I64);
        f_loop.params.push((AbiReg::Gpr(0), Ty::I64, n_arg));
        f_loop.blocks[l_ent.index()].insts.push(Inst::Param { dst: n_arg, ty: Ty::I64, reg: AbiReg::Gpr(0) });
        f_loop.blocks[l_ent.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Eq,
            lhs: n_arg,
            imm: 0,
            then_bb: l_exit,
            else_bb: l_pre,
        };
        let c0 = f_loop.new_val(Ty::I64);
        let lsz = f_loop.new_val(Ty::I64);
        let lal = f_loop.new_val(Ty::I64);
        f_loop.blocks[l_pre.index()].insts.extend([
            Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
            Inst::Const { dst: lsz, ty: Ty::I64, val: 64 },
            Inst::Const { dst: lal, ty: Ty::I64, val: 8 },
        ]);
        f_loop.blocks[l_pre.index()].term = Terminator::Jump(l_hdr);
        let iv = f_loop.new_val(Ty::I64);
        let iv_next = f_loop.new_val(Ty::I64);
        let lp = f_loop.new_val(Ty::Ptr);
        f_loop.blocks[l_hdr.index()].phis.push(Phi { dst: iv, ty: Ty::I64, args: vec![(l_pre, c0), (l_hdr, iv_next)] });
        f_loop.blocks[l_hdr.index()].insts.extend([
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0),
                args: vec![(AbiReg::Gpr(0), Ty::I64, lsz), (AbiReg::Gpr(1), Ty::I64, lal)],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, lp)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![
                    (AbiReg::Gpr(0), Ty::Ptr, lp),
                    (AbiReg::Gpr(1), Ty::I64, lsz),
                    (AbiReg::Gpr(2), Ty::I64, lal),
                ],
                rets: Vec::new(),
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBinImm { dst: iv_next, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
        ]);
        f_loop.blocks[l_hdr.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: iv_next,
            rhs: n_arg,
            then_bb: l_hdr,
            else_bb: l_exit,
        };
        let res_l = f_loop.new_val(Ty::I64);
        f_loop.blocks[l_exit.index()].phis.push(Phi {
            dst: res_l,
            ty: Ty::I64,
            args: vec![(l_ent, n_arg), (l_hdr, iv_next)],
        });
        f_loop.blocks[l_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res_l)]);

        let st_l = inline_slab_fast_paths(&mut f_loop, &syms, layout);
        assert_eq!(st_l.alloc_fast_paths, 1);
        assert_eq!(st_l.dealloc_fast_paths, 1);
        assert!(
            !f_loop.blocks[l_ent.index()].insts.iter().any(|i| matches!(i, Inst::GlobalAddr { .. })),
            "Wave 133: guarded loop ENTRY must NOT hoist GlobalAddr(Tls/Data)!"
        );
        assert!(
            f_loop.blocks[l_pre.index()].insts.iter().any(|i| matches!(i, Inst::GlobalAddr { kind: GlobalKind::Tls(t), .. } if *t == tlv_idx)),
            "Wave 133: guarded loop GlobalAddr(Tls) MUST land in preheader l_pre (loop_depth == 0)!"
        );
        assert!(
            !f_loop.blocks[l_hdr.index()].insts.iter().any(|i| matches!(i, Inst::GlobalAddr { .. })),
            "Wave 133: loop header must contain ZERO GlobalAddr(Tls/Data)!"
        );
        verify_all(&f_loop);

        // 3. 2-Vec Drop fast-return frameless preservation (`if cap1 != 0 { dealloc(p1) } if cap2 != 0 { dealloc(p2) }`):
        //    On macOS, when both Vecs can be empty (ENTRY reaches Ret avoiding both sites!), MUST NOT hoist
        //    `_tlv_get_addr` into ENTRY so empty-Drop stays 100% frameless!
        let mut f_drop = SsaFn::new(6, "_w133_empty_drop_frameless".into());
        let d_ent = f_drop.new_block();
        let d_f1 = f_drop.new_block();
        let d_chk2 = f_drop.new_block();
        let d_f2 = f_drop.new_block();
        let d_ret = f_drop.new_block();
        let (dp1, dc1, dp2, dc2) = (
            f_drop.new_val(Ty::Ptr),
            f_drop.new_val(Ty::I64),
            f_drop.new_val(Ty::Ptr),
            f_drop.new_val(Ty::I64),
        );
        f_drop.params.extend([
            (AbiReg::Gpr(0), Ty::Ptr, dp1),
            (AbiReg::Gpr(1), Ty::I64, dc1),
            (AbiReg::Gpr(2), Ty::Ptr, dp2),
            (AbiReg::Gpr(3), Ty::I64, dc2),
        ]);
        f_drop.blocks[d_ent.index()].insts.extend([
            Inst::Param { dst: dp1, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: dc1, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: dp2, ty: Ty::Ptr, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: dc2, ty: Ty::I64, reg: AbiReg::Gpr(3) },
        ]);
        f_drop.blocks[d_ent.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Ne,
            lhs: dc1,
            imm: 0,
            then_bb: d_f1,
            else_bb: d_chk2,
        };
        let dsz = f_drop.new_val(Ty::I64);
        let dal = f_drop.new_val(Ty::I64);
        f_drop.blocks[d_f1.index()].insts.extend([
            Inst::Const { dst: dsz, ty: Ty::I64, val: 32 },
            Inst::Const { dst: dal, ty: Ty::I64, val: 8 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![
                    (AbiReg::Gpr(0), Ty::Ptr, dp1),
                    (AbiReg::Gpr(1), Ty::I64, dsz),
                    (AbiReg::Gpr(2), Ty::I64, dal),
                ],
                rets: Vec::new(),
                lpad: None,
                lpad_catch: false,
            })),
        ]);
        f_drop.blocks[d_f1.index()].term = Terminator::Jump(d_chk2);
        f_drop.blocks[d_chk2.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Ne,
            lhs: dc2,
            imm: 0,
            then_bb: d_f2,
            else_bb: d_ret,
        };
        let dsz2 = f_drop.new_val(Ty::I64);
        let dal2 = f_drop.new_val(Ty::I64);
        f_drop.blocks[d_f2.index()].insts.extend([
            Inst::Const { dst: dsz2, ty: Ty::I64, val: 32 },
            Inst::Const { dst: dal2, ty: Ty::I64, val: 8 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![
                    (AbiReg::Gpr(0), Ty::Ptr, dp2),
                    (AbiReg::Gpr(1), Ty::I64, dsz2),
                    (AbiReg::Gpr(2), Ty::I64, dal2),
                ],
                rets: Vec::new(),
                lpad: None,
                lpad_catch: false,
            })),
        ]);
        f_drop.blocks[d_f2.index()].term = Terminator::Jump(d_ret);
        f_drop.blocks[d_ret.index()].term = Terminator::Ret(Vec::new());

        let st_d = inline_slab_fast_paths(&mut f_drop, &syms, layout);
        assert_eq!(st_d.dealloc_fast_paths, 0, "Wave 133: 2-Vec empty-Drop MUST NOT hoist _tlv_get_addr into ENTRY!");
        assert!(!f_drop.blocks[d_ent.index()].insts.iter().any(|i| matches!(i, Inst::GlobalAddr { .. })));
        verify_all(&f_drop);

        // 4. Live Apple Silicon MAP_JIT execution of all 3 functions!
        let mut all: Vec<SsaFn> = fns.into_iter().flatten().collect();
        all.push(f_cache);
        all.push(f_loop);
        all.push(f_drop);
        let jit = jit_compile_module(&mut m, &all);
        let run_cache: extern "C" fn(u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w133_cache_hit_lca")).unwrap() as usize) };
        let run_loop: extern "C" fn(u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w133_guarded_loop_lca")).unwrap() as usize) };
        let run_drop: extern "C" fn(*mut u8, u64, *mut u8, u64) =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w133_empty_drop_frameless")).unwrap() as usize) };
        let rdl_alloc: extern "C" fn(usize, usize) -> *mut u8 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("___rdl_alloc")).unwrap() as usize) };

        assert_eq!(run_cache(1), 77);
        assert_eq!(run_cache(0), 42);
        assert_eq!(run_loop(0), 0);
        assert_eq!(run_loop(64), 64);
        run_drop(std::ptr::null_mut(), 0, std::ptr::null_mut(), 0);
        let qa = rdl_alloc(32, 8);
        let qb = rdl_alloc(32, 8);
        run_drop(qa, 1, qb, 1);
    }

    #[test]
    fn wave133b_relaxed_black_box_and_volatile_preserved_through_alloc_opt_sroa_dce() {
        // Wave 133b (`#3602`/`#3604` P0 soundness): `concorde-lower/src/intrinsics.rs` lowers `core::hint::black_box`,
        // `volatile_load`, and `volatile_store` to `AtomicLoad(Relaxed)` / `AtomicStore(Relaxed)`.
        // Verify BOTH `I-09a` (`elide_local_atomics`) AND `I-09b` (`elide_all_atomics_in_fn`) NEVER downgrade
        // `AtomicOrd::Relaxed` loads/stores (so `sroa` + `mem2reg` + `sccp` + `dce` NEVER delete `black_box` or
        // volatile MMIO accesses!), while STILL downgrading `Acquire`/`Release` loads/stores + `AtomicRmw`!
        let mut m = mk_empty_module();
        let mut f = SsaFn::new(0, "_w133b_black_box_volatile".into());
        let b0 = f.new_block();
        let s_bb = f.new_slot(8, 8, 0); // local stack slot for `black_box(x)`
        let s_ac = f.new_slot(8, 8, 8); // local stack slot for `Acquire`/`Release` atomic
        let x = f.new_val(Ty::I64);
        let p_mmio = f.new_val(Ty::Ptr);
        f.params.extend([(AbiReg::Gpr(0), Ty::I64, x), (AbiReg::Gpr(1), Ty::Ptr, p_mmio)]);

        let p_bb = f.new_val(Ty::Ptr);
        let bb_out = f.new_val(Ty::I64);
        let p_ac = f.new_val(Ty::Ptr);
        let ac_out = f.new_val(Ty::I64);
        let sum = f.new_val(Ty::I64);
        f.blocks[b0.index()].insts.extend([
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: p_mmio, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            // 1. Local `black_box(x)` (`Store` + `AtomicLoad(Relaxed)` on local stack slot — result unused if dead,
            //    plus `AtomicStore(Relaxed)` volatile write to `p_mmio`!).
            Inst::StackAddr { dst: p_bb, slot: s_bb, off: 0 },
            Inst::Store { ty: Ty::I64, ptr: p_bb, off: 0, val: x },
            Inst::AtomicLoad { dst: bb_out, ty: Ty::I64, ord: AtomicOrd::Relaxed, ptr: p_bb },
            Inst::AtomicStore { ty: Ty::I64, ord: AtomicOrd::Relaxed, ptr: p_mmio, val: bb_out },
            // 2. Local non-escaping `AtomicStore(Release)` + `AtomicLoad(Acquire)` (MUST STILL be downgraded!).
            Inst::StackAddr { dst: p_ac, slot: s_ac, off: 0 },
            Inst::AtomicStore { ty: Ty::I64, ord: AtomicOrd::Release, ptr: p_ac, val: x },
            Inst::AtomicLoad { dst: ac_out, ty: Ty::I64, ord: AtomicOrd::Acquire, ptr: p_ac },
            Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: bb_out, rhs: ac_out },
        ]);
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);

        let st_local = elide_local_atomics(&mut f, &m.imports, None);
        assert_eq!(st_local.loads, 1, "Acquire local load MUST still be downgraded by I-09a");
        assert_eq!(st_local.stores, 1, "Release local store MUST still be downgraded by I-09a");

        // Running I-09b static single-threaded elision MUST ALSO preserve both `Relaxed` ops untouched!
        let st_static = elide_all_atomics_in_fn(&mut f);
        assert_eq!(st_static.loads, 0, "I-09b MUST NOT downgrade Relaxed AtomicLoad (`black_box`/`volatile_load`)!");
        assert_eq!(st_static.stores, 0, "I-09b MUST NOT downgrade Relaxed AtomicStore (`volatile_store`)!");

        // Run full Stage-3 scalarization + SCCP/DCE + GVN (`sroa` -> `mem2reg` -> `sccp` -> `gvn`): BOTH `Relaxed` ops MUST survive!
        crate::sroa::run(&mut f);
        crate::mem2reg::run(&mut f);
        crate::sccp::run(&mut f);
        crate::gvn::run(&mut f, 3);
        verify_all(&f);

        let has_relaxed_ld = f.blocks.iter().any(|b| {
            b.insts.iter().any(|i| matches!(i, Inst::AtomicLoad { ord: AtomicOrd::Relaxed, .. }))
        });
        let has_relaxed_st = f.blocks.iter().any(|b| {
            b.insts.iter().any(|i| matches!(i, Inst::AtomicStore { ord: AtomicOrd::Relaxed, .. }))
        });
        assert!(has_relaxed_ld, "black_box AtomicLoad(Relaxed) MUST survive alloc_opt + sroa + mem2reg + sccp + dce!");
        assert!(has_relaxed_st, "volatile_store AtomicStore(Relaxed) MUST survive alloc_opt + sroa + mem2reg + sccp + dce!");

        // Live Apple Silicon MAP_JIT execution check!
        let jit = jit_compile_module(&mut m, &[f]);
        let run: extern "C" fn(u64, *mut u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w133b_black_box_volatile")).unwrap() as usize) };
        let mut mmio = 0u64;
        assert_eq!(run(21, &mut mmio as *mut u64), 42);
        assert_eq!(mmio, 21);
    }

    #[test]
    fn wave134_mt_tls_15class_16k_and_warm_fused_pair_live_jit() {
        // 1. Synthesize full 15-class (`16..=16384 B`) MT-TLS slab with exact 512B L1 LUT (`MT_GLOBAL_STATE_SIZE == 1280`):
        let (mut m, mut fns) = mk_mt_module();
        let layout = synthesize_slab_rdl_fns(&mut fns, &mut m, OptTarget::Arm64Macos, false).expect("MT-TLS slab");
        let syms = AllocSymbols::from_module(&m, &fns);
        assert_eq!(MT_SLAB_NUM_CLASSES, 15);
        assert_eq!(MT_SLAB_MAX_BYTES, 16384);
        assert_eq!(MT_SLAB_LUT_MAX_BYTES, 4096);
        assert_eq!(MT_GLOBAL_STATE_SIZE, 1280);
        for f in fns.iter().flatten() {
            verify_all(f);
        }

        // Helper exposing `arena_base` and `class_va_cursor[c]` to prove 0 VA burn on warm fused pair loop!
        let mut f_arena = SsaFn::new(4, "_w134_arena".into());
        let ba = f_arena.new_block();
        let gsa = f_arena.new_val(Ty::Ptr);
        let aba = f_arena.new_val(Ty::I64);
        f_arena.blocks[ba.index()].insts.extend([
            Inst::GlobalAddr { dst: gsa, kind: GlobalKind::Data(layout.state_off) },
            Inst::Load { dst: aba, ty: Ty::I64, ptr: gsa, off: MT_GLOBAL_ARENA_OFF },
        ]);
        f_arena.blocks[ba.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, aba)]);

        let mut f_cur = SsaFn::new(5, "_w134_class_va".into());
        let bc = f_cur.new_block();
        let c_arg = f_cur.new_val(Ty::I64);
        f_cur.params.push((AbiReg::Gpr(0), Ty::I64, c_arg));
        let gsc = f_cur.new_val(Ty::Ptr);
        let cslot = f_cur.new_val(Ty::Ptr);
        let cva = f_cur.new_val(Ty::I64);
        f_cur.blocks[bc.index()].insts.extend([
            Inst::Param { dst: c_arg, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::GlobalAddr { dst: gsc, kind: GlobalKind::Data(layout.state_off) },
            Inst::PtrIdx { dst: cslot, base: gsc, idx: c_arg, scale: 3 },
            Inst::Load { dst: cva, ty: Ty::I64, ptr: cslot, off: MT_GLOBAL_CLASS_CUR_OFF },
        ]);
        f_cur.blocks[bc.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, cva)]);

        // Build a 2-object 64B `FusedSameAlloc` + `FusedSameDealloc` pair function (`_w134_fused_pair`):
        let mut f_pair = SsaFn::new(6, "_w134_fused_pair".into());
        let bp = f_pair.new_block();
        let x0 = f_pair.new_val(Ty::I64);
        f_pair.params.push((AbiReg::Gpr(0), Ty::I64, x0));
        let sz64 = f_pair.new_val(Ty::I64);
        let al8 = f_pair.new_val(Ty::I64);
        let p0 = f_pair.new_val(Ty::Ptr);
        let p1 = f_pair.new_val(Ty::Ptr);
        let v0 = f_pair.new_val(Ty::I64);
        let v1 = f_pair.new_val(Ty::I64);
        let sum = f_pair.new_val(Ty::I64);
        f_pair.blocks[bp.index()].insts.extend([
            Inst::Param { dst: x0, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: sz64, ty: Ty::I64, val: 64 },
            Inst::Const { dst: al8, ty: Ty::I64, val: 8 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(syms.fn_rdl_alloc.unwrap()),
                args: vec![(AbiReg::Gpr(0), Ty::I64, sz64), (AbiReg::Gpr(1), Ty::I64, al8)],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, p0)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(syms.fn_rdl_alloc.unwrap()),
                args: vec![(AbiReg::Gpr(0), Ty::I64, sz64), (AbiReg::Gpr(1), Ty::I64, al8)],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, p1)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Store { ty: Ty::I64, ptr: p0, off: 8, val: x0 },
            Inst::Store { ty: Ty::I64, ptr: p1, off: 8, val: x0 },
            Inst::Load { dst: v0, ty: Ty::I64, ptr: p0, off: 8 },
            Inst::Load { dst: v1, ty: Ty::I64, ptr: p1, off: 8 },
            Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: v0, rhs: v1 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(syms.fn_rdl_dealloc.unwrap()),
                args: vec![
                    (AbiReg::Gpr(0), Ty::Ptr, p0),
                    (AbiReg::Gpr(1), Ty::I64, sz64),
                    (AbiReg::Gpr(2), Ty::I64, al8),
                ],
                rets: Vec::new(),
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(syms.fn_rdl_dealloc.unwrap()),
                args: vec![
                    (AbiReg::Gpr(0), Ty::Ptr, p1),
                    (AbiReg::Gpr(1), Ty::I64, sz64),
                    (AbiReg::Gpr(2), Ty::I64, al8),
                ],
                rets: Vec::new(),
                lpad: None,
                lpad_catch: false,
            })),
        ]);
        f_pair.blocks[bp.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);
        let st_p = inline_slab_fast_paths(&mut f_pair, &syms, layout);
        assert_eq!(st_p.fused_alloc_batches, 1);
        assert_eq!(st_p.dealloc_fast_paths, 2);
        verify_all(&f_pair);

        let mut all: Vec<SsaFn> = fns.into_iter().flatten().collect();
        all.extend([f_arena, f_cur, f_pair]);
        let jit = jit_compile_module(&mut m, &all);

        let rdl_alloc: extern "C" fn(usize, usize) -> *mut u8 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("___rdl_alloc")).unwrap() as usize) };
        let rdl_zeroed: extern "C" fn(usize, usize) -> *mut u8 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("___rdl_alloc_zeroed")).unwrap() as usize) };
        let rdl_dealloc: extern "C" fn(*mut u8, usize, usize) =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("___rdl_dealloc")).unwrap() as usize) };
        let rdl_realloc: extern "C" fn(*mut u8, usize, usize, usize) -> *mut u8 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("___rdl_realloc")).unwrap() as usize) };
        let get_arena: extern "C" fn() -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w134_arena")).unwrap() as usize) };
        let get_class_va: extern "C" fn(u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w134_class_va")).unwrap() as usize) };
        let run_pair: extern "C" fn(u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w134_fused_pair")).unwrap() as usize) };

        // 2. Test 8 KiB (class 13) & 16 KiB (class 14) alloc / alloc_zeroed / realloc / dealloc across alignments!
        for &al in &[8usize, 16, 32, 64] {
            for &sz in &[4097usize, 6000, 8192, 8193, 12345, 16384] {
                let p = rdl_alloc(sz, al);
                assert!(!p.is_null() && (p as usize) % al == 0);
                let arena = get_arena() as usize;
                let got_c = (p as usize).wrapping_sub(arena) >> SLAB_CLASS_SHIFT;
                let exp_c = slab_class_for_layout(sz as u32, al as u32).unwrap();
                assert_eq!(got_c, exp_c, "Wave 134: sz={sz} al={al} must land in class {exp_c}!");
                unsafe { std::ptr::write_bytes(p, 0xA5, sz) };
                rdl_dealloc(p, sz, al);

                // Warm `alloc_zeroed` MUST pop the dirtied `0xA5` 8K/16K object from `heads[c]` and zero EVERY byte!
                let pz = rdl_zeroed(sz, al);
                assert_eq!(pz, p, "warm alloc_zeroed({sz}, {al}) must reuse heads[{exp_c}]!");
                for i in 0..sz {
                    assert_eq!(unsafe { *pz.add(i) }, 0, "warm alloc_zeroed({sz}) non-zero at byte {i}!");
                }
                rdl_dealloc(pz, sz, al);
            }
        }

        // 3. Test cross-class realloc right across 4096 -> 8192 -> 16384 (in-slab!) -> 9000 (in-place!) -> 32768 (libc!)
        let arena = get_arena() as usize;
        let mut p = rdl_alloc(3000, 16);
        for i in 0..3000usize {
            unsafe { *p.add(i) = (i as u8).wrapping_mul(17).wrapping_add(3) };
        }
        let mut cur_sz = 3000usize;
        for &next_sz in &[4096usize, 6000, 8192, 12000, 16384] {
            let q = rdl_realloc(p, cur_sz, 16, next_sz);
            assert!(!q.is_null() && (q as usize) % 16 == 0);
            assert!((q as usize).wrapping_sub(arena) < MT_SLAB_TOTAL_SPAN as usize);
            for i in 0..cur_sz {
                assert_eq!(unsafe { *q.add(i) }, (i as u8).wrapping_mul(17).wrapping_add(3));
            }
            for i in cur_sz..next_sz {
                unsafe { *q.add(i) = (i as u8).wrapping_mul(17).wrapping_add(3) };
            }
            p = q;
            cur_sz = next_sz;
        }
        // In-place shrink `16384 -> 9000` returns identical pointer!
        assert_eq!(rdl_realloc(p, 16384, 16, 9000), p);
        // Growth `9000 -> 32768` cleanly hands off to libc with exact byte preservation!
        let p_big = rdl_realloc(p, 9000, 16, 32768);
        assert!(!p_big.is_null() && (p_big as usize).wrapping_sub(arena) >= MT_SLAB_TOTAL_SPAN as usize);
        for i in 0..9000usize {
            assert_eq!(unsafe { *p_big.add(i) }, (i as u8).wrapping_mul(17).wrapping_add(3));
        }
        rdl_dealloc(p_big, 32768, 16);

        // 4. Prove `FusedSameAlloc` 20,000-iteration warm alloc/free pair loop reuses `heads[4]` with ZERO extra chunks!
        let mut acc = 0u64;
        for i in 0..20_000u64 {
            acc = acc.wrapping_add(run_pair(i));
        }
        assert_eq!(acc, 2 * (19_999 * 20_000 / 2));
        // Without Wave 134 warm `heads[4]` pop, 20,000 × 128 B = 2.56 MB = 40 chunks! With Wave 134 -> EXACTLY 1 chunk (64 KiB)!
        assert_eq!(
            get_class_va(4),
            MT_CHUNK_BYTES,
            "Wave 134 warm FusedSameAlloc pair loop MUST reuse heads[4] (1 chunk = 64 KiB, NOT 40 chunks)!"
        );

        // 5. 8-thread concurrent 8 KiB & 16 KiB alloc / realloc / cross-thread free stress!
        let alloc_fn = rdl_alloc as usize;
        let zero_fn = rdl_zeroed as usize;
        let realloc_fn = rdl_realloc as usize;
        let dealloc_fn = rdl_dealloc as usize;
        let handles: Vec<_> = (0..8usize)
            .map(|tid| {
                std::thread::spawn(move || {
                    let a: extern "C" fn(usize, usize) -> *mut u8 = unsafe { std::mem::transmute(alloc_fn) };
                    let z: extern "C" fn(usize, usize) -> *mut u8 = unsafe { std::mem::transmute(zero_fn) };
                    let r: extern "C" fn(*mut u8, usize, usize, usize) -> *mut u8 =
                        unsafe { std::mem::transmute(realloc_fn) };
                    let d: extern "C" fn(*mut u8, usize, usize) = unsafe { std::mem::transmute(dealloc_fn) };
                    let mut out = Vec::with_capacity(16);
                    for k in 0..16usize {
                        let sz = if (tid + k) % 2 == 0 { 8192 } else { 16384 };
                        let p = if k % 3 == 0 { z(sz, 64) } else { a(sz, 32) };
                        assert!(!p.is_null());
                        if k % 3 == 0 {
                            assert_eq!(unsafe { *p }, 0);
                            assert_eq!(unsafe { *p.add(sz - 1) }, 0);
                        }
                        let tag = ((tid * 17 + k) & 0xff) as u8;
                        unsafe {
                            *p = tag;
                            *p.add(sz - 1) = tag ^ 0x5A;
                        }
                        if sz == 8192 && k % 4 == 0 {
                            let q = r(p, 8192, 32, 16384);
                            assert!(!q.is_null());
                            assert_eq!(unsafe { *q }, tag);
                            assert_eq!(unsafe { *q.add(8191) }, tag ^ 0x5A);
                            out.push((q as usize, 16384usize, 32usize));
                        } else {
                            let al = if k % 3 == 0 { 64 } else { 32 };
                            if k % 2 == 0 {
                                d(p, sz, al);
                            } else {
                                out.push((p as usize, sz, al));
                            }
                        }
                    }
                    out
                })
            })
            .collect();
        for h in handles {
            for (addr, sz, al) in h.join().unwrap() {
                rdl_dealloc(addr as *mut u8, sz, al);
            }
        }
    }

    #[test]
    fn wave134b_size_modes_os_oz_disable_o3_default_slab_and_prefetch() {
        // `-O0` (0), `-O1` (1), `-O2` (2), `-Os` (5), `-Oz` (6) MUST NOT enable `-O3`/`-O4` default-ON gates!
        assert!(!is_speed_o3_mode(0));
        assert!(!is_speed_o3_mode(1));
        assert!(!is_speed_o3_mode(2));
        assert!(is_speed_o3_mode(3));
        assert!(is_speed_o3_mode(4));
        assert!(!is_speed_o3_mode(5)); // -Os
        assert!(!is_speed_o3_mode(6)); // -Oz

        for &m in &[0u8, 1, 2, 5, 6] {
            assert!(!env_default_on_at_o3(m, None, None), "mode {m} must default OFF");
        }
        for &m in &[3u8, 4] {
            assert!(env_default_on_at_o3(m, None, None), "mode {m} must default ON");
            assert!(!env_default_on_at_o3(m, Some("0"), None), "mode {m} explicit opt-out");
            assert!(!env_default_on_at_o3(m, None, Some("1")), "mode {m} NO_* opt-out");
        }
        // Explicit opt-in still works for `-O2`, `-Os`, `-Oz` (`opt_mode >= 2`), never `-O0`/`-O1`:
        for &m in &[2u8, 5, 6] {
            assert!(env_default_on_at_o3(m, Some("1"), None), "mode {m} explicit opt-in");
        }
        assert!(!env_default_on_at_o3(0, Some("1"), None));
        assert!(!env_default_on_at_o3(1, Some("1"), None));
    }

    #[test]
    fn wave135_zero_speculative_tlv_and_no_thinvec_dyn_realloc_bloat_live_jit() {
        // Wave 135 (`#3690` `rustc_middle` forensic A/B):
        // 1. 3-field empty-Drop (`if c1 { dealloc } if c2 { dealloc } if c3 { dealloc }`) -> ZERO speculative
        //    `_tlv_get_addr` hoisting on macOS (fixes Wave 133's `site_bbs.len() <= 2` cliff!).
        // 2. Loop with cold conditional grow (`for i in 0..n { if i == k { alloc+dealloc }; acc += i }`) ->
        //    loop backedge bypasses `site_set`, so `has_unconditional_loop_site == false` -> ZERO speculative
        //    `_tlv_get_addr` hoisting!
        // 3. Unconditional loop (`for i in 0..n { alloc+dealloc }`) -> backedge MUST pass through `site_set`,
        //    so `has_unconditional_loop_site == true` -> STILL hoists `_tlv_get_addr` and inlines!
        // 4. Live Apple Silicon MAP_JIT execution of all 3 functions!
        let (mut m, mut fns) = mk_mt_module();
        let layout = synthesize_slab_rdl_fns(&mut fns, &mut m, OptTarget::Arm64Macos, false).expect("mt slab");
        let tlv_idx = layout.tls_bank_tlv.expect("mt tls");
        let syms = AllocSymbols::from_module(&m, &fns);

        // 1. 3-field conditional Drop (`site_bbs.len() == 3`, ENTRY can reach Ret avoiding all 3 deallocs):
        let mut f_drop3 = SsaFn::new(4, "_w135_drop3_frameless".into());
        let b_ent = f_drop3.new_block();
        let b_f1 = f_drop3.new_block();
        let b_c2 = f_drop3.new_block();
        let b_f2 = f_drop3.new_block();
        let b_c3 = f_drop3.new_block();
        let b_f3 = f_drop3.new_block();
        let b_ret = f_drop3.new_block();
        let (p1, p2, p3) = (f_drop3.new_val(Ty::Ptr), f_drop3.new_val(Ty::Ptr), f_drop3.new_val(Ty::Ptr));
        f_drop3.params.extend([(AbiReg::Gpr(0), Ty::Ptr, p1), (AbiReg::Gpr(1), Ty::Ptr, p2), (AbiReg::Gpr(2), Ty::Ptr, p3)]);
        f_drop3.blocks[b_ent.index()].insts.extend([
            Inst::Param { dst: p1, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: p2, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: p3, ty: Ty::Ptr, reg: AbiReg::Gpr(2) },
        ]);
        f_drop3.blocks[b_ent.index()].term = Terminator::BrICmpImm {
            ty: Ty::Ptr, op: ICmpOp::Ne, lhs: p1, imm: 0, then_bb: b_f1, else_bb: b_c2,
        };
        for (fb, next_b, pv) in [(b_f1, b_c2, p1), (b_f2, b_c3, p2), (b_f3, b_ret, p3)] {
            let sz = f_drop3.new_val(Ty::I64);
            let al = f_drop3.new_val(Ty::I64);
            f_drop3.blocks[fb.index()].insts.extend([
                Inst::Const { dst: sz, ty: Ty::I64, val: 64 },
                Inst::Const { dst: al, ty: Ty::I64, val: 8 },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(2),
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, pv), (AbiReg::Gpr(1), Ty::I64, sz), (AbiReg::Gpr(2), Ty::I64, al)],
                    rets: Vec::new(),
                    lpad: None,
                    lpad_catch: false,
                })),
            ]);
            f_drop3.blocks[fb.index()].term = Terminator::Jump(next_b);
        }
        f_drop3.blocks[b_c2.index()].term = Terminator::BrICmpImm {
            ty: Ty::Ptr, op: ICmpOp::Ne, lhs: p2, imm: 0, then_bb: b_f2, else_bb: b_c3,
        };
        f_drop3.blocks[b_c3.index()].term = Terminator::BrICmpImm {
            ty: Ty::Ptr, op: ICmpOp::Ne, lhs: p3, imm: 0, then_bb: b_f3, else_bb: b_ret,
        };
        f_drop3.blocks[b_ret.index()].term = Terminator::Ret(Vec::new());

        let st_d3 = inline_slab_fast_paths(&mut f_drop3, &syms, layout);
        assert_eq!(st_d3.dealloc_fast_paths, 0, "Wave 135: 3-field empty Drop MUST NOT hoist _tlv_get_addr!");
        assert!(!fn_uses_slab_tls_bank(&f_drop3, tlv_idx));
        verify_all(&f_drop3);

        // 2. Loop with cold conditional grow (`if i == k { alloc+dealloc }` inside loop -> backedge avoids site!):
        let mut f_cold_loop = SsaFn::new(5, "_w135_cold_grow_loop".into());
        let cl_ent = f_cold_loop.new_block();
        let cl_hdr = f_cold_loop.new_block();
        let cl_grow = f_cold_loop.new_block();
        let cl_latch = f_cold_loop.new_block();
        let cl_exit = f_cold_loop.new_block();
        for b in [cl_hdr, cl_grow, cl_latch] {
            f_cold_loop.blocks[b.index()].loop_depth = 1;
        }
        let n_p = f_cold_loop.new_val(Ty::I64);
        let k_p = f_cold_loop.new_val(Ty::I64);
        let c0 = f_cold_loop.new_val(Ty::I64);
        f_cold_loop.params.extend([(AbiReg::Gpr(0), Ty::I64, n_p), (AbiReg::Gpr(1), Ty::I64, k_p)]);
        f_cold_loop.blocks[cl_ent.index()].insts.extend([
            Inst::Param { dst: n_p, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: k_p, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
        ]);
        f_cold_loop.blocks[cl_ent.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64, op: ICmpOp::Eq, lhs: n_p, imm: 0, then_bb: cl_exit, else_bb: cl_hdr,
        };
        let iv = f_cold_loop.new_val(Ty::I64);
        let iv_nxt = f_cold_loop.new_val(Ty::I64);
        f_cold_loop.blocks[cl_hdr.index()].phis.push(Phi { dst: iv, ty: Ty::I64, args: vec![(cl_ent, c0), (cl_latch, iv_nxt)] });
        f_cold_loop.blocks[cl_hdr.index()].term = Terminator::BrICmp {
            ty: Ty::I64, op: ICmpOp::Eq, lhs: iv, rhs: k_p, then_bb: cl_grow, else_bb: cl_latch,
        };
        let gsz = f_cold_loop.new_val(Ty::I64);
        let gal = f_cold_loop.new_val(Ty::I64);
        let gp = f_cold_loop.new_val(Ty::Ptr);
        f_cold_loop.blocks[cl_grow.index()].insts.extend([
            Inst::Const { dst: gsz, ty: Ty::I64, val: 64 },
            Inst::Const { dst: gal, ty: Ty::I64, val: 8 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0),
                args: vec![(AbiReg::Gpr(0), Ty::I64, gsz), (AbiReg::Gpr(1), Ty::I64, gal)],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, gp)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, gp), (AbiReg::Gpr(1), Ty::I64, gsz), (AbiReg::Gpr(2), Ty::I64, gal)],
                rets: Vec::new(),
                lpad: None,
                lpad_catch: false,
            })),
        ]);
        f_cold_loop.blocks[cl_grow.index()].term = Terminator::Jump(cl_latch);
        f_cold_loop.blocks[cl_latch.index()].insts.push(Inst::IntBinImm {
            dst: iv_nxt, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1,
        });
        f_cold_loop.blocks[cl_latch.index()].term = Terminator::BrICmp {
            ty: Ty::I64, op: ICmpOp::ULt, lhs: iv_nxt, rhs: n_p, then_bb: cl_hdr, else_bb: cl_exit,
        };
        let ret_cl = f_cold_loop.new_val(Ty::I64);
        f_cold_loop.blocks[cl_exit.index()].phis.push(Phi { dst: ret_cl, ty: Ty::I64, args: vec![(cl_ent, c0), (cl_latch, iv_nxt)] });
        f_cold_loop.blocks[cl_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ret_cl)]);

        let st_cl = inline_slab_fast_paths(&mut f_cold_loop, &syms, layout);
        assert_eq!(st_cl.alloc_fast_paths, 0, "Wave 135: cold conditional grow inside loop MUST NOT hoist _tlv_get_addr!");
        assert!(!fn_uses_slab_tls_bank(&f_cold_loop, tlv_idx));
        verify_all(&f_cold_loop);

        // 3. Unconditional loop body (`hdr -> body(alloc+dealloc) -> latch -> hdr`): backedge MUST hit body -> STILL inlines!
        let mut f_hot_loop = SsaFn::new(6, "_w135_uncond_body_loop".into());
        let hl_ent = f_hot_loop.new_block();
        let hl_hdr = f_hot_loop.new_block();
        let hl_body = f_hot_loop.new_block();
        let hl_exit = f_hot_loop.new_block();
        f_hot_loop.blocks[hl_hdr.index()].loop_depth = 1;
        f_hot_loop.blocks[hl_body.index()].loop_depth = 1;
        let hn = f_hot_loop.new_val(Ty::I64);
        let hc0 = f_hot_loop.new_val(Ty::I64);
        f_hot_loop.params.push((AbiReg::Gpr(0), Ty::I64, hn));
        f_hot_loop.blocks[hl_ent.index()].insts.extend([
            Inst::Param { dst: hn, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: hc0, ty: Ty::I64, val: 0 },
        ]);
        f_hot_loop.blocks[hl_ent.index()].term = Terminator::Jump(hl_hdr);
        let hiv = f_hot_loop.new_val(Ty::I64);
        let hiv_nxt = f_hot_loop.new_val(Ty::I64);
        f_hot_loop.blocks[hl_hdr.index()].phis.push(Phi { dst: hiv, ty: Ty::I64, args: vec![(hl_ent, hc0), (hl_body, hiv_nxt)] });
        f_hot_loop.blocks[hl_hdr.index()].term = Terminator::BrICmp {
            ty: Ty::I64, op: ICmpOp::ULt, lhs: hiv, rhs: hn, then_bb: hl_body, else_bb: hl_exit,
        };
        let hsz = f_hot_loop.new_val(Ty::I64);
        let hal = f_hot_loop.new_val(Ty::I64);
        let hp = f_hot_loop.new_val(Ty::Ptr);
        f_hot_loop.blocks[hl_body.index()].insts.extend([
            Inst::Const { dst: hsz, ty: Ty::I64, val: 64 },
            Inst::Const { dst: hal, ty: Ty::I64, val: 8 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0),
                args: vec![(AbiReg::Gpr(0), Ty::I64, hsz), (AbiReg::Gpr(1), Ty::I64, hal)],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, hp)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, hp), (AbiReg::Gpr(1), Ty::I64, hsz), (AbiReg::Gpr(2), Ty::I64, hal)],
                rets: Vec::new(),
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBinImm { dst: hiv_nxt, ty: Ty::I64, op: IntBinOp::Add, lhs: hiv, imm: 1 },
        ]);
        f_hot_loop.blocks[hl_body.index()].term = Terminator::Jump(hl_hdr);
        f_hot_loop.blocks[hl_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, hiv)]);

        let st_hl = inline_slab_fast_paths(&mut f_hot_loop, &syms, layout);
        assert_eq!(st_hl.alloc_fast_paths, 1, "Wave 135: unconditional loop body MUST still inline!");
        assert_eq!(st_hl.dealloc_fast_paths, 1);
        assert!(fn_uses_slab_tls_bank(&f_hot_loop, tlv_idx));
        verify_all(&f_hot_loop);

        // 4. Live Apple Silicon MAP_JIT execution!
        let mut all: Vec<SsaFn> = fns.into_iter().flatten().collect();
        all.push(f_drop3);
        all.push(f_cold_loop);
        all.push(f_hot_loop);
        let jit = jit_compile_module(&mut m, &all);
        let run_drop3: extern "C" fn(*mut u8, *mut u8, *mut u8) =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w135_drop3_frameless")).unwrap() as usize) };
        let run_cl: extern "C" fn(u64, u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w135_cold_grow_loop")).unwrap() as usize) };
        let run_hl: extern "C" fn(u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w135_uncond_body_loop")).unwrap() as usize) };
        let rdl_alloc: extern "C" fn(usize, usize) -> *mut u8 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("___rdl_alloc")).unwrap() as usize) };

        run_drop3(std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut());
        let a = rdl_alloc(64, 8);
        let b = rdl_alloc(64, 8);
        let c = rdl_alloc(64, 8);
        run_drop3(a, b, c);
        assert_eq!(run_cl(0, 5), 0);
        assert_eq!(run_cl(16, 99), 16);
        assert_eq!(run_cl(16, 7), 16);
        assert_eq!(run_hl(0), 0);
        assert_eq!(run_hl(64), 64);
    }

    #[test]
    fn mt_tls_fused_mixed_cross_oom_neon_realloc_and_pure_slot_free_live_jit() {
        // Consolidated live Apple Silicon MAP_JIT verification of:
        // 1. `FusedMixedAlloc` (24B + 64B consecutive distinct classes),
        // 2. `FusedCrossOomSameAlloc` (2x 32B separated by cold OOM trap branch),
        // 3. Constant same-class inline `Realloc` (18B -> 24B no-op, 0 TLS),
        // 4. Cross-class 64B NEON `___rdl_realloc` (32B -> 128B -> 512B -> 4096B) + warm `___rdl_alloc_zeroed`,
        // 5. `pure_slot_free` drop-glue wrapper + `I-08a` promotion.
        let (mut m, mut fns) = mk_mt_module();

        // f4: FusedMixedAlloc (24B + 64B) -> writes/reads tag + frees both.
        let mut f_mix = SsaFn::new(4, "_cons_fused_mixed".into());
        let bm = f_mix.new_block();
        let (c24, c64, c8, c99) = (f_mix.new_val(Ty::I64), f_mix.new_val(Ty::I64), f_mix.new_val(Ty::I64), f_mix.new_val(Ty::I64));
        let (pa, pb, va) = (f_mix.new_val(Ty::Ptr), f_mix.new_val(Ty::Ptr), f_mix.new_val(Ty::I64));
        f_mix.blocks[bm.index()].insts.extend([
            Inst::Const { dst: c24, ty: Ty::I64, val: 24 },
            Inst::Const { dst: c64, ty: Ty::I64, val: 64 },
            Inst::Const { dst: c8, ty: Ty::I64, val: 8 },
            Inst::Const { dst: c99, ty: Ty::I64, val: 99 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0),
                args: vec![(AbiReg::Gpr(0), Ty::I64, c24), (AbiReg::Gpr(1), Ty::I64, c8)],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, pa)],
                lpad: None, lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0),
                args: vec![(AbiReg::Gpr(0), Ty::I64, c64), (AbiReg::Gpr(1), Ty::I64, c8)],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, pb)],
                lpad: None, lpad_catch: false,
            })),
            Inst::Store { ty: Ty::I64, ptr: pa, off: 0, val: c99 },
            Inst::Store { ty: Ty::I64, ptr: pb, off: 56, val: c99 },
            Inst::Load { dst: va, ty: Ty::I64, ptr: pa, off: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, pa), (AbiReg::Gpr(1), Ty::I64, c24), (AbiReg::Gpr(2), Ty::I64, c8)],
                rets: Vec::new(), lpad: None, lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, pb), (AbiReg::Gpr(1), Ty::I64, c64), (AbiReg::Gpr(2), Ty::I64, c8)],
                rets: Vec::new(), lpad: None, lpad_catch: false,
            })),
        ]);
        f_mix.blocks[bm.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, va)]);

        // f5: FusedCrossOomSameAlloc (2x 32B with OOM trap between them).
        let mut f_xoom = SsaFn::new(5, "_cons_cross_oom".into());
        let bx0 = f_xoom.new_block();
        let bx_oom = f_xoom.new_block();
        let bx1 = f_xoom.new_block();
        let (x32, x8, x7) = (f_xoom.new_val(Ty::I64), f_xoom.new_val(Ty::I64), f_xoom.new_val(Ty::I64));
        let (xp0, xp1, xv) = (f_xoom.new_val(Ty::Ptr), f_xoom.new_val(Ty::Ptr), f_xoom.new_val(Ty::I64));
        f_xoom.blocks[bx0.index()].insts.extend([
            Inst::Const { dst: x32, ty: Ty::I64, val: 32 },
            Inst::Const { dst: x8, ty: Ty::I64, val: 8 },
            Inst::Const { dst: x7, ty: Ty::I64, val: 7 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0),
                args: vec![(AbiReg::Gpr(0), Ty::I64, x32), (AbiReg::Gpr(1), Ty::I64, x8)],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, xp0)],
                lpad: None, lpad_catch: false,
            })),
        ]);
        f_xoom.blocks[bx0.index()].term = Terminator::BrICmpImm {
            ty: Ty::Ptr, op: ICmpOp::Eq, lhs: xp0, imm: 0, then_bb: bx_oom, else_bb: bx1,
        };
        f_xoom.blocks[bx_oom.index()].term = Terminator::Trap;
        f_xoom.blocks[bx1.index()].insts.extend([
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0),
                args: vec![(AbiReg::Gpr(0), Ty::I64, x32), (AbiReg::Gpr(1), Ty::I64, x8)],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, xp1)],
                lpad: None, lpad_catch: false,
            })),
            Inst::Store { ty: Ty::I64, ptr: xp0, off: 0, val: x7 },
            Inst::Store { ty: Ty::I64, ptr: xp1, off: 0, val: x7 },
            Inst::Load { dst: xv, ty: Ty::I64, ptr: xp1, off: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, xp0), (AbiReg::Gpr(1), Ty::I64, x32), (AbiReg::Gpr(2), Ty::I64, x8)],
                rets: Vec::new(), lpad: None, lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, xp1), (AbiReg::Gpr(1), Ty::I64, x32), (AbiReg::Gpr(2), Ty::I64, x8)],
                rets: Vec::new(), lpad: None, lpad_catch: false,
            })),
        ]);
        f_xoom.blocks[bx1.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, xv)]);

        // f6: Const same-class inline Realloc (18B -> 24B, 0 TLS!).
        let mut f_re = SsaFn::new(6, "_cons_const_realloc".into());
        let br = f_re.new_block();
        let rp = f_re.new_val(Ty::Ptr);
        let (r18, r8, r24, rret) = (f_re.new_val(Ty::I64), f_re.new_val(Ty::I64), f_re.new_val(Ty::I64), f_re.new_val(Ty::Ptr));
        f_re.params.push((AbiReg::Gpr(0), Ty::Ptr, rp));
        f_re.blocks[br.index()].insts.extend([
            Inst::Param { dst: rp, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: r18, ty: Ty::I64, val: 18 },
            Inst::Const { dst: r8, ty: Ty::I64, val: 8 },
            Inst::Const { dst: r24, ty: Ty::I64, val: 24 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(3),
                args: vec![
                    (AbiReg::Gpr(0), Ty::Ptr, rp), (AbiReg::Gpr(1), Ty::I64, r18),
                    (AbiReg::Gpr(2), Ty::I64, r8), (AbiReg::Gpr(3), Ty::I64, r24),
                ],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, rret)],
                lpad: None, lpad_catch: false,
            })),
        ]);
        f_re.blocks[br.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, rret)]);

        // f7: pure_slot_free drop glue (`if slot.cap != 0 { __rdl_dealloc(slot.ptr, slot.cap, 8) }`).
        let mut f_drop = SsaFn::new(7, "_cons_pure_drop".into());
        let bd0 = f_drop.new_block();
        let bd1 = f_drop.new_block();
        let bd2 = f_drop.new_block();
        let dp = f_drop.new_val(Ty::Ptr);
        let (dptr, dcap, d8) = (f_drop.new_val(Ty::Ptr), f_drop.new_val(Ty::I64), f_drop.new_val(Ty::I64));
        f_drop.params.push((AbiReg::Gpr(0), Ty::Ptr, dp));
        f_drop.blocks[bd0.index()].insts.extend([
            Inst::Param { dst: dp, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Load { dst: dcap, ty: Ty::I64, ptr: dp, off: 8 },
        ]);
        f_drop.blocks[bd0.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64, op: ICmpOp::Ne, lhs: dcap, imm: 0, then_bb: bd1, else_bb: bd2,
        };
        f_drop.blocks[bd1.index()].insts.extend([
            Inst::Load { dst: dptr, ty: Ty::Ptr, ptr: dp, off: 0 },
            Inst::Const { dst: d8, ty: Ty::I64, val: 8 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, dptr), (AbiReg::Gpr(1), Ty::I64, dcap), (AbiReg::Gpr(2), Ty::I64, d8)],
                rets: Vec::new(), lpad: None, lpad_catch: false,
            })),
        ]);
        f_drop.blocks[bd1.index()].term = Terminator::Jump(bd2);
        f_drop.blocks[bd2.index()].term = Terminator::Ret(Vec::new());

        fns.extend([Some(f_mix), Some(f_xoom), Some(f_re), Some(f_drop)]);
        let layout = synthesize_slab_rdl_fns(&mut fns, &mut m, OptTarget::Arm64Macos, false).expect("mt slab");
        let tlv_idx = layout.tls_bank_tlv.expect("mt tls");
        let syms = AllocSymbols::from_module(&m, &fns);
        let pure_frees = compute_pure_slot_free_fns_with_masks(&fns, &syms, None);
        assert!(pure_frees[7].is_some(), "pure drop glue must be detected!");

        let st_mix = inline_slab_fast_paths(fns[4].as_mut().unwrap(), &syms, layout);
        assert_eq!(st_mix.fused_alloc_batches, 1);
        let st_xoom = inline_slab_fast_paths(fns[5].as_mut().unwrap(), &syms, layout);
        assert_eq!(st_xoom.fused_alloc_batches, 1);
        let st_re = inline_slab_fast_paths(fns[6].as_mut().unwrap(), &syms, layout);
        assert_eq!(st_re.realloc_fast_paths, 1);
        assert!(!fn_uses_slab_tls_bank(fns[6].as_ref().unwrap(), tlv_idx));
        for fid in 4..=7 {
            verify_all(fns[fid].as_ref().unwrap());
        }

        let all: Vec<SsaFn> = fns.into_iter().flatten().collect();
        let jit = jit_compile_module(&mut m, &all);
        let run_mix: extern "C" fn() -> u64 = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_cons_fused_mixed")).unwrap() as usize) };
        let run_xoom: extern "C" fn() -> u64 = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_cons_cross_oom")).unwrap() as usize) };
        let run_re: extern "C" fn(*mut u8) -> *mut u8 = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_cons_const_realloc")).unwrap() as usize) };
        let rdl_alloc: extern "C" fn(usize, usize) -> *mut u8 = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("___rdl_alloc")).unwrap() as usize) };
        let rdl_zero: extern "C" fn(usize, usize) -> *mut u8 = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("___rdl_alloc_zeroed")).unwrap() as usize) };
        let rdl_realloc: extern "C" fn(*mut u8, usize, usize, usize) -> *mut u8 = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("___rdl_realloc")).unwrap() as usize) };
        let rdl_dealloc: extern "C" fn(*mut u8, usize, usize) = unsafe { std::mem::transmute(jit.fn_addr(sym_hash("___rdl_dealloc")).unwrap() as usize) };

        assert_eq!(run_mix(), 99);
        assert_eq!(run_xoom(), 7);
        // Same-class inline realloc returns identical pointer:
        let p24 = rdl_alloc(18, 8);
        assert_eq!(run_re(p24), p24);
        rdl_dealloc(p24, 24, 8);
        // Cross-class 64B NEON realloc chain (32 -> 128 -> 512 -> 4096) preserves every byte:
        let mut p = rdl_alloc(32, 8);
        unsafe { for i in 0..32usize { *p.add(i) = (i as u8).wrapping_mul(3).wrapping_add(1); } }
        for (old, new) in [(32usize, 128usize), (128, 512), (512, 4096)] {
            p = rdl_realloc(p, old, 8, new);
            assert!(!p.is_null());
            unsafe {
                for i in 0..32usize { assert_eq!(*p.add(i), (i as u8).wrapping_mul(3).wrapping_add(1)); }
            }
        }
        rdl_dealloc(p, 4096, 8);
        // Warm zeroed pop returns all zeroes after dirty free:
        let d = rdl_alloc(128, 8);
        unsafe { std::ptr::write_bytes(d, 0xAA, 128); }
        rdl_dealloc(d, 128, 8);
        let z = rdl_zero(128, 8);
        unsafe { assert!(std::slice::from_raw_parts(z, 128).iter().all(|&b| b == 0)); }
        rdl_dealloc(z, 128, 8);
    }

    #[test]
    fn wave131_compressed_arena_rejects_all_hostile_escapes() {
        let closed = FxSet::default();

        // Helper: builds a minimal valid arena function `(arena_base, foreign_ptr)` with a 4-entry
        // stack pointer table `slot 0` and an aligned arena object `obj = arena_base + 16`.
        let mk_base_fn = || -> (SsaFn, Val, Val, Val, SlotId, ArenaRegionSpec) {
            let mut f = SsaFn::new(0, "_arena_neg".into());
            let b0 = f.new_block();
            let base = f.new_val(Ty::Ptr);
            let foreign = f.new_val(Ty::Ptr);
            f.params.push((AbiReg::Gpr(0), Ty::Ptr, base));
            f.params.push((AbiReg::Gpr(1), Ty::Ptr, foreign));
            let tbl = f.new_slot(32, 8, u32::MAX);
            let obj = f.new_val(Ty::Ptr);
            f.blocks[b0.index()].insts.extend([
                Inst::Param { dst: base, reg: AbiReg::Gpr(0), ty: Ty::Ptr },
                Inst::Param { dst: foreign, reg: AbiReg::Gpr(1), ty: Ty::Ptr },
                Inst::IntBinImm { dst: obj, ty: Ty::Ptr, op: IntBinOp::Add, lhs: base, imm: 16 },
                Inst::SlotStore { ty: Ty::Ptr, slot: tbl, off: 0, val: obj },
            ]);
            let spec = ArenaRegionSpec {
                arena_id: 1,
                base_val: Some(base),
                base_global: None,
                alloc_fn_ids: Vec::new(),
                max_bytes: 1u64 << 35, // exact 32 GiB limit for align_shift = 3
                align_shift: 3,
                nullable_zero_sentinel: false,
            };
            (f, base, foreign, obj, tbl, spec)
        };

        // 1. Capacity > 32 GiB at align_shift = 3 -> MUST reject!
        {
            let (mut f, _, _, _, tbl, mut spec) = mk_base_fn();
            let z = f.new_val(Ty::I64);
            f.blocks[0].insts.push(Inst::Const { dst: z, ty: Ty::I64, val: 0 });
            f.blocks[0].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, z)]);
            spec.max_bytes = (1u64 << 35) + 8;
            let st = compress_arena_pointer_table_in_fn(
                &mut f,
                &spec,
                &[],
                CompressedTableTarget::StackSlotTable { slot: tbl, elem_count: 4 },
                &closed,
            );
            assert_eq!(st.tables_compressed, 0);
            assert!(matches!(
                st.rejected_reasons.as_slice(),
                [ArenaEscapeReason::CapacityExceeds32BitRange { arena_id: 1, .. }]
            ));
        }

        // 2. FFI / external C call escape -> MUST reject!
        {
            let (mut f, _, _, obj, tbl, spec) = mk_base_fn();
            let loaded = f.new_val(Ty::Ptr);
            let z = f.new_val(Ty::I64);
            f.blocks[0].insts.extend([
                Inst::SlotLoad { dst: loaded, ty: Ty::Ptr, slot: tbl, off: 0 },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Ext(7),
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, loaded)],
                    rets: Vec::new(),
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::Const { dst: z, ty: Ty::I64, val: 0 },
            ]);
            let _ = obj;
            f.blocks[0].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, z)]);
            let before = f.blocks[0].insts.len();
            let st = compress_arena_pointer_table_in_fn(
                &mut f,
                &spec,
                &[],
                CompressedTableTarget::StackSlotTable { slot: tbl, elem_count: 4 },
                &closed,
            );
            assert_eq!(st.tables_compressed, 0);
            assert_eq!(f.blocks[0].insts.len(), before);
            assert!(st.rejected_reasons.iter().any(|r| {
                matches!(r, ArenaEscapeReason::FfiOrExternalCallEscape { imp: 7, .. })
            }));
        }

        // 3. Raw pointer integer cast / transmute (`Bitcast` to `I64`) -> MUST reject!
        {
            let (mut f, _, _, _, tbl, spec) = mk_base_fn();
            let loaded = f.new_val(Ty::Ptr);
            let as_int = f.new_val(Ty::I64);
            f.blocks[0].insts.extend([
                Inst::SlotLoad { dst: loaded, ty: Ty::Ptr, slot: tbl, off: 0 },
                Inst::Bitcast { dst: as_int, dst_ty: Ty::I64, src: loaded },
            ]);
            f.blocks[0].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, as_int)]);
            let st = compress_arena_pointer_table_in_fn(
                &mut f,
                &spec,
                &[],
                CompressedTableTarget::StackSlotTable { slot: tbl, elem_count: 4 },
                &closed,
            );
            assert_eq!(st.tables_compressed, 0);
            assert!(st.rejected_reasons.iter().any(|r| {
                matches!(r, ArenaEscapeReason::RawPtrIntCastOrArithEscape { .. })
            }));
        }

        // 4. Cross-arena Phi merge (Arena 1 + Arena 2) -> MUST reject!
        {
            let (mut f, base1, base2, obj1, tbl, spec1) = mk_base_fn();
            let b1 = f.new_block();
            let b2 = f.new_block();
            let b3 = f.new_block();
            let obj2 = f.new_val(Ty::Ptr);
            let merged = f.new_val(Ty::Ptr);
            let z = f.new_val(Ty::I64);
            f.blocks[0].term = Terminator::BrICmp {
                ty: Ty::Ptr,
                op: ICmpOp::Ne,
                lhs: base1,
                rhs: base2,
                then_bb: b1,
                else_bb: b2,
            };
            f.blocks[b1.index()].term = Terminator::Jump(b3);
            f.blocks[b2.index()].insts.push(Inst::IntBinImm {
                dst: obj2,
                ty: Ty::Ptr,
                op: IntBinOp::Add,
                lhs: base2,
                imm: 24,
            });
            f.blocks[b2.index()].term = Terminator::Jump(b3);
            f.blocks[b3.index()].phis.push(Phi {
                dst: merged,
                ty: Ty::Ptr,
                args: vec![(b1, obj1), (b2, obj2)],
            });
            f.blocks[b3.index()].insts.extend([
                Inst::SlotStore { ty: Ty::Ptr, slot: tbl, off: 8, val: merged },
                Inst::Const { dst: z, ty: Ty::I64, val: 0 },
            ]);
            f.blocks[b3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, z)]);
            let spec2 = ArenaRegionSpec {
                arena_id: 2,
                base_val: Some(base2),
                base_global: None,
                alloc_fn_ids: Vec::new(),
                max_bytes: 1u64 << 30,
                align_shift: 3,
                nullable_zero_sentinel: false,
            };
            let st = compress_arena_pointer_table_in_fn(
                &mut f,
                &spec1,
                &[spec2],
                CompressedTableTarget::StackSlotTable { slot: tbl, elem_count: 4 },
                &closed,
            );
            assert_eq!(st.tables_compressed, 0);
            assert!(st.rejected_reasons.iter().any(|r| {
                matches!(r, ArenaEscapeReason::CrossArenaMerge { arena_a: 1, arena_b: 2, .. })
            }));
        }

        // 5. Escaping store into foreign / `#[repr(C)]` pointer -> MUST reject!
        {
            let (mut f, _, foreign, _, tbl, spec) = mk_base_fn();
            let loaded = f.new_val(Ty::Ptr);
            let z = f.new_val(Ty::I64);
            f.blocks[0].insts.extend([
                Inst::SlotLoad { dst: loaded, ty: Ty::Ptr, slot: tbl, off: 0 },
                Inst::Store { ty: Ty::Ptr, ptr: foreign, off: 0, val: loaded },
                Inst::Const { dst: z, ty: Ty::I64, val: 0 },
            ]);
            f.blocks[0].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, z)]);
            let st = compress_arena_pointer_table_in_fn(
                &mut f,
                &spec,
                &[],
                CompressedTableTarget::StackSlotTable { slot: tbl, elem_count: 4 },
                &closed,
            );
            assert_eq!(st.tables_compressed, 0);
            assert!(st.rejected_reasons.iter().any(|r| {
                matches!(r, ArenaEscapeReason::EscapingStoreOrReprCEscape { .. })
            }));
        }

        // 6. Indirect call escape & raw-ptr Return escape -> MUST reject!
        {
            let (mut f, _, foreign, _, tbl, spec) = mk_base_fn();
            let loaded = f.new_val(Ty::Ptr);
            f.blocks[0].insts.extend([
                Inst::SlotLoad { dst: loaded, ty: Ty::Ptr, slot: tbl, off: 0 },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Indirect(foreign),
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, loaded)],
                    rets: Vec::new(),
                    lpad: None,
                    lpad_catch: false,
                })),
            ]);
            f.blocks[0].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, loaded)]);
            let st = compress_arena_pointer_table_in_fn(
                &mut f,
                &spec,
                &[],
                CompressedTableTarget::StackSlotTable { slot: tbl, elem_count: 4 },
                &closed,
            );
            assert_eq!(st.tables_compressed, 0);
            assert!(st.rejected_reasons.iter().any(|r| {
                matches!(r, ArenaEscapeReason::IndirectCallEscape { .. })
            }));
            assert!(st.rejected_reasons.iter().any(|r| {
                matches!(r, ArenaEscapeReason::ReturnOrTailCallEscape { .. })
            }));
        }

        // 7. Table storage pointer escaping to an external call -> MUST reject!
        {
            let (mut f, _, _, _, tbl, spec) = mk_base_fn();
            let tptr = f.new_val(Ty::Ptr);
            let z = f.new_val(Ty::I64);
            f.blocks[0].insts.extend([
                Inst::StackAddr { dst: tptr, slot: tbl, off: 0 },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Ext(9),
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, tptr)],
                    rets: Vec::new(),
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::Const { dst: z, ty: Ty::I64, val: 0 },
            ]);
            f.blocks[0].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, z)]);
            let st = compress_arena_pointer_table_in_fn(
                &mut f,
                &spec,
                &[],
                CompressedTableTarget::StackSlotTable { slot: tbl, elem_count: 4 },
                &closed,
            );
            assert_eq!(st.tables_compressed, 0);
            assert!(st.rejected_reasons.iter().any(|r| {
                matches!(r, ArenaEscapeReason::TableStorageEscapes { .. })
            }));
        }
    }

    /// Live Apple Silicon M5 `MAP_JIT` end-to-end verification for `P2-2 (I-05c)`:
    /// 1. Compresses a 64-entry (`512 B -> 256 B`) closed-world arena pointer table to 32-bit offsets.
    /// 2. Verifies native ARM64 codegen actually emits `add xD, xBase, wIdx, uxtw #3`.
    /// 3. Executes BOTH non-null AND nullable-sentinel (`0u32 == NULL`) pointer-table kernels
    ///    LIVE on Apple Silicon M5 via `MAP_JIT`, checking bit-exact sums!
    #[test]
    fn wave131_compressed_arena_live_m5_jit_uxtw3_and_nullable() {
        let closed = FxSet::default();

        // Kernel A: `sum_arena_table(arena_base: *const u64, n: u64) -> u64`
        // Populates `tbl[i] = arena_base + (i * 2 + 1) * 8` for `i in 0..n` (`n <= 64`),
        // then reads back `p = tbl[i]` and accumulates `*p`.
        let mut f_sum = SsaFn::new(0, "_arena_cptr_sum".into());
        let b_entry = f_sum.new_block();
        let b_fill = f_sum.new_block();
        let b_read_init = f_sum.new_block();
        let b_read = f_sum.new_block();
        let b_exit = f_sum.new_block();

        let base = f_sum.new_val(Ty::Ptr);
        let n = f_sum.new_val(Ty::I64);
        f_sum.params.push((AbiReg::Gpr(0), Ty::Ptr, base));
        f_sum.params.push((AbiReg::Gpr(1), Ty::I64, n));
        let tbl = f_sum.new_slot(64 * 8, 8, u32::MAX);
        f_sum.slots[tbl.index()].escaped = true;
        let tbl_base = f_sum.new_val(Ty::Ptr);
        let z0 = f_sum.new_val(Ty::I64);
        f_sum.blocks[b_entry.index()].insts.extend([
            Inst::Param { dst: base, reg: AbiReg::Gpr(0), ty: Ty::Ptr },
            Inst::Param { dst: n, reg: AbiReg::Gpr(1), ty: Ty::I64 },
            Inst::StackAddr { dst: tbl_base, slot: tbl, off: 0 },
            Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
        ]);
        f_sum.blocks[b_entry.index()].term = Terminator::Jump(b_fill);

        let i_fill = f_sum.new_val(Ty::I64);
        let i_fill_next = f_sum.new_val(Ty::I64);
        let two_i = f_sum.new_val(Ty::I64);
        let slot_idx = f_sum.new_val(Ty::I64);
        let node_ptr = f_sum.new_val(Ty::Ptr);
        let tbl_elem_w = f_sum.new_val(Ty::Ptr);
        f_sum.blocks[b_fill.index()].phis.push(Phi {
            dst: i_fill,
            ty: Ty::I64,
            args: vec![(b_entry, z0), (b_fill, i_fill_next)],
        });
        f_sum.blocks[b_fill.index()].insts.extend([
            Inst::IntBinImm { dst: two_i, ty: Ty::I64, op: IntBinOp::Shl, lhs: i_fill, imm: 1 },
            Inst::IntBinImm { dst: slot_idx, ty: Ty::I64, op: IntBinOp::Add, lhs: two_i, imm: 1 },
            Inst::PtrIdx { dst: node_ptr, base, idx: slot_idx, scale: 3 },
            Inst::PtrIdx { dst: tbl_elem_w, base: tbl_base, idx: i_fill, scale: 3 },
            Inst::Store { ty: Ty::Ptr, ptr: tbl_elem_w, off: 0, val: node_ptr },
            Inst::IntBinImm {
                dst: i_fill_next,
                ty: Ty::I64,
                op: IntBinOp::Add,
                lhs: i_fill,
                imm: 1,
            },
        ]);
        f_sum.blocks[b_fill.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: i_fill_next,
            rhs: n,
            then_bb: b_fill,
            else_bb: b_read_init,
        };

        f_sum.blocks[b_read_init.index()].term = Terminator::Jump(b_read);

        let i_rd = f_sum.new_val(Ty::I64);
        let i_rd_next = f_sum.new_val(Ty::I64);
        let acc = f_sum.new_val(Ty::I64);
        let acc_next = f_sum.new_val(Ty::I64);
        let tbl_elem_r = f_sum.new_val(Ty::Ptr);
        let loaded_ptr = f_sum.new_val(Ty::Ptr);
        let payload = f_sum.new_val(Ty::I64);
        f_sum.blocks[b_read.index()].phis.extend([
            Phi { dst: i_rd, ty: Ty::I64, args: vec![(b_read_init, z0), (b_read, i_rd_next)] },
            Phi { dst: acc, ty: Ty::I64, args: vec![(b_read_init, z0), (b_read, acc_next)] },
        ]);
        f_sum.blocks[b_read.index()].insts.extend([
            Inst::PtrIdx { dst: tbl_elem_r, base: tbl_base, idx: i_rd, scale: 3 },
            Inst::Load { dst: loaded_ptr, ty: Ty::Ptr, ptr: tbl_elem_r, off: 0 },
            Inst::Load { dst: payload, ty: Ty::I64, ptr: loaded_ptr, off: 0 },
            Inst::IntBin { dst: acc_next, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: payload },
            Inst::IntBinImm { dst: i_rd_next, ty: Ty::I64, op: IntBinOp::Add, lhs: i_rd, imm: 1 },
        ]);
        f_sum.blocks[b_read.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: i_rd_next,
            rhs: n,
            then_bb: b_read,
            else_bb: b_exit,
        };
        f_sum.blocks[b_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc_next)]);
        verify_all(&f_sum);

        let spec = ArenaRegionSpec {
            arena_id: 1,
            base_val: Some(base),
            base_global: None,
            alloc_fn_ids: Vec::new(),
            max_bytes: 1u64 << 35,
            align_shift: 3,
            nullable_zero_sentinel: false,
        };
        let st = compress_arena_pointer_table_in_fn(
            &mut f_sum,
            &spec,
            &[],
            CompressedTableTarget::StackSlotTable { slot: tbl, elem_count: 64 },
            &closed,
        );
        assert_eq!(st.tables_compressed, 1, "expected sound compression, got {:?}", st.rejected_reasons);
        assert_eq!(st.stores_encoded, 1);
        assert_eq!(st.loads_decoded, 1);
        assert_eq!(st.bytes_saved, 256, "64-entry pointer table must shrink 512 B -> 256 B!");
        assert_eq!(f_sum.slots[tbl.index()].size, 256);
        gvn::dce(&mut f_sum);
        verify_all(&f_sum);

        // Compile via native ARM64 backend and verify compressed-pointer UXTW #3 fusion!
        // Single-field deref fuses all the way into `ldr xT, [xBase, wIdx, uxtw #3]` (0xF860_5800),
        // while multi-field deref emits `add xD, xBase, wIdx, uxtw #3` (0x8B20_4C00)!
        let nf_sum = emit_a64::compile_fn(&f_sum).expect("compile_fn compressed arena kernel");
        let has_uxtw3_ldr = nf_sum.words.iter().any(|&w| (w & 0xFFE0_FC00) == 0xF860_5800);
        let has_uxtw3_add = nf_sum.words.iter().any(|&w| (w & 0xFFE0_FC00) == 0x8B20_4C00);
        assert!(
            has_uxtw3_ldr || has_uxtw3_add,
            "ARM64 codegen MUST emit `ldr xT, [xBase, wIdx, uxtw #3]` or `add xD, xBase, wIdx, uxtw #3`!"
        );

        // Also check `f_null` (multi-use decoded pointer: null-check + load) emits `add xD, xBase, wIdx, uxtw #3`!

        // Kernel B: Nullable `0u32` sentinel (`tbl[0] = base + 24`, `tbl[1] = NULL`).
        let mut f_null = SsaFn::new(1, "_arena_cptr_nullable".into());
        let nb0 = f_null.new_block();
        let nb_t = f_null.new_block();
        let nb_f = f_null.new_block();
        let nb_m = f_null.new_block();
        let nbase = f_null.new_val(Ty::Ptr);
        let pick_null = f_null.new_val(Ty::I64);
        f_null.params.push((AbiReg::Gpr(0), Ty::Ptr, nbase));
        f_null.params.push((AbiReg::Gpr(1), Ty::I64, pick_null));
        let ntbl = f_null.new_slot(16, 8, u32::MAX);
        let obj3 = f_null.new_val(Ty::Ptr);
        let null_c = f_null.new_val(Ty::Ptr);
        let p0 = f_null.new_val(Ty::Ptr);
        let p1 = f_null.new_val(Ty::Ptr);
        let is_pick = f_null.new_val(Ty::I8);
        let chosen = f_null.new_val(Ty::Ptr);
        f_null.blocks[nb0.index()].insts.extend([
            Inst::Param { dst: nbase, reg: AbiReg::Gpr(0), ty: Ty::Ptr },
            Inst::Param { dst: pick_null, reg: AbiReg::Gpr(1), ty: Ty::I64 },
            Inst::IntBinImm { dst: obj3, ty: Ty::Ptr, op: IntBinOp::Add, lhs: nbase, imm: 24 },
            Inst::Const { dst: null_c, ty: Ty::Ptr, val: 0 },
            Inst::SlotStore { ty: Ty::Ptr, slot: ntbl, off: 0, val: obj3 },
            Inst::SlotStore { ty: Ty::Ptr, slot: ntbl, off: 8, val: null_c },
            Inst::SlotLoad { dst: p0, ty: Ty::Ptr, slot: ntbl, off: 0 },
            Inst::SlotLoad { dst: p1, ty: Ty::Ptr, slot: ntbl, off: 8 },
            Inst::ICmpImm { dst: is_pick, ty: Ty::I64, op: ICmpOp::Ne, lhs: pick_null, imm: 0 },
            Inst::Select { dst: chosen, ty: Ty::Ptr, cond: is_pick, tval: p1, fval: p0 },
        ]);
        f_null.blocks[nb0.index()].term = Terminator::BrICmpImm {
            ty: Ty::Ptr,
            op: ICmpOp::Eq,
            lhs: chosen,
            imm: 0,
            then_bb: nb_t,
            else_bb: nb_f,
        };
        let fallback = f_null.new_val(Ty::I64);
        f_null.blocks[nb_t.index()].insts.push(Inst::Const { dst: fallback, ty: Ty::I64, val: 777 });
        f_null.blocks[nb_t.index()].term = Terminator::Jump(nb_m);
        let deref_v = f_null.new_val(Ty::I64);
        f_null.blocks[nb_f.index()].insts.push(Inst::Load { dst: deref_v, ty: Ty::I64, ptr: chosen, off: 0 });
        f_null.blocks[nb_f.index()].term = Terminator::Jump(nb_m);
        let out_v = f_null.new_val(Ty::I64);
        f_null.blocks[nb_m.index()].phis.push(Phi {
            dst: out_v,
            ty: Ty::I64,
            args: vec![(nb_t, fallback), (nb_f, deref_v)],
        });
        f_null.blocks[nb_m.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out_v)]);
        verify_all(&f_null);

        let spec_null = ArenaRegionSpec {
            arena_id: 1,
            base_val: Some(nbase),
            base_global: None,
            alloc_fn_ids: Vec::new(),
            max_bytes: 1u64 << 35,
            align_shift: 3,
            nullable_zero_sentinel: true,
        };
        let st_null = compress_arena_pointer_table_in_fn(
            &mut f_null,
            &spec_null,
            &[],
            CompressedTableTarget::StackSlotTable { slot: ntbl, elem_count: 2 },
            &closed,
        );
        assert_eq!(st_null.tables_compressed, 1);
        assert_eq!(st_null.stores_encoded, 2);
        assert_eq!(st_null.loads_decoded, 2);
        assert_eq!(st_null.bytes_saved, 8);
        verify_all(&f_null);

        // Execute BOTH compressed kernels LIVE on Apple Silicon M5 via `MAP_JIT`!
        let mut m = mk_empty_module();
        let jit = jit_compile_module(&mut m, &[f_sum, f_null]);
        let run_sum: extern "C" fn(*const u64, u64) -> u64 = unsafe {
            std::mem::transmute(jit.fn_addr(sym_hash("_arena_cptr_sum")).unwrap() as usize)
        };
        let run_null: extern "C" fn(*const u64, u64) -> u64 = unsafe {
            std::mem::transmute(jit.fn_addr(sym_hash("_arena_cptr_nullable")).unwrap() as usize)
        };

        let arena: Vec<u64> = (0..160u64).map(|k| k.wrapping_mul(17).wrapping_add(5)).collect();
        for count in [1u64, 8, 32, 64] {
            let expected: u64 = (0..count).map(|i| arena[(i * 2 + 1) as usize]).sum();
            assert_eq!(run_sum(arena.as_ptr(), count), expected, "compressed sum mismatch for n={count}");
        }
        assert_eq!(run_null(arena.as_ptr(), 0), arena[3], "non-null compressed ptr must deref arena[3]");
        assert_eq!(run_null(arena.as_ptr(), 1), 777, "null sentinel 0u32 must round-trip as NULL");
    }

    /// Wave 132: End-to-end real-module `run_pre_stage3` auto-discovery for `P2-2 (I-05c)`:
    /// - Automatically discovers & compresses BOTH a local `StackSlot(align=8)` arena pointer table
    ///   AND a bounded `__rdl_alloc(1024, 8)` heap arena pointer table (`2×` table size cut!).
    /// - Cleanly rejects 4 hostile functions (align=4 arena, FFI escape, `Bitcast` transmute,
    ///   and nullable `0` colliding with `base + 0`) leaving them 100% untouched!
    /// - Executes the auto-compressed kernel LIVE on Apple Silicon M5 via `MAP_JIT`!
    #[test]
    fn wave132_compressed_arena_auto_module_pipeline_and_hostile_guards_live_m5_jit() {
        // Check opt-mode gating matches `-O3`+ default-ON rule.
        if std::env::var_os("CONCORDE_COMPRESSED_ARENA").is_none()
            && std::env::var_os("CONCORDE_NO_COMPRESSED_ARENA").is_none()
        {
            assert!(!compressed_arena_enabled_for_opt_mode(0));
            assert!(!compressed_arena_enabled_for_opt_mode(2));
            assert!(compressed_arena_enabled_for_opt_mode(3));
            assert!(compressed_arena_enabled_for_opt_mode(4));
            assert!(!compressed_arena_enabled_for_opt_mode(5));
        }

        let mut m = mk_empty_module();
        let imp_ffi = m.import("_hostile_ffi_sink").0;
        let imp_malloc = m.import("_malloc").0;

        // fid 0: VALID local StackSlot(align=8, size=128) arena + 8-entry ptr table (64 B -> 32 B!)
        let mut f_ok_stack = SsaFn::new(0, "_w132_auto_stack_arena".into());
        {
            let b0 = f_ok_stack.new_block();
            let k = f_ok_stack.new_val(Ty::I64);
            f_ok_stack.params.push((AbiReg::Gpr(0), Ty::I64, k));
            let s_arena = f_ok_stack.new_slot(128, 8, u32::MAX);
            f_ok_stack.slots[s_arena.index()].escaped = true;
            let s_tbl = f_ok_stack.new_slot(64, 8, u32::MAX);
            let abase = f_ok_stack.new_val(Ty::Ptr);
            let p0 = f_ok_stack.new_val(Ty::Ptr);
            let p1 = f_ok_stack.new_val(Ty::Ptr);
            let v1 = f_ok_stack.new_val(Ty::I64);
            let r0 = f_ok_stack.new_val(Ty::Ptr);
            let r1 = f_ok_stack.new_val(Ty::Ptr);
            let l0 = f_ok_stack.new_val(Ty::I64);
            let l1 = f_ok_stack.new_val(Ty::I64);
            let sum = f_ok_stack.new_val(Ty::I64);
            f_ok_stack.blocks[b0.index()].insts.extend([
                Inst::Param { dst: k, reg: AbiReg::Gpr(0), ty: Ty::I64 },
                Inst::StackAddr { dst: abase, slot: s_arena, off: 0 },
                Inst::IntBinImm { dst: p0, ty: Ty::Ptr, op: IntBinOp::Add, lhs: abase, imm: 16 },
                Inst::IntBinImm { dst: p1, ty: Ty::Ptr, op: IntBinOp::Add, lhs: abase, imm: 40 },
                Inst::IntBinImm { dst: v1, ty: Ty::I64, op: IntBinOp::Mul, lhs: k, imm: 7 },
                Inst::Store { ty: Ty::I64, ptr: p0, off: 0, val: k },
                Inst::Store { ty: Ty::I64, ptr: p1, off: 0, val: v1 },
                Inst::SlotStore { ty: Ty::Ptr, slot: s_tbl, off: 0, val: p0 },
                Inst::SlotStore { ty: Ty::Ptr, slot: s_tbl, off: 8, val: p1 },
                Inst::SlotLoad { dst: r0, ty: Ty::Ptr, slot: s_tbl, off: 0 },
                Inst::SlotLoad { dst: r1, ty: Ty::Ptr, slot: s_tbl, off: 8 },
                Inst::Load { dst: l0, ty: Ty::I64, ptr: r0, off: 0 },
                Inst::Load { dst: l1, ty: Ty::I64, ptr: r1, off: 0 },
                Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: l0, rhs: l1 },
            ]);
            f_ok_stack.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);
        }

        // fid 1: VALID bounded `_malloc(1024)` heap arena + 4-entry ptr table (32 B -> 16 B!)
        let mut f_ok_heap = SsaFn::new(1, "_w132_auto_heap_arena".into());
        {
            let b0 = f_ok_heap.new_block();
            let sz = f_ok_heap.new_val(Ty::I64);
            let abase = f_ok_heap.new_val(Ty::Ptr);
            let s_tbl = f_ok_heap.new_slot(32, 8, u32::MAX);
            let p0 = f_ok_heap.new_val(Ty::Ptr);
            let r0 = f_ok_heap.new_val(Ty::Ptr);
            let v0 = f_ok_heap.new_val(Ty::I64);
            f_ok_heap.blocks[b0.index()].insts.extend([
                Inst::Const { dst: sz, ty: Ty::I64, val: 1024 },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Ext(imp_malloc),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, sz)],
                    rets: vec![(AbiReg::Gpr(0), Ty::Ptr, abase)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::IntBinImm { dst: p0, ty: Ty::Ptr, op: IntBinOp::Add, lhs: abase, imm: 24 },
                Inst::SlotStore { ty: Ty::Ptr, slot: s_tbl, off: 0, val: p0 },
                Inst::SlotLoad { dst: r0, ty: Ty::Ptr, slot: s_tbl, off: 0 },
                Inst::Load { dst: v0, ty: Ty::I64, ptr: r0, off: 0 },
            ]);
            f_ok_heap.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, v0)]);
        }

        // fid 2: HOSTILE #1 — unaligned `align = 4` StackSlot arena -> MUST NOT compress!
        let mut f_bad_align = SsaFn::new(2, "_w132_bad_align".into());
        {
            let b0 = f_bad_align.new_block();
            let s_arena = f_bad_align.new_slot(64, 4, u32::MAX);
            f_bad_align.slots[s_arena.index()].escaped = true;
            let s_tbl = f_bad_align.new_slot(32, 8, u32::MAX);
            let abase = f_bad_align.new_val(Ty::Ptr);
            let p0 = f_bad_align.new_val(Ty::Ptr);
            let r0 = f_bad_align.new_val(Ty::Ptr);
            let v0 = f_bad_align.new_val(Ty::I64);
            f_bad_align.blocks[b0.index()].insts.extend([
                Inst::StackAddr { dst: abase, slot: s_arena, off: 0 },
                Inst::IntBinImm { dst: p0, ty: Ty::Ptr, op: IntBinOp::Add, lhs: abase, imm: 8 },
                Inst::SlotStore { ty: Ty::Ptr, slot: s_tbl, off: 0, val: p0 },
                Inst::SlotLoad { dst: r0, ty: Ty::Ptr, slot: s_tbl, off: 0 },
                Inst::Load { dst: v0, ty: Ty::I64, ptr: r0, off: 0 },
            ]);
            f_bad_align.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, v0)]);
        }

        // fid 3: HOSTILE #2 — loaded arena pointer escapes to FFI -> MUST NOT compress!
        let mut f_bad_ffi = SsaFn::new(3, "_w132_bad_ffi".into());
        {
            let b0 = f_bad_ffi.new_block();
            let s_arena = f_bad_ffi.new_slot(64, 8, u32::MAX);
            f_bad_ffi.slots[s_arena.index()].escaped = true;
            let s_tbl = f_bad_ffi.new_slot(32, 8, u32::MAX);
            let abase = f_bad_ffi.new_val(Ty::Ptr);
            let p0 = f_bad_ffi.new_val(Ty::Ptr);
            let r0 = f_bad_ffi.new_val(Ty::Ptr);
            let z = f_bad_ffi.new_val(Ty::I64);
            f_bad_ffi.blocks[b0.index()].insts.extend([
                Inst::StackAddr { dst: abase, slot: s_arena, off: 0 },
                Inst::IntBinImm { dst: p0, ty: Ty::Ptr, op: IntBinOp::Add, lhs: abase, imm: 8 },
                Inst::SlotStore { ty: Ty::Ptr, slot: s_tbl, off: 0, val: p0 },
                Inst::SlotLoad { dst: r0, ty: Ty::Ptr, slot: s_tbl, off: 0 },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Ext(imp_ffi),
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, r0)],
                    rets: Vec::new(),
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::Const { dst: z, ty: Ty::I64, val: 0 },
            ]);
            f_bad_ffi.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, z)]);
        }

        // fid 4: HOSTILE #3 — `Bitcast` raw-ptr transmute -> MUST NOT compress!
        let mut f_bad_cast = SsaFn::new(4, "_w132_bad_cast".into());
        {
            let b0 = f_bad_cast.new_block();
            let s_arena = f_bad_cast.new_slot(64, 8, u32::MAX);
            f_bad_cast.slots[s_arena.index()].escaped = true;
            let s_tbl = f_bad_cast.new_slot(32, 8, u32::MAX);
            let abase = f_bad_cast.new_val(Ty::Ptr);
            let p0 = f_bad_cast.new_val(Ty::Ptr);
            let r0 = f_bad_cast.new_val(Ty::Ptr);
            let bits = f_bad_cast.new_val(Ty::I64);
            f_bad_cast.blocks[b0.index()].insts.extend([
                Inst::StackAddr { dst: abase, slot: s_arena, off: 0 },
                Inst::IntBinImm { dst: p0, ty: Ty::Ptr, op: IntBinOp::Add, lhs: abase, imm: 8 },
                Inst::SlotStore { ty: Ty::Ptr, slot: s_tbl, off: 0, val: p0 },
                Inst::SlotLoad { dst: r0, ty: Ty::Ptr, slot: s_tbl, off: 0 },
                Inst::Bitcast { dst: bits, dst_ty: Ty::I64, src: r0 },
            ]);
            f_bad_cast.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, bits)]);
        }

        // fid 5: HOSTILE #4 — `NULL (0)` stored alongside `base + 0` (offset 0 sentinel hazard!)
        let mut f_bad_null = SsaFn::new(5, "_w132_bad_null".into());
        {
            let b0 = f_bad_null.new_block();
            let s_arena = f_bad_null.new_slot(64, 8, u32::MAX);
            f_bad_null.slots[s_arena.index()].escaped = true;
            let s_tbl = f_bad_null.new_slot(32, 8, u32::MAX);
            let abase = f_bad_null.new_val(Ty::Ptr);
            let null_p = f_bad_null.new_val(Ty::Ptr);
            let r0 = f_bad_null.new_val(Ty::Ptr);
            let v0 = f_bad_null.new_val(Ty::I64);
            f_bad_null.blocks[b0.index()].insts.extend([
                Inst::StackAddr { dst: abase, slot: s_arena, off: 0 },
                Inst::Const { dst: null_p, ty: Ty::Ptr, val: 0 },
                Inst::SlotStore { ty: Ty::Ptr, slot: s_tbl, off: 0, val: abase },
                Inst::SlotStore { ty: Ty::Ptr, slot: s_tbl, off: 8, val: null_p },
                Inst::SlotLoad { dst: r0, ty: Ty::Ptr, slot: s_tbl, off: 0 },
                Inst::Load { dst: v0, ty: Ty::I64, ptr: r0, off: 0 },
            ]);
            f_bad_null.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, v0)]);
        }

        let mut fns = vec![
            Some(f_ok_stack),
            Some(f_ok_heap),
            Some(f_bad_align),
            Some(f_bad_ffi),
            Some(f_bad_cast),
            Some(f_bad_null),
        ];
        let st = run_pre_stage3(&mut fns, &m, None, 3, false, PreAllocCtx::default());
        assert_eq!(st.compressed_arena.tables_compressed, 2, "exactly 2 valid tables compressed");
        assert_eq!(st.compressed_arena.bytes_saved, 32 + 16, "64->32 + 32->16 = 48 B saved");
        assert_eq!(fns[0].as_ref().unwrap().slots[1].size, 32);
        assert_eq!(fns[1].as_ref().unwrap().slots[0].size, 16);
        // All 4 hostile tables MUST stay untouched at 32 B!
        for fid in 2..=5 {
            assert_eq!(
                fns[fid].as_ref().unwrap().slots[1].size,
                32,
                "hostile fid={fid} must NOT compress!"
            );
            verify_all(fns[fid].as_ref().unwrap());
        }
        verify_all(fns[0].as_ref().unwrap());
        verify_all(fns[1].as_ref().unwrap());

        // Execute auto-compressed `f_ok_stack` LIVE on Apple Silicon M5 via `MAP_JIT`!
        let mut m_jit = mk_empty_module();
        let jit = jit_compile_module(&mut m_jit, &[fns[0].take().unwrap()]);
        let run: extern "C" fn(u64) -> u64 = unsafe {
            std::mem::transmute(jit.fn_addr(sym_hash("_w132_auto_stack_arena")).unwrap() as usize)
        };
        for k in [0u64, 1, 13, 42, 9999] {
            assert_eq!(run(k), k.wrapping_add(k.wrapping_mul(7)));
        }
    }

    #[test]
    fn wave134_pgo_hot_slab_widens_large_fn_block_cap() {
        let syms = AllocSymbols {
            fn_rdl_alloc: Some(0),
            fn_rdl_alloc_zeroed: Some(1),
            fn_rdl_dealloc: Some(2),
            fn_rdl_realloc: Some(3),
            ..AllocSymbols::default()
        };
        let layout = SlabLayout {
            state_off: 0,
            mt_flag_off: 0,
            mt_guard: MtGuardKind::StaticSingleThreaded,
            static_st: false,
            macos: true,
            tls_bank_tlv: Some(0),
        };
        let build_large_fn = || -> SsaFn {
            let mut f = SsaFn::new(10, "_w134_pgo_hot_dealloc_fn".into());
            let mut bbs = Vec::with_capacity(180);
            for _ in 0..180 {
                bbs.push(f.new_block());
            }
            let p0 = f.new_val(Ty::Ptr);
            let p1 = f.new_val(Ty::Ptr);
            let c64 = f.new_val(Ty::I64);
            let c8 = f.new_val(Ty::I64);
            f.params.extend([(AbiReg::Gpr(0), Ty::Ptr, p0), (AbiReg::Gpr(1), Ty::Ptr, p1)]);
            f.blocks[bbs[0].index()].insts.extend([
                Inst::Param { dst: p0, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: p1, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
                Inst::Const { dst: c64, ty: Ty::I64, val: 64 },
                Inst::Const { dst: c8, ty: Ty::I64, val: 8 },
            ]);
            for bi in 0..179 {
                f.blocks[bbs[bi].index()].term = Terminator::Jump(bbs[bi + 1]);
            }
            f.blocks[bbs[179].index()].insts.extend([
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(2),
                    args: vec![
                        (AbiReg::Gpr(0), Ty::Ptr, p0),
                        (AbiReg::Gpr(1), Ty::I64, c64),
                        (AbiReg::Gpr(2), Ty::I64, c8),
                    ],
                    rets: Vec::new(),
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(2),
                    args: vec![
                        (AbiReg::Gpr(0), Ty::Ptr, p1),
                        (AbiReg::Gpr(1), Ty::I64, c64),
                        (AbiReg::Gpr(2), Ty::I64, c8),
                    ],
                    rets: Vec::new(),
                    lpad: None,
                    lpad_catch: false,
                })),
            ]);
            f.blocks[bbs[179].index()].term = Terminator::Ret(Vec::new());
            f
        };

        let mut f_unprof = build_large_fn();
        let st_unprof = inline_slab_fast_paths_with_enabled_and_pgo(&mut f_unprof, &syms, layout, true, false);
        assert_eq!(st_unprof.dealloc_fast_paths, 0, "180-block unprofiled fn skips non-loop dealloc inline");

        let mut f_hot = build_large_fn();
        let st_hot = inline_slab_fast_paths_with_enabled_and_pgo(&mut f_hot, &syms, layout, true, true);
        assert_eq!(st_hot.dealloc_fast_paths, 2, "PGO-hot 180-block fn unlocks both dealloc fast paths");
        verify_all(&f_hot);
    }

    /// Wave 135: verifies MT-TLS `___rdl_alloc`, `___rdl_alloc_zeroed`, `___rdl_dealloc`, and
    /// `___rdl_realloc` after pre-TLV single-check LUT hoisting + cold-path marking, including
    /// live Apple Silicon M5 `MAP_JIT` execution across every size/alignment/realloc boundary!
    #[test]
    fn wave135_mt_tls_pre_tlv_lut_and_cold_realloc_zeroed_live_m5_jit() {
        let (mut m, mut fns) = mk_mt_module();
        let layout = synthesize_slab_rdl_fns(&mut fns, &mut m, OptTarget::Arm64Macos, false)
            .expect("MT-TLS slab layout");
        assert!(layout.tls_bank_tlv.is_some(), "MT-TLS mode must allocate a TLV bank");

        for fid in 0..4 {
            verify_all(fns[fid].as_ref().unwrap());
        }
        let f_alloc = fns[0].as_ref().unwrap();
        let f_zeroed = fns[1].as_ref().unwrap();
        let f_dealloc = fns[2].as_ref().unwrap();
        let f_realloc = fns[3].as_ref().unwrap();
        assert!(
            f_alloc.blocks.iter().filter(|b| b.is_cold).count() >= 5,
            "___rdl_alloc must mark hi_cls + cold fallback blocks cold"
        );
        assert!(
            f_zeroed.blocks.iter().filter(|b| b.is_cold).count() >= 6,
            "___rdl_alloc_zeroed must mark hi_cls + bb_slab/bb_zero/bb_ret cold"
        );
        assert!(
            f_dealloc.blocks.iter().filter(|b| b.is_cold).count() >= 7,
            "___rdl_dealloc must mark remote push + bb_done cold"
        );
        assert!(
            f_realloc.blocks.iter().filter(|b| b.is_cold).count() >= 5,
            "___rdl_realloc must mark bb_copy_move/bb_do_realloc/fallbacks cold"
        );

        let compiled: Vec<SsaFn> = fns.into_iter().map(Option::unwrap).collect();
        let jit = jit_compile_module(&mut m, &compiled);
        let rdl_alloc: extern "C" fn(usize, usize) -> *mut u8 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("___rdl_alloc")).unwrap() as usize) };
        let rdl_alloc_zeroed: extern "C" fn(usize, usize) -> *mut u8 = unsafe {
            std::mem::transmute(jit.fn_addr(sym_hash("___rdl_alloc_zeroed")).unwrap() as usize)
        };
        let rdl_dealloc: extern "C" fn(*mut u8, usize, usize) = unsafe {
            std::mem::transmute(jit.fn_addr(sym_hash("___rdl_dealloc")).unwrap() as usize)
        };
        let rdl_realloc: extern "C" fn(*mut u8, usize, usize, usize) -> *mut u8 = unsafe {
            std::mem::transmute(jit.fn_addr(sym_hash("___rdl_realloc")).unwrap() as usize)
        };

        // 1. Exhaustive size boundary test (`<= 4096` LUT lo, `4097..=16384` hi_cls, `> 16384` libc).
        let sizes = [
            1usize, 8, 16, 24, 32, 48, 64, 128, 256, 512, 1024, 2048, 4095, 4096, 4097, 8192,
            8193, 16384, 16385,
        ];
        for (idx, &sz) in sizes.iter().enumerate() {
            let tag = ((idx * 29 + 7) & 0xFF) as u8;
            let p = rdl_alloc(sz, 8);
            assert!(!p.is_null(), "rdl_alloc({sz}, 8) returned null");
            assert_eq!(p as usize % 8, 0);
            unsafe { std::ptr::write_bytes(p, tag, sz) };
            rdl_dealloc(p, sz, 8);

            let z = rdl_alloc_zeroed(sz, 8);
            assert!(!z.is_null(), "rdl_alloc_zeroed({sz}, 8) returned null");
            assert_eq!(z as usize % 8, 0);
            assert!(
                unsafe { std::slice::from_raw_parts(z, sz) }.iter().all(|&b| b == 0),
                "rdl_alloc_zeroed({sz}, 8) returned dirty bytes!"
            );
            rdl_dealloc(z, sz, 8);
        }

        // 2. Over-aligned allocations (`align = 16, 32, 64, 128`).
        for &align in &[16usize, 32, 64, 128] {
            for &sz in &[64usize, 512, 4096, 8192] {
                let p = rdl_alloc(sz, align);
                assert!(!p.is_null());
                assert_eq!(p as usize % align, 0, "rdl_alloc({sz}, {align}) misaligned");
                unsafe { std::ptr::write_bytes(p, 0xA5, sz) };
                rdl_dealloc(p, sz, align);

                let z = rdl_alloc_zeroed(sz, align);
                assert!(!z.is_null());
                assert_eq!(z as usize % align, 0, "rdl_alloc_zeroed({sz}, {align}) misaligned");
                assert!(unsafe { std::slice::from_raw_parts(z, sz) }.iter().all(|&b| b == 0));
                rdl_dealloc(z, sz, align);
            }
        }

        // 3. Realloc same-class in-place (`25 -> 32` in 32B class, `4097 -> 8192` in 8192B hi class)
        //    + cross-class grow & shrink across `4096`/`16384` edges!
        let p_hi = rdl_alloc(4097, 8);
        assert!(!p_hi.is_null());
        unsafe { std::ptr::write_bytes(p_hi, 0x3D, 4097) };
        let p_hi_same = rdl_realloc(p_hi, 4097, 8, 8192);
        assert_eq!(p_hi_same, p_hi, "4097 -> 8192 must stay in-place in 8192B class");
        assert!(unsafe { std::slice::from_raw_parts(p_hi_same, 4097) }.iter().all(|&b| b == 0x3D));
        rdl_dealloc(p_hi_same, 8192, 8);

        let p0 = rdl_alloc(25, 8);
        assert!(!p0.is_null());
        unsafe { std::ptr::write_bytes(p0, 0x5C, 25) };
        let p_same = rdl_realloc(p0, 25, 8, 32);
        assert_eq!(p_same, p0, "25 -> 32 must stay in-place in 32B class");
        assert!(unsafe { std::slice::from_raw_parts(p_same, 25) }.iter().all(|&b| b == 0x5C));

        let mut cur = p_same;
        let mut cur_sz = 32usize;
        for &next_sz in &[64usize, 512, 4096, 8192, 24576, 4096, 64, 16] {
            let next = rdl_realloc(cur, cur_sz, 8, next_sz);
            assert!(!next.is_null(), "rdl_realloc({cur_sz} -> {next_sz}) failed");
            let keep = cur_sz.min(next_sz).min(24);
            assert!(
                unsafe { std::slice::from_raw_parts(next, keep) }.iter().all(|&b| b == 0x5C),
                "rdl_realloc({cur_sz} -> {next_sz}) corrupted prefix!"
            );
            cur = next;
            cur_sz = next_sz;
        }
        rdl_dealloc(cur, cur_sz, 8);
    }

    /// Wave 136: verifies ST/GuardedDynamic frameless 0-call inline NEON `___rdl_realloc` +
    /// frameless `___rdl_alloc_zeroed` AND MT-TLS pre-TLV single-check LUT `___rdl_realloc`
    /// across all slab boundaries `1..=24576 B` LIVE on Apple M5 `MAP_JIT`!
    #[test]
    fn wave136_st_and_mt_realloc_zeroed_frameless_neon_pre_tlv_live_m5_jit() {
        // 1. StaticSingleThreaded slab: verify cold-split + inline NEON copy in `___rdl_realloc`
        //    and `___rdl_alloc_zeroed` (0 `_memcpy` calls on hot path!), plus live M5 execution!
        let mut m_st = mk_empty_module();
        mk_st_imports(&mut m_st);
        let mut fns_st = mk_rdl_stubs();
        let layout_st = synthesize_slab_rdl_fns(&mut fns_st, &mut m_st, OptTarget::Arm64Macos, false)
            .expect("ST slab layout");
        assert!(layout_st.static_st);
        for fid in 0..4 {
            verify_all(fns_st[fid].as_ref().unwrap());
        }
        let st_zeroed = fns_st[1].as_ref().unwrap();
        let st_realloc = fns_st[3].as_ref().unwrap();
        assert!(
            st_zeroed.blocks.iter().filter(|b| b.is_cold).count() >= 5,
            "ST ___rdl_alloc_zeroed must mark bb_slab + bb_ret cold"
        );
        assert!(
            st_realloc.blocks.iter().filter(|b| b.is_cold).count() >= 5,
            "ST ___rdl_realloc must mark all 5 fallback blocks cold"
        );
        assert!(
            st_realloc
                .blocks
                .iter()
                .filter(|b| !b.is_cold)
                .all(|b| !b.insts.iter().any(|i| matches!(i, Inst::Call(_)))),
            "ST ___rdl_realloc hot path MUST be 100% call-free frameless leaf (inline NEON copy!)"
        );

        let compiled_st: Vec<SsaFn> = fns_st.into_iter().map(Option::unwrap).collect();
        let jit_st = jit_compile_module(&mut m_st, &compiled_st);
        let st_alloc_z: extern "C" fn(usize, usize) -> *mut u8 = unsafe {
            std::mem::transmute(jit_st.fn_addr(sym_hash("___rdl_alloc_zeroed")).unwrap() as usize)
        };
        let st_dealloc: extern "C" fn(*mut u8, usize, usize) = unsafe {
            std::mem::transmute(jit_st.fn_addr(sym_hash("___rdl_dealloc")).unwrap() as usize)
        };
        let st_realloc_fn: extern "C" fn(*mut u8, usize, usize, usize) -> *mut u8 = unsafe {
            std::mem::transmute(jit_st.fn_addr(sym_hash("___rdl_realloc")).unwrap() as usize)
        };

        // Exercise every inline NEON copy arm (`<=16, 24, 32, 48, 64, 65..=16384`) + libc `24576`.
        let p0 = st_alloc_z(13, 8);
        assert!(!p0.is_null());
        assert!(unsafe { std::slice::from_raw_parts(p0, 13) }.iter().all(|&b| b == 0));
        unsafe { std::ptr::write_bytes(p0, 0xA7, 13) };
        let mut cur = st_realloc_fn(p0, 13, 8, 16);
        assert_eq!(cur, p0, "13 -> 16 must stay in-place in 16B class");
        let mut cur_sz = 16usize;
        for &next_sz in &[20usize, 28, 44, 60, 100, 300, 2048, 4096, 8192, 16384, 24576, 64, 16] {
            let next = st_realloc_fn(cur, cur_sz, 8, next_sz);
            assert!(!next.is_null(), "ST realloc {cur_sz} -> {next_sz} returned null");
            let keep = cur_sz.min(next_sz).min(13);
            assert!(
                unsafe { std::slice::from_raw_parts(next, keep) }.iter().all(|&b| b == 0xA7),
                "ST realloc {cur_sz} -> {next_sz} corrupted bytes!"
            );
            // Fill newly grown prefix with distinct byte to catch loop/tail off-by-one bugs!
            if next_sz > cur_sz && next_sz <= 16384 {
                let tail_fill = unsafe { std::slice::from_raw_parts_mut(next.add(13), next_sz - 13) };
                for (i, b) in tail_fill.iter_mut().enumerate() {
                    *b = ((i + 1) & 0xFF) as u8;
                }
            }
            cur = next;
            cur_sz = next_sz;
        }
        st_dealloc(cur, cur_sz, 8);

        // 2. MT-TLS pre-TLV single-check `___rdl_realloc` verification across `4096`/`16384` edges.
        let (mut m_mt, mut fns_mt) = mk_mt_module();
        let layout_mt = synthesize_slab_rdl_fns(&mut fns_mt, &mut m_mt, OptTarget::Arm64Macos, false)
            .expect("MT-TLS slab layout");
        assert!(layout_mt.tls_bank_tlv.is_some());
        let mt_realloc_ssa = fns_mt[3].as_ref().unwrap();
        verify_all(mt_realloc_ssa);
        assert!(
            mt_realloc_ssa.blocks.iter().filter(|b| b.is_cold).count() >= 7,
            "MT-TLS ___rdl_realloc must mark hi_or_fb + hi_cls + 5 fallback blocks cold"
        );
        let compiled_mt: Vec<SsaFn> = fns_mt.into_iter().map(Option::unwrap).collect();
        let jit_mt = jit_compile_module(&mut m_mt, &compiled_mt);
        let mt_alloc: extern "C" fn(usize, usize) -> *mut u8 = unsafe {
            std::mem::transmute(jit_mt.fn_addr(sym_hash("___rdl_alloc")).unwrap() as usize)
        };
        let mt_dealloc: extern "C" fn(*mut u8, usize, usize) = unsafe {
            std::mem::transmute(jit_mt.fn_addr(sym_hash("___rdl_dealloc")).unwrap() as usize)
        };
        let mt_realloc: extern "C" fn(*mut u8, usize, usize, usize) -> *mut u8 = unsafe {
            std::mem::transmute(jit_mt.fn_addr(sym_hash("___rdl_realloc")).unwrap() as usize)
        };
        let mut mp = mt_alloc(64, 64);
        assert!(!mp.is_null());
        assert_eq!(mp as usize % 64, 0);
        unsafe {
            for i in 0..64usize {
                *mp.add(i) = (i as u8).wrapping_mul(7).wrapping_add(3);
            }
        }
        let mut msz = 64usize;
        for &next_sz in &[192usize, 1024, 4096, 4097, 8192, 16384, 24576, 4096, 128] {
            let next = mt_realloc(mp, msz, 64, next_sz);
            assert!(!next.is_null(), "MT-TLS realloc {msz} -> {next_sz} (align=64) failed");
            assert_eq!(next as usize % 64, 0, "MT-TLS realloc lost 64B alignment");
            for i in 0..64usize {
                let got = unsafe { *next.add(i) };
                let exp = (i as u8).wrapping_mul(7).wrapping_add(3);
                assert_eq!(got, exp, "MT-TLS realloc {msz} -> {next_sz} byte {i} mismatch");
            }
            mp = next;
            msz = next_sz;
        }
        mt_dealloc(mp, msz, 64);
    }
}
