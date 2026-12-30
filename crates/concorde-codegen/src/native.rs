//! Native ARM64 machine-code linker (`concorde-opt` -> Mach-O / `JitImage` / `libout`).
//!
//! Seamlessly links pre-compiled [`NativeFn`] functions alongside stencil-emitted fallback functions (`None` slots in
//! `ModuleBuf::native_fns`) in optional BOLT-style hot/cold `ModuleBuf::func_order` layout, with:
//! - Automatic ±128 MiB far-call veneer islands (`adrp x16; add x16; br x16`) for 128 MiB+ binaries (e.g. `rustc`).
//! - Exact Apple `__unwind_info` compact unwind (`UNWIND_ARM64_MODE_FRAME` `x19..=x28`/`d8..=d15` & `FRAMELESS`) and
//!   gap-free GCC LSDA tables (`catch_unwind` + cleanup + `_Unwind_Resume` passthrough).
//! - Exact DWARF `.eh_frame` CFI for live `JitImage` unwinding.
//! - Zero overhead on `-O0` / `--fast` (never called when `m.native_fns` and `m.func_order` are both empty).

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use concorde_cpu::{FxMap, FxSet};

use crate::cpu::emit::{EmitCtx, emit_op_id};
use crate::cpu::{
    BAD_ID_MSG, CompileError, CpuBackend, CpuImage, CpuTimes, NO_FIT_MSG, NO_STENCIL_MSG, Sink, block_heads, is_bit,
    measure_op_at, par_chunks, reloc, sha256, write_file,
};
use crate::ir::{
    FN_HINT_COLD, FN_HINT_PGO_HOT, LPAD_CATCH, ModuleBuf, NativeCallSite, NativeFn, NativeReloc, NativeUnwind, Op,
    RelocTarget, is_near_call, safe_far_reach, with_far_call, with_short_branch,
};
use crate::macho_fixups::TLV_DESC;
use crate::opcodes::*;
use crate::strip::Funcs;
use crate::unwind::{
    ENC_FRAME, ENC_FRAME_X19_X20, ENC_FRAME_X21_X22, ENC_FRAME_X23_X24, ENC_FRAME_X25_X26, ENC_FRAMELESS, ENC_LSDA,
    ENC_PERSONALITY1, Plan as UnwindPlan, R_ABS,
};

const PAGE_ENTRIES: usize = 511;
const UNWIND_SECOND_LEVEL_REGULAR: u32 = 2;
/// Veneer island spacing in words (`16M` words = `64 MiB`, strictly `< ±128 MiB` `K_B26` reach).
const ISLAND_STRIDE_WORDS: u32 = 16 * 1024 * 1024;
/// Conservative direct-branch reach margin in words (`31M` words = `124 MiB`, leaving 4 MiB margin for veneer growth).
const SAFE_B26_WORDS: u32 = (1 << 25) - (1 << 20);
/// Minimum `NativeFn` size in ARM64 words to receive true 16-byte (`4`-word) hardware entry alignment.
const NATIVE_ALIGN16_MIN_WORDS: u32 = 12;
const ARM64_NOP: u32 = 0xD503_201F;

/// One 3-word ARM64 far-call veneer (`adrp x16, callee@PAGE; add x16, x16, callee@PAGEOFF; br x16`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Veneer {
    pub word_off: u32,
    pub callee_fid: u32,
}

/// One 3-word ARM64 external-call stub (`adrp x16, GOT[import]@PAGE; ldr x16, [x16, #off]; br x16`)
/// placed in `__TEXT,__stubs` (or a far island) so every call site uses a single 4-byte `bl`/`b` instruction.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ExtStub {
    pub word_off: u32,
    pub import: u32,
}

/// Returns `true` if `word` is an ARM64 unconditional 26-bit PC-relative branch (`b` or `bl`, 1-word `CallExt`).
#[inline]
pub(crate) const fn is_a64_branch26(word: u32) -> bool {
    (word & 0x7C00_0000) == 0x1400_0000
}

/// Unreachable `hint #31` marker emitted by `concorde-opt::emit_a64` strictly between a hot function's hot prefix
/// and its splittable `is_cold` tail (never reached by fallthrough; dropped when splitting into `__TEXT,__text_cold`).
pub const COLD_SPLIT_MARKER: u32 = 0xD503_23FF;

/// Metadata for a hot function's cold basic-block tail split out into `__TEXT,__text_cold`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SplitColdTail {
    pub fid: u32,
    /// Index of `COLD_SPLIT_MARKER` inside `nf.words` (`hot = words[0..marker]`, `cold = words[marker + 1..]`).
    pub marker: u32,
    /// Placed word offset of the cold tail inside `__TEXT,__text_cold`.
    pub cold_word_off: u32,
    /// Placed word count of the cold tail (`words.len() - marker - 1`).
    pub cold_word_len: u32,
    /// Island index of the cold tail (`cold_word_off / island_stride`).
    pub cold_island: u32,
}

/// Complete planned layout of a module containing [`NativeFn`]s and/or custom `ModuleBuf::func_order`.
pub(crate) struct NativeLayout {
    /// Canonical placed functions in strictly ascending `__TEXT.__text` word order (`FuncId.0`).
    pub order: Vec<u32>,
    /// Per `FuncId`: word offset in `__TEXT.__text` (`u32::MAX` if dead).
    pub fn_word_off: Vec<u32>,
    /// Per `FuncId`: emitted word length (`0` if dead or alias).
    pub fn_word_len: Vec<u32>,
    /// Per `FuncId`: word offset used by `reloc::apply` for `__DATA` pointer relocations (falls back to `0` for dead).
    pub reloc_func_off: Vec<u32>,
    /// Per `FuncId`: island index `c` for far-call veneer lookup (`veneer_map[(c, callee)]`).
    pub fn_island: Vec<u32>,
    /// Veneer entries placed inside `__TEXT.__text`.
    pub veneers: Vec<Veneer>,
    /// `(island_idx, callee_fid) -> veneer_word_off`.
    pub veneer_map: FxMap<(u32, u32), u32>,
    /// External-call 3-word trampolines (`__TEXT,__stubs` + optional far-island copies).
    pub ext_stubs: Vec<ExtStub>,
    /// `(island_idx_or_u32_max_for_central, import_idx) -> stub_word_off`.
    pub ext_stub_map: FxMap<(u32, u32), u32>,
    /// Alignment `nop` gaps `(start_word, count_1_to_3)` inserted before `>= 12`-word `NativeFn`s.
    pub align_pads: Vec<(u32, u8)>,
    /// Word count of hot `__TEXT,__text` (`[0 .. hot_words)`).
    pub hot_words: u32,
    /// Word offset where central `__TEXT,__stubs` starts (`== hot_words`).
    pub stub_start_word: u32,
    /// Word count of central `__TEXT,__stubs` (`3 * n_central_stubs`, `0` if none).
    pub stub_words: u32,
    /// Word offset where `__TEXT,__text_cold` / `.text.cold` starts (page-aligned when `hot_words >= 1024`).
    pub cold_start_word: u32,
    /// Word count of `__TEXT,__text_cold` / `.text.cold` (`0` if no cold split).
    pub cold_words: u32,
    /// Total code words including stubs, page-alignment gap, cold section, veneer islands, and 16-byte alignment padding.
    pub total_words: u32,
    /// Word offset of `m.entry_func`.
    pub entry_off: u32,
    /// Block-head bitset for stencil-fallback functions.
    pub stencil_bh: Vec<u32>,
    /// Whether all stencil-fallback calls are promoted to far `sub=1`.
    pub stencil_far_calls: bool,
    /// Per-op far-call bitset for stencil-fallback functions.
    pub stencil_far_bits: Vec<u32>,
    /// Live `FuncId` mask (indexed by `FuncId.0`).
    pub live_ids: Vec<bool>,
    /// Cold basic-block tails split out of hot functions into `__TEXT,__text_cold`, strictly ascending by `cold_word_off`.
    pub split_tails: Vec<SplitColdTail>,
    /// Per `FuncId`: index into `split_tails` (`u32::MAX` if not split).
    pub fn_split_tail: Vec<u32>,
}

impl NativeLayout {
    /// Returns Mach-O split code section bounds when `__TEXT,__stubs` or `__TEXT,__text_cold` is non-empty.
    pub(crate) fn code_sects(&self) -> Option<crate::macho::CodeSects> {
        if self.stub_words == 0 && self.cold_words == 0 {
            return None;
        }
        Some(crate::macho::CodeSects {
            hot_bytes: self.hot_words.saturating_mul(4),
            stub_off: self.stub_start_word.saturating_mul(4),
            stub_bytes: self.stub_words.saturating_mul(4),
            cold_off: self.cold_start_word.saturating_mul(4),
            cold_bytes: self.cold_words.saturating_mul(4),
        })
    }
}

/// Substrings matching mangled or demangled truly-cold panic/abort/OOM/diagnostic/fmt/pretty-print symbols that belong
/// in `__TEXT,__text_cold` / `.text.cold` so hot instruction pages stay compact in L1i/L2/iTLB.
///
/// NOTE: Deliberately EXCLUDES active runtime growth/rehash helpers (`grow_one`, `try_grow`, `reserve_rehash`, `grow`)
/// and generic error-token types (`ErrorGuaranteed`) so hot `Vec`/`HashMap`/`Iterator::try_fold`/`FxHasher` code NEVER
/// lands in `__TEXT,__text_cold`!
const COLD_SECTION_NAME_PATTERNS: &[&str] = &[
    // Panic / abort / OOM / contention slow paths.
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
    "panic_bounds_check",
    "panic_const_",
    "panic_fmt",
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
    "slice_index_fail",
    "assert_failed",
    "capacity_overflow",
    "handle_alloc_error",
    "out_of_memory",
    "abort_internal",
    "cold_path",
    "slow_path",
    "lock_contended",
    "lock_slow",
    "unlock_slow",
    "unlock_contended",
    "unlock_fair",
    "unpark_one",
    "wake_one",
    "wake_all",
    "park_slow",
    // Diagnostic / formatting / pretty-printing / error-reporting emitters.
    "emit_diagnostic",
    "emit_lint",
    "into_diag",
    "DecorateLint",
    "Subdiagnostic",
    "struct_err",
    "struct_span_err",
    "DiagCtxt",
    "DiagInner",
    "TypeErrCtxt",
    "error_msg",
    "DynCompatibilityViolation",
    "pretty_print",
    "hir_pretty",
    "ast_pretty",
    "5print6pretty",
    "graphviz",
    "schemars",
    "jiff",
    "strtime",
    "Debug3fmt",
    "Display3fmt",
    "Write9write_fmt",
    "Write9write_str",
    "core::fmt",
    "Debug>::fmt",
    "Display>::fmt",
    "span_bug",
    "bug_fmt",
];

/// Crate/module cold patterns that must NOT match generic `core::`/`alloc::`/`hashbrown::`/`indexmap::`/`rustc_hash::`
/// container/iterator/hash instantiations whose type parameters happen to mention diagnostics or errors.
const COLD_CRATE_PATTERNS: &[&str] = &[
    "rustc_errors",
    "rustc_lint",
    "diagnostics",
    "error_reporting",
    "suggestions",
    "Formatter",
    // One-shot startup / target-spec JSON / pretty-printing / MIR dump / error-catalog / derive-error visitors.
    "rustc_target4spec4json",
    "rustc_target4spec7targets",
    "annotate_snippets",
    "rustc_ast_pretty",
    "rustc_hir_pretty",
    "dump_mir",
    "emit_mir",
    "18rustc_error_codes",
    "19rustc_error_messages",
    "AlwaysErrorOnGenericParam",
    "DetectNonGenericPointeeAttr",
];

#[inline]
fn is_generic_core_or_container_symbol(name: &str) -> bool {
    name.contains("4core4iter")
        || name.contains("4core6option")
        || name.contains("4core6result")
        || name.contains("4core4hash")
        || name.contains("4core5slice")
        || name.contains("4core3ptr9drop_glue")
        || name.contains("5alloc3vec")
        || name.contains("9hashbrown")
        || name.contains("8indexmap")
        || name.contains("10rustc_hash")
        || name.contains("11rustc_arena")
        || name.contains("12rustc_middle2ty")
}

#[inline]
fn is_cold_section_symbol_name(name: &str) -> bool {
    if name.is_empty() {
        return false;
    }
    if COLD_SECTION_NAME_PATTERNS.iter().any(|pat| name.contains(pat)) || name.ends_with("::outline") {
        return true;
    }
    if !is_generic_core_or_container_symbol(name) && COLD_CRATE_PATTERNS.iter().any(|pat| name.contains(pat)) {
        return true;
    }
    false
}

/// Returns `true` if `nf` is a trap-only function (`brk #1` on ARM64 / `ud2` on x86_64 with no `ret`).
#[inline]
fn is_trap_only_native(nf: &NativeFn) -> bool {
    if !nf.words.is_empty() {
        nf.words.last() == Some(&0xD420_0020) && !nf.words.contains(&0xD65F_03C0)
    } else if nf.bytes.len() >= 2 {
        nf.bytes.ends_with(&[0x0F, 0x0B]) && !nf.bytes.contains(&0xC3)
    } else {
        false
    }
}

#[inline]
fn is_always_hot_allocator_symbol(name: &str) -> bool {
    name.contains("__rdl_")
        || name.contains("__rust_alloc")
        || name.contains("__rust_dealloc")
        || name.contains("__rust_realloc")
}

/// Stably partitions `order` in place into `[hot_order..., cold_order...]` and returns `hot_order.len()`.
/// Never marks `entry_func`, `exports`, `personality`, or `__rdl_*`/`__rust_*` allocator entrypoints cold;
/// leaves `order` untouched when all functions are hot or all functions are cold.
fn partition_hot_cold_order(m: &ModuleBuf, fs: Option<&Funcs>, order: &mut Vec<u32>, alias_of: &[u32]) -> usize {
    if order.len() < 2 {
        return order.len();
    }
    let n_funcs = m.n_funcs;
    let mut is_root = vec![false; n_funcs];
    let mark_root = |fid: u32, is_root: &mut [bool]| {
        let c = resolve_alias(fid, alias_of) as usize;
        if c < n_funcs {
            is_root[c] = true;
        }
    };
    mark_root(m.entry_func, &mut is_root);
    if let Some((p, _)) = m.personality {
        mark_root(p.0, &mut is_root);
    }
    for &(_, f) in &m.exports {
        mark_root(f, &mut is_root);
    }
    // Pin hot Rust global allocator entrypoints (`__rdl_alloc`, `__rdl_dealloc`, `__rdl_realloc`, `__rdl_alloc_zeroed`,
    // `__rust_alloc*`, `__rust_dealloc`, `__rust_realloc`) and their ICF canonicals strictly inside `__TEXT,__text`!
    for (fid, name) in m.names.iter().enumerate().take(n_funcs) {
        if is_always_hot_allocator_symbol(name) {
            mark_root(fid as u32, &mut is_root);
        }
    }
    // Pin every PGO-profiled hot function (and its ICF canonical) strictly inside `__TEXT,__text` so live hot
    // functions like `drop_glue<...>` or `RawTable::reserve_rehash` are never demoted to `__TEXT,__text_cold`!
    for fid in 0..n_funcs as u32 {
        if (m.fn_hint(fid) & FN_HINT_PGO_HOT) != 0 {
            mark_root(fid, &mut is_root);
        }
    }

    // If ANY hot (non-cold) function was ICF-folded into canonical `c`, pin `c` as hot so ICF never drags hot
    // helpers (`FxHasher::write_u8`, `Option::unwrap_or`, `Ty::new_param`) into `__TEXT,__text_cold`!
    for (fid, &canon) in alias_of.iter().enumerate().take(n_funcs) {
        if canon == u32::MAX {
            continue;
        }
        let hint_cold = (m.fn_hint(fid as u32) & FN_HINT_COLD) != 0;
        let name_cold = m.names.get(fid).is_some_and(|s| is_cold_section_symbol_name(s));
        let trap_cold = m.native_fns.get(fid).and_then(Option::as_ref).is_some_and(is_trap_only_native);
        if !hint_cold && !name_cold && !trap_cold {
            mark_root(canon, &mut is_root);
        }
    }

    let mut is_cold = vec![false; n_funcs];
    let mut any_cold = false;
    for &fid in order.iter() {
        let i = fid as usize;
        if is_root[i] {
            continue;
        }
        let hint_cold = (m.fn_hint(fid) & FN_HINT_COLD) != 0;
        let name_cold = m.names.get(i).is_some_and(|s| is_cold_section_symbol_name(s));
        let trap_cold = m.native_fns.get(i).and_then(Option::as_ref).is_some_and(is_trap_only_native);
        if hint_cold || name_cold || trap_cold {
            is_cold[i] = true;
            any_cold = true;
        }
    }
    if !any_cold {
        return order.len();
    }

    // On real multi-function programs (`order.len() >= 64`), propagate coldness to non-root, non-address-taken
    // helpers whose direct callers are ALL cold (pulling cold-only `drop_in_place`/fmt/error builders into cold!).
    if order.len() >= 64 {
        let mut has_addr_ref = vec![false; n_funcs];
        let vfe_dead: &[u32] = fs.map_or(&[], |f| &f.vfe_dead);
        for r in &m.relocs {
            if let RelocTarget::Func(f) = r.target
                && (vfe_dead.is_empty() || vfe_dead.binary_search(&r.at).is_err())
            {
                let c = resolve_alias(f.0, alias_of) as usize;
                if c < n_funcs {
                    has_addr_ref[c] = true;
                }
            }
        }
        for r in &m.tdata_relocs {
            if let RelocTarget::Func(f) = r.target {
                let c = resolve_alias(f.0, alias_of) as usize;
                if c < n_funcs {
                    has_addr_ref[c] = true;
                }
            }
        }
        let ffo = &m.func_first_op.as_slice()[..n_funcs];
        let ops = m.ops();
        let n_ops = m.n_ops;
        let mut callers_of: Vec<Vec<u32>> = vec![Vec::new(); n_funcs];
        for &fid in order.iter() {
            let i = fid as usize;
            if let Some(Some(nf)) = m.native_fns.get(i) {
                let cold_marker = nf
                    .words
                    .iter()
                    .rposition(|&w| w == COLD_SPLIT_MARKER)
                    .filter(|&p| p > 0 && p + 1 < nf.words.len());
                for &r in &nf.relocs {
                    match r {
                        NativeReloc::CallFunc { word, func, .. } => {
                            let c = resolve_alias(func, alias_of) as usize;
                            if c < n_funcs && c != i {
                                let caller = if cold_marker.is_some_and(|mk| (word as usize) > mk) {
                                    u32::MAX
                                } else {
                                    fid
                                };
                                callers_of[c].push(caller);
                            }
                        }
                        NativeReloc::FuncAddr { func, .. } => {
                            let c = resolve_alias(func, alias_of) as usize;
                            if c < n_funcs {
                                has_addr_ref[c] = true;
                            }
                        }
                        NativeReloc::X64Rel32Func { off, func, .. } => {
                            let c = resolve_alias(func, alias_of) as usize;
                            if c < n_funcs {
                                let is_direct = off > 0
                                    && matches!(nf.bytes.get(off as usize - 1).copied(), Some(0xE8 | 0xE9));
                                if is_direct {
                                    if c != i {
                                        callers_of[c].push(fid);
                                    }
                                } else {
                                    has_addr_ref[c] = true;
                                }
                            }
                        }
                        _ => {}
                    }
                }
            } else if n_ops > 0
                && let Some((s, e)) = stencil_op_range(ffo, ops, n_ops, fs, i)
            {
                for op in &ops[s..e] {
                    match op.code {
                        OP_CALL | OP_TAILCALL => {
                            let c = resolve_alias(op.a, alias_of) as usize;
                            if c < n_funcs && c != i {
                                callers_of[c].push(fid);
                            }
                        }
                        OP_FUNCADDR => {
                            let c = resolve_alias(op.a, alias_of) as usize;
                            if c < n_funcs {
                                has_addr_ref[c] = true;
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        for _round in 0..3 {
            let mut changed = false;
            for &fid in order.iter() {
                let i = fid as usize;
                if is_cold[i] || is_root[i] || has_addr_ref[i] {
                    continue;
                }
                // Never propagate coldness into generic core/container/ty helpers (hot ICF aliases are already
                // pinned in `is_root`), while allowing genuinely cold-only small diagnostic/fmt/panic sub-helpers
                // (including helpers called solely from split `F.cold` basic-block tails!) to move cleanly into
                // `__TEXT,__text_cold` to keep `__TEXT,__text` compact.
                if m.names.get(i).is_some_and(|s| is_generic_core_or_container_symbol(s)) {
                    continue;
                }
                let cs = &callers_of[i];
                if !cs.is_empty() && cs.iter().all(|&caller| caller == u32::MAX || is_cold[caller as usize]) {
                    is_cold[i] = true;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
    }

    let hot_count = order.iter().filter(|&&fid| !is_cold[fid as usize]).count();
    if hot_count == 0 || hot_count == order.len() {
        return order.len();
    }
    let mut split = Vec::with_capacity(order.len());
    for &fid in order.iter() {
        if !is_cold[fid as usize] {
            split.push(fid);
        }
    }
    for &fid in order.iter() {
        if is_cold[fid as usize] {
            split.push(fid);
        }
    }
    *order = split;
    hot_count
}

/// Stably moves all `FN_HINT_PGO_HOT` functions (including canonicals with a `FN_HINT_PGO_HOT` ICF alias) to the
/// front `hot_order[..pgo_n]` preserving their exact Stage-4 PGO Hot-Ribbon ExtTSP order, and returns `pgo_n`.
/// Returns `0` in O(1) (zero allocations) when no `FN_HINT_PGO_HOT` hint is present.
fn preserve_pgo_hot_ribbon(m: &ModuleBuf, hot_order: &mut [u32], alias_of: &[u32]) -> usize {
    if hot_order.is_empty()
        || m.fn_hints.is_empty()
        || !m.fn_hints.iter().any(|&h| (h & FN_HINT_PGO_HOT) != 0)
    {
        return 0;
    }
    let n_funcs = m.n_funcs;
    let mut is_pgo_hot = vec![false; n_funcs];
    for fid in 0..n_funcs as u32 {
        if (m.fn_hint(fid) & FN_HINT_PGO_HOT) != 0 {
            let c = resolve_alias(fid, alias_of) as usize;
            if c < n_funcs {
                is_pgo_hot[c] = true;
            }
        }
    }
    let mut pgo = Vec::new();
    let mut rest = Vec::with_capacity(hot_order.len());
    for &fid in hot_order.iter() {
        if is_pgo_hot.get(fid as usize).copied().unwrap_or(false) {
            pgo.push(fid);
        } else {
            rest.push(fid);
        }
    }
    let pgo_n = pgo.len();
    hot_order[..pgo_n].copy_from_slice(&pgo);
    hot_order[pgo_n..].copy_from_slice(&rest);
    pgo_n
}

/// Post-ICF Call-Chain Clustering (BOLT C³ / Pettis-Hansen) on the hot slice `hot_order`:
/// - Scans exact post-ICF `NativeReloc::CallFunc` edges inside the hot prefix (`word < COLD_SPLIT_MARKER`),
///   ignoring calls in split cold tails (`word >= marker`).
/// - Scores each hot function by whole-program post-ICF distinct-caller fan-in (`in_deg`), bounded call-site
///   count, 1-hop hot-dispatcher credit (calling multiple shared `in_deg >= 4` kernels), and a bounded tie-break
///   bonus from `layout.rs`'s existing `hot_order` position.
/// - Greedily chains each hot function onto its dominant hot caller (C³) up to `64 KiB` (`16_384` words = 4
///   Apple Silicon 16 KiB pages), with a density-dilution guard so huge warm callers never trap tiny universal
///   kernels (`intern_ty`, `mk_args`, `Sharded::lock`) away from the front L1i/iTLB pages.
/// - Sorts surviving clusters by descending scale-invariant heat density `cluster_heat / (cluster_words + 64)`,
///   keeping `entry_func` pinned at index `0`.
fn cluster_hot_order_c3(m: &ModuleBuf, hot_order: &mut [u32], alias_of: &[u32]) {
    const MAX_CLUSTER_WORDS: u64 = 16_384; // 64 KiB = 4 Apple Silicon 16 KiB iTLB pages
    let n = hot_order.len();
    if n < 3 || m.native_fns.is_empty() {
        return;
    }

    let n_funcs = m.n_funcs;
    let mut local_of = vec![u32::MAX; n_funcs];
    for (idx, &fid) in hot_order.iter().enumerate() {
        if (fid as usize) < n_funcs {
            local_of[fid as usize] = idx as u32;
        }
    }

    let entry_canon = resolve_alias(m.entry_func, alias_of) as usize;
    let entry_idx = if entry_canon < n_funcs { local_of[entry_canon] } else { u32::MAX };

    // 1. Measure exact hot word length (excluding any split cold tail after `COLD_SPLIT_MARKER`) and extract
    //    unique hot-prefix `(callee_idx, sites)` per caller.
    let mut hot_words = vec![32u64; n];
    let mut out_edges: Vec<Vec<(u32, u16)>> = vec![Vec::new(); n];
    let mut in_deg = vec![0u32; n];
    let mut in_sites = vec![0u32; n];
    let mut best_caller = vec![u32::MAX; n];
    let mut best_caller_sites = vec![0u16; n];
    let mut scratch_callees: Vec<u32> = Vec::new();
    let mut any_edge = false;

    for (u_idx, &fid) in hot_order.iter().enumerate() {
        let Some(Some(nf)) = m.native_fns.get(fid as usize) else { continue };
        let marker = if nf.words.len() >= 12 {
            nf.words.iter().rposition(|&w| w == COLD_SPLIT_MARKER).filter(|&pos| pos > 0 && pos + 1 < nf.words.len())
        } else {
            None
        };
        let hot_len = marker.unwrap_or(nf.words.len());
        hot_words[u_idx] = (hot_len as u64).max(1);
        let limit_word = marker.map_or(u32::MAX, |p| p as u32);

        scratch_callees.clear();
        for &r in &nf.relocs {
            if let NativeReloc::CallFunc { word, func, .. } = r
                && word < limit_word
            {
                let c = resolve_alias(func, alias_of) as usize;
                if c < n_funcs {
                    let v = local_of[c];
                    if v != u32::MAX && v as usize != u_idx {
                        scratch_callees.push(v);
                    }
                }
            }
        }
        if scratch_callees.is_empty() {
            continue;
        }
        scratch_callees.sort_unstable();
        let mut edges = Vec::new();
        let mut p = 0usize;
        while p < scratch_callees.len() {
            let v = scratch_callees[p];
            let start = p;
            while p < scratch_callees.len() && scratch_callees[p] == v {
                p += 1;
            }
            let sites = ((p - start) as u32).min(4) as u16;
            let vi = v as usize;
            in_deg[vi] = in_deg[vi].saturating_add(1);
            in_sites[vi] = in_sites[vi].saturating_add(sites as u32);
            edges.push((v, sites));
            any_edge = true;
        }
        out_edges[u_idx] = edges;
    }

    if !any_edge {
        return;
    }

    // 2. Compute intrinsic post-ICF heat per hot function (fan-in + hot-dispatcher credit + bounded layout rank).
    let mut heat = vec![1u64; n];
    for u in 0..n {
        let layout_bonus = (((n - u) as u64) * 8) / (n as u64);
        let mut out_hot: u64 = 0;
        for &(v, _) in &out_edges[u] {
            let d = in_deg[v as usize];
            if d >= 4 {
                out_hot += (d.min(32)) as u64;
            }
        }
        let dispatcher_credit = (out_hot / 2).min(512);
        let base = (in_deg[u] as u64) * 24 + (in_sites[u] as u64) * 8 + layout_bonus;
        heat[u] = (base + dispatcher_credit).max(1);
    }

    // 3. Record each callee's dominant hot caller (most call sites, tie-broken by caller heat then index).
    for u in 0..n {
        if u as u32 == entry_idx {
            continue;
        }
        let hu = heat[u];
        for &(v, sites) in &out_edges[u] {
            let vi = v as usize;
            let prev = best_caller[vi];
            let prev_sites = best_caller_sites[vi];
            let better = prev == u32::MAX
                || sites > prev_sites
                || (sites == prev_sites && hu > heat[prev as usize]);
            if better {
                best_caller[vi] = u as u32;
                best_caller_sites[vi] = sites;
            }
        }
    }

    // 4. C³ Union-Find chain clustering in descending `heat[v]` order.
    let mut uf_parent: Vec<u32> = (0..n as u32).collect();
    let c_head: Vec<u32> = (0..n as u32).collect();
    let mut c_tail: Vec<u32> = (0..n as u32).collect();
    let mut next_in_c: Vec<u32> = vec![u32::MAX; n];
    let mut c_words: Vec<u64> = hot_words;
    let mut c_heat: Vec<u64> = heat.clone();
    let mut c_first_pos: Vec<u32> = (0..n as u32).collect();
    let mut c_alive: Vec<bool> = vec![true; n];

    let find_root = |parent: &mut [u32], mut x: u32| -> u32 {
        while parent[x as usize] != x {
            let gp = parent[parent[x as usize] as usize];
            parent[x as usize] = gp;
            x = gp;
        }
        x
    };

    let mut visit_order: Vec<u32> = (0..n as u32).collect();
    visit_order.sort_unstable_by(|&a, &b| heat[b as usize].cmp(&heat[a as usize]).then_with(|| a.cmp(&b)));

    for v in visit_order {
        if v == entry_idx {
            continue;
        }
        let vi = v as usize;
        let u = best_caller[vi];
        if u == u32::MAX || u == entry_idx {
            continue;
        }
        // Do not lock universal kernels (called from >= 16 distinct callers with no single dominant caller)
        // inside one random caller's cluster — keep them at peak density in the front L1i/iTLB pages.
        if in_deg[vi] >= 16 && (best_caller_sites[vi] as u32) * 2 < in_sites[vi] {
            continue;
        }
        let ru = find_root(&mut uf_parent, u) as usize;
        let rv = find_root(&mut uf_parent, v) as usize;
        if ru == rv {
            continue;
        }
        let merged_words = c_words[ru] + c_words[rv];
        if merged_words > MAX_CLUSTER_WORDS {
            continue;
        }
        // C³ density-dilution guard: refuse merge if merged density drops > 8x below the hotter cluster.
        let wu = c_words[ru].max(16) as u128;
        let wv = c_words[rv].max(16) as u128;
        let wm = merged_words.max(16) as u128;
        let hm = (c_heat[ru] + c_heat[rv]) as u128;
        let hu = c_heat[ru] as u128;
        let hv = c_heat[rv] as u128;
        if hm * wu * 8 < hu * wm || hm * wv * 8 < hv * wm {
            continue;
        }

        // Append cluster `rv` onto the tail of cluster `ru`.
        let tail_u = c_tail[ru] as usize;
        next_in_c[tail_u] = c_head[rv];
        c_tail[ru] = c_tail[rv];
        c_words[ru] = merged_words;
        c_heat[ru] += c_heat[rv];
        if c_first_pos[rv] < c_first_pos[ru] {
            c_first_pos[ru] = c_first_pos[rv];
        }
        uf_parent[rv] = ru as u32;
        c_alive[rv] = false;
    }

    // 5. Sort surviving clusters by descending scale-invariant density `c_heat / (c_words + 64)`,
    //    keeping `entry_idx` pinned first at index 0.
    let mut clusters: Vec<u32> = Vec::new();
    for (r, &alive) in c_alive.iter().enumerate() {
        if alive && r as u32 != entry_idx {
            clusters.push(r as u32);
        }
    }
    clusters.sort_unstable_by(|&a, &b| {
        let ai = a as usize;
        let bi = b as usize;
        let lhs = (c_heat[bi] as u128) * ((c_words[ai] + 64) as u128);
        let rhs = (c_heat[ai] as u128) * ((c_words[bi] + 64) as u128);
        lhs.cmp(&rhs).then_with(|| c_first_pos[ai].cmp(&c_first_pos[bi]))
    });

    let mut out: Vec<u32> = Vec::with_capacity(n);
    if entry_idx != u32::MAX && c_alive[entry_idx as usize] {
        let mut cur = c_head[entry_idx as usize];
        while cur != u32::MAX {
            out.push(hot_order[cur as usize]);
            cur = next_in_c[cur as usize];
        }
    }
    for r in clusters {
        let mut cur = c_head[r as usize];
        while cur != u32::MAX {
            out.push(hot_order[cur as usize]);
            cur = next_in_c[cur as usize];
        }
    }
    debug_assert_eq!(out.len(), n);
    hot_order.copy_from_slice(&out);
}

/// Computes live `FuncId` mask when `m.n_ops == 0` (pure-`NativeFn` modules with no IR ops).
fn pure_native_live_ids(m: &ModuleBuf, strip: bool) -> Vec<bool> {
    let n = m.n_funcs;
    if !strip {
        return (0..n).map(|f| m.native_fns.get(f).is_some_and(Option::is_some)).collect();
    }
    let mut live = vec![false; n];
    let mut q = Vec::new();
    let mark = |fid: u32, live: &mut [bool], q: &mut Vec<u32>| {
        let i = fid as usize;
        if i < n && !live[i] && m.native_fns.get(i).is_some_and(Option::is_some) {
            live[i] = true;
            q.push(fid);
        }
    };
    mark(m.entry_func, &mut live, &mut q);
    if let Some((p, _)) = m.personality {
        mark(p.0, &mut live, &mut q);
    }
    for &(_, f) in &m.exports {
        mark(f, &mut live, &mut q);
    }
    for r in &m.relocs {
        if let RelocTarget::Func(f) = r.target {
            mark(f.0, &mut live, &mut q);
        }
    }
    for r in &m.tdata_relocs {
        if let RelocTarget::Func(f) = r.target {
            mark(f.0, &mut live, &mut q);
        }
    }
    let mut head = 0;
    while head < q.len() {
        let fid = q[head] as usize;
        head += 1;
        if let Some(Some(nf)) = m.native_fns.get(fid) {
            for r in &nf.relocs {
                match *r {
                    NativeReloc::CallFunc { func, .. }
                    | NativeReloc::FuncAddr { func, .. }
                    | NativeReloc::X64Rel32Func { func, .. } => {
                        mark(func, &mut live, &mut q);
                    }
                    _ => {}
                }
            }
        }
    }
    live
}

/// Returns `(start_op, end_op)` for a stencil-fallback function `fid`, if it has IR ops.
#[inline]
pub(crate) fn stencil_op_range(
    func_first: &[u32],
    ops: &[Op],
    n_ops: usize,
    fs: Option<&Funcs>,
    fid: usize,
) -> Option<(usize, usize)> {
    let s = *func_first.get(fid)? as usize;
    if s >= n_ops {
        return None;
    }
    let e = if let Some(f) = fs {
        let r = f.of_id.get(fid).copied().unwrap_or(u32::MAX);
        if r != u32::MAX {
            f.end(r as usize, n_ops) as usize
        } else {
            f.holder(s as u32).map_or(n_ops, |r| f.end(r, n_ops) as usize)
        }
    } else {
        let mut idx = s + 1;
        while idx < n_ops && ops[idx].code != OP_PROLOGUE {
            idx += 1;
        }
        idx
    };
    Some((s, e))
}

/// Measure one stencil-fallback function's exact emitted ARM64 word count.
fn measure_stencil_fn(
    tab: &crate::cpu::tables::Tables,
    ops: &[Op],
    block_first: &[u32],
    bh: &[u32],
    s: usize,
    e: usize,
    far_calls: bool,
    far_bits: &[u32],
) -> u32 {
    let mut w = 0u32;
    for idx in s..e {
        let far = far_calls || (!far_bits.is_empty() && is_bit(far_bits, idx));
        w = w.wrapping_add(measure_op_at(ops, tab, bh, block_first, idx, s, e, far).1);
    }
    w
}

const SELF_FUNC_SENTINEL: u32 = u32::MAX;
const FX_K: u64 = 0x517cc1b727220a95;

#[derive(Clone, Copy)]
struct U64Out(*mut u64);
unsafe impl Send for U64Out {}
unsafe impl Sync for U64Out {}
impl U64Out {
    #[inline]
    fn p(self) -> *mut u64 {
        self.0
    }
}

#[inline]
fn fx_mix(h: u64, v: u64) -> u64 {
    (h.rotate_left(5) ^ v).wrapping_mul(FX_K)
}

#[inline]
fn resolve_alias(mut fid: u32, alias_of: &[u32]) -> u32 {
    while let Some(&next) = alias_of.get(fid as usize) {
        if next == u32::MAX || next == fid {
            break;
        }
        fid = next;
    }
    fid
}

fn compress_aliases(alias_of: &mut [u32]) {
    for i in 0..alias_of.len() {
        let mut c = alias_of[i];
        if c == u32::MAX {
            continue;
        }
        while let Some(&next) = alias_of.get(c as usize) {
            if next == u32::MAX || next == c {
                break;
            }
            c = next;
        }
        alias_of[i] = c;
    }
}

/// Round-invariant 64-bit hash of a [`NativeFn`] (`words`/`bytes`, `unwind`, `call_sites`, and non-target reloc fields).
/// Two `NativeFn`s can only fold if their `base_hash` is identical.
fn hash_native_base(nf: &NativeFn) -> u64 {
    let mut h = fx_mix(
        (nf.words.len() as u64)
            ^ ((nf.bytes.len() as u64) << 16)
            ^ ((nf.relocs.len() as u64) << 32)
            ^ ((nf.call_sites.len() as u64) << 48),
        (nf.unwind.frame_bytes as u64)
            | ((nf.unwind.saved_gpr_mask as u64) << 32)
            | ((nf.unwind.saved_fpr_mask as u64) << 48)
            | ((nf.unwind.has_fp_lr as u64) << 56)
            | ((nf.unwind.frameless as u64) << 57),
    );
    let mut chunks = nf.words.chunks_exact(2);
    for pair in &mut chunks {
        h = fx_mix(h, (pair[0] as u64) | ((pair[1] as u64) << 32));
    }
    if let Some(&last) = chunks.remainder().first() {
        h = fx_mix(h, last as u64);
    }
    if !nf.bytes.is_empty() {
        let mut bchunks = nf.bytes.chunks_exact(8);
        for blk in &mut bchunks {
            h = fx_mix(h, u64::from_le_bytes(blk.try_into().unwrap()));
        }
        if !bchunks.remainder().is_empty() {
            let mut tail = [0u8; 8];
            tail[..bchunks.remainder().len()].copy_from_slice(bchunks.remainder());
            h = fx_mix(h, u64::from_le_bytes(tail));
        }
    }
    for cs in &nf.call_sites {
        let w = (cs.call_word as u64) | ((cs.lpad_word as u64) << 32) ^ (u64::from(cs.is_catch) << 63);
        h = fx_mix(h, w);
    }
    for &r in &nf.relocs {
        let (tag, a, b) = match r {
            NativeReloc::CallFunc { word, is_tail, .. } => (0u64, word as u64, u64::from(is_tail)),
            NativeReloc::CallExt { word, import, is_tail } => {
                (1u64, word as u64, (import as u64) | (u64::from(is_tail) << 32))
            }
            NativeReloc::FuncAddr { word, func } => (2u64, word as u64, func as u64),
            NativeReloc::RodataAddr { word, off } => (3u64, word as u64, off as u64),
            NativeReloc::DataAddr { word, off } => (4u64, word as u64, off as u64),
            NativeReloc::ExtDataGot { word, import } => (5u64, word as u64, import as u64),
            NativeReloc::TlsAddr { word, tlv } => (6u64, word as u64, tlv as u64),
            NativeReloc::JumpTable { word, jmptab } => (7u64, word as u64, jmptab as u64),
            NativeReloc::Arm64TlsLocalExec { word, tlv } => (8u64, word as u64, tlv as u64),
            NativeReloc::Arm64TlsDescGot { word, tlv } => (9u64, word as u64, tlv as u64),
            NativeReloc::X64Rel32Func { off, is_tail, .. } => (10u64, off as u64, u64::from(is_tail)),
            NativeReloc::X64GotRel32Ext { off, import, is_tail } => {
                (11u64, off as u64, (import as u64) | (u64::from(is_tail) << 32))
            }
            NativeReloc::X64Rel32Rodata { off, ro_off } => (12u64, off as u64, ro_off as u64),
            NativeReloc::X64Rel32Data { off, data_off } => (13u64, off as u64, data_off as u64),
            NativeReloc::X64Rel32JumpTable { off, jmptab } => (14u64, off as u64, jmptab as u64),
            NativeReloc::X64TlsLocalExec { off, tlv } => (15u64, off as u64, tlv as u64),
            NativeReloc::X64TlsDescGot { off, tlv } => (16u64, off as u64, tlv as u64),
            NativeReloc::X64TlvDesc { off, tlv } => (17u64, off as u64, tlv as u64),
        };
        h = fx_mix(h, (tag << 56) ^ (a << 24) ^ b);
    }
    h
}

/// Mixes normalized `CallFunc`/`X64Rel32Func` targets (`self_fid` -> `SELF_FUNC_SENTINEL`, aliases resolved) into `base_hash`.
#[inline]
fn hash_native_full(base_hash: u64, nf: &NativeFn, fid: u32, alias_of: &[u32]) -> u64 {
    let mut h = base_hash;
    for &r in &nf.relocs {
        match r {
            NativeReloc::CallFunc { func, .. } | NativeReloc::X64Rel32Func { func, .. } => {
                let c = resolve_alias(func, alias_of);
                let norm = if c == fid { SELF_FUNC_SENTINEL } else { c };
                h = fx_mix(h, norm as u64);
            }
            _ => {}
        }
    }
    h
}

#[inline]
fn normalize_native_reloc(r: NativeReloc, self_fid: u32, alias_of: &[u32]) -> NativeReloc {
    match r {
        NativeReloc::CallFunc { word, func, is_tail } => {
            let c = resolve_alias(func, alias_of);
            let norm = if c == self_fid { SELF_FUNC_SENTINEL } else { c };
            NativeReloc::CallFunc { word, func: norm, is_tail }
        }
        NativeReloc::X64Rel32Func { off, func, is_tail } => {
            let c = resolve_alias(func, alias_of);
            let norm = if c == self_fid { SELF_FUNC_SENTINEL } else { c };
            NativeReloc::X64Rel32Func { off, func: norm, is_tail }
        }
        other => other,
    }
}

/// Exact structural equality check between two [`NativeFn`]s modulo self-recursive calls and resolved aliases.
fn native_fns_equal(a: &NativeFn, fid_a: u32, b: &NativeFn, fid_b: u32, alias_of: &[u32]) -> bool {
    if a.words.len() != b.words.len()
        || a.bytes.len() != b.bytes.len()
        || a.relocs.len() != b.relocs.len()
        || a.call_sites.len() != b.call_sites.len()
        || a.unwind != b.unwind
    {
        return false;
    }
    if a.words != b.words || a.bytes != b.bytes || a.call_sites != b.call_sites {
        return false;
    }
    for (&ra, &rb) in a.relocs.iter().zip(&b.relocs) {
        if normalize_native_reloc(ra, fid_a, alias_of) != normalize_native_reloc(rb, fid_b, alias_of) {
            return false;
        }
    }
    true
}

/// Safe O(N) Post-Opt Native ARM64 Machine-Code Identical Code Folding (ICF):
/// deduplicates address-not-taken live `NativeFn`s with identical ARM64 machine code, normalized relocs
/// (including self-recursive calls normalized to `SELF_FUNC_SENTINEL` and transitive folded callees across up to
/// 3 fixed-point rounds), compact unwind metadata, and LSDA call sites.
///
/// Address-taken / ABI-rooted functions (`entry_func`, `personality`, `exports`, live data/tdata relocs,
/// `NativeReloc::FuncAddr`, `OP_FUNCADDR`) are strictly pinned and never folded onto another pinned function
/// (preserving pointer identity `&f1 != &f2`). Unpinned duplicates MAY fold onto an identical pinned canonical
/// (promoting the pinned canonical into the hotter `order` position if the unpinned copy appeared earlier).
fn fold_identical_native_fns(
    pool: &concorde_cpu::Pool,
    m: &ModuleBuf,
    fs: Option<&Funcs>,
    order: &mut Vec<u32>,
    alias_of: &mut [u32],
) -> usize {
    let n_funcs = m.n_funcs;
    if !m.has_native_fns() || order.len() < 2 {
        return 0;
    }
    compress_aliases(alias_of);

    let native_slots: Vec<(usize, u32)> = order
        .iter()
        .enumerate()
        .filter_map(|(pos, &fid)| m.native_fns.get(fid as usize).and_then(Option::as_ref).map(|_| (pos, fid)))
        .collect();
    if native_slots.len() < 2 {
        return 0;
    }

    // 1. Mark all address-taken / ABI-rooted `FuncId`s as pinned (exact sound rule matching `strip::fold_identical`).
    let pinned_fid: Vec<AtomicBool> = (0..n_funcs).map(|_| AtomicBool::new(false)).collect();
    let pin = |f: u32| {
        if let Some(slot) = pinned_fid.get(f as usize) {
            slot.store(true, Ordering::Relaxed);
        }
    };
    pin(m.entry_func);
    if let Some((p, _)) = m.personality {
        pin(p.0);
    }
    for &(_, f) in &m.exports {
        pin(f);
    }
    let vfe_dead: &[u32] = fs.map_or(&[], |f| &f.vfe_dead);
    let m_relocs = m.relocs.as_slice();
    let pin_data_relocs = |lo: usize, hi: usize| {
        for r in &m_relocs[lo..hi] {
            if let RelocTarget::Func(f) = r.target
                && (vfe_dead.is_empty() || vfe_dead.binary_search(&r.at).is_err())
                && let Some(slot) = pinned_fid.get(f.0 as usize)
            {
                slot.store(true, Ordering::Relaxed);
            }
        }
    };
    if m_relocs.len() >= 16_384 {
        par_chunks(pool, m_relocs.len(), 4096, &pin_data_relocs);
    } else {
        pin_data_relocs(0, m_relocs.len());
    }
    for r in &m.tdata_relocs {
        if let RelocTarget::Func(f) = r.target {
            pin(f.0);
        }
    }

    let native_fns = &m.native_fns;
    let ops = m.ops();
    let n_ops = m.n_ops;
    let ffo = &m.func_first_op.as_slice()[..n_funcs];
    if n_ops > 0 {
        let pre = fs.and_then(|f| f.starts.first().copied()).map_or(0, |s| (s as usize).min(n_ops));
        for op in &ops[..pre] {
            if op.code == OP_FUNCADDR {
                pin(op.a);
            }
        }
    }
    let scan_order_pins = |lo: usize, hi: usize| {
        for &fid in &order[lo..hi] {
            let i = fid as usize;
            if let Some(Some(nf)) = native_fns.get(i) {
                for &r in &nf.relocs {
                    match r {
                        NativeReloc::FuncAddr { func, .. } => {
                            if let Some(slot) = pinned_fid.get(func as usize) {
                                slot.store(true, Ordering::Relaxed);
                            }
                        }
                        // On x86_64, `call rel32` (0xE8) and `jmp rel32` (0xE9) are direct calls/tailcalls;
                        // any other `X64Rel32Func` (e.g. `lea reg, [rip+disp32]`) takes the function's address!
                        NativeReloc::X64Rel32Func { off, func, .. } => {
                            let is_direct_branch = off > 0
                                && matches!(nf.bytes.get(off as usize - 1).copied(), Some(0xE8 | 0xE9));
                            if !is_direct_branch
                                && let Some(slot) = pinned_fid.get(func as usize)
                            {
                                slot.store(true, Ordering::Relaxed);
                            }
                        }
                        _ => {}
                    }
                }
            } else if n_ops > 0
                && let Some((s, e)) = stencil_op_range(ffo, ops, n_ops, fs, i)
            {
                for op in &ops[s..e] {
                    if op.code == OP_FUNCADDR
                        && let Some(slot) = pinned_fid.get(op.a as usize)
                    {
                        slot.store(true, Ordering::Relaxed);
                    }
                }
            }
        }
    };
    if order.len() >= 512 {
        par_chunks(pool, order.len(), 256, &scan_order_pins);
    } else {
        scan_order_pins(0, order.len());
    }
    // Propagate pins from any pre-opt alias to its canonical target so pinned aliases never merge onto another pinned fn.
    for (fid, &canon) in alias_of.iter().enumerate() {
        if canon != u32::MAX
            && pinned_fid[fid].load(Ordering::Relaxed)
            && let Some(slot) = pinned_fid.get(canon as usize)
        {
            slot.store(true, Ordering::Relaxed);
        }
    }

    // 2. Parallel round-invariant `base_hash` computation + singleton bucket elimination.
    let mut base_hashes = vec![0u64; native_slots.len()];
    let bh_out = U64Out(base_hashes.as_mut_ptr());
    let hash_base_range = |lo: usize, hi: usize| {
        for idx in lo..hi {
            let fid = native_slots[idx].1 as usize;
            let h = hash_native_base(native_fns[fid].as_ref().unwrap());
            // SAFETY: index `idx` is uniquely owned by this worker.
            unsafe { *bh_out.p().add(idx) = h };
        }
    };
    if native_slots.len() >= 512 {
        par_chunks(pool, native_slots.len(), 256, &hash_base_range);
    } else {
        hash_base_range(0, native_slots.len());
    }

    // Only buckets with >= 2 functions and >= 1 unpinned function can ever fold.
    let mut bucket_counts: FxMap<u64, (u32, u32)> =
        FxMap::with_capacity_and_hasher(native_slots.len(), Default::default());
    for (&(_, fid), &bh) in native_slots.iter().zip(&base_hashes) {
        let is_pinned = pinned_fid[fid as usize].load(Ordering::Relaxed);
        let e = bucket_counts.entry(bh).or_insert((0, 0));
        e.0 += 1;
        if !is_pinned {
            e.1 += 1;
        }
    }

    // `(ord_pos, fid, base_hash, is_pinned)` in exact ascending `order` (hot -> cold) sequence.
    let mut cands: Vec<(usize, u32, u64, bool)> = Vec::new();
    for (&(pos, fid), &bh) in native_slots.iter().zip(&base_hashes) {
        let (tot, unpinned) = bucket_counts[&bh];
        if tot >= 2 && unpinned >= 1 {
            cands.push((pos, fid, bh, pinned_fid[fid as usize].load(Ordering::Relaxed)));
        }
    }
    if cands.len() < 2 {
        return 0;
    }

    // 3. Up to 3 fixed-point rounds (catches cascading generic monomorphization duplicates calling folded helpers).
    let mut total_folded = 0usize;
    for _round in 0..3 {
        let mut folded_this_round = 0usize;
        // Key: `(full_hash, words_len)` -> `(cand_idx, ord_pos, canon_fid, canon_pinned)`.
        let mut canon_first: FxMap<(u64, u32), (usize, usize, u32, bool)> =
            FxMap::with_capacity_and_hasher(cands.len(), Default::default());
        let mut canon_extra: FxMap<(u64, u32), Vec<(usize, usize, u32, bool)>> = FxMap::default();

        for cand_idx in 0..cands.len() {
            let (ord_pos, fid, base_h, is_pinned) = cands[cand_idx];
            if fid == u32::MAX {
                continue;
            }
            let nf = native_fns[fid as usize].as_ref().unwrap();
            let full_h = hash_native_full(base_h, nf, fid, alias_of);
            let key = (full_h, nf.code_byte_len() as u32);

            let mut matched = false;
            if let Some(entry) = canon_first.get_mut(&key) {
                let c_nf = native_fns[entry.2 as usize].as_ref().unwrap();
                if native_fns_equal(c_nf, entry.2, nf, fid, alias_of) {
                    matched = true;
                    if !is_pinned {
                        alias_of[fid as usize] = entry.2;
                        order[ord_pos] = u32::MAX;
                        cands[cand_idx].1 = u32::MAX;
                        folded_this_round += 1;
                    } else if !entry.3 {
                        // Promote pinned `fid` into the hotter unpinned canonical's slot `entry.1`.
                        let old_unpinned = entry.2;
                        order[entry.1] = fid;
                        order[ord_pos] = u32::MAX;
                        alias_of[old_unpinned as usize] = fid;
                        cands[entry.0].1 = fid;
                        cands[entry.0].3 = true;
                        cands[cand_idx].1 = u32::MAX;
                        entry.2 = fid;
                        entry.3 = true;
                        folded_this_round += 1;
                    }
                    // Else: both are pinned; keep both at their distinct addresses.
                }
            } else {
                canon_first.insert(key, (cand_idx, ord_pos, fid, is_pinned));
                matched = true;
            }

            if !matched {
                let extras = canon_extra.entry(key).or_default();
                let mut found = false;
                for entry in extras.iter_mut() {
                    let c_nf = native_fns[entry.2 as usize].as_ref().unwrap();
                    if native_fns_equal(c_nf, entry.2, nf, fid, alias_of) {
                        found = true;
                        if !is_pinned {
                            alias_of[fid as usize] = entry.2;
                            order[ord_pos] = u32::MAX;
                            cands[cand_idx].1 = u32::MAX;
                            folded_this_round += 1;
                        } else if !entry.3 {
                            let old_unpinned = entry.2;
                            order[entry.1] = fid;
                            order[ord_pos] = u32::MAX;
                            alias_of[old_unpinned as usize] = fid;
                            cands[entry.0].1 = fid;
                            cands[entry.0].3 = true;
                            cands[cand_idx].1 = u32::MAX;
                            entry.2 = fid;
                            entry.3 = true;
                            folded_this_round += 1;
                        }
                        break;
                    }
                }
                if !found {
                    extras.push((cand_idx, ord_pos, fid, is_pinned));
                }
            }
        }

        if folded_this_round == 0 {
            break;
        }
        total_folded += folded_this_round;
        compress_aliases(alias_of);
    }

    if total_folded > 0 {
        order.retain(|&fid| fid != u32::MAX);
        compress_aliases(alias_of);
    }
    total_folded
}

/// Plan exact `__TEXT.__text` placement for a module with `NativeFn`s and/or `func_order`, automatically synthesizing
/// ±128 MiB far-call veneer islands whenever the binary reaches `be.far_threshold` words.
pub(crate) fn plan_native_layout(
    be: &CpuBackend,
    m: &ModuleBuf,
    strip: bool,
    fs: Option<&Funcs>,
) -> Result<NativeLayout, String> {
    plan_native_layout_impl(be, m, strip, fs, false)
}

/// Returns `true` when linking an `-O0` TPDE baseline module (no BOLT `func_order`, no `-Oz` `compact_eh`,
/// no hot/cold hints, and `CONCORDE_TPDE=1` active): skips heavy `-O3` native-ICF, cold-section string matching,
/// C³ clustering, and cold-tail marker scans so Mach-O linking matches raw `-O0` speed.
#[inline]
fn is_fast_tpde_o0(m: &ModuleBuf) -> bool {
    static TPDE_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *TPDE_ON.get_or_init(|| {
        std::env::var_os("CONCORDE_TPDE").is_some_and(|v| v != "0" && !v.is_empty())
    });
    on && m.func_order.is_empty() && !m.compact_eh && m.fn_hints.is_empty()
}

pub(crate) fn plan_native_layout_impl(
    be: &CpuBackend,
    m: &ModuleBuf,
    strip: bool,
    fs: Option<&Funcs>,
    split_cold_tails: bool,
) -> Result<NativeLayout, String> {
    let n_funcs = m.n_funcs;
    let fast_o0 = is_fast_tpde_o0(m);
    let ffo = &m.func_first_op.as_slice()[..n_funcs];
    let ops = m.ops();
    // Guard against any caller passing a stale pre-opt `Funcs` whose `native_live` was built before `m.native_fns`.
    let recomputed_fs = (strip
        && m.n_ops > 0
        && m.has_native_fns()
        && fs.is_some_and(|f| f.native_live.len() != n_funcs))
        .then(|| Funcs::reachable(m));
    let fs = recomputed_fs.as_ref().or(fs);
    // Map each non-native function's non-zero `OP_PROLOGUE` op offset to its canonical lowest-id `NativeFn` so
    // ICF-aliased `FuncId`s sharing the same IR prologue redirect straight to the single `NativeFn` (zero duplicate
    // stencils). Under `-O0` TPDE (`fast_o0`, where `sync_native_live` keeps `f.live[r] == true` for every live fn
    // and pre-native ICF is off), filtering to live regions avoids hashing tens of thousands of dead `std` functions;
    // under `-O1+`, `Funcs::reachable` marks `f.native_live[canon]` without `f.live[r]`, so keep all `non_native_ops`.
    let mut native_canon_by_op: FxMap<u32, u32> = FxMap::default();
    if m.n_ops > 0 && m.has_native_fns() {
        let mut non_native_ops: FxSet<u32> = FxSet::default();
        for (fid, &op0) in ffo.iter().enumerate().take(n_funcs) {
            if fast_o0
                && strip
                && let Some(f) = fs
            {
                let r = f.of_id.get(fid).copied().unwrap_or(u32::MAX);
                if r == u32::MAX || !f.live.get(r as usize).copied().unwrap_or(false) {
                    continue;
                }
            }
            if m.native_fns.get(fid).is_none_or(Option::is_none)
                && op0 > 0
                && (op0 as usize) < m.n_ops
                && ops[op0 as usize].code == OP_PROLOGUE
            {
                non_native_ops.insert(op0);
            }
        }
        if !non_native_ops.is_empty() {
            native_canon_by_op.reserve(non_native_ops.len());
            for (fid, nf) in m.native_fns.iter().enumerate().take(n_funcs) {
                if nf.is_some() {
                    let op0 = ffo[fid];
                    if non_native_ops.contains(&op0) {
                        native_canon_by_op.entry(op0).or_insert(fid as u32);
                    }
                }
            }
        }
    }
    let live_ids: Vec<bool> = if m.n_ops == 0 {
        pure_native_live_ids(m, strip)
    } else if strip && let Some(f) = fs {
        (0..n_funcs)
            .map(|fid| {
                if m.native_fns.get(fid).is_some_and(Option::is_some) {
                    f.native_live.get(fid).copied().unwrap_or(false)
                } else if let Some(&canon) = native_canon_by_op.get(&ffo[fid]) {
                    f.native_live.get(canon as usize).copied().unwrap_or(false)
                } else {
                    let r = f.of_id.get(fid).copied().unwrap_or(u32::MAX);
                    r != u32::MAX && f.live[r as usize]
                }
            })
            .collect()
    } else {
        (0..n_funcs)
            .map(|fid| m.native_fns.get(fid).is_some_and(Option::is_some) || (ffo[fid] as usize) < m.n_ops)
            .collect()
    };

    // Build canonical placement order respecting `m.func_order` and deduplicating ICF aliases (both native & stencil).
    let mut order: Vec<u32> = Vec::with_capacity(n_funcs);
    let mut seen_fid = vec![false; n_funcs];
    let mut canon_by_op: FxMap<u32, u32> = FxMap::default();
    let mut alias_of: Vec<u32> = vec![u32::MAX; n_funcs]; // alias_fid -> canon_fid

    let mut try_push = |fid: u32| {
        let i = fid as usize;
        if i >= n_funcs || !live_ids[i] || seen_fid[i] {
            return;
        }
        seen_fid[i] = true;
        if m.native_fns.get(i).is_some_and(Option::is_some) {
            order.push(fid);
        } else if (ffo[i] as usize) < m.n_ops {
            let op0 = ffo[i];
            if let Some(&canon) = native_canon_by_op.get(&op0) {
                alias_of[i] = canon;
                // Place `canon` at the first hot `func_order` position of any of its aliases if not placed yet.
                let ci = canon as usize;
                if live_ids[ci] && !seen_fid[ci] {
                    seen_fid[ci] = true;
                    order.push(canon);
                }
            } else if let Some(&canon) = canon_by_op.get(&op0) {
                alias_of[i] = canon;
            } else {
                canon_by_op.insert(op0, fid);
                order.push(fid);
            }
        }
    };
    for &fid in &m.func_order {
        try_push(fid);
    }
    for fid in 0..n_funcs as u32 {
        try_push(fid);
    }

    let hot_count = if fast_o0 {
        order.len()
    } else {
        // Post-Opt Native ARM64 Machine-Code ICF: fold identical live `NativeFn`s (with address-taken safety).
        fold_identical_native_fns(be.pool, m, fs, &mut order, &mut alias_of);

        // Stably split cold/diagnostic/panic/trap-only functions into `__TEXT,__text_cold` / `.text.cold`
        // while keeping `order` in strictly ascending address order (`[hot..., cold...]`).
        let hc = partition_hot_cold_order(m, fs, &mut order, &alias_of);

        // Preserve Stage-4 PGO Hot-Ribbon ExtTSP ordering for `FN_HINT_PGO_HOT` functions ahead of C³ clustering
        // (zero overhead / `pgo_n == 0` when PGO is off).
        let pgo_n = preserve_pgo_hot_ribbon(m, &mut order[..hc], &alias_of);
        // Post-ICF C³ / Pettis-Hansen hot clustering on the unprofiled hot tail: packs universal high-fan-in kernels
        // and tight hot caller->callee chains into front Apple Silicon 16 KiB iTLB / L1i pages.
        if hc.saturating_sub(pgo_n) >= 64 {
            cluster_hot_order_c3(m, &mut order[pgo_n..hc], &alias_of);
        }
        hc
    };
    let has_cold = hot_count < order.len();

    // Collect every unique `import` referenced by a 1-word ARM64 `bl`/`b` `CallExt` so we synthesize a shared
    // 3-word `__TEXT,__stubs` trampoline right between hot `__text` and `__text_cold` (±64 MiB reach for all!).
    let mut central_stub_imports: Vec<u32> = Vec::new();
    if !fast_o0 {
        for &fid in &order {
            if let Some(Some(nf)) = m.native_fns.get(fid as usize) {
                for &r in &nf.relocs {
                    if let NativeReloc::CallExt { word, import, .. } = r
                        && nf.words.get(word as usize).copied().is_some_and(is_a64_branch26)
                    {
                        central_stub_imports.push(import);
                    }
                }
            }
        }
        central_stub_imports.sort_unstable();
        central_stub_imports.dedup();
    }

    let any_stencil = order.iter().any(|&fid| !m.native_fns.get(fid as usize).is_some_and(Option::is_some));
    let stencil_bh = if any_stencil && m.n_ops > 0 { block_heads(be.pool, m, fs) } else { Vec::new() };
    let block_first = &m.block_first_op.as_slice()[..m.n_blocks];
    let native_fns = &m.native_fns;
    let n_ops = m.n_ops;
    let tab = &be.tables;

    // Measure every placed function in parallel.
    let measure_all = |far_calls: bool, far_bits: &[u32]| -> Vec<u32> {
        let mut lens = vec![0u32; order.len()];
        let lp = lens.as_mut_ptr() as usize;
        par_chunks(be.pool, order.len(), 64, &|lo, hi| {
            for k in lo..hi {
                let fid = order[k] as usize;
                let w = if let Some(Some(nf)) = native_fns.get(fid) {
                    nf.words.len() as u32
                } else if let Some((s, e)) = stencil_op_range(ffo, ops, n_ops, fs, fid) {
                    measure_stencil_fn(tab, ops, block_first, &stencil_bh, s, e, far_calls, far_bits)
                } else {
                    0
                };
                // SAFETY: index `k` is uniquely owned by this worker.
                unsafe { *(lp as *mut u32).add(k) = w };
            }
        });
        lens
    };

    let mut lens = measure_all(false, &[]);
    let mut split_marker_of: Vec<u32> = Vec::new();
    let mut any_split = false;
    if split_cold_tails && !fast_o0 && hot_count > 0 {
        split_marker_of.resize(hot_count, u32::MAX);
        for k in 0..hot_count {
            let i = order[k] as usize;
            if let Some(Some(nf)) = native_fns.get(i)
                && let Some(pos) = nf.words.iter().rposition(|&w| w == COLD_SPLIT_MARKER)
                && pos > 0
                && pos + 1 < nf.words.len()
            {
                split_marker_of[k] = pos as u32;
                lens[k] = pos as u32;
                any_split = true;
            }
        }
    }
    let has_cold_section = has_cold || any_split;
    let island_stride = ISLAND_STRIDE_WORDS.min(be.far_threshold.max(1));
    let mut fn_word_off = vec![u32::MAX; n_funcs];
    let mut fn_word_len = vec![0u32; n_funcs];
    let mut fn_island = vec![0u32; n_funcs];
    let mut fn_split_tail = vec![u32::MAX; n_funcs];
    let mut split_tails: Vec<SplitColdTail> = Vec::new();
    let mut align_pads: Vec<(u32, u8)> = Vec::new();
    let needs_align16 = |fid: usize, w_len: u32| {
        !fast_o0 && w_len >= NATIVE_ALIGN16_MIN_WORDS && native_fns.get(fid).is_some_and(Option::is_some)
    };
    let mut acc = 0u32;
    for k in 0..hot_count {
        let i = order[k] as usize;
        if needs_align16(i, lens[k]) {
            let pad = (4 - (acc & 3)) & 3;
            if pad > 0 {
                align_pads.push((acc, pad as u8));
                acc = acc.checked_add(pad).ok_or("native code size exceeds 16 GiB")?;
            }
        }
        fn_word_off[i] = acc;
        fn_word_len[i] = lens[k];
        fn_island[i] = acc / island_stride;
        acc = acc.checked_add(lens[k]).ok_or("native code size exceeds 16 GiB")?;
    }
    if !central_stub_imports.is_empty() || has_cold_section {
        let pad = (4 - (acc & 3)) & 3;
        if pad > 0 {
            align_pads.push((acc, pad as u8));
            acc = acc.checked_add(pad).ok_or("native code size exceeds 16 GiB")?;
        }
    }
    let mut hot_words = acc;
    let mut stub_start_word = hot_words;
    let mut ext_stubs: Vec<ExtStub> = Vec::with_capacity(central_stub_imports.len());
    let mut ext_stub_map: FxMap<(u32, u32), u32> =
        FxMap::with_capacity_and_hasher(central_stub_imports.len(), Default::default());
    for &import in &central_stub_imports {
        ext_stub_map.insert((u32::MAX, import), acc);
        ext_stubs.push(ExtStub { word_off: acc, import });
        acc = acc.checked_add(3).ok_or("native stub overflow")?;
    }
    let mut stub_words = acc - stub_start_word;
    let mut cold_start_word = acc;
    let mut cold_words = 0u32;
    if has_cold_section {
        // Place `__text_cold` on a strictly disjoint 16 KiB Apple Silicon hardware page when `hot_words >= 4 KiB`
        // (adding a 4 KiB guard above `stub_end` guarantees disjoint 16 KiB pages regardless of Mach-O header `text_off`).
        cold_start_word = if hot_words >= 1024 {
            acc.checked_add(1024 + 4095).ok_or("native cold section overflow")? & !4095
        } else {
            acc.checked_add(3).ok_or("native cold section overflow")? & !3
        };
        acc = cold_start_word;
        for k in hot_count..order.len() {
            let i = order[k] as usize;
            if needs_align16(i, lens[k]) {
                let pad = (4 - (acc & 3)) & 3;
                if pad > 0 {
                    align_pads.push((acc, pad as u8));
                    acc = acc.checked_add(pad).ok_or("native code size exceeds 16 GiB")?;
                }
            }
            fn_word_off[i] = acc;
            fn_word_len[i] = lens[k];
            fn_island[i] = acc / island_stride;
            acc = acc.checked_add(lens[k]).ok_or("native code size exceeds 16 GiB")?;
        }
        if any_split {
            for k in 0..hot_count {
                let marker = split_marker_of[k];
                if marker == u32::MAX {
                    continue;
                }
                let fid = order[k];
                let total_w = native_fns[fid as usize].as_ref().unwrap().words.len() as u32;
                let cold_len = total_w - marker - 1;
                let st_idx = split_tails.len() as u32;
                fn_split_tail[fid as usize] = st_idx;
                split_tails.push(SplitColdTail {
                    fid,
                    marker,
                    cold_word_off: acc,
                    cold_word_len: cold_len,
                    cold_island: acc / island_stride,
                });
                acc = acc.checked_add(cold_len).ok_or("native cold tail overflow")?;
            }
        }
        cold_words = acc - cold_start_word;
    }
    if any_split && acc >= be.far_threshold {
        return plan_native_layout_impl(be, m, strip, fs, false);
    }
    for (i, &canon) in alias_of.iter().enumerate() {
        if canon != u32::MAX {
            fn_word_off[i] = fn_word_off[canon as usize];
            fn_island[i] = fn_island[canon as usize];
        }
    }

    let mut veneers: Vec<Veneer> = Vec::new();
    let mut veneer_map: FxMap<(u32, u32), u32> = FxMap::default();
    let mut stencil_far_calls = false;
    let mut stencil_far_bits: Vec<u32> = Vec::new();

    // Far-call handling ONLY when total `.text` reaches `be.far_threshold` (default 128 MiB).
    if acc >= be.far_threshold {
        let native_reach = SAFE_B26_WORDS.min(be.far_threshold);
        let n_islands = (acc / island_stride) as usize + 1;
        let mut island_targets: Vec<Vec<u32>> = vec![Vec::new(); n_islands];
        let mut island_ext_stubs: Vec<Vec<u32>> = vec![Vec::new(); n_islands];
        // 1. Detect any `NativeReloc::CallFunc` or 1-word `CallExt` exceeding `native_reach`.
        for &fid in &order {
            let i = fid as usize;
            let Some(Some(nf)) = m.native_fns.get(i) else { continue };
            let base = fn_word_off[i];
            let isl = fn_island[i] as usize;
            for r in &nf.relocs {
                match *r {
                    NativeReloc::CallFunc { word, func, .. } => {
                        let callee = fn_word_off.get(func as usize).copied().unwrap_or(u32::MAX);
                        if callee != u32::MAX && callee.abs_diff(base.wrapping_add(word)) >= native_reach {
                            island_targets[isl].push(func);
                        }
                    }
                    NativeReloc::CallExt { word, import, .. }
                        if nf.words.get(word as usize).copied().is_some_and(is_a64_branch26) =>
                    {
                        if let Some(&sw) = ext_stub_map.get(&(u32::MAX, import))
                            && sw.abs_diff(base.wrapping_add(word)) >= native_reach
                        {
                            island_ext_stubs[isl].push(import);
                        }
                    }
                    _ => {}
                }
            }
        }
        for ts in &mut island_targets {
            ts.sort_unstable();
            ts.dedup();
        }
        for es in &mut island_ext_stubs {
            es.sort_unstable();
            es.dedup();
        }
        // 2. Detect any stencil-fallback near calls exceeding safe reach (parallel across `be.pool`).
        if any_stencil && m.n_ops > 0 {
            use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
            let ops = m.ops();
            let near_total = AtomicU64::new(0);
            par_chunks(be.pool, order.len(), 64, &|lo, hi| {
                let mut local = 0u64;
                for &fid in &order[lo..hi] {
                    if native_fns.get(fid as usize).is_some_and(Option::is_some) {
                        continue;
                    }
                    if let Some((s, e)) = stencil_op_range(ffo, ops, n_ops, fs, fid as usize) {
                        local += ops[s..e].iter().filter(|op| is_near_call(op)).count() as u64;
                    }
                }
                if local > 0 {
                    near_total.fetch_add(local, Ordering::Relaxed);
                }
            });
            let near_calls = near_total.load(Ordering::Relaxed);
            let safe_reach = safe_far_reach(be.far_threshold, near_calls);
            if safe_reach == 0 {
                stencil_far_calls = true;
            } else if near_calls > 0 {
                stencil_far_bits = vec![0u32; m.n_ops.div_ceil(32)];
                let block_first = &m.block_first_op.as_slice()[..m.n_blocks];
                let tab = &be.tables;
                const {
                    assert!(std::mem::size_of::<AtomicU32>() == std::mem::size_of::<u32>());
                    assert!(std::mem::align_of::<AtomicU32>() == std::mem::align_of::<u32>());
                }
                // SAFETY: `stencil_far_bits` is exclusively owned here and `AtomicU32` has identical layout to `u32`;
                // only `fetch_or` writes occur during `par_chunks` before borrowing `stencil_far_bits` again below.
                let bits_atomic: &[AtomicU32] = unsafe {
                    std::slice::from_raw_parts(stencil_far_bits.as_ptr() as *const AtomicU32, stencil_far_bits.len())
                };
                par_chunks(be.pool, order.len(), 64, &|lo, hi| {
                    for &fid in &order[lo..hi] {
                        if native_fns.get(fid as usize).is_some_and(Option::is_some) {
                            continue;
                        }
                        let Some((s, e)) = stencil_op_range(ffo, ops, n_ops, fs, fid as usize) else { continue };
                        let mut b = fn_word_off[fid as usize];
                        for idx in s..e {
                            let op = &ops[idx];
                            if is_near_call(op) {
                                let callee = fn_word_off.get(op.a as usize).copied().unwrap_or(u32::MAX);
                                if callee != u32::MAX && callee.abs_diff(b) >= safe_reach {
                                    bits_atomic[idx >> 5].fetch_or(1u32 << (idx & 31), Ordering::Relaxed);
                                }
                            }
                            b = b.wrapping_add(measure_op_at(ops, tab, &stencil_bh, block_first, idx, s, e, false).1);
                        }
                    }
                });
            }
            if stencil_far_calls || !stencil_far_bits.is_empty() {
                lens = measure_all(stencil_far_calls, &stencil_far_bits);
            }
        }
        // 3. Re-place hot functions, central `__stubs`, and cold functions with 3-word veneer/stub islands.
        align_pads.clear();
        ext_stubs.clear();
        ext_stub_map.clear();
        acc = 0;
        let mut cur_isl = 0usize;
        let flush_island = |cur_isl: &mut usize,
                            target_isl: usize,
                            acc: &mut u32,
                            veneers: &mut Vec<Veneer>,
                            veneer_map: &mut FxMap<(u32, u32), u32>,
                            ext_stubs: &mut Vec<ExtStub>,
                            ext_stub_map: &mut FxMap<(u32, u32), u32>|
         -> Result<(), String> {
            while *cur_isl < target_isl {
                for &callee_fid in &island_targets[*cur_isl] {
                    veneer_map.insert((*cur_isl as u32, callee_fid), *acc);
                    veneers.push(Veneer { word_off: *acc, callee_fid });
                    *acc = acc.checked_add(3).ok_or("native veneer overflow")?;
                }
                for &import in &island_ext_stubs[*cur_isl] {
                    ext_stub_map.insert((*cur_isl as u32, import), *acc);
                    ext_stubs.push(ExtStub { word_off: *acc, import });
                    *acc = acc.checked_add(3).ok_or("native stub overflow")?;
                }
                *cur_isl += 1;
            }
            Ok(())
        };
        for k in 0..hot_count {
            let i = order[k] as usize;
            let isl = fn_island[i] as usize;
            flush_island(&mut cur_isl, isl, &mut acc, &mut veneers, &mut veneer_map, &mut ext_stubs, &mut ext_stub_map)?;
            if needs_align16(i, lens[k]) {
                let pad = (4 - (acc & 3)) & 3;
                if pad > 0 {
                    align_pads.push((acc, pad as u8));
                    acc = acc.checked_add(pad).ok_or("native code size exceeds 16 GiB")?;
                }
            }
            fn_word_off[i] = acc;
            fn_word_len[i] = lens[k];
            acc = acc.checked_add(lens[k]).ok_or("native code size exceeds 16 GiB")?;
        }
        if hot_count > 0 {
            let last_hot_isl = fn_island[order[hot_count - 1] as usize] as usize;
            flush_island(
                &mut cur_isl,
                (last_hot_isl + 1).min(n_islands),
                &mut acc,
                &mut veneers,
                &mut veneer_map,
                &mut ext_stubs,
                &mut ext_stub_map,
            )?;
        }
        if !central_stub_imports.is_empty() || has_cold {
            let pad = (4 - (acc & 3)) & 3;
            if pad > 0 {
                align_pads.push((acc, pad as u8));
                acc = acc.checked_add(pad).ok_or("native code size exceeds 16 GiB")?;
            }
        }
        hot_words = acc;
        stub_start_word = hot_words;
        for &import in &central_stub_imports {
            ext_stub_map.insert((u32::MAX, import), acc);
            ext_stubs.push(ExtStub { word_off: acc, import });
            acc = acc.checked_add(3).ok_or("native stub overflow")?;
        }
        stub_words = acc - stub_start_word;
        if has_cold {
            cold_start_word = if hot_words >= 1024 {
                acc.checked_add(1024 + 4095).ok_or("native cold section overflow")? & !4095
            } else {
                acc.checked_add(3).ok_or("native cold section overflow")? & !3
            };
            acc = cold_start_word;
            for k in hot_count..order.len() {
                let i = order[k] as usize;
                let isl = fn_island[i] as usize;
                flush_island(
                    &mut cur_isl,
                    isl,
                    &mut acc,
                    &mut veneers,
                    &mut veneer_map,
                    &mut ext_stubs,
                    &mut ext_stub_map,
                )?;
                if needs_align16(i, lens[k]) {
                    let pad = (4 - (acc & 3)) & 3;
                    if pad > 0 {
                        align_pads.push((acc, pad as u8));
                        acc = acc.checked_add(pad).ok_or("native code size exceeds 16 GiB")?;
                    }
                }
                fn_word_off[i] = acc;
                fn_word_len[i] = lens[k];
                acc = acc.checked_add(lens[k]).ok_or("native code size exceeds 16 GiB")?;
            }
            flush_island(
                &mut cur_isl,
                n_islands,
                &mut acc,
                &mut veneers,
                &mut veneer_map,
                &mut ext_stubs,
                &mut ext_stub_map,
            )?;
            cold_words = acc - cold_start_word;
        } else {
            flush_island(
                &mut cur_isl,
                n_islands,
                &mut acc,
                &mut veneers,
                &mut veneer_map,
                &mut ext_stubs,
                &mut ext_stub_map,
            )?;
            cold_start_word = acc;
            cold_words = 0;
        }
        for (i, &canon) in alias_of.iter().enumerate() {
            if canon != u32::MAX {
                fn_word_off[i] = fn_word_off[canon as usize];
            }
        }
    }

    let reloc_func_off: Vec<u32> = fn_word_off.iter().map(|&o| if o == u32::MAX { 0 } else { o }).collect();
    let entry_off = fn_word_off.get(m.entry_func as usize).copied().filter(|&o| o != u32::MAX).unwrap_or(0);

    Ok(NativeLayout {
        order,
        fn_word_off,
        fn_word_len,
        reloc_func_off,
        fn_island,
        veneers,
        veneer_map,
        ext_stubs,
        ext_stub_map,
        align_pads,
        hot_words,
        stub_start_word,
        stub_words,
        cold_start_word,
        cold_words,
        total_words: acc,
        entry_off,
        stencil_bh,
        stencil_far_calls,
        stencil_far_bits,
        live_ids,
        split_tails,
        fn_split_tail,
    })
}

#[inline]
fn patch_adrp(w: u32, target: u64, pc: u64) -> Result<u32, String> {
    let pg = ((target >> 12) as i64).wrapping_sub((pc >> 12) as i64);
    if !(-(1 << 20)..(1 << 20)).contains(&pg) {
        return Err(format!("NativeReloc ADRP out of ±4 GiB range (pc={pc:#x}, target={target:#x})"));
    }
    Ok((w & 0x9F00_001F) | (((pg & 3) as u32) << 29) | ((((pg >> 2) & 0x7FFFF) as u32) << 5))
}

#[inline]
fn patch_pageoff0(w: u32, target: u64) -> u32 {
    (w & !0x003F_FC00) | (((target & 0xFFF) as u32) << 10)
}

#[inline]
fn patch_pageoff3(w: u32, target: u64) -> Result<u32, String> {
    if (target & 7) != 0 {
        return Err(format!("NativeReloc GOT/LDR64 target {target:#x} not 8-byte aligned"));
    }
    Ok((w & !0x003F_FC00) | ((((target & 0xFFF) >> 3) as u32) << 10))
}

#[inline]
fn patch_b26(w: u32, target: u64, pc: u64) -> Result<u32, String> {
    let diff = (target as i64).wrapping_sub(pc as i64);
    if (diff & 3) != 0 {
        return Err(format!("NativeReloc branch unaligned (pc={pc:#x}, target={target:#x})"));
    }
    let rel = diff >> 2;
    if !(-(1 << 25)..(1 << 25)).contains(&rel) {
        return Err(format!("NativeReloc branch out of ±128 MiB range (pc={pc:#x}, target={target:#x})"));
    }
    Ok((w & 0xFC00_0000) | ((rel & 0x03FF_FFFF) as u32))
}

/// Target TLS lowering mode for ARM64 [`NativeFn`] relocations.
#[derive(Clone, Copy)]
pub(crate) enum NativeTlsMode<'a> {
    /// Darwin Mach-O TLV descriptor (`tvars_vm + 24 * tlv`, 2-word `adrp+add`).
    DarwinTlv,
    /// Linux AArch64 ELF Local-Exec Variant-I (`tpoffs[tlv] = TLS_TCB_SIZE + off`).
    /// Rewrites the 4-word `MInst::TlsAddr` (`TlsAddr` or `Arm64TlsLocalExec`) in place to
    /// `mrs x0, tpidr_el0` + offset add (`< 16 MiB` or `movz/movk + add` `>= 16 MiB`).
    ElfLocalExec(&'a [u32]),
    /// Linux AArch64 ELF `.so` TLSDESC (`slot_of[tlv] = Some(got_slot)` for 16-byte descriptor).
    ElfTlsDesc(&'a [Option<usize>]),
}

/// Applies one ARM64 `NativeReloc` at shifted word index `word_shift` (`0` for normal functions or hot prefixes,
/// `marker + 1` for split cold tails) into `out[..nw]` placed at `fn_vaddr`.
#[allow(clippy::too_many_arguments)]
fn apply_one_native_reloc(
    r: NativeReloc,
    word_shift: u32,
    fn_vaddr: u64,
    island: u32,
    fn_word_off: &[u32],
    veneer_map: &FxMap<(u32, u32), u32>,
    ext_stub_map: &FxMap<(u32, u32), u32>,
    l: &[u64; N_LAYOUT],
    extra_rodata: Option<(u32, u64)>,
    tls_mode: NativeTlsMode<'_>,
    out: &mut [u32],
) -> Result<(), String> {
    let nw = out.len();
    let text_vm = l[LF_TEXT_VM as usize];
    let rodata_vm = l[LF_RODATA_VM as usize];
    let got_vm = l[LF_GOT_VM as usize];
    let data_vm = l[LF_DATA_VM as usize];
    let tvars_vm = data_vm + l[LF_TVARS_REL as usize];

    match r {
        NativeReloc::CallFunc { word, func, is_tail: _ } => {
            let wi = (word - word_shift) as usize;
            if wi >= nw {
                return Err(format!("NativeReloc::CallFunc word {wi} OOB (len {nw})"));
            }
            let pc = fn_vaddr + 4 * wi as u64;
            let callee_w = fn_word_off
                .get(func as usize)
                .copied()
                .filter(|&o| o != u32::MAX)
                .ok_or_else(|| format!("NativeReloc::CallFunc references dead/unknown func {func}"))?;
            let target = if let Some(&vw) = veneer_map.get(&(island, func)) {
                text_vm + 4 * vw as u64
            } else {
                text_vm + 4 * callee_w as u64
            };
            out[wi] = patch_b26(out[wi], target, pc)?;
        }
        NativeReloc::CallExt { word, import, is_tail: _ } => {
            let wi = (word - word_shift) as usize;
            if wi >= nw {
                return Err(format!("NativeReloc::CallExt word {wi} OOB (len {nw})"));
            }
            let pc = fn_vaddr + 4 * wi as u64;
            if is_a64_branch26(out[wi]) {
                let stub_w = ext_stub_map
                    .get(&(island, import))
                    .or_else(|| ext_stub_map.get(&(u32::MAX, import)))
                    .copied()
                    .ok_or_else(|| format!("NativeReloc::CallExt missing __stubs entry for import {import}"))?;
                let target = text_vm + 4 * stub_w as u64;
                out[wi] = patch_b26(out[wi], target, pc)?;
            } else {
                if wi + 1 >= nw {
                    return Err(format!("NativeReloc GOT pair word {wi} OOB (len {nw})"));
                }
                let target = got_vm + 8 * import as u64;
                out[wi] = patch_adrp(out[wi], target, pc)?;
                out[wi + 1] = patch_pageoff3(out[wi + 1], target)?;
            }
        }
        NativeReloc::ExtDataGot { word, import } => {
            let wi = (word - word_shift) as usize;
            if wi + 1 >= nw {
                return Err(format!("NativeReloc GOT pair word {wi} OOB (len {nw})"));
            }
            let pc = fn_vaddr + 4 * wi as u64;
            let target = got_vm + 8 * import as u64;
            out[wi] = patch_adrp(out[wi], target, pc)?;
            out[wi + 1] = patch_pageoff3(out[wi + 1], target)?;
        }
        NativeReloc::FuncAddr { word, func } => {
            let wi = (word - word_shift) as usize;
            if wi + 1 >= nw {
                return Err(format!("NativeReloc::FuncAddr word {wi} OOB (len {nw})"));
            }
            let pc = fn_vaddr + 4 * wi as u64;
            let callee_w = fn_word_off
                .get(func as usize)
                .copied()
                .filter(|&o| o != u32::MAX)
                .ok_or_else(|| format!("NativeReloc::FuncAddr references dead/unknown func {func}"))?;
            let target = text_vm + 4 * callee_w as u64;
            out[wi] = patch_adrp(out[wi], target, pc)?;
            out[wi + 1] = patch_pageoff0(out[wi + 1], target);
        }
        NativeReloc::RodataAddr { word, off } | NativeReloc::JumpTable { word, jmptab: off } => {
            let wi = (word - word_shift) as usize;
            if wi + 1 >= nw {
                return Err(format!("NativeReloc::RodataAddr word {wi} OOB (len {nw})"));
            }
            let pc = fn_vaddr + 4 * wi as u64;
            let target = match extra_rodata {
                Some((base_len, extra_vm)) if off >= base_len => extra_vm + (off - base_len) as u64,
                _ => rodata_vm + off as u64,
            };
            out[wi] = patch_adrp(out[wi], target, pc)?;
            out[wi + 1] = patch_pageoff0(out[wi + 1], target);
        }
        NativeReloc::DataAddr { word, off } => {
            let wi = (word - word_shift) as usize;
            if wi + 1 >= nw {
                return Err(format!("NativeReloc::DataAddr word {wi} OOB (len {nw})"));
            }
            let pc = fn_vaddr + 4 * wi as u64;
            let target = data_vm + off as u64;
            out[wi] = patch_adrp(out[wi], target, pc)?;
            out[wi + 1] = patch_pageoff0(out[wi + 1], target);
        }
        NativeReloc::TlsAddr { word, tlv } | NativeReloc::Arm64TlsLocalExec { word, tlv } => {
            let wi = (word - word_shift) as usize;
            match tls_mode {
                NativeTlsMode::DarwinTlv => {
                    if matches!(r, NativeReloc::Arm64TlsLocalExec { .. }) {
                        return Err("Arm64TlsLocalExec relocation cannot be linked into Darwin Mach-O".into());
                    }
                    if wi + 1 >= nw {
                        return Err(format!("NativeReloc::TlsAddr word {wi} OOB (len {nw})"));
                    }
                    let pc = fn_vaddr + 4 * wi as u64;
                    let target = tvars_vm + 24 * tlv as u64;
                    out[wi] = patch_adrp(out[wi], target, pc)?;
                    out[wi + 1] = patch_pageoff0(out[wi + 1], target);
                }
                NativeTlsMode::ElfLocalExec(tpoffs) => {
                    if wi + 3 >= nw {
                        return Err(format!("ARM64 ELF Local-Exec TLS word {wi} OOB (len {nw})"));
                    }
                    let tp = *tpoffs
                        .get(tlv as usize)
                        .ok_or_else(|| format!("ARM64 ELF Local-Exec TLS index {tlv} OOB"))?;
                    out[wi] = 0xD53B_D040; // mrs x0, tpidr_el0
                    if tp < (1 << 24) {
                        let hi = (tp >> 12) & 0xFFF;
                        let lo = tp & 0xFFF;
                        out[wi + 1] = if hi != 0 { 0x9140_0000 | (hi << 10) } else { ARM64_NOP };
                        out[wi + 2] = if lo != 0 { 0x9100_0000 | (lo << 10) } else { ARM64_NOP };
                        out[wi + 3] = ARM64_NOP;
                    } else {
                        out[wi + 1] = 0xD280_0010 | ((tp & 0xFFFF) << 5); // movz x16, #lo16
                        out[wi + 2] = 0xF2A0_0010 | (((tp >> 16) & 0xFFFF) << 5); // movk x16, #hi16, lsl #16
                        out[wi + 3] = 0x8B10_0000; // add x0, x0, x16
                    }
                }
                NativeTlsMode::ElfTlsDesc(_) => {
                    return Err("4-word Local-Exec/Darwin TLS NativeFn cannot be linked into ELF .so TLSDESC".into());
                }
            }
        }
        NativeReloc::Arm64TlsDescGot { word, tlv } => {
            let NativeTlsMode::ElfTlsDesc(slot_of) = tls_mode else {
                return Err("Arm64TlsDescGot relocation requires ELF .so TLSDESC mode".into());
            };
            let wi = (word - word_shift) as usize;
            if wi + 2 >= nw {
                return Err(format!("NativeReloc::Arm64TlsDescGot word {wi} OOB (len {nw})"));
            }
            let slot = slot_of
                .get(tlv as usize)
                .copied()
                .flatten()
                .ok_or_else(|| format!("NativeReloc::Arm64TlsDescGot tlv {tlv} has no GOT descriptor"))?;
            let pc = fn_vaddr + 4 * wi as u64;
            let target = got_vm + 8 * slot as u64;
            out[wi] = patch_adrp(out[wi], target, pc)?;
            out[wi + 1] = patch_pageoff3(out[wi + 1], target)?;
            out[wi + 2] = patch_pageoff0(out[wi + 2], target);
        }
        NativeReloc::X64Rel32Func { .. }
        | NativeReloc::X64GotRel32Ext { .. }
        | NativeReloc::X64Rel32Rodata { .. }
        | NativeReloc::X64Rel32Data { .. }
        | NativeReloc::X64Rel32JumpTable { .. }
        | NativeReloc::X64TlsLocalExec { .. }
        | NativeReloc::X64TlsDescGot { .. }
        | NativeReloc::X64TlvDesc { .. } => {
            return Err(format!("unsupported x86_64 NativeReloc {r:?} in ARM64 linker"));
        }
    }
    Ok(())
}

/// W136-08 (`gpucc` D4): ARM64 native text relocation slab kinds (1-for-1 with `cg_native_reloc_slab` in
/// `shaders/cg_link.metal`).
pub(crate) const NATIVE_RELOC_B26: u32 = 0;
pub(crate) const NATIVE_RELOC_ADRP_LDR64: u32 = 1;
pub(crate) const NATIVE_RELOC_ADRP_ADD: u32 = 2;
pub(crate) const NATIVE_RELOC_TLS_LE: u32 = 3;
pub(crate) const NATIVE_RELOC_TLS_DESC: u32 = 4;

/// 16-byte (`uint4` coalesced) ARM64 native text relocation record shared between `cg_native_reloc_slab` (MSL)
/// and `apply_native_text_reloc_slab_cpu` (parallel CPU twin).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct NativeRelocSlabRec {
    /// Absolute word index in `__TEXT.__text`.
    pub word_idx: u32,
    /// Relocation kind (`NATIVE_RELOC_*`) in bits `0..8`.
    pub kind_flags: u32,
    /// Low 32 bits of target virtual address (or Local-Exec TLS `tp` offset for `NATIVE_RELOC_TLS_LE`).
    pub target_lo: u32,
    /// High 32 bits of target virtual address.
    pub target_hi: u32,
}

const _: () = assert!(
    std::mem::size_of::<NativeRelocSlabRec>() == 16 && std::mem::align_of::<NativeRelocSlabRec>() == 16
);

impl NativeRelocSlabRec {
    #[inline]
    pub(crate) const fn new(word_idx: u32, kind: u32, target: u64) -> Self {
        Self {
            word_idx,
            kind_flags: kind,
            target_lo: target as u32,
            target_hi: (target >> 32) as u32,
        }
    }

    #[inline]
    pub(crate) const fn target(self) -> u64 {
        (self.target_lo as u64) | ((self.target_hi as u64) << 32)
    }
}

/// Applies one flat [`NativeRelocSlabRec`] to `out_text` at `text_vm` (100% bit-exact with `cg_native_reloc_slab`).
#[inline]
fn apply_one_slab_reloc(r: NativeRelocSlabRec, text_vm: u64, out_text: &mut [u32]) -> Result<(), String> {
    let w = r.word_idx as usize;
    let nwords = out_text.len();
    let target = r.target();
    let pc = text_vm + 4 * w as u64;
    match r.kind_flags & 0xFF {
        NATIVE_RELOC_B26 => {
            if w >= nwords {
                return Err(format!("NativeRelocSlab B26 word {w} OOB (len {nwords})"));
            }
            out_text[w] = patch_b26(out_text[w], target, pc)?;
        }
        NATIVE_RELOC_ADRP_LDR64 => {
            if w + 1 >= nwords {
                return Err(format!("NativeRelocSlab ADRP_LDR64 word {w} OOB (len {nwords})"));
            }
            out_text[w] = patch_adrp(out_text[w], target, pc)?;
            out_text[w + 1] = patch_pageoff3(out_text[w + 1], target)?;
        }
        NATIVE_RELOC_ADRP_ADD => {
            if w + 1 >= nwords {
                return Err(format!("NativeRelocSlab ADRP_ADD word {w} OOB (len {nwords})"));
            }
            out_text[w] = patch_adrp(out_text[w], target, pc)?;
            out_text[w + 1] = patch_pageoff0(out_text[w + 1], target);
        }
        NATIVE_RELOC_TLS_LE => {
            if w + 3 >= nwords {
                return Err(format!("NativeRelocSlab TLS_LE word {w} OOB (len {nwords})"));
            }
            let tp = r.target_lo;
            out_text[w] = 0xD53B_D040;
            if tp < (1 << 24) {
                let hi = (tp >> 12) & 0xFFF;
                let lo = tp & 0xFFF;
                out_text[w + 1] = if hi != 0 { 0x9140_0000 | (hi << 10) } else { ARM64_NOP };
                out_text[w + 2] = if lo != 0 { 0x9100_0000 | (lo << 10) } else { ARM64_NOP };
                out_text[w + 3] = ARM64_NOP;
            } else {
                out_text[w + 1] = 0xD280_0010 | ((tp & 0xFFFF) << 5);
                out_text[w + 2] = 0xF2A0_0010 | (((tp >> 16) & 0xFFFF) << 5);
                out_text[w + 3] = 0x8B10_0000;
            }
        }
        NATIVE_RELOC_TLS_DESC => {
            if w + 2 >= nwords {
                return Err(format!("NativeRelocSlab TLS_DESC word {w} OOB (len {nwords})"));
            }
            out_text[w] = patch_adrp(out_text[w], target, pc)?;
            out_text[w + 1] = patch_pageoff3(out_text[w + 1], target)?;
            out_text[w + 2] = patch_pageoff0(out_text[w + 2], target);
        }
        other => return Err(format!("NativeRelocSlab unknown kind {other}")),
    }
    Ok(())
}

/// Parallel CPU twin for `cg_native_reloc_slab`: patches every disjoint ARM64 [`NativeRelocSlabRec`] in `out_text`.
pub(crate) fn apply_native_text_reloc_slab_cpu(
    pool: &concorde_cpu::Pool,
    recs: &[NativeRelocSlabRec],
    text_vm: u64,
    out_text: &mut [u32],
) -> Result<(), String> {
    if recs.is_empty() {
        return Ok(());
    }
    if recs.len() < 2048 {
        for &r in recs {
            apply_one_slab_reloc(r, text_vm, out_text)?;
        }
        return Ok(());
    }
    let out_addr = out_text.as_mut_ptr() as usize;
    let out_len = out_text.len();
    let first_err: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
    par_chunks(pool, recs.len(), 1024, &|lo, hi| {
        for &r in &recs[lo..hi] {
            // SAFETY: every relocation record in a valid `NativeFn` slab writes a disjoint word range
            // inside `out_text[0..out_len]`.
            let slice = unsafe { std::slice::from_raw_parts_mut(out_addr as *mut u32, out_len) };
            if let Err(err) = apply_one_slab_reloc(r, text_vm, slice) {
                let mut g = first_err.lock().unwrap_or_else(|e| e.into_inner());
                if g.is_none() {
                    *g = Some(err);
                }
                return;
            }
        }
    });
    if let Some(err) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
        return Err(err);
    }
    Ok(())
}

/// Lowers one ARM64 [`NativeReloc`] into a self-contained 16-byte [`NativeRelocSlabRec`] (resolving function offsets,
/// veneers, stubs, GOT slots, rodata/data/TLS addresses once into the flat slab).
#[allow(clippy::too_many_arguments)]
pub(crate) fn lower_native_reloc_to_slab(
    r: NativeReloc,
    base_word_in_text: u32,
    word_shift: u32,
    first_word_opcode: u32,
    island: u32,
    fn_word_off: &[u32],
    veneer_map: &FxMap<(u32, u32), u32>,
    ext_stub_map: &FxMap<(u32, u32), u32>,
    l: &[u64; N_LAYOUT],
    extra_rodata: Option<(u32, u64)>,
    tls_mode: NativeTlsMode<'_>,
) -> Result<NativeRelocSlabRec, String> {
    let text_vm = l[LF_TEXT_VM as usize];
    let rodata_vm = l[LF_RODATA_VM as usize];
    let got_vm = l[LF_GOT_VM as usize];
    let data_vm = l[LF_DATA_VM as usize];
    let tvars_vm = data_vm + l[LF_TVARS_REL as usize];
    let abs_word = |w: u32| base_word_in_text + (w - word_shift);

    match r {
        NativeReloc::CallFunc { word, func, is_tail: _ } => {
            let callee_w = fn_word_off
                .get(func as usize)
                .copied()
                .filter(|&o| o != u32::MAX)
                .ok_or_else(|| format!("NativeReloc::CallFunc references dead/unknown func {func}"))?;
            let target = if let Some(&vw) = veneer_map.get(&(island, func)) {
                text_vm + 4 * vw as u64
            } else {
                text_vm + 4 * callee_w as u64
            };
            Ok(NativeRelocSlabRec::new(abs_word(word), NATIVE_RELOC_B26, target))
        }
        NativeReloc::CallExt { word, import, is_tail: _ } => {
            if is_a64_branch26(first_word_opcode) {
                let stub_w = ext_stub_map
                    .get(&(island, import))
                    .or_else(|| ext_stub_map.get(&(u32::MAX, import)))
                    .copied()
                    .ok_or_else(|| format!("NativeReloc::CallExt missing __stubs entry for import {import}"))?;
                Ok(NativeRelocSlabRec::new(abs_word(word), NATIVE_RELOC_B26, text_vm + 4 * stub_w as u64))
            } else {
                Ok(NativeRelocSlabRec::new(abs_word(word), NATIVE_RELOC_ADRP_LDR64, got_vm + 8 * import as u64))
            }
        }
        NativeReloc::ExtDataGot { word, import } => {
            Ok(NativeRelocSlabRec::new(abs_word(word), NATIVE_RELOC_ADRP_LDR64, got_vm + 8 * import as u64))
        }
        NativeReloc::FuncAddr { word, func } => {
            let callee_w = fn_word_off
                .get(func as usize)
                .copied()
                .filter(|&o| o != u32::MAX)
                .ok_or_else(|| format!("NativeReloc::FuncAddr references dead/unknown func {func}"))?;
            Ok(NativeRelocSlabRec::new(abs_word(word), NATIVE_RELOC_ADRP_ADD, text_vm + 4 * callee_w as u64))
        }
        NativeReloc::RodataAddr { word, off } | NativeReloc::JumpTable { word, jmptab: off } => {
            let target = match extra_rodata {
                Some((base_len, extra_vm)) if off >= base_len => extra_vm + (off - base_len) as u64,
                _ => rodata_vm + off as u64,
            };
            Ok(NativeRelocSlabRec::new(abs_word(word), NATIVE_RELOC_ADRP_ADD, target))
        }
        NativeReloc::DataAddr { word, off } => {
            Ok(NativeRelocSlabRec::new(abs_word(word), NATIVE_RELOC_ADRP_ADD, data_vm + off as u64))
        }
        NativeReloc::TlsAddr { word, tlv } | NativeReloc::Arm64TlsLocalExec { word, tlv } => match tls_mode {
            NativeTlsMode::DarwinTlv => {
                if matches!(r, NativeReloc::Arm64TlsLocalExec { .. }) {
                    return Err("Arm64TlsLocalExec relocation cannot be linked into Darwin Mach-O".into());
                }
                Ok(NativeRelocSlabRec::new(abs_word(word), NATIVE_RELOC_ADRP_ADD, tvars_vm + 24 * tlv as u64))
            }
            NativeTlsMode::ElfLocalExec(tpoffs) => {
                let tp = *tpoffs
                    .get(tlv as usize)
                    .ok_or_else(|| format!("ARM64 ELF Local-Exec TLS index {tlv} OOB"))?;
                Ok(NativeRelocSlabRec::new(abs_word(word), NATIVE_RELOC_TLS_LE, tp as u64))
            }
            NativeTlsMode::ElfTlsDesc(_) => {
                Err("4-word Local-Exec/Darwin TLS NativeFn cannot be linked into ELF .so TLSDESC".into())
            }
        },
        NativeReloc::Arm64TlsDescGot { word, tlv } => {
            let NativeTlsMode::ElfTlsDesc(slot_of) = tls_mode else {
                return Err("Arm64TlsDescGot relocation requires ELF .so TLSDESC mode".into());
            };
            let slot = slot_of
                .get(tlv as usize)
                .copied()
                .flatten()
                .ok_or_else(|| format!("NativeReloc::Arm64TlsDescGot tlv {tlv} has no GOT descriptor"))?;
            Ok(NativeRelocSlabRec::new(abs_word(word), NATIVE_RELOC_TLS_DESC, got_vm + 8 * slot as u64))
        }
        _ => Err(format!("unsupported x86_64 NativeReloc {r:?} in ARM64 slab")),
    }
}

/// W136-08 (`gpucc` D4): 16-byte (`uint4` coalesced) compact-unwind entry input shared between
/// `cg_compact_unwind_slab` (MSL) and `emit_compact_unwind_slab_cpu` (parallel CPU twin).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CompactUnwindInput {
    /// Function start word offset in `__TEXT.__text`.
    pub word_off: u32,
    /// `frame_bytes` (for `NativeUnwind`) or precomputed compact-unwind word when `COMPACT_UNWIND_FLAG_PRECOMPUTED`.
    pub frame_bytes_or_enc: u32,
    /// `saved_gpr_mask` (bits `0..16`) | (`saved_fpr_mask` << 16).
    pub reg_masks: u32,
    /// Bit 0: `has_fp_lr`, bit 1: `frameless`, bit 2: `has_lsda`, bit 3: `precomputed_enc`.
    pub flags: u32,
}

const _: () = assert!(
    std::mem::size_of::<CompactUnwindInput>() == 16 && std::mem::align_of::<CompactUnwindInput>() == 16
);

const COMPACT_UNWIND_FLAG_HAS_FP_LR: u32 = 1 << 0;
const COMPACT_UNWIND_FLAG_FRAMELESS: u32 = 1 << 1;
const COMPACT_UNWIND_FLAG_HAS_LSDA: u32 = 1 << 2;
const COMPACT_UNWIND_FLAG_PRECOMPUTED: u32 = 1 << 3;

impl CompactUnwindInput {
    #[inline]
    pub(crate) const fn from_native(word_off: u32, u: NativeUnwind, has_lsda: bool) -> Self {
        let mut flags = 0u32;
        if u.has_fp_lr {
            flags |= COMPACT_UNWIND_FLAG_HAS_FP_LR;
        }
        if u.frameless {
            flags |= COMPACT_UNWIND_FLAG_FRAMELESS;
        }
        if has_lsda {
            flags |= COMPACT_UNWIND_FLAG_HAS_LSDA;
        }
        Self {
            word_off,
            frame_bytes_or_enc: u.frame_bytes,
            reg_masks: (u.saved_gpr_mask as u32) | ((u.saved_fpr_mask as u32) << 16),
            flags,
        }
    }

    #[inline]
    pub(crate) const fn from_precomputed(word_off: u32, enc: u32) -> Self {
        Self {
            word_off,
            frame_bytes_or_enc: enc,
            reg_masks: 0,
            flags: COMPACT_UNWIND_FLAG_PRECOMPUTED,
        }
    }

    /// Computes the exact Apple ARM64 compact-unwind encoding word (1-for-1 with `encode_arm64_compact_unwind` MSL).
    #[inline]
    pub(crate) const fn encode_cpu(self) -> u32 {
        if (self.flags & COMPACT_UNWIND_FLAG_PRECOMPUTED) != 0 {
            return self.frame_bytes_or_enc;
        }
        let has_fp_lr = (self.flags & COMPACT_UNWIND_FLAG_HAS_FP_LR) != 0;
        let frameless = (self.flags & COMPACT_UNWIND_FLAG_FRAMELESS) != 0;
        let has_lsda = (self.flags & COMPACT_UNWIND_FLAG_HAS_LSDA) != 0;
        let mut enc = if frameless && !has_fp_lr {
            let units = if (self.frame_bytes_or_enc >> 4) > 0xFFF {
                0xFFF
            } else {
                self.frame_bytes_or_enc >> 4
            };
            0x0200_0000 | (units << 12)
        } else {
            let mut e = 0x0400_0000u32;
            let gm = self.reg_masks & 0xFFFF;
            if (gm & 0x0003) != 0 { e |= 0x0001; }
            if (gm & 0x000C) != 0 { e |= 0x0002; }
            if (gm & 0x0030) != 0 { e |= 0x0004; }
            if (gm & 0x00C0) != 0 { e |= 0x0008; }
            if (gm & 0x0300) != 0 { e |= 0x0010; }
            let fm = self.reg_masks >> 16;
            if (fm & 0x0003) != 0 { e |= 0x0100; }
            if (fm & 0x000C) != 0 { e |= 0x0200; }
            if (fm & 0x0030) != 0 { e |= 0x0400; }
            if (fm & 0x00C0) != 0 { e |= 0x0800; }
            e
        };
        if has_lsda {
            enc |= 0x5000_0000;
        }
        enc
    }
}

/// Exact number of `u32` words occupied by all second-level regular compact-unwind pages for `n_ents` entries.
#[inline]
pub(crate) const fn compact_unwind_slab_words(n_ents: usize) -> usize {
    let n_pages = n_ents.div_ceil(PAGE_ENTRIES);
    n_pages * 2 + n_ents * 2
}

/// Deferred flat second-level compact-unwind page slab written directly into `__TEXT,__unwind_info` once `text_off`
/// is known, eliminating all `ents.len()` `R_ABS` fixup records and sequential page packing loops.
pub(crate) struct CompactUnwindPagesSlab {
    /// Byte offset from `L[LF_RO_OFF]` to the first second-level regular unwind page (always 4-byte aligned).
    pub pages_off_in_ro: u32,
    /// Flat 16-byte `CompactUnwindInput` slab (strictly ascending `word_off`).
    pub entries: Vec<CompactUnwindInput>,
}

/// Parallel CPU twin for `cg_compact_unwind_slab`: writes every 4 KiB (`511`-entry) second-level regular page header
/// and `(text_off + 4 * word_off, enc)` pair directly into `out_words` (100% bit-exact with MSL kernel).
pub(crate) fn emit_compact_unwind_slab_cpu(
    pool: &concorde_cpu::Pool,
    entries: &[CompactUnwindInput],
    text_off: u32,
    out_words: &mut [u32],
) {
    let n_ents = entries.len();
    if n_ents == 0 {
        return;
    }
    let need = compact_unwind_slab_words(n_ents);
    debug_assert!(out_words.len() >= need, "compact unwind slab too small: {} < {need}", out_words.len());
    let stride = 2 + 2 * PAGE_ENTRIES;
    let write_range = |lo: usize, hi: usize, dst_ptr: *mut u32| {
        for gid in lo..hi {
            let page = gid / PAGE_ENTRIES;
            let k = gid - page * PAGE_ENTRIES;
            let page_w0 = page * stride;
            let e = entries[gid];
            let enc = e.encode_cpu();
            // SAFETY: every `gid` writes disjoint words `[page_w0 + 2 + 2*k .. +2)` (and `k == 0` uniquely
            // writes `[page_w0 .. +2)`), all strictly within `0..need <= out_words.len()`.
            unsafe {
                if k == 0 {
                    let cnt = (n_ents - page * PAGE_ENTRIES).min(PAGE_ENTRIES) as u32;
                    *dst_ptr.add(page_w0) = UNWIND_SECOND_LEVEL_REGULAR;
                    *dst_ptr.add(page_w0 + 1) = 8 | (cnt << 16);
                }
                let dst = page_w0 + 2 + 2 * k;
                *dst_ptr.add(dst) = text_off + 4 * e.word_off;
                *dst_ptr.add(dst + 1) = enc;
            }
        }
    };
    if n_ents >= 1024 {
        let out_addr = out_words.as_mut_ptr() as usize;
        par_chunks(pool, n_ents, 1024, &|lo, hi| write_range(lo, hi, out_addr as *mut u32));
    } else {
        write_range(0, n_ents, out_words.as_mut_ptr());
    }
}

#[inline]
fn reloc_word_of(r: NativeReloc) -> Option<u32> {
    match r {
        NativeReloc::CallFunc { word, .. }
        | NativeReloc::CallExt { word, .. }
        | NativeReloc::ExtDataGot { word, .. }
        | NativeReloc::FuncAddr { word, .. }
        | NativeReloc::RodataAddr { word, .. }
        | NativeReloc::JumpTable { word, .. }
        | NativeReloc::DataAddr { word, .. }
        | NativeReloc::TlsAddr { word, .. }
        | NativeReloc::Arm64TlsLocalExec { word, .. }
        | NativeReloc::Arm64TlsDescGot { word, .. } => Some(word),
        _ => None,
    }
}

/// Optional Metal GPU slab dispatchers passed from `compile::Backend` into `compile_native_macho_with_gpu_slabs`.
pub(crate) struct NativeGpuSlabs<'a> {
    pub(crate) reloc: &'a dyn Fn(&mut [u32], &[NativeRelocSlabRec], u64) -> Result<(), String>,
    pub(crate) unwind: &'a dyn Fn(&[CompactUnwindInput], u32, &mut [u32]) -> Result<(), String>,
}

fn gpu_slabs_forced() -> bool {
    static FORCE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FORCE.get_or_init(|| std::env::var("CONCORDE_GPU_SLABS").is_ok_and(|v| v != "0" && !v.is_empty()))
}

fn copy_and_rewrite_split_b26(
    nf: &NativeFn,
    st: SplitColdTail,
    hot_w0: u32,
    dst_hot: &mut [u32],
    dst_cold: &mut [u32],
) -> Result<(), String> {
    let marker = st.marker as usize;
    let cold_start = marker + 1;
    let cold_len = st.cold_word_len as usize;
    let total_w = nf.words.len() as i64;
    dst_hot[..marker].copy_from_slice(&nf.words[..marker]);
    dst_cold[..cold_len].copy_from_slice(&nf.words[cold_start..cold_start + cold_len]);

    // Rewrite internal cross-boundary `b` (`B26`, `imm != 0`) branches between hot prefix and split cold tail!
    let delta = (st.cold_word_off as i64 - hot_w0 as i64) - (cold_start as i64);
    for (wi, slot) in dst_hot[..marker].iter_mut().enumerate() {
        let w = *slot;
        if (w & 0xFC00_0000) == 0x1400_0000 {
            let imm = ((w << 6) as i32 >> 6) as i64;
            let tgt = wi as i64 + imm;
            if imm != 0 && tgt >= cold_start as i64 && tgt < total_w {
                let new_imm = imm + delta;
                if !(-(1 << 25)..(1 << 25)).contains(&new_imm) {
                    return Err(format!("split hot->cold B26 out of range: {new_imm}"));
                }
                *slot = 0x1400_0000 | ((new_imm as u32) & 0x03FF_FFFF);
            }
        }
    }
    for (ci, slot) in dst_cold[..cold_len].iter_mut().enumerate() {
        let w = *slot;
        if (w & 0xFC00_0000) == 0x1400_0000 {
            let imm = ((w << 6) as i32 >> 6) as i64;
            let orig_wi = (cold_start + ci) as i64;
            let tgt = orig_wi + imm;
            if imm != 0 && tgt >= 0 && tgt < marker as i64 {
                let new_imm = imm - delta;
                if !(-(1 << 25)..(1 << 25)).contains(&new_imm) {
                    return Err(format!("split cold->hot B26 out of range: {new_imm}"));
                }
                *slot = 0x1400_0000 | ((new_imm as u32) & 0x03FF_FFFF);
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn patch_split_native_words_tls(
    nf: &NativeFn,
    st: SplitColdTail,
    hot_w0: u32,
    hot_vaddr: u64,
    hot_island: u32,
    cold_vaddr: u64,
    fn_word_off: &[u32],
    veneer_map: &FxMap<(u32, u32), u32>,
    ext_stub_map: &FxMap<(u32, u32), u32>,
    l: &[u64; N_LAYOUT],
    extra_rodata: Option<(u32, u64)>,
    tls_mode: NativeTlsMode<'_>,
    dst_hot: &mut [u32],
    dst_cold: &mut [u32],
) -> Result<(), String> {
    copy_and_rewrite_split_b26(nf, st, hot_w0, dst_hot, dst_cold)?;
    let marker = st.marker as usize;
    let cold_start = marker + 1;
    let cold_len = st.cold_word_len as usize;

    for &r in &nf.relocs {
        let Some(word) = reloc_word_of(r) else {
            return Err(format!("unsupported x86_64 NativeReloc {r:?} in split ARM64 fn"));
        };
        if (word as usize) < marker {
            apply_one_native_reloc(
                r,
                0,
                hot_vaddr,
                hot_island,
                fn_word_off,
                veneer_map,
                ext_stub_map,
                l,
                extra_rodata,
                tls_mode,
                &mut dst_hot[..marker],
            )?;
        } else if (word as usize) >= cold_start {
            apply_one_native_reloc(
                r,
                cold_start as u32,
                cold_vaddr,
                st.cold_island,
                fn_word_off,
                veneer_map,
                ext_stub_map,
                l,
                extra_rodata,
                tls_mode,
                &mut dst_cold[..cold_len],
            )?;
        } else {
            return Err(format!("NativeReloc at split marker word {word}"));
        }
    }
    Ok(())
}

/// Copies `nf.words` into `out` and applies every [`NativeReloc`] against exact live virtual addresses with `tls_mode`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn patch_native_words_tls(
    nf: &NativeFn,
    fn_vaddr: u64,
    island: u32,
    fn_word_off: &[u32],
    veneer_map: &FxMap<(u32, u32), u32>,
    ext_stub_map: &FxMap<(u32, u32), u32>,
    l: &[u64; N_LAYOUT],
    extra_rodata: Option<(u32, u64)>,
    tls_mode: NativeTlsMode<'_>,
    out: &mut [u32],
) -> Result<(), String> {
    let nw = nf.words.len();
    if out.len() < nw {
        return Err(format!("NativeFn buffer too small: need {nw} words, got {}", out.len()));
    }
    out[..nw].copy_from_slice(&nf.words);
    for &r in &nf.relocs {
        apply_one_native_reloc(
            r,
            0,
            fn_vaddr,
            island,
            fn_word_off,
            veneer_map,
            ext_stub_map,
            l,
            extra_rodata,
            tls_mode,
            &mut out[..nw],
        )?;
    }
    Ok(())
}

/// Emits all placed native functions, stencil-fallback functions, and far-call veneers in parallel into `out_text`
/// (starting at word `0` of `__TEXT.__text`, Darwin TLS).
pub(crate) fn emit_native_words(
    be: &CpuBackend,
    m: &ModuleBuf,
    fs: Option<&Funcs>,
    layout: &NativeLayout,
    l: &[u64; N_LAYOUT],
    extra_rodata: Option<(u32, u64)>,
    out_text: &mut [u32],
) -> Result<(), String> {
    emit_native_words_tls_with_gpu(be, m, fs, layout, l, extra_rodata, NativeTlsMode::DarwinTlv, None, out_text)
}

/// Emits all placed native functions, stencil-fallback functions, and far-call veneers in parallel into `out_text`
/// with explicit `tls_mode` (`DarwinTlv`, `ElfLocalExec`, or `ElfTlsDesc`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_native_words_tls(
    be: &CpuBackend,
    m: &ModuleBuf,
    fs: Option<&Funcs>,
    layout: &NativeLayout,
    l: &[u64; N_LAYOUT],
    extra_rodata: Option<(u32, u64)>,
    tls_mode: NativeTlsMode<'_>,
    out_text: &mut [u32],
) -> Result<(), String> {
    emit_native_words_tls_with_gpu(be, m, fs, layout, l, extra_rodata, tls_mode, None, out_text)
}

#[allow(clippy::too_many_arguments)]
fn emit_native_words_tls_with_gpu(
    be: &CpuBackend,
    m: &ModuleBuf,
    fs: Option<&Funcs>,
    layout: &NativeLayout,
    l: &[u64; N_LAYOUT],
    extra_rodata: Option<(u32, u64)>,
    tls_mode: NativeTlsMode<'_>,
    gpu_reloc: Option<&dyn Fn(&mut [u32], &[NativeRelocSlabRec], u64) -> Result<(), String>>,
    out_text: &mut [u32],
) -> Result<(), String> {
    let text_vm = l[LF_TEXT_VM as usize];
    let ops = m.ops();
    let block_first = &m.block_first_op.as_slice()[..m.n_blocks];
    let func_first = &m.func_first_op.as_slice()[..m.n_funcs];
    let native_fns = &m.native_fns;
    let raw_a64 = &m.raw_a64;
    let n_ops = m.n_ops;
    let tab = &be.tables;
    let out_base = out_text.as_mut_ptr() as usize;
    let first_err: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
    let total_native_relocs: usize = if gpu_reloc.is_some() {
        layout
            .order
            .iter()
            .filter_map(|&fid| native_fns.get(fid as usize).and_then(|o| o.as_ref()))
            .map(|nf| nf.relocs.len())
            .sum()
    } else {
        0
    };
    let use_slab_reloc = gpu_reloc.is_some()
        && (total_native_relocs >= 8192 || (gpu_slabs_forced() && total_native_relocs > 0));
    let slab_chunks: std::sync::Mutex<Vec<Vec<NativeRelocSlabRec>>> = std::sync::Mutex::new(Vec::new());

    par_chunks(be.pool, layout.order.len(), 64, &|lo, hi| {
        let mut local_offs = Vec::new();
        let mut local_relocs = Vec::new();
        for &fid in &layout.order[lo..hi] {
            let i = fid as usize;
            let w0 = layout.fn_word_off[i] as usize;
            let nw = layout.fn_word_len[i] as usize;
            if nw == 0 {
                continue;
            }
            let fn_vaddr = text_vm + 4 * w0 as u64;
            // SAFETY: every function in `layout.order` owns a disjoint slice `[w0..w0 + nw)` of `out_text`.
            let dst = unsafe { std::slice::from_raw_parts_mut((out_base as *mut u32).add(w0), nw) };
            if let Some(Some(nf)) = native_fns.get(i) {
                let st_idx = layout.fn_split_tail.get(i).copied().unwrap_or(u32::MAX);
                let res = if use_slab_reloc {
                    if st_idx != u32::MAX {
                        let st = layout.split_tails[st_idx as usize];
                        let cw0 = st.cold_word_off as usize;
                        let cnw = st.cold_word_len as usize;
                        // SAFETY: each split cold tail owns a disjoint slice `[cw0..cw0 + cnw)` in `__text_cold`.
                        let dst_cold = unsafe { std::slice::from_raw_parts_mut((out_base as *mut u32).add(cw0), cnw) };
                        copy_and_rewrite_split_b26(nf, st, w0 as u32, dst, dst_cold).and_then(|()| {
                            let marker = st.marker as usize;
                            let cold_start = marker + 1;
                            for &r in &nf.relocs {
                                let Some(word) = reloc_word_of(r) else {
                                    return Err(format!("unsupported x86_64 NativeReloc {r:?} in split ARM64 fn"));
                                };
                                let rec = if (word as usize) < marker {
                                    lower_native_reloc_to_slab(
                                        r, w0 as u32, 0, dst[word as usize], layout.fn_island[i],
                                        &layout.fn_word_off, &layout.veneer_map, &layout.ext_stub_map,
                                        l, extra_rodata, tls_mode,
                                    )?
                                } else if (word as usize) >= cold_start {
                                    lower_native_reloc_to_slab(
                                        r, st.cold_word_off, cold_start as u32, dst_cold[word as usize - cold_start],
                                        st.cold_island, &layout.fn_word_off, &layout.veneer_map,
                                        &layout.ext_stub_map, l, extra_rodata, tls_mode,
                                    )?
                                } else {
                                    return Err(format!("NativeReloc at split marker word {word}"));
                                };
                                local_relocs.push(rec);
                            }
                            Ok(())
                        })
                    } else {
                        dst[..nf.words.len()].copy_from_slice(&nf.words);
                        let mut ok = Ok(());
                        for &r in &nf.relocs {
                            let Some(word) = reloc_word_of(r) else {
                                ok = Err(format!("unsupported x86_64 NativeReloc {r:?} in ARM64 slab"));
                                break;
                            };
                            match lower_native_reloc_to_slab(
                                r, w0 as u32, 0, dst[word as usize], layout.fn_island[i],
                                &layout.fn_word_off, &layout.veneer_map, &layout.ext_stub_map,
                                l, extra_rodata, tls_mode,
                            ) {
                                Ok(rec) => local_relocs.push(rec),
                                Err(e) => {
                                    ok = Err(e);
                                    break;
                                }
                            }
                        }
                        ok
                    }
                } else if st_idx != u32::MAX {
                    let st = layout.split_tails[st_idx as usize];
                    let cw0 = st.cold_word_off as usize;
                    let cnw = st.cold_word_len as usize;
                    let cold_vaddr = text_vm + 4 * cw0 as u64;
                    // SAFETY: each split cold tail owns a disjoint slice `[cw0..cw0 + cnw)` in `__TEXT,__text_cold`.
                    let dst_cold = unsafe { std::slice::from_raw_parts_mut((out_base as *mut u32).add(cw0), cnw) };
                    patch_split_native_words_tls(
                        nf,
                        st,
                        w0 as u32,
                        fn_vaddr,
                        layout.fn_island[i],
                        cold_vaddr,
                        &layout.fn_word_off,
                        &layout.veneer_map,
                        &layout.ext_stub_map,
                        l,
                        extra_rodata,
                        tls_mode,
                        dst,
                        dst_cold,
                    )
                } else {
                    patch_native_words_tls(
                        nf,
                        fn_vaddr,
                        layout.fn_island[i],
                        &layout.fn_word_off,
                        &layout.veneer_map,
                        &layout.ext_stub_map,
                        l,
                        extra_rodata,
                        tls_mode,
                        dst,
                    )
                };
                if let Err(e) = res {
                    let mut g = first_err.lock().unwrap_or_else(|e| e.into_inner());
                    if g.is_none() {
                        *g = Some(format!("func {fid}: {e}"));
                    }
                    return;
                }
            } else if let Some((s, e)) = stencil_op_range(func_first, ops, n_ops, fs, i) {
                local_offs.clear();
                local_offs.reserve(e - s);
                let mut cur = w0 as u32;
                for idx in s..e {
                    local_offs.push(cur);
                    let far = layout.stencil_far_calls
                        || (!layout.stencil_far_bits.is_empty() && is_bit(&layout.stencil_far_bits, idx));
                    cur = cur.wrapping_add(
                        measure_op_at(ops, tab, &layout.stencil_bh, block_first, idx, s, e, far).1,
                    );
                }
                let lctx = EmitCtx {
                    t: tab,
                    op_off: &[],
                    block_first,
                    func_first,
                    layout: l,
                    func_off: Some(&layout.fn_word_off),
                    local: Some((s, &local_offs)),
                    raw_a64,
                    extra_rodata,
                };
                for idx in s..e {
                    let far = layout.stencil_far_calls
                        || (!layout.stencil_far_bits.is_empty() && is_bit(&layout.stencil_far_bits, idx));
                    let (id, w, skip, skip_st, mov_d, ft) =
                        measure_op_at(ops, tab, &layout.stencil_bh, block_first, idx, s, e, far);
                    if ft || w == 0 {
                        continue;
                    }
                    let op_i = with_far_call(with_short_branch(ops[idx], idx, s, e, block_first), far);
                    let can_prev = skip == 0 && idx > s && !is_bit(&layout.stencil_bh, idx);
                    let mov_b = if can_prev { tab.forward_b_mov(&ops[idx - 1], &op_i, id) } else { 0 };
                    let fwd_x9 = can_prev && mov_b == 0 && tab.can_forward_x9(&ops[idx - 1], &op_i, id);
                    let op_w = (local_offs[idx - s] as usize) - w0;
                    let pc = fn_vaddr + 4 * op_w as u64;
                    let st = emit_op_id(&lctx, &op_i, id, skip, skip_st, mov_b, fwd_x9, mov_d, &mut dst[op_w..op_w + w as usize], pc);
                    if st.no_stencil || st.bad || st.bad_id {
                        let mut g = first_err.lock().unwrap_or_else(|e| e.into_inner());
                        if g.is_none() {
                            *g = Some(format!("stencil fallback func {fid} op {idx} ({op_i:?}) failed: {st:?}"));
                        }
                        return;
                    }
                }
            }
        }
        if use_slab_reloc && !local_relocs.is_empty() {
            slab_chunks.lock().unwrap_or_else(|e| e.into_inner()).push(local_relocs);
        }
    });
    if let Some(e) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
        return Err(e);
    }
    if use_slab_reloc {
        let chunks = slab_chunks.into_inner().unwrap_or_else(|e| e.into_inner());
        let total: usize = chunks.iter().map(Vec::len).sum();
        let mut flat = Vec::with_capacity(total);
        for c in chunks {
            flat.extend_from_slice(&c);
        }
        if !flat.is_empty() {
            let gpu_ok = gpu_reloc.is_some_and(|f| f(out_text, &flat, text_vm).is_ok());
            if !gpu_ok {
                apply_native_text_reloc_slab_cpu(be.pool, &flat, text_vm, out_text)?;
            }
        }
    }

    // Fill any 16-byte alignment gaps before `>= 12`-word `NativeFn`s with ARM64 `nop` (`0xD503_201F`).
    for &(w0, pad) in &layout.align_pads {
        let s = w0 as usize;
        for w in &mut out_text[s..s + pad as usize] {
            *w = ARM64_NOP;
        }
    }

    // Fill the page-alignment gap between `__TEXT,__stubs` and `__TEXT,__text_cold` with ARM64 `nop`s.
    let stubs_end = layout.stub_start_word + layout.stub_words;
    if layout.cold_words > 0 && layout.cold_start_word > stubs_end {
        out_text[stubs_end as usize..layout.cold_start_word as usize].fill(ARM64_NOP);
    }

    // Emit all 3-word external-call stubs (`__TEXT,__stubs` + optional far-island copies):
    //   adrp x16, GOT[import]@PAGE; ldr x16, [x16, GOT[import]@PAGEOFF]; br x16
    let got_vm = l[LF_GOT_VM as usize];
    for s in &layout.ext_stubs {
        let w0 = s.word_off as usize;
        let pc = text_vm + 4 * w0 as u64;
        let target = got_vm + 8 * s.import as u64;
        out_text[w0] = patch_adrp(0x9000_0010, target, pc)?;
        out_text[w0 + 1] = patch_pageoff3(0xF940_0210, target)?;
        out_text[w0 + 2] = 0xD61F_0200; // br x16
    }

    // Emit any synthesized 3-word far-call veneers: `adrp x16; add x16, x16, #lo; br x16`.
    for v in &layout.veneers {
        let w0 = v.word_off as usize;
        let pc = text_vm + 4 * w0 as u64;
        let callee_w = layout.fn_word_off[v.callee_fid as usize];
        let target = text_vm + 4 * callee_w as u64;
        out_text[w0] = patch_adrp(0x9000_0010, target, pc)?;
        out_text[w0 + 1] = patch_pageoff0(0x9100_0210, target);
        out_text[w0 + 2] = 0xD61F_0200; // br x16
    }
    Ok(())
}

fn push_uleb(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7F) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            return;
        }
        out.push(b | 0x80);
    }
}

#[inline]
fn fx_hash_bytes(bytes: &[u8]) -> u64 {
    let mut h = fx_mix(0x9E37_79B9_7F4A_7C15, bytes.len() as u64);
    let mut chunks = bytes.chunks_exact(8);
    for c in &mut chunks {
        h = fx_mix(h, u64::from_le_bytes(c.try_into().unwrap()));
    }
    if !chunks.remainder().is_empty() {
        let mut tail = [0u8; 8];
        tail[..chunks.remainder().len()].copy_from_slice(chunks.remainder());
        h = fx_mix(h, u64::from_le_bytes(tail));
    }
    h
}

/// Builds a complete, gap-free GCC LSDA (`__gcc_except_tab`) covering `[0 .. 4 * words_len)` for a [`NativeFn`]
/// whose `call_sites` is non-empty, reusing `cs_buf` scratch memory and skipping clone+sort when already sorted.
fn build_native_lsda_bytes_with_scratch(
    words_len: u32,
    call_sites: &[NativeCallSite],
    cs_buf: &mut Vec<u8>,
) -> Vec<u8> {
    let fn_bytes = (words_len as u64) * 4;
    let owned;
    let sorted: &[NativeCallSite] = if call_sites.is_sorted_by_key(|c| c.call_word) {
        call_sites
    } else {
        let mut v = call_sites.to_vec();
        v.sort_unstable_by_key(|c| c.call_word);
        owned = v;
        &owned
    };
    let any_catch = sorted.iter().any(|c| c.is_catch);

    // Partition [0 .. fn_bytes) cleanly with no gaps.
    cs_buf.clear();
    cs_buf.reserve(sorted.len() * 12 + 16);
    let mut cur = 0u64;
    let mut idx = 0usize;
    while idx < sorted.len() {
        let cs = sorted[idx];
        let start = (cs.call_word as u64) * 4;
        if start > cur {
            push_uleb(cs_buf, cur);
            push_uleb(cs_buf, start - cur);
            push_uleb(cs_buf, 0);
            cs_buf.push(0);
            cur = start;
        }
        // Merge consecutive call words sharing identical `(lpad_word, is_catch)`.
        let mut end = (start + 4).min(fn_bytes);
        while idx + 1 < sorted.len()
            && sorted[idx + 1].lpad_word == cs.lpad_word
            && sorted[idx + 1].is_catch == cs.is_catch
            && (sorted[idx + 1].call_word as u64) * 4 == end
        {
            idx += 1;
            end = (end + 4).min(fn_bytes);
        }
        if end > cur {
            push_uleb(cs_buf, cur);
            push_uleb(cs_buf, end - cur);
            push_uleb(cs_buf, (cs.lpad_word as u64) * 4);
            cs_buf.push(u8::from(cs.is_catch));
            cur = end;
        }
        idx += 1;
    }
    if cur < fn_bytes {
        push_uleb(cs_buf, cur);
        push_uleb(cs_buf, fn_bytes - cur);
        push_uleb(cs_buf, 0);
        cs_buf.push(0);
    }

    let mut out = Vec::with_capacity(cs_buf.len() + 8);
    out.extend_from_slice(&[0xFF, 0xFF, 0x01]);
    push_uleb(&mut out, cs_buf.len() as u64);
    out.extend_from_slice(cs_buf);
    if any_catch {
        out.extend_from_slice(&[0x01, 0x00]); // action record 1: catch-all (type index 1, next 0)
    }
    out
}

/// Builds a complete, gap-free GCC LSDA (`__gcc_except_tab`) covering `[0 .. 4 * words_len)` for a [`NativeFn`]
/// whose `call_sites` is non-empty. Every byte not covered by a landing pad gets an explicit `(lp=0, action=0)`
/// entry so `rust_eh_personality` continues unwinding across `_Unwind_Resume` instead of calling `abort()`.
pub(crate) fn build_native_lsda_bytes(words_len: u32, call_sites: &[NativeCallSite]) -> Vec<u8> {
    let mut cs_buf = Vec::with_capacity(call_sites.len() * 12 + 16);
    build_native_lsda_bytes_with_scratch(words_len, call_sites, &mut cs_buf)
}

/// Builds exact GCC LSDA bytes for a stencil-fallback function whose exact op word offsets are known.
pub(crate) fn build_stencil_lsda_bytes(
    be: &CpuBackend,
    m: &ModuleBuf,
    layout: &NativeLayout,
    s: usize,
    e: usize,
    fn_words: u32,
) -> Result<Option<Vec<u8>>, String> {
    build_stencil_lsda_bytes_slices(
        &be.tables,
        m.ops(),
        &m.block_first_op.as_slice()[..m.n_blocks],
        layout,
        s,
        e,
        fn_words,
    )
}

fn build_stencil_lsda_bytes_slices(
    tab: &crate::cpu::tables::Tables,
    ops: &[Op],
    blocks: &[u32],
    layout: &NativeLayout,
    s: usize,
    e: usize,
    fn_words: u32,
) -> Result<Option<Vec<u8>>, String> {

    let mut any_pad = false;
    for op in &ops[s..e] {
        if matches!(op.code, OP_CALL | OP_CALLIND | OP_CALLEXT) && (op.b & !LPAD_CATCH) != 0 {
            any_pad = true;
            break;
        }
    }
    if !any_pad {
        return Ok(None);
    }

    // Measure exact local word offsets within this stencil function.
    let mut local_w = Vec::with_capacity(e - s);
    let mut cur = 0u32;
    for idx in s..e {
        local_w.push(cur);
        let far = layout.stencil_far_calls
            || (!layout.stencil_far_bits.is_empty() && is_bit(&layout.stencil_far_bits, idx));
        cur += measure_op_at(ops, tab, &layout.stencil_bh, blocks, idx, s, e, far).1;
    }

    let mut sites: Vec<(u32, u32)> = Vec::new();
    for idx in s..e {
        let op = &ops[idx];
        if matches!(op.code, OP_CALL | OP_CALLIND | OP_CALLEXT) && sites.last().is_none_or(|x| x.1 != op.b) {
            sites.push((local_w[idx - s], op.b));
        }
    }
    let fn_bytes = (fn_words as u64) * 4;
    let any_catch = sites.iter().any(|x| (x.1 & LPAD_CATCH) != 0);
    let mut cs_buf = Vec::new();
    for (k, &(w_start, v)) in sites.iter().enumerate() {
        let b_start = (w_start as u64) * 4;
        let b_end = sites.get(k + 1).map_or(fn_bytes, |next| (next.0 as u64) * 4);
        let pad = v & !LPAD_CATCH;
        let lp_bytes = if pad != 0 {
            let bop = *blocks
                .get(pad as usize - 1)
                .ok_or_else(|| format!("stencil fallback landing pad block {pad} OOB"))? as usize;
            if bop < s || bop >= e {
                return Err(format!("stencil fallback landing pad block {pad} outside function"));
            }
            (local_w[bop - s] as u64) * 4
        } else {
            0
        };
        push_uleb(&mut cs_buf, b_start);
        push_uleb(&mut cs_buf, b_end.saturating_sub(b_start));
        push_uleb(&mut cs_buf, lp_bytes);
        cs_buf.push(u8::from(pad != 0 && (v & LPAD_CATCH) != 0));
    }
    let mut out = Vec::with_capacity(cs_buf.len() + 8);
    out.extend_from_slice(&[0xFF, 0xFF, 0x01]);
    push_uleb(&mut out, cs_buf.len() as u64);
    out.extend_from_slice(&cs_buf);
    if any_catch {
        out.extend_from_slice(&[0x01, 0x00]);
    }
    Ok(Some(out))
}

/// DWARF `.eh_frame` ARM64 CFI instructions for a [`NativeUnwind`] (for live `JitImage` unwinding).
pub(crate) fn aarch64_cfi_for_native(u: NativeUnwind) -> Vec<u8> {
    if u.frameless && !u.has_fp_lr {
        if u.frame_bytes == 0 {
            return Vec::new();
        }
        let mut cfi = vec![0x0E]; // DW_CFA_def_cfa_offset
        push_uleb(&mut cfi, u.frame_bytes as u64);
        return cfi;
    }
    let mut cfi = vec![
        0x0C, 29, 16, // DW_CFA_def_cfa x29, 16
        0x80 | 30, 1, // DW_CFA_offset x30, -8
        0x80 | 29, 2, // DW_CFA_offset x29, -16
    ];
    let mut off = 16u64;
    for pair in 0..5u16 {
        if ((u.saved_gpr_mask >> (2 * pair)) & 3) != 0 {
            let lo_reg = (19 + 2 * pair) as u8;
            let hi_reg = lo_reg + 1;
            // `stp x{hi}, x{lo}, [x29, #-off]`: `lo` at `CFA - (off + 8)`, `hi` at `CFA - (off + 16)`.
            cfi.push(0x80 | lo_reg);
            push_uleb(&mut cfi, (off + 8) / 8);
            cfi.push(0x80 | hi_reg);
            push_uleb(&mut cfi, (off + 16) / 8);
            off += 16;
        }
    }
    for pair in 0..4u8 {
        if ((u.saved_fpr_mask >> (2 * pair)) & 3) != 0 {
            let lo_reg = (72 + 2 * pair) as u64; // DWARF d8..d15 = 72..79
            let hi_reg = lo_reg + 1;
            cfi.push(0x05); // DW_CFA_offset_extended
            push_uleb(&mut cfi, lo_reg);
            push_uleb(&mut cfi, (off + 8) / 8);
            cfi.push(0x05);
            push_uleb(&mut cfi, hi_reg);
            push_uleb(&mut cfi, (off + 16) / 8);
            off += 16;
        }
    }
    cfi
}

/// FTLC #6: Whole-program `nounwind` unwind skip for standalone Mach-O executables (`compile_native_macho`).
///
/// Returns `true` when EVERY live placed function is a `NativeFn` with zero unwind `call_sites` (no landing
/// pads / catch pads), zero external dylibs / exports are present, AND zero imports reference libunwind /
/// C++ / Rust panic-unwinding entrypoints (`_Unwind_*`, `__cxa_throw`/`__cxa_rethrow`, `rust_begin_unwind`,
/// `rust_panic`, `begin_panic`). When `true`, omitting `__TEXT,__unwind_info` + `__TEXT,__gcc_except_tab` is
/// 100% sound and eliminates unwind planning + emission overhead!
fn can_skip_whole_program_unwind(m: &ModuleBuf, nlayout: &NativeLayout) -> bool {
    if !m.dylibs.is_empty() || !m.exports.is_empty() {
        return false;
    }
    if m.imports.iter().any(|s| {
        s.contains("_Unwind_")
            || s.contains("__cxa_throw")
            || s.contains("__cxa_rethrow")
            || s.contains("rust_begin_unwind")
            || s.contains("rust_panic")
            || s.contains("begin_panic")
    }) {
        return false;
    }
    let native_fns = &m.native_fns;
    nlayout.order.iter().all(|&fid| {
        let i = fid as usize;
        if nlayout.fn_word_len[i] == 0 {
            return true;
        }
        matches!(native_fns.get(i), Some(Some(nf)) if nf.call_sites.is_empty())
    })
}

/// Builds exact Apple `__unwind_info` + `__gcc_except_tab` in strictly ascending `layout.order` address order.
/// Uses direct word offsets in `R_ABS` records so `unwind::apply(..., |w| w, &l, out)` patches everything in one pass!
#[cfg(test)]
pub(crate) fn build_native_unwind(
    be: &CpuBackend,
    m: &ModuleBuf,
    fs: Option<&Funcs>,
    layout: &NativeLayout,
    base: u32,
    pers_at: u32,
) -> Result<UnwindPlan, String> {
    build_native_unwind_impl(be, m, fs, layout, base, pers_at, false).map(|(plan, _)| plan)
}

/// W136-08 (`gpucc` D4): Builds `__unwind_info` + `__gcc_except_tab` and returns a flat [`CompactUnwindPagesSlab`]
/// so `compile_native_macho` / `compile_native_macho_with_patch_map` emit all second-level compact-unwind pages
/// in parallel (GPU or CPU twin) directly into the final image, omitting all `ents.len()` `R_ABS` fixup records!
pub(crate) fn build_native_unwind_with_slab(
    be: &CpuBackend,
    m: &ModuleBuf,
    fs: Option<&Funcs>,
    layout: &NativeLayout,
    base: u32,
    pers_at: u32,
) -> Result<(UnwindPlan, Option<CompactUnwindPagesSlab>), String> {
    build_native_unwind_impl(be, m, fs, layout, base, pers_at, true)
}

fn build_native_unwind_impl(
    be: &CpuBackend,
    m: &ModuleBuf,
    fs: Option<&Funcs>,
    layout: &NativeLayout,
    base: u32,
    pers_at: u32,
    defer_pages_slab: bool,
) -> Result<(UnwindPlan, Option<CompactUnwindPagesSlab>), String> {
    let ops = m.ops();
    let ffo = &m.func_first_op.as_slice()[..m.n_funcs];
    let blocks = &m.block_first_op.as_slice()[..m.n_blocks];
    let native_fns = &m.native_fns;
    let n_ops = m.n_ops;
    let tab = &be.tables;
    let n_ord = layout.order.len();

    // Step 1: Compute `(CompactUnwindInput, enc, Option<lsda_bytes>)` per placed fn (parallel when `>= 1024`).
    type UnwindRow = Option<(CompactUnwindInput, u32, Option<Vec<u8>>)>;
    let mut rows: Vec<UnwindRow> = (0..n_ord).map(|_| None).collect();
    let rows_ptr = rows.as_mut_ptr() as usize;
    let first_err: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

    let compute_range = |lo: usize, hi: usize| {
        let mut cs_buf = Vec::with_capacity(64);
        for k in lo..hi {
            let i = layout.order[k] as usize;
            let w_off = layout.fn_word_off[i];
            let w_len = layout.fn_word_len[i];
            if w_len == 0 {
                continue;
            }
            let (inp, enc, lsda_opt) = if let Some(Some(nf)) = native_fns.get(i) {
                let st_idx = layout.fn_split_tail.get(i).copied().unwrap_or(u32::MAX);
                if st_idx != u32::MAX {
                    let st = layout.split_tails[st_idx as usize];
                    let marker = st.marker;
                    let cold_start = marker + 1;
                    let mut hot_cs: Vec<NativeCallSite> = Vec::new();
                    for &cs in &nf.call_sites {
                        if cs.call_word < marker {
                            let mapped_lpad = if cs.lpad_word >= cold_start {
                                st.cold_word_off - w_off + (cs.lpad_word - cold_start)
                            } else {
                                cs.lpad_word
                            };
                            hot_cs.push(NativeCallSite {
                                call_word: cs.call_word,
                                lpad_word: mapped_lpad,
                                is_catch: cs.is_catch,
                            });
                        }
                    }
                    let has_lsda = !hot_cs.is_empty();
                    let inp = CompactUnwindInput::from_native(w_off, nf.unwind, has_lsda);
                    let e = inp.encode_cpu();
                    let l = has_lsda.then(|| build_native_lsda_bytes_with_scratch(w_len, &hot_cs, &mut cs_buf));
                    (inp, e, l)
                } else {
                    let has_lsda = !nf.call_sites.is_empty();
                    let inp = CompactUnwindInput::from_native(w_off, nf.unwind, has_lsda);
                    let e = inp.encode_cpu();
                    let l = has_lsda.then(|| build_native_lsda_bytes_with_scratch(w_len, &nf.call_sites, &mut cs_buf));
                    (inp, e, l)
                }
            } else if let Some((s, e)) = stencil_op_range(ffo, ops, n_ops, fs, i) {
                let (ty, sub) = ops
                    .get(s)
                    .filter(|op| op.code == OP_PROLOGUE)
                    .map_or((TY_I64, 0u16), |op| (op.ty, op.flags & 7));
                let lsda = match build_stencil_lsda_bytes_slices(tab, ops, blocks, layout, s, e, w_len) {
                    Ok(v) => v,
                    Err(err) => {
                        let mut g = first_err.lock().unwrap_or_else(|e| e.into_inner());
                        if g.is_none() {
                            *g = Some(err);
                        }
                        return;
                    }
                };
                let has_lsda = lsda.is_some();
                let base_enc = match (ty, sub) {
                    (TY_I64, 4) if !has_lsda => ENC_FRAMELESS,
                    (TY_I64, 5) | (TY_PTR, 3) => ENC_FRAME | ENC_FRAME_X19_X20,
                    (TY_I64, 6 | 7) => ENC_FRAME | ENC_FRAME_X19_X20 | ENC_FRAME_X21_X22,
                    (TY_PTR, 4 | 5) => ENC_FRAME | ENC_FRAME_X19_X20 | ENC_FRAME_X21_X22 | ENC_FRAME_X23_X24,
                    (TY_PTR, 6 | 7) => {
                        ENC_FRAME | ENC_FRAME_X19_X20 | ENC_FRAME_X21_X22 | ENC_FRAME_X23_X24 | ENC_FRAME_X25_X26
                    }
                    _ => ENC_FRAME,
                };
                let enc = if has_lsda { base_enc | ENC_LSDA | ENC_PERSONALITY1 } else { base_enc };
                (CompactUnwindInput::from_precomputed(w_off, enc), enc, lsda)
            } else {
                continue;
            };
            // SAFETY: index `k` is uniquely owned by this worker.
            unsafe { *(rows_ptr as *mut UnwindRow).add(k) = Some((inp, enc, lsda_opt)) };
        }
    };

    if n_ord >= 1024 {
        par_chunks(be.pool, n_ord, 256, &compute_range);
    } else {
        compute_range(0, n_ord);
    }
    if let Some(err) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
        return Err(err);
    }

    // Append compact unwind + LSDA rows for split cold basic-block tails (already strictly sorted after `order`!).
    if !layout.split_tails.is_empty() {
        let mut cs_buf = Vec::with_capacity(64);
        let mut cold_cs: Vec<NativeCallSite> = Vec::new();
        rows.reserve(layout.split_tails.len());
        for st in &layout.split_tails {
            let Some(Some(nf)) = native_fns.get(st.fid as usize) else {
                continue;
            };
            let cold_start = st.marker + 1;
            cold_cs.clear();
            for &cs in &nf.call_sites {
                if cs.call_word >= cold_start && cs.lpad_word >= cold_start {
                    cold_cs.push(NativeCallSite {
                        call_word: cs.call_word - cold_start,
                        lpad_word: cs.lpad_word - cold_start,
                        is_catch: cs.is_catch,
                    });
                }
            }
            let has_lsda = !cold_cs.is_empty();
            let inp = CompactUnwindInput::from_native(st.cold_word_off, nf.unwind, has_lsda);
            let enc = inp.encode_cpu();
            let lsda_opt = has_lsda.then(|| build_native_lsda_bytes_with_scratch(st.cold_word_len, &cold_cs, &mut cs_buf));
            rows.push(Some((inp, enc, lsda_opt)));
        }
    }

    // Step 2: Pack compact unwind entries and deduplicate LSDA blobs via zero-Vec-key slice hashing.
    let mut ents: Vec<(u32, u32)> = Vec::with_capacity(n_ord / 2 + 16);
    let mut slab_ents: Vec<CompactUnwindInput> = if defer_pages_slab {
        Vec::with_capacity(n_ord / 2 + 16)
    } else {
        Vec::new()
    };
    let mut lsda_entries: Vec<(u32, u32)> = Vec::with_capacity(n_ord / 4 + 16);
    let mut lsda_blob: Vec<u8> = Vec::new();
    let mut lsda_first: FxMap<u64, (u32, u32)> = if m.compact_eh {
        FxMap::with_capacity_and_hasher(n_ord / 4 + 16, Default::default())
    } else {
        FxMap::default()
    };
    let mut lsda_extra: FxMap<u64, Vec<(u32, u32)>> = FxMap::default();

    let need_stub_sentinel = layout.stub_words > 0 || layout.cold_start_word > layout.hot_words;
    let mut stub_sentinel_emitted = false;
    for row in rows {
        let Some((inp, enc, lsda_opt)) = row else { continue };
        let w_off = inp.word_off;
        if need_stub_sentinel && !stub_sentinel_emitted && w_off >= layout.stub_start_word {
            stub_sentinel_emitted = true;
            if ents.last().is_some_and(|e| e.1 != ENC_FRAMELESS && e.0 < layout.stub_start_word) {
                ents.push((layout.stub_start_word, ENC_FRAMELESS));
                if defer_pages_slab {
                    slab_ents.push(CompactUnwindInput::from_precomputed(layout.stub_start_word, ENC_FRAMELESS));
                }
            }
        }
        if let Some(bytes) = lsda_opt {
            ents.push((w_off, enc));
            if defer_pages_slab {
                slab_ents.push(inp);
            }
            let rel = if m.compact_eh {
                let h = fx_hash_bytes(&bytes);
                let len = bytes.len() as u32;
                let mut found: Option<u32> = None;
                if let Some(&(p, l)) = lsda_first.get(&h) {
                    if l == len && &lsda_blob[p as usize..(p + l) as usize] == bytes.as_slice() {
                        found = Some(p);
                    } else if let Some(extras) = lsda_extra.get(&h) {
                        for &(ep, el) in extras {
                            if el == len && &lsda_blob[ep as usize..(ep + el) as usize] == bytes.as_slice() {
                                found = Some(ep);
                                break;
                            }
                        }
                    }
                }
                if let Some(existing) = found {
                    existing
                } else {
                    let pos = lsda_blob.len() as u32;
                    lsda_blob.extend_from_slice(&bytes);
                    if lsda_first.contains_key(&h) {
                        lsda_extra.entry(h).or_default().push((pos, len));
                    } else {
                        lsda_first.insert(h, (pos, len));
                    }
                    pos
                }
            } else {
                let pos = lsda_blob.len() as u32;
                lsda_blob.extend_from_slice(&bytes);
                pos
            };
            lsda_entries.push((w_off, rel));
        } else if ents.last().is_none_or(|e| e.1 != enc) {
            ents.push((w_off, enc));
            if defer_pages_slab {
                slab_ents.push(inp);
            }
        }
    }
    if need_stub_sentinel
        && !stub_sentinel_emitted
        && ents.last().is_some_and(|e| e.1 != ENC_FRAMELESS && e.0 < layout.stub_start_word)
    {
        ents.push((layout.stub_start_word, ENC_FRAMELESS));
        if defer_pages_slab {
            slab_ents.push(CompactUnwindInput::from_precomputed(layout.stub_start_word, ENC_FRAMELESS));
        }
    }

    let n_pages = ents.len().div_ceil(PAGE_ENTRIES);
    let pers_off = 28u32;
    let index_off = pers_off + 4;
    let lsda_index_off = index_off + 12 * (n_pages as u32 + 1);
    let pages_off = lsda_index_off + 8 * lsda_entries.len() as u32;
    let mut page_offs = Vec::with_capacity(n_pages);
    let mut info_len = pages_off;
    for p in 0..n_pages {
        page_offs.push(info_len);
        let cnt = (ents.len() - p * PAGE_ENTRIES).min(PAGE_ENTRIES) as u32;
        info_len += 8 + 8 * cnt;
    }

    let mut b = Vec::with_capacity(info_len as usize + lsda_blob.len());
    let mut patches = Vec::with_capacity(1 + lsda_entries.len());
    let rec_cap = if defer_pages_slab {
        n_pages + 1 + lsda_entries.len()
    } else {
        n_pages + 1 + lsda_entries.len() + ents.len()
    };
    let mut recs = Vec::with_capacity(rec_cap);
    let put = |b: &mut Vec<u8>, v: u32| b.extend_from_slice(&v.to_le_bytes());
    let abs = |recs: &mut Vec<[u32; 4]>, b: &mut Vec<u8>, word_off: u32| {
        recs.push([base + b.len() as u32, R_ABS, word_off, 0]);
        b.extend_from_slice(&[0; 4]);
    };

    for v in [1, pers_off, 0, pers_off, 1, index_off, n_pages as u32 + 1] {
        put(&mut b, v);
    }
    patches.push([b.len() as u32, 4, LF_DATA_OFF as u32, pers_at]);
    put(&mut b, 0);

    let mut lsda_before = 0u32;
    for p in 0..n_pages {
        let page = &ents[p * PAGE_ENTRIES..((p + 1) * PAGE_ENTRIES).min(ents.len())];
        abs(&mut recs, &mut b, page[0].0);
        put(&mut b, page_offs[p]);
        put(&mut b, lsda_index_off + 8 * lsda_before);
        lsda_before += page.iter().filter(|e| (e.1 & ENC_LSDA) != 0).count() as u32;
    }
    abs(&mut recs, &mut b, layout.total_words);
    put(&mut b, 0);
    put(&mut b, lsda_index_off + 8 * lsda_before);

    for &(w_off, rel) in &lsda_entries {
        abs(&mut recs, &mut b, w_off);
        patches.push([b.len() as u32, 4, LF_RO_OFF as u32, base + info_len + rel]);
        put(&mut b, 0);
    }
    let pages_slab = if defer_pages_slab {
        b.resize(info_len as usize, 0);
        debug_assert_eq!(slab_ents.len(), ents.len());
        Some(CompactUnwindPagesSlab { pages_off_in_ro: base + pages_off, entries: slab_ents })
    } else {
        for p in 0..n_pages {
            let page = &ents[p * PAGE_ENTRIES..((p + 1) * PAGE_ENTRIES).min(ents.len())];
            put(&mut b, UNWIND_SECOND_LEVEL_REGULAR);
            put(&mut b, 8 | ((page.len() as u32) << 16));
            for &(w_off, enc) in page {
                abs(&mut recs, &mut b, w_off);
                put(&mut b, enc);
            }
        }
        None
    };
    b.extend_from_slice(&lsda_blob);
    Ok((UnwindPlan { bytes: b, info_len, patches, recs, bad_pad: None }, pages_slab))
}

/// Complete Mach-O ARM64 compilation path for modules carrying `NativeFn`s and/or `func_order`.
pub(crate) fn compile_native_macho(
    be: &CpuBackend,
    m: &ModuleBuf,
    ident: &str,
    sink: Sink<'_>,
) -> Result<(Option<CpuImage>, CpuTimes), CompileError> {
    compile_native_macho_with_gpu_slabs(be, m, ident, sink, None)
}

/// Complete Mach-O ARM64 compilation path with optional Metal GPU slab dispatchers for native text relocations
/// (`cg_native_reloc_slab`) and Apple compact-unwind second-level pages (`cg_compact_unwind_slab`).
pub(crate) fn compile_native_macho_with_gpu_slabs(
    be: &CpuBackend,
    m: &ModuleBuf,
    ident: &str,
    sink: Sink<'_>,
    gpu_slabs: Option<NativeGpuSlabs<'_>>,
) -> Result<(Option<CpuImage>, CpuTimes), CompileError> {
    crate::macho::check_ids(m).map_err(CompileError::Other)?;
    let t_all = Instant::now();
    let mut tm = CpuTimes::default();
    let pool = be.pool;

    // 1. Reachability: reuse `m.strip_plan` when already synchronized with `m.native_fns` (e.g. TPDE `-O0`),
    //    else recompute over `NativeFn::relocs` + stencil `m.ops` (e.g. post-inlining `-O1..O3`).
    let t = Instant::now();
    let reuse_plan = be.strip
        && m.n_ops > 0
        && m.strip_plan.as_deref().is_some_and(|f| !m.has_native_fns() || f.native_live.len() == m.n_funcs);
    let owned_fs = (be.strip && m.n_ops > 0 && !reuse_plan).then(|| Funcs::reachable(m));
    let fs = owned_fs.as_ref().or_else(|| reuse_plan.then(|| m.strip_plan.as_deref()).flatten());
    tm.strip_ms = t.elapsed().as_secs_f64() * 1e3;

    // 2. Plan unified native + stencil + far-call veneer layout in `m.func_order` (splitting hot-fn cold tails into `__text_cold`!).
    let t = Instant::now();
    let nlayout = plan_native_layout_impl(be, m, be.strip, fs, true).map_err(CompileError::Other)?;
    tm.funcs = m.n_funcs;
    tm.kept_funcs = nlayout.order.len();
    tm.measure_scan_ms = t.elapsed().as_secs_f64() * 1e3;

    // 3. Overlap `build_native_unwind` with unwind-independent `prepare_native_pre_plan` (`plan_data`, `fixups`,
    //    `exports`, `sym_items`), then write every static Mach-O section directly into `out` (zero `~40 MiB` blob!).
    let t = Instant::now();
    let ubase = (m.rodata.len() as u32 + 15) & !15;
    #[derive(Clone, Copy)]
    struct ModRef<'a>(&'a ModuleBuf);
    // SAFETY: `prepare_native_pre_plan` only reads immutable CPU-side slices of `ModuleBuf` while no GPU batch runs.
    unsafe impl Send for ModRef<'_> {}
    unsafe impl Sync for ModRef<'_> {}
    let mr = ModRef(m);
    let (uplan_res, pre_plan) = std::thread::scope(|s| {
        let live_ids = &nlayout.live_ids;
        let fn_word_off = &nlayout.fn_word_off;
        let pre_h = s.spawn(move || {
            let mr = mr;
            crate::macho::prepare_native_pre_plan(mr.0, fs, live_ids, fn_word_off)
        });
        let uplan_res = match m.personality {
            Some((_, pers_at)) if !can_skip_whole_program_unwind(m, &nlayout) => {
                build_native_unwind_with_slab(be, m, fs, &nlayout, ubase, pers_at).map(Some)
            }
            _ => Ok(None),
        };
        let pre = pre_h.join().expect("prepare_native_pre_plan panicked");
        (uplan_res, pre)
    });
    let (uplan, unwind_slab) = match uplan_res.map_err(CompileError::Other)? {
        Some((up, sl)) => (Some(up), sl),
        None => (None, None),
    };
    let img_plan = crate::macho::plan_image_for_native(m, ident, pre_plan, uplan, nlayout.code_sects());
    tm.image_ms = t.elapsed().as_secs_f64() * 1e3;

    let t = Instant::now();
    let l = img_plan.layout(nlayout.total_words as u64, nlayout.entry_off);
    let file_size = l[LF_FILE_SIZE as usize] as usize;
    let text_words = l[LF_TEXT_WORDS as usize] as usize;
    let text_w0 = (l[LF_TEXT_OFF as usize] >> 2) as usize;
    let mut out = vec![0u32; file_size.div_ceil(4)];
    let (data_relocs, unwind_recs) = {
        // SAFETY: `out` is a uniquely owned `Vec<u32>` of length `file_size.div_ceil(4) * 4 >= file_size` bytes.
        let out_bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, file_size) };
        img_plan.write_into_out(m, &l, out_bytes)
    };
    tm.layout_image_ms = t.elapsed().as_secs_f64() * 1e3;

    // 4. Emit all native + stencil + veneer words in parallel and apply `__DATA` relocs + unwind/sym/export offsets.
    let t = Instant::now();
    let gpu_reloc_fn = gpu_slabs.as_ref().map(|g| g.reloc);
    emit_native_words_tls_with_gpu(
        be,
        m,
        fs,
        &nlayout,
        &l,
        None,
        NativeTlsMode::DarwinTlv,
        gpu_reloc_fn,
        &mut out[text_w0..text_w0 + text_words],
    )
    .map_err(CompileError::Other)?;
    let func_first = &m.func_first_op.as_slice()[..m.n_funcs];
    reloc::apply(&data_relocs, &[], func_first, Some(&nlayout.reloc_func_off), &l, out.as_mut_ptr() as *mut u8);
    // W136-08: Emit second-level compact-unwind regular pages in parallel straight into `__TEXT,__unwind_info`.
    if let Some(slab) = unwind_slab.as_ref() {
        let pages_byte_off = (l[LF_RO_OFF as usize] + slab.pages_off_in_ro as u64) as usize;
        let pages_w0 = pages_byte_off >> 2;
        let pages_nw = compact_unwind_slab_words(slab.entries.len());
        debug_assert_eq!(pages_byte_off & 3, 0, "compact unwind pages offset must be 4-byte aligned");
        let text_off = l[LF_TEXT_OFF as usize] as u32;
        let dst_pages = &mut out[pages_w0..pages_w0 + pages_nw];
        let use_gpu_unwind = gpu_slabs.is_some()
            && (slab.entries.len() >= 4096 || (gpu_slabs_forced() && !slab.entries.is_empty()));
        let gpu_ok = use_gpu_unwind
            && gpu_slabs.as_ref().is_some_and(|g| (g.unwind)(&slab.entries, text_off, dst_pages).is_ok());
        if !gpu_ok {
            emit_compact_unwind_slab_cpu(pool, &slab.entries, text_off, dst_pages);
        }
    }
    // All remaining `R_ABS`, `R_SYM`, and `R_EXPORT` records directly carry final word offsets!
    crate::unwind::apply(&unwind_recs, |w| w, &l, out.as_mut_ptr() as *mut u8);
    tm.emit_ms = t.elapsed().as_secs_f64() * 1e3;

    // 5. Ad-hoc SHA-256 `CodeDirectory` (4 KiB pages in parallel).
    let t = Instant::now();
    let nslots = l[LF_NSLOTS as usize] as usize;
    let sig_off = l[LF_SIG_OFF as usize] as usize;
    let hash_base = sig_off + 20 + l[LF_HASH_OFF as usize] as usize;
    let sha_chunk = nslots.div_ceil(pool.threads() * 8).clamp(16, 128);
    let out_bytes = out.as_mut_ptr() as usize;
    par_chunks(pool, nslots, sha_chunk, &|lo, hi| {
        for g in lo..hi {
            let start = g * 4096;
            let end = (start + 4096).min(sig_off);
            // SAFETY: disjoint read `[start..end)` and write `[hash_base + 32*g .. +32)`.
            unsafe {
                let bytes = std::slice::from_raw_parts((out_bytes as *const u8).add(start), end - start);
                let h = sha256(bytes);
                std::ptr::copy_nonoverlapping(h.as_ptr(), (out_bytes as *mut u8).add(hash_base + 32 * g), 32);
            }
        }
    });
    tm.sha_ms = t.elapsed().as_secs_f64() * 1e3;

    tm.file_bytes = file_size;
    tm.text_bytes = text_words * 4;
    let img_out = CpuImage { words: out, len: file_size };
    let t = Instant::now();
    let img_out = match sink {
        Sink::Memory => Some(img_out),
        Sink::File(path) => {
            write_file(pool, path, img_out.bytes()).map_err(CompileError::Other)?;
            // Offload multi-megabyte output buffer `munmap` to a `Qos::Utility` reaper off the critical path.
            if file_size >= (4 << 20) {
                static OUT_REAPER: std::sync::OnceLock<std::sync::Mutex<std::sync::mpsc::Sender<Vec<u32>>>> =
                    std::sync::OnceLock::new();
                let tx = OUT_REAPER.get_or_init(|| {
                    let (tx, rx) = std::sync::mpsc::channel::<Vec<u32>>();
                    let _ = std::thread::Builder::new().name("concorde-native-reaper".into()).spawn(move || {
                        concorde_cpu::Qos::Utility.set_current();
                        for dead in rx {
                            drop(dead);
                        }
                    });
                    std::sync::Mutex::new(tx)
                });
                let _ = tx.lock().ok().and_then(|s| s.send(img_out.words).ok());
            }
            None
        }
    };
    tm.write_ms = t.elapsed().as_secs_f64() * 1e3;
    tm.total_ms = t_all.elapsed().as_secs_f64() * 1e3;
    Ok((img_out, tm))
}

/// Complete Mach-O ARM64 compilation path with a trailing executable code cave and [`crate::patch::PatchMap`] for
/// modules carrying `NativeFn`s (e.g. `CONCORDE_TPDE=1 --incremental`) and/or custom `func_order`.
pub(crate) fn compile_native_macho_with_patch_map(
    m: &ModuleBuf,
    path: &std::path::Path,
    cfg: crate::patch::IncrementalConfig,
) -> Result<(crate::patch::PatchMap, CpuTimes), String> {
    crate::macho::check_ids(m)?;
    let t_all = Instant::now();
    let be = CpuBackend::new().dead_strip(cfg.dead_strip);
    let pool = be.pool;
    let mut tm = CpuTimes::default();

    let t = Instant::now();
    let reuse_plan = cfg.dead_strip
        && m.n_ops > 0
        && m.strip_plan.as_deref().is_some_and(|f| !m.has_native_fns() || f.native_live.len() == m.n_funcs);
    let owned_fs = (cfg.dead_strip && m.n_ops > 0 && !reuse_plan).then(|| Funcs::reachable(m));
    let fs = owned_fs.as_ref().or_else(|| reuse_plan.then(|| m.strip_plan.as_deref()).flatten());
    tm.strip_ms = t.elapsed().as_secs_f64() * 1e3;

    // Keep all code in one contiguous `__TEXT.__text` section (`allow_cold_split = false`) so the reserved NOP code
    // cave appends cleanly at `nlayout.total_words` with zero section-split complexity.
    let t = Instant::now();
    let nlayout = plan_native_layout_impl(&be, m, cfg.dead_strip, fs, false)?;
    tm.funcs = m.n_funcs;
    tm.kept_funcs = nlayout.order.len();
    tm.measure_scan_ms = t.elapsed().as_secs_f64() * 1e3;

    let cave_words = cfg.code_cave_bytes.next_multiple_of(16) / 4;
    let ident = path.file_name().and_then(|s| s.to_str()).unwrap_or("concorde_out");
    let ident: String = ident.chars().take(40).collect();

    let t = Instant::now();
    let ubase = (m.rodata.len() as u32 + 15) & !15;
    #[derive(Clone, Copy)]
    struct ModRef<'a>(&'a ModuleBuf);
    // SAFETY: `prepare_native_pre_plan` and `PatchMap` table building only read CPU-side slices of `ModuleBuf`.
    unsafe impl Send for ModRef<'_> {}
    unsafe impl Sync for ModRef<'_> {}
    let mr = ModRef(m);
    let (uplan_res, pre_plan) = std::thread::scope(|s| {
        let live_ids = &nlayout.live_ids;
        let fn_word_off = &nlayout.fn_word_off;
        let pre_h = s.spawn(move || {
            let mr = mr;
            crate::macho::prepare_native_pre_plan(mr.0, fs, live_ids, fn_word_off)
        });
        let uplan_res = match m.personality {
            Some((_, pers_at)) if !can_skip_whole_program_unwind(m, &nlayout) => {
                build_native_unwind_with_slab(&be, m, fs, &nlayout, ubase, pers_at).map(Some)
            }
            _ => Ok(None),
        };
        let pre = pre_h.join().expect("prepare_native_pre_plan panicked");
        (uplan_res, pre)
    });
    let (uplan, unwind_slab) = match uplan_res? {
        Some((up, sl)) => (Some(up), sl),
        None => (None, None),
    };
    let img_plan = crate::macho::plan_image_for_native(m, &ident, pre_plan, uplan, None);
    tm.image_ms = t.elapsed().as_secs_f64() * 1e3;

    let t = Instant::now();
    let code_words = nlayout.total_words as usize;
    let total_with_cave = nlayout.total_words as u64 + cave_words as u64;
    let l = img_plan.layout(total_with_cave, nlayout.entry_off);
    let file_size = l[LF_FILE_SIZE as usize] as usize;
    let text_w0 = (l[LF_TEXT_OFF as usize] >> 2) as usize;
    let mut out = vec![0u32; file_size.div_ceil(4)];
    let (data_relocs, unwind_recs) = {
        // SAFETY: `out` is a uniquely owned `Vec<u32>` of length `file_size.div_ceil(4) * 4 >= file_size` bytes.
        let out_bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, file_size) };
        img_plan.write_into_out(m, &l, out_bytes)
    };
    tm.layout_image_ms = t.elapsed().as_secs_f64() * 1e3;

    let t = Instant::now();
    emit_native_words(&be, m, fs, &nlayout, &l, None, &mut out[text_w0..text_w0 + code_words])?;
    out[text_w0 + code_words..text_w0 + total_with_cave as usize].fill(ARM64_NOP);
    let func_first = &m.func_first_op.as_slice()[..m.n_funcs];
    reloc::apply(&data_relocs, &[], func_first, Some(&nlayout.reloc_func_off), &l, out.as_mut_ptr() as *mut u8);
    if let Some(slab) = unwind_slab.as_ref() {
        let pages_byte_off = (l[LF_RO_OFF as usize] + slab.pages_off_in_ro as u64) as usize;
        let pages_w0 = pages_byte_off >> 2;
        let pages_nw = compact_unwind_slab_words(slab.entries.len());
        debug_assert_eq!(pages_byte_off & 3, 0, "compact unwind pages offset must be 4-byte aligned");
        emit_compact_unwind_slab_cpu(
            pool,
            &slab.entries,
            l[LF_TEXT_OFF as usize] as u32,
            &mut out[pages_w0..pages_w0 + pages_nw],
        );
    }
    crate::unwind::apply(&unwind_recs, |w| w, &l, out.as_mut_ptr() as *mut u8);
    tm.emit_ms = t.elapsed().as_secs_f64() * 1e3;

    let t = Instant::now();
    let nslots = l[LF_NSLOTS as usize] as usize;
    let sig_off = l[LF_SIG_OFF as usize] as usize;
    let hash_base = sig_off + 20 + l[LF_HASH_OFF as usize] as usize;
    let sha_chunk = nslots.div_ceil(pool.threads() * 8).clamp(16, 128);
    let out_bytes = out.as_mut_ptr() as usize;
    par_chunks(pool, nslots, sha_chunk, &|lo, hi| {
        for g in lo..hi {
            let start = g * 4096;
            let end = (start + 4096).min(sig_off);
            // SAFETY: disjoint read `[start..end)` and write `[hash_base + 32*g .. +32)`.
            unsafe {
                let bytes = std::slice::from_raw_parts((out_bytes as *const u8).add(start), end - start);
                let h = sha256(bytes);
                std::ptr::copy_nonoverlapping(h.as_ptr(), (out_bytes as *mut u8).add(hash_base + 32 * g), 32);
            }
        }
    });
    tm.sha_ms = t.elapsed().as_secs_f64() * 1e3;

    let text_file_off = l[LF_TEXT_OFF as usize];
    let text_vaddr = l[LF_TEXT_VM as usize];
    let (fns, func_word_offs) = std::thread::scope(|s2| -> Result<_, String> {
        let live_ids = &nlayout.live_ids;
        let fn_word_off = &nlayout.fn_word_off;
        let fn_word_len = &nlayout.fn_word_len;
        let pm_handle = s2.spawn(move || {
            let mr = mr;
            let mut fwo = vec![u32::MAX; mr.0.n_funcs];
            let mut entries = Vec::with_capacity(live_ids.len());
            for fid in 0..mr.0.n_funcs {
                if !live_ids[fid] || fn_word_off[fid] == u32::MAX {
                    continue;
                }
                let w_off = fn_word_off[fid];
                fwo[fid] = w_off;
                let code_len = fn_word_len[fid] * 4;
                let hash = mr
                    .0
                    .names
                    .get(fid)
                    .filter(|s| !s.is_empty())
                    .map_or_else(|| crate::patch::sym_hash(&format!("__fn_{fid}")), |s| crate::patch::sym_hash(s));
                entries.push(crate::patch::PatchFnEntry {
                    sym_hash: hash,
                    func_id: fid as u32,
                    file_off: text_file_off + 4 * w_off as u64,
                    vaddr: text_vaddr + 4 * w_off as u64,
                    code_len,
                    slot_cap: code_len,
                    unwind_idx: fid as u32,
                });
            }
            (entries, fwo)
        });
        let t = Instant::now();
        // SAFETY: `out` holds at least `file_size` initialized bytes.
        let file_slice = unsafe { std::slice::from_raw_parts(out.as_ptr() as *const u8, file_size) };
        write_file(pool, path, file_slice)?;
        tm.write_ms = t.elapsed().as_secs_f64() * 1e3;
        tm.file_bytes = file_size;
        tm.text_bytes = (total_with_cave * 4) as usize;
        pm_handle.join().map_err(|_| "native patch map builder panicked".to_string())
    })?;
    let cave_off = text_file_off + 4 * nlayout.total_words as u64;
    let cave_vaddr = text_vaddr + 4 * nlayout.total_words as u64;
    let pm = crate::patch::PatchMap {
        text_file_off,
        text_vaddr,
        rodata_vaddr: l[LF_RODATA_VM as usize],
        got_vaddr: l[LF_GOT_VM as usize],
        data_vaddr: l[LF_DATA_VM as usize],
        tvars_rel: l[LF_TVARS_REL as usize],
        code_cave_off: cave_off,
        code_cave_vaddr: cave_vaddr,
        code_cave_cap: 4 * cave_words as u64,
        codesig_off: l[LF_SIG_OFF as usize],
        cd_hash_off: hash_base as u64,
        page_size: 4096,
        nslots: nslots as u32,
        fns,
        func_word_offs,
    };
    tm.total_ms = t_all.elapsed().as_secs_f64() * 1e3;
    Ok((pm, tm))
}

// ============================================================================
// x86_64 Native Byte-Code Linker (`NativeFn::bytes` + x86_64 stencil fallback)
// ============================================================================

/// Minimum x86_64 `NativeFn` size in bytes to receive 16-byte hardware entry alignment (`0x90` NOP padding).
const X64_ALIGN16_MIN_BYTES: u32 = 16;

/// Complete planned byte layout of an x86_64 ELF module carrying byte-coded [`NativeFn`]s and/or `func_order`.
pub(crate) struct X64NativeLayout {
    /// Canonical placed functions in strictly ascending `.text` byte order (`FuncId.0`).
    pub order: Vec<u32>,
    /// Per `FuncId`: byte offset in `.text` (`u32::MAX` if dead).
    pub fn_byte_off: Vec<u32>,
    /// Per `FuncId`: emitted byte length (`0` if dead or alias).
    pub fn_byte_len: Vec<u32>,
    /// Per `FuncId`: byte offset used for `.data`/`.tdata` pointer relocations (`0` if dead).
    pub reloc_func_off: Vec<u32>,
    /// Per-op byte offset relative to `.text` code start for stencil-fallback functions (`length == m.n_ops`).
    pub op_byte_off: Vec<u32>,
    /// Alignment `0x90` NOP gaps `(start_byte, count_1_to_15)` before `>= 16`-byte `NativeFn`s.
    pub align_pads: Vec<(u32, u8)>,
    /// Byte length of hot `.text` / `__TEXT,__text` (`[0 .. hot_bytes)`).
    pub hot_bytes: u32,
    /// Byte offset where `.text.cold` / `__TEXT,__text_cold` starts (4 KiB page-aligned when `hot_bytes >= 4096`).
    pub cold_start_byte: u32,
    /// Byte length of `.text.cold` / `__TEXT,__text_cold` (`0` if no cold split).
    pub cold_bytes: u32,
    /// Exact total emitted code bytes.
    pub total_bytes: u32,
    /// Entry function byte offset relative to `.text` code start.
    pub entry_off: u32,
    /// Live `FuncId` mask (indexed by `FuncId.0`).
    pub live_ids: Vec<bool>,
}

impl X64NativeLayout {
    /// Returns Mach-O split code section bounds when `__TEXT,__text_cold` is non-empty.
    pub(crate) fn code_sects(&self) -> Option<crate::macho::CodeSects> {
        if self.cold_bytes == 0 {
            return None;
        }
        Some(crate::macho::CodeSects {
            hot_bytes: self.hot_bytes,
            stub_off: self.hot_bytes,
            stub_bytes: 0,
            cold_off: self.cold_start_byte,
            cold_bytes: self.cold_bytes,
        })
    }
}

/// Plans unified x86_64 byte-coded `NativeFn` + stencil-fallback `.text` layout with BOLT `m.func_order`,
/// Post-Opt Native ICF, and 16-byte hardware alignment.
pub(crate) fn plan_x64_native_layout(
    pool: &concorde_cpu::Pool,
    m: &ModuleBuf,
    strip: bool,
    fs: Option<&Funcs>,
) -> Result<X64NativeLayout, String> {
    let n_funcs = m.n_funcs;
    let n_ops = m.n_ops;
    let ffo = &m.func_first_op.as_slice()[..n_funcs];
    let ops = m.ops();
    // Guard against any caller passing a stale pre-opt `Funcs` whose `native_live` was built before `m.native_fns`.
    let recomputed_fs = (strip
        && n_ops > 0
        && m.has_native_fns()
        && fs.is_some_and(|f| f.native_live.len() != n_funcs))
        .then(|| Funcs::reachable(m));
    let fs = recomputed_fs.as_ref().or(fs);
    // Map each valid non-zero `OP_PROLOGUE` op offset to its canonical lowest-id `NativeFn` so ICF-aliased
    // `FuncId`s sharing the same IR prologue redirect straight to the single `NativeFn` (zero duplicate stencils).
    let mut native_canon_by_op: FxMap<u32, u32> = FxMap::default();
    if n_ops > 0 && m.has_native_fns() {
        for (fid, nf) in m.native_fns.iter().enumerate().take(n_funcs) {
            if nf.is_some() {
                let op0 = ffo[fid];
                if op0 > 0 && (op0 as usize) < n_ops && ops[op0 as usize].code == OP_PROLOGUE {
                    native_canon_by_op.entry(op0).or_insert(fid as u32);
                }
            }
        }
    }

    let live_ids: Vec<bool> = if n_ops == 0 {
        pure_native_live_ids(m, strip)
    } else if strip && let Some(f) = fs {
        (0..n_funcs)
            .map(|fid| {
                if m.native_fns.get(fid).is_some_and(Option::is_some) {
                    f.native_live.get(fid).copied().unwrap_or(false)
                } else if let Some(&canon) = native_canon_by_op.get(&ffo[fid]) {
                    f.native_live.get(canon as usize).copied().unwrap_or(false)
                } else {
                    let r = f.of_id.get(fid).copied().unwrap_or(u32::MAX);
                    f.native_live.get(fid).copied().unwrap_or(false) || (r != u32::MAX && f.live[r as usize])
                }
            })
            .collect()
    } else {
        (0..n_funcs)
            .map(|fid| {
                m.native_fns.get(fid).is_some_and(Option::is_some)
                    || ffo.get(fid).copied().is_some_and(|o| (o as usize) < n_ops)
            })
            .collect()
    };

    // Build canonical placement order respecting `m.func_order` and deduplicating ICF aliases (both native & stencil).
    let mut order: Vec<u32> = Vec::with_capacity(n_funcs);
    let mut seen_fid = vec![false; n_funcs];
    let mut canon_by_op: FxMap<u32, u32> = FxMap::default();
    let mut alias_of = vec![u32::MAX; n_funcs];

    let mut try_push = |fid: u32| {
        let i = fid as usize;
        if i >= n_funcs || !live_ids[i] || seen_fid[i] {
            return;
        }
        seen_fid[i] = true;
        if m.native_fns.get(i).is_some_and(Option::is_some) {
            order.push(fid);
        } else if (ffo[i] as usize) < n_ops {
            let op0 = ffo[i];
            if let Some(&canon) = native_canon_by_op.get(&op0) {
                alias_of[i] = canon;
                let ci = canon as usize;
                if live_ids[ci] && !seen_fid[ci] {
                    seen_fid[ci] = true;
                    order.push(canon);
                }
            } else if let Some(&canon) = canon_by_op.get(&op0) {
                alias_of[i] = canon;
            } else {
                canon_by_op.insert(op0, fid);
                order.push(fid);
            }
        }
    };
    for &fid in &m.func_order {
        try_push(fid);
    }
    for fid in 0..n_funcs as u32 {
        try_push(fid);
    }

    // Post-Opt Native x86_64 Machine-Code ICF (`fold_identical_native_fns` handles `bytes` + `X64Rel32Func`).
    let _icf_folded = fold_identical_native_fns(pool, m, fs, &mut order, &mut alias_of);

    // Stably split cold/diagnostic/panic/trap-only functions into `.text.cold` / `__TEXT,__text_cold`.
    let hot_count = partition_hot_cold_order(m, fs, &mut order, &alias_of);
    let has_cold = hot_count < order.len();

    let tab = crate::x86::table::X86Tables::global();
    let mut fn_byte_off = vec![u32::MAX; n_funcs];
    let mut fn_byte_len = vec![0u32; n_funcs];
    let mut op_byte_off = vec![0u32; n_ops];
    let mut align_pads: Vec<(u32, u8)> = Vec::new();
    let mut acc = 0u32;

    let mut place_range = |range: std::ops::Range<usize>, acc: &mut u32| -> Result<(), String> {
        for k in range {
            let fid = order[k];
            let i = fid as usize;
            if let Some(Some(nf)) = m.native_fns.get(i) {
                if !nf.is_byte_code() {
                    return Err(format!("x86_64 ELF linker received non-byte-code NativeFn for func {fid}"));
                }
                let len = nf.bytes.len() as u32;
                if len >= X64_ALIGN16_MIN_BYTES {
                    let pad = (16 - (*acc & 15)) & 15;
                    if pad > 0 {
                        align_pads.push((*acc, pad as u8));
                        *acc = acc.checked_add(pad).ok_or("x86_64 native code size exceeds 4 GiB")?;
                    }
                }
                fn_byte_off[i] = *acc;
                fn_byte_len[i] = len;
                *acc = acc.checked_add(len).ok_or("x86_64 native code size exceeds 4 GiB")?;
            } else if n_ops > 0
                && let Some((s, e)) = stencil_op_range(ffo, ops, n_ops, fs, i)
            {
                fn_byte_off[i] = *acc;
                let start = *acc;
                for idx in s..e {
                    op_byte_off[idx] = *acc;
                    let sz = crate::x86::emit::measure_op(tab, &ops[idx]);
                    *acc = acc.checked_add(sz).ok_or("x86_64 stencil code size exceeds 4 GiB")?;
                }
                fn_byte_len[i] = *acc - start;
            }
        }
        Ok(())
    };

    place_range(0..hot_count, &mut acc)?;
    let hot_bytes = acc;
    let cold_start_byte;
    let cold_bytes;
    if has_cold {
        cold_start_byte = if hot_bytes >= 4096 {
            acc.checked_add(4095).ok_or("x86_64 cold section overflow")? & !4095
        } else {
            acc.checked_add(15).ok_or("x86_64 cold section overflow")? & !15
        };
        acc = cold_start_byte;
        place_range(hot_count..order.len(), &mut acc)?;
        cold_bytes = acc - cold_start_byte;
    } else {
        cold_start_byte = acc;
        cold_bytes = 0;
    }

    for i in 0..n_funcs {
        let mut canon = alias_of[i];
        if canon != u32::MAX {
            while alias_of[canon as usize] != u32::MAX && alias_of[canon as usize] != canon {
                canon = alias_of[canon as usize];
            }
            fn_byte_off[i] = fn_byte_off[canon as usize];
        }
    }

    let reloc_func_off: Vec<u32> = fn_byte_off.iter().map(|&o| if o == u32::MAX { 0 } else { o }).collect();
    let entry_off = fn_byte_off.get(m.entry_func as usize).copied().filter(|&o| o != u32::MAX).unwrap_or(0);

    Ok(X64NativeLayout {
        order,
        fn_byte_off,
        fn_byte_len,
        reloc_func_off,
        op_byte_off,
        align_pads,
        hot_bytes,
        cold_start_byte,
        cold_bytes,
        total_bytes: acc,
        entry_off,
        live_ids,
    })
}

#[inline]
fn patch_x64_rel32(out: &mut [u8], off: u32, target: u64, fn_vaddr: u64) -> Result<(), String> {
    let at = off as usize;
    if at + 4 > out.len() {
        return Err(format!("x86_64 NativeReloc disp32 offset {at} OOB (len {})", out.len()));
    }
    let pc_next = fn_vaddr + at as u64 + 4;
    let diff = (target as i64).wrapping_sub(pc_next as i64);
    if !((i32::MIN as i64)..=(i32::MAX as i64)).contains(&diff) {
        return Err(format!("x86_64 NativeReloc rel32 out of ±2 GiB range (pc_next={pc_next:#x}, target={target:#x})"));
    }
    out[at..at + 4].copy_from_slice(&(diff as i32).to_le_bytes());
    Ok(())
}

/// Emits all placed x86_64 byte-coded `NativeFn`s and stencil-fallback functions in parallel into `out_text`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_x64_native_bytes(
    pool: &concorde_cpu::Pool,
    m: &ModuleBuf,
    fs: Option<&Funcs>,
    layout: &X64NativeLayout,
    l: &[u64; N_LAYOUT],
    tls_tpoffs: &[u32],
    tlsdesc_slot_of: &[Option<usize>],
    out_text: &mut [u8],
) -> Result<(), CompileError> {
    let text_vm = l[LF_TEXT_VM as usize];
    let rodata_vm = l[LF_RODATA_VM as usize];
    let got_vm = l[LF_GOT_VM as usize];
    let data_vm = l[LF_DATA_VM as usize];
    let tvars_vm = data_vm + l[LF_TVARS_REL as usize];
    let ops = m.ops();
    let n_ops = m.n_ops;
    let block_first = &m.block_first_op.as_slice()[..m.n_blocks];
    let func_first = &m.func_first_op.as_slice()[..m.n_funcs];
    let native_fns = &m.native_fns;
    let tab = crate::x86::table::X86Tables::global();
    let out_base = out_text.as_mut_ptr() as usize;
    let first_err: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
    // Ops of stencil functions that cannot be emitted; the driver replaces their functions and links again.
    let bad_ops: std::sync::Mutex<Vec<(u32, &'static str)>> = std::sync::Mutex::new(Vec::new());

    par_chunks(pool, layout.order.len(), 64, &|lo, hi| {
        let ctx = crate::x86::emit::X86EmitCtx {
            t: tab,
            op_byte_off: &layout.op_byte_off,
            block_first,
            func_first,
            layout: l,
            func_byte_off: Some(&layout.reloc_func_off),
        };
        for &fid in &layout.order[lo..hi] {
            let i = fid as usize;
            let b0 = layout.fn_byte_off[i] as usize;
            let nb = layout.fn_byte_len[i] as usize;
            if nb == 0 {
                continue;
            }
            let fn_vaddr = text_vm + b0 as u64;
            // SAFETY: every function in `layout.order` owns a disjoint slice `[b0..b0 + nb)` of `out_text`.
            let dst = unsafe { std::slice::from_raw_parts_mut((out_base as *mut u8).add(b0), nb) };
            if let Some(Some(nf)) = native_fns.get(i) {
                dst.copy_from_slice(&nf.bytes);
                for &r in &nf.relocs {
                    let res = match r {
                        NativeReloc::X64Rel32Func { off, func, .. } => {
                            let callee = layout
                                .fn_byte_off
                                .get(func as usize)
                                .copied()
                                .filter(|&o| o != u32::MAX)
                                .ok_or_else(|| format!("X64Rel32Func references dead/unknown func {func}"));
                            callee.and_then(|co| patch_x64_rel32(dst, off, text_vm + co as u64, fn_vaddr))
                        }
                        NativeReloc::X64GotRel32Ext { off, import, .. } => {
                            patch_x64_rel32(dst, off, got_vm + 8 * import as u64, fn_vaddr)
                        }
                        NativeReloc::X64Rel32Rodata { off, ro_off }
                        | NativeReloc::X64Rel32JumpTable { off, jmptab: ro_off } => {
                            patch_x64_rel32(dst, off, rodata_vm + ro_off as u64, fn_vaddr)
                        }
                        NativeReloc::X64Rel32Data { off, data_off } => {
                            patch_x64_rel32(dst, off, data_vm + data_off as u64, fn_vaddr)
                        }
                        NativeReloc::X64TlsLocalExec { off, tlv } => {
                            let at = off as usize;
                            if at + 4 > dst.len() {
                                Err(format!("X64TlsLocalExec offset {at} OOB (len {})", dst.len()))
                            } else if let Some(&tp) = tls_tpoffs.get(tlv as usize) {
                                // Variant II (x86_64): `%fs:0 - tpoff` (negative 32-bit displacement).
                                let neg_tp = (tp as i32).wrapping_neg();
                                dst[at..at + 4].copy_from_slice(&neg_tp.to_le_bytes());
                                Ok(())
                            } else {
                                Err(format!("X64TlsLocalExec tlv {tlv} OOB"))
                            }
                        }
                        NativeReloc::X64TlsDescGot { off, tlv } => {
                            if let Some(Some(slot)) = tlsdesc_slot_of.get(tlv as usize).copied() {
                                patch_x64_rel32(dst, off, got_vm + 8 * slot as u64, fn_vaddr)
                            } else {
                                Err(format!("X64TlsDescGot tlv {tlv} has no GOT descriptor"))
                            }
                        }
                        NativeReloc::X64TlvDesc { off, tlv } => {
                            patch_x64_rel32(dst, off, tvars_vm + TLV_DESC as u64 * tlv as u64, fn_vaddr)
                        }
                        other => Err(format!("unsupported non-x86_64 NativeReloc {other:?} in x86_64 linker")),
                    };
                    if let Err(e) = res {
                        let mut g = first_err.lock().unwrap_or_else(|e| e.into_inner());
                        if g.is_none() {
                            *g = Some(format!("func {fid}: {e}"));
                        }
                        return;
                    }
                }
            } else if let Some((s, e)) = stencil_op_range(func_first, ops, n_ops, fs, i) {
                for idx in s..e {
                    let op = &ops[idx];
                    let sz = crate::x86::emit::measure_op(tab, op) as usize;
                    let op_b = layout.op_byte_off[idx] as usize - b0;
                    let pc = fn_vaddr + op_b as u64;
                    let st = crate::x86::emit::emit_op(&ctx, op, &mut dst[op_b..op_b + sz], pc);
                    let why = if st.bad_id {
                        BAD_ID_MSG
                    } else if st.no_stencil {
                        NO_STENCIL_MSG
                    } else if st.bad {
                        NO_FIT_MSG
                    } else {
                        continue;
                    };
                    bad_ops.lock().unwrap_or_else(|e| e.into_inner()).push((idx as u32, why));
                }
            }
        }
    });
    if let Some(e) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
        return Err(CompileError::Other(e));
    }
    let mut bad = bad_ops.into_inner().unwrap_or_else(|e| e.into_inner());
    if !bad.is_empty() {
        bad.sort_unstable();
        return Err(CompileError::Ops(bad));
    }

    // Fill 16-byte alignment gaps and the `.text` -> `.text.cold` page-alignment gap with x86_64 `nop` (`0x90`).
    for &(b0, pad) in &layout.align_pads {
        let s = b0 as usize;
        out_text[s..s + pad as usize].fill(0x90);
    }
    if layout.cold_bytes > 0 && layout.cold_start_byte > layout.hot_bytes {
        out_text[layout.hot_bytes as usize..layout.cold_start_byte as usize].fill(0x90);
    }
    Ok(())
}

/// DWARF `.eh_frame` x86_64 SysV CFI instructions for a byte-coded [`NativeUnwind`].
/// CIE starts with `CFA = rsp + 8, rip at CFA - 8`.
pub(crate) fn x86_cfi_for_native(u: NativeUnwind) -> Vec<u8> {
    // SysV callee-saved GPRs in `saved_gpr_mask` bits 0..=4: `rbx(3), r12(12), r13(13), r14(14), r15(15)`.
    const SYSV_DWARF_REGS: [u8; 5] = [3, 12, 13, 14, 15];
    if u.frameless && !u.has_fp_lr {
        let n_saved = u.saved_gpr_mask.count_ones() as u64;
        if n_saved == 0 && u.frame_bytes == 0 {
            return Vec::new();
        }
        let mut cfi = vec![0x0E]; // DW_CFA_def_cfa_offset
        push_uleb(&mut cfi, 8 + n_saved * 8 + u.frame_bytes as u64);
        let mut fact = 2u64;
        for (bit, &dreg) in SYSV_DWARF_REGS.iter().enumerate() {
            if ((u.saved_gpr_mask >> bit) & 1) != 0 {
                cfi.push(0x80 | dreg); // DW_CFA_offset dreg, -(fact * 8)
                push_uleb(&mut cfi, fact);
                fact += 1;
            }
        }
        return cfi;
    }
    // Frame pointer prologue: `push rbp; mov rbp, rsp` -> `CFA = rbp + 16`, `rbp` (DWARF reg 6) at `CFA - 16`.
    let mut cfi = vec![
        0x0C, 6, 16, // DW_CFA_def_cfa rbp(6), 16
        0x80 | 6, 2, // DW_CFA_offset rbp(6), -16
    ];
    let mut fact = 3u64;
    for (bit, &dreg) in SYSV_DWARF_REGS.iter().enumerate() {
        if ((u.saved_gpr_mask >> bit) & 1) != 0 {
            cfi.push(0x80 | dreg);
            push_uleb(&mut cfi, fact);
            fact += 1;
        }
    }
    cfi
}

/// `UNWIND_X86_64_MODE_RBP_FRAME`: `saved` (bits 0..=4: rbx, r12, r13, r14, r15) stored below `rbp` in that order. The
/// encoding lists them from the lowest address, three bits each.
pub(crate) fn x86_rbp_frame_unwind(saved: u16) -> u32 {
    let lowest_first = (0..5u32).rev().filter(|b| (saved >> b) & 1 != 0).map(|b| b + 1);
    lowest_first.enumerate().fold(0x0100_0000 | saved.count_ones() << 16, |acc, (i, r)| acc | r << (3 * i))
}

/// Compact unwind encoding (`mach-o/compact_unwind_encoding.h`) of a byte-coded x86_64 [`NativeUnwind`], or `0` ("no
/// unwind information") for a frameless function whose stack size does not fit the immediate form. Such a function
/// makes no calls, so nothing ever unwinds through it.
fn x86_compact_unwind_for_native(u: NativeUnwind, has_lsda: bool) -> u32 {
    let n = u.saved_gpr_mask.count_ones();
    let enc = if u.frameless && !u.has_fp_lr {
        let words = (u.frame_bytes >> 3) + n + 1;
        if words > 0xFF {
            return 0;
        }
        // `UNWIND_X86_64_MODE_STACK_IMMD`: the saved registers as a permutation number, each renumbered among those
        // not listed before it.
        let regs: Vec<u32> = (0..5u32).rev().filter(|b| (u.saved_gpr_mask >> b) & 1 != 0).map(|b| b + 1).collect();
        const RADIX: [&[u32]; 6] = [&[], &[1], &[5, 1], &[20, 4, 1], &[60, 12, 3, 1], &[120, 24, 6, 2, 1]];
        let perm: u32 = regs
            .iter()
            .enumerate()
            .map(|(i, &r)| (r - 1 - regs[..i].iter().filter(|&&p| p < r).count() as u32) * RADIX[regs.len()][i])
            .sum();
        0x0200_0000 | (words << 16) | (n << 10) | perm
    } else {
        x86_rbp_frame_unwind(u.saved_gpr_mask)
    };
    if has_lsda { enc | ENC_LSDA | ENC_PERSONALITY1 } else { enc }
}

/// Unwind information of one placed function of an [`X64NativeLayout`].
pub(crate) struct X64FnEh {
    /// Byte offset and length in the code.
    pub off: u64,
    pub len: u64,
    /// DWARF CFI instructions, for `__eh_frame`.
    pub cfi: Vec<u8>,
    /// The frame of an optimized function; `None` for a stencil function (its prologue op describes it).
    pub native: Option<NativeUnwind>,
    /// The function's `OP_PROLOGUE` index if it is a stencil function.
    pub prologue: u32,
    /// Offset of its LSDA in the exception table, `u32::MAX` without one.
    pub lsda_off: u32,
    pub fid: u32,
}

impl X64FnEh {
    /// Compact unwind encoding, with the bits of an LSDA if it has one, for `__unwind_info`. An object file leaves the
    /// personality (`ENC_PERSONALITY1`) to the linker.
    pub fn compact_unwind(&self, ops: &[Op]) -> u32 {
        let has_lsda = self.lsda_off != u32::MAX;
        match self.native {
            Some(u) => x86_compact_unwind_for_native(u, has_lsda),
            None => {
                let enc = crate::libout::compact_unwind_encoding(true, ops[self.prologue as usize], has_lsda);
                if has_lsda { enc | ENC_LSDA | ENC_PERSONALITY1 } else { enc }
            }
        }
    }
}

/// Unwind information of every placed function, in code order, and the exception table (LSDAs) it refers to.
/// `visit` sees each placed function: its [`NativeFn`], or the op range of a stencil function.
pub(crate) fn x64_eh_tables(
    m: &ModuleBuf,
    layout: &X64NativeLayout,
    fs: Option<&Funcs>,
    mut visit: impl FnMut(Result<&NativeFn, &[Op]>),
) -> Result<(Vec<X64FnEh>, Vec<u8>), String> {
    let ops = m.ops();
    let ffo = &m.func_first_op.as_slice()[..m.n_funcs];
    let has_pers = m.personality.is_some();
    let mut table: Vec<u8> = Vec::new();
    let mut dedup: FxMap<Vec<u8>, u32> = FxMap::default();
    let mut fns = Vec::with_capacity(layout.order.len());
    for &fid in &layout.order {
        let i = fid as usize;
        let (off, len) = (layout.fn_byte_off[i], layout.fn_byte_len[i]);
        if len == 0 {
            continue;
        }
        let (cfi, native, prologue, lsda) = if let Some(Some(nf)) = m.native_fns.get(i) {
            visit(Ok(nf));
            let lsda =
                (has_pers && !nf.call_sites.is_empty()).then(|| build_x64_native_lsda_bytes(len, &nf.call_sites));
            (x86_cfi_for_native(nf.unwind), Some(nf.unwind), u32::MAX, lsda)
        } else if let Some((s, e)) = stencil_op_range(ffo, ops, m.n_ops, fs, i) {
            visit(Err(&ops[s..e]));
            let lsda = if has_pers { build_x64_stencil_lsda_bytes(m, layout, s, e, off, len)? } else { None };
            (crate::x86::macho_x86::x86_cfi_for_prologue(ops[s]).to_vec(), None, s as u32, lsda)
        } else {
            continue;
        };
        let lsda_off = match lsda {
            None => u32::MAX,
            Some(bytes) => match dedup.get(&bytes) {
                Some(&at) if m.compact_eh => at,
                _ => {
                    let at = table.len() as u32;
                    table.extend_from_slice(&bytes);
                    if m.compact_eh {
                        dedup.insert(bytes, at);
                    }
                    at
                }
            },
        };
        fns.push(X64FnEh { off: off as u64, len: len as u64, cfi, native, prologue, lsda_off, fid });
    }
    Ok((fns, table))
}

/// Builds a gap-free GCC LSDA (`.gcc_except_table`) covering `[0 .. bytes_len)` for a byte-coded x86_64 [`NativeFn`].
/// `cs.call_word` stores the byte offset of `call_end - 1` (`[start, start + 1)` matches `return_ip - 1`) and
/// `cs.lpad_word` stores the exact landing-pad byte offset.
fn build_x64_native_lsda_bytes(bytes_len: u32, call_sites: &[NativeCallSite]) -> Vec<u8> {
    let fn_bytes = bytes_len as u64;
    let owned;
    let sorted: &[NativeCallSite] = if call_sites.is_sorted_by_key(|c| c.call_word) {
        call_sites
    } else {
        let mut v = call_sites.to_vec();
        v.sort_unstable_by_key(|c| c.call_word);
        owned = v;
        &owned
    };
    let any_catch = sorted.iter().any(|c| c.is_catch);

    let mut cs_buf = Vec::with_capacity(sorted.len() * 12 + 16);
    let mut cur = 0u64;
    for &cs in sorted {
        let start = cs.call_word as u64;
        if start > cur {
            push_uleb(&mut cs_buf, cur);
            push_uleb(&mut cs_buf, start - cur);
            push_uleb(&mut cs_buf, 0);
            cs_buf.push(0);
            cur = start;
        }
        let end = (start + 1).min(fn_bytes);
        if end > cur {
            push_uleb(&mut cs_buf, cur);
            push_uleb(&mut cs_buf, end - cur);
            push_uleb(&mut cs_buf, cs.lpad_word as u64);
            cs_buf.push(u8::from(cs.is_catch));
            cur = end;
        }
    }
    if cur < fn_bytes {
        push_uleb(&mut cs_buf, cur);
        push_uleb(&mut cs_buf, fn_bytes - cur);
        push_uleb(&mut cs_buf, 0);
        cs_buf.push(0);
    }

    let mut out = Vec::with_capacity(cs_buf.len() + 8);
    out.extend_from_slice(&[0xFF, 0xFF, 0x01]);
    push_uleb(&mut out, cs_buf.len() as u64);
    out.extend_from_slice(&cs_buf);
    if any_catch {
        out.extend_from_slice(&[0x01, 0x00]);
    }
    out
}

/// Builds exact GCC LSDA bytes for an x86_64 stencil-fallback function inside `X64NativeLayout`.
fn build_x64_stencil_lsda_bytes(
    m: &ModuleBuf,
    layout: &X64NativeLayout,
    s: usize,
    e: usize,
    fn_start_b: u32,
    fn_bytes: u32,
) -> Result<Option<Vec<u8>>, String> {
    let ops = m.ops();
    let blocks = &m.block_first_op.as_slice()[..m.n_blocks];
    let mut any_pad = false;
    for op in &ops[s..e] {
        if matches!(op.code, OP_CALL | OP_CALLIND | OP_CALLEXT) && (op.b & !LPAD_CATCH) != 0 {
            any_pad = true;
            break;
        }
    }
    if !any_pad {
        return Ok(None);
    }
    let mut sites: Vec<(u32, u32)> = Vec::new();
    for idx in s..e {
        let op = &ops[idx];
        if matches!(op.code, OP_CALL | OP_CALLIND | OP_CALLEXT) && sites.last().is_none_or(|x| x.1 != op.b) {
            sites.push((layout.op_byte_off[idx].saturating_sub(fn_start_b), op.b));
        }
    }
    let fn_len = fn_bytes as u64;
    let any_catch = sites.iter().any(|x| (x.1 & LPAD_CATCH) != 0);
    let mut cs_buf = Vec::new();
    for (k, &(b_start_u32, v)) in sites.iter().enumerate() {
        let b_start = b_start_u32 as u64;
        let b_end = sites.get(k + 1).map_or(fn_len, |next| next.0 as u64);
        let pad = v & !LPAD_CATCH;
        let lp_bytes = if pad != 0 {
            let bop = *blocks
                .get(pad as usize - 1)
                .ok_or_else(|| format!("x86_64 stencil fallback landing pad block {pad} OOB"))? as usize;
            if bop < s || bop >= e {
                return Err(format!("x86_64 stencil fallback landing pad block {pad} outside function"));
            }
            layout.op_byte_off[bop].saturating_sub(fn_start_b) as u64
        } else {
            0
        };
        push_uleb(&mut cs_buf, b_start);
        push_uleb(&mut cs_buf, b_end.saturating_sub(b_start));
        push_uleb(&mut cs_buf, lp_bytes);
        cs_buf.push(u8::from(pad != 0 && (v & LPAD_CATCH) != 0));
    }
    let mut out = Vec::with_capacity(cs_buf.len() + 8);
    out.extend_from_slice(&[0xFF, 0xFF, 0x01]);
    push_uleb(&mut out, cs_buf.len() as u64);
    out.extend_from_slice(&cs_buf);
    if any_catch {
        out.extend_from_slice(&[0x01, 0x00]);
    }
    Ok(Some(out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::Caps;
    use concorde_gpu::MetalContext;

    /// The registers a compact unwind encoding restores, lowest address first, and the stack size of a frameless
    /// function, decoded the way libunwind's `CompactUnwinder_x86_64` does.
    fn decode_compact(enc: u32) -> (Vec<u32>, Option<u32>) {
        if enc >> 24 & 0xF == 1 {
            let n = enc >> 16 & 0xFF;
            return ((0..5).map(|i| enc >> (3 * i) & 7).take(n as usize).collect(), None);
        }
        assert_eq!(enc >> 24 & 0xF, 2);
        let (n, mut perm) = (enc >> 10 & 7, enc & 0x3FF);
        let radix: &[u32] = match n {
            5 => &[120, 24, 6, 2, 1],
            4 => &[60, 12, 3, 1],
            3 => &[20, 4, 1],
            2 => &[5, 1],
            1 => &[1],
            _ => &[],
        };
        let mut regs: Vec<u32> = vec![];
        for r in radix {
            let nth = (perm / r) as usize;
            perm %= r;
            regs.push((1..7).filter(|u| !regs.contains(u)).nth(nth).expect("a register"));
        }
        (regs, Some((enc >> 16 & 0xFF) * 8))
    }

    #[test]
    fn x86_compact_unwind_decodes_to_the_pushed_registers() {
        for mask in 0..32u16 {
            // Pushed in the order rbx, r12..r15 (1..=5), so the last one is lowest.
            let pushed: Vec<u32> = (0..5).filter(|b| mask >> b & 1 != 0).map(|b| b + 1).collect();
            let want: Vec<u32> = pushed.iter().rev().copied().collect();
            let mut u = NativeUnwind {
                frame_bytes: 24,
                saved_gpr_mask: mask,
                saved_fpr_mask: 0,
                has_fp_lr: true,
                frameless: false,
            };
            assert_eq!(decode_compact(x86_compact_unwind_for_native(u, false)), (want.clone(), None));
            (u.has_fp_lr, u.frameless) = (false, true);
            let size = 24 + 8 * pushed.len() as u32 + 8;
            assert_eq!(decode_compact(x86_compact_unwind_for_native(u, false)), (want, Some(size)));
            assert_eq!(x86_compact_unwind_for_native(u, true) & ENC_LSDA, ENC_LSDA);
            u.frame_bytes = 1 << 20;
            assert_eq!(x86_compact_unwind_for_native(u, false), 0, "too large to encode");
        }
    }

    #[test]
    fn parallel_native_unwind_dedup_and_symtab_match_reference() {
        let ctx = MetalContext::host_only();
        let n = 2200usize;
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 16, funcs: n, blocks: 4 }).expect("ModuleBuf");
        m.n_funcs = n;
        m.compact_eh = true;
        m.native_fns = Vec::with_capacity(n);
        m.names = Vec::with_capacity(n);

        for i in 0..n {
            // Mix sorted, unsorted, duplicate, and empty `call_sites` across `>= 2048` functions to hit BOTH
            // parallel `build_native_unwind` (`>= 1024`) AND parallel `build_image_for_native` symtab (`>= 2048`).
            let call_sites = match i % 4 {
                0 => Vec::new(),
                1 => vec![NativeCallSite { call_word: 2, lpad_word: 4, is_catch: false }],
                2 => vec![
                    // Deliberately unsorted to verify fallback sort path matches sorted path bit-for-bit!
                    NativeCallSite { call_word: 4, lpad_word: 6, is_catch: true },
                    NativeCallSite { call_word: 1, lpad_word: 5, is_catch: false },
                ],
                _ => vec![
                    NativeCallSite { call_word: 1, lpad_word: 5, is_catch: false },
                    NativeCallSite { call_word: 4, lpad_word: 6, is_catch: true },
                ],
            };
            m.native_fns.push(Some(NativeFn {
                // Distinct `movz x0, #i` per function so ICF keeps all 2,200 functions separate, exercising
                // BOTH parallel `build_native_unwind` (`>= 1024`) and parallel symtab (`>= 2048`).
                words: vec![
                    0xD280_0000 | (((i as u32) & 0xFFFF) << 5),
                    0xD65F_03C0,
                    ARM64_NOP,
                    ARM64_NOP,
                    ARM64_NOP,
                    ARM64_NOP,
                    ARM64_NOP,
                    ARM64_NOP,
                ],
                bytes: Vec::new(),
                relocs: Vec::new(),
                unwind: NativeUnwind {
                    frame_bytes: if i % 4 == 0 { 0 } else { 16 },
                    saved_gpr_mask: 0,
                    saved_fpr_mask: 0,
                    has_fp_lr: i % 4 != 0,
                    frameless: i % 4 == 0,
                },
                call_sites,
            }));
            m.names.push(format!("_fn_{i:04}").into());
        }

        let be = CpuBackend::new();
        let nlayout = plan_native_layout(&be, &m, false, None).expect("plan_native_layout");
        assert_eq!(nlayout.order.len(), n);
        // Verify LSDA bytes from unsorted vs sorted call sites are bit-exact identical.
        let lsda_unsorted = build_native_lsda_bytes(8, &m.native_fns[2].as_ref().unwrap().call_sites);
        let lsda_sorted = build_native_lsda_bytes(8, &m.native_fns[3].as_ref().unwrap().call_sites);
        assert_eq!(lsda_unsorted, lsda_sorted);

        let uplan = build_native_unwind(&be, &m, None, &nlayout, 0, 0).expect("build_native_unwind");
        let lsda_len = (uplan.bytes.len() as u32) - uplan.info_len;
        // Under `compact_eh = true`, all 1,650 LSDA-bearing functions collapse to ONLY 2 unique LSDA blobs!
        let lsda_1 = build_native_lsda_bytes(8, &m.native_fns[1].as_ref().unwrap().call_sites);
        assert_eq!(lsda_len as usize, lsda_1.len() + lsda_sorted.len());

        // Verify parallel `build_image_for_native` symtab (`>= 2048` symbols) writes exact strings & `R_SYM` records,
        // and that zero-blob `NativeImagePlan::write_into_out` matches `build_image_for_native` bit-for-bit across
        // every section (header, fixups, exports, symtab, CodeDirectory, GOT, rodata, unwind/LSDA, and `__DATA`).
        m.add_rodata(b"hello_native_rodata_payload", 16);
        let d0 = m.add_data(&[0x5Au8; 32], 16);
        m.add_reloc(d0, RelocTarget::Func(crate::ir::FuncId(0)), 0);
        m.add_export("_fn_0000", crate::ir::FuncId(0));
        m.add_data_export("_number", d0 + 16);
        m.import("_write");
        let ubase = (m.rodata.len() as u32 + 15) & !15;
        let uplan_ref = build_native_unwind(&be, &m, None, &nlayout, ubase, 0).expect("uplan_ref");
        let uplan_dir = build_native_unwind(&be, &m, None, &nlayout, ubase, 0).expect("uplan_dir");

        let mut img = crate::macho::build_image_for_native(&m, "test_par", None, Some(uplan_ref), &nlayout.live_ids, &nlayout.fn_word_off);
        assert!(img.error.is_none());
        let sym_recs_count = img.unwind_recs.iter().filter(|r| r[1] == crate::unwind::R_SYM).count();
        assert_eq!(sym_recs_count, n, "expected exact R_SYM record for every live symbol");
        assert!(img.blob.windows(9).any(|w| w == b"_fn_0000\0"));
        assert!(img.blob.windows(9).any(|w| w == b"_fn_2199\0"));

        let l_ref = crate::cpu::link::layout(nlayout.total_words as u64, nlayout.entry_off, &img);
        let file_size = l_ref[LF_FILE_SIZE as usize] as usize;
        let mut out_ref = vec![0u8; file_size];
        crate::cpu::link::image_patch(&mut img.blob, &img.patches, &l_ref);
        for r in &img.regions {
            let dest = crate::cpu::link::region_dest(r, &l_ref);
            let src = r[0] as usize;
            let len = r[1] as usize;
            out_ref[dest..dest + len].copy_from_slice(&img.blob[src..src + len]);
        }

        let pre = crate::macho::prepare_native_pre_plan(&m, None, &nlayout.live_ids, &nlayout.fn_word_off);
        let dir_plan = crate::macho::plan_image_for_native(&m, "test_par", pre, Some(uplan_dir), None);
        let l_dir = dir_plan.layout(nlayout.total_words as u64, nlayout.entry_off);
        assert_eq!(l_dir, l_ref);
        let mut out_dir = vec![0u8; file_size];
        let (relocs_dir, unwind_recs_dir) = dir_plan.write_into_out(&m, &l_dir, &mut out_dir);
        assert_eq!(relocs_dir, img.relocs);
        // `write_into_out` writes final `nlist_64.n_value` directly (zero `R_SYM` records emitted); verify bit-exact
        // equality with the reference path after applying remaining `unwind_recs` on both images.
        assert!(unwind_recs_dir.iter().all(|r| r[1] != crate::unwind::R_SYM));
        crate::unwind::apply(&img.unwind_recs, |w| w, &l_ref, out_ref.as_mut_ptr());
        crate::unwind::apply(&unwind_recs_dir, |w| w, &l_dir, out_dir.as_mut_ptr());
        assert_eq!(out_dir, out_ref, "zero-blob NativeImagePlan::write_into_out must match reference bit-for-bit");
    }

    #[test]
    fn wave99_macho_text_stubs_text_cold_split_and_elf_text_cold() {
        let ctx = MetalContext::host_only();
        // Build a 4-function module:
        //   0: `_main` (hot entry, calls `_strlen("concorde-w99")` via 1-word `bl #0` + exits with len=12)
        //   1: `_hot_with_lsda` (hot helper with LSDA call site right before `__stubs`)
        //   2: `_cold_hint_fn` (`FN_HINT_COLD`, placed in `__TEXT,__text_cold` / `.text.cold`)
        //   3: `_ZN12rustc_errors8DiagCtxt4emit17h0000000000000000E` (diagnostic symbol name -> `__text_cold`)
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 8, funcs: 4, blocks: 2 }).expect("ModuleBuf");
        m.n_funcs = 4;
        m.entry_func = 0;
        let ro_str = m.add_rodata(b"concorde-w99\0", 8);
        let imp_strlen = m.import("_strlen").0;
        m.set_personality(crate::ir::FuncId(1));

        // `_main`: stp x29, x30, [sp, #-16]!; mov x29, sp; adrp x0, ro_str; add x0, x0, lo; bl _strlen; ldp x29, x30, [sp], #16; ret
        let fn_main = NativeFn {
            words: vec![
                0xA9BF_7BFD, // stp x29, x30, [sp, #-16]!
                0x9100_03FD, // mov x29, sp
                0x9000_0000, // adrp x0, ro_str
                0x9100_0000, // add x0, x0, #lo
                0x9400_0000, // bl #0 (1-word CallExt -> __TEXT,__stubs!)
                0xA8C1_7BFD, // ldp x29, x30, [sp], #16
                0xD65F_03C0, // ret
            ],
            bytes: Vec::new(),
            relocs: vec![
                NativeReloc::RodataAddr { word: 2, off: ro_str },
                NativeReloc::CallExt { word: 4, import: imp_strlen, is_tail: false },
            ],
            unwind: NativeUnwind { frame_bytes: 16, saved_gpr_mask: 0, saved_fpr_mask: 0, has_fp_lr: true, frameless: false },
            call_sites: Vec::new(),
        };
        let fn_hot_lsda = NativeFn {
            words: vec![0xD280_0020, 0xD65F_03C0, ARM64_NOP, 0xD65F_03C0],
            bytes: Vec::new(),
            relocs: Vec::new(),
            unwind: NativeUnwind { frame_bytes: 16, saved_gpr_mask: 0, saved_fpr_mask: 0, has_fp_lr: true, frameless: false },
            call_sites: vec![NativeCallSite { call_word: 0, lpad_word: 2, is_catch: true }],
        };
        let fn_cold_hint = NativeFn {
            words: vec![0xD280_0540, 0xD65F_03C0], // mov x0, #42; ret
            bytes: Vec::new(),
            relocs: Vec::new(),
            unwind: NativeUnwind { frame_bytes: 0, saved_gpr_mask: 0, saved_fpr_mask: 0, has_fp_lr: false, frameless: true },
            call_sites: Vec::new(),
        };
        let fn_cold_diag = NativeFn {
            words: vec![0xD280_0C60, 0xD420_0020], // mov x0, #99; brk #1
            bytes: Vec::new(),
            relocs: Vec::new(),
            unwind: NativeUnwind { frame_bytes: 0, saved_gpr_mask: 0, saved_fpr_mask: 0, has_fp_lr: false, frameless: true },
            call_sites: Vec::new(),
        };

        m.native_fns = vec![Some(fn_main), Some(fn_hot_lsda), Some(fn_cold_hint), Some(fn_cold_diag)];
        m.names = vec![
            "_main".into(),
            "_hot_with_lsda".into(),
            "_cold_hint_fn".into(),
            "_ZN12rustc_errors8DiagCtxt4emit17h0000000000000000E".into(),
        ];
        m.set_fn_hint(2, FN_HINT_COLD);
        m.func_order = vec![0, 2, 1, 3]; // deliberately interleave cold before hot to verify partitioning!

        let be = CpuBackend::new();
        let nlayout = plan_native_layout(&be, &m, false, None).expect("plan_native_layout");
        assert_eq!(nlayout.order, vec![0, 1, 2, 3], "hot functions [0, 1] must precede cold functions [2, 3]");
        assert_eq!(nlayout.stub_words, 3, "exactly one 3-word __stubs entry for _strlen");
        assert!(nlayout.cold_words > 0 && nlayout.cold_start_word >= nlayout.stub_start_word + nlayout.stub_words);
        assert!(nlayout.fn_word_off[2] >= nlayout.cold_start_word && nlayout.fn_word_off[3] >= nlayout.cold_start_word);

        // Compile Mach-O ARM64 executable and verify sections + LC_SYMTAB n_sect + live execution!
        let (img_opt, _tm) = compile_native_macho(&be, &m, "w99_split", Sink::Memory).expect("compile_native_macho");
        let bin = img_opt.unwrap().bytes().to_vec();
        let ncmds = u32::from_le_bytes(bin[16..20].try_into().unwrap());
        let mut off = 32usize;
        let mut text_sects: Vec<(String, u64, u64)> = Vec::new();
        let mut symtab_cmd: Option<(usize, u32, usize)> = None;
        for _ in 0..ncmds {
            let cmd = u32::from_le_bytes(bin[off..off + 4].try_into().unwrap());
            let cmdsize = u32::from_le_bytes(bin[off + 4..off + 8].try_into().unwrap()) as usize;
            if cmd == 0x19 {
                let seg = std::str::from_utf8(&bin[off + 8..off + 24]).unwrap().trim_end_matches('\0');
                if seg == "__TEXT" {
                    let nsects = u32::from_le_bytes(bin[off + 64..off + 68].try_into().unwrap()) as usize;
                    for s in 0..nsects {
                        let so = off + 72 + s * 80;
                        let sname = std::str::from_utf8(&bin[so..so + 16]).unwrap().trim_end_matches('\0').to_string();
                        let saddr = u64::from_le_bytes(bin[so + 32..so + 40].try_into().unwrap());
                        let ssize = u64::from_le_bytes(bin[so + 40..so + 48].try_into().unwrap());
                        text_sects.push((sname, saddr, ssize));
                    }
                }
            } else if cmd == 2 {
                let symoff = u32::from_le_bytes(bin[off + 8..off + 12].try_into().unwrap()) as usize;
                let nsyms = u32::from_le_bytes(bin[off + 12..off + 16].try_into().unwrap());
                let stroff = u32::from_le_bytes(bin[off + 16..off + 20].try_into().unwrap()) as usize;
                symtab_cmd = Some((symoff, nsyms, stroff));
            }
            off += cmdsize;
        }
        assert!(text_sects.len() >= 3, "expected __text, __stubs, __text_cold: {text_sects:?}");
        assert_eq!(text_sects[0].0, "__text");
        assert_eq!(text_sects[1].0, "__stubs");
        assert_eq!(text_sects[1].2, 12, "__stubs must hold one 12-byte trampoline");
        assert_eq!(text_sects[2].0, "__text_cold");
        assert!(text_sects[2].2 >= 16);

        let (symoff, nsyms, stroff) = symtab_cmd.expect("LC_SYMTAB");
        let mut sym_sects: FxMap<String, u8> = FxMap::default();
        for i in 0..nsyms as usize {
            let so = symoff + i * 16;
            let strx = u32::from_le_bytes(bin[so..so + 4].try_into().unwrap()) as usize;
            let n_sect = bin[so + 5];
            let end = bin[stroff + strx..].iter().position(|&b| b == 0).unwrap();
            let name = std::str::from_utf8(&bin[stroff + strx..stroff + strx + end]).unwrap().to_string();
            sym_sects.insert(name, n_sect);
        }
        assert_eq!(sym_sects.get("_main"), Some(&1), "hot _main must have n_sect=1 (__text)");
        assert_eq!(sym_sects.get("_hot_with_lsda"), Some(&1), "hot _hot_with_lsda must have n_sect=1 (__text)");
        assert_eq!(sym_sects.get("_cold_hint_fn"), Some(&3), "cold fn must have n_sect=3 (__text_cold)");
        assert_eq!(
            sym_sects.get("_ZN12rustc_errors8DiagCtxt4emit17h0000000000000000E"),
            Some(&3),
            "cold diag fn must have n_sect=3 (__text_cold)"
        );

        // Live execution of the Mach-O binary calling `_strlen("concorde-w99")` via `__TEXT,__stubs`!
        let exe = std::env::temp_dir().join(format!("concorde_w99_stubs_split_{}", std::process::id()));
        std::fs::write(&exe, &bin).expect("write exe");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&exe, std::fs::Permissions::from_mode(0o755)).expect("chmod");
        }
        let status = std::process::Command::new(&exe).status().expect("run w99 split binary");
        let _ = std::fs::remove_file(&exe);
        assert_eq!(status.code(), Some(12), "bl __stubs -> _strlen(\"concorde-w99\") must return exit code 12");

        // Also verify ELF `.text.cold` section & `st_shndx` on x86_64!
        let mut mx = ModuleBuf::new(&ctx, Caps { ops: 8, funcs: 2, blocks: 1 }).expect("ModuleBuf x64");
        mx.n_funcs = 2;
        mx.entry_func = 0;
        mx.native_fns = vec![
            Some(NativeFn {
                words: Vec::new(),
                bytes: vec![0xB8, 0x00, 0x00, 0x00, 0x00, 0xC3], // mov eax, 0; ret
                relocs: Vec::new(),
                unwind: NativeUnwind { frame_bytes: 0, saved_gpr_mask: 0, saved_fpr_mask: 0, has_fp_lr: false, frameless: true },
                call_sites: Vec::new(),
            }),
            Some(NativeFn {
                words: Vec::new(),
                bytes: vec![0x0F, 0x0B], // ud2 (trap-only cold)
                relocs: Vec::new(),
                unwind: NativeUnwind { frame_bytes: 0, saved_gpr_mask: 0, saved_fpr_mask: 0, has_fp_lr: false, frameless: true },
                call_sites: Vec::new(),
            }),
        ];
        mx.names = vec!["main".into(), "cold_trap".into()];
        let d_ref = mx.add_data(&[0u8; 8], 8);
        mx.add_reloc(d_ref, RelocTarget::Func(crate::ir::FuncId(1)), 0);
        let (elf, _) = crate::elf::compile_bytes(&mut mx, crate::elf::ElfConfig::X86_64_LINUX_GNU).expect("elf x64");
        let shoff = u64::from_le_bytes(elf[40..48].try_into().unwrap()) as usize;
        let shentsize = u16::from_le_bytes(elf[58..60].try_into().unwrap()) as usize;
        let shnum = u16::from_le_bytes(elf[60..62].try_into().unwrap()) as usize;
        let shstrndx = u16::from_le_bytes(elf[62..64].try_into().unwrap()) as usize;
        let shstr_off = u64::from_le_bytes(elf[shoff + shstrndx * shentsize + 24..shoff + shstrndx * shentsize + 32].try_into().unwrap()) as usize;
        let mut sh_names: Vec<String> = Vec::with_capacity(shnum);
        for i in 0..shnum {
            let noff = u32::from_le_bytes(elf[shoff + i * shentsize..shoff + i * shentsize + 4].try_into().unwrap()) as usize;
            let end = elf[shstr_off + noff..].iter().position(|&b| b == 0).unwrap();
            sh_names.push(std::str::from_utf8(&elf[shstr_off + noff..shstr_off + noff + end]).unwrap().to_string());
        }
        assert!(sh_names.iter().any(|s| s == ".text"), "missing .text: {sh_names:?}");
        assert!(sh_names.iter().any(|s| s == ".text.cold"), "missing .text.cold: {sh_names:?}");
    }

    #[test]
    fn wave100_allocator_symbols_stay_hot_in_text_never_text_cold() {
        let ctx = MetalContext::host_only();
        // 3 functions: `_main` (hot), `_cold_caller` (`FN_HINT_COLD` calling `__rdl_dealloc`),
        // and `__RNvC7___rustc13___rdl_dealloc` (1-word `b _free` with NO hot callers!).
        // Even if only cold/no callers reach `__rdl_dealloc`, allocator symbols MUST stay in `__TEXT,__text`!
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 8, funcs: 3, blocks: 1 }).expect("ModuleBuf");
        m.n_funcs = 3;
        m.entry_func = 0;
        let imp_free = m.import("_free").0;
        let fn_main = NativeFn {
            words: vec![0xD280_0000, 0xD65F_03C0], // mov x0, #0; ret
            bytes: Vec::new(),
            relocs: Vec::new(),
            unwind: NativeUnwind { frame_bytes: 0, saved_gpr_mask: 0, saved_fpr_mask: 0, has_fp_lr: false, frameless: true },
            call_sites: Vec::new(),
        };
        let fn_cold = NativeFn {
            words: vec![0x1400_0000], // b __rdl_dealloc
            bytes: Vec::new(),
            relocs: vec![NativeReloc::CallFunc { word: 0, func: 2, is_tail: true }],
            unwind: NativeUnwind { frame_bytes: 0, saved_gpr_mask: 0, saved_fpr_mask: 0, has_fp_lr: false, frameless: true },
            call_sites: Vec::new(),
        };
        let fn_dealloc = NativeFn {
            words: vec![0x1400_0000], // b _free (1-word tail stub!)
            bytes: Vec::new(),
            relocs: vec![NativeReloc::CallExt { word: 0, import: imp_free, is_tail: true }],
            unwind: NativeUnwind { frame_bytes: 0, saved_gpr_mask: 0, saved_fpr_mask: 0, has_fp_lr: false, frameless: true },
            call_sites: Vec::new(),
        };
        m.native_fns = vec![Some(fn_main), Some(fn_cold), Some(fn_dealloc)];
        m.names = vec!["_main".into(), "_cold_caller".into(), "__RNvC7___rustc13___rdl_dealloc".into()];
        m.set_fn_hint(1, FN_HINT_COLD);
        let d_ref = m.add_data(&[0u8; 8], 8);
        m.add_reloc(d_ref, RelocTarget::Func(crate::ir::FuncId(1)), 0);

        let be = CpuBackend::new();
        let nlayout = plan_native_layout(&be, &m, false, None).expect("plan_native_layout");
        assert!(
            nlayout.fn_word_off[2] < nlayout.stub_start_word,
            "__rdl_dealloc must stay HOT in __TEXT,__text (< stub_start_word {}), got {}",
            nlayout.stub_start_word,
            nlayout.fn_word_off[2]
        );
        assert!(
            nlayout.fn_word_off[1] >= nlayout.cold_start_word,
            "_cold_caller must still land in __TEXT,__text_cold (>= {})",
            nlayout.cold_start_word
        );
    }

    #[test]
    fn wave101_bb_cold_tail_split_macho_exec_and_hot_helpers_stay_in_text() {
        let ctx = MetalContext::host_only();
        // 4 functions:
        //   0: `_main` (hot entry with `COLD_SPLIT_MARKER`: jumps hot->cold->`_strlen("concorde101")`->hot->ret 11!)
        //   1: `__RNvXCsaK2rQWaSNCi_10rustc_hashNtB2_8FxHasherNtNtC4core4hash6Hasher8write_u8` (hot, ICF-identical to fn 2!)
        //   2: `__RNvC12rustc_errors10DiagCtxt4tiny` (cold name, identical code to fn 1 -> ICF canonical MUST stay hot!)
        //   3: `__RINvMNtC9hashbrown3rawINtB3_8RawTablejE14reserve_rehashuE` (hot runtime rehash -> MUST stay in __text!)
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 8, funcs: 4, blocks: 1 }).expect("ModuleBuf");
        m.n_funcs = 4;
        m.entry_func = 0;
        let ro_str = m.add_rodata(b"concorde101\0", 8);
        let imp_strlen = m.import("_strlen").0;

        // `_main` layout:
        //   [0] stp x29, x30, [sp, #-16]!
        //   [1] mov x29, sp
        //   [2] b +4 (jumps to word 6, right after COLD_SPLIT_MARKER at word 5!)
        //   [3] ldp x29, x30, [sp], #16   <--- hot return target (word 3)
        //   [4] ret
        //   [5] COLD_SPLIT_MARKER (0xD503_23FF, stripped when split into __text_cold!)
        //   [6] adrp x0, ro_str           <--- cold tail word 0 (reloc RodataAddr word=6)
        //   [7] add x0, x0, #lo
        //   [8] bl _strlen                <--- cold tail word 2 (reloc CallExt word=8 -> __stubs!)
        //   [9] b -6 (jumps back to word 3: ldp x29, x30; ret!)
        let fn_main = NativeFn {
            words: vec![
                0xA9BF_7BFD,               // [0] stp x29, x30, [sp, #-16]!
                0x9100_03FD,               // [1] mov x29, sp
                0x1400_0004,               // [2] b +4 -> [6]
                0xA8C1_7BFD,               // [3] ldp x29, x30, [sp], #16
                0xD65F_03C0,               // [4] ret
                COLD_SPLIT_MARKER,         // [5] split marker
                0x9000_0000,               // [6] adrp x0, ro_str
                0x9100_0000,               // [7] add x0, x0, #lo
                0x9400_0000,               // [8] bl _strlen
                0x17FF_FFFA,               // [9] b -6 -> [3]
            ],
            bytes: Vec::new(),
            relocs: vec![
                NativeReloc::RodataAddr { word: 6, off: ro_str },
                NativeReloc::CallExt { word: 8, import: imp_strlen, is_tail: false },
            ],
            unwind: NativeUnwind { frame_bytes: 16, saved_gpr_mask: 0, saved_fpr_mask: 0, has_fp_lr: true, frameless: false },
            call_sites: Vec::new(),
        };
        let tiny_fn = NativeFn {
            words: vec![0xD280_00E0, 0xD65F_03C0], // mov x0, #7; ret
            bytes: Vec::new(),
            relocs: Vec::new(),
            unwind: NativeUnwind { frame_bytes: 0, saved_gpr_mask: 0, saved_fpr_mask: 0, has_fp_lr: false, frameless: true },
            call_sites: Vec::new(),
        };
        let rehash_fn = NativeFn {
            words: vec![0xD280_0120, 0xD65F_03C0], // mov x0, #9; ret
            bytes: Vec::new(),
            relocs: Vec::new(),
            unwind: NativeUnwind { frame_bytes: 0, saved_gpr_mask: 0, saved_fpr_mask: 0, has_fp_lr: false, frameless: true },
            call_sites: Vec::new(),
        };
        m.native_fns = vec![Some(fn_main), Some(tiny_fn.clone()), Some(tiny_fn), Some(rehash_fn)];
        m.names = vec![
            "_main".into(),
            "__RNvXCsaK2rQWaSNCi_10rustc_hashNtB2_8FxHasherNtNtC4core4hash6Hasher8write_u8".into(),
            "__RNvC12rustc_errors10DiagCtxt4tiny".into(),
            "__RINvMNtC9hashbrown3rawINtB3_8RawTablejE14reserve_rehashuE".into(),
        ];

        let be = CpuBackend::new();
        let nlayout = plan_native_layout_impl(&be, &m, false, None, true).expect("plan split");
        assert_eq!(nlayout.split_tails.len(), 1, "expected _main's cold tail to split out");
        assert_eq!(nlayout.fn_word_len[0], 5, "_main hot prefix must be exactly 5 words (marker stripped!)");
        assert_eq!(nlayout.split_tails[0].cold_word_len, 4, "_main cold tail must be 4 words in __text_cold");
        assert!(
            nlayout.split_tails[0].cold_word_off >= nlayout.cold_start_word,
            "cold tail must live inside __TEXT,__text_cold"
        );
        // Both hot `FxHasher::write_u8` (even when ICF-folded with `DiagCtxt`!) AND `reserve_rehash` MUST stay hot!
        assert!(nlayout.fn_word_off[1] < nlayout.stub_start_word, "FxHasher::write_u8 must stay in __text");
        assert!(nlayout.fn_word_off[3] < nlayout.stub_start_word, "reserve_rehash must stay in __text");

        // Compile and EXECUTE the real Mach-O binary natively on Apple Silicon!
        let (img_opt, _tm) = compile_native_macho(&be, &m, "w101_bb_split", Sink::Memory).expect("compile_native_macho");
        let bin = img_opt.unwrap().bytes().to_vec();
        let exe = std::env::temp_dir().join(format!("concorde_w101_bb_split_{}", std::process::id()));
        std::fs::write(&exe, &bin).expect("write exe");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&exe, std::fs::Permissions::from_mode(0o755)).expect("chmod");
        }
        let status = std::process::Command::new(&exe).status().expect("run w101 split binary");
        let _ = std::fs::remove_file(&exe);
        assert_eq!(status.code(), Some(11), "hot->cold->__stubs(_strlen(\"concorde101\"))->hot must exit 11!");
    }

    /// Wave 102 (`#2399` §3A & §3B):
    /// 1. Post-ICF C³ (`cluster_hot_order_c3`) places high-fan-in hot kernels (`intern_ty`) ahead of isolated
    ///    recursive visitors, chains hot caller->callee pairs (`check_expr -> check_pat`) adjacently, keeps
    ///    `_main` pinned at index 0, and ignores calls in split cold tails (`word > COLD_SPLIT_MARKER`).
    /// 2. `partition_hot_cold_order` reclaims `rustc_target4spec4json` AND small (`<= 32`-word) cold-only
    ///    non-core helpers into `__TEXT,__text_cold`, while keeping `10rustc_hash` helpers hot in `__TEXT,__text`!
    #[test]
    fn wave102_c3_post_icf_hot_clustering_and_cold_small_helper_reclaim() {
        let ctx = MetalContext::host_only();

        // Part 1: C³ post-ICF hot clustering.
        {
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 8, funcs: 12, blocks: 1 }).expect("ModuleBuf");
            m.n_funcs = 12;
            m.entry_func = 0;
            let mk_fn = |n_words: usize, relocs: Vec<NativeReloc>| -> Option<NativeFn> {
                let mut words = vec![0xD503_201F; n_words.saturating_sub(1)];
                words.push(0xD65F_03C0);
                Some(NativeFn {
                    words,
                    bytes: Vec::new(),
                    relocs,
                    unwind: NativeUnwind { frame_bytes: 0, saved_gpr_mask: 0, saved_fpr_mask: 0, has_fp_lr: false, frameless: true },
                    call_sites: Vec::new(),
                })
            };
            let call = |word: u32, func: u32| NativeReloc::CallFunc { word, func, is_tail: false };

            // fid 0: _main
            // fid 1 <-> 2: isolated recursive AST visitor (only 1 caller each)
            // fid 3: universal hot kernel `intern_ty` (called by fids 4..=10 -> in_deg = 7!)
            // fid 4 -> 5: tight hot caller->callee chain `check_expr -> check_pat` (3 hot call sites) + cold tail calling fid 11!
            // fid 11: cold-tail callee (only called AFTER COLD_SPLIT_MARKER in fid 4!)
            let mut f4 = mk_fn(16, vec![call(1, 5), call(2, 5), call(3, 5), call(4, 3), call(13, 11)]).unwrap();
            f4.words[11] = COLD_SPLIT_MARKER; // words 12..15 are split cold tail!
            m.native_fns = vec![
                mk_fn(10, vec![call(1, 4)]),                        // 0: _main
                mk_fn(20, vec![call(1, 2)]),                        // 1: visitor_a
                mk_fn(20, vec![call(1, 1)]),                        // 2: visitor_b
                mk_fn(16, vec![]),                                  // 3: intern_ty (hot kernel!)
                Some(f4),                                           // 4: check_expr (calls 5 x3, 3 x1; cold tail calls 11)
                mk_fn(16, vec![call(1, 3)]),                        // 5: check_pat
                mk_fn(16, vec![call(1, 3)]),                        // 6: caller_6
                mk_fn(16, vec![call(1, 3)]),                        // 7: caller_7
                mk_fn(16, vec![call(1, 3)]),                        // 8: caller_8
                mk_fn(16, vec![call(1, 3)]),                        // 9: caller_9
                mk_fn(16, vec![call(1, 3)]),                        // 10: caller_10
                mk_fn(16, vec![]),                                  // 11: cold_tail_callee (only called after COLD_SPLIT_MARKER)
            ];
            let alias_of = vec![u32::MAX; 12];
            // Deliberately place isolated visitors (1, 2) and cold_tail_callee (11) FIRST, and `intern_ty` (3) LAST!
            let mut hot_order = vec![0, 1, 2, 11, 4, 5, 6, 7, 8, 9, 10, 3];
            cluster_hot_order_c3(&m, &mut hot_order, &alias_of);

            assert_eq!(hot_order[0], 0, "_main must stay pinned at index 0: {hot_order:?}");
            let pos = |f: u32| hot_order.iter().position(|&x| x == f).unwrap();
            assert!(
                pos(3) < pos(1) && pos(3) < pos(2),
                "high-fan-in `intern_ty` (3) must outrank isolated recursive visitor (1, 2): {hot_order:?}"
            );
            assert_eq!(
                pos(5),
                pos(4) + 1,
                "hot callee `check_pat` (5) must chain immediately after dominant caller `check_expr` (4): {hot_order:?}"
            );
            assert!(
                pos(3) < pos(11),
                "cold-tail callee (11, called only after COLD_SPLIT_MARKER) must not outrank `intern_ty` (3): {hot_order:?}"
            );
        }

        // Part 2: `partition_hot_cold_order` reclaims `rustc_target4spec4json` AND tiny cold-only helpers while keeping `10rustc_hash` hot!
        {
            let n = 68usize;
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 8, funcs: n, blocks: 1 }).expect("ModuleBuf");
            m.n_funcs = n;
            m.entry_func = 0;
            let mk_tiny = |id: u32, relocs: Vec<NativeReloc>| -> Option<NativeFn> {
                Some(NativeFn {
                    words: vec![0xD280_0000 | ((id & 0xFFFF) << 5), 0xD65F_03C0],
                    bytes: Vec::new(),
                    relocs,
                    unwind: NativeUnwind { frame_bytes: 0, saved_gpr_mask: 0, saved_fpr_mask: 0, has_fp_lr: false, frameless: true },
                    call_sites: Vec::new(),
                })
            };
            m.native_fns = (0..n as u32).map(|i| mk_tiny(i, Vec::new())).collect();
            m.names = (0..n).map(|i| format!("hot_fn_{i}").into_boxed_str()).collect();
            m.names[0] = "_main".into();
            m.names[1] = "__RNvCs1234_12rustc_errors10DiagCtxt4emit".into();
            m.names[2] = "tiny_diag_subhelper".into(); // 2 words, called ONLY by cold fn 1 -> MUST move to cold!
            m.names[3] = "__RNvC10rustc_hash8FxHasher8write_u8".into(); // 2 words, generic core/hash -> MUST stay hot!
            m.names[4] = "__RNvNtNtC12rustc_target4spec4json6target".into(); // target spec JSON -> MUST move to cold!
            m.native_fns[1] = mk_tiny(
                1,
                vec![
                    NativeReloc::CallFunc { word: 0, func: 2, is_tail: false },
                    NativeReloc::CallFunc { word: 0, func: 3, is_tail: false },
                ],
            );
            let mut order: Vec<u32> = (0..n as u32).collect();
            let alias_of = vec![u32::MAX; n];
            let hot_count = partition_hot_cold_order(&m, None, &mut order, &alias_of);
            let hot_slice = &order[..hot_count];
            let cold_slice = &order[hot_count..];
            assert!(cold_slice.contains(&1), "DiagCtxt must be cold");
            assert!(cold_slice.contains(&2), "tiny cold-only non-core helper must be reclaimed into __text_cold");
            assert!(cold_slice.contains(&4), "rustc_target4spec4json must be in __text_cold");
            assert!(hot_slice.contains(&3), "10rustc_hash helper must remain hot in __text");
            assert!(hot_slice.contains(&0), "_main must remain hot in __text");
        }
    }

    #[test]
    fn wave123_ftlc6_whole_program_nounwind_skip_safety() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 8, funcs: 2, blocks: 1 }).expect("ModuleBuf");
        m.n_funcs = 2;
        m.entry_func = 0;
        m.set_personality(crate::ir::FuncId(1));
        let mk_leaf = || {
            Some(NativeFn {
                words: vec![0xD280_0000, 0xD65F_03C0],
                bytes: Vec::new(),
                relocs: Vec::new(),
                unwind: NativeUnwind { frame_bytes: 0, saved_gpr_mask: 0, saved_fpr_mask: 0, has_fp_lr: false, frameless: true },
                call_sites: Vec::new(),
            })
        };
        m.native_fns = vec![mk_leaf(), mk_leaf()];
        m.names = vec!["_main".into(), "_eh_pers".into()];

        let be = CpuBackend::new();
        let nlayout = plan_native_layout_impl(&be, &m, false, None, true).expect("plan");
        assert!(can_skip_whole_program_unwind(&m, &nlayout), "pure nounwind native exe must skip __unwind_info");

        let (img_opt, _) = compile_native_macho(&be, &m, "w123_nounwind", Sink::Memory).expect("compile");
        let bin = img_opt.unwrap().bytes().to_vec();
        assert!(
            !bin.windows(b"__unwind_info".len()).any(|w| w == b"__unwind_info"),
            "provably nounwind executable must omit __unwind_info section"
        );

        // Adding an unwind import (`_Unwind_Resume`) MUST re-enable `__unwind_info`!
        let _ = m.import("__Unwind_Resume");
        assert!(!can_skip_whole_program_unwind(&m, &nlayout), "_Unwind_Resume import must preserve __unwind_info");
        let (img_opt2, _) = compile_native_macho(&be, &m, "w123_unwind", Sink::Memory).expect("compile2");
        let bin2 = img_opt2.unwrap().bytes().to_vec();
        assert!(
            bin2.windows(b"__unwind_info".len()).any(|w| w == b"__unwind_info"),
            "executable importing _Unwind_Resume must emit __unwind_info"
        );
    }

    #[test]
    fn wave133_pgo_hot_ribbon_preserved_ahead_of_c3_and_protected_from_text_cold() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 8, funcs: 6, blocks: 1 }).expect("ModuleBuf");
        m.n_funcs = 6;
        m.entry_func = 0;
        let mk_leaf = || {
            Some(NativeFn {
                words: vec![0xD280_0000, 0xD65F_03C0],
                bytes: Vec::new(),
                relocs: Vec::new(),
                unwind: NativeUnwind {
                    frame_bytes: 0,
                    saved_gpr_mask: 0,
                    saved_fpr_mask: 0,
                    has_fp_lr: false,
                    frameless: true,
                },
                call_sites: Vec::new(),
            })
        };
        m.native_fns = (0..6).map(|_| mk_leaf()).collect();
        // 1: cold-looking `drop_in_place` marked `FN_HINT_PGO_HOT` directly.
        // 2: `RawTable::reserve_rehash` with `FN_HINT_COLD`, aliased by `5` which is `FN_HINT_PGO_HOT`.
        // 3: genuinely cold `DiagCtxt::emit` (not PGO-hot).
        // 4: unprofiled warm helper.
        m.names = vec![
            "_main".into(),
            "__RNvC_4core3ptr13drop_in_place".into(),
            "__RNvC_9hashbrown8RawTable14reserve_rehash".into(),
            "__RNvC_13rustc_errors8DiagCtxt4emit".into(),
            "__RNvC_4warm6helper".into(),
            "__RNvC_3pgo11alias_entry".into(),
        ];
        m.set_fn_hint(1, FN_HINT_PGO_HOT);
        m.set_fn_hint(2, FN_HINT_COLD);
        m.set_fn_hint(5, FN_HINT_PGO_HOT);
        let mut alias_of = vec![u32::MAX; 6];
        alias_of[5] = 2; // ICF folded PGO-hot `5` into `2`.

        // Stage-4 PGO ExtTSP order places `[2, 1]` before `_main`/`4`/`3`.
        let mut order = vec![0u32, 4, 2, 1, 3];
        let hc = partition_hot_cold_order(&m, None, &mut order, &alias_of);
        let hot = &order[..hc];
        let cold = &order[hc..];
        assert!(hot.contains(&1), "PGO-hot drop_in_place must remain in __TEXT,__text");
        assert!(hot.contains(&2), "ICF canonical of PGO-hot alias must remain in __TEXT,__text");
        assert!(cold.contains(&3), "unprofiled DiagCtxt must move to __TEXT,__text_cold");

        let pgo_n = preserve_pgo_hot_ribbon(&m, &mut order[..hc], &alias_of);
        assert_eq!(pgo_n, 2, "exactly 2 PGO-hot canonicals expected");
        assert_eq!(&order[..pgo_n], &[2, 1], "exact Stage-4 PGO Hot-Ribbon order must be preserved");
        assert_eq!(&order[pgo_n..hc], &[0, 4], "unprofiled hot tail follows the PGO ribbon");
    }

    #[test]
    fn wave136_native_reloc_slab_cpu_matches_apply_one_all_kinds() {
        let pool = concorde_cpu::shared_pool();
        let mut l = [0u64; N_LAYOUT];
        l[LF_TEXT_VM as usize] = 0x1_0000_4000;
        l[LF_RODATA_VM as usize] = 0x1_0004_0000;
        l[LF_GOT_VM as usize] = 0x1_0008_0000;
        l[LF_DATA_VM as usize] = 0x1_000C_0000;
        l[LF_TVARS_REL as usize] = 0x120;

        let fn_word_off = vec![0u32, 100, 500];
        let mut veneer_map = FxMap::default();
        veneer_map.insert((0u32, 2u32), 42u32);
        let mut ext_stub_map = FxMap::default();
        ext_stub_map.insert((0u32, 3u32), 80u32);

        // Build a synthetic function word buffer with instructions for every ARM64 NativeReloc kind.
        let template: Vec<u32> = vec![
            0x9400_0000, // 0: bl (CallFunc direct -> fn 1)
            0x1400_0000, // 1: b  (CallFunc via veneer -> fn 2)
            0x9400_0000, // 2: bl (CallExt via stub -> import 3)
            0x9000_0010, // 3: adrp x16 (CallExt GOT -> import 5)
            0xF940_0210, // 4: ldr x16, [x16]
            0x9000_0001, // 5: adrp x1 (ExtDataGot -> import 7)
            0xF940_0021, // 6: ldr x1, [x1]
            0x9000_0002, // 7: adrp x2 (FuncAddr -> fn 1)
            0x9100_0042, // 8: add x2, x2, #0
            0x9000_0003, // 9: adrp x3 (RodataAddr -> off 0x345)
            0x9100_0063, // 10: add x3, x3, #0
            0x9000_0004, // 11: adrp x4 (DataAddr -> off 0x678)
            0x9100_0084, // 12: add x4, x4, #0
            0x9000_0000, // 13: adrp x0 (DarwinTlv -> tlv 2)
            0x9100_0000, // 14: add x0, x0, #0
            0, 0, 0, 0,  // 15..19: ElfLocalExec small (< 16 MiB)
            0, 0, 0, 0,  // 19..23: ElfLocalExec large (>= 16 MiB)
            0x9000_0000, // 23: adrp x0 (ElfTlsDesc)
            0xF940_0001, // 24: ldr x1, [x0]
            0x9100_0000, // 25: add x0, x0, #0
        ];

        // 1. Darwin Mach-O relocs (words 0..15).
        let darwin_relocs = vec![
            NativeReloc::CallFunc { word: 0, func: 1, is_tail: false },
            NativeReloc::CallFunc { word: 1, func: 2, is_tail: true },
            NativeReloc::CallExt { word: 2, import: 3, is_tail: false },
            NativeReloc::CallExt { word: 3, import: 5, is_tail: false },
            NativeReloc::ExtDataGot { word: 5, import: 7 },
            NativeReloc::FuncAddr { word: 7, func: 1 },
            NativeReloc::RodataAddr { word: 9, off: 0x345 },
            NativeReloc::DataAddr { word: 11, off: 0x678 },
            NativeReloc::TlsAddr { word: 13, tlv: 2 },
        ];
        let mut ref_darwin = template[..15].to_vec();
        let mut slab_darwin = template[..15].to_vec();
        let mut recs = Vec::new();
        for &r in &darwin_relocs {
            apply_one_native_reloc(
                r, 0, l[LF_TEXT_VM as usize], 0, &fn_word_off, &veneer_map, &ext_stub_map,
                &l, None, NativeTlsMode::DarwinTlv, &mut ref_darwin,
            )
            .expect("ref darwin");
            let w = reloc_word_of(r).unwrap() as usize;
            recs.push(
                lower_native_reloc_to_slab(
                    r, 0, 0, template[w], 0, &fn_word_off, &veneer_map, &ext_stub_map,
                    &l, None, NativeTlsMode::DarwinTlv,
                )
                .expect("slab lower darwin"),
            );
        }
        apply_native_text_reloc_slab_cpu(pool, &recs, l[LF_TEXT_VM as usize], &mut slab_darwin)
            .expect("slab apply darwin");
        assert_eq!(slab_darwin, ref_darwin, "Darwin reloc slab must match apply_one_native_reloc bit-for-bit!");

        // 2. ELF Local-Exec TLS (small + >= 16 MiB).
        let tpoffs = [0x1234u32, 0x0234_5678u32];
        let mut ref_le = template.clone();
        let mut slab_le = template.clone();
        let le_relocs = [
            NativeReloc::Arm64TlsLocalExec { word: 15, tlv: 0 },
            NativeReloc::Arm64TlsLocalExec { word: 19, tlv: 1 },
        ];
        let mut le_recs = Vec::new();
        for &r in &le_relocs {
            apply_one_native_reloc(
                r, 0, l[LF_TEXT_VM as usize], 0, &fn_word_off, &veneer_map, &ext_stub_map,
                &l, None, NativeTlsMode::ElfLocalExec(&tpoffs), &mut ref_le,
            )
            .expect("ref le");
            le_recs.push(
                lower_native_reloc_to_slab(
                    r, 0, 0, 0, 0, &fn_word_off, &veneer_map, &ext_stub_map,
                    &l, None, NativeTlsMode::ElfLocalExec(&tpoffs),
                )
                .expect("lower le"),
            );
        }
        apply_native_text_reloc_slab_cpu(pool, &le_recs, l[LF_TEXT_VM as usize], &mut slab_le).expect("apply le");
        assert_eq!(slab_le, ref_le, "ELF Local-Exec reloc slab must match bit-for-bit!");

        // 3. ELF .so TLSDESC (3-word adrp+ldr+add).
        let slots = [Some(4usize)];
        let mut ref_td = template.clone();
        let mut slab_td = template.clone();
        let r_td = NativeReloc::Arm64TlsDescGot { word: 23, tlv: 0 };
        apply_one_native_reloc(
            r_td, 0, l[LF_TEXT_VM as usize], 0, &fn_word_off, &veneer_map, &ext_stub_map,
            &l, None, NativeTlsMode::ElfTlsDesc(&slots), &mut ref_td,
        )
        .expect("ref td");
        let rec_td = lower_native_reloc_to_slab(
            r_td, 0, 0, template[23], 0, &fn_word_off, &veneer_map, &ext_stub_map,
            &l, None, NativeTlsMode::ElfTlsDesc(&slots),
        )
        .expect("lower td");
        apply_native_text_reloc_slab_cpu(pool, &[rec_td], l[LF_TEXT_VM as usize], &mut slab_td).expect("apply td");
        assert_eq!(slab_td, ref_td, "ELF TLSDESC reloc slab must match bit-for-bit!");
    }

    #[test]
    fn wave136_compact_unwind_slab_cpu_matches_build_native_unwind_multi_page() {
        let ctx = MetalContext::host_only();
        let n_funcs = 1_250usize; // spans 3 second-level regular pages (511 + 511 + 228)!
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 8, funcs: n_funcs, blocks: 1 }).expect("ModuleBuf");
        m.n_funcs = n_funcs;
        m.entry_func = 0;
        m.personality = Some((crate::ir::FuncId(0), 0));
        m.native_fns = (0..n_funcs)
            .map(|i| {
                let frameless = (i % 3) == 0;
                let unwind = NativeUnwind {
                    frame_bytes: if frameless { ((i % 16) as u32) * 16 } else { 32 },
                    saved_gpr_mask: if frameless { 0 } else { (1u16 << (i % 10)) | 1 },
                    saved_fpr_mask: if (i % 5) == 0 && !frameless { 0b0011_0011 } else { 0 },
                    has_fp_lr: !frameless,
                    frameless,
                };
                // Verify `CompactUnwindInput::from_native().encode_cpu()` == `NativeUnwind::compact_unwind_encoding()`.
                let has_lsda = (i % 37) == 5;
                assert_eq!(
                    CompactUnwindInput::from_native(0, unwind, has_lsda).encode_cpu(),
                    unwind.compact_unwind_encoding(has_lsda),
                    "encode_cpu mismatch at fn {i}"
                );
                let call_sites = if has_lsda {
                    vec![NativeCallSite { call_word: 0, lpad_word: 1, is_catch: (i % 2) == 0 }]
                } else {
                    Vec::new()
                };
                Some(NativeFn {
                    words: vec![0xD280_0000, 0xD65F_03C0],
                    bytes: Vec::new(),
                    relocs: Vec::new(),
                    unwind,
                    call_sites,
                })
            })
            .collect();
        let be = CpuBackend::new().dead_strip(false);
        let nlayout = plan_native_layout(&be, &m, false, None).expect("layout");
        let ubase = 0x40u32;
        let text_off = 0x4000u32;
        let ro_off = 0x8000u32;

        let uplan_ref = build_native_unwind(&be, &m, None, &nlayout, ubase, 0).expect("ref");
        let (uplan_slab, slab_opt) = build_native_unwind_with_slab(&be, &m, None, &nlayout, ubase, 0).expect("slab");
        let slab = slab_opt.expect("expected deferred compact unwind pages slab");
        assert!(
            uplan_slab.recs.len() + slab.entries.len() == uplan_ref.recs.len(),
            "slab mode must eliminate all {} second-level R_ABS records!",
            slab.entries.len()
        );
        assert_eq!(uplan_slab.bytes.len(), uplan_ref.bytes.len());
        assert_eq!(uplan_slab.info_len, uplan_ref.info_len);

        let mut l = [0u64; N_LAYOUT];
        l[LF_TEXT_OFF as usize] = text_off as u64;
        l[LF_RO_OFF as usize] = ro_off as u64;
        let img_len = ro_off as usize + ubase as usize + uplan_ref.bytes.len() + 16;

        let mut out_ref = vec![0u32; img_len.div_ceil(4)];
        let mut out_slab = vec![0u32; img_len.div_ceil(4)];
        unsafe {
            let ref_b = std::slice::from_raw_parts_mut(out_ref.as_mut_ptr() as *mut u8, img_len);
            let sl_b = std::slice::from_raw_parts_mut(out_slab.as_mut_ptr() as *mut u8, img_len);
            let dst0 = ro_off as usize + ubase as usize;
            ref_b[dst0..dst0 + uplan_ref.bytes.len()].copy_from_slice(&uplan_ref.bytes);
            sl_b[dst0..dst0 + uplan_slab.bytes.len()].copy_from_slice(&uplan_slab.bytes);
        }
        crate::unwind::apply(&uplan_ref.recs, |w| w, &l, out_ref.as_mut_ptr() as *mut u8);
        let pages_w0 = (ro_off as usize + slab.pages_off_in_ro as usize) >> 2;
        let pages_nw = compact_unwind_slab_words(slab.entries.len());
        emit_compact_unwind_slab_cpu(be.pool, &slab.entries, text_off, &mut out_slab[pages_w0..pages_w0 + pages_nw]);
        crate::unwind::apply(&uplan_slab.recs, |w| w, &l, out_slab.as_mut_ptr() as *mut u8);
        assert_eq!(out_slab, out_ref, "deferred compact unwind slab output must match reference byte-for-byte!");
    }
}
