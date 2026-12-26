//! Pillar 2 (`I-04a`, `I-05a`, `I-05b`) Information-Theoretic Data Layout Optimization for `concorde-layout`.
//!
//! 1. **I-04a — Zero-Bloat Hot/Cold Cache-Line Struct Field Reordering**:
//!    Reorders non-`#[repr(C)]`/`#[repr(Rust)]` struct, tuple, and closure fields to pack hot fields
//!    (`.tag`, `.kind`, `.flags`, pointers, lengths) into cache line 0 (`0..64 B`) and push cold fields
//!    (`.span`, `.debug`, `.name`, `.err`, `.diag`, large cold sub-aggregates) toward the tail — strictly
//!    gated on **zero size bloat**, **identical alignment**, and **non-decreasing niche availability**.
//!
//! 2. **I-05a — Multi-Niche Edge Candidate Selection for Enums**:
//!    Extends `rustc`'s single-`largest_niche` / single-last-largest-variant niche packer to test EVERY
//!    valid initialized niche (including secondary edge niches inside struct payloads, never padding or
//!    `UnsafeCell`) across ALL largest-size variants and BOTH start/end niche biases — shrinking real
//!    nested-struct enums (e.g. `24 B -> 16 B`) while emitting standard `TagEncoding::Niche` (zero
//!    lowering ABI changes!).
//!
//! 3. **I-05b — Shannon Entropy Analyzer & Closed-World Pointer-Tagging Planner (`LowAlignBits` / `Arm64Tbi`)**:
//!    Computes exact information-theoretic entropy bounds vs actual layout bytes and verifies airtight
//!    soundness certificates (`ClosedWorldCert`) for packing multi-pointer `repr(Rust)` enums
//!    (`Result<&T, &U>`, `Either<Box<A>, Box<B>>`, AST/HIR pointer enums) from `16 B -> 8 B` (`Scalar`).

use crate::abi::*;
use crate::calc::{NicheBias, StructKind, finish_univariant, univariant};
use crate::calc_enum::Input;
use crate::data::*;
use crate::repr::*;
use std::cmp::Reverse;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Snapshot of Pillar 2 layout optimization telemetry (`CONCORDE_LAYOUT_STATS=1`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct LayoutOptStats {
    /// Number of `repr(Rust)` structs where `I-04a` improved cache-line-0 hot/cold placement.
    pub structs_reordered: usize,
    /// Total hot bytes newly placed inside cache line 0 (`0..cache_line_bytes`).
    pub hot_bytes_promoted_cl0: usize,
    /// Total cold bytes newly evicted past cache line 0.
    pub cold_bytes_evicted_cl0: usize,
    /// Number of `repr(Rust)` enums shrunk strictly smaller than `rustc 1.99.1` by `I-05a`.
    pub enums_shrunk_multi_niche: usize,
    /// Total bytes saved across enums shrunk by `I-05a`.
    pub enum_bytes_saved_multi_niche: usize,
    /// Number of `repr(Rust)` multi-pointer enums structurally eligible for `I-05b` `16B -> 8B` low-bit tagging.
    pub ptr_tag_eligible_enums: usize,
    /// Number of certified `repr(Rust)` enums actually compressed `16B -> 8B` via `TagEncoding::LowBitPtr`.
    pub enums_ptr_tagged: usize,
    /// Total bytes saved across certified `repr(Rust)` enums compressed by `I-05b` `TagEncoding::LowBitPtr`.
    pub enum_bytes_saved_ptr_tag: usize,
    /// Wave 119: Number of certified `repr(Rust)` enums skipped by `PtrTagPolicy::HighRoi` (low-ROI 2-variant `16B`
    /// `ScalarPair` enums whose untag-mask tax exceeds register-transfer savings).
    pub ptr_tag_skipped_low_roi: usize,
}

static STAT_STRUCTS_REORDERED: AtomicUsize = AtomicUsize::new(0);
static STAT_HOT_PROMOTED: AtomicUsize = AtomicUsize::new(0);
static STAT_COLD_EVICTED: AtomicUsize = AtomicUsize::new(0);
static STAT_ENUMS_SHRUNK: AtomicUsize = AtomicUsize::new(0);
static STAT_ENUM_BYTES_SAVED: AtomicUsize = AtomicUsize::new(0);
static STAT_PTR_TAG_ELIGIBLE: AtomicUsize = AtomicUsize::new(0);
static STAT_ENUMS_PTR_TAGGED: AtomicUsize = AtomicUsize::new(0);
static STAT_ENUM_BYTES_SAVED_PTR_TAG: AtomicUsize = AtomicUsize::new(0);
static STAT_PTR_TAG_SKIPPED_LOW_ROI: AtomicUsize = AtomicUsize::new(0);

/// Returns a snapshot of global Pillar 2 layout optimization statistics.
pub fn layout_opt_stats() -> LayoutOptStats {
    LayoutOptStats {
        structs_reordered: STAT_STRUCTS_REORDERED.load(Ordering::Relaxed),
        hot_bytes_promoted_cl0: STAT_HOT_PROMOTED.load(Ordering::Relaxed),
        cold_bytes_evicted_cl0: STAT_COLD_EVICTED.load(Ordering::Relaxed),
        enums_shrunk_multi_niche: STAT_ENUMS_SHRUNK.load(Ordering::Relaxed),
        enum_bytes_saved_multi_niche: STAT_ENUM_BYTES_SAVED.load(Ordering::Relaxed),
        ptr_tag_eligible_enums: STAT_PTR_TAG_ELIGIBLE.load(Ordering::Relaxed),
        enums_ptr_tagged: STAT_ENUMS_PTR_TAGGED.load(Ordering::Relaxed),
        enum_bytes_saved_ptr_tag: STAT_ENUM_BYTES_SAVED_PTR_TAG.load(Ordering::Relaxed),
        ptr_tag_skipped_low_roi: STAT_PTR_TAG_SKIPPED_LOW_ROI.load(Ordering::Relaxed),
    }
}

/// Resets global Pillar 2 layout optimization counters (for tests / per-crate measurement).
pub fn reset_layout_opt_stats() {
    STAT_STRUCTS_REORDERED.store(0, Ordering::Relaxed);
    STAT_HOT_PROMOTED.store(0, Ordering::Relaxed);
    STAT_COLD_EVICTED.store(0, Ordering::Relaxed);
    STAT_ENUMS_SHRUNK.store(0, Ordering::Relaxed);
    STAT_ENUM_BYTES_SAVED.store(0, Ordering::Relaxed);
    STAT_PTR_TAG_ELIGIBLE.store(0, Ordering::Relaxed);
    STAT_ENUMS_PTR_TAGGED.store(0, Ordering::Relaxed);
    STAT_ENUM_BYTES_SAVED_PTR_TAG.store(0, Ordering::Relaxed);
    STAT_PTR_TAG_SKIPPED_LOW_ROI.store(0, Ordering::Relaxed);
}

#[inline]
pub(crate) fn record_enum_ptr_tagged(bytes_saved: u64) {
    STAT_ENUMS_PTR_TAGGED.fetch_add(1, Ordering::Relaxed);
    STAT_ENUM_BYTES_SAVED_PTR_TAG.fetch_add(bytes_saved as usize, Ordering::Relaxed);
}

#[inline]
pub(crate) fn record_ptr_tag_skipped_low_roi() {
    STAT_PTR_TAG_SKIPPED_LOW_ROI.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(crate) fn record_enum_multi_niche_win(bytes_saved: u64) {
    if bytes_saved > 0 {
        STAT_ENUMS_SHRUNK.fetch_add(1, Ordering::Relaxed);
        STAT_ENUM_BYTES_SAVED.fetch_add(bytes_saved as usize, Ordering::Relaxed);
    }
}

#[inline]
pub(crate) fn record_ptr_tag_eligible() {
    STAT_PTR_TAG_ELIGIBLE.fetch_add(1, Ordering::Relaxed);
}

/// Prints a compact Pillar 2 layout summary to stderr when `CONCORDE_LAYOUT_STATS=1` is set.
pub fn print_layout_opt_stats_if_env() {
    if std::env::var_os("CONCORDE_LAYOUT_STATS").is_some() {
        let s = layout_opt_stats();
        eprintln!(
            "[concorde-layout] hot_cold_structs={} (+{}B hot CL0, -{}B cold CL0) multi_niche_enums={} (-{}B) ptr_tagged={} (-{}B, skipped_low_roi={}) ptr_tag_eligible={}",
            s.structs_reordered,
            s.hot_bytes_promoted_cl0,
            s.cold_bytes_evicted_cl0,
            s.enums_shrunk_multi_niche,
            s.enum_bytes_saved_multi_niche,
            s.enums_ptr_tagged,
            s.enum_bytes_saved_ptr_tag,
            s.ptr_tag_skipped_low_roi,
            s.ptr_tag_eligible_enums
        );
    }
}

/// Target architecture profile for pointer-tagging soundness checks (`I-05b`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum LayoutTarget {
    /// Apple Silicon macOS (`aarch64-apple-darwin`, TBI enabled on standard `arm64`, 128 B L1D line).
    Arm64Macos,
    /// Apple Silicon `arm64e` (PAC uses high pointer bits — TBI tagging disallowed without PAC stripping).
    Arm64ePac,
    /// Generic Linux ARM64 (`aarch64-unknown-linux-*`, `TCR_EL1.TBI0 = 1`, 64 B L1D line).
    Arm64Linux,
    /// x86_64 Linux or macOS/Rosetta (canonical 48-bit addresses; NO hardware TBI, low-align bits only).
    X86_64,
}

impl LayoutTarget {
    /// Whether hardware Top-Byte-Ignore (`bits 56..63`) is guaranteed safe on loads/stores.
    #[inline]
    pub const fn supports_tbi(self) -> bool {
        matches!(self, LayoutTarget::Arm64Macos | LayoutTarget::Arm64Linux)
    }
}

/// Wave 119: Cost-aware filtering policy for `I-05b` low-bit pointer-tagged enum compression (`CONCORDE_PTR_TAG_ENUM`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum PtrTagPolicy {
    /// Compress every certified multi-pointer enum (`>= 2` pointer variants, `size > 8 B`).
    #[default]
    All,
    /// Cost-aware high-ROI mode (`CONCORDE_PTR_TAG_ENUM=high_roi`):
    /// - Compresses `>= 3` inhabited-variant enums (`GenericArgKind`, `Option<Result<&T, &U>>`, AST/HIR enums —
    ///   cutting working set 2×–3× and preserving outer `Option<E>` at `8 B`!),
    /// - AND any enum with `original_size > 16 B` (`24 B+ -> 8 B`, eliminating `sret` stack-return ABI!),
    /// - Skips bare 2-variant `16 B` `ScalarPair` enums (e.g. register-only `Result<&T, &U>`) whose per-access
    ///   untag-mask tax (`and ptr, ~1`) outweighs their register-transfer benefit!
    HighRoi,
}

impl PtrTagPolicy {
    /// Parses a `CONCORDE_PTR_TAG_ENUM` string value into `Option<PtrTagPolicy>`.
    pub fn parse_env_value(val: &str) -> Option<Self> {
        let s = val.trim();
        if s.is_empty() || s.eq_ignore_ascii_case("0") || s.eq_ignore_ascii_case("false") || s.eq_ignore_ascii_case("off")
        {
            None
        } else if s.eq_ignore_ascii_case("high_roi")
            || s.eq_ignore_ascii_case("high-roi")
            || s.eq_ignore_ascii_case("roi")
            || s == "3"
            || s == "3+"
        {
            Some(PtrTagPolicy::HighRoi)
        } else {
            Some(PtrTagPolicy::All)
        }
    }

    /// Reads `CONCORDE_PTR_TAG_ENUM` from the environment.
    pub fn from_env() -> Option<Self> {
        let v = std::env::var("CONCORDE_PTR_TAG_ENUM").ok()?;
        Self::parse_env_value(&v)
    }

    /// Process-cached check for `CONCORDE_PTR_TAG_ENUM=high_roi` (zero per-ADT env overhead).
    #[inline]
    pub(crate) fn env_is_high_roi() -> bool {
        static CACHE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *CACHE.get_or_init(|| Self::from_env() == Some(PtrTagPolicy::HighRoi))
    }

    /// Wave 126: Process-cached check for explicit disable (`CONCORDE_PTR_TAG_ENUM=0|false|off`).
    #[inline]
    pub(crate) fn env_explicitly_disabled() -> bool {
        static CACHE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *CACHE.get_or_init(|| {
            std::env::var("CONCORDE_PTR_TAG_ENUM")
                .ok()
                .is_some_and(|v| Self::parse_env_value(&v).is_none())
        })
    }
}

/// Configuration for layout optimizations when [`LayoutPolicy::Optimized`] is active.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct OptimizeConfig {
    /// `I-04a`: Reorder `repr(Rust)` struct fields by `FieldHeat` to maximize hot bytes in cache line 0
    /// without ever increasing struct size, alignment, or degrading `largest_niche`.
    pub hot_cold_reordering: bool,
    /// `I-05a`: Search all initialized niches (including secondary edge niches) across all tied-largest
    /// variants when niche-packing `repr(Rust)` enums.
    pub multi_niche_enum: bool,
    /// `I-05b`: Compress certified closed-world non-ref-borrowed multi-pointer `repr(Rust)` enums from
    /// `16 B -> 8 B` using portable [`TagEncoding::LowBitPtr`] (requires `TyCx::ptr_tag_cert` to return `Some`).
    pub low_bit_ptr_tagging: bool,
    /// Wave 119: Cost-aware ROI filter applied when `low_bit_ptr_tagging` is enabled (`All` vs `HighRoi`).
    pub ptr_tag_policy: PtrTagPolicy,
    /// Target L1D cache-line size (bytes) used for hot-prefix placement (default `64`, which fits both
    /// 64 B x86_64/ARM64 and 128 B Apple Silicon cache lines).
    pub cache_line_bytes: u64,
}

impl Default for OptimizeConfig {
    fn default() -> Self {
        Self {
            hot_cold_reordering: true,
            multi_niche_enum: true,
            low_bit_ptr_tagging: false,
            ptr_tag_policy: PtrTagPolicy::All,
            cache_line_bytes: 64,
        }
    }
}

/// Layout policy for [`crate::LayoutCx`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum LayoutPolicy {
    /// Bit-exact `rustc 1.99.1` algorithm (required by `tests/fed.rs` and `tests/toy.rs` oracle checks).
    #[default]
    RustcExact,
    /// Proven-sound Pillar 2 layout optimizations (`I-04a` hot/cold reordering + `I-05a` multi-niche packing).
    Optimized(OptimizeConfig),
}

impl LayoutPolicy {
    /// Reads `CONCORDE_LAYOUT_OPT`: `"1"` or `"true"` enables [`LayoutPolicy::Optimized`], else [`LayoutPolicy::RustcExact`].
    pub fn from_env() -> Self {
        match std::env::var("CONCORDE_LAYOUT_OPT").ok().as_deref() {
            Some("1" | "true" | "TRUE" | "yes") => LayoutPolicy::Optimized(OptimizeConfig::default()),
            _ => LayoutPolicy::RustcExact,
        }
    }

    #[inline]
    pub const fn opt_config(self) -> Option<OptimizeConfig> {
        match self {
            LayoutPolicy::RustcExact => None,
            LayoutPolicy::Optimized(cfg) => Some(cfg),
        }
    }
}

/// Access-frequency heat tier of a struct field (`Hot < Normal < Cold`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum FieldHeat {
    Hot = 0,
    #[default]
    Normal = 1,
    Cold = 2,
}

/// Classifies a Rust field identifier into [`FieldHeat`] using compiler/systems naming conventions.
pub fn classify_field_name(name: &str) -> FieldHeat {
    let lower = name.trim_start_matches('_');
    // Cold diagnostic, source-location, debug, and error-payload fields.
    if matches!(
        lower,
        "span"
            | "lo"
            | "hi"
            | "source_info"
            | "source_span"
            | "debug"
            | "debug_info"
            | "diag"
            | "diagnostic"
            | "err"
            | "error"
            | "msg"
            | "message"
            | "name"
            | "path"
            | "file"
            | "line"
            | "col"
            | "column"
            | "loc"
            | "location"
            | "doc"
            | "docs"
            | "comment"
            | "hint"
            | "help"
            | "note"
            | "label"
            | "trace"
            | "backtrace"
            | "dump"
            | "desc"
            | "description"
            | "reason"
            | "ctxt"
            | "expn"
            | "lint"
            | "suggestion"
            | "blame"
            | "cause"
            | "obligation_cause"
            | "attrs"
            | "attr"
            | "doc_comment"
            | "vis_span"
            | "ident_span"
            | "generics"
            | "where_clause"
            | "hygiene"
            | "syntax_context"
            | "meta"
            | "metadata"
    ) || lower.ends_with("_span")
        || lower.ends_with("_debug")
        || lower.ends_with("_diag")
        || lower.ends_with("_err")
        || lower.ends_with("_error")
        || lower.ends_with("_name")
        || lower.ends_with("_path")
        || lower.ends_with("_msg")
        || lower.starts_with("debug_")
        || lower.starts_with("diag_")
        || lower.starts_with("orig_")
        || lower.starts_with("cold_")
    {
        return FieldHeat::Cold;
    }

    // Hot dispatch tags, flags, pointers, lengths, indices, hashes, and links.
    if matches!(
        lower,
        "tag"
            | "kind"
            | "flags"
            | "flag"
            | "bits"
            | "state"
            | "disc"
            | "discr"
            | "ptr"
            | "buf"
            | "data"
            | "len"
            | "cap"
            | "capacity"
            | "count"
            | "size"
            | "hash"
            | "key"
            | "id"
            | "idx"
            | "index"
            | "head"
            | "tail"
            | "next"
            | "prev"
            | "val"
            | "value"
            | "ty"
            | "op"
            | "code"
            | "mask"
            | "pos"
            | "off"
            | "offset"
            | "cursor"
            | "status"
            | "def_id"
            | "hir_id"
            | "local_id"
            | "substs"
            | "args"
            | "predicate"
            | "param_env"
            | "recursion_depth"
            | "node_id"
            | "owner"
            | "owner_id"
            | "local_def_id"
            | "trait_ref"
            | "self_ty"
            | "mir"
            | "bb"
            | "block"
            | "stmt"
            | "expr"
            | "pat"
            | "lhs"
            | "rhs"
            | "target"
            | "callee"
            | "symbol"
            | "sym"
            | "ident"
    ) || lower.starts_with("is_")
        || lower.starts_with("has_")
        || lower.starts_with("num_")
        || lower.starts_with("hot_")
        || lower.ends_with("_tag")
        || lower.ends_with("_kind")
        || lower.ends_with("_flags")
        || lower.ends_with("_len")
        || lower.ends_with("_ptr")
        || lower.ends_with("_id")
        || lower.ends_with("_idx")
    {
        return FieldHeat::Hot;
    }

    FieldHeat::Normal
}

/// Wave 131: Zero-allocation inline heat buffer for structs with `<= 16` fields (99.5% of Rust structs).
enum HeatBuf {
    Inline([FieldHeat; 16], usize),
    Heap(Vec<FieldHeat>),
}

impl HeatBuf {
    #[inline]
    fn as_slice(&self) -> &[FieldHeat] {
        match self {
            HeatBuf::Inline(arr, n) => &arr[..*n],
            HeatBuf::Heap(v) => v.as_slice(),
        }
    }
}

#[inline]
fn compute_heats_inline(
    fields: &[L],
    named: Option<&[FieldHeat]>,
    is_prefixed: bool,
    base_size: u64,
    cache_line: u64,
) -> HeatBuf {
    let n = fields.len();
    let use_named = named.filter(|nh| nh.len() == n);
    let has_explicit = use_named.is_some_and(|nh| nh.iter().any(|&h| h != FieldHeat::Normal));
    let structural_active = if is_prefixed {
        // Wave 132: Lower prefixed tagged-enum threshold from 48B -> 32B so 32B/40B `rustc` AST/HIR/TyKind
        // variants containing a 24B `String`/`Vec`/`SmallVec` + hot `<= 8B` scalar pack `(tag, hot_field)` at
        // `[0..16)` (single 16B `ldp`!) with zero bloat.
        base_size >= 32
    } else {
        fields.iter().map(|f| f.size).fold(0u64, u64::saturating_add) > cache_line
    };
    let structural_of = |f: &L| -> FieldHeat {
        if !structural_active || f.is_zst() {
            FieldHeat::Normal
        } else if is_prefixed {
            if f.size >= 24 && matches!(f.backend_repr, BackendRepr::Memory { sized: true }) {
                FieldHeat::Cold
            } else if f.size <= 8 && matches!(f.backend_repr, BackendRepr::Scalar(_)) {
                FieldHeat::Hot
            } else {
                FieldHeat::Normal
            }
        } else if f.size >= 32 && matches!(f.backend_repr, BackendRepr::Memory { sized: true }) {
            FieldHeat::Cold
        } else if f.size <= 8 && matches!(f.backend_repr, BackendRepr::Scalar(_)) {
            FieldHeat::Hot
        } else {
            FieldHeat::Normal
        }
    };
    let merged_at = |i: usize| -> FieldHeat {
        let struc = structural_of(&fields[i]);
        match use_named {
            Some(nh) => {
                let explicit = nh[i];
                if explicit != FieldHeat::Normal {
                    explicit
                } else if has_explicit {
                    if struc == FieldHeat::Cold { FieldHeat::Cold } else { FieldHeat::Normal }
                } else {
                    struc
                }
            }
            None => struc,
        }
    };
    if n <= 16 {
        let mut arr = [FieldHeat::Normal; 16];
        for (i, slot) in arr.iter_mut().enumerate().take(n) {
            *slot = merged_at(i);
        }
        HeatBuf::Inline(arr, n)
    } else {
        HeatBuf::Heap((0..n).map(merged_at).collect())
    }
}

/// Structural heat fallback for tagged enum variants (`StructKind::Prefixed`): activates once the variant
/// reaches `>= 48B` (e.g. Nushell `Value` 48B / `rustc` `Expr`/`TyKind` 48–128B variants) so hot tag-adjacent
/// `<= 8B` scalars pack immediately after the discriminant while `>= 24B` `Memory` aggregates move to the tail.
#[allow(dead_code)]
fn infer_prefixed_variant_heat(fields: &[L], base_size: u64) -> Vec<FieldHeat> {
    if base_size < 48 {
        return vec![FieldHeat::Normal; fields.len()];
    }
    fields
        .iter()
        .map(|f| {
            if f.is_zst() {
                FieldHeat::Normal
            } else if f.size >= 24 && matches!(f.backend_repr, BackendRepr::Memory { sized: true }) {
                FieldHeat::Cold
            } else if f.size <= 8 && matches!(f.backend_repr, BackendRepr::Scalar(_)) {
                FieldHeat::Hot
            } else {
                FieldHeat::Normal
            }
        })
        .collect()
}

fn first_non_zst_align(l: &Layout, fields: &[L]) -> u64 {
    for fi in l.fields.index_by_increasing_offset() {
        let f = &fields[fi];
        if !f.is_1zst() {
            return f.align;
        }
    }
    256
}

/// Structural heat fallback when field names or MIR profiles are unavailable (e.g. tuples, closures, or
/// deserialized `AdtTable`s). Only activates on structs whose raw field sum exceeds `cache_line`.
pub fn infer_structural_heat(fields: &[L], cache_line: u64) -> Vec<FieldHeat> {
    let raw_bytes: u64 = fields.iter().map(|f| f.size).fold(0u64, u64::saturating_add);
    if raw_bytes <= cache_line {
        return vec![FieldHeat::Normal; fields.len()];
    }
    fields
        .iter()
        .map(|f| {
            if f.is_zst() {
                FieldHeat::Normal
            } else if f.size >= 32 && matches!(f.backend_repr, BackendRepr::Memory { sized: true }) {
                // Large cold sub-aggregates / inline buffers should not evict compact hot scalars from CL0.
                FieldHeat::Cold
            } else if f.size <= 8 && matches!(f.backend_repr, BackendRepr::Scalar(_)) {
                // Compact scalars (tags, flags, bools, indices, thin pointers) belong in CL0.
                FieldHeat::Hot
            } else {
                FieldHeat::Normal
            }
        })
        .collect()
}

/// Merges explicit named/profiled heat hints with structural heat hints.
///
/// When explicit `Hot`/`Cold` field hints are present, preserves `FieldHeat::Normal` scalars as `Normal`
/// (instead of promoting every `<= 8B` scalar to `Hot` and drowning out true hot fields like `kind`/`flags`/`def_id`!),
/// while still allowing structural demotion of large `>= 32B` `Memory` buffers from `Normal -> Cold`.
pub fn merge_heats(named: Option<&[FieldHeat]>, structural: &[FieldHeat]) -> Vec<FieldHeat> {
    match named {
        Some(n) if n.len() == structural.len() => {
            let has_explicit = n.iter().any(|&h| h != FieldHeat::Normal);
            n.iter()
                .zip(structural.iter())
                .map(|(&explicit, &struc)| {
                    if explicit != FieldHeat::Normal {
                        explicit
                    } else if has_explicit {
                        if struc == FieldHeat::Cold { FieldHeat::Cold } else { FieldHeat::Normal }
                    } else {
                        struc
                    }
                })
                .collect()
        }
        _ => structural.to_vec(),
    }
}

/// Returns `(hot_bytes_in_cl0, cold_bytes_in_cl0)` for a layout's field offsets.
pub fn cache_line_score(offsets: &[u64], fields: &[L], heats: &[FieldHeat], cache_line: u64) -> (u64, u64) {
    let mut hot_in = 0u64;
    let mut cold_in = 0u64;
    for ((&off, f), &h) in offsets.iter().zip(fields.iter()).zip(heats.iter()) {
        if f.size == 0 || off >= cache_line {
            continue;
        }
        let in_cl0 = (off + f.size).min(cache_line) - off;
        match h {
            FieldHeat::Hot => hot_in += in_cl0,
            FieldHeat::Cold => cold_in += in_cl0,
            FieldHeat::Normal => {}
        }
    }
    (hot_in, cold_in)
}

/// Maximum end byte offset across all non-ZST `FieldHeat::Hot` fields (`0` if none).
/// Minimizing `hot_span_end` on 48B–128B structs clusters hot fields tightly at `[0..hot_span_end)`,
/// cutting 2-cache-line straddles in `Vec<T>` arrays and boosting ARM64 `ldp` load-pair adjacency!
fn hot_span_end(offsets: &[u64], fields: &[L], heats: &[FieldHeat]) -> u64 {
    let mut max_end = 0u64;
    for ((&off, f), &h) in offsets.iter().zip(fields.iter()).zip(heats.iter()) {
        if f.size > 0 && h == FieldHeat::Hot {
            max_end = max_end.max(off + f.size);
        }
    }
    max_end
}

/// Wave 117 greedy hole-filling Hot-first order for 48B–128B+ structs:
/// places `Hot` fields first (descending align), filling any alignment padding gap before the next
/// higher-aligned field using remaining `Normal` (then `Cold`) fields that fit with zero wasted bytes,
/// then packs remaining `Normal` and finally `Cold` at the tail!
fn greedy_hot_hole_fill_order(fields: &[L], heats: &[FieldHeat], end: usize, pack: Option<u64>) -> Vec<u32> {
    let align_up = |off: u64, a: u64| off.saturating_add(a - 1) & !(a - 1);
    let mut rem: Vec<u32> = (0..end as u32).collect();
    // Primary preference: Hot -> Normal -> Cold, descending effective align, descending size.
    let eff_align = |x: u32| -> u64 {
        let a = fields[x as usize].align.max(1);
        pack.map_or(a, |p| a.min(p))
    };
    rem.sort_by_key(|&x| {
        let f = &fields[x as usize];
        let navail = f.largest_niche.map_or(0, |n| n.available());
        (heats[x as usize], Reverse(eff_align(x)), Reverse(navail), Reverse(f.size))
    });

    let mut order = Vec::with_capacity(fields.len());
    let mut cur_off = 0u64;
    while !rem.is_empty() {
        let next = rem[0];
        let na = eff_align(next);
        let aligned = align_up(cur_off, na);
        if aligned > cur_off {
            // Wave 117 + Wave 129: Fill the alignment gap `[cur_off..aligned)` with the best remaining field
            // (`coff + cf.size <= aligned`), preferring Hot -> Normal -> Cold, smallest pad waste, largest size!
            // Unlocks zero-bloat CL0 hot packing on 64–128B structs with `align 16` (`u128`/`Fingerprint`) fields!
            if let Some(pos) = rem
                .iter()
                .enumerate()
                .skip(1)
                .filter_map(|(idx, &cand)| {
                    let cf = &fields[cand as usize];
                    if cf.size == 0 {
                        return None;
                    }
                    let ca = eff_align(cand);
                    let coff = align_up(cur_off, ca);
                    let end_off = coff.checked_add(cf.size)?;
                    (end_off <= aligned).then_some((idx, heats[cand as usize], coff - cur_off, Reverse(cf.size)))
                })
                .min_by_key(|&(_, h, pad, rsz)| (h, pad, rsz))
                .map(|(idx, _, _, _)| idx)
            {
                let filler = rem.remove(pos);
                order.push(filler);
                let ca = eff_align(filler);
                cur_off = align_up(cur_off, ca) + fields[filler as usize].size;
                continue;
            }
        }
        let picked = rem.remove(0);
        order.push(picked);
        cur_off = align_up(cur_off, eff_align(picked)) + fields[picked as usize].size;
    }
    for x in end..fields.len() {
        order.push(x as u32);
    }
    order
}

fn alignment_group_key(l: &L, pack: Option<u64>, max_field_align: u64, largest_niche_size: u128, bias: NicheBias) -> u64 {
    if let Some(pack) = pack {
        return l.align.min(pack);
    }
    let (align, size) = (l.align, l.size);
    let niche_size = l.largest_niche.map(|n| n.available()).unwrap_or(0);
    let size_as_align = align.max(size).trailing_zeros();
    let r = if largest_niche_size > 0 {
        match bias {
            NicheBias::Start => max_field_align.trailing_zeros().min(size_as_align),
            NicheBias::End if niche_size == largest_niche_size => align.trailing_zeros(),
            NicheBias::End => size_as_align,
        }
    } else {
        size_as_align
    };
    r as u64
}

fn niche_score(l: &Layout) -> u128 {
    l.largest_niche.map_or(0, |n| n.available())
}

/// Wave 125: Distance of `largest_niche` from the nearer struct boundary (`0` = flush at start or tail!).
/// Minimizing `niche_edge_dist` on 32–96B structs maximizes the contiguous payload window for non-splittable
/// sibling variants in outer enums (e.g. shrinking `enum Outer { A(Inner64), B(Struct56) }` from `72B -> 64B`!).
fn niche_edge_dist(l: &Layout) -> u64 {
    match l.largest_niche {
        Some(n) => {
            let end = n.offset.saturating_add(n.value.size());
            n.offset.min(l.size.saturating_sub(end))
        }
        None => u64::MAX,
    }
}

/// Wave 128: ARM64 `ldp`-pair alignment & zero-internal-padding score for compact 16–32B structs.
/// Returns `(aligned16_8b_pairs, aligned8_4b_or_8b_pairs, u32::MAX - internal_pad_bytes)`:
/// - Maximizes 16B-aligned contiguous `(off % 16 == 0, off + 8)` 8-byte pairs (`ldp x0, x1, [base, #0/#16]`!),
/// - Maximizes 8B-aligned contiguous 8B/4B pairs (`ldp x`/`ldp w`!),
/// - Consolidates any padding bytes to the struct tail instead of fragmenting fields internally!
fn ldp_pair_score(offs: &[u64], fields: &[L]) -> (u32, u32, u32) {
    let mut placed: Vec<(u64, u64)> = offs
        .iter()
        .zip(fields.iter())
        .filter(|&(_, f)| f.size > 0)
        .map(|(&o, f)| (o, f.size))
        .collect();
    if placed.len() <= 1 {
        return (0, 0, u32::MAX);
    }
    placed.sort_unstable_by_key(|&(o, _)| o);
    let mut aligned16_8b = 0u32;
    let mut aligned8_pairs = 0u32;
    let mut internal_pad = 0u32;
    for w in placed.windows(2) {
        let (o0, s0) = w[0];
        let (o1, s1) = w[1];
        let end0 = o0.saturating_add(s0);
        if o1 > end0 {
            internal_pad = internal_pad.saturating_add((o1 - end0).min(u32::MAX as u64) as u32);
        }
        if s0 == 8 && s1 == 8 && o1 == end0 {
            if o0 % 16 == 0 {
                aligned16_8b += 1;
            }
            if o0 % 8 == 0 {
                aligned8_pairs += 1;
            }
        } else if s0 == 4 && s1 == 4 && o1 == end0 && o0 % 8 == 0 {
            aligned8_pairs += 1;
        }
    }
    (aligned16_8b, aligned8_pairs, u32::MAX - internal_pad)
}

fn abi_rank(abi: BackendRepr) -> u8 {
    match abi {
        BackendRepr::Scalar(_) => 3,
        BackendRepr::ScalarPair { .. } => 2,
        BackendRepr::SimdVector { .. } => 2,
        BackendRepr::Memory { .. } => 1,
    }
}

fn candidate_offsets(l: &Layout) -> &[u64] {
    match &l.fields {
        FieldsShape::Arbitrary { offsets, .. } => offsets,
        _ => &[],
    }
}

/// `I-04a`: Zero-bloat Hot/Cold cache-line-aware `univariant` layout.
///
/// Guarantees:
/// - `result.size <= rustc_base.size` (ZERO memory bloat)
/// - `result.align == rustc_base.align`
/// - `result.largest_niche.available() >= rustc_base.largest_niche.available()`
/// - `abi_rank(result.backend_repr) >= abi_rank(rustc_base.backend_repr)`
#[inline(never)]
pub fn univariant_hot_cold(
    fields: &[L],
    repr: &Repr,
    kind: StructKind,
    named_heats: Option<&[FieldHeat]>,
    cfg: OptimizeConfig,
) -> R<Layout> {
    let base = univariant(fields, repr, kind)?;
    if !cfg.hot_cold_reordering || repr.inhibit_struct_field_reordering() || fields.len() <= 1 {
        return Ok(base);
    }
    let end = if kind == StructKind::MaybeUnsized { fields.len().saturating_sub(1) } else { fields.len() };
    if end <= 1 {
        return Ok(base);
    }

    let is_prefixed = matches!(kind, StructKind::Prefixed(..));
    // Wave 132: Zero-allocation fast-exit for `< 32B` tagged enum variants (structural heat is all `Normal`,
    // `can_improve_niche_edge` and `score_ldp_pairs` are both false).
    if is_prefixed && base.size < 32 && named_heats.is_none() {
        return Ok(base);
    }
    let heat_buf = compute_heats_inline(fields, named_heats, is_prefixed, base.size, cfg.cache_line_bytes);
    let heats = heat_buf.as_slice();
    let has_heat_contrast = heats[..end].iter().any(|&h| h != heats[0]);
    let can_improve_niche_edge = base.size <= cfg.cache_line_bytes
        && base.largest_niche.is_some_and(|n| n.offset > 0)
        && !is_prefixed;
    // Wave 132: Widen ARM64 `ldp`-pair scoring from `16..=32B` -> `16..=48B`, closing the `40B` crack for `rustc`
    // `Obligation`, `PathSegment`, `FieldPat`, and `TokenTree` structs!
    let score_ldp_pairs = (16..=48).contains(&base.size) && base.align >= 4 && !is_prefixed;
    if !has_heat_contrast && !can_improve_niche_edge && !score_ldp_pairs {
        return Ok(base);
    }

    let excluding_tail = &fields[..end];
    let max_field_align = excluding_tail.iter().map(|f| f.align).max().unwrap_or(1);
    let largest_niche_size = excluding_tail.iter().filter_map(|f| f.largest_niche).map(|n| n.available()).max().unwrap_or(0);
    let base_score = cache_line_score(candidate_offsets(&base), fields, heats, cfg.cache_line_bytes);
    let base_hot_span = hot_span_end(candidate_offsets(&base), fields, heats);
    let base_niche = niche_score(&base);
    let base_abi = abi_rank(base.backend_repr);
    let base_first_align = if is_prefixed { first_non_zst_align(&base, fields) } else { 0 };
    // Wave 132: Also score hot-prefix clustering on `> 32B` (`40B+`) structs with named/prefixed heat contrast
    // (preserving 16B-aligned `[0, 8]` `ldp x, x` priority on `<= 32B` structs)!
    let score_hot_span = (base.size >= 48 || (base.size > 32 && has_heat_contrast)) && base_hot_span > 0;

    let mut best = base.clone();
    let mut best_score = base_score;
    let mut best_hot_span = base_hot_span;
    let mut best_niche_dist = niche_edge_dist(&base);
    let mut best_ldp = if score_ldp_pairs { ldp_pair_score(candidate_offsets(&base), fields) } else { (0, 0, 0) };

    let mut consider = |cand: Layout| {
        if cand.size > base.size || cand.align != base.align {
            return;
        }
        if is_prefixed && first_non_zst_align(&cand, fields) < base_first_align {
            return;
        }
        if niche_score(&cand) < base_niche || abi_rank(cand.backend_repr) < base_abi {
            return;
        }
        let offs = candidate_offsets(&cand);
        let sc = cache_line_score(offs, fields, heats, cfg.cache_line_bytes);
        let hspan = hot_span_end(offs, fields, heats);
        let ndist = niche_edge_dist(&cand);
        let ldp = if score_ldp_pairs { ldp_pair_score(offs, fields) } else { (0, 0, 0) };
        let strictly_smaller = cand.size < best.size;
        let same_size_better_cl0 = cand.size == best.size
            && (sc.0 > best_score.0
                || (sc.0 == best_score.0 && sc.1 < best_score.1)
                || (score_hot_span && sc == best_score && hspan < best_hot_span)
                || (sc == best_score && (!score_hot_span || hspan == best_hot_span) && ndist < best_niche_dist)
                || (score_ldp_pairs
                    && sc == best_score
                    && (!score_hot_span || hspan == best_hot_span)
                    && ndist == best_niche_dist
                    && ldp > best_ldp));
        if strictly_smaller || same_size_better_cl0 {
            best = cand;
            best_score = sc;
            best_hot_span = hspan;
            best_niche_dist = ndist;
            best_ldp = ldp;
        }
    };

    // Wave 131: 2-field exact fast-path — only 2 permutations exist (`[0, 1]` and `[1, 0]`), so test the single
    // non-baseline swap directly instead of running 6 candidate-generation loops × 2 niche biases!
    if end == 2 {
        let mut swapped: Vec<u32> = (0..fields.len() as u32).collect();
        if let FieldsShape::Arbitrary { in_memory_order, .. } = &base.fields
            && in_memory_order.len() >= 2
        {
            swapped[0] = in_memory_order[1];
            swapped[1] = in_memory_order[0];
        } else {
            swapped.swap(0, 1);
        }
        if let Ok(cand) = finish_univariant(fields, repr, kind, swapped, NicheBias::Start) {
            consider(cand);
        }
        return Ok(if best.fields != base.fields {
            let promoted_hot = best_score.0.saturating_sub(base_score.0);
            let evicted_cold = base_score.1.saturating_sub(best_score.1);
            if promoted_hot > 0 || evicted_cold > 0 || best_hot_span < base_hot_span {
                STAT_STRUCTS_REORDERED.fetch_add(1, Ordering::Relaxed);
                STAT_HOT_PROMOTED.fetch_add(promoted_hot as usize, Ordering::Relaxed);
                STAT_COLD_EVICTED.fetch_add(evicted_cold as usize, Ordering::Relaxed);
            }
            best
        } else {
            base
        });
    }

    // Candidate 1 (for both Start and End niche biases): same alignment/niche tiers as rustc,
    // breaking ties by `FieldHeat` (Hot -> Normal -> Cold). Guaranteed zero padding increase!
    for bias in [NicheBias::Start, NicheBias::End] {
        let mut order: Vec<u32> = (0..fields.len() as u32).collect();
        match kind {
            StructKind::AlwaysSized | StructKind::MaybeUnsized => {
                order[..end].sort_by_key(|&x| {
                    let f = &fields[x as usize];
                    let niche_size = f.largest_niche.map_or(0, |n| n.available());
                    let niche_size_key = match bias {
                        NicheBias::Start => !niche_size,
                        NicheBias::End => niche_size,
                    };
                    let inner_niche_offset_key = match bias {
                        NicheBias::Start => f.largest_niche.map_or(0, |n| n.offset),
                        NicheBias::End => f.largest_niche.map_or(0, |n| !(f.size - n.value.size() - n.offset)),
                    };
                    (
                        Reverse(alignment_group_key(f, repr.pack, max_field_align, largest_niche_size, bias)),
                        niche_size_key,
                        inner_niche_offset_key,
                        heats[x as usize],
                    )
                });
            }
            StructKind::Prefixed(..) => {
                order[..end].sort_by_key(|&x| {
                    let f = &fields[x as usize];
                    (
                        alignment_group_key(f, repr.pack, max_field_align, largest_niche_size, bias),
                        heats[x as usize],
                        f.largest_niche.map_or(0, |n| n.available()),
                    )
                });
            }
        }
        if let Ok(cand) = finish_univariant(fields, repr, kind, order, bias) {
            consider(cand);
        }
    }

    // Candidate 2 (Hot-Prefix Cache-Line-0 & Half-Line Clustering for 32B–128B+ structs):
    // Try partitioning `(Hot, Normal, Cold)` AND greedy alignment-hole-filling Hot-first packing!
    // Accepted ONLY when zero size bloat and non-degraded niche hold.
    if (base.size >= 48 || (base.size > 32 && named_heats.is_some() && has_heat_contrast))
        && !matches!(kind, StructKind::Prefixed(..))
    {
        // Variant 2a: Hot(desc align, niche-first) -> Normal(desc align) -> Cold(desc align)
        let mut order_a: Vec<u32> = (0..fields.len() as u32).collect();
        order_a[..end].sort_by_key(|&x| {
            let f = &fields[x as usize];
            let navail = f.largest_niche.map_or(0, |n| n.available());
            (heats[x as usize], Reverse(f.align), Reverse(navail), Reverse(f.size))
        });
        if let Ok(cand) = finish_univariant(fields, repr, kind, order_a, NicheBias::Start) {
            consider(cand);
        }

        // Variant 2b: Same, but sort smaller hot fields ascending inside a bucket to fill alignment gaps
        // after 8B hot pointers without pushing hot fields past byte 64.
        let mut order_b: Vec<u32> = (0..fields.len() as u32).collect();
        order_b[..end].sort_by_key(|&x| {
            let f = &fields[x as usize];
            let navail = f.largest_niche.map_or(0, |n| n.available());
            (heats[x as usize], Reverse(f.align), Reverse(navail), f.size)
        });
        if let Ok(cand) = finish_univariant(fields, repr, kind, order_b, NicheBias::Start) {
            consider(cand);
        }

        // Variant 2c: Keep Cold fields strictly at tail while packing Hot+Normal together by descending align
        // (eliminates any padding between Hot 1B flags and Normal 8B pointers while STILL pushing Cold past CL0!).
        let mut order_c: Vec<u32> = (0..fields.len() as u32).collect();
        order_c[..end].sort_by_key(|&x| {
            let f = &fields[x as usize];
            let is_cold = heats[x as usize] == FieldHeat::Cold;
            let navail = f.largest_niche.map_or(0, |n| n.available());
            (is_cold, Reverse(f.align), heats[x as usize], Reverse(navail), Reverse(f.size))
        });
        if let Ok(cand) = finish_univariant(fields, repr, kind, order_c, NicheBias::Start) {
            consider(cand);
        }

        // Variant 2d (Wave 117): Greedy hole-filling Hot-first packing — fills alignment gaps between Hot and
        // Normal fields with smaller remaining Normal/Cold fields so 48B–128B mixed-alignment structs keep
        // 100% of Hot fields clustered at `[0..hot_span)` with ZERO size bloat!
        let order_d = greedy_hot_hole_fill_order(fields, heats, end, repr.pack);
        if let Ok(cand) = finish_univariant(fields, repr, kind, order_d, NicheBias::Start) {
            consider(cand);
        }
    }
    // Candidate 3 (Wave 128 — 16..=32B ARM64 `ldp`-pair alignment & zero-internal-padding consolidation):
    // Places 8B fields consecutively at 16B-aligned `[0, 8]` / `[16, 24]` (`ldp x, x`), then 4B pairs on 8B
    // boundaries (`ldp w, w`), consolidating any trailing padding cleanly to the tail without degrading niches!
    if score_ldp_pairs {
        let mut order_ldp: Vec<u32> = (0..fields.len() as u32).collect();
        order_ldp[..end].sort_by_key(|&x| {
            let f = &fields[x as usize];
            let navail = f.largest_niche.map_or(0, |n| n.available());
            (Reverse(f.align), Reverse(f.size), heats[x as usize], Reverse(navail))
        });
        if let Ok(cand) = finish_univariant(fields, repr, kind, order_ldp, NicheBias::End) {
            consider(cand);
        }
    }
    drop(consider);

    // Wave 114: For compact niche-bearing structs (`<= cache_line_bytes`), also test placing the
    // largest-niche field at offset `0` with remaining fields packed ascending by alignment
    // (`[niche, small_asc..., big_asc...]`)! When zero-bloat & non-degraded CL0/ABI hold, pulling
    // a `bool`/`u8` niche from mid-struct (e.g. offset 10) to offset 0 lets enclosing multi-variant
    // enums (like `Enum { A(S), B(u32, u32, u32) }`) pack from `24B -> 16B`!
    if base.size <= cfg.cache_line_bytes
        && base_niche > 0
        && !matches!(kind, StructKind::Prefixed(..))
        && best.largest_niche.is_some_and(|n| n.offset > 0)
    {
        for (fi, f) in excluding_tail.iter().enumerate() {
            let Some(fniche) = f.largest_niche else { continue };
            // Only pull 1-byte niches (`bool`/`u8` enum) to offset 0: pulling a 4B/8B niche (`char`/`&T`) to 0
            // would trap any secondary 1B niche in the middle of the struct and hurt outer enum packing!
            if fniche.value.size() != 1 || fniche.available() < base_niche {
                continue;
            }
            let mut order: Vec<u32> = (0..fields.len() as u32).filter(|&x| x as usize != fi).collect();
            let rem_end = if kind == StructKind::MaybeUnsized { order.len().saturating_sub(1) } else { order.len() };
            order[..rem_end].sort_by_key(|&x| (fields[x as usize].align, heats[x as usize], fields[x as usize].size));
            order.insert(0, fi as u32);
            if let Ok(cand) = finish_univariant(fields, repr, kind, order, NicheBias::Start)
                && cand.size <= best.size
                && cand.align == base.align
                && niche_score(&cand) >= base_niche
                && abi_rank(cand.backend_repr) >= base_abi
                && let Some(cand_off) = cand.largest_niche.map(|n| n.offset)
                && cand_off < best.largest_niche.map_or(u64::MAX, |n| n.offset)
            {
                let sc = cache_line_score(candidate_offsets(&cand), fields, &heats, cfg.cache_line_bytes);
                if sc.0 >= best_score.0 && sc.1 <= best_score.1 {
                    best = cand;
                    best_score = sc;
                }
            }
        }
    }

    if best_score.0 > base_score.0
        || best_score.1 < base_score.1
        || (score_hot_span && best_hot_span < base_hot_span)
    {
        STAT_STRUCTS_REORDERED.fetch_add(1, Ordering::Relaxed);
        STAT_HOT_PROMOTED.fetch_add(best_score.0.saturating_sub(base_score.0) as usize, Ordering::Relaxed);
        STAT_COLD_EVICTED.fetch_add(base_score.1.saturating_sub(best_score.1) as usize, Ordering::Relaxed);
    }

    Ok(best)
}

/// An initialized niche candidate discovered at a specific byte offset inside a variant.
/// Must NEVER come from uninitialized padding or `UnsafeCell`/`UnsafePinned`/`Union`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CandidateNiche {
    pub niche: Niche,
}

/// Wave 121 (`I-05a`): Packs a secondary variant's fields into the two free byte intervals `[0..niche_offset)`
/// and `[niche_offset + niche_size .. enum_size)` around an untagged variant's niche (prefix, suffix, OR interior!).
///
/// Soundness invariants verified explicitly before returning `Some`:
/// - Every non-ZST field `f` has `off % f.align == 0` and `off + f.size <= enum_size`.
/// - Every non-ZST field's full `f.size` (including nested struct tail padding) is strictly disjoint from
///   `[niche_offset .. niche_offset + niche_size)` and from every other non-ZST field of the variant.
fn pack_secondary_variant_around_niche(
    fields: &[L],
    niche_offset: u64,
    niche_size: u64,
    enum_size: u64,
    enum_align: u64,
) -> Option<VariantLayout> {
    if fields.is_empty() {
        return None;
    }
    let niche_end = niche_offset.checked_add(niche_size)?;
    if niche_end > enum_size {
        return None;
    }
    let mut order: Vec<usize> = (0..fields.len()).collect();
    // Sort non-ZST fields by descending alignment, then descending size (minimizes alignment holes!).
    order.sort_by_key(|&i| (fields[i].is_zst(), Reverse(fields[i].align), Reverse(fields[i].size)));

    let mut offsets = vec![0u64; fields.len()];
    let mut cur_pre = 0u64;
    let mut cur_post = niche_end;
    let mut placed_spans: Vec<(u64, u64)> = Vec::with_capacity(fields.len());

    for &fi in &order {
        let f = &fields[fi];
        if f.align > enum_align {
            return None;
        }
        if f.is_zst() {
            // Place ZST at a valid aligned offset inside `[0..enum_size]`.
            offsets[fi] = 0;
            continue;
        }
        let a_pre = align_to(cur_pre, f.align);
        if a_pre.checked_add(f.size).is_some_and(|e| e <= niche_offset) {
            offsets[fi] = a_pre;
            cur_pre = a_pre + f.size;
            placed_spans.push((a_pre, cur_pre));
            continue;
        }
        let a_post = align_to(cur_post, f.align);
        if a_post.checked_add(f.size).is_some_and(|e| e <= enum_size) {
            offsets[fi] = a_post;
            cur_post = a_post + f.size;
            placed_spans.push((a_post, cur_post));
            continue;
        }
        return None;
    }

    // Defensive pairwise & niche-disjointness proof check.
    placed_spans.sort_unstable();
    for w in placed_spans.windows(2) {
        if w[0].1 > w[1].0 {
            return None;
        }
    }
    for (fi, f) in fields.iter().enumerate() {
        if !f.is_zst() {
            let o = offsets[fi];
            if o % f.align != 0 || o + f.size > enum_size || (o < niche_end && o + f.size > niche_offset) {
                return None;
            }
        }
    }

    let mut in_mem: Vec<u32> = (0..fields.len() as u32).collect();
    in_mem.sort_by_key(|&i| offsets[i as usize]);
    let uninhabited = fields.iter().any(|f| f.uninhabited);
    let max_end = placed_spans.iter().map(|&(_, e)| e).max().unwrap_or(0);
    Some(VariantLayout {
        size: max_end,
        backend_repr: BackendRepr::Memory { sized: true },
        field_offsets: offsets,
        fields_in_memory_order: in_mem,
        largest_niche: None,
        uninhabited,
    })
}

/// `I-05a`: Multi-niche edge candidate enum packing.
///
/// Tests EVERY valid initialized niche (`extra_niches[v]` + direct field `largest_niche`s + variant `largest_niche`)
/// across EVERY tied-largest variant, emitting standard `TagEncoding::Niche` (100% compatible with existing
/// `concorde-lower/src/adt.rs`!).
pub fn niche_filling_multi(
    i: &Input,
    extra_niches: &[Vec<Niche>],
    _cfg: OptimizeConfig,
) -> Option<Layout> {
    let (repr, variants) = (i.repr, i.variants);
    if repr.inhibit_enum_layout_opt() || variants.len() < 2 {
        return None;
    }
    let absent = |fields: &[L]| fields.iter().any(|f| f.uninhabited) && fields.iter().all(|f| f.is_1zst());

    let mut align = AGGREGATE_ALIGN;
    let mut max_repr_align = repr.align;
    let mut unadjusted_abi_align = align;
    let mut aligns = Vec::with_capacity(variants.len());
    let mut base_vls = Vec::with_capacity(variants.len());
    for v in variants {
        let st = univariant(v, repr, StructKind::AlwaysSized).ok()?;
        aligns.push(st.align);
        align = align.max(st.align);
        max_repr_align = max_repr_align.max(st.max_repr_align);
        unadjusted_abi_align = unadjusted_abi_align.max(st.unadjusted_abi_align);
        base_vls.push(VariantLayout::from_layout(st));
    }

    let max_size = base_vls.iter().map(|v| v.size).max()?;
    let size = align_to(max_size, align);

    let mut best: Option<Layout> = None;

    // Try every variant that attains `max_size` (not just the last maximum!), AND Wave 125: also try smaller
    // niche-bearing variants (`base_vls[untagged].size < max_size`) by anchoring their niche field flush at the
    // enum tail `[size - f.size .. size)` so larger niche-free variants with trailing padding fit cleanly in
    // `[0 .. niche_off)` (shrinking 40B -> 32B and 72B -> 64B into 1 cache line!).
    for untagged in 0..variants.len() {
        if absent(&variants[untagged]) {
            continue;
        }
        let is_largest = base_vls[untagged].size == max_size;
        let needs_disc = |k: usize| k != untagged && !absent(&variants[k]);
        let Some(first) = (0..variants.len()).find(|&k| needs_disc(k)) else { continue };
        let Some(last) = (0..variants.len()).rev().find(|&k| needs_disc(k)) else { continue };
        let count = (last - first) as u128 + 1;

        // Collect (variant_layout, candidate_niches) pairs for `untagged`:
        let mut variant_attempts: Vec<(VariantLayout, Vec<Niche>)> = Vec::new();
        {
            // (a) default variant layout + its `largest_niche` + all direct-field niches + caller-supplied nested
            // niches. Wave 131: Also tried for `!is_largest` (head-anchored at offset 0!) so smaller niche-bearing
            // variants like `Small(NonNull<u8>)` / `Small(Vec<u8>)` alongside `Big(...)` pack via `Prefixed`!
            let vl = base_vls[untagged].clone();
            let mut niches = Vec::new();
            if let Some(n) = vl.largest_niche
                && n.available() >= count
            {
                niches.push(n);
            }
            for (fi, f) in variants[untagged].iter().enumerate() {
                if let Some(mut n) = f.largest_niche
                    && n.available() >= count
                {
                    n.offset += vl.field_offsets[fi];
                    if !niches.contains(&n) {
                        niches.push(n);
                    }
                }
            }
            if let Some(extras) = extra_niches.get(untagged) {
                for &n in extras {
                    if n.available() >= count && !niches.contains(&n) {
                        niches.push(n);
                    }
                }
            }
            if !niches.is_empty() {
                variant_attempts.push((vl, niches));
            }
        }

        // (b) If `variants[untagged]` has >= 2 fields (or is a smaller niche-bearing variant!) and reordering is
        // allowed, try pushing each niche-bearing field to the start/end edge (or tail-anchored at `size - f.size`
        // for smaller variants!).
        if !repr.inhibit_struct_field_reordering() {
            let u_fields = &variants[untagged];
            for (fi, f) in u_fields.iter().enumerate() {
                let Some(fniche) = f.largest_niche else { continue };
                if fniche.available() < count {
                    continue;
                }
                if is_largest && u_fields.len() >= 2 {
                    for place_at_end in [false, true] {
                        for ascending in [false, true] {
                            let mut order: Vec<u32> =
                                (0..u_fields.len() as u32).filter(|&x| x as usize != fi).collect();
                            if ascending {
                                order.sort_by_key(|&x| (u_fields[x as usize].align, u_fields[x as usize].size));
                            } else {
                                order.sort_by_key(|&x| {
                                    (Reverse(u_fields[x as usize].align), Reverse(u_fields[x as usize].size))
                                });
                            }
                            if place_at_end {
                                order.push(fi as u32);
                            } else {
                                order.insert(0, fi as u32);
                            }
                            if let Ok(st) = finish_univariant(
                                u_fields,
                                repr,
                                StructKind::AlwaysSized,
                                order,
                                if place_at_end { NicheBias::End } else { NicheBias::Start },
                            ) && st.size <= max_size
                                && st.align <= align
                            {
                                let vl = VariantLayout::from_layout(st);
                                let mut n = fniche;
                                n.offset += vl.field_offsets[fi];
                                variant_attempts.push((vl, vec![n]));
                            }
                        }
                    }
                } else if !is_largest && f.size <= size {
                    // Wave 125: Anchor a smaller variant's niche field flush at the tail `tail_off = align_down(size - f.size, f.align)`
                    // while packing all other fields of `untagged` into `[0..tail_off)`!
                    let f_align = f.align.max(1);
                    let tail_off = (size - f.size) & !(f_align - 1);
                    let mut others: Vec<usize> = (0..u_fields.len()).filter(|&x| x != fi).collect();
                    others.sort_by_key(|&x| (Reverse(u_fields[x].align), Reverse(u_fields[x].size)));
                    let mut offsets = vec![0u64; u_fields.len()];
                    let mut cur = 0u64;
                    let mut fits = true;
                    for &idx in &others {
                        let of = &u_fields[idx];
                        if of.is_zst() {
                            offsets[idx] = align_to(cur, of.align.max(1)).min(tail_off);
                            continue;
                        }
                        let off = align_to(cur, of.align.max(1));
                        if off + of.size > tail_off {
                            fits = false;
                            break;
                        }
                        offsets[idx] = off;
                        cur = off + of.size;
                    }
                    if fits {
                        offsets[fi] = tail_off;
                        let mut in_mem: Vec<u32> = (0..u_fields.len() as u32).collect();
                        in_mem.sort_by_key(|&x| offsets[x as usize]);
                        let mut n = fniche;
                        n.offset += tail_off;
                        let vl = VariantLayout {
                            field_offsets: offsets,
                            fields_in_memory_order: in_mem,
                            size,
                            backend_repr: BackendRepr::Memory { sized: true },
                            largest_niche: Some(n),
                            uninhabited: u_fields.iter().any(|ff| ff.uninhabited),
                        };
                        variant_attempts.push((vl, vec![n]));
                    }
                }
            }
        }

        for (untagged_vl, niches) in variant_attempts {
            for niche in niches {
                let Some((niche_start, niche_scalar)) = niche.reserve(count) else { continue };
                let (niche_offset, niche_size) = (niche.offset, niche.value.size());

                let mut vls = base_vls.clone();
                vls[untagged] = untagged_vl.clone();
                let mut ok = true;
                for k in 0..vls.len() {
                    if k == untagged {
                        continue;
                    }
                    let layout = &mut vls[k];
                    layout.largest_niche = None;
                    // Wave 120: Use exact `data_end = max(off + f.size)` over non-ZST fields of variant `k`.
                    // Every individual field's full `f.size` (including any tail padding inside a nested `struct`!)
                    // is strictly protected from overlapping `[niche_offset..niche_offset + niche_size)`, while
                    // multi-field inline variants like `B(u32, u16, u8)` (`data_end = 7`) no longer waste their
                    // trailing variant-alignment byte against an edge niche!
                    let data_end = variants[k]
                        .iter()
                        .zip(layout.field_offsets.iter())
                        .filter(|(f, _)| !f.is_zst())
                        .map(|(f, &o)| o + f.size)
                        .max()
                        .unwrap_or(0);
                    if data_end <= niche_offset {
                        if layout.size > niche_offset && !layout.uninhabited {
                            layout.backend_repr = BackendRepr::Memory { sized: true };
                        }
                        continue;
                    }
                    let this_offset = align_to(niche_offset + niche_size, aligns[k]);
                    if this_offset + data_end <= size {
                        for o in &mut layout.field_offsets {
                            *o += this_offset;
                        }
                        if !layout.uninhabited {
                            layout.backend_repr = BackendRepr::Memory { sized: true };
                        }
                        layout.size = (this_offset + data_end).min(size);
                        continue;
                    }
                    // Wave 120–121: When naive unshifted/shifted placement doesn't fit, pack secondary variant `k`
                    // around the niche — supporting prefix (`niche_offset == 0` via `StructKind::Prefixed`),
                    // suffix (`[0..niche_offset)` without `NicheBias::Start` alignment waste!), AND split interior
                    // niches (`[0..niche_offset)` + `[niche_offset + niche_size .. size)`)!
                    if !repr.inhibit_struct_field_reordering() {
                        if niche_offset == 0
                            && let Ok(pref_st) = univariant(
                                &variants[k],
                                repr,
                                StructKind::Prefixed(niche_size, niche.value.align()),
                            )
                            && pref_st.size <= size
                            && pref_st.align <= align
                        {
                            let pref_vl = VariantLayout::from_layout(pref_st);
                            let non_overlapping = variants[k]
                                .iter()
                                .zip(pref_vl.field_offsets.iter())
                                .all(|(f, &o)| f.is_zst() || (o >= niche_size && o + f.size <= size));
                            if non_overlapping {
                                *layout = pref_vl;
                                layout.largest_niche = None;
                                if !layout.uninhabited {
                                    layout.backend_repr = BackendRepr::Memory { sized: true };
                                }
                                continue;
                            }
                        }
                        if let Some(packed_vl) =
                            pack_secondary_variant_around_niche(&variants[k], niche_offset, niche_size, size, align)
                        {
                            *layout = packed_vl;
                            continue;
                        }
                    }
                    ok = false;
                    break;
                }
                if !ok {
                    continue;
                }

                let largest_niche = Niche::from_scalar(niche_offset, niche_scalar);
                let others_zst = vls.iter().enumerate().all(|(k, l)| k == untagged || l.size == 0);
                let same_size = size == vls[untagged].size;
                let same_align = align == aligns[untagged];
                let uninhabited = vls.iter().all(|v| v.uninhabited);
                let abi = if same_size && same_align && others_zst {
                    match vls[untagged].backend_repr {
                        BackendRepr::Scalar(_) => BackendRepr::Scalar(niche_scalar),
                        BackendRepr::ScalarPair { a, b, b_offset } => {
                            if niche_offset == 0 {
                                BackendRepr::ScalarPair { a: niche_scalar, b: b.to_union(), b_offset }
                            } else {
                                BackendRepr::ScalarPair { a: a.to_union(), b: niche_scalar, b_offset }
                            }
                        }
                        _ => BackendRepr::Memory { sized: true },
                    }
                } else if let Some(pair) =
                    niche_multi_data_scalar_pair(variants, &vls, untagged, niche_offset, niche_scalar, align, size)
                {
                    pair
                } else {
                    BackendRepr::Memory { sized: true }
                };
                if matches!(abi, BackendRepr::ScalarPair { .. }) && !others_zst {
                    for v in &mut vls {
                        if matches!(v.backend_repr, BackendRepr::Memory { .. }) && !v.field_offsets.is_empty() {
                            v.backend_repr = abi;
                            v.size = v.size.max(size);
                        }
                    }
                }

                let cand = Layout {
                    variants: Variants::Multiple {
                        tag: niche_scalar,
                        tag_encoding: TagEncoding::Niche {
                            untagged_variant: untagged,
                            niche_variants: (first, last),
                            niche_start,
                        },
                        variants: vls,
                    },
                    fields: FieldsShape::Arbitrary { offsets: vec![niche_offset], in_memory_order: vec![0] },
                    backend_repr: abi,
                    largest_niche,
                    uninhabited,
                    size,
                    align,
                    max_repr_align,
                    unadjusted_abi_align,
                };

                let replace = match &best {
                    None => true,
                    Some(prev) => {
                        cand.size < prev.size
                            || (cand.size == prev.size && niche_score(&cand) > niche_score(prev))
                            || (cand.size == prev.size
                                && niche_score(&cand) == niche_score(prev)
                                && abi_rank(cand.backend_repr) > abi_rank(prev.backend_repr))
                    }
                };
                if replace {
                    best = Some(cand);
                }
            }
        }
    }

    best
}

/// Wave 131: Promotes a multi-data-variant `TagEncoding::Niche` enum (e.g. `enum E { Ptr(NonNull<u8>, u64), Int(i64) }`
/// or `enum E { Flag(bool, u64), Num(i64) }`, `16 B`, `align 8`) from `BackendRepr::Memory` to `BackendRepr::ScalarPair`
/// when `niche_offset == 0` and every variant's non-niche payload fits in a single compatible scalar slot at `b_offset`.
fn niche_multi_data_scalar_pair(
    variants: &[Vec<L>],
    vls: &[VariantLayout],
    untagged: usize,
    niche_offset: u64,
    niche_scalar: Scalar,
    align: u64,
    size: u64,
) -> Option<BackendRepr> {
    if niche_offset != 0 {
        return None;
    }
    let niche_end = niche_scalar.size();
    let mut common_prim: Option<(Primitive, u64)> = None;
    let mut common_init = true;

    for (vi, (fields, vl)) in variants.iter().zip(vls.iter()).enumerate() {
        if vl.uninhabited {
            continue;
        }
        // Collect all non-ZST fields NOT covered by the niche slot `[0..niche_end)`.
        let mut payload_field: Option<(&L, u64)> = None;
        for (f, &off) in fields.iter().zip(vl.field_offsets.iter()) {
            if f.is_zst() {
                continue;
            }
            if vi == untagged && off == 0 && f.size == niche_end {
                // This is the niche-bearing scalar field itself!
                continue;
            }
            if vi == untagged && off == 0 && f.size == size {
                // Single composite field matching `ScalarPair` (e.g. a tuple/struct `(NonNull<u8>, u64)`).
                if let BackendRepr::ScalarPair { a, b, b_offset } = f.backend_repr
                    && a.size() == niche_end
                {
                    if payload_field.is_some() {
                        return None;
                    }
                    // Synthesize check directly via `b` and `b_offset`.
                    let b_prim = b.primitive();
                    common_init &= matches!(b, Scalar::Initialized { .. });
                    if let Some((old, common_off)) = common_prim {
                        if b_offset != common_off {
                            return None;
                        }
                        common_prim = Some((merge_pair_prim(old, b_prim)?, common_off));
                    } else {
                        common_prim = Some((b_prim, b_offset));
                    }
                    payload_field = None;
                    continue;
                }
                return None;
            }
            if off < niche_end || payload_field.is_some() {
                return None;
            }
            payload_field = Some((f, off));
        }
        if let Some((field, off)) = payload_field {
            let BackendRepr::Scalar(s) = field.backend_repr else {
                return None;
            };
            common_init &= matches!(s, Scalar::Initialized { .. });
            let prim = s.primitive();
            if let Some((old, common_off)) = common_prim {
                if off != common_off {
                    return None;
                }
                common_prim = Some((merge_pair_prim(old, prim)?, common_off));
            } else {
                common_prim = Some((prim, off));
            }
        } else if vi != untagged || common_prim.is_none() {
            // Unit/empty variant leaves the second slot uninitialized -> `Scalar::Union`.
            common_init = false;
        }
    }

    let (prim, offset) = common_prim?;
    let prim_scalar = if common_init { Scalar::unit(prim) } else { Scalar::Union { value: prim } };
    let pair = Layout::scalar_pair(niche_scalar, prim_scalar);
    let FieldsShape::Arbitrary { offsets, .. } = &pair.fields else { unreachable!() };
    (offsets[0] == 0 && offsets[1] == offset && align == pair.align && size == pair.size).then_some(pair.backend_repr)
}

#[inline]
fn merge_pair_prim(old: Primitive, prim: Primitive) -> Option<Primitive> {
    match (old, prim) {
        (x, y) if x == y => Some(x),
        (p @ Primitive::Int(x, _), Primitive::Int(y, _)) if x == y => Some(p),
        (p @ Primitive::Pointer, i @ Primitive::Int(..)) | (i @ Primitive::Int(..), p @ Primitive::Pointer)
            if p.size() == i.size() && p.align() == i.align() =>
        {
            Some(p)
        }
        _ => None,
    }
}

/// Wave 131: Certified closed-world tail-padding tag reuse for `repr(Rust)` enums wrapping padded structs/tuples
/// (e.g. `enum E { A(Struct12PaddedTo16), B(u64) }`: **`24 B -> 16 B` `ScalarPair`!**).
///
/// Strictly requires [`ClosedWorldCert`] (`is_closed_world && no_ref_borrow_of_payload && no_ffi_escape`), guaranteeing
/// no safe/unsafe `&mut Inner` borrow can ever overwrite the trailing padding bytes where the enum discriminant lives!
/// Emits standard `TagEncoding::Direct` with `tag_off` in the tail padding (`fields.offsets = [tag_off]`), 100%
/// compatible with `concorde-lower/src/adt.rs` and exposing `largest_niche` so `Option<E>` ALSO stays `16 B`!
pub fn build_tail_padding_tagged_enum(
    variants: &[Vec<L>],
    variant_used_ends: &[u64],
    discriminants: &[(usize, u128)],
    repr: &Repr,
    current_size: u64,
    cert: ClosedWorldCert,
) -> Option<Layout> {
    if !cert.is_closed_world
        || !cert.no_ref_borrow_of_payload
        || !cert.no_ffi_escape
        || repr.inhibit_enum_layout_opt()
        || repr.int.is_some()
        || variants.len() < 2
        || variants.len() != variant_used_ends.len()
    {
        return None;
    }

    let mut align = AGGREGATE_ALIGN;
    let mut max_repr_align = repr.align;
    let mut unadjusted_abi_align = align;
    let mut base_vls = Vec::with_capacity(variants.len());
    let mut max_variant_size = 0u64;
    let mut max_used_end = 0u64;
    for (vi, fields) in variants.iter().enumerate() {
        let st = univariant(fields, repr, StructKind::AlwaysSized).ok()?;
        align = align.max(st.align);
        max_repr_align = max_repr_align.max(st.max_repr_align);
        unadjusted_abi_align = unadjusted_abi_align.max(st.unadjusted_abi_align);
        if !st.uninhabited {
            max_variant_size = max_variant_size.max(st.size);
            max_used_end = max_used_end.max(variant_used_ends[vi].min(st.size));
        }
        base_vls.push(VariantLayout::from_layout(st));
    }

    let discr_type = repr.discr_type();
    let discr_size = discr_type.integer().size();
    let necessary: Vec<u128> = discriminants
        .iter()
        .filter(|&&(v, _)| variants[v].iter().all(|f| !f.uninhabited))
        .map(|&(_, val)| val)
        .collect();
    if necessary.len() < 2 {
        return None;
    }
    let (min_negative, max_positive): (i128, u128) = if discr_type.is_signed() {
        necessary.iter().map(|&v| sign_extend(v, discr_size)).fold((0i128, 0u128), |(min, max), v| {
            if let Ok(u) = u128::try_from(v) { (min, max.max(u)) } else { (min.min(v), max) }
        })
    } else {
        (0, necessary.iter().copied().max().unwrap_or(0))
    };
    let unsigned_fit = Integer::fit_unsigned((min_negative as u128).max(max_positive));
    let signed_fit = Integer::fit_signed(min_negative).max(Integer::fit_signed(max_positive as i128));
    let (ity, signed) = if unsigned_fit <= signed_fit {
        (unsigned_fit.max(Integer::I8), false)
    } else {
        (signed_fit.max(Integer::I8), true)
    };
    let tag_size = ity.size();
    let tag_align = ity.align();
    align = align.max(tag_align);

    let min_tag_off = align_to(max_used_end, tag_align);
    let target_size = align_to((min_tag_off + tag_size).max(max_variant_size), align);
    if target_size >= current_size || target_size >= OBJ_SIZE_BOUND {
        return None;
    }
    let tag_off = (target_size - tag_size) & !(tag_align - 1);
    if tag_off < max_used_end || tag_off + tag_size > target_size {
        return None;
    }

    let tags: Vec<u128> = necessary.iter().map(|&d| truncate(d, tag_size)).collect();
    let tag_valid_range =
        WrappingRange::smallest_containing(&tags, tag_size).unwrap_or(WrappingRange { start: 0, end: 0 });
    let tag = Scalar::Initialized { value: Primitive::Int(ity, signed), valid_range: tag_valid_range };
    let largest_niche = Niche::from_scalar(tag_off, tag);
    let uninhabited = base_vls.iter().all(|v| v.uninhabited);

    // Promote 16B `align 8` packed enums cleanly to `ScalarPair` (conservative `Scalar::Union` I64 words so
    // `init_check`/`nonnull` never assume non-zero or fully-initialized padding bytes, while keeping 2-reg ABI!).
    let abi = if target_size == 16 && align == 8 {
        BackendRepr::ScalarPair {
            a: Scalar::Union { value: Primitive::Int(Integer::I64, false) },
            b: Scalar::Union { value: Primitive::Int(Integer::I64, false) },
            b_offset: 8,
        }
    } else {
        BackendRepr::Memory { sized: true }
    };
    for v in &mut base_vls {
        v.largest_niche = None;
        if !v.uninhabited {
            v.backend_repr = abi;
            v.size = target_size;
        }
    }

    Some(Layout {
        variants: Variants::Multiple { tag, tag_encoding: TagEncoding::Direct, variants: base_vls },
        fields: FieldsShape::Arbitrary { offsets: vec![tag_off], in_memory_order: vec![0] },
        backend_repr: abi,
        largest_niche,
        uninhabited,
        size: target_size,
        align,
        max_repr_align,
        unadjusted_abi_align,
    })
}

// =================================================================================================
// I-05b: Shannon Entropy Analysis & Closed-World Pointer-Tagging Planner (`LowAlignBits` / `Arm64Tbi`)
// =================================================================================================

/// Information-theoretic entropy report for a computed [`Layout`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct EntropyReport {
    /// Minimum theoretical bits needed to represent all valid inhabitants (`ceil(log2(sum_v |V_v|))`).
    pub min_bits: u64,
    /// Minimum whole bytes (`ceil(min_bits / 8)`).
    pub min_bytes: u64,
    /// Actual layout size in bytes (`layout.size`).
    pub actual_bytes: u64,
    /// Total wasted bytes (`actual_bytes.saturating_sub(min_bytes)`).
    pub wasted_bytes: u64,
}

fn scalar_info_bits(s: Scalar) -> u64 {
    let total_bits = s.size() * 8;
    let Scalar::Initialized { value, valid_range } = s else {
        return total_bits;
    };
    let width = valid_range.width(value.size());
    if width == u128::MAX {
        return 128;
    }
    let states = width + 1;
    if states <= 1 {
        0
    } else {
        (128 - (states - 1).leading_zeros()) as u64
    }
}

fn layout_info_bits(l: &Layout) -> u64 {
    if l.uninhabited {
        return 0;
    }
    match l.backend_repr {
        BackendRepr::Scalar(s) => scalar_info_bits(s),
        BackendRepr::ScalarPair { a, b, .. } => scalar_info_bits(a) + scalar_info_bits(b),
        _ => l.size * 8,
    }
}

/// Computes the information-theoretic entropy lower bound vs actual size of a layout.
pub fn entropy_report(layout: &Layout, variants: &[Vec<L>]) -> EntropyReport {
    let mut inhabited_variants = 0u64;
    let mut max_variant_bits = 0u64;
    for v in variants {
        if v.iter().any(|f| f.uninhabited) {
            continue;
        }
        inhabited_variants += 1;
        let v_bits: u64 = v.iter().map(|f| layout_info_bits(f)).sum();
        max_variant_bits = max_variant_bits.max(v_bits);
    }
    let tag_bits = if inhabited_variants <= 1 {
        0
    } else {
        (64 - (inhabited_variants - 1).leading_zeros()) as u64
    };
    // Exact upper-tight Shannon bound: `max_variant_bits + tag_bits` (exact when variants are balanced;
    // slightly tighter when variants have mixed sizes: `max(max_variant_bits, tag_bits)`).
    let min_bits = if inhabited_variants == 0 { 0 } else { max_variant_bits + tag_bits };
    let min_bytes = min_bits.div_ceil(8);
    EntropyReport {
        min_bits,
        min_bytes,
        actual_bytes: layout.size,
        wasted_bytes: layout.size.saturating_sub(min_bytes),
    }
}

/// Soundness certificate required before any closed-world pointer-tagged enum layout (`I-05b`) is legal.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct ClosedWorldCert {
    /// Entire crate graph is compiled together; type is never exchanged across unknown Rust/C boundaries.
    pub is_closed_world: bool,
    /// No variant payload pointer is ever borrowed by-ref (`&field` / `&mut field` pointing into enum storage).
    /// CRITICAL: Without this, generic code reading `*p` through `&&T` sees a tagged pointer!
    pub no_ref_borrow_of_payload: bool,
    /// Type does not cross `extern "C"` FFI or syscalls directly.
    pub no_ffi_escape: bool,
    /// Only needed for `Arm64Tbi` (NOT needed for `LowAlignBits`, which always strips on read!):
    /// no code observes raw pointer integer identity (`ptr as usize`, `ptr::eq`, `Hash`, `free`) without stripping.
    pub no_raw_ptr_identity: bool,
}

/// Tagging scheme chosen by [`plan_pointer_tagged_enum`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PtrTagScheme {
    /// Uses the guaranteed-zero low alignment bits `0..tag_bits` of aligned pointers (`align >= 1 << tag_bits`).
    /// Portable across ALL 64-bit targets (ARM64 macOS/Linux, x86_64 Linux/macOS/Rosetta) with ZERO TBI hazards!
    LowAlignBits { tag_bits: u8, tag_mask: u64 },
    /// Uses ARM64 hardware Top-Byte-Ignore (`bits 56..63`, `shift = 56`, up to 8 tag bits = 256 variants).
    /// Strictly gated on `LayoutTarget::supports_tbi()` + `ClosedWorldCert::no_raw_ptr_identity`.
    Arm64Tbi { tag_bits: u8, shift: u8 },
}

/// Per-variant encoding entry in a [`PtrTagPlan`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PtrTagVariant {
    /// Non-null thin pointer payload tagged with `tag_val` (either low bits or top byte).
    TaggedPtr { tag_val: u8 },
    /// Unit/ZST variant encoded as sentinel integer `sentinel` (with null pointer payload `0`).
    Sentinel { sentinel: u64 },
}

/// Verified `16 B -> 8 B` pointer-tagged representation plan for a closed-world `repr(Rust)` enum.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PtrTagPlan {
    pub scheme: PtrTagScheme,
    pub variants: Vec<PtrTagVariant>,
    pub packed_size: u64,
    pub packed_align: u64,
    pub original_size: u64,
}

impl PtrTagPlan {
    /// Encodes a variant and optional raw pointer address (`0` for ZST/unit variants) into a tagged 64-bit word.
    pub fn encode(&self, variant: usize, ptr_addr: u64) -> u64 {
        match self.variants[variant] {
            PtrTagVariant::Sentinel { sentinel } => sentinel,
            PtrTagVariant::TaggedPtr { tag_val } => match self.scheme {
                PtrTagScheme::LowAlignBits { tag_mask, .. } => {
                    debug_assert_eq!(ptr_addr & tag_mask, 0, "pointer not sufficiently aligned for low-bit tag");
                    debug_assert_ne!(ptr_addr, 0, "tagged pointer variant must be non-null");
                    ptr_addr | (tag_val as u64)
                }
                PtrTagScheme::Arm64Tbi { shift, .. } => {
                    debug_assert_eq!(ptr_addr >> shift, 0, "pointer already has non-zero top byte");
                    debug_assert_ne!(ptr_addr, 0, "tagged pointer variant must be non-null");
                    ptr_addr | ((tag_val as u64) << shift)
                }
            },
        }
    }

    /// Decodes `(variant_index, stripped_pointer_addr)` from a tagged 64-bit word.
    pub fn decode(&self, word: u64) -> (usize, u64) {
        match self.scheme {
            PtrTagScheme::LowAlignBits { tag_mask, .. } => {
                let ptr = word & !tag_mask;
                if ptr == 0 {
                    let v = self
                        .variants
                        .iter()
                        .position(|e| matches!(*e, PtrTagVariant::Sentinel { sentinel } if sentinel == word))
                        .expect("valid sentinel word");
                    (v, 0)
                } else {
                    let tag = (word & tag_mask) as u8;
                    let v = self
                        .variants
                        .iter()
                        .position(|e| matches!(*e, PtrTagVariant::TaggedPtr { tag_val } if tag_val == tag))
                        .expect("valid tagged ptr word");
                    (v, ptr)
                }
            }
            PtrTagScheme::Arm64Tbi { shift, .. } => {
                let ptr = word & ((1u64 << shift) - 1);
                if ptr == 0 {
                    let v = self
                        .variants
                        .iter()
                        .position(|e| matches!(*e, PtrTagVariant::Sentinel { sentinel } if sentinel == word))
                        .expect("valid sentinel word");
                    (v, 0)
                } else {
                    let tag = (word >> shift) as u8;
                    let v = self
                        .variants
                        .iter()
                        .position(|e| matches!(*e, PtrTagVariant::TaggedPtr { tag_val } if tag_val == tag))
                        .expect("valid tagged ptr word");
                    (v, ptr)
                }
            }
        }
    }
}

/// Variant descriptor supplied to [`plan_pointer_tagged_enum`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PtrVariantShape {
    /// Variant carries a single non-null thin pointer (`&T`, `&mut T`, `Box<T>`, `NonNull<T>`) to a pointee
    /// whose guaranteed alignment is `pointee_align` (a power of two `>= 1`).
    NonNullThinPtr { pointee_align: u64 },
    /// Variant is a ZST (unit / empty tuple / marker).
    Zst,
    /// Variant carries any other payload (blocks 8 B pointer-tagging).
    Other,
}

/// Verifies whether a `repr(Rust)` enum can be soundly compressed to an 8-byte tagged pointer (`I-05b`).
///
/// Prefers portable [`PtrTagScheme::LowAlignBits`] whenever pointee alignments supply enough zero low bits,
/// and falls back to [`PtrTagScheme::Arm64Tbi`] ONLY on TBI-capable ARM64 targets with `no_raw_ptr_identity`.
pub fn plan_pointer_tagged_enum(
    repr: &Repr,
    shapes: &[PtrVariantShape],
    original_size: u64,
    target: LayoutTarget,
    cert: ClosedWorldCert,
) -> Option<PtrTagPlan> {
    if repr.inhibit_enum_layout_opt() || original_size <= POINTER_SIZE || shapes.len() < 2 {
        return None;
    }
    if !cert.is_closed_world || !cert.no_ref_borrow_of_payload || !cert.no_ffi_escape {
        return None;
    }

    let mut ptr_count = 0usize;
    let mut zst_count = 0usize;
    let mut min_ptr_align = u64::MAX;
    for &s in shapes {
        match s {
            PtrVariantShape::NonNullThinPtr { pointee_align } => {
                if !pointee_align.is_power_of_two() {
                    return None;
                }
                ptr_count += 1;
                min_ptr_align = min_ptr_align.min(pointee_align);
            }
            PtrVariantShape::Zst => zst_count += 1,
            PtrVariantShape::Other => return None,
        }
    }
    // Single pointer + ZSTs is already 8B via standard null niche! Pointer tagging wins for >= 2 pointer variants.
    if ptr_count < 2 {
        return None;
    }

    let ptr_bits = (usize::BITS - (ptr_count - 1).leading_zeros()) as u8;
    let zst_bits = if zst_count <= 1 { 0 } else { (usize::BITS - (zst_count - 1).leading_zeros()) as u8 };
    let needed_bits = ptr_bits.max(zst_bits);
    let avail_low_bits = min_ptr_align.trailing_zeros() as u8;

    // Scheme A (Preferred & Universal): Multi-bit low alignment bits (`0..needed_bits`).
    // Supports up to 4 ptrs + 4 ZSTs at `align >= 4` (2 tag bits), up to 8 ptrs + 8 ZSTs at `align >= 8` (3 tag bits),
    // and mixed ratios like `2 ptrs + 3 ZSTs` at `align >= 4` by widening `tag_bits = max(ptr_bits, zst_bits)`.
    // ZST sentinels use `ptr == 0` with low bits `0..zst_count` (`< 1 << needed_bits`), so `word & !tag_mask == 0`
    // uniquely identifies ZSTs while every aligned non-null pointer satisfies `word >= (1 << needed_bits)`!
    if needed_bits <= avail_low_bits && needed_bits <= 6 && zst_count <= (1usize << needed_bits) {
        let tag_mask = (1u64 << needed_bits) - 1;
        let mut variants = Vec::with_capacity(shapes.len());
        let (mut next_ptr_tag, mut next_zst) = (0u8, 0u64);
        for &s in shapes {
            match s {
                PtrVariantShape::NonNullThinPtr { .. } => {
                    variants.push(PtrTagVariant::TaggedPtr { tag_val: next_ptr_tag });
                    next_ptr_tag += 1;
                }
                PtrVariantShape::Zst => {
                    variants.push(PtrTagVariant::Sentinel { sentinel: next_zst });
                    next_zst += 1;
                }
                PtrVariantShape::Other => unreachable!(),
            }
        }
        return Some(PtrTagPlan {
            scheme: PtrTagScheme::LowAlignBits { tag_bits: needed_bits, tag_mask },
            variants,
            packed_size: POINTER_SIZE,
            packed_align: POINTER_SIZE,
            original_size,
        });
    }

    // Scheme B (ARM64 TBI fallback when alignment is too small, e.g. `Result<&u8, &u8>`):
    // Top byte (`bits 56..63`) holds up to 256 pointer tags; ZST sentinels use `0..zst_count` in top byte with
    // low 56 bits == 0 (`ptr == 0`).
    if target.supports_tbi() && cert.no_raw_ptr_identity && ptr_count <= 256 && zst_count <= 256 {
        let mut variants = Vec::with_capacity(shapes.len());
        let (mut next_ptr_tag, mut next_zst) = (0u8, 0u64);
        for &s in shapes {
            match s {
                PtrVariantShape::NonNullThinPtr { .. } => {
                    variants.push(PtrTagVariant::TaggedPtr { tag_val: next_ptr_tag });
                    next_ptr_tag += 1;
                }
                PtrVariantShape::Zst => {
                    variants.push(PtrTagVariant::Sentinel { sentinel: next_zst << 56 });
                    next_zst += 1;
                }
                PtrVariantShape::Other => unreachable!(),
            }
        }
        return Some(PtrTagPlan {
            scheme: PtrTagScheme::Arm64Tbi { tag_bits: ptr_bits.max(1), shift: 56 },
            variants,
            packed_size: POINTER_SIZE,
            packed_align: POINTER_SIZE,
            original_size,
        });
    }

    None
}

/// Wave 119: Quantitative saved-bytes vs untag-mask-tax assessment for an `I-05b` [`PtrTagPlan`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PtrTagRoi {
    /// Bytes saved per enum instance (`original_size - packed_size`).
    pub bytes_saved: u64,
    /// Number of inhabited variants in the enum.
    pub inhabited_variants: usize,
    /// Number of pointer variants paying an untag mask (`and ptr, ~tag_mask`) on dereference.
    pub ptr_variants: usize,
    /// Number of ZST sentinel variants (`word < (1 << tag_bits)`).
    pub zst_variants: usize,
    /// Whether compressing `original_size -> 8 B` eliminates `sret` stack-return ABI (`original_size > 16 B`).
    pub eliminates_sret: bool,
    /// Whether original layout was `BackendRepr::Memory` (now promoted to single-register `Scalar(I64)`).
    pub promotes_memory_to_scalar: bool,
    /// Estimated extra ALU ops per destructuring (`1` for pure pointer-only `and`, `2` when ZST sentinels add a zero check).
    pub untag_mask_ops: u8,
    /// Wave 126: True iff `concorde-lower` decodes the tag on the O(1) fast path (pure pointers `word & mask`
    /// OR contiguous ptrs-first `ptr != 0 ? tag : n_ptr + tag`), avoiding an `O(n_variants)` branch chain!
    pub decode_is_fast_path: bool,
    /// Wave 126: True iff at least one low sentinel slot remains unused (`zst_variants < 1 << tag_bits`),
    /// so wrapping `Option<E>` stays `8 B` instead of bloating to `16 B`!
    pub preserves_outer_niche: bool,
    /// Whether this candidate passes [`PtrTagPolicy::HighRoi`].
    pub is_high_roi: bool,
}

/// Evaluates saved bytes, ABI `sret` elimination, and untag-mask tax for a [`PtrTagPlan`].
pub fn assess_ptr_tag_roi(
    plan: &PtrTagPlan,
    original_abi: BackendRepr,
    inhabited_variants: usize,
) -> PtrTagRoi {
    let bytes_saved = plan.original_size.saturating_sub(plan.packed_size);
    let ptr_variants = plan.variants.iter().filter(|v| matches!(v, PtrTagVariant::TaggedPtr { .. })).count();
    let zst_variants = plan.variants.iter().filter(|v| matches!(v, PtrTagVariant::Sentinel { .. })).count();
    let eliminates_sret = plan.original_size > 16 && plan.packed_size <= 16;
    let promotes_memory_to_scalar = matches!(original_abi, BackendRepr::Memory { .. });
    let contiguous_ptr_prefix = plan
        .variants
        .iter()
        .take(ptr_variants)
        .all(|v| matches!(v, PtrTagVariant::TaggedPtr { .. }));
    let decode_is_fast_path = zst_variants == 0 || contiguous_ptr_prefix;
    let preserves_outer_niche = match plan.scheme {
        PtrTagScheme::LowAlignBits { tag_bits, .. } => zst_variants < (1usize << tag_bits),
        PtrTagScheme::Arm64Tbi { .. } => zst_variants < 256,
    };
    let untag_mask_ops = if zst_variants == 0 {
        1
    } else if contiguous_ptr_prefix {
        2
    } else {
        (2 + plan.variants.len()).min(u8::MAX as usize) as u8
    };
    // High-ROI rule (Wave 119 + Wave 126 audit):
    // - `>= 3` inhabited variants (`GenericArgKind`, `Option<Result<&T, &U>>`, AST/HIR multi-ptr enums):
    //   cuts array/arena working set 2×–3× AND preserves wrapping niches so outer `Option<E>` stays 8 B (avoiding 24 B `sret`!).
    // - OR `eliminates_sret` (`original_size >= 24 B -> 8 B`, e.g. 2 ptrs + uninhabited wide payload):
    //   eliminates stack `sret` ABI + saves >= 16 B per value!
    // - Skips bare 2-variant `16 B` `ScalarPair` enums (e.g. register-only `Result<&T, &U>`, `TermKind`) where `and` mask tax dominates!
    let is_high_roi = eliminates_sret || inhabited_variants >= 3;
    PtrTagRoi {
        bytes_saved,
        inhabited_variants,
        ptr_variants,
        zst_variants,
        eliminates_sret,
        promotes_memory_to_scalar,
        untag_mask_ops,
        decode_is_fast_path,
        preserves_outer_niche,
        is_high_roi,
    }
}

/// Cost-aware wrapper around [`plan_pointer_tagged_enum`] enforcing [`PtrTagPolicy`].
#[allow(clippy::too_many_arguments)]
pub fn plan_pointer_tagged_enum_with_policy(
    repr: &Repr,
    shapes: &[PtrVariantShape],
    original_size: u64,
    original_abi: BackendRepr,
    inhabited_variants: usize,
    target: LayoutTarget,
    cert: ClosedWorldCert,
    policy: PtrTagPolicy,
) -> Option<(PtrTagPlan, PtrTagRoi)> {
    let plan = plan_pointer_tagged_enum(repr, shapes, original_size, target, cert)?;
    let roi = assess_ptr_tag_roi(&plan, original_abi, inhabited_variants);
    if policy == PtrTagPolicy::HighRoi && !roi.is_high_roi {
        return None;
    }
    Some((plan, roi))
}

/// Constructs an 8-byte `BackendRepr::Scalar(I64)` [`Layout`] using [`TagEncoding::LowBitPtr`] from a verified
/// [`PtrTagPlan`] (`LowAlignBits` scheme, `<= 32` variants, portable across ARM64 & x86_64!).
pub fn build_low_bit_ptr_layout(variants: &[Vec<L>], plan: &PtrTagPlan) -> Option<Layout> {
    let PtrTagScheme::LowAlignBits { tag_bits, tag_mask } = plan.scheme else {
        return None;
    };
    if variants.len() != plan.variants.len() || variants.len() > 32 {
        return None;
    }
    let mut ptr_variant_mask = 0u64;
    let mut vls = Vec::with_capacity(variants.len());
    let scalar_word = Scalar::unit(Primitive::Int(Integer::I64, false));

    for (vi, (fields, pv)) in variants.iter().zip(plan.variants.iter()).enumerate() {
        let is_ptr = matches!(pv, PtrTagVariant::TaggedPtr { .. });
        if is_ptr {
            ptr_variant_mask |= 1u64 << vi;
        }
        let field_offsets = vec![0u64; fields.len()];
        let fields_in_memory_order: Vec<u32> = (0..fields.len() as u32).collect();
        let uninhabited = fields.iter().any(|f| f.uninhabited);
        vls.push(VariantLayout {
            size: if is_ptr { POINTER_SIZE } else { 0 },
            backend_repr: if is_ptr { BackendRepr::Scalar(scalar_word) } else { BackendRepr::Memory { sized: true } },
            field_offsets,
            fields_in_memory_order,
            largest_niche: None,
            uninhabited,
        });
    }

    // Every aligned non-null pointer variant satisfies `ptr >= (1 << tag_bits)`, while ZST sentinels occupy
    // `0..zst_count` (`< slot_cap`). Therefore ALL unused sentinel slots `zst_count..slot_cap` remain valid
    // niches for outer enums (e.g. `Option<NodeRef>` stays 8 B even when `NodeRef` already has `Empty`, and
    // `Option<Node8>` reserves `0` first and keeps 7 more niches for nested options!).
    let zst_count = plan.variants.iter().filter(|v| matches!(v, PtrTagVariant::Sentinel { .. })).count() as u128;
    let slot_cap = 1u128 << tag_bits;
    let tag_scalar = if zst_count == 0 {
        Scalar::Initialized {
            value: Primitive::Int(Integer::I64, false),
            valid_range: WrappingRange { start: slot_cap, end: int_max(POINTER_SIZE) },
        }
    } else if zst_count < slot_cap {
        Scalar::Initialized {
            value: Primitive::Int(Integer::I64, false),
            valid_range: WrappingRange { start: slot_cap, end: zst_count - 1 },
        }
    } else {
        scalar_word
    };
    let largest_niche = Niche::from_scalar(0, tag_scalar);

    Some(Layout {
        variants: Variants::Multiple {
            tag: tag_scalar,
            tag_encoding: TagEncoding::LowBitPtr { tag_bits, tag_mask, ptr_variant_mask },
            variants: vls,
        },
        fields: FieldsShape::Arbitrary { offsets: vec![0], in_memory_order: vec![0] },
        backend_repr: BackendRepr::Scalar(tag_scalar),
        largest_niche,
        uninhabited: false,
        align: POINTER_SIZE,
        size: POINTER_SIZE,
        max_repr_align: None,
        unadjusted_abi_align: POINTER_SIZE,
    })
}

/// Inspects an enum's monomorphized variant field types via [`crate::LayoutCx`] and classifies each variant
/// into [`PtrVariantShape`] for [`plan_pointer_tagged_enum`] (`I-05b`).
///
/// Recognizes thin non-null references (`&T` / `&mut T`), single-field newtypes wrapping a non-null thin
/// pointer (`Box<T>`, `NonNull<T>`, `Unique<T>`), and ZST/unit variants. Returns `None` if any variant
/// contains an unsized/fat pointer, raw nullable pointer, or non-pointer payload.
pub fn extract_ptr_variant_shapes<C: crate::tycx::TyCx>(
    cx: &mut crate::ty::LayoutCx<C>,
    variants: &[Vec<C::Ty>],
) -> Option<Vec<PtrVariantShape>> {
    let mut out = Vec::with_capacity(variants.len());
    for fields in variants {
        // Wave 126: Uninhabited variants (e.g. `Impossible((String, !))` from generic monomorphization)
        // can NEVER be constructed at runtime — classify as a never-used sentinel slot (`Zst`) so they
        // stay 100% wire-compatible with `concorde-lower`'s `LowBitPtr` without blocking `24B/16B -> 8B`!
        let mut is_uninhabited = false;
        let mut non_zst: Option<C::Ty> = None;
        for &ft in fields {
            let l = cx.layout_of(ft).ok()?;
            if l.uninhabited {
                is_uninhabited = true;
                break;
            }
            if l.is_zst() {
                continue;
            }
            if non_zst.is_some() {
                return None;
            }
            non_zst = Some(ft);
        }
        if is_uninhabited {
            out.push(PtrVariantShape::Zst);
            continue;
        }
        let Some(ft) = non_zst else {
            out.push(PtrVariantShape::Zst);
            continue;
        };
        let pointee_align = thin_nonnull_pointee_align(cx, ft, 0)?;
        out.push(PtrVariantShape::NonNullThinPtr { pointee_align });
    }
    Some(out)
}

#[inline]
fn layout_proves_nonnull_thin_ptr(l: &Layout) -> bool {
    if l.size != POINTER_SIZE || l.align != POINTER_SIZE {
        return false;
    }
    match l.backend_repr {
        BackendRepr::Scalar(Scalar::Initialized { value: Primitive::Pointer, valid_range })
            if valid_range.start >= 1 =>
        {
            true
        }
        _ => l.largest_niche.is_some_and(|n| {
            n.offset == 0 && n.value == Primitive::Pointer && n.valid_range.start >= 1
        }),
    }
}

#[inline]
fn field_at_zero(l: &Layout, fi: usize) -> bool {
    match &l.fields {
        FieldsShape::Arbitrary { offsets, .. } => offsets.get(fi).copied() == Some(0),
        FieldsShape::Array { .. } => fi == 0,
        _ => true,
    }
}

fn thin_nonnull_pointee_align<C: crate::tycx::TyCx>(
    cx: &mut crate::ty::LayoutCx<C>,
    ty: C::Ty,
    depth: u32,
) -> Option<u64> {
    thin_nonnull_pointee_align_rec(cx, ty, depth, false, false)
}

/// Recursively peels multi-layer single-non-ZST newtypes (`Ty<'tcx>(Interned<'tcx, WithCachedTypeInfo<...>>)`,
/// `Region<'tcx>`, `Const<'tcx>`, `#[repr(C)]`/`#[repr(transparent)]` single-field wrappers, `Box<T>`/`Unique<T>`,
/// single-inhabited-variant enums like `Result<&T, !>`, tuples, and `[T; 1]`) while strictly verifying:
/// 1. Every peeled wrapper has `size == 8 && align == 8` with the unique non-ZST field at byte offset `0`.
/// 2. Guaranteed pointee alignment comes ONLY from `&T`/`&mut T` (`Kind::Ref`) or owned `Box<T>` (`repr.linear`),
///    never from standalone unaligned `NonNull<T>`!
fn thin_nonnull_pointee_align_rec<C: crate::tycx::TyCx>(
    cx: &mut crate::ty::LayoutCx<C>,
    ty: C::Ty,
    depth: u32,
    proved_nonnull: bool,
    inside_box: bool,
) -> Option<u64> {
    if depth > 24 {
        return None;
    }
    let l = cx.layout_of(ty).ok()?;
    if l.size != POINTER_SIZE || l.align != POINTER_SIZE {
        return None;
    }
    let is_nn = proved_nonnull || layout_proves_nonnull_thin_ptr(&l);
    if depth == 0 && !is_nn {
        return None;
    }
    match cx.tcx.kind(ty) {
        crate::tycx::Kind::Ref(pointee) => {
            let pl = cx.layout_of(pointee).ok()?;
            pl.is_sized().then_some(pl.align)
        }
        crate::tycx::Kind::RawPtr(pointee) => {
            if !is_nn || !inside_box {
                return None;
            }
            let pl = cx.layout_of(pointee).ok()?;
            pl.is_sized().then_some(pl.align)
        }
        crate::tycx::Kind::Pat(base, range) => {
            thin_nonnull_pointee_align_rec(cx, base, depth + 1, is_nn || range.start >= 1, inside_box)
        }
        crate::tycx::Kind::Adt(a) if a.kind == crate::tycx::AdtKind::Struct && !a.special_no_niche => {
            let fs = a.variants.first()?;
            let mut inner: Option<(usize, C::Ty)> = None;
            for (fi, &ft) in fs.iter().enumerate() {
                let fl = cx.layout_of(ft).ok()?;
                if fl.is_zst() {
                    continue;
                }
                if inner.is_some() {
                    return None;
                }
                inner = Some((fi, ft));
            }
            let (fi, inner_ty) = inner?;
            if !field_at_zero(&l, fi) {
                return None;
            }
            thin_nonnull_pointee_align_rec(cx, inner_ty, depth + 1, is_nn, inside_box || a.repr.linear)
        }
        crate::tycx::Kind::Adt(a) if a.kind == crate::tycx::AdtKind::Enum && !a.special_no_niche => {
            let Variants::Single { index } = l.variants else {
                return None;
            };
            let fs = a.variants.get(index)?;
            let mut inner: Option<(usize, C::Ty)> = None;
            for (fi, &ft) in fs.iter().enumerate() {
                let fl = cx.layout_of(ft).ok()?;
                if fl.is_zst() {
                    continue;
                }
                if inner.is_some() {
                    return None;
                }
                inner = Some((fi, ft));
            }
            let (fi, inner_ty) = inner?;
            if !field_at_zero(&l, fi) {
                return None;
            }
            thin_nonnull_pointee_align_rec(cx, inner_ty, depth + 1, is_nn, inside_box)
        }
        crate::tycx::Kind::Tuple(fs) => {
            let mut inner: Option<(usize, C::Ty)> = None;
            for (fi, ft) in fs.into_iter().enumerate() {
                let fl = cx.layout_of(ft).ok()?;
                if fl.is_zst() {
                    continue;
                }
                if inner.is_some() {
                    return None;
                }
                inner = Some((fi, ft));
            }
            let (fi, inner_ty) = inner?;
            if !field_at_zero(&l, fi) {
                return None;
            }
            thin_nonnull_pointee_align_rec(cx, inner_ty, depth + 1, is_nn, inside_box)
        }
        crate::tycx::Kind::Array(elem, Some(1)) => {
            thin_nonnull_pointee_align_rec(cx, elem, depth + 1, is_nn, inside_box)
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ty::LayoutCx;
    use crate::tycx::{Adt, AdtKind, Kind, TyCx};
    use std::rc::Rc;

    #[derive(Default)]
    struct OptToy {
        kinds: Vec<Kind<usize>>,
        heats: Vec<Option<Vec<FieldHeat>>>,
    }

    impl OptToy {
        fn add(&mut self, k: Kind<usize>) -> usize {
            self.kinds.push(k);
            self.heats.push(None);
            self.kinds.len() - 1
        }
        fn add_with_heats(&mut self, k: Kind<usize>, h: Vec<FieldHeat>) -> usize {
            self.kinds.push(k);
            self.heats.push(Some(h));
            self.kinds.len() - 1
        }
        fn int(&mut self, i: Integer) -> usize {
            self.add(Kind::Int(i, false))
        }
        fn structure(&mut self, repr: Repr, fields: Vec<usize>, heats: Option<Vec<FieldHeat>>) -> usize {
            let a = Adt {
                kind: AdtKind::Struct,
                repr,
                variants: vec![fields],
                discrs: vec![],
                maybe_unsized: false,
                special_no_niche: false,
            };
            match heats {
                Some(h) => self.add_with_heats(Kind::Adt(Rc::new(a)), h),
                None => self.add(Kind::Adt(Rc::new(a))),
            }
        }
        fn enum_adt(&mut self, repr: Repr, variants: Vec<Vec<usize>>) -> usize {
            let discrs = (0..variants.len() as u128).collect();
            let a = Adt { kind: AdtKind::Enum, repr, variants, discrs, maybe_unsized: false, special_no_niche: false };
            self.add(Kind::Adt(Rc::new(a)))
        }
    }

    impl TyCx for OptToy {
        type Ty = usize;
        fn kind(&mut self, t: usize) -> Kind<usize> {
            self.kinds[t].clone()
        }
        fn text(&mut self, t: usize) -> String {
            format!("opt#{t}")
        }
        fn field_heats(&mut self, t: usize) -> Option<Vec<FieldHeat>> {
            self.heats[t].clone()
        }
    }

    #[test]
    fn i04a_hot_cold_packs_hot_fields_into_cache_line_zero_with_zero_bloat() {
        let mut t = OptToy::default();
        let u8_ = t.int(Integer::I8);
        let u32_ = t.int(Integer::I32);
        let u64_ = t.int(Integer::I64);
        let cold_buf = t.add(Kind::Array(u64_, Some(8))); // 64 B cold diagnostic/debug buffer
        let ptr = t.add(Kind::Ref(u8_));

        // Declaration order puts cold fields FIRST (as in many AST/HIR/MIR structs: `span`, `debug_buf`, `tag`, `ptr`, `len`).
        let fields = vec![cold_buf, u64_, u32_, ptr, u64_, u8_];
        let heats = vec![
            classify_field_name("debug_info"),
            classify_field_name("source_span"),
            classify_field_name("err_code"),
            classify_field_name("ptr"),
            classify_field_name("len"),
            classify_field_name("tag"),
        ];
        assert_eq!(heats[0], FieldHeat::Cold);
        assert_eq!(heats[1], FieldHeat::Cold);
        assert_eq!(heats[3], FieldHeat::Hot);
        assert_eq!(heats[4], FieldHeat::Hot);
        assert_eq!(heats[5], FieldHeat::Hot);

        let st_rust = t.structure(Repr::default(), fields.clone(), Some(heats.clone()));
        let st_c = t.structure(Repr { c: true, ..Repr::default() }, fields.clone(), Some(heats));

        let mut exact_cx = LayoutCx::new(OptToy { kinds: t.kinds.clone(), heats: t.heats.clone() });
        let base = exact_cx.layout_of(st_rust).unwrap();

        let mut opt_cx = LayoutCx::with_policy(t, LayoutPolicy::Optimized(OptimizeConfig::default()));
        let opt = opt_cx.layout_of(st_rust).unwrap();
        let opt_c = opt_cx.layout_of(st_c).unwrap();

        // Zero size bloat, identical alignment, identical niche!
        assert!(opt.size <= base.size, "opt {} must not exceed base {}", opt.size, base.size);
        assert_eq!(opt.align, base.align);
        assert!(opt.largest_niche.map_or(0, |n| n.available()) >= base.largest_niche.map_or(0, |n| n.available()));

        // Hot fields (`ptr`, `len`, `tag`) MUST all land cleanly in cache line 0 (< 64)!
        let FieldsShape::Arbitrary { offsets, .. } = &opt.fields else { panic!() };
        assert!(offsets[3] + 8 <= 64, "hot `ptr` offset {} must be in CL0", offsets[3]);
        assert!(offsets[4] + 8 <= 64, "hot `len` offset {} must be in CL0", offsets[4]);
        assert!(offsets[5] + 1 <= 64, "hot `tag` offset {} must be in CL0", offsets[5]);
        // Cold 64B buffer MUST be pushed past the hot fields!
        assert!(offsets[0] >= 16, "cold 64B buffer should move after hot fields, got {}", offsets[0]);

        // `#[repr(C)]` struct MUST NEVER be reordered!
        let FieldsShape::Arbitrary { offsets: c_offs, .. } = &opt_c.fields else { panic!() };
        assert_eq!(c_offs[0], 0, "#[repr(C)] field 0 must remain at offset 0");
        assert!(c_offs.windows(2).all(|w| w[0] <= w[1]), "#[repr(C)] order must stay declared");
    }

    #[test]
    fn i05a_multi_niche_shrinks_nested_struct_and_multi_field_enums_24b_to_16b() {
        let mut t = OptToy::default();
        let u8_ = t.int(Integer::I8);
        let u16_ = t.int(Integer::I16);
        let u64_ = t.int(Integer::I64);
        let char_ = t.add(Kind::Char);
        let bool_ = t.add(Kind::Bool);
        let arr14 = t.add(Kind::Array(u8_, Some(14)));
        let arr15 = t.add(Kind::Array(u8_, Some(15)));

        // `struct S { a: u64, b: char, c: u16, d: u8, e: bool }` -> 16 full bytes (0 padding!).
        // Tagged layout (`Prefixed(1)`) needs 17 -> 24 bytes.
        // `S.largest_niche` is 4-byte `char`, leaving at most `16 - 4 = 12` bytes — TOO SMALL for `[u8; 14]` / `[u8; 15]`!
        // Secondary initialized 1-byte niche `bool` inside `S` (at offset 14) packs `e_nested` (`[u8; 14]`) 24B -> 16B,
        // and edge-placing `bool` at offset 15 in `e_direct` packs even `[u8; 15]` 24B -> 16B!
        let s_ty = t.structure(Repr::default(), vec![u64_, char_, u16_, u8_, bool_], None);
        let e_nested = t.enum_adt(Repr::default(), vec![vec![s_ty], vec![arr14]]);
        let e_direct = t.enum_adt(Repr::default(), vec![vec![u64_, char_, u16_, u8_, bool_], vec![arr15]]);

        // Soundness check: `UnsafeCell<S>` hides ALL niches -> MUST stay 24B!
        let unsafe_cell_s = t.add(Kind::Adt(Rc::new(Adt {
            kind: AdtKind::Struct,
            repr: Repr::default(),
            variants: vec![vec![s_ty]],
            discrs: vec![],
            maybe_unsized: false,
            special_no_niche: true,
        })));
        let e_unsafe = t.enum_adt(Repr::default(), vec![vec![unsafe_cell_s], vec![arr14]]);

        let mut exact_cx = LayoutCx::new(OptToy { kinds: t.kinds.clone(), heats: t.heats.clone() });
        assert_eq!(exact_cx.layout_of(s_ty).unwrap().size, 16);
        // Under rustc 1.99.1 exact algorithm, all three bloat to 24 bytes!
        assert_eq!(exact_cx.layout_of(e_nested).unwrap().size, 24);
        assert_eq!(exact_cx.layout_of(e_direct).unwrap().size, 24);
        assert_eq!(exact_cx.layout_of(e_unsafe).unwrap().size, 24);

        let mut opt_cx = LayoutCx::with_policy(t, LayoutPolicy::Optimized(OptimizeConfig::default()));
        let ln = opt_cx.layout_of(e_nested).unwrap();
        let ld = opt_cx.layout_of(e_direct).unwrap();
        let lu = opt_cx.layout_of(e_unsafe).unwrap();

        assert_eq!(ln.size, 16, "nested struct secondary bool niche must shrink 24B -> 16B");
        assert_eq!(ld.size, 16, "direct multi-field bool niche must shrink 24B -> 16B");
        assert!(matches!(ln.variants, Variants::Multiple { tag_encoding: TagEncoding::Niche { .. }, .. }));
        assert!(matches!(ld.variants, Variants::Multiple { tag_encoding: TagEncoding::Niche { .. }, .. }));
        assert_eq!(lu.size, 24, "UnsafeCell MUST NEVER expose interior niches (soundness!)");
    }

    #[test]
    fn i05b_pointer_tagging_planner_enforces_soundness_and_roundtrips_bit_exact() {
        let cert_full = ClosedWorldCert {
            is_closed_world: true,
            no_ref_borrow_of_payload: true,
            no_ffi_escape: true,
            no_raw_ptr_identity: true,
        };
        let cert_no_tbi_id = ClosedWorldCert { no_raw_ptr_identity: false, ..cert_full };
        let cert_ref_escaped = ClosedWorldCert { no_ref_borrow_of_payload: false, ..cert_full };

        // 1. `Result<&u64, &u64>` (align 8): portable `LowAlignBits` on ARM64 AND x86_64 even without `no_raw_ptr_identity`!
        let res_u64 = [
            PtrVariantShape::NonNullThinPtr { pointee_align: 8 },
            PtrVariantShape::NonNullThinPtr { pointee_align: 8 },
        ];
        for target in [LayoutTarget::Arm64Macos, LayoutTarget::Arm64Linux, LayoutTarget::X86_64] {
            let plan = plan_pointer_tagged_enum(&Repr::default(), &res_u64, 16, target, cert_no_tbi_id)
                .expect("aligned Result<&u64, &u64> must pack to 8B via LowAlignBits");
            assert_eq!(plan.packed_size, 8);
            assert_eq!(plan.scheme, PtrTagScheme::LowAlignBits { tag_bits: 1, tag_mask: 1 });
            for (v, addr) in [(0usize, 0x1000_0000_0008u64), (1usize, 0x7fff_dead_beef_0010u64)] {
                let w = plan.encode(v, addr);
                assert_eq!(plan.decode(w), (v, addr));
            }
        }

        // 2. 4-way Box enum + 2 ZSTs (align 8 -> 2 low tag bits = 4 ptr tags + 4 ZST sentinels -> 8B!).
        let ast_enum = [
            PtrVariantShape::NonNullThinPtr { pointee_align: 8 },
            PtrVariantShape::NonNullThinPtr { pointee_align: 8 },
            PtrVariantShape::NonNullThinPtr { pointee_align: 8 },
            PtrVariantShape::NonNullThinPtr { pointee_align: 8 },
            PtrVariantShape::Zst,
            PtrVariantShape::Zst,
        ];
        let plan = plan_pointer_tagged_enum(&Repr::default(), &ast_enum, 16, LayoutTarget::Arm64Macos, cert_no_tbi_id)
            .expect("4 ptrs + 2 ZSTs must pack to 8B");
        assert_eq!(plan.scheme, PtrTagScheme::LowAlignBits { tag_bits: 2, tag_mask: 3 });
        for v in 0..4 {
            let addr = 0x1_0000_0000u64 + (v as u64) * 16;
            assert_eq!(plan.decode(plan.encode(v, addr)), (v, addr));
        }
        assert_eq!(plan.decode(plan.encode(4, 0)), (4, 0));
        assert_eq!(plan.decode(plan.encode(5, 0)), (5, 0));

        // 3. `Result<&u8, &u8>` (align 1): cannot use LowAlignBits!
        //    - Approved via Arm64Tbi ONLY on Arm64Macos/Arm64Linux with `no_raw_ptr_identity = true`.
        //    - REJECTED on X86_64, Arm64ePac, or when `no_raw_ptr_identity = false`!
        let res_u8 = [
            PtrVariantShape::NonNullThinPtr { pointee_align: 1 },
            PtrVariantShape::NonNullThinPtr { pointee_align: 1 },
        ];
        let tbi = plan_pointer_tagged_enum(&Repr::default(), &res_u8, 16, LayoutTarget::Arm64Macos, cert_full)
            .expect("Arm64Macos TBI must pack Result<&u8, &u8>");
        assert_eq!(tbi.scheme, PtrTagScheme::Arm64Tbi { tag_bits: 1, shift: 56 });
        assert_eq!(tbi.decode(tbi.encode(0, 0x0000_6000_0000_0001)), (0, 0x0000_6000_0000_0001));
        assert_eq!(tbi.decode(tbi.encode(1, 0x0000_6000_0000_0003)), (1, 0x0000_6000_0000_0003));

        assert!(plan_pointer_tagged_enum(&Repr::default(), &res_u8, 16, LayoutTarget::X86_64, cert_full).is_none());
        assert!(plan_pointer_tagged_enum(&Repr::default(), &res_u8, 16, LayoutTarget::Arm64ePac, cert_full).is_none());
        assert!(plan_pointer_tagged_enum(&Repr::default(), &res_u8, 16, LayoutTarget::Arm64Macos, cert_no_tbi_id).is_none());

        // 4. Soundness guards: ref-borrowed payload OR `#[repr(C)]` MUST BE REJECTED!
        assert!(plan_pointer_tagged_enum(&Repr::default(), &res_u64, 16, LayoutTarget::Arm64Macos, cert_ref_escaped).is_none());
        assert!(
            plan_pointer_tagged_enum(
                &Repr { c: true, ..Repr::default() },
                &res_u64,
                16,
                LayoutTarget::Arm64Macos,
                cert_full
            )
            .is_none()
        );
    }

    #[test]
    fn i05b_entropy_report_measures_exact_wasted_bytes() {
        let mut t = OptToy::default();
        let u64_ = t.int(Integer::I64);
        let r = t.add(Kind::Ref(u64_));
        let res = t.enum_adt(Repr::default(), vec![vec![r], vec![r]]);
        let mut cx = LayoutCx::new(t);
        let l_res = cx.layout_of(res).unwrap();
        let l_r = cx.layout_of(r).unwrap();
        let rep = entropy_report(&l_res, &[vec![l_r.clone()], vec![l_r]]);
        assert_eq!(rep.actual_bytes, 16);
        assert!(rep.wasted_bytes >= 7, "Result<&u64, &u64> wastes >= 7 bytes, got {:?}", rep);
    }

    #[test]
    fn i05b_extract_ptr_variant_shapes_classifies_refs_newtypes_and_zsts() {
        let mut t = OptToy::default();
        let u64_ = t.int(Integer::I64);
        let u32_ = t.int(Integer::I32);
        let r64 = t.add(Kind::Ref(u64_));
        let r32 = t.add(Kind::Ref(u32_));
        let box_u64 = t.structure(Repr { linear: true, ..Repr::default() }, vec![r64], None);
        let mut cx = LayoutCx::new(t);
        let shapes = extract_ptr_variant_shapes(&mut cx, &[vec![r64], vec![r32], vec![box_u64], vec![]])
            .expect("should classify refs, Box-like newtypes, and ZSTs");
        assert_eq!(
            shapes,
            vec![
                PtrVariantShape::NonNullThinPtr { pointee_align: 8 },
                PtrVariantShape::NonNullThinPtr { pointee_align: 4 },
                PtrVariantShape::NonNullThinPtr { pointee_align: 8 },
                PtrVariantShape::Zst,
            ]
        );
        let cert = ClosedWorldCert {
            is_closed_world: true,
            no_ref_borrow_of_payload: true,
            no_ffi_escape: true,
            no_raw_ptr_identity: false,
        };
        let plan = plan_pointer_tagged_enum(&Repr::default(), &shapes, 16, LayoutTarget::Arm64Macos, cert)
            .expect("3 aligned ptrs + 1 ZST must pack into 8B via LowAlignBits");
        assert_eq!(plan.scheme, PtrTagScheme::LowAlignBits { tag_bits: 2, tag_mask: 3 });
        assert_eq!(plan.packed_size, 8);
    }

    #[test]
    fn wave107_deep_nested_enum_niche_propagation_and_stats_telemetry() {
        let mut t = OptToy::default();
        let u8_ = t.int(Integer::I8);
        let u16_ = t.int(Integer::I16);
        let u64_ = t.int(Integer::I64);
        let char_ = t.add(Kind::Char);
        let bool_ = t.add(Kind::Bool);
        let never_ = t.add(Kind::Never);
        let arr14 = t.add(Kind::Array(u8_, Some(14)));

        // `SmallErr` enum: 3 unit variants -> 1 byte, 253 niches!
        let small_err = t.enum_adt(Repr::default(), vec![vec![], vec![], vec![]]);
        // `MyStructWithEnum { a: u64, b: char, c: u16, d: u8, e: SmallErr }` -> 16B!
        let s_with_enum = t.structure(Repr::default(), vec![u64_, char_, u16_, u8_, small_err], None);
        // `Option<MyStructWithEnum>` -> MUST stay 16B (niche propagated cleanly!).
        let opt_s = t.enum_adt(Repr::default(), vec![vec![], vec![s_with_enum]]);
        // `Result<MyStructWithEnum, !>` (single-inhabited-variant enum!) inside outer enum with `[u8; 14]`!
        let res_infallible = t.enum_adt(Repr::default(), vec![vec![s_with_enum], vec![never_]]);
        let outer_enum = t.enum_adt(Repr::default(), vec![vec![res_infallible], vec![arr14]]);
        // `Result<bool, SmallErr>` -> 2 bytes or 1 byte! (`bool` has 254 niches, `SmallErr` fits inside `bool`'s niche -> 1B? No, `SmallErr` is 1B with 3 values -> tagged pair 2B or niche? Wait: `Result<NonZero/Ref, SmallErr>`!)
        let ref_u64 = t.add(Kind::Ref(u64_));
        let res_ref_err = t.enum_adt(Repr::default(), vec![vec![ref_u64], vec![small_err]]);

        let mut exact_cx = LayoutCx::new(OptToy { kinds: t.kinds.clone(), heats: t.heats.clone() });
        assert_eq!(exact_cx.layout_of(opt_s).unwrap().size, 16);
        assert_eq!(exact_cx.layout_of(outer_enum).unwrap().size, 24);
        let _ = exact_cx.layout_of(res_ref_err).unwrap();

        let before = layout_opt_stats();
        let mut opt_cx = LayoutCx::with_policy(t, LayoutPolicy::Optimized(OptimizeConfig::default()));
        assert_eq!(opt_cx.layout_of(opt_s).unwrap().size, 16);
        assert_eq!(
            opt_cx.layout_of(outer_enum).unwrap().size,
            16,
            "single-inhabited Result<MyStructWithEnum, !> must propagate secondary SmallErr niche 24B -> 16B!"
        );
        let after = layout_opt_stats();
        assert!(
            after.enums_shrunk_multi_niche > before.enums_shrunk_multi_niche
                && after.enum_bytes_saved_multi_niche >= before.enum_bytes_saved_multi_niche + 8,
            "telemetry must record >= 8 bytes saved by I-05a"
        );
        let _ = bool_;
    }

    #[test]
    fn wave108_low_bit_ptr_layout_packs_result_and_option_result_to_8_bytes() {
        struct CertToy {
            inner: OptToy,
            certified: Vec<usize>,
        }
        impl TyCx for CertToy {
            type Ty = usize;
            fn kind(&mut self, t: usize) -> Kind<usize> {
                self.inner.kind(t)
            }
            fn text(&mut self, t: usize) -> String {
                self.inner.text(t)
            }
            fn ptr_tag_cert(&mut self, t: usize) -> Option<ClosedWorldCert> {
                self.certified.contains(&t).then_some(ClosedWorldCert {
                    is_closed_world: true,
                    no_ref_borrow_of_payload: true,
                    no_ffi_escape: true,
                    no_raw_ptr_identity: false,
                })
            }
        }

        let mut t = OptToy::default();
        let u64_ = t.int(Integer::I64);
        let u32_ = t.int(Integer::I32);
        let r64 = t.add(Kind::Ref(u64_));
        let r32 = t.add(Kind::Ref(u32_));
        let res_cert = t.enum_adt(Repr::default(), vec![vec![r64], vec![r64]]);
        let opt_res_cert = t.enum_adt(Repr::default(), vec![vec![], vec![res_cert]]);
        let res_uncert = t.enum_adt(Repr::default(), vec![vec![r64], vec![r64]]);
        let tri_cert = t.enum_adt(Repr::default(), vec![vec![r64], vec![r32], vec![]]);

        let cfg = OptimizeConfig { low_bit_ptr_tagging: true, ..OptimizeConfig::default() };
        let before = layout_opt_stats();
        let mut cx = LayoutCx::with_policy(
            CertToy { inner: t, certified: vec![res_cert, tri_cert] },
            LayoutPolicy::Optimized(cfg),
        );

        let l_res = cx.layout_of(res_cert).unwrap();
        assert_eq!(l_res.size, 8, "certified Result<&u64, &u64> must pack 16B -> 8B!");
        assert!(matches!(l_res.backend_repr, BackendRepr::Scalar(_)));
        assert!(matches!(
            l_res.variants,
            Variants::Multiple {
                tag_encoding: TagEncoding::LowBitPtr { tag_bits: 1, tag_mask: 1, ptr_variant_mask: 0b11 },
                ..
            }
        ));
        assert_eq!(TagEncoding::low_bit_ptr_variant_code(0b11, 0), (true, 0));
        assert_eq!(TagEncoding::low_bit_ptr_variant_code(0b11, 1), (true, 1));
        assert_eq!(TagEncoding::low_bit_ptr_variant_of(0b11, true, 1, 2), Some(1));

        // BONUS: zero-sentinel LowBitPtr preserves the `0` null niche so `Option<Result<&u64, &u64>>` is ALSO 8 bytes!!
        let l_opt = cx.layout_of(opt_res_cert).unwrap();
        assert_eq!(l_opt.size, 8, "Option<Result<&u64, &u64>> must ALSO pack into 8B via preserved null niche!");

        // Uncertified enum MUST stay 16 bytes!
        let l_unc = cx.layout_of(res_uncert).unwrap();
        assert_eq!(l_unc.size, 16, "uncertified enum must never be pointer-tagged!");

        // 2 ptrs + 1 ZST -> 8 bytes via LowBitPtr (`ptr_variant_mask = 0b011`, sentinel 0 for variant 2)!
        let l_tri = cx.layout_of(tri_cert).unwrap();
        assert_eq!(l_tri.size, 8, "certified 2-ptr + 1-ZST enum must pack 16B -> 8B!");
        assert!(matches!(
            l_tri.variants,
            Variants::Multiple {
                tag_encoding: TagEncoding::LowBitPtr { tag_bits: 1, tag_mask: 1, ptr_variant_mask: 0b011 },
                ..
            }
        ));
        assert_eq!(TagEncoding::low_bit_ptr_variant_code(0b011, 2), (false, 0));
        assert_eq!(TagEncoding::low_bit_ptr_variant_of(0b011, false, 0, 3), Some(2));

        // Verify `LayoutOptStats` telemetry tracks certified `LowBitPtr` enums, saved bytes, AND eligibility ratio!
        let after = layout_opt_stats();
        let tagged_delta = after.enums_ptr_tagged.saturating_sub(before.enums_ptr_tagged);
        let saved_delta = after.enum_bytes_saved_ptr_tag.saturating_sub(before.enum_bytes_saved_ptr_tag);
        let elig_delta = after.ptr_tag_eligible_enums.saturating_sub(before.ptr_tag_eligible_enums);
        assert!(tagged_delta >= 2, "expected >= 2 certified LowBitPtr enums recorded, got {tagged_delta}");
        assert!(saved_delta >= 16, "expected >= 16 bytes saved recorded, got {saved_delta}");
        assert!(elig_delta >= tagged_delta, "ptr_tag_eligible ({elig_delta}) must be >= ptr_tagged ({tagged_delta})");
    }

    #[test]
    fn wave114_small_align_niche_edge_packing_shrinks_multi_field_and_nested_struct_enums_24b_to_16b() {
        let mut t = OptToy::default();
        let u64_ = t.int(Integer::I64);
        let char_ = t.add(Kind::Char);
        let u16_ = t.int(Integer::I16);
        let u8_ = t.int(Integer::I8);
        let bool_ = t.add(Kind::Bool);
        let arr15 = t.add(Kind::Array(u8_, Some(15)));

        // 1. Direct multi-field enum:
        //    `Big(u64, char, u16, bool, u8)` (16B exact — 0 spare bytes for tagged!) | `Small([u8; 15])` (15B, align 1).
        //    rustc ONLY tries `largest_niche` (`char`, 4B @ offset 8/12) — `[u8; 15]` cannot fit -> **24B**!
        //    Wave 114 tries `bool` (1B niche) with BOTH ascending (`[bool@0, u8@1, u16@2, char@4, u64@8]`) and
        //    descending (`[u64@0, char@8, u16@12, u8@14, bool@15]`) packing -> **16B (-8B, 33% smaller than rustc!)**!
        let e_direct = t.enum_adt(
            Repr::default(),
            vec![vec![u64_, char_, u16_, bool_, u8_], vec![arr15]],
        );

        // 2. Compact niche-bearing struct `S { a: u64, b: u16, c: u8, flag: bool }` (16B):
        //    Verify Wave 114 pulls `flag: bool` to offset 0 via ascending small-field packing with ZERO bloat
        //    AND `Option<S>` stays 16B!
        let s_inner = t.structure(Repr::default(), vec![u64_, u16_, u8_, bool_], None);
        let opt_s = t.enum_adt(Repr::default(), vec![vec![], vec![s_inner]]);

        let mut base_cx = LayoutCx::with_policy(
            OptToy { kinds: t.kinds.clone(), heats: t.heats.clone() },
            LayoutPolicy::RustcExact,
        );
        assert_eq!(base_cx.layout_of(e_direct).unwrap().size, 24, "baseline rustc layout must be 24B");
        assert_eq!(base_cx.layout_of(opt_s).unwrap().size, 16);

        let mut opt_cx = LayoutCx::with_policy(t, LayoutPolicy::Optimized(OptimizeConfig::default()));
        let l_dir = opt_cx.layout_of(e_direct).unwrap();
        let l_s = opt_cx.layout_of(s_inner).unwrap();
        let l_opt = opt_cx.layout_of(opt_s).unwrap();

        assert_eq!(l_dir.size, 16, "Wave 114 multi-field enum must shrink 24B -> 16B!");
        assert_eq!(l_dir.align, 8);
        assert_eq!(l_s.size, 16);
        assert_eq!(l_s.largest_niche.unwrap().offset, 0, "compact struct niche must pack to offset 0!");
        assert_eq!(l_opt.size, 16, "Option<S> must stay 16B with zero bloat!");
    }

    #[test]
    fn wave115_multi_bit_low_ptr_packs_4_and_8_variants_plus_nested_options_to_8b() {
        struct CertToy {
            inner: OptToy,
            certified: Vec<usize>,
        }
        impl TyCx for CertToy {
            type Ty = usize;
            fn kind(&mut self, t: usize) -> Kind<usize> {
                self.inner.kind(t)
            }
            fn text(&mut self, t: usize) -> String {
                self.inner.text(t)
            }
            fn ptr_tag_cert(&mut self, t: usize) -> Option<ClosedWorldCert> {
                self.certified.contains(&t).then_some(ClosedWorldCert {
                    is_closed_world: true,
                    no_ref_borrow_of_payload: true,
                    no_ffi_escape: true,
                    no_raw_ptr_identity: false,
                })
            }
        }

        let mut t = OptToy::default();
        let u16_ = t.int(Integer::I16);
        let u32_ = t.int(Integer::I32);
        let u64_ = t.int(Integer::I64);
        let r16 = t.add(Kind::Ref(u16_));
        let r32 = t.add(Kind::Ref(u32_));
        let r64 = t.add(Kind::Ref(u64_));

        // 1. `enum NodeRef { Leaf(&u32), Branch(&u32), Meta(&u64), Empty }` (`align >= 4` -> 2 low bits, 8 B!)
        //    PLUS `Option<NodeRef>` ALSO packs to 8 B because sentinel slots `1, 2, 3` stay free niches!
        let node_ref = t.enum_adt(Repr::default(), vec![vec![r32], vec![r32], vec![r64], vec![]]);
        let opt_node_ref = t.enum_adt(Repr::default(), vec![vec![], vec![node_ref]]);

        // 2. `enum Node8 { V0(&u64)..V7(&u64) }` (`align >= 8` -> 3 low bits, 8 ptr variants in 8 B!)
        //    PLUS `Option<Node8>` ALSO packs to 8 B (8 free niches `0..8`, `0` reserved for `None`)!
        let node8 = t.enum_adt(Repr::default(), vec![vec![r64]; 8]);
        let opt_node8 = t.enum_adt(Repr::default(), vec![vec![], vec![node8]]);

        // 3. Mixed ratio: 2 ptrs + 3 ZSTs at `align >= 4` (`ptr_bits = 1`, `zst_bits = 2` -> widens to `tag_bits = 2`!)
        //    PLUS `Option<Mixed>` packs to 8 B via the 4th sentinel slot (`3`)!
        let mixed_2p_3z = t.enum_adt(Repr::default(), vec![vec![r32], vec![r32], vec![], vec![], vec![]]);
        let opt_mixed = t.enum_adt(Repr::default(), vec![vec![], vec![mixed_2p_3z]]);

        // 4. Soundness guard: 3 ptrs at `align == 2` (`avail_low_bits = 1 < needed_bits = 2`) MUST stay 16 B!
        let align2_3p = t.enum_adt(Repr::default(), vec![vec![r16], vec![r16], vec![r16]]);

        let cfg = OptimizeConfig { low_bit_ptr_tagging: true, ..OptimizeConfig::default() };
        let mut cx = LayoutCx::with_policy(
            CertToy { inner: t, certified: vec![node_ref, node8, mixed_2p_3z, align2_3p] },
            LayoutPolicy::Optimized(cfg),
        );

        let l_nr = cx.layout_of(node_ref).unwrap();
        assert_eq!(l_nr.size, 8, "NodeRef (3 ptrs + 1 ZST, align >= 4) must pack 16B -> 8B!");
        assert!(matches!(
            l_nr.variants,
            Variants::Multiple {
                tag_encoding: TagEncoding::LowBitPtr { tag_bits: 2, tag_mask: 0b11, ptr_variant_mask: 0b0111 },
                ..
            }
        ));
        assert_eq!(l_nr.largest_niche.expect("3 free sentinel niches").available(), 3);
        let l_opt_nr = cx.layout_of(opt_node_ref).unwrap();
        assert_eq!(l_opt_nr.size, 8, "Option<NodeRef> must ALSO pack 16B -> 8B via unused sentinel niches!");

        let l_n8 = cx.layout_of(node8).unwrap();
        assert_eq!(l_n8.size, 8, "Node8 (8 ptr variants, align >= 8) must pack 16B -> 8B!");
        assert!(matches!(
            l_n8.variants,
            Variants::Multiple {
                tag_encoding: TagEncoding::LowBitPtr { tag_bits: 3, tag_mask: 0b111, ptr_variant_mask: 0xFF },
                ..
            }
        ));
        assert_eq!(l_n8.largest_niche.expect("8 free niches 0..8").available(), 8);
        for vi in 0..8 {
            assert_eq!(TagEncoding::low_bit_ptr_variant_code(0xFF, vi), (true, vi as u8));
            assert_eq!(TagEncoding::low_bit_ptr_variant_of(0xFF, true, vi as u8, 8), Some(vi));
        }
        let l_opt_n8 = cx.layout_of(opt_node8).unwrap();
        assert_eq!(l_opt_n8.size, 8, "Option<Node8> must ALSO pack 16B -> 8B!");

        let l_mix = cx.layout_of(mixed_2p_3z).unwrap();
        assert_eq!(l_mix.size, 8, "2 ptr + 3 ZST at align >= 4 must widen to 2 tag bits -> 8B!");
        assert!(matches!(
            l_mix.variants,
            Variants::Multiple {
                tag_encoding: TagEncoding::LowBitPtr { tag_bits: 2, tag_mask: 0b11, ptr_variant_mask: 0b00011 },
                ..
            }
        ));
        for z in 0..3 {
            assert_eq!(TagEncoding::low_bit_ptr_variant_code(0b00011, 2 + z), (false, z as u8));
            assert_eq!(TagEncoding::low_bit_ptr_variant_of(0b00011, false, z as u8, 5), Some(2 + z));
        }
        let l_opt_mix = cx.layout_of(opt_mixed).unwrap();
        assert_eq!(l_opt_mix.size, 8, "Option<Mixed2Ptr3Zst> must pack to 8B via 4th sentinel niche!");

        let l_a2 = cx.layout_of(align2_3p).unwrap();
        assert_eq!(l_a2.size, 16, "3 ptrs at align 2 cannot fit in 1 low bit and must stay 16B!");
    }

    #[test]
    fn wave116_multi_layer_rustc_newtype_wrappers_pack_generic_arg_kind_to_8b() {
        struct CertToy {
            inner: OptToy,
            certified: Vec<usize>,
        }
        impl TyCx for CertToy {
            type Ty = usize;
            fn kind(&mut self, t: usize) -> Kind<usize> {
                self.inner.kind(t)
            }
            fn text(&mut self, t: usize) -> String {
                self.inner.text(t)
            }
            fn ptr_tag_cert(&mut self, t: usize) -> Option<ClosedWorldCert> {
                self.certified.contains(&t).then_some(ClosedWorldCert {
                    is_closed_world: true,
                    no_ref_borrow_of_payload: true,
                    no_ffi_escape: true,
                    no_raw_ptr_identity: false,
                })
            }
        }

        let mut t = OptToy::default();
        let u32_ = t.int(Integer::I32);
        let u64_ = t.int(Integer::I64);
        let never_ = t.add(Kind::Never);
        let zst = t.add(Kind::Tuple(vec![]));

        // `WithCachedTypeInfo`: struct { flags: u64, kind: u64 } (align 8)
        let cached_ty_info = t.structure(Repr::default(), vec![u64_, u64_], None);
        let ref_ty_info = t.add(Kind::Ref(cached_ty_info));
        let ref_region_data = t.add(Kind::Ref(u64_));
        let ref_const_data = t.add(Kind::Ref(u32_));

        // `Interned<'tcx, T>(pub &'tcx T, PhantomData)` -> `#[repr(transparent)]`
        let interned_ty = t.structure(Repr { transparent: true, ..Repr::default() }, vec![ref_ty_info, zst], None);
        let interned_reg = t.structure(Repr { transparent: true, ..Repr::default() }, vec![ref_region_data, zst], None);
        let interned_con = t.structure(Repr { transparent: true, ..Repr::default() }, vec![ref_const_data, zst], None);

        // Multi-layer wrappers:
        // - `Ty<'tcx>(Interned<'tcx, WithCachedTypeInfo>)`
        let ty_handle = t.structure(Repr::default(), vec![interned_ty], None);
        // - `#[repr(C)] struct Region<'tcx>(Interned<'tcx, u64>)` (`BackendRepr::Memory`, niche at off 0!)
        let region_handle = t.structure(Repr { c: true, ..Repr::default() }, vec![interned_reg, zst], None);
        // - `Const<'tcx>(Result<Interned<'tcx, u32>, !>)` (single-inhabited-variant enum wrapper!)
        let res_const = t.enum_adt(Repr::default(), vec![vec![interned_con], vec![never_]]);
        let const_handle = t.structure(Repr::default(), vec![res_const], None);

        // Real `Box<u64>` chain: `Box(repr.linear) -> Unique -> NonNull -> Pat(*const u64, 1..)`!
        let raw_u64 = t.add(Kind::RawPtr(u64_));
        let nonnull_pat = t.add(Kind::Pat(raw_u64, WrappingRange { start: 1, end: u64::MAX as u128 }));
        let nonnull_u64 = t.structure(Repr { transparent: true, ..Repr::default() }, vec![nonnull_pat], None);
        let unique_u64 = t.structure(Repr { transparent: true, ..Repr::default() }, vec![nonnull_u64, zst], None);
        let box_u64 = t.structure(Repr { linear: true, ..Repr::default() }, vec![unique_u64, zst], None);

        // `enum GenericArgKind<'tcx> { Lifetime(Region), Type(Ty), Const(Const) }` -> 16B -> 8B!
        let generic_arg_kind =
            t.enum_adt(Repr::default(), vec![vec![region_handle], vec![ty_handle], vec![const_handle]]);
        let opt_generic_arg = t.enum_adt(Repr::default(), vec![vec![], vec![generic_arg_kind]]);

        // `enum AstNode { Expr(Box<u64>), Ty(Ty<'tcx>), Empty }` -> 16B -> 8B!
        let ast_node = t.enum_adt(Repr::default(), vec![vec![box_u64], vec![ty_handle], vec![]]);

        // Soundness guard: standalone `NonNull<u64>` (NOT inside `Box`!) does NOT guarantee alignment -> MUST stay 16B!
        let unaligned_nonnull_enum = t.enum_adt(Repr::default(), vec![vec![nonnull_u64], vec![nonnull_u64]]);

        let cfg = OptimizeConfig { low_bit_ptr_tagging: true, ..OptimizeConfig::default() };
        let mut cx = LayoutCx::with_policy(
            CertToy {
                inner: t,
                certified: vec![generic_arg_kind, ast_node, unaligned_nonnull_enum],
            },
            LayoutPolicy::Optimized(cfg),
        );

        let l_gak = cx.layout_of(generic_arg_kind).unwrap();
        assert_eq!(l_gak.size, 8, "GenericArgKind (3 multi-layer rustc pointer newtypes) must pack 16B -> 8B!");
        assert!(matches!(
            l_gak.variants,
            Variants::Multiple {
                tag_encoding: TagEncoding::LowBitPtr { tag_bits: 2, tag_mask: 0b11, ptr_variant_mask: 0b111 },
                ..
            }
        ));
        let l_opt_gak = cx.layout_of(opt_generic_arg).unwrap();
        assert_eq!(l_opt_gak.size, 8, "Option<GenericArgKind> must ALSO pack to 8B!");

        let l_ast = cx.layout_of(ast_node).unwrap();
        assert_eq!(l_ast.size, 8, "AstNode (Box<u64> + Ty<'tcx> + Empty) must pack 16B -> 8B!");
        assert!(matches!(
            l_ast.variants,
            Variants::Multiple {
                tag_encoding: TagEncoding::LowBitPtr { tag_bits: 1, tag_mask: 0b1, ptr_variant_mask: 0b011 },
                ..
            }
        ));

        let l_nn = cx.layout_of(unaligned_nonnull_enum).unwrap();
        assert_eq!(l_nn.size, 16, "standalone NonNull<u64> without Box alignment guarantee must stay 16B!");
    }

    #[test]
    fn wave117_i04a_hot_cold_clustering_and_hole_fill_on_48b_to_128b_structs() {
        let mut t = OptToy::default();
        let u8_ = t.int(Integer::I8);
        let u16_ = t.int(Integer::I16);
        let u32_ = t.int(Integer::I32);
        let u64_ = t.int(Integer::I64);
        let arr24 = t.add(Kind::Array(u64_, Some(3))); // 24B, align 8

        // 1. 48B struct (straddles cache lines in `Vec<S>`!):
        //    Cold `[u64; 3]` (24B) + Normal `u64` (8B) + Hot `u64` (8B) + Hot `u32` (4B) + Hot `u16` (2B) + Hot `u8` (1B) + Cold `u8` (1B) = 48B exact!
        //    rustc puts Cold `[u64; 3]` at offset 0 (`hot_span_end == 47`), Wave 117 packs ALL 15B of Hot fields
        //    tightly into `[0..15)` with ZERO size bloat!
        let s48 = t.structure(
            Repr::default(),
            vec![arr24, u64_, u64_, u32_, u16_, u8_, u8_],
            Some(vec![
                FieldHeat::Cold,
                FieldHeat::Normal,
                FieldHeat::Hot,
                FieldHeat::Hot,
                FieldHeat::Hot,
                FieldHeat::Hot,
                FieldHeat::Cold,
            ]),
        );

        // 2. 96B mixed-alignment struct where naive Hot-first (2a) would bloat 96B -> 104B because Hot totals 13B
        //    (8+4+1) while Normal has 8× u64 (64B), and Cold has `[u64; 2]` + `u16` + `u8` (19B):
        //    Wave 117 Variant 2d (`greedy_hot_hole_fill_order`) fills the 3B alignment hole after Hot's 13B using
        //    Cold's `u16 + u8`, keeping size == 96B (ZERO bloat!) while packing 100% of Hot fields into `[0..13)`!
        let s96 = t.structure(
            Repr::default(),
            vec![u64_, u64_, u64_, u64_, u64_, u64_, u64_, u64_, u64_, u64_, u64_, u32_, u16_, u8_, u8_],
            Some(vec![
                FieldHeat::Normal,
                FieldHeat::Normal,
                FieldHeat::Normal,
                FieldHeat::Normal,
                FieldHeat::Normal,
                FieldHeat::Normal,
                FieldHeat::Normal,
                FieldHeat::Normal,
                FieldHeat::Cold,
                FieldHeat::Cold,
                FieldHeat::Hot,
                FieldHeat::Hot,
                FieldHeat::Cold,
                FieldHeat::Hot,
                FieldHeat::Cold,
            ]),
        );

        let mut base_cx = LayoutCx::with_policy(
            OptToy { kinds: t.kinds.clone(), heats: t.heats.clone() },
            LayoutPolicy::RustcExact,
        );
        let b48 = base_cx.layout_of(s48).unwrap();
        let b96 = base_cx.layout_of(s96).unwrap();
        assert_eq!(b48.size, 48);
        assert_eq!(b96.size, 96);

        let mut opt_cx = LayoutCx::with_policy(t, LayoutPolicy::Optimized(OptimizeConfig::default()));
        let o48 = opt_cx.layout_of(s48).unwrap();
        let o96 = opt_cx.layout_of(s96).unwrap();
        assert_eq!(o48.size, 48, "48B hot/cold clustering must have ZERO size bloat!");
        assert_eq!(o96.size, 96, "96B greedy hole-fill must have ZERO size bloat!");

        let FieldsShape::Arbitrary { offsets: offs48, .. } = &o48.fields else { panic!() };
        assert!(
            offs48[2] < 16 && offs48[3] < 16 && offs48[4] < 16 && offs48[5] < 16,
            "all 4 Hot fields of 48B struct must cluster into [0..16), got {offs48:?}"
        );

        let FieldsShape::Arbitrary { offsets: offs96, .. } = &o96.fields else { panic!() };
        assert!(
            offs96[10] < 16 && offs96[11] < 16 && offs96[13] < 16,
            "all 3 Hot fields of 96B mixed-align struct must cluster into [0..16) via hole-fill, got {offs96:?}"
        );
    }

    #[test]
    fn wave118_control_flow_and_error_guaranteed_pack_8b_zero_padding() {
        struct CertToy {
            inner: OptToy,
            certified: Vec<usize>,
        }
        impl TyCx for CertToy {
            type Ty = usize;
            fn kind(&mut self, t: usize) -> Kind<usize> {
                self.inner.kind(t)
            }
            fn text(&mut self, t: usize) -> String {
                self.inner.text(t)
            }
            fn ptr_tag_cert(&mut self, t: usize) -> Option<ClosedWorldCert> {
                self.certified.contains(&t).then_some(ClosedWorldCert {
                    is_closed_world: true,
                    no_ref_borrow_of_payload: true,
                    no_ffi_escape: true,
                    no_raw_ptr_identity: false,
                })
            }
        }

        let mut t = OptToy::default();
        let u32_ = t.int(Integer::I32);
        let u64_ = t.int(Integer::I64);
        let unit = t.add(Kind::Tuple(vec![]));
        // `rustc_span::ErrorGuaranteed`: `pub struct ErrorGuaranteed(());` (1-ZST!)
        let error_guaranteed = t.structure(Repr::default(), vec![unit], None);

        // Realistic `rustc` `Ty<'tcx>` & `Region<'tcx>` multi-layer pointer newtypes:
        let cached_ty = t.structure(Repr::default(), vec![u64_, u64_], None);
        let r_ty = t.add(Kind::Ref(cached_ty));
        let r_u64 = t.add(Kind::Ref(u64_));
        let r_u32 = t.add(Kind::Ref(u32_));
        let interned_ty = t.structure(Repr { transparent: true, ..Repr::default() }, vec![r_ty, unit], None);
        let ty_tcx = t.structure(Repr::default(), vec![interned_ty], None);
        let interned_reg = t.structure(Repr { transparent: true, ..Repr::default() }, vec![r_u64, unit], None);
        let region_tcx = t.structure(Repr { c: true, ..Repr::default() }, vec![interned_reg, unit], None);

        // 1. `ControlFlow<&u64, &u32>` (16B -> 8B) + `Option<ControlFlow<&u64, &u32>>` (24B -> 8B)
        //    + `Result<ControlFlow<&u64, &u32>, ErrorGuaranteed>` (24B -> 8B)
        //    + `Option<Result<ControlFlow<&u64, &u32>, ErrorGuaranteed>>` (24B -> 8B — 3 nested enums in ONE 8B reg!)
        let cf_refs = t.enum_adt(Repr::default(), vec![vec![r_u32], vec![r_u64]]);
        let opt_cf_refs = t.enum_adt(Repr::default(), vec![vec![], vec![cf_refs]]);
        let res_cf_err = t.enum_adt(Repr::default(), vec![vec![cf_refs], vec![error_guaranteed]]);
        let opt_res_cf_err = t.enum_adt(Repr::default(), vec![vec![], vec![res_cf_err]]);

        // 2. `ControlFlow<Ty<'tcx>, ()>` -> 8B (zero padding via standard null niche!)
        let cf_ty_unit = t.enum_adt(Repr::default(), vec![vec![unit], vec![ty_tcx]]);

        // 3. `Result<Ty<'tcx>, ErrorGuaranteed>` -> 8B (zero padding via null niche on 1-ZST ErrorGuaranteed!)
        let res_ty_err = t.enum_adt(Repr::default(), vec![vec![ty_tcx], vec![error_guaranteed]]);

        // 4. `ControlFlow<Region<'tcx>, Ty<'tcx>>` + `Option<...>` -> BOTH 8B!
        let cf_reg_ty = t.enum_adt(Repr::default(), vec![vec![ty_tcx], vec![region_tcx]]);
        let opt_cf_reg_ty = t.enum_adt(Repr::default(), vec![vec![], vec![cf_reg_ty]]);

        // 5. `ControlFlow<Ty<'tcx>, (&u32, ErrorGuaranteed)>` -> 8B (ZST stripped in `extract_ptr_variant_shapes`!)
        let cf_ty_pair = t.enum_adt(Repr::default(), vec![vec![r_u32, error_guaranteed], vec![ty_tcx]]);

        // 6. Soundness guard: `ControlFlow<Option<&u64>, &u64>` MUST NOT be LowBitPtr-tagged (`Option` can be 0 -> 16B)!
        let opt_r64 = t.enum_adt(Repr::default(), vec![vec![], vec![r_u64]]);
        let cf_opt_ref = t.enum_adt(Repr::default(), vec![vec![r_u64], vec![opt_r64]]);

        let cfg = OptimizeConfig { low_bit_ptr_tagging: true, ..OptimizeConfig::default() };
        let mut cx = LayoutCx::with_policy(
            CertToy {
                inner: t,
                certified: vec![cf_refs, cf_reg_ty, cf_ty_pair, cf_opt_ref],
            },
            LayoutPolicy::Optimized(cfg),
        );

        for (name, ty_id) in [
            ("ControlFlow<&u64, &u32>", cf_refs),
            ("Option<ControlFlow<&u64, &u32>>", opt_cf_refs),
            ("Result<ControlFlow<&u64, &u32>, ErrorGuaranteed>", res_cf_err),
            ("Option<Result<ControlFlow<&u64, &u32>, ErrorGuaranteed>>", opt_res_cf_err),
            ("ControlFlow<Ty<'tcx>, ()>", cf_ty_unit),
            ("Result<Ty<'tcx>, ErrorGuaranteed>", res_ty_err),
            ("ControlFlow<Region<'tcx>, Ty<'tcx>>", cf_reg_ty),
            ("Option<ControlFlow<Region<'tcx>, Ty<'tcx>>>", opt_cf_reg_ty),
            ("ControlFlow<Ty<'tcx>, (&u32, ErrorGuaranteed)>", cf_ty_pair),
        ] {
            let l = cx.layout_of(ty_id).unwrap();
            assert_eq!(l.size, 8, "{name} MUST pack into 8B with zero padding, got {}B!", l.size);
            assert_eq!(l.align, 8, "{name} align must be 8B!");
        }
        assert_eq!(
            cx.layout_of(cf_opt_ref).unwrap().size,
            16,
            "ControlFlow<Option<&u64>, &u64> can hold 0 and must stay 16B!"
        );
    }

    #[test]
    fn wave119_i05b_cost_aware_high_roi_ptr_tag_filter() {
        // 1. Verify `CONCORDE_PTR_TAG_ENUM` parsing for all modes.
        assert_eq!(PtrTagPolicy::parse_env_value("high_roi"), Some(PtrTagPolicy::HighRoi));
        assert_eq!(PtrTagPolicy::parse_env_value("HIGH-ROI"), Some(PtrTagPolicy::HighRoi));
        assert_eq!(PtrTagPolicy::parse_env_value("roi"), Some(PtrTagPolicy::HighRoi));
        assert_eq!(PtrTagPolicy::parse_env_value("3+"), Some(PtrTagPolicy::HighRoi));
        assert_eq!(PtrTagPolicy::parse_env_value("1"), Some(PtrTagPolicy::All));
        assert_eq!(PtrTagPolicy::parse_env_value("true"), Some(PtrTagPolicy::All));
        assert_eq!(PtrTagPolicy::parse_env_value("0"), None);
        assert_eq!(PtrTagPolicy::parse_env_value("false"), None);
        assert_eq!(PtrTagPolicy::parse_env_value(""), None);

        // 2. Verify `plan_pointer_tagged_enum_with_policy` ROI scoring (`bytes_saved`, `eliminates_sret`, `untag_mask_ops`).
        let cert = ClosedWorldCert {
            is_closed_world: true,
            no_ref_borrow_of_payload: true,
            no_ffi_escape: true,
            no_raw_ptr_identity: false,
        };
        let sp_abi = BackendRepr::ScalarPair {
            a: Scalar::unit(Primitive::Int(Integer::I8, false)),
            b: Scalar::unit(Primitive::Pointer),
            b_offset: 8,
        };
        let two_ptrs = [
            PtrVariantShape::NonNullThinPtr { pointee_align: 8 },
            PtrVariantShape::NonNullThinPtr { pointee_align: 8 },
        ];
        // Bare 2-variant 16B `Result<&u64, &u64>`: accepted by `All`, skipped by `HighRoi`!
        let (_, roi_all) = plan_pointer_tagged_enum_with_policy(
            &Repr::default(),
            &two_ptrs,
            16,
            sp_abi,
            2,
            LayoutTarget::X86_64,
            cert,
            PtrTagPolicy::All,
        )
        .expect("All mode tags 2-variant 16B");
        assert_eq!(roi_all.bytes_saved, 8);
        assert!(!roi_all.eliminates_sret);
        assert_eq!(roi_all.untag_mask_ops, 1);
        assert!(!roi_all.is_high_roi);
        assert!(
            plan_pointer_tagged_enum_with_policy(
                &Repr::default(),
                &two_ptrs,
                16,
                sp_abi,
                2,
                LayoutTarget::X86_64,
                cert,
                PtrTagPolicy::HighRoi,
            )
            .is_none(),
            "HighRoi MUST skip bare 2-variant 16B ScalarPair enum!"
        );

        // 24B -> 8B `sret`-eliminating enum: accepted by `HighRoi` even with 2 variants!
        let (_, roi_sret) = plan_pointer_tagged_enum_with_policy(
            &Repr::default(),
            &two_ptrs,
            24,
            BackendRepr::Memory { sized: true },
            2,
            LayoutTarget::X86_64,
            cert,
            PtrTagPolicy::HighRoi,
        )
        .expect("HighRoi MUST tag 24B->8B sret-eliminating enum");
        assert_eq!(roi_sret.bytes_saved, 16);
        assert!(roi_sret.eliminates_sret);
        assert!(roi_sret.promotes_memory_to_scalar);
        assert!(roi_sret.is_high_roi);

        // 3. End-to-end `LayoutCx` test with `PtrTagPolicy::HighRoi`:
        struct RoiCertToy {
            inner: OptToy,
            certified: Vec<usize>,
        }
        impl TyCx for RoiCertToy {
            type Ty = usize;
            fn kind(&mut self, t: usize) -> Kind<usize> {
                self.inner.kind(t)
            }
            fn text(&mut self, t: usize) -> String {
                self.inner.text(t)
            }
            fn ptr_tag_cert(&mut self, t: usize) -> Option<ClosedWorldCert> {
                self.certified.contains(&t).then_some(ClosedWorldCert {
                    is_closed_world: true,
                    no_ref_borrow_of_payload: true,
                    no_ffi_escape: true,
                    no_raw_ptr_identity: false,
                })
            }
        }

        let mut t = OptToy::default();
        let u64_ = t.int(Integer::I64);
        let never_ = t.add(Kind::Never);
        let r_u64 = t.add(Kind::Ref(u64_));
        let res_2 = t.enum_adt(Repr::default(), vec![vec![r_u64], vec![r_u64]]);
        let res_2_dead = t.enum_adt(Repr::default(), vec![vec![r_u64], vec![r_u64], vec![never_]]);
        let generic_arg_3 = t.enum_adt(Repr::default(), vec![vec![r_u64], vec![r_u64], vec![r_u64]]);
        let opt_generic_arg = t.enum_adt(Repr::default(), vec![vec![], vec![generic_arg_3]]);
        let node_ref_3 = t.enum_adt(Repr::default(), vec![vec![r_u64], vec![r_u64], vec![]]);
        let opt_node_ref = t.enum_adt(Repr::default(), vec![vec![], vec![node_ref_3]]);

        let cfg_hi = OptimizeConfig {
            low_bit_ptr_tagging: true,
            ptr_tag_policy: PtrTagPolicy::HighRoi,
            ..OptimizeConfig::default()
        };
        let mut cx_hi = LayoutCx::with_policy(
            RoiCertToy { inner: t, certified: vec![res_2, res_2_dead, generic_arg_3, node_ref_3] },
            LayoutPolicy::Optimized(cfg_hi),
        );
        // Bare 2-variant `Result<&u64, &u64>` & 2-inhabited+Never enum stay 16B (0 untag-mask tax!).
        assert_eq!(cx_hi.layout_of(res_2).unwrap().size, 16);
        assert_eq!(cx_hi.layout_of(res_2_dead).unwrap().size, 16);
        // 3-variant `GenericArgKind`, `Option<GenericArgKind>`, `NodeRef`, `Option<NodeRef>` ALL pack into 8B!
        assert_eq!(cx_hi.layout_of(generic_arg_3).unwrap().size, 8);
        assert_eq!(cx_hi.layout_of(opt_generic_arg).unwrap().size, 8);
        assert_eq!(cx_hi.layout_of(node_ref_3).unwrap().size, 8);
        assert_eq!(cx_hi.layout_of(opt_node_ref).unwrap().size, 8);
    }

    #[test]
    fn wave120_small_payload_and_niche_enums_zero_wasted_padding() {
        let mut t = OptToy::default();
        let u8_ = t.int(Integer::I8);
        let u16_ = t.int(Integer::I16);
        let u32_ = t.int(Integer::I32);
        let u64_ = t.int(Integer::I64);
        let bool_ = t.add(Kind::Bool);

        // 1. Standard small-payload enums: verify exact optimal sizes (zero wasted padding!)
        let opt_u8 = t.enum_adt(Repr::default(), vec![vec![], vec![u8_]]);
        let opt_bool = t.enum_adt(Repr::default(), vec![vec![], vec![bool_]]);
        let res_u16_u8 = t.enum_adt(Repr::default(), vec![vec![u16_], vec![u8_]]);
        let enum_u32_bool_u16_u8 = t.enum_adt(Repr::default(), vec![vec![u32_, bool_], vec![u16_, u8_]]);

        // 2. Wave 120 `I-05a` zero-padding breakthroughs (all shrink strictly smaller than `rustc`!):
        //    - `Enum { A(u16, u8, bool), B(u16, u8) }`: rustc = 6B -> Concorde = 4B (-33%, 0 padding!)
        //    - `Enum { A(u32, u16, u8, bool), B(u32, u16, u8) }`: rustc = 12B -> Concorde = 8B (-33%, 0 padding!)
        //    - `Enum { A(u64, u32, u16, u8, bool), B(u64, u32, u16, u8) }`: rustc = 24B (sret!) -> Concorde = 16B (-33%, 0 padding!)
        let e_4b = t.enum_adt(Repr::default(), vec![vec![u16_, u8_, bool_], vec![u16_, u8_]]);
        let e_8b = t.enum_adt(Repr::default(), vec![vec![u32_, u16_, u8_, bool_], vec![u32_, u16_, u8_]]);
        let e_16b = t.enum_adt(
            Repr::default(),
            vec![vec![u64_, u32_, u16_, u8_, bool_], vec![u64_, u32_, u16_, u8_]],
        );

        // 3. Soundness guard: `B(StructWithTailPad)` where `struct S { a: u16, b: u8 }` has `S.size == 4`
        //    MUST NOT pack `S` at offset 0 overlapping `bool@3` (because `&mut S` writes all 4 bytes of `S`!).
        let st_u16_u8 = t.structure(Repr::default(), vec![u16_, u8_], None);
        let e_sound_struct = t.enum_adt(Repr::default(), vec![vec![u16_, u8_, bool_], vec![st_u16_u8]]);

        let mut base_cx = LayoutCx::new(OptToy { kinds: t.kinds.clone(), heats: t.heats.clone() });
        let mut opt_cx = LayoutCx::with_policy(t, LayoutPolicy::Optimized(OptimizeConfig::default()));

        assert_eq!(opt_cx.layout_of(opt_u8).unwrap().size, 2);
        assert_eq!(opt_cx.layout_of(opt_bool).unwrap().size, 1);
        assert_eq!(opt_cx.layout_of(res_u16_u8).unwrap().size, 4);
        assert_eq!(opt_cx.layout_of(enum_u32_bool_u16_u8).unwrap().size, 8);

        assert_eq!(base_cx.layout_of(e_4b).unwrap().size, 6);
        assert_eq!(opt_cx.layout_of(e_4b).unwrap().size, 4, "A(u16,u8,bool)|B(u16,u8) must shrink 6B -> 4B!");
        assert_eq!(base_cx.layout_of(e_8b).unwrap().size, 12);
        assert_eq!(opt_cx.layout_of(e_8b).unwrap().size, 8, "A(u32,u16,u8,bool)|B(u32,u16,u8) must shrink 12B -> 8B!");
        assert_eq!(base_cx.layout_of(e_16b).unwrap().size, 24);
        assert_eq!(opt_cx.layout_of(e_16b).unwrap().size, 16, "A(u64..bool)|B(u64..u8) must shrink 24B -> 16B!");

        // Soundness check: single-field `Struct { u16, u8 }` (`size == 4`) MUST stay 6B so `*mut S` never clobbers niche!
        assert_eq!(
            opt_cx.layout_of(e_sound_struct).unwrap().size,
            6,
            "single-field 4B struct payload MUST NOT overlap niche byte!"
        );
    }

    #[test]
    fn wave121_suffix_niche_and_interior_niche_split_pack_result_and_repr_c_structs() {
        let mut t = OptToy::default();
        let u8_ = t.int(Integer::I8);
        let u16_ = t.int(Integer::I16);
        let u32_ = t.int(Integer::I32);
        let u64_ = t.int(Integer::I64);
        let bool_ = t.add(Kind::Bool);
        let repr_c = Repr { c: true, ..Repr::default() };

        // 1. Suffix-niche `#[repr(C)] struct TailNiche8 { a: u32, b: u16, c: u8, flag: bool }` (size=8, niche LOCKED at 7!)
        //    Secondary variant `B(bool, u32, u16)` has `univariant` size 12 (due to `NicheBias::Start` putting `bool@0`!),
        //    so rustc bloats `Enum { A(TailNiche8), B(bool, u32, u16) }` to 16B!
        //    Wave 121 suffix-niche packing places `B` as `[u32@0, u16@4, bool@6]` (`data_end = 7 <= 7`) -> **8 B (-50%!!)**!
        let tail_niche_8 = t.structure(repr_c, vec![u32_, u16_, u8_, bool_], None);
        let e_suffix_8 = t.enum_adt(Repr::default(), vec![vec![tail_niche_8], vec![bool_, u32_, u16_]]);

        // 2. Suffix-niche `Result<#[repr(C)] TailNiche16, (bool, u64, u32, u16)>` (`size = 16`, niche LOCKED at 15!):
        //    rustc bloats to 24B (`sret`!) -> Wave 121 packs into **16 B (-33%, eliminates `sret`!)**!
        let tail_niche_16 = t.structure(repr_c, vec![u64_, u32_, u16_, u8_, bool_], None);
        let e_suffix_16 = t.enum_adt(Repr::default(), vec![vec![tail_niche_16], vec![bool_, u64_, u32_, u16_]]);

        // 3. Interior-niche `#[repr(C)] struct MidNiche8 { a: u32, flag: bool, b: u16 }` (`u32@0..4, flag@4, b@6..8`, niche@4!):
        //    Secondary variant `B(u32, u16)` splits cleanly around `niche@4` into `u32@0..4` + `u16@6..8` -> **8 B (-33%!!)**!
        let mid_niche_8 = t.structure(repr_c, vec![u32_, bool_, u16_], None);
        let e_mid_8 = t.enum_adt(Repr::default(), vec![vec![mid_niche_8], vec![u32_, u16_]]);

        // 4. `Result<StructWithNiche8, u16>` (`StructWithNiche8 = { u32, u16, u8, bool }`, `SmallErr = u16`): **8 B**!
        let e_res_small_err = t.enum_adt(Repr::default(), vec![vec![tail_niche_8], vec![u16_]]);

        let mut base_cx = LayoutCx::new(OptToy { kinds: t.kinds.clone(), heats: t.heats.clone() });
        let mut opt_cx = LayoutCx::with_policy(t, LayoutPolicy::Optimized(OptimizeConfig::default()));

        assert!(base_cx.layout_of(e_suffix_8).unwrap().size >= 12);
        let l_s8 = opt_cx.layout_of(e_suffix_8).unwrap();
        assert_eq!(l_s8.size, 8, "suffix-niche enum must pack into 8B, got {}B!", l_s8.size);

        assert_eq!(base_cx.layout_of(e_suffix_16).unwrap().size, 24);
        let l_s16 = opt_cx.layout_of(e_suffix_16).unwrap();
        assert_eq!(l_s16.size, 16, "suffix-niche 16B enum must shrink 24B -> 16B, got {}B!", l_s16.size);

        assert_eq!(base_cx.layout_of(e_mid_8).unwrap().size, 12);
        let l_m8 = opt_cx.layout_of(e_mid_8).unwrap();
        assert_eq!(l_m8.size, 8, "interior-niche split enum must shrink 12B -> 8B, got {}B!", l_m8.size);
        let Variants::Multiple { variants, .. } = &l_m8.variants else { panic!() };
        assert_eq!(variants[1].field_offsets, vec![0, 6], "B(u32, u16) must split around niche@4 -> [0, 6]!");

        assert_eq!(opt_cx.layout_of(e_res_small_err).unwrap().size, 8);
    }

    #[test]
    fn wave125_32b_to_96b_struct_niche_edge_and_small_variant_niche_enum_shrink() {
        let mut t = OptToy::default();
        let u8_ = t.int(Integer::I8);
        let u32_ = t.int(Integer::I32);
        let u64_ = t.int(Integer::I64);
        let ref_u64 = t.add(Kind::Ref(u64_));
        let repr_c = Repr { c: true, ..Repr::default() };

        // 1. 64B `rustc`-style struct with TWO `Hot` 8B fields (`hot_id: u64` + `hot_ptr: &u64`) + 48B Normal/Cold:
        //    Previously `greedy_hot_hole_fill_order` placed `hot_id@0, hot_ptr@8` (`niche@8`, interior!),
        //    so `enum Outer { A(Inner64), B(NonSplit56) }` bloated from `64B -> 72B` (2 cache lines)!
        //    Wave 125 niche-first tie-breaking anchors `hot_ptr@0` -> `Outer` shrinks `72B -> 64B` (1 cache line!)!
        let inner64 = t.structure(
            Repr::default(),
            vec![u64_, ref_u64, u64_, u64_, u64_, u64_, u64_, u64_],
            Some(vec![
                FieldHeat::Hot,    // hot_id (no niche)
                FieldHeat::Hot,    // hot_ptr (NonNull niche -> MUST land at offset 0!)
                FieldHeat::Normal,
                FieldHeat::Normal,
                FieldHeat::Normal,
                FieldHeat::Cold,
                FieldHeat::Cold,
                FieldHeat::Cold,
            ]),
        );
        let non_split_56 = t.structure(repr_c, vec![u64_; 7], None);
        let outer_64 = t.enum_adt(Repr::default(), vec![vec![inner64], vec![non_split_56]]);

        // 2. 64B enum whose largest variants (`S60` = `[u32; 15]` 60B, `NonSplit56` = `[u64; 7]` 56B) have NO niches,
        //    while a SMALLER variant `C(u64, char)` (`size = 16 < max_size = 60`!) donates its tail-anchored `char@60`
        //    niche (`4.29B` available values vs `tagged`'s `253`!) -> wrapping `Inner` in a 300-variant outer enum
        //    `Outer300` stays **64 B (1 cache line!)** instead of bloating to **72 B (2 cache lines, -8 B!!)**!
        let char_ = t.add(Kind::Char);
        let s60_c = t.structure(repr_c, vec![u32_; 15], None);
        let e_small_donor = t.enum_adt(
            Repr::default(),
            vec![vec![s60_c], vec![non_split_56], vec![u64_, char_], vec![u8_]],
        );
        let mut outer300_vars = vec![vec![e_small_donor]];
        for _ in 0..300 {
            outer300_vars.push(vec![]);
        }
        let outer_300 = t.enum_adt(Repr::default(), outer300_vars);

        let mut base_cx = LayoutCx::new(OptToy { kinds: t.kinds.clone(), heats: t.heats.clone() });
        let mut opt_cx = LayoutCx::with_policy(t, LayoutPolicy::Optimized(OptimizeConfig::default()));
        let l_inner = opt_cx.layout_of(inner64).unwrap();
        assert_eq!(l_inner.size, 64);
        assert_eq!(
            l_inner.largest_niche.unwrap().offset,
            0,
            "64B hot/cold struct must anchor its Hot niche field at offset 0!"
        );
        let l_outer = opt_cx.layout_of(outer_64).unwrap();
        assert_eq!(
            l_outer.size, 64,
            "Outer {{ A(Inner64), B(NonSplit56) }} must fit in ONE 64B cache line, got {}B!",
            l_outer.size
        );
        let l_donor = opt_cx.layout_of(e_small_donor).unwrap();
        assert_eq!(l_donor.size, 64, "small-variant tail-niche enum must pack into 64B!");
        assert!(
            matches!(l_donor.variants, Variants::Multiple { tag_encoding: TagEncoding::Niche { untagged_variant: 2, .. }, .. }),
            "smaller variant 2 (`C(u64, char)`) must donate its tail-anchored 4.29B-niche char at offset 60!"
        );
        assert_eq!(base_cx.layout_of(outer_300).unwrap().size, 72, "stock rustc bloats Outer300 to 72B!");
        assert_eq!(
            opt_cx.layout_of(outer_300).unwrap().size,
            64,
            "Wave 125 small-variant tail-niche donation keeps Outer300 in ONE 64B cache line (-8B)!"
        );
    }

    #[test]
    fn wave126_i05b_high_roi_rustc_16b_to_8b_enum_audit() {
        struct CertToy {
            inner: OptToy,
            certified: Vec<usize>,
        }
        impl TyCx for CertToy {
            type Ty = usize;
            fn kind(&mut self, t: usize) -> Kind<usize> {
                self.inner.kind(t)
            }
            fn text(&mut self, t: usize) -> String {
                self.inner.text(t)
            }
            fn ptr_tag_cert(&mut self, t: usize) -> Option<ClosedWorldCert> {
                self.certified.contains(&t).then_some(ClosedWorldCert {
                    is_closed_world: true,
                    no_ref_borrow_of_payload: true,
                    no_ffi_escape: true,
                    no_raw_ptr_identity: false,
                })
            }
        }

        let mut t = OptToy::default();
        let u64_ = t.int(Integer::I64);
        let u32_ = t.int(Integer::I32);
        let never_ = t.add(Kind::Never);
        let zst_priv = t.structure(Repr::default(), vec![], None);

        // `rustc_middle::ty` Interned-wrapped pointers (`align == 8`): `Ty`, `Region`, `Const`.
        let r_ty_data = t.add(Kind::Ref(u64_));
        let r_reg_data = t.add(Kind::Ref(u64_));
        let r_const_data = t.add(Kind::Ref(u64_));
        let intern_ty = t.structure(Repr::default(), vec![r_ty_data, zst_priv], None);
        let intern_reg = t.structure(Repr::default(), vec![r_reg_data, zst_priv], None);
        let intern_const = t.structure(Repr::default(), vec![r_const_data, zst_priv], None);

        // 1. `GenericArgKind<'tcx>` (`Lifetime | Type | Const`): 3 ptrs -> 16B -> 8B under HighRoi, fast-path 1-op AND,
        //    preserves 4 outer niches so `Option<GenericArgKind>` stays 8B!
        let generic_arg_kind =
            t.enum_adt(Repr::default(), vec![vec![intern_reg], vec![intern_ty], vec![intern_const]]);
        let opt_generic_arg = t.enum_adt(Repr::default(), vec![vec![], vec![generic_arg_kind]]);

        // 2. `TermKind<'tcx>` (`Ty | Const`): 2 ptrs, 16B ScalarPair -> SKIPPED by HighRoi (untag tax), 8B under All.
        let term_kind = t.enum_adt(Repr::default(), vec![vec![intern_ty], vec![intern_const]]);

        // 3. `Node { Leaf(&u64), Branch(&u32), Empty }`: 2 ptrs + 1 ZST (ptrs-first) -> 16B -> 8B under HighRoi,
        //    fast-path 1-csel decode, preserves 1 outer niche so `Option<Node>` stays 8B!
        let r_u32 = t.add(Kind::Ref(u32_));
        let node_ptrs_first = t.enum_adt(Repr::default(), vec![vec![r_ty_data], vec![r_u32], vec![]]);
        let opt_node = t.enum_adt(Repr::default(), vec![vec![], vec![node_ptrs_first]]);

        // 4. `ZstFirst { Empty, A(&u64), B(&u64) }`: 16B -> 8B under HighRoi, flagged as non-fast-path decode!
        let node_zst_first = t.enum_adt(Repr::default(), vec![vec![], vec![r_ty_data], vec![r_reg_data]]);

        // 5. `WithUninhabited { A(&u64), B(&u64), Impossible((u64, u64, !)) }` (Wave 126):
        //    Uninhabited 16B payload no longer blocks `extract_ptr_variant_shapes` -> shrinks `16B -> 8B`!
        let big_uninhab = t.structure(Repr::default(), vec![u64_, u64_, never_], None);
        let with_uninhab = t.enum_adt(Repr::default(), vec![vec![r_ty_data], vec![r_reg_data], vec![big_uninhab]]);

        // 6. Soundness guard: `UnsafeCell<&u64>` MUST NOT be peeled!
        let unsafe_cell_ref = t.add(Kind::Adt(Rc::new(Adt {
            kind: AdtKind::Struct,
            repr: Repr::default(),
            variants: vec![vec![r_ty_data]],
            discrs: vec![],
            maybe_unsized: false,
            special_no_niche: true,
        })));
        let enum_with_cell = t.enum_adt(Repr::default(), vec![vec![unsafe_cell_ref], vec![r_reg_data], vec![]]);

        let cert_ids = vec![generic_arg_kind, term_kind, node_ptrs_first, node_zst_first, with_uninhab, enum_with_cell];
        let cfg_roi = OptimizeConfig {
            low_bit_ptr_tagging: true,
            ptr_tag_policy: PtrTagPolicy::HighRoi,
            ..OptimizeConfig::default()
        };
        let mut cx_roi = LayoutCx::with_policy(
            CertToy { inner: OptToy { kinds: t.kinds.clone(), heats: t.heats.clone() }, certified: cert_ids.clone() },
            LayoutPolicy::Optimized(cfg_roi),
        );
        let mut cx_all = LayoutCx::with_policy(
            CertToy { inner: t, certified: cert_ids },
            LayoutPolicy::Optimized(OptimizeConfig {
                low_bit_ptr_tagging: true,
                ptr_tag_policy: PtrTagPolicy::All,
                ..OptimizeConfig::default()
            }),
        );

        assert_eq!(cx_roi.layout_of(generic_arg_kind).unwrap().size, 8, "GenericArgKind must pack 16B -> 8B under HighRoi!");
        assert_eq!(cx_roi.layout_of(opt_generic_arg).unwrap().size, 8, "Option<GenericArgKind> must stay 8B!");
        assert_eq!(cx_roi.layout_of(term_kind).unwrap().size, 16, "2-variant TermKind ScalarPair skipped by HighRoi!");
        assert_eq!(cx_all.layout_of(term_kind).unwrap().size, 8, "TermKind packs 16B -> 8B under All!");
        assert_eq!(cx_roi.layout_of(node_ptrs_first).unwrap().size, 8, "3-variant ptrs-first Node packs 16B -> 8B!");
        assert_eq!(cx_roi.layout_of(opt_node).unwrap().size, 8, "Option<Node> stays 8B via remaining sentinel niche!");
        assert_eq!(cx_roi.layout_of(node_zst_first).unwrap().size, 8, "3-variant ZST-first Node packs 16B -> 8B!");
        assert_eq!(cx_all.layout_of(with_uninhab).unwrap().size, 8, "uninhabited wide variant must not block 16B -> 8B!");
        assert_eq!(cx_roi.layout_of(enum_with_cell).unwrap().size, 16, "UnsafeCell<&T> MUST NOT be pointer-tagged!");

        // Verify exact `PtrTagRoi` telemetry on `decode_is_fast_path` & `preserves_outer_niche`!
        let cert = ClosedWorldCert {
            is_closed_world: true,
            no_ref_borrow_of_payload: true,
            no_ffi_escape: true,
            no_raw_ptr_identity: false,
        };
        let p_fast = plan_pointer_tagged_enum(
            &Repr::default(),
            &[
                PtrVariantShape::NonNullThinPtr { pointee_align: 8 },
                PtrVariantShape::NonNullThinPtr { pointee_align: 4 },
                PtrVariantShape::Zst,
            ],
            16,
            LayoutTarget::X86_64,
            cert,
        )
        .unwrap();
        let roi_fast = assess_ptr_tag_roi(&p_fast, BackendRepr::Memory { sized: true }, 3);
        assert!(roi_fast.is_high_roi && roi_fast.decode_is_fast_path && roi_fast.preserves_outer_niche);

        let p_zst_first = plan_pointer_tagged_enum(
            &Repr::default(),
            &[
                PtrVariantShape::Zst,
                PtrVariantShape::NonNullThinPtr { pointee_align: 8 },
                PtrVariantShape::NonNullThinPtr { pointee_align: 8 },
            ],
            16,
            LayoutTarget::X86_64,
            cert,
        )
        .unwrap();
        let roi_zst_first = assess_ptr_tag_roi(&p_zst_first, BackendRepr::Memory { sized: true }, 3);
        assert!(roi_zst_first.is_high_roi && !roi_zst_first.decode_is_fast_path && roi_zst_first.preserves_outer_niche);
    }

    #[test]
    fn wave128_16b_to_32b_ldp_pair_alignment_and_zero_internal_pad() {
        let mut t = OptToy::default();
        let u8_ = t.int(Integer::I8);
        let u32_ = t.int(Integer::I32);
        let u64_ = t.int(Integer::I64);
        let ptr64 = t.add(Kind::Ref(u64_));

        // 1. 32B struct `{ tag: u8 (Hot), a: u64 (Normal), b: u64 (Normal), c: u32 (Hot), d: u32 (Normal) }`:
        //    8B fields `a, b` MUST pair at `[0, 8]` (16B-aligned `ldp x0, x1`), 4B fields `c, d` at `[16, 20]`
        //    (8B-aligned `ldp w0, w1`), and `tag` at `24` with ZERO internal padding!
        let s32 = t.structure(
            Repr::default(),
            vec![u8_, u64_, u64_, u32_, u32_],
            Some(vec![FieldHeat::Hot, FieldHeat::Normal, FieldHeat::Normal, FieldHeat::Hot, FieldHeat::Normal]),
        );

        // 2. 24B struct `{ flag: u8 (Hot), ptr: &u64 (Hot, niche!), len: u64 (Hot) }`:
        //    `ptr@0` (niche-edge 0!) + `len@8` (`ldp x0, x1` at 16B-aligned offset 0!) + `flag@16`, ZERO internal pad!
        let s24 = t.structure(
            Repr::default(),
            vec![u8_, ptr64, u64_],
            Some(vec![FieldHeat::Hot, FieldHeat::Hot, FieldHeat::Hot]),
        );

        let mut opt_cx = LayoutCx::with_policy(t, LayoutPolicy::Optimized(OptimizeConfig::default()));
        let l32 = opt_cx.layout_of(s32).unwrap();
        assert_eq!(l32.size, 32);
        let offs32 = candidate_offsets(&l32);
        let mut f8: Vec<u64> = vec![offs32[1], offs32[2]];
        f8.sort_unstable();
        assert_eq!(f8, vec![0, 8], "32B struct must pair 8B fields at 16B-aligned [0, 8] for `ldp x, x`! got {offs32:?}");
        let mut f4: Vec<u64> = vec![offs32[3], offs32[4]];
        f4.sort_unstable();
        assert_eq!(f4, vec![16, 20], "32B struct must pair 4B fields at 8B-aligned [16, 20] for `ldp w, w`! got {offs32:?}");
        assert_eq!(offs32[0], 24, "1B tag must sit at offset 24 (0 internal padding)! got {offs32:?}");

        let l24 = opt_cx.layout_of(s24).unwrap();
        assert_eq!(l24.size, 24);
        let offs24 = candidate_offsets(&l24);
        assert_eq!(offs24[1], 0, "niche-bearing &u64 must anchor at offset 0! got {offs24:?}");
        assert_eq!(offs24[2], 8, "second 8B field must sit at offset 8 for 16B-aligned `ldp x, x`! got {offs24:?}");
        assert_eq!(offs24[0], 16, "1B flag must sit at offset 16 (0 internal padding)! got {offs24:?}");
    }

    #[test]
    fn wave129_64b_to_128b_cl0_hot_packing_with_u128_gap_fill() {
        let mut t = OptToy::default();
        let u8_ = t.int(Integer::I8);
        let u32_ = t.int(Integer::I32);
        let u64_ = t.int(Integer::I64);
        let u128_ = t.int(Integer::I128); // align 16 (`Fingerprint` / `StableCrateId` in rustc!)
        let ptr64 = t.add(Kind::Ref(u64_));
        let cold32 = t.add(Kind::Array(u64_, Some(4))); // 32B cold diagnostic payload

        // 80B (`align 16`) rustc-like struct:
        // `normal_fp: u128`, `hot_ptr: &u64`, `hot_len: u64`, `hot_id: u32`, `hot_tag: u8`,
        // `norm_u32: u32`, `norm_u8: u8`, `cold_diag: [u64; 4]` (raw 74B -> 80B).
        // Stock rustc puts `u128@0`, `cold_diag@32..64`, evicting `hot_id` & `hot_tag` to CL1 (`>= 64`)!
        // Wave 129 gap-fill packs `norm_u8` + `norm_u32` into `[21..32)` before `u128@32..48` -> ZERO size bloat (80B),
        // 100% of Hot fields in `[0..21)`, and cuts Cold bytes in CL0 in half (`32B -> 16B`)!
        let fields = vec![u128_, ptr64, u64_, u32_, u8_, u32_, u8_, cold32];
        let heats = vec![
            FieldHeat::Normal,
            FieldHeat::Hot,
            FieldHeat::Hot,
            FieldHeat::Hot,
            FieldHeat::Hot,
            FieldHeat::Normal,
            FieldHeat::Normal,
            FieldHeat::Cold,
        ];
        let s80 = t.structure(Repr::default(), fields.clone(), Some(heats.clone()));

        let mut base_cx = LayoutCx::new(OptToy { kinds: t.kinds.clone(), heats: t.heats.clone() });
        let mut opt_cx = LayoutCx::with_policy(t, LayoutPolicy::Optimized(OptimizeConfig::default()));

        let l_base = base_cx.layout_of(s80).unwrap();
        let l_opt = opt_cx.layout_of(s80).unwrap();
        assert_eq!(l_base.size, 80);
        assert_eq!(l_opt.size, 80, "80B u128 struct must pack Hot fields in CL0 with ZERO bloat!");
        assert_eq!(l_opt.align, 16);

        let f_layouts: Vec<L> = fields.iter().map(|&ft| opt_cx.layout_of(ft).unwrap()).collect();
        let (base_hot_cl0, base_cold_cl0) = cache_line_score(candidate_offsets(&l_base), &f_layouts, &heats, 64);
        let (opt_hot_cl0, opt_cold_cl0) = cache_line_score(candidate_offsets(&l_opt), &f_layouts, &heats, 64);
        assert!(base_hot_cl0 < 21, "stock rustc evicts hot_id/hot_tag past byte 64 (got {base_hot_cl0})!");
        assert_eq!(opt_hot_cl0, 21, "ALL 21B of Hot fields must live inside CL0 [0..64)!");
        assert!(
            opt_cold_cl0 < base_cold_cl0,
            "Cold bytes in CL0 must shrink ({base_cold_cl0}B -> {opt_cold_cl0}B)!"
        );
    }

    #[test]
    fn wave130_tagged_enum_variant_hot_cold_cl0_packing() {
        let mut t = OptToy::default();
        let u64_ = t.int(Integer::I64);
        let u8_ = t.int(Integer::I8);
        // Odd multiples of 8B (`40B`, `72B`) share `trailing_zeros() == 3` with `u64` (like `String`/`Vec` 24B
        // or `rustc`/`nu` 40B/56B/72B diagnostic sub-structs!), so stock `rustc` keeps them BEFORE `hot_val: u64`!
        let cold40 = t.add(Kind::Array(u64_, Some(5))); // 40B cold sub-aggregate (`align 8`, `tz = 3`)
        let cold72 = t.add(Kind::Array(u64_, Some(9))); // 72B cold sub-aggregate (`align 8`, `tz = 3`)

        // Tagged enum mirroring Nushell `Value` / `rustc` `Expr` variants:
        // - Variant 0 (`56B`): `(cold40: [u64; 5], hot_val: u64)` -> stock puts `cold40@8..48`, `hot_val@48..56`.
        //   Wave 130 packs `hot_val@8..16` right behind the tag at `[0..8)` and pushes `cold40@16..56`!
        // - Variant 1 (`88B`): `(cold72: [u64; 9], hot_ptr: u64)` -> stock evicts `hot_ptr@80..88` into CL1 (`>= 64`)!
        //   Wave 130 promotes `hot_ptr@8..16` right into CL0 `[0..16)` with ZERO size bloat (`88B`, `align 8`)!
        // - Variant 2 (`16B`): `(u64, u8)` -> forces `TagEncoding::Direct` (`min_ity = I8`, `start_align = 1`).
        let e = t.enum_adt(
            Repr::default(),
            vec![vec![cold40, u64_], vec![cold72, u64_], vec![u64_, u8_]],
        );

        let mut base_cx = LayoutCx::new(OptToy { kinds: t.kinds.clone(), heats: t.heats.clone() });
        let mut opt_cx = LayoutCx::with_policy(t, LayoutPolicy::Optimized(OptimizeConfig::default()));

        let l_base = base_cx.layout_of(e).unwrap();
        let l_opt = opt_cx.layout_of(e).unwrap();
        assert_eq!(l_base.size, 88);
        assert_eq!(l_opt.size, 88, "tagged enum must have ZERO size bloat!");
        assert_eq!(l_opt.align, l_base.align);

        let Variants::Multiple { variants: ref v_base, tag: tag_base, .. } = l_base.variants else {
            panic!("expected Multiple variants");
        };
        let Variants::Multiple { variants: ref v_opt, tag: tag_opt, .. } = l_opt.variants else {
            panic!("expected Multiple variants");
        };
        assert_eq!(tag_opt.size(), tag_base.size(), "tag size must not change!");
        assert_eq!(v_base[0].field_offsets[1], 48);
        assert_eq!(v_opt[0].field_offsets[1], 8, "56B variant hot scalar must pack at offset 8 right behind tag!");
        assert_eq!(v_base[1].field_offsets[1], 80);
        assert_eq!(v_opt[1].field_offsets[1], 8, "88B variant hot scalar must move from CL1 (80) into CL0 (8)!");
    }

    #[test]
    fn wave131_multi_data_niche_scalar_pair_head_anchor_and_certified_tail_padding_tag_reuse() {
        // 1. Multi-data-variant `TagEncoding::Niche` (100% unconditionally sound, NO cert needed!):
        //    (a) `enum HeapOrInline { Heap(VecLike24), Inline(u64, u64) }`: `32 B -> 24 B`!
        //    (b) `enum PtrOrInt { Ptr(NonNull, u64), Int(u64) }`: `16 B` promoted to `BackendRepr::ScalarPair`!
        //    (c) `enum SmallOrBig { Small(NonNull), Big(u8, u16, u32, u64) }`: head-anchored `24 B -> 16 B`!
        {
            let mut t = OptToy::default();
            let u64_ = t.int(Integer::I64);
            let u16_ = t.int(Integer::I16);
            let u8_ = t.int(Integer::I8);
            let nn = t.add(Kind::Ref(u8_)); // 8B NonNull pointer niche (`0`)
            // `#[repr(C)] struct VecMid { cap: u64, ptr: NonNull<u8>, len: u64 }`: `ptr` sits at interior offset 8!
            // Stock `rustc` cannot split `Inline(u64, u64)` around interior offset 8 (`32 B`), while Wave 131
            // packs `Inline`'s two `u64`s into `[0..8)` and `[16..24)` -> `24 B`!
            let vec24 = t.structure(Repr { c: true, ..Repr::default() }, vec![u64_, nn, u64_], None);

            let e_heap_inline = t.enum_adt(Repr::default(), vec![vec![vec24], vec![u64_, u64_]]);
            let e_ptr_int = t.enum_adt(Repr::default(), vec![vec![nn, u64_], vec![u64_]]);
            // (c) `Small(char) | Big(u8, u16, u64)`: `Big`'s `u8` forces `start_align = 1` (`Direct` `I8` tag = only
            //     `254` niches!), while head-anchored smaller `char` (`4B` at offset 0, `Big`'s `u8@4, u16@6, u64@8`)
            //     packs at `16B` with `TagEncoding::Niche` and `> 4.29B` niches!
            let ch = t.add(Kind::Char);
            let e_small_big = t.enum_adt(Repr::default(), vec![vec![ch], vec![u8_, u16_, u64_]]);

            let mut base_cx = LayoutCx::new(OptToy { kinds: t.kinds.clone(), heats: t.heats.clone() });
            let mut opt_cx = LayoutCx::with_policy(t, LayoutPolicy::Optimized(OptimizeConfig::default()));

            // (a) `Heap(VecMid) | Inline(u64, u64)`: `32B -> 24B`
            assert_eq!(base_cx.layout_of(e_heap_inline).unwrap().size, 32);
            let l_hi = opt_cx.layout_of(e_heap_inline).unwrap();
            assert_eq!(l_hi.size, 24, "Heap(Vec24) | Inline(u64, u64) must shrink 32B -> 24B!");
            assert!(matches!(l_hi.variants, Variants::Multiple { tag_encoding: TagEncoding::Niche { .. }, .. }));

            // (b) `Ptr(NonNull, u64) | Int(u64)`: `16B` with `BackendRepr::ScalarPair`!
            let l_pi = opt_cx.layout_of(e_ptr_int).unwrap();
            assert_eq!(l_pi.size, 16);
            assert!(
                matches!(l_pi.backend_repr, BackendRepr::ScalarPair { b_offset: 8, .. }),
                "16B multi-data niche enum must promote to 2-reg ScalarPair, got {:?}",
                l_pi.backend_repr
            );

            // (c) `Small(char) | Big(u32, u64)`: head-anchored `TagEncoding::Niche` at `16B` with `> 4B` niches!
            let l_sb_base = base_cx.layout_of(e_small_big).unwrap();
            let l_sb = opt_cx.layout_of(e_small_big).unwrap();
            assert_eq!(l_sb.size, 16);
            assert!(matches!(l_sb.variants, Variants::Multiple { tag_encoding: TagEncoding::Niche { .. }, .. }));
            assert!(
                l_sb.largest_niche.unwrap().available() > l_sb_base.largest_niche.unwrap().available(),
                "head-anchored smaller `char` variant must expose >4B niches (vs stock Direct 254)!"
            );
            let _ = (u16_, u8_);
        }

        // 2. Certified closed-world tail-padding tag reuse (`24 B -> 16 B` `ScalarPair` + `Option<E>` `16 B`!)
        //    AND negative soundness check (uncertified enum & `union` payload NEVER shrink!).
        {
            struct TailCertToy {
                kinds: Vec<Kind<usize>>,
                certs: Vec<Option<ClosedWorldCert>>,
            }
            impl TailCertToy {
                fn add(&mut self, k: Kind<usize>, cert: Option<ClosedWorldCert>) -> usize {
                    self.kinds.push(k);
                    self.certs.push(cert);
                    self.kinds.len() - 1
                }
            }
            impl TyCx for TailCertToy {
                type Ty = usize;
                fn kind(&mut self, t: usize) -> Kind<usize> {
                    self.kinds[t].clone()
                }
                fn text(&mut self, t: usize) -> String {
                    format!("t{t}")
                }
                fn ptr_tag_cert(&mut self, t: usize) -> Option<ClosedWorldCert> {
                    self.certs[t]
                }
            }

            let cert_ok = ClosedWorldCert {
                is_closed_world: true,
                no_ref_borrow_of_payload: true,
                no_ffi_escape: true,
                no_raw_ptr_identity: false,
            };
            let mut toy = TailCertToy { kinds: vec![], certs: vec![] };
            let u64_ = toy.add(Kind::Int(Integer::I64, false), None);
            let u8_ = toy.add(Kind::Int(Integer::I8, false), None);
            // `struct Inner { a: u64, b: u8 }`: size 16, align 8, live data [0..9), tail pad [9..16).
            let inner = toy.add(
                Kind::Adt(Rc::new(Adt {
                    kind: AdtKind::Struct,
                    repr: Repr::default(),
                    variants: vec![vec![u64_, u8_]],
                    discrs: vec![],
                    maybe_unsized: false,
                    special_no_niche: false,
                })),
                None,
            );
            // `union Raw16 { a: u64, b: [u8; 16] }`: size 16, ALL 16 bytes potentially live -> MUST NOT shrink!
            let arr16 = toy.add(Kind::Array(u8_, Some(16)), None);
            let union16 = toy.add(
                Kind::Adt(Rc::new(Adt {
                    kind: AdtKind::Union,
                    repr: Repr::default(),
                    variants: vec![vec![u64_, arr16]],
                    discrs: vec![],
                    maybe_unsized: false,
                    special_no_niche: false,
                })),
                None,
            );

            let e_cert = toy.add(
                Kind::Adt(Rc::new(Adt {
                    kind: AdtKind::Enum,
                    repr: Repr::default(),
                    variants: vec![vec![inner], vec![u64_]],
                    discrs: vec![0, 1],
                    maybe_unsized: false,
                    special_no_niche: false,
                })),
                Some(cert_ok),
            );
            let opt_e_cert = toy.add(
                Kind::Adt(Rc::new(Adt {
                    kind: AdtKind::Enum,
                    repr: Repr::default(),
                    variants: vec![vec![], vec![e_cert]],
                    discrs: vec![0, 1],
                    maybe_unsized: false,
                    special_no_niche: false,
                })),
                None,
            );
            let e_uncert = toy.add(
                Kind::Adt(Rc::new(Adt {
                    kind: AdtKind::Enum,
                    repr: Repr::default(),
                    variants: vec![vec![inner], vec![u64_]],
                    discrs: vec![0, 1],
                    maybe_unsized: false,
                    special_no_niche: false,
                })),
                None,
            );
            let e_union = toy.add(
                Kind::Adt(Rc::new(Adt {
                    kind: AdtKind::Enum,
                    repr: Repr::default(),
                    variants: vec![vec![union16], vec![u64_]],
                    discrs: vec![0, 1],
                    maybe_unsized: false,
                    special_no_niche: false,
                })),
                Some(cert_ok),
            );

            let mut opt_cx = LayoutCx::with_policy(toy, LayoutPolicy::Optimized(OptimizeConfig::default()));

            let l_cert = opt_cx.layout_of(e_cert).unwrap();
            assert_eq!(l_cert.size, 16, "certified enum wrapping padded 16B struct must shrink 24B -> 16B!");
            assert_eq!(l_cert.align, 8);
            assert!(matches!(l_cert.backend_repr, BackendRepr::ScalarPair { b_offset: 8, .. }));
            let FieldsShape::Arbitrary { offsets: ref toffs, .. } = l_cert.fields else { panic!() };
            assert_eq!(toffs[0], 15, "tag must live at tail-padding offset 15 (strictly past live end 9)!");

            let l_opt = opt_cx.layout_of(opt_e_cert).unwrap();
            assert_eq!(l_opt.size, 16, "Option<E_cert> must reuse tag niche at offset 15 and STAY 16B!");

            assert_eq!(opt_cx.layout_of(e_uncert).unwrap().size, 24, "uncertified enum MUST stay 24B!");
            assert_eq!(opt_cx.layout_of(e_union).unwrap().size, 24, "enum wrapping union MUST stay 24B!");
        }
    }

    #[test]
    fn wave132_rustc_32b_40b_struct_and_tagged_enum_hot_field_packing() {
        let mut t = OptToy::default();
        let u64_ = t.int(Integer::I64);
        let u32_ = t.int(Integer::I32);
        let u8_ = t.int(Integer::I8);
        let cold24 = t.add(Kind::Array(u64_, Some(3))); // 24B `String`/`Vec`/`ObligationCause` (`align 8`, `tz = 3`)

        // 1. 40B `rustc` `Obligation`-style struct: `(cause: 24B, predicate: u64, recursion_depth: u32, flag: u8)`.
        //    Wave 132 classifies `cause` Cold, `predicate`/`recursion_depth` Hot, and packs hot fields into `[0..16)`!
        assert_eq!(classify_field_name("cause"), FieldHeat::Cold);
        assert_eq!(classify_field_name("predicate"), FieldHeat::Hot);
        assert_eq!(classify_field_name("recursion_depth"), FieldHeat::Hot);
        let heats = vec![
            classify_field_name("cause"),
            classify_field_name("predicate"),
            classify_field_name("recursion_depth"),
            classify_field_name("flag"),
        ];
        let s40 = t.structure(Repr::default(), vec![cold24, u64_, u32_, u8_], Some(heats));

        // 2. 40B `rustc` `TyKind`/`ExprKind`-style tagged enum variant `(cold24, hot_id: u64)`:
        //    Stock `rustc` places `cold24@8..32` and `hot_id@32..40`; Wave 132 lowers prefixed threshold 48B -> 32B
        //    and promotes `hot_id@8..16` right behind the tag (`[0..16)` single 16B `ldp`!) with zero bloat!
        let e40 = t.enum_adt(Repr::default(), vec![vec![cold24, u64_], vec![u64_, u8_], vec![u32_, u8_]]);

        let mut base_cx = LayoutCx::new(OptToy { kinds: t.kinds.clone(), heats: t.heats.clone() });
        let mut opt_cx = LayoutCx::with_policy(t, LayoutPolicy::Optimized(OptimizeConfig::default()));

        let l_s_base = base_cx.layout_of(s40).unwrap();
        let l_s_opt = opt_cx.layout_of(s40).unwrap();
        assert_eq!(l_s_base.size, 40);
        assert_eq!(l_s_opt.size, 40, "40B struct must have ZERO size bloat!");
        let FieldsShape::Arbitrary { offsets: ref s_offs, .. } = l_s_opt.fields else { panic!() };
        assert!(
            s_offs[1] < 16 && s_offs[2] < 16 && s_offs[3] < 16,
            "ALL hot fields of 40B Obligation struct must cluster inside [0..16), got {s_offs:?}"
        );

        let l_e_base = base_cx.layout_of(e40).unwrap();
        let l_e_opt = opt_cx.layout_of(e40).unwrap();
        assert_eq!(l_e_base.size, 40);
        assert_eq!(l_e_opt.size, 40, "40B tagged enum must have ZERO size bloat!");
        let Variants::Multiple { variants: ref vb, .. } = l_e_base.variants else { panic!() };
        let Variants::Multiple { variants: ref vo, .. } = l_e_opt.variants else { panic!() };
        assert_eq!(vb[0].field_offsets[1], 32);
        assert_eq!(vo[0].field_offsets[1], 8, "40B enum variant hot scalar must pack at offset 8 behind tag!");
    }
}
