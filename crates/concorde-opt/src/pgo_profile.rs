//! P2-1: Hardware-PMU AutoFDO profile data structures, `.ccprof` binary codec,
//! and whole-program SSA query helpers (`ProfileData`).
//!
//! Shared contract across:
//! - `concorde-driver` (`pgo.rs`, `cli.rs`): produces/loads `.ccprof` files from
//!   macOS `sample`/`xctrace`/`kpc` or Linux `perf` traces and passes `ProfileData`
//!   (or `CONCORDE_PGO_PROFILE=<path>`) into `concorde-opt`.
//! - `concorde-opt::prefetch`: replaces static Wu-Larus branch guesses with measured
//!   branch/block probabilities where profile coverage exists.
//! - `concorde-opt::layout`: drives C³ / ExtTSP True Hot-Ribbon function packing
//!   into the first `2 MiB` superpage of `__text` and profile-guided block layout.
//! - `concorde-opt::inline`: drives profile-guided call-edge budgets, partial
//!   inlining (`>= 95%` hot fast path vs `< 5%` cold slow path), and dominant
//!   `dyn Trait` / indirect-call target peeling.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

use crate::ir::{CallTarget, DomTree, Inst, SsaFn, Terminator};

/// Portable binary magic header for Concorde `.ccprof` profile files.
pub const CCPROF_MAGIC: [u8; 8] = *b"CCPROF01";
/// Current `.ccprof` wire format version.
pub const CCPROF_VERSION: u32 = 1;

/// Profile contains direct LBR / basic-block branch edge probabilities.
pub const FLAG_HAS_LBR_EDGES: u32 = 1 << 0;
/// Profile contains hardware PMU cache-miss (`L1I` / `L2` / `DRAM`) samples.
pub const FLAG_HAS_PMU_MISSES: u32 = 1 << 1;
/// Profile contains profiled indirect (`dyn Trait` / fn-ptr) call targets.
pub const FLAG_HAS_INDIRECT_TARGETS: u32 = 1 << 2;
/// Profile was collected via sampling (macOS `sample`/`xctrace`/`kpc` or `perf`).
pub const FLAG_SAMPLE_BASED: u32 = 1 << 3;

/// Sentinel `callsite_bb` indicating an aggregated function-pair call edge
/// (e.g. from call-stack sampling without exact basic-block attribution).
pub const CALLSITE_BB_UNKNOWN: u32 = u32::MAX;

/// Canonicalizes a symbol name across Mach-O (`__RNv...`), ELF (`_RNv...`), and sample-stripped
/// (`RNv...`) symbol tables by stripping all leading `_` prefixes (idempotent).
#[inline]
pub fn canonical_symbol_name(name: &str) -> &str {
    let stripped = name.trim_start_matches('_');
    if stripped.is_empty() { name } else { stripped }
}

/// Deterministic, cross-process 64-bit FNV-1a hash of a canonical symbol name.
#[inline]
pub fn fn_name_hash(name: &str) -> u64 {
    fnv1a_bytes(canonical_symbol_name(name).as_bytes())
}

#[inline]
fn fnv1a_bytes(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Strips build-flag-dependent Cargo crate disambiguators (`Cs<6..=16 base62>_` in Rust v0
/// mangling and trailing `17h<16hex>E` hashes in legacy mangling) from a canonical symbol name.
/// Used strictly as an unambiguous fallback when exact symbol matching misses across different
/// `-C metadata` / `RUSTFLAGS` builds.
pub fn strip_symbol_disambiguators(name: &str) -> String {
    let canon = canonical_symbol_name(name);
    let b = canon.as_bytes();
    let mut out = String::with_capacity(canon.len());
    let mut i = 0usize;
    while i < b.len() {
        // Rust v0 crate disambiguator: `C` + `s<6..=16 base62>_` + `<1..9 digit>`
        if b[i] == b'C' && i + 9 < b.len() && b[i + 1] == b's' {
            let mut j = i + 2;
            while j < b.len() && b[j].is_ascii_alphanumeric() {
                j += 1;
            }
            let run = j - (i + 2);
            if (6..=16).contains(&run)
                && j + 1 < b.len()
                && b[j] == b'_'
                && matches!(b[j + 1], b'1'..=b'9')
            {
                out.push('C');
                i = j + 1;
                continue;
            }
        }
        // Legacy Rust symbol hash suffix: `17h<16 lower-hex>E`
        if i + 20 == b.len()
            && b[i] == b'1'
            && b[i + 1] == b'7'
            && b[i + 2] == b'h'
            && b[i + 19] == b'E'
            && b[i + 3..i + 19].iter().all(|c| c.is_ascii_hexdigit())
        {
            out.push('E');
            break;
        }
        out.push(b[i] as char);
        i += 1;
    }
    out
}

/// Deterministic FNV-1a hash of [`strip_symbol_disambiguators`].
#[inline]
pub fn stripped_fn_name_hash(name: &str) -> u64 {
    fnv1a_bytes(strip_symbol_disambiguators(name).as_bytes())
}

/// One profiled outgoing direct or indirect call edge from a caller function.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CallEdgeProfile {
    /// Basic block index of the callsite, or [`CALLSITE_BB_UNKNOWN`] if aggregated.
    pub callsite_bb: u32,
    /// Deterministic [`fn_name_hash`] of `callee_name`.
    pub callee_hash: u64,
    /// Canonical symbol name of the callee (no leading Mach-O `_`).
    pub callee_name: String,
    /// Measured sample / execution count along this call edge.
    pub count: u64,
    /// `true` when collected at an indirect callsite (`dyn Trait` / fn pointer).
    pub is_indirect: bool,
}

/// Profiled execution counters for a single function.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FuncProfile {
    /// Canonical symbol name (no leading Mach-O `_`).
    pub name: String,
    /// Deterministic [`fn_name_hash`] of `name`.
    pub name_hash: u64,
    /// Measured function entry / call-in count (or total stack-inclusive count).
    pub entry_count: u64,
    /// Self CPU samples attributed to this function body.
    pub total_samples: u64,
    /// Hardware PMU miss samples (`L1I` / `L2` / `DRAM`), or `0` if unavailable.
    pub miss_samples: u64,
    /// Measured basic-block counts `(bb_idx, count)`, sorted by `bb_idx`.
    pub block_counts: Vec<(u32, u64)>,
    /// Explicit branch-edge probabilities `(src_bb, dst_bb, permille 0..=1000)`.
    pub edge_probs: Vec<(u32, u32, u16)>,
    /// Profiled outgoing direct and indirect call edges.
    pub call_edges: Vec<CallEdgeProfile>,
}

impl FuncProfile {
    /// Creates an empty profile record for `name`.
    pub fn new(name: &str) -> Self {
        let canon = canonical_symbol_name(name);
        Self {
            name: canon.to_string(),
            name_hash: fn_name_hash(canon),
            entry_count: 0,
            total_samples: 0,
            miss_samples: 0,
            block_counts: Vec::new(),
            edge_probs: Vec::new(),
            call_edges: Vec::new(),
        }
    }

    /// Returns the measured sample count for basic block `bb`, if recorded.
    pub fn block_count(&self, bb: u32) -> Option<u64> {
        self.block_counts
            .binary_search_by_key(&bb, |&(b, _)| b)
            .ok()
            .map(|i| self.block_counts[i].1)
    }

    /// Returns an explicit recorded branch probability for `src_bb -> dst_bb` in permille.
    pub fn explicit_edge_prob(&self, src_bb: u32, dst_bb: u32) -> Option<u16> {
        self.edge_probs
            .binary_search_by_key(&(src_bb, dst_bb), |&(s, d, _)| (s, d))
            .ok()
            .map(|i| self.edge_probs[i].2.min(1000))
    }

    /// Sorts and deduplicates internal vectors so binary lookup & encoding are deterministic.
    pub fn normalize(&mut self) {
        self.name = canonical_symbol_name(&self.name).to_string();
        self.name_hash = fn_name_hash(&self.name);

        if !self.block_counts.is_empty() {
            self.block_counts.sort_unstable_by_key(|&(b, _)| b);
            let mut merged: Vec<(u32, u64)> = Vec::with_capacity(self.block_counts.len());
            for &(bb, cnt) in &self.block_counts {
                if let Some(last) = merged.last_mut()
                    && last.0 == bb
                {
                    last.1 = last.1.saturating_add(cnt);
                } else {
                    merged.push((bb, cnt));
                }
            }
            self.block_counts = merged;
        }

        if !self.edge_probs.is_empty() {
            self.edge_probs.sort_unstable_by_key(|&(s, d, _)| (s, d));
            let mut merged: Vec<(u32, u32, u16)> = Vec::with_capacity(self.edge_probs.len());
            for &(s, d, p) in &self.edge_probs {
                let clamped = p.min(1000);
                if let Some(last) = merged.last_mut()
                    && last.0 == s
                    && last.1 == d
                {
                    last.2 = ((last.2 as u32 + clamped as u32) / 2) as u16;
                } else {
                    merged.push((s, d, clamped));
                }
            }
            self.edge_probs = merged;
        }

        if !self.call_edges.is_empty() {
            for e in &mut self.call_edges {
                let canon = canonical_symbol_name(&e.callee_name);
                if canon.len() != e.callee_name.len() {
                    e.callee_name = canon.to_string();
                }
                e.callee_hash = fn_name_hash(&e.callee_name);
            }
            self.call_edges.sort_unstable_by(|a, b| {
                a.callsite_bb
                    .cmp(&b.callsite_bb)
                    .then_with(|| a.callee_hash.cmp(&b.callee_hash))
                    .then_with(|| a.is_indirect.cmp(&b.is_indirect))
                    .then_with(|| a.callee_name.cmp(&b.callee_name))
            });
            let mut merged: Vec<CallEdgeProfile> = Vec::with_capacity(self.call_edges.len());
            for e in self.call_edges.drain(..) {
                if let Some(last) = merged.last_mut()
                    && last.callsite_bb == e.callsite_bb
                    && last.callee_hash == e.callee_hash
                    && last.is_indirect == e.is_indirect
                    && last.callee_name == e.callee_name
                {
                    last.count = last.count.saturating_add(e.count);
                } else {
                    merged.push(e);
                }
            }
            self.call_edges = merged;
        }
    }
}

/// Summary hint telling `inline.rs` that a hot function splits cleanly into a
/// dominant fast path (`>= hot_permille_min`) and a rare slow path to outline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PartialInlineHint {
    /// Entry branch block where the fast/slow split occurs.
    pub guard_bb: u32,
    /// Hot fast-path successor basic block (`>= hot_permille_min`).
    pub hot_succ: u32,
    /// Cold slow-path successor basic block (`<= 1000 - hot_permille_min`).
    pub cold_succ: u32,
    /// Measured fast-path probability in permille (`0..=1000`).
    pub hot_permille: u16,
    /// Total entry sample weight of the function.
    pub entry_count: u64,
}

/// Whole-program hardware-PMU AutoFDO profile shared across `concorde-driver`
/// and all `concorde-opt` passes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProfileData {
    /// Wire format version ([`CCPROF_VERSION`]).
    pub version: u32,
    /// Feature bitmask (`FLAG_*`).
    pub flags: u32,
    /// Sum of `total_samples.max(entry_count)` across all recorded functions.
    pub total_samples: u64,
    /// Cutoff above which a function belongs to the top-90% hot working set.
    pub hot_threshold_samples: u64,
    /// Cutoff below which a profiled function is considered cold (bottom 1%).
    pub cold_threshold_samples: u64,
    /// Deterministically sorted per-function profile records.
    pub funcs: Vec<FuncProfile>,
    /// True when `FLAG_SAMPLE_BASED` is active and exclusive self-sample counts are populated.
    sample_self_mode: bool,
    /// Fast `O(1)` lookup from [`fn_name_hash`] -> index in `funcs`.
    by_hash: HashMap<u64, Vec<usize>>,
    /// Build-flag-invariant fallback index from [`stripped_fn_name_hash`] -> index in `funcs`.
    by_stripped_hash: HashMap<u64, Vec<usize>>,
}

impl Default for ProfileData {
    fn default() -> Self {
        Self::new()
    }
}

impl ProfileData {
    /// Creates an empty profile ready for population.
    pub fn new() -> Self {
        Self {
            version: CCPROF_VERSION,
            flags: FLAG_SAMPLE_BASED,
            total_samples: 0,
            hot_threshold_samples: 0,
            cold_threshold_samples: 0,
            funcs: Vec::new(),
            sample_self_mode: false,
            by_hash: HashMap::new(),
            by_stripped_hash: HashMap::new(),
        }
    }

    /// Returns `true` when no function profiles are recorded.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.funcs.is_empty()
    }

    /// Finds or inserts a mutable [`FuncProfile`] for `name`.
    fn get_or_insert_mut(&mut self, name: &str) -> &mut FuncProfile {
        let canon = canonical_symbol_name(name);
        let h = fn_name_hash(canon);
        if let Some(indices) = self.by_hash.get(&h) {
            for &idx in indices {
                if self.funcs[idx].name == canon {
                    return &mut self.funcs[idx];
                }
            }
        }
        let idx = self.funcs.len();
        self.funcs.push(FuncProfile::new(canon));
        self.by_hash.entry(h).or_default().push(idx);
        &mut self.funcs[idx]
    }

    /// Inserts or merges a complete [`FuncProfile`].
    pub fn add_func(&mut self, mut fp: FuncProfile) {
        fp.normalize();
        if !fp.edge_probs.is_empty() {
            self.flags |= FLAG_HAS_LBR_EDGES;
        }
        if fp.miss_samples > 0 {
            self.flags |= FLAG_HAS_PMU_MISSES;
        }
        if fp.call_edges.iter().any(|e| e.is_indirect) {
            self.flags |= FLAG_HAS_INDIRECT_TARGETS;
        }
        let dst = self.get_or_insert_mut(&fp.name);
        dst.entry_count = dst.entry_count.saturating_add(fp.entry_count);
        dst.total_samples = dst.total_samples.saturating_add(fp.total_samples);
        dst.miss_samples = dst.miss_samples.saturating_add(fp.miss_samples);
        dst.block_counts.extend(fp.block_counts);
        dst.edge_probs.extend(fp.edge_probs);
        dst.call_edges.extend(fp.call_edges);
    }

    /// Records `samples` self/entry samples for `name`.
    pub fn record_sample(&mut self, name: &str, samples: u64) {
        let fp = self.get_or_insert_mut(name);
        fp.total_samples = fp.total_samples.saturating_add(samples);
        fp.entry_count = fp.entry_count.saturating_add(samples);
    }

    /// Records `miss_samples` cache-miss PMU samples for `name`.
    pub fn record_miss_sample(&mut self, name: &str, miss_samples: u64) {
        if miss_samples == 0 {
            return;
        }
        self.flags |= FLAG_HAS_PMU_MISSES;
        let fp = self.get_or_insert_mut(name);
        fp.miss_samples = fp.miss_samples.saturating_add(miss_samples);
    }

    /// Records a basic-block sample count for `(name, bb)`.
    pub fn record_block_sample(&mut self, name: &str, bb: u32, samples: u64) {
        let fp = self.get_or_insert_mut(name);
        fp.block_counts.push((bb, samples));
    }

    /// Records an explicit branch-edge probability (`permille` in `0..=1000`) for `src_bb -> dst_bb`.
    pub fn record_branch_edge(&mut self, name: &str, src_bb: u32, dst_bb: u32, permille: u16) {
        self.flags |= FLAG_HAS_LBR_EDGES;
        let fp = self.get_or_insert_mut(name);
        fp.edge_probs.push((src_bb, dst_bb, permille.min(1000)));
    }

    /// Records a call-edge count from `caller` to `callee` (direct or indirect).
    pub fn record_call_edge(&mut self, caller: &str, callee: &str, count: u64, is_indirect: bool) {
        self.record_callsite_edge(caller, CALLSITE_BB_UNKNOWN, callee, count, is_indirect);
    }

    /// Records a call-edge count attributed to a specific `callsite_bb` inside `caller`.
    pub fn record_callsite_edge(
        &mut self,
        caller: &str,
        callsite_bb: u32,
        callee: &str,
        count: u64,
        is_indirect: bool,
    ) {
        if count == 0 {
            return;
        }
        if is_indirect {
            self.flags |= FLAG_HAS_INDIRECT_TARGETS;
        }
        let canon_callee = canonical_symbol_name(callee);
        let fp = self.get_or_insert_mut(caller);
        fp.call_edges.push(CallEdgeProfile {
            callsite_bb,
            callee_hash: fn_name_hash(canon_callee),
            callee_name: canon_callee.to_string(),
            count,
            is_indirect,
        });
    }

    /// Merges `other` into `self` and re-finalizes thresholds and indices.
    pub fn merge(&mut self, other: &ProfileData) {
        self.flags |= other.flags;
        for fp in &other.funcs {
            self.add_func(fp.clone());
        }
        self.finalize();
    }

    /// Normalizes all per-function vectors, sorts `funcs` deterministically,
    /// rebuilds the `by_hash` index, and computes the 90% hot / 1% cold cutoffs.
    pub fn finalize(&mut self) {
        for fp in &mut self.funcs {
            fp.normalize();
        }
        self.funcs.sort_unstable_by(|a, b| {
            a.name_hash.cmp(&b.name_hash).then_with(|| a.name.cmp(&b.name))
        });

        // Deduplicate any identical function names that may have been pushed directly.
        let mut deduped: Vec<FuncProfile> = Vec::with_capacity(self.funcs.len());
        for fp in self.funcs.drain(..) {
            if let Some(last) = deduped.last_mut()
                && last.name_hash == fp.name_hash
                && last.name == fp.name
            {
                last.entry_count = last.entry_count.saturating_add(fp.entry_count);
                last.total_samples = last.total_samples.saturating_add(fp.total_samples);
                last.miss_samples = last.miss_samples.saturating_add(fp.miss_samples);
                last.block_counts.extend(fp.block_counts);
                last.edge_probs.extend(fp.edge_probs);
                last.call_edges.extend(fp.call_edges);
                last.normalize();
            } else {
                deduped.push(fp);
            }
        }
        self.funcs = deduped;

        self.by_hash.clear();
        self.by_hash.reserve(self.funcs.len());
        self.by_stripped_hash.clear();
        self.by_stripped_hash.reserve(self.funcs.len());
        let sample_self_mode = (self.flags & FLAG_SAMPLE_BASED) != 0
            && self.funcs.iter().any(|fp| fp.total_samples > 0);
        self.sample_self_mode = sample_self_mode;

        let mut weights: Vec<u64> = Vec::with_capacity(self.funcs.len());
        let mut sum: u64 = 0;
        for (idx, fp) in self.funcs.iter().enumerate() {
            self.by_hash.entry(fp.name_hash).or_default().push(idx);
            let sh = stripped_fn_name_hash(&fp.name);
            self.by_stripped_hash.entry(sh).or_default().push(idx);
            let w = if sample_self_mode {
                fp.total_samples
            } else {
                fp.total_samples.max(fp.entry_count)
            };
            if w > 0 {
                weights.push(w);
                sum = sum.saturating_add(w);
            }
        }
        self.total_samples = sum;

        if weights.is_empty() {
            self.hot_threshold_samples = 1;
            self.cold_threshold_samples = 0;
            return;
        }
        weights.sort_unstable_by(|a, b| b.cmp(a));
        let hot_target = sum.saturating_mul(90) / 100;
        let cold_target = sum.saturating_mul(99) / 100;
        let mut cum: u64 = 0;
        let mut hot_cut = weights[weights.len() - 1];
        let mut cold_cut = 0u64;
        let mut found_hot = false;
        let mut passed_cold = false;
        for &w in &weights {
            if passed_cold && cold_cut == 0 {
                cold_cut = w;
            }
            cum = cum.saturating_add(w);
            if !found_hot && cum >= hot_target {
                hot_cut = w;
                found_hot = true;
            }
            if !passed_cold && cum >= cold_target {
                passed_cold = true;
            }
        }
        self.hot_threshold_samples = if sample_self_mode && weights.len() >= 100 && sum >= 500 {
            hot_cut.max(2)
        } else {
            hot_cut.max(1)
        };
        if sample_self_mode {
            // Flat compiler/server profiles spread time across thousands of hot functions each
            // taking < 0.5% of total CPU; never apply a `sum / 200` floor, and never demote
            // executed `1`-sample functions (`cold_cut <= 1`) to cold!
            self.cold_threshold_samples = if cold_cut <= 1 {
                0
            } else {
                cold_cut.min(self.hot_threshold_samples.saturating_sub(1))
            };
        } else {
            let pct_floor = (sum / 200).min(self.hot_threshold_samples.saturating_sub(1));
            self.cold_threshold_samples =
                cold_cut.max(pct_floor).min(self.hot_threshold_samples.saturating_sub(1));
        }
    }

    /// Returns `true` when this profile uses exclusive self-sample heat (call-stack sampling).
    #[inline]
    pub fn is_sample_based(&self) -> bool {
        self.sample_self_mode
    }

    /// Looks up a function profile by symbol name, returning `(profile, is_exact_match)`.
    /// Tries O(1) exact canonical hash first; falls back to unambiguous disambiguator-stripped
    /// lookup when Cargo crate metadata hashes differ between profile capture and rebuild.
    pub fn func_match_kind(&self, name: &str) -> Option<(&FuncProfile, bool)> {
        let canon = canonical_symbol_name(name);
        let h = fn_name_hash(canon);
        if let Some(indices) = self.by_hash.get(&h) {
            for &idx in indices {
                if self.funcs[idx].name == canon {
                    return Some((&self.funcs[idx], true));
                }
            }
        }
        if self.by_stripped_hash.is_empty() {
            return None;
        }
        let stripped = strip_symbol_disambiguators(canon);
        let sh = fnv1a_bytes(stripped.as_bytes());
        let indices = self.by_stripped_hash.get(&sh)?;
        let mut matched_idx: Option<usize> = None;
        for &idx in indices {
            if strip_symbol_disambiguators(&self.funcs[idx].name) == stripped {
                if matched_idx.is_some() {
                    // Ambiguous stripped collision -> refuse to guess!
                    return None;
                }
                matched_idx = Some(idx);
            }
        }
        matched_idx.map(|idx| (&self.funcs[idx], false))
    }

    /// Looks up a function profile by symbol name (normalizing leading `_`, with
    /// disambiguator-stripped fallback).
    #[inline]
    pub fn func(&self, name: &str) -> Option<&FuncProfile> {
        self.func_match_kind(name).map(|(fp, _)| fp)
    }

    /// Looks up a function profile by precomputed [`fn_name_hash`].
    #[inline]
    pub fn func_by_hash(&self, hash: u64) -> Option<&FuncProfile> {
        let idx = *self.by_hash.get(&hash)?.first()?;
        self.funcs.get(idx)
    }

    /// Returns exclusive self-sample count for `name`, or `0`.
    #[inline]
    pub fn self_samples(&self, name: &str) -> u64 {
        self.func(name).map_or(0, |fp| fp.total_samples)
    }

    /// Returns the measured weight (`entry_count.max(total_samples)`) for `name`, or `0`.
    #[inline]
    pub fn entry_count(&self, name: &str) -> u64 {
        self.func(name).map_or(0, |fp| fp.entry_count.max(fp.total_samples))
    }

    /// Returns a combined PGO priority heat score for interprocedural ranking (`I-02`, `trace_alloc`,
    /// `inline`): strongly weights exclusive self samples (`8×`) plus capped call-tree warmth (`<= 32`)
    /// in sample-based mode so on-CPU hotspots outrank `0`-self startup wrappers.
    #[inline]
    pub fn heat_score(&self, name: &str) -> u64 {
        let Some(fp) = self.func(name) else {
            return 0;
        };
        let incl = fp.entry_count.max(fp.total_samples);
        if self.sample_self_mode {
            fp.total_samples.saturating_mul(8).saturating_add(incl.min(32))
        } else {
            incl
        }
    }

    /// Returns `true` if `name` falls inside the top-90% hot working set.
    #[inline]
    pub fn is_hot_func(&self, name: &str) -> bool {
        if self.hot_threshold_samples == 0 {
            return false;
        }
        if self.sample_self_mode {
            self.self_samples(name) >= self.hot_threshold_samples
        } else {
            self.entry_count(name) >= self.hot_threshold_samples
        }
    }

    /// Returns `true` if `self` is non-empty and `name` falls below the cold cutoff.
    #[inline]
    pub fn is_cold_func(&self, name: &str) -> bool {
        if self.is_empty() || self.total_samples == 0 {
            return false;
        }
        if self.sample_self_mode {
            let Some(fp) = self.func(name) else {
                return true;
            };
            if fp.total_samples == 0 && fp.entry_count == 0 {
                return true;
            }
            // Active call-tree frames (`0 self | >0 incl`) are warm, never cold!
            if fp.entry_count > fp.total_samples {
                return false;
            }
            fp.total_samples <= self.cold_threshold_samples
        } else {
            let c = self.entry_count(name);
            c == 0 || c <= self.cold_threshold_samples
        }
    }

    /// Returns the total profiled call count from `caller` to `callee` (all callsites).
    pub fn call_edge_count(&self, caller: &str, callee: &str) -> u64 {
        let Some(fp) = self.func(caller) else {
            return 0;
        };
        let canon_callee = canonical_symbol_name(callee);
        let target_hash = fn_name_hash(canon_callee);
        let mut total = 0u64;
        for e in &fp.call_edges {
            if e.callee_hash == target_hash && e.callee_name == canon_callee {
                total = total.saturating_add(e.count);
            }
        }
        if total > 0 || fp.call_edges.is_empty() {
            return total;
        }
        let stripped_target = strip_symbol_disambiguators(canon_callee);
        for e in &fp.call_edges {
            if strip_symbol_disambiguators(&e.callee_name) == stripped_target {
                total = total.saturating_add(e.count);
            }
        }
        total
    }

    /// Returns dominant profiled indirect-call (`dyn Trait` / fn-ptr) targets for `caller`
    /// (optionally filtered to `callsite_bb`), sorted descending by count, filtered to targets
    /// whose share is at least `min_share_permille` (`0..=1000`).
    pub fn hot_indirect_targets(
        &self,
        caller: &str,
        callsite_bb: Option<u32>,
        min_share_permille: u16,
    ) -> Vec<(&str, u64, u16)> {
        let Some(fp) = self.func(caller) else {
            return Vec::new();
        };
        let mut agg: HashMap<&str, u64> = HashMap::new();
        let mut total: u64 = 0;
        for e in &fp.call_edges {
            if !e.is_indirect {
                continue;
            }
            if let Some(bb) = callsite_bb
                && e.callsite_bb != bb
                && e.callsite_bb != CALLSITE_BB_UNKNOWN
            {
                continue;
            }
            *agg.entry(e.callee_name.as_str()).or_insert(0) += e.count;
            total = total.saturating_add(e.count);
        }
        if total == 0 {
            return Vec::new();
        }
        let mut out: Vec<(&str, u64, u16)> = agg
            .into_iter()
            .filter_map(|(callee, cnt)| {
                let share = ((cnt as u128 * 1000) / total as u128).min(1000) as u16;
                (share >= min_share_permille).then_some((callee, cnt, share))
            })
            .collect();
        out.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
        out
    }

    /// Returns the measured sample count for `(func_name, bb)`, if present.
    #[inline]
    pub fn block_count(&self, func_name: &str, bb: u32) -> Option<u64> {
        self.func(func_name)?.block_count(bb)
    }

    /// Returns the profiled probability (`1..=999` permille) of taking `src_bb -> then_bb`
    /// over `src_bb -> else_bb`, or `None` if the profile has no coverage for this branch.
    ///
    /// Checks explicit LBR edge probabilities first, then derives a Laplace-smoothed
    /// probability from measured `block_counts` of `then_bb` and `else_bb`.
    pub fn branch_prob_permille(
        &self,
        func_name: &str,
        src_bb: u32,
        then_bb: u32,
        else_bb: u32,
    ) -> Option<u16> {
        let fp = self.func(func_name)?;
        if let Some(pt) = fp.explicit_edge_prob(src_bb, then_bb) {
            return Some(pt.clamp(1, 999));
        }
        if let Some(pe) = fp.explicit_edge_prob(src_bb, else_bb) {
            return Some((1000u16.saturating_sub(pe)).clamp(1, 999));
        }
        let tc = fp.block_count(then_bb);
        let ec = fp.block_count(else_bb);
        match (tc, ec) {
            (Some(t), Some(e)) if t.saturating_add(e) > 0 => {
                let total = t.saturating_add(e);
                let p = ((t as u128 * 1000) / total as u128) as u16;
                Some(p.clamp(1, 999))
            }
            (Some(t), None) if t > 0 => Some(950),
            (None, Some(e)) if e > 0 => Some(50),
            _ => None,
        }
    }

    /// Checks whether a hot profiled function exhibits a skewed guard branch (`>= hot_permille_min`
    /// on the fast path) suitable for profile-guided partial inlining (`inline.rs`).
    pub fn partial_inline_split_hint(
        &self,
        func_name: &str,
        hot_permille_min: u16,
    ) -> Option<PartialInlineHint> {
        let fp = self.func(func_name)?;
        let entry = fp.entry_count.max(fp.total_samples);
        if entry == 0 || entry < self.hot_threshold_samples {
            return None;
        }
        // Group explicit edge_probs by `src_bb` and find a 2-successor entry/near-entry guard
        // whose dominant successor meets `hot_permille_min`.
        let mut by_src: HashMap<u32, Vec<(u32, u16)>> = HashMap::new();
        for &(s, d, p) in &fp.edge_probs {
            by_src.entry(s).or_default().push((d, p));
        }
        let mut best: Option<PartialInlineHint> = None;
        for (src, mut succs) in by_src {
            if succs.len() != 2 {
                continue;
            }
            succs.sort_unstable_by(|a, b| b.1.cmp(&a.1));
            let (hot_succ, hot_p) = succs[0];
            let (cold_succ, _cold_p) = succs[1];
            if hot_p >= hot_permille_min {
                let cand = PartialInlineHint {
                    guard_bb: src,
                    hot_succ,
                    cold_succ,
                    hot_permille: hot_p,
                    entry_count: entry,
                };
                if best.is_none_or(|b| {
                    cand.guard_bb < b.guard_bb
                        || (cand.guard_bb == b.guard_bb && cand.hot_permille > b.hot_permille)
                }) {
                    best = Some(cand);
                }
            }
        }
        best
    }

    /// Encodes `self` into the deterministic, portable, CRC32-verified `.ccprof` binary format.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(64 + self.funcs.len() * 64);
        out.extend_from_slice(&CCPROF_MAGIC);
        out.extend_from_slice(&self.version.to_le_bytes());
        out.extend_from_slice(&self.flags.to_le_bytes());
        out.extend_from_slice(&self.total_samples.to_le_bytes());
        out.extend_from_slice(&self.hot_threshold_samples.to_le_bytes());
        out.extend_from_slice(&self.cold_threshold_samples.to_le_bytes());
        out.extend_from_slice(&(self.funcs.len() as u32).to_le_bytes());

        for fp in &self.funcs {
            let name_bytes = fp.name.as_bytes();
            out.extend_from_slice(&(name_bytes.len() as u32).to_le_bytes());
            out.extend_from_slice(name_bytes);
            out.extend_from_slice(&fp.name_hash.to_le_bytes());
            out.extend_from_slice(&fp.entry_count.to_le_bytes());
            out.extend_from_slice(&fp.total_samples.to_le_bytes());
            out.extend_from_slice(&fp.miss_samples.to_le_bytes());

            out.extend_from_slice(&(fp.block_counts.len() as u32).to_le_bytes());
            for &(bb, cnt) in &fp.block_counts {
                out.extend_from_slice(&bb.to_le_bytes());
                out.extend_from_slice(&cnt.to_le_bytes());
            }

            out.extend_from_slice(&(fp.edge_probs.len() as u32).to_le_bytes());
            for &(s, d, p) in &fp.edge_probs {
                out.extend_from_slice(&s.to_le_bytes());
                out.extend_from_slice(&d.to_le_bytes());
                out.extend_from_slice(&p.to_le_bytes());
            }

            out.extend_from_slice(&(fp.call_edges.len() as u32).to_le_bytes());
            for e in &fp.call_edges {
                let cbytes = e.callee_name.as_bytes();
                out.extend_from_slice(&e.callsite_bb.to_le_bytes());
                out.extend_from_slice(&e.callee_hash.to_le_bytes());
                out.extend_from_slice(&(cbytes.len() as u32).to_le_bytes());
                out.extend_from_slice(cbytes);
                out.extend_from_slice(&e.count.to_le_bytes());
                out.push(u8::from(e.is_indirect));
            }
        }

        let crc = crc32_ieee(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    }

    /// Decodes and verifies a `.ccprof` byte slice (checking magic, version, bounds, and CRC32).
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 48 {
            return Err(format!("ccprof truncated: {} bytes < 48 header+crc", bytes.len()));
        }
        let payload_len = bytes.len() - 4;
        let expected_crc = u32::from_le_bytes(bytes[payload_len..].try_into().unwrap());
        let actual_crc = crc32_ieee(&bytes[..payload_len]);
        if actual_crc != expected_crc {
            return Err(format!(
                "ccprof CRC32 mismatch: expected 0x{expected_crc:08x}, got 0x{actual_crc:08x}"
            ));
        }
        let mut r = Reader::new(&bytes[..payload_len]);
        let magic = r.take(8)?;
        if magic != CCPROF_MAGIC {
            return Err("ccprof invalid magic header".to_string());
        }
        let version = r.u32()?;
        if version != CCPROF_VERSION {
            return Err(format!("ccprof unsupported version {version} (expected {CCPROF_VERSION})"));
        }
        let flags = r.u32()?;
        let total_samples = r.u64()?;
        let hot_threshold_samples = r.u64()?;
        let cold_threshold_samples = r.u64()?;
        let n_funcs = r.u32()? as usize;

        let mut funcs = Vec::with_capacity(n_funcs.min(1 << 20));
        for _ in 0..n_funcs {
            let name = r.string()?;
            let name_hash = r.u64()?;
            let entry_count = r.u64()?;
            let total_fn_samples = r.u64()?;
            let miss_samples = r.u64()?;

            let n_blocks = r.u32()? as usize;
            let mut block_counts = Vec::with_capacity(n_blocks.min(1 << 16));
            for _ in 0..n_blocks {
                let bb = r.u32()?;
                let cnt = r.u64()?;
                block_counts.push((bb, cnt));
            }

            let n_edges = r.u32()? as usize;
            let mut edge_probs = Vec::with_capacity(n_edges.min(1 << 16));
            for _ in 0..n_edges {
                let s = r.u32()?;
                let d = r.u32()?;
                let p = r.u16()?;
                edge_probs.push((s, d, p));
            }

            let n_calls = r.u32()? as usize;
            let mut call_edges = Vec::with_capacity(n_calls.min(1 << 16));
            for _ in 0..n_calls {
                let callsite_bb = r.u32()?;
                let callee_hash = r.u64()?;
                let callee_name = r.string()?;
                let count = r.u64()?;
                let is_indirect = r.u8()? != 0;
                call_edges.push(CallEdgeProfile {
                    callsite_bb,
                    callee_hash,
                    callee_name,
                    count,
                    is_indirect,
                });
            }

            funcs.push(FuncProfile {
                name,
                name_hash,
                entry_count,
                total_samples: total_fn_samples,
                miss_samples,
                block_counts,
                edge_probs,
                call_edges,
            });
        }
        if r.remaining() != 0 {
            return Err(format!("ccprof trailing {} unparsed bytes", r.remaining()));
        }

        let mut prof = Self {
            version,
            flags,
            total_samples,
            hot_threshold_samples,
            cold_threshold_samples,
            funcs,
            sample_self_mode: false,
            by_hash: HashMap::new(),
            by_stripped_hash: HashMap::new(),
        };
        prof.finalize();
        Ok(prof)
    }

    /// Atomically writes `self` to `path` via a sibling temp file + `rename(2)`.
    pub fn write_to_file(&self, path: &Path) -> Result<(), String> {
        let bytes = self.encode();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("create_dir_all {}: {e}", parent.display()))?;
        }
        let pid = std::process::id();
        let tmp = path.with_extension(format!("ccprof.tmp.{pid}"));
        std::fs::write(&tmp, &bytes).map_err(|e| format!("write {}: {e}", tmp.display()))?;
        std::fs::rename(&tmp, path).map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            format!("rename {} -> {}: {e}", tmp.display(), path.display())
        })
    }

    /// Reads and decodes a `.ccprof` profile from `path`.
    pub fn read_from_file(path: &Path) -> Result<Self, String> {
        let bytes =
            std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        Self::decode(&bytes)
    }

    /// Synthesizes per-block execution weights, conditional branch probabilities, and
    /// indirect-call (`dyn Trait` / fn-ptr) targets for `f` from call-stack `ProfileData`
    /// (`CALLSITE_BB_UNKNOWN`, `is_indirect = false` from plain macOS `sample` traces!).
    ///
    /// Uses `f`'s CFG, dominator tree, and reverse post-dominator tree to attribute
    /// direct/indirect callsites to basic blocks and propagate exclusive-arm weights
    /// cleanly with zero root privileges or hardware LBR required.
    pub fn infer_cfg_profile(
        &self,
        f: &SsaFn,
        fn_names: &[Box<str>],
        imports: &[String],
    ) -> Option<InferredFnProfile> {
        let n = f.blocks.len();
        if n == 0 || self.is_empty() {
            return None;
        }
        let fp = self.func(&f.name)?;
        let caller_inclusive = fp.entry_count.max(fp.total_samples);

        // 1. Scan `f` for direct/external callees, per-callee site counts, and indirect callsites.
        let mut direct_hashes: HashSet<u64> = HashSet::new();
        let mut direct_stripped: HashSet<u64> = HashSet::new();
        let mut callee_site_counts: HashMap<u64, u32> = HashMap::new();
        let mut blk_direct: Vec<Vec<(&str, u64)>> = vec![Vec::new(); n];
        let mut blk_has_indirect = vec![false; n];
        let mut n_indirect_blks = 0u32;

        let resolve_target = |target: &CallTarget| -> Option<&str> {
            match *target {
                CallTarget::Direct(cid) => {
                    fn_names.get(cid as usize).map(|s| canonical_symbol_name(s.as_ref()))
                }
                CallTarget::Ext(eid) => {
                    imports.get(eid as usize).map(|s| canonical_symbol_name(s.as_str()))
                }
                CallTarget::Indirect(_) => None,
            }
        };

        for (bi, b) in f.blocks.iter().enumerate() {
            let mut seen_in_blk: HashSet<u64> = HashSet::new();
            for inst in &b.insts {
                if let Inst::Call(ci) = inst {
                    if let Some(cname) = resolve_target(&ci.target) {
                        if !cname.is_empty() {
                            let h = fn_name_hash(cname);
                            direct_hashes.insert(h);
                            if seen_in_blk.insert(h) {
                                *callee_site_counts.entry(h).or_insert(0) += 1;
                                blk_direct[bi].push((cname, h));
                            }
                        }
                    } else if matches!(ci.target, CallTarget::Indirect(_)) {
                        blk_has_indirect[bi] = true;
                    }
                }
            }
            if let Terminator::TailCall { ref target, .. } = b.term {
                if let Some(cname) = resolve_target(target) {
                    if !cname.is_empty() {
                        let h = fn_name_hash(cname);
                        direct_hashes.insert(h);
                        if seen_in_blk.insert(h) {
                            *callee_site_counts.entry(h).or_insert(0) += 1;
                            blk_direct[bi].push((cname, h));
                        }
                    }
                } else if matches!(target, CallTarget::Indirect(_)) {
                    blk_has_indirect[bi] = true;
                }
            }
            if blk_has_indirect[bi] {
                n_indirect_blks += 1;
            }
        }

        // 2. Separate indirect (`dyn Trait` / fn-ptr) targets from plain call-stack edges:
        //    any edge from `f` whose callee is NOT a `CallTarget::Direct`/`Ext` in `f` (or is
        //    already flagged `is_indirect`) is attributed to `f`'s `CallTarget::Indirect` sites.
        let mut indirect_targets: Vec<(String, u64, u16)> = Vec::new();
        let mut indirect_total: u64 = 0;
        if n_indirect_blks > 0 && !fp.call_edges.is_empty() {
            for bl in &blk_direct {
                for &(cname, _) in bl {
                    direct_stripped.insert(stripped_fn_name_hash(cname));
                }
            }
            let mut ind_agg: HashMap<&str, u64> = HashMap::new();
            for ce in &fp.call_edges {
                if ce.count == 0 {
                    continue;
                }
                let is_direct_callee = direct_hashes.contains(&ce.callee_hash)
                    || direct_stripped.contains(&stripped_fn_name_hash(&ce.callee_name));
                if ce.is_indirect || !is_direct_callee {
                    *ind_agg.entry(ce.callee_name.as_str()).or_insert(0) += ce.count;
                    indirect_total = indirect_total.saturating_add(ce.count);
                }
            }
            if indirect_total > 0 {
                indirect_targets = ind_agg
                    .into_iter()
                    .map(|(name, cnt)| {
                        let share = ((cnt as u128 * 1000) / indirect_total as u128).min(1000) as u16;
                        (name.to_string(), cnt, share)
                    })
                    .collect();
                indirect_targets.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            }
        }

        // 3. Attribute raw callsite & explicit block counts to basic blocks.
        let mut raw_blk_w = vec![0u64; n];
        let mut has_call_blk = vec![false; n];
        for &(bb, cnt) in &fp.block_counts {
            let bi = bb as usize;
            if bi < n {
                raw_blk_w[bi] = raw_blk_w[bi].max(cnt);
            }
        }
        for bi in 0..n {
            if blk_has_indirect[bi] {
                has_call_blk[bi] = true;
                if indirect_total > 0 {
                    let share = (indirect_total / u64::from(n_indirect_blks)).max(1);
                    raw_blk_w[bi] = raw_blk_w[bi].max(share);
                }
            }
            for &(cname, chash) in &blk_direct[bi] {
                has_call_blk[bi] = true;
                let mut w = self.call_edge_count(&f.name, cname);
                // Frameless-leaf fallback: macOS `/usr/bin/sample` walks `[x29]` and can skip an
                // immediate caller frame when a tiny leaf callee omits `stp x29, x30`. Credit the
                // callee's own sample count (capped by `caller_inclusive`) when the caller is hot.
                if w == 0 && caller_inclusive > 0 {
                    let callee_cnt = self.entry_count(cname);
                    if callee_cnt > 0 {
                        let sites = u64::from(callee_site_counts.get(&chash).copied().unwrap_or(1));
                        w = (callee_cnt / sites).min(caller_inclusive);
                    }
                }
                if w > 0 {
                    raw_blk_w[bi] = raw_blk_w[bi].max(w);
                }
            }
        }

        // 4. Compute dominator & immediate post-dominator trees and propagate block weights.
        let dom = DomTree::compute(f);
        let ipdom = compute_ipdom(f);
        let mut block_weights = raw_blk_w.clone();
        if caller_inclusive > 0 {
            block_weights[0] = block_weights[0].max(caller_inclusive);
        }
        // Upward dominator propagation: every dominator executes >= any dominated block.
        for bi in 0..n {
            let w = raw_blk_w[bi];
            if w == 0 {
                continue;
            }
            let mut cur = bi;
            let mut steps = 0usize;
            while steps < n {
                let id = dom.idom[cur];
                if id == u32::MAX || id as usize == cur || id as usize >= n {
                    break;
                }
                let di = id as usize;
                block_weights[di] = block_weights[di].max(w);
                cur = di;
                steps += 1;
            }
        }
        // Downward post-dominator propagation: if `pd` post-dominates `bi`, `pd` executes >= `bi`.
        for bi in 0..n {
            let w = block_weights[bi];
            if w == 0 {
                continue;
            }
            let mut cur = bi;
            let mut steps = 0usize;
            while steps < n {
                let Some(pd) = ipdom[cur] else { break };
                if pd >= n || pd == cur {
                    break;
                }
                block_weights[pd] = block_weights[pd].max(w);
                cur = pd;
                steps += 1;
            }
        }

        // 5. Infer branch probabilities for every 2-way conditional branch via exclusive-arm
        //    dom/post-dom regions + entry-guard flow conservation.
        let mut cond_then_probs: Vec<Option<u16>> = vec![None; n];
        for bi in 0..n {
            let (ti, ei) = match f.blocks[bi].term {
                Terminator::BrIf { then_bb, else_bb, .. }
                | Terminator::BrICmp { then_bb, else_bb, .. }
                | Terminator::BrICmpImm { then_bb, else_bb, .. } => {
                    (then_bb.index(), else_bb.index())
                }
                _ => continue,
            };
            if ti == ei || ti >= n || ei >= n {
                continue;
            }
            // Explicit LBR/block-count probability always takes top priority.
            if let Some(explicit_p) =
                self.branch_prob_permille(&f.name, bi as u32, ti as u32, ei as u32)
            {
                cond_then_probs[bi] = Some(explicit_p);
                continue;
            }
            let stop = ipdom[bi];
            let reg_t = collect_arm_region(f, bi, ti, ei, stop);
            let reg_e = collect_arm_region(f, bi, ei, ti, stop);
            let (w_t, call_t, loop_t, cold_t) =
                summarize_exclusive_arm(f, &dom, &reg_t, &reg_e, &raw_blk_w, &has_call_blk, bi);
            let (w_e, call_e, loop_e, cold_e) =
                summarize_exclusive_arm(f, &dom, &reg_e, &reg_t, &raw_blk_w, &has_call_blk, bi);
            let unres_ind_t = indirect_total == 0 && reg_t.iter().any(|&b| blk_has_indirect[b]);
            let unres_ind_e = indirect_total == 0 && reg_e.iter().any(|&b| blk_has_indirect[b]);

            let inferred_p: Option<u16> = if w_t > 0 && w_e > 0 && w_t.saturating_add(w_e) >= 4 {
                let mut eff_t = w_t;
                let mut eff_e = w_e;
                // Conservation of flow at function entry guard (`bi == 0`): when one arm's
                // total call weight is `< 10%` of `caller_inclusive` and contains no inner loop,
                // the dominant arm accounts for the remaining `caller_inclusive - minor` samples!
                if bi == 0 && caller_inclusive >= 20 {
                    if w_e < w_t && !loop_e && w_e.saturating_mul(10) <= caller_inclusive {
                        eff_t = eff_t.max(caller_inclusive.saturating_sub(w_e));
                    } else if w_t < w_e && !loop_t && w_t.saturating_mul(10) <= caller_inclusive {
                        eff_e = eff_e.max(caller_inclusive.saturating_sub(w_t));
                    }
                }
                let tot = eff_t.saturating_add(eff_e);
                let p = ((eff_t as u128 * 1000) / tot as u128) as u16;
                Some(p.clamp(5, 995))
            } else if bi == 0
                && caller_inclusive >= 20
                && w_e > 0
                && w_t == 0
                && (!call_t || unres_ind_t)
                && !cold_t
                && !loop_e
                && w_e.saturating_mul(5) <= caller_inclusive
            {
                // Entry-guard conservation of flow: minor arm `e` accounts for <= 20% of caller,
                // while arm `t` is a leaf or unresolved-indirect fast path taking the rest!
                let eff_t = caller_inclusive.saturating_sub(w_e).max(1);
                let denom = eff_t.saturating_add(w_e);
                let p = ((eff_t as u128 * 1000) / denom as u128) as u16;
                Some(p.clamp(800, 995))
            } else if bi == 0
                && caller_inclusive >= 20
                && w_t > 0
                && w_e == 0
                && (!call_e || unres_ind_e)
                && !cold_e
                && !loop_t
                && w_t.saturating_mul(5) <= caller_inclusive
            {
                let eff_e = caller_inclusive.saturating_sub(w_t).max(1);
                let denom = eff_e.saturating_add(w_t);
                let pe = ((eff_e as u128 * 1000) / denom as u128) as u16;
                Some(1000u16.saturating_sub(pe.clamp(800, 995)))
            } else if w_t >= 3 && w_e == 0 && call_e && !unres_ind_e {
                let p = ((w_t as u128 * 1000) / (w_t.saturating_add(1) as u128)) as u16;
                Some(p.clamp(500, 995))
            } else if w_e >= 3 && w_t == 0 && call_t && !unres_ind_t {
                let pe = ((w_e as u128 * 1000) / (w_e.saturating_add(1) as u128)) as u16;
                Some(1000u16.saturating_sub(pe.clamp(500, 995)))
            } else if f.blocks[bi].loop_depth == 0
                && ((bi == 0 && caller_inclusive >= 8) || block_weights[bi] >= 12)
            {
                // `Vec::push` / `Sharded::lock` fast-vs-slow guard (entry OR dominated loop-depth-0
                // block after an empty-slice early return): one arm is a call-free fast leaf
                // (`!call_arm && !cold_arm`) while the sibling arm calls a slow helper with `<= 10%`
                // of this block's propagated weight!
                let ref_w = if bi == 0 { caller_inclusive.max(block_weights[0]) } else { block_weights[bi] };
                if call_e && !call_t && !cold_t && !loop_e && !unres_ind_e && w_e.saturating_mul(10) <= ref_w {
                    let eff_t = ref_w.saturating_sub(w_e).max(1);
                    let denom = eff_t.saturating_add(w_e.max(1));
                    let p = ((eff_t as u128 * 1000) / denom as u128) as u16;
                    Some(p.clamp(900, 995))
                } else if call_t
                    && !call_e
                    && !cold_e
                    && !loop_t
                    && !unres_ind_t
                    && w_t.saturating_mul(10) <= ref_w
                {
                    let eff_e = ref_w.saturating_sub(w_t).max(1);
                    let denom = eff_e.saturating_add(w_t.max(1));
                    let pe = ((eff_e as u128 * 1000) / denom as u128) as u16;
                    Some(1000u16.saturating_sub(pe.clamp(900, 995)))
                } else {
                    None
                }
            } else {
                None
            };
            cond_then_probs[bi] = inferred_p;
        }

        Some(InferredFnProfile { block_weights, cond_then_probs, indirect_targets })
    }

    /// Convenience wrapper returning the inferred `then_bb` probability (`1..=999` permille)
    /// for `(src_bb -> then_bb vs else_bb)` in `f`, combining explicit profile data with
    /// call-stack-to-CFG dom/post-dom attribution.
    pub fn inferred_branch_prob_permille(
        &self,
        f: &SsaFn,
        fn_names: &[Box<str>],
        imports: &[String],
        src_bb: u32,
        then_bb: u32,
        else_bb: u32,
    ) -> Option<u16> {
        if let Some(p) = self.branch_prob_permille(&f.name, src_bb, then_bb, else_bb) {
            return Some(p);
        }
        let inf = self.infer_cfg_profile(f, fn_names, imports)?;
        let bi = src_bb as usize;
        let p_raw = *inf.cond_then_probs.get(bi)?;
        let p = p_raw?;
        match f.blocks.get(bi)?.term {
            Terminator::BrIf { then_bb: tb, else_bb: eb, .. }
            | Terminator::BrICmp { then_bb: tb, else_bb: eb, .. }
            | Terminator::BrICmpImm { then_bb: tb, else_bb: eb, .. } => {
                if tb.0 == then_bb && eb.0 == else_bb {
                    Some(p)
                } else if tb.0 == else_bb && eb.0 == then_bb {
                    Some(1000u16.saturating_sub(p))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Returns dominant inferred indirect-call (`dyn Trait` / fn-ptr) targets for `f` from
    /// plain macOS `sample` call-stack profiles (`CALLSITE_BB_UNKNOWN`, `is_indirect = false`)
    /// filtered to targets whose share is at least `min_share_permille` (`0..=1000`).
    pub fn inferred_indirect_targets_for_fn(
        &self,
        f: &SsaFn,
        fn_names: &[Box<str>],
        imports: &[String],
        min_share_permille: u16,
    ) -> Vec<(String, u64, u16)> {
        let Some(inf) = self.infer_cfg_profile(f, fn_names, imports) else {
            return Vec::new();
        };
        inf.indirect_targets
            .into_iter()
            .filter(|&(_, _, share)| share >= min_share_permille)
            .collect()
    }
}

/// Call-stack-attributed per-function CFG profile synthesized by [`ProfileData::infer_cfg_profile`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct InferredFnProfile {
    /// Propagated execution weight per basic block (`len == f.blocks.len()`).
    pub block_weights: Vec<u64>,
    /// Inferred `then_bb` branch probability (`1..=999` permille) per basic block.
    pub cond_then_probs: Vec<Option<u16>>,
    /// Inferred indirect-call (`dyn Trait` / fn-ptr) targets `(callee_name, count, share_permille)`.
    pub indirect_targets: Vec<(String, u64, u16)>,
}

/// Computes immediate post-dominators (`ipdom[bi] = Some(pd)` with virtual exit `None`)
/// on `f`'s reversed CFG via iterative Cooper-Harvey-Kennedy dataflow.
fn compute_ipdom(f: &SsaFn) -> Vec<Option<usize>> {
    let n = f.blocks.len();
    if n == 0 {
        return Vec::new();
    }
    let exit_node = n;
    let total = n + 1;
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); total];
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); total];
    for (bi, b) in f.blocks.iter().enumerate() {
        let mut any_succ = false;
        b.term.for_each_succ(|s| {
            let si = s.index();
            if si < n {
                succs[bi].push(si);
                preds[si].push(bi);
                any_succ = true;
            }
        });
        if !any_succ {
            succs[bi].push(exit_node);
            preds[exit_node].push(bi);
        }
    }

    // Reverse post-order from `exit_node` along reversed edges (`preds`).
    let mut visited = vec![false; total];
    let mut postorder = Vec::with_capacity(total);
    let mut stack: Vec<(usize, usize)> = vec![(exit_node, 0)];
    visited[exit_node] = true;
    while let Some((u, idx)) = stack.pop() {
        if idx < preds[u].len() {
            let p = preds[u][idx];
            stack.push((u, idx + 1));
            if !visited[p] {
                visited[p] = true;
                stack.push((p, 0));
            }
        } else {
            postorder.push(u);
        }
    }
    postorder.reverse();
    let mut rpo_num = vec![usize::MAX; total];
    for (pos, &node) in postorder.iter().enumerate() {
        rpo_num[node] = pos;
    }

    let mut idom = vec![usize::MAX; total];
    idom[exit_node] = exit_node;
    let intersect = |mut a: usize, mut b: usize, idom: &[usize], rpo_num: &[usize]| -> usize {
        while a != b {
            while rpo_num[a] > rpo_num[b] {
                a = idom[a];
            }
            while rpo_num[b] > rpo_num[a] {
                b = idom[b];
            }
        }
        a
    };

    let mut changed = true;
    while changed {
        changed = false;
        for &u in &postorder {
            if u == exit_node {
                continue;
            }
            let mut new_idom = usize::MAX;
            for &s in &succs[u] {
                if idom[s] != usize::MAX {
                    new_idom = if new_idom == usize::MAX {
                        s
                    } else {
                        intersect(s, new_idom, &idom, &rpo_num)
                    };
                }
            }
            if new_idom != usize::MAX && idom[u] != new_idom {
                idom[u] = new_idom;
                changed = true;
            }
        }
    }

    (0..n)
        .map(|bi| {
            let d = idom[bi];
            if d < n { Some(d) } else { None }
        })
        .collect()
}

/// Collects blocks reachable from `arm_head` without passing through `stop`, `src_bb`, or `other_arm`.
fn collect_arm_region(
    f: &SsaFn,
    src_bb: usize,
    arm_head: usize,
    other_arm: usize,
    stop: Option<usize>,
) -> Vec<usize> {
    let n = f.blocks.len();
    let mut seen = vec![false; n];
    let mut out = Vec::new();
    let mut q = VecDeque::new();
    if arm_head < n && Some(arm_head) != stop && arm_head != src_bb && arm_head != other_arm {
        seen[arm_head] = true;
        q.push_back(arm_head);
    }
    while let Some(u) = q.pop_front() {
        out.push(u);
        f.blocks[u].term.for_each_succ(|s| {
            let si = s.index();
            if si < n
                && !seen[si]
                && Some(si) != stop
                && si != src_bb
                && si != other_arm
            {
                seen[si] = true;
                q.push_back(si);
            }
        });
    }
    out
}

/// Summarizes the strictly exclusive portion of `reg` (excluding any block also in `other_reg`),
/// returning `(weight, has_callsite, has_deeper_loop, is_cold_arm)`.
fn summarize_exclusive_arm(
    f: &SsaFn,
    dom: &DomTree,
    reg: &[usize],
    other_reg: &[usize],
    raw_blk_w: &[u64],
    has_call_blk: &[bool],
    src_bb: usize,
) -> (u64, bool, bool, bool) {
    let mut excl: Vec<usize> = Vec::with_capacity(reg.len());
    for &b in reg {
        if !other_reg.contains(&b) {
            excl.push(b);
        }
    }
    if excl.is_empty() {
        return (0, false, false, false);
    }
    let src_depth = f.blocks[src_bb].loop_depth;
    let mut has_call = false;
    let mut has_deeper_loop = false;
    let head = excl[0];
    let is_cold = f.blocks[head].is_cold
        || matches!(f.blocks[head].term, Terminator::Trap | Terminator::Unreachable);
    let mut pos_blks: Vec<usize> = Vec::new();
    for &b in &excl {
        if has_call_blk[b] {
            has_call = true;
        }
        if f.blocks[b].loop_depth > src_depth {
            has_deeper_loop = true;
        }
        if raw_blk_w[b] > 0 {
            pos_blks.push(b);
        }
    }
    // Sum weights of mutually non-dominating positive blocks in `excl` (sequential calls in the
    // same chain take `max`; disjoint sibling sub-arms inside `excl` sum cleanly!).
    let mut total_w = 0u64;
    for &b in &pos_blks {
        let b_id = crate::ir::BlockId(b as u32);
        let dominated_by_higher = pos_blks.iter().any(|&other| {
            other != b
                && raw_blk_w[other] >= raw_blk_w[b]
                && dom.dominates(crate::ir::BlockId(other as u32), b_id)
        });
        if !dominated_by_higher {
            total_w = total_w.saturating_add(raw_blk_w[b]);
        }
    }
    (total_w, has_call, has_deeper_loop, is_cold)
}

/// Process-wide module symbol-name table installed around `optimize_module` ONLY when PGO is
/// active, enabling `prefetch.rs` and `layout.rs` to resolve `CallTarget::Direct(FuncId)` into
/// canonical symbol names with zero signature churn and ~0.3 ns overhead when PGO is disabled.
static HAS_ACTIVE_FN_NAMES: AtomicBool = AtomicBool::new(false);
static ACTIVE_FN_NAMES: OnceLock<RwLock<Option<Arc<[Box<str>]>>>> = OnceLock::new();

/// RAII guard installing `m.names` for call-stack-driven PGO attribution during one module run.
pub struct ActiveFnNamesGuard {
    installed: bool,
}

impl ActiveFnNamesGuard {
    /// Installs `names` ONLY when an active [`ProfileData`] is present; no-op otherwise.
    pub fn install(names: &[Box<str>]) -> Self {
        if active_profile().is_none() || names.is_empty() {
            return Self { installed: false };
        }
        let arc: Arc<[Box<str>]> = Arc::from(names.to_vec().into_boxed_slice());
        let slot = ACTIVE_FN_NAMES.get_or_init(|| RwLock::new(None));
        if let Ok(mut guard) = slot.write() {
            *guard = Some(arc);
            HAS_ACTIVE_FN_NAMES.store(true, Ordering::Release);
            return Self { installed: true };
        }
        Self { installed: false }
    }
}

impl Drop for ActiveFnNamesGuard {
    fn drop(&mut self) {
        if self.installed
            && let Some(slot) = ACTIVE_FN_NAMES.get()
            && let Ok(mut guard) = slot.write()
        {
            *guard = None;
            HAS_ACTIVE_FN_NAMES.store(false, Ordering::Release);
        }
    }
}

/// Returns the active module function-name table if installed via [`ActiveFnNamesGuard`].
pub fn active_fn_names() -> Option<Arc<[Box<str>]>> {
    if !HAS_ACTIVE_FN_NAMES.load(Ordering::Acquire) {
        return None;
    }
    ACTIVE_FN_NAMES
        .get()?
        .read()
        .ok()?
        .as_ref()
        .map(Arc::clone)
}

/// Process-wide active profile (explicitly installed via [`set_active_profile`] or lazily
/// loaded from `CONCORDE_PGO_PROFILE`). Guarded by an `AtomicBool` fast path so non-PGO
/// compilations pay a single relaxed atomic load (~0.3 ns) with zero lock traffic.
static HAS_EXPLICIT_PROFILE: AtomicBool = AtomicBool::new(false);
static EXPLICIT_PROFILE: OnceLock<RwLock<Option<Arc<ProfileData>>>> = OnceLock::new();
static ACTIVE_ENV_PROFILE: OnceLock<Option<Arc<ProfileData>>> = OnceLock::new();

/// Explicitly installs (or clears with `None`) the active process-wide [`ProfileData`].
///
/// Called by `concorde-driver` when `--pgo-profile <path>` is passed so every `concorde-opt`
/// pass (`prefetch`, `layout`, `inline`) automatically consumes the profile without extra
/// pipeline plumbing.
pub fn set_active_profile(profile: Option<Arc<ProfileData>>) {
    let non_empty = profile.as_ref().is_some_and(|p| !p.is_empty());
    let slot = EXPLICIT_PROFILE.get_or_init(|| RwLock::new(None));
    if let Ok(mut guard) = slot.write() {
        *guard = if non_empty { profile } else { None };
        HAS_EXPLICIT_PROFILE.store(non_empty, Ordering::Release);
    }
}

/// Returns the active [`ProfileData`] installed via [`set_active_profile`] or lazily loaded
/// from `CONCORDE_PGO_PROFILE`, or `None` when PGO is disabled.
pub fn active_profile() -> Option<Arc<ProfileData>> {
    if HAS_EXPLICIT_PROFILE.load(Ordering::Acquire)
        && let Some(slot) = EXPLICIT_PROFILE.get()
        && let Ok(guard) = slot.read()
        && let Some(prof) = guard.as_ref()
    {
        return Some(Arc::clone(prof));
    }
    ACTIVE_ENV_PROFILE
        .get_or_init(|| {
            let path = std::env::var_os("CONCORDE_PGO_PROFILE")?;
            if path.is_empty() {
                return None;
            }
            match ProfileData::read_from_file(Path::new(&path)) {
                Ok(prof) if !prof.is_empty() => Some(Arc::new(prof)),
                Ok(_) => None,
                Err(err) => {
                    eprintln!(
                        "concorde: warning: failed to load CONCORDE_PGO_PROFILE={}: {err}",
                        Path::new(&path).display()
                    );
                    None
                }
            }
        })
        .as_ref()
        .map(Arc::clone)
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.buf.len())
            .ok_or_else(|| format!("ccprof unexpected EOF at offset {} (need {n} bytes)", self.pos))?;
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }

    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn string(&mut self) -> Result<String, String> {
        let len = self.u32()? as usize;
        let raw = self.take(len)?;
        std::str::from_utf8(raw)
            .map(|s| s.to_string())
            .map_err(|e| format!("ccprof invalid utf-8 symbol: {e}"))
    }
}

/// Standard IEEE 802.3 CRC-32 (polynomial `0xEDB8_8320`) with zero external dependencies.
fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in bytes {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ccprof_binary_roundtrip_crc_and_queries() {
        let mut p = ProfileData::new();
        p.record_sample("_hot_intern_ty", 8000);
        p.record_miss_sample("_hot_intern_ty", 420);
        p.record_block_sample("hot_intern_ty", 0, 8000);
        p.record_block_sample("hot_intern_ty", 1, 7800);
        p.record_block_sample("hot_intern_ty", 2, 200);
        p.record_branch_edge("hot_intern_ty", 0, 1, 975);
        p.record_branch_edge("hot_intern_ty", 0, 2, 25);
        p.record_call_edge("hot_intern_ty", "_sharded_lock", 6500, false);
        p.record_callsite_edge("hot_intern_ty", 3, "dyn_impl_fast", 920, true);
        p.record_callsite_edge("hot_intern_ty", 3, "dyn_impl_rare", 80, true);

        p.record_sample("sharded_lock", 1500);
        p.record_sample("cold_diag_err", 5);
        p.finalize();

        assert!(p.is_hot_func("hot_intern_ty"));
        assert!(p.is_hot_func("_hot_intern_ty"));
        assert!(p.is_cold_func("cold_diag_err"));
        assert!(p.is_cold_func("unseen_cold_fn"));
        assert_eq!(p.call_edge_count("hot_intern_ty", "sharded_lock"), 6500);
        assert_eq!(p.branch_prob_permille("hot_intern_ty", 0, 1, 2), Some(975));
        assert_eq!(p.branch_prob_permille("hot_intern_ty", 0, 2, 1), Some(25));

        let hint = p.partial_inline_split_hint("hot_intern_ty", 950).expect("split hint");
        assert_eq!(hint.guard_bb, 0);
        assert_eq!(hint.hot_succ, 1);
        assert_eq!(hint.cold_succ, 2);
        assert_eq!(hint.hot_permille, 975);

        let indirect = p.hot_indirect_targets("hot_intern_ty", Some(3), 500);
        assert_eq!(indirect, vec![("dyn_impl_fast", 920, 920)]);

        let encoded = p.encode();
        let decoded = ProfileData::decode(&encoded).expect("decode valid ccprof");
        assert_eq!(decoded, p);

        // Corrupt 1 byte -> CRC32 must reject cleanly.
        let mut corrupt = encoded.clone();
        corrupt[20] ^= 0x55;
        assert!(ProfileData::decode(&corrupt).is_err());

        // Truncated payload -> must reject cleanly.
        assert!(ProfileData::decode(&encoded[..20]).is_err());
    }

    #[test]
    fn ccprof_merge_combines_counts_deterministically() {
        let mut a = ProfileData::new();
        a.record_sample("foo", 100);
        a.record_call_edge("foo", "bar", 40, false);
        a.finalize();

        let mut b = ProfileData::new();
        b.record_sample("_foo", 250);
        b.record_call_edge("_foo", "_bar", 60, false);
        b.record_sample("baz", 50);
        b.finalize();

        a.merge(&b);
        assert_eq!(a.entry_count("foo"), 350);
        assert_eq!(a.call_edge_count("foo", "bar"), 100);
        assert_eq!(a.entry_count("baz"), 50);
    }

    #[test]
    fn wave132_callstack_sample_to_cfg_attribution_and_indirect_targets() {
        use crate::ir::{AbiReg, CallInfo, ICmpOp, Ty};

        // 1. Exact `eval_step` CFG from `/tmp/concorde2_bench/pgo` (static devirt + cold slow path):
        //    bb0: if tag < 250 -> bb1 (fast_dispatch) else -> bb5 (cold_slow_path)
        //    bb1: if fn_ptr == &FastAdd -> bb2 (Direct FastAdd::apply) else -> bb3
        //    bb3: if fn_ptr == &RareMul -> bb4 (Direct RareMul::apply) else -> bb6 (Direct RareXor::apply)
        //    bb2, bb4, bb6 -> ret; bb5 -> TailCall(cold_slow_path)
        let fn_names: Vec<Box<str>> = vec![
            "_RNvC3pgo9eval_step".into(),
            "_RNvXC3pgoNtB2_7FastAddNtB2_2Op5apply".into(),
            "_RNvXC3pgoNtB2_7RareMulNtB2_2Op5apply".into(),
            "_RNvXC3pgoNtB2_7RareXorNtB2_2Op5apply".into(),
            "_RNvC3pgo14cold_slow_path".into(),
        ];
        let mut f = SsaFn::new(0, fn_names[0].to_string());
        let x = f.new_val(Ty::I64);
        let tag = f.new_val(Ty::I64);
        let fptr = f.new_val(Ty::I64);
        f.params.extend([
            (AbiReg::Gpr(0), Ty::I64, x),
            (AbiReg::Gpr(1), Ty::I64, tag),
            (AbiReg::Gpr(2), Ty::I64, fptr),
        ]);
        let (b0, b1, b2, b3, b4, b5, b6) = (
            f.new_block(),
            f.new_block(),
            f.new_block(),
            f.new_block(),
            f.new_block(),
            f.new_block(),
            f.new_block(),
        );
        let r_fast = f.new_val(Ty::I64);
        let r_mul = f.new_val(Ty::I64);
        let r_xor = f.new_val(Ty::I64);
        f.blocks[b0.index()].insts.extend([
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: tag, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: fptr, ty: Ty::I64, reg: AbiReg::Gpr(2) },
        ]);
        f.blocks[b0.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: tag,
            imm: 250,
            then_bb: b1,
            else_bb: b5,
        };
        f.blocks[b1.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Eq,
            lhs: fptr,
            imm: 1,
            then_bb: b2,
            else_bb: b3,
        };
        f.blocks[b2.index()].insts.push(Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(1),
            args: vec![(AbiReg::Gpr(0), Ty::I64, x)],
            rets: vec![(AbiReg::Gpr(0), Ty::I64, r_fast)],
            lpad: None,
            lpad_catch: false,
        })));
        f.blocks[b2.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r_fast)]);
        f.blocks[b3.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Eq,
            lhs: fptr,
            imm: 2,
            then_bb: b4,
            else_bb: b6,
        };
        f.blocks[b4.index()].insts.push(Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(2),
            args: vec![(AbiReg::Gpr(0), Ty::I64, x)],
            rets: vec![(AbiReg::Gpr(0), Ty::I64, r_mul)],
            lpad: None,
            lpad_catch: false,
        })));
        f.blocks[b4.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r_mul)]);
        f.blocks[b5.index()].term = Terminator::TailCall {
            target: CallTarget::Direct(4),
            args: vec![(AbiReg::Gpr(0), Ty::I64, x)],
        };
        f.blocks[b6.index()].insts.push(Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(3),
            args: vec![(AbiReg::Gpr(0), Ty::I64, x)],
            rets: vec![(AbiReg::Gpr(0), Ty::I64, r_xor)],
            lpad: None,
            lpad_catch: false,
        })));
        f.blocks[b6.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r_xor)]);
        f.verify().unwrap();

        // Plain macOS `sample`-style profile: ZERO `block_counts`, ZERO `edge_probs`,
        // frameless-leaf `FastAdd::apply` = 133 samples (no direct edge!), `cold_slow_path` = 19!
        let mut prof = ProfileData::new();
        prof.record_sample("__RNvC3pgo9eval_step", 721);
        prof.record_sample("__RNvXC3pgoNtB2_7FastAddNtB2_2Op5apply", 133);
        prof.record_sample("__RNvC3pgo14cold_slow_path", 19);
        prof.record_call_edge("__RNvC3pgo9eval_step", "__RNvC3pgo14cold_slow_path", 19, false);
        prof.finalize();

        let inf = prof.infer_cfg_profile(&f, &fn_names, &[]).expect("infer eval_step");
        let p_entry = inf.cond_then_probs[b0.index()].expect("entry guard prob");
        let p_fast_add = inf.cond_then_probs[b1.index()].expect("FastAdd check prob");
        assert!(p_entry >= 950, "tag < 250 must infer >= 95% (got {p_entry})");
        assert!(p_fast_add >= 980, "FastAdd arm must infer >= 98% (got {p_fast_add})");

        // 2. Plain macOS `sample` (`is_indirect = false`) indirect `dyn Trait` target separation:
        let mut f_dyn = SsaFn::new(0, "dyn_dispatch".into());
        let fp_val = f_dyn.new_val(Ty::Ptr);
        f_dyn.params.push((AbiReg::Gpr(0), Ty::Ptr, fp_val));
        let d0 = f_dyn.new_block();
        let d_fast = f_dyn.new_block();
        let d_slow = f_dyn.new_block();
        let r0 = f_dyn.new_val(Ty::I64);
        f_dyn.blocks[d0.index()].insts.push(Inst::Param {
            dst: fp_val,
            ty: Ty::Ptr,
            reg: AbiReg::Gpr(0),
        });
        f_dyn.blocks[d0.index()].term = Terminator::BrICmpImm {
            ty: Ty::Ptr,
            op: ICmpOp::Ne,
            lhs: fp_val,
            imm: 0,
            then_bb: d_fast,
            else_bb: d_slow,
        };
        f_dyn.blocks[d_fast.index()].insts.push(Inst::Call(Box::new(CallInfo {
            target: CallTarget::Indirect(fp_val),
            args: Vec::new(),
            rets: vec![(AbiReg::Gpr(0), Ty::I64, r0)],
            lpad: None,
            lpad_catch: false,
        })));
        f_dyn.blocks[d_fast.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r0)]);
        f_dyn.blocks[d_slow.index()].term = Terminator::TailCall {
            target: CallTarget::Direct(4),
            args: Vec::new(),
        };
        f_dyn.verify().unwrap();

        let mut prof_dyn = ProfileData::new();
        prof_dyn.record_sample("dyn_dispatch", 1000);
        // All edges recorded with `is_indirect = false` (just like macOS `/usr/bin/sample`!).
        prof_dyn.record_call_edge("dyn_dispatch", "_RNvXC3pgoNtB2_7FastAddNtB2_2Op5apply", 950, false);
        prof_dyn.record_call_edge("dyn_dispatch", "_RNvXC3pgoNtB2_7RareMulNtB2_2Op5apply", 30, false);
        prof_dyn.record_call_edge("dyn_dispatch", "_RNvC3pgo14cold_slow_path", 20, false);
        prof_dyn.finalize();

        let ind = prof_dyn.inferred_indirect_targets_for_fn(&f_dyn, &fn_names, &[], 700);
        assert_eq!(ind.len(), 1, "only dominant indirect target (>= 70%) must be returned");
        assert_eq!(ind[0].0, "RNvXC3pgoNtB2_7FastAddNtB2_2Op5apply");
        assert_eq!(ind[0].1, 950);
        assert!(ind[0].2 >= 960 && ind[0].2 <= 975, "share excludes direct cold_slow_path: {}", ind[0].2);

        // Mach-O (`__RNv...`), ELF (`_RNv...`), and sample-stripped (`RNv...`) names must hash identically.
        assert_eq!(canonical_symbol_name("__RNvC3pgo9eval_step"), "RNvC3pgo9eval_step");
        assert_eq!(canonical_symbol_name("_RNvC3pgo9eval_step"), "RNvC3pgo9eval_step");
        assert_eq!(canonical_symbol_name("RNvC3pgo9eval_step"), "RNvC3pgo9eval_step");
        assert_eq!(fn_name_hash("__RNvC3pgo9eval_step"), fn_name_hash("RNvC3pgo9eval_step"));
    }

    #[test]
    fn wave133_sample_self_mode_thresholds_and_disambiguator_stripped_fallback() {
        use crate::ir::{AbiReg, CallInfo, ICmpOp, Ty};

        let mut prof = ProfileData::new();
        // 40 deep startup wrappers (`0 self | 2000 incl`), mimicking real `rustc-main` call stacks!
        for i in 0..40u32 {
            let mut fp = FuncProfile::new(&format!("startup_wrapper_{i}"));
            fp.entry_count = 2000;
            fp.total_samples = 0;
            prof.add_func(fp);
        }
        // Real on-CPU `rustc` functions with exclusive self samples `1..=60`.
        let infer_sym = "RNvMNtCs26XE1rynPLq_11rustc_infer5inferNtB2_16InferCtxtBuilder5build";
        let mut fp_infer = FuncProfile::new(infer_sym);
        fp_infer.entry_count = 60;
        fp_infer.total_samples = 60;
        prof.add_func(fp_infer);
        for i in 1..=40u64 {
            let mut fp = FuncProfile::new(&format!("rustc_hot_fn_{i}"));
            fp.entry_count = i * 2;
            fp.total_samples = i;
            prof.add_func(fp);
        }
        prof.finalize();

        // Exclusive self sum = 60 + 820 = 880 (NOT 80,000+ inflated by 40 wrappers!).
        assert!(prof.is_sample_based());
        assert_eq!(prof.total_samples, 880);
        assert!(
            prof.hot_threshold_samples <= 16,
            "hot cutoff must reflect real self samples, got {}",
            prof.hot_threshold_samples
        );
        // Startup wrappers (`0 self | 2000 incl`) must be WARM (`!hot && !cold`), never hot!
        assert!(!prof.is_hot_func("startup_wrapper_0"));
        assert!(!prof.is_cold_func("startup_wrapper_0"));
        // Real on-CPU hot functions must be HOT and NOT cold!
        assert!(prof.is_hot_func("rustc_hot_fn_25"));
        assert!(!prof.is_cold_func("rustc_hot_fn_25"));
        assert!(!prof.is_cold_func("rustc_hot_fn_5"));
        // Unexecuted functions must be COLD!
        assert!(prof.is_cold_func("never_executed_diag_fn"));

        // Cross-RUSTFLAGS metadata hash fallback (`CsZZZZZZZZZZ_` != `Cs26XE1rynPLq_`) must match!
        let alt_sym = "__RNvMNtCsZZZZZZZZZZ_11rustc_infer5inferNtB2_16InferCtxtBuilder5build";
        assert_eq!(
            strip_symbol_disambiguators(infer_sym),
            strip_symbol_disambiguators(alt_sym)
        );
        let (matched, is_exact) = prof.func_match_kind(alt_sym).expect("stripped fallback match");
        assert!(!is_exact);
        assert_eq!(matched.total_samples, 60);
        assert!(prof.is_hot_func(alt_sym));

        // Unresolved-indirect entry-guard conservation of flow: `bb0` branches to `b_fast`
        // (indirect call with 0 explicit edges, e.g. frameless leaf) vs `b_cold` (tailcall `cold_slow`
        // with 58 samples out of 572 caller samples) -> `b_fast` MUST be inferred hot (>= 850 pm)!
        let fn_names: Vec<Box<str>> = vec!["__RNvC3pgo9eval_step".into(), "__RNvC3pgo14cold_slow_path".into()];
        let mut f_ind = SsaFn::new(0, "__RNvC3pgo9eval_step".into());
        let b0 = f_ind.new_block();
        let b_fast = f_ind.new_block();
        let b_cold = f_ind.new_block();
        let tag = f_ind.new_val(Ty::I8);
        let fp_v = f_ind.new_val(Ty::Ptr);
        let r0 = f_ind.new_val(Ty::I64);
        f_ind.blocks[b0.index()].insts.extend([
            Inst::Param { dst: tag, ty: Ty::I8, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: fp_v, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
        ]);
        f_ind.blocks[b0.index()].term = Terminator::BrICmpImm {
            ty: Ty::I8,
            op: ICmpOp::ULt,
            lhs: tag,
            imm: 250,
            then_bb: b_fast,
            else_bb: b_cold,
        };
        f_ind.blocks[b_fast.index()].insts.push(Inst::Call(Box::new(CallInfo {
            target: CallTarget::Indirect(fp_v),
            args: Vec::new(),
            rets: vec![(AbiReg::Gpr(0), Ty::I64, r0)],
            lpad: None,
            lpad_catch: false,
        })));
        f_ind.blocks[b_fast.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r0)]);
        f_ind.blocks[b_cold.index()].term = Terminator::TailCall {
            target: CallTarget::Direct(1),
            args: Vec::new(),
        };
        f_ind.verify().unwrap();

        let mut prof_ind = ProfileData::new();
        prof_ind.record_sample("__RNvC3pgo9eval_step", 572);
        prof_ind.record_sample("__RNvC3pgo14cold_slow_path", 58);
        prof_ind.finalize();
        let inf = prof_ind.infer_cfg_profile(&f_ind, &fn_names, &[]).expect("inferred");
        let p_fast = inf.cond_then_probs[b0.index()].expect("entry guard prob");
        assert!(p_fast >= 850, "unresolved-indirect fast arm must be >= 850 pm, got {p_fast}");
    }

    #[test]
    fn wave136_non_entry_loop_depth0_guard_conservation_of_flow_inference() {
        use crate::ir::{AbiReg, CallInfo, CallTarget, ICmpOp, Inst, SsaFn, Terminator, Ty};

        // Models `TyCtxt::mk_args` / `Sharded::lock`:
        // `bb0`: entry empty check (`len == 0 -> bb_empty`, else `bb_work`).
        // `bb_work` (NOT `bb0`, loop_depth == 0, dominates a hot callee `fn1` with 100 samples!):
        // fast-vs-slow guard (`cached != 0 -> bb_fast_leaf` call-free, else `bb_slow` calling `fn2` 0 samples).
        // Non-entry conservation-of-flow must infer `bb_fast_leaf >= 900` pm!
        let fn_names: Vec<Box<str>> = vec![
            "__RNvC4test7mk_args".into(),
            "__RNvC4test10hot_lookup".into(),
            "__RNvC4test10slow_alloc".into(),
        ];
        let mut f = SsaFn::new(0, fn_names[0].to_string());
        let b0 = f.new_block();
        let b_empty = f.new_block();
        let b_work = f.new_block();
        let b_fast = f.new_block();
        let b_slow = f.new_block();
        let len = f.new_val(Ty::I64);
        let hit = f.new_val(Ty::I64);
        let r_slow = f.new_val(Ty::I64);
        let c0 = f.new_val(Ty::I64);
        f.blocks[b0.index()].insts.push(Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(0) });
        f.blocks[b0.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Eq,
            lhs: len,
            imm: 0,
            then_bb: b_empty,
            else_bb: b_work,
        };
        f.blocks[b_empty.index()].insts.push(Inst::Const { dst: c0, ty: Ty::I64, val: 0 });
        f.blocks[b_empty.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c0)]);
        f.blocks[b_work.index()].insts.push(Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(1),
            args: vec![(AbiReg::Gpr(0), Ty::I64, len)],
            rets: vec![(AbiReg::Gpr(0), Ty::I64, hit)],
            lpad: None,
            lpad_catch: false,
        })));
        f.blocks[b_work.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Ne,
            lhs: hit,
            imm: 0,
            then_bb: b_fast,
            else_bb: b_slow,
        };
        f.blocks[b_fast.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, hit)]);
        f.blocks[b_slow.index()].insts.push(Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(2),
            args: vec![(AbiReg::Gpr(0), Ty::I64, len)],
            rets: vec![(AbiReg::Gpr(0), Ty::I64, r_slow)],
            lpad: None,
            lpad_catch: false,
        })));
        f.blocks[b_slow.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r_slow)]);
        f.verify().unwrap();

        let mut prof = ProfileData::new();
        prof.flags = FLAG_SAMPLE_BASED;
        let mut fp = FuncProfile::new(&fn_names[0]);
        fp.total_samples = 40;
        fp.entry_count = 140;
        fp.call_edges.push(CallEdgeProfile {
            callsite_bb: CALLSITE_BB_UNKNOWN,
            callee_hash: fn_name_hash(canonical_symbol_name(&fn_names[1])),
            callee_name: canonical_symbol_name(&fn_names[1]).to_string(),
            count: 100,
            is_indirect: false,
        });
        prof.add_func(fp);
        prof.finalize();

        let inf = prof.infer_cfg_profile(&f, &fn_names, &[]).expect("inferred");
        let p_fast = inf.cond_then_probs[b_work.index()].expect("non-entry guard prob");
        assert!(p_fast >= 900, "non-entry fast-leaf guard must infer >= 900 pm, got {p_fast}");
    }
}
