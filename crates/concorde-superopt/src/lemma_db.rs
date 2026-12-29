//! Persistent CRC32-verified Compounding Lemma Database, Periodic Checkpoint Manager,
//! and Hours-Long `SIGINT` / Wall-Clock Budget Controller for `concorde-superopt`.
//!
//! Zero external dependencies: pure-Rust IEEE 802.3 CRC32, atomic temp-file + `fsync` + `rename`
//! persistence, async-signal-safe `SIGINT`/`SIGTERM` handler (`AtomicBool`), and flexible
//! duration parsing (`"30s"`, `"10m"`, `"6h"`, `"1h30m"`, `"inf"`).

use std::collections::HashMap;
use std::ffi::c_int;
use std::fs::{self, File};
use std::io::{self, ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::isa::{AppleCost, AppleCostModel, MAX_SUPER_INPUTS, SuperInst, SuperOp, SuperProg, SuperType};

const DB_MAGIC: [u8; 4] = *b"CSOP";
const DB_VERSION_V1: u32 = 1;
const DB_VERSION: u32 = 2;
static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

// ============================================================================
// Async-Signal-Safe SIGINT / SIGTERM Controller & Hours-Long Budget Tracker
// ============================================================================

static STOP_REQUESTED: AtomicBool = AtomicBool::new(false);
static HANDLER_INSTALLED: AtomicBool = AtomicBool::new(false);

const SIGINT: c_int = 2;
const SIGTERM: c_int = 15;

unsafe extern "C" {
    fn signal(sig: c_int, handler: usize) -> usize;
}

extern "C" fn handle_stop_signal(_sig: c_int) {
    // Async-signal-safe: single atomic store, no allocation, no locks.
    STOP_REQUESTED.store(true, Ordering::SeqCst);
}

/// Installs the async-signal-safe `SIGINT` / `SIGTERM` handler that sets [`stop_requested`].
/// Idempotent and safe to call multiple times from any thread.
pub fn install_sigint_handler() {
    if !HANDLER_INSTALLED.swap(true, Ordering::SeqCst) {
        let fn_addr = handle_stop_signal as *const () as usize;
        // SAFETY: `handle_stop_signal` is an `extern "C"` function that performs only a single
        // lock-free atomic store, which is strictly async-signal-safe on POSIX/macOS.
        unsafe {
            signal(SIGINT, fn_addr);
            signal(SIGTERM, fn_addr);
        }
    }
}

/// Returns `true` if `SIGINT`/`SIGTERM` or [`request_stop`] has requested graceful shutdown.
#[inline]
pub fn stop_requested() -> bool {
    STOP_REQUESTED.load(Ordering::Relaxed)
}

/// Programmatically triggers graceful shutdown (also useful for tests and cooperative cancellation).
#[inline]
pub fn request_stop() {
    STOP_REQUESTED.store(true, Ordering::SeqCst);
}

/// Clears the global graceful-shutdown flag before starting a new optimization run.
#[inline]
pub fn reset_stop_flag() {
    STOP_REQUESTED.store(false, Ordering::SeqCst);
}

/// Tracks wall-clock budget (`Some(Duration)` or `None` for unlimited hours-long runs) combined
/// with `SIGINT` graceful stop detection.
#[derive(Clone, Debug)]
pub struct BudgetTracker {
    start: Instant,
    budget: Option<Duration>,
}

impl BudgetTracker {
    /// Creates a new tracker starting now. `budget == None` runs until `SIGINT`.
    pub fn new(budget: Option<Duration>) -> Self {
        Self { start: Instant::now(), budget }
    }


    /// Creates an infinite-budget tracker that runs until `SIGINT` / [`request_stop`].
    pub fn infinite() -> Self {
        Self::new(None)
    }

    /// Parses human-readable CLI durations:
    /// `"inf"`, `"infinite"`, `"unlimited"`, `"none"` -> `Ok(None)`;
    /// `"500ms"`, `"30s"`, `"10m"`, `"6h"`, `"1d"`, `"1h30m"`, or bare integer seconds `"120"`.
    pub fn parse_budget(spec: &str) -> Result<Option<Duration>, String> {
        let s = spec.trim();
        if s.is_empty() {
            return Err("empty budget specification".to_string());
        }
        let lower = s.to_ascii_lowercase();
        if matches!(lower.as_str(), "inf" | "infinite" | "unlimited" | "none" | "forever") {
            return Ok(None);
        }
        if let Ok(secs) = lower.parse::<u64>() {
            return Ok(Some(Duration::from_secs(secs)));
        }

        let bytes = lower.as_bytes();
        let mut idx = 0usize;
        let mut total_ms: u128 = 0;
        let mut any = false;
        while idx < bytes.len() {
            let num_start = idx;
            while idx < bytes.len() && bytes[idx].is_ascii_digit() {
                idx += 1;
            }
            if idx == num_start {
                return Err(format!("invalid budget duration `{spec}`: expected number at offset {idx}"));
            }
            let val: u128 = lower[num_start..idx]
                .parse()
                .map_err(|_| format!("overflow parsing budget duration `{spec}`"))?;

            let unit_start = idx;
            while idx < bytes.len() && bytes[idx].is_ascii_alphabetic() {
                idx += 1;
            }
            let unit = &lower[unit_start..idx];
            let mult_ms: u128 = match unit {
                "ms" => 1,
                "s" | "sec" | "secs" => 1_000,
                "m" | "min" | "mins" => 60_000,
                "h" | "hr" | "hrs" => 3_600_000,
                "d" | "day" | "days" => 86_400_000,
                "" => 1_000,
                other => return Err(format!("unknown budget unit `{other}` in `{spec}`")),
            };
            total_ms = total_ms
                .checked_add(val.saturating_mul(mult_ms))
                .ok_or_else(|| format!("duration overflow in `{spec}`"))?;
            any = true;
        }
        if !any {
            return Err(format!("invalid budget duration `{spec}`"));
        }
        let clamped_ms = total_ms.min(u64::MAX as u128) as u64;
        Ok(Some(Duration::from_millis(clamped_ms)))
    }

    /// Returns `true` when either `SIGINT` was received or the wall-clock budget has elapsed.
    #[inline]
    pub fn should_stop(&self) -> bool {
        stop_requested() || self.is_expired()
    }

    /// Returns `true` only if the finite wall-clock budget has expired (ignoring `SIGINT`).
    #[inline]
    pub fn is_expired(&self) -> bool {
        self.budget.is_some_and(|b| self.start.elapsed() >= b)
    }

    /// Elapsed wall-clock time since this tracker was created.
    #[inline]
    pub fn elapsed(&self) -> Duration {
        self.start.elapsed()
    }

    /// Remaining wall-clock time, or `None` if unlimited.
    #[inline]
    pub fn remaining(&self) -> Option<Duration> {
        self.budget.map(|b| b.saturating_sub(self.start.elapsed()))
    }

    /// Configured total budget, or `None` if unlimited.
    #[inline]
    pub fn budget(&self) -> Option<Duration> {
        self.budget
    }

}

// ============================================================================
// Pure-Rust IEEE 802.3 CRC32
// ============================================================================

/// Computes the standard IEEE 802.3 CRC32 checksum of `data`.
pub fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc ^= byte as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
        }
    }
    !crc
}

// ============================================================================
// Lemma Types & Hardware Timing Metadata
// ============================================================================

/// Identifies which portfolio engine discovered a proven superoptimization lemma.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum LemmaSource {
    #[default]
    Unknown = 0,
    EGraph = 1,
    ObsEquiv = 2,
    Mcts = 3,
    StokePt = 4,
    Algebraic = 5,
    GpuBatch = 6,
    HilOracle = 7,
    Manual = 8,
    AlphaEvolve = 9,
}

impl LemmaSource {
    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Unknown),
            1 => Some(Self::EGraph),
            2 => Some(Self::ObsEquiv),
            3 => Some(Self::Mcts),
            4 => Some(Self::StokePt),
            5 => Some(Self::Algebraic),
            6 => Some(Self::GpuBatch),
            7 => Some(Self::HilOracle),
            8 => Some(Self::Manual),
            9 => Some(Self::AlphaEvolve),
            _ => None,
        }
    }

    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Unknown => "unknown",
            Self::EGraph => "egraph",
            Self::ObsEquiv => "obs_equiv",
            Self::Mcts => "mcts",
            Self::StokePt => "stoke_pt",
            Self::Algebraic => "algebraic",
            Self::GpuBatch => "gpu_batch",
            Self::HilOracle => "hil_oracle",
            Self::Manual => "manual",
            Self::AlphaEvolve => "alpha_evolve",
        }
    }
}

/// Target CPU microarchitecture tag recorded alongside hardware-timed lemmas.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ArchUarch {
    #[default]
    GenericArm64 = 0,
    AppleM4 = 1,
    AppleM5 = 2,
    X86Generic = 3,
    X86Zen5 = 4,
}

impl ArchUarch {
    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::GenericArm64),
            1 => Some(Self::AppleM4),
            2 => Some(Self::AppleM5),
            3 => Some(Self::X86Generic),
            4 => Some(Self::X86Zen5),
            _ => None,
        }
    }

    /// Detects the active host microarchitecture tag for hardware timing provenance.
    pub fn detect_host() -> Self {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            Self::AppleM5
        }
        #[cfg(all(not(target_os = "macos"), target_arch = "aarch64"))]
        {
            Self::GenericArm64
        }
        #[cfg(target_arch = "x86_64")]
        {
            Self::X86Generic
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            Self::GenericArm64
        }
    }
}

/// Formal verification method that issued a lemma's offline equivalence certificate.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CertMethod {
    #[default]
    Unproven = 0,
    Exhaustive = 1,
    CdclSat = 2,
    Algebraic = 3,
    TieredSat = 4,
}

impl CertMethod {
    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Unproven),
            1 => Some(Self::Exhaustive),
            2 => Some(Self::CdclSat),
            3 => Some(Self::Algebraic),
            4 => Some(Self::TieredSat),
            _ => None,
        }
    }
}

/// Offline formal equivalence certificate stored in `~/.concorde/lemmas.db` (P2-4B / R-5).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FormalCert {
    pub method: CertMethod,
    pub uarch: ArchUarch,
    /// Deterministic 64-bit digest binding `(orig_hash, opt_hash, method, uarch)`.
    pub cert_digest: u64,
    /// SAT solver conflict budget used to certify `UNSAT(orig(x) != opt(x))`.
    pub conflict_budget: u32,
}

impl FormalCert {
    /// Computes the deterministic certificate digest binding `(orig, opt, method, uarch)`.
    pub fn compute_digest(orig: &SuperProg, opt: &SuperProg, method: CertMethod, uarch: ArchUarch) -> u64 {
        let mut h = 0xCBF2_9CE4_8422_2325u64;
        for word in [
            orig.canonical_hash(),
            opt.canonical_hash(),
            ((orig.ty as u64) << 16) | ((orig.n_inputs as u64) << 8) | (method as u64),
            uarch as u64,
        ] {
            h ^= word;
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
        }
        h
    }

    pub fn new(
        orig: &SuperProg,
        opt: &SuperProg,
        method: CertMethod,
        uarch: ArchUarch,
        conflict_budget: u32,
    ) -> Self {
        Self {
            method,
            uarch,
            cert_digest: Self::compute_digest(orig, opt, method, uarch),
            conflict_budget,
        }
    }

    /// Re-verifies that this certificate digest matches `(orig, opt)` and is formally proven.
    pub fn verifies(&self, orig: &SuperProg, opt: &SuperProg) -> bool {
        self.method != CertMethod::Unproven
            && self.cert_digest == Self::compute_digest(orig, opt, self.method, self.uarch)
    }
}

/// Compact serializable summary of live Apple Silicon `MAP_JIT` cycle-counter timing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct HardwareTimingSummary {
    /// Measured nanoseconds per iteration scaled by 1000 (picoseconds/iter).
    pub ns_per_iter_x1000: u64,
    /// Estimated core cycles per iteration scaled by 1000 (millicycles/iter).
    pub est_cycles_x1000: u64,
    /// Optimal loop unroll factor (`1`, `2`, `4`, or `8`).
    pub unroll: u8,
    /// Whether 64-byte loop entry alignment was optimal.
    pub align64: bool,
    /// Actual emitted ARM64/NEON body code size in bytes.
    pub code_bytes: u32,
}

/// Lookup key uniquely identifying an input specification and optimization objective.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LemmaKey {
    pub orig_hash: u64,
    pub ty: SuperType,
    pub n_inputs: u8,
    pub prefer_size: bool,
}

impl LemmaKey {
}

/// Single persisted superoptimization lemma mapping an original spec to its best proven rewrite.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LemmaEntry {
    pub key: LemmaKey,
    pub orig: SuperProg,
    pub opt: SuperProg,
    pub orig_cost: AppleCost,
    pub opt_cost: AppleCost,
    pub hw_timing: Option<HardwareTimingSummary>,
    pub cert: Option<FormalCert>,
    pub source: LemmaSource,
    pub hits: u64,
    pub timestamp_secs: u64,
    pub proven: bool,
}

impl LemmaEntry {
    /// Constructs a new [`LemmaEntry`] from canonicalized `orig` and `opt` programs.
    pub fn new(
        orig: SuperProg,
        opt: SuperProg,
        prefer_size: bool,
        source: LemmaSource,
        proven: bool,
    ) -> Self {
        let orig_c = orig.dce();
        let opt_c = opt.dce();
        let model = AppleCostModel::new(prefer_size);
        let orig_cost = model.cost(&orig_c);
        let opt_cost = model.cost(&opt_c);
        let key = LemmaKey {
            orig_hash: orig_c.canonical_hash(),
            ty: orig_c.ty,
            n_inputs: orig_c.n_inputs,
            prefer_size,
        };
        let timestamp_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        Self {
            key,
            orig: orig_c,
            opt: opt_c,
            orig_cost,
            opt_cost,
            hw_timing: None,
            cert: None,
            source,
            hits: 0,
            timestamp_secs,
            proven,
        }
    }

    /// Attaches live Apple Silicon hardware timing metadata to this lemma.
    #[inline]
    pub fn with_hw_timing(mut self, hw: HardwareTimingSummary) -> Self {
        self.hw_timing = Some(hw);
        self
    }

    /// Attaches an offline formal SAT/exhaustive equivalence certificate to this lemma.
    #[inline]
    pub fn with_cert(mut self, cert: FormalCert) -> Self {
        if cert.verifies(&self.orig, &self.opt) {
            self.proven = true;
            self.cert = Some(cert);
        }
        self
    }

    /// Returns `true` if `self` is strictly better than `other` for the same [`LemmaKey`].
    ///
    /// Ordering priority:
    /// 1. SAT/SMT-proven lemmas strictly beat unproven candidates.
    /// 2. When optimizing for speed (`!prefer_size`) and both entries carry live Apple Silicon
    ///    hardware measurements, a >1% faster empirical timing wins (tie-breaking on static cost).
    /// 3. Otherwise, [`AppleCost::is_strictly_better_than`] breaks the comparison, with live
    ///    hardware verification breaking exact static-cost ties.
    pub fn is_strictly_better_than(&self, other: &Self) -> bool {
        if self.proven != other.proven {
            return self.proven;
        }
        if !self.key.prefer_size {
            if let (Some(a), Some(b)) = (self.hw_timing, other.hw_timing) {
                if a.ns_per_iter_x1000 > 0 && b.ns_per_iter_x1000 > 0 {
                    // Require >1% measured improvement to prevent hardware noise flapping.
                    let threshold = b.ns_per_iter_x1000.saturating_sub(b.ns_per_iter_x1000 / 100);
                    if a.ns_per_iter_x1000 < threshold {
                        return true;
                    }
                    let rev_threshold = a.ns_per_iter_x1000.saturating_sub(a.ns_per_iter_x1000 / 100);
                    if b.ns_per_iter_x1000 < rev_threshold {
                        return false;
                    }
                }
            }
        }
        if self.opt_cost.is_strictly_better_than(other.opt_cost) {
            return true;
        }
        if other.opt_cost.is_strictly_better_than(self.opt_cost) {
            return false;
        }
        // On exact static cost tie, prefer the entry with live Apple Silicon hardware timing.
        self.hw_timing.is_some() && other.hw_timing.is_none()
    }
}

/// Aggregate telemetry snapshot for a [`LemmaDb`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LemmaDbStats {
    pub entries: usize,
    pub proven_entries: usize,
    pub hw_verified_entries: usize,
    pub total_hits: u64,
    pub total_saved_score: u64,
    pub total_saved_bytes: u64,
}

// ============================================================================
// Persistent Compounding Lemma Database
// ============================================================================

/// Persistent, CRC32-verified superoptimization lemma database with O(1) lookup.
#[derive(Clone, Debug, Default)]
pub struct LemmaDb {
    entries: HashMap<LemmaKey, LemmaEntry>,
    dirty: bool,
}

impl LemmaDb {
    /// Creates an empty in-memory lemma database.
    pub fn new() -> Self {
        Self { entries: HashMap::new(), dirty: false }
    }

    /// Default user lemma database location: `$CONCORDE_LEMMAS_DB` or `~/.concorde/lemmas.db`.
    pub fn default_cache_path() -> PathBuf {
        if let Ok(custom) = std::env::var("CONCORDE_LEMMAS_DB")
            && !custom.is_empty()
        {
            return PathBuf::from(custom);
        }
        if let Ok(home) = std::env::var("HOME")
            && !home.is_empty()
        {
            return PathBuf::from(home).join(".concorde").join("lemmas.db");
        }
        PathBuf::from("/tmp/concorde_lemmas.db")
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub fn is_dirty(&self) -> bool {
        self.dirty
    }

    /// O(1) read-only lookup for a canonicalized specification under `prefer_size`.
    /// Verifies exact structural equality against `orig.dce()` to eliminate hash-collision risk.
    pub fn lookup(&self, orig: &SuperProg, prefer_size: bool) -> Option<&LemmaEntry> {
        let canon = orig.dce();
        let key = LemmaKey {
            orig_hash: canon.canonical_hash(),
            ty: canon.ty,
            n_inputs: canon.n_inputs,
            prefer_size,
        };
        let entry = self.entries.get(&key)?;
        if entry.orig == canon { Some(entry) } else { None }
    }


    /// Looks up `orig`, increments its hit counter if found, and returns the entry.
    pub fn lookup_and_hit(&mut self, orig: &SuperProg, prefer_size: bool) -> Option<&LemmaEntry> {
        let canon = orig.dce();
        let key = LemmaKey {
            orig_hash: canon.canonical_hash(),
            ty: canon.ty,
            n_inputs: canon.n_inputs,
            prefer_size,
        };
        if let Some(e) = self.entries.get_mut(&key) {
            if e.orig == canon {
                e.hits = e.hits.saturating_add(1);
                self.dirty = true;
                return Some(e);
            }
        }
        None
    }

    /// Inserts `entry` if absent, or replaces an existing entry only when `entry` is strictly
    /// better (never regresses an already-proven optimum). Returns `true` if the DB changed.
    pub fn insert_if_better(&mut self, entry: LemmaEntry) -> bool {
        if !entry.orig.is_valid() || !entry.opt.is_valid() {
            return false;
        }
        match self.entries.get(&entry.key) {
            None => {
                self.entries.insert(entry.key, entry);
                self.dirty = true;
                true
            }
            Some(existing) => {
                if entry.is_strictly_better_than(existing) {
                    let prev_hits = existing.hits;
                    let mut updated = entry;
                    updated.hits = updated.hits.max(prev_hits);
                    self.entries.insert(updated.key, updated);
                    self.dirty = true;
                    true
                } else {
                    false
                }
            }
        }
    }

    /// Merges all entries from `other` into `self`, keeping strictly better proofs.
    /// Returns the number of inserted or improved entries.
    pub fn merge(&mut self, other: &LemmaDb) -> usize {
        let mut changed = 0usize;
        for entry in other.entries.values() {
            if self.insert_if_better(entry.clone()) {
                changed += 1;
            }
        }
        changed
    }

    /// Iterates over all stored lemmas.
    pub fn entries(&self) -> impl Iterator<Item = &LemmaEntry> {
        self.entries.values()
    }

    /// Computes summary statistics across all stored lemmas.
    pub fn stats(&self) -> LemmaDbStats {
        let mut st = LemmaDbStats { entries: self.entries.len(), ..Default::default() };
        for e in self.entries.values() {
            if e.proven {
                st.proven_entries += 1;
            }
            if e.hw_timing.is_some() {
                st.hw_verified_entries += 1;
            }
            st.total_hits = st.total_hits.saturating_add(e.hits);
            st.total_saved_score =
                st.total_saved_score.saturating_add(e.orig_cost.score.saturating_sub(e.opt_cost.score) as u64);
            st.total_saved_bytes = st
                .total_saved_bytes
                .saturating_add(e.orig_cost.code_bytes.saturating_sub(e.opt_cost.code_bytes) as u64);
        }
        st
    }

    /// Serializes the entire database into the CRC32-protected binary format.
    pub fn to_bytes(&self) -> Vec<u8> {
        // Deterministic ordering by key for clean diffs & reproducible files.
        let mut items: Vec<&LemmaEntry> = self.entries.values().collect();
        items.sort_by_key(|e| (e.key.orig_hash, e.key.ty as u8, e.key.n_inputs, e.key.prefer_size));

        let mut buf = Vec::with_capacity(16 + items.len() * 192);
        buf.extend_from_slice(&DB_MAGIC);
        write_u32(&mut buf, DB_VERSION);
        write_u32(&mut buf, items.len() as u32);
        for e in items {
            encode_entry(&mut buf, e);
        }
        let checksum = crc32(&buf);
        write_u32(&mut buf, checksum);
        buf
    }

    /// Deserializes and CRC32-verifies a binary database buffer.
    pub fn from_bytes(bytes: &[u8]) -> io::Result<Self> {
        if bytes.len() < 16 {
            return Err(io::Error::new(ErrorKind::InvalidData, "lemma db truncated (< 16 bytes)"));
        }
        let payload_len = bytes.len() - 4;
        let stored_crc = u32::from_le_bytes([
            bytes[payload_len],
            bytes[payload_len + 1],
            bytes[payload_len + 2],
            bytes[payload_len + 3],
        ]);
        let actual_crc = crc32(&bytes[..payload_len]);
        if stored_crc != actual_crc {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                format!("lemma db CRC32 mismatch: stored=0x{stored_crc:08X} actual=0x{actual_crc:08X}"),
            ));
        }
        let mut r = Reader::new(&bytes[..payload_len]);
        let magic = r.read_bytes(4)?;
        if magic != DB_MAGIC {
            return Err(io::Error::new(ErrorKind::InvalidData, "lemma db invalid magic"));
        }
        let version = r.read_u32()?;
        if version != DB_VERSION && version != DB_VERSION_V1 {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                format!("unsupported lemma db version {version} (expected {DB_VERSION_V1}..={DB_VERSION})"),
            ));
        }
        let count = r.read_u32()? as usize;
        let mut entries = HashMap::with_capacity(count);
        for _ in 0..count {
            let entry = decode_entry(&mut r, version)?;
            entries.insert(entry.key, entry);
        }
        if !r.is_eof() {
            return Err(io::Error::new(ErrorKind::InvalidData, "trailing garbage in lemma db"));
        }
        Ok(Self { entries, dirty: false })
    }

    /// Loads and CRC32-verifies a database from `path`.
    pub fn load(path: &Path) -> io::Result<Self> {
        let bytes = fs::read(path)?;
        Self::from_bytes(&bytes)
    }

    /// Loads from `path`, returning an empty [`LemmaDb`] if the file does not yet exist.
    pub fn load_or_empty(path: &Path) -> io::Result<Self> {
        match Self::load(path) {
            Ok(db) => Ok(db),
            Err(e) if e.kind() == ErrorKind::NotFound => Ok(Self::new()),
            Err(e) => Err(e),
        }
    }

    /// Atomically persists the database to `path` via temp file + `fsync` + `rename`.
    pub fn save_atomic(&mut self, path: &Path) -> io::Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let bytes = self.to_bytes();
        let pid = std::process::id();
        let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let file_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("superopt_lemmas.db");
        let tmp_name = format!(".{file_name}.tmp.{pid}.{seq}");
        let tmp_path = path.with_file_name(tmp_name);

        let write_res = (|| -> io::Result<()> {
            let mut f = File::create(&tmp_path)?;
            f.write_all(&bytes)?;
            f.sync_all()?;
            drop(f);
            fs::rename(&tmp_path, path)?;
            Ok(())
        })();

        if write_res.is_err() {
            let _ = fs::remove_file(&tmp_path);
        } else {
            self.dirty = false;
        }
        write_res
    }
}

// ============================================================================
// Periodic Checkpoint Manager (Default 30s, Dirty-Gated Atomic Flush)
// ============================================================================

/// Manages periodic atomic checkpoints of a [`LemmaDb`] during minutes- or hours-long runs.
#[derive(Clone, Debug)]
pub struct CheckpointManager {
    path: Option<PathBuf>,
    interval: Duration,
    last_flush: Instant,
    flushes: u64,
}

impl CheckpointManager {
    pub const DEFAULT_INTERVAL: Duration = Duration::from_secs(30);

    pub fn new(path: Option<PathBuf>, interval: Duration) -> Self {
        Self { path, interval, last_flush: Instant::now(), flushes: 0 }
    }


    #[inline]
    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    #[inline]
    pub fn flushes(&self) -> u64 {
        self.flushes
    }

    /// Flushes `db` atomically if a path is configured, `db.is_dirty()`, and `interval` has elapsed.
    /// Returns `Ok(true)` if a checkpoint was written.
    pub fn maybe_flush(&mut self, db: &mut LemmaDb) -> io::Result<bool> {
        let Some(ref path) = self.path else {
            return Ok(false);
        };
        if !db.is_dirty() || self.last_flush.elapsed() < self.interval {
            return Ok(false);
        }
        db.save_atomic(path)?;
        self.last_flush = Instant::now();
        self.flushes += 1;
        Ok(true)
    }

    /// Forces an atomic checkpoint right now if a path is configured and `db.is_dirty()`.
    /// Typically called on graceful `SIGINT` exit or at the end of a run.
    pub fn force_flush(&mut self, db: &mut LemmaDb) -> io::Result<bool> {
        let Some(ref path) = self.path else {
            return Ok(false);
        };
        if !db.is_dirty() {
            return Ok(false);
        }
        db.save_atomic(path)?;
        self.last_flush = Instant::now();
        self.flushes += 1;
        Ok(true)
    }
}

// ============================================================================
// Binary Encoding / Decoding Helpers
// ============================================================================

#[inline]
fn write_u8(buf: &mut Vec<u8>, v: u8) {
    buf.push(v);
}

#[inline]
fn write_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

#[inline]
fn write_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn encode_prog(buf: &mut Vec<u8>, p: &SuperProg) {
    write_u8(buf, p.ty as u8);
    write_u8(buf, p.n_inputs);
    write_u8(buf, p.out_reg);
    write_u8(buf, p.insts.len() as u8);
    for t in &p.live_in_types {
        write_u8(buf, *t as u8);
    }
    for inst in &p.insts {
        write_u8(buf, inst.op.as_u8());
        write_u8(buf, inst.a);
        write_u8(buf, inst.b);
        write_u8(buf, inst.c);
        write_u64(buf, inst.imm);
        write_u64(buf, inst.imm_hi);
    }
}

fn encode_cost(buf: &mut Vec<u8>, c: &AppleCost) {
    write_u32(buf, c.crit_lat_x10);
    write_u32(buf, c.thru_x10);
    write_u32(buf, c.code_bytes);
    write_u8(buf, c.reg_pressure);
    write_u32(buf, c.score);
}

fn encode_entry(buf: &mut Vec<u8>, e: &LemmaEntry) {
    write_u64(buf, e.key.orig_hash);
    write_u8(buf, e.key.ty as u8);
    write_u8(buf, e.key.n_inputs);
    write_u8(buf, u8::from(e.key.prefer_size));
    write_u8(buf, u8::from(e.proven));
    write_u8(buf, e.source as u8);
    write_u64(buf, e.hits);
    write_u64(buf, e.timestamp_secs);
    encode_prog(buf, &e.orig);
    encode_prog(buf, &e.opt);
    encode_cost(buf, &e.orig_cost);
    encode_cost(buf, &e.opt_cost);
    match e.hw_timing {
        None => write_u8(buf, 0),
        Some(hw) => {
            write_u8(buf, 1);
            write_u64(buf, hw.ns_per_iter_x1000);
            write_u64(buf, hw.est_cycles_x1000);
            write_u8(buf, hw.unroll);
            write_u8(buf, u8::from(hw.align64));
            write_u32(buf, hw.code_bytes);
        }
    }
    match e.cert {
        None => write_u8(buf, 0),
        Some(c) => {
            write_u8(buf, 1);
            write_u8(buf, c.method as u8);
            write_u8(buf, c.uarch as u8);
            write_u64(buf, c.cert_digest);
            write_u32(buf, c.conflict_budget);
        }
    }
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn is_eof(&self) -> bool {
        self.pos == self.data.len()
    }

    fn read_bytes(&mut self, n: usize) -> io::Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| io::Error::new(ErrorKind::InvalidData, "reader offset overflow"))?;
        if end > self.data.len() {
            return Err(io::Error::new(ErrorKind::UnexpectedEof, "unexpected EOF in lemma db"));
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> io::Result<u8> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u32(&mut self) -> io::Result<u32> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> io::Result<u64> {
        let b = self.read_bytes(8)?;
        Ok(u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
    }
}

fn decode_prog(r: &mut Reader<'_>) -> io::Result<SuperProg> {
    let ty = SuperType::from_u8(r.read_u8()?)
        .ok_or_else(|| io::Error::new(ErrorKind::InvalidData, "invalid SuperType tag"))?;
    let n_inputs = r.read_u8()?;
    let out_reg = r.read_u8()?;
    let n_insts = r.read_u8()? as usize;
    let mut live_in_types = [ty; MAX_SUPER_INPUTS];
    for slot in &mut live_in_types {
        *slot = SuperType::from_u8(r.read_u8()?)
            .ok_or_else(|| io::Error::new(ErrorKind::InvalidData, "invalid live_in_types tag"))?;
    }
    let mut insts = Vec::with_capacity(n_insts);
    for _ in 0..n_insts {
        let op = SuperOp::from_u8(r.read_u8()?)
            .ok_or_else(|| io::Error::new(ErrorKind::InvalidData, "invalid SuperOp tag"))?;
        let a = r.read_u8()?;
        let b = r.read_u8()?;
        let c = r.read_u8()?;
        let imm = r.read_u64()?;
        let imm_hi = r.read_u64()?;
        insts.push(SuperInst { op, a, b, c, imm, imm_hi });
    }
    let prog = SuperProg { ty, n_inputs, insts, out_reg, live_in_types };
    if !prog.is_valid() {
        return Err(io::Error::new(ErrorKind::InvalidData, "decoded invalid SuperProg"));
    }
    Ok(prog)
}

fn decode_cost(r: &mut Reader<'_>) -> io::Result<AppleCost> {
    Ok(AppleCost {
        crit_lat_x10: r.read_u32()?,
        thru_x10: r.read_u32()?,
        code_bytes: r.read_u32()?,
        reg_pressure: r.read_u8()?,
        score: r.read_u32()?,
    })
}

fn decode_entry(r: &mut Reader<'_>, version: u32) -> io::Result<LemmaEntry> {
    let orig_hash = r.read_u64()?;
    let ty = SuperType::from_u8(r.read_u8()?)
        .ok_or_else(|| io::Error::new(ErrorKind::InvalidData, "invalid key SuperType"))?;
    let n_inputs = r.read_u8()?;
    let prefer_size = r.read_u8()? != 0;
    let proven = r.read_u8()? != 0;
    let source = LemmaSource::from_u8(r.read_u8()?)
        .ok_or_else(|| io::Error::new(ErrorKind::InvalidData, "invalid LemmaSource"))?;
    let hits = r.read_u64()?;
    let timestamp_secs = r.read_u64()?;
    let orig = decode_prog(r)?;
    let opt = decode_prog(r)?;
    let orig_cost = decode_cost(r)?;
    let opt_cost = decode_cost(r)?;
    let hw_tag = r.read_u8()?;
    let hw_timing = match hw_tag {
        0 => None,
        1 => Some(HardwareTimingSummary {
            ns_per_iter_x1000: r.read_u64()?,
            est_cycles_x1000: r.read_u64()?,
            unroll: r.read_u8()?,
            align64: r.read_u8()? != 0,
            code_bytes: r.read_u32()?,
        }),
        _ => return Err(io::Error::new(ErrorKind::InvalidData, "invalid hw_timing tag")),
    };
    let cert = if version >= DB_VERSION {
        match r.read_u8()? {
            0 => None,
            1 => {
                let method = CertMethod::from_u8(r.read_u8()?)
                    .ok_or_else(|| io::Error::new(ErrorKind::InvalidData, "invalid CertMethod"))?;
                let uarch = ArchUarch::from_u8(r.read_u8()?)
                    .ok_or_else(|| io::Error::new(ErrorKind::InvalidData, "invalid ArchUarch"))?;
                let cert_digest = r.read_u64()?;
                let conflict_budget = r.read_u32()?;
                let c = FormalCert { method, uarch, cert_digest, conflict_budget };
                if !c.verifies(&orig, &opt) {
                    return Err(io::Error::new(ErrorKind::InvalidData, "formal certificate digest mismatch"));
                }
                Some(c)
            }
            _ => return Err(io::Error::new(ErrorKind::InvalidData, "invalid cert tag")),
        }
    } else {
        None
    };
    Ok(LemmaEntry {
        key: LemmaKey { orig_hash, ty, n_inputs, prefer_size },
        orig,
        opt,
        orig_cost,
        opt_cost,
        hw_timing,
        cert,
        source,
        hits,
        timestamp_secs,
        proven,
    })
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_scalar_pair() -> (SuperProg, SuperProg) {
        // orig: (x << 3) + y (2 insts) -> opt: add x, y, lsl #3 (1 inst)
        let orig = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::reg_imm(SuperOp::ShlImm, 1, 3),
                SuperInst::binary(SuperOp::Add, 0, 2),
            ],
            3,
        );
        let opt = SuperProg::new(
            SuperType::I64,
            2,
            vec![SuperInst::shifted(SuperOp::AddLsl, 0, 1, 3)],
            2,
        );
        (orig, opt)
    }

    fn sample_neon_pair() -> (SuperProg, SuperProg) {
        // orig: (a ^ b) ^ c -> opt: eor3(a, b, c)
        let orig = SuperProg::new(
            SuperType::V128,
            3,
            vec![
                SuperInst::binary(SuperOp::VecXor, 0, 1),
                SuperInst::binary(SuperOp::VecXor, 3, 2),
            ],
            4,
        );
        let opt = SuperProg::new(
            SuperType::V128,
            3,
            vec![SuperInst::ternary(SuperOp::VecEor3, 0, 1, 2)],
            3,
        );
        (orig, opt)
    }

    #[test]
    fn crc32_standard_vector() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(b""), 0x0000_0000);
    }

    #[test]
    fn lemma_db_atomic_roundtrip_and_crc_corruption() {
        let mut db = LemmaDb::new();
        let (orig_s, opt_s) = sample_scalar_pair();
        let (orig_v, opt_v) = sample_neon_pair();

        let e1 = LemmaEntry::new(orig_s.clone(), opt_s.clone(), false, LemmaSource::ObsEquiv, true)
            .with_hw_timing(HardwareTimingSummary {
                ns_per_iter_x1000: 312,
                est_cycles_x1000: 1000,
                unroll: 4,
                align64: true,
                code_bytes: 4,
            });
        let e2 = LemmaEntry::new(orig_v.clone(), opt_v.clone(), false, LemmaSource::EGraph, true);

        assert!(db.insert_if_better(e1));
        assert!(db.insert_if_better(e2));
        assert!(db.is_dirty());
        assert_eq!(db.len(), 2);

        let path = PathBuf::from(format!("/tmp/concorde_lemma_db_test_{}.db", std::process::id()));
        db.save_atomic(&path).expect("atomic save");
        assert!(!db.is_dirty());

        let mut loaded = LemmaDb::load(&path).expect("load db");
        assert_eq!(loaded.len(), 2);
        let got_s = loaded.lookup(&orig_s, false).expect("scalar hit");
        assert_eq!(got_s.opt, opt_s);
        assert_eq!(got_s.hw_timing.unwrap().unroll, 4);
        assert_eq!(got_s.source, LemmaSource::ObsEquiv);

        let got_v = loaded.lookup_and_hit(&orig_v, false).expect("neon hit");
        assert_eq!(got_v.opt, opt_v);
        assert_eq!(got_v.hits, 1);

        // Corrupt a single payload byte and verify CRC32 rejects the file.
        let mut raw = fs::read(&path).unwrap();
        raw[10] ^= 0x01;
        assert!(LemmaDb::from_bytes(&raw).is_err());

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn insert_if_better_never_regresses() {
        let mut db = LemmaDb::new();
        let (orig, opt) = sample_scalar_pair();
        let best = LemmaEntry::new(orig.clone(), opt.clone(), false, LemmaSource::HilOracle, true);
        let worse = LemmaEntry::new(orig.clone(), orig.clone(), false, LemmaSource::Mcts, true);
        let unproven = LemmaEntry::new(orig.clone(), opt.clone(), false, LemmaSource::StokePt, false);

        assert!(db.insert_if_better(unproven));
        // Proven replaces unproven.
        assert!(db.insert_if_better(worse));
        // Strictly lower cost replaces worse proven.
        assert!(db.insert_if_better(best));
        // Worse proven cannot replace best.
        let worse2 = LemmaEntry::new(orig.clone(), orig.clone(), false, LemmaSource::EGraph, true);
        assert!(!db.insert_if_better(worse2));
        assert_eq!(db.lookup(&orig, false).unwrap().opt, opt);
    }

    #[test]
    fn checkpoint_manager_respects_interval_and_dirty_flag() {
        let path = PathBuf::from(format!("/tmp/concorde_ckpt_test_{}.db", std::process::id()));
        let mut mgr = CheckpointManager::new(Some(path.clone()), Duration::from_secs(60));
        let mut db = LemmaDb::new();
        let (orig, opt) = sample_scalar_pair();

        // Clean DB never writes.
        assert!(!mgr.force_flush(&mut db).unwrap());
        assert_eq!(mgr.flushes(), 0);

        db.insert_if_better(LemmaEntry::new(orig, opt, false, LemmaSource::Algebraic, true));
        // Interval not elapsed yet -> maybe_flush returns false.
        assert!(!mgr.maybe_flush(&mut db).unwrap());
        assert_eq!(mgr.flushes(), 0);

        // Force flush writes atomically and clears dirty flag.
        assert!(mgr.force_flush(&mut db).unwrap());
        assert_eq!(mgr.flushes(), 1);
        assert!(!db.is_dirty());
        assert!(path.exists());

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn budget_parser_and_sigint_flag() {
        assert_eq!(BudgetTracker::parse_budget("inf").unwrap(), None);
        assert_eq!(BudgetTracker::parse_budget("infinite").unwrap(), None);
        assert_eq!(BudgetTracker::parse_budget("500ms").unwrap(), Some(Duration::from_millis(500)));
        assert_eq!(BudgetTracker::parse_budget("30s").unwrap(), Some(Duration::from_secs(30)));
        assert_eq!(BudgetTracker::parse_budget("10m").unwrap(), Some(Duration::from_secs(600)));
        assert_eq!(BudgetTracker::parse_budget("6h").unwrap(), Some(Duration::from_secs(21_600)));
        assert_eq!(BudgetTracker::parse_budget("1h30m15s").unwrap(), Some(Duration::from_secs(5_415)));
        assert_eq!(BudgetTracker::parse_budget("45").unwrap(), Some(Duration::from_secs(45)));
        assert!(BudgetTracker::parse_budget("abc").is_err());

        reset_stop_flag();
        let tr = BudgetTracker::infinite();
        assert!(!tr.should_stop());
        request_stop();
        assert!(tr.should_stop());
        reset_stop_flag();
        assert!(!tr.should_stop());
    }
}
