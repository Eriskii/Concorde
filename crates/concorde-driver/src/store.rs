//! Global content-addressed immutable crate & world store (`~/.concorde/store`, `P1-1A`).
//!
//! Integrates `concorde_load::elastic_hash` (spec-exact BLAKE3-256 + ARM64 `FEAT_CRC32` `crc32c`),
//! `concorde_front::world_store::WorldStore` (zero-copy `mmap` `.ccw` Crate Prefix Images), and
//! `concorde_check::world_store` (zero-copy `mmap` `.cctw` checked type worlds) under one unified,
//! strictly stateless CLI store (NO background daemon):
//! - Store root: `CONCORDE_STORE_DIR`, else `$HOME/.concorde/store`, else `$TMPDIR/concorde-store`.
//! - Bypass switch: `CONCORDE_NO_STORE=1` disables all global store reads and writes with zero disk I/O.

use crate::libs::{Graph, in_registry};
use crate::pipeline::Cfg;
use concorde_front::world_store::{StoreKey as FrontStoreKey, WorldStore};
pub use concorde_load::elastic_hash::{Blake3Hasher, blake3_hash as blake3_256, crc32c};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Current binary schema/ABI version baked into every [`StoreKey`].
pub const STORE_ABI_VERSION: u32 = 1;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Convenience narrow-integer helpers on [`Blake3Hasher`].
pub(crate) trait Blake3Ext {
    fn update_u8(&mut self, v: u8) -> &mut Self;
    fn update_u16(&mut self, v: u16) -> &mut Self;
}

impl Blake3Ext for Blake3Hasher {
    #[inline]
    fn update_u8(&mut self, v: u8) -> &mut Self {
        self.update(&[v])
    }

    #[inline]
    fn update_u16(&mut self, v: u16) -> &mut Self {
        self.update(&v.to_le_bytes())
    }
}

pub fn hex_encode(bytes: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

/// 256-bit BLAKE3 content-addressed key for an immutable crate or world artifact.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StoreKey(pub [u8; 32]);

impl StoreKey {
    pub fn to_hex(self) -> String {
        hex_encode(&self.0)
    }

    #[inline]
    pub fn as_front_key(self) -> FrontStoreKey {
        FrontStoreKey(self.0)
    }
}

/// Complete, canonical inputs that define a crate's content-addressed [`StoreKey`].
#[derive(Clone, Debug)]
pub struct StoreKeyInput {
    pub abi_version: u32,
    pub compiler_id: u64,
    pub target_triple: String,
    pub opt_mode: u8,
    pub panic_abort: bool,
    pub crate_name: String,
    pub edition: u16,
    pub source_tree_hash: [u8; 32],
    pub cfgs: Vec<String>,
    pub dep_keys: Vec<(String, StoreKey)>,
}

impl StoreKeyInput {
    /// Computes the order-independent BLAKE3-256 [`StoreKey`] (sorting and deduplicating `cfgs` and `dep_keys`).
    pub fn compute(&self) -> StoreKey {
        let mut h = Blake3Hasher::new();
        h.update(b"concorde-store-key-v1");
        h.update_u32(self.abi_version);
        h.update_u64(self.compiler_id);
        h.update_len_bytes(self.target_triple.as_bytes());
        h.update_u8(self.opt_mode);
        h.update_u8(u8::from(self.panic_abort));
        h.update_len_bytes(self.crate_name.as_bytes());
        h.update_u16(self.edition);
        h.update(&self.source_tree_hash);

        let mut cfgs: Vec<&str> = self.cfgs.iter().map(String::as_str).collect();
        cfgs.sort_unstable();
        cfgs.dedup();
        h.update_u64(cfgs.len() as u64);
        for c in cfgs {
            h.update_len_bytes(c.as_bytes());
        }

        let mut deps: Vec<(&str, StoreKey)> = self.dep_keys.iter().map(|(n, k)| (n.as_str(), *k)).collect();
        deps.sort_unstable_by(|a, b| a.0.cmp(b.0).then_with(|| a.1.cmp(&b.1)));
        deps.dedup();
        h.update_u64(deps.len() as u64);
        for (name, key) in deps {
            h.update_len_bytes(name.as_bytes());
            h.update(&key.0);
        }

        StoreKey(h.finalize())
    }
}

/// Summary statistics for `concorde store status`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StoreStats {
    pub root: PathBuf,
    pub world_count: u64,
    pub world_bytes: u64,
    pub type_world_count: u64,
    pub type_world_bytes: u64,
    pub ccs_count: u64,
    pub ccs_bytes: u64,
    pub std_pack_count: u64,
    pub std_pack_bytes: u64,
    pub pm_host_count: u64,
    pub pm_host_bytes: u64,
    pub bs_count: u64,
    pub bs_bytes: u64,
    pub total_bytes: u64,
}

/// Unified content-addressed immutable crate & world store (`~/.concorde/store`).
#[derive(Clone, Debug)]
pub struct Store {
    root: PathBuf,
}

impl Store {
    /// Returns `true` when `CONCORDE_NO_STORE` disables the global store (`1`, `true`, `yes`, `on`).
    pub fn is_disabled() -> bool {
        std::env::var("CONCORDE_NO_STORE").ok().is_some_and(|v| {
            let s = v.trim();
            s == "1" || s.eq_ignore_ascii_case("true") || s.eq_ignore_ascii_case("yes") || s.eq_ignore_ascii_case("on")
        })
    }

    /// Resolves the store root: `CONCORDE_STORE_DIR` -> `$HOME/.concorde/store` -> `$TMPDIR/concorde-store`.
    pub fn default_root() -> PathBuf {
        if let Some(dir) = std::env::var_os("CONCORDE_STORE_DIR").filter(|s| !s.is_empty()) {
            return PathBuf::from(dir);
        }
        if let Some(home) = std::env::var_os("HOME").filter(|s| !s.is_empty()) {
            return PathBuf::from(home).join(".concorde").join("store");
        }
        std::env::temp_dir().join("concorde-store")
    }

    /// Opens the default global store, or returns `None` when `CONCORDE_NO_STORE=1` is active.
    pub fn open_default() -> Option<Self> {
        if Self::is_disabled() {
            return None;
        }
        Some(Self::at(Self::default_root()))
    }

    /// Opens a store rooted at an explicit directory `root`.
    pub fn at(root: PathBuf) -> Self {
        Self { root }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Directory inside the store holding shared `std` `.cpack` snapshots (`<root>/std/`).
    pub fn std_dir(&self) -> PathBuf {
        self.root.join("std")
    }

    /// Directory inside the store holding immutable proc-macro host binaries (`<root>/pm/`).
    pub fn pm_dir(&self) -> PathBuf {
        self.root.join("pm")
    }

    /// Directory inside the store holding immutable registry `build_script_build` binaries (`<root>/bs/`).
    pub fn bs_dir(&self) -> PathBuf {
        self.root.join("bs")
    }

    /// Directory inside the store holding `.cctw` checked type-world prefix images (`<root>/tw/`).
    pub fn tw_dir(&self) -> PathBuf {
        self.root.join("tw")
    }

    /// Directory inside the store holding `.ccs` pre-lowered registry code slices (`<root>/ccs/`).
    pub fn ccs_dir(&self) -> PathBuf {
        self.root.join("ccs")
    }

    /// Returns a [`WorldStore`] rooted at `self.root` (`<root>/world/v1/<hh>/<hex>.ccw`).
    pub fn front_world_store(&self) -> WorldStore {
        WorldStore::open_dir(&self.root)
    }

    /// Inspects store disk usage and object counts across `world/`, `tw/`, `ccs/`, `std/`, `pm/`, and `bs/`.
    pub fn stats(&self) -> StoreStats {
        let mut st = StoreStats { root: self.root.clone(), ..Default::default() };
        walk_dir_stats(&self.root.join("world"), &mut st.world_count, &mut st.world_bytes);
        walk_dir_stats(&self.tw_dir(), &mut st.type_world_count, &mut st.type_world_bytes);
        walk_dir_stats(&self.root.join("typeworld"), &mut st.type_world_count, &mut st.type_world_bytes);
        walk_dir_stats(&self.ccs_dir(), &mut st.ccs_count, &mut st.ccs_bytes);
        walk_dir_stats(&self.std_dir(), &mut st.std_pack_count, &mut st.std_pack_bytes);
        walk_dir_stats(&self.pm_dir(), &mut st.pm_host_count, &mut st.pm_host_bytes);
        walk_dir_stats(&self.bs_dir(), &mut st.bs_count, &mut st.bs_bytes);
        st.total_bytes = st
            .world_bytes
            .saturating_add(st.type_world_bytes)
            .saturating_add(st.ccs_bytes)
            .saturating_add(st.std_pack_bytes)
            .saturating_add(st.pm_host_bytes)
            .saturating_add(st.bs_bytes);
        st
    }

    /// Removes all cached artifacts (`world`, `tw`, `typeworld`, `ccs`, `std`, `pm`, `bs`) under `self.root`.
    pub fn clear(&self) -> Result<u64, String> {
        let before = self.stats().total_bytes;
        for sub in STORE_SUBDIRS {
            let p = self.root.join(sub);
            if p.exists() {
                std::fs::remove_dir_all(&p).map_err(|e| format!("{}: {e}", p.display()))?;
            }
        }
        Ok(before)
    }

    /// Enforces the configured global LRU disk cap (`CONCORDE_STORE_MAX_MB`, default 2048 MiB = 2 GiB) across all
    /// store subdirs while preserving every entry in `protect`. Non-blocking: skips if `.gc.lock` is held.
    pub(crate) fn enforce_budget(&self, protect: &[&Path]) {
        let Some(max_bytes) = store_max_bytes() else {
            return;
        };
        let (evicted, freed) = self.enforce_budget_bytes(max_bytes, protect);
        if evicted > 0 && std::env::var_os("CONCORDE_STORE_DEBUG").is_some() {
            eprintln!(
                "[store-gc] evicted {evicted} stale cache unit(s), freed {:.1} MiB (cap {:.1} MiB)",
                freed as f64 / (1024.0 * 1024.0),
                max_bytes as f64 / (1024.0 * 1024.0),
            );
        }
    }

    /// Deterministic core of [`Self::enforce_budget`]: sweeps stale `.tmp.`/`.lock` files (> 10 min old) and evicts
    /// oldest-mtime non-protected logical cache units across all store subdirs until `total_bytes <= max_bytes`.
    pub(crate) fn enforce_budget_bytes(&self, max_bytes: u64, protect: &[&Path]) -> (usize, u64) {
        let lock_path = self.root.join(".gc.lock");
        let Ok(Some(_guard)) = crate::inc::FileLock::try_acquire(&lock_path) else {
            return (0, 0);
        };
        let protect_keys: Vec<PathBuf> = protect.iter().map(|p| logical_unit_key(p)).collect();
        let now_ns = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        const STALE_TMP_NS: u128 = 600 * 1_000_000_000;
        let mut units: concorde_cpu::FxMap<PathBuf, StoreUnit> = concorde_cpu::FxMap::default();
        for sub in STORE_SUBDIRS {
            collect_store_units(&self.root.join(sub), now_ns, STALE_TMP_NS, &protect_keys, &mut units);
        }
        let mut total_bytes: u64 = units.values().map(|u| u.bytes).sum();
        if total_bytes <= max_bytes {
            return (0, 0);
        }
        let mut victims: Vec<(u128, PathBuf, StoreUnit)> = units
            .into_iter()
            .filter(|(_, u)| !u.protected)
            .map(|(k, u)| (u.newest_mtime_ns, k, u))
            .collect();
        victims.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let mut evicted = 0usize;
        let mut freed = 0u64;
        for (_, _, unit) in victims {
            if total_bytes <= max_bytes {
                break;
            }
            for f in &unit.files {
                let _ = std::fs::remove_file(f);
                if let Some(parent) = f.parent()
                    && parent != self.root
                {
                    let _ = std::fs::remove_dir(parent);
                }
            }
            total_bytes = total_bytes.saturating_sub(unit.bytes);
            freed = freed.saturating_add(unit.bytes);
            evicted += 1;
        }
        (evicted, freed)
    }
}

const STORE_SUBDIRS: [&str; 7] = ["world", "tw", "typeworld", "ccs", "std", "pm", "bs"];

/// Default global `~/.concorde/store` LRU disk cap in MiB (`CONCORDE_STORE_MAX_MB`, `0` disables).
pub const DEFAULT_STORE_MAX_MB: u64 = 2048;

/// Default single-entry size cap in MiB for non-`.ccw` artifacts (`ccs`/`tw`/`std`/`bs`/`pm`;
/// configurable via `CONCORDE_STORE_MAX_ENTRY_MB`, `0` disables).
pub const DEFAULT_NON_WORLD_MAX_ENTRY_MB: u64 = 512;

fn parse_store_mb_env(var: &str, default_mb: u64) -> Option<u64> {
    let mb = std::env::var(var).ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(default_mb);
    (mb > 0).then(|| mb.saturating_mul(1 << 20))
}

pub(crate) fn store_max_bytes() -> Option<u64> {
    parse_store_mb_env("CONCORDE_STORE_MAX_MB", DEFAULT_STORE_MAX_MB)
}

pub(crate) fn non_world_max_entry_bytes() -> Option<u64> {
    parse_store_mb_env("CONCORDE_STORE_MAX_ENTRY_MB", DEFAULT_NON_WORLD_MAX_ENTRY_MB)
}

/// Groups companion cache files (`*.ccs`+`*.meta`, `*.bin`+`*.meta`, `*.host`+`*.meta`, `*.cpack`+`*.cpack.front`)
/// into one logical unit key so LRU eviction never leaves dangling metadata or orphaned sidecars.
pub(crate) fn logical_unit_key(path: &Path) -> PathBuf {
    let s = path.to_string_lossy();
    let stripped = s
        .strip_suffix(".cpack.front")
        .or_else(|| s.strip_suffix(".cpack"))
        .or_else(|| s.strip_suffix(".meta"))
        .or_else(|| s.strip_suffix(".ccs"))
        .or_else(|| s.strip_suffix(".bin"))
        .or_else(|| s.strip_suffix(".host"))
        .or_else(|| s.strip_suffix(".ccw"))
        .or_else(|| s.strip_suffix(".cctw"))
        .unwrap_or(&s);
    PathBuf::from(stripped)
}

struct StoreUnit {
    newest_mtime_ns: u128,
    bytes: u64,
    files: Vec<PathBuf>,
    protected: bool,
}

fn is_transient_store_file(name: &str) -> bool {
    name.ends_with(".lock") || name.contains(".tmp.")
}

fn file_mtime_ns(meta: &std::fs::Metadata) -> u128 {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos())
}

fn collect_store_units(
    dir: &Path,
    now_ns: u128,
    stale_tmp_ns: u128,
    protect_keys: &[PathBuf],
    out: &mut concorde_cpu::FxMap<PathBuf, StoreUnit>,
) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let p = entry.path();
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_dir() {
            collect_store_units(&p, now_ns, stale_tmp_ns, protect_keys, out);
        } else if ft.is_file() {
            let Ok(meta) = entry.metadata() else {
                continue;
            };
            let mtime_ns = file_mtime_ns(&meta);
            let fname = entry.file_name();
            let name = fname.to_string_lossy();
            if is_transient_store_file(&name) {
                if now_ns.saturating_sub(mtime_ns) >= stale_tmp_ns {
                    let _ = std::fs::remove_file(&p);
                }
                continue;
            }
            let key = logical_unit_key(&p);
            let is_prot = protect_keys.iter().any(|pk| pk == &key);
            let unit = out.entry(key).or_insert_with(|| StoreUnit {
                newest_mtime_ns: 0,
                bytes: 0,
                files: Vec::new(),
                protected: false,
            });
            unit.newest_mtime_ns = unit.newest_mtime_ns.max(mtime_ns);
            unit.bytes = unit.bytes.saturating_add(meta.len());
            unit.protected |= is_prot;
            unit.files.push(p);
        }
    }
}

/// Refreshes `mtime`/`atime` of a hot cache artifact without opening it for write (`mmap`- & `ETXTBSY`-safe).
/// Rate-limited to skip syscalls when the file was already touched within the last 60 seconds.
pub(crate) fn touch_mtime(path: &Path) {
    let Ok(meta) = std::fs::metadata(path) else {
        return;
    };
    let now_ns = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    if now_ns.saturating_sub(file_mtime_ns(&meta)) < 60 * 1_000_000_000 {
        return;
    }
    touch_mtime_now(path);
}

#[cfg(unix)]
pub(crate) fn touch_mtime_now(path: &Path) {
    use std::os::unix::ffi::OsStrExt;
    let Ok(c_path) = std::ffi::CString::new(path.as_os_str().as_bytes()) else {
        return;
    };
    // SAFETY: `c_path` is NUL-terminated; passing null `times` sets both atime and mtime to current time.
    unsafe {
        let _ = libc::utimensat(libc::AT_FDCWD, c_path.as_ptr(), std::ptr::null(), 0);
    }
}

#[cfg(not(unix))]
pub(crate) fn touch_mtime_now(_path: &Path) {}

fn walk_dir_stats(dir: &Path, count: &mut u64, total_bytes: &mut u64) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let p = entry.path();
        if let Ok(ft) = entry.file_type() {
            if ft.is_dir() {
                walk_dir_stats(&p, count, total_bytes);
            } else if ft.is_file() {
                *count += 1;
                if let Ok(meta) = entry.metadata() {
                    *total_bytes += meta.len();
                }
            }
        }
    }
}

/// Atomic file write via uniquely named sibling temp file + `rename(2)`.
pub(crate) fn write_file_atomic(dest: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = dest.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let file_name = dest.file_name().and_then(|n| n.to_str()).unwrap_or("obj");
    let tmp = dest.with_file_name(format!(".{file_name}.tmp.{}.{seq}", std::process::id()));
    if let Err(e) = std::fs::write(&tmp, bytes) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("{}: {e}", tmp.display()));
    }
    if let Err(e) = std::fs::rename(&tmp, dest) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("rename {} -> {}: {e}", tmp.display(), dest.display()));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Zero-Copy `.ccw` World Store Integration for `std` Prefix Mounting
// ---------------------------------------------------------------------------

/// Computes the content-addressed `.ccw` [`StoreKey`] for a `std` front-end prefix under `opts`.
pub fn std_world_key(opts: &concorde_front::Options) -> StoreKey {
    let sysroot_hash = crate::inc::std_sysroot_source_hash(&opts.library);
    let mut src_h = Blake3Hasher::new();
    src_h.update(b"concorde-std-world-v1");
    src_h.update_u32(concorde_front::snapshot::SNAPSHOT_SCHEMA_VERSION);
    src_h.update_len_bytes(crate::rustc::compiler_version_str().as_bytes());
    src_h.update_u64(crate::inc::compiler_exe_id());
    src_h.update(&sysroot_hash.to_le_bytes());

    let mut cfgs = Vec::with_capacity(6);
    cfgs.push(format!("std_tier={}", opts.std_tier.tag()));
    cfgs.push(format!("bodies={}", u8::from(opts.bodies)));
    cfgs.push(format!("lazy_std_bodies={}", u8::from(opts.lazy_std_bodies)));
    cfgs.push(format!("test={}", u8::from(opts.test)));
    cfgs.push(format!("proc_macro={}", u8::from(opts.proc_macro)));
    cfgs.push(format!("lazy={}", u8::from(opts.lazy)));

    StoreKeyInput {
        abi_version: STORE_ABI_VERSION,
        compiler_id: crate::inc::compiler_exe_id(),
        target_triple: opts.target.triple.to_string(),
        opt_mode: 0,
        panic_abort: false,
        crate_name: "std".into(),
        edition: 2021,
        source_tree_hash: src_h.finalize(),
        cfgs,
        dep_keys: Vec::new(),
    }
    .compute()
}

/// Attempts a zero-copy `mmap` mount of a pre-built `.ccw` `std` prefix image from `store`.
/// Returns `Some((FrontSnapshot, path))` on verified hit (0 heap copies), or `None` on miss.
pub fn try_mount_std_world(
    store: &Store,
    opts: &concorde_front::Options,
) -> Option<(concorde_front::FrontSnapshot, PathBuf)> {
    let key = std_world_key(opts).as_front_key();
    let ws = store.front_world_store();
    let img = ws.get_mmap_trusted(&key).ok()??;
    let snap = img.mount_front_snapshot(false).ok()??;
    if !snap.verify_prefix_header(opts) || snap.header.lazy_std_bodies != opts.lazy_std_bodies {
        return None;
    }
    let img_path = ws.image_path(&key);
    touch_mtime(&img_path);
    Some((snap, img_path))
}

// ---------------------------------------------------------------------------
// Immutable Crate Classification & Deterministic Tree Hashing
// ---------------------------------------------------------------------------

/// Returns `true` iff `root` belongs to an immutable crate tree:
/// - Cargo registry source cache (`.../registry/src/...`), or
/// - Installed rustup/sysroot library tree (`.../rustlib/src/rust/library/...` or `.../.rustup/toolchains/...`).
///
/// Local workspace crates and path dependencies always return `false`.
pub fn is_immutable_crate(root: &Path) -> bool {
    if in_registry(root) {
        return true;
    }
    let s = root.to_string_lossy();
    s.contains("rustlib/src/rust/library") || s.contains(".rustup/toolchains/")
}

/// Collects all `.rs` source files under `dir` (skipping `target`, `.git`, `tests`, `benches`), sorted cleanly.
fn collect_crate_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    let mut subdirs = Vec::new();
    for entry in rd.flatten() {
        let p = entry.path();
        if let Ok(ft) = entry.file_type() {
            if ft.is_dir() {
                if !matches!(entry.file_name().to_str(), Some("target" | ".git" | "tests" | "benches")) {
                    subdirs.push(p);
                }
            } else if ft.is_file() && p.extension().is_some_and(|e| e == "rs") {
                out.push(p);
            }
        }
    }
    subdirs.sort();
    for d in subdirs {
        collect_crate_rs_files(&d, out);
    }
}

/// Deterministically hashes a crate's source tree (`root` file or directory) with parallel BLAKE3-256 over all
/// `.rs` files (sorted by relative path), returning `(tree_hash, file_count)`.
pub fn hash_crate_tree(root: &Path) -> Result<([u8; 32], usize), String> {
    hash_crate_tree_inner(root, true)
}

fn hash_crate_tree_inner(root: &Path, allow_parallel: bool) -> Result<([u8; 32], usize), String> {
    let base_dir = if root.is_dir() {
        root.to_path_buf()
    } else {
        root.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| Path::new(".")).to_path_buf()
    };
    let mut files = Vec::new();
    collect_crate_rs_files(&base_dir, &mut files);
    if files.is_empty() && root.is_file() {
        files.push(root.to_path_buf());
    }
    files.sort();
    files.dedup();
    if files.is_empty() {
        return Err(format!("no Rust source files found under `{}`", root.display()));
    }
    let file_hashes: Vec<[u8; 32]> = if !allow_parallel || files.len() < 16 {
        let mut out = Vec::with_capacity(files.len());
        for f in &files {
            let bytes = std::fs::read(f).map_err(|e| format!("{}: {e}", f.display()))?;
            out.push(blake3_256(&bytes));
        }
        out
    } else {
        let slots: Vec<std::sync::OnceLock<Result<[u8; 32], String>>> =
            (0..files.len()).map(|_| std::sync::OnceLock::new()).collect();
        const CHUNK: usize = 8;
        let n_chunks = files.len().div_ceil(CHUNK);
        let workers = concorde_cpu::Capabilities::global().cpu_threads.clamp(1, 16);
        concorde_cpu::shared_pool().for_each_claimed(n_chunks, workers, |ci| {
            let lo = ci * CHUNK;
            let hi = (lo + CHUNK).min(files.len());
            for i in lo..hi {
                let res = std::fs::read(&files[i])
                    .map(|b| blake3_256(&b))
                    .map_err(|e| format!("{}: {e}", files[i].display()));
                let _ = slots[i].set(res);
            }
        });
        let mut out = Vec::with_capacity(files.len());
        for slot in slots {
            out.push(slot.into_inner().unwrap()?);
        }
        out
    };
    let mut tree = Blake3Hasher::new();
    tree.update(b"concorde-crate-tree-v1");
    tree.update_u64(files.len() as u64);
    for (f, digest) in files.iter().zip(&file_hashes) {
        let rel = f.strip_prefix(&base_dir).unwrap_or(f);
        tree.update_len_bytes(rel.to_string_lossy().as_bytes());
        tree.update(digest);
    }
    Ok((tree.finalize(), files.len()))
}

/// Computes content-addressed [`StoreKey`]s bottom-up across `graph` for every immutable crate whose transitive
/// dependencies are also immutable. Mutable workspace crates (and any crate depending on one) yield `None`.
pub fn compute_crate_keys(cfg: &Cfg, graph: &Graph) -> Vec<Option<StoreKey>> {
    let n = graph.libs.len();
    let mut keys: Vec<Option<StoreKey>> = vec![None; n];
    let mut visited: Vec<u8> = vec![0; n]; // 0 = unvisited, 1 = visiting, 2 = done
    let compiler_id = crate::inc::compiler_exe_id();

    fn visit(
        idx: usize,
        cfg: &Cfg,
        graph: &Graph,
        compiler_id: u64,
        keys: &mut [Option<StoreKey>],
        visited: &mut [u8],
    ) -> Option<StoreKey> {
        if visited[idx] == 2 {
            return keys[idx];
        }
        if visited[idx] == 1 {
            return None;
        }
        visited[idx] = 1;
        let m = &graph.libs[idx];
        let mut dep_keys = Vec::with_capacity(graph.deps.get(idx).map_or(0, Vec::len));
        let mut all_deps_immutable = true;
        if let Some(deps) = graph.deps.get(idx) {
            for (ext_name, dep_idx) in deps {
                if let Some(dk) = visit(*dep_idx, cfg, graph, compiler_id, keys, visited) {
                    dep_keys.push((ext_name.clone(), dk));
                } else {
                    all_deps_immutable = false;
                }
            }
        }
        let key = if all_deps_immutable && is_immutable_crate(&m.root) {
            hash_crate_tree(&m.root).ok().map(|(tree_hash, _)| {
                StoreKeyInput {
                    abi_version: STORE_ABI_VERSION,
                    compiler_id,
                    target_triple: cfg.target.triple.to_string(),
                    opt_mode: cfg.opt_mode,
                    panic_abort: cfg.panic_abort,
                    crate_name: m.name.clone(),
                    edition: m.edition,
                    source_tree_hash: tree_hash,
                    cfgs: m.cfgs.clone(),
                    dep_keys,
                }
                .compute()
            })
        } else {
            None
        };
        keys[idx] = key;
        visited[idx] = 2;
        key
    }

    for i in 0..n {
        visit(i, cfg, graph, compiler_id, &mut keys, &mut visited);
    }
    keys
}

/// Partitioned immutable registry prefix (`graph.libs[0..len]`) ready for `.ccw` World Store lookup/capture.
#[derive(Clone, Debug, Default)]
pub struct ImmutablePrefix {
    pub len: usize,
    pub crate_keys: Vec<FrontStoreKey>,
}

fn collect_dir_files_depth(dir: &Path, depth: u8, out: &mut Vec<PathBuf>) {
    if depth > 2 {
        return;
    }
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let p = entry.path();
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_file() {
            // Skip native linker/object archives (`.a`/`.o` embed wall-clock `ar` timestamps on macOS),
            // Cargo dep-info/stamp files, and Concorde's own ephemeral `*.stdin.rs` probe files (`autocfg`).
            let skip_ext = p.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                matches!(e, "a" | "o" | "obj" | "d" | "lib" | "so" | "dylib" | "pdb" | "timestamp")
            });
            let skip_stdin = p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.ends_with(".stdin.rs"));
            if !skip_ext && !skip_stdin {
                out.push(p);
            }
        } else if ft.is_dir() && depth < 2 {
            collect_dir_files_depth(&p, depth + 1, out);
        }
    }
}

/// Deterministically hashes all files under `dir` (up to depth 2, sorted by relative path) with BLAKE3-256.
/// Missing or empty directories yield a fixed canonical empty-dir digest.
pub(crate) fn hash_dir_contents(dir: &Path) -> [u8; 32] {
    let mut files = Vec::new();
    if dir.is_dir() {
        collect_dir_files_depth(dir, 0, &mut files);
    }
    files.sort();
    files.dedup();
    let mut h = Blake3Hasher::new();
    h.update(b"concorde-dir-contents-v1");
    h.update_u64(files.len() as u64);
    for f in &files {
        let rel = f.strip_prefix(dir).unwrap_or(f);
        h.update_len_bytes(rel.to_string_lossy().as_bytes());
        match std::fs::read(f) {
            Ok(bytes) => {
                h.update_u8(1);
                h.update(&blake3_256(&bytes));
            }
            Err(_) => {
                h.update_u8(0);
            }
        }
    }
    h.finalize()
}

/// Sanitizes a prefix crate's Cargo environment for content-addressed global store keys so `CARGO_TARGET_DIR`
/// changes (`ctgt2` -> `ctgt3`) hit the global store while any 1-byte change in generated `OUT_DIR` files invalidates.
pub(crate) fn sanitize_prefix_env(env: &[(String, String)]) -> Vec<(String, String)> {
    let mut out = Vec::with_capacity(env.len());
    for (k, v) in env {
        if k == "OUT_DIR" {
            let digest = hash_dir_contents(Path::new(v));
            out.push(("OUT_DIR_CONTENT_BLAKE3".into(), hex_encode(&digest)));
        } else if k.starts_with("CARGO_TARGET_")
            || matches!(
                k.as_str(),
                "CARGO_MAKEFLAGS" | "CARGO_ENCODED_RUSTFLAGS" | "RUSTFLAGS" | "NUM_JOBS"
            )
        {
            continue;
        } else if v.contains("/build/") {
            let p = Path::new(v);
            if p.is_dir() {
                let digest = hash_dir_contents(p);
                out.push((k.clone(), format!("dir_blake3:{}", hex_encode(&digest))));
            } else if p.is_file() {
                let digest = std::fs::read(p).map(|b| blake3_256(&b)).unwrap_or([0u8; 32]);
                out.push((k.clone(), format!("file_blake3:{}", hex_encode(&digest))));
            } else {
                out.push((k.clone(), v.clone()));
            }
        } else {
            out.push((k.clone(), v.clone()));
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// Returns `true` if `graph` contains at least one immutable registry crate eligible for prefix caching.
pub(crate) fn has_immutable_registry_libs(graph: &Graph) -> bool {
    graph
        .libs
        .iter()
        .any(|m| is_immutable_crate(&m.root) && !crate::inc::is_sysroot_crate_name(&m.name))
}

/// Fast pre-check before hashing crate trees for `.ccw` registry-prefix partitioning: skips standalone builds
/// without Cargo/store, `build_script_build` crates (cached directly as executables in `<store>/bs/`), sysroot /
/// `rustc_bootstrap` / `force_unstable_if_unmarked` builds, and graphs without any immutable registry libs.
pub(crate) fn store_prefix_eligible_pre(cfg: &Cfg, graph: &Graph) -> bool {
    if cfg.pm_host
        || cfg.std_pack.is_some()
        || cfg.precompiled_std
        || graph.libs.is_empty()
        || Store::is_disabled()
        || crate::inc::no_std_pack_env()
        || cfg.target.no_std_only
        || crate::inc::is_cargo_build_script_cfg(cfg)
    {
        return false;
    }
    let has_store_ctx = crate::inc::cargo_cache_root(cfg).is_some()
        || std::env::var_os("CONCORDE_STORE_DIR").is_some_and(|s| !s.is_empty());
    if !has_store_ctx {
        return false;
    }
    if cfg.crate_name.as_deref().is_some_and(crate::inc::is_sysroot_crate_name)
        || graph.libs.iter().any(|m| crate::inc::is_sysroot_crate_name(&m.name))
    {
        return false;
    }
    if cfg.force_unstable_if_unmarked
        || crate::inc::has_rustc_bootstrap_cfg(&cfg.cfgs)
        || graph.libs.iter().any(|m| crate::inc::has_rustc_bootstrap_cfg(&m.cfgs))
    {
        return false;
    }
    has_immutable_registry_libs(graph)
}

/// Pre-stub immutable proc-macro keys plus already-computed crate tree hashes reused by `partition_immutable_prefix`.
#[derive(Default)]
pub(crate) struct OrigPmKeys {
    pub keys: concorde_cpu::FxMap<PathBuf, StoreKey>,
    pub tree_hashes: concorde_cpu::FxMap<PathBuf, [u8; 32]>,
}

/// Captures content-addressed [`StoreKey`]s for immutable proc-macro crates in `pms` (and ONLY their transitive
/// dependencies, reusing tree hashes later in `partition_immutable_prefix`) BEFORE `pm::prepare` replaces their
/// `m.root` with ephemeral `/tmp/concorde-pm-*/stub_N.rs` files.
pub(crate) fn capture_orig_pm_keys(cfg: &Cfg, graph: &Graph, pms: &[usize]) -> OrigPmKeys {
    let mut out = OrigPmKeys::default();
    if pms.is_empty() || !store_prefix_eligible_pre(cfg, graph) {
        return out;
    }
    let n = graph.libs.len();
    let compiler_id = crate::inc::compiler_exe_id();
    let mut keys: Vec<Option<StoreKey>> = vec![None; n];
    let mut visited: Vec<u8> = vec![0; n];

    #[allow(clippy::too_many_arguments)]
    fn visit(
        idx: usize,
        cfg: &Cfg,
        graph: &Graph,
        compiler_id: u64,
        keys: &mut [Option<StoreKey>],
        visited: &mut [u8],
        tree_hashes: &mut concorde_cpu::FxMap<PathBuf, [u8; 32]>,
    ) -> Option<StoreKey> {
        if visited[idx] == 2 {
            return keys[idx];
        }
        if visited[idx] == 1 {
            return None;
        }
        visited[idx] = 1;
        let m = &graph.libs[idx];
        let mut dep_keys = Vec::with_capacity(graph.deps.get(idx).map_or(0, Vec::len));
        let mut all_deps_immutable = true;
        if let Some(deps) = graph.deps.get(idx) {
            for (ext_name, dep_idx) in deps {
                if let Some(dk) = visit(*dep_idx, cfg, graph, compiler_id, keys, visited, tree_hashes) {
                    dep_keys.push((ext_name.clone(), dk));
                } else {
                    all_deps_immutable = false;
                }
            }
        }
        let key = if all_deps_immutable && is_immutable_crate(&m.root) && !crate::inc::is_sysroot_crate_name(&m.name) {
            let th = if let Some(&h) = tree_hashes.get(&m.root) {
                Some(h)
            } else {
                hash_crate_tree(&m.root).ok().map(|(h, _)| {
                    tree_hashes.insert(m.root.clone(), h);
                    h
                })
            };
            th.map(|tree_hash| {
                StoreKeyInput {
                    abi_version: STORE_ABI_VERSION,
                    compiler_id,
                    target_triple: cfg.target.triple.to_string(),
                    opt_mode: 0,
                    panic_abort: false,
                    crate_name: m.name.clone(),
                    edition: m.edition,
                    source_tree_hash: tree_hash,
                    cfgs: m.cfgs.clone(),
                    dep_keys,
                }
                .compute()
            })
        } else {
            None
        };
        keys[idx] = key;
        visited[idx] = 2;
        key
    }

    for &idx in pms {
        if idx < n
            && let Some(key) = visit(idx, cfg, graph, compiler_id, &mut keys, &mut visited, &mut out.tree_hashes)
            && let Some(path) = graph.paths.get(idx)
            && !path.as_os_str().is_empty()
        {
            out.keys.insert(path.clone(), key);
        }
    }
    out
}

/// Hashes all candidate immutable crate source trees in `graph` in parallel (`shared_pool` when `>= 4` crates),
/// skipping any roots already hashed in `cached_hashes`.
fn hash_immutable_trees_parallel(
    graph: &Graph,
    cached_hashes: &concorde_cpu::FxMap<PathBuf, [u8; 32]>,
) -> Vec<Option<[u8; 32]>> {
    let n = graph.libs.len();
    let mut out = vec![None; n];
    let mut candidates = Vec::new();
    for i in 0..n {
        let m = &graph.libs[i];
        if crate::pm::is_pm(m) || !is_immutable_crate(&m.root) || crate::inc::is_sysroot_crate_name(&m.name) {
            continue;
        }
        if let Some(&h) = cached_hashes.get(&m.root) {
            out[i] = Some(h);
        } else {
            candidates.push(i);
        }
    }
    if candidates.len() < 4 {
        for &i in &candidates {
            out[i] = hash_crate_tree(&graph.libs[i].root).ok().map(|(h, _)| h);
        }
        return out;
    }
    let slots: Vec<std::sync::OnceLock<Option<[u8; 32]>>> =
        (0..candidates.len()).map(|_| std::sync::OnceLock::new()).collect();
    let workers = concorde_cpu::Capabilities::global().cpu_threads.clamp(1, 16);
    concorde_cpu::shared_pool().for_each_claimed(candidates.len(), workers, |ci| {
        let idx = candidates[ci];
        // NEVER re-enter `shared_pool()` inside an outer `for_each_claimed` worker (`job_lock` is non-reentrant!).
        let h = hash_crate_tree_inner(&graph.libs[idx].root, false).ok().map(|(h, _)| h);
        let _ = slots[ci].set(h);
    });
    for (ci, slot) in slots.into_iter().enumerate() {
        out[candidates[ci]] = slot.into_inner().flatten();
    }
    out
}

/// Partitions `graph` in place so all immutable registry crates (including stubs of immutable proc-macro crates)
/// whose transitive dependencies are also immutable sit at `0..prefix.len` in **strict canonical topological order**
/// (independent of Cargo discovery order so `.ccw`/`.cctw` keys are 100% deterministic across parallel builds),
/// remapping `graph.deps`, `graph.user`, and `pm_crates` consistently.
pub(crate) fn partition_immutable_prefix(
    cfg: &Cfg,
    graph: &mut Graph,
    orig_pm: &OrigPmKeys,
    pm_crates: &mut [(usize, Vec<concorde_expand::procmacro::PmDecl>)],
) -> ImmutablePrefix {
    let n = graph.libs.len();
    if n == 0 {
        return ImmutablePrefix::default();
    }
    let tree_hashes = hash_immutable_trees_parallel(graph, &orig_pm.tree_hashes);
    let compiler_id = crate::inc::compiler_exe_id();
    let mut keys: Vec<Option<StoreKey>> = vec![None; n];
    let mut visited: Vec<u8> = vec![0; n];

    #[allow(clippy::too_many_arguments)]
    fn visit(
        idx: usize,
        cfg: &Cfg,
        graph: &Graph,
        tree_hashes: &[Option<[u8; 32]>],
        orig_pm_keys: &concorde_cpu::FxMap<PathBuf, StoreKey>,
        compiler_id: u64,
        keys: &mut [Option<StoreKey>],
        visited: &mut [u8],
    ) -> Option<StoreKey> {
        if visited[idx] == 2 {
            return keys[idx];
        }
        if visited[idx] == 1 {
            return None;
        }
        visited[idx] = 1;
        let m = &graph.libs[idx];
        if crate::inc::is_sysroot_crate_name(&m.name) {
            visited[idx] = 2;
            return None;
        }
        let mut dep_keys = Vec::with_capacity(graph.deps.get(idx).map_or(0, Vec::len));
        let mut all_deps_immutable = true;
        if let Some(deps) = graph.deps.get(idx) {
            for (ext_name, dep_idx) in deps {
                if let Some(dk) = visit(*dep_idx, cfg, graph, tree_hashes, orig_pm_keys, compiler_id, keys, visited) {
                    dep_keys.push((ext_name.clone(), dk));
                } else {
                    all_deps_immutable = false;
                }
            }
        }
        let key = if !all_deps_immutable {
            None
        } else if crate::pm::is_pm(m) {
            graph
                .paths
                .get(idx)
                .and_then(|p| orig_pm_keys.get(p))
                .and_then(|orig_key| {
                    let stub_bytes = std::fs::read(&m.root).ok()?;
                    let mut h = Blake3Hasher::new();
                    h.update(b"concorde-pm-stub-v1");
                    h.update(&orig_key.0);
                    h.update(&blake3_256(&stub_bytes));
                    Some(
                        StoreKeyInput {
                            abi_version: STORE_ABI_VERSION,
                            compiler_id,
                            target_triple: cfg.target.triple.to_string(),
                            opt_mode: 0,
                            panic_abort: false,
                            crate_name: m.name.clone(),
                            edition: m.edition,
                            source_tree_hash: h.finalize(),
                            cfgs: m.cfgs.clone(),
                            dep_keys,
                        }
                        .compute(),
                    )
                })
        } else if let Some(tree_hash) = tree_hashes[idx] {
            Some(
                StoreKeyInput {
                    abi_version: STORE_ABI_VERSION,
                    compiler_id,
                    target_triple: cfg.target.triple.to_string(),
                    opt_mode: 0,
                    panic_abort: false,
                    crate_name: m.name.clone(),
                    edition: m.edition,
                    source_tree_hash: tree_hash,
                    cfgs: m.cfgs.clone(),
                    dep_keys,
                }
                .compute(),
            )
        } else {
            None
        };
        keys[idx] = key;
        visited[idx] = 2;
        key
    }

    for i in 0..n {
        visit(i, cfg, graph, &tree_hashes, &orig_pm.keys, compiler_id, &mut keys, &mut visited);
    }

    // Build canonical deterministic topological order (sorted by `(name, StoreKey)` both at top-level and per
    // crate's deps) so parallel Cargo builds never permute `prefix_order` and miss the `.ccw`/`.cctw` cache!
    let mut eligible: Vec<usize> = (0..n).filter(|&i| keys[i].is_some()).collect();
    eligible.sort_unstable_by(|&a, &b| {
        graph.libs[a]
            .name
            .cmp(&graph.libs[b].name)
            .then_with(|| keys[a].cmp(&keys[b]))
    });
    let mut prefix_order: Vec<usize> = Vec::with_capacity(eligible.len());
    let mut placed = vec![false; n];
    fn topo_place(i: usize, graph: &Graph, keys: &[Option<StoreKey>], placed: &mut [bool], out: &mut Vec<usize>) {
        if placed[i] || keys[i].is_none() {
            return;
        }
        placed[i] = true;
        if let Some(deps) = graph.deps.get(i) {
            let mut sorted_deps: Vec<(&str, usize)> = deps.iter().map(|(n, d)| (n.as_str(), *d)).collect();
            sorted_deps.sort_unstable_by(|&(na, da), &(nb, db)| {
                na.cmp(nb)
                    .then_with(|| graph.libs[da].name.cmp(&graph.libs[db].name))
                    .then_with(|| keys[da].cmp(&keys[db]))
            });
            for (_, d) in sorted_deps {
                topo_place(d, graph, keys, placed, out);
            }
        }
        out.push(i);
    }
    for i in eligible {
        topo_place(i, graph, &keys, &mut placed, &mut prefix_order);
    }
    let prefix_len = prefix_order.len();
    if prefix_len == 0 {
        return ImmutablePrefix::default();
    }

    let mut new_order = Vec::with_capacity(n);
    new_order.extend_from_slice(&prefix_order);
    for i in 0..n {
        if !placed[i] {
            new_order.push(i);
        }
    }
    let mut old_to_new = vec![0usize; n];
    for (new_idx, &old_idx) in new_order.iter().enumerate() {
        old_to_new[old_idx] = new_idx;
    }

    let old = std::mem::take(graph);
    graph.libs.reserve(n);
    graph.deps.reserve(n);
    graph.paths.reserve(n);
    for &old_idx in &new_order {
        graph.libs.push(old.libs[old_idx].clone());
        let mut remapped_deps: Vec<(String, usize)> = old
            .deps
            .get(old_idx)
            .map(|ds| ds.iter().map(|(name, d)| (name.clone(), old_to_new[*d])).collect())
            .unwrap_or_default();
        remapped_deps.sort_unstable();
        graph.deps.push(remapped_deps);
        if let Some(p) = old.paths.get(old_idx) {
            graph.paths.push(p.clone());
        }
    }
    graph.user = old.user.into_iter().map(|(name, d)| (name, old_to_new[d])).collect();
    for (idx, _) in pm_crates.iter_mut() {
        if *idx < old_to_new.len() {
            *idx = old_to_new[*idx];
        }
    }

    let crate_keys: Vec<FrontStoreKey> =
        prefix_order.iter().map(|&old_idx| keys[old_idx].unwrap().as_front_key()).collect();
    ImmutablePrefix { len: prefix_len, crate_keys }
}

/// Computes the canonical `std + immutable registry` prefix `.ccw` [`FrontStoreKey`] for `opts.libs[0..P]`
/// using sanitized `OUT_DIR` content hashes so fresh `CARGO_TARGET_DIR`s hit the global store.
pub(crate) fn registry_prefix_world_key(
    opts: &concorde_front::Options,
    prefix_crate_keys: &[FrontStoreKey],
) -> FrontStoreKey {
    let sysroot_h128 = crate::inc::std_sysroot_source_hash(&opts.library);
    let mut sh = Blake3Hasher::new();
    sh.update(b"concorde-std-sysroot-v1");
    sh.update_len_bytes(crate::rustc::compiler_version_str().as_bytes());
    sh.update(&sysroot_h128.to_le_bytes());
    let std_sysroot_hash = sh.finalize();

    let p = prefix_crate_keys.len().min(opts.libs.len());
    let sanitized_envs: Vec<Vec<(String, String)>> =
        opts.libs[..p].iter().map(|lib| sanitize_prefix_env(&lib.env)).collect();
    let stamps: Vec<concorde_front::world_store::RegistryCrateStamp<'_>> = opts.libs[..p]
        .iter()
        .zip(prefix_crate_keys)
        .zip(&sanitized_envs)
        .map(|((lib, &store_key), env)| concorde_front::world_store::RegistryCrateStamp {
            name: lib.krate.name.as_str(),
            edition: lib.krate.edition,
            store_key,
            env: env.as_slice(),
            externs: lib.externs.as_slice(),
        })
        .collect();
    FrontStoreKey::for_registry_prefix(&concorde_front::world_store::RegistryPrefixKeyInputs {
        abi_ver: concorde_front::world_store::WORLD_STORE_ABI_VERSION,
        compiler_id: crate::inc::compiler_exe_id(),
        target: opts.target.triple,
        std_sysroot_hash,
        std_tier: opts.std_tier,
        bodies: opts.bodies,
        lazy_std_bodies: opts.lazy_std_bodies,
        test: opts.test,
        proc_macro: opts.proc_macro,
        lazy: opts.lazy,
        crates: &stamps,
    })
}

// ---------------------------------------------------------------------------
// Zero-Copy `.cctw` Checked Type-World Registry Prefix Integration (P1-1A Phase 3)
// ---------------------------------------------------------------------------

/// Context passed from `pipeline::stages` into `back::back` when a verified `.ccw` / `std` prefix snapshot
/// was mounted from the global store, enabling zero-copy `.cctw` type-world mounting and monotonic publish.
#[derive(Clone, Debug)]
pub(crate) struct TypeWorldCtx {
    pub front_key: FrontStoreKey,
    pub prefix_lib_count: usize,
    pub crates: Vec<concorde_check::inc_pack::CrateStamp>,
}

/// Computes the deterministic `.cctw` [`concorde_check::world_store::TypeWorldKey`] bound to `ctx.front_key`,
/// target triple, compiler executable identity, checking mode (`on_demand`), and semantic check flags.
pub(crate) fn compute_type_world_key(
    cfg: &Cfg,
    ctx: &TypeWorldCtx,
    on_demand: bool,
) -> concorde_check::world_store::TypeWorldKey {
    let mut extra = Vec::with_capacity(64);
    extra.extend_from_slice(b"concorde-tw-v1");
    extra.extend_from_slice(&STORE_ABI_VERSION.to_le_bytes());
    extra.extend_from_slice(&crate::inc::compiler_exe_id().to_le_bytes());
    extra.extend_from_slice(&ctx.front_key.0);
    extra.push(u8::from(on_demand));
    extra.push(u8::from(cfg.overflow_checks));
    extra.push(u8::from(cfg.debug_assertions));
    extra.push(u8::from(cfg.ub_checks));
    let panic = if cfg.panic_abort { "abort" } else { "unwind" };
    concorde_check::world_store::TypeWorldKey::compute(
        cfg.target.triple,
        0,
        panic,
        2021,
        &ctx.crates,
        &extra,
    )
}

/// Attempts a zero-copy `mmap` mount of the `.cctw` checked type-world prefix for `(cfg, ctx)`.
/// Auto-evicts corrupt `.cctw` files cleanly and returns `None` on miss or corruption.
pub(crate) fn try_mount_type_world(
    cfg: &Cfg,
    ctx: &TypeWorldCtx,
    on_demand: bool,
) -> Option<(std::sync::Arc<concorde_check::world_store::MmapCheckedWorld>, PathBuf)> {
    let store = Store::open_default()?;
    let key = compute_type_world_key(cfg, ctx, on_demand);
    let tw_path = key.store_path(store.root());
    if !tw_path.is_file() {
        return None;
    }
    let debug = cfg.timings || std::env::var_os("CONCORDE_STORE_DEBUG").is_some();
    match concorde_check::world_store::MmapCheckedWorld::open_trusted(&tw_path) {
        Ok(w) if w.is_prefix_entries_only() && w.target() == cfg.target.triple => {
            if debug {
                eprintln!(
                    "[type-world] HIT {} ({} entries, {} prefix libs)",
                    tw_path.display(),
                    w.n_entries(),
                    ctx.prefix_lib_count
                );
            }
            touch_mtime(&tw_path);
            Some((std::sync::Arc::new(w), tw_path))
        }
        Ok(_) => {
            if debug {
                eprintln!("[type-world] stale/incompatible {}, evicting", tw_path.display());
            }
            let _ = std::fs::remove_file(&tw_path);
            None
        }
        Err(e) => {
            if debug {
                eprintln!("[type-world] corrupt {} ({e}), evicting and rebuilding", tw_path.display());
            }
            let _ = std::fs::remove_file(&tw_path);
            None
        }
    }
}

/// Monotonically publishes newly checked prefix bodies (`def < max_prefix_def`) from `od` into `<store>/tw/`
/// under a non-blocking `FileLock` (0 B I/O on warm hits with 0 prefix misses).
pub(crate) fn publish_on_demand_type_world(
    cfg: &Cfg,
    ctx: &TypeWorldCtx,
    od: &concorde_check::on_demand::OnDemand,
    max_prefix_def: u32,
    src_n_real: u32,
    sworld: &concorde_ty::solve_cpu::World,
) {
    let Some(store) = Store::open_default() else {
        return;
    };
    let key = compute_type_world_key(cfg, ctx, true);
    let tw_path = key.store_path(store.root());
    // Lock-free fast exit when an already-mounted `.cctw` had zero new prefix checks.
    if tw_path.is_file() && od.checked_count.load(Ordering::Relaxed) == 0 {
        return;
    }
    let lock_path = tw_path.with_extension("lock");
    let Ok(Some(_guard)) = crate::inc::FileLock::try_acquire(&lock_path) else {
        return;
    };
    let t0 = std::time::Instant::now();
    let debug = cfg.timings || std::env::var_os("CONCORDE_STORE_DEBUG").is_some();
    match od.save_prefix_store(&tw_path, &key, cfg.target.triple, &ctx.crates, max_prefix_def, src_n_real, sworld) {
        Ok(0) => {}
        Ok(bytes) => {
            if non_world_max_entry_bytes().is_some_and(|cap| (bytes as u64) > cap) {
                let _ = std::fs::remove_file(&tw_path);
                if debug {
                    eprintln!(
                        "[type-world] skipped oversized {} ({:.1} MiB > cap)",
                        tw_path.display(),
                        bytes as f64 / (1024.0 * 1024.0),
                    );
                }
                return;
            }
            if debug {
                eprintln!(
                    "[type-world] SAVED {} ({:.1} KiB) in {:.1} ms",
                    tw_path.display(),
                    bytes as f64 / 1024.0,
                    t0.elapsed().as_secs_f64() * 1e3
                );
            }
            let active_ccw = store.front_world_store().image_path(&ctx.front_key);
            store.enforce_budget(&[&tw_path, &active_ccw]);
        }
        Err(e) => {
            if debug {
                eprintln!("[type-world] save skipped ({e})");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Pre-Lowered `.ccs` Immutable Registry Code Slice Store (`<store>/ccs/`, P1-1A Phase 2)
// ---------------------------------------------------------------------------

const CCS_META_MAGIC: &[u8; 6] = b"CCCS\x00\x01";

#[derive(Clone, Debug, PartialEq, Eq)]
struct CcsMeta {
    max_prefix_def: u32,
    src_n_real: u32,
    src_n_defs: u32,
    synth_opaques: Vec<(u32, u32)>,
}

fn encode_ccs_meta(meta: &CcsMeta) -> Vec<u8> {
    let mut buf = Vec::with_capacity(26 + meta.synth_opaques.len() * 8);
    buf.extend_from_slice(CCS_META_MAGIC);
    buf.extend_from_slice(&meta.max_prefix_def.to_le_bytes());
    buf.extend_from_slice(&meta.src_n_real.to_le_bytes());
    buf.extend_from_slice(&meta.src_n_defs.to_le_bytes());
    buf.extend_from_slice(&(meta.synth_opaques.len() as u32).to_le_bytes());
    for &(owner, node) in &meta.synth_opaques {
        buf.extend_from_slice(&owner.to_le_bytes());
        buf.extend_from_slice(&node.to_le_bytes());
    }
    let crc = crc32c(&buf);
    buf.extend_from_slice(&crc.to_le_bytes());
    buf
}

fn decode_ccs_meta(bytes: &[u8]) -> Option<CcsMeta> {
    if bytes.len() < 26 || &bytes[..6] != CCS_META_MAGIC {
        return None;
    }
    let body = &bytes[..bytes.len() - 4];
    let want_crc = u32::from_le_bytes(bytes[bytes.len() - 4..].try_into().ok()?);
    if crc32c(body) != want_crc {
        return None;
    }
    let max_prefix_def = u32::from_le_bytes(body[6..10].try_into().ok()?);
    let src_n_real = u32::from_le_bytes(body[10..14].try_into().ok()?);
    let src_n_defs = u32::from_le_bytes(body[14..18].try_into().ok()?);
    let n_synth = u32::from_le_bytes(body[18..22].try_into().ok()?) as usize;
    if src_n_real < max_prefix_def || src_n_defs < src_n_real || body.len() != 22 + n_synth.checked_mul(8)? {
        return None;
    }
    let mut synth_opaques = Vec::with_capacity(n_synth);
    for i in 0..n_synth {
        let off = 22 + i * 8;
        let owner = u32::from_le_bytes(body[off..off + 4].try_into().ok()?);
        let node = u32::from_le_bytes(body[off + 4..off + 8].try_into().ok()?);
        synth_opaques.push((owner, node));
    }
    Some(CcsMeta { max_prefix_def, src_n_real, src_n_defs, synth_opaques })
}

/// Computes the content-addressed BLAKE3-256 key for a pre-lowered `.ccs` immutable-prefix code slice,
/// binding `ctx.front_key`, compiler identity, target, and all lowering/codegen-affecting flags.
pub(crate) fn compute_ccs_key(cfg: &Cfg, ctx: &TypeWorldCtx) -> StoreKey {
    let mut h = Blake3Hasher::new();
    h.update(b"concorde-ccs-v1");
    h.update_u32(STORE_ABI_VERSION);
    h.update_u64(crate::inc::compiler_exe_id());
    h.update_len_bytes(crate::rustc::compiler_version_str().as_bytes());
    h.update(&ctx.front_key.0);
    h.update_len_bytes(cfg.target.triple.as_bytes());
    h.update_u8(cfg.opt_mode);
    h.update_u8(u8::from(cfg.panic_abort));
    h.update_u8(u8::from(cfg.overflow_checks));
    h.update_u8(u8::from(cfg.debug_assertions));
    h.update_u8(u8::from(cfg.ub_checks));
    h.update_u8(u8::from(cfg.static_pie));
    h.update_u8(u8::from(cfg.strip_syms));
    h.update_u8(u8::from(cfg.build_script));
    h.update_u8(cfg.output_kind as u8);
    let mut f_on = cfg.target_features_on.clone();
    f_on.sort_unstable();
    f_on.dedup();
    h.update_u64(f_on.len() as u64);
    for f in &f_on {
        h.update_len_bytes(f.as_bytes());
    }
    let mut f_off = cfg.target_features_off.clone();
    f_off.sort_unstable();
    f_off.dedup();
    h.update_u64(f_off.len() as u64);
    for f in &f_off {
        h.update_len_bytes(f.as_bytes());
    }
    StoreKey(h.finalize())
}

fn ccs_artifact_paths(store: &Store, key: StoreKey) -> (PathBuf, PathBuf) {
    let hex = key.to_hex();
    let dir = store.ccs_dir().join(&hex[..2]);
    (dir.join(format!("{hex}.ccs")), dir.join(format!("{hex}.ccs.meta")))
}

/// Fast lock-free check whether `<store>/ccs/` already holds a candidate code slice for `(cfg, ctx)`.
pub(crate) fn ccs_store_exists(cfg: &Cfg, ctx: &TypeWorldCtx) -> bool {
    let Some(store) = Store::open_default() else {
        return false;
    };
    let (ccs_path, meta_path) = ccs_artifact_paths(&store, compute_ccs_key(cfg, ctx));
    ccs_path.is_file() && meta_path.is_file()
}

/// Attempts to load a verified `<store>/ccs/` pre-lowered immutable-prefix code slice (`PriorPack` + `.ccs.meta`),
/// remapping its prefix types into `dst_tcx` (BEFORE `dst_tcx.freeze()`) with workspace defs `>= max_prefix_def`
/// strictly isolated via `UNSET`. Auto-evicts corrupt `.ccs`/`.ccs.meta` files cleanly and returns `None` on miss.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_load_ccs_store(
    cfg: &Cfg,
    ctx: &TypeWorldCtx,
    max_prefix_def: u32,
    dst_n_real: u32,
    dst_sworld: &concorde_ty::solve_cpu::World,
    dst_tcx: &mut concorde_ty::solve_cpu::Tcx,
    metal_ctx: &concorde_gpu::MetalContext,
    extra_caps: concorde_codegen::ir::Caps,
) -> Option<(concorde_lower::prior::OnPrior, concorde_codegen::ir::ModuleBuf, PathBuf)> {
    let store = Store::open_default()?;
    let key = compute_ccs_key(cfg, ctx);
    let (ccs_path, meta_path) = ccs_artifact_paths(&store, key);
    if !ccs_path.is_file() || !meta_path.is_file() {
        return None;
    }
    let debug = cfg.timings || std::env::var_os("CONCORDE_STORE_DEBUG").is_some();
    let t0 = std::time::Instant::now();
    let Ok(meta_bytes) = std::fs::read(&meta_path) else {
        return None;
    };
    let Some(meta) = decode_ccs_meta(&meta_bytes) else {
        if debug {
            eprintln!("[ccs-store] corrupt meta {}, evicting", meta_path.display());
        }
        let _ = std::fs::remove_file(&meta_path);
        let _ = std::fs::remove_file(&ccs_path);
        return None;
    };
    if meta.max_prefix_def != max_prefix_def {
        return None;
    }
    let loaded = concorde_lower::PriorPack::load_with_caps(&ccs_path, Some(metal_ctx), extra_caps);
    let (mut prior, mut base_mod) = match loaded {
        Ok(pair) => pair,
        Err(e) => {
            if debug {
                eprintln!("[ccs-store] corrupt {} ({e}), evicting and rebuilding", ccs_path.display());
            }
            let _ = std::fs::remove_file(&ccs_path);
            let _ = std::fs::remove_file(&meta_path);
            return None;
        }
    };
    // Double-enforce strict prefix isolation on statics/items even for legacy/re-loaded packs.
    prior.prune_to_prefix(max_prefix_def);
    base_mod.entry_func = 0;
    base_mod.exports.clear();
    base_mod.data_exports.clear();

    // Build `DefMap`: `0..max_prefix_def` map 1:1; `max_prefix_def..meta.src_n_real` (stale workspace defs) map to
    // `UNSET`; `meta.src_n_real..meta.src_n_defs` map prefix synthetic opaques (`owner < max_prefix_def`) by
    // `(owner, node)` into `dst_sworld.defs[dst_n_real..]`.
    let synth_len = meta.src_n_defs.saturating_sub(max_prefix_def) as usize;
    let mut synth = vec![concorde_ty::consts::UNSET; synth_len];
    if !meta.synth_opaques.is_empty() {
        let mut dst_by_key: concorde_cpu::FxMap<(u32, u32), u32> = concorde_cpu::FxMap::default();
        for (d, info) in dst_sworld.defs.iter().enumerate().skip(dst_n_real as usize) {
            if info.parent < max_prefix_def {
                dst_by_key.insert((info.parent, info.node), d as u32);
            }
        }
        let opaque_off = meta.src_n_real.saturating_sub(max_prefix_def) as usize;
        for (i, &(owner, node)) in meta.synth_opaques.iter().enumerate() {
            if owner < max_prefix_def
                && opaque_off + i < synth.len()
                && let Some(&mapped) = dst_by_key.get(&(owner, node))
            {
                synth[opaque_off + i] = mapped;
            }
        }
    }
    // Reserve `closure_base` in the unallocated gap `[0x1800_0000, 0x2000_0000)` (well above all real/closure defs
    // and strictly below `OVERFLOW_CLOSURE_BIT = 1 << 29` / `ON_DEMAND_CLOSURE_BIT = 1 << 30`) so workspace closures
    // and async coroutines in `dst` NEVER match stale workspace closures in `prior`, while prefix on-demand closures
    // (`ON_DEMAND_CLOSURE_BIT`, `owner < max_prefix_def`) still match 1:1 via `OnPrior::host_def`.
    const CCS_ISOLATED_CLOSURE_BASE: u32 = 0x1800_0000;
    let def_map = concorde_check::remap::DefMap {
        n_real: max_prefix_def,
        n_defs: meta.src_n_defs,
        synth,
        closure_base: CCS_ISOLATED_CLOSURE_BASE,
    };
    let tys = {
        let mut rm = concorde_check::remap::Remap::new(&prior.tcx, dst_tcx, &def_map);
        rm.all_types();
        rm.types().to_vec()
    };
    let n_funcs = prior.n_funcs;
    let on_prior = concorde_lower::prior::OnPrior::new(prior, tys, def_map);
    if debug {
        eprintln!(
            "[ccs-store] HIT {} ({n_funcs} funcs, {} prefix libs) in {:.1} ms",
            ccs_path.display(),
            ctx.prefix_lib_count,
            t0.elapsed().as_secs_f64() * 1e3
        );
    }
    touch_mtime(&ccs_path);
    touch_mtime(&meta_path);
    Some((on_prior, base_mod, ccs_path))
}

/// Atomically publishes a prefix-pruned `(Prior, ModuleBuf)` code slice into `<store>/ccs/` under a non-blocking
/// `FileLock`. Skips when the build uses workspace `#[global_allocator]` or `#[panic_handler]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn publish_ccs_store(
    cfg: &Cfg,
    ctx: &TypeWorldCtx,
    max_prefix_def: u32,
    src_n_real: u32,
    sworld: &concorde_ty::solve_cpu::World,
    prior: &concorde_lower::prior::Prior,
    base_mod: &concorde_codegen::ir::ModuleBuf,
) {
    let Some(store) = Store::open_default() else {
        return;
    };
    // Skip publishing when a workspace static (`d >= max_prefix_def`) carries `#[rustc_std_internal_symbol]` /
    // `#[no_mangle]` / `#[export_name]`, while allowing prefix data exports (workspace-dominated graphs like
    // `rustc-main` are already excluded by the 75% immutable prefix-ratio gate in `back.rs`).
    const WORKSPACE_EXPORT_STATIC_MASK: u32 = (1 << 8) | (1 << 20) | (1 << 21);
    let has_ws_data_export = !base_mod.data_exports.is_empty()
        && (max_prefix_def..src_n_real).any(|d| {
            sworld.kind(d) == concorde_resolve::consts::dk::STATIC
                && prior.attr_bits.get(d as usize).copied().unwrap_or(0) & WORKSPACE_EXPORT_STATIC_MASK != 0
        });
    if has_ws_data_export
        || prior.settings.panic_handler.is_some_and(|d| d >= max_prefix_def)
        || prior.settings.global_alloc.is_some_and(|d| d >= max_prefix_def)
    {
        return;
    }
    let key = compute_ccs_key(cfg, ctx);
    let (ccs_path, meta_path) = ccs_artifact_paths(&store, key);
    if ccs_path.is_file() && meta_path.is_file() {
        return;
    }
    let lock_path = meta_path.with_extension("lock");
    let Ok(Some(_guard)) = crate::inc::FileLock::try_acquire(&lock_path) else {
        return;
    };
    if ccs_path.is_file() && meta_path.is_file() {
        return;
    }
    let t0 = std::time::Instant::now();
    let debug = cfg.timings || std::env::var_os("CONCORDE_STORE_DEBUG").is_some();
    let synth_opaques: Vec<(u32, u32)> = sworld
        .defs
        .get(src_n_real as usize..)
        .map(|s| s.iter().map(|i| (i.parent, i.node)).collect())
        .unwrap_or_default();
    let meta = CcsMeta {
        max_prefix_def,
        src_n_real,
        src_n_defs: sworld.defs.len() as u32,
        synth_opaques,
    };
    if let Err(e) = concorde_lower::PriorPack::save(&ccs_path, prior, base_mod) {
        if debug {
            eprintln!("[ccs-store] save skipped ({e})");
        }
        return;
    }
    let ccs_len = std::fs::metadata(&ccs_path).map_or(0, |m| m.len());
    if non_world_max_entry_bytes().is_some_and(|cap| ccs_len > cap) {
        let _ = std::fs::remove_file(&ccs_path);
        if debug {
            eprintln!(
                "[ccs-store] skipped oversized {} ({:.1} MiB > cap)",
                ccs_path.display(),
                ccs_len as f64 / (1024.0 * 1024.0),
            );
        }
        return;
    }
    let meta_bytes = encode_ccs_meta(&meta);
    if let Err(e) = write_file_atomic(&meta_path, &meta_bytes) {
        let _ = std::fs::remove_file(&ccs_path);
        if debug {
            eprintln!("[ccs-store] meta save skipped ({e})");
        }
        return;
    }
    if debug {
        let sz = ccs_len as f64 / 1024.0;
        eprintln!(
            "[ccs-store] SAVED {} ({} funcs, {sz:.1} KiB) in {:.1} ms",
            ccs_path.display(),
            prior.n_funcs,
            t0.elapsed().as_secs_f64() * 1e3
        );
    }
    let active_ccw = store.front_world_store().image_path(&ctx.front_key);
    store.enforce_budget(&[&ccs_path, &meta_path, &active_ccw]);
}

// ---------------------------------------------------------------------------
// Global Immutable Registry `build_script_build` Executable Cache (`<store>/bs/`)
// ---------------------------------------------------------------------------

const BS_META_MAGIC: &[u8; 6] = b"CCBS\x00\x01";

/// Result of probing `<store>/bs/` before Metal GPU boot for an immutable Cargo registry `build_script_build`.
pub(crate) enum BuildScriptLookup {
    NotEligible,
    Hit(Vec<PathBuf>),
    Miss(StoreKey),
}

fn clonefile_or_copy_exec(src: &Path, dst: &Path) -> Result<(), String> {
    if let Some(parent) = dst.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let fname = dst.file_name().and_then(|n| n.to_str()).unwrap_or("bin");
    let tmp = dst.with_file_name(format!(".{fname}.bs.{}.{seq}", std::process::id()));
    #[cfg(target_os = "macos")]
    let cloned = {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
        match (CString::new(src.as_os_str().as_bytes()), CString::new(tmp.as_os_str().as_bytes())) {
            (Ok(c_src), Ok(c_tmp)) => unsafe {
                if libc::clonefile(c_src.as_ptr(), c_tmp.as_ptr(), 0) == 0 {
                    // Refresh `mtime` to now (preserving APFS CoW blocks) so Cargo's fingerprint
                    // check never treats a restored `<store>/bs/` executable as stale on no-op rebuilds.
                    let _ = libc::utimes(c_tmp.as_ptr(), std::ptr::null());
                    true
                } else {
                    false
                }
            },
            _ => false,
        }
    };
    #[cfg(not(target_os = "macos"))]
    let cloned = false;
    if !cloned {
        let _ = std::fs::remove_file(&tmp);
        std::fs::copy(src, &tmp).map_err(|e| format!("copy {} -> {}: {e}", src.display(), tmp.display()))?;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o755));
    }
    if let Err(e) = std::fs::rename(&tmp, dst) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("rename {} -> {}: {e}", tmp.display(), dst.display()));
    }
    Ok(())
}

fn bs_artifact_paths(store: &Store, key: StoreKey) -> (PathBuf, PathBuf) {
    let hex = key.to_hex();
    let dir = store.bs_dir().join(&hex[..2]);
    (dir.join(format!("{hex}.bin")), dir.join(format!("{hex}.meta")))
}

fn encode_bs_meta(bin_len: u64, bin_crc: u32, files: &[(PathBuf, [u8; 32])]) -> Vec<u8> {
    let mut buf = Vec::with_capacity(24 + files.len() * 80);
    buf.extend_from_slice(BS_META_MAGIC);
    buf.extend_from_slice(&bin_len.to_le_bytes());
    buf.extend_from_slice(&bin_crc.to_le_bytes());
    buf.extend_from_slice(&(files.len() as u32).to_le_bytes());
    for (p, digest) in files {
        let pb = p.as_os_str().as_encoded_bytes();
        buf.extend_from_slice(&(pb.len() as u32).to_le_bytes());
        buf.extend_from_slice(pb);
        buf.extend_from_slice(digest);
    }
    let meta_crc = crc32c(&buf);
    buf.extend_from_slice(&meta_crc.to_le_bytes());
    buf
}

fn decode_bs_meta(bytes: &[u8]) -> Option<(u64, u32, Vec<(PathBuf, [u8; 32])>)> {
    if bytes.len() < 26 || &bytes[..6] != BS_META_MAGIC {
        return None;
    }
    let body = &bytes[..bytes.len() - 4];
    let want_crc = u32::from_le_bytes(bytes[bytes.len() - 4..].try_into().ok()?);
    if crc32c(body) != want_crc {
        return None;
    }
    let bin_len = u64::from_le_bytes(body[6..14].try_into().ok()?);
    let bin_crc = u32::from_le_bytes(body[14..18].try_into().ok()?);
    let n_files = u32::from_le_bytes(body[18..22].try_into().ok()?) as usize;
    let mut off = 22usize;
    let mut files = Vec::with_capacity(n_files.min(4096));
    for _ in 0..n_files {
        let plen = u32::from_le_bytes(body.get(off..off + 4)?.try_into().ok()?) as usize;
        off += 4;
        let pb = body.get(off..off + plen)?;
        off += plen;
        let digest: [u8; 32] = body.get(off..off + 32)?.try_into().ok()?;
        off += 32;
        // SAFETY: `pb` was encoded directly from `OsStr::as_encoded_bytes()` in `encode_bs_meta`.
        let p = PathBuf::from(unsafe { std::ffi::OsStr::from_encoded_bytes_unchecked(pb) });
        files.push((p, digest));
    }
    (off == body.len()).then_some((bin_len, bin_crc, files))
}

/// Computes topological content-addressed [`StoreKey`]s for every pure-Rust build-dependency in `graph.libs`
/// (supporting both immutable registry and local workspace libs + proc-macros, while rejecting native links).
fn compute_build_dep_keys(cfg: &Cfg, graph: &Graph) -> Option<Vec<StoreKey>> {
    let n = graph.libs.len();
    for m in &graph.libs {
        if crate::inc::is_sysroot_crate_name(&m.name) || !m.link.is_empty() || !m.frameworks.is_empty() {
            return None;
        }
    }
    let tree_hashes: Vec<Option<[u8; 32]>> = if n >= 4 {
        let slots: Vec<std::sync::Mutex<Option<[u8; 32]>>> = (0..n).map(|_| std::sync::Mutex::new(None)).collect();
        concorde_cpu::shared_pool().for_each_claimed(n, 1, |i| {
            if let Ok((h, _)) = hash_crate_tree_inner(&graph.libs[i].root, false) {
                *slots[i].lock().unwrap_or_else(|e| e.into_inner()) = Some(h);
            }
        });
        slots.into_iter().map(|s| s.into_inner().unwrap_or_else(|e| e.into_inner())).collect()
    } else {
        graph.libs.iter().map(|m| hash_crate_tree(&m.root).ok().map(|(h, _)| h)).collect()
    };
    let compiler_id = crate::inc::compiler_exe_id();
    let mut keys: Vec<Option<StoreKey>> = vec![None; n];
    let mut state: Vec<u8> = vec![0; n];

    fn visit(
        idx: usize,
        cfg: &Cfg,
        graph: &Graph,
        tree_hashes: &[Option<[u8; 32]>],
        compiler_id: u64,
        keys: &mut [Option<StoreKey>],
        state: &mut [u8],
    ) -> Option<StoreKey> {
        if state[idx] == 2 {
            return keys[idx];
        }
        if state[idx] == 1 {
            return None;
        }
        state[idx] = 1;
        let m = &graph.libs[idx];
        let th = tree_hashes[idx]?;
        let mut dep_keys = Vec::with_capacity(graph.deps.get(idx).map_or(0, Vec::len));
        if let Some(deps) = graph.deps.get(idx) {
            for (ext_name, dep_idx) in deps {
                let dk = visit(*dep_idx, cfg, graph, tree_hashes, compiler_id, keys, state)?;
                dep_keys.push((ext_name.clone(), dk));
            }
        }
        let k = StoreKeyInput {
            abi_version: STORE_ABI_VERSION,
            compiler_id,
            target_triple: cfg.target.triple.to_string(),
            opt_mode: cfg.opt_mode,
            panic_abort: cfg.panic_abort,
            crate_name: m.name.clone(),
            edition: m.edition,
            source_tree_hash: th,
            cfgs: m.cfgs.clone(),
            dep_keys,
        }
        .compute();
        keys[idx] = Some(k);
        state[idx] = 2;
        Some(k)
    }

    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(visit(i, cfg, graph, &tree_hashes, compiler_id, &mut keys, &mut state)?);
    }
    Some(out)
}

fn build_script_store_key(cfg: &Cfg) -> Option<StoreKey> {
    if Store::is_disabled()
        || !crate::inc::is_cargo_build_script_cfg(cfg)
        || cfg.output_kind != crate::pipeline::OutputKind::Bin
        || cfg.check_only
        || cfg.in_memory
        || cfg.dump_ir
        || cfg.pm_host
        || cfg.keep_going
        || cfg.test.is_some()
        || cfg.pgo_profile.is_some()
        || cfg.out.is_empty()
        || !cfg.libs.is_empty()
        || !cfg.frameworks.is_empty()
    {
        return None;
    }
    let abs = std::fs::canonicalize(&cfg.file).ok()?;
    let src_bytes = std::fs::read(&abs).ok()?;
    let (lib_dir, _) = crate::sysroot::library_paths(cfg.sysroot.as_deref()).ok()?;
    let sysroot_h = crate::inc::std_sysroot_source_hash(Path::new(&lib_dir));

    let mut h = Blake3Hasher::new();
    h.update(b"concorde-bs-store-v1");
    h.update_u32(STORE_ABI_VERSION);
    h.update_u64(crate::inc::compiler_exe_id());
    h.update_len_bytes(crate::rustc::compiler_version_str().as_bytes());
    h.update(&sysroot_h.to_le_bytes());
    h.update_len_bytes(cfg.target.triple.as_bytes());
    h.update_u16(cfg.edition);
    h.update_u8(cfg.opt_mode);
    h.update_u8(u8::from(cfg.panic_abort));
    h.update_u8(u8::from(cfg.overflow_checks));
    h.update_u8(u8::from(cfg.debug_assertions));
    h.update_u8(u8::from(cfg.ub_checks));
    h.update_u8(u8::from(cfg.strip_syms));
    h.update_u8(u8::from(cfg.static_pie));
    h.update_u8(u8::from(cfg.force_unstable_if_unmarked));
    let cname = cfg.crate_name.as_deref().unwrap_or("build_script_build");
    h.update_len_bytes(cname.as_bytes());
    h.update(&blake3_256(&src_bytes));

    let mut cfgs = cfg.user_cfgs();
    cfgs.sort_unstable();
    cfgs.dedup();
    h.update_u64(cfgs.len() as u64);
    for c in &cfgs {
        h.update_len_bytes(c.as_bytes());
    }
    let mut f_on = cfg.target_features_on.clone();
    f_on.sort_unstable();
    f_on.dedup();
    h.update_u64(f_on.len() as u64);
    for f in &f_on {
        h.update_len_bytes(f.as_bytes());
    }
    let mut f_off = cfg.target_features_off.clone();
    f_off.sort_unstable();
    f_off.dedup();
    h.update_u64(f_off.len() as u64);
    for f in &f_off {
        h.update_len_bytes(f.as_bytes());
    }

    // Bind compile-time Cargo metadata env vars (`env!("CARGO_PKG_*")`, `CARGO_FEATURE_*`, `CARGO_MANIFEST_DIR`,
    // `CARGO_CFG_*`, `CARGO_CRATE_NAME`) while excluding `CARGO_TARGET_*` paths so fresh target dirs hit cleanly.
    let mut env_pairs: Vec<(String, String)> = std::env::vars()
        .filter(|(k, _)| {
            k.starts_with("CARGO_PKG_")
                || k.starts_with("CARGO_FEATURE_")
                || k.starts_with("CARGO_CFG_")
                || k == "CARGO_MANIFEST_DIR"
                || k == "CARGO_CRATE_NAME"
        })
        .collect();
    env_pairs.sort_unstable();
    h.update_u64(env_pairs.len() as u64);
    for (k, v) in &env_pairs {
        h.update_len_bytes(k.as_bytes());
        h.update_len_bytes(v.as_bytes());
    }

    if !cfg.externs.is_empty() {
        let user_src = std::str::from_utf8(&src_bytes).ok();
        let graph = crate::libs::graph(&abs, user_src, cfg).ok()?;
        let dep_keys = compute_build_dep_keys(cfg, &graph)?;
        let mut ext_entries: Vec<(String, String, StoreKey, Vec<(String, String)>)> =
            Vec::with_capacity(graph.libs.len());
        for (i, m) in graph.libs.iter().enumerate() {
            ext_entries.push((m.name.clone(), m.crate_type.clone(), dep_keys[i], sanitize_prefix_env(&m.env)));
        }
        ext_entries.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.2.cmp(&b.2)));
        h.update_u64(ext_entries.len() as u64);
        for (name, ctype, dk, env) in &ext_entries {
            h.update_len_bytes(name.as_bytes());
            h.update_len_bytes(ctype.as_bytes());
            h.update(&dk.0);
            h.update_u64(env.len() as u64);
            for (k, v) in env {
                h.update_len_bytes(k.as_bytes());
                h.update_len_bytes(v.as_bytes());
            }
        }
        let mut user_deps: Vec<(String, StoreKey)> = Vec::with_capacity(graph.user.len());
        for (alias, idx) in &graph.user {
            user_deps.push((alias.clone(), dep_keys[*idx]));
        }
        user_deps.sort_unstable();
        h.update_u64(user_deps.len() as u64);
        for (alias, dk) in &user_deps {
            h.update_len_bytes(alias.as_bytes());
            h.update(&dk.0);
        }
    } else {
        h.update_u64(0);
    }

    Some(StoreKey(h.finalize()))
}

/// Probes `<store>/bs/` for an immutable registry `build_script_build` executable BEFORE Metal GPU boot.
/// Verifies `.meta` CRC32C, every source file's BLAKE3-256 digest, and `.bin` hardware CRC32C; on hit,
/// restores the executable via APFS `clonefile` into `cfg.out` in `< 2 ms`. Auto-evicts corrupt entries cleanly.
pub(crate) fn lookup_build_script_store(cfg: &Cfg) -> BuildScriptLookup {
    let Some(store) = Store::open_default() else {
        return BuildScriptLookup::NotEligible;
    };
    let Some(key) = build_script_store_key(cfg) else {
        return BuildScriptLookup::NotEligible;
    };
    lookup_build_script_store_in(&store, key, Path::new(&cfg.out), cfg.timings)
}

pub(crate) fn lookup_build_script_store_in(
    store: &Store,
    key: StoreKey,
    out_path: &Path,
    timings: bool,
) -> BuildScriptLookup {
    let (bin_path, meta_path) = bs_artifact_paths(store, key);
    let debug = timings || std::env::var_os("CONCORDE_STORE_DEBUG").is_some();
    let Ok(meta_bytes) = std::fs::read(&meta_path) else {
        return BuildScriptLookup::Miss(key);
    };
    let Some((bin_len, bin_crc, files)) = decode_bs_meta(&meta_bytes) else {
        if debug {
            eprintln!("[bs-store] corrupt meta {}, evicting", meta_path.display());
        }
        let _ = std::fs::remove_file(&meta_path);
        let _ = std::fs::remove_file(&bin_path);
        return BuildScriptLookup::Miss(key);
    };
    for (p, expected_hash) in &files {
        let Ok(src) = std::fs::read(p) else {
            return BuildScriptLookup::Miss(key);
        };
        if blake3_256(&src) != *expected_hash {
            return BuildScriptLookup::Miss(key);
        }
    }
    let Ok(bin_bytes) = std::fs::read(&bin_path) else {
        let _ = std::fs::remove_file(&meta_path);
        return BuildScriptLookup::Miss(key);
    };
    if bin_bytes.len() as u64 != bin_len || crc32c(&bin_bytes) != bin_crc {
        if debug {
            eprintln!("[bs-store] corrupt binary {}, evicting", bin_path.display());
        }
        let _ = std::fs::remove_file(&bin_path);
        let _ = std::fs::remove_file(&meta_path);
        return BuildScriptLookup::Miss(key);
    }
    if let Err(e) = clonefile_or_copy_exec(&bin_path, out_path) {
        if debug {
            eprintln!("[bs-store] clone failed ({e}); rebuilding");
        }
        return BuildScriptLookup::Miss(key);
    }
    touch_mtime(&bin_path);
    touch_mtime(&meta_path);
    if debug {
        eprintln!("[bs-store] HIT {} -> {}", bin_path.display(), out_path.display());
    }
    BuildScriptLookup::Hit(files.into_iter().map(|(p, _)| p).collect())
}

/// Atomically publishes a compiled immutable registry `build_script_build` executable and its verified source-hash
/// metadata into `<store>/bs/` under a non-blocking `FileLock`.
pub(crate) fn publish_build_script_store(key: StoreKey, bin_src: &Path, user_files: &[PathBuf]) {
    let Some(store) = Store::open_default() else {
        return;
    };
    publish_build_script_store_in(&store, key, bin_src, user_files);
}

pub(crate) fn publish_build_script_store_in(store: &Store, key: StoreKey, bin_src: &Path, user_files: &[PathBuf]) {
    let (bin_dst, meta_dst) = bs_artifact_paths(store, key);
    if meta_dst.is_file() && bin_dst.is_file() {
        return;
    }
    let lock_path = meta_dst.with_extension("lock");
    let Ok(Some(_guard)) = crate::inc::FileLock::try_acquire(&lock_path) else {
        return;
    };
    if meta_dst.is_file() && bin_dst.is_file() {
        return;
    }
    let Ok(bin_bytes) = std::fs::read(bin_src) else {
        return;
    };
    let bin_len = bin_bytes.len() as u64;
    if non_world_max_entry_bytes().is_some_and(|cap| bin_len > cap) {
        return;
    }
    let bin_crc = crc32c(&bin_bytes);
    let mut hashed_files = Vec::with_capacity(user_files.len());
    for p in user_files {
        let Ok(src) = std::fs::read(p) else {
            return;
        };
        hashed_files.push((p.clone(), blake3_256(&src)));
    }
    if clonefile_or_copy_exec(bin_src, &bin_dst).is_err() {
        return;
    }
    let meta = encode_bs_meta(bin_len, bin_crc, &hashed_files);
    if write_file_atomic(&meta_dst, &meta).is_err() {
        let _ = std::fs::remove_file(&bin_dst);
        return;
    }
    store.enforce_budget(&[&bin_dst, &meta_dst]);
}

/// Optional diagnostic hook logging immutable crate store keys when `CONCORDE_STORE_DEBUG=1` is set (0 ns when unset).
pub(crate) fn debug_log_crate_keys(cfg: &Cfg, graph: &Graph) {
    if std::env::var_os("CONCORDE_STORE_DEBUG").is_none() || graph.libs.is_empty() {
        return;
    }
    let keys = compute_crate_keys(cfg, graph);
    let immutable = keys.iter().filter(|k| k.is_some()).count();
    eprintln!("[store] crate graph: {immutable}/{} immutable store-keyed crates", graph.libs.len());
}

/// Formats the human-readable `concorde store status` breakdown (per-subdir counts/MiB + active LRU budget).
pub(crate) fn format_store_status(
    st: &StoreStats,
    disabled: bool,
    max_bytes: Option<u64>,
    entry_cap_bytes: Option<u64>,
) -> String {
    const MIB: f64 = 1024.0 * 1024.0;
    let dis = if disabled { " (disabled via CONCORDE_NO_STORE)" } else { "" };
    let cap_str = match max_bytes {
        Some(b) => format!("{:.0} MiB (CONCORDE_STORE_MAX_MB)", b as f64 / MIB),
        None => "unlimited (CONCORDE_STORE_MAX_MB=0)".to_string(),
    };
    let entry_str = match entry_cap_bytes {
        Some(b) => format!("{:.0} MiB (CONCORDE_STORE_MAX_ENTRY_MB)", b as f64 / MIB),
        None => "unlimited".to_string(),
    };
    format!(
        "concorde store: {}{dis}\n\
         \x20 world (.ccw):   {:>5} ({:.2} MiB)\n\
         \x20 type (.cctw):   {:>5} ({:.2} MiB)\n\
         \x20 code (.ccs):    {:>5} ({:.2} MiB)\n\
         \x20 std packs:      {:>5} ({:.2} MiB)\n\
         \x20 pm hosts:       {:>5} ({:.2} MiB)\n\
         \x20 build scripts:  {:>5} ({:.2} MiB)\n\
         \x20 total:          {:.2} MiB ({} bytes)\n\
         \x20 budget cap:     {cap_str}\n\
         \x20 entry cap:      {entry_str}",
        st.root.display(),
        st.world_count,
        st.world_bytes as f64 / MIB,
        st.type_world_count,
        st.type_world_bytes as f64 / MIB,
        st.ccs_count,
        st.ccs_bytes as f64 / MIB,
        st.std_pack_count,
        st.std_pack_bytes as f64 / MIB,
        st.pm_host_count,
        st.pm_host_bytes as f64 / MIB,
        st.bs_count,
        st.bs_bytes as f64 / MIB,
        st.total_bytes as f64 / MIB,
        st.total_bytes,
    )
}

/// CLI handler for `concorde store [status | clean [--max-mb <MB>] | clear | hash <crate-root>]`.
pub fn run_store_cli(args: &[String]) -> Result<(), String> {
    let store = Store::at(Store::default_root());
    let out = run_store_cli_in(&store, args)?;
    println!("{out}");
    Ok(())
}

pub(crate) fn run_store_cli_in(store: &Store, args: &[String]) -> Result<String, String> {
    let sub = args.first().map(String::as_str).unwrap_or("status");
    match sub {
        "status" => {
            let st = store.stats();
            Ok(format_store_status(&st, Store::is_disabled(), store_max_bytes(), non_world_max_entry_bytes()))
        }
        "clean" => {
            if let Some(flag) = args.get(1) {
                let mb_str = if let Some(v) = flag.strip_prefix("--max-mb=") {
                    v
                } else if flag == "--max-mb" {
                    args.get(2)
                        .map(String::as_str)
                        .ok_or_else(|| "usage: concorde store clean [--max-mb <MB>]".to_string())?
                } else {
                    return Err(format!("unknown `concorde store clean` flag `{flag}` (expected `--max-mb <MB>`)"));
                };
                let mb: u64 = mb_str
                    .parse()
                    .map_err(|_| format!("invalid `--max-mb` value `{mb_str}` (expected non-negative integer)"))?;
                let (evicted, freed) = store.enforce_budget_bytes(mb.saturating_mul(1 << 20), &[]);
                let after = store.stats().total_bytes;
                return Ok(format!(
                    "pruned concorde store at {}: evicted {evicted} unit(s), reclaimed {:.2} MiB \
                     ({:.2} MiB remaining, cap {mb} MiB)",
                    store.root().display(),
                    (freed as f64) / (1024.0 * 1024.0),
                    (after as f64) / (1024.0 * 1024.0),
                ));
            }
            let freed = store.clear()?;
            Ok(format!(
                "cleaned concorde store at {} (reclaimed {:.2} MiB)",
                store.root().display(),
                (freed as f64) / (1024.0 * 1024.0)
            ))
        }
        "clear" => {
            let freed = store.clear()?;
            Ok(format!(
                "cleared concorde store at {} (reclaimed {:.2} MiB)",
                store.root().display(),
                (freed as f64) / (1024.0 * 1024.0)
            ))
        }
        "hash" => {
            let target_path = args
                .get(1)
                .ok_or_else(|| "usage: concorde store hash <crate-root-or-dir>".to_string())?;
            let p = Path::new(target_path);
            let (tree_hash, n_files) = hash_crate_tree(p)?;
            let immutable = is_immutable_crate(p);
            let name = p.file_stem().and_then(|s| s.to_str()).unwrap_or("crate").to_string();
            let key = StoreKeyInput {
                abi_version: STORE_ABI_VERSION,
                compiler_id: crate::inc::compiler_exe_id(),
                target_triple: concorde_load::TargetSpec::HOST.triple.to_string(),
                opt_mode: 0,
                panic_abort: false,
                crate_name: name,
                edition: 2021,
                source_tree_hash: tree_hash,
                cfgs: Vec::new(),
                dep_keys: Vec::new(),
            }
            .compute();
            Ok(format!(
                "path: {}\n  files:     {n_files}\n  immutable: {immutable}\n  tree_hash: {}\n  store_key: {}",
                p.display(),
                hex_encode(&tree_hash),
                key.to_hex()
            ))
        }
        other => Err(format!(
            "unknown `concorde store` subcommand `{other}` (expected `status`, `clean`, `clear`, or `hash`)"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::libs::Manifest;

    fn test_seq_input(len: usize) -> Vec<u8> {
        (0..len).map(|i| (i % 251) as u8).collect()
    }

    #[test]
    fn blake3_official_test_vectors() {
        // Official BLAKE3 reference test vectors (BLAKE3-team/BLAKE3 test_vectors.json)
        assert_eq!(
            hex_encode(&blake3_256(b"")),
            "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
        );
        assert_eq!(
            hex_encode(&blake3_256(b"abc")),
            "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85"
        );
        assert_eq!(
            hex_encode(&blake3_256(&test_seq_input(64))),
            "4eed7141ea4a5cd4b788606bd23f46e212af9cacebacdc7d1f4c6dc7f2511b98"
        );
        assert_eq!(
            hex_encode(&blake3_256(&test_seq_input(1024))),
            "42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7"
        );
        assert_eq!(
            hex_encode(&blake3_256(&test_seq_input(1025))),
            "d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444"
        );
        assert_eq!(
            hex_encode(&blake3_256(&test_seq_input(4096))),
            "015094013f57a5277b59d8475c0501042c0b642e531b0a1c8f58d2163229e969"
        );
        let data = test_seq_input(4096);
        let mut h = Blake3Hasher::new();
        for chunk in data.chunks(137) {
            h.update(chunk);
        }
        assert_eq!(h.finalize(), blake3_256(&data));
    }

    #[test]
    fn store_key_sensitivity_and_order_independence() {
        let k1 = StoreKeyInput {
            abi_version: STORE_ABI_VERSION,
            compiler_id: 42,
            target_triple: "aarch64-apple-darwin".into(),
            opt_mode: 3,
            panic_abort: false,
            crate_name: "serde".into(),
            edition: 2021,
            source_tree_hash: blake3_256(b"tree-v1"),
            cfgs: vec!["feature=derive".into(), "feature=std".into()],
            dep_keys: vec![
                ("b".into(), StoreKey(blake3_256(b"dep-b"))),
                ("a".into(), StoreKey(blake3_256(b"dep-a"))),
            ],
        };
        let mut k_reordered = k1.clone();
        k_reordered.cfgs.reverse();
        k_reordered.dep_keys.reverse();
        assert_eq!(k1.compute(), k_reordered.compute());

        let mut k_diff_opt = k1.clone();
        k_diff_opt.opt_mode = 2;
        assert_ne!(k1.compute(), k_diff_opt.compute());

        let mut k_diff_target = k1.clone();
        k_diff_target.target_triple = "x86_64-unknown-linux-gnu".into();
        assert_ne!(k1.compute(), k_diff_target.compute());

        let mut k_diff_cfg = k1.clone();
        k_diff_cfg.cfgs.push("feature=alloc".into());
        assert_ne!(k1.compute(), k_diff_cfg.compute());

        assert_eq!(k1.compute().to_hex().len(), 64);
    }

    #[test]
    fn front_world_store_ccw_roundtrip_stats_and_clear() {
        let dir = std::env::temp_dir().join(format!("concorde-store-ccw-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let store = Store::at(dir.clone());
        let ws = store.front_world_store();
        let key = StoreKey(blake3_256(b"world-serde-1.0")).as_front_key();
        let mut builder = concorde_front::world_store::CratePrefixBuilder::new(key);
        builder.add_symbol("serde::Serialize", 1);
        builder.add_def("serde", "Serialize", 0, 1);
        let ccw_bytes = builder.build();

        let path = ws.put_atomic(&key, &ccw_bytes).expect("put_atomic ccw");
        assert!(path.is_file());
        let img = ws.get_mmap(&key).expect("get_mmap").expect("hit");
        assert_eq!(img.store_key(), key);
        assert_eq!(img.image().unwrap().lookup_symbol("serde::Serialize"), Some(1));

        let st = store.stats();
        assert_eq!(st.world_count, 1);
        assert!(st.total_bytes >= ccw_bytes.len() as u64);

        // Corrupt the `.ccw` file -> `get_mmap` integrity verification must reject cleanly.
        let mut raw = std::fs::read(&path).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0xFF;
        std::fs::write(&path, &raw).unwrap();
        assert!(ws.get_mmap(&key).is_err());

        let freed = store.clear().expect("clear");
        assert_eq!(freed, st.total_bytes);
        assert_eq!(store.stats().world_count, 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn immutable_classification_and_topological_crate_keys() {
        let base = std::env::temp_dir().join(format!("concorde-store-topo-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let reg_a = base.join("registry/src/index/dep_a-1.0.0/src/lib.rs");
        let reg_b = base.join("registry/src/index/dep_b-1.0.0/src/lib.rs");
        let local_c = base.join("workspace/local_c/src/lib.rs");
        let reg_d = base.join("registry/src/index/dep_d-1.0.0/src/lib.rs");
        for (p, src) in [
            (&reg_a, "pub fn a() -> u32 { 1 }\n"),
            (&reg_b, "pub fn b() -> u32 { dep_a::a() + 1 }\n"),
            (&local_c, "pub fn c() -> u32 { 3 }\n"),
            (&reg_d, "pub fn d() -> u32 { local_c::c() }\n"),
        ] {
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, src).unwrap();
        }
        assert!(is_immutable_crate(&reg_a));
        assert!(!is_immutable_crate(&local_c));

        let mk = |name: &str, root: &Path| Manifest {
            name: name.into(),
            crate_type: "lib".into(),
            edition: 2021,
            root: root.to_path_buf(),
            ..Default::default()
        };
        let graph = Graph {
            libs: vec![
                mk("dep_a", &reg_a),
                mk("dep_b", &reg_b),
                mk("local_c", &local_c),
                mk("dep_d", &reg_d),
            ],
            deps: vec![
                vec![],
                vec![("dep_a".into(), 0)],
                vec![],
                vec![("local_c".into(), 2)],
            ],
            user: vec![],
            paths: vec![],
        };
        let cfg = Cfg::default();
        let keys = compute_crate_keys(&cfg, &graph);
        assert!(keys[0].is_some(), "immutable leaf dep_a should have StoreKey");
        assert!(keys[1].is_some(), "immutable dep_b depending on dep_a should have StoreKey");
        assert!(keys[2].is_none(), "mutable workspace crate local_c must yield None");
        assert!(keys[3].is_none(), "registry crate depending on mutable local_c must yield None");

        std::fs::write(&reg_a, "pub fn a() -> u32 { 2 }\n").unwrap();
        let keys2 = compute_crate_keys(&cfg, &graph);
        assert_ne!(keys[0], keys2[0]);
        assert_ne!(keys[1], keys2[1]);
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn partition_immutable_prefix_reorders_topologically_and_remaps_pm_stubs() {
        let base = std::env::temp_dir().join(format!("concorde-store-part-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let local_a = base.join("workspace/local_a/src/lib.rs");
        let reg_leaf = base.join("registry/src/index/leaf-1.0.0/src/lib.rs");
        let reg_mid = base.join("registry/src/index/mid-1.0.0/src/lib.rs");
        let stub_rs = base.join("pm_tmp/stub_0.rs");
        let pm_manifest = base.join("tgt/libserde_derive-123.dylib");
        for (p, src) in [
            (&local_a, "pub fn l() -> u32 { 1 }\n"),
            (&reg_leaf, "pub fn f() -> u32 { 2 }\n"),
            (&reg_mid, "pub fn m() -> u32 { leaf::f() }\n"),
            (&stub_rs, "pub macro Serialize() {}\n"),
            (&pm_manifest, "manifest"),
        ] {
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, src).unwrap();
        }
        let mk = |name: &str, ct: &str, root: &Path| Manifest {
            name: name.into(),
            crate_type: ct.into(),
            edition: 2021,
            root: root.to_path_buf(),
            ..Default::default()
        };
        // Intentionally interleave local crate at 0, dependent reg_mid at 1 BEFORE its deps at 2 & 3!
        let mut graph = Graph {
            libs: vec![
                mk("local_a", "lib", &local_a),
                mk("mid", "lib", &reg_mid),
                mk("serde_derive", "proc-macro", &stub_rs),
                mk("leaf", "lib", &reg_leaf),
            ],
            deps: vec![
                vec![("mid".into(), 1)],
                vec![("leaf".into(), 3), ("serde_derive".into(), 2)],
                vec![],
                vec![],
            ],
            user: vec![("local_a".into(), 0), ("mid".into(), 1)],
            paths: vec![
                base.join("tgt/local_a.rmeta"),
                base.join("tgt/mid.rmeta"),
                pm_manifest.clone(),
                base.join("tgt/leaf.rmeta"),
            ],
        };
        let mut orig_pm = OrigPmKeys::default();
        orig_pm.keys.insert(pm_manifest, StoreKey(blake3_256(b"orig-serde-derive-1.0")));
        let mut pm_crates = vec![(2usize, vec![])];
        let cfg = Cfg::default();
        let pref = partition_immutable_prefix(&cfg, &mut graph, &orig_pm, &mut pm_crates);
        assert_eq!(pref.len, 3, "leaf + serde_derive stub + mid must form immutable prefix");
        assert_eq!(pref.crate_keys.len(), 3);
        assert_eq!(graph.libs[3].name, "local_a", "mutable workspace crate must move after prefix");
        // Verify strict topological order inside prefix `0..3`: every dep idx < crate idx.
        for i in 0..pref.len {
            for &(_, d) in &graph.deps[i] {
                assert!(d < i, "prefix crate {i} ({}) depends on {d} >= {i}", graph.libs[i].name);
            }
        }
        // Verify `pm_crates` remapped to the new index of `serde_derive`.
        assert_eq!(graph.libs[pm_crates[0].0].name, "serde_derive");
        // Verify `graph.user` remapped cleanly.
        assert_eq!(graph.libs[graph.user[0].1].name, "local_a");
        assert_eq!(graph.libs[graph.user[1].1].name, "mid");
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn sanitize_prefix_env_is_target_dir_independent_and_content_sensitive() {
        let base = std::env::temp_dir().join(format!("concorde-store-env-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let od1 = base.join("ctgt2/debug/build/serde-aaa/out");
        let od2 = base.join("ctgt3/debug/build/serde-bbb/out");
        std::fs::create_dir_all(&od1).unwrap();
        std::fs::create_dir_all(&od2).unwrap();
        std::fs::write(od1.join("gen.rs"), "pub const X: u32 = 1;\n").unwrap();
        std::fs::write(od2.join("gen.rs"), "pub const X: u32 = 1;\n").unwrap();

        let e1 = vec![
            ("CARGO_PKG_VERSION".into(), "1.0.210".into()),
            ("OUT_DIR".into(), od1.to_string_lossy().into_owned()),
            ("CARGO_TARGET_DIR".into(), "/tmp/ctgt2".into()),
        ];
        let e2 = vec![
            ("CARGO_PKG_VERSION".into(), "1.0.210".into()),
            ("OUT_DIR".into(), od2.to_string_lossy().into_owned()),
            ("CARGO_TARGET_DIR".into(), "/tmp/ctgt3".into()),
        ];
        assert_eq!(sanitize_prefix_env(&e1), sanitize_prefix_env(&e2));

        // 1-byte edit to generated file in OUT_DIR must change sanitized env immediately.
        std::fs::write(od2.join("gen.rs"), "pub const X: u32 = 2;\n").unwrap();
        assert_ne!(sanitize_prefix_env(&e1), sanitize_prefix_env(&e2));

        // Ephemeral `autocfg` probe files (`*.stdin.rs`) with random names must NOT perturb OUT_DIR hashing.
        std::fs::write(od2.join("gen.rs"), "pub const X: u32 = 1;\n").unwrap();
        std::fs::write(od1.join("autocfg_1111_0.stdin.rs"), "fn main() {}\n").unwrap();
        std::fs::write(od2.join("autocfg_9999_0.stdin.rs"), "fn main() { let _ = 1; }\n").unwrap();
        assert_eq!(sanitize_prefix_env(&e1), sanitize_prefix_env(&e2));
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn ccs_meta_roundtrip_corruption_and_store_stats() {
        let meta = CcsMeta {
            max_prefix_def: 12_345,
            src_n_real: 14_000,
            src_n_defs: 14_002,
            synth_opaques: vec![(100, 77), (13_000, 99)],
        };
        let encoded = encode_ccs_meta(&meta);
        assert_eq!(decode_ccs_meta(&encoded), Some(meta));

        // Corrupt 1 bit in CRC or payload -> rejected.
        let mut bad_crc = encoded.clone();
        let last = bad_crc.len() - 1;
        bad_crc[last] ^= 0x01;
        assert_eq!(decode_ccs_meta(&bad_crc), None);

        let mut bad_body = encoded.clone();
        bad_body[8] ^= 0x80;
        assert_eq!(decode_ccs_meta(&bad_body), None);

        // `src_n_real < max_prefix_def` -> rejected.
        let invalid = CcsMeta {
            max_prefix_def: 500,
            src_n_real: 400,
            src_n_defs: 500,
            synth_opaques: vec![],
        };
        assert_eq!(decode_ccs_meta(&encode_ccs_meta(&invalid)), None);

        // Store stats + clear track `ccs/` cleanly.
        let dir = std::env::temp_dir().join(format!("concorde-store-ccs-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let store = Store::at(dir.clone());
        let (ccs_p, meta_p) = ccs_artifact_paths(&store, StoreKey(blake3_256(b"ccs-test-key")));
        write_file_atomic(&ccs_p, b"dummy-ccs").unwrap();
        write_file_atomic(&meta_p, &encoded).unwrap();
        assert_eq!(store.stats().ccs_count, 2);
        let freed = store.clear().unwrap();
        assert!(freed >= 9 + encoded.len() as u64);
        assert_eq!(store.stats().ccs_count, 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn partition_immutable_prefix_parallel_many_files_does_not_deadlock() {
        let base = std::env::temp_dir().join(format!("concorde-store-nodeadlock-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        // 6 immutable crates (`>= 4` triggers outer `shared_pool()`) where crate #0 has 24 `.rs` files
        // (`>= 16` would have triggered nested `shared_pool()` deadlock before `hash_crate_tree_inner(..., false)`).
        let mut libs = Vec::new();
        let mut deps = Vec::new();
        let mut paths = Vec::new();
        for ci in 0..6usize {
            let crate_dir = base.join(format!("registry/src/index/crate_{ci}-1.0.0/src"));
            std::fs::create_dir_all(&crate_dir).unwrap();
            let lib_rs = crate_dir.join("lib.rs");
            std::fs::write(&lib_rs, format!("pub fn f_{ci}() -> u32 {{ {ci} }}\n")).unwrap();
            if ci == 0 {
                for fi in 0..24usize {
                    std::fs::write(crate_dir.join(format!("m_{fi}.rs")), format!("pub const C_{fi}: u32 = {fi};\n"))
                        .unwrap();
                }
            }
            libs.push(Manifest {
                name: format!("crate_{ci}"),
                crate_type: "lib".into(),
                edition: 2021,
                root: lib_rs,
                ..Default::default()
            });
            deps.push(Vec::new());
            paths.push(base.join(format!("tgt/crate_{ci}.rmeta")));
        }
        let mut graph = Graph { libs, deps, user: vec![], paths };
        let cfg = Cfg::default();
        let pref = partition_immutable_prefix(&cfg, &mut graph, &OrigPmKeys::default(), &mut []);
        assert_eq!(pref.len, 6);
        assert_eq!(pref.crate_keys.len(), 6);
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn partition_immutable_prefix_canonical_order_is_permutation_invariant() {
        let base = std::env::temp_dir().join(format!("concorde-store-canon-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let paths_rs: Vec<PathBuf> = ["alpha", "beta", "gamma", "delta"]
            .iter()
            .map(|name| {
                let p = base.join(format!("registry/src/index/{name}-1.0.0/src/lib.rs"));
                std::fs::create_dir_all(p.parent().unwrap()).unwrap();
                std::fs::write(&p, format!("pub fn f_{name}() -> u32 {{ 1 }}\n")).unwrap();
                p
            })
            .collect();
        let mk = |name: &str, root: &Path| Manifest {
            name: name.into(),
            crate_type: "lib".into(),
            edition: 2021,
            root: root.to_path_buf(),
            ..Default::default()
        };
        // Graph 1: alpha(0), beta(1), gamma(2)->[alpha, beta], delta(3)->[beta]
        let mut g1 = Graph {
            libs: vec![
                mk("alpha", &paths_rs[0]),
                mk("beta", &paths_rs[1]),
                mk("gamma", &paths_rs[2]),
                mk("delta", &paths_rs[3]),
            ],
            deps: vec![
                vec![],
                vec![],
                vec![("beta".into(), 1), ("alpha".into(), 0)],
                vec![("beta".into(), 1)],
            ],
            user: vec![],
            paths: vec![PathBuf::new(); 4],
        };
        // Graph 2: completely reversed discovery order + reversed deps!
        let mut g2 = Graph {
            libs: vec![
                mk("delta", &paths_rs[3]),
                mk("gamma", &paths_rs[2]),
                mk("beta", &paths_rs[1]),
                mk("alpha", &paths_rs[0]),
            ],
            deps: vec![
                vec![("beta".into(), 2)],
                vec![("alpha".into(), 3), ("beta".into(), 2)],
                vec![],
                vec![],
            ],
            user: vec![],
            paths: vec![PathBuf::new(); 4],
        };
        let cfg = Cfg::default();
        let p1 = partition_immutable_prefix(&cfg, &mut g1, &OrigPmKeys::default(), &mut []);
        let p2 = partition_immutable_prefix(&cfg, &mut g2, &OrigPmKeys::default(), &mut []);
        assert_eq!(p1.crate_keys, p2.crate_keys, "canonical prefix keys must be independent of discovery order");
        let names1: Vec<&str> = g1.libs.iter().map(|m| m.name.as_str()).collect();
        let names2: Vec<&str> = g2.libs.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(names1, names2);
        assert_eq!(g1.deps, g2.deps);
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn build_script_store_roundtrip_edit_cfg_and_corruption_recovery() {
        let base = std::env::temp_dir().join(format!("concorde-store-bs-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let store_dir = base.join("store");
        let store = Store::at(store_dir);

        let build_rs = base.join("registry/src/index/serde-1.0.0/build.rs");
        std::fs::create_dir_all(build_rs.parent().unwrap()).unwrap();
        std::fs::write(&build_rs, "fn main() { println!(\"cargo:rustc-cfg=ok\"); }\n").unwrap();

        let src_bin = base.join("tgt1/build_script_build");
        std::fs::create_dir_all(src_bin.parent().unwrap()).unwrap();
        let fake_exe = b"#!/bin/sh\necho ok\n";
        std::fs::write(&src_bin, fake_exe).unwrap();

        let out_bin = base.join("tgt2/build_script_build");
        let mut cfg = Cfg::default();
        cfg.file = build_rs.to_string_lossy().into_owned();
        cfg.out = out_bin.to_string_lossy().into_owned();
        cfg.crate_name = Some("build_script_build".into());
        cfg.build_script = true;

        let key1 = build_script_store_key(&cfg).expect("immutable build.rs key");
        // Cold miss
        assert!(matches!(lookup_build_script_store_in(&store, key1, &out_bin, false), BuildScriptLookup::Miss(_)));

        // Publish, backdate cached `.bin` mtime by 60s, and verify warm hit refreshes `out_bin` mtime for Cargo.
        publish_build_script_store_in(&store, key1, &src_bin, std::slice::from_ref(&build_rs));
        assert!(store.stats().bs_count >= 2);
        let (cached_bin_init, _) = bs_artifact_paths(&store, key1);
        let old_time = std::time::SystemTime::now() - std::time::Duration::from_secs(60);
        if let Ok(f) = std::fs::OpenOptions::new().write(true).open(&cached_bin_init) {
            let _ = f.set_modified(old_time);
        }
        match lookup_build_script_store_in(&store, key1, &out_bin, false) {
            BuildScriptLookup::Hit(files) => assert_eq!(files, vec![build_rs.clone()]),
            _ => panic!("expected warm build script store hit"),
        }
        assert_eq!(std::fs::read(&out_bin).unwrap(), fake_exe);
        let out_mtime = std::fs::metadata(&out_bin).unwrap().modified().unwrap();
        assert!(out_mtime > old_time + std::time::Duration::from_secs(30), "clonefile must refresh mtime for Cargo");

        // `--cfg` flip changes key -> miss
        let mut cfg_flipped = Cfg::default();
        cfg_flipped.file = cfg.file.clone();
        cfg_flipped.out = cfg.out.clone();
        cfg_flipped.crate_name = cfg.crate_name.clone();
        cfg_flipped.build_script = true;
        cfg_flipped.cfgs.push("feature=\"derive\"".into());
        let key_cfg = build_script_store_key(&cfg_flipped).expect("cfg-flipped key");
        assert_ne!(key1, key_cfg);

        // 1-byte source edit invalidates BOTH key AND stored meta digest!
        std::fs::write(&build_rs, "fn main() { println!(\"cargo:rustc-cfg=ok2\"); }\n").unwrap();
        let key_edited = build_script_store_key(&cfg).expect("edited key");
        assert_ne!(key1, key_edited);
        assert!(matches!(lookup_build_script_store_in(&store, key1, &out_bin, false), BuildScriptLookup::Miss(_)));

        // Restore source, then corrupt `.bin` -> must reject and auto-evict cleanly!
        std::fs::write(&build_rs, "fn main() { println!(\"cargo:rustc-cfg=ok\"); }\n").unwrap();
        let (cached_bin, cached_meta) = bs_artifact_paths(&store, key1);
        let mut raw = std::fs::read(&cached_bin).unwrap();
        raw[0] ^= 0xFF;
        std::fs::write(&cached_bin, &raw).unwrap();
        assert!(matches!(lookup_build_script_store_in(&store, key1, &out_bin, false), BuildScriptLookup::Miss(_)));
        assert!(!cached_bin.exists() && !cached_meta.exists(), "corrupt bs entry must be auto-evicted");

        // Re-publish, then corrupt `.meta` -> must reject and auto-evict cleanly!
        publish_build_script_store_in(&store, key1, &src_bin, std::slice::from_ref(&build_rs));
        let mut mraw = std::fs::read(&cached_meta).unwrap();
        let last = mraw.len() - 1;
        mraw[last] ^= 0xAA;
        std::fs::write(&cached_meta, &mraw).unwrap();
        assert!(matches!(lookup_build_script_store_in(&store, key1, &out_bin, false), BuildScriptLookup::Miss(_)));
        assert!(!cached_bin.exists() && !cached_meta.exists(), "corrupt bs meta must be auto-evicted");

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn build_script_store_caches_workspace_and_procmacro_extern_deps_and_invalidates_on_edit() {
        let base = std::env::temp_dir().join(format!("concorde-store-bs-ext-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let ws_dep = base.join("workspace/helper_rc/src/lib.rs");
        let pm_dep = base.join("registry/src/index/rustversion-1.0.0/src/lib.rs");
        let build_rs = base.join("workspace/app/build.rs");
        let ws_rmeta = base.join("tgt/libhelper_rc.rmeta");
        let pm_dylib = base.join("tgt/librustversion.dylib");
        for (p, src) in [
            (&ws_dep, "pub fn tag() -> u32 { 1 }\n"),
            (&pm_dep, "pub fn pm_stub() -> u32 { 2 }\n"),
            (&build_rs, "fn main() { let _ = helper_rc::tag(); }\n"),
        ] {
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, src).unwrap();
        }
        std::fs::create_dir_all(ws_rmeta.parent().unwrap()).unwrap();
        let ws_man = Manifest {
            name: "helper_rc".into(),
            crate_type: "lib".into(),
            edition: 2021,
            root: ws_dep.clone(),
            ..Default::default()
        };
        let pm_man = Manifest {
            name: "rustversion".into(),
            crate_type: "proc-macro".into(),
            edition: 2021,
            root: pm_dep.clone(),
            ..Default::default()
        };
        std::fs::write(&ws_rmeta, ws_man.to_text()).unwrap();
        std::fs::write(&pm_dylib, pm_man.to_text()).unwrap();

        let mut cfg = Cfg::default();
        cfg.file = build_rs.to_string_lossy().into_owned();
        cfg.out = base.join("tgt/build_script_build").to_string_lossy().into_owned();
        cfg.crate_name = Some("build_script_build".into());
        cfg.build_script = true;
        cfg.externs.push(("helper_rc".into(), Some(ws_rmeta.to_string_lossy().into_owned())));
        cfg.externs.push(("rustversion".into(), Some(pm_dylib.to_string_lossy().into_owned())));

        let k1 = build_script_store_key(&cfg).expect("workspace + proc-macro build-deps must be cacheable");
        assert_eq!(k1, build_script_store_key(&cfg).unwrap());

        // 1-byte edit to workspace build-dep invalidates key immediately.
        std::fs::write(&ws_dep, "pub fn tag() -> u32 { 9 }\n").unwrap();
        let k2 = build_script_store_key(&cfg).expect("edited workspace build-dep key");
        assert_ne!(k1, k2);

        // 1-byte edit to proc-macro build-dep invalidates key immediately.
        std::fs::write(&pm_dep, "pub fn pm_stub() -> u32 { 3 }\n").unwrap();
        let k3 = build_script_store_key(&cfg).expect("edited proc-macro build-dep key");
        assert_ne!(k2, k3);

        // Native `-l` link in a build-dep is conservatively rejected.
        let mut nat_man = ws_man.clone();
        nat_man.link.push("z".into());
        std::fs::write(&ws_rmeta, nat_man.to_text()).unwrap();
        assert_eq!(build_script_store_key(&cfg), None);

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn store_lru_budget_evicts_oldest_preserves_recently_hit_and_caps_total_bytes() {
        let root = std::env::temp_dir().join(format!("concorde-store-lru-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let store = Store::at(root.clone());

        let old_world = root.join("world/v1/aa/1111.ccw");
        let hot_ccs = root.join("ccs/bb/2222.ccs");
        let hot_meta = root.join("ccs/bb/2222.meta");
        let mid_bs = root.join("bs/cc/3333.bin");
        let mid_meta = root.join("bs/cc/3333.meta");
        let new_tw = root.join("tw/dd/4444.cctw");

        let payload_4k = vec![0xABu8; 4096];
        write_file_atomic(&old_world, &payload_4k).unwrap();
        write_file_atomic(&hot_ccs, &payload_4k).unwrap();
        write_file_atomic(&hot_meta, b"meta-hot").unwrap();
        std::thread::sleep(std::time::Duration::from_millis(25));
        write_file_atomic(&mid_bs, &payload_4k).unwrap();
        write_file_atomic(&mid_meta, b"meta-mid").unwrap();
        std::thread::sleep(std::time::Duration::from_millis(25));
        // Touch `hot_ccs` so it becomes newer than `mid_bs` and `old_world`.
        touch_mtime_now(&hot_ccs);
        touch_mtime_now(&hot_meta);
        std::thread::sleep(std::time::Duration::from_millis(25));
        write_file_atomic(&new_tw, &payload_4k).unwrap();

        // Cap at 9000 B: fits 2× 4096 B units (`new_tw` + `hot_ccs`), must evict `old_world` and `mid_bs`+`mid_meta`.
        let max_bytes = 9000u64;
        let (evicted, freed) = store.enforce_budget_bytes(max_bytes, &[&new_tw]);
        assert_eq!(evicted, 2, "must evict oldest 2 units");
        assert!(freed >= 8192);
        let st = store.stats();
        assert!(st.total_bytes <= max_bytes, "total {} exceeded cap {max_bytes}", st.total_bytes);
        assert!(new_tw.is_file(), "protected unit must survive");
        assert!(hot_ccs.is_file() && hot_meta.is_file(), "recently-hit unit + meta must survive");
        assert!(!old_world.exists(), "oldest world must be evicted");
        assert!(!mid_bs.exists() && !mid_meta.exists(), "companion meta must be evicted atomically with bin");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn store_cli_status_clean_and_max_mb_prune() {
        let root = std::env::temp_dir().join(format!("concorde-store-cli-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let store = Store::at(root.clone());

        let w1 = root.join("world/v1/aa/1111.ccw");
        let w2 = root.join("world/v1/bb/2222.ccw");
        let c1 = root.join("ccs/cc/3333.ccs");
        let m1 = root.join("ccs/cc/3333.meta");
        let blob_1m = vec![0x5Au8; 1024 * 1024];
        write_file_atomic(&w1, &blob_1m).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(25));
        write_file_atomic(&c1, &blob_1m).unwrap();
        write_file_atomic(&m1, b"meta").unwrap();
        std::thread::sleep(std::time::Duration::from_millis(25));
        write_file_atomic(&w2, &blob_1m).unwrap();

        let status = run_store_cli_in(&store, &["status".into()]).unwrap();
        assert!(status.contains("world (.ccw):"), "{status}");
        assert!(status.contains("code (.ccs):"), "{status}");
        assert!(status.contains("budget cap:"), "{status}");
        assert!(status.contains("entry cap:"), "{status}");
        let st = store.stats();
        assert_eq!(st.world_count, 2);
        assert_eq!(st.world_bytes, 2 * 1024 * 1024);
        assert_eq!(st.ccs_count, 2);

        // `clean --max-mb 1` must keep only the newest 1 MiB unit (`w2`) and evict `w1` + `c1/m1`.
        let pruned = run_store_cli_in(&store, &["clean".into(), "--max-mb".into(), "1".into()]).unwrap();
        assert!(pruned.contains("evicted 2 unit(s)"), "{pruned}");
        assert!(w2.is_file());
        assert!(!w1.exists() && !c1.exists() && !m1.exists());
        assert!(store.stats().total_bytes <= 1024 * 1024);

        // Plain `clean` wipes the remaining unit completely.
        let cleaned = run_store_cli_in(&store, &["clean".into()]).unwrap();
        assert!(cleaned.contains("cleaned concorde store"), "{cleaned}");
        assert_eq!(store.stats().total_bytes, 0);
        assert_eq!(DEFAULT_STORE_MAX_MB, 2048);

        let _ = std::fs::remove_dir_all(&root);
    }
}
