//! Incremental compilation engine (`--incremental`, `concorde cargo --incremental`) and `.cpack` precompiled
//! library / `std` binary container (`concorde precompile-std`, `concorde precompile`, `--std-pack`, `--extern *.cpack`).
//!
//! Cold from-scratch default compiles never invoke this module (zero overhead, zero cache). When `--incremental` is
//! enabled, `try_noop` checks the output artifact and all tracked source/data/manifest files in parallel (`< 0.5 ms`
//! stat + 128-bit content hash fallback on mtime change) and short-circuits unchanged rebuilds in `< 3 ms`.

use crate::pipeline::{Cfg, OutputKind, StripMode};
use concorde_load::TargetSpec;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::UNIX_EPOCH;

/// Binary magic header for `.cpack` precompiled prefix / library containers.
pub const CPACK_MAGIC: &[u8; 6] = b"CCPK\x00\x01";

/// Binary magic header for `.cinc` incremental session state files (v4: multi-crate `own_krates` + fast output hash).
pub const CINC_MAGIC: &[u8; 6] = b"CINC\x00\x04";

/// Tagged payload section IDs inside a `.cpack` container.
pub const SECTION_FRONT_SNAPSHOT: u8 = 1;
#[cfg(test)]
pub const SECTION_CHECKED_PACK: u8 = 2;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Fast zero-dep 128-bit content hash (dual independent FNV-1a/avalanche lanes over 8-byte chunks + length mix).
pub fn hash_bytes_128(data: &[u8]) -> u128 {
    const P1: u64 = 0x0000_0100_0000_01b3;
    const P2: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325 ^ (data.len() as u64);
    let mut h2: u64 = 0x8422_2325_cbf2_9ce4 ^ (data.len() as u64).rotate_left(32);
    let mut chunks = data.chunks_exact(8);
    for c in &mut chunks {
        let w = u64::from_le_bytes(c.try_into().unwrap());
        h1 = (h1 ^ w).wrapping_mul(P1).rotate_left(13);
        h2 = (h2 ^ w.rotate_left(29)).wrapping_mul(P2).rotate_left(17);
    }
    for &b in chunks.remainder() {
        h1 = (h1 ^ (b as u64)).wrapping_mul(P1);
        h2 = (h2 ^ ((b as u64) << 7 | (b as u64))).wrapping_mul(P2);
    }
    // Final Murmur3/SplitMix64 avalanche on both lanes.
    h1 ^= h1 >> 33;
    h1 = h1.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h1 ^= h1 >> 33;
    h1 = h1.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    h1 ^= h1 >> 33;

    h2 ^= h2 >> 30;
    h2 = h2.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h2 ^= h2 >> 27;
    h2 = h2.wrapping_mul(0x94d0_49bb_1331_11eb);
    h2 ^= h2 >> 31;

    ((h1 as u128) << 64) | (h2 as u128)
}

pub fn hash_file_128(path: &Path) -> Result<u128, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(hash_bytes_128(&bytes))
}

/// Fast O(1) output binary fingerprint (`0.05 ms` even on a 237 MiB Bevy binary): hashes file length plus the first
/// 64 KiB (Mach-O header + load commands) and last 64 KiB (`LC_CODE_SIGNATURE` SHA-256 `CodeDirectory` page hashes).
pub fn hash_output_128(path: &Path, len: u64) -> Result<u128, String> {
    use std::io::{Read, Seek, SeekFrom};
    const EDGE: u64 = 65536;
    if len <= EDGE * 2 {
        return hash_file_128(path);
    }
    let mut f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut buf = vec![0u8; 8 + (EDGE as usize) * 2];
    buf[..8].copy_from_slice(&len.to_le_bytes());
    f.read_exact(&mut buf[8..8 + EDGE as usize]).map_err(|e| format!("{}: {e}", path.display()))?;
    f.seek(SeekFrom::End(-(EDGE as i64))).map_err(|e| format!("{}: {e}", path.display()))?;
    f.read_exact(&mut buf[8 + EDGE as usize..]).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(hash_bytes_128(&buf))
}

fn stat_len_mtime(path: &Path) -> Result<(u64, i128), String> {
    let meta = std::fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mtime_ns = meta
        .modified()
        .ok()
        .and_then(|t| match t.duration_since(UNIX_EPOCH) {
            Ok(d) => Some(d.as_nanos() as i128),
            Err(e) => Some(-(e.duration().as_nanos() as i128)),
        })
        .unwrap_or(0);
    Ok((meta.len(), mtime_ns))
}

/// Content + metadata fingerprint for one tracked input or output file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileStamp {
    pub path: PathBuf,
    pub len: u64,
    pub mtime_ns: i128,
    pub content_hash: u128,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StampCheck {
    /// `(len, mtime_ns)` matched without re-reading file bytes.
    UnchangedStat,
    /// `mtime_ns` changed (e.g. `touch`), but 128-bit content hash is identical.
    UnchangedContent,
    /// File size or content changed.
    Modified,
    /// File disappeared or became unreadable.
    Missing,
}

impl FileStamp {
    pub fn from_path(path: &Path) -> Result<Self, String> {
        let (len, mtime_ns) = stat_len_mtime(path)?;
        let content_hash = hash_file_128(path)?;
        Ok(Self { path: path.to_path_buf(), len, mtime_ns, content_hash })
    }

    /// Like [`FileStamp::from_path`], reusing already-read file `bytes` when their length matches disk `stat`
    /// (avoiding a redundant `fs::read` on hot `--incremental` comment/body-only edits).
    pub fn from_path_and_bytes(path: &Path, bytes: &[u8]) -> Result<Self, String> {
        let (len, mtime_ns) = stat_len_mtime(path)?;
        let content_hash = if len == bytes.len() as u64 { hash_bytes_128(bytes) } else { hash_file_128(path)? };
        Ok(Self { path: path.to_path_buf(), len, mtime_ns, content_hash })
    }

    /// Fast O(1) stamp for an output executable (hashes `len` + Mach-O header 64 KiB + `LC_CODE_SIGNATURE` tail 64 KiB).
    pub fn from_output(path: &Path) -> Result<Self, String> {
        let (len, mtime_ns) = stat_len_mtime(path)?;
        let content_hash = hash_output_128(path, len)?;
        Ok(Self { path: path.to_path_buf(), len, mtime_ns, content_hash })
    }

    /// Verifies an output executable stamp against disk (`stat` fast path, with O(1) head+tail hash fallback).
    pub fn check_disk_output(&self) -> StampCheck {
        self.check_disk_output_at(&self.path)
    }

    /// Verifies this output stamp against an arbitrary path `p` (used to validate the O(1) APFS `clonefile` backup
    /// `<inc_dir>/out-<key>.bin` when Cargo unlinked `cfg.out` before invoking `concorde`).
    pub fn check_disk_output_at(&self, p: &Path) -> StampCheck {
        let Ok((len, mtime_ns)) = stat_len_mtime(p) else {
            return StampCheck::Missing;
        };
        if len != self.len {
            return StampCheck::Modified;
        }
        if mtime_ns == self.mtime_ns {
            return StampCheck::UnchangedStat;
        }
        match hash_output_128(p, len) {
            Ok(h) if h == self.content_hash => StampCheck::UnchangedContent,
            Ok(_) => StampCheck::Modified,
            Err(_) => StampCheck::Missing,
        }
    }

    /// Verifies `self` against disk: checks `(len, mtime_ns)` first (`stat` only), falling back to a full 128-bit
    /// content hash only when `mtime_ns` changed with identical `len`.
    pub fn check_disk(&self) -> StampCheck {
        let Ok((len, mtime_ns)) = stat_len_mtime(&self.path) else {
            return StampCheck::Missing;
        };
        if len != self.len {
            return StampCheck::Modified;
        }
        if mtime_ns == self.mtime_ns {
            return StampCheck::UnchangedStat;
        }
        match hash_file_128(&self.path) {
            Ok(h) if h == self.content_hash => StampCheck::UnchangedContent,
            Ok(_) => StampCheck::Modified,
            Err(_) => StampCheck::Missing,
        }
    }
}

/// Stamps `paths` in parallel using the shared CPU pool (chunked by 16 files to eliminate atomic counter contention)
/// when `paths.len() >= 16` (inline sequential otherwise).
pub fn stamp_files_parallel(paths: &[PathBuf]) -> Result<Vec<FileStamp>, String> {
    if paths.len() < 16 {
        return paths.iter().map(|p| FileStamp::from_path(p)).collect();
    }
    let slots: Vec<std::sync::OnceLock<Result<FileStamp, String>>> =
        (0..paths.len()).map(|_| std::sync::OnceLock::new()).collect();
    const CHUNK: usize = 16;
    let n_chunks = paths.len().div_ceil(CHUNK);
    let workers = concorde_cpu::Capabilities::global().cpu_threads.clamp(1, 16);
    concorde_cpu::shared_pool().for_each_claimed(n_chunks, workers, |ci| {
        let lo = ci * CHUNK;
        let hi = (lo + CHUNK).min(paths.len());
        for i in lo..hi {
            let _ = slots[i].set(FileStamp::from_path(&paths[i]));
        }
    });
    slots.into_iter().map(|s| s.into_inner().unwrap()).collect()
}

/// Checks `stamps` in parallel (chunked by 32 files into compact `AtomicU8` flags to eliminate per-file atomic
/// counter bouncing on 1,500+ file workspaces), returning the paths that are missing or modified.
pub fn diff_stamps_parallel(stamps: &[FileStamp]) -> Vec<PathBuf> {
    if stamps.len() < 16 {
        return stamps
            .iter()
            .filter(|s| matches!(s.check_disk(), StampCheck::Modified | StampCheck::Missing))
            .map(|s| s.path.clone())
            .collect();
    }
    use std::sync::atomic::AtomicU8;
    let dirty: Vec<AtomicU8> = (0..stamps.len()).map(|_| AtomicU8::new(0)).collect();
    const CHUNK: usize = 32;
    let n_chunks = stamps.len().div_ceil(CHUNK);
    let workers = concorde_cpu::Capabilities::global().cpu_threads.clamp(1, 16);
    concorde_cpu::shared_pool().for_each_claimed(n_chunks, workers, |ci| {
        let lo = ci * CHUNK;
        let hi = (lo + CHUNK).min(stamps.len());
        for i in lo..hi {
            if matches!(stamps[i].check_disk(), StampCheck::Modified | StampCheck::Missing) {
                dirty[i].store(1, Ordering::Relaxed);
            }
        }
    });
    stamps
        .iter()
        .zip(dirty)
        .filter(|(_, d)| d.load(Ordering::Relaxed) != 0)
        .map(|(s, _)| s.path.clone())
        .collect()
}

/// Stable compiler executable identity (matches `rustc.rs::version` mtime + len XOR).
pub fn compiler_exe_id() -> u64 {
    static ID: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *ID.get_or_init(|| {
        if let Ok(fixed) = std::env::var("CONCORDE_RUSTC_ID") {
            return hash_bytes_128(fixed.as_bytes()) as u64;
        }
        let me = std::env::current_exe().ok().and_then(|p| std::fs::metadata(p).ok());
        me.map_or(0, |m| {
            let t = m.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok());
            t.map_or(0, |t| t.as_nanos() as u64) ^ m.len().rotate_left(40)
        })
    })
}

/// Fast (`< 0.2 ms`) deterministic 128-bit fingerprint of a sysroot `library/` directory: hashes the canonicalized
/// directory path plus the contents of the root crate files (`core`, `alloc`, `std`, `proc_macro`, `test`) and their
/// `Cargo.toml` manifests so any toolchain or `rust-src` swap invalidates caches immediately.
pub fn std_sysroot_source_hash(lib_dir: &Path) -> u128 {
    let canon = std::fs::canonicalize(lib_dir).unwrap_or_else(|_| lib_dir.to_path_buf());
    let mut buf = Vec::with_capacity(512);
    let canon_b = canon.as_os_str().as_encoded_bytes();
    buf.extend_from_slice(&(canon_b.len() as u32).to_le_bytes());
    buf.extend_from_slice(canon_b);
    for rel in [
        "core/src/lib.rs",
        "core/Cargo.toml",
        "alloc/src/lib.rs",
        "alloc/Cargo.toml",
        "std/src/lib.rs",
        "std/Cargo.toml",
        "proc_macro/src/lib.rs",
        "test/src/lib.rs",
    ] {
        let p = canon.join(rel);
        buf.extend_from_slice(rel.as_bytes());
        match std::fs::read(&p) {
            Ok(bytes) => {
                buf.push(1);
                buf.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
                buf.extend_from_slice(&hash_bytes_128(&bytes).to_le_bytes());
            }
            Err(_) => buf.push(0),
        }
    }
    hash_bytes_128(&buf)
}

/// Deterministic 128-bit fingerprint for an auto-shared Cargo `std` `.cpack` covering compiler version + binary ID,
/// `FrontSnapshot` schema version, target triple, `std` sysroot source hash, front-end prefix flags, and `StdTier`.
pub fn std_pack_fingerprint(
    target: TargetSpec,
    lib_dir: &Path,
    lazy_std_bodies: bool,
    test: bool,
    proc_macro: bool,
    lazy: bool,
    std_tier: concorde_front::StdTier,
) -> u128 {
    let mut buf = Vec::with_capacity(256);
    buf.extend_from_slice(b"concorde-auto-std-v1");
    buf.extend_from_slice(&concorde_front::snapshot::SNAPSHOT_SCHEMA_VERSION.to_le_bytes());
    buf.extend_from_slice(crate::rustc::compiler_version_str().as_bytes());
    buf.extend_from_slice(&compiler_exe_id().to_le_bytes());
    buf.extend_from_slice(&(target.triple.len() as u32).to_le_bytes());
    buf.extend_from_slice(target.triple.as_bytes());
    buf.extend_from_slice(&std_sysroot_source_hash(lib_dir).to_le_bytes());
    let flags = (lazy_std_bodies as u8)
        | ((test as u8) << 1)
        | ((proc_macro as u8) << 2)
        | ((lazy as u8) << 3)
        | ((std_tier.as_u8() & 0x3) << 4);
    buf.push(flags);
    buf.extend_from_slice(std_tier.tag().as_bytes());
    hash_bytes_128(&buf)
}

/// Path of the auto-shared Cargo `std` `.cpack` inside `dir` for fingerprint `fp`:
/// `<dir>/.concorde-std-<16hex>.cpack`.
pub fn cargo_std_pack_path(dir: &Path, fp: u128) -> PathBuf {
    let tag = (fp as u64) ^ ((fp >> 64) as u64);
    dir.join(format!(".concorde-std-{tag:016x}.cpack"))
}

/// Exclusive cross-process lockfile guard (`flock(LOCK_EX)` on Unix) ensuring concurrent Cargo workers
/// serialize shared cache generation (`std.cpack`, proc-macro host cache) with zero races.
pub(crate) struct FileLock {
    #[cfg(unix)]
    file: std::fs::File,
}

impl FileLock {
    pub(crate) fn acquire(path: &Path) -> Result<Self, String> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        }
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            let file = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .open(path)
                .map_err(|e| format!("{}: {e}", path.display()))?;
            let fd = file.as_raw_fd();
            loop {
                // SAFETY: `fd` is a valid open descriptor owned by `file`.
                if unsafe { libc::flock(fd, libc::LOCK_EX) } == 0 {
                    return Ok(Self { file });
                }
                let err = std::io::Error::last_os_error();
                if err.raw_os_error() != Some(libc::EINTR) {
                    return Err(format!("flock {}: {err}", path.display()));
                }
            }
        }
        #[cfg(not(unix))]
        {
            let _ = path;
            Ok(Self {})
        }
    }

    /// Non-blocking exclusive lock (`flock(LOCK_EX | LOCK_NB)`): returns `Ok(None)` immediately when another process
    /// holds the lock, making cross-process AB-BA deadlocks with `concorde-gpu.lock` mathematically impossible.
    pub(crate) fn try_acquire(path: &Path) -> Result<Option<Self>, String> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        }
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            let file = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .open(path)
                .map_err(|e| format!("{}: {e}", path.display()))?;
            let fd = file.as_raw_fd();
            loop {
                // SAFETY: `fd` is a valid open descriptor owned by `file`.
                if unsafe { libc::flock(fd, libc::LOCK_EX | libc::LOCK_NB) } == 0 {
                    return Ok(Some(Self { file }));
                }
                let err = std::io::Error::last_os_error();
                if err.raw_os_error() == Some(libc::EINTR) {
                    continue;
                }
                if err.kind() == std::io::ErrorKind::WouldBlock
                    || err.raw_os_error() == Some(libc::EWOULDBLOCK)
                    || err.raw_os_error() == Some(libc::EAGAIN)
                {
                    return Ok(None);
                }
                return Err(format!("flock(NB) {}: {err}", path.display()));
            }
        }
        #[cfg(not(unix))]
        {
            let _ = path;
            Ok(Some(Self {}))
        }
    }
}

#[cfg(unix)]
impl Drop for FileLock {
    fn drop(&mut self) {
        use std::os::unix::io::AsRawFd;
        // SAFETY: `self.file` is open and currently holds `LOCK_EX`.
        unsafe {
            libc::flock(self.file.as_raw_fd(), libc::LOCK_UN);
        }
    }
}

/// Codegen/optimizer/layout environment variables that alter generated machine code or layout (telemetry-only vars
/// like `CONCORDE_*_STATS`, `CONCORDE_TRACE`, `CONCORDE_UNITS` are intentionally excluded so they never bust cache).
const CODEGEN_ENV_KEYS: &[&str] = &[
    "CONCORDE_SLAB_ALLOC",
    "CONCORDE_NO_SLAB_ALLOC",
    "CONCORDE_SLAB_INLINE",
    "CONCORDE_GUARDED_ATOMICS",
    "CONCORDE_NO_GUARDED_ATOMICS",
    "CONCORDE_CONTEXT_PIN",
    "CONCORDE_PTR_TAG_ENUM",
    "CONCORDE_PREFETCH",
    "CONCORDE_LAYOUT_OPT",
    "CONCORDE_NO_LAYOUT_OPT",
    "CONCORDE_FAST_REG_ARG",
    "CONCORDE_STRIP_SYMS",
    "CONCORDE_NO_SSA_OPT",
    "CONCORDE_NO_O3_SUPEROPT",
    "CONCORDE_NO_ALLOC_OPT",
    "CONCORDE_NO_PARTIAL_EVAL",
    "CONCORDE_NO_CONST_SPEC",
    "CONCORDE_NO_ARG_PROMO",
    "CONCORDE_OPT_NONNULL",
    "CONCORDE_OPT_SKIP",
    "CONCORDE_OPT_FID_RANGE",
    "CONCORDE_OPT_BISECT",
    "CONCORDE_OPT_BUILD_SCRIPTS",
    "CONCORDE_SUPEROPT_BUILD_SCRIPTS",
    "CONCORDE_OPT_NO_ICF",
    "CONCORDE_OPT_NO_INLINE",
    "CONCORDE_OPT_NO_VECTORIZE",
    "CONCORDE_OPT_NO_SLP",
    "CONCORDE_OPT_NO_UNROLL",
    "CONCORDE_OPT_NO_PARTIAL_EVAL",
    "CONCORDE_OPT_NO_ALLOC_OPT",
    "CONCORDE_OPT_NO_PREFETCH",
    "CONCORDE_OPT_NO_DEVIRT",
    "CONCORDE_OPT_NO_CONST_SPEC",
    "CONCORDE_OPT_NO_ARG_PROMO",
    "CONCORDE_PGO_PROFILE",
    "CONCORDE_INC_OPT",
    "CONCORDE_TPDE",
];

/// Computes a deterministic 128-bit configuration fingerprint covering every compiler flag, target setting, sysroot,
/// output kind, codegen-affecting `CONCORDE_*` env knob, and Cargo build environment variable that can affect
/// generated code or diagnostics.
pub fn build_key(cfg: &Cfg) -> u128 {
    let cg_envs: Vec<(&str, String)> = CODEGEN_ENV_KEYS
        .iter()
        .filter_map(|&k| std::env::var(k).ok().filter(|v| !v.is_empty()).map(|v| (k, v)))
        .collect();
    let cg_refs: Vec<(&str, &str)> = cg_envs.iter().map(|(k, v)| (*k, v.as_str())).collect();
    build_key_with_codegen_envs(cfg, &cg_refs)
}

fn build_key_with_codegen_envs(cfg: &Cfg, codegen_envs: &[(&str, &str)]) -> u128 {
    let mut buf = Vec::with_capacity(512);
    let mut put = |tag: u8, s: &[u8]| {
        buf.push(tag);
        buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
        buf.extend_from_slice(s);
    };
    put(1, &compiler_exe_id().to_le_bytes());
    put(31, crate::rustc::compiler_version_str().as_bytes());
    if let Ok((lib_dir, _)) = crate::sysroot::library_paths(cfg.sysroot.as_deref()) {
        put(32, &std_sysroot_source_hash(Path::new(&lib_dir)).to_le_bytes());
    }
    put(2, cfg.target.triple.as_bytes());
    put(3, cfg.file.as_bytes());
    put(4, cfg.out.as_bytes());
    put(5, &[match cfg.output_kind {
        OutputKind::Bin => 0,
        OutputKind::Cdylib => 1,
        OutputKind::Staticlib => 2,
    }]);
    put(6, &cfg.edition.to_le_bytes());
    let flags: u16 = (cfg.panic_abort as u16)
        | ((cfg.debug_assertions as u16) << 1)
        | ((cfg.overflow_checks as u16) << 2)
        | ((cfg.ub_checks as u16) << 3)
        | ((cfg.optimize as u16) << 4)
        | ((cfg.no_borrowck as u16) << 5)
        | ((cfg.static_pie as u16) << 6)
        | ((cfg.keep_going as u16) << 7)
        | ((cfg.superopt as u16) << 8)
        | ((cfg.merge_rodata as u16) << 9)
        | ((cfg.compact_eh as u16) << 10)
        | ((cfg.precompiled_std as u16) << 11)
        | ((cfg.check_only as u16) << 12)
        | ((cfg.in_memory as u16) << 13)
        | ((cfg.no_superopt as u16) << 14)
        | ((cfg.superopt_explicit as u16) << 15);
    put(7, &flags.to_le_bytes());
    put(8, &[cfg.opt_mode]);
    put(9, &[match cfg.strip_mode {
        StripMode::Auto => 0,
        StripMode::Symbols => 1,
        StripMode::Debuginfo => 2,
        StripMode::None => 3,
    }]);
    put(10, &cfg.superopt_budget_ms.unwrap_or(0).to_le_bytes());
    if let Some(spec) = cfg.superopt_budget {
        match spec {
            concorde_superopt::BudgetSpec::Infinite => put(33, &[1]),
            concorde_superopt::BudgetSpec::Duration(d) => {
                put(34, &(d.as_nanos() as u128).to_le_bytes());
            }
        }
    }
    put(11, &[match cfg.test {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    }]);
    if let Some(s) = &cfg.sysroot {
        put(12, s.as_bytes());
    }
    if let Some(s) = &cfg.std_pack {
        put(13, s.as_bytes());
    }
    if let Some(s) = &cfg.crate_name {
        put(14, s.as_bytes());
    }
    if let Some(s) = &cfg.crate_type {
        put(15, s.as_bytes());
    }
    let mut cfgs = cfg.cfgs.clone();
    cfgs.sort();
    for c in &cfgs {
        put(16, c.as_bytes());
    }
    for m in &cfg.metadata {
        put(17, m.as_bytes());
    }
    for (k, v) in &cfg.remap {
        put(18, k.as_bytes());
        put(19, v.as_bytes());
    }
    if let Some(s) = &cfg.remap_scope {
        put(20, s.as_bytes());
    }
    for (k, v) in &cfg.env_set {
        put(21, k.as_bytes());
        put(22, v.as_bytes());
    }
    for (k, v) in &cfg.externs {
        put(23, k.as_bytes());
        if let Some(p) = v {
            put(24, p.as_bytes());
        }
    }
    for d in &cfg.lib_dirs {
        put(25, d.as_bytes());
    }
    for l in &cfg.libs {
        put(26, l.as_bytes());
    }
    for d in &cfg.framework_dirs {
        put(27, d.as_bytes());
    }
    for f in &cfg.frameworks {
        put(28, f.as_bytes());
    }
    // Include active Cargo build env vars (`CARGO_PKG_*`, `OUT_DIR`, etc.) so `env!` changes invalidate cleanly,
    // excluding volatile per-invocation Cargo runtime vars like `CARGO_MAKEFLAGS` (jobserver FD / random FIFO path!).
    let is_volatile_cargo_var = |k: &str| {
        matches!(k, "CARGO_MAKEFLAGS" | "CARGO_INCREMENTAL" | "NUM_JOBS" | "CARGO_BUILD_JOBS")
            || k.starts_with("CARGO_TERM_")
            || k.starts_with("CARGO_HTTP_")
            || k.starts_with("CARGO_NET_")
    };
    let mut env_pairs: Vec<(String, String)> = std::env::vars()
        .filter(|(k, _)| crate::libs::is_build_env_var(k) && !is_volatile_cargo_var(k))
        .collect();
    env_pairs.sort();
    for (k, v) in &env_pairs {
        put(29, k.as_bytes());
        put(30, v.as_bytes());
    }
    if !cfg.target_features_on.is_empty() {
        let mut feats = cfg.target_features_on.clone();
        feats.sort();
        for f in &feats {
            put(35, f.as_bytes());
        }
    }
    if !cfg.target_features_off.is_empty() {
        let mut feats = cfg.target_features_off.clone();
        feats.sort();
        for f in &feats {
            put(36, f.as_bytes());
        }
    }
    if !codegen_envs.is_empty() {
        let mut sorted: Vec<(&str, &str)> = codegen_envs.to_vec();
        sorted.sort_unstable();
        for (k, v) in sorted {
            put(37, k.as_bytes());
            put(38, v.as_bytes());
        }
    }
    if cfg.debuginfo != 0 {
        put(39, &[cfg.debuginfo]);
    }
    if cfg.strip_syms {
        put(40, &[1]);
    }
    if let Some(pgo) = &cfg.pgo_profile {
        put(41, pgo.as_os_str().as_encoded_bytes());
        if let Ok(h) = hash_file_128(pgo) {
            put(42, &h.to_le_bytes());
        }
    }
    if let Some(inc_opt_dir) = &cfg.inc_opt {
        put(43, inc_opt_dir.as_os_str().as_encoded_bytes());
    }
    hash_bytes_128(&buf)
}

/// Writes `bytes` atomically to `path` via a unique sibling temp file + `rename` (creating parent dirs if needed).
pub fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let fname = path.file_name().map(|n| n.to_string_lossy()).unwrap_or_default();
    let tmp = path.with_file_name(format!(".{fname}.tmp.{}.{seq}", std::process::id()));
    std::fs::write(&tmp, bytes).map_err(|e| format!("{}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("{} -> {}: {e}", tmp.display(), path.display())
    })
}

/// O(1) APFS Copy-on-Write `clonefile(2)` (`0.05 ms`, 0 extra disk blocks even for a 237 MiB Bevy binary) with
/// atomic sibling-temp `rename` and portable `std::fs::copy` fallback on non-APFS filesystems.
pub fn clonefile_or_copy(src: &Path, dst: &Path) -> Result<(), String> {
    if let Some(parent) = dst.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let fname = dst.file_name().map(|n| n.to_string_lossy()).unwrap_or_default();
    let tmp = dst.with_file_name(format!(".{fname}.cow.{}.{seq}", std::process::id()));
    let _ = std::fs::remove_file(&tmp);

    let mut cloned = false;
    #[cfg(target_os = "macos")]
    {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
        unsafe extern "C" {
            fn clonefile(src: *const libc::c_char, dst: *const libc::c_char, flags: u32) -> libc::c_int;
        }
        if let (Ok(c_src), Ok(c_dst)) = (CString::new(src.as_os_str().as_bytes()), CString::new(tmp.as_os_str().as_bytes())) {
            // SAFETY: both pointers are valid NUL-terminated C paths; `tmp` does not exist.
            if unsafe { clonefile(c_src.as_ptr(), c_dst.as_ptr(), 0) } == 0 {
                cloned = true;
            }
        }
    }
    if !cloned {
        std::fs::copy(src, &tmp).map_err(|e| format!("copy {} -> {}: {e}", src.display(), tmp.display()))?;
    }
    std::fs::rename(&tmp, dst).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("rename {} -> {}: {e}", tmp.display(), dst.display())
    })
}

/// O(1) APFS CoW backup binary path inside `inc_dir` (survives Cargo unlinking `target/debug/deps/<bin>-<hash>`!).
pub fn cached_out_path(inc_dir: &Path, key: u128) -> PathBuf {
    inc_dir.join(format!("out-{key:032x}.bin"))
}

struct BinW(Vec<u8>);

impl BinW {
    fn new(cap: usize) -> Self {
        Self(Vec::with_capacity(cap))
    }
    fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u128(&mut self, v: u128) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn i128(&mut self, v: i128) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn bytes(&mut self, b: &[u8]) {
        self.u32(b.len() as u32);
        self.0.extend_from_slice(b);
    }
    fn path(&mut self, p: &Path) {
        self.bytes(p.as_os_str().as_encoded_bytes());
    }
    fn opt_path(&mut self, p: Option<&Path>) {
        match p {
            Some(p) => {
                self.u8(1);
                self.path(p);
            }
            None => self.u8(0),
        }
    }
    fn stamp(&mut self, s: &FileStamp) {
        self.path(&s.path);
        self.u64(s.len);
        self.i128(s.mtime_ns);
        self.u128(s.content_hash);
    }
}

struct BinR<'a>(&'a [u8], usize);

impl<'a> BinR<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.1.checked_add(n).ok_or_else(|| "truncated binary data".to_string())?;
        let slice = self.0.get(self.1..end).ok_or_else(|| "truncated binary data".to_string())?;
        self.1 = end;
        Ok(slice)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn u128(&mut self) -> Result<u128, String> {
        Ok(u128::from_le_bytes(self.take(16)?.try_into().unwrap()))
    }
    fn i128(&mut self) -> Result<i128, String> {
        Ok(i128::from_le_bytes(self.take(16)?.try_into().unwrap()))
    }
    fn bytes(&mut self) -> Result<&'a [u8], String> {
        let n = self.u32()? as usize;
        self.take(n)
    }
    fn string(&mut self) -> Result<String, String> {
        let b = self.bytes()?;
        String::from_utf8(b.to_vec()).map_err(|_| "invalid UTF-8 in binary container".into())
    }
    fn path(&mut self) -> Result<PathBuf, String> {
        let b = self.bytes()?;
        // SAFETY: paths serialized by `BinW::path` from `OsStr::as_encoded_bytes` on the same OS.
        let s = unsafe { std::ffi::OsStr::from_encoded_bytes_unchecked(b) };
        Ok(PathBuf::from(s))
    }
    fn opt_path(&mut self) -> Result<Option<PathBuf>, String> {
        match self.u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.path()?)),
            _ => Err("invalid Option tag in binary container".into()),
        }
    }
    fn stamp(&mut self) -> Result<FileStamp, String> {
        Ok(FileStamp { path: self.path()?, len: self.u64()?, mtime_ns: self.i128()?, content_hash: self.u128()? })
    }
}

/// Persisted library crate metadata needed to reconstruct `concorde_lower::Env::libs` on disk `BodyOnly` patches.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SessionLibKrate {
    pub krate: u32,
    pub file: String,
    pub root: PathBuf,
    pub overflow_checks: bool,
    pub disambiguator: u64,
    pub optimize: bool,
}

/// Computes the real Rust crate name for `cfg` (`--crate-name`, `#![crate_name]`, or root file stem).
pub fn crate_name_for_cfg(cfg: &Cfg) -> String {
    let p = Path::new(&cfg.file);
    let src_owned;
    let src: &str = match cfg.user_src.as_deref() {
        Some(s) => s,
        None => {
            src_owned = std::fs::read_to_string(p).unwrap_or_default();
            &src_owned
        }
    };
    crate::libs::crate_name(p, src, cfg.crate_name.as_deref())
}

/// Zero-copy `mmap` sidecar path for a `.cpack` file's `FrontSnapshot` (`<pack>.front`).
pub fn front_sidecar_path(pack_path: &Path) -> PathBuf {
    let mut s = pack_path.as_os_str().to_os_string();
    s.push(".front");
    PathBuf::from(s)
}

/// Persistent incremental session state stored in `<inc_dir>/session-<key>.cinc`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IncSession {
    pub build_key: u128,
    pub output: FileStamp,
    pub inputs: Vec<FileStamp>,
    pub user_files: Vec<PathBuf>,
    pub user_krate: u32,
    pub own_krates: Vec<u32>,
    pub crate_name: String,
    pub user_file: String,
    pub lib_krates: Vec<SessionLibKrate>,
    /// Optional cached Wave 58/59/60 incremental layer paths in the same incremental directory.
    pub sig_arena: Option<PathBuf>,
    pub checked_pack: Option<PathBuf>,
    pub prior_pack: Option<PathBuf>,
    pub patch_map: Option<PathBuf>,
}

#[cfg(test)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NoOpCheck {
    Hit(Vec<PathBuf>),
    Miss { changed: Vec<PathBuf>, reason: &'static str },
}

#[cfg(test)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SessionPlan {
    NoOp(Vec<PathBuf>),
    BodyDelta { session: PathBuf, changed: Vec<PathBuf> },
    FromPrefix { pack: PathBuf },
    Full,
}

impl IncSession {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = BinW::new(256 + self.inputs.len() * 64 + self.user_files.len() * 32);
        w.0.extend_from_slice(CINC_MAGIC);
        w.u128(self.build_key);
        w.stamp(&self.output);
        w.u32(self.inputs.len() as u32);
        for s in &self.inputs {
            w.stamp(s);
        }
        w.u32(self.user_files.len() as u32);
        for p in &self.user_files {
            w.path(p);
        }
        w.u32(self.user_krate);
        w.u32(self.own_krates.len() as u32);
        for &k in &self.own_krates {
            w.u32(k);
        }
        w.bytes(self.crate_name.as_bytes());
        w.bytes(self.user_file.as_bytes());
        w.u32(self.lib_krates.len() as u32);
        for lk in &self.lib_krates {
            w.u32(lk.krate);
            w.bytes(lk.file.as_bytes());
            w.path(&lk.root);
            w.u8(u8::from(lk.overflow_checks));
            w.u64(lk.disambiguator);
            w.u8(u8::from(lk.optimize));
        }
        w.opt_path(self.sig_arena.as_deref());
        w.opt_path(self.checked_pack.as_deref());
        w.opt_path(self.prior_pack.as_deref());
        w.opt_path(self.patch_map.as_deref());
        w.0
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < CINC_MAGIC.len() || &bytes[..CINC_MAGIC.len()] != CINC_MAGIC {
            return Err("invalid incremental session magic".into());
        }
        let mut r = BinR(bytes, CINC_MAGIC.len());
        let build_key = r.u128()?;
        let output = r.stamp()?;
        let n_in = r.u32()? as usize;
        let mut inputs = Vec::with_capacity(n_in);
        for _ in 0..n_in {
            inputs.push(r.stamp()?);
        }
        let n_uf = r.u32()? as usize;
        let mut user_files = Vec::with_capacity(n_uf);
        for _ in 0..n_uf {
            user_files.push(r.path()?);
        }
        let user_krate = r.u32()?;
        let n_ok = r.u32()? as usize;
        let mut own_krates = Vec::with_capacity(n_ok);
        for _ in 0..n_ok {
            own_krates.push(r.u32()?);
        }
        let crate_name = r.string()?;
        let user_file = r.string()?;
        let n_lk = r.u32()? as usize;
        let mut lib_krates = Vec::with_capacity(n_lk);
        for _ in 0..n_lk {
            lib_krates.push(SessionLibKrate {
                krate: r.u32()?,
                file: r.string()?,
                root: r.path()?,
                overflow_checks: r.u8()? != 0,
                disambiguator: r.u64()?,
                optimize: r.u8()? != 0,
            });
        }
        let sig_arena = r.opt_path()?;
        let checked_pack = r.opt_path()?;
        let prior_pack = r.opt_path()?;
        let patch_map = r.opt_path()?;
        Ok(Self {
            build_key,
            output,
            inputs,
            user_files,
            user_krate,
            own_krates,
            crate_name,
            user_file,
            lib_krates,
            sig_arena,
            checked_pack,
            prior_pack,
            patch_map,
        })
    }

    pub fn save_atomic(&self, path: &Path) -> Result<(), String> {
        write_atomic(path, &self.to_bytes())
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::from_bytes(&bytes)
    }

    /// Verifies whether `self` is an exact No-Op cache hit for `expected_key` and `expected_out`.
    #[cfg(test)]
    pub fn check_noop(&self, expected_key: u128, expected_out: &Path) -> NoOpCheck {
        if self.build_key != expected_key {
            return NoOpCheck::Miss { changed: vec![], reason: "build configuration changed" };
        }
        if self.output.path != expected_out {
            return NoOpCheck::Miss { changed: vec![], reason: "output path changed" };
        }
        if matches!(self.output.check_disk_output(), StampCheck::Modified | StampCheck::Missing) {
            return NoOpCheck::Miss { changed: vec![], reason: "output binary missing or modified" };
        }
        let changed = diff_stamps_parallel(&self.inputs);
        if changed.is_empty() {
            NoOpCheck::Hit(self.user_files.clone())
        } else {
            NoOpCheck::Miss { changed, reason: "source or manifest inputs changed" }
        }
    }
}

/// Resolves the incremental state directory for `cfg` (`--incremental=<dir>`, else `<out_dir>/concorde-inc`,
/// else `<out_parent>/concorde-inc`).
pub fn resolve_inc_dir(cfg: &Cfg) -> Option<PathBuf> {
    let dir = cfg.incremental.as_ref()?;
    if !dir.as_os_str().is_empty() {
        return Some(dir.clone());
    }
    if let Some(od) = &cfg.out_dir {
        return Some(Path::new(od).join("concorde-inc"));
    }
    if !cfg.out.is_empty() {
        let out_p = Path::new(&cfg.out);
        if let Some(p) = out_p.parent()
            && !p.as_os_str().is_empty()
        {
            return Some(p.join("concorde-inc"));
        }
    }
    Some(PathBuf::from("concorde-inc"))
}

pub fn session_path(inc_dir: &Path, key: u128) -> PathBuf {
    inc_dir.join(format!("session-{key:032x}.cinc"))
}

/// Evaluates the incremental build plan for `cfg` (`NoOp`, `BodyDelta`, `FromPrefix`, or `Full`).
#[cfg(test)]
pub fn plan_build(cfg: &Cfg) -> SessionPlan {
    if !cfg.check_only
        && !cfg.pm_host
        && !cfg.dump_ir
        && !cfg.in_memory
        && !cfg.out.is_empty()
        && let Some(inc_dir) = resolve_inc_dir(cfg)
    {
        let key = build_key(cfg);
        let sp = session_path(&inc_dir, key);
        if let Ok(sess) = IncSession::load(&sp) {
            match sess.check_noop(key, Path::new(&cfg.out)) {
                NoOpCheck::Hit(files) => return SessionPlan::NoOp(files),
                NoOpCheck::Miss { changed, .. } if !changed.is_empty() && sess.patch_map.is_some() => {
                    return SessionPlan::BodyDelta { session: sp, changed };
                }
                NoOpCheck::Miss { .. } => {}
            }
        }
    }
    if let Some(pack) = resolve_std_pack(cfg) {
        return SessionPlan::FromPrefix { pack };
    }
    SessionPlan::Full
}

/// Fast No-Op short-circuit for `pipeline::build`: returns `Some(user_files)` in `< 3 ms` when every input file,
/// build setting, and output binary matches the cached incremental session.
#[cfg(test)]
pub fn try_noop(cfg: &Cfg) -> Option<Vec<PathBuf>> {
    match plan_build(cfg) {
        SessionPlan::NoOp(files) => Some(files),
        _ => None,
    }
}

/// Whether `IncEdit::BodyOnly` under `check_only` affects strictly direct upstream non-proc-macro library crates
/// (never this crate itself, never `.dylib`/`.so` proc-macro crates, never transitive proc-macro helper crates).
/// Because `IncEdit::BodyOnly` already proves zero signatures, `const fn`, `async fn`, RPIT, or exported macro
/// changes, a downstream `cargo check` crate's typecheck and borrowck are invariant under such edits.
fn is_upstream_non_pm_body_only(
    cfg: &Cfg,
    sess: &IncSession,
    cname: &str,
    changed_fns: &[concorde_front::ChangedFnBody],
    modified: &[concorde_front::ModifiedFile],
) -> bool {
    if changed_fns.is_empty() || modified.is_empty() {
        return false;
    }
    if changed_fns.iter().any(|c| c.crate_name.is_empty() || c.crate_name == cname) {
        return false;
    }
    if modified.iter().any(|m| {
        m.crate_name.is_empty()
            || m.crate_name == cname
            || sess.user_files.iter().any(|u| u == &m.path)
            || m.content.as_deref().is_some_and(|b| b.windows(10).any(|w| w == b"proc_macro"))
    }) {
        return false;
    }
    let is_normal_lib = |dep_name: &str| -> bool {
        cfg.externs.iter().any(|(n, p)| {
            n == dep_name
                && p.as_deref()
                    .is_some_and(|s| s.ends_with(".rmeta") || s.ends_with(".rlib") || s.ends_with(".cpack"))
        })
    };
    changed_fns.iter().all(|c| is_normal_lib(&c.crate_name))
}

/// Refreshes modified input file stamps in `sess` (reusing in-memory `modified` bytes to avoid redundant disk reads).
fn refresh_modified_stamps(
    inputs: &mut [FileStamp],
    changed: &[PathBuf],
    modified: &[concorde_front::ModifiedFile],
) {
    for st in inputs {
        if let Some(m) = modified.iter().find(|m| m.path == st.path) {
            let fresh = match m.content.as_deref() {
                Some(b) => FileStamp::from_path_and_bytes(&st.path, b),
                None => FileStamp::from_path(&st.path),
            };
            if let Ok(fresh) = fresh {
                *st = fresh;
            }
        } else if changed.iter().any(|c| c == &st.path)
            && let Ok(fresh) = FileStamp::from_path(&st.path)
        {
            *st = fresh;
        }
    }
}

/// Unified `--incremental` entry fast-path for `pipeline::build`:
/// 1. Exact `NoOp` hit (`< 3 ms`) -> returns `Ok(Some((files, "incremental ... no-op (cached)")))`.
/// 2. Comment/whitespace-only `.rs` edit (`IncDiff::NoOp`, `< 2 ms`) -> refreshes session stamps and returns `Ok(Some(...))`.
/// 3. `BodyOnly` edit:
///    - For `check_only` (`concorde cargo check` / `concorde check --incremental`):
///      - If the body-only edit is strictly inside direct upstream non-proc-macro library crates, returns an instant
///        zero-GPU no-op after refreshing stamps & fingerprints (`< 3 ms`).
///      - Otherwise runs zero-GPU `recheck_reparsed_body` + `check_subset_dirty_slices` (`< 8 ms`, fast-failing real
///        type/borrow errors) and refreshes stamps/fingerprints.
///    - For compiled binaries: runs `recheck_reparsed_body` -> `check_subset_dirty` -> `lower_dirty_fns` ->
///      `patch_macho_ir_fns` (O(1) APFS `clonefile` + dirty-4KB-page `CodeDirectory` rehash) in `< 12 ms`, falling back
///      cleanly on non-local edits.
pub fn try_incremental_fast_path(cfg: &Cfg) -> Result<Option<(Vec<PathBuf>, &'static str)>, String> {
    if cfg.pm_host || cfg.dump_ir || cfg.in_memory || (!cfg.check_only && cfg.out.is_empty()) {
        return Ok(None);
    }
    let Some(inc_dir) = resolve_inc_dir(cfg) else {
        return Ok(None);
    };
    let key = build_key(cfg);
    let sp = session_path(&inc_dir, key);
    let Ok(mut sess) = IncSession::load(&sp) else {
        return Ok(None);
    };
    if sess.build_key != key {
        if cfg.timings {
            eprintln!("[incremental] miss: build configuration changed");
        }
        return Ok(None);
    }
    if cfg.check_only {
        let changed = diff_stamps_parallel(&sess.inputs);
        if changed.is_empty() {
            return Ok(Some((sess.user_files, "incremental check no-op (cached)")));
        }
        let cname = if sess.crate_name.is_empty() { crate_name_for_cfg(cfg) } else { sess.crate_name.clone() };
        if let Some((edit, modified, prev_fps)) =
            crate::inc_patch::classify_disk_changes_with_fps(&inc_dir, key, &cname, &changed)
        {
            match edit {
                concorde_front::IncEdit::NoOp => {
                    refresh_modified_stamps(&mut sess.inputs, &changed, &modified);
                    let _ = sess.save_atomic(&sp);
                    return Ok(Some((sess.user_files, "incremental check no-op (comment/whitespace edit)")));
                }
                concorde_front::IncEdit::BodyOnly(changed_fns) => {
                    if is_upstream_non_pm_body_only(cfg, &sess, &cname, &changed_fns, &modified) {
                        refresh_modified_stamps(&mut sess.inputs, &changed, &modified);
                        std::thread::scope(|s| {
                            let h_fp = s.spawn(|| {
                                crate::inc_patch::update_disk_fingerprints_loaded(&inc_dir, key, prev_fps, &modified);
                            });
                            let _ = sess.save_atomic(&sp);
                            let _ = h_fp.join();
                        });
                        return Ok(Some((sess.user_files, "incremental check no-op (upstream body-only edit)")));
                    }
                    match crate::inc_patch::check_disk_body_only(&sess, cfg, &changed_fns, &modified)? {
                        crate::inc_patch::DiskCheckResult::Clean => {
                            refresh_modified_stamps(&mut sess.inputs, &changed, &modified);
                            std::thread::scope(|s| {
                                let h_fp = s.spawn(|| {
                                    crate::inc_patch::update_disk_fingerprints_loaded(&inc_dir, key, prev_fps, &modified);
                                });
                                let _ = sess.save_atomic(&sp);
                                let _ = h_fp.join();
                            });
                            return Ok(Some((sess.user_files, "incremental check body-only (zero-gpu)")));
                        }
                        crate::inc_patch::DiskCheckResult::Fallback(why) => {
                            if cfg.timings {
                                eprintln!("[incremental] check body-only fallback: {why}");
                            }
                        }
                    }
                }
                concorde_front::IncEdit::CrateFrontier(crates) => {
                    if cfg.timings {
                        eprintln!("[incremental] check miss: signature/item change in {crates:?}");
                    }
                }
                concorde_front::IncEdit::Full => {
                    if cfg.timings {
                        eprintln!("[incremental] check miss: full check required");
                    }
                }
            }
        } else if cfg.timings {
            eprintln!("[incremental] check miss: non-.rs or untracked input changed ({} file(s))", changed.len());
        }
        return Ok(None);
    }
    let out_path = Path::new(&cfg.out);
    if sess.output.path != out_path {
        if cfg.timings {
            eprintln!("[incremental] miss: output path changed");
        }
        return Ok(None);
    }
    // Cargo unlinks `target/debug/deps/<bin>-<hash>` right before invoking `concorde` on a dirty crate; fall back
    // seamlessly to our O(1) APFS `clonefile` backup `<inc_dir>/out-<key>.bin` (`0.05 ms`, 0 extra disk blocks)!
    let backup = cached_out_path(&inc_dir, key);
    let (base_bin, need_restore_out) = match sess.output.check_disk_output() {
        StampCheck::UnchangedStat | StampCheck::UnchangedContent => (out_path.to_path_buf(), false),
        StampCheck::Missing | StampCheck::Modified => match sess.output.check_disk_output_at(&backup) {
            StampCheck::UnchangedStat | StampCheck::UnchangedContent => (backup.clone(), true),
            _ => {
                if cfg.timings {
                    eprintln!("[incremental] miss: output binary missing or modified");
                }
                return Ok(None);
            }
        },
    };
    let changed = diff_stamps_parallel(&sess.inputs);
    if changed.is_empty() {
        if need_restore_out {
            if let Err(e) = clonefile_or_copy(&base_bin, out_path) {
                if cfg.timings {
                    eprintln!("[incremental] miss: restore output binary: {e}");
                }
                return Ok(None);
            }
            if let Ok(out_st) = FileStamp::from_output(out_path) {
                sess.output = out_st;
                let _ = sess.save_atomic(&sp);
            }
        }
        return Ok(Some((sess.user_files, "incremental no-op (cached)")));
    }
    let cname = if sess.crate_name.is_empty() { crate_name_for_cfg(cfg) } else { sess.crate_name.clone() };
    if let Some((edit, modified, prev_fps)) =
        crate::inc_patch::classify_disk_changes_with_fps(&inc_dir, key, &cname, &changed)
    {
        match edit {
            concorde_front::IncEdit::NoOp => {
                // Comment or whitespace edit only: restore `cfg.out` via O(1) APFS `clonefile` if Cargo unlinked it,
                // refresh ONLY the changed file stamps (`0.05 ms` even on 400-crate Bevy!), and skip rebuild cleanly.
                if need_restore_out {
                    if let Err(e) = clonefile_or_copy(&base_bin, out_path) {
                        if cfg.timings {
                            eprintln!("[incremental] miss: restore output binary: {e}");
                        }
                        return Ok(None);
                    }
                    if let Ok(out_st) = FileStamp::from_output(out_path) {
                        sess.output = out_st;
                    }
                }
                for st in &mut sess.inputs {
                    if let Some(m) = modified.iter().find(|m| m.path == st.path) {
                        let fresh = match m.content.as_deref() {
                            Some(b) => FileStamp::from_path_and_bytes(&st.path, b),
                            None => FileStamp::from_path(&st.path),
                        };
                        if let Ok(fresh) = fresh {
                            *st = fresh;
                        }
                    } else if changed.iter().any(|c| c == &st.path)
                        && let Ok(fresh) = FileStamp::from_path(&st.path)
                    {
                        *st = fresh;
                    }
                }
                let _ = sess.save_atomic(&sp);
                return Ok(Some((sess.user_files, "incremental no-op (comment/whitespace edit)")));
            }
            concorde_front::IncEdit::BodyOnly(changed_fns) => {
                match crate::inc_patch::patch_disk_body_only(&sess, cfg, &base_bin, &changed_fns, &modified)? {
                    crate::inc_patch::DiskPatchResult::Patched(_rep, patch_map) => {
                        // Overlap ALL post-patch persistence in parallel: updated `PatchMap`, `FileFingerprint` refresh,
                        // O(1) APFS `clonefile` backup, output stamp, and `IncSession` write (reusing in-memory
                        // `modified` bytes to avoid re-reading `.rs` files).
                        let pm_path = sess.patch_map.clone();
                        std::thread::scope(|s| {
                            let h_pm = pm_path.as_deref().map(|p| {
                                let pm_ref = &*patch_map;
                                s.spawn(move || {
                                    let _ = pm_ref.save(p);
                                })
                            });
                            let h_fp = s.spawn(|| {
                                crate::inc_patch::update_disk_fingerprints_loaded(&inc_dir, key, prev_fps, &modified);
                            });
                            let _ = clonefile_or_copy(out_path, &backup);
                            if let Ok(out_st) = FileStamp::from_output(out_path) {
                                sess.output = out_st;
                            }
                            for st in &mut sess.inputs {
                                if let Some(m) = modified.iter().find(|m| m.path == st.path) {
                                    let fresh = match m.content.as_deref() {
                                        Some(b) => FileStamp::from_path_and_bytes(&st.path, b),
                                        None => FileStamp::from_path(&st.path),
                                    };
                                    if let Ok(fresh) = fresh {
                                        *st = fresh;
                                    }
                                } else if changed.iter().any(|c| c == &st.path)
                                    && let Ok(fresh) = FileStamp::from_path(&st.path)
                                {
                                    *st = fresh;
                                }
                            }
                            let _ = sess.save_atomic(&sp);
                            let _ = h_fp.join();
                            if let Some(h) = h_pm {
                                let _ = h.join();
                            }
                        });
                        if !cfg.pm_host && !cfg.in_memory {
                            std::mem::forget(patch_map);
                        }
                        return Ok(Some((sess.user_files, "incremental body-only APFS patch")));
                    }
                    crate::inc_patch::DiskPatchResult::Fallback(why) => {
                        if cfg.timings {
                            eprintln!("[incremental] body-only patch fallback: {why}");
                        }
                    }
                }
            }
            concorde_front::IncEdit::CrateFrontier(crates) => {
                if cfg.timings {
                    eprintln!("[incremental] miss: signature/item change in {crates:?}");
                }
            }
            concorde_front::IncEdit::Full => {
                if cfg.timings {
                    eprintln!("[incremental] miss: full rebuild required");
                }
            }
        }
    } else if cfg.timings {
        eprintln!("[incremental] miss: non-.rs or untracked input changed ({} file(s))", changed.len());
    }
    Ok(None)
}

/// Records an atomic incremental session snapshot after a successful compiled build (persisting zero-copy
/// `sig::Arena`, `CheckedPack`, `PriorPack` with embedded `AdtTable`, `PatchMap`, `FileFingerprint`s, and `IncSession`
/// into `<inc_dir>/`).
/// Deduplicates and deterministically sorts `paths` before parallel stamping.
pub(crate) fn dedup_sorted_paths(paths: &[PathBuf]) -> Vec<PathBuf> {
    let mut uniq: Vec<PathBuf> = Vec::with_capacity(paths.len());
    let mut seen: concorde_cpu::FxSet<&Path> = concorde_cpu::FxSet::default();
    for p in paths {
        if seen.insert(p.as_path()) {
            uniq.push(p.clone());
        }
    }
    uniq.sort();
    uniq
}

/// Computes and saves item-level AST fingerprints (`fp-*.ccfp`) ONLY for `own` workspace `.rs` files
/// (avoiding re-lexing 3,500+ registry files on multi-hundred-crate workspaces).
pub(crate) fn write_workspace_fingerprints(
    fp_path: &Path,
    own_files: Option<&[(PathBuf, String, String)]>,
    fallback_paths: &[PathBuf],
    cname: &str,
) -> bool {
    let fp_inputs: Vec<(PathBuf, String, String, Vec<u8>)> = match own_files.filter(|f| !f.is_empty()) {
        Some(own) => own
            .iter()
            .filter_map(|(p, cn, mp)| std::fs::read(p).ok().map(|b| (p.clone(), cn.clone(), mp.clone(), b)))
            .collect(),
        None => fallback_paths
            .iter()
            .filter(|p| p.extension().is_some_and(|e| e == "rs") && !crate::libs::in_registry(p))
            .filter_map(|p| std::fs::read(p).ok().map(|b| (p.clone(), cname.to_string(), String::new(), b)))
            .collect(),
    };
    concorde_front::inc_diff::fingerprint_files(&fp_inputs)
        .ok()
        .is_some_and(|fps| concorde_front::FileFingerprint::save_all(fp_path, &fps).is_ok())
}

pub fn record_success_with_capture(
    cfg: &Cfg,
    tracked_inputs: &[PathBuf],
    user_files: &[PathBuf],
    capture: Option<&crate::inc_patch::IncCapture>,
    patch_map: Option<&concorde_codegen::patch::PatchMap>,
) -> Result<PathBuf, String> {
    let Some(inc_dir) = resolve_inc_dir(cfg) else {
        return Err("incremental mode is not enabled".into());
    };
    std::fs::create_dir_all(&inc_dir).map_err(|e| format!("{}: {e}", inc_dir.display()))?;
    let key = build_key(cfg);
    let out_stamp = FileStamp::from_output(Path::new(&cfg.out))?;
    // Keep an O(1) APFS CoW `clonefile` backup of `cfg.out` (`0.05 ms`, 0 extra disk blocks!) so Cargo unlinking
    // `target/debug/deps/<bin>-<hash>` before re-invoking `concorde` never invalidates `CommentOnly`/`BodyOnly`!
    let _ = clonefile_or_copy(Path::new(&cfg.out), &cached_out_path(&inc_dir, key));
    let pre = capture.and_then(|c| c.pre_saved.as_ref());
    let mut uniq_opt: Option<Vec<PathBuf>> = None;
    let inputs = match pre.and_then(|p| p.stamped_inputs.as_ref()) {
        Some(stamped) => stamped.clone(),
        None => {
            let uniq = dedup_sorted_paths(tracked_inputs);
            let stamped = stamp_files_parallel(&uniq)?;
            uniq_opt = Some(uniq);
            stamped
        }
    };
    let pm_ref = patch_map.or_else(|| capture.and_then(|c| c.patch_map.as_ref()));
    let cname = crate_name_for_cfg(cfg);
    let fp_path = inc_dir.join(format!("fp-{key:032x}.ccfp"));
    let cap_own_files = capture.map(|c| c.own_files.as_slice());
    let uniq_ref = uniq_opt.as_deref().unwrap_or(tracked_inputs);
    let write_fps = || {
        let _ = write_workspace_fingerprints(&fp_path, cap_own_files, uniq_ref, &cname);
    };
    let need_fp = !pre.is_some_and(|p| p.fp_saved);
    let pre_ast = pre.and_then(|p| p.sig_arena_path.clone());
    let pre_checked = pre.and_then(|p| p.checked_pack_path.clone());
    let pre_prior = pre.and_then(|p| p.prior_pack_path.clone());
    let (patch_map_path, sig_arena_path, checked_pack_path, prior_pack_path) = if let Some(cap) = capture {
        let pm_p = pm_ref.map(|_| inc_dir.join(format!("patch-{key:032x}.cmap")));
        let ap = inc_dir.join(format!("ast-{key:032x}.ccast"));
        let cp = inc_dir.join(format!("checked-{key:032x}.cckp"));
        let pp = inc_dir.join(format!("prior-{key:032x}.ccpr"));
        let ast = &cap.world.corpus.parsed.ast;
        let n = ast.n_nodes;
        let (a_head, a_size, a_pay) =
            (&ast.head.as_slice()[..n], &ast.size.as_slice()[..n], &ast.payload.as_slice()[..n]);
        let checked = &cap.checked_pack;
        let (pm_res, a_opt, c_opt, p_opt) = std::thread::scope(|s| {
            let h_fp = need_fp.then(|| s.spawn(write_fps));
            let h_pm = pm_ref.zip(pm_p).map(|(pm, p)| {
                s.spawn(move || pm.save(&p).map(|()| p))
            });
            let h_a = pre_ast.is_none().then(|| {
                let ap = ap.clone();
                s.spawn(move || {
                    crate::inc_patch::save_sig_arena_slices(&ap, a_head, a_size, a_pay).is_ok().then_some(ap)
                })
            });
            let h_c = pre_checked.is_none().then(|| {
                let cp = cp.clone();
                s.spawn(move || checked.save(&cp).is_ok().then_some(cp))
            });
            let p_opt = match pre_prior {
                Some(existing) => Some(existing),
                None => concorde_lower::PriorPack::save(&pp, &cap.on_prior.prior, &cap.base_mod).is_ok().then_some(pp),
            };
            let a_opt = pre_ast.or_else(|| h_a.and_then(|h| h.join().ok().flatten()));
            let c_opt = pre_checked.or_else(|| h_c.and_then(|h| h.join().ok().flatten()));
            let pm_res = match h_pm {
                Some(h) => match h.join() {
                    Ok(Ok(p)) => Ok(Some(p)),
                    Ok(Err(e)) => Err(e),
                    Err(_) => Err("patch_map save thread panicked".into()),
                },
                None => Ok(None),
            };
            if let Some(h) = h_fp {
                let _ = h.join();
            }
            (pm_res, a_opt, c_opt, p_opt)
        });
        (pm_res?, a_opt, c_opt, p_opt)
    } else {
        let pm_opt = if let Some(pm) = pm_ref {
            let p = inc_dir.join(format!("patch-{key:032x}.cmap"));
            pm.save(&p)?;
            Some(p)
        } else {
            None
        };
        if need_fp {
            write_fps();
        }
        (pm_opt, None, None, None)
    };
    let user_krate = capture.map_or(concorde_load::graph::STD_GRAPH.len() as u32, |c| c.user_krate);
    let own_krates = capture.map_or_else(|| vec![user_krate], |c| c.own_krates.clone());
    let user_file = capture.map_or_else(|| cfg.shown_path(&cfg.file), |c| c.user_file.clone());
    let lib_krates: Vec<SessionLibKrate> = capture
        .map(|c| {
            c.lib_krates
                .iter()
                .map(|l| SessionLibKrate {
                    krate: l.krate,
                    file: l.file.clone(),
                    root: l.root.clone(),
                    overflow_checks: l.overflow_checks,
                    disambiguator: l.disambiguator,
                    optimize: l.optimize,
                })
                .collect()
        })
        .unwrap_or_default();
    let sess = IncSession {
        build_key: key,
        output: out_stamp,
        inputs,
        user_files: user_files.to_vec(),
        user_krate,
        own_krates,
        crate_name: cname,
        user_file,
        lib_krates,
        sig_arena: sig_arena_path,
        checked_pack: checked_pack_path,
        prior_pack: prior_pack_path,
        patch_map: patch_map_path,
    };
    let sp = session_path(&inc_dir, key);
    sess.save_atomic(&sp)?;
    prune_stale_inc_sessions(&inc_dir, key, 2);
    Ok(sp)
}

/// Extracts the 32-hex build key from a Concorde incremental artifact filename in `<inc_dir>`
/// (`session-*.cinc`, `prior-*.ccpr`, `checked-*.cckp`, `patch-*.cmap`, `ast-*.ccast`, `fp-*.ccfp`).
fn inc_artifact_key_hex(name: &str) -> Option<&str> {
    let rest = name
        .strip_prefix("session-")
        .and_then(|s| s.strip_suffix(".cinc"))
        .or_else(|| name.strip_prefix("prior-").and_then(|s| s.strip_suffix(".ccpr")))
        .or_else(|| name.strip_prefix("checked-").and_then(|s| s.strip_suffix(".cckp")))
        .or_else(|| name.strip_prefix("patch-").and_then(|s| s.strip_suffix(".cmap")))
        .or_else(|| name.strip_prefix("ast-").and_then(|s| s.strip_suffix(".ccast")))
        .or_else(|| name.strip_prefix("fp-").and_then(|s| s.strip_suffix(".ccfp")))?;
    (rest.len() == 32 && rest.bytes().all(|b| b.is_ascii_hexdigit())).then_some(rest)
}

/// Keeps `keep_key` plus at most `max_sessions - 1` most-recently-modified sibling session keys in `inc_dir`
/// (e.g. letting `cargo build` and `cargo check` coexist), deleting all older orphaned sidecars and stale `.tmp.`
/// files so `target/` incremental directories never accumulate multi-GB stale packs across rebuilds.
pub(crate) fn prune_stale_inc_sessions(inc_dir: &Path, keep_key: u128, max_sessions: usize) {
    let Ok(rd) = std::fs::read_dir(inc_dir) else {
        return;
    };
    let keep_hex = format!("{keep_key:032x}");
    let now_ns = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    const STALE_TMP_NS: u128 = 600 * 1_000_000_000;
    let mut by_key: concorde_cpu::FxMap<String, (u128, Vec<PathBuf>)> = concorde_cpu::FxMap::default();
    for entry in rd.flatten() {
        let p = entry.path();
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if !meta.is_file() {
            continue;
        }
        let mtime_ns = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_nanos());
        let fname = entry.file_name();
        let name = fname.to_string_lossy();
        if name.contains(".tmp.") {
            if now_ns.saturating_sub(mtime_ns) >= STALE_TMP_NS {
                let _ = std::fs::remove_file(&p);
            }
            continue;
        }
        if let Some(hex) = inc_artifact_key_hex(&name) {
            let slot = by_key.entry(hex.to_owned()).or_insert_with(|| (0, Vec::new()));
            slot.0 = slot.0.max(mtime_ns);
            slot.1.push(p);
        }
    }
    let keep_others = max_sessions.saturating_sub(1);
    let mut others: Vec<(u128, String, Vec<PathBuf>)> = by_key
        .into_iter()
        .filter(|(hex, _)| hex != &keep_hex)
        .map(|(hex, (mt, files))| (mt, hex, files))
        .collect();
    if others.len() <= keep_others {
        return;
    }
    others.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let drop_n = others.len() - keep_others;
    for (_, _, files) in others.into_iter().take(drop_n) {
        for f in files {
            let _ = std::fs::remove_file(f);
        }
    }
}

/// Records an atomic incremental session snapshot after a successful compiled build.
#[cfg(test)]
pub fn record_success(cfg: &Cfg, tracked_inputs: &[PathBuf], user_files: &[PathBuf]) -> Result<PathBuf, String> {
    record_success_with_capture(cfg, tracked_inputs, user_files, None, None)
}

/// Records an atomic lightweight incremental session after a successful `check_only` build (`concorde cargo check` /
/// `concorde check --incremental`): persists `sig::Arena` (`ast-*.ccast`), `CheckedPack` (`checked-*.cckp`),
/// `FileFingerprint`s (`fp-*.ccfp`), and `IncSession` (`session-*.cinc`) without `PriorPack`, `PatchMap`, or output
/// binary copies.
pub fn record_check_success(
    cfg: &Cfg,
    tracked_inputs: &[PathBuf],
    user_files: &[PathBuf],
    capture: Option<&crate::inc_patch::CheckIncCapture>,
) -> Result<PathBuf, String> {
    let Some(inc_dir) = resolve_inc_dir(cfg) else {
        return Err("incremental mode is not enabled".into());
    };
    std::fs::create_dir_all(&inc_dir).map_err(|e| format!("{}: {e}", inc_dir.display()))?;
    let key = build_key(cfg);
    let uniq = dedup_sorted_paths(tracked_inputs);
    let cname = crate_name_for_cfg(cfg);
    // Overlap all 4 cold `cargo check` persistence tasks (parallel input stamping, `sig::Arena` write, `CheckedPack`
    // write, and workspace `FileFingerprint` extraction + save) in a single scoped fork-join!
    let (inputs_res, sig_arena_path, checked_pack_path) = std::thread::scope(|s| {
        let uniq_ref = &uniq;
        let cname_ref = &cname;
        let inc_dir_ref = &inc_dir;
        let h_stamps = s.spawn(move || stamp_files_parallel(uniq_ref));
        let h_fp = s.spawn(move || {
            let fp_path = inc_dir_ref.join(format!("fp-{key:032x}.ccfp"));
            let own = capture.map(|c| c.own_files.as_slice());
            let _ = write_workspace_fingerprints(&fp_path, own, uniq_ref, cname_ref);
        });
        let (a_opt, c_opt) = if let Some(cap) = capture {
            let ap = inc_dir.join(format!("ast-{key:032x}.ccast"));
            let cp = inc_dir.join(format!("checked-{key:032x}.cckp"));
            let h_a = s.spawn({
                let ap = ap.clone();
                move || {
                    crate::inc_patch::save_sig_arena_slices(&ap, &cap.ast_head, &cap.ast_size, &cap.ast_payload)
                        .is_ok()
                        .then_some(ap)
                }
            });
            let c_opt = cap.checked_pack.save(&cp).is_ok().then_some(cp);
            let a_opt = h_a.join().ok().flatten();
            (a_opt, c_opt)
        } else {
            (None, None)
        };
        let _ = h_fp.join();
        let inputs_res = h_stamps.join().unwrap_or_else(|_| Err("stamp thread panicked".into()));
        (inputs_res, a_opt, c_opt)
    });
    let inputs = inputs_res?;
    let user_krate = capture.map_or(concorde_load::graph::STD_GRAPH.len() as u32, |c| c.user_krate);
    let own_krates = capture.map_or_else(|| vec![user_krate], |c| c.own_krates.clone());
    let user_file = capture.map_or_else(|| cfg.shown_path(&cfg.file), |c| c.user_file.clone());
    let sess = IncSession {
        build_key: key,
        output: FileStamp { path: PathBuf::from(&cfg.out), len: 0, mtime_ns: 0, content_hash: 0 },
        inputs,
        user_files: user_files.to_vec(),
        user_krate,
        own_krates,
        crate_name: cname,
        user_file,
        lib_krates: Vec::new(),
        sig_arena: sig_arena_path,
        checked_pack: checked_pack_path,
        prior_pack: None,
        patch_map: None,
    };
    let sp = session_path(&inc_dir, key);
    sess.save_atomic(&sp)?;
    prune_stale_inc_sessions(&inc_dir, key, 2);
    Ok(sp)
}

/// Kind of `.cpack` binary container.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PackKind {
    Std = 1,
    Library = 2,
}

impl PackKind {
    fn from_u8(v: u8) -> Result<Self, String> {
        match v {
            1 => Ok(Self::Std),
            2 => Ok(Self::Library),
            _ => Err(format!("unknown .cpack kind: {v}")),
        }
    }
}

/// A tagged binary payload section inside a `.cpack` container (e.g. `FrontSnapshot`, `CheckedPack`, `PriorPack`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackSection {
    pub tag: u8,
    pub data: Vec<u8>,
}

/// Extensible `.cpack` precompiled prefix / library container (`b"CCPK\x00\x01"`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackFile {
    pub kind: PackKind,
    pub target: String,
    pub compiler_id: u64,
    /// Optional embedded `concorde-lib 1` manifest text (present for `PackKind::Library`).
    pub manifest_text: Option<String>,
    /// Fingerprints of every source/data file covered by this pack.
    pub files: Vec<FileStamp>,
    /// Tagged binary payload sections for Wave 58 `FrontSnapshot` / `CheckedPack` / `PriorPack` / `PatchMap`.
    pub sections: Vec<PackSection>,
}

impl PackFile {
    pub fn to_bytes(&self) -> Vec<u8> {
        let sec_bytes: usize = self.sections.iter().map(|s| 5 + s.data.len()).sum();
        let man_bytes = self.manifest_text.as_ref().map_or(0, String::len);
        let mut w = BinW::new(128 + man_bytes + self.files.len() * 64 + sec_bytes);
        w.0.extend_from_slice(CPACK_MAGIC);
        w.u8(self.kind as u8);
        w.bytes(self.target.as_bytes());
        w.u64(self.compiler_id);
        match &self.manifest_text {
            Some(t) => {
                w.u8(1);
                w.bytes(t.as_bytes());
            }
            None => w.u8(0),
        }
        w.u32(self.files.len() as u32);
        for f in &self.files {
            w.stamp(f);
        }
        w.u32(self.sections.len() as u32);
        for s in &self.sections {
            w.u8(s.tag);
            w.bytes(&s.data);
        }
        w.0
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < CPACK_MAGIC.len() || &bytes[..CPACK_MAGIC.len()] != CPACK_MAGIC {
            return Err("invalid .cpack magic header (expected CCPK v1)".into());
        }
        let mut r = BinR(bytes, CPACK_MAGIC.len());
        let kind = PackKind::from_u8(r.u8()?)?;
        let target = r.string()?;
        let compiler_id = r.u64()?;
        let manifest_text = match r.u8()? {
            0 => None,
            1 => Some(r.string()?),
            _ => return Err("invalid manifest tag in .cpack".into()),
        };
        let n_files = r.u32()? as usize;
        let mut files = Vec::with_capacity(n_files);
        for _ in 0..n_files {
            files.push(r.stamp()?);
        }
        let n_sec = r.u32()? as usize;
        let mut sections = Vec::with_capacity(n_sec);
        for _ in 0..n_sec {
            let tag = r.u8()?;
            let data = r.bytes()?.to_vec();
            sections.push(PackSection { tag, data });
        }
        Ok(Self { kind, target, compiler_id, manifest_text, files, sections })
    }

    /// Fast header-only parser extracting the embedded `concorde-lib 1` manifest without allocating payload sections.
    pub fn parse_manifest_bytes(bytes: &[u8]) -> Result<crate::libs::Manifest, String> {
        if bytes.len() < CPACK_MAGIC.len() || &bytes[..CPACK_MAGIC.len()] != CPACK_MAGIC {
            return Err("invalid .cpack magic header".into());
        }
        let mut r = BinR(bytes, CPACK_MAGIC.len());
        let _kind = PackKind::from_u8(r.u8()?)?;
        let _target = r.string()?;
        let _compiler_id = r.u64()?;
        match r.u8()? {
            1 => {
                let text = r.string()?;
                crate::libs::Manifest::parse(&text)
            }
            0 => Err(".cpack container does not embed a library manifest (is it a std pack?)".into()),
            _ => Err("invalid manifest tag in .cpack".into()),
        }
    }

    pub fn read_manifest_only(path: &Path) -> Result<crate::libs::Manifest, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::parse_manifest_bytes(&bytes)
    }

    pub fn write_atomic(&self, path: &Path) -> Result<(), String> {
        write_atomic(path, &self.to_bytes())
    }

    pub fn read(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::from_bytes(&bytes)
    }

    /// Reads only `(kind, target, compiler_id)` from the leading header of a `.cpack` file (<= 256 B) without
    /// loading or deserializing thousands of `FileStamp`s.
    pub fn read_header_only(path: &Path) -> Result<(PackKind, String, u64), String> {
        use std::io::Read;
        let mut f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut buf = [0u8; 256];
        let n = f.read(&mut buf).map_err(|e| format!("{}: {e}", path.display()))?;
        let bytes = &buf[..n];
        if bytes.len() < CPACK_MAGIC.len() || &bytes[..CPACK_MAGIC.len()] != CPACK_MAGIC {
            return Err("invalid .cpack magic header".into());
        }
        let mut r = BinR(bytes, CPACK_MAGIC.len());
        let kind = PackKind::from_u8(r.u8()?)?;
        let target = r.string()?;
        let compiler_id = r.u64()?;
        Ok((kind, target, compiler_id))
    }

    pub fn verify_files(&self) -> bool {
        diff_stamps_parallel(&self.files).is_empty()
    }
}

/// Default `.cpack` cache location for `target` (`$CONCORDE_CACHE_DIR` -> `$HOME/.cache/concorde/packs` -> temp dir).
pub fn default_std_pack_path(target: TargetSpec) -> PathBuf {
    let base = std::env::var_os("CONCORDE_CACHE_DIR")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache").join("concorde").join("packs")))
        .unwrap_or_else(|| std::env::temp_dir().join("concorde-packs"));
    base.join(target.triple).join("std.cpack")
}

/// Resolves the active `std` pack path when `--std-pack <path>` or `--precompiled-std` is set and the pack exists.
pub fn resolve_std_pack(cfg: &Cfg) -> Option<PathBuf> {
    if let Some(p) = &cfg.std_pack {
        let pb = PathBuf::from(p);
        return pb.is_file().then_some(pb);
    }
    if cfg.precompiled_std {
        let pb = default_std_pack_path(cfg.target);
        return pb.is_file().then_some(pb);
    }
    None
}

fn collect_rs_files_under(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut dirs = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        if let Ok(ft) = entry.file_type() {
            if ft.is_dir() {
                if !matches!(entry.file_name().to_str(), Some("tests" | "benches" | "target" | ".git")) {
                    dirs.push(p);
                }
            } else if ft.is_file() && p.extension().is_some_and(|e| e == "rs") {
                out.push(p);
            }
        }
    }
    dirs.sort();
    for d in dirs {
        collect_rs_files_under(&d, out);
    }
}

/// Whether `CONCORDE_NO_STD_PACK=1` explicitly disables auto-shared Cargo `std.cpack` caching.
pub fn no_std_pack_env() -> bool {
    std::env::var_os("CONCORDE_NO_STD_PACK").as_deref() == Some(std::ffi::OsStr::new("1"))
}

/// True iff `lib_dir` points to an installed immutable rustup/sysroot `rust-src` library tree (never matching
/// workspace or temporary test directories).
fn is_installed_sysroot_library(lib_dir: &Path) -> bool {
    let s = lib_dir.to_string_lossy();
    s.contains("rustlib/src/rust/library") || s.contains(".rustup/toolchains/")
}

/// True iff `path` was modified within the last `max_age_secs` seconds (same active Cargo build session).
fn is_fresh_within_secs(path: &Path, max_age_secs: u64) -> bool {
    let Ok(meta) = std::fs::metadata(path) else { return false };
    let Ok(mtime) = meta.modified() else { return false };
    std::time::SystemTime::now()
        .duration_since(mtime)
        .is_ok_and(|d| d.as_secs() <= max_age_secs)
}

/// Loads and verifies a `.cpack` `std` prefix snapshot at `pack_path` using zero-copy `mmap` (`<pack>.front`,
/// `0.11 ms`) + parallel `stat()` stamp validation (`< 0.5 ms`). Returns `None` if absent, corrupt, or stale.
fn try_load_verified_std_pack(
    pack_path: &Path,
    target: TargetSpec,
    opts: &concorde_front::Options,
    require_exact_lazy: bool,
) -> Option<concorde_front::FrontSnapshot> {
    if !pack_path.is_file() {
        return None;
    }
    let sidecar = front_sidecar_path(pack_path);
    // Fast path for concurrent Cargo `build_script_build` waves sharing an auto-generated `.concorde-std-<fp>.cpack`
    // against an installed rustup sysroot: `<fp>` already hashes `compiler_exe_id` + `std_sysroot_source_hash` + flags,
    // so skip deserializing & calling `stat()` on ~2,000 sysroot files per process when freshly verified within 5 min.
    if require_exact_lazy
        && sidecar.is_file()
        && is_installed_sysroot_library(&opts.library)
        && is_fresh_within_secs(pack_path, 300)
        && let Ok((kind, pack_target, cid)) = PackFile::read_header_only(pack_path)
    {
        if kind != PackKind::Std || pack_target != target.triple || cid != compiler_exe_id() {
            return None;
        }
        let snap = concorde_front::FrontSnapshot::load_trusted(&sidecar).ok()?;
        if !snap.verify_prefix_header(opts) || snap.header.lazy_std_bodies != opts.lazy_std_bodies {
            return None;
        }
        return Some(snap);
    }
    let pack = PackFile::read(pack_path).ok()?;
    if pack.kind != PackKind::Std || pack.target != target.triple || pack.compiler_id != compiler_exe_id() {
        return None;
    }
    if !pack.verify_files() {
        return None;
    }
    let snap = if sidecar.is_file() {
        concorde_front::FrontSnapshot::load_trusted(&sidecar).ok()?
    } else {
        let sec = pack.sections.into_iter().find(|s| s.tag == SECTION_FRONT_SNAPSHOT)?;
        concorde_front::FrontSnapshot::from_owned_bytes_trusted(sec.data).ok()?
    };
    if !snap.verify_prefix_header(opts) {
        return None;
    }
    if require_exact_lazy && snap.header.lazy_std_bodies != opts.lazy_std_bodies {
        return None;
    }
    Some(snap)
}

/// Captures a `std` `FrontSnapshot` for `std_opts` and publishes `<out_path>.front` atomically FIRST, followed by
/// `<out_path>` (`.cpack`) atomically SECOND so no concurrent lock-free reader can observe `.cpack` without its
/// matching `.front` sidecar. When `skip_file_stamps` is true (auto-shared Cargo packs on installed rustup sysroots,
/// whose filename fingerprint already hashes `compiler_exe_id + std_sysroot_source_hash`), skips walking/hashing all
/// ~2,000 sysroot `.rs` files inside the serialized `FileLock` window.
fn build_std_pack_atomic_with(
    std_opts: &concorde_front::Options,
    out_path: &Path,
    skip_file_stamps: bool,
) -> Result<(concorde_front::FrontSnapshot, usize), String> {
    let (stamps, snap) = if skip_file_stamps {
        (Vec::new(), concorde_front::FrontSnapshot::capture_prefix(std_opts)?)
    } else {
        let mut files = Vec::with_capacity(2048);
        collect_rs_files_under(&std_opts.library, &mut files);
        files.sort();
        if files.is_empty() {
            return Err(format!("no Rust sources found under sysroot library directory `{}`", std_opts.library.display()));
        }
        let (stamps_r, snap_r) = std::thread::scope(|s| {
            let h_stamps = s.spawn(|| stamp_files_parallel(&files));
            let snap = concorde_front::FrontSnapshot::capture_prefix(std_opts);
            let stamps = h_stamps.join().unwrap_or_else(|_| Err("stamp thread panicked".into()));
            (stamps, snap)
        });
        (stamps_r?, snap_r?)
    };
    let sidecar = front_sidecar_path(out_path);
    if let Some(parent) = sidecar.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    snap.save(&sidecar)?;
    let pack = PackFile {
        kind: PackKind::Std,
        target: std_opts.target.triple.to_string(),
        compiler_id: compiler_exe_id(),
        manifest_text: None,
        files: stamps,
        sections: Vec::new(),
    };
    let n_files = pack.files.len();
    pack.write_atomic(out_path)?;
    Ok((snap, n_files))
}

fn build_std_pack_atomic(
    std_opts: &concorde_front::Options,
    out_path: &Path,
) -> Result<(concorde_front::FrontSnapshot, usize), String> {
    build_std_pack_atomic_with(std_opts, out_path, false)
}

/// Temporarily raises `Capabilities::global().cpu_threads` while this single process holds the exclusive `std.cpack`
/// build `FileLock` (peer Cargo workers sleep at 0% CPU), restoring the previous concurrency cap unconditionally on
/// exit so downstream `tables`/`check`/`lower` still respect Cargo's per-worker cap.
struct RestoreCapsGuard(concorde_cpu::Capabilities);

impl Drop for RestoreCapsGuard {
    fn drop(&mut self) {
        concorde_cpu::Capabilities::set_global(self.0);
    }
}

/// Thread count for the single serialized worker holding the `std.cpack` build lock: when the user did not pin
/// `--threads`/`CONCORDE_THREADS`/`CONCORDE_UNITS`, peer Cargo workers are sleeping on `flock(LOCK_EX)` at 0% CPU so
/// the single builder can use full host parallelism to finish cold `std` capture in ~180 ms instead of ~1.2 s!
fn std_pack_builder_threads(cfg_threads: usize) -> usize {
    if std::env::var_os("CONCORDE_THREADS").is_some() || std::env::var_os("CONCORDE_UNITS").is_some() {
        return cfg_threads.max(1);
    }
    let hw = std::thread::available_parallelism().map_or(cfg_threads.max(1), std::num::NonZeroUsize::get);
    let ideal = if hw <= 4 {
        hw
    } else if hw < 8 {
        hw - 1
    } else {
        hw.saturating_sub(2).clamp(1, 16)
    };
    ideal.max(cfg_threads.max(1))
}

/// Sysroot crate names that must never auto-load the host sysroot `std.cpack` when compiled directly or overridden
/// via `--extern` / workspace libraries (e.g. `rustc-main` linking its own `library/proc_macro`).
const SYSROOT_CRATES: &[&str] = &[
    "core",
    "alloc",
    "std",
    "proc_macro",
    "test",
    "compiler_builtins",
    "std_detect",
    "panic_unwind",
    "panic_abort",
    "unwind",
    "profiler_builtins",
    "rustc_std_workspace_core",
    "rustc_std_workspace_alloc",
    "rustc_std_workspace_std",
    "sysroot",
];

pub(crate) fn is_sysroot_crate_name(name: &str) -> bool {
    SYSROOT_CRATES.contains(&name)
}

fn has_no_core_attr(src: &str) -> bool {
    crate::rustc::inner_attrs(src).iter().any(|attr| {
        let a = attr.trim();
        a == "no_core"
            || a.strip_prefix("cfg_attr")
                .is_some_and(|rest| rest.trim_start().starts_with('(') && rest.contains("no_core"))
    })
}

pub(crate) fn has_rustc_bootstrap_cfg(cfgs: &[String]) -> bool {
    cfgs.iter().any(|c| c == "rustc_bootstrap" || c.starts_with("rustc_bootstrap="))
}

/// Whether `cfg` is a Cargo host build script (`build_script_*` / `build-script-*`, even if threads were pinned).
pub(crate) fn is_cargo_build_script_cfg(cfg: &Cfg) -> bool {
    if cfg.build_script {
        return true;
    }
    let under_cargo = std::env::var_os("CARGO_MAKEFLAGS").is_some() || std::env::var_os("CARGO_PKG_NAME").is_some();
    under_cargo
        && cfg
            .crate_name
            .as_deref()
            .is_some_and(|n| n.starts_with("build_script_") || n.starts_with("build-script-"))
}

/// Reason why auto-shared `concorde cargo` `std.cpack` must be skipped for `(cfg, opts)`, or `None` when eligible
/// (explicit `--std-pack` / `--precompiled-std` is handled before this check and always honored).
fn skip_auto_std_pack_reason(cfg: &Cfg, opts: &concorde_front::Options) -> Option<&'static str> {
    if no_std_pack_env() {
        return Some("CONCORDE_NO_STD_PACK=1");
    }
    if cfg.target.no_std_only {
        return Some("no_std_only target");
    }
    if cfg.pm_host {
        return Some("pm_host");
    }
    if opts.proc_macro {
        return Some("proc_macro");
    }
    if cfg.crate_name.as_deref().is_some_and(is_sysroot_crate_name)
        || opts.user.as_ref().is_some_and(|u| is_sysroot_crate_name(&u.name))
    {
        return Some("sysroot crate");
    }
    if cfg.externs.iter().any(|(name, path)| path.is_some() && is_sysroot_crate_name(name)) {
        return Some("extern sysroot override");
    }
    if opts.libs.iter().any(|l| is_sysroot_crate_name(&l.krate.name)) {
        return Some("sysroot lib in graph");
    }
    if cfg.user_src.as_deref().is_some_and(has_no_core_attr) {
        return Some("no_core");
    }
    // Host Cargo build scripts (`build_script_*`) always compile against the unmodified host rustup sysroot `std`
    // even when Cargo forwards workspace `RUSTFLAGS` (`-Z force-unstable-if-unmarked` / `--cfg rustc_bootstrap`,
    // neither of which alters `FrontSnapshot`'s `std` prefix crates). Non-build-script crates keep the strict guard.
    if !is_cargo_build_script_cfg(cfg) {
        if cfg.force_unstable_if_unmarked {
            return Some("force-unstable-if-unmarked");
        }
        if has_rustc_bootstrap_cfg(&cfg.cfgs)
            || opts.libs.iter().any(|l| has_rustc_bootstrap_cfg(&l.krate.cfgs))
        {
            return Some("rustc_bootstrap");
        }
    }
    None
}

/// Whether auto-shared `concorde cargo` `std.cpack` must be skipped for `(cfg, opts)` (explicit `--std-pack` /
/// `--precompiled-std` is handled before this check and always honored).
#[cfg(test)]
pub fn should_skip_auto_std_pack(cfg: &Cfg, opts: &concorde_front::Options) -> bool {
    skip_auto_std_pack_reason(cfg, opts).is_some()
}

/// Loads or lazily builds (with exclusive `flock` + double-checked locking + atomic `.front`/`.cpack` publish) the
/// shared `concorde cargo` `std.cpack` inside `dir` (`<dir>/.concorde-std-<fp>.cpack`).
///
/// Strictly scoped to Cargo target directories (never runs on cold standalone `concorde build`/`check` compiles), skips
/// sysroot/bootstrap builds (`rustc-main` / `library/proc_macro` / `#![no_core]`), and honors `CONCORDE_NO_STD_PACK=1`.
pub fn load_or_build_cargo_std_pack_in(
    dir: &Path,
    cfg: &Cfg,
    opts: &concorde_front::Options,
) -> Option<(concorde_front::FrontSnapshot, PathBuf)> {
    let debug = cfg.timings || std::env::var_os("CONCORDE_STD_PACK_DEBUG").is_some();
    if let Some(reason) = skip_auto_std_pack_reason(cfg, opts) {
        if debug {
            eprintln!("[std-pack] skip ({reason}) for {:?}", cfg.crate_name);
        }
        return None;
    }
    let fp = std_pack_fingerprint(
        opts.target,
        &opts.library,
        opts.lazy_std_bodies,
        opts.test,
        opts.proc_macro,
        opts.lazy,
        opts.std_tier,
    );
    let pack_path = cargo_std_pack_path(dir, fp);
    // 1. Lock-free warm fast path (`< 0.5 ms` stat + `0.11 ms` zero-copy mmap).
    if let Some(snap) = try_load_verified_std_pack(&pack_path, cfg.target, opts, true) {
        crate::store::touch_mtime(&pack_path);
        crate::store::touch_mtime(&front_sidecar_path(&pack_path));
        if debug {
            eprintln!("[std-pack] hit (lock-free) {}", pack_path.display());
        }
        return Some((snap, pack_path));
    }
    // 2. Cold or stale miss: acquire per-pack lock without ever creating an AB-BA deadlock with `concorde-gpu.lock`.
    //    - When `CONCORDE_DEFER_GPU_LOCK=1` and `opts.lazy_std_bodies` are both active (e.g. parallel Cargo `build.rs`
    //      waves), neither `boot` nor `capture_prefix` touches `concorde-gpu.lock`, so blocking `FileLock::acquire`
    //      cleanly serializes all peer workers behind one 16-thread builder.
    //    - Otherwise (`concorde_gpu::boot` may already hold `concorde-gpu.lock`, or `capture_prefix` may acquire it
    //      for GPU body parsing / prewarm), use non-blocking `FileLock::try_acquire`: a contended peer never blocks
    //      and falls back cleanly to a cold load while the winner publishes atomically for all subsequent crates.
    let lock_path = pack_path.with_extension("lock");
    let t_lock = std::time::Instant::now();
    let gpu_lock_free =
        opts.lazy_std_bodies && std::env::var_os("CONCORDE_DEFER_GPU_LOCK").is_some_and(|v| v == "1");
    let _guard = if gpu_lock_free {
        match FileLock::acquire(&lock_path) {
            Ok(g) => g,
            Err(e) => {
                if debug {
                    eprintln!("[std-pack] lock failed ({e}); falling back to cold std load");
                }
                return None;
            }
        }
    } else {
        match FileLock::try_acquire(&lock_path) {
            Ok(Some(g)) => g,
            Ok(None) => {
                if debug {
                    eprintln!("[std-pack] contended (non-blocking skip to avoid GPU lock AB-BA); cold std load");
                }
                return None;
            }
            Err(e) => {
                if debug {
                    eprintln!("[std-pack] try_lock failed ({e}); falling back to cold std load");
                }
                return None;
            }
        }
    };
    // 3. Double-check after acquiring lock (peer worker may have just finished publishing it).
    if let Some(snap) = try_load_verified_std_pack(&pack_path, cfg.target, opts, true) {
        if debug {
            eprintln!(
                "[std-pack] hit (after {:.1} ms lock wait) {}",
                t_lock.elapsed().as_secs_f64() * 1e3,
                pack_path.display()
            );
        }
        return Some((snap, pack_path));
    }
    // 4. Build ONCE and publish `.front` then `.cpack` atomically before releasing `flock`.
    let t_build = std::time::Instant::now();
    let mut std_opts = concorde_front::Options::new(&opts.library);
    std_opts.target = opts.target;
    std_opts.lazy = opts.lazy;
    std_opts.bodies = opts.bodies;
    std_opts.defer_body_paths = true;
    std_opts.lazy_std_bodies = opts.lazy_std_bodies;
    std_opts.test = opts.test;
    std_opts.proc_macro = opts.proc_macro;
    std_opts.std_tier = opts.std_tier;
    std_opts.threads = std_pack_builder_threads(cfg.threads);
    let prev_caps = concorde_cpu::Capabilities::global();
    let _caps_guard = if std_opts.threads > prev_caps.cpu_threads {
        let mut boosted = prev_caps;
        boosted.cpu_threads = std_opts.threads;
        concorde_cpu::Capabilities::set_global(boosted);
        Some(RestoreCapsGuard(prev_caps))
    } else {
        None
    };
    // Promote `shared_pool()` and `syn` onto P-cores (`Qos::UserInitiated`) immediately: Process #1 holds the
    // serialized `FileLock` while all peer `build.rs` processes sleep at 0% CPU, so running `capture_prefix` +
    // `encode_payload` in `Qos::Utility` (E-cores) would add ~150-200 ms of pure serialized wall time.
    concorde_cpu::note_boot_done();
    let skip_stamps = is_installed_sysroot_library(&std_opts.library);
    match build_std_pack_atomic_with(&std_opts, &pack_path, skip_stamps) {
        Ok((snap, _)) => {
            if debug {
                eprintln!(
                    "[std-pack] built in {:.1} ms ({} threads, skip_stamps={skip_stamps}) -> {}",
                    t_build.elapsed().as_secs_f64() * 1e3,
                    std_opts.threads,
                    pack_path.display()
                );
            }
            if let Some(store) = crate::store::Store::open_default().filter(|s| s.std_dir() == dir) {
                let front_path = front_sidecar_path(&pack_path);
                let sz = std::fs::metadata(&pack_path).map_or(0, |m| m.len())
                    + std::fs::metadata(&front_path).map_or(0, |m| m.len());
                if crate::store::non_world_max_entry_bytes().is_some_and(|cap| sz > cap) {
                    let _ = std::fs::remove_file(&pack_path);
                    let _ = std::fs::remove_file(&front_path);
                } else {
                    store.enforce_budget(&[&pack_path, &front_path]);
                }
            }
            Some((snap, pack_path))
        }
        Err(e) => {
            if debug {
                eprintln!("[std-pack] auto precompile failed ({e}); falling back to cold std load");
            }
            None
        }
    }
}

/// Infers Cargo's per-profile target directory (`<target-dir>/<profile>`) for a `RUSTC=concorde cargo build`
/// `build_script_*` compilation from its `--out-dir` (or `-o` parent, `<target-dir>/<profile>/build/<pkg>-<hash>`).
///
/// Strictly scoped to Cargo build scripts and stored inside Cargo's own `--target-dir` (wiped automatically on
/// every `rm -rf <target-dir>` / `cargo clean` — zero cross-run cache), letting concurrent `build.rs` waves share one
/// `std.cpack` within the active build even when invoked via `RUSTC=concorde cargo` instead of `concorde cargo`.
fn infer_cargo_build_script_pack_dir(cfg: &Cfg) -> Option<PathBuf> {
    if !is_cargo_build_script_cfg(cfg) {
        return None;
    }
    let out_dir = cfg
        .out_dir
        .as_deref()
        .filter(|s| !s.is_empty())
        .map(Path::new)
        .or_else(|| (!cfg.out.is_empty()).then(|| Path::new(&cfg.out).parent()).flatten())?;
    let build_dir = out_dir.parent()?;
    if build_dir.file_name().and_then(|n| n.to_str()) != Some("build") {
        return None;
    }
    let profile_dir = build_dir.parent()?;
    profile_dir.is_dir().then(|| profile_dir.to_path_buf())
}

/// Infers Cargo's per-profile target directory (`<target-dir>/<profile>`) for a regular Cargo crate (`check`, `build`,
/// `test`) under `RUSTC=concorde cargo ...` from `--out-dir` (`<target-dir>/<profile>/deps` or `<target-dir>/<profile>`
/// containing `deps/`). Returns `None` outside Cargo so standalone `concorde build`/`check` never touches any cache.
fn infer_cargo_deps_pack_dir(cfg: &Cfg, under_cargo: bool) -> Option<PathBuf> {
    if !under_cargo {
        return None;
    }
    let out_dir = cfg
        .out_dir
        .as_deref()
        .filter(|s| !s.is_empty())
        .map(Path::new)
        .or_else(|| (!cfg.out.is_empty()).then(|| Path::new(&cfg.out).parent()).flatten())?;
    if out_dir.file_name().and_then(|n| n.to_str()) == Some("deps") {
        let profile_dir = out_dir.parent()?;
        return profile_dir.is_dir().then(|| profile_dir.to_path_buf());
    }
    (out_dir.is_dir() && out_dir.join("deps").is_dir()).then(|| out_dir.to_path_buf())
}

/// Resolves the shared per-Cargo-target cache root (used by auto `std.cpack` and proc-macro host caching), strictly
/// scoped inside Cargo's active `<target-dir>` (wiped automatically by `cargo clean` / `rm -rf target`) and always
/// `None` on standalone `concorde build`/`check` invocations (zero cross-run cache).
pub(crate) fn cargo_cache_root(cfg: &Cfg) -> Option<PathBuf> {
    if let Some(v) = std::env::var_os("CONCORDE_CARGO_STD_PACK_DIR").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(v));
    }
    if let Some(d) = infer_cargo_build_script_pack_dir(cfg) {
        return Some(d);
    }
    let under_cargo = std::env::var_os("CARGO_MAKEFLAGS").is_some()
        || std::env::var_os("CARGO_PKG_NAME").is_some()
        || std::env::var_os("CARGO_PRIMARY_PACKAGE").is_some();
    infer_cargo_deps_pack_dir(cfg, under_cargo)
}

/// Loads and verifies a precompiled [`concorde_front::FrontSnapshot`] from:
/// 1. Explicit `--std-pack <path>` or `--precompiled-std`,
/// 2. Auto-shared `concorde cargo` cache (`CONCORDE_CARGO_STD_PACK_DIR`, disabled by `CONCORDE_NO_STD_PACK=1`), or
/// 3. Cargo's own active `<target-dir>/<profile>` directory under `RUSTC=concorde cargo` (`build_script_*` and
///    `deps/` waves; zero cross-run cache, wiped with `--target-dir`).
///
/// Cold standalone `concorde build` / `concorde check` never set `CONCORDE_CARGO_STD_PACK_DIR` or Cargo env vars
/// and return `None` in 0 ns with zero filesystem touches.
#[cfg(test)]
pub fn load_front_snapshot_for(
    cfg: &Cfg,
    opts: &concorde_front::Options,
) -> Option<(concorde_front::FrontSnapshot, PathBuf)> {
    load_front_snapshot_with_prefix(cfg, opts, None).map(|(s, p, _)| (s, p))
}

fn std_type_world_ctx(opts: &concorde_front::Options) -> crate::store::TypeWorldCtx {
    let front_key = crate::store::std_world_key(opts).as_front_key();
    let fp = u64::from_le_bytes(front_key.0[..8].try_into().unwrap());
    crate::store::TypeWorldCtx {
        front_key,
        prefix_lib_count: 0,
        crates: vec![concorde_check::inc_pack::CrateStamp {
            krate: 0,
            name: "std".into(),
            edition: 2021,
            fingerprint: fp,
        }],
    }
}

/// Loads (or lazily captures + atomically publishes into `~/.concorde/store/world/v1/*.ccw`) a precompiled
/// [`concorde_front::FrontSnapshot`] for `std` or `std + opts.libs[0..prefix.len]` (`P1-1A` Phase 2/3), returning
/// an optional [`crate::store::TypeWorldCtx`] for zero-copy `.cctw` mounting in `back()`.
///
/// Cold standalone `concorde build` / `concorde check` without `CONCORDE_STORE_DIR` or Cargo env vars return `None`
/// in 0 ns with zero filesystem touches.
pub(crate) fn load_front_snapshot_with_prefix(
    cfg: &Cfg,
    opts: &concorde_front::Options,
    prefix: Option<&crate::store::ImmutablePrefix>,
) -> Option<(concorde_front::FrontSnapshot, PathBuf, Option<crate::store::TypeWorldCtx>)> {
    if cfg.std_pack.is_some() || cfg.precompiled_std {
        let pack_path = resolve_std_pack(cfg)?;
        let snap = try_load_verified_std_pack(&pack_path, cfg.target, opts, false)?;
        return Some((snap, pack_path, None));
    }
    if no_std_pack_env() {
        return None;
    }
    // P1-1A: When running under Cargo (or with an explicit `CONCORDE_STORE_DIR`), prefer the global
    // content-addressed store (`~/.concorde/store`, bypassed by `CONCORDE_NO_STORE=1`) — checking
    // full `std + immutable registry` `.ccw` prefix images first, then `std` `.ccw` / `.cpack`.
    let explicit_store_dir = std::env::var_os("CONCORDE_STORE_DIR").filter(|s| !s.is_empty());
    let cargo_dir = cargo_cache_root(cfg);
    if (explicit_store_dir.is_some() || cargo_dir.is_some())
        && let Some(store) = crate::store::Store::open_default()
    {
        let allow_tw = skip_auto_std_pack_reason(cfg, opts).is_none();
        if skip_auto_std_pack_reason(cfg, opts).is_none() {
            if !is_cargo_build_script_cfg(cfg)
                && let Some(pref) = prefix
                && pref.len > 0
                && let Some(hit) = load_or_capture_registry_prefix(&store, cfg, opts, pref)
            {
                return Some(hit);
            }
            if let Some((snap, path)) = crate::store::try_mount_std_world(&store, opts) {
                let tw = allow_tw.then(|| std_type_world_ctx(opts));
                return Some((snap, path, tw));
            }
        }
        if let Some((snap, path)) = load_or_build_cargo_std_pack_in(&store.std_dir(), cfg, opts) {
            let tw = allow_tw.then(|| std_type_world_ctx(opts));
            return Some((snap, path, tw));
        }
    }
    let dir = cargo_dir?;
    load_or_build_cargo_std_pack_in(&dir, cfg, opts).map(|(s, p)| (s, p, None))
}

fn load_or_capture_registry_prefix(
    store: &crate::store::Store,
    cfg: &Cfg,
    opts: &concorde_front::Options,
    pref: &crate::store::ImmutablePrefix,
) -> Option<(concorde_front::FrontSnapshot, PathBuf, Option<crate::store::TypeWorldCtx>)> {
    let debug = cfg.timings || std::env::var_os("CONCORDE_STORE_DEBUG").is_some();
    let ws = store.front_world_store();
    let key = crate::store::registry_prefix_world_key(opts, &pref.crate_keys);
    let ccw_path = ws.image_path(&key);
    let make_tw_ctx = || {
        let mut crates = Vec::with_capacity(pref.len);
        for (i, (lib, ck)) in opts.libs[..pref.len].iter().zip(&pref.crate_keys).enumerate() {
            crates.push(concorde_check::inc_pack::CrateStamp {
                krate: i as u32,
                name: lib.krate.name.clone(),
                edition: lib.krate.edition,
                fingerprint: u64::from_le_bytes(ck.0[..8].try_into().unwrap()),
            });
        }
        crate::store::TypeWorldCtx { front_key: key, prefix_lib_count: pref.len, crates }
    };

    // 1. Lock-free zero-copy mmap warm hit (`< 0.15 ms`).
    if let Ok(Some((snap, _mapped))) = ws.try_mount_prefix(&key, opts, pref.len) {
        crate::store::touch_mtime(&ccw_path);
        if debug {
            eprintln!("[world-store] HIT {} ({} registry crates)", ccw_path.display(), pref.len);
        }
        return Some((snap, ccw_path, Some(make_tw_ctx())));
    }

    // 2. Cold miss: reuse cached `std` base snapshot so `std` is never re-parsed.
    let base_snap = crate::store::try_mount_std_world(store, opts)
        .or_else(|| load_or_build_cargo_std_pack_in(&store.std_dir(), cfg, opts))
        .map(|(s, _)| s);

    // Non-blocking lock prevents concurrent duplicate captures AND makes AB-BA deadlock with `concorde-gpu.lock`
    // mathematically impossible; a contended peer falls back cleanly to `std`.
    let lock_path = ccw_path.with_extension("lock");
    let Ok(Some(_guard)) = FileLock::try_acquire(&lock_path) else {
        return None;
    };
    if let Ok(Some((snap, _mapped))) = ws.try_mount_prefix(&key, opts, pref.len) {
        if debug {
            eprintln!("[world-store] HIT (post-lock) {} ({} registry crates)", ccw_path.display(), pref.len);
        }
        return Some((snap, ccw_path, Some(make_tw_ctx())));
    }

    let t_cap = std::time::Instant::now();
    let mut prefix_opts = concorde_front::Options::new(&opts.library);
    prefix_opts.target = opts.target;
    prefix_opts.std_tier = opts.std_tier;
    prefix_opts.lazy = opts.lazy;
    prefix_opts.bodies = opts.bodies;
    prefix_opts.defer_body_paths = true;
    prefix_opts.lazy_std_bodies = opts.lazy_std_bodies;
    prefix_opts.test = opts.test;
    prefix_opts.proc_macro = opts.proc_macro;
    prefix_opts.threads = opts.threads;
    prefix_opts.max_rounds = opts.max_rounds;
    prefix_opts.libs = opts.libs[..pref.len].to_vec();
    prefix_opts.libs_given = opts.libs_given[..pref.len.min(opts.libs_given.len())].to_vec();
    prefix_opts.pm = opts.pm.as_ref().map(|p| concorde_expand::procmacro::PmSetup {
        host: p.host.clone(),
        crates: p.crates.iter().filter(|(i, _)| *i < pref.len).cloned().collect(),
    });

    match ws.capture_and_store_registry_prefix(&key, base_snap.as_ref(), &prefix_opts) {
        Ok((snap, _mapped)) => {
            if debug {
                eprintln!(
                    "[world-store] BUILT {} ({} registry crates) in {:.1} ms",
                    ccw_path.display(),
                    pref.len,
                    t_cap.elapsed().as_secs_f64() * 1e3
                );
            }
            store.enforce_budget(&[&ccw_path]);
            Some((snap, ccw_path, Some(make_tw_ctx())))
        }
        Err(e) => {
            if debug {
                eprintln!("[world-store] capture failed ({e}); falling back to std prefix");
            }
            None
        }
    }
}

/// `concorde precompile-std [--target <triple>] [--out <path> | -o <path>] [--sysroot <dir>]`:
/// captures a real [`concorde_front::FrontSnapshot`] of the 21-crate `std` graph, writes the zero-copy `mmap`
/// sidecar (`<out>.front`), and atomically writes the compact `std.cpack` metadata + file-stamp container.
pub fn run_precompile_std(cfg: &Cfg, out_override: Option<&str>) -> Result<(PathBuf, usize), String> {
    let (lib_dir, _) = crate::sysroot::library_paths(cfg.sysroot.as_deref())?;
    let mut opts = concorde_front::Options::new(&lib_dir);
    opts.target = cfg.target;
    opts.lazy = false;
    opts.bodies = true;
    opts.defer_body_paths = true;
    opts.lazy_std_bodies = std::env::var_os("CONCORDE_LAZY_STD_BODIES").is_none_or(|v| v != "0");
    opts.test = false;
    opts.proc_macro = false;
    opts.threads = cfg.threads;

    let out_path = out_override.map(PathBuf::from).unwrap_or_else(|| default_std_pack_path(cfg.target));
    let (_, n_files) = build_std_pack_atomic(&opts, &out_path)?;
    Ok((out_path, n_files))
}

/// `concorde precompile <lib.rs> [--crate-type lib] [-o <path.cpack> | --out <path.cpack>] [OPTIONS]`:
/// walks all module and `include!` / `include_str!` / `include_bytes!` files of `<lib.rs>`, stamps them in parallel,
/// optionally writes a zero-copy `mmap` [`concorde_front::FrontSnapshot`] sidecar (`<out>.front`), and atomically
/// writes a compact `.cpack` manifest + file-stamp container (`PackFile::read_manifest_only` stays `< 2 KiB`!).
pub fn run_precompile_lib_ext(
    cfg: &Cfg,
    out_override: Option<&str>,
    embed_snapshot: bool,
) -> Result<(PathBuf, usize), String> {
    let root = std::fs::canonicalize(&cfg.file).map_err(|e| format!("{}: {e}", cfg.file))?;
    let src = std::fs::read_to_string(&root).map_err(|e| format!("{}: {e}", root.display()))?;
    let ty = crate::libs::crate_type(&src, cfg.crate_type.as_deref());
    let (manifest, mut src_files, data_files) =
        crate::libs::manifest_of_src_with_files(cfg, &ty, &root, &src, cfg.test.is_some())?;
    src_files.extend(data_files);
    src_files.sort();
    src_files.dedup();
    let stamps = stamp_files_parallel(&src_files)?;
    let out_path = match out_override {
        Some(p) => PathBuf::from(p),
        None => {
            let fname = format!("lib{}.cpack", manifest.name);
            match &cfg.out_dir {
                Some(d) => Path::new(d).join(fname),
                None => PathBuf::from(fname),
            }
        }
    };
    if embed_snapshot {
        let (lib_dir, _) = crate::sysroot::library_paths(cfg.sysroot.as_deref())?;
        let graph = crate::libs::graph(&root, Some(&src), cfg)?;
        let mut opts = concorde_front::Options::new(&lib_dir);
        opts.target = cfg.target;
        opts.lazy = false;
        opts.bodies = true;
        opts.defer_body_paths = true;
        opts.lazy_std_bodies = std::env::var_os("CONCORDE_LAZY_STD_BODIES").is_none_or(|v| v != "0");
        opts.threads = cfg.threads;
        for (m, deps) in graph.libs.iter().zip(&graph.deps) {
            opts.libs.push(concorde_load::LibCrate {
                krate: concorde_load::UserCrate {
                    name: m.name.clone(),
                    root: m.root.clone(),
                    edition: m.edition,
                    debug: false,
                    features: vec![],
                    cfgs: m.cfgs.clone(),
                },
                externs: deps.clone(),
                env: m.env.clone(),
            });
            opts.libs_given.push(m.given.clone());
        }
        opts.libs.push(concorde_load::LibCrate {
            krate: concorde_load::UserCrate {
                name: manifest.name.clone(),
                root: manifest.root.clone(),
                edition: manifest.edition,
                debug: false,
                features: vec![],
                cfgs: manifest.cfgs.clone(),
            },
            externs: graph.user,
            env: manifest.env.clone(),
        });
        opts.libs_given.push(manifest.given.clone());
        let snap = concorde_front::FrontSnapshot::capture_prefix(&opts)?;
        let sidecar = front_sidecar_path(&out_path);
        if let Some(parent) = sidecar.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        }
        snap.save(&sidecar)?;
    }
    let pack = PackFile {
        kind: PackKind::Library,
        target: cfg.target.triple.to_string(),
        compiler_id: compiler_exe_id(),
        manifest_text: Some(manifest.to_text()),
        files: stamps,
        sections: Vec::new(),
    };
    pack.write_atomic(&out_path)?;
    Ok((out_path, pack.files.len()))
}

#[cfg(test)]
#[cfg(test)]
pub fn run_precompile_lib(cfg: &Cfg, out_override: Option<&str>) -> Result<(PathBuf, usize), String> {
    run_precompile_lib_ext(cfg, out_override, false)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let d = std::env::temp_dir().join(format!("concorde-inc-{tag}-{}-{seq}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn content_hash_and_parallel_stamping_detect_edits_and_tolerate_touch() {
        assert_eq!(hash_bytes_128(b"hello world"), hash_bytes_128(b"hello world"));
        assert_ne!(hash_bytes_128(b"hello world"), hash_bytes_128(b"hello worlD"));
        assert_ne!(hash_bytes_128(b""), hash_bytes_128(b"\0"));

        let dir = temp_dir("stamps");
        // Create 20 files to exercise the parallel shared_pool path (`>= 16`).
        let mut paths = Vec::new();
        for i in 0..20 {
            let p = dir.join(format!("f{i:02}.rs"));
            std::fs::write(&p, format!("pub fn f{i}() -> u32 {{ {i} }}\n")).unwrap();
            paths.push(p);
        }
        let mut stamps = stamp_files_parallel(&paths).unwrap();
        assert_eq!(stamps.len(), 20);
        assert!(diff_stamps_parallel(&stamps).is_empty());

        // Simulate `touch` (different mtime_ns, identical content & len) -> UnchangedContent (NOT a miss).
        stamps[3].mtime_ns -= 5_000_000_000;
        assert_eq!(stamps[3].check_disk(), StampCheck::UnchangedContent);
        assert!(diff_stamps_parallel(&stamps).is_empty());

        // Edit one file in place (same byte length!) -> Modified (invalidated).
        std::fs::write(&paths[7], "pub fn f7() -> u32 { 9 }\n").unwrap();
        assert_eq!(stamps[7].check_disk(), StampCheck::Modified);
        assert_eq!(diff_stamps_parallel(&stamps), vec![paths[7].clone()]);

        // Remove another file -> Missing (invalidated).
        std::fs::remove_file(&paths[12]).unwrap();
        assert_eq!(stamps[12].check_disk(), StampCheck::Missing);
        assert_eq!(diff_stamps_parallel(&stamps), vec![paths[7].clone(), paths[12].clone()]);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn incremental_session_noop_hit_and_invalidation() {
        let dir = temp_dir("session");
        let inc_dir = dir.join("concorde-inc");
        let src = dir.join("main.rs");
        let bin = dir.join("app");
        std::fs::write(&src, "fn main() { println!(\"v1\"); }\n").unwrap();
        std::fs::write(&bin, b"\xcf\xfa\xed\xfe_fake_macho_binary").unwrap();

        let mut cfg = Cfg {
            file: src.to_string_lossy().into_owned(),
            out: bin.to_string_lossy().into_owned(),
            edition: 2021,
            incremental: Some(inc_dir.clone()),
            ..Default::default()
        };

        // Before first record -> miss.
        assert!(try_noop(&cfg).is_none());

        // Record successful build -> immediate No-Op hit.
        let sp = record_success(&cfg, std::slice::from_ref(&src), std::slice::from_ref(&src)).unwrap();
        assert!(sp.is_file());
        assert_eq!(try_noop(&cfg), Some(vec![src.clone()]));

        // Flag change invalidates BuildKey immediately (`--superopt`, `--merge-rodata`, `--compact-eh`, `-O2`, `-C strip`).
        let k0 = build_key(&cfg);
        cfg.superopt = true;
        assert_ne!(build_key(&cfg), k0);
        assert!(try_noop(&cfg).is_none());
        cfg.superopt = false;
        cfg.merge_rodata = true;
        assert_ne!(build_key(&cfg), k0);
        cfg.merge_rodata = false;
        cfg.compact_eh = true;
        assert_ne!(build_key(&cfg), k0);
        cfg.compact_eh = false;
        cfg.strip_mode = StripMode::Symbols;
        assert_ne!(build_key(&cfg), k0);
        cfg.strip_mode = StripMode::Auto;
        cfg.debuginfo = 2;
        assert_ne!(build_key(&cfg), k0);
        cfg.debuginfo = 0;
        cfg.strip_syms = true;
        assert_ne!(build_key(&cfg), k0);
        cfg.strip_syms = false;
        cfg.strip_mode = StripMode::Symbols;
        cfg.strip_mode = StripMode::Auto;
        assert_eq!(try_noop(&cfg), Some(vec![src.clone()]));

        // Editing the source invalidates No-Op.
        std::fs::write(&src, "fn main() { println!(\"v2\"); }\n").unwrap();
        assert!(try_noop(&cfg).is_none());

        // Restore source -> No-Op hit again; deleting output binary -> miss.
        std::fs::write(&src, "fn main() { println!(\"v1\"); }\n").unwrap();
        assert_eq!(try_noop(&cfg), Some(vec![src.clone()]));
        std::fs::remove_file(&bin).unwrap();
        assert!(try_noop(&cfg).is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cpack_roundtrip_and_precompile_lib_embed_manifest() {
        let dir = temp_dir("cpack");
        let lib_rs = dir.join("lib.rs");
        let sub_rs = dir.join("helper.rs");
        std::fs::write(&sub_rs, "pub fn answer() -> u32 { 42 }\n").unwrap();
        std::fs::write(&lib_rs, "mod helper;\npub fn run() -> u32 { helper::answer() }\n").unwrap();

        let pack_out = dir.join("libdemo.cpack");
        let cfg = Cfg {
            file: lib_rs.to_string_lossy().into_owned(),
            edition: 2021,
            crate_name: Some("demo".into()),
            crate_type: Some("lib".into()),
            ..Default::default()
        };
        let (written, n_files) = run_precompile_lib(&cfg, Some(pack_out.to_str().unwrap())).unwrap();
        assert_eq!(written, pack_out);
        assert_eq!(n_files, 2);

        let loaded = PackFile::read(&pack_out).unwrap();
        assert_eq!(loaded.kind, PackKind::Library);
        assert_eq!(loaded.target, TargetSpec::HOST.triple);
        assert!(loaded.verify_files());

        let man = PackFile::read_manifest_only(&pack_out).unwrap();
        assert_eq!(man.name, "demo");
        assert_eq!(man.edition, 2021);
        assert_eq!(man.root, std::fs::canonicalize(&lib_rs).unwrap());

        // Tagged sections round-trip cleanly.
        let with_sec = PackFile {
            sections: vec![
                PackSection { tag: SECTION_FRONT_SNAPSHOT, data: vec![1, 2, 3, 4] },
                PackSection { tag: SECTION_CHECKED_PACK, data: vec![5, 6] },
            ],
            ..loaded
        };
        let sec_path = dir.join("with_sec.cpack");
        with_sec.write_atomic(&sec_path).unwrap();
        assert_eq!(PackFile::read(&sec_path).unwrap(), with_sec);

        // Corrupt magic is rejected cleanly.
        assert!(PackFile::from_bytes(b"NOT_A_CPACK").is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mod_path_and_ephemeral_pm_filter_work_for_cargo_workspaces() {
        let root = Path::new("/ws/crates/app/src/main.rs");
        assert_eq!(crate::pipeline::mod_path_of_file(root, root), "");
        assert_eq!(crate::pipeline::mod_path_of_file(root, Path::new("/ws/crates/app/src/ui.rs")), "ui");
        assert_eq!(crate::pipeline::mod_path_of_file(root, Path::new("/ws/crates/app/src/world/mod.rs")), "world");
        assert_eq!(
            crate::pipeline::mod_path_of_file(root, Path::new("/ws/crates/app/src/world/tick.rs")),
            "world::tick"
        );
        assert!(crate::pipeline::is_ephemeral_pm_path(Path::new("/tmp/concorde-pm-1234-0/host.rs")));
        assert!(crate::pipeline::is_ephemeral_pm_path(Path::new("/var/folders/x/concorde-pm-99/stub_0.rs")));
        assert!(!crate::pipeline::is_ephemeral_pm_path(Path::new("/ws/crates/app/src/main.rs")));
    }

    #[test]
    fn cargo_unlink_output_recovers_via_apfs_clonefile_for_noop_and_comment_edit() {
        let dir = temp_dir("cargo_unlink");
        let inc_dir = dir.join("concorde-inc");
        let src = dir.join("main.rs");
        let bin = dir.join("app");
        let payload = b"\xcf\xfa\xed\xfe_fake_cargo_macho_binary_v1";
        std::fs::write(&src, "fn main() { println!(\"v1\"); }\n").unwrap();
        std::fs::write(&bin, payload).unwrap();

        let cfg = Cfg {
            file: src.to_string_lossy().into_owned(),
            out: bin.to_string_lossy().into_owned(),
            edition: 2021,
            incremental: Some(inc_dir.clone()),
            ..Default::default()
        };
        record_success(&cfg, std::slice::from_ref(&src), std::slice::from_ref(&src)).unwrap();

        // Simulate Cargo unlinking `target/debug/deps/<bin>-<hash>` right before invoking `concorde` on a comment edit.
        std::fs::remove_file(&bin).unwrap();
        std::fs::write(&src, "// comment added\nfn main() { println!(\"v1\"); }\n").unwrap();
        let hit = try_incremental_fast_path(&cfg).unwrap().expect("must recover via APFS clonefile backup");
        assert_eq!(hit.1, "incremental no-op (comment/whitespace edit)");
        assert_eq!(std::fs::read(&bin).unwrap(), payload);

        // Simulate Cargo unlinking again with no source edits -> exact NoOp recovery too.
        std::fs::remove_file(&bin).unwrap();
        let hit2 = try_incremental_fast_path(&cfg).unwrap().expect("must recover on exact NoOp too");
        assert_eq!(hit2.1, "incremental no-op (cached)");
        assert_eq!(std::fs::read(&bin).unwrap(), payload);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn std_pack_fingerprint_is_deterministic_and_invalidates_on_target_flags_or_std_edit() {
        let dir = temp_dir("std_fp");
        let lib_dir = dir.join("library");
        for (rel, body) in [
            ("core/src/lib.rs", "// core v1\n"),
            ("core/Cargo.toml", "[package]\nname = \"core\"\n"),
            ("alloc/src/lib.rs", "// alloc v1\n"),
            ("std/src/lib.rs", "// std v1\n"),
        ] {
            let p = lib_dir.join(rel);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(&p, body).unwrap();
        }
        use concorde_front::StdTier;
        let fp0 = std_pack_fingerprint(TargetSpec::HOST, &lib_dir, true, false, false, false, StdTier::FullStd);
        assert_eq!(fp0, std_pack_fingerprint(TargetSpec::HOST, &lib_dir, true, false, false, false, StdTier::FullStd));

        // Different target, lazy_std_bodies, test, proc_macro, or std_tier must produce distinct fingerprints.
        let fp_linux = std_pack_fingerprint(TargetSpec::X86_64_UNKNOWN_LINUX_GNU, &lib_dir, true, false, false, false, StdTier::FullStd);
        let fp_eager = std_pack_fingerprint(TargetSpec::HOST, &lib_dir, false, false, false, false, StdTier::FullStd);
        let fp_test = std_pack_fingerprint(TargetSpec::HOST, &lib_dir, true, true, false, false, StdTier::FullStd);
        let fp_pm = std_pack_fingerprint(TargetSpec::HOST, &lib_dir, true, false, true, false, StdTier::FullStd);
        let fp_core = std_pack_fingerprint(TargetSpec::HOST, &lib_dir, true, false, false, false, StdTier::CoreOnly);
        let fp_alloc = std_pack_fingerprint(TargetSpec::HOST, &lib_dir, true, false, false, false, StdTier::CoreAlloc);
        assert_ne!(fp0, fp_linux);
        assert_ne!(fp0, fp_eager);
        assert_ne!(fp0, fp_test);
        assert_ne!(fp0, fp_pm);
        assert_ne!(fp0, fp_core);
        assert_ne!(fp0, fp_alloc);
        assert_ne!(fp_core, fp_alloc);

        // Editing a std root source file must invalidate the fingerprint immediately.
        std::fs::write(lib_dir.join("std/src/lib.rs"), "// std v2\n").unwrap();
        let fp_edited = std_pack_fingerprint(TargetSpec::HOST, &lib_dir, true, false, false, false, StdTier::FullStd);
        assert_ne!(fp0, fp_edited);

        // Path format stays `<dir>/.concorde-std-<16hex>.cpack`.
        let p = cargo_std_pack_path(&dir, fp0);
        let name = p.file_name().unwrap().to_string_lossy();
        assert!(name.starts_with(".concorde-std-") && name.ends_with(".cpack"), "{name}");
        assert_eq!(name.len(), ".concorde-std-".len() + 16 + ".cpack".len(), "{name}");

        // Standalone builds (no `--std-pack`, no `--precompiled-std`, no `CONCORDE_CARGO_STD_PACK_DIR`) return None.
        let cfg = Cfg::default();
        let opts = concorde_front::Options::new(&lib_dir);
        if std::env::var_os("CONCORDE_CARGO_STD_PACK_DIR").is_none() {
            assert!(load_front_snapshot_for(&cfg, &opts).is_none());
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn file_lock_serializes_concurrent_std_pack_writers_without_races() {
        let dir = temp_dir("flock");
        let lock_path = dir.join(".concorde-std-test.lock");
        let pack_path = dir.join(".concorde-std-test.cpack");
        let builds = std::sync::atomic::AtomicUsize::new(0);
        let in_critical = std::sync::atomic::AtomicUsize::new(0);
        let max_concurrent = std::sync::atomic::AtomicUsize::new(0);

        std::thread::scope(|s| {
            for _ in 0..8 {
                let lp = &lock_path;
                let pp = &pack_path;
                let builds = &builds;
                let in_critical = &in_critical;
                let max_concurrent = &max_concurrent;
                s.spawn(move || {
                    let _g = FileLock::acquire(lp).expect("acquire flock");
                    let cur = in_critical.fetch_add(1, Ordering::SeqCst) + 1;
                    max_concurrent.fetch_max(cur, Ordering::SeqCst);
                    if !pp.is_file() {
                        builds.fetch_add(1, Ordering::SeqCst);
                        std::thread::sleep(std::time::Duration::from_millis(15));
                        let pack = PackFile {
                            kind: PackKind::Std,
                            target: TargetSpec::HOST.triple.to_string(),
                            compiler_id: compiler_exe_id(),
                            manifest_text: None,
                            files: Vec::new(),
                            sections: Vec::new(),
                        };
                        pack.write_atomic(pp).expect("atomic write pack");
                    }
                    in_critical.fetch_sub(1, Ordering::SeqCst);
                });
            }
        });
        assert_eq!(builds.load(Ordering::SeqCst), 1, "exactly one worker must build the shared pack");
        assert_eq!(max_concurrent.load(Ordering::SeqCst), 1, "flock must guarantee mutual exclusion");
        let loaded = PackFile::read(&pack_path).expect("read published pack");
        assert_eq!(loaded.kind, PackKind::Std);
        let (hk, ht, hc) = PackFile::read_header_only(&pack_path).expect("read header only");
        assert_eq!((hk, ht, hc), (PackKind::Std, TargetSpec::HOST.triple.to_string(), compiler_exe_id()));

        // Non-blocking `try_acquire` returns `Ok(None)` immediately when held and `Ok(Some(_))` after drop
        // (eliminates cross-process AB-BA deadlocks with `concorde-gpu.lock`).
        {
            let _held = FileLock::try_acquire(&lock_path).expect("try_acquire").expect("uncontended lock");
            assert!(
                FileLock::try_acquire(&lock_path).expect("contended try_acquire").is_none(),
                "contended try_acquire must return Ok(None) without blocking"
            );
        }
        assert!(
            FileLock::try_acquire(&lock_path).expect("reacquire after drop").is_some(),
            "try_acquire must succeed once previous holder drops"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn check_only_incremental_noop_and_comment_edit_hit_and_invalidate() {
        let dir = temp_dir("check_inc");
        let inc_dir = dir.join("concorde-inc");
        let src = dir.join("lib.rs");
        std::fs::write(&src, "pub fn add(a: i32, b: i32) -> i32 { a + b }\n").unwrap();

        let cfg = Cfg {
            file: src.to_string_lossy().into_owned(),
            out: String::new(),
            edition: 2021,
            check_only: true,
            incremental: Some(inc_dir.clone()),
            ..Default::default()
        };

        // Cold check -> miss.
        assert!(try_incremental_fast_path(&cfg).unwrap().is_none());

        // Record successful check -> exact No-Op hit (without needing an output binary!).
        let sp = record_check_success(&cfg, std::slice::from_ref(&src), std::slice::from_ref(&src), None).unwrap();
        assert!(sp.is_file());
        let hit = try_incremental_fast_path(&cfg).unwrap().expect("check noop hit");
        assert_eq!(hit.0, vec![src.clone()]);
        assert_eq!(hit.1, "incremental check no-op (cached)");

        // Comment-only edit -> instant comment No-Op hit.
        std::fs::write(&src, "// dev comment\npub fn add(a: i32, b: i32) -> i32 { a + b }\n").unwrap();
        let hit2 = try_incremental_fast_path(&cfg).unwrap().expect("check comment noop hit");
        assert_eq!(hit2.1, "incremental check no-op (comment/whitespace edit)");

        // Signature edit -> miss (triggers clean full check).
        std::fs::write(&src, "pub fn add(a: i64, b: i64) -> i64 { a + b }\n").unwrap();
        assert!(try_incremental_fast_path(&cfg).unwrap().is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn check_only_upstream_body_only_edit_skips_recheck_soundly() {
        let dir = temp_dir("check_up_body");
        let inc_dir = dir.join("concorde-inc");
        let app_rs = dir.join("main.rs");
        let lib_rs = dir.join("m_lib.rs");
        let pm_rs = dir.join("m_pm.rs");
        std::fs::write(&app_rs, "fn main() { let _ = m_lib::compute(1); }\n").unwrap();
        std::fs::write(&lib_rs, "pub fn compute(x: i32) -> i32 { x + 1 }\n").unwrap();
        std::fs::write(&pm_rs, "pub fn helper(x: i32) -> i32 { x + 1 }\n").unwrap();

        let cfg = Cfg {
            file: app_rs.to_string_lossy().into_owned(),
            crate_name: Some("m_app".into()),
            out: String::new(),
            edition: 2021,
            check_only: true,
            incremental: Some(inc_dir.clone()),
            externs: vec![
                ("m_lib".into(), Some(dir.join("libm_lib-1234.rmeta").to_string_lossy().into_owned())),
                ("m_pm".into(), Some(dir.join("libm_pm-1234.dylib").to_string_lossy().into_owned())),
            ],
            ..Default::default()
        };
        let key = build_key(&cfg);
        let tracked = vec![app_rs.clone(), lib_rs.clone(), pm_rs.clone()];
        record_check_success(&cfg, &tracked, std::slice::from_ref(&app_rs), None).unwrap();
        // Record fingerprints with exact upstream crate names (`m_lib`, `m_pm`) just like `back.rs` does.
        let fps = concorde_front::inc_diff::fingerprint_files(&[
            (app_rs.clone(), "m_app".into(), String::new(), std::fs::read(&app_rs).unwrap()),
            (lib_rs.clone(), "m_lib".into(), String::new(), std::fs::read(&lib_rs).unwrap()),
            (pm_rs.clone(), "m_pm".into(), String::new(), std::fs::read(&pm_rs).unwrap()),
        ])
        .unwrap();
        concorde_front::FileFingerprint::save_all(&inc_dir.join(format!("fp-{key:032x}.ccfp")), &fps).unwrap();

        // 1. Upstream non-proc-macro library body-only edit -> instant zero-GPU check no-op!
        std::fs::write(&lib_rs, "pub fn compute(x: i32) -> i32 { x * 2 + 3 }\n").unwrap();
        let hit = try_incremental_fast_path(&cfg).unwrap().expect("upstream body-only hit");
        assert_eq!(hit.1, "incremental check no-op (upstream body-only edit)");
        // Follow-up unchanged check hits cached no-op because stamps & fingerprints were refreshed.
        let hit2 = try_incremental_fast_path(&cfg).unwrap().expect("refreshed noop hit");
        assert_eq!(hit2.1, "incremental check no-op (cached)");

        // 2. Upstream proc-macro (`.dylib`) body edit must NEVER skip!
        std::fs::write(&pm_rs, "pub fn helper(x: i32) -> i32 { x * 10 }\n").unwrap();
        assert!(try_incremental_fast_path(&cfg).unwrap().is_none());

        // 3. Upstream signature edit must NEVER skip!
        std::fs::write(&pm_rs, "pub fn helper(x: i32) -> i32 { x + 1 }\n").unwrap();
        std::fs::write(&lib_rs, "pub fn compute(x: i64) -> i64 { x * 2 }\n").unwrap();
        assert!(try_incremental_fast_path(&cfg).unwrap().is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn auto_std_pack_skips_sysroot_crates_extern_overrides_and_bootstrap_markers() {
        let base_opts = || concorde_front::Options::new("/tmp/fake-sysroot/library");
        let base_cfg = || Cfg { crate_name: Some("my_app".into()), ..Default::default() };

        // Normal user crate (including crates.io `libc`) is eligible for auto `std.cpack`.
        let mut normal_cfg = base_cfg();
        normal_cfg.externs.push(("libc".into(), Some("/tmp/liblibc.rlib".into())));
        let mut normal_opts = base_opts();
        normal_opts.libs.push(concorde_load::LibCrate {
            krate: concorde_load::UserCrate {
                name: "libc".into(),
                root: PathBuf::from("/tmp/libc/src/lib.rs"),
                edition: 2021,
                debug: false,
                features: vec![],
                cfgs: vec![],
            },
            externs: vec![],
            env: vec![],
        });
        assert!(!should_skip_auto_std_pack(&normal_cfg, &normal_opts));

        // 1. Direct sysroot crate names skip auto `std.cpack`.
        for name in [
            "core", "alloc", "std", "proc_macro", "test", "compiler_builtins", "std_detect", "panic_unwind",
            "panic_abort", "unwind", "profiler_builtins", "rustc_std_workspace_core", "rustc_std_workspace_alloc",
            "rustc_std_workspace_std", "sysroot",
        ] {
            let cfg = Cfg { crate_name: Some(name.into()), ..Default::default() };
            assert!(should_skip_auto_std_pack(&cfg, &base_opts()), "expected skip for crate `{name}`");
        }

        // 2. Explicit `--extern <sysroot>=<path>` override skips auto `std.cpack`.
        for ext in ["core", "alloc", "std", "proc_macro", "test"] {
            let mut cfg = base_cfg();
            cfg.externs.push((ext.into(), Some(format!("/tmp/lib{ext}.rlib"))));
            assert!(should_skip_auto_std_pack(&cfg, &base_opts()), "expected skip for --extern {ext}=...");
        }

        // 3. Transitive workspace sysroot crate in `opts.libs` (like `rustc-main` -> `library/proc_macro`) skips!
        let mut rustc_main_opts = base_opts();
        rustc_main_opts.libs.push(concorde_load::LibCrate {
            krate: concorde_load::UserCrate {
                name: "proc_macro".into(),
                root: PathBuf::from("/tmp/concorde-repro/rust/library/proc_macro/src/lib.rs"),
                edition: 2024,
                debug: false,
                features: vec![],
                cfgs: vec![],
            },
            externs: vec![],
            env: vec![],
        });
        assert!(should_skip_auto_std_pack(&base_cfg(), &rustc_main_opts));

        // 4. `-Z force-unstable-if-unmarked`, `--cfg rustc_bootstrap`, `#![no_core]`, and `opts.proc_macro` all skip!
        let cfg_z = crate::cli::cfg_of(
            &["-Z".into(), "force-unstable-if-unmarked".into(), "src/lib.rs".into()],
            2021,
            TargetSpec::HOST,
        );
        assert!(cfg_z.force_unstable_if_unmarked);
        assert!(should_skip_auto_std_pack(&cfg_z, &base_opts()));

        let mut cfg_boot = base_cfg();
        cfg_boot.cfgs.push("rustc_bootstrap".into());
        assert!(should_skip_auto_std_pack(&cfg_boot, &base_opts()));

        let mut cfg_nocore = base_cfg();
        cfg_nocore.user_src = Some("// header\n#![no_core]\nfn main() {}\n".into());
        assert!(should_skip_auto_std_pack(&cfg_nocore, &base_opts()));

        let mut cfg_doc_only = base_cfg();
        cfg_doc_only.user_src = Some("#![doc = \"mentions no_core in docs\"]\nfn main() {}\n".into());
        assert!(!should_skip_auto_std_pack(&cfg_doc_only, &base_opts()));

        let mut pm_opts = base_opts();
        pm_opts.proc_macro = true;
        assert!(should_skip_auto_std_pack(&base_cfg(), &pm_opts));

        // 5. Host Cargo `build_script_*` crates inherit workspace `RUSTFLAGS` (`-Z force-unstable-if-unmarked`,
        // `--cfg rustc_bootstrap`), yet still compile against host sysroot `std` -> must NOT skip `std.cpack`
        // unless they actually link a sysroot crate or `#![no_core]`.
        let bs_with_ws_flags = Cfg {
            crate_name: Some("build_script_build".into()),
            build_script: true,
            force_unstable_if_unmarked: true,
            cfgs: vec!["rustc_bootstrap".into()],
            ..Default::default()
        };
        assert!(!should_skip_auto_std_pack(&bs_with_ws_flags, &base_opts()));
        assert!(should_skip_auto_std_pack(&bs_with_ws_flags, &rustc_main_opts));
    }

    #[test]
    fn restore_caps_guard_restores_previous_cpu_threads_on_drop() {
        let orig = concorde_cpu::Capabilities::global();
        let bumped = concorde_cpu::Capabilities { cpu_threads: orig.cpu_threads.saturating_add(4), ..orig };
        {
            let _guard = RestoreCapsGuard(orig);
            concorde_cpu::Capabilities::set_global(bumped);
            assert_eq!(concorde_cpu::Capabilities::global().cpu_threads, bumped.cpu_threads);
        }
        assert_eq!(concorde_cpu::Capabilities::global().cpu_threads, orig.cpu_threads);
    }

    #[test]
    fn infer_cargo_build_script_pack_dir_matches_cargo_layout_only() {
        let dir = temp_dir("bs_pack_dir");
        let profile = dir.join("debug");
        let bs_out = profile.join("build").join("thiserror-0123456789abcdef");
        let deps_out = profile.join("deps");
        std::fs::create_dir_all(&bs_out).unwrap();
        std::fs::create_dir_all(&deps_out).unwrap();

        let bs_cfg = Cfg {
            build_script: true,
            out_dir: Some(bs_out.to_string_lossy().into_owned()),
            ..Default::default()
        };
        assert_eq!(infer_cargo_build_script_pack_dir(&bs_cfg), Some(profile.clone()));

        // `-o <target-dir>/<profile>/build/<pkg>-<hash>/build-script-build` fallback matches too.
        let bs_out_file_cfg = Cfg {
            build_script: true,
            out: bs_out.join("build-script-build").to_string_lossy().into_owned(),
            ..Default::default()
        };
        assert_eq!(infer_cargo_build_script_pack_dir(&bs_out_file_cfg), Some(profile.clone()));

        // Non-build-script crates and non-`build/` out dirs must never match.
        let non_bs_cfg = Cfg { build_script: false, ..bs_cfg };
        assert_eq!(infer_cargo_build_script_pack_dir(&non_bs_cfg), None);

        let wrong_parent_cfg = Cfg {
            build_script: true,
            out_dir: Some(deps_out.to_string_lossy().into_owned()),
            ..Default::default()
        };
        assert_eq!(infer_cargo_build_script_pack_dir(&wrong_parent_cfg), None);

        // Regular Cargo `deps/` and `<profile>/` (containing `deps/`) match ONLY when `under_cargo == true`.
        let deps_cfg = Cfg { out_dir: Some(deps_out.to_string_lossy().into_owned()), ..Default::default() };
        assert_eq!(infer_cargo_deps_pack_dir(&deps_cfg, true), Some(profile.clone()));
        assert_eq!(infer_cargo_deps_pack_dir(&deps_cfg, false), None);

        let profile_cfg = Cfg { out_dir: Some(profile.to_string_lossy().into_owned()), ..Default::default() };
        assert_eq!(infer_cargo_deps_pack_dir(&profile_cfg, true), Some(profile.clone()));
        assert_eq!(infer_cargo_deps_pack_dir(&profile_cfg, false), None);

        let standalone_cfg = Cfg { out_dir: Some(dir.to_string_lossy().into_owned()), ..Default::default() };
        assert_eq!(infer_cargo_deps_pack_dir(&standalone_cfg, true), None);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn build_key_distinguishes_o3_superopt_opt_out_and_budget_specs() {
        let mk = |extra: &[&str]| {
            let owned: Vec<String> = extra.iter().map(|s| (*s).to_string()).collect();
            crate::cli::cfg_of(&owned, 2021, TargetSpec::HOST)
        };
        let o3 = mk(&["-O3", "a.rs"]);
        let o3_no = mk(&["-O3", "--no-superopt", "a.rs"]);
        let o3_explicit = mk(&["-O3", "--superopt", "a.rs"]);
        let o4_1s = mk(&["-O4", "--superopt-budget=1s", "a.rs"]);
        let o4_60s = mk(&["-O4", "--superopt-budget=60s", "a.rs"]);
        let o4_inf = mk(&["-O4", "--superopt-budget=inf", "a.rs"]);
        assert_ne!(build_key(&o3), build_key(&o3_no));
        assert_ne!(build_key(&o3), build_key(&o3_explicit));
        assert_ne!(build_key(&o4_1s), build_key(&o4_60s));
        assert_ne!(build_key(&o4_60s), build_key(&o4_inf));
    }

    #[test]
    fn build_key_distinguishes_codegen_env_knobs_and_target_features() {
        let base = Cfg { file: "a.rs".into(), out: "a".into(), opt_mode: concorde_lower::opt_mode::O3, ..Default::default() };
        let k0 = build_key_with_codegen_envs(&base, &[]);
        let k_slab = build_key_with_codegen_envs(&base, &[("CONCORDE_SLAB_ALLOC", "1")]);
        let k_atom = build_key_with_codegen_envs(&base, &[("CONCORDE_GUARDED_ATOMICS", "1")]);
        let k_pin = build_key_with_codegen_envs(&base, &[("CONCORDE_CONTEXT_PIN", "1")]);
        let k_tag = build_key_with_codegen_envs(&base, &[("CONCORDE_PTR_TAG_ENUM", "1")]);
        let k_pf = build_key_with_codegen_envs(&base, &[("CONCORDE_PREFETCH", "1")]);
        let k_slab_no_in = build_key_with_codegen_envs(&base, &[("CONCORDE_SLAB_INLINE", "0")]);
        let k_no_alloc = build_key_with_codegen_envs(&base, &[("CONCORDE_NO_ALLOC_OPT", "1")]);
        let k_fast_reg = build_key_with_codegen_envs(&base, &[("CONCORDE_FAST_REG_ARG", "0")]);
        let k_strip_syms = build_key_with_codegen_envs(&base, &[("CONCORDE_STRIP_SYMS", "1")]);
        let k_combo_ab = build_key_with_codegen_envs(
            &base,
            &[("CONCORDE_SLAB_ALLOC", "1"), ("CONCORDE_CONTEXT_PIN", "1")],
        );
        let k_combo_ba = build_key_with_codegen_envs(
            &base,
            &[("CONCORDE_CONTEXT_PIN", "1"), ("CONCORDE_SLAB_ALLOC", "1")],
        );
        assert_ne!(k0, k_slab);
        assert_ne!(k0, k_atom);
        assert_ne!(k0, k_pin);
        assert_ne!(k0, k_tag);
        assert_ne!(k0, k_pf);
        assert_ne!(k0, k_slab_no_in);
        assert_ne!(k0, k_no_alloc);
        assert_ne!(k0, k_fast_reg);
        assert_ne!(k0, k_strip_syms);
        assert_ne!(k_no_alloc, k_fast_reg);
        assert_ne!(k_pf, k_tag);
        assert_ne!(k_slab, k_atom);
        assert_ne!(k_slab, k_combo_ab);
        assert_eq!(k_combo_ab, k_combo_ba, "codegen env key hashing must be order-independent");

        let feat_on = Cfg {
            file: "a.rs".into(),
            out: "a".into(),
            opt_mode: concorde_lower::opt_mode::O3,
            target_features_on: vec!["avx2".into()],
            ..Default::default()
        };
        let feat_off = Cfg {
            file: "a.rs".into(),
            out: "a".into(),
            opt_mode: concorde_lower::opt_mode::O3,
            target_features_off: vec!["avx2".into()],
            ..Default::default()
        };
        assert_ne!(build_key_with_codegen_envs(&feat_on, &[]), build_key_with_codegen_envs(&feat_off, &[]));
    }

    #[test]
    fn file_stamp_from_path_and_bytes_matches_disk_and_falls_back_on_len_mismatch() {
        let dir = std::env::temp_dir().join(format!("concorde-stamp-bytes-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("sample.rs");
        let body = b"fn main() { println!(\"hello\"); }\n";
        std::fs::write(&p, body).unwrap();

        let from_disk = FileStamp::from_path(&p).unwrap();
        let from_mem = FileStamp::from_path_and_bytes(&p, body).unwrap();
        let from_stale = FileStamp::from_path_and_bytes(&p, b"short").unwrap();
        assert_eq!(from_mem, from_disk);
        assert_eq!(from_stale, from_disk, "mismatched length must fall back to hashing disk contents");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn prune_stale_inc_sessions_keeps_active_and_newest_peer_and_removes_older_packs() {
        let dir = std::env::temp_dir().join(format!("concorde-inc-prune-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let keys: [u128; 4] = [0x11, 0x22, 0x33, 0x44];
        for (idx, &k) in keys.iter().enumerate() {
            if idx > 0 {
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            for (pfx, ext) in [
                ("session", "cinc"),
                ("prior", "ccpr"),
                ("checked", "cckp"),
                ("patch", "cmap"),
                ("ast", "ccast"),
                ("fp", "ccfp"),
            ] {
                std::fs::write(dir.join(format!("{pfx}-{k:032x}.{ext}")), b"data").unwrap();
            }
        }
        // Keep active key `0x11` plus 1 newest sibling (`0x44`), pruning older `0x22` and `0x33`.
        prune_stale_inc_sessions(&dir, 0x11, 2);
        for k in [0x11u128, 0x44u128] {
            assert!(dir.join(format!("session-{k:032x}.cinc")).is_file());
            assert!(dir.join(format!("prior-{k:032x}.ccpr")).is_file());
        }
        for k in [0x22u128, 0x33u128] {
            assert!(!dir.join(format!("session-{k:032x}.cinc")).exists());
            assert!(!dir.join(format!("prior-{k:032x}.ccpr")).exists());
            assert!(!dir.join(format!("checked-{k:032x}.cckp")).exists());
            assert!(!dir.join(format!("ast-{k:032x}.ccast")).exists());
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
