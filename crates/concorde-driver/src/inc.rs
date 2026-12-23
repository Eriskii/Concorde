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

/// Tagged payload section IDs inside a `.cpack` container (populated by Wave 58 end-to-end fusion).
#[allow(dead_code)]
pub const SECTION_FRONT_SNAPSHOT: u8 = 1;
#[allow(dead_code)]
pub const SECTION_CHECKED_PACK: u8 = 2;
#[allow(dead_code)]
pub const SECTION_PRIOR_PACK: u8 = 3;
#[allow(dead_code)]
pub const SECTION_PATCH_MAP: u8 = 4;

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

/// Stamps `paths` in parallel using the shared CPU pool when `paths.len() >= 16` (inline sequential otherwise).
pub fn stamp_files_parallel(paths: &[PathBuf]) -> Result<Vec<FileStamp>, String> {
    if paths.len() < 16 {
        return paths.iter().map(|p| FileStamp::from_path(p)).collect();
    }
    let slots: Vec<std::sync::OnceLock<Result<FileStamp, String>>> =
        (0..paths.len()).map(|_| std::sync::OnceLock::new()).collect();
    concorde_cpu::shared_pool().for_each_claimed(paths.len(), 16, |i| {
        let _ = slots[i].set(FileStamp::from_path(&paths[i]));
    });
    slots.into_iter().map(|s| s.into_inner().unwrap()).collect()
}

/// Checks `stamps` in parallel, returning the paths that are missing or modified.
pub fn diff_stamps_parallel(stamps: &[FileStamp]) -> Vec<PathBuf> {
    if stamps.len() < 16 {
        return stamps
            .iter()
            .filter(|s| matches!(s.check_disk(), StampCheck::Modified | StampCheck::Missing))
            .map(|s| s.path.clone())
            .collect();
    }
    let slots: Vec<std::sync::OnceLock<StampCheck>> =
        (0..stamps.len()).map(|_| std::sync::OnceLock::new()).collect();
    concorde_cpu::shared_pool().for_each_claimed(stamps.len(), 16, |i| {
        let _ = slots[i].set(stamps[i].check_disk());
    });
    stamps
        .iter()
        .zip(slots)
        .filter(|(_, c)| matches!(c.get().copied(), Some(StampCheck::Modified | StampCheck::Missing)))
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

/// Computes a deterministic 128-bit configuration fingerprint covering every compiler flag, target setting, sysroot,
/// output kind, and Cargo build environment variable that can affect generated code or diagnostics.
pub fn build_key(cfg: &Cfg) -> u128 {
    let mut buf = Vec::with_capacity(512);
    let mut put = |tag: u8, s: &[u8]| {
        buf.push(tag);
        buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
        buf.extend_from_slice(s);
    };
    put(1, &compiler_exe_id().to_le_bytes());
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
        | ((cfg.in_memory as u16) << 13);
    put(7, &flags.to_le_bytes());
    put(8, &[cfg.opt_mode]);
    put(9, &[match cfg.strip_mode {
        StripMode::Auto => 0,
        StripMode::Symbols => 1,
        StripMode::Debuginfo => 2,
        StripMode::None => 3,
    }]);
    put(10, &cfg.superopt_budget_ms.unwrap_or(0).to_le_bytes());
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

#[allow(dead_code)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NoOpCheck {
    Hit(Vec<PathBuf>),
    Miss { changed: Vec<PathBuf>, reason: &'static str },
}

/// High-level incremental build plan (Wave 57 executes `NoOp` directly; Wave 58/59 hook `BodyDelta` & `FromPrefix`).
#[allow(dead_code)]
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

    #[allow(dead_code)]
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

/// Unified `--incremental` entry fast-path for `pipeline::build`:
/// 1. Exact `NoOp` hit (`< 3 ms`) -> returns `Ok(Some((files, "incremental no-op (cached)")))`.
/// 2. Comment/whitespace-only `.rs` edit (`IncDiff::NoOp`, `< 2 ms`) -> refreshes session stamps and returns `Ok(Some(...))`.
/// 3. `BodyOnly` edit -> runs `recheck_reparsed_body` (`< 3 ms` fast-fail on type errors), then `check_subset_dirty`
///    -> `lower_dirty_fns` -> `patch_macho_ir_fns` (O(1) APFS `clonefile` + dirty-4KB-page `CodeDirectory` rehash)
///    and returns `Ok(Some((files, "incremental body-only APFS patch")))`, or falls back cleanly on non-local edits.
pub fn try_incremental_fast_path(cfg: &Cfg) -> Result<Option<(Vec<PathBuf>, &'static str)>, String> {
    if cfg.check_only || cfg.pm_host || cfg.dump_ir || cfg.in_memory || cfg.out.is_empty() {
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
    if let Some((edit, modified)) = crate::inc_patch::classify_disk_changes(&inc_dir, key, &cname, &changed) {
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
                    if changed.iter().any(|c| c == &st.path)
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
                    crate::inc_patch::DiskPatchResult::Patched(_rep) => {
                        // Keep O(1) APFS `clonefile` backup updated for the next Cargo build (`0.05 ms`, 0 blocks!),
                        // refresh output stamp, ONLY changed input stamps, and ONLY modified `.rs` fingerprints.
                        let _ = clonefile_or_copy(out_path, &backup);
                        if let Ok(out_st) = FileStamp::from_output(out_path) {
                            sess.output = out_st;
                        }
                        for st in &mut sess.inputs {
                            if changed.iter().any(|c| c == &st.path)
                                && let Ok(fresh) = FileStamp::from_path(&st.path)
                            {
                                *st = fresh;
                            }
                        }
                        crate::inc_patch::update_disk_fingerprints(&inc_dir, key, &modified);
                        let _ = sess.save_atomic(&sp);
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
    // Deduplicate tracked inputs deterministically before parallel stamping.
    let mut uniq: Vec<PathBuf> = Vec::with_capacity(tracked_inputs.len());
    let mut seen: concorde_cpu::FxSet<PathBuf> = concorde_cpu::FxSet::default();
    for p in tracked_inputs {
        if seen.insert(p.clone()) {
            uniq.push(p.clone());
        }
    }
    uniq.sort();
    let inputs = stamp_files_parallel(&uniq)?;
    let pm_ref = patch_map.or_else(|| capture.and_then(|c| c.patch_map.as_ref()));
    let patch_map_path = if let Some(pm) = pm_ref {
        let p = inc_dir.join(format!("patch-{key:032x}.cmap"));
        pm.save(&p)?;
        Some(p)
    } else {
        None
    };
    let (sig_arena_path, checked_pack_path, prior_pack_path) = if let Some(cap) = capture {
        let ap = inc_dir.join(format!("ast-{key:032x}.ccast"));
        let cp = inc_dir.join(format!("checked-{key:032x}.cckp"));
        let pp = inc_dir.join(format!("prior-{key:032x}.ccpr"));
        let ast = &cap.world.corpus.parsed.ast;
        let n = ast.n_nodes;
        let (a_head, a_size, a_pay) =
            (&ast.head.as_slice()[..n], &ast.size.as_slice()[..n], &ast.payload.as_slice()[..n]);
        let checked = &cap.checked_pack;
        let (a_opt, c_opt, p_ok) = std::thread::scope(|s| {
            let h_a = s.spawn({
                let ap = ap.clone();
                move || crate::inc_patch::save_sig_arena_slices(&ap, a_head, a_size, a_pay).is_ok().then_some(ap)
            });
            let h_c = s.spawn({
                let cp = cp.clone();
                move || checked.save(&cp).is_ok().then_some(cp)
            });
            let p_ok = concorde_lower::PriorPack::save(&pp, &cap.on_prior.prior, &cap.base_mod).is_ok();
            let a_opt = h_a.join().ok().flatten();
            let c_opt = h_c.join().ok().flatten();
            (a_opt, c_opt, p_ok)
        });
        (a_opt, c_opt, p_ok.then_some(pp))
    } else {
        (None, None, None)
    };
    // Save item-level AST fingerprints ONLY for `own` workspace `.rs` files (with their real `crate_name` and
    // `mod_path`), avoiding re-lexing 3,500+ registry files on multi-hundred-crate Bevy workspaces!
    let cname = crate_name_for_cfg(cfg);
    let fp_inputs: Vec<(PathBuf, String, String, Vec<u8>)> = match capture.filter(|c| !c.own_files.is_empty()) {
        Some(cap) => cap
            .own_files
            .iter()
            .filter_map(|(p, cn, mp)| std::fs::read(p).ok().map(|b| (p.clone(), cn.clone(), mp.clone(), b)))
            .collect(),
        None => uniq
            .iter()
            .filter(|p| p.extension().is_some_and(|e| e == "rs"))
            .filter_map(|p| std::fs::read(p).ok().map(|b| (p.clone(), cname.clone(), String::new(), b)))
            .collect(),
    };
    if let Ok(fps) = concorde_front::inc_diff::fingerprint_files(&fp_inputs) {
        let fp_path = inc_dir.join(format!("fp-{key:032x}.ccfp"));
        let _ = concorde_front::FileFingerprint::save_all(&fp_path, &fps);
    }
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
    Ok(sp)
}

/// Records an atomic incremental session snapshot after a successful compiled build.
#[cfg(test)]
pub fn record_success(cfg: &Cfg, tracked_inputs: &[PathBuf], user_files: &[PathBuf]) -> Result<PathBuf, String> {
    record_success_with_capture(cfg, tracked_inputs, user_files, None, None)
}

/// Kind of `.cpack` binary container.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PackKind {
    Std = 1,
    Library = 2,
    Frontier = 3,
}

impl PackKind {
    fn from_u8(v: u8) -> Result<Self, String> {
        match v {
            1 => Ok(Self::Std),
            2 => Ok(Self::Library),
            3 => Ok(Self::Frontier),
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

    #[allow(dead_code)]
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

    #[allow(dead_code)]
    pub fn read(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::from_bytes(&bytes)
    }

    #[allow(dead_code)]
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

/// Loads and verifies a precompiled [`concorde_front::FrontSnapshot`] from `--std-pack` / `--precompiled-std` using
/// zero-copy `mmap` (`<pack>.front` via `FrontSnapshot::load_trusted`, **`0.11 ms`**!) and parallel `stat()` stamp
/// checks (`< 0.5 ms`, avoiding 193 MB double-copies and 2,000-file sysroot reads!). Returns `None` for sound cold
/// fallback when disabled, absent, or stale.
pub fn load_front_snapshot_for(
    cfg: &Cfg,
    opts: &concorde_front::Options,
) -> Option<(concorde_front::FrontSnapshot, PathBuf)> {
    if cfg.std_pack.is_none() && !cfg.precompiled_std {
        return None;
    }
    let pack_path = resolve_std_pack(cfg)?;
    let pack = PackFile::read(&pack_path).ok()?;
    if pack.kind != PackKind::Std || pack.target != cfg.target.triple || pack.compiler_id != compiler_exe_id() {
        return None;
    }
    if !pack.verify_files() {
        return None;
    }
    let sidecar = front_sidecar_path(&pack_path);
    let snap = if sidecar.is_file() {
        concorde_front::FrontSnapshot::load_trusted(&sidecar).ok()?
    } else {
        let sec = pack.sections.into_iter().find(|s| s.tag == SECTION_FRONT_SNAPSHOT)?;
        concorde_front::FrontSnapshot::from_owned_bytes_trusted(sec.data).ok()?
    };
    // `pack.verify_files()` already validated every `std` source file via parallel `stat()` + 128-bit content hash
    // fallback, so only the instant (`< 0.05 ms`) header check is needed here.
    if snap.verify_prefix_header(opts) { Some((snap, pack_path)) } else { None }
}

/// `concorde precompile-std [--target <triple>] [--out <path> | -o <path>] [--sysroot <dir>]`:
/// captures a real [`concorde_front::FrontSnapshot`] of the 21-crate `std` graph, writes the zero-copy `mmap`
/// sidecar (`<out>.front`), and atomically writes the compact `std.cpack` metadata + file-stamp container.
pub fn run_precompile_std(cfg: &Cfg, out_override: Option<&str>) -> Result<(PathBuf, usize), String> {
    let (lib_dir, _) = crate::sysroot::library_paths(cfg.sysroot.as_deref())?;
    let mut files = Vec::with_capacity(2048);
    collect_rs_files_under(Path::new(&lib_dir), &mut files);
    files.sort();
    if files.is_empty() {
        return Err(format!("no Rust sources found under sysroot library directory `{lib_dir}`"));
    }
    let mut opts = concorde_front::Options::new(&lib_dir);
    opts.target = cfg.target;
    opts.lazy = false;
    opts.bodies = true;
    opts.defer_body_paths = true;
    opts.lazy_std_bodies = std::env::var_os("CONCORDE_LAZY_STD_BODIES").is_none_or(|v| v != "0");
    opts.test = false;
    opts.proc_macro = false;
    opts.threads = cfg.threads;

    let (stamps_r, snap_r) = std::thread::scope(|s| {
        let h_stamps = s.spawn(|| stamp_files_parallel(&files));
        let snap = concorde_front::FrontSnapshot::capture_prefix(&opts);
        let stamps = h_stamps.join().unwrap_or_else(|_| Err("stamp thread panicked".into()));
        (stamps, snap)
    });
    let stamps = stamps_r?;
    let snap = snap_r?;
    let out_path = out_override.map(PathBuf::from).unwrap_or_else(|| default_std_pack_path(cfg.target));
    let sidecar = front_sidecar_path(&out_path);
    if let Some(parent) = sidecar.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    snap.save(&sidecar)?;
    let pack = PackFile {
        kind: PackKind::Std,
        target: cfg.target.triple.to_string(),
        compiler_id: compiler_exe_id(),
        manifest_text: None,
        files: stamps,
        sections: Vec::new(),
    };
    pack.write_atomic(&out_path)?;
    Ok((out_path, pack.files.len()))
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
    let manifest = crate::libs::manifest_of_src(cfg, &ty, &root, &src)?;
    let (mut src_files, data_files) = crate::modwalk::crate_files_with_data(&root, Some(&src), cfg.test.is_some());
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
}
