//! Persistent content-addressed proc-macro host binary cache (`<cargo_cache_root>/concorde-pm-cache/`).
//!
//! Scoped strictly inside Cargo's active `<target-dir>` via [`crate::inc::cargo_cache_root`] (wiped automatically by
//! `cargo clean` and always disabled on cold standalone `concorde build`/`check` or when `CONCORDE_NO_PM_CACHE=1`,
//! `CONCORDE_PM_DEBUG=1`, or `CONCORDE_PM_KEEP` is set).
//!
//! On a cache hit, `pm::share::build` (decoupled `check` / dev `build`) and `pm::prepare` (`cargo test` / `check` /
//! dev `build`) skip compiling the proc-macro host completely and `posix_spawn` the verified cached Mach-O binary in
//! `~1-2 ms`, while also allowing the target crate to hit the zero-copy `mmap` `std.cpack` (`~0.4 ms`).

use super::{SERVER, abi};
use crate::inc::{self, FileStamp, StampCheck};
use crate::libs::Graph;
use crate::pipeline::Cfg;
use concorde_expand::procmacro::PmDecl;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::UNIX_EPOCH;

const MAGIC: &[u8; 6] = b"CPMH\x00\x01";
const MAGIC_GLOBAL: &[u8; 6] = b"CPMG\x00\x01";
const MAX_CACHE_ENTRIES: usize = 24;
const MAX_GLOBAL_CACHE_ENTRIES: usize = 64;
static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Resolved proc-macro host cache target (either global `<store>/pm/` for immutable registry hosts or per-target
/// `<cargo_cache_root>/concorde-pm-cache/`).
#[derive(Clone, Debug)]
pub(super) struct CacheSlot {
    pub dir: PathBuf,
    pub key: u128,
    pub global_immutable: bool,
}

/// Returns `true` when every crate in `host_graph` is a pure-Rust non-sysroot crate (no native `-l`/framework
/// link inputs), making its compiled proc-macro host binary safely shareable across target dirs via
/// `~/.concorde/store/pm/` (every `.rs` and `include_*!` input file is stamped and verified on every load, and
/// `CONCORDE_NO_STORE=1` / `CONCORDE_NO_PM_CACHE=1` bypasses cleanly).
pub(super) fn is_all_immutable_host_graph(host_graph: &Graph) -> bool {
    !host_graph.libs.is_empty()
        && host_graph.libs.iter().all(|m| {
            !inc::is_sysroot_crate_name(&m.name)
                && m.link.is_empty()
                && m.frameworks.is_empty()
        })
}

/// Returns the global immutable proc-macro host cache directory (`<store>/pm/`) when enabled, else `None`.
pub(super) fn global_pm_cache_dir(cfg: &Cfg) -> Option<PathBuf> {
    if std::env::var_os("CONCORDE_NO_PM_CACHE").is_some_and(|v| v == "1")
        || super::pm_debug_enabled()
        || std::env::var_os("CONCORDE_PM_KEEP").is_some()
    {
        return None;
    }
    let active = inc::cargo_cache_root(cfg).is_some()
        || std::env::var_os("CONCORDE_STORE_DIR").is_some_and(|v| !v.is_empty());
    if !active {
        return None;
    }
    crate::store::Store::open_default().map(|s| s.pm_dir())
}

/// A validated, ready-to-spawn cached proc-macro host binary and its metadata.
#[derive(Clone, Debug)]
pub(super) struct CachedHost {
    pub exe: PathBuf,
    pub decls: Vec<(u32, PmDecl)>,
    pub serial_crates: Vec<bool>,
}

/// Returns the per-target proc-macro host cache directory when caching is enabled for `cfg`, else `None`.
pub(super) fn cache_dir(cfg: &Cfg) -> Option<PathBuf> {
    if std::env::var_os("CONCORDE_NO_PM_CACHE").is_some_and(|v| v == "1")
        || super::pm_debug_enabled()
        || std::env::var_os("CONCORDE_PM_KEEP").is_some()
    {
        return None;
    }
    inc::cargo_cache_root(cfg).map(|root| root.join("concorde-pm-cache"))
}

fn push_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn push_path(buf: &mut Vec<u8>, p: &Path) {
    let b = p.as_os_str().as_encoded_bytes();
    buf.extend_from_slice(&(b.len() as u64).to_le_bytes());
    buf.extend_from_slice(b);
}

fn push_strs(buf: &mut Vec<u8>, xs: &[String]) {
    buf.extend_from_slice(&(xs.len() as u32).to_le_bytes());
    for s in xs {
        push_str(buf, s);
    }
}

/// Computes a deterministic 128-bit cache key covering the compiler binary, sysroot `library/`, embedded `SERVER` +
/// generated `abi.rs`, host optimization/logging flags, and the full sliced `host_graph` topology and manifests.
pub(super) fn compute_key(cfg: &Cfg, host_graph: &Graph, o2: bool, overflow_checks: bool) -> Option<u128> {
    compute_key_inner(cfg, host_graph, o2, overflow_checks, false)
}

/// Computes a target-dir-independent 128-bit key for an all-immutable proc-macro host stored in `<store>/pm/`:
/// excludes ephemeral `CARGO_TARGET_DIR` paths (`host_graph.paths`, `m.search`) and hashes `OUT_DIR` file contents.
pub(super) fn compute_global_key(cfg: &Cfg, host_graph: &Graph, o2: bool, overflow_checks: bool) -> Option<u128> {
    compute_key_inner(cfg, host_graph, o2, overflow_checks, true)
}

fn compute_key_inner(
    cfg: &Cfg,
    host_graph: &Graph,
    o2: bool,
    overflow_checks: bool,
    global_immutable: bool,
) -> Option<u128> {
    let (lib_dir, _) = crate::sysroot::library_paths(cfg.sysroot.as_deref()).ok()?;
    let sysroot_hash = inc::std_sysroot_source_hash(Path::new(&lib_dir));
    let mut buf = Vec::with_capacity(8192);
    buf.extend_from_slice(if global_immutable { MAGIC_GLOBAL } else { MAGIC });
    buf.extend_from_slice(&inc::compiler_exe_id().to_le_bytes());
    buf.extend_from_slice(&sysroot_hash.to_le_bytes());
    buf.push(u8::from(o2));
    buf.push(u8::from(overflow_checks));
    buf.push(u8::from(super::strip_host_syms()));
    buf.push(u8::from(std::env::var_os("CONCORDE_PM_LOG").is_some()));
    push_str(&mut buf, concorde_load::TargetSpec::HOST.triple);

    buf.extend_from_slice(&(SERVER.len() as u32).to_le_bytes());
    for (name, text) in SERVER {
        push_str(&mut buf, name);
        push_str(&mut buf, text);
    }
    push_str(&mut buf, &abi::generate_bridge_abi(cfg.sysroot.as_deref()));

    buf.extend_from_slice(&(host_graph.user.len() as u32).to_le_bytes());
    for (alias, idx) in &host_graph.user {
        push_str(&mut buf, alias);
        buf.extend_from_slice(&(*idx as u32).to_le_bytes());
    }
    buf.extend_from_slice(&(host_graph.libs.len() as u32).to_le_bytes());
    for (i, m) in host_graph.libs.iter().enumerate() {
        push_str(&mut buf, &m.name);
        push_str(&mut buf, &m.crate_type);
        buf.extend_from_slice(&m.edition.to_le_bytes());
        push_path(&mut buf, &m.root);
        push_str(&mut buf, &m.given);
        buf.push(u8::from(m.overflow_checks));
        push_strs(&mut buf, &m.cfgs);
        push_strs(&mut buf, &m.metadata);
        push_strs(&mut buf, &m.link);
        push_strs(&mut buf, &m.frameworks);
        if !global_immutable {
            push_strs(&mut buf, &m.search);
            push_strs(&mut buf, &m.framework_search);
            buf.extend_from_slice(&(m.env.len() as u32).to_le_bytes());
            for (k, v) in &m.env {
                push_str(&mut buf, k);
                push_str(&mut buf, v);
            }
            if let Some(p) = host_graph.paths.get(i) {
                push_path(&mut buf, p);
            }
        } else {
            let mut env = crate::store::sanitize_prefix_env(&m.env);
            env.sort_unstable();
            buf.extend_from_slice(&(env.len() as u32).to_le_bytes());
            for (k, v) in &env {
                push_str(&mut buf, k);
                push_str(&mut buf, v);
            }
        }
        if let Some(deps) = host_graph.deps.get(i) {
            buf.extend_from_slice(&(deps.len() as u32).to_le_bytes());
            for (dname, didx) in deps {
                push_str(&mut buf, dname);
                buf.extend_from_slice(&(*didx as u32).to_le_bytes());
            }
        }
    }
    Some(inc::hash_bytes_128(&buf))
}

/// Resolves the best proc-macro host cache slot for `host_graph`: prefers the global immutable `<store>/pm/` cache
/// when every crate in `host_graph` is an immutable pure-Rust registry crate, falling back to per-target cache.
pub(super) fn resolve_slot(cfg: &Cfg, host_graph: &Graph, o2: bool, overflow_checks: bool) -> Option<CacheSlot> {
    if is_all_immutable_host_graph(host_graph)
        && let Some(gdir) = global_pm_cache_dir(cfg)
        && let Some(key) = compute_global_key(cfg, host_graph, o2, overflow_checks)
    {
        return Some(CacheSlot { dir: gdir, key, global_immutable: true });
    }
    let dir = cache_dir(cfg)?;
    let key = compute_key(cfg, host_graph, o2, overflow_checks)?;
    Some(CacheSlot { dir, key, global_immutable: false })
}

fn entry_paths(dir: &Path, key: u128) -> (PathBuf, PathBuf, PathBuf) {
    let hex = format!("{key:032x}");
    (dir.join(format!("{hex}.host")), dir.join(format!("{hex}.meta")), dir.join(format!("{hex}.lock")))
}

/// Non-blocking cross-process publish lock (`flock(LOCK_EX | LOCK_NB)`): NEVER blocks (making AB-BA deadlock with
/// `concorde-gpu.lock` impossible!) and prevents two concurrent publishers from interleaving `.host` / `.meta` renames.
pub(super) struct TryLock {
    #[cfg(unix)]
    _file: std::fs::File,
}

pub(super) fn try_lock_key(dir: &Path, key: u128) -> Option<TryLock> {
    let (_, _, lock_path) = entry_paths(dir, key);
    if let Some(parent) = lock_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).ok()?;
    }
    #[cfg(unix)]
    {
        use std::os::unix::io::AsRawFd;
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
            .ok()?;
        // SAFETY: `file` owns a valid open file descriptor.
        if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } == 0 {
            Some(TryLock { _file: file })
        } else {
            None
        }
    }
    #[cfg(not(unix))]
    {
        let _ = lock_path;
        Some(TryLock {})
    }
}

fn collect_out_dir_files(dir: &Path, depth: u8, out: &mut Vec<PathBuf>) {
    if depth > 2 {
        return;
    }
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for entry in rd.flatten() {
        let p = entry.path();
        let Ok(ft) = entry.file_type() else { continue };
        if ft.is_file() {
            out.push(p);
        } else if ft.is_dir() && depth < 2 {
            collect_out_dir_files(&p, depth + 1, out);
        }
    }
}

/// Collects all tracked source, `include_*!`, manifest, and `OUT_DIR` files referenced by `host_graph`.
#[cfg(test)]
pub(super) fn collect_host_input_paths(host_graph: &Graph) -> Vec<PathBuf> {
    collect_host_input_paths_for(host_graph, false)
}

/// Collects all tracked source, `include_*!`, and (for per-target caches) manifest/`OUT_DIR` files referenced by
/// `host_graph`. Global immutable store entries exclude ephemeral `CARGO_TARGET_DIR` manifest/`OUT_DIR` paths
/// (whose `OUT_DIR` file contents are already cryptographically hashed into the global key).
pub(super) fn collect_host_input_paths_for(host_graph: &Graph, global_immutable: bool) -> Vec<PathBuf> {
    let mut paths: Vec<PathBuf> = Vec::with_capacity(host_graph.libs.len() * 4);
    for (i, m) in host_graph.libs.iter().enumerate() {
        let (rs_files, data_files) = crate::modwalk::crate_files_with_data(&m.root, None, false);
        paths.extend(rs_files);
        paths.extend(data_files);
        if m.root.is_file() {
            paths.push(m.root.clone());
        }
        if !global_immutable {
            if let Some(p) = host_graph.paths.get(i)
                && !p.as_os_str().is_empty()
                && p.is_file()
            {
                paths.push(p.clone());
            }
            // Stamp `OUT_DIR` files (e.g. `build.rs`-generated `.rs`/data included via
            // `include!(concat!(env!("OUT_DIR"), ...))`) so an in-place `build.rs` rerun invalidates immediately.
            if let Some((_, out_dir)) = m.env.iter().find(|(k, _)| k == "OUT_DIR") {
                let od = Path::new(out_dir);
                if od.is_dir() {
                    collect_out_dir_files(od, 0, &mut paths);
                }
            }
        }
    }
    paths.sort();
    paths.dedup();
    paths
}

fn encode_stamp(buf: &mut Vec<u8>, st: &FileStamp) {
    push_path(buf, &st.path);
    buf.extend_from_slice(&st.len.to_le_bytes());
    buf.extend_from_slice(&st.mtime_ns.to_le_bytes());
    buf.extend_from_slice(&st.content_hash.to_le_bytes());
}

fn encode_meta(
    key: u128,
    exe_id: u64,
    host_stamp: &FileStamp,
    decls: &[(u32, PmDecl)],
    serial_crates: &[bool],
    inputs: &[FileStamp],
) -> Vec<u8> {
    let mut buf = Vec::with_capacity(512 + decls.len() * 32 + inputs.len() * 96);
    buf.extend_from_slice(MAGIC);
    buf.extend_from_slice(&key.to_le_bytes());
    buf.extend_from_slice(&exe_id.to_le_bytes());
    encode_stamp(&mut buf, host_stamp);
    buf.extend_from_slice(&(decls.len() as u32).to_le_bytes());
    for (krate, d) in decls {
        buf.extend_from_slice(&krate.to_le_bytes());
        buf.push(d.kind);
        buf.extend_from_slice(&d.index.to_le_bytes());
        push_str(&mut buf, &d.name);
        push_strs(&mut buf, &d.attrs);
    }
    buf.extend_from_slice(&(serial_crates.len() as u32).to_le_bytes());
    for &b in serial_crates {
        buf.push(u8::from(b));
    }
    buf.extend_from_slice(&(inputs.len() as u32).to_le_bytes());
    for st in inputs {
        encode_stamp(&mut buf, st);
    }
    let checksum = inc::hash_bytes_128(&buf);
    buf.extend_from_slice(&checksum.to_le_bytes());
    buf
}

struct MetaReader<'a>(&'a [u8], usize);

impl<'a> MetaReader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let s = self.0.get(self.1..self.1.checked_add(n)?)?;
        self.1 += n;
        Some(s)
    }
    fn u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }
    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }
    fn i128(&mut self) -> Option<i128> {
        Some(i128::from_le_bytes(self.take(16)?.try_into().ok()?))
    }
    fn u128(&mut self) -> Option<u128> {
        Some(u128::from_le_bytes(self.take(16)?.try_into().ok()?))
    }
    fn str(&mut self) -> Option<String> {
        let n = self.u64()? as usize;
        std::str::from_utf8(self.take(n)?).ok().map(str::to_owned)
    }
    fn path(&mut self) -> Option<PathBuf> {
        let n = self.u64()? as usize;
        let b = self.take(n)?;
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            Some(PathBuf::from(std::ffi::OsStr::from_bytes(b)))
        }
        #[cfg(not(unix))]
        {
            std::str::from_utf8(b).ok().map(PathBuf::from)
        }
    }
    fn stamp(&mut self) -> Option<FileStamp> {
        Some(FileStamp { path: self.path()?, len: self.u64()?, mtime_ns: self.i128()?, content_hash: self.u128()? })
    }
}

struct DecodedMeta {
    key: u128,
    exe_id: u64,
    host_stamp: FileStamp,
    decls: Vec<(u32, PmDecl)>,
    serial_crates: Vec<bool>,
    inputs: Vec<FileStamp>,
}

fn decode_meta(bytes: &[u8]) -> Option<DecodedMeta> {
    if bytes.len() < MAGIC.len() + 16 {
        return None;
    }
    let payload_len = bytes.len() - 16;
    let stored_sum = u128::from_le_bytes(bytes[payload_len..].try_into().ok()?);
    if inc::hash_bytes_128(&bytes[..payload_len]) != stored_sum {
        return None;
    }
    let mut r = MetaReader(&bytes[..payload_len], 0);
    if r.take(MAGIC.len())? != MAGIC {
        return None;
    }
    let key = r.u128()?;
    let exe_id = r.u64()?;
    let host_stamp = r.stamp()?;
    let n_decls = r.u32()? as usize;
    let mut decls = Vec::with_capacity(n_decls);
    for _ in 0..n_decls {
        let krate = r.u32()?;
        let kind = r.u8()?;
        let index = r.u32()?;
        let name = r.str()?;
        let n_attrs = r.u32()? as usize;
        let mut attrs = Vec::with_capacity(n_attrs);
        for _ in 0..n_attrs {
            attrs.push(r.str()?);
        }
        decls.push((krate, PmDecl { name, kind, index, attrs }));
    }
    let n_serial = r.u32()? as usize;
    let mut serial_crates = Vec::with_capacity(n_serial);
    for _ in 0..n_serial {
        serial_crates.push(r.u8()? != 0);
    }
    let n_inputs = r.u32()? as usize;
    let mut inputs = Vec::with_capacity(n_inputs);
    for _ in 0..n_inputs {
        inputs.push(r.stamp()?);
    }
    if r.1 != payload_len {
        return None;
    }
    Some(DecodedMeta { key, exe_id, host_stamp, decls, serial_crates, inputs })
}

fn all_inputs_unchanged(inputs: &[FileStamp]) -> bool {
    if inputs.len() < 16 {
        return inputs
            .iter()
            .all(|st| matches!(st.check_disk(), StampCheck::UnchangedStat | StampCheck::UnchangedContent));
    }
    const CHUNK: usize = 16;
    let n_chunks = inputs.len().div_ceil(CHUNK);
    let workers = concorde_cpu::Capabilities::global().cpu_threads.clamp(1, 16);
    let ok = AtomicBool::new(true);
    concorde_cpu::shared_pool().for_each_claimed(n_chunks, workers, |ci| {
        if !ok.load(Ordering::Relaxed) {
            return;
        }
        let lo = ci * CHUNK;
        let hi = (lo + CHUNK).min(inputs.len());
        for st in &inputs[lo..hi] {
            if !matches!(st.check_disk(), StampCheck::UnchangedStat | StampCheck::UnchangedContent) {
                ok.store(false, Ordering::Relaxed);
                return;
            }
        }
    });
    ok.load(Ordering::Relaxed)
}

/// Fast lock-free lookup of a verified cached proc-macro host binary (`~0.5 ms` parallel `stat` check).
pub(super) fn lookup(dir: &Path, key: u128) -> Option<CachedHost> {
    let (host_path, meta_path, _) = entry_paths(dir, key);
    let bytes = std::fs::read(&meta_path).ok()?;
    let meta = decode_meta(&bytes)?;
    if meta.key != key || meta.exe_id != inc::compiler_exe_id() {
        return None;
    }
    if !matches!(meta.host_stamp.check_disk_output_at(&host_path), StampCheck::UnchangedStat | StampCheck::UnchangedContent)
    {
        return None;
    }
    if !all_inputs_unchanged(&meta.inputs) {
        return None;
    }
    crate::store::touch_mtime(&host_path);
    crate::store::touch_mtime(&meta_path);
    if std::env::var_os("CONCORDE_PM_LOG").is_some() {
        eprintln!(
            "[pm-cache] HIT {key:032x} ({} macros, {} tracked inputs)",
            meta.decls.len(),
            meta.inputs.len()
        );
    }
    Some(CachedHost { exe: host_path, decls: meta.decls, serial_crates: meta.serial_crates })
}

fn atomic_copy_exe(src: &Path, dst: &Path) -> Result<(), String> {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = dst.with_extension(format!("host.tmp.{}.{seq}", std::process::id()));
    std::fs::copy(src, &tmp).map_err(|e| format!("copy {} -> {}: {e}", src.display(), tmp.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o755));
    }
    std::fs::rename(&tmp, dst).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("rename {} -> {}: {e}", tmp.display(), dst.display())
    })
}

fn atomic_write_bytes(dst: &Path, bytes: &[u8]) -> Result<(), String> {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = dst.with_extension(format!("meta.tmp.{}.{seq}", std::process::id()));
    std::fs::write(&tmp, bytes).map_err(|e| format!("write {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, dst).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("rename {} -> {}: {e}", tmp.display(), dst.display())
    })
}

/// Keeps at most `max_entries` host binaries in `dir`, evicting the oldest entries by mtime.
fn prune_old_entries(dir: &Path, keep_key: u128, max_entries: usize) {
    let keep_stem = format!("{keep_key:032x}");
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let mut entries: Vec<(u128, String)> = Vec::new();
    for e in rd.flatten() {
        let name = e.file_name();
        let Some(s) = name.to_str() else { continue };
        let Some(stem) = s.strip_suffix(".meta") else { continue };
        if stem.len() != 32 {
            continue;
        }
        let mtime = e
            .metadata()
            .ok()
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_nanos());
        entries.push((mtime, stem.to_owned()));
    }
    if entries.len() <= max_entries {
        return;
    }
    entries.sort_by_key(|(mt, _)| *mt);
    let to_drop = entries.len() - max_entries;
    for (_, stem) in entries.into_iter().take(to_drop) {
        if stem == keep_stem {
            continue;
        }
        let _ = std::fs::remove_file(dir.join(format!("{stem}.meta")));
        let _ = std::fs::remove_file(dir.join(format!("{stem}.host")));
        let _ = std::fs::remove_file(dir.join(format!("{stem}.lock")));
    }
}

/// Atomically publishes a freshly built proc-macro host binary and its metadata into `dir`.
/// Callers should hold [`try_lock_key`] (or call [`store_slot_if_missing`]) to serialize concurrent writers.
pub(super) fn store_with_cap(
    dir: &Path,
    key: u128,
    src_exe: &Path,
    decls: &[(u32, PmDecl)],
    serial_crates: &[bool],
    input_paths: &[PathBuf],
    max_entries: usize,
) -> Result<(), String> {
    let exe_len = std::fs::metadata(src_exe).map_or(0, |m| m.len());
    if crate::store::non_world_max_entry_bytes().is_some_and(|cap| exe_len > cap) {
        return Ok(());
    }
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let (host_path, meta_path, _) = entry_paths(dir, key);
    let inputs = inc::stamp_files_parallel(input_paths)?;
    atomic_copy_exe(src_exe, &host_path)?;
    let host_stamp = FileStamp::from_output(&host_path)?;
    let meta_bytes = encode_meta(key, inc::compiler_exe_id(), &host_stamp, decls, serial_crates, &inputs);
    atomic_write_bytes(&meta_path, &meta_bytes)?;
    prune_old_entries(dir, key, max_entries);
    if let Some(store) = crate::store::Store::open_default().filter(|s| s.pm_dir() == dir) {
        store.enforce_budget(&[&host_path, &meta_path]);
    }
    if std::env::var_os("CONCORDE_PM_LOG").is_some() {
        eprintln!(
            "[pm-cache] STORE {key:032x} ({} macros, {} tracked inputs, {} bytes)",
            decls.len(),
            inputs.len(),
            host_stamp.len
        );
    }
    Ok(())
}

#[cfg(test)]
pub(super) fn store(
    dir: &Path,
    key: u128,
    src_exe: &Path,
    decls: &[(u32, PmDecl)],
    serial_crates: &[bool],
    input_paths: &[PathBuf],
) -> Result<(), String> {
    store_with_cap(dir, key, src_exe, decls, serial_crates, input_paths, MAX_CACHE_ENTRIES)
}

/// Non-blockingly publishes the host binary for `slot` if not already published by a concurrent worker.
/// Never blocks on any lock, so holding or awaiting `concorde-gpu.lock` can never AB-BA deadlock.
pub(super) fn store_slot_if_missing_paths(
    slot: &CacheSlot,
    src_exe: &Path,
    decls: &[(u32, PmDecl)],
    serial_crates: &[bool],
    input_paths: &[PathBuf],
) {
    let Some(_guard) = try_lock_key(&slot.dir, slot.key) else { return };
    if lookup(&slot.dir, slot.key).is_some() {
        return;
    }
    let cap = if slot.global_immutable { MAX_GLOBAL_CACHE_ENTRIES } else { MAX_CACHE_ENTRIES };
    let _ = store_with_cap(&slot.dir, slot.key, src_exe, decls, serial_crates, input_paths, cap);
}

/// Non-blockingly publishes the host binary for `slot` from `host_graph` if not already published.
pub(super) fn store_slot_if_missing(
    slot: &CacheSlot,
    src_exe: &Path,
    decls: &[(u32, PmDecl)],
    serial_crates: &[bool],
    host_graph: &Graph,
) {
    let Some(_guard) = try_lock_key(&slot.dir, slot.key) else { return };
    if lookup(&slot.dir, slot.key).is_some() {
        return;
    }
    let input_paths = collect_host_input_paths_for(host_graph, slot.global_immutable);
    let cap = if slot.global_immutable { MAX_GLOBAL_CACHE_ENTRIES } else { MAX_CACHE_ENTRIES };
    let _ = store_with_cap(&slot.dir, slot.key, src_exe, decls, serial_crates, &input_paths, cap);
}

#[cfg(test)]
pub(super) fn store_if_missing_paths(
    dir: &Path,
    key: u128,
    src_exe: &Path,
    decls: &[(u32, PmDecl)],
    serial_crates: &[bool],
    input_paths: &[PathBuf],
) {
    let slot = CacheSlot { dir: dir.to_path_buf(), key, global_immutable: false };
    store_slot_if_missing_paths(&slot, src_exe, decls, serial_crates, input_paths);
}

#[cfg(test)]
pub(super) fn store_if_missing(
    dir: &Path,
    key: u128,
    src_exe: &Path,
    decls: &[(u32, PmDecl)],
    serial_crates: &[bool],
    host_graph: &Graph,
) {
    let slot = CacheSlot { dir: dir.to_path_buf(), key, global_immutable: false };
    store_slot_if_missing(&slot, src_exe, decls, serial_crates, host_graph);
}
