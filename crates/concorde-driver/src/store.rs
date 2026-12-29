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
    pub type_world_count: u64,
    pub std_pack_count: u64,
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

    /// Returns a [`WorldStore`] rooted at `self.root` (`<root>/world/v1/<hh>/<hex>.ccw`).
    pub fn front_world_store(&self) -> WorldStore {
        WorldStore::open_dir(&self.root)
    }

    /// Inspects store disk usage and object counts across `world/`, `tw/` / `typeworld/`, and `std/`.
    pub fn stats(&self) -> StoreStats {
        let mut st = StoreStats { root: self.root.clone(), ..Default::default() };
        walk_dir_stats(&self.root.join("world"), &mut st.world_count, &mut st.total_bytes);
        walk_dir_stats(&self.root.join("tw"), &mut st.type_world_count, &mut st.total_bytes);
        walk_dir_stats(&self.root.join("typeworld"), &mut st.type_world_count, &mut st.total_bytes);
        walk_dir_stats(&self.std_dir(), &mut st.std_pack_count, &mut st.total_bytes);
        st
    }

    /// Removes all cached artifacts (`world`, `tw`, `typeworld`, `std`) under `self.root`, returning bytes reclaimed.
    pub fn clear(&self) -> Result<u64, String> {
        let before = self.stats().total_bytes;
        for sub in ["world", "tw", "typeworld", "std"] {
            let p = self.root.join(sub);
            if p.exists() {
                std::fs::remove_dir_all(&p).map_err(|e| format!("{}: {e}", p.display()))?;
            }
        }
        Ok(before)
    }
}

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
    Some((snap, ws.image_path(&key)))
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
    let file_hashes: Vec<[u8; 32]> = if files.len() < 16 {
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

/// Optional diagnostic hook logging immutable crate store keys when `CONCORDE_STORE_DEBUG=1` is set (0 ns when unset).
pub(crate) fn debug_log_crate_keys(cfg: &Cfg, graph: &Graph) {
    if std::env::var_os("CONCORDE_STORE_DEBUG").is_none() || graph.libs.is_empty() {
        return;
    }
    let keys = compute_crate_keys(cfg, graph);
    let immutable = keys.iter().filter(|k| k.is_some()).count();
    eprintln!("[store] crate graph: {immutable}/{} immutable store-keyed crates", graph.libs.len());
}

/// CLI handler for `concorde store [status | clear | hash <crate-root>]`.
pub fn run_store_cli(args: &[String]) -> Result<(), String> {
    let sub = args.first().map(String::as_str).unwrap_or("status");
    let root = Store::default_root();
    let store = Store::at(root);
    match sub {
        "status" => {
            let st = store.stats();
            let disabled = if Store::is_disabled() { " (disabled via CONCORDE_NO_STORE)" } else { "" };
            println!(
                "concorde store: {}{disabled}\n\
                 \x20 world (.ccw):   {}\n\
                 \x20 type (.cctw):   {}\n\
                 \x20 std packs:      {}\n\
                 \x20 size:           {:.2} MiB ({} bytes)",
                st.root.display(),
                st.world_count,
                st.type_world_count,
                st.std_pack_count,
                (st.total_bytes as f64) / (1024.0 * 1024.0),
                st.total_bytes
            );
            Ok(())
        }
        "clear" => {
            let freed = store.clear()?;
            println!(
                "cleared concorde store at {} (reclaimed {:.2} MiB)",
                store.root().display(),
                (freed as f64) / (1024.0 * 1024.0)
            );
            Ok(())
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
            println!(
                "path: {}\n  files:     {n_files}\n  immutable: {immutable}\n  tree_hash: {}\n  store_key: {}",
                p.display(),
                hex_encode(&tree_hash),
                key.to_hex()
            );
            Ok(())
        }
        other => Err(format!(
            "unknown `concorde store` subcommand `{other}` (expected `status`, `clear`, or `hash`)"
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
}
