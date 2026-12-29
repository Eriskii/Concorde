//! Persistent World Store front-end (`P1-1A`): relocatable, zero-copy `mmap`-able Crate Prefix
//! Images (`.ccw`) keyed by content-addressed BLAKE3-256 [`StoreKey`].
//!
//! Designed for immutable `std` + Cargo registry crates so cold builds mount pre-parsed,
//! pre-expanded crate prefixes directly from `~/.concorde/store` via `mmap(PROT_READ)` with zero
//! heap deserialization, embedded 96%-dense [`MmapElasticTable`] symbol/def indexes, and atomic
//! crash-safe publication (`rename(2)`).
//!
//! Environment overrides:
//! - `CONCORDE_STORE_DIR`: custom root directory (defaults to `$HOME/.concorde/store`).
//! - `CONCORDE_NO_STORE=1`: completely disables disk store lookup/publish.

use crate::run::{Front, Options};
use crate::snapshot::{
    FrontSnapshot, SNAPSHOT_MAGIC, SNAPSHOT_SCHEMA_VERSION, run_from_snapshot, run_from_snapshot_with,
};
use concorde_expand::driver::Expander;
use concorde_load::elastic_hash::{
    Blake3Hasher, MmapElasticTable, blake3_hash, blake3_hash_parallel, crc32c_update,
};
use concorde_load::{LibCrate, MappedFile, StdTier};
use std::fmt;
use std::io::Write;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// Binary magic header for Concorde² World Store Crate Prefix Images (`.ccw`).
pub const WORLD_STORE_MAGIC: [u8; 8] = *b"CCWORLD1";
/// Container format version for `.ccw` images.
pub const WORLD_STORE_VERSION: u32 = 1;
/// ABI / schema version mixed into every [`StoreKey`] (bump on incompatible front-end IR changes).
pub const WORLD_STORE_ABI_VERSION: u32 = 1;

/// Environment variable overriding the default `~/.concorde/store` root directory.
pub const ENV_STORE_DIR: &str = "CONCORDE_STORE_DIR";
/// Environment variable disabling World Store reads and writes when set to `"1"` or `"true"`.
pub const ENV_NO_STORE: &str = "CONCORDE_NO_STORE";

const CCW_HDR_BYTES: usize = 128;
const CCW_TRAILER_BYTES: usize = 32;
const CCW_DEFAULT_ELASTIC_LOAD: f64 = 0.96;

const FLAG_HAS_SNAPSHOT: u32 = 1 << 0;
const FLAG_HAS_SYM_TABLE: u32 = 1 << 1;
const FLAG_HAS_DEF_TABLE: u32 = 1 << 2;
const FLAG_HAS_STR_POOL: u32 = 1 << 3;

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

// ---------------------------------------------------------------------------
// Content-addressed BLAKE3-256 `StoreKey`
// ---------------------------------------------------------------------------

/// 256-bit content-addressed BLAKE3 key identifying an immutable crate prefix image in the
/// World Store (`~/.concorde/store/world/v1/<hh>/<hex>.ccw`).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct StoreKey(pub [u8; 32]);

/// Inputs hashed deterministically into a [`StoreKey`].
///
/// `cfgs` and `dep_keys` are sorted before hashing so caller iteration order never causes spurious
/// cache misses.
#[derive(Clone, Copy, Debug)]
pub struct StoreKeyInputs<'a> {
    pub abi_ver: u32,
    pub target: &'a str,
    pub opt_level: &'a str,
    pub panic_strategy: &'a str,
    pub edition: u16,
    pub crate_name: &'a str,
    pub src_hash: [u8; 32],
    pub cfgs: &'a [&'a str],
    pub dep_keys: &'a [StoreKey],
}

/// Per-crate stamp hashed positionally into a [`RegistryPrefixKeyInputs`] for an immutable
/// `std + Cargo registry` prefix image (`P1-1A` Phase 2).
#[derive(Clone, Copy, Debug)]
pub struct RegistryCrateStamp<'a> {
    pub name: &'a str,
    pub edition: u16,
    /// Per-crate content-addressed [`StoreKey`] (source tree + cfgs + transitive deps).
    pub store_key: StoreKey,
    /// Compile-time environment variables (`OUT_DIR`, `CARGO_PKG_VERSION`, etc.).
    pub env: &'a [(String, String)],
    /// Positional `(extern_name, prefix_lib_idx)` edges into the immutable prefix `0..P`.
    pub externs: &'a [(String, usize)],
}

/// Complete canonical inputs identifying a combined `std + immutable Cargo registry` `.ccw`
/// prefix image (`opts.libs[0..P]`).
#[derive(Clone, Copy, Debug)]
pub struct RegistryPrefixKeyInputs<'a> {
    pub abi_ver: u32,
    pub compiler_id: u64,
    pub target: &'a str,
    pub std_sysroot_hash: [u8; 32],
    pub std_tier: StdTier,
    pub bodies: bool,
    pub lazy_std_bodies: bool,
    pub test: bool,
    pub proc_macro: bool,
    pub lazy: bool,
    /// Immutable prefix crates in exact positional `opts.libs[0..P]` topological order.
    pub crates: &'a [RegistryCrateStamp<'a>],
}

impl StoreKey {
    /// Computes the canonical BLAKE3-256 [`StoreKey`] for a combined `std + immutable Cargo
    /// registry` prefix (`opts.libs[0..P]`).
    ///
    /// Preserves positional crate order (matching [`FrontSnapshot`] `prefix_lib_count` indexing)
    /// while canonicalizing per-crate `env` and `externs` so iteration order never causes spurious
    /// misses. Any 1-byte source/env/cfg/dep change in any prefix crate yields a distinct key.
    pub fn for_registry_prefix(inputs: &RegistryPrefixKeyInputs<'_>) -> Self {
        let mut h = Blake3Hasher::new();
        h.update(b"concorde.world_store.registry_prefix.v1\0");
        h.update_u32(inputs.abi_ver);
        h.update_u32(SNAPSHOT_SCHEMA_VERSION);
        h.update_u64(inputs.compiler_id);
        h.update_len_bytes(inputs.target.as_bytes());
        h.update(&inputs.std_sysroot_hash);
        h.update_len_bytes(inputs.std_tier.tag().as_bytes());
        let flags = u32::from(inputs.bodies)
            | (u32::from(inputs.lazy_std_bodies) << 1)
            | (u32::from(inputs.test) << 2)
            | (u32::from(inputs.proc_macro) << 3)
            | (u32::from(inputs.lazy) << 4);
        h.update_u32(flags);

        h.update_u64(inputs.crates.len() as u64);
        for c in inputs.crates {
            h.update_len_bytes(c.name.as_bytes());
            h.update_u32(c.edition as u32);
            h.update(&c.store_key.0);

            let mut env: Vec<(&str, &str)> = c.env.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
            env.sort_unstable();
            h.update_u64(env.len() as u64);
            for (k, v) in env {
                h.update_len_bytes(k.as_bytes());
                h.update_len_bytes(v.as_bytes());
            }

            let mut exts: Vec<(&str, usize)> = c.externs.iter().map(|(n, i)| (n.as_str(), *i)).collect();
            exts.sort_unstable();
            h.update_u64(exts.len() as u64);
            for (n, idx) in exts {
                h.update_len_bytes(n.as_bytes());
                h.update_u64(idx as u64);
            }
        }
        StoreKey(h.finalize())
    }

    /// Derives the combined `std + immutable registry` prefix [`StoreKey`] directly from front-end
    /// [`Options`] and the per-crate [`StoreKey`]s of `opts.libs[0..prefix_crate_keys.len()]`.
    pub fn for_registry_prefix_from_opts(
        compiler_id: u64,
        std_sysroot_hash: [u8; 32],
        opts: &Options,
        prefix_crate_keys: &[StoreKey],
    ) -> Self {
        let p = prefix_crate_keys.len().min(opts.libs.len());
        let stamps: Vec<RegistryCrateStamp<'_>> = opts.libs[..p]
            .iter()
            .zip(prefix_crate_keys)
            .map(|(lib, &store_key)| RegistryCrateStamp {
                name: lib.krate.name.as_str(),
                edition: lib.krate.edition,
                store_key,
                env: lib.env.as_slice(),
                externs: lib.externs.as_slice(),
            })
            .collect();
        Self::for_registry_prefix(&RegistryPrefixKeyInputs {
            abi_ver: WORLD_STORE_ABI_VERSION,
            compiler_id,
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

    /// Computes the canonical BLAKE3-256 [`StoreKey`] for a crate prefix configuration.
    pub fn compute(inputs: &StoreKeyInputs<'_>) -> Self {
        let mut h = Blake3Hasher::new();
        h.update(b"concorde.world_store.key.v1\0");
        h.update_u32(inputs.abi_ver);
        h.update_len_bytes(inputs.target.as_bytes());
        h.update_len_bytes(inputs.opt_level.as_bytes());
        h.update_len_bytes(inputs.panic_strategy.as_bytes());
        h.update_u32(inputs.edition as u32);
        h.update_len_bytes(inputs.crate_name.as_bytes());
        h.update(&inputs.src_hash);

        // Canonicalize cfgs: sort + deduplicate so reordering never invalidates the key.
        let mut cfgs: Vec<&str> = inputs.cfgs.to_vec();
        cfgs.sort_unstable();
        cfgs.dedup();
        h.update_u64(cfgs.len() as u64);
        for c in cfgs {
            h.update_len_bytes(c.as_bytes());
        }

        // Canonicalize transitive dependency keys: sort so dep enumeration order is irrelevant.
        let mut deps: Vec<StoreKey> = inputs.dep_keys.to_vec();
        deps.sort_unstable();
        h.update_u64(deps.len() as u64);
        for d in deps {
            h.update(&d.0);
        }

        StoreKey(h.finalize())
    }

    /// Convenience helper deriving a [`StoreKey`] directly from front-end [`Options`].
    pub fn from_front_options(
        opts: &Options,
        crate_name: &str,
        edition: u16,
        opt_level: &str,
        panic_strategy: &str,
        src_hash: [u8; 32],
        extra_cfgs: &[&str],
        dep_keys: &[StoreKey],
    ) -> Self {
        let mut cfgs: Vec<String> = extra_cfgs.iter().map(|s| (*s).to_string()).collect();
        cfgs.push(format!("concorde.std_tier={:?}", opts.std_tier));
        cfgs.push(format!("concorde.bodies={}", u8::from(opts.bodies)));
        cfgs.push(format!("concorde.lazy_std_bodies={}", u8::from(opts.lazy_std_bodies)));
        cfgs.push(format!("concorde.test={}", u8::from(opts.test)));
        cfgs.push(format!("concorde.proc_macro={}", u8::from(opts.proc_macro)));
        cfgs.push(format!("concorde.lazy={}", u8::from(opts.lazy)));
        let cfg_refs: Vec<&str> = cfgs.iter().map(String::as_str).collect();
        Self::compute(&StoreKeyInputs {
            abi_ver: WORLD_STORE_ABI_VERSION,
            target: opts.target.triple,
            opt_level,
            panic_strategy,
            edition,
            crate_name,
            src_hash,
            cfgs: &cfg_refs,
            dep_keys,
        })
    }

    /// Order-independent BLAKE3-256 digest of a crate's source files `(relative_path, content)`.
    pub fn hash_source_tree(files: &[(&str, &[u8])]) -> [u8; 32] {
        let mut sorted: Vec<(&str, &[u8])> = files.to_vec();
        sorted.sort_unstable_by_key(|&(path, _)| path);
        let mut h = Blake3Hasher::new();
        h.update(b"concorde.world_store.src_tree.v1\0");
        h.update_u64(sorted.len() as u64);
        for (path, bytes) in sorted {
            h.update_len_bytes(path.as_bytes());
            h.update_len_bytes(bytes);
        }
        h.finalize()
    }

    /// Recursively walks `root` and computes a deterministic BLAKE3-256 digest over all regular
    /// files (sorted by relative UTF-8 path).
    pub fn hash_source_dir(root: &Path) -> Result<[u8; 32], String> {
        let mut rel_paths = Vec::new();
        collect_files_recursive(root, root, &mut rel_paths)?;
        rel_paths.sort_unstable();
        let mut h = Blake3Hasher::new();
        h.update(b"concorde.world_store.src_tree.v1\0");
        h.update_u64(rel_paths.len() as u64);
        for rel in &rel_paths {
            let full = root.join(rel);
            let data = std::fs::read(&full).map_err(|e| format!("read {}: {e}", full.display()))?;
            h.update_len_bytes(rel.as_bytes());
            h.update_len_bytes(&data);
        }
        Ok(h.finalize())
    }

    #[inline]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// Encodes the 32-byte key as 64 lowercase hexadecimal characters.
    pub fn to_hex(&self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = String::with_capacity(64);
        for &b in &self.0 {
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0F) as usize] as char);
        }
        out
    }

    /// Decodes a 64-character hexadecimal string back into a [`StoreKey`].
    pub fn from_hex(hex: &str) -> Result<Self, String> {
        let raw = hex.as_bytes();
        if raw.len() != 64 {
            return Err(format!("invalid StoreKey hex length {} (expected 64)", raw.len()));
        }
        let nibble = |b: u8| -> Result<u8, String> {
            match b {
                b'0'..=b'9' => Ok(b - b'0'),
                b'a'..=b'f' => Ok(b - b'a' + 10),
                b'A'..=b'F' => Ok(b - b'A' + 10),
                _ => Err(format!("invalid hex byte {b:#04x} in StoreKey")),
            }
        };
        let mut bytes = [0u8; 32];
        for i in 0..32 {
            bytes[i] = (nibble(raw[i * 2])? << 4) | nibble(raw[i * 2 + 1])?;
        }
        Ok(StoreKey(bytes))
    }
}

impl fmt::Display for StoreKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex())
    }
}

impl fmt::Debug for StoreKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "StoreKey({})", &self.to_hex()[..16])
    }
}

fn collect_files_recursive(base: &Path, dir: &Path, out: &mut Vec<String>) -> Result<(), String> {
    let entries = std::fs::read_dir(dir).map_err(|e| format!("read_dir {}: {e}", dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("read_dir entry {}: {e}", dir.display()))?;
        let path = entry.path();
        let ftype = entry.file_type().map_err(|e| format!("file_type {}: {e}", path.display()))?;
        if ftype.is_dir() {
            collect_files_recursive(base, &path, out)?;
        } else if ftype.is_file() {
            let rel = path
                .strip_prefix(base)
                .map_err(|e| format!("strip_prefix {}: {e}", path.display()))?
                .to_string_lossy()
                .replace('\\', "/");
            out.push(rel);
        }
    }
    Ok(())
}

/// Deterministic 64-bit hash key for symbol-name lookup inside a `.ccw` [`MmapElasticTable`].
#[inline]
pub fn hash_symbol_name(name: &str) -> u64 {
    let d = blake3_hash(name.as_bytes());
    u64::from_le_bytes(d[0..8].try_into().unwrap())
}

/// Deterministic 64-bit hash key for `(crate_name, def_path)` lookup inside a `.ccw`
/// [`MmapElasticTable`].
#[inline]
pub fn hash_def_path(crate_name: &str, def_path: &str) -> u64 {
    let mut h = Blake3Hasher::new();
    h.update_len_bytes(crate_name.as_bytes());
    h.update_len_bytes(def_path.as_bytes());
    let d = h.finalize();
    u64::from_le_bytes(d[0..8].try_into().unwrap())
}

// ---------------------------------------------------------------------------
// Relocatable `.ccw` Crate Prefix Image Builder & Zero-Copy View
// ---------------------------------------------------------------------------

/// Builder producing a relocatable, 8-byte-aligned, CRC32C + BLAKE3-256 verified `.ccw` Crate
/// Prefix Image containing embedded 96%-dense [`MmapElasticTable`] symbol/def indexes and an
/// optional zero-copy [`FrontSnapshot`] prefix payload.
pub struct CratePrefixBuilder {
    key: StoreKey,
    abi_ver: u32,
    elastic_load: f64,
    str_pool: Vec<u8>,
    sym_entries: Vec<(u64, u64)>,
    def_entries: Vec<(u64, u64)>,
    snapshot_bytes: Option<Vec<u8>>,
}

impl CratePrefixBuilder {
    pub fn new(key: StoreKey) -> Self {
        Self {
            key,
            abi_ver: WORLD_STORE_ABI_VERSION,
            elastic_load: CCW_DEFAULT_ELASTIC_LOAD,
            str_pool: Vec::new(),
            sym_entries: Vec::new(),
            def_entries: Vec::new(),
            snapshot_bytes: None,
        }
    }

    pub fn with_abi_version(mut self, abi_ver: u32) -> Self {
        self.abi_ver = abi_ver;
        self
    }

    pub fn with_load_factor(mut self, load_factor: f64) -> Self {
        self.elastic_load = load_factor.clamp(0.50, 0.99);
        self
    }

    /// Registers a symbol `(name -> sym_id)` into the embedded string pool and symbol
    /// [`MmapElasticTable`]. Stored value packs `(sym_id: u32, str_off: u32)` for collision-proof
    /// verification on zero-copy lookup.
    pub fn add_symbol(&mut self, name: &str, sym_id: u32) -> &mut Self {
        let str_off = self.str_pool.len() as u32;
        let len_u32 = u32::try_from(name.len()).expect("symbol name exceeds u32::MAX");
        self.str_pool.extend_from_slice(&len_u32.to_le_bytes());
        self.str_pool.extend_from_slice(name.as_bytes());
        let packed = (sym_id as u64) | ((str_off as u64) << 32);
        self.sym_entries.push((hash_symbol_name(name), packed));
        self
    }

    /// Registers a definition `(crate_name, def_path) -> (crate_idx, def_id)` into the embedded
    /// definition [`MmapElasticTable`].
    pub fn add_def(&mut self, crate_name: &str, def_path: &str, crate_idx: u32, def_id: u32) -> &mut Self {
        let packed = (crate_idx as u64) | ((def_id as u64) << 32);
        self.def_entries.push((hash_def_path(crate_name, def_path), packed));
        self
    }

    /// Inserts a pre-hashed `(key, val)` pair directly into the symbol table.
    pub fn add_raw_symbol_entry(&mut self, key: u64, val: u64) -> &mut Self {
        self.sym_entries.push((key, val));
        self
    }

    /// Inserts a pre-hashed `(key, val)` pair directly into the def table.
    pub fn add_raw_def_entry(&mut self, key: u64, val: u64) -> &mut Self {
        self.def_entries.push((key, val));
        self
    }

    /// Embeds a [`FrontSnapshot`] into the `.ccw` image for zero-copy `mmap` sub-range mounting.
    pub fn with_front_snapshot(mut self, snap: &FrontSnapshot) -> Self {
        self.snapshot_bytes = Some(snap.to_bytes());
        self
    }

    /// Embeds pre-serialized [`FrontSnapshot`] bytes directly into the `.ccw` image.
    pub fn with_front_snapshot_bytes(mut self, bytes: Vec<u8>) -> Self {
        self.snapshot_bytes = Some(bytes);
        self
    }

    /// Finalizes the relocatable `.ccw` binary image (128-byte header + aligned sections +
    /// CRC32C header check + trailing 32-byte BLAKE3-256 full-image digest).
    pub fn build(self) -> Vec<u8> {
        let sym_bytes = if self.sym_entries.is_empty() {
            Vec::new()
        } else {
            MmapElasticTable::build(&self.sym_entries, self.elastic_load)
        };
        let def_bytes = if self.def_entries.is_empty() {
            Vec::new()
        } else {
            MmapElasticTable::build(&self.def_entries, self.elastic_load)
        };
        let snap_bytes = self.snapshot_bytes.unwrap_or_default();

        let mut flags = 0u32;
        if !snap_bytes.is_empty() {
            flags |= FLAG_HAS_SNAPSHOT;
        }
        if !sym_bytes.is_empty() {
            flags |= FLAG_HAS_SYM_TABLE;
        }
        if !def_bytes.is_empty() {
            flags |= FLAG_HAS_DEF_TABLE;
        }
        if !self.str_pool.is_empty() {
            flags |= FLAG_HAS_STR_POOL;
        }

        let align8 = |n: usize| (n + 7) & !7;
        let sym_off = CCW_HDR_BYTES;
        let sym_len = sym_bytes.len();
        let def_off = align8(sym_off + sym_len);
        let def_len = def_bytes.len();
        let str_off = align8(def_off + def_len);
        let str_len = self.str_pool.len();
        let snap_off = align8(str_off + str_len);
        let snap_len = snap_bytes.len();
        let body_end = align8(snap_off + snap_len);
        let total_bytes = body_end + CCW_TRAILER_BYTES;

        let mut out = vec![0u8; total_bytes];
        out[0..8].copy_from_slice(&WORLD_STORE_MAGIC);
        out[8..12].copy_from_slice(&WORLD_STORE_VERSION.to_le_bytes());
        out[12..16].copy_from_slice(&self.abi_ver.to_le_bytes());
        out[16..20].copy_from_slice(&flags.to_le_bytes());
        // [20..24] reserved for header_crc32c, written below.
        out[24..56].copy_from_slice(&self.key.0);
        out[56..64].copy_from_slice(&(total_bytes as u64).to_le_bytes());
        out[64..72].copy_from_slice(&(sym_off as u64).to_le_bytes());
        out[72..80].copy_from_slice(&(sym_len as u64).to_le_bytes());
        out[80..88].copy_from_slice(&(def_off as u64).to_le_bytes());
        out[88..96].copy_from_slice(&(def_len as u64).to_le_bytes());
        out[96..104].copy_from_slice(&(str_off as u64).to_le_bytes());
        out[104..112].copy_from_slice(&(str_len as u64).to_le_bytes());
        out[112..120].copy_from_slice(&(snap_off as u64).to_le_bytes());
        out[120..128].copy_from_slice(&(snap_len as u64).to_le_bytes());

        let hc = header_crc32c(&out[..CCW_HDR_BYTES]);
        out[20..24].copy_from_slice(&hc.to_le_bytes());

        if sym_len > 0 {
            out[sym_off..sym_off + sym_len].copy_from_slice(&sym_bytes);
        }
        if def_len > 0 {
            out[def_off..def_off + def_len].copy_from_slice(&def_bytes);
        }
        if str_len > 0 {
            out[str_off..str_off + str_len].copy_from_slice(&self.str_pool);
        }
        if snap_len > 0 {
            out[snap_off..snap_off + snap_len].copy_from_slice(&snap_bytes);
        }

        let digest = blake3_hash_parallel(&out[..body_end]);
        out[body_end..total_bytes].copy_from_slice(&digest);
        out
    }
}

#[inline]
fn header_crc32c(hdr: &[u8]) -> u32 {
    let c = crc32c_update(!0u32, &hdr[0..20]);
    !crc32c_update(c, &hdr[24..CCW_HDR_BYTES])
}

#[derive(Clone, Debug)]
struct CcwParsedHeader {
    abi_ver: u32,
    flags: u32,
    key: StoreKey,
    total_bytes: usize,
    sym_range: Range<usize>,
    def_range: Range<usize>,
    str_range: Range<usize>,
    snap_range: Range<usize>,
}

fn parse_ccw_header(bytes: &[u8]) -> Result<CcwParsedHeader, String> {
    if bytes.len() < CCW_HDR_BYTES + CCW_TRAILER_BYTES {
        return Err("CratePrefixImage truncated header".into());
    }
    if bytes[0..8] != WORLD_STORE_MAGIC {
        return Err("CratePrefixImage invalid magic (expected CCWORLD1)".into());
    }
    let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    if version != WORLD_STORE_VERSION {
        return Err(format!("CratePrefixImage unsupported version {version}"));
    }
    let abi_ver = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
    let flags = u32::from_le_bytes(bytes[16..20].try_into().unwrap());
    let stored_hc = u32::from_le_bytes(bytes[20..24].try_into().unwrap());
    let actual_hc = header_crc32c(&bytes[..CCW_HDR_BYTES]);
    if stored_hc != actual_hc {
        return Err(format!(
            "CratePrefixImage header CRC32C mismatch: expected {stored_hc:#010x}, got {actual_hc:#010x}"
        ));
    }
    let key = StoreKey(bytes[24..56].try_into().unwrap());
    let total_bytes = u64::from_le_bytes(bytes[56..64].try_into().unwrap()) as usize;
    if total_bytes < CCW_HDR_BYTES + CCW_TRAILER_BYTES || total_bytes > bytes.len() {
        return Err(format!(
            "CratePrefixImage size mismatch: header claims {total_bytes} bytes, buffer has {}",
            bytes.len()
        ));
    }
    let body_end = total_bytes - CCW_TRAILER_BYTES;
    let check_range = |off_idx: usize, len_idx: usize, name: &str| -> Result<Range<usize>, String> {
        let off = u64::from_le_bytes(bytes[off_idx..off_idx + 8].try_into().unwrap()) as usize;
        let len = u64::from_le_bytes(bytes[len_idx..len_idx + 8].try_into().unwrap()) as usize;
        if len == 0 {
            return Ok(0..0);
        }
        let end = off.checked_add(len).ok_or_else(|| format!("CratePrefixImage {name} overflow"))?;
        if off < CCW_HDR_BYTES || end > body_end {
            return Err(format!("CratePrefixImage {name} range {off}..{end} out of bounds"));
        }
        Ok(off..end)
    };
    let sym_range = check_range(64, 72, "sym_table")?;
    let def_range = check_range(80, 88, "def_table")?;
    let str_range = check_range(96, 104, "str_pool")?;
    let snap_range = check_range(112, 120, "snapshot")?;

    Ok(CcwParsedHeader { abi_ver, flags, key, total_bytes, sym_range, def_range, str_range, snap_range })
}

/// Relocatable, zero-copy view over a `.ccw` Crate Prefix Image byte slice (`mmap`, `SharedBytes`,
/// or `Vec<u8>`), with zero heap allocations on mount or lookup.
#[derive(Clone, Debug)]
pub struct CratePrefixImage<'a> {
    raw: &'a [u8],
    hdr: CcwParsedHeader,
    sym_table: Option<MmapElasticTable<'a>>,
    def_table: Option<MmapElasticTable<'a>>,
    str_pool: &'a [u8],
}

impl<'a> CratePrefixImage<'a> {
    /// Mounts a `.ccw` image zero-copy and verifies header CRC32C, full BLAKE3-256 trailer digest,
    /// and embedded [`MmapElasticTable`] descriptors.
    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self, String> {
        Self::mount_inner(bytes, true)
    }

    /// Mounts a trusted `.ccw` image zero-copy (`< 0.05 ms`), verifying header CRC32C and section
    /// bounds without re-hashing the full bulk payload via BLAKE3.
    pub fn from_bytes_trusted(bytes: &'a [u8]) -> Result<Self, String> {
        Self::mount_inner(bytes, false)
    }

    fn mount_inner(bytes: &'a [u8], verify_blake3: bool) -> Result<Self, String> {
        let hdr = parse_ccw_header(bytes)?;
        let raw = &bytes[..hdr.total_bytes];
        let body_end = hdr.total_bytes - CCW_TRAILER_BYTES;
        if verify_blake3 {
            let expected = &raw[body_end..hdr.total_bytes];
            let actual = blake3_hash_parallel(&raw[..body_end]);
            if actual.as_slice() != expected {
                return Err("CratePrefixImage BLAKE3-256 integrity mismatch".into());
            }
        }
        let sym_table = if !hdr.sym_range.is_empty() {
            let s = &raw[hdr.sym_range.clone()];
            Some(if verify_blake3 {
                MmapElasticTable::from_bytes(s)?
            } else {
                MmapElasticTable::from_bytes_unchecked(s)?
            })
        } else {
            None
        };
        let def_table = if !hdr.def_range.is_empty() {
            let d = &raw[hdr.def_range.clone()];
            Some(if verify_blake3 {
                MmapElasticTable::from_bytes(d)?
            } else {
                MmapElasticTable::from_bytes_unchecked(d)?
            })
        } else {
            None
        };
        let str_pool = if !hdr.str_range.is_empty() { &raw[hdr.str_range.clone()] } else { &[] };
        Ok(Self { raw, hdr, sym_table, def_table, str_pool })
    }

    #[inline]
    pub fn store_key(&self) -> StoreKey {
        self.hdr.key
    }

    #[inline]
    pub fn abi_version(&self) -> u32 {
        self.hdr.abi_ver
    }

    #[inline]
    pub fn flags(&self) -> u32 {
        self.hdr.flags
    }

    #[inline]
    pub fn as_bytes(&self) -> &'a [u8] {
        self.raw
    }

    #[inline]
    pub fn sym_table(&self) -> Option<&MmapElasticTable<'a>> {
        self.sym_table.as_ref()
    }

    #[inline]
    pub fn def_table(&self) -> Option<&MmapElasticTable<'a>> {
        self.def_table.as_ref()
    }

    /// Reads a length-prefixed UTF-8 string stored at byte offset `str_off` in the string pool.
    #[inline]
    pub fn symbol_str_at(&self, str_off: u32) -> Option<&'a str> {
        let off = str_off as usize;
        if off + 4 > self.str_pool.len() {
            return None;
        }
        let len = u32::from_le_bytes(self.str_pool[off..off + 4].try_into().unwrap()) as usize;
        let end = off.checked_add(4)?.checked_add(len)?;
        if end > self.str_pool.len() {
            return None;
        }
        std::str::from_utf8(&self.str_pool[off + 4..end]).ok()
    }

    /// Zero-allocation `O(1)` symbol lookup verified against the embedded string pool.
    #[inline]
    pub fn lookup_symbol(&self, name: &str) -> Option<u32> {
        let (sym_id, str_off) = self.sym_table.as_ref()?.get_pair(hash_symbol_name(name))?;
        if self.str_pool.is_empty() || self.symbol_str_at(str_off) == Some(name) { Some(sym_id) } else { None }
    }

    /// Zero-allocation `O(1)` definition lookup returning `(crate_idx, def_id)`.
    #[inline]
    pub fn lookup_def(&self, crate_name: &str, def_path: &str) -> Option<(u32, u32)> {
        self.def_table.as_ref()?.get_pair(hash_def_path(crate_name, def_path))
    }

    /// Byte slice of the embedded [`FrontSnapshot`], if present.
    #[inline]
    pub fn front_snapshot_bytes(&self) -> Option<&'a [u8]> {
        if self.hdr.snap_range.is_empty() { None } else { Some(&self.raw[self.hdr.snap_range.clone()]) }
    }

    /// Byte range of the embedded [`FrontSnapshot`] relative to the start of this `.ccw` image.
    #[inline]
    pub fn front_snapshot_range(&self) -> Option<Range<usize>> {
        if self.hdr.snap_range.is_empty() { None } else { Some(self.hdr.snap_range.clone()) }
    }
}

// ---------------------------------------------------------------------------
// Memory-Mapped Owned `.ccw` Image (`MappedWorldImage`)
// ---------------------------------------------------------------------------

/// Read-only memory-mapped `.ccw` Crate Prefix Image backed by `Arc<MappedFile>`.
///
/// Shares the exact same `mmap` pages directly with [`FrontSnapshot`] via
/// [`MappedWorldImage::mount_front_snapshot`] with zero kernel or heap payload copies.
#[derive(Clone)]
pub struct MappedWorldImage {
    mapped: Arc<MappedFile>,
    hdr: CcwParsedHeader,
}

impl MappedWorldImage {
    /// Memory-maps a `.ccw` file read-only (`PROT_READ | MAP_PRIVATE`) and validates its header
    /// (plus full BLAKE3-256 trailer digest when `verify_blake3 == true`).
    pub fn open(path: impl AsRef<Path>, verify_blake3: bool) -> Result<Self, String> {
        let mapped = Arc::new(MappedFile::open(path.as_ref())?);
        let bytes = mapped.as_slice();
        let img = if verify_blake3 {
            CratePrefixImage::from_bytes(bytes)?
        } else {
            CratePrefixImage::from_bytes_trusted(bytes)?
        };
        let hdr = img.hdr;
        Ok(Self { mapped, hdr })
    }

    /// Returns a zero-copy [`CratePrefixImage`] view borrowing directly from the `mmap`.
    #[inline]
    pub fn image(&self) -> Result<CratePrefixImage<'_>, String> {
        CratePrefixImage::from_bytes_trusted(self.mapped.as_slice())
    }

    #[inline]
    pub fn store_key(&self) -> StoreKey {
        self.hdr.key
    }

    #[inline]
    pub fn abi_version(&self) -> u32 {
        self.hdr.abi_ver
    }

    #[inline]
    pub fn len_bytes(&self) -> usize {
        self.hdr.total_bytes
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.mapped.as_slice()[..self.hdr.total_bytes]
    }

    /// Mounts the embedded [`FrontSnapshot`] directly over the shared `Arc<MappedFile>` sub-range
    /// with **zero byte copies**.
    pub fn mount_front_snapshot(&self, verify_checksum: bool) -> Result<Option<FrontSnapshot>, String> {
        if self.hdr.snap_range.is_empty() {
            return Ok(None);
        }
        let snap =
            FrontSnapshot::from_mmap_slice(Arc::clone(&self.mapped), self.hdr.snap_range.clone(), verify_checksum)?;
        Ok(Some(snap))
    }

    /// Mounts the embedded [`FrontSnapshot`] zero-copy and extends it with `extra_libs` + `opts`
    /// (e.g. dirty workspace crates and the user crate).
    pub fn run_from_image(&self, extra_libs: &[LibCrate], opts: &Options, t0: Instant) -> Result<Front, String> {
        let snap = self
            .mount_front_snapshot(false)?
            .ok_or_else(|| "MappedWorldImage does not contain an embedded FrontSnapshot".to_string())?;
        run_from_snapshot(&snap, extra_libs, opts, t0)
    }

    /// Like [`MappedWorldImage::run_from_image`], running `side` over the final expander
    /// concurrently with GPU resolve & collect (identical to [`run_from_snapshot_with`]).
    pub fn run_from_image_with<R: Send>(
        &self,
        extra_libs: &[LibCrate],
        opts: &Options,
        t0: Instant,
        side: impl Fn(&Expander) -> R + Sync,
    ) -> Result<(Front, R), String> {
        let snap = self
            .mount_front_snapshot(false)?
            .ok_or_else(|| "MappedWorldImage does not contain an embedded FrontSnapshot".to_string())?;
        run_from_snapshot_with(&snap, extra_libs, opts, t0, side)
    }
}

// ---------------------------------------------------------------------------
// Content-Addressed Atomic Disk Store (`WorldStore`)
// ---------------------------------------------------------------------------

/// Stateless, content-addressed disk store (`~/.concorde/store`) for immutable `.ccw` Crate
/// Prefix Images.
///
/// Publication uses a unique temporary file in the destination shard directory followed by atomic
/// `rename(2)`, guaranteeing crash safety and lock-free concurrency across parallel builds.
#[derive(Clone, Debug)]
pub struct WorldStore {
    root: PathBuf,
}

impl WorldStore {
    /// Returns `true` when `CONCORDE_NO_STORE` disables disk caching (`"1"` or `"true"`).
    pub fn is_disabled_by_env() -> bool {
        std::env::var(ENV_NO_STORE).is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    }

    /// Opens the default store root (`CONCORDE_STORE_DIR` if set, otherwise `$HOME/.concorde/store`),
    /// returning `None` when `CONCORDE_NO_STORE=1` or when no home directory is available.
    pub fn open_default() -> Option<Self> {
        if Self::is_disabled_by_env() {
            return None;
        }
        if let Ok(dir) = std::env::var(ENV_STORE_DIR)
            && !dir.is_empty()
        {
            return Some(Self { root: PathBuf::from(dir) });
        }
        let home = std::env::var_os("HOME")?;
        Some(Self { root: PathBuf::from(home).join(".concorde").join("store") })
    }

    /// Opens a store rooted at an explicit directory (ignores environment variables).
    pub fn open_dir(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    #[inline]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Sharded path for `key`: `<root>/world/v1/<hex[0..2]>/<hex>.ccw`.
    pub fn image_path(&self, key: &StoreKey) -> PathBuf {
        let hex = key.to_hex();
        self.root.join("world").join(format!("v{WORLD_STORE_VERSION}")).join(&hex[..2]).join(format!("{hex}.ccw"))
    }

    /// Returns `true` if a `.ccw` image for `key` already exists on disk.
    pub fn contains(&self, key: &StoreKey) -> bool {
        self.image_path(key).is_file()
    }

    /// Looks up `key` in the store, memory-mapping and verifying header CRC32C + full BLAKE3-256
    /// integrity. Returns `Ok(None)` on cache miss.
    pub fn get_mmap(&self, key: &StoreKey) -> Result<Option<MappedWorldImage>, String> {
        self.get_mmap_inner(key, true)
    }

    /// Fast-path lookup validating header CRC32C + bounds without full-payload BLAKE3 re-hash.
    pub fn get_mmap_trusted(&self, key: &StoreKey) -> Result<Option<MappedWorldImage>, String> {
        self.get_mmap_inner(key, false)
    }

    fn get_mmap_inner(&self, key: &StoreKey, verify_blake3: bool) -> Result<Option<MappedWorldImage>, String> {
        let path = self.image_path(key);
        if !path.is_file() {
            return Ok(None);
        }
        let img = MappedWorldImage::open(&path, verify_blake3)?;
        if img.store_key() != *key {
            return Err(format!(
                "WorldStore key mismatch at {}: file header has {}, requested {}",
                path.display(),
                img.store_key(),
                key
            ));
        }
        Ok(Some(img))
    }

    /// Atomically publishes `image_bytes` under `key` via temp file + `rename(2)` in the same
    /// shard directory. Validates the image header before publishing and cleans up the temp file
    /// on any I/O error.
    pub fn put_atomic(&self, key: &StoreKey, image_bytes: &[u8]) -> Result<PathBuf, String> {
        let hdr = parse_ccw_header(image_bytes)?;
        if hdr.key != *key {
            return Err(format!("WorldStore::put_atomic key mismatch: header {} != {key}", hdr.key));
        }
        let dst = self.image_path(key);
        if let Some(parent) = dst.parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("create_dir_all {}: {e}", parent.display()))?;
        }
        let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp = dst.with_extension(format!("ccw.tmp.{}.{seq}", std::process::id()));
        let write_res = (|| -> Result<(), String> {
            let mut f = std::fs::File::create(&tmp).map_err(|e| format!("create {}: {e}", tmp.display()))?;
            f.write_all(image_bytes).map_err(|e| format!("write {}: {e}", tmp.display()))?;
            Ok(())
        })();
        if let Err(e) = write_res {
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }
        if let Err(e) = std::fs::rename(&tmp, &dst) {
            let _ = std::fs::remove_file(&tmp);
            return Err(format!("rename {} -> {}: {e}", tmp.display(), dst.display()));
        }
        Ok(dst)
    }

    /// Atomically streams a [`FrontSnapshot`] into a `.ccw` image under `key` with embedded
    /// 96%-dense crate symbol/def [`MmapElasticTable`] indexes and **zero heap duplication** of
    /// the bulk snapshot payload (avoiding 2× RAM copies on 300+ crate registry prefixes).
    ///
    /// Produces bit-exact identical bytes to [`CratePrefixBuilder::with_front_snapshot`].
    pub fn put_front_snapshot_atomic(&self, key: &StoreKey, snap: &FrontSnapshot) -> Result<PathBuf, String> {
        let mut idx_builder = CratePrefixBuilder::new(*key);
        for (crate_idx, cf) in snap.header.crates.iter().enumerate() {
            idx_builder.add_symbol(&cf.name, crate_idx as u32);
            idx_builder.add_def(&cf.name, "::", crate_idx as u32, 0);
        }
        let sym_bytes = if idx_builder.sym_entries.is_empty() {
            Vec::new()
        } else {
            MmapElasticTable::build(&idx_builder.sym_entries, idx_builder.elastic_load)
        };
        let def_bytes = if idx_builder.def_entries.is_empty() {
            Vec::new()
        } else {
            MmapElasticTable::build(&idx_builder.def_entries, idx_builder.elastic_load)
        };
        let str_pool = idx_builder.str_pool;
        let (snap_hdr, snap_payload, snap_csum) = snap.encoded_parts();
        let snap_len = SNAPSHOT_MAGIC.len() + 8 + snap_hdr.len() + 8 + snap_payload.len() + 8;

        let mut flags = FLAG_HAS_SNAPSHOT;
        if !sym_bytes.is_empty() {
            flags |= FLAG_HAS_SYM_TABLE;
        }
        if !def_bytes.is_empty() {
            flags |= FLAG_HAS_DEF_TABLE;
        }
        if !str_pool.is_empty() {
            flags |= FLAG_HAS_STR_POOL;
        }

        let align8 = |n: usize| (n + 7) & !7;
        let sym_off = CCW_HDR_BYTES;
        let sym_len = sym_bytes.len();
        let def_off = align8(sym_off + sym_len);
        let def_len = def_bytes.len();
        let str_off = align8(def_off + def_len);
        let str_len = str_pool.len();
        let snap_off = align8(str_off + str_len);
        let body_end = align8(snap_off + snap_len);
        let total_bytes = body_end + CCW_TRAILER_BYTES;

        let mut hdr = [0u8; CCW_HDR_BYTES];
        hdr[0..8].copy_from_slice(&WORLD_STORE_MAGIC);
        hdr[8..12].copy_from_slice(&WORLD_STORE_VERSION.to_le_bytes());
        hdr[12..16].copy_from_slice(&WORLD_STORE_ABI_VERSION.to_le_bytes());
        hdr[16..20].copy_from_slice(&flags.to_le_bytes());
        hdr[24..56].copy_from_slice(&key.0);
        hdr[56..64].copy_from_slice(&(total_bytes as u64).to_le_bytes());
        hdr[64..72].copy_from_slice(&(sym_off as u64).to_le_bytes());
        hdr[72..80].copy_from_slice(&(sym_len as u64).to_le_bytes());
        hdr[80..88].copy_from_slice(&(def_off as u64).to_le_bytes());
        hdr[88..96].copy_from_slice(&(def_len as u64).to_le_bytes());
        hdr[96..104].copy_from_slice(&(str_off as u64).to_le_bytes());
        hdr[104..112].copy_from_slice(&(str_len as u64).to_le_bytes());
        hdr[112..120].copy_from_slice(&(snap_off as u64).to_le_bytes());
        hdr[120..128].copy_from_slice(&(snap_len as u64).to_le_bytes());
        let hc = header_crc32c(&hdr);
        hdr[20..24].copy_from_slice(&hc.to_le_bytes());

        let dst = self.image_path(key);
        if let Some(parent) = dst.parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("create_dir_all {}: {e}", parent.display()))?;
        }
        let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp = dst.with_extension(format!("ccw.tmp.{}.{seq}", std::process::id()));
        const ZERO_PAD: [u8; 8] = [0u8; 8];

        let snap_hdr_len = (snap_hdr.len() as u64).to_le_bytes();
        let snap_payload_len = (snap_payload.len() as u64).to_le_bytes();
        let snap_csum_le = snap_csum.to_le_bytes();

        // Overlap parallel BLAKE3-256 hashing across `shared_pool()` with sequential buffered I/O to `tmp`
        // (zero heap duplication of `snap_payload`; bit-exact vs `CratePrefixBuilder::with_front_snapshot`).
        let write_res = std::thread::scope(|s| -> Result<(), String> {
            let h_digest = s.spawn(|| {
                let mut hasher = Blake3Hasher::new();
                let mut pos = 0usize;
                let mut feed = |chunk: &[u8], pad_to_off: Option<usize>, par: bool| {
                    if let Some(target) = pad_to_off {
                        let pad = target.saturating_sub(pos);
                        if pad > 0 {
                            hasher.update(&ZERO_PAD[..pad]);
                            pos += pad;
                        }
                    }
                    if !chunk.is_empty() {
                        if par {
                            hasher.update_parallel(chunk);
                        } else {
                            hasher.update(chunk);
                        }
                        pos += chunk.len();
                    }
                };
                feed(&hdr, None, false);
                feed(&sym_bytes, None, false);
                feed(&def_bytes, Some(def_off), false);
                feed(&str_pool, Some(str_off), false);
                feed(&SNAPSHOT_MAGIC, Some(snap_off), false);
                feed(&snap_hdr_len, None, false);
                feed(&snap_hdr, None, false);
                feed(&snap_payload_len, None, false);
                feed(snap_payload, None, true);
                feed(&snap_csum_le, None, false);
                feed(&[], Some(body_end), false);
                debug_assert_eq!(pos, body_end);
                hasher.finalize()
            });

            let f = std::fs::File::create(&tmp).map_err(|e| format!("create {}: {e}", tmp.display()))?;
            let mut w = std::io::BufWriter::with_capacity(1 << 20, f);
            let mut pos = 0usize;
            let mut emit = |chunk: &[u8], pad_to_off: Option<usize>| -> Result<(), String> {
                if let Some(target) = pad_to_off {
                    let pad = target.saturating_sub(pos);
                    if pad > 0 {
                        w.write_all(&ZERO_PAD[..pad]).map_err(|e| format!("write {}: {e}", tmp.display()))?;
                        pos += pad;
                    }
                }
                if !chunk.is_empty() {
                    w.write_all(chunk).map_err(|e| format!("write {}: {e}", tmp.display()))?;
                    pos += chunk.len();
                }
                Ok(())
            };
            emit(&hdr, None)?;
            emit(&sym_bytes, None)?;
            emit(&def_bytes, Some(def_off))?;
            emit(&str_pool, Some(str_off))?;
            emit(&SNAPSHOT_MAGIC, Some(snap_off))?;
            emit(&snap_hdr_len, None)?;
            emit(&snap_hdr, None)?;
            emit(&snap_payload_len, None)?;
            emit(snap_payload, None)?;
            emit(&snap_csum_le, None)?;
            emit(&[], Some(body_end))?;
            debug_assert_eq!(pos, body_end);

            let digest = h_digest.join().map_err(|_| "world_store BLAKE3 thread panicked".to_string())?;
            w.write_all(&digest).map_err(|e| format!("write {}: {e}", tmp.display()))?;
            w.flush().map_err(|e| format!("flush {}: {e}", tmp.display()))?;
            Ok(())
        });
        if let Err(e) = write_res {
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }
        if let Err(e) = std::fs::rename(&tmp, &dst) {
            let _ = std::fs::remove_file(&tmp);
            return Err(format!("rename {} -> {}: {e}", tmp.display(), dst.display()));
        }
        Ok(dst)
    }

    /// Fast zero-copy mount (`< 0.15 ms`) of a cached `std` or `std + immutable registry` prefix
    /// image under `key`. Verifies header CRC32C, `prefix_lib_count == expected_prefix_libs`, and
    /// [`FrontSnapshot::verify_prefix_header`] compatibility with `opts` (zero payload copies).
    pub fn try_mount_prefix(
        &self,
        key: &StoreKey,
        opts: &Options,
        expected_prefix_libs: usize,
    ) -> Result<Option<(FrontSnapshot, MappedWorldImage)>, String> {
        self.try_mount_prefix_inner(key, opts, expected_prefix_libs, false)
    }

    /// Strict verified mount checking full BLAKE3-256 digest, header CRC32C, snapshot checksum,
    /// and on-disk source file hashes (`verify_prefix_files`).
    pub fn try_mount_prefix_verified(
        &self,
        key: &StoreKey,
        opts: &Options,
        expected_prefix_libs: usize,
    ) -> Result<Option<(FrontSnapshot, MappedWorldImage)>, String> {
        self.try_mount_prefix_inner(key, opts, expected_prefix_libs, true)
    }

    fn try_mount_prefix_inner(
        &self,
        key: &StoreKey,
        opts: &Options,
        expected_prefix_libs: usize,
        strict_verify: bool,
    ) -> Result<Option<(FrontSnapshot, MappedWorldImage)>, String> {
        let Some(mapped) = self.get_mmap_inner(key, strict_verify)? else {
            return Ok(None);
        };
        let Some(snap) = mapped.mount_front_snapshot(strict_verify)? else {
            return Ok(None);
        };
        if snap.header.prefix_lib_count as usize != expected_prefix_libs
            || snap.header.lazy_std_bodies != opts.lazy_std_bodies
            || (opts.bodies && !snap.header.bodies)
            || !snap.verify_prefix_header(opts)
        {
            return Ok(None);
        }
        if strict_verify && !snap.verify_prefix_files() {
            return Ok(None);
        }
        Ok(Some((snap, mapped)))
    }

    /// Captures a combined `std + immutable registry` prefix (`prefix_opts.user == None`), reusing
    /// `base_snap` (e.g. a cached `std.ccw`) when supplied so `std` is never re-parsed, publishes
    /// it atomically via streaming zero-copy [`WorldStore::put_front_snapshot_atomic`], and
    /// returns `(FrontSnapshot, MappedWorldImage)`.
    pub fn capture_and_store_registry_prefix(
        &self,
        key: &StoreKey,
        base_snap: Option<&FrontSnapshot>,
        prefix_opts: &Options,
    ) -> Result<(FrontSnapshot, MappedWorldImage), String> {
        let owned_snap = match base_snap {
            Some(base) => FrontSnapshot::capture_prefix_on_base(base, prefix_opts)?,
            None => FrontSnapshot::capture_prefix(prefix_opts)?,
        };
        let path = self.put_front_snapshot_atomic(key, &owned_snap)?;
        // Drop the owned heap payload immediately and mount zero-copy straight from the newly published mmap image.
        drop(owned_snap);
        let mapped = MappedWorldImage::open(path, false)?;
        let snap = mapped
            .mount_front_snapshot(false)?
            .ok_or_else(|| "WorldStore: published image missing embedded FrontSnapshot".to_string())?;
        Ok((snap, mapped))
    }

    /// One-call lookup-or-build entry point for an immutable `std + registry` prefix: mounts
    /// zero-copy from `~/.concorde/store` on hit (`hit = true`), or captures (on top of
    /// `base_snap` when available) + atomically publishes on miss (`hit = false`).
    pub fn load_or_capture_registry_prefix(
        &self,
        key: &StoreKey,
        base_snap: Option<&FrontSnapshot>,
        prefix_opts: &Options,
    ) -> Result<(FrontSnapshot, MappedWorldImage, bool), String> {
        let want_p = prefix_opts.libs.len();
        if let Some((snap, mapped)) = self.try_mount_prefix(key, prefix_opts, want_p)? {
            return Ok((snap, mapped, true));
        }
        let (snap, mapped) = self.capture_and_store_registry_prefix(key, base_snap, prefix_opts)?;
        Ok((snap, mapped, false))
    }

    /// Captures a front-end prefix via [`FrontSnapshot::capture_prefix`], streams it atomically
    /// into a `.ccw` image under `key`, and returns the zero-copy `mmap`-ed [`MappedWorldImage`].
    pub fn capture_and_store_prefix(&self, key: &StoreKey, opts: &Options) -> Result<MappedWorldImage, String> {
        let snap = FrontSnapshot::capture_prefix(opts)?;
        let path = self.put_front_snapshot_atomic(key, &snap)?;
        MappedWorldImage::open(path, false)
    }

    /// Removes the `.ccw` entry for `key` if present, returning `true` if a file was deleted.
    pub fn remove(&self, key: &StoreKey) -> Result<bool, String> {
        let path = self.image_path(key);
        match std::fs::remove_file(&path) {
            Ok(()) => Ok(true),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
            Err(e) => Err(format!("remove {}: {e}", path.display())),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    /// Serializes tests that temporarily mutate process-global `CONCORDE_*` environment variables.
    static ENV_LOCK: Mutex<()> = Mutex::new(());

    struct TempDirGuard(PathBuf);

    impl TempDirGuard {
        fn new(tag: &str) -> Self {
            let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!("concorde_ws_test_{tag}_{}_{seq}", std::process::id()));
            std::fs::create_dir_all(&dir).expect("create temp test dir");
            Self(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn store_key_determinism_canonicalization_and_sensitivity() {
        let src_a = StoreKey::hash_source_tree(&[("src/lib.rs", b"pub fn a() {}"), ("src/b.rs", b"pub fn b() {}")]);
        let src_a_reordered =
            StoreKey::hash_source_tree(&[("src/b.rs", b"pub fn b() {}"), ("src/lib.rs", b"pub fn a() {}")]);
        assert_eq!(src_a, src_a_reordered, "source tree hash must be order-independent");

        let dep1 = StoreKey([0x11; 32]);
        let dep2 = StoreKey([0x22; 32]);
        let base = StoreKey::compute(&StoreKeyInputs {
            abi_ver: 1,
            target: "aarch64-apple-darwin",
            opt_level: "2",
            panic_strategy: "unwind",
            edition: 2024,
            crate_name: "serde_core",
            src_hash: src_a,
            cfgs: &["feature=\"std\"", "unix", "feature=\"std\""],
            dep_keys: &[dep1, dep2],
        });
        let reordered = StoreKey::compute(&StoreKeyInputs {
            abi_ver: 1,
            target: "aarch64-apple-darwin",
            opt_level: "2",
            panic_strategy: "unwind",
            edition: 2024,
            crate_name: "serde_core",
            src_hash: src_a,
            cfgs: &["unix", "feature=\"std\""],
            dep_keys: &[dep2, dep1],
        });
        assert_eq!(base, reordered, "cfg/dep ordering and duplicate cfgs must produce identical StoreKey");

        // Hex roundtrip must be exact.
        let hex = base.to_hex();
        assert_eq!(hex.len(), 64);
        assert_eq!(StoreKey::from_hex(&hex).unwrap(), base);

        // Changing any single field must produce a distinct key.
        let diff_abi = StoreKey::compute(&StoreKeyInputs {
            abi_ver: 2,
            target: "aarch64-apple-darwin",
            opt_level: "2",
            panic_strategy: "unwind",
            edition: 2024,
            crate_name: "serde_core",
            src_hash: src_a,
            cfgs: &["unix", "feature=\"std\""],
            dep_keys: &[dep1, dep2],
        });
        let diff_target = StoreKey::compute(&StoreKeyInputs {
            abi_ver: 1,
            target: "x86_64-unknown-linux-gnu",
            opt_level: "2",
            panic_strategy: "unwind",
            edition: 2024,
            crate_name: "serde_core",
            src_hash: src_a,
            cfgs: &["unix", "feature=\"std\""],
            dep_keys: &[dep1, dep2],
        });
        let diff_cfg = StoreKey::compute(&StoreKeyInputs {
            abi_ver: 1,
            target: "aarch64-apple-darwin",
            opt_level: "2",
            panic_strategy: "unwind",
            edition: 2024,
            crate_name: "serde_core",
            src_hash: src_a,
            cfgs: &["unix"],
            dep_keys: &[dep1, dep2],
        });
        let diff_src = StoreKey::compute(&StoreKeyInputs {
            abi_ver: 1,
            target: "aarch64-apple-darwin",
            opt_level: "2",
            panic_strategy: "unwind",
            edition: 2024,
            crate_name: "serde_core",
            src_hash: [0x99; 32],
            cfgs: &["unix", "feature=\"std\""],
            dep_keys: &[dep1, dep2],
        });
        let diff_dep = StoreKey::compute(&StoreKeyInputs {
            abi_ver: 1,
            target: "aarch64-apple-darwin",
            opt_level: "2",
            panic_strategy: "unwind",
            edition: 2024,
            crate_name: "serde_core",
            src_hash: src_a,
            cfgs: &["unix", "feature=\"std\""],
            dep_keys: &[dep1],
        });
        for other in [diff_abi, diff_target, diff_cfg, diff_src, diff_dep] {
            assert_ne!(base, other);
        }
    }

    #[test]
    fn ccw_image_relocatable_elastic_indexes_and_corruption_rejection() {
        let key = StoreKey([0x42; 32]);
        let mut builder = CratePrefixBuilder::new(key).with_load_factor(0.96);
        for i in 0..4_000u32 {
            builder.add_symbol(&format!("std::collections::hash_map::sym_{i}"), i + 100);
            builder.add_def("core", &format!("ops::fn_item_{i}"), 0, i);
        }
        let fake_snap = b"CCPK\x00\x01payload-test-bytes".to_vec();
        builder = builder.with_front_snapshot_bytes(fake_snap.clone());
        let bytes = builder.build();

        // 1. Direct verified zero-copy mount.
        let img = CratePrefixImage::from_bytes(&bytes).expect("valid .ccw image");
        assert_eq!(img.store_key(), key);
        assert_eq!(img.abi_version(), WORLD_STORE_ABI_VERSION);
        assert_eq!(img.front_snapshot_bytes(), Some(fake_snap.as_slice()));

        let sym_tbl = img.sym_table().expect("embedded sym MmapElasticTable");
        let def_tbl = img.def_table().expect("embedded def MmapElasticTable");
        assert!(sym_tbl.load_factor() >= 0.94, "sym load {:.4}", sym_tbl.load_factor());
        assert!(def_tbl.load_factor() >= 0.94, "def load {:.4}", def_tbl.load_factor());

        for i in 0..4_000u32 {
            assert_eq!(img.lookup_symbol(&format!("std::collections::hash_map::sym_{i}")), Some(i + 100));
            assert_eq!(img.lookup_def("core", &format!("ops::fn_item_{i}")), Some((0, i)));
        }
        assert_eq!(img.lookup_symbol("std::nonexistent::symbol"), None);
        assert_eq!(img.lookup_def("core", "ops::nonexistent"), None);

        // 2. Relocatability at arbitrary unaligned byte offset.
        let mut padded = vec![0xCCu8; 5];
        padded.extend_from_slice(&bytes);
        let reloc = CratePrefixImage::from_bytes(&padded[5..]).expect("unaligned relocatable .ccw");
        assert_eq!(reloc.lookup_symbol("std::collections::hash_map::sym_3999"), Some(4099));
        assert_eq!(reloc.lookup_def("core", "ops::fn_item_1234"), Some((0, 1234)));

        // 3. Header corruption rejected by CRC32C.
        let mut bad_hdr = bytes.clone();
        bad_hdr[16] ^= 0x80;
        assert!(CratePrefixImage::from_bytes(&bad_hdr).is_err());

        // 4. Payload corruption rejected by BLAKE3-256 trailer.
        let mut bad_body = bytes.clone();
        let mid = bad_body.len() / 2;
        bad_body[mid] ^= 0x01;
        assert!(CratePrefixImage::from_bytes(&bad_body).is_err());
    }

    #[test]
    fn world_store_atomic_concurrent_put_get_mmap_and_env_overrides() {
        let tmp = TempDirGuard::new("atomic");
        let store = WorldStore::open_dir(tmp.path());
        let key = StoreKey::compute(&StoreKeyInputs {
            abi_ver: WORLD_STORE_ABI_VERSION,
            target: "aarch64-apple-darwin",
            opt_level: "0",
            panic_strategy: "unwind",
            edition: 2024,
            crate_name: "syn",
            src_hash: StoreKey::hash_source_tree(&[("src/lib.rs", b"pub struct Ident;")]),
            cfgs: &["feature=\"full\""],
            dep_keys: &[],
        });

        assert!(!store.contains(&key));
        assert!(store.get_mmap(&key).unwrap().is_none());

        let mut b = CratePrefixBuilder::new(key);
        for i in 0..512u32 {
            b.add_symbol(&format!("syn::Ident_{i}"), i);
            b.add_def("syn", &format!("Ident_{i}"), 1, i);
        }
        let image_bytes = Arc::new(b.build());

        // Concurrent atomic publishers racing on the exact same StoreKey must all succeed cleanly.
        let mut handles = Vec::new();
        for _ in 0..8 {
            let s = store.clone();
            let bytes = Arc::clone(&image_bytes);
            handles.push(std::thread::spawn(move || s.put_atomic(&key, &bytes).unwrap()));
        }
        for h in handles {
            let p = h.join().unwrap();
            assert!(p.is_file());
        }

        assert!(store.contains(&key));
        let mapped = store.get_mmap(&key).unwrap().expect("store hit");
        assert_eq!(mapped.as_bytes(), image_bytes.as_slice());
        let view = mapped.image().unwrap();
        assert_eq!(view.lookup_symbol("syn::Ident_511"), Some(511));
        assert_eq!(view.lookup_def("syn", "Ident_250"), Some((1, 250)));

        // Remove cleans up the sharded entry.
        assert!(store.remove(&key).unwrap());
        assert!(!store.remove(&key).unwrap());
        assert!(store.get_mmap(&key).unwrap().is_none());

        // Verify CONCORDE_STORE_DIR and CONCORDE_NO_STORE=1 behavior.
        let _guard = ENV_LOCK.lock().unwrap();
        let prev_dir = std::env::var_os(ENV_STORE_DIR);
        let prev_no = std::env::var_os(ENV_NO_STORE);
        // SAFETY: serialized by `ENV_LOCK` within unit test process.
        unsafe {
            std::env::set_var(ENV_STORE_DIR, tmp.path());
            std::env::remove_var(ENV_NO_STORE);
        }
        let opened = WorldStore::open_default().expect("CONCORDE_STORE_DIR active");
        assert_eq!(opened.root(), tmp.path());

        // SAFETY: serialized by `ENV_LOCK` within unit test process.
        unsafe {
            std::env::set_var(ENV_NO_STORE, "1");
        }
        assert!(WorldStore::is_disabled_by_env());
        assert!(WorldStore::open_default().is_none());

        // Restore original environment variables.
        // SAFETY: serialized by `ENV_LOCK` within unit test process.
        unsafe {
            match prev_dir {
                Some(v) => std::env::set_var(ENV_STORE_DIR, v),
                None => std::env::remove_var(ENV_STORE_DIR),
            }
            match prev_no {
                Some(v) => std::env::set_var(ENV_NO_STORE, v),
                None => std::env::remove_var(ENV_NO_STORE),
            }
        }
    }

    #[test]
    fn hash_source_dir_matches_in_memory_tree_hash() {
        let tmp = TempDirGuard::new("srcdir");
        std::fs::create_dir_all(tmp.path().join("src/sub")).unwrap();
        std::fs::write(tmp.path().join("src/lib.rs"), b"mod sub; pub fn root() {}").unwrap();
        std::fs::write(tmp.path().join("src/sub/mod.rs"), b"pub fn leaf() -> i32 { 42 }").unwrap();

        let disk_hash = StoreKey::hash_source_dir(tmp.path()).unwrap();
        let mem_hash = StoreKey::hash_source_tree(&[
            ("src/lib.rs", b"mod sub; pub fn root() {}"),
            ("src/sub/mod.rs", b"pub fn leaf() -> i32 { 42 }"),
        ]);
        assert_eq!(disk_hash, mem_hash);
    }

    #[test]
    fn mapped_world_image_mounts_embedded_front_snapshot_zero_copy() {
        let tmp = TempDirGuard::new("snap_mmap");
        let store = WorldStore::open_dir(tmp.path());
        let snap = FrontSnapshot::synthetic_for_test(concorde_load::StdTier::CoreAlloc);
        let expected_snap_bytes = snap.to_bytes();

        let key = StoreKey::compute(&StoreKeyInputs {
            abi_ver: WORLD_STORE_ABI_VERSION,
            target: snap.header.target.triple,
            opt_level: "2",
            panic_strategy: "unwind",
            edition: 2024,
            crate_name: "core",
            src_hash: StoreKey::hash_source_tree(&[("core/src/lib.rs", b"#![no_std]")]),
            cfgs: &["unix"],
            dep_keys: &[],
        });

        let mut builder = CratePrefixBuilder::new(key).with_front_snapshot(&snap);
        builder.add_symbol("core::option::Option", 1);
        builder.add_def("core", "option::Option", 0, 1);
        let ccw_bytes = builder.build();

        store.put_atomic(&key, &ccw_bytes).expect("atomic publish");
        let mapped = store.get_mmap(&key).expect("get_mmap").expect("cache hit");
        let mounted = mapped
            .mount_front_snapshot(true)
            .expect("zero-copy mount_front_snapshot")
            .expect("embedded snapshot present");

        assert_eq!(mounted.header, snap.header);
        assert_eq!(mounted.checksum(), snap.checksum());
        assert_eq!(mounted.payload_len(), snap.payload_len());
        assert_eq!(mounted.to_bytes(), expected_snap_bytes);

        let view = mapped.image().expect("zero-copy view");
        assert_eq!(view.lookup_symbol("core::option::Option"), Some(1));
        assert_eq!(view.lookup_def("core", "option::Option"), Some((0, 1)));
    }

    #[test]
    fn registry_prefix_key_positional_env_extern_and_1byte_edit_invalidation() {
        let src_serde = StoreKey::hash_source_tree(&[("src/lib.rs", b"pub trait Serialize {}")]);
        let src_serde_1byte = StoreKey::hash_source_tree(&[("src/lib.rs", b"pub trait Serializf {}")]);
        let key_serde = StoreKey::compute(&StoreKeyInputs {
            abi_ver: WORLD_STORE_ABI_VERSION,
            target: "aarch64-apple-darwin",
            opt_level: "0",
            panic_strategy: "unwind",
            edition: 2021,
            crate_name: "serde",
            src_hash: src_serde,
            cfgs: &["feature=\"std\""],
            dep_keys: &[],
        });
        let key_serde_edited = StoreKey::compute(&StoreKeyInputs {
            abi_ver: WORLD_STORE_ABI_VERSION,
            target: "aarch64-apple-darwin",
            opt_level: "0",
            panic_strategy: "unwind",
            edition: 2021,
            crate_name: "serde",
            src_hash: src_serde_1byte,
            cfgs: &["feature=\"std\""],
            dep_keys: &[],
        });
        let key_json = StoreKey::compute(&StoreKeyInputs {
            abi_ver: WORLD_STORE_ABI_VERSION,
            target: "aarch64-apple-darwin",
            opt_level: "0",
            panic_strategy: "unwind",
            edition: 2021,
            crate_name: "serde_json",
            src_hash: StoreKey::hash_source_tree(&[("src/lib.rs", b"pub fn to_string() {}")]),
            cfgs: &["feature=\"std\""],
            dep_keys: &[key_serde],
        });

        let env_a = vec![("OUT_DIR".into(), "/tmp/a".into()), ("CARGO_PKG_VERSION".into(), "1.0.0".into())];
        let env_a_reordered = vec![("CARGO_PKG_VERSION".into(), "1.0.0".into()), ("OUT_DIR".into(), "/tmp/a".into())];
        let env_b = vec![("OUT_DIR".into(), "/tmp/b".into()), ("CARGO_PKG_VERSION".into(), "1.0.0".into())];
        let ext_json = vec![("serde".into(), 0usize)];
        let sysroot_hash = [0xAB; 32];

        let base = StoreKey::for_registry_prefix(&RegistryPrefixKeyInputs {
            abi_ver: WORLD_STORE_ABI_VERSION,
            compiler_id: 777,
            target: "aarch64-apple-darwin",
            std_sysroot_hash: sysroot_hash,
            std_tier: StdTier::FullStd,
            bodies: true,
            lazy_std_bodies: true,
            test: false,
            proc_macro: false,
            lazy: false,
            crates: &[
                RegistryCrateStamp { name: "serde", edition: 2021, store_key: key_serde, env: &env_a, externs: &[] },
                RegistryCrateStamp {
                    name: "serde_json",
                    edition: 2021,
                    store_key: key_json,
                    env: &[],
                    externs: &ext_json,
                },
            ],
        });

        // Reordered env must produce identical key.
        let same_env = StoreKey::for_registry_prefix(&RegistryPrefixKeyInputs {
            abi_ver: WORLD_STORE_ABI_VERSION,
            compiler_id: 777,
            target: "aarch64-apple-darwin",
            std_sysroot_hash: sysroot_hash,
            std_tier: StdTier::FullStd,
            bodies: true,
            lazy_std_bodies: true,
            test: false,
            proc_macro: false,
            lazy: false,
            crates: &[
                RegistryCrateStamp {
                    name: "serde",
                    edition: 2021,
                    store_key: key_serde,
                    env: &env_a_reordered,
                    externs: &[],
                },
                RegistryCrateStamp {
                    name: "serde_json",
                    edition: 2021,
                    store_key: key_json,
                    env: &[],
                    externs: &ext_json,
                },
            ],
        });
        assert_eq!(base, same_env, "env ordering must not invalidate registry prefix key");

        // 1-byte source edit, OUT_DIR change, crate reordering, and flag flip must all invalidate.
        let edited_1byte = StoreKey::for_registry_prefix(&RegistryPrefixKeyInputs {
            abi_ver: WORLD_STORE_ABI_VERSION,
            compiler_id: 777,
            target: "aarch64-apple-darwin",
            std_sysroot_hash: sysroot_hash,
            std_tier: StdTier::FullStd,
            bodies: true,
            lazy_std_bodies: true,
            test: false,
            proc_macro: false,
            lazy: false,
            crates: &[
                RegistryCrateStamp {
                    name: "serde",
                    edition: 2021,
                    store_key: key_serde_edited,
                    env: &env_a,
                    externs: &[],
                },
                RegistryCrateStamp {
                    name: "serde_json",
                    edition: 2021,
                    store_key: key_json,
                    env: &[],
                    externs: &ext_json,
                },
            ],
        });
        let changed_env = StoreKey::for_registry_prefix(&RegistryPrefixKeyInputs {
            abi_ver: WORLD_STORE_ABI_VERSION,
            compiler_id: 777,
            target: "aarch64-apple-darwin",
            std_sysroot_hash: sysroot_hash,
            std_tier: StdTier::FullStd,
            bodies: true,
            lazy_std_bodies: true,
            test: false,
            proc_macro: false,
            lazy: false,
            crates: &[
                RegistryCrateStamp { name: "serde", edition: 2021, store_key: key_serde, env: &env_b, externs: &[] },
                RegistryCrateStamp {
                    name: "serde_json",
                    edition: 2021,
                    store_key: key_json,
                    env: &[],
                    externs: &ext_json,
                },
            ],
        });
        let swapped_order = StoreKey::for_registry_prefix(&RegistryPrefixKeyInputs {
            abi_ver: WORLD_STORE_ABI_VERSION,
            compiler_id: 777,
            target: "aarch64-apple-darwin",
            std_sysroot_hash: sysroot_hash,
            std_tier: StdTier::FullStd,
            bodies: true,
            lazy_std_bodies: true,
            test: false,
            proc_macro: false,
            lazy: false,
            crates: &[
                RegistryCrateStamp {
                    name: "serde_json",
                    edition: 2021,
                    store_key: key_json,
                    env: &[],
                    externs: &ext_json,
                },
                RegistryCrateStamp { name: "serde", edition: 2021, store_key: key_serde, env: &env_a, externs: &[] },
            ],
        });
        let eager_bodies = StoreKey::for_registry_prefix(&RegistryPrefixKeyInputs {
            abi_ver: WORLD_STORE_ABI_VERSION,
            compiler_id: 777,
            target: "aarch64-apple-darwin",
            std_sysroot_hash: sysroot_hash,
            std_tier: StdTier::FullStd,
            bodies: true,
            lazy_std_bodies: false,
            test: false,
            proc_macro: false,
            lazy: false,
            crates: &[
                RegistryCrateStamp { name: "serde", edition: 2021, store_key: key_serde, env: &env_a, externs: &[] },
                RegistryCrateStamp {
                    name: "serde_json",
                    edition: 2021,
                    store_key: key_json,
                    env: &[],
                    externs: &ext_json,
                },
            ],
        });
        for other in [edited_1byte, changed_env, swapped_order, eager_bodies] {
            assert_ne!(base, other);
        }
    }

    #[test]
    fn streaming_put_front_snapshot_matches_builder_bit_exact_and_try_mount_prefix() {
        let tmp = TempDirGuard::new("stream_ccw");
        let store = WorldStore::open_dir(tmp.path());
        let snap = FrontSnapshot::synthetic_for_test(StdTier::CoreAlloc);
        let key = StoreKey([0x7E; 32]);

        let mut builder = CratePrefixBuilder::new(key).with_front_snapshot(&snap);
        for (crate_idx, cf) in snap.header.crates.iter().enumerate() {
            builder.add_symbol(&cf.name, crate_idx as u32);
            builder.add_def(&cf.name, "::", crate_idx as u32, 0);
        }
        let expected_ccw = builder.build();

        let path = store.put_front_snapshot_atomic(&key, &snap).expect("streaming publish");
        let on_disk = std::fs::read(&path).expect("read streamed .ccw");
        assert_eq!(on_disk, expected_ccw, "streaming put_front_snapshot_atomic must match builder bit-for-bit");

        // Verified BLAKE3 mount succeeds.
        let verified = store.get_mmap(&key).expect("get_mmap").expect("hit");
        assert_eq!(verified.as_bytes(), expected_ccw.as_slice());

        // `try_mount_prefix` hits on matching options & rejects mismatched lib count or flags.
        let mut opts = Options::new(&snap.header.library);
        opts.target = snap.header.target;
        opts.std_tier = snap.header.std_tier;
        opts.bodies = snap.header.bodies;
        opts.lazy_std_bodies = snap.header.lazy_std_bodies;
        let (mounted_snap, _) = store
            .try_mount_prefix(&key, &opts, snap.header.prefix_lib_count as usize)
            .expect("try_mount_prefix")
            .expect("prefix hit");
        assert_eq!(mounted_snap.header, snap.header);
        assert_eq!(mounted_snap.to_bytes(), snap.to_bytes());

        // Mismatched prefix_lib_count or lazy_std_bodies must return None.
        assert!(store.try_mount_prefix(&key, &opts, 3).expect("lib count mismatch").is_none());
        let mut wrong_lazy = opts.clone();
        wrong_lazy.lazy_std_bodies = !opts.lazy_std_bodies;
        assert!(store.try_mount_prefix(&key, &wrong_lazy, 0).expect("lazy mismatch").is_none());
    }
}
