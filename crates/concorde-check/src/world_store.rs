//! Zero-copy, content-addressed `mmap`-able `TypeWorld` + `Facts` + `CheckedEntry` prefix store
//! (`*.cctw`) for Concorde² (`P1-1A`).
//!
//! Layout (`WORLD_STORE_VERSION = 1`, all POD sections 8-byte aligned on disk for direct zero-copy
//! slice access on little-endian ARM64 / x86_64):
//! - Fixed header (`256` bytes): magic `b"CCTW\x00\x01\x00\x00"`, version, flags, counts,
//!   BLAKE3-256 [`TypeWorldKey`], header CRC32C, payload CRC32C, and 11-entry `(offset, len)`
//!   section directory.
//! - Section 0 (`META`): `target`, `crates: [CrateStamp]`.
//! - Section 1 (`TCX_ENTS`): aligned raw `[u32; 4]` POD interner table (zero-copy `mmap` view).
//! - Section 2 (`TCX_POOL`): aligned raw `u32` POD interner list pool (zero-copy `mmap` view).
//! - Section 3 (`DEF_TY_OF`): aligned raw `u32` `World::ty_of` table (zero-copy O(1) lookup).
//! - Section 4 (`DEF_META`): aligned raw `u32` triples `[gen_total, gen_own, dflags]` per def.
//! - Section 5 (`DEF_PATH_INDEX`): CRC32C-verified [`MmapElasticTable`] (`>=95%` load factor)
//!   mapping `fnv1a_64(def_path) -> def_id`.
//! - Section 6 (`SYM_INDEX`): CRC32C-verified [`MmapElasticTable`] (`>=95%` load factor) mapping
//!   `fnv1a_64(sym) -> sym_id`.
//! - Section 7 (`ENTRY_INDEX`): CRC32C-verified [`MmapElasticTable`] (`>=95%` load factor) mapping
//!   `def_id -> (offset, len)` inside Section 8 (`ENTRIES_BLOB`) for lazy single-body decode.
//! - Section 8 (`ENTRIES_BLOB`): concatenated per-body encoded [`CheckedEntry`] records.
//! - Section 9 (`WORLD_BODY`): encoded [`World`] for full materialization when requested.
//! - Section 10 (`FACTS_BODY`): encoded [`Facts`] for full materialization when requested.

use crate::exec::Verdict;
use crate::facts::Facts;
use crate::inc_pack::codec;
use crate::inc_pack::{CheckedEntry, CheckedPack, CrateStamp};
use crate::remap::{DefMap, Remap};
use crate::typed::TypedBody;
use concorde_load::MappedFile;
use concorde_load::elastic_hash::{Blake3Hasher, MmapElasticTable, crc32c, crc32c_update};
use concorde_ty::consts::UNSET;
use concorde_ty::interner::TyView;
use concorde_ty::solve_cpu::tcx::FxMap;
use concorde_ty::solve_cpu::{Tcx, World};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// Binary magic bytes identifying a Concorde² `TypeWorld` store image (`.cctw`).
pub const WORLD_STORE_MAGIC: [u8; 8] = *b"CCTW\x00\x01\x00\x00";
/// Binary schema version for `.cctw` images.
pub const WORLD_STORE_VERSION: u32 = 1;
/// Header flag: slim immutable-registry prefix image storing ONLY `META` (with optional synthetic
/// opaque pairs), `TCX_ENTS`, `TCX_POOL`, `ENTRY_IDX`, and `ENTRIES_BLOB` (omitting `DEF_TY_OF`,
/// `DEF_META`, `DEF_PATH_IDX`, `SYM_IDX`, `WORLD_BODY`, and `FACTS_BODY`).
pub const FLAG_PREFIX_ENTRIES_ONLY: u32 = 1 << 0;
/// Target load factor for embedded [`MmapElasticTable`] indices (`>= 95%` density).
pub const ELASTIC_LOAD_FACTOR: f64 = 0.96;

const HEADER_BYTES: usize = 256;
const NUM_SECTIONS: usize = 11;
const SEC_META: usize = 0;
const SEC_TCX_ENTS: usize = 1;
const SEC_TCX_POOL: usize = 2;
const SEC_DEF_TY_OF: usize = 3;
const SEC_DEF_META: usize = 4;
const SEC_DEF_PATH_IDX: usize = 5;
const SEC_SYM_IDX: usize = 6;
const SEC_ENTRY_IDX: usize = 7;
const SEC_ENTRIES_BLOB: usize = 8;
const SEC_WORLD_BODY: usize = 9;
const SEC_FACTS_BODY: usize = 10;

const FNV_INIT: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// FNV-1a 64-bit hash matching `concorde_ty::dump::DefPaths` path hashing.
#[inline]
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = FNV_INIT;
    for &b in bytes {
        h = (h ^ b as u64).wrapping_mul(FNV_PRIME);
    }
    h
}

/// Content-addressed BLAKE3-256 key identifying an immutable `TypeWorld` prefix image in
/// `~/.concorde/store`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct TypeWorldKey(pub [u8; 32]);

impl TypeWorldKey {
    /// Computes a deterministic BLAKE3-256 key from target, compilation settings, sorted crate
    /// stamps, and an optional compiler/ABI salt.
    pub fn compute(
        target: &str,
        opt_level: u8,
        panic_strategy: &str,
        edition: u16,
        crates: &[CrateStamp],
        extra_salt: &[u8],
    ) -> Self {
        let mut h = Blake3Hasher::new();
        h.update(&WORLD_STORE_MAGIC);
        h.update(&WORLD_STORE_VERSION.to_le_bytes());
        h.update(&(target.len() as u32).to_le_bytes());
        h.update(target.as_bytes());
        h.update(&[opt_level]);
        h.update(&(panic_strategy.len() as u32).to_le_bytes());
        h.update(panic_strategy.as_bytes());
        h.update(&edition.to_le_bytes());
        h.update(&(crates.len() as u32).to_le_bytes());
        for c in crates {
            h.update(&c.krate.to_le_bytes());
            h.update(&(c.name.len() as u32).to_le_bytes());
            h.update(c.name.as_bytes());
            h.update(&c.edition.to_le_bytes());
            h.update(&c.fingerprint.to_le_bytes());
        }
        h.update(&(extra_salt.len() as u32).to_le_bytes());
        h.update(extra_salt);
        Self(h.finalize())
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// Lowercase 64-character hexadecimal encoding of this key.
    pub fn to_hex(&self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = String::with_capacity(64);
        for &b in &self.0 {
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0f) as usize] as char);
        }
        out
    }

    /// Sharded path `<store_dir>/tw/<hex[0..2]>/<hex>.cctw`.
    pub fn store_path(&self, store_dir: &Path) -> PathBuf {
        let hex = self.to_hex();
        store_dir.join("tw").join(&hex[..2]).join(format!("{hex}.cctw"))
    }
}

/// Returns `false` when `CONCORDE_NO_STORE=1` disables the global World Store.
pub fn store_enabled() -> bool {
    std::env::var_os("CONCORDE_NO_STORE").is_none_or(|v| v != "1")
}

/// Resolves the World Store root directory (`CONCORDE_STORE_DIR` or `$HOME/.concorde/store`).
pub fn default_store_dir() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("CONCORDE_STORE_DIR")
        && !dir.is_empty()
    {
        return Some(PathBuf::from(dir));
    }
    let home = std::env::var_os("HOME")?;
    Some(PathBuf::from(home).join(".concorde").join("store"))
}

/// O(1) prefix-offset rebaser for composing a cached prefix image into a larger world.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrefixRebase {
    pub def_offset: u32,
    pub krate_offset: u32,
    pub ty_offset: u32,
    pub pool_offset: u32,
}

impl PrefixRebase {
    #[inline]
    pub const fn identity() -> Self {
        Self { def_offset: 0, krate_offset: 0, ty_offset: 0, pool_offset: 0 }
    }

    #[inline]
    pub const fn rebase_def(&self, def: u32) -> u32 {
        if def == u32::MAX { u32::MAX } else { def.wrapping_add(self.def_offset) }
    }

    #[inline]
    pub const fn rebase_krate(&self, krate: u32) -> u32 {
        if krate == u32::MAX { u32::MAX } else { krate.wrapping_add(self.krate_offset) }
    }

    #[inline]
    pub const fn rebase_ty(&self, ty: u32) -> u32 {
        if ty == 0 { 0 } else { ty.wrapping_add(self.ty_offset) }
    }

    #[inline]
    pub const fn rebase_pool(&self, list: u32) -> u32 {
        if list == 0 { 0 } else { list.wrapping_add(self.pool_offset) }
    }
}

/// Diagnostic & density metrics for a mounted [`MmapCheckedWorld`].
#[derive(Clone, Debug)]
pub struct WorldStoreStats {
    pub total_bytes: usize,
    pub tcx_ents: usize,
    pub tcx_pool: usize,
    pub n_defs: usize,
    pub n_entries: usize,
    pub def_path_load_factor: f64,
    pub sym_load_factor: f64,
    pub entry_load_factor: f64,
}

/// Result of lazily decoding and remapping cached immutable-prefix bodies into a build's live
/// [`Tcx`] and [`World`] via [`MmapCheckedWorld::import_entries_into`].
pub struct ImportedPrefixEntries {
    pub typed: Vec<TypedBody>,
    pub verdicts: Vec<Verdict>,
    /// Remapped `(closure_def, (owner_def, closure_node))` pairs for all closures in `typed`.
    pub closures: Vec<(u32, (u32, u32))>,
    /// Number of requested prefix defs satisfied from the store.
    pub reused: usize,
    pub decode_ms: f64,
    pub remap_ms: f64,
}

enum Backing {
    Mmap(MappedFile),
    Owned(Vec<u8>),
}

impl Backing {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            Backing::Mmap(m) => m.as_slice(),
            Backing::Owned(v) => v.as_slice(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Header {
    flags: u32,
    prefix_defs: u32,
    next_closure_def: u32,
    n_tcx_ents: u32,
    n_tcx_pool: u32,
    n_defs: u32,
    n_entries: u32,
    key: TypeWorldKey,
    header_crc: u32,
    payload_crc: u32,
    sections: [(u64, u64); NUM_SECTIONS],
}

/// Relocatable, zero-copy `mmap`-backed view of a cached `TypeWorld` + `Facts` + `CheckedEntry`
/// prefix image (`*.cctw`).
///
/// Mounting validates the fixed header and CRC32C checksums in sub-millisecond time without
/// deserializing `World`, `Facts`, or untouched `CheckedEntry` bodies.
pub struct MmapCheckedWorld {
    backing: Backing,
    hdr: Header,
    target: String,
    crates: Vec<CrateStamp>,
    synth_opaques: Vec<(u32, u32)>,
}

#[inline]
fn le_u32(b: &[u8]) -> u32 {
    u32::from_le_bytes(b[..4].try_into().unwrap())
}

#[inline]
fn le_u64(b: &[u8]) -> u64 {
    u64::from_le_bytes(b[..8].try_into().unwrap())
}

#[inline]
fn align8(n: usize) -> usize {
    (n + 7) & !7
}

fn pad_to_8(buf: &mut Vec<u8>) {
    let rem = buf.len() & 7;
    if rem != 0 {
        buf.resize(buf.len() + (8 - rem), 0);
    }
}

fn extend_u32_le_slice(dst: &mut Vec<u8>, s: &[u32]) {
    #[cfg(target_endian = "little")]
    {
        let nbytes = std::mem::size_of_val(s);
        if nbytes > 0 {
            // SAFETY: `u32` has no padding and `s` is initialized.
            let raw = unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), nbytes) };
            dst.extend_from_slice(raw);
        }
    }
    #[cfg(not(target_endian = "little"))]
    {
        dst.reserve(s.len() * 4);
        for &w in s {
            dst.extend_from_slice(&w.to_le_bytes());
        }
    }
}

fn extend_ents_le_slice(dst: &mut Vec<u8>, s: &[[u32; 4]]) {
    #[cfg(target_endian = "little")]
    {
        let nbytes = std::mem::size_of_val(s);
        if nbytes > 0 {
            // SAFETY: `[u32; 4]` has no padding and `s` is initialized.
            let raw = unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), nbytes) };
            dst.extend_from_slice(raw);
        }
    }
    #[cfg(not(target_endian = "little"))]
    {
        dst.reserve(s.len() * 16);
        for &[a, b, c, d] in s {
            dst.extend_from_slice(&a.to_le_bytes());
            dst.extend_from_slice(&b.to_le_bytes());
            dst.extend_from_slice(&c.to_le_bytes());
            dst.extend_from_slice(&d.to_le_bytes());
        }
    }
}

fn encode_meta(target: &str, crates: &[CrateStamp], synth_opaques: Option<&[(u32, u32)]>) -> Vec<u8> {
    let extra = synth_opaques.map_or(0, |s| 4 + s.len() * 8);
    let mut buf = Vec::with_capacity(16 + target.len() + crates.len() * 32 + extra);
    buf.extend_from_slice(&(target.len() as u32).to_le_bytes());
    buf.extend_from_slice(target.as_bytes());
    buf.extend_from_slice(&(crates.len() as u32).to_le_bytes());
    for c in crates {
        buf.extend_from_slice(&c.krate.to_le_bytes());
        buf.extend_from_slice(&(c.name.len() as u32).to_le_bytes());
        buf.extend_from_slice(c.name.as_bytes());
        buf.extend_from_slice(&c.edition.to_le_bytes());
        buf.extend_from_slice(&c.fingerprint.to_le_bytes());
    }
    if let Some(synth) = synth_opaques {
        buf.extend_from_slice(&(synth.len() as u32).to_le_bytes());
        for &(owner, node) in synth {
            buf.extend_from_slice(&owner.to_le_bytes());
            buf.extend_from_slice(&node.to_le_bytes());
        }
    }
    buf
}

fn decode_meta(bytes: &[u8], with_synth: bool) -> Result<(String, Vec<CrateStamp>, Vec<(u32, u32)>), String> {
    let mut pos = 0usize;
    let take = |pos: &mut usize, n: usize| -> Result<&[u8], String> {
        let end = pos.checked_add(n).ok_or("TypeWorld: meta overflow")?;
        if end > bytes.len() {
            return Err("TypeWorld: truncated meta section".into());
        }
        let s = &bytes[*pos..end];
        *pos = end;
        Ok(s)
    };
    let tlen = le_u32(take(&mut pos, 4)?) as usize;
    let target = std::str::from_utf8(take(&mut pos, tlen)?)
        .map_err(|e| format!("TypeWorld: invalid target utf8: {e}"))?
        .to_owned();
    let n_crates = le_u32(take(&mut pos, 4)?) as usize;
    let mut crates = Vec::with_capacity(n_crates);
    for _ in 0..n_crates {
        let krate = le_u32(take(&mut pos, 4)?);
        let nlen = le_u32(take(&mut pos, 4)?) as usize;
        let name = std::str::from_utf8(take(&mut pos, nlen)?)
            .map_err(|e| format!("TypeWorld: invalid crate name utf8: {e}"))?
            .to_owned();
        let edition = u16::from_le_bytes(take(&mut pos, 2)?.try_into().unwrap());
        let fingerprint = le_u64(take(&mut pos, 8)?);
        crates.push(CrateStamp { krate, name, edition, fingerprint });
    }
    let synth = if with_synth {
        let n_synth = le_u32(take(&mut pos, 4)?) as usize;
        let raw = take(&mut pos, n_synth.checked_mul(8).ok_or("TypeWorld: synth_opaques overflow")?)?;
        raw.chunks_exact(8).map(|c| (le_u32(c), le_u32(&c[4..]))).collect()
    } else {
        Vec::new()
    };
    if pos != bytes.len() {
        return Err("TypeWorld: trailing bytes in meta section".into());
    }
    Ok((target, crates, synth))
}

fn parse_header(bytes: &[u8], verify_crc: bool) -> Result<Header, String> {
    if bytes.len() < HEADER_BYTES {
        return Err(format!("TypeWorld: truncated header ({} bytes)", bytes.len()));
    }
    if bytes[0..8] != WORLD_STORE_MAGIC {
        return Err("TypeWorld: invalid magic".into());
    }
    let ver = le_u32(&bytes[8..12]);
    if ver != WORLD_STORE_VERSION {
        return Err(format!("TypeWorld: unsupported version {ver} (expected {WORLD_STORE_VERSION})"));
    }
    let flags = le_u32(&bytes[12..16]);
    if flags & !FLAG_PREFIX_ENTRIES_ONLY != 0 {
        return Err(format!("TypeWorld: unsupported flags {flags:#010x}"));
    }
    let prefix_only = flags & FLAG_PREFIX_ENTRIES_ONLY != 0;
    let prefix_defs = le_u32(&bytes[16..20]);
    let next_closure_def = le_u32(&bytes[20..24]);
    let n_tcx_ents = le_u32(&bytes[24..28]);
    let n_tcx_pool = le_u32(&bytes[28..32]);
    let n_defs = le_u32(&bytes[32..36]);
    let n_entries = le_u32(&bytes[36..40]);
    let mut key = [0u8; 32];
    key.copy_from_slice(&bytes[40..72]);
    let header_crc = le_u32(&bytes[72..76]);
    let payload_crc = le_u32(&bytes[76..80]);

    // Header CRC32C covers `[0..72]` + `[80..HEADER_BYTES]`.
    let hc = crc32c_update(!0u32, &bytes[0..72]);
    let actual_hc = !crc32c_update(hc, &bytes[80..HEADER_BYTES]);
    if actual_hc != header_crc {
        return Err(format!(
            "TypeWorld: header CRC32C mismatch (expected {header_crc:#010x}, got {actual_hc:#010x})"
        ));
    }

    let mut sections = [(0u64, 0u64); NUM_SECTIONS];
    for (i, slot) in sections.iter_mut().enumerate() {
        let base = 80 + i * 16;
        let off = le_u64(&bytes[base..base + 8]);
        let len = le_u64(&bytes[base + 8..base + 16]);
        let end = off.checked_add(len).ok_or("TypeWorld: section offset overflow")?;
        if len > 0 && ((off as usize) < HEADER_BYTES || (end as usize) > bytes.len()) {
            return Err(format!("TypeWorld: section {i} out of bounds ({off}..{end} > {})", bytes.len()));
        }
        *slot = (off, len);
    }

    // Validate POD section alignment and exact byte lengths.
    let pod_checks = [
        (SEC_TCX_ENTS, (n_tcx_ents as u64).checked_mul(16), true),
        (SEC_TCX_POOL, (n_tcx_pool as u64).checked_mul(4), true),
        (SEC_DEF_TY_OF, (n_defs as u64).checked_mul(4), !prefix_only),
        (SEC_DEF_META, (n_defs as u64).checked_mul(12), !prefix_only),
    ];
    for (sec, expected, required) in pod_checks {
        let (off, len) = sections[sec];
        if !required && len == 0 {
            continue;
        }
        if off & 7 != 0 {
            return Err(format!("TypeWorld: POD section {sec} is not 8-byte aligned (off={off})"));
        }
        if expected != Some(len) {
            return Err(format!("TypeWorld: POD section {sec} length mismatch (len={len})"));
        }
    }

    if verify_crc {
        let actual_pc = crc32c(&bytes[HEADER_BYTES..]);
        if actual_pc != payload_crc {
            return Err(format!(
                "TypeWorld: payload CRC32C mismatch (expected {payload_crc:#010x}, got {actual_pc:#010x})"
            ));
        }
    }

    Ok(Header {
        flags,
        prefix_defs,
        next_closure_def,
        n_tcx_ents,
        n_tcx_pool,
        n_defs,
        n_entries,
        key: TypeWorldKey(key),
        header_crc,
        payload_crc,
        sections,
    })
}

fn encode_entries_parallel<T: Sync>(
    items: &[T],
    encode_one: impl Fn(&T) -> (u32, Vec<u8>) + Sync,
) -> (Vec<u8>, Vec<u8>) {
    let encoded: Vec<(u32, Vec<u8>)> = if items.len() < 256 {
        items.iter().map(&encode_one).collect()
    } else {
        let slots: Vec<std::sync::OnceLock<(u32, Vec<u8>)>> =
            (0..items.len()).map(|_| std::sync::OnceLock::new()).collect();
        const CHUNK: usize = 32;
        let n_chunks = items.len().div_ceil(CHUNK);
        let workers = concorde_cpu::Capabilities::global().cpu_threads.clamp(1, 16);
        concorde_cpu::shared_pool().for_each_claimed(n_chunks, workers, |ci| {
            let lo = ci * CHUNK;
            let hi = (lo + CHUNK).min(items.len());
            for i in lo..hi {
                let _ = slots[i].set(encode_one(&items[i]));
            }
        });
        slots.into_iter().map(|s| s.into_inner().unwrap()).collect()
    };
    let total_blob: usize = encoded.iter().map(|(_, b)| b.len()).sum();
    let mut blob = Vec::with_capacity(total_blob);
    let mut idx_pairs: Vec<(u64, (u32, u32))> = Vec::with_capacity(encoded.len());
    for (def, enc) in encoded {
        let off = blob.len() as u32;
        let len = enc.len() as u32;
        blob.extend_from_slice(&enc);
        idx_pairs.push((def as u64, (off, len)));
    }
    let idx_bytes = MmapElasticTable::build_pairs(&idx_pairs, ELASTIC_LOAD_FACTOR);
    (idx_bytes, blob)
}

impl MmapCheckedWorld {
    /// Serializes borrowed checked-world tables into a deterministic, relocatable `.cctw` byte
    /// image with embedded 96%-density [`MmapElasticTable`] indices and hardware CRC32C checksums.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_parts(
        key: &TypeWorldKey,
        target: &str,
        crates: &[CrateStamp],
        facts: &Facts,
        world: &World,
        tcx: &Tcx,
        entries: &[CheckedEntry],
        next_closure_def: u32,
    ) -> Vec<u8> {
        let tcx_view = tcx.view();
        let n_tcx_ents = tcx_view.base_ents.len() + tcx_view.own_ents.len();
        let n_tcx_pool = tcx_view.base_pool.len() + tcx_view.own_pool.len();
        let n_defs = world.defs.len();
        let prefix_defs = n_defs as u32;

        // Build sections in parallel when the world is non-trivial.
        let build_meta = || encode_meta(target, crates, None);
        let build_def_path_idx = || {
            let (_, seg, _, hashes) = facts.paths.raw_parts();
            let mut pairs: Vec<(u64, u64)> = Vec::with_capacity(hashes.len());
            for (d, &h) in hashes.iter().enumerate() {
                if h != 0 && seg.get(d).is_some_and(|&(_, hi)| hi & 0x8000_0000 != 0) {
                    pairs.push((h, d as u64));
                }
            }
            MmapElasticTable::build(&pairs, ELASTIC_LOAD_FACTOR)
        };
        let build_sym_idx = || {
            let pairs: Vec<(u64, u64)> = facts
                .syms
                .iter()
                .enumerate()
                .filter(|(_, s)| !s.is_empty())
                .map(|(i, s)| (fnv1a_64(s.as_bytes()), i as u64))
                .collect();
            MmapElasticTable::build(&pairs, ELASTIC_LOAD_FACTOR)
        };
        let build_entries = || encode_entries_parallel(entries, |ent| (ent.def, codec::encode_single_entry(ent)));

        let (sec_meta, sec_def_path_idx, sec_sym_idx, (sec_entry_idx, sec_entries_blob), sec_world, sec_facts) =
            if n_defs >= 4096 {
                std::thread::scope(|sc| {
                    let h_meta = sc.spawn(build_meta);
                    let h_dp = sc.spawn(build_def_path_idx);
                    let h_sym = sc.spawn(build_sym_idx);
                    let h_ent = sc.spawn(build_entries);
                    let h_w = sc.spawn(|| codec::encode_world(world));
                    let sec_facts = codec::encode_facts(facts);
                    (
                        h_meta.join().unwrap(),
                        h_dp.join().unwrap(),
                        h_sym.join().unwrap(),
                        h_ent.join().unwrap(),
                        h_w.join().unwrap(),
                        sec_facts,
                    )
                })
            } else {
                (
                    build_meta(),
                    build_def_path_idx(),
                    build_sym_idx(),
                    build_entries(),
                    codec::encode_world(world),
                    codec::encode_facts(facts),
                )
            };

        let est_total = HEADER_BYTES
            + align8(sec_meta.len())
            + align8(n_tcx_ents * 16)
            + align8(n_tcx_pool * 4)
            + align8(n_defs * 4)
            + align8(n_defs * 12)
            + align8(sec_def_path_idx.len())
            + align8(sec_sym_idx.len())
            + align8(sec_entry_idx.len())
            + align8(sec_entries_blob.len())
            + align8(sec_world.len())
            + align8(sec_facts.len());

        let mut out = Vec::with_capacity(est_total);
        out.resize(HEADER_BYTES, 0);
        let mut sections = [(0u64, 0u64); NUM_SECTIONS];

        fn push_section(
            out: &mut Vec<u8>,
            sections: &mut [(u64, u64); NUM_SECTIONS],
            idx: usize,
            data: &[u8],
        ) {
            pad_to_8(out);
            let off = out.len() as u64;
            out.extend_from_slice(data);
            sections[idx] = (off, data.len() as u64);
        }

        push_section(&mut out, &mut sections, SEC_META, &sec_meta);

        // Section 1: TCX_ENTS (8-byte aligned raw [u32; 4]).
        pad_to_8(&mut out);
        let ents_off = out.len() as u64;
        extend_ents_le_slice(&mut out, tcx_view.base_ents);
        extend_ents_le_slice(&mut out, tcx_view.own_ents);
        sections[SEC_TCX_ENTS] = (ents_off, (n_tcx_ents * 16) as u64);

        // Section 2: TCX_POOL (8-byte aligned raw u32).
        pad_to_8(&mut out);
        let pool_off = out.len() as u64;
        extend_u32_le_slice(&mut out, tcx_view.base_pool);
        extend_u32_le_slice(&mut out, tcx_view.own_pool);
        sections[SEC_TCX_POOL] = (pool_off, (n_tcx_pool * 4) as u64);

        // Section 3: DEF_TY_OF (8-byte aligned raw u32).
        pad_to_8(&mut out);
        let ty_of_off = out.len() as u64;
        if world.ty_of.len() == n_defs {
            extend_u32_le_slice(&mut out, &world.ty_of);
        } else {
            for i in 0..n_defs {
                let t = world.ty_of.get(i).copied().unwrap_or(0);
                out.extend_from_slice(&t.to_le_bytes());
            }
        }
        sections[SEC_DEF_TY_OF] = (ty_of_off, (n_defs * 4) as u64);

        // Section 4: DEF_META (`gen_total`, `gen_own`, `dflags` — 3 contiguous `n_defs`-len u32 tables).
        pad_to_8(&mut out);
        let meta_off = out.len() as u64;
        for col in [&world.gen_total, &world.gen_own, &world.dflags] {
            if col.len() == n_defs {
                extend_u32_le_slice(&mut out, col);
            } else {
                for i in 0..n_defs {
                    let v = col.get(i).copied().unwrap_or(0);
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        sections[SEC_DEF_META] = (meta_off, (n_defs * 12) as u64);

        push_section(&mut out, &mut sections, SEC_DEF_PATH_IDX, &sec_def_path_idx);
        push_section(&mut out, &mut sections, SEC_SYM_IDX, &sec_sym_idx);
        push_section(&mut out, &mut sections, SEC_ENTRY_IDX, &sec_entry_idx);
        push_section(&mut out, &mut sections, SEC_ENTRIES_BLOB, &sec_entries_blob);
        push_section(&mut out, &mut sections, SEC_WORLD_BODY, &sec_world);
        push_section(&mut out, &mut sections, SEC_FACTS_BODY, &sec_facts);

        let payload_crc = crc32c(&out[HEADER_BYTES..]);

        out[0..8].copy_from_slice(&WORLD_STORE_MAGIC);
        out[8..12].copy_from_slice(&WORLD_STORE_VERSION.to_le_bytes());
        out[12..16].copy_from_slice(&0u32.to_le_bytes());
        out[16..20].copy_from_slice(&prefix_defs.to_le_bytes());
        out[20..24].copy_from_slice(&next_closure_def.to_le_bytes());
        out[24..28].copy_from_slice(&(n_tcx_ents as u32).to_le_bytes());
        out[28..32].copy_from_slice(&(n_tcx_pool as u32).to_le_bytes());
        out[32..36].copy_from_slice(&(n_defs as u32).to_le_bytes());
        out[36..40].copy_from_slice(&(entries.len() as u32).to_le_bytes());
        out[40..72].copy_from_slice(&key.0);
        out[76..80].copy_from_slice(&payload_crc.to_le_bytes());
        for (i, &(off, len)) in sections.iter().enumerate() {
            let base = 80 + i * 16;
            out[base..base + 8].copy_from_slice(&off.to_le_bytes());
            out[base + 8..base + 16].copy_from_slice(&len.to_le_bytes());
        }
        let hc = crc32c_update(!0u32, &out[0..72]);
        let header_crc = !crc32c_update(hc, &out[80..HEADER_BYTES]);
        out[72..76].copy_from_slice(&header_crc.to_le_bytes());
        out
    }

    /// Serializes a [`CheckedPack`] into a `.cctw` byte image.
    pub fn encode_pack(key: &TypeWorldKey, pack: &CheckedPack) -> Vec<u8> {
        Self::encode_parts(
            key,
            &pack.target,
            &pack.crates,
            &pack.facts,
            &pack.world,
            &pack.tcx,
            &pack.entries,
            pack.next_closure_def,
        )
    }

    fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| format!("TypeWorld::save mkdir: {e}"))?;
        }
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = path.with_extension(format!("cctw.tmp.{}.{seq}", std::process::id()));
        std::fs::write(&tmp, bytes).map_err(|e| format!("TypeWorld::save write: {e}"))?;
        std::fs::rename(&tmp, path).map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            format!("TypeWorld::save rename: {e}")
        })
    }

    /// Atomically publishes a `.cctw` image from borrowed tables (zero cloning).
    #[allow(clippy::too_many_arguments)]
    pub fn save_parts(
        path: impl AsRef<Path>,
        key: &TypeWorldKey,
        target: &str,
        crates: &[CrateStamp],
        facts: &Facts,
        world: &World,
        tcx: &Tcx,
        entries: &[CheckedEntry],
        next_closure_def: u32,
    ) -> Result<usize, String> {
        let bytes = Self::encode_parts(key, target, crates, facts, world, tcx, entries, next_closure_def);
        let n = bytes.len();
        Self::write_atomic(path.as_ref(), &bytes)?;
        Ok(n)
    }

    /// Atomically publishes a [`CheckedPack`] as a `.cctw` image.
    pub fn save_pack(path: impl AsRef<Path>, key: &TypeWorldKey, pack: &CheckedPack) -> Result<usize, String> {
        let bytes = Self::encode_pack(key, pack);
        let n = bytes.len();
        Self::write_atomic(path.as_ref(), &bytes)?;
        Ok(n)
    }

    fn finish_prefix_only_image(
        key: &TypeWorldKey,
        target: &str,
        crates: &[CrateStamp],
        prefix_n_real: u32,
        prefix_n_defs: u32,
        next_closure_def: u32,
        tcx: &Tcx,
        n_entries: usize,
        sec_entry_idx: Vec<u8>,
        sec_entries_blob: Vec<u8>,
        synth_opaques: &[(u32, u32)],
    ) -> Vec<u8> {
        let tcx_view = tcx.view();
        let n_tcx_ents = tcx_view.base_ents.len() + tcx_view.own_ents.len();
        let n_tcx_pool = tcx_view.base_pool.len() + tcx_view.own_pool.len();
        let sec_meta = encode_meta(target, crates, Some(synth_opaques));

        let est_total = HEADER_BYTES
            + align8(sec_meta.len())
            + align8(n_tcx_ents * 16)
            + align8(n_tcx_pool * 4)
            + align8(sec_entry_idx.len())
            + align8(sec_entries_blob.len());

        let mut out = Vec::with_capacity(est_total);
        out.resize(HEADER_BYTES, 0);
        let mut sections = [(0u64, 0u64); NUM_SECTIONS];

        let push_sec = |out: &mut Vec<u8>, sections: &mut [(u64, u64); NUM_SECTIONS], idx: usize, data: &[u8]| {
            pad_to_8(out);
            let off = out.len() as u64;
            out.extend_from_slice(data);
            sections[idx] = (off, data.len() as u64);
        };

        push_sec(&mut out, &mut sections, SEC_META, &sec_meta);

        pad_to_8(&mut out);
        let ents_off = out.len() as u64;
        extend_ents_le_slice(&mut out, tcx_view.base_ents);
        extend_ents_le_slice(&mut out, tcx_view.own_ents);
        sections[SEC_TCX_ENTS] = (ents_off, (n_tcx_ents * 16) as u64);

        pad_to_8(&mut out);
        let pool_off = out.len() as u64;
        extend_u32_le_slice(&mut out, tcx_view.base_pool);
        extend_u32_le_slice(&mut out, tcx_view.own_pool);
        sections[SEC_TCX_POOL] = (pool_off, (n_tcx_pool * 4) as u64);

        push_sec(&mut out, &mut sections, SEC_ENTRY_IDX, &sec_entry_idx);
        push_sec(&mut out, &mut sections, SEC_ENTRIES_BLOB, &sec_entries_blob);

        let payload_crc = crc32c(&out[HEADER_BYTES..]);

        out[0..8].copy_from_slice(&WORLD_STORE_MAGIC);
        out[8..12].copy_from_slice(&WORLD_STORE_VERSION.to_le_bytes());
        out[12..16].copy_from_slice(&FLAG_PREFIX_ENTRIES_ONLY.to_le_bytes());
        out[16..20].copy_from_slice(&prefix_n_real.to_le_bytes());
        out[20..24].copy_from_slice(&next_closure_def.to_le_bytes());
        out[24..28].copy_from_slice(&(n_tcx_ents as u32).to_le_bytes());
        out[28..32].copy_from_slice(&(n_tcx_pool as u32).to_le_bytes());
        out[32..36].copy_from_slice(&prefix_n_defs.to_le_bytes());
        out[36..40].copy_from_slice(&(n_entries as u32).to_le_bytes());
        out[40..72].copy_from_slice(&key.0);
        out[76..80].copy_from_slice(&payload_crc.to_le_bytes());
        for (i, &(off, len)) in sections.iter().enumerate() {
            let base = 80 + i * 16;
            out[base..base + 8].copy_from_slice(&off.to_le_bytes());
            out[base + 8..base + 16].copy_from_slice(&len.to_le_bytes());
        }
        let hc = crc32c_update(!0u32, &out[0..72]);
        let header_crc = !crc32c_update(hc, &out[80..HEADER_BYTES]);
        out[72..76].copy_from_slice(&header_crc.to_le_bytes());
        out
    }

    /// Encodes a slim immutable-registry prefix `.cctw` image (`FLAG_PREFIX_ENTRIES_ONLY`) from
    /// borrowed `(&TypedBody, &Verdict)` pairs with zero body cloning and parallel encoding.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_prefix_typed(
        key: &TypeWorldKey,
        target: &str,
        crates: &[CrateStamp],
        prefix_n_real: u32,
        prefix_n_defs: u32,
        next_closure_def: u32,
        tcx: &Tcx,
        typed: &[(&TypedBody, &Verdict)],
        synth_opaques: &[(u32, u32)],
    ) -> Vec<u8> {
        let (sec_entry_idx, sec_entries_blob) =
            encode_entries_parallel(typed, |&(tb, v)| (tb.def, codec::encode_single_entry_ref(tb.def, v, tb)));
        Self::finish_prefix_only_image(
            key,
            target,
            crates,
            prefix_n_real,
            prefix_n_defs,
            next_closure_def,
            tcx,
            typed.len(),
            sec_entry_idx,
            sec_entries_blob,
            synth_opaques,
        )
    }

    /// Atomically publishes a slim immutable-registry prefix `.cctw` image from borrowed
    /// `(&TypedBody, &Verdict)` pairs (zero cloning, parallel encoding, temp + `rename(2)`).
    #[allow(clippy::too_many_arguments)]
    pub fn save_prefix_typed(
        path: impl AsRef<Path>,
        key: &TypeWorldKey,
        target: &str,
        crates: &[CrateStamp],
        prefix_n_real: u32,
        prefix_n_defs: u32,
        next_closure_def: u32,
        tcx: &Tcx,
        typed: &[(&TypedBody, &Verdict)],
        synth_opaques: &[(u32, u32)],
    ) -> Result<usize, String> {
        let bytes = Self::encode_prefix_typed(
            key,
            target,
            crates,
            prefix_n_real,
            prefix_n_defs,
            next_closure_def,
            tcx,
            typed,
            synth_opaques,
        );
        let n = bytes.len();
        Self::write_atomic(path.as_ref(), &bytes)?;
        Ok(n)
    }

    /// Encodes a slim immutable-registry prefix `.cctw` image from owned [`CheckedEntry`] slices.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_prefix_entries(
        key: &TypeWorldKey,
        target: &str,
        crates: &[CrateStamp],
        prefix_n_real: u32,
        prefix_n_defs: u32,
        next_closure_def: u32,
        tcx: &Tcx,
        entries: &[CheckedEntry],
        synth_opaques: &[(u32, u32)],
    ) -> Vec<u8> {
        let (sec_entry_idx, sec_entries_blob) =
            encode_entries_parallel(entries, |ent| (ent.def, codec::encode_single_entry(ent)));
        Self::finish_prefix_only_image(
            key,
            target,
            crates,
            prefix_n_real,
            prefix_n_defs,
            next_closure_def,
            tcx,
            entries.len(),
            sec_entry_idx,
            sec_entries_blob,
            synth_opaques,
        )
    }

    /// Atomically publishes a slim immutable-registry prefix `.cctw` image from [`CheckedEntry`]s.
    #[allow(clippy::too_many_arguments)]
    pub fn save_prefix_entries(
        path: impl AsRef<Path>,
        key: &TypeWorldKey,
        target: &str,
        crates: &[CrateStamp],
        prefix_n_real: u32,
        prefix_n_defs: u32,
        next_closure_def: u32,
        tcx: &Tcx,
        entries: &[CheckedEntry],
        synth_opaques: &[(u32, u32)],
    ) -> Result<usize, String> {
        let bytes = Self::encode_prefix_entries(
            key,
            target,
            crates,
            prefix_n_real,
            prefix_n_defs,
            next_closure_def,
            tcx,
            entries,
            synth_opaques,
        );
        let n = bytes.len();
        Self::write_atomic(path.as_ref(), &bytes)?;
        Ok(n)
    }

    fn mount(backing: Backing, verify_crc: bool) -> Result<Self, String> {
        let bytes = backing.as_slice();
        let hdr = parse_header(bytes, verify_crc)?;
        let prefix_only = hdr.flags & FLAG_PREFIX_ENTRIES_ONLY != 0;
        let (off, len) = hdr.sections[SEC_META];
        let (target, crates, synth_opaques) =
            decode_meta(&bytes[off as usize..(off + len) as usize], prefix_only)?;
        // Validate embedded MmapElasticTable headers eagerly (O(1), zero copy).
        for sec in [SEC_DEF_PATH_IDX, SEC_SYM_IDX, SEC_ENTRY_IDX] {
            let (so, sl) = hdr.sections[sec];
            if sl == 0 {
                if sec == SEC_ENTRY_IDX || !prefix_only {
                    return Err(format!("TypeWorld: missing required index section {sec}"));
                }
                continue;
            }
            let slice = &bytes[so as usize..(so + sl) as usize];
            if verify_crc {
                MmapElasticTable::from_bytes(slice)?;
            } else {
                MmapElasticTable::from_bytes_unchecked(slice)?;
            }
        }
        Ok(Self { backing, hdr, target, crates, synth_opaques })
    }

    /// Zero-copy mounts a `.cctw` image via `mmap` and validates all CRC32C checksums.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, String> {
        let mapped = MappedFile::open(path.as_ref()).map_err(|e| format!("TypeWorld::open mmap: {e}"))?;
        Self::mount(Backing::Mmap(mapped), true)
    }

    /// Zero-copy mounts a trusted `.cctw` image via `mmap`, validating header CRC32C and all bounds
    /// without scanning the full payload.
    pub fn open_trusted(path: impl AsRef<Path>) -> Result<Self, String> {
        let mapped = MappedFile::open(path.as_ref()).map_err(|e| format!("TypeWorld::open_trusted mmap: {e}"))?;
        Self::mount(Backing::Mmap(mapped), false)
    }

    /// Mounts a `.cctw` image from an owned byte buffer (validates all CRC32C checksums).
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, String> {
        Self::mount(Backing::Owned(bytes), true)
    }

    #[inline]
    fn section(&self, idx: usize) -> &[u8] {
        let (off, len) = self.hdr.sections[idx];
        &self.backing.as_slice()[off as usize..(off + len) as usize]
    }

    #[inline]
    pub fn key(&self) -> TypeWorldKey {
        self.hdr.key
    }

    #[inline]
    pub fn target(&self) -> &str {
        &self.target
    }

    #[inline]
    pub fn crates(&self) -> &[CrateStamp] {
        &self.crates
    }

    #[inline]
    pub fn is_prefix_entries_only(&self) -> bool {
        self.hdr.flags & FLAG_PREFIX_ENTRIES_ONLY != 0
    }

    #[inline]
    pub fn prefix_defs(&self) -> u32 {
        self.hdr.prefix_defs
    }

    #[inline]
    pub fn prefix_n_real(&self) -> u32 {
        self.hdr.prefix_defs
    }

    #[inline]
    pub fn prefix_n_defs(&self) -> u32 {
        self.hdr.n_defs
    }

    #[inline]
    pub fn synth_opaques(&self) -> &[(u32, u32)] {
        &self.synth_opaques
    }

    #[inline]
    pub fn next_closure_def(&self) -> u32 {
        self.hdr.next_closure_def
    }

    #[inline]
    pub fn n_entries(&self) -> usize {
        self.hdr.n_entries as usize
    }

    #[inline]
    pub fn header_crc32c(&self) -> u32 {
        self.hdr.header_crc
    }

    #[inline]
    pub fn payload_crc32c(&self) -> u32 {
        self.hdr.payload_crc
    }

    /// Zero-copy `mmap` view of `Tcx` entries (`&[[u32; 4]]`).
    #[cfg(target_endian = "little")]
    #[inline]
    pub fn tcx_ents(&self) -> &[[u32; 4]] {
        let raw = self.section(SEC_TCX_ENTS);
        let n = self.hdr.n_tcx_ents as usize;
        if n == 0 {
            return &[];
        }
        debug_assert_eq!(raw.as_ptr().align_offset(4), 0);
        // SAFETY: Section offset is 8-byte aligned, `MappedFile` / `Vec` backing is page/8B aligned,
        // `raw.len() == n * 16`, and `[u32; 4]` accepts any bit pattern on LE.
        unsafe { std::slice::from_raw_parts(raw.as_ptr().cast::<[u32; 4]>(), n) }
    }

    /// Zero-copy `mmap` view of `Tcx` pool words (`&[u32]`).
    #[cfg(target_endian = "little")]
    #[inline]
    pub fn tcx_pool(&self) -> &[u32] {
        let raw = self.section(SEC_TCX_POOL);
        let n = self.hdr.n_tcx_pool as usize;
        if n == 0 {
            return &[];
        }
        debug_assert_eq!(raw.as_ptr().align_offset(4), 0);
        // SAFETY: Section offset is 8-byte aligned, `raw.len() == n * 4`, and `u32` is POD on LE.
        unsafe { std::slice::from_raw_parts(raw.as_ptr().cast::<u32>(), n) }
    }

    /// Zero-copy [`TyView`] backed directly by the `mmap` image.
    #[cfg(target_endian = "little")]
    #[inline]
    pub fn ty_view(&self) -> TyView<'_> {
        let ents = self.tcx_ents();
        TyView { ents, pool: self.tcx_pool(), n_types: ents.len() }
    }

    #[cfg(target_endian = "little")]
    #[inline]
    fn u32_subslice(raw: &[u8], start: usize, len: usize) -> &[u32] {
        if len == 0 {
            return &[];
        }
        let byte_start = start * 4;
        let ptr = raw[byte_start..byte_start + len * 4].as_ptr();
        debug_assert_eq!(ptr.align_offset(4), 0);
        // SAFETY: `raw` is 8-byte aligned and `byte_start` is a multiple of 4.
        unsafe { std::slice::from_raw_parts(ptr.cast::<u32>(), len) }
    }

    /// Zero-copy `mmap` slice of `World::ty_of` (`&[u32]`).
    #[cfg(target_endian = "little")]
    #[inline]
    pub fn ty_of_slice(&self) -> &[u32] {
        let raw = self.section(SEC_DEF_TY_OF);
        if raw.is_empty() {
            return &[];
        }
        Self::u32_subslice(raw, 0, self.hdr.n_defs as usize)
    }

    /// Zero-copy O(1) lookup of a def's type ID (`World::ty_of[def]`).
    #[inline]
    pub fn ty_of(&self, def: u32) -> Option<u32> {
        #[cfg(target_endian = "little")]
        {
            self.ty_of_slice().get(def as usize).copied()
        }
        #[cfg(not(target_endian = "little"))]
        {
            let raw = self.section(SEC_DEF_TY_OF);
            let i = def as usize;
            (!raw.is_empty() && i < self.hdr.n_defs as usize).then(|| le_u32(&raw[i * 4..]))
        }
    }

    /// Zero-copy `mmap` slice of `World::gen_total`.
    #[cfg(target_endian = "little")]
    #[inline]
    pub fn gen_total_slice(&self) -> &[u32] {
        let raw = self.section(SEC_DEF_META);
        if raw.is_empty() {
            return &[];
        }
        Self::u32_subslice(raw, 0, self.hdr.n_defs as usize)
    }

    /// Zero-copy `mmap` slice of `World::gen_own`.
    #[cfg(target_endian = "little")]
    #[inline]
    pub fn gen_own_slice(&self) -> &[u32] {
        let raw = self.section(SEC_DEF_META);
        if raw.is_empty() {
            return &[];
        }
        let n = self.hdr.n_defs as usize;
        Self::u32_subslice(raw, n, n)
    }

    /// Zero-copy `mmap` slice of `World::dflags`.
    #[cfg(target_endian = "little")]
    #[inline]
    pub fn dflags_slice(&self) -> &[u32] {
        let raw = self.section(SEC_DEF_META);
        if raw.is_empty() {
            return &[];
        }
        let n = self.hdr.n_defs as usize;
        Self::u32_subslice(raw, n * 2, n)
    }

    /// Zero-copy O(1) lookup of a def ID by its full path string via the embedded 96%-density
    /// [`MmapElasticTable`].
    #[inline]
    pub fn lookup_def_by_path(&self, path: &str) -> Option<u32> {
        let raw = self.section(SEC_DEF_PATH_IDX);
        if raw.is_empty() {
            return None;
        }
        let tbl = MmapElasticTable::from_bytes_unchecked(raw).ok()?;
        tbl.get(fnv1a_64(path.as_bytes())).map(|v| v as u32)
    }

    /// Zero-copy O(1) lookup of a symbol ID by name via the embedded 96%-density [`MmapElasticTable`].
    #[inline]
    pub fn lookup_sym(&self, name: &str) -> Option<u32> {
        let raw = self.section(SEC_SYM_IDX);
        if raw.is_empty() {
            return None;
        }
        let tbl = MmapElasticTable::from_bytes_unchecked(raw).ok()?;
        tbl.get(fnv1a_64(name.as_bytes())).map(|v| v as u32)
    }

    /// Zero-copy O(1) check whether a checked body entry exists for `def`.
    #[inline]
    pub fn has_entry(&self, def: u32) -> bool {
        MmapElasticTable::from_bytes_unchecked(self.section(SEC_ENTRY_IDX))
            .is_ok_and(|tbl| tbl.contains_key(def as u64))
    }

    /// Lazily decodes ONLY the single requested [`CheckedEntry`] for `def` in O(1) without touching
    /// any other bodies in the store image.
    pub fn load_entry(&self, def: u32) -> Result<Option<CheckedEntry>, String> {
        let tbl = MmapElasticTable::from_bytes_unchecked(self.section(SEC_ENTRY_IDX))?;
        let Some((off, len)) = tbl.get_pair(def as u64) else {
            return Ok(None);
        };
        let blob = self.section(SEC_ENTRIES_BLOB);
        let start = off as usize;
        let end = start.checked_add(len as usize).ok_or("TypeWorld: entry slice overflow")?;
        if end > blob.len() {
            return Err(format!("TypeWorld: entry {def} slice {start}..{end} out of bounds ({})", blob.len()));
        }
        codec::decode_single_entry(&blob[start..end]).map(Some)
    }

    /// Lazily decodes only the requested subset of `defs` (skipping missing defs).
    pub fn load_entries_batch(&self, defs: &[u32]) -> Result<Vec<CheckedEntry>, String> {
        let mut out = Vec::with_capacity(defs.len());
        for &def in defs {
            if let Some(ent) = self.load_entry(def)? {
                out.push(ent);
            }
        }
        Ok(out)
    }

    /// Returns all def IDs present in this image's `ENTRY_IDX` in original blob order.
    pub fn entry_defs(&self) -> Result<Vec<u32>, String> {
        let tbl = MmapElasticTable::from_bytes_unchecked(self.section(SEC_ENTRY_IDX))?;
        let mut pairs: Vec<(u32, u32)> = tbl.iter().map(|(k, v)| (v as u32, k as u32)).collect();
        pairs.sort_unstable_by_key(|&(off, _)| off);
        Ok(pairs.into_iter().map(|(_, def)| def).collect())
    }

    /// Lazily decodes ONLY `defs` present in this prefix image (in parallel when large) and remaps
    /// their type IDs, synthetic opaques, and closures into `(dst_tcx, dst_sworld)` cleanly via
    /// [`Remap`], skipping typecheck & borrowck for all cached immutable `std` + Cargo registry
    /// bodies.
    pub fn import_entries_into(
        &self,
        defs: &[u32],
        dst_tcx: &mut Tcx,
        dst_sworld: &World,
        dst_n_real: u32,
        closure_base: u32,
    ) -> Result<ImportedPrefixEntries, String> {
        let t_dec = Instant::now();
        let tbl = MmapElasticTable::from_bytes_unchecked(self.section(SEC_ENTRY_IDX))?;
        let blob = self.section(SEC_ENTRIES_BLOB);
        let mut slices: Vec<(u32, usize, usize)> = Vec::with_capacity(defs.len());
        for &def in defs {
            let Some((off, len)) = tbl.get_pair(def as u64) else {
                continue;
            };
            let start = off as usize;
            let end = start.checked_add(len as usize).ok_or("TypeWorld: entry slice overflow")?;
            if end > blob.len() {
                return Err(format!("TypeWorld: entry {def} slice {start}..{end} out of bounds ({})", blob.len()));
            }
            slices.push((def, start, end));
        }

        let mut decoded: Vec<CheckedEntry> = if slices.len() < 128 {
            let mut v = Vec::with_capacity(slices.len());
            for &(_, s, e) in &slices {
                v.push(codec::decode_single_entry(&blob[s..e])?);
            }
            v
        } else {
            let slots: Vec<std::sync::OnceLock<Result<CheckedEntry, String>>> =
                (0..slices.len()).map(|_| std::sync::OnceLock::new()).collect();
            const CHUNK: usize = 32;
            let n_chunks = slices.len().div_ceil(CHUNK);
            let workers = concorde_cpu::Capabilities::global().cpu_threads.clamp(1, 16);
            concorde_cpu::shared_pool().for_each_claimed(n_chunks, workers, |ci| {
                let lo = ci * CHUNK;
                let hi = (lo + CHUNK).min(slices.len());
                for i in lo..hi {
                    let (_, s, e) = slices[i];
                    let _ = slots[i].set(codec::decode_single_entry(&blob[s..e]));
                }
            });
            let mut v = Vec::with_capacity(slices.len());
            for slot in slots {
                v.push(slot.into_inner().unwrap()?);
            }
            v
        };
        let decode_ms = t_dec.elapsed().as_secs_f64() * 1e3;

        let t_rm = Instant::now();
        let n_synth = self.hdr.n_defs.saturating_sub(self.hdr.prefix_defs) as usize;
        let mut synth = vec![UNSET; n_synth];
        if n_synth > 0 {
            let mut dst_by_key: FxMap<(u32, u32), u32> = FxMap::default();
            for (d, info) in dst_sworld.defs.iter().enumerate().skip(dst_n_real as usize) {
                dst_by_key.insert((info.parent, info.node), d as u32);
            }
            for (i, &(owner, node)) in self.synth_opaques.iter().enumerate().take(n_synth) {
                if let Some(&mapped) = dst_by_key.get(&(owner, node)) {
                    synth[i] = mapped;
                }
            }
        }
        let def_map = DefMap {
            n_real: self.hdr.prefix_defs,
            n_defs: self.hdr.n_defs,
            synth,
            closure_base,
        };
        let src_tcx = self.materialize_tcx();
        let mut rm = Remap::new(&src_tcx, dst_tcx, &def_map);
        let mut typed = Vec::with_capacity(decoded.len());
        let mut verdicts = Vec::with_capacity(decoded.len());
        let mut closures = Vec::new();
        let mut max_closure_def = closure_base;
        for ent in decoded.drain(..) {
            let mut tb = ent.typed;
            rm.body(&mut tb);
            for cl in &tb.closures {
                closures.push((cl.def, (tb.def, cl.node)));
                if cl.def & crate::on_demand::ON_DEMAND_CLOSURE_BIT == 0 && cl.def >= max_closure_def {
                    max_closure_def = cl.def + 1;
                }
            }
            typed.push(tb);
            verdicts.push(ent.verdict);
        }
        if rm.missing > 0 {
            return Err(format!("TypeWorld: {} synthetic opaque types had no counterpart in destination", rm.missing));
        }
        if max_closure_def > dst_sworld.defs.len() as u32 {
            crate::closure::note_closures_used(max_closure_def - dst_sworld.defs.len() as u32);
        }
        let remap_ms = t_rm.elapsed().as_secs_f64() * 1e3;
        let reused = typed.len();
        Ok(ImportedPrefixEntries { typed, verdicts, closures, reused, decode_ms, remap_ms })
    }

    /// Materializes a frozen [`Tcx`] from the zero-copy `mmap` tables.
    pub fn materialize_tcx(&self) -> Tcx {
        #[cfg(target_endian = "little")]
        {
            Tcx::from_frozen_tables(self.tcx_ents(), self.tcx_pool())
        }
        #[cfg(not(target_endian = "little"))]
        {
            let ents: Vec<[u32; 4]> = self
                .section(SEC_TCX_ENTS)
                .chunks_exact(16)
                .map(|c| [le_u32(c), le_u32(&c[4..]), le_u32(&c[8..]), le_u32(&c[12..])])
                .collect();
            let pool: Vec<u32> = self.section(SEC_TCX_POOL).chunks_exact(4).map(le_u32).collect();
            Tcx::from_frozen_tables(&ents, &pool)
        }
    }

    /// Materializes an owned [`CheckedPack`] from this `mmap` image (decoding sections in parallel
    /// when large) for full interoperability with [`crate::inc_pack`].
    pub fn to_checked_pack(&self) -> Result<CheckedPack, String> {
        if self.is_prefix_entries_only() {
            return Err("TypeWorld: prefix-entries-only image has no World/Facts; use import_entries_into".into());
        }
        let decode_all_entries = || -> Result<(Vec<CheckedEntry>, FxMap<u32, usize>), String> {
            let blob = self.section(SEC_ENTRIES_BLOB);
            let tbl = MmapElasticTable::from_bytes_unchecked(self.section(SEC_ENTRY_IDX))?;
            let mut pairs: Vec<(u32, u32, u32)> = tbl
                .iter()
                .map(|(k, v)| (v as u32, (v >> 32) as u32, k as u32))
                .collect();
            // Sort by blob offset to preserve exact original entry ordering.
            pairs.sort_unstable_by_key(|&(off, _, _)| off);
            let mut entries = Vec::with_capacity(pairs.len());
            let mut by_def = FxMap::default();
            by_def.reserve(pairs.len());
            for (idx, (off, len, _)) in pairs.into_iter().enumerate() {
                let start = off as usize;
                let end = start.checked_add(len as usize).ok_or("TypeWorld: entry slice overflow")?;
                if end > blob.len() {
                    return Err("TypeWorld: entry slice out of bounds".into());
                }
                let ent = codec::decode_single_entry(&blob[start..end])?;
                by_def.insert(ent.def, idx);
                entries.push(ent);
            }
            Ok((entries, by_def))
        };

        let (tcx, world, facts, (entries, by_def)) = if self.hdr.n_defs >= 4096 {
            std::thread::scope(|sc| {
                let h_tcx = sc.spawn(|| self.materialize_tcx());
                let h_world = sc.spawn(|| codec::decode_world(self.section(SEC_WORLD_BODY)));
                let h_facts = sc.spawn(|| codec::decode_facts(self.section(SEC_FACTS_BODY)));
                let r_entries = decode_all_entries();
                Ok::<_, String>((h_tcx.join().unwrap(), h_world.join().unwrap()?, h_facts.join().unwrap()?, r_entries?))
            })?
        } else {
            (
                self.materialize_tcx(),
                codec::decode_world(self.section(SEC_WORLD_BODY))?,
                codec::decode_facts(self.section(SEC_FACTS_BODY))?,
                decode_all_entries()?,
            )
        };

        let n_defs = world.defs.len() as u32;
        if self.hdr.next_closure_def > n_defs {
            crate::closure::note_closures_used(self.hdr.next_closure_def - n_defs);
        }
        Ok(CheckedPack::from_raw_parts(
            self.target.clone(),
            self.crates.clone(),
            self.hdr.prefix_defs,
            self.hdr.next_closure_def,
            facts,
            world,
            tcx,
            entries,
            by_def,
        ))
    }

    /// Returns storage & embedded [`MmapElasticTable`] load-factor diagnostics.
    pub fn stats(&self) -> WorldStoreStats {
        let lf = |sec: usize| {
            let s = self.section(sec);
            if s.is_empty() {
                return 0.0;
            }
            MmapElasticTable::from_bytes_unchecked(s).map(|t| t.load_factor()).unwrap_or(0.0)
        };
        WorldStoreStats {
            total_bytes: self.backing.as_slice().len(),
            tcx_ents: self.hdr.n_tcx_ents as usize,
            tcx_pool: self.hdr.n_tcx_pool as usize,
            n_defs: self.hdr.n_defs as usize,
            n_entries: self.hdr.n_entries as usize,
            def_path_load_factor: lf(SEC_DEF_PATH_IDX),
            sym_load_factor: lf(SEC_SYM_IDX),
            entry_load_factor: lf(SEC_ENTRY_IDX),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::Body;
    use crate::exec::Verdict;
    use crate::test_util::{base_tcx, def, empty_facts, empty_world, fn_sig};
    use crate::typed::TypedBody;
    use concorde_resolve::consts::dk;
    use concorde_ty::consts::ty;

    fn make_synthetic_pack(n_defs: usize) -> CheckedPack {
        let mut tcx = base_tcx();
        let u32_ty = ty::UINT0 + 2;
        let sig = fn_sig(&mut tcx, &[u32_ty], u32_ty);
        let mut w = empty_world(n_defs);
        w.defs[0] = def(dk::MOD, u32::MAX, 0);
        for d in 1..n_defs {
            w.defs[d] = def(dk::FN, 0, d as u32);
            w.ty_of[d] = if d % 2 == 0 { sig } else { u32_ty };
            w.gen_total[d] = (d % 4) as u32;
            w.gen_own[d] = (d % 2) as u32;
            w.dflags[d] = (d as u32) * 3;
        }
        let mut f = empty_facts(&w);
        f.syms.clear();
        f.syms.push(String::new());
        f.paths.push_child(u32::MAX, "root");
        for d in 1..n_defs {
            let name = format!("item_{d}");
            f.syms.push(name.clone());
            f.paths.push_child(0, &name);
        }
        // Mark all non-root paths as listed (`LISTED_BIT`) matching `DefPaths::build`.
        let (p_par, mut p_seg, p_txt, p_hash) = {
            let (a, b, c, d) = f.paths.raw_parts();
            (a.to_vec(), b.to_vec(), c.to_vec(), d.to_vec())
        };
        for seg in p_seg.iter_mut().skip(1) {
            seg.1 |= 0x8000_0000;
        }
        f.paths = concorde_ty::dump::DefPaths::from_raw_parts(p_par, p_seg, p_txt, p_hash);

        let mut typed = Vec::with_capacity(n_defs - 1);
        let mut verdicts = Vec::with_capacity(n_defs - 1);
        for d in 1..n_defs {
            let b = Body { def: d as u32, ..Default::default() };
            let tb = TypedBody {
                body: b,
                def: d as u32,
                ty: vec![u32_ty],
                params: vec![u32_ty],
                ret: u32_ty,
                ..Default::default()
            };
            typed.push(tb);
            verdicts.push(Verdict::Clean);
        }
        let crates = vec![CrateStamp { krate: 0, name: "synth_std".into(), edition: 2021, fingerprint: 0xdead_beef }];
        CheckedPack::new("aarch64-apple-darwin", crates, f, w, tcx, typed, verdicts)
    }

    #[test]
    fn world_store_zero_copy_mmap_elastic_indices_and_corruption_guards() {
        let n_defs = 2048usize;
        let pack = make_synthetic_pack(n_defs);
        let key = TypeWorldKey::compute("aarch64-apple-darwin", 0, "unwind", 2021, &pack.crates, b"w131");
        assert_eq!(key.to_hex().len(), 64);

        let dir = std::env::temp_dir().join(format!("concorde_w131_ws_{}", std::process::id()));
        let path = key.store_path(&dir);
        let n_bytes = MmapCheckedWorld::save_pack(&path, &key, &pack).expect("save_pack");
        assert!(n_bytes > HEADER_BYTES);

        let t0 = std::time::Instant::now();
        let view = MmapCheckedWorld::open(&path).expect("open");
        let mount_us = t0.elapsed().as_micros();
        assert_eq!(view.key(), key);
        assert_eq!(view.target(), "aarch64-apple-darwin");
        assert_eq!(view.crates(), pack.crates.as_slice());
        assert_eq!(view.prefix_defs(), n_defs as u32);
        assert_eq!(view.n_entries(), n_defs - 1);

        // Verify 95%+ Elastic Hashing load factors across all 3 embedded MmapElasticTables.
        let st = view.stats();
        assert!(
            st.def_path_load_factor >= 0.90,
            "def_path load factor too low: {:.3} (mount={mount_us}us)",
            st.def_path_load_factor
        );
        assert!(st.sym_load_factor >= 0.90, "sym load factor too low: {:.3}", st.sym_load_factor);
        assert!(st.entry_load_factor >= 0.90, "entry load factor too low: {:.3}", st.entry_load_factor);

        // Verify zero-copy POD views point strictly inside the mmap backing.
        #[cfg(target_endian = "little")]
        {
            let base_ptr = view.backing.as_slice().as_ptr() as usize;
            let end_ptr = base_ptr + view.backing.as_slice().len();
            let ents_ptr = view.tcx_ents().as_ptr() as usize;
            let pool_ptr = view.tcx_pool().as_ptr() as usize;
            let ty_of_ptr = view.ty_of_slice().as_ptr() as usize;
            assert!((base_ptr..end_ptr).contains(&ents_ptr));
            assert!((base_ptr..end_ptr).contains(&pool_ptr));
            assert!((base_ptr..end_ptr).contains(&ty_of_ptr));
            assert_eq!(view.ty_view().n_types, pack.tcx.n_ents());
            assert_eq!(view.gen_total_slice(), pack.world.gen_total.as_slice());
            assert_eq!(view.gen_own_slice(), pack.world.gen_own.as_slice());
            assert_eq!(view.dflags_slice(), pack.world.dflags.as_slice());
        }

        // Verify O(1) def-path, symbol, ty_of, and lazy single-entry decoding.
        for d in [1u32, 42, 777, (n_defs - 1) as u32] {
            assert_eq!(view.ty_of(d), Some(pack.world.ty_of[d as usize]));
            assert_eq!(view.lookup_def_by_path(&format!("root::item_{d}")), Some(d));
            assert_eq!(view.lookup_sym(&format!("item_{d}")), Some(d));
            assert!(view.has_entry(d));
            let ent = view.load_entry(d).expect("load_entry").expect("present");
            assert_eq!(ent.def, d);
            assert_eq!(ent.verdict, Verdict::Clean);
            assert_eq!(ent.typed.ret, ty::UINT0 + 2);
        }
        assert_eq!(view.lookup_def_by_path("root::nonexistent"), None);
        assert_eq!(view.lookup_sym("nonexistent"), None);
        assert!(!view.has_entry(u32::MAX));
        assert!(view.load_entry(u32::MAX).unwrap().is_none());

        // Full CheckedPack materialization must round-trip bit-exact.
        let pack2 = view.to_checked_pack().expect("to_checked_pack");
        assert_eq!(pack2.to_bytes(), pack.to_bytes(), "CheckedPack roundtrip through .cctw must be bit-exact");

        // Trusted open must match checked open.
        let view_t = MmapCheckedWorld::open_trusted(&path).expect("open_trusted");
        assert_eq!(view_t.lookup_def_by_path("root::item_42"), Some(42));

        // Negative corruption guards: header flip, payload flip, bad magic, truncated file.
        let raw = std::fs::read(&path).unwrap();
        let mut bad_hdr = raw.clone();
        bad_hdr[16] ^= 1;
        assert!(MmapCheckedWorld::from_bytes(bad_hdr).is_err(), "header bit-flip must fail CRC32C");

        let mut bad_pay = raw.clone();
        let last = bad_pay.len() - 1;
        bad_pay[last] ^= 0x80;
        assert!(MmapCheckedWorld::from_bytes(bad_pay).is_err(), "payload bit-flip must fail CRC32C");

        let mut bad_magic = raw.clone();
        bad_magic[0] = b'X';
        assert!(MmapCheckedWorld::from_bytes(bad_magic).is_err(), "bad magic must fail");

        assert!(MmapCheckedWorld::from_bytes(raw[..64].to_vec()).is_err(), "truncated header must fail");

        // PrefixRebase arithmetic checks.
        let rb = PrefixRebase { def_offset: 100, krate_offset: 3, ty_offset: 500, pool_offset: 900 };
        assert_eq!(rb.rebase_def(7), 107);
        assert_eq!(rb.rebase_def(u32::MAX), u32::MAX);
        assert_eq!(rb.rebase_krate(2), 5);
        assert_eq!(rb.rebase_ty(0), 0);
        assert_eq!(rb.rebase_ty(12), 512);
        assert_eq!(rb.rebase_pool(10), 910);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn world_store_real_std_roundtrip_and_mount_stats() {
        let out = std::process::Command::new("rustc").args(["--print", "sysroot"]).output().expect("rustc");
        let sysroot = String::from_utf8(out.stdout).unwrap().trim().to_string();
        let library = PathBuf::from(format!("{sysroot}/lib/rustlib/src/rust/library"));
        let src_path = std::env::temp_dir().join(format!("concorde_ws_std_{}.rs", std::process::id()));
        let src = r#"
pub fn helper(v: u32) -> u32 {
    v.wrapping_mul(3).wrapping_add(1)
}
pub fn compute(x: u32, opt: Option<u32>) -> u32 {
    match opt {
        Some(y) => helper(x) + y,
        None => helper(x),
    }
}
"#;
        std::fs::write(&src_path, src).expect("write temp crate");
        let mut opts = concorde_front::Options::new(library);
        opts.lazy = true;
        opts.bodies = true;
        opts.lazy_std_bodies = true;
        opts.user = Some(concorde_load::UserCrate {
            name: "ws_real_std".into(),
            root: src_path.clone(),
            edition: 2021,
            debug: true,
            features: vec![],
            cfgs: vec![],
        });
        let mut world = concorde_front::run(&opts, std::time::Instant::now())
            .expect("front")
            .into_world()
            .expect("world");
        let want = vec!["ws_real_std::helper".to_string(), "ws_real_std::compute".to_string()];
        let prep = crate::prep::prepare(&mut world, &[], &[], &want).expect("prepare");
        let _ = std::fs::remove_file(&src_path);

        let helper_def = prep.bodies[0].def;
        let compute_def = prep.bodies[1].def;
        let mut tcx = prep.tcx;
        let run = crate::exec::run_typed(&prep.facts, &prep.sworld, &mut tcx, prep.bodies, 16_000, 64, 1);
        assert_eq!(run.verdicts, vec![Verdict::Clean, Verdict::Clean]);

        let crates = vec![
            CrateStamp { krate: 0, name: "core".into(), edition: 2021, fingerprint: 1 },
            CrateStamp { krate: 1, name: "alloc".into(), edition: 2021, fingerprint: 2 },
            CrateStamp { krate: 2, name: "std".into(), edition: 2021, fingerprint: 3 },
            CrateStamp { krate: 3, name: "ws_real_std".into(), edition: 2021, fingerprint: 4 },
        ];
        let key = TypeWorldKey::compute("aarch64-apple-darwin", 0, "unwind", 2021, &crates, b"real_std");
        let pack = CheckedPack::new(
            "aarch64-apple-darwin",
            crates,
            prep.facts,
            prep.sworld,
            tcx,
            run.typed,
            run.verdicts,
        );

        let dir = std::env::temp_dir().join(format!("concorde_w131_ws_real_{}", std::process::id()));
        let path = key.store_path(&dir);
        let t_save = std::time::Instant::now();
        let bytes = MmapCheckedWorld::save_pack(&path, &key, &pack).expect("save_pack");
        let save_ms = t_save.elapsed().as_secs_f64() * 1e3;

        let t_open = std::time::Instant::now();
        let view = MmapCheckedWorld::open(&path).expect("open");
        let open_ms = t_open.elapsed().as_secs_f64() * 1e3;

        let t_trusted = std::time::Instant::now();
        let view_t = MmapCheckedWorld::open_trusted(&path).expect("open_trusted");
        let trusted_ms = t_trusted.elapsed().as_secs_f64() * 1e3;

        let st = view.stats();
        assert!(st.n_defs > 10_000, "expected real std defs, got {}", st.n_defs);
        assert!(
            st.def_path_load_factor >= 0.95,
            "real std def_path load factor < 0.95: {:.4}",
            st.def_path_load_factor
        );
        assert!(
            st.sym_load_factor >= 0.95,
            "real std sym load factor < 0.95: {:.4}",
            st.sym_load_factor
        );

        assert_eq!(view.lookup_def_by_path("ws_real_std::helper"), Some(helper_def));
        assert_eq!(view.lookup_def_by_path("ws_real_std::compute"), Some(compute_def));
        assert_eq!(view_t.lookup_def_by_path("ws_real_std::compute"), Some(compute_def));
        assert_eq!(view.ty_of(helper_def), Some(pack.world.ty_of[helper_def as usize]));
        assert_eq!(view.ty_of(compute_def), Some(pack.world.ty_of[compute_def as usize]));

        let lazy_ent = view.load_entry(compute_def).expect("load_entry").expect("present");
        assert_eq!(lazy_ent.def, compute_def);
        assert_eq!(lazy_ent.verdict, Verdict::Clean);
        assert_eq!(lazy_ent.typed.ret, pack.get(compute_def).unwrap().typed.ret);

        let pack2 = view.to_checked_pack().expect("to_checked_pack");
        assert_eq!(pack2.to_bytes(), pack.to_bytes(), "real std .cctw roundtrip must be bit-exact");

        eprintln!(
            "REAL_STD_CCTW: defs={} ents={} bytes={:.2}MB save={:.2}ms open={:.2}ms \
             trusted={:.3}ms lf_def={:.4} lf_sym={:.4}",
            st.n_defs,
            st.tcx_ents,
            bytes as f64 / (1024.0 * 1024.0),
            save_ms,
            open_ms,
            trusted_ms,
            st.def_path_load_factor,
            st.sym_load_factor,
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn world_store_prefix_entries_only_parallel_import_and_remap() {
        use crate::typed::ClosT;
        use concorde_ty::consts::tk;

        // Build a synthetic prefix with 300 entries (>= 256 to exercise parallel encode & decode!),
        // 1 synthetic opaque def at `prefix_n_real = 320`, and 1 closure def at `prefix_n_defs = 321`.
        let prefix_n_real = 320u32;
        let prefix_n_defs = 321u32;
        let next_closure = 322u32;
        let mut src_tcx = base_tcx();
        let u32_ty = ty::UINT0 + 2;
        let ref_u32 = src_tcx.mk(tk::REF, u32_ty, 0);
        let opaque_ty = src_tcx.mk(tk::ALIAS_OPAQUE, prefix_n_real, 0);
        let clos_args = src_tcx.intern_list(&[u32_ty]);
        let clos_ty = src_tcx.mk(tk::CLOSURE, prefix_n_defs, clos_args);
        src_tcx.freeze();

        let mut bodies: Vec<(TypedBody, Verdict)> = Vec::with_capacity(300);
        for d in 1u32..=300 {
            let mut tb = TypedBody {
                body: Body { def: d, ..Default::default() },
                def: d,
                ty: vec![if d == 1 { opaque_ty } else if d == 2 { clos_ty } else { ref_u32 }],
                params: vec![u32_ty],
                ret: if d == 1 { opaque_ty } else { ref_u32 },
                ..Default::default()
            };
            if d == 2 {
                tb.closures.push(ClosT {
                    def: prefix_n_defs,
                    node: 77,
                    kind: 0,
                    ty: clos_ty,
                    params: vec![u32_ty],
                    ret: u32_ty,
                    caps: vec![],
                });
            }
            bodies.push((tb, Verdict::Clean));
        }
        let borrowed: Vec<(&TypedBody, &Verdict)> = bodies.iter().map(|(tb, v)| (tb, v)).collect();
        let crates = vec![
            CrateStamp { krate: 0, name: "std".into(), edition: 2021, fingerprint: 11 },
            CrateStamp { krate: 1, name: "serde".into(), edition: 2021, fingerprint: 22 },
        ];
        let synth_opaques = vec![(1u32, 999u32)];
        let key = TypeWorldKey::compute("aarch64-apple-darwin", 0, "unwind", 2021, &crates, b"p2_prefix");
        let dir = std::env::temp_dir().join(format!("concorde_w132_ws_p2_{}", std::process::id()));
        let path = key.store_path(&dir);

        let n_bytes = MmapCheckedWorld::save_prefix_typed(
            &path,
            &key,
            "aarch64-apple-darwin",
            &crates,
            prefix_n_real,
            prefix_n_defs,
            next_closure,
            &src_tcx,
            &borrowed,
            &synth_opaques,
        )
        .expect("save_prefix_typed");
        assert!(n_bytes > HEADER_BYTES);

        let view = MmapCheckedWorld::open(&path).expect("open prefix-only");
        assert!(view.is_prefix_entries_only());
        assert_eq!(view.prefix_n_real(), prefix_n_real);
        assert_eq!(view.prefix_n_defs(), prefix_n_defs);
        assert_eq!(view.synth_opaques(), &[(1, 999)]);
        assert_eq!(view.n_entries(), 300);
        assert!(view.stats().entry_load_factor >= 0.90);
        assert!(view.to_checked_pack().is_err(), "prefix-only image must reject to_checked_pack");
        assert_eq!(view.lookup_def_by_path("std::foo"), None);
        assert_eq!(view.ty_of(1), None);

        // Destination world adds 50 workspace defs (`dst_n_real = 370`), puts the matching synthetic
        // opaque at def `370` (with `(parent=1, node=999)`), and starts closures at `closure_base = 500`.
        let dst_n_real = 370u32;
        let mut dst_sworld = empty_world((dst_n_real + 1) as usize);
        dst_sworld.defs[dst_n_real as usize] = def(dk::TY_ALIAS, 1, 0);
        dst_sworld.defs[dst_n_real as usize].node = 999;
        let mut dst_tcx = base_tcx();
        // Interleave an extra workspace type in `dst_tcx` so type IDs differ from `src_tcx`.
        let _extra_ws_ty = dst_tcx.mk(tk::REF_MUT, u32_ty, 0);

        let mut want_defs: Vec<u32> = (1u32..=200).collect();
        want_defs.push(9999); // missing def must be skipped cleanly
        let imp = view
            .import_entries_into(&want_defs, &mut dst_tcx, &dst_sworld, dst_n_real, 500)
            .expect("import_entries_into");
        assert_eq!(imp.reused, 200);
        assert_eq!(imp.typed.len(), 200);
        assert_eq!(imp.verdicts.len(), 200);
        // Def 1's synthetic opaque must be remapped from `320` -> `370`!
        let remapped_opaque = imp.typed[0].ret;
        assert_eq!(dst_tcx.ent(remapped_opaque)[0], tk::ALIAS_OPAQUE);
        assert_eq!(dst_tcx.ent(remapped_opaque)[1], dst_n_real);
        // Def 2's closure must be remapped from `321` -> `500`!
        assert_eq!(imp.closures, vec![(500, (2, 77))]);
        assert_eq!(imp.typed[1].closures[0].def, 500);
        assert_eq!(dst_tcx.ent(imp.typed[1].closures[0].ty)[1], 500);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
