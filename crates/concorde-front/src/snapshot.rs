//! Binary front-end prefix snapshots (`FrontSnapshot`, `.cpack` front layer).
//!
//! Captures an already-loaded, adapted, and expanded prefix of crates (`std` 21 crates, or `std` + any prefix of
//! library crates) into a flat, zero-dependency binary format (`CCPK\x00\x01`) that loads in milliseconds with
//! parallel bulk column copies, and extends ONLY the new/dirty downstream crates on top via
//! [`run_from_snapshot`] / [`run_from_snapshot_with`].

use crate::adapt::{self, CrateMap};
use crate::errors::{load_syntax_errors, missing_modules, syntax_errors, unknown_names};
use crate::inc_diff::content_hash;
use crate::run::{
    Front, FrontMetalCaps, Growth, Options, Recycling, Timings, configure, finish_tail, front_metal_bytes,
    front_metal_caps, host_decls, lazy_std_crates, load, ms, test_harness,
};
use crate::splice;
use crate::upload;
use crate::world::{Tail, world_of};
use concorde_cpu::{FxMap, FxSet, trace};
use concorde_expand::arena::{Arena, NONE, k};
use concorde_expand::builtins::asm::{AsmIn, AsmOut, AsmRegClass, InlineAsm};
use concorde_expand::builtins::format::{Count, FmtTrait, FormatArgs, Piece, Placeholder};
use concorde_expand::cfg::CfgSet;
use concorde_expand::driver::{
    CrateInfo, DeferKind, Deferred, Diag, Exp, ExpandOptions, Expander, ExpanderSnapshotParts, FileMeta, MacroInfo,
    ModResolver, Names, SavedUses, SyntaxError,
};
use concorde_expand::hygiene::{CtxData, ExpnData, Hygiene};
use concorde_expand::program::Program;
use concorde_expand::syntax_glue::Syn;
use concorde_expand::tok::{PrefixCol, Source, Symbols, Toks};
use concorde_gpu::MetalContext;
use concorde_load::output::{
    BranchRow, CrateRow, DataFile, Diag as LoadDiag, FileKind, FileRow, LoadedMeta, ModuleRow,
};
use concorde_load::{LibCrate, LoadOptions, Loaded, Loader, StdTier, TargetSpec};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Binary magic for front-end prefix snapshots (`CCPK\x00\x01`).
pub const SNAPSHOT_MAGIC: [u8; 6] = *b"CCPK\x00\x01";
/// Current binary schema version (v8: `CCZ1` parallel block LZ4 + column pre-filter compaction, derivable `sym_slots`
/// omitted and rebuilt via `prepare_over_slices_par`).
pub const SNAPSHOT_SCHEMA_VERSION: u32 = 8;

const FLAG_BODIES: u32 = 1 << 0;
const FLAG_LAZY_STD_BODIES: u32 = 1 << 1;
const FLAG_TEST: u32 = 1 << 2;
const FLAG_PROC_MACRO: u32 = 1 << 3;
const FLAG_LAZY: u32 = 1 << 4;
const FLAG_HAS_STD: u32 = 1 << 5;
const FLAG_TIER_SHIFT: u32 = 6;
const FLAG_TIER_MASK: u32 = 0b11 << FLAG_TIER_SHIFT;

const N_BULK_SECTIONS: usize = 31;

/// Per-crate fingerprint stored in [`SnapshotHeader::crates`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CrateFingerprint {
    pub name: String,
    pub disambiguator: u64,
    pub edition: u16,
    pub cfgs: Vec<String>,
    pub source_files_content_hash: u64,
    /// Every source file belonging to this crate (sorted by path) with its 64-bit content hash.
    pub files: Vec<(PathBuf, u64)>,
}

/// Metadata header of a [`FrontSnapshot`], readable without unpacking the bulk column payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SnapshotHeader {
    pub schema_version: u32,
    pub target: TargetSpec,
    pub library: PathBuf,
    pub has_std: bool,
    pub std_tier: StdTier,
    pub bodies: bool,
    pub lazy_std_bodies: bool,
    pub test: bool,
    pub proc_macro: bool,
    pub lazy: bool,
    /// Number of library crates (`Options::libs[0..prefix_lib_count]`) captured in this prefix.
    pub prefix_lib_count: u32,
    /// Item expansion rounds run while capturing the prefix.
    pub rounds: u32,
    /// Expander arena length at the end of prefix capture (used for `done_before` body skipping).
    pub prefix_arena_len: u32,
    /// Number of expander crates in the prefix.
    pub prefix_ex_crates: u32,
    /// Fingerprints of all loaded crates in the prefix (std crates followed by the `prefix_lib_count` prefix libs).
    pub crates: Vec<CrateFingerprint>,
}

/// Backing memory for a [`FrontSnapshot`]: zero-copy read-only `mmap` when loaded from disk, or owned `Arc<Vec<u8>>`
/// when captured/decoded in memory (avoids copying the 150 MiB payload buffer on `Arc::from(Vec<u8>)`).
#[derive(Clone)]
enum Backing {
    Owned(std::sync::Arc<Vec<u8>>),
    Mmap(std::sync::Arc<concorde_load::MappedFile>),
}

impl Backing {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            Backing::Owned(a) => a.as_slice(),
            Backing::Mmap(m) => m.as_slice(),
        }
    }
}

/// Serialized front-end prefix snapshot (`std`, or `std` + precompiled library crates).
///
/// Keeps the decoded [`SnapshotHeader`] for instant [`verify_prefix`](FrontSnapshot::verify_prefix) checks and holds
/// the flat bulk payload in a zero-copy `mmap` or `Arc<[u8]>` ready for parallel unpacking in [`run_from_snapshot`] /
/// [`run_from_snapshot_with`].
#[derive(Clone)]
pub struct FrontSnapshot {
    pub header: SnapshotHeader,
    backing: Backing,
    payload_range: std::ops::Range<usize>,
    checksum: u64,
}

impl FrontSnapshot {
    /// Flat binary payload slice (excluding header and checksum).
    #[inline]
    fn payload(&self) -> &[u8] {
        &self.backing.as_slice()[self.payload_range.clone()]
    }

    /// Byte length of the flat binary payload (excluding header and checksum).
    pub fn payload_len(&self) -> usize {
        self.payload_range.len()
    }

    /// 64-bit integrity checksum of this snapshot.
    pub fn checksum(&self) -> u64 {
        self.checksum
    }

    /// Captures a prefix snapshot by loading, adapting, and expanding the crates named by `opts` (`std` +
    /// `opts.libs`, with `opts.user == None`). Works in both Metal GPU and CPU-only environments.
    pub fn capture_prefix(opts: &Options) -> Result<FrontSnapshot, String> {
        if opts.user.is_some() {
            return Err("FrontSnapshot::capture_prefix expects opts.user == None (prefix crates only)".into());
        }
        let _span = trace::span("front: capture_prefix");
        // Promote pools to P-core `after_boot()` QoS before `load()`/`Syn::shared()`/`encode_payload()`: when the
        // first Cargo `build.rs` captures the shared `std` snapshot under `CONCORDE_DEFER_GPU_LOCK=1` +
        // `lazy_std_bodies`, `MetalContext::empty()` is never called, so otherwise the entire capture runs on
        // throttled E-cores (`Qos::Utility` + `Duration::ZERO` spin budget) while sibling `build.rs` processes sleep.
        concorde_cpu::note_boot_done();
        concorde_cpu::shared_pool().set_qos_others(concorde_cpu::after_boot());
        let threads = opts.threads;
        let syn_thread = std::thread::spawn(move || if threads == 0 { Syn::shared() } else { Syn::new(threads) });
        let defer_gpu_lock = std::env::var_os("CONCORDE_DEFER_GPU_LOCK").is_some_and(|v| v == "1");
        if concorde_cpu::Capabilities::global().has_gpu() && !defer_gpu_lock {
            concorde_load::prewarm_gpu_lexer();
        }
        let mut ld = load(opts)?;
        load_syntax_errors(&ld)?;

        let map = CrateMap::new(&ld);
        let tok_cap = ld.n_tokens * 2 + (1 << 16);
        let node_cap = ld.n_nodes * 3 + (1 << 16);
        let mut ex = adapt::expander_with_cap(&ld, &map, tok_cap, node_cap);
        adapt::link_empty_roots(&mut ld, &map, &ex);
        crate::run::release_loaded_bulk(&mut ld, &opts.library, &mut ex, crate::run::tight_rss_budget())?;
        configure(opts, &map, &mut ex, false);
        ex.start();

        let mut syn = syn_thread.join().map_err(|_| "parser thread panicked")??;
        if concorde_cpu::boot_done() {
            let q = concorde_cpu::after_boot();
            concorde_cpu::shared_pool().set_qos_others(q);
            syn.set_qos(q);
        }
        let recycling = Recycling::start();
        let rounds = ex.run(&mut syn, opts.max_rounds)?;
        ex.expand_header_types(&mut syn, opts.max_rounds)?;
        syntax_errors(&ex)?;

        let mut used_gpu = false;
        if opts.bodies {
            let lazy = lazy_std_crates(opts, &ld, &map, ex.crates.len());
            // Use Metal GPU body parser when full bodies are requested OR non-std library crates are present.
            let gpu_pair = if (!opts.lazy_std_bodies || !opts.libs.is_empty())
                && concorde_cpu::Capabilities::global().has_gpu()
                && !std::env::var("CONCORDE_BODY_PARSE").is_ok_and(|v| v == "cpu")
            {
                MetalContext::empty()
                    .and_then(|mut ctx| {
                        concorde_syntax::register(&mut ctx)?;
                        let p = concorde_syntax::parse::Parser::new(&ctx)?;
                        Ok((ctx, p))
                    })
                    .ok()
            } else {
                None
            };
            used_gpu = gpu_pair.is_some();
            let gpu = gpu_pair.as_ref().map(|(c, p)| (c, p));
            crate::bodies::expand_all_with_hook(&mut ex, &mut syn, gpu, None, None, 0, &[], None, &lazy, &mut || Ok(()))?;
            syntax_errors(&ex)?;
        }
        missing_modules(&ld, &ex, None)?;
        unknown_names(&ex, opts.bodies, None)?;
        // Drain background body-parse drop threads (`early`/`deferred`/`late_gpu` Metal & `PageBuf` buffers) before
        // tearing down `PageBuf` recycling, and release `concorde-gpu.lock` before snapshot serialization.
        ex.join_bg_drops();
        drop(recycling);
        if used_gpu {
            concorde_gpu::release_lock_when_idle();
        }
        if concorde_cpu::boot_done() {
            concorde_cpu::shared_pool().set_qos_others(concorde_cpu::after_boot());
        }

        Ok(Self::from_parts(&ld, &map, &ex, opts, opts.libs.len(), rounds))
    }

    /// Captures a prefix snapshot (`std` + `opts.libs`, `opts.user == None`) incrementally on top of an already-cached
    /// base snapshot `base` (e.g. `std.ccw` with `prefix_lib_count == 0`, or a smaller immutable prefix `K < P`).
    ///
    /// Reuses all already-expanded crates in `base` and loads/expands only `opts.libs[K..]`, then packages the full
    /// combined prefix (including pre-spliced columns) as a single [`FrontSnapshot`].
    pub fn capture_prefix_on_base(base: &FrontSnapshot, opts: &Options) -> Result<FrontSnapshot, String> {
        if opts.user.is_some() {
            return Err("FrontSnapshot::capture_prefix_on_base expects opts.user == None".into());
        }
        let base_p = base.header.prefix_lib_count as usize;
        if opts.libs.len() < base_p || !base.verify_prefix_header(opts) {
            return Self::capture_prefix(opts);
        }
        let bodies_ok = (!opts.bodies || base.header.bodies) && (!base.header.lazy_std_bodies || opts.lazy_std_bodies);
        if opts.libs.len() == base_p && bodies_ok {
            return Ok(base.clone());
        }
        let _span = trace::span("front: capture_prefix_on_base");
        concorde_cpu::note_boot_done();
        concorde_cpu::shared_pool().set_qos_others(concorde_cpu::after_boot());
        let extra = &opts.libs[base_p..];
        let (ld, map, ex, rounds) = base.extend_and_expand_inner(extra, opts, true)?;
        Ok(Self::from_parts(&ld, &map, &ex, opts, opts.libs.len(), rounds))
    }

    /// Captures a prefix snapshot directly from an already-computed [`Front`] (zero re-load / re-expand).
    pub fn capture_from_front(front: &Front, opts: &Options, prefix_lib_count: usize) -> FrontSnapshot {
        Self::from_parts(&front.ld, &front.map, &front.ex, opts, prefix_lib_count, front.rounds)
    }

    fn from_parts(
        ld: &Loaded,
        map: &CrateMap,
        ex: &Expander,
        opts: &Options,
        prefix_lib_count: usize,
        rounds: usize,
    ) -> FrontSnapshot {
        let spliced = if opts.user.is_none() { splice::capture_prefix_splice(ex, ld, map).ok() } else { None };
        let spliced_meta = spliced.as_ref().map(|s| &s.meta);
        // Overlap serial `encode_meta_section` with `build_crate_fingerprints` so metadata serialization finishes
        // completely inside fingerprint hashing & per-crate sorting.
        let (crates, meta_bytes) = std::thread::scope(|s| {
            let h_meta = s.spawn(|| {
                let mut meta_w = BinWriter::with_capacity(512 << 10);
                encode_meta_section(&mut meta_w, ld, map, ex, spliced_meta);
                meta_w.buf
            });
            let crates = build_crate_fingerprints(ld, map, ex);
            let meta_bytes = h_meta.join().expect("snapshot meta encode thread panicked");
            (crates, meta_bytes)
        });
        let header = SnapshotHeader {
            schema_version: SNAPSHOT_SCHEMA_VERSION,
            target: ld.target(),
            library: opts.library.clone(),
            has_std: true,
            std_tier: opts.std_tier,
            bodies: opts.bodies,
            lazy_std_bodies: opts.lazy_std_bodies,
            test: opts.test,
            proc_macro: opts.proc_macro,
            lazy: opts.lazy,
            prefix_lib_count: prefix_lib_count as u32,
            rounds: rounds as u32,
            prefix_arena_len: ex.arena.len() as u32,
            prefix_ex_crates: ex.crates.len() as u32,
            crates,
        };
        let payload = encode_payload_with_meta(ex, spliced.as_ref(), &meta_bytes);
        let mut hbuf = BinWriter::with_capacity(4096);
        encode_header(&mut hbuf, &header);
        let checksum = compute_snapshot_checksum(&hbuf.buf, &payload);
        let plen = payload.len();
        FrontSnapshot {
            header,
            backing: Backing::Owned(std::sync::Arc::new(payload)),
            payload_range: 0..plen,
            checksum,
        }
    }

    /// Zero-copy parts of the encoded snapshot (`(encoded_header, payload_slice, checksum)`),
    /// allowing streaming writers like [`crate::world_store::WorldStore`] to embed the snapshot
    /// without duplicating the bulk payload buffer in RAM.
    pub(crate) fn encoded_parts(&self) -> (Vec<u8>, &[u8], u64) {
        let mut w = BinWriter::with_capacity(4096);
        encode_header(&mut w, &self.header);
        (w.buf, self.payload(), self.checksum)
    }

    /// Encodes the entire snapshot (`CCPK\x00\x01` + header + flat payload + 64-bit checksum) into a single byte
    /// vector.
    pub fn to_bytes(&self) -> Vec<u8> {
        let (hdr, payload, checksum) = self.encoded_parts();
        let mut out = Vec::with_capacity(6 + 8 + hdr.len() + 8 + payload.len() + 8);
        out.extend_from_slice(&SNAPSHOT_MAGIC);
        out.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        out.extend_from_slice(&hdr);
        out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        out.extend_from_slice(payload);
        out.extend_from_slice(&checksum.to_le_bytes());
        out
    }

    /// Decodes a [`FrontSnapshot`] from bytes produced by [`FrontSnapshot::to_bytes`] / [`FrontSnapshot::save`],
    /// validating magic, schema version, and full parallel 64-bit checksum.
    pub fn from_bytes(bytes: &[u8]) -> Result<FrontSnapshot, String> {
        Self::from_backing(Backing::Owned(std::sync::Arc::new(bytes.to_vec())), true)
    }

    /// Decodes a [`FrontSnapshot`] from trusted bytes (e.g. a `.cpack` section whose container checksum/stamp was
    /// already verified), validating magic, bounds, and header without re-hashing the bulk payload.
    pub fn from_bytes_trusted(bytes: &[u8]) -> Result<FrontSnapshot, String> {
        Self::from_backing(Backing::Owned(std::sync::Arc::new(bytes.to_vec())), false)
    }

    /// Zero-copy decode from a trusted owned `Vec<u8>` (skips bulk payload re-hashing).
    pub fn from_owned_bytes_trusted(bytes: Vec<u8>) -> Result<FrontSnapshot, String> {
        Self::from_backing(Backing::Owned(std::sync::Arc::new(bytes)), false)
    }

    /// Builds a minimal valid [`FrontSnapshot`] in memory for unit tests (zero disk/GPU I/O).
    #[cfg(test)]
    pub(crate) fn synthetic_for_test(tier: StdTier) -> FrontSnapshot {
        let header = SnapshotHeader {
            schema_version: SNAPSHOT_SCHEMA_VERSION,
            target: TargetSpec::HOST,
            library: PathBuf::from("/tmp/lib"),
            has_std: true,
            std_tier: tier,
            bodies: false,
            lazy_std_bodies: true,
            test: false,
            proc_macro: false,
            lazy: false,
            prefix_lib_count: 0,
            rounds: 2,
            prefix_arena_len: 128,
            prefix_ex_crates: 1,
            crates: vec![CrateFingerprint {
                name: "core".into(),
                disambiguator: 0x1234_5678,
                edition: 2024,
                cfgs: vec!["unix".into()],
                source_files_content_hash: 0xABCD_EF01,
                files: vec![(PathBuf::from("core/src/lib.rs"), 0x55AA_1234)],
            }],
        };
        let payload = b"synthetic-front-snapshot-payload-bytes".to_vec();
        let mut hbuf = BinWriter::with_capacity(256);
        encode_header(&mut hbuf, &header);
        let checksum = compute_snapshot_checksum(&hbuf.buf, &payload);
        let plen = payload.len();
        FrontSnapshot {
            header,
            backing: Backing::Owned(std::sync::Arc::new(payload)),
            payload_range: 0..plen,
            checksum,
        }
    }

    /// Zero-copy decode from a sub-range of an already memory-mapped container (`.ccw` World Store image).
    pub(crate) fn from_mmap_slice(
        mapped: std::sync::Arc<concorde_load::MappedFile>,
        range: std::ops::Range<usize>,
        verify_checksum: bool,
    ) -> Result<FrontSnapshot, String> {
        Self::from_backing_slice(Backing::Mmap(mapped), range, verify_checksum)
    }

    fn from_backing(backing: Backing, verify_checksum: bool) -> Result<FrontSnapshot, String> {
        let len = backing.as_slice().len();
        Self::from_backing_slice(backing, 0..len, verify_checksum)
    }

    fn from_backing_slice(
        backing: Backing,
        slice_range: std::ops::Range<usize>,
        verify_checksum: bool,
    ) -> Result<FrontSnapshot, String> {
        let full = backing.as_slice();
        if slice_range.start > slice_range.end || slice_range.end > full.len() {
            return Err("FrontSnapshot slice range out of bounds".into());
        }
        let bytes = &full[slice_range.clone()];
        if bytes.len() < 6 + 8 + 8 + 8 || bytes[..6] != SNAPSHOT_MAGIC {
            return Err("invalid FrontSnapshot magic (expected CCPK\\x00\\x01)".into());
        }
        let hdr_len = u64::from_le_bytes(bytes[6..14].try_into().unwrap()) as usize;
        let hdr_end = 14usize.checked_add(hdr_len).ok_or("FrontSnapshot header length overflow")?;
        if hdr_end + 16 > bytes.len() {
            return Err("truncated FrontSnapshot header".into());
        }
        let hdr_slice = &bytes[14..hdr_end];
        let payload_len = u64::from_le_bytes(bytes[hdr_end..hdr_end + 8].try_into().unwrap()) as usize;
        let payload_start = hdr_end + 8;
        let payload_end = payload_start.checked_add(payload_len).ok_or("FrontSnapshot payload length overflow")?;
        if payload_end + 8 != bytes.len() {
            return Err("truncated or trailing bytes in FrontSnapshot payload".into());
        }
        let payload_slice = &bytes[payload_start..payload_end];
        let stored_csum = u64::from_le_bytes(bytes[payload_end..payload_end + 8].try_into().unwrap());
        if verify_checksum {
            let actual_csum = compute_snapshot_checksum(hdr_slice, payload_slice);
            if stored_csum != actual_csum {
                return Err(format!(
                    "FrontSnapshot checksum mismatch (expected {stored_csum:#018x}, got {actual_csum:#018x})"
                ));
            }
        }
        let mut r = BinReader::new(hdr_slice);
        let header = decode_header(&mut r)?;
        if header.schema_version != SNAPSHOT_SCHEMA_VERSION {
            return Err(format!(
                "unsupported FrontSnapshot schema version {} (expected {})",
                header.schema_version, SNAPSHOT_SCHEMA_VERSION
            ));
        }
        let abs_payload = (slice_range.start + payload_start)..(slice_range.start + payload_end);
        Ok(FrontSnapshot { header, backing, payload_range: abs_payload, checksum: stored_csum })
    }

    /// Saves this snapshot atomically (`<path>.tmp.<pid>` + `rename`) to `path` without copying the payload buffer.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), String> {
        use std::io::Write;
        let path = path.as_ref();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| format!("create_dir_all {}: {e}", parent.display()))?;
        }
        let mut tmp_os = path.as_os_str().to_os_string();
        tmp_os.push(format!(".tmp.{}", std::process::id()));
        let tmp = PathBuf::from(tmp_os);
        let mut hbuf = BinWriter::with_capacity(4096);
        encode_header(&mut hbuf, &self.header);
        let payload = self.payload();
        {
            let mut f = std::fs::File::create(&tmp).map_err(|e| format!("create {}: {e}", tmp.display()))?;
            f.write_all(&SNAPSHOT_MAGIC).map_err(|e| format!("write {}: {e}", tmp.display()))?;
            f.write_all(&(hbuf.buf.len() as u64).to_le_bytes()).map_err(|e| format!("write {}: {e}", tmp.display()))?;
            f.write_all(&hbuf.buf).map_err(|e| format!("write {}: {e}", tmp.display()))?;
            f.write_all(&(payload.len() as u64).to_le_bytes()).map_err(|e| format!("write {}: {e}", tmp.display()))?;
            f.write_all(payload).map_err(|e| format!("write {}: {e}", tmp.display()))?;
            f.write_all(&self.checksum.to_le_bytes()).map_err(|e| format!("write {}: {e}", tmp.display()))?;
        }
        std::fs::rename(&tmp, path).map_err(|e| format!("rename {} -> {}: {e}", tmp.display(), path.display()))
    }

    /// Memory-maps `path` read-only (`PROT_READ | MAP_PRIVATE`, zero kernel copy) and validates magic, schema, and
    /// full parallel 64-bit checksum (`< 10 ms` on full 21-crate `std` snapshots!).
    pub fn load(path: impl AsRef<Path>) -> Result<FrontSnapshot, String> {
        let mapped = concorde_load::MappedFile::open(path.as_ref())?;
        Self::from_backing(Backing::Mmap(std::sync::Arc::new(mapped)), true)
    }

    /// Memory-maps a trusted local snapshot file (`< 0.2 ms`!), validating magic, bounds, and header without
    /// re-hashing the bulk payload (for callers that already verified file size/mtime or container integrity).
    pub fn load_trusted(path: impl AsRef<Path>) -> Result<FrontSnapshot, String> {
        let mapped = concorde_load::MappedFile::open(path.as_ref())?;
        Self::from_backing(Backing::Mmap(std::sync::Arc::new(mapped)), false)
    }

    /// Instant (`< 0.05 ms`) header-only compatibility check (target, flags, library path, and prefix lib metadata &
    /// cfgs) without reading source files from disk.
    pub fn verify_prefix_header(&self, opts: &Options) -> bool {
        let h = &self.header;
        if h.schema_version != SNAPSHOT_SCHEMA_VERSION
            || h.target != opts.target
            || h.std_tier != opts.std_tier
            || h.test != opts.test
            || h.proc_macro != opts.proc_macro
            || h.lazy != opts.lazy
        {
            return false;
        }
        if h.has_std && h.library != opts.library {
            let canon_a = std::fs::canonicalize(&h.library).ok();
            let canon_b = std::fs::canonicalize(&opts.library).ok();
            if canon_a.is_none() || canon_a != canon_b {
                return false;
            }
        }
        let p = h.prefix_lib_count as usize;
        if p > 0 && !opts.libs.is_empty() {
            if opts.libs.len() < p || h.crates.len() < p {
                return false;
            }
            let lib_fps = &h.crates[h.crates.len() - p..];
            for (fp, lib) in lib_fps.iter().zip(&opts.libs[..p]) {
                if fp.name != lib.krate.name || fp.edition != lib.krate.edition {
                    return false;
                }
                let cfg = concorde_load::cfgset::CfgSet::for_user_crate_target(
                    opts.target,
                    lib.krate.debug,
                    &lib.krate.features,
                    &lib.krate.cfgs,
                );
                let mut want_cfgs = cfg.to_strings();
                want_cfgs.sort_unstable();
                if fp.cfgs != want_cfgs {
                    return false;
                }
            }
        }
        true
    }

    /// Verifies that every source file recorded in this snapshot still exists on disk with the exact recorded
    /// content hash (parallelized across `shared_pool()` when there are `>= 8` files).
    pub fn verify_prefix_files(&self) -> bool {
        let all_files: Vec<&(PathBuf, u64)> = self.header.crates.iter().flat_map(|c| c.files.iter()).collect();
        if all_files.is_empty() {
            return true;
        }
        if all_files.len() < 8 {
            return all_files.iter().all(|(p, want)| std::fs::read(p).is_ok_and(|b| content_hash(&b) == *want));
        }
        let ok = std::sync::atomic::AtomicBool::new(true);
        concorde_cpu::shared_pool().for_each_claimed(all_files.len(), 4, |i| {
            if !ok.load(std::sync::atomic::Ordering::Relaxed) {
                return;
            }
            let (p, want) = all_files[i];
            if !std::fs::read(p).is_ok_and(|b| content_hash(&b) == *want) {
                ok.store(false, std::sync::atomic::Ordering::Relaxed);
            }
        });
        ok.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Verifies that this prefix snapshot is 100% valid and up to date for `opts` (matching target triple,
    /// `test`/`proc_macro`/`lazy` flags, library sysroot, prefix library metadata & cfgs, and on-disk content hashes
    /// of every prefix source file).
    pub fn verify_prefix(&self, opts: &Options) -> bool {
        self.verify_prefix_header(opts) && self.verify_prefix_files()
    }

    /// Unpacks the flat payload into `(Loaded, CrateMap, Expander)` in parallel without running downstream crates.
    pub fn unpack(&self) -> Result<(Loaded, CrateMap, Expander), String> {
        let (ld, map, mut ex, _) = decode_payload(
            &self.backing,
            self.payload_range.clone(),
            self.header.target,
            &self.header.library,
            ExtraHeadroom::None,
            false,
        )?;
        ex.mod_resolver = Some(ModResolver::new(adapt::mod_resolver(&ld)));
        Ok((ld, map, ex))
    }

    fn validate_for_user(&self, extra_libs: &[LibCrate], user_opts: &Options) -> Result<(bool, ExtraHeadroom), String> {
        if self.header.target != user_opts.target {
            return Err(format!(
                "FrontSnapshot target mismatch: snapshot is {}, requested {}",
                self.header.target.triple, user_opts.target.triple
            ));
        }
        if self.header.std_tier < user_opts.std_tier {
            return Err(format!(
                "FrontSnapshot std_tier mismatch: snapshot is {:?}, requested {:?}",
                self.header.std_tier, user_opts.std_tier
            ));
        }
        let has_extra = !extra_libs.is_empty() || user_opts.user.is_some();
        let headroom = if !extra_libs.is_empty() {
            ExtraHeadroom::Large
        } else if user_opts.user.is_some() {
            ExtraHeadroom::Small
        } else {
            ExtraHeadroom::None
        };
        Ok((has_extra, headroom))
    }

    /// Unpacks this snapshot, merges `extra_libs` + `user_opts.user`, and runs CPU item + body expansion on ONLY the
    /// newly added crates (everything up to splice/resolve/collect). Works in both GPU and CPU-only environments.
    pub fn extend_and_expand(
        &self,
        extra_libs: &[LibCrate],
        user_opts: &Options,
    ) -> Result<(Loaded, CrateMap, Expander, usize), String> {
        self.extend_and_expand_inner(extra_libs, user_opts, false)
    }

    fn extend_and_expand_inner(
        &self,
        extra_libs: &[LibCrate],
        user_opts: &Options,
        allow_gpu_bodies: bool,
    ) -> Result<(Loaded, CrateMap, Expander, usize), String> {
        let (has_extra, headroom) = self.validate_for_user(extra_libs, user_opts)?;
        let threads = user_opts.threads;
        let (unpacked, extra_ld, syn_res) = std::thread::scope(|s| {
            let h_syn = s.spawn(|| if threads == 0 { Syn::shared() } else { Syn::new(threads) });
            let h_extra = s.spawn(|| {
                if has_extra {
                    load_extra_crates(extra_libs, user_opts).map(Some)
                } else {
                    Ok(None)
                }
            });
            let unpacked = decode_payload(
                &self.backing,
                self.payload_range.clone(),
                self.header.target,
                &self.header.library,
                headroom,
                false,
            );
            let extra_ld = h_extra.join().map_err(|_| "extra loader thread panicked".to_string())?;
            let syn_res = h_syn.join().map_err(|_| "parser thread panicked".to_string())?;
            Ok::<_, String>((unpacked, extra_ld, syn_res))
        })?;
        let (mut ld, mut map, mut ex, _) = unpacked?;
        let extra_ld = extra_ld?;
        let mut syn = syn_res?;
        if concorde_cpu::boot_done() {
            syn.set_qos(concorde_cpu::after_boot());
        }
        let prefix_ex_crates = ex.crates.len();
        let prefix_arena_len = self.header.prefix_arena_len as usize;

        let (extra_nodes, extra_toks) = if let Some(ld_extra) = extra_ld {
            load_syntax_errors(&ld_extra)?;
            let dims = (ld_extra.n_nodes, ld_extra.n_tokens);
            merge_extra_into_prefix(&mut ld, &mut map, &mut ex, &ld_extra, extra_libs, user_opts)?;
            dims
        } else {
            ex.mod_resolver = Some(ModResolver::new(adapt::mod_resolver(&ld)));
            (0, 0)
        };
        configure_extended(self, extra_libs, user_opts, &map, &mut ex);
        ex.set_attr_scan_floor(prefix_arena_len);

        let prefix_bodies_ready =
            self.header.bodies && (!self.header.lazy_std_bodies || user_opts.lazy_std_bodies);
        let recycling = (!prefix_bodies_ready || extra_toks >= 65_536).then(Recycling::start);
        let lazy = if user_opts.bodies { lazy_std_crates(user_opts, &ld, &map, ex.crates.len()) } else { Vec::new() };
        let prefix_done_vec: Vec<bool> = (0..ex.crates.len()).map(|c| c < prefix_ex_crates).collect();
        let done_before = prefix_bodies_ready.then_some((prefix_arena_len, prefix_done_vec.as_slice()));
        let start_from = if prefix_bodies_ready { prefix_arena_len } else { 0 };
        let want_gpu_parser = allow_gpu_bodies
            && user_opts.bodies
            && concorde_cpu::Capabilities::global().has_gpu()
            && !std::env::var("CONCORDE_BODY_PARSE").is_ok_and(|v| v == "cpu")
            && (extra_toks >= crate::bodies::GPU_MIN_TOKENS || (!user_opts.lazy_std_bodies && !prefix_bodies_ready));
        let gpu_pair = if want_gpu_parser {
            if ex.crates.len() > prefix_ex_crates {
                std::thread::scope(|s| {
                    let h = s.spawn(|| ex.start_crates(prefix_ex_crates..ex.crates.len()));
                    let gp = MetalContext::empty()
                        .and_then(|mut ctx| {
                            concorde_syntax::register(&mut ctx)?;
                            let p = concorde_syntax::parse::Parser::new(&ctx)?;
                            Ok((ctx, p))
                        })
                        .ok();
                    h.join().expect("expander start_crates thread panicked");
                    gp
                })
            } else {
                MetalContext::empty()
                    .and_then(|mut ctx| {
                        concorde_syntax::register(&mut ctx)?;
                        let p = concorde_syntax::parse::Parser::new(&ctx)?;
                        Ok((ctx, p))
                    })
                    .ok()
            }
        } else {
            if ex.crates.len() > prefix_ex_crates {
                ex.start_crates(prefix_ex_crates..ex.crates.len());
            }
            None
        };
        let mut early = match &gpu_pair {
            Some((ctx, p)) => crate::early::Early::start_filtered_from(&ex, (ctx, p), start_from, &lazy, done_before)?,
            None => None,
        };
        let mut rounds = self.header.rounds as usize;
        if ex.crates.len() > prefix_ex_crates {
            let first = user_opts.max_rounds > 0 && ex.round(&mut syn)?.is_some();
            if let Some(e) = early.as_mut() {
                e.start_cpu(&syn);
            }
            if first {
                rounds += 1 + ex.run(&mut syn, user_opts.max_rounds.saturating_sub(1))?;
            }
            ex.expand_header_types(&mut syn, user_opts.max_rounds)?;
        }
        let harness_crate = match user_opts.harness {
            Some(abort) => Some(test_harness(&ld, &map, &mut ex, &mut syn, abort)?),
            None => None,
        };
        syntax_errors(&ex)?;
        if user_opts.bodies {
            let gpu = gpu_pair.as_ref().map(|(c, p)| (c, p));
            let room = (extra_toks >= 32_768).then_some((extra_toks / 2, extra_nodes * 2));
            crate::bodies::expand_all_with_hook(
                &mut ex,
                &mut syn,
                gpu,
                early,
                room,
                start_from,
                &[],
                done_before,
                &lazy,
                &mut || Ok(()),
            )?;
            syntax_errors(&ex)?;
        } else {
            drop(early);
        }
        let used_gpu = gpu_pair.is_some();
        drop(gpu_pair);
        drop(prefix_done_vec);
        missing_modules(&ld, &ex, None)?;
        unknown_names(&ex, user_opts.bodies, None)?;
        if let Some(krate) = harness_crate {
            ex.clean_entry_points(krate);
        }
        // Drain background body-parse drop threads (`early`/`deferred`/`late_gpu` Metal & `PageBuf` buffers) before
        // tearing down `PageBuf` recycling, and release `concorde-gpu.lock` before snapshot serialization / disk I/O.
        ex.join_bg_drops();
        drop(recycling);
        if used_gpu {
            concorde_gpu::release_lock_when_idle();
        }
        Ok((ld, map, ex, rounds))
    }
}

/// Runs the front end starting from a precompiled [`FrontSnapshot`], loading and expanding ONLY `extra_libs` and
/// `user_opts.user` on top of the snapshot prefix.
pub fn run_from_snapshot(
    snapshot: &FrontSnapshot,
    extra_libs: &[LibCrate],
    user_opts: &Options,
    t0: Instant,
) -> Result<Front, String> {
    run_from_snapshot_with(snapshot, extra_libs, user_opts, t0, |_| ()).map(|(f, ())| f)
}

/// Like [`run_from_snapshot`], running `side` over the final expander concurrently with GPU resolve & collect (just
/// like [`crate::run_with`]).
pub fn run_from_snapshot_with<R: Send>(
    snapshot: &FrontSnapshot,
    extra_libs: &[LibCrate],
    user_opts: &Options,
    t0: Instant,
    side: impl Fn(&Expander) -> R + Sync,
) -> Result<(Front, R), String> {
    let (has_extra, headroom) = snapshot.validate_for_user(extra_libs, user_opts)?;
    let mut tm = Timings::default();
    let threads = user_opts.threads;

    // Promote `shared_pool()` onto P-cores BEFORE `decode_payload` & `load_extra_crates` (which otherwise start on
    // Apple Silicon E-cores in `Qos::Utility` while `boot_done()` is false on every `build.rs` snapshot consumer!).
    concorde_cpu::note_boot_done();
    if concorde_cpu::boot_done() {
        concorde_cpu::shared_pool().set_qos_others(concorde_cpu::after_boot());
    }

    // Overlap Metal context boot/registration on the main thread with snapshot unpacking, loading ONLY the
    // extra/user crates (`std = false`), and grammar setup on scoped threads!
    let prefix_bodies_ready =
        snapshot.header.bodies && (!snapshot.header.lazy_std_bodies || user_opts.lazy_std_bodies);
    let can_use_spliced_prefix = (!user_opts.bodies || prefix_bodies_ready) && user_opts.harness.is_none();
    let t_load = Instant::now();
    let (mut ctx, unpacked, extra_ld, syn_res, ctx_ms) = std::thread::scope(|s| {
        let h_syn = s.spawn(|| if threads == 0 { Syn::shared() } else { Syn::new(threads) });
        let h_extra = s.spawn(|| {
            if has_extra {
                load_extra_crates(extra_libs, user_opts).map(Some)
            } else {
                Ok(None)
            }
        });
        let h_unpack = s.spawn(|| {
            decode_payload(
                &snapshot.backing,
                snapshot.payload_range.clone(),
                snapshot.header.target,
                &snapshot.header.library,
                headroom,
                can_use_spliced_prefix,
            )
        });
        let w = Instant::now();
        let mut ctx = MetalContext::empty()?;
        concorde_resolve::register(&mut ctx)?;
        concorde_ty::register(&mut ctx)?;
        let ctx_ms = ms(w);
        let unpacked = h_unpack.join().map_err(|_| "snapshot unpack thread panicked".to_string())?;
        let extra_ld = h_extra.join().map_err(|_| "extra loader thread panicked".to_string())?;
        let syn_res = h_syn.join().map_err(|_| "parser thread panicked".to_string())?;
        Ok::<_, String>((ctx, unpacked, extra_ld, syn_res, ctx_ms))
    })?;
    let (mut ld, mut map, mut ex, spliced_prefix) = unpacked?;
    let extra_ld = extra_ld?;
    let mut syn = syn_res?;
    if concorde_cpu::boot_done() {
        syn.set_qos(concorde_cpu::after_boot());
    }
    tm.ctx = ctx_ms;
    tm.load = (ms(t_load) - ctx_ms).max(0.0);

    let prefix_ex_crates = ex.crates.len();
    let prefix_arena_len = snapshot.header.prefix_arena_len as usize;

    let t_adapt = Instant::now();
    let (extra_nodes, extra_toks, extra_src) = if let Some(ld_extra) = extra_ld {
        load_syntax_errors(&ld_extra)?;
        let dims = (ld_extra.n_nodes, ld_extra.n_tokens, ld_extra.src_len);
        merge_extra_into_prefix(&mut ld, &mut map, &mut ex, &ld_extra, extra_libs, user_opts)?;
        dims
    } else {
        ex.mod_resolver = Some(ModResolver::new(adapt::mod_resolver(&ld)));
        (0, 0, 0)
    };
    configure_extended(snapshot, extra_libs, user_opts, &map, &mut ex);
    ex.set_attr_scan_floor(prefix_arena_len);
    tm.adapt = ms(t_adapt);

    let caps = concorde_cpu::Capabilities::global();
    let defer_gpu_lock = std::env::var_os("CONCORDE_DEFER_GPU_LOCK").is_some_and(|v| v == "1");
    let awake =
        if caps.has_gpu() && !defer_gpu_lock { Some(concorde_gpu::awake::Awake::start(&mut ctx)?) } else { None };

    let has_expand_work =
        ex.crates.len() > prefix_ex_crates || user_opts.harness.is_some() || (user_opts.bodies && !prefix_bodies_ready);
    // Overlap Metal buffer allocation, background page prefaulting, and GPU residency wiring with downstream
    // expansion & body parsing (started after `decode_payload` + `merge_extra_into_prefix` so faults never contend
    // with snapshot unpack on XNU's `vm_map` lock, and bounded against physical RAM like `run.rs`). On burst-locked
    // builds (`CONCORDE_DEFER_GPU_LOCK=1`, e.g. Cargo `build.rs`), skip speculative oversized prefaulting both on
    // pinned `<= 2`-thread workers AND on small/medium snapshot `build.rs` builds (`prefix_bodies_ready &&
    // extra_toks < 131_072`, incl. `rustc_llvm` + `cc`) where expand+bodies finishes faster than 2 `Qos::Utility`
    // prefault threads can touch oversized buffers: `Tail::fresh(&ctx, &ex)` allocates tight exact-sized buffers
    // faulted across P-cores during `upload::overlapped`.
    let lazy = if user_opts.bodies { lazy_std_crates(user_opts, &ld, &map, ex.crates.len()) } else { Vec::new() };
    let extra_crate_count = ex.crates.len().saturating_sub(prefix_ex_crates);
    let extra_lazy_count = lazy.get(prefix_ex_crates..).map_or(0, |s| s.iter().filter(|&&b| b).count());
    let lazy_majority = extra_crate_count > 0 && extra_lazy_count * 2 > extra_crate_count;
    let conserve_rss = lazy_majority || crate::run::tight_rss_budget();
    let large_defer_tail =
        conserve_rss && (ex.arena.len() + extra_nodes > 1_000_000 || ex.toks.len() + extra_toks > 5_000_000);
    let defer_tail_alloc = large_defer_tail
        || (defer_gpu_lock && ((caps.pinned && caps.cpu_threads <= 2) || (prefix_bodies_ready && extra_toks < 131_072)));
    let (mut pending_tail, mut reserve, mut tail) = if has_expand_work && !defer_tail_alloc {
        let cur_nodes = ex.arena.len();
        let cur_toks = ex.toks.len();
        let cur_src = ex.src.base.len() + ex.src.ext.len();
        let (mc, res_cap) = snapshot_metal_caps(
            cur_nodes,
            cur_toks,
            cur_src,
            extra_nodes,
            extra_toks,
            extra_src,
            ex.mod_root.len(),
            prefix_bodies_ready,
            user_opts.bodies,
            user_opts.pm.is_some(),
            concorde_cpu::host_memory_bytes(),
        );
        let prefault = splice::Cols::alloc(&ctx, mc.cols_cap)?.prefault_async(mc.cols_touch);
        let prefault_toks =
            upload::TokBufs::alloc_cap(&ctx, mc.tok_cap, mc.src_cap)?.prefault_async(mc.tok_touch, mc.src_touch);
        let res = concorde_ty::Reserve::new(&ctx, res_cap)?;
        let warm_tables = if caps.has_gpu() && !defer_gpu_lock {
            Some(upload::make_resident(&ctx, &[], &[], res.buffers())?)
        } else {
            None
        };
        (Some((prefault, prefault_toks, warm_tables)), Some(res), None)
    } else {
        (None, None, None)
    };

    let t_exp = Instant::now();
    // Skip `PageBuf` recycling on small/medium snapshot builds (`build.rs`, `extra_toks < 65_536`, incl. `rustc_llvm` +
    // `cc`) where only 1 body parse runs and no second large parse will reuse zeroed pages — eliminates ~6 ms of
    // background page-zeroing thread churn per process.
    let recycling = (!prefix_bodies_ready || extra_toks >= 65_536).then(Recycling::start);
    let mut rounds = snapshot.header.rounds as usize;
    let prefix_done_vec: Vec<bool> = (0..ex.crates.len()).map(|c| c < prefix_ex_crates).collect();
    let done_before = prefix_bodies_ready.then_some((prefix_arena_len, prefix_done_vec.as_slice()));
    let want_gpu_parser = user_opts.bodies
        && caps.has_gpu()
        && !std::env::var("CONCORDE_BODY_PARSE").is_ok_and(|v| v == "cpu")
        && (extra_toks >= crate::bodies::GPU_MIN_TOKENS || (!user_opts.lazy_std_bodies && !prefix_bodies_ready));
    let gpu_parser = if ex.crates.len() > prefix_ex_crates {
        if want_gpu_parser {
            std::thread::scope(|s| {
                let h = s.spawn(|| ex.start_crates(prefix_ex_crates..ex.crates.len()));
                let gp = concorde_syntax::register(&mut ctx)
                    .and_then(|()| concorde_syntax::parse::Parser::new(&ctx).map(Some));
                h.join().expect("expander start_crates thread panicked");
                gp
            })?
        } else {
            ex.start_crates(prefix_ex_crates..ex.crates.len());
            None
        }
    } else if want_gpu_parser {
        concorde_syntax::register(&mut ctx)
            .and_then(|()| concorde_syntax::parse::Parser::new(&ctx).map(Some))?
    } else {
        None
    };
    let start_from = if prefix_bodies_ready { prefix_arena_len } else { 0 };
    let mut early = match &gpu_parser {
        Some(p) => crate::early::Early::start_filtered_from(&ex, (&ctx, p), start_from, &lazy, done_before)?,
        None => None,
    };
    if defer_gpu_lock && early.is_some() {
        concorde_gpu::release_lock_when_idle();
    }
    if ex.crates.len() > prefix_ex_crates {
        let first = user_opts.max_rounds > 0 && ex.round(&mut syn)?.is_some();
        if let Some(e) = early.as_mut() {
            e.start_cpu(&syn);
        }
        if first {
            rounds += 1 + ex.run(&mut syn, user_opts.max_rounds.saturating_sub(1))?;
        }
        ex.expand_header_types(&mut syn, user_opts.max_rounds)?;
    }
    if !user_opts.pm_host_crates.is_empty() {
        let decls = host_decls(user_opts, &map, &mut ex, &mut syn)?;
        if let Some(tx) = &user_opts.pm_decls {
            let _ = tx.send(decls);
        }
    }
    let harness_crate = match user_opts.harness {
        Some(abort) => Some(test_harness(&ld, &map, &mut ex, &mut syn, abort)?),
        None => None,
    };
    syntax_errors(&ex)?;
    tm.expand = ms(t_exp);

    if user_opts.bodies {
        let tb = Instant::now();
        let gpu = gpu_parser.as_ref().map(|p| (&ctx, p));
        let room = (extra_toks >= 32_768).then_some((extra_toks / 2, extra_nodes * 2));
        crate::bodies::expand_all_with_hook(
            &mut ex,
            &mut syn,
            gpu,
            early,
            room,
            start_from,
            &[],
            done_before,
            &lazy,
            &mut || finish_tail(&ctx, &mut pending_tail, &mut reserve, &mut tail),
        )?;
        tm.bodies = ms(tb);
        syntax_errors(&ex)?;
    }
    // Release Metal/CPU syntax parsers before `Tail::fresh` and `world_of` allocate `resolve`/`collect` tables.
    drop(gpu_parser);
    drop(syn);
    drop(prefix_done_vec);
    missing_modules(&ld, &ex, None)?;
    unknown_names(&ex, user_opts.bodies, None)?;
    if let Some(krate) = harness_crate {
        ex.clean_entry_points(krate);
    }
    // Release expansion scratch + spare pages (`MADV_FREE_REUSABLE`), drain background drop threads, stop `PageBuf`
    // recycling, and release idle `gpu_parser` Metal scratch buffers BEFORE `Tail::fresh` allocates `Cols`/`TokBufs`.
    ex.release_scratch();
    ex.join_bg_drops();
    drop(recycling);
    drop(ctx.take_scratch());
    finish_tail(&ctx, &mut pending_tail, &mut reserve, &mut tail)?;
    let tail = match tail.take() {
        Some(t) => t,
        None => Tail::fresh(&ctx, &ex)?,
    };
    #[cfg(target_endian = "little")]
    let spliced_view = spliced_prefix.as_ref().map(|sp| splice::SplicedPrefixView {
        meta: sp.meta.clone(),
        cols: std::array::from_fn(|i| {
            // SAFETY: `sp.cols[i]` is a valid `&[u32]` on little-endian matching `SplicedPrefixView` wire layout.
            unsafe { std::slice::from_raw_parts(sp.cols[i].as_ptr().cast::<u8>(), sp.cols[i].len() * 4) }
        }),
    });
    #[cfg(not(target_endian = "little"))]
    let spliced_le: Option<[Vec<u8>; 8]> = spliced_prefix.as_ref().map(|sp| {
        std::array::from_fn(|i| {
            let mut b = Vec::with_capacity(sp.cols[i].len() * 4);
            for &v in &sp.cols[i] {
                b.extend_from_slice(&v.to_le_bytes());
            }
            b
        })
    });
    #[cfg(not(target_endian = "little"))]
    let spliced_view = spliced_prefix.as_ref().zip(spliced_le.as_ref()).map(|(sp, le)| splice::SplicedPrefixView {
        meta: sp.meta.clone(),
        cols: std::array::from_fn(|i| le[i].as_slice()),
    });
    let spliced_ref = if can_use_spliced_prefix { spliced_view.as_ref() } else { None };
    world_of(user_opts, t0, ctx, ld, map, ex, tm, tail, rounds, (None, None), awake, spliced_ref, &|e, _| side(e))
}

/// Computes RAM-bounded Metal `Cols`/`TokBufs`/`Reserve` capacities and prefault touches for `run_from_snapshot_with`.
#[allow(clippy::too_many_arguments)]
fn snapshot_metal_caps(
    cur_nodes: usize,
    cur_toks: usize,
    cur_src: usize,
    extra_nodes: usize,
    extra_toks: usize,
    extra_src: usize,
    mod_roots: usize,
    prefix_bodies_ready: bool,
    bodies: bool,
    has_pm: bool,
    host_mem_bytes: u64,
) -> (FrontMetalCaps, usize) {
    if bodies && !prefix_bodies_ready {
        let g = Growth { nodes: (36, 24), toks: (24, 17) };
        let est = cur_nodes * g.nodes.0 / 10 + (1 << 16);
        let mc = front_metal_caps(cur_nodes, cur_toks, cur_src, est, g, true, has_pm, host_mem_bytes);
        let res_cap = (cur_nodes * (g.nodes.1 - 1) / 10 + (1 << 16)).min(mc.cols_cap);
        return (mc, res_cap);
    }
    let mul = if has_pm { 6 } else { 4 };
    let mut cols_cap = cur_nodes + mod_roots + extra_nodes * mul + (cur_nodes / 8).max(1 << 16);
    let mut tok_cap = cur_toks + extra_toks * mul + (cur_toks / 8).max(1 << 16);
    let mut src_cap = cur_src + extra_src * 2 + (2 << 20);

    let min_cols = (cur_nodes + mod_roots + (cur_nodes / 16).max(4096)).min(cols_cap);
    let min_toks = (cur_toks + 4096).min(tok_cap);
    let min_src = (cur_src + (512 << 10)).min(src_cap);

    let budget_bytes = if host_mem_bytes > 0 {
        (host_mem_bytes / 5).clamp(512u64 << 20, crate::run::FRONT_METAL_MAX_BUDGET)
    } else {
        crate::run::FRONT_METAL_MAX_BUDGET
    };
    let want_bytes = front_metal_bytes(cols_cap, tok_cap, src_cap);
    if want_bytes > budget_bytes {
        let floor_bytes = front_metal_bytes(min_cols, min_toks, min_src);
        if floor_bytes >= budget_bytes {
            cols_cap = min_cols;
            tok_cap = min_toks;
            src_cap = min_src;
        } else {
            let extra_want = want_bytes - floor_bytes;
            let extra_allow = budget_bytes - floor_bytes;
            cols_cap = min_cols + (((cols_cap - min_cols) as u128 * extra_allow as u128) / extra_want as u128) as usize;
            tok_cap = min_toks + (((tok_cap - min_toks) as u128 * extra_allow as u128) / extra_want as u128) as usize;
            src_cap = min_src + (((src_cap - min_src) as u128 * extra_allow as u128) / extra_want as u128) as usize;
        }
    }

    let mut cols_touch = (cur_nodes + mod_roots + extra_nodes * 2 + (cur_nodes / 16).max(4096)).min(cols_cap);
    let mut tok_touch = (cur_toks + extra_toks * 2 + 4096).min(tok_cap);
    let mut src_touch = (cur_src + extra_src + (512 << 10)).min(src_cap);
    let touch_budget = budget_bytes / 2;
    let touch_bytes = front_metal_bytes(cols_touch, tok_touch, src_touch);
    if touch_bytes > touch_budget && touch_bytes > 0 {
        cols_touch = ((cols_touch as u128 * touch_budget as u128) / touch_bytes as u128) as usize;
        tok_touch = ((tok_touch as u128 * touch_budget as u128) / touch_bytes as u128) as usize;
        src_touch = ((src_touch as u128 * touch_budget as u128) / touch_bytes as u128) as usize;
    }
    let res_cap = (cur_nodes + mod_roots + extra_nodes * 3 + (1 << 16)).min(cols_cap);
    (FrontMetalCaps { cols_cap, tok_cap, src_cap, cols_touch, tok_touch, src_touch }, res_cap)
}

// ── Incremental extension of `(Loaded, CrateMap, Expander)` with `extra_libs + user` ─────────────────────

fn load_extra_crates(extra_libs: &[LibCrate], user_opts: &Options) -> Result<Loaded, String> {
    let mut lo = LoadOptions::new(&user_opts.library);
    lo.std = false;
    lo.target = user_opts.target;
    lo.test = user_opts.test;
    lo.proc_macro = user_opts.proc_macro;
    lo.lazy = user_opts.lazy;
    // Strip extern indices for the standalone extra load; exact combined deps are wired during merge.
    lo.libs = extra_libs
        .iter()
        .map(|l| LibCrate { krate: l.krate.clone(), externs: Vec::new(), env: l.env.clone() })
        .collect();
    lo.user = user_opts.user.clone();
    lo.user_externs = Vec::new();
    if user_opts.threads == 0 {
        if extra_libs.is_empty() && user_opts.user.is_some() {
            // Single-crate `build.rs` consumer: run on 1 thread without touching `shared_pool().job_lock` so
            // `h_extra` runs truly in parallel with `decode_payload` instead of serializing behind it.
            Loader::new(1)?.load(lo)
        } else {
            Loader::shared().load(lo)
        }
    } else {
        Loader::new(user_opts.threads)?.load(lo)
    }
}

fn merge_extra_into_prefix(
    ld: &mut Loaded,
    map: &mut CrateMap,
    ex: &mut Expander,
    ld_extra: &Loaded,
    extra_libs: &[LibCrate],
    user_opts: &Options,
) -> Result<(), String> {
    let n_std = concorde_load::graph::STD_GRAPH.len();
    let ld_crate_base = ld.crates.len() as u16;
    let src_base_off = ex.src.base.len() as u32;
    let tok_base_off = ex.toks.len() as u32;
    let node_base_off = ex.arena.len() as u32;
    let mod_base_off = ld.modules.len() as u32;

    // Maintain strict monotonicity of `ld.file_tok` / `ld.file_start` across prefix expansion tokens.
    let prefix_loaded_toks = *ld.file_tok.last().unwrap_or(&0);
    if tok_base_off > prefix_loaded_toks {
        ld.files.push(FileRow {
            crate_id: 0,
            kind: FileKind::Include,
            module: NONE,
            includer: NONE,
            level: 0,
            path: PathBuf::from("<prefix-expansion>"),
        });
        ld.file_start.push(src_base_off);
        ld.file_tok.push(tok_base_off);
        ld.file_node.push(NONE);
        ld.file_err.push(NONE);
    }
    let extra_file_base = ld.files.len() as u32;

    // 1. Remap `ld_extra`'s dynamic symbols into `ex.syms` (parallel read-only `peek` for the ~85% of symbols
    //    already in the prefix, then serial `intern` in exact ascending order for genuinely new symbols).
    ex.prepare_syms();
    let extra_syms = ld_extra.syms.count();
    let extra_src = ld_extra.src();
    let first_dyn = concorde_lex::sym::FIRST_DYNAMIC as usize;
    let mut sym_map: Vec<u32> = (0..extra_syms as u32).collect();
    let sym_lo = ld_extra.sym_lo();
    let sym_hi = ld_extra.sym_hi();
    if extra_syms.saturating_sub(first_dyn) >= 2048 && concorde_cpu::shared_pool().threads() > 1 {
        let dyn_n = extra_syms - first_dyn;
        let mut hits = vec![NONE; dyn_n];
        let hits_ptr = upload::Dst(hits.as_mut_ptr());
        let syms_ref = &ex.syms;
        let src_ref = &ex.src;
        const SYM_CHUNK: usize = 512;
        concorde_cpu::shared_pool().for_each_claimed(dyn_n.div_ceil(SYM_CHUNK), 0, |c| {
            let lo = c * SYM_CHUNK;
            let hi = (lo + SYM_CHUNK).min(dyn_n);
            let p = hits_ptr;
            for j in lo..hi {
                let id = first_dyn + j;
                let (slo, shi) = (sym_lo[id] as usize, sym_hi[id] as usize);
                if slo <= shi
                    && shi <= extra_src.len()
                    && let Some(existing) = syms_ref.peek(src_ref, &extra_src[slo..shi])
                {
                    // SAFETY: chunk `c` exclusively owns `hits[lo..hi]`.
                    unsafe { p.write(j, existing) };
                }
            }
        });
        for (j, &hit) in hits.iter().enumerate() {
            let id = first_dyn + j;
            if hit != NONE {
                sym_map[id] = hit;
            } else {
                let (slo, shi) = (sym_lo[id] as usize, sym_hi[id] as usize);
                if slo <= shi && shi <= extra_src.len() {
                    sym_map[id] = ex.syms.intern(&mut ex.src, &extra_src[slo..shi]);
                }
            }
        }
    } else {
        for id in first_dyn..extra_syms {
            let (slo, shi) = (sym_lo[id] as usize, sym_hi[id] as usize);
            if slo <= shi && shi <= extra_src.len() {
                sym_map[id] = ex.syms.intern(&mut ex.src, &extra_src[slo..shi]);
            }
        }
    }

    // 2-4. Append source bytes, rebased tokens, rebased arena nodes, and `dead` flags (in parallel across disjoint
    // columns for large extra loads; `decode_payload` pre-reserved virtual headroom so these appends avoid reallocs).
    let nt = ld_extra.n_tokens;
    let na = ld_extra.n_nodes;
    let new_tok_len = tok_base_off as usize + nt;
    let new_node_len = node_base_off as usize + na;
    let ptable = concorde_load::payload::table();
    let parallel = nt >= 16_384 || na >= 16_384;
    let (src_base, t_kind, t_flags) = (&mut ex.src.base, &mut ex.toks.kind, &mut ex.toks.flags);
    let (t_lo, t_hi) = (ex.toks.lo.tail_mut(), ex.toks.hi.tail_mut());
    let (t_aux, t_ctx) = (&mut ex.toks.aux, &mut ex.toks.ctx);
    let (a_head, a_size, a_parent) = (&mut ex.arena.head, &mut ex.arena.size, &mut ex.arena.parent);
    let (a_tok_lo, a_tok_hi, a_payload) = (&mut ex.arena.tok_lo, &mut ex.arena.tok_hi, &mut ex.arena.payload);
    let dead = &mut ex.dead;
    let sym_map_ref = sym_map.as_slice();
    let jobs: Vec<upload::Task<'_>> = vec![
        Box::new(move || {
            t_aux.reserve(nt);
            t_aux.extend(ld_extra.kind().iter().zip(ld_extra.aux()).map(|(&kd, &a)| {
                if Toks::is_sym(kd, a) { sym_map_ref.get(a as usize).copied().unwrap_or(a) } else { a }
            }));
        }),
        Box::new(move || {
            a_payload.reserve(na);
            a_payload.extend(ld_extra.head().iter().zip(ld_extra.payload()).map(|(&h, &pl)| {
                if pl == NONE {
                    NONE
                } else {
                    match concorde_load::payload::class_of(&ptable, h) {
                        1 => sym_map_ref.get(pl as usize).copied().unwrap_or(pl),
                        2 => pl + tok_base_off,
                        _ => pl,
                    }
                }
            }));
        }),
        Box::new(move || extend_add_u32(t_lo, ld_extra.lo(), src_base_off)),
        Box::new(move || extend_add_u32(t_hi, ld_extra.hi(), src_base_off)),
        Box::new(move || extend_add_parent_u32(a_parent, ld_extra.parent(), node_base_off)),
        Box::new(move || extend_add_u32(a_tok_lo, ld_extra.tok_lo(), tok_base_off)),
        Box::new(move || extend_add_u32(a_tok_hi, ld_extra.tok_hi(), tok_base_off)),
        Box::new(move || src_base.extend_from_slice(extra_src)),
        Box::new(move || t_kind.extend_from_slice(ld_extra.kind())),
        Box::new(move || t_flags.extend_from_slice(ld_extra.flags())),
        Box::new(move || t_ctx.resize(new_tok_len, 0)),
        Box::new(move || a_head.extend_from_slice(ld_extra.head())),
        Box::new(move || a_size.extend_from_slice(ld_extra.size())),
        Box::new(move || dead.resize(new_node_len, 0)),
    ];
    if parallel {
        upload::par(jobs);
    } else {
        for job in jobs {
            job();
        }
    }
    ld.src_len = ex.src.base.len();
    ld.n_tokens += nt;
    ld.n_nodes += na;

    let map_cid = |c: u16| -> u16 {
        if (c as usize) >= n_std {
            (c as usize - n_std + ld_crate_base as usize) as u16
        } else {
            c
        }
    };

    // 5. Append file rows & file tables.
    for (f, row) in ld_extra.files.iter().enumerate() {
        let start = src_base_off + ld_extra.file_start[f];
        ex.files.push(FileMeta { path: row.path.clone(), start });
        ld.files.push(FileRow {
            crate_id: map_cid(row.crate_id),
            kind: row.kind,
            module: if row.module == NONE { NONE } else { row.module + mod_base_off },
            includer: if row.includer == NONE { NONE } else { row.includer + extra_file_base },
            level: row.level,
            path: row.path.clone(),
        });
        ld.file_start.push(src_base_off + ld_extra.file_start[f + 1]);
        ld.file_tok.push(tok_base_off + ld_extra.file_tok[f + 1]);
        ld.file_node.push(if ld_extra.file_node[f] == NONE { NONE } else { ld_extra.file_node[f] + node_base_off });
        ld.file_err.push(if ld_extra.file_err[f] == NONE { NONE } else { ld_extra.file_err[f] + tok_base_off });
    }

    // 6. Append module rows, missing_mods, diags, data, branches.
    for m in &ld_extra.modules {
        ld.modules.push(ModuleRow {
            crate_id: map_cid(m.crate_id),
            parent: if m.parent == NONE { NONE } else { m.parent + mod_base_off },
            name: if m.name == NONE { NONE } else { sym_map.get(m.name as usize).copied().unwrap_or(m.name) },
            decl_file: if m.decl_file == NONE { NONE } else { m.decl_file + extra_file_base },
            decl_node: if m.decl_node == NONE { NONE } else { m.decl_node + node_base_off },
            decl_tok: if m.decl_tok == NONE { NONE } else { m.decl_tok + tok_base_off },
            body_file: if m.body_file == NONE { NONE } else { m.body_file + extra_file_base },
            flags: m.flags,
        });
    }
    for (m, msg) in &ld_extra.missing_mods {
        ld.missing_mods.push((*m + mod_base_off, msg.clone()));
    }
    for d in &ld_extra.diags {
        ld.diags.push(LoadDiag {
            file: d.file + extra_file_base,
            token: if d.token == NONE { NONE } else { d.token + tok_base_off },
            message: d.message.clone(),
        });
    }
    for df in &ld_extra.data {
        ld.data.push(DataFile {
            path: df.path.clone(),
            includer: if df.includer == NONE { NONE } else { df.includer + extra_file_base },
            bytes: df.bytes.clone(),
        });
    }
    for br in &ld_extra.branches {
        ld.branches.push(BranchRow {
            call_node: if br.call_node == NONE { NONE } else { br.call_node + node_base_off },
            tok_lo: br.tok_lo + tok_base_off,
            tok_hi: br.tok_hi + tok_base_off,
        });
    }

    // 7. Append CrateRows for `extra_libs` + `user`, wiring real combined extern deps (`0..P+E`).
    let extra_crate_rows = &ld_extra.crates[n_std..];
    for (idx, row) in extra_crate_rows.iter().enumerate() {
        let mut r = row.clone();
        r.root_file = if r.root_file == NONE { NONE } else { r.root_file + extra_file_base };
        r.root_module = if r.root_module == NONE { NONE } else { r.root_module + mod_base_off };
        if idx < extra_libs.len() {
            for (name, lib_idx) in &extra_libs[idx].externs {
                r.deps.push((name.clone(), (n_std + *lib_idx) as u16));
            }
        } else {
            for (name, lib_idx) in &user_opts.user_externs {
                r.deps.push((name.clone(), (n_std + *lib_idx) as u16));
            }
        }
        ld.crates.push(r);
    }

    // 8. Rebuild `CrateMap` (preserves all prefix expander crate IDs `0..old_ex_crates` verbatim!).
    let old_ex_crates = ex.crates.len();
    *map = CrateMap::new(ld);
    debug_assert!(map.to_load.len() >= old_ex_crates);

    // 9. Append `CrateInfo`s for the newly added expander crates (handling empty user root files too).
    for &ld_c in &map.to_load[old_ex_crates..] {
        let row = &ld.crates[ld_c as usize];
        let mut root = ld.file_node[row.root_file as usize];
        if root == NONE {
            let at = ld.file_tok[row.root_file as usize];
            root = ex.arena.head.len() as u32;
            ex.arena.head.push(k::FILE as u32);
            ex.arena.parent.push(NONE);
            ex.arena.size.push(1);
            ex.arena.tok_lo.push(at);
            ex.arena.tok_hi.push(at);
            ex.arena.payload.push(0);
            ex.dead.push(0);
            ld.file_node[row.root_file as usize] = root;
        }
        let info = CrateInfo {
            name: row.name.clone(),
            edition: row.edition,
            root,
            cfg: CfgSet::from_lines(row.cfgs.iter().map(String::as_str)),
            env: row.env.clone(),
            deps: map.deps(row),
        };
        ex.push_crate(info);
    }
    ex.set_n_loaded(ex.arena.len());
    ex.mod_resolver = Some(ModResolver::new(adapt::mod_resolver(ld)));
    Ok(())
}

fn configure_extended(
    snapshot: &FrontSnapshot,
    extra_libs: &[LibCrate],
    user_opts: &Options,
    map: &CrateMap,
    ex: &mut Expander,
) {
    let p = snapshot.header.prefix_lib_count as usize;
    ex.user_root = user_opts.user.as_ref().zip(user_opts.user_given.clone()).map(|(u, g)| (u.root.clone(), g));
    let given_slice: &[String] = if user_opts.libs_given.len() == p + extra_libs.len() {
        &user_opts.libs_given[p..]
    } else {
        &user_opts.libs_given
    };
    for (l, g) in extra_libs.iter().zip(given_slice) {
        ex.lib_roots.push((l.krate.root.clone(), g.clone()));
    }
    for i in p..p + extra_libs.len() {
        if let Some(cid) = map.lib(i)
            && !ex.env_sealed.contains(&cid)
        {
            ex.env_sealed.push(cid);
        }
    }
    if let Some(pm) = &user_opts.pm {
        let crates = pm.crates.iter().filter_map(|(i, d)| Some((map.lib(*i)?, d.clone()))).collect();
        ex.pm_setup(pm.host.clone(), crates);
    }
    ex.check_names_from(map.first_after(p));
}

// ── Crate fingerprinting ─────────────────────────────────────────────────────────────────────────────────

fn build_crate_fingerprints(ld: &Loaded, map: &CrateMap, ex: &Expander) -> Vec<CrateFingerprint> {
    let n_files = ld.files.len();
    let file_hashes: Vec<std::sync::atomic::AtomicU64> =
        (0..n_files).map(|_| std::sync::atomic::AtomicU64::new(0)).collect();
    if n_files >= 16 {
        concorde_cpu::shared_pool().for_each_claimed(n_files, 1, |fi| {
            let lo = ld.file_start[fi] as usize;
            let hi = ld.file_start[fi + 1] as usize;
            let h = if lo <= hi && hi <= ex.src.base.len() { content_hash(&ex.src.base[lo..hi]) } else { 0 };
            file_hashes[fi].store(h, std::sync::atomic::Ordering::Relaxed);
        });
    } else {
        for fi in 0..n_files {
            let lo = ld.file_start[fi] as usize;
            let hi = ld.file_start[fi + 1] as usize;
            let h = if lo <= hi && hi <= ex.src.base.len() { content_hash(&ex.src.base[lo..hi]) } else { 0 };
            file_hashes[fi].store(h, std::sync::atomic::Ordering::Relaxed);
        }
    }
    let mut files_by_crate: FxMap<u16, Vec<(PathBuf, u64)>> = FxMap::default();
    for (fi, f) in ld.files.iter().enumerate() {
        let h = file_hashes[fi].load(std::sync::atomic::Ordering::Relaxed);
        files_by_crate.entry(f.crate_id).or_default().push((f.path.clone(), h));
    }
    let mut out = Vec::with_capacity(map.to_load.len());
    for &ld_c in &map.to_load {
        let row = &ld.crates[ld_c as usize];
        let mut cfgs = row.cfgs.clone();
        cfgs.sort_unstable();
        let mut files = files_by_crate.remove(&(ld_c as u16)).unwrap_or_default();
        files.sort_unstable_by(|a, b| a.0.cmp(&b.0));

        let mut fh = 0xcbf2_9ce4_8422_2325u64;
        for (p, h) in &files {
            fh = (fh.rotate_left(7) ^ content_hash(p.to_string_lossy().as_bytes())).wrapping_mul(0x517c_c1b7_2722_0a95);
            fh = (fh.rotate_left(7) ^ *h).wrapping_mul(0x517c_c1b7_2722_0a95);
        }

        let mut dh = content_hash(row.name.as_bytes());
        dh = (dh.rotate_left(7) ^ row.edition as u64).wrapping_mul(0x517c_c1b7_2722_0a95);
        for c in &cfgs {
            dh = (dh.rotate_left(7) ^ content_hash(c.as_bytes())).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
        let mut env_sorted = row.env.clone();
        env_sorted.sort_unstable();
        for (k, v) in &env_sorted {
            dh = (dh.rotate_left(7) ^ content_hash(k.as_bytes())).wrapping_mul(0x517c_c1b7_2722_0a95);
            dh = (dh.rotate_left(7) ^ content_hash(v.as_bytes())).wrapping_mul(0x517c_c1b7_2722_0a95);
        }

        out.push(CrateFingerprint {
            name: row.name.clone(),
            disambiguator: dh,
            edition: row.edition,
            cfgs,
            source_files_content_hash: fh,
            files,
        });
    }
    out
}

fn compute_snapshot_checksum(hdr: &[u8], payload: &[u8]) -> u64 {
    const CHUNK: usize = 4 << 20;
    let a = content_hash(hdr);
    let b = if payload.len() <= CHUNK {
        content_hash(payload)
    } else {
        let n_chunks = payload.len().div_ceil(CHUNK);
        let hashes: Vec<std::sync::atomic::AtomicU64> =
            (0..n_chunks).map(|_| std::sync::atomic::AtomicU64::new(0)).collect();
        concorde_cpu::shared_pool().for_each_claimed(n_chunks, 1, |i| {
            let lo = i * CHUNK;
            let hi = (lo + CHUNK).min(payload.len());
            hashes[i].store(content_hash(&payload[lo..hi]), std::sync::atomic::Ordering::Relaxed);
        });
        let mut acc = 0xcbf2_9ce4_8422_2325u64 ^ (payload.len() as u64);
        for slot in &hashes {
            let v = slot.load(std::sync::atomic::Ordering::Relaxed);
            acc = (acc.rotate_left(7) ^ v).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
        acc
    };
    (a.rotate_left(13) ^ b).wrapping_mul(0x517c_c1b7_2722_0a95) ^ ((hdr.len() as u64) << 32) ^ (payload.len() as u64)
}

// ── Zero-dep bulk binary codec ───────────────────────────────────────────────────────────────────────────

struct BinWriter {
    buf: Vec<u8>,
}

impl BinWriter {
    fn with_capacity(cap: usize) -> Self {
        Self { buf: Vec::with_capacity(cap) }
    }
    #[inline]
    fn write_u8(&mut self, v: u8) {
        self.buf.push(v);
    }
    #[inline]
    fn write_u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    #[inline]
    fn write_u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    #[inline]
    fn write_u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn write_bytes(&mut self, b: &[u8]) {
        self.write_u32(b.len() as u32);
        self.buf.extend_from_slice(b);
    }
    fn write_str(&mut self, s: &str) {
        self.write_bytes(s.as_bytes());
    }
    fn write_path(&mut self, p: &Path) {
        self.write_str(&p.to_string_lossy());
    }
    fn write_u32_slice(&mut self, s: &[u32]) {
        self.write_u32(s.len() as u32);
        self.write_u32_raw(s);
    }
    fn write_u32_raw(&mut self, s: &[u32]) {
        #[cfg(target_endian = "little")]
        {
            // SAFETY: `u32` has no padding and little-endian wire layout matches host memory.
            let bytes = unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), s.len() * 4) };
            self.buf.extend_from_slice(bytes);
        }
        #[cfg(not(target_endian = "little"))]
        {
            for &v in s {
                self.write_u32(v);
            }
        }
    }
    fn write_u32x4_slice(&mut self, s: &[[u32; 4]]) {
        self.write_u32(s.len() as u32);
        #[cfg(target_endian = "little")]
        {
            // SAFETY: `[u32; 4]` has no padding and little-endian wire layout matches host memory.
            let bytes = unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), s.len() * 16) };
            self.buf.extend_from_slice(bytes);
        }
        #[cfg(not(target_endian = "little"))]
        {
            for &[a, b, c, d] in s {
                self.write_u32(a);
                self.write_u32(b);
                self.write_u32(c);
                self.write_u32(d);
            }
        }
    }
    fn write_u16_slice(&mut self, s: &[u16]) {
        self.write_u32(s.len() as u32);
        for &v in s {
            self.write_u16(v);
        }
    }
    fn write_vec<T>(&mut self, s: &[T], mut f: impl FnMut(&mut Self, &T)) {
        self.write_u32(s.len() as u32);
        for x in s {
            f(self, x);
        }
    }
    fn write_u32_pairs(&mut self, s: &[(u32, u32)]) {
        self.write_vec(s, |w, &(a, b)| {
            w.write_u32(a);
            w.write_u32(b);
        });
    }
}

struct BinReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(n).ok_or("snapshot read overflow")?;
        if end > self.buf.len() {
            return Err("unexpected EOF in FrontSnapshot".into());
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn read_u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn read_u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn read_u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn read_u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn read_bytes(&mut self) -> Result<Vec<u8>, String> {
        let n = self.read_u32()? as usize;
        Ok(self.take(n)?.to_vec())
    }
    fn read_str(&mut self) -> Result<String, String> {
        let n = self.read_u32()? as usize;
        let b = self.take(n)?;
        std::str::from_utf8(b).map(str::to_owned).map_err(|e| format!("invalid utf-8 in snapshot: {e}"))
    }
    fn read_path(&mut self) -> Result<PathBuf, String> {
        Ok(PathBuf::from(self.read_str()?))
    }
    fn read_vec<T>(&mut self, mut f: impl FnMut(&mut Self) -> Result<T, String>) -> Result<Vec<T>, String> {
        let n = self.read_u32()? as usize;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(f(self)?);
        }
        Ok(out)
    }
    fn read_u32_pairs(&mut self) -> Result<Vec<(u32, u32)>, String> {
        let n = self.read_u32()? as usize;
        let bytes = self.take(n.checked_mul(8).ok_or("u32 pair vec overflow")?)?;
        let mut out = Vec::with_capacity(n);
        for c in bytes.chunks_exact(8) {
            out.push((le_u32(&c[0..4]), le_u32(&c[4..8])));
        }
        Ok(out)
    }
    fn read_u32_vec(&mut self) -> Result<Vec<u32>, String> {
        let n = self.read_u32()? as usize;
        let b = self.take(n.checked_mul(4).ok_or("u32 vec overflow")?)?;
        Ok(bytes_to_u32_vec(b, n))
    }
    fn read_pod_vec<T: Copy>(&mut self, elem_bytes: usize, decode_be: impl Fn(&[u8]) -> T) -> Result<Vec<T>, String> {
        debug_assert_eq!(std::mem::size_of::<T>(), elem_bytes);
        let n = self.read_u32()? as usize;
        let b = self.take(n.checked_mul(elem_bytes).ok_or("pod vec overflow")?)?;
        let mut out = Vec::<T>::with_capacity(n);
        #[cfg(target_endian = "little")]
        {
            let _ = decode_be;
            // SAFETY: `T` is a plain little-endian POD type of size `elem_bytes` and `b.len() == n * elem_bytes`.
            unsafe {
                std::ptr::copy_nonoverlapping(b.as_ptr(), out.as_mut_ptr().cast::<u8>(), b.len());
                out.set_len(n);
            }
        }
        #[cfg(not(target_endian = "little"))]
        for c in b.chunks_exact(elem_bytes) {
            out.push(decode_be(c));
        }
        Ok(out)
    }
    fn read_u32x4_vec(&mut self) -> Result<Vec<[u32; 4]>, String> {
        self.read_pod_vec(16, |c| [le_u32(&c[0..4]), le_u32(&c[4..8]), le_u32(&c[8..12]), le_u32(&c[12..16])])
    }
    fn read_u16_vec(&mut self) -> Result<Vec<u16>, String> {
        self.read_pod_vec(2, le_u16)
    }
}

#[cfg(test)]
const DECODE_COPY_CHUNK: usize = 4 << 20;

#[cfg(test)]
fn push_chunked_uninit_copy<'a>(
    jobs: &mut Vec<upload::Task<'a>>,
    dst: &'a mut [std::mem::MaybeUninit<u8>],
    src: &'a [u8],
) {
    debug_assert_eq!(dst.len(), src.len());
    for (d, c) in dst.chunks_mut(DECODE_COPY_CHUNK).zip(src.chunks(DECODE_COPY_CHUNK)) {
        jobs.push(Box::new(move || unsafe {
            std::ptr::copy_nonoverlapping(c.as_ptr(), d.as_mut_ptr().cast::<u8>(), c.len());
        }));
    }
}

#[cfg(test)]
fn push_pod_copy_jobs<'a, T: Copy + Send>(
    jobs: &mut Vec<upload::Task<'a>>,
    dst: &'a mut Vec<T>,
    src: &'a [u8],
    n: usize,
    decode_be: fn(&[u8]) -> T,
) {
    let elem = std::mem::size_of::<T>();
    debug_assert_eq!(src.len(), n * elem);
    debug_assert!(dst.capacity() >= n);
    if n == 0 {
        return;
    }
    #[cfg(target_endian = "little")]
    {
        let _ = decode_be;
        // SAFETY: `dst` has capacity >= `n` (`src.len()` bytes) and `T` matches little-endian wire layout.
        let spare = unsafe {
            std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<std::mem::MaybeUninit<u8>>(), src.len())
        };
        push_chunked_uninit_copy(jobs, spare, src);
    }
    #[cfg(not(target_endian = "little"))]
    {
        let spare = &mut dst.spare_capacity_mut()[..n];
        jobs.push(Box::new(move || {
            for (slot, c) in spare.iter_mut().zip(src.chunks_exact(elem)) {
                slot.write(decode_be(c));
            }
        }));
    }
}

#[cfg(test)]
fn push_u8_copy_jobs<'a>(jobs: &mut Vec<upload::Task<'a>>, dst: &'a mut Vec<u8>, src: &'a [u8]) {
    push_pod_copy_jobs(jobs, dst, src, src.len(), |c| c[0]);
}

#[cfg(test)]
fn push_u32_copy_jobs<'a>(jobs: &mut Vec<upload::Task<'a>>, dst: &'a mut Vec<u32>, src: &'a [u8], n: usize) {
    push_pod_copy_jobs(jobs, dst, src, n, le_u32);
}

#[cfg(test)]
fn push_u64_copy_jobs<'a>(jobs: &mut Vec<upload::Task<'a>>, dst: &'a mut Vec<u64>, src: &'a [u8], n: usize) {
    push_pod_copy_jobs(jobs, dst, src, n, |c| u64::from_le_bytes(c.try_into().unwrap()));
}

fn bytes_to_u32_vec(b: &[u8], n: usize) -> Vec<u32> {
    bytes_to_u32_vec_with_cap(b, n, 0)
}

fn bytes_to_u32_vec_with_cap(b: &[u8], n: usize, extra: usize) -> Vec<u32> {
    let mut out: Vec<u32> = Vec::with_capacity(n.saturating_add(extra));
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `out` has capacity `>= n`, `b.len() == n * 4`, little-endian matches host.
        unsafe {
            std::ptr::copy_nonoverlapping(b.as_ptr(), out.as_mut_ptr().cast::<u8>(), b.len());
            out.set_len(n);
        }
    }
    #[cfg(not(target_endian = "little"))]
    for c in b.chunks_exact(4) {
        out.push(le_u32(c));
    }
    out
}

/// Appends `src` to `dst`, adding `delta` to each element (16-lane AArch64 NEON when enabled).
#[inline]
fn extend_add_u32(dst: &mut Vec<u32>, src: &[u32], delta: u32) {
    let n = src.len();
    if n == 0 {
        return;
    }
    let base = dst.len();
    dst.reserve(n);
    // SAFETY: `dst` has reserved capacity `>= base + n`; we initialize every element of `base..base + n` below.
    unsafe {
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr().add(base);
        let mut i = 0usize;
        #[cfg(target_arch = "aarch64")]
        if n >= 4 && concorde_cpu::Capabilities::global().has_neon() {
            use std::arch::aarch64::*;
            let vd = vdupq_n_u32(delta);
            while i + 16 <= n {
                vst1q_u32(dp.add(i), vaddq_u32(vld1q_u32(sp.add(i)), vd));
                vst1q_u32(dp.add(i + 4), vaddq_u32(vld1q_u32(sp.add(i + 4)), vd));
                vst1q_u32(dp.add(i + 8), vaddq_u32(vld1q_u32(sp.add(i + 8)), vd));
                vst1q_u32(dp.add(i + 12), vaddq_u32(vld1q_u32(sp.add(i + 12)), vd));
                i += 16;
            }
            while i + 4 <= n {
                vst1q_u32(dp.add(i), vaddq_u32(vld1q_u32(sp.add(i)), vd));
                i += 4;
            }
        }
        while i < n {
            *dp.add(i) = (*sp.add(i)).wrapping_add(delta);
            i += 1;
        }
        dst.set_len(base + n);
    }
}

/// Appends `src` to `dst`, adding `delta` to every non-`NONE` element (16-lane AArch64 NEON when enabled).
#[inline]
fn extend_add_parent_u32(dst: &mut Vec<u32>, src: &[u32], delta: u32) {
    let n = src.len();
    if n == 0 {
        return;
    }
    let base = dst.len();
    dst.reserve(n);
    // SAFETY: `dst` has reserved capacity `>= base + n`; we initialize every element of `base..base + n` below.
    unsafe {
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr().add(base);
        let mut i = 0usize;
        #[cfg(target_arch = "aarch64")]
        if n >= 4 && concorde_cpu::Capabilities::global().has_neon() {
            use std::arch::aarch64::*;
            let vd = vdupq_n_u32(delta);
            let vnone = vdupq_n_u32(NONE);
            while i + 16 <= n {
                for off in [0usize, 4, 8, 12] {
                    let v = vld1q_u32(sp.add(i + off));
                    let is_none = vceqq_u32(v, vnone);
                    vst1q_u32(dp.add(i + off), vbslq_u32(is_none, vnone, vaddq_u32(v, vd)));
                }
                i += 16;
            }
            while i + 4 <= n {
                let v = vld1q_u32(sp.add(i));
                let is_none = vceqq_u32(v, vnone);
                vst1q_u32(dp.add(i), vbslq_u32(is_none, vnone, vaddq_u32(v, vd)));
                i += 4;
            }
        }
        while i < n {
            let p = *sp.add(i);
            *dp.add(i) = if p == NONE { NONE } else { p.wrapping_add(delta) };
            i += 1;
        }
        dst.set_len(base + n);
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ExtraHeadroom {
    None,
    Small,
    Large,
}

fn encode_header(w: &mut BinWriter, h: &SnapshotHeader) {
    w.write_u32(h.schema_version);
    let flags = (u32::from(h.bodies) * FLAG_BODIES)
        | (u32::from(h.lazy_std_bodies) * FLAG_LAZY_STD_BODIES)
        | (u32::from(h.test) * FLAG_TEST)
        | (u32::from(h.proc_macro) * FLAG_PROC_MACRO)
        | (u32::from(h.lazy) * FLAG_LAZY)
        | (u32::from(h.has_std) * FLAG_HAS_STD)
        | ((u32::from(h.std_tier.as_u8()) << FLAG_TIER_SHIFT) & FLAG_TIER_MASK);
    w.write_u32(flags);
    w.write_str(h.target.triple);
    w.write_path(&h.library);
    w.write_u32(h.prefix_lib_count);
    w.write_u32(h.rounds);
    w.write_u32(h.prefix_arena_len);
    w.write_u32(h.prefix_ex_crates);
    w.write_u32(h.crates.len() as u32);
    for c in &h.crates {
        w.write_str(&c.name);
        w.write_u64(c.disambiguator);
        w.write_u16(c.edition);
        w.write_u64(c.source_files_content_hash);
        w.write_u32(c.cfgs.len() as u32);
        for cfg in &c.cfgs {
            w.write_str(cfg);
        }
        w.write_u32(c.files.len() as u32);
        for (p, fh) in &c.files {
            w.write_path(p);
            w.write_u64(*fh);
        }
    }
    // Pad header so `payload_start = 6 (magic) + 8 (hdr_len) + hdr.len() + 8 (payload_len) = 22 + hdr.len()` is
    // 8-byte aligned in `.cpack` files and `to_bytes()` buffers (enabling zero-copy `mmap` `&[u32]`/`&[u64]` views).
    let pad = (8 - ((22 + w.buf.len()) & 7)) & 7;
    if pad > 0 {
        w.buf.resize(w.buf.len() + pad, 0);
    }
}

fn decode_header(r: &mut BinReader<'_>) -> Result<SnapshotHeader, String> {
    let schema_version = r.read_u32()?;
    let flags = r.read_u32()?;
    let triple = r.read_str()?;
    let target = TargetSpec::from_triple(&triple).ok_or_else(|| format!("unknown snapshot target triple: {triple}"))?;
    let library = r.read_path()?;
    let prefix_lib_count = r.read_u32()?;
    let rounds = r.read_u32()?;
    let prefix_arena_len = r.read_u32()?;
    let prefix_ex_crates = r.read_u32()?;
    let n_crates = r.read_u32()? as usize;
    let mut crates = Vec::with_capacity(n_crates);
    for _ in 0..n_crates {
        let name = r.read_str()?;
        let disambiguator = r.read_u64()?;
        let edition = r.read_u16()?;
        let source_files_content_hash = r.read_u64()?;
        let n_cfgs = r.read_u32()? as usize;
        let mut cfgs = Vec::with_capacity(n_cfgs);
        for _ in 0..n_cfgs {
            cfgs.push(r.read_str()?);
        }
        let n_files = r.read_u32()? as usize;
        let mut files = Vec::with_capacity(n_files);
        for _ in 0..n_files {
            let p = r.read_path()?;
            let fh = r.read_u64()?;
            files.push((p, fh));
        }
        crates.push(CrateFingerprint { name, disambiguator, edition, cfgs, source_files_content_hash, files });
    }
    let std_tier = StdTier::from_u8(((flags & FLAG_TIER_MASK) >> FLAG_TIER_SHIFT) as u8)
        .ok_or_else(|| format!("invalid FrontSnapshot std_tier in flags {flags:#x}"))?;
    Ok(SnapshotHeader {
        schema_version,
        target,
        library,
        has_std: flags & FLAG_HAS_STD != 0,
        std_tier,
        bodies: flags & FLAG_BODIES != 0,
        lazy_std_bodies: flags & FLAG_LAZY_STD_BODIES != 0,
        test: flags & FLAG_TEST != 0,
        proc_macro: flags & FLAG_PROC_MACRO != 0,
        lazy: flags & FLAG_LAZY != 0,
        prefix_lib_count,
        rounds,
        prefix_arena_len,
        prefix_ex_crates,
        crates,
    })
}

const CCZ_MAGIC: [u8; 4] = *b"CCZ1";
const CCZ_N_SECTIONS: usize = N_BULK_SECTIONS + 1; // 31 bulk sections + section 31 = metadata
const CCZ_BLOCK_BYTES: usize = 256 << 10; // 256 KiB (multiple of 4)
const CCZ_MAX_BLOCK_BYTES: usize = 4 << 20;
const CCZ_HDR_BYTES: usize = 24;
const CCZ_SEC_DESC_BYTES: usize = 24;
const CCZ_BLK_DESC_BYTES: usize = 16;

const CCZ_MODE_RAW: u8 = 0;
const CCZ_MODE_LZ4: u8 = 1;
const CCZ_MODE_SHUFFLE4_LZ4: u8 = 2;
const CCZ_MODE_DELTA4_SHUFFLE4_LZ4: u8 = 3;

const LZ4_HASH_BITS: usize = 13;
const LZ4_HASH_SIZE: usize = 1 << LZ4_HASH_BITS;
const LZ4_MAX_DIST: usize = 65_535;

#[inline(always)]
fn lz4_hash4(src: &[u8], pos: usize) -> usize {
    let v = u32::from_le_bytes([src[pos], src[pos + 1], src[pos + 2], src[pos + 3]]);
    (v.wrapping_mul(2_654_435_761) >> (32 - LZ4_HASH_BITS)) as usize
}

#[inline]
fn lz4_push_len(dst: &mut Vec<u8>, mut extra: usize) {
    while extra >= 255 {
        dst.push(255);
        extra -= 255;
    }
    dst.push(extra as u8);
}

/// Fast zero-dependency LZ4 block compressor (standard LZ4 block wire format, 32 KiB L1-resident hash table).
fn lz4_compress_block(src: &[u8], dst: &mut Vec<u8>, table: &mut [u32; LZ4_HASH_SIZE]) {
    dst.clear();
    let len = src.len();
    if len == 0 {
        return;
    }
    if len < 13 {
        let lit_tok = len.min(15) as u8;
        dst.push(lit_tok << 4);
        if len >= 15 {
            lz4_push_len(dst, len - 15);
        }
        dst.extend_from_slice(src);
        return;
    }
    table.fill(u32::MAX);
    let mflimit = len - 12;
    let matchlimit = len - 5;
    let mut anchor = 0usize;
    let mut ip = 0usize;
    while ip < mflimit {
        let mut step = 1usize;
        let mut search_nb = 1usize << 6;
        let mut found_cand = None;
        while ip < mflimit {
            let h = lz4_hash4(src, ip);
            let prev = table[h];
            table[h] = ip as u32;
            if prev != u32::MAX {
                let cand = prev as usize;
                let dist = ip - cand;
                if dist > 0
                    && dist <= LZ4_MAX_DIST
                    && src[cand] == src[ip]
                    && src[cand + 1] == src[ip + 1]
                    && src[cand + 2] == src[ip + 2]
                    && src[cand + 3] == src[ip + 3]
                {
                    found_cand = Some((cand, dist));
                    break;
                }
            }
            ip += step;
            search_nb += 1;
            step = search_nb >> 6;
        }
        let Some((cand, dist)) = found_cand else { break };
        let mut ml = 4usize;
        while ip + ml + 8 <= matchlimit {
            let a = u64::from_le_bytes(src[cand + ml..cand + ml + 8].try_into().unwrap());
            let b = u64::from_le_bytes(src[ip + ml..ip + ml + 8].try_into().unwrap());
            let diff = a ^ b;
            if diff != 0 {
                ml += (diff.trailing_zeros() >> 3) as usize;
                break;
            }
            ml += 8;
        }
        while ip + ml < matchlimit && src[cand + ml] == src[ip + ml] {
            ml += 1;
        }
        let lit_len = ip - anchor;
        let ml_code = ml - 4;
        dst.push(((lit_len.min(15) as u8) << 4) | (ml_code.min(15) as u8));
        if lit_len >= 15 {
            lz4_push_len(dst, lit_len - 15);
        }
        dst.extend_from_slice(&src[anchor..ip]);
        dst.extend_from_slice(&(dist as u16).to_le_bytes());
        if ml_code >= 15 {
            lz4_push_len(dst, ml_code - 15);
        }
        ip += ml;
        anchor = ip;
        if ip < mflimit {
            let h2 = lz4_hash4(src, ip - 2);
            table[h2] = (ip - 2) as u32;
        }
    }
    let last_lit = len - anchor;
    dst.push((last_lit.min(15) as u8) << 4);
    if last_lit >= 15 {
        lz4_push_len(dst, last_lit - 15);
    }
    dst.extend_from_slice(&src[anchor..]);
}

/// Bounds-checked LZ4 block decompressor (rejects any truncated, overflowing, or corrupt input without panicking).
fn lz4_decompress_block(src: &[u8], dst: &mut [u8]) -> Result<(), String> {
    let slen = src.len();
    let dlen = dst.len();
    if dlen == 0 {
        return if slen == 0 { Ok(()) } else { Err("corrupt LZ4 block: trailing bytes on empty output".into()) };
    }
    let mut si = 0usize;
    let mut di = 0usize;
    loop {
        if si >= slen {
            return Err("corrupt LZ4 block: unexpected EOF before token".into());
        }
        let tok = src[si];
        si += 1;
        let mut lit_len = (tok >> 4) as usize;
        if lit_len == 15 {
            loop {
                let b = *src.get(si).ok_or("corrupt LZ4 block: truncated literal length")?;
                si += 1;
                lit_len = lit_len.checked_add(b as usize).ok_or("corrupt LZ4 block: literal length overflow")?;
                if b != 255 {
                    break;
                }
            }
        }
        let s_end = si.checked_add(lit_len).ok_or("corrupt LZ4 block: literal src overflow")?;
        let d_end = di.checked_add(lit_len).ok_or("corrupt LZ4 block: literal dst overflow")?;
        if s_end > slen || d_end > dlen {
            return Err("corrupt LZ4 block: literal out of bounds".into());
        }
        dst[di..d_end].copy_from_slice(&src[si..s_end]);
        si = s_end;
        di = d_end;
        if si == slen {
            if di != dlen || (tok & 0x0F) != 0 {
                return Err("corrupt LZ4 block: truncated output or stray match nibble".into());
            }
            return Ok(());
        }
        if si + 2 > slen {
            return Err("corrupt LZ4 block: truncated match offset".into());
        }
        let off = u16::from_le_bytes([src[si], src[si + 1]]) as usize;
        si += 2;
        if off == 0 || off > di {
            return Err("corrupt LZ4 block: invalid match offset".into());
        }
        let mut match_len = ((tok & 0x0F) as usize) + 4;
        if (tok & 0x0F) == 15 {
            loop {
                let b = *src.get(si).ok_or("corrupt LZ4 block: truncated match length")?;
                si += 1;
                match_len = match_len.checked_add(b as usize).ok_or("corrupt LZ4 block: match length overflow")?;
                if b != 255 {
                    break;
                }
            }
        }
        let m_end = di.checked_add(match_len).ok_or("corrupt LZ4 block: match dst overflow")?;
        if m_end > dlen {
            return Err("corrupt LZ4 block: match out of bounds".into());
        }
        if off >= match_len {
            let start = di - off;
            dst.copy_within(start..start + match_len, di);
            di = m_end;
        } else if off == 1 {
            let fill = dst[di - 1];
            dst[di..m_end].fill(fill);
            di = m_end;
        } else {
            let start = di - off;
            let mut rem = match_len;
            while rem > 0 {
                let step = (di - start).min(rem);
                dst.copy_within(start..start + step, di);
                di += step;
                rem -= step;
            }
        }
    }
}

fn shuffle4_encode(src: &[u8], dst: &mut [u8]) {
    let n = src.len() / 4;
    let (p0, r) = dst.split_at_mut(n);
    let (p1, r) = r.split_at_mut(n);
    let (p2, p3) = r.split_at_mut(n);
    for i in 0..n {
        let b = i * 4;
        p0[i] = src[b];
        p1[i] = src[b + 1];
        p2[i] = src[b + 2];
        p3[i] = src[b + 3];
    }
}

fn delta4_shuffle4_encode(src: &[u8], dst: &mut [u8]) {
    let n = src.len() / 4;
    let (p0, r) = dst.split_at_mut(n);
    let (p1, r) = r.split_at_mut(n);
    let (p2, p3) = r.split_at_mut(n);
    let mut prev = 0u32;
    for i in 0..n {
        let b = i * 4;
        let v = u32::from_le_bytes([src[b], src[b + 1], src[b + 2], src[b + 3]]);
        let d = v.wrapping_sub(prev).to_le_bytes();
        prev = v;
        p0[i] = d[0];
        p1[i] = d[1];
        p2[i] = d[2];
        p3[i] = d[3];
    }
}

fn unshuffle4_to_bytes(src: &[u8], dst: &mut [u8]) {
    let n = src.len() / 4;
    let (p0, r) = src.split_at(n);
    let (p1, r) = r.split_at(n);
    let (p2, p3) = r.split_at(n);
    for i in 0..n {
        let b = i * 4;
        dst[b] = p0[i];
        dst[b + 1] = p1[i];
        dst[b + 2] = p2[i];
        dst[b + 3] = p3[i];
    }
}

fn unshuffle4_to_u32(src: &[u8], dst: &mut [u32]) {
    let n = dst.len();
    let (p0, r) = src.split_at(n);
    let (p1, r) = r.split_at(n);
    let (p2, p3) = r.split_at(n);
    for i in 0..n {
        dst[i] = u32::from_le_bytes([p0[i], p1[i], p2[i], p3[i]]);
    }
}

fn undelta4_unshuffle4_to_u32(src: &[u8], dst: &mut [u32]) {
    let n = dst.len();
    let (p0, r) = src.split_at(n);
    let (p1, r) = r.split_at(n);
    let (p2, p3) = r.split_at(n);
    let mut acc = 0u32;
    for i in 0..n {
        acc = acc.wrapping_add(u32::from_le_bytes([p0[i], p1[i], p2[i], p3[i]]));
        dst[i] = acc;
    }
}

fn le_bytes_to_u32_slice(src: &[u8], dst: &mut [u32]) {
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `dst` has length `src.len() / 4` and little-endian matches host `u32`.
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr().cast::<u8>(), src.len()) };
    }
    #[cfg(not(target_endian = "little"))]
    for (slot, c) in dst.iter_mut().zip(src.chunks_exact(4)) {
        *slot = le_u32(c);
    }
}

#[inline]
fn section_stride(sec: usize) -> usize {
    match sec {
        0 | 1 | 6 | 7 | 16 | 31 => 1,
        17 => 8,
        18 | 19 => 12,
        20 => 36,
        21 | 22 => 8,
        _ => 4,
    }
}

#[inline]
fn section_prefilter(sec: usize) -> u8 {
    match sec {
        0 | 1 | 6 | 7 | 16 | 31 => CCZ_MODE_LZ4,
        2 | 3 | 8 | 9 | 11 | 13 | 14 | 24 | 26 | 27 | 29 => CCZ_MODE_DELTA4_SHUFFLE4_LZ4,
        _ => CCZ_MODE_SHUFFLE4_LZ4,
    }
}

/// Encodes `(LoadedMeta, CrateMap, Expander)` (plus optional pre-spliced prefix columns) into a compacted `CCZ1`
/// payload: omits the derivable `sym_slots` hash table (rebuilt in parallel on decode) and compresses every section in
/// independent 256 KiB blocks across `shared_pool()` with column-aware `Delta4`/`Shuffle4` + LZ4 pre-filtering.
fn encode_payload_with_meta(
    ex: &Expander,
    spliced: Option<&splice::SplicedPrefix>,
    meta_bytes: &[u8],
) -> Vec<u8> {
    #[derive(Clone, Copy)]
    enum SrcSlice<'a> {
        Bytes(&'a [u8]),
        BytesPair(&'a [u8], &'a [u8]),
        U32(&'a [u32]),
        U32Pair(&'a [u32], &'a [u32]),
    }

    // Serialize the 5 compact structured sections (`hyg.ctx`, `hyg.expn`, `expansions`, `exp_of`, `body_root`) once in
    // parallel so every section presents a clean contiguous slice to the block compressor.
    let mut hctx_bytes = Vec::new();
    let mut hexpn_bytes = Vec::new();
    let mut exps_bytes = Vec::new();
    let mut expof_bytes = Vec::new();
    let mut broot_bytes = Vec::new();
    {
        let mut jobs: Vec<upload::Task<'_>> = Vec::with_capacity(5);
        jobs.push(Box::new(|| {
            let s = &ex.hyg.ctx;
            let mut b = Vec::with_capacity(s.len() * 12);
            for c in s {
                b.extend_from_slice(&c.parent.to_le_bytes());
                b.extend_from_slice(&c.expn.to_le_bytes());
                b.extend_from_slice(&c.transp.to_le_bytes());
            }
            hctx_bytes = b;
        }));
        jobs.push(Box::new(|| {
            let s = &ex.hyg.expn;
            let mut b = Vec::with_capacity(s.len() * 12);
            for e in s {
                b.extend_from_slice(&e.macro_id.to_le_bytes());
                b.extend_from_slice(&e.call_tok.to_le_bytes());
                b.extend_from_slice(&e.call_ctx.to_le_bytes());
            }
            hexpn_bytes = b;
        }));
        jobs.push(Box::new(|| {
            let s = &ex.expansions;
            let mut b = Vec::with_capacity(s.len() * 36);
            for e in s {
                for w in [e.node, e.macro_id, e.lo, e.hi, e.root, e.arm, e.ctx_base, e.args.0, e.args.1] {
                    b.extend_from_slice(&w.to_le_bytes());
                }
            }
            exps_bytes = b;
        }));
        jobs.push(Box::new(|| {
            let mut v: Vec<(u32, u32)> = ex.exp_of.iter().map(|(&k, &val)| (k, val)).collect();
            v.sort_unstable_by_key(|x| x.0);
            let mut b = Vec::with_capacity(v.len() * 8);
            for (k, val) in v {
                b.extend_from_slice(&k.to_le_bytes());
                b.extend_from_slice(&val.to_le_bytes());
            }
            expof_bytes = b;
        }));
        jobs.push(Box::new(|| {
            let mut v: Vec<(u32, u32)> = ex.body_root.iter().map(|(&k, &val)| (k, val)).collect();
            v.sort_unstable_by_key(|x| x.0);
            let mut b = Vec::with_capacity(v.len() * 8);
            for (k, val) in v {
                b.extend_from_slice(&k.to_le_bytes());
                b.extend_from_slice(&val.to_le_bytes());
            }
            broot_bytes = b;
        }));
        upload::par(jobs);
    }

    let ctx_zero_prefix = upload::leading_zeros_u32(&ex.toks.ctx);
    let sp_col = |i: usize| spliced.map_or(&[][..], |s| s.cols[i].as_slice());
    let (tlo_p, tlo_t) = ex.toks.lo.as_slices();
    let (thi_p, thi_t) = ex.toks.hi.as_slices();
    let (base_p, base_t) = ex.src.base.as_slices();
    // Section 17 (`sym_slots`) is omitted (`&[]`) because `Symbols::prepare_over_slices_par` rebuilds it in ~2-3 ms.
    let sources: [SrcSlice<'_>; CCZ_N_SECTIONS] = [
        SrcSlice::Bytes(&ex.toks.kind),
        SrcSlice::Bytes(&ex.toks.flags),
        SrcSlice::U32Pair(tlo_p, tlo_t),
        SrcSlice::U32Pair(thi_p, thi_t),
        SrcSlice::U32(&ex.toks.aux),
        SrcSlice::U32(&ex.toks.ctx[ctx_zero_prefix..]),
        SrcSlice::BytesPair(base_p, base_t),
        SrcSlice::Bytes(&ex.src.ext),
        SrcSlice::U32(&ex.syms.lo),
        SrcSlice::U32(&ex.syms.hi),
        SrcSlice::U32(&ex.arena.head),
        SrcSlice::U32(&ex.arena.parent),
        SrcSlice::U32(&ex.arena.size),
        SrcSlice::U32(&ex.arena.tok_lo),
        SrcSlice::U32(&ex.arena.tok_hi),
        SrcSlice::U32(&ex.arena.payload),
        SrcSlice::Bytes(&ex.dead),
        SrcSlice::Bytes(&[]),
        SrcSlice::Bytes(&hctx_bytes),
        SrcSlice::Bytes(&hexpn_bytes),
        SrcSlice::Bytes(&exps_bytes),
        SrcSlice::Bytes(&expof_bytes),
        SrcSlice::Bytes(&broot_bytes),
        SrcSlice::U32(sp_col(0)),
        SrcSlice::U32(sp_col(1)),
        SrcSlice::U32(sp_col(2)),
        SrcSlice::U32(sp_col(3)),
        SrcSlice::U32(sp_col(4)),
        SrcSlice::U32(sp_col(5)),
        SrcSlice::U32(sp_col(6)),
        SrcSlice::U32(sp_col(7)),
        SrcSlice::Bytes(meta_bytes),
    ];

    struct BlockJob {
        sec: u8,
        raw_off: usize,
        raw_len: usize,
    }
    let mut sec_desc = [(0u64, 0u64, 0u32, 0u32); CCZ_N_SECTIONS];
    let mut jobs: Vec<BlockJob> = Vec::new();
    for (sec, &src) in sources.iter().enumerate() {
        let stride = section_stride(sec);
        let raw_bytes = match src {
            SrcSlice::Bytes(s) => s.len(),
            SrcSlice::BytesPair(a, b) => a.len() + b.len(),
            SrcSlice::U32(s) => s.len() * 4,
            SrcSlice::U32Pair(a, b) => (a.len() + b.len()) * 4,
        };
        let elem_cnt = raw_bytes / stride;
        let first_blk = jobs.len() as u32;
        let mut off = 0usize;
        while off < raw_bytes {
            let take = (raw_bytes - off).min(CCZ_BLOCK_BYTES);
            jobs.push(BlockJob { sec: sec as u8, raw_off: off, raw_len: take });
            off += take;
        }
        let n_blk = jobs.len() as u32 - first_blk;
        sec_desc[sec] = (elem_cnt as u64, raw_bytes as u64, first_blk, n_blk);
    }

    let n_blocks = jobs.len();
    let mut comp_blocks: Vec<(Vec<u8>, u8)> = (0..n_blocks).map(|_| (Vec::new(), CCZ_MODE_RAW)).collect();
    if n_blocks > 0 {
        let out_ptr = comp_blocks.as_mut_ptr() as usize;
        let next = std::sync::atomic::AtomicUsize::new(0);
        let copy_src = |src: SrcSlice<'_>, off: usize, dst: &mut [u8]| {
            let len = dst.len();
            match src {
                SrcSlice::Bytes(s) => dst.copy_from_slice(&s[off..off + len]),
                SrcSlice::BytesPair(a, b) => {
                    let al = a.len();
                    if off + len <= al {
                        dst.copy_from_slice(&a[off..off + len]);
                    } else if off >= al {
                        dst.copy_from_slice(&b[off - al..off - al + len]);
                    } else {
                        let first = al - off;
                        dst[..first].copy_from_slice(&a[off..al]);
                        dst[first..].copy_from_slice(&b[..len - first]);
                    }
                }
                SrcSlice::U32(s) => {
                    let i0 = off / 4;
                    #[cfg(target_endian = "little")]
                    // SAFETY: `s[i0..i0 + len / 4]` is valid little-endian `u32` memory of length `len`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(s.as_ptr().add(i0).cast::<u8>(), dst.as_mut_ptr(), len);
                    }
                    #[cfg(not(target_endian = "little"))]
                    for (j, &v) in s[i0..i0 + len / 4].iter().enumerate() {
                        dst[j * 4..j * 4 + 4].copy_from_slice(&v.to_le_bytes());
                    }
                }
                SrcSlice::U32Pair(a, b) => {
                    let i0 = off / 4;
                    let cnt = len / 4;
                    let al = a.len();
                    let write_u32s = |sl: &[u32], out: &mut [u8]| {
                        #[cfg(target_endian = "little")]
                        unsafe {
                            std::ptr::copy_nonoverlapping(sl.as_ptr().cast::<u8>(), out.as_mut_ptr(), sl.len() * 4);
                        }
                        #[cfg(not(target_endian = "little"))]
                        for (j, &v) in sl.iter().enumerate() {
                            out[j * 4..j * 4 + 4].copy_from_slice(&v.to_le_bytes());
                        }
                    };
                    if i0 + cnt <= al {
                        write_u32s(&a[i0..i0 + cnt], dst);
                    } else if i0 >= al {
                        write_u32s(&b[i0 - al..i0 - al + cnt], dst);
                    } else {
                        let first = al - i0;
                        write_u32s(&a[i0..al], &mut dst[..first * 4]);
                        write_u32s(&b[..cnt - first], &mut dst[first * 4..]);
                    }
                }
            }
        };
        let work = |_: usize| {
            let mut raw_buf = vec![0u8; CCZ_BLOCK_BYTES];
            let mut filt_buf = vec![0u8; CCZ_BLOCK_BYTES];
            let mut lz4_buf = Vec::with_capacity(CCZ_BLOCK_BYTES + (CCZ_BLOCK_BYTES >> 4) + 64);
            let mut table = Box::new([u32::MAX; LZ4_HASH_SIZE]);
            loop {
                let bi = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if bi >= n_blocks {
                    break;
                }
                let job = &jobs[bi];
                let raw = &mut raw_buf[..job.raw_len];
                copy_src(sources[job.sec as usize], job.raw_off, raw);
                let pref = section_prefilter(job.sec as usize);
                let (input_slice, mode) = if pref == CCZ_MODE_DELTA4_SHUFFLE4_LZ4 && job.raw_len.is_multiple_of(4) {
                    let filt = &mut filt_buf[..job.raw_len];
                    delta4_shuffle4_encode(raw, filt);
                    (&*filt, CCZ_MODE_DELTA4_SHUFFLE4_LZ4)
                } else if pref == CCZ_MODE_SHUFFLE4_LZ4 && job.raw_len.is_multiple_of(4) {
                    let filt = &mut filt_buf[..job.raw_len];
                    shuffle4_encode(raw, filt);
                    (&*filt, CCZ_MODE_SHUFFLE4_LZ4)
                } else {
                    (&*raw, CCZ_MODE_LZ4)
                };
                lz4_compress_block(input_slice, &mut lz4_buf, &mut table);
                // Keep compressed form when it saves > ~3% bytes; else store raw uncompressed bytes.
                let entry = if lz4_buf.len() + (job.raw_len >> 5) < job.raw_len {
                    (lz4_buf.clone(), mode)
                } else {
                    (raw.to_vec(), CCZ_MODE_RAW)
                };
                // SAFETY: each `bi` in `0..n_blocks` is claimed strictly once via `fetch_add`.
                unsafe { *(out_ptr as *mut (Vec<u8>, u8)).add(bi) = entry };
            }
        };
        let pool = concorde_cpu::shared_pool();
        if n_blocks >= 4 && pool.threads() > 1 {
            pool.run_claimed(&work);
        } else {
            work(0);
        }
    }

    let hdr_total = CCZ_HDR_BYTES + CCZ_N_SECTIONS * CCZ_SEC_DESC_BYTES + n_blocks * CCZ_BLK_DESC_BYTES;
    let data_total: usize = comp_blocks.iter().map(|(b, _)| b.len()).sum();
    let mut out = Vec::with_capacity(hdr_total + data_total);
    out.extend_from_slice(&CCZ_MAGIC);
    out.extend_from_slice(&(ctx_zero_prefix as u64).to_le_bytes());
    out.extend_from_slice(&(CCZ_N_SECTIONS as u32).to_le_bytes());
    out.extend_from_slice(&(CCZ_BLOCK_BYTES as u32).to_le_bytes());
    out.extend_from_slice(&(n_blocks as u32).to_le_bytes());
    for &(elem_cnt, raw_bytes, first_blk, n_blk) in &sec_desc {
        out.extend_from_slice(&elem_cnt.to_le_bytes());
        out.extend_from_slice(&raw_bytes.to_le_bytes());
        out.extend_from_slice(&first_blk.to_le_bytes());
        out.extend_from_slice(&n_blk.to_le_bytes());
    }
    let mut comp_cursor = hdr_total as u64;
    for (job, (bytes, mode)) in jobs.iter().zip(&comp_blocks) {
        let len_mode = (job.raw_len as u32) | ((*mode as u32) << 30);
        out.extend_from_slice(&comp_cursor.to_le_bytes());
        out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&len_mode.to_le_bytes());
        comp_cursor += bytes.len() as u64;
    }
    for (bytes, _) in comp_blocks {
        out.extend_from_slice(&bytes);
    }
    out
}

fn decode_payload(
    backing: &Backing,
    payload_range: std::ops::Range<usize>,
    target: TargetSpec,
    library: &Path,
    headroom: ExtraHeadroom,
    want_spliced: bool,
) -> Result<(Loaded, CrateMap, Expander, Option<splice::SplicedPrefix>), String> {
    let payload = &backing.as_slice()[payload_range];
    let min_hdr = CCZ_HDR_BYTES + CCZ_N_SECTIONS * CCZ_SEC_DESC_BYTES;
    if payload.len() < min_hdr || payload[0..4] != CCZ_MAGIC {
        return Err("invalid or truncated FrontSnapshot CCZ1 payload header".into());
    }
    let ctx_zero_prefix = u64::from_le_bytes(payload[4..12].try_into().unwrap()) as usize;
    let n_sections = u32::from_le_bytes(payload[12..16].try_into().unwrap()) as usize;
    let block_size = u32::from_le_bytes(payload[16..20].try_into().unwrap()) as usize;
    let n_blocks = u32::from_le_bytes(payload[20..24].try_into().unwrap()) as usize;
    if n_sections != CCZ_N_SECTIONS
        || block_size == 0
        || block_size > CCZ_MAX_BLOCK_BYTES
        || !block_size.is_multiple_of(4)
    {
        return Err(format!("invalid CCZ1 header: sections={n_sections}, block_size={block_size}"));
    }
    let blk_tbl_off = min_hdr;
    let blk_tbl_bytes = n_blocks.checked_mul(CCZ_BLK_DESC_BYTES).ok_or("CCZ1 block table overflow")?;
    let data_start = blk_tbl_off.checked_add(blk_tbl_bytes).ok_or("CCZ1 header size overflow")?;
    if data_start > payload.len() {
        return Err("truncated FrontSnapshot CCZ1 block table".into());
    }

    #[derive(Clone, Copy)]
    struct SecMeta {
        elem_cnt: usize,
        raw_bytes: usize,
        first_blk: usize,
        n_blk: usize,
    }
    let mut secs = [SecMeta { elem_cnt: 0, raw_bytes: 0, first_blk: 0, n_blk: 0 }; CCZ_N_SECTIONS];
    for (s, slot) in secs.iter_mut().enumerate() {
        let base = CCZ_HDR_BYTES + s * CCZ_SEC_DESC_BYTES;
        let elem_cnt = u64::from_le_bytes(payload[base..base + 8].try_into().unwrap()) as usize;
        let raw_bytes = u64::from_le_bytes(payload[base + 8..base + 16].try_into().unwrap()) as usize;
        let first_blk = u32::from_le_bytes(payload[base + 16..base + 20].try_into().unwrap()) as usize;
        let n_blk = u32::from_le_bytes(payload[base + 20..base + 24].try_into().unwrap()) as usize;
        let expected_bytes = elem_cnt.checked_mul(section_stride(s)).ok_or("CCZ1 section byte length overflow")?;
        if raw_bytes != expected_bytes {
            return Err(format!("CCZ1 section {s} byte length mismatch ({raw_bytes} != {expected_bytes})"));
        }
        let blk_end = first_blk.checked_add(n_blk).ok_or("CCZ1 section block range overflow")?;
        if blk_end > n_blocks {
            return Err(format!("CCZ1 section {s} block range out of bounds"));
        }
        *slot = SecMeta { elem_cnt, raw_bytes, first_blk, n_blk };
    }
    if secs[8].elem_cnt != secs[9].elem_cnt {
        return Err("FrontSnapshot mismatched symbol lo/hi section lengths".into());
    }
    if secs[17].raw_bytes != 0 || secs[17].n_blk != 0 {
        return Err("CCZ1 section 17 (sym_slots) must be empty".into());
    }
    if ctx_zero_prefix > secs[0].elem_cnt.max(secs[2].elem_cnt) {
        return Err("CCZ1 ctx_zero_prefix exceeds token count".into());
    }

    #[derive(Clone, Copy)]
    struct DecodeTask {
        sec: u8,
        mode: u8,
        comp_off: usize,
        comp_len: usize,
        raw_off: usize,
        raw_len: usize,
    }
    let mut tasks: Vec<DecodeTask> = Vec::with_capacity(n_blocks);
    for (s, sm) in secs.iter().enumerate() {
        let active = s < 23 || s == 31 || want_spliced;
        let is_u32_sec = matches!(s, 2..=5 | 8..=15 | 23..=30);
        let mut raw_acc = 0usize;
        for bi in sm.first_blk..sm.first_blk + sm.n_blk {
            let b_off = blk_tbl_off + bi * CCZ_BLK_DESC_BYTES;
            let comp_off = u64::from_le_bytes(payload[b_off..b_off + 8].try_into().unwrap()) as usize;
            let comp_len = u32::from_le_bytes(payload[b_off + 8..b_off + 12].try_into().unwrap()) as usize;
            let len_mode = u32::from_le_bytes(payload[b_off + 12..b_off + 16].try_into().unwrap());
            let raw_len = (len_mode & 0x3FFF_FFFF) as usize;
            let mode = (len_mode >> 30) as u8;
            if raw_len == 0 || raw_len > block_size {
                return Err(format!("CCZ1 block {bi} invalid raw_len={raw_len}"));
            }
            if (is_u32_sec || mode >= CCZ_MODE_SHUFFLE4_LZ4) && !raw_len.is_multiple_of(4) {
                return Err(format!("CCZ1 block {bi} non-4B-aligned block"));
            }
            if mode == CCZ_MODE_RAW && comp_len != raw_len {
                return Err(format!("CCZ1 block {bi} raw length mismatch ({comp_len} != {raw_len})"));
            }
            let comp_end = comp_off.checked_add(comp_len).ok_or("CCZ1 block offset overflow")?;
            if comp_off < data_start || comp_end > payload.len() {
                return Err(format!("CCZ1 block {bi} out of bounds"));
            }
            if active {
                tasks.push(DecodeTask { sec: s as u8, mode, comp_off, comp_len, raw_off: raw_acc, raw_len });
            }
            raw_acc = raw_acc.checked_add(raw_len).ok_or("CCZ1 section raw length overflow")?;
        }
        if raw_acc != sm.raw_bytes {
            return Err(format!("CCZ1 section {s} decoded length mismatch ({raw_acc} != {})", sm.raw_bytes));
        }
    }

    let (n_tlo, n_thi, n_taux, n_tctx) = (secs[2].elem_cnt, secs[3].elem_cnt, secs[4].elem_cnt, secs[5].elem_cnt);
    let (n_slo, n_shi) = (secs[8].elem_cnt, secs[9].elem_cnt);
    let (n_ah, n_ap, n_as, n_atlo, n_athi, n_apl) = (
        secs[10].elem_cnt,
        secs[11].elem_cnt,
        secs[12].elem_cnt,
        secs[13].elem_cnt,
        secs[14].elem_cnt,
        secs[15].elem_cnt,
    );
    let (tok_pad, node_pad, src_pad, ext_pad, sym_pad) = match headroom {
        ExtraHeadroom::Large => (
            (n_tlo / 4).max(262_144),
            (n_ah / 4).max(131_072),
            (secs[6].raw_bytes / 4).max(2 << 20),
            (secs[7].raw_bytes / 4).max(65_536),
            (n_slo / 4).max(16_384),
        ),
        ExtraHeadroom::Small => (16_384, 8_192, 128 << 10, 8_192, 2_048),
        ExtraHeadroom::None => (0, 0, 0, 0, 0),
    };
    let need_sym_index = headroom != ExtraHeadroom::None;

    let n_tctx_total = ctx_zero_prefix.checked_add(n_tctx).ok_or("tok_ctx length overflow")?;
    let mut tok_kind = Vec::<u8>::with_capacity(secs[0].elem_cnt.saturating_add(tok_pad));
    let mut tok_flags = Vec::<u8>::with_capacity(secs[1].elem_cnt.saturating_add(tok_pad));
    let mut tok_lo = Vec::<u32>::with_capacity(n_tlo.saturating_add(tok_pad));
    let mut tok_hi = Vec::<u32>::with_capacity(n_thi.saturating_add(tok_pad));
    let mut tok_aux = Vec::<u32>::with_capacity(n_taux.saturating_add(tok_pad));
    let mut tok_ctx = vec![0u32; n_tctx_total.saturating_add(tok_pad)];
    tok_ctx.truncate(n_tctx_total);
    let mut src_base = Vec::<u8>::with_capacity(secs[6].raw_bytes.saturating_add(src_pad));
    let mut src_ext = Vec::<u8>::with_capacity(secs[7].raw_bytes.saturating_add(ext_pad));
    let mut sym_lo = Vec::<u32>::with_capacity(n_slo.saturating_add(sym_pad));
    let mut sym_hi = Vec::<u32>::with_capacity(n_shi.saturating_add(sym_pad));
    let mut a_head = Vec::<u32>::with_capacity(n_ah.saturating_add(node_pad));
    let mut a_parent = Vec::<u32>::with_capacity(n_ap.saturating_add(node_pad));
    let mut a_size = Vec::<u32>::with_capacity(n_as.saturating_add(node_pad));
    let mut a_tok_lo = Vec::<u32>::with_capacity(n_atlo.saturating_add(node_pad));
    let mut a_tok_hi = Vec::<u32>::with_capacity(n_athi.saturating_add(node_pad));
    let mut a_payload = Vec::<u32>::with_capacity(n_apl.saturating_add(node_pad));
    let mut dead = Vec::<u8>::with_capacity(secs[16].elem_cnt.saturating_add(node_pad));
    let mut hctx_bytes = Vec::<u8>::with_capacity(secs[18].raw_bytes);
    let mut hexpn_bytes = Vec::<u8>::with_capacity(secs[19].raw_bytes);
    let mut exps_bytes = Vec::<u8>::with_capacity(secs[20].raw_bytes);
    let mut expof_bytes = Vec::<u8>::with_capacity(secs[21].raw_bytes);
    let mut broot_bytes = Vec::<u8>::with_capacity(secs[22].raw_bytes);
    let mut sp_cols: [Vec<u32>; 8] = std::array::from_fn(|i| {
        if want_spliced { Vec::with_capacity(secs[23 + i].elem_cnt) } else { Vec::new() }
    });
    let mut meta_bytes = Vec::<u8>::with_capacity(secs[31].raw_bytes);

    #[derive(Clone, Copy)]
    enum DstBuf {
        Bytes(usize),
        U32(usize),
    }
    let dst_bufs: [DstBuf; CCZ_N_SECTIONS] = [
        DstBuf::Bytes(tok_kind.as_mut_ptr() as usize),
        DstBuf::Bytes(tok_flags.as_mut_ptr() as usize),
        DstBuf::U32(tok_lo.as_mut_ptr() as usize),
        DstBuf::U32(tok_hi.as_mut_ptr() as usize),
        DstBuf::U32(tok_aux.as_mut_ptr() as usize),
        // SAFETY: `ctx_zero_prefix <= tok_ctx.len()` and `n_tctx` elements follow.
        DstBuf::U32(unsafe { tok_ctx.as_mut_ptr().add(ctx_zero_prefix) } as usize),
        DstBuf::Bytes(src_base.as_mut_ptr() as usize),
        DstBuf::Bytes(src_ext.as_mut_ptr() as usize),
        DstBuf::U32(sym_lo.as_mut_ptr() as usize),
        DstBuf::U32(sym_hi.as_mut_ptr() as usize),
        DstBuf::U32(a_head.as_mut_ptr() as usize),
        DstBuf::U32(a_parent.as_mut_ptr() as usize),
        DstBuf::U32(a_size.as_mut_ptr() as usize),
        DstBuf::U32(a_tok_lo.as_mut_ptr() as usize),
        DstBuf::U32(a_tok_hi.as_mut_ptr() as usize),
        DstBuf::U32(a_payload.as_mut_ptr() as usize),
        DstBuf::Bytes(dead.as_mut_ptr() as usize),
        DstBuf::Bytes(0),
        DstBuf::Bytes(hctx_bytes.as_mut_ptr() as usize),
        DstBuf::Bytes(hexpn_bytes.as_mut_ptr() as usize),
        DstBuf::Bytes(exps_bytes.as_mut_ptr() as usize),
        DstBuf::Bytes(expof_bytes.as_mut_ptr() as usize),
        DstBuf::Bytes(broot_bytes.as_mut_ptr() as usize),
        DstBuf::U32(sp_cols[0].as_mut_ptr() as usize),
        DstBuf::U32(sp_cols[1].as_mut_ptr() as usize),
        DstBuf::U32(sp_cols[2].as_mut_ptr() as usize),
        DstBuf::U32(sp_cols[3].as_mut_ptr() as usize),
        DstBuf::U32(sp_cols[4].as_mut_ptr() as usize),
        DstBuf::U32(sp_cols[5].as_mut_ptr() as usize),
        DstBuf::U32(sp_cols[6].as_mut_ptr() as usize),
        DstBuf::U32(sp_cols[7].as_mut_ptr() as usize),
        DstBuf::Bytes(meta_bytes.as_mut_ptr() as usize),
    ];

    let n_tasks = tasks.len();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let failed = std::sync::atomic::AtomicBool::new(false);
    let first_err: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
    let work = |_: usize| {
        let mut scratch = vec![0u8; block_size];
        loop {
            if failed.load(std::sync::atomic::Ordering::Relaxed) {
                break;
            }
            let ti = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if ti >= n_tasks {
                break;
            }
            let t = tasks[ti];
            let src = &payload[t.comp_off..t.comp_off + t.comp_len];
            let res: Result<(), String> = match dst_bufs[t.sec as usize] {
                DstBuf::Bytes(ptr) => {
                    // SAFETY: each task owns disjoint `[raw_off..raw_off + raw_len)` inside the pre-allocated Vec.
                    let dst = unsafe { std::slice::from_raw_parts_mut((ptr as *mut u8).add(t.raw_off), t.raw_len) };
                    match t.mode {
                        CCZ_MODE_RAW => {
                            dst.copy_from_slice(src);
                            Ok(())
                        }
                        CCZ_MODE_LZ4 => lz4_decompress_block(src, dst),
                        CCZ_MODE_SHUFFLE4_LZ4 => {
                            let tmp = &mut scratch[..t.raw_len];
                            lz4_decompress_block(src, tmp).map(|()| unshuffle4_to_bytes(tmp, dst))
                        }
                        _ => Err(format!("CCZ1 unsupported byte-section mode {}", t.mode)),
                    }
                }
                DstBuf::U32(ptr) => {
                    let elem_off = t.raw_off / 4;
                    let elem_len = t.raw_len / 4;
                    // SAFETY: each task owns disjoint `[elem_off..elem_off + elem_len)` inside the pre-allocated Vec.
                    let dst = unsafe { std::slice::from_raw_parts_mut((ptr as *mut u32).add(elem_off), elem_len) };
                    match t.mode {
                        CCZ_MODE_RAW => {
                            le_bytes_to_u32_slice(src, dst);
                            Ok(())
                        }
                        CCZ_MODE_LZ4 => {
                            let tmp = &mut scratch[..t.raw_len];
                            lz4_decompress_block(src, tmp).map(|()| le_bytes_to_u32_slice(tmp, dst))
                        }
                        CCZ_MODE_SHUFFLE4_LZ4 => {
                            let tmp = &mut scratch[..t.raw_len];
                            lz4_decompress_block(src, tmp).map(|()| unshuffle4_to_u32(tmp, dst))
                        }
                        CCZ_MODE_DELTA4_SHUFFLE4_LZ4 => {
                            let tmp = &mut scratch[..t.raw_len];
                            lz4_decompress_block(src, tmp).map(|()| undelta4_unshuffle4_to_u32(tmp, dst))
                        }
                        _ => Err(format!("CCZ1 unsupported u32-section mode {}", t.mode)),
                    }
                }
            };
            if let Err(e) = res {
                failed.store(true, std::sync::atomic::Ordering::Relaxed);
                let mut g = first_err.lock().unwrap_or_else(|x| x.into_inner());
                if g.is_none() {
                    *g = Some(e);
                }
                break;
            }
        }
    };
    let pool = concorde_cpu::shared_pool();
    if n_tasks >= 4 && pool.threads() > 1 {
        pool.run_claimed(&work);
    } else {
        work(0);
    }
    if let Some(e) = first_err.into_inner().unwrap_or_else(|x| x.into_inner()) {
        return Err(e);
    }
    // SAFETY: all active sections had their full `[0..raw_bytes)` initialized with zero errors above.
    unsafe {
        tok_kind.set_len(secs[0].elem_cnt);
        tok_flags.set_len(secs[1].elem_cnt);
        tok_lo.set_len(n_tlo);
        tok_hi.set_len(n_thi);
        tok_aux.set_len(n_taux);
        src_base.set_len(secs[6].raw_bytes);
        src_ext.set_len(secs[7].raw_bytes);
        sym_lo.set_len(n_slo);
        sym_hi.set_len(n_shi);
        a_head.set_len(n_ah);
        a_parent.set_len(n_ap);
        a_size.set_len(n_as);
        a_tok_lo.set_len(n_atlo);
        a_tok_hi.set_len(n_athi);
        a_payload.set_len(n_apl);
        dead.set_len(secs[16].elem_cnt);
        hctx_bytes.set_len(secs[18].raw_bytes);
        hexpn_bytes.set_len(secs[19].raw_bytes);
        exps_bytes.set_len(secs[20].raw_bytes);
        expof_bytes.set_len(secs[21].raw_bytes);
        broot_bytes.set_len(secs[22].raw_bytes);
        if want_spliced {
            for i in 0..8 {
                sp_cols[i].set_len(secs[23 + i].elem_cnt);
            }
        }
        meta_bytes.set_len(secs[31].raw_bytes);
    }

    let (n_hctx, n_hexpn, n_exps, n_expof, n_broot) =
        (secs[18].elem_cnt, secs[19].elem_cnt, secs[20].elem_cnt, secs[21].elem_cnt, secs[22].elem_cnt);
    let mut hyg_ctx = Vec::new();
    let mut hyg_expn = Vec::new();
    let mut expansions = Vec::new();
    let mut exp_of = FxMap::default();
    let mut body_root = FxMap::default();
    let mut meta_res: Option<Result<DecodedMeta, String>> = None;
    {
        fn decode_u32_map(src: &[u8], n: usize) -> FxMap<u32, u32> {
            let mut m = FxMap::with_capacity_and_hasher(n.saturating_add(n >> 2), Default::default());
            for c in src.chunks_exact(8) {
                m.insert(le_u32(&c[0..4]), le_u32(&c[4..8]));
            }
            m
        }
        fn decode_pod_12<T: Copy>(src: &[u8], n: usize, decode_be: impl Fn(&[u8]) -> T) -> Vec<T> {
            let mut v = Vec::<T>::with_capacity(n);
            #[cfg(target_endian = "little")]
            {
                let _ = decode_be;
                // SAFETY: `T` is `#[repr(C)]` `(u32, u32, u32)` (12 bytes), `src.len() == n * 12`.
                unsafe {
                    std::ptr::copy_nonoverlapping(src.as_ptr(), v.as_mut_ptr().cast::<u8>(), src.len());
                    v.set_len(n);
                }
            }
            #[cfg(not(target_endian = "little"))]
            for c in src.chunks_exact(12) {
                v.push(decode_be(c));
            }
            v
        }
        let mut jobs: Vec<upload::Task<'_>> = Vec::with_capacity(6);
        jobs.push(Box::new(|| {
            let mut r = BinReader::new(&meta_bytes);
            meta_res = Some(decode_meta_section(&mut r, target, library));
        }));
        jobs.push(Box::new(|| {
            let mut v = Vec::with_capacity(n_exps);
            for c in exps_bytes.chunks_exact(36) {
                v.push(Exp {
                    node: le_u32(&c[0..4]),
                    macro_id: le_u32(&c[4..8]),
                    lo: le_u32(&c[8..12]),
                    hi: le_u32(&c[12..16]),
                    root: le_u32(&c[16..20]),
                    arm: le_u32(&c[20..24]),
                    ctx_base: le_u32(&c[24..28]),
                    args: (le_u32(&c[28..32]), le_u32(&c[32..36])),
                });
            }
            expansions = v;
        }));
        jobs.push(Box::new(|| exp_of = decode_u32_map(&expof_bytes, n_expof)));
        jobs.push(Box::new(|| body_root = decode_u32_map(&broot_bytes, n_broot)));
        jobs.push(Box::new(|| {
            hyg_ctx = decode_pod_12(&hctx_bytes, n_hctx, |c| CtxData {
                parent: le_u32(&c[0..4]),
                expn: le_u32(&c[4..8]),
                transp: le_u32(&c[8..12]),
            });
        }));
        jobs.push(Box::new(|| {
            hyg_expn = decode_pod_12(&hexpn_bytes, n_hexpn, |c| ExpnData {
                macro_id: le_u32(&c[0..4]),
                call_tok: le_u32(&c[4..8]),
                call_ctx: le_u32(&c[8..12]),
            });
        }));
        upload::par(jobs);
    }

    let meta = meta_res.expect("meta decoded")?;
    let ld = Loaded::from_meta(meta.loaded)?;
    let mut syms = Symbols::new(sym_lo, sym_hi);
    if need_sym_index {
        syms.prepare_over_slices_par(&src_base, &src_ext, concorde_cpu::shared_pool());
    }
    let toks = Toks {
        kind: tok_kind,
        flags: tok_flags,
        lo: PrefixCol::from(tok_lo),
        hi: PrefixCol::from(tok_hi),
        aux: tok_aux,
        ctx: tok_ctx,
    };
    let src = Source { base: PrefixCol::from(src_base), ext: src_ext };
    let arena = Arena {
        head: a_head,
        parent: a_parent,
        size: a_size,
        tok_lo: a_tok_lo,
        tok_hi: a_tok_hi,
        payload: a_payload,
    };
    let ex = Expander::from_snapshot_parts(ExpanderSnapshotParts {
        toks,
        src,
        syms,
        arena,
        dead,
        hyg: Hygiene { ctx: hyg_ctx, expn: hyg_expn },
        prog: meta.prog,
        macros: meta.macros,
        crates: meta.crates,
        names: meta.names,
        expansions,
        exp_of,
        diags: meta.diags,
        syntax_errors: meta.syntax_errors,
        formats: meta.formats,
        last_format: meta.last_format,
        inline_asms: meta.inline_asms,
        opts: meta.opts,
        deferred: meta.deferred,
        defer_stack: meta.defer_stack,
        materialized: meta.materialized,
        body_root,
        body_pending: meta.body_pending,
        files: meta.files,
        user_root: meta.user_root,
        lib_roots: meta.lib_roots,
        env_sealed: meta.env_sealed,
        by_name: meta.by_name,
        local_defs: meta.local_defs,
        exports: meta.exports,
        pending: meta.pending,
        derive_pending: meta.derive_pending,
        scanned: meta.scanned,
        linked: meta.linked,
        unlinked: meta.unlinked,
        n_loaded: meta.n_loaded,
        mod_root: meta.mod_root,
        attr_rule_names: meta.attr_rule_names,
        derive_rule_names: meta.derive_rule_names,
        attr_names_scanned: meta.attr_names_scanned,
        attr_pending: meta.attr_pending,
        item_epoch: meta.item_epoch,
        quiescent_epoch: meta.quiescent_epoch,
        uses: meta.uses,
    });
    let spliced_prefix = if want_spliced {
        meta.spliced_meta.and_then(|smeta| {
            let n = smeta.n as usize;
            sp_cols.iter().all(|c| c.len() == n).then_some(splice::SplicedPrefix { meta: smeta, cols: sp_cols })
        })
    } else {
        None
    };
    Ok((ld, meta.map, ex, spliced_prefix))
}

struct DecodedMeta {
    loaded: LoadedMeta,
    map: CrateMap,
    prog: Program,
    macros: Vec<MacroInfo>,
    crates: Vec<CrateInfo>,
    names: Names,
    diags: Vec<Diag>,
    syntax_errors: Vec<SyntaxError>,
    formats: Vec<FormatArgs>,
    last_format: Option<u32>,
    inline_asms: Vec<InlineAsm>,
    opts: ExpandOptions,
    deferred: Vec<Deferred>,
    defer_stack: Vec<u32>,
    materialized: FxMap<u32, (u32, u32)>,
    body_pending: Vec<u32>,
    files: Vec<FileMeta>,
    user_root: Option<(PathBuf, String)>,
    lib_roots: Vec<(PathBuf, String)>,
    env_sealed: Vec<u16>,
    by_name: FxMap<u32, Vec<u32>>,
    local_defs: FxMap<(u16, u32), Vec<u32>>,
    exports: FxMap<(u16, u32), u32>,
    pending: Vec<u32>,
    derive_pending: Vec<u32>,
    scanned: usize,
    linked: Vec<u32>,
    unlinked: Vec<u32>,
    n_loaded: usize,
    mod_root: FxMap<u32, u32>,
    attr_rule_names: FxSet<u32>,
    derive_rule_names: FxSet<u32>,
    attr_names_scanned: usize,
    attr_pending: Vec<u32>,
    item_epoch: u64,
    quiescent_epoch: u64,
    uses: SavedUses,
    spliced_meta: Option<splice::SplicedPrefixMeta>,
}

fn encode_meta_section(
    w: &mut BinWriter,
    ld: &Loaded,
    map: &CrateMap,
    ex: &Expander,
    spliced_meta: Option<&splice::SplicedPrefixMeta>,
) {
    // 1. Loaded metadata
    w.write_u64(ld.src_len as u64);
    w.write_u64(ld.n_tokens as u64);
    w.write_u64(ld.n_nodes as u64);
    w.write_vec(&ld.files, |w, f| {
        w.write_u16(f.crate_id);
        w.write_u8(match f.kind {
            FileKind::Root => 0,
            FileKind::Module => 1,
            FileKind::Include => 2,
        });
        w.write_u32(f.module);
        w.write_u32(f.includer);
        w.write_u16(f.level);
        w.write_path(&f.path);
    });
    for s in [&ld.file_start, &ld.file_tok, &ld.file_node, &ld.file_err] {
        w.write_u32_slice(s);
    }
    w.write_vec(&ld.crates, |w, c| {
        w.write_str(&c.name);
        w.write_u16(c.edition);
        w.write_u8(u8::from(c.user));
        w.write_u32(c.root_file);
        w.write_u32(c.root_module);
        w.write_vec(&c.deps, |w, (dn, dc)| {
            w.write_str(dn);
            w.write_u16(*dc);
        });
        w.write_vec(&c.env, |w, (ek, ev)| {
            w.write_str(ek);
            w.write_str(ev);
        });
        w.write_vec(&c.cfgs, |w, cf| w.write_str(cf));
    });
    w.write_vec(&ld.modules, |w, m| {
        w.write_u16(m.crate_id);
        for v in [m.parent, m.name, m.decl_file, m.decl_node, m.decl_tok, m.body_file] {
            w.write_u32(v);
        }
        w.write_u8(m.flags);
    });
    w.write_vec(&ld.branches, |w, b| {
        w.write_u32(b.call_node);
        w.write_u32(b.tok_lo);
        w.write_u32(b.tok_hi);
    });
    w.write_vec(&ld.data, |w, df| {
        w.write_path(&df.path);
        w.write_u32(df.includer);
        w.write_bytes(&df.bytes);
    });
    w.write_vec(&ld.diags, |w, d| {
        w.write_u32(d.file);
        w.write_u32(d.token);
        w.write_str(&d.message);
    });
    w.write_vec(&ld.missing_mods, |w, (m, msg)| {
        w.write_u32(*m);
        w.write_str(msg);
    });

    // 2. CrateMap
    w.write_u32_slice(&map.to_ex);
    w.write_u32_slice(&map.to_load);

    // 3. Expander tables (`hyg.ctx`, `hyg.expn`, `expansions`, `exp_of`, `body_root` live in bulk sections 18..23)
    w.write_u32x4_slice(&ex.prog.code);
    w.write_u32x4_slice(&ex.prog.arms);
    w.write_u32_slice(&ex.prog.meta);
    w.write_u32x4_slice(&ex.prog.macros);

    w.write_vec(&ex.macros, |w, m| {
        w.write_u32(m.name);
        w.write_u16(m.crate_id);
        w.write_u32(m.def_node);
        w.write_u8(u8::from(m.exported) | (u8::from(m.opaque) << 1) | (u8::from(m.local_inner_macros) << 2));
        for v in [m.builtin, m.attr, m.derive] {
            w.write_u32(v);
        }
    });
    w.write_vec(&ex.crates, |w, c| {
        w.write_str(&c.name);
        w.write_u16(c.edition);
        w.write_u32(c.root);
        let mut cfgs: Vec<&str> = c.cfg.set.iter().map(String::as_str).collect();
        cfgs.sort_unstable();
        w.write_vec(&cfgs, |w, cf| w.write_str(cf));
        w.write_vec(&c.env, |w, (ek, ev)| {
            w.write_str(ek);
            w.write_str(ev);
        });
        w.write_vec(&c.deps, |w, (dn, dc)| {
            w.write_str(dn);
            w.write_u16(*dc);
        });
    });
    let n = &ex.names;
    for v in [n.cfg, n.cfg_attr, n.derive, n.derive_const, n.macro_use, n.macro_export, n.builtin_macro, n.path, n.doc, n.bench] {
        w.write_u32(v);
    }
    w.write_vec(&ex.diags, |w, d| {
        w.write_u32(d.node);
        w.write_str(&d.msg);
    });
    w.write_vec(&ex.syntax_errors, |w, e| {
        w.write_u32(e.token);
        w.write_u32(e.call);
        w.write_str(&e.message);
    });
    w.write_vec(&ex.formats, encode_format_args);
    let priv_st = ex.private_state();
    match priv_st.last_format {
        Some(v) => {
            w.write_u8(1);
            w.write_u32(v);
        }
        None => w.write_u8(0),
    }
    let write_reg_class = |w: &mut BinWriter, c: AsmRegClass| {
        w.write_u8(match c {
            AsmRegClass::Reg => 0,
            AsmRegClass::Vreg => 1,
        });
    };
    w.write_vec(&ex.inline_asms, |w, a| {
        w.write_u32_slice(&a.insns);
        w.write_vec(&a.inputs, |w, inp| {
            write_reg_class(w, inp.class);
            w.write_u8(inp.reg);
        });
        w.write_vec(&a.outputs, |w, outp| {
            write_reg_class(w, outp.class);
            w.write_u8(outp.reg);
            w.write_u8(u8::from(outp.discard));
        });
        w.write_u8(u8::from(a.noreturn));
    });
    w.write_u8(
        u8::from(ex.opts.defer_bodies)
            | (u8::from(ex.opts.depth_first) << 1)
            | (u8::from(ex.opts.target_x86_64) << 2),
    );
    w.write_vec(&ex.deferred, |w, d| {
        w.write_u32(d.exp);
        w.write_u32(d.tok);
        match d.kind {
            DeferKind::Rules { pc, n, depth, stack } => {
                w.write_u8(0);
                for v in [pc, n, depth, stack] {
                    w.write_u32(v);
                }
            }
            DeferKind::Derive { item, list_idx } => {
                w.write_u8(1);
                w.write_u32(item);
                w.write_u32(list_idx);
            }
        }
    });
    w.write_u32_slice(priv_st.defer_stack);
    let mut mat: Vec<(u32, (u32, u32))> = priv_st.materialized.iter().map(|(&k, &v)| (k, v)).collect();
    mat.sort_unstable_by_key(|x| x.0);
    w.write_vec(&mat, |w, &(k, (a, b))| {
        w.write_u32(k);
        w.write_u32(a);
        w.write_u32(b);
    });
    w.write_u32_slice(priv_st.body_pending);
    w.write_vec(&ex.files, |w, f| {
        w.write_path(&f.path);
        w.write_u32(f.start);
    });
    match &ex.user_root {
        Some((p, g)) => {
            w.write_u8(1);
            w.write_path(p);
            w.write_str(g);
        }
        None => w.write_u8(0),
    }
    w.write_vec(&ex.lib_roots, |w, (p, g)| {
        w.write_path(p);
        w.write_str(g);
    });
    w.write_u16_slice(&ex.env_sealed);

    // Macro lookup maps (sorted for 100% deterministic binary output).
    let mut bn: Vec<(u32, &Vec<u32>)> = priv_st.by_name.iter().map(|(&k, v)| (k, v)).collect();
    bn.sort_unstable_by_key(|x| x.0);
    w.write_vec(&bn, |w, &(k, v)| {
        w.write_u32(k);
        w.write_u32_slice(v);
    });
    let mut ld_m: Vec<((u16, u32), &Vec<u32>)> = priv_st.local_defs.iter().map(|(&k, v)| (k, v)).collect();
    ld_m.sort_unstable_by_key(|x| x.0);
    w.write_vec(&ld_m, |w, &((c, n), v)| {
        w.write_u16(c);
        w.write_u32(n);
        w.write_u32_slice(v);
    });
    let mut exp_m: Vec<((u16, u32), u32)> = priv_st.exports.iter().map(|(&k, &v)| (k, v)).collect();
    exp_m.sort_unstable_by_key(|x| x.0);
    w.write_vec(&exp_m, |w, &((c, n), v)| {
        w.write_u16(c);
        w.write_u32(n);
        w.write_u32(v);
    });
    w.write_u32_slice(priv_st.pending);
    w.write_u32_slice(priv_st.derive_pending);
    w.write_u64(priv_st.scanned as u64);
    w.write_u32_slice(priv_st.linked);
    w.write_u32_slice(priv_st.unlinked);
    w.write_u64(priv_st.n_loaded as u64);
    write_sorted_u32_map(w, &ex.mod_root);
    write_sorted_u32_set(w, priv_st.attr_rule_names);
    write_sorted_u32_set(w, priv_st.derive_rule_names);
    w.write_u64(priv_st.attr_names_scanned as u64);
    w.write_u32_slice(priv_st.attr_pending);
    w.write_u64(priv_st.item_epoch);
    w.write_u64(priv_st.quiescent_epoch);
    let uses = ex.saved_uses();
    for part in [&uses.nodes, &uses.ends, &uses.aliases, &uses.anchors] {
        w.write_u32_slice(part);
    }
    match spliced_meta {
        Some(sm) => {
            w.write_u8(1);
            for v in [
                sm.prefix_ex_crates,
                sm.prefix_arena_len,
                sm.prefix_expansions_len,
                sm.prefix_macros_len,
                sm.prefix_mod_root_len,
                sm.prefix_body_root_len,
                sm.n,
            ] {
                w.write_u32(v);
            }
            for v in [
                sm.n_dead_dropped,
                sm.cfg_attr.seen,
                sm.cfg_attr.applied,
                sm.cfg_attr.dropped,
                sm.cfg_attr.extra,
            ] {
                w.write_u64(v as u64);
            }
            w.write_u8(u8::from(sm.bodies));
            w.write_u64(sm.head_cap as u64);
            w.write_u32_pairs(&sm.range);
            w.write_u32_slice(&sm.root);
            w.write_u32_pairs(&sm.files);
            w.write_vec(&sm.mod_files, |w, mf| {
                w.write_u32(mf.decl_node);
                w.write_u32(mf.file_node);
            });
            w.write_u32_slice(&sm.body_leaves);
            w.write_u32_slice(&sm.head_leaves);
            w.write_u32_pairs(&sm.opaque_defs);
            w.write_u32_slice(&sm.local_rules);
            w.write_u32_pairs(&sm.local_rules_defs);
        }
        None => w.write_u8(0),
    }
}

fn decode_meta_section(r: &mut BinReader<'_>, target: TargetSpec, library: &Path) -> Result<DecodedMeta, String> {
    let (src_len, n_tokens, n_nodes) = (r.read_u64()? as usize, r.read_u64()? as usize, r.read_u64()? as usize);
    let ld_files = r.read_vec(|r| {
        let crate_id = r.read_u16()?;
        let kind = match r.read_u8()? {
            0 => FileKind::Root,
            1 => FileKind::Module,
            2 => FileKind::Include,
            k => return Err(format!("invalid FileKind {k}")),
        };
        Ok(FileRow {
            crate_id,
            kind,
            module: r.read_u32()?,
            includer: r.read_u32()?,
            level: r.read_u16()?,
            path: r.read_path()?,
        })
    })?;
    let (file_start, file_tok, file_node, file_err) =
        (r.read_u32_vec()?, r.read_u32_vec()?, r.read_u32_vec()?, r.read_u32_vec()?);
    let ld_crates = r.read_vec(|r| {
        Ok(CrateRow {
            name: r.read_str()?,
            edition: r.read_u16()?,
            user: r.read_u8()? != 0,
            root_file: r.read_u32()?,
            root_module: r.read_u32()?,
            deps: r.read_vec(|r| Ok((r.read_str()?, r.read_u16()?)))?,
            env: r.read_vec(|r| Ok((r.read_str()?, r.read_str()?)))?,
            cfgs: r.read_vec(BinReader::read_str)?,
        })
    })?;
    let n_mods = r.read_u32()? as usize;
    let modules = r
        .take(n_mods.checked_mul(27).ok_or("modules overflow")?)?
        .chunks_exact(27)
        .map(|c| ModuleRow {
            crate_id: le_u16(&c[0..2]),
            parent: le_u32(&c[2..6]),
            name: le_u32(&c[6..10]),
            decl_file: le_u32(&c[10..14]),
            decl_node: le_u32(&c[14..18]),
            decl_tok: le_u32(&c[18..22]),
            body_file: le_u32(&c[22..26]),
            flags: c[26],
        })
        .collect();
    let n_branches = r.read_u32()? as usize;
    let branches = r
        .take(n_branches.checked_mul(12).ok_or("branches overflow")?)?
        .chunks_exact(12)
        .map(|c| BranchRow { call_node: le_u32(&c[0..4]), tok_lo: le_u32(&c[4..8]), tok_hi: le_u32(&c[8..12]) })
        .collect();
    let data = r.read_vec(|r| Ok(DataFile { path: r.read_path()?, includer: r.read_u32()?, bytes: r.read_bytes()? }))?;
    let ld_diags = r.read_vec(|r| Ok(LoadDiag { file: r.read_u32()?, token: r.read_u32()?, message: r.read_str()? }))?;
    let missing_mods = r.read_vec(|r| Ok((r.read_u32()?, r.read_str()?)))?;

    let loaded = LoadedMeta {
        library: library.to_path_buf(),
        target,
        src_len,
        n_tokens,
        n_nodes,
        files: ld_files,
        file_start,
        file_tok,
        file_node,
        file_err,
        crates: ld_crates,
        modules,
        branches,
        data,
        diags: ld_diags,
        missing_mods,
    };

    let map = CrateMap { to_ex: r.read_u32_vec()?, to_load: r.read_u32_vec()? };
    let prog = Program {
        code: r.read_u32x4_vec()?,
        arms: r.read_u32x4_vec()?,
        meta: r.read_u32_vec()?,
        macros: r.read_u32x4_vec()?,
    };
    let n_macros = r.read_u32()? as usize;
    let macros = r
        .take(n_macros.checked_mul(23).ok_or("macros overflow")?)?
        .chunks_exact(23)
        .map(|c| {
            let fl = c[10];
            MacroInfo {
                name: le_u32(&c[0..4]),
                crate_id: le_u16(&c[4..6]),
                def_node: le_u32(&c[6..10]),
                exported: fl & 1 != 0,
                local_inner_macros: fl & 4 != 0,
                builtin: le_u32(&c[11..15]),
                opaque: fl & 2 != 0,
                attr: le_u32(&c[15..19]),
                derive: le_u32(&c[19..23]),
            }
        })
        .collect();
    let crates = r.read_vec(|r| {
        let (name, edition, root) = (r.read_str()?, r.read_u16()?, r.read_u32()?);
        let n_cfgs = r.read_u32()? as usize;
        let mut cfg_set = FxSet::with_capacity_and_hasher(n_cfgs, Default::default());
        for _ in 0..n_cfgs {
            cfg_set.insert(r.read_str()?);
        }
        Ok(CrateInfo {
            name,
            edition,
            root,
            cfg: CfgSet { set: cfg_set },
            env: r.read_vec(|r| Ok((r.read_str()?, r.read_str()?)))?,
            deps: r.read_vec(|r| Ok((r.read_str()?, r.read_u16()?)))?,
        })
    })?;
    let names = Names {
        cfg: r.read_u32()?,
        cfg_attr: r.read_u32()?,
        derive: r.read_u32()?,
        derive_const: r.read_u32()?,
        macro_use: r.read_u32()?,
        macro_export: r.read_u32()?,
        builtin_macro: r.read_u32()?,
        path: r.read_u32()?,
        doc: r.read_u32()?,
        bench: r.read_u32()?,
    };
    let diags = r.read_vec(|r| Ok(Diag { node: r.read_u32()?, msg: r.read_str()? }))?;
    let syntax_errors =
        r.read_vec(|r| Ok(SyntaxError { token: r.read_u32()?, call: r.read_u32()?, message: r.read_str()? }))?;
    let formats = r.read_vec(decode_format_args)?;
    let last_format = if r.read_u8()? != 0 { Some(r.read_u32()?) } else { None };
    let read_reg_class = |r: &mut BinReader<'_>| match r.read_u8()? {
        0 => Ok(AsmRegClass::Reg),
        1 => Ok(AsmRegClass::Vreg),
        c => Err(format!("invalid AsmRegClass {c}")),
    };
    let inline_asms = r.read_vec(|r| {
        Ok(InlineAsm {
            insns: r.read_u32_vec()?,
            inputs: r.read_vec(|r| Ok(AsmIn { class: read_reg_class(r)?, reg: r.read_u8()? }))?,
            outputs: r.read_vec(|r| {
                Ok(AsmOut { class: read_reg_class(r)?, reg: r.read_u8()?, discard: r.read_u8()? != 0 })
            })?,
            noreturn: r.read_u8()? != 0,
        })
    })?;
    let ofl = r.read_u8()?;
    let opts = ExpandOptions {
        defer_bodies: ofl & 1 != 0,
        depth_first: ofl & 2 != 0,
        target_x86_64: ofl & 4 != 0,
    };
    let deferred = r.read_vec(|r| {
        let (exp, tok) = (r.read_u32()?, r.read_u32()?);
        let kind = match r.read_u8()? {
            0 => DeferKind::Rules { pc: r.read_u32()?, n: r.read_u32()?, depth: r.read_u32()?, stack: r.read_u32()? },
            1 => DeferKind::Derive { item: r.read_u32()?, list_idx: r.read_u32()? },
            k => return Err(format!("invalid DeferKind {k}")),
        };
        Ok(Deferred { exp, tok, kind })
    })?;
    let defer_stack = r.read_u32_vec()?;
    let n_mat = r.read_u32()? as usize;
    let mut materialized = FxMap::with_capacity_and_hasher(n_mat, Default::default());
    for c in r.take(n_mat.checked_mul(12).ok_or("materialized overflow")?)?.chunks_exact(12) {
        materialized.insert(le_u32(&c[0..4]), (le_u32(&c[4..8]), le_u32(&c[8..12])));
    }
    let body_pending = r.read_u32_vec()?;
    let files = r.read_vec(|r| Ok(FileMeta { path: r.read_path()?, start: r.read_u32()? }))?;
    let user_root = if r.read_u8()? != 0 { Some((r.read_path()?, r.read_str()?)) } else { None };
    let lib_roots = r.read_vec(|r| Ok((r.read_path()?, r.read_str()?)))?;
    let env_sealed = r.read_u16_vec()?;

    let n_bn = r.read_u32()? as usize;
    let mut by_name = FxMap::with_capacity_and_hasher(n_bn, Default::default());
    for _ in 0..n_bn {
        by_name.insert(r.read_u32()?, r.read_u32_vec()?);
    }
    let n_ldm = r.read_u32()? as usize;
    let mut local_defs = FxMap::with_capacity_and_hasher(n_ldm, Default::default());
    for _ in 0..n_ldm {
        local_defs.insert((r.read_u16()?, r.read_u32()?), r.read_u32_vec()?);
    }
    let n_expm = r.read_u32()? as usize;
    let mut exports = FxMap::with_capacity_and_hasher(n_expm, Default::default());
    for c in r.take(n_expm.checked_mul(10).ok_or("exports overflow")?)?.chunks_exact(10) {
        exports.insert((le_u16(&c[0..2]), le_u32(&c[2..6])), le_u32(&c[6..10]));
    }
    let (pending, derive_pending, scanned) = (r.read_u32_vec()?, r.read_u32_vec()?, r.read_u64()? as usize);
    let (linked, unlinked, n_loaded) = (r.read_u32_vec()?, r.read_u32_vec()?, r.read_u64()? as usize);
    let (mod_root, attr_rule_names, derive_rule_names) = (read_u32_map(r)?, read_u32_set(r)?, read_u32_set(r)?);
    let (attr_names_scanned, attr_pending) = (r.read_u64()? as usize, r.read_u32_vec()?);
    let (item_epoch, quiescent_epoch) = (r.read_u64()?, r.read_u64()?);
    let uses = SavedUses {
        nodes: r.read_u32_vec()?,
        ends: r.read_u32_vec()?,
        aliases: r.read_u32_vec()?,
        anchors: r.read_u32_vec()?,
    };
    let spliced_meta = if r.read_u8()? != 0 {
        Some(splice::SplicedPrefixMeta {
            prefix_ex_crates: r.read_u32()?,
            prefix_arena_len: r.read_u32()?,
            prefix_expansions_len: r.read_u32()?,
            prefix_macros_len: r.read_u32()?,
            prefix_mod_root_len: r.read_u32()?,
            prefix_body_root_len: r.read_u32()?,
            n: r.read_u32()?,
            n_dead_dropped: r.read_u64()? as usize,
            cfg_attr: crate::cfgattr::CfgAttrStats {
                seen: r.read_u64()? as usize,
                applied: r.read_u64()? as usize,
                dropped: r.read_u64()? as usize,
                extra: r.read_u64()? as usize,
            },
            bodies: r.read_u8()? != 0,
            head_cap: r.read_u64()? as usize,
            range: r.read_u32_pairs()?,
            root: r.read_u32_vec()?,
            files: r.read_u32_pairs()?,
            mod_files: r
                .read_u32_pairs()?
                .into_iter()
                .map(|(decl_node, file_node)| concorde_resolve::ModFile { decl_node, file_node })
                .collect(),
            body_leaves: r.read_u32_vec()?,
            head_leaves: r.read_u32_vec()?,
            opaque_defs: r.read_u32_pairs()?,
            local_rules: r.read_u32_vec()?,
            local_rules_defs: r.read_u32_pairs()?,
        })
    } else {
        None
    };

    Ok(DecodedMeta {
        loaded,
        map,
        prog,
        macros,
        crates,
        names,
        diags,
        syntax_errors,
        formats,
        last_format,
        inline_asms,
        opts,
        deferred,
        defer_stack,
        materialized,
        body_pending,
        files,
        user_root,
        lib_roots,
        env_sealed,
        by_name,
        local_defs,
        exports,
        pending,
        derive_pending,
        scanned,
        linked,
        unlinked,
        n_loaded,
        mod_root,
        attr_rule_names,
        derive_rule_names,
        attr_names_scanned,
        attr_pending,
        item_epoch,
        quiescent_epoch,
        uses,
        spliced_meta,
    })
}

fn write_sorted_u32_map(w: &mut BinWriter, m: &FxMap<u32, u32>) {
    let mut v: Vec<(u32, u32)> = m.iter().map(|(&k, &val)| (k, val)).collect();
    v.sort_unstable_by_key(|x| x.0);
    w.write_u32(v.len() as u32);
    for (k, val) in v {
        w.write_u32(k);
        w.write_u32(val);
    }
}

#[inline]
fn le_u16(b: &[u8]) -> u16 {
    u16::from_le_bytes(b.try_into().unwrap())
}

#[inline]
fn le_u32(b: &[u8]) -> u32 {
    u32::from_le_bytes(b.try_into().unwrap())
}

fn read_u32_map(r: &mut BinReader<'_>) -> Result<FxMap<u32, u32>, String> {
    let n = r.read_u32()? as usize;
    let bytes = r.take(n.checked_mul(8).ok_or("u32 map overflow")?)?;
    let mut m = FxMap::with_capacity_and_hasher(n, Default::default());
    for c in bytes.chunks_exact(8) {
        m.insert(le_u32(&c[0..4]), le_u32(&c[4..8]));
    }
    Ok(m)
}

fn write_sorted_u32_set(w: &mut BinWriter, s: &FxSet<u32>) {
    let mut v: Vec<u32> = s.iter().copied().collect();
    v.sort_unstable();
    w.write_u32_slice(&v);
}

fn read_u32_set(r: &mut BinReader<'_>) -> Result<FxSet<u32>, String> {
    let v = r.read_u32_vec()?;
    let mut s = FxSet::with_capacity_and_hasher(v.len(), Default::default());
    s.extend(v);
    Ok(s)
}

fn encode_count(w: &mut BinWriter, c: Count) {
    match c {
        Count::None => w.write_u8(0),
        Count::Lit(v) => {
            w.write_u8(1);
            w.write_u32(v);
        }
        Count::Arg(v) => {
            w.write_u8(2);
            w.write_u32(v);
        }
    }
}

fn decode_count(r: &mut BinReader<'_>) -> Result<Count, String> {
    match r.read_u8()? {
        0 => Ok(Count::None),
        1 => Ok(Count::Lit(r.read_u32()?)),
        2 => Ok(Count::Arg(r.read_u32()?)),
        k => Err(format!("invalid format Count tag {k}")),
    }
}

fn encode_format_args(w: &mut BinWriter, f: &FormatArgs) {
    w.write_u32(f.n_args);
    w.write_u32(f.pieces.len() as u32);
    for p in &f.pieces {
        match p {
            Piece::Lit(s) => {
                w.write_u8(0);
                w.write_str(s);
            }
            Piece::Arg(ph) => {
                w.write_u8(1);
                w.write_u32(ph.arg);
                w.write_u8(match ph.trait_ {
                    FmtTrait::Display => 0,
                    FmtTrait::Debug => 1,
                    FmtTrait::LowerExp => 2,
                    FmtTrait::UpperExp => 3,
                    FmtTrait::Octal => 4,
                    FmtTrait::Pointer => 5,
                    FmtTrait::Binary => 6,
                    FmtTrait::LowerHex => 7,
                    FmtTrait::UpperHex => 8,
                });
                w.write_u32(ph.fill as u32);
                w.write_u8(ph.align);
                w.write_u32(ph.flags);
                encode_count(w, ph.width);
                encode_count(w, ph.precision);
            }
        }
    }
}

fn decode_format_args(r: &mut BinReader<'_>) -> Result<FormatArgs, String> {
    let n_args = r.read_u32()?;
    let n_pieces = r.read_u32()? as usize;
    let mut pieces = Vec::with_capacity(n_pieces);
    for _ in 0..n_pieces {
        match r.read_u8()? {
            0 => pieces.push(Piece::Lit(r.read_str()?)),
            1 => {
                let arg = r.read_u32()?;
                let trait_ = match r.read_u8()? {
                    0 => FmtTrait::Display,
                    1 => FmtTrait::Debug,
                    2 => FmtTrait::LowerExp,
                    3 => FmtTrait::UpperExp,
                    4 => FmtTrait::Octal,
                    5 => FmtTrait::Pointer,
                    6 => FmtTrait::Binary,
                    7 => FmtTrait::LowerHex,
                    8 => FmtTrait::UpperHex,
                    t => return Err(format!("invalid FmtTrait {t}")),
                };
                let fill_u = r.read_u32()?;
                let fill = char::from_u32(fill_u).ok_or_else(|| format!("invalid format fill char {fill_u}"))?;
                let align = r.read_u8()?;
                let flags = r.read_u32()?;
                let width = decode_count(r)?;
                let precision = decode_count(r)?;
                pieces.push(Piece::Arg(Placeholder { arg, trait_, fill, align, flags, width, precision }));
            }
            k => return Err(format!("invalid format Piece tag {k}")),
        }
    }
    Ok(FormatArgs { pieces, n_args })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wave105_chunked_decode_copy_jobs_exact_across_4mib_boundary() {
        // Exercise both > 4 MiB multi-chunk splits (2+ chunks + odd remainder) and empty/tiny slices.
        let n_bytes = DECODE_COPY_CHUNK + 137;
        let src_u8: Vec<u8> = (0..n_bytes).map(|i| ((i * 31 + 7) & 0xFF) as u8).collect();
        let n_u32 = (DECODE_COPY_CHUNK / 4) + 53;
        let expected_u32: Vec<u32> = (0..n_u32).map(|i| (i as u32).wrapping_mul(0x9e37_79b9) ^ 0xa5a5_5a5a).collect();
        let mut src_u32_bytes = Vec::with_capacity(n_u32 * 4);
        for &v in &expected_u32 {
            src_u32_bytes.extend_from_slice(&v.to_le_bytes());
        }

        let mut dst_u8 = Vec::with_capacity(n_bytes + 64);
        let mut dst_u32 = Vec::with_capacity(n_u32 + 64);
        let mut dst_empty_u8 = Vec::with_capacity(8);
        let mut dst_empty_u32 = Vec::with_capacity(8);
        {
            let mut jobs: Vec<upload::Task<'_>> = Vec::new();
            push_u8_copy_jobs(&mut jobs, &mut dst_u8, &src_u8);
            push_u32_copy_jobs(&mut jobs, &mut dst_u32, &src_u32_bytes, n_u32);
            push_u8_copy_jobs(&mut jobs, &mut dst_empty_u8, &[]);
            push_u32_copy_jobs(&mut jobs, &mut dst_empty_u32, &[], 0);
            assert!(jobs.len() >= 4, "expected >= 4 chunked tasks across >4 MiB buffers, got {}", jobs.len());
            upload::par(jobs);
        }
        unsafe {
            dst_u8.set_len(n_bytes);
            dst_u32.set_len(n_u32);
        }
        assert_eq!(dst_u8, src_u8);
        assert_eq!(dst_u32, expected_u32);
        assert!(dst_empty_u8.is_empty());
        assert!(dst_empty_u32.is_empty());
    }

    #[test]
    fn wave120_neon_rebase_u64_chunks_and_std_tier_header_roundtrip() {
        // 1. Verify NEON `extend_add_u32` and `extend_add_parent_u32` across all lengths `0..=67`.
        for len in 0..=67usize {
            let src: Vec<u32> =
                (0..len as u32).map(|i| if i % 5 == 0 { NONE } else { i.wrapping_mul(1_000_003) }).collect();
            let mut got_a = vec![77u32];
            extend_add_u32(&mut got_a, &src, 12_345);
            let mut exp_a = vec![77u32];
            exp_a.extend(src.iter().map(|&x| x.wrapping_add(12_345)));
            assert_eq!(got_a, exp_a, "extend_add_u32 len={len}");

            let mut got_p = vec![88u32];
            extend_add_parent_u32(&mut got_p, &src, 54_321);
            let mut exp_p = vec![88u32];
            exp_p.extend(src.iter().map(|&p| if p == NONE { NONE } else { p.wrapping_add(54_321) }));
            assert_eq!(got_p, exp_p, "extend_add_parent_u32 len={len}");
        }

        // 2. Verify chunked `push_u64_copy_jobs` across > 4 MiB boundary.
        let n_u64 = (DECODE_COPY_CHUNK / 8) + 19;
        let expected_u64: Vec<u64> =
            (0..n_u64 as u64).map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0xDEAD_BEEF_CAFE_BABE).collect();
        let mut src_bytes = Vec::with_capacity(n_u64 * 8);
        for &v in &expected_u64 {
            src_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let mut dst_u64 = Vec::with_capacity(n_u64);
        {
            let mut jobs: Vec<upload::Task<'_>> = Vec::new();
            push_u64_copy_jobs(&mut jobs, &mut dst_u64, &src_bytes, n_u64);
            assert!(jobs.len() >= 2);
            upload::par(jobs);
        }
        unsafe { dst_u64.set_len(n_u64) };
        assert_eq!(dst_u64, expected_u64);

        // 3. Verify `SnapshotHeader::std_tier` encodes & decodes cleanly for all 3 tiers.
        for tier in [StdTier::CoreOnly, StdTier::CoreAlloc, StdTier::FullStd] {
            let hdr = SnapshotHeader {
                schema_version: SNAPSHOT_SCHEMA_VERSION,
                target: TargetSpec::HOST,
                library: PathBuf::from("/tmp/lib"),
                has_std: true,
                std_tier: tier,
                bodies: true,
                lazy_std_bodies: true,
                test: false,
                proc_macro: false,
                lazy: false,
                prefix_lib_count: 0,
                rounds: 1,
                prefix_arena_len: 100,
                prefix_ex_crates: 2,
                crates: vec![],
            };
            let mut w = BinWriter::with_capacity(256);
            encode_header(&mut w, &hdr);
            let mut r = BinReader::new(&w.buf);
            let dec = decode_header(&mut r).expect("decode_header");
            assert_eq!(dec.std_tier, tier);
            assert_eq!(dec, hdr);
        }
    }

    #[test]
    fn wave121_ctx_zero_prefix_and_repr_c_hygiene_roundtrip() {
        let n_zero = 50_000usize;
        let n_suffix = 137usize;
        let n_tok = n_zero + n_suffix;
        let mut ctx_col = vec![0u32; n_tok];
        for i in 0..n_suffix {
            ctx_col[n_zero + i] = (i as u32) + 1;
        }
        let toks = Toks {
            kind: vec![1u8; n_tok],
            flags: vec![0u8; n_tok],
            lo: (0..n_tok as u32).collect(),
            hi: (1..=n_tok as u32).collect(),
            aux: vec![0u32; n_tok],
            ctx: ctx_col.clone(),
        };
        let mut ex = Expander::new(concorde_expand::driver::ExpandInput {
            toks,
            src: Source::new(vec![b'a'; 64]),
            syms: Symbols::new(vec![], vec![]),
            arena: Arena {
                head: vec![k::FILE as u32],
                parent: vec![NONE],
                size: vec![1],
                tok_lo: vec![0],
                tok_hi: vec![n_tok as u32],
                payload: vec![0],
            },
            crates: vec![],
        });
        ex.hyg.ctx.push(CtxData { parent: 0, expn: 0, transp: 1 });
        ex.hyg.ctx.push(CtxData { parent: 1, expn: 1, transp: 2 });
        ex.hyg.expn.push(ExpnData { macro_id: 7, call_tok: 42, call_ctx: 0 });
        ex.hyg.expn.push(ExpnData { macro_id: 9, call_tok: 99, call_ctx: 1 });

        let meta_loaded = LoadedMeta {
            library: PathBuf::from("/tmp/lib"),
            target: TargetSpec::HOST,
            src_len: 64,
            n_tokens: n_tok,
            n_nodes: 1,
            files: vec![],
            file_start: vec![0],
            file_tok: vec![0],
            file_node: vec![],
            file_err: vec![],
            crates: vec![],
            modules: vec![],
            branches: vec![],
            data: vec![],
            diags: vec![],
            missing_mods: vec![],
        };
        let ld = Loaded::from_meta(meta_loaded).expect("from_meta");
        let map = CrateMap { to_ex: vec![], to_load: vec![] };
        let mut meta_w = BinWriter::with_capacity(1024);
        encode_meta_section(&mut meta_w, &ld, &map, &ex, None);
        let payload = encode_payload_with_meta(&ex, None, &meta_w.buf);
        // Leading 50,000 zero `ctx` words (200 KiB) must be elided from the serialized payload.
        let unelided_tok_bytes = n_tok * (1 + 1 + 4 * 4);
        assert!(
            payload.len() + (n_zero * 4) / 2 < unelided_tok_bytes + meta_w.buf.len() + 4096,
            "expected zero-prefix elision to shrink payload, got {} bytes",
            payload.len()
        );
        let plen = payload.len();
        let backing = Backing::Owned(std::sync::Arc::new(payload));
        let (_, _, mut dec_ex, dec_sp) =
            decode_payload(&backing, 0..plen, TargetSpec::HOST, Path::new("/tmp/lib"), ExtraHeadroom::Small, false)
                .expect("decode_payload");
        assert!(dec_sp.is_none());
        assert_eq!(dec_ex.toks.ctx, ctx_col);
        assert_eq!(dec_ex.toks.lo, ex.toks.lo);
        assert_eq!(dec_ex.toks.hi, ex.toks.hi);
        assert_eq!(dec_ex.hyg.ctx, ex.hyg.ctx);
        assert_eq!(dec_ex.hyg.expn, ex.hyg.expn);
        assert_eq!(dec_ex.toks.lo.len(), n_tok);
        assert_eq!(dec_ex.toks.hi.len(), n_tok);
        // Verify appending a new symbol after CCZ1 restore works cleanly.
        let id = dec_ex.syms.intern(&mut dec_ex.src, b"wave122_post_snapshot_sym");
        assert_eq!(dec_ex.syms.peek(&dec_ex.src, b"wave122_post_snapshot_sym"), Some(id));
    }

    #[test]
    fn wave136_ccz1_compaction_roundtrip_ratio_and_corruption_rejection() {
        let n_tok = 100_000usize;
        let n_node = 70_000usize;
        let n_sp = 65_000usize;
        // Build realistic repetitive Rust-like source (~600 KiB across multiple 256 KiB blocks).
        let snippet = b"pub fn compute_step(acc: u32, idx: u32) -> u32 { acc.wrapping_add(idx ^ 0x5a) }\n";
        let mut src_bytes = Vec::with_capacity(620_000);
        while src_bytes.len() < 600_000 {
            src_bytes.extend_from_slice(snippet);
        }
        let mut src = Source::new(src_bytes);
        let mut syms = Symbols::new(vec![], vec![]);
        let mut expected_syms: Vec<(Vec<u8>, u32)> = Vec::with_capacity(2_000);
        for i in 0..2_000u32 {
            let name = format!("w136_ident_{i:04}");
            let id = syms.intern(&mut src, name.as_bytes());
            expected_syms.push((name.into_bytes(), id));
        }

        let mut tok_kind = Vec::with_capacity(n_tok);
        let mut tok_flags = Vec::with_capacity(n_tok);
        let mut tok_lo = Vec::with_capacity(n_tok);
        let mut tok_hi = Vec::with_capacity(n_tok);
        let mut tok_aux = Vec::with_capacity(n_tok);
        let mut tok_ctx = vec![0u32; n_tok];
        let mut cursor = 0u32;
        for i in 0..n_tok {
            let kind = match i % 8 {
                0 => 1u8,
                1 => 2,
                2 => 10,
                3 => 1,
                4 => 11,
                5 => 3,
                6 => 12,
                _ => 4,
            };
            let len = (i as u32 % 7) + 1;
            tok_kind.push(kind);
            tok_flags.push((i % 3 == 0) as u8);
            tok_lo.push(cursor);
            tok_hi.push(cursor + len);
            tok_aux.push(if kind == 1 { (i as u32) % 2_000 } else { 0 });
            if i >= n_tok - 4_000 {
                tok_ctx[i] = ((i - (n_tok - 4_000)) / 16) as u32 + 1;
            }
            cursor += len + 1;
        }

        let mut a_head = Vec::with_capacity(n_node);
        let mut a_parent = Vec::with_capacity(n_node);
        let mut a_size = Vec::with_capacity(n_node);
        let mut a_tok_lo = Vec::with_capacity(n_node);
        let mut a_tok_hi = Vec::with_capacity(n_node);
        let mut a_payload = Vec::with_capacity(n_node);
        let kinds = [k::FILE, k::FN, k::STRUCT, k::ENUM, k::IMPL, k::TRAIT, k::CONST, k::STATIC];
        for i in 0..n_node as u32 {
            a_head.push((kinds[(i as usize) % kinds.len()] as u32) | ((i % 3) << 16));
            a_parent.push(if i == 0 { NONE } else { i - 1 });
            a_size.push(if i % 5 == 0 { 4 } else { 1 });
            a_tok_lo.push(i);
            a_tok_hi.push(i + 2);
            a_payload.push(if i % 4 == 0 { i % 2_000 } else { 0 });
        }

        let toks = Toks {
            kind: tok_kind,
            flags: tok_flags,
            lo: PrefixCol::from(tok_lo),
            hi: PrefixCol::from(tok_hi),
            aux: tok_aux,
            ctx: tok_ctx,
        };
        let arena = Arena {
            head: a_head,
            parent: a_parent,
            size: a_size,
            tok_lo: a_tok_lo,
            tok_hi: a_tok_hi,
            payload: a_payload,
        };
        let mut ex = Expander::new(concorde_expand::driver::ExpandInput { toks, src, syms, arena, crates: vec![] });
        ex.dead = vec![0u8; n_node];
        ex.dead[17] = 1;
        ex.dead[n_node - 1] = 1;
        ex.hyg.ctx.push(CtxData { parent: 0, expn: 0, transp: 1 });
        ex.hyg.ctx.push(CtxData { parent: 1, expn: 1, transp: 2 });
        ex.hyg.expn.push(ExpnData { macro_id: 3, call_tok: 55, call_ctx: 0 });
        ex.expansions.push(Exp {
            node: 10,
            macro_id: 3,
            lo: 100,
            hi: 120,
            root: 11,
            arm: 0,
            ctx_base: 1,
            args: (101, 119),
        });
        ex.exp_of.insert(10, 0);
        ex.body_root.insert(12, 13);

        let sp_cols: [Vec<u32>; 8] = std::array::from_fn(|col| {
            (0..n_sp as u32)
                .map(|i| match col {
                    0 => (i % 12) | 0x100,
                    1 => if i == 0 { NONE } else { i - 1 },
                    2 => 1 + (i % 3),
                    3 => i * 2,
                    4 => i * 2 + 2,
                    5 => i % 512,
                    6 => i,
                    _ => if i % 64 == 0 { 1 } else { 0 },
                })
                .collect()
        });
        let spliced = splice::SplicedPrefix {
            meta: splice::SplicedPrefixMeta {
                prefix_ex_crates: 1,
                prefix_arena_len: n_node as u32,
                prefix_expansions_len: 1,
                prefix_macros_len: 0,
                prefix_mod_root_len: 0,
                prefix_body_root_len: 1,
                n: n_sp as u32,
                n_dead_dropped: 2,
                cfg_attr: crate::cfgattr::CfgAttrStats { seen: 5, applied: 3, dropped: 1, extra: 1 },
                bodies: true,
                head_cap: 64,
                range: vec![(0, n_sp as u32)],
                root: vec![0],
                files: vec![(0, n_sp as u32)],
                mod_files: vec![],
                body_leaves: vec![12],
                head_leaves: vec![1, 2],
                opaque_defs: vec![],
                local_rules: vec![],
                local_rules_defs: vec![],
            },
            cols: sp_cols,
        };

        let ld = Loaded::from_meta(LoadedMeta {
            library: PathBuf::from("/tmp/lib"),
            target: TargetSpec::HOST,
            src_len: ex.src.base.len(),
            n_tokens: n_tok,
            n_nodes: n_node,
            files: vec![],
            file_start: vec![0],
            file_tok: vec![0],
            file_node: vec![],
            file_err: vec![],
            crates: vec![],
            modules: vec![],
            branches: vec![],
            data: vec![],
            diags: vec![],
            missing_mods: vec![],
        })
        .expect("from_meta");
        let map = CrateMap { to_ex: vec![], to_load: vec![] };
        let mut meta_w = BinWriter::with_capacity(4096);
        encode_meta_section(&mut meta_w, &ld, &map, &ex, Some(&spliced.meta));
        let payload = encode_payload_with_meta(&ex, Some(&spliced), &meta_w.buf);

        // Compute raw uncompressed bytes (including the v7 `sym_slots` table now omitted).
        let sym_slots_bytes = ex.syms.index_slots().map_or(0, |(s, _)| s.len() * 8);
        let raw_total = ex.toks.kind.len()
            + ex.toks.flags.len()
            + (ex.toks.lo.len() + ex.toks.hi.len() + ex.toks.aux.len() + ex.toks.ctx.len()) * 4
            + ex.src.base.len()
            + ex.src.ext.len()
            + (ex.syms.lo.len() + ex.syms.hi.len()) * 4
            + (ex.arena.head.len() * 6) * 4
            + ex.dead.len()
            + sym_slots_bytes
            + spliced.cols.iter().map(|c| c.len() * 4).sum::<usize>()
            + meta_w.buf.len();
        let ratio = raw_total as f64 / payload.len() as f64;
        assert!(
            ratio >= 5.0,
            "expected >= 5.0x CCZ1 compaction ratio on realistic SoA data, got {ratio:.2}x ({} -> {} B)",
            raw_total,
            payload.len()
        );

        // Bit-exact roundtrip with `want_spliced = true`.
        let plen = payload.len();
        let backing = Backing::Owned(std::sync::Arc::new(payload.clone()));
        let (_, _, mut dec_ex, dec_sp) =
            decode_payload(&backing, 0..plen, TargetSpec::HOST, Path::new("/tmp/lib"), ExtraHeadroom::Small, true)
                .expect("decode_payload want_spliced=true");
        assert_eq!(dec_ex.toks.kind, ex.toks.kind);
        assert_eq!(dec_ex.toks.flags, ex.toks.flags);
        assert_eq!(dec_ex.toks.lo, ex.toks.lo);
        assert_eq!(dec_ex.toks.hi, ex.toks.hi);
        assert_eq!(dec_ex.toks.aux, ex.toks.aux);
        assert_eq!(dec_ex.toks.ctx, ex.toks.ctx);
        assert_eq!(dec_ex.src.base, ex.src.base);
        assert_eq!(dec_ex.src.ext, ex.src.ext);
        assert_eq!(dec_ex.syms.lo, ex.syms.lo);
        assert_eq!(dec_ex.syms.hi, ex.syms.hi);
        assert_eq!(dec_ex.arena.head, ex.arena.head);
        assert_eq!(dec_ex.arena.parent, ex.arena.parent);
        assert_eq!(dec_ex.arena.size, ex.arena.size);
        assert_eq!(dec_ex.arena.tok_lo, ex.arena.tok_lo);
        assert_eq!(dec_ex.arena.tok_hi, ex.arena.tok_hi);
        assert_eq!(dec_ex.arena.payload, ex.arena.payload);
        assert_eq!(dec_ex.dead, ex.dead);
        assert_eq!(dec_ex.hyg.ctx, ex.hyg.ctx);
        assert_eq!(dec_ex.hyg.expn, ex.hyg.expn);
        assert_eq!(dec_ex.expansions.len(), 1);
        assert_eq!(dec_ex.exp_of, ex.exp_of);
        assert_eq!(dec_ex.body_root, ex.body_root);
        let dec_sp = dec_sp.expect("expected SplicedPrefix when want_spliced=true");
        assert_eq!(dec_sp.meta.n, spliced.meta.n);
        assert_eq!(dec_sp.cols, spliced.cols);
        // Verify omitted `sym_slots` was rebuilt accurately in parallel.
        for (name, id) in &expected_syms {
            assert_eq!(dec_ex.syms.peek(&dec_ex.src, name), Some(*id));
        }
        let fresh_id = dec_ex.syms.intern(&mut dec_ex.src, b"w136_after_restore_ident");
        assert_eq!(dec_ex.syms.peek(&dec_ex.src, b"w136_after_restore_ident"), Some(fresh_id));

        // Verify `want_spliced = false` skips spliced columns cleanly.
        let (_, _, dec_no_sp, sp_none) =
            decode_payload(&backing, 0..plen, TargetSpec::HOST, Path::new("/tmp/lib"), ExtraHeadroom::None, false)
                .expect("decode_payload want_spliced=false");
        assert!(sp_none.is_none());
        assert_eq!(dec_no_sp.arena.parent, ex.arena.parent);

        // Corrupt-blob rejection matrix (must return `Err`, never panic).
        let expect_decode_err = |bad: Vec<u8>, label: &str| {
            let len = bad.len();
            let b = Backing::Owned(std::sync::Arc::new(bad));
            let res = decode_payload(&b, 0..len, TargetSpec::HOST, Path::new("/tmp/lib"), ExtraHeadroom::None, true);
            assert!(res.is_err(), "expected Err for corrupt payload: {label}");
        };
        let mut bad_magic = payload.clone();
        bad_magic[0..4].copy_from_slice(b"BAD!");
        expect_decode_err(bad_magic, "bad magic");
        expect_decode_err(payload[..16].to_vec(), "truncated header");
        expect_decode_err(payload[..CCZ_HDR_BYTES + CCZ_N_SECTIONS * CCZ_SEC_DESC_BYTES + 4].to_vec(), "trunc blk tbl");
        let mut bad_ctx_z = payload.clone();
        bad_ctx_z[4..12].copy_from_slice(&u64::MAX.to_le_bytes());
        expect_decode_err(bad_ctx_z, "overflow ctx_zero_prefix");
        let mut bad_sec17 = payload.clone();
        let s17 = CCZ_HDR_BYTES + 17 * CCZ_SEC_DESC_BYTES;
        bad_sec17[s17..s17 + 8].copy_from_slice(&1u64.to_le_bytes());
        bad_sec17[s17 + 8..s17 + 16].copy_from_slice(&8u64.to_le_bytes());
        expect_decode_err(bad_sec17, "non-empty omitted sec17");
        let mut bad_lz4_body = payload.clone();
        let tail_start = bad_lz4_body.len() - 32;
        for b in &mut bad_lz4_body[tail_start..] {
            *b ^= 0xFF;
        }
        expect_decode_err(bad_lz4_body, "corrupted LZ4 payload tail");

        // Direct `lz4_decompress_block` adversarial unit cases.
        let mut out = [0u8; 32];
        assert!(lz4_decompress_block(&[0x10, b'a', 0x00, 0x00], &mut out).is_err()); // offset == 0
        assert!(lz4_decompress_block(&[0x10, b'a', 0x05, 0x00], &mut out).is_err()); // offset > di
        assert!(lz4_decompress_block(&[0xF0, 0xFF, 0xFF], &mut out).is_err()); // truncated lit len
        assert!(lz4_decompress_block(&[0x11, b'a'], &mut [0u8; 1]).is_err()); // stray match nibble at EOF
        assert!(lz4_decompress_block(&[0x10, b'a'], &mut out).is_err()); // truncated output
        assert!(lz4_decompress_block(&[0x00], &mut []).is_err()); // trailing bytes on empty dst
        assert!(lz4_decompress_block(&[0x1F, b'a', 0x01, 0x00, 0xFF, 0xFF], &mut out).is_err()); // match overrun
    }
}
