//! Binary front-end prefix snapshots (`FrontSnapshot`, `.cpack` front layer).
//!
//! Captures an already-loaded, adapted, and expanded prefix of crates (`std` 21 crates, or `std` + any prefix of
//! library crates) into a flat, zero-dependency binary format (`CCPK\x00\x01`) that loads in milliseconds with
//! parallel bulk column copies, and extends ONLY the new/dirty downstream crates on top via
//! [`run_from_snapshot`] / [`run_from_snapshot_with`].

use crate::adapt::{self, CrateMap};
use crate::errors::{load_syntax_errors, missing_modules, syntax_errors};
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
    ModResolver, Names, SyntaxError,
};
use concorde_expand::hygiene::{CtxData, ExpnData, Hygiene};
use concorde_expand::program::Program;
use concorde_expand::syntax_glue::Syn;
use concorde_expand::tok::{Source, Symbols, Toks};
use concorde_gpu::MetalContext;
use concorde_load::output::{
    BranchRow, CrateRow, DataFile, Diag as LoadDiag, FileKind, FileRow, LoadedMeta, ModuleRow,
};
use concorde_load::{LibCrate, LoadOptions, Loaded, Loader, TargetSpec};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Binary magic for front-end prefix snapshots (`CCPK\x00\x01`).
pub const SNAPSHOT_MAGIC: [u8; 6] = *b"CCPK\x00\x01";
/// Current binary schema version.
pub const SNAPSHOT_SCHEMA_VERSION: u32 = 1;

const FLAG_BODIES: u32 = 1 << 0;
const FLAG_LAZY_STD_BODIES: u32 = 1 << 1;
const FLAG_TEST: u32 = 1 << 2;
const FLAG_PROC_MACRO: u32 = 1 << 3;
const FLAG_LAZY: u32 = 1 << 4;
const FLAG_HAS_STD: u32 = 1 << 5;

const N_BULK_SECTIONS: usize = 17;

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

/// Backing memory for a [`FrontSnapshot`]: zero-copy read-only `mmap` when loaded from disk, or owned `Arc<[u8]>`
/// when captured/decoded in memory.
#[derive(Clone)]
enum Backing {
    Owned(std::sync::Arc<[u8]>),
    Mmap(std::sync::Arc<concorde_load::MappedFile>),
}

impl Backing {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            Backing::Owned(a) => a,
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
        let threads = opts.threads;
        let syn_thread = std::thread::spawn(move || if threads == 0 { Syn::shared() } else { Syn::new(threads) });
        if concorde_cpu::Capabilities::global().has_gpu() {
            concorde_load::prewarm_gpu_lexer();
        }
        let mut ld = load(opts)?;
        load_syntax_errors(&ld)?;

        let map = CrateMap::new(&ld);
        let tok_cap = ld.n_tokens * 2 + (1 << 16);
        let node_cap = ld.n_nodes * 3 + (1 << 16);
        let mut ex = adapt::expander_with_cap(&ld, &map, tok_cap, node_cap);
        adapt::link_empty_roots(&mut ld, &map, &ex);
        configure(opts, &map, &mut ex, false);
        ex.start();

        let mut syn = syn_thread.join().map_err(|_| "parser thread panicked")??;
        let recycling = Recycling::start();
        let rounds = ex.run(&mut syn, opts.max_rounds)?;
        ex.expand_header_types(&mut syn, 8)?;
        syntax_errors(&ex)?;

        if opts.bodies {
            let lazy = lazy_std_crates(opts, &map, ex.crates.len());
            // Use CPU body parser in `capture_prefix` when no GPU is available or `lazy_std_bodies` is on; when a
            // Metal device is ready and full bodies are requested, reuse the GPU body parser for maximum speed.
            let gpu_pair = if !opts.lazy_std_bodies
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
            let gpu = gpu_pair.as_ref().map(|(c, p)| (c, p));
            crate::bodies::expand_all_with_hook(&mut ex, &mut syn, gpu, None, None, &[], None, &lazy, &mut || Ok(()))?;
            syntax_errors(&ex)?;
        }
        missing_modules(&ld, &ex, None)?;
        drop(recycling);
        ex.join_bg_drops();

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
        let crates = build_crate_fingerprints(ld, map, ex);
        let header = SnapshotHeader {
            schema_version: SNAPSHOT_SCHEMA_VERSION,
            target: ld.target(),
            library: opts.library.clone(),
            has_std: true,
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
        let payload = encode_payload(ld, map, ex, &opts.library);
        let mut hbuf = BinWriter::with_capacity(4096);
        encode_header(&mut hbuf, &header);
        let checksum = compute_snapshot_checksum(&hbuf.buf, &payload);
        let plen = payload.len();
        FrontSnapshot {
            header,
            backing: Backing::Owned(std::sync::Arc::from(payload)),
            payload_range: 0..plen,
            checksum,
        }
    }

    /// Encodes the entire snapshot (`CCPK\x00\x01` + header + flat payload + 64-bit checksum) into a single byte
    /// vector.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = BinWriter::with_capacity(4096);
        encode_header(&mut w, &self.header);
        let hdr_len = w.buf.len() as u64;
        let payload = self.payload();
        let mut out = Vec::with_capacity(6 + 8 + w.buf.len() + 8 + payload.len() + 8);
        out.extend_from_slice(&SNAPSHOT_MAGIC);
        out.extend_from_slice(&hdr_len.to_le_bytes());
        out.extend_from_slice(&w.buf);
        out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        out.extend_from_slice(payload);
        out.extend_from_slice(&self.checksum.to_le_bytes());
        out
    }

    /// Decodes a [`FrontSnapshot`] from bytes produced by [`FrontSnapshot::to_bytes`] / [`FrontSnapshot::save`],
    /// validating magic, schema version, and full parallel 64-bit checksum.
    pub fn from_bytes(bytes: &[u8]) -> Result<FrontSnapshot, String> {
        Self::from_backing(Backing::Owned(std::sync::Arc::from(bytes)), true)
    }

    /// Decodes a [`FrontSnapshot`] from trusted bytes (e.g. a `.cpack` section whose container checksum/stamp was
    /// already verified), validating magic, bounds, and header without re-hashing the bulk payload.
    pub fn from_bytes_trusted(bytes: &[u8]) -> Result<FrontSnapshot, String> {
        Self::from_backing(Backing::Owned(std::sync::Arc::from(bytes)), false)
    }

    /// Zero-copy decode from an owned `Vec<u8>` with full parallel checksum verification.
    pub fn from_owned_bytes(bytes: Vec<u8>) -> Result<FrontSnapshot, String> {
        Self::from_backing(Backing::Owned(std::sync::Arc::from(bytes)), true)
    }

    /// Zero-copy decode from a trusted owned `Vec<u8>` (skips bulk payload re-hashing).
    pub fn from_owned_bytes_trusted(bytes: Vec<u8>) -> Result<FrontSnapshot, String> {
        Self::from_backing(Backing::Owned(std::sync::Arc::from(bytes)), false)
    }

    fn from_backing(backing: Backing, verify_checksum: bool) -> Result<FrontSnapshot, String> {
        let bytes = backing.as_slice();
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
        Ok(FrontSnapshot { header, backing, payload_range: payload_start..payload_end, checksum: stored_csum })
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
        let (ld, map, mut ex) = decode_payload(self.payload(), self.header.target, &self.header.library, false)?;
        ex.mod_resolver = Some(ModResolver::new(adapt::mod_resolver(&ld)));
        Ok((ld, map, ex))
    }

    /// Unpacks this snapshot, merges `extra_libs` + `user_opts.user`, and runs CPU item + body expansion on ONLY the
    /// newly added crates (everything up to splice/resolve/collect). Works in both GPU and CPU-only environments.
    pub fn extend_and_expand(
        &self,
        extra_libs: &[LibCrate],
        user_opts: &Options,
    ) -> Result<(Loaded, CrateMap, Expander, usize), String> {
        if self.header.target != user_opts.target {
            return Err(format!(
                "FrontSnapshot target mismatch: snapshot is {}, requested {}",
                self.header.target.triple, user_opts.target.triple
            ));
        }
        let has_extra = !extra_libs.is_empty() || user_opts.user.is_some();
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
            let unpacked = decode_payload(self.payload(), self.header.target, &self.header.library, has_extra);
            let extra_ld = h_extra.join().map_err(|_| "extra loader thread panicked".to_string())?;
            let syn_res = h_syn.join().map_err(|_| "parser thread panicked".to_string())?;
            Ok::<_, String>((unpacked, extra_ld, syn_res))
        })?;
        let (mut ld, mut map, mut ex) = unpacked?;
        let extra_ld = extra_ld?;
        let mut syn = syn_res?;
        let prefix_ex_crates = ex.crates.len();
        let prefix_arena_len = self.header.prefix_arena_len as usize;

        if let Some(ld_extra) = extra_ld {
            load_syntax_errors(&ld_extra)?;
            merge_extra_into_prefix(&mut ld, &mut map, &mut ex, &ld_extra, extra_libs, user_opts)?;
        } else {
            ex.mod_resolver = Some(ModResolver::new(adapt::mod_resolver(&ld)));
        }
        configure_extended(self, extra_libs, user_opts, &map, &mut ex);

        let recycling = Recycling::start();
        let mut rounds = self.header.rounds as usize;
        if ex.crates.len() > prefix_ex_crates {
            ex.start_crates(prefix_ex_crates..ex.crates.len());
            rounds += ex.run(&mut syn, user_opts.max_rounds)?;
            ex.expand_header_types(&mut syn, 8)?;
        }
        let harness_crate = match user_opts.harness {
            Some(abort) => Some(test_harness(&ld, &map, &mut ex, &mut syn, abort)?),
            None => None,
        };
        syntax_errors(&ex)?;
        if user_opts.bodies {
            let lazy = lazy_std_crates(user_opts, &map, ex.crates.len());
            let prefix_done_vec: Vec<bool> = (0..ex.crates.len()).map(|c| c < prefix_ex_crates).collect();
            let prefix_bodies_ready =
                self.header.bodies && (!self.header.lazy_std_bodies || user_opts.lazy_std_bodies);
            let done_before = prefix_bodies_ready.then_some((prefix_arena_len, prefix_done_vec.as_slice()));
            crate::bodies::expand_all_with_hook(&mut ex, &mut syn, None, None, None, &[], done_before, &lazy, &mut || {
                Ok(())
            })?;
            syntax_errors(&ex)?;
        }
        missing_modules(&ld, &ex, None)?;
        if let Some(krate) = harness_crate {
            ex.clean_entry_points(krate);
        }
        drop(recycling);
        ex.join_bg_drops();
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
    if snapshot.header.target != user_opts.target {
        return Err(format!(
            "FrontSnapshot target mismatch: snapshot is {}, requested {}",
            snapshot.header.target.triple, user_opts.target.triple
        ));
    }
    let mut tm = Timings::default();
    let has_extra = !extra_libs.is_empty() || user_opts.user.is_some();
    let threads = user_opts.threads;

    // Overlap Metal context boot/registration on the main thread with snapshot unpacking, loading ONLY the
    // extra/user crates (`std = false`), and grammar setup on scoped threads!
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
        let h_unpack =
            s.spawn(|| decode_payload(snapshot.payload(), snapshot.header.target, &snapshot.header.library, has_extra));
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
    let (mut ld, mut map, mut ex) = unpacked?;
    let extra_ld = extra_ld?;
    let mut syn = syn_res?;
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
    tm.adapt = ms(t_adapt);

    let caps = concorde_cpu::Capabilities::global();
    let defer_gpu_lock = std::env::var_os("CONCORDE_DEFER_GPU_LOCK").is_some_and(|v| v == "1");
    let awake =
        if caps.has_gpu() && !defer_gpu_lock { Some(concorde_gpu::awake::Awake::start(&mut ctx)?) } else { None };
    concorde_cpu::note_boot_done();

    let prefix_bodies_ready =
        snapshot.header.bodies && (!snapshot.header.lazy_std_bodies || user_opts.lazy_std_bodies);
    let has_expand_work =
        ex.crates.len() > prefix_ex_crates || user_opts.harness.is_some() || (user_opts.bodies && !prefix_bodies_ready);
    // Overlap Metal buffer allocation, background page prefaulting, and GPU residency wiring with downstream
    // expansion & body parsing (started after `decode_payload` + `merge_extra_into_prefix` so faults never contend
    // with snapshot unpack on XNU's `vm_map` lock, and bounded against physical RAM like `run.rs`).
    let (mut pending_tail, mut reserve, mut tail) = if has_expand_work {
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
    let recycling = Recycling::start();
    let mut rounds = snapshot.header.rounds as usize;
    let lazy = if user_opts.bodies { lazy_std_crates(user_opts, &map, ex.crates.len()) } else { Vec::new() };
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
    let mut early = match &gpu_parser {
        Some(p) => crate::early::Early::start_filtered(&ex, (&ctx, p), &lazy, done_before)?,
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
        ex.expand_header_types(&mut syn, 8)?;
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
        crate::bodies::expand_all_with_hook(&mut ex, &mut syn, gpu, early, room, &[], done_before, &lazy, &mut || {
            finish_tail(&ctx, &mut pending_tail, &mut reserve, &mut tail)
        })?;
        tm.bodies = ms(tb);
        syntax_errors(&ex)?;
    }
    missing_modules(&ld, &ex, None)?;
    if let Some(krate) = harness_crate {
        ex.clean_entry_points(krate);
    }
    drop(recycling);
    finish_tail(&ctx, &mut pending_tail, &mut reserve, &mut tail)?;
    let tail = match tail.take() {
        Some(t) => t,
        None => Tail::fresh(&ctx, &ex)?,
    };
    world_of(user_opts, t0, ctx, ld, map, ex, tm, tail, rounds, (None, None), awake, &|e, _| side(e))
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

    let budget_bytes = if host_mem_bytes > 0 { (host_mem_bytes / 5).max(512u64 << 20) } else { 3200u64 << 20 };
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
        Loader::shared().load(lo)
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

    // 1. Remap `ld_extra`'s dynamic symbols into `ex.syms`.
    ex.prepare_syms();
    let extra_syms = ld_extra.syms.count();
    let extra_src = ld_extra.src();
    let mut sym_map: Vec<u32> = (0..extra_syms as u32).collect();
    for id in concorde_lex::sym::FIRST_DYNAMIC as usize..extra_syms {
        let (slo, shi) = (ld_extra.sym_lo()[id] as usize, ld_extra.sym_hi()[id] as usize);
        if slo <= shi && shi <= extra_src.len() {
            sym_map[id] = ex.syms.intern(&mut ex.src, &extra_src[slo..shi]);
        }
    }

    // 2-4. Append source bytes, rebased tokens, rebased arena nodes, and `dead` flags (in parallel across disjoint
    // columns for large extra loads; `decode_payload` pre-reserved virtual headroom so these appends avoid reallocs).
    let nt = ld_extra.n_tokens;
    let na = ld_extra.n_nodes;
    let new_tok_len = tok_base_off as usize + nt;
    let new_node_len = node_base_off as usize + na;
    let ptable = concorde_load::payload::table();
    if nt >= 16_384 || na >= 16_384 {
        let src_base = &mut ex.src.base;
        let t_kind = &mut ex.toks.kind;
        let t_flags = &mut ex.toks.flags;
        let t_lo = &mut ex.toks.lo;
        let t_hi = &mut ex.toks.hi;
        let t_aux = &mut ex.toks.aux;
        let t_ctx = &mut ex.toks.ctx;
        let a_head = &mut ex.arena.head;
        let a_size = &mut ex.arena.size;
        let a_parent = &mut ex.arena.parent;
        let a_tok_lo = &mut ex.arena.tok_lo;
        let a_tok_hi = &mut ex.arena.tok_hi;
        let a_payload = &mut ex.arena.payload;
        let dead = &mut ex.dead;
        let sym_map_ref = sym_map.as_slice();
        let jobs: Vec<Box<dyn FnOnce() + Send + '_>> = vec![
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
            Box::new(move || {
                t_lo.reserve(nt);
                t_lo.extend(ld_extra.lo().iter().map(|&x| x + src_base_off));
            }),
            Box::new(move || {
                t_hi.reserve(nt);
                t_hi.extend(ld_extra.hi().iter().map(|&x| x + src_base_off));
            }),
            Box::new(move || {
                a_parent.reserve(na);
                a_parent.extend(ld_extra.parent().iter().map(|&p| if p == NONE { NONE } else { p + node_base_off }));
            }),
            Box::new(move || {
                a_tok_lo.reserve(na);
                a_tok_lo.extend(ld_extra.tok_lo().iter().map(|&t| t + tok_base_off));
            }),
            Box::new(move || {
                a_tok_hi.reserve(na);
                a_tok_hi.extend(ld_extra.tok_hi().iter().map(|&t| t + tok_base_off));
            }),
            Box::new(move || src_base.extend_from_slice(extra_src)),
            Box::new(move || t_kind.extend_from_slice(ld_extra.kind())),
            Box::new(move || t_flags.extend_from_slice(ld_extra.flags())),
            Box::new(move || t_ctx.resize(new_tok_len, 0)),
            Box::new(move || a_head.extend_from_slice(ld_extra.head())),
            Box::new(move || a_size.extend_from_slice(ld_extra.size())),
            Box::new(move || dead.resize(new_node_len, 0)),
        ];
        let slots: Vec<std::sync::Mutex<Option<Box<dyn FnOnce() + Send + '_>>>> =
            jobs.into_iter().map(|j| std::sync::Mutex::new(Some(j))).collect();
        concorde_cpu::shared_pool().for_each_claimed(slots.len(), 1, |i| {
            if let Some(job) = slots[i].lock().unwrap().take() {
                job();
            }
        });
    } else {
        ex.src.base.extend_from_slice(extra_src);
        ex.toks.reserve(nt);
        ex.toks.kind.extend_from_slice(ld_extra.kind());
        ex.toks.flags.extend_from_slice(ld_extra.flags());
        ex.toks.lo.extend(ld_extra.lo().iter().map(|&x| x + src_base_off));
        ex.toks.hi.extend(ld_extra.hi().iter().map(|&x| x + src_base_off));
        ex.toks.aux.extend(ld_extra.kind().iter().zip(ld_extra.aux()).map(|(&kd, &a)| {
            if Toks::is_sym(kd, a) { sym_map.get(a as usize).copied().unwrap_or(a) } else { a }
        }));
        ex.toks.ctx.resize(new_tok_len, 0);
        ex.arena.head.extend_from_slice(ld_extra.head());
        ex.arena.size.extend_from_slice(ld_extra.size());
        ex.arena.parent.reserve(na);
        ex.arena.parent.extend(ld_extra.parent().iter().map(|&p| if p == NONE { NONE } else { p + node_base_off }));
        ex.arena.tok_lo.reserve(na);
        ex.arena.tok_lo.extend(ld_extra.tok_lo().iter().map(|&t| t + tok_base_off));
        ex.arena.tok_hi.reserve(na);
        ex.arena.tok_hi.extend(ld_extra.tok_hi().iter().map(|&t| t + tok_base_off));
        ex.arena.payload.reserve(na);
        ex.arena.payload.extend(ld_extra.head().iter().zip(ld_extra.payload()).map(|(&h, &pl)| {
            if pl == NONE {
                NONE
            } else {
                match concorde_load::payload::class_of(&ptable, h) {
                    1 => sym_map.get(pl as usize).copied().unwrap_or(pl),
                    2 => pl + tok_base_off,
                    _ => pl,
                }
            }
        }));
        ex.dead.resize(new_node_len, 0);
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
            deps: row
                .deps
                .iter()
                .filter(|(_, t)| map.to_ex.get(*t as usize).copied().unwrap_or(NONE) != NONE)
                .map(|(n, t)| (n.clone(), map.to_ex[*t as usize] as u16))
                .collect(),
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
}

// ── Crate fingerprinting ─────────────────────────────────────────────────────────────────────────────────

fn build_crate_fingerprints(ld: &Loaded, map: &CrateMap, ex: &Expander) -> Vec<CrateFingerprint> {
    let mut files_by_crate: FxMap<u16, Vec<(PathBuf, u64)>> = FxMap::default();
    for (fi, f) in ld.files.iter().enumerate() {
        let lo = ld.file_start[fi] as usize;
        let hi = ld.file_start[fi + 1] as usize;
        let h = if lo <= hi && hi <= ex.src.base.len() { content_hash(&ex.src.base[lo..hi]) } else { 0 };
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
    fn write_raw(&mut self, b: &[u8]) {
        self.buf.extend_from_slice(b);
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
    fn read_u32_vec(&mut self) -> Result<Vec<u32>, String> {
        let n = self.read_u32()? as usize;
        let b = self.take(n.checked_mul(4).ok_or("u32 vec overflow")?)?;
        Ok(bytes_to_u32_vec(b, n))
    }
    fn read_u32x4_vec(&mut self) -> Result<Vec<[u32; 4]>, String> {
        let n = self.read_u32()? as usize;
        let b = self.take(n.checked_mul(16).ok_or("u32x4 vec overflow")?)?;
        let mut out: Vec<[u32; 4]> = Vec::with_capacity(n);
        #[cfg(target_endian = "little")]
        {
            // SAFETY: `out` has capacity `n`, `b.len() == n * 16`, `[u32; 4]` is plain little-endian bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(b.as_ptr(), out.as_mut_ptr().cast::<u8>(), b.len());
                out.set_len(n);
            }
        }
        #[cfg(not(target_endian = "little"))]
        {
            for c in b.chunks_exact(16) {
                out.push([
                    u32::from_le_bytes(c[0..4].try_into().unwrap()),
                    u32::from_le_bytes(c[4..8].try_into().unwrap()),
                    u32::from_le_bytes(c[8..12].try_into().unwrap()),
                    u32::from_le_bytes(c[12..16].try_into().unwrap()),
                ]);
            }
        }
        Ok(out)
    }
    fn read_u16_vec(&mut self) -> Result<Vec<u16>, String> {
        let n = self.read_u32()? as usize;
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            v.push(self.read_u16()?);
        }
        Ok(v)
    }
}

fn copy_bytes_with_cap(b: &[u8], extra: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(b.len().saturating_add(extra));
    out.extend_from_slice(b);
    out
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
    {
        for c in b.chunks_exact(4) {
            out.push(u32::from_le_bytes(c.try_into().unwrap()));
        }
    }
    out
}

fn encode_header(w: &mut BinWriter, h: &SnapshotHeader) {
    w.write_u32(h.schema_version);
    let flags = (u32::from(h.bodies) * FLAG_BODIES)
        | (u32::from(h.lazy_std_bodies) * FLAG_LAZY_STD_BODIES)
        | (u32::from(h.test) * FLAG_TEST)
        | (u32::from(h.proc_macro) * FLAG_PROC_MACRO)
        | (u32::from(h.lazy) * FLAG_LAZY)
        | (u32::from(h.has_std) * FLAG_HAS_STD);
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
    Ok(SnapshotHeader {
        schema_version,
        target,
        library,
        has_std: flags & FLAG_HAS_STD != 0,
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

/// Encodes `(LoadedMeta, CrateMap, Expander)` into a flat buffer with an explicit bulk-section directory so
/// `decode_payload` can copy all 17 large columns in parallel across `shared_pool()`.
fn encode_payload(ld: &Loaded, map: &CrateMap, ex: &Expander, _library: &Path) -> Vec<u8> {
    let approx = ex.toks.len() * 18 + ex.arena.len() * 24 + ex.src.base.len() + ex.src.ext.len() + (1 << 20);
    let mut w = BinWriter::with_capacity(approx);
    // Reserve directory: N_BULK_SECTIONS entries of `(offset: u64, count: u64)` + `meta_offset: u64`.
    let dir_bytes = N_BULK_SECTIONS * 16 + 8;
    w.buf.resize(dir_bytes, 0);
    let mut dir = [(0u64, 0u64); N_BULK_SECTIONS];

    macro_rules! push_u8_sec {
        ($idx:expr, $slice:expr) => {{
            let off = w.buf.len() as u64;
            let s: &[u8] = $slice;
            w.write_raw(s);
            dir[$idx] = (off, s.len() as u64);
        }};
    }
    macro_rules! push_u32_sec {
        ($idx:expr, $slice:expr) => {{
            let off = w.buf.len() as u64;
            let s: &[u32] = $slice;
            w.write_u32_raw(s);
            dir[$idx] = (off, s.len() as u64);
        }};
    }

    push_u8_sec!(0, &ex.toks.kind);
    push_u8_sec!(1, &ex.toks.flags);
    push_u32_sec!(2, &ex.toks.lo);
    push_u32_sec!(3, &ex.toks.hi);
    push_u32_sec!(4, &ex.toks.aux);
    push_u32_sec!(5, &ex.toks.ctx);
    push_u8_sec!(6, &ex.src.base);
    push_u8_sec!(7, &ex.src.ext);
    push_u32_sec!(8, &ex.syms.lo);
    push_u32_sec!(9, &ex.syms.hi);
    push_u32_sec!(10, &ex.arena.head);
    push_u32_sec!(11, &ex.arena.parent);
    push_u32_sec!(12, &ex.arena.size);
    push_u32_sec!(13, &ex.arena.tok_lo);
    push_u32_sec!(14, &ex.arena.tok_hi);
    push_u32_sec!(15, &ex.arena.payload);
    push_u8_sec!(16, &ex.dead);

    let meta_off = w.buf.len() as u64;
    encode_meta_section(&mut w, ld, map, ex);

    // Patch directory at offset 0.
    for (i, &(off, cnt)) in dir.iter().enumerate() {
        let base = i * 16;
        w.buf[base..base + 8].copy_from_slice(&off.to_le_bytes());
        w.buf[base + 8..base + 16].copy_from_slice(&cnt.to_le_bytes());
    }
    w.buf[N_BULK_SECTIONS * 16..dir_bytes].copy_from_slice(&meta_off.to_le_bytes());
    w.buf
}

fn decode_payload(
    payload: &[u8],
    target: TargetSpec,
    library: &Path,
    extra_headroom: bool,
) -> Result<(Loaded, CrateMap, Expander), String> {
    let dir_bytes = N_BULK_SECTIONS * 16 + 8;
    if payload.len() < dir_bytes {
        return Err("truncated FrontSnapshot payload directory".into());
    }
    let mut dir = [(0usize, 0usize); N_BULK_SECTIONS];
    for (i, slot) in dir.iter_mut().enumerate() {
        let base = i * 16;
        let off = u64::from_le_bytes(payload[base..base + 8].try_into().unwrap()) as usize;
        let cnt = u64::from_le_bytes(payload[base + 8..base + 16].try_into().unwrap()) as usize;
        *slot = (off, cnt);
    }
    let meta_off = u64::from_le_bytes(payload[N_BULK_SECTIONS * 16..dir_bytes].try_into().unwrap()) as usize;
    if meta_off > payload.len() {
        return Err("invalid FrontSnapshot metadata offset".into());
    }

    let u8_slice = |idx: usize| -> Result<&[u8], String> {
        let (off, cnt) = dir[idx];
        let end = off.checked_add(cnt).ok_or("bulk u8 section overflow")?;
        if end > payload.len() {
            return Err("bulk u8 section out of bounds".into());
        }
        Ok(&payload[off..end])
    };
    let u32_slice = |idx: usize| -> Result<(&[u8], usize), String> {
        let (off, cnt) = dir[idx];
        let bytes = cnt.checked_mul(4).ok_or("bulk u32 section overflow")?;
        let end = off.checked_add(bytes).ok_or("bulk u32 section overflow")?;
        if end > payload.len() {
            return Err("bulk u32 section out of bounds".into());
        }
        Ok((&payload[off..end], cnt))
    };

    // Validate all 17 bulk ranges up front.
    let s_tk = u8_slice(0)?;
    let s_tf = u8_slice(1)?;
    let (s_tlo, n_tlo) = u32_slice(2)?;
    let (s_thi, n_thi) = u32_slice(3)?;
    let (s_taux, n_taux) = u32_slice(4)?;
    let (s_tctx, n_tctx) = u32_slice(5)?;
    let s_base = u8_slice(6)?;
    let s_ext = u8_slice(7)?;
    let (s_slo, n_slo) = u32_slice(8)?;
    let (s_shi, n_shi) = u32_slice(9)?;
    let (s_ah, n_ah) = u32_slice(10)?;
    let (s_ap, n_ap) = u32_slice(11)?;
    let (s_as, n_as) = u32_slice(12)?;
    let (s_atlo, n_atlo) = u32_slice(13)?;
    let (s_athi, n_athi) = u32_slice(14)?;
    let (s_apl, n_apl) = u32_slice(15)?;
    let s_dead = u8_slice(16)?;
    if n_slo != n_shi {
        return Err("FrontSnapshot mismatched symbol lo/hi section lengths".into());
    }

    // Virtual spare capacity when downstream crates will be merged on top: avoids 14 serial `Vec` reallocations
    // (~175 MiB redundant `memcpy`) inside `merge_extra_into_prefix` with zero extra physical pages touched up front.
    let (tok_pad, node_pad, src_pad, ext_pad, sym_pad) = if extra_headroom {
        (
            (n_tlo / 4).max(262_144),
            (n_ah / 4).max(131_072),
            (s_base.len() / 4).max(2 << 20),
            (s_ext.len() / 4).max(65_536),
            (n_slo / 4).max(16_384),
        )
    } else {
        (0, 0, 0, 0, 0)
    };

    // Parallel bulk copy of all 17 columns alongside metadata decoding and symbol-index construction (LPT order:
    // heaviest CPU jobs first so `decode_meta_section` and `Symbols::prepare_over_slices` never tail-straggle).
    let mut tok_kind = Vec::new();
    let mut tok_flags = Vec::new();
    let mut tok_lo = Vec::new();
    let mut tok_hi = Vec::new();
    let mut tok_aux = Vec::new();
    let mut tok_ctx = Vec::new();
    let mut src_base = Vec::new();
    let mut src_ext = Vec::new();
    let mut syms_out: Option<Symbols> = None;
    let mut a_head = Vec::new();
    let mut a_parent = Vec::new();
    let mut a_size = Vec::new();
    let mut a_tok_lo = Vec::new();
    let mut a_tok_hi = Vec::new();
    let mut a_payload = Vec::new();
    let mut dead = Vec::new();
    let mut meta_res: Option<Result<DecodedMeta, String>> = None;

    {
        let jobs: Vec<Box<dyn FnOnce() + Send + '_>> = vec![
            Box::new(|| {
                let mut r = BinReader::new(&payload[meta_off..]);
                meta_res = Some(decode_meta_section(&mut r, target, library));
            }),
            Box::new(|| {
                let sym_lo = bytes_to_u32_vec_with_cap(s_slo, n_slo, sym_pad);
                let sym_hi = bytes_to_u32_vec_with_cap(s_shi, n_shi, sym_pad);
                let mut s = Symbols::new(sym_lo, sym_hi);
                if extra_headroom {
                    s.prepare_over_slices(s_base, s_ext);
                }
                syms_out = Some(s);
            }),
            Box::new(|| src_base = copy_bytes_with_cap(s_base, src_pad)),
            Box::new(|| tok_lo = bytes_to_u32_vec_with_cap(s_tlo, n_tlo, tok_pad)),
            Box::new(|| tok_hi = bytes_to_u32_vec_with_cap(s_thi, n_thi, tok_pad)),
            Box::new(|| tok_aux = bytes_to_u32_vec_with_cap(s_taux, n_taux, tok_pad)),
            Box::new(|| tok_ctx = bytes_to_u32_vec_with_cap(s_tctx, n_tctx, tok_pad)),
            Box::new(|| a_head = bytes_to_u32_vec_with_cap(s_ah, n_ah, node_pad)),
            Box::new(|| a_parent = bytes_to_u32_vec_with_cap(s_ap, n_ap, node_pad)),
            Box::new(|| a_size = bytes_to_u32_vec_with_cap(s_as, n_as, node_pad)),
            Box::new(|| a_tok_lo = bytes_to_u32_vec_with_cap(s_atlo, n_atlo, node_pad)),
            Box::new(|| a_tok_hi = bytes_to_u32_vec_with_cap(s_athi, n_athi, node_pad)),
            Box::new(|| a_payload = bytes_to_u32_vec_with_cap(s_apl, n_apl, node_pad)),
            Box::new(|| tok_kind = copy_bytes_with_cap(s_tk, tok_pad)),
            Box::new(|| tok_flags = copy_bytes_with_cap(s_tf, tok_pad)),
            Box::new(|| dead = copy_bytes_with_cap(s_dead, node_pad)),
            Box::new(|| src_ext = copy_bytes_with_cap(s_ext, ext_pad)),
        ];
        let jobs_slots: Vec<std::sync::Mutex<Option<Box<dyn FnOnce() + Send + '_>>>> =
            jobs.into_iter().map(|j| std::sync::Mutex::new(Some(j))).collect();
        concorde_cpu::shared_pool().for_each_claimed(jobs_slots.len(), 1, |i| {
            if let Some(job) = jobs_slots[i].lock().unwrap().take() {
                job();
            }
        });
    }

    let meta = meta_res.expect("meta decoded")?;
    let ld = Loaded::from_meta(meta.loaded)?;
    let toks = Toks { kind: tok_kind, flags: tok_flags, lo: tok_lo, hi: tok_hi, aux: tok_aux, ctx: tok_ctx };
    let src = Source { base: src_base, ext: src_ext };
    let syms = syms_out.expect("syms decoded");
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
        hyg: meta.hyg,
        prog: meta.prog,
        macros: meta.macros,
        crates: meta.crates,
        names: meta.names,
        expansions: meta.expansions,
        exp_of: meta.exp_of,
        diags: meta.diags,
        syntax_errors: meta.syntax_errors,
        formats: meta.formats,
        last_format: meta.last_format,
        inline_asms: meta.inline_asms,
        opts: meta.opts,
        deferred: meta.deferred,
        defer_stack: meta.defer_stack,
        materialized: meta.materialized,
        body_root: meta.body_root,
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
    });
    Ok((ld, meta.map, ex))
}

struct DecodedMeta {
    loaded: LoadedMeta,
    map: CrateMap,
    hyg: Hygiene,
    prog: Program,
    macros: Vec<MacroInfo>,
    crates: Vec<CrateInfo>,
    names: Names,
    expansions: Vec<Exp>,
    exp_of: FxMap<u32, u32>,
    diags: Vec<Diag>,
    syntax_errors: Vec<SyntaxError>,
    formats: Vec<FormatArgs>,
    last_format: Option<u32>,
    inline_asms: Vec<InlineAsm>,
    opts: ExpandOptions,
    deferred: Vec<Deferred>,
    defer_stack: Vec<u32>,
    materialized: FxMap<u32, (u32, u32)>,
    body_root: FxMap<u32, u32>,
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
}

fn encode_meta_section(w: &mut BinWriter, ld: &Loaded, map: &CrateMap, ex: &Expander) {
    // 1. Loaded metadata
    w.write_u64(ld.src_len as u64);
    w.write_u64(ld.n_tokens as u64);
    w.write_u64(ld.n_nodes as u64);
    w.write_u32(ld.files.len() as u32);
    for f in &ld.files {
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
    }
    w.write_u32_slice(&ld.file_start);
    w.write_u32_slice(&ld.file_tok);
    w.write_u32_slice(&ld.file_node);
    w.write_u32_slice(&ld.file_err);
    w.write_u32(ld.crates.len() as u32);
    for c in &ld.crates {
        w.write_str(&c.name);
        w.write_u16(c.edition);
        w.write_u8(u8::from(c.user));
        w.write_u32(c.root_file);
        w.write_u32(c.root_module);
        w.write_u32(c.deps.len() as u32);
        for (dn, dc) in &c.deps {
            w.write_str(dn);
            w.write_u16(*dc);
        }
        w.write_u32(c.env.len() as u32);
        for (ek, ev) in &c.env {
            w.write_str(ek);
            w.write_str(ev);
        }
        w.write_u32(c.cfgs.len() as u32);
        for cf in &c.cfgs {
            w.write_str(cf);
        }
    }
    w.write_u32(ld.modules.len() as u32);
    for m in &ld.modules {
        w.write_u16(m.crate_id);
        w.write_u32(m.parent);
        w.write_u32(m.name);
        w.write_u32(m.decl_file);
        w.write_u32(m.decl_node);
        w.write_u32(m.decl_tok);
        w.write_u32(m.body_file);
        w.write_u8(m.flags);
    }
    w.write_u32(ld.branches.len() as u32);
    for b in &ld.branches {
        w.write_u32(b.call_node);
        w.write_u32(b.tok_lo);
        w.write_u32(b.tok_hi);
    }
    w.write_u32(ld.data.len() as u32);
    for df in &ld.data {
        w.write_path(&df.path);
        w.write_u32(df.includer);
        w.write_bytes(&df.bytes);
    }
    w.write_u32(ld.diags.len() as u32);
    for d in &ld.diags {
        w.write_u32(d.file);
        w.write_u32(d.token);
        w.write_str(&d.message);
    }
    w.write_u32(ld.missing_mods.len() as u32);
    for (m, msg) in &ld.missing_mods {
        w.write_u32(*m);
        w.write_str(msg);
    }

    // 2. CrateMap
    w.write_u32_slice(&map.to_ex);
    w.write_u32_slice(&map.to_load);

    // 3. Expander tables
    w.write_u32(ex.hyg.ctx.len() as u32);
    for c in &ex.hyg.ctx {
        w.write_u32(c.parent);
        w.write_u32(c.expn);
        w.write_u32(c.transp);
    }
    w.write_u32(ex.hyg.expn.len() as u32);
    for e in &ex.hyg.expn {
        w.write_u32(e.macro_id);
        w.write_u32(e.call_tok);
        w.write_u32(e.call_ctx);
    }
    w.write_u32x4_slice(&ex.prog.code);
    w.write_u32x4_slice(&ex.prog.arms);
    w.write_u32_slice(&ex.prog.meta);
    w.write_u32x4_slice(&ex.prog.macros);

    w.write_u32(ex.macros.len() as u32);
    for m in &ex.macros {
        w.write_u32(m.name);
        w.write_u16(m.crate_id);
        w.write_u32(m.def_node);
        w.write_u8(u8::from(m.exported) | (u8::from(m.opaque) << 1));
        w.write_u32(m.builtin);
        w.write_u32(m.attr);
        w.write_u32(m.derive);
    }
    w.write_u32(ex.crates.len() as u32);
    for c in &ex.crates {
        w.write_str(&c.name);
        w.write_u16(c.edition);
        w.write_u32(c.root);
        let mut cfgs: Vec<&str> = c.cfg.set.iter().map(String::as_str).collect();
        cfgs.sort_unstable();
        w.write_u32(cfgs.len() as u32);
        for cf in cfgs {
            w.write_str(cf);
        }
        w.write_u32(c.env.len() as u32);
        for (ek, ev) in &c.env {
            w.write_str(ek);
            w.write_str(ev);
        }
        w.write_u32(c.deps.len() as u32);
        for (dn, dc) in &c.deps {
            w.write_str(dn);
            w.write_u16(*dc);
        }
    }
    let n = &ex.names;
    for v in [n.cfg, n.cfg_attr, n.derive, n.derive_const, n.macro_use, n.macro_export, n.builtin_macro, n.path, n.doc, n.bench] {
        w.write_u32(v);
    }
    w.write_u32(ex.expansions.len() as u32);
    for e in &ex.expansions {
        w.write_u32(e.node);
        w.write_u32(e.macro_id);
        w.write_u32(e.lo);
        w.write_u32(e.hi);
        w.write_u32(e.root);
        w.write_u32(e.arm);
        w.write_u32(e.ctx_base);
        w.write_u32(e.args.0);
        w.write_u32(e.args.1);
    }
    write_sorted_u32_map(w, &ex.exp_of);
    w.write_u32(ex.diags.len() as u32);
    for d in &ex.diags {
        w.write_u32(d.node);
        w.write_str(&d.msg);
    }
    w.write_u32(ex.syntax_errors.len() as u32);
    for e in &ex.syntax_errors {
        w.write_u32(e.token);
        w.write_u32(e.call);
        w.write_str(&e.message);
    }
    w.write_u32(ex.formats.len() as u32);
    for f in &ex.formats {
        encode_format_args(w, f);
    }
    let priv_st = ex.private_state();
    match priv_st.last_format {
        Some(v) => {
            w.write_u8(1);
            w.write_u32(v);
        }
        None => w.write_u8(0),
    }
    w.write_u32(ex.inline_asms.len() as u32);
    for a in &ex.inline_asms {
        w.write_u32_slice(&a.insns);
        w.write_u32(a.inputs.len() as u32);
        for inp in &a.inputs {
            w.write_u8(match inp.class {
                AsmRegClass::Reg => 0,
                AsmRegClass::Vreg => 1,
            });
            w.write_u8(inp.reg);
        }
        w.write_u32(a.outputs.len() as u32);
        for outp in &a.outputs {
            w.write_u8(match outp.class {
                AsmRegClass::Reg => 0,
                AsmRegClass::Vreg => 1,
            });
            w.write_u8(outp.reg);
            w.write_u8(u8::from(outp.discard));
        }
        w.write_u8(u8::from(a.noreturn));
    }
    w.write_u8(
        u8::from(ex.opts.defer_bodies)
            | (u8::from(ex.opts.depth_first) << 1)
            | (u8::from(ex.opts.target_x86_64) << 2),
    );
    w.write_u32(ex.deferred.len() as u32);
    for d in &ex.deferred {
        w.write_u32(d.exp);
        w.write_u32(d.tok);
        match d.kind {
            DeferKind::Rules { pc, n, depth, stack } => {
                w.write_u8(0);
                w.write_u32(pc);
                w.write_u32(n);
                w.write_u32(depth);
                w.write_u32(stack);
            }
            DeferKind::Derive { item, list_idx } => {
                w.write_u8(1);
                w.write_u32(item);
                w.write_u32(list_idx);
            }
        }
    }
    w.write_u32_slice(priv_st.defer_stack);
    let mut mat: Vec<(u32, (u32, u32))> = priv_st.materialized.iter().map(|(&k, &v)| (k, v)).collect();
    mat.sort_unstable_by_key(|x| x.0);
    w.write_u32(mat.len() as u32);
    for (k, (a, b)) in mat {
        w.write_u32(k);
        w.write_u32(a);
        w.write_u32(b);
    }
    write_sorted_u32_map(w, &ex.body_root);
    w.write_u32_slice(priv_st.body_pending);
    w.write_u32(ex.files.len() as u32);
    for f in &ex.files {
        w.write_path(&f.path);
        w.write_u32(f.start);
    }
    match &ex.user_root {
        Some((p, g)) => {
            w.write_u8(1);
            w.write_path(p);
            w.write_str(g);
        }
        None => w.write_u8(0),
    }
    w.write_u32(ex.lib_roots.len() as u32);
    for (p, g) in &ex.lib_roots {
        w.write_path(p);
        w.write_str(g);
    }
    w.write_u16_slice(&ex.env_sealed);

    // Macro lookup maps (sorted for 100% deterministic binary output).
    let mut bn: Vec<(u32, &Vec<u32>)> = priv_st.by_name.iter().map(|(&k, v)| (k, v)).collect();
    bn.sort_unstable_by_key(|x| x.0);
    w.write_u32(bn.len() as u32);
    for (k, v) in bn {
        w.write_u32(k);
        w.write_u32_slice(v);
    }
    let mut ld_m: Vec<((u16, u32), &Vec<u32>)> = priv_st.local_defs.iter().map(|(&k, v)| (k, v)).collect();
    ld_m.sort_unstable_by_key(|x| x.0);
    w.write_u32(ld_m.len() as u32);
    for ((c, n), v) in ld_m {
        w.write_u16(c);
        w.write_u32(n);
        w.write_u32_slice(v);
    }
    let mut exp_m: Vec<((u16, u32), u32)> = priv_st.exports.iter().map(|(&k, &v)| (k, v)).collect();
    exp_m.sort_unstable_by_key(|x| x.0);
    w.write_u32(exp_m.len() as u32);
    for ((c, n), v) in exp_m {
        w.write_u16(c);
        w.write_u32(n);
        w.write_u32(v);
    }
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
}

fn decode_meta_section(r: &mut BinReader<'_>, target: TargetSpec, library: &Path) -> Result<DecodedMeta, String> {
    let src_len = r.read_u64()? as usize;
    let n_tokens = r.read_u64()? as usize;
    let n_nodes = r.read_u64()? as usize;
    let n_files = r.read_u32()? as usize;
    let mut ld_files = Vec::with_capacity(n_files);
    for _ in 0..n_files {
        let crate_id = r.read_u16()?;
        let kind = match r.read_u8()? {
            0 => FileKind::Root,
            1 => FileKind::Module,
            2 => FileKind::Include,
            k => return Err(format!("invalid FileKind {k}")),
        };
        let module = r.read_u32()?;
        let includer = r.read_u32()?;
        let level = r.read_u16()?;
        let path = r.read_path()?;
        ld_files.push(FileRow { crate_id, kind, module, includer, level, path });
    }
    let file_start = r.read_u32_vec()?;
    let file_tok = r.read_u32_vec()?;
    let file_node = r.read_u32_vec()?;
    let file_err = r.read_u32_vec()?;
    let n_ld_crates = r.read_u32()? as usize;
    let mut ld_crates = Vec::with_capacity(n_ld_crates);
    for _ in 0..n_ld_crates {
        let name = r.read_str()?;
        let edition = r.read_u16()?;
        let user = r.read_u8()? != 0;
        let root_file = r.read_u32()?;
        let root_module = r.read_u32()?;
        let n_deps = r.read_u32()? as usize;
        let mut deps = Vec::with_capacity(n_deps);
        for _ in 0..n_deps {
            deps.push((r.read_str()?, r.read_u16()?));
        }
        let n_env = r.read_u32()? as usize;
        let mut env = Vec::with_capacity(n_env);
        for _ in 0..n_env {
            env.push((r.read_str()?, r.read_str()?));
        }
        let n_cfgs = r.read_u32()? as usize;
        let mut cfgs = Vec::with_capacity(n_cfgs);
        for _ in 0..n_cfgs {
            cfgs.push(r.read_str()?);
        }
        ld_crates.push(CrateRow { name, edition, user, root_file, root_module, deps, env, cfgs });
    }
    let n_mods = r.read_u32()? as usize;
    let mut modules = Vec::with_capacity(n_mods);
    for _ in 0..n_mods {
        modules.push(ModuleRow {
            crate_id: r.read_u16()?,
            parent: r.read_u32()?,
            name: r.read_u32()?,
            decl_file: r.read_u32()?,
            decl_node: r.read_u32()?,
            decl_tok: r.read_u32()?,
            body_file: r.read_u32()?,
            flags: r.read_u8()?,
        });
    }
    let n_branches = r.read_u32()? as usize;
    let mut branches = Vec::with_capacity(n_branches);
    for _ in 0..n_branches {
        branches.push(BranchRow { call_node: r.read_u32()?, tok_lo: r.read_u32()?, tok_hi: r.read_u32()? });
    }
    let n_data = r.read_u32()? as usize;
    let mut data = Vec::with_capacity(n_data);
    for _ in 0..n_data {
        data.push(DataFile { path: r.read_path()?, includer: r.read_u32()?, bytes: r.read_bytes()? });
    }
    let n_ld_diags = r.read_u32()? as usize;
    let mut ld_diags = Vec::with_capacity(n_ld_diags);
    for _ in 0..n_ld_diags {
        ld_diags.push(LoadDiag { file: r.read_u32()?, token: r.read_u32()?, message: r.read_str()? });
    }
    let n_mm = r.read_u32()? as usize;
    let mut missing_mods = Vec::with_capacity(n_mm);
    for _ in 0..n_mm {
        missing_mods.push((r.read_u32()?, r.read_str()?));
    }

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

    let n_ctx = r.read_u32()? as usize;
    let mut ctx = Vec::with_capacity(n_ctx);
    for _ in 0..n_ctx {
        ctx.push(CtxData { parent: r.read_u32()?, expn: r.read_u32()?, transp: r.read_u32()? });
    }
    let n_expn = r.read_u32()? as usize;
    let mut expn = Vec::with_capacity(n_expn);
    for _ in 0..n_expn {
        expn.push(ExpnData { macro_id: r.read_u32()?, call_tok: r.read_u32()?, call_ctx: r.read_u32()? });
    }
    let hyg = Hygiene { ctx, expn };
    let prog = Program {
        code: r.read_u32x4_vec()?,
        arms: r.read_u32x4_vec()?,
        meta: r.read_u32_vec()?,
        macros: r.read_u32x4_vec()?,
    };
    let n_macros = r.read_u32()? as usize;
    let mut macros = Vec::with_capacity(n_macros);
    for _ in 0..n_macros {
        let name = r.read_u32()?;
        let crate_id = r.read_u16()?;
        let def_node = r.read_u32()?;
        let fl = r.read_u8()?;
        let builtin = r.read_u32()?;
        let attr = r.read_u32()?;
        let derive = r.read_u32()?;
        macros.push(MacroInfo {
            name,
            crate_id,
            def_node,
            exported: fl & 1 != 0,
            builtin,
            opaque: fl & 2 != 0,
            attr,
            derive,
        });
    }
    let n_crates = r.read_u32()? as usize;
    let mut crates = Vec::with_capacity(n_crates);
    for _ in 0..n_crates {
        let name = r.read_str()?;
        let edition = r.read_u16()?;
        let root = r.read_u32()?;
        let n_cfgs = r.read_u32()? as usize;
        let mut cfg_set = FxSet::with_capacity_and_hasher(n_cfgs, Default::default());
        for _ in 0..n_cfgs {
            cfg_set.insert(r.read_str()?);
        }
        let n_env = r.read_u32()? as usize;
        let mut env = Vec::with_capacity(n_env);
        for _ in 0..n_env {
            env.push((r.read_str()?, r.read_str()?));
        }
        let n_deps = r.read_u32()? as usize;
        let mut deps = Vec::with_capacity(n_deps);
        for _ in 0..n_deps {
            deps.push((r.read_str()?, r.read_u16()?));
        }
        crates.push(CrateInfo { name, edition, root, cfg: CfgSet { set: cfg_set }, env, deps });
    }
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
    let n_exps = r.read_u32()? as usize;
    let mut expansions = Vec::with_capacity(n_exps);
    for _ in 0..n_exps {
        expansions.push(Exp {
            node: r.read_u32()?,
            macro_id: r.read_u32()?,
            lo: r.read_u32()?,
            hi: r.read_u32()?,
            root: r.read_u32()?,
            arm: r.read_u32()?,
            ctx_base: r.read_u32()?,
            args: (r.read_u32()?, r.read_u32()?),
        });
    }
    let exp_of = read_u32_map(r)?;
    let n_diags = r.read_u32()? as usize;
    let mut diags = Vec::with_capacity(n_diags);
    for _ in 0..n_diags {
        diags.push(Diag { node: r.read_u32()?, msg: r.read_str()? });
    }
    let n_se = r.read_u32()? as usize;
    let mut syntax_errors = Vec::with_capacity(n_se);
    for _ in 0..n_se {
        syntax_errors.push(SyntaxError { token: r.read_u32()?, call: r.read_u32()?, message: r.read_str()? });
    }
    let n_fmt = r.read_u32()? as usize;
    let mut formats = Vec::with_capacity(n_fmt);
    for _ in 0..n_fmt {
        formats.push(decode_format_args(r)?);
    }
    let last_format = if r.read_u8()? != 0 { Some(r.read_u32()?) } else { None };
    let n_asm = r.read_u32()? as usize;
    let mut inline_asms = Vec::with_capacity(n_asm);
    for _ in 0..n_asm {
        let insns = r.read_u32_vec()?;
        let n_in = r.read_u32()? as usize;
        let mut inputs = Vec::with_capacity(n_in);
        for _ in 0..n_in {
            let class = match r.read_u8()? {
                0 => AsmRegClass::Reg,
                1 => AsmRegClass::Vreg,
                c => return Err(format!("invalid AsmRegClass {c}")),
            };
            inputs.push(AsmIn { class, reg: r.read_u8()? });
        }
        let n_out = r.read_u32()? as usize;
        let mut outputs = Vec::with_capacity(n_out);
        for _ in 0..n_out {
            let class = match r.read_u8()? {
                0 => AsmRegClass::Reg,
                1 => AsmRegClass::Vreg,
                c => return Err(format!("invalid AsmRegClass {c}")),
            };
            outputs.push(AsmOut { class, reg: r.read_u8()?, discard: r.read_u8()? != 0 });
        }
        let noreturn = r.read_u8()? != 0;
        inline_asms.push(InlineAsm { insns, inputs, outputs, noreturn });
    }
    let ofl = r.read_u8()?;
    let opts = ExpandOptions {
        defer_bodies: ofl & 1 != 0,
        depth_first: ofl & 2 != 0,
        target_x86_64: ofl & 4 != 0,
    };
    let n_def = r.read_u32()? as usize;
    let mut deferred = Vec::with_capacity(n_def);
    for _ in 0..n_def {
        let exp = r.read_u32()?;
        let tok = r.read_u32()?;
        let kind = match r.read_u8()? {
            0 => DeferKind::Rules {
                pc: r.read_u32()?,
                n: r.read_u32()?,
                depth: r.read_u32()?,
                stack: r.read_u32()?,
            },
            1 => DeferKind::Derive { item: r.read_u32()?, list_idx: r.read_u32()? },
            k => return Err(format!("invalid DeferKind {k}")),
        };
        deferred.push(Deferred { exp, tok, kind });
    }
    let defer_stack = r.read_u32_vec()?;
    let n_mat = r.read_u32()? as usize;
    let mut materialized = FxMap::with_capacity_and_hasher(n_mat, Default::default());
    for _ in 0..n_mat {
        materialized.insert(r.read_u32()?, (r.read_u32()?, r.read_u32()?));
    }
    let body_root = read_u32_map(r)?;
    let body_pending = r.read_u32_vec()?;
    let n_ex_files = r.read_u32()? as usize;
    let mut files = Vec::with_capacity(n_ex_files);
    for _ in 0..n_ex_files {
        files.push(FileMeta { path: r.read_path()?, start: r.read_u32()? });
    }
    let user_root = if r.read_u8()? != 0 { Some((r.read_path()?, r.read_str()?)) } else { None };
    let n_lr = r.read_u32()? as usize;
    let mut lib_roots = Vec::with_capacity(n_lr);
    for _ in 0..n_lr {
        lib_roots.push((r.read_path()?, r.read_str()?));
    }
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
    for _ in 0..n_expm {
        exports.insert((r.read_u16()?, r.read_u32()?), r.read_u32()?);
    }
    let pending = r.read_u32_vec()?;
    let derive_pending = r.read_u32_vec()?;
    let scanned = r.read_u64()? as usize;
    let linked = r.read_u32_vec()?;
    let unlinked = r.read_u32_vec()?;
    let n_loaded = r.read_u64()? as usize;
    let mod_root = read_u32_map(r)?;
    let attr_rule_names = read_u32_set(r)?;
    let derive_rule_names = read_u32_set(r)?;
    let attr_names_scanned = r.read_u64()? as usize;
    let attr_pending = r.read_u32_vec()?;
    let item_epoch = r.read_u64()?;
    let quiescent_epoch = r.read_u64()?;

    Ok(DecodedMeta {
        loaded,
        map,
        hyg,
        prog,
        macros,
        crates,
        names,
        expansions,
        exp_of,
        diags,
        syntax_errors,
        formats,
        last_format,
        inline_asms,
        opts,
        deferred,
        defer_stack,
        materialized,
        body_root,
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

fn read_u32_map(r: &mut BinReader<'_>) -> Result<FxMap<u32, u32>, String> {
    let n = r.read_u32()? as usize;
    let mut m = FxMap::with_capacity_and_hasher(n, Default::default());
    for _ in 0..n {
        m.insert(r.read_u32()?, r.read_u32()?);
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
