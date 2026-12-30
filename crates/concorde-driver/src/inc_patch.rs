//! Sub-12ms zero-GPU `BodyOnly` incremental delta patching engine (Wave 58/59/60).
//!
//! Unifies both:
//! 1. **Pure in-memory resident `watch --in-memory`**: holds [`IncCapture`] (including pre-built `AdtTable` and
//!    borrowck `copy_impls`/`drop_adts` tables) in RAM (`0 bytes written to disk`), runs `IncDiff::classify_edit` ->
//!    `reparse_body_tokens` -> `CheckedPack::recheck_reparsed_body` -> `concorde_borrowck::check_subset` ->
//!    `concorde_lower::lower_dirty_fns` -> `JitImage::patch_ir_fn_with_rodata` (`~5 ms`!).
//! 2. **Disk `--incremental` builds (100% ZERO-GPU!)**: persists `CheckedPack` + `PriorPack` (with embedded `AdtTable`
//!    and `attr_bits`) + `PatchMap` + zero-copy `mmap` `sig::Arena` (`ast-*.ccast`) + `FileFingerprint`s on cold builds,
//!    and applies `BodyOnly` edits via `recheck_reparsed_body` -> parallel (`check_subset` + `PriorPack::load`) ->
//!    `concorde_lower::lower_dirty_fns_pack_only` -> `patch_macho_ir_fns` (O(1) APFS `clonefile` + dirty-4KB-page
//!    `CodeDirectory` rehash) in `< 12 ms` with sound automatic fallback on any non-local edit.

use crate::inc::IncSession;
use crate::pipeline::Cfg;
use concorde_borrowck::{Cx as BckCx, sig, tyq};
use concorde_check::inc_pack::{CheckedPack, RecheckError};
use concorde_check::prep::{BodySrc, WorldRefs, dump_with_items};
use concorde_check::session::{Provider, Session};
use concorde_check::typed::TypedBody;
use concorde_codegen::ir::ModuleBuf;
use concorde_codegen::jit::JitImage;
use concorde_codegen::patch::{PatchMap, PatchReport, PatchedIrFn};
use concorde_front::inc_diff::{ChangedFnBody, IncEdit, ModifiedFile, ReparsedBody, reparse_body_tokens};
use concorde_load::MappedFile;
use concorde_lower::{
    Env, LoweredDirtyFn, PackDirtyEnv, PriorPack, inst::LibKrate, lower_dirty_fns, lower_dirty_fns_pack_only,
    prior::OnPrior,
};
use concorde_ty::solve_cpu::tcx::FxMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const SIG_ARENA_MAGIC: [u8; 4] = *b"CCAS";

/// Writes the 3 flat `u32` header-AST columns (`head`, `size`, `payload`, length `n_nodes`) atomically to `path` for
/// instant (`< 0.05 ms`) zero-copy `mmap` reload by `concorde_borrowck::check_subset` on disk `BodyOnly` patches.
/// Streams the 3 slices directly to a temp file + atomic rename (avoiding a ~150 MiB intermediate buffer on `rustc`).
pub fn save_sig_arena_slices(path: &Path, head: &[u32], size: &[u32], payload: &[u32]) -> Result<(), String> {
    use std::io::Write as _;
    let n = head.len().min(size.len()).min(payload.len());
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    let tmp = path.with_extension(format!("tmp-{}", std::process::id()));
    let write_res = (|| -> std::io::Result<()> {
        let mut f = std::fs::File::create(&tmp)?;
        let mut hdr = [0u8; 8];
        hdr[..4].copy_from_slice(&SIG_ARENA_MAGIC);
        hdr[4..8].copy_from_slice(&(n as u32).to_le_bytes());
        f.write_all(&hdr)?;
        let write_u32s = |f: &mut std::fs::File, xs: &[u32]| -> std::io::Result<()> {
            #[cfg(target_endian = "little")]
            {
                // SAFETY: `u32` has no padding or invalid bit patterns; little-endian matches wire order.
                let raw = unsafe { std::slice::from_raw_parts(xs.as_ptr().cast::<u8>(), std::mem::size_of_val(xs)) };
                f.write_all(raw)
            }
            #[cfg(not(target_endian = "little"))]
            {
                let mut buf = Vec::with_capacity(xs.len() * 4);
                for &x in xs {
                    buf.extend_from_slice(&x.to_le_bytes());
                }
                f.write_all(&buf)
            }
        };
        write_u32s(&mut f, &head[..n])?;
        write_u32s(&mut f, &size[..n])?;
        write_u32s(&mut f, &payload[..n])?;
        Ok(())
    })();
    if let Err(e) = write_res {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("{}: {e}", tmp.display()));
    }
    std::fs::rename(&tmp, path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("{}: {e}", path.display())
    })
}

/// Zero-copy read-only `mmap` backing for `concorde_borrowck::sig::Arena` (`head`, `size`, `payload`).
struct MappedSigArena {
    map: MappedFile,
    n_nodes: usize,
}

impl MappedSigArena {
    fn open(path: &Path) -> Result<Self, String> {
        let map = MappedFile::open(path)?;
        let bytes = map.as_slice();
        if bytes.len() < 8 || bytes[..4] != SIG_ARENA_MAGIC {
            return Err("invalid sig_arena magic".into());
        }
        let n_nodes = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        let need = 8usize.checked_add(n_nodes.checked_mul(12).ok_or("sig_arena overflow")?).ok_or("sig_arena overflow")?;
        if bytes.len() < need {
            return Err(format!("truncated sig_arena: need {need} B, got {} B", bytes.len()));
        }
        if !bytes[8..].as_ptr().cast::<u32>().is_aligned() {
            return Err("unaligned sig_arena mmap".into());
        }
        Ok(Self { map, n_nodes })
    }

    #[cfg(target_endian = "little")]
    fn slices(&self) -> (&[u32], &[u32], &[u32]) {
        let n = self.n_nodes;
        let data = &self.map.as_slice()[8..8 + n * 12];
        // SAFETY: `open` verified length `>= 8 + n * 12` and 4-byte pointer alignment; little-endian matches wire order.
        let all = unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u32>(), n * 3) };
        (&all[..n], &all[n..2 * n], &all[2 * n..3 * n])
    }
}

/// Lazily computed borrowck helper tables cached inside a resident [`IncCapture`] so repeated `BodyOnly` hot-patches
/// never re-scan 21 `std` crates' `Copy` impls / `Drop` ADTs / `Fn*` call defs.
pub struct BckCache {
    copy_impls: tyq::CopyImpls,
    drop_adts: FxMap<u32, ()>,
    fn_calls: [u32; 6],
    boxed: u32,
}

impl BckCache {
    fn build_with_pre(pack: &CheckedPack, ents: &[[u32; 4]], pre_fn_boxed: Option<([u32; 6], u32)>) -> Self {
        let (copy_impls, drop_adts, (fn_calls, boxed)) = std::thread::scope(|s| {
            let h_copy = s.spawn(|| tyq::copy_impls(&pack.world, ents));
            let (drop_adts, fb) = match pre_fn_boxed {
                Some(fb) => (tyq::drop_adts(&pack.world, ents, &pack.facts.lifetimes), fb),
                None => {
                    let h_drop = s.spawn(|| tyq::drop_adts(&pack.world, ents, &pack.facts.lifetimes));
                    let fb = BckCx::fn_calls_and_boxed(&pack.facts);
                    (h_drop.join().expect("drop_adts thread"), fb)
                }
            };
            (h_copy.join().expect("copy_impls thread"), drop_adts, fb)
        });
        Self { copy_impls, drop_adts, fn_calls, boxed }
    }
}

/// Incremental sidecar artifacts already written/computed in parallel with `codegen` (`back.rs`) so
/// `record_success_with_capture` avoids repeating `ast-*.ccast`, `checked-*.cckp`, `prior-*.ccpr`, `fp-*.ccfp`,
/// or `stamp_files_parallel` post-codegen.
pub struct PreSavedInc {
    pub sig_arena_path: Option<PathBuf>,
    pub checked_pack_path: Option<PathBuf>,
    pub prior_pack_path: Option<PathBuf>,
    pub fp_saved: bool,
    pub stamped_inputs: Option<Vec<crate::inc::FileStamp>>,
}

/// Complete resident compiler snapshot captured once after a build (used by `watch --in-memory` in RAM and persisted
/// into `<inc_dir>/` on cold `--incremental` builds). Never populated on cold default compiles.
pub struct IncCapture {
    pub world: concorde_front::World,
    pub checked_pack: CheckedPack,
    pub on_prior: OnPrior,
    pub base_mod: ModuleBuf,
    pub src: BodySrc,
    pub user_krate: u32,
    /// All editable `own` crate IDs (user crate + non-registry workspace library crates).
    pub own_krates: Vec<u32>,
    /// `(abs_path, crate_name, mod_path)` for all `.rs` source files in `own_krates` (for fast `IncDiff`).
    pub own_files: Vec<(PathBuf, String, String)>,
    pub lib_krates: Arc<[LibKrate]>,
    pub user_file: String,
    pub adts: Option<concorde_layout::AdtTable>,
    pub bck_cache: Option<BckCache>,
    pub jit: Option<JitImage>,
    pub patch_map: Option<PatchMap>,
    /// Sidecar artifacts already computed/written beside `codegen` on cold disk incremental builds.
    pub pre_saved: Option<PreSavedInc>,
}

/// Single-owner `Send` wrapper transferring [`IncCapture`] across the 64 MiB compile thread boundary after `join()`.
pub struct SendIncCapture(pub IncCapture);

// SAFETY: `IncCapture` is moved whole across a single `JoinHandle::join` boundary and never shared across threads.
unsafe impl Send for SendIncCapture {}

/// Lightweight incremental capture for `check_only` (`concorde cargo check` / `concorde check --incremental`):
/// stores only `CheckedPack` + header-AST slices (`sig::Arena`) + `own` workspace file metadata (no `PriorPack`,
/// `base_mod`, `AdtTable`, or `PatchMap`).
pub struct CheckIncCapture {
    pub ast_head: Vec<u32>,
    pub ast_size: Vec<u32>,
    pub ast_payload: Vec<u32>,
    pub checked_pack: CheckedPack,
    pub user_krate: u32,
    pub own_krates: Vec<u32>,
    pub own_files: Vec<(PathBuf, String, String)>,
    pub user_file: String,
}

/// Outcome of attempting an on-disk `--incremental` `BodyOnly` zero-GPU check (`check_only`).
pub enum DiskCheckResult {
    /// Modified function bodies passed both `CheckedPack` type checking and NLL borrow checking cleanly.
    Clean,
    /// Sound fallback required (generic fn, macro, unseen import, or missing sidecar).
    Fallback(String),
}

/// Result of attempting a `BodyOnly` incremental delta patch.
pub enum PatchOutcome {
    /// Cleanly re-checked, borrow-checked, and re-lowered ONLY the modified functions.
    Patched(Vec<LoweredDirtyFn>),
    /// Genuine user type or borrow-check error (report directly, do NOT fall back to full rebuild).
    CompileError(String),
    /// Edit requires wider recompilation (macro, unseen import, new callee/rodata/import, or ambiguous def).
    NeedFallback(String),
}

/// Outcome of attempting an on-disk `--incremental` `BodyOnly` APFS Mach-O binary delta patch.
pub enum DiskPatchResult {
    /// Successfully patched the on-disk executable via `patch_macho_ir_fns` and returned `(report, updated_patch_map)`
    /// so the caller can persist `PatchMap` concurrently with `FileFingerprint`, APFS backup, and `IncSession` saves.
    Patched(PatchReport, Box<PatchMap>),
    /// Sound fallback required (inlined fn, new callee/data/import, missing sidecar, or macro).
    Fallback(String),
}

/// Splits `impl(<inner>)` text into `(trait_hint, self_ty_hint)` on `" for "` at angle/paren/bracket depth 0
/// (ignoring HRTBs like `for<'a>`).
fn split_impl_for(inner: &str) -> (Option<&str>, &str) {
    let b = inner.as_bytes();
    let (mut angle, mut paren, mut brack) = (0usize, 0usize, 0usize);
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'<' => angle += 1,
            b'>' => angle = angle.saturating_sub(1),
            b'(' => paren += 1,
            b')' => paren = paren.saturating_sub(1),
            b'[' => brack += 1,
            b']' => brack = brack.saturating_sub(1),
            b' ' if angle == 0 && paren == 0 && brack == 0 && b[i..].starts_with(b" for ") => {
                return (Some(inner[..i].trim()), inner[i + 5..].trim());
            }
            _ => {}
        }
        i += 1;
    }
    (None, inner.trim())
}

/// Parses an `IncDiff` impl method `item_path` of the form `[<mod>::]impl(<SelfTy>)#<ord>::<method>` or
/// `[<mod>::]impl(<Trait> for <SelfTy>)#<ord>::<method>` into `(mod_prefix, trait_hint, self_ty_hint, method_name)`.
fn parse_impl_item_path(item_path: &str) -> Option<(&str, Option<&str>, &str, &str)> {
    let (prefix_and_impl, method) = item_path.rsplit_once("::")?;
    let (before_hash, ord_str) = prefix_and_impl.rsplit_once('#')?;
    if ord_str.is_empty() || !ord_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let before_close = before_hash.strip_suffix(')')?;
    let (mod_prefix, inner) = if let Some(rest) = before_close.strip_prefix("impl(") {
        ("", rest)
    } else if let Some(idx) = before_close.find("::impl(") {
        (&before_close[..idx], &before_close[idx + 7..])
    } else {
        return None;
    };
    let (trait_hint, self_ty_hint) = split_impl_for(inner);
    Some((mod_prefix, trait_hint, self_ty_hint, method))
}

/// Strips outer whitespace, redundant parens, leading `::`, and generic `<...>` arguments from a type/trait path hint.
fn strip_path_hint(mut s: &str) -> &str {
    loop {
        s = s.trim();
        if let Some(inner) = s.strip_prefix('(').and_then(|t| t.strip_suffix(')'))
            && !inner.contains(',')
        {
            s = inner;
            continue;
        }
        break;
    }
    if let Some(idx) = s.find('<') {
        s = s[..idx].trim_end();
    }
    s = s.strip_suffix("::").unwrap_or(s);
    s.strip_prefix("::").unwrap_or(s).trim()
}

/// Returns true if a fully qualified `DefPaths` string (`"rustc_span::ErrorGuaranteed"`) matches a source path hint
/// (`"ErrorGuaranteed"`, `"rustc_span::ErrorGuaranteed"`, `"ErrorGuaranteed<'_>"`, etc.).
fn path_matches_hint(full_path: &str, hint: &str) -> bool {
    let base = strip_path_hint(hint);
    if base.is_empty() {
        return false;
    }
    if full_path == base {
        return true;
    }
    full_path.len() > base.len() + 2
        && full_path.ends_with(base)
        && full_path.as_bytes()[full_path.len() - base.len() - 2..full_path.len() - base.len()] == *b"::"
}

/// Strips `&`, optional `'lifetime`, and optional `mut` from a reference type hint, returning `(is_mut, pointee_hint)`.
fn strip_ref_hint(s: &str) -> Option<(bool, &str)> {
    let mut rest = s.trim().strip_prefix('&')?.trim_start();
    if let Some(after_tick) = rest.strip_prefix('\'') {
        let len = after_tick.bytes().take_while(|b| b.is_ascii_alphanumeric() || *b == b'_').count();
        rest = after_tick[len..].trim_start();
    }
    if let Some(after_mut) = rest.strip_prefix("mut")
        && after_mut.as_bytes().first().is_none_or(|b| !b.is_ascii_alphanumeric() && *b != b'_')
    {
        Some((true, after_mut.trim_start()))
    } else {
        Some((false, rest))
    }
}

/// Matches a `World::ty_of[impl_def]` type ID in `pack.tcx` against the source-text `Self` type hint from `IncDiff`.
fn self_ty_matches(pack: &CheckedPack, ty_id: u32, hint: &str) -> bool {
    use concorde_ty::consts::{CONST_TAG, UNSET, tk};
    if ty_id == 0 || ty_id == UNSET || ty_id & CONST_TAG != 0 || (ty_id as usize) >= pack.tcx.n_ents() {
        return false;
    }
    let mut h = hint.trim();
    while let Some(inner) = h.strip_prefix('(').and_then(|t| t.strip_suffix(')')) {
        if !inner.contains(',') && !inner.is_empty() {
            h = inner.trim();
        } else {
            break;
        }
    }
    let e = pack.tcx.ent(ty_id);
    match e[0] {
        tk::BOOL => h == "bool",
        tk::CHAR => h == "char",
        tk::STR => h == "str",
        tk::NEVER => h == "!",
        tk::INT => matches!(
            (e[1], h),
            (0, "i8") | (1, "i16") | (2, "i32") | (3, "i64") | (4, "i128") | (5, "isize")
        ),
        tk::UINT => matches!(
            (e[1], h),
            (0, "u8") | (1, "u16") | (2, "u32") | (3, "u64") | (4, "u128") | (5, "usize")
        ),
        tk::FLOAT => matches!((e[1], h), (0, "f16") | (1, "f32") | (2, "f64") | (3, "f128")),
        tk::ADT | tk::FOREIGN => pack.facts.paths.get(e[1] as usize).is_some_and(|p| path_matches_hint(p, h)),
        tk::REF => strip_ref_hint(h).is_some_and(|(is_mut, inner)| !is_mut && self_ty_matches(pack, e[1], inner)),
        tk::REF_MUT => strip_ref_hint(h).is_some_and(|(is_mut, inner)| is_mut && self_ty_matches(pack, e[1], inner)),
        tk::PTR_CONST => h.strip_prefix("*const").is_some_and(|inner| self_ty_matches(pack, e[1], inner)),
        tk::PTR_MUT => h.strip_prefix("*mut").is_some_and(|inner| self_ty_matches(pack, e[1], inner)),
        tk::SLICE => h
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .is_some_and(|inner| !inner.contains(';') && self_ty_matches(pack, e[1], inner)),
        tk::ARRAY => h
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .and_then(|inner| inner.rsplit_once(';'))
            .is_some_and(|(elem, _)| self_ty_matches(pack, e[1], elem)),
        tk::TUPLE => h.starts_with('(') && h.ends_with(')'),
        tk::DYN => h.starts_with("dyn ") || h.starts_with("dyn\t"),
        tk::FN_PTR => h.contains("fn(") || h.contains("fn ("),
        _ => false,
    }
}

/// Resolves a [`ChangedFnBody`] from `IncDiff` to its unique `DefId` inside `pack` across all `own_krates` (user crate
/// + local workspace library crates), handling both free/module functions (`crate::mod::fn`) and inherent/trait `impl`
/// methods (`[mod::]impl(SelfTy)#0::method` / `[mod::]impl(Trait for SelfTy)#0::method`). Pre-filters by O(1) def
/// symbol name before touching `DefPaths::get` (`None` if missing or ambiguous -> sound fallback).
pub fn resolve_changed_fn_def(pack: &CheckedPack, own_krates: &[u32], cf: &ChangedFnBody) -> Option<u32> {
    use concorde_resolve::consts::{NONE, dk};

    let leaf_name = cf.item_path.rsplit("::").next().unwrap_or(&cf.item_path);
    let name_matches = |d: u32| -> bool {
        let Some(di) = pack.world.defs.get(d as usize) else { return true };
        if di.name == NONE {
            return true;
        }
        match pack.facts.syms.get(di.name as usize) {
            Some(s) => s == leaf_name,
            None => true,
        }
    };

    if let Some((mod_prefix, trait_hint, self_ty_hint, _method)) = parse_impl_item_path(&cf.item_path) {
        let exact_parent_prefix = if mod_prefix.is_empty() {
            format!("{}::{{impl#", cf.crate_name)
        } else {
            format!("{}::{}::{{impl#", cf.crate_name, mod_prefix)
        };
        let crate_prefix = format!("{}::", cf.crate_name);
        let mut exact_hit: Option<u32> = None;
        let mut exact_ambig = false;
        let mut crate_hit: Option<u32> = None;
        let mut crate_ambig = false;
        for entry in &pack.entries {
            let d = entry.def;
            if !pack.facts.krate.get(d as usize).is_some_and(|k| own_krates.contains(k)) || !name_matches(d) {
                continue;
            }
            let parent = pack.world.parent(d);
            if parent == NONE || pack.world.kind(parent) != dk::IMPL {
                continue;
            }
            let impl_tr = pack.world.trait_of_impl(parent);
            match trait_hint {
                None => {
                    if impl_tr != NONE {
                        continue;
                    }
                }
                Some(th) => {
                    if impl_tr == NONE
                        || !pack.facts.paths.get(impl_tr as usize).is_some_and(|p| path_matches_hint(p, th))
                    {
                        continue;
                    }
                }
            }
            let st = pack.world.ty_of.get(parent as usize).copied().unwrap_or(0);
            if !self_ty_matches(pack, st, self_ty_hint) {
                continue;
            }
            let Some(parent_path) = pack.facts.paths.get(parent as usize) else { continue };
            let pp = parent_path.as_str();
            if pp.starts_with(&exact_parent_prefix) {
                if exact_hit.is_some() {
                    exact_ambig = true;
                }
                exact_hit = Some(d);
            } else if pp.starts_with(&crate_prefix) {
                if crate_hit.is_some() {
                    crate_ambig = true;
                }
                crate_hit = Some(d);
            }
        }
        return if exact_hit.is_some() {
            (!exact_ambig).then_some(exact_hit).flatten()
        } else {
            (!crate_ambig).then_some(crate_hit).flatten()
        };
    }

    let exact = format!("{}::{}", cf.crate_name, cf.item_path);
    let suffix = format!("::{}", cf.item_path);
    let mut exact_hit: Option<u32> = None;
    let mut exact_ambig = false;
    let mut suffix_hit: Option<u32> = None;
    let mut suffix_ambig = false;
    for entry in &pack.entries {
        let d = entry.def;
        let in_own = pack.facts.krate.get(d as usize).is_some_and(|k| own_krates.contains(k));
        if !in_own || !name_matches(d) {
            continue;
        }
        let Some(path) = pack.facts.paths.get(d as usize) else { continue };
        let p = path.as_str();
        if p == exact || p == cf.item_path {
            if exact_hit.is_some() {
                exact_ambig = true;
            }
            exact_hit = Some(d);
        } else if p.ends_with(&suffix) {
            if suffix_hit.is_some() {
                suffix_ambig = true;
            }
            suffix_hit = Some(d);
        }
    }
    if exact_hit.is_some() {
        (!exact_ambig).then_some(exact_hit).flatten()
    } else {
        (!suffix_ambig).then_some(suffix_hit).flatten()
    }
}

/// Runs incremental single-body NLL borrow checking (`concorde_borrowck::check_subset`) on ONLY `dirty_bodies` using
/// raw header-AST slices (`head`, `size`, `payload`), reusing `cache` when provided.
pub fn check_subset_dirty_slices(
    pack: &CheckedPack,
    head: &[u32],
    size: &[u32],
    payload: &[u32],
    dirty_bodies: &[Arc<TypedBody>],
    threads: usize,
    cache: Option<&mut Option<BckCache>>,
) -> Result<(), String> {
    check_subset_dirty_slices_with_pre(pack, head, size, payload, dirty_bodies, threads, cache, None)
}

#[allow(clippy::too_many_arguments)]
fn check_subset_dirty_slices_with_pre(
    pack: &CheckedPack,
    head: &[u32],
    size: &[u32],
    payload: &[u32],
    dirty_bodies: &[Arc<TypedBody>],
    threads: usize,
    cache: Option<&mut Option<BckCache>>,
    pre_fn_boxed: Option<([u32; 6], u32)>,
) -> Result<(), String> {
    if dirty_bodies.is_empty() {
        return Ok(());
    }
    let snap = tyq::Snapshot::from_tcx(&pack.tcx);
    let (ents, pool) = (snap.ents(), snap.pool());
    let local_cache;
    let bc: &BckCache = match cache {
        Some(slot) => slot.get_or_insert_with(|| BckCache::build_with_pre(pack, ents, pre_fn_boxed)),
        None => {
            local_cache = BckCache::build_with_pre(pack, ents, pre_fn_boxed);
            &local_cache
        }
    };
    let tys = tyq::Tys {
        ents,
        pool,
        w: &pack.world,
        lifetimes: &pack.facts.lifetimes,
        boxed: bc.boxed,
        copy_trait: pack.world.lang_def[concorde_ty::solve_cpu::consts::lk::COPY as usize - 1],
        copy_impls: &bc.copy_impls,
        drop_adts: &bc.drop_adts,
    };
    let ar = sig::Arena {
        head,
        size,
        payload,
        sym_static: pack.facts.sym_static,
        sym_anon: pack.facts.sym_anon,
        sym_self: sig::SYM_SELF,
    };
    let cx = BckCx {
        tys,
        f: &pack.facts,
        w: &pack.world,
        ar,
        show: None,
        fn_calls: bc.fn_calls,
        timing: false,
    };
    let ids: Vec<usize> = (0..dirty_bodies.len()).collect();
    let (errs, _) = concorde_borrowck::check_subset(&cx, dirty_bodies, &ids, threads.max(1));
    if errs.is_empty() {
        return Ok(());
    }
    let mut lines = Vec::new();
    for be in &errs {
        let item = pack.facts.paths.get(be.def as usize).map_or("", |s| s.as_str());
        for e in &be.errors {
            lines.push(format!("error[E{:04}]: {} (in `{item}`)", e.code, concorde_borrowck::headline(e)));
        }
    }
    Err(lines.join("\n"))
}

/// Convenience wrapper for resident sessions holding `concorde_syntax::parse::Ast`.
pub fn check_subset_dirty(
    pack: &CheckedPack,
    ast: &concorde_syntax::parse::Ast,
    dirty_bodies: &[Arc<TypedBody>],
    threads: usize,
    cache: Option<&mut Option<BckCache>>,
) -> Result<(), String> {
    check_subset_dirty_slices(
        pack,
        ast.head.as_slice(),
        ast.size.as_slice(),
        ast.payload.as_slice(),
        dirty_bodies,
        threads,
        cache,
    )
}

/// Deep-parses every modified function body `{ ... }` without touching `CheckedPack`, so disk `--incremental` paths
/// can overlap body reparsing with `CheckedPack` / `PriorPack` loading.
fn reparse_changed_bodies(
    changed_fns: &[ChangedFnBody],
    modified_files: &[ModifiedFile],
) -> Result<Vec<ReparsedBody>, PatchOutcome> {
    let mut out = Vec::with_capacity(changed_fns.len());
    for cf in changed_fns {
        if cf.is_generic {
            return Err(PatchOutcome::NeedFallback(format!("generic fn `{}` requires monomorphization", cf.item_path)));
        }
        let Some(src_bytes) = modified_files.iter().find(|m| m.path == cf.file).and_then(|m| m.content.as_deref()) else {
            return Err(PatchOutcome::NeedFallback(format!("missing modified content for `{}`", cf.file.display())));
        };
        let reparsed = match reparse_body_tokens(src_bytes, cf.body_span) {
            Ok(r) => r,
            Err(e) => return Err(PatchOutcome::NeedFallback(format!("reparse `{}`: {e}", cf.item_path))),
        };
        out.push(reparsed);
    }
    Ok(out)
}

/// Resolves all `changed_fns` to their unique `DefId`s in `pack` (immutable borrow of `pack`, so it can run while
/// `PriorPack` finishes loading).
fn resolve_changed_fn_defs(
    pack: &CheckedPack,
    own_krates: &[u32],
    changed_fns: &[ChangedFnBody],
) -> Result<Vec<u32>, PatchOutcome> {
    let mut out = Vec::with_capacity(changed_fns.len());
    for cf in changed_fns {
        if cf.is_generic {
            return Err(PatchOutcome::NeedFallback(format!("generic fn `{}` requires monomorphization", cf.item_path)));
        }
        let Some(def_id) = resolve_changed_fn_def(pack, own_krates, cf) else {
            return Err(PatchOutcome::NeedFallback(format!("could not uniquely resolve `{}::{}`", cf.crate_name, cf.item_path)));
        };
        out.push(def_id);
    }
    Ok(out)
}

/// Typechecks pre-resolved, pre-reparsed `changed_fns` against `pack`.
fn recheck_prepared_fns(
    pack: &mut CheckedPack,
    changed_fns: &[ChangedFnBody],
    defs: &[u32],
    reparsed_bodies: &[ReparsedBody],
) -> Result<(Vec<(u32, Arc<TypedBody>)>, Vec<Arc<TypedBody>>), PatchOutcome> {
    let mut dirty_pairs: Vec<(u32, Arc<TypedBody>)> = Vec::with_capacity(changed_fns.len());
    let mut dirty_bodies: Vec<Arc<TypedBody>> = Vec::with_capacity(changed_fns.len());
    for ((cf, &def_id), reparsed) in changed_fns.iter().zip(defs).zip(reparsed_bodies) {
        match pack.recheck_reparsed_body(def_id, reparsed) {
            Ok(tb) => {
                dirty_bodies.push(tb.clone());
                dirty_pairs.push((def_id, tb));
            }
            Err(RecheckError::TypeErrors(errs)) => {
                let item = pack.facts.paths.get(def_id as usize).map_or(cf.item_path.as_str(), |s| s.as_str());
                let msgs: Vec<String> = errs
                    .iter()
                    .map(|e| format!("error: type error in `{item}`: {:?}", e.kind))
                    .collect();
                return Err(PatchOutcome::CompileError(msgs.join("\n")));
            }
            Err(RecheckError::NeedFallback(why)) => return Err(PatchOutcome::NeedFallback(why)),
        }
    }
    Ok((dirty_pairs, dirty_bodies))
}

/// Re-parses and re-typechecks all `changed_fns` against `pack`, returning `(dirty_pairs, dirty_bodies)` or a
/// `CompileError` / `NeedFallback`.
fn recheck_changed_fns(
    pack: &mut CheckedPack,
    own_krates: &[u32],
    changed_fns: &[ChangedFnBody],
    modified_files: &[ModifiedFile],
) -> Result<(Vec<(u32, Arc<TypedBody>)>, Vec<Arc<TypedBody>>), PatchOutcome> {
    let defs = resolve_changed_fn_defs(pack, own_krates, changed_fns)?;
    let reparsed = reparse_changed_bodies(changed_fns, modified_files)?;
    recheck_prepared_fns(pack, changed_fns, &defs, &reparsed)
}

/// Runs the full `BodyOnly` incremental delta pipeline (`reparse_body_tokens` -> `recheck_reparsed_body` ->
/// `check_subset` -> `lower_dirty_fns`) against a resident [`IncCapture`].
pub fn patch_body_only_resident(
    cap: &mut IncCapture,
    cfg: &Cfg,
    changed_fns: &[ChangedFnBody],
    modified_files: &[ModifiedFile],
) -> PatchOutcome {
    if changed_fns.is_empty() {
        return PatchOutcome::Patched(Vec::new());
    }
    let (dirty_pairs, dirty_bodies) = match recheck_changed_fns(&mut cap.checked_pack, &cap.own_krates, changed_fns, modified_files) {
        Ok(pair) => pair,
        Err(outcome) => return outcome,
    };

    if !cfg.no_borrowck
        && let Err(e) = check_subset_dirty(
            &cap.checked_pack,
            &cap.world.corpus.parsed.ast,
            &dirty_bodies,
            cfg.threads,
            Some(&mut cap.bck_cache),
        )
    {
        return PatchOutcome::CompileError(e);
    }

    let dump = dump_with_items(&cap.world.corpus, &cap.world.resolved, &cap.world.lowered, &[]);
    let refs = WorldRefs {
        corpus: &cap.world.corpus,
        resolved: &cap.world.resolved,
        ctx: &cap.world.ctx,
        bodies: cap.world.bodies.as_ref(),
        merged_old: &cap.world.merged_old,
    };
    let prov = Provider { ex: &cap.world.ex, refs, dump: &dump, src: &cap.src };
    let env = Env {
        facts: &cap.checked_pack.facts,
        sworld: &cap.checked_pack.world,
        dump: &dump,
        tcx: cap.checked_pack.tcx.clone(),
        ctx: Some(&cap.world.ctx),
        user_krate: cap.user_krate,
        libs: cap.lib_krates.clone(),
        target: cfg.target,
        user_file: cap.user_file.clone(),
        panic_abort: cfg.panic_abort,
        overflow_checks: cfg.overflow_checks,
        crate_kind: concorde_lower::CrateKind::Bin,
        adts: cap.adts.clone(),
        prior: None,
        ahead: None,
    };
    let mut sess = Session::new(&cap.checked_pack.facts, &cap.checked_pack.world);
    sess.sig_consts = Arc::clone(&cap.checked_pack.sig_consts);
    match lower_dirty_fns(env, sess, prov, &cap.on_prior, &cap.base_mod, dirty_pairs, cfg.opt_mode) {
        Ok(fns) => PatchOutcome::Patched(fns),
        Err(why) => PatchOutcome::NeedFallback(why),
    }
}

/// Applies re-lowered [`LoweredDirtyFn`]s from `src_path` (either `out_path` or its O(1) APFS `clonefile` backup when
/// Cargo unlinked `out_path`) to `out_path` via O(1) APFS `clonefile` + dirty-4KB-page `CodeDirectory` rehash
/// (`patch_macho_ir_fns_with_new`), placing any newly lowered helper/closure callees (`is_new == true`) directly in
/// the `__TEXT` code cave before emitting modified callers, atomically replacing `out_path` and updating `patch_map`.
pub fn apply_disk_patch(
    src_path: &Path,
    out_path: &Path,
    patch_map: &mut PatchMap,
    lowered_fns: &[LoweredDirtyFn],
) -> Result<PatchReport, String> {
    let mut patched: Vec<PatchedIrFn<'_>> = Vec::with_capacity(lowered_fns.len());
    let mut new_fns: Vec<(u32, PatchedIrFn<'_>)> = Vec::new();
    for lf in lowered_fns {
        if lf.is_new {
            new_fns.push((lf.fid, lf.as_patched()));
        } else {
            patched.push(lf.as_patched());
        }
    }
    let tmp = out_path.with_extension(format!("patch-tmp-{}", std::process::id()));
    let rep = concorde_codegen::patch::patch_macho_ir_fns_with_new(src_path, &tmp, patch_map, &patched, &new_fns)
        .map_err(|e| format!("incremental binary patch: {e}"))?;
    std::fs::rename(&tmp, out_path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("rename patched binary: {e}")
    })?;
    Ok(rep)
}

/// Classifies `changed` files on disk against saved `FileFingerprint`s for `--incremental` builds, returning the
/// already-loaded `prev_fps` so callers can update modified entries in place without re-reading `fp-*.ccfp` from disk.
pub fn classify_disk_changes_with_fps(
    inc_dir: &Path,
    key: u128,
    crate_name: &str,
    changed: &[PathBuf],
) -> Option<(IncEdit, Vec<ModifiedFile>, Vec<concorde_front::FileFingerprint>)> {
    let fp_path = inc_dir.join(format!("fp-{key:032x}.ccfp"));
    let prev_fps = concorde_front::FileFingerprint::load_all(&fp_path).ok()?;
    let mut modified = Vec::with_capacity(changed.len());
    for p in changed {
        if !p.extension().is_some_and(|e| e == "rs") {
            return None;
        }
        let content = std::fs::read(p).ok()?;
        let (cn, mp) = prev_fps
            .iter()
            .find(|f| f.path == *p)
            .map(|f| (f.crate_name.clone(), f.mod_path.clone()))
            .unwrap_or_else(|| (crate_name.to_string(), String::new()));
        modified.push(ModifiedFile { path: p.clone(), crate_name: cn, mod_path: mp, content: Some(content) });
    }
    let edit = concorde_front::inc_diff::classify_edit(&prev_fps, &modified);
    Some((edit, modified, prev_fps))
}

/// Updates ONLY the modified `.rs` file entries inside an already-loaded `fps` list and saves `<inc_dir>/fp-<key>.ccfp`
/// atomically (avoiding a redundant `FileFingerprint::load_all` disk read after [`classify_disk_changes_with_fps`]).
pub fn update_disk_fingerprints_loaded(
    inc_dir: &Path,
    key: u128,
    mut fps: Vec<concorde_front::FileFingerprint>,
    modified: &[ModifiedFile],
) {
    let fp_path = inc_dir.join(format!("fp-{key:032x}.ccfp"));
    let inputs: Vec<(PathBuf, String, String, Vec<u8>)> = modified
        .iter()
        .filter_map(|m| {
            let bytes = m.content.clone().or_else(|| std::fs::read(&m.path).ok())?;
            Some((m.path.clone(), m.crate_name.clone(), m.mod_path.clone(), bytes))
        })
        .collect();
    if let Ok(updated) = concorde_front::inc_diff::fingerprint_files(&inputs) {
        for u in updated {
            if let Some(slot) = fps.iter_mut().find(|f| f.path == u.path) {
                *slot = u;
            } else {
                fps.push(u);
            }
        }
        let _ = concorde_front::FileFingerprint::save_all(&fp_path, &fps);
    }
}

/// Zero-GPU on-disk `--incremental` `BodyOnly` pipeline (`< 12 ms` end-to-end!):
/// 1. Loads `CheckedPack` (`2.36 ms`) in parallel with `PriorPack` (with embedded `AdtTable` + `attr_bits`) +
///    `PatchMap`, seeds `pack.tcx` from `prior.tcx` (strict append-only superset containing both typeck and
///    `AdtTable` `known::apply` types with zero ID collisions!), and runs `recheck_reparsed_body` (`0.15 ms`, zero
///    GPU) -> fails fast with exact diagnostics on genuine type errors, or returns `Fallback` on macro/unseen-import.
/// 2. Opens zero-copy `mmap` `sig::Arena` (`ast-*.ccast`, `0.05 ms`) and runs `concorde_borrowck::check_subset`.
/// 3. Runs `concorde_lower::lower_dirty_fns_pack_only` (`~1 ms`) -> `apply_disk_patch` (`patch_macho_ir_fns` O(1) APFS
///    `clonefile` + dirty-4KB-page `CodeDirectory` rehash, `~1 ms`), and persists updated `PatchMap` (`~0.15 ms`).
pub fn patch_disk_body_only(
    sess: &IncSession,
    cfg: &Cfg,
    base_bin: &Path,
    changed_fns: &[ChangedFnBody],
    modified: &[ModifiedFile],
) -> Result<DiskPatchResult, String> {
    let Some(cp_path) = sess.checked_pack.as_deref() else {
        return Ok(DiskPatchResult::Fallback("no cached CheckedPack".into()));
    };
    let own_krates: &[u32] = if sess.own_krates.is_empty() { std::slice::from_ref(&sess.user_krate) } else { &sess.own_krates };
    let (Some(prior_path), Some(pm_path)) = (sess.prior_pack.as_deref(), sess.patch_map.as_deref()) else {
        // Even without PriorPack/PatchMap, still fast-fail genuine type errors in `< 3 ms` when `pack.tcx` is populated.
        if let Ok(mut pack) = CheckedPack::load_trusted(cp_path)
            && pack.tcx.n_ents() > 1
            && let Err(PatchOutcome::CompileError(e)) = recheck_changed_fns(&mut pack, own_krates, changed_fns, modified)
        {
            return Err(e);
        }
        return Ok(DiskPatchResult::Fallback("missing cached PriorPack / PatchMap".into()));
    };

    // Single-owner transfer of host-only `(Prior, ModuleBuf)` loaded with `ctx: None` on a scoped thread.
    struct SendPrior(concorde_lower::prior::Prior, ModuleBuf);
    // SAFETY: loaded with `ctx: None` (pure CPU host-only buffers) and moved whole across a single `join()` boundary.
    unsafe impl Send for SendPrior {}

    let t_total = std::time::Instant::now();
    // Overlap all 3 independent sidecar loads in parallel (`CheckedPack::load_trusted`, zero-copy `PriorPack` +
    // `prior.tcx.freeze()`, and `PatchMap::load`), and while `PriorPack` finishes loading run `reparse_changed_bodies`,
    // `BckCx::fn_calls_and_boxed`, `MappedSigArena::open`, and `lib_krates` build on the driver thread (`0.0 ms`
    // critical path)! Note: `resolve_changed_fn_defs` MUST run AFTER `pack.tcx = prior.tcx.clone()` below because
    // disk `CheckedPack` strips its duplicate `tcx` (`n_ents() == 1`) and `self_ty_matches` reads `pack.tcx` for impl
    // methods (e.g. `rustc_span::ErrorGuaranteed::raise_fatal`).
    let (pack_res, pre_fn_boxed, pre_arena, pre_reparsed, lib_krates, prior_res, pm_res) =
        std::thread::scope(|s| {
            let h_prior = s.spawn(|| -> Result<SendPrior, String> {
                let (mut prior, base_mod) = PriorPack::load_for_dirty_patch(prior_path)?;
                prior.tcx.freeze();
                Ok(SendPrior(prior, base_mod))
            });
            let h_pm = s.spawn(|| PatchMap::load(pm_path));
            let pk = CheckedPack::load_trusted(cp_path);
            let pre_fn_boxed = if !cfg.no_borrowck {
                pk.as_ref().ok().map(|p| BckCx::fn_calls_and_boxed(&p.facts))
            } else {
                None
            };
            let pre_arena = if !cfg.no_borrowck {
                sess.sig_arena.as_deref().map(MappedSigArena::open)
            } else {
                None
            };
            let pre_reparsed = reparse_changed_bodies(changed_fns, modified);
            let lib_krates: Arc<[LibKrate]> = sess
                .lib_krates
                .iter()
                .map(|l| LibKrate {
                    krate: l.krate,
                    file: l.file.clone(),
                    root: l.root.clone(),
                    overflow_checks: l.overflow_checks,
                    disambiguator: l.disambiguator,
                    optimize: l.optimize,
                })
                .collect::<Vec<_>>()
                .into();
            let pr = h_prior.join().unwrap_or_else(|_| Err("PriorPack loader thread panicked".into()));
            let pm = h_pm.join().unwrap_or_else(|_| Err("PatchMap loader thread panicked".into()));
            (pk, pre_fn_boxed, pre_arena, pre_reparsed, lib_krates, pr, pm)
        });
    let load_ms = t_total.elapsed().as_secs_f64() * 1e3;

    let mut pack = match pack_res {
        Ok(p) => p,
        Err(e) => return Ok(DiskPatchResult::Fallback(format!("load CheckedPack: {e}"))),
    };
    let SendPrior(prior, base_mod) = match prior_res {
        Ok(v) => v,
        Err(e) => return Ok(DiskPatchResult::Fallback(format!("load PriorPack: {e}"))),
    };
    let mut patch_map = match pm_res {
        Ok(v) => v,
        Err(e) => return Ok(DiskPatchResult::Fallback(format!("load PatchMap: {e}"))),
    };
    // `prior.tcx` is already frozen inside `h_prior` and is an append-only superset of `pack.tcx` (including all
    // `AdtTable` / `known::apply` types): O(1) `Arc::clone` into `pack.tcx` BEFORE `resolve_changed_fn_defs` and
    // `recheck_reparsed_body` so impl-method resolution (`self_ty_matches`) sees every ADT type ID!
    if prior.tcx.n_ents() >= pack.tcx.n_ents() {
        pack.tcx = prior.tcx.clone();
    }
    let defs = match resolve_changed_fn_defs(&pack, own_krates, changed_fns) {
        Ok(d) => d,
        Err(PatchOutcome::CompileError(e)) => return Err(e),
        Err(PatchOutcome::NeedFallback(why)) => return Ok(DiskPatchResult::Fallback(why)),
        Err(PatchOutcome::Patched(_)) => unreachable!(),
    };
    let reparsed = match pre_reparsed {
        Ok(r) => r,
        Err(PatchOutcome::CompileError(e)) => return Err(e),
        Err(PatchOutcome::NeedFallback(why)) => return Ok(DiskPatchResult::Fallback(why)),
        Err(PatchOutcome::Patched(_)) => unreachable!(),
    };

    let t_recheck = std::time::Instant::now();
    let (dirty_pairs, dirty_bodies) = match recheck_prepared_fns(&mut pack, changed_fns, &defs, &reparsed) {
        Ok(pair) => pair,
        Err(PatchOutcome::CompileError(e)) => return Err(e),
        Err(PatchOutcome::NeedFallback(why)) => return Ok(DiskPatchResult::Fallback(why)),
        Err(PatchOutcome::Patched(_)) => unreachable!(),
    };
    let recheck_ms = t_recheck.elapsed().as_secs_f64() * 1e3;
    if dirty_pairs.is_empty() {
        return Ok(DiskPatchResult::Fallback("no dirty functions to patch".into()));
    }
    // Freeze `pack.tcx` once after dirty body recheck so both `borrowck::tyq::Snapshot::from_tcx(&pack.tcx)` and
    // `PackDirtyEnv { tcx: pack.tcx.clone() }` share `base_ents`/`base_pool` via O(1) `Arc::clone` instead of
    // duplicating ~500k type entries twice on `rustc`-scale worlds!
    pack.tcx.freeze();

    // Move all full (uncompacted) cached `TypedBody`s out of `pack.entries` (`!ty.is_empty()` — zero-copy O(1) moves
    // since `check_subset_dirty_slices` never reads `pack.entries`!) plus `dirty_pairs`'s closures into `check_sess`,
    // so `&pack` is immutable and NLL borrowck overlaps in parallel with `lower_dirty_fns_pack_only`!
    let mut aux_bodies: FxMap<u32, Arc<TypedBody>> = FxMap::default();
    let mut aux_closures: FxMap<u32, (u32, u32)> = FxMap::default();
    for ent in &mut pack.entries {
        if !ent.typed.ty.is_empty() && !dirty_pairs.iter().any(|&(d, _)| d == ent.def) {
            let tb = std::mem::take(&mut ent.typed);
            for cl in &tb.closures {
                aux_closures.insert(cl.def, (ent.def, cl.node));
            }
            aux_bodies.insert(ent.def, Arc::new(tb));
        }
    }
    for (def, tb) in &dirty_pairs {
        for cl in &tb.closures {
            aux_closures.insert(cl.def, (*def, cl.node));
        }
    }
    let on_prior = OnPrior::same_world(prior);

    enum BckOutcome {
        Ok,
        CompileErr(String),
        Fallback(String),
    }

    let (bck_res, bck_ms, lower_res, lower_ms) = std::thread::scope(|s| {
        let pack_ref = &pack;
        let dirty_bodies_ref = &dirty_bodies;
        let do_bck = !cfg.no_borrowck;
        let bck_threads = cfg.threads;
        let h_bck = do_bck.then(|| {
            s.spawn(move || {
                let t_bck = std::time::Instant::now();
                let res = match pre_arena {
                    None => BckOutcome::Fallback("missing cached sig_arena for borrowck".into()),
                    Some(Err(why)) => BckOutcome::Fallback(format!("load sig_arena: {why}")),
                    Some(Ok(arena)) => {
                        let (head, size, payload) = arena.slices();
                        match check_subset_dirty_slices_with_pre(
                            pack_ref,
                            head,
                            size,
                            payload,
                            dirty_bodies_ref,
                            bck_threads,
                            None,
                            pre_fn_boxed,
                        ) {
                            Ok(()) => BckOutcome::Ok,
                            Err(e) => BckOutcome::CompileErr(e),
                        }
                    }
                };
                (res, t_bck.elapsed().as_secs_f64() * 1e3)
            })
        });
        let t_lower = std::time::Instant::now();
        let env = PackDirtyEnv {
            facts: &pack_ref.facts,
            sworld: &pack_ref.world,
            tcx: pack_ref.tcx.clone(),
            user_krate: sess.user_krate,
            user_file: sess.user_file.clone(),
            target: cfg.target,
            panic_abort: cfg.panic_abort,
            overflow_checks: cfg.overflow_checks,
            libs: lib_krates,
        };
        let mut check_sess = Session::new(&pack_ref.facts, &pack_ref.world);
        check_sess.sig_consts = Arc::clone(&pack_ref.sig_consts);
        if !aux_bodies.is_empty() || !aux_closures.is_empty() {
            check_sess.fill_shared(aux_bodies, aux_closures);
        }
        let lower_res = lower_dirty_fns_pack_only(env, check_sess, &on_prior, &base_mod, dirty_pairs, cfg.opt_mode);
        let lower_ms = t_lower.elapsed().as_secs_f64() * 1e3;
        let (bck_res, bck_ms) = match h_bck {
            Some(h) => h.join().unwrap_or_else(|_| (BckOutcome::Fallback("borrowck thread panicked".into()), 0.0)),
            None => (BckOutcome::Ok, 0.0),
        };
        (bck_res, bck_ms, lower_res, lower_ms)
    });
    match bck_res {
        BckOutcome::Ok => {}
        BckOutcome::CompileErr(e) => return Err(e),
        BckOutcome::Fallback(why) => return Ok(DiskPatchResult::Fallback(why)),
    }
    let lowered_fns = match lower_res {
        Ok(fns) => fns,
        Err(why) => return Ok(DiskPatchResult::Fallback(why)),
    };

    let t_apply = std::time::Instant::now();
    let rep = match apply_disk_patch(base_bin, Path::new(&cfg.out), &mut patch_map, &lowered_fns) {
        Ok(r) => r,
        Err(why) => return Ok(DiskPatchResult::Fallback(why)),
    };
    let apply_ms = t_apply.elapsed().as_secs_f64() * 1e3;
    if cfg.timings {
        eprintln!(
            "[incremental] body-only patch: load={load_ms:.1}ms recheck={recheck_ms:.1}ms bck={bck_ms:.1}ms \
             lower={lower_ms:.1}ms apply={apply_ms:.1}ms (total={:.1}ms)",
            t_total.elapsed().as_secs_f64() * 1e3
        );
    }
    if !cfg.pm_host && !cfg.in_memory {
        // One-shot CLI fast-path exit: skip synchronous single-threaded drop of `CheckedPack`/`Prior`/`ModuleBuf`.
        std::mem::forget((pack, on_prior, base_mod));
    }
    Ok(DiskPatchResult::Patched(rep, Box::new(patch_map)))
}

/// Zero-GPU on-disk `--incremental` `BodyOnly` checker for `check_only` (`concorde cargo check` / `concorde check`):
/// loads `CheckedPack` (`~2.3 ms`), runs `recheck_changed_fns` (fast-failing genuine type errors), and runs
/// `check_subset_dirty_slices` over zero-copy `mmap` `sig::Arena` (`0.05 ms`, fast-failing genuine borrow errors).
pub fn check_disk_body_only(
    sess: &IncSession,
    cfg: &Cfg,
    changed_fns: &[ChangedFnBody],
    modified: &[ModifiedFile],
) -> Result<DiskCheckResult, String> {
    let Some(cp_path) = sess.checked_pack.as_deref() else {
        return Ok(DiskCheckResult::Fallback("no cached CheckedPack".into()));
    };
    let own_krates: &[u32] =
        if sess.own_krates.is_empty() { std::slice::from_ref(&sess.user_krate) } else { &sess.own_krates };
    let (pack_res, reparsed_res, pre_arena) = std::thread::scope(|s| {
        let h_prep = s.spawn(|| {
            let reparsed = reparse_changed_bodies(changed_fns, modified);
            let arena = if !cfg.no_borrowck {
                sess.sig_arena.as_deref().map(MappedSigArena::open)
            } else {
                None
            };
            (reparsed, arena)
        });
        let pk = CheckedPack::load_trusted(cp_path);
        let (reparsed, arena) = h_prep.join().unwrap_or_else(|_| {
            (Err(PatchOutcome::NeedFallback("body reparse thread panicked".into())), None)
        });
        (pk, reparsed, arena)
    });
    let mut pack = match pack_res {
        Ok(p) => p,
        Err(e) => return Ok(DiskCheckResult::Fallback(format!("load CheckedPack: {e}"))),
    };
    let defs = match resolve_changed_fn_defs(&pack, own_krates, changed_fns) {
        Ok(d) => d,
        Err(PatchOutcome::CompileError(e)) => return Err(e),
        Err(PatchOutcome::NeedFallback(why)) => return Ok(DiskCheckResult::Fallback(why)),
        Err(PatchOutcome::Patched(_)) => unreachable!(),
    };
    let reparsed = match reparsed_res {
        Ok(r) => r,
        Err(PatchOutcome::CompileError(e)) => return Err(e),
        Err(PatchOutcome::NeedFallback(why)) => return Ok(DiskCheckResult::Fallback(why)),
        Err(PatchOutcome::Patched(_)) => unreachable!(),
    };
    let (dirty_pairs, dirty_bodies) = match recheck_prepared_fns(&mut pack, changed_fns, &defs, &reparsed) {
        Ok(pair) => pair,
        Err(PatchOutcome::CompileError(e)) => return Err(e),
        Err(PatchOutcome::NeedFallback(why)) => return Ok(DiskCheckResult::Fallback(why)),
        Err(PatchOutcome::Patched(_)) => unreachable!(),
    };
    if dirty_pairs.is_empty() {
        return Ok(DiskCheckResult::Fallback("no dirty functions to check".into()));
    }
    pack.tcx.freeze();
    if !cfg.no_borrowck {
        let arena = match pre_arena {
            None => return Ok(DiskCheckResult::Fallback("missing cached sig_arena for borrowck".into())),
            Some(Err(why)) => return Ok(DiskCheckResult::Fallback(format!("load sig_arena: {why}"))),
            Some(Ok(a)) => a,
        };
        let (head, size, payload) = arena.slices();
        if let Err(e) = check_subset_dirty_slices(&pack, head, size, payload, &dirty_bodies, cfg.threads, None) {
            return Err(e);
        }
    }
    if !cfg.pm_host && !cfg.in_memory {
        // One-shot CLI fast-path exit: skip synchronous single-threaded drop of `CheckedPack`.
        std::mem::forget((pack, dirty_pairs, dirty_bodies));
    }
    Ok(DiskCheckResult::Clean)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mapped_sig_arena_roundtrips_zero_copy_and_rejects_bad_magic() {
        let dir = std::env::temp_dir().join(format!("concorde-sigarena-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("ast.ccast");

        save_sig_arena_slices(&path, &[11, 22, 33], &[1, 2, 3], &[100, 200, 300]).unwrap();

        let mapped = MappedSigArena::open(&path).unwrap();
        let (h, s, p) = mapped.slices();
        assert_eq!(h, &[11, 22, 33]);
        assert_eq!(s, &[1, 2, 3]);
        assert_eq!(p, &[100, 200, 300]);

        let bad = dir.join("bad.ccast");
        crate::inc::write_atomic(&bad, b"NOPE1234").unwrap();
        assert!(MappedSigArena::open(&bad).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolve_changed_fn_def_handles_inherent_and_trait_impl_methods_and_ambiguity() {
        use concorde_check::exec::Verdict;
        use concorde_check::facts::Facts;
        use concorde_check::inc_pack::CrateStamp;
        use concorde_resolve::consts::{NONE, dk};
        use concorde_ty::consts::tk;
        use concorde_ty::dump::DefPaths;
        use concorde_ty::solve_cpu::world::DefInfo;
        use concorde_ty::solve_cpu::{Tcx, World};

        // Defs:
        // 0: crate `rustc_span`
        // 1: struct `rustc_span::ErrorGuaranteed`
        // 2: inherent impl `rustc_span::{impl#0}` for `ErrorGuaranteed`
        // 3: method `rustc_span::{impl#0}::raise_fatal`
        // 4: trait `core::fmt::Display` (krate 0)
        // 5: trait impl `rustc_span::{impl#1}` for `Display for &mut ErrorGuaranteed`
        // 6: method `rustc_span::{impl#1}::fmt`
        // 7: free fn `rustc_span::main`
        // 8: second inherent impl `rustc_span::{impl#2}` for `ErrorGuaranteed` (tests ambiguity fallback)
        // 9: method `rustc_span::{impl#2}::dup_method`
        // 10: third inherent impl `rustc_span::{impl#3}` for `ErrorGuaranteed`
        // 11: method `rustc_span::{impl#3}::dup_method`
        let mut tcx = Tcx::from_frozen_tables(&[[0; 4]; 1], &[0]);
        let eg_ty = tcx.adt(1, &[]);
        let ref_mut_eg = tcx.mk(tk::REF_MUT, eg_ty, 0);
        tcx.freeze();

        let syms: Vec<String> = vec![
            "".into(),
            "rustc_span".into(),
            "ErrorGuaranteed".into(),
            "raise_fatal".into(),
            "Display".into(),
            "fmt".into(),
            "main".into(),
            "dup_method".into(),
        ];
        let mut world = World::default();
        world.defs = vec![
            DefInfo { kind: dk::MOD, parent: NONE, name: 1, node: 0 },
            DefInfo { kind: dk::STRUCT, parent: 0, name: 2, node: 0 },
            DefInfo { kind: dk::IMPL, parent: 0, name: NONE, node: 0 },
            DefInfo { kind: dk::ASSOC_FN, parent: 2, name: 3, node: 0 },
            DefInfo { kind: dk::TRAIT, parent: NONE, name: 4, node: 0 },
            DefInfo { kind: dk::IMPL, parent: 0, name: NONE, node: 0 },
            DefInfo { kind: dk::ASSOC_FN, parent: 5, name: 5, node: 0 },
            DefInfo { kind: dk::FN, parent: 0, name: 6, node: 0 },
            DefInfo { kind: dk::IMPL, parent: 0, name: NONE, node: 0 },
            DefInfo { kind: dk::ASSOC_FN, parent: 8, name: 7, node: 0 },
            DefInfo { kind: dk::IMPL, parent: 0, name: NONE, node: 0 },
            DefInfo { kind: dk::ASSOC_FN, parent: 10, name: 7, node: 0 },
        ];
        world.ty_of = vec![0, eg_ty, eg_ty, 0, 0, ref_mut_eg, 0, 0, eg_ty, 0, eg_ty, 0];
        world.impl_trait = vec![NONE, NONE, NONE, NONE, NONE, 4, NONE, NONE, NONE, NONE, NONE, NONE];
        world.gen_total = vec![0; world.defs.len()];
        world.gen_own = vec![0; world.defs.len()];

        let raw_strs = [
            "rustc_span",
            "rustc_span::ErrorGuaranteed",
            "rustc_span::{impl#0}",
            "rustc_span::{impl#0}::raise_fatal",
            "core::fmt::Display",
            "rustc_span::{impl#1}",
            "rustc_span::{impl#1}::fmt",
            "rustc_span::main",
            "rustc_span::{impl#2}",
            "rustc_span::{impl#2}::dup_method",
            "rustc_span::{impl#3}",
            "rustc_span::{impl#3}::dup_method",
        ];
        let mut seg = Vec::with_capacity(raw_strs.len());
        let mut text = Vec::new();
        for s in raw_strs {
            let lo = text.len() as u32;
            text.extend_from_slice(s.as_bytes());
            seg.push((lo, text.len() as u32));
        }
        let paths = DefPaths::from_raw_parts(vec![NONE; raw_strs.len()], seg, text, vec![0; raw_strs.len()]);
        let mut facts = Facts::default();
        facts.syms = syms;
        facts.paths = paths;
        facts.krate = vec![1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1];

        let bodies: Vec<TypedBody> = [3u32, 6, 7, 9, 11]
            .into_iter()
            .map(|def| TypedBody { def, ..Default::default() })
            .collect();
        let verdicts = vec![Verdict::Clean; bodies.len()];
        let pack = CheckedPack::new(
            "aarch64-apple-darwin",
            vec![CrateStamp { krate: 1, name: "rustc_span".into(), edition: 2024, fingerprint: 0 }],
            facts,
            world,
            tcx,
            bodies,
            verdicts,
        );

        let mk_cf = |item_path: &str| ChangedFnBody {
            file: PathBuf::from("lib.rs"),
            crate_name: "rustc_span".into(),
            item_path: item_path.into(),
            old_body_hash: 1,
            new_body_hash: 2,
            body_span: (0, 2),
            is_generic: false,
            is_inline_attr: false,
            is_pub: true,
        };

        // Inherent impl method (matches `rustc_span::ErrorGuaranteed::raise_fatal`).
        assert_eq!(resolve_changed_fn_def(&pack, &[1], &mk_cf("impl(ErrorGuaranteed)#0::raise_fatal")), Some(3));
        // Trait impl method with `&'a mut Self` + module-qualified trait path.
        assert_eq!(
            resolve_changed_fn_def(&pack, &[1], &mk_cf("impl(fmt::Display for &'a mut ErrorGuaranteed)#0::fmt")),
            Some(6)
        );
        // Wrong trait name must NOT resolve to the trait impl or inherent impl.
        assert_eq!(resolve_changed_fn_def(&pack, &[1], &mk_cf("impl(Debug for &mut ErrorGuaranteed)#0::fmt")), None);
        assert_eq!(resolve_changed_fn_def(&pack, &[1], &mk_cf("impl(&mut ErrorGuaranteed)#0::fmt")), None);
        // Free function still resolves directly.
        assert_eq!(resolve_changed_fn_def(&pack, &[1], &mk_cf("main")), Some(7));
        // Ambiguous duplicate impls in the same module must fall back soundly (`None`).
        assert_eq!(resolve_changed_fn_def(&pack, &[1], &mk_cf("impl(ErrorGuaranteed)#0::dup_method")), None);

        // Disk `CheckedPack` saves an empty 1-entry `tcx` until seeded from `prior.tcx`; impl methods MUST be
        // resolved only after `pack.tcx = prior.tcx.clone()` (regression guard for `rustc_span` deep patch).
        let mut pack = pack;
        let full_tcx = std::mem::replace(&mut pack.tcx, Tcx::from_frozen_tables(&[[0; 4]; 1], &[0]));
        assert_eq!(resolve_changed_fn_def(&pack, &[1], &mk_cf("impl(ErrorGuaranteed)#0::raise_fatal")), None);
        pack.tcx = full_tcx;
        assert_eq!(resolve_changed_fn_def(&pack, &[1], &mk_cf("impl(ErrorGuaranteed)#0::raise_fatal")), Some(3));
    }

    #[test]
    fn checked_pack_sig_consts_roundtrip_into_dirty_session() {
        use concorde_check::inc_pack::{CheckedPack, CrateStamp};
        use concorde_check::typed::TypedBody;
        use concorde_ty::solve_cpu::{Tcx, World};

        let dir = std::env::temp_dir().join(format!("concorde-sig-consts-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let pack_path = dir.join("checked-sig.cckp");

        let mut sig_consts: FxMap<(u32, u32), Arc<TypedBody>> = FxMap::default();
        let mut tb = TypedBody::default();
        tb.def = 42;
        tb.ty = vec![99];
        tb.ret = 7;
        sig_consts.insert((42, 99), Arc::new(tb));

        let facts = concorde_check::facts::Facts::default();
        let world = World::default();
        let tcx = Tcx::from_frozen_tables(&[[0; 4]; 1], &[0]);
        let crates = vec![CrateStamp { krate: 0, name: "app".into(), edition: 2024, fingerprint: 1 }];
        CheckedPack::save_parts_with_sig_consts(
            &pack_path,
            "aarch64-apple-darwin",
            &crates,
            &facts,
            &world,
            &tcx,
            &[],
            &sig_consts,
            100,
        )
        .expect("save_parts_with_sig_consts");

        let loaded = CheckedPack::load_trusted(&pack_path).expect("load_trusted");
        let mut sess = Session::new(&loaded.facts, &loaded.world);
        sess.sig_consts = Arc::clone(&loaded.sig_consts);
        let got = sess.sig_consts.get(&(42, 99)).expect("restored sig_const entry");
        assert_eq!((got.def, got.ty.as_slice(), got.ret), (42, [99].as_slice(), 7));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
