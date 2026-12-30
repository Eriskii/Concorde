//! Binary `CheckedPack` persistence & sub-millisecond incremental body re-checking (Wave 57).
//!
//! Two complementary workflows share the same [`CheckedPack`] representation:
//! 1. **Precompiled prefix packs (`std` / library `.cpack`)**: [`CheckedPack::save`] and [`CheckedPack::load`]
//!    persist a crate prefix's [`World`], [`Facts`], frozen [`Tcx`], and checked [`TypedBody`]/[`Verdict`] entries
//!    with zero external dependencies and deterministic byte-exact output. [`check_with_prefix`] and
//!    [`check_world_with_prefix`] seed `Tcx` and the checked body map from `prefix_pack` and check ONLY the new or
//!    dirty crate(s).
//! 2. **Sub-millisecond `BodyOnly` incremental re-check**: [`CheckedPack::check_dirty_bodies`] (and its non-mutating
//!    peer [`CheckedPack::check_dirty_bodies_readonly`]) typecheck ONLY the `K` modified functions directly against
//!    the resident frozen `Facts` + `World` + `Tcx` in `< 0.5 ms` with zero disk I/O (usable both by `--incremental`
//!    and by pure in-memory `watch --in-memory` sessions).

pub(crate) mod codec;
mod reparse;
#[cfg(test)]
mod tests;

pub use codec::{decode_sig_consts_blob, encode_sig_consts_blob};
pub use reparse::closure_subtree_hash;

use crate::ast::Body;
use crate::cx::{Chk, Lang};
use crate::errors::TypeErr;
use crate::exec::{self, Verdict};
use crate::facts::Facts;
use crate::merge::{Base, Export, Import};
use crate::prep::{self, BodySrc, WorldRefs};
use crate::typed::TypedBody;
use concorde_resolve::consts::dk;
use concorde_ty::consts::ty;
use concorde_ty::solve_cpu::tcx::FxMap;
use concorde_ty::solve_cpu::{Solver, Tcx, World};
use std::path::Path;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

/// Binary magic bytes identifying a `CheckedPack` payload.
pub const PACK_MAGIC: [u8; 6] = *b"CCKP\x00\x01";
/// Binary schema version for [`CheckedPack`] (`v4`: parallel 5-section bulk-LE layout with `sig_consts` persistence).
pub const PACK_VERSION: u32 = 4;

/// Failure mode returned by [`CheckedPack::recheck_reparsed_body`].
#[derive(Clone, Debug)]
pub enum RecheckError {
    /// The edited function body has real type error(s); report directly without falling back.
    TypeErrors(Vec<TypeErr>),
    /// The edited body requires full front-end expansion/resolution (macro invocation, nested item, or newly
    /// referenced `use`-imported path not in the cached pack); caller should fall back to `FromPrefix`/`Full`.
    NeedFallback(String),
}

/// Fingerprint stamp for one crate included in a [`CheckedPack`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CrateStamp {
    pub krate: u32,
    pub name: String,
    pub edition: u16,
    pub fingerprint: u64,
}

/// One checked body cached inside a [`CheckedPack`].
#[derive(Clone)]
pub struct CheckedEntry {
    pub def: u32,
    pub verdict: Verdict,
    pub typed: TypedBody,
}

/// Persistent & in-memory-resident checked prefix state (`World` + `Facts` + frozen `Tcx` + checked bodies).
pub struct CheckedPack {
    /// Target triple or build tag (e.g. `"aarch64-apple-darwin"`).
    pub target: String,
    /// Fingerprints of all crates covered by this pack.
    pub crates: Vec<CrateStamp>,
    /// Number of defs covered by this prefix (`world.defs.len()`).
    pub prefix_defs: u32,
    /// Next available closure stand-in DefId (`>= world.defs.len()`).
    pub next_closure_def: u32,
    pub facts: Facts,
    pub world: World,
    pub tcx: Tcx,
    pub entries: Vec<CheckedEntry>,
    pub by_def: FxMap<u32, usize>,
    /// Checked anonymous consts of item signatures (`(owner_def, header_node) -> Arc<TypedBody>`), matching
    /// [`crate::session::Session::sig_consts`].
    pub sig_consts: Arc<FxMap<(u32, u32), Arc<TypedBody>>>,
    lang: OnceLock<Lang>,
    sym_by_name: OnceLock<FxMap<String, u32>>,
}

/// Per-body result returned by [`CheckedPack::check_dirty_bodies`].
#[derive(Clone)]
pub struct DirtyBodyDelta {
    pub def: u32,
    pub verdict: Verdict,
    pub typed: TypedBody,
    /// True if checking this body interned new types/lists into `Tcx`.
    pub changed_types: bool,
}

/// Aggregate result of [`CheckedPack::check_dirty_bodies`].
pub struct DirtyCheckOut {
    pub deltas: Vec<DirtyBodyDelta>,
    pub check_ms: f64,
    pub new_types: usize,
    pub panics: usize,
}

impl DirtyCheckOut {
    /// True if any re-checked body is not [`Verdict::Clean`].
    pub fn has_errors(&self) -> bool {
        self.deltas.iter().any(|d| d.verdict != Verdict::Clean)
    }

    /// Collects all structured type errors across the re-checked bodies as `(def, &TypeErr)`.
    pub fn errors(&self) -> Vec<(u32, &TypeErr)> {
        self.deltas
            .iter()
            .flat_map(|d| d.typed.errors.iter().map(move |e| (d.def, e)))
            .collect()
    }
}

/// Aggregate result of [`check_with_prefix`].
pub struct PrefixCheckOut {
    pub typed: Vec<TypedBody>,
    pub verdicts: Vec<Verdict>,
    pub reused_bodies: usize,
    pub checked_bodies: usize,
    pub reuse_ms: f64,
    pub check_ms: f64,
    pub panics: usize,
}

/// Combined tables and check results returned by [`check_world_with_prefix`].
pub struct WorldPrefixOut {
    pub facts: Facts,
    pub world: World,
    pub tcx: Tcx,
    pub out: PrefixCheckOut,
}

impl CheckedPack {
    /// Builds a new [`CheckedPack`] from owned tables, interner, and checked bodies.
    /// Freezes `tcx` so subsequent clones for incremental checking are O(1) zero-copy `Arc` clones.
    pub fn new(
        target: impl Into<String>,
        crates: Vec<CrateStamp>,
        facts: Facts,
        world: World,
        mut tcx: Tcx,
        typed: Vec<TypedBody>,
        verdicts: Vec<Verdict>,
    ) -> CheckedPack {
        debug_assert_eq!(typed.len(), verdicts.len());
        tcx.freeze();
        let prefix_defs = world.defs.len() as u32;
        let mut next_closure_def = prefix_defs;
        let mut entries = Vec::with_capacity(typed.len());
        let mut by_def = FxMap::default();
        by_def.reserve(typed.len());
        for (tb, v) in typed.into_iter().zip(verdicts) {
            for cl in &tb.closures {
                if cl.def != crate::ast::NONE && cl.def >= next_closure_def {
                    next_closure_def = cl.def + 1;
                }
            }
            let def = tb.def;
            let idx = entries.len();
            entries.push(CheckedEntry { def, verdict: v, typed: tb });
            by_def.insert(def, idx);
        }
        if next_closure_def > prefix_defs {
            crate::closure::note_closures_used(next_closure_def - prefix_defs);
        }
        CheckedPack {
            target: target.into(),
            crates,
            prefix_defs,
            next_closure_def,
            facts,
            world,
            tcx,
            entries,
            by_def,
            sig_consts: Arc::default(),
            lang: OnceLock::new(),
            sym_by_name: OnceLock::new(),
        }
    }

    /// Attaches checked signature anonymous consts (`Session::sig_consts`) to this pack, updating
    /// `next_closure_def` for any closure stand-in DefIds inside those const bodies.
    pub fn with_sig_consts(mut self, sig_consts: Arc<FxMap<(u32, u32), Arc<TypedBody>>>) -> Self {
        self.set_sig_consts(sig_consts);
        self
    }

    /// Replaces the checked signature anonymous consts stored in this pack, advancing `next_closure_def` past any
    /// closure stand-in DefIds present inside them.
    pub fn set_sig_consts(&mut self, sig_consts: Arc<FxMap<(u32, u32), Arc<TypedBody>>>) {
        let mut next = self.next_closure_def.max(self.prefix_defs);
        for tb in sig_consts.values() {
            for cl in &tb.closures {
                if cl.def != crate::ast::NONE && cl.def >= next {
                    next = cl.def + 1;
                }
            }
        }
        if next > self.prefix_defs {
            crate::closure::note_closures_used(next - self.prefix_defs);
        }
        self.next_closure_def = next;
        self.sig_consts = sig_consts;
    }

    /// Constructs a [`CheckedPack`] from already-decoded raw components (used by [`crate::world_store`]).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_raw_parts(
        target: String,
        crates: Vec<CrateStamp>,
        prefix_defs: u32,
        next_closure_def: u32,
        facts: Facts,
        world: World,
        tcx: Tcx,
        entries: Vec<CheckedEntry>,
        by_def: FxMap<u32, usize>,
    ) -> CheckedPack {
        CheckedPack {
            target,
            crates,
            prefix_defs,
            next_closure_def,
            facts,
            world,
            tcx,
            entries,
            by_def,
            sig_consts: Arc::default(),
            lang: OnceLock::new(),
            sym_by_name: OnceLock::new(),
        }
    }

    /// Serializes this pack to a deterministic byte vector with trailing FNV-1a64 integrity checksum.
    pub fn to_bytes(&self) -> Vec<u8> {
        codec::encode_pack(self)
    }

    /// Deserializes a pack from bytes, validating magic, schema version, bounds, and integrity checksum.
    pub fn from_bytes(bytes: &[u8]) -> Result<CheckedPack, String> {
        codec::decode_pack(bytes)
    }

    /// Deserializes a pack from bytes whose integrity was already verified by an outer container (e.g. `.cpack`),
    /// skipping the redundant payload checksum pass while still validating magic, schema, and section bounds.
    pub fn from_bytes_trusted(bytes: &[u8]) -> Result<CheckedPack, String> {
        codec::decode_pack_trusted(bytes)
    }

    /// Atomically writes `bytes` to `path` (temp sibling + rename).
    fn save_bytes(path: &Path, bytes: &[u8]) -> Result<(), String> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| format!("CheckedPack::save mkdir: {e}"))?;
        }
        let tmp = path.with_extension(format!("cpack.tmp.{}", std::process::id()));
        std::fs::write(&tmp, bytes).map_err(|e| format!("CheckedPack::save write: {e}"))?;
        std::fs::rename(&tmp, path).map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            format!("CheckedPack::save rename: {e}")
        })
    }

    /// Atomically writes this pack to `path` (temp sibling + rename).
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), String> {
        Self::save_bytes(path.as_ref(), &self.to_bytes())
    }

    /// Atomically serializes and writes a pack directly from borrowed tables and entries (zero cloning),
    /// allowing callers to overlap pack serialization with downstream stages such as codegen.
    #[allow(clippy::too_many_arguments)]
    pub fn save_parts(
        path: impl AsRef<Path>,
        target: &str,
        crates: &[CrateStamp],
        facts: &Facts,
        world: &World,
        tcx: &Tcx,
        entries: &[CheckedEntry],
        next_closure_def: u32,
    ) -> Result<(), String> {
        let empty = FxMap::default();
        Self::save_parts_with_sig_consts(path, target, crates, facts, world, tcx, entries, &empty, next_closure_def)
    }

    /// Atomically serializes and writes a pack directly from borrowed tables, entries, and checked signature consts
    /// (`Session::sig_consts`) with zero cloning.
    #[allow(clippy::too_many_arguments)]
    pub fn save_parts_with_sig_consts(
        path: impl AsRef<Path>,
        target: &str,
        crates: &[CrateStamp],
        facts: &Facts,
        world: &World,
        tcx: &Tcx,
        entries: &[CheckedEntry],
        sig_consts: &FxMap<(u32, u32), Arc<TypedBody>>,
        next_closure_def: u32,
    ) -> Result<(), String> {
        let prefix_defs = world.defs.len() as u32;
        let mut next = next_closure_def.max(prefix_defs);
        for tb in sig_consts.values() {
            for cl in &tb.closures {
                if cl.def != crate::ast::NONE && cl.def >= next {
                    next = cl.def + 1;
                }
            }
        }
        let bytes = codec::encode_pack_parts(target, crates, prefix_defs, next, facts, world, tcx, entries, sig_consts);
        Self::save_bytes(path.as_ref(), &bytes)
    }

    /// Loads and verifies a [`CheckedPack`] from disk using zero-copy `mmap` (`MappedFile`).
    pub fn load(path: impl AsRef<Path>) -> Result<CheckedPack, String> {
        let mapped = concorde_load::MappedFile::open(path.as_ref())
            .map_err(|e| format!("CheckedPack::load mmap: {e}"))?;
        Self::from_bytes(mapped.as_slice())
    }

    /// Loads a trusted [`CheckedPack`] from disk via zero-copy `mmap` without re-hashing the payload.
    pub fn load_trusted(path: impl AsRef<Path>) -> Result<CheckedPack, String> {
        let mapped = concorde_load::MappedFile::open(path.as_ref())
            .map_err(|e| format!("CheckedPack::load_trusted mmap: {e}"))?;
        Self::from_bytes_trusted(mapped.as_slice())
    }

    /// Looks up a cached body entry by `DefId` in O(1).
    #[inline]
    pub fn get(&self, def: u32) -> Option<&CheckedEntry> {
        self.by_def.get(&def).map(|&i| &self.entries[i])
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Checks whether all `expected` crate stamps match this pack's recorded prefix stamps.
    #[cfg(test)]
    pub fn verify_crates(&self, expected: &[CrateStamp]) -> bool {
        expected.iter().all(|want| {
            self.crates
                .iter()
                .any(|have| have.name == want.name && have.edition == want.edition && have.fingerprint == want.fingerprint)
        })
    }

    /// Cached [`Lang`] lookup table built once lazily from `self.facts`.
    #[inline]
    pub fn lang(&self) -> &Lang {
        self.lang.get_or_init(|| Lang::new(&self.facts))
    }

    /// Inserts or replaces a cached body entry in place.
    pub fn upsert_entry(&mut self, def: u32, verdict: Verdict, typed: TypedBody) {
        if let Some(&idx) = self.by_def.get(&def) {
            self.entries[idx] = CheckedEntry { def, verdict, typed };
        } else {
            let idx = self.entries.len();
            self.entries.push(CheckedEntry { def, verdict, typed });
            self.by_def.insert(def, idx);
        }
    }

    /// Single-function / `K`-function incremental re-check (`BodyOnly` edits):
    ///
    /// Typechecks ONLY `dirty` against the cached frozen `Facts`, `World`, and `Tcx`, merges any newly interned
    /// types into `self.tcx` (zero-cost when `Delta::is_empty()`), and updates `self.entries` in place for every
    /// re-checked body.
    pub fn check_dirty_bodies(&mut self, dirty: Vec<Body>) -> DirtyCheckOut {
        self.check_dirty_impl(dirty, true)
    }

    /// Non-mutating variant of [`Self::check_dirty_bodies`] (leaves `self.tcx` and `self.entries` untouched).
    pub fn check_dirty_bodies_readonly(&self, dirty: Vec<Body>) -> DirtyCheckOut {
        let t0 = Instant::now();
        if dirty.is_empty() {
            return DirtyCheckOut { deltas: Vec::new(), check_ms: 0.0, new_types: 0, panics: 0 };
        }
        let lang = self.lang();
        let n_defs = self.world.defs.len() as u32;
        let mut scratch_tcx = self.tcx.clone();
        let mut next_cl = self.next_closure_def.max(n_defs);
        let (deltas, new_types, panics) =
            run_dirty_groups(&self.facts, &self.world, &mut scratch_tcx, lang, &mut next_cl, dirty);
        DirtyCheckOut { deltas, check_ms: t0.elapsed().as_secs_f64() * 1e3, new_types, panics }
    }

    fn check_dirty_impl(&mut self, dirty: Vec<Body>, commit: bool) -> DirtyCheckOut {
        let t0 = Instant::now();
        if dirty.is_empty() {
            return DirtyCheckOut { deltas: Vec::new(), check_ms: 0.0, new_types: 0, panics: 0 };
        }
        self.tcx.freeze();
        // Ensure `lang` is initialized before taking `&self.facts`/`&self.world`/`&mut self.tcx` separately.
        let _ = self.lang.get_or_init(|| Lang::new(&self.facts));
        let lang = self.lang.get().expect("initialized above");
        let n_defs = self.world.defs.len() as u32;
        self.next_closure_def = self.next_closure_def.max(n_defs);
        let (deltas, new_types, panics) = run_dirty_groups(
            &self.facts,
            &self.world,
            &mut self.tcx,
            lang,
            &mut self.next_closure_def,
            dirty,
        );
        if new_types > 0 {
            self.tcx.freeze();
        }
        if self.next_closure_def > n_defs {
            crate::closure::note_closures_used(self.next_closure_def - n_defs);
        }
        if commit {
            for d in &deltas {
                self.upsert_entry(d.def, d.verdict.clone(), d.typed.clone());
            }
        }
        DirtyCheckOut { deltas, check_ms: t0.elapsed().as_secs_f64() * 1e3, new_types, panics }
    }
}

/// Checks `dirty` bodies grouped by crate so `Solver::set_krate` stays warm within each group.
fn run_dirty_groups(
    facts: &Facts,
    world: &World,
    dst_tcx: &mut Tcx,
    lang: &Lang,
    next_closure_def: &mut u32,
    dirty: Vec<Body>,
) -> (Vec<DirtyBodyDelta>, usize, usize) {
    let n = dirty.len();
    let n_defs = world.defs.len() as u32;
    let mut slots: Vec<Option<DirtyBodyDelta>> = (0..n).map(|_| None).collect();
    let mut owned: Vec<Option<Body>> = dirty.into_iter().map(Some).collect();

    // Group indices by crate while preserving order within each crate.
    let mut groups: Vec<(u32, Vec<usize>)> = Vec::new();
    for (idx, b_opt) in owned.iter().enumerate() {
        let def = b_opt.as_ref().unwrap().def;
        let kr = facts.krate.get(def as usize).copied().unwrap_or(u32::MAX);
        if let Some(g) = groups.iter_mut().find(|(k, _)| *k == kr) {
            g.1.push(idx);
        } else {
            groups.push((kr, vec![idx]));
        }
    }

    let mut panics = 0usize;
    let before_ents = dst_tcx.n_ents();

    for (_, idxs) in groups {
        let base = Base::of(dst_tcx);
        let group_bodies: Vec<Body> = idxs.iter().map(|&i| owned[i].take().unwrap()).collect();
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let refs: Vec<&Body> = group_bodies.iter().collect();
            let solver = Solver::new(world, dst_tcx.clone());
            let mut chk = Chk::new(facts, world, solver, lang, refs);
            chk.run();
            let (mut typed, verdicts) = chk.typed_with_verdicts(false);
            let mut exp = Export::new(&chk.s.tcx, base);
            exp.closure_min = n_defs;
            for tb in &mut typed {
                exp.body(tb);
            }
            let delta = exp.finish();
            (typed, verdicts, delta)
        }));
        match res {
            Ok((mut typed, verdicts, delta)) => {
                let mut changed_flags = vec![false; typed.len()];
                if !delta.is_empty() {
                    for (pos, fl) in delta.body_needs_fix.iter().copied().enumerate() {
                        if pos < changed_flags.len() {
                            changed_flags[pos] = fl;
                        }
                    }
                    let mut imp = Import::new(dst_tcx, base, *next_closure_def);
                    let map = imp.chunk(&delta);
                    *next_closure_def = *imp.state().next_closure_mut();
                    for (pos, tb) in typed.iter_mut().enumerate() {
                        map.body_at(pos, tb);
                    }
                }
                for (((idx, b), mut tb), (v, ch)) in
                    idxs.into_iter().zip(group_bodies).zip(typed).zip(verdicts.into_iter().zip(changed_flags))
                {
                    let def = b.def;
                    tb.body = b;
                    slots[idx] = Some(DirtyBodyDelta { def, verdict: v, typed: tb, changed_types: ch });
                }
            }
            Err(_) => {
                // Retry body-by-body to isolate any panicking body.
                for (idx, b) in idxs.into_iter().zip(group_bodies) {
                    let def = b.def;
                    let single = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let solver = Solver::new(world, dst_tcx.clone());
                        let mut chk = Chk::new(facts, world, solver, lang, vec![&b]);
                        chk.run();
                        let (mut typed, verdicts) = chk.typed_with_verdicts(false);
                        let mut exp = Export::new(&chk.s.tcx, base);
                        exp.closure_min = n_defs;
                        exp.body(&mut typed[0]);
                        let delta = exp.finish();
                        (typed.remove(0), verdicts.into_iter().next().unwrap(), delta)
                    }));
                    match single {
                        Ok((mut tb, v, delta)) => {
                            let ch = !delta.is_empty();
                            if ch {
                                let mut imp = Import::new(dst_tcx, base, *next_closure_def);
                                let map = imp.chunk(&delta);
                                *next_closure_def = *imp.state().next_closure_mut();
                                map.body_at(0, &mut tb);
                            }
                            tb.body = b;
                            slots[idx] = Some(DirtyBodyDelta { def, verdict: v, typed: tb, changed_types: ch });
                        }
                        Err(_) => {
                            panics += 1;
                            let tb = TypedBody {
                                body: b,
                                def,
                                unsupported: Some("solver panic".into()),
                                ..Default::default()
                            };
                            slots[idx] = Some(DirtyBodyDelta {
                                def,
                                verdict: Verdict::Unsupported("solver panic".into()),
                                typed: tb,
                                changed_types: false,
                            });
                        }
                    }
                }
            }
        }
    }

    let new_types = dst_tcx.n_ents().saturating_sub(before_ents);
    let deltas = slots.into_iter().map(|s| s.expect("every dirty body filled")).collect();
    (deltas, new_types, panics)
}

/// Returns `true` iff `dst` contains an exact bit-identical copy of `prefix`'s entries and pool as its prefix.
fn tcx_prefix_matches(prefix: &Tcx, dst: &Tcx) -> bool {
    let pv = prefix.view();
    let dv = dst.view();
    let p_ents = pv.base_ents.len() + pv.own_ents.len();
    let d_ents = dv.base_ents.len() + dv.own_ents.len();
    let p_pool = pv.base_pool.len() + pv.own_pool.len();
    let d_pool = dv.base_pool.len() + dv.own_pool.len();
    if d_ents < p_ents || d_pool < p_pool {
        return false;
    }
    // Fast pointer-equality path when `dst` was cloned from a frozen `prefix`.
    if pv.own_ents.is_empty()
        && pv.own_pool.is_empty()
        && std::ptr::eq(pv.base_ents.as_ptr(), dv.base_ents.as_ptr())
        && pv.base_ents.len() == dv.base_ents.len()
        && std::ptr::eq(pv.base_pool.as_ptr(), dv.base_pool.as_ptr())
        && pv.base_pool.len() == dv.base_pool.len()
    {
        return true;
    }
    let get_ent = |v: &concorde_ty::interner::TcxView<'_>, i: usize| -> [u32; 4] {
        if i < v.base_ents.len() { v.base_ents[i] } else { v.own_ents[i - v.base_ents.len()] }
    };
    let get_pool = |v: &concorde_ty::interner::TcxView<'_>, i: usize| -> u32 {
        if i < v.base_pool.len() { v.base_pool[i] } else { v.own_pool[i - v.base_pool.len()] }
    };
    for i in 0..p_ents {
        if get_ent(&pv, i) != get_ent(&dv, i) {
            return false;
        }
    }
    for i in 0..p_pool {
        if get_pool(&pv, i) != get_pool(&dv, i) {
            return false;
        }
    }
    true
}

/// Checks `bodies` reusing every clean body from `prefix_pack` whose crate is not in `dirty_crates`,
/// seeding `tcx` from `prefix_pack.tcx` when empty and checking ONLY the dirty or uncached bodies.
pub fn check_with_prefix(
    world: &World,
    facts: &Facts,
    tcx: &mut Tcx,
    bodies: Vec<Body>,
    prefix_pack: &CheckedPack,
    dirty_crates: &[u32],
    threads: usize,
) -> PrefixCheckOut {
    let t_reuse = Instant::now();
    if tcx.n_ents() <= ty::UNIT as usize + 1 && prefix_pack.tcx.n_ents() > ty::UNIT as usize + 1 {
        *tcx = prefix_pack.tcx.clone();
    }
    let n = bodies.len();
    let mut out_typed: Vec<Option<TypedBody>> = (0..n).map(|_| None).collect();
    let mut out_verdicts: Vec<Option<Verdict>> = (0..n).map(|_| None).collect();
    let mut reused_pos: Vec<usize> = Vec::new();
    let mut reused_typed: Vec<TypedBody> = Vec::new();
    let mut dirty_pos: Vec<usize> = Vec::new();
    let mut dirty_bodies: Vec<Body> = Vec::new();

    for (idx, b) in bodies.into_iter().enumerate() {
        let kr = facts.krate.get(b.def as usize).copied().unwrap_or(u32::MAX);
        let is_dirty = dirty_crates.contains(&kr);
        if !is_dirty && let Some(ent) = prefix_pack.get(b.def) {
            reused_pos.push(idx);
            reused_typed.push(ent.typed.clone());
            out_verdicts[idx] = Some(ent.verdict.clone());
        } else {
            dirty_pos.push(idx);
            dirty_bodies.push(b);
        }
    }

    let reused_bodies = reused_pos.len();
    if !reused_typed.is_empty() && !tcx_prefix_matches(&prefix_pack.tcx, tcx) {
        // Re-intern reused bodies' types from `prefix_pack.tcx` into `tcx` cleanly via `merge`.
        let prim_base = Base { n_types: ty::UNIT + 1, pool: 1 };
        let mut exp = Export::new(&prefix_pack.tcx, prim_base);
        exp.closure_min = u32::MAX;
        for tb in &mut reused_typed {
            exp.body(tb);
        }
        let delta = exp.finish();
        if !delta.is_empty() {
            let mut imp = Import::new(tcx, prim_base, u32::MAX);
            let map = imp.chunk(&delta);
            for (pos, tb) in reused_typed.iter_mut().enumerate() {
                map.body_at(pos, tb);
            }
        }
    }
    for (idx, tb) in reused_pos.into_iter().zip(reused_typed) {
        out_typed[idx] = Some(tb);
    }
    let reuse_ms = t_reuse.elapsed().as_secs_f64() * 1e3;

    let checked_bodies = dirty_bodies.len();
    let (check_ms, panics) = if dirty_bodies.is_empty() {
        (0.0, 0)
    } else {
        let run = exec::run_typed(facts, world, tcx, dirty_bodies, 16_000, 64, threads.max(1));
        for ((idx, tb), v) in dirty_pos.into_iter().zip(run.typed).zip(run.verdicts) {
            out_typed[idx] = Some(tb);
            out_verdicts[idx] = Some(v);
        }
        (run.check_ms + run.import_ms + run.fix_ms, run.panics)
    };

    PrefixCheckOut {
        typed: out_typed.into_iter().map(|x| x.expect("typed slot filled")).collect(),
        verdicts: out_verdicts.into_iter().map(|x| x.expect("verdict slot filled")).collect(),
        reused_bodies,
        checked_bodies,
        reuse_ms,
        check_ms,
        panics,
    }
}

/// High-level front-end entrypoint: builds solver tables for `front_world`, prepares ONLY bodies belonging to
/// `dirty_crates` (skipping flattening & checking of all clean prefix bodies already cached in `prefix_pack`),
/// checks those dirty bodies, and merges them with `prefix_pack`'s cached prefix results.
pub fn check_world_with_prefix(
    front_world: &mut concorde_front::World,
    prefix_pack: &CheckedPack,
    dirty_crates: &[u32],
    threads: usize,
) -> Result<WorldPrefixOut, String> {
    let dump = prep::dump_with_items(&front_world.corpus, &front_world.resolved, &front_world.lowered, &[]);
    let prepared = prep::prepare_world(front_world, &dump, &[], threads.max(1));
    let facts = prepared.facts;
    let world = prepared.sworld;
    let mut tcx = prepared.tcx;

    // Collect dirty crate body-bearing defs (and reuse clean prefix entries directly from `prefix_pack`).
    let mut dirty_defs: Vec<u32> = Vec::new();
    for (d, info) in world.defs.iter().enumerate() {
        let def = d as u32;
        if !matches!(info.kind, dk::FN | dk::ASSOC_FN | dk::CONST | dk::ASSOC_CONST | dk::STATIC) {
            continue;
        }
        let kr = facts.krate.get(d).copied().unwrap_or(u32::MAX);
        if dirty_crates.contains(&kr) {
            dirty_defs.push(def);
        }
    }

    let mut src = BodySrc::new(front_world)?;
    let batch = {
        let refs = WorldRefs {
            corpus: &front_world.corpus,
            resolved: &front_world.resolved,
            ctx: &front_world.ctx,
            bodies: front_world.bodies.as_ref(),
            merged_old: &front_world.merged_old,
        };
        prep::prepare_batch(
            &mut front_world.ex,
            &refs,
            &dump,
            &mut src,
            &facts,
            &world,
            &dirty_defs,
            threads.max(1),
        )?
    };

    // Build combined body list: cached prefix entries (zero flattening!) + newly prepared dirty bodies.
    let mut all_bodies: Vec<Body> = Vec::with_capacity(prefix_pack.entries.len() + batch.bodies.len());
    for ent in &prefix_pack.entries {
        let kr = facts.krate.get(ent.def as usize).copied().unwrap_or(u32::MAX);
        if !dirty_crates.contains(&kr) {
            // Placeholder carrying only `def`; `check_with_prefix` reuses `ent.typed` directly without checking.
            all_bodies.push(Body { def: ent.def, ..Default::default() });
        }
    }
    all_bodies.extend(batch.bodies);

    let out = check_with_prefix(&world, &facts, &mut tcx, all_bodies, prefix_pack, dirty_crates, threads);
    Ok(WorldPrefixOut { facts, world, tcx, out })
}
