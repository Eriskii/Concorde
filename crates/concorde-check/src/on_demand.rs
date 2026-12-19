//! Demand-driven, lock-free per-def body type checking (`Session::on_demand`).
//!
//! On normal builds, eager `exec::run_typed_shared` checks 100% of `own` crates (user + non-registry local libs)
//! while `std`/registry defs remain unchecked until reachability-driven lowering requests them via `Session::ensure`
//! or `Session::body_or_check`.
//!
//! Each def is prepared and checked at most once across all lowering shards via a per-def `OnceLock`:
//! - Closures created inside an on-demand body `owner` receive deterministic bit-packed DefIds
//!   (`ON_DEMAND_CLOSURE_BIT | (owner << 9) | ord`), making results 100% order-independent under multi-threading and
//!   `CONCORDE_CHAOS=1`, and enabling O(1) lock-free `OnDemand::closure(def)` lookup across all shards and `SymCx`.
//! - Types interned during checking are exported as a compact `merge::Delta` relative to the frozen `base_tcx` shared
//!   by every lowering shard. Zero-delta bodies (`CheckedDef::Closed`) are shared directly via `Arc<TypedBody>` with
//!   zero per-shard rewriting; non-empty deltas are imported once into each requesting shard's `Tcx` (~1 us).

use crate::ast::{Body, NONE, k};
use crate::cx::{Chk, ChkScratch, Lang};
use crate::exec::typed_node;
use crate::facts::Facts;
use crate::merge::{Base, Delta, Export, Import, ImportState};
use crate::prep::{deleg_body, flatten, for_await, locals, records};
use crate::session::Provider;
use crate::typed::TypedBody;
use concorde_expand::expand::ExpandScratch;
use concorde_expand::syntax_glue::Syn;
use concorde_resolve::consts::{NS_VALUE, dk, res};
use concorde_resolve::query::Query;
use concorde_ty::consts::{CONST_TAG, UNSET, tk};
use concorde_ty::solve_cpu::tcx::FxMap;
use concorde_ty::solve_cpu::{Solver, Tcx, World};
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, RwLock};
use std::time::Instant;

/// Bit flag tagging deterministic on-demand closure stand-in DefIds (`0x4000_0000 | (owner << 9) | ord`).
pub const ON_DEMAND_CLOSURE_BIT: u32 = 1 << 30;
/// Bit flag for rare overflow on-demand closures (`owner >= 1 << 20` or `> 512` closures in one body).
const OVERFLOW_CLOSURE_BIT: u32 = 1 << 29;
const CLOSURE_SHIFT: u32 = 9;
const CLOSURE_CAP: usize = 1 << CLOSURE_SHIFT; // 512 closures per packed body
const CLOSURE_MASK: u32 = (1 << CLOSURE_SHIFT) - 1;
const MAX_PACKED_DEF: u32 = 1 << (29 - CLOSURE_SHIFT); // 1,048,576 defs

enum CheckedDef {
    /// Body referenced only `base_tcx` type IDs (empty `Delta`): shared directly across all shards with zero rewrite.
    Closed {
        tb: Arc<TypedBody>,
        /// For packed on-demand closure DefIds: `closure_nodes[ord] = closure AST node` (or `NONE`).
        closure_nodes: Box<[u32]>,
    },
    /// Body interned new types relative to `base`: each shard imports `delta` into its own `Tcx` once.
    Delta {
        tb: TypedBody,
        delta: Delta,
        closure_nodes: Box<[u32]>,
    },
}

impl CheckedDef {
    #[inline]
    fn closure_nodes(&self) -> &[u32] {
        match self {
            CheckedDef::Closed { closure_nodes, .. } | CheckedDef::Delta { closure_nodes, .. } => closure_nodes,
        }
    }
}

/// Per-lowering-shard reusable checker state for [`OnDemand`]: keeps up to 16 per-crate `(Solver, ChkScratch)` pairs
/// in LRU order so call-graph traversal alternating across `std`/`core`/`alloc`/registry crates never triggers
/// `Solver::set_krate`'s `cache_clear()`.
#[derive(Default)]
pub(crate) struct ShardCheckCache<'w> {
    solvers: Vec<(u32, Solver<'w>, ChkScratch)>,
    rec_buf: Vec<(u32, u32)>,
    imp_stack: Vec<u32>,
    imp_tys: Vec<u32>,
    imp_lists: Vec<u32>,
    syn: Option<Syn>,
    exp_scr: ExpandScratch,
}

impl<'w> ShardCheckCache<'w> {
    const MAX_CRATES: usize = 16;

    fn take_for(&mut self, krate: u32, w: &'w World, base_tcx: &Tcx) -> (Solver<'w>, ChkScratch, bool) {
        if let Some(pos) = self.solvers.iter().position(|(k, _, _)| *k == krate) {
            let (_, s, sc) = self.solvers.remove(pos);
            return (s, sc, true);
        }
        if self.solvers.len() >= Self::MAX_CRATES {
            let (_, s, sc) = self.solvers.remove(0);
            return (s, sc, false);
        }
        (Solver::new(w, base_tcx.clone()), ChkScratch::default(), false)
    }

    fn put_back(&mut self, krate: u32, s: Solver<'w>, sc: ChkScratch) {
        if self.solvers.len() >= Self::MAX_CRATES {
            self.solvers.remove(0);
        }
        self.solvers.push((krate, s, sc));
    }
}

/// Shared, lock-free on-demand checker attached to [`crate::session::Session::on_demand`].
pub struct OnDemand {
    /// Frozen base interner shared by all lowering shards (`env.tcx` right before lowering).
    base_tcx: Tcx,
    /// Prefix bounds of `base_tcx` (`Base::of(&base_tcx)`).
    base: Base,
    /// Per-def lock-free cache indexed by real `def < n_defs` (boxed: 16 B/slot instead of ~550 B inline).
    slots: Vec<OnceLock<Option<Box<CheckedDef>>>>,
    /// Shared `Lang` (and its `deref_adts`/`coerce_adts` caches) across all lowering shards.
    lang: OnceLock<Lang>,
    /// Well-known `for await` / `do yeet` defs, resolved once lazily only if an on-demand body has `b.wk == true`.
    wk_defs: OnceLock<[u32; for_await::N_WK]>,
    /// Overflow closure allocator & table (`owner >= MAX_PACKED_DEF` or `> 512` closures in a single body).
    overflow_next: AtomicU32,
    overflow_closures: RwLock<FxMap<u32, (u32, u32)>>,
    /// Diagnostics / counters (relaxed).
    pub checked_count: AtomicUsize,
    pub closed_count: AtomicUsize,
    pub delta_count: AtomicUsize,
    pub missing_count: AtomicUsize,
    pub lazy_parsed_count: AtomicUsize,
    pub check_ns: AtomicU64,
}

impl OnDemand {
    /// Creates an on-demand checker over `base_tcx` for real defs `0..n_defs`.
    /// Call `p.tcx.freeze()` before cloning `p.tcx` into `base_tcx` so cloning is O(1) zero-copy.
    pub fn new(mut base_tcx: Tcx, n_defs: usize) -> Arc<OnDemand> {
        base_tcx.freeze();
        let base = Base::of(&base_tcx);
        let mut slots = Vec::with_capacity(n_defs);
        slots.resize_with(n_defs, OnceLock::new);
        Arc::new(OnDemand {
            base_tcx,
            base,
            slots,
            lang: OnceLock::new(),
            wk_defs: OnceLock::new(),
            overflow_next: AtomicU32::new(0),
            overflow_closures: RwLock::new(FxMap::default()),
            checked_count: AtomicUsize::new(0),
            closed_count: AtomicUsize::new(0),
            delta_count: AtomicUsize::new(0),
            missing_count: AtomicUsize::new(0),
            lazy_parsed_count: AtomicUsize::new(0),
            check_ns: AtomicU64::new(0),
        })
    }

    /// Exports every on-demand body checked so far (and all of their closure mappings) into `dst_tcx` (which must
    /// extend `base_tcx`). Used by shared-world proc-macro host handoff (`pm/share.rs`) so the program inherits the
    /// host's checked `std` bodies without checking all 54.5k `std` bodies eagerly.
    pub fn snapshot_into(&self, dst_tcx: &mut Tcx) -> (FxMap<u32, Arc<TypedBody>>, FxMap<u32, (u32, u32)>) {
        let mut typed = FxMap::default();
        let mut closures = FxMap::default();
        let mut stack = Vec::new();
        let mut m_tys = Vec::new();
        let mut m_lists = Vec::new();
        for (def, slot) in self.slots.iter().enumerate() {
            let Some(Some(cd)) = slot.get() else { continue };
            let (tb, _) = self.materialize(cd, dst_tcx, &mut stack, &mut m_tys, &mut m_lists);
            for c in &tb.closures {
                closures.insert(c.def, (def as u32, c.node));
            }
            typed.insert(def as u32, tb);
        }
        (typed, closures)
    }

    /// Returns `Some((owner_def, closure_node))` if `def` is an on-demand closure stand-in DefId (O(1) lock-free for
    /// all packed defs).
    #[inline]
    pub fn closure(&self, def: u32) -> Option<(u32, u32)> {
        if def & ON_DEMAND_CLOSURE_BIT == 0 {
            return None;
        }
        if def & OVERFLOW_CLOSURE_BIT != 0 {
            return self.overflow_closures.read().unwrap_or_else(|e| e.into_inner()).get(&def).copied();
        }
        let packed = def & !(ON_DEMAND_CLOSURE_BIT | OVERFLOW_CLOSURE_BIT);
        let owner = packed >> CLOSURE_SHIFT;
        let ord = (packed & CLOSURE_MASK) as usize;
        let cd = self.slots.get(owner as usize)?.get()?.as_deref()?;
        let node = *cd.closure_nodes().get(ord)?;
        (node != NONE).then_some((owner, node))
    }

    /// Lock-free O(1) lookup for an already-checked zero-delta body (valid in every shard's `Tcx` without rewriting).
    #[inline]
    pub fn get_closed(&self, def: u32) -> Option<Arc<TypedBody>> {
        match self.slots.get(def as usize)?.get()?.as_deref()? {
            CheckedDef::Closed { tb, .. } => Some(tb.clone()),
            CheckedDef::Delta { .. } => None,
        }
    }

    /// Materializes `def`'s already-checked `TypedBody` into `dst_tcx` (for `mangle::SymCx` / symbol naming).
    /// Returns `None` if `def` has not been checked yet or had no body.
    pub fn materialize_if_checked(&self, def: u32, dst_tcx: &mut Tcx) -> Option<Arc<TypedBody>> {
        let cd = self.slots.get(def as usize)?.get()?.as_deref()?;
        let (mut stack, mut m_tys, mut m_lists) = (Vec::new(), Vec::new(), Vec::new());
        Some(self.materialize(cd, dst_tcx, &mut stack, &mut m_tys, &mut m_lists).0)
    }

    /// Summary statistics: `(checked, closed, delta, missing, summed_ms)`.
    pub fn stats(&self) -> (usize, usize, usize, usize, f64) {
        let checked = self.checked_count.load(Ordering::Relaxed);
        let closed = self.closed_count.load(Ordering::Relaxed);
        let delta = self.delta_count.load(Ordering::Relaxed);
        let missing = self.missing_count.load(Ordering::Relaxed);
        let ms = self.check_ns.load(Ordering::Relaxed) as f64 / 1e6;
        (checked, closed, delta, missing, ms)
    }

    /// Materializes `cd` into `dst_tcx`, returning `(typed_body, is_closed)`.
    fn materialize(
        &self,
        cd: &CheckedDef,
        dst_tcx: &mut Tcx,
        imp_stack: &mut Vec<u32>,
        imp_tys: &mut Vec<u32>,
        imp_lists: &mut Vec<u32>,
    ) -> (Arc<TypedBody>, bool) {
        match cd {
            CheckedDef::Closed { tb, .. } => (tb.clone(), true),
            CheckedDef::Delta { tb, delta, .. } => {
                let mut out = tb.clone();
                // `closure_base = u32::MAX` + empty `delta.closures` preserves deterministic on-demand closure DefIds.
                let state = ImportState::new(self.base, u32::MAX);
                let stack = std::mem::take(imp_stack);
                let mut imp = Import::resume_with_stack(dst_tcx, state, stack);
                imp.chunk_into_body(delta, &mut out, imp_tys, imp_lists);
                let (_, stack) = imp.into_parts();
                *imp_stack = stack;
                (Arc::new(out), false)
            }
        }
    }

    /// Ensures `def` is checked (at most once across all threads) and materializes its `TypedBody` into `dst_tcx`.
    /// Returns `Some((tb, is_closed))` or `None` when `def` has no preparable body.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn check_and_materialize<'w>(
        &self,
        def: u32,
        f: &'w Facts,
        w: &'w World,
        prov: &Provider<'_>,
        dst_tcx: &mut Tcx,
        cache: &mut ShardCheckCache<'w>,
    ) -> Option<(Arc<TypedBody>, bool)> {
        let slot = self.slots.get(def as usize)?;
        if let Some(cached) = slot.get() {
            return cached.as_deref().map(|cd| {
                self.materialize(cd, dst_tcx, &mut cache.imp_stack, &mut cache.imp_tys, &mut cache.imp_lists)
            });
        }
        let cached = slot.get_or_init(|| {
            let t0 = Instant::now();
            let Some(body) = self.prepare_one(prov, f, w, def, cache) else {
                self.missing_count.fetch_add(1, Ordering::Relaxed);
                return None;
            };
            let lang = self.lang.get_or_init(|| Lang::new(f));
            let cd = self.check_body_inner(def, body, f, w, lang, cache);
            self.checked_count.fetch_add(1, Ordering::Relaxed);
            self.check_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            Some(Box::new(cd))
        });
        cached.as_deref().map(|cd| {
            self.materialize(cd, dst_tcx, &mut cache.imp_stack, &mut cache.imp_tys, &mut cache.imp_lists)
        })
    }

    /// Checks a single already-prepared `Body` directly (for unit tests without an `Expander`).
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn check_prepared<'w>(
        &self,
        def: u32,
        body: Body,
        f: &'w Facts,
        w: &'w World,
        dst_tcx: &mut Tcx,
        cache: &mut ShardCheckCache<'w>,
    ) -> Option<(Arc<TypedBody>, bool)> {
        let slot = self.slots.get(def as usize)?;
        let cached = slot.get_or_init(|| {
            let t0 = Instant::now();
            let lang = self.lang.get_or_init(|| Lang::new(f));
            let cd = self.check_body_inner(def, body, f, w, lang, cache);
            self.checked_count.fetch_add(1, Ordering::Relaxed);
            self.check_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            Some(Box::new(cd))
        });
        cached.as_deref().map(|cd| {
            self.materialize(cd, dst_tcx, &mut cache.imp_stack, &mut cache.imp_tys, &mut cache.imp_lists)
        })
    }

    /// Prepares (parses lazily if skipped by `Options::lazy_std_bodies`, flattens, and applies GPU body path records
    /// or lock-free CPU `query_cpu` resolution) a single body-bearing def lock-free from `prov`.
    fn prepare_one(
        &self,
        prov: &Provider<'_>,
        facts: &Facts,
        sworld: &World,
        def: u32,
        cache: &mut ShardCheckCache<'_>,
    ) -> Option<Body> {
        let kd = sworld.kind(def);
        if !matches!(kd, dk::FN | dk::ASSOC_FN | dk::CONST | dk::ASSOC_CONST | dk::STATIC)
            || sworld.kind(sworld.parent(def)) == dk::FOREIGN_MOD
        {
            return None;
        }
        let node = sworld.defs[def as usize].node;
        let tok_lo = prov.refs.corpus.parsed.ast.tok_lo.as_slice();
        let &tok = tok_lo.get(node as usize)?;
        let &fnode = prov.src.fn_by_tok.get(&tok)?;
        let arena = &prov.ex.arena;
        let mut body = if matches!(arena.kind(fnode as usize), k::REUSE | k::REUSE_ITEM) {
            let x = facts.deleg.get(&def)?;
            if !x.error.is_empty() {
                return None;
            }
            let mut db = deleg_body::deleg_body(prov.ex, prov.refs.merged_old, facts, def, x).ok()?;
            let leaf = arena.children(prov.refs.merged_old[x.reuse as usize] as usize).find(|&c| arena.kind(c) == k::FN_BODY);
            if let (Some(br), Some(&ti)) = (prov.refs.bodies, leaf.and_then(|l| prov.src.leaf_rec.get(&(l as u32)))) {
                let blocks = facts.block_traits.get(&def).map_or(&[][..], Vec::as_slice);
                records::apply_with_buf(
                    &mut db.body,
                    br.of(ti as usize),
                    blocks,
                    prov.refs.merged_old,
                    &sworld.defs,
                    &mut cache.rec_buf,
                );
            } else {
                resolve_one_cpu(prov, facts, sworld, &mut db.body);
            }
            deleg_body::finish(&mut db);
            db.body
        } else {
            let want_kind = if matches!(kd, dk::CONST | dk::ASSOC_CONST | dk::STATIC) { k::CONST_INIT } else { k::FN_BODY };
            let leaf = arena.children(fnode as usize).find(|&c| arena.kind(c) == want_kind)? as u32;
            let (mut b, was_lazy) = if prov.ex.body_root.contains_key(&leaf) {
                let b = if want_kind == k::CONST_INIT {
                    flatten::flatten_const(prov.ex, fnode, leaf, def)?
                } else {
                    flatten::flatten_fn(prov.ex, fnode, leaf, def)?
                };
                (b, false)
            } else {
                let syn = match cache.syn.as_mut() {
                    Some(s) => s,
                    None => cache.syn.insert(Syn::new(1).ok()?),
                };
                let lb = prov.ex.parse_lazy_body_ro(syn, &mut cache.exp_scr, leaf).ok()??;
                self.lazy_parsed_count.fetch_add(1, Ordering::Relaxed);
                let b = if want_kind == k::CONST_INIT {
                    flatten::flatten_const_lazy(prov.ex, fnode, leaf, &lb, def)?
                } else {
                    flatten::flatten_fn_lazy(prov.ex, fnode, &lb, def)?
                };
                (b, true)
            };
            if !was_lazy
                && let (Some(br), Some(&ti)) = (prov.refs.bodies, prov.src.leaf_rec.get(&leaf))
            {
                let blocks = facts.block_traits.get(&def).map_or(&[][..], Vec::as_slice);
                records::apply_with_buf(
                    &mut b,
                    br.of(ti as usize),
                    blocks,
                    prov.refs.merged_old,
                    &sworld.defs,
                    &mut cache.rec_buf,
                );
            } else {
                resolve_one_cpu(prov, facts, sworld, &mut b);
            }
            b
        };
        if body.wk {
            let wk = self.wk_defs.get_or_init(|| for_await::defs(facts, sworld));
            for_await::resolve(&mut body, wk);
        }
        Some(body)
    }

    #[allow(clippy::too_many_arguments)]
    fn check_body_inner<'w>(
        &self,
        def: u32,
        mut body: Body,
        f: &'w Facts,
        w: &'w World,
        lang: &Lang,
        cache: &mut ShardCheckCache<'w>,
    ) -> CheckedDef {
        let packed = def < MAX_PACKED_DEF;
        let base_clo = if packed {
            ON_DEMAND_CLOSURE_BIT | (def << CLOSURE_SHIFT)
        } else {
            self.alloc_overflow_block(16)
        };
        let cap = if packed { CLOSURE_CAP as u32 } else { 16 };
        match self.run_chk_once(def, &body, f, w, lang, base_clo, cap, cache) {
            ChkAttempt::Ok { mut tb, delta, end_clo } => {
                body.suffix = Vec::new();
                body.block_traits = Vec::new();
                tb.bm = Vec::new();
                tb.body = body;
                let closure_nodes = if packed {
                    self.record_packed_closures(base_clo, end_clo, &tb)
                } else {
                    self.record_overflow_closures(def, &tb);
                    Box::default()
                };
                self.finish_checked(tb, delta, closure_nodes)
            }
            ChkAttempt::ClosureOverflow(needed) => {
                let ov_base = self.alloc_overflow_block(needed);
                match self.run_chk_once(def, &body, f, w, lang, ov_base, needed, cache) {
                    ChkAttempt::Ok { mut tb, delta, .. } => {
                        body.suffix = Vec::new();
                        body.block_traits = Vec::new();
                        tb.bm = Vec::new();
                        tb.body = body;
                        self.record_overflow_closures(def, &tb);
                        self.finish_checked(tb, delta, Box::default())
                    }
                    ChkAttempt::ClosureOverflow(_) | ChkAttempt::Panic => self.panicked_checked(def),
                }
            }
            ChkAttempt::Panic => self.panicked_checked(def),
        }
    }

    fn alloc_overflow_block(&self, count: u32) -> u32 {
        let off = self.overflow_next.fetch_add(count.max(1), Ordering::Relaxed);
        ON_DEMAND_CLOSURE_BIT | OVERFLOW_CLOSURE_BIT | off
    }

    fn record_packed_closures(&self, base_clo: u32, end_clo: u32, tb: &TypedBody) -> Box<[u32]> {
        let n = end_clo.saturating_sub(base_clo) as usize;
        if n == 0 || tb.closures.is_empty() {
            return Box::default();
        }
        let mut nodes = vec![NONE; n];
        for c in &tb.closures {
            if c.def >= base_clo {
                let idx = (c.def - base_clo) as usize;
                if idx < n {
                    nodes[idx] = c.node;
                }
            }
        }
        nodes.into_boxed_slice()
    }

    fn record_overflow_closures(&self, owner: u32, tb: &TypedBody) {
        if tb.closures.is_empty() {
            return;
        }
        let mut map = self.overflow_closures.write().unwrap_or_else(|e| e.into_inner());
        for c in &tb.closures {
            map.insert(c.def, (owner, c.node));
        }
    }

    fn finish_checked(&self, tb: TypedBody, delta: Delta, closure_nodes: Box<[u32]>) -> CheckedDef {
        if delta.is_empty() {
            self.closed_count.fetch_add(1, Ordering::Relaxed);
            CheckedDef::Closed { tb: Arc::new(tb), closure_nodes }
        } else {
            self.delta_count.fetch_add(1, Ordering::Relaxed);
            CheckedDef::Delta { tb, delta, closure_nodes }
        }
    }

    fn panicked_checked(&self, def: u32) -> CheckedDef {
        self.closed_count.fetch_add(1, Ordering::Relaxed);
        CheckedDef::Closed {
            tb: Arc::new(TypedBody { def, unsupported: Some("solver panic".into()), ..Default::default() }),
            closure_nodes: Box::default(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_chk_once<'w>(
        &self,
        def: u32,
        body: &Body,
        f: &'w Facts,
        w: &'w World,
        lang: &Lang,
        base_clo: u32,
        clo_cap: u32,
        cache: &mut ShardCheckCache<'w>,
    ) -> ChkAttempt {
        let krate = f.krate.get(def as usize).copied().unwrap_or(u32::MAX);
        let (s, sc, same_krate) = cache.take_for(krate, w, &self.base_tcx);
        let base = self.base;
        // SAFETY: `Chk` lives strictly inside the `catch_unwind` closure below and is consumed by `into_parts()` (or
        // dropped on panic) before `run_chk_once` returns; neither `Solver<'w>` nor `ChkScratch` retains any reference
        // to `body` or `lang`.
        let body_ref: &'w Body = unsafe { &*(body as *const Body) };
        let lang_ref: &'w Lang = unsafe { &*(lang as *const Lang) };
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut chk = if same_krate {
                Chk::new_with_scratch_warm(f, w, s, lang_ref, vec![body_ref], sc)
            } else {
                Chk::new_with_scratch(f, w, s, lang_ref, vec![body_ref], sc)
            };
            chk.closure_next = Some(base_clo);
            chk.skip_concrete_obligs = true;
            chk.run();
            let end_clo = chk.closure_next.unwrap_or(base_clo);
            let used = end_clo.saturating_sub(base_clo);
            if used > clo_cap {
                let (s, sc) = chk.into_parts();
                return (Err(used), s, sc);
            }
            let mut tb = chk.typed_for_on_demand();
            strip_inert_infer(&chk.s.tcx, body, &mut tb);
            let mut ex = Export::new(&chk.s.tcx, base);
            // Keep `ex.closure_min = u32::MAX` and clear `delta.closures` so deterministic on-demand closure DefIds
            // are preserved verbatim on import into every shard's `Tcx`.
            ex.body(&mut tb);
            let mut delta = ex.finish();
            delta.closures.clear();
            delta.body_needs_fix.clear();
            let (s, sc) = chk.into_parts();
            (Ok((tb, delta, end_clo)), s, sc)
        }));
        match res {
            Ok((Ok((tb, delta, end_clo)), s, sc)) => {
                cache.put_back(krate, s, sc);
                ChkAttempt::Ok { tb, delta, end_clo }
            }
            Ok((Err(needed), s, sc)) => {
                cache.put_back(krate, s, sc);
                ChkAttempt::ClosureOverflow(needed)
            }
            Err(_) => ChkAttempt::Panic,
        }
    }
}

/// Zeros unbound `tk::INFER` variables left on inert non-typed nodes (statements, non-shorthand pattern fields,
/// ctor path headers) that lowering never reads, preventing spurious `Delta` entries and promoting closed bodies
/// to zero-clone `CheckedDef::Closed`.
fn strip_inert_infer(tcx: &Tcx, body: &Body, tb: &mut TypedBody) {
    for (l, t) in tb.ty.iter_mut().enumerate() {
        let v = *t;
        if v != 0
            && v != UNSET
            && v & CONST_TAG == 0
            && tcx.kind(v) == tk::INFER
            && body.kind[l] != k::E_FIELD_INIT
            && !typed_node(body, l as u32)
        {
            *t = 0;
        }
    }
    for (l, p) in tb.pexp.iter_mut().enumerate() {
        let v = *p;
        if v != 0 && v != UNSET && v & CONST_TAG == 0 && tcx.kind(v) == tk::INFER {
            let kd = body.kind[l];
            let inert_pexp = matches!(kd, k::PAT_FIELD | k::PAT_REST)
                || (kd == k::PAT_PATH && {
                    let par = body.parent[l];
                    par != NONE
                        && par + 1 == l as u32
                        && matches!(body.kind[par as usize], k::PAT_STRUCT | k::PAT_TUPLE_STRUCT)
                });
            if inert_pexp {
                *p = 0;
            }
        }
    }
}

enum ChkAttempt {
    Ok { tb: TypedBody, delta: Delta, end_clo: u32 },
    ClosureOverflow(u32),
    Panic,
}

/// Lock-free CPU path resolution for a single on-demand body that lacks pre-computed GPU `BodyRes` records
/// (uses `locals::Walker` + `Resolved::query_cpu` with zero GPU calls).
fn resolve_one_cpu(prov: &Provider<'_>, facts: &Facts, sworld: &World, b: &mut Body) {
    let arena = prov.refs.corpus.input().arena;
    let scope = prov.dump.defs[b.def as usize].module;
    let mut q1 = Vec::new();
    let mut q1_at = Vec::new();
    for n in 0..b.len() as u32 {
        if b.kind[n as usize] == k::PAT_IDENT && b.fl(n) & (k::F_PAT_REF | k::F_PAT_MUT | k::F_HAS_SUB) == 0 {
            let sym = b.payload[n as usize];
            if !(0x1000_0000..0x2000_0000).contains(&sym) {
                q1.push(Query { segs: vec![sym], scope, def: b.def, ns: NS_VALUE });
                q1_at.push(n);
            }
        }
    }
    let mut is_path: FxMap<u32, u32> = FxMap::default();
    if !q1.is_empty() {
        let r1 = prov.refs.resolved.query_cpu(&arena, &q1);
        for (i, &n) in q1_at.iter().enumerate() {
            let r = r1[i];
            if r.res != 0 && r.rest == 0 && res::class(r.res) == res::DEF {
                let d = res::payload(r.res);
                let kd = sworld.kind(d);
                let unit = facts.ctor.get(d as usize).copied() == Some(0);
                if matches!(kd, dk::CONST | dk::ASSOC_CONST | dk::STATIC)
                    || (matches!(kd, dk::VARIANT | dk::STRUCT) && unit)
                {
                    is_path.insert(n, r.res);
                }
            }
        }
    }
    let mut qs = {
        let pi = |n: u32| is_path.contains_key(&n);
        let mut wk = locals::Walker::new(b, &pi);
        wk.run();
        let qs = std::mem::take(&mut wk.queries);
        for (&n, &r) in &is_path {
            b.res[n as usize] = r;
        }
        qs
    };
    if !qs.is_empty() {
        let q2: Vec<Query> =
            qs.iter_mut().map(|q| Query { segs: std::mem::take(&mut q.segs), scope, def: b.def, ns: q.ns }).collect();
        let r2 = prov.refs.resolved.query_cpu(&arena, &q2);
        for (q, r) in qs.iter().zip(r2) {
            if b.res[q.node as usize] == 0 {
                b.res[q.node as usize] = r.res;
                b.rest[q.node as usize] = r.rest;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::{Body, k, lit};
    use crate::session::Session;
    use crate::test_util::{base_tcx, close, def, empty_facts, empty_world, fn_sig, push};
    use concorde_resolve::consts::{dk, res};
    use concorde_ty::consts::{tk, ty};

    fn make_world_with_closure_and_tuple() -> (Facts, World, Tcx, Vec<Body>) {
        let mut tcx = base_tcx();
        let i32_ty = ty::INT0 + 2;
        let tup_ty = tcx.tuple(&[i32_ty, ty::BOOL]);
        let mut w = empty_world(4);
        w.defs[0] = def(dk::MOD, NONE, 0);
        // def 1: fn closed_lit() -> i32 { 42 } (zero-delta: uses only base types)
        w.defs[1] = def(dk::FN, 0, 1);
        w.ty_of[1] = fn_sig(&mut tcx, &[], i32_ty);
        // def 2: fn delta_ref(x: i32) -> (i32, bool) { let _r = &x; (x, true) } (interns &i32 not in base_tcx!)
        w.defs[2] = def(dk::FN, 0, 2);
        w.ty_of[2] = fn_sig(&mut tcx, &[i32_ty], tup_ty);
        // def 3: fn with_closure(x: i32) -> i32 { let f = || x; f() }
        w.defs[3] = def(dk::FN, 0, 3);
        w.ty_of[3] = fn_sig(&mut tcx, &[i32_ty], i32_ty);
        tcx.freeze();

        let mut f = empty_facts(&w);
        f.paths.push_child(NONE, "m");
        f.paths.push_child(0, "closed_lit");
        f.paths.push_child(0, "delta_ref");
        f.paths.push_child(0, "with_closure");

        // Body 1: fn closed_lit() -> i32 { 42 }
        let mut b1 = Body { def: 1, ..Default::default() };
        let fn1 = push(&mut b1, k::FN, 0, 0, NONE);
        let blk1 = push(&mut b1, k::E_BLOCK, 0, 0, fn1);
        let st1 = push(&mut b1, k::STMT_EXPR, 0, 0, blk1);
        let l1 = push(&mut b1, k::E_LIT, 0, 0, st1);
        b1.lit[l1 as usize] = lit::INT;
        close(&mut b1, l1);
        close(&mut b1, st1);
        close(&mut b1, blk1);
        close(&mut b1, fn1);

        // Body 2: fn delta_ref(x: i32) -> (i32, bool) { let _ = &x; (x, true) }
        let mut b2 = Body { def: 2, ..Default::default() };
        let fn2 = push(&mut b2, k::FN, 0, 0, NONE);
        let ps2 = push(&mut b2, k::PARAMS, 0, 0, fn2);
        let p2 = push(&mut b2, k::PARAM, 0, 0, ps2);
        let px2 = push(&mut b2, k::PAT_IDENT, 0, 0, p2);
        close(&mut b2, px2);
        close(&mut b2, p2);
        close(&mut b2, ps2);
        let blk2 = push(&mut b2, k::E_BLOCK, 0, 0, fn2);
        let sl2 = push(&mut b2, k::STMT_LET, k::F_LET_INIT, 0, blk2);
        let pw2 = push(&mut b2, k::PAT_WILD, 0, 0, sl2);
        close(&mut b2, pw2);
        let rf2 = push(&mut b2, k::E_REF, 0, 0, sl2);
        let lx2 = push(&mut b2, k::E_PATH, 0, 0, rf2);
        b2.res[lx2 as usize] = res::make(res::LOCAL, px2);
        close(&mut b2, lx2);
        close(&mut b2, rf2);
        close(&mut b2, sl2);
        let st2 = push(&mut b2, k::STMT_EXPR, 0, 0, blk2);
        let tp2 = push(&mut b2, k::E_TUPLE, 0, 0, st2);
        let lx2b = push(&mut b2, k::E_PATH, 0, 0, tp2);
        b2.res[lx2b as usize] = res::make(res::LOCAL, px2);
        close(&mut b2, lx2b);
        let lb2 = push(&mut b2, k::E_LIT, 0, 0, tp2);
        b2.lit[lb2 as usize] = lit::BOOL;
        close(&mut b2, lb2);
        close(&mut b2, tp2);
        close(&mut b2, st2);
        close(&mut b2, blk2);
        close(&mut b2, fn2);

        // Body 3: fn with_closure(x: i32) -> i32 { let f = || x; f() }
        let mut b3 = Body { def: 3, ..Default::default() };
        let fn3 = push(&mut b3, k::FN, 0, 0, NONE);
        let ps3 = push(&mut b3, k::PARAMS, 0, 0, fn3);
        let p3 = push(&mut b3, k::PARAM, 0, 0, ps3);
        let px3 = push(&mut b3, k::PAT_IDENT, 0, 0, p3);
        close(&mut b3, px3);
        close(&mut b3, p3);
        close(&mut b3, ps3);
        let blk3 = push(&mut b3, k::E_BLOCK, 0, 0, fn3);
        let sl3 = push(&mut b3, k::STMT_LET, k::F_LET_INIT, 0, blk3);
        let pf3 = push(&mut b3, k::PAT_IDENT, 0, 0, sl3);
        close(&mut b3, pf3);
        let cl3 = push(&mut b3, k::E_CLOSURE, 0, 0, sl3);
        let lx3 = push(&mut b3, k::E_PATH, 0, 0, cl3);
        b3.res[lx3 as usize] = res::make(res::LOCAL, px3);
        close(&mut b3, lx3);
        close(&mut b3, cl3);
        close(&mut b3, sl3);
        let st3 = push(&mut b3, k::STMT_EXPR, 0, 0, blk3);
        let call3 = push(&mut b3, k::E_CALL, 0, 0, st3);
        let lf3 = push(&mut b3, k::E_PATH, 0, 0, call3);
        b3.res[lf3 as usize] = res::make(res::LOCAL, pf3);
        close(&mut b3, lf3);
        close(&mut b3, call3);
        close(&mut b3, st3);
        close(&mut b3, blk3);
        close(&mut b3, fn3);

        (f, w, tcx, vec![b1, b2, b3])
    }

    #[test]
    fn on_demand_closed_delta_closure_and_concurrent_shards() {
        let (f, w, base_tcx, bodies) = make_world_with_closure_and_tuple();
        let od = OnDemand::new(base_tcx.clone(), w.defs.len());

        // Check concurrent checking & materialization across 8 shard threads with divergent shard Tcx prefixes!
        let results: Vec<(Arc<TypedBody>, Arc<TypedBody>, Arc<TypedBody>, Tcx)> = std::thread::scope(|sc| {
            let hs: Vec<_> = (0..8usize)
                .map(|tid| {
                    let od = od.clone();
                    let f = &f;
                    let w = &w;
                    let base_tcx = &base_tcx;
                    let bodies = &bodies;
                    sc.spawn(move || {
                        let mut shard_tcx = base_tcx.clone();
                        // Deliberately diverge each shard's interner IDs before importing on-demand deltas!
                        for k in 0..=tid {
                            let elems = vec![ty::BOOL; k + 2];
                            let _ = shard_tcx.tuple(&elems);
                        }
                        let mut cache = ShardCheckCache::default();
                        let (tb1, c1) = od
                            .check_prepared(1, bodies[0].clone(), f, w, &mut shard_tcx, &mut cache)
                            .expect("def 1");
                        assert!(c1, "def 1 should be zero-delta Closed");
                        assert!(od.get_closed(1).is_some());

                        let (tb2, c2) = od
                            .check_prepared(2, bodies[1].clone(), f, w, &mut shard_tcx, &mut cache)
                            .expect("def 2");
                        assert!(!c2, "def 2 interns &i32 and should be Delta");

                        let (tb3, _) = od
                            .check_prepared(3, bodies[2].clone(), f, w, &mut shard_tcx, &mut cache)
                            .expect("def 3");
                        (tb1, tb2, tb3, shard_tcx)
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });

        // Each def must have been checked EXACTLY once across all 8 threads!
        let (checked, closed, delta, missing, _) = od.stats();
        assert_eq!(checked, 3);
        assert_eq!(closed, 1);
        assert_eq!(delta, 2);
        assert_eq!(missing, 0);

        // Verify deterministic closure DefId & O(1) lock-free Session::closure lookup + materialize_if_checked.
        let mut sess = Session::new(&f, &w);
        sess.set_on_demand(od.clone());
        let expected_clo_def = ON_DEMAND_CLOSURE_BIT | (3 << CLOSURE_SHIFT);
        for (tb1, tb2, tb3, shard_tcx) in &results {
            assert_eq!(tb1.ret, ty::INT0 + 2);
            // Find the E_REF node in def 2 and confirm its type in THIS shard's divergent Tcx is `&i32`.
            let ref_node = tb2.body.kind.iter().position(|&kd| kd == k::E_REF).unwrap();
            let ref_ty = tb2.ty[ref_node];
            assert_eq!(shard_tcx.kind(ref_ty), tk::REF);
            assert_eq!(shard_tcx.ent(ref_ty)[1], ty::INT0 + 2);

            assert_eq!(tb3.closures.len(), 1);
            assert_eq!(tb3.closures[0].def, expected_clo_def);
            let cl_node = tb3.closures[0].node;
            assert_eq!(sess.closure(expected_clo_def), Some((3, cl_node)));
            assert_eq!(od.closure(expected_clo_def), Some((3, cl_node)));
            // Closure type in shard_tcx must reference `expected_clo_def`.
            assert_eq!(shard_tcx.kind(tb3.closures[0].ty), tk::CLOSURE);
            assert_eq!(shard_tcx.ent(tb3.closures[0].ty)[1], expected_clo_def);
        }

        // Verify `materialize_if_checked` into a brand-new naming Tcx (`SymCx`).
        let mut namer_tcx = base_tcx.clone();
        let _ = namer_tcx.tuple(&[ty::CHAR, ty::CHAR, ty::CHAR]);
        let tb3_m = od.materialize_if_checked(3, &mut namer_tcx).expect("materialized def 3");
        assert_eq!(tb3_m.closures[0].def, expected_clo_def);
        assert_eq!(namer_tcx.kind(tb3_m.closures[0].ty), tk::CLOSURE);
        assert_eq!(namer_tcx.ent(tb3_m.closures[0].ty)[1], expected_clo_def);
    }
}
