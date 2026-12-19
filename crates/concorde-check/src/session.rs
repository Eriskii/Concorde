//! The typed bodies lowering reads, by `DefId`, on one growing interner. The driver checks every body of the program's
//! crates up front (`exec::run_typed`) and hands the results over with `fill`; the session is then closed, and a def
//! without a typed body is simply missing. The typed bodies are shared (`Arc`): `share` gives the parallel lowering
//! shards their own session over the same bodies. `check` (one wave over prepared bodies) remains for tools.

use crate::cx::{Chk, Lang};
use crate::facts::Facts;
use crate::on_demand::{OnDemand, ShardCheckCache};
use crate::typed::TypedBody;
use concorde_ty::solve_cpu::tcx::FxMap;
use concorde_ty::solve_cpu::{Solver, Tcx, World};
use std::sync::Arc;

pub struct Session<'w> {
    pub f: &'w Facts,
    pub w: &'w World,
    pub lang: Lang,
    /// A stand-in interner swapped for the real one while a wave owns it.
    spare: Option<Tcx>,
    pub typed: Arc<FxMap<u32, Arc<TypedBody>>>,
    /// Closure stand-in def -> (owner fn def, `E_CLOSURE` node).
    pub closures: Arc<FxMap<u32, (u32, u32)>>,
    /// Anonymous consts of fn signatures: (fn, `ARRAY_LEN` header node) -> typed body (`check_sig_consts`).
    pub sig_consts: Arc<FxMap<(u32, u32), Arc<TypedBody>>>,
    /// Defs whose body could not be prepared (no body, macro-made, extern).
    pub missing: FxMap<u32, ()>,
    pub ms: f64,
    /// Every body was checked up front (`fill`): `ensure` prepares nothing.
    pub closed: bool,
    /// Bodies of another world, rewritten into this one on first use (`body`; `remap::LazyBodies`).
    pub lazy: Option<Arc<crate::remap::LazyBodies>>,
    /// Demand-driven lock-free checker for unchecked `std`/registry bodies (`on_demand::OnDemand`).
    pub on_demand: Option<Arc<OnDemand>>,
    /// Per-session materialized on-demand bodies (with non-empty deltas imported into this shard's `Tcx`).
    local_typed: FxMap<u32, Arc<TypedBody>>,
    /// Per-session reused per-crate solvers, scratch buffers, and lazy body parser for on-demand checking.
    od_cache: ShardCheckCache<'w>,
    /// True for the owning `Session::new` (joins checker background drop threads on drop), false for `Session::share`.
    is_root: bool,
}

impl Drop for Session<'_> {
    fn drop(&mut self) {
        if self.is_root {
            crate::exec::join_bg_drops();
        }
    }
}

/// `Session::check_sig_consts` without a session, for a thread of the check's own (`exec::run_typed_shared`'s
/// `after`): the consts checked as one wave into `tcx`, with the param env table `envs` when it is not installed in `w`
/// (as the check's workers read it); `Session::put_sig_consts` takes the results. The interner ends as
/// `check_sig_consts` leaves it. Their closures take the defs from `next_closure` on, which moves past them (the
/// numbers the import into `tcx` gives out next: `AfterImport`), not the process-wide counter's (which the workers
/// checking meanwhile move: the interner's closure types would differ from build to build, and collide with the defs
/// the import renumbers the chunks' closures to).
pub fn check_sig_consts_on(
    f: &Facts,
    w: &World,
    envs: Option<concorde_ty::solve_cpu::EnvTable<'_>>,
    tcx: &mut Tcx,
    bodies: Vec<crate::ast::Body>,
    next_closure: &mut u32,
) -> Vec<((u32, u32), Arc<TypedBody>)> {
    if bodies.is_empty() {
        return vec![];
    }
    let keys: Vec<(u32, u32)> = bodies.iter().map(|b| (b.def, b.sig_len)).collect();
    let spare = Tcx::from_view(concorde_ty::interner::TyView { ents: &[[0; 4]], pool: &[0], n_types: 1 }, 1);
    let t = std::mem::replace(tcx, spare);
    let lang = Lang::new(f);
    let refs: Vec<&crate::ast::Body> = bodies.iter().collect();
    let solver = match envs {
        Some(e) => Solver::with_envs(w, t, e),
        None => Solver::new(w, t),
    };
    let mut chk = Chk::new(f, w, solver, &lang, refs);
    chk.closure_next = Some(*next_closure);
    chk.run();
    *next_closure = chk.closure_next.unwrap_or(*next_closure);
    let out = chk.typed();
    *tcx = chk.into_solver().tcx;
    keys.into_iter().zip(out).map(|(k, tb)| (k, Arc::new(tb))).collect()
}

impl<'w> Session<'w> {
    pub fn new(f: &'w Facts, w: &'w World) -> Session<'w> {
        let spare = Tcx::from_view(concorde_ty::interner::TyView { ents: &[[0; 4]], pool: &[0], n_types: 1 }, 1);
        Session {
            f,
            w,
            lang: Lang::new(f),
            spare: Some(spare),
            typed: Arc::default(),
            closures: Arc::default(),
            sig_consts: Arc::default(),
            missing: FxMap::default(),
            ms: 0.0,
            closed: false,
            lazy: None,
            on_demand: None,
            local_typed: FxMap::default(),
            od_cache: ShardCheckCache::default(),
            is_root: true,
        }
    }

    /// Enables demand-driven checking for bodies absent from `self.typed` (e.g. `std`/registry crates).
    pub fn set_on_demand(&mut self, od: Arc<OnDemand>) {
        self.on_demand = Some(od);
        self.closed = true;
    }

    /// Closure owner `(owner_def, closure_node)` for closure stand-in `def` (eager `self.closures` + `on_demand`).
    #[inline]
    pub fn closure(&self, def: u32) -> Option<(u32, u32)> {
        if let Some(&v) = self.closures.get(&def) {
            return Some(v);
        }
        self.on_demand.as_ref()?.closure(def)
    }

    /// The typed body of `def`: eager `typed`, shard-local materialized on-demand bodies, `lazy` (other world),
    /// or zero-delta `on_demand` bodies.
    pub fn body(&self, def: u32) -> Option<Arc<TypedBody>> {
        if let Some(tb) = self.typed.get(&def) {
            return Some(tb.clone());
        }
        if let Some(tb) = self.local_typed.get(&def) {
            return Some(tb.clone());
        }
        if let Some(tb) = self.lazy.as_ref().and_then(|l| l.get(def)) {
            return Some(tb);
        }
        self.on_demand.as_ref()?.get_closed(def)
    }

    /// Like [`Session::body`], checking and materializing `def` into `tcx` on demand when `on_demand` is active
    /// (identical to `self.body(def)` when `on_demand` is `None`).
    #[inline]
    pub fn body_or_check(&mut self, tcx: &mut Tcx, prov: &Provider<'_>, def: u32) -> Option<Arc<TypedBody>> {
        if let Some(tb) = self.body(def) {
            return Some(tb);
        }
        if self.on_demand.is_none() || self.missing.contains_key(&def) {
            return None;
        }
        let mut p = *prov;
        let _ = self.ensure(tcx, &mut p, &[def]);
        self.body(def)
    }

    fn run_wave(&mut self, tcx: &mut Tcx, bodies: &[crate::ast::Body]) -> Vec<TypedBody> {
        let t = std::mem::replace(tcx, self.spare.take().expect("spare interner"));
        let refs: Vec<&crate::ast::Body> = bodies.iter().collect();
        let mut chk = Chk::new(self.f, self.w, Solver::new(self.w, t), &self.lang, refs);
        chk.run();
        let out = chk.typed();
        self.spare = Some(std::mem::replace(tcx, chk.into_solver().tcx));
        out
    }

    /// Checks the anonymous consts of signatures (`prep::prepare_sig_consts`) as one wave and keeps them by
    /// `(fn, header node)`: their `def` is the fn they belong to, so they cannot live in `typed`.
    pub fn check_sig_consts(&mut self, tcx: &mut Tcx, bodies: Vec<crate::ast::Body>) {
        if bodies.is_empty() {
            return;
        }
        let keys: Vec<(u32, u32)> = bodies.iter().map(|b| (b.def, b.sig_len)).collect();
        let out = self.run_wave(tcx, &bodies);
        Arc::make_mut(&mut self.sig_consts).extend(keys.into_iter().zip(out.into_iter().map(Arc::new)));
    }

    /// Takes the results of `check_sig_consts_on` (the signature consts checked elsewhere, into the interner this
    /// session's caller uses).
    pub fn put_sig_consts(&mut self, done: Vec<((u32, u32), Arc<TypedBody>)>) {
        if done.is_empty() {
            return;
        }
        let map = Arc::make_mut(&mut self.sig_consts);
        for (k, tb) in done {
            map.insert(k, tb);
        }
    }

    /// Takes the results of a batch check (type ids already in the lowering interner) and closes the session.
    pub fn fill(&mut self, typed: Vec<TypedBody>) {
        self.fill_on(typed, 1);
    }

    /// `fill`, with the results moved into their `Arc`s on `threads` threads (a serial pass took about 3 ms of the
    /// 4 for std hello's 54k results).
    pub fn fill_on(&mut self, mut typed: Vec<TypedBody>, threads: usize) {
        let arcs: Vec<Arc<TypedBody>> = if threads <= 1 {
            typed.into_iter().map(Arc::new).collect()
        } else {
            let per = typed.len().div_ceil(threads).max(1);
            let arcs = std::thread::scope(|sc| {
                let hs: Vec<_> = typed
                    .chunks_mut(per)
                    .map(|c| sc.spawn(move || c.iter_mut().map(|tb| Arc::new(std::mem::take(tb))).collect::<Vec<_>>()))
                    .collect();
                hs.into_iter().flat_map(|h| h.join().expect("session fill thread")).collect()
            });
            drop(typed);
            arcs
        };
        let (map, clos) = (Arc::make_mut(&mut self.typed), Arc::make_mut(&mut self.closures));
        map.reserve(arcs.len());
        for tb in arcs {
            for c in &tb.closures {
                clos.insert(c.def, (tb.def, c.node));
            }
            map.insert(tb.def, tb);
        }
        self.closed = true;
    }

    /// `fill` with results already shared and mapped (`exec::run_typed_shared`).
    pub fn fill_shared(&mut self, by_def: FxMap<u32, Arc<TypedBody>>, closures: FxMap<u32, (u32, u32)>) {
        if self.typed.is_empty() && self.closures.is_empty() {
            (self.typed, self.closures) = (Arc::new(by_def), Arc::new(closures));
        } else {
            Arc::make_mut(&mut self.typed).extend(by_def);
            Arc::make_mut(&mut self.closures).extend(closures);
        }
        self.closed = true;
    }

    /// Another session over the same typed bodies (for a lowering shard on another thread): shares the bodies and
    /// `on_demand` checker, with its own `missing` set, `local_typed` cache, and reused on-demand solver/scratch.
    pub fn share(&self) -> Session<'w> {
        let spare = Tcx::from_view(concorde_ty::interner::TyView { ents: &[[0; 4]], pool: &[0], n_types: 1 }, 1);
        Session {
            f: self.f,
            w: self.w,
            lang: self.lang.clone(),
            spare: Some(spare),
            typed: self.typed.clone(),
            closures: self.closures.clone(),
            sig_consts: self.sig_consts.clone(),
            missing: FxMap::default(),
            ms: 0.0,
            closed: self.closed,
            lazy: self.lazy.clone(),
            on_demand: self.on_demand.clone(),
            local_typed: FxMap::default(),
            od_cache: ShardCheckCache::default(),
            is_root: false,
        }
    }

    /// Checks `bodies` (prepared) as one wave over `tcx` (the interner all type ids live in) and records the results.
    pub fn check(&mut self, tcx: &mut Tcx, bodies: Vec<crate::ast::Body>) {
        if bodies.is_empty() {
            return;
        }
        let t0 = std::time::Instant::now();
        let out = self.run_wave(tcx, &bodies);
        let (map, clos) = (Arc::make_mut(&mut self.typed), Arc::make_mut(&mut self.closures));
        for tb in out {
            for c in &tb.closures {
                clos.insert(c.def, (tb.def, c.node));
            }
            map.insert(tb.def, Arc::new(tb));
        }
        self.ms += t0.elapsed().as_secs_f64() * 1e3;
    }
}

/// The read-only world lowering looks things up in (attributes of items in the expander's arena).
#[derive(Clone, Copy)]
pub struct Provider<'a> {
    pub ex: &'a concorde_expand::driver::Expander,
    pub refs: crate::prep::WorldRefs<'a>,
    pub dump: &'a concorde_ty::dump::Dump<'a>,
    pub src: &'a crate::prep::BodySrc,
}

impl Session<'_> {
    /// Ensures every def in `defs` has its typed body materialized in this session (checking/importing it via
    /// `on_demand` when enabled, or marking it missing when closed without `on_demand`).
    pub fn ensure(&mut self, tcx: &mut Tcx, prov: &mut Provider<'_>, defs: &[u32]) -> Result<(), String> {
        let od = self.on_demand.clone();
        for &d in defs {
            if self.typed.contains_key(&d)
                || self.local_typed.contains_key(&d)
                || self.missing.contains_key(&d)
                || self.lazy.as_ref().is_some_and(|l| l.get(d).is_some())
            {
                continue;
            }
            if let Some(ref od) = od {
                if od.get_closed(d).is_some() {
                    continue;
                }
                match od.check_and_materialize(d, self.f, self.w, prov, tcx, &mut self.od_cache) {
                    Some((tb, is_closed)) => {
                        if !is_closed {
                            self.local_typed.insert(d, tb);
                        }
                    }
                    None => {
                        self.missing.insert(d, ());
                    }
                }
            } else if self.closed {
                self.missing.insert(d, ());
            } else {
                return Err("bodies are checked in one batch before lowering (Session::fill)".into());
            }
        }
        Ok(())
    }
}
