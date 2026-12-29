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

fn empty_tcx() -> Tcx {
    Tcx::from_view(concorde_ty::interner::TyView { ents: &[[0; 4]], pool: &[0], n_types: 1 }, 1)
}

/// Zero-solver fast path for trivial literal signature consts emitted by `try_flatten_const_lit`
/// (`[u8; 32]`, `Variant = 1`, `Variant = -1`, `Flag<true>`, `Ch<'a'>`, `Byte<b'x'>`).
///
/// Interns zero types and creates zero closures, producing a `TypedBody` bit-identical to `Chk::typed()`.
fn try_fast_sig_const_lit(b: crate::ast::Body) -> Result<TypedBody, crate::ast::Body> {
    use crate::ast::{NONE, k, lit};
    use concorde_ty::consts::ty;

    let ret = b.ret_override;
    if ret == 0 || b.n_unexpanded != 0 || b.wk {
        return Err(b);
    }
    let len = b.len();
    let ty_vec = if len == 5
        && b.kind.as_slice() == [k::FN, k::PARAMS, k::E_BLOCK, k::STMT_EXPR, k::E_LIT]
        && b.parent.as_slice() == [NONE, 0, 0, 2, 3]
        && b.flags[2] == 0
        && b.flags[4] == 0
        && b.suffix[4] == NONE
    {
        let ok = match b.lit[4] {
            lit::INT => (ty::INT0..=ty::UINT0 + 5).contains(&ret),
            lit::BOOL => ret == ty::BOOL,
            lit::CHAR => ret == ty::CHAR,
            lit::BYTE => ret == ty::UINT0,
            _ => false,
        };
        if !ok {
            return Err(b);
        }
        vec![0, 0, ret, 0, ret]
    } else if len == 6
        && b.kind.as_slice() == [k::FN, k::PARAMS, k::E_BLOCK, k::STMT_EXPR, k::E_UNARY, k::E_LIT]
        && b.parent.as_slice() == [NONE, 0, 0, 2, 3, 4]
        && b.flags[2] == 0
        && (b.flags[4] & 3) == k::U_NEG
        && b.flags[5] == 0
        && b.suffix[5] == NONE
        && b.lit[5] == lit::INT
        && (ty::INT0..=ty::INT0 + 5).contains(&ret)
    {
        vec![0, 0, ret, 0, ret, ret]
    } else {
        return Err(b);
    };
    let def = b.def;
    Ok(TypedBody {
        body: b,
        def,
        ty: ty_vec,
        pexp: vec![0; len],
        bm: vec![255; len],
        ret,
        ..Default::default()
    })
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
    let mut results: Vec<Option<((u32, u32), Arc<TypedBody>)>> = vec![None; bodies.len()];
    let mut slow_idx: Vec<usize> = Vec::new();
    let mut slow_bodies: Vec<crate::ast::Body> = Vec::new();
    for (idx, b) in bodies.into_iter().enumerate() {
        let key = (b.def, b.sig_len);
        match try_fast_sig_const_lit(b) {
            Ok(tb) => results[idx] = Some((key, Arc::new(tb))),
            Err(b) => {
                slow_idx.push(idx);
                slow_bodies.push(b);
            }
        }
    }
    if !slow_bodies.is_empty() {
        let slow_keys: Vec<(u32, u32)> = slow_bodies.iter().map(|b| (b.def, b.sig_len)).collect();
        let t = std::mem::replace(tcx, empty_tcx());
        let lang = Lang::new(f);
        let refs: Vec<&crate::ast::Body> = slow_bodies.iter().collect();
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
        for ((idx, key), tb) in slow_idx.into_iter().zip(slow_keys).zip(out) {
            results[idx] = Some((key, Arc::new(tb)));
        }
    }
    results.into_iter().map(|x| x.expect("sig const slot populated")).collect()
}

impl<'w> Session<'w> {
    pub fn new(f: &'w Facts, w: &'w World) -> Session<'w> {
        Session {
            f,
            w,
            lang: Lang::new(f),
            spare: Some(empty_tcx()),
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

    /// Takes the results of a batch check (type ids already in the lowering interner), moves them into `Arc`s on
    /// `threads` threads, and closes the session.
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
        Session {
            f: self.f,
            w: self.w,
            lang: self.lang.clone(),
            spare: Some(empty_tcx()),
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
                match od.check_and_materialize(d, self.f, self.w, &self.lang, prov, tcx, &mut self.od_cache) {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::{Body, NONE, k, lit};
    use crate::test_util::{base_tcx, def, empty_facts, empty_world};
    use concorde_resolve::consts::dk;
    use concorde_ty::consts::ty;

    fn mk_lit_sig_body(def_id: u32, sig_len: u32, ret: u32, lit_kind: u8, val: u64, neg: bool) -> Body {
        let mut b = Body { def: def_id, sig_len, ret_override: ret, ..Default::default() };
        b.push(k::FN, 0, NONE, NONE, [0, 0]);
        let pn = b.push(k::PARAMS, 0, NONE, 0, [0, 0]);
        b.size[pn as usize] = 1;
        let blk = b.push(k::E_BLOCK, 0, NONE, 0, [0, 0]);
        let st = b.push(k::STMT_EXPR, 0, NONE, blk, [0, 0]);
        let parent = if neg { b.push(k::E_UNARY, k::U_NEG, NONE, st, [0, 0]) } else { st };
        let me = b.push(k::E_LIT, 0, 0, parent, [0, 0]);
        b.lit[me as usize] = lit_kind;
        b.suffix[me as usize] = NONE;
        b.litval[me as usize] = val;
        b.size[me as usize] = 1;
        if neg {
            b.size[parent as usize] = b.len() as u32 - parent;
        }
        b.size[st as usize] = b.len() as u32 - st;
        b.size[blk as usize] = b.len() as u32 - blk;
        b.size[0] = b.len() as u32;
        b
    }

    #[test]
    fn fast_sig_const_lit_matches_full_chk_exact() {
        let mut w = empty_world(4);
        w.defs[0] = def(dk::MOD, NONE, 0);
        w.defs[1] = def(dk::FN, 0, 1);
        let f = empty_facts(&w);
        let cases = vec![
            mk_lit_sig_body(1, 10, ty::UINT0 + 5, lit::INT, 32, false),
            mk_lit_sig_body(1, 11, ty::INT0 + 2, lit::INT, 7, true),
            mk_lit_sig_body(1, 12, ty::BOOL, lit::BOOL, 1, false),
            mk_lit_sig_body(1, 13, ty::CHAR, lit::CHAR, b'a' as u64, false),
            mk_lit_sig_body(1, 14, ty::UINT0, lit::BYTE, b'x' as u64, false),
        ];

        // Compare `check_sig_consts_on` (fast path) field-for-field against full `Chk::new`.
        let mut tcx_fast = base_tcx();
        let ents_before = tcx_fast.n_ents();
        let mut next_clo = 100;
        let fast_res = check_sig_consts_on(&f, &w, None, &mut tcx_fast, cases.clone(), &mut next_clo);
        assert_eq!(tcx_fast.n_ents(), ents_before, "fast path must intern zero types");
        assert_eq!(next_clo, 100, "fast path must allocate zero closures");

        let lang = Lang::new(&f);
        let refs: Vec<&Body> = cases.iter().collect();
        let mut chk = Chk::new(&f, &w, Solver::new(&w, base_tcx()), &lang, refs);
        chk.run();
        let slow_res = chk.typed();

        assert_eq!(fast_res.len(), slow_res.len());
        for ((_, fast_tb), slow_tb) in fast_res.iter().zip(slow_res.iter()) {
            assert_eq!(fast_tb.def, slow_tb.def);
            assert_eq!(fast_tb.ret, slow_tb.ret);
            assert_eq!(fast_tb.ty, slow_tb.ty);
            assert_eq!(fast_tb.pexp, slow_tb.pexp);
            assert_eq!(fast_tb.bm, slow_tb.bm);
            assert_eq!(fast_tb.callee, slow_tb.callee);
            assert_eq!(fast_tb.adj.len(), slow_tb.adj.len());
            assert_eq!(fast_tb.closures.len(), slow_tb.closures.len());
            assert_eq!(fast_tb.errors.len(), slow_tb.errors.len());
            assert_eq!(fast_tb.unsupported, slow_tb.unsupported);
        }

        // Negative guard: negated literal against unsigned `usize` must NOT take fast path.
        let bad_neg_unsigned = mk_lit_sig_body(1, 20, ty::UINT0 + 5, lit::INT, 1, true);
        assert!(try_fast_sig_const_lit(bad_neg_unsigned).is_err());
    }
}
