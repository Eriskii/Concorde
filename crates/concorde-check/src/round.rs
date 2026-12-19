//! The wave driver: setup, constraint generation, rounds of unify + fire until nothing changes, fallback phases.

use crate::ast::Body;
use crate::cx::{BodyInfo, Chk, ChkScratch, Lang, cf};
use crate::facts::Facts;
use crate::fire::Fire;
use crate::stats::WaveStats;
use concorde_resolve::consts::dk;
use concorde_ty::consts::{NONE, UNSET, pk as ppk, tf, tk, ty};
use concorde_ty::solve_cpu::{Solver, Status, World};

pub const MAX_ROUNDS: usize = 400;

impl<'w> Chk<'w> {
    pub fn new(f: &'w Facts, w: &'w World, s: Solver<'w>, lang: &'w Lang, bodies: Vec<&'w Body>) -> Chk<'w> {
        Self::new_with_scratch(f, w, s, lang, bodies, ChkScratch::default())
    }

    /// Like [`Chk::new`], reusing per-worker scratch buffers from `sc` (returned via [`Chk::into_parts`]) after
    /// resetting every field so no state can leak across waves.
    pub fn new_with_scratch(
        f: &'w Facts,
        w: &'w World,
        s: Solver<'w>,
        lang: &'w Lang,
        bodies: Vec<&'w Body>,
        sc: ChkScratch,
    ) -> Chk<'w> {
        Self::new_with_scratch_inner(f, w, s, lang, bodies, sc, false)
    }

    /// Like [`Chk::new_with_scratch`], keeping the concrete `ParamEnv`-keyed solver caches (`oblig_ok`, `deref_cache`,
    /// `proj_cache`, `trait_eval_cache`) warm across single-body on-demand checks within the same crate and `Solver`.
    pub(crate) fn new_with_scratch_warm(
        f: &'w Facts,
        w: &'w World,
        s: Solver<'w>,
        lang: &'w Lang,
        bodies: Vec<&'w Body>,
        sc: ChkScratch,
    ) -> Chk<'w> {
        Self::new_with_scratch_inner(f, w, s, lang, bodies, sc, true)
    }

    fn new_with_scratch_inner(
        f: &'w Facts,
        w: &'w World,
        mut s: Solver<'w>,
        lang: &'w Lang,
        bodies: Vec<&'w Body>,
        mut sc: ChkScratch,
        keep_solver_caches: bool,
    ) -> Chk<'w> {
        let mut bi = Vec::with_capacity(bodies.len());
        let mut n = 0u32;
        let has_body_traits = !f.body_traits.is_empty();
        let mut last_kr: Option<Option<u32>> = None;
        let mut single_krate = true;
        let mut last_mod = NONE;
        let mut last_base_scope: &'w [u32] = &[];
        let mut last_has_alias = false;
        let mut last_tr_key: (u32, u32) = (NONE, NONE);
        let mut last_tr_borrowed = false;
        let mut last_tr_owned: Option<Vec<u32>> = None;
        let mut last_has_deref_pred = true;
        let has_crate_flags = !lang.crate_flags.is_empty();
        for b in &bodies {
            let def = b.def;
            let bk = f.krate.get(def as usize).copied();
            if last_kr != Some(bk) {
                if last_kr.is_some() {
                    single_krate = false;
                }
                s.set_krate(bk);
                last_kr = Some(bk);
            }
            let env = s.env_of_def(def);
            let (mut params, mut ret, mut unsup) = (vec![], ty::ERROR, None);
            let sig = w.ty_of[def as usize];
            if b.ret_override != 0 {
                ret = b.ret_override;
            } else if matches!(w.kind(def), dk::CONST | dk::ASSOC_CONST | dk::STATIC) && sig != 0 {
                ret = sig;
                if s.tcx.flags(sig) & tf::HAS_PROJ != 0 {
                    let sol = s.normalize(sig, env);
                    if matches!(sol.ans.status, Status::Ok | Status::Rigid)
                        && sol.ans.term != UNSET
                        && sol.ans.term != 0
                    {
                        ret = s.term(&sol);
                    }
                }
            } else if sig == 0 || s.tcx.kind(sig) != tk::FN_PTR || s.tcx.flags(sig) & tf::HAS_UNSUPPORTED != 0 {
                unsup = Some("signature not lowered".to_string());
            } else if s.tcx.flags(sig) & tf::HAS_PROJ == 0 {
                let l = s.tcx.list(s.tcx.ent(sig)[1]);
                let plen = l.len() - 2;
                if plen > 0 {
                    params = l[1..1 + plen].to_vec();
                }
                ret = l[l.len() - 1];
            } else {
                sc.tmp.sig_list.clear();
                sc.tmp.sig_list.extend_from_slice(s.tcx.list(s.tcx.ent(sig)[1]));
                let l = &sc.tmp.sig_list;
                let norm = |s: &mut Solver<'w>, t: u32| {
                    if s.tcx.flags(t) & tf::HAS_PROJ == 0 {
                        return t;
                    }
                    let sol = s.normalize(t, env);
                    match sol.ans.status {
                        Status::Ok | Status::Rigid if sol.ans.term != UNSET && sol.ans.term != 0 => s.term(&sol),
                        _ => t,
                    }
                };
                params = l[1..l.len() - 1].iter().map(|&t| norm(&mut s, t)).collect();
                ret = norm(&mut s, l[l.len() - 1]);
            }
            let m = f.module_of[def as usize];
            let (base_scope, mut has_alias) = if m == last_mod {
                (last_base_scope, last_has_alias)
            } else {
                let bs: &'w [u32] = f.scope_traits.get(&m).map_or(&[], Vec::as_slice);
                let ha = bs.iter().any(|&t| w.kind(t) == dk::TRAIT_ALIAS);
                last_mod = m;
                last_base_scope = bs;
                last_has_alias = ha;
                (bs, ha)
            };
            let imp = w.generics_parent(def);
            let par = w.parent(def);
            let same_body_chain = par == imp
                || (imp == NONE
                    && (par == NONE
                        || !matches!(
                            w.kind(par),
                            dk::FN | dk::ASSOC_FN | dk::IMPL | dk::TRAIT | dk::CONST | dk::ASSOC_CONST | dk::STATIC
                        )));
            let sibling_only = !matches!(w.kind(def), dk::TRAIT | dk::IMPL)
                && same_body_chain
                && (!has_body_traits || !f.body_traits.contains_key(&def))
                && !w.preds_of(def).iter().any(|pr| pr.kind == ppk::TRAIT && pr.a != 0);
            let (traits, has_deref_pred) =
                if sibling_only && (m, imp) == last_tr_key && (last_tr_borrowed || last_tr_owned.is_some()) {
                    let tr = if last_tr_borrowed {
                        std::borrow::Cow::Borrowed(base_scope)
                    } else {
                        std::borrow::Cow::Owned(last_tr_owned.as_ref().unwrap().clone())
                    };
                    (tr, env != 0 && last_has_deref_pred)
                } else {
                sc.tmp.extras.clear();
                // Traits declared in this body or in the bodies around it (`trait SpecAdvanceBy` in `advance_by`),
                // plus any enclosing trait impl's implemented trait via `World::trait_of_impl` (kept out of
                // `Facts::body_traits` to avoid ~100k redundant map entries).
                let mut o = def;
                for _ in 0..16 {
                    if o == NONE
                        || !matches!(
                            w.kind(o),
                            dk::FN
                                | dk::ASSOC_FN
                                | dk::IMPL
                                | dk::TRAIT
                                | dk::CONST
                                | dk::ASSOC_CONST
                                | dk::STATIC
                        )
                    {
                        break;
                    }
                    if has_body_traits && let Some(ts) = f.body_traits.get(&o) {
                        for &t in ts {
                            if base_scope.binary_search(&t).is_err() && !sc.tmp.extras.contains(&t) {
                                if w.kind(t) == dk::TRAIT_ALIAS {
                                    has_alias = true;
                                }
                                sc.tmp.extras.push(t);
                            }
                        }
                    }
                    if w.kind(o) == dk::IMPL {
                        let tr = w.trait_of_impl(o);
                        if tr != NONE && base_scope.binary_search(&tr).is_err() && !sc.tmp.extras.contains(&tr) {
                            sc.tmp.extras.push(tr);
                        }
                    }
                    o = w.parent(o);
                }
                // Inside a trait impl the implemented trait is in scope (rustc's `current_trait_ref`): `kind.fmt(f)` in
                // `impl fmt::Display for Error` is `Display::fmt` though only `fmt` is imported.
                if imp != NONE && w.kind(imp) == dk::IMPL {
                    let tr = w.trait_of_impl(imp);
                    if tr != NONE && base_scope.binary_search(&tr).is_err() && !sc.tmp.extras.contains(&tr) {
                        sc.tmp.extras.push(tr);
                    }
                }
                sc.tmp.bound_traits.clear();
                let mut d = def;
                for _ in 0..4 {
                    if d == NONE {
                        break;
                    }
                    if w.kind(d) == dk::TRAIT && !sc.tmp.bound_traits.contains(&d) {
                        sc.tmp.bound_traits.push(d);
                    }
                    for pr in w.preds_of(d) {
                        if pr.kind == ppk::TRAIT && pr.a != 0 && !sc.tmp.bound_traits.contains(&pr.b) {
                            sc.tmp.bound_traits.push(pr.b);
                        }
                    }
                    d = w.generics_parent(d);
                }
                // Supertraits.
                let mut i = 0;
                while i < sc.tmp.bound_traits.len() && sc.tmp.bound_traits.len() < 64 {
                    let t = sc.tmp.bound_traits[i];
                    for pr in w.preds_of(t) {
                        if pr.kind == ppk::TRAIT
                            && pr.tags & ppk::TAG_SUPER != 0
                            && !sc.tmp.bound_traits.contains(&pr.b)
                        {
                            sc.tmp.bound_traits.push(pr.b);
                        }
                    }
                    i += 1;
                }
                for &t in &sc.tmp.bound_traits {
                    if base_scope.binary_search(&t).is_err() && !sc.tmp.extras.contains(&t) {
                        sc.tmp.extras.push(t);
                    }
                }
                let out = if !has_alias && sc.tmp.extras.is_empty() {
                    std::borrow::Cow::Borrowed(base_scope)
                } else if !has_alias && sc.tmp.extras.len() == 1 {
                    let ex = sc.tmp.extras[0];
                    let pos = base_scope.partition_point(|&x| x < ex);
                    let mut v = Vec::with_capacity(base_scope.len() + 1);
                    v.extend_from_slice(&base_scope[..pos]);
                    v.push(ex);
                    v.extend_from_slice(&base_scope[pos..]);
                    std::borrow::Cow::Owned(v)
                } else {
                    let mut v = Vec::with_capacity(base_scope.len() + sc.tmp.extras.len());
                    v.extend_from_slice(base_scope);
                    v.extend_from_slice(&sc.tmp.extras);
                    // A trait alias in scope brings the traits it names (`use inner::Bar` with `trait Bar = Foo;` makes
                    // `q.foo()` `Foo::foo`), through aliases of aliases.
                    if has_alias {
                        let mut i = 0;
                        while i < v.len() && v.len() < 4096 {
                            let t = v[i];
                            if w.kind(t) == dk::TRAIT_ALIAS {
                                for pr in w.preds_of(t) {
                                    if pr.kind == ppk::TRAIT && pr.tags & ppk::TAG_SUPER != 0 && !v.contains(&pr.b) {
                                        v.push(pr.b);
                                    }
                                }
                            }
                            i += 1;
                        }
                    }
                    v.sort_unstable();
                    v.dedup();
                    std::borrow::Cow::Owned(v)
                };
                let hdp = env != 0
                    && !sc.tmp.bound_traits.is_empty()
                    && (sc.tmp.bound_traits.len() >= 64
                        || lang.deref == NONE
                        || sc.tmp.bound_traits.contains(&lang.deref)
                        || sc.tmp.bound_traits.iter().any(|&t| w.kind(t) == dk::TRAIT_ALIAS));
                if sibling_only && bodies.len() > 1 {
                    last_tr_key = (m, imp);
                    last_has_deref_pred = hdp;
                    match &out {
                        std::borrow::Cow::Borrowed(_) => {
                            last_tr_borrowed = true;
                            last_tr_owned = None;
                        }
                        std::borrow::Cow::Owned(v) => {
                            last_tr_borrowed = false;
                            last_tr_owned = Some(v.clone());
                        }
                    }
                }
                (out, hdp)
            };
            let kr = bk.unwrap_or(u32::MAX);
            let edition = f.crate_edition.get(kr as usize).copied().unwrap_or(2024);
            let (pin_ergonomics, arbitrary_self_types) = if has_crate_flags {
                let cfl = lang.crate_flags.get(kr as usize).copied().unwrap_or(0);
                (cfl & cf::PIN_ERGONOMICS != 0, cfl & cf::ARBITRARY_SELF_TYPES != 0)
            } else {
                let feats = f.crate_features.get(kr as usize).map_or(&[][..], Vec::as_slice);
                (
                    feats.iter().any(|x| x == "pin_ergonomics"),
                    feats.iter().any(|x| x == "arbitrary_self_types" || x == "arbitrary_self_types_pointers"),
                )
            };
            bi.push(BodyInfo {
                base: n,
                len: b.len() as u32,
                env,
                ret,
                params,
                def,
                unsupported: unsup,
                unsupported_node: UNSET,
                traits,
                edition,
                pin_ergonomics,
                arbitrary_self_types,
                has_closure_like: false,
                has_deref_pred,
            });
            n += b.len() as u32;
        }
        let nn = n as usize;
        let stats = WaveStats { bodies: bodies.len(), nodes: nn, ..Default::default() };
        let ents0 = s.tcx.n_ents() as u32;
        lang.coerce_adts.get_or_init(|| Chk::coerce_unsized_adts(w, &s.tcx));
        lang.deref_adts.get_or_init(|| Chk::deref_adts(w, &s.tcx, lang.deref));
        // Reset every pooled buffer in `sc` cleanly while preserving heap capacity.
        sc.inf.reset(nn);
        sc.ty.clear();
        sc.ty.resize(nn, UNSET);
        sc.pexp.clear();
        sc.pexp.resize(nn, UNSET);
        sc.bm.clear();
        sc.bm.resize(nn, 255);
        sc.pend.clear();
        sc.alive.clear();
        if sc.by_body.len() > 256 {
            sc.by_body.truncate(256);
        }
        for v in &mut sc.by_body {
            v.clear();
        }
        if sc.by_body.len() < bodies.len() {
            sc.by_body.resize_with(bodies.len(), Vec::new);
        }
        sc.pend_org.clear();
        sc.callee.clear();
        sc.adj.clear();
        sc.target.clear();
        sc.target.resize(nn, NONE);
        sc.has_break.clear();
        sc.has_break.resize(nn, false);
        sc.const_vars.clear();
        sc.closure_count.clear();
        sc.closure_path.clear();
        sc.closure_g.clear();
        sc.closure_ret.clear();
        sc.async_ret.clear();
        sc.closures.clear();
        sc.tail_coerce.clear();
        sc.tail_coerce.resize(nn, false);
        sc.ref_expect.clear();
        sc.padj.clear();
        sc.pover.clear();
        sc.pmut.clear();
        sc.cl_info.clear();
        sc.cap_copy.clear();
        sc.cl_expected.clear();
        sc.coro.clear();
        sc.cl_upvars.clear();
        sc.never_to.clear();
        sc.diverging.clear();
        sc.never_scrut.clear();
        sc.coerce_to.clear();
        sc.expect_at.clear();
        sc.opaque_vars.clear();
        if !keep_solver_caches || !single_krate {
            sc.oblig_ok.clear();
            sc.deref_cache.clear();
            sc.proj_cache.clear();
            sc.trait_eval_cache.clear();
        }
        sc.errs.clear();
        Chk {
            f,
            w,
            s,
            inf: sc.inf,
            lang,
            bodies,
            bi,
            ty: sc.ty,
            pexp: sc.pexp,
            bm: sc.bm,
            pend: sc.pend,
            alive: sc.alive,
            by_body: sc.by_body,
            pend_org: sc.pend_org,
            callee: sc.callee,
            adj: sc.adj,
            n_nodes: nn,
            stats,
            target: sc.target,
            has_break: sc.has_break,
            phase: 0,
            pat_hold: false,
            const_vars: sc.const_vars,
            closure_count: sc.closure_count,
            closure_path: sc.closure_path,
            closure_g: sc.closure_g,
            use_eval: false,
            register_nested: false,
            closure_next: None,
            closure_ret: sc.closure_ret,
            async_ret: sc.async_ret,
            closures: sc.closures,
            tail_coerce: sc.tail_coerce,
            ref_expect: sc.ref_expect,
            padj: sc.padj,
            pover: sc.pover,
            pmut: sc.pmut,
            cl_info: sc.cl_info,
            cap_copy: sc.cap_copy,
            cl_expected: sc.cl_expected,
            coro: sc.coro,
            cl_upvars: sc.cl_upvars,
            never_to: sc.never_to,
            diverging: sc.diverging,
            never_scrut: sc.never_scrut,
            coerce_to: sc.coerce_to,
            expect_at: sc.expect_at,
            opaque_vars: sc.opaque_vars,
            ents0,
            oblig_ok: sc.oblig_ok,
            deref_cache: sc.deref_cache,
            proj_cache: sc.proj_cache,
            trait_eval_cache: sc.trait_eval_cache,
            infer_ty0: sc.infer_ty0,
            infer_ty1: sc.infer_ty1,
            single_krate,
            skip_concrete_obligs: false,
            errs: sc.errs,
            scratch_tmp: sc.tmp,
        }
    }

    pub fn into_solver(self) -> Solver<'w> {
        self.s
    }

    /// Returns the solver and the checker's reusable scratch storage for the worker's next chunk.
    pub fn into_parts(self) -> (Solver<'w>, ChkScratch) {
        let sc = ChkScratch {
            inf: self.inf,
            ty: self.ty,
            pexp: self.pexp,
            bm: self.bm,
            pend: self.pend,
            alive: self.alive,
            by_body: self.by_body,
            pend_org: self.pend_org,
            callee: self.callee,
            adj: self.adj,
            target: self.target,
            has_break: self.has_break,
            const_vars: self.const_vars,
            closure_count: self.closure_count,
            closure_path: self.closure_path,
            closure_g: self.closure_g,
            closure_ret: self.closure_ret,
            async_ret: self.async_ret,
            closures: self.closures,
            tail_coerce: self.tail_coerce,
            ref_expect: self.ref_expect,
            padj: self.padj,
            pover: self.pover,
            pmut: self.pmut,
            cl_info: self.cl_info,
            cap_copy: self.cap_copy,
            cl_expected: self.cl_expected,
            coro: self.coro,
            cl_upvars: self.cl_upvars,
            never_to: self.never_to,
            diverging: self.diverging,
            never_scrut: self.never_scrut,
            coerce_to: self.coerce_to,
            expect_at: self.expect_at,
            opaque_vars: self.opaque_vars,
            oblig_ok: self.oblig_ok,
            deref_cache: self.deref_cache,
            proj_cache: self.proj_cache,
            trait_eval_cache: self.trait_eval_cache,
            infer_ty0: self.infer_ty0,
            infer_ty1: self.infer_ty1,
            errs: self.errs,
            tmp: self.scratch_tmp,
        };
        (self.s, sc)
    }

    /// Rounds until nothing fires. Returns the number of rounds run.
    fn rounds(&mut self) -> usize {
        let mut r = 0;
        while r < MAX_ROUNDS {
            self.inf.drain(&mut self.s.tcx);
            let alive_len = self.alive.len();
            let live = alive_len as u32;
            self.stats.max_pending = self.stats.max_pending.max(live);
            let mut fired = 0u32;
            let mut w = 0usize;
            for k in 0..alive_len {
                let i = self.alive[k] as usize;
                if self.fire(i) == Fire::Done {
                    self.pend[i].alive = false;
                    fired += 1;
                } else {
                    self.alive[w] = i as u32;
                    w += 1;
                }
            }
            let total_alive = self.alive.len();
            let new_items = total_alive > alive_len;
            if w < alive_len {
                if new_items {
                    self.alive.copy_within(alive_len..total_alive, w);
                }
                self.alive.truncate(w + (total_alive - alive_len));
            }
            self.inf.drain(&mut self.s.tcx);
            if !self.inf.deferred.is_empty() {
                self.deferred_aliases();
            }
            self.stats.pending_per_round.push(live);
            self.stats.fired_per_round.push(fired);
            r += 1;
            if fired == 0 && !new_items {
                break;
            }
            if live == 0 {
                break;
            }
        }
        if r >= MAX_ROUNDS {
            self.stats.budget_overflow = true;
        }
        r
    }

    fn deferred_aliases(&mut self) {
        self.deferred_unify();
        self.inf.drain(&mut self.s.tcx);
    }

    /// Normalizes the alias pairs the drains deferred and queues the equalities (the next drain applies them).
    pub(crate) fn deferred_unify(&mut self) {
        let mut d = std::mem::take(&mut self.inf.deferred);
        let mut orgs = std::mem::take(&mut self.inf.deferred_org);
        let has_orgs = orgs.len() == d.len();
        for (idx, &(a, b)) in d.iter().enumerate() {
            let o = if has_orgs { orgs[idx] } else { UNSET };
            if o != UNSET {
                self.set_body_krate(self.body_of(o));
            }
            let ra = self.resolve(a);
            let sol = self.s.normalize(ra, 0);
            if matches!(sol.ans.status, Status::Ok) && sol.ans.term != UNSET {
                let t = self.s.term(&sol);
                if t != ra {
                    self.inf.push_org(t, b, o);
                }
            }
        }
        d.clear();
        orgs.clear();
        if self.inf.deferred.is_empty() {
            self.inf.deferred = d;
        }
        if self.inf.deferred_org.is_empty() {
            self.inf.deferred_org = orgs;
        }
    }

    /// Between phases 1 and 2: integer and float variables, then diverging type variables fall back to `()`, or to `!`
    /// in a body of edition 2024 (rustc's `diverging_fallback_behavior`).
    pub(crate) fn fallback(&mut self) {
        self.int_fallback();
        for i in 0..self.diverging.len() {
            let (v, bi) = self.diverging[i];
            if self.is_unresolved_var(v) {
                self.unify(v, if self.edition(bi as usize) >= 2024 { ty::NEVER } else { ty::UNIT });
            }
        }
        self.diverging.clear();
    }

    /// After the last phase: const variables nothing determined are the error const again (no const inference beyond
    /// unification).
    pub(crate) fn settle_consts(&mut self) {
        for i in 0..self.const_vars.len() {
            let v = self.const_vars[i];
            if self.inf.ivar[v as usize] == concorde_ty::consts::UNSET {
                self.inf.ivar[v as usize] = self.error_const();
            }
        }
        self.const_vars.clear();
    }

    pub(crate) fn int_fallback(&mut self) {
        for v in 0..self.inf.ivar.len() {
            if self.inf.ivar[v] == UNSET {
                match self.inf.class[v] {
                    1 => self.inf.ivar[v] = ty::INT0 + 2,
                    2 => self.inf.ivar[v] = ty::FLOAT0 + 2,
                    _ => {}
                }
            }
        }
    }

    pub fn run(&mut self) {
        self.define_opaque_returns();
        self.gen_all();
        let mut r0 = self.rounds();
        // Expectations that never come, released in rustc's order (rule 1046, `expect_late.rs`).
        if !self.alive.is_empty() {
            for _ in 0..64 {
                if !self.release_first_waits() {
                    break;
                }
                r0 += self.rounds();
            }
        }
        self.stats.rounds = r0;
        let mut total = r0;
        self.phase = 1;
        if !self.alive.is_empty() || !self.inf.eqs.is_empty() || !self.inf.deferred.is_empty() {
            self.pat_hold = true;
            total += self.rounds();
            self.pat_hold = false;
            if !self.alive.is_empty() || !self.inf.eqs.is_empty() || !self.inf.deferred.is_empty() {
                total += self.rounds();
            }
        }
        self.fallback();
        self.phase = 2;
        if !self.alive.is_empty() || !self.inf.eqs.is_empty() || !self.inf.deferred.is_empty() {
            total += self.rounds();
        }
        self.stats.fallback_phases = 2;
        self.stats.rounds_total = total;
        if !self.const_vars.is_empty() {
            self.settle_consts();
        }
        for &idx in &self.alive {
            self.stats.stuck[self.pend[idx as usize].kind as usize] += 1;
        }
        if !self.inf.fails.is_empty() || !self.inf.gaps.is_empty() {
            self.collect_errs();
        }
        self.analyze_captures();
        let st = &self.inf.st;
        self.stats.unify_steps = st.steps;
        self.stats.unify_passes = st.passes;
        self.stats.max_chain = st.max_chain;
        self.stats.max_pass_len = st.max_pass_len;
        self.stats.mismatches += st.mismatches;
        if st.budget_hits > 0 {
            self.stats.budget_overflow = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::ast::{Body, NONE, k, lit};
    use crate::cx::{Chk, ChkScratch, Lang, cf};
    use crate::exec::Verdict;
    use crate::test_util::{base_tcx, def, empty_facts, empty_world, fn_sig};
    use concorde_resolve::consts::dk;
    use concorde_ty::consts::ty;
    use concorde_ty::solve_cpu::Solver;

    fn fn_lit_body(def: u32, val: u64, is_bool: bool) -> Body {
        let mut b = Body { def, ..Default::default() };
        let root = b.push(k::FN, 0, 0, NONE, [NONE, NONE]);
        let blk = b.push(k::E_BLOCK, 0, 0, root, [NONE, NONE]);
        let stmt = b.push(k::STMT_EXPR, 0, 0, blk, [NONE, NONE]);
        let e = b.push(k::E_LIT, 0, 0, stmt, [NONE, NONE]);
        b.lit[e as usize] = if is_bool { lit::BOOL } else { lit::INT };
        b.litval[e as usize] = val;
        b.size[root as usize] = b.len() as u32;
        b.size[blk as usize] = b.len() as u32 - blk;
        b.size[stmt as usize] = b.len() as u32 - stmt;
        b
    }

    /// Reusing a `ChkScratch` across waves (including after a dirty wave with type errors, maps, and larger node
    /// counts) must produce bit-for-bit identical `TypedBody`s and `Verdict`s as a fresh `Chk::new`, and precomputed
    /// `Lang::crate_flags` must match `Facts::crate_features`.
    #[test]
    fn scratch_reuse_is_bit_identical_and_resets_dirty_state() {
        let mut tcx = base_tcx();
        let sig_u32 = fn_sig(&mut tcx, &[], ty::UINT0 + 2);
        let sig_bool = fn_sig(&mut tcx, &[], ty::BOOL);
        tcx.freeze();

        let mut w = empty_world(4);
        w.defs[0] = def(dk::MOD, NONE, 0);
        for d in 1..4 {
            w.defs[d] = def(dk::FN, 0, 0);
        }
        w.ty_of[1] = sig_u32;
        w.ty_of[2] = sig_bool;
        w.ty_of[3] = sig_u32;

        let mut f = empty_facts(&w);
        f.crate_features = vec![vec![
            "pin_ergonomics".into(),
            "arbitrary_self_types_pointers".into(),
            "deref_patterns".into(),
            "specialization".into(),
        ]];
        let lang = Lang::new(&f);
        let want_fl = cf::PIN_ERGONOMICS | cf::ARBITRARY_SELF_TYPES | cf::DEREF_PATTERNS | cf::SPECIALIZATION;
        assert_eq!(lang.crate_flags[0] & want_fl, want_fl);

        // Wave 1: dirty wave with a type mismatch (returns `true` for `fn() -> u32`) + valid body.
        let b_dirty = fn_lit_body(1, 1, true);
        let b_bool = fn_lit_body(2, 1, true);
        // Wave 2: clean smaller wave after the dirty wave.
        let b_clean = fn_lit_body(3, 42, false);

        // Fresh baseline on wave 2.
        let mut fresh = Chk::new(&f, &w, Solver::new(&w, tcx.clone()), &lang, vec![&b_clean]);
        fresh.run();
        let (fresh_tb, fresh_v) = fresh.typed_with_verdicts(false);

        // Reused scratch: wave 1 (dirty + synthetic map residue) -> wave 2 (clean).
        let sc = ChkScratch::default();
        let mut chk1 = Chk::new_with_scratch(&f, &w, Solver::new(&w, tcx.clone()), &lang, vec![&b_dirty, &b_bool], sc);
        chk1.run();
        chk1.never_to.insert(0, ty::UNIT);
        chk1.ref_expect.insert(0, ());
        chk1.expect_at.insert(0, (ty::BOOL, true));
        chk1.coerce_to.insert(0, ty::BOOL);
        chk1.oblig_ok.insert((0, 1, ty::BOOL, super::UNSET), ());
        chk1.deref_cache.insert((0, ty::BOOL), NONE);
        chk1.proj_cache.insert((0, 1, ty::BOOL, super::UNSET), (ty::CHAR, false));
        chk1.trait_eval_cache.insert((0, 1, ty::BOOL), 2);
        let _ = chk1.typed_with_verdicts(false);
        let (s1, sc) = chk1.into_parts();

        let mut chk2 = Chk::new_with_scratch(&f, &w, s1, &lang, vec![&b_clean], sc);
        assert!(chk2.bi[0].pin_ergonomics && chk2.bi[0].arbitrary_self_types && chk2.deref_patterns(0));
        assert!(
            chk2.never_to.is_empty()
                && chk2.ref_expect.is_empty()
                && chk2.expect_at.is_empty()
                && chk2.oblig_ok.is_empty()
                && chk2.deref_cache.is_empty()
                && chk2.proj_cache.is_empty()
                && chk2.trait_eval_cache.is_empty()
        );
        chk2.run();
        let (reuse_tb, reuse_v) = chk2.typed_with_verdicts(false);

        assert_eq!(fresh_v, vec![Verdict::Clean]);
        assert_eq!(reuse_v, fresh_v);
        assert_eq!(reuse_tb[0].ty, fresh_tb[0].ty);
        assert_eq!(reuse_tb[0].pexp, fresh_tb[0].pexp);
        assert_eq!(reuse_tb[0].bm, fresh_tb[0].bm);
        assert_eq!(reuse_tb[0].ret, fresh_tb[0].ret);
        assert_eq!(reuse_tb[0].errors, fresh_tb[0].errors);

        // `infer_ty0` persists across waves on the same solver and self-validates cleanly when paired with a fresh solver.
        let (_, sc2) = chk2.into_parts();
        assert!(!sc2.infer_ty0.is_empty());
        let mut chk3 = Chk::new_with_scratch(&f, &w, Solver::new(&w, tcx.clone()), &lang, vec![&b_clean], sc2);
        let t0 = chk3.vty_cached(0, 0);
        assert_eq!(chk3.s.tcx.as_infer(t0), Some((0, 0)));
        assert_eq!(chk3.vty_cached(0, 0), t0);
        chk3.run();
        let (swap_tb, swap_v) = chk3.typed_with_verdicts(false);
        assert_eq!(swap_v, fresh_v);
        assert_eq!(swap_tb[0].ty, fresh_tb[0].ty);
    }

    #[test]
    fn nested_fn_inside_trait_impl_inherits_trait_without_body_traits_map() {
        let mut tcx = base_tcx();
        let sig_u32 = fn_sig(&mut tcx, &[], ty::UINT0 + 2);
        tcx.freeze();

        // 0: mod, 1: trait, 2: impl Trait for T, 3: assoc fn (parent=2), 4: nested fn inside method (parent=3)
        let mut w = empty_world(5);
        w.defs[0] = def(dk::MOD, NONE, 0);
        w.defs[1] = def(dk::TRAIT, 0, 1);
        w.defs[2] = def(dk::IMPL, 0, 2);
        w.defs[3] = def(dk::ASSOC_FN, 2, 3);
        w.defs[4] = def(dk::FN, 3, 4);
        w.impl_trait[2] = 1;
        w.ty_of[3] = sig_u32;
        w.ty_of[4] = sig_u32;

        // `body_traits` is intentionally empty: both direct method and nested fn must see trait 1 via `trait_of_impl`.
        let f = empty_facts(&w);
        let lang = Lang::new(&f);
        let b_method = fn_lit_body(3, 1, false);
        let b_nested = fn_lit_body(4, 2, false);
        let chk = Chk::new(&f, &w, Solver::new(&w, tcx.clone()), &lang, vec![&b_method, &b_nested]);
        assert!(chk.bi[0].traits.contains(&1), "direct trait-impl method must inherit trait 1");
        assert!(chk.bi[1].traits.contains(&1), "nested fn inside trait-impl method must inherit trait 1");
    }

    /// Inert structural AST nodes (`FN`, `STMT_EXPR`) must stay `0` in `TypedBody::ty` (no garbage `tk::INFER`
    /// allocated, exported, or imported), allowing base-only bodies to skip `Map::body_at` (`body_needs_fix == false`).
    #[test]
    fn inert_structural_nodes_leave_zero_ty_and_skip_fix() {
        let mut tcx = base_tcx();
        let sig_u32 = fn_sig(&mut tcx, &[], ty::UINT0 + 2);
        tcx.freeze();
        let base = crate::merge::Base::of(&tcx);

        let mut w = empty_world(2);
        w.defs[0] = def(dk::MOD, NONE, 0);
        w.defs[1] = def(dk::FN, 0, 0);
        w.ty_of[1] = sig_u32;
        let f = empty_facts(&w);
        let lang = Lang::new(&f);
        let b = fn_lit_body(1, 7, false);

        let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx.clone()), &lang, vec![&b]);
        chk.run();
        let (mut typed, verdicts) = chk.typed_with_verdicts(false);
        assert_eq!(verdicts, vec![Verdict::Clean]);
        // Nodes: 0=FN (inert), 1=E_BLOCK (u32), 2=STMT_EXPR (inert), 3=E_LIT (u32).
        assert_eq!(typed[0].ty, vec![0, ty::UINT0 + 2, 0, ty::UINT0 + 2]);

        let mut ex = crate::merge::Export::new(&chk.s.tcx, base);
        ex.body(&mut typed[0]);
        let d = ex.finish();
        assert_eq!(d.body_needs_fix, vec![false], "base-only fn must not need Map::body fixup");
        let mut dst = tcx.clone();
        let n0 = dst.n_ents();
        let p0 = dst.pool_len();
        let _ = crate::merge::Import::new(&mut dst, base, 100).chunk(&d);
        assert_eq!((dst.n_ents(), dst.pool_len()), (n0, p0), "base-only fn must export zero delta types/lists");
    }

    #[test]
    fn single_extra_trait_inserts_sorted_without_sort() {
        let mut tcx = base_tcx();
        let sig_u32 = fn_sig(&mut tcx, &[], ty::UINT0 + 2);
        tcx.freeze();

        // Traits 1, 3, 5, 7, 9; module 0 already has sorted [3, 7] in scope.
        // Impl 10 implements trait 1 (before all), impl 11 implements trait 5 (middle), impl 12 implements trait 9 (end).
        let mut w = empty_world(16);
        w.defs[0] = def(dk::MOD, NONE, 0);
        for tr in [1usize, 3, 5, 7, 9] {
            w.defs[tr] = def(dk::TRAIT, 0, tr as u32);
        }
        w.defs[10] = def(dk::IMPL, 0, 10);
        w.defs[11] = def(dk::IMPL, 0, 11);
        w.defs[12] = def(dk::IMPL, 0, 12);
        w.impl_trait[10] = 1;
        w.impl_trait[11] = 5;
        w.impl_trait[12] = 9;
        w.defs[13] = def(dk::ASSOC_FN, 10, 13);
        w.defs[14] = def(dk::ASSOC_FN, 11, 14);
        w.defs[15] = def(dk::ASSOC_FN, 12, 15);
        for d in [13usize, 14, 15] {
            w.ty_of[d] = sig_u32;
        }
        let mut f = empty_facts(&w);
        f.scope_traits.insert(0, vec![3, 7]);
        let lang = Lang::new(&f);
        let b0 = fn_lit_body(13, 1, false);
        let b1 = fn_lit_body(14, 2, false);
        let b2 = fn_lit_body(15, 3, false);
        let chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b0, &b1, &b2]);
        assert_eq!(&*chk.bi[0].traits, &[1u32, 3, 7][..]);
        assert_eq!(&*chk.bi[1].traits, &[3u32, 5, 7][..]);
        assert_eq!(&*chk.bi[2].traits, &[3u32, 7, 9][..]);
    }
}
