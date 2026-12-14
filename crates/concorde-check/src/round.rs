//! The wave driver: setup, constraint generation, rounds of unify + fire until nothing changes, fallback phases.

use crate::ast::Body;
use crate::cx::{BodyInfo, Chk, Lang};
use crate::facts::Facts;
use crate::fire::Fire;
use crate::infer::Infer;
use crate::stats::WaveStats;
use concorde_resolve::consts::dk;
use concorde_ty::consts::{NONE, UNSET, pk as ppk, tf, tk, ty};
use concorde_ty::solve_cpu::tcx::FxMap;
use concorde_ty::solve_cpu::{Solver, Status, World};

pub const MAX_ROUNDS: usize = 400;

impl<'w> Chk<'w> {
    pub fn new(f: &'w Facts, w: &'w World, mut s: Solver<'w>, lang: &'w Lang, bodies: Vec<&'w Body>) -> Chk<'w> {
        let mut bi = vec![];
        let mut n = 0u32;
        for b in &bodies {
            let def = b.def;
            s.set_krate(f.krate.get(def as usize).copied());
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
            } else {
                let l = s.tcx.list(s.tcx.ent(sig)[1]).to_vec();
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
            let base_scope: &'w [u32] = f.scope_traits.get(&f.module_of[def as usize]).map_or(&[], Vec::as_slice);
            let mut has_alias = base_scope.iter().any(|&t| w.kind(t) == dk::TRAIT_ALIAS);
            let mut extras: Vec<u32> = Vec::new();
            // Traits declared in this body or in the bodies around it (`trait SpecAdvanceBy` in `advance_by`).
            let mut o = def;
            for _ in 0..16 {
                if o == NONE
                    || !matches!(
                        w.kind(o),
                        dk::FN | dk::ASSOC_FN | dk::IMPL | dk::TRAIT | dk::CONST | dk::ASSOC_CONST | dk::STATIC
                    )
                {
                    break;
                }
                if let Some(ts) = f.body_traits.get(&o) {
                    for &t in ts {
                        if base_scope.binary_search(&t).is_err() && !extras.contains(&t) {
                            if w.kind(t) == dk::TRAIT_ALIAS {
                                has_alias = true;
                            }
                            extras.push(t);
                        }
                    }
                }
                o = w.parent(o);
            }
            // Inside a trait impl the implemented trait is in scope (rustc's `current_trait_ref`): `kind.fmt(f)` in
            // `impl fmt::Display for Error` is `Display::fmt` though only `fmt` is imported.
            let imp = w.generics_parent(def);
            if imp != NONE && w.kind(imp) == dk::IMPL {
                let tr = w.trait_of_impl(imp);
                if tr != NONE && base_scope.binary_search(&tr).is_err() && !extras.contains(&tr) {
                    extras.push(tr);
                }
            }
            let mut bound_traits: Vec<u32> = Vec::new();
            let mut d = def;
            for _ in 0..4 {
                if d == NONE {
                    break;
                }
                if w.kind(d) == dk::TRAIT {
                    bound_traits.push(d);
                }
                for pr in w.preds_of(d) {
                    if pr.kind == ppk::TRAIT && pr.a != 0 {
                        bound_traits.push(pr.b);
                    }
                }
                d = w.generics_parent(d);
            }
            // Supertraits.
            let mut i = 0;
            while i < bound_traits.len() && bound_traits.len() < 64 {
                let t = bound_traits[i];
                for pr in w.preds_of(t) {
                    if pr.kind == ppk::TRAIT && pr.tags & ppk::TAG_SUPER != 0 && !bound_traits.contains(&pr.b) {
                        bound_traits.push(pr.b);
                    }
                }
                i += 1;
            }
            for t in bound_traits {
                if base_scope.binary_search(&t).is_err() && !extras.contains(&t) {
                    extras.push(t);
                }
            }
            let traits = if !has_alias && extras.is_empty() {
                std::borrow::Cow::Borrowed(base_scope)
            } else {
                let mut v = Vec::with_capacity(base_scope.len() + extras.len());
                v.extend_from_slice(base_scope);
                v.extend_from_slice(&extras);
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
            let kr = f.krate.get(def as usize).copied().unwrap_or(u32::MAX);
            let edition = f.crate_edition.get(kr as usize).copied().unwrap_or(2024);
            let feats = f.crate_features.get(kr as usize).map_or(&[][..], Vec::as_slice);
            let pin_ergonomics = feats.iter().any(|x| x == "pin_ergonomics");
            let arbitrary_self_types =
                feats.iter().any(|x| x == "arbitrary_self_types" || x == "arbitrary_self_types_pointers");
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
            });
            n += b.len() as u32;
        }
        let nn = n as usize;
        let stats = WaveStats { bodies: bodies.len(), nodes: nn, ..Default::default() };
        let inf = Infer::new(nn);
        let ents0 = s.tcx.n_ents() as u32;
        lang.coerce_adts.get_or_init(|| Chk::coerce_unsized_adts(w, &s.tcx));
        Chk {
            f,
            w,
            s,
            inf,
            lang,
            bodies,
            bi,
            ty: vec![UNSET; nn],
            pexp: vec![UNSET; nn],
            bm: vec![255; nn],
            pend: vec![],
            alive: vec![],
            by_body: vec![],
            pend_org: vec![],
            callee: FxMap::default(),
            adj: FxMap::default(),
            n_nodes: nn,
            stats,
            target: vec![NONE; nn],
            has_break: vec![false; nn],
            phase: 0,
            pat_hold: false,
            const_vars: vec![],
            closure_count: FxMap::default(),
            closure_path: FxMap::default(),
            closure_g: FxMap::default(),
            use_eval: false,
            register_nested: false,
            closure_next: None,
            closure_ret: FxMap::default(),
            async_ret: FxMap::default(),
            closures: vec![],
            tail_coerce: vec![false; nn],
            ref_expect: FxMap::default(),
            padj: FxMap::default(),
            pover: FxMap::default(),
            pmut: Default::default(),
            cl_info: FxMap::default(),
            cap_copy: FxMap::default(),
            cl_expected: FxMap::default(),
            coro: FxMap::default(),
            cl_upvars: FxMap::default(),
            never_to: FxMap::default(),
            diverging: vec![],
            never_scrut: FxMap::default(),
            coerce_to: FxMap::default(),
            expect_at: FxMap::default(),
            opaque_vars: vec![],
            ents0,
            errs: vec![],
        }
    }

    pub fn into_solver(self) -> Solver<'w> {
        self.s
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
        let d = std::mem::take(&mut self.inf.deferred);
        let orgs = std::mem::take(&mut self.inf.deferred_org);
        let orgs = if orgs.len() == d.len() { orgs } else { vec![UNSET; d.len()] };
        for ((a, b), o) in d.into_iter().zip(orgs) {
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
    }

    /// Between phases 1 and 2: integer and float variables, then diverging type variables fall back to `()`, or to `!`
    /// in a body of edition 2024 (rustc's `diverging_fallback_behavior`).
    pub(crate) fn fallback(&mut self) {
        self.int_fallback();
        for (v, bi) in std::mem::take(&mut self.diverging) {
            if self.is_unresolved_var(v) {
                self.unify(v, if self.edition(bi as usize) >= 2024 { ty::NEVER } else { ty::UNIT });
            }
        }
    }

    /// After the last phase: const variables nothing determined are the error const again (no const inference beyond
    /// unification).
    pub(crate) fn settle_consts(&mut self) {
        for v in std::mem::take(&mut self.const_vars) {
            if self.inf.ivar[v as usize] == concorde_ty::consts::UNSET {
                self.inf.ivar[v as usize] = self.error_const();
            }
        }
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
        for _ in 0..64 {
            if !self.release_first_waits() {
                break;
            }
            r0 += self.rounds();
        }
        self.stats.rounds = r0;
        let mut total = r0;
        self.phase = 1;
        self.pat_hold = true;
        total += self.rounds();
        self.pat_hold = false;
        total += self.rounds();
        self.fallback();
        self.phase = 2;
        total += self.rounds();
        self.stats.fallback_phases = 2;
        self.stats.rounds_total = total;
        self.settle_consts();
        for p in &self.pend {
            if p.alive {
                self.stats.stuck[p.kind as usize] += 1;
            }
        }
        self.collect_errs();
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
