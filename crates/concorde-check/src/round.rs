//! The wave driver: setup, constraint generation, rounds of unify + fire until nothing changes, fallback phases.

use crate::ast::Body;
use crate::cx::{BodyInfo, Chk, Lang};
use crate::facts::Facts;
use crate::fire::Fire;
use crate::gpu::prof::{self, sp};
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
            if crate::dbg::on(crate::dbg::DEBUG) {
                eprintln!("new body {}", f.paths[def as usize]);
            }
            let env = {
                let _p = prof::span(sp::ENV);
                s.env_of_def(def)
            };
            let (mut params, mut ret, mut unsup) = (vec![], ty::ERROR, None);
            let sig = w.ty_of[def as usize];
            if b.ret_override != 0 {
                ret = b.ret_override;
            } else if matches!(w.kind(def), dk::CONST | dk::ASSOC_CONST | dk::STATIC) && sig != 0 {
                ret = sig;
                if s.tcx.flags(sig) & tf::HAS_PROJ != 0 {
                    let _p = prof::span(sp::NORMALIZE);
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
                    let _p = prof::span(sp::NORMALIZE);
                    let sol = s.normalize(t, env);
                    match sol.ans.status {
                        Status::Ok | Status::Rigid if sol.ans.term != UNSET && sol.ans.term != 0 => s.term(&sol),
                        _ => t,
                    }
                };
                params = l[1..l.len() - 1].iter().map(|&t| norm(&mut s, t)).collect();
                ret = norm(&mut s, l[l.len() - 1]);
            }
            let _ps = prof::span(sp::SCOPE);
            let mut scope_traits = f.scope_traits.get(&f.module_of[def as usize]).cloned().unwrap_or_default();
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
                    scope_traits.extend(ts.iter().copied().filter(|t| !scope_traits.contains(t)).collect::<Vec<_>>());
                }
                o = w.parent(o);
            }
            // A trait alias in scope brings the traits it names (`use inner::Bar` with `trait Bar = Foo;` makes `q.foo()`
            // `Foo::foo`), through aliases of aliases.
            let mut i = 0;
            while i < scope_traits.len() && scope_traits.len() < 4096 {
                let t = scope_traits[i];
                if w.kind(t) == dk::TRAIT_ALIAS {
                    for pr in w.preds_of(t) {
                        if pr.kind == ppk::TRAIT && pr.tags & ppk::TAG_SUPER != 0 && !scope_traits.contains(&pr.b) {
                            scope_traits.push(pr.b);
                        }
                    }
                }
                i += 1;
            }
            // Inside a trait impl the implemented trait is in scope (rustc's `current_trait_ref`): `kind.fmt(f)` in
            // `impl fmt::Display for Error` is `Display::fmt` though only `fmt` is imported.
            let imp = w.generics_parent(def);
            if imp != NONE && w.kind(imp) == dk::IMPL {
                let tr = w.trait_of_impl(imp);
                if tr != NONE && !scope_traits.contains(&tr) {
                    scope_traits.push(tr);
                }
            }
            let mut bound_traits = vec![];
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
            bound_traits.sort_unstable();
            bound_traits.dedup();
            drop(_ps);
            bi.push(BodyInfo {
                base: n,
                len: b.len() as u32,
                env,
                ret,
                params,
                def,
                unsupported: unsup,
                unsupported_node: UNSET,
                scope_traits,
                bound_traits,
                next_closure: 0,
            });
            n += b.len() as u32;
        }
        let nn = n as usize;
        let stats = WaveStats { bodies: bodies.len(), nodes: nn, ..Default::default() };
        let mut inf = Infer::new(nn);
        if crate::gpu::punify_metal::capture().is_some() {
            inf.track_owner = true;
            inf.n_bodies = bi.len() as u32;
            for (i, b) in bi.iter().enumerate() {
                inf.owner.extend(std::iter::repeat_n(i as u32, b.len as usize));
            }
        }
        if crate::gpu::census::enabled() || crate::gpu::census::twin_enabled() {
            let mut owner = Vec::with_capacity(nn);
            for (i, b) in bi.iter().enumerate() {
                owner.extend(std::iter::repeat_n(i as u32, b.len as usize));
            }
            inf.census = Some(Box::new(crate::gpu::census::InferCensus { owner, drains: 0 }));
        }
        let ents0 = s.tcx.ents.len() as u32;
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
            const_seen: false,
            const_vars: vec![],
            closure_count: FxMap::default(),
            closure_path: FxMap::default(),
            closure_g: FxMap::default(),
            probe_ambiguous: false,
            use_eval: false,
            register_nested: false,
            closure_next: None,
            closure_ret: FxMap::default(),
            async_ret: FxMap::default(),
            closures: vec![],
            tail_coerce: vec![false; nn],
            ref_expect: FxMap::default(),
            ref_expect_calls: crate::dbg::expect_calls(),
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
            census: None,
            ents0,
            errs: vec![],
        }
    }

    pub fn into_solver(self) -> Solver<'w> {
        self.s
    }

    fn live(&self) -> u32 {
        self.pend.iter().filter(|p| p.alive).count() as u32
    }

    /// Rounds until nothing fires. Returns the number of rounds run.
    fn rounds(&mut self) -> usize {
        let _p = prof::span(sp::ROUND_LOOP);
        let mut r = 0;
        while r < MAX_ROUNDS {
            self.drain_timed();
            let live = self.live();
            prof::round(self.phase, live);
            self.stats.max_pending = self.stats.max_pending.max(live);
            let len = self.pend.len();
            let mut fired = 0u32;
            for i in 0..len {
                if !self.pend[i].alive {
                    continue;
                }
                if self.census.is_some() {
                    self.census_item(i);
                }
                let done = self.fire(i) == Fire::Done;
                if self.census.is_some() {
                    self.census_fired(i, done);
                }
                if done {
                    self.pend[i].alive = false;
                    fired += 1;
                }
            }
            let new_items = self.pend.len() > len;
            self.drain_timed();
            self.deferred_aliases();
            self.stats.pending_per_round.push(live);
            self.stats.fired_per_round.push(fired);
            if self.census.is_some() {
                self.census_round_end();
            }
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

    fn drain_timed(&mut self) {
        let _p = prof::span(sp::DRAIN);
        self.inf.drain(&mut self.s.tcx);
    }

    fn deferred_aliases(&mut self) {
        let _p = prof::span(sp::DEFER);
        self.deferred_unify();
        self.inf.drain(&mut self.s.tcx);
    }

    /// Normalizes the alias pairs the drains deferred and queues the equalities (the next drain applies them).
    pub(crate) fn deferred_unify(&mut self) {
        let d = std::mem::take(&mut self.inf.deferred);
        let orgs = std::mem::take(&mut self.inf.deferred_org);
        let orgs = if orgs.len() == d.len() { orgs } else { vec![UNSET; d.len()] };
        for ((a, b), o) in d.into_iter().zip(orgs) {
            let ra = self.resolve(a);
            let sol = {
                let _p = prof::span(sp::NORMALIZE);
                self.s.normalize(ra, 0)
            };
            if matches!(sol.ans.status, Status::Ok) && sol.ans.term != UNSET {
                let t = self.s.term(&sol);
                if t != ra {
                    self.inf.push_org(t, b, o);
                }
            }
        }
    }

    /// Between phases 1 and 2 (`gpu::driver::Stepper` runs it too): integer and float variables, then diverging
    /// type variables fall back to `()`, or to `!` in a body of edition 2024 (rustc's `diverging_fallback_behavior`).
    pub(crate) fn fallback(&mut self) {
        let _p = prof::span(sp::FALLBACK);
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
        prof::chunk();
        {
            let _p = prof::span(sp::OPAQUE);
            self.define_opaque_returns();
        }
        {
            let _p = prof::span(sp::GEN);
            self.gen_all();
        }
        if crate::gpu::census::enabled() {
            self.census_begin();
        }
        let r0 = self.rounds();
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
        self.census_end();
        for p in &self.pend {
            if p.alive {
                self.stats.stuck[p.kind as usize] += 1;
            }
        }
        self.collect_errs();
        if crate::dbg::on(crate::dbg::STUCK) {
            for i in 0..self.pend.len() {
                let p = self.pend[i];
                if !p.alive
                    || self.bi[p.body as usize].unsupported.is_some()
                    || !matches!(p.kind, crate::cx::pk::PROJ | crate::cx::pk::OBLIG)
                {
                    continue;
                }
                let t = if p.kind == crate::cx::pk::PROJ {
                    self.resolve(p.a)
                } else {
                    let l = self.list(p.b);
                    let r: Vec<u32> = l.iter().map(|&x| self.resolve(x)).collect();
                    let li = self.s.tcx.intern_list(&r);
                    self.mk(tk::TUPLE, li, 0)
                };
                let pr = concorde_ty::print::Printer::new(self.s.tcx.view(), self.f);
                let owner = self.f.paths[self.bi[p.body as usize].def as usize].clone();
                eprintln!(
                    "STUCK {} {} {} :: {owner}",
                    crate::cx::pk::NAMES[p.kind as usize],
                    if p.kind == crate::cx::pk::OBLIG { self.f.paths[p.a as usize].clone() } else { String::new() },
                    pr.ty(t)
                );
            }
        }
        {
            let _p = prof::span(sp::CAPTURES);
            self.analyze_captures();
        }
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
