//! Candidate assembly for a trait goal: impls (index lookup plus header unification), where-clauses, builtin impls and
//! object candidates, then rustc's static winnowing.

use super::consts::dyf;
use super::goal::*;
use super::solver::Solver;
use super::tcx::{Tcx, dyn_parts};
use super::unify::{UState, clause_matches, header_cycle, unify_args};
use crate::consts::{UNSET, pk, tf, tk};
use crate::index::iflag;

pub(crate) struct Assembled {
    pub cands: Vec<Cand>,
    /// A negative impl matched: the goal does not hold.
    pub neg: bool,
    /// A reservation impl matched: ambiguous.
    pub reserved: bool,
}

/// Simplified self type, as in the index (`shaders/index.metal`).
pub fn simp_of(tcx: &super::tcx::Tcx, ty: u32) -> u32 {
    if ty == 0 || ty == UNSET || ty & crate::consts::CONST_TAG != 0 || ty as usize >= tcx.n_ents() {
        return u32::MAX;
    }
    let e = tcx.ent(ty);
    match e[0] {
        tk::BOOL => 1 << 24,
        tk::CHAR => 2 << 24,
        tk::STR => 3 << 24,
        tk::NEVER => 4 << 24,
        tk::INT => (5 << 24) | e[1],
        tk::UINT => (6 << 24) | e[1],
        tk::FLOAT => (7 << 24) | e[1],
        tk::TUPLE => (8 << 24) | tcx.list(e[1]).len() as u32,
        tk::ARRAY => 9 << 24,
        tk::SLICE => 10 << 24,
        tk::PTR_CONST => 11 << 24,
        tk::PTR_MUT => (11 << 24) | 1,
        tk::REF => 12 << 24,
        tk::REF_MUT => (12 << 24) | 1,
        tk::FN_PTR => (13 << 24) | (tcx.list(e[1]).len() as u32 - 2),
        tk::ADT => (14 << 24) | (e[1] & 0xFF_FFFF),
        tk::FOREIGN => (15 << 24) | (e[1] & 0xFF_FFFF),
        tk::DYN => (16 << 24) | (tcx.list(e[1])[0] & 0xFF_FFFF),
        tk::FN_DEF => (17 << 24) | (e[1] & 0xFF_FFFF),
        tk::CLOSURE => (18 << 24) | (e[1] & 0xFF_FFFF),
        _ => u32::MAX,
    }
}

impl Solver<'_> {
    /// `(trait def, args)` of the principal of a `dyn` type and of its elaborated supertraits (principal first).
    pub(crate) fn object_traits(&mut self, dyn_ty: u32) -> Vec<(u32, Vec<u32>)> {
        let l = self.tcx.list(self.tcx.ent(dyn_ty)[1]).to_vec();
        let p = dyn_parts(&l);
        // `dyn Send` (auto traits only) has no principal.
        if p.principal == u32::MAX {
            return vec![];
        }
        let mut args = vec![dyn_ty];
        args.extend_from_slice(&l[p.args]);
        self.elaborate(p.principal, &args)
    }

    /// The trait ref `args[0]: tr<..>` and all its supertraits (a worklist, no recursion).
    pub fn elaborate(&mut self, tr: u32, args: &[u32]) -> Vec<(u32, Vec<u32>)> {
        let mut out: Vec<(u32, Vec<u32>)> = vec![(tr, args.to_vec())];
        // (Hierarchies are short: a trait ref already listed is found by a scan, no set is built.)
        let (mut a, mut elems) = (Vec::new(), Vec::new());
        let mut i = 0;
        while i < out.len() && out.len() < 256 {
            let t = out[i].0;
            a.clear();
            a.extend_from_slice(&out[i].1);
            i += 1;
            for &pr in self.preds(t) {
                if pr.kind != pk::TRAIT || pr.neg || pr.tags & pk::TAG_SUPER == 0 {
                    continue;
                }
                elems.clear();
                elems.extend_from_slice(self.tcx.list(pr.a));
                let sub = self.tcx.subst_all(&elems, &a);
                if !out.iter().any(|(t2, a2)| *t2 == pr.b && *a2 == sub) {
                    out.push((pr.b, sub));
                }
            }
        }
        out
    }

    pub(crate) fn match_impl(&self, rec: u32, goal: &[u32]) -> Option<UState> {
        let im = self.w.impls[rec as usize];
        let mut st = UState::new(self.w.gen_total[im.def as usize] as usize);
        (unify_args(&self.tcx, self.tcx.list(im.tref), goal, &mut st, false) && !header_cycle(&self.tcx, &st))
            .then_some(st)
    }

    /// The arguments of the declared bound of the associated type `goal[0]` projects that matches `goal[0]: tr<..>`.
    pub(crate) fn alias_bound_args(&mut self, tr: u32, goal: &[u32]) -> Option<Vec<u32>> {
        self.find_alias_bound(tr, goal[0], |tcx, a2| clause_matches(tcx, a2, goal, &mut UState::new(0)))
    }

    /// Whether the clause `args[0]: tr<args[1..]>` (`args` a list id) is one of the declared bounds of the associated
    /// type `args[0]` projects, elaborated, exactly as `env.rs` adds them (not a where-clause).
    fn is_alias_bound(&mut self, tr: u32, args: u32) -> bool {
        let want = self.tcx.list(args).to_vec();
        self.find_alias_bound(tr, want.first().copied().unwrap_or(0), |_, a2| a2 == want.as_slice()).is_some()
    }

    /// The first declared bound of the associated type that `g0` projects, elaborated with its supertraits, whose trait
    /// is `tr` and whose arguments `hit` accepts. At most 64 bounds of one item are read.
    fn find_alias_bound(&mut self, tr: u32, g0: u32, hit: impl Fn(&Tcx, &[u32]) -> bool) -> Option<Vec<u32>> {
        if g0 == 0 || g0 == UNSET || g0 & crate::consts::CONST_TAG != 0 || self.tcx.kind(g0) != tk::ALIAS_PROJ {
            return None;
        }
        let e = self.tcx.ent(g0);
        let (item, pargs) = (e[1], self.tcx.list(e[2]).to_vec());
        for &pr in self.preds(item).iter().take(64) {
            if pr.tags & pk::TAG_BOUND == 0 || pr.neg || pr.a == 0 || pr.kind != pk::TRAIT {
                continue;
            }
            let elems = self.tcx.list(pr.a).to_vec();
            let sub = self.tcx.subst_all(&elems, &pargs);
            for (t, a2) in self.elaborate(pr.b, &sub) {
                if t == tr && hit(&self.tcx, &a2) {
                    return Some(a2);
                }
            }
        }
        None
    }

    /// The term of `<args[0] as Tr>::item` from the bounds of the associated type `args[0]` projects: a binding in
    /// one (`type D: DInt<H = Self>`), or a supertrait's (`Int: BitAnd<Output = Self>`). `None`: rigid.
    pub(crate) fn alias_bound_proj(&mut self, item: u32, args: &[u32]) -> Option<u32> {
        let g0 = args[0];
        if g0 == 0 || g0 == UNSET || g0 & crate::consts::CONST_TAG != 0 || self.tcx.kind(g0) != tk::ALIAS_PROJ {
            return None;
        }
        let e = self.tcx.ent(g0);
        let (aitem, pargs) = (e[1], self.tcx.list(e[2]).to_vec());
        let mut clauses = vec![];
        for &pr in self.preds(aitem).iter().take(64) {
            if pr.tags & pk::TAG_BOUND == 0 || pr.neg || pr.a == 0 {
                continue;
            }
            match pr.kind {
                pk::TRAIT => {
                    let elems = self.tcx.list(pr.a).to_vec();
                    let sub = self.tcx.subst_all(&elems, &pargs);
                    for (t, a2) in self.elaborate(pr.b, &sub) {
                        clauses.extend(self.super_projs(t, &a2));
                    }
                }
                pk::PROJ => clauses.extend(self.proj_clause(pr, &pargs)),
                _ => {}
            }
        }
        clauses.into_iter().find_map(|c| match c {
            Clause::Proj { item: it, args: a, term }
                if it == item && clause_matches(&self.tcx, self.tcx.list(a), args, &mut UState::new(0)) =>
            {
                Some(term)
            }
            _ => None,
        })
    }

    pub(crate) fn assemble(&mut self, tr: u32, goal: &[u32], env: u32) -> Assembled {
        let mut a = Assembled { cands: Vec::new(), neg: false, reserved: false };
        // where-clauses
        for (i, c) in super::solver::env_clauses(self.table.envs, &self.envs, env).iter().enumerate() {
            // Clauses of other traits are skipped before their types are read (envs reach hundreds of clauses).
            if let Clause::Trait { trait_def, args } = *c
                && trait_def == tr
            {
                // A clause about a projection says nothing about a concrete type (it would have been normalized).
                let (c0, g0) = (self.tcx.list(args)[0], self.tcx.kind(goal[0]));
                if self.tcx.kind(c0) == tk::ALIAS_PROJ && !matches!(g0, tk::ALIAS_PROJ | tk::INFER | tk::ERROR) {
                    continue;
                }
                // Nor does a clause about another type head say anything about a rigid projection (rooted at a type
                // parameter, through references too): the where-clause `&'a I: IntoIterator` does not fit the goal
                // `<&'a I as IntoIterator>::IntoIter: IntoIterator` (rustc takes the blanket impl through the item bound
                // `IntoIter: Iterator`); with two such clauses the goal was ambiguous (docs/TYPES.md rule 664).
                if g0 == tk::ALIAS_PROJ
                    && !matches!(
                        self.tcx.kind(c0),
                        tk::ALIAS_PROJ | tk::ALIAS_OPAQUE | tk::INFER | tk::ERROR | tk::PARAM
                    )
                    && self.tcx.flags(goal[0]) & crate::consts::tf::HAS_INFER == 0
                    && self.rooted_at_param_ref(goal[0])
                {
                    continue;
                }
                if clause_matches(&self.tcx, self.tcx.list(args), goal, &mut UState::new(0)) {
                    a.cands.push(Cand { kind: CandKind::Env, id: i as u32 });
                }
            }
        }
        // Several where-clauses match: rustc's choice between them, approximated.
        // - A clause that matches only by taking an unnormalized projection for the goal's type (`clause_matches`
        //   assumes such pairs equal) loses to one that matches exactly: `<<R as Try>::Residual as Residual<Option<I>>>
        //   ::TryType: Try` is the item bound of that very alias, not of `<.. as Residual<<R as Try>::Output>>::TryType`.
        // - The env holds the item bounds of the projections it mentions next to the where-clauses (`env.rs`); rustc
        //   keeps them apart (alias-bound candidates) and takes a where-clause over them. In `try_collect`, the goal
        //   `<I::Item as Try>::Residual: Residual<?U>` matches the where-clause `..: Residual<B>` and the item bound
        //   `..: Residual<<I::Item as Try>::Output>` (`type Residual: Residual<Self::Output>`): rustc picks the first.
        if a.cands.len() >= 2 {
            let args: Vec<u32> = {
                let cl = super::solver::env_clauses(self.table.envs, &self.envs, env);
                a.cands
                    .iter()
                    .map(|c| match cl[c.id as usize] {
                        Clause::Trait { args, .. } => args,
                        _ => 0,
                    })
                    .collect()
            };
            let exact: Vec<bool> = args
                .iter()
                .map(|&l| {
                    let mut st = UState::new(0);
                    l != 0 && clause_matches(&self.tcx, self.tcx.list(l), goal, &mut st) && st.deferred.is_empty()
                })
                .collect();
            let keep_exact = exact.contains(&true) && exact.contains(&false);
            let from_bound: Vec<bool> = args
                .iter()
                .zip(&exact)
                .map(|(&l, &e)| l != 0 && (e || !keep_exact) && self.is_alias_bound(tr, l))
                .collect();
            let keep_where = (0..args.len()).any(|k| (exact[k] || !keep_exact) && from_bound[k])
                && (0..args.len()).any(|k| (exact[k] || !keep_exact) && !from_bound[k]);
            if keep_exact || keep_where {
                let mut k = 0;
                a.cands.retain(|_| {
                    k += 1;
                    (exact[k - 1] || !keep_exact) && !(keep_where && from_bound[k - 1])
                });
            }
        }
        // Alias bounds: a goal on a projection `<X as Tr>::A` holds by the bounds `A` is declared with (`type
        // Discriminant: Hash + ..` makes `<T as DiscriminantKind>::Discriminant: Hash`), as rustc's alias-bound
        // candidates; taken when no where-clause applies, as a candidate without nested obligations.
        if !a.cands.iter().any(|c| c.kind == CandKind::Env) && self.alias_bound_args(tr, goal).is_some() {
            a.cands.push(Cand { kind: CandKind::Builtin, id: 0 });
        }
        // builtin
        let lkind = self.w.lk(tr);
        if lkind != 0
            && let Some(nested) = self.builtin_cand(lkind, goal).map(|o| !o.is_empty())
        {
            a.cands.push(Cand { kind: CandKind::Builtin, id: nested as u32 });
        }
        // object
        if self.tcx.kind(goal[0]) == tk::DYN {
            for (t, args) in self.object_traits(goal[0]) {
                if t == tr && unify_args(&self.tcx, &args, goal, &mut UState::new(0), true) {
                    a.cands.push(Cand { kind: CandKind::Object, id: 0 });
                    break;
                }
            }
        }
        // impls: exact simplified type, then blanket
        let simp = simp_of(&self.tcx, goal[0]);
        let (exact, blanket) = self.w.impls_for(tr, simp);
        let mut js: Vec<usize> = exact.chain(blanket).collect();
        // An integer / float variable (`{integer}`) can still be any integer / float type: the impls of each.
        let ge = self.tcx.ent(goal[0]);
        if ge[0] == tk::INFER && matches!(ge[2], 1 | 2) {
            let kinds: Vec<u32> = if ge[2] == 1 {
                (0..6).flat_map(|k| [(5 << 24) | k, (6 << 24) | k]).collect()
            } else {
                (0..4).map(|k| (7 << 24) | k).collect()
            };
            for sp in kinds {
                js.extend(self.w.impls_for(tr, sp).0);
            }
        }
        for j in js {
            let rec = self.w.tent[j][2];
            if let Some(k) = self.cur_krate
                && !self.w.impl_visible(k, rec)
            {
                continue;
            }
            let im = self.w.impls[rec as usize];
            if im.flags & iflag::ERROR != 0 {
                continue;
            }
            if let Some(st) = self.match_impl(rec, goal) {
                if im.reservation {
                    if st.deferred.is_empty() {
                        a.reserved = true;
                    }
                } else if im.flags & iflag::NEG != 0 {
                    // A negative impl (`impl !Iterator for &mut Box<[I], A>`) only rejects a goal whose header it
                    // actually matches without deferring a rigid/open `ALIAS_PROJ` equality or constraining a goal
                    // inference variable (`&mut <I as IntoIterator>::IntoIter: Iterator` must not be killed by
                    // `!Iterator for &mut Box<[I], A>`).
                    if st.deferred.is_empty() && st.ivar.iter().all(|&v| v == UNSET) {
                        a.neg = true;
                    }
                } else {
                    a.cands.push(Cand { kind: CandKind::Impl, id: rec });
                }
            }
        }
        // A where-clause that names no parameter (a global bound: zerocopy-derive's `where u16: KnownLayout` on the
        // derived impl) loses to an impl, as rustc drops global where-bounds when an impl applies: the impl's items
        // normalize (`<u16 as KnownLayout>::PointerMetadata` is the impl's `()`; the bound has no projection clause
        // for it, so the projection failed). Not a clause about an alias: an opaque type's bounds are in its env as
        // clauses, rustc's alias-bound candidates, which beat blanket impls (`(opt(..), eof).void()`, m4 f90).
        // docs/TYPES.md rule 666.
        if a.cands.iter().any(|c| c.kind == CandKind::Impl) && a.cands.iter().any(|c| c.kind == CandKind::Env) {
            let cl = super::solver::env_clauses(self.table.envs, &self.envs, env);
            // (A global bound with an associated-type binding, `where B: A<X = i32>` under `trivial_bounds`, is kept:
            // rustc normalizes `<B as A>::X` by it, to `i32`, not by the impl.)
            let bound = |args: u32| {
                cl.iter()
                    .any(|c| matches!(*c, Clause::Proj { item, args: a, .. } if a == args && self.w.parent(item) == tr))
            };
            let global: Vec<bool> = a
                .cands
                .iter()
                .map(|c| {
                    c.kind == CandKind::Env
                        && match cl.get(c.id as usize) {
                            Some(&Clause::Trait { args, .. }) if !bound(args) => self.tcx.list(args).iter().all(|&x| {
                                x != 0
                                    && x & crate::consts::CONST_TAG == 0
                                    && self.tcx.flags(x)
                                        & (tf::HAS_PARAM
                                            | tf::HAS_INFER
                                            | tf::HAS_PROJ
                                            | tf::HAS_OPAQUE
                                            | tf::HAS_FREE_ALIAS
                                            | tf::HAS_ERROR)
                                        == 0
                            }),
                            _ => false,
                        }
                })
                .collect();
            let mut k = 0;
            a.cands.retain(|_| {
                k += 1;
                !global[k - 1]
            });
        }
        self.winnow_static(&mut a.cands);
        a
    }

    /// rustc's drop rules that need no evaluation: where-clauses beat everything, objects beat impls, builtins
    /// without nested obligations beat impls and objects (`dyn Iterator<Item = char>: MetaSized` holds by the builtin
    /// impl, not ambiguously by the object's elaborated `MetaSized` supertrait too), impls beat builtins with nested
    /// obligations.
    fn winnow_static(&self, c: &mut Vec<Cand>) {
        if c.len() < 2 {
            return;
        }
        let has = |k: CandKind| c.iter().any(|x| x.kind == k);
        let (env, obj) = (has(CandKind::Env), has(CandKind::Object));
        let triv = c.iter().any(|x| x.kind == CandKind::Builtin && x.id == 0);
        let imp = has(CandKind::Impl);
        c.retain(|x| match x.kind {
            CandKind::Env => true,
            _ if env => false,
            CandKind::Impl => !(obj || triv),
            CandKind::Builtin => !(x.id != 0 && (imp || triv)) && !(x.id == 0 && false),
            CandKind::Object => !triv,
            _ => true,
        });
        c.dedup();
    }

    pub(crate) fn is_auto(&self, tr: u32) -> bool {
        self.w.flags(tr) & dyf::AUTO != 0
    }

    /// Whether any nested type of `t` is an error or an unsupported construct.
    pub(crate) fn is_poisoned(&self, t: u32) -> bool {
        self.tcx.flags(t) & (tf::HAS_ERROR | tf::HAS_UNSUPPORTED) != 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::consts::{NONE, ty};
    use crate::interner::TyView;
    use crate::solve_cpu::world::{DefInfo, ImplRec, World};
    use concorde_resolve::consts::dk;

    /// Whole-program impl-leakage regression (`miniz_oxide` vs `serde_json`): crate 0 (`core`) defines
    /// `impl PartialEq<u32> for u32`, crate 1 (`miniz_oxide`) depends only on crate 0, and crate 2 (`serde_json`)
    /// depends on crate 0 and defines `impl PartialEq<Value> for u32`. Solving `u32: PartialEq<?0>` with
    /// `cur_krate = Some(1)` must filter out crate 2's impl and bind `?0 = u32` (`Status::Ok`), while
    /// `Some(2)` and `None` see both impls (`Status::Ambig`).
    #[test]
    fn downstream_impl_is_filtered_by_crate_visibility() {
        let mut ents = [[0u32; 4]; ty::N_PRESEEDED as usize];
        ents[(ty::UINT0 + 2) as usize] = [tk::UINT, 2, 0, 0];
        let mut tcx = Tcx::from_view(TyView { ents: &ents, pool: &[0], n_types: ents.len() }, 1);
        let u32_ty = ty::UINT0 + 2;

        // Defs: 0 mod, 1 trait PartialEq<Rhs>, 2 struct Value, 3 impl PartialEq<u32> for u32 (crate 0),
        //       4 impl PartialEq<Value> for u32 (crate 2).
        let value_ty = tcx.adt(2, &[]);
        let tref_u32 = tcx.intern_list(&[u32_ty, u32_ty]);
        let tref_val = tcx.intern_list(&[u32_ty, value_ty]);
        let simp_u32 = simp_of(&tcx, u32_ty);

        let def = |kind| DefInfo { kind, parent: 0, ..Default::default() };
        let w = World {
            defs: vec![
                DefInfo { kind: dk::MOD, parent: NONE, ..Default::default() },
                def(dk::TRAIT),
                def(dk::STRUCT),
                def(dk::IMPL),
                def(dk::IMPL),
            ],
            gen_total: vec![0, 2, 0, 0, 0],
            gen_own: vec![0, 2, 0, 0, 0],
            pred_first: vec![0; 5],
            pred_count: vec![0; 5],
            impls: vec![
                ImplRec {
                    def: 3,
                    trait_def: 1,
                    self_ty: u32_ty,
                    flags: 0,
                    simp: simp_u32,
                    tref: tref_u32,
                    node: 0,
                    reservation: false,
                },
                ImplRec {
                    def: 4,
                    trait_def: 1,
                    self_ty: u32_ty,
                    flags: 0,
                    simp: simp_u32,
                    tref: tref_val,
                    node: 0,
                    reservation: false,
                },
            ],
            impl_krate: vec![0, 2],
            // crate 0 -> {0}, crate 1 -> {0, 1}, crate 2 -> {0, 2}
            crate_deps: vec![vec![0b001], vec![0b011], vec![0b101]],
            impl_trait: vec![NONE, NONE, NONE, 1, 1],
            tent: vec![[1, simp_u32, 0], [1, simp_u32, 1]],
            tseg: vec![[NONE; 3], [0, NONE, 2], [NONE; 3], [NONE; 3], [NONE; 3]],
            spec_parent: vec![NONE; 2],
            ..Default::default()
        };

        let mut s = Solver::new(&w, tcx);
        let rv = s.tcx.infer(9, 0);

        // Default (`None`): both impls visible -> Ambig.
        assert_eq!(s.eval(1, &[u32_ty, rv], 0).ans.status, Status::Ambig);

        // Upstream crate 1 (`miniz_oxide`): crate 2's impl is invisible -> Ok, ?9 = u32.
        s.set_krate(Some(1));
        let sol = s.eval(1, &[u32_ty, rv], 0);
        assert_eq!(sol.ans.status, Status::Ok);
        assert_eq!(s.bindings(&sol), vec![(9, u32_ty)]);

        // Downstream crate 2 (`serde_json`): cache cleared on crate switch, both impls visible -> Ambig.
        s.set_krate(Some(2));
        assert_eq!(s.eval(1, &[u32_ty, rv], 0).ans.status, Status::Ambig);

        // Back to crate 1: Ok again.
        s.set_krate(Some(1));
        let sol2 = s.eval(1, &[u32_ty, rv], 0);
        assert_eq!(sol2.ans.status, Status::Ok);
        assert_eq!(s.bindings(&sol2), vec![(9, u32_ty)]);
    }

    /// `alloc/src/boxed/iter.rs` + `bitvec::vec::iter::extend` regression:
    /// `impl<T> !Iterator for &mut Box<[T]>` must NOT reject `&mut <I as IntoIterator>::IntoIter: Iterator` (where
    /// `match_impl` only defers `Box<[T]> == <I as IntoIterator>::IntoIter`) or `&mut ?0: Iterator` (where `match_impl`
    /// constrains `?0 = Box<[T]>`), while still rejecting concrete `&mut Box<[u8]>: Iterator`.
    #[test]
    fn negative_impl_does_not_reject_rigid_proj_or_open_infer_var() {
        use crate::solve_cpu::world::Pred;
        let mut ents = [[0u32; 4]; ty::N_PRESEEDED as usize];
        ents[ty::UINT0 as usize] = [tk::UINT, 0, 0, 0];
        let mut tcx = Tcx::from_view(TyView { ents: &ents, pool: &[0], n_types: ents.len() }, 1);
        let u8_ty = ty::UINT0;

        // Defs:
        // 0 mod, 1 trait Iterator, 2 trait IntoIterator, 3 assoc_ty IntoIterator::IntoIter,
        // 4 struct Box<T>,
        // 5 impl<Y: Iterator> Iterator for &mut Y,
        // 6 impl<T> !Iterator for &mut Box<[T]>,
        // 7 impl<X: Iterator> IntoIterator for X, 8 assoc_ty (impl 7)::IntoIter = X,
        // 9 fn test_zip<I: IntoIterator>.
        let p0 = tcx.mk(tk::PARAM, 0, 1);
        let ref_mut_p0 = tcx.mk(tk::REF_MUT, p0, 0);
        let slice_p0 = tcx.mk(tk::SLICE, p0, 0);
        let box_slice_p0 = tcx.adt(4, &[slice_p0]);
        let ref_mut_box_slice_p0 = tcx.mk(tk::REF_MUT, box_slice_p0, 0);

        let slice_u8 = tcx.mk(tk::SLICE, u8_ty, 0);
        let box_slice_u8 = tcx.adt(4, &[slice_u8]);
        let ref_mut_box_slice_u8 = tcx.mk(tk::REF_MUT, box_slice_u8, 0);

        let i_into_iter = tcx.alias(3, &[p0]);
        let ref_mut_i_into_iter = tcx.mk(tk::REF_MUT, i_into_iter, 0);

        let tref_iter_refmut = tcx.intern_list(&[ref_mut_p0]);
        let tref_neg_iter_box = tcx.intern_list(&[ref_mut_box_slice_p0]);
        let tref_into_blanket = tcx.intern_list(&[p0]);
        let pred_p0 = tcx.intern_list(&[p0]);
        let pred_into_iter_proj = tcx.intern_list(&[i_into_iter]);

        let simp_refmut = simp_of(&tcx, ref_mut_p0);
        let def = |kind, parent, name| DefInfo { kind, parent, name, ..Default::default() };
        let mut assoc = super::super::tcx::FxMap::default();
        assoc.insert((7, super::super::world::NS_TYPE | 42), 8);
        let mut trait_tys = super::super::tcx::FxMap::default();
        trait_tys.insert(2, vec![3]);
        let w = World {
            defs: vec![
                def(dk::MOD, NONE, 0),
                def(dk::TRAIT, 0, 1),
                def(dk::TRAIT, 0, 2),
                def(dk::ASSOC_TY, 2, 42),
                def(dk::STRUCT, 0, 4),
                def(dk::IMPL, 0, 0),
                def(dk::IMPL, 0, 0),
                def(dk::IMPL, 0, 0),
                def(dk::ASSOC_TY, 7, 42),
                def(dk::FN, 0, 9),
            ],
            gen_total: vec![0, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            gen_own: vec![0, 1, 1, 0, 1, 1, 1, 1, 0, 1],
            ty_of: vec![0, 0, 0, 0, 0, ref_mut_p0, ref_mut_box_slice_p0, p0, p0, 0],
            pred_first: vec![0, 0, 0, 0, 1, 1, 2, 2, 3, 3],
            pred_count: vec![0, 0, 0, 1, 0, 1, 0, 1, 0, 1],
            preds: vec![
                // def 3 (IntoIterator::IntoIter): item bound `<Self as IntoIterator>::IntoIter: Iterator`
                Pred { kind: pk::TRAIT, tags: pk::TAG_BOUND, neg: false, a: pred_into_iter_proj, b: 1 },
                // def 5 (impl Iterator for &mut Y): Y: Iterator
                Pred { kind: pk::TRAIT, tags: pk::TAG_PRED, neg: false, a: pred_p0, b: 1 },
                // def 7 (impl IntoIterator for X): X: Iterator
                Pred { kind: pk::TRAIT, tags: pk::TAG_PRED, neg: false, a: pred_p0, b: 1 },
                // def 9 (fn test_zip<I: IntoIterator>): I: IntoIterator
                Pred { kind: pk::TRAIT, tags: pk::TAG_PRED, neg: false, a: pred_p0, b: 2 },
            ],
            impls: vec![
                ImplRec {
                    def: 5,
                    trait_def: 1,
                    self_ty: ref_mut_p0,
                    flags: 0,
                    simp: simp_refmut,
                    tref: tref_iter_refmut,
                    node: 0,
                    reservation: false,
                },
                ImplRec {
                    def: 6,
                    trait_def: 1,
                    self_ty: ref_mut_box_slice_p0,
                    flags: iflag::NEG,
                    simp: simp_refmut,
                    tref: tref_neg_iter_box,
                    node: 0,
                    reservation: false,
                },
                ImplRec {
                    def: 7,
                    trait_def: 2,
                    self_ty: p0,
                    flags: 0,
                    simp: u32::MAX,
                    tref: tref_into_blanket,
                    node: 0,
                    reservation: false,
                },
            ],
            impl_trait: vec![NONE, NONE, NONE, NONE, NONE, 1, 1, 2, NONE, NONE],
            tent: vec![[1, simp_refmut, 0], [1, simp_refmut, 1], [2, u32::MAX, 2]],
            tseg: vec![[NONE; 3], [0, NONE, 2], [2, 2, 3], [NONE; 3], [NONE; 3]],
            spec_parent: vec![NONE; 3],
            assoc,
            trait_tys,
            ..Default::default()
        };

        let mut s = Solver::new(&w, tcx);
        let env = s.env_of_def(9);

        // 1. `&mut <I as IntoIterator>::IntoIter: Iterator` must hold (not killed by `!Iterator for &mut Box<[T]>`).
        assert_eq!(s.eval(1, &[ref_mut_i_into_iter], env).ans.status, Status::Ok);

        // 2. `<&mut <I as IntoIterator>::IntoIter as IntoIterator>::IntoIter` normalizes to `&mut <I as IntoIterator>::IntoIter`.
        let proj = s.project(3, &[ref_mut_i_into_iter], env);
        assert_eq!(proj.ans.status, Status::Ok);
        assert_eq!(s.term(&proj), ref_mut_i_into_iter);

        // 3. Concrete `&mut Box<[u8]>: Iterator` is still rejected by the negative impl.
        assert_eq!(s.eval(1, &[ref_mut_box_slice_u8], env).ans.status, Status::No);

        // 4. Open `&mut ?0: Iterator` is Ambig (not killed with Status::No by `!Iterator for &mut Box<[T]>`).
        let open_y = s.tcx.infer(5, 0);
        let ref_mut_open = s.tcx.mk(tk::REF_MUT, open_y, 0);
        assert_eq!(s.eval(1, &[ref_mut_open], env).ans.status, Status::Ambig);
    }
}
