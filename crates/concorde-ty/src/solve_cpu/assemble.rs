//! Candidate assembly for a trait goal: impls (index lookup plus header unification), where-clauses, builtin impls and
//! object candidates, then rustc's static winnowing.

use super::consts::dyf;
use super::goal::*;
use super::solver::Solver;
use super::tcx::dyn_parts;
use super::unify::{UState, clause_matches, header_cycle, unify_args};
use crate::consts::{UNSET, pk, tf, tk};
use crate::index::iflag;
use std::collections::HashSet;

pub(crate) struct Assembled {
    pub cands: Vec<Cand>,
    /// A negative impl matched: the goal does not hold.
    pub neg: bool,
    /// A reservation impl matched: ambiguous.
    pub reserved: bool,
}

/// Simplified self type, as in the index (`shaders/index.metal`).
pub fn simp_of(tcx: &super::tcx::Tcx, ty: u32) -> u32 {
    simp_raw(&tcx.ents, &tcx.pool, ty)
}

/// `simp_of` over an interner's entries and list pool.
pub fn simp_raw(ents: &[[u32; 4]], pool: &[u32], ty: u32) -> u32 {
    if ty == 0 || ty == UNSET || ty & crate::consts::CONST_TAG != 0 || ty as usize >= ents.len() {
        return u32::MAX;
    }
    let list = |id: u32| -> &[u32] {
        let len = pool[id as usize - 1] as usize;
        &pool[id as usize..id as usize + len]
    };
    let e = ents[ty as usize];
    match e[0] {
        tk::BOOL => 1 << 24,
        tk::CHAR => 2 << 24,
        tk::STR => 3 << 24,
        tk::NEVER => 4 << 24,
        tk::INT => (5 << 24) | e[1],
        tk::UINT => (6 << 24) | e[1],
        tk::FLOAT => (7 << 24) | e[1],
        tk::TUPLE => (8 << 24) | list(e[1]).len() as u32,
        tk::ARRAY => 9 << 24,
        tk::SLICE => 10 << 24,
        tk::PTR_CONST => 11 << 24,
        tk::PTR_MUT => (11 << 24) | 1,
        tk::REF => 12 << 24,
        tk::REF_MUT => (12 << 24) | 1,
        tk::FN_PTR => (13 << 24) | (list(e[1]).len() as u32 - 2),
        tk::ADT => (14 << 24) | (e[1] & 0xFF_FFFF),
        tk::FOREIGN => (15 << 24) | (e[1] & 0xFF_FFFF),
        tk::DYN => (16 << 24) | (list(e[1])[0] & 0xFF_FFFF),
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
        let mut seen: HashSet<(u32, Vec<u32>)> = HashSet::new();
        seen.insert(out[0].clone());
        let mut i = 0;
        while i < out.len() && out.len() < 256 {
            let (t, a) = out[i].clone();
            i += 1;
            for pr in self.w.preds_of(t).to_vec() {
                if pr.kind != pk::TRAIT || pr.neg || pr.tags & pk::TAG_SUPER == 0 {
                    continue;
                }
                let elems = self.tcx.list(pr.a).to_vec();
                let sub = self.tcx.subst_all(&elems, &a);
                if seen.insert((pr.b, sub.clone())) {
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

    /// Whether a declared bound of the associated type that `goal[0]` projects (elaborated with its supertraits) is
    /// `goal[0]: tr<goal[1..]>`. At most 64 bounds of one item are read.
    fn alias_bound_holds(&mut self, tr: u32, goal: &[u32]) -> bool {
        self.alias_bound_args(tr, goal).is_some()
    }

    /// The arguments of the declared bound of the associated type `goal[0]` projects that matches `goal[0]: tr<..>`
    /// (`alias_bound_holds`).
    pub(crate) fn alias_bound_args(&mut self, tr: u32, goal: &[u32]) -> Option<Vec<u32>> {
        let g0 = goal[0];
        if g0 == 0 || g0 == UNSET || g0 & crate::consts::CONST_TAG != 0 || self.tcx.kind(g0) != tk::ALIAS_PROJ {
            return None;
        }
        let e = self.tcx.ent(g0);
        let (item, pargs) = (e[1], self.tcx.list(e[2]).to_vec());
        for pr in self.w.preds_of(item).iter().take(64).copied().collect::<Vec<_>>() {
            if pr.tags & pk::TAG_BOUND == 0 || pr.neg || pr.a == 0 || pr.kind != pk::TRAIT {
                continue;
            }
            let elems = self.tcx.list(pr.a).to_vec();
            let sub = self.tcx.subst_all(&elems, &pargs);
            for (t, a2) in self.elaborate(pr.b, &sub) {
                if t == tr && clause_matches(&self.tcx, &a2, goal, &mut UState::new(0)) {
                    return Some(a2);
                }
            }
        }
        None
    }

    /// Whether the clause `args[0]: tr<args[1..]>` (`args` a list id) is one of the declared bounds of the associated
    /// type `args[0]` projects, elaborated, exactly as `env.rs` adds them (not a where-clause). At most 64 bounds read.
    fn is_alias_bound(&mut self, tr: u32, args: u32) -> bool {
        let g0 = self.tcx.list(args).first().copied().unwrap_or(0);
        if g0 == 0 || g0 == UNSET || g0 & crate::consts::CONST_TAG != 0 || self.tcx.kind(g0) != tk::ALIAS_PROJ {
            return false;
        }
        let e = self.tcx.ent(g0);
        let (item, pargs) = (e[1], self.tcx.list(e[2]).to_vec());
        for pr in self.w.preds_of(item).iter().take(64).copied().collect::<Vec<_>>() {
            if pr.tags & pk::TAG_BOUND == 0 || pr.neg || pr.a == 0 || pr.kind != pk::TRAIT {
                continue;
            }
            let elems = self.tcx.list(pr.a).to_vec();
            let sub = self.tcx.subst_all(&elems, &pargs);
            for (t, a2) in self.elaborate(pr.b, &sub) {
                if t == tr && self.tcx.list(args) == a2.as_slice() {
                    return true;
                }
            }
        }
        false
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
        for pr in self.w.preds_of(aitem).iter().take(64).copied().collect::<Vec<_>>() {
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
                pk::PROJ => {
                    let pe = self.tcx.ent(pr.a);
                    if pe[0] == tk::ALIAS_PROJ {
                        let al = self.tcx.list(pe[2]).to_vec();
                        let sub = self.tcx.subst_all(&al, &pargs);
                        let l = self.tcx.intern_list(&sub);
                        let term = self.tcx.subst(pr.b, &pargs);
                        clauses.push(Clause::Proj { item: pe[1], args: l, term });
                    }
                }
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
        let n_env = super::solver::env_clauses(self.table.envs, &self.envs, env).len() as u32;
        self.tick(super::probe::unit::ENV, n_env);
        let mut n_checks = 0u32;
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
                n_checks += 1;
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
        if !a.cands.iter().any(|c| c.kind == CandKind::Env) && self.alias_bound_holds(tr, goal) {
            a.cands.push(Cand { kind: CandKind::Builtin, id: 0 });
        }
        // builtin
        let lkind = self.w.lk(tr);
        if lkind != 0 {
            n_checks += 1;
            if let Some(nested) = self.builtin_cand(lkind, goal).map(|o| !o.is_empty()) {
                a.cands.push(Cand { kind: CandKind::Builtin, id: nested as u32 });
                self.mark(super::probe::rf::BUILTIN);
            }
        }
        // object
        if self.tcx.kind(goal[0]) == tk::DYN {
            for (t, args) in self.object_traits(goal[0]) {
                n_checks += 1;
                if t == tr && unify_args(&self.tcx, &args, goal, &mut UState::new(0), true) {
                    a.cands.push(Cand { kind: CandKind::Object, id: 0 });
                    self.mark(super::probe::rf::OBJECT);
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
            let im = self.w.impls[rec as usize];
            if im.flags & iflag::ERROR != 0 {
                continue;
            }
            n_checks += 1;
            if self.match_impl(rec, goal).is_some() {
                if im.reservation {
                    a.reserved = true;
                } else if im.flags & iflag::NEG != 0 {
                    a.neg = true;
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
        self.tick(super::probe::unit::CAND, n_checks);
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
