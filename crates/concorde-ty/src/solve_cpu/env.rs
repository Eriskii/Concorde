//! Param envs from predicate rows: the where-clauses of a def and its generics parents (`World::generics_parent`), plus
//! `Self: Trait` inside a trait, elaborated with supertraits.

use super::fold::{Fold, Folder};
use super::goal::*;
use super::solver::Solver;
use super::tcx::{FxMap, Tcx};
use super::world::Pred;
use crate::consts::{CONST_TAG, UNSET, pk, tf, tk, ty};
use concorde_resolve::consts::dk;

/// The deepest self type (in projections) whose item bounds `add_item_bounds_seen` elaborates.
const MAX_BOUND_DEPTH: u32 = 4;

/// `env_clauses` walks at most this many defs up the `generics_parent` chain.
const CHAIN: usize = 8;

impl Solver<'_> {
    /// The param env of `def`: its own and its generics parents' where-clauses and bounds, elaborated.
    pub fn env_of_def(&mut self, def: u32) -> u32 {
        if let Some(&e) = self.table.env_of.get(&def) {
            return e + 1;
        }
        if let Some(&e) = self.def_envs.get(&def) {
            return e;
        }
        // The env is a function of the defs on the chain that add clauses (`contributes`): defs with the same ones
        // (the methods of an impl without where-clauses of their own) share it, as in the table built ahead
        // (`concorde_check::gpu::env`).
        let key = self.contributors(def);
        let e = match self.contrib_envs.get(&key) {
            Some(&e) => e,
            None => {
                let e = self.build_env_of_def(def);
                self.contrib_envs.insert(key, e);
                e
            }
        };
        self.def_envs.insert(def, e);
        e
    }

    /// The defs on `def`'s chain (`env_clauses`') that add clauses to its env, innermost first.
    fn contributors(&self, def: u32) -> [u32; CHAIN] {
        let (mut k, mut n) = ([crate::consts::NONE; CHAIN], 0);
        let mut d = def;
        for _ in 0..CHAIN {
            if d == crate::consts::NONE {
                break;
            }
            if self.contributes(d) {
                k[n] = d;
                n += 1;
            }
            d = self.w.generics_parent(d);
        }
        k
    }

    /// Whether `env_clauses` adds clauses for `d` on a chain: a trait, or a def with a where-clause or bound.
    fn contributes(&self, d: u32) -> bool {
        if self.w.kind(d) == dk::TRAIT {
            return true;
        }
        if d as usize >= self.w.pred_first.len() {
            return false;
        }
        self.w.preds_of(d).iter().any(|pr| {
            pr.tags & (pk::TAG_PRED | pk::TAG_BOUND) != 0
                && !pr.neg
                && match pr.kind {
                    pk::TRAIT => pr.a != 0,
                    pk::PROJ => self.tcx.ent(pr.a)[0] == crate::consts::tk::ALIAS_PROJ,
                    _ => false,
                }
        })
    }

    fn build_env_of_def(&mut self, def: u32) -> u32 {
        let clauses = self.env_clauses(def);
        self.add_env(clauses)
    }

    /// The elaborated clauses of `def`'s param env (what `env_of_def` registers), without registering them.
    pub fn env_clauses(&mut self, def: u32) -> Vec<Clause> {
        let mut chain = Vec::new();
        let mut d = def;
        while d != crate::consts::NONE && chain.len() < CHAIN {
            chain.push(d);
            d = self.w.generics_parent(d);
        }
        let mut clauses: Vec<Clause> = Vec::new();
        // Set of `clauses`, for de-duplication in insertion order (envs reach hundreds of clauses).
        let mut seen: FxMap<Clause, ()> = FxMap::default();
        let push = |c: Clause, v: &mut Vec<Clause>, seen: &mut FxMap<Clause, ()>| {
            if seen.insert(c, ()).is_none() {
                v.push(c)
            }
        };
        for &d in chain.iter().rev() {
            if self.w.kind(d) == dk::TRAIT {
                // `Self: Trait<identity args>`, the parameters named as the trait's signatures name them (a `T` with
                // another name symbol is another type to the solver: `T: Clone` did not hold for the `T` that
                // `self.get()` returned in a default method).
                let n = self.w.gen_total[d as usize];
                let mut ident: Vec<u32> = (0..n).map(|i| self.tcx.mk(crate::consts::tk::PARAM, i, 0)).collect();
                for (k, &p) in self.w.trait_params.get(&d).into_iter().flatten().enumerate() {
                    let (i, name) = (1 + k as u32, self.w.defs[p as usize].name);
                    if i < n {
                        ident[i as usize] = if self.w.kind(p) == dk::CONST_PARAM {
                            crate::consts::CONST_TAG | self.tcx.intern_list(&[crate::consts::ck::PARAM, i, name, 0])
                        } else {
                            self.tcx.mk(crate::consts::tk::PARAM, i, name)
                        };
                    }
                }
                if !ident.is_empty() {
                    ident[0] = ty::SELF_PARAM;
                }
                for (t, a) in self.elaborate(d, &ident) {
                    let l = self.tcx.intern_list(&a);
                    push(Clause::Trait { trait_def: t, args: l }, &mut clauses, &mut seen);
                    for c in self.super_projs(t, &a) {
                        push(c, &mut clauses, &mut seen);
                    }
                }
            }
            for &pr in self.preds(d) {
                if pr.tags & (pk::TAG_PRED | pk::TAG_BOUND) == 0 || pr.neg {
                    continue;
                }
                match pr.kind {
                    pk::TRAIT if pr.a != 0 => {
                        let a = self.tcx.list(pr.a).to_vec();
                        for (t, a2) in self.elaborate(pr.b, &a) {
                            let l = self.tcx.intern_list(&a2);
                            push(Clause::Trait { trait_def: t, args: l }, &mut clauses, &mut seen);
                            for c in self.super_projs(t, &a2) {
                                push(c, &mut clauses, &mut seen);
                            }
                        }
                    }
                    pk::PROJ => {
                        let e = self.tcx.ent(pr.a);
                        if e[0] == crate::consts::tk::ALIAS_PROJ {
                            push(Clause::Proj { item: e[1], args: e[2], term: pr.b }, &mut clauses, &mut seen);
                        }
                    }
                    _ => {}
                }
            }
        }
        self.add_item_bounds_seen(&mut clauses, &mut seen);
        clauses
    }

    /// How many projections nest in `t`'s self-type chain (`<<F as Float>::Int as DInt>::H`: 2), at most 64.
    fn proj_depth(&self, t: u32) -> u32 {
        let (mut s, mut d) = (t, 0);
        while d < 64 && s != 0 && s & crate::consts::CONST_TAG == 0 && self.tcx.kind(s) == crate::consts::tk::ALIAS_PROJ
        {
            d += 1;
            s = self.tcx.list(self.tcx.ent(s)[2]).first().copied().unwrap_or(0);
        }
        d
    }

    /// Whether `t` is a type parameter or a projection whose self type is (transitively) one.
    pub(crate) fn rooted_at_param(&self, t: u32) -> bool {
        let mut s = t;
        for _ in 0..16 {
            if s == 0 || s & crate::consts::CONST_TAG != 0 {
                return false;
            }
            match self.tcx.kind(s) {
                crate::consts::tk::PARAM => return true,
                crate::consts::tk::ALIAS_PROJ => s = self.tcx.list(self.tcx.ent(s)[2]).first().copied().unwrap_or(0),
                _ => return false,
            }
        }
        false
    }

    /// `rooted_at_param` through references as well (`<&'a I as IntoIterator>::IntoIter`).
    pub(crate) fn rooted_at_param_ref(&self, t: u32) -> bool {
        let mut s = t;
        for _ in 0..16 {
            if s == 0 || s & crate::consts::CONST_TAG != 0 {
                return false;
            }
            match self.tcx.kind(s) {
                crate::consts::tk::PARAM => return true,
                crate::consts::tk::ALIAS_PROJ => s = self.tcx.list(self.tcx.ent(s)[2]).first().copied().unwrap_or(0),
                crate::consts::tk::REF | crate::consts::tk::REF_MUT => s = self.tcx.ent(s)[1],
                _ => return false,
            }
        }
        false
    }

    /// The associated-type bindings of the supertrait bounds of `t` (`trait Int: BitAnd<Output = Self>`) for the trait
    /// ref `args`: `<args[0] as BitAnd<..>>::Output == args[0]`. rustc elaborates them with the supertraits.
    pub(crate) fn super_projs(&mut self, t: u32, args: &[u32]) -> Vec<Clause> {
        let mut v = vec![];
        for &pr in self.preds(t) {
            if pr.kind != pk::PROJ || pr.neg || pr.tags & pk::TAG_SUPER == 0 || pr.a == 0 {
                continue;
            }
            v.extend(self.proj_clause(pr, args));
        }
        v
    }

    /// The clause of the projection predicate `pr` (`<P as Tr<..>>::item == term`) with the parameters it speaks of
    /// replaced by `args`; `None` if its left side is no projection.
    pub(crate) fn proj_clause(&mut self, pr: Pred, args: &[u32]) -> Option<Clause> {
        let e = self.tcx.ent(pr.a);
        if e[0] != crate::consts::tk::ALIAS_PROJ {
            return None;
        }
        let al = self.tcx.list(e[2]).to_vec();
        let sub = self.tcx.subst_all(&al, args);
        let l = self.tcx.intern_list(&sub);
        let term = self.tcx.subst(pr.b, args);
        Some(Clause::Proj { item: e[1], args: l, term })
    }

    /// Item bounds of the associated types of every trait clause (`<I as IntoIterator>::IntoIter: Iterator<Item = ..>`):
    /// what rustc's alias-bound candidates provide for rigid projections, elaborated transitively (bounded).
    pub(crate) fn add_item_bounds(&mut self, clauses: &mut Vec<Clause>) {
        let mut seen: FxMap<Clause, ()> = clauses.iter().map(|&c| (c, ())).collect();
        self.add_item_bounds_seen(clauses, &mut seen);
    }

    /// `add_item_bounds` with `seen` the set of `clauses` (kept up to date).
    fn add_item_bounds_seen(&mut self, clauses: &mut Vec<Clause>, seen: &mut FxMap<Clause, ()>) {
        let mut i = 0;
        while i < clauses.len() && clauses.len() < 600 {
            let Clause::Trait { trait_def, args } = clauses[i] else {
                i += 1;
                continue;
            };
            i += 1;
            let targs = self.tcx.list(args).to_vec();
            // Item bounds nest without end (`<X as DInt>::H: HInt<D = X>` gives `<<X as DInt>::H as HInt>::D: DInt`,
            // whose `H` is again `HInt`, ...; `Try::Residual` and `Residual::TryType` likewise). rustc reads an
            // alias's item bounds when a goal is about that alias; here they are elaborated ahead, to a nesting of
            // `MAX_BOUND_DEPTH` projections in the self type. (Deeper ones made envs of 600 clauses whose deepest
            // self types the rooted-at-parameter test no longer saw through, so they matched any projection.)
            if self.proj_depth(targs.first().copied().unwrap_or(0)) >= MAX_BOUND_DEPTH {
                continue;
            }
            let w = self.w;
            for &a in w.trait_tys.get(&trait_def).map_or(&[][..], |v| &v[..]) {
                for &pr in self.preds(a) {
                    if pr.tags & pk::TAG_BOUND == 0 || pr.neg || pr.a == 0 {
                        continue;
                    }
                    match pr.kind {
                        pk::TRAIT => {
                            let elems = self.tcx.list(pr.a).to_vec();
                            let sub = self.tcx.subst_all(&elems, &targs);
                            for (t, a2) in self.elaborate(pr.b, &sub) {
                                let l = self.tcx.intern_list(&a2);
                                let c = Clause::Trait { trait_def: t, args: l };
                                if seen.insert(c, ()).is_none() {
                                    clauses.push(c);
                                }
                                // Only for a projection rooted at a type parameter (`<F as Float>::Int`): a
                                // concrete one normalizes instead.
                                if self.rooted_at_param(a2[0]) {
                                    for c in self.super_projs(t, &a2) {
                                        if seen.insert(c, ()).is_none() {
                                            clauses.push(c);
                                        }
                                    }
                                }
                            }
                        }
                        pk::PROJ => {
                            if let Some(c) = self.proj_clause(pr, &targs)
                                && seen.insert(c, ()).is_none()
                            {
                                clauses.push(c);
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        self.normalize_env_clauses(clauses, seen);
    }

    /// Normalizes `clauses` in-place against the env's projection-free `Clause::Proj` equalities (as rustc's
    /// `normalize_param_env_or_error` does), so item bounds elaborated with unnormalized projections (e.g.
    /// `T1: TemplateLineNames<<P as CoreStyle>::CustomIdent>` alongside `<P as CoreStyle>::CustomIdent = S`) match
    /// normalized goals (`T1: TemplateLineNames<S>`).
    ///
    /// Two invariants guarantee zero projection cycles and preserve rigid-alias clauses like `FlattenCompat<I, U>`:
    /// 1. Only `Clause::Proj` equalities whose RHS has no `ALIAS_PROJ` (`tf::HAS_PROJ == 0`) enter the rewrite map, so
    ///    every rewrite strictly reduces projection count (DAG chains like `P::A = P::B, P::B = S` still converge
    ///    across passes).
    /// 2. For `args[0]` (`Self`), only strict subterms of a top-level `ALIAS_PROJ` are rewritten — never replacing a
    ///    bare `Self` projection itself (which would turn `<<I::Item as IntoIterator>::IntoIter as Iterator>::Item =
    ///    <I::Item as IntoIterator>::Item` into `<U as Iterator>::Item = <I::Item as IntoIterator>::Item`, cycling with
    ///    `<I::Item as IntoIterator>::Item = <U as Iterator>::Item`).
    fn normalize_env_clauses(&mut self, clauses: &mut Vec<Clause>, seen: &mut FxMap<Clause, ()>) {
        if !clauses.iter().any(|c| matches!(c, Clause::Proj { .. })) {
            return;
        }
        struct NormProj<'a>(&'a FxMap<u32, u32>);
        impl Folder for NormProj<'_> {
            fn mask(&self) -> u32 {
                tf::HAS_PROJ
            }
            fn visit(&mut self, tcx: &mut Tcx, t: u32) -> Fold {
                if t & CONST_TAG == 0
                    && tcx.kind(t) == tk::ALIAS_PROJ
                    && let Some(&rep) = self.0.get(&t)
                {
                    return Fold::Replace(rep);
                }
                Fold::Keep
            }
        }
        let fold_self = |tcx: &mut Tcx, x: u32, projs: &FxMap<u32, u32>| -> u32 {
            if tcx.arg_flags(x) & tf::HAS_PROJ == 0 {
                return x;
            }
            let mut f = NormProj(projs);
            if x & CONST_TAG == 0 && tcx.kind(x) == tk::ALIAS_PROJ {
                let e = tcx.ent(x);
                let orig = tcx.list(e[2]).to_vec();
                let mut next = Vec::with_capacity(orig.len());
                let mut diff = false;
                for &a in &orig {
                    let y = if tcx.arg_flags(a) & tf::HAS_PROJ != 0 { tcx.fold(a, &mut f) } else { a };
                    diff |= y != a;
                    next.push(y);
                }
                if diff { tcx.alias(e[1], &next) } else { x }
            } else {
                tcx.fold(x, &mut f)
            }
        };
        let contains = |tcx: &Tcx, hay: u32, needle: u32| -> bool {
            hay == needle
                || (hay & CONST_TAG == 0
                    && tcx.flags(hay) & tf::HAS_PROJ != 0
                    && tcx.any_node(hay, tf::HAS_PROJ, &|_, x| x == needle))
        };
        let mut any_changed = false;
        let mut projs: FxMap<u32, u32> = FxMap::default();
        for _ in 0..4 {
            projs.clear();
            for &c in clauses.iter() {
                if let Clause::Proj { item, args, term } = c
                    && term != 0
                    && term != UNSET
                    && self.tcx.arg_flags(term) & tf::HAS_PROJ == 0
                {
                    let alias = self.tcx.mk(tk::ALIAS_PROJ, item, args);
                    projs.entry(alias).or_insert(term);
                }
            }
            if projs.is_empty() {
                break;
            }
            let mut changed = false;
            for c in clauses.iter_mut() {
                match *c {
                    Clause::Trait { trait_def, args } => {
                        if !self.tcx.list(args).iter().any(|&x| self.tcx.arg_flags(x) & tf::HAS_PROJ != 0) {
                            continue;
                        }
                        let orig = self.tcx.list(args).to_vec();
                        let mut f = NormProj(&projs);
                        let mut next = Vec::with_capacity(orig.len());
                        let mut diff = false;
                        for (idx, &x) in orig.iter().enumerate() {
                            let y = if idx == 0 {
                                fold_self(&mut self.tcx, x, &projs)
                            } else if self.tcx.arg_flags(x) & tf::HAS_PROJ != 0 {
                                self.tcx.fold(x, &mut f)
                            } else {
                                x
                            };
                            diff |= y != x;
                            next.push(y);
                        }
                        if diff {
                            let l = self.tcx.intern_list(&next);
                            *c = Clause::Trait { trait_def, args: l };
                            changed = true;
                        }
                    }
                    Clause::Proj { item, args, term } => {
                        let args_has = self.tcx.list(args).iter().any(|&x| self.tcx.arg_flags(x) & tf::HAS_PROJ != 0);
                        let term_has = self.tcx.arg_flags(term) & tf::HAS_PROJ != 0;
                        if !args_has && !term_has {
                            continue;
                        }
                        let mut f = NormProj(&projs);
                        let new_args = if args_has {
                            let orig = self.tcx.list(args).to_vec();
                            let mut next = Vec::with_capacity(orig.len());
                            let mut diff = false;
                            for (idx, &x) in orig.iter().enumerate() {
                                let y = if idx == 0 {
                                    fold_self(&mut self.tcx, x, &projs)
                                } else if self.tcx.arg_flags(x) & tf::HAS_PROJ != 0 {
                                    self.tcx.fold(x, &mut f)
                                } else {
                                    x
                                };
                                diff |= y != x;
                                next.push(y);
                            }
                            if diff { self.tcx.intern_list(&next) } else { args }
                        } else {
                            args
                        };
                        let new_term = if term_has { self.tcx.fold(term, &mut f) } else { term };
                        if new_args == args && new_term == term {
                            continue;
                        }
                        let new_lhs = self.tcx.mk(tk::ALIAS_PROJ, item, new_args);
                        if contains(&self.tcx, new_term, new_lhs) {
                            continue;
                        }
                        *c = Clause::Proj { item, args: new_args, term: new_term };
                        changed = true;
                    }
                }
            }
            any_changed |= changed;
            if !changed {
                break;
            }
        }
        if any_changed {
            seen.clear();
            clauses.retain(|c| seen.insert(*c, ()).is_none());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::world::{DefInfo, Pred, World};
    use super::super::{Solver, Tcx};
    use super::*;
    use crate::consts::NONE;
    use crate::interner::TyView;

    /// `impl<T, const N: usize> S<T, N> where T: A { fn m() { fn inner<T, U: B, const M: usize>() {} } }`: the method
    /// extends the impl's generics, the inner fn starts afresh. Its env is `U: B` alone, not the impl's `T: A`, whose
    /// parameter index would name the inner fn's `U` (that mix-up put a const into a trait goal's self type and panicked
    /// the solver in `Tcx::kind`).
    #[test]
    fn items_inside_bodies_do_not_extend_the_enclosing_generics() {
        let mut tcx = Tcx::from_view(TyView { ents: &[[0; 4]], pool: &[0], n_types: 1 }, 1);
        let (p0, p1) = (tcx.mk(tk::PARAM, 0, 0), tcx.mk(tk::PARAM, 1, 0));
        let (on_p0, on_p1) = (tcx.intern_list(&[p0]), tcx.intern_list(&[p1]));
        let def = |kind, parent| DefInfo { kind, parent, ..Default::default() };
        // 0 mod, 1 impl, 2 method, 3 inner fn, 4 trait A, 5 trait B.
        let mut w = World {
            defs: vec![
                def(dk::MOD, NONE),
                def(dk::IMPL, 0),
                def(dk::ASSOC_FN, 1),
                def(dk::FN, 2),
                def(dk::TRAIT, 0),
                def(dk::TRAIT, 0),
            ],
            gen_total: vec![0, 2, 2, 3, 1, 1],
            gen_own: vec![0, 2, 0, 3, 1, 1],
            pred_first: vec![0, 0, 1, 1, 2, 2],
            pred_count: vec![0, 1, 0, 1, 0, 0],
            ..Default::default()
        };
        let pred = |a, b| Pred { kind: pk::TRAIT, tags: pk::TAG_PRED, neg: false, a, b };
        w.preds = vec![pred(on_p0, 4), pred(on_p1, 5)];
        assert_eq!((w.generics_parent(2), w.generics_parent(1), w.generics_parent(3)), (1, NONE, NONE));
        let mut s = Solver::new(&w, tcx);
        assert_eq!(s.env_clauses(2), vec![Clause::Trait { trait_def: 4, args: on_p0 }]);
        assert_eq!(s.env_clauses(3), vec![Clause::Trait { trait_def: 5, args: on_p1 }]);
    }

    /// `trait Pack<C> { type Prev: Pack<C>; const SHIFT: usize = Self::Prev::SHIFT + Self::Prev::LEN; }`:
    /// `Pack::SHIFT` inherits `Self: Pack<C>` (with `C`'s real name symbol) and elaborates `Pack::Prev`'s item bound
    /// `<Self as Pack<C>>::Prev: Pack<C>`.
    #[test]
    fn assoc_const_inherits_trait_item_bounds() {
        let mut ents = [[0u32; 4]; ty::SELF_PARAM as usize + 1];
        ents[ty::SELF_PARAM as usize] = [tk::PARAM, 0, 0, crate::consts::tf::HAS_PARAM];
        let mut tcx = Tcx::from_view(TyView { ents: &ents, pool: &[0], n_types: ents.len() }, 1);
        let c_sym = 42u32;
        let c_param = tcx.mk(tk::PARAM, 1, c_sym);
        let pack_self = tcx.intern_list(&[ty::SELF_PARAM, c_param]);
        let prev_proj = tcx.alias(3, &[ty::SELF_PARAM, c_param]);
        let prev_pack = tcx.intern_list(&[prev_proj, c_param]);
        let def = |kind, parent, name| DefInfo { kind, parent, name, ..Default::default() };
        // 0 mod, 1 trait Pack<C>, 2 ty param C, 3 assoc ty Prev, 4 assoc const SHIFT.
        let mut w = World {
            defs: vec![
                def(dk::MOD, NONE, 0),
                def(dk::TRAIT, 0, 1),
                def(dk::TY_PARAM, 1, c_sym),
                def(dk::ASSOC_TY, 1, 2),
                def(dk::ASSOC_CONST, 1, 3),
            ],
            gen_total: vec![0, 2, 0, 2, 2],
            gen_own: vec![0, 2, 0, 0, 0],
            pred_first: vec![0, 0, 0, 0, 1],
            pred_count: vec![0, 0, 0, 1, 0],
            preds: vec![Pred { kind: pk::TRAIT, tags: pk::TAG_BOUND, neg: false, a: prev_pack, b: 1 }],
            ..Default::default()
        };
        w.trait_params.insert(1, vec![2]);
        w.trait_tys.insert(1, vec![3]);
        assert_eq!(w.generics_parent(4), 1);
        let mut s = Solver::new(&w, tcx);
        let clauses = s.env_clauses(4);
        assert!(clauses.contains(&Clause::Trait { trait_def: 1, args: pack_self }));
        assert!(clauses.contains(&Clause::Trait { trait_def: 1, args: prev_pack }));
    }

    /// `taffy`-style chain: `P: GridContainerStyle<CustomIdent = S>` where `GridContainerStyle::TemplateLineNames` has
    /// item bound `TemplateLineNames<Self::CustomIdent>`, `TemplateLineNames<S>: Iterator<Item = Self::LineNameSet>`,
    /// and `LineNameSet: Iterator<Item = &S>`. Normalizing env clauses against `<P as CoreStyle>::CustomIdent = S`
    /// allows `<T1 as Iterator>::Item` to normalize to `<T1 as TemplateLineNames<S>>::LineNameSet` and then `&S`.
    /// Also verifies mutual projection cycles (`A::X = B::Y`, `B::Y = A::X`) do not collapse into tautologies.
    #[test]
    fn env_normalizes_clauses_through_proj_equalities() {
        let mut ents = [[0u32; 4]; ty::SELF_PARAM as usize + 1];
        ents[ty::SELF_PARAM as usize] = [tk::PARAM, 0, 0, tf::HAS_PARAM];
        let mut tcx = Tcx::from_view(TyView { ents: &ents, pool: &[0], n_types: ents.len() }, 1);
        let s_param = tcx.mk(tk::PARAM, 0, 10);
        let p_param = tcx.mk(tk::PARAM, 1, 11);
        let tr_s_param = tcx.mk(tk::PARAM, 1, 12);

        // Defs:
        // 0 mod
        // 1 trait Iterator { 2 assoc Item }
        // 3 trait CoreStyle { 4 assoc CustomIdent }
        // 5 trait TemplateLineNames<S>: Iterator<Item = Self::LineNameSet> { 6 assoc LineNameSet: Iterator<Item = &S> }
        // 7 trait GridContainerStyle: CoreStyle { 8 assoc TemplateLineNames: TemplateLineNames<Self::CustomIdent> }
        // 9 fn new<S, P: GridContainerStyle<CustomIdent = S>>()
        // 10 trait Cycle { 11 assoc X }
        // 12 fn cyc<A: Cycle<X = B::X>, B: Cycle<X = A::X>>()
        let self_ty = ty::SELF_PARAM;
        let self_list = tcx.intern_list(&[self_ty]);
        let self_custom_ident = tcx.alias(4, &[self_ty]);
        let self_tln = tcx.alias(8, &[self_ty]);
        let self_tln_bound = tcx.intern_list(&[self_tln, self_custom_ident]);
        let self_lns = tcx.alias(6, &[self_ty, tr_s_param]);
        let self_iter_item = tcx.alias(2, &[self_ty]);
        let lns_iter_list = tcx.intern_list(&[self_lns]);
        let lns_iter_item = tcx.alias(2, &[self_lns]);
        let ref_tr_s = tcx.mk(tk::REF, tr_s_param, 0);

        let p_grid_list = tcx.intern_list(&[p_param]);
        let p_custom_ident = tcx.alias(4, &[p_param]);

        let a_p = tcx.mk(tk::PARAM, 0, 20);
        let b_p = tcx.mk(tk::PARAM, 1, 21);
        let a_x = tcx.alias(11, &[a_p]);
        let b_x = tcx.alias(11, &[b_p]);

        let def = |kind, parent, name| DefInfo { kind, parent, name, ..Default::default() };
        let defs = vec![
            def(dk::MOD, NONE, 0),
            def(dk::TRAIT, 0, 1),
            def(dk::ASSOC_TY, 1, 2),
            def(dk::TRAIT, 0, 3),
            def(dk::ASSOC_TY, 3, 4),
            def(dk::TRAIT, 0, 5),
            def(dk::ASSOC_TY, 5, 6),
            def(dk::TRAIT, 0, 7),
            def(dk::ASSOC_TY, 7, 8),
            def(dk::FN, 0, 9),
            def(dk::TRAIT, 0, 10),
            def(dk::ASSOC_TY, 10, 11),
            def(dk::FN, 0, 12),
        ];
        // Preds layout:
        // def 5 (TemplateLineNames): super Iterator + super proj <Self as Iterator>::Item = <Self as TemplateLineNames<S>>::LineNameSet
        // def 6 (LineNameSet): bound Iterator + bound proj <Self::LineNameSet as Iterator>::Item = &S
        // def 7 (GridContainerStyle): super CoreStyle
        // def 8 (TemplateLineNames assoc): bound <Self::TemplateLineNames>: TemplateLineNames<Self::CustomIdent>
        // def 9 (new): P: GridContainerStyle + <P as CoreStyle>::CustomIdent = S
        // def 12 (cyc): <A as Cycle>::X = <B as Cycle>::X, <B as Cycle>::X = <A as Cycle>::X
        let preds = vec![
            Pred { kind: pk::TRAIT, tags: pk::TAG_SUPER, neg: false, a: self_list, b: 1 },
            Pred { kind: pk::PROJ, tags: pk::TAG_SUPER, neg: false, a: self_iter_item, b: self_lns },
            Pred { kind: pk::TRAIT, tags: pk::TAG_BOUND, neg: false, a: lns_iter_list, b: 1 },
            Pred { kind: pk::PROJ, tags: pk::TAG_BOUND, neg: false, a: lns_iter_item, b: ref_tr_s },
            Pred { kind: pk::TRAIT, tags: pk::TAG_SUPER, neg: false, a: self_list, b: 3 },
            Pred { kind: pk::TRAIT, tags: pk::TAG_BOUND, neg: false, a: self_tln_bound, b: 5 },
            Pred { kind: pk::TRAIT, tags: pk::TAG_PRED, neg: false, a: p_grid_list, b: 7 },
            Pred { kind: pk::PROJ, tags: pk::TAG_PRED, neg: false, a: p_custom_ident, b: s_param },
            Pred { kind: pk::PROJ, tags: pk::TAG_PRED, neg: false, a: a_x, b: b_x },
            Pred { kind: pk::PROJ, tags: pk::TAG_PRED, neg: false, a: b_x, b: a_x },
        ];
        let mut w = World {
            defs,
            gen_total: vec![0, 1, 1, 1, 1, 2, 2, 1, 1, 2, 1, 1, 2],
            gen_own: vec![0; 13],
            pred_first: vec![0, 0, 0, 0, 0, 0, 2, 4, 5, 6, 8, 8, 8],
            pred_count: vec![0, 0, 0, 0, 0, 2, 2, 1, 1, 2, 0, 0, 2],
            preds,
            ..Default::default()
        };
        w.trait_tys.insert(1, vec![2]);
        w.trait_tys.insert(3, vec![4]);
        w.trait_tys.insert(5, vec![6]);
        w.trait_tys.insert(7, vec![8]);

        let t1 = tcx.alias(8, &[p_param]);
        let want_lns = tcx.alias(6, &[t1, s_param]);
        let want_ref_s = tcx.mk(tk::REF, s_param, 0);

        let mut s = Solver::new(&w, tcx);
        let env = s.env_of_def(9);
        let sol1 = s.project(2, &[t1], env);
        assert_eq!(sol1.ans.status, Status::Ok);
        assert_eq!(s.term(&sol1), want_lns);

        let sol2 = s.project(2, &[want_lns], env);
        assert_eq!(sol2.ans.status, Status::Ok);
        assert_eq!(s.term(&sol2), want_ref_s);

        // Mutual projection cycle must keep both equalities intact (not collapse to tautologies).
        let cyc_clauses = s.env_clauses(12);
        let a_list = s.tcx.intern_list(&[a_p]);
        let b_list = s.tcx.intern_list(&[b_p]);
        assert!(cyc_clauses.contains(&Clause::Proj { item: 11, args: a_list, term: b_x }));
        assert!(cyc_clauses.contains(&Clause::Proj { item: 11, args: b_list, term: a_x }));
    }

    /// `core::iter::FlattenCompat<I, U>` regression test: `I: Iterator, I::Item: IntoIterator<IntoIter = U, Item =
    /// U::Item>, U: Iterator` where `IntoIterator::IntoIter: Iterator<Item = Self::Item>`. Normalizing env clauses
    /// must NOT rewrite top-level `Self` (`<I::Item as IntoIterator>::IntoIter -> U`) and introduce a cycle
    /// `<U as Iterator>::Item <-> <I::Item as IntoIterator>::Item`; `<U as Iterator>::Item` must stay `Rigid`.
    #[test]
    fn flatten_compat_env_stays_acyclic() {
        let mut ents = [[0u32; 4]; ty::SELF_PARAM as usize + 1];
        ents[ty::SELF_PARAM as usize] = [tk::PARAM, 0, 0, tf::HAS_PARAM];
        let mut tcx = Tcx::from_view(TyView { ents: &ents, pool: &[0], n_types: ents.len() }, 1);
        let self_ty = ty::SELF_PARAM;
        let i_param = tcx.mk(tk::PARAM, 0, 1);
        let u_param = tcx.mk(tk::PARAM, 1, 2);

        // Defs:
        // 0 mod, 1 trait Iterator { 2 Item }, 3 trait IntoIterator { 4 Item, 5 IntoIter: Iterator<Item = Self::Item> },
        // 6 impl FlattenCompat<I, U>
        let self_into_iter = tcx.alias(5, &[self_ty]);
        let self_into_item = tcx.alias(4, &[self_ty]);
        let self_into_iter_list = tcx.intern_list(&[self_into_iter]);
        let self_into_iter_item = tcx.alias(2, &[self_into_iter]);

        let i_list = tcx.intern_list(&[i_param]);
        let u_list = tcx.intern_list(&[u_param]);
        let i_item = tcx.alias(2, &[i_param]);
        let i_item_list = tcx.intern_list(&[i_item]);
        let i_item_into_iter = tcx.alias(5, &[i_item]);
        let i_item_into_item = tcx.alias(4, &[i_item]);
        let u_item = tcx.alias(2, &[u_param]);

        let def = |kind, parent, name| DefInfo { kind, parent, name, ..Default::default() };
        let defs = vec![
            def(dk::MOD, NONE, 0),
            def(dk::TRAIT, 0, 1),
            def(dk::ASSOC_TY, 1, 2),
            def(dk::TRAIT, 0, 3),
            def(dk::ASSOC_TY, 3, 4),
            def(dk::ASSOC_TY, 3, 5),
            def(dk::IMPL, 0, 6),
        ];
        let preds = vec![
            Pred { kind: pk::TRAIT, tags: pk::TAG_BOUND, neg: false, a: self_into_iter_list, b: 1 },
            Pred { kind: pk::PROJ, tags: pk::TAG_BOUND, neg: false, a: self_into_iter_item, b: self_into_item },
            Pred { kind: pk::TRAIT, tags: pk::TAG_PRED, neg: false, a: i_list, b: 1 },
            Pred { kind: pk::TRAIT, tags: pk::TAG_PRED, neg: false, a: i_item_list, b: 3 },
            Pred { kind: pk::PROJ, tags: pk::TAG_PRED, neg: false, a: i_item_into_iter, b: u_param },
            Pred { kind: pk::PROJ, tags: pk::TAG_PRED, neg: false, a: i_item_into_item, b: u_item },
            Pred { kind: pk::TRAIT, tags: pk::TAG_PRED, neg: false, a: u_list, b: 1 },
        ];
        let mut w = World {
            defs,
            gen_total: vec![0, 1, 1, 1, 1, 1, 2],
            gen_own: vec![0; 7],
            pred_first: vec![0, 0, 0, 0, 0, 0, 2],
            pred_count: vec![0, 0, 0, 0, 0, 2, 5],
            preds,
            ..Default::default()
        };
        w.trait_tys.insert(1, vec![2]);
        w.trait_tys.insert(3, vec![4, 5]);

        let mut s = Solver::new(&w, tcx);
        let env = s.env_of_def(6);
        let u_sol = s.project(2, &[u_param], env);
        assert_eq!(u_sol.ans.status, Status::Rigid);
        assert_eq!(s.term(&u_sol), u_item);

        let item_sol = s.project(4, &[i_item], env);
        assert_eq!(item_sol.ans.status, Status::Ok);
        assert_eq!(s.term(&item_sol), u_item);
    }
}
