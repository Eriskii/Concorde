//! Param envs from predicate rows: the where-clauses of a def and its generics parents (`World::generics_parent`), plus
//! `Self: Trait` inside a trait, elaborated with supertraits.

use super::fold::Replace;
use super::goal::*;
use super::solver::Solver;
use super::tcx::{FxMap, Tcx};
use super::world::Pred;
use crate::consts::{CONST_TAG, UNSET, pk, tf, tk, ty};
use concorde_resolve::consts::dk;

/// The deepest self type (in projections) whose item bounds `add_item_bounds_seen` elaborates.
const MAX_BOUND_DEPTH: u32 = 4;

/// Maximum number of elaborated clauses in one param env (`rustc_type_ir::Interner` alone expands > 600 item bounds).
const MAX_ENV_CLAUSES: usize = 4096;

/// `env_clauses` walks at most this many defs up the `generics_parent` chain.
const CHAIN: usize = 8;

/// Insertion-order clause deduplicator: scans `clauses` linearly for small envs (`<= 12` clauses, ~80% of defs in
/// `EnvPhase`, zero heap `HashMap` allocation) and spills lazily into an `FxMap` only on large envs.
#[derive(Default)]
pub(crate) struct ClauseSet {
    map: FxMap<Clause, ()>,
}

impl ClauseSet {
    const SPILL: usize = 12;

    #[inline]
    pub(crate) fn from_clauses(clauses: &[Clause]) -> Self {
        let mut s = Self::default();
        if clauses.len() > Self::SPILL {
            s.map.reserve(clauses.len() + 8);
            for &c in clauses {
                s.map.insert(c, ());
            }
        }
        s
    }

    #[inline]
    pub(crate) fn push(&mut self, clauses: &mut Vec<Clause>, c: Clause) {
        if self.map.is_empty() {
            if clauses.contains(&c) {
                return;
            }
            if clauses.len() >= Self::SPILL {
                self.map.reserve(Self::SPILL * 2);
                for &x in clauses.iter() {
                    self.map.insert(x, ());
                }
                self.map.insert(c, ());
            }
            clauses.push(c);
        } else if self.map.insert(c, ()).is_none() {
            clauses.push(c);
        }
    }

    pub(crate) fn dedup_in_place(&mut self, clauses: &mut Vec<Clause>) {
        if clauses.len() <= Self::SPILL {
            let mut w = 0usize;
            for r in 0..clauses.len() {
                let c = clauses[r];
                if !clauses[..w].contains(&c) {
                    clauses[w] = c;
                    w += 1;
                }
            }
            clauses.truncate(w);
        } else {
            self.map.clear();
            clauses.retain(|c| self.map.insert(*c, ()).is_none());
        }
    }
}

impl Solver<'_> {
    /// The param env of `def`: its own and its generics parents' where-clauses and bounds, elaborated.
    pub fn env_of_def(&mut self, def: u32) -> u32 {
        if let Some(&e) = self.table.env_of.get(&def) {
            return e + 1;
        }
        if let Some(&e) = self.def_envs.get(&def) {
            return e;
        }
        let key = self.contributors(def);
        let e = match self.contrib_envs.get(&key) {
            Some(&e) => e,
            None => {
                let clauses = self.env_clauses(def);
                let e = self.add_elaborated_env(clauses);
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

    /// The elaborated clauses of `def`'s param env (what `env_of_def` registers), without registering them.
    pub fn env_clauses(&mut self, def: u32) -> Vec<Clause> {
        let mut chain = [0u32; CHAIN];
        let mut chain_len = 0usize;
        let mut d = def;
        while d != crate::consts::NONE && chain_len < CHAIN {
            chain[chain_len] = d;
            chain_len += 1;
            d = self.w.generics_parent(d);
        }
        let mut clauses: Vec<Clause> = Vec::new();
        let mut seen = ClauseSet::default();
        for &d in chain[..chain_len].iter().rev() {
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
                    let l = self.tcx.intern_args_list(&a);
                    seen.push(&mut clauses, Clause::Trait { trait_def: t, args: l });
                    self.push_super_projs(t, &a, &mut clauses, &mut seen);
                }
            }
            for &pr in self.preds(d) {
                if pr.tags & (pk::TAG_PRED | pk::TAG_BOUND) == 0 || pr.neg {
                    continue;
                }
                match pr.kind {
                    pk::TRAIT if pr.a != 0 => {
                        // Fast path: most traits have no supertrait clauses (`Sized`, `Clone`, `Send`, `Sync`, ...).
                        // `pr.a` is already interned, avoiding `to_vec()`, `elaborate()`, and `intern_list()`.
                        let has_super = self
                            .preds(pr.b)
                            .iter()
                            .any(|sp| !sp.neg && sp.tags & pk::TAG_SUPER != 0 && (sp.kind == pk::TRAIT || sp.kind == pk::PROJ));
                        if !has_super {
                            seen.push(&mut clauses, Clause::Trait { trait_def: pr.b, args: pr.a });
                        } else {
                            let mut a_stack = [0u32; 8];
                            let a_heap: Vec<u32>;
                            let a: &[u32] = {
                                let l = self.tcx.list(pr.a);
                                if l.len() <= 8 {
                                    a_stack[..l.len()].copy_from_slice(l);
                                    &a_stack[..l.len()]
                                } else {
                                    a_heap = l.to_vec();
                                    &a_heap
                                }
                            };
                            for (idx, (t, a2)) in self.elaborate(pr.b, a).into_iter().enumerate() {
                                let l = if idx == 0 { pr.a } else { self.tcx.intern_args_list(&a2) };
                                seen.push(&mut clauses, Clause::Trait { trait_def: t, args: l });
                                self.push_super_projs(t, &a2, &mut clauses, &mut seen);
                            }
                        }
                    }
                    pk::PROJ => {
                        let e = self.tcx.ent(pr.a);
                        if e[0] == crate::consts::tk::ALIAS_PROJ {
                            seen.push(&mut clauses, Clause::Proj { item: e[1], args: e[2], term: pr.b });
                        }
                    }
                    _ => {}
                }
            }
        }
        self.add_item_bounds_from(&mut clauses, &mut seen, 0);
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

    /// Whether `t` is a type parameter or a projection whose self type is (transitively) one (`refs`: also through `&T`/`&mut T`).
    fn rooted_at_param_inner(&self, mut s: u32, refs: bool) -> bool {
        for _ in 0..16 {
            if s == 0 || s & CONST_TAG != 0 {
                return false;
            }
            match self.tcx.kind(s) {
                tk::PARAM => return true,
                tk::ALIAS_PROJ => s = self.tcx.list(self.tcx.ent(s)[2]).first().copied().unwrap_or(0),
                tk::REF | tk::REF_MUT if refs => s = self.tcx.ent(s)[1],
                _ => return false,
            }
        }
        false
    }

    pub(crate) fn rooted_at_param(&self, t: u32) -> bool {
        self.rooted_at_param_inner(t, false)
    }

    pub(crate) fn rooted_at_param_ref(&self, t: u32) -> bool {
        self.rooted_at_param_inner(t, true)
    }

    /// Pushes `super_projs(t, args)` directly into `clauses`/`seen` without allocating an intermediate `Vec`.
    pub(crate) fn push_super_projs(
        &mut self,
        t: u32,
        args: &[u32],
        clauses: &mut Vec<Clause>,
        seen: &mut ClauseSet,
    ) {
        self.visit_super_projs(t, args, |c| seen.push(clauses, c));
    }

    /// The associated-type bindings of the supertrait bounds of `t` (`trait Int: BitAnd<Output = Self>`) for the trait
    /// ref `args`: `<args[0] as BitAnd<..>>::Output == args[0]`. rustc elaborates them with the supertraits.
    pub(crate) fn super_projs(&mut self, t: u32, args: &[u32]) -> Vec<Clause> {
        let mut v = vec![];
        self.visit_super_projs(t, args, |c| v.push(c));
        v
    }

    fn visit_super_projs(&mut self, t: u32, args: &[u32], mut push: impl FnMut(Clause)) {
        for &pr in self.preds(t) {
            if pr.kind == pk::PROJ && !pr.neg && pr.tags & pk::TAG_SUPER != 0 && pr.a != 0
                && let Some(c) = self.proj_clause(pr, args)
            {
                push(c);
            }
        }
    }

    /// The clause of the projection predicate `pr` (`<P as Tr<..>>::item == term`) with the parameters it speaks of
    /// replaced by `args`; `None` if its left side is no projection.
    pub(crate) fn proj_clause(&mut self, pr: Pred, args: &[u32]) -> Option<Clause> {
        let e = self.tcx.ent(pr.a);
        if e[0] != crate::consts::tk::ALIAS_PROJ {
            return None;
        }
        let mut al_stack = [0u32; 8];
        let al_heap: Vec<u32>;
        let al: &[u32] = {
            let l = self.tcx.list(e[2]);
            if l.len() <= 8 {
                al_stack[..l.len()].copy_from_slice(l);
                &al_stack[..l.len()]
            } else {
                al_heap = l.to_vec();
                &al_heap
            }
        };
        let l = if al.len() <= 8 {
            let mut sub = [0u32; 8];
            for (k, &x) in al.iter().enumerate() {
                sub[k] = self.tcx.subst(x, args);
            }
            self.tcx.intern_args_list(&sub[..al.len()])
        } else {
            let sub = self.tcx.subst_all(al, args);
            self.tcx.intern_args_list(&sub)
        };
        let term = self.tcx.subst(pr.b, args);
        Some(Clause::Proj { item: e[1], args: l, term })
    }

    /// Item bounds of the associated types of every trait clause (`<I as IntoIterator>::IntoIter: Iterator<Item = ..>`):
    /// what rustc's alias-bound candidates provide for rigid projections, elaborated transitively (bounded).
    #[allow(dead_code)]
    pub(crate) fn add_item_bounds(&mut self, clauses: &mut Vec<Clause>) {
        let mut seen = ClauseSet::from_clauses(clauses);
        self.add_item_bounds_from(clauses, &mut seen, 0);
    }

    /// `add_item_bounds` with `seen` the set of `clauses` (kept up to date), elaborating from index `start` onward
    /// (callers extending an already-elaborated base env pass `start = base_len` to skip re-elaborating `0..base_len`).
    pub(crate) fn add_item_bounds_from(&mut self, clauses: &mut Vec<Clause>, seen: &mut ClauseSet, start: usize) {
        let mut i = start;
        let mut targs_buf: Vec<u32> = Vec::new();
        while i < clauses.len() && clauses.len() < MAX_ENV_CLAUSES {
            let Clause::Trait { trait_def, args } = clauses[i] else {
                i += 1;
                continue;
            };
            i += 1;
            let Some(assoc_tys) = self.w.trait_tys.get(&trait_def) else {
                continue;
            };
            // Skip copying `args` and computing `proj_depth` for traits whose associated types carry no item bounds
            // (e.g. `Iterator::Item`, `Deref::Target`, `Add::Output`).
            if !assoc_tys
                .iter()
                .any(|&a| self.preds(a).iter().any(|pr| pr.tags & pk::TAG_BOUND != 0 && !pr.neg && pr.a != 0))
            {
                continue;
            }
            let first = self.tcx.list(args).first().copied().unwrap_or(0);
            // Cap item-bound elaboration at `MAX_BOUND_DEPTH` to avoid cyclic chains (`DInt::H -> HInt::D`).
            if self.proj_depth(first) >= MAX_BOUND_DEPTH {
                continue;
            }
            targs_buf.clear();
            targs_buf.extend_from_slice(self.tcx.list(args));
            for &a in assoc_tys {
                for &pr in self.preds(a) {
                    if pr.tags & pk::TAG_BOUND == 0 || pr.neg || pr.a == 0 {
                        continue;
                    }
                    match pr.kind {
                        pk::TRAIT => {
                            let mut el_stack = [0u32; 8];
                            let el_heap: Vec<u32>;
                            let elems: &[u32] = {
                                let l = self.tcx.list(pr.a);
                                if l.len() <= 8 {
                                    el_stack[..l.len()].copy_from_slice(l);
                                    &el_stack[..l.len()]
                                } else {
                                    el_heap = l.to_vec();
                                    &el_heap
                                }
                            };
                            let mut sub_stack = [0u32; 8];
                            let sub_heap: Vec<u32>;
                            let sub: &[u32] = if elems.len() <= 8 {
                                for (k, &e) in elems.iter().enumerate() {
                                    sub_stack[k] = self.tcx.subst(e, &targs_buf);
                                }
                                &sub_stack[..elems.len()]
                            } else {
                                sub_heap = self.tcx.subst_all(elems, &targs_buf);
                                &sub_heap
                            };
                            // Fast path: most item-bound traits (`Sized`, `Clone`, `Copy`, `Debug`, `Hash`, `Send`,
                            // `Sync`, ...) have no supertrait clauses, avoiding `elaborate`'s `Vec` allocations.
                            let has_super = self.preds(pr.b).iter().any(|sp| {
                                !sp.neg && sp.tags & pk::TAG_SUPER != 0 && (sp.kind == pk::TRAIT || sp.kind == pk::PROJ)
                            });
                            if !has_super {
                                let l = self.tcx.intern_args_list(sub);
                                seen.push(clauses, Clause::Trait { trait_def: pr.b, args: l });
                            } else {
                                for (t, a2) in self.elaborate(pr.b, sub) {
                                    let l = self.tcx.intern_args_list(&a2);
                                    seen.push(clauses, Clause::Trait { trait_def: t, args: l });
                                    // Only for a projection rooted at a type parameter (`<F as Float>::Int`): a
                                    // concrete one normalizes instead.
                                    if self.rooted_at_param(a2[0]) {
                                        self.push_super_projs(t, &a2, clauses, seen);
                                    }
                                }
                            }
                        }
                        pk::PROJ => {
                            if let Some(c) = self.proj_clause(pr, &targs_buf) {
                                seen.push(clauses, c);
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        self.normalize_env_clauses(clauses, seen);
    }

    /// Normalizes `clauses` in-place against projection-free `Clause::Proj` equalities (preserving bare `Self`
    /// projections on `args[0]` so rigid-alias clauses cannot cycle).
    fn normalize_env_clauses(&mut self, clauses: &mut Vec<Clause>, seen: &mut ClauseSet) {
        if !clauses.iter().any(|c| matches!(c, Clause::Proj { .. })) {
            return;
        }
        let fold_ty = |tcx: &mut Tcx, x: u32, projs: &FxMap<u32, u32>| {
            if tcx.arg_flags(x) & tf::HAS_PROJ != 0 {
                tcx.fold(x, &mut Replace { map: projs, mask: tf::HAS_PROJ })
            } else {
                x
            }
        };
        let fold_self = |tcx: &mut Tcx, x: u32, projs: &FxMap<u32, u32>| -> u32 {
            if tcx.arg_flags(x) & tf::HAS_PROJ == 0 {
                return x;
            }
            if x & CONST_TAG == 0 && tcx.kind(x) == tk::ALIAS_PROJ {
                let e = tcx.ent(x);
                let l = tcx.list(e[2]);
                if l.len() <= 8 {
                    let n = l.len();
                    let mut orig = [0u32; 8];
                    orig[..n].copy_from_slice(l);
                    let mut next = [0u32; 8];
                    let mut diff = false;
                    for k in 0..n {
                        next[k] = fold_ty(tcx, orig[k], projs);
                        diff |= next[k] != orig[k];
                    }
                    if diff { tcx.alias(e[1], &next[..n]) } else { x }
                } else {
                    let orig = l.to_vec();
                    let next: Vec<u32> = orig.iter().map(|&a| fold_ty(tcx, a, projs)).collect();
                    if next != orig { tcx.alias(e[1], &next) } else { x }
                }
            } else {
                fold_ty(tcx, x, projs)
            }
        };
        let fold_args = |tcx: &mut Tcx, args: u32, projs: &FxMap<u32, u32>| -> u32 {
            let l = tcx.list(args);
            if !l.iter().any(|&x| tcx.arg_flags(x) & tf::HAS_PROJ != 0) {
                return args;
            }
            if l.len() <= 8 {
                let n = l.len();
                let mut orig = [0u32; 8];
                orig[..n].copy_from_slice(l);
                let mut next = [0u32; 8];
                let mut diff = false;
                for k in 0..n {
                    next[k] = if k == 0 { fold_self(tcx, orig[k], projs) } else { fold_ty(tcx, orig[k], projs) };
                    diff |= next[k] != orig[k];
                }
                if diff { tcx.intern_args_list(&next[..n]) } else { args }
            } else {
                let orig = l.to_vec();
                let next: Vec<u32> = orig
                    .iter()
                    .enumerate()
                    .map(|(i, &x)| if i == 0 { fold_self(tcx, x, projs) } else { fold_ty(tcx, x, projs) })
                    .collect();
                if next != orig { tcx.intern_args_list(&next) } else { args }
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
                        let new_args = fold_args(&mut self.tcx, args, &projs);
                        if new_args != args {
                            *c = Clause::Trait { trait_def, args: new_args };
                            changed = true;
                        }
                    }
                    Clause::Proj { item, args, term } => {
                        let new_args = fold_args(&mut self.tcx, args, &projs);
                        let new_term = fold_ty(&mut self.tcx, term, &projs);
                        if new_args != args || new_term != term {
                            let lhs = self.tcx.mk(tk::ALIAS_PROJ, item, new_args);
                            if !contains(&self.tcx, new_term, lhs) {
                                *c = Clause::Proj { item, args: new_args, term: new_term };
                                changed = true;
                            }
                        }
                    }
                }
            }
            any_changed |= changed;
            if !changed {
                break;
            }
        }
        if any_changed {
            seen.dedup_in_place(clauses);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::Solver;
    use super::super::test_util::{WorldB, tcx};
    use super::*;
    use crate::consts::NONE;

    #[test]
    fn items_inside_bodies_do_not_extend_the_enclosing_generics() {
        let mut tcx = tcx();
        let (p0, p1) = (tcx.mk(tk::PARAM, 0, 0), tcx.mk(tk::PARAM, 1, 0));
        let (on_p0, on_p1) = (tcx.intern_list(&[p0]), tcx.intern_list(&[p1]));
        let mut wb = WorldB::new(
            &[
                (dk::MOD, NONE, 0),
                (dk::IMPL, 0, 0),
                (dk::ASSOC_FN, 1, 0),
                (dk::FN, 2, 0),
                (dk::TRAIT, 0, 0),
                (dk::TRAIT, 0, 0),
            ],
            &[0, 2, 2, 3, 1, 1],
        );
        wb.w.gen_own = vec![0, 2, 0, 3, 1, 1];
        wb.pred(1, pk::TRAIT, pk::TAG_PRED, on_p0, 4);
        wb.pred(3, pk::TRAIT, pk::TAG_PRED, on_p1, 5);
        let w = wb.build();
        assert_eq!((w.generics_parent(2), w.generics_parent(1), w.generics_parent(3)), (1, NONE, NONE));
        let mut s = Solver::new(&w, tcx);
        assert_eq!(s.env_clauses(2), vec![Clause::Trait { trait_def: 4, args: on_p0 }]);
        assert_eq!(s.env_clauses(3), vec![Clause::Trait { trait_def: 5, args: on_p1 }]);
    }

    #[test]
    fn assoc_const_inherits_trait_item_bounds() {
        let mut tcx = tcx();
        let c_sym = 42u32;
        let c_param = tcx.mk(tk::PARAM, 1, c_sym);
        let pack_self = tcx.intern_list(&[ty::SELF_PARAM, c_param]);
        let prev_proj = tcx.alias(3, &[ty::SELF_PARAM, c_param]);
        let prev_pack = tcx.intern_list(&[prev_proj, c_param]);
        let mut wb = WorldB::new(
            &[
                (dk::MOD, NONE, 0),
                (dk::TRAIT, 0, 1),
                (dk::TY_PARAM, 1, c_sym),
                (dk::ASSOC_TY, 1, 2),
                (dk::ASSOC_CONST, 1, 3),
            ],
            &[0, 2, 0, 2, 2],
        );
        wb.pred(3, pk::TRAIT, pk::TAG_BOUND, prev_pack, 1);
        let w = wb.build();
        assert_eq!(w.generics_parent(4), 1);
        let mut s = Solver::new(&w, tcx);
        let clauses = s.env_clauses(4);
        assert!(clauses.contains(&Clause::Trait { trait_def: 1, args: pack_self }));
        assert!(clauses.contains(&Clause::Trait { trait_def: 1, args: prev_pack }));
    }

    #[test]
    fn env_normalizes_clauses_through_proj_equalities() {
        let mut tcx = tcx();
        let (s_param, p_param, tr_s_param) = (tcx.mk(tk::PARAM, 0, 10), tcx.mk(tk::PARAM, 1, 11), tcx.mk(tk::PARAM, 1, 12));
        let self_ty = ty::SELF_PARAM;
        let self_list = tcx.intern_list(&[self_ty]);
        let (self_custom_ident, self_tln) = (tcx.alias(4, &[self_ty]), tcx.alias(8, &[self_ty]));
        let self_tln_bound = tcx.intern_list(&[self_tln, self_custom_ident]);
        let (self_lns, self_iter_item) = (tcx.alias(6, &[self_ty, tr_s_param]), tcx.alias(2, &[self_ty]));
        let (lns_iter_list, lns_iter_item, ref_tr_s) =
            (tcx.intern_list(&[self_lns]), tcx.alias(2, &[self_lns]), tcx.mk(tk::REF, tr_s_param, 0));
        let (p_grid_list, p_custom_ident) = (tcx.intern_list(&[p_param]), tcx.alias(4, &[p_param]));
        let (a_p, b_p) = (tcx.mk(tk::PARAM, 0, 20), tcx.mk(tk::PARAM, 1, 21));
        let (a_x, b_x) = (tcx.alias(11, &[a_p]), tcx.alias(11, &[b_p]));
        let mut wb = WorldB::new(
            &[
                (dk::MOD, NONE, 0),
                (dk::TRAIT, 0, 1),
                (dk::ASSOC_TY, 1, 2),
                (dk::TRAIT, 0, 3),
                (dk::ASSOC_TY, 3, 4),
                (dk::TRAIT, 0, 5),
                (dk::ASSOC_TY, 5, 6),
                (dk::TRAIT, 0, 7),
                (dk::ASSOC_TY, 7, 8),
                (dk::FN, 0, 9),
                (dk::TRAIT, 0, 10),
                (dk::ASSOC_TY, 10, 11),
                (dk::FN, 0, 12),
            ],
            &[0, 1, 1, 1, 1, 2, 2, 1, 1, 2, 1, 1, 2],
        );
        for (owner, kind, tags, a, b) in [
            (5, pk::TRAIT, pk::TAG_SUPER, self_list, 1),
            (5, pk::PROJ, pk::TAG_SUPER, self_iter_item, self_lns),
            (6, pk::TRAIT, pk::TAG_BOUND, lns_iter_list, 1),
            (6, pk::PROJ, pk::TAG_BOUND, lns_iter_item, ref_tr_s),
            (7, pk::TRAIT, pk::TAG_SUPER, self_list, 3),
            (8, pk::TRAIT, pk::TAG_BOUND, self_tln_bound, 5),
            (9, pk::TRAIT, pk::TAG_PRED, p_grid_list, 7),
            (9, pk::PROJ, pk::TAG_PRED, p_custom_ident, s_param),
            (12, pk::PROJ, pk::TAG_PRED, a_x, b_x),
            (12, pk::PROJ, pk::TAG_PRED, b_x, a_x),
        ] {
            wb.pred(owner, kind, tags, a, b);
        }
        let w = wb.build();
        let t1 = tcx.alias(8, &[p_param]);
        let (want_lns, want_ref_s) = (tcx.alias(6, &[t1, s_param]), tcx.mk(tk::REF, s_param, 0));

        let mut s = Solver::new(&w, tcx);
        let env = s.env_of_def(9);
        for (arg, want) in [(t1, want_lns), (want_lns, want_ref_s)] {
            let sol = s.project(2, &[arg], env);
            assert_eq!(sol.ans.status, Status::Ok);
            assert_eq!(s.term(&sol), want);
        }
        let cyc_clauses = s.env_clauses(12);
        let (a_list, b_list) = (s.tcx.intern_list(&[a_p]), s.tcx.intern_list(&[b_p]));
        assert!(cyc_clauses.contains(&Clause::Proj { item: 11, args: a_list, term: b_x }));
        assert!(cyc_clauses.contains(&Clause::Proj { item: 11, args: b_list, term: a_x }));
    }

    #[test]
    fn flatten_compat_env_stays_acyclic() {
        let mut tcx = tcx();
        let (self_ty, i_param, u_param) = (ty::SELF_PARAM, tcx.mk(tk::PARAM, 0, 1), tcx.mk(tk::PARAM, 1, 2));
        let (self_into_iter, self_into_item) = (tcx.alias(5, &[self_ty]), tcx.alias(4, &[self_ty]));
        let (self_into_iter_list, self_into_iter_item) =
            (tcx.intern_list(&[self_into_iter]), tcx.alias(2, &[self_into_iter]));
        let (i_list, u_list, i_item) = (tcx.intern_list(&[i_param]), tcx.intern_list(&[u_param]), tcx.alias(2, &[i_param]));
        let (i_item_list, i_item_into_iter, i_item_into_item, u_item) = (
            tcx.intern_list(&[i_item]),
            tcx.alias(5, &[i_item]),
            tcx.alias(4, &[i_item]),
            tcx.alias(2, &[u_param]),
        );
        let mut wb = WorldB::new(
            &[
                (dk::MOD, NONE, 0),
                (dk::TRAIT, 0, 1),
                (dk::ASSOC_TY, 1, 2),
                (dk::TRAIT, 0, 3),
                (dk::ASSOC_TY, 3, 4),
                (dk::ASSOC_TY, 3, 5),
                (dk::IMPL, 0, 6),
            ],
            &[0, 1, 1, 1, 1, 1, 2],
        );
        for (owner, kind, tags, a, b) in [
            (5, pk::TRAIT, pk::TAG_BOUND, self_into_iter_list, 1),
            (5, pk::PROJ, pk::TAG_BOUND, self_into_iter_item, self_into_item),
            (6, pk::TRAIT, pk::TAG_PRED, i_list, 1),
            (6, pk::TRAIT, pk::TAG_PRED, i_item_list, 3),
            (6, pk::PROJ, pk::TAG_PRED, i_item_into_iter, u_param),
            (6, pk::PROJ, pk::TAG_PRED, i_item_into_item, u_item),
            (6, pk::TRAIT, pk::TAG_PRED, u_list, 1),
        ] {
            wb.pred(owner, kind, tags, a, b);
        }
        let w = wb.build();
        let mut s = Solver::new(&w, tcx);
        let env = s.env_of_def(6);
        let u_sol = s.project(2, &[u_param], env);
        assert_eq!((u_sol.ans.status, s.term(&u_sol)), (Status::Rigid, u_item));
        let item_sol = s.project(4, &[i_item], env);
        assert_eq!((item_sol.ans.status, s.term(&item_sol)), (Status::Ok, u_item));
    }

    #[test]
    fn large_trait_item_bounds_do_not_truncate_second_clause() {
        // Reproduces `rustc_type_ir::Interner` (45+ associated types with 16+ bounds each = > 600 clauses) followed
        // by a second `T: IntoIterator` where-clause: `<<T as IntoIterator>::IntoIter as Iterator>::Item` must still
        // elaborate instead of truncating at the old 600-clause cap.
        let mut tcx = tcx();
        let (self_ty, i_param, t_param) = (ty::SELF_PARAM, tcx.mk(tk::PARAM, 0, 1), tcx.mk(tk::PARAM, 1, 2));
        // Defs: 0 mod, 1 Iterator, 2 Iterator::Item, 3 IntoIterator, 4 IntoIterator::Item, 5 IntoIterator::IntoIter,
        // 6 BigInterner, 7..23 16 marker traits, 23..63 40 assoc types of BigInterner, 63 fn_item.
        let mut defs = vec![
            (dk::MOD, NONE, 0),
            (dk::TRAIT, 0, 1),
            (dk::ASSOC_TY, 1, 2),
            (dk::TRAIT, 0, 3),
            (dk::ASSOC_TY, 3, 4),
            (dk::ASSOC_TY, 3, 5),
            (dk::TRAIT, 0, 6),
        ];
        let mut gens = vec![0, 1, 1, 1, 1, 1, 1];
        let first_marker = defs.len() as u32;
        for m in 0..16u32 {
            defs.push((dk::TRAIT, 0, 100 + m));
            gens.push(1);
        }
        let first_assoc = defs.len() as u32;
        for a in 0..40u32 {
            defs.push((dk::ASSOC_TY, 6, 200 + a));
            gens.push(1);
        }
        let fn_def = defs.len() as u32;
        defs.push((dk::FN, 0, 300));
        gens.push(2);

        let mut wb = WorldB::new(&defs, &gens);
        // IntoIterator::IntoIter: Iterator<Item = Self::Item>
        let self_into_iter = tcx.alias(5, &[self_ty]);
        let self_into_item = tcx.alias(4, &[self_ty]);
        let self_into_iter_list = tcx.intern_list(&[self_into_iter]);
        let self_into_iter_item = tcx.alias(2, &[self_into_iter]);
        wb.pred(5, pk::TRAIT, pk::TAG_BOUND, self_into_iter_list, 1);
        wb.pred(5, pk::PROJ, pk::TAG_BOUND, self_into_iter_item, self_into_item);
        // 40 associated types * 16 bounds = 640 clauses from `I: BigInterner` alone.
        for a in 0..40u32 {
            let assoc_def = first_assoc + a;
            let self_assoc = tcx.alias(assoc_def, &[self_ty]);
            let self_assoc_list = tcx.intern_list(&[self_assoc]);
            for m in 0..16u32 {
                wb.pred(assoc_def, pk::TRAIT, pk::TAG_BOUND, self_assoc_list, first_marker + m);
            }
        }
        // fn<I: BigInterner, T: IntoIterator>()
        let i_list = tcx.intern_list(&[i_param]);
        let t_list = tcx.intern_list(&[t_param]);
        wb.pred(fn_def, pk::TRAIT, pk::TAG_PRED, i_list, 6);
        wb.pred(fn_def, pk::TRAIT, pk::TAG_PRED, t_list, 3);
        let w = wb.build();

        let t_into_iter = tcx.alias(5, &[t_param]);
        let t_into_item = tcx.alias(4, &[t_param]);
        let mut s = Solver::new(&w, tcx);
        let env = s.env_of_def(fn_def);
        let sol = s.project(2, &[t_into_iter], env);
        assert_eq!(sol.ans.status, Status::Ok);
        assert_eq!(s.term(&sol), t_into_item);
    }

    #[test]
    fn clause_set_inline_spill_and_dedup_preserve_insertion_order() {
        let mut clauses = Vec::new();
        let mut seen = ClauseSet::default();
        for i in 0..20u32 {
            let c = Clause::Trait { trait_def: i % 15, args: 100 + (i % 15) };
            seen.push(&mut clauses, c);
        }
        assert_eq!(clauses.len(), 15);
        for (idx, c) in clauses.iter().enumerate() {
            assert_eq!(*c, Clause::Trait { trait_def: idx as u32, args: 100 + idx as u32 });
        }
        // Small inline dedup_in_place without HashMap allocation.
        let mut small = vec![
            Clause::Trait { trait_def: 3, args: 1 },
            Clause::Trait { trait_def: 1, args: 2 },
            Clause::Trait { trait_def: 3, args: 1 },
            Clause::Trait { trait_def: 2, args: 3 },
        ];
        let mut small_seen = ClauseSet::default();
        small_seen.dedup_in_place(&mut small);
        assert_eq!(
            small,
            vec![
                Clause::Trait { trait_def: 3, args: 1 },
                Clause::Trait { trait_def: 1, args: 2 },
                Clause::Trait { trait_def: 2, args: 3 },
            ]
        );
    }
}
