//! Param envs from predicate rows: the where-clauses of a def and its parents, plus `Self: Trait` inside a trait,
//! elaborated with supertraits.

use super::goal::*;
use super::solver::Solver;
use crate::consts::{pk, ty};
use concorde_resolve::consts::dk;

impl Solver<'_> {
    /// The param env of `def`: its own and its parents' where-clauses and bounds, elaborated.
    pub fn env_of_def(&mut self, def: u32) -> u32 {
        if let Some(&e) = self.def_envs.get(&def) {
            return e;
        }
        let e = self.build_env_of_def(def);
        self.def_envs.insert(def, e);
        e
    }

    fn build_env_of_def(&mut self, def: u32) -> u32 {
        let mut chain = Vec::new();
        let mut d = def;
        while d != crate::consts::NONE && chain.len() < 8 {
            chain.push(d);
            d = self.w.generics_parent(d);
        }
        let mut clauses: Vec<Clause> = Vec::new();
        let push = |c: Clause, v: &mut Vec<Clause>| {
            if !v.contains(&c) {
                v.push(c)
            }
        };
        for &d in chain.iter().rev() {
            if self.w.kind(d) == dk::TRAIT {
                // `Self: Trait<identity args>`
                let n = self.w.gen_total[d as usize];
                let ident: Vec<u32> = (0..n).map(|i| self.tcx.mk(crate::consts::tk::PARAM, i, 0)).collect();
                let mut ident = ident;
                if !ident.is_empty() {
                    ident[0] = ty::SELF_PARAM;
                }
                for (t, a) in self.elaborate(d, &ident) {
                    let l = self.tcx.intern_list(&a);
                    push(Clause::Trait { trait_def: t, args: l }, &mut clauses);
                }
            }
            for pr in self.w.preds_of(d).to_vec() {
                if pr.tags & (pk::TAG_PRED | pk::TAG_BOUND) == 0 || pr.neg {
                    continue;
                }
                match pr.kind {
                    pk::TRAIT if pr.a != 0 => {
                        let a = self.tcx.list(pr.a).to_vec();
                        for (t, a2) in self.elaborate(pr.b, &a) {
                            let l = self.tcx.intern_list(&a2);
                            push(Clause::Trait { trait_def: t, args: l }, &mut clauses);
                        }
                    }
                    pk::PROJ => {
                        let e = self.tcx.ent(pr.a);
                        if e[0] == crate::consts::tk::ALIAS_PROJ {
                            push(Clause::Proj { item: e[1], args: e[2], term: pr.b }, &mut clauses);
                        }
                    }
                    _ => {}
                }
            }
        }
        self.add_item_bounds(&mut clauses);
        self.add_env(clauses)
    }

    /// Item bounds of the associated types of every trait clause (`<I as IntoIterator>::IntoIter: Iterator<Item = ..>`):
    /// what rustc's alias-bound candidates provide for rigid projections, elaborated transitively (bounded).
    pub(crate) fn add_item_bounds(&mut self, clauses: &mut Vec<Clause>) {
        let mut i = 0;
        while i < clauses.len() && clauses.len() < 600 {
            let Clause::Trait { trait_def, args } = clauses[i] else {
                i += 1;
                continue;
            };
            i += 1;
            let targs = self.tcx.list(args).to_vec();
            for a in self.w.trait_tys.get(&trait_def).cloned().unwrap_or_default() {
                for pr in self.w.preds_of(a).to_vec() {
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
                                if !clauses.contains(&c) {
                                    clauses.push(c);
                                }
                            }
                        }
                        pk::PROJ => {
                            let e = self.tcx.ent(pr.a);
                            if e[0] == crate::consts::tk::ALIAS_PROJ {
                                let al = self.tcx.list(e[2]).to_vec();
                                let sub = self.tcx.subst_all(&al, &targs);
                                let l = self.tcx.intern_list(&sub);
                                let term = self.tcx.subst(pr.b, &targs);
                                let c = Clause::Proj { item: e[1], args: l, term };
                                if !clauses.contains(&c) {
                                    clauses.push(c);
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }
}
