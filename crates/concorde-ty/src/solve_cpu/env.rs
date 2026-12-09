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
            d = self.w.parent(d);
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
        self.add_env(clauses)
    }
}
