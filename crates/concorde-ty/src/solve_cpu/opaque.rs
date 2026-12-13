//! Opaque types (`impl Trait` in return position): outside the defining body a value of type `{opaque D<args>}` is
//! known only through the bounds recorded as predicate rows of the opaque's def. A root goal that mentions opaque types
//! runs in an environment extended with those bounds (substituted with the opaque's arguments, elaborated with
//! supertraits and item bounds), which makes them where-clause candidates exactly like rustc's alias bounds.

use super::goal::*;
use super::solver::Solver;
use crate::consts::{CONST_TAG, UNSET, pk, tf, tk};

impl Solver<'_> {
    /// `env` extended with the bounds of the opaque types in `elems`, a goal's canonical arguments. An env made for
    /// another goal's opaque types with variables (`open_envs`) is replaced, not extended: its clauses are in that
    /// goal's variable numbering.
    pub(crate) fn env_with_opaques(&mut self, env: u32, elems: &[u32]) -> u32 {
        let env = self.open_envs.get(&env).copied().unwrap_or(env);
        if elems.iter().all(|&e| self.tcx.arg_flags(e) & tf::HAS_OPAQUE == 0) {
            return env;
        }
        let mut ops: Vec<u32> = vec![];
        let mut stack: Vec<u32> = elems.to_vec();
        let mut kids = vec![];
        let mut seen = 0;
        while let Some(x) = stack.pop() {
            seen += 1;
            if x == UNSET || x == 0 || x & CONST_TAG != 0 || self.tcx.flags(x) & tf::HAS_OPAQUE == 0 || seen > 4096 {
                continue;
            }
            if self.tcx.kind(x) == tk::ALIAS_OPAQUE && !ops.contains(&x) {
                ops.push(x);
            }
            kids.clear();
            self.tcx.kids(x, &mut kids);
            stack.extend(kids.iter().copied());
        }
        if ops.is_empty() {
            return env;
        }
        ops.sort_unstable();
        let open = ops.iter().any(|&o| self.tcx.flags(o) & tf::HAS_INFER != 0);
        let key = (env, self.tcx.intern_list(&ops));
        if let Some(&e) = self.opaque_envs.get(&key) {
            return e;
        }
        let mut clauses = super::solver::env_clauses(self.table.envs, &self.envs, env).to_vec();
        for o in ops {
            let e = self.tcx.ent(o);
            let args = self.tcx.list(e[2]).to_vec();
            for pr in self.w.preds_of(e[1]).to_vec() {
                if pr.neg || pr.a == 0 {
                    continue;
                }
                match pr.kind {
                    pk::TRAIT => {
                        let el = self.tcx.list(pr.a).to_vec();
                        let sub = self.tcx.subst_all(&el, &args);
                        for (t, a2) in self.elaborate(pr.b, &sub) {
                            let l = self.tcx.intern_list(&a2);
                            let c = Clause::Trait { trait_def: t, args: l };
                            if !clauses.contains(&c) {
                                clauses.push(c);
                            }
                            // The bindings of the supertrait bounds, as for a where-clause (`env.rs`): `-> &impl
                            // ByteSlice` with `trait ByteSlice: Deref<Target = [u8]>` derefs to `[u8]` (zerocopy).
                            for c in self.super_projs(t, &a2) {
                                if !clauses.contains(&c) {
                                    clauses.push(c);
                                }
                            }
                        }
                    }
                    pk::PROJ => {
                        let al = self.tcx.ent(pr.a);
                        if al[0] == tk::ALIAS_PROJ {
                            let el = self.tcx.list(al[2]).to_vec();
                            let sub = self.tcx.subst_all(&el, &args);
                            let l = self.tcx.intern_list(&sub);
                            let term = self.tcx.subst(pr.b, &args);
                            let c = Clause::Proj { item: al[1], args: l, term };
                            if !clauses.contains(&c) {
                                clauses.push(c);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        self.add_item_bounds(&mut clauses);
        let id = self.add_env(clauses);
        self.opaque_envs.insert(key, id);
        if open {
            self.open_envs.insert(id, env);
        }
        id
    }

    /// The env of a child goal whose arguments `canon` were canonicalized anew under a goal of env `env`: `env`
    /// itself, unless it holds the bounds of opaque types over that goal's variables (then those of `canon`'s).
    pub(crate) fn child_env(&mut self, env: u32, canon: &[u32]) -> u32 {
        if self.open_envs.contains_key(&env) { self.env_with_opaques(env, canon) } else { env }
    }
}
