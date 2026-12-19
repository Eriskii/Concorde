//! Opaque types (`impl Trait` in return position): outside the defining body a value of type `{opaque D<args>}` is
//! known only through the bounds recorded as predicate rows of the opaque's def. A root goal that mentions opaque types
//! runs in an environment extended with those bounds (substituted with the opaque's arguments, elaborated with
//! supertraits and item bounds), which makes them where-clause candidates exactly like rustc's alias bounds.

use super::goal::*;
use super::solver::Solver;
use crate::consts::{pk, tf, tk};

impl Solver<'_> {
    /// `env` extended with the bounds of the opaque types in `elems`, a goal's canonical arguments. An env made for
    /// another goal's opaque types with variables (`open_envs`) is replaced, not extended: its clauses are in that
    /// goal's variable numbering.
    pub(crate) fn env_with_opaques(&mut self, env: u32, elems: &[u32]) -> u32 {
        let env = if self.open_envs.is_empty() { env } else { self.open_envs.get(&env).copied().unwrap_or(env) };
        if elems.iter().all(|&e| self.tcx.arg_flags(e) & tf::HAS_OPAQUE == 0) {
            return env;
        }
        let mut ops: Vec<u32> = vec![];
        let mut seen = 0u32;
        self.tcx.visit_nodes(elems, tf::HAS_OPAQUE, |tcx, x| {
            seen += 1;
            if seen > 4096 {
                return true;
            }
            if tcx.kind(x) == tk::ALIAS_OPAQUE {
                ops.push(x);
            }
            false
        });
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
        let push = |clauses: &mut Vec<Clause>, c: Clause| {
            if !clauses.contains(&c) {
                clauses.push(c);
            }
        };
        for o in ops {
            let e = self.tcx.ent(o);
            let args = self.tcx.list(e[2]).to_vec();
            for &pr in self.preds(e[1]) {
                if pr.neg || pr.a == 0 {
                    continue;
                }
                match pr.kind {
                    pk::TRAIT => {
                        let el = self.tcx.list(pr.a).to_vec();
                        let sub = self.tcx.subst_all(&el, &args);
                        for (t, a2) in self.elaborate(pr.b, &sub) {
                            let l = self.tcx.intern_list(&a2);
                            push(&mut clauses, Clause::Trait { trait_def: t, args: l });
                            // Supertrait projection bindings (`-> &impl ByteSlice` where `ByteSlice: Deref<Target = [u8]>`).
                            for c in self.super_projs(t, &a2) {
                                push(&mut clauses, c);
                            }
                        }
                    }
                    pk::PROJ => {
                        if let Some(c) = self.proj_clause(pr, &args) {
                            push(&mut clauses, c);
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
