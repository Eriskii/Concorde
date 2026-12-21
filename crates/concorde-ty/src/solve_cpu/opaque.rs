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
        ops.dedup();
        let mut base = env;
        let has_infer = elems.iter().any(|&e| self.tcx.arg_flags(e) & tf::HAS_INFER != 0);
        if let Some((b, existing)) = self.opaque_env_base.get(&env) {
            if !has_infer {
                if ops == *existing {
                    return env;
                }
                base = *b;
            } else {
                if ops.iter().all(|o| existing.binary_search(o).is_ok()) {
                    return env;
                }
                base = *b;
                ops.extend_from_slice(existing);
                ops.sort_unstable();
                ops.dedup();
            }
        }
        let open = ops.iter().any(|&o| self.tcx.flags(o) & tf::HAS_INFER != 0);
        let key = (base, self.tcx.intern_list(&ops));
        if let Some(&e) = self.opaque_envs.get(&key) {
            return e;
        }
        let mut clauses = super::solver::env_clauses(self.table.envs, &self.envs, base).to_vec();
        let push = |clauses: &mut Vec<Clause>, c: Clause| {
            if !clauses.contains(&c) {
                clauses.push(c);
            }
        };
        for &o in &ops {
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
            self.open_envs.insert(id, base);
        } else {
            self.opaque_env_base.insert(id, (base, ops));
        }
        id
    }

    /// The env of a child goal whose arguments `canon` were canonicalized anew under a goal of env `env`:
    /// - Extends `env` when `env` is an open-opaque env or `canon` introduces an opaque type (e.g. a struct field
    ///   holding a TAIT like `ErasedData<impl Copy>` discovered during auto-trait traversal).
    /// - Strips a concrete opaque-extended env back to its `base` when `canon` is closed and opaque-free
    ///   (`HAS_OPAQUE == 0 && HAS_INFER == 0`), so shared types (`Ty<'tcx>`, `Lock`, `Mutex`, `Global`, ...) hit
    ///   the base-env goal cache instead of re-solving once per distinct opaque type.
    pub(crate) fn child_env(&mut self, env: u32, canon: &[u32]) -> u32 {
        let mut flags = 0u32;
        for &e in canon {
            flags |= self.tcx.arg_flags(e);
        }
        if flags & tf::HAS_OPAQUE != 0 || self.open_envs.contains_key(&env) {
            self.env_with_opaques(env, canon)
        } else if flags & tf::HAS_INFER == 0
            && let Some(&(base, _)) = self.opaque_env_base.get(&env)
        {
            base
        } else {
            env
        }
    }
}
