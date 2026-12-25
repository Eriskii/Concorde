//! Opaque types (`impl Trait` in return position): outside the defining body a value of type `{opaque D<args>}` is
//! known only through the bounds recorded as predicate rows of the opaque's def. A root goal that mentions opaque types
//! runs in an environment extended with those bounds (substituted with the opaque's arguments, elaborated with
//! supertraits and item bounds), which makes them where-clause candidates exactly like rustc's alias bounds.

use super::env::ClauseSet;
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
        let key = (base, self.tcx.intern_args_list(&ops));
        if let Some(&e) = self.opaque_envs.get(&key) {
            return e;
        }
        let base_elaborated = self.env_is_elaborated(base);
        let base_slice = super::solver::env_clauses(self.table.envs, &self.envs, base);
        let base_len = base_slice.len();
        let mut clauses = Vec::with_capacity(base_len + ops.len() * 4);
        clauses.extend_from_slice(base_slice);
        let mut seen = ClauseSet::from_clauses(&clauses);
        for &o in &ops {
            let e = self.tcx.ent(o);
            let mut args_stack = [0u32; 8];
            let args_heap: Vec<u32>;
            let args: &[u32] = {
                let l = self.tcx.list(e[2]);
                if l.len() <= 8 {
                    args_stack[..l.len()].copy_from_slice(l);
                    &args_stack[..l.len()]
                } else {
                    args_heap = l.to_vec();
                    &args_heap
                }
            };
            for &pr in self.preds(e[1]) {
                if pr.neg || pr.a == 0 {
                    continue;
                }
                match pr.kind {
                    pk::TRAIT => {
                        let mut el_stack = [0u32; 8];
                        let el_heap: Vec<u32>;
                        let el: &[u32] = {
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
                        let sub: &[u32] = if el.len() <= 8 {
                            for (k, &x) in el.iter().enumerate() {
                                sub_stack[k] = self.tcx.subst(x, args);
                            }
                            &sub_stack[..el.len()]
                        } else {
                            sub_heap = self.tcx.subst_all(el, args);
                            &sub_heap
                        };
                        let has_super = self.preds(pr.b).iter().any(|sp| {
                            !sp.neg && sp.tags & pk::TAG_SUPER != 0 && (sp.kind == pk::TRAIT || sp.kind == pk::PROJ)
                        });
                        if !has_super {
                            let l = self.tcx.intern_args_list(sub);
                            seen.push(&mut clauses, Clause::Trait { trait_def: pr.b, args: l });
                        } else {
                            for (t, a2) in self.elaborate(pr.b, sub) {
                                let l = self.tcx.intern_args_list(&a2);
                                seen.push(&mut clauses, Clause::Trait { trait_def: t, args: l });
                                // Supertrait projection bindings (`-> &impl ByteSlice` where `ByteSlice: Deref<Target = [u8]>`).
                                self.push_super_projs(t, &a2, &mut clauses, &mut seen);
                            }
                        }
                    }
                    pk::PROJ => {
                        if let Some(c) = self.proj_clause(pr, args) {
                            seen.push(&mut clauses, c);
                        }
                    }
                    _ => {}
                }
            }
        }
        // If `base` is already elaborated and the opaque types added zero new clauses, reuse `base` directly!
        if base_elaborated && clauses.len() == base_len {
            self.opaque_envs.insert(key, base);
            return base;
        }
        let start = if base_elaborated { base_len } else { 0 };
        self.add_item_bounds_from(&mut clauses, &mut seen, start);
        let id = self.add_elaborated_env(clauses);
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
    #[inline]
    pub(crate) fn child_env(&mut self, env: u32, canon: &[u32]) -> u32 {
        let mut flags = 0u32;
        for &e in canon {
            flags |= self.tcx.arg_flags(e);
        }
        let is_local_env = (env as usize) > self.table.envs.len();
        if flags & tf::HAS_OPAQUE != 0 || (is_local_env && !self.open_envs.is_empty() && self.open_envs.contains_key(&env))
        {
            self.env_with_opaques(env, canon)
        } else if flags & tf::HAS_INFER == 0
            && is_local_env
            && !self.opaque_env_base.is_empty()
            && let Some(&(base, _)) = self.opaque_env_base.get(&env)
        {
            base
        } else {
            env
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::Solver;
    use super::super::goal::Status;
    use super::super::test_util::{WorldB, tcx};
    use crate::consts::{NONE, pk, tk, ty};
    use concorde_resolve::consts::dk;

    #[test]
    fn env_with_opaques_reuses_elaborated_base_when_empty_and_elaborates_new_opaque_bounds() {
        let mut tcx = tcx();
        let u8_ty = ty::UINT0;
        let self_ty = ty::SELF_PARAM;
        let opaque_empty = tcx.mk_list_ty(tk::ALIAS_OPAQUE, 4, &[]);
        let opaque_iter = tcx.mk_list_ty(tk::ALIAS_OPAQUE, 5, &[]);
        let op_iter_list = tcx.intern_list(&[opaque_iter]);
        let self_item = tcx.alias(2, &[self_ty]);
        let self_item_list = tcx.intern_list(&[self_item]);
        let op_item = tcx.alias(2, &[opaque_iter]);
        let mut wb = WorldB::new(
            &[
                (dk::MOD, NONE, 0),
                (dk::TRAIT, 0, 1),    // 1: Iterator
                (dk::ASSOC_TY, 1, 2), // 2: Iterator::Item: Marker
                (dk::TRAIT, 0, 3),    // 3: Marker
                (dk::TY_ALIAS, 0, 4), // 4: opaque with no bounds
                (dk::TY_ALIAS, 0, 5), // 5: opaque: Iterator<Item = u8>
                (dk::FN, 0, 6),       // 6: base fn
            ],
            &[0, 1, 1, 1, 0, 0, 0],
        );
        wb.pred(2, pk::TRAIT, pk::TAG_BOUND, self_item_list, 3);
        wb.pred(5, pk::TRAIT, pk::TAG_BOUND, op_iter_list, 1);
        wb.pred(5, pk::PROJ, pk::TAG_BOUND, op_item, u8_ty);
        let w = wb.build();

        let mut s = Solver::new(&w, tcx);
        let base_env = s.env_of_def(6);
        // Opaque with no bounds reuses `base_env` directly without allocating a duplicate env.
        let envs_before = s.envs.len();
        assert_eq!(s.env_with_opaques(base_env, &[opaque_empty]), base_env);
        assert_eq!(s.envs.len(), envs_before);
        // Opaque with `Iterator<Item = u8>` elaborates item bound (`<opaque as Iterator>::Item: Marker`) and projects `Item = u8`.
        let ext_env = s.env_with_opaques(base_env, &[opaque_iter]);
        assert_ne!(ext_env, base_env);
        assert_eq!(s.eval(3, &[op_item], ext_env).ans.status, Status::Ok);
        let proj = s.project(2, &[opaque_iter], ext_env);
        assert_eq!((proj.ans.status, s.term(&proj)), (Status::Ok, u8_ty));
    }
}
