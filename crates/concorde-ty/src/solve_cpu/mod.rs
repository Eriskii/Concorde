//! T3: the CPU trait solver (`docs/TYPES.md`, "T3: trait solver"; `FORMAT.md`, "T3: the CPU solver").
//!
//! ```text
//! World::build(&dump)                       tables from T1/T2 (per-def facts, predicate rows, impl records)
//! Tcx::from_view(..)                        mutable CPU copy of the GPU interner (ids stay valid)
//! Solver::new(&world, tcx)                  goal cache, work queue, stats
//! solver.select / eval / project / normalize   root goals over canonicalized inference variables;
//!                                           `Solution { ans, vars }`, `solver.bindings(&sol)` = variables bound
//! solver.resolve_instance(item, args, env)  codegen: (trait method, concrete args) -> impl method or default
//! ```
mod assemble;
mod builtin;
pub mod consts;
mod env;
pub mod fold;
pub mod goal;
mod opaque;
pub mod oracle;
mod resolve;
mod shared_cache;
pub mod solver;
mod stats;
mod step_cand;
mod step_proj;
mod step_trait;
pub mod tcx;
pub mod unify;
pub mod world;
mod world_build;

pub use assemble::simp_of;
pub use goal::{Answer, CandKind, Clause, Status, Why};
pub use resolve::Instance;
pub use solver::{Config, EnvTable, Owned, Solution, Solver};
pub use stats::{Stats, overflow_counts};
pub use tcx::Tcx;
pub use world::World;

#[cfg(test)]
pub(crate) mod test_util {
    use super::assemble::simp_of;
    use super::tcx::Tcx;
    use super::world::{DefInfo, ImplRec, Pred, World};
    use crate::consts::{EMPTY_LIST, NONE, tf, tk, ty};
    use crate::interner::TyView;
    use concorde_resolve::consts::dk;

    pub fn tcx() -> Tcx {
        let mut ents = [[0u32; 4]; ty::N_PRESEEDED as usize];
        for i in 0..6u32 {
            ents[(ty::UINT0 + i) as usize] = [tk::UINT, i, 0, 0];
            ents[(ty::INT0 + i) as usize] = [tk::INT, i, 0, 0];
        }
        for i in 1..3u32 {
            ents[(ty::FLOAT0 + i) as usize] = [tk::FLOAT, i, 0, 0];
        }
        ents[ty::UNIT as usize] = [tk::TUPLE, EMPTY_LIST, 0, 0];
        ents[ty::SELF_PARAM as usize] = [tk::PARAM, 0, 0, tf::HAS_PARAM];
        Tcx::from_view(TyView { ents: &ents, pool: &[0], n_types: ents.len() }, 1)
    }

    pub fn def(kind: u32, parent: u32, name: u32) -> DefInfo {
        DefInfo { kind, parent, name, ..Default::default() }
    }

    pub fn imp(tcx: &Tcx, def: u32, trait_def: u32, self_ty: u32, tref: u32, flags: u32) -> ImplRec {
        ImplRec { def, trait_def, self_ty, flags, simp: simp_of(tcx, self_ty), tref, node: 0, reservation: false }
    }

    /// Concise builder for synthetic solver `World`s in unit tests; computes `pred_first`/`pred_count`, `tent`,
    /// `tseg`, `impl_trait`, `spec_parent` and `lang_def` automatically.
    pub struct WorldB {
        pub w: World,
        preds_by_def: Vec<Vec<Pred>>,
    }

    impl WorldB {
        pub fn new(defs: &[(u32, u32, u32)], gen_total: &[u32]) -> Self {
            let n = defs.len();
            let w = World {
                defs: defs.iter().map(|&(k, p, nm)| def(k, p, nm)).collect(),
                gen_total: gen_total.to_vec(),
                gen_own: vec![0; n],
                ty_of: vec![0; n],
                lang: vec![0; n],
                dflags: vec![0; n],
                pred_first: vec![0; n],
                pred_count: vec![0; n],
                impl_trait: vec![NONE; n],
                tseg: vec![[NONE; 3]; n],
                ..Default::default()
            };
            WorldB { w, preds_by_def: vec![Vec::new(); n] }
        }

        pub fn lang(&mut self, id: u32, lk: u32) {
            self.w.lang[id as usize] = lk as u8;
            self.w.lang_def[lk as usize - 1] = id;
        }

        pub fn pred(&mut self, owner: u32, kind: u32, tags: u32, a: u32, b: u32) {
            self.preds_by_def[owner as usize].push(Pred { kind, tags, neg: false, a, b });
        }

        pub fn imp(&mut self, im: ImplRec) {
            self.w.impl_trait[im.def as usize] = im.trait_def;
            self.w.impls.push(im);
        }

        pub fn build(mut self) -> World {
            let n = self.w.defs.len();
            for (d, ps) in self.preds_by_def.into_iter().enumerate() {
                self.w.pred_first[d] = self.w.preds.len() as u32;
                self.w.pred_count[d] = ps.len() as u32;
                self.w.preds.extend(ps);
            }
            let mut tent: Vec<[u32; 3]> =
                self.w.impls.iter().enumerate().map(|(i, im)| [im.trait_def, im.simp, i as u32]).collect();
            tent.sort_unstable();
            for (j, &[tr, sp, _]) in tent.iter().enumerate() {
                if (tr as usize) < n {
                    let s = &mut self.w.tseg[tr as usize];
                    if s[0] == NONE {
                        s[0] = j as u32;
                    }
                    if sp == u32::MAX && s[1] == NONE {
                        s[1] = j as u32;
                    }
                    s[2] = j as u32 + 1;
                }
            }
            self.w.tent = tent;
            self.w.spec_parent = vec![NONE; self.w.impls.len()];
            // Populate `trait_tys` / `trait_params` / `fields` from parent links if not manually overridden.
            for (id, d) in self.w.defs.iter().enumerate() {
                if d.parent == NONE {
                    continue;
                }
                let pk = self.w.defs[d.parent as usize].kind;
                match d.kind {
                    dk::ASSOC_TY if pk == dk::TRAIT => self.w.trait_tys.entry(d.parent).or_default().push(id as u32),
                    dk::TY_PARAM | dk::CONST_PARAM if pk == dk::TRAIT => {
                        self.w.trait_params.entry(d.parent).or_default().push(id as u32)
                    }
                    dk::FIELD if matches!(pk, dk::STRUCT | dk::UNION | dk::VARIANT) => {
                        self.w.fields.entry(d.parent).or_default().push(id as u32)
                    }
                    dk::VARIANT if pk == dk::ENUM => self.w.fields.entry(d.parent).or_default().push(id as u32),
                    _ => {}
                }
            }
            self.w
        }
    }
}
