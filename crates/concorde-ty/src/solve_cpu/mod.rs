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
    use super::world::{DefInfo, ImplRec};
    use crate::consts::{EMPTY_LIST, tf, tk, ty};
    use crate::interner::TyView;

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
}
