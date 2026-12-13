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
pub mod probe;
mod resolve;
pub mod solver;
pub mod span;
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
