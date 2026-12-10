//! Lowering: typed bodies straight to codegen IR per instance (`docs/LOWER.md`), CPU-only, milestone M1.
//!
//! * `cx`: global state (layouts, instance table, worklist, rodata).
//! * `ty`: type queries over the solver's interner (substitution, normalization, layout classes, drop needs).
//! * `fx`: per-function state (frame, places, loads and stores, scopes and drop flags).
//! * `expr*`, `pat`, `call`, `closure`, `drop`, `dynobj`: the lowering of the typed tree.
//! * `caller`, `panic`: `#[track_caller]` locations and the panics of checks (real `core::panicking`, into the
//!   program's `#[panic_handler]`).

pub mod abi;
pub mod adt;
pub mod aggr;
pub mod call;
pub mod caller;
pub mod ceval;
pub mod closure;
pub mod cx;
pub mod drop;
pub mod dynobj;
pub mod expr;
pub mod expr_cast;
pub mod expr_ctl;
pub mod expr_ops;
pub mod fmt;
pub mod fx;
pub mod inst;
pub mod interp;
pub mod intrinsics;
pub mod intrinsics_bits;
pub mod item;
pub mod panic;
pub mod pat;
pub mod pat_bind;
pub mod place;
pub mod place_expr;
pub mod simd;
pub mod stmt;
pub mod ty;
pub mod wide;

pub use inst::{Env, Stats, lower_program};

pub type R<T> = Result<T, String>;
