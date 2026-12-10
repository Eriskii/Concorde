//! Lowering: typed bodies straight to codegen IR per instance (`docs/LOWER.md`), CPU-only, milestone M1.
//!
//! * `worklist`: the driver (roots, mono collection, trap stubs for what fails to lower); `shards` runs phase B on
//!   several threads and `merge` joins their modules.
//! * `cx`: global state (layouts, instance table, worklist, rodata).
//! * `ty`: type queries over the solver's interner (substitution, normalization, layout classes, drop needs).
//! * `fx`: per-function state (frame, places, loads and stores, scopes and drop flags).
//! * `expr*`, `pat`, `call`, `closure`, `drop`, `dynobj`, `panic`: the lowering of the typed tree.
//!
//! Panics (M1 temporary mode): every panic path (overflow, bounds, division, `core::panicking::*`, diverging core fns)
//! calls the program's `#[panic_handler]` with a zeroed `PanicInfo` and then traps. `LOWER.md` phase 1 replaces this.

pub mod abi;
pub mod adt;
pub mod aggr;
pub mod call;
pub mod canon;
pub mod closure;
pub mod cx;
pub mod drop;
pub mod dynobj;
pub mod expr;
pub mod expr_cast;
pub mod expr_ctl;
pub mod expr_ops;
pub mod fx;
pub mod inst;
pub mod intrinsics;
pub mod intrinsics_bits;
pub mod item;
pub mod merge;
pub mod panic;
pub mod pat;
pub mod pat_bind;
pub mod place;
pub mod place_expr;
pub mod shards;
pub mod stmt;
pub mod ty;
pub mod worklist;

pub use inst::Env;
pub use worklist::{Opts, Stats, Stub, class, lower_all};

pub type R<T> = Result<T, String>;
