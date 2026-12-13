//! Lowering: typed bodies straight to codegen IR per instance (`docs/LOWER.md`), CPU-only, milestone M1.
//!
//! * `worklist`: the driver (roots, mono collection, trap stubs for what fails to lower); `shards` runs phase B on
//!   several threads and `merge` joins their modules.
//! * `cx`: global state (layouts, instance table, worklist, rodata).
//! * `ty`: type queries over the solver's interner (substitution, normalization, layout classes, drop needs).
//! * `fx`: per-function state (frame, places, loads and stores, scopes and drop flags).
//! * `expr*`, `pat`, `call`, `closure`, `drop`, `dynobj`: the lowering of the typed tree.
//! * `llvm`, `arch_table`: core_arch's LLVM intrinsics as the machine code rustc emits for them.
//! * `caller`, `panic`: `#[track_caller]` locations and the panics of checks (real `core::panicking`, into the
//!   program's `#[panic_handler]`).

pub mod abi;
pub mod adt;
pub mod aggr;
pub mod ahead;
pub mod arch_table;
pub mod async_drop;
pub mod cabi;
pub mod call;
pub mod caller;
pub mod canon;
pub mod ceval;
pub mod closure;
pub mod colour;
pub mod coro;
pub mod coro_live;
pub mod cx;
pub mod drop;
pub mod dynobj;
pub mod eii;
pub mod expr;
pub mod expr_cast;
pub mod expr_ctl;
pub mod expr_ops;
pub mod flat;
pub mod fmt;
pub mod fx;
pub mod half;
pub mod init_check;
pub mod inst;
pub mod interp;
pub mod intrinsics;
pub mod intrinsics_bits;
pub mod item;
pub mod llvm;
pub mod mangle;
pub mod merge;
pub mod merge_data;
pub mod moves;
pub mod nodes;
pub mod offset_of;
pub mod panic;
pub mod pat;
pub mod pat_bind;
pub mod place;
pub mod place_expr;
pub mod prior;
pub mod prof;
pub mod quad;
pub mod refs;
pub mod shards;
pub mod simd;
pub mod simd_lanes;
pub mod stmt;
pub mod sve;
pub mod ty;
pub mod unwind;
pub mod wide;
pub mod wide_ops;
pub mod worklist;

pub use ahead::Ahead;
pub use inst::Env;
pub use worklist::{Opts, Stats, Stub, class, lower_all};

pub type R<T> = Result<T, String>;
