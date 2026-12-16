//! Lowering: typed bodies straight to codegen IR per instance, every function of the program once (`docs/LOWER.md`,
//! which has a map of the modules).
//!
//! * `worklist`: `lower_all` (roots, the start, trap stubs for what fails to lower); `shards` lowers on many threads
//!   and `merge` joins their modules.
//! * `cx`: per-shard state (instance table, caches, data logs); `ty`: type queries over the solver's interner.
//! * `fx`: per-function state (frame, places, scopes and drop entries); `nodes`: body queries on `Fx`.
//! * `expr*`, `pat`, `stmt`, `call`, `closure`, `drop`, `dynobj`, `coro`: the lowering of the typed tree.
//! * `ceval`, `interp`: consts and statics evaluated at compile time.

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
pub mod ceval_share;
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
pub mod fmt;
pub mod fx;
pub mod gpu_merge;
pub mod half;
pub mod init_check;
pub mod inline;
pub mod inline_asm;
pub mod inst;
pub mod interp;
pub mod intrinsics;
pub mod intrinsics_bits;
pub mod item;
pub mod llvm;
pub mod llvm_x86;
pub mod mangle;
pub mod merge;
pub mod merge_data;
pub mod moves;
pub mod nodes;
pub mod offset_of;
pub mod panic;
pub mod pat;
pub mod pat_bind;
pub mod peephole;
pub mod place;
pub mod place_expr;
pub mod prior;
pub mod quad;
pub mod refs;
pub mod shards;
pub mod shared;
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
pub use concorde_load::TargetSpec;
pub use gpu_merge::specs;
pub use inst::{CrateKind, Env};
pub use shards::warm_pool;
pub use worklist::{OptPolicy, Opts, Stats, Stub, class, lower_all, opt_mode};

pub type R<T> = Result<T, String>;

pub(crate) use concorde_cpu::FxMap;
