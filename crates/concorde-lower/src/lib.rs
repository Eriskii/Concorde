//! Lowering: typed bodies straight to codegen IR per instance, every function of the program once (`docs/LOWER.md`,
//! which has a map of the modules).
//!
//! * `worklist`: `lower_all` (roots, the start, trap stubs for what fails to lower); `shards` lowers on many threads
//!   and `merge` joins their modules.
//! * `cx`: per-shard state (instance table, caches, data logs); `ty`: type queries over the solver's interner.
//! * `fx`: per-function state (frame, places, scopes and drop entries); `nodes`: body queries on `Fx`.
//! * `expr*`, `pat`, `stmt`, `call`, `closure`, `drop`, `dynobj`, `coro`: the lowering of the typed tree.
//! * `ceval`, `interp`: consts and statics evaluated at compile time.

pub(crate) mod abi;
pub(crate) mod adt;
pub(crate) mod aggr;
pub(crate) mod ahead;
pub(crate) mod arch_table;
pub(crate) mod async_drop;
pub(crate) mod cabi;
pub(crate) mod call;
pub(crate) mod caller;
pub(crate) mod canon;
pub(crate) mod ceval;
pub(crate) mod ceval_share;
pub(crate) mod closure;
pub(crate) mod colour;
pub(crate) mod coro;
pub(crate) mod coro_live;
pub(crate) mod cx;
pub(crate) mod drop;
pub(crate) mod dynobj;
pub(crate) mod eii;
pub(crate) mod expr;
pub(crate) mod expr_cast;
pub(crate) mod expr_ctl;
pub(crate) mod expr_ops;
pub(crate) mod fmt;
pub(crate) mod fx;
pub mod gpu_merge;
pub(crate) mod half;
pub(crate) mod init_check;
pub(crate) mod inline;
pub(crate) mod inline_asm;
pub mod inst;
pub(crate) mod interp;
pub(crate) mod intrinsics;
pub(crate) mod intrinsics_bits;
pub(crate) mod item;
pub(crate) mod llvm;
pub(crate) mod llvm_x86;
pub(crate) mod mangle;
pub mod merge;
pub mod merge_data;
pub(crate) mod moves;
pub(crate) mod nodes;
pub(crate) mod nonnull;
pub(crate) mod offset_of;
pub mod opt;
pub(crate) mod panic;
pub(crate) mod pat;
pub(crate) mod pat_bind;
pub(crate) mod peephole;
pub(crate) mod place;
pub(crate) mod place_expr;
pub mod prior;
pub mod prior_io;
pub(crate) mod quad;
pub mod reach_bfs;
pub(crate) mod refs;
pub(crate) mod shards;
pub(crate) mod shared;
pub(crate) mod simd;
pub(crate) mod simd_lanes;
pub(crate) mod stmt;
pub(crate) mod sve;
pub mod tpde_a64;
pub(crate) mod ty;
pub(crate) mod unwind;
pub(crate) mod wide;
pub(crate) mod wide_ops;
pub mod worklist;
pub(crate) mod x86_rest;

pub use ahead::Ahead;
pub use concorde_load::TargetSpec;
pub use gpu_merge::specs;
pub use inst::{CrateKind, Env};
pub use prior_io::{LoweredDirtyFn, PackDirtyEnv, PriorPack, lower_dirty_fns, lower_dirty_fns_pack_only};
pub use shards::warm_pool;
pub use worklist::{OptPolicy, Opts, Stats, Stub, class, lower_all, opt_mode};

pub type R<T> = Result<T, String>;

pub(crate) use concorde_cpu::FxMap;
