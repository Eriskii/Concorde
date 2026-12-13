//! GPU building blocks and ahead-of-time param env elaboration:
//!
//! | module | role |
//! | --- | --- |
//! | `env` | param envs of all defs built ahead of time, one per distinct list of contributing parents |
//! | `import` | deterministic type/list import between `Tcx` clones sharing a base |
//! | `tys` | read-only type table view (`Tys`) and structural child accessors |
//! | `punify` | parallel unification over a round's pairs (one thread per pair, compare-and-swap) |
//! | `punify_metal` | Metal side of parallel unification (`shaders/check_punify.metal`) |
pub mod env;
pub mod import;
pub mod punify;
pub mod punify_metal;
pub mod tys;
