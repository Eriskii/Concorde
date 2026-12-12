//! T4 on the GPU (`docs/TYPES.md`, "T4 on the GPU"): the profile that sized it, the kernel-shaped CPU twin, and the
//! Metal kernels with their host driver.
//!
//! | module | role |
//! | --- | --- |
//! | `env` | param envs of all defs built ahead of time, one per distinct list of contributing parents |
//! | `prof` | in-process spans and counters of the CPU checker (`CONCORDE_CHECK_PROF=1`) |
//! | `tys`, `flat` | what the kernels read: type table, round snapshot, flat AST, per-def tables |
//! | `out` | an item's verdict and side effects as fixed-size words, applied by the host in item order |
//! | `rules`, `rules_pat` | the item rules, one function per `Chk::fire_*` (mirrored in `shaders/check_rules.metal`) |
//! | `unify` | `Infer::drain` in kernel shape (mirrored in `shaders/check_unify.metal`) |
//! | `driver`, `run` | the hybrid round loop (`Stepper`) and `exec::run` over it, generic in the backend (twin or Metal) |
//! | `census` | what a GPU-resident round must reproduce, measured on the CPU path (`ECHK_CENSUS=1`) |
//! | `t3probe` | the CPU solver's per-root work log, summarized for T3 on the GPU (`CONCORDE_T3_PROBE=1`) |
//! | `lockstep` | `exec::run_typed` with the item rules on the GPU for the whole build (the driver's default) |
//! | `slots` | lockstep's GPU side: node tables, per-worker slots, requests, the GPU thread (up to 2 buffers in flight) |
//! | `metal`, `msl` | the Metal backend (`shaders/check_*.metal`) and the constants header it is compiled with |
//! | `punify` | the drain as parallel unification over a round's pairs (one thread per pair, compare-and-swap) |
//! | `punify_metal` | its Metal side (`shaders/check_punify.metal`) and the GPU check against the sequential drain |
//! | `resident` | the GPU-resident round's pieces in kernel shape (first: the drain, one lane per body) |
//! | `resident_metal` | their Metal side (`shaders/check_resident.metal`) and the GPU check of the twin |
//! | `resolve` | typed results: a finished chunk's node types resolved on the GPU where no type has to be made |
pub mod census;
pub mod driver;
pub mod env;
pub mod flat;
pub mod import;
pub mod lockstep;
pub mod metal;
pub mod msl;
pub mod out;
pub mod prof;
pub mod punify;
pub mod punify_metal;
pub mod resident;
pub mod resident_metal;
pub mod resolve;
pub mod rules;
pub mod rules_pat;
pub mod run;
mod slots;
pub mod t3probe;
pub mod tys;
pub mod unify;
