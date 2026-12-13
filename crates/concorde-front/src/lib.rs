//! The front half of Concorde v2 in one driver path:
//!
//! ```text
//! concorde-load (CPU) -> adapt -> concorde-expand (item position, CPU) -> splice + cfg_attr -> concorde-resolve -> concorde-ty
//!                                                                                      (headers, impl index) -> CPU solver world
//! ```
//!
//! Macro-made items (derives, `impl_*!`, items behind `cfg_if!`/`cfg_select!`, `include!`) are ordinary nodes of the
//! arena every later stage reads. Each seam is a small adapter module (`adapt`, `splice`, `cfgattr`, `inputs`,
//! `compat`); the stages themselves are unchanged. See `FRONT.md` for what each stage needed from the others.

pub mod adapt;
pub mod bodies;
pub mod cfgattr;
mod chain;
pub mod compat;
mod deferred;
pub mod digest;
pub mod early;
mod errors;
pub mod inputs;
pub mod macros;
pub mod replay;
pub mod run;
mod side;
pub mod splice;
pub mod upload;
pub mod world;

pub use run::{Front, HostBack, Options, ShareOpts, Timings, run, run_shared, run_with};
pub use world::{World, WorldRest};

/// Every library the front half runs, for `concorde_gpu::boot_at_start!(concorde_front::specs)`: with it the shaders are
/// compiled and the pipelines created on boot threads while the loader reads files (without it the first use of each
/// kernel creates its pipeline, about 3.5 ms of the first type-stage encode). `CONCORDE_FRONT_PREWARM=0` turns it off.
pub fn specs() -> Vec<concorde_gpu::LibrarySpec<'static>> {
    if std::env::var_os("CONCORDE_FRONT_PREWARM").is_some_and(|v| v == "0") {
        return vec![];
    }
    let mut v = concorde_gpu::all_specs();
    v.extend(concorde_resolve::specs(&[]));
    v.extend(concorde_ty::specs(&[]));
    v
}
