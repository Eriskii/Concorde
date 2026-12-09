//! The front half of ErisRustCompiler v2 in one driver path:
//!
//! ```text
//! eris-load (CPU) -> adapt -> eris-expand (item position, CPU) -> splice + cfg_attr -> eris-resolve -> eris-ty
//!                                                                                      (headers, impl index) -> CPU solver world
//! ```
//!
//! Macro-made items (derives, `impl_*!`, items behind `cfg_if!`/`cfg_select!`, `include!`) are ordinary nodes of the
//! arena every later stage reads. Each seam is a small adapter module (`adapt`, `splice`, `cfgattr`, `inputs`,
//! `compat`); the stages themselves are unchanged. See `FRONT.md` for what each stage needed from the others.

pub mod adapt;
pub mod cfgattr;
pub mod compat;
pub mod inputs;
pub mod macros;
pub mod run;
pub mod splice;

pub use run::{Front, Options, Timings, World, run};
