//! `concorde-oracle`: runs rustc's own front and middle end (`rustc_driver`, via the `rustc-dev` component) and dumps
//! what it computed in a stable line-oriented text format, so our GPU stages can be diffed against it.
//! The format is specified in `FORMAT.md`.
//!
//! Build: `RUSTC_BOOTSTRAP=1 cargo build --release -p concorde-oracle --features rustc`. Without the feature (the
//! default, so `cargo build --workspace` works on stable) this crate is empty.

#![cfg_attr(feature = "rustc", feature(rustc_private))]
#![cfg_attr(
    feature = "rustc",
    allow(rustc::internal, rustc::untranslatable_diagnostic, rustc::diagnostic_outside_of_impl)
)]

pub mod cli;

#[cfg(feature = "rustc")]
extern crate rustc_abi;
#[cfg(feature = "rustc")]
extern crate rustc_ast;
#[cfg(feature = "rustc")]
extern crate rustc_ast_pretty;
#[cfg(feature = "rustc")]
extern crate rustc_data_structures;
#[cfg(feature = "rustc")]
extern crate rustc_driver;
#[cfg(feature = "rustc")]
extern crate rustc_errors;
#[cfg(feature = "rustc")]
extern crate rustc_hir;
#[cfg(feature = "rustc")]
extern crate rustc_interface;
#[cfg(feature = "rustc")]
extern crate rustc_lexer;
#[cfg(feature = "rustc")]
extern crate rustc_middle;
#[cfg(feature = "rustc")]
extern crate rustc_parse;
#[cfg(feature = "rustc")]
extern crate rustc_session;
#[cfg(feature = "rustc")]
extern crate rustc_span;

#[cfg(feature = "rustc")]
mod real;
#[cfg(feature = "rustc")]
pub use real::main;
