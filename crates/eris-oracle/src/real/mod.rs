//! Everything that links rustc internals.

mod ctx;
mod defpath;
mod driver;
mod expansions;
mod items;
mod mono;
mod nodes;
mod out;
mod preds;
mod resolve;
mod sigs;
mod spans;
mod trace;
mod ty;
mod typeck;

pub use driver::main;
