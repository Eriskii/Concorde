//! Everything that links rustc internals.

mod closures;
mod ctx;
mod defpath;
mod driver;
mod expansions;
mod instances;
mod items;
mod layout;
mod layout_fmt;
mod layout_ty;
mod mono;
mod nodes;
mod out;
mod preds;
mod resolve;
mod selection;
mod sigs;
mod spans;
mod trace;
mod ty;
mod typeck;

pub use driver::main;
