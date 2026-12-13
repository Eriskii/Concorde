//! CPU loader for the device-boot window. See `FORMAT.md` and `docs/MIDDLE.md` ("concorde-load").

pub mod arena;
pub mod attrs;
mod book;
pub mod cfgeval;
pub mod cfgset;
pub mod columns;
pub mod driver;
pub mod found;
pub mod graph;
pub mod known;
mod level;
mod macro_items;
pub mod merge;
pub mod modpath;
pub mod output;
pub mod parser;
pub mod passes;
pub mod payload;
mod pending;
mod stream;
pub mod symbols;
pub mod toks;
pub mod walk;
pub use driver::{LazyStats, Loader};
pub use output::{Capacity, LibCrate, LoadOptions, Loaded, UserCrate};
pub use stream::StreamStats;
