//! CPU loader for the device-boot window. See `FORMAT.md` and `docs/MIDDLE.md` ("concorde-load").

mod arena;
pub mod attrs;
mod book;
pub mod cfgeval;
pub mod cfgset;
mod columns;
mod driver;
pub mod elastic_hash;
pub mod found;
pub mod graph;
mod known;
mod level;
mod macro_items;
pub mod merge;
pub mod modpath;
pub mod output;
mod parser;
mod passes;
pub mod payload;
mod pending;
mod stream;
pub mod symbols;
mod target;
pub mod toks;
mod walk;
pub use columns::MappedFile;
pub use driver::Loader;
pub use output::{Capacity, LibCrate, LoadOptions, Loaded, StdTier, UserCrate, detect_crate_std_tier};
pub use stream::{StreamStats, gpu_lex_files_count, prewarm_gpu_lexer, warm_gpu_lexer};
pub use target::{Arch, Env, ObjFormat, Os, TargetSpec};

/// The standard library's sources of the `rustc` on `PATH` (`<sysroot>/lib/rustlib/src/rust/library`), for tools and
/// tests (a build gets its library directory from the driver).
pub fn library_dir() -> std::path::PathBuf {
    let out = std::process::Command::new("rustc").args(["--print", "sysroot"]).output().expect("rustc");
    std::path::PathBuf::from(String::from_utf8(out.stdout).unwrap().trim()).join("lib/rustlib/src/rust/library")
}
