//! `eris-oracle`: see `FORMAT.md` and `src/lib.rs`. Built only with the `rustc` feature.

#![feature(rustc_private)]

// The binary links `librustc_driver` through the library; naming it here is what lets rustc do that.
extern crate rustc_driver;

fn main() -> std::process::ExitCode {
    eris_oracle::main()
}
