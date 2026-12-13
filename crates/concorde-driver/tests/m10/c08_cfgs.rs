//@ edition: 2021
//@ compile-flags: --cfg program_only
//@ aux-build: cfgd.rs
// Each crate is configured by its own flags: the library's `--cfg`s hold there, the program's here.
extern crate cfgd;

fn main() {
    println!("{} {} {}", cfgd::style(), cfgd::level(), cfgd::program_cfg());
    println!("{} {}", cfg!(program_only), cfg!(fancy));
}
