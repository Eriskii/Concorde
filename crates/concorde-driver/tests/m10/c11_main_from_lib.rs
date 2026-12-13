//@ edition: 2021
//@ aux-build: entry.rs
// The entry point is a library's fn, imported as `main`.
extern crate entry;

pub use entry::start as main;
