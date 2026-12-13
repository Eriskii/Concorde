//@ proc-macro: quote_glob.rs
// proc_macro's `quote!` in a macro crate that imports it with `use proc_macro::*;`, by its path, or renamed in a fn
// body: a bare `quote!` finds it through the glob (only a plain `use` of the name was consulted).
extern crate quote_glob;
use quote_glob::{by_glob, by_path, in_body};

by_glob!(a b c d);
by_path!();
in_body!();

fn main() {
    println!("{} {} {}", glob_count(), path_made(), body_sum());
}
