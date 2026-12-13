//@ proc-macro: quote_nested.rs
// Nested repetitions of proc_macro's `quote!`: the inner level iterates the element the outer one bound.
extern crate quote_nested;
use quote_nested::nested_text;

fn main() {
    println!("{}", nested_text!());
}
