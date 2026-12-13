//@ proc-macro: attrs.rs
// Attribute macros: the item replaced by the output (a body rewritten, a fn renamed, a fn added beside), on module
// items, items inside a fn body and inherent methods.
extern crate attrs;
use attrs::{rename, trace, twice};

#[trace]
fn work(n: u32) -> u32 {
    n * 3
}

#[rename(renamed)]
fn original() -> &'static str {
    "renamed fn"
}

#[twice]
fn seven() -> i32 {
    7
}

struct S;

impl S {
    #[trace]
    fn method(&self) -> i32 {
        42
    }
}

fn main() {
    println!("{}", work(5));
    println!("{}", renamed());
    println!("{} {}", seven(), seven_twice());
    println!("{}", S.method());
    #[trace]
    fn inner() -> bool {
        true
    }
    println!("{}", inner());
}
