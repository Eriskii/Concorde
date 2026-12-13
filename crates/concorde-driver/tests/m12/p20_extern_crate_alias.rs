//@ aux-crate: alias_json=alias_json.rs
//@ aux-crate: alias_core=alias_core.rs
//@ proc-macro: describe.rs
// A derive's impl of a trait that a library reaches only through `extern crate .. as ..` items of its root, used
// through the library's generic fn with a `T: Trait` bound (cargo corpus p02: serde_derive, serde_json's `extern crate
// serde_core as serde;`). The world of a program and its macro host has more such items than the resolver's table of
// them held (32): the names past it were left out of the extern prelude.
use alias_core::ser::Describe;

#[derive(describe::Describe)]
struct Point {
    x: i32,
    y: i32,
}

fn main() {
    let p = Point { x: 1, y: -2 };
    println!("{}", p.describe());
    println!("{}", alias_json::to_text(&p));
    println!("{}", alias_json::aliases());
}
