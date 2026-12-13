//@ aux-crate: shapes=shapes.rs
//@ proc-macro: bang.rs
// A library that uses a proc-macro crate, and the program another one: both macro crates in one host.
extern crate bang;
use shapes::Describe;

fn main() {
    let c = shapes::Circle { r: 2.0 };
    println!("{} {}", c.describe(), c.area());
    println!("{:?}", bang::squares!(6));
}
