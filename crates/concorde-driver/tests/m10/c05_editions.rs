//@ edition: 2021
//@ aux-build: old2015.rs
//@ aux-build: new2024.rs
// Libraries in other editions than the program: each crate is parsed and resolved in its own edition.
#[macro_use]
extern crate old2015;
extern crate new2024;

fn main() {
    println!("{} {}", old2015::r#async(1), old2015::r#try(2));
    println!("{:?}", old2015::show_all(&[Box::new(5u8), Box::new(6u8)]));
    println!("{}", old2015::m::f());
    println!("{}", dyn_twice!(4));
    println!("{} {}", new2024::r#gen(1), new2024::pick(Some(2), Some(3)));
    println!("{:?}", new2024::evens(7).collect::<Vec<_>>());
}
