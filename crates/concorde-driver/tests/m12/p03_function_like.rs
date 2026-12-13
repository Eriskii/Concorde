//@ proc-macro: bang.rs
// Function-like proc macros in expression, pattern and const position: literals made with `Literal`, identifiers
// joined into a name, token counts, and the text of streams.
extern crate bang;
use bang::{count_trees, join_idents, recollected, squares, stringify_all};

const N: usize = count_trees!(a b (c d e) [f] {g h} 1 + 2);

fn main() {
    let v = squares!(1, 2, 3, 10);
    println!("{:?} {}", v, v.iter().sum::<u64>());
    let join_idents!(my answer) = 42;
    println!("{}", my_answer);
    println!("{}", N);
    let s = stringify_all!(fn f<'a, T: Clone>(x: &'a T) -> Vec<Vec<u8>> { x.0.1 + y?; a::b::<c>(); !z && -1..=2 });
    println!("{}", s);
    println!("{}", recollected!(a::b + c->d => e .. f ..= g <<= h #[attr] x.0 'a r#match));
    println!("{}", stringify_all!(struct S { a: u8, b: Vec<u32> } enum E { A(u8), B { x: i32 } } impl S { fn f(&self) {} }));
    let long = stringify_all!(fn outer() -> u8 { #[cfg(foo)] fn inner() -> u8 { 1 } #[cfg(bar)] fn inner() -> u8 { 2 } inner() });
    println!("{}", long);
}
