//@ edition: 2015
// Derive output is lexed in the edition of the item's crate: in a 2015 crate the fields `try`, `dyn`, `async` and
// `await` are identifiers in the derived impls too (they were lexed as 2024 text, where they are keywords, and the
// derive failed to parse), and a 2015 `dyn` before a bound is still a trait object there.
#![allow(dead_code)]

use std::fmt::Debug;

#[derive(Debug, Clone, PartialEq, Default, Hash, PartialOrd)]
struct Words {
    try: u8,
    dyn: u16,
    async: i32,
    await: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Kinds {
    async,
    await,
    try(u8),
    dyn { try: char },
}

#[derive(Debug)]
struct Holder<'a> {
    obj: &'a dyn Debug,
    try: Box<dyn Debug>,
}

fn main() {
    let w = Words { try: 1, dyn: 2, async: -3, await: true };
    let v = w.clone();
    println!("{:?} {} {}", v, v == w, v > Words::default());
    let ks = [Kinds::try(7), Kinds::dyn { try: 'x' }, Kinds::await, Kinds::async];
    let mut sorted = ks;
    sorted.sort();
    println!("{:?}", sorted);
    println!("{:?}", Holder { obj: &5u8, try: Box::new("boxed") });
}
