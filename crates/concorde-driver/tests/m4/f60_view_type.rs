// `view_type!(T.{ fields })` (view_types) is the type `T` (it was left an unexpanded type macro: "layout of &mut
// {unsupported:macro}", tests/ui `view-types/tuple-structs.rs`).
#![feature(view_types, view_type_macro)]
#![allow(unused)]

use std::view::view_type;

#[derive(Debug)]
struct Pair(usize, u32);

struct Named {
    a: u8,
    b: String,
}

impl Pair {
    fn bump(self: &mut view_type!(Pair.{ 0, 1 })) {
        self.0 += 1;
        self.1 *= 2;
    }
    fn first(pair: &view_type!(Pair.{ 0 })) -> usize {
        pair.0
    }
}

fn names(n: &mut view_type!(Named.{ b })) -> usize {
    n.b.push('!');
    n.b.len()
}

fn main() {
    let mut p = Pair(1, 3);
    p.bump();
    p.bump();
    println!("{:?} {}", p, Pair::first(&p));
    let mut n = Named { a: 1, b: String::from("hi") };
    println!("{} {}", names(&mut n), n.b);
}
