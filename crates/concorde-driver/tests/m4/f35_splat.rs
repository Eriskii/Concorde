// `#[rustc_splat]` (feature `splat`): a call passes the splatted tuple parameter's elements one by one, the tuple is
// made of them (a generic `T: Tuple` is inferred from them), through fn items, methods, a splatted `self` called as a
// path, fn pointers whose type says so, and references to those.
#![allow(incomplete_features)]
#![feature(splat, tuple_trait)]

use std::fmt::Debug;
use std::marker::Tuple;

fn pair(#[rustc_splat] (a, b): (u32, i8), c: f64) -> (f64, i8, u32) {
    (c, b, a)
}

fn show<T: Tuple + Debug>(#[rustc_splat] t: T) -> String {
    format!("{t:?}")
}

struct S(u8);

impl S {
    fn add(&self, #[rustc_splat] (x, y): (u8, u8)) -> u8 {
        self.0 + x + y
    }
}

trait Sum {
    fn sum(#[rustc_splat] self: Self) -> i64;
}

impl Sum for (i32, i64) {
    fn sum(#[rustc_splat] self: Self) -> i64 {
        self.0 as i64 + self.1
    }
}

#[rustfmt::skip]
fn main() {
    println!("{:?}", pair(1, 2, 3.5));
    println!("{} {} {}", show(), show(1u8), show(1u8, "two", 3.0f32));
    println!("{}", S(1).add(2, 3));
    println!("{} {}", (1_i32, 2_i64).sum(), Sum::sum(3_i32, 4_i64));
    let p: fn(#[rustc_splat] (u32, i8), f64) -> (f64, i8, u32) = pair;
    println!("{:?}", p(4, 5, 6.5));
    let q = &(pair as fn(#[rustc_splat] (u32, i8), f64) -> (f64, i8, u32));
    println!("{:?}", q(7, 8, 9.5));
}
