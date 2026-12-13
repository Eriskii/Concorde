// Supertrait item shadowing (TYPES.md rule 330): of candidates from a trait and its supertrait, the subtrait's item
// wins, for methods, `T::f()` paths, associated types and consts of bounds; an associated const binding in a bound
// (`T: C<CONST = 2>`) is no type projection (it panicked the checker).
#![feature(supertrait_item_shadowing)]
#![feature(min_generic_const_args)]
#![allow(dead_code)]

use std::mem::size_of;

trait A {
    fn hello(&self) -> &'static str {
        "A"
    }
    fn stat() -> &'static str {
        "A::stat"
    }
    type Assoc;
    const CONST: i32;
}
impl<T> A for T {
    type Assoc = i8;
    const CONST: i32 = 1;
}

trait B: A {
    fn hello(&self) -> &'static str {
        "B"
    }
    fn stat() -> &'static str {
        "B::stat"
    }
    type Assoc;
    type const CONST: i32;
}
impl<T> B for T {
    type Assoc = i16;
    type const CONST: i32 = 2;
}

trait C: B {}
impl<T> C for T {}

fn stat_of<T>() -> &'static str {
    T::stat()
}

fn check<T: B>() -> (usize, i32) {
    (size_of::<T::Assoc>(), T::CONST)
}

fn both<T: A + B>() -> usize {
    size_of::<T::Assoc>()
}

fn bound<T: C<CONST = 2>>() -> i32 {
    T::CONST
}

fn main() {
    println!("{} {} {}", ().hello(), 5u8.hello(), stat_of::<u8>());
    println!("{:?} {} {}", check::<()>(), both::<u32>(), i32::CONST);
    println!("{}", bound::<u32>());
}
