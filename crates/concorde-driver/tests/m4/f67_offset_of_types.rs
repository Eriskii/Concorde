// `offset_of!` of any type the macro's tokens spell: generic ADTs with their arguments (turbofish or not), type
// aliases, tuples (nested, through `0.1.1` float tokens), unsized tails (slices, trait objects), enum variants
// (`Some.0`, offset_of_enum) and fn pointer arguments (it took a non-generic struct named by its last segment only:
// "offset_of of a generic type", "no struct Tup", tests/ui `offset-of/*`, `layout/issue-112048-unsizing-niche.rs`).
#![feature(offset_of_enum, offset_of_slice)]
#![allow(dead_code)]

use std::mem::offset_of;

struct WideptrField<T: ?Sized> {
    first: usize,
    second: usize,
    niche: NicheAtEnd,
    tail: T,
}

#[repr(C)]
struct NicheAtEnd {
    arr: [u8; 7],
    b: bool,
}

type Tail = [bool; 8];

#[repr(C)]
struct S {
    a: u8,
    b: (u8, u8),
    c: [i32],
}

#[repr(C)]
struct T {
    x: i8,
    y: S,
}

type Tup = (i16, [i32]);
type ComplexTup = ((u8, (u8, (u8, u16), u8)), (u8, u32, u16));

#[repr(C)]
struct Foo<U>(u8, U, u16);

mod inner {
    pub struct Pair<A, B> {
        pub a: A,
        pub b: B,
    }
}

fn main() {
    println!("{} {}", offset_of!(WideptrField<Tail>, niche), offset_of!(WideptrField<dyn Send>, niche));
    println!("{} {}", offset_of!(WideptrField<u64>, tail), offset_of!(WideptrField::<[u16]>, first));
    println!("{} {} {}", offset_of!(S, c), offset_of!(T, y), offset_of!(T, y.c));
    println!("{}", offset_of!(Tup, 1));
    println!("{} {}", offset_of!(((u8, u8), u8), 1), offset_of!(((u8, (u8, u8)), (u8, u8, u8)), 0.1.0));
    println!("{} {} {}", offset_of!(ComplexTup, 0.1.1.1), offset_of!(ComplexTup, 1.2), offset_of!(ComplexTup, 0 .1));
    println!("{} {}", offset_of!(Foo<u64>, 2), offset_of!(Foo::<fn(u32) -> usize>, 1));
    println!("{} {}", offset_of!(Foo<&'static str>, 2), offset_of!(Foo<*const [u8]>, 2));
    println!("{} {}", offset_of!(Option::<&usize>, Some.0), offset_of!(Result<u8, u64>, Err.0));
    println!("{}", offset_of!(inner::Pair<u8, (u32, u8)>, b.1));
    println!("{}", offset_of!(Foo<Foo<u8>>, 1.2));
}
