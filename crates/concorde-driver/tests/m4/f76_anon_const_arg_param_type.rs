// A const argument written as an expression (`{ &[0x41, 0x41] }`) is typed by its parameter, as rustc types an
// anonymous const: the checker makes it a coercion site to the parameter's type, so a `&'static [u8]` parameter gets
// `u8` elements and a slice (they were `i32`s of an array: `function_with_bytes::<{ &[0x41, 0x41, 0x41, 0x41] }>()`
// read four bytes of the first element; tests/ui `const-generics/slice-const-param.rs`), and an `i8` one its literal.
#![feature(adt_const_params, unsized_const_params)]
#![allow(incomplete_features)]

fn f<const N: u8>() -> u8 {
    N
}
fn g<const N: i8>() -> i8 {
    N
}
fn h<const B: bool>() -> bool {
    B
}
fn c<const C: char>() -> char {
    C
}
fn w<const W: u64>() -> u64 {
    W
}
fn bytes<const BYTES: &'static [u8]>() -> &'static [u8] {
    BYTES
}
fn strs<const S: &'static str>() -> &'static str {
    S
}
fn arr<const A: [u16; 3]>() -> [u16; 3] {
    A
}

fn main() {
    println!("{} {} {}", f::<{ 200 + 50 }>(), f::<{ 3 }>(), f::<7>());
    println!("{} {}", g::<{ -5 }>(), g::<{ 100 + 27 }>());
    println!("{} {}", h::<{ true }>(), h::<{ 1 > 2 }>());
    println!("{}", c::<{ 'x' }>());
    println!("{}", w::<{ 1 << 40 }>());
    println!("{:?}", bytes::<{ &[0x41, 0x42, 0x43] }>());
    println!("{:?}", bytes::<b"xy">());
    assert_eq!(bytes::<{ &[0x41, 0x41, 0x41, 0x41] }>(), b"AAAA");
    println!("{:?}", strs::<{ "hi" }>());
    println!("{:?}", arr::<{ [1, 2, 300] }>());
}
