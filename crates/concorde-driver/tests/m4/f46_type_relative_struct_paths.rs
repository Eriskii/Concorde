// Struct literals and struct patterns through type-relative paths and aliases (TYPES.md rule 324): `Self::Variant {
// .. }`, `Alias::Variant { .. }`, `T::Assoc { .. }` with an associated type that is a struct, the pattern `Bar { x }`
// with `type Bar = Foo<u32>` and alias arguments that decide the matched type (`S4::<u8> { .. }`), and a qualified
// path as a constant pattern (`<i32 as Foo>::NUM`).
#![allow(irrefutable_let_patterns)]
use std::mem::size_of_val;

#[derive(Debug, PartialEq)]
enum Enum<T> {
    S { v: T },
    U,
}
type Alias<T> = Enum<T>;
type Fixed = Enum<u8>;

impl<T: std::fmt::Debug> Enum<T> {
    fn make(v: T) -> Self {
        let x = Self::S { v };
        if let Self::S { v } = &x {
            println!("Self::S {:?}", v);
        }
        x
    }
}

struct Pair<T, U = u16> {
    a: T,
    b: U,
}

trait Tr {
    type A;
}
impl Tr for u8 {
    type A = Pair<u8, u16>;
}

fn through_assoc<T: Tr<A = Pair<u8>>>() -> u32 {
    let s = T::A { a: 3, b: 300 };
    match s {
        T::A { a, b } => a as u32 + b as u32,
    }
}

struct S3<U, V> {
    x: U,
    y: V,
}
type S4<U> = S3<U, char>;

trait HasNum {
    const NUM: i32;
}
impl HasNum for i32 {
    const NUM: i32 = 7;
}

fn main() {
    println!("{:?}", Enum::make(5u16));
    let a = Alias::S { v: 'x' };
    let b = Fixed::S { v: 9 };
    let c: Alias<u8> = Alias::U;
    println!("{:?} {:?} {}", a, b, c == Enum::U);
    println!("{}", through_assoc::<u8>());
    let s = S4 { x: 4, y: 'a' };
    match s {
        S4::<u8> { x, y } => println!("{x} {y} {}", size_of_val(&x)),
    }
    let s = S4::<u16> { x: 5, y: 'b' };
    let S4 { x, .. } = s;
    println!("{}", size_of_val(&x));
    type P = Pair<u32>;
    let f = |P { a, b }| a + b as u32;
    println!("{}", f(Pair { a: 10, b: 20 }));
    for n in [3, 7, 9] {
        match n {
            <i32 as HasNum>::NUM => println!("{n} is NUM"),
            _ => println!("{n} is not"),
        }
    }
}
