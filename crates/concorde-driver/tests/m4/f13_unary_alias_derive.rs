// Overloaded `-` and `!` (`Neg`, `Not` of structs, references and std's address types), struct literals through type
// aliases, and derives written as paths (`#[::core::prelude::v1::derive(..)]`, as libc's `s!` writes them: `Clone`
// of `libc::stat` is what `fs::Metadata::clone` calls).
use std::fs;
use std::net::{Ipv4Addr, Ipv6Addr};
use std::ops::{Neg, Not};

#[derive(Debug, Clone, Copy, PartialEq)]
struct V(i32, i32);
impl Neg for V {
    type Output = V;
    fn neg(self) -> V {
        V(-self.0, -self.1)
    }
}
impl Neg for &V {
    type Output = V;
    fn neg(self) -> V {
        V(-self.0 * 10, -self.1 * 10)
    }
}
impl Not for V {
    type Output = bool;
    fn not(self) -> bool {
        self.0 == 0 && self.1 == 0
    }
}

struct P<T> {
    a: T,
    b: u8,
}
type Q = P<u16>;
type R<T> = P<T>;

#[::core::prelude::v1::derive(::core::clone::Clone, ::core::marker::Copy, ::core::fmt::Debug, PartialEq)]
struct Raw {
    x: u32,
    y: [u8; 3],
}

fn main() {
    let v = V(3, -4);
    let x = 7i64;
    println!("{:?} {:?} {} {} {} {}", -v, -&v, !v, !V(0, 0), -&x, !&true);
    println!("{} {}", !Ipv4Addr::new(255, 0, 15, 1), !&Ipv6Addr::LOCALHOST);

    let q = Q { a: 300, b: 2 };
    let r = R::<i8> { a: -1, b: 3 };
    let s: R<u32> = R { a: 70000, ..P { a: 1, b: 9 } };
    println!("{} {} {} {} {} {}", q.a, q.b, r.a, r.b, s.a, s.b);

    let raw = Raw { x: 5, y: [1, 2, 3] };
    let copy = raw;
    println!("{:?} {:?} {}", raw.clone(), copy, raw == copy);

    let m = fs::metadata("/").unwrap();
    let m2 = m.clone();
    println!("{} {} {}", m2.is_dir(), m.is_file(), m2.len() == m.len());
}
