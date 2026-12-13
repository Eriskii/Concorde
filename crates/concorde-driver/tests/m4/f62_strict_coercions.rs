// Checker gaps the strict type errors exposed (docs/TYPES.md, rules 500-519): a repeat's element coerces to the
// expected element type, a tuple behind a borrow is checked against the expectation, a raw pointer comparison
// coerces `*mut` to `*const`, an unsizing cast gives an empty array its element type, a byte string pattern waits for
// a projected slice, an argument or reference pointee waits for its projection, a binding nested in a pattern is
// typed before its uses, `if let _ = return ..` diverges, `mut` resets the binding mode (2021), a unit struct pattern
// peels two references, dropping the principal keeps supertrait auto traits, `fn(...)` types keep `extern` and `...`.
#![allow(unreachable_code, unused_mut, unused_assignments, irrefutable_let_patterns)]

use std::fmt::Display;
use std::ops::Index;

trait Foo {
    fn get(&self) -> i32;
}
impl Foo for i32 {
    fn get(&self) -> i32 {
        *self
    }
}

trait Tr1 {
    type A;
}
trait Tr2 {
    type B;
}
impl Tr1 for u8 {
    type A = bool;
}
impl Tr2 for bool {
    type B = fn() -> u8;
}
struct W<T: Tr1>(<<T as Tr1>::A as Tr2>::B)
where
    T::A: Tr2;

fn seven() -> u8 {
    7
}

struct S(i32);
struct Unit;

trait Bar: Send + Sync {
    fn bar(&self) -> u8;
}
impl Bar for u16 {
    fn bar(&self) -> u8 {
        3
    }
}

fn drop_principal(x: &dyn Bar) -> &(dyn Send + Sync) {
    x
}

fn unit_ref(y: &Unit) -> u8 {
    match &y {
        Unit => 1,
    }
}

fn early() -> bool {
    if let _ = return true && false {};
}

struct Grid(Vec<u32>);
impl Index<usize> for Grid {
    type Output = [u32];
    fn index(&self, i: usize) -> &[u32] {
        &self.0[i..]
    }
}

extern "C" fn c_add(a: i32, b: i32) -> i32 {
    a + b
}

fn main() {
    // Repeat elements against an expected element type.
    let r = &1;
    let objs: [&dyn Foo; 2] = [r; 2];
    println!("{}", objs[0].get() + objs[1].get());
    let shown: [Box<dyn Display>; 1] = [Box::new(5u8) as Box<dyn Display>; 1];
    println!("{}", shown[0]);

    // The first tuple of an array behind a borrow, against `&[(_, fn() -> u8)]`.
    let fns: &[(&str, fn() -> u8)] = &[("seven", seven), ("eight", || 8)];
    for (n, f) in fns {
        println!("{n} {}", f());
    }

    // `*const == *mut`.
    let mut x = 9;
    let c = &raw const x;
    let m = &raw mut x;
    println!("{}", c == m);

    // `&mut [] as *mut _` into a `*mut [isize]`.
    let p: *mut [isize] = &mut [] as *mut _;
    println!("{}", p.len());

    // A byte string against `&buf[0..3]` (`Index` output).
    let buf = vec![97u8, 98, 99, 100];
    let k = match &buf[0..3] {
        b"def" => 1,
        b"abc" => 2,
        _ => 3,
    };
    println!("{k}");

    // A closure argument whose parameter type is a projection still being normalized.
    let w = W::<u8>(|| 12);
    println!("{}", (w.0)());

    // Assigning `&[S; 3]` to a variable typed by `Index`'s output.
    let mut s = &[S(0), S(1), S(2)][..];
    s = &[S(3), S(4), S(5)];
    println!("{}", s[2].0);
    let g = Grid(vec![1, 2, 3]);
    let mut t = &g[1];
    t = &[7, 8, 9, 10];
    println!("{}", t.len());

    // Bindings nested in patterns, used before their pattern is typed.
    let res: Result<u32, u64> = Ok(4);
    let n = match res {
        Ok(v) => {
            let wide: u32 = v;
            wide
        }
        Err(e) => e as u32,
    };
    println!("{n}");

    println!("{}", early());

    // `mut` resets the default binding mode before 2024.
    struct Pair(u8, u8);
    let Pair(mut a, b) = &Pair(1, 2);
    a += 10;
    println!("{a} {b}");

    println!("{}", unit_ref(&Unit));

    let d: &dyn Bar = &5u16;
    println!("{} {}", d.bar(), std::mem::size_of_val(drop_principal(d)));

    let f = c_add as extern "C" fn(i32, i32) -> i32;
    println!("{}", f(2, 3));
}
