// Deref patterns (`deref_patterns`): `deref!(p)` (`builtin # deref(p)`) matches `p` against a smart pointer's target,
// and constructor, slice and literal patterns peel `Deref` ADTs implicitly as they peel references (a string literal
// matches a `String` or a `str`, a byte string a `Vec<u8>`). `deref!` did not parse in a pattern, and the implicit forms
// were "literal pattern of a non-scalar" / "slice pattern on a non-slice".
#![feature(deref_patterns)]
#![allow(incomplete_features)]

use std::borrow::Cow;
use std::rc::Rc;

fn explicit(v: Vec<u32>) -> u32 {
    match v {
        deref!([]) => 100,
        deref!([x]) if x == 4 => x + 4,
        deref!([x]) => x,
        deref!([1, x]) => x + 200,
        deref!(ref s) => s.iter().sum(),
    }
}

fn implicit(v: Vec<Vec<u32>>) -> u32 {
    match v {
        [] => 0,
        [[x]] => x,
        [[0, x] | [1, x]] => x,
        [[], [1, x, y]] => y - x,
        [ref x] => x.iter().sum(),
        _ => 2000,
    }
}

fn strings(s: &str) -> (u32, u32, u32, u32) {
    let a = match *s {
        "zero" => 0,
        "one" => 1,
        _ => 2,
    };
    let b = match s.to_string() {
        deref!("zero") => 0,
        "one" => 1,
        _ => 2,
    };
    let c = match &s.to_string() {
        "zero" => 0,
        deref!("one") => 1,
        _ => 2,
    };
    let d = match Some(s.to_string()) {
        Some("zero") => 0,
        Some(_) => 1,
        None => 2,
    };
    (a, b, c, d)
}

fn bytes(b: &[u8; 1]) -> (u32, u32) {
    let a = match b.to_vec() {
        deref!(b"0") => 0,
        b"1" => 1,
        _ => 2,
    };
    let c = match Box::new(*b) {
        b"0" => 0,
        deref!(b"1") => 1,
        _ => 2,
    };
    (a, c)
}

fn ref_mut(val: u32) -> u32 {
    let mut b = vec![0u32];
    match &mut b {
        deref!([_x]) if false => unreachable!(),
        [x] => *x = val,
        _ => unreachable!(),
    }
    let deref!([x]) = &b else { unreachable!() };
    *x
}

fn or_guard(t: (u32, u32)) -> u32 {
    let mut sum = 0;
    match Rc::new(t) {
        deref!((x, _) | (_, x)) if {
            sum += x;
            false
        } => {}
        _ => {}
    }
    sum
}

fn unbox<T>(b: Box<(T, T)>) -> (T, T) {
    let (x, _) = b;
    let (_, y) = b;
    (x, y)
}

struct Loud(u32);

impl Drop for Loud {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}

fn main() {
    for v in [vec![], vec![4], vec![1], vec![1, 2], vec![1, 2, 3]] {
        println!("explicit {}", explicit(v));
    }
    for v in [vec![vec![0, 42]], vec![vec![1, 7]], vec![vec![9]], vec![vec![], vec![1, 2, 5]], vec![vec![1, 2]]] {
        println!("implicit {}", implicit(v));
    }
    for s in ["zero", "one", "two"] {
        println!("strings {:?}", strings(s));
    }
    for b in [b"0", b"1", b"2"] {
        println!("bytes {:?}", bytes(b));
    }
    println!("ref_mut {}", ref_mut(42));
    println!("or_guard {}", or_guard((10, 32)));
    println!("unbox {:?}", unbox(Box::new((1, 2))));

    // `Cow` patterns stop at the `Cow`; others peel it.
    let cow: Cow<'static, [u8]> = Cow::Borrowed(&[1, 2, 3]);
    match cow {
        [a, ..] => println!("cow first {a}"),
        _ => println!("cow empty"),
    }
    match Rc::new(&cow) {
        Cow::Borrowed { 0: _ } => println!("borrowed"),
        Cow::Owned { 0: _ } => println!("owned"),
    }

    // A `ref mut` binding derefs with `DerefMut`.
    let mut s = "test".to_string();
    if let deref!(t @ "test") = &mut s {
        t.make_ascii_uppercase();
    }
    println!("{s}");

    // Moving out of a box through a deref pattern moves that part: the rest drops with the box.
    let b = Box::new((Loud(1), Loud(2)));
    let deref!((x, _)) = b;
    println!("moved {}", x.0);
    drop(x);
    println!("end");

    // A closure that matches an upvar with a deref pattern borrows it.
    let v = vec![1, 2, 3];
    let f = || {
        let [.., last] = v else { unreachable!() };
        last
    };
    println!("closure {} {}", f(), v.len());
    let mut w = "aaa".to_string();
    let mut g = || {
        let deref!(ref mut s) = w;
        s.make_ascii_uppercase();
    };
    g();
    println!("{w}");
}
