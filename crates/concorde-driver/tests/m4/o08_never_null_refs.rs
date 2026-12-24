// References are never null, and the optimizer drops tests that ask. What only looks like one keeps its test: raw
// pointers, an `Option<&T>` in memory, a pointer before the call that makes a reference of it.
use std::cell::{Cell, RefCell};
use std::hint::black_box as bb;
use std::ptr::{self, NonNull};

struct Node {
    v: u64,
    next: Option<Box<Node>>,
}

#[inline(always)]
fn read(r: &u64) -> u64 {
    match Some(r) {
        Some(r) => *r,
        None => 111,
    }
}
#[inline(never)]
unsafe fn tested(p: *const u64) -> u64 {
    if p.is_null() { 7 } else { read(unsafe { &*p }) }
}
#[inline(never)]
unsafe fn tested_after(p: *const u64, make: bool) -> (u64, bool) {
    let x = if make { read(unsafe { &*p }) } else { 0 };
    (x, p.is_null())
}
#[inline(never)]
unsafe fn as_ref(p: *const u64) -> u64 {
    match unsafe { p.as_ref() } {
        Some(x) => *x,
        None => 8,
    }
}
#[inline(never)]
fn opt(o: &Option<&u64>) -> u64 {
    match o {
        Some(x) => **x,
        None => 9,
    }
}
#[inline(never)]
fn opt_in_loop(o: &Option<&u64>, n: u64) -> u64 {
    let mut s = 0;
    for i in 0..n {
        s += match *o {
            Some(x) => *x + i,
            None => 1,
        };
    }
    s
}
#[inline(never)]
fn cell(o: &Cell<Option<&'static u64>>, n: u64) -> u64 {
    let mut s = 0;
    for i in 0..n {
        if let Some(x) = o.get() {
            s += *x;
        }
        if i == 2 {
            o.set(None);
        }
    }
    s
}
#[inline(never)]
fn list(mut at: Option<&Node>) -> (u64, u64) {
    let (mut n, mut s) = (0, 0);
    while let Some(x) = at {
        n += 1;
        s += x.v;
        at = x.next.as_deref();
    }
    (n, s)
}
#[inline(never)]
fn list_mut(mut at: &mut Option<Box<Node>>, v: u64) {
    while let Some(x) = at {
        x.v += 1;
        at = &mut x.next;
    }
    *at = Some(Box::new(Node { v, next: None }));
}
#[inline(never)]
unsafe fn raw_list(mut p: *const (u64, *const u8)) -> u64 {
    let first = unsafe { &*p };
    let mut s = first.0;
    while !p.is_null() {
        s += unsafe { (*p).0 };
        p = unsafe { (*p).1.cast() };
    }
    s
}
#[inline(never)]
fn sum(xs: &[u32]) -> u64 {
    xs.iter().map(|&x| x as u64).sum()
}
#[inline(never)]
fn chunks(xs: &[u32]) -> u64 {
    xs.chunks_exact(3).map(|c| (c[0] ^ c[2]) as u64).sum::<u64>() + xs.chunks(2).count() as u64
}
#[inline(never)]
fn pairs(xs: &[u32], ys: &[u32]) -> u64 {
    xs.iter().rev().zip(ys).map(|(&x, &y)| x as u64 * y as u64).sum()
}
#[inline(never)]
fn units(xs: &[()]) -> usize {
    xs.iter().map(|_| bb(1)).sum()
}
#[inline(never)]
fn last_then_first<'a>(xs: &'a mut [u32]) -> (Option<&'a mut u32>, usize) {
    let n = xs.len();
    let mut it = xs.iter_mut();
    let last = it.next_back();
    (it.next().or(last), n)
}
#[inline(never)]
fn wraps(p: *const u8) -> bool {
    p.wrapping_add(16).is_null()
}
#[inline(never)]
fn wraps_after(r: &u8, by: usize) -> bool {
    (r as *const u8).wrapping_add(by).is_null()
}
#[inline(never)]
fn find<'a>(xs: &'a [String], s: &str) -> Option<&'a String> {
    xs.iter().find(|x| x.as_str() == s)
}
#[inline(never)]
fn boxed(b: Box<dyn Fn(Option<&u64>) -> u64>) -> u64 {
    b(None) + b(Some(&4))
}
#[inline(never)]
fn shared(r: &RefCell<Vec<Option<Box<u64>>>>) -> u64 {
    let mut s = 0;
    for x in r.borrow_mut().iter_mut() {
        s += match x.take() {
            Some(b) => *b,
            None => 100,
        };
    }
    s + r.borrow().iter().flatten().count() as u64
}

fn main() {
    let (x, null) = (bb(5u64), bb(ptr::null::<u64>()));
    unsafe {
        println!("{} {}", tested(&x), tested(null));
        println!("{:?} {:?} {:?}", tested_after(&x, true), tested_after(null, false), tested_after(&x, false));
        println!("{} {}", as_ref(&x), as_ref(null));
        let b = (3u64, null.cast::<u8>());
        let a = (2u64, &raw const b as *const u8);
        println!("{}", raw_list(&a));
    }
    println!("{} {}", opt(&bb(Some(&x))), opt(&bb(None)));
    println!("{} {} {}", opt_in_loop(&bb(Some(&x)), 5), opt_in_loop(&bb(None), 5), opt_in_loop(&bb(None), 0));
    println!("{} {}", cell(&Cell::new(bb(Some(&6))), 6), cell(&Cell::new(bb(None)), 6));
    let mut l = None;
    (0..4).for_each(|i| list_mut(&mut l, i));
    println!("{:?} {:?}", list(l.as_ref().map(|b| &**b)), list(bb(None)));
    let v: Vec<u32> = (0..bb(11)).collect();
    let empty: &[u32] = unsafe { std::slice::from_raw_parts(NonNull::dangling().as_ptr(), bb(0)) };
    println!("{} {} {}", sum(&v), sum(empty), sum(&[]));
    println!("{} {}", chunks(&v), chunks(empty));
    println!("{} {} {}", pairs(&v, &v[3..]), pairs(&v, empty), pairs(empty, &v));
    println!("{} {}", units(&[(); 7]), units(&[]));
    let mut one = [bb(1u32)];
    println!("{:?} {:?}", last_then_first(&mut one), last_then_first(&mut []));
    println!("{} {}", wraps(bb(usize::MAX - 15) as *const u8), wraps(bb(1) as *const u8));
    let byte = bb(3u8);
    println!("{} {}", wraps_after(&byte, bb((&raw const byte as usize).wrapping_neg())), wraps_after(&byte, bb(1)));
    let words = ["a", "bc", ""].map(String::from);
    println!("{:?} {:?} {:?}", find(&words, "bc"), find(&words, "x"), find(&[], ""));
    println!("{}", boxed(Box::new(move |o| o.map_or(x, |y| *y * 10))));
    println!("{}", shared(&RefCell::new(vec![Some(Box::new(1)), None, Some(Box::new(2))])));
}
