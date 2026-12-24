//@ edition: 2024
// What a function wrote before a call that panics is there for whoever catches the panic further out, also if the
// function writes the same place again after the call.

use std::hint::black_box as bb;
use std::panic::{AssertUnwindSafe, catch_unwind};

/// Writes `out` only, or panics and writes nothing.
#[inline(never)]
fn check(out: &mut u64, k: u64) {
    if k > 3 {
        panic!("k = {k}");
    }
    *out = k;
}

#[inline(never)]
fn twice(x: &mut u64, k: u64) -> u64 {
    let mut out = 0;
    *x = 7;
    check(&mut out, k);
    *x = 8;
    out
}

#[inline(never)]
fn whole(x: &mut [u64; 8], from: &[u64; 8], k: u64) -> u64 {
    let mut out = 0;
    *x = *from;
    check(&mut out, k);
    *x = [k; 8];
    out
}

#[inline(never)]
fn in_a_loop(x: &mut u64, n: u64) -> u64 {
    let (mut out, mut sum) = (0, 0);
    for i in 0..n {
        *x = i;
        check(&mut out, i);
        sum += out;
    }
    *x = 100;
    sum
}

#[inline(never)]
fn one_way(x: &mut u64, k: u64) -> u64 {
    let mut out = 0;
    *x += 1;
    check(&mut out, k);
    if out == 2 {
        *x = 50;
    } else {
        *x = 60;
    }
    out
}

fn main() {
    std::panic::set_hook(Box::new(|_| {}));
    for k in [bb(1), bb(2), bb(9)] {
        let mut x = bb(3);
        let r = catch_unwind(AssertUnwindSafe(|| twice(&mut x, k))).ok();
        println!("{k} twice: {r:?} x = {x}");
        let mut x = bb([1; 8]);
        let r = catch_unwind(AssertUnwindSafe(|| whole(&mut x, &bb([5; 8]), k))).ok();
        println!("{k} whole: {r:?} x = {x:?}");
        let mut x = bb(3);
        let r = catch_unwind(AssertUnwindSafe(|| in_a_loop(&mut x, k))).ok();
        println!("{k} loop: {r:?} x = {x}");
        let mut x = bb(3);
        let r = catch_unwind(AssertUnwindSafe(|| one_way(&mut x, k))).ok();
        println!("{k} one way: {r:?} x = {x}");
    }
}
