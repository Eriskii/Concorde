//@ edition: 2024
// What a function writes before it panics is seen by whoever goes on: a landing pad, a `Drop`, or the caller behind
// `catch_unwind`.

use std::cell::Cell;
use std::hint::black_box as bb;
use std::panic::{AssertUnwindSafe, catch_unwind};

/// Only writes on the way that does not come back.
#[inline(never)]
fn write_and_panic(x: &mut u64, k: u64) -> u64 {
    if k > 3 {
        *x = k * 10;
        panic!("k = {k}");
    }
    *x + k
}

#[inline(never)]
fn write_cell(x: &Cell<u64>, k: u64) -> u64 {
    if k > 3 {
        x.set(k * 7);
        panic!("k = {k}");
    }
    x.get() + k
}

struct Tell<'a>(&'a Cell<u64>);
impl Drop for Tell<'_> {
    fn drop(&mut self) {
        println!("dropped with {}", self.0.get());
    }
}

/// The caller itself catches it.
#[inline(never)]
fn catches(k: u64) -> (u64, bool) {
    let mut x = 1;
    let r = catch_unwind(AssertUnwindSafe(|| write_and_panic(&mut x, k)));
    (x, r.is_err())
}

/// The landing pad reads it.
#[inline(never)]
fn drops(k: u64) -> u64 {
    let x = Cell::new(5);
    let _tell = Tell(&x);
    write_cell(&x, k)
}

/// An argument of the caller.
#[inline(never)]
fn through(x: &mut [u64; 3], k: u64) -> u64 {
    struct Put<'a>(&'a Cell<u64>, *const u64);
    impl Drop for Put<'_> {
        fn drop(&mut self) {
            self.0.set(unsafe { self.1.read() });
        }
    }
    let seen = Cell::new(0);
    x[1] = k + 100;
    let p = &raw mut x[1];
    let r = catch_unwind(AssertUnwindSafe(|| {
        let _put = Put(&seen, p);
        write_and_panic(unsafe { &mut *p }, k)
    }));
    seen.get() * 1000 + x[1] + r.unwrap_or(0)
}

/// The pointer gets out only on that way.
static mut KEPT: *mut u64 = std::ptr::null_mut();
#[inline(never)]
fn keep_and_panic(x: &mut u64, k: u64) -> u64 {
    if k > 3 {
        unsafe { KEPT = x };
        panic!("k = {k}");
    }
    *x
}
#[inline(never)]
fn write_kept(v: u64) {
    unsafe {
        if !KEPT.is_null() {
            *KEPT = v;
        }
    }
}
#[inline(never)]
fn gets_out(k: u64) -> u64 {
    let mut x = 3;
    let p = &raw mut x;
    let r = catch_unwind(AssertUnwindSafe(|| keep_and_panic(unsafe { &mut *p }, k)));
    write_kept(77);
    let y = unsafe { p.read() };
    unsafe { KEPT = std::ptr::null_mut() };
    y + r.unwrap_or(1000)
}

fn main() {
    std::panic::set_hook(Box::new(|_| {}));
    for k in [bb(2), bb(9)] {
        println!("{k}: {:?}", catches(k));
        println!("{k}: {:?}", catch_unwind(|| drops(k)).ok());
        println!("{k}: {}", through(&mut bb([1, 2, 3]), k));
        println!("{k}: {}", gets_out(k));
    }
}
