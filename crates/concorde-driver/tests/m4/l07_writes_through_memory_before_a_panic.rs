//@ edition: 2024
// A function that only writes its result when it comes back, and something else, reached through a pointer in memory,
// before it panics. Whoever goes on after the panic has to see that write.

use std::hint::black_box as bb;
use std::panic::{AssertUnwindSafe, catch_unwind};

struct Ctx {
    p: *mut u64,
    q: *mut u64,
}

/// Comes back: writes `out` only. Panics: writes `*c.p`.
#[inline(never)]
fn fill(out: &mut [u64; 2], c: &Ctx, k: u64) {
    if k > 3 {
        unsafe { *c.p = k * 10 };
        std::panic::resume_unwind(Box::new(k));
    }
    out[0] = k;
    out[1] = unsafe { *c.q };
}

/// The same with a panic of the usual kind.
#[inline(never)]
fn fill_panic(out: &mut [u64; 2], c: &Ctx, k: u64) {
    if k > 3 {
        unsafe { *c.p = k * 11 };
        panic!("k = {k}");
    }
    out[0] = k;
    out[1] = unsafe { *c.q };
}

/// The landing pad (a `Drop`) reads `*x`, which was read before the call too.
struct Tell(*mut u64, u64);
impl Drop for Tell {
    #[inline(always)]
    fn drop(&mut self) {
        let now = unsafe { *self.0 };
        unsafe { *self.0 = now + self.1 };
    }
}

#[inline(never)]
fn in_drop(x: *mut u64, c: &Ctx, k: u64) -> u64 {
    let before = unsafe { *x };
    let _t = Tell(x, before * 1000);
    let mut out = [0; 2];
    fill(&mut out, c, k);
    out[0] + out[1] + before
}

#[inline(never)]
fn in_drop_panic(x: *mut u64, c: &Ctx, k: u64) -> u64 {
    let before = unsafe { *x };
    let _t = Tell(x, before * 1000);
    let mut out = [0; 2];
    fill_panic(&mut out, c, k);
    out[0] + out[1] + before
}

/// Behind `catch_unwind` in the same function.
#[inline(never)]
fn caught(x: *mut u64, c: &Ctx, k: u64) -> (u64, u64, u64) {
    let before = unsafe { *x };
    let mut out = [0; 2];
    let r = catch_unwind(AssertUnwindSafe(|| fill(&mut out, c, k)));
    (before, unsafe { *x }, out[0] + r.is_err() as u64 * 100)
}

/// A store before the call that the way back overwrites: the landing pad still needs it.
#[inline(never)]
fn stored(x: *mut u64, c: &Ctx, k: u64) -> u64 {
    unsafe { *x = 7 };
    let _t = Tell(x, 5000);
    let mut out = [0; 2];
    fill(&mut out, c, k);
    unsafe { *x = 8 };
    out[0] + out[1]
}

fn main() {
    std::panic::set_hook(Box::new(|_| {}));
    for k in [bb(2), bb(9)] {
        type F = fn(*mut u64, &Ctx, u64) -> u64;
        for (n, f) in [("drop", in_drop as F), ("drop, panic", in_drop_panic), ("stored", stored)] {
            let (mut x, mut y) = (bb(3u64), bb(4u64));
            let c = Ctx { p: &raw mut x, q: &raw mut y };
            let r = catch_unwind(AssertUnwindSafe(|| bb(f)(c.p, &c, k)));
            println!("{k} {n}: {:?} x = {x}", r.ok());
        }
        let (mut x, mut y) = (bb(3u64), bb(4u64));
        let c = Ctx { p: &raw mut x, q: &raw mut y };
        println!("{k} caught: {:?} x = {x}", caught(c.p, &c, k));
    }
}
