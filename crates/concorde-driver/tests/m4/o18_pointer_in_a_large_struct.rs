// A function that writes on behind its argument, through a pointer kept in a struct too large to be taken apart: its
// callers must read what lies behind the first element again.
use std::hint::black_box as bb;

/// More than what is copied field by field.
#[derive(Clone, Copy)]
struct State {
    p: *mut u64,
    r: [u64; 20],
}

/// The pointer that moves on stays in memory, in a struct that is copied as a whole now and then.
#[inline(never)]
fn fill(x: &mut [u64; 4], v: u64, n: u64, k: u64) {
    let mut at = State { p: x.as_mut_ptr(), r: [n, k, v, 1, n, k, v, 2, n, k, v, 3, n, k, v, 4, n, k, v, 5] };
    let mut old = at;
    loop {
        unsafe {
            *at.p = v;
            at.p = at.p.add(1);
        }
        at.r[3] += 1;
        if at.r[3] == k {
            old = at;
        }
        if old.r[3] == v || at.r[3] > n {
            break;
        }
    }
}

#[inline(never)]
fn caller(v: u64, n: u64) -> (u64, u64) {
    let mut x = [1, 2, 3, 4];
    x[1] = v ^ 5;
    let before = x[1];
    fill(&mut x, v, n, 3);
    (before, x[1])
}

fn main() {
    println!("{:?}", caller(bb(9), bb(3)));
    println!("{:?}", caller(bb(9), bb(1)));
}
