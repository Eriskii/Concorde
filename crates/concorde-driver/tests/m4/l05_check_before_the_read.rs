//! A loop calls a function that does not come back if a pointer must not be read. The read stays behind the call.

use std::hint::black_box as bb;

#[inline(never)]
fn panics_at_null(p: *const u64, i: u64) {
    if p.is_null() {
        panic!("null in round {i}");
    }
}

#[inline(never)]
fn exits_at_null(p: *const u64, i: u64) {
    if p.is_null() {
        println!("null in round {i}");
        std::process::exit(7);
    }
}

#[inline(never)]
fn sum(p: *const u64, n: u64, k: u64, check: u64) -> u64 {
    let (mut s, mut i) = (check, 0);
    loop {
        panics_at_null(p, i);
        s = s.wrapping_add(unsafe { *p });
        if s & k != 0 {
            s ^= unsafe { *p }.rotate_left(9);
        }
        i += 1;
        if i >= n {
            return s;
        }
    }
}

#[inline(never)]
fn last_sum(p: *const u64, n: u64, k: u64) -> u64 {
    let (mut s, mut i) = (0, 0);
    loop {
        exits_at_null(p, i);
        s = u64::wrapping_add(s, unsafe { *p });
        if s & k != 0 {
            s ^= unsafe { *p }.rotate_left(9);
        }
        i += 1;
        if i >= n {
            return s;
        }
    }
}

/// The read is of an element whose index the function checks.
#[inline(never)]
fn elements(v: &[u64], at: usize, n: u64) -> u64 {
    #[inline(never)]
    fn check(at: usize, len: usize) {
        assert!(at < len, "{at} of {len}");
    }
    let (mut s, mut i) = (0, 0);
    loop {
        check(at, v.len());
        s = u64::rotate_left(s, 3) ^ unsafe { *v.get_unchecked(at) };
        i += 1;
        if i >= n {
            return s;
        }
    }
}

fn main() {
    std::panic::set_hook(Box::new(|p| println!("{}", p.location().unwrap().line())));
    let x = bb(12345u64);
    println!("{} {}", sum(&x, bb(9), bb(4), 0), last_sum(&x, bb(9), bb(4)));
    println!("{:?}", std::panic::catch_unwind(|| sum(bb(std::ptr::null()), bb(9), bb(4), 1)).is_err());
    let v = bb(vec![3u64, 5, 7]);
    println!("{}", elements(&v, bb(2), bb(5)));
    println!("{:?}", std::panic::catch_unwind(|| elements(bb(&v), bb(1 << 40), bb(5))).is_err());
    println!("{}", last_sum(bb(std::ptr::null()), bb(9), bb(4)));
}
