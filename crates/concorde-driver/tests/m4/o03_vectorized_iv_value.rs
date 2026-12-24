// A vectorized loop that stores the value of its counter or of the counter's increment: every lane has its own value
// (the vectorizer splatted the increment from the scalar loop, which had not run yet).
use std::hint::black_box as bb;

#[inline(never)]
fn plus_one(d: &mut [u64]) {
    for i in 0..d.len() {
        d[i] = i as u64 + 1;
    }
}
#[inline(never)]
unsafe fn next(d: *mut u64, n: usize) {
    let mut i = 0;
    while i < n {
        let j = i + 1;
        unsafe { *d.add(i) = j as u64 };
        i = j;
    }
}
#[inline(never)]
unsafe fn same(d: *mut u64, n: usize) {
    let mut i = 0;
    while i < n {
        unsafe { *d.add(i) = i as u64 };
        i += 1;
    }
}
#[inline(never)]
fn next_plus(d: &mut [u64], s: &[u64]) {
    let mut i = 0;
    while i < d.len().min(s.len()) {
        let j = i + 1;
        d[i] = s[i] ^ j as u64;
        i = j;
    }
}
#[inline(never)]
fn running(d: &mut [u32], s: &[u32]) -> u32 {
    let mut t = 0u32;
    for (d, s) in d.iter_mut().zip(s) {
        t = t.wrapping_add(*s);
        *d = t;
    }
    t
}
#[inline(never)]
fn sum_of_next(s: &[u64]) -> u64 {
    let (mut t, mut i) = (0u64, 0);
    while i < s.len() {
        let j = i + 1;
        t = t.wrapping_add(s[i]).wrapping_add(j as u64);
        i = j;
    }
    t
}

fn main() {
    for n in [0usize, 1, 7, 8, 9, 31, 33] {
        let (mut a, s) = (vec![0u64; n], vec![5u64; n]);
        plus_one(bb(&mut a));
        println!("{a:?}");
        a.fill(0);
        unsafe { next(bb(a.as_mut_ptr()), n) };
        println!("{a:?}");
        a.fill(0);
        unsafe { same(bb(a.as_mut_ptr()), n) };
        println!("{a:?}");
        next_plus(bb(&mut a), bb(&s));
        println!("{a:?} {}", sum_of_next(bb(&s)));
        let (mut b, s) = (vec![0u32; n], vec![3u32; n]);
        println!("{} {b:?}", running(bb(&mut b), bb(&s)));
    }
}
