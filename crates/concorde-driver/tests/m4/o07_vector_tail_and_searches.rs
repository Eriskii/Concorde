//! Loops the optimizer runs in vectors, where the last iterations and the memory around an array matter.
use std::hint::black_box as bb;

/// A store under a condition behind one without: the last vector repeats iterations, and must not undo theirs.
#[inline(never)]
fn mark(a: &mut [u8], limit: u32) {
    for x in a.iter_mut() {
        *x = 4;
        if limit != 111 {
            *x = u8::MAX;
        }
    }
}

#[inline(never)]
fn mark_some(a: &mut [u8], b: &[u8]) {
    for (x, &y) in a.iter_mut().zip(b) {
        *x = 7;
        if y > 100 {
            *x = y;
        }
    }
}

#[inline(never)]
fn position(a: &[u8], v: u8) -> Option<usize> {
    a.iter().position(|&x| x == v)
}

#[inline(never)]
fn any(a: &[u32], v: u32) -> bool {
    a.iter().any(|&x| x == v)
}

#[inline(never)]
fn all_digits(a: &[u8]) -> bool {
    a.iter().all(u8::is_ascii_digit)
}

#[inline(never)]
fn first_large(a: &[f64], k: f64) -> usize {
    let mut i = 0;
    while i < a.len() && a[i] <= k {
        i += 1;
    }
    i
}

#[inline(never)]
fn to_float(a: &[u8], o: &mut [f32]) {
    for (o, &a) in o.iter_mut().zip(a) {
        *o = a as f32;
    }
}

#[inline(never)]
fn bits(a: &[u64]) -> u32 {
    a.iter().map(|x| x.count_ones()).sum()
}

fn main() {
    let mut sum = 0u64;
    let mut add = |x: u64| sum = sum.wrapping_mul(31).wrapping_add(x);
    for n in 0..70 {
        let mut a = vec![0u8; n];
        mark(&mut a, bb(5));
        assert!(a.iter().all(|&x| x == u8::MAX), "mark {n}: {a:?}");
        mark(&mut a, bb(111));
        assert!(a.iter().all(|&x| x == 4), "mark {n}: {a:?}");
        let b: Vec<u8> = (0..n).map(|i| (i * 37) as u8).collect();
        let mut c = vec![0u8; n];
        mark_some(&mut c, &b);
        for i in 0..n {
            assert_eq!(c[i], if b[i] > 100 { b[i] } else { 7 }, "mark_some {n} {i}");
        }
        let mut f = vec![0f32; n];
        to_float(&b, &mut f);
        for i in 0..n {
            assert_eq!(f[i], (b[i] as i32) as f32, "to_float {n} {i}");
        }
        let w: Vec<u64> = (0..n as u64).map(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15)).collect();
        add(bits(&w) as u64);
    }
    // What is searched for also lies right before and behind the array.
    let mut bytes = vec![b'x'; 600];
    let mut words = vec![9u32; 600];
    for &start in &[0, 1, 7, 16, 63, 65] {
        for &len in &[0, 1, 15, 16, 17, 40, 41, 100, 129, 400] {
            let end = start + len;
            bytes[start..end].fill(b'5');
            words[start..end].fill(3);
            let (a, w) = (&bytes[start..end], &words[start..end]);
            assert_eq!(position(a, bb(b'x')), None, "{start} {len}");
            assert!(!any(w, bb(9)) && all_digits(a), "{start} {len}");
            for &at in [0, 1, 14, 15, 16, 17, 31, 47, 48, 80, 99, 128, 399].iter().filter(|&&at| at < len) {
                bytes[start + at] = b'y';
                words[start + at] = 8;
                let (a, w) = (&bytes[start..end], &words[start..end]);
                assert_eq!(position(a, bb(b'y')), Some(at), "{start} {len}");
                assert!(any(w, bb(8)) && !all_digits(a), "{start} {len} {at}");
                bytes[start + at] = b'5';
                words[start + at] = 3;
            }
            bytes[start..end].fill(b'x');
            words[start..end].fill(9);
        }
    }
    let d: Vec<f64> = (0..300).map(|i| i as f64 / 2.0).collect();
    for k in 0..310 {
        add(first_large(&d[k.min(5)..], bb(k as f64 / 2.0)) as u64);
    }
    println!("{sum:x}");
}
