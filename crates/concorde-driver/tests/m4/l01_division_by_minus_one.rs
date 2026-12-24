// `MIN / -1` stops an x86-64 processor. The program tests for it, so the division must not run before that test, not even
// where the divisor is known to be -1 only after inlining (optfuzz seed 200026).
use std::hint::black_box;

#[inline(never)]
fn div(x: i32, m: u64) -> i32 {
    x.wrapping_add(x.wrapping_shl(m as u32).min(x.checked_div(u64::MAX as i32).unwrap_or(x)))
}

#[inline(never)]
fn rem(x: i64) -> i64 {
    x.checked_rem(-1).unwrap_or(7)
}

#[inline(never)]
fn all(xs: &[i64], keep: bool) -> i64 {
    let mut sum = 0i64;
    for &x in xs {
        let q = if x == i64::MIN { x } else { x / known(-1) };
        sum = sum.wrapping_mul(3) ^ if keep { q } else { x };
    }
    sum
}

#[inline(always)]
fn known(d: i64) -> i64 {
    d
}

fn main() {
    for x in [i32::MIN, i32::MIN + 1, -1, 0, 1, i32::MAX] {
        println!("{x}: {}", div(black_box(x), black_box(33)));
    }
    for x in [i64::MIN, i64::MIN + 1, -1, 0, 1, i64::MAX] {
        println!("{x}: {}", rem(black_box(x)));
    }
    let xs = [i64::MIN, 4, -9, i64::MAX, i64::MIN];
    println!("{} {}", all(black_box(&xs), black_box(true)), all(black_box(&xs), black_box(false)));
}
