// An optimized build (`-O`: debug assertions and overflow checks off). The user crate's `debug_assertions`,
// `overflow_checks` and `ub_checks` cfgs are off, its arithmetic wraps (shift amounts modulo the width), and so does
// std's `#[rustc_inherit_overflow_checks]` arithmetic (`Add::add`, `Step::forward`, `Sum`, `pow`,
// `next_power_of_two`); division by zero still panics.
//@ compile-flags: -O
#![feature(cfg_overflow_checks, cfg_ub_checks)]
#![allow(arithmetic_overflow)]

use std::hint::black_box as bb;
use std::ops::{Add, Mul, Neg, Shl, Shr, Sub};

#[cfg(debug_assertions)]
fn mode() -> &'static str {
    "debug"
}

#[cfg(not(debug_assertions))]
fn mode() -> &'static str {
    "release"
}

fn wrap<T: Add<Output = T> + Copy>(a: T, b: T) -> T {
    a + b
}

fn main() {
    println!("{} {} {} {}", mode(), cfg!(overflow_checks), cfg!(ub_checks), cfg!(debug_assertions));
    debug_assert!(bb(false), "not in an optimized build");

    // The user's own arithmetic.
    let (a, b) = (bb(250u8), bb(10u8));
    println!("{} {} {}", a + b, b - a, a * b);
    let m = bb(i8::MIN);
    println!("{} {} {}", -m, m - 1, m * -1);
    println!("{} {} {}", bb(1u8) << bb(9u32), bb(256u32) >> bb(36u8), bb(-8i64) >> bb(65u64));
    let mut x = bb(u16::MAX);
    x += 2;
    x *= 3;
    println!("{x} {}", wrap(bb(u32::MAX), 7));
    let big = bb(u128::MAX);
    println!("{} {} {}", big + 2, bb(i128::MIN) - 1, bb(i128::MAX) * 3);
    println!("{} {}", bb(1u128) << bb(130u32), bb(1u64) << bb(200u128));

    // std's inheriting functions.
    println!("{} {} {}", u8::add(bb(0xff), 1), u8::sub(bb(0), 1), u8::mul(bb(0xff), 2));
    println!("{} {} {}", i8::neg(bb(-0x80)), u8::shl(bb(1), 9), u8::shr(bb(2), 9));
    let mut it = bb(u8::MAX)..;
    println!("{} {}", it.next().unwrap(), it.next().unwrap());
    println!("{} {}", [1i32, i32::MAX].iter().sum::<i32>(), [2i32, i32::MAX].iter().product::<i32>());
    println!("{} {}", bb(3u8).pow(6), bb(200u8).next_power_of_two());
    println!("{}", ((1u128 << 127) + 1).next_power_of_two());

    // Not an overflow check: still panics.
    let r = std::panic::catch_unwind(|| bb(1u32) / bb(0u32));
    println!("{}", r.is_err());
}
