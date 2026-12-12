// f128: literals (correctly rounded from their decimal text), arithmetic, comparisons with NaN, negation, and casts to
// and from integers, f16, f32 and f64. Printed as bits (f128's Display is not in core yet).
#![feature(f128, f16)]
use std::hint::black_box;

fn b(x: f128) -> String {
    format!("{:032x}", x.to_bits())
}

fn main() {
    let xs: [f128; 7] = [0.1, 3.14159265358979323846264338327950288, -2.5, 1e300, 1e-4900, 6.0e4931, -0.0];
    for i in 0..7 {
        let (x, y) = (black_box(xs[i]), black_box(xs[(i + 2) % 7]));
        println!("x {} y {}", b(x), b(y));
        println!("  + {} - {} * {} / {}", b(x + y), b(x - y), b(x * y), b(x / y));
        // Not `%`: rustc 1.99.1 calls `fmodl` for it, which is the `f64` one on this target (garbage results).
        println!("  neg {}", b(-x));
        println!("  < {} <= {} > {} >= {} == {} != {}", x < y, x <= y, x > y, x >= y, x == y, x != y);
        println!("  as f64 {} f32 {} i64 {} u8 {} i128 {}", x as f64, x as f32, x as i64, x as u8, x as i128);
        println!("  f16 {:04x}", (x as f16).to_bits());
    }
    let nan = black_box(f128::NAN);
    println!("nan {} {} {} {}", nan == nan, nan < 1.0, nan as i32, (nan as f64).is_nan());
    for v in [0i64, 1, -7, i64::MAX, i64::MIN] {
        println!("from i64 {}", b(v as f128));
    }
    for v in [0u128, 1, u128::MAX] {
        println!("from u128 {}", b(v as f128));
    }
    println!("from f64 {} f32 {} f16 {}", b(0.1f64 as f128), b(1e30f32 as f128), b(1.5f16 as f128));
}
