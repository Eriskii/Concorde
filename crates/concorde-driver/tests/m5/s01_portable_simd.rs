// core::simd (portable SIMD): arithmetic, float math, casts, saturating ops, masks and bitmasks, reductions and
// swizzles, which lower to the generic `simd_*` intrinsics.
#![feature(portable_simd)]
use core::simd::num::{SimdFloat, SimdInt, SimdUint};
use core::simd::prelude::*;
use std::simd::{StdFloat, simd_swizzle};

fn main() {
    let a = f32x4::from_array([1.5, -2.25, 3.75, -0.5]);
    let b = f32x4::from_array([0.25, 4.0, -1.5, 2.0]);
    println!("{:?}", a + b);
    println!("{:?}", a * b - a / b);
    println!("{:?}", a.abs());
    println!("{:?}", a.floor());
    println!("{:?}", a.ceil());
    println!("{:?}", a.round());
    println!("{:?}", a.trunc());
    println!("{:?}", a.abs().sqrt());
    println!("{:?}", a.mul_add(b, a));
    println!("{:?}", a.simd_max(b));
    println!("{:?}", a.simd_min(b));
    println!("{:?}", a.reduce_sum());
    println!("{:?}", a.reduce_max());
    let ai: i32x4 = a.cast();
    println!("{:?}", ai);
    let bi = i32x4::from_array([7, -9, 1 << 30, i32::MIN]);
    println!("{:?}", bi.cast::<f64>());
    println!("{:?}", bi.cast::<i8>());
    let u = u8x16::from_array([250, 1, 2, 3, 200, 100, 7, 8, 9, 10, 11, 255, 13, 14, 15, 16]);
    let v = u8x16::splat(10);
    println!("{:?}", u.saturating_add(v));
    println!("{:?}", u.saturating_sub(v));
    println!("{:?}", (u ^ v).leading_zeros());
    println!("{:?}", u.count_ones());
    println!("{:?}", u.reverse_bits());
    println!("{}", u.reduce_sum());
    println!("{}", u.reduce_max());
    println!("{}", u.reduce_xor());
    let m = u.simd_gt(v);
    println!("{:?}", m.to_bitmask());
    println!("{:?}", m.any());
    println!("{:?}", m.all());
    println!("{:?}", m.select(u, v));
    let s = i16x8::from_array([-32768, -1, 0, 1, 32767, 100, -100, 5]);
    println!("{:?}", s.saturating_add(i16x8::splat(30000)));
    println!("{:?}", s.abs());
    println!("{:?}", s.reduce_min());
    let sw: u8x4 = simd_swizzle!(u, [3, 0, 15, 7]);
    println!("{:?}", sw);
    println!("{:?}", u.rotate_elements_left::<3>());
    println!("{:?}", u.reverse());
    let (lo, hi) = u.interleave(v);
    println!("{:?} {:?}", lo, hi);
    let r: [u32; 4] = (bi.cast::<u32>() >> 3u32).to_array();
    println!("{:?}", r);
    let f64s = f64x2::from_array([2.5, -3.5]);
    println!("{:?}", f64s.round());
    println!("{:?}", f64s.cast::<i64>());
    println!("{:?}", f64x4::from_array([1.0, 2.0, 3.0, 4.0]).reduce_product());
}
