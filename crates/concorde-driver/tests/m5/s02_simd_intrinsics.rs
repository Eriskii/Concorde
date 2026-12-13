// The generic `simd_*` intrinsics on `repr(simd)` types of the program's own: ordered reductions start from their
// accumulator, `simd_scatter` stores the lanes of its first argument (pointer lanes too), `simd_select_bitmask` takes
// an integer or byte-array mask and keeps the third argument's lanes where a bit is clear, funnel shifts, gathers
// and bitmasks.
#![feature(repr_simd, core_intrinsics)]
#![allow(non_camel_case_types, internal_features)]

use std::intrinsics::simd::*;

#[repr(simd)]
#[derive(Clone, Copy)]
struct i32x4([i32; 4]);

#[repr(simd)]
#[derive(Clone, Copy)]
struct u32x4([u32; 4]);

#[repr(simd)]
#[derive(Clone, Copy)]
struct u8x8([u8; 8]);

#[repr(simd)]
#[derive(Clone, Copy)]
struct f32x4([f32; 4]);

#[repr(simd)]
#[derive(Clone, Copy)]
struct ptrx4([*const f32; 4]);

#[repr(simd)]
#[derive(Clone, Copy)]
struct mptrx4([*mut *const f32; 4]);

/// The lanes of a vector as an array (a `repr(simd)` type cannot derive `Debug`: rustc 1.99.1 ICEs on its field
/// projections).
fn lanes<V, T: Copy, const N: usize>(v: V) -> [T; N] {
    assert_eq!(std::mem::size_of::<V>(), std::mem::size_of::<[T; N]>());
    unsafe { std::mem::transmute_copy(&v) }
}

fn main() {
    unsafe {
        let x = i32x4([1, -2, 3, 4]);
        let add: i32 = simd_reduce_add_ordered(x, -1);
        let mul: i32 = simd_reduce_mul_ordered(x, -1);
        let uadd: i32 = simd_reduce_add_unordered(x);
        let f = f32x4([1., -2., 3., 4.]);
        let fadd: f32 = simd_reduce_add_ordered(f, 1.);
        let fmul: f32 = simd_reduce_mul_ordered(f, 2.);
        println!("{add} {mul} {uadd} {fadd} {fmul}");

        let a = i32x4([10, 20, 30, 40]);
        let b = i32x4([1, 2, 3, 4]);
        let r: i32x4 = simd_select_bitmask(0b0101u8, a, b);
        let r2: i32x4 = simd_select_bitmask([0b1010u8], a, b);
        println!("{:?} {:?}", lanes::<_, i32, 4>(r), lanes::<_, i32, 4>(r2));
        let m = i32x4([-1, 0, -1, -1]);
        let bits: u8 = simd_bitmask(m);
        let arr: [u8; 1] = simd_bitmask(m);
        println!("{bits:#b} {arr:?}");

        let hi = u32x4([0x1234_5678, 1, 0xFFFF_FFFF, 7]);
        let lo = u32x4([0x9ABC_DEF0, 0x8000_0000, 0, 9]);
        let sh = u32x4([8, 1, 36, 0]);
        let l: u32x4 = simd_funnel_shl(hi, lo, sh);
        let r: u32x4 = simd_funnel_shr(hi, lo, sh);
        println!("{:x?} {:x?}", lanes::<_, u32, 4>(l), lanes::<_, u32, 4>(r));
        let bytes = u8x8([0x81, 2, 3, 4, 5, 6, 7, 0xF0]);
        let n: u8x8 = simd_funnel_shl(bytes, bytes, u8x8([1, 2, 3, 4, 5, 6, 7, 8]));
        println!("{:x?}", lanes::<_, u8, 8>(n));

        let data = [0f32, 1., 2., 3., 4., 5., 6., 7.];
        let mut y: [*const f32; 8] = std::array::from_fn(|i| &data[i] as *const f32);
        let mask = i32x4([-1, -1, 0, -1]);
        let base = y.as_mut_ptr();
        let at = mptrx4([base, base.add(2), base.add(4), base.add(6)]);
        let vals = ptrx4([y[7], y[6], y[5], y[1]]);
        simd_scatter(vals, at, mask);
        println!("{:?}", y.iter().map(|&p| *p).collect::<Vec<_>>());
        let src = ptrx4([&data[1], &data[3], &data[5], &data[7]]);
        let g: f32x4 = simd_gather(f32x4([-1.; 4]), src, i32x4([-1, 0, -1, 0]));
        println!("{:?}", lanes::<_, f32, 4>(g));
    }
}
