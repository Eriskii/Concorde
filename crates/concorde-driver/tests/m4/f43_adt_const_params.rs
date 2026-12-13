// Const parameters of types other than integers, `bool` and `char` (`adt_const_params`, `unsized_const_params`): the
// argument stays an unevaluated const in the instance and is evaluated where the parameter is used (a string, a byte
// string coerced to a slice, a struct, a const item, a SIMD index vector; tests/ui `slice-const-param`, `simd/shuffle`,
// `monomorphize-shuffle-index`).
#![feature(adt_const_params, unsized_const_params, repr_simd, intrinsics, core_intrinsics)]
#![allow(incomplete_features, internal_features)]

use std::marker::ConstParamTy;

fn with_str<const S: &'static str>() -> &'static str {
    S
}
fn with_bytes<const B: &'static [u8]>() -> &'static [u8] {
    B
}
#[derive(ConstParamTy, PartialEq, Eq, Debug)]
struct Pt {
    x: i32,
    y: i32,
}
fn with_pt<const P: Pt>() -> i32 {
    P.x * 10 + P.y
}
fn pair<T: std::fmt::Debug, const S: &'static str>(t: T) -> String {
    format!("{t:?}/{S}")
}
#[derive(ConstParamTy, PartialEq, Eq)]
struct MyStr(str);
impl MyStr {
    const fn new(s: &'static str) -> &'static MyStr {
        unsafe { std::mem::transmute(s) }
    }
}
fn with_my_str<const S: &'static MyStr>() -> &'static str {
    &S.0
}
const GREETING: &str = "hi there";

#[derive(Copy, Clone, ConstParamTy, PartialEq, Eq)]
#[repr(simd)]
struct Simd<T, const N: usize>([T; N]);
#[rustc_intrinsic]
unsafe fn simd_shuffle_const_generic<T, U, const I: &'static [u32]>(a: T, b: T) -> U;
unsafe fn shuffle4<const IDX: Simd<u32, 4>, T, U>(x: T, y: T) -> U {
    std::intrinsics::simd::simd_shuffle(x, y, IDX)
}
const IDX: &[u32] = &[3, 0, 6, 5];

fn main() {
    println!("{} {} {}", with_str::<"Rust">(), with_str::<"ℇ㇈↦">(), with_str::<GREETING>());
    println!("{:?} {}", with_bytes::<b"AAAA">(), with_bytes::<b"">().len());
    println!("{} {}", with_pt::<{ Pt { x: 3, y: 4 } }>(), with_pt::<{ Pt { x: -1, y: 0 } }>());
    println!("{} {}", pair::<u8, "a">(5), pair::<&str, "b">("x"));
    println!("{}", with_my_str::<{ MyStr::new("hello") }>());
    let a = Simd::<u8, 4>([10, 11, 12, 13]);
    let b = Simd::<u8, 4>([20, 21, 22, 23]);
    unsafe {
        let x: Simd<u8, 4> = simd_shuffle_const_generic::<_, _, IDX>(a, b);
        let y: Simd<u8, 2> = simd_shuffle_const_generic::<_, _, { &[7, 1] }>(a, b);
        let z: Simd<u8, 4> = shuffle4::<{ Simd([1, 2, 5, 7]) }, _, _>(a, b);
        let (x, y, z): ([u8; 4], [u8; 2], [u8; 4]) =
            (std::mem::transmute(x), std::mem::transmute(y), std::mem::transmute(z));
        println!("{x:?} {y:?} {z:?}");
    }
}
