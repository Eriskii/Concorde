// Lowering gaps of tests/ui's long tail:
// - a `match` on a scrutinee of type `!` (`match return () { () => .. }`: "fields of !");
// - fields of a variant a single-variant layout leaves out (`B(Empty)`, `Some` of `Option<!>`: "field 0 out of
//   range"), in code that cannot run;
// - `&x as &U` that coerces by dereferencing (`&String as &str`, `&Box<[i32]> as &[_]`: "unsize String to str");
// - the `*_fast` float intrinsics; `simd_minimum_number_nsz` / `simd_maximum_number_nsz` with a signaling NaN lane
//   (the other lane, where libm's `fminf` gave a NaN);
// - `mem::zeroed` / `mem::uninitialized` / `assume_init` of types rustc accepts (the checks pass silently).
#![feature(never_type, core_intrinsics, repr_simd)]
#![allow(unreachable_code, unreachable_patterns, dead_code, deprecated, invalid_value, internal_features)]

use std::intrinsics::{fadd_fast, fdiv_fast, fmul_fast, frem_fast, fsub_fast};
use std::intrinsics::simd::{simd_maximum_number_nsz, simd_minimum_number_nsz};
use std::mem::{self, MaybeUninit};

enum Empty {}

enum Test1 {
    A(u8),
    B(Empty),
}

enum Test2 {
    A(u8),
    B(Empty),
    C,
}

fn none() -> Option<Empty> {
    None
}

trait Name {
    fn name() -> &'static str;
}

impl Name for ! {
    fn name() -> &'static str {
        "!"
    }
}

fn maybe_name<T: Name>(o: Option<T>) -> &'static str {
    match o {
        Some(_) => T::name(),
        None => "none",
    }
}

fn never_scrutinee() {
    for _ in match return () {
        () => Some(0),
    } {}
    println!("not reached");
}

#[repr(simd)]
#[derive(Copy, Clone)]
struct F32x4([f32; 4]);

#[inline(never)]
fn fast(a: f64, b: f64) -> [f64; 5] {
    unsafe { [fadd_fast(a, b), fsub_fast(a, b), fmul_fast(a, b), fdiv_fast(a, b), frem_fast(a, b)] }
}

struct Wrap(Vec<u8>);

impl std::ops::Deref for Wrap {
    type Target = Vec<u8>;
    fn deref(&self) -> &Vec<u8> {
        &self.0
    }
}

fn main() {
    if let Some(x) = none() {
        let _ = Test1::B(x);
    }
    if let Some(x) = none() {
        let _ = Test2::B(x);
    }
    let _ = Test1::A(1);
    let _ = Test2::C;
    println!("{} {}", <!>::name(), maybe_name(None::<!>));
    never_scrutinee();
    println!("after never");

    let s = "hello".to_owned();
    let r = &s as &str;
    let b: Box<[i32]> = vec![1, 2, 3].into_boxed_slice();
    let sl = &b as &[_];
    let w = Wrap(vec![9, 8]);
    let ws = &w as &[u8];
    let rr = &&"nested";
    println!("{} {:?} {:?} {}", r, sl, ws, rr as &str);
    println!("{}", (&b as &[_]).iter().sum::<i32>());

    println!("{:?}", fast(10.0, 4.0));
    let snan = f32::from_bits(f32::NAN.to_bits() - 1);
    let x = F32x4([1.0, 2.0, -3.0, 4.0]);
    let n = F32x4([f32::NAN, snan, snan, 0.5]);
    let (lo, hi): ([f32; 4], [f32; 4]) =
        unsafe { (mem::transmute(simd_minimum_number_nsz(x, n)), mem::transmute(simd_maximum_number_nsz(n, x))) };
    println!("{:?} {:?}", lo, hi);

    unsafe {
        let z: (u32, Option<&u8>, [bool; 2]) = mem::zeroed();
        println!("{:?}", z);
        let u: MaybeUninit<bool> = mem::uninitialized();
        let _ = u;
        let one = MaybeUninit::new(5u64).assume_init();
        let unit: () = mem::uninitialized();
        println!("{one} {unit:?}");
    }
}
