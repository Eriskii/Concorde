// `f16` conversions and arithmetic, as constants and at run time. Targets without half-precision instructions
// (x86-64) call compiler_builtins for them.
#![feature(f16)]
use std::hint::black_box as bb;

const WIDE: f32 = 1.5f16 as f32;
const WIDER: f64 = 1.5f16 as f64;
const FROM_F32: f16 = 2.5f32 as f16;
const FROM_F64: f16 = 2.5f64 as f16;
const QUOTIENT: f16 = -1.0f16 / 0.0f16;
const SUM: f16 = 1.5f16 + 2.0f16;
const LESS: bool = 1.5f16 < 2.0f16;

#[inline(never)]
fn widen(x: f16) -> (u32, u64) {
    ((x as f32).to_bits(), (x as f64).to_bits())
}

#[inline(never)]
fn narrow(x: f64) -> (u16, u16) {
    ((x as f32 as f16).to_bits(), (x as f16).to_bits())
}

#[inline(never)]
fn mixed(a: f16, x: f64, b: f16, n: i32) -> f64 {
    // Values that live across the conversions, in both register classes.
    let s = (a + b) as f64 * x;
    s + n as f64 + (a as f32 * b as f32) as f64
}

fn main() {
    println!("{:x} {:x}", WIDE.to_bits(), WIDER.to_bits());
    println!("{:x} {:x}", FROM_F32.to_bits(), FROM_F64.to_bits());
    println!("{:x} {:x} {LESS}", QUOTIENT.to_bits(), SUM.to_bits());
    for bits in [0u16, 0x8000, 1, 0x3ff, 0x400, 0x3c00, 0x3e00, 0xc100, 0x7bff, 0x7c00, 0xfc00] {
        let (s, d) = widen(bb(f16::from_bits(bits)));
        println!("{bits:x}: {s:x} {d:x}");
    }
    // Ties, subnormal results, overflow to infinity, and values that rounding twice would get wrong.
    for x in [0.1, 1.00048828125, 1.00146484375, 5.960464477539063e-8, 6.103515625e-5, 65504.0, 65519.0, 65520.0, -2.5]
    {
        println!("{x}: {:x?}", narrow(bb(x)));
    }
    println!("{:x?}", narrow(bb(1.000488281250001)));
    println!("{}", mixed(bb(1.5), bb(3.25), bb(-0.25), bb(7)));
    println!("{} {}", bb(1.5f16) < bb(2.0f16), bb(f16::NAN) == bb(f16::NAN));
}
