// Operator outputs on associated types are the operator trait's `Output`, not the type of a literal operand:
// `(F::EXP_MASK ^ (F::SIGN_MASK >> 1)) >> 1` (compiler_builtins' generic `sqrt_round`, which the back end rejected) is
// `F::Int`, so code of that shape computes at the full width. (`f128::sqrt` itself is not compared: rustc's build calls
// the long-double `sqrtl`, which is `double` on this target, and prints register garbage.)
#![feature(f128, f16)]
use std::ops::{BitXor, Shl, Shr, Sub};

trait Int: Copy + BitXor<Output = Self> + Shr<i32, Output = Self> + Shr<u32, Output = Self> + Shl<u32, Output = Self>
    + Sub<Output = Self> + std::fmt::LowerHex
{
}
impl Int for u64 {}
impl Int for u128 {}

trait Float {
    type Int: Int;
    const EXP_MASK: Self::Int;
    const SIGN_MASK: Self::Int;
}
impl Float for f64 {
    type Int = u64;
    const EXP_MASK: u64 = 0x7ff0_0000_0000_0000;
    const SIGN_MASK: u64 = 0x8000_0000_0000_0000;
}
impl Float for f128 {
    type Int = u128;
    const EXP_MASK: u128 = 0x7fff << 112;
    const SIGN_MASK: u128 = 1 << 127;
}

fn mid<F: Float>() -> F::Int {
    let mut e = F::EXP_MASK >> 1u32;
    e = e ^ ((F::EXP_MASK ^ (F::SIGN_MASK >> 1)) >> 1);
    e
}

fn shifted<F: Float>(x: F::Int) -> F::Int {
    ((x ^ (F::SIGN_MASK >> 2)) >> 3) - (F::EXP_MASK >> 60u32)
}

fn main() {
    println!("{:x} {:x}", mid::<f64>(), mid::<f128>());
    println!("{:x} {:x}", shifted::<f64>(0x1234_5678_9abc_def0), shifted::<f128>(0x1234_5678_9abc_def0 << 64));
    for x in [2.0f64, 1e300, 5e-324] {
        println!("{:x}", x.sqrt().to_bits());
    }
}
