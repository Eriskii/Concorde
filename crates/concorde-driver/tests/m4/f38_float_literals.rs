// Float literals and patterns: an `f32` literal rounds once from its text (through an `f64` it rounded twice:
// `9007199791611905.0` printed `9007199000000000`); an integer literal with an `f16` / `f128` suffix (`1f16`) is that
// float's bits (it was the integer); `f16` constants in patterns compare with `==` (`0.0` matches `-0.0`).
#![feature(f16, f128)]

fn const_mir() -> f32 {
    9007199791611905.0
}

const Z: f16 = 0.0;
const NZ: f16 = -0.0;

fn main() {
    println!("{} {}", const_mir(), "9007199791611905.0".parse::<f32>().unwrap());
    println!("{} {}", 16777217.0f32, 0.1f32 + 0.2f32);
    println!("{:#x} {:#x} {:#x}", (1f16).to_bits(), (2.5f16).to_bits(), (3f128).to_bits());
    println!("{} {}", matches!(Z, NZ), matches!(NZ, Z));
    let x: f16 = std::hint::black_box(-0.0);
    match x {
        Z => println!("zero"),
        _ => println!("other"),
    }
}
