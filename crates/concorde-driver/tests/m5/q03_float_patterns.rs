// `f16` and `f128` in patterns and integer literals: literal and range patterns compare as floats (an `f128` bound
// from a literal, also one a macro wrote, or from a const of all 128 bits), and an integer literal of a float type
// (`1f16`, `3f128`) is that float, at run time and in a const.
#![feature(f16, f128)]

macro_rules! yes {
    ($x:expr, $($p:tt)+) => {
        match $x {
            $($p)+ => true,
            _ => false,
        }
    };
}

const E128: f128 = 1.5f128 + f128::EPSILON;
const ONE16: u16 = (1f16).to_bits();

fn kind128(x: f128) -> &'static str {
    match x {
        f128::NEG_INFINITY => "-inf",
        ..-1.0 => "below -1",
        -1.0..=1.0 => "unit",
        1.5 => "one and a half",
        _ => "above",
    }
}

fn kind16(x: f16) -> &'static str {
    match x {
        0.0 => "zero",
        ..0.0 => "negative",
        0.0..1.0 => "fraction",
        _ => "big",
    }
}

fn main() {
    println!("{} {} {}", (1f16).to_bits(), (12f16).to_bits(), ONE16);
    println!("{:x} {:x}", (1f128).to_bits(), (3f128).to_bits());
    println!("{} {} {}", yes!(1.5f128, ..E128), yes!(1.5f128, ..1.5f128), yes!(f128::NEG_INFINITY, ..=1.0f128));
    println!("{} {}", yes!(1.6f128, ..=-1.5f128), yes!(-2.0f128, ..-1.5f128));
    for x in [f128::NEG_INFINITY, -3.0, -0.5, 1.5, 7.0] {
        print!("{} | ", kind128(x));
    }
    println!();
    for x in [-0.0f16, -2.5, 0.25, 3.0] {
        print!("{} | ", kind16(x));
    }
    println!();
}
