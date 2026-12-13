// `repr(align(..))` and `repr(packed(..))` take any integer literal: `align(0x10000)` was read as no alignment.
use std::mem::{align_of, size_of};

#[repr(align(0x10000))]
struct Large {
    stuff: [u8; 4],
}

#[repr(align(0b10_0000))]
struct Mid(u8);

#[repr(C, packed(0x2))]
struct P(u8, u32);

fn main() {
    println!("{} {} {}", align_of::<Large>(), size_of::<Large>(), align_of::<Mid>());
    println!("{} {}", align_of::<P>(), size_of::<P>());
    let b = Box::new(Large { stuff: [1, 2, 3, 4] });
    println!("{} {}", (&*b as *const Large as usize) % 0x10000, b.stuff[3]);
}
