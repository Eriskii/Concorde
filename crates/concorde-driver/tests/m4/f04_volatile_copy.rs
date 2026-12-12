// `volatile_copy_memory(dst, src, n)` takes the destination first (unlike `copy`) and may overlap.
#![feature(core_intrinsics)]
#![allow(internal_features)]
use std::intrinsics::{volatile_copy_memory, volatile_copy_nonoverlapping_memory, volatile_set_memory};

fn main() {
    let mut a = [1u32, 2, 3, 4, 5, 6];
    unsafe { volatile_copy_memory(a.as_mut_ptr().add(1), a.as_ptr(), 4) };
    println!("{a:?}");
    let src = [9u16, 8, 7];
    let mut dst = [0u16; 3];
    unsafe { volatile_copy_nonoverlapping_memory(dst.as_mut_ptr(), src.as_ptr(), 3) };
    println!("{dst:?}");
    let mut b = [0u8; 5];
    unsafe { volatile_set_memory(b.as_mut_ptr().add(1), 0xab, 3) };
    println!("{b:?}");
}
