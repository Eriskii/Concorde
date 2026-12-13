// Inline `const { .. }` blocks are evaluated at compile time (a const heap allocation in one is static data:
// `ThinBox::new_unsize` of a zero-sized value), and a coercion between two types of an ADT without a
// `CoerceUnsized` impl is a unification (`ThinBox<?D>` to `ThinBox<dyn Debug>` decides `?D`).
#![feature(thin_box, core_intrinsics, const_heap)]
#![allow(internal_features)]

use std::boxed::ThinBox;
use std::fmt::{self, Debug, Display};
use std::intrinsics::{const_allocate, const_make_global};

#[derive(Debug)]
struct Unit;

#[derive(Debug)]
struct Pair(u8, u64);

impl Display for Pair {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<{} {}>", self.0, self.1)
    }
}

fn table<const N: usize>() -> &'static [u32] {
    const {
        unsafe {
            let p = const_allocate(4 * N, 4) as *mut u32;
            let mut i = 0;
            while i < N {
                *p.add(i) = (i * i) as u32;
                i += 1;
            }
            std::slice::from_raw_parts(const_make_global(p as *mut u8) as *const u32, N)
        }
    }
}

fn main() {
    let unit: ThinBox<dyn Debug> = ThinBox::new_unsize(Unit);
    let pair: ThinBox<dyn Display> = ThinBox::new_unsize(Pair(7, 9));
    let slice = ThinBox::<[i32]>::new_unsize([1, 2, 3, 4]);
    println!("{unit:?} {pair} {slice:?} {}", std::mem::size_of_val(&unit));
    println!("{:?} {:?}", table::<4>(), table::<6>());
    let k = const { 3u64.pow(5) };
    let s: &'static str = const { "from a const block" };
    println!("{k} {s}");
}
