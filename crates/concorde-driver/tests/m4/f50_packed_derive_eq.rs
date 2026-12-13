// `derive(PartialEq)` of a `#[repr(packed)]` struct compares its fields by value (rustc's `{ self.0 } == { other.0 }`):
// the comparison of a field type sees aligned copies, never references into the packed struct (it saw misaligned
// ones: tests/ui deriving-with-repr-packed-3).
use std::mem;

#[derive(Copy, Clone)]
struct Aligned(usize);

#[inline(never)]
fn check_align(ptr: *const Aligned) -> bool {
    ptr as usize % mem::align_of::<Aligned>() == 0
}

impl PartialEq for Aligned {
    fn eq(&self, other: &Self) -> bool {
        println!("aligned: {} {}", check_align(self), check_align(other));
        self.0 == other.0
    }
}

#[repr(packed)]
#[derive(Copy, Clone, PartialEq)]
struct Packed(Aligned, Aligned);

#[repr(C, packed(2))]
#[derive(Copy, Clone, PartialEq)]
struct Named {
    a: u8,
    b: Aligned,
}

#[derive(PartialEq)]
#[repr(C)]
struct Dealigned<T>(u8, T);

fn main() {
    let d1 = Dealigned(0, Packed(Aligned(1), Aligned(2)));
    let d2 = Dealigned(0, Packed(Aligned(1), Aligned(3)));
    println!("{} {}", d1 == d1, d1 == d2);
    let n = Dealigned(1, Named { a: 4, b: Aligned(9) });
    println!("{}", n == n);
}
