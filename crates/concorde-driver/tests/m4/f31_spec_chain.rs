// Specialization chains of impls with equal headers (`concorde_ty::solve_cpu::step_proj`, `spec_next`): an item the
// most specific impl leaves out comes from the next impl whose where-clauses follow from its own, not from the most
// general one. std's `Zip` (`TrustedRandomAccess` over `TrustedRandomAccessNoCoerce` over the general impl, whose
// `get_unchecked` is `unreachable!("Always specialized")`) and a user's own chain.
#![feature(specialization)]
#![allow(incomplete_features)]

trait Small {}
trait Big: Small {}
impl Small for u8 {}
impl Small for u16 {}
impl Big for u8 {}

trait Describe {
    fn kind(&self) -> &'static str;
    fn size(&self) -> usize;
}
impl<T> Describe for T {
    default fn kind(&self) -> &'static str {
        "any"
    }
    default fn size(&self) -> usize {
        0
    }
}
impl<T: Small> Describe for T {
    default fn kind(&self) -> &'static str {
        "small"
    }
    fn size(&self) -> usize {
        std::mem::size_of::<T>()
    }
}
impl<T: Big> Describe for T {
    fn kind(&self) -> &'static str {
        "big"
    }
}

fn main() {
    let a = ["x", "yy", "zzz"];
    let b = vec![String::from("1"), String::from("2"), String::from("3")];
    let c = [10u8, 20, 30];
    for ((l, m), n) in a.iter().zip(b[1..].iter()).zip(c[1..].iter()) {
        println!("{l} {m} {n}");
    }
    let s: Vec<(u8, u8)> = c.iter().copied().zip(c.iter().copied().rev()).collect();
    println!("{s:?}");
    println!("{} {} / {} {} / {} {}", 1u8.kind(), 1u8.size(), 1u16.kind(), 1u16.size(), 1u32.kind(), 1u32.size());
}
