// A reference unsized to a `dyn` whose const arguments are still variables (`bar(&true)` with `fn bar<const N: u8>(arg:
// &dyn Traitor<N>)`): the object's trait becomes an obligation of the source, and the selected impl decides the
// variables (`impl Traitor<2> for bool` makes `N` 2), as rustc's `Unsize` selection does. Before, `N` fell back to
// the error const and the vtable's method had no value for it (tests/ui `const-generics/defaults/trait_objects.rs`).

trait Trait<const N: u8 = 12> {
    fn uwu(&self) -> u8 {
        N
    }
}

impl Trait for u32 {}

impl Trait<12> for u64 {
    fn uwu(&self) -> u8 {
        *self as u8
    }
}

fn foo(arg: &dyn Trait) -> u8 {
    arg.uwu()
}

trait Traitor<const N: u8 = 1, const M: u8 = N> {
    fn owo(&self) -> u8 {
        M * 10 + N
    }
}

impl Traitor<2> for bool {}
impl Traitor for u8 {
    fn owo(&self) -> u8 {
        *self
    }
}
impl Traitor<3, 5> for char {}

fn bar<const N: u8>(arg: &dyn Traitor<N>) -> u8 {
    arg.owo() + N
}

fn baz<const N: u8, const M: u8>(arg: Box<dyn Traitor<N, M>>) -> (u8, u8, u8) {
    (arg.owo(), N, M)
}

fn main() {
    println!("{} {}", foo(&10_u32), foo(&3_u64));
    println!("{} {}", bar(&true), bar(&1_u8));
    println!("{:?}", baz(Box::new('x')));
    println!("{:?}", baz(Box::new(false)));
}
