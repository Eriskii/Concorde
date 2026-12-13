// Anonymous consts in a generic fn's signature (`Foo<{ N > 10 }>`, `[(); M + 1]`) and in a generic struct's fields
// (`[u8; N + 1]`) carry the parameters they are written with, so a caller's substitution gives them its arguments:
// evaluated with `N = 12` where `test::<12>()` is called, not with the caller's own parameters.
#![feature(generic_const_exprs)]
#![allow(incomplete_features)]

struct Foo<const B: bool>;

fn value<const B: bool>(_: Foo<B>) -> bool {
    B
}

fn test<const N: usize>() -> Foo<{ N > 10 }> {
    Foo
}

fn make_array<const M: usize>() -> [u8; M + 1] {
    [M as u8; M + 1]
}

fn twice<const N: usize>() -> [u8; (N * 2) + 1] {
    make_array::<{ N * 2 }>()
}

struct Padded<const N: usize>([u8; N + 1])
where
    [(); N + 1]:;

fn padded<const N: usize>() -> Padded<N>
where
    [(); N + 1]:,
{
    Padded([7; N + 1])
}

fn halve<const L: usize>() -> Padded<{ (L - 1) * 2 }>
where
    [(); (L - 1) * 2 + 1]:,
{
    padded::<{ (L - 1) * 2 }>()
}

fn main() {
    println!("{} {}", value(test::<12>()), value(test::<9>()));
    println!("{:?} {:?}", make_array::<2>(), twice::<3>());
    let p = halve::<3>();
    println!("{:?} {}", p.0, std::mem::size_of::<Padded<5>>());
}
