// A macro declared inside an anonymous const of a header (a const generic argument, an array length) is visible to
// the bodies, as rustc expands everything before type checking: such leaves are parsed with the bodies now (they
// waited for the checker's signature consts, so `const_macro!()` in a body was "unexpanded macro"; tests/ui
// `const-generics/min_const_generics/macro.rs`).
#![allow(non_local_definitions)]

struct Example<const N: usize>;

impl<const N: usize> Example<N> {
    fn n(&self) -> usize {
        N
    }
}

fn make() -> Example<{
    #[macro_export]
    macro_rules! const_macro { () => {{ 3 }} }
    const_macro!()
}> {
    Example::<{ const_macro!() }>
}

struct Holder {
    data: [u8; {
        #[macro_export]
        macro_rules! len_four { () => { 4 } }
        len_four!()
    }],
}

fn main() {
    println!("{}", make().n());
    let h = Holder { data: [1; len_four!()] };
    println!("{:?} {}", h.data, len_four!() + const_macro!());
}
