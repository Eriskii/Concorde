// A reference in a const argument points at a copy of what it borrows from a static, as rustc's valtree round trip
// makes it at `-C opt-level=0` (`foo::<BAR>()` with `const BAR: &usize = &FOO`: `X` is not `&FOO`; tests/ui
// `statics/const_generics.rs#noopt`). With optimizations LLVM merges the copy with the static again (`#opt`, m4
// `f78_const_arg_ref_static_opt`).
#![feature(adt_const_params, unsized_const_params)]
#![allow(incomplete_features)]

static FOO: usize = 42;
static PAIR: (u8, u16) = (1, 2);
const BAR: &usize = &FOO;
const BAZ: &(u8, u16) = &PAIR;

fn foo<const X: &'static usize>() -> (bool, usize) {
    (std::ptr::eq(X, &FOO), *X)
}

fn pair<const P: &'static (u8, u16)>() -> (bool, (u8, u16)) {
    (std::ptr::eq(P, &PAIR), *P)
}

fn main() {
    println!("{:?}", foo::<BAR>());
    println!("{:?}", pair::<BAZ>());
    println!("{}", std::ptr::eq(BAR, &FOO));
}
