//@ compile-flags: -O
// With optimizations, a const argument's copy of a static's value is merged with the static by LLVM, so the reference
// is the static's address again (tests/ui `statics/const_generics.rs#opt`; at `opt-level=0` it is a copy: m4
// `f77_const_arg_ref_copies_static`).
#![feature(adt_const_params, unsized_const_params)]
#![allow(incomplete_features)]

static FOO: usize = 42;
const BAR: &usize = &FOO;

fn foo<const X: &'static usize>() -> (bool, usize) {
    (std::ptr::eq(X, &FOO), *X)
}

fn main() {
    println!("{:?}", foo::<BAR>());
}
