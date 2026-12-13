// `derive(From)` (derive_from) of a struct with one field: `impl From<field type>` with the struct's own generics and
// no added bounds (TYPES.md rule 337); it compiled to nothing, and `x.into()` reached a stub.
#![feature(derive_from)]
use core::from::From;

#[derive(From, Debug)]
struct TupleSimple(u32);

#[derive(From, Debug)]
struct TupleArray([u32; 4]);

#[derive(From, Debug)]
struct WithRef<'a, T>(&'a T);

#[derive(From, Debug)]
struct Bounded<T: std::fmt::Debug>(T);

#[derive(From, Debug)]
struct Named {
    r#use: u32,
}

#[derive(From, Debug)]
struct Const<const C: usize> {
    foo: [u32; C],
}

fn main() {
    let a = 42u32;
    let b = [0, 1, 2, 3];
    let s1: TupleSimple = a.into();
    let s2: TupleArray = b.into();
    let s3: WithRef<u32> = (&a).into();
    let s4: Bounded<&str> = "x".into();
    let s5: Named = a.into();
    let s6: Const<4> = b.into();
    let s7 = TupleSimple::from(7);
    println!("{s1:?} {s2:?} {s3:?} {s4:?} {s5:?} {s6:?} {s7:?}");
}
