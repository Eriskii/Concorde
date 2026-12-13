// `field_of!(T, field)` and field representing types (field_projections; tests/ui `field_representing_types/`):
// the type `FieldRepresentingType<T, VARIANT, FIELD>`, the builtin `Field` impl of a struct's, union's or tuple's
// field (`Base`, `Type`, `OFFSET`; an enum's variant field has none), and the library's impls and auto traits of the
// type. Failed before at the parse of `builtin # field_of(..)` in a type.
#![allow(incomplete_features, dead_code)]
#![feature(field_projections)]

use std::field::{Field, field_of};
use std::mem::offset_of;

#[repr(C)]
struct Pair {
    a: u8,
    b: u64,
    c: (u16, u32),
}

#[repr(C, u8)]
enum Shape {
    Dot,
    Line { from: u32, to: u64 },
    Tri(u8, u16, u32),
}

type Triple = (u8, u64, i16);

struct Generic<T> {
    head: u8,
    value: T,
}

fn read<'a, T, F: Field<Base = T>>(r: &'a T) -> &'a F::Type {
    unsafe { &*std::ptr::from_ref(r).byte_add(F::OFFSET).cast() }
}

fn offset_of_field<F: Field>() -> usize {
    F::OFFSET
}

fn copy_default<T: Copy + Default + Eq + Ord + std::hash::Hash + Send + Sync + Unpin>() -> T {
    let t = T::default();
    let u = t;
    assert!(t == u && t.cmp(&u).is_eq());
    u
}

fn main() {
    println!("{} {} {}", <field_of!(Pair, a)>::OFFSET, <field_of!(Pair, b)>::OFFSET, <field_of!(Pair, c)>::OFFSET);
    println!("{} {}", offset_of!(Pair, b), offset_of!(Pair, c));
    let p = Pair { a: 7, b: 1 << 40, c: (3, 9) };
    println!("{} {} {:?}", read::<Pair, field_of!(Pair, a)>(&p), read::<Pair, field_of!(Pair, b)>(&p), read::<Pair, field_of!(Pair, c)>(&p));
    let t: Triple = (1, 2, -3);
    println!("{} {}", read::<Triple, field_of!(Triple, 2)>(&t), offset_of_field::<field_of!(Triple, 1)>());
    let _: (field_of!(Shape, Line.to), field_of!(Shape, Tri.2)) = Default::default();
    let g = Generic { head: 1, value: 2.5f64 };
    println!("{} {}", read::<Generic<f64>, field_of!(Generic<f64>, value)>(&g), offset_of_field::<field_of!(Generic<u16>, value)>());
    let _: field_of!(Shape, Line.from) = copy_default::<field_of!(Shape, Line.from)>();
    let _ = copy_default::<field_of!(Pair, a)>();
    println!("{}", <field_of!(Pair, b) as Field>::OFFSET == offset_of!(Pair, b));
}
