// Casts and coercions between instances of one ADT (TYPES.md rule 332): `x as SmartPtr<_>` is a coercion cast that
// unifies; `PtrWrapper<[u8; 3]> as PtrWrapper<[u8]>` unsizes; a generic fn's
// `where PtrWrapper<T>: CoerceUnsized<PtrWrapper<Trait>>` coercion is an unsizing done by the instance; an unknown
// pointee meeting `PtrWrapper<dyn Fn(u32) -> u32>` after phase 0 is the target's.
#![feature(coerce_unsized, unsize, arbitrary_self_types)]
use std::marker::Unsize;
use std::ops::CoerceUnsized;

struct SmartPtr<T>(T);
impl<T> std::ops::Receiver for SmartPtr<T> {
    type Target = T;
}
impl<T> SmartPtr<T> {
    fn foo(&self) -> usize {
        3
    }
}

#[derive(PartialEq, Eq)]
struct PtrWrapper<'a, T: 'a + ?Sized>(u32, u32, (), &'a T);
impl<'a, T: ?Sized + Unsize<U>, U: ?Sized> CoerceUnsized<PtrWrapper<'a, U>> for PtrWrapper<'a, T> {}

fn coerce_poly<'a, T, Trait: ?Sized>(p: PtrWrapper<'a, T>) -> PtrWrapper<'a, Trait>
where
    PtrWrapper<'a, T>: CoerceUnsized<PtrWrapper<'a, Trait>>,
{
    p
}

fn square(a: u32) -> u32 {
    a * a
}

fn main() {
    let ptr = SmartPtr(1_u32);
    println!("{}", (ptr as SmartPtr<_>).foo());
    let a: [u8; 3] = [0, 1, 2];
    let w = PtrWrapper(2, 3, (), &a) as PtrWrapper<[u8]>;
    println!("{} {:?}", w.3.len(), w.3);
    let sq: fn(u32) -> u32 = square;
    let z: PtrWrapper<dyn Fn(u32) -> u32> = coerce_poly(PtrWrapper(2, 3, (), &sq));
    println!("{} {}", (z.3)(6), z.0 + z.1);
    let s: PtrWrapper<[u16]> = coerce_poly(PtrWrapper(1, 1, (), &[5u16, 6, 7, 8]));
    println!("{:?}", s.3);
}
