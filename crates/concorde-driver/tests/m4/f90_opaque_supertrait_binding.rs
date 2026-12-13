// A return-position `impl Trait` whose trait has a supertrait with a binding (zerocopy's `fn as_byte_slice(&self) ->
// &impl ByteSlice` with `trait ByteSlice: Deref<Target = [u8]>`): the opaque type's environment had the supertraits but
// not their bindings, so `b.deref()` was `&<opaque as Deref>::Target` and `.as_ptr()` was not found.
use std::ops::Deref;

pub unsafe trait ByteSlice: Deref<Target = [u8]> + Sized {}
unsafe impl<'a> ByteSlice for &'a [u8] {}

trait Shape: Iterator<Item = u32> {}
impl<I: Iterator<Item = u32>> Shape for I {}

pub struct Ref<B, T> {
    bytes: B,
    _t: std::marker::PhantomData<T>,
}

impl<B: ByteSlice, T: Copy> Ref<B, T> {
    unsafe fn as_byte_slice(&self) -> &impl ByteSlice {
        &self.bytes
    }

    pub fn read(r: &Self) -> T {
        let b = unsafe { r.as_byte_slice() };
        unsafe { std::ptr::read_unaligned(b.deref().as_ptr().cast::<T>()) }
    }

    pub fn len(r: &Self) -> usize {
        let b = unsafe { r.as_byte_slice() };
        b.len() + b.deref().iter().filter(|&&x| x != 0).count()
    }
}

fn squares(n: u32) -> impl Shape {
    (1..=n).map(|x| x * x)
}

fn main() {
    let bytes = [1u8, 0, 0, 0, 2, 0, 0, 0];
    let r: Ref<&[u8], [u32; 2]> = Ref { bytes: &bytes[..], _t: std::marker::PhantomData };
    println!("{:?} {}", Ref::read(&r), Ref::len(&r));
    let s: u32 = squares(4).sum();
    let v: Vec<u32> = squares(3).collect();
    println!("{s} {:?}", v);
}
