// A deref coercion whose source derefs to a type not known yet waits for it, as rustc has checked the statement that
// made the source first: `let mut g = guard(unsafe { dst.as_bytes_mut() }, |b| ..); fill(&mut g)` with
// `ScopeGuard<T, F>: DerefMut<Target = T>` makes `T` the `&mut [u8]` of the first statement, and `&mut g` derefs twice.
// The coercion unified the guard's `T` with the target's pointee `[u8]` (a false type error; in a registry crate, an
// unsized layout lowering rejected: encoding_rs's `convert_utf16_to_str_partial`, the cargo corpus's
// c66_unicode_norm_encoding).
use std::mem::ManuallyDrop;
use std::ops::{Deref, DerefMut};

pub struct ScopeGuard<T, F: FnOnce(T)> {
    value: ManuallyDrop<T>,
    dropfn: ManuallyDrop<F>,
}

pub fn guard<T, F: FnOnce(T)>(v: T, dropfn: F) -> ScopeGuard<T, F> {
    ScopeGuard { value: ManuallyDrop::new(v), dropfn: ManuallyDrop::new(dropfn) }
}

impl<T, F: FnOnce(T)> ScopeGuard<T, F> {
    pub fn into_inner(guard: Self) -> T {
        let mut guard = ManuallyDrop::new(guard);
        unsafe {
            let value = std::ptr::read(&*guard.value);
            let _dropfn = std::ptr::read(&*guard.dropfn);
            value
        }
    }
}

impl<T, F: FnOnce(T)> Deref for ScopeGuard<T, F> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.value
    }
}

impl<T, F: FnOnce(T)> DerefMut for ScopeGuard<T, F> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.value
    }
}

impl<T, F: FnOnce(T)> Drop for ScopeGuard<T, F> {
    fn drop(&mut self) {
        let value = unsafe { ManuallyDrop::take(&mut self.value) };
        let f = unsafe { ManuallyDrop::take(&mut self.dropfn) };
        f(value);
    }
}

fn fill(dst: &mut [u8], c: u8) -> usize {
    for b in dst.iter_mut() {
        *b = c;
    }
    dst.len()
}

fn conv(dst: &mut str, keep: bool) -> usize {
    let mut bytes = guard(unsafe { dst.as_bytes_mut() }, |bytes| bytes.iter_mut().for_each(|b| *b = b'0'));
    let written = fill(&mut bytes, b'a');
    let len = bytes.len();
    if keep {
        let _ = ScopeGuard::<&mut [u8], _>::into_inner(bytes);
    }
    written + len
}

fn main() {
    let mut s = String::from("xyz");
    println!("{} {}", conv(&mut s, true), s);
    println!("{} {}", conv(&mut s, false), s);
    let mut v = vec![1u32, 2];
    let mut g = guard(&mut v, |v| v.push(9));
    g.push(3);
    let n: &mut Vec<u32> = &mut g;
    n.push(4);
    drop(g);
    println!("{:?}", v);
}
