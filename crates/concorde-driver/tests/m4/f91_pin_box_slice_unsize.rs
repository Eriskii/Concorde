// `Pin<Box<[T; N]>>` coerces to `Pin<Box<[T]>>` (`Pin`'s `CoerceUnsized` around a box unsizing to a slice), and
// `mem::replace(elems, Box::pin([]))` takes its `T` from the destination before the pinned source coerces
// (futures' `JoinAll::poll`: "method not found: .unwrap on _", then the empty array's element type left open).
use std::pin::Pin;
fn pins() {
    let p: Pin<Box<[u8]>> = Box::pin([]);
    println!("{}", p.len());
    let q: Pin<Box<[u8]>> = Box::pin([1, 2, 3]);
    println!("{:?}", &*q);
    let mut r: Pin<Box<[String]>> = vec!["a".to_string()].into_boxed_slice().into();
    let old = std::mem::replace(&mut r, Box::pin([]));
    println!("{} {}", old.len(), r.len());
}
fn iter_pin_mut<T>(slice: Pin<&mut [T]>) -> impl Iterator<Item = Pin<&mut T>> {
    unsafe { slice.get_unchecked_mut() }.iter_mut().map(|t| unsafe { Pin::new_unchecked(t) })
}
struct W(u32);
impl W {
    fn take(self: Pin<&mut Self>) -> Option<u32> {
        Some(self.0)
    }
}
fn run(elems: &mut Pin<Box<[W]>>) -> Vec<u32> {
    let mut elems = std::mem::replace(elems, Box::pin([]));
    let v = iter_pin_mut(elems.as_mut()).map(|e| e.take().unwrap()).collect();
    v
}
fn main() {
    pins();
    let mut elems: Pin<Box<[W]>> = vec![W(1), W(2)].into_boxed_slice().into();
    println!("{:?}", run(&mut elems));
}
