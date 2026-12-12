// A derived `Clone` of a type that also derives `Copy` (and has no type parameters) is a copy, as rustc derives it: a
// field's own `Clone` impl does not run. `Cow`'s `Default` (`<B as ToOwned>::Owned::default()`), and `DynMetadata`'s
// comparisons and hash (through the extern type `VTable`).
#![feature(ptr_metadata)]
use std::borrow::Cow;
use std::collections::hash_map::DefaultHasher;
use std::fmt::Debug;
use std::hash::{Hash, Hasher};
use std::ptr::{DynMetadata, metadata};

#[derive(Copy)]
struct Noisy(u8);
impl Clone for Noisy {
    fn clone(&self) -> Noisy {
        println!("noisy clone");
        Noisy(self.0 + 1)
    }
}
#[derive(Clone, Copy)]
struct Holder(Noisy, u8);
#[derive(Clone, Copy, Debug, PartialEq)]
enum Many {
    A,
    B(u16),
    C { x: i8 },
}
#[derive(Clone)]
struct Generic<T>(T);

fn main() {
    let h = Holder(Noisy(1), 2);
    let h2 = h.clone();
    println!("{} {}", h2.0.0, h2.1);
    let g = Generic(Noisy(5)).clone();
    println!("{}", g.0.0);
    let ms = [Many::A, Many::B(7), Many::C { x: -1 }];
    println!("{:?}", ms.iter().map(|m| m.clone()).collect::<Vec<_>>());

    let a: Cow<str> = Cow::default();
    let b: Cow<[u8]> = Default::default();
    let c: Cow<str> = Cow::Borrowed("x");
    println!("{:?} {:?} {} {}", a, b, matches!(a, Cow::Owned(_)), c.into_owned());

    let (x, y) = (5u8, 6u8);
    let (dx, dy): (&dyn Debug, &dyn Debug) = (&x, &y);
    let (mx, my): (DynMetadata<dyn Debug>, DynMetadata<dyn Debug>) = (metadata(dx), metadata(dy));
    let s: &dyn Debug = &"s";
    let ms_ = metadata(s);
    let hash = |m: DynMetadata<dyn Debug>| {
        let mut h = DefaultHasher::new();
        m.hash(&mut h);
        h.finish()
    };
    println!("{} {} {} {} {}", mx == my, mx == ms_, mx.size_of(), ms_.size_of(), hash(mx) == hash(my));
}
