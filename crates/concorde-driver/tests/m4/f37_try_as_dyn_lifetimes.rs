// `try_as_dyn` decides as rustc's reflection does: an impl that constrains lifetimes (one for a higher-ranked fn
// pointer type, a `'static`) does not apply, so `fn(&'static T)` is not `dyn Trait` by an impl for
// `for<'a> fn(&'a T)`; impls generic over lifetimes do apply.
#![feature(try_as_dyn)]

use std::any::try_as_dyn;
use std::fmt::Debug;

trait Trait {
    fn hi(&self) -> &'static str;
}

impl Trait for for<'a> fn(&'a Box<i32>) {
    fn hi(&self) -> &'static str {
        "hr"
    }
}

impl Trait for u8 {
    fn hi(&self) -> &'static str {
        "u8"
    }
}

impl<'a> Trait for &'a str {
    fn hi(&self) -> &'static str {
        "str"
    }
}

trait Other<T> {}

impl Other<for<'a> fn(&'a Box<i32>)> for () {}

impl Other<u32> for () {}

fn store(_: &'static Box<i32>) {}

fn main() {
    let fn_ptr: fn(&'static Box<i32>) = store;
    println!("{}", try_as_dyn::<_, dyn Trait>(&fn_ptr).is_none());
    println!("{:?}", try_as_dyn::<_, dyn Trait>(&7u8).map(|t| t.hi()));
    println!("{:?}", try_as_dyn::<_, dyn Trait>(&"x").map(|t| t.hi()));
    println!("{}", try_as_dyn::<_, dyn Other<fn(&'static Box<i32>)>>(&()).is_none());
    println!("{}", try_as_dyn::<_, dyn Other<u32>>(&()).is_some());
    println!("{:?}", try_as_dyn::<_, dyn Debug>(&5i64).map(|d| format!("{d:?}")));
}
