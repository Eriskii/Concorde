// The overloaded steps of a method's autoderef are obligations (TYPES.md rule 333): `Bar<_>` derefs only through
// `impl Deref for Bar<u8>`, so a method found on its target makes the `_` `u8`; `Foo<_>`'s own impl at the first step
// takes no deref and decides `_` by that impl.
use std::ops::Deref;

trait MyTrait1 {
    fn my_fn(&self) -> &'static str {
        "MyTrait1"
    }
}
impl MyTrait1 for Foo<u32> {}

struct Foo<T>(#[allow(dead_code)] T);
impl Deref for Foo<()> {
    type Target = dyn MyTrait1 + 'static;
    fn deref(&self) -> &(dyn MyTrait1 + 'static) {
        panic!()
    }
}

trait MyTrait2 {
    fn my_fn2(&self) -> u32;
}
impl MyTrait2 for u32 {
    fn my_fn2(&self) -> u32 {
        *self + 1
    }
}
struct Bar<T>(T, u32);
impl Deref for Bar<u8> {
    type Target = dyn MyTrait2 + 'static;
    fn deref(&self) -> &(dyn MyTrait2 + 'static) {
        &self.1
    }
}

fn main() {
    let mut foo: Option<Foo<_>> = None;
    let mut bar: Option<Bar<_>> = None;
    let mut first = true;
    loop {
        if !first {
            println!("{}", foo.as_ref().unwrap().my_fn());
            println!("{}", bar.as_ref().unwrap().my_fn2());
            println!("{}", std::mem::size_of_val(&bar.as_ref().unwrap().0));
            break;
        }
        foo = Some(Foo(0));
        bar = Some(Bar(Default::default(), 41));
        first = false;
    }
}
