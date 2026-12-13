// Trait upcasting: `&dyn Sub` to `&dyn Super` takes the supertrait's vtable, a prefix of the subtrait's or behind a
// vptr slot of it (rustc's `TraitVPtr`); a marker supertrait (`Send`) has no vptr, a method-less one with a method-ful
// supertrait does. A `Box` local unsized by value is moved (its drop flag cleared).
use std::fmt::Debug;

trait A {
    fn a(&self) -> i32 {
        1
    }
}
trait B {
    fn b(&self) -> i32 {
        2
    }
}
trait Again: B {}
trait C: A + Again + Debug + Send {
    fn c(&self) -> i32 {
        3
    }
}

#[derive(Debug)]
struct S(i32);
impl Drop for S {
    fn drop(&mut self) {
        println!("drop S({})", self.0);
    }
}
impl A for S {
    fn a(&self) -> i32 {
        10 + self.0
    }
}
impl B for S {
    fn b(&self) -> i32 {
        20 + self.0
    }
}
impl Again for S {}
impl C for S {}

trait Super<T> {
    fn get(&self) -> T;
}
trait Id {
    type Out;
}
impl<T> Id for T {
    type Out = T;
}
trait Sub: Super<<u8 as Id>::Out> + Super<u16> {}
impl Super<u8> for S {
    fn get(&self) -> u8 {
        8
    }
}
impl Super<u16> for S {
    fn get(&self) -> u16 {
        16
    }
}
impl Sub for S {}

fn via_b(b: &dyn B) -> i32 {
    b.b()
}

fn main() {
    let s = S(1);
    let c: &dyn C = &s;
    println!("{} {} {} {:?}", c.a(), c.b(), c.c(), c);
    let a: &dyn A = c;
    let again: &dyn Again = c;
    let b: &dyn B = again;
    println!("{} {} {} {}", a.a(), via_b(c), again.b(), b.b());
    let d: &dyn Debug = c;
    println!("{d:?}");
    let sub: &dyn Sub = &s;
    let s8: &dyn Super<u8> = sub;
    let s16: &dyn Super<u16> = sub;
    println!("{} {}", s8.get(), s16.get());

    let boxed: Box<dyn C> = Box::new(S(2));
    let ba: Box<dyn A> = boxed;
    println!("{}", ba.a());
    let plain = Box::new(S(3));
    let pb: Box<dyn B> = plain;
    println!("{}", pb.b());
    let raw: *const dyn C = c;
    let rb: *const dyn B = raw;
    println!("{}", unsafe { (*rb).b() });
}
