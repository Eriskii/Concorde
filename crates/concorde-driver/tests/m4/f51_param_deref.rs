// A type parameter (or rigid projection) whose where-clauses make it `Deref` is an autoderef and deref-coercion step
// to `<P as Deref>::Target`: `&mut h.pointer` as `&mut P::Target` derefs (std's `PinHelper::deref_mut`, so
// `Pin::deref_mut` returned the address of the pointer instead of the pointee: `*pin = ..` and `&mut *pin` wrote into
// the `Pin` itself), `p.0` and `p.len()` on `P: Deref<Target = ..>` reach the target's fields and methods.
use std::ops::{Deref, DerefMut};
use std::pin::Pin;

struct H<P> {
    pointer: P,
}

fn helper<P: DerefMut>(h: &mut H<P>) -> &mut P::Target {
    &mut h.pointer
}

struct C(u32);

fn bump<P: DerefMut<Target = C>>(mut p: P) -> u32 {
    p.0 += 100;
    p.0
}

fn len_of<P: Deref<Target = String>>(p: P) -> usize {
    p.len()
}

fn dec(mut p: Pin<&mut C>) {
    p.0 -= 1;
}

fn main() {
    let mut x = C(1);
    let mut h = H { pointer: &mut x };
    helper(&mut h).0 += 10;
    println!("{}", x.0);
    let mut c = C(5);
    dec(Pin::new(&mut c));
    let mut pc = Pin::new(&mut c);
    let m: &mut C = &mut *pc;
    m.0 += 20;
    *pc = C(pc.0 * 2);
    println!("{}", c.0);
    println!("{} {}", bump(&mut C(1)), bump(Box::new(C(5))));
    println!("{}", len_of(Box::new(String::from("abc"))));
}
