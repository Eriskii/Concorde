// Rule 782's expected output reaches through a chain of generic calls whose output holds the input as a variable bound
// to another: `gunbox(Box::new(gid(Box::new(gbox(483u32)))))` against `Box<Box<dyn Tr>>` makes the innermost argument
// a `Box<dyn Tr>`. The check that an input is in the output read the output without following bindings, so the inner
// `Box::new`'s argument decided its `T` as `Box<u32>`, and the coercion of `Box<Box<u32>>` to `Box<Box<dyn Tr>>` was
// taken for an unsizing lowering rejects. Found by the fuzzer (seed 7285).
use std::fmt::Debug;

trait Tr: Debug {
    fn n(&self) -> u32;
}

impl Tr for u32 {
    fn n(&self) -> u32 {
        *self
    }
}

#[derive(Debug)]
struct D(u32);

impl Tr for D {
    fn n(&self) -> u32 {
        self.0
    }
}

impl Drop for D {
    fn drop(&mut self) {
        println!("drop D({})", self.0);
    }
}

fn gbox<T>(x: T) -> Box<T> {
    Box::new(x)
}

fn gunbox<T>(b: Box<T>) -> T {
    *b
}

fn gid<T>(x: T) -> T {
    x
}

fn main() {
    let v: Box<Box<dyn Tr>> = gunbox(Box::new(gid(Box::new(gbox(483u32)))));
    println!("{:?}", v);
    let w: Box<dyn Tr> = gunbox(Box::new(gbox(D(4))));
    println!("{:?}", w);
    let x: Box<dyn Tr> = gunbox(gbox(if w.n() == 4 { gbox(D(5)) } else { gbox(D(6)) }));
    println!("{:?}", x);
    let y: Option<Box<Box<dyn Tr>>> = Some(gid(gbox(gid(Box::new(D(7))))));
    println!("{:?}", y);
}
