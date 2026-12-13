// A call whose `&?T` input's `?T` is its output (`Clone::clone(&x)`, `mem::take(&mut x)`), in an expected position
// (an argument, a field's value, `Box::new(..)`'s argument there): the expected output decides `?T` and the argument
// deref-coerces to it, as a `let` annotation does (TYPES.md rules 602, 782). `Box::new(Clone::clone(&b))` against a
// `Box<f64>` field with `b: Box<f64>` cloned the box, and the box's pointer was read as the `f64` (garbage); `Err(Clone
// ::clone(&*bb))` with `bb: Box<Box<String>>` against a `String` likewise. Found by the fuzzer (`tools/fuzz`, seeds
// 1023, 1135).
use std::mem;

#[derive(Debug, Clone)]
struct S0 {
    a: i32,
    b: Box<f64>,
}

fn takes(s: String, v: Vec<u8>) -> String {
    format!("{} {:?}", s, v)
}

fn main() {
    let boxed = Box::new(0.5f64);
    let s = S0 { a: 1, b: Box::new(Clone::clone(&boxed)) };
    println!("{:?}", s);
    let bb: Box<Box<String>> = Box::new(Box::new(String::from("inner")));
    let r: Result<u8, String> = Err(Clone::clone(&*bb));
    println!("{:?}", r);
    let r2: Result<(u8, String), String> = Ok((1, Clone::clone(&*bb)));
    println!("{:?}", r2);
    let mut bv: Box<Vec<u8>> = Box::new(vec![1, 2, 3]);
    let bs = Box::new(String::from("arg"));
    println!("{}", takes(Clone::clone(&bs), mem::take(&mut bv)));
    println!("{:?} {:?}", bv, bs);
    let o: Option<Vec<u8>> = Some(mem::replace(&mut bv, vec![9]));
    println!("{:?} {:?}", o, bv);
}
