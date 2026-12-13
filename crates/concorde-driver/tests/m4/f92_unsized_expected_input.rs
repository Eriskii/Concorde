// A call whose expected input is unsized expects nothing of its argument (rustc's `rvalue_hint`): in
// `Box::new(Clone::clone(&v[0]))` against `Box<dyn Tr>` the clone's `Self` is the `String` `&v[0]` points at, then the box
// unsizes. The clone's argument waited for the box's expected output, which decided `Self` as `dyn Tr` (a false type
// error). Also through a closure's body, a block tail, a field and an assignment. Found by the fuzzer (seeds 6010, 6032,
// 6033, 6046, 6063).
use std::fmt::Debug;

trait Tr: Debug {
    fn name(&self) -> String;
}

impl Tr for String {
    fn name(&self) -> String {
        format!("S:{}", self)
    }
}

#[derive(Debug, Clone)]
struct D(u32);

impl Tr for D {
    fn name(&self) -> String {
        format!("D{}", self.0)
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

struct W {
    x: Box<dyn Tr>,
}

fn main() {
    let v = vec![String::from("ab"), String::from("cd")];
    let ds = (D(1), [D(2), D(3)]);
    let u: Box<dyn Tr> = Box::new(Clone::clone(&v[0]));
    println!("{}", u.name());
    let w = W { x: Box::new(Clone::clone(&ds.1[1])) };
    println!("{}", w.x.name());
    let mut z: Box<dyn Tr> = Box::new(String::new());
    println!("{}", z.name());
    z = gbox(Clone::clone(&v[1]));
    println!("{}", z.name());
    let f = || -> Box<dyn Tr> { gbox(Clone::clone(&ds.0)) };
    println!("{}", f().name());
    let g = || -> Box<dyn Tr> {
        let k = 2;
        { Box::new(Clone::clone(&v[k - 1])) }
    };
    println!("{}", g().name());
    let b: Box<dyn Tr> = Box::new({ Clone::clone(&ds.1[0]) });
    println!("{:?} {:?}", b, ds);
}
