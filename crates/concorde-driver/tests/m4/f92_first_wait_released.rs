// At the first phase's fixpoint, each body's earliest site waiting for an expected type that never comes decides first,
// as rustc checks expressions in order: `gid([Box::new(a), Box::new(b)])` under a `let` pattern types the elements
// before a later `h(x)` against `Box<dyn Tr>` coerces them; `Some(gpick(c, a as Box<dyn Tr>, b))` types the option
// before `get_or_insert_with(|| gbox(D(13)))` gives the closure's body its expected `Box<dyn Tr>`; `gunbox(Box::new([..]))`
// under a block's `let` types the array. They waited for expected types until the second phase, which decided them
// in item order (false type errors, and an unsizing of `dyn Tr` to `D` lowering rejected). Found by the fuzzer (seeds
// 7054, 7060, 7259).
use std::fmt::Debug;

trait Tr: Debug {
    fn n(&self) -> u32;
}

#[derive(Debug)]
struct D(u32);

impl Tr for D {
    fn n(&self) -> u32 {
        self.0
    }
}

impl Tr for u32 {
    fn n(&self) -> u32 {
        *self + 1000
    }
}

impl Tr for String {
    fn n(&self) -> u32 {
        self.len() as u32
    }
}

impl Drop for D {
    fn drop(&mut self) {
        println!("drop D({})", self.0);
    }
}

fn gid<T>(x: T) -> T {
    x
}

fn gbox<T>(x: T) -> Box<T> {
    Box::new(x)
}

fn gunbox<T>(b: Box<T>) -> T {
    *b
}

fn gpick<T>(c: bool, a: T, b: T) -> T {
    if c { a } else { b }
}

fn h(p: Box<dyn Tr>) -> u32 {
    p.n()
}

fn main() {
    let [b1, b2] = gid([Box::new("q".to_owned()), Box::new("rust".to_owned())]);
    println!("{} {}", h(b2), h(b1));
    let mut v = Some(gpick(false, Box::new(D(1)) as Box<dyn Tr>, vec![Box::new(112u32) as Box<dyn Tr>].pop().unwrap()));
    println!("{:?}", v.get_or_insert_with(|| gbox(D(13))));
    let mut w = None;
    if w.is_none() {
        w = Some(gpick(true, Box::new(D(2)) as Box<dyn Tr>, gbox(7u32)));
    }
    println!("{:?}", w.get_or_insert_with(|| gbox(D(14))));
    let [b3, ..] = { let t = gunbox(Box::new([Box::new(879u32), Box::new(705u32)])); t };
    println!("{}", h(Box::new(*b3)));
    let x = gid([Box::new(D(3)), Box::new(D(4))]);
    let [d3, d4] = x;
    println!("{} {}", h(d4), h(d3));
}
