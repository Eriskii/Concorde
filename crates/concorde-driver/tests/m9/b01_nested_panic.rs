// A panic deep in plain fns, a generic fn, an inherent method, a trait method and a closure, on the main thread,
// printed with `RUST_BACKTRACE=1` (the frames between the panic machinery and `main`).
use std::panic;

struct Counter {
    n: u32,
}

impl Counter {
    #[inline(never)]
    fn bump(&mut self, by: u32) -> u32 {
        self.n += by;
        check(self.n)
    }
}

trait Visit {
    fn visit(&self, x: u32) -> u32;
}

impl Visit for Counter {
    #[inline(never)]
    fn visit(&self, x: u32) -> u32 {
        let mut c = Counter { n: self.n };
        c.bump(x)
    }
}

#[inline(never)]
fn check(n: u32) -> u32 {
    if n > 10 {
        panic!("too big: {n}");
    }
    n
}

#[inline(never)]
fn generic<T: Visit>(t: &T, x: u32) -> u32 {
    let f = |y: u32| t.visit(y);
    f(x) + 1
}

fn main() {
    let c = Counter { n: 3 };
    println!("{}", generic(&c, 2));
    let r = panic::catch_unwind(|| generic(&c, 20));
    println!("caught: {}", r.is_err());
    generic(&c, 30);
}
