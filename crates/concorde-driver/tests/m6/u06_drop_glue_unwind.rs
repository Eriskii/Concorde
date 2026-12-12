// A panic in `Drop::drop` still drops the value's fields (caught here), and a panic in a field's drop drops the
// fields after it.
use std::panic;

struct D(&'static str);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}

struct Outer {
    a: D,
    b: D,
}
impl Drop for Outer {
    fn drop(&mut self) {
        println!("Outer::drop");
        panic!("outer drop panics");
    }
}

struct Bad;
impl Drop for Bad {
    fn drop(&mut self) {
        println!("Bad::drop");
        panic!("bad drop panics");
    }
}

struct Pair {
    first: D,
    bad: Bad,
    last: D,
}

fn main() {
    let r = panic::catch_unwind(|| {
        let _o = Outer { a: D("field a"), b: D("field b") };
    });
    println!("outer caught: {}", r.is_err());
    let r = panic::catch_unwind(|| {
        let _p = Pair { first: D("first"), bad: Bad, last: D("last") };
    });
    println!("pair caught: {}", r.is_err());
    let r = panic::catch_unwind(|| {
        let _t = (D("tuple 0"), Bad, D("tuple 2"));
    });
    println!("tuple caught: {}", r.is_err());
}
