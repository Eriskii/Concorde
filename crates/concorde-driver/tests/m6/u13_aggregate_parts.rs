// The parts of an aggregate already built when a later one panics are dropped (newest first): struct literals,
// tuples, arrays, tuple-struct constructors.
use std::panic;

struct D(&'static str);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}

struct S {
    a: D,
    b: D,
    c: D,
}

struct T(D, D, D);

fn fail() -> D {
    panic!("part")
}

fn main() {
    let r = panic::catch_unwind(|| {
        let _s = S { c: D("struct c"), a: D("struct a"), b: fail() };
    });
    println!("struct {}", r.is_err());
    let r = panic::catch_unwind(|| {
        let _t = (D("tuple 0"), D("tuple 1"), fail());
    });
    println!("tuple {}", r.is_err());
    let r = panic::catch_unwind(|| {
        let _a = [D("array 0"), D("array 1"), fail(), D("array 3")];
    });
    println!("array {}", r.is_err());
    let r = panic::catch_unwind(|| {
        let _c = T(D("ctor 0"), D("ctor 1"), fail());
    });
    println!("ctor {}", r.is_err());
    let _ok = (S { a: D("ok a"), b: D("ok b"), c: D("ok c") }, [D("ok 0"), D("ok 1")]);
}
