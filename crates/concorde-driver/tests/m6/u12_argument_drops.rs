// Arguments already evaluated when a later one panics are dropped (newest first): fn, method (a moved receiver),
// closure and fn-pointer calls.
use std::panic;

struct D(&'static str);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}
impl D {
    fn with(self, _o: D) {}
}

fn fail() -> D {
    panic!("argument")
}

fn take(_a: D, _b: D, _c: D) {}

fn main() {
    let r = panic::catch_unwind(|| take(D("first"), D("second"), fail()));
    println!("1 {}", r.is_err());
    let r = panic::catch_unwind(|| {
        let x = D("receiver");
        x.with(fail());
    });
    println!("2 {}", r.is_err());
    let r = panic::catch_unwind(|| {
        let f = |_a: D, _b: D| {};
        f(D("closure arg"), fail());
    });
    println!("3 {}", r.is_err());
    let r = panic::catch_unwind(|| {
        let g: fn(D, D, D) = take;
        g(D("ptr arg 0"), D("ptr arg 1"), fail());
    });
    println!("4 {}", r.is_err());
    take(D("all fine 0"), D("all fine 1"), D("all fine 2"));
}
