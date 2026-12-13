// A field moved out as a by-value method receiver that panics (`b.a = b.a.boom(true)`): the callee drops the moved
// value while unwinding, and the landing pad drops only the rest of the local (`b.b`), never the moved part again.
struct D(&'static str);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}
impl D {
    fn boom(self, really: bool) -> D {
        if really {
            panic!("boom in {}", self.0);
        }
        self
    }
}
struct B {
    a: D,
    b: D,
}
fn f(mut b: B, really: bool) {
    b.a = b.a.boom(really);
    println!("after {}", b.a.0);
}
fn g(really: bool) {
    let mut b = B { a: D("ga"), b: D("gb") };
    let _keep = D("keep");
    b.b = b.b.boom(really);
    println!("after g");
}
fn main() {
    f(B { a: D("a1"), b: D("b1") }, false);
    let r = std::panic::catch_unwind(|| f(B { a: D("a2"), b: D("b2") }, true));
    println!("caught {}", r.is_err());
    let r = std::panic::catch_unwind(|| g(true));
    println!("caught {}", r.is_err());
}
