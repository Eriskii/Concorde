//@ editions: 2021
// Drop order of fields (declaration order, after the value's own `Drop`), tuple and array elements, enum variants.
struct D(&'static str);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}
struct Plain {
    x: D,
    y: D,
    z: D,
}
struct WithDrop {
    first: D,
    second: D,
}
impl Drop for WithDrop {
    fn drop(&mut self) {
        println!("WithDrop::drop {} {}", self.first.0, self.second.0);
    }
}
struct Outer {
    inner: WithDrop,
    tail: D,
}
enum E {
    One(D),
    Two(D, D),
    Rec { p: D, q: D },
}
struct Tup(D, D);

fn main() {
    println!("plain");
    {
        let _p = Plain { z: D("z"), x: D("x"), y: D("y") };
    }
    println!("with drop");
    {
        let _w = WithDrop { second: D("s2"), first: D("s1") };
    }
    println!("nested");
    {
        let _o = Outer { tail: D("tail"), inner: WithDrop { first: D("i1"), second: D("i2") } };
    }
    println!("tuple");
    {
        let _t = (D("t0"), (D("t10"), D("t11")), D("t2"));
    }
    println!("tuple struct");
    {
        let _t = Tup(D("tup0"), D("tup1"));
    }
    println!("array");
    {
        let _a = [[D("a00"), D("a01")], [D("a10"), D("a11")]];
    }
    println!("enum");
    {
        let _e1 = E::One(D("one"));
        let _e2 = E::Two(D("two0"), D("two1"));
        let _e3 = E::Rec { q: D("q"), p: D("p") };
    }
    println!("locals reverse");
    {
        let _a = D("l1");
        let _b = D("l2");
        let _c = D("l3");
    }
    println!("pattern bindings");
    {
        let (_a, _b) = (D("pb0"), D("pb1"));
        let Plain { y: _y, z: _z, x: _x } = Plain { x: D("px"), y: D("py"), z: D("pz") };
        println!("bound");
    }
    println!("temporary aggregate");
    {
        let _n = (D("ta0"), D("ta1")).0;
        println!("taken");
    }
    println!("end");
}
