//@ editions: 2021 2024
// Assignments drop the old value (after the new one is evaluated), unless it was moved out or never set.
struct D(&'static str);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}
struct S {
    a: D,
    b: D,
}
fn mk(s: &'static str) -> D {
    println!("mk {}", s);
    D(s)
}

fn main() {
    println!("plain");
    let mut x = D("x0");
    x = mk("x1");
    println!("assigned {}", x.0);
    println!("after move");
    let y = x;
    x = mk("x2");
    println!("x {} y {}", x.0, y.0);
    println!("deferred init");
    let z;
    z = mk("z");
    println!("z {}", z.0);
    println!("field");
    let mut s = S { a: D("sa0"), b: D("sb0") };
    s.a = mk("sa1");
    println!("field assigned");
    let moved = s.b;
    s.b = mk("sb1");
    println!("refilled {} {}", s.b.0, moved.0);
    println!("through ref");
    let mut r = D("r0");
    {
        let p = &mut r;
        *p = mk("r1");
    }
    println!("r {}", r.0);
    println!("in loop");
    let mut l = D("l0");
    for name in ["l1", "l2"] {
        l = D(name);
        println!("loop set {}", l.0);
    }
    println!("option");
    let mut o = Some(D("o0"));
    o = None;
    println!("none {}", o.is_none());
    o = Some(mk("o1"));
    println!("some {}", o.is_some());
    println!("tuple destructure");
    let (mut a, mut b) = (D("ta"), D("tb"));
    (a, b) = (mk("tb2"), mk("ta2"));
    println!("a {} b {}", a.0, b.0);
    println!("underscore assign");
    _ = mk("discarded");
    println!("vec index");
    let mut v = vec![D("v0"), D("v1")];
    v[0] = mk("v2");
    println!("end");
}
