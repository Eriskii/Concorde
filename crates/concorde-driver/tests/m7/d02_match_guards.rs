//@ editions: 2021 2024
// Match guards and bindings by value, `ref` and `ref mut`; a failed guard moves nothing; guard temporaries.
struct D(&'static str);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}
impl D {
    fn is(&self, s: &str) -> bool {
        self.0 == s
    }
}
fn check(d: &D, tag: &'static str) -> bool {
    let _t = D(tag);
    d.0.len() > 3
}

fn guard_by_value(v: Option<D>) {
    println!("guard_by_value");
    match v {
        Some(d) if d.is("x") => println!("x arm {}", d.0),
        Some(d) => println!("other arm {}", d.0),
        None => println!("none"),
    }
    println!("after match");
}

fn guard_fails_then_wild(v: Option<D>) {
    println!("guard_fails_then_wild");
    match v {
        Some(d) if d.is("never") => println!("bad {}", d.0),
        _ => println!("wild arm"),
    }
    println!("after match");
}

fn guard_temps(v: Option<D>) {
    println!("guard_temps");
    match v {
        Some(ref d) if D("guard temp").is("no") || check(d, "check temp") => println!("arm {}", d.0),
        _ => println!("wild"),
    }
    println!("after match");
}

fn ref_bindings() {
    println!("ref_bindings");
    let mut t = (D("t0"), D("t1"));
    match t {
        (ref a, ref mut b) => {
            println!("ref {} {}", a.0, b.0);
            *b = D("t1 new");
        }
    }
    println!("after match {}", (t.1).0);
}

fn move_out_of_local() {
    println!("move_out_of_local");
    let t = (D("m0"), D("m1"), D("m2"));
    match t {
        (a, _, _) => println!("moved {}", a.0),
    }
    println!("after match");
}

fn temp_scrutinee() {
    println!("temp_scrutinee");
    match (D("s0"), D("s1")) {
        (a, _) => println!("arm {}", a.0),
    }
    println!("after match");
    let n = match (D("s2"), D("s3")) {
        (_, b) => b.0.len(),
    };
    println!("after let {}", n);
}

fn binding_after_guard_in_loop() {
    println!("binding_after_guard_in_loop");
    let v = vec![D("v0"), D("v1"), D("v2")];
    for (i, d) in v.into_iter().enumerate() {
        match d {
            x if i == 1 => println!("one {}", x.0),
            x => println!("other {}", x.0),
        }
    }
    println!("after loop");
}

fn main() {
    guard_by_value(Some(D("x")));
    guard_by_value(Some(D("y")));
    guard_fails_then_wild(Some(D("z")));
    guard_temps(Some(D("long value")));
    guard_temps(Some(D("ab")));
    ref_bindings();
    move_out_of_local();
    temp_scrutinee();
    binding_after_guard_in_loop();
}
