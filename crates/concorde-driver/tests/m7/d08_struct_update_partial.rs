//@ editions: 2021 2024
// Struct update syntax and partial moves out of structs and tuples: moved fields are not dropped, the rest are
// dropped at the end of the owner's scope.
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
fn mk(tag: &'static str) -> S {
    match tag {
        "t" => S { a: D("ta"), b: D("tb"), c: D("tc") },
        _ => S { a: D("ma"), b: D("mb"), c: D("mc") },
    }
}

fn update_local() {
    println!("update_local");
    let base = S { a: D("a"), b: D("b"), c: D("c") };
    let n = S { a: D("new a"), ..base };
    println!("built {} {} {}", n.a.0, n.b.0, n.c.0);
}

fn update_temp() {
    println!("update_temp");
    let n = S { b: D("new b"), ..mk("t") };
    println!("built {} {} {}", n.a.0, n.b.0, n.c.0);
}

fn partial_field() {
    println!("partial_field");
    let s = S { a: D("pa"), b: D("pb"), c: D("pc") };
    let x = s.b;
    println!("moved {}", x.0);
    drop(x);
    println!("end of scope");
}

fn partial_tuple() {
    println!("partial_tuple");
    let t = (D("t0"), D("t1"), D("t2"));
    let y = t.1;
    println!("moved {}", y.0);
    {
        let z = t.0;
        println!("moved {}", z.0);
    }
    println!("end of scope");
}

fn partial_pattern() {
    println!("partial_pattern");
    let t = (D("q0"), D("q1"), D("q2"));
    let (a, _, _) = t;
    println!("bound {}", a.0);
    println!("end of scope");
}

fn partial_struct_pattern() {
    println!("partial_struct_pattern");
    let s = S { a: D("sa"), b: D("sb"), c: D("sc") };
    let S { b, .. } = s;
    println!("bound {}", b.0);
    println!("end of scope");
}

fn tuple_temp_pattern() {
    println!("tuple_temp_pattern");
    let (a, _) = (D("tt0"), D("tt1"));
    println!("bound {}", a.0);
    let (_, b, _) = (D("tu0"), D("tu1"), D("tu2"));
    println!("bound {}", b.0);
    println!("end of scope");
}

fn conditional_move(c: bool) {
    println!("conditional_move {}", c);
    let s = S { a: D("ca"), b: D("cb"), c: D("cc") };
    if c {
        let m = s.a;
        println!("moved {}", m.0);
    }
    println!("end of scope");
}

fn nested_partial() {
    println!("nested_partial");
    let t = ((D("n00"), D("n01")), D("n1"));
    let x = (t.0).1;
    println!("moved {}", x.0);
    println!("end of scope");
}

fn main() {
    update_local();
    update_temp();
    partial_field();
    partial_tuple();
    partial_pattern();
    partial_struct_pattern();
    tuple_temp_pattern();
    conditional_move(true);
    conditional_move(false);
    nested_partial();
}
