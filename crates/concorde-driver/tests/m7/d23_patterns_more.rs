//@ editions: 2021 2024
// More patterns: `@` bindings, nested or-patterns with partial moves, array patterns, guards reading by-value
// bindings, `if let .. else if let` chains, `while let` partial moves.
struct D(&'static str);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}
impl D {
    fn opt(&self, some: bool) -> Option<usize> {
        if some { Some(self.0.len()) } else { None }
    }
}
enum E {
    A(D),
    B(D),
}

fn at_bindings() {
    println!("at_bindings");
    let o = Some(D("at"));
    match o {
        ref whole @ Some(ref inner) => println!("ref at {} {}", whole.is_some(), inner.0),
        None => {}
    }
    match o {
        x @ Some(_) => println!("by value at {}", x.is_some()),
        None => {}
    }
    println!("end");
}

fn nested_or_partial(k: u32) {
    println!("nested_or_partial {}", k);
    let t = (if k == 0 { E::A(D("na")) } else { E::B(D("nb")) }, D("second"));
    match t {
        (E::A(x) | E::B(x), _) => println!("bound {}", x.0),
    }
    println!("end");
}

fn array_pattern() {
    println!("array_pattern");
    let arr = [D("a0"), D("a1"), D("a2")];
    let [first, _, last] = arr;
    println!("bound {} {}", first.0, last.0);
    println!("end");
}

fn array_rest() {
    println!("array_rest");
    let arr = [D("r0"), D("r1"), D("r2"), D("r3")];
    let [_, second, ..] = arr;
    println!("bound {}", second.0);
    println!("end");
}

fn guard_reads(v: Option<D>) {
    println!("guard_reads");
    match v {
        Some(s) if s.0.len() > 3 => println!("long {}", s.0),
        Some(s) => println!("short {}", s.0),
        None => {}
    }
    println!("end");
}

fn else_if_let(k: u32) {
    println!("else_if_let {}", k);
    if let Some(n) = D("first scrutinee").opt(k == 0) {
        println!("first {}", n);
    } else if let Some(n) = D("second scrutinee").opt(k == 1) {
        println!("second {}", n);
    } else if D("plain cond").opt(k == 2).is_some() {
        println!("third");
    } else {
        println!("else");
    }
    println!("end");
}

fn while_let_partial() {
    println!("while_let_partial");
    let mut v = vec![(D("w0a"), D("w0b")), (D("w1a"), D("w1b"))];
    while let Some((a, _)) = v.pop() {
        println!("got {}", a.0);
    }
    println!("end");
}

fn match_partial_enum_local(k: u32) {
    println!("match_partial_enum_local {}", k);
    let e = if k == 0 { Some((D("pe0"), D("pe1"))) } else { None };
    match e {
        Some((a, _)) => println!("a {}", a.0),
        None => println!("none"),
    }
    println!("end");
}

fn main() {
    at_bindings();
    nested_or_partial(0);
    nested_or_partial(1);
    array_pattern();
    array_rest();
    guard_reads(Some(D("lengthy")));
    guard_reads(Some(D("ab")));
    for k in 0..4 {
        else_if_let(k);
    }
    while_let_partial();
    match_partial_enum_local(0);
    match_partial_enum_local(1);
}
