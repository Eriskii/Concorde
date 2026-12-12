//@ editions: 2021 2024
// Or-patterns binding droppable values: the matched local or temporary is moved out of, once.
struct D(&'static str);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}
enum E {
    A(D),
    B(D),
    C(D, D),
    N,
}

fn local(e: E) {
    println!("local");
    match e {
        E::A(d) | E::B(d) => println!("ab {}", d.0),
        E::C(_, d) => println!("c {}", d.0),
        E::N => println!("n"),
    }
    println!("after match");
}

fn temp(which: u32) {
    println!("temp {}", which);
    let mk = |w: u32| match w {
        0 => E::A(D("ta")),
        1 => E::B(D("tb")),
        2 => E::C(D("tc0"), D("tc1")),
        _ => E::N,
    };
    match mk(which) {
        E::A(d) | E::B(d) | E::C(d, _) => println!("bound {}", d.0),
        E::N => println!("n"),
    }
    println!("after match");
}

fn nested(v: Option<E>) {
    println!("nested");
    if let Some(E::A(d) | E::B(d)) = v {
        println!("if let {}", d.0);
    } else {
        println!("else");
    }
    println!("after if");
}

fn by_ref(e: &E) {
    match e {
        E::A(d) | E::B(d) | E::C(_, d) => println!("ref {}", d.0),
        E::N => println!("ref n"),
    }
}

fn main() {
    local(E::A(D("a")));
    local(E::B(D("b")));
    local(E::C(D("c0"), D("c1")));
    local(E::N);
    for w in 0..4 {
        temp(w);
    }
    nested(Some(E::B(D("nb"))));
    nested(Some(E::C(D("nc0"), D("nc1"))));
    let e = E::C(D("r0"), D("r1"));
    by_ref(&e);
    println!("end");
}
