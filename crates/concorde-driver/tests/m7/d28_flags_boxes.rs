//@ editions: 2021
// Drop flags: deferred initialization in branches, reinitialized parts, moves out of boxes by patterns, boxed
// closures taken out of options, moves in match arms of a loop.
struct D(&'static str);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}
enum E {
    A(D, D),
    B(D),
}
struct S {
    a: D,
    b: D,
}

fn deferred(c: bool) {
    println!("deferred {}", c);
    let x;
    let _l = D("declared after x");
    if c {
        x = D("then value");
    } else {
        x = D("else value");
    }
    println!("x {}", x.0);
}

fn deferred_partial(c: bool) {
    println!("deferred_partial {}", c);
    let x;
    if c {
        x = D("maybe set");
        println!("set {}", x.0);
    }
    println!("end");
}

fn reinit_part() {
    println!("reinit_part");
    let mut s = S { a: D("a0"), b: D("b0") };
    let a = s.a;
    println!("moved {}", a.0);
    s.a = D("a1");
    println!("reinit {} {}", s.a.0, s.b.0);
    let b = s.b;
    drop(b);
    println!("end");
}

fn box_patterns(k: u32) {
    println!("box_patterns {}", k);
    let b = Box::new(if k == 0 { E::A(D("ba0"), D("ba1")) } else { E::B(D("bb")) });
    match *b {
        E::A(x, _) => println!("a {}", x.0),
        E::B(ref y) => println!("b {}", y.0),
    }
    println!("end");
}

fn box_tuple() {
    println!("box_tuple");
    let b = Box::new((D("bt0"), D("bt1")));
    let (first, _) = *b;
    println!("first {}", first.0);
    println!("end");
}

fn boxed_closure() {
    println!("boxed_closure");
    let d = D("closure capture");
    let mut slot: Option<Box<dyn FnOnce() -> usize>> = Some(Box::new(move || d.0.len()));
    let f = slot.take().unwrap();
    println!("called {}", f());
    println!("none {}", slot.is_none());
    let e = D("direct capture");
    let g: Box<dyn FnOnce()> = Box::new(move || println!("direct {}", e.0));
    g();
    println!("end");
}

fn loop_moves() {
    println!("loop_moves");
    let items = vec![E::A(D("l0"), D("l1")), E::B(D("l2")), E::A(D("l3"), D("l4"))];
    for e in items {
        match e {
            E::A(_, second) => println!("second {}", second.0),
            E::B(only) => println!("only {}", only.0),
        }
    }
    println!("end");
}

fn main() {
    deferred(true);
    deferred(false);
    deferred_partial(true);
    deferred_partial(false);
    reinit_part();
    box_patterns(0);
    box_patterns(1);
    box_tuple();
    boxed_closure();
    loop_moves();
}
