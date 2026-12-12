//@ editions: 2021 2024
// Move closures called several times keep their captures until they are dropped; capture order inside one
// variable; nested loops with several live iterators and an early return; `if let` on `take()`; matching a
// reference to a temporary.
struct D(&'static str);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}
impl D {
    fn name(&self) -> &'static str {
        self.0
    }
}
struct S {
    a: D,
    b: D,
}

fn fnmut_captures() {
    println!("fnmut_captures");
    let d = D("fnmut cap");
    let mut n = 0;
    let mut f = move || {
        n += 1;
        println!("call {} {}", n, d.name());
    };
    f();
    f();
    println!("before drop");
    drop(f);
    println!("end");
}

fn field_capture_order() {
    println!("field_capture_order");
    let s = S { a: D("sa"), b: D("sb") };
    let f = move || println!("{} {}", s.b.name(), s.a.name());
    f();
    drop(f);
    println!("end");
}

fn nested_iters(stop: u32) -> u32 {
    println!("nested_iters {}", stop);
    for (i, _o) in vec![D("o0"), D("o1")].into_iter().enumerate() {
        for (j, _x) in vec![D("x0"), D("x1")].into_iter().enumerate() {
            if (i * 2 + j) as u32 == stop {
                return stop;
            }
        }
    }
    99
}

fn take_if_let() {
    println!("take_if_let");
    let mut o = Some(D("taken"));
    if let Some(d) = o.take() {
        println!("got {}", d.0);
    }
    println!("is none {}", o.is_none());
}

fn ref_to_temp() {
    println!("ref_to_temp");
    match &(D("rt0"), D("rt1")) {
        (a, b) => println!("refs {} {}", a.0, b.0),
    }
    println!("after match");
}

fn loop_match_next() {
    println!("loop_match_next");
    let mut it = vec![D("n0"), D("n1"), D("n2")].into_iter();
    loop {
        match it.next() {
            Some(d) if d.0 == "n1" => {
                println!("stop at {}", d.0);
                break;
            }
            Some(d) => println!("item {}", d.0),
            None => break,
        }
    }
    println!("after loop");
}

fn main() {
    fnmut_captures();
    field_capture_order();
    for s in [1, 3] {
        println!("returned {}", nested_iters(s));
    }
    take_if_let();
    ref_to_temp();
    loop_match_next();
}
