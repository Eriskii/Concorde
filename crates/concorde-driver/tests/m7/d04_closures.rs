//@ editions: 2021 2024
// Closures: captures by move and by reference; 2021 captures disjoint fields, older editions whole variables.
// (2015 and 2018 differ: the checker's capture analysis has no edition and always captures disjoint fields.)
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

fn move_one_field() {
    println!("move_one_field");
    let s = S { a: D("a"), b: D("b") };
    let c = move || println!("closure sees {}", s.a.0);
    c();
    drop(c);
    println!("after drop c");
}

fn consume_one_field() {
    println!("consume_one_field");
    let s = S { a: D("ca"), b: D("cb") };
    let c = || {
        let x = s.a;
        println!("consumed {}", x.0);
    };
    println!("before call");
    c();
    println!("after call");
}

fn by_ref() {
    println!("by_ref");
    let s = S { a: D("ra"), b: D("rb") };
    {
        let c = || println!("ref sees {} {}", s.a.0, s.b.0);
        c();
    }
    println!("closure gone");
}

fn move_whole() {
    println!("move_whole");
    let d = D("whole");
    let e = D("other");
    let c = move || println!("{} {}", d.0, e.0);
    println!("made");
    c();
    println!("called");
}

fn fn_once_box() {
    println!("fn_once_box");
    let d = D("boxed capture");
    let f: Box<dyn FnOnce()> = Box::new(move || {
        println!("in once {}", d.0);
    });
    println!("before");
    f();
    println!("after");
}

fn closure_temp() {
    println!("closure_temp");
    let n = (move |x: D| x.0.len())(D("arg"));
    println!("len {}", n);
    let d = D("captured temp");
    (move || println!("run {}", d.0))();
    println!("after temp call");
}

fn returned_closure() -> impl Fn() {
    let d = D("returned");
    move || println!("returned sees {}", d.0)
}

fn main() {
    move_one_field();
    consume_one_field();
    by_ref();
    move_whole();
    fn_once_box();
    closure_temp();
    {
        let f = returned_closure();
        f();
        f();
    }
    println!("end");
}
