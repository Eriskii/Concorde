// A move out of `*` of a temporary box (`*gbox(x)`, `*Box::new(x)`) frees the box without dropping what moved; a
// part moved out of it (`(*gbox((a, b))).0`, a pattern binding of `match *gbox(..)`, `let [p, ..] = *gbox(..)`)
// leaves the rest to the box's drop at the end of the statement, and an arm that did not run moved nothing. The
// moved-out value was dropped with the box before (a double drop: garbage, then a trap in free). Found by the fuzzer
// (`tools/fuzz`, seed 17).
struct D(u32);

impl Drop for D {
    fn drop(&mut self) {
        println!("drop D({})", self.0);
    }
}

struct P {
    a: D,
    b: D,
}

fn gbox<T>(x: T) -> Box<T> {
    Box::new(x)
}

fn consume(d: D) -> u32 {
    d.0 * 10
}

fn main() {
    let a: D = *gbox(D(1));
    println!("a {}", a.0);
    let b = *Box::new(D(2));
    println!("b {}", b.0);
    let c = (*gbox((D(3), D(4)))).0;
    println!("c {}", c.0);
    let e: Box<D> = *gbox(Box::new(D(5)));
    println!("e {}", e.0);
    let g: D = **gbox(Box::new(D(7)));
    println!("g {}", g.0);
    println!("consumed {}", consume(*gbox(D(8))));
    let h = (*gbox(P { a: D(9), b: D(10) })).b;
    println!("h {}", h.0);
    match *gbox(Some(D(11))) {
        Some(d) => println!("some {}", d.0),
        None => println!("none"),
    }
    let s: String = *gbox(String::from("str"));
    let v: Vec<D> = *Box::new(vec![D(12), D(13)]);
    println!("{} {}", s, v.len());
    let n = (*gbox(P { a: D(14), b: D(15) })).a.0;
    println!("n {}", n);
    let (x, _y) = *gbox((D(16), D(17)));
    let (x2, _) = *gbox((D(18), D(19)));
    println!("x {} {}", x.0, x2.0);
    if let Some(d) = *gbox(Some(D(20))) {
        println!("if let {}", d.0);
    }
    let [p, ..] = *gbox([D(21), D(22)]);
    println!("p {}", p.0);
    let w = match *gbox((D(23), Some(D(24)))) {
        (a, Some(b)) if b.0 > 100 => a.0 + b.0,
        (a, _) => a.0,
    };
    println!("w {}", w);
    println!("end");
}
