// An `if` / `match` / block in an expected position (an argument, a field's value, an array or tuple element,
// `Some(..)`'s argument) takes the position's type before its arms decide it, so arms of different types unsize to it:
// `k(if c { Box::new(D(1)) } else { Box::new(S("x")) })` against `Box<dyn Debug>`. The first arm decided the `if`'s
// type and the second was stored as that type: the wrong value through the wrong vtable. Found by the fuzzer
// (`tools/fuzz`, seed 51).
use std::fmt::Debug;

#[derive(Debug)]
struct D(u32);

#[derive(Debug)]
struct S(&'static str);

fn k(p: Box<dyn Debug>) -> String {
    format!("{:?}", p)
}

fn sl(p: &[Box<dyn Debug>]) -> String {
    format!("{:?}", p)
}

fn r(p: &dyn Debug) -> String {
    format!("{:?}", p)
}

struct H {
    f: Box<dyn Debug>,
    g: &'static dyn Debug,
}

static SD: D = D(100);
static SS: S = S("static");

fn main() {
    let c = std::hint::black_box(false);
    println!("{}", k(if c { Box::new(D(1)) } else { Box::new(S("x")) }));
    println!("{}", sl(&[if c { Box::new(D(2)) } else { Box::new(S("y")) }]));
    let h = H { f: if c { Box::new(D(3)) } else { Box::new(S("z")) }, g: if !c { &SD } else { &SS } };
    println!("{:?} {:?}", h.f, h.g);
    let a: [Box<dyn Debug>; 2] = [Box::new(D(4)), if c { Box::new(D(5)) } else { Box::new(S("w")) }];
    println!("{:?}", a);
    let t: (u8, Box<dyn Debug>) = (1, match c {
        true => Box::new(D(6)),
        false => Box::new(S("v")),
    });
    println!("{:?}", t);
    let o: Option<Box<dyn Debug>> = Some(if c { Box::new(D(7)) } else { Box::new(S("u")) });
    println!("{:?}", o);
    println!("{}", k({
        let n = 8;
        if c { Box::new(D(n)) } else { Box::new(S("t")) }
    }));
    println!("{}", r(if c { &SD } else { &SS }));
    let mut v: Vec<Box<dyn Debug>> = Vec::new();
    v.push(match 3 {
        0 => Box::new(D(9)),
        1 => Box::new(S("s")),
        _ => Box::new(1.5f64),
    });
    println!("{:?}", v);
}
