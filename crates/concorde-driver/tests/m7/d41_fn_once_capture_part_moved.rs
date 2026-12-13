//@ editions: 2021
// A binding that moves a part of a `FnOnce` closure's by-value capture of a field path (`w.0`, captured whole because
// the body assigns it) leaves the rest to the capture's drop at the body's end: `let S0 { c, .. } = w.0;` moves `c`,
// and only `a` is dropped there. The capture was dropped whole, `c` a second time (a freed box read, then an abort).
// Found by the fuzzer (`tools/fuzz`, seed 7074).
#[derive(Debug)]
struct D(u32);

impl Drop for D {
    fn drop(&mut self) {
        println!("drop D({})", self.0);
    }
}

struct S0 {
    a: D,
    b: usize,
    c: Box<D>,
}

fn main() {
    let mut w = (1u8, (S0 { a: D(4), b: 2, c: Box::new(D(5)) },));
    let c2 = || {
        w.1.0 = S0 { a: D(6), b: 5, c: Box::new(D(7)) };
        let S0 { b, c, .. } = w.1.0;
        println!("{} {:?}", b, c);
    };
    c2();
    println!("end");
    let mut v = (S0 { a: D(8), b: 1, c: Box::new(D(9)) },);
    let c3 = || {
        for i in 0..2u32 {
            v.0 = S0 { a: D(10 + i), b: 3, c: Box::new(D(20 + i)) };
        }
        match v.0 {
            S0 { a, b: 3, .. } => println!("a {:?}", a),
            _ => println!("other"),
        }
    };
    c3();
    println!("end2");
}
