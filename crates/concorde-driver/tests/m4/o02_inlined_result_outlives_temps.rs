// The result of an inlined body is moved out before the body's temporaries are dropped: `*Box::new(x)` in tail position
// is read before its box is freed (fuzz seed 5033, which crashed in some runs only).
use std::hint::black_box as bb;

struct D(u32);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop D({})", self.0);
    }
}
#[allow(dead_code)]
enum E {
    A { x: i128 },
    V { x: Vec<u64> },
    D(u8, D),
}
fn gbox<T>(x: T) -> Box<T> {
    Box::new(x)
}
fn unbox<T>(x: T) -> T {
    *Box::new(x)
}
fn early(k: u32) -> [u64; 5] {
    if k > 2 {
        return *Box::new([k as u64; 5]);
    }
    *gbox([7; 5])
}
fn show(e: &E) {
    match e {
        E::A { x } => println!("A {x}"),
        E::V { x } => println!("V {x:?}"),
        E::D(a, d) => println!("D {a} {}", d.0),
    }
}

fn main() {
    let c = |k: u32| {
        let e: Vec<u64> = (|| *Box::new(vec![9995u64, k as u64]))();
        println!("{e:?}");
    };
    c(3);
    for k in 0..4u32 {
        let e = match bb(k) % 4 {
            0 => E::D(94, D(25)),
            1 => E::A { x: -1848858135126191464279842 },
            2 => (|| *gbox(E::V { x: vec![9995u64] }))(),
            _ => (|| *gbox(E::D(3, D(k))))(),
        };
        show(&e);
        println!("{:?} {:?}", early(bb(k)), (|| *Box::new([k as u16; 9]))());
    }
    let s = (|| unbox((String::from("a string on the heap"), 5u8, [1u64, 2, 3])))();
    println!("{s:?}");
    let t = (|| (*Box::new((D(1), D(2)))).1)();
    println!("kept {}", t.0);
}
