// A struct update's base inside a closure (edition 2021 captures places): `S0 { b: .., ..v.c.1 }` in a closure that
// captured all of `v` (it assigns `v`) takes the base's fields through that capture. The lowering looked for a
// capture of each field and failed ("a struct update's base field that is not captured"). Found by the fuzzer
// (`tools/fuzz`, seed 4).
#[derive(Debug, Clone)]
struct S0 {
    a: u32,
    b: String,
}

#[derive(Debug)]
struct S2 {
    c: (Vec<usize>, S0),
    d: bool,
}

#[derive(Debug, Clone, Copy)]
struct P {
    x: u8,
    y: u8,
}

fn main() {
    let mut v = S2 { c: (vec![1, 2], S0 { a: 7, b: "seven".into() }), d: true };
    {
        let mut c = || {
            let s = S0 { b: "new".to_string(), ..v.c.1 };
            v = S2 { c: (vec![3], s), d: !v.d };
            v.c.1.a += 1;
            v.c.1.a
        };
        println!("{}", c());
        println!("{}", c());
    }
    println!("{:?}", v);
    let p = P { x: 1, y: 2 };
    let mut q = (p, 5u8);
    let mut c2 = || {
        let r = P { x: 9, ..q.0 };
        q = (r, q.1 + 1);
        q.0.x + q.0.y + q.1
    };
    println!("{} {}", c2(), c2());
    println!("{:?}", q);
    let w = (S0 { a: 1, b: "w".into() }, 3);
    let c3 = move || S0 { a: 2, ..w.0 };
    println!("{:?}", c3());
}
