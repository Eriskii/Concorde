// A closure does not capture a place its patterns never read (edition 2021: `match p0.0 { (_,) => .. }` needs nothing
// of `p0.0`, so rustc captures nothing of `p0`), and its lowering may not look the place up: the scrutinee's root was
// an unbound local of the closure's body ("unbound local", a build failure). Found by the fuzzer (`tools/fuzz`, seeds
// 11, 30).
#[derive(Debug)]
struct P {
    a: (u8, String),
    b: Vec<u32>,
}

fn main() {
    let p0 = &((3u8,), 7u32);
    let s = P { a: (1, "one".to_string()), b: vec![1, 2] };
    let c = || {
        match p0.0 {
            (_,) => println!("tuple of wildcards"),
        }
        if let (_, _) = s.a {
            println!("if let");
        }
        match s {
            P { .. } => println!("struct rest"),
        }
        let (_, _) = p0.0 .0.checked_add(1).map(|x| (x, x)).unwrap_or((0, 0));
        7
    };
    println!("{}", c());
    let mut n = 0u32;
    let mut d = || {
        match (s.b.len(), &s.a) {
            (_, (_, _)) => n += 1,
        }
    };
    d();
    d();
    println!("{} {:?}", n, s);
}
