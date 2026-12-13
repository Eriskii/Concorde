//@ edition: 2021
// A `let` statement in a closure reads nothing of its initializer's place beyond what its bindings take (rustc's
// `walk_local`), so `let (_, b) = v;` captures `v.1` alone and `v.0` stays the enclosing fn's. The capture analysis
// took a shared borrow of all of `v` (as for a `match` scrutinee), which with `v.1` moved captured all of `v` by value:
// the closure dropped `v.0` while the fn still used it (garbage, a double free). The lowering binds such a `let`
// through the captures of the parts. Found by the fuzzer (`tools/fuzz`, seed 1121).
#[derive(Debug)]
struct D(u32);

impl Drop for D {
    fn drop(&mut self) {
        println!("drop D({})", self.0);
    }
}

#[derive(Debug)]
struct P {
    a: String,
    b: D,
    c: (D, u8),
}

fn main() {
    let v = (String::from("xyz"), D(1));
    {
        let c = || {
            let (_, b) = v;
            println!("in {:?}", b);
        };
        println!("made");
    }
    println!("{:?}", v.0);
    let w = (String::from("abc"), D(2), D(3));
    {
        let c = || {
            let (_, b, _) = w;
            b.0
        };
        println!("{}", c());
    }
    println!("{:?} {:?}", w.0, w.2);
    let mut p = P { a: "p".to_string(), b: D(4), c: (D(5), 9) };
    {
        let mut f = || {
            let P { ref mut a, c: (_, ref n), .. } = p;
            a.push('!');
            *n as u32
        };
        println!("{}", f());
        println!("{}", f());
    }
    println!("{:?}", p);
    let q = P { a: "q".to_string(), b: D(6), c: (D(7), 1) };
    let g = move || {
        let P { b, c: (d, _), .. } = q;
        (b.0, d.0)
    };
    println!("{:?}", g());
    println!("{}", q.a);
    let r = &mut (D(8), String::from("r"));
    let mut h = || {
        let (_, s) = r;
        s.push('?');
        s.len()
    };
    println!("{}", h());
    println!("{:?}", r);
}
