//@ editions: 2021 2024
// Temporary lifetime extension in `let` initializers: through `&`, tuples, arrays, struct literals, casts, blocks
// and `if`/`match` arms; not through calls, method receivers or match scrutinees.
struct D(&'static str);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}
impl D {
    fn me(&self) -> &D {
        self
    }
}
struct R<'a> {
    r: &'a D,
}
fn id(d: &D) -> &D {
    d
}

fn main() {
    println!("ref");
    let a = &D("ref temp");
    println!("a {}", a.0);
    println!("tuple");
    let t = (&D("tuple temp"), 1);
    println!("t {}", (t.0).0);
    println!("array");
    let arr = [&D("array temp")];
    println!("arr {}", arr[0].0);
    println!("struct");
    let s = R { r: &D("struct temp") };
    println!("s {}", s.r.0);
    println!("block");
    let b = {
        let _x = D("block local");
        &D("block tail temp")
    };
    println!("b {}", b.0);
    println!("if");
    let c = if a.0.len() > 2 { &D("if temp") } else { &D("else temp") };
    println!("c {}", c.0);
    println!("match arm");
    let m = match 1 {
        1 => &D("arm temp"),
        _ => &D("other arm"),
    };
    println!("m {}", m.0);
    println!("call not extending");
    let i = id(&D("call arg temp")).0;
    println!("i {}", i);
    println!("method receiver");
    let r = D("receiver temp").me().0;
    println!("r {}", r);
    println!("match scrutinee");
    let n = match &D("scrutinee temp") {
        d => d.0.len(),
    };
    println!("n {}", n);
    println!("nested ref");
    let nr = &&D("nested temp");
    println!("nr {}", nr.0);
    println!("mut ref");
    let mr = &mut D("mut temp");
    mr.0 = "mut temp changed";
    println!("mr {}", mr.0);
    println!("dyn");
    let dy: &dyn std::any::Any = &D("dyn temp");
    println!("dy {}", dy.is::<D>());
    println!("field of temp");
    let f = &(D("field temp a"), D("field temp b")).1;
    println!("f {}", f.0);
    println!("end");
}
