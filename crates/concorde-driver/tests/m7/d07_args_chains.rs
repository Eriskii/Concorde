//@ editions: 2015 2021 2024
// Temporaries in function arguments, method chains and plain blocks.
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
    fn me(&self) -> &D {
        self
    }
    fn wrap(&self, s: &'static str) -> D {
        println!("wrap {} -> {}", self.0, s);
        D(s)
    }
    fn len(&self) -> usize {
        self.0.len()
    }
}
fn two(a: &D, b: &D) -> usize {
    println!("two {} {}", a.0, b.0);
    a.0.len() + b.0.len()
}
fn own(a: D, b: usize) -> usize {
    println!("own {} {}", a.0, b);
    b
}
fn mk(s: &'static str) -> D {
    println!("mk {}", s);
    D(s)
}

fn main() {
    println!("args");
    let n = two(&mk("arg1"), &mk("arg2"));
    println!("n {}", n);
    println!("nested args");
    let m = two(&mk("outer").wrap("wrapped"), &D("plain"));
    println!("m {}", m);
    println!("owned arg");
    let k = own(mk("owned"), mk("len temp").len());
    println!("k {}", k);
    println!("chain");
    let c = mk("c1").wrap("c2").wrap("c3").me().name().len();
    println!("c {}", c);
    println!("statement chain");
    mk("s1").wrap("s2").me().len();
    println!("block arg");
    let b = two(
        &{
            let _inner = D("block local");
            mk("block tail")
        },
        &D("second"),
    );
    println!("b {}", b);
    println!("block expression");
    let x = {
        let _l = D("blk local");
        mk("blk temp").len()
    };
    println!("x {}", x);
    println!("unused value");
    mk("unused");
    println!("binary op");
    let y = mk("lhs").len() + mk("rhs").len();
    println!("y {}", y);
    println!("compare");
    if mk("cmp a").name() == mk("cmp b").name() {
        println!("equal");
    }
    println!("end");
}
