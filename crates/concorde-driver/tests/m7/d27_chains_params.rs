//@ editions: 2024
// Let chains (2024): what earlier lets bound is dropped when a later condition fails; pattern parameters keep what
// their bindings leave; `[x; 0]` drops `x`; a unit struct statement drops at once; packed fields drop aligned.
struct D(&'static str);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}
impl D {
    fn opt(&self, some: bool) -> Option<D> {
        if some { Some(D("inner")) } else { None }
    }
}
struct Unit;
impl Drop for Unit {
    fn drop(&mut self) {
        println!("drop unit");
    }
}
struct Aligned(u64);
impl Drop for Aligned {
    fn drop(&mut self) {
        let aligned = (self as *mut Aligned as usize) % 8 == 0;
        println!("drop aligned {} {}", self.0, aligned);
    }
}
#[repr(packed)]
struct Packed(u8, Aligned);

fn chain(a: bool, b: bool) {
    println!("chain {} {}", a, b);
    if let Some(x) = D("first scrutinee").opt(a)
        && let Some(y) = D("second scrutinee").opt(b)
    {
        println!("both {} {}", x.0, y.0);
    } else {
        println!("else");
    }
    println!("end");
}

fn chain_false(a: bool) {
    println!("chain_false {}", a);
    if let Some(x) = D("scrutinee").opt(a)
        && x.0.is_empty()
    {
        println!("unreachable {}", x.0);
    } else {
        println!("else");
    }
    println!("end");
}

fn while_chain() {
    println!("while_chain");
    let mut n = 0;
    while let Some(x) = D("while scrutinee").opt(n < 3)
        && n < 2
    {
        n += 1;
        println!("body {} {}", n, x.0);
    }
    println!("end {}", n);
}

fn params((a, _): (D, D), (_, b): (D, D)) {
    println!("params {} {}", a.0, b.0);
}

fn main() {
    chain(true, true);
    chain(true, false);
    chain(false, true);
    chain_false(true);
    chain_false(false);
    while_chain();
    params((D("p0"), D("p1")), (D("p2"), D("p3")));
    println!("repeat zero");
    let z: [D; 0] = [D("repeated"); 0];
    println!("len {}", z.len());
    println!("unit statement");
    Unit;
    println!("after unit");
    println!("packed");
    {
        let _p = Packed(1, Aligned(7));
    }
    println!("end");
}
