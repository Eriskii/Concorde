//@ editions: 2021
// A field moved out as a by-value method receiver (`self.a = self.a.with(x)`, aho-corasick's prefilter builder) is a
// move of that part only: the assignment must not drop the moved-out old value again (it was a double free), and the
// rest of the local is still dropped at its end (it leaked). A receiver found through a box (`s.x.with(..)` with
// `x: Box<D>`) moves the box's contents: a later assignment frees the old box without dropping them.
struct D(&'static str, Vec<u32>);

impl Drop for D {
    fn drop(&mut self) {
        println!("drop {} {}", self.0, self.1.len());
    }
}

impl D {
    fn with(mut self, s: &'static str) -> D {
        self.0 = s;
        self
    }
    fn into_name(self) -> &'static str {
        let n = self.0;
        drop(self);
        n
    }
}

struct B {
    n: u32,
    a: D,
    b: D,
}

impl B {
    fn new(p: &'static str) -> B {
        B { n: 0, a: D(p, vec![1; 3]), b: D("b", vec![2; 2]) }
    }
    fn set(mut self, n: u32) -> B {
        self.n = n;
        self.a = self.a.with("a2");
        self.b = self.b.with("b2");
        self
    }
}

struct W(B, D);

fn local() {
    let mut b = B::new("local");
    b.a = b.a.with("local2");
    println!("local {} {}", b.a.0, b.b.0);
}

fn param(mut b: B) {
    b.b = b.b.with("param b2");
    println!("param {} {}", b.a.0, b.b.0);
}

fn nested() {
    let mut w = W(B::new("nested"), D("w1", vec![]));
    w.0.a = w.0.a.with("nested2");
    w.1 = w.1.with("w1 again");
    println!("nested {} {}", w.0.a.0, w.1.0);
}

fn tuple() {
    let mut t = (D("t0", vec![0]), D("t1", vec![1]));
    t.1 = t.1.with("t1 new");
    println!("tuple {} {}", t.0.0, t.1.0);
}

fn moved_not_reassigned() {
    let b = B::new("gone");
    println!("name {}", b.a.into_name());
    println!("after into_name {}", b.b.0);
}

fn conditional(c: bool) {
    let b = B::new("cond");
    if c {
        println!("taken {}", b.a.into_name());
    }
    println!("end of conditional {c}");
}

fn boxed() {
    let mut bx = Box::new(B::new("boxed"));
    bx.a = bx.a.with("boxed2");
    println!("boxed {}", bx.a.0);
}

struct S {
    x: Box<D>,
    y: D,
}

fn box_field() {
    let mut s = S { x: Box::new(D("x", vec![])), y: D("y", vec![]) };
    let d = s.x.with("x2");
    println!("got {}", d.0);
    s.x = Box::new(D("x3", vec![]));
    println!("reassigned {} {}", s.x.0, s.y.0);
}

fn box_field_left() {
    let s = S { x: Box::new(D("bx", vec![])), y: D("by", vec![]) };
    let d = s.x.with("bx2");
    println!("got {}", d.0);
}

fn box_local() {
    let bx = Box::new(D("cx", vec![]));
    let d = bx.with("cx2");
    println!("got {}", d.0);
}

// Method implicit deref still moves partially. Assignment skips moved contents; box later drops replacement even on nonmoving branch.
fn reinit_box(move_it: bool) {
    let mut bx = Box::new(D("before", vec![1, 2]));
    if move_it {
        *bx = bx.with("after");
        *bx = (bx).with("again");
    }
    println!("box {} {:?}", bx.0, bx.1);
    let mut nested = Box::new(bx);
    **nested = nested.with("nested");
}

fn main() {
    let b = B::new("a").set(3);
    println!("{} {} {}", b.n, b.a.0, b.b.0);
    local();
    param(B::new("param"));
    nested();
    tuple();
    moved_not_reassigned();
    conditional(true);
    conditional(false);
    boxed();
    box_field();
    box_field_left();
    box_local();
    reinit_box(false);
    reinit_box(true);
}
