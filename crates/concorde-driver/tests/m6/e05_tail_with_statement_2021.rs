// Edition 2021: a block tail's temporaries belong to the enclosing statement and are dropped with its other
// temporaries, in creation order (after a call that takes the block's value); in a terminating scope (a branch, a
// loop body) at its end. e06: 2024.
struct D(&'static str);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}
impl D {
    fn len(&self) -> usize {
        self.0.len()
    }
}

fn show(a: &D, n: usize) {
    println!("show {} {}", a.0, n);
}

fn main() {
    show(&D("arg temp"), {
        let _a = D("block local");
        D("tail temp").len()
    });
    println!("after 1");
    let v = (D("tuple temp").len(), {
        let _b = D("block local 2");
        D("tail temp 2").len()
    });
    println!("after 2 {:?}", v);
    let w = if v.0 > 0 {
        let _c = D("then local");
        D("then tail temp").len()
    } else {
        0
    };
    println!("after 3 {}", w);
    for i in 0..2 {
        let _l = D("loop local");
        match D("loop tail temp").len() + i {
            n => println!("loop {}", n),
        }
    }
    println!("end");
}
