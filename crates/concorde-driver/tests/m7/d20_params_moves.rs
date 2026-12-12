//@ editions: 2021
// Function parameters (dropped after the body's locals), pattern parameters, conditional moves behind drop flags,
// moves in loops with reinitialization.
struct D(&'static str);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}
fn consume(d: D) {
    println!("consume {}", d.0);
}

fn params(a: D, b: D, (c, d): (D, D)) {
    let _l = D("body local");
    println!("params {} {} {} {}", a.0, b.0, c.0, d.0);
}

fn param_moved(a: D, b: D) {
    consume(a);
    println!("still have {}", b.0);
}

fn cond_move(c: bool) {
    println!("cond_move {}", c);
    let a = D("maybe moved");
    let b = D("other");
    if c {
        consume(a);
    }
    println!("end {}", b.0);
}

fn match_move(k: u32) {
    println!("match_move {}", k);
    let a = D("match maybe");
    match k {
        0 => consume(a),
        1 => println!("kept"),
        _ => {
            let x = a;
            println!("rebound {}", x.0);
        }
    }
    println!("end");
}

fn loop_reinit() {
    println!("loop_reinit");
    let mut a = D("first");
    for i in 0..3 {
        if i == 1 {
            consume(a);
            a = D("reinit");
        } else {
            println!("keep {}", a.0);
        }
    }
    println!("end");
}

fn closure_params() {
    println!("closure_params");
    let f = |x: D, y: D| {
        let _z = D("closure local");
        println!("closure {} {}", x.0, y.0);
    };
    f(D("cx"), D("cy"));
    println!("end");
}

fn main() {
    params(D("a"), D("b"), (D("c"), D("d")));
    param_moved(D("pa"), D("pb"));
    cond_move(true);
    cond_move(false);
    for k in 0..3 {
        match_move(k);
    }
    loop_reinit();
    closure_params();
}
