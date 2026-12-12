// Temporaries of a block's tail expression: edition 2021 drops them after the block's locals (2024 before them:
// e02). Function bodies, `let` initializers, branches, loop bodies, closures, and a panic unwinding through a tail.
use std::panic;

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

fn body_tail() -> usize {
    let _l = D("fn local");
    D("fn tail temp").len()
}

fn early(ok: bool) -> Result<usize, String> {
    let _l = D("early local");
    let n = check(&D("question temp"), ok)?;
    Ok(n)
}

fn check(_d: &D, ok: bool) -> Result<usize, String> {
    if ok { Ok(1) } else { Err("no".to_string()) }
}

fn fail(_d: &D) -> usize {
    panic!("in tail")
}

fn main() {
    println!("body {}", body_tail());
    let n = {
        let _a = D("let block local");
        D("let tail temp").len()
    };
    println!("let {}", n);
    if n > 0 {
        let _b = D("branch local");
        D("branch tail temp").len();
    }
    for i in 0..2 {
        let _c = D("loop local");
        if i == 1 {
            D("loop tail temp").len()
        } else {
            0
        };
    }
    let f = || {
        let _d = D("closure local");
        D("closure tail temp").len()
    };
    println!("closure {}", f());
    println!("early {:?}", early(true));
    println!("early {:?}", early(false));
    let r = panic::catch_unwind(|| {
        let _e = D("unwound local");
        fail(&D("unwound tail temp"))
    });
    println!("unwound {}", r.is_err());
}
