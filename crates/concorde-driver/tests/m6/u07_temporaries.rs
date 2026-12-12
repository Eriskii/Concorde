// Temporaries and arguments live at the panic are dropped too, inner scopes first; a check (overflow, bounds)
// panics the same way as `panic!`. (Temporaries of a block's tail expression are left out: edition 2021 drops them
// after the block's locals, which the lowerer does not do yet, unwinding or not.)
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

fn fail(msg: &str) -> usize {
    panic!("{}", msg)
}

fn take(a: usize, b: usize) -> usize {
    a + b
}

fn add(x: u8, y: u8) -> u8 {
    let _g = D("add guard");
    x + y
}

fn main() {
    let r = panic::catch_unwind(|| {
        let _l = D("local");
        let r = take(D("temp").len(), {
            let _inner = D("block local");
            fail("in argument")
        });
        r
    });
    println!("1: {}", r.is_err());
    let r = panic::catch_unwind(|| {
        let _l = D("before overflow");
        add(200, 100)
    });
    println!("2: {}", r.is_err());
    let r = panic::catch_unwind(|| {
        let v = vec![D("v0"), D("v1")];
        let i = v.len() * 3;
        v[i].len()
    });
    println!("3: {}", r.is_err());
    let r = panic::catch_unwind(|| {
        for i in 0..5 {
            let _it = D(if i == 0 { "iter 0" } else { "iter n" });
            if i == 2 {
                let _deep = D("deep");
                fail("in loop");
            }
        }
    });
    println!("4: {}", r.is_err());
    let r = panic::catch_unwind(|| match Some(D("scrutinee")) {
        Some(ref d) if d.len() > 3 => {
            let _arm = D("arm local");
            fail("in arm")
        }
        _ => 0,
    });
    println!("5: {}", r.is_err());
}
