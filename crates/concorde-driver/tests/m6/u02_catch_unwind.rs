// `catch_unwind`: the panic is caught with its payload, drops inside the closure run first, execution continues.
use std::panic;

struct D(&'static str);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}

fn payload_text(p: &Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = p.downcast_ref::<&str>() {
        format!("&str: {}", s)
    } else if let Some(s) = p.downcast_ref::<String>() {
        format!("String: {}", s)
    } else {
        "other".to_string()
    }
}

fn main() {
    let _outer = D("outer");
    let ok = panic::catch_unwind(|| {
        let _a = D("ok closure");
        7
    });
    println!("ok: {:?}", ok);
    let r = panic::catch_unwind(|| {
        let _a = D("closure a");
        let _b = D("closure b");
        panic!("literal payload");
    });
    match &r {
        Ok(()) => println!("no panic"),
        Err(p) => println!("caught {}", payload_text(p)),
    }
    let n = 42;
    let r2 = panic::catch_unwind(|| {
        let _c = D("closure c");
        if n > 0 {
            panic!("formatted payload {}", n);
        }
    });
    println!("caught {}", payload_text(&r2.unwrap_err()));
    // Nested: the inner catch stops it, the outer sees Ok.
    let outer = panic::catch_unwind(|| {
        let inner = panic::catch_unwind(|| {
            let _d = D("inner d");
            panic!("inner");
        });
        println!("inner is_err {}", inner.is_err());
        5
    });
    println!("outer {:?}", outer);
    println!("end");
}
