//@ editions: 2021
// A panic inside a destructor while not unwinding: the panic unwinds through the remaining locals and fields, which
// are still dropped; `catch_unwind` resumes the program.
use std::panic;
struct D(&'static str);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}
struct P(&'static str);
impl Drop for P {
    fn drop(&mut self) {
        println!("panicking drop {}", self.0);
        panic!("panic in drop of {}", self.0);
    }
}
struct Holder {
    _a: D,
    _p: P,
    _b: D,
}

fn locals() {
    let _x = D("x");
    let _p = P("local");
    let _y = D("y");
    println!("end of locals");
}

fn fields() {
    let _h = Holder { _a: D("field a"), _p: P("field"), _b: D("field b") };
    let _after = D("declared after holder");
    println!("end of fields");
}

fn temp() {
    let _l = D("temp fn local");
    let n = (P("temp"), D("temp sibling")).1 .0.len();
    println!("unreached {}", n);
}

fn in_vec() {
    let _v = vec![D("v0"), D("v1")];
    let _w = vec![D("w0")];
    let _pv = vec![D("pv0"), D("pv1")];
    let _q = (D("q0"), P("in tuple"), D("q2"));
    println!("end of in_vec");
}

fn main() {
    panic::set_hook(Box::new(|info| {
        let msg = info.payload().downcast_ref::<String>().cloned().unwrap_or_default();
        eprintln!("hook: {}", msg);
    }));
    // (Each `as fn()`: a fn item coerced inside a tuple of an array literal from the first element's type is left
    // a zero-sized value, a checker gap found here.)
    let fns = [("locals", locals as fn()), ("fields", fields as fn()), ("temp", temp as fn()), ("in_vec", in_vec as fn())];
    for (name, f) in fns {
        println!("== {}", name);
        let r = panic::catch_unwind(f);
        println!("caught {}", r.is_err());
    }
    println!("end");
}
