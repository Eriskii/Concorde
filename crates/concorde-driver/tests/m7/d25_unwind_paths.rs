//@ editions: 2021 2024
// Panics through the constructs whose drops changed: a `for` body (the iterator's rest is dropped), a match guard
// (nothing was moved yet), a partially moved local, a struct update base, a `super let` (pin!), a let-else block.
use std::panic;
use std::pin::pin;
struct D(&'static str);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}
struct S {
    a: D,
    b: D,
}
fn boom(what: &str) -> bool {
    panic!("boom in {}", what)
}

fn in_for() {
    let _l = D("for fn local");
    for d in vec![D("i0"), D("i1"), D("i2")] {
        if d.0 == "i1" {
            boom("for");
        }
    }
}

fn in_guard() {
    let v = Some(D("guarded"));
    match v {
        Some(d) if boom(d.0) => println!("unreachable"),
        _ => println!("unreachable"),
    }
}

fn after_partial_move() {
    let t = (D("t0"), D("t1"), D("t2"));
    let (a, _, _) = t;
    println!("moved {}", a.0);
    boom("partial");
}

fn in_update_base() {
    let base = S { a: D("base a"), b: D("base b") };
    let _n = S { a: D("new a"), ..base };
    boom("update");
}

fn in_pinned() {
    let p = pin!(D("pinned"));
    println!("pinned {}", p.0);
    boom("pinned");
}

fn in_let_else() {
    let _l = D("let-else local");
    let Some(_x) = D("let-else temp").0.strip_prefix("zzz") else {
        let _e = D("else local");
        boom("let-else");
        return;
    };
}

fn in_or_pattern() {
    let e: Result<D, D> = Err(D("or value"));
    match e {
        Ok(d) | Err(d) => {
            println!("bound {}", d.0);
            boom("or");
        }
    }
}

fn main() {
    panic::set_hook(Box::new(|info| {
        let msg = info.payload().downcast_ref::<String>().cloned().unwrap_or_default();
        eprintln!("hook: {}", msg);
    }));
    let fns = [
        ("in_for", in_for as fn()),
        ("in_guard", in_guard as fn()),
        ("after_partial_move", after_partial_move as fn()),
        ("in_update_base", in_update_base as fn()),
        ("in_pinned", in_pinned as fn()),
        ("in_let_else", in_let_else as fn()),
        ("in_or_pattern", in_or_pattern as fn()),
    ];
    for (name, f) in fns {
        println!("== {}", name);
        let r = panic::catch_unwind(f);
        println!("caught {}", r.is_err());
    }
}
