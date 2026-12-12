//@ compile-flags: -C panic=abort
// `-C panic=abort`: `cfg(panic = "abort")` holds, and a panic prints its message and aborts (SIGABRT) without
// unwinding, so no destructor runs.
struct D;

impl Drop for D {
    fn drop(&mut self) {
        println!("dropped");
    }
}

fn main() {
    println!("{} {}", cfg!(panic = "abort"), cfg!(panic = "unwind"));
    let _d = D;
    if std::env::args().count() < 5 {
        panic!("boom");
    }
}
