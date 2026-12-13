// `let` forms: a declared-only or-pattern (`let (x, Ok(y) | Err(y));`) declares the first alternative's bindings,
// which the others share; `let _ = x;` reads and moves nothing (in a `move` closure it does not capture `x`).
struct D(&'static str);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}

fn main() {
    let (x, Ok(y) | Err(y), z);
    x = D("x");
    y = D("y");
    z = D("z");
    let ((true, a, b) | (false, b, a)) = (false, D("1"), D("2"));
    println!("{} {} {} {} {}", x.0, y.0, z.0, a.0, b.0);
    let w = D("w");
    let c = move || {
        let _ = w;
        println!("closure");
    };
    c();
    drop(c);
    println!("end");
    let _ = w;
}
