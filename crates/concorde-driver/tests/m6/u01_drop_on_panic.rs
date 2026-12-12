// Destructors run while a panic unwinds: locals of every frame, newest first, then `main`'s, exit status 101.
struct D(&'static str);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}

fn leaf(n: u32) -> u32 {
    let _l = D("leaf");
    if n > 2 {
        panic!("boom at {}", n);
    }
    n
}

fn middle(n: u32) -> u32 {
    let _m1 = D("middle 1");
    let v = leaf(n);
    let _m2 = D("middle 2");
    v + leaf(n + 2)
}

fn main() {
    let _x = D("main x");
    {
        let _scoped = D("scoped, dropped before the panic");
    }
    let s = String::from("a string");
    let v = vec![D("vec 0"), D("vec 1")];
    println!("start {} {}", s, v.len());
    println!("middle(0) = {}", middle(0));
    let _y = D("main y");
    middle(1);
    println!("unreachable");
}
