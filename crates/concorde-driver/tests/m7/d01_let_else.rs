//@ editions: 2015 2021 2024
// `let .. else`: temporaries of the initializer, bindings by value and by reference, the else block's exits.
struct D(&'static str);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}
impl D {
    fn opt(&self, some: bool) -> Option<usize> {
        if some { Some(self.0.len()) } else { None }
    }
}
fn pair(some: bool) -> Option<(D, D)> {
    if some { Some((D("pair a"), D("pair b"))) } else { None }
}

fn temp_init(some: bool) {
    println!("temp_init {}", some);
    let _l = D("local before");
    let Some(n) = D("init temp").opt(some) else {
        println!("else block");
        return;
    };
    println!("bound {}", n);
}

fn by_value(some: bool) {
    println!("by_value {}", some);
    let Some((a, _)) = pair(some) else {
        println!("else block");
        return;
    };
    println!("got {}", a.0);
}

fn by_ref(some: bool) {
    println!("by_ref {}", some);
    let o = pair(some);
    let Some((ref a, ref b)) = o else {
        println!("else block");
        return;
    };
    println!("got {} {}", a.0, b.0);
}

fn in_loop() {
    println!("in_loop");
    let mut i = 0;
    loop {
        i += 1;
        let _g = D("loop local");
        let Some(n) = D("loop temp").opt(i % 2 == 0) else {
            println!("else {}", i);
            if i > 3 {
                break;
            }
            continue;
        };
        println!("bound {} at {}", n, i);
    }
    println!("after loop");
}

fn nested_else(some: bool) -> usize {
    println!("nested_else {}", some);
    let outer = D("outer");
    let Some(n) = outer.opt(some) else {
        let inner = D("else local");
        println!("in else {}", inner.0);
        return 7;
    };
    n
}

fn main() {
    temp_init(true);
    temp_init(false);
    by_value(true);
    by_value(false);
    by_ref(true);
    by_ref(false);
    in_loop();
    println!("nested {}", nested_else(true));
    println!("nested {}", nested_else(false));
}
