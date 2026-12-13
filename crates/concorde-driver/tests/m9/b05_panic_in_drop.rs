// A panic while unwinding from another one (a destructor panics): the process aborts after printing the second
// panic's backtrace.
struct Bomb(&'static str);

impl Drop for Bomb {
    fn drop(&mut self) {
        panic!("dropping {}", self.0);
    }
}

#[inline(never)]
fn run() {
    let _b = Bomb("b");
    panic!("first");
}

fn main() {
    run();
}
