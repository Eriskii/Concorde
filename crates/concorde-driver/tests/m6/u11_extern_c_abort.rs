// A panic that reaches an `extern "C"` function's frame aborts (`panic in a function that cannot unwind`).
struct D(&'static str);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}

extern "C" fn callback(x: i32) -> i32 {
    let _c = D("callback local");
    if x > 1 {
        panic!("panic in extern C");
    }
    x
}

fn main() {
    let _m = D("main");
    println!("{}", callback(1));
    println!("{}", callback(2));
}
