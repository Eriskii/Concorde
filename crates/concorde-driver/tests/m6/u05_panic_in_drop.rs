// A destructor that panics while a panic unwinds: the process aborts (`panic in a destructor during cleanup`).
struct Bomb;
impl Drop for Bomb {
    fn drop(&mut self) {
        println!("bomb drop");
        panic!("panic in drop");
    }
}

struct D(&'static str);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}

fn main() {
    let _d = D("outer");
    let _b = Bomb;
    let _e = D("inner");
    panic!("first panic");
}
