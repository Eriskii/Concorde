//@ editions: 2021 2024
// `pin!` (a `super let` inside std's macro): the pinned value lives as long as the `let` that holds the pin.
use std::pin::{pin, Pin};
struct D(&'static str);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}
fn use_pin(p: Pin<&mut D>) -> usize {
    println!("use {}", p.0);
    p.0.len()
}

fn main() {
    println!("let pin");
    {
        let mut p = pin!(D("pinned"));
        println!("made");
        use_pin(p.as_mut());
        println!("end of scope");
    }
    println!("pin in argument");
    let n = use_pin(pin!(D("arg pinned")));
    println!("n {}", n);
    println!("end");
}
