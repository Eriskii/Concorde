//@ proc-macro: hygiene.rs
// Hygiene of proc-macro output: mixed-site locals do not shadow the caller's, call-site ones do.
extern crate hygiene;
use hygiene::{call_let, mixed_counter, mixed_let};

fn main() {
    let x = 1;
    mixed_let!(100);
    println!("{}", x);
    call_let!(5);
    println!("{}", x);
    let y = mixed_counter!();
    println!("{} {}", x, y);
}
