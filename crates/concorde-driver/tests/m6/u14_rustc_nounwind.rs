// A `#[rustc_nounwind]` fn cannot unwind: its frame's drops run, then the process aborts (`panic in a function that
// cannot unwind`), as for `extern "C"` (u11). A caught panic before shows the calls into it are ordinary.
#![feature(rustc_attrs)]
use std::panic;

struct D(&'static str);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}

#[rustc_nounwind]
fn no_unwind(x: u32) -> u32 {
    let _d = D("nounwind local");
    if x > 1 {
        panic!("in rustc_nounwind");
    }
    x
}

fn may_panic(x: u32) -> u32 {
    if x > 1 {
        panic!("ordinary");
    }
    x
}

fn main() {
    let _m = D("main");
    println!("{}", no_unwind(1));
    println!("caught {}", panic::catch_unwind(|| may_panic(2)).is_err());
    println!("{}", no_unwind(2));
}
