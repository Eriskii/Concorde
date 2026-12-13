// `mem::zeroed::<&i32>()` fails rustc's validity check (`assert_zero_valid`): `panic_nounwind` prints rustc's
// message and the process aborts without unwinding (the check was a no-op: the program went on with a null
// reference, tests/ui `intrinsics/panic-uninitialized-zeroed.rs`). The checks that pass print nothing.
#![allow(deprecated, invalid_value)]
use std::mem;

struct D;
impl Drop for D {
    fn drop(&mut self) {
        println!("dropped (not printed: no unwinding)");
    }
}

fn main() {
    unsafe {
        let _ok: Option<&'static i32> = mem::zeroed();
        let _also: [Option<Box<u8>>; 2] = mem::zeroed();
        println!("zeroed options");
        let _d = D;
        let r: &i32 = mem::zeroed();
        println!("unreachable {}", r);
    }
}
