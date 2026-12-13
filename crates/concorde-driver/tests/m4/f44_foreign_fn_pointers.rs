// A foreign fn used as a value (a fn pointer to a libSystem or other C function) is a function that calls it: it had
// no body ("no body for {extern#0}::abs"), so the build failed.
use std::ffi::{c_char, c_int};

#[repr(C)]
#[derive(Debug)]
struct DivT {
    quot: c_int,
    rem: c_int,
}

unsafe extern "C" {
    fn abs(x: c_int) -> c_int;
    fn strlen(s: *const c_char) -> usize;
    fn div(a: c_int, b: c_int) -> DivT;
}

#[inline(never)]
fn apply(f: unsafe extern "C" fn(c_int) -> c_int, x: c_int) -> c_int {
    unsafe { f(x) }
}

fn main() {
    let len: unsafe extern "C" fn(*const c_char) -> usize = strlen;
    let d: unsafe extern "C" fn(c_int, c_int) -> DivT = div;
    let fs = [abs as unsafe extern "C" fn(c_int) -> c_int];
    println!("{} {} {}", apply(abs, -7), unsafe { len(c"hello".as_ptr()) }, unsafe { fs[0](-1) });
    println!("{:?}", unsafe { d(23, 4) });
}
