// Constants of raw pointer type as patterns compare the addresses (rustix's `Weak::get`: `match self.addr.load(..) {
// INVALID => .., NULL => .., addr => .. }` on a `*mut c_void`): "no stencil for op code 71 type 7".
use std::ffi::c_void;
use std::ptr::null_mut;
const NULL: *mut c_void = null_mut();
const INVALID: *mut c_void = 1 as *mut c_void;
const TWO: *const u8 = 2 as *const u8;
fn classify(p: *mut c_void) -> &'static str {
    match p {
        INVALID => "invalid",
        NULL => "null",
        _ => "addr",
    }
}
fn main() {
    let mut x = 5u32;
    let p = &mut x as *mut u32 as *mut c_void;
    println!("{} {} {}", classify(NULL), classify(INVALID), classify(p));
    for q in [TWO, 3 as *const u8] {
        println!("{}", match q { TWO => 2, _ => 0 });
    }
}
