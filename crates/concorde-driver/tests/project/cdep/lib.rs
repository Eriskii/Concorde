//! Safe functions around C code.
use std::ffi::{c_int, c_long, c_void};

unsafe extern "C" {
    fn c_sum(n: c_int, ...) -> c_int;
    fn c_calls() -> c_int;
    fn c_apply(f: extern "C" fn(c_long, *mut c_void) -> c_long, with: *mut c_void) -> c_long;
}

pub fn sum3(a: i32, b: i32, c: i32) -> i32 {
    unsafe { c_sum(3, a, b, c) }
}
pub fn calls() -> i32 {
    unsafe { c_calls() }
}
/// Calls `f` from C.
pub fn apply<F: FnMut(i64) -> i64>(mut f: F) -> i64 {
    extern "C" fn call<F: FnMut(i64) -> i64>(x: c_long, f: *mut c_void) -> c_long {
        unsafe { (*f.cast::<F>())(x) }
    }
    unsafe { c_apply(call::<F>, (&raw mut f).cast()) }
}
