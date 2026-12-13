// C-variadic definitions (`unsafe extern "C" fn f(n: u32, args: ...)`): the variadic arguments arrive on the stack after
// the named ones (Apple arm64), the `...` parameter is a `VaList` reading them 8 bytes at a time, after C's default
// promotions; `clone` copies the cursor (`va_copy`), a `VaList` passes to another fn, a method takes one too.
use std::ffi::VaList;

unsafe extern "C" fn sum(n: u32, mut ap: ...) -> i64 {
    let mut s = 0;
    for _ in 0..n {
        s += unsafe { ap.next_arg::<i64>() };
    }
    s
}

#[allow(improper_ctypes_definitions)]
unsafe extern "C" fn mix(mut ap: ...) -> (i32, f64, *const u8, u64) {
    unsafe { (ap.next_arg(), ap.next_arg(), ap.next_arg(), ap.next_arg()) }
}

unsafe fn vsum(n: u32, mut ap: VaList<'_>) -> i32 {
    let mut s = 0;
    for _ in 0..n {
        s += unsafe { ap.next_arg::<i32>() };
    }
    s
}

unsafe extern "C" fn twice(n: u32, ap: ...) -> i32 {
    let copy = ap.clone();
    unsafe { vsum(n, ap) * 10 + vsum(n - 1, copy) }
}

struct S(i32);

impl S {
    unsafe extern "C" fn add(&self, a: i32, mut ap: ...) -> i32 {
        self.0 + a + unsafe { ap.next_arg::<i32>() }
    }
}

fn main() {
    let x = 7u8;
    unsafe {
        println!("{}", sum(3, 10i64, 20i64, 30i64));
        println!("{}", sum(0));
        let (a, b, p, c) = mix(-5i32, 2.5f64, &x as *const u8, u64::MAX);
        println!("{a} {b} {} {c}", *p);
        println!("{}", twice(3, 1i32, 2i32, 3i32));
        println!("{}", S(100).add(20, 3i32));
    }
}
