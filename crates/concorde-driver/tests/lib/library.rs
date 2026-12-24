//! A library called from C (main.c): std, thread-locals with and without a destructor, threads, a panic caught inside.
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
thread_local!(static CALLS: Cell<u32> = const { Cell::new(0) });
thread_local!(static SEEN: RefCell<HashMap<String, u64>> = RefCell::new(HashMap::new()));

#[unsafe(no_mangle)]
pub static LIB_VERSION: u32 = 7;

#[unsafe(no_mangle)]
pub unsafe extern "C" fn lib_sum(p: *const u32, n: usize) -> u64 {
    CALLS.with(|c| c.set(c.get() + 1));
    unsafe { std::slice::from_raw_parts(p, n) }.iter().map(|&x| x as u64).sum()
}
#[unsafe(no_mangle)]
pub extern "C" fn lib_calls() -> u32 {
    CALLS.get()
}
#[unsafe(no_mangle)]
pub extern "C" fn lib_count(k: u64) -> u64 {
    SEEN.with_borrow_mut(|m| {
        *m.entry(format!("key {k}")).or_default() += k;
        m.values().sum()
    })
}
struct Loud(&'static str);
impl Drop for Loud {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}
#[inline(never)]
fn risky(x: i32) -> i32 {
    let _l = Loud("risky");
    if x < 0 {
        panic!("negative: {x}");
    }
    x * 2
}
#[unsafe(no_mangle)]
pub extern "C" fn lib_try(x: i32) -> i32 {
    std::panic::catch_unwind(|| risky(x)).unwrap_or(-1)
}
#[unsafe(no_mangle)]
pub extern "C" fn lib_threads(n: u32) -> u32 {
    (0..n).map(|i| std::thread::spawn(move || lib_count(i as u64) as u32)).map(|h| h.join().unwrap()).sum()
}
