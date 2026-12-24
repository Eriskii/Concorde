//! A library called from C (main.c): std, thread-locals with and without a destructor, threads, a panic caught inside,
//! integers of 8 and 16 bits (whose upper bits C counts on), calls back into C, and constructors, which run when it is
//! loaded.
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::sync::Mutex;
thread_local!(static CALLS: Cell<u32> = const { Cell::new(0) });
thread_local!(static SEEN: RefCell<HashMap<String, u64>> = RefCell::new(HashMap::new()));

#[unsafe(no_mangle)]
pub static LIB_VERSION: u32 = 7;

static LOADED: Mutex<Vec<&str>> = Mutex::new(vec![]);
extern "C" fn first() {
    LOADED.lock().unwrap().push("first");
}
extern "C" fn second() {
    LOADED.lock().unwrap().push("second");
}
#[used]
#[cfg_attr(target_os = "macos", unsafe(link_section = "__DATA,__mod_init_func"))]
#[cfg_attr(target_os = "linux", unsafe(link_section = ".init_array"))]
static ON_LOAD: [extern "C" fn(); 2] = [first, second];

/// What the constructors did, and how many arguments the program has.
#[unsafe(no_mangle)]
pub extern "C" fn lib_loaded() {
    println!("loaded {:?}, {} arguments", LOADED.lock().unwrap(), std::env::args().count());
}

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

// (What a sum leaves above 8 or 16 bits must not reach C.)
#[unsafe(no_mangle)]
pub extern "C" fn lib_u8(a: u8, b: u8) -> u8 {
    a.wrapping_add(b)
}
#[unsafe(no_mangle)]
pub extern "C" fn lib_i8(a: i8, b: i8) -> i8 {
    a.wrapping_add(b)
}
#[unsafe(no_mangle)]
pub extern "C" fn lib_u16(a: u16, b: u16) -> u16 {
    a.wrapping_mul(b)
}
#[unsafe(no_mangle)]
pub extern "C" fn lib_i16(a: i16, b: i16) -> i16 {
    a.wrapping_sub(b)
}
type Each = extern "C" fn(*mut u64, u8, i8, u16, i16, bool) -> i16;
type Many = extern "C" fn(u8, i8, u16, i16, u8, i8, u16, i16, u8, i8, u16, i16, f64) -> i64;
/// Calls `each` with what does not fit the types, and adds up what it returns.
#[unsafe(no_mangle)]
pub extern "C" fn lib_each(ctx: *mut u64, n: u32, each: Each) -> i64 {
    let mut sum = 0;
    for i in 0..n {
        let k = i.wrapping_mul(0x9E37_79B9) >> 7;
        let (a, b, c, d) = (k as u8, k as i8, k as u16, k as i16);
        sum += each(ctx, a.wrapping_add(200), b.wrapping_mul(3), c.wrapping_mul(5), d.wrapping_sub(9), k % 3 == 0) as i64;
    }
    sum
}
/// More arguments than there are registers for.
#[unsafe(no_mangle)]
pub extern "C" fn lib_many(k: u32, many: Many) -> i64 {
    let (a, b, c, d) = (k as u8, k as i8, k as u16, k as i16);
    let (a2, b2, c2, d2) = (a.wrapping_mul(3), b.wrapping_add(7), c.wrapping_add(9), d.wrapping_neg());
    let (a3, b3, c3, d3) = (a.wrapping_mul(5), !b, c << 3, d.wrapping_mul(77));
    let (a4, b4, c4, d4) = (a.wrapping_sub(9), b << 1, !c, d << 2);
    many(a2, b2, c2, d2, a3, b3, c3, d3, a4, b4, c4, d4, k as f64) + many(a, b, c, d, a, b, c, d, a, b, c, d, 0.5)
}
