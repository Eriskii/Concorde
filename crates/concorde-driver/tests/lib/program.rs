//! A program with C and C++ code in it (program.c and program_cc.cc, linked as a static library) that it calls and that
//! calls it back.
use std::cell::Cell;
use std::ffi::{c_char, c_int};

#[link(name = "program_c", kind = "static")]
unsafe extern "C" {
    fn c_small(a: u8, b: i8, c: u16, d: i16, e: bool) -> i64;
    fn c_u8(a: u8) -> u8;
    fn c_i8(a: i8) -> i8;
    fn c_i16(a: i16) -> i16;
    /// Keeps many numbers of its own across the calls of `rs_mix`.
    fn c_keeps(a: u64, b: u64, c: u64, d: u64, e: u64, f: u64) -> u64;
    fn c_floats(a: f64, b: f32) -> f64;
    /// `n` doubles and `n` ints, in turns.
    fn c_varargs(n: c_int, ...) -> f64;
    fn c_text(s: *const c_char) -> c_int;
    fn c_nested(depth: u32) -> u64;
    /// Whether the stack is aligned as C code expects.
    fn c_aligned() -> c_int;
    /// Adds `n` and the length of a name to `RS_TOTAL`, and gives what it was.
    fn c_total(n: u64) -> u64;
    /// Registers a handler for the end, twice; the order of the constructors and the number of arguments.
    fn c_started() -> c_int;
    fn cc_objects() -> c_int;
}
unsafe extern "C" {
    fn atexit(f: extern "C" fn()) -> c_int;
}

thread_local!(static CALLS: Cell<u64> = const { Cell::new(0) });

/// Statics that the C code reads and writes.
#[unsafe(no_mangle)]
pub static RS_NAMES: [&std::ffi::CStr; 2] = [c"one", c"three"];
#[unsafe(no_mangle)]
pub static RS_TOTAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(40);

#[unsafe(no_mangle)]
pub extern "C" fn rs_small(a: u8, b: i8, c: u16, d: i16) -> i8 {
    ((a as u32).wrapping_mul(c as u32) as i32).wrapping_add(b as i32 * d as i32) as i8
}
#[unsafe(no_mangle)]
pub extern "C" fn rs_u16(a: u16) -> u16 {
    a.wrapping_mul(251).wrapping_add(9)
}
/// Uses every register there is.
#[unsafe(no_mangle)]
pub extern "C" fn rs_mix(a: u64, b: u64) -> u64 {
    CALLS.set(CALLS.get() + 1);
    let mut v: [u64; 14] = std::array::from_fn(|i| a.rotate_left(i as u32 * 5) ^ b.wrapping_mul(i as u64 | 1));
    for i in 0..40 {
        let (x, y, z) = (v[i % 14], v[(i + 5) % 14], v[(i + 9) % 14]);
        v[(i + 1) % 14] = x.wrapping_mul(y | 1).wrapping_add(z.rotate_right(11));
    }
    v.iter().fold(unsafe { c_aligned() } as u64, |s, x| s.rotate_left(7) ^ x)
}
#[unsafe(no_mangle)]
pub extern "C" fn rs_float(a: f64, b: f32) -> f32 {
    (a * 0.5 + b as f64) as f32
}
#[unsafe(no_mangle)]
pub extern "C" fn rs_nested(depth: u32) -> u64 {
    let below = if depth == 0 { 1 } else { unsafe { c_nested(depth - 1) } };
    format!("{depth}:{below}").bytes().map(u64::from).sum::<u64>() + below * 3
}

fn work(seed: u32) -> String {
    let k = seed.wrapping_mul(0x9E37_79B9);
    let (a, b, c, d) = ((k >> 3) as u8, (k >> 9) as i8, (k >> 5) as u16, (k >> 13) as i16);
    let (x, y) = (k as u64 | 1 << 40, !(k as u64) << 3);
    unsafe {
        let small = c_small(a.wrapping_add(200), b.wrapping_mul(3), c.wrapping_sub(77), d.wrapping_shl(2), k & 8 != 0);
        let back = (c_u8(a) as u64, c_i8(b) as i64, c_i16(d) as i64);
        let keeps = c_keeps(x, y, x ^ y, x.wrapping_add(y), x.wrapping_mul(y), y >> 5);
        let floats = c_floats(k as f64 / 7.0, seed as f32 * 0.25);
        let varargs = c_varargs(5, 1.5, 2, seed as f64, a as c_int, -0.25, b as c_int, 8.0, 9, 1e3, seed as c_int);
        let text = c_text(c"from the program".as_ptr());
        format!("{small} {back:?} {keeps:x} {floats} {varargs} {text} {} {}", c_nested(seed % 9), c_aligned())
    }
}

extern "C" fn at_exit() {
    println!("Rust: at exit");
}

fn main() {
    println!("atexit {}, C {}, C++ {}", unsafe { atexit(at_exit) }, unsafe { c_started() }, unsafe { cc_objects() });
    let before = unsafe { [c_total(2), c_total(5)] };
    println!("total {before:?} {RS_TOTAL:?}");
    for seed in 0..6 {
        println!("{}", work(seed));
    }
    let threads: Vec<_> = (0..4u32)
        .map(|t| {
            std::thread::spawn(move || {
                let all: Vec<String> = (0..200).map(|s| work(t * 1000 + s)).collect();
                let hash = all.concat().bytes().fold(7u64, |h, b| h.wrapping_mul(0x100_0000_01B3) ^ b as u64);
                (hash, CALLS.get())
            })
        })
        .collect();
    for t in threads {
        println!("{:x?}", t.join().unwrap());
    }
    println!("calls here: {}", CALLS.get());
}
