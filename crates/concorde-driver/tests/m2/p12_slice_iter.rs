#![no_std]
#![no_main]

use core::fmt::Write;

#[no_mangle]
pub extern "C" fn rust_eh_personality() {}

extern "C" {
    fn write(fd: i32, buf: *const u8, n: usize) -> isize;
    fn _exit(code: i32) -> !;
}

/// Formatted output goes into a fixed buffer that is flushed with `write`.
struct Buf {
    b: [u8; 512],
    n: usize,
}

impl Buf {
    fn new() -> Buf {
        Buf { b: [0; 512], n: 0 }
    }
    fn flush(&mut self) {
        unsafe {
            write(1, self.b.as_ptr(), self.n);
        }
        self.n = 0;
    }
}

impl Write for Buf {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        for &c in s.as_bytes() {
            if self.n == self.b.len() {
                self.flush();
            }
            self.b[self.n] = c;
            self.n += 1;
        }
        Ok(())
    }
}

macro_rules! outln {
    ($($t:tt)*) => {{
        let mut b = Buf::new();
        let _ = writeln!(b, $($t)*);
        b.flush();
    }};
}

#[panic_handler]
fn on_panic(info: &core::panic::PanicInfo) -> ! {
    let mut b = Buf::new();
    let _ = writeln!(b, "{}", info);
    b.flush();
    unsafe { _exit(101) }
}

#[no_mangle]
pub extern "C" fn main(_argc: i32, _argv: *const *const u8) -> i32 {
    let v = [5u32, 3, 8, 1, 9, 2, 7];
    let s: u32 = v.iter().sum();
    let evens = v.iter().filter(|&&x| x % 2 == 0).count();
    let mx = v.iter().copied().max().unwrap();
    let mn = v.iter().min_by_key(|&&x| (x as i32 - 6).abs()).unwrap();
    outln!("{} {} {} {}", s, evens, mx, mn);
    let pos = v.iter().position(|&x| x == 9);
    let any = v.iter().any(|&x| x > 8);
    let all = v.iter().all(|&x| x > 0);
    outln!("{:?} {} {}", pos, any, all);
    let prod = v.iter().take(3).fold(1u64, |acc, &x| acc * x as u64);
    let rev: u32 = v.iter().rev().skip(2).step_by(2).sum();
    outln!("{} {}", prod, rev);
    for (i, w) in v.windows(3).enumerate().filter(|(i, _)| i % 2 == 0) {
        outln!("w{} {:?}", i, w);
    }
    for c in v.chunks(3) {
        outln!("c {:?} {}", c, c.len());
    }
    let z: u32 = v.iter().zip(v.iter().skip(1)).map(|(a, b)| a * b).sum();
    outln!("{}", z);
    let mut sorted = v;
    sorted.sort_unstable();
    outln!("{:?} {:?}", sorted, sorted.binary_search(&7));
    let last = v.iter().last();
    let nth = v.iter().nth(4);
    outln!("{:?} {:?} {:?}", last, nth, v.first());
    // `iter::zip` items behind a pattern (their types come from a projection inside a projection), and `rest @ ..`.
    let mut acc = [1u32, 2, 3];
    for (a, b) in core::iter::zip(&mut acc, &v) {
        let (s, _) = (*a).overflowing_add(*b);
        *a = s;
    }
    outln!("{:?}", acc);
    if let [first, rest @ ..] = &v[..] {
        outln!("{} {:?} {}", first, rest, rest.len());
    }
    if let [.., pen, _] = v {
        outln!("{}", pen);
    }
    0
}
