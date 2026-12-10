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
    outln!("[{:5}] [{:<5}] [{:^5}] [{:>5}]", 42, 42, 42, 42);
    outln!("[{:05}] [{:+}] [{:+05}] [{:x}] [{:X}] [{:#x}] [{:#010b}] [{:o}]", 42, 42, 42, 255, 255, 255, 5, 64);
    outln!("[{:*^9}] [{:-<4}] [{:#?}]", "mid", 7, 3u8);
    outln!("[{:>8}] [{:.3}] [{:>6.2}]", "right", "truncate", "abc");
    let w = 7;
    outln!("[{:w$}] [{:>1$}] [{:.*}]", 1, 2, 2, "xyz");
    outln!("{} {} {} {}", i128::MAX, u128::MAX, i16::MIN, usize::MAX);
    0
}
