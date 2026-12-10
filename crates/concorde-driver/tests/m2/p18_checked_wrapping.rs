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
    let x: u8 = 250;
    outln!("{:?} {:?} {} {}", x.checked_add(5), x.checked_add(6), x.wrapping_add(10), x.saturating_add(10));
    let (v, o) = x.overflowing_mul(2);
    outln!("{} {} {:?} {}", v, o, 7i32.checked_div(0), (-7i32).rem_euclid(3));
    outln!("{} {} {}", 1u64.leading_zeros(), 12u32.trailing_zeros(), 255u16.count_ones());
    outln!("{} {} {}", 10i32.pow(3), 2u64.pow(40), (-8i64).abs());
    outln!("{:?} {:?}", u32::try_from(-1i64).is_err(), u8::try_from(200u32));
    0
}
