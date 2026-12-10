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

fn parse(s: &[u8]) -> Result<u32, &'static str> {
    if s.is_empty() {
        return Err("empty");
    }
    let mut n = 0u32;
    for &c in s {
        if !(b'0'..=b'9').contains(&c) {
            return Err("digit");
        }
        n = n.checked_mul(10).ok_or("overflow")?.checked_add((c - b'0') as u32).ok_or("overflow")?;
    }
    Ok(n)
}

#[no_mangle]
pub extern "C" fn main(_argc: i32, _argv: *const *const u8) -> i32 {
    let a = Some(3);
    outln!("{:?} {:?} {:?}", a.map(|x| x * 2), a.and_then(|x| if x > 5 { Some(x) } else { None }), a.filter(|&x| x == 3));
    outln!("{} {} {:?}", a.unwrap_or(0), None.unwrap_or(9), a.zip(Some('q')));
    outln!("{:?} {:?}", a.ok_or("none"), None::<i32>.ok_or("none"));
    outln!("{:?} {:?} {:?}", parse(b"123"), parse(b""), parse(b"1x"));
    outln!("{:?}", parse(b"99999999999"));
    let r: Result<i32, i32> = Err(4);
    outln!("{:?} {:?} {}", r.map_err(|e| e + 1), r.or_else(|e| if e > 3 { Ok(e) } else { Err(e) }), r.unwrap_or_default());
    outln!("{} {}", a.is_some_and(|x| x > 2), r.is_err());
    let v: Option<Option<u8>> = Some(Some(1));
    outln!("{:?} {:?}", v.flatten(), a.xor(None));
    0
}
