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

#[derive(Debug, Clone, Copy, PartialEq)]
enum Shape {
    Dot,
    Circle(u32),
    Rect { w: u32, h: u32 },
}

#[derive(Debug)]
struct Pair(i32, &'static str);

#[no_mangle]
pub extern "C" fn main(_argc: i32, _argv: *const *const u8) -> i32 {
    outln!("{:?} {:?} {:?}", Shape::Dot, Shape::Circle(3), Shape::Rect { w: 2, h: 5 });
    outln!("{:?}", Pair(-1, "a\"b\n"));
    outln!("{:?} {:?} {:?}", 'x', '\'', "tab\t");
    let a = [1, 2, 3];
    outln!("{:?} {:?}", a, &a[1..]);
    let o: Option<u8> = Some(4);
    let r: Result<u8, &str> = Err("no");
    outln!("{:?} {:?} {:?}", o, None::<u8>, r);
    outln!("{:#?}", Shape::Rect { w: 1, h: 2 });
    outln!("{:?}", (1, "two", 3.0f64 > 2.0));
    0
}
