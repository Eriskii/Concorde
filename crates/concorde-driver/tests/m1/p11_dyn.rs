#![no_std]
#![no_main]

#[no_mangle]
pub extern "C" fn rust_eh_personality() {}

extern "C" {
    fn write(fd: i32, buf: *const u8, n: usize) -> isize;
}

#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    loop {}
}

fn out(s: &[u8]) {
    unsafe {
        write(1, s.as_ptr(), s.len());
    }
}

fn out_u64(mut n: u64) {
    let mut buf = [0u8; 24];
    let mut i = 24usize;
    if n == 0 {
        i -= 1;
        buf[i] = b'0';
    }
    while n > 0 {
        i -= 1;
        buf[i] = b'0' + (n % 10) as u8;
        n /= 10;
    }
    unsafe {
        write(1, &buf[i] as *const u8, 24 - i);
    }
}

fn out_i64(n: i64) {
    if n < 0 {
        out(b"-");
        out_u64((-(n + 1)) as u64 + 1);
    } else {
        out_u64(n as u64);
    }
}

fn nl() {
    out(b"\n");
}

fn line(label: &[u8], v: i64) {
    out(label);
    out(b" = ");
    out_i64(v);
    nl();
}

trait Shape {
    fn area(&self) -> u32;
    fn name(&self) -> &'static [u8];
    fn scaled(&self, k: u32) -> u32 {
        self.area() * k
    }
}

struct Square(u32);
struct Rect(u32, u32);
struct Dot;

impl Shape for Square {
    fn area(&self) -> u32 {
        self.0 * self.0
    }
    fn name(&self) -> &'static [u8] {
        b"square"
    }
}

impl Shape for Rect {
    fn area(&self) -> u32 {
        self.0 * self.1
    }
    fn name(&self) -> &'static [u8] {
        b"rect"
    }
    fn scaled(&self, k: u32) -> u32 {
        self.area() * k + 1
    }
}

impl Shape for Dot {
    fn area(&self) -> u32 {
        0
    }
    fn name(&self) -> &'static [u8] {
        b"dot"
    }
}

fn report(s: &dyn Shape) {
    out(s.name());
    out(b": ");
    out_u64(s.area() as u64);
    out(b" / ");
    out_u64(s.scaled(3) as u64);
    nl();
}

fn total(shapes: &[&dyn Shape]) -> u32 {
    let mut t = 0;
    let mut i = 0;
    while i < shapes.len() {
        t += shapes[i].area();
        i += 1;
    }
    t
}

#[no_mangle]
pub extern "C" fn main(_argc: i32, _argv: *const *const u8) -> i32 {
    let sq = Square(5);
    let re = Rect(3, 4);
    let dot = Dot;
    report(&sq);
    report(&re);
    report(&dot);
    let all: [&dyn Shape; 3] = [&sq, &re, &dot];
    line(b"total", total(&all) as i64);
    let mut m = 0;
    for s in all.iter() {
        m += s.scaled(2);
    }
    line(b"scaled", m as i64);
    // A `&dyn Fn` and a `&mut dyn FnMut` passed where an `FnOnce` is expected (std's `catch_unwind` calls `main` so).
    let c = 40;
    let f: &dyn Fn() -> u32 = &|| c + 2;
    line(b"dyn Fn as FnOnce", once(f) as i64);
    let mut n = 0;
    let g: &mut dyn FnMut() -> u32 = &mut || {
        n += 7;
        n
    };
    line(b"dyn FnMut as FnOnce", once(&mut *g) as i64 + once(g) as i64);
    0
}

fn once<F: FnOnce() -> u32>(f: F) -> u32 {
    f()
}
