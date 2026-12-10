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

#[derive(Clone, Copy)]
struct Point {
    x: i32,
    y: i32,
}

struct Rect {
    min: Point,
    max: Point,
}

struct Wrapper(u32, u8);

impl Point {
    fn new(x: i32, y: i32) -> Point {
        Point { x, y }
    }
    fn add(self, o: Point) -> Point {
        Point { x: self.x + o.x, y: self.y + o.y }
    }
    fn scale(&mut self, k: i32) {
        self.x *= k;
        self.y *= k;
    }
    fn dist2(&self, o: &Point) -> i32 {
        let dx = self.x - o.x;
        let dy = self.y - o.y;
        dx * dx + dy * dy
    }
}

impl Rect {
    fn area(&self) -> i32 {
        (self.max.x - self.min.x) * (self.max.y - self.min.y)
    }
}

#[no_mangle]
pub extern "C" fn main(_argc: i32, _argv: *const *const u8) -> i32 {
    let a = Point::new(3, 4);
    let mut b = Point { x: 10, y: -2 };
    let c = a.add(b);
    line(b"c.x", c.x as i64);
    line(b"c.y", c.y as i64);
    b.scale(3);
    line(b"b.x", b.x as i64);
    line(b"dist2", a.dist2(&b) as i64);
    let r = Rect { min: Point::new(1, 1), max: Point { x: 6, y: 9 } };
    line(b"area", r.area() as i64);
    let w = Wrapper(77, 5);
    line(b"w", (w.0 + w.1 as u32) as i64);
    let t = (1u8, 2u16, 3u32, 4u64);
    line(b"tuple", (t.0 as u64 + t.1 as u64 + t.2 as u64 + t.3) as i64);
    line(b"size Point", core::mem::size_of::<Point>() as i64);
    line(b"size Rect", core::mem::size_of::<Rect>() as i64);
    line(b"size tuple", core::mem::size_of::<(u8, u16, u32, u64)>() as i64);
    line(b"align Wrapper", core::mem::align_of::<Wrapper>() as i64);
    // Struct update syntax: a path base (partly moved, as in BTreeMap's root split) and an expression base.
    let r2 = Rect { min: Point::new(-1, -2), ..r };
    line(b"update path", (r2.min.x * 1000 + r2.max.x * 100 + r2.max.y) as i64);
    let r3 = Rect { max: Point::new(20, 30), ..Rect { min: Point::new(5, 7), max: Point::new(0, 0) } };
    line(b"update expr", r3.area() as i64);
    0
}
