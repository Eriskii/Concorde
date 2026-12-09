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

trait Number: Copy {
    fn zero() -> Self;
    fn plus(self, o: Self) -> Self;
    fn less(self, o: Self) -> bool;
}

impl Number for i32 {
    fn zero() -> i32 {
        0
    }
    fn plus(self, o: i32) -> i32 {
        self + o
    }
    fn less(self, o: i32) -> bool {
        self < o
    }
}

impl Number for u64 {
    fn zero() -> u64 {
        0
    }
    fn plus(self, o: u64) -> u64 {
        self + o
    }
    fn less(self, o: u64) -> bool {
        self < o
    }
}

fn sum<T: Number>(v: &[T]) -> T {
    let mut acc = T::zero();
    let mut i = 0;
    while i < v.len() {
        acc = acc.plus(v[i]);
        i += 1;
    }
    acc
}

fn largest<T: Number>(v: &[T]) -> T {
    let mut best = v[0];
    let mut i = 1;
    while i < v.len() {
        if best.less(v[i]) {
            best = v[i];
        }
        i += 1;
    }
    best
}

struct Pair<A, B> {
    a: A,
    b: B,
}

impl<A: Copy, B: Copy> Pair<A, B> {
    fn swap(&self) -> Pair<B, A> {
        Pair { a: self.b, b: self.a }
    }
}

fn pick<T>(c: bool, x: T, y: T) -> T {
    if c { x } else { y }
}

#[no_mangle]
pub extern "C" fn main(_argc: i32, _argv: *const *const u8) -> i32 {
    let a = [5i32, -3, 12, 7];
    let b = [100u64, 2000, 30];
    line(b"sum i32", sum(&a) as i64);
    line(b"sum u64", sum(&b) as i64);
    line(b"max i32", largest(&a) as i64);
    line(b"max u64", largest(&b) as i64);
    let p = Pair { a: 7u8, b: 900u32 };
    let q = p.swap();
    line(b"swap a", q.a as i64);
    line(b"swap b", q.b as i64);
    line(b"pick", pick(false, 1, 2));
    line(b"pick2", pick(true, 10u8, 20) as i64);
    0
}
