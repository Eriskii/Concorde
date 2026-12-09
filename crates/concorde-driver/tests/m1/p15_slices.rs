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

fn sum(v: &[i32]) -> i32 {
    let mut s = 0;
    let mut i = 0;
    while i < v.len() {
        s += v[i];
        i += 1;
    }
    s
}

fn minmax(v: &[i32]) -> (i32, i32) {
    let mut lo = v[0];
    let mut hi = v[0];
    for &x in v.iter() {
        if x < lo {
            lo = x;
        }
        if x > hi {
            hi = x;
        }
    }
    (lo, hi)
}

fn reverse(v: &mut [i32]) {
    let n = v.len();
    let mut i = 0;
    while i < n / 2 {
        let t = v[i];
        v[i] = v[n - 1 - i];
        v[n - 1 - i] = t;
        i += 1;
    }
}

fn fill(v: &mut [u8], b: u8) {
    for x in v.iter_mut() {
        *x = b;
    }
}

fn count_byte(v: &[u8], b: u8) -> usize {
    let mut n = 0;
    for &x in v {
        if x == b {
            n += 1;
        }
    }
    n
}

#[no_mangle]
pub extern "C" fn main(_argc: i32, _argv: *const *const u8) -> i32 {
    let mut a = [9, -4, 7, 1, 12, -8, 3];
    line(b"sum", sum(&a) as i64);
    let (lo, hi) = minmax(&a);
    line(b"min", lo as i64);
    line(b"max", hi as i64);
    reverse(&mut a);
    line(b"first after rev", a[0] as i64);
    line(b"last after rev", a[6] as i64);
    let mut buf = [0u8; 10];
    fill(&mut buf, b'z');
    line(b"z count", count_byte(&buf, b'z') as i64);
    out(&buf);
    nl();
    let s: &[i32] = &a[..];
    line(b"len", s.len() as i64);
    let words: [&[u8]; 3] = [b"alpha", b"be", b"gamma"];
    let mut total = 0;
    for w in words.iter() {
        total += w.len();
    }
    line(b"total len", total as i64);
    0
}
