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

fn sqrt(x: f64) -> f64 {
    let mut g = x / 2.0;
    let mut i = 0;
    while i < 30 {
        g = (g + x / g) / 2.0;
        i += 1;
    }
    g
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn mean(v: &[f64]) -> f64 {
    let mut s = 0.0;
    for &x in v {
        s += x;
    }
    s / v.len() as f64
}

#[no_mangle]
pub extern "C" fn main(_argc: i32, _argv: *const *const u8) -> i32 {
    line(b"sqrt2 x1e6", (sqrt(2.0) * 1_000_000.0) as i64);
    line(b"sqrt144", sqrt(144.0) as i64);
    line(b"lerp", (lerp(10.0, 20.0, 0.25) * 100.0) as i64);
    line(b"mean x100", (mean(&[1.5, 2.5, 4.0, 8.0]) * 100.0) as i64);
    let x = 7.9f64;
    line(b"trunc", x as i64);
    line(b"neg trunc", (-x) as i64);
    line(b"to u8 sat", 300.7f32 as u8 as i64);
    line(b"neg to u8", -5.0f64 as u8 as i64);
    line(b"nan", (0.0f64 / 0.0) as i64);
    line(b"int to f", (12345678i32 as f32) as i64);
    line(b"cmp", (1.5 < 2.5) as i64 + (3.0 >= 3.0) as i64 * 10 + (2.0 != 2.0) as i64 * 100);
    let big = 1e10f64;
    line(b"big", big as i64);
    line(b"f32 prec", (16777217i32 as f32) as i32 as i64);
    line(b"neg zero", (-0.0f64 == 0.0) as i64);
    0
}
