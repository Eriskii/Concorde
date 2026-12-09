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

#[no_mangle]
pub extern "C" fn main(_argc: i32, _argv: *const *const u8) -> i32 {
    let a: i32 = 1000;
    let b: i32 = 37;
    line(b"add", (a + b) as i64);
    line(b"sub", (a - b) as i64);
    line(b"mul", (a * b) as i64);
    line(b"div", (a / b) as i64);
    line(b"rem", (a % b) as i64);
    line(b"neg_div", (-a / b) as i64);
    line(b"neg_rem", (-a % b) as i64);
    let x: u32 = 0xDEAD_BEEF;
    line(b"shl", (x << 4) as i64);
    line(b"shr", (x >> 12) as i64);
    line(b"and", (x & 0xFFFF) as i64);
    line(b"or", (x | 0xF) as i64);
    line(b"xor", (x ^ 0xFFFF_FFFF) as i64);
    let s: i32 = -123456;
    line(b"sar", (s >> 3) as i64);
    line(b"not", (!s) as i64);
    let big: u64 = 0xFFFF_FFFF_FFFF;
    line(b"u64mul", (big * 1000) as i64);
    let c: u8 = 200;
    line(b"u8cast", (c as i8) as i64);
    line(b"i8widen", ((c as i8) as i32) as i64);
    line(b"trunc", (0x1234_5678u32 as u16) as i64);
    let t: i64 = -9_000_000_000;
    line(b"i64", t / 7);
    line(b"i64rem", t % 7);
    ((a + b) % 256) as i32
}
