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

fn hash(data: &[u8]) -> u32 {
    let mut h: u32 = 2166136261;
    for &b in data {
        h ^= b as u32;
        h = h.wrapping_mul(16777619);
    }
    h
}

fn checked(a: u8, b: u8) -> Option<u8> {
    a.checked_add(b)
}

#[no_mangle]
pub extern "C" fn main(_argc: i32, _argv: *const *const u8) -> i32 {
    line(b"fnv", hash(b"hello world") as i64);
    line(b"fnv empty", hash(b"") as i64);
    let a: u8 = 250;
    line(b"wrapping_add", a.wrapping_add(10) as i64);
    line(b"wrapping_sub", 3u8.wrapping_sub(5) as i64);
    line(b"wrapping_mul", 200u8.wrapping_mul(3) as i64);
    match checked(100, 100) {
        Some(v) => line(b"checked ok", v as i64),
        None => out(b"overflow\n"),
    }
    match checked(200, 100) {
        Some(v) => line(b"checked ok", v as i64),
        None => out(b"overflow\n"),
    }
    line(b"i32 min wrap", i32::MIN.wrapping_sub(1) as i64);
    line(b"saturating", 250u8.saturating_add(10) as i64);
    line(b"rotate", 0x8000_0001u32.rotate_left(4) as i64);
    line(b"pow", 3u64.pow(20) as i64);
    line(b"abs", (-17i32).abs() as i64);
    line(b"leading", 1u32.leading_zeros() as i64);
    line(b"count", 0xF0F0u32.count_ones() as i64);
    0
}
