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

fn parse(b: u8) -> Result<u8, u8> { if b >= b'0' && b <= b'9' { Ok(b - b'0') } else { Err(b) } }
fn sum2(a: u8, b: u8) -> Result<u8, u8> { let x = parse(a)?; let y = parse(b)?; Ok(x + y) }
#[no_mangle]
pub extern "C" fn main(_a: i32, _b: *const *const u8) -> i32 {
    match sum2(b'3', b'4') { Ok(v) => line(b"ok", v as i64), Err(e) => line(b"err", e as i64) }
    match sum2(b'3', b'x') { Ok(v) => line(b"ok", v as i64), Err(e) => line(b"err", e as i64) }
    0
}