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

fn out_hex(mut n: u64) {
    let digits = b"0123456789abcdef";
    let mut buf = [0u8; 16];
    let mut i = 16usize;
    if n == 0 {
        i -= 1;
        buf[i] = b'0';
    }
    while n > 0 {
        i -= 1;
        buf[i] = digits[(n & 15) as usize];
        n >>= 4;
    }
    out(b"0x");
    unsafe {
        write(1, &buf[i] as *const u8, 16 - i);
    }
}

fn out_bin(n: u8) {
    let mut i = 8;
    while i > 0 {
        i -= 1;
        if (n >> i) & 1 == 1 {
            out(b"1");
        } else {
            out(b"0");
        }
    }
}

fn digits(mut n: u64) -> u32 {
    let mut d = 1;
    while n >= 10 {
        n /= 10;
        d += 1;
    }
    d
}

#[no_mangle]
pub extern "C" fn main(_argc: i32, _argv: *const *const u8) -> i32 {
    out_u64(0);
    nl();
    out_u64(18446744073709551615);
    nl();
    out_i64(-9223372036854775807);
    nl();
    out_i64(i64::MAX);
    nl();
    out_hex(0xDEADBEEF);
    nl();
    out_hex(0);
    nl();
    out_bin(0b1011_0010);
    nl();
    line(b"digits", digits(1234567890) as i64);
    let mut v = 1u64;
    let mut k = 0;
    while k < 12 {
        out_u64(v);
        out(b",");
        v *= 7;
        k += 1;
    }
    nl();
    0
}
