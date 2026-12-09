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
pub extern "C" fn main(_a: i32, _b: *const *const u8) -> i32 {
    let v = [3u32, 1, 4, 1, 5, 9, 2, 6];
    let mut s = 0;
    for x in v.iter() { s += *x; }
    line(b"sum", s as i64);
    let t: u32 = v.iter().map(|x| x * 2).sum();
    line(b"map sum", t as i64);
    let mut c = 0;
    for (i, x) in v.iter().enumerate() { if *x > 3 { c += i; } }
    line(b"enum", c as i64);
    let m = v.iter().max().unwrap();
    line(b"max", *m as i64);
    0
}