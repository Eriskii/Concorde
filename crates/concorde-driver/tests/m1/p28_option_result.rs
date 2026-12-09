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

fn half(x: u32) -> Option<u32> { if x % 2 == 0 { Some(x / 2) } else { None } }
#[no_mangle]
pub extern "C" fn main(_a: i32, _b: *const *const u8) -> i32 {
    let a = Some(10u32);
    line(b"map", a.map(|x| x * 3).unwrap_or(0) as i64);
    line(b"and_then", half(8).and_then(half).unwrap_or(99) as i64);
    line(b"none", half(7).unwrap_or(99) as i64);
    line(b"is_some", a.is_some() as i64);
    let r: Result<u32, u32> = Ok(5);
    line(b"result", r.map(|x| x + 1).unwrap_or(0) as i64);
    line(b"ok", r.ok().unwrap() as i64);
    0
}