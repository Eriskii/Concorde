#![no_std]
#![no_main]

#[no_mangle]
pub extern "C" fn rust_eh_personality() {}

extern "C" {
    fn write(fd: i32, buf: *const u8, n: usize) -> isize;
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

extern "C" {
    fn _exit(code: i32) -> !;
}

#[panic_handler]
fn on_panic(_info: &core::panic::PanicInfo) -> ! {
    out(b"panicked\n");
    unsafe { _exit(101) }
}

fn get(v: &[u32], i: usize) -> u32 {
    v[i]
}

#[no_mangle]
pub extern "C" fn main(_argc: i32, _argv: *const *const u8) -> i32 {
    let v = [1u32, 2, 3];
    let mut i = 0;
    let mut s = 0;
    while i < 3 {
        s += get(&v, i);
        i += 1;
    }
    line(b"sum", s as i64);
    line(b"oob", get(&v, 7) as i64);
    out(b"unreachable\n");
    0
}
