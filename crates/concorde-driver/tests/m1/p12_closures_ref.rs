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

fn apply<F: Fn(i32) -> i32>(f: F, x: i32) -> i32 {
    f(x)
}

fn apply_twice<F: Fn(i32) -> i32>(f: &F, x: i32) -> i32 {
    f(f(x))
}

fn repeat<F: FnMut()>(n: u32, mut f: F) {
    let mut i = 0;
    while i < n {
        f();
        i += 1;
    }
}

fn call_dyn(f: &dyn Fn(i32) -> i32, x: i32) -> i32 {
    f(x)
}

#[no_mangle]
pub extern "C" fn main(_argc: i32, _argv: *const *const u8) -> i32 {
    let k = 10;
    let add_k = |x| x + k;
    line(b"add_k", apply(add_k, 5) as i64);
    line(b"twice", apply_twice(&add_k, 5) as i64);
    let square = |x: i32| x * x;
    line(b"square", apply(square, 12) as i64);
    let mut counter = 0;
    repeat(5, || counter += 3);
    line(b"counter", counter as i64);
    let mut log = [0u32; 4];
    let mut n = 0;
    repeat(4, || {
        log[n] = (n * n) as u32;
        n += 1;
    });
    line(b"log3", log[3] as i64);
    line(b"dyn", call_dyn(&add_k, 1) as i64);
    line(b"dyn2", call_dyn(&|x| x * 3, 7) as i64);
    let base = 100;
    let f = |a: i32, b: i32| a * b + base;
    line(b"two args", f(6, 7) as i64);
    0
}
