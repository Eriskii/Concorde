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

fn make_adder(n: i32) -> impl Fn(i32) -> i32 {
    move |x| x + n
}

fn consume<F: FnOnce() -> u32>(f: F) -> u32 {
    f()
}

fn compose<A: Fn(i32) -> i32, B: Fn(i32) -> i32>(a: A, b: B, x: i32) -> i32 {
    b(a(x))
}

struct Acc {
    total: u32,
}

#[no_mangle]
pub extern "C" fn main(_argc: i32, _argv: *const *const u8) -> i32 {
    let add5 = make_adder(5);
    line(b"adder", add5(10) as i64);
    let data = [1u32, 2, 3, 4];
    let c = move || {
        let mut s = 0;
        let mut i = 0;
        while i < data.len() {
            s += data[i];
            i += 1;
        }
        s
    };
    line(b"once", consume(c) as i64);
    line(b"compose", compose(make_adder(1), |x| x * 10, 4) as i64);
    let mut acc = Acc { total: 0 };
    let mut bump = move |d: u32| {
        acc.total += d;
        acc.total
    };
    bump(5);
    bump(6);
    line(b"bump", bump(7) as i64);
    let x = 42;
    let by_move = move || x + 1;
    line(b"move copy", by_move() as i64);
    let adders = [make_adder(1), make_adder(1)];
    line(b"first", adders[0](1) as i64);
    0
}
