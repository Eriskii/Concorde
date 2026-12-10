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

fn classify(n: i32) -> &'static [u8] {
    match n {
        -1000000..=-1 => b"negative",
        0 => b"zero",
        1..=9 => b"small",
        10 | 20 | 30 => b"round",
        x if x % 2 == 0 => b"even",
        _ => b"odd",
    }
}

fn describe(p: (i32, i32)) -> u32 {
    match p {
        (0, 0) => 0,
        (x, 0) | (0, x) => x as u32,
        (x, y) if x == y => 100,
        (x, y) => (x * y) as u32,
    }
}

fn bucket(c: u8) -> u8 {
    match c {
        b'a'..=b'z' => 1,
        b'A'..=b'Z' => 2,
        b'0'..=b'9' => 3,
        b' ' | b'\t' | b'\n' => 4,
        _ => 0,
    }
}

fn bind(n: u32) -> u32 {
    match n {
        small @ 0..=5 => small * 2,
        big @ 6..=100 => big + 1000,
        other => other,
    }
}

fn arr(a: [u8; 3]) -> u32 {
    match a {
        [0, _, _] => 1,
        [_, 0, _] => 2,
        [a, b, c] => (a + b + c) as u32,
    }
}

fn bools(a: bool, b: bool) -> u8 {
    match (a, b) {
        (true, true) => 3,
        (true, false) => 2,
        (false, true) => 1,
        (false, false) => 0,
    }
}

#[no_mangle]
pub extern "C" fn main(_argc: i32, _argv: *const *const u8) -> i32 {
    let tests = [-5, 0, 7, 20, 44, 51];
    for t in tests.iter() {
        out(classify(*t));
        out(b" ");
    }
    nl();
    line(b"origin", describe((0, 0)) as i64);
    line(b"axis", describe((7, 0)) as i64);
    line(b"axis2", describe((0, 9)) as i64);
    line(b"diag", describe((4, 4)) as i64);
    line(b"mul", describe((3, 5)) as i64);
    let b = |c: u8| bucket(c) as i64;
    line(b"buckets", b(b'q') + b(b'Q') * 10 + b(b'5') * 100 + b(b' ') * 20 + b(b'#'));
    line(b"bind", (bind(3) + bind(50) + bind(500)) as i64);
    line(b"arr", (arr([0, 1, 2]) + arr([1, 0, 2]) * 10 + arr([1, 2, 3]) * 100) as i64);
    line(b"bools", (bools(true, false) * 10 + bools(false, true)) as i64);
    0
}
