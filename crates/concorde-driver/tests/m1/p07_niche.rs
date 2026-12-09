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

enum Maybe<T> {
    Nothing,
    Just(T),
}

impl<T: Copy> Maybe<T> {
    fn or(self, d: T) -> T {
        match self {
            Maybe::Just(v) => v,
            Maybe::Nothing => d,
        }
    }
    fn is_just(&self) -> bool {
        match self {
            Maybe::Just(_) => true,
            Maybe::Nothing => false,
        }
    }
}

fn first_even<'a>(v: &'a [u32]) -> Maybe<&'a u32> {
    let mut i = 0;
    while i < v.len() {
        if v[i] % 2 == 0 {
            return Maybe::Just(&v[i]);
        }
        i += 1;
    }
    Maybe::Nothing
}

fn find(v: &[i32], x: i32) -> Option<usize> {
    let mut i = 0;
    while i < v.len() {
        if v[i] == x {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[no_mangle]
pub extern "C" fn main(_argc: i32, _argv: *const *const u8) -> i32 {
    let data = [3u32, 5, 8, 11];
    let r = first_even(&data);
    line(b"just", r.is_just() as i64);
    let zero = 0u32;
    line(b"value", *r.or(&zero) as i64);
    let none = first_even(&[1, 3, 5]);
    line(b"none", none.is_just() as i64);
    line(b"size Maybe<&u32>", core::mem::size_of::<Maybe<&u32>>() as i64);
    line(b"size Option<&u8>", core::mem::size_of::<Option<&u8>>() as i64);
    line(b"size Option<u32>", core::mem::size_of::<Option<u32>>() as i64);
    line(b"size Option<bool>", core::mem::size_of::<Option<bool>>() as i64);
    line(b"size Option<char>", core::mem::size_of::<Option<char>>() as i64);
    line(b"size Maybe<u8>", core::mem::size_of::<Maybe<u8>>() as i64);
    let hay = [4, 8, 15, 16, 23, 42];
    match find(&hay, 23) {
        Some(i) => line(b"found at", i as i64),
        None => out(b"missing\n"),
    }
    match find(&hay, 5) {
        Some(i) => line(b"found at", i as i64),
        None => out(b"missing\n"),
    }
    0
}
