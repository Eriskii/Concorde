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

fn swap_vals(a: &mut i32, b: &mut i32) {
    let t = *a;
    *a = *b;
    *b = t;
}

fn bump_all(v: &mut [u32]) {
    let mut i = 0;
    while i < v.len() {
        v[i] += 1;
        i += 1;
    }
}

fn longest<'a>(a: &'a [u8], b: &'a [u8]) -> &'a [u8] {
    if a.len() >= b.len() { a } else { b }
}

struct Node {
    val: u32,
    next: Option<usize>,
}

#[no_mangle]
pub extern "C" fn main(_argc: i32, _argv: *const *const u8) -> i32 {
    let mut x = 5;
    let mut y = 9;
    swap_vals(&mut x, &mut y);
    line(b"x", x as i64);
    line(b"y", y as i64);
    core::mem::swap(&mut x, &mut y);
    line(b"x again", x as i64);
    let mut arr = [1u32, 2, 3];
    bump_all(&mut arr);
    line(b"arr2", arr[2] as i64);
    let r = &arr;
    let rr = &r;
    line(b"deref chain", (**rr)[0] as i64);
    line(b"longest", longest(b"hello", b"hi").len() as i64);
    let mut v = 10u64;
    let p = &mut v as *mut u64;
    unsafe {
        *p += 5;
        *p *= 2;
    }
    line(b"raw", v as i64);
    let nodes = [Node { val: 1, next: Some(2) }, Node { val: 2, next: None }, Node { val: 3, next: Some(1) }];
    let mut cur = Some(0);
    let mut sum = 0;
    while let Some(i) = cur {
        sum += nodes[i].val;
        cur = nodes[i].next;
    }
    line(b"walk", sum as i64);
    let mut pair = (1, 2);
    {
        let (a, b) = &mut pair;
        *a += 10;
        *b += 20;
    }
    line(b"pair", (pair.0 * 100 + pair.1) as i64);
    0
}
