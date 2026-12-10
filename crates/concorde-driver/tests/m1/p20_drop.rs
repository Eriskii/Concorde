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

struct Noisy(u8);

impl Drop for Noisy {
    fn drop(&mut self) {
        out(b"drop ");
        out_u64(self.0 as u64);
        nl();
    }
}

struct Pair {
    a: Noisy,
    b: Noisy,
}

fn make(n: u8) -> Noisy {
    out(b"make ");
    out_u64(n as u64);
    nl();
    Noisy(n)
}

fn take(n: Noisy) {
    out(b"take ");
    out_u64(n.0 as u64);
    nl();
}

fn early(flag: bool) -> u8 {
    let _a = make(30);
    if flag {
        let _b = make(31);
        return 1;
    }
    let _c = make(32);
    0
}

#[no_mangle]
pub extern "C" fn main(_argc: i32, _argv: *const *const u8) -> i32 {
    let _x = make(1);
    {
        let _y = make(2);
        let _z = make(3);
        out(b"inner end\n");
    }
    let m = make(4);
    take(m);
    let _p = Pair { a: make(5), b: make(6) };
    // Shorthand field inits move their locals: each value is dropped once, by the pair.
    let (a, b) = (make(11), make(12));
    let q = Pair { a, b };
    take_pair(q);
    let mut r = make(7);
    r = make(8);
    out(b"after assign\n");
    let _ = make(9);
    out(b"after underscore\n");
    core::mem::drop(make(10));
    line(b"early", early(true) as i64);
    line(b"early2", early(false) as i64);
    let mut i = 0;
    while i < 2 {
        let _l = make(40 + i);
        i += 1;
    }
    out(b"end of main\n");
    r.0 as i32
}

fn take_pair(_p: Pair) {
    out(b"took pair\n");
}
