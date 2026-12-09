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

fn bubble(v: &mut [i32]) {
    let n = v.len();
    let mut i = 0;
    while i < n {
        let mut j = 0;
        while j + 1 < n - i {
            if v[j] > v[j + 1] {
                let t = v[j];
                v[j] = v[j + 1];
                v[j + 1] = t;
            }
            j += 1;
        }
        i += 1;
    }
}

fn insertion<T: Copy + PartialOrd>(v: &mut [T]) {
    let mut i = 1;
    while i < v.len() {
        let key = v[i];
        let mut j = i;
        while j > 0 && v[j - 1] > key {
            v[j] = v[j - 1];
            j -= 1;
        }
        v[j] = key;
        i += 1;
    }
}

fn is_sorted(v: &[i32]) -> bool {
    let mut i = 1;
    while i < v.len() {
        if v[i - 1] > v[i] {
            return false;
        }
        i += 1;
    }
    true
}

fn show(v: &[i32]) {
    for x in v {
        out_i64(*x as i64);
        out(b" ");
    }
    nl();
}

#[no_mangle]
pub extern "C" fn main(_argc: i32, _argv: *const *const u8) -> i32 {
    let mut a = [34, -7, 12, 0, 99, 5, -20, 8, 8, 1];
    show(&a);
    line(b"sorted before", is_sorted(&a) as i64);
    bubble(&mut a);
    show(&a);
    line(b"sorted after", is_sorted(&a) as i64);
    let mut b = [9u8, 3, 7, 1, 8];
    insertion(&mut b);
    let mut i = 0;
    while i < b.len() {
        out_u64(b[i] as u64);
        i += 1;
    }
    nl();
    let mut c = [2.5f64, -1.0, 3.25, 0.0];
    insertion(&mut c);
    line(b"min float x4", (c[0] * 4.0) as i64);
    0
}
