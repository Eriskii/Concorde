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

type M = [[i32; 3]; 3];

fn mul(a: &M, b: &M) -> M {
    let mut r = [[0; 3]; 3];
    let mut i = 0;
    while i < 3 {
        let mut j = 0;
        while j < 3 {
            let mut k = 0;
            while k < 3 {
                r[i][j] += a[i][k] * b[k][j];
                k += 1;
            }
            j += 1;
        }
        i += 1;
    }
    r
}

fn transpose(a: &M) -> M {
    let mut r = [[0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[j][i] = a[i][j];
        }
    }
    r
}

fn trace(a: &M) -> i32 {
    a[0][0] + a[1][1] + a[2][2]
}

fn show(a: &M) {
    for row in a.iter() {
        for &v in row.iter() {
            out_i64(v as i64);
            out(b" ");
        }
        nl();
    }
}

#[no_mangle]
pub extern "C" fn main(_argc: i32, _argv: *const *const u8) -> i32 {
    let a: M = [[1, 2, 3], [4, 5, 6], [7, 8, 9]];
    let id: M = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    let p = mul(&a, &a);
    show(&p);
    let t = transpose(&a);
    show(&t);
    line(b"trace a2", trace(&p) as i64);
    line(b"id", (mul(&a, &id)[2][1]) as i64);
    line(b"size", core::mem::size_of::<M>() as i64);
    0
}
