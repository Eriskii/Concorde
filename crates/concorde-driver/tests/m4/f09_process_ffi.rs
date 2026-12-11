// C-variadic calls pass the variadic part on the stack (`printf`, `fcntl`); a struct literal's shorthand field may
// name a fn item or const (`Ops { double, base }`); a tuple's elements coerce to an expected tuple's
// (`(n, p.cast())` as `(isize, *const *const i8)`); `Command::output` reads both pipes through `poll`.
use std::process::Command;

unsafe extern "C" {
    fn printf(fmt: *const u8, ...) -> i32;
    fn fflush(f: *mut u8) -> i32;
}

struct Ops {
    double: fn(u32) -> u32,
    base: u32,
}
fn double(x: u32) -> u32 {
    x * 2
}
#[allow(non_upper_case_globals)]
const base: u32 = 10;
const OPS: &Ops = &Ops { double, base };

fn parts(n: i32, p: *mut *mut i8) -> (isize, *const *const i8) {
    (n as isize, p.cast())
}

fn main() {
    unsafe {
        printf(b"%d %s %ld %.2f\n\0".as_ptr(), 5i32, b"str\0".as_ptr(), -77i64, 1.5f64);
        fflush(std::ptr::null_mut());
    }
    let o = Ops { double, base };
    println!("{} {} {}", (o.double)(4), o.base, (OPS.double)(OPS.base));
    let mut x: *mut i8 = std::ptr::null_mut();
    let (n, q) = parts(3, &mut x);
    println!("{} {}", n, q == (&mut x as *mut *mut i8).cast_const().cast());
    let e = std::io::Error::from_raw_os_error(2);
    println!("{:?}", e.kind());
    let out = Command::new("/bin/echo").arg("hi").output().unwrap();
    println!("{} {:?} {:?}", out.status.success(), String::from_utf8_lossy(&out.stdout), out.stderr);
    let st = Command::new("/bin/sh").args(["-c", "echo err >&2; exit 3"]).output().unwrap();
    println!("{:?} {:?}", st.status.code(), String::from_utf8_lossy(&st.stderr));
}
