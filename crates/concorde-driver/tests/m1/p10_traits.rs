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

trait Animal {
    fn name(&self) -> &'static [u8];
    fn legs(&self) -> u32;
    fn describe(&self) {
        out(self.name());
        out(b" has ");
        out_u64(self.legs() as u64);
        out(b" legs\n");
    }
}

struct Dog;
struct Bird {
    flying: bool,
}
struct Snake;

impl Animal for Dog {
    fn name(&self) -> &'static [u8] {
        b"dog"
    }
    fn legs(&self) -> u32 {
        4
    }
}

impl Animal for Bird {
    fn name(&self) -> &'static [u8] {
        if self.flying { b"flying bird" } else { b"bird" }
    }
    fn legs(&self) -> u32 {
        2
    }
    fn describe(&self) {
        out(b"a ");
        out(self.name());
        nl();
    }
}

impl Animal for Snake {
    fn name(&self) -> &'static [u8] {
        b"snake"
    }
    fn legs(&self) -> u32 {
        0
    }
}

fn show<T: Animal>(a: &T) {
    a.describe();
}

fn total_legs<A: Animal, B: Animal>(a: &A, b: &B) -> u32 {
    a.legs() + b.legs()
}

trait Double {
    fn double(&self) -> Self;
}

impl Double for i32 {
    fn double(&self) -> i32 {
        *self * 2
    }
}

impl Double for u8 {
    fn double(&self) -> u8 {
        *self * 2
    }
}

#[no_mangle]
pub extern "C" fn main(_argc: i32, _argv: *const *const u8) -> i32 {
    show(&Dog);
    show(&Bird { flying: true });
    show(&Snake);
    line(b"legs", total_legs(&Dog, &Bird { flying: false }) as i64);
    line(b"double", 21i32.double() as i64);
    line(b"double u8", 100u8.double() as i64);
    0
}
