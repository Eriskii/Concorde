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

const NONE: usize = usize::MAX;

struct Arena {
    vals: [i32; 16],
    next: [usize; 16],
    used: usize,
    free: usize,
}

impl Arena {
    fn new() -> Arena {
        Arena { vals: [0; 16], next: [NONE; 16], used: 0, free: NONE }
    }
    fn alloc(&mut self, v: i32, next: usize) -> usize {
        let i = if self.free != NONE {
            let i = self.free;
            self.free = self.next[i];
            i
        } else {
            let i = self.used;
            self.used += 1;
            i
        };
        self.vals[i] = v;
        self.next[i] = next;
        i
    }
    fn release(&mut self, i: usize) {
        self.next[i] = self.free;
        self.free = i;
    }
}

fn sum_list(a: &Arena, mut head: usize) -> i32 {
    let mut s = 0;
    while head != NONE {
        s += a.vals[head];
        head = a.next[head];
    }
    s
}

fn len_list(a: &Arena, mut head: usize) -> u32 {
    let mut n = 0;
    while head != NONE {
        n += 1;
        head = a.next[head];
    }
    n
}

#[no_mangle]
pub extern "C" fn main(_argc: i32, _argv: *const *const u8) -> i32 {
    let mut a = Arena::new();
    let mut head = NONE;
    let mut i = 1;
    while i <= 6 {
        head = a.alloc(i * 11, head);
        i += 1;
    }
    line(b"sum", sum_list(&a, head) as i64);
    line(b"len", len_list(&a, head) as i64);
    let second = a.next[head];
    a.next[head] = a.next[second];
    a.release(second);
    line(b"sum after unlink", sum_list(&a, head) as i64);
    head = a.alloc(1000, head);
    line(b"reused slot", (head == second) as i64);
    line(b"sum final", sum_list(&a, head) as i64);
    line(b"used", a.used as i64);
    0
}
