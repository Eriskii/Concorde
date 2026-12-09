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

fn popcount(mut x: u64) -> u32 {
    let mut c = 0;
    while x != 0 {
        x &= x - 1;
        c += 1;
    }
    c
}

fn reverse_bits(mut x: u32) -> u32 {
    let mut r = 0;
    let mut i = 0;
    while i < 32 {
        r = (r << 1) | (x & 1);
        x >>= 1;
        i += 1;
    }
    r
}

struct BitSet {
    words: [u64; 4],
}

impl BitSet {
    fn new() -> BitSet {
        BitSet { words: [0; 4] }
    }
    fn set(&mut self, i: usize) {
        self.words[i / 64] |= 1u64 << (i % 64);
    }
    fn clear(&mut self, i: usize) {
        self.words[i / 64] &= !(1u64 << (i % 64));
    }
    fn get(&self, i: usize) -> bool {
        (self.words[i / 64] >> (i % 64)) & 1 == 1
    }
    fn count(&self) -> u32 {
        let mut n = 0;
        let mut i = 0;
        while i < 4 {
            n += popcount(self.words[i]);
            i += 1;
        }
        n
    }
}

fn xorshift(mut s: u64) -> u64 {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    s
}

#[no_mangle]
pub extern "C" fn main(_argc: i32, _argv: *const *const u8) -> i32 {
    line(b"popcount", popcount(0xFFFF_0000_FFFF_0000) as i64);
    line(b"rev", reverse_bits(1) as i64);
    line(b"rev2", reverse_bits(0xF0F0_1234) as i64);
    let mut bs = BitSet::new();
    let mut s = 12345u64;
    let mut i = 0;
    while i < 100 {
        s = xorshift(s);
        bs.set((s % 256) as usize);
        i += 1;
    }
    line(b"set count", bs.count() as i64);
    bs.clear(5);
    bs.set(5);
    bs.clear(5);
    line(b"bit5", bs.get(5) as i64);
    line(b"xorshift", (xorshift(1) % 1000000) as i64);
    0
}
