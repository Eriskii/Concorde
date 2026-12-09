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

#[derive(Clone, Copy, PartialEq)]
enum State {
    Start,
    InNumber,
    InWord,
    Skip,
}

struct Counter {
    state: State,
    numbers: u32,
    words: u32,
    value: u64,
    total: u64,
}

impl Counter {
    fn feed(&mut self, c: u8) {
        let next = match (self.state, c) {
            (State::Start, b'0'..=b'9') | (State::Skip, b'0'..=b'9') => {
                self.value = (c - b'0') as u64;
                State::InNumber
            }
            (State::InNumber, b'0'..=b'9') => {
                self.value = self.value * 10 + (c - b'0') as u64;
                State::InNumber
            }
            (State::InNumber, _) => {
                self.numbers += 1;
                self.total += self.value;
                if c == b' ' { State::Skip } else { State::InWord }
            }
            (State::Start, b'a'..=b'z') | (State::Skip, b'a'..=b'z') => {
                self.words += 1;
                State::InWord
            }
            (State::InWord, b' ') => State::Skip,
            (s, _) => s,
        };
        self.state = next;
    }
}

#[no_mangle]
pub extern "C" fn main(_argc: i32, _argv: *const *const u8) -> i32 {
    let input = b"abc 123 de 45 x7 9 hello 1000 ";
    let mut c = Counter { state: State::Start, numbers: 0, words: 0, value: 0, total: 0 };
    let mut i = 0;
    while i < input.len() {
        c.feed(input[i]);
        i += 1;
    }
    line(b"numbers", c.numbers as i64);
    line(b"words", c.words as i64);
    line(b"total", c.total as i64);
    line(b"final is skip", (c.state == State::Skip) as i64);
    0
}
