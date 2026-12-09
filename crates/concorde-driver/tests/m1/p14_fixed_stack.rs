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

struct Stack<T: Copy> {
    items: [T; 8],
    len: usize,
}

impl<T: Copy> Stack<T> {
    fn new(fill: T) -> Stack<T> {
        Stack { items: [fill; 8], len: 0 }
    }
    fn push(&mut self, v: T) -> bool {
        if self.len == 8 {
            return false;
        }
        self.items[self.len] = v;
        self.len += 1;
        true
    }
    fn pop(&mut self) -> Option<T> {
        if self.len == 0 {
            None
        } else {
            self.len -= 1;
            Some(self.items[self.len])
        }
    }
    fn peek(&self) -> Option<&T> {
        if self.len == 0 { None } else { Some(&self.items[self.len - 1]) }
    }
}

struct Queue<T: Copy> {
    buf: [T; 4],
    head: usize,
    count: usize,
}

impl<T: Copy> Queue<T> {
    fn new(fill: T) -> Queue<T> {
        Queue { buf: [fill; 4], head: 0, count: 0 }
    }
    fn enqueue(&mut self, v: T) -> bool {
        if self.count == 4 {
            return false;
        }
        let at = (self.head + self.count) % 4;
        self.buf[at] = v;
        self.count += 1;
        true
    }
    fn dequeue(&mut self) -> Option<T> {
        if self.count == 0 {
            return None;
        }
        let v = self.buf[self.head];
        self.head = (self.head + 1) % 4;
        self.count -= 1;
        Some(v)
    }
}

#[no_mangle]
pub extern "C" fn main(_argc: i32, _argv: *const *const u8) -> i32 {
    let mut s = Stack::new(0u32);
    let mut i = 0;
    while i < 10 {
        let ok = s.push(i * i);
        if !ok {
            out(b"full at ");
            out_u64(i as u64);
            nl();
            break;
        }
        i += 1;
    }
    if let Some(top) = s.peek() {
        line(b"peek", *top as i64);
    }
    let mut total = 0;
    while let Some(v) = s.pop() {
        total += v;
    }
    line(b"popped sum", total as i64);
    let mut q = Queue::new(0i64);
    q.enqueue(10);
    q.enqueue(20);
    q.enqueue(30);
    line(b"deq", q.dequeue().unwrap_or(-1));
    q.enqueue(40);
    q.enqueue(50);
    let full = !q.enqueue(60);
    line(b"full", full as i64);
    let mut k = 0;
    while let Some(v) = q.dequeue() {
        k = k * 100 + v;
    }
    line(b"rest", k);
    0
}
