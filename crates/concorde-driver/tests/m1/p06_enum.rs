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

enum Shape {
    Circle(i32),
    Rect { w: i32, h: i32 },
    Tri(i32, i32, i32),
    Empty,
}

fn area(s: &Shape) -> i32 {
    match s {
        Shape::Circle(r) => 3 * r * r,
        Shape::Rect { w, h } => w * h,
        Shape::Tri(a, b, c) => a + b + c,
        Shape::Empty => 0,
    }
}

#[derive(Clone, Copy)]
enum Color {
    Red = 1,
    Green = 5,
    Blue = 9,
}

enum Op {
    Push(i64),
    Add,
    Mul,
    Neg,
}

fn run(ops: &[Op]) -> i64 {
    let mut stack = [0i64; 16];
    let mut sp = 0;
    let mut i = 0;
    while i < ops.len() {
        match &ops[i] {
            Op::Push(v) => {
                stack[sp] = *v;
                sp += 1;
            }
            Op::Add => {
                sp -= 1;
                stack[sp - 1] += stack[sp];
            }
            Op::Mul => {
                sp -= 1;
                stack[sp - 1] *= stack[sp];
            }
            Op::Neg => stack[sp - 1] = -stack[sp - 1],
        }
        i += 1;
    }
    stack[0]
}

#[no_mangle]
pub extern "C" fn main(_argc: i32, _argv: *const *const u8) -> i32 {
    let shapes = [Shape::Circle(4), Shape::Rect { w: 3, h: 7 }, Shape::Tri(5, 6, 7), Shape::Empty];
    let mut i = 0;
    while i < 4 {
        line(b"area", area(&shapes[i]) as i64);
        i += 1;
    }
    let cs = [Color::Red, Color::Green, Color::Blue];
    let mut sum = 0;
    for c in cs.iter() {
        sum += *c as i32;
    }
    line(b"colors", sum as i64);
    let prog = [Op::Push(6), Op::Push(7), Op::Mul, Op::Push(8), Op::Add, Op::Neg];
    line(b"rpn", run(&prog));
    line(b"size Shape", core::mem::size_of::<Shape>() as i64);
    line(b"size Color", core::mem::size_of::<Color>() as i64);
    0
}
