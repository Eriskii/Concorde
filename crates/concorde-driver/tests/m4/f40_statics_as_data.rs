// A static's value is data, evaluated at compile time as rustc does, rather than computed before `main`: pointers to
// other statics, functions, vtables and strings are relocations; memory a static's initializer makes is its own (two
// statics never share a `&mut [..]`); statics that point at each other still work (their values are
// computed before `main`).
#![allow(static_mut_refs)]

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

static BASE: u32 = 21;
static TWICE: u32 = BASE * 2;
static BASE_REF: &u32 = &BASE;

fn double(x: i32) -> i32 {
    x * 2
}
fn triple(x: i32) -> i32 {
    x * 3
}
static OPS: [fn(i32) -> i32; 2] = [double, triple];
static NAMES: &[&str] = &["alpha", "beta", "gamma"];

trait Shape: Sync {
    fn area(&self) -> f64;
    fn name(&self) -> &'static str;
}
struct Square(f64);
struct Circle(f64);
impl Shape for Square {
    fn area(&self) -> f64 {
        self.0 * self.0
    }
    fn name(&self) -> &'static str {
        "square"
    }
}
impl Shape for Circle {
    fn area(&self) -> f64 {
        3.0 * self.0 * self.0
    }
    fn name(&self) -> &'static str {
        "circle"
    }
}
static SHAPES: [&dyn Shape; 2] = [&Square(2.0), &Circle(1.0)];
static ADD_ONE: &(dyn Fn(i32) -> i32 + Sync) = &|x| x + 1;

static COUNTER: AtomicUsize = AtomicUsize::new(5);
static mut C1: &mut u32 = &mut 0;
static mut C2: &mut u32 = &mut 0;
static LOG: Mutex<Vec<u32>> = Mutex::new(Vec::new());
static mut A: &mut [i32] = &mut [1, 2, 3];
static mut B: &mut [i32] = &mut [1, 2, 3];
static mut TOTAL: i64 = 100;

struct Node {
    value: i32,
    next: Option<&'static Node>,
}
static FIRST: Node = Node { value: 1, next: Some(&SECOND) };
static SECOND: Node = Node { value: 2, next: Some(&FIRST) };
static LIST: Node = Node { value: 10, next: Some(&Node { value: 20, next: None }) };

#[derive(Debug)]
enum Setting {
    Off,
    Level(u8),
    Named(&'static str),
}
static SETTINGS: [Setting; 3] = [Setting::Off, Setting::Level(3), Setting::Named("auto")];

fn bump() -> usize {
    COUNTER.fetch_add(1, Ordering::Relaxed)
}

fn main() {
    println!("{} {} {} {}", BASE, TWICE, BASE_REF, std::ptr::eq(BASE_REF, &BASE));
    println!("{} {} {:?}", OPS[0](7), OPS[1](7), NAMES);
    for s in &SHAPES {
        println!("{} {}", s.name(), s.area());
    }
    println!("{}", ADD_ONE(41));

    println!("{} {} {}", bump(), bump(), COUNTER.load(Ordering::Relaxed));
    unsafe {
        *C1 += 3;
        println!("{} {} {}", C1, C2, std::ptr::eq(&*C1, &*C2));
    }
    LOG.lock().unwrap().push(7);
    LOG.lock().unwrap().push(8);
    println!("{:?}", LOG.lock().unwrap());
    unsafe {
        A[0] = 9;
        TOTAL += A.iter().map(|&x| x as i64).sum::<i64>();
        println!("{:?} {:?} {}", A, B, TOTAL);
    }

    let mut n = &FIRST;
    let mut seen = vec![];
    for _ in 0..4 {
        seen.push(n.value);
        n = n.next.unwrap();
    }
    println!("{:?} {}", seen, std::ptr::eq(FIRST.next.unwrap().next.unwrap(), &FIRST));
    let mut l = Some(&LIST);
    while let Some(x) = l {
        print!("{} ", x.value);
        l = x.next;
    }
    println!();
    println!("{:?}", SETTINGS);
}
