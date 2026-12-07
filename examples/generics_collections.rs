#![allow(unused)]

// Generic data structures, monomorphization, Option/Result methods, and closures.

struct Pair<A, B> {
    first: A,
    second: B,
}

impl<A, B> Pair<A, B> {
    fn new(a: A, b: B) -> Self {
        Self { first: a, second: b }
    }

    fn swap(self) -> Pair<B, A> {
        Pair::<B, A> { first: self.second, second: self.first }
    }
}

struct FixedStack<T> {
    buf: [T; 16],
    len: usize,
}

impl<T: Copy> FixedStack<T> {
    fn new(zero: T) -> Self {
        Self { buf: [zero; 16], len: 0 }
    }

    fn push(&mut self, val: T) {
        self.buf[self.len] = val;
        self.len += 1;
    }

    fn pop(&mut self) -> Option<T> {
        if self.len == 0 {
            Option::<T>::None
        } else {
            self.len -= 1;
            Option::<T>::Some(self.buf[self.len])
        }
    }

    fn size(&self) -> usize {
        self.len
    }
}

fn identity<T>(x: T) -> T {
    x
}

fn pick<T>(cond: bool, a: T, b: T) -> T {
    if cond { a } else { b }
}

fn safe_div(a: i64, b: i64) -> Result<i64, i64> {
    if b == 0 { Result::<i64, i64>::Err(-999) } else { Result::<i64, i64>::Ok(a / b) }
}

fn chain_div(x: i64, d1: i64, d2: i64) -> Result<i64, i64> {
    let a = safe_div(x, d1)?;
    let b = safe_div(a, d2)?;
    Result::<i64, i64>::Ok(b + 1)
}

fn main() {
    let p1 = Pair::<i64, u32>::new(100, 7);
    let p2 = p1.swap();
    assert_eq!(p2.first, 7);
    assert_eq!(p2.second, 100);

    let mut s_i64 = FixedStack::<i64>::new(0);
    let mut i: i64 = 1;
    while i <= 8 {
        s_i64.push(i * i);
        i += 1;
    }
    assert_eq!(s_i64.size(), 8);

    let mut sum_i64: i64 = 0;
    let mut weight: i64 = 1;
    while let Option::<i64>::Some(v) = s_i64.pop() {
        sum_i64 += v * weight;
        weight += 1;
    }
    assert!(s_i64.pop().is_none());

    let mut s_u32 = FixedStack::<u32>::new(0);
    s_u32.push(10);
    s_u32.push(20);
    s_u32.push(30);
    let top_u32 = s_u32.pop().unwrap();
    let next_u32 = s_u32.pop().unwrap_or(0);
    assert_eq!(top_u32, 30);
    assert_eq!(next_u32, 20);

    let id_val = identity::<i64>(pick::<i64>(true, 42, 99));
    let id_b = identity::<bool>(pick::<bool>(false, true, false));
    assert_eq!(id_val, 42);
    assert!(!id_b);

    let c1 = chain_div(120, 3, 4).unwrap();
    let c2 = chain_div(120, 0, 4).unwrap_or(-1);
    assert_eq!(c1, 11);
    assert_eq!(c2, -1);

    println!("pair={} {} stack_weighted={} u32={} {}", p2.first, p2.second, sum_i64, top_u32, next_u32);
    println!("id={} chain={} {}", id_val, c1, c2);
}
