// Panics core raises: a slice index out of range, `Option::unwrap` on `None`, `Result::expect` on `Err`, a division by
// zero and an arithmetic overflow, each caught; the last one is not.
use std::panic;

#[inline(never)]
fn index(v: &[u8], i: usize) -> u8 {
    v[i]
}

#[inline(never)]
fn first(v: &[u8]) -> u8 {
    *v.iter().find(|&&x| x > 100).unwrap()
}

#[inline(never)]
fn parse(s: &str) -> u32 {
    s.parse::<u32>().expect("a number")
}

#[inline(never)]
fn div(a: u32, b: u32) -> u32 {
    a / b
}

#[inline(never)]
fn add(a: u8, b: u8) -> u8 {
    a + b
}

fn main() {
    let v = vec![1u8, 2, 3];
    println!("{:?}", panic::catch_unwind(|| index(&v, 9)).is_err());
    println!("{:?}", panic::catch_unwind(|| first(&v)).is_err());
    println!("{:?}", panic::catch_unwind(|| parse("x1")).is_err());
    println!("{:?}", panic::catch_unwind(|| div(1, v.len() as u32 - 3)).is_err());
    println!("{}", add(200, v[2] * 20));
}
