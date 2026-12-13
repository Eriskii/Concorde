// `become f(..)`: the locals are dropped before the call, which replaces the frame (`TailCall`: 10 million calls
// deep without a stack overflow), through a fn pointer too; a by-pointer argument or result is an ordinary call
// whose result is returned.
#![feature(explicit_tail_calls)]
#![expect(incomplete_features)]
use std::hint::black_box;

struct D(u32);
impl Drop for D {
    fn drop(&mut self) {
        if self.0 < 3 || self.0 > 9_999_997 {
            println!("drop {}", self.0);
        }
    }
}

fn count(n: u64, top: u64) -> u64 {
    if black_box(n) >= top { n } else { become count(n + 1, top) }
}

fn dropping(n: u32) -> u32 {
    let _d = D(n);
    if n == 10_000_000 {
        return n;
    }
    become dropping(n + 1)
}

fn even(n: u32) -> bool {
    if n == 0 { true } else { become odd(n - 1) }
}
fn odd(n: u32) -> bool {
    if n == 0 { false } else { become even(n - 1) }
}

fn via_ptr(n: u64, top: u64) -> u64 {
    let f: fn(u64, u64) -> u64 = black_box(count);
    become f(n, top)
}

#[derive(Debug, Clone, Copy)]
struct Big([u64; 5]);

fn big(b: Big, k: u64) -> Big {
    if k == 0 {
        return b;
    }
    let mut c = b;
    c.0[(k % 5) as usize] += k;
    become big(c, k - 1)
}

fn pair(a: u128, b: u128) -> (u128, u128) {
    fn swap(a: u128, b: u128) -> (u128, u128) {
        (b, a)
    }
    become swap(a, b)
}

fn ret_big(k: u64, b: u64) -> Big {
    fn make(k: u64, b: u64) -> Big {
        Big([k, b, k + b, 0, 1])
    }
    become make(k, b)
}

fn main() {
    println!("{}", count(0, black_box(10_000_000)));
    println!("{}", dropping(0));
    println!("{} {}", even(1_000_001), odd(7));
    println!("{}", via_ptr(5, 12345));
    println!("{:?}", big(Big([1; 5]), 20));
    println!("{:?}", pair(1, u128::MAX));
    println!("{:?}", ret_big(2, 3));
}
