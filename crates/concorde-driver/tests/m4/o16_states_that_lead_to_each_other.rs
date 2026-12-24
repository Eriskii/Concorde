//@ edition: 2024
// Cycles with several entries: states of a `match` in a loop that lead to each other directly, and `await` in a loop.
// `rest`, `two`, .. can only enter state 1 at first, and the other one from it. What that one does to `x` has to be seen
// although it comes first in the order in which the blocks are walked: `ranges.rs` had passed it by, thought `x` to be at
// most 1 for ever, and the `match` lost its last arm.
use std::cell::Cell;
use std::future::Future;
use std::hint::black_box as bb;
use std::pin::{Pin, pin};
use std::task::{Context, Poll, Waker};

#[inline(never)]
fn note(log: &mut Vec<u8>, c: u8) {
    if log.len() < 40 {
        log.push(c);
    }
}

macro_rules! machine {
    ($name:ident, $first:literal, $other:pat, $ty:ty, $back:expr) => {
        #[inline(never)]
        fn $name(start: $ty, mut n: $ty, log: &mut Vec<u8>) -> $ty {
            let mut x = start & 1;
            let mut sum: $ty = 0;
            loop {
                match x {
                    0 => return sum,
                    $first => {
                        note(log, b'b');
                        sum = sum.wrapping_mul(3).wrapping_add(1);
                        x = 2;
                    }
                    $other => {
                        note(log, b'a');
                        sum = sum.wrapping_add(7);
                        if n == 0 {
                            return sum ^ 1;
                        }
                        n -= 1;
                        x = if n % 3 == 0 { 1 } else { $back(n) };
                    }
                    #[allow(unreachable_patterns)]
                    _ => {
                        note(log, b'c');
                        x = 1;
                    }
                }
            }
        }
    };
}
machine!(rest, 1, _, u64, |n| 2 | n & 4);
machine!(two, 1, 2, u64, |n| 2 | n & 4);
machine!(some, 1, 2..=6, u64, |n| 2 | n & 4);
machine!(small, 1, _, u8, |n| 2 | n & 4);
machine!(word, 1, _, u32, |n| 2 + (n & 1));

struct Later<'a>(&'a Cell<u32>, bool);
impl Future for Later<'_> {
    type Output = u32;
    fn poll(mut self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<u32> {
        self.0.set(self.0.get() + 1);
        if self.1 {
            Poll::Ready(self.0.get())
        } else {
            self.1 = true;
            Poll::Pending
        }
    }
}

/// Continues in the middle of the loop, at either `await`.
async fn rounds(c: &Cell<u32>, start: u64, n: u32) -> u64 {
    let mut x = start & 1;
    let mut sum = 0u64;
    let mut i = 0;
    while x != 0 {
        if x == 1 {
            sum = sum.wrapping_mul(5) + Later(c, i % 2 == 0).await as u64;
        }
        sum = sum.wrapping_mul(3) + Later(c, i % 3 == 0).await as u64;
        i += 1;
        if i > n {
            break;
        }
        x = 2 | i as u64 & 4;
    }
    sum
}

#[inline(never)]
fn block_on<F: Future>(f: F) -> (F::Output, u32) {
    let mut f = pin!(f);
    let mut cx = Context::from_waker(Waker::noop());
    let mut polls = 0;
    loop {
        polls += 1;
        if let Poll::Ready(x) = f.as_mut().poll(&mut cx) {
            return (x, polls);
        }
    }
}

fn main() {
    for start in 0..4u8 {
        for n in [0u8, 1, 2, 5, 9, 14] {
            let mut log = vec![];
            let (s, k) = (bb(start), bb(n));
            let a = rest(s as u64, k as u64, &mut log);
            let b = two(s as u64, k as u64, &mut log);
            let c = some(s as u64, k as u64, &mut log);
            let d = small(s, k, &mut log);
            let e = word(s as u32, k as u32, &mut log);
            println!("{start} {n}: {a} {b} {c} {d} {e} {}", String::from_utf8_lossy(&log));
            let c = Cell::new(0);
            println!("  {:?} {}", block_on(rounds(&c, s as u64, k as u32)), c.get());
        }
    }
}
