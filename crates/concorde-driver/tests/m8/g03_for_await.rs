//@ edition: 2024
// `for await pat in stream` (async_for_loop): `into_async_iter` of the head, kept in place, then `poll_next` awaited
// each step (a `Pending` from the stream suspends the loop's future); `None` ends the loop. Labels, `break`,
// `continue`, patterns, an `async gen` source, and the drop of the stream at the loop's end.
#![feature(async_iterator, async_for_loop, async_iter_from_iter, gen_blocks)]
use std::async_iter::AsyncIterator;
use std::future::Future;
use std::pin::{Pin, pin};
use std::task::{Context, Poll, Waker};

struct D(&'static str);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}

// A stream that is `Pending` before every item.
struct Slow {
    left: u32,
    ready: bool,
    _d: D,
}
impl AsyncIterator for Slow {
    type Item = (u32, u32);
    fn poll_next(mut self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Option<(u32, u32)>> {
        if !self.ready {
            self.ready = true;
            println!("pending");
            return Poll::Pending;
        }
        self.ready = false;
        if self.left == 0 {
            return Poll::Ready(None);
        }
        self.left -= 1;
        Poll::Ready(Some((self.left, self.left * 10)))
    }
}

async gen fn numbers(n: u32) -> u32 {
    for i in 0..n {
        yield i;
    }
}

async fn run() -> u32 {
    let mut sum = 0;
    for await (a, b) in (Slow { left: 3, ready: false, _d: D("slow") }) {
        println!("item {a} {b}");
        sum += a + b;
    }
    println!("after slow");
    'outer: for await i in numbers(10) {
        if i % 2 == 0 {
            continue;
        }
        for await j in core::async_iter::from_iter(0..i) {
            if j == 2 {
                continue 'outer;
            }
            if i > 6 {
                break 'outer;
            }
            sum += j;
        }
        println!("inner done {i}");
    }
    sum
}

fn main() {
    let mut f = pin!(run());
    let mut cx = Context::from_waker(Waker::noop());
    let mut polls = 0;
    loop {
        polls += 1;
        if let Poll::Ready(v) = f.as_mut().poll(&mut cx) {
            println!("ready {v} after {polls} polls");
            break;
        }
    }
}
