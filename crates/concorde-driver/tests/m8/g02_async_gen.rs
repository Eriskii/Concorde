//@ edition: 2024
// `async gen` fns and blocks as `AsyncIterator`s: items, `Pending` from awaits inside, `Ready(None)` after the end
// (fused), drops while suspended; postfix `x.yield` in `gen` blocks and coroutines.
#![feature(gen_blocks, async_iterator, coroutines, coroutine_trait, yield_expr, stmt_expr_attributes)]
use std::async_iter::AsyncIterator;
use std::future::Future;
use std::pin::{Pin, pin};
use std::task::{Context, Poll, Waker};
struct D(&'static str);
impl Drop for D { fn drop(&mut self) { println!("drop {}", self.0); } }
struct Yield(bool);
impl Future for Yield {
    type Output = u32;
    fn poll(mut self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<u32> {
        if std::mem::replace(&mut self.0, true) { Poll::Ready(7) } else { Poll::Pending }
    }
}
async gen fn count(n: u32, tag: D) -> u32 {
    let _l = D("local");
    for i in 0..n {
        let x = Yield(false).await;
        println!("{} got {x}", tag.0);
        yield i * 10 + x;
    }
}
fn drive<S: AsyncIterator>(s: S, max: usize) where S::Item: std::fmt::Debug {
    let mut s = pin!(s);
    let mut cx = Context::from_waker(Waker::noop());
    for _ in 0..max {
        match s.as_mut().poll_next(&mut cx) {
            Poll::Pending => println!("pending"),
            Poll::Ready(Some(v)) => println!("item {v:?}"),
            Poll::Ready(None) => println!("none"),
        }
    }
    println!("dropping");
}
fn main() {
    drive(count(2, D("t")), 8);
    drive(count(5, D("u")), 3);
    let k = String::from("k");
    drive(async gen { yield k.len(); yield 2; }, 4);
    let mut g = gen {
        yield 1;
        2.yield;
    };
    println!("{:?} {:?} {:?}", g.next(), g.next(), g.next());
    let mut c = pin!(
        #[coroutine]
        |_: i32| {
            let x = 1.yield;
            (x + 2).yield;
        }
    );
    use std::ops::{Coroutine, CoroutineState};
    for r in [0, 2, 3] {
        match c.as_mut().resume(r) {
            CoroutineState::Yielded(v) => println!("yielded {v}"),
            CoroutineState::Complete(()) => println!("complete"),
        }
    }
}
