//@ edition: 2024
// The future an `FnOnce` / `AsyncFnOnce` call of an `async` closure returns owns the closure (rustc's by-move body):
// drops unresumed (the arguments, then the captures), suspended and completed; a `FnOnce` `async` closure's future
// owns the captures it would borrow; `type_name` of closures and futures; cloning an `async` closure.
use std::any::type_name_of_val as name;
use std::future::Future;
use std::pin::{Pin, pin};
use std::task::{Context, Poll, Waker};

struct D(&'static str);
impl D {
    fn s(&self) -> &'static str {
        self.0
    }
}
impl Drop for D {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}

struct Yield(bool);
impl Future for Yield {
    type Output = ();
    fn poll(mut self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<()> {
        if std::mem::replace(&mut self.0, true) { Poll::Ready(()) } else { Poll::Pending }
    }
}

fn poll_n<F: Future>(f: F, n: usize) {
    let mut f = pin!(f);
    let mut cx = Context::from_waker(Waker::noop());
    for i in 0..n {
        if f.as_mut().poll(&mut cx).is_ready() {
            println!("ready at {i}");
            return;
        }
    }
    println!("dropping");
}

fn once<F: FnOnce(D, D) -> R, R>(f: F, a: D, b: D) -> R {
    f(a, b)
}

fn once1<F: FnOnce(D) -> R, R>(f: F, a: D) -> R {
    f(a)
}

async fn aonce<F: AsyncFnOnce(D, D)>(f: F, a: D, b: D) {
    println!("aonce");
    f(a, b).await
}

async fn for_each(f: impl AsyncFnOnce(&str) + Clone) {
    f.clone()("world").await;
    f.clone()("again").await;
}

fn main() {
    for n in [0, 1, 5] {
        println!("-- once {n}");
        let (x, y) = (D("x"), D("y"));
        let c = async move |a: D, b: D| {
            let _l = D("local");
            println!("body {} {} {} {}", x.s(), y.s(), a.0, b.0);
            Yield(false).await;
            println!("end");
        };
        let f = once(c, D("a"), D("b"));
        if n == 0 {
            println!("{}", name(&f));
        }
        poll_n(f, n);
        println!("after");
    }
    for n in [0, 1, 2] {
        println!("-- aonce {n}");
        let x = D("x");
        let c = async move |a: D, b: D| {
            println!("body {} {} {}", x.s(), a.0, b.0);
            Yield(false).await;
        };
        poll_n(aonce(c, D("a"), D("b")), n);
        println!("after");
    }
    for n in [0, 1, 5] {
        println!("-- FnOnce closure {n}");
        let (x, y) = (D("x"), D("y"));
        let c = async move |a: D| {
            println!("body {} {}", x.s(), a.0);
            drop(y);
            Yield(false).await;
            println!("end {}", x.s());
        };
        let f = once1(c, D("a"));
        if n == 0 {
            println!("{}", name(&f));
        }
        poll_n(f, n);
        println!("after");
    }
    for n in [0, 1, 5] {
        println!("-- direct {n}");
        let (x, y) = (D("x"), D("y"));
        let c = async move |a: D| {
            println!("body {} {} {}", x.s(), a.0, y.s());
            Yield(false).await;
        };
        poll_n(c(D("a")), n);
        println!("after");
    }
    let c = async || {};
    println!("{}", name(&c));
    println!("{}", name(&c()));
    let inner = async {
        let i = async {};
        println!("{}", name(&i));
    };
    poll_n(inner, 1);
    let x = String::from("Hello,");
    poll_n(
        for_each(async move |s| {
            println!("{x} {s}");
        }),
        1,
    );
}
