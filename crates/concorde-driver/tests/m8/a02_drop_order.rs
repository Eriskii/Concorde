// Drop order of locals and temporaries across await points, of `async fn` arguments, and of futures dropped while
// suspended or never polled.
use std::future::Future;
use std::pin::{Pin, pin};
use std::task::{Context, Poll, Waker};

struct D(&'static str);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}

struct Yield(bool);
impl Future for Yield {
    type Output = ();
    fn poll(mut self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<()> {
        if self.0 {
            Poll::Ready(())
        } else {
            self.0 = true;
            Poll::Pending
        }
    }
}

async fn step(tag: &'static str) -> D {
    let _t = D(tag);
    Yield(false).await;
    D("returned")
}

async fn args(a: D, b: D) {
    println!("args start");
    Yield(false).await;
    let _c = D("c");
    let _ = &a;
    drop(b);
    println!("args end");
}

async fn body() -> u32 {
    let x = D("x");
    let r = step("t1").await;
    {
        let _y = D("y");
        Yield(false).await;
    }
    let _z = step("t2").await;
    drop(x);
    let _ = r;
    7
}

fn poll_n<F: Future>(f: F, n: usize) {
    let mut f = pin!(f);
    let mut cx = Context::from_waker(Waker::noop());
    for i in 0..n {
        match f.as_mut().poll(&mut cx) {
            Poll::Ready(_) => {
                println!("ready at poll {i}");
                return;
            }
            Poll::Pending => println!("pending at poll {i}"),
        }
    }
    println!("giving up");
}

fn main() {
    println!("-- full");
    poll_n(body(), 10);
    println!("-- dropped after 2 polls");
    poll_n(body(), 2);
    println!("-- never polled");
    poll_n(body(), 0);
    println!("-- args");
    poll_n(args(D("a"), D("b")), 10);
    println!("-- args dropped unpolled");
    poll_n(args(D("a2"), D("b2")), 0);
}
