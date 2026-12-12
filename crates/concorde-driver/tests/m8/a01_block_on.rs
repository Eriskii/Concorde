// `async fn` and `async` blocks driven by a hand-written `block_on` with `Waker::noop()`; `.await` on async fns,
// on blocks and on a hand-written future that is pending twice.
use std::future::Future;
use std::pin::{Pin, pin};
use std::task::{Context, Poll, Waker};

struct Countdown(u32);

impl Future for Countdown {
    type Output = &'static str;
    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<&'static str> {
        if self.0 == 0 {
            Poll::Ready("liftoff")
        } else {
            println!("countdown {}", self.0);
            self.0 -= 1;
            cx.waker().wake_by_ref();
            Poll::Pending
        }
    }
}

fn block_on<F: Future>(f: F) -> F::Output {
    let mut f = pin!(f);
    let mut cx = Context::from_waker(Waker::noop());
    let mut polls = 0;
    loop {
        polls += 1;
        if let Poll::Ready(v) = f.as_mut().poll(&mut cx) {
            println!("ready after {polls} polls");
            return v;
        }
    }
}

async fn add(a: u32, b: u32) -> u32 {
    a + b
}

async fn twice(x: u32) -> u32 {
    let y = add(x, x).await;
    let s = Countdown(2).await;
    println!("{s}");
    add(y, 1).await
}

fn main() {
    println!("{}", block_on(add(2, 3)));
    println!("{}", block_on(twice(20)));
    let name = String::from("block");
    let v = block_on(async move {
        let a = twice(1).await;
        let b = async { 10 }.await;
        format!("{name}: {}", a + b)
    });
    println!("{v}");
}
