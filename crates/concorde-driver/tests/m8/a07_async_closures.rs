//@ edition: 2024
// `async` closures: the returned future borrows the closure's captures (called several times, mutating them) and
// owns its arguments.
use std::future::Future;
use std::pin::pin;
use std::task::{Context, Poll, Waker};

fn block_on<F: Future>(f: F) -> F::Output {
    let mut f = pin!(f);
    let mut cx = Context::from_waker(Waker::noop());
    loop {
        if let Poll::Ready(v) = f.as_mut().poll(&mut cx) {
            return v;
        }
    }
}

struct D(String);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}

async fn twice(x: u32) -> u32 {
    x * 2
}

fn main() {
    block_on(async {
        let mut prefix = String::from("Hello");
        let mut c = async move |x: &str| {
            prefix.push(',');
            println!("{prefix} {x}!");
        };
        c("world").await;
        c("rust").await;
        let base = 10;
        let add = async |a: u32, d: D| {
            let t = twice(a).await;
            println!("got {}", d.0);
            t + base
        };
        println!("{}", add(1, D("one".into())).await);
        let f = add(2, D("two".into()));
        drop(f);
        println!("{}", add(3, D("three".into())).await);
    });
}
