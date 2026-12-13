//@ edition: 2024
// Calls through `AsyncFn` / `AsyncFnMut` / `AsyncFnOnce` bounds, with `async` closures (block and expression bodies,
// a return type), closures returning `async` blocks and `async fn` items; `AsyncFnMut` state across calls.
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

async fn twice(f: impl AsyncFn(u32) -> u32) -> u32 {
    f(1).await + f(2).await
}

async fn by_ref<T>(f: &impl AsyncFn() -> T) -> T {
    f().await
}

async fn retry<F: AsyncFnMut(u32) -> Result<u32, String>>(mut f: F, n: u32) -> Result<u32, String> {
    let mut last = Err(String::from("never ran"));
    for i in 0..n {
        last = f(i).await;
        if last.is_ok() {
            break;
        }
    }
    last
}

async fn consume<T>(f: impl AsyncFnOnce(String) -> T, s: &str) -> T {
    f(s.to_string()).await
}

async fn triple(x: u32) -> u32 {
    x * 3
}

struct Runner<F> {
    f: F,
    name: &'static str,
}

impl<F: AsyncFn(&str) -> usize> Runner<F> {
    async fn run(&self, s: &str) -> usize {
        println!("{} runs on {s}", self.name);
        (self.f)(s).await
    }
}

fn main() {
    block_on(async {
        let k = 10;
        println!("{}", twice(async |x| x + k).await);
        println!("{}", twice(async |x: u32| -> u32 { x * k }).await);
        println!("{}", twice(|x| async move { x + 100 }).await);
        println!("{}", twice(triple).await);
        let greet = async || String::from("hi");
        println!("{} {}", by_ref(&greet).await, by_ref(&greet).await);

        let mut attempts = vec![];
        let r = retry(
            async |i| {
                attempts.push(i);
                if i < 2 { Err(format!("attempt {i} failed")) } else { Ok(i * 7) }
            },
            5,
        )
        .await;
        println!("{r:?} after {attempts:?}");
        let r = retry(async |i| Err(format!("no {i}")), 3).await;
        println!("{r:?}");

        let tail = String::from("!");
        println!("{}", consume(async move |s| s + &tail, "moved").await);
        let mut log = vec![];
        let n = consume(
            async |s| {
                log.push(s.len());
                s.len()
            },
            "four",
        )
        .await;
        println!("{n} {log:?}");

        let r = Runner { f: async |s: &str| s.len() * 2, name: "runner" };
        println!("{}", r.run("abc").await);
    });
}
