//@ edition: 2024
// `async` closures through `Fn` / `FnMut` bounds (their by-move futures, measured before the closure body's
// coroutine they hold), through a blanket impl over `AsyncFn`, mapped over an iterator, with a return type.
use std::future::Future;
use std::pin::{Pin, pin};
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
async fn retry<F, Fut>(f: F, n: u32) -> u32
where
    F: Fn(u32) -> Fut,
    Fut: Future<Output = Option<u32>>,
{
    for i in 0..n {
        if let Some(v) = f(i).await {
            return v;
        }
    }
    0
}
async fn each<F: FnMut(u32) -> Fut, Fut: Future<Output = ()>>(mut f: F) {
    for i in 0..3 {
        f(i).await;
    }
}
trait Handler {
    fn handle(&self, x: u32) -> impl Future<Output = u32>;
}
impl<F: AsyncFn(u32) -> u32> Handler for F {
    fn handle(&self, x: u32) -> impl Future<Output = u32> {
        self(x)
    }
}
async fn use_handler(h: &impl Handler) -> u32 {
    h.handle(5).await + 1
}
fn main() {
    let base = 3;
    let r = block_on(retry(async |i| if i * base > 5 { Some(i) } else { None }, 10));
    println!("retry {r}");
    let words = vec!["a", "bb", "ccc"];
    block_on(each(async |i| println!("each {} {}", i, words[i as usize])));
    let futs: Vec<_> = (0..3u32).map(async |x| x * 10 + base).collect();
    let mut total = 0;
    for f in futs {
        total += block_on(f);
    }
    println!("total {total}");
    println!("handler {}", block_on(use_handler(&async |x: u32| x * base)));
    let s = String::from("hello");
    let lens = async |t: &str| -> usize { s.len() + t.len() };
    println!("{}", block_on(lens("abc")));
    let boxed: Vec<Pin<Box<dyn Future<Output = u32>>>> =
        vec![Box::pin(async { 1 }), Box::pin(lens("x").into_future_u32())];
    let mut sum = 0;
    for b in boxed {
        sum += block_on(b);
    }
    println!("sum {sum}");
}
trait IntoU32 {
    fn into_future_u32(self) -> impl Future<Output = u32>;
}
impl<F: Future<Output = usize>> IntoU32 for F {
    async fn into_future_u32(self) -> u32 {
        self.await as u32
    }
}
