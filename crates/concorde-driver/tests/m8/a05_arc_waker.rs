// An executor with a real waker (`Waker::from(Arc<impl Wake>)`): a future that wakes itself before returning
// `Pending`, a run queue driven by wake counts, nested `async` blocks capturing by reference and by move.
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::task::{Context, Poll, Wake, Waker};

struct Counter(AtomicUsize);
impl Wake for Counter {
    fn wake(self: Arc<Self>) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
    fn wake_by_ref(self: &Arc<Self>) {
        self.0.fetch_add(10, Ordering::SeqCst);
    }
}

struct Ping(u32);
impl Future for Ping {
    type Output = u32;
    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<u32> {
        if self.0 == 0 {
            return Poll::Ready(42);
        }
        self.0 -= 1;
        cx.waker().wake_by_ref();
        Poll::Pending
    }
}

async fn chain(n: u32) -> u32 {
    let mut total = 0;
    for i in 0..n {
        let v = Ping(i).await;
        total += v + i;
    }
    total
}

fn main() {
    let counter = Arc::new(Counter(AtomicUsize::new(0)));
    let waker = Waker::from(counter.clone());
    let mut cx = Context::from_waker(&waker);
    let text = String::from("borrowed");
    let mut fut = Box::pin(async {
        let a = chain(3).await;
        let b = async { text.len() as u32 }.await;
        let owned = text.clone();
        let c = async move { owned.len() as u32 * 2 }.await;
        (a, b, c)
    });
    let mut polls = 0;
    let out = loop {
        polls += 1;
        if let Poll::Ready(v) = fut.as_mut().poll(&mut cx) {
            break v;
        }
    };
    println!("{out:?} after {polls} polls, wakes {}", counter.0.load(Ordering::SeqCst));
    waker.wake();
    println!("wakes {}", counter.0.load(Ordering::SeqCst));
}
