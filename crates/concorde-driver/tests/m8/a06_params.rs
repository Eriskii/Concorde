// `async fn` parameters move into the future whole, patterns included (`_`, `ref`, tuples): they are dropped with the
// future (last parameter first, after the body's locals), also when it is dropped unpolled or while suspended.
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
        if std::mem::replace(&mut self.0, true) { Poll::Ready(()) } else { Poll::Pending }
    }
}

async fn params(x: D, _: D, ref r: D, (a, _b): (D, D), mut m: D) {
    println!("body {} {} {} {}", x.0, r.0, a.0, m.0);
    m.0 = "m-changed";
    let _local = D("local");
    Yield(false).await;
    println!("body end");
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

fn main() {
    for n in [0, 1, 5] {
        println!("-- {n} polls");
        poll_n(params(D("x"), D("wild"), D("r"), (D("a"), D("b")), D("m")), n);
    }
}
