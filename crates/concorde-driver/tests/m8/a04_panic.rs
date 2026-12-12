// A panic inside a polled future unwinds through the executor's `catch_unwind`, dropping the future's live locals;
// polling it again panics with rustc's message.
use std::future::Future;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::pin::{Pin, pin};
use std::task::{Context, Poll, Waker};

struct D(u32);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop D({})", self.0);
    }
}

struct Once(bool);
impl Future for Once {
    type Output = ();
    fn poll(mut self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<()> {
        if std::mem::replace(&mut self.0, true) { Poll::Ready(()) } else { Poll::Pending }
    }
}

async fn fails(n: u32) -> u32 {
    let _a = D(n);
    Once(false).await;
    let _b = D(n + 1);
    if n > 1 {
        panic!("boom {n}");
    }
    n
}

fn main() {
    let mut cx = Context::from_waker(Waker::noop());
    let mut f = pin!(fails(5));
    println!("{:?}", f.as_mut().poll(&mut cx).is_pending());
    let r = catch_unwind(AssertUnwindSafe(|| f.as_mut().poll(&mut cx)));
    println!("first panic caught: {}", r.is_err());
    let r = catch_unwind(AssertUnwindSafe(|| f.as_mut().poll(&mut cx)));
    println!("second panic caught: {}", r.is_err());
    let mut g = pin!(fails(1));
    let _ = g.as_mut().poll(&mut cx);
    if let Poll::Ready(v) = g.as_mut().poll(&mut cx) {
        println!("ready {v}");
    }
}
