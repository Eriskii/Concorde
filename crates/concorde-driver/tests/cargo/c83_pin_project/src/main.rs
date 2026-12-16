use pin_project::pin_project;
use pin_project_lite::pin_project as pin_project_lite;
use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};

#[pin_project]
struct MapFuture<F, T> {
    #[pin]
    inner: F,
    add: T,
}

impl<F: Future<Output = i32>> Future for MapFuture<F, i32> {
    type Output = i32;
    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<i32> {
        let this = self.project();
        match this.inner.poll(cx) {
            Poll::Ready(v) => Poll::Ready(v + *this.add),
            Poll::Pending => Poll::Pending,
        }
    }
}

pin_project_lite! {
    struct LiteWrap<F> {
        #[pin]
        fut: F,
        scale: i32,
    }
}

impl<F: Future<Output = i32>> Future for LiteWrap<F> {
    type Output = i32;
    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<i32> {
        let this = self.project();
        match this.fut.poll(cx) {
            Poll::Ready(v) => Poll::Ready(v * *this.scale),
            Poll::Pending => Poll::Pending,
        }
    }
}

fn noop_waker() -> Waker {
    unsafe fn clone(_: *const ()) -> RawWaker { RawWaker::new(std::ptr::null(), &VTABLE) }
    unsafe fn noop(_: *const ()) {}
    static VTABLE: RawWakerVTable = RawWakerVTable::new(clone, noop, noop, noop);
    unsafe { Waker::from_raw(RawWaker::new(std::ptr::null(), &VTABLE)) }
}

fn block_ready<F: Future>(mut f: F) -> F::Output {
    let waker = noop_waker();
    let mut cx = Context::from_waker(&waker);
    let mut f = unsafe { Pin::new_unchecked(&mut f) };
    loop {
        if let Poll::Ready(v) = f.as_mut().poll(&mut cx) {
            return v;
        }
    }
}

fn main() {
    let f = LiteWrap {
        fut: MapFuture { inner: async { 19 }, add: 23 },
        scale: 3,
    };
    let res = block_ready(f);
    println!("pin_project_res={res}");
}
