// The futures `select!` poller (expanded, without futures): `<Pin<&mut Pin<Box<Fuse<F>>>> as Future>::Output` asked
// while the pinned pointer is still a variable normalized `<<?P as Deref>::Target as Future>::Output`, failed, and
// the projection was dropped: `__PrivResult<_, _>` stayed open. A projection on an alias whose self type is a variable
// is undecided (the checker waits), not failed.
use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};

pub trait FusedFuture: Future {
    fn is_terminated(&self) -> bool;
}
pub struct Fuse<F>(Option<F>);
impl<F: Future> Future for Fuse<F> {
    type Output = F::Output;
    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<F::Output> {
        let slot = unsafe { &mut self.get_unchecked_mut().0 };
        match slot {
            None => Poll::Pending,
            Some(f) => match unsafe { Pin::new_unchecked(f) }.poll(cx) {
                Poll::Ready(v) => {
                    *slot = None;
                    Poll::Ready(v)
                }
                Poll::Pending => Poll::Pending,
            },
        }
    }
}
impl<F: Future> FusedFuture for Fuse<F> {
    fn is_terminated(&self) -> bool {
        self.0.is_none()
    }
}
impl<P> FusedFuture for Pin<P>
where
    P: std::ops::DerefMut + Unpin,
    P::Target: FusedFuture,
{
    fn is_terminated(&self) -> bool {
        <P::Target as FusedFuture>::is_terminated(&**self)
    }
}
impl<F: FusedFuture + ?Sized + Unpin> FusedFuture for &mut F {
    fn is_terminated(&self) -> bool {
        <F as FusedFuture>::is_terminated(&**self)
    }
}
pub trait FutureExt: Future {
    fn fuse(self) -> Fuse<Self>
    where
        Self: Sized,
    {
        Fuse(Some(self))
    }
    fn poll_unpin(&mut self, cx: &mut Context<'_>) -> Poll<Self::Output>
    where
        Self: Unpin,
    {
        Pin::new(self).poll(cx)
    }
}
impl<T: Future + ?Sized> FutureExt for T {}
pub struct PollFn<F>(F);
impl<F> Unpin for PollFn<F> {}
pub fn poll_fn<T, F: FnMut(&mut Context<'_>) -> Poll<T>>(f: F) -> PollFn<F> {
    PollFn(f)
}
impl<T, F: FnMut(&mut Context<'_>) -> Poll<T>> Future for PollFn<F> {
    type Output = T;
    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<T> {
        (self.0)(cx)
    }
}
pub fn shuffle<T>(_: &mut [T]) {}
fn noop_waker() -> Waker {
    fn clone(_: *const ()) -> RawWaker {
        RawWaker::new(std::ptr::null(), &VT)
    }
    fn noop(_: *const ()) {}
    static VT: RawWakerVTable = RawWakerVTable::new(clone, noop, noop, noop);
    unsafe { Waker::from_raw(RawWaker::new(std::ptr::null(), &VT)) }
}
fn block_on<F: Future>(f: F) -> F::Output {
    let mut f = Box::pin(f);
    let w = noop_waker();
    let mut cx = Context::from_waker(&w);
    loop {
        if let Poll::Ready(v) = f.as_mut().poll(&mut cx) {
            return v;
        }
    }
}
async fn add(a: u32, b: u32) -> u32 {
    a + b
}
fn ready<T>(t: T) -> std::future::Ready<T> {
    std::future::ready(t)
}
fn main() {
    let res = block_on(async {
        let mut f = Box::pin(add(5, 5).fuse());
        let mut g = Box::pin(ready(1).fuse());
        let mut out = vec![];
        loop {
            {
                enum __PrivResult<_0, _1> {
                    _0(_0),
                    _1(_1),
                    Complete,
                }
                let __select_result = {
                    let mut __poll_fn = |__cx: &mut Context<'_>| {
                        let mut __any_polled = false;
                        let mut _0 = |__cx: &mut Context<'_>| {
                            let mut f = unsafe { Pin::new_unchecked(&mut f) };
                            if FusedFuture::is_terminated(&f) {
                                None
                            } else {
                                Some(FutureExt::poll_unpin(&mut f, __cx).map(__PrivResult::_0))
                            }
                        };
                        let _0: &mut dyn FnMut(&mut Context<'_>) -> Option<Poll<_>> = &mut _0;
                        let mut _1 = |__cx: &mut Context<'_>| {
                            let mut g = unsafe { Pin::new_unchecked(&mut g) };
                            if FusedFuture::is_terminated(&g) {
                                None
                            } else {
                                Some(FutureExt::poll_unpin(&mut g, __cx).map(__PrivResult::_1))
                            }
                        };
                        let _1: &mut dyn FnMut(&mut Context<'_>) -> Option<Poll<_>> = &mut _1;
                        let mut __select_arr = [_0, _1];
                        shuffle(&mut __select_arr);
                        for poller in &mut __select_arr {
                            let poller: &mut &mut dyn FnMut(&mut Context<'_>) -> Option<Poll<_>> = poller;
                            match poller(__cx) {
                                Some(x @ Poll::Ready(_)) => return x,
                                Some(Poll::Pending) => {
                                    __any_polled = true;
                                }
                                None => {}
                            }
                        }
                        if !__any_polled {
                            Poll::Ready(__PrivResult::Complete)
                        } else {
                            Poll::Pending
                        }
                    };
                    poll_fn(__poll_fn).await
                };
                match __select_result {
                    __PrivResult::_0(x) => out.push(x),
                    __PrivResult::_1(y) => out.push(y),
                    __PrivResult::Complete => break,
                }
            }
        }
        out.sort();
        out
    });
    println!("{:?}", res);
}
