// Locals of an async fn that live across an await are kept in the future. References and boxes there may have no value
// yet, or none any more, when the future is polled: that must not be taken for a value of their type.
use std::future::Future;
use std::hint::black_box as bb;
use std::pin::Pin;
use std::task::{Context, Poll, Waker};

struct Yield(u32);
impl Future for Yield {
    type Output = u32;
    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<u32> {
        if self.0 == 0 {
            return Poll::Ready(7);
        }
        self.0 -= 1;
        cx.waker().wake_by_ref();
        Poll::Pending
    }
}

struct Noisy(u32);
impl Drop for Noisy {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}

async fn later(set: bool, x: &u64) -> u64 {
    let r: &u64;
    let b: Box<Noisy>;
    if set {
        r = x;
        b = Box::new(Noisy(1));
        let n = Yield(2).await as u64;
        return *r + b.0 as u64 + n;
    }
    Yield(2).await as u64
}

async fn moved(set: bool) -> u32 {
    let b = Box::new(Noisy(2));
    let c = Box::new(Noisy(3));
    if set {
        drop(b);
    }
    let n = Yield(1).await;
    if set { n } else { n + c.0 }
}

async fn in_a_loop(v: &[u64], stop: u64) -> u64 {
    let mut last: Option<&u64> = None;
    let mut sum = 0;
    for x in v {
        let first;
        if last.is_none() {
            first = Box::new(*x);
            sum += Yield(1).await as u64 + *first;
        } else {
            sum += 100;
        }
        if *x == stop {
            break;
        }
        last = Some(x);
        Yield(1).await;
    }
    sum + last.map_or(1000, |l| *l)
}

async fn boxed(o: Option<Box<u64>>) -> u64 {
    let mut o = o;
    let taken = o.take();
    Yield(1).await;
    let none = o.is_none();
    Yield(1).await;
    match (&taken, &o) {
        (Some(t), None) => **t + none as u64,
        (None, None) => 50 + none as u64,
        _ => 99,
    }
}

async fn pair<'a>(a: &'a u64, get: bool) -> Option<(&'a u64, Box<u64>)> {
    let p = if get { Some((a, Box::new(*a + 1))) } else { None };
    Yield(3).await;
    p
}

fn run<F: Future>(f: F) -> F::Output {
    let mut f = Box::pin(f);
    let mut cx = Context::from_waker(Waker::noop());
    loop {
        if let Poll::Ready(v) = f.as_mut().poll(&mut cx) {
            return v;
        }
    }
}

/// Polled `n` times, then dropped where it is.
fn given_up<F: Future>(f: F, n: u32) {
    let mut f = Box::pin(f);
    let mut cx = Context::from_waker(Waker::noop());
    for _ in 0..n {
        assert!(f.as_mut().poll(&mut cx).is_pending());
    }
}

fn main() {
    let x = 5;
    println!("{} {}", run(later(bb(true), &x)), run(later(bb(false), &x)));
    println!("{}", run(moved(bb(true))));
    println!("{}", run(moved(bb(false))));
    println!("{} {}", run(in_a_loop(bb(&[1, 2, 3]), 3)), run(in_a_loop(bb(&[]), 3)));
    println!("{} {}", run(boxed(bb(Some(Box::new(4))))), run(boxed(bb(None))));
    println!("{:?} {:?}", run(pair(&x, bb(true))), run(pair(&x, bb(false))));
    for n in 0..3 {
        println!("given up after {n}");
        given_up(later(bb(true), &x), n);
        given_up(later(bb(false), &x), n);
        given_up(moved(bb(n > 0)), n.min(1));
        given_up(pair(&x, bb(n == 1)), n);
    }
}
