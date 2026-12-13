//@ edition: 2021
// A block whose `let` initializer diverges (`return` among its operands) has type `!`: an `async fn` / `async`
// block ending in one returns the `return`'s value (issue 93161).
#![feature(never_type)]
use std::future::Future;
use std::pin::pin;
use std::task::{Context, Poll, Waker};
fn block_on<F: Future>(f: F) -> F::Output {
    let mut f = pin!(f);
    let mut cx = Context::from_waker(Waker::noop());
    loop { if let Poll::Ready(v) = f.as_mut().poll(&mut cx) { return v; } }
}
async fn partial_init(x: u32) -> u32 {
    #[allow(unreachable_code)]
    let _x: (String, !) = (String::new(), return async { x + x }.await);
}
async fn p2(x: u32) -> u32 {
    let _x: (u32, !) = (5, return x + 1);
}
async fn p3(x: u32) -> u32 {
    let _x = (String::new(), return async { x * 3 }.await);
}
fn p4(x: u32) -> u32 {
    let _x: (String, !) = (String::new(), return x + 2);
}
async fn includes_never(crash: bool, x: u32) -> u32 {
    let result = async { x * x }.await;
    if !crash {
        return result;
    }
    result
}
fn main() {
    println!("{}", block_on(partial_init(4)));
    println!("{}", block_on(p2(4)));
    println!("{}", block_on(p3(4)));
    println!("{}", p4(4));
    println!("{}", block_on(includes_never(false, 4)));
    let x = 4u32;
    println!("{}", block_on(async move { let _y: u32 = return x + 1; }));
    let c = || -> u32 { let _y: u32 = return x + 2; };
    println!("{}", c());
}
