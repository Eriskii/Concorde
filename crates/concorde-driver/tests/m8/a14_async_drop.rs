// Async drop (`async_drop`): in an `async` body a value whose type needs async drop is dropped where it goes out of
// scope by awaiting its async destructor (which replaces `Drop::drop`), then its parts' (the ones that need it awaited,
// the others dropped); in sync code it is dropped synchronously; `async_drop_in_place` runs the same glue. Fields,
// arrays, boxes, generics, a moved-out field (dropped later, synchronously), a nested future.
//@ edition: 2021
#![feature(async_drop)]
#![allow(incomplete_features)]

use std::future::{AsyncDrop, Future, async_drop_in_place};
use std::pin::{Pin, pin};
use std::task::{Context, Poll, Waker};

struct Foo(usize);

impl Drop for Foo {
    fn drop(&mut self) {
        println!("Foo::drop({})", self.0);
    }
}

impl AsyncDrop for Foo {
    async fn drop(self: Pin<&mut Self>) {
        println!("Foo::async drop({})", self.0);
    }
}

struct Plain(usize);

impl Drop for Plain {
    fn drop(&mut self) {
        println!("Plain::drop({})", self.0);
    }
}

#[allow(dead_code)]
struct Complex {
    a: Foo,
    b: Plain,
    c: Foo,
}

async fn fields(base: usize) {
    let _c = Complex { a: Foo(base), b: Plain(base + 1), c: Foo(base + 2) };
    println!("fields body");
}

async fn moved_out(base: usize) -> Foo {
    let c = Complex { a: Foo(base), b: Plain(base + 1), c: Foo(base + 2) };
    c.c
}

async fn array_and_box(base: usize) {
    let _arr = [Foo(base), Foo(base + 1)];
    let _b = Box::new(Foo(base + 2));
    println!("array_and_box body");
}

async fn generic<T>(_t: T, base: usize) {
    let _x = Foo(base);
}

async fn inner(base: usize) {
    let _x = Foo(base);
}

async fn outer(base: usize) {
    let _x = Foo(base);
    inner(base + 1).await;
    println!("outer after inner");
}

fn block_on<F: Future>(f: F) -> F::Output {
    let mut f = pin!(f);
    let mut cx = Context::from_waker(Waker::noop());
    loop {
        if let Poll::Ready(v) = f.as_mut().poll(&mut cx) {
            return v;
        }
    }
}

fn main() {
    {
        let _sync = Foo(1);
    }
    block_on(fields(10));
    let f = block_on(moved_out(20));
    println!("moved out {}", f.0);
    drop(f);
    block_on(array_and_box(30));
    block_on(generic("x", 40));
    block_on(outer(50));
    let mut v = std::mem::ManuallyDrop::new(Foo(60));
    block_on(unsafe { async_drop_in_place(&mut *v) });
    println!("done");
}
