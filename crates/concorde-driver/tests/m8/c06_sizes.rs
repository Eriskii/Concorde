// Sizes of coroutines and futures as rustc lays them out (`size_of_val`): locals live across a suspension point are
// saved, the others are not; locals of different suspension points overlap unless their storage conflicts; drop flags
// are saved where rustc's drop elaboration keeps them; the tag is the smallest integer that holds the states; an
// `async fn`'s arguments have room as upvars and as locals of the body; coroutines have no niche. The values still flow
// through the bodies (printed) to show the saved locals hold them.
//@ edition: 2021
#![feature(coroutines, coroutine_trait, stmt_expr_attributes)]

use std::future::Future;
use std::mem::size_of_val;
use std::ops::{Coroutine, CoroutineState};
use std::pin::Pin;
use std::task::{Context, Poll, Waker};

struct D(u64);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop D({})", self.0);
    }
}

struct Big([u8; 256]);
impl Drop for Big {
    fn drop(&mut self) {}
}

async fn ready() {}

async fn param_after(x: u64) -> u64 {
    ready().await;
    x
}

async fn drop_param(x: D) {
    ready().await;
    drop(x);
}

async fn vec_local() -> usize {
    let v = vec![1u8, 2, 3];
    ready().await;
    v.len()
}

async fn two_locals() -> u64 {
    let a = 1u8;
    let b = 2u64;
    ready().await;
    a as u64 + b
}

async fn borrowed() -> usize {
    let s = String::from("hi");
    let r = &s;
    ready().await;
    r.len()
}

async fn moved_before() {
    let x = Big([0; 256]);
    x.await_ish();
    ready().await;
}

impl Big {
    fn await_ish(self) {}
}

async fn sequential() -> u32 {
    let mut n = 0;
    {
        let a = Big([1; 256]);
        ready().await;
        n += a.0[0] as u32;
    }
    {
        let b = Big([2; 256]);
        ready().await;
        n += b.0[0] as u32;
    }
    n
}

fn run<F: Future>(f: F) -> F::Output {
    let mut f = std::pin::pin!(f);
    let mut cx = Context::from_waker(Waker::noop());
    loop {
        if let Poll::Ready(v) = f.as_mut().poll(&mut cx) {
            return v;
        }
    }
}

fn drive<C: Coroutine<(), Yield = u32, Return = ()> + Unpin>(mut c: C) {
    loop {
        match Pin::new(&mut c).resume(()) {
            CoroutineState::Yielded(v) => print!("{v} "),
            CoroutineState::Complete(()) => break,
        }
    }
    println!();
}

fn main() {
    // Locals of different suspension points that are live together (a is read when b is made): no overlap.
    let g1 = #[coroutine]
    || {
        let a = 5u32;
        yield a;
        let b = a + 1;
        yield b;
    };
    // Each block's local is live at its own point only: they overlap.
    let g2 = #[coroutine]
    || {
        {
            let w = 4u32;
            yield w;
        }
        {
            let x = 5u32;
            yield x;
        }
        {
            let y = 6u32;
            yield y;
        }
    };
    // Nothing is live across the yield (the resume argument is not saved).
    let g3 = #[coroutine]
    |mut x: usize| loop {
        drop(x);
        x = yield;
    };
    let cap = 7u8;
    let g4 = #[coroutine]
    move || {
        yield cap as u32;
    };
    println!("g1 {} g2 {} g3 {} g4 {}", size_of_val(&g1), size_of_val(&g2), size_of_val(&g3), size_of_val(&g4));
    println!("Some(g4) {}", size_of_val(&Some(#[coroutine] move || yield cap as u32)));
    drive(g1);
    drive(g2);
    drive(g4);
    let mut g3 = g3;
    for i in 0..3 {
        let _ = Pin::new(&mut g3).resume(i);
    }
    println!(
        "ready {} param_after {} drop_param {} vec_local {} two_locals {} borrowed {} moved_before {} sequential {}",
        size_of_val(&ready()),
        size_of_val(&param_after(1)),
        size_of_val(&drop_param(D(9))),
        size_of_val(&vec_local()),
        size_of_val(&two_locals()),
        size_of_val(&borrowed()),
        size_of_val(&moved_before()),
        size_of_val(&sequential()),
    );
    println!("{}", run(param_after(41)));
    run(drop_param(D(2)));
    println!("{} {} {}", run(vec_local()), run(two_locals()), run(borrowed()));
    run(moved_before());
    println!("{}", run(sequential()));
}
