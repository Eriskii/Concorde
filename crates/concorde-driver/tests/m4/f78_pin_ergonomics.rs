//@ edition: 2024
// pin_ergonomics in bodies (tests/ui `pin-ergonomics/pinned-drop.rs`, `self/arbitrary_self_types_niche_deshadowing
// .rs`): `&pin mut T` / `&pin const T` are `Pin<&mut T>` / `Pin<&T>`, `&pin mut x` borrows `x` pinned, references
// and pinned references coerce into each other (the same pointer), and a `Pin<&mut T>` receiver reaches `fn f(self:
// Pin<&Self>)` by a reborrow after the autorefs (rustc's `ReborrowPin`); a `Drop` impl may give `pin_drop` instead
// of `drop`; `&pin` in a fn's parameter and return types (`prep/pin_sig.rs`). Failed before at the splice
// ("unsupported: pin ergonomics").
#![feature(pin_ergonomics)]
#![allow(incomplete_features)]

use std::cell::RefCell;
use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, Waker};

struct Loud(&'static str);

impl Drop for Loud {
    fn pin_drop(self: Pin<&mut Self>) {
        println!("pin_drop {}", self.0);
    }
}

struct Counter(u32);

impl Counter {
    fn get(self: Pin<&Self>) -> u32 {
        self.0
    }
    fn bump(self: Pin<&mut Self>) {
        self.get_mut().0 += 1;
    }
}

struct Ready(u32);

impl Future for Ready {
    type Output = u32;
    fn poll(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<u32> {
        Poll::Ready(self.0 * 2)
    }
}

fn block_on<F: Future>(mut f: F) -> F::Output {
    let mut cx = Context::from_waker(Waker::noop());
    let mut f = &pin mut f;
    loop {
        if let Poll::Ready(r) = f.as_mut().poll(&mut cx) {
            break r;
        }
    }
}

fn takes_pin(p: Pin<&mut String>) {
    p.get_mut().push('!');
}

fn pin_mut<T: Unpin>(x: &mut T) -> &pin mut T {
    x
}

fn unpin_ref<T: Unpin>(x: &pin const T) -> &T {
    x
}

fn len_of(s: &pin const String, extra: &(&pin mut u8)) -> usize {
    s.len() + **extra as usize
}

fn main() {
    let mut v = vec![1u8];
    let pv = pin_mut(&mut v);
    pv.get_mut().push(2);
    let mut e = 3u8;
    let pe: &pin mut u8 = &mut e;
    let total = len_of(&String::from("abcd"), &pe);
    println!("{:?} {} {}", unpin_ref(&v), total, (|p: &pin mut u8| *p + 1)(&pin mut e));
    let mut s = String::from("a");
    let p: &pin mut String = &mut s;
    takes_pin(p);
    let q: &pin const String = &pin const s;
    let back: &String = q;
    println!("{s} {}", back.len());
    let c = RefCell::new(Vec::new());
    let r: &pin const RefCell<Vec<u8>> = &c;
    r.borrow_mut().push(1);
    let mut n = Counter(5);
    let mut pn = &pin mut n;
    pn.as_mut().bump();
    println!("{} {}", pn.get(), pn.as_ref().get());
    let m: &mut Counter = pn;
    m.0 += 10;
    println!("{} {:?}", n.0, c.borrow());
    println!("{}", block_on(Ready(21)));
    let _a = Loud("a");
    {
        let _b = Loud("b");
    }
    println!("end");
}
