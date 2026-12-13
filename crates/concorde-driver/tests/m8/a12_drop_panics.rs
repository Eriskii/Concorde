//@ edition: 2021
// Panics in drops, in plain fns and in coroutines (dropped while suspended): the rest of a partially moved value is
// still dropped (rustc's drop ladder), an assignment whose old value's drop panics still assigns the new one (dropped
// by the unwinding), and a by-value `rest @ ..` moves only the elements it covers.
use std::future::Future;
use std::panic;
use std::pin::pin;
use std::task::{Context, Waker};

struct D(u32);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop {}", self.0);
        if self.0 == 99 || self.0 == 3 {
            panic!("boom");
        }
    }
}

fn parts(c: bool) {
    let x;
    x = (D(99), D(2), D(4));
    if c {
        drop(x.1);
    }
}

async fn aparts(c: bool) {
    let x;
    x = (D(99), D(2), D(4));
    std::future::pending::<()>().await;
    if c {
        drop(x.1);
    }
}

fn rest(arg: bool) {
    let arr = [D(0), D(1), D(2), D(3), D(4)];
    if arg {
        let [.., _x, _] = arr;
    } else {
        let [_, _y @ ..] = arr;
    }
    println!("after");
}

async fn arest(arg: bool) {
    let arr = [D(0), D(1), D(2), D(3), D(4)];
    if arg {
        let [.., _x, _] = arr;
    } else {
        let [_, _y @ ..] = arr;
    }
    std::future::pending::<()>().await;
}

fn assign() {
    let mut v = D(99);
    let w = D(5);
    v = w;
    println!("unreachable {}", v.0);
}

struct S(D, D);

fn assign_field() {
    let mut s = S(D(6), D(99));
    s.1 = D(7);
    println!("unreachable {}", s.0.0);
}

async fn aassign() {
    let mut v = D(99);
    let w = D(5);
    v = w;
    println!("unreachable {}", v.0);
}

fn poll_once<F: Future>(f: F) {
    let mut f = pin!(f);
    let _ = f.as_mut().poll(&mut Context::from_waker(Waker::noop()));
}

fn main() {
    panic::set_hook(Box::new(|_| println!("panicked")));
    for c in [false, true] {
        println!("-- parts {c}");
        let _ = panic::catch_unwind(|| parts(c));
        let _ = panic::catch_unwind(|| poll_once(aparts(c)));
        println!("-- rest {c}");
        let _ = panic::catch_unwind(|| rest(c));
        let _ = panic::catch_unwind(|| poll_once(arest(c)));
    }
    println!("-- assign");
    let _ = panic::catch_unwind(assign);
    let _ = panic::catch_unwind(assign_field);
    let _ = panic::catch_unwind(|| poll_once(aassign()));
}
