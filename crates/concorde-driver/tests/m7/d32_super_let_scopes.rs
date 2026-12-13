//@ editions: 2021 2024
// `super let` (and `pin!`, which is one) in a block no `let` extends: its initializer is not an extending expression
// nor a temporary scope, so its temporaries and its binding are the statement's around the block (the binding first),
// or the block's when the block is a terminating scope (a branch, a loop body, an arm); in a block a `let` extends,
// they live to the end of that `let`'s scope, also when its pattern is not a plain name (rustc 1.99, #145784).
#![feature(super_let)]
#![allow(unused_braces, unused_must_use)]
use std::cell::RefCell;
use std::pin::pin;

struct Log(RefCell<Vec<u64>>);
struct D<'a>(&'a Log, u64);
impl Log {
    fn d(&self, n: u64) -> D<'_> {
        D(self, n)
    }
}
impl Drop for D<'_> {
    fn drop(&mut self) {
        self.0.0.borrow_mut().push(self.1);
    }
}
fn run(name: &str, f: impl Fn(&Log)) {
    let o = Log(RefCell::new(Vec::new()));
    f(&o);
    println!("{name}: {:?}", o.0.into_inner());
}
fn id<T>(x: T) -> T {
    x
}
fn take<T>(_: D<'_>, x: T) -> T {
    x
}

fn main() {
    run("pin of a block in a tuple", |o| {
        (pin!({ &o.d(3) as *const D<'_> }), drop(o.d(1)));
        drop(o.d(2));
    });
    run("nested pin", |o| {
        (pin!((pin!({ &o.d(3) as *const D<'_> }), drop(o.d(1)))), drop(o.d(2)));
    });
    run("pin extended by a let", |o| {
        let _ = pin!({ &o.d(2) as *const D<'_> });
        drop(o.d(1));
    });
    run("nested super lets", |o| {
        (
            {
                super let _ = {
                    super let _ = { &o.d(4) as *const D<'_> };
                    drop(o.d(1))
                };
                drop(o.d(2))
            },
            drop(o.d(3)),
        );
    });
    run("super let _ extended", |o| {
        let _ = { super let _ = { &o.d(2) as *const D<'_> }; };
        drop(o.d(1));
    });
    run("argument", |o| {
        let _v = take(o.d(1), { super let v = &&raw const *&o.d(2); v });
        drop(o.d(3));
    });
    run("if branch", |o| {
        let c = id(true);
        if c {
            super let _x = o.d(1);
            drop(o.d(2));
        }
        drop(o.d(3));
    });
    run("tail temporaries", |o| {
        id(({ super let _x = o.d(1); id(&o.d(2)).1 }, drop(o.d(3))));
        drop(o.d(4));
    });
    run("initializer temporaries", |o| {
        id(({ super let _x = (o.d(1), id(&o.d(2)).1); drop(o.d(3)) }, drop(o.d(4))));
        drop(o.d(5));
    });
    run("loop body", |o| {
        for i in 0..2 {
            super let _x = o.d(10 + i);
            drop(o.d(20 + i));
        }
        drop(o.d(3));
    });
    run("let with a tuple pattern", |o| {
        let (_a, _b) = { super let x = (o.d(3), &o.d(2)); (&x as *const _, 0) };
        drop(o.d(1));
    });
}
