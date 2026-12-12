// A static coroutine borrowing its own locals across yields, moved into a box first; and a panic inside a resumed
// coroutine: it is poisoned, its live locals are dropped, and resuming it again panics.
#![feature(coroutines, coroutine_trait, stmt_expr_attributes)]
use std::ops::{Coroutine, CoroutineState};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::pin::Pin;

struct D(u32);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop D({})", self.0);
    }
}

fn main() {
    let mut g = Box::pin(
        #[coroutine]
        static || {
            let v = vec![1, 2, 3];
            let r = &v;
            for x in r.iter() {
                yield *x * 10;
            }
            let s: String = r.iter().map(|x| x.to_string()).collect();
            s
        },
    );
    loop {
        match g.as_mut().resume(()) {
            CoroutineState::Yielded(v) => println!("yielded {v}"),
            CoroutineState::Complete(s) => {
                println!("complete {s}");
                break;
            }
        }
    }

    let mut p = #[coroutine]
    |n: u32| {
        let _d = D(n);
        let m: u32 = yield n + 1;
        if m == 7 {
            panic!("seven");
        }
        m
    };
    let mut p = Pin::new(&mut p);
    println!("{:?}", p.as_mut().resume(1));
    let r = catch_unwind(AssertUnwindSafe(|| p.as_mut().resume(7)));
    println!("caught: {}", r.is_err());
    let r = catch_unwind(AssertUnwindSafe(|| p.as_mut().resume(8)));
    println!("caught again: {}", r.is_err());
}
