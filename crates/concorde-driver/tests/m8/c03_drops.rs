// Drops of a coroutine in each state: unresumed (its captures), suspended (the locals live there), returned; and the
// drop order of locals across suspend points.
#![feature(coroutines, coroutine_trait, stmt_expr_attributes)]
use std::ops::{Coroutine, CoroutineState};
use std::pin::Pin;

struct D(&'static str);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}

fn make(tag: &'static str) -> impl Coroutine<Yield = u32, Return = &'static str> {
    let cap = D(tag);
    #[coroutine]
    move || {
        let _keep = &cap;
        let a = D("a");
        yield 1;
        {
            let b = D("b");
            yield 2;
            drop(b);
        }
        let c = D("c");
        yield 3;
        drop(a);
        let _ = c;
        "end"
    }
}

fn run(steps: usize, tag: &'static str) {
    println!("-- {tag}: {steps} resumes");
    let mut g = make(tag);
    for _ in 0..steps {
        match unsafe { Pin::new_unchecked(&mut g) }.resume(()) {
            CoroutineState::Yielded(v) => println!("yielded {v}"),
            CoroutineState::Complete(r) => println!("complete {r}"),
        }
    }
    println!("dropping");
}

fn main() {
    for (n, t) in [(0, "unresumed"), (1, "first"), (2, "second"), (3, "third"), (4, "done")] {
        run(n, t);
    }
}
