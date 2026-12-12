// A coroutine that yields and completes, resumed in a loop.
#![feature(coroutines, coroutine_trait, stmt_expr_attributes)]
use std::ops::{Coroutine, CoroutineState};
use std::pin::Pin;

fn main() {
    let mut g = #[coroutine]
    || {
        yield 1;
        yield 2;
        "done"
    };
    loop {
        match Pin::new(&mut g).resume(()) {
            CoroutineState::Yielded(v) => println!("yielded {v}"),
            CoroutineState::Complete(r) => {
                println!("complete {r}");
                break;
            }
        }
    }
}
