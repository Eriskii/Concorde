// Locals and loop state live across yields; the resume argument is the value of `yield`.
#![feature(coroutines, coroutine_trait, stmt_expr_attributes)]
use std::ops::{Coroutine, CoroutineState};
use std::pin::Pin;

fn main() {
    let base = 10u64;
    let mut g = #[coroutine]
    move |first: u64| {
        let mut total = first + base;
        let mut v = Vec::new();
        for i in 0..4u64 {
            v.push(i * total);
            let got: u64 = yield total;
            total += got;
        }
        v.push(total);
        v
    };
    let mut x = 1;
    loop {
        match Pin::new(&mut g).resume(x) {
            CoroutineState::Yielded(t) => {
                println!("total {t}");
                x += 1;
            }
            CoroutineState::Complete(v) => {
                println!("done {v:?}");
                break;
            }
        }
    }
}
