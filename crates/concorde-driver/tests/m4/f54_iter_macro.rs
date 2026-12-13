// `iter!` (iter_macro): the closure becomes a coroutine-closure whose call returns a `gen` block running its body
// (it was "builtin macro `iter` is not implemented yet"). A non-`move` closure borrows its captures, so it can be
// called twice; its parameters are moved into the coroutine (a `Copy` one too); a `move` closure's iterator owns the
// captures (it is only `FnOnce`). Drop order of parameters, captures and the body's locals is rustc's.
#![feature(iter_macro, yield_expr)]

use std::iter::iter;

struct D(&'static str);

impl Drop for D {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}

fn run_once<I: Iterator<Item = usize>>(f: impl FnOnce() -> I) -> Vec<usize> {
    f().collect()
}

macro_rules! wrap {
    ($e:expr) => {
        iter!($e)
    };
}

fn main() {
    // No captures, no parameters.
    let it = iter! { || {
        yield 1;
        for x in 5..8 {
            yield x * 2;
        }
    } };
    println!("{:?}", it().collect::<Vec<_>>());

    // A `Copy` parameter is moved in, not borrowed from the closure's frame.
    let p = iter! { |n: u32, m| {
        yield n;
        yield m + n;
    } };
    let mut a = p(3, 4);
    let mut b = p(10, 1);
    println!("{:?} {:?} {:?} {:?}", a.next(), b.next(), a.next(), b.next());

    // A non-`move` closure borrows `s`: two iterators at once.
    let s = "abc".to_string();
    let f = iter! { || {
        for c in s.chars() {
            yield c;
        }
    } };
    let mut i = f();
    let mut j = f();
    println!("{:?} {:?} {:?}", i.next(), j.next(), i.next());
    println!("{}", j.collect::<String>());
    println!("s still here: {s}");

    // A `move` closure: the iterator owns the capture; passed as `FnOnce`.
    let g = {
        let d = D("captured");
        let t = String::from("hello");
        iter! { move || {
            let _keep = &d;
            yield t.len();
            yield 7;
        } }
    };
    println!("{:?}", run_once(g));
    println!("after run_once");

    // Parameters with destructors: moved into the iterator, dropped when it finishes (after its locals).
    let h = iter! { |x: D, y: D| {
        let _local = D("local");
        yield x.0.len();
        yield y.0.len();
    } };
    let mut k = h(D("first"), D("second!"));
    println!("{:?}", k.next());
    println!("{:?}", k.next());
    println!("{:?}", k.next());
    drop(k);

    // Unresumed: the parameters are dropped with the iterator, in order.
    let k2 = h(D("u1"), D("u2"));
    println!("made k2");
    drop(k2);

    // Through a macro's `$e:expr`.
    let w = wrap!(|| {
        yield 42usize;
    });
    println!("{:?}", w().collect::<Vec<_>>());
    println!("end");
}
