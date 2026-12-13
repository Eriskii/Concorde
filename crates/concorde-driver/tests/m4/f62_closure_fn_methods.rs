// `Fn*` methods of a closure named as methods or paths (`zero.call_mut(())`, `f.call((x,))`,
// `FnOnce::call_once(c, args)`): the solver answers with the closure's body, a def past the world's, which the
// lowerer took for an ordinary fn ("lowerer panicked: index out of bounds", tests/ui `mir/mir_codegen_calls.rs`,
// `moves/bycopy_untupled.rs`, `unboxed-closures/unboxed-closures-infer-explicit-call-early.rs`).
#![feature(fn_traits, unboxed_closures)]

#[derive(Copy, Clone, Debug)]
struct Thing {
    x: usize,
    y: usize,
    z: usize,
}

struct Noisy(&'static str);

impl Drop for Noisy {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}

fn by_once<F: FnOnce(u32) -> u32>(f: F, x: u32) -> u32 {
    FnOnce::call_once(f, (x,))
}

fn by_mut<F: FnMut(u32) -> u32>(mut f: F) -> u32 {
    f.call_mut((1,)) + FnMut::call_mut(&mut f, (2,))
}

fn main() {
    let mut zero = || 0;
    let x = zero.call_mut(());
    assert_eq!(x, 0);

    // The tuple is copied into the closure's parameter: the caller's stays as it was.
    let value = (Thing { x: 1, y: 2, z: 3 },);
    (|mut thing: Thing| {
        thing.z = 10;
        println!("inside {:?}", thing);
    })
    .call(value);
    println!("after {:?}", value.0);

    let mut count = 0;
    let mut inc = |by: u32| {
        count += by;
        count
    };
    println!("{} {}", inc.call_mut((5,)), inc.call_mut((7,)));
    println!("count {count}");

    // An `Fn` closure called once by value: dropped after the call.
    let n = Noisy("fn closure");
    let f = move |a: u32| {
        let r = &n;
        a + r.0.len() as u32
    };
    println!("once {}", by_once(f, 1));

    // A `FnOnce` closure: its body owns (and drops) the environment.
    let s = Noisy("once closure");
    let g = move |a: u32| {
        let s = s;
        println!("consumed {}", s.0);
        a * 2
    };
    println!("once {}", by_once(g, 21));
    println!("direct {}", FnOnce::call_once(|a: u32| a + 1, (41,)));

    let base = Noisy("mut closure");
    let mut total = 0;
    println!("mut {}", by_mut(move |a| {
        total += a;
        let b = &base;
        total + b.0.len() as u32
    }));
    println!("end");
}
