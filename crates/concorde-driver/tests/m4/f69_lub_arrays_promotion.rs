// - Array elements that are fn items or closures take their least upper bound, a fn pointer, as an `if`'s arms do
//   (`[add, sub]` was `[{sub}; 2]`: both elements called `sub`, tests/ui `closure_no_cap_coerce_many_run_pass.rs`).
// - A constant scrutinee a `let` borrows (`let [_, ref x @ .., _] = [N(1), ..];`) is promoted; in a const initializer
//   the value is the const's memory (it read back zeros from the evaluation's frame,
//   `subslice-patterns-const-eval.rs`).
// - A pointer or fn cast to an integer is never promoted (`&(square as usize)` gave the const evaluator's fake
//   address, `mir/mir_coercions.rs`).
// - `Zero::ZERO` as a pattern: a trait const of type `Self` has the scrutinee's type (`issue-73431.rs`).
// - A struct update in a closure that captured the base only field by field (`S { a, ..s }` captures `s.b`,
//   `2229_closure_analysis/run_pass/fru_syntax.rs`).
// - `dyn PointeeSized + Send` is `dyn Send` (`dyn-compatibility/pointeesized.rs`).
#![feature(sized_hierarchy)]
#![allow(dead_code, function_casts_as_integer)]

use std::marker::PointeeSized;

fn add(a: i32, b: i32) -> i32 {
    a + b
}

fn sub(a: i32, b: i32) -> i32 {
    a - b
}

fn square(a: u32) -> u32 {
    a * a
}

#[derive(PartialEq, Debug, Clone)]
struct N(u8);

const C: &'static [N; 2] = {
    let [_, ref x @ .., _] = [N(1), N(2), N(3), N(4)];
    x
};

const fn ce() -> &'static [N; 2] {
    let [_, ref x @ .., _] = [N(5), N(6), N(7), N(8)];
    x
}

static S: &'static [N; 2] = ce();

fn rt() -> &'static N {
    let [.., ref last] = [N(9), N(10)];
    last
}

trait Zero {
    const ZERO: Self;
}

impl Zero for usize {
    const ZERO: Self = 0;
}

#[derive(Debug, PartialEq, Eq)]
struct Wrapper<T>(T);

impl<T: Zero> Zero for Wrapper<T> {
    const ZERO: Self = Wrapper(T::ZERO);
}

fn is_zero(x: Wrapper<usize>) -> bool {
    match x {
        Zero::ZERO => true,
        _ => false,
    }
}

#[derive(Clone, Debug)]
struct Pair {
    a: String,
    b: String,
}

fn main() {
    let f = [add, sub];
    println!("{} {}", f[0](5, 5), f[1](5, 5));
    let g = [add, |a, b| (a - b) as i32, sub];
    println!("{} {} {}", g[0](7, 2), g[1](7, 2), g[2](2, 7));
    let c1 = |a: i32| a * 2;
    let c2 = |a: i32| a + 100;
    let h = [c1, c2];
    println!("{} {}", h[0](3), h[1](3));

    println!("{:?} {:?} {:?} {:?}", C, S, ce(), rt());

    let p = square as usize;
    assert_eq!(p, square as usize);
    let fp: fn(u32) -> u32 = square;
    assert_eq!(fp as usize, square as usize);
    println!("fn addresses agree");

    println!("{} {}", is_zero(Wrapper(0)), is_zero(Wrapper(42)));

    let s = Pair { a: "a".to_string(), b: "b".to_string() };
    let t = (String::from("t"), s.clone());
    let c = || {
        let s2 = Pair { a: format!("new a"), ..s };
        let s3 = Pair { a: format!("new t"), ..t.1 };
        println!("{} {} / {} {} / {}", s2.a, s2.b, s3.a, s3.b, t.0);
    };
    c();

    let same = std::any::TypeId::of::<dyn Send>() == std::any::TypeId::of::<dyn PointeeSized + Send>();
    println!("same type: {same}");
}
