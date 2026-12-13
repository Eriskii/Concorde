// `assert!` under `#![feature(generic_assert)]` (tests/ui `macros/rfc-2011-nicer-assert-messages`): the message
// names the condition's single-segment paths with their values ("With captures:"), copied when `Copy + Debug`
// (`core::asserting`'s autoref specialization, which the checker's probe must not decide before the receiver is
// known: TYPES.md rule 640), `N/A` otherwise; callees, method receivers, field bases, closures, blocks and macro
// arguments are not captured. The condition is printed as rustc's AST printer does (`-a`, `&a`, `|x: i32|`,
// `S { x: a, ..p }`, `Vec::<u8>`). Failed before with the plain "assertion failed: .." message.
#![feature(generic_assert)]

use std::panic::catch_unwind;

#[derive(Clone, Copy, PartialEq, Debug, Default)]
struct P {
    x: i32,
    y: i32,
}

struct NoDebug(i32);

fn f(a: i32) -> i32 {
    a + 1
}

fn run(name: &str, g: impl FnOnce() + std::panic::UnwindSafe) {
    match catch_unwind(g) {
        Ok(()) => println!("{name}: ok"),
        Err(e) => {
            let msg = e.downcast_ref::<String>().cloned().or(e.downcast_ref::<&str>().map(|s| s.to_string()));
            println!("{name}: {:?}", msg);
        }
    }
}

fn main() {
    std::panic::set_hook(Box::new(|_| {}));
    let a: i32 = 1;
    let b: i32 = 2;
    let s = String::from("hi");
    let v = vec![1u8, 2, 3];
    let p = P { x: 1, y: 2 };
    let nd = NoDebug(3);
    let o: Option<i32> = None;
    run("eq", || assert!(a == b));
    run("add", || assert!(a + b == 4));
    run("call", || assert!(f(a) == b + 5));
    run("method", || assert!(s.len() == a as usize));
    run("field", || assert!(p.x == 5));
    run("index", || assert!(v[a as usize] == 9));
    run("not", || assert!(!(a < b)));
    run("bool", || {
        let t = false;
        assert!(t)
    });
    run("nodebug", || assert!(nd.0 == a));
    run("macro", || assert!(matches!(nd, NoDebug(9)) || a > b));
    run("struct", || assert!(P { x: a, y: b } == p && b == 7));
    run("dup", || assert!(a + a == 3));
    run("string", || assert!(s == "ho"));
    run("block", || assert!({ a } == 2));
    run("neg", || assert!(-a == 1));
    run("ref", || assert!(&a == &b));
    run("closure", || assert!((|x: i32| x + b)(a) == 0));
    run("range", || assert!((a..b).contains(&5)));
    run("pass", || assert!(a < b));
    run("iflet", || assert!(if let Some(q) = Some(a) { q == 5 } else { false }));
    run("tuple", || assert!((a, b) == (1, 3)));
    run("array", || assert!([a, b] == [1, 5]));
    run("shorthand", || {
        let x = 4;
        let y = 5;
        assert!(P { x, y } == p)
    });
    run("base", || assert!(P { x: 1, ..p } == P::default()));
    run("turbofish", || assert!(Vec::<u8>::new().len() == 1));
    run("qualified", || assert!(<i32 as Default>::default() == a));
    run("joint", || assert!(a==-1));
    run("option", || assert!(o.map(|x| x + 1).unwrap_or(0) > 3));
    run("braces", || assert!({ a + 1 } == 7, "custom {} message", a));
}
