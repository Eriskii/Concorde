// - A `ref mut` binding of a guarded arm is one variable in the guard and the arm (`&z` the same address; the arm
//   declared a second local, tests/ui `match/match-ref-mut-stability.rs`).
// - Two fns of one name in different blocks of one body, each with closures: the closures have one def path, and
//   the checker looked their defs up by path ("unknown closure", tests/ui `closures/many-closures.rs`).
fn variable_stability() {
    let p;
    match 0 {
        ref mut z if {
            p = &z as *const _;
            true
        } =>
        {
            assert_eq!(p, &z as *const _);
            *z += 1;
            println!("same z {}", z);
        }
        _ => unreachable!(),
    };
}

fn referent_stability() {
    let p;
    let mut v = (1, 2);
    match v {
        (ref mut a, ref b) if {
            p = a as *const i32;
            *b == 2
        } =>
        {
            assert_eq!(p, a as *const _);
            *a += 10;
        }
        _ => unreachable!(),
    }
    println!("{:?}", v);
}

fn main() {
    variable_stability();
    referent_stability();
    {
        fn f() -> u32 {
            let c = |x: u32| x + 1;
            (move || c(1))()
        }
        println!("first {}", f());
    }
    {
        fn f() -> u32 {
            let c = |x: u32| x * 10;
            (move || c(2))()
        }
        println!("second {}", f());
    }
    for i in 0..2 {
        fn g(i: u32) -> String {
            (|| format!("g{i}"))()
        }
        println!("{}", g(i));
    }
    {
        fn g() -> &'static str {
            (|| "other g")()
        }
        println!("{}", g());
    }
}
