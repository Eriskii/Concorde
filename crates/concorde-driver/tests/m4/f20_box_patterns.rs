// `box` patterns (`box_patterns`): matched against a `Box<T>`, the sub-pattern matches the contents, by value or
// by reference, nested, in or-patterns, struct field shorthand and fn parameters. Also fn pointer comparison
// (`FnPtr::addr`, the compiler's impl), `mem::variant_count`, and the discriminant of a non-enum (0).
#![feature(box_patterns, variant_count)]
#![allow(enum_intrinsics_non_enums)]

#[derive(Debug)]
enum Expr {
    Num(i64),
    Add(Box<Expr>, Box<Expr>),
    Neg(Box<Expr>),
}

fn eval(e: &Expr) -> i64 {
    match e {
        Expr::Num(n) => *n,
        Expr::Add(box Expr::Num(0), b) | Expr::Add(b, box Expr::Num(0)) => eval(b),
        Expr::Add(a, b) => eval(a) + eval(b),
        Expr::Neg(box Expr::Neg(box inner)) => eval(inner),
        Expr::Neg(x) => -eval(x),
    }
}

enum E {
    S { boxed: Box<i32> },
}

fn first(box ref x: Box<(u8, String)>) -> u8 {
    x.0
}

fn one() -> i32 {
    1
}
fn two() -> i32 {
    2
}

fn main() {
    let e = Expr::Add(Box::new(Expr::Num(0)), Box::new(Expr::Neg(Box::new(Expr::Neg(Box::new(Expr::Num(7)))))));
    println!("{}", eval(&e));
    let f = Expr::Add(Box::new(Expr::Num(3)), Box::new(Expr::Neg(Box::new(Expr::Num(10)))));
    println!("{}", eval(&f));
    let mut s = E::S { boxed: Box::new(5) };
    match s {
        E::S { box ref mut boxed } => *boxed += 1,
    }
    match s {
        E::S { box boxed } => println!("{boxed}"),
    }
    let b = Box::new(Some(3u8));
    match &b {
        box Some(n) => println!("some {n}"),
        box None => println!("none"),
    }
    println!("{}", first(Box::new((9, String::from("x")))));
    let fs: [fn() -> i32; 2] = [one, two];
    println!("{} {}", fs[0] == one as fn() -> i32, fs[1] == fs[0]);
    println!("{} {}", std::mem::variant_count::<Expr>(), std::mem::variant_count::<Option<u8>>());
    println!("{}", std::mem::discriminant(&5) == std::mem::discriminant(&6));
}
