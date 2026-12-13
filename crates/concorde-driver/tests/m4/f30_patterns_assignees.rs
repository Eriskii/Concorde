// Lowering gaps found by the sweep: an irrefutable or-pattern in a `let` or a parameter binds the alternative that
// matches (every alternative into one local); `..` in tuple, array and tuple-struct assignees; float range patterns
// (negative bounds, NaN matches nothing); a diverging condition (`if (return) {}`); fat raw pointers compare as
// (address, metadata); `&T` coerces to `*const dyn Tr`.
#![allow(unreachable_code, unused_parens)]
use std::fmt::Debug;

fn let_or(x: Result<u32, u32>) -> u32 {
    let (Ok(y) | Err(y)) = x;
    y
}

fn param_or((Ok(y) | Err(y)): Result<u64, u64>, ((a, Some(_)) | (a, None)): (u8, Option<u8>)) -> u64 {
    y + a as u64
}

struct T3(u8, u8, u8);

fn range(x: f64) -> &'static str {
    match x {
        -1.0..=-0.25 => "low",
        -0.25..0.5 => "mid",
        0.5..=1.0 => "high",
        _ => "out",
    }
}

fn diverge() -> u8 {
    if (return 7) {}
    0
}

fn main() {
    println!("{} {}", let_or(Ok(3)), let_or(Err(5)));
    println!("{} {}", param_or(Ok(30), (1, Some(2))), param_or(Err(40), (2, None)));
    let (mut a, mut b, mut c) = (0, 0, 0);
    (a, .., b) = (1, 2, 3, 4);
    [c, ..] = [9, 8, 7];
    println!("{a} {b} {c}");
    T3(a, .., c) = T3(5, 6, 7);
    println!("{a} {c}");
    for x in [-2.0, -1.0, -0.5, -0.25, 0.0, 0.5, 1.0, f64::NAN] {
        print!("{} ", range(x));
    }
    println!();
    println!("{}", diverge());
    let arr = [1u8, 2, 3, 4];
    let p: Vec<*const [u8]> = vec![&arr[0..0], &arr[0..2], &arr[1..]];
    println!("{} {} {} {}", p[0] < p[1], p[1] < p[2], p[0] == p[0], p[1] >= p[0]);
    let u = (1u8, 2u8);
    let d: [*const dyn Debug; 2] = [&u, &u.1];
    for q in d {
        println!("{:?}", unsafe { &*q });
    }
}
