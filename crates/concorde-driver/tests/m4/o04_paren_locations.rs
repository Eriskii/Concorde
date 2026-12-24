// A panic in a parenthesized expression is reported at the outermost parenthesis.
use std::hint::black_box as bb;
use std::panic::{Location, catch_unwind, set_hook};

#[track_caller]
fn here() -> u32 {
    let l = Location::caller();
    println!("  from {}:{}", l.line(), l.column());
    1
}

fn main() {
    set_hook(Box::new(|i| println!("  at {}:{}", i.location().unwrap().line(), i.location().unwrap().column())));
    let (a, z, v) = (bb(5i32), bb(0i32), bb(vec![1, 2, 3]));
    let _ = catch_unwind(|| a / z);
    let _ = catch_unwind(|| (a / z) + 1);
    let _ = catch_unwind(|| ((a % z)));
    let _ = catch_unwind(|| 1 + (a + (z + a) / z));
    let _ = catch_unwind(|| (v[a as usize]));
    let _ = catch_unwind(|| (v)[(a as usize)]);
    let _ = catch_unwind(|| (v[..][(a as usize) + 1]) + 1);
    let _ = catch_unwind(|| (v.get(9).unwrap()) + 1);
    println!("{} {} {}", here(), (here()), ((here)()));
}
