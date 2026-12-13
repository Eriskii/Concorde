// `do yeet [value]` (yeet_expr) is `return from_yeet(value)` (TYPES.md rule 328): `None` for `Option`, `Err(value.into())`
// for `Result`, `()` without a value.
#![feature(yeet_expr)]

fn always_none() -> Option<String> {
    do yeet;
}

fn check(n: i32) -> Result<i32, String> {
    if n < 0 {
        do yeet "negative";
    }
    Ok(n * 2)
}

fn early(x: u32, y: u32) -> Option<u32> {
    if x == u32::MAX && y > 0 {
        do yeet
    }
    Some(x + y)
}

fn main() {
    println!("{:?}", always_none());
    println!("{:?} {:?}", check(4), check(-1));
    println!("{:?} {:?}", early(1, 2), early(u32::MAX, 1));
}
