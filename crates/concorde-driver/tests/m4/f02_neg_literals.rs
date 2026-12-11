// `-<integer literal>` is one negative constant (rustc folds it): no overflow check for the type's minimum.
#![allow(overflowing_literals)]
fn main() {
    let a = -2147483648i32;
    let b = -128i8;
    let c = -9223372036854775808i64;
    let d = -(128i8);
    let e = -170141183460469231731687303715884105728i128;
    let f: i16 = -32768;
    let g = -(-5i32);
    println!("{a} {b} {c} {d} {e} {f} {g}");
    match 5i8 {
        -128 => println!("min"),
        _ => println!("other"),
    }
    let x = 7i32;
    println!("{}", -x);
}
