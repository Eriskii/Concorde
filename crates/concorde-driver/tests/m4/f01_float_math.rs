// Float `%` (C's fmod) and the float intrinsics without a fallback body (sqrt, powi, fma, floor, ceil, trunc,
// round, round_ties_even), as libSystem calls.
fn main() {
    let (a, b) = (7.5f64, 2.0f64);
    println!("{} {} {}", a % b, -a % b, a % -b);
    let (c, d) = (7.5f32, 2.0f32);
    println!("{} {}", c % d, (-c) % d);
    let x = 2.0f64;
    println!("{} {} {}", x.sqrt(), x.powi(10), x.powi(-2));
    println!("{} {}", 9.0f32.sqrt(), 3.0f32.powi(3));
    println!("{}", 2.0f64.mul_add(3.0, 1.0));
    for v in [2.5f64, -2.5, 3.5, -0.4, 1.9999] {
        println!("{v}: {} {} {} {} {}", v.floor(), v.ceil(), v.trunc(), v.round(), v.round_ties_even());
    }
    for v in [2.5f32, -1.5, 0.5] {
        println!("{v}: {} {} {} {} {}", v.floor(), v.ceil(), v.trunc(), v.round(), v.round_ties_even());
    }
    println!("{}", (1.0f64 / 3.0) % 0.1);
}
