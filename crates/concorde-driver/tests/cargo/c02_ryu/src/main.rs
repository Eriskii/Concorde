fn main() {
    let mut b = ryu::Buffer::new();
    for x in [0.0f64, -0.0, 1.0, 0.1, 1.5e300, -2.5e-300, f64::MAX, f64::MIN_POSITIVE, 123456.789, f64::NAN, f64::INFINITY] {
        println!("{}", b.format(x));
    }
    for x in [0.3f32, 1e10, -7.25, f32::EPSILON] {
        println!("{}", b.format(x));
    }
    let mut sum = 0.0f64;
    for i in 1..=50 {
        sum += 1.0 / i as f64;
        if i % 10 == 0 {
            println!("{} {}", i, b.format_finite(sum));
        }
    }
}
