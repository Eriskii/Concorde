// docs/SIZING.md "int loop": integer arithmetic in loops, printed with println!.
fn collatz(mut n: u64) -> u32 {
    let mut steps = 0;
    while n != 1 {
        n = if n % 2 == 0 { n / 2 } else { 3 * n + 1 };
        steps += 1;
    }
    steps
}

fn main() {
    let mut sum: u64 = 0;
    for i in 1..=1000u64 {
        sum += i * i % 7;
    }
    println!("sum {}", sum);
    let mut best = (0, 0);
    for n in 1..10_000u64 {
        let s = collatz(n);
        if s > best.1 {
            best = (n, s);
        }
    }
    println!("collatz {} {}", best.0, best.1);
    let mut fib = (0u128, 1u128);
    for _ in 0..150 {
        fib = (fib.1, fib.0 + fib.1);
    }
    println!("fib150 {}", fib.0);
    let x: i32 = -17;
    println!("{} {} {} {}", x / 5, x % 5, x.rem_euclid(5), (x as u8));
}
