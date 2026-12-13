use num_bigint::{BigInt, BigUint};
use num_integer::Integer;
use num_traits::{One, Pow, Zero};

fn main() {
    let mut f = BigUint::one();
    for i in 1..=30u32 {
        f *= i;
    }
    println!("30! = {f}");
    let two = BigUint::from(2u32);
    let p = two.pow(127u32) - BigUint::one();
    println!("{p} {}", p.bits());
    let a: BigInt = "-123456789012345678901234567890".parse().unwrap();
    let b = BigInt::from(987654321i64);
    println!("{} {} {}", &a / &b, &a % &b, a.div_floor(&b));
    println!("{} {:x}", a.gcd(&b), BigUint::from(255u32) << 70);
    println!("{}", (&a * &a).sqrt());
    println!("{:?} {}", BigUint::parse_bytes(b"ff00", 16), BigInt::zero().is_zero());
}
