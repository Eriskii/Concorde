use num::bigint::BigInt;
use num::complex::Complex64;
use num::rational::Ratio;
use num::{BigUint, Integer, One, Signed, ToPrimitive, Zero, pow, Num};

fn main() {
    let f: BigUint = (1..=30u32).map(BigUint::from).product();
    println!("30! = {f}");
    let a = BigInt::from_str_radix("-123456789abcdef", 16).unwrap();
    println!("{a} {} {}", a.abs(), a.to_str_radix(36));
    let (q, r) = a.div_rem(&BigInt::from(1000));
    println!("{q} {r} {}", a.mod_floor(&BigInt::from(1000)));
    println!("{}", pow(BigInt::from(3), 50));
    let x = Ratio::new(6i64, 8);
    let y = Ratio::new(1i64, 3);
    println!("{x} {} {} {} {:?}", x + y, x * y, x / y, (x - y).to_f64());
    println!("{} {}", num::rational::BigRational::from_float(0.375f64).unwrap(), x.recip());
    let br = Ratio::new(BigInt::from(10).pow(20), BigInt::from(3));
    println!("{} {}", br.floor(), br.fract());
    let c = Complex64::new(1.0, 2.0);
    let d = Complex64::new(-0.5, 0.25);
    println!("{} {} {} {:.4}", c + d, c * d, c.conj(), c.norm());
    println!("{:.6}", Complex64::new(0.0, std::f64::consts::PI).exp());
    println!("{} {} {}", 48u32.gcd(&18), 4u32.lcm(&6), BigUint::zero().is_zero() && BigUint::one().is_one());
    println!("{}", num::integer::sqrt(10u64.pow(12) + 7));
}
