use num_traits::{Bounded, CheckedAdd, Float, FromPrimitive, Num, One, PrimInt, ToPrimitive, Zero, Signed, Pow};

fn sum_all<T: Num + Copy>(xs: &[T]) -> T {
    xs.iter().fold(T::zero(), |a, &b| a + b)
}

fn describe<T: PrimInt + std::fmt::Display>(x: T) -> String {
    format!("{} ones={} lz={} tz={} swap={}", x, x.count_ones(), x.leading_zeros(), x.trailing_zeros(), x.swap_bytes())
}

fn main() {
    println!("{} {}", sum_all(&[1, 2, 3, 4]), sum_all(&[0.5f64, 0.25]));
    println!("{}", describe(0b1011_0000u8));
    println!("{}", describe(-12345i32));
    println!("{:?} {:?}", CheckedAdd::checked_add(&250u8, &10), CheckedAdd::checked_add(&250u8, &5));
    println!("{} {}", i16::max_value(), <u64 as Bounded>::min_value());
    println!("{:?} {:?}", u8::from_i32(300), i64::from_f64(-2.75));
    println!("{:?} {:?}", 3.99f64.to_u8(), (-1i32).to_u32());
    println!("{} {} {}", Float::sqrt(2.0f64), Float::powi(1.5f32, 3), Float::mul_add(2.0f64, 3.0, 4.0));
    println!("{} {}", <f64 as Float>::nan().is_nan(), Float::max(1.0f64, f64::NAN));
    println!("{} {}", Signed::abs(&-7i64), Signed::signum(&-0.0f64));
    println!("{} {}", Pow::pow(3u32, 4u32), num_traits::pow(2i64, 10));
    println!("{} {}", i32::zero().is_zero(), u8::one());
    println!("{:?}", <i32 as Num>::from_str_radix("-ff", 16));
    println!("{}", num_traits::clamp(15, 0, 10));
    println!("{:?}", 1.0f64.total_cmp(&f64::NAN));
}
