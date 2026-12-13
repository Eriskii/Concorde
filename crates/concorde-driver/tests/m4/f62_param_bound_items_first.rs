// On a type parameter, the items and methods of its where-clauses come before the traits in scope that a blanket
// impl gives it: `T::from(32u8)` with `T: PrimInt` is `NumCast::from` (num-bigint's `biguint_shl`), not the prelude's
// `From::from`, whose `T` has no `.unwrap()`.
pub trait ToPrimitive {
    fn to_u64(&self) -> Option<u64>;
    fn to_u8(&self) -> Option<u8> { self.to_u64().map(|x| x as u8) }
}
pub trait NumCast: Sized + ToPrimitive {
    fn from<T: ToPrimitive>(n: T) -> Option<Self>;
}
pub trait Num: PartialEq + Sized {}
pub trait PrimInt: Sized + Copy + Num + NumCast + PartialOrd + std::ops::Div<Output = Self> + std::ops::Rem<Output = Self> {}

impl ToPrimitive for u8 { fn to_u64(&self) -> Option<u64> { Some(*self as u64) } }
impl ToPrimitive for u32 { fn to_u64(&self) -> Option<u64> { Some(*self as u64) } }
impl NumCast for u32 { fn from<T: ToPrimitive>(n: T) -> Option<u32> { n.to_u64().map(|x| x as u32) } }
impl Num for u32 {}
impl PrimInt for u32 {}

fn shl<T: PrimInt>(shift: T) -> (u64, u8) {
    let bits = T::from(32u8).unwrap();
    let digits = (shift / bits).to_u64().expect("overflow");
    let s = (shift % bits).to_u8().unwrap();
    (digits, s)
}

fn main() {
    println!("{:?}", shl(70u32));
}
