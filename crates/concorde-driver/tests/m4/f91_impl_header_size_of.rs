// Const arguments of impl headers written as `size_of::<T>()` / `align_of::<T>()` of a primitive type and integer
// arithmetic (zerovec's `impl RawBytesULE<{ size_of::<$unsigned>() }>` and `type ULE = RawBytesULE<{ size_of::<$type>()
// }>`): the header lowering left them error consts, which match every length, so the three inherent impls were all
// candidates for `as_unsigned_int` ("layout of {error}" in icu_provider).
use std::mem::size_of;
#[derive(Debug, Clone, Copy)]
#[repr(transparent)]
pub struct RawBytesULE<const N: usize>(pub [u8; N]);
macro_rules! impl_raw {
    ($unsigned:ty, $signed:ty) => {
        impl RawBytesULE<{ size_of::<$unsigned>() }> {
            pub const fn as_unsigned_int(&self) -> $unsigned {
                <$unsigned>::from_le_bytes(self.0)
            }
            pub const fn as_signed_int(&self) -> $signed {
                <$signed>::from_le_bytes(self.0)
            }
        }
    };
}
impl_raw!(u16, i16);
impl_raw!(u32, i32);
impl_raw!(u64, i64);
trait AsULE {
    type ULE;
    fn to_unaligned(self) -> Self::ULE;
    fn from_unaligned(u: Self::ULE) -> Self;
}
macro_rules! impl_as {
    ($t:ty) => {
        impl From<$t> for RawBytesULE<{ core::mem::size_of::<$t>() }> {
            fn from(v: $t) -> Self {
                Self(v.to_le_bytes())
            }
        }
        impl AsULE for $t {
            type ULE = RawBytesULE<{ size_of::<$t>() }>;
            fn to_unaligned(self) -> Self::ULE {
                RawBytesULE(self.to_le_bytes())
            }
            fn from_unaligned(u: Self::ULE) -> Self {
                <$t>::from_le_bytes(u.0)
            }
        }
    };
}
impl_as!(u16);
impl_as!(u32);
impl_as!(u64);
impl_as!(i16);
struct Pair<const A: usize, const B: usize>;
impl Pair<{ 2 * 3 }, { std::mem::align_of::<u128>() }> {
    fn name(&self) -> &'static str {
        "six-sixteen"
    }
}
impl Pair<{ ::core::mem::size_of::<char>() }, 1> {
    fn name(&self) -> &'static str {
        "four-one"
    }
}
fn main() {
    let a = 0x1234u16.to_unaligned();
    println!("{:?} {} {}", a, a.as_unsigned_int(), a.as_signed_int());
    let b: RawBytesULE<4> = 0xdeadbeefu32.into();
    println!("{} {}", b.as_unsigned_int(), u32::from_unaligned(b));
    let c = (-2i16).to_unaligned();
    println!("{} {}", c.as_signed_int(), i16::from_unaligned(c));
    let d = RawBytesULE::<8>(7u64.to_le_bytes());
    println!("{}", d.as_unsigned_int() + u64::from_unaligned(d));
    println!("{} {}", Pair::<6, 16>.name(), Pair::<4, 1>.name());
}
