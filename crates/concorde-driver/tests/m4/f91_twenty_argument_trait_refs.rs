// Trait refs of 20 arguments in associated type paths and projection bounds, the 20th argument picking the impl, and
// `Self::Name` in traits of 20 and 9 parameters: the header kernels kept 16 arguments of such a ref (arrays of 16,
// the rest lost without a word), and a `Self::Name` row had no room for a trait's identity list of more than 8
// ("lowering tables still overflow after 4 retries"). `concorde-ty` `tests/shorthand.rs` checks the kernels against
// their CPU twin.
pub trait Big<A0, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14, A15, A16, A17, A18, A19> {
    type Name: std::fmt::Debug + Default;
    type G<X: std::fmt::Debug>: std::fmt::Debug;
    fn g(&self) -> Self::G<u64>;
    fn name(&self) -> Self::Name { Default::default() }
}
pub trait Sub<A0, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14, A15, A16, A17, A18, A19>: Big<A0, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14, A15, A16, A17, A18, A19> {}
pub struct S;
#[derive(Debug, Default)]
pub struct Tag16(u16);
#[derive(Debug, Default)]
pub struct Tag32(u32);
impl Big<u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u16> for S {
    type Name = Tag16;
    type G<X: std::fmt::Debug> = (X, u16);
    fn g(&self) -> Self::G<u64> { (7, 16) }
}
impl Big<u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u32> for S {
    type Name = Tag32;
    type G<X: std::fmt::Debug> = (X, u32);
    fn g(&self) -> Self::G<u64> { (7, 32) }
}
impl Sub<u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u16> for S {}
impl Sub<u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u32> for S {}
fn m1<T: Big<P0, P1, P2, P3, P4, P5, P6, P7, P8, P9, P10, P11, P12, P13, P14, P15, P16, P17, P18, P19>, P0, P1, P2, P3, P4, P5, P6, P7, P8, P9, P10, P11, P12, P13, P14, P15, P16, P17, P18, P19>(t: &T) -> <T as Big<P0, P1, P2, P3, P4, P5, P6, P7, P8, P9, P10, P11, P12, P13, P14, P15, P16, P17, P18, P19>>::Name { t.name() }
fn m3<T: Big<P0, P1, P2, P3, P4, P5, P6, P7, P8, P9, P10, P11, P12, P13, P14, P15, P16, P17, P18, P19>, P0, P1, P2, P3, P4, P5, P6, P7, P8, P9, P10, P11, P12, P13, P14, P15, P16, P17, P18, P19>(t: &T) -> T::Name { t.name() }
fn m3h<T: Sub<P0, P1, P2, P3, P4, P5, P6, P7, P8, P9, P10, P11, P12, P13, P14, P15, P16, P17, P18, P19>, P0, P1, P2, P3, P4, P5, P6, P7, P8, P9, P10, P11, P12, P13, P14, P15, P16, P17, P18, P19>(t: &T) -> T::Name { t.name() }
fn proj<T: Big<P0, P1, P2, P3, P4, P5, P6, P7, P8, P9, P10, P11, P12, P13, P14, P15, P16, P17, P18, P19, Name = Tag32>, P0, P1, P2, P3, P4, P5, P6, P7, P8, P9, P10, P11, P12, P13, P14, P15, P16, P17, P18, P19>(t: &T) -> Tag32 { t.name() }
fn projh<T: Sub<P0, P1, P2, P3, P4, P5, P6, P7, P8, P9, P10, P11, P12, P13, P14, P15, P16, P17, P18, P19, Name = Tag16>, P0, P1, P2, P3, P4, P5, P6, P7, P8, P9, P10, P11, P12, P13, P14, P15, P16, P17, P18, P19>(t: &T) -> Tag16 { t.name() }
fn gat<T: Big<P0, P1, P2, P3, P4, P5, P6, P7, P8, P9, P10, P11, P12, P13, P14, P15, P16, P17, P18, P19>, P0, P1, P2, P3, P4, P5, P6, P7, P8, P9, P10, P11, P12, P13, P14, P15, P16, P17, P18, P19>(t: &T) -> T::G<u64> { t.g() }
pub trait Own<A0, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14, A15, A16, A17, A18, A19> {
    type Name: std::fmt::Debug;
    fn own(&self) -> Self::Name;
}
impl Own<u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u32> for S {
    type Name = Tag32;
    fn own(&self) -> Self::Name { Tag32(20) }
}
impl Nine<u8, u8, u8, u8, u8, u8, u8, u8, u8> for S {
    type Name = u32;
    fn get(&self) -> Self::Name {
        9
    }
}
fn main() {
    let s = S;
    println!("{:?} {:?}", m1::<S, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u16>(&s), m1::<S, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u32>(&s));
    println!("{:?} {:?}", m3::<S, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u16>(&s), m3::<S, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u32>(&s));
    println!("{:?} {:?}", m3h::<S, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u16>(&s), m3h::<S, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u32>(&s));
    println!("{:?} {:?}", proj::<S, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u32>(&s), projh::<S, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u16>(&s));
    println!("{:?} {:?}", gat::<S, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u16>(&s), gat::<S, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u32>(&s));
    println!("{:?}", s.own());
    println!("{}", s.get());
}
pub trait Nine<A0, A1, A2, A3, A4, A5, A6, A7, A8> {
    type Name;
    fn get(&self) -> Self::Name;
}
