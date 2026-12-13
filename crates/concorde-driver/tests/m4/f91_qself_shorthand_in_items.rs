// `<P>::Name` in an item's type, a qualified path without a trait whose self type is a type parameter or `Self`
// (zerovec's `impl<A: AsULE, B: AsULE> AsULE for (A, B) { type ULE = Tuple2ULE<<A>::ULE, <B>::ULE>; }`, written so by
// a macro whose `$t:ty` cannot be followed by `::ULE`): the header lowering left it an error type ("layout of
// ZeroSlice<(..)>: error type"). It is the projection through the bound that has the item, as `P::Name` is.
trait AsULE {
    type ULE: Copy + std::fmt::Debug;
    fn to(self) -> Self::ULE;
}
trait Named: AsULE {
    fn name(u: <Self>::ULE) -> String;
}
#[derive(Clone, Copy, Debug)]
struct Pair<A, B>(A, B);
impl AsULE for u8 {
    type ULE = [u8; 1];
    fn to(self) -> [u8; 1] {
        [self]
    }
}
impl AsULE for u16 {
    type ULE = [u8; 2];
    fn to(self) -> [u8; 2] {
        self.to_le_bytes()
    }
}
impl Named for u16 {
    fn name(u: [u8; 2]) -> String {
        format!("u16{:?}", u)
    }
}
macro_rules! tuple {
    ($($t:ident $i:tt),+) => {
        impl<$($t: AsULE),+> AsULE for ($($t),+) {
            type ULE = Pair<$(<$t>::ULE),+>;
            fn to(self) -> Self::ULE {
                Pair($(self.$i.to()),+)
            }
        }
    };
}
tuple!(A 0, B 1);
struct Slice<T: AsULE>(Vec<T::ULE>);
fn first<T: Named>(v: &[<T>::ULE]) -> String {
    T::name(v[0])
}
fn main() {
    let x = (3u8, 0x102u16).to();
    println!("{:?} {}", x, std::mem::size_of::<<(u8, u16) as AsULE>::ULE>());
    let s: Slice<(u8, u16)> = Slice(vec![x, (1u8, 2u16).to()]);
    println!("{:?}", s.0);
    println!("{}", first::<u16>(&[7u16.to(), 9u16.to()]));
}
