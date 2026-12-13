// `impl<A: Arr> Ext<A::Item> for TV<A>`: the trait argument a selection binds is `<[u8; 4] as Arr>::Item`, which is
// normalized (`u8`) before an integer variable meets it (tinyvec's `t.extend([4, 5, 6])` took `[i32; 3]`).
pub trait Arr { type Item: Default; }
impl Arr for [u8; 4] { type Item = u8; }
pub struct TV<A: Arr> { v: Vec<A::Item> }
pub trait Ext<A> { fn ext<T: IntoIterator<Item = A>>(&mut self, iter: T); }
impl<A: Arr> Ext<A::Item> for TV<A> {
    fn ext<I: IntoIterator<Item = A::Item>>(&mut self, iter: I) {
        for x in iter { self.v.push(x); }
    }
}
pub struct TW { v: Vec<u8> }
impl Ext<u8> for TW {
    fn ext<I: IntoIterator<Item = u8>>(&mut self, iter: I) { for x in iter { self.v.push(x); } }
}
fn main() {
    let mut t: TV<[u8; 4]> = TV { v: vec![] };
    t.ext([4, 5, 200]);
    let mut w = TW { v: vec![] };
    w.ext([1, 2]);
    println!("{:?} {:?}", t.v, w.v);
}
