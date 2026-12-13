// An impl whose self type is an array with a const item as its length (blake3's `impl From<Hash> for [u8; OUT_LEN]`,
// `fn from(hash: Hash) -> Self`): the header lowering left the length an error const, so the impl took no part in
// selection ("associated item not found") and `Self` in its signatures had no layout.
pub const N: usize = 4;
const M: usize = N * 2;
mod consts {
    pub const K: usize = 3;
}
use consts::K;

pub struct H([u8; N]);

impl From<H> for [u8; N] {
    fn from(h: H) -> Self {
        h.0
    }
}

impl From<[u8; N]> for H {
    fn from(b: [u8; N]) -> Self {
        H(b)
    }
}

trait Conv<T> {
    fn conv(t: T) -> Self;
    fn total(&self) -> u32;
}

impl Conv<u8> for [u16; M] {
    fn conv(t: u8) -> Self {
        [t as u16; M]
    }
    fn total(&self) -> u32 {
        self.iter().map(|&x| x as u32).sum()
    }
}

impl Conv<char> for [char; K] {
    fn conv(t: char) -> [char; K] {
        [t; K]
    }
    fn total(&self) -> u32 {
        self.iter().map(|&c| c as u32).sum()
    }
}

fn main() {
    let a: [u8; N] = H([1, 2, 3, 4]).into();
    let h: H = [5; N].into();
    println!("{:?} {:?}", a, h.0);
    let w = <[u16; M]>::conv(7);
    println!("{:?} {}", w, w.total());
    let c: [char; K] = Conv::conv('x');
    println!("{:?} {}", c, c.total());
}
