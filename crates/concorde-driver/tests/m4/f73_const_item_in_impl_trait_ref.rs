// A const item as a trait's const argument in an impl header (`impl Print<L> for Printer` with `const L: usize = 4`):
// the header lowering made it an error, so the default method's instance had no value for `N` ("const parameter has
// no value here"); it is now the const item, evaluated by lowering (tests/ui `const-generics/issue-102124.rs`,
// `issues/issue-70125-1.rs`). A selection through such an impl binds the const variables of the goal (`Wrap::<_>`).

const L: usize = 4;
const K: u8 = 7;

mod consts {
    pub const DEPTH: usize = 9;
}

pub trait Print<const N: usize> {
    fn print(&self) -> usize {
        N
    }
}

pub struct Printer;
impl Print<L> for Printer {}

pub struct Deep;
use consts::DEPTH;
impl Print<DEPTH> for Deep {}
impl Print<L> for Deep {
    fn print(&self) -> usize {
        100 + L
    }
}

trait Pair<const A: u8, T> {
    fn get(&self) -> (u8, T);
}

impl Pair<K, &'static str> for u32 {
    fn get(&self) -> (u8, &'static str) {
        (K + *self as u8, "k")
    }
}

fn via<const M: usize, P: Print<M>>(p: &P) -> usize {
    p.print() + M
}

fn main() {
    let p = Printer;
    println!("{}", p.print());
    println!("{}", via(&p));
    println!("{}", <Deep as Print<4>>::print(&Deep));
    println!("{}", <Deep as Print<9>>::print(&Deep));
    println!("{:?}", 3u32.get());
}
