// An unstable trait method of another crate (feature not enabled here) is no candidate while a stable one exists
// (TYPES.md rule 338): `iter.intersperse(0)` with a program's own trait is that trait's, not the unstable
// `Iterator::intersperse` (which was picked, and its `Intersperse` read as the `Vec`). The `#[unstable]` attribute is
// found past long doc comments too.
trait MyIntersperse<T> {
    fn intersperse(self, sep: T) -> Vec<T>;
}
impl<I: Iterator<Item = T>, T: Clone> MyIntersperse<T> for I {
    fn intersperse(self, sep: T) -> Vec<T> {
        let mut out = vec![];
        for (i, x) in self.enumerate() {
            if i > 0 {
                out.push(sep.clone());
            }
            out.push(x);
        }
        out
    }
}

trait MyArrayChunks {
    fn array_chunks(&self) -> usize;
}
impl<T> MyArrayChunks for Vec<T> {
    fn array_chunks(&self) -> usize {
        self.len() / 2
    }
}

fn main() {
    let v: Vec<u32> = vec![1, 2, 3].into_iter().intersperse(0);
    println!("{:?}", v);
    let s: Vec<&str> = "a b c".split(' ').intersperse("-");
    println!("{}", s.concat());
    println!("{}", vec![1u8, 2, 3, 4].array_chunks());
}
