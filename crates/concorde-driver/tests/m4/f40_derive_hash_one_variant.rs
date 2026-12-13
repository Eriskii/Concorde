// `#[derive(Hash)]` hashes the discriminant only of an enum with more than one variant (rustc issue 39137).
use std::hash::{Hash, Hasher};

struct Bytes<'a>(&'a mut Vec<u8>);

impl Hasher for Bytes<'_> {
    fn finish(&self) -> u64 {
        0
    }
    fn write(&mut self, bytes: &[u8]) {
        self.0.extend(bytes);
    }
}

#[derive(Hash)]
enum One {
    A(u8),
}

#[derive(Hash)]
enum Two {
    A(u8),
    B,
}

fn bytes<T: Hash>(t: T) -> Vec<u8> {
    let mut v = vec![];
    t.hash(&mut Bytes(&mut v));
    v
}

fn main() {
    println!("{:?} {:?} {:?}", bytes(One::A(17)), bytes(Two::A(17)), bytes(Two::B));
}
