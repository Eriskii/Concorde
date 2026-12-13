use memchr::{memchr, memchr2, memchr3, memrchr, memmem};

fn main() {
    let hay = b"the quick brown fox jumps over the lazy dog; the end";
    println!("{:?} {:?} {:?}", memchr(b'q', hay), memrchr(b'e', hay), memchr(b'Z', hay));
    println!("{:?} {:?}", memchr2(b'x', b'j', hay), memchr3(b'z', b'y', b'#', hay));
    let positions: Vec<usize> = memchr::memchr_iter(b'o', hay).collect();
    println!("{positions:?}");
    let finder = memmem::Finder::new("the");
    let found: Vec<usize> = finder.find_iter(hay).collect();
    println!("{found:?}");
    println!("{:?}", memmem::rfind(hay, b"the"));
    let big: Vec<u8> = (0..100_000u32).map(|i| (i % 251) as u8).collect();
    let needle = [7u8, 8, 9, 10, 11];
    println!("{}", memmem::find_iter(&big, &needle).count());
    println!("{:?}", memmem::find(&big, &[250, 0, 1]));
}
