fn main() {
    println!("{:08x}", crc32fast::hash(b""));
    println!("{:08x}", crc32fast::hash(b"The quick brown fox jumps over the lazy dog"));
    let mut h = crc32fast::Hasher::new();
    for chunk in [b"hello ".as_slice(), b"world", &[0u8; 1000]] {
        h.update(chunk);
    }
    println!("{:08x}", h.clone().finalize());
    let big: Vec<u8> = (0..100_000u32).map(|i| (i * 31 % 256) as u8).collect();
    println!("{:08x}", crc32fast::hash(&big));
    let mut a = crc32fast::Hasher::new_with_initial(0x1234);
    a.update(b"abc");
    let mut b = crc32fast::Hasher::new();
    b.update(b"def");
    a.combine(&b);
    println!("{:08x}", a.finalize());
}
