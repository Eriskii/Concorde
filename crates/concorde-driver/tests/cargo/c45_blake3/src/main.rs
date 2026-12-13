fn main() {
    for s in ["", "abc", "hello world"] {
        println!("{:?}: {}", s, blake3::hash(s.as_bytes()));
    }
    let mut h = blake3::Hasher::new();
    for i in 0..5000u32 {
        h.update(&i.to_le_bytes());
    }
    println!("{}", h.finalize());
    let k = blake3::keyed_hash(&[3; 32], b"msg");
    println!("{}", k.to_hex());
    let d: [u8; 32] = blake3::derive_key("ctx 2026", b"material");
    println!("{:?}", &d[..8]);
    let mut out = [0u8; 40];
    let mut x = blake3::Hasher::new();
    x.update(b"xof");
    x.finalize_xof().fill(&mut out);
    println!("{:?}", out);
    println!("{}", blake3::hash(&vec![7u8; 100_000]));
}
