use sha1::{Digest, Sha1};

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn main() {
    for s in ["", "abc", "The quick brown fox jumps over the lazy dog"] {
        let d = Sha1::digest(s.as_bytes());
        println!("{:?}: {}", s, hex(&d));
    }
    let mut h = Sha1::new();
    for i in 0..1000u32 {
        h.update(i.to_le_bytes());
    }
    println!("{}", hex(&h.finalize()));
    let big = vec![0x61u8; 1_000_000];
    println!("{}", hex(&Sha1::digest(&big)));
}
