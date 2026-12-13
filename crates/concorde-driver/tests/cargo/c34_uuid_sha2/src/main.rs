use sha2::{Digest, Sha256, Sha512};
use uuid::Uuid;

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn main() {
    let u = Uuid::parse_str("67e55044-10b1-426f-9247-bb680e5fe0c8").unwrap();
    println!("{u} {} {:?} {}", u.simple(), u.get_version(), u.urn());
    println!("{:?} {}", Uuid::parse_str("nope").is_err(), Uuid::nil());
    println!("{}", Uuid::from_u128(0x1234_5678_9abc_def0_0fed_cba9_8765_4321).hyphenated());
    println!("{}", hex(&Sha256::digest(b"abc")));
    let mut h = Sha512::new();
    h.update(b"The quick brown fox ");
    h.update(b"jumps over the lazy dog");
    println!("{}", hex(&h.finalize()));
    let big = vec![0x61u8; 1_000_000];
    println!("{}", hex(&Sha256::digest(&big)));
    println!("{:x}", md5::compute(b"The quick brown fox jumps over the lazy dog"));
}
