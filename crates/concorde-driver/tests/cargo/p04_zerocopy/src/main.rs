use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout, FromZeros};

#[derive(FromBytes, IntoBytes, Immutable, KnownLayout, Debug)]
#[repr(C)]
struct Header {
    magic: [u8; 4],
    len: u32,
    flags: u16,
    kind: u16,
}

fn main() {
    let h = Header { magic: *b"CNCD", len: 77, flags: 3, kind: 9 };
    let b = h.as_bytes();
    println!("{:?}", b);
    let r = Header::ref_from_bytes(b).unwrap();
    println!("{:?}", r);
    let (p, rest) = Header::read_from_prefix(&[1u8; 20]).unwrap();
    println!("{:?} {}", p, rest.len());
    println!("{}", Header::ref_from_bytes(&b[..5]).is_err());
    let z = Header::new_zeroed();
    println!("{:?}", z);
    let vals = <[u16]>::ref_from_bytes(&[1u8, 0, 2, 0, 3, 0]).unwrap();
    println!("{:?}", vals);
}
