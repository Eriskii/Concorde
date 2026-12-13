use bytes::{Buf, BufMut, Bytes, BytesMut};

fn main() {
    let mut b = BytesMut::with_capacity(16);
    b.put_u32(0xDEADBEEF);
    b.put_u16_le(0x1234);
    b.put_slice(b"hello");
    b.put_i64(-5);
    println!("{} {:?}", b.len(), &b[..6]);
    let frozen: Bytes = b.freeze();
    let mut r = frozen.clone();
    println!("{:x} {:x}", r.get_u32(), r.get_u16_le());
    let word = r.copy_to_bytes(5);
    println!("{:?} {} {}", word, r.get_i64(), r.remaining());
    let s = Bytes::from_static(b"abcdefgh");
    let (a, c) = (s.slice(..3), s.slice(5..));
    println!("{:?} {:?} {}", a, c, s.len());
    let mut m = BytesMut::from(&b"one two three"[..]);
    let first = m.split_to(4);
    let rest = m.split_off(3);
    println!("{:?} {:?} {:?}", first, m, rest);
    m.extend_from_slice(b"!!");
    m.unsplit(rest);
    println!("{:?}", m);
    let chained: Vec<u8> = (&b"ab"[..]).chain(&b"cd"[..]).copy_to_bytes(4).to_vec();
    println!("{:?} {}", String::from_utf8(chained), frozen == Bytes::copy_from_slice(&frozen));
}
