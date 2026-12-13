use memoffset::{offset_of, span_of};

#[repr(C)]
struct Header {
    tag: u8,
    len: u32,
    flags: u16,
    data: [u64; 3],
}

#[repr(C)]
struct Pair(u16, u64);

fn main() {
    println!("{} {} {} {}", offset_of!(Header, tag), offset_of!(Header, len), offset_of!(Header, flags), offset_of!(Header, data));
    println!("{:?} {:?}", span_of!(Header, len), span_of!(Header, data));
    println!("{:?}", span_of!(Header, tag..flags));
    println!("{} {}", offset_of!(Pair, 0), offset_of!(Pair, 1));
    println!("{}", std::mem::size_of::<Header>());
}
