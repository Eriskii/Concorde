// 1.101.0 rust-src:even empty main loads core::option. Test expansion+computed address beyond parsing.
#[repr(C)]
struct Packet(u8, (u32, u32));
#[repr(C)]
struct WithTail<T>(T, u8);

impl<T> WithTail<T> {
    fn tail() -> usize {
        std::mem::offset_of!(Self, 1)
    }
}

fn main() {
    assert_eq!(WithTail::<u8>::tail(), 1);
    assert_eq!(WithTail::<u64>::tail(), 8);
    let k = Some(42_u32);
    assert_eq!(k.as_slice(), &[42]);
    assert_eq!(std::mem::offset_of!(Packet, 1.1), 8);
}
