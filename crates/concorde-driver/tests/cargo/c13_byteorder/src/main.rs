use byteorder::{BigEndian, ByteOrder, LittleEndian, ReadBytesExt, WriteBytesExt};
use std::io::Cursor;

fn main() {
    let mut buf = vec![];
    buf.write_u16::<BigEndian>(0x1234).unwrap();
    buf.write_u32::<LittleEndian>(0xdeadbeef).unwrap();
    buf.write_i64::<BigEndian>(-2).unwrap();
    buf.write_f64::<LittleEndian>(3.5).unwrap();
    println!("{:02x?}", buf);
    let mut rd = Cursor::new(&buf);
    println!("{:x}", rd.read_u16::<BigEndian>().unwrap());
    println!("{:x}", rd.read_u32::<LittleEndian>().unwrap());
    println!("{}", rd.read_i64::<BigEndian>().unwrap());
    println!("{}", rd.read_f64::<LittleEndian>().unwrap());
    println!("{:?}", rd.read_u8().map_err(|e| e.kind()));
    let mut b = [0u8; 8];
    LittleEndian::write_u64(&mut b, 0x0102030405060708);
    println!("{:?} {:x}", b, BigEndian::read_u64(&b));
    let mut xs = [0u16; 4];
    BigEndian::read_u16_into(&[0, 1, 0, 2, 1, 0, 255, 255], &mut xs);
    println!("{xs:?}");
}
