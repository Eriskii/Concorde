use crc::{Crc, CRC_16_IBM_SDLC, CRC_32_ISCSI, CRC_32_ISO_HDLC, CRC_64_ECMA_182, CRC_8_SMBUS};
use std::io::Write;

const X25: Crc<u16> = Crc::<u16>::new(&CRC_16_IBM_SDLC);
const CASTAGNOLI: Crc<u32> = Crc::<u32>::new(&CRC_32_ISCSI);

fn main() {
    let data = b"123456789";
    println!("{:04x}", X25.checksum(data));
    println!("{:08x}", CASTAGNOLI.checksum(data));
    println!("{:08x}", Crc::<u32>::new(&CRC_32_ISO_HDLC).checksum(data));
    println!("{:016x}", Crc::<u64>::new(&CRC_64_ECMA_182).checksum(data));
    println!("{:02x}", Crc::<u8>::new(&CRC_8_SMBUS).checksum(data));
    let mut d = CASTAGNOLI.digest();
    d.update(b"1234");
    d.update(b"56789");
    println!("{:08x}", d.finalize());
    let path = std::env::temp_dir().join(format!("c58_memmap_{}", std::process::id()));
    {
        let mut f = std::fs::File::create(&path).unwrap();
        for i in 0..1000u32 {
            f.write_all(&i.to_le_bytes()).unwrap();
        }
    }
    let f = std::fs::File::open(&path).unwrap();
    let m = unsafe { memmap2::Mmap::map(&f).unwrap() };
    let sum: u64 = m.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u64).sum();
    println!("{} {} {:08x}", m.len(), sum, CASTAGNOLI.checksum(&m));
    let mut anon = memmap2::MmapMut::map_anon(4096).unwrap();
    anon[..5].copy_from_slice(b"hello");
    println!("{:?}", std::str::from_utf8(&anon[..5]).unwrap());
    drop(m);
    std::fs::remove_file(&path).unwrap();
}
