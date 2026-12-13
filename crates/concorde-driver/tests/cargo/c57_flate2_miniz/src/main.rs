use flate2::read::{DeflateDecoder, GzDecoder, ZlibDecoder};
use flate2::write::{DeflateEncoder, GzEncoder, ZlibEncoder};
use flate2::{Compression, Crc};
use std::io::{Read, Write};

fn main() {
    let text: Vec<u8> = (0..4000u32).flat_map(|i| format!("line {} of the text {}\n", i, i % 7).into_bytes()).collect();
    for level in [0, 1, 6, 9] {
        let mut e = ZlibEncoder::new(Vec::new(), Compression::new(level));
        e.write_all(&text).unwrap();
        let z = e.finish().unwrap();
        let mut d = ZlibDecoder::new(&z[..]);
        let mut back = Vec::new();
        d.read_to_end(&mut back).unwrap();
        println!("zlib {level}: {} -> {} ok={}", text.len(), z.len(), back == text);
    }
    let mut g = GzEncoder::new(Vec::new(), Compression::default());
    g.write_all(b"hello gzip hello gzip hello gzip").unwrap();
    let gz = g.finish().unwrap();
    let mut s = String::new();
    GzDecoder::new(&gz[..]).read_to_string(&mut s).unwrap();
    println!("gz {} {:?}", gz.len(), s);
    let mut de = DeflateEncoder::new(Vec::new(), Compression::best());
    de.write_all(&[7u8; 10000]).unwrap();
    let raw = de.finish().unwrap();
    let mut out = Vec::new();
    DeflateDecoder::new(&raw[..]).read_to_end(&mut out).unwrap();
    println!("deflate {} {} {}", raw.len(), out.len(), out.iter().all(|&b| b == 7));
    let mut crc = Crc::new();
    crc.update(b"123456789");
    println!("crc {:08x} {}", crc.sum(), crc.amount());
    let mut bad = Vec::new();
    println!("{}", ZlibDecoder::new(&b"not zlib"[..]).read_to_end(&mut bad).is_err());
}
