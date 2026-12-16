use data_encoding::{BASE32, BASE64URL_NOPAD, HEXLOWER};
use ruzstd::decoding::StreamingDecoder;
use ruzstd::encoding::{CompressionLevel, compress_to_vec};
use std::io::Read;

fn main() {
    let mut payload = Vec::new();
    for i in 0..80u32 {
        payload.extend_from_slice(format!("line {i:03}: concorde compiles pure-rust zstd cleanly!\n").as_bytes());
    }
    let compressed = compress_to_vec(payload.as_slice(), CompressionLevel::Fastest);
    let mut dec = StreamingDecoder::new(compressed.as_slice()).expect("zstd init");
    let mut restored = Vec::new();
    dec.read_to_end(&mut restored).expect("zstd decode");
    assert_eq!(payload, restored);

    let sample = &compressed[..compressed.len().min(24)];
    let b32 = BASE32.encode(sample);
    let b64 = BASE64URL_NOPAD.encode(sample);
    let b58 = bs58::encode(sample).into_string();
    assert_eq!(BASE32.decode(b32.as_bytes()).unwrap(), sample);
    assert_eq!(BASE64URL_NOPAD.decode(b64.as_bytes()).unwrap(), sample);
    assert_eq!(bs58::decode(&b58).into_vec().unwrap(), sample);
    println!(
        "orig={} zstd={} eq={} hex={} b58={b58}",
        payload.len(),
        compressed.len(),
        payload == restored,
        HEXLOWER.encode(&sample[..8])
    );
}
