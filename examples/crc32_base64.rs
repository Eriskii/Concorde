#![allow(unused)]

// Real-world IEEE 802.3 CRC-32 + RFC 4648 Base64 encode/decode roundtrip.
// Exercises: traits with default methods, `[u32; 256]`, `[u8; 64]`, `&[u8]`, `&mut [u8]`,
// `&str`, unsigned bitwise ops, closures, and official RFC/IEEE test vectors.

const CRC32_POLY: u32 = 0xEDB88320;

trait Checksum {
    fn reset(&mut self);
    fn update(&mut self, data: &[u8]);
    fn finish(&self) -> u32;

    fn digest_str(&mut self, s: &str) -> u32 {
        self.reset();
        self.update(s.as_bytes());
        self.finish()
    }
}

struct Crc32 {
    table: [u32; 256],
    state: u32,
}

impl Crc32 {
    fn new() -> Self {
        let mut tbl: [u32; 256] = [0; 256];
        let mut i: usize = 0;
        while i < 256 {
            let mut c = i as u32;
            let mut b: usize = 0;
            while b < 8 {
                if (c & 1) != 0 {
                    c = (c >> 1) ^ CRC32_POLY;
                } else {
                    c = c >> 1;
                }
                b += 1;
            }
            tbl[i] = c;
            i += 1;
        }
        Self { table: tbl, state: 0xFFFF_FFFF }
    }
}

impl Checksum for Crc32 {
    fn reset(&mut self) {
        self.state = 0xFFFF_FFFF;
    }

    fn update(&mut self, data: &[u8]) {
        let mut crc = self.state;
        let mut i: usize = 0;
        while i < data.len() {
            let idx = ((crc ^ (data[i] as u32)) & 0xFF) as usize;
            crc = self.table[idx] ^ (crc >> 8);
            i += 1;
        }
        self.state = crc;
    }

    fn finish(&self) -> u32 {
        (self.state ^ 0xFFFF_FFFF) & 0xFFFF_FFFF
    }
}

fn b64_enc_char(v: u8) -> u8 {
    if v < 26 {
        b'A' + v
    } else if v < 52 {
        b'a' + (v - 26)
    } else if v < 62 {
        b'0' + (v - 52)
    } else if v == 62 {
        b'+'
    } else {
        b'/'
    }
}

fn b64_dec_val(c: u8) -> i64 {
    if c >= b'A' && c <= b'Z' {
        (c - b'A') as i64
    } else if c >= b'a' && c <= b'z' {
        (c - b'a' + 26) as i64
    } else if c >= b'0' && c <= b'9' {
        (c - b'0' + 52) as i64
    } else if c == b'+' {
        62
    } else if c == b'/' {
        63
    } else {
        -1
    }
}

fn b64_encode(input: &[u8], out: &mut [u8]) -> usize {
    let mut i: usize = 0;
    let mut o: usize = 0;
    let n = input.len();
    while i < n {
        let b0 = input[i] as u32;
        let has1 = i + 1 < n;
        let has2 = i + 2 < n;
        let b1 = if has1 { input[i + 1] as u32 } else { 0 };
        let b2 = if has2 { input[i + 2] as u32 } else { 0 };
        let triple = (b0 << 16) | (b1 << 8) | b2;

        out[o] = b64_enc_char(((triple >> 18) & 0x3F) as u8);
        out[o + 1] = b64_enc_char(((triple >> 12) & 0x3F) as u8);
        out[o + 2] = if has1 { b64_enc_char(((triple >> 6) & 0x3F) as u8) } else { b'=' };
        out[o + 3] = if has2 { b64_enc_char((triple & 0x3F) as u8) } else { b'=' };
        i += 3;
        o += 4;
    }
    o
}

fn b64_decode(encoded: &[u8], enc_len: usize, out: &mut [u8]) -> usize {
    let mut i: usize = 0;
    let mut o: usize = 0;
    while i + 3 < enc_len {
        let v0 = b64_dec_val(encoded[i]) as u32;
        let v1 = b64_dec_val(encoded[i + 1]) as u32;
        let pad2 = encoded[i + 2] == b'=';
        let pad3 = encoded[i + 3] == b'=';
        let v2 = if pad2 { 0 } else { b64_dec_val(encoded[i + 2]) as u32 };
        let v3 = if pad3 { 0 } else { b64_dec_val(encoded[i + 3]) as u32 };
        let triple = (v0 << 18) | (v1 << 12) | (v2 << 6) | v3;

        out[o] = ((triple >> 16) & 0xFF) as u8;
        o += 1;
        if !pad2 {
            out[o] = ((triple >> 8) & 0xFF) as u8;
            o += 1;
        }
        if !pad3 {
            out[o] = (triple & 0xFF) as u8;
            o += 1;
        }
        i += 4;
    }
    o
}

fn main() {
    let mut hasher = Crc32::new();

    // Official IEEE 802.3 CRC-32 check value: CRC32("123456789") == 0xCBF43926
    let check = hasher.digest_str("123456789");
    assert_eq!(check, 0xCBF43926);

    let msg = "Hello, ErisRustCompiler!";
    let orig_crc = hasher.digest_str(msg);

    let mut enc: [u8; 64] = [0; 64];
    let enc_len = b64_encode(msg.as_bytes(), &mut enc);
    assert_eq!(enc_len, 32);

    // Check against known Base64 output: "SGVsbG8sIEVyaXNSdXN0Q29tcGlsZXIh"
    let expected = "SGVsbG8sIEVyaXNSdXN0Q29tcGlsZXIh".as_bytes();
    let mut k: usize = 0;
    while k < enc_len {
        assert_eq!(enc[k], expected[k]);
        k += 1;
    }

    let mut dec: [u8; 64] = [0; 64];
    let dec_len = b64_decode(&enc, enc_len, &mut dec);
    assert_eq!(dec_len, msg.as_bytes().len());

    hasher.reset();
    hasher.update(&dec[0..dec_len]);
    let roundtrip_crc = hasher.finish();
    assert_eq!(roundtrip_crc, orig_crc);

    println!("crc_check={} orig={} enc_len={} dec_len={}", check, orig_crc, enc_len, dec_len);
}
