//! The CPU hashes: the CRC instructions against their software twin, determinism, the text keys' interning ids, and
//! the quality guarantees the probes report (no pathological integer keys for the CRC hasher).

use std::hash::Hasher;

use concorde_silicon::hash::{aes, base, crc};
use concorde_silicon::quality::measure;

fn xorshift(x: &mut u64) -> u64 {
    *x ^= *x << 13;
    *x ^= *x >> 7;
    *x ^= *x << 17;
    *x
}

#[test]
fn crc_instruction_equals_its_software_twin() {
    let mut x = 0x1234_5678_9abc_def0u64;
    for _ in 0..10_000 {
        let (s, v) = (xorshift(&mut x) as u32, xorshift(&mut x));
        assert_eq!(crc::crc_d(s, v), crc::crc_d_soft(s, v));
    }
    // The standard check value of CRC-32C ("123456789"), through the byte step with the usual pre and post inversion.
    let s = b"123456789".iter().fold(!0u32, |s, &b| crc::crc_b(s, b));
    assert_eq!(!s, 0xE306_9283);
}

#[test]
fn hashes_are_deterministic_and_see_every_byte() {
    let data: Vec<u8> = (0..5000u32).map(|i| (i * 7 % 253) as u8).collect();
    assert_eq!(aes::hash128(&data), aes::hash128(&data.to_vec()));
    assert_eq!(crc::crc64(&data), crc::crc64(&data.to_vec()));
    for i in [0usize, 7, 8, 23, 24, 127, 128, 4999] {
        let mut d = data.clone();
        d[i] ^= 0x40;
        assert_ne!(aes::hash128(&data), aes::hash128(&d), "aes missed byte {i}");
        assert_ne!(crc::crc64(&data), crc::crc64(&d), "crc missed byte {i}");
    }
    let mut seen = std::collections::HashSet::new();
    for n in 0..256 {
        assert!(seen.insert(aes::hash128(&data[..n])));
    }
}

/// A table like the lexer's numbers texts by first occurrence whatever the hash: the three text keys give the same ids.
#[test]
fn text_keys_intern_to_the_same_ids() {
    let words = ["fn", "self", "Self", "impl", "a_very_long_identifier_name", "x", "core_arch", "T", "u8", "fn"];
    let mut src = Vec::new();
    let mut occ = vec![];
    let mut x = 7u64;
    for _ in 0..3000 {
        let w = words[(xorshift(&mut x) % words.len() as u64) as usize];
        occ.push((src.len(), w.len()));
        src.extend_from_slice(w.as_bytes());
        src.push(b' ');
    }
    type Key = fn(&[u8], usize, usize) -> u32;
    let ids = |key: Key| -> Vec<u32> {
        let mut seen: Vec<(u32, Vec<u8>)> = vec![];
        occ.iter()
            .map(|&(lo, len)| {
                let h = key(&src, lo, len);
                let t = src[lo..lo + len].to_vec();
                match seen.iter().position(|(sh, st)| *sh == h && *st == t) {
                    Some(i) => i as u32,
                    None => {
                        seen.push((h, t));
                        seen.len() as u32 - 1
                    }
                }
            })
            .collect()
    };
    let want = ids(base::text_key);
    assert_eq!(ids(crc::text_key), want);
    assert_eq!(ids(aes::text_key), want);
}

#[test]
fn crc_hasher_has_no_pathological_aligned_keys() {
    for stride in [1u64, 16, 128, 4096] {
        let hashes: Vec<u64> = (0..1u64 << 16)
            .map(|i| {
                let mut h = crc::Crc::default();
                h.write_u64(i * stride);
                h.finish()
            })
            .collect();
        let q = measure(&hashes);
        assert!(q.probe_mean < 4.0, "stride {stride}: mean probe {}", q.probe_mean);
        // Fx, for contrast, is pathological at 4096.
        if stride == 4096 {
            let fx: Vec<u64> = (0..1u64 << 16)
                .map(|i| {
                    let mut h = base::Fx::default();
                    h.write_u64(i * stride);
                    h.finish()
                })
                .collect();
            assert!(measure(&fx).probe_mean > 100.0);
        }
    }
}
