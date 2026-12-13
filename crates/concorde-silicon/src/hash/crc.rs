//! Hashing with the CRC32C instructions (`crc32cb/h/w/x`: one per cycle, 3 cycles of latency on the M5 Pro's cores,
//! `examples/silicon_insn.rs`). Not the standard CRC of the input: the states start from fixed seeds, bulk input runs in
//! three independent lanes, and the lanes and the length are folded with more CRC steps. No seed is random: the same
//! input always hashes the same.
//!
//! CRC is linear over GF(2): `crc(s, a ^ b) = crc(s, a) ^ crc(0, b)`. For a hash table that costs nothing as long as
//! the keys are not chosen to collide (each 32-bit word step is a bijection, so keys differing in one word never
//! collide); `examples/silicon_hash.rs` measures the collisions on std's real identifiers and on interner-shaped keys.

use std::hash::Hasher;

use super::base::{key_words, load8};

const SEED0: u32 = 0x9E37_79B9;
const SEED1: u32 = 0x85EB_CA6B;
const SEED2: u32 = 0xC2B2_AE35;

#[cfg(target_feature = "crc")]
mod hw {
    use std::arch::aarch64::{__crc32cb, __crc32cd, __crc32ch, __crc32cw};

    #[inline(always)]
    pub fn b(s: u32, x: u8) -> u32 {
        // SAFETY: the target has the CRC instructions (compile-time feature).
        unsafe { __crc32cb(s, x) }
    }
    #[inline(always)]
    pub fn h(s: u32, x: u16) -> u32 {
        // SAFETY: as above.
        unsafe { __crc32ch(s, x) }
    }
    #[inline(always)]
    pub fn w(s: u32, x: u32) -> u32 {
        // SAFETY: as above.
        unsafe { __crc32cw(s, x) }
    }
    #[inline(always)]
    pub fn d(s: u32, x: u64) -> u32 {
        // SAFETY: as above.
        unsafe { __crc32cd(s, x) }
    }
}

/// A software CRC32C (bit at a time) with the instructions' semantics, for targets without them and for the tests.
#[cfg_attr(target_feature = "crc", allow(dead_code))]
mod sw {
    const POLY: u32 = 0x82F6_3B78;

    fn bytes(mut s: u32, x: u64, n: usize) -> u32 {
        for i in 0..n {
            s ^= ((x >> (8 * i)) & 0xff) as u32;
            for _ in 0..8 {
                s = if s & 1 != 0 { (s >> 1) ^ POLY } else { s >> 1 };
            }
        }
        s
    }
    pub fn b(s: u32, x: u8) -> u32 {
        bytes(s, x as u64, 1)
    }
    pub fn h(s: u32, x: u16) -> u32 {
        bytes(s, x as u64, 2)
    }
    pub fn w(s: u32, x: u32) -> u32 {
        bytes(s, x as u64, 4)
    }
    pub fn d(s: u32, x: u64) -> u32 {
        bytes(s, x, 8)
    }
}

#[cfg(target_feature = "crc")]
pub use hw::{b as crc_b, d as crc_d, h as crc_h, w as crc_w};
#[cfg(not(target_feature = "crc"))]
pub use sw::{b as crc_b, d as crc_d, h as crc_h, w as crc_w};

/// The software twin of `crc_d` (tests compare the two).
pub fn crc_d_soft(s: u32, x: u64) -> u32 {
    sw::d(s, x)
}

/// A replacement for the lexer's `text_key` hash: the same key words, two dependent CRC steps instead of three
/// multiplies (texts over 16 bytes add one step per middle word).
#[inline(always)]
pub fn text_key(b: &[u8], lo: usize, len: usize) -> u32 {
    let (w0, w1) = key_words(b, lo, len);
    let mut s = crc_d(SEED0 ^ len as u32, w0);
    if len > 16 {
        let mut i = lo + 8;
        let end = lo + len - 8;
        while i < end {
            s = crc_d(s, load8(b, i));
            i += 8;
        }
    }
    crc_d(s, w1)
}

/// 64 bits of hash of `b`: three CRC lanes over 24-byte strides, folded with the length.
#[inline]
pub fn crc64(b: &[u8]) -> u64 {
    let n = b.len();
    let (mut c0, mut c1, mut c2) = (SEED0, SEED1, SEED2 ^ n as u32);
    let mut i = 0;
    while i + 24 <= n {
        c0 = crc_d(c0, load8(b, i));
        c1 = crc_d(c1, load8(b, i + 8));
        c2 = crc_d(c2, load8(b, i + 16));
        i += 24;
    }
    while i + 8 <= n {
        c0 = crc_d(c0, load8(b, i));
        i += 8;
    }
    if i + 4 <= n {
        c1 = crc_w(c1, u32::from_le_bytes(b[i..i + 4].try_into().unwrap()));
        i += 4;
    }
    while i < n {
        c2 = crc_b(c2, b[i]);
        i += 1;
    }
    let lo = crc_d(c0, (c1 as u64) << 32 | c2 as u64);
    let hi = crc_d(c1 ^ SEED2, (c2 as u64) << 32 | c0 as u64);
    (hi as u64) << 32 | lo as u64
}

/// A `Hasher` for hash maps keyed by integers and tuples of them (what `Fx` keys): one CRC step per word. `finish`
/// puts the 32-bit state in both halves, so hashbrown's bucket index (low bits) and its 7-bit tag (top bits) both
/// come from the CRC.
#[derive(Clone, Copy)]
pub struct Crc(u32);

impl Default for Crc {
    fn default() -> Self {
        Crc(SEED0)
    }
}

impl Hasher for Crc {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut i = 0;
        while i + 8 <= bytes.len() {
            self.0 = crc_d(self.0, load8(bytes, i));
            i += 8;
        }
        if i + 4 <= bytes.len() {
            self.0 = crc_w(self.0, u32::from_le_bytes(bytes[i..i + 4].try_into().unwrap()));
            i += 4;
        }
        if i + 2 <= bytes.len() {
            self.0 = crc_h(self.0, u16::from_le_bytes(bytes[i..i + 2].try_into().unwrap()));
            i += 2;
        }
        if i < bytes.len() {
            self.0 = crc_b(self.0, bytes[i]);
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.0 = crc_b(self.0, i);
    }

    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.0 = crc_h(self.0, i);
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.0 = crc_w(self.0, i);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = crc_d(self.0, i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.0 = crc_d(self.0, i as u64);
    }

    #[inline]
    fn finish(&self) -> u64 {
        (self.0 as u64) << 32 | self.0 as u64
    }
}

/// `list_hash` with CRC steps: two elements per step.
#[inline]
pub fn crc_list(elems: &[u32]) -> u64 {
    let mut s = crc_w(SEED1, elems.len() as u32);
    let (pairs, rest) = elems.as_chunks::<2>();
    for p in pairs {
        s = crc_d(s, (p[1] as u64) << 32 | p[0] as u64);
    }
    if let [x] = rest {
        s = crc_w(s, *x);
    }
    (s as u64) << 32 | s as u64
}
