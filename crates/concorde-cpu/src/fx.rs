//! A fast non-cryptographic hasher for maps keyed by small integers (node, token and def indices). Maps with it
//! iterate in an order fixed by their history (unlike std's randomized `RandomState`), so callers that require
//! deterministic output still sort before iterating.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

/// Map hasher using one hardware CRC32C step per word (with a multiply-rotate fallback without CRC), duplicating
/// the 32-bit state into both halves so hashbrown's bucket index (low bits) and tag (top bits) both come from it.
#[derive(Clone, Copy)]
pub struct Fx(u32);

impl Default for Fx {
    #[inline]
    fn default() -> Self {
        Fx(0x9E37_79B9)
    }
}

#[cfg(target_feature = "crc")]
mod step {
    use std::arch::aarch64::{__crc32cb, __crc32cd, __crc32cw};
    // SAFETY (all three): the target has the CRC instructions (compile-time feature).
    #[inline(always)]
    pub fn b(s: u32, x: u8) -> u32 {
        unsafe { __crc32cb(s, x) }
    }
    #[inline(always)]
    pub fn w(s: u32, x: u32) -> u32 {
        unsafe { __crc32cw(s, x) }
    }
    #[inline(always)]
    pub fn d(s: u32, x: u64) -> u32 {
        unsafe { __crc32cd(s, x) }
    }
}

#[cfg(not(target_feature = "crc"))]
mod step {
    #[inline(always)]
    fn mix(s: u32, x: u64) -> u32 {
        let h = ((s as u64).rotate_left(5) ^ x).wrapping_mul(0x517c_c1b7_2722_0a95);
        (h >> 32) as u32 ^ h as u32
    }
    pub fn b(s: u32, x: u8) -> u32 {
        mix(s, x as u64)
    }
    pub fn w(s: u32, x: u32) -> u32 {
        mix(s, x as u64)
    }
    pub fn d(s: u32, x: u64) -> u32 {
        mix(s, x)
    }
}

impl Hasher for Fx {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let (words, rest) = bytes.as_chunks::<8>();
        for w in words {
            self.0 = step::d(self.0, u64::from_le_bytes(*w));
        }
        for &b in rest {
            self.0 = step::b(self.0, b);
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.0 = step::b(self.0, i);
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.0 = step::w(self.0, i);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = step::d(self.0, i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.0 = step::d(self.0, i as u64);
    }

    #[inline]
    fn finish(&self) -> u64 {
        (self.0 as u64) << 32 | self.0 as u64
    }
}

pub type FxMap<K, V> = HashMap<K, V, BuildHasherDefault<Fx>>;
pub type FxSet<K> = HashSet<K, BuildHasherDefault<Fx>>;
