//! A fast non-cryptographic hasher for maps keyed by small integers (node, token and def indices). Maps with it
//! iterate in an order fixed by their history (unlike std's randomized `RandomState`), so callers that require
//! deterministic output still sort before iterating.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

/// Map hasher using hardware CRC32C when `Units::ARM_CRC32` is enabled (falling back to a portable multiply-rotate
/// step when masked off via `CONCORDE_UNITS` or on non-CRC targets), duplicating the 32-bit state into both halves so
/// hashbrown's bucket index (low bits) and tag (top bits) both come from it.
#[derive(Clone, Copy)]
pub struct Fx {
    state: u32,
    #[cfg(all(target_arch = "aarch64", target_feature = "crc"))]
    hw: bool,
}

impl Default for Fx {
    #[inline]
    fn default() -> Self {
        Fx {
            state: 0x9E37_79B9,
            #[cfg(all(target_arch = "aarch64", target_feature = "crc"))]
            hw: crate::caps::Capabilities::global().has_crc32(),
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "crc"))]
mod hw {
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

mod scalar {
    #[inline(always)]
    fn mix(s: u32, x: u64) -> u32 {
        let h = ((s as u64).rotate_left(5) ^ x).wrapping_mul(0x517c_c1b7_2722_0a95);
        (h >> 32) as u32 ^ h as u32
    }
    #[inline(always)]
    pub fn b(s: u32, x: u8) -> u32 {
        mix(s, x as u64)
    }
    #[inline(always)]
    pub fn w(s: u32, x: u32) -> u32 {
        mix(s, x as u64)
    }
    #[inline(always)]
    pub fn d(s: u32, x: u64) -> u32 {
        mix(s, x)
    }
}

impl Fx {
    #[inline(always)]
    fn step_b(&mut self, x: u8) {
        #[cfg(all(target_arch = "aarch64", target_feature = "crc"))]
        if self.hw {
            self.state = hw::b(self.state, x);
            return;
        }
        self.state = scalar::b(self.state, x);
    }

    #[inline(always)]
    fn step_w(&mut self, x: u32) {
        #[cfg(all(target_arch = "aarch64", target_feature = "crc"))]
        if self.hw {
            self.state = hw::w(self.state, x);
            return;
        }
        self.state = scalar::w(self.state, x);
    }

    #[inline(always)]
    fn step_d(&mut self, x: u64) {
        #[cfg(all(target_arch = "aarch64", target_feature = "crc"))]
        if self.hw {
            self.state = hw::d(self.state, x);
            return;
        }
        self.state = scalar::d(self.state, x);
    }
}

impl Hasher for Fx {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let (words, rest) = bytes.as_chunks::<8>();
        for w in words {
            self.step_d(u64::from_le_bytes(*w));
        }
        for &b in rest {
            self.step_b(b);
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.step_b(i);
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.step_w(i);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.step_d(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.step_d(i as u64);
    }

    #[inline]
    fn finish(&self) -> u64 {
        (self.state as u64) << 32 | self.state as u64
    }
}

pub type FxMap<K, V> = HashMap<K, V, BuildHasherDefault<Fx>>;
pub type FxSet<K> = HashSet<K, BuildHasherDefault<Fx>>;
