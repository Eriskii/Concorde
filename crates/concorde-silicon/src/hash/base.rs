//! The hash functions Concorde's hot paths use today, copied here so the probes compare against exactly them:
//!
//! - `text_key`: the CPU lexer's symbol tables (`concorde-lex` `cpu/symtab.rs`), every identifier and lifetime of every
//!   file: two masked 8-byte words and the length, three multiplies, 32 bits out;
//! - `load_hash`: the loader's global symbol table (`concorde-load` `symbols.rs`), one multiply per 8 bytes;
//! - `Fx`: every `FxMap` (`concorde_cpu::fx`, and the same function as `concorde_ty`'s, which keys the type interner's
//!   `tmap` and `lmap` and its `list_hash`): rotate, xor, multiply per word, and per *byte* for `write(&[u8])`;
//! - `fnv`: the front's digest (`concorde-front` `digest.rs`), FNV-1a a byte at a time.

use std::hash::Hasher;

#[inline(always)]
pub fn load8(b: &[u8], i: usize) -> u64 {
    debug_assert!(i + 8 <= b.len());
    // SAFETY: callers guarantee `i + 8 <= b.len()`.
    unsafe { std::ptr::read_unaligned(b.as_ptr().add(i).cast::<u64>()) }.to_le()
}

/// Bytes `b[lo..lo + len]` as a little-endian word, zero-padded; reads only inside `b`.
#[inline(always)]
pub fn word_prefix(b: &[u8], lo: usize, len: usize) -> u64 {
    if lo + 8 <= b.len() {
        let w = load8(b, lo);
        if len >= 8 { w } else { w & ((1u64 << (8 * len)) - 1) }
    } else {
        let mut v = 0u64;
        for (k, &c) in b[lo..lo + len.min(8)].iter().enumerate() {
            v |= (c as u64) << (8 * k);
        }
        v
    }
}

/// The two key words of a text as the lexer's symbol table keeps them: the first 8 bytes (masked) and the last 8
/// (0 for texts of at most 8 bytes). Together with the length they identify any text of at most 16 bytes.
#[inline(always)]
pub fn key_words(b: &[u8], lo: usize, len: usize) -> (u64, u64) {
    let w0 = word_prefix(b, lo, len);
    let w1 = if len <= 8 { 0 } else { load8(b, lo + len - 8) };
    (w0, w1)
}

/// `concorde-lex`'s `text_key` hash (the 32 bits it keeps) of `b[lo..lo + len]`.
#[inline(always)]
pub fn text_key(b: &[u8], lo: usize, len: usize) -> u32 {
    let (w0, w1) = key_words(b, lo, len);
    let mut x = (w0 ^ 0x9E37_79B9_7F4A_7C15).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ (w1.wrapping_add(len as u64)).wrapping_mul(0x94D0_49BB_1331_11EB);
    if len > 16 {
        let mut i = lo + 8;
        let end = lo + len - 8;
        while i < end {
            x = (x ^ load8(b, i)).wrapping_mul(0xFF51_AFD7_ED55_8CCD).rotate_left(29);
            i += 8;
        }
    }
    x ^= x >> 32;
    x = x.wrapping_mul(0xD6E8_FEB8_6659_FD93);
    (x >> 32) as u32
}

/// `concorde-load`'s `hash_bytes`.
#[inline]
pub fn load_hash(b: &[u8]) -> u64 {
    let mut h = 0x9e37_79b9_7f4a_7c15u64 ^ b.len() as u64;
    for c in b.chunks(8) {
        let mut w = [0u8; 8];
        w[..c.len()].copy_from_slice(c);
        h = (h.rotate_left(5) ^ u64::from_le_bytes(w)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    h ^ (h >> 32)
}

/// `concorde_cpu::Fx` / `concorde_ty::solve_cpu::Fx`.
#[derive(Default, Clone, Copy)]
pub struct Fx(u64);

impl Fx {
    #[inline]
    fn add(&mut self, w: u64) {
        self.0 = (self.0.rotate_left(5) ^ w).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

impl Hasher for Fx {
    fn write(&mut self, bytes: &[u8]) {
        for b in bytes {
            self.add(*b as u64);
        }
    }

    fn write_u8(&mut self, i: u8) {
        self.add(i as u64);
    }

    fn write_u32(&mut self, i: u32) {
        self.add(i as u64);
    }

    fn write_u64(&mut self, i: u64) {
        self.add(i);
    }

    fn write_usize(&mut self, i: usize) {
        self.add(i as u64);
    }

    fn finish(&self) -> u64 {
        self.0
    }
}

/// `concorde_ty`'s `list_hash`: the interner's key of a list of type ids.
#[inline]
pub fn fx_list(elems: &[u32]) -> u64 {
    let mut h = Fx::default();
    h.write_usize(elems.len());
    for &e in elems {
        h.write_u32(e);
    }
    h.finish()
}

/// The front digest's FNV-1a over bytes.
pub fn fnv(b: &[u8]) -> u64 {
    b.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x0000_0100_0000_01b3))
}
