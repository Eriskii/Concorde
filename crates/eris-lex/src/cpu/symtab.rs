//! A worker's private symbol table: open addressing keyed by text, with the 60 pre-seeded symbols at their fixed
//! ids and every other symbol numbered by this worker's first occurrence. The merge step (`merge.rs`) turns local
//! ids into the global ones.
//!
//! Short texts (up to 16 bytes, nearly all identifiers) are identified by two masked 8-byte words plus the length,
//! so a hit costs one slot load and one 32-byte key compare with no access to the source. Longer texts compare
//! their words and hash first and then the bytes.

use crate::sym;

/// "Never occurred" marker in `Key::lo`.
pub const NONE: u32 = u32::MAX;

#[derive(Clone, Copy)]
pub struct Key {
    pub w0: u64,
    pub w1: u64,
    /// Start of the first occurrence (smallest offset) of the text among the files this worker lexed (`NONE` for a
    /// pre-seeded symbol that has not occurred).
    pub lo: u32,
    pub len: u32,
    pub hash: u32,
}

pub struct SymTab {
    slots: Vec<u64>, // hash << 32 | (id + 1); 0 is empty
    mask: usize,
    pub keys: Vec<Key>,
}

#[inline(always)]
fn load8(b: &[u8], i: usize) -> u64 {
    // SAFETY: callers guarantee `i + 8 <= b.len()`.
    unsafe { std::ptr::read_unaligned(b.as_ptr().add(i).cast::<u64>()) }.to_le()
}

/// Bytes `b[lo..lo + len]` as little-endian words, zero-padded; reads only inside `b`.
#[inline(always)]
fn word_prefix(b: &[u8], lo: usize, len: usize) -> u64 {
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

/// `(w0, w1, hash)` of the text `b[lo..lo + len]`.
#[inline(always)]
pub fn text_key(b: &[u8], lo: usize, len: usize) -> (u64, u64, u32) {
    let w0 = word_prefix(b, lo, len);
    let w1 = if len <= 8 {
        0
    } else {
        // The last 8 bytes; together with the first 8 they cover the whole text up to 16 bytes.
        load8(b, lo + len - 8)
    };
    let mut x = (w0 ^ 0x9E37_79B9_7F4A_7C15).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ (w1.wrapping_add(len as u64)).wrapping_mul(0x94D0_49BB_1331_11EB);
    if len > 16 {
        // Mix in the middle bytes.
        let mut i = lo + 8;
        let end = lo + len - 8;
        while i < end {
            // `i + 8 < lo + len`: the word lies inside the text (the last one overlaps the final 8 bytes).
            x = (x ^ load8(b, i)).wrapping_mul(0xFF51_AFD7_ED55_8CCD).rotate_left(29);
            i += 8;
        }
    }
    x ^= x >> 32;
    x = x.wrapping_mul(0xD6E8_FEB8_6659_FD93);
    (w0, w1, (x >> 32) as u32)
}

impl SymTab {
    /// A table with no storage yet; call [`SymTab::init`] before use (so that the allocation happens on the thread
    /// that uses it).
    pub fn empty() -> Self {
        Self { slots: Vec::new(), mask: 0, keys: Vec::new() }
    }

    /// (Re)initializes the table to hold only the pre-seeded symbols.
    pub fn init(&mut self) {
        let cap = 1 << 13;
        self.slots = vec![0; cap];
        self.mask = cap - 1;
        self.keys = Vec::with_capacity(4096);
        for (id, s) in sym::PRESEEDED.iter().enumerate() {
            let (w0, w1, hash) = text_key(s.as_bytes(), 0, s.len());
            self.keys.push(Key { w0, w1, lo: NONE, len: s.len() as u32, hash });
            self.place(id as u32, hash);
        }
    }

    #[inline(always)]
    fn place(&mut self, id: u32, hash: u32) {
        let mut i = hash as usize & self.mask;
        while self.slots[i] != 0 {
            i = (i + 1) & self.mask;
        }
        self.slots[i] = (hash as u64) << 32 | (id as u64 + 1);
    }

    fn grow(&mut self) {
        let cap = self.slots.len() * 2;
        self.slots = vec![0; cap];
        self.mask = cap - 1;
        for id in 0..self.keys.len() {
            let h = self.keys[id].hash;
            self.place(id as u32, h);
        }
    }

    /// Local id of the text `b[lo..lo + len]`, adding it if new. Ids below `FIRST_DYNAMIC` are the global ids of
    /// the pre-seeded symbols; the others number this worker's new symbols in order of first occurrence.
    #[inline]
    pub fn intern(&mut self, b: &[u8], lo: usize, len: usize) -> u32 {
        let (w0, w1, hash) = text_key(b, lo, len);
        let mut i = hash as usize & self.mask;
        loop {
            let s = unsafe { *self.slots.get_unchecked(i) };
            if s == 0 {
                break;
            }
            if (s >> 32) as u32 == hash {
                let id = (s as u32 - 1) as usize;
                let k = unsafe { self.keys.get_unchecked_mut(id) };
                if k.w0 == w0 && k.w1 == w1 && k.len as usize == len && (len <= 16 || k.same_bytes(b, lo, len)) {
                    // Files are not lexed in source order, so keep the smallest start seen.
                    k.lo = k.lo.min(lo as u32);
                    return id as u32;
                }
            }
            i = (i + 1) & self.mask;
        }
        let id = self.keys.len() as u32;
        self.keys.push(Key { w0, w1, lo: lo as u32, len: len as u32, hash });
        self.slots[i] = (hash as u64) << 32 | (id as u64 + 1);
        if self.keys.len() * 2 > self.slots.len() {
            self.grow();
        }
        id
    }
}

impl Key {
    #[cold]
    fn same_bytes(&self, b: &[u8], lo: usize, len: usize) -> bool {
        self.lo != NONE && b[self.lo as usize..self.lo as usize + len] == b[lo..lo + len]
    }
}
