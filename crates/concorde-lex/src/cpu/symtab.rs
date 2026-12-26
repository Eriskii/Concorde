//! A worker's private symbol table: open addressing keyed by text, with the 60 pre-seeded symbols at their fixed
//! ids and every other symbol numbered by this worker's first occurrence. The merge step (`merge.rs`) turns local
//! ids into the global ones.
//!
//! Short texts (up to 16 bytes, nearly all identifiers) are identified by two masked 8-byte words plus the length,
//! so a hit costs one slot load and one 32-byte key compare with no access to the source. Longer texts compare
//! their words and hash first and then the bytes.

use crate::sym;
use std::sync::OnceLock;

/// "Never occurred" marker in `Key::lo`.
pub const NONE: u32 = u32::MAX;

/// Slot count for [`SymTab::init_small`]: large enough to hold all `sym::PRESEEDED` symbols (`138`) plus up to `118`
/// dynamic symbols (`keys.len() * 2 <= 512`) without immediately reallocating or rehashing on the first dynamic ident.
const SMALL_SLOTS: usize = 512;
const _: () = assert!(SMALL_SLOTS.is_power_of_two() && sym::PRESEEDED.len() * 2 < SMALL_SLOTS);

struct PreseededTemplate {
    keys: [Key; sym::PRESEEDED.len()],
    slots_small: [u64; SMALL_SLOTS],
}

fn preseeded_template() -> &'static PreseededTemplate {
    static TMPL: OnceLock<PreseededTemplate> = OnceLock::new();
    TMPL.get_or_init(|| {
        let mut keys = [Key { w0: 0, w1: 0, lo: NONE, len: 0, hash: 0 }; sym::PRESEEDED.len()];
        let mut slots_small = [0u64; SMALL_SLOTS];
        let mask = SMALL_SLOTS - 1;
        for (id, s) in sym::PRESEEDED.iter().enumerate() {
            let (w0, w1, hash) = text_key(s.as_bytes(), 0, s.len());
            keys[id] = Key { w0, w1, lo: NONE, len: s.len() as u32, hash };
            let mut i = hash as usize & mask;
            while slots_small[i] != 0 {
                i = (i + 1) & mask;
            }
            slots_small[i] = (hash as u64) << 32 | (id as u64 + 1);
        }
        PreseededTemplate { keys, slots_small }
    })
}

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
    /// Texts of the reserved names (`init_reserved_for`), by `id - FIRST_DYNAMIC`: a reserved name has no occurrence in
    /// the source to compare a long text with until it occurs.
    reserved: Vec<&'static str>,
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
        Self { slots: Vec::new(), mask: 0, keys: Vec::new(), reserved: Vec::new() }
    }

    /// Like [`SymTab::init`] for a table that will hold about `symbols` symbols (no growing on the way: the slots are
    /// `4 * symbols` rounded up to a power of two), then adds `reserved` as dynamic symbols that have not occurred yet
    /// (`lo == NONE`): they get the local ids `FIRST_DYNAMIC + i`, the same in every table initialized with the same
    /// list, so a caller can compare token `aux` values against them while lexing. A reserved name that never occurs
    /// gets no global id (the merge skips it); one that does occur is numbered like any other symbol.
    pub fn init_reserved_for(&mut self, reserved: &[&'static str], symbols: usize) {
        self.init_sized((symbols * 4).next_power_of_two().max(1 << 13), symbols.max(4096));
        self.reserved = reserved.to_vec();
        for s in reserved {
            let (w0, w1, hash) = text_key(s.as_bytes(), 0, s.len());
            let id = self.keys.len() as u32;
            self.keys.push(Key { w0, w1, lo: NONE, len: s.len() as u32, hash });
            self.place(id, hash);
            if self.keys.len() * 2 > self.slots.len() {
                self.grow();
            }
        }
    }

    /// (Re)initializes the table to hold only the pre-seeded symbols.
    pub fn init(&mut self) {
        self.init_sized(1 << 13, 4096);
    }

    /// Lightweight L1-hot table (`512` slots, 4 KiB) for lexing a single small synthetic body (`parse_lazy_body_ro`).
    /// Copies the pre-populated template with zero `text_key` hashing, zero linear probing, and zero immediate `grow()`.
    pub fn init_small(&mut self) {
        let tmpl = preseeded_template();
        if self.slots.len() == SMALL_SLOTS {
            self.slots.copy_from_slice(&tmpl.slots_small);
        } else {
            self.slots.clear();
            self.slots.extend_from_slice(&tmpl.slots_small);
        }
        self.mask = SMALL_SLOTS - 1;
        self.keys.clear();
        let want_keys = 256.max(sym::PRESEEDED.len());
        if self.keys.capacity() < want_keys {
            self.keys.reserve(want_keys);
        }
        self.keys.extend_from_slice(&tmpl.keys);
        self.reserved.clear();
    }

    fn init_sized(&mut self, slots: usize, keys: usize) {
        let tmpl = preseeded_template();
        if self.slots.len() == slots {
            self.slots.fill(0);
        } else {
            self.slots.clear();
            self.slots.resize(slots, 0);
        }
        self.mask = slots - 1;
        self.keys.clear();
        let want_keys = keys.max(sym::PRESEEDED.len());
        if self.keys.capacity() < want_keys {
            self.keys.reserve(want_keys);
        }
        self.keys.extend_from_slice(&tmpl.keys);
        self.reserved.clear();
        for (id, k) in tmpl.keys.iter().enumerate() {
            self.place(id as u32, k.hash);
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
                let k = unsafe { self.keys.get_unchecked(id) };
                if k.w0 == w0 && k.w1 == w1 && k.len as usize == len && (len <= 16 || self.same_long(id, b, lo, len)) {
                    // Files are not lexed in source order, so keep the smallest start seen.
                    if (lo as u32) < k.lo {
                        unsafe { self.keys.get_unchecked_mut(id).lo = lo as u32 };
                    }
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

impl SymTab {
    /// Takes in the symbols of `other` (a table of the same reserved names whose texts are in `b`, offsets global):
    /// every text that occurred there gets the id it has here (added if new; the smaller first occurrence kept).
    /// Returns the id here of every id there, `NONE` for the ones that never occurred.
    pub fn absorb(&mut self, b: &[u8], other: &SymTab) -> Vec<u32> {
        other.keys.iter().map(|k| if k.lo == NONE { NONE } else { self.intern_key(b, k) }).collect()
    }

    /// `intern` of the text `b[k.lo..k.lo + k.len]` whose key is `k`.
    fn intern_key(&mut self, b: &[u8], k: &Key) -> u32 {
        let (lo, len) = (k.lo as usize, k.len as usize);
        let mut i = k.hash as usize & self.mask;
        loop {
            let s = self.slots[i];
            if s == 0 {
                break;
            }
            if (s >> 32) as u32 == k.hash {
                let id = (s as u32 - 1) as usize;
                let h = &self.keys[id];
                if h.w0 == k.w0 && h.w1 == k.w1 && h.len == k.len && (len <= 16 || self.same_long(id, b, lo, len)) {
                    if k.lo < h.lo {
                        self.keys[id].lo = k.lo;
                    }
                    return id as u32;
                }
            }
            i = (i + 1) & self.mask;
        }
        let id = self.keys.len() as u32;
        self.keys.push(*k);
        self.slots[i] = (k.hash as u64) << 32 | (id as u64 + 1);
        if self.keys.len() * 2 > self.slots.len() {
            self.grow();
        }
        id
    }

    /// Whether the long text `b[lo..lo + len]` is the one of symbol `id` (whose first 16 and last 8 bytes matched).
    #[cold]
    fn same_long(&self, id: usize, b: &[u8], lo: usize, len: usize) -> bool {
        let k = &self.keys[id];
        if k.lo != NONE {
            return b[k.lo as usize..k.lo as usize + len] == b[lo..lo + len];
        }
        // Not seen yet: only a pre-seeded or reserved name can have a long text.
        if let Some(p) = sym::PRESEEDED.get(id) {
            return p.as_bytes() == &b[lo..lo + len];
        }
        id.checked_sub(sym::FIRST_DYNAMIC as usize)
            .and_then(|i| self.reserved.get(i))
            .is_some_and(|r| r.as_bytes() == &b[lo..lo + len])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wave142_init_small_and_init_match_all_preseeded_without_early_grow() {
        let mut small = SymTab::empty();
        small.init_small();
        let mut full = SymTab::empty();
        full.init();
        assert_eq!(small.slots.len(), SMALL_SLOTS);
        for (id, &s) in sym::PRESEEDED.iter().enumerate() {
            assert_eq!(small.intern(s.as_bytes(), 0, s.len()), id as u32);
            assert_eq!(full.intern(s.as_bytes(), 0, s.len()), id as u32);
        }
        // 100 dynamic symbols fit cleanly in `SMALL_SLOTS = 512` with zero `grow()`.
        let mut src = Vec::new();
        let mut spans = Vec::new();
        for i in 0..100usize {
            let lo = src.len();
            let name = format!("dyn_sym_{i}");
            src.extend_from_slice(name.as_bytes());
            spans.push((lo, name.len()));
        }
        for (k, &(lo, len)) in spans.iter().enumerate() {
            let expected = sym::FIRST_DYNAMIC + k as u32;
            assert_eq!(small.intern(&src, lo, len), expected);
            assert_eq!(full.intern(&src, lo, len), expected);
        }
        assert_eq!(small.slots.len(), SMALL_SLOTS);
        // Re-initializing reuses buffers cleanly without stale dynamic entries.
        small.init_small();
        assert_eq!(small.keys.len(), sym::PRESEEDED.len());
        assert_eq!(small.slots.len(), SMALL_SLOTS);
    }
}
