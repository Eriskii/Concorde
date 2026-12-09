//! The global symbol table: unifies the batch-local symbol ids of every level into global ids.
//!
//! The lexer numbers symbols by rank of first occurrence within one batch. Levels are batches placed one after the
//! other, so the global numbering that a single lex of all files (in this order) would give is: ids of earlier
//! levels stay, and a symbol new to a level gets the next id in its local order. That needs only the lookup of a
//! level's symbols in the table of the earlier levels (read-only, parallel), an exclusive scan over the "new" flags,
//! and the insertion of the new ones, so there is no sequential hash-table work. The representative span of a symbol
//! (`sym_lo`/`sym_hi`) is its first occurrence, as in the lexer.

use crate::columns::Col;
use crate::toks::NONE;
use concorde_lex::sym::FIRST_DYNAMIC;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

pub struct SymTab {
    /// `global id + 1`, 0 for an empty slot; a power of two long.
    slots: Col<u32>,
    mask: usize,
    pub sym_lo: Col<u32>,
    pub sym_hi: Col<u32>,
    /// Number of symbols including the pre-seeded ones (use `count()`).
    count: AtomicUsize,
    cap: usize,
}

/// A symbol that no earlier level has.
pub const NEW: u32 = u32::MAX;

#[inline]
pub fn hash_bytes(b: &[u8]) -> u64 {
    let mut h = 0x9e37_79b9_7f4a_7c15u64 ^ b.len() as u64;
    for c in b.chunks(8) {
        let mut w = [0u8; 8];
        w[..c.len()].copy_from_slice(c);
        h = (h.rotate_left(5) ^ u64::from_le_bytes(w)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    h ^ (h >> 32)
}

impl SymTab {
    /// Room for `cap` symbols (including the pre-seeded ones).
    pub fn new(cap: usize) -> Result<Self, String> {
        let slots = (cap * 2).next_power_of_two();
        let sym_lo = Col::<u32>::reserve(cap)?;
        let sym_hi = Col::<u32>::reserve(cap)?;
        // SAFETY: nothing else has the columns yet. Pre-seeded symbols that never occur read `NONE`.
        unsafe {
            sym_lo.raw().slice_mut(0, FIRST_DYNAMIC as usize).fill(NONE);
            sym_hi.raw().slice_mut(0, FIRST_DYNAMIC as usize).fill(NONE);
        }
        Ok(Self {
            slots: Col::reserve(slots)?,
            mask: slots - 1,
            sym_lo,
            sym_hi,
            count: AtomicUsize::new(FIRST_DYNAMIC as usize),
            cap,
        })
    }

    /// Number of symbols including the pre-seeded ones.
    pub fn count(&self) -> usize {
        self.count.load(Ordering::Acquire)
    }

    /// Capacity in symbols, pre-seeded ones included.
    pub fn cap(&self) -> usize {
        self.cap
    }

    /// Inserts the symbols `FIRST_DYNAMIC..count()` into the hash table (for a table whose symbols were numbered
    /// by the streaming loader, which does not maintain it).
    pub fn rebuild_index(&self, src: &[u8]) {
        for id in FIRST_DYNAMIC as usize..self.count() {
            // SAFETY: the spans are written (the merge did) and nobody else touches the table.
            let (lo, hi) = unsafe { (*self.sym_lo.as_ptr().add(id), *self.sym_hi.as_ptr().add(id)) };
            self.insert_new(id as u32, hash_bytes(&src[lo as usize..hi as usize]), lo, hi);
        }
    }

    /// Records `n` more symbols (after their ids were handed out and inserted).
    pub fn add_count(&self, n: usize) {
        self.count.fetch_add(n, Ordering::AcqRel);
    }

    /// Touches the hash table's pages (a few hundred KB): inserts land on random pages.
    pub fn prefault(&self) {
        self.slots.touch(self.mask + 1);
    }

    fn slots(&self) -> &[AtomicU32] {
        self.slots.atomic()
    }

    /// Phase A, any thread, while nobody inserts: the global id of the symbol with text `text`, or `NEW`.
    pub fn lookup(&self, src: &[u8], text: &[u8]) -> (u32, u64) {
        let h = hash_bytes(text);
        let slots = self.slots();
        let mut i = h as usize & self.mask;
        loop {
            match slots[i].load(Ordering::Relaxed) {
                0 => return (NEW, h),
                e => {
                    let id = (e - 1) as usize;
                    // SAFETY: published ids have their span written (phase B wrote it before inserting).
                    let (lo, hi) = unsafe { (*self.sym_lo.as_ptr().add(id), *self.sym_hi.as_ptr().add(id)) };
                    if &src[lo as usize..hi as usize] == text {
                        return (id as u32, h);
                    }
                }
            }
            i = (i + 1) & self.mask;
        }
    }

    /// Phase B, any thread, for a symbol that `lookup` found `NEW`: gives it the global id `id`, spanning
    /// `lo..hi`, and makes it findable. Distinct new symbols never collide, so slots are only claimed.
    pub fn insert_new(&self, id: u32, h: u64, lo: u32, hi: u32) {
        // SAFETY: each global id is assigned to exactly one thread.
        unsafe {
            *self.sym_lo.as_ptr().add(id as usize) = lo;
            *self.sym_hi.as_ptr().add(id as usize) = hi;
        }
        let slots = self.slots();
        let mut i = h as usize & self.mask;
        loop {
            if slots[i].compare_exchange(0, id + 1, Ordering::AcqRel, Ordering::Relaxed).is_ok() {
                return;
            }
            i = (i + 1) & self.mask;
        }
    }

    /// Fails, naming the limit, if `extra` more symbols do not fit.
    pub fn reserve_more(&self, extra: usize) -> Result<(), String> {
        let total = self.count() + extra;
        if total > self.cap || total * 2 > self.mask + 1 {
            return Err(format!(
                "symbol capacity exceeded: {} symbols do not fit in {} (LoadOptions::capacity.symbols)",
                total, self.cap
            ));
        }
        Ok(())
    }
}
