//! The node record pool: where the interpreter writes nodes in creation order before they are scattered into the
//! pre-order arena.
//!
//! A record is `[head, parent record, first token, end token, payload]`, the same five fields as the GPU's pool, and a
//! record is named by its index. Records are handed out in blocks from one bump counter, so every worker writes only
//! to blocks it owns (and, atomically, to words of its unit's owner record), and relocation walks the blocks.
//!
//! A body pass continues the pool of the pass before it. The mapping reserves room beyond what the header pass uses
//! (address space only: it costs one `mmap`), so `continue_pass` normally extends the pool in place; if the pass needs
//! more than was reserved, `grown` copies the pool into a larger one.

use concorde_cpu::{PageBuf, RawSlice};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

/// Records per block.
pub const BLK: u32 = 2048;

pub type Rec = [u32; 5];

pub struct Records {
    buf: PageBuf<Rec>,
    /// Records used in each block (`BLK`, or less for the last block of a worker).
    used: PageBuf<u32>,
    next_block: AtomicU32,
    /// Blocks the current pass may hand out.
    cap_blocks: u32,
    /// Blocks the mapping holds.
    mapped_blocks: u32,
    pub overflow: AtomicBool,
}

impl Records {
    /// Room for at least `cap_records` records now and `reserve_records` more for later passes.
    pub fn new(cap_records: usize, reserve_records: usize) -> Result<Records, String> {
        let blocks = |records: usize| records.div_ceil(BLK as usize).max(1);
        let (cap_blocks, mapped_blocks) = (blocks(cap_records), blocks(cap_records) + blocks(reserve_records));
        Ok(Records {
            buf: PageBuf::zeroed_with_headroom(cap_blocks * BLK as usize, mapped_blocks * BLK as usize)?,
            used: PageBuf::zeroed(mapped_blocks)?,
            next_block: AtomicU32::new(0),
            cap_blocks: cap_blocks as u32,
            mapped_blocks: mapped_blocks as u32,
            overflow: AtomicBool::new(false),
        })
    }

    pub fn raw(&self) -> RawSlice<Rec> {
        self.buf.raw()
    }

    /// Makes the pool ready for a pass that continues the first `keep_blocks` blocks (all of a finished pass, or the
    /// same number again when a pass is rerun) and may use `extra_records` more records. Returns false when the
    /// mapping is too small; use `grown` then.
    pub fn continue_pass(&mut self, keep_blocks: u32, extra_records: usize) -> bool {
        let want = keep_blocks as usize + extra_records.div_ceil(BLK as usize).max(1);
        if want > self.mapped_blocks as usize {
            return false;
        }
        // The blocks of the pass about to start were never touched when this is the first attempt; a rerun reuses
        // pieces it already split, which `split_untouched` leaves alone beyond the boundary it computes.
        let from = keep_blocks as usize * BLK as usize;
        if self.buf.split_untouched(from, want * BLK as usize).is_err() {
            return false;
        }
        self.next_block.store(keep_blocks, Ordering::Relaxed);
        self.cap_blocks = want as u32;
        self.overflow.store(false, Ordering::Relaxed);
        true
    }

    /// A larger pool holding the first `keep_blocks` blocks of this one, with room for `extra_records` more in its
    /// next pass and the same reservation again.
    pub fn grown(&self, keep_blocks: u32, extra_records: usize) -> Result<Records, String> {
        let keep = keep_blocks as usize;
        let bigger = Records::new(keep * BLK as usize + extra_records, keep * BLK as usize + extra_records)?;
        for b in 0..keep {
            let used = self.used(b as u32) as usize;
            let (lo, hi) = (b * BLK as usize, b * BLK as usize + used);
            // SAFETY: nobody else holds `bigger` yet.
            unsafe { bigger.buf.raw().slice_mut(lo, hi) }.copy_from_slice(&self.buf.as_slice()[lo..hi]);
            bigger.used.atomic()[b].store(used as u32, Ordering::Relaxed);
        }
        bigger.next_block.store(keep_blocks, Ordering::Relaxed);
        Ok(bigger)
    }

    /// Empties the pool for a new, independent pass (a worker parsing file after file with a pool of its own).
    pub fn reset(&mut self) {
        self.next_block.store(0, Ordering::Relaxed);
        self.overflow.store(false, Ordering::Relaxed);
    }

    /// Records the pool can hold.
    pub fn capacity(&self) -> usize {
        self.cap_blocks as usize * BLK as usize
    }

    /// Hands out a fresh block: the index of its first record, or `None` (raising `overflow`) when the pool is full.
    #[cold]
    #[inline(never)]
    pub fn alloc_block(&self) -> Option<u32> {
        let b = self.next_block.fetch_add(1, Ordering::Relaxed);
        if b >= self.cap_blocks {
            self.overflow.store(true, Ordering::Relaxed);
            return None;
        }
        self.used.atomic()[b as usize].store(BLK, Ordering::Relaxed);
        Some(b * BLK)
    }

    /// A worker is done with the block holding record `next - 1` and used all but `left` of it.
    pub fn close_cursor(&self, cur: Cursor) {
        if cur.next > 0 && cur.left > 0 {
            self.used.atomic()[((cur.next - 1) / BLK) as usize].store(BLK - cur.left, Ordering::Relaxed);
        }
    }

    /// Number of blocks handed out.
    pub fn blocks(&self) -> u32 {
        self.next_block.load(Ordering::Acquire).min(self.cap_blocks)
    }

    /// Records used in block `b`. Call after the workers that wrote it passed a barrier.
    pub fn used(&self, b: u32) -> u32 {
        self.used.atomic()[b as usize].load(Ordering::Relaxed)
    }
}

/// A worker's position in its current block.
#[derive(Clone, Copy, Default)]
pub struct Cursor {
    /// The next record index to use (meaningless while `left == 0`).
    pub next: u32,
    pub left: u32,
}

/// Per-worker interpreter state that survives from unit to unit.
pub struct Worker {
    pub stack: Vec<u32>,
    pub cur: Cursor,
    /// Scratch for delimiter matching.
    pub match_stack: Vec<u32>,
    /// Executed instructions per pc (profiling runs only).
    pub pc_counts: Vec<u64>,
    /// Chunk descriptors a `SPLITIF` collects before pushing them in one batch.
    pub batch: Vec<[u32; 4]>,
}

impl Worker {
    pub fn new(stack_words: usize) -> Worker {
        Worker {
            stack: vec![0; stack_words],
            cur: Cursor::default(),
            match_stack: Vec::new(),
            pc_counts: Vec::new(),
            batch: Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A pass that needs more than the reserved room gets a larger pool with the earlier blocks intact; one that
    /// fits extends the pool in place, and a rerun starts again from the same blocks.
    #[test]
    fn pools_continue_in_place_or_grow() {
        let mut pool = Records::new(3 * BLK as usize, BLK as usize).unwrap();
        let raw = pool.raw();
        let first: Vec<u32> = (0..3).map(|_| pool.alloc_block().unwrap()).collect();
        assert_eq!(first, [0, BLK, 2 * BLK]);
        for (i, b) in first.iter().enumerate() {
            // SAFETY: single thread.
            unsafe { raw.set(*b as usize, [i as u32 + 1, 2, 3, 4, 5]) };
        }
        pool.close_cursor(Cursor { next: 2 * BLK + 10, left: BLK - 10 });
        assert_eq!((pool.blocks(), pool.used(2)), (3, 10));
        // Room for one more block fits in the reservation; two do not.
        assert!(pool.continue_pass(3, BLK as usize));
        assert_eq!(pool.alloc_block(), Some(3 * BLK));
        assert!(pool.alloc_block().is_none() && pool.overflow.load(Ordering::Relaxed), "only one block fits");
        assert!(pool.continue_pass(3, BLK as usize), "a rerun continues the same blocks again");
        assert_eq!(pool.alloc_block(), Some(3 * BLK));
        assert!(!pool.continue_pass(3, 2 * BLK as usize));
        let bigger = pool.grown(3, 2 * BLK as usize).unwrap();
        assert_eq!(bigger.blocks(), 3);
        assert_eq!((bigger.used(0), bigger.used(1), bigger.used(2)), (BLK, BLK, 10));
        for (i, b) in first.iter().enumerate() {
            // SAFETY: single thread.
            assert_eq!(unsafe { bigger.raw().get(*b as usize) }, [i as u32 + 1, 2, 3, 4, 5]);
        }
        assert_eq!(bigger.alloc_block(), Some(3 * BLK));
        assert_eq!(bigger.alloc_block(), Some(4 * BLK));
    }
}
