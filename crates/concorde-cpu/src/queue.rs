//! The unit queue: a lock-free ticket queue over a table of unit records, shared by all workers.
//!
//! A unit is a token range one worker runs through the interpreter (`[tok_lo, tok_hi, owner record, entry]` as on
//! the GPU). Units `0..n_seed` are the first units of the pass, run in `order` (biggest first): the files of a header
//! pass (claimed one at a time, they are big) or the selected bodies of a body pass (preloaded). Units spawned by
//! `SPAWN`, `SPLIT*` take the next ids and are cheap, so they are pushed in batches (one atomic add per `SPLIT*`)
//! and claimed in batches (one compare-and-swap for up to `MAX_CLAIM` units; with the GPU's 32-token chunks a queue
//! operation per unit would serialize all workers on one cache line). There are no levels: the node position scheme
//! (`S[token] + j`) makes the arena independent of the order units run in. Seeds can also be claimed in chunks of
//! consecutive positions (`set_chunks`): thousands of small seeds (the pieces of a round of macro outputs) claimed one
//! at a time serialize every worker on the head's cache line.

use crate::RawSlice;
use crate::barrier::spin_or_yield;
use crate::pages::PageBuf;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering};

/// One table row: the descriptor, then the result (`err_pos`, `err_code`, `steps`, `max_sp`).
pub type Row = [u32; 8];

/// Most units a worker claims at once.
const MAX_CLAIM: u32 = 32;

pub struct UnitQueue {
    head: AtomicU32,
    tail: AtomicU32,
    /// Units pushed and not yet finished; the queue is drained when it reaches zero.
    pending: AtomicU32,
    pub overflow: AtomicBool,
    cap: u32,
    n_seed: u32,
    /// Seed units claimed one at a time (the files of a header pass).
    n_singles: u32,
    threads: u32,
    order: RawSlice<u32>,
    /// For a position that starts a chunk of seeds, the end of the chunk (0: no chunks, see `take`).
    chunk_end: RawSlice<u32>,
    ready: PageBuf<u8>,
    rows: PageBuf<Row>,
    _order_buf: PageBuf<u32>,
    _chunk_buf: PageBuf<u32>,
}

impl UnitQueue {
    /// Room for `cap` units, `n_seed` of them seeds (the first `n_singles` claimed one at a time), claimed by
    /// `threads` workers.
    pub fn with_seeds(cap: usize, n_seed: usize, n_singles: usize, threads: usize) -> Result<UnitQueue, String> {
        let order_buf = PageBuf::<u32>::zeroed(n_seed)?;
        let chunk_buf = PageBuf::<u32>::zeroed(n_seed)?;
        let cap = cap.max(n_seed);
        Ok(UnitQueue {
            head: AtomicU32::new(0),
            tail: AtomicU32::new(n_seed as u32),
            pending: AtomicU32::new(n_seed as u32),
            overflow: AtomicBool::new(false),
            cap: cap as u32,
            n_seed: n_seed as u32,
            n_singles: n_singles as u32,
            threads: threads as u32,
            order: order_buf.raw(),
            chunk_end: chunk_buf.raw(),
            ready: PageBuf::zeroed(cap)?,
            rows: PageBuf::zeroed(cap)?,
            _order_buf: order_buf,
            _chunk_buf: chunk_buf,
        })
    }

    /// A queue whose `n_files` seed units are all claimed one at a time (the files of a header pass).
    pub fn new(cap: usize, n_files: usize, threads: usize) -> Result<UnitQueue, String> {
        Self::with_seeds(cap, n_files, n_files, threads)
    }

    /// Number of seed units (the files of a header pass, the selected bodies of a body pass).
    pub fn n_seed(&self) -> u32 {
        self.n_seed
    }

    /// Number of seed units (same as `n_seed`).
    pub fn n_files(&self) -> u32 {
        self.n_seed
    }

    /// Number of units queued so far (seed units included).
    pub fn len(&self) -> usize {
        (self.tail.load(Ordering::Acquire).min(self.cap)) as usize
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn ready_flags(&self) -> &[AtomicU8] {
        // SAFETY: `u8` and `AtomicU8` have the same layout; the flags are only accessed atomically.
        unsafe { std::slice::from_raw_parts(self.ready.as_ptr().cast::<AtomicU8>(), self.ready.len()) }
    }

    /// Sets the order in which the seeds run: `by_tokens` lists seed ids, biggest first. One thread, before any
    /// worker takes a unit (a barrier in between).
    ///
    /// # Safety
    /// No worker is reading the order.
    pub unsafe fn set_order(&self, by_tokens: &[u32]) {
        for (i, &f) in by_tokens.iter().enumerate() {
            unsafe { self.order.set(i, f) };
        }
    }

    /// Makes the seeds claimed in chunks: `starts` lists the first position of every chunk, ascending, from 0 (a
    /// chunk ends where the next one starts, the last at `n_seed`). Instead of the one-at-a-time or batched claims.
    ///
    /// # Safety
    /// One thread, before any worker takes a unit (a barrier in between).
    pub unsafe fn set_chunks(&self, starts: &[u32]) {
        for (i, &p) in starts.iter().enumerate() {
            let end = starts.get(i + 1).copied().unwrap_or(self.n_seed);
            unsafe { self.chunk_end.set(p as usize, end) };
        }
    }

    /// Writes the descriptor of seed `i` (body passes; the files of a header pass are described when they run).
    ///
    /// # Safety
    /// One thread, before any worker takes a unit (a barrier in between).
    pub unsafe fn preload(&self, i: usize, desc: [u32; 4]) {
        unsafe { self.rows.raw().set(i, [desc[0], desc[1], desc[2], desc[3], 0, 0, 0, 0]) };
    }

    /// Queues units, returning false (and raising `overflow`) when the table is full. Called by a worker while it
    /// runs a unit of its own, so `pending` cannot reach zero in between.
    #[cold]
    #[inline(never)]
    pub fn push_batch(&self, descs: &[[u32; 4]]) -> bool {
        if descs.is_empty() {
            return true;
        }
        let k = descs.len() as u32;
        let first = self.tail.fetch_add(k, Ordering::Relaxed);
        if first as u64 + k as u64 > self.cap as u64 {
            self.overflow.store(true, Ordering::Relaxed);
            return false;
        }
        self.pending.fetch_add(k, Ordering::Relaxed);
        let (rows, ready) = (self.rows.raw(), self.ready_flags());
        for (i, d) in descs.iter().enumerate() {
            let id = first as usize + i;
            let row = [d[0], d[1], d[2], d[3], 0, 0, 0, 0];
            // SAFETY: slots `first..first + k` were reserved by the fetch_add above; no one reads one before its
            // `ready` flag is set.
            unsafe { rows.set(id, row) };
            ready[id].store(1, Ordering::Release);
        }
        true
    }

    pub fn push(&self, desc: [u32; 4]) -> bool {
        self.push_batch(&[desc])
    }

    /// Claims the next positions: `(first, count)`, spinning while units are in flight, or `None` when everything is
    /// done (or `abort`). Files are claimed one at a time (they are big), spawned units in batches.
    pub fn take(&self, abort: &AtomicBool) -> Option<(u32, u32)> {
        let mut spins = 0u32;
        loop {
            // After an overflow the slots a failed batch reserved are never published; the whole parse is rerun
            // with larger capacities, so stop taking units.
            if self.overflow.load(Ordering::Relaxed) {
                return None;
            }
            let h = self.head.load(Ordering::Relaxed);
            let t = self.tail.load(Ordering::Acquire).min(self.cap);
            if h < t {
                // SAFETY: `chunk_end` is written before the barrier that precedes the first `take`.
                let chunk = if h < self.n_seed { unsafe { self.chunk_end.get(h as usize) } } else { 0 };
                let k = if chunk > h {
                    chunk - h
                } else if h < self.n_singles {
                    1
                } else {
                    ((t - h) / (2 * self.threads)).clamp(1, MAX_CLAIM)
                };
                if self.head.compare_exchange_weak(h, h + k, Ordering::AcqRel, Ordering::Relaxed).is_ok() {
                    return Some((h, k));
                }
                continue;
            }
            if self.pending.load(Ordering::Acquire) == 0 || abort.load(Ordering::Relaxed) {
                return None;
            }
            spin_or_yield(&mut spins);
        }
    }

    /// The unit id at claimed position `p` (waits until a spawned unit is published), or `None` if the queue
    /// overflowed while waiting (the slot may never be published).
    pub fn unit_at(&self, p: u32) -> Option<u32> {
        if p < self.n_seed {
            // SAFETY: `order` is written before the barrier that precedes the first `take`.
            return Some(unsafe { self.order.get(p as usize) });
        }
        let flag = &self.ready_flags()[p as usize];
        let mut spins = 0u32;
        while flag.load(Ordering::Acquire) == 0 {
            if self.overflow.load(Ordering::Relaxed) {
                return None;
            }
            spin_or_yield(&mut spins);
        }
        Some(p)
    }

    /// Marks `k` units finished.
    pub fn done(&self, k: u32) {
        self.pending.fetch_sub(k, Ordering::AcqRel);
    }

    /// The descriptor of a spawned or preloaded unit (not a file of a header pass).
    pub fn desc(&self, id: u32) -> [u32; 4] {
        // SAFETY: written before `ready`, which `unit_at` waited for; only this unit's worker touches the result half.
        let r = unsafe { self.rows.raw().get(id as usize) };
        [r[0], r[1], r[2], r[3]]
    }

    /// Records a unit's descriptor (seeds) and result.
    pub fn finish(&self, id: u32, desc: [u32; 4], err_pos: u32, err_code: u32, steps: u32, max_sp: u32) {
        let row = [desc[0], desc[1], desc[2], desc[3], err_pos, err_code, steps, max_sp];
        // SAFETY: unit `id` is owned by the calling worker until `done`.
        unsafe { self.rows.raw().set(id as usize, row) };
    }

    /// The table and the number of units in it. Call after the job finished.
    pub fn into_rows(self) -> (PageBuf<Row>, usize) {
        let len = self.len();
        (self.rows, len)
    }
}
