//! The unit queue: a lock-free ticket queue over a table of unit records, shared by all workers.
//!
//! A unit is a token range one worker runs through the interpreter (`[tok_lo, tok_hi, owner_ref, entry | jbase << 8]`
//! as on the GPU). Units `0..n_files` are the files, run in `order` (biggest first, one at a time); units spawned by
//! `SPAWN` and `SPLITIF` take the next ids and are cheap, so they are pushed in batches (one atomic add per
//! `SPLITIF`) and claimed in batches (one compare-and-swap for up to `MAX_CLAIM` units; with the GPU's 32-token
//! chunks a queue operation per unit would serialize all workers on one cache line). There are no levels: the node
//! position scheme (`S[token] + j`) makes the arena independent of the order units run in.

use crate::RawSlice;
use crate::pages::PageBuf;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering};

/// One table row: the descriptor, then the result (`err_pos`, `err_code`, `steps`, `max_sp`).
pub type Row = [u32; 8];

/// Most units a worker claims at once.
const MAX_CLAIM: u32 = 8;

pub struct UnitQueue {
    head: AtomicU32,
    tail: AtomicU32,
    /// Units pushed and not yet finished; the queue is drained when it reaches zero.
    pending: AtomicU32,
    pub overflow: AtomicBool,
    cap: u32,
    n_files: u32,
    threads: u32,
    order: RawSlice<u32>,
    ready: PageBuf<u8>,
    rows: PageBuf<Row>,
    _order_buf: PageBuf<u32>,
}

impl UnitQueue {
    /// Room for `cap` units, `n_files` of them files, claimed by `threads` workers.
    pub fn new(cap: usize, n_files: usize, threads: usize) -> Result<UnitQueue, String> {
        let order_buf = PageBuf::<u32>::zeroed(n_files)?;
        let cap = cap.max(n_files);
        Ok(UnitQueue {
            head: AtomicU32::new(0),
            tail: AtomicU32::new(n_files as u32),
            pending: AtomicU32::new(n_files as u32),
            overflow: AtomicBool::new(false),
            cap: cap as u32,
            n_files: n_files as u32,
            threads: threads as u32,
            order: order_buf.raw(),
            ready: PageBuf::zeroed(cap)?,
            rows: PageBuf::zeroed(cap)?,
            _order_buf: order_buf,
        })
    }

    pub fn n_files(&self) -> u32 {
        self.n_files
    }

    /// Number of units queued so far (files included).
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

    /// Sets the order in which the files run: `files_by_tokens` lists file ids, biggest first. One thread, before
    /// any worker takes a unit (a barrier in between).
    ///
    /// # Safety
    /// No worker is reading the order.
    pub unsafe fn set_order(&self, files_by_tokens: &[u32]) {
        for (i, &f) in files_by_tokens.iter().enumerate() {
            unsafe { self.order.set(i, f) };
        }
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
                let k = if h < self.n_files { 1 } else { ((t - h) / (2 * self.threads)).clamp(1, MAX_CLAIM) };
                if self.head.compare_exchange_weak(h, h + k, Ordering::AcqRel, Ordering::Relaxed).is_ok() {
                    return Some((h, k));
                }
                continue;
            }
            if self.pending.load(Ordering::Acquire) == 0 || abort.load(Ordering::Relaxed) {
                return None;
            }
            spins = spins.wrapping_add(1);
            if spins.is_multiple_of(256) {
                std::thread::yield_now();
            } else {
                std::hint::spin_loop();
            }
        }
    }

    /// The unit id at claimed position `p` (waits until a spawned unit is published), or `None` if the queue
    /// overflowed while waiting (the slot may never be published).
    pub fn unit_at(&self, p: u32) -> Option<u32> {
        if p < self.n_files {
            // SAFETY: `order` is written before the barrier that precedes the first `take`.
            return Some(unsafe { self.order.get(p as usize) });
        }
        let flag = &self.ready_flags()[p as usize];
        while flag.load(Ordering::Acquire) == 0 {
            if self.overflow.load(Ordering::Relaxed) {
                return None;
            }
            std::hint::spin_loop();
        }
        Some(p)
    }

    /// Marks `k` units finished.
    pub fn done(&self, k: u32) {
        self.pending.fetch_sub(k, Ordering::AcqRel);
    }

    /// The descriptor of a spawned unit (not a file).
    pub fn desc(&self, id: u32) -> [u32; 4] {
        // SAFETY: written before `ready`, which `unit_at` waited for; only this unit's worker touches the result half.
        let r = unsafe { self.rows.raw().get(id as usize) };
        [r[0], r[1], r[2], r[3]]
    }

    /// Records a unit's descriptor (files) and result.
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
