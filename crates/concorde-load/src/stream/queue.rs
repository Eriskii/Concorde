//! The queue of files between graph and workers.

use super::types::Job;
use std::cmp::Ordering as CmpOrdering;
use std::collections::BinaryHeap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

struct HeapJob(Job);

impl PartialEq for HeapJob {
    fn eq(&self, other: &Self) -> bool {
        self.0.priority == other.0.priority && self.0.idx == other.0.idx
    }
}

impl Eq for HeapJob {}

impl PartialOrd for HeapJob {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapJob {
    fn cmp(&self, other: &Self) -> CmpOrdering {
        self.0.priority.cmp(&other.0.priority).then_with(|| other.0.idx.cmp(&self.0.idx))
    }
}

/// Files waiting for a worker: first to be read into the source buffer (at most `permits` at a time: `open` stops
/// scaling beyond a few threads), then ready to be lexed.
pub struct JobQueue {
    to_read: Mutex<BinaryHeap<HeapJob>>,
    ready: Mutex<BinaryHeap<HeapJob>>,
    n_to_read: AtomicUsize,
    n_ready: AtomicUsize,
    n_ready_urgent: AtomicUsize,
    reading: AtomicUsize,
    permits: usize,
    lookahead: usize,
}

/// Priority threshold for urgent files (giant split-worthy files or `mod.rs`/`lib.rs` hubs).
const URGENT_PRIO: u64 = 1 << 33;

/// Priority of a queued file:
/// - Bit 63: giant split-worthy files (`>= 256 KiB`) start immediately once assigned so they never sit in the tail.
/// - Bit 33: directory-owning hub files (`mod.rs`, `lib.rs`) go ahead of non-hubs to unlock child modules early.
/// - Bit 32: large files (`>= 64 KiB`) go ahead of small leaf files.
/// - Bits 0..31: larger files first within each tier (ties break by smaller `idx`).
fn job_priority(j: &Job) -> u64 {
    let is_giant = j.size >= (256 << 10);
    let is_hub = j
        .path
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n == "mod.rs" || n == "lib.rs");
    let is_big = j.size >= (64 << 10);
    ((is_giant as u64) << 63) | ((is_hub as u64) << 33) | ((is_big as u64) << 32) | (j.size as u64)
}

impl JobQueue {
    pub fn new(permits: usize, lookahead: usize) -> JobQueue {
        JobQueue {
            to_read: Mutex::new(BinaryHeap::new()),
            ready: Mutex::new(BinaryHeap::new()),
            n_to_read: AtomicUsize::new(0),
            n_ready: AtomicUsize::new(0),
            n_ready_urgent: AtomicUsize::new(0),
            reading: AtomicUsize::new(0),
            permits,
            lookahead,
        }
    }

    pub fn push_all(&self, mut jobs: Vec<Job>) {
        if jobs.is_empty() {
            return;
        }
        // Precompute priority outside the mutex so heap ops do integer compares under the lock.
        for j in &mut jobs {
            j.priority = job_priority(j);
        }
        let n = jobs.len();
        self.to_read.lock().unwrap().extend(jobs.into_iter().map(HeapJob));
        self.n_to_read.fetch_add(n, Ordering::Release);
    }

    /// The next file to read, if the ready ones are fewer than the lookahead and a read permit is free. The
    /// caller reads it and passes it to `finish_read`.
    pub fn start_read(&self) -> Option<Job> {
        if self.n_to_read.load(Ordering::Acquire) == 0 || self.n_ready.load(Ordering::Acquire) >= self.lookahead {
            return None;
        }
        if self.reading.fetch_add(1, Ordering::AcqRel) >= self.permits {
            self.reading.fetch_sub(1, Ordering::AcqRel);
            return None;
        }
        let job = self.to_read.lock().unwrap().pop().map(|h| h.0);
        match job {
            Some(j) => {
                self.n_to_read.fetch_sub(1, Ordering::AcqRel);
                Some(j)
            }
            None => {
                self.reading.fetch_sub(1, Ordering::AcqRel);
                None
            }
        }
    }

    pub fn finish_read(&self, job: Job) {
        let urgent = job.priority >= URGENT_PRIO;
        self.ready.lock().unwrap().push(HeapJob(job));
        if urgent {
            self.n_ready_urgent.fetch_add(1, Ordering::Release);
        }
        self.n_ready.fetch_add(1, Ordering::Release);
        self.reading.fetch_sub(1, Ordering::AcqRel);
    }

    /// Pops an urgent ready file (giant `>= 256 KiB` or `mod.rs`/`lib.rs` hub) ahead of starting more reads.
    pub fn pop_urgent_ready(&self) -> Option<Job> {
        if self.n_ready_urgent.load(Ordering::Acquire) == 0 {
            return None;
        }
        let job = {
            let mut q = self.ready.lock().unwrap();
            if q.peek().is_some_and(|h| h.0.priority >= URGENT_PRIO) {
                q.pop().map(|h| h.0)
            } else {
                None
            }
        };
        if job.is_some() {
            self.n_ready_urgent.fetch_sub(1, Ordering::AcqRel);
            self.n_ready.fetch_sub(1, Ordering::AcqRel);
        }
        job
    }

    /// A file that is read and waits to be lexed (highest priority first).
    pub fn pop_ready(&self) -> Option<Job> {
        if self.n_ready.load(Ordering::Acquire) == 0 {
            return None;
        }
        let job = self.ready.lock().unwrap().pop().map(|h| h.0);
        if let Some(ref j) = job {
            if j.priority >= URGENT_PRIO {
                self.n_ready_urgent.fetch_sub(1, Ordering::AcqRel);
            }
            self.n_ready.fetch_sub(1, Ordering::AcqRel);
        }
        job
    }

    /// Where the queue stands, for the report of a stuck load.
    pub fn summary(&self) -> String {
        format!(
            "{} files waiting to be read, {} read and waiting to be lexed, {} reads running",
            self.n_to_read.load(Ordering::Relaxed),
            self.n_ready.load(Ordering::Relaxed),
            self.reading.load(Ordering::Relaxed)
        )
    }
}
