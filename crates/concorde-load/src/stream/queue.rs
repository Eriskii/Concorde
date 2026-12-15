//! The queue of files between graph and workers.

use super::types::Job;
use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Files waiting for a worker, in load order: first to be read into the source buffer (at most `permits` at a time:
/// `open` stops scaling beyond a few threads), then ready to be lexed.
pub struct JobQueue {
    to_read: Mutex<VecDeque<Job>>,
    ready: Mutex<VecDeque<Job>>,
    n_to_read: AtomicUsize,
    n_ready: AtomicUsize,
    reading: AtomicUsize,
    permits: usize,
    lookahead: usize,
    /// How many queued files `start_read` looks at to pick the biggest.
    window: usize,
}

/// Priority of a queued file: large files (`>= 64 KiB`, which otherwise dominate the lex/parse tail) and
/// directory-owning hub files (`mod.rs`, `lib.rs`, which unlock child modules early) come first, largest first.
fn job_priority(j: &Job) -> u64 {
    let is_hub = j
        .path
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n == "mod.rs" || n == "lib.rs");
    (((is_hub || j.size >= (64 << 10)) as u64) << 32) | (j.size as u64)
}

impl JobQueue {
    pub fn new(permits: usize, lookahead: usize) -> JobQueue {
        JobQueue {
            to_read: Mutex::new(VecDeque::new()),
            ready: Mutex::new(VecDeque::new()),
            n_to_read: AtomicUsize::new(0),
            n_ready: AtomicUsize::new(0),
            reading: AtomicUsize::new(0),
            permits,
            lookahead,
            window: 64,
        }
    }

    pub fn push_all(&self, mut jobs: Vec<Job>) {
        if jobs.is_empty() {
            return;
        }
        // Precompute priority outside the mutex so `start_read` / `pop_ready` do integer compares under the lock.
        for j in &mut jobs {
            j.priority = job_priority(j);
        }
        let n = jobs.len();
        self.to_read.lock().unwrap().extend(jobs);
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
        let job = {
            let mut q = self.to_read.lock().unwrap();
            // LPT over the first `window` entries, prioritizing `mod.rs`/`lib.rs` hubs and large files: the placement
            // order (by file index) does not depend on the order files are read in.
            let pick = (0..q.len().min(self.window)).max_by_key(|&i| (q[i].priority, std::cmp::Reverse(i)));
            pick.and_then(|i| q.remove(i))
        };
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
        self.ready.lock().unwrap().push_back(job);
        self.n_ready.fetch_add(1, Ordering::Release);
        self.reading.fetch_sub(1, Ordering::AcqRel);
    }

    /// A file that is read and waits to be lexed (largest / hub files first so tail stragglers start immediately).
    pub fn pop_ready(&self) -> Option<Job> {
        if self.n_ready.load(Ordering::Acquire) == 0 {
            return None;
        }
        let job = {
            let mut q = self.ready.lock().unwrap();
            let pick = (0..q.len()).max_by_key(|&i| (q[i].priority, std::cmp::Reverse(i)));
            pick.and_then(|i| q.remove(i))
        };
        if job.is_some() {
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
