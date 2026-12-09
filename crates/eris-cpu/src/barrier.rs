//! Spin-wait helpers and a reusable spin barrier.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

/// One step of a spin wait: a CPU pause, and a `yield_now` every 1024th call so an oversubscribed machine still
/// makes progress. Keep the counter across the loop.
#[inline(always)]
pub fn spin_or_yield(spins: &mut u32) {
    *spins = spins.wrapping_add(1);
    if spins.is_multiple_of(1024) {
        std::thread::yield_now();
    } else {
        std::hint::spin_loop();
    }
}

/// A reusable spin barrier for the workers of one job.
pub struct Barrier {
    n: usize,
    count: AtomicUsize,
    generation: AtomicU32,
}

impl Barrier {
    pub fn new(n: usize) -> Barrier {
        Barrier { n, count: AtomicUsize::new(0), generation: AtomicU32::new(0) }
    }

    /// Forgets threads that arrived at an earlier, aborted round. Only when nobody is waiting.
    pub fn reset(&self) {
        self.count.store(0, Ordering::Relaxed);
    }

    /// Waits for all `n` threads. Returns false if `abort` was raised meanwhile (the caller should stop).
    pub fn wait(&self, abort: &AtomicBool) -> bool {
        let gen_before = self.generation.load(Ordering::Acquire);
        if self.count.fetch_add(1, Ordering::AcqRel) + 1 == self.n {
            self.count.store(0, Ordering::Relaxed);
            self.generation.store(gen_before.wrapping_add(1), Ordering::Release);
            return !abort.load(Ordering::Relaxed);
        }
        let mut spins = 0u32;
        while self.generation.load(Ordering::Acquire) == gen_before {
            if abort.load(Ordering::Relaxed) {
                return false;
            }
            spin_or_yield(&mut spins);
        }
        !abort.load(Ordering::Relaxed)
    }
}
