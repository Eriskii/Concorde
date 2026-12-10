//! Spin-wait helpers and a reusable spin barrier.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

use std::time::Duration;

/// Pause steps, then yield steps, before waits turn into short sleeps.
const PAUSES: u32 = 256;
const YIELDS: u32 = 2048;

/// One step of a wait for another thread of the same job (a barrier, a count that others publish, units others
/// run). Keep the counter across the loop.
///
/// - The first few hundred calls are CPU pauses (the thread waited for is usually microseconds behind).
/// - Then `yield_now`, so that on an oversubscribed machine the thread waited for can run.
/// - Past that, a short sleep: a wait this long means the waited-for thread is not running (more runnable threads
///   than cores, as when several jobs run at once), and burning the core would only take it from the threads the
///   wait is for. The wait costs at most one sleep (tens of microseconds) more once it ends.
#[inline(always)]
pub fn spin_or_yield(spins: &mut u32) {
    let n = spins.wrapping_add(1);
    *spins = n;
    if n < PAUSES {
        std::hint::spin_loop();
    } else if n < YIELDS {
        std::thread::yield_now();
    } else {
        std::thread::sleep(Duration::from_micros(25));
    }
}

/// One step of a wait that may be long without anything being wrong: a pool worker with no job, a queue with nothing
/// in it yet. Pauses, then yields.
#[inline(always)]
pub fn idle_spin(spins: &mut u32) {
    *spins = spins.wrapping_add(1);
    if *spins < PAUSES {
        std::hint::spin_loop();
    } else {
        std::thread::yield_now();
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
        let _idle = crate::trace::Idle::wait();
        while self.generation.load(Ordering::Acquire) == gen_before {
            if abort.load(Ordering::Relaxed) {
                return false;
            }
            spin_or_yield(&mut spins);
        }
        !abort.load(Ordering::Relaxed)
    }
}
