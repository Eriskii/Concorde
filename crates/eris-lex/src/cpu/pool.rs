//! A small thread pool for fork-join jobs: `run` calls one closure on every thread (the caller is thread 0) and
//! returns when all are done. Threads are started in a tree (each starts two more) so that a fresh process gets
//! all its threads in a few spawn latencies, spin briefly for the next job, then sleep on a condition variable.
//! Closures may synchronize with each other through [`Pool::barrier`].

use std::cell::UnsafeCell;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

type Job = dyn Fn(usize) + Sync;

struct Shared {
    n: usize,
    epoch: AtomicU64,
    job: UnsafeCell<Option<*const Job>>,
    pending: AtomicUsize,
    lock: Mutex<()>,
    wake: Condvar,
    done: Condvar,
    shutdown: AtomicBool,
    panicked: AtomicBool,
    barrier_count: AtomicUsize,
    barrier_gen: AtomicUsize,
    handles: Mutex<Vec<JoinHandle<()>>>,
}

// SAFETY: `job` is written by the caller before it publishes a new `epoch` with Release and read by workers after
// they observe it with Acquire; the pointee outlives the job because `run` waits for completion.
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

pub struct Pool {
    shared: Arc<Shared>,
    /// Serializes `run` calls from different threads.
    run_lock: Mutex<()>,
}

/// How long an idle worker spins before sleeping.
const SPIN: u32 = 20_000;

impl Pool {
    /// A pool of `threads` threads including the caller (at least 1).
    pub fn new(threads: usize) -> Self {
        let n = threads.max(1);
        let shared = Arc::new(Shared {
            n,
            epoch: AtomicU64::new(0),
            job: UnsafeCell::new(None),
            pending: AtomicUsize::new(0),
            lock: Mutex::new(()),
            wake: Condvar::new(),
            done: Condvar::new(),
            shutdown: AtomicBool::new(false),
            panicked: AtomicBool::new(false),
            barrier_count: AtomicUsize::new(0),
            barrier_gen: AtomicUsize::new(0),
            handles: Mutex::new(Vec::new()),
        });
        spawn_children(&shared, 0);
        Pool { shared, run_lock: Mutex::new(()) }
    }

    pub fn threads(&self) -> usize {
        self.shared.n
    }

    /// Set when a thread of the running job panicked. Code that waits for another thread outside `barrier` checks
    /// it so that a panic ends the job instead of hanging it.
    pub fn poisoned(&self) -> &AtomicBool {
        &self.shared.panicked
    }

    /// Runs `f(id)` for every thread id in `0..threads()` (id 0 on the calling thread) and waits for all of them.
    /// Panics if any invocation panicked.
    pub fn run(&self, f: &(dyn Fn(usize) + Sync)) {
        let _serial = self.run_lock.lock().unwrap_or_else(|e| e.into_inner());
        let s = &*self.shared;
        s.barrier_count.store(0, Relaxed);
        s.panicked.store(false, Relaxed);
        if s.n > 1 {
            // SAFETY: lifetime erased; `run` does not return before every worker finished with the pointer.
            let raw: *const (dyn Fn(usize) + Sync + '_) = f;
            let ptr: *const Job = unsafe { std::mem::transmute(raw) };
            unsafe { *s.job.get() = Some(ptr) };
            s.pending.store(s.n - 1, Release);
            {
                let _g = s.lock.lock().unwrap();
                s.epoch.fetch_add(1, Release);
                s.wake.notify_all();
            }
        }
        let own = catch_unwind(AssertUnwindSafe(|| f(0)));
        if own.is_err() {
            s.panicked.store(true, Release);
        }
        if s.n > 1 {
            let mut spins = 0u32;
            while s.pending.load(Acquire) != 0 {
                spins += 1;
                if spins < SPIN {
                    std::hint::spin_loop();
                } else {
                    let g = s.lock.lock().unwrap();
                    if s.pending.load(Acquire) != 0 {
                        drop(s.done.wait_timeout(g, std::time::Duration::from_micros(200)).unwrap());
                    }
                }
            }
        }
        if s.panicked.load(Acquire) {
            panic!("a lexer thread panicked");
        }
    }

    /// Waits until every thread of the running job reached a barrier. Only call it from inside `run`, the same
    /// number of times on every thread.
    pub fn barrier(&self) {
        let s = &*self.shared;
        let g = s.barrier_gen.load(Acquire);
        if s.barrier_count.fetch_add(1, AcqRel) + 1 == s.n {
            s.barrier_count.store(0, Relaxed);
            s.barrier_gen.fetch_add(1, Release);
            return;
        }
        let mut spins = 0u32;
        while s.barrier_gen.load(Acquire) == g {
            if s.panicked.load(Relaxed) {
                panic!("a lexer thread panicked");
            }
            spins += 1;
            if spins < 1 << 15 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        let s = &*self.shared;
        s.shutdown.store(true, Release);
        {
            let _g = s.lock.lock().unwrap();
            s.epoch.fetch_add(1, Release);
            s.wake.notify_all();
        }
        let handles: Vec<_> = std::mem::take(&mut *s.handles.lock().unwrap());
        for h in handles {
            let _ = h.join();
        }
    }
}

/// Starts the children `2 * id + 1` and `2 * id + 2` of thread `id` (thread 0 is the caller).
fn spawn_children(shared: &Arc<Shared>, id: usize) {
    for child in [2 * id + 1, 2 * id + 2] {
        if child < shared.n {
            let sh = shared.clone();
            let h = std::thread::Builder::new()
                .name(format!("eris-lex-{child}"))
                .spawn(move || worker(sh, child))
                .expect("spawn lexer thread");
            shared.handles.lock().unwrap().push(h);
        }
    }
}

fn worker(shared: Arc<Shared>, id: usize) {
    lower_current_thread_priority();
    spawn_children(&shared, id);
    let s = &*shared;
    let mut seen = 0u64;
    loop {
        let mut spins = 0u32;
        let g = loop {
            let g = s.epoch.load(Acquire);
            if g != seen {
                break g;
            }
            spins += 1;
            if spins < SPIN {
                std::hint::spin_loop();
            } else {
                let guard = s.lock.lock().unwrap();
                if s.epoch.load(Acquire) == seen {
                    drop(s.wake.wait(guard).unwrap());
                }
            }
        };
        seen = g;
        if s.shutdown.load(Acquire) {
            return;
        }
        // SAFETY: published before `epoch` changed, valid until `pending` reaches zero.
        let job = unsafe { (*s.job.get()).expect("job set") };
        let r = catch_unwind(AssertUnwindSafe(|| unsafe { (*job)(id) }));
        if r.is_err() {
            s.panicked.store(true, Release);
        }
        if s.pending.fetch_sub(1, AcqRel) == 1 {
            let _g = s.lock.lock().unwrap();
            s.done.notify_all();
        }
    }
}

/// Puts the calling thread in the utility quality-of-service class, below the default. The lexer's own threads run
/// there, and callers should do the same for the thread that calls into the lexer: it is not on the critical path,
/// and measured on the M5 Pro, seventeen busy threads at the default class delay Metal device creation from 23.3
/// to 31.3 ms (the device's own threads wait for cores), while at the utility class they cost 0.6 ms. Does nothing
/// off Apple platforms.
#[cfg(target_vendor = "apple")]
pub fn lower_current_thread_priority() {
    unsafe { libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_UTILITY, 0) };
}

#[cfg(not(target_vendor = "apple"))]
pub fn lower_current_thread_priority() {}
