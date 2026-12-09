//! A persistent spinning thread pool with a spin barrier, built on `std::thread` only.
//!
//! The parser runs as one job on all threads, with phases separated by barriers, so the cost of waking threads is
//! paid once per parse. Spawn the pool at process start (it overlaps file I/O) and keep it for the lexer and parser:
//! idle workers spin for `SPIN_BUDGET` after a job (so back-to-back stages see no wake-up latency), then park.
//! `std::thread::scope` would spawn 17 threads per parse (about 0.5 ms), which is a sixth of the whole budget.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::thread::{JoinHandle, Thread};
use std::time::{Duration, Instant};

/// How long an idle worker spins before it parks.
const SPIN_BUDGET: Duration = Duration::from_millis(20);

type Job = dyn Fn(usize) + Sync;
type JobRef<'a> = &'a (dyn Fn(usize) + Sync + 'a);

struct Shared {
    generation: AtomicU64,
    /// Points at a `&Job` on the broadcaster's stack while a job runs.
    job: AtomicPtr<&'static Job>,
    done: AtomicUsize,
    shutdown: AtomicBool,
    /// Set when a worker panicked; barriers and queue loops give up when they see it.
    abort: AtomicBool,
    parked: Vec<AtomicBool>,
    /// Serializes `broadcast` calls (one job at a time).
    job_lock: std::sync::Mutex<()>,
    panics: std::sync::Mutex<Vec<String>>,
}

pub struct Pool {
    shared: Arc<Shared>,
    handles: Vec<JoinHandle<()>>,
    threads: usize,
}

impl Pool {
    /// Starts `threads - 1` workers; the thread that calls `broadcast` is worker 0.
    pub fn new(threads: usize) -> Pool {
        let threads = threads.max(1);
        let shared = Arc::new(Shared {
            generation: AtomicU64::new(0),
            job: AtomicPtr::new(std::ptr::null_mut()),
            done: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            abort: AtomicBool::new(false),
            parked: (0..threads).map(|_| AtomicBool::new(false)).collect(),
            job_lock: Default::default(),
            panics: Default::default(),
        });
        let handles = (1..threads)
            .map(|id| {
                let s = shared.clone();
                std::thread::Builder::new().name(format!("eris-cpu-{id}")).spawn(move || worker_loop(s, id)).unwrap()
            })
            .collect();
        Pool { shared, handles, threads }
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    /// Flag that turns true when any worker panicked during the current job.
    pub fn abort_flag(&self) -> &AtomicBool {
        &self.shared.abort
    }

    /// Runs `f(worker id)` on every thread and returns when all are done. Fails with the panic messages if any
    /// worker panicked (the others are told to give up through [`Pool::abort_flag`]).
    pub fn broadcast(&self, f: &(dyn Fn(usize) + Sync)) -> Result<(), String> {
        let s = &*self.shared;
        let _one_job_at_a_time = s.job_lock.lock().unwrap_or_else(|e| e.into_inner());
        s.abort.store(false, Ordering::Relaxed);
        s.done.store(0, Ordering::Relaxed);
        // SAFETY: the pointer is only dereferenced by workers between the generation bump below and their `done`
        // increment, and this function does not return before all workers incremented `done`.
        let erased: &'static Job = unsafe { std::mem::transmute::<JobRef<'_>, &'static Job>(f) };
        let cell: &&'static Job = &erased;
        s.job.store(cell as *const &'static Job as *mut &'static Job, Ordering::Relaxed);
        s.generation.fetch_add(1, Ordering::SeqCst);
        for (id, p) in s.parked.iter().enumerate().skip(1) {
            if p.load(Ordering::SeqCst) {
                self.handles[id - 1].thread().unpark();
            }
        }
        run_one(s, f, 0);
        let mut spins = 0u32;
        while s.done.load(Ordering::Acquire) < self.threads - 1 {
            spin_or_yield(&mut spins);
        }
        s.job.store(std::ptr::null_mut(), Ordering::Relaxed);
        let panics = std::mem::take(&mut *s.panics.lock().unwrap());
        if panics.is_empty() { Ok(()) } else { Err(format!("CPU parser worker panicked: {}", panics.join("; "))) }
    }
}

fn run_one(s: &Shared, f: JobRef<'_>, id: usize) {
    if let Err(e) = catch_unwind(AssertUnwindSafe(|| f(id))) {
        let msg = e
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_else(|| "unknown panic".into());
        s.panics.lock().unwrap().push(msg);
        s.abort.store(true, Ordering::Release);
    }
}

fn worker_loop(s: Arc<Shared>, id: usize) {
    let mut seen = 0u64;
    let mut idle_since = Instant::now();
    let mut spins = 0u32;
    loop {
        let g = s.generation.load(Ordering::Acquire);
        if g != seen {
            seen = g;
            let job = s.job.load(Ordering::Relaxed);
            // SAFETY: see `broadcast`; `job` points at a live `&Job` until we bump `done`.
            let f: &Job = unsafe { *job };
            run_one(&s, f, id);
            s.done.fetch_add(1, Ordering::Release);
            idle_since = Instant::now();
            spins = 0;
            continue;
        }
        if s.shutdown.load(Ordering::Relaxed) {
            return;
        }
        if spins < 4096 || idle_since.elapsed() < SPIN_BUDGET {
            spin_or_yield(&mut spins);
        } else {
            s.parked[id].store(true, Ordering::SeqCst);
            if s.generation.load(Ordering::SeqCst) == seen && !s.shutdown.load(Ordering::SeqCst) {
                std::thread::park_timeout(Duration::from_millis(2));
            }
            s.parked[id].store(false, Ordering::SeqCst);
        }
    }
}

#[inline(always)]
fn spin_or_yield(spins: &mut u32) {
    *spins = spins.wrapping_add(1);
    if spins.is_multiple_of(1024) {
        std::thread::yield_now();
    } else {
        std::hint::spin_loop();
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        for h in &self.handles {
            let t: &Thread = h.thread();
            t.unpark();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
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
