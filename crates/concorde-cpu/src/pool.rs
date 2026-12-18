//! A persistent spin-then-park thread pool with a spin barrier, built on `std::thread` only.
//!
//! One job runs on all threads at once (the caller is worker 0), with phases separated by barriers, so the cost of
//! waking threads is paid once per job. Spawn the pool at process start (it overlaps file I/O) and keep it: idle
//! workers spin for [`PoolConfig::spin`] after a job (by default barely at all), then park until the next one.
//!
//! - Threads start in a tree (each starts two more), so a fresh process gets all its workers in a few spawn
//!   latencies and the calling thread pays for two spawns, not seventeen (`std::thread::scope` would spawn them per
//!   job, about 0.5 ms for 17 threads).
//! - Workers run in `PoolConfig::qos` (utility by default until the device has booted, `crate::after_boot`). See
//!   [`crate::qos`] for why this matters while Metal creates its device; [`Pool::set_qos`] raises a pool made before
//!   then.
//! - [`shared_pool`] is one process-wide pool, so the lexer and the parser do not each spin their own workers.
//! - [`Pool::run_claimed`] is for jobs whose threads take their work from a shared queue: the calling thread does not
//!   wait for workers that start after its own share is done (they skip the job). A broadcast waits for every worker,
//!   and the last ones start 60-70 us after it on a quiet machine, much later under load; with many short jobs (the
//!   front's expansion rounds) that wait was about 4 ms of the front.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{JoinHandle, Thread};
use std::time::{Duration, Instant};

use crate::barrier::{Barrier, spin_or_yield};
use crate::qos::Qos;

type Job = dyn Fn(usize) + Sync;
type JobRef<'a> = &'a (dyn Fn(usize) + Sync + 'a);

/// How a pool is built.
#[derive(Clone, Debug)]
pub struct PoolConfig {
    /// Total threads including the caller (at least 1).
    pub threads: usize,
    /// Class the workers run in; `None` inherits the class of the thread that spawned them. By default `Utility`
    /// until the device has booted (`crate::note_boot_done`), `UserInitiated` after.
    pub qos: Option<Qos>,
    /// How long an idle worker spins before it parks.
    pub spin: Duration,
    /// Worker thread names are `<name>-<id>`.
    pub name: &'static str,
}

impl PoolConfig {
    pub fn new(threads: usize) -> Self {
        Self { threads, spin: default_spin(threads), ..Self::default() }
    }
}

impl Default for PoolConfig {
    fn default() -> Self {
        let threads = crate::caps::Capabilities::global().cpu_threads;
        Self {
            threads,
            qos: Some(crate::qos::after_boot()),
            spin: default_spin(threads),
            name: "concorde-cpu",
        }
    }
}

/// Spin-before-park window for primary multi-core pools (`> 4` threads and not `beside`): spins briefly so tight
/// back-to-back waves stay in user space, while parking promptly so concurrent pools (`shared_pool`, `BESIDE_POOL`,
/// `BG_POOL`, `concorde-load`) hand cores to each other without oversubscription. Small pools (`<= 4` threads, e.g.
/// Cargo `build_script_build`s) and `beside` pools park immediately.
const ACTIVE_SPIN: Duration = Duration::from_micros(25);
const ACTIVE_PAUSE: Duration = Duration::from_micros(15);

/// Cache-line-isolated wrapper (Apple Silicon L1/L2 line = 128 B) eliminating false sharing between hot pool atomics.
#[repr(align(128))]
struct Padded<T>(T);

fn default_spin(threads: usize) -> Duration {
    if threads > 4 && !crate::qos::is_beside() { ACTIVE_SPIN } else { Duration::ZERO }
}

/// `Shared::entry`: the job's generation (its low 31 bits) above `CLAIMED`, then `CLOSED`, then the count of workers
/// inside a claimed job.
const TAG_SHIFT: u32 = 33;
const CLAIMED: u64 = 1 << 32;
const CLOSED: u64 = 1 << 31;
const ACTIVE: u64 = CLOSED - 1;

fn tag(generation: u64) -> u64 {
    (generation & ((1 << 31) - 1)) << TAG_SHIFT
}

struct Shared {
    n: usize,
    cfg: PoolConfig,
    generation: Padded<AtomicU64>,
    /// The current job's generation tag and kind and, for a claimed job (`run_claimed`), whether it is closed and how
    /// many workers are inside it. Written before `generation` is bumped.
    entry: Padded<AtomicU64>,
    /// Points at a `&Job` on the broadcaster's stack while a job runs.
    job: AtomicPtr<&'static Job>,
    done: Padded<AtomicUsize>,
    /// Bitmask of currently parked workers (`id < 64`), replacing byte-strided `Vec<AtomicBool>` false sharing and
    /// letting `publish()` skip all `unpark` checks with one atomic load when workers are awake.
    parked_mask: Padded<AtomicU64>,
    /// Overflow park flags only used when `n > 64`.
    parked_extra: Vec<AtomicBool>,
    /// Workers that registered their handle and started their children (tree start).
    started: AtomicUsize,
    shutdown: AtomicBool,
    /// Set when a worker panicked; barriers and queue loops give up when they see it.
    abort: AtomicBool,
    threads: Vec<OnceLock<Thread>>,
    handles: Mutex<Vec<JoinHandle<()>>>,
    /// Serializes `broadcast` calls (one job at a time).
    job_lock: Mutex<()>,
    panics: Mutex<Vec<String>>,
    barrier: Barrier,
}

pub struct Pool {
    shared: Arc<Shared>,
}

impl Pool {
    /// Starts `threads - 1` workers with the default configuration.
    pub fn new(threads: usize) -> Pool {
        Self::with_config(PoolConfig::new(threads))
    }

    pub fn with_config(cfg: PoolConfig) -> Pool {
        let n = cfg.threads.max(1);
        let shared = Arc::new(Shared {
            n,
            cfg,
            generation: Padded(AtomicU64::new(0)),
            entry: Padded(AtomicU64::new(0)),
            job: AtomicPtr::new(std::ptr::null_mut()),
            done: Padded(AtomicUsize::new(0)),
            parked_mask: Padded(AtomicU64::new(0)),
            parked_extra: (64..n).map(|_| AtomicBool::new(false)).collect(),
            started: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            abort: AtomicBool::new(false),
            threads: (0..n).map(|_| OnceLock::new()).collect(),
            handles: Mutex::new(Vec::new()),
            job_lock: Mutex::new(()),
            panics: Mutex::new(Vec::new()),
            barrier: Barrier::new(n),
        });
        spawn_children(&shared, 0);
        Pool { shared }
    }

    /// Number of threads including the caller.
    pub fn threads(&self) -> usize {
        self.shared.n
    }

    /// Flag that turns true when any worker panicked during the current job. Code that waits for another thread
    /// outside `barrier` checks it so that a panic ends the job instead of hanging it.
    pub fn abort_flag(&self) -> &AtomicBool {
        &self.shared.abort
    }

    /// Same as `abort_flag`.
    pub fn poisoned(&self) -> &AtomicBool {
        &self.shared.abort
    }

    /// Runs `f(worker id)` on every thread (id 0 on the calling thread) and returns when all are done. Fails with
    /// the panic messages if any invocation panicked (the others are told to give up through `abort_flag`).
    pub fn broadcast(&self, f: &(dyn Fn(usize) + Sync)) -> Result<(), String> {
        let s = &*self.shared;
        let _one_job_at_a_time = s.job_lock.lock().unwrap_or_else(|e| e.into_inner());
        s.abort.store(false, Ordering::Relaxed);
        s.barrier.reset();
        s.done.0.store(0, Ordering::Relaxed);
        // The fat pointer to the job lives in this frame for the whole call, in memory: workers read it through
        // `s.job` until their `done` increment. It must not be declared in the `if` below (its slot would be free to
        // reuse once the block ends, and a worker reading it later would call garbage: a crash that came and went with
        // unrelated changes to this function), and `black_box` at the end keeps the optimizer from treating it as dead
        // after its last visible use.
        // SAFETY: the pointer is only dereferenced by workers between the generation bump below and their `done`
        // increment, and this function does not return before all workers incremented `done`.
        let erased: &'static Job = unsafe { std::mem::transmute::<JobRef<'_>, &'static Job>(f) };
        let cell: &&'static Job = &erased;
        if s.n > 1 {
            s.job.store(cell as *const &'static Job as *mut &'static Job, Ordering::Relaxed);
            s.publish(0);
        }
        run_one(s, f, 0);
        let mut spins = 0u32;
        while s.done.0.load(Ordering::Acquire) < s.n - 1 {
            spin_or_yield(&mut spins);
        }
        s.job.store(std::ptr::null_mut(), Ordering::Relaxed);
        std::hint::black_box(cell);
        s.take_panics()
    }

    /// Runs `f(worker id)` on the calling thread (id 0) and on every worker that starts it before the calling thread's
    /// `f` returns; workers that start later skip it, and the call returns once the workers that started it are done.
    /// So `f` must take all its work from a shared queue that the calling thread drains too (any subset of the threads
    /// that includes the caller then does all of it), must not call [`Pool::barrier`], and must not need every id to
    /// run. Fails with the panic messages if any invocation panicked.
    pub fn broadcast_claimed(&self, f: &(dyn Fn(usize) + Sync)) -> Result<(), String> {
        let s = &*self.shared;
        let _one_job_at_a_time = s.job_lock.lock().unwrap_or_else(|e| e.into_inner());
        s.abort.store(false, Ordering::Relaxed);
        // SAFETY: as in `broadcast`: workers dereference the job only while counted in `entry`, and this function does
        // not return before that count is zero with the job closed (no worker can enter it afterwards).
        let erased: &'static Job = unsafe { std::mem::transmute::<JobRef<'_>, &'static Job>(f) };
        let cell: &&'static Job = &erased;
        if s.n > 1 {
            s.job.store(cell as *const &'static Job as *mut &'static Job, Ordering::Relaxed);
            s.publish(CLAIMED);
        }
        run_one(s, f, 0);
        if s.n > 1 {
            s.entry.0.fetch_or(CLOSED, Ordering::AcqRel);
            let mut spins = 0u32;
            while s.entry.0.load(Ordering::Acquire) & ACTIVE != 0 {
                spin_or_yield(&mut spins);
            }
            s.job.store(std::ptr::null_mut(), Ordering::Relaxed);
        }
        std::hint::black_box(cell);
        s.take_panics()
    }

    /// Like `broadcast_claimed`, but panics if any invocation panicked.
    pub fn run_claimed(&self, f: &(dyn Fn(usize) + Sync)) {
        if let Err(e) = self.broadcast_claimed(f) {
            panic!("{e}");
        }
    }

    /// Runs `f(i)` once for every `i` in `0..n`: the indices are claimed in order by the calling thread and the
    /// workers that join it (`run_claimed`), or all run on the calling thread when `n < par_min` or the pool has one
    /// thread (fewer items than that are not worth waking the pool). Panics if any invocation panicked.
    pub fn for_each_claimed(&self, n: usize, par_min: usize, f: impl Fn(usize) + Sync) {
        let next = AtomicUsize::new(0);
        let work = |_id: usize| {
            loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= n {
                    break;
                }
                f(i);
            }
        };
        if n >= par_min && self.shared.n > 1 {
            self.run_claimed(&work);
        } else {
            work(0);
        }
    }

    /// Like `broadcast`, but panics if any invocation panicked.
    pub fn run(&self, f: &(dyn Fn(usize) + Sync)) {
        if let Err(e) = self.broadcast(f) {
            panic!("{e}");
        }
    }

    /// Waits until every thread of the running job reached a barrier. Only call it from inside a job, the same
    /// number of times on every thread. Returns false if a worker panicked meanwhile (stop working).
    pub fn barrier(&self) -> bool {
        self.shared.barrier.wait(&self.shared.abort)
    }

    /// Puts every thread of the pool, **including the calling one**, in `qos` (a job of its own, a few
    /// microseconds per thread). Use it to raise the workers from utility to a higher class once the device is up.
    pub fn set_qos(&self, qos: Qos) {
        let _ = self.broadcast(&|_| {
            qos.set_current();
        });
    }

    /// Like `set_qos`, but the calling thread keeps its class.
    pub fn set_qos_others(&self, qos: Qos) {
        let _ = self.broadcast(&|id| {
            if id != 0 {
                qos.set_current();
            }
        });
    }
}

impl Shared {
    /// Starts the job whose pointer is in `job`: its entry word (`kind`: 0 or `CLAIMED`), the generation, then the
    /// parked workers are unparked.
    fn publish(&self, kind: u64) {
        let g = self.generation.0.load(Ordering::Relaxed) + 1;
        self.entry.0.store(tag(g) | kind, Ordering::SeqCst);
        self.generation.0.store(g, Ordering::SeqCst);
        let mut mask = self.parked_mask.0.load(Ordering::SeqCst);
        while mask != 0 {
            let id = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if let Some(t) = self.threads[id].get() {
                t.unpark();
            }
        }
        if !self.parked_extra.is_empty() {
            for (i, flag) in self.parked_extra.iter().enumerate() {
                if flag.load(Ordering::SeqCst)
                    && let Some(t) = self.threads[64 + i].get()
                {
                    t.unpark();
                }
            }
        }
    }

    fn take_panics(&self) -> Result<(), String> {
        let panics = std::mem::take(&mut *self.panics.lock().unwrap_or_else(|e| e.into_inner()));
        if panics.is_empty() { Ok(()) } else { Err(format!("CPU worker panicked: {}", panics.join("; "))) }
    }

    /// A worker's part of generation `g`: a broadcast it runs and counts in `done`; a claimed job it runs only if it
    /// can enter it (the job is still open).
    fn run_generation(&self, g: u64, id: usize) {
        let mut e = self.entry.0.load(Ordering::Acquire);
        if e & CLAIMED == 0 && e & !(CLAIMED | CLOSED | ACTIVE) == tag(g) {
            // SAFETY: see `broadcast`; `job` points at a live `&Job` until we bump `done`.
            let f: &Job = unsafe { *self.job.load(Ordering::Relaxed) };
            run_one(self, f, id);
            self.done.0.fetch_add(1, Ordering::Release);
            return;
        }
        // A claimed job: enter it unless it is closed (or over: a later job's entry is there).
        loop {
            if e & !(CLAIMED | CLOSED | ACTIVE) != tag(g) || e & CLOSED != 0 {
                return;
            }
            match self.entry.0.compare_exchange_weak(e, e + 1, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => break,
                Err(now) => e = now,
            }
        }
        // SAFETY: see `broadcast_claimed`; counted in `entry`, so the job is live until we leave.
        let f: &Job = unsafe { *self.job.load(Ordering::Relaxed) };
        run_one(self, f, id);
        self.entry.0.fetch_sub(1, Ordering::Release);
    }
}

/// One process-wide pool with the default configuration, started on first use. The lexer and the parser should use
/// this one instead of starting a spinning pool each.
pub fn shared_pool() -> &'static Pool {
    static POOL: OnceLock<Pool> = OnceLock::new();
    POOL.get_or_init(|| Pool::with_config(PoolConfig::default()))
}

fn run_one(s: &Shared, f: JobRef<'_>, id: usize) {
    let _span = crate::trace::span_with(|| format!("pool job ({})", s.cfg.name));
    if let Err(e) = catch_unwind(AssertUnwindSafe(|| f(id))) {
        let msg = e
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_else(|| "unknown panic".into());
        s.panics.lock().unwrap_or_else(|e| e.into_inner()).push(format!("worker {id}: {msg}"));
        s.abort.store(true, Ordering::Release);
    }
}

/// Starts the children `2 * id + 1` and `2 * id + 2` of worker `id` (worker 0 is the caller).
fn spawn_children(shared: &Arc<Shared>, id: usize) {
    for child in [2 * id + 1, 2 * id + 2] {
        if child < shared.n {
            let sh = shared.clone();
            let h = std::thread::Builder::new()
                .name(format!("{}-{child}", shared.cfg.name))
                .spawn(move || worker(sh, child))
                .expect("spawn CPU worker thread");
            shared.handles.lock().unwrap_or_else(|e| e.into_inner()).push(h);
        }
    }
}

fn worker(s: Arc<Shared>, id: usize) {
    if let Some(q) = s.cfg.qos {
        q.set_current();
    }
    let _ = s.threads[id].set(std::thread::current());
    spawn_children(&s, id);
    s.started.fetch_add(1, Ordering::Release);
    let mut seen = 0u64;
    let mut idle_since = Instant::now();
    let mut spins = 0u32;
    let mut yielded = false;
    let mut idle = crate::trace::Idle::pool(s.cfg.name);
    loop {
        let g = s.generation.0.load(Ordering::Acquire);
        if g != seen {
            seen = g;
            drop(idle);
            s.run_generation(g, id);
            idle_since = Instant::now();
            idle = crate::trace::Idle::pool(s.cfg.name);
            spins = 0;
            yielded = false;
            continue;
        }
        if s.shutdown.load(Ordering::Relaxed) {
            return;
        }
        // Pause up to `min(spin_budget, ACTIVE_PAUSE)` (reading the clock every 256 pauses), yield once before parking
        // if still within `spin_budget`, then park. During GPU boot (`!boot_done()`), utility-class workers park
        // immediately so they never contend with Metal device creation.
        spins = spins.wrapping_add(1);
        if (spins & 255) != 0 {
            std::hint::spin_loop();
            continue;
        }
        let spin_budget =
            if s.cfg.qos == Some(Qos::Utility) && !crate::qos::boot_done() { Duration::ZERO } else { s.cfg.spin };
        if spin_budget > Duration::ZERO {
            let elapsed = idle_since.elapsed();
            if elapsed < spin_budget.min(ACTIVE_PAUSE) {
                std::hint::spin_loop();
                continue;
            }
            if !yielded && elapsed < spin_budget {
                yielded = true;
                std::thread::yield_now();
                continue;
            }
        }
        // Dekker-style handshake with `broadcast`: announce parking, then re-check before sleeping. The
        // timeout is only a safety net.
        if id < 64 {
            s.parked_mask.0.fetch_or(1u64 << id, Ordering::SeqCst);
        } else {
            s.parked_extra[id - 64].store(true, Ordering::SeqCst);
        }
        if s.generation.0.load(Ordering::SeqCst) == seen && !s.shutdown.load(Ordering::SeqCst) {
            std::thread::park_timeout(Duration::from_millis(10));
        }
        if id < 64 {
            s.parked_mask.0.fetch_and(!(1u64 << id), Ordering::Relaxed);
        } else {
            s.parked_extra[id - 64].store(false, Ordering::Relaxed);
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        let s = &*self.shared;
        s.shutdown.store(true, Ordering::SeqCst);
        // Tree start: wait until every worker registered its children's handles, then join them all.
        let mut spins = 0u32;
        while s.started.load(Ordering::Acquire) < s.n - 1 {
            spin_or_yield(&mut spins);
        }
        for t in s.threads.iter().filter_map(|t| t.get()) {
            t.unpark();
        }
        let handles = std::mem::take(&mut *s.handles.lock().unwrap_or_else(|e| e.into_inner()));
        for h in handles {
            h.thread().unpark();
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_spin_gates_on_thread_count_and_beside() {
        crate::qos::set_beside(false);
        assert_eq!(PoolConfig::new(8).spin, ACTIVE_SPIN);
        assert_eq!(PoolConfig::new(4).spin, Duration::ZERO);
        assert_eq!(PoolConfig::new(1).spin, Duration::ZERO);
        crate::qos::set_beside(true);
        assert_eq!(PoolConfig::new(8).spin, Duration::ZERO);
        crate::qos::set_beside(false);
    }

    #[test]
    fn pool_and_queue_deterministic_across_chip_thread_counts() {
        const ITEMS: usize = 512;
        let expected_sum: usize = (0..ITEMS).map(|i| i * i + 1).sum();
        for &threads in &[1usize, 2, 4, 8, 12, 16] {
            let pool = Pool::new(threads);
            assert_eq!(pool.threads(), threads);

            // 1. `broadcast` with barrier synchronization: every worker touches its own slot twice.
            let seen: Vec<AtomicUsize> = (0..threads).map(|_| AtomicUsize::new(0)).collect();
            pool.broadcast(&|id| {
                seen[id].fetch_add(1, Ordering::Relaxed);
                assert!(pool.barrier());
                seen[id].fetch_add(10, Ordering::Relaxed);
            })
            .expect("broadcast");
            for (id, slot) in seen.iter().enumerate() {
                assert_eq!(slot.load(Ordering::Relaxed), 11, "threads={threads} worker={id}");
            }

            // 2. `run_claimed` + `UnitQueue`: every seed unit claimed and processed exactly once.
            let q = crate::queue::UnitQueue::new(ITEMS, ITEMS, threads).expect("UnitQueue");
            let order: Vec<u32> = (0..ITEMS as u32).collect();
            // SAFETY: single thread before workers run.
            unsafe { q.set_order(&order) };
            let total = AtomicUsize::new(0);
            let hits: Vec<AtomicUsize> = (0..ITEMS).map(|_| AtomicUsize::new(0)).collect();
            pool.run_claimed(&|_id| {
                while let Some((p, k)) = q.take(pool.abort_flag()) {
                    for off in 0..k {
                        let idx = q.unit_at(p + off).expect("seed unit") as usize;
                        hits[idx].fetch_add(1, Ordering::Relaxed);
                        total.fetch_add(idx * idx + 1, Ordering::Relaxed);
                    }
                    q.done(k);
                }
            });
            assert_eq!(total.load(Ordering::Relaxed), expected_sum, "threads={threads}");
            assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1), "threads={threads}");
        }
    }
}
