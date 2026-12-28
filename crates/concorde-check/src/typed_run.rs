//! `run_typed` with the import pipelined: chunks are checked on worker threads, and each chunk's new types are imported
//! into a copy of the caller's interner, in chunk order, as soon as the chunk and every earlier one are done, by the
//! thread that finds it next in order (`Imports`: the worker that checked it or an earlier one, or the calling thread
//! once the copy is made). Each imported chunk is then finished by whichever thread is free (`Finish`: the workers take such jobs
//! before their next chunk): its results rewritten into the caller's ids, their bodies moved in, each put in an `Arc`,
//! and added in chunk order to the maps lowering's session takes (`Shared`). The workers read the caller's interner,
//! which stays as it was until they are all done; the copy then takes its place. Chunks are imported in fixed chunk
//! order, so results and interned type ids are deterministic across thread counts.
//!
//! The param env table can be built beside the check (`run_typed_beside` with an `EnvLater`, filled by
//! `gpu::env::build_beside`): workers start on the caller's interner and build the envs they need themselves; at its
//! next chunk, each worker that sees the table filled starts a solver on the table's interner (the caller's plus the
//! envs' types) that reads the table. The import waits for the table and imports into a copy of the table's interner.
//! A chunk's delta names its own prefix (`merge::Delta::base`), and the delta of a chunk checked before the table holds
//! the env types it uses as new types, which the import finds in the destination: the same ids as if every chunk had
//! been checked with the table, so the results and the interner are those of building the table first.

use crate::ast::Body;
use crate::cx::{ChkScratch, Lang};
use crate::exec::{ChunkOut, ChunkPlan, TypedRun, Verdict, check_chunk_cpu, plan_chunks};
use crate::facts::Facts;
use crate::merge::{Base, Import, ImportState, Map};
use crate::stats::WaveStats;
use crate::typed::TypedBody;
use concorde_ty::solve_cpu::tcx::FxMap;
use concorde_ty::solve_cpu::{Solver, Tcx, World};
use std::collections::VecDeque;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, TryLockError};
use std::thread::JoinHandle;
use std::time::Instant;

fn bg_drops() -> &'static Mutex<Vec<JoinHandle<()>>> {
    static BG_DROPS: OnceLock<Mutex<Vec<JoinHandle<()>>>> = OnceLock::new();
    BG_DROPS.get_or_init(|| Mutex::new(Vec::new()))
}

/// Spawns a background drop task and tracks its handle so [`join_bg_drops`] (and root [`crate::session::Session`]
/// drop) can join it before process exit, preventing allocator/atexit races on short builds.
fn spawn_bg_drop(f: impl FnOnce() + Send + 'static) {
    let mut finished = Vec::new();
    {
        let mut g = bg_drops().lock().unwrap_or_else(|e| e.into_inner());
        let mut i = 0;
        while i < g.len() {
            if g[i].is_finished() {
                finished.push(g.swap_remove(i));
            } else {
                i += 1;
            }
        }
    }
    for h in finished {
        let _ = h.join();
    }
    let h = std::thread::spawn(f);
    bg_drops().lock().unwrap_or_else(|e| e.into_inner()).push(h);
}

/// Joins all pending background drop threads spawned by `run_typed` / `run_typed_shared`.
pub fn join_bg_drops() {
    let handles = {
        let mut g = bg_drops().lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *g)
    };
    for h in handles {
        let _ = h.join();
    }
}

/// A param env table built beside the check: its interner (the caller's plus the envs' types) and the table, or
/// `None` if building it failed.
pub type EnvLater = OnceLock<Option<(Tcx, crate::gpu::env::EnvTable)>>;

/// Work for the import thread on the interner the results are in, at a fixed point of the import (after the middle
/// chunk's, so the interner's ids do not depend on timing), while it has time to spare (the driver's signature consts'
/// check): the interner, the env table the workers read when it is not installed in the world, and the closure def
/// the import gives out next, which a check there takes its closures' numbers from and moves past them
/// (`Chk::closure_next`: the process-wide counter's numbers depend on how far the workers are, and the import's own
/// renumbering gives out the same range).
pub type AfterImport<'w> = dyn Fn(&mut Tcx, Option<concorde_ty::solve_cpu::EnvTable<'w>>, &mut u32) + Sync + 'w;

/// Runs `after` (if any) on `dst`; returns how many type and list words it added.
fn after_import<'w>(
    after: Option<&AfterImport<'w>>,
    dst: &mut Tcx,
    later: Option<&'w EnvLater>,
    next_closure: &mut u32,
) -> usize {
    let Some(a) = after else { return 0 };
    let _span = concorde_cpu::trace::span("check: work after the middle chunk's import");
    let n0 = dst.n_ents() + dst.pool_len();
    let table = later.and_then(|l| l.get()).and_then(|x| x.as_ref()).map(|(_, t)| t.view());
    a(dst, table, next_closure);
    dst.n_ents() + dst.pool_len() - n0
}

/// The results as lowering's session takes them (`Session::fill_shared`): each in an `Arc`, in body order, by def, and
/// the closures' owners.
#[derive(Default)]
pub struct Shared {
    pub ordered: Vec<Arc<TypedBody>>,
    pub by_def: FxMap<u32, Arc<TypedBody>>,
    /// Closure stand-in def -> (owner fn def, `E_CLOSURE` node).
    pub closures: FxMap<u32, (u32, u32)>,
}

impl Shared {
    fn reserve(&mut self, n: usize) {
        self.ordered.reserve(n);
        self.by_def.reserve(n + n / 4);
        self.closures.reserve(n / 8);
    }

    fn add(&mut self, tb: Arc<TypedBody>) {
        for c in &tb.closures {
            self.closures.insert(c.def, (tb.def, c.node));
        }
        self.by_def.insert(tb.def, tb.clone());
        self.ordered.push(tb);
    }
}

/// The bodies being checked, for the threads that read and then empty them chunk by chunk.
#[derive(Clone, Copy)]
struct Bodies(*mut Body);

// SAFETY: each chunk's bodies are read by the one worker that checks the chunk, then (after it handed over the chunk's
// results through `slots`, a mutex) emptied by the one thread that finishes the chunk; chunks are disjoint.
unsafe impl Send for Bodies {}
unsafe impl Sync for Bodies {}

/// The next chunk to commit into `Shared`, and the results.
struct Commit {
    next: usize,
    out: Shared,
}

/// Closes the finishing queue when dropped.
struct Closer<'a, 'b>(&'a Finish<'b>);

impl Drop for Closer<'_, '_> {
    fn drop(&mut self) {
        self.0.close();
    }
}

/// A chunk's results imported (each part with the map of its types into the destination's ids), to be finished.
struct Job {
    c: usize,
    parts: Vec<(Map, Vec<usize>, Vec<TypedBody>, bool)>,
}

/// The finishing of imported chunks, by whichever thread is free (the workers before each chunk they check and after
/// the last, the import thread after the last import): each result rewritten into the destination's ids, its body
/// moved in, put in an `Arc`; the chunks are then added to `Shared` in chunk order without blocking other workers
/// (`try_lock` on `commit`, just like `ImportCx`).
struct Finish<'a> {
    /// Jobs not yet taken, and whether the import is done.
    queue: Mutex<(VecDeque<Job>, bool)>,
    more: Condvar,
    queued: AtomicUsize,
    /// Per-chunk finished `Arc<TypedBody>` batches waiting to commit in order.
    ready: Mutex<Vec<Option<Vec<Arc<TypedBody>>>>>,
    /// Next chunk index to commit into `Shared` (read lock-free before trying `commit`).
    commit_next: AtomicUsize,
    commit: Mutex<Commit>,
    done_mu: Mutex<bool>,
    all_done: Condvar,
    bodies: Bodies,
    ranges: &'a [Range<usize>],
    /// Time spent finishing, summed over threads (ns).
    ns: AtomicU64,
    /// A thread panicked while importing: the chunks will not all be finished.
    failed: AtomicBool,
}

impl Finish<'_> {
    /// Gives up after a panic of a thread that imports: nobody waits for jobs or for the chunks any more.
    fn fail(&self) {
        self.failed.store(true, Ordering::SeqCst);
        self.close();
        *self.done_mu.lock().unwrap_or_else(|e| e.into_inner()) = true;
        self.all_done.notify_all();
    }

    fn push(&self, j: Job) {
        let mut g = self.queue.lock().unwrap();
        g.0.push_back(j);
        self.queued.fetch_add(1, Ordering::Release);
        drop(g);
        self.more.notify_one();
    }

    fn close(&self) {
        self.queue.lock().unwrap().1 = true;
        self.more.notify_all();
    }

    fn try_pop(&self) -> Option<Job> {
        if self.queued.load(Ordering::Acquire) == 0 {
            return None;
        }
        let mut g = self.queue.lock().unwrap();
        let j = g.0.pop_front();
        if j.is_some() {
            self.queued.fetch_sub(1, Ordering::Release);
        }
        j
    }

    /// The next job, waiting for one; `None` once the import is done and every job is taken.
    fn pop_wait(&self) -> Option<Job> {
        let mut g = self.queue.lock().unwrap();
        loop {
            if let Some(j) = g.0.pop_front() {
                self.queued.fetch_sub(1, Ordering::Release);
                return Some(j);
            }
            if g.1 {
                return None;
            }
            g = self.more.wait(g).unwrap();
        }
    }

    /// Commits every ready chunk in order into `Shared` unless another thread is committing (that one re-checks
    /// `ready[commit_next]` after dropping `commit` so no ready chunk is ever missed).
    fn try_commit(&self) {
        let n = self.ranges.len();
        loop {
            if self.commit_next.load(Ordering::SeqCst) >= n {
                return;
            }
            let Ok(mut g) = self.commit.try_lock() else { return };
            let mut done_all = false;
            loop {
                let c = g.next;
                if c >= n {
                    done_all = true;
                    break;
                }
                let batch = self.ready.lock().unwrap()[c].take();
                let Some(a) = batch else { break };
                for tb in a {
                    g.out.add(tb);
                }
                g.next = c + 1;
                self.commit_next.store(g.next, Ordering::SeqCst);
            }
            if g.next == n {
                done_all = true;
            }
            drop(g);
            if done_all {
                *self.done_mu.lock().unwrap() = true;
                self.all_done.notify_all();
                return;
            }
            let c = self.commit_next.load(Ordering::SeqCst);
            if c >= n || self.ready.lock().unwrap()[c].is_none() {
                return;
            }
        }
    }

    fn run(&self, j: Job) {
        struct FailGuard<'a, 'b>(&'a Finish<'b>, bool);
        impl Drop for FailGuard<'_, '_> {
            fn drop(&mut self) {
                if !self.1 {
                    self.0.fail();
                }
            }
        }
        let mut guard = FailGuard(self, false);
        let t = Instant::now();
        let _span = concorde_cpu::trace::span("check: finish a chunk");
        let lo = self.ranges[j.c].start;
        let mut arcs = Vec::with_capacity(self.ranges[j.c].len());
        for (m, idx, typed, later) in j.parts {
            for (pos, (k, mut tb)) in idx.into_iter().zip(typed).enumerate() {
                m.body_at(pos, &mut tb);
                // SAFETY: a body of chunk `j.c` (`k` indexes the chunk), which its worker no longer reads (it handed the
                // chunk's results over) and no other thread touches (one job per chunk).
                let b = std::mem::take(unsafe { &mut *self.bodies.0.add(lo + k) });
                // A body the result already holds a copy of is freed here, on this thread.
                if later {
                    tb.body = b;
                }
                arcs.push(Arc::new(tb));
            }
        }
        self.ready.lock().unwrap()[j.c] = Some(arcs);
        if self.commit_next.load(Ordering::SeqCst) == j.c {
            self.try_commit();
        }
        self.ns.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        guard.1 = true;
    }

    /// Finishes jobs until there are none left (the import is done), then waits for the other threads' jobs.
    fn drain(&self) -> Shared {
        while let Some(j) = self.pop_wait() {
            self.run(j);
        }
        self.try_commit();
        let _span = concorde_cpu::trace::span("check: wait for the last chunks to finish");
        let mut g = self.done_mu.lock().unwrap();
        while !*g && !self.failed.load(Ordering::SeqCst) {
            g = self.all_done.wait(g).unwrap();
        }
        drop(g);
        std::mem::take(&mut self.commit.lock().unwrap().out)
    }
}

/// The import of the checked chunks into the destination interner, in chunk order.
struct Imports {
    dst: Tcx,
    imp: ImportState,
    imp_stack: Vec<u32>,
    /// The next chunk to import.
    next: usize,
    verdicts: Vec<Verdict>,
    stats: WaveStats,
    ms: f64,
    /// Type and list words the work after the middle chunk added (`AfterImport`).
    sig_words: usize,
}

/// The import, done by whichever thread finds the next chunk in order checked: a worker right after it checked a chunk,
/// or the calling thread once it made the destination (a copy of the interner the workers read, or of the env table's).
/// No thread has to be scheduled for it (an import thread of its own lagged 3-6 ms behind the workers under load).
struct ImportCx<'a, 'w> {
    /// `None` until the calling thread made the destination.
    state: Mutex<Option<Imports>>,
    /// `Imports::next`, read without the lock.
    next: AtomicUsize,
    states: &'a [AtomicU8],
    slots: &'a Mutex<Vec<Option<ChunkOut>>>,
    ranges: &'a [Range<usize>],
    fin: &'a Finish<'a>,
    after: Option<&'a AfterImport<'w>>,
    later: Option<&'w EnvLater>,
}

impl ImportCx<'_, '_> {
    /// Imports every chunk that is checked and next in order, unless another thread is at it: that one looks for this
    /// thread's chunk itself after it lets go.
    fn run(&self) {
        let n = self.ranges.len();
        let first = self.next.load(Ordering::SeqCst);
        if first >= n || self.states[first].load(Ordering::SeqCst) != crate::gpu2::co_check::DONE {
            return;
        }
        // A panic here leaves chunks unimported: the threads waiting for them are let go.
        struct Guard<'g>(&'g Finish<'g>);
        impl Drop for Guard<'_> {
            fn drop(&mut self) {
                if std::thread::panicking() {
                    self.0.fail();
                }
            }
        }
        let _guard = Guard(self.fin);
        loop {
            let mut g = match self.state.try_lock() {
                Ok(g) => g,
                Err(TryLockError::WouldBlock | TryLockError::Poisoned(_)) => return,
            };
            let Some(st) = g.as_mut() else { return };
            let mut old_deltas = Vec::new();
            while st.next < n && self.states[st.next].load(Ordering::SeqCst) == crate::gpu2::co_check::DONE {
                let Some(out) = self.slots.lock().unwrap()[st.next].take() else { break };
                self.import(st, out, &mut old_deltas);
                st.next += 1;
                self.next.store(st.next, Ordering::SeqCst);
                if st.next == n {
                    self.fin.close();
                }
            }
            drop(g);
            drop(old_deltas);
            let c = self.next.load(Ordering::SeqCst);
            if c >= n || self.states[c].load(Ordering::SeqCst) != crate::gpu2::co_check::DONE {
                return;
            }
        }
    }

    /// Imports chunk `st.next` (checked: `out`) and queues its finishing; after the middle chunk, runs `after`.
    fn import(&self, st: &mut Imports, (parts, stats): ChunkOut, old_deltas: &mut Vec<crate::merge::Delta>) {
        let _span = concorde_cpu::trace::span("check: import a chunk");
        let c = st.next;
        st.stats.merge(&stats);
        let t = Instant::now();
        let lo = self.ranges[c].start;
        let mut job = Job { c, parts: Vec::with_capacity(parts.len()) };
        let mut imp = Import::resume_with_stack(&mut st.dst, st.imp, std::mem::take(&mut st.imp_stack));
        for mut p in parts {
            let m = imp.chunk_take(&mut p.delta);
            old_deltas.push(p.delta);
            for (&k, v) in p.idx.iter().zip(p.verdicts) {
                st.verdicts[lo + k] = v;
            }
            job.parts.push((m, p.idx, p.typed, p.body_later));
        }
        (st.imp, st.imp_stack) = imp.into_parts();
        self.fin.push(job);
        st.ms += t.elapsed().as_secs_f64() * 1e3;
        if c == self.ranges.len() / 2 {
            st.sig_words = after_import(self.after, &mut st.dst, self.later, st.imp.next_closure_mut());
        }
    }
}

/// Checks `bodies` on `threads` workers (chunks of at most `max_nodes` nodes / `max_bodies` bodies, each worker with its
/// own copy of `tcx`) and moves every result into `tcx`: chunk deltas are imported in chunk order (so the ids do not
/// depend on thread timing), beside the workers. Closure stand-in defs are renumbered from `w.defs.len()` in the same
/// order.
pub fn run_typed(
    f: &Facts,
    w: &World,
    tcx: &mut Tcx,
    bodies: Vec<Body>,
    threads: usize,
    max_nodes: usize,
    max_bodies: usize,
) -> TypedRun {
    let (r, new) = run_typed_beside(f, w, tcx, bodies, threads, max_nodes, max_bodies, None);
    // The interner the workers read is replaced by the one the chunks were imported into; freeing it is left to a
    // tracked background thread (`join_bg_drops`).
    let old = std::mem::replace(tcx, new);
    spawn_bg_drop(move || drop(old));
    r
}

/// `run_typed` leaving `tcx` as it is: returns the interner the results are in (a copy of `tcx`, or of the env table's
/// interner when `later` is given, with the chunks' types). With `later`, the table is filled meanwhile by another
/// thread (see the module comment); it must be filled eventually, the import waits for it.
#[allow(clippy::too_many_arguments)]
pub fn run_typed_beside<'w>(
    f: &'w Facts,
    w: &'w World,
    tcx: &'w Tcx,
    bodies: Vec<Body>,
    threads: usize,
    max_nodes: usize,
    max_bodies: usize,
    later: Option<&'w EnvLater>,
) -> (TypedRun, Tcx) {
    let (mut r, sh, dst) = run_typed_shared(f, w, tcx, bodies, threads, max_nodes, max_bodies, later, None);
    let Shared { ordered, by_def, closures } = sh;
    drop((by_def, closures));
    r.typed = ordered.into_iter().map(|a| Arc::try_unwrap(a).unwrap_or_else(|_| unreachable!("one owner"))).collect();
    (r, dst)
}

/// Stack size for persistent checker worker threads (64 MiB; avoids 256 MiB × 17 per-build VM churn).
const CHECK_STACK: usize = 64 << 20;
const CHECK_FAN: usize = 4;

/// Persistent reusable worker pool for `run_typed_shared` (parked between builds so type checking pays 0 ms of OS
/// thread creation/destruction and 0 stack `munmap` overhead).
struct CheckPool {
    run_lock: Mutex<()>,
    state: Arc<PoolState>,
}

struct PoolState {
    mu: Mutex<PoolInner>,
    wake: Condvar,
    done: Condvar,
}

#[derive(Default)]
struct PoolInner {
    spawned: usize,
    epoch: u64,
    active: usize,
    remaining: usize,
    /// `*const &(dyn Fn(usize) + Sync)` valid while `remaining > 0`.
    job: usize,
}

impl CheckPool {
    fn global() -> &'static CheckPool {
        static POOL: OnceLock<CheckPool> = OnceLock::new();
        POOL.get_or_init(|| CheckPool {
            run_lock: Mutex::new(()),
            state: Arc::new(PoolState { mu: Mutex::default(), wake: Condvar::new(), done: Condvar::new() }),
        })
    }

    fn worker_loop(state: Arc<PoolState>, id: usize, mut my_epoch: u64) {
        concorde_cpu::Qos::UserInitiated.set_current();
        loop {
            let job_addr = {
                let mut g = state.mu.lock().unwrap_or_else(|e| e.into_inner());
                while g.epoch == my_epoch {
                    g = state.wake.wait(g).unwrap_or_else(|e| e.into_inner());
                }
                my_epoch = g.epoch;
                if id >= g.active {
                    continue;
                }
                g.job
            };
            // SAFETY: `run` keeps `&body` and its borrowed environment alive until `remaining` reaches 0 (`FinishGuard`).
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
                let f = &*(job_addr as *const &(dyn Fn(usize) + Sync));
                f(id);
            }));
            let mut g = state.mu.lock().unwrap_or_else(|e| e.into_inner());
            g.remaining -= 1;
            if g.remaining == 0 {
                state.done.notify_all();
            }
        }
    }

    fn spawn_range(&self, lo: usize, hi: usize, start_epoch: u64) {
        if lo >= hi {
            return;
        }
        let count = hi - lo;
        let fan = CHECK_FAN.min(count);
        for g in 0..fan {
            let st = self.state.clone();
            let first = lo + g;
            std::thread::Builder::new()
                .name(format!("concorde-check-{first}"))
                .stack_size(CHECK_STACK)
                .spawn(move || {
                    for id in (first + fan..hi).step_by(fan) {
                        let st2 = st.clone();
                        std::thread::Builder::new()
                            .name(format!("concorde-check-{id}"))
                            .stack_size(CHECK_STACK)
                            .spawn(move || Self::worker_loop(st2, id, start_epoch))
                            .expect("checker thread");
                    }
                    Self::worker_loop(st, first, start_epoch);
                })
                .expect("checker thread");
        }
    }

    fn warm(&self, n: usize) {
        if n == 0 {
            return;
        }
        let (lo, start_epoch) = {
            let mut g = self.state.mu.lock().unwrap_or_else(|e| e.into_inner());
            let old = g.spawned;
            if n <= old {
                return;
            }
            g.spawned = n;
            (old, g.epoch)
        };
        self.spawn_range(lo, n, start_epoch);
    }

    fn run<R>(&self, n: usize, body: &(dyn Fn(usize) + Sync), on_wait: impl FnOnce() -> R) -> R {
        if n == 0 {
            return on_wait();
        }
        struct FinishGuard<'a>(&'a PoolState);
        impl Drop for FinishGuard<'_> {
            fn drop(&mut self) {
                let mut g = self.0.mu.lock().unwrap_or_else(|e| e.into_inner());
                while g.remaining > 0 {
                    g = self.0.done.wait(g).unwrap_or_else(|e| e.into_inner());
                }
                g.job = 0;
            }
        }
        let _run_guard = self.run_lock.lock().unwrap_or_else(|e| e.into_inner());
        let (lo, start_epoch) = {
            let mut g = self.state.mu.lock().unwrap_or_else(|e| e.into_inner());
            let old = g.spawned;
            if n > old {
                g.spawned = n;
            }
            (old, g.epoch)
        };
        if n > lo {
            self.spawn_range(lo, n, start_epoch);
        }
        let job_addr = (&body as *const &(dyn Fn(usize) + Sync)) as usize;
        let _finish = FinishGuard(&self.state);
        {
            let mut g = self.state.mu.lock().unwrap_or_else(|e| e.into_inner());
            g.active = n;
            g.remaining = n;
            g.job = job_addr;
            g.epoch = start_epoch + 1;
            self.state.wake.notify_all();
        }
        on_wait()
    }
}

/// Ensures at least `threads` persistent type-checker worker threads are spawned and parked ahead of `run_typed`.
pub fn warm_pool(threads: usize) {
    CheckPool::global().warm(threads);
}

/// Claims the next unclaimed heavy/giant chunk from LPT-sorted `heavy` before CPU workers sweep `0..n_chunks`.
fn claim_heavy(states: &[AtomicU8], heavy: &[usize], next: &AtomicUsize) -> Option<usize> {
    loop {
        let i = next.fetch_add(1, Ordering::Relaxed);
        if i >= heavy.len() {
            return None;
        }
        let c = heavy[i];
        if states[c]
            .compare_exchange(
                crate::gpu2::co_check::UNCLAIMED,
                crate::gpu2::co_check::CLAIMED,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
        {
            return Some(c);
        }
    }
}

/// `run_typed_beside` with the results as lowering's session takes them (`Shared`; `TypedRun::typed` is left empty):
/// each chunk is rewritten into the destination's ids, its bodies moved in and its results put in `Arc`s as soon as it
/// is imported (`Finish`), so little is left after the last chunk. `after` runs on the interner after the middle
/// chunk's import (`AfterImport`).
#[allow(clippy::too_many_arguments)]
pub fn run_typed_shared<'w>(
    f: &'w Facts,
    w: &'w World,
    tcx: &'w Tcx,
    mut bodies: Vec<Body>,
    threads: usize,
    max_nodes: usize,
    max_bodies: usize,
    later: Option<&'w EnvLater>,
    after: Option<&AfterImport<'w>>,
) -> (TypedRun, Shared, Tcx) {
    let lang = Lang::new(f);
    let gpu_enabled = crate::gpu2::co_check::enabled() && bodies.len() >= 4;
    // Single-pass node-budgeted single-crate chunking + LPT mega-bodies (>= 2048 nodes) + lightweight immutable
    // `(def, ret_override)` metadata for `< 256`-node chunks (evaluated lazily on the GPU feeder thread so CPU
    // workers wake immediately without waiting on `no_preds`/`is_closed`).
    let ChunkPlan { ranges, heavy, gpu_meta, gpu_meta_ranges, any_gpu_cand } =
        plan_chunks(&bodies, &f.krate, max_nodes, max_bodies, gpu_enabled);
    let n_chunks = ranges.len();
    let gpu_on = gpu_enabled && n_chunks >= 4 && any_gpu_cand;
    let n = bodies.len();
    let base = Base::of(tcx);
    // Zero-thread-spawn inline fast path for 0–1 chunks without GPU (every Cargo `build.rs` crate and small
    // standalone programs): avoids spawning a 64 MiB-stack `CheckPool` OS thread and a `spawn_bg_drop` thread
    // while keeping interner IDs, closure renumbering, `EnvLater`, and `AfterImport` bit-identical.
    if n_chunks <= 1 && !gpu_on {
        let t0 = Instant::now();
        let (from, table): (&Tcx, Option<concorde_ty::solve_cpu::EnvTable<'w>>) = match later {
            Some(l) => {
                let _span = concorde_cpu::trace::span("check: wait for the env table");
                match l.wait().as_ref() {
                    Some((t, tab)) => (t, Some(tab.view())),
                    None => (tcx, None),
                }
            }
            None => (tcx, None),
        };
        let mut dst = from.clone();
        let n_before = dst.n_ents() + dst.pool_len();
        let mut imp_state = Import::new(&mut dst, base, w.defs.len() as u32).state();
        if n_chunks == 0 {
            let sig_words = after_import(after, &mut dst, later, imp_state.next_closure_mut());
            crate::closure::note_closures_used(imp_state.closures_taken());
            let new_types = dst.n_ents() + dst.pool_len() - n_before - sig_words;
            let run = TypedRun {
                typed: vec![],
                verdicts: vec![],
                stats: WaveStats::default(),
                check_ms: t0.elapsed().as_secs_f64() * 1e3,
                import_ms: 0.0,
                fix_ms: 0.0,
                setup_ms: 0.0,
                panics: 0,
                chunks: 0,
                new_types,
            };
            return (run, Shared::default(), dst);
        }
        let ts = Instant::now();
        let mut solver = Some(match table {
            Some(t) => Solver::with_envs(w, from.clone(), t),
            None => Solver::new(w, from.clone()),
        });
        let setup_ms = ts.elapsed().as_secs_f64() * 1e3;
        let mut scratch: Option<ChkScratch> = None;
        let local: Vec<usize> = (0..n).collect();
        let panics = AtomicUsize::new(0);
        let (parts, stats) =
            check_chunk_cpu(f, w, from, table, &lang, &bodies, &mut solver, &mut scratch, &local, &panics);
        let check_ms = t0.elapsed().as_secs_f64() * 1e3;
        drop((solver, scratch));
        let ti = Instant::now();
        let mut verdicts = vec![Verdict::Clean; n];
        let mut jobs = Vec::with_capacity(parts.len());
        let mut imp = Import::resume_with_stack(&mut dst, imp_state, Vec::new());
        for mut p in parts {
            let m = imp.chunk_take(&mut p.delta);
            for (&k, v) in p.idx.iter().zip(p.verdicts) {
                verdicts[k] = v;
            }
            jobs.push((m, p.idx, p.typed, p.body_later));
        }
        (imp_state, _) = imp.into_parts();
        let import_ms = ti.elapsed().as_secs_f64() * 1e3;
        let sig_words = after_import(after, &mut dst, later, imp_state.next_closure_mut());
        crate::closure::note_closures_used(imp_state.closures_taken());
        let tf = Instant::now();
        let mut shared = Shared::default();
        shared.reserve(n);
        for (m, idx, typed, body_later) in jobs {
            for (pos, (k, mut tb)) in idx.into_iter().zip(typed).enumerate() {
                m.body_at(pos, &mut tb);
                if body_later {
                    tb.body = std::mem::take(&mut bodies[k]);
                }
                shared.add(Arc::new(tb));
            }
        }
        let fix_ms = tf.elapsed().as_secs_f64() * 1e3;
        let new_types = dst.n_ents() + dst.pool_len() - n_before - sig_words;
        let run = TypedRun {
            typed: vec![],
            verdicts,
            stats,
            check_ms,
            import_ms,
            fix_ms,
            setup_ms,
            panics: panics.load(Ordering::Relaxed),
            chunks: 1,
            new_types,
        };
        return (run, shared, dst);
    }
    let threads = threads.clamp(1, n_chunks.max(1));
    let heavy_workers = heavy.len().min(threads / 2);
    let states: Vec<AtomicU8> = (0..n_chunks).map(|_| AtomicU8::new(crate::gpu2::co_check::UNCLAIMED)).collect();
    let slots: Mutex<Vec<Option<ChunkOut>>> = Mutex::new((0..n_chunks).map(|_| None).collect());
    let setup = Mutex::new(0f64);
    let panics = AtomicUsize::new(0);
    let fin = Finish {
        queue: Mutex::new((VecDeque::new(), false)),
        more: Condvar::new(),
        queued: AtomicUsize::new(0),
        ready: Mutex::new((0..n_chunks).map(|_| None).collect()),
        commit_next: AtomicUsize::new(0),
        commit: Mutex::new(Commit { next: 0, out: Shared::default() }),
        done_mu: Mutex::new(n_chunks == 0),
        all_done: Condvar::new(),
        bodies: Bodies(bodies.as_mut_ptr()),
        ranges: &ranges,
        ns: AtomicU64::new(0),
        failed: AtomicBool::new(false),
    };
    let icx = ImportCx {
        state: Mutex::new(None),
        next: AtomicUsize::new(0),
        states: &states,
        slots: &slots,
        ranges: &ranges,
        fin: &fin,
        after,
        later,
    };
    // The workers' solvers (their interner copies and caches: tens of MB each), freed on a thread of their own after
    // the check rather than by the workers on their way out, which the check's end waited for (about 0.8 ms).
    let graves: Mutex<Vec<concorde_ty::solve_cpu::Owned>> = Mutex::new(Vec::with_capacity(2 * (threads + 1)));
    let scratch_graves: Mutex<Vec<ChkScratch>> = Mutex::new(Vec::with_capacity(threads + 1));
    let gpu_graves: Mutex<Vec<crate::gpu2::co_check::GpuTcx>> = Mutex::new(Vec::new());
    let t0 = Instant::now();
    // When the last worker stopped checking (ns after `t0`).
    let check_ns = AtomicU64::new(0);
    let (n_before, shared) = {
        use crate::gpu2::co_check;
        co_check::reset_stats();
        let shared: &Tcx = tcx;
        let (lang, ranges, fin, icx) = (&lang, &ranges, &fin, &icx);
        let use_gpu = gpu_on;
        let n_gpu = usize::from(use_gpu);
        let cpu_threads = threads;
        let gpu_base_epoch = if n_gpu > 0 { co_check::next_base_epoch() } else { 0 };
        let heavy_next = AtomicUsize::new(0);
        let cpu_next = AtomicUsize::new(0);
        let gpu_next = AtomicUsize::new(n_chunks);
        let n_workers = if n_chunks == 0 { 0 } else { cpu_threads + n_gpu };
        let left = AtomicUsize::new(n_workers);
        let (slots, setup, panics) = (&slots, &setup, &panics);
        let (states, heavy, gpu_meta, gpu_meta_ranges) = (&states[..], &heavy[..], &gpu_meta[..], &gpu_meta_ranges[..]);
        let (heavy_next, cpu_next, gpu_next, left, check_ns) = (&heavy_next, &cpu_next, &gpu_next, &left, &check_ns);
        let (graves, scratch_graves, gpu_graves) = (&graves, &scratch_graves, &gpu_graves);
        fn switch_env<'u, 'a>(
            w: &'u World,
            later: Option<&'u EnvLater>,
            graves: &Mutex<Vec<concorde_ty::solve_cpu::Owned>>,
            on: &mut (&'u Tcx, Option<concorde_ty::solve_cpu::EnvTable<'u>>),
            solver: &mut Option<Solver<'a>>,
            scratch: &mut Option<ChkScratch>,
        ) -> Option<&'u Tcx>
        where
            'u: 'a,
        {
            if on.1.is_some() {
                return None;
            }
            let Some(Some((t, table))) = later.and_then(|l| l.get()) else { return None };
            let s = Solver::with_envs(w, t.clone(), table.view());
            // (The solver it replaces is freed after the check, not here: `graves`.)
            if let Some(old) = solver.replace(s) {
                graves.lock().unwrap().push(old.into_owned());
            }
            if let Some(sc) = scratch.as_mut() {
                sc.infer_ty0.clear();
                sc.infer_ty1.clear();
                sc.warm_krate = None;
            }
            *on = (t, Some(table.view()));
            Some(t)
        }
        fn finish_worker(
            solver: Option<Solver<'_>>,
            scratch: Option<ChkScratch>,
            graves: &Mutex<Vec<concorde_ty::solve_cpu::Owned>>,
            scratch_graves: &Mutex<Vec<ChkScratch>>,
            left: &AtomicUsize,
            check_ns: &AtomicU64,
            t0: Instant,
        ) {
            if let Some(s) = solver {
                graves.lock().unwrap().push(s.into_owned());
            }
            if let Some(sc) = scratch {
                scratch_graves.lock().unwrap().push(sc);
            }
            if left.fetch_sub(1, Ordering::AcqRel) == 1 {
                check_ns.store(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
        }
        let worker = |w_idx: usize| {
            if w_idx < cpu_threads {
                // Only `heavy_workers` (`<= threads / 2`) drain LPT `heavy` chunks first; the rest immediately sweep
                // `0, 1, 2, ...` from t=0 so `ImportCx` streams in-order imports with zero tail.
                let heavy_first = w_idx < heavy_workers;
                let ts = Instant::now();
                let span = concorde_cpu::trace::span("check worker");
                // If `EnvLater` is already ready at worker start, build directly on its interner instead of cloning
                // `shared` and throwing it away on chunk 0.
                let (mut solver, mut on): (Option<Solver>, (&Tcx, Option<concorde_ty::solve_cpu::EnvTable>)) =
                    if let Some(Some((t, table))) = later.and_then(|l| l.get()) {
                        (Some(Solver::with_envs(w, t.clone(), table.view())), (t, Some(table.view())))
                    } else {
                        (Some(Solver::new(w, shared.clone())), (shared, None))
                    };
                let mut scratch: Option<ChkScratch> = None;
                let mut local: Vec<usize> = Vec::with_capacity(96);
                *setup.lock().unwrap() += ts.elapsed().as_secs_f64() * 1e3;
                loop {
                    concorde_cpu::chaos::pause();
                    if let Some(j) = fin.try_pop() {
                        fin.run(j);
                        continue;
                    }
                    let next_c = if heavy_first {
                        claim_heavy(states, heavy, heavy_next)
                            .or_else(|| co_check::claim_front(states, cpu_next))
                    } else {
                        co_check::claim_front(states, cpu_next)
                            .or_else(|| claim_heavy(states, heavy, heavy_next))
                    };
                    let Some(c) = next_c else {
                        break;
                    };
                    if on.1.is_none() {
                        let ts = Instant::now();
                        if switch_env(w, later, graves, &mut on, &mut solver, &mut scratch).is_some() {
                            *setup.lock().unwrap() += ts.elapsed().as_secs_f64() * 1e3;
                        }
                    }
                    let span = concorde_cpu::trace::span("check chunk");
                    let r = ranges[c].clone();
                    // SAFETY: chunk `c` was exclusively claimed via `states[c]` CAS; only this worker reads its
                    // bodies until it hands the chunk's results over below, after which finishing empties them.
                    let part: &[Body] = unsafe { std::slice::from_raw_parts(fin.bodies.0.add(r.start), r.len()) };
                    local.clear();
                    local.extend(0..r.len());
                    let out = check_chunk_cpu(
                        f,
                        w,
                        on.0,
                        on.1,
                        lang,
                        part,
                        &mut solver,
                        &mut scratch,
                        &local,
                        panics,
                    );
                    drop(span);
                    slots.lock().unwrap()[c] = Some(out);
                    states[c].store(co_check::DONE, Ordering::SeqCst);
                    // The chunk, and those after it already checked, if it is the next to import.
                    icx.run();
                }
                finish_worker(solver, scratch, graves, scratch_graves, left, check_ns, t0);
                drop(span);
            } else {
                let span = concorde_cpu::trace::span("check gpu feeder");
                let mut solver: Option<Solver> = None;
                let mut scratch: Option<ChkScratch> = None;
                let mut gpu_tcx = co_check::GpuTcx::new(shared, gpu_base_epoch);
                let mut on: (&Tcx, Option<concorde_ty::solve_cpu::EnvTable>) =
                    if let Some(Some((t, table))) = later.and_then(|l| l.get()) {
                        (t, Some(table.view()))
                    } else {
                        (shared, None)
                    };
                loop {
                    concorde_cpu::chaos::pause();
                    if let Some(j) = fin.try_pop() {
                        fin.run(j);
                        continue;
                    }
                    let min_remain = (cpu_threads * 2).min(n_chunks / 2);
                    let claimed = co_check::claim_back_gpu_lazy(
                        states,
                        cpu_next,
                        gpu_next,
                        co_check::GPU_BATCH_CHUNKS,
                        min_remain,
                        |c| {
                            let mr = gpu_meta_ranges[c].clone();
                            !mr.is_empty()
                                && co_check::is_meta_gpu_suitable(f, w, shared, &gpu_meta[mr], ranges[c].len())
                        },
                    );
                    if claimed.is_empty() {
                        break;
                    }
                    // Switch only the CPU fallback `solver` to `EnvLater`; keep `gpu_tcx` on its initial prefix so
                    // `PunifyGpu` never resets its epoch and re-uploads the ~6.5 MiB base type table mid-run.
                    let _ = switch_env(w, later, graves, &mut on, &mut solver, &mut scratch);
                    // SAFETY: every chunk `c` in `claimed` was exclusively claimed via `states[c]` CAS; no other
                    // thread reads or writes its bodies until its results are placed in `slots` below.
                    let batch: Vec<(usize, &[Body])> = claimed
                        .iter()
                        .map(|&c| {
                            let r = ranges[c].clone();
                            (c, unsafe { std::slice::from_raw_parts(fin.bodies.0.add(r.start), r.len()) })
                        })
                        .collect();
                    let done = co_check::check_chunks_hybrid(
                        f,
                        w,
                        on,
                        lang,
                        &batch,
                        &mut gpu_tcx,
                        &mut solver,
                        &mut scratch,
                        panics,
                    );
                    {
                        let mut sl = slots.lock().unwrap();
                        for (c, out) in done {
                            sl[c] = Some(out);
                            states[c].store(co_check::DONE, Ordering::SeqCst);
                        }
                    }
                    icx.run();
                }
                gpu_graves.lock().unwrap().push(gpu_tcx);
                finish_worker(solver, scratch, graves, scratch_graves, left, check_ns, t0);
                drop(span);
            }
            // The chunks still to finish.
            while let Some(j) = fin.pop_wait() {
                fin.run(j);
            }
        };
        CheckPool::global().run(n_workers, &worker, || {
            // This thread: reserve `Shared` capacity while workers are already running, build the import's destination,
            // then import checked chunks and finish chunks alongside the workers.
            // The queue is closed however this ends (the workers then stop waiting for jobs).
            let close = Closer(fin);
            fin.commit.lock().unwrap().out.reserve(n);
            let from = match later {
                Some(l) => {
                    let _span = concorde_cpu::trace::span("check: wait for the env table");
                    l.wait().as_ref().map_or(shared, |(t, _)| t)
                }
                None => shared,
            };
            let mut dst = {
                let _span = concorde_cpu::trace::span("check: copy the interner for the import");
                from.clone()
            };
            let n_before = dst.n_ents() + dst.pool_len();
            let imp = Import::new(&mut dst, base, w.defs.len() as u32).state();
            let mut st = Imports {
                dst,
                imp,
                imp_stack: Vec::new(),
                next: 0,
                verdicts: vec![Verdict::Clean; n],
                stats: WaveStats::default(),
                ms: 0.0,
                sig_words: 0,
            };
            if n_chunks == 0 {
                st.sig_words = after_import(after, &mut st.dst, later, st.imp.next_closure_mut());
                fin.close();
            }
            *icx.state.lock().unwrap() = Some(st);
            icx.run();
            let shared = fin.drain();
            drop(close);
            (n_before, shared)
        })
    };
    let Imports { dst, verdicts, stats, ms: import_ms, sig_words, imp, .. } =
        icx.state.into_inner().unwrap().expect("the import's destination");
    // Closures the process makes from now on get numbers past those the import gave out.
    crate::closure::note_closures_used(imp.closures_taken());
    let new_types = dst.n_ents() + dst.pool_len() - n_before - sig_words;
    let check_ms = match check_ns.load(Ordering::Relaxed) {
        0 => t0.elapsed().as_secs_f64() * 1e3,
        ns => ns as f64 / 1e6,
    };
    // Drop `gpu_graves` synchronously (1-2 tiny structs, never racing Obj-C/Metal atexit); free the workers' solvers,
    // scratch pools, and emptied body shells on a tracked background thread joined by root `Session::drop` /
    // `join_bg_drops` (0 ms wait once lowering finishes, 0 detached threads at exit).
    let graves = graves.into_inner().unwrap_or_else(|e| e.into_inner());
    let scratch_graves = scratch_graves.into_inner().unwrap_or_else(|e| e.into_inner());
    let gpu_graves = gpu_graves.into_inner().unwrap_or_else(|e| e.into_inner());
    drop(gpu_graves);
    spawn_bg_drop(move || {
        concorde_cpu::Qos::Utility.set_current();
        let _span = concorde_cpu::trace::span("check: free the workers' solvers");
        drop(bodies);
        drop(scratch_graves);
        drop(graves);
    });
    crate::gpu2::co_check::report_stats(n);
    if gpu_on && dst.n_ents() > (1 << 18) {
        crate::gpu2::co_check::trim_large_gpu_tables();
    }
    let setup_ms = *setup.lock().unwrap();
    let run = TypedRun {
        typed: vec![],
        verdicts,
        stats,
        check_ms,
        import_ms,
        fix_ms: fin.ns.load(Ordering::Relaxed) as f64 / 1e6,
        setup_ms,
        panics: panics.load(Ordering::Relaxed),
        chunks: n_chunks,
        new_types,
    };
    (run, shared, dst)
}

#[cfg(test)]
mod tests {
    use super::{CheckPool, claim_heavy, join_bg_drops, spawn_bg_drop, warm_pool};
    use crate::gpu2::co_check;
    use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

    #[test]
    fn heavy_front_and_adaptive_gpu_back_claim_every_chunk_once() {
        let n = 4096usize;
        let states: Vec<AtomicU8> = (0..n).map(|_| AtomicU8::new(co_check::UNCLAIMED)).collect();
        let heavy: Vec<usize> = (0..n).filter(|&c| c % 17 == 0).rev().collect();
        let suitable: Vec<bool> = (0..n).map(|c| c % 17 != 0 && c % 3 != 0).collect();
        let heavy_next = AtomicUsize::new(0);
        let cpu_next = AtomicUsize::new(0);
        let gpu_next = AtomicUsize::new(n);
        let counts: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
        let gpu_claimed = AtomicUsize::new(0);
        let start = std::sync::Barrier::new(5);

        std::thread::scope(|sc| {
            let (states_r, heavy_r, heavy_next_r, cpu_next_r, counts_r, start_r) =
                (&states[..], &heavy[..], &heavy_next, &cpu_next, &counts[..], &start);
            for w_idx in 0..4 {
                let heavy_first = w_idx % 2 == 0;
                sc.spawn(move || {
                    start_r.wait();
                    while let Some(c) = if heavy_first {
                        claim_heavy(states_r, heavy_r, heavy_next_r)
                            .or_else(|| co_check::claim_front(states_r, cpu_next_r))
                    } else {
                        co_check::claim_front(states_r, cpu_next_r)
                            .or_else(|| claim_heavy(states_r, heavy_r, heavy_next_r))
                    } {
                        counts_r[c].fetch_add(1, Ordering::Relaxed);
                    }
                });
            }
            sc.spawn(|| {
                start.wait();
                loop {
                    let batch = co_check::claim_back_gpu(&states, &suitable, &cpu_next, &gpu_next, 16, 4);
                    if batch.is_empty() {
                        break;
                    }
                    for c in batch {
                        assert!(suitable[c], "GPU feeder claimed unsuitable chunk {c}");
                        counts[c].fetch_add(1, Ordering::Relaxed);
                        gpu_claimed.fetch_add(1, Ordering::Relaxed);
                    }
                }
            });
        });

        for (c, cnt) in counts.iter().enumerate() {
            assert_eq!(cnt.load(Ordering::Relaxed), 1, "chunk {c} must be claimed exactly once");
        }
        assert!(gpu_claimed.load(Ordering::Relaxed) > 0, "GPU feeder should claim at least one batch");
    }

    #[test]
    fn check_pool_runs_repeatedly_and_warms() {
        warm_pool(3);
        for &n in &[0usize, 1, 4, 2, 6] {
            let sum = AtomicUsize::new(0);
            let sum_r = &sum;
            let ret = CheckPool::global().run(
                n,
                &|id| {
                    sum_r.fetch_add(id + 1, Ordering::Relaxed);
                },
                || n * 10,
            );
            assert_eq!(ret, n * 10);
            assert_eq!(sum.load(Ordering::Relaxed), n * (n + 1) / 2);
        }
    }

    #[test]
    fn bg_drops_are_joined_cleanly_on_join_and_root_session_drop() {
        use std::sync::Arc;
        let done = Arc::new(AtomicUsize::new(0));
        for _ in 0..4 {
            let d = done.clone();
            spawn_bg_drop(move || {
                d.fetch_add(1, Ordering::AcqRel);
            });
        }
        join_bg_drops();
        assert_eq!(done.load(Ordering::Acquire), 4);

        // Root `Session` drop joins tracked background drops; `Session::share` does not.
        let f = crate::facts::Facts::default();
        let w = concorde_ty::solve_cpu::World::default();
        let root = crate::session::Session::new(&f, &w);
        let shared = root.share();
        let d2 = done.clone();
        spawn_bg_drop(move || {
            d2.fetch_add(1, Ordering::AcqRel);
        });
        drop(shared);
        drop(root);
        assert_eq!(done.load(Ordering::Acquire), 5);
    }

    fn assert_runs_identical(
        a: &crate::exec::TypedRun,
        at: &concorde_ty::solve_cpu::Tcx,
        b: &crate::exec::TypedRun,
        bt: &concorde_ty::solve_cpu::Tcx,
    ) {
        assert_eq!(a.verdicts, b.verdicts);
        assert_eq!(a.typed.len(), b.typed.len());
        for (x, y) in a.typed.iter().zip(&b.typed) {
            assert_eq!((x.def, &x.ty, &x.callee, &x.adj), (y.def, &y.ty, &y.callee, &y.adj));
        }
        assert_eq!((at.n_ents(), at.pool_len()), (bt.n_ents(), bt.pool_len()));
        for id in 0..at.n_ents() as u32 {
            assert_eq!(at.ent(id), bt.ent(id));
        }
    }

    #[test]
    fn env_later_concurrent_switchover_is_bit_identical() {
        use super::{EnvLater, run_typed_beside};
        use crate::ast::Body;
        use crate::exec::Verdict;
        use crate::test_util::{Ast, base_tcx, def, empty_facts, empty_world, fn_sig, impl_rec};
        use concorde_resolve::consts::dk;
        use concorde_ty::consts::{NONE, pk, tk, ty};
        use concorde_ty::solve_cpu::simp_of;
        use concorde_ty::solve_cpu::world::Pred;

        let mut base = base_tcx();
        let u8_ty = ty::UINT0;
        let args_u8 = base.intern_list(&[u8_ty]);
        let self_param = base.mk(tk::PARAM, 0, 0);
        let ref_self = base.mk(tk::REF, self_param, 0);
        let args_ref_self = base.intern_list(&[ref_self]);
        let fn_ty = fn_sig(&mut base, &[], u8_ty);
        base.freeze();

        let u8_simp = simp_of(&base, u8_ty);
        let mut w = empty_world(5);
        w.defs = vec![def(dk::MOD, NONE, 0), def(dk::TRAIT, 0, 1), def(dk::TRAIT, 0, 2), def(dk::IMPL, 0, 0), def(dk::FN, 0, 3)];
        w.gen_total = vec![0, 1, 1, 0, 0];
        w.ty_of[4] = fn_ty;
        (w.pred_first[2], w.pred_count[2], w.pred_first[4], w.pred_count[4]) = (0, 1, 1, 1);
        w.preds = vec![
            Pred { kind: pk::TRAIT, tags: pk::TAG_SUPER, neg: false, a: args_ref_self, b: 1 },
            Pred { kind: pk::TRAIT, tags: pk::TAG_PRED, neg: false, a: args_u8, b: 2 },
        ];
        w.impls.push(impl_rec(3, 2, u8_ty, u8_simp, args_u8));
        w.impl_trait[3] = 2;
        w.tent = vec![[2, u8_simp, 0]];
        w.tseg[2] = [0, NONE, 1];

        let mut f = empty_facts(&w);
        f.syms = vec!["m".into(), "SupTr".into(), "MyTr".into(), "f".into()];
        let (b, lit_n) = Ast::fn_lit(4, 42, false);
        let bodies: Vec<Body> = vec![b; 16];

        let pre_later = EnvLater::new();
        let _ = pre_later.set(Some(crate::gpu::env::build_beside(&w, &base, &[4], 2)));
        let (pre_run, pre_tcx) = run_typed_beside(&f, &w, &base, bodies.clone(), 4, 4000, 1, Some(&pre_later));

        let conc_later = EnvLater::new();
        let (conc_run, conc_tcx) = std::thread::scope(|sc| {
            let (w_r, base_r, later_r) = (&w, &base, &conc_later);
            sc.spawn(move || {
                crate::gpu::env::build_beside_then(w_r, base_r, &[4], 2, &|| false, &|t, env| {
                    let _ = later_r.set(Some((t, env)));
                });
            });
            run_typed_beside(&f, &w, &base, bodies, 4, 4000, 1, Some(&conc_later))
        });

        assert_eq!(pre_run.verdicts, vec![Verdict::Clean; 16]);
        assert_runs_identical(&pre_run, &pre_tcx, &conc_run, &conc_tcx);
        assert!(pre_run.typed.iter().all(|t| t.ty[lit_n as usize] == u8_ty));
        join_bg_drops();
    }

    #[test]
    fn multi_chip_thread_counts_produce_identical_typed_bodies() {
        use super::run_typed_beside;
        use crate::ast::Body;
        use crate::exec::Verdict;
        use crate::test_util::{Ast, base_tcx, def, empty_facts, empty_world, fn_sig};
        use concorde_resolve::consts::dk;
        use concorde_ty::consts::{NONE, ty};

        let mut base = base_tcx();
        let fn_ty = fn_sig(&mut base, &[], ty::UINT0 + 2);
        base.freeze();

        let mut w = empty_world(2);
        w.defs = vec![def(dk::MOD, NONE, 0), def(dk::FN, 0, 1)];
        w.ty_of[1] = fn_ty;
        let mut f = empty_facts(&w);
        f.syms = vec!["m".into(), "f".into()];
        let (b, _) = Ast::fn_lit(1, 7, false);
        let bodies: Vec<Body> = vec![b; 16];

        let (ref_run, ref_tcx) = run_typed_beside(&f, &w, &base, bodies.clone(), 1, 4000, 1, None);
        assert_eq!(ref_run.verdicts, vec![Verdict::Clean; 16]);
        for threads in [4usize, 8] {
            let (run, tcx) = run_typed_beside(&f, &w, &base, bodies.clone(), threads, 4000, 1, None);
            assert_runs_identical(&ref_run, &ref_tcx, &run, &tcx);
        }
        join_bg_drops();
    }

    #[test]
    fn finish_run_panic_does_not_deadlock_drain() {
        use super::{Bodies, Commit, Finish, Job};
        use std::collections::VecDeque;
        use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
        use std::sync::{Condvar, Mutex};

        let mut bodies = vec![crate::ast::Body::default()];
        let ranges = vec![0..1];
        let fin = Finish {
            queue: Mutex::new((VecDeque::new(), false)),
            more: Condvar::new(),
            queued: AtomicUsize::new(0),
            ready: Mutex::new(vec![None]),
            commit_next: AtomicUsize::new(0),
            commit: Mutex::new(Commit { next: 0, out: super::Shared::default() }),
            done_mu: Mutex::new(false),
            all_done: Condvar::new(),
            bodies: Bodies(bodies.as_mut_ptr()),
            ranges: &ranges,
            ns: AtomicU64::new(0),
            failed: AtomicBool::new(false),
        };
        // Out-of-bounds chunk index triggers a panic inside `Finish::run`; `FailGuard` must mark `failed` and wake `drain`.
        let bad_job = Job { c: 99, parts: vec![] };
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| fin.run(bad_job)));
        assert!(res.is_err());
        assert!(fin.failed.load(Ordering::SeqCst));
        let _ = fin.drain();
    }

    #[test]
    fn single_chunk_inline_fast_path_matches_multi_chunk_and_runs_after_import() {
        use super::{join_bg_drops, run_typed_beside, run_typed_shared};
        use crate::ast::Body;
        use crate::exec::Verdict;
        use crate::test_util::{Ast, base_tcx, def, empty_facts, empty_world, fn_sig};
        use concorde_resolve::consts::dk;
        use concorde_ty::consts::{NONE, ty};
        use std::sync::atomic::{AtomicUsize, Ordering};

        let mut base = base_tcx();
        let fn_ty = fn_sig(&mut base, &[], ty::UINT0 + 2);
        base.freeze();

        let mut w = empty_world(2);
        w.defs = vec![def(dk::MOD, NONE, 0), def(dk::FN, 0, 1)];
        w.ty_of[1] = fn_ty;
        let mut f = empty_facts(&w);
        f.syms = vec!["m".into(), "f".into()];
        let (b, _) = Ast::fn_lit(1, 42, false);
        let bodies: Vec<Body> = vec![b; 4];

        // Multi-chunk (`max_bodies = 1` -> 4 chunks) vs single-chunk inline (`max_bodies = 64` -> 1 chunk).
        let (multi_run, multi_tcx) = run_typed_beside(&f, &w, &base, bodies.clone(), 2, 4000, 1, None);
        let (inline_run, inline_tcx) = run_typed_beside(&f, &w, &base, bodies.clone(), 2, 4000, 64, None);
        assert_eq!(inline_run.chunks, 1);
        assert_eq!(inline_run.verdicts, vec![Verdict::Clean; 4]);
        assert_runs_identical(&multi_run, &multi_tcx, &inline_run, &inline_tcx);

        // Verify `AfterImport` runs on both `n_chunks == 0` and `n_chunks == 1` inline paths.
        let calls = AtomicUsize::new(0);
        let after = |_tcx: &mut concorde_ty::solve_cpu::Tcx,
                     _env: Option<concorde_ty::solve_cpu::EnvTable<'_>>,
                     _next: &mut u32| {
            calls.fetch_add(1, Ordering::Relaxed);
        };
        let (r0, sh0, _) = run_typed_shared(&f, &w, &base, vec![], 2, 4000, 64, None, Some(&after));
        assert_eq!(r0.chunks, 0);
        assert!(sh0.ordered.is_empty());
        let (r1, sh1, _) = run_typed_shared(&f, &w, &base, bodies, 2, 4000, 64, None, Some(&after));
        assert_eq!(r1.chunks, 1);
        assert_eq!(sh1.ordered.len(), 4);
        assert_eq!(calls.load(Ordering::Relaxed), 2);
        join_bg_drops();
    }
}
