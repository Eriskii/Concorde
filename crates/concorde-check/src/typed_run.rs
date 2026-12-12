//! `run_typed` with the import pipelined: chunks are checked on worker threads, and the calling thread imports each
//! chunk's new types into a copy of the caller's interner, in chunk order, as soon as the chunk and every earlier one
//! are done. Each imported chunk is then finished by whichever thread is free (`Finish`: the workers take such jobs
//! before their next chunk): its results rewritten into the caller's ids, their bodies moved in, each put in an `Arc`,
//! and added in chunk order to the maps lowering's session takes (`Shared`). The workers read the caller's interner,
//! which stays as it was until they are all done; the copy then takes its place. The ids are those of
//! `exec::finish_typed` (same order of imports; a chunk's map does not change once made), so the results are identical.
//! Std hello on 16 threads: what follows the last chunk is that chunk's import and finishing (until the seventh round,
//! the import thread also rewrote every result, about 14 ms, and lagged 5 ms behind the workers at the end; then the
//! bodies were moved in and the session filled after the check, 6 ms).
//!
//! The param env table can be built beside the check (`run_typed_beside` with an `EnvLater`, filled by
//! `gpu::env::build_beside`): workers start on the caller's interner and build the envs they need themselves; at its
//! next chunk, each worker that sees the table filled starts a solver on the table's interner (the caller's plus the
//! envs' types) that reads the table. The import waits for the table and imports into a copy of the table's interner.
//! A chunk's delta names its own prefix (`merge::Delta::base`), and the delta of a chunk checked before the table holds
//! the env types it uses as new types, which the import finds in the destination: the same ids as if every chunk had
//! been checked with the table, so the results and the interner are those of building the table first.

use crate::ast::Body;
use crate::cx::Lang;
use crate::exec::{ChunkOut, TypedRun, Verdict, check_chunk_cpu, chunks};
use crate::facts::Facts;
use crate::merge::{Base, Import, Map};
use crate::stats::WaveStats;
use crate::typed::TypedBody;
use concorde_ty::solve_cpu::tcx::FxMap;
use concorde_ty::solve_cpu::{Solver, Tcx, World};
use std::collections::VecDeque;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::Instant;

/// A param env table built beside the check: its interner (the caller's plus the envs' types) and the table, or
/// `None` if building it failed.
pub type EnvLater = OnceLock<Option<(Tcx, crate::gpu::env::EnvTable)>>;

/// Work for the import thread on the interner the results are in, at a fixed point of the import (after the middle
/// chunk's, so the interner's ids do not depend on timing), while it has time to spare (the driver's signature consts'
/// check): the interner, and the env table the workers read when it is not installed in the world.
pub type AfterImport<'w> = dyn Fn(&mut Tcx, Option<concorde_ty::solve_cpu::EnvTable<'w>>) + Sync + 'w;

/// Runs `after` (if any) on `dst`; returns how many type and list words it added.
fn after_import<'w>(after: Option<&AfterImport<'w>>, dst: &mut Tcx, later: Option<&'w EnvLater>) -> usize {
    let Some(a) = after else { return 0 };
    let _span = concorde_cpu::trace::span("check: work after the middle chunk's import");
    let n0 = dst.ents.len() + dst.pool.len();
    let table = later.and_then(|l| l.get()).and_then(|x| x.as_ref()).map(|(_, t)| t.view());
    a(dst, table);
    dst.ents.len() + dst.pool.len() - n0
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
    fn with_capacity(n: usize) -> Shared {
        let mut s = Shared { ordered: Vec::with_capacity(n), ..Default::default() };
        s.by_def.reserve(n);
        s
    }

    fn add(&mut self, tb: Arc<TypedBody>) {
        for c in &tb.closures {
            self.closures.insert(c.def, (tb.def, c.node));
        }
        self.by_def.insert(tb.def, tb.clone());
        self.ordered.push(tb);
    }

    /// From results in body order (the GPU check's), moved into their `Arc`s on `threads` threads.
    pub fn of(mut typed: Vec<TypedBody>, threads: usize) -> Shared {
        let per = typed.len().div_ceil(threads.max(1)).max(1);
        let arcs: Vec<Arc<TypedBody>> = std::thread::scope(|sc| {
            let hs: Vec<_> = typed
                .chunks_mut(per)
                .map(|c| sc.spawn(move || c.iter_mut().map(|tb| Arc::new(std::mem::take(tb))).collect::<Vec<_>>()))
                .collect();
            hs.into_iter().flat_map(|h| h.join().expect("arc thread")).collect()
        });
        let mut s = Shared::with_capacity(arcs.len());
        for tb in arcs {
            s.add(tb);
        }
        s
    }
}

/// The bodies being checked, for the threads that read and then empty them chunk by chunk.
#[derive(Clone, Copy)]
struct Bodies(*mut Body);

// SAFETY: each chunk's bodies are read by the one worker that checks the chunk, then (after it handed over the chunk's
// results through `slots`, a mutex) emptied by the one thread that finishes the chunk; chunks are disjoint.
unsafe impl Send for Bodies {}
unsafe impl Sync for Bodies {}

/// Finished chunks waiting for an earlier one, the next chunk to add, and the results.
struct Commit {
    waiting: Vec<Option<Vec<Arc<TypedBody>>>>,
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
/// moved in, put in an `Arc`; the chunks are then added to `Shared` in chunk order, by the thread that finishes the
/// earliest one missing. Std hello: about 14 ms of rewriting and 6 of moving and `Arc`s, after the last chunk until
/// the seventh round (one import thread rewriting, then two passes over every result), now beside the check.
struct Finish<'a> {
    /// Jobs not yet taken, and whether the import is done.
    queue: Mutex<(VecDeque<Job>, bool)>,
    more: Condvar,
    queued: AtomicUsize,
    done: Mutex<Commit>,
    all_done: Condvar,
    bodies: Bodies,
    ranges: &'a [Range<usize>],
    /// Time spent finishing, summed over threads (ns).
    ns: AtomicU64,
}

impl Finish<'_> {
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

    fn run(&self, j: Job) {
        let t = Instant::now();
        let _span = concorde_cpu::trace::span("check: finish a chunk");
        let lo = self.ranges[j.c].start;
        let mut arcs = Vec::with_capacity(self.ranges[j.c].len());
        for (m, idx, typed, later) in j.parts {
            for (k, mut tb) in idx.into_iter().zip(typed) {
                m.body(&mut tb);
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
        let mut g = self.done.lock().unwrap();
        let Commit { waiting, next, out } = &mut *g;
        waiting[j.c] = Some(arcs);
        while *next < waiting.len()
            && let Some(a) = waiting[*next].take()
        {
            for tb in a {
                out.add(tb);
            }
            *next += 1;
        }
        if *next == waiting.len() {
            self.all_done.notify_all();
        }
        drop(g);
        self.ns.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    /// Finishes jobs until there are none left (the import is done), then waits for the other threads' jobs.
    fn drain(&self) -> Shared {
        while let Some(j) = self.pop_wait() {
            self.run(j);
        }
        let _span = concorde_cpu::trace::span("check: wait for the last chunks to finish");
        let mut g = self.done.lock().unwrap();
        while g.next < g.waiting.len() {
            g = self.all_done.wait(g).unwrap();
        }
        std::mem::take(&mut g.out)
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
    // thread of its own.
    let old = std::mem::replace(tcx, new);
    std::thread::spawn(move || drop(old));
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
    // Chunks are runs of consecutive bodies.
    let ranges: Vec<Range<usize>> = chunks(&bodies, max_nodes, max_bodies)
        .into_iter()
        .map(|c| {
            let r = c[0]..c[c.len() - 1] + 1;
            debug_assert_eq!(r.len(), c.len());
            r
        })
        .collect();
    let n_chunks = ranges.len();
    let threads = threads.clamp(1, n_chunks.max(1));
    let n = bodies.len();
    let slots: Mutex<Vec<Option<ChunkOut>>> = Mutex::new((0..n_chunks).map(|_| None).collect());
    let ready = Condvar::new();
    let setup = Mutex::new(0f64);
    let panics = AtomicUsize::new(0);
    let base = Base::of(tcx);
    let mut verdicts: Vec<Verdict> = vec![Verdict::Clean; n];
    let mut stats = WaveStats::default();
    let (mut import_ms, mut check_ms) = (0.0, 0.0);
    let fin = Finish {
        queue: Mutex::new((VecDeque::new(), false)),
        more: Condvar::new(),
        queued: AtomicUsize::new(0),
        done: Mutex::new(Commit {
            waiting: (0..n_chunks).map(|_| None).collect(),
            next: 0,
            out: Shared::with_capacity(n),
        }),
        all_done: Condvar::new(),
        bodies: Bodies(bodies.as_mut_ptr()),
        ranges: &ranges,
        ns: AtomicU64::new(0),
    };
    let t0 = Instant::now();
    let (dst, new_types, shared) = {
        let shared: &Tcx = tcx;
        let (lang, ranges, fin) = (&lang, &ranges, &fin);
        let next = AtomicUsize::new(0);
        let left = AtomicUsize::new(threads);
        let (slots, ready, setup, panics, next, left) = (&slots, &ready, &setup, &panics, &next, &left);
        std::thread::scope(|sc| {
            for _ in 0..threads {
                let b = std::thread::Builder::new().stack_size(256 << 20);
                b.spawn_scoped(sc, move || {
                    let ts = Instant::now();
                    let span = concorde_cpu::trace::span("check worker");
                    let mut solver = Some(Solver::new(w, shared.clone()));
                    if let Some(s) = solver.as_mut() {
                        crate::gpu::t3probe::attach(s);
                    }
                    *setup.lock().unwrap() += ts.elapsed().as_secs_f64() * 1e3;
                    // The interner this worker's solver started from, and the env table it reads, if any.
                    let mut on: (&Tcx, Option<concorde_ty::solve_cpu::EnvTable>) = (shared, None);
                    // Chunks are taken in order by whichever worker is free. A solver's caches carry over between its
                    // chunks, but its answers do not depend on what it saw before (`check --sweep`), so neither do the
                    // results. Imported chunks waiting to be finished go first.
                    loop {
                        if let Some(j) = fin.try_pop() {
                            fin.run(j);
                            continue;
                        }
                        let c = next.fetch_add(1, Ordering::Relaxed);
                        if c >= n_chunks {
                            break;
                        }
                        if on.1.is_none()
                            && let Some(Some((t, table))) = later.and_then(|l| l.get())
                        {
                            let ts = Instant::now();
                            let _span = concorde_cpu::trace::span("check: a solver with the env table");
                            if let Some(s) = solver.as_mut() {
                                crate::gpu::t3probe::collect(s);
                            }
                            let mut s = Solver::with_envs(w, t.clone(), table.view());
                            crate::gpu::t3probe::attach(&mut s);
                            solver = Some(s);
                            on = (t, Some(table.view()));
                            *setup.lock().unwrap() += ts.elapsed().as_secs_f64() * 1e3;
                        }
                        let span = concorde_cpu::trace::span("check chunk");
                        let r = ranges[c].clone();
                        // SAFETY: chunk `c`'s bodies, which only this worker reads until it hands the chunk's results
                        // over below (no solver keeps a reference into a body: `Solver` holds the world and the env
                        // table only); the chunk's finishing empties them after that.
                        let part: &[Body] = unsafe { std::slice::from_raw_parts(fin.bodies.0.add(r.start), r.len()) };
                        let local: Vec<usize> = (0..r.len()).collect();
                        let out = check_chunk_cpu(f, w, on.0, on.1, lang, part, &mut solver, &local, panics);
                        drop(span);
                        slots.lock().unwrap()[c] = Some(out);
                        ready.notify_all();
                    }
                    if let Some(s) = solver.as_mut() {
                        crate::gpu::t3probe::collect(s);
                    }
                    crate::gpu::prof::flush();
                    crate::gpu::census::flush();
                    left.fetch_sub(1, Ordering::Release);
                    ready.notify_all();
                    drop(span);
                    // The chunks still to finish.
                    while let Some(j) = fin.pop_wait() {
                        fin.run(j);
                    }
                })
                .expect("checker thread");
            }
            // This thread: the import, chunk by chunk in order, into a copy of the interner the workers read (of the
            // env table's, once it is filled).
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
            let n_before = dst.ents.len() + dst.pool.len();
            let mut imp = Import::new(&mut dst, base, w.defs.len() as u32);
            let mut sig_words = 0;
            // The queue is closed however this loop ends (the workers then stop waiting for jobs).
            let close = Closer(fin);
            for c in 0..n_chunks {
                let (parts, st) = {
                    let _span = concorde_cpu::trace::span("check: wait for the next chunk");
                    let mut g = slots.lock().unwrap();
                    loop {
                        match g[c].take() {
                            Some(out) => break out,
                            None => g = ready.wait(g).unwrap(),
                        }
                    }
                };
                if left.load(Ordering::Acquire) == 0 && check_ms == 0.0 {
                    check_ms = t0.elapsed().as_secs_f64() * 1e3;
                }
                let _span = concorde_cpu::trace::span("check: import a chunk");
                stats.merge(&st);
                let t = Instant::now();
                let lo = ranges[c].start;
                let mut job = Job { c, parts: Vec::with_capacity(parts.len()) };
                for p in parts {
                    let m = imp.chunk(&p.delta);
                    for (&k, v) in p.idx.iter().zip(p.verdicts) {
                        verdicts[lo + k] = v;
                    }
                    job.parts.push((m, p.idx, p.typed, p.body_later));
                }
                fin.push(job);
                import_ms += t.elapsed().as_secs_f64() * 1e3;
                drop(_span);
                if c == n_chunks / 2 {
                    sig_words = after_import(after, imp.dst, later);
                }
            }
            if n_chunks == 0 {
                sig_words = after_import(after, imp.dst, later);
            }
            drop(close);
            if check_ms == 0.0 {
                check_ms = t0.elapsed().as_secs_f64() * 1e3;
            }
            let new_types = dst.ents.len() + dst.pool.len() - n_before - sig_words;
            let shared = fin.drain();
            (dst, new_types, shared)
        })
    };
    // Every body was moved into its result or freed (only empty ones are left): what is left is dropped on a thread
    // of its own (0.3 ms for std's 54k bodies, after the check's last chunk).
    std::thread::spawn(move || drop(bodies));
    if crate::gpu::census::enabled() || crate::gpu::census::twin_enabled() {
        eprint!("[check] {}", crate::gpu::census::report());
    }
    if crate::dbg::on(crate::dbg::PAR_DRAIN) {
        eprint!("[check] {}", crate::gpu::punify::report());
        eprint!("{}", crate::gpu::punify_metal::report());
    }
    if crate::gpu::prof::enabled() {
        let pr = crate::gpu::prof::take();
        eprint!("[check] cpu {}", pr.report());
        eprint!("[check] {}", pr.goal_report(12, &|d| f.paths.get(d as usize).cloned().unwrap_or_default()));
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
