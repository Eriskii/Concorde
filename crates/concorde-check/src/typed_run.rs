//! `run_typed` with the import pipelined: chunks are checked on worker threads, and the calling thread imports each
//! chunk's new types into a copy of the caller's interner, in chunk order, as soon as the chunk and every earlier one
//! are done, and rewrites the chunk's results into the caller's ids right away. The workers read the caller's interner,
//! which stays as it was until they are all done; the copy then takes its place. The ids are those of
//! `exec::finish_typed` (same order of imports; a chunk's map does not change once made), so the results are identical.
//! Std hello on 16 threads: the import (about 7 ms) and the rewrite (about 7 ms) after the last chunk shrink to the
//! last chunk's.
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
use crate::merge::{Base, Import};
use crate::stats::WaveStats;
use crate::typed::TypedBody;
use concorde_ty::solve_cpu::{Solver, Tcx, World};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::Instant;

/// A param env table built beside the check: its interner (the caller's plus the envs' types) and the table, or
/// `None` if building it failed.
pub type EnvLater = OnceLock<Option<(Tcx, crate::gpu::env::EnvTable)>>;

/// The results in body order, each with its body moved in where the checker left it out (`body_later`), on `threads`
/// threads: a serial pass moved 54k results (about 700 bytes each) for 3.3 ms on std hello.
fn move_bodies_in(
    mut typed: Vec<Option<TypedBody>>,
    mut bodies: Vec<Body>,
    later: &[bool],
    threads: usize,
) -> Vec<TypedBody> {
    let n = typed.len();
    let mut out: Vec<TypedBody> = Vec::with_capacity(n);
    let per = n.div_ceil(threads.max(1)).max(1);
    std::thread::scope(|sc| {
        let parts = out.spare_capacity_mut()[..n]
            .chunks_mut(per)
            .zip(typed.chunks_mut(per))
            .zip(bodies.chunks_mut(per))
            .zip(later.chunks(per));
        for (((dst, tbs), bs), ls) in parts {
            sc.spawn(move || {
                for (((d, tb), b), &l) in dst.iter_mut().zip(tbs).zip(bs).zip(ls) {
                    let mut tb = tb.take().unwrap_or_default();
                    // A body the result already holds a copy of is freed here, on this thread.
                    let b = std::mem::take(b);
                    if l {
                        tb.body = b;
                    }
                    d.write(tb);
                }
            });
        }
    });
    // SAFETY: the chunks of the first `n` slots cover them all, and each thread wrote every slot of its chunk.
    unsafe { out.set_len(n) };
    out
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
    let lang = Lang::new(f);
    let cs = chunks(&bodies, max_nodes, max_bodies);
    let threads = threads.clamp(1, cs.len().max(1));
    let n = bodies.len();
    let slots: Mutex<Vec<Option<ChunkOut>>> = Mutex::new((0..cs.len()).map(|_| None).collect());
    let ready = Condvar::new();
    let setup = Mutex::new(0f64);
    let panics = AtomicUsize::new(0);
    let base = Base::of(tcx);
    let mut typed: Vec<Option<TypedBody>> = (0..n).map(|_| None).collect();
    let mut verdicts: Vec<Verdict> = vec![Verdict::Clean; n];
    let mut body_later = vec![false; n];
    let mut stats = WaveStats::default();
    let (mut import_ms, mut fix_ms, mut check_ms) = (0.0, 0.0, 0.0);
    let t0 = Instant::now();
    let (dst, new_types) = {
        let shared: &Tcx = tcx;
        let (bodies, lang, cs) = (&bodies, &lang, &cs);
        let next = AtomicUsize::new(0);
        let left = AtomicUsize::new(threads);
        let (slots, ready, setup, panics, next, left) = (&slots, &ready, &setup, &panics, &next, &left);
        std::thread::scope(|sc| {
            for _ in 0..threads {
                let b = std::thread::Builder::new().stack_size(256 << 20);
                b.spawn_scoped(sc, move || {
                    let ts = Instant::now();
                    let _span = concorde_cpu::trace::span("check worker");
                    let mut solver = Some(Solver::new(w, shared.clone()));
                    if let Some(s) = solver.as_mut() {
                        crate::gpu::t3probe::attach(s);
                    }
                    *setup.lock().unwrap() += ts.elapsed().as_secs_f64() * 1e3;
                    // The interner this worker's solver started from, and the env table it reads, if any.
                    let mut on: (&Tcx, Option<concorde_ty::solve_cpu::EnvTable>) = (shared, None);
                    // Chunks are taken in order by whichever worker is free. A solver's caches carry over between its
                    // chunks, but its answers do not depend on what it saw before (`check --sweep`), so neither do the
                    // results.
                    loop {
                        let c = next.fetch_add(1, Ordering::Relaxed);
                        if c >= cs.len() {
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
                        let out = check_chunk_cpu(f, w, on.0, on.1, lang, bodies, &mut solver, &cs[c], panics);
                        drop(span);
                        slots.lock().unwrap()[c] = Some(out);
                        ready.notify_all();
                    }
                    if let Some(s) = solver.as_mut() {
                        crate::gpu::t3probe::collect(s);
                    }
                    left.fetch_sub(1, Ordering::Release);
                    ready.notify_all();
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
            for c in 0..cs.len() {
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
                let _span = concorde_cpu::trace::span("check: import + rewrite a chunk");
                stats.merge(&st);
                for p in parts {
                    let t = Instant::now();
                    let m = imp.chunk(&p.delta);
                    let t1 = Instant::now();
                    import_ms += (t1 - t).as_secs_f64() * 1e3;
                    for ((i, mut tb), v) in p.idx.into_iter().zip(p.typed).zip(p.verdicts) {
                        m.body(&mut tb);
                        body_later[i] = p.body_later;
                        typed[i] = Some(tb);
                        verdicts[i] = v;
                    }
                    fix_ms += t1.elapsed().as_secs_f64() * 1e3;
                }
            }
            if check_ms == 0.0 {
                check_ms = t0.elapsed().as_secs_f64() * 1e3;
            }
            let new_types = dst.ents.len() + dst.pool.len() - n_before;
            (dst, new_types)
        })
    };
    let t = Instant::now();
    let _span = concorde_cpu::trace::span("check: move the bodies in");
    let typed = move_bodies_in(typed, bodies, &body_later, threads);
    fix_ms += t.elapsed().as_secs_f64() * 1e3;
    let setup_ms = *setup.lock().unwrap();
    let run = TypedRun {
        typed,
        verdicts,
        stats,
        check_ms,
        import_ms,
        fix_ms,
        setup_ms,
        panics: panics.load(Ordering::Relaxed),
        chunks: cs.len(),
        new_types,
    };
    (run, dst)
}
