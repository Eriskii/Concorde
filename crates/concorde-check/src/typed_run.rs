//! `run_typed` with the import pipelined: chunks are checked on worker threads, and the calling thread imports each
//! chunk's new types into a copy of the caller's interner, in chunk order, as soon as the chunk and every earlier one
//! are done, and rewrites the chunk's results into the caller's ids right away. The workers read the caller's interner,
//! which stays as it was until they are all done; the copy then takes its place. The ids are those of
//! `exec::finish_typed` (same order of imports; a chunk's map does not change once made), so the results are identical.
//! Std hello on 16 threads: the import (about 7 ms) and the rewrite (about 7 ms) after the last chunk shrink to the
//! last chunk's.

use crate::ast::Body;
use crate::cx::Lang;
use crate::exec::{ChunkOut, TypedRun, Verdict, check_chunk_cpu, chunks};
use crate::facts::Facts;
use crate::merge::{Base, Import};
use crate::stats::WaveStats;
use crate::typed::TypedBody;
use concorde_ty::solve_cpu::{Solver, Tcx, World};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::Instant;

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
                    // Chunks are taken in order by whichever worker is free. A solver's caches carry over between its
                    // chunks, but its answers do not depend on what it saw before (`check --sweep`), so neither do the
                    // results.
                    loop {
                        let c = next.fetch_add(1, Ordering::Relaxed);
                        if c >= cs.len() {
                            break;
                        }
                        let span = concorde_cpu::trace::span("check chunk");
                        let out = check_chunk_cpu(f, w, shared, lang, bodies, &mut solver, &cs[c], panics);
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
            // This thread: the import, chunk by chunk in order, into a copy of the interner the workers read.
            let mut dst = {
                let _span = concorde_cpu::trace::span("check: copy the interner for the import");
                shared.clone()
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
    // The interner the workers read is replaced by the one the chunks were imported into; freeing it is left to a
    // thread of its own.
    let old = std::mem::replace(tcx, dst);
    std::thread::spawn(move || drop(old));
    let typed: Vec<TypedBody> = typed
        .into_iter()
        .zip(bodies)
        .zip(body_later)
        .map(|((tb, b), later)| {
            let mut tb = tb.unwrap_or_default();
            if later {
                tb.body = b;
            }
            tb
        })
        .collect();
    fix_ms += t.elapsed().as_secs_f64() * 1e3;
    let setup_ms = *setup.lock().unwrap();
    TypedRun {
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
    }
}
