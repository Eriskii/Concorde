//! Running waves: bodies are cut into chunks (a chunk is one wave: flat arrays over its bodies), chunks run on
//! `concorde_cpu::Pool` workers, each with its own solver (and so its own copy of the interner).

use crate::ast::Body;
use crate::cx::{Chk, Lang};
use crate::facts::Facts;
use crate::gpu::prof::{self, sp};
use crate::result::BodyResult;
use crate::stats::WaveStats;
use concorde_cpu::Pool;
use concorde_ty::solve_cpu::{Solver, Tcx, World};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

pub struct Run {
    pub results: Vec<BodyResult>,
    pub chunk_stats: Vec<WaveStats>,
    pub stats: WaveStats,
    pub wall_ms: f64,
    pub setup_ms: f64,
    /// Bodies that made the solver panic even when run alone.
    pub panics: usize,
}

pub fn chunks(bodies: &[Body], max_nodes: usize, max_bodies: usize) -> Vec<Vec<usize>> {
    let mut out: Vec<Vec<usize>> = vec![];
    let (mut cur, mut n) = (vec![], 0usize);
    for (i, b) in bodies.iter().enumerate() {
        if !cur.is_empty() && (n + b.len() > max_nodes || cur.len() >= max_bodies) {
            out.push(std::mem::take(&mut cur));
            n = 0;
        }
        n += b.len();
        cur.push(i);
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn attempt<'w>(
    f: &'w Facts,
    w: &'w World,
    tcx: &Tcx,
    lang: &'w Lang,
    bodies: &'w [Body],
    solver: &mut Option<Solver<'w>>,
    idx: &[usize],
) -> Option<(Vec<BodyResult>, WaveStats)> {
    let refs: Vec<&Body> = idx.iter().map(|&i| &bodies[i]).collect();
    let s = solver.take().unwrap_or_else(|| Solver::new(w, tcx.clone()));
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut chk = {
            let _p = prof::span(sp::SETUP);
            Chk::new(f, w, s, lang, refs)
        };
        chk.run();
        let res = {
            let _p = prof::span(sp::RESULTS);
            chk.results()
        };
        let st = chk.stats.clone();
        (res, st, chk.into_solver())
    }));
    match r {
        Ok((res, st, s)) => {
            *solver = Some(s);
            Some((res, st))
        }
        Err(_) => None,
    }
}

pub fn run(
    f: &Facts,
    w: &World,
    tcx: &Tcx,
    bodies: &[Body],
    threads: usize,
    max_nodes: usize,
    max_bodies: usize,
) -> Run {
    let lang = Lang::new(f);
    let cs = chunks(bodies, max_nodes, max_bodies);
    let pool = Pool::new(threads.max(1));
    let next = AtomicUsize::new(0);
    let out: Mutex<Vec<(usize, Vec<(usize, BodyResult)>, WaveStats)>> = Mutex::new(vec![]);
    let setup = Mutex::new(0f64);
    let panics = AtomicUsize::new(0);
    let t0 = Instant::now();
    pool.run(&|_id| {
        let ts = Instant::now();
        let mut solver = Some(Solver::new(w, tcx.clone()));
        *setup.lock().unwrap() += ts.elapsed().as_secs_f64() * 1e3;
        loop {
            let c = next.fetch_add(1, Ordering::Relaxed);
            if c >= cs.len() {
                break;
            }
            let mut done: Vec<(usize, BodyResult)> = vec![];
            let mut st = WaveStats::default();
            // A chunk that panics inside the solver is retried body by body; a body that still panics is reported.
            match attempt(f, w, tcx, &lang, bodies, &mut solver, &cs[c]) {
                Some((res, s)) => {
                    done.extend(cs[c].iter().copied().zip(res));
                    st = s;
                }
                None => {
                    for &i in &cs[c] {
                        match attempt(f, w, tcx, &lang, bodies, &mut solver, &[i]) {
                            Some((mut res, s)) => {
                                done.push((i, res.remove(0)));
                                st.merge(&s);
                            }
                            None => {
                                panics.fetch_add(1, Ordering::Relaxed);
                                done.push((
                                    i,
                                    BodyResult { unsupported: Some("solver panic".into()), ..Default::default() },
                                ));
                            }
                        }
                    }
                }
            }
            out.lock().unwrap().push((c, done, st));
        }
        if let Some(s) = &solver {
            prof::roots(&s.stats.log);
        }
        prof::flush();
    });
    let wall = t0.elapsed().as_secs_f64() * 1e3;
    let mut all = out.into_inner().unwrap();
    all.sort_by_key(|x| x.0);
    let mut results: Vec<BodyResult> = (0..bodies.len()).map(|_| BodyResult::default()).collect();
    let mut stats = WaveStats::default();
    let mut chunk_stats = vec![];
    for (_, rs, st) in all {
        for (i, r) in rs {
            results[i] = r;
        }
        stats.merge(&st);
        chunk_stats.push(st);
    }
    let setup_ms = *setup.lock().unwrap();
    Run { results, chunk_stats, stats, wall_ms: wall, setup_ms, panics: panics.load(Ordering::Relaxed) }
}
