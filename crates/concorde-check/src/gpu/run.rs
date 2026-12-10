//! `exec::run` with the hybrid round loop: the same chunks, workers, solvers and panic retries, a backend per worker.

use super::driver::{Backend, Record, run_chunk};
use super::flat::Statics;
use super::prof;
use crate::ast::Body;
use crate::cx::{Chk, Lang};
use crate::exec::{Run, chunks};
use crate::facts::Facts;
use crate::result::BodyResult;
use crate::stats::WaveStats;
use concorde_cpu::Pool;
use concorde_ty::solve_cpu::{Solver, Tcx, World};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

pub struct Env<'w> {
    pub f: &'w Facts,
    pub w: &'w World,
    pub tcx: &'w Tcx,
    pub lang: &'w Lang,
    pub st: &'w Statics,
    pub bodies: &'w [Body],
}

type Done = (usize, Vec<(usize, BodyResult)>, WaveStats, Record);

fn attempt<'w>(
    e: &Env<'w>,
    solver: &mut Option<Solver<'w>>,
    be: &mut dyn Backend,
    rec: &mut Record,
    idx: &[usize],
) -> Option<(Vec<BodyResult>, WaveStats)> {
    let refs: Vec<&Body> = idx.iter().map(|&i| &e.bodies[i]).collect();
    let s = match solver.take() {
        Some(s) => s,
        None => {
            be.new_solver();
            Solver::new(e.w, e.tcx.clone())
        }
    };
    let mut r1 = Record::default();
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut chk = Chk::new(e.f, e.w, s, e.lang, refs);
        run_chunk(&mut chk, e.st, be, &mut r1);
        let res = chk.results();
        let st = chk.stats.clone();
        (res, st, chk.into_solver())
    }));
    rec.merge(&r1);
    match r {
        Ok((res, st, s)) => {
            *solver = Some(s);
            Some((res, st))
        }
        Err(_) => None,
    }
}

/// Checks `bodies` like `exec::run`, with `make_backend` called once per worker.
pub fn run<B: Backend>(
    e: &Env,
    threads: usize,
    max_nodes: usize,
    max_bodies: usize,
    make_backend: &(dyn Fn() -> B + Sync),
) -> (Run, Record) {
    let cs = chunks(e.bodies, max_nodes, max_bodies);
    let pool = Pool::new(threads.max(1));
    let next = AtomicUsize::new(0);
    let out: Mutex<Vec<Done>> = Mutex::new(vec![]);
    let panics = AtomicUsize::new(0);
    let t0 = Instant::now();
    pool.run(&|_id| {
        let mut solver = Some(Solver::new(e.w, e.tcx.clone()));
        let mut be = make_backend();
        loop {
            let c = next.fetch_add(1, Ordering::Relaxed);
            if c >= cs.len() {
                break;
            }
            let mut rec = Record::default();
            let mut done: Vec<(usize, BodyResult)> = vec![];
            let mut st = WaveStats::default();
            match attempt(e, &mut solver, &mut be, &mut rec, &cs[c]) {
                Some((res, s)) => {
                    done.extend(cs[c].iter().copied().zip(res));
                    st = s;
                }
                None => {
                    for &i in &cs[c] {
                        match attempt(e, &mut solver, &mut be, &mut rec, &[i]) {
                            Some((mut res, s)) => {
                                done.push((i, res.remove(0)));
                                st.merge(&s);
                            }
                            None => {
                                panics.fetch_add(1, Ordering::Relaxed);
                                let r = BodyResult { unsupported: Some("solver panic".into()), ..Default::default() };
                                done.push((i, r));
                            }
                        }
                    }
                }
            }
            out.lock().unwrap().push((c, done, st, rec));
        }
        let mut rec = Record::default();
        be.finish(&mut rec);
        out.lock().unwrap().push((usize::MAX, vec![], WaveStats::default(), rec));
        prof::flush();
    });
    let wall = t0.elapsed().as_secs_f64() * 1e3;
    let mut all = out.into_inner().unwrap();
    all.sort_by_key(|x| x.0);
    let mut results: Vec<BodyResult> = (0..e.bodies.len()).map(|_| BodyResult::default()).collect();
    let (mut stats, mut rec, mut chunk_stats) = (WaveStats::default(), Record::default(), vec![]);
    for (c, rs, st, r) in all {
        rec.merge(&r);
        if c == usize::MAX {
            continue;
        }
        for (i, x) in rs {
            results[i] = x;
        }
        stats.merge(&st);
        chunk_stats.push(st);
    }
    let run = Run { results, chunk_stats, stats, wall_ms: wall, setup_ms: 0.0, panics: panics.load(Ordering::Relaxed) };
    (run, rec)
}

/// Bodies whose results differ between two runs (compared field by field through their debug text). Closure
/// stand-in def ids come from a process-wide counter, so `def<digits>` is compared without the digits.
pub fn diff(a: &[BodyResult], b: &[BodyResult]) -> Vec<usize> {
    (0..a.len().min(b.len())).filter(|&i| canon(&a[i]) != canon(&b[i])).collect()
}

fn canon(r: &BodyResult) -> String {
    let s = format!("{r:?}");
    let mut out = String::with_capacity(s.len());
    let mut it = s.char_indices().peekable();
    while let Some((i, c)) = it.next() {
        out.push(c);
        if s[..=i].ends_with("def") {
            while it.peek().is_some_and(|x| x.1.is_ascii_digit()) {
                it.next();
            }
        }
    }
    out
}

/// A typed body as text (maps in key order), for comparing two runs whose results were imported into equal interners.
pub fn typed_text(t: &crate::typed::TypedBody) -> String {
    fn sorted<V: std::fmt::Debug>(m: &concorde_ty::solve_cpu::tcx::FxMap<u32, V>) -> String {
        let mut v: Vec<_> = m.iter().collect();
        v.sort_by_key(|x| *x.0);
        format!("{v:?}")
    }
    format!(
        "{} {:?} {:?} {:?} {} {} {} {} {:?} {:?} {} {:?}",
        t.def,
        t.ty,
        t.pexp,
        t.bm,
        sorted(&t.callee),
        sorted(&t.adj),
        sorted(&t.padj),
        sorted(&t.coerce_to),
        t.closures,
        t.params,
        t.ret,
        t.unsupported.as_deref().map(no_def_digits)
    )
}

/// `s` without the digits after `def` (closure stand-in defs in messages are numbered by a process-wide counter).
pub fn no_def_digits(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut it = s.char_indices().peekable();
    while let Some((i, c)) = it.next() {
        out.push(c);
        if s[..=i].ends_with("def") {
            while it.peek().is_some_and(|x| x.1.is_ascii_digit()) {
                it.next();
            }
        }
    }
    out
}
