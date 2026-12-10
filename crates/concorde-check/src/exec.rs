//! Running waves: bodies are cut into chunks (a chunk is one wave: flat arrays over its bodies), chunks run on
//! worker threads, each with its own solver (and so its own copy of the interner). `run` gives the oracle's printed
//! results; `run_typed` gives `TypedBody`s moved into the caller's interner (`merge`), the seam lowering reads.

use crate::ast::Body;
use crate::cx::{Chk, Lang};
use crate::facts::Facts;
use crate::gpu::prof::{self, sp};
use crate::merge::{Base, Delta, Export, Import};
use crate::result::BodyResult;
use crate::stats::WaveStats;
use crate::typed::TypedBody;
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
    let nw = pool.threads().max(1);
    type Done = (usize, Vec<(usize, BodyResult)>, WaveStats);
    let out: Mutex<Vec<Done>> = Mutex::new(vec![]);
    let setup = Mutex::new(0f64);
    let panics = AtomicUsize::new(0);
    let t0 = Instant::now();
    pool.run(&|id| {
        let ts = Instant::now();
        let mut solver = Some(Solver::new(w, tcx.clone()));
        if let Some(s) = solver.as_mut() {
            crate::gpu::t3probe::attach(s);
        }
        *setup.lock().unwrap() += ts.elapsed().as_secs_f64() * 1e3;
        // Static assignment (worker `id` takes chunks `id, id + nw, ..`), as in `run_typed`: results must not depend
        // on which worker happened to take a chunk.
        for c in (id..cs.len()).step_by(nw) {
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
        if let Some(s) = &mut solver {
            prof::roots(&s.stats.log);
            crate::gpu::t3probe::collect(s);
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

/// How a typed body came out (decided in the worker, where its type ids are valid).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// No unsupported construct, no error type and no unresolved inference variable in any expression or pattern.
    Clean,
    /// The checker gave up on the body (the reason).
    Unsupported(String),
    /// Some node has an error type (the kind of the first such node).
    ErrorType(&'static str),
    /// Some node still has an inference variable (the kind of the first such node).
    InferLeft(&'static str),
}

/// The typed results of a batch of bodies, in input order, with type ids in the caller's interner.
pub struct TypedRun {
    pub typed: Vec<TypedBody>,
    pub verdicts: Vec<Verdict>,
    pub stats: WaveStats,
    /// Wall time of the parallel checking (including the export of each chunk's new types).
    pub check_ms: f64,
    /// Serial import of the chunks' new types into the caller's interner.
    pub import_ms: f64,
    /// Parallel rewrite of the results into the caller's ids.
    pub fix_ms: f64,
    /// Solver construction (interner copy) per worker, summed.
    pub setup_ms: f64,
    pub panics: usize,
    pub chunks: usize,
    /// Types and lists the chunks added to the caller's interner.
    pub new_types: usize,
}

/// Expressions and patterns (the nodes the oracle comparison reads), except the path naming the struct or variant of
/// a struct expression or a tuple-struct / struct pattern, which has no type of its own (rustc records none).
fn typed_node(b: &Body, n: u32) -> bool {
    use crate::ast::k;
    if !crate::compare::comparable(b, n) {
        return false;
    }
    let p = b.parent[n as usize];
    let ctor_path = matches!(b.kind[n as usize], k::E_PATH | k::PAT_PATH)
        && p != crate::ast::NONE
        && p + 1 == n
        && matches!(b.kind[p as usize], k::E_STRUCT | k::PAT_STRUCT | k::PAT_TUPLE_STRUCT);
    !ctor_path
}

pub(crate) fn verdict(tcx: &Tcx, tb: &TypedBody, body: &Body) -> Verdict {
    use concorde_ty::consts::tf;
    if let Some(u) = &tb.unsupported {
        return Verdict::Unsupported(u.clone());
    }
    let mut infer = None;
    for (n, &t) in tb.ty.iter().enumerate() {
        if !typed_node(body, n as u32) {
            continue;
        }
        let fl = tcx.flags(t);
        if fl & tf::HAS_ERROR != 0 {
            return Verdict::ErrorType(concorde_syntax::ast::kind_name(body.kind[n]));
        }
        if fl & tf::HAS_INFER != 0 && infer.is_none() {
            infer = Some(concorde_syntax::ast::kind_name(body.kind[n]));
        }
    }
    match infer {
        Some(k) => Verdict::InferLeft(k),
        None => Verdict::Clean,
    }
}

/// The pieces of one chunk and its wave statistics.
pub(crate) type ChunkOut = (Vec<Part>, WaveStats);

/// One checked piece of a chunk (the whole chunk, or one body of a chunk that panicked): results in virtual ids.
pub(crate) struct Part {
    pub(crate) idx: Vec<usize>,
    pub(crate) typed: Vec<TypedBody>,
    pub(crate) verdicts: Vec<Verdict>,
    pub(crate) delta: Delta,
    /// The results' `body` fields are empty: `finish_typed` moves the bodies in (no copy per body).
    pub(crate) body_later: bool,
}

/// The typed results of a checked chunk, with their verdicts and the delta of new types (`chk.s` holds the types).
/// `pre`: the chunk's node types as `gpu::resolve` resolved them.
pub(crate) fn part_of(chk: &mut Chk, idx: &[usize], base: Base, pre: Option<&crate::gpu::resolve::Pre>) -> Part {
    let mut typed = {
        let _p = prof::span(sp::TYPED);
        chk.typed_with(false, pre)
    };
    let verdicts: Vec<Verdict> = {
        let _p = prof::span(sp::VERDICT);
        typed.iter().zip(&chk.bodies).map(|(tb, b)| verdict(&chk.s.tcx, tb, b)).collect()
    };
    let _p = prof::span(sp::EXPORT);
    let mut ex = Export::new(&chk.s.tcx, base);
    for tb in typed.iter_mut() {
        ex.body(tb);
    }
    Part { idx: idx.to_vec(), typed, verdicts, delta: ex.d, body_later: true }
}

/// A body whose solver panicked even when checked alone.
pub(crate) fn panicked(bodies: &[Body], i: usize) -> Part {
    let tb = TypedBody { def: bodies[i].def, unsupported: Some("solver panic".into()), ..Default::default() };
    Part {
        idx: vec![i],
        verdicts: vec![Verdict::Unsupported("solver panic".into())],
        typed: vec![tb],
        delta: Delta::default(),
        body_later: false,
    }
}

/// Checks chunk `idx` on the CPU; a chunk whose solver panics is retried body by body (each with a fresh solver).
#[allow(clippy::too_many_arguments)]
pub(crate) fn check_chunk_cpu<'w>(
    f: &'w Facts,
    w: &'w World,
    tcx: &Tcx,
    lang: &'w Lang,
    bodies: &'w [Body],
    solver: &mut Option<Solver<'w>>,
    idx: &[usize],
    panics: &AtomicUsize,
) -> ChunkOut {
    if let Some((p, s)) = attempt_typed(f, w, tcx, lang, bodies, solver, idx) {
        return (vec![p], s);
    }
    let (mut parts, mut st) = (vec![], WaveStats::default());
    for &i in idx {
        match attempt_typed(f, w, tcx, lang, bodies, solver, &[i]) {
            Some((p, s)) => {
                parts.push(p);
                st.merge(&s);
            }
            None => {
                panics.fetch_add(1, Ordering::Relaxed);
                parts.push(panicked(bodies, i));
            }
        }
    }
    (parts, st)
}

fn attempt_typed<'w>(
    f: &'w Facts,
    w: &'w World,
    tcx: &Tcx,
    lang: &'w Lang,
    bodies: &'w [Body],
    solver: &mut Option<Solver<'w>>,
    idx: &[usize],
) -> Option<(Part, WaveStats)> {
    let refs: Vec<&Body> = idx.iter().map(|&i| &bodies[i]).collect();
    let s = solver.take().unwrap_or_else(|| Solver::new(w, tcx.clone()));
    let base = Base::of(tcx);
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut chk = Chk::new(f, w, s, lang, refs);
        chk.run();
        let twin = crate::dbg::on(crate::dbg::RESOLVE_TWIN)
            .then(|| crate::gpu::resolve::twin_pre(&chk.s.tcx.ents, &chk.inf.ivar, &chk.ty, &chk.pexp));
        let pre = twin.as_ref().map(|(ty, pexp)| crate::gpu::resolve::Pre { ty, pexp });
        let part = part_of(&mut chk, idx, base, pre.as_ref());
        let st = chk.stats.clone();
        (part, st, chk.into_solver())
    }));
    match r {
        Ok((part, st, s)) => {
            *solver = Some(s);
            Some((part, st))
        }
        Err(_) => None,
    }
}

/// Checks `bodies` on `threads` workers (chunks of at most `max_nodes` nodes / `max_bodies` bodies, each worker with
/// its own copy of `tcx`), then moves every result into `tcx`: chunk deltas are imported in chunk order (so the ids
/// do not depend on thread timing) and the results rewritten in parallel. Closure stand-in defs are renumbered from
/// `w.defs.len()` in the same order.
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
    let slots: Mutex<Vec<Option<ChunkOut>>> = Mutex::new((0..cs.len()).map(|_| None).collect());
    let setup = Mutex::new(0f64);
    let panics = AtomicUsize::new(0);
    let t0 = Instant::now();
    {
        let shared: &Tcx = tcx;
        let (bodies, lang, cs) = (&bodies, &lang, &cs);
        let next = AtomicUsize::new(0);
        let (slots, setup, panics, next) = (&slots, &setup, &panics, &next);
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
                    }
                    if let Some(s) = solver.as_mut() {
                        crate::gpu::t3probe::collect(s);
                    }
                })
                .expect("checker thread");
            }
        });
    }
    let check_ms = t0.elapsed().as_secs_f64() * 1e3;
    let all: Vec<ChunkOut> = slots.into_inner().unwrap().into_iter().map(|s| s.unwrap()).collect();
    let setup_ms = *setup.lock().unwrap();
    finish_typed(w, tcx, bodies, all, threads, check_ms, setup_ms, panics.load(Ordering::Relaxed))
}

/// Moves the chunks' results (in chunk order) into `tcx`: their deltas imported serially, the results rewritten in
/// parallel on `threads` threads.
#[allow(clippy::too_many_arguments)]
pub(crate) fn finish_typed(
    w: &World,
    tcx: &mut Tcx,
    bodies: Vec<Body>,
    all: Vec<ChunkOut>,
    threads: usize,
    check_ms: f64,
    setup_ms: f64,
    panics: usize,
) -> TypedRun {
    if crate::dbg::on(crate::dbg::RESOLVE) {
        let m = &crate::gpu::resolve::MISMATCH;
        let (bad, all) = (m[0].load(Ordering::Relaxed), m[1].load(Ordering::Relaxed));
        eprintln!("[check] resolve: {all} precomputed node types compared with the CPU path, {bad} differ");
    }
    let chunks = all.len();
    let n = bodies.len();
    let t = Instant::now();
    let span = concorde_cpu::trace::span("check: import types (serial)");
    let n_before = tcx.ents.len() + tcx.pool.len();
    let mut stats = WaveStats::default();
    let mut maps = vec![];
    {
        let base = Base::of(tcx);
        let mut imp = Import::new(tcx, base, w.defs.len() as u32);
        for (parts, st) in &all {
            stats.merge(st);
            for p in parts {
                maps.push(imp.chunk(&p.delta));
            }
        }
    }
    let new_types = tcx.ents.len() + tcx.pool.len() - n_before;
    let import_ms = t.elapsed().as_secs_f64() * 1e3;
    drop(span);
    let t = Instant::now();
    let _span = concorde_cpu::trace::span("check: rewrite results");
    let mut parts: Vec<Part> = all.into_iter().flat_map(|(p, _)| p).collect();
    {
        let per = parts.len().div_ceil(threads.max(1)).max(1);
        std::thread::scope(|sc| {
            for (ps, ms) in parts.chunks_mut(per).zip(maps.chunks(per)) {
                sc.spawn(move || {
                    let _span = concorde_cpu::trace::span("check: rewrite results (thread)");
                    for (p, m) in ps.iter_mut().zip(ms) {
                        for tb in p.typed.iter_mut() {
                            m.body(tb);
                        }
                    }
                });
            }
        });
    }
    let mut typed: Vec<Option<TypedBody>> = (0..n).map(|_| None).collect();
    let mut verdicts: Vec<Verdict> = vec![Verdict::Clean; n];
    let mut bodies: Vec<Option<Body>> = bodies.into_iter().map(Some).collect();
    for p in parts {
        for ((i, mut tb), v) in p.idx.into_iter().zip(p.typed).zip(p.verdicts) {
            if p.body_later {
                tb.body = bodies[i].take().unwrap_or_default();
            }
            typed[i] = Some(tb);
            verdicts[i] = v;
        }
    }
    let fix_ms = t.elapsed().as_secs_f64() * 1e3;
    TypedRun {
        typed: typed.into_iter().map(|t| t.unwrap_or_default()).collect(),
        verdicts,
        stats,
        check_ms,
        import_ms,
        fix_ms,
        setup_ms,
        panics,
        chunks,
        new_types,
    }
}
