//! Running waves: bodies are cut into chunks (a chunk is one wave: flat arrays over its bodies), chunks run on
//! worker threads, each with its own solver (and so its own copy of the interner). `run` gives the oracle's printed
//! results; `run_typed` gives `TypedBody`s moved into the caller's interner (`merge`), the seam lowering reads.

use crate::ast::Body;
use crate::cx::{Chk, ChkScratch, Lang};
use crate::facts::Facts;
use crate::merge::{Base, Delta, Export};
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

/// Splits bodies on crate boundaries and node/body caps so every chunk checks bodies of a single crate and
/// `Solver::set_krate` never clears the solver cache mid-chunk.
pub(crate) fn chunks_by_krate(bodies: &[Body], krate: &[u32], max_nodes: usize, max_bodies: usize) -> Vec<Vec<usize>> {
    let mut out: Vec<Vec<usize>> = vec![];
    let (mut cur, mut n, mut ck) = (vec![], 0usize, None);
    for (i, b) in bodies.iter().enumerate() {
        let bk = krate.get(b.def as usize).copied();
        if !cur.is_empty() && (n + b.len() > max_nodes || cur.len() >= max_bodies || bk != ck) {
            out.push(std::mem::take(&mut cur));
            n = 0;
        }
        ck = bk;
        n += b.len();
        cur.push(i);
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// Single-pass chunk plan for `run_typed_shared`: contiguous crate-bounded chunk ranges, LPT-sorted mega-body chunk
/// indices (`>= 2048` nodes), and immutable `(def, ret_override)` metadata slices for small-body (`< 256` nodes)
/// chunks so the GPU feeder can evaluate signature/predicate suitability lazily without blocking CPU worker wakeup.
pub(crate) struct ChunkPlan {
    pub(crate) ranges: Vec<std::ops::Range<usize>>,
    pub(crate) heavy: Vec<usize>,
    pub(crate) gpu_meta: Vec<(u32, u32)>,
    pub(crate) gpu_meta_ranges: Vec<std::ops::Range<usize>>,
    pub(crate) any_gpu_cand: bool,
}

/// Node-budgeted single-crate contiguous chunk plan for `run_typed_shared`:
/// - caps multi-body chunks at `max_nodes.min(3584)` AST nodes and `96` bodies (respecting explicit small caller
///   body caps `< 64` such as unit tests), keeping `std` at ~620 crate-contiguous chunks with warm `Solver` caches,
/// - isolates genuine mega-bodies (`>= 2048` AST nodes, e.g. `regex_automata` DFAs) into solo 1-body chunks so LPT
///   dispatch starts them at `t = 0` without splitting normal `500–2000`-node `std` bodies across crate boundaries,
/// - splits on crate boundaries so `Solver::set_krate` never clears its cache mid-chunk,
/// - collects lightweight `(def, ret_override)` metadata for `< 256`-node chunks in the same pass when `collect_gpu`.
pub(crate) fn plan_chunks(
    bodies: &[Body],
    krate: &[u32],
    max_nodes: usize,
    max_bodies: usize,
    collect_gpu: bool,
) -> ChunkPlan {
    const MAX_NODES: usize = 3584;
    const MAX_BODIES: usize = 96;
    const GIANT_BODY_NODES: usize = 2048;
    const GPU_MAX_BODY: usize = 256;
    let node_cap = max_nodes.clamp(1, MAX_NODES);
    let body_cap = if max_bodies >= 64 { MAX_BODIES } else { max_bodies.max(1) };
    let solo_nodes = GIANT_BODY_NODES.min(node_cap);
    let mut ranges: Vec<std::ops::Range<usize>> = Vec::with_capacity(bodies.len() / 48 + 16);
    let mut heavy_scored: Vec<(bool, u32, usize, usize)> = Vec::new();
    let mut gpu_meta: Vec<(u32, u32)> = if collect_gpu { Vec::with_capacity(bodies.len() / 2) } else { Vec::new() };
    let mut gpu_meta_ranges: Vec<std::ops::Range<usize>> =
        if collect_gpu { Vec::with_capacity(bodies.len() / 48 + 16) } else { Vec::new() };
    let mut any_gpu_cand = false;

    let (mut start, mut count, mut nodes, mut ck) = (0usize, 0usize, 0usize, None);
    let (mut all_small, mut meta_lo) = (true, 0usize);

    let flush = |start: usize,
                 count: &mut usize,
                 nodes: &mut usize,
                 all_small: &mut bool,
                 meta_lo: &mut usize,
                 ranges: &mut Vec<std::ops::Range<usize>>,
                 gpu_meta: &mut Vec<(u32, u32)>,
                 gpu_meta_ranges: &mut Vec<std::ops::Range<usize>>,
                 any_gpu_cand: &mut bool| {
        if *count == 0 {
            return;
        }
        ranges.push(start..start + *count);
        if collect_gpu {
            let need = (*count / 2).max(1);
            if *all_small && gpu_meta.len() - *meta_lo >= need {
                gpu_meta_ranges.push(*meta_lo..gpu_meta.len());
                *any_gpu_cand = true;
            } else {
                gpu_meta.truncate(*meta_lo);
                gpu_meta_ranges.push(0..0);
            }
        }
        *count = 0;
        *nodes = 0;
        *all_small = true;
        *meta_lo = gpu_meta.len();
    };

    for (i, b) in bodies.iter().enumerate() {
        let bl = b.len();
        let bk = krate.get(b.def as usize).copied();
        if bl >= solo_nodes {
            flush(
                start,
                &mut count,
                &mut nodes,
                &mut all_small,
                &mut meta_lo,
                &mut ranges,
                &mut gpu_meta,
                &mut gpu_meta_ranges,
                &mut any_gpu_cand,
            );
            let c = ranges.len();
            ranges.push(i..i + 1);
            if bl >= GIANT_BODY_NODES {
                heavy_scored.push((bl >= 4096, bk.unwrap_or(u32::MAX), bl, c));
                if collect_gpu {
                    gpu_meta_ranges.push(0..0);
                }
            } else if collect_gpu {
                if bl > 0 && bl < GPU_MAX_BODY && b.n_unexpanded == 0 && !b.wk && b.ret_override != concorde_ty::consts::UNSET {
                    let lo = gpu_meta.len();
                    gpu_meta.push((b.def, b.ret_override));
                    gpu_meta_ranges.push(lo..lo + 1);
                    any_gpu_cand = true;
                } else {
                    gpu_meta_ranges.push(0..0);
                }
            }
            start = i + 1;
            ck = None;
            meta_lo = gpu_meta.len();
            continue;
        }
        if count > 0 && (nodes + bl > node_cap || count >= body_cap || bk != ck) {
            flush(
                start,
                &mut count,
                &mut nodes,
                &mut all_small,
                &mut meta_lo,
                &mut ranges,
                &mut gpu_meta,
                &mut gpu_meta_ranges,
                &mut any_gpu_cand,
            );
        }
        if count == 0 {
            start = i;
            meta_lo = gpu_meta.len();
            all_small = true;
        }
        ck = bk;
        count += 1;
        nodes += bl;
        if collect_gpu && all_small {
            if bl >= GPU_MAX_BODY {
                all_small = false;
                gpu_meta.truncate(meta_lo);
            } else if bl > 0 && b.n_unexpanded == 0 && !b.wk && b.ret_override != concorde_ty::consts::UNSET {
                gpu_meta.push((b.def, b.ret_override));
            }
        }
    }
    flush(
        start,
        &mut count,
        &mut nodes,
        &mut all_small,
        &mut meta_lo,
        &mut ranges,
        &mut gpu_meta,
        &mut gpu_meta_ranges,
        &mut any_gpu_cand,
    );
    heavy_scored.sort_unstable_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| if a.0 { b.2.cmp(&a.2) } else { a.1.cmp(&b.1).then_with(|| b.2.cmp(&a.2)) })
            .then_with(|| a.3.cmp(&b.3))
    });
    let heavy = heavy_scored.into_iter().map(|x| x.3).collect();
    ChunkPlan { ranges, heavy, gpu_meta, gpu_meta_ranges, any_gpu_cand }
}

#[cfg(test)]
pub(crate) fn chunks_by_krate_budgeted(
    bodies: &[Body],
    krate: &[u32],
    max_nodes: usize,
    max_bodies: usize,
) -> Vec<std::ops::Range<usize>> {
    plan_chunks(bodies, krate, max_nodes, max_bodies, false).ranges
}

#[allow(clippy::too_many_arguments)]
fn attempt<'w>(
    f: &'w Facts,
    w: &'w World,
    tcx: &Tcx,
    lang: &'w Lang,
    bodies: &'w [Body],
    solver: &mut Option<Solver<'w>>,
    scratch: &mut Option<ChkScratch>,
    idx: &[usize],
) -> Option<(Vec<BodyResult>, WaveStats)> {
    let refs: Vec<&Body> = idx.iter().map(|&i| &bodies[i]).collect();
    let s = solver.take().unwrap_or_else(|| Solver::new(w, tcx.clone()));
    let sc = scratch.take().unwrap_or_default();
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut chk = Chk::new_with_scratch(f, w, s, lang, refs, sc);
        chk.run();
        let res = chk.results();
        let st = chk.stats.clone();
        let (s, sc) = chk.into_parts();
        (res, st, s, sc)
    }));
    match r {
        Ok((res, st, s, sc)) => {
            *solver = Some(s);
            *scratch = Some(sc);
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
    let cs = chunks_by_krate(bodies, &f.krate, max_nodes, max_bodies);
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
        let mut scratch: Option<ChkScratch> = None;
        *setup.lock().unwrap() += ts.elapsed().as_secs_f64() * 1e3;
        // Static assignment (worker `id` takes chunks `id, id + nw, ..`), as in `run_typed`: results must not depend
        // on which worker happened to take a chunk.
        for c in (id..cs.len()).step_by(nw) {
            let mut done: Vec<(usize, BodyResult)> = vec![];
            let mut st = WaveStats::default();
            // A chunk that panics inside the solver is retried body by body; a body that still panics is reported.
            match attempt(f, w, tcx, &lang, bodies, &mut solver, &mut scratch, &cs[c]) {
                Some((res, s)) => {
                    done.extend(cs[c].iter().copied().zip(res));
                    st = s;
                }
                None => {
                    for &i in &cs[c] {
                        match attempt(f, w, tcx, &lang, bodies, &mut solver, &mut scratch, &[i]) {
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
    /// A type error (`errors.rs`; the first one's message): rustc rejects the program, or the checker has a gap.
    TypeError(String),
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
pub(crate) fn typed_node(b: &Body, n: u32) -> bool {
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
    use crate::errors::ek;
    if let Some(e) = tb
        .errors
        .iter()
        .find(|e| e.kind & ek::LENIENT == 0 && !matches!(e.kind, ek::UNSUPPORTED | ek::ERROR_TYPE | ek::INFER_LEFT))
    {
        return Verdict::TypeError(e.msg.clone());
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
pub(crate) fn part_of(chk: &mut Chk, idx: &[usize], base: Base) -> Part {
    let (mut typed, verdicts) = chk.typed_with_verdicts(false);
    if cfg!(debug_assertions) {
        for ((tb, b), v) in typed.iter().zip(&chk.bodies).zip(&verdicts) {
            debug_assert_eq!(&verdict(&chk.s.tcx, tb, b), v);
        }
    }
    let mut ex = Export::new(&chk.s.tcx, base);
    ex.closure_min = chk.w.defs.len() as u32;
    for tb in typed.iter_mut() {
        ex.body(tb);
    }
    Part { idx: idx.to_vec(), typed, verdicts, delta: ex.finish(), body_later: true }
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

/// Checks chunk `idx` on the CPU (reusing per-worker [`ChkScratch`] across chunks); a chunk whose solver panics is
/// retried body by body (each with a fresh solver). `tcx` is the interner `solver` started from (fresh solvers too:
/// with `table` as their envs computed ahead of time when given, `Solver::with_envs`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn check_chunk_cpu<'w>(
    f: &'w Facts,
    w: &'w World,
    tcx: &Tcx,
    table: Option<concorde_ty::solve_cpu::EnvTable<'w>>,
    lang: &'w Lang,
    bodies: &'w [Body],
    solver: &mut Option<Solver<'w>>,
    scratch: &mut Option<ChkScratch>,
    idx: &[usize],
    panics: &AtomicUsize,
) -> ChunkOut {
    if let Some((p, s)) = attempt_typed(f, w, tcx, table, lang, bodies, solver, scratch, idx) {
        return (vec![p], s);
    }
    let (mut parts, mut st) = (vec![], WaveStats::default());
    for &i in idx {
        match attempt_typed(f, w, tcx, table, lang, bodies, solver, scratch, &[i]) {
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

#[allow(clippy::too_many_arguments)]
fn attempt_typed<'w>(
    f: &'w Facts,
    w: &'w World,
    tcx: &Tcx,
    table: Option<concorde_ty::solve_cpu::EnvTable<'w>>,
    lang: &'w Lang,
    bodies: &'w [Body],
    solver: &mut Option<Solver<'w>>,
    scratch: &mut Option<ChkScratch>,
    idx: &[usize],
) -> Option<(Part, WaveStats)> {
    let refs: Vec<&Body> = idx.iter().map(|&i| &bodies[i]).collect();
    let s = solver.take().unwrap_or_else(|| match table {
        Some(t) => Solver::with_envs(w, tcx.clone(), t),
        None => Solver::new(w, tcx.clone()),
    });
    let sc = scratch.take().unwrap_or_default();
    let base = Base::of(tcx);
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut chk = Chk::new_with_scratch(f, w, s, lang, refs, sc);
        chk.run();
        let part = part_of(&mut chk, idx, base);
        let st = chk.stats.clone();
        let (s, sc) = chk.into_parts();
        (part, st, s, sc)
    }));
    match r {
        Ok((part, st, s, sc)) => {
            *solver = Some(s);
            *scratch = Some(sc);
            Some((part, st))
        }
        Err(_) => None,
    }
}

pub use crate::typed_run::{
    AfterImport, EnvLater, Shared, join_bg_drops, run_typed, run_typed_beside, run_typed_shared, warm_pool,
};

#[cfg(test)]
mod tests {
    use super::chunks_by_krate_budgeted;
    use crate::ast::Body;

    fn sized_body(def: u32, nodes: usize) -> Body {
        Body { def, kind: vec![0; nodes], ..Default::default() }
    }

    #[test]
    fn budgeted_chunks_isolate_giants_and_respect_caps() {
        let krate = vec![0, 0, 0, 0, 1, 1, 1];
        let bodies = vec![
            sized_body(0, 800),
            sized_body(1, 800),
            sized_body(2, 2200), // mega-giant (>= 2048): solo chunk
            sized_body(3, 1200),
            sized_body(4, 2500), // mega-giant in crate 1: solo chunk
            sized_body(5, 2100), // mega-giant in crate 1: solo chunk
            sized_body(6, 900),
        ];
        let ranges = chunks_by_krate_budgeted(&bodies, &krate, 4000, 64);
        assert_eq!(ranges, vec![0..2, 2..3, 3..4, 4..5, 5..6, 6..7]);

        // Verify default body cap lifts to 96, node cap respects <= 3584, and small caller caps stay intact.
        let krate2 = vec![0; 120];
        let small: Vec<Body> = (0..120).map(|i| sized_body(i, 10)).collect();
        let ranges2 = chunks_by_krate_budgeted(&small, &krate2, 4000, 64);
        assert_eq!(ranges2, vec![0..96, 96..120]);
        let ranges3 = chunks_by_krate_budgeted(&small[..10], &krate2[..10], 4000, 4);
        assert_eq!(ranges3, vec![0..4, 4..8, 8..10]);
        let med: Vec<Body> = (0..10).map(|i| sized_body(i, 500)).collect();
        let ranges4 = chunks_by_krate_budgeted(&med, &krate2[..10], 4000, 64);
        assert_eq!(ranges4, vec![0..7, 7..10]);
    }

    #[test]
    fn plan_chunks_collects_gpu_meta_and_heavy_in_one_pass() {
        use super::plan_chunks;
        // Crate 0: 2 small clean bodies -> GPU candidate chunk 0
        // Crate 1: 1 small clean + 1 >= 256 body -> NOT GPU candidate (chunk 1 empty range)
        // Crate 2: 1 mega-giant (4200) -> solo heavy chunk 2
        // Crate 3: 4 small bodies where 3 have wk=true -> 1 < (4/2) clean -> NOT GPU candidate (chunk 3 empty range)
        let krate = vec![0, 0, 1, 1, 2, 3, 3, 3, 3];
        let mut wk_body = sized_body(6, 20);
        wk_body.wk = true;
        let mut wk_body2 = sized_body(7, 20);
        wk_body2.wk = true;
        let mut wk_body3 = sized_body(8, 20);
        wk_body3.wk = true;
        let bodies = vec![
            sized_body(0, 30),
            sized_body(1, 40),
            sized_body(2, 30),
            sized_body(3, 300),
            sized_body(4, 4200),
            sized_body(5, 20),
            wk_body,
            wk_body2,
            wk_body3,
        ];
        let plan = plan_chunks(&bodies, &krate, 4000, 64, true);
        assert_eq!(plan.ranges, vec![0..2, 2..4, 4..5, 5..9]);
        assert_eq!(plan.heavy, vec![2]);
        assert!(plan.any_gpu_cand);
        assert_eq!(plan.gpu_meta_ranges.len(), 4);
        assert_eq!(&plan.gpu_meta[plan.gpu_meta_ranges[0].clone()], &[(0, 0), (1, 0)]);
        assert!(plan.gpu_meta_ranges[1].is_empty());
        assert!(plan.gpu_meta_ranges[2].is_empty());
        assert!(plan.gpu_meta_ranges[3].is_empty());
    }
}
