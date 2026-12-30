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

/// AST complexity summary used by [`plan_chunks`] to isolate giant `match`-heavy stragglers (`>= 64` arms) and
/// order LPT heavy chunks by true type-checking cost rather than raw node count alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BodyCost {
    nodes: usize,
    cost: usize,
    giant_match: bool,
}

const GIANT_MATCH_ARMS: usize = 64;
const GIANT_MATCH_MIN_NODES: usize = 256;

#[inline]
fn body_complexity(b: &Body) -> BodyCost {
    use crate::ast::k;
    let nodes = b.len();
    if nodes < GIANT_MATCH_MIN_NODES {
        return BodyCost { nodes, cost: nodes, giant_match: false };
    }
    let mut total_arms = 0usize;
    let mut max_match_arms = 0usize;
    let mut calls = 0usize;
    let mut closures = 0usize;
    for (n, &kd) in b.kind.iter().enumerate() {
        match kd {
            k::ARM => total_arms += 1,
            k::E_CALL | k::E_METHOD => calls += 1,
            k::E_CLOSURE => closures += 1,
            k::E_MATCH if b.size.get(n).copied().unwrap_or(0) >= 128 => {
                let mut arms = 0usize;
                for c in b.children(n as u32) {
                    if b.kind[c as usize] == k::ARM {
                        arms += 1;
                    }
                }
                if arms > max_match_arms {
                    max_match_arms = arms;
                }
            }
            _ => {}
        }
    }
    let giant_match = max_match_arms >= GIANT_MATCH_ARMS || total_arms >= GIANT_MATCH_ARMS * 2;
    let bonus = if giant_match { max_match_arms.max(total_arms) * 8 } else { 0 };
    let cost = nodes + total_arms * 4 + calls * 2 + closures * 8 + bonus;
    BodyCost { nodes, cost, giant_match }
}

/// Node-budgeted single-crate contiguous chunk plan for `run_typed_shared`:
/// - caps multi-body chunks at `max_nodes.min(3584)` AST nodes and `96` bodies (respecting explicit small caller
///   body caps `< 64` such as unit tests), keeping `std` at ~620 crate-contiguous chunks with warm `Solver` caches,
/// - isolates genuine mega-bodies (`>= 2048` AST nodes, e.g. `regex_automata` DFAs) AND giant `match`-heavy bodies
///   (`>= 64` arms, e.g. `syn`, `rustc_middle`, `bevy_pbr`) into solo 1-body chunks so LPT dispatch starts them at
///   `t = 0` without blocking sibling bodies,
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
    const HEAVY_BODY_NODES: usize = 512;
    const HEAVY_BODY_COST: usize = 768;
    const GPU_MAX_BODY: usize = 256;
    let node_cap = max_nodes.clamp(1, MAX_NODES);
    let body_cap = if max_bodies >= 64 { MAX_BODIES } else { max_bodies.max(1) };
    let solo_nodes = GIANT_BODY_NODES.min(node_cap);
    struct Acc {
        collect_gpu: bool,
        ranges: Vec<std::ops::Range<usize>>,
        /// `(tier, max_body_cost, total_chunk_cost, chunk_idx)` for LPT heavy scheduling.
        heavy_scored: Vec<(u8, usize, usize, usize)>,
        gpu_meta: Vec<(u32, u32)>,
        gpu_meta_ranges: Vec<std::ops::Range<usize>>,
        any_gpu_cand: bool,
        start: usize,
        count: usize,
        nodes: usize,
        cost: usize,
        max_body: usize,
        max_body_cost: usize,
        all_small: bool,
        meta_lo: usize,
    }
    impl Acc {
        fn flush(&mut self) {
            if self.count == 0 {
                return;
            }
            let c = self.ranges.len();
            self.ranges.push(self.start..self.start + self.count);
            if self.max_body >= HEAVY_BODY_NODES || self.max_body_cost >= HEAVY_BODY_COST {
                self.heavy_scored.push((1, self.max_body_cost, self.cost, c));
            }
            if self.collect_gpu {
                let need = (self.count / 2).max(1);
                if self.all_small && self.gpu_meta.len() - self.meta_lo >= need {
                    self.gpu_meta_ranges.push(self.meta_lo..self.gpu_meta.len());
                    self.any_gpu_cand = true;
                } else {
                    self.gpu_meta.truncate(self.meta_lo);
                    self.gpu_meta_ranges.push(0..0);
                }
            }
            (self.count, self.nodes, self.cost, self.max_body, self.max_body_cost, self.all_small, self.meta_lo) =
                (0, 0, 0, 0, 0, true, self.gpu_meta.len());
        }
    }
    let mut acc = Acc {
        collect_gpu,
        ranges: Vec::with_capacity(bodies.len() / 48 + 16),
        heavy_scored: Vec::new(),
        gpu_meta: if collect_gpu { Vec::with_capacity(bodies.len() / 2) } else { Vec::new() },
        gpu_meta_ranges: if collect_gpu { Vec::with_capacity(bodies.len() / 48 + 16) } else { Vec::new() },
        any_gpu_cand: false,
        start: 0,
        count: 0,
        nodes: 0,
        cost: 0,
        max_body: 0,
        max_body_cost: 0,
        all_small: true,
        meta_lo: 0,
    };
    let mut ck = None;

    for (i, b) in bodies.iter().enumerate() {
        let bc = body_complexity(b);
        let bl = bc.nodes;
        let bk = krate.get(b.def as usize).copied();
        if bl >= solo_nodes || bc.giant_match {
            acc.flush();
            let c = acc.ranges.len();
            acc.ranges.push(i..i + 1);
            if bl >= GIANT_BODY_NODES || bc.giant_match {
                acc.heavy_scored.push((2, bc.cost, bc.cost, c));
            }
            if collect_gpu {
                acc.gpu_meta_ranges.push(0..0);
            }
            acc.start = i + 1;
            ck = None;
            acc.meta_lo = acc.gpu_meta.len();
            continue;
        }
        if acc.count > 0 && (acc.nodes + bl > node_cap || acc.count >= body_cap || bk != ck) {
            acc.flush();
        }
        if acc.count == 0 {
            acc.start = i;
            acc.meta_lo = acc.gpu_meta.len();
            acc.all_small = true;
        }
        ck = bk;
        acc.count += 1;
        acc.nodes += bl;
        acc.cost += bc.cost;
        acc.max_body = acc.max_body.max(bl);
        acc.max_body_cost = acc.max_body_cost.max(bc.cost);
        if bl > GPU_MAX_BODY {
            acc.all_small = false;
            if collect_gpu {
                acc.gpu_meta.truncate(acc.meta_lo);
            }
        } else if collect_gpu
            && acc.all_small
            && bl > 0
            && b.n_unexpanded == 0
            && !b.wk
            && b.ret_override != concorde_ty::consts::UNSET
        {
            acc.gpu_meta.push((b.def, b.ret_override));
        }
    }
    acc.flush();
    // Schedule solo mega-bodies / giant-match bodies (`tier 2`) strictly highest-AST-cost-first from `t = 0`,
    // followed by complex multi-body chunks (`tier 1`) ordered by max body cost, total chunk cost, then late crate
    // (`c DESC`) so hard workspace/`rustc_*`/`bevy_*` bodies never tail-straggle behind easy small-body chunks.
    acc.heavy_scored.sort_unstable_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| b.2.cmp(&a.2))
            .then_with(|| if a.0 == 2 { a.3.cmp(&b.3) } else { b.3.cmp(&a.3) })
    });
    let heavy = acc.heavy_scored.into_iter().map(|x| x.3).collect();
    ChunkPlan {
        ranges: acc.ranges,
        heavy,
        gpu_meta: acc.gpu_meta,
        gpu_meta_ranges: acc.gpu_meta_ranges,
        any_gpu_cand: acc.any_gpu_cand,
    }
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
fn attempt_chunk<'w, R>(
    f: &'w Facts,
    w: &'w World,
    tcx: &Tcx,
    table: Option<concorde_ty::solve_cpu::EnvTable<'w>>,
    lang: &'w Lang,
    bodies: &'w [Body],
    solver: &mut Option<Solver<'w>>,
    scratch: &mut Option<ChkScratch>,
    idx: &[usize],
    extract: impl FnOnce(&mut Chk<'w>) -> R,
) -> Option<(R, WaveStats)> {
    let refs: Vec<&Body> = idx.iter().map(|&i| &bodies[i]).collect();
    let chunk_krate = refs.first().map(|b| f.krate.get(b.def as usize).copied());
    let had_solver = solver.is_some();
    let s = solver.take().unwrap_or_else(|| match table {
        Some(t) => Solver::with_envs(w, tcx.clone(), t),
        None => Solver::new(w, tcx.clone()),
    });
    let sc = scratch.take().unwrap_or_default();
    let warm = had_solver && chunk_krate.is_some() && sc.warm_krate == chunk_krate;
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut chk = if warm {
            Chk::new_with_scratch_warm(f, w, s, lang, refs, sc)
        } else {
            Chk::new_with_scratch(f, w, s, lang, refs, sc)
        };
        chk.run();
        let out = extract(&mut chk);
        let st = chk.stats.clone();
        let single_krate = chk.single_krate;
        let (s, mut sc) = chk.into_parts();
        sc.warm_krate = if single_krate { chunk_krate } else { None };
        (out, st, s, sc)
    }));
    match r {
        Ok((out, st, s, sc)) => {
            *solver = Some(s);
            *scratch = Some(sc);
            Some((out, st))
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
            match attempt_chunk(f, w, tcx, None, &lang, bodies, &mut solver, &mut scratch, &cs[c], |c| c.results()) {
                Some((res, s)) => {
                    done.extend(cs[c].iter().copied().zip(res));
                    st = s;
                }
                None => {
                    for &i in &cs[c] {
                        match attempt_chunk(f, w, tcx, None, &lang, bodies, &mut solver, &mut scratch, &[i], |c| c.results()) {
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
    let delta = ex.finish();
    Part { idx: idx.to_vec(), typed, verdicts, delta, body_later: true }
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
    let base = Base::of(tcx);
    if let Some((p, s)) = attempt_chunk(f, w, tcx, table, lang, bodies, solver, scratch, idx, |c| part_of(c, idx, base))
    {
        return (vec![p], s);
    }
    let (mut parts, mut st) = (vec![], WaveStats::default());
    for &i in idx {
        match attempt_chunk(f, w, tcx, table, lang, bodies, solver, scratch, &[i], |c| part_of(c, &[i], base)) {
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
        // Crate 1: 1 small clean + 1 > 256 body -> NOT GPU candidate (chunk 1 empty range)
        // Crate 2: 1 mega-giant (4200) -> solo heavy chunk 2
        // Crate 3: 4 small bodies where 3 have wk=true -> 1 < (4/2) clean -> NOT GPU candidate (chunk 3 empty range)
        let krate = vec![0, 0, 1, 1, 2, 3, 3, 3, 3];
        let wk_body = |def: u32| {
            let mut b = sized_body(def, 20);
            b.wk = true;
            b
        };
        let bodies = vec![
            sized_body(0, 30),
            sized_body(1, 40),
            sized_body(2, 30),
            sized_body(3, 300),
            sized_body(4, 4200),
            sized_body(5, 20),
            wk_body(6),
            wk_body(7),
            wk_body(8),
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

    #[test]
    fn plan_chunks_lpt_prioritizes_giants_then_heavy_late_chunks() {
        use super::plan_chunks;
        // Chunk 0 (crate 0): heavy multi-body (3 * 900 = 2700 nodes, max_body = 900)
        // Chunk 1 (crate 1): solo giant (2600 nodes)
        // Chunk 2 (crate 2): heavy multi-body (3 * 900 = 2700 nodes, max_body = 900, later crate)
        // Chunk 3 (crate 3): larger solo giant (3900 nodes)
        // Chunk 4 (crate 4): single complex body (1500 nodes < 2048 total, max_body = 1500 -> beats max_body=900!)
        // Chunk 5 (crate 5): many medium-small bodies (8 * 300 = 2400 nodes, max_body = 300 < 512 -> NOT heavy!)
        let mut krate = vec![0, 0, 0, 1, 2, 2, 2, 3, 4];
        krate.extend(std::iter::repeat_n(5, 8));
        let mut bodies = vec![
            sized_body(0, 900),
            sized_body(1, 900),
            sized_body(2, 900),
            sized_body(3, 2600),
            sized_body(4, 900),
            sized_body(5, 900),
            sized_body(6, 900),
            sized_body(7, 3900),
            sized_body(8, 1500),
        ];
        for i in 0..8 {
            bodies.push(sized_body(9 + i, 300));
        }
        let plan = plan_chunks(&bodies, &krate, 4000, 64, false);
        assert_eq!(plan.ranges, vec![0..3, 3..4, 4..7, 7..8, 8..9, 9..17]);
        // Solo giants first (3900 before 2600), then Tier 1 by max_body DESC (1500 before 900),
        // then late crate 2 before 0; chunk 5 (max_body=300) is excluded from heavy.
        assert_eq!(plan.heavy, vec![3, 1, 4, 2, 0]);
    }

    #[test]
    fn same_crate_chunks_reuse_warm_solver_caches_and_reset_on_krate_change() {
        use super::{attempt_chunk, part_of};
        use crate::cx::{ChkScratch, Lang};
        use crate::merge::Base;
        use crate::test_util::{Ast, base_tcx, def, empty_facts, empty_world, fn_sig};
        use concorde_resolve::consts::dk;
        use concorde_ty::consts::{NONE, ty};
        use concorde_ty::solve_cpu::Solver;

        let mut tcx = base_tcx();
        let sig_u32 = fn_sig(&mut tcx, &[], ty::UINT0 + 2);
        tcx.freeze();
        let base = Base::of(&tcx);

        let mut w = empty_world(4);
        w.defs = vec![def(dk::MOD, NONE, 0), def(dk::FN, 0, 0), def(dk::FN, 0, 0), def(dk::FN, 0, 0)];
        (w.ty_of[1], w.ty_of[2], w.ty_of[3]) = (sig_u32, sig_u32, sig_u32);
        let mut f = empty_facts(&w);
        f.krate = vec![0, 0, 0, 1];
        let lang = Lang::new(&f);
        let bodies = vec![Ast::fn_lit(1, 1, false).0, Ast::fn_lit(2, 2, false).0, Ast::fn_lit(3, 3, false).0];

        let mut solver = Some(Solver::new(&w, tcx.clone()));
        let mut scratch: Option<ChkScratch> = None;

        let (p0, _) = attempt_chunk(&f, &w, &tcx, None, &lang, &bodies, &mut solver, &mut scratch, &[0], |c| {
            c.oblig_ok.insert((0, 99, ty::BOOL, NONE), ());
            part_of(c, &[0], base)
        })
        .expect("chunk 0");
        assert_eq!(p0.verdicts, vec![super::Verdict::Clean]);
        assert_eq!(scratch.as_ref().unwrap().warm_krate, Some(Some(0)));

        // Second chunk in same crate 0 must keep `oblig_ok` warm.
        let mut saw_warm = false;
        let (p1, _) = attempt_chunk(&f, &w, &tcx, None, &lang, &bodies, &mut solver, &mut scratch, &[1], |c| {
            saw_warm = c.oblig_ok.contains_key(&(0, 99, ty::BOOL, NONE));
            part_of(c, &[1], base)
        })
        .expect("chunk 1");
        assert!(saw_warm, "same-crate chunk must reuse warm solver caches");
        assert_eq!(p1.verdicts, vec![super::Verdict::Clean]);

        // Third chunk in crate 1 must clear `oblig_ok` and update `warm_krate` to crate 1.
        let mut saw_stale = true;
        let (p2, _) = attempt_chunk(&f, &w, &tcx, None, &lang, &bodies, &mut solver, &mut scratch, &[2], |c| {
            saw_stale = c.oblig_ok.contains_key(&(0, 99, ty::BOOL, NONE));
            part_of(c, &[2], base)
        })
        .expect("chunk 2");
        assert!(!saw_stale, "cross-crate chunk must clear warm solver caches");
        assert_eq!(scratch.as_ref().unwrap().warm_krate, Some(Some(1)));
        assert_eq!(p2.verdicts, vec![super::Verdict::Clean]);
    }

    #[test]
    fn wave136_plan_chunks_isolates_giant_match_bodies_and_ranks_by_ast_cost() {
        use super::plan_chunks;
        use crate::ast::{NONE, k};

        fn match_body(def: u32, n_arms: usize) -> Body {
            let mut b = Body { def, ..Default::default() };
            let root = b.push(k::FN, 0, NONE, NONE, [NONE, NONE]);
            let blk = b.push(k::E_BLOCK, 0, NONE, root, [NONE, NONE]);
            let m = b.push(k::E_MATCH, 0, NONE, blk, [NONE, NONE]);
            let scrut = b.push(k::E_LIT, 0, NONE, m, [NONE, NONE]);
            b.size[scrut as usize] = 1;
            for _ in 0..n_arms {
                let arm = b.push(k::ARM, 0, NONE, m, [NONE, NONE]);
                let pat = b.push(k::PAT_WILD, 0, NONE, arm, [NONE, NONE]);
                let call = b.push(k::E_CALL, 0, NONE, arm, [NONE, NONE]);
                let lit = b.push(k::E_LIT, 0, NONE, call, [NONE, NONE]);
                b.size[pat as usize] = 1;
                b.size[lit as usize] = 1;
                b.size[call as usize] = 2;
                b.size[arm as usize] = 4;
            }
            b.size[m as usize] = b.len() as u32 - m;
            b.size[blk as usize] = b.len() as u32 - blk;
            b.size[root as usize] = b.len() as u32;
            b
        }

        // Body 0 (crate 0): small 100-node body
        // Body 1 (crate 0): 72-arm match (292 nodes < 2048!) -> MUST be isolated solo as Tier 2!
        // Body 2 (crate 0): small 100-node body
        // Body 3 (crate 1): 128-arm match (516 nodes < 2048!) -> MUST be isolated solo & outrank 72-arm match!
        // Body 4 (crate 2): plain 2100-node mega-body -> Tier 2, ranked by AST cost vs giant matches
        let krate = vec![0, 0, 0, 1, 2];
        let bodies = vec![
            sized_body(0, 100),
            match_body(1, 72),
            sized_body(2, 100),
            match_body(3, 128),
            sized_body(4, 2100),
        ];
        assert!(bodies[1].len() < 2048 && bodies[3].len() < 2048);
        let plan = plan_chunks(&bodies, &krate, 4000, 64, false);
        assert_eq!(plan.ranges, vec![0..1, 1..2, 2..3, 3..4, 4..5]);
        // Costs: chunk 3 (128-arm: 2308) > chunk 4 (2100) > chunk 1 (72-arm: 1300).
        assert_eq!(plan.heavy, vec![3, 4, 1]);
    }
}
