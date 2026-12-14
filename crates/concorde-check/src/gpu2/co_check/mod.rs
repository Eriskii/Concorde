//! Capability-aware GPU + CPU co-checker (`docs/GPU-FIRST.md`): classifies eligible closed-signature bodies, packs
//! their type equations into flat columns, solves them in bulk on Metal (`gpu::punify_metal::PunifyGpu`, bounded
//! under 50 ms per command buffer) on a dedicated GPU feeder thread running concurrently with the CPU worker pool
//! over a dynamic dual-ended chunk queue.
//!
//! Any body that uses unsupported AST constructs, hits an order-sensitive mark / mismatch / overflow on the GPU, or
//! fails post-unification exactness checks falls back seamlessly to the CPU checker. Because `typed_run`'s sequential
//! chunk importer imports deltas body-by-body in strict body order and GPU-solved bodies emit exact `TypedBody`s, the
//! resulting `TypedBody`s and interner IDs are bit-for-bit identical to 100% CPU checking.

mod finish;
mod known;
mod pack;
mod pack_expr;
mod pack_ext;
mod ty;

pub use finish::finish_body;
pub use pack::pack_body;
pub(crate) use ty::is_chunk_gpu_suitable;

use crate::ast::Body;
use crate::cx::{Chk, Lang};
use crate::exec::{ChunkOut, Part, Verdict, check_chunk_cpu, panicked, verdict};
use crate::facts::Facts;
use crate::gpu::punify::{self, PCaps};
use crate::gpu::punify_metal::{PIn, PRes, PunifyGpu};
use crate::gpu::tys::Tys;
use crate::merge::{Base, Export};
use crate::stats::WaveStats;
use crate::typed::TypedBody;
use concorde_ty::solve_cpu::{EnvTable, Solver, Tcx, World};
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Mutex, OnceLock};

/// Dual-ended chunk state for dynamic CPU + GPU co-processing.
pub const UNCLAIMED: u8 = 0;
pub const CLAIMED: u8 = 1;
pub const DONE: u8 = 2;

/// Maximum chunks claimed per GPU batch (keeps command buffers well under `MAX_PAIRS` and `< 50 ms`).
pub const GPU_BATCH_CHUNKS: usize = 16;
/// Maximum nodes per eligible body on the GPU fast path.
pub const MAX_BODY_NODES: usize = 1024;

/// Whether GPU co-checking is active: requires `Capabilities::global().has_gpu()` and `CONCORDE_CHECK_CPU_ONLY != 1`.
pub fn enabled() -> bool {
    concorde_cpu::Capabilities::global().has_gpu()
        && !std::env::var_os("CONCORDE_CHECK_CPU_ONLY").is_some_and(|v| v == "1")
}

/// Claims the next unclaimed chunk from the front (`0, 1, 2, ...`) for a CPU worker.
pub fn claim_front(states: &[AtomicU8], cpu_next: &AtomicUsize) -> Option<usize> {
    loop {
        let c = cpu_next.fetch_add(1, Ordering::Relaxed);
        if c >= states.len() {
            return None;
        }
        if states[c].compare_exchange(UNCLAIMED, CLAIMED, Ordering::AcqRel, Ordering::Acquire).is_ok() {
            return Some(c);
        }
    }
}

/// Claims up to `max_chunks` unclaimed chunks from the back (`n - 1, n - 2, ...`) for the GPU feeder.
/// Stops immediately once the two ends meet.
pub fn claim_back_batch(states: &[AtomicU8], gpu_next: &AtomicUsize, max_chunks: usize) -> Vec<usize> {
    let mut out = Vec::with_capacity(max_chunks);
    while out.len() < max_chunks {
        let cur = gpu_next.load(Ordering::Acquire);
        if cur == 0 {
            break;
        }
        if gpu_next.compare_exchange_weak(cur, cur - 1, Ordering::AcqRel, Ordering::Acquire).is_err() {
            continue;
        }
        let c = cur - 1;
        if states[c].compare_exchange(UNCLAIMED, CLAIMED, Ordering::AcqRel, Ordering::Acquire).is_ok() {
            out.push(c);
        } else {
            break;
        }
    }
    out
}

/// Adaptive back claim for the GPU feeder: skips chunks marked unsuitable, shrinks batch size as the ends converge,
/// and stops once `<= min_remain` chunks remain between `cpu_next` and `gpu_next` so the feeder never straggles.
pub fn claim_back_gpu(
    states: &[AtomicU8],
    suitable: &[bool],
    cpu_next: &AtomicUsize,
    gpu_next: &AtomicUsize,
    max_chunks: usize,
    min_remain: usize,
) -> Vec<usize> {
    let rem = gpu_next.load(Ordering::Acquire).saturating_sub(cpu_next.load(Ordering::Acquire));
    if rem <= min_remain {
        return Vec::new();
    }
    let want = ((rem - min_remain) / 2).clamp(1, max_chunks);
    let mut out = Vec::with_capacity(want);
    while out.len() < want {
        let cur = gpu_next.load(Ordering::Acquire);
        if cur <= cpu_next.load(Ordering::Acquire).saturating_add(min_remain) {
            break;
        }
        if gpu_next.compare_exchange_weak(cur, cur - 1, Ordering::AcqRel, Ordering::Acquire).is_err() {
            continue;
        }
        let c = cur - 1;
        if suitable[c] && states[c].compare_exchange(UNCLAIMED, CLAIMED, Ordering::AcqRel, Ordering::Acquire).is_ok() {
            out.push(c);
        }
    }
    out
}

/// Coercion verification policy recorded at each coercion site in `pack_body`.
#[derive(Clone, Copy)]
pub enum CoerceMode {
    /// Must resolve `from == to` to a coercion-trivial type (zero `Adj`, zero `coerce_to`).
    Trivial,
    /// Unambiguous coercion site: allows coercion-trivial `from == to`, pure `&T -> &T` / `&mut T -> &mut T` reborrow
    /// when `allow_ref` is true, or `from == !` (`Adj::NeverToAny`).
    Exact { allow_ref: bool },
}

/// Post-unification exactness check verified in `finish_body` after `punify` completes.
#[derive(Clone, Copy)]
pub enum PostCheck {
    BinOp { l: u32, r: u32, op: u8 },
    UnOp { op_node: u32, is_neg: bool },
    Deref { op_node: u32, expected_op: u32 },
    Field { base: u32, expected_base: u32, derefs: u8 },
    MethodRecv { recv: u32, expected_recv: u32, adj_kind: u8 },
    NonNever { expr: u32 },
    Cast { from_node: u32, target: u32 },
}

static STAT_PACKED: AtomicUsize = AtomicUsize::new(0);
static STAT_SOLVED: AtomicUsize = AtomicUsize::new(0);
static STAT_CHUNKS: AtomicUsize = AtomicUsize::new(0);

/// Resets per-run GPU co-check counters (`CONCORDE_CO_CHECK_STATS=1`).
pub fn reset_stats() {
    STAT_PACKED.store(0, Ordering::Relaxed);
    STAT_SOLVED.store(0, Ordering::Relaxed);
    STAT_CHUNKS.store(0, Ordering::Relaxed);
}

/// Prints GPU co-check coverage counters to stderr when `CONCORDE_CO_CHECK_STATS=1`.
pub fn report_stats(total_bodies: usize) {
    if std::env::var_os("CONCORDE_CO_CHECK_STATS").is_some_and(|v| v == "1") {
        let p = STAT_PACKED.load(Ordering::Relaxed);
        let s = STAT_SOLVED.load(Ordering::Relaxed);
        let c = STAT_CHUNKS.load(Ordering::Relaxed);
        eprintln!("co_check: packed {p} / gpu_solved {s} / total {total_bodies} bodies ({c} gpu chunks)");
    }
}

/// Packed flat-column representation of one eligible body, ready for `punify::drain_par` or `PunifyGpu::run`.
#[derive(Clone)]
pub struct PackedBody {
    pub drain: PIn,
    pub class: Vec<u8>,
    pub v_ty: Vec<u32>,
    pub pexp_var: Vec<u32>,
    pub bm: Vec<u8>,
    pub params: Vec<u32>,
    pub ret: u32,
    pub callees: Vec<(u32, u32, Vec<u32>)>,
    pub coercions: Vec<(u32, u32, CoerceMode)>,
    pub checks: Vec<PostCheck>,
}

/// CPU twin of the GPU co-checker: runs `punify::drain_par` on every `PackedBody` and materializes `TypedBody`s.
pub fn solve_twin(tcx: &mut Tcx, bodies: &[&Body], packed: &[PackedBody]) -> Vec<Option<TypedBody>> {
    let ents = tcx.to_ents_vec();
    let pool = tcx.to_pool_vec();
    let tys = Tys { ents: &ents, pool: &pool };
    let mut results = Vec::with_capacity(packed.len());
    for p in packed {
        let mut iv = p.drain.ivar.clone();
        let o = punify::drain_par(&tys, &mut iv, &p.drain.pairs, PCaps::DEFAULT);
        results.push(PRes { ivar: iv, marked: o.marked, cpu: o.status != 0 });
    }
    bodies.iter().zip(packed).zip(&results).map(|((b, p), r)| finish_body(tcx, b, p, r)).collect()
}

/// GPU co-checker on an explicit `PunifyGpu` instance (used by `tests/co_check.rs`).
pub fn solve_gpu_with(
    gpu: &mut PunifyGpu,
    tcx: &mut Tcx,
    bodies: &[&Body],
    packed: &[PackedBody],
) -> Result<(Vec<Option<TypedBody>>, f64), String> {
    let ents = tcx.to_ents_vec();
    let pool = tcx.to_pool_vec();
    gpu.set_types(&ents, &pool)?;
    let drains: Vec<PIn> = packed.iter().map(|p| p.drain.clone()).collect();
    let (res, ms, _, _) = gpu.run(&drains)?;
    let out = bodies.iter().zip(packed).zip(&res).map(|((b, p), r)| finish_body(tcx, b, p, r)).collect();
    Ok((out, ms))
}

type Reply = Result<(Vec<PRes>, f64), String>;
type Job = (usize, Vec<[u32; 4]>, usize, Vec<u32>, Vec<PIn>, Sender<Reply>);

static NEXT_GPU_GEN: AtomicU64 = AtomicU64::new(1);

/// Persistent per-feeder `Tcx` state so the GPU uploads only incremental type deltas across batches.
pub(crate) struct GpuTcx {
    tcx: Tcx,
    epoch: u64,
    sent_ents: usize,
    sent_pool: usize,
}

impl GpuTcx {
    pub(crate) fn new(base: &Tcx) -> GpuTcx {
        GpuTcx { tcx: base.clone(), epoch: NEXT_GPU_GEN.fetch_add(1, Ordering::Relaxed), sent_ents: 0, sent_pool: 0 }
    }
}

fn gpu_svc() -> &'static Mutex<(Sender<Job>, u64)> {
    static SVC: OnceLock<Mutex<(Sender<Job>, u64)>> = OnceLock::new();
    SVC.get_or_init(|| {
        let (tx, rx) = channel::<Job>();
        std::thread::Builder::new()
            .name("check-co-gpu".into())
            .spawn(move || {
                let mut gpu: Option<Result<PunifyGpu, String>> = None;
                for (be, ents, bp, pool, drains, reply) in rx {
                    let g = gpu.get_or_insert_with(PunifyGpu::new);
                    let r = match g {
                        Ok(g) => g
                            .append_types(be, &ents, bp, &pool)
                            .and_then(|_| g.run(&drains).map(|(r, ms, _, _)| (r, ms))),
                        Err(e) => Err(e.clone()),
                    };
                    let _ = reply.send(r);
                }
            })
            .expect("check-co-gpu thread");
        Mutex::new((tx, 0))
    })
}

/// Runs a batch of `PIn` drains on the persistent `check-co-gpu` Metal thread (started lazily on first use).
pub fn run_gpu_batch(ents: Vec<[u32; 4]>, pool: Vec<u32>, drains: Vec<PIn>) -> Reply {
    let (rtx, rrx) = channel();
    {
        let mut guard = gpu_svc().lock().unwrap_or_else(|e| e.into_inner());
        guard.1 = 0;
        guard.0.send((0, ents, 0, pool, drains, rtx)).map_err(|e| e.to_string())?;
    }
    rrx.recv().map_err(|e| e.to_string())?
}

fn run_gpu_batch_inc(state: &mut GpuTcx, drains: Vec<PIn>) -> Reply {
    let (rtx, rrx) = channel();
    let (ne, np) = {
        let mut guard = gpu_svc().lock().unwrap_or_else(|e| e.into_inner());
        let (be, bp) = if guard.1 == state.epoch { (state.sent_ents, state.sent_pool) } else { (0, 0) };
        let new_ents = state.tcx.ents_from(be);
        let new_pool = state.tcx.pool_from(bp);
        let (ne, np) = (be + new_ents.len(), bp + new_pool.len());
        guard.1 = state.epoch;
        guard.0.send((be, new_ents, bp, new_pool, drains, rtx)).map_err(|e| e.to_string())?;
        (ne, np)
    };
    let res = rrx.recv().map_err(|e| e.to_string())?;
    if res.is_ok() {
        state.sent_ents = ne;
        state.sent_pool = np;
    } else {
        state.sent_ents = 0;
        state.sent_pool = 0;
    }
    res
}

/// Checks a batch of chunks on the GPU feeder thread: packs all eligible bodies across the batch into ONE GPU
/// `PunifyGpu::run` call, materializes GPU-solved bodies, checks any remaining bodies with `solver`, and assembles
/// each chunk's `Part`s in strict `0..part.len()` body order so `Import::chunk` produces bit-for-bit identical
/// interner IDs and `TypedBody`s.
#[allow(clippy::too_many_arguments)]
pub(crate) fn check_chunks_hybrid<'w>(
    f: &'w Facts,
    w: &'w World,
    on: (&'w Tcx, Option<EnvTable<'w>>),
    lang: &'w Lang,
    batch: &[(usize, &'w [Body])],
    gpu_state: &mut GpuTcx,
    solver: &mut Option<Solver<'w>>,
    panics: &AtomicUsize,
) -> Vec<(usize, ChunkOut)> {
    let base = Base::of(on.0);
    let closure_min = w.defs.len() as u32;

    let mut packed_slots: Vec<Vec<Option<usize>>> = Vec::with_capacity(batch.len());
    let mut packed: Vec<PackedBody> = Vec::new();
    let mut packed_refs: Vec<&Body> = Vec::new();
    for &(_, part) in batch {
        let mut slots = Vec::with_capacity(part.len());
        for b in part {
            if let Some(p) = pack_body(f, w, &mut gpu_state.tcx, b) {
                slots.push(Some(packed.len()));
                packed.push(p);
                packed_refs.push(b);
            } else {
                slots.push(None);
            }
        }
        packed_slots.push(slots);
    }

    let mut gpu_done: Vec<Option<TypedBody>> = vec![None; packed.len()];
    STAT_CHUNKS.fetch_add(batch.len(), Ordering::Relaxed);
    STAT_PACKED.fetch_add(packed.len(), Ordering::Relaxed);
    if !packed.is_empty() {
        let _span = concorde_cpu::trace::span("check: GPU co-check batch");
        let drains: Vec<PIn> = packed.iter().map(|p| p.drain.clone()).collect();
        if let Ok((res, _ms)) = run_gpu_batch_inc(gpu_state, drains) {
            let mut solved = 0usize;
            for (i, ((b, p), r)) in packed_refs.iter().zip(&packed).zip(&res).enumerate() {
                gpu_done[i] = finish_body(&mut gpu_state.tcx, b, p, r);
                solved += gpu_done[i].is_some() as usize;
            }
            STAT_SOLVED.fetch_add(solved, Ordering::Relaxed);
        }
    }

    let mut out = Vec::with_capacity(batch.len());
    for (&(c, part), slots) in batch.iter().zip(packed_slots) {
        let mut gpu_bodies: Vec<Option<TypedBody>> =
            slots.into_iter().map(|s| s.and_then(|i| gpu_done[i].take())).collect();
        let cpu_idx: Vec<usize> = (0..part.len()).filter(|&k| gpu_bodies[k].is_none()).collect();
        if cpu_idx.len() == part.len() {
            let chunk_out = check_chunk_cpu(f, w, on.0, on.1, lang, part, solver, &cpu_idx, panics);
            out.push((c, chunk_out));
            continue;
        }
        if cpu_idx.is_empty() {
            let mut st = WaveStats {
                bodies: part.len(),
                nodes: part.iter().map(|b| b.len()).sum(),
                ..Default::default()
            };
            st.rounds = 1;
            st.rounds_total = 1;
            // Each GPU-packed body starts its local `ivar` numbering from 0 (sharing `tk::INFER` ids in `gpu_tcx`),
            // so each GPU body uses its own `Export` stamp (`MEMO` is thread-local and reused without reallocating).
            let mut parts = Vec::with_capacity(part.len());
            for (k, tb) in gpu_bodies.into_iter().enumerate() {
                let mut tb = tb.unwrap();
                let mut ex = Export::new(&gpu_state.tcx, base);
                ex.closure_min = closure_min;
                ex.body(&mut tb);
                parts.push(Part {
                    idx: vec![k],
                    typed: vec![tb],
                    verdicts: vec![Verdict::Clean],
                    delta: ex.finish(),
                    body_later: true,
                });
            }
            out.push((c, (parts, st)));
            continue;
        }
        let chunk_out = finish_mixed_chunk(
            f,
            w,
            on,
            lang,
            part,
            &mut gpu_bodies,
            &cpu_idx,
            &gpu_state.tcx,
            base,
            solver,
            panics,
        );
        out.push((c, chunk_out));
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn finish_mixed_chunk<'w>(
    f: &'w Facts,
    w: &'w World,
    on: (&'w Tcx, Option<EnvTable<'w>>),
    lang: &'w Lang,
    part: &'w [Body],
    gpu_bodies: &mut [Option<TypedBody>],
    cpu_idx: &[usize],
    gpu_tcx: &Tcx,
    base: Base,
    solver: &mut Option<Solver<'w>>,
    panics: &AtomicUsize,
) -> ChunkOut {
    let closure_min = w.defs.len() as u32;
    let mut stats = WaveStats {
        bodies: part.len() - cpu_idx.len(),
        nodes: (0..part.len()).filter(|&k| gpu_bodies[k].is_some()).map(|k| part[k].len()).sum(),
        ..Default::default()
    };

    let refs: Vec<&Body> = cpu_idx.iter().map(|&i| &part[i]).collect();
    let s = solver.take().unwrap_or_else(|| match on.1 {
        Some(t) => Solver::with_envs(w, on.0.clone(), t),
        None => Solver::new(w, on.0.clone()),
    });
    let bulk = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut chk = Chk::new(f, w, s, lang, refs);
        chk.run();
        let (typed, verdicts) = chk.typed_with_verdicts(false);
        if cfg!(debug_assertions) {
            for ((tb, b), v) in typed.iter().zip(&chk.bodies).zip(&verdicts) {
                debug_assert_eq!(&verdict(&chk.s.tcx, tb, b), v);
            }
        }
        let st = chk.stats.clone();
        (typed, verdicts, st, chk.into_solver())
    }));

    let mut parts: Vec<Part> = Vec::new();
    match bulk {
        Ok((cpu_typed, cpu_verdicts, st, s)) => {
            stats.merge(&st);
            let mut cpu_slot: Vec<Option<(TypedBody, Verdict)>> = (0..part.len()).map(|_| None).collect();
            for ((&k, tb), v) in cpu_idx.iter().zip(cpu_typed).zip(cpu_verdicts) {
                cpu_slot[k] = Some((tb, v));
            }
            let mut k = 0usize;
            while k < part.len() {
                if let Some(mut tb) = gpu_bodies[k].take() {
                    let mut ex = Export::new(gpu_tcx, base);
                    ex.closure_min = closure_min;
                    ex.body(&mut tb);
                    parts.push(Part {
                        idx: vec![k],
                        typed: vec![tb],
                        verdicts: vec![Verdict::Clean],
                        delta: ex.finish(),
                        body_later: true,
                    });
                    k += 1;
                } else {
                    let mut ex = Export::new(&s.tcx, base);
                    ex.closure_min = closure_min;
                    let (mut idx, mut typed, mut verdicts) = (vec![], vec![], vec![]);
                    while k < part.len() && gpu_bodies[k].is_none() {
                        let (mut tb, v) = cpu_slot[k].take().unwrap();
                        ex.body(&mut tb);
                        idx.push(k);
                        typed.push(tb);
                        verdicts.push(v);
                        k += 1;
                    }
                    parts.push(Part { idx, typed, verdicts, delta: ex.finish(), body_later: true });
                }
            }
            *solver = Some(s);
        }
        Err(_) => {
            for k in 0..part.len() {
                if let Some(mut tb) = gpu_bodies[k].take() {
                    let mut ex = Export::new(gpu_tcx, base);
                    ex.closure_min = closure_min;
                    ex.body(&mut tb);
                    parts.push(Part {
                        idx: vec![k],
                        typed: vec![tb],
                        verdicts: vec![Verdict::Clean],
                        delta: ex.finish(),
                        body_later: true,
                    });
                } else {
                    let (mut ps, st) = check_chunk_cpu(f, w, on.0, on.1, lang, part, solver, &[k], panics);
                    stats.merge(&st);
                    if ps.is_empty() {
                        panics.fetch_add(1, Ordering::Relaxed);
                        parts.push(panicked(part, k));
                    } else {
                        parts.append(&mut ps);
                    }
                }
            }
        }
    }
    (parts, stats)
}
