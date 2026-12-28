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
mod pack_adt;
mod pack_expr;
mod pack_ext;
mod ty;

pub use finish::{claim_back_batch, claim_back_gpu, claim_front, finish_body};
pub(crate) use finish::claim_back_gpu_lazy;
pub use pack::pack_body;
pub(crate) use ty::is_meta_gpu_suitable;

use crate::ast::Body;
use crate::cx::{Chk, ChkScratch, Lang};
use crate::exec::{ChunkOut, Part, Verdict, check_chunk_cpu, panicked, verdict};
use crate::facts::Facts;
use crate::gpu::punify::{self, PCaps};
use crate::gpu::punify_metal::{PIn, PRes, PunifyGpu};
use crate::gpu::tys::Tys;
use crate::merge::{Base, Export};
use crate::stats::WaveStats;
use crate::typed::TypedBody;
use concorde_ty::solve_cpu::{EnvTable, Solver, Tcx, World};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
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
enum Msg {
    Warm,
    TrimLarge,
    Run(usize, Vec<[u32; 4]>, usize, Vec<u32>, Vec<PIn>, Sender<Reply>),
}

static NEXT_GPU_GEN: AtomicU64 = AtomicU64::new(1);

/// Allocates a fresh shared base-prefix epoch for one `run_typed_shared` invocation so multiple concurrent GPU
/// feeder threads share the uploaded ~6.5 MiB base type table and only upload their small incremental suffix.
pub(crate) fn next_base_epoch() -> u64 {
    NEXT_GPU_GEN.fetch_add(1, Ordering::Relaxed)
}

/// Persistent per-feeder `Tcx` state so the GPU uploads only incremental type deltas across batches.
pub(crate) struct GpuTcx {
    tcx: Tcx,
    base: Base,
    base_epoch: u64,
    epoch: u64,
    sent_ents: usize,
    sent_pool: usize,
}

impl GpuTcx {
    pub(crate) fn new(base: &Tcx, base_epoch: u64) -> GpuTcx {
        GpuTcx {
            tcx: base.clone(),
            base: Base::of(base),
            base_epoch,
            epoch: NEXT_GPU_GEN.fetch_add(1, Ordering::Relaxed),
            sent_ents: 0,
            sent_pool: 0,
        }
    }
}

struct GpuSvc {
    tx: Sender<Msg>,
    base_epoch: u64,
    feeder_epoch: u64,
}

fn gpu_svc() -> &'static Mutex<GpuSvc> {
    static SVC: OnceLock<Mutex<GpuSvc>> = OnceLock::new();
    SVC.get_or_init(|| {
        let (tx, rx) = channel::<Msg>();
        std::thread::Builder::new()
            .name("check-co-gpu".into())
            .spawn(move || {
                let mut gpu: Option<Result<PunifyGpu, String>> = None;
                for msg in rx {
                    match msg {
                        Msg::Warm => {
                            let _ = gpu.get_or_insert_with(PunifyGpu::new);
                        }
                        Msg::TrimLarge => {
                            if gpu.as_ref().is_some_and(|r| r.as_ref().is_ok_and(|g| g.has_large_tables())) {
                                gpu = None;
                            }
                        }
                        Msg::Run(be, ents, bp, pool, drains, reply) => {
                            let g = gpu.get_or_insert_with(PunifyGpu::new);
                            let r = match g {
                                Ok(g) => g
                                    .append_types(be, &ents, bp, &pool)
                                    .and_then(|_| g.run(&drains).map(|(r, ms, _, _)| (r, ms))),
                                Err(e) => Err(e.clone()),
                            };
                            let _ = reply.send(r);
                        }
                    }
                }
            })
            .expect("check-co-gpu thread");
        Mutex::new(GpuSvc { tx, base_epoch: 0, feeder_epoch: 0 })
    })
}

/// Prewarms the `PunifyGpu` Metal library and buffers on the background `check-co-gpu` thread ahead of `run_typed`
/// so batch 0 pays 0 ms of cold shader compile / buffer allocation latency.
pub(crate) fn warm() {
    if enabled() {
        let guard = gpu_svc().lock().unwrap_or_else(|e| e.into_inner());
        let _ = guard.tx.send(Msg::Warm);
    }
}

/// Releases oversized Metal type-table buffers (`> 4 MiB` `eb` / `> 2 MiB` `pb`) held by the `check-co-gpu` daemon
/// after a large workspace `run_typed_shared` finishes so downstream borrowck/MIR/codegen don't carry dead GPU RSS.
pub(crate) fn trim_large_gpu_tables() {
    if enabled() {
        let mut guard = gpu_svc().lock().unwrap_or_else(|e| e.into_inner());
        guard.base_epoch = 0;
        guard.feeder_epoch = 0;
        let _ = guard.tx.send(Msg::TrimLarge);
    }
}

/// Exports a contiguous run of GPU-solved `(chunk_local_idx, TypedBody)` pairs into ONE `Part`, preserving exact
/// body-by-body interner IDs while sharing `Export`'s memo across closed bodies (resetting the memo only when a body
/// exported any `tk::INFER` variable, which can reuse var IDs from 0 in `gpu_tcx`).
fn export_gpu_run(
    tcx: &Tcx,
    base: Base,
    closure_min: u32,
    bodies: impl IntoIterator<Item = (usize, TypedBody)>,
) -> Part {
    let mut ex = Export::new(tcx, base);
    ex.closure_min = closure_min;
    let (mut idx, mut typed, mut verdicts) = (Vec::new(), Vec::new(), Vec::new());
    for (k, mut tb) in bodies {
        ex.body(&mut tb);
        if ex.has_body_vars() {
            ex.reset_memo();
        }
        idx.push(k);
        typed.push(tb);
        verdicts.push(Verdict::Clean);
    }
    Part { idx, typed, verdicts, delta: ex.finish(), body_later: true }
}

fn run_gpu_batch_inc(state: &mut GpuTcx, drains: Vec<PIn>) -> Reply {
    let (rtx, rrx) = channel();
    let (ne, np) = {
        let mut guard = gpu_svc().lock().unwrap_or_else(|e| e.into_inner());
        let (be, bp) = if guard.feeder_epoch == state.epoch {
            (state.sent_ents, state.sent_pool)
        } else if guard.base_epoch == state.base_epoch {
            (state.base.n_types as usize, state.base.pool as usize)
        } else {
            (0, 0)
        };
        let new_ents = state.tcx.ents_from(be);
        let new_pool = state.tcx.pool_from(bp);
        let (ne, np) = (be + new_ents.len(), bp + new_pool.len());
        guard.base_epoch = state.base_epoch;
        guard.feeder_epoch = state.epoch;
        guard.tx.send(Msg::Run(be, new_ents, bp, new_pool, drains, rtx)).map_err(|e| e.to_string())?;
        (ne, np)
    };
    let res = rrx.recv().map_err(|e| e.to_string())?;
    if res.is_ok() {
        state.sent_ents = ne;
        state.sent_pool = np;
    } else {
        state.sent_ents = 0;
        state.sent_pool = 0;
        let mut guard = gpu_svc().lock().unwrap_or_else(|e| e.into_inner());
        guard.base_epoch = 0;
        guard.feeder_epoch = 0;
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
    scratch: &mut Option<ChkScratch>,
    panics: &AtomicUsize,
) -> Vec<(usize, ChunkOut)> {
    let cpu_base = Base::of(on.0);
    let gpu_base = gpu_state.base;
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
        let drains: Vec<PIn> = packed.iter_mut().map(|p| std::mem::take(&mut p.drain)).collect();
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
            let chunk_out = check_chunk_cpu(f, w, on.0, on.1, lang, part, solver, scratch, &cpu_idx, panics);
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
            let p = export_gpu_run(
                &gpu_state.tcx,
                gpu_base,
                closure_min,
                gpu_bodies.into_iter().enumerate().map(|(k, tb)| (k, tb.unwrap())),
            );
            out.push((c, (vec![p], st)));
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
            gpu_base,
            cpu_base,
            solver,
            scratch,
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
    gpu_base: Base,
    cpu_base: Base,
    solver: &mut Option<Solver<'w>>,
    scratch: &mut Option<ChkScratch>,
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
    let sc = scratch.take().unwrap_or_default();
    let bulk = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut chk = Chk::new_with_scratch(f, w, s, lang, refs, sc);
        chk.run();
        let (typed, verdicts) = chk.typed_with_verdicts(false);
        if cfg!(debug_assertions) {
            for ((tb, b), v) in typed.iter().zip(&chk.bodies).zip(&verdicts) {
                debug_assert_eq!(&verdict(&chk.s.tcx, tb, b), v);
            }
        }
        let st = chk.stats.clone();
        let (s, sc) = chk.into_parts();
        (typed, verdicts, st, s, sc)
    }));

    let flush_gpu = |k: &mut usize, gpu_bodies: &mut [Option<TypedBody>], parts: &mut Vec<Part>| {
        let start = *k;
        while *k < part.len() && gpu_bodies[*k].is_some() {
            *k += 1;
        }
        let run = (start..*k).map(|j| (j, gpu_bodies[j].take().unwrap()));
        parts.push(export_gpu_run(gpu_tcx, gpu_base, closure_min, run));
    };

    let mut parts: Vec<Part> = Vec::new();
    match bulk {
        Ok((cpu_typed, cpu_verdicts, st, s, sc)) => {
            *scratch = Some(sc);
            stats.merge(&st);
            let mut cpu_slot: Vec<Option<(TypedBody, Verdict)>> = (0..part.len()).map(|_| None).collect();
            for ((&k, tb), v) in cpu_idx.iter().zip(cpu_typed).zip(cpu_verdicts) {
                cpu_slot[k] = Some((tb, v));
            }
            let mut k = 0usize;
            while k < part.len() {
                if gpu_bodies[k].is_some() {
                    flush_gpu(&mut k, gpu_bodies, &mut parts);
                } else {
                    let mut ex = Export::new(&s.tcx, cpu_base);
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
            let mut k = 0usize;
            while k < part.len() {
                if gpu_bodies[k].is_some() {
                    flush_gpu(&mut k, gpu_bodies, &mut parts);
                } else {
                    let (mut ps, st) = check_chunk_cpu(f, w, on.0, on.1, lang, part, solver, scratch, &[k], panics);
                    stats.merge(&st);
                    if ps.is_empty() {
                        panics.fetch_add(1, Ordering::Relaxed);
                        parts.push(panicked(part, k));
                    } else {
                        parts.append(&mut ps);
                    }
                    k += 1;
                }
            }
        }
    }
    (parts, stats)
}
