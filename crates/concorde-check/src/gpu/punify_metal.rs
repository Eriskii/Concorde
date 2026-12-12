//! The Metal side of parallel unification (`shaders/check_punify.metal`; the CPU twin is `punify`).
//!
//! A batch is any number of drains (each its chunk's variable table before the drain and its queued pairs): one
//! command buffer runs `P_PASSES` passes of `chk_punify` (the first over every pair, the others over what the previous
//! pass carried, with their threadgroups computed on the GPU by `chk_punify_args`), then `chk_punify_cycles`. Every
//! thread is bounded by `P_FUEL` loop steps (`P_FREE` its own, the rest from the buffer's pool) and a buffer holds at
//! most `MAX_PAIRS` pairs, so its worst case, every thread out of fuel in every dispatch, is `worst_case_ms`.
//!
//! `ECHK_PUNIFY_GPU=k` (with `ECHK_PAR_DRAIN=1`): the k-th drain of every chunk (`all`: every drain, in batches of
//! 256 per worker) also runs on the GPU, all of a worker's in one batch at its end; every drain the GPU did not mark is
//! compared with the sequential drain variable by variable (`Infer::drain`, resolved types).

use super::resident_metal::{LANE_STEP_NS, THROUGHPUT_DERATE};
use concorde_gpu::{GpuBuffer, LibrarySpec, MetalContext, safety};
use concorde_ty::consts::ck;
use std::cell::RefCell;
use std::sync::mpsc::{Sender, channel};
use std::sync::{Mutex, OnceLock};

const RES: &str = include_str!("../../shaders/check_punify.metal");

/// A thread's own stack, its fuel (the std build's threads take at most 24 steps), its free steps.
pub const P_STACK: u32 = 32;
pub const P_FUEL: u32 = 256;
pub const P_FREE: u32 = 32;
pub const P_OCC: u32 = 64;
/// Passes of `chk_punify` per command buffer (each after the first runs only on what the previous one carried).
pub const P_PASSES: usize = 4;
/// Pairs per command buffer at most, the capacities of the carried, deferred and bound lists, the pool.
pub const MAX_PAIRS: usize = 1 << 16;
pub const POOL: u32 = 1 << 19;

/// The worst case of one command buffer (every thread of every dispatch out of fuel), in milliseconds: `P_PASSES`
/// passes and the cycle check, each bounded by the latency of `P_FUEL` steps and the derated throughput of all.
pub fn worst_case_ms() -> f64 {
    let latency = P_FUEL as f64 * LANE_STEP_NS / 1e6;
    let n = MAX_PAIRS as u64;
    let steps = (n * P_FREE as u64 + POOL as u64).min(n * P_FUEL as u64);
    let throughput = steps as f64 * THROUGHPUT_DERATE / safety::STEPS_PER_US / 1e3;
    (P_PASSES + 1) as f64 * latency.max(throughput)
}

pub fn header() -> String {
    let mut h = super::msl::header();
    h.push_str(safety::FUEL_MSL);
    let mut d = |name: &str, v: u32| h.push_str(&format!("#define {name} {v}u\n"));
    d("CK_INFER", ck::INFER);
    d("P_STACK", P_STACK);
    d("P_FUEL", P_FUEL);
    d("P_FREE", P_FREE);
    d("P_OCC", P_OCC);
    d("P_OCCURS_POPS", super::punify::OCCURS_POPS);
    d("P_CONST_CHAIN", super::punify::CONST_CHAIN);
    h
}

pub fn specs() -> Vec<LibrarySpec<'static>> {
    let h: &'static str = Box::leak(header().into_boxed_str());
    let sources: &'static [(&'static str, &'static str)] =
        Box::leak(vec![("header", h), ("punify", RES)].into_boxed_slice());
    vec![LibrarySpec {
        label: "concorde-check/punify",
        sources,
        kernels: &["chk_punify", "chk_punify_args", "chk_punify_cycles"],
    }]
}

/// Mirrors `struct PPair`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct PPair {
    a: u32,
    b: u32,
    tag: u32,
    drain: u32,
}

/// Mirrors `struct PDrain`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct PDrain {
    var_off: u32,
    n_vars: u32,
    pad0: u32,
    pad1: u32,
}

/// One drain: the variable table before it, its pairs `(a, b, body)`.
#[derive(Clone, Default)]
pub struct PIn {
    pub ivar: Vec<u32>,
    pub pairs: Vec<(u32, u32, u32)>,
}

/// One drain on the GPU: the table after it, whether it must be drained again on the CPU.
#[derive(Clone, Default)]
pub struct PRes {
    pub ivar: Vec<u32>,
    pub marked: bool,
}

pub struct PunifyGpu {
    ctx: MetalContext,
    eb: GpuBuffer<[u32; 4]>,
    pb: GpuBuffer<u32>,
    n_types: u32,
    pool_len: u32,
    ivar: GpuBuffer<u32>,
    drains: GpuBuffer<PDrain>,
    a: GpuBuffer<PPair>,
    b: GpuBuffer<PPair>,
    n_in: GpuBuffer<u32>,
    ctl: GpuBuffer<u32>,
    deferred: GpuBuffer<[u32; 4]>,
    bound: GpuBuffer<[u32; 2]>,
    marks: GpuBuffer<u32>,
    args: GpuBuffer<u32>,
    pool: GpuBuffer<u32>,
}

fn grow<T: Copy>(ctx: &MetalContext, b: &mut GpuBuffer<T>, need: usize) -> Result<(), String> {
    if b.len() < need {
        *b = ctx.alloc_buffer::<T>(need.next_power_of_two().max(1024))?;
    }
    Ok(())
}

impl PunifyGpu {
    pub fn new() -> Result<PunifyGpu, String> {
        let w = worst_case_ms();
        assert!(w < safety::TARGET_MS, "chk_punify: worst case {w:.1} ms");
        let mut ctx = MetalContext::empty()?;
        ctx.add_libraries(&specs())?;
        Ok(PunifyGpu {
            eb: ctx.alloc_buffer(1)?,
            pb: ctx.alloc_buffer(1)?,
            n_types: 0,
            pool_len: 0,
            ivar: ctx.alloc_buffer(1 << 16)?,
            drains: ctx.alloc_buffer(1024)?,
            a: ctx.alloc_buffer(MAX_PAIRS)?,
            b: ctx.alloc_buffer(MAX_PAIRS)?,
            n_in: ctx.alloc_buffer(4)?,
            ctl: ctx.alloc_buffer(4)?,
            deferred: ctx.alloc_buffer(MAX_PAIRS)?,
            bound: ctx.alloc_buffer(MAX_PAIRS)?,
            marks: ctx.alloc_buffer(1024)?,
            args: ctx.alloc_buffer(4)?,
            pool: ctx.alloc_buffer(1)?,
            ctx,
        })
    }

    pub fn set_types(&mut self, ents: &[[u32; 4]], pool: &[u32]) -> Result<(), String> {
        self.eb = self.ctx.upload_slice(ents)?;
        self.pb = self.ctx.upload_slice(pool)?;
        self.n_types = ents.len() as u32;
        self.pool_len = pool.len() as u32;
        Ok(())
    }

    /// Runs `drains`, at most `MAX_PAIRS` pairs per command buffer. Returns each drain's result, the GPU time in all
    /// and of the slowest command buffer, and the command buffers.
    pub fn run(&mut self, drains: &[PIn]) -> Result<(Vec<PRes>, f64, f64, usize), String> {
        let (mut res, mut ms, mut max_ms, mut bufs) = (Vec::with_capacity(drains.len()), 0.0, 0.0f64, 0);
        let mut i = 0;
        while i < drains.len() {
            let (mut j, mut np) = (i, 0);
            while j < drains.len() && (j == i || np + drains[j].pairs.len() <= MAX_PAIRS) {
                np += drains[j].pairs.len();
                j += 1;
            }
            if np > MAX_PAIRS {
                // A drain too large for one buffer: drained on the CPU.
                res.push(PRes { ivar: drains[i].ivar.clone(), marked: true });
                i += 1;
                continue;
            }
            let (r, t) = self.batch(&drains[i..j])?;
            res.extend(r);
            ms += t;
            max_ms = max_ms.max(t);
            bufs += 1;
            i = j;
        }
        Ok((res, ms, max_ms, bufs))
    }

    fn batch(&mut self, drains: &[PIn]) -> Result<(Vec<PRes>, f64), String> {
        let n_vars: usize = drains.iter().map(|d| d.ivar.len()).sum();
        let n_pairs: usize = drains.iter().map(|d| d.pairs.len()).sum();
        let ctx = &self.ctx;
        grow(ctx, &mut self.ivar, n_vars.max(1))?;
        grow(ctx, &mut self.drains, drains.len().max(1))?;
        grow(ctx, &mut self.marks, drains.len().max(1))?;
        {
            let (iv, dr, pa) = (self.ivar.as_mut_slice(), self.drains.as_mut_slice(), self.a.as_mut_slice());
            let (mut off, mut k) = (0usize, 0usize);
            for (c, d) in drains.iter().enumerate() {
                iv[off..off + d.ivar.len()].copy_from_slice(&d.ivar);
                dr[c] = PDrain { var_off: off as u32, n_vars: d.ivar.len() as u32, ..Default::default() };
                for &(a, b, body) in &d.pairs {
                    pa[k] = PPair { a, b, tag: body & 0x7FFF_FFFF, drain: c as u32 };
                    k += 1;
                }
                off += d.ivar.len();
            }
        }
        self.marks.as_mut_slice()[..drains.len()].fill(0);
        self.ctl.as_mut_slice().fill(0);
        self.n_in.as_mut_slice()[0] = n_pairs as u32;
        self.pool.as_mut_slice()[0] = POOL;
        let caps: [u32; 4] = [self.n_types, self.pool_len, MAX_PAIRS as u32, MAX_PAIRS as u32];
        let b = self.ctx.begin_batch()?;
        let bind = |b: &concorde_gpu::CommandBatch, ins: &GpuBuffer<PPair>, outs: &GpuBuffer<PPair>| {
            b.set_buffer(0, &self.eb);
            b.set_buffer(1, &self.pb);
            b.set_buffer(2, &self.ivar);
            b.set_buffer(3, &self.drains);
            b.set_buffer(4, ins);
            b.set_buffer(5, &self.n_in);
            b.set_buffer(6, outs);
            b.set_buffer(7, &self.ctl);
            b.set_buffer(8, &self.deferred);
            b.set_buffer(9, &self.bound);
            b.set_buffer(10, &self.marks);
            b.set_bytes(11, &caps);
            b.set_buffer(12, &self.n_in);
            b.set_buffer(13, &self.args);
            b.set_buffer(30, &self.pool);
        };
        for pass in 0..P_PASSES {
            let (ins, outs) = if pass % 2 == 0 { (&self.a, &self.b) } else { (&self.b, &self.a) };
            if pass > 0 {
                b.bind_pipeline(self.ctx.pipeline("chk_punify_args"));
                bind(&b, ins, outs);
                b.dispatch_threads(1, 1);
            }
            b.bind_pipeline(self.ctx.pipeline("chk_punify"));
            bind(&b, ins, outs);
            if pass == 0 {
                b.dispatch_threads(n_pairs, 64);
            } else {
                b.dispatch_threadgroups_indirect(&self.args, 0, 64);
            }
        }
        b.bind_pipeline(self.ctx.pipeline("chk_punify_cycles"));
        bind(&b, &self.a, &self.b);
        b.dispatch_threads(MAX_PAIRS, 64);
        let ms = b.commit_and_wait()?;
        // Pairs still left after the last pass: their drains go to the CPU.
        let left_buf = if P_PASSES.is_multiple_of(2) { &self.a } else { &self.b };
        let ctl = self.ctl.as_slice();
        let left = (ctl[1] as usize).min(MAX_PAIRS);
        let mut marks: Vec<bool> = self.marks.as_slice()[..drains.len()].iter().map(|&m| m != 0).collect();
        for p in &left_buf.as_slice()[..left] {
            marks[p.drain as usize] = true;
        }
        if ctl[0] != 0 {
            marks.iter_mut().for_each(|m| *m = true);
        }
        let iv = self.ivar.as_slice();
        let mut out = Vec::with_capacity(drains.len());
        let mut off = 0usize;
        for (c, d) in drains.iter().enumerate() {
            out.push(PRes { ivar: iv[off..off + d.ivar.len()].to_vec(), marked: marks[c] });
            off += d.ivar.len();
        }
        Ok((out, ms))
    }
}

type Reply = Result<(Vec<PRes>, f64, f64, usize), String>;
type Job = (Vec<[u32; 4]>, Vec<u32>, Vec<PIn>, Sender<Reply>);

/// Runs `drains` against the type table on the punify GPU thread (started on first use).
pub fn run_drains(ents: Vec<[u32; 4]>, pool: Vec<u32>, drains: Vec<PIn>) -> Reply {
    static SVC: OnceLock<Mutex<Sender<Job>>> = OnceLock::new();
    let tx = SVC.get_or_init(|| {
        let (tx, rx) = channel::<Job>();
        std::thread::Builder::new()
            .name("check-punify-gpu".into())
            .spawn(move || {
                let mut gpu: Option<Result<PunifyGpu, String>> = None;
                for (ents, pool, drains, reply) in rx {
                    let g = gpu.get_or_insert_with(PunifyGpu::new);
                    let r = match g {
                        Ok(g) => g.set_types(&ents, &pool).and_then(|_| g.run(&drains)),
                        Err(e) => Err(e.clone()),
                    };
                    let _ = reply.send(r);
                }
            })
            .expect("GPU thread");
        Mutex::new(tx)
    });
    let (rtx, rrx) = channel();
    tx.lock().unwrap_or_else(|e| e.into_inner()).send((ents, pool, drains, rtx)).map_err(|e| e.to_string())?;
    rrx.recv().map_err(|e| e.to_string())?
}

/// `ECHK_PUNIFY_GPU`: `None` off, `Some(None)` every drain, `Some(Some(k))` the k-th drain of every chunk.
pub fn capture() -> Option<Option<u32>> {
    static C: OnceLock<Option<Option<u32>>> = OnceLock::new();
    *C.get_or_init(|| std::env::var("ECHK_PUNIFY_GPU").ok().map(|v| if v == "all" { None } else { v.parse().ok() }))
}

/// Captured drains of a worker, and the type table (entries, pool) of its last chunk.
type Pending = (Vec<PIn>, Vec<[u32; 4]>, Vec<u32>);

thread_local! {
    /// This worker's: every captured drain reads a prefix of its last chunk's table.
    static PENDING: RefCell<Pending> = RefCell::default();
}

/// What the GPU check of a run found.
#[derive(Default, Clone, Debug)]
pub struct Totals {
    pub drains: u64,
    pub pairs: u64,
    pub marked: u64,
    pub compared: u64,
    pub differ: u64,
    pub ms: f64,
    pub max_ms: f64,
    pub buffers: u64,
    pub errors: u64,
}

static TOTAL: Mutex<Option<Totals>> = Mutex::new(None);

/// A drain about to run (`Infer::drain_parallel`): captured if `ECHK_PUNIFY_GPU` asks for drain `index` of its chunk.
pub fn note_drain(index: u32, ivar: &[u32], pairs: &[(u32, u32, u32)]) {
    let Some(want) = capture() else { return };
    if want.is_some_and(|k| k != index) {
        return;
    }
    PENDING.with(|p| p.borrow_mut().0.push(PIn { ivar: ivar.to_vec(), pairs: pairs.to_vec() }));
}

/// At a chunk's end: its type table (every captured drain of the worker reads a prefix of it). Every drain mode sends
/// the queue every 256 drains.
pub fn chunk_end(ents: &[[u32; 4]], pool: &[u32]) {
    if capture().is_none() {
        return;
    }
    let send = PENDING.with(|p| {
        let mut p = p.borrow_mut();
        p.1 = ents.to_vec();
        p.2 = pool.to_vec();
        capture() == Some(None) && p.0.len() >= 256
    });
    if send {
        flush();
    }
}

/// Sends this worker's captured drains to the GPU and compares every drain it did not mark with the sequential drain.
pub fn flush() {
    if capture().is_none() {
        return;
    }
    let (drains, ents, pool) = PENDING.with(|p| {
        let mut p = p.borrow_mut();
        (std::mem::take(&mut p.0), p.1.clone(), p.2.clone())
    });
    if drains.is_empty() {
        return;
    }
    let mut t = Totals { drains: drains.len() as u64, ..Default::default() };
    t.pairs = drains.iter().map(|d| d.pairs.len() as u64).sum();
    match run_drains(ents.clone(), pool.clone(), drains.clone()) {
        Ok((res, ms, max_ms, bufs)) => {
            t.ms = ms;
            t.max_ms = max_ms;
            t.buffers = bufs as u64;
            let tcx_view = concorde_ty::interner::TyView { ents: &ents, pool: &pool, n_types: ents.len() };
            let mut tcx = concorde_ty::solve_cpu::Tcx::from_view(tcx_view, pool.len());
            for (d, r) in drains.iter().zip(&res) {
                if r.marked {
                    t.marked += 1;
                    continue;
                }
                let mut seq = crate::infer::Infer::new(0);
                seq.ivar = d.ivar.clone();
                seq.eqs = d.pairs.iter().map(|&(a, b, _)| (a, b)).collect();
                seq.drain_seq(&mut tcx);
                t.compared += 1;
                let same = (0..d.ivar.len() as u32).all(|v| {
                    let x = tcx.infer(v, 0);
                    tcx.resolve_all(x, &r.ivar) == tcx.resolve_all(x, &seq.ivar)
                });
                t.differ += !same as u64;
            }
        }
        Err(e) => {
            eprintln!("punify GPU: {e}");
            t.errors += 1;
        }
    }
    let mut g = TOTAL.lock().unwrap_or_else(|e| e.into_inner());
    let g = g.get_or_insert_with(Totals::default);
    g.drains += t.drains;
    g.pairs += t.pairs;
    g.marked += t.marked;
    g.compared += t.compared;
    g.differ += t.differ;
    g.ms += t.ms;
    g.max_ms = g.max_ms.max(t.max_ms);
    g.buffers += t.buffers;
    g.errors += t.errors;
}

static LAST: Mutex<Option<Totals>> = Mutex::new(None);

/// The totals `report` printed last.
pub fn last() -> Totals {
    LAST.lock().unwrap_or_else(|e| e.into_inner()).clone().unwrap_or_default()
}

/// The run's totals as a line (empty when nothing ran).
pub fn report() -> String {
    let Some(t) = TOTAL.lock().unwrap_or_else(|e| e.into_inner()).take() else { return String::new() };
    *LAST.lock().unwrap_or_else(|e| e.into_inner()) = Some(t.clone());
    format!(
        "punify on the GPU: {} drains, {} pairs, {} marked (drained again on the CPU), {} compared with the sequential \
         drain ({} differ); {:.3} ms in {} command buffers (the slowest {:.3} ms; at most {:.1} by construction), {} \
         errors\n",
        t.drains,
        t.pairs,
        t.marked,
        t.compared,
        t.differ,
        t.ms,
        t.buffers,
        t.max_ms,
        worst_case_ms(),
        t.errors
    )
}
