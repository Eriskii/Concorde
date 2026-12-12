//! The Metal side of parallel unification (`shaders/check_punify.metal`; the CPU twin is `punify`).
//!
//! A batch is any number of drains (each its chunk's variable table before the drain and its queued pairs): one
//! command buffer runs `P_PASSES` passes of `chk_punify` (the first over every pair, the others over what the previous
//! pass carried, with their threadgroups computed on the GPU by `chk_punify_args`), then `chk_punify_cycles`. Every
//! thread is bounded by `P_FUEL` loop steps (`P_FREE` its own, the rest from the buffer's pool) and a buffer holds at
//! most `MAX_PAIRS` pairs, so its worst case, every thread out of fuel in every dispatch, is `worst_case_ms`.
//!
//! A pair marks its body when the order matters (`punify`); the same command buffer then undoes the marked bodies'
//! binds (every bind is logged with its body and starts from `UNSET`; chains are compressed only over links older than
//! the round, so nothing stays that skips an undone bind) and drains their pairs again sequentially, exactly as the
//! CPU, with `chk_drain_lanes` (one lane per marked body). Only a body too long for a lane, a lane out of fuel or a full
//! buffer leaves its drain to the CPU.
//!
//! `ECHK_PUNIFY_GPU=k` (with `ECHK_PAR_DRAIN=1`): the k-th drain of every chunk (`all`: every drain, in batches of
//! 256 per worker) also runs on the GPU, all of a worker's in one batch at its end, and every drain is compared with
//! the sequential drain variable by variable (`Infer::drain`, resolved types). `ECHK_PUNIFY_REPS=n` runs each batch
//! n times (warm) and reports the median time; `ECHK_PUNIFY_STATS=1` prints each batch's sizes and lanes.

use super::resident_metal::{LANE_STEP_NS, THROUGHPUT_DERATE};
use concorde_gpu::{GpuBuffer, LibrarySpec, MetalContext, safety};
use concorde_ty::consts::{UNSET, ck};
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
    d("P_NO_BODY", NO_BODY);
    d("P_LANE_MAX", LANE_MAX);
    d("P_LANE_GROW", REDO_GROW);
    d("P_LANE_OCC", super::resident_metal::LANE_OCC);
    d("P_LANE_DEFER", super::resident_metal::LANE_DEFER);
    h
}

pub fn specs() -> Vec<LibrarySpec<'static>> {
    let h: &'static str = Box::leak(header().into_boxed_str());
    let sources: &'static [(&'static str, &'static str)] =
        Box::leak(vec![("header", h), ("punify", RES)].into_boxed_slice());
    vec![LibrarySpec {
        label: "concorde-check/punify",
        sources,
        kernels: &[
            "chk_punify",
            "chk_punify_args",
            "chk_punify_cycles",
            "chk_punify_restore",
            "chk_punify_lanes",
            "chk_punify_lane_args",
        ],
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
    body_off: u32,
    n_bodies: u32,
}

/// A pair's body tag when it holds no variable (it binds nothing, so nothing to redo).
pub const NO_BODY: u32 = 0x7FFF_FFFF;
/// A marked body redone on the GPU: at most this many pairs (more: its drain goes to the CPU), and the stack room its
/// lane gets beyond them.
pub const LANE_MAX: u32 = 1024;
pub const REDO_GROW: u32 = 32;

/// One drain: the variable table before it, its pairs `(a, b, body)` (`body`: the chunk-local body of the first
/// variable in the pair, `UNSET` for none), the body of every variable, and the chunk's bodies.
#[derive(Clone, Default)]
pub struct PIn {
    pub ivar: Vec<u32>,
    pub pairs: Vec<(u32, u32, u32)>,
    pub owner: Vec<u32>,
    pub n_bodies: u32,
}

/// One drain on the GPU: the table after it, the bodies it drained again sequentially, and whether the CPU must drain
/// it (a body too long for a lane, a lane out of fuel, a full buffer).
#[derive(Clone, Default)]
pub struct PRes {
    pub ivar: Vec<u32>,
    pub redone: u32,
    pub cpu: bool,
}

pub struct PunifyGpu {
    ctx: MetalContext,
    eb: GpuBuffer<[u32; 4]>,
    pb: GpuBuffer<u32>,
    n_types: u32,
    pool_len: u32,
    ivar: GpuBuffer<u32>,
    /// Per variable: the round that bound it last (kept across batches, as a resident check would keep it).
    stamp: GpuBuffer<u32>,
    round: u32,
    undo: GpuBuffer<[u32; 2]>,
    drains: GpuBuffer<PDrain>,
    a: GpuBuffer<PPair>,
    b: GpuBuffer<PPair>,
    n_in: GpuBuffer<u32>,
    ctl: GpuBuffer<u32>,
    deferred: GpuBuffer<[u32; 4]>,
    bound: GpuBuffer<[u32; 4]>,
    marks: GpuBuffer<u32>,
    args: GpuBuffer<u32>,
    pool: GpuBuffer<u32>,
    bpairs: GpuBuffer<[u32; 2]>,
    bodies: GpuBuffer<[u32; 4]>,
    lctl: GpuBuffer<u32>,
    lstack: GpuBuffer<u32>,
    lanes: GpuBuffer<[u32; 8]>,
    nl: GpuBuffer<u32>,
    cpu: GpuBuffer<u32>,
    chunks: GpuBuffer<super::metal::ChunkD>,
    locc: GpuBuffer<u32>,
    ldefer: GpuBuffer<u32>,
    lout: GpuBuffer<u32>,
    lpool: GpuBuffer<u32>,
    dummy4: GpuBuffer<[u32; 4]>,
    dummy: GpuBuffer<u32>,
}

fn grow<T: Copy>(ctx: &MetalContext, b: &mut GpuBuffer<T>, need: usize) -> Result<(), String> {
    if b.len() < need {
        *b = ctx.alloc_buffer::<T>(need.next_power_of_two().max(1024))?;
    }
    Ok(())
}

/// The lanes' limits (`resident_metal::Limits::FAST`).
const REDO: super::resident_metal::Limits = super::resident_metal::Limits::FAST;

impl PunifyGpu {
    pub fn new() -> Result<PunifyGpu, String> {
        let w = worst_case_ms() + REDO.worst_case_ms();
        assert!(w < safety::TARGET_MS, "chk_punify with the redo: worst case {w:.1} ms");
        let mut ctx = MetalContext::empty()?;
        ctx.add_libraries(&specs())?;
        ctx.add_libraries(&super::resident_metal::specs())?;
        Ok(PunifyGpu {
            eb: ctx.alloc_buffer(1)?,
            pb: ctx.alloc_buffer(1)?,
            n_types: 0,
            pool_len: 0,
            ivar: ctx.alloc_buffer(1 << 16)?,
            stamp: ctx.alloc_zeroed(1 << 16)?,
            round: 0,
            undo: ctx.alloc_buffer(2 * MAX_PAIRS)?,
            drains: ctx.alloc_buffer(1024)?,
            a: ctx.alloc_buffer(MAX_PAIRS)?,
            b: ctx.alloc_buffer(MAX_PAIRS)?,
            n_in: ctx.alloc_buffer(4)?,
            ctl: ctx.alloc_buffer(8)?,
            deferred: ctx.alloc_buffer(MAX_PAIRS)?,
            bound: ctx.alloc_buffer(MAX_PAIRS)?,
            marks: ctx.alloc_buffer(1024)?,
            args: ctx.alloc_buffer(8)?,
            pool: ctx.alloc_buffer(1)?,
            bpairs: ctx.alloc_buffer(MAX_PAIRS)?,
            bodies: ctx.alloc_buffer(1024)?,
            lctl: ctx.alloc_buffer(4)?,
            lstack: ctx.alloc_buffer(2 * MAX_PAIRS)?,
            lanes: ctx.alloc_buffer(1024)?,
            nl: ctx.alloc_buffer(4)?,
            cpu: ctx.alloc_buffer(1024)?,
            chunks: ctx.alloc_buffer(1024)?,
            locc: ctx.alloc_buffer(1024)?,
            ldefer: ctx.alloc_buffer(1024)?,
            lout: ctx.alloc_buffer(1024)?,
            lpool: ctx.alloc_buffer(1)?,
            dummy4: ctx.alloc_buffer(1)?,
            dummy: ctx.alloc_buffer(1)?,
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
                res.push(PRes { ivar: drains[i].ivar.clone(), redone: 0, cpu: true });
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

    /// One command buffer: the passes, the cycle check, the marked bodies' binds undone (the undo log), their pairs as
    /// lanes of the sequential drain (`chk_drain_lanes`).
    fn batch(&mut self, drains: &[PIn]) -> Result<(Vec<PRes>, f64), String> {
        let n_vars: usize = drains.iter().map(|d| d.ivar.len()).sum();
        let n_pairs: usize = drains.iter().map(|d| d.pairs.len()).sum();
        let n_slots: usize = drains.iter().map(|d| d.n_bodies as usize).sum();
        let ctx = &self.ctx;
        grow(ctx, &mut self.ivar, n_vars.max(1))?;
        if self.stamp.len() < n_vars {
            self.stamp = ctx.alloc_zeroed(n_vars.next_power_of_two())?;
        }
        grow(ctx, &mut self.drains, drains.len().max(1))?;
        grow(ctx, &mut self.chunks, drains.len().max(1))?;
        grow(ctx, &mut self.cpu, drains.len().max(1))?;
        grow(ctx, &mut self.marks, n_slots + 1)?;
        grow(ctx, &mut self.bodies, n_slots.max(1))?;
        grow(ctx, &mut self.lanes, n_slots.max(1))?;
        grow(ctx, &mut self.locc, n_slots.max(1) * super::resident_metal::LANE_OCC as usize)?;
        grow(ctx, &mut self.ldefer, 2 * n_slots.max(1) * super::resident_metal::LANE_DEFER as usize)?;
        grow(ctx, &mut self.lout, n_slots.max(1) * super::resident_metal::LANE_OUT)?;
        let stack_cap = 2 * MAX_PAIRS;
        {
            let (iv, dr, ch, pa) = (
                self.ivar.as_mut_slice(),
                self.drains.as_mut_slice(),
                self.chunks.as_mut_slice(),
                self.a.as_mut_slice(),
            );
            let (bp, bo) = (self.bpairs.as_mut_slice(), self.bodies.as_mut_slice());
            let (mut off, mut k, mut slot0, mut bk) = (0usize, 0usize, 0u32, 0usize);
            for (c, d) in drains.iter().enumerate() {
                iv[off..off + d.ivar.len()].copy_from_slice(&d.ivar);
                dr[c] =
                    PDrain { var_off: off as u32, n_vars: d.ivar.len() as u32, body_off: slot0, n_bodies: d.n_bodies };
                ch[c] = super::metal::ChunkD { var_off: off as u32, n_vars: d.ivar.len() as u32, ..Default::default() };
                // The pairs in their order, and grouped by body (in their order) for the lanes.
                let mut per: Vec<Vec<(u32, u32)>> = vec![vec![]; d.n_bodies as usize];
                for &(a, b, body) in &d.pairs {
                    let tag = if body == UNSET { NO_BODY } else { slot0 + body };
                    pa[k] = PPair { a, b, tag, drain: c as u32 };
                    k += 1;
                    if body != UNSET {
                        per[body as usize].push((a, b));
                    }
                }
                for (b, ps) in per.iter().enumerate() {
                    bo[slot0 as usize + b] = [bk as u32, ps.len() as u32, c as u32, 0];
                    for &(x, y) in ps {
                        bp[bk] = [x, y];
                        bk += 1;
                    }
                }
                off += d.ivar.len();
                slot0 += d.n_bodies;
            }
        }
        self.marks.as_mut_slice()[..n_slots + 1].fill(0);
        self.cpu.as_mut_slice()[..drains.len()].fill(0);
        self.ctl.as_mut_slice().fill(0);
        self.lctl.as_mut_slice().fill(0);
        self.n_in.as_mut_slice()[0] = n_pairs as u32;
        self.pool.as_mut_slice()[0] = POOL;
        self.lpool.as_mut_slice()[0] = 1 << 20;
        let caps: [u32; 4] = [self.n_types, self.pool_len, MAX_PAIRS as u32, MAX_PAIRS as u32];
        self.round += 1;
        let caps2: [u32; 4] = [self.round, 2 * MAX_PAIRS as u32, 0, 0];
        let caps3: [u32; 4] = [0, n_slots as u32, (stack_cap / 2) as u32, n_slots as u32];
        let glob = super::metal::Glob { n_base: self.n_types, pool_blen: self.pool_len, ..Default::default() };
        let lim = [REDO.fuel, REDO.free];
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
            b.set_buffer(14, &self.stamp);
            b.set_bytes(15, &caps2);
            b.set_buffer(16, &self.undo);
            b.set_buffer(17, &self.bpairs);
            b.set_buffer(18, &self.bodies);
            b.set_buffer(19, &self.lctl);
            b.set_buffer(20, &self.lstack);
            b.set_buffer(21, &self.lanes);
            b.set_buffer(22, &self.nl);
            b.set_buffer(23, &self.cpu);
            b.set_bytes(24, &caps3);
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
        b.bind_pipeline(self.ctx.pipeline("chk_punify_restore"));
        bind(&b, &self.a, &self.b);
        b.dispatch_threads(2 * MAX_PAIRS, 64);
        b.bind_pipeline(self.ctx.pipeline("chk_punify_lanes"));
        bind(&b, &self.a, &self.b);
        b.dispatch_threads(n_slots, 64);
        b.bind_pipeline(self.ctx.pipeline("chk_punify_lane_args"));
        bind(&b, &self.a, &self.b);
        b.dispatch_threads(1, 1);
        // The marked bodies' lanes: the sequential drain, exactly as the CPU.
        b.bind_pipeline(self.ctx.pipeline("chk_drain_lanes"));
        b.set_buffer(0, &self.eb);
        b.set_buffer(1, &self.dummy4);
        b.set_buffer(2, &self.pb);
        b.set_buffer(3, &self.dummy);
        b.set_buffer(4, &self.ivar);
        b.set_buffer(5, &self.lstack);
        b.set_buffer(6, &self.locc);
        b.set_buffer(7, &self.ldefer);
        b.set_buffer(8, &self.chunks);
        b.set_bytes(9, &glob);
        b.set_buffer(10, &self.lanes);
        b.set_buffer(11, &self.lout);
        b.set_buffer(12, &self.nl);
        b.set_bytes(13, &lim);
        b.set_buffer(30, &self.lpool);
        b.dispatch_threadgroups_indirect(&self.args, 3, 64);
        let ms = b.commit_and_wait()?;
        // Which drains need the CPU: pairs left after the last pass or a full list (all), a body too long or no room
        // for its lane, a lane that stopped (fuel, a full buffer).
        let ctl = self.ctl.as_slice();
        let mut cpu: Vec<bool> = self.cpu.as_slice()[..drains.len()].iter().map(|&c| c != 0).collect();
        let left_buf = if P_PASSES.is_multiple_of(2) { &self.a } else { &self.b };
        for p in &left_buf.as_slice()[..(ctl[1] as usize).min(MAX_PAIRS)] {
            cpu[p.drain as usize] = true;
        }
        if ctl[0] != 0 || self.lctl.as_slice()[2] != 0 {
            cpu.iter_mut().for_each(|c| *c = true);
        }
        let n_lanes = (self.nl.as_slice()[0] as usize).min(n_slots);
        let (lanes, lout) = (self.lanes.as_slice(), self.lout.as_slice());
        if std::env::var_os("ECHK_PUNIFY_STATS").is_some() {
            let lo = super::resident_metal::LANE_OUT;
            let mx_n = (0..n_lanes).map(|l| lanes[l][2]).max().unwrap_or(0);
            let mx_f = (0..n_lanes).map(|l| lout[l * lo + 3]).max().unwrap_or(0);
            eprintln!(
                "punify batch: {n_vars} variables, {n_pairs} pairs, {n_slots} bodies, {n_lanes} lanes (longest {mx_n} pairs, most fuel {mx_f}), {ms:.3} ms"
            );
        }
        let mut redone = vec![0u32; drains.len()];
        for l in 0..n_lanes {
            let d = lanes[l][0] as usize;
            redone[d] += 1;
            if lout[l * super::resident_metal::LANE_OUT] != 0 {
                cpu[d] = true;
            }
        }
        let iv = self.ivar.as_slice();
        let mut out = Vec::with_capacity(drains.len());
        let mut off = 0usize;
        for (c, d) in drains.iter().enumerate() {
            out.push(PRes { ivar: iv[off..off + d.ivar.len()].to_vec(), redone: redone[c], cpu: cpu[c] });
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
                // `ECHK_PUNIFY_REPS=n`: each batch n times (warm buffers, as a resident check would have them); the
                // results are the last run's, the times the median run's.
                let reps: usize = std::env::var("ECHK_PUNIFY_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
                for (ents, pool, drains, reply) in rx {
                    let g = gpu.get_or_insert_with(PunifyGpu::new);
                    let r = match g {
                        Ok(g) => g.set_types(&ents, &pool).and_then(|_| {
                            let mut runs = vec![];
                            for _ in 0..reps.max(1) {
                                runs.push(g.run(&drains)?);
                            }
                            let mut times: Vec<(f64, f64)> = runs.iter().map(|r| (r.1, r.2)).collect();
                            times.sort_by(|a, b| a.0.total_cmp(&b.0));
                            let (ms, max_ms) = times[times.len() / 2];
                            if reps > 1 {
                                eprintln!(
                                    "punify reps: {} runs, ms min {:.3} median {:.3} max {:.3}",
                                    times.len(),
                                    times[0].0,
                                    ms,
                                    times[times.len() - 1].0
                                );
                            }
                            let last = runs.pop().unwrap();
                            Ok((last.0, ms, max_ms, last.3))
                        }),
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
    /// Bodies drained again sequentially on the GPU, and drains the GPU left to the CPU.
    pub redone: u64,
    pub cpu: u64,
    pub compared: u64,
    pub differ: u64,
    pub ms: f64,
    pub max_ms: f64,
    pub buffers: u64,
    pub errors: u64,
}

static TOTAL: Mutex<Option<Totals>> = Mutex::new(None);

/// A drain about to run (`Infer::drain_parallel`): captured if `ECHK_PUNIFY_GPU` asks for drain `index` of its chunk.
pub fn note_drain(index: u32, ivar: &[u32], pairs: &[(u32, u32, u32)], owner: &[u32], n_bodies: u32) {
    let Some(want) = capture() else { return };
    if want.is_some_and(|k| k != index) {
        return;
    }
    let d = PIn { ivar: ivar.to_vec(), pairs: pairs.to_vec(), owner: owner.to_vec(), n_bodies };
    PENDING.with(|p| p.borrow_mut().0.push(d));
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
                t.redone += r.redone as u64;
                if r.cpu {
                    t.cpu += 1;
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
    g.redone += t.redone;
    g.cpu += t.cpu;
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
        "punify on the GPU: {} drains, {} pairs, {} bodies drained again sequentially on the GPU, {} drains left to the \
         CPU, {} compared with the sequential drain ({} differ); {:.3} ms in {} command buffers (the slowest {:.3} ms; \
         at most {:.1} by construction), {} errors\n",
        t.drains,
        t.pairs,
        t.redone,
        t.cpu,
        t.compared,
        t.differ,
        t.ms,
        t.buffers,
        t.max_ms,
        worst_case_ms() + REDO.worst_case_ms(),
        t.errors
    )
}
