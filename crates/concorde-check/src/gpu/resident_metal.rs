//! The Metal side of the resident round's pieces (`shaders/check_resident.metal`; their CPU twins are in `resident`).
//!
//! `chk_drain_lanes`: one thread per lane (one body's equality pairs of one chunk), bounded by the fuel model of
//! `concorde_gpu::safety`: a lane takes at most `LANE_FUEL` loop steps, its first `LANE_FREE` its own and the rest from
//! the command buffer's pool. A command buffer holds at most `MAX_LANES` lanes, so its worst case, every lane running
//! out, is bounded by `worst_case_ms`: the latency of `LANE_FUEL` steps at `LANE_STEP_NS`, and the throughput side of
//! `safety::worst_ms` slowed down `THROUGHPUT_DERATE` times. Measured (std hello, the GPU 30-40% busy with other
//! processes): a lane alone at its cap 0.29-0.58 us per step; whole-build batches of 8,192 lanes per buffer took up to
//! 10.4 ms with the 16,384-step cap and 3.6-4.2 ms with a 1,024-step cap, so a full buffer of this branchy,
//! register-heavy kernel steps several times slower than the model's load kernel.
//!
//! `verify_drains` runs drains on a GPU thread of its own (a Metal context lives on one thread) for the check that the
//! GPU's lanes equal their twin's (`ECHK_DRAIN_GPU`, `gpu::census`).

use super::metal::{ChunkD, Glob};
use super::resident::{Caps, LaneOut};
use concorde_gpu::{GpuBuffer, LibrarySpec, MetalContext, safety};
use concorde_ty::consts::ck;
use std::sync::mpsc::{Sender, channel};
use std::sync::{Mutex, OnceLock};

const COMMON: &str = include_str!("../../shaders/check_common.metal");
const RESIDENT: &str = include_str!("../../shaders/check_resident.metal");

/// A lane's fuel: its loop steps at most (the std build's drains: 15 of 203,001 lanes need more, up to 1.16M steps,
/// in bodies whose variables form chains of up to 1,519 links; those drain on the CPU).
pub const LANE_FUEL: u32 = 1 << 14;
/// Steps a lane takes before it prepays from the pool (52 of the 203,001 lanes need more).
pub const LANE_FREE: u32 = 1 << 10;
/// Stack room beyond a lane's own pairs, occurs-check work list, deferred pairs (the std build's maxima: 11, 12, 240).
pub const LANE_GROW: u32 = 256;
pub const LANE_OCC: u32 = 64;
pub const LANE_DEFER: u32 = 512;
/// Words per lane in `out`.
pub const LANE_OUT: usize = 8;
/// Lanes per command buffer at most, and the pool of each.
pub const MAX_LANES: usize = 4096;
pub const POOL: u32 = 1 << 20;
/// Latency of one lane step, with margin: 2.6 times the slowest measured (0.58 us).
pub const LANE_STEP_NS: f64 = 1500.0;
/// How much slower than `safety::STEPS_PER_US` a full buffer of this kernel completes steps (see above).
pub const THROUGHPUT_DERATE: f64 = 8.0;

/// The limits of a run of `chk_drain_lanes`: a lane's fuel and free steps, lanes per command buffer, and whether lanes
/// are given to threads longest first (a SIMD group then holds lanes of similar length).
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub fuel: u32,
    pub free: u32,
    pub max_lanes: usize,
    pub sort: bool,
}

impl Limits {
    pub const DEFAULT: Limits = Limits { fuel: LANE_FUEL, free: LANE_FREE, max_lanes: MAX_LANES, sort: false };
    /// A whole round of drains in one dispatch (`ECHK_DRAIN_GPU_FAST=1`): a low cap (the few longer lanes drain on
    /// the CPU), few free steps, many lanes per buffer, sorted.
    pub const FAST: Limits = Limits { fuel: 1 << 10, free: 64, max_lanes: 1 << 16, sort: true };

    pub fn from_env() -> Limits {
        static L: OnceLock<Limits> = OnceLock::new();
        *L.get_or_init(|| {
            if std::env::var_os("ECHK_DRAIN_GPU_FAST").is_some_and(|v| v == "1") {
                Limits::FAST
            } else {
                Limits::DEFAULT
            }
        })
    }

    /// The worst case of one command buffer (every lane out of fuel), in milliseconds.
    pub fn worst_case_ms(&self) -> f64 {
        let (n, free, fuel) = (self.max_lanes as u64, self.free as u64, self.fuel as u64);
        let latency = fuel as f64 * LANE_STEP_NS / 1e6;
        let steps = (n * free + POOL as u64).min(n * fuel);
        let throughput = steps as f64 * THROUGHPUT_DERATE / safety::STEPS_PER_US / 1e3;
        latency.max(throughput)
    }

    /// The caps the twin must use to match a lane of `n` pairs on the GPU.
    pub fn caps(&self, n: usize) -> Caps {
        Caps { fuel: self.fuel, stack: n as u32 + LANE_GROW, occurs: LANE_OCC, defer: LANE_DEFER }
    }
}

/// `Limits::DEFAULT.worst_case_ms()`.
pub fn worst_case_ms() -> f64 {
    Limits::DEFAULT.worst_case_ms()
}

/// The caps the twin must use to match a lane of `n` pairs on the GPU (default limits).
pub fn lane_caps(n: usize) -> Caps {
    Limits::DEFAULT.caps(n)
}

/// Mirrors `struct LaneD` in `check_resident.metal`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct LaneD {
    chunk: u32,
    stack_off: u32,
    n: u32,
    cap: u32,
    occ_off: u32,
    def_off: u32,
    pad0: u32,
    pad1: u32,
}

/// One drain: the chunk's variable table before it, and its lanes (each a body's pairs, the last pushed last).
#[derive(Clone, Default)]
pub struct DrainIn {
    pub ivar: Vec<u32>,
    pub lanes: Vec<Vec<(u32, u32)>>,
}

/// A lane's result on the GPU.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LaneRes {
    pub out: LaneOut,
    pub defer: Vec<(u32, u32)>,
}

/// A drain's result on the GPU: the variable table after it, and each lane's result.
#[derive(Clone, Debug, Default)]
pub struct DrainRes {
    pub ivar: Vec<u32>,
    pub lanes: Vec<LaneRes>,
}

pub fn header() -> String {
    let mut h = super::msl::header();
    h.push_str(safety::FUEL_MSL);
    let mut d = |name: &str, v: u32| h.push_str(&format!("#define {name} {v}u\n"));
    d("CK_INFER", ck::INFER);
    d("LANE_OCC", LANE_OCC);
    d("LANE_DEFER", LANE_DEFER);
    d("LANE_OUT", LANE_OUT as u32);
    d("R_OCCURS_POPS", super::resident::OCCURS_POPS);
    d("CONST_CHAIN", super::resident::CONST_CHAIN);
    h
}

pub fn specs() -> Vec<LibrarySpec<'static>> {
    let h: &'static str = Box::leak(header().into_boxed_str());
    let sources: &'static [(&'static str, &'static str)] =
        Box::leak(vec![("header", h), ("common", COMMON), ("resident", RESIDENT)].into_boxed_slice());
    vec![LibrarySpec { label: "concorde-check/resident", sources, kernels: &["chk_drain_lanes"] }]
}

pub struct DrainGpu {
    pub limits: Limits,
    ctx: MetalContext,
    eb: GpuBuffer<[u32; 4]>,
    pb: GpuBuffer<u32>,
    ed: GpuBuffer<[u32; 4]>,
    pd: GpuBuffer<u32>,
    glob: Glob,
    ivar: GpuBuffer<u32>,
    stack: GpuBuffer<u32>,
    occ: GpuBuffer<u32>,
    defer: GpuBuffer<u32>,
    chunks: GpuBuffer<ChunkD>,
    lanes: GpuBuffer<LaneD>,
    out: GpuBuffer<u32>,
    pool: GpuBuffer<u32>,
}

fn grow<T: Copy>(ctx: &MetalContext, b: &mut GpuBuffer<T>, need: usize) -> Result<(), String> {
    if b.len() < need {
        *b = ctx.alloc_buffer::<T>(need.next_power_of_two().max(1024))?;
    }
    Ok(())
}

impl DrainGpu {
    pub fn new() -> Result<DrainGpu, String> {
        DrainGpu::with_limits(Limits::DEFAULT)
    }

    pub fn with_limits(limits: Limits) -> Result<DrainGpu, String> {
        let w = limits.worst_case_ms();
        assert!(w < safety::TARGET_MS, "chk_drain_lanes: worst case {w:.1} ms");
        let mut ctx = MetalContext::empty()?;
        ctx.add_libraries(&specs())?;
        Ok(DrainGpu {
            limits,
            eb: ctx.alloc_buffer(1)?,
            pb: ctx.alloc_buffer(1)?,
            ed: ctx.alloc_buffer(1)?,
            pd: ctx.alloc_buffer(1)?,
            glob: Glob::default(),
            ivar: ctx.alloc_buffer(1 << 14)?,
            stack: ctx.alloc_buffer(1 << 16)?,
            occ: ctx.alloc_buffer(1 << 16)?,
            defer: ctx.alloc_buffer(1 << 16)?,
            chunks: ctx.alloc_buffer(1024)?,
            lanes: ctx.alloc_buffer(1024)?,
            out: ctx.alloc_buffer(1 << 13)?,
            pool: ctx.alloc_buffer(1)?,
            ctx,
        })
    }

    /// The type table every later drain reads: an interner's entries and list pool (as the base, no delta).
    pub fn set_types(&mut self, ents: &[[u32; 4]], pool: &[u32]) -> Result<(), String> {
        self.eb = self.ctx.upload_slice(ents)?;
        self.pb = self.ctx.upload_slice(pool)?;
        self.glob = Glob { n_base: ents.len() as u32, pool_blen: pool.len() as u32, ..Default::default() };
        Ok(())
    }

    /// Runs `drains` on the GPU, at most `MAX_LANES` lanes per command buffer. Returns each drain's result and the GPU
    /// time in milliseconds: in all, and of the slowest command buffer.
    pub fn run(&mut self, drains: &[DrainIn]) -> Result<(Vec<DrainRes>, f64, f64), String> {
        let mut res = Vec::with_capacity(drains.len());
        let (mut ms, mut max_ms) = (0.0, 0.0f64);
        let mut i = 0;
        while i < drains.len() {
            let mut j = i;
            let mut nl = 0;
            let max = self.limits.max_lanes;
            while j < drains.len() && (j == i || nl + drains[j].lanes.len() <= max) {
                nl += drains[j].lanes.len();
                j += 1;
            }
            if nl > max {
                return Err(format!("chk_drain_lanes: a drain of {nl} lanes (at most {max})"));
            }
            let (r, t) = self.batch(&drains[i..j])?;
            res.extend(r);
            ms += t;
            max_ms = max_ms.max(t);
            i = j;
        }
        Ok((res, ms, max_ms))
    }

    fn batch(&mut self, drains: &[DrainIn]) -> Result<(Vec<DrainRes>, f64), String> {
        let n_vars: usize = drains.iter().map(|d| d.ivar.len()).sum();
        let n_lanes: usize = drains.iter().map(|d| d.lanes.len()).sum();
        let n_pairs: usize = drains.iter().flat_map(|d| &d.lanes).map(|l| l.len() + LANE_GROW as usize).sum();
        let ctx = &self.ctx;
        grow(ctx, &mut self.ivar, n_vars.max(1))?;
        grow(ctx, &mut self.stack, 2 * n_pairs.max(1))?;
        grow(ctx, &mut self.occ, n_lanes.max(1) * LANE_OCC as usize)?;
        grow(ctx, &mut self.defer, 2 * n_lanes.max(1) * LANE_DEFER as usize)?;
        grow(ctx, &mut self.chunks, drains.len().max(1))?;
        grow(ctx, &mut self.lanes, n_lanes.max(1))?;
        grow(ctx, &mut self.out, n_lanes.max(1) * LANE_OUT)?;
        // Threads in order of `order` (drain, lane): longest lanes first when sorting.
        let mut order: Vec<(usize, usize)> =
            drains.iter().enumerate().flat_map(|(c, d)| (0..d.lanes.len()).map(move |l| (c, l))).collect();
        if self.limits.sort {
            order.sort_by_key(|&(c, l)| std::cmp::Reverse(drains[c].lanes[l].len()));
        }
        let mut first: Vec<usize> = Vec::with_capacity(drains.len());
        let mut acc = 0;
        for d in drains {
            first.push(acc);
            acc += d.lanes.len();
        }
        let mut thread_of = vec![0usize; n_lanes];
        let mut var_off = 0usize;
        {
            let (iv, ch) = (self.ivar.as_mut_slice(), self.chunks.as_mut_slice());
            for (c, d) in drains.iter().enumerate() {
                iv[var_off..var_off + d.ivar.len()].copy_from_slice(&d.ivar);
                ch[c] = ChunkD { var_off: var_off as u32, n_vars: d.ivar.len() as u32, ..Default::default() };
                var_off += d.ivar.len();
            }
            let (st, ln) = (self.stack.as_mut_slice(), self.lanes.as_mut_slice());
            let mut stack_off = 0usize;
            for (lane, &(c, li)) in order.iter().enumerate() {
                let l = &drains[c].lanes[li];
                thread_of[first[c] + li] = lane;
                for (k, &(a, b)) in l.iter().enumerate() {
                    st[2 * (stack_off + k)] = a;
                    st[2 * (stack_off + k) + 1] = b;
                }
                ln[lane] = LaneD {
                    chunk: c as u32,
                    stack_off: stack_off as u32,
                    n: l.len() as u32,
                    cap: l.len() as u32 + LANE_GROW,
                    occ_off: (lane * LANE_OCC as usize) as u32,
                    def_off: (lane * LANE_DEFER as usize) as u32,
                    ..Default::default()
                };
                stack_off += l.len() + LANE_GROW as usize;
            }
        }
        self.pool.as_mut_slice()[0] = POOL;
        let nl = n_lanes as u32;
        let b = self.ctx.begin_batch()?;
        b.bind_pipeline(self.ctx.pipeline("chk_drain_lanes"));
        b.set_buffer(0, &self.eb);
        b.set_buffer(1, &self.ed);
        b.set_buffer(2, &self.pb);
        b.set_buffer(3, &self.pd);
        b.set_buffer(4, &self.ivar);
        b.set_buffer(5, &self.stack);
        b.set_buffer(6, &self.occ);
        b.set_buffer(7, &self.defer);
        b.set_buffer(8, &self.chunks);
        b.set_bytes(9, &self.glob);
        b.set_buffer(10, &self.lanes);
        b.set_buffer(11, &self.out);
        b.set_bytes(12, &nl);
        b.set_bytes(13, &[self.limits.fuel, self.limits.free]);
        b.set_buffer(30, &self.pool);
        b.dispatch_threads(n_lanes, 64);
        let ms = b.commit_and_wait()?;
        let (iv, out, def) = (self.ivar.as_slice(), self.out.as_slice(), self.defer.as_slice());
        let mut res = Vec::with_capacity(drains.len());
        let mut var_off = 0usize;
        for (c, d) in drains.iter().enumerate() {
            let mut r = DrainRes { ivar: iv[var_off..var_off + d.ivar.len()].to_vec(), lanes: vec![] };
            for li in 0..d.lanes.len() {
                let lane = thread_of[first[c] + li];
                let o = &out[lane * LANE_OUT..(lane + 1) * LANE_OUT];
                let lo = LaneOut {
                    status: o[0],
                    steps: o[1],
                    mismatches: o[2],
                    fuel: o[3],
                    max_stack: o[4],
                    max_occurs: o[5],
                    max_chain: o[6],
                };
                let base = 2 * lane * LANE_DEFER as usize;
                let nd = (o[7] as usize).min(LANE_DEFER as usize);
                let defer = (0..nd).map(|k| (def[base + 2 * k], def[base + 2 * k + 1])).collect();
                r.lanes.push(LaneRes { out: lo, defer });
            }
            var_off += d.ivar.len();
            res.push(r);
        }
        Ok((res, ms))
    }
}

type Reply = Result<(Vec<DrainRes>, f64, f64), String>;
type Job = (Vec<[u32; 4]>, Vec<u32>, Vec<DrainIn>, Sender<Reply>);

/// Runs `drains` against the type table `ents` / `pool` on the verification GPU thread (started on first use).
pub fn verify_drains(ents: Vec<[u32; 4]>, pool: Vec<u32>, drains: Vec<DrainIn>) -> Reply {
    static SVC: OnceLock<Mutex<Sender<Job>>> = OnceLock::new();
    let tx = SVC.get_or_init(|| {
        let (tx, rx) = channel::<Job>();
        std::thread::Builder::new()
            .name("check-resident-gpu".into())
            .spawn(move || {
                let mut gpu: Option<Result<DrainGpu, String>> = None;
                for (ents, pool, drains, reply) in rx {
                    let g = gpu.get_or_insert_with(|| DrainGpu::with_limits(Limits::from_env()));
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
