//! K1 on the GPU (`shaders/gpu2_intern.metal`; the twin is `intern::Twin`): one command buffer for the whole build's
//! stream. The level offsets live on the GPU and every level's three dispatches are indirect (`g2i_plan` writes their
//! sizes), so nothing about the levels crosses to the CPU; the CPU reads back once, at the end.
//!
//! Fuel (`concorde_gpu::safety`): every loop step of every thread is charged to one `GpuFuel` (cap `CAP`, no free
//! steps) from the buffer's pool, sized from the input (`pool_for`). The buffer's worst case, every thread at its cap
//! and the pool spent, is checked before the commit in the conservative (branchy) class, and must stay under 45 ms;
//! an input that needs more, or runs out of fuel, a probe sequence or a request's words, is interned by the twin
//! instead (same ids). The std hello's stream: see docs/GPU-FIRST.md, "Measured".

use super::intern::{Base, Out, Requests};
use concorde_gpu::{GpuBuffer, LibrarySpec, MetalContext, safety};
use std::time::Instant;

const SRC: &str = include_str!("../../shaders/gpu2_intern.metal");

/// Steps per thread at most (std: at most 11 probe and compare steps per request, plus up to 10 words hashed).
pub const CAP: u32 = 128;
/// Words per request, probes per insert, levels: past these the twin interns.
pub const MAX_WORDS: u32 = 64;
pub const MAX_PROBE: u32 = 64;
pub const MAX_LEVELS: usize = 64;
/// What a command buffer may take by construction (the target is 50).
pub const LIMIT_MS: f64 = 45.0;

pub fn specs() -> Vec<LibrarySpec<'static>> {
    let h: &'static str =
        Box::leak(format!("#include <metal_stdlib>\nusing namespace metal;\n{}", safety::FUEL_MSL).into_boxed_str());
    let sources: &'static [(&'static str, &'static str)] =
        Box::leak(vec![("fuel", h), ("gpu2_intern", SRC)].into_boxed_slice());
    vec![LibrarySpec {
        label: "concorde-check/gpu2_intern",
        sources,
        kernels: &[
            "g2i_fill",
            "g2i_plan",
            "g2i_base",
            "g2i_resolve",
            "g2i_insert",
            "g2i_canon",
            "g2i_mark",
            "g2i_ids",
            "g2i_emit",
        ],
    }]
}

/// Mirrors `struct IParams`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IParams {
    mask: u32,
    nt: u32,
    nl: u32,
    level: u32,
    n_req: u32,
    cap: u32,
    max_words: u32,
    max_probe: u32,
    nt_new0: u32,
    np_new0: u32,
    n_levels: u32,
    pad: u32,
}

#[derive(Clone, Debug, Default)]
pub struct Report {
    /// GPU time of the command buffer (its `GPUStartTime` to `GPUEndTime`).
    pub gpu_ms: f64,
    /// Host time to fill the shared buffers and encode.
    pub prep_ms: f64,
    pub dispatches: u32,
    pub worst_ms: f64,
    pub pool: u64,
    pub pool_left: u32,
    pub status: u32,
    pub table_bits: u32,
}

/// The pool of a stream: twice an over-estimate of its steps (every word hashed and compared twice, two probes).
pub fn pool_for(req: &Requests, base: &Base) -> u64 {
    let base_words = 3 * (base.ents.len() as u64) + base.lists.iter().map(|&l| base.list(l).len() as u64).sum::<u64>();
    let est = 2 * base_words
        + 2 * (base.ents.len() + base.lists.len()) as u64
        + 4 * req.words.len() as u64
        + 2 * req.n() as u64;
    2 * est
}

/// The command buffer's worst case in the conservative class: the cap of every dispatch in a row at the latency
/// side, the pool at the throughput side, the two scans in the load class.
pub fn worst_ms(levels: usize, pool: u64, n: usize) -> f64 {
    let mut caps = vec![64u64, CAP as u64];
    caps.extend(std::iter::repeat_n(CAP as u64, 2 * levels));
    caps.push(CAP as u64);
    let scans = 2.0 * 3.5 * n as f64 / safety::STEPS_PER_US / 1e3;
    safety::branchy_buffer_ms(&caps, 0, pool) + scans
}

pub struct InternGpu {
    ctx: MetalContext,
}

fn up<T: Copy>(ctx: &MetalContext, v: &[T]) -> Result<GpuBuffer<T>, String> {
    if v.is_empty() { ctx.alloc_buffer::<T>(1) } else { ctx.upload_slice(v) }
}

impl InternGpu {
    pub fn new() -> Result<InternGpu, String> {
        let mut ctx = MetalContext::empty()?;
        ctx.add_libraries(&specs())?;
        concorde_gpu::scan::register(&mut ctx)?;
        Ok(InternGpu { ctx })
    }

    /// Interns `req` against `base`. `Err` when the input does not fit the limits (the caller uses the twin).
    pub fn run(&mut self, req: &Requests, base: &Base) -> Result<(Out, Report), String> {
        let t0 = Instant::now();
        let ctx = &self.ctx;
        let n = req.n();
        let (order, lvl) = req.level_order();
        let levels = lvl.len() - 1;
        if levels > MAX_LEVELS {
            return Err(format!("{levels} levels (at most {MAX_LEVELS})"));
        }
        let pool = pool_for(req, base);
        let worst = worst_ms(levels, pool, n);
        if worst > LIMIT_MS || pool >= safety::POOL_MAX {
            return Err(format!("worst case {worst:.1} ms by construction (limit {LIMIT_MS})"));
        }
        let (nt, nl) = (base.ents.len(), base.lists.len());
        let bits = (2 * (nt + nl + n)).next_power_of_two().trailing_zeros().max(10);
        let slots = 1usize << bits;
        let ents: Vec<u32> = base.ents.iter().flatten().copied().collect();
        let (kind, off, len, words, wref) =
            (up(ctx, &req.kind)?, up(ctx, &req.off)?, up(ctx, &req.len)?, up(ctx, &req.words)?, up(ctx, &req.wref)?);
        let (order_b, lvl_b) = (up(ctx, &order)?, up(ctx, &lvl)?);
        let (ents_b, pool_b, lists_b) = (up(ctx, &ents)?, up(ctx, base.pool)?, up(ctx, &base.lists)?);
        let table = ctx.alloc_buffer::<u32>(slots)?;
        let rep = ctx.alloc_buffer::<u32>(slots)?;
        let nn = n.max(1);
        let (slot_of, canon) = (ctx.alloc_buffer::<u32>(nn)?, ctx.alloc_buffer::<u32>(nn)?);
        let rw = ctx.alloc_buffer::<u32>(req.words.len().max(1))?;
        let rnew = ctx.alloc_buffer::<u8>(req.words.len().max(1))?;
        let mut status = ctx.alloc_zeroed::<u32>(4)?;
        let mut fpool = ctx.alloc_buffer::<u32>(1)?;
        fpool.as_mut_slice()[0] = pool as u32;
        status.as_mut_slice().fill(0);
        let args = ctx.alloc_zeroed::<u32>(3 * MAX_LEVELS)?;
        let (tyrep, tyrank) = (ctx.alloc_buffer::<u32>(nn)?, ctx.alloc_buffer::<u32>(nn)?);
        let (lwords, lpos) = (ctx.alloc_buffer::<u32>(nn)?, ctx.alloc_buffer::<u32>(nn)?);
        let ids = ctx.alloc_buffer::<u32>(nn)?;
        let out_ents = ctx.alloc_buffer::<u32>(3 * nn)?;
        let out_pool = ctx.alloc_buffer::<u32>(req.words.len() + nn)?;
        let mut p = IParams {
            mask: slots as u32 - 1,
            nt: nt as u32,
            nl: nl as u32,
            n_req: n as u32,
            cap: CAP,
            max_words: MAX_WORDS,
            max_probe: MAX_PROBE,
            nt_new0: nt as u32,
            np_new0: base.pool.len() as u32,
            n_levels: levels as u32,
            ..Default::default()
        };
        let b = ctx.begin_batch()?;
        b.bind_pipeline(ctx.pipeline("g2i_fill"));
        b.set_buffer(0, &table);
        b.set_buffer(1, &rep);
        b.set_bytes(2, &(slots as u32));
        b.dispatch_threads(slots, 256);
        b.bind_pipeline(ctx.pipeline("g2i_plan"));
        b.set_buffer(0, &lvl_b);
        b.set_buffer(1, &args);
        b.set_bytes(2, &p);
        b.dispatch_threads(1, 1);
        b.bind_pipeline(ctx.pipeline("g2i_base"));
        b.set_buffer(0, &ents_b);
        b.set_buffer(1, &pool_b);
        b.set_buffer(2, &lists_b);
        b.set_buffer(3, &table);
        b.set_buffer(4, &status);
        b.set_bytes(5, &p);
        b.set_buffer(30, &fpool);
        b.dispatch_threads(nt + nl, 64);
        for l in 0..levels {
            p.level = l as u32;
            b.bind_pipeline(ctx.pipeline("g2i_resolve"));
            for (i, buf) in [&off, &len, &words].into_iter().enumerate() {
                b.set_buffer(i, buf);
            }
            b.set_buffer(3, &wref);
            b.set_buffer(4, &order_b);
            b.set_buffer(5, &lvl_b);
            b.set_buffer(6, &canon);
            b.set_buffer(7, &rw);
            b.set_buffer(8, &rnew);
            b.set_buffer(9, &status);
            b.set_bytes(10, &p);
            b.set_buffer(30, &fpool);
            b.dispatch_threadgroups_indirect(&args, 3 * l, 64);
            b.bind_pipeline(ctx.pipeline("g2i_insert"));
            b.set_buffer(0, &kind);
            b.set_buffer(1, &off);
            b.set_buffer(2, &len);
            b.set_buffer(3, &order_b);
            b.set_buffer(4, &lvl_b);
            b.set_buffer(5, &rw);
            b.set_buffer(6, &rnew);
            b.set_buffer(7, &ents_b);
            b.set_buffer(8, &pool_b);
            b.set_buffer(9, &table);
            b.set_buffer(10, &rep);
            b.set_buffer(11, &slot_of);
            b.set_buffer(12, &status);
            b.set_bytes(13, &p);
            b.set_buffer(30, &fpool);
            b.dispatch_threadgroups_indirect(&args, 3 * l, 64);
            b.bind_pipeline(ctx.pipeline("g2i_canon"));
            b.set_buffer(0, &order_b);
            b.set_buffer(1, &lvl_b);
            b.set_buffer(2, &table);
            b.set_buffer(3, &rep);
            b.set_buffer(4, &slot_of);
            b.set_buffer(5, &canon);
            b.set_bytes(6, &p);
            b.dispatch_threadgroups_indirect(&args, 3 * l, 64);
        }
        b.bind_pipeline(ctx.pipeline("g2i_mark"));
        b.set_buffer(0, &kind);
        b.set_buffer(1, &len);
        b.set_buffer(2, &canon);
        b.set_buffer(3, &tyrep);
        b.set_buffer(4, &lwords);
        b.set_bytes(5, &p);
        b.dispatch_threads(n, 256);
        let s_ty = concorde_gpu::scan::encode_scan_u32(ctx, &b, &tyrep, &tyrank, n)?;
        let s_pool = concorde_gpu::scan::encode_scan_u32(ctx, &b, &lwords, &lpos, n)?;
        b.bind_pipeline(ctx.pipeline("g2i_ids"));
        b.set_buffer(0, &kind);
        b.set_buffer(1, &canon);
        b.set_buffer(2, &tyrank);
        b.set_buffer(3, &lpos);
        b.set_buffer(4, &ids);
        b.set_bytes(5, &p);
        b.dispatch_threads(n, 256);
        b.bind_pipeline(ctx.pipeline("g2i_emit"));
        for (i, buf) in [&off, &len, &words].into_iter().enumerate() {
            b.set_buffer(i + 1, buf);
        }
        b.set_buffer(0, &kind);
        b.set_buffer(4, &wref);
        b.set_buffer(5, &canon);
        b.set_buffer(6, &tyrank);
        b.set_buffer(7, &lpos);
        b.set_buffer(8, &ids);
        b.set_buffer(9, &out_ents);
        b.set_buffer(10, &out_pool);
        b.set_buffer(11, &status);
        b.set_bytes(12, &p);
        b.set_buffer(30, &fpool);
        b.dispatch_threads(n, 256);
        let dispatches = b.dispatch_count();
        let prep_ms = t0.elapsed().as_secs_f64() * 1e3;
        let gpu_ms = b.commit_and_wait()?;
        let st = status.as_slice()[0];
        let rep_ = Report {
            gpu_ms,
            prep_ms,
            dispatches,
            worst_ms: worst,
            pool,
            pool_left: fpool.as_slice()[0],
            status: st,
            table_bits: bits,
        };
        if st != 0 {
            return Err(format!("status {st} ({rep_:?}): the twin interns this stream"));
        }
        let (n_ty, n_pool) = (s_ty.total() as usize, s_pool.total() as usize);
        let e = out_ents.as_slice();
        let out = Out {
            ids: ids.as_slice()[..n].to_vec(),
            new_ents: (0..n_ty).map(|i| [e[3 * i], e[3 * i + 1], e[3 * i + 2]]).collect(),
            new_pool: out_pool.as_slice()[..n_pool].to_vec(),
            status: 0,
        };
        Ok((out, rep_))
    }
}
