//! The Metal side of parallel unification (`shaders/check_punify.metal`; the CPU twin is `punify`).
//!
//! A batch is any number of drains (each its chunk's variable table before the drain and its queued pairs): one
//! command buffer runs `P_PASSES` passes of `chk_punify` (the first over every pair, the others over what the previous
//! pass carried, with their threadgroups computed on the GPU by `chk_punify_args`), then `chk_punify_cycles` and
//! `chk_punify_restore` (undoing marked bodies' binds so the caller can drain those bodies sequentially on the CPU).
//! Every thread is bounded by `P_FUEL` loop steps (`P_FREE` its own, the rest from the buffer's pool) and a buffer
//! holds at most `MAX_PAIRS` pairs, so its worst case is `worst_case_ms`.

use concorde_gpu::{GpuBuffer, LibrarySpec, MetalContext, safety};
use concorde_ty::consts::{CONST_TAG, UNSET, ck, tf, tk};

const RES: &str = include_str!("../../shaders/check_punify.metal");
const WGSL: &str = include_str!("../../wgsl/check_punify.wgsl");
const KERNELS: [&str; 4] = ["chk_punify", "chk_punify_args", "chk_punify_cycles", "chk_punify_restore"];

/// A thread's own stack, its fuel, its free steps, occurs-check stack.
pub const P_STACK: u32 = 32;
pub const P_FUEL: u32 = 256;
pub const P_FREE: u32 = 32;
pub const P_OCC: u32 = 64;
/// Passes of `chk_punify` per command buffer (each after the first runs only on what the previous one carried).
pub const P_PASSES: usize = 4;
/// Pairs per command buffer at most, and the pool.
pub const MAX_PAIRS: usize = 1 << 16;
pub const POOL: u32 = 1 << 19;
/// A pair's body tag when it holds no variable (it binds nothing, so nothing to redo).
pub const NO_BODY: u32 = 0x7FFF_FFFF;

/// Conservative per-step latency (ns) and throughput derate for the branchy unification kernel.
const STEP_NS: f64 = 1500.0;
const THROUGHPUT_DERATE: f64 = 8.0;

/// Worst-case runtime of one command buffer (every thread of every dispatch out of fuel), in milliseconds.
pub fn worst_case_ms() -> f64 {
    let latency = P_FUEL as f64 * STEP_NS / 1e6;
    let n = MAX_PAIRS as u64;
    let steps = (n * P_FREE as u64 + POOL as u64).min(n * P_FUEL as u64);
    let throughput = steps as f64 * THROUGHPUT_DERATE / safety::STEPS_PER_US / 1e3;
    (P_PASSES + 1) as f64 * latency.max(throughput)
}

pub fn header() -> String {
    let mut h = String::from("#include <metal_stdlib>\nusing namespace metal;\n");
    let mut d = |name: &str, v: u32| h.push_str(&format!("#define {name} {v}u\n"));
    d("UNSET", UNSET);
    d("CONST_TAG", CONST_TAG);
    for (i, n) in tk::NAMES.iter().enumerate().skip(1) {
        d(&format!("TK_{}", n.to_uppercase()), i as u32);
    }
    d("TF_HAS_INFER", tf::HAS_INFER);
    d("CK_PARAM", ck::PARAM);
    d("CK_UNEVAL", ck::UNEVAL);
    d("CK_ERROR", ck::ERROR);
    d("CK_INFER", ck::INFER);
    d("P_STACK", P_STACK);
    d("P_FUEL", P_FUEL);
    d("P_FREE", P_FREE);
    d("P_OCC", P_OCC);
    d("P_OCCURS_POPS", super::punify::OCCURS_POPS);
    d("P_CONST_CHAIN", super::punify::CONST_CHAIN);
    d("P_NO_BODY", NO_BODY);
    h.push_str(safety::FUEL_MSL);
    h
}

pub fn specs() -> Vec<LibrarySpec<'static>> {
    let h: &'static str = Box::leak(header().into_boxed_str());
    let sources: &'static [(&'static str, &'static str)] =
        Box::leak(vec![("header", h), ("punify", RES)].into_boxed_slice());
    vec![LibrarySpec {
        label: "concorde-check/punify",
        sources,
        kernels: &["chk_punify", "chk_punify_args", "chk_punify_cycles", "chk_punify_restore"],
    }]
}

/// WGSL constant declarations mirroring the generated Metal header (same Rust constants).
fn wgsl_header() -> String {
    let mut h = String::new();
    let mut d = |name: &str, v: u32| h.push_str(&format!("const {name}: u32 = {v}u;\n"));
    d("UNSET", UNSET);
    d("CONST_TAG", CONST_TAG);
    for (i, n) in tk::NAMES.iter().enumerate().skip(1) {
        d(&format!("TK_{}", n.to_uppercase()), i as u32);
    }
    d("TF_HAS_INFER", tf::HAS_INFER);
    d("CK_PARAM", ck::PARAM);
    d("CK_UNEVAL", ck::UNEVAL);
    d("CK_ERROR", ck::ERROR);
    d("CK_INFER", ck::INFER);
    d("P_STACK", P_STACK);
    d("P_FUEL", P_FUEL);
    d("P_FREE", P_FREE);
    d("P_OCC", P_OCC);
    d("P_OCCURS_POPS", super::punify::OCCURS_POPS);
    d("P_CONST_CHAIN", super::punify::CONST_CHAIN);
    d("P_NO_BODY", NO_BODY);
    h
}

fn wgsl_source() -> String {
    let mut s = wgsl_header();
    s.push_str(WGSL);
    s
}

/// Registers the Metal library and the WebGPU WGSL kernels for parallel unification on `ctx`.
pub fn register(ctx: &mut MetalContext) -> Result<(), String> {
    ctx.add_libraries(&specs())?;
    let source = wgsl_source();
    for kernel in KERNELS {
        ctx.register_wgsl(kernel, &source)?;
    }
    Ok(())
}

fn grow<T: Copy>(ctx: &MetalContext, buf: &mut GpuBuffer<T>, need: usize) -> Result<(), String> {
    if buf.len() < need {
        *buf = ctx.alloc_buffer(need.next_power_of_two())?;
    }
    Ok(())
}

fn grow_preserving<T: Copy>(ctx: &MetalContext, buf: &mut GpuBuffer<T>, keep: usize, need: usize) -> Result<(), String> {
    if buf.len() < need {
        let mut next = ctx.alloc_buffer(need.next_power_of_two())?;
        if keep > 0 {
            next.as_mut_slice()[..keep].copy_from_slice(&buf.as_slice()[..keep]);
        }
        *buf = next;
    }
    Ok(())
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

/// One drain: the variable table before it, its pairs `(a, b, body)` (`body`: chunk-local body index, `UNSET` for
/// none), and the chunk's body count.
#[derive(Clone, Default)]
pub struct PIn {
    pub ivar: Vec<u32>,
    pub pairs: Vec<(u32, u32, u32)>,
    pub n_bodies: u32,
}

/// One drain on the GPU: the table after it (with marked bodies' binds restored), the marked bodies to drain
/// sequentially on the CPU, and whether the whole drain must run on the CPU (overflow or pairs left after `P_PASSES`).
#[derive(Clone, Default)]
pub struct PRes {
    pub ivar: Vec<u32>,
    pub marked: Vec<u32>,
    pub cpu: bool,
}

pub struct PunifyGpu {
    ctx: MetalContext,
    eb: GpuBuffer<[u32; 4]>,
    pb: GpuBuffer<u32>,
    n_types: u32,
    pool_len: u32,
    ivar: GpuBuffer<u32>,
    /// Per variable: the round that bound it last.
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
}

impl PunifyGpu {
    pub fn new() -> Result<PunifyGpu, String> {
        let w = worst_case_ms();
        assert!(w < safety::TARGET_MS, "chk_punify: worst case {w:.1} ms");
        let mut ctx = MetalContext::empty()?;
        register(&mut ctx)?;
        Ok(PunifyGpu {
            eb: ctx.alloc_buffer(1 << 18)?,
            pb: ctx.alloc_buffer(1 << 19)?,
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
            ctx,
        })
    }

    pub fn set_types(&mut self, ents: &[[u32; 4]], pool: &[u32]) -> Result<(), String> {
        self.append_types(0, ents, 0, pool)
    }

    /// Uploads types/lists starting at `(base_ents, base_pool)`, preserving the already-uploaded prefix.
    pub fn append_types(
        &mut self,
        base_ents: usize,
        new_ents: &[[u32; 4]],
        base_pool: usize,
        new_pool: &[u32],
    ) -> Result<(), String> {
        let end_ents = base_ents + new_ents.len();
        let end_pool = base_pool + new_pool.len();
        grow_preserving(&self.ctx, &mut self.eb, base_ents, end_ents.max(1))?;
        grow_preserving(&self.ctx, &mut self.pb, base_pool, end_pool.max(1))?;
        if !new_ents.is_empty() {
            self.eb.as_mut_slice()[base_ents..end_ents].copy_from_slice(new_ents);
        }
        if !new_pool.is_empty() {
            self.pb.as_mut_slice()[base_pool..end_pool].copy_from_slice(new_pool);
        }
        self.n_types = end_ents as u32;
        self.pool_len = end_pool as u32;
        Ok(())
    }

    /// Runs `drains`, at most `MAX_PAIRS` pairs per command buffer. Returns each drain's result, total GPU ms,
    /// slowest command buffer ms, and number of command buffers.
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
                res.push(PRes { ivar: drains[i].ivar.clone(), marked: vec![], cpu: true });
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
        if n_pairs == 0 {
            let out = drains.iter().map(|d| PRes { ivar: d.ivar.clone(), marked: vec![], cpu: false }).collect();
            return Ok((out, 0.0));
        }
        let n_slots: usize = drains.iter().map(|d| d.n_bodies as usize).sum();
        let ctx = &self.ctx;
        grow(ctx, &mut self.ivar, n_vars.max(1))?;
        if self.stamp.len() < n_vars {
            self.stamp = ctx.alloc_zeroed(n_vars.next_power_of_two())?;
        }
        grow(ctx, &mut self.drains, drains.len().max(1))?;
        grow(ctx, &mut self.marks, n_slots + 1)?;
        {
            let (iv, dr, pa) = (self.ivar.as_mut_slice(), self.drains.as_mut_slice(), self.a.as_mut_slice());
            let (mut off, mut k, mut slot0) = (0usize, 0usize, 0u32);
            for (c, d) in drains.iter().enumerate() {
                iv[off..off + d.ivar.len()].copy_from_slice(&d.ivar);
                dr[c] =
                    PDrain { var_off: off as u32, n_vars: d.ivar.len() as u32, body_off: slot0, n_bodies: d.n_bodies };
                for &(a, b, body) in &d.pairs {
                    let tag = if body == UNSET { NO_BODY } else { slot0 + body };
                    pa[k] = PPair { a, b, tag, drain: c as u32 };
                    k += 1;
                }
                off += d.ivar.len();
                slot0 += d.n_bodies;
            }
        }
        self.marks.as_mut_slice()[..n_slots + 1].fill(0);
        self.ctl.as_mut_slice().fill(0);
        self.n_in.as_mut_slice()[0] = n_pairs as u32;
        self.pool.as_mut_slice()[0] = POOL;
        let caps: [u32; 4] = [self.n_types, self.pool_len, MAX_PAIRS as u32, MAX_PAIRS as u32];
        self.round += 1;
        let caps2: [u32; 4] = [self.round, 2 * MAX_PAIRS as u32, 0, 0];
        let b = self.ctx.begin_batch()?;
        for pass in 0..P_PASSES {
            let (ins, outs) = if pass % 2 == 0 { (&self.a, &self.b) } else { (&self.b, &self.a) };
            if pass > 0 {
                b.bind_pipeline(self.ctx.pipeline("chk_punify_args"));
                b.set_buffer(7, &self.ctl);
                b.set_bytes(11, &caps);
                b.set_buffer(12, &self.n_in);
                b.set_buffer(13, &self.args);
                b.dispatch_threads(1, 1);
            }
            b.bind_pipeline(self.ctx.pipeline("chk_punify"));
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
            b.set_buffer(14, &self.stamp);
            b.set_bytes(15, &caps2);
            b.set_buffer(16, &self.undo);
            b.set_buffer(30, &self.pool);
            if pass == 0 {
                b.dispatch_threads(n_pairs, 64);
            } else {
                b.dispatch_threadgroups_indirect(&self.args, 0, 64);
            }
        }
        b.bind_pipeline(self.ctx.pipeline("chk_punify_cycles"));
        b.set_buffer(0, &self.eb);
        b.set_buffer(1, &self.pb);
        b.set_buffer(2, &self.ivar);
        b.set_buffer(3, &self.drains);
        b.set_buffer(7, &self.ctl);
        b.set_buffer(9, &self.bound);
        b.set_buffer(10, &self.marks);
        b.set_bytes(11, &caps);
        b.set_buffer(30, &self.pool);
        b.dispatch_threads(MAX_PAIRS, 64);
        b.bind_pipeline(self.ctx.pipeline("chk_punify_restore"));
        b.set_buffer(2, &self.ivar);
        b.set_buffer(7, &self.ctl);
        b.set_buffer(10, &self.marks);
        b.set_bytes(15, &caps2);
        b.set_buffer(16, &self.undo);
        b.dispatch_threads(2 * MAX_PAIRS, 64);
        let ms = b.commit_and_wait()?;
        let ctl = self.ctl.as_slice();
        let mut cpu = vec![ctl[0] != 0; drains.len()];
        let left_buf = if P_PASSES.is_multiple_of(2) { &self.a } else { &self.b };
        for p in &left_buf.as_slice()[..(ctl[1] as usize).min(MAX_PAIRS)] {
            cpu[p.drain as usize] = true;
        }
        let marks = self.marks.as_slice();
        let iv = self.ivar.as_slice();
        let mut out = Vec::with_capacity(drains.len());
        let (mut off, mut slot0) = (0usize, 0usize);
        for (c, d) in drains.iter().enumerate() {
            let marked: Vec<u32> = (0..d.n_bodies as usize).filter(|&i| marks[slot0 + i] != 0).map(|i| i as u32).collect();
            out.push(PRes { ivar: iv[off..off + d.ivar.len()].to_vec(), marked, cpu: cpu[c] });
            off += d.ivar.len();
            slot0 += d.n_bodies as usize;
        }
        Ok((out, ms))
    }
}
