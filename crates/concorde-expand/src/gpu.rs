//! Host side of the Metal interpreters: uploads the compiled macros and the tokens, runs `exp_match`, `exp_plan` and
//! `exp_write` on a batch of invocations, and reports per job what happened. The kernels are line-by-line ports of
//! `matcher.rs`, `plan.rs` and `bindings.rs` (and `frag/*.rs`); `tests/gpu_vs_cpu.rs` checks that every output token
//! is identical.
//!
//! Jobs the GPU cannot finish (a capacity was exceeded, `${concat}` needs the host, a failed match) are reported
//! with their status and left to the CPU interpreter, which has no such limits.

use crate::isa::*;
use crate::program::Program;
use crate::tok::{Source, Toks};
use concorde_gpu::{GpuBuffer, LibrarySpec, MetalContext};
use std::time::Instant;

pub const LIB_MATCH: &str = "concorde-expand/match";
pub const LIB_PLAN: &str = "concorde-expand/plan";
pub const LIB_WRITE: &str = "concorde-expand/write";
pub const KERNELS_MATCH: &[&str] = &["exp_match"];
pub const KERNELS_PLAN: &[&str] = &["exp_plan"];
pub const KERNELS_WRITE: &[&str] = &["exp_write"];

/// Capacities of the per-thread and per-job scratch of the kernels.
#[derive(Clone, Copy, Debug)]
pub struct GpuCaps {
    pub threads: usize,
    pub thr_cap: usize,
    pub log_cap: usize,
    pub tab_cap: usize,
    pub op_cap: usize,
}

impl Default for GpuCaps {
    fn default() -> Self {
        GpuCaps { threads: 2048, thr_cap: 32, log_cap: 1024, tab_cap: 1024, op_cap: 1024 }
    }
}

pub fn match_caps(c: &GpuCaps) -> crate::matcher::MatchCaps {
    crate::matcher::MatchCaps { threads: c.thr_cap, log: c.log_cap }
}

/// Declares the three libraries (lazily compiled). Idempotent.
pub fn register(ctx: &mut MetalContext) -> Result<(), String> {
    type Sources = &'static [(&'static str, &'static str)];
    static LEAKED: std::sync::OnceLock<(Sources, Sources, Sources)> = std::sync::OnceLock::new();
    let (m, p, w) = *LEAKED.get_or_init(|| {
        let defs: &'static str = Box::leak(msl_defs().into_boxed_str());
        let common = include_str!("../shaders/common.metal");
        let frag = include_str!("../shaders/frag_ty.metal");
        let frag2 = include_str!("../shaders/frag.metal");
        let m: &'static [(&str, &str)] = Box::leak(Box::new([
            ("defs", defs),
            ("common", common),
            ("frag_ty", frag),
            ("frag", frag2),
            ("match", include_str!("../shaders/match.metal")),
        ]));
        let p: &'static [(&str, &str)] = Box::leak(Box::new([
            ("defs", defs),
            ("common", common),
            ("frag_ty", frag),
            ("frag", frag2),
            ("tables", include_str!("../shaders/tables.metal")),
            ("plan", include_str!("../shaders/plan.metal")),
        ]));
        let w: &'static [(&str, &str)] = Box::leak(Box::new([
            ("defs", defs),
            ("common", common),
            ("write", include_str!("../shaders/write.metal")),
        ]));
        (m, p, w)
    });
    ctx.declare_libraries(&[
        LibrarySpec { label: LIB_MATCH, sources: m, kernels: KERNELS_MATCH },
        LibrarySpec { label: LIB_PLAN, sources: p, kernels: KERNELS_PLAN },
        LibrarySpec { label: LIB_WRITE, sources: w, kernels: KERNELS_WRITE },
    ])
}

/// One invocation to expand: the macro and the argument tokens (inside the delimiters).
#[derive(Clone, Copy, Debug)]
pub struct RuleJob {
    pub macro_id: u32,
    pub args: (u32, u32),
}

#[derive(Clone, Debug, Default)]
pub struct JobResult {
    /// `MS_*` if matching did not succeed (`MS_FAIL` = no arm matched), else `PS_*` (`PS_OK` = tokens written).
    pub status: u32,
    pub matched: bool,
    pub arm: u32,
    pub n_tok: u32,
    /// First output token (valid when `status == PS_OK`).
    pub out_lo: u32,
}

#[derive(Clone, Debug, Default)]
pub struct GpuTimes {
    pub upload_ms: f64,
    pub match_ms: f64,
    pub plan_ms: f64,
    pub write_ms: f64,
    pub host_ms: f64,
}

/// Scratch buffers kept between rounds (rounds are many and small after the first few).
#[derive(Default)]
struct Pool {
    logbuf: Option<GpuBuffer<[u32; 4]>>,
    ops: Option<GpuBuffer<[u32; 4]>>,
    scratch_m: Option<GpuBuffer<u32>>,
    scratch_p: Option<GpuBuffer<u32>>,
}

fn ensure<T: Copy>(slot: &mut Option<GpuBuffer<T>>, ctx: &MetalContext, len: usize) -> Result<GpuBuffer<T>, String> {
    if slot.as_ref().is_none_or(|b| b.len() < len) {
        *slot = Some(ctx.alloc_buffer::<T>(len.max(len + len / 2))?);
    }
    Ok(slot.as_ref().unwrap().reinterpret::<T>())
}

pub struct GpuExpander<'c> {
    ctx: &'c MetalContext,
    pool: Pool,
    pub caps: GpuCaps,
    code: GpuBuffer<[u32; 4]>,
    arms: GpuBuffer<[u32; 4]>,
    meta: GpuBuffer<u32>,
    macros: GpuBuffer<[u32; 4]>,
    kind: GpuBuffer<u8>,
    flags: GpuBuffer<u8>,
    lo: GpuBuffer<u32>,
    hi: GpuBuffer<u32>,
    aux: GpuBuffer<u32>,
    cx: GpuBuffer<u32>,
    src: GpuBuffer<u8>,
    ext: GpuBuffer<u8>,
    /// Tokens of the host buffer already on the device.
    pub uploaded: usize,
    prog_key: (usize, usize, usize, usize),
    src_len: usize,
    ext_len: usize,
    pub times: GpuTimes,
}

fn up<T: Copy>(ctx: &MetalContext, v: &[T]) -> Result<GpuBuffer<T>, String> {
    ctx.upload_slice(&if v.is_empty() { vec![unsafe { std::mem::zeroed() }] } else { v.to_vec() })
}

impl<'c> GpuExpander<'c> {
    pub fn new(ctx: &'c MetalContext, caps: GpuCaps, token_capacity: usize) -> Result<Self, String> {
        // Not bounded in GPU time yet (docs/GPU-SAFETY.md, "Unbounded paths"): runs only with CONCORDE_GPU_UNBOUNDED=1.
        concorde_gpu::safety::unbounded("the GPU macro expander (exp_match, exp_plan)")?;
        let z = |n: usize| ctx.alloc_zeroed::<u32>(n.max(4));
        let zb = |n: usize| ctx.alloc_zeroed::<u8>(n.max(16));
        Ok(GpuExpander {
            ctx,
            pool: Pool::default(),
            caps,
            code: ctx.alloc_zeroed(4)?,
            arms: ctx.alloc_zeroed(4)?,
            meta: z(4)?,
            macros: ctx.alloc_zeroed(4)?,
            kind: zb(token_capacity)?,
            flags: zb(token_capacity)?,
            lo: z(token_capacity)?,
            hi: z(token_capacity)?,
            aux: z(token_capacity)?,
            cx: z(token_capacity)?,
            src: zb(16)?,
            ext: zb(16)?,
            uploaded: 0,
            prog_key: (usize::MAX, 0, 0, 0),
            src_len: usize::MAX,
            ext_len: usize::MAX,
            times: GpuTimes::default(),
        })
    }

    pub fn token_capacity(&self) -> usize {
        self.kind.len()
    }

    /// Uploads the program if it changed (macros defined by expansion append to it).
    pub fn sync_program(&mut self, p: &Program) -> Result<(), String> {
        let key = (p.code.len(), p.arms.len(), p.meta.len(), p.macros.len());
        if key != self.prog_key {
            self.code = up(self.ctx, &p.code)?;
            self.arms = up(self.ctx, &p.arms)?;
            self.meta = up(self.ctx, &p.meta)?;
            self.macros = up(self.ctx, &p.macros)?;
            self.prog_key = key;
        }
        Ok(())
    }

    /// Uploads the source texts (when changed) and the tokens appended since the last call.
    pub fn sync_tokens(&mut self, t: &Toks, s: &Source) -> Result<(), String> {
        let t0 = Instant::now();
        if s.base.len() != self.src_len {
            self.src = up(self.ctx, &s.base)?;
            self.src_len = s.base.len();
        }
        if s.ext.len() != self.ext_len {
            self.ext = up(self.ctx, &s.ext)?;
            self.ext_len = s.ext.len();
        }
        if t.len() > self.token_capacity() {
            return Err(format!("token buffer capacity {} exceeded ({} tokens)", self.token_capacity(), t.len()));
        }
        let (a, b) = (self.uploaded, t.len());
        if b > a {
            self.kind.as_mut_slice()[a..b].copy_from_slice(&t.kind[a..b]);
            self.flags.as_mut_slice()[a..b].copy_from_slice(&t.flags[a..b]);
            self.lo.as_mut_slice()[a..b].copy_from_slice(&t.lo[a..b]);
            self.hi.as_mut_slice()[a..b].copy_from_slice(&t.hi[a..b]);
            self.aux.as_mut_slice()[a..b].copy_from_slice(&t.aux[a..b]);
            self.cx.as_mut_slice()[a..b].copy_from_slice(&t.ctx[a..b]);
            self.uploaded = b;
        }
        self.times.upload_ms += t0.elapsed().as_secs_f64() * 1e3;
        Ok(())
    }

    /// Expands `jobs` (hygiene contexts: `ctx_base[j]`). Output tokens are written at `out_start..` on the device
    /// (`out_start` is the host buffer's length, which must equal `uploaded`) and `copy_back` appends them to `t`.
    pub fn expand(
        &mut self,
        jobs: &[RuleJob],
        ctx_base: &[u32],
        t: &mut Toks,
        copy_back: bool,
    ) -> Result<Vec<JobResult>, String> {
        let ctx = self.ctx;
        let n = jobs.len();
        let mut res = vec![JobResult::default(); n];
        if n == 0 {
            return Ok(res);
        }
        let caps = self.caps;
        let nthreads = caps.threads.min(n);
        let jobs_buf = up(ctx, &jobs.iter().map(|j| [j.macro_id, j.args.0, j.args.1, 0]).collect::<Vec<_>>())?;
        let ctxb = up(ctx, ctx_base)?;
        let results: GpuBuffer<[u32; 4]> = ctx.alloc_zeroed(n)?;
        let logbuf = ensure(&mut self.pool.logbuf, ctx, n * caps.log_cap)?;
        let m_words = 4 * caps.thr_cap + 2 * crate::matcher::STK_CAP + ARM_MAX_PC;
        let m_words = m_words.next_multiple_of(4);
        let scratch_m = ensure(&mut self.pool.scratch_m, ctx, nthreads * m_words)?;
        let p_words = (caps.log_cap + 2 * MAX_REPS + MAX_BINDINGS + 4 * caps.tab_cap).next_multiple_of(4);
        let scratch_p = ensure(&mut self.pool.scratch_p, ctx, nthreads * p_words)?;
        let plan_out: GpuBuffer<[u32; 4]> = ctx.alloc_zeroed(n)?;
        let ops = ensure(&mut self.pool.ops, ctx, n * caps.op_cap * 2)?;

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct P8([u32; 8]);
        let mp = P8([
            n as u32,
            nthreads as u32,
            caps.log_cap as u32,
            caps.thr_cap as u32,
            crate::matcher::STK_CAP as u32,
            m_words as u32,
            0,
            0,
        ]);
        let pp = P8([
            n as u32,
            nthreads as u32,
            caps.log_cap as u32,
            caps.tab_cap as u32,
            caps.op_cap as u32,
            p_words as u32,
            0,
            0,
        ]);
        let n_tokens = self.uploaded as u32;

        let t0 = Instant::now();
        let b = ctx.begin_batch()?;
        b.bind_pipeline(ctx.pipeline("exp_match"));
        b.set_buffer(0, &self.code);
        b.set_buffer(1, &self.arms);
        b.set_buffer(2, &self.macros);
        b.set_buffer(3, &self.kind);
        b.set_buffer(4, &self.flags);
        b.set_buffer(5, &self.lo);
        b.set_buffer(6, &self.hi);
        b.set_buffer(7, &self.aux);
        b.set_buffer(8, &self.src);
        b.set_buffer(9, &self.ext);
        b.set_buffer(10, &jobs_buf);
        b.set_buffer(11, &results);
        b.set_buffer(12, &logbuf);
        b.set_buffer(13, &scratch_m);
        b.set_bytes(14, &mp);
        b.dispatch_threads(nthreads, 64.min(nthreads));
        self.times.match_ms += b.commit_and_wait()?;
        let _ = t0;

        let b = ctx.begin_batch()?;
        b.bind_pipeline(ctx.pipeline("exp_plan"));
        b.set_buffer(0, &self.code);
        b.set_buffer(1, &self.arms);
        b.set_buffer(2, &self.meta);
        b.set_buffer(3, &self.kind);
        b.set_buffer(4, &self.flags);
        b.set_buffer(5, &self.lo);
        b.set_buffer(6, &self.hi);
        b.set_buffer(7, &self.aux);
        b.set_buffer(8, &results);
        b.set_buffer(9, &logbuf);
        b.set_buffer(10, &ctxb);
        b.set_buffer(11, &plan_out);
        b.set_buffer(12, &ops);
        b.set_buffer(13, &scratch_p);
        b.set_bytes(14, &pp);
        b.set_bytes(15, &n_tokens);
        b.dispatch_threads(nthreads, 64.min(nthreads));
        self.times.plan_ms += b.commit_and_wait()?;

        let h0 = Instant::now();
        let mr = results.as_slice();
        let po = plan_out.as_slice();
        let mut out_base = vec![0u32; n];
        let mut cursor = self.uploaded as u32;
        for j in 0..n {
            res[j].matched = mr[j][0] == MS_OK;
            res[j].arm = mr[j][1];
            if mr[j][0] != MS_OK {
                res[j].status = mr[j][0];
            } else {
                res[j].status = po[j][0];
                if po[j][0] == PS_OK {
                    res[j].n_tok = po[j][2];
                    res[j].out_lo = cursor;
                    out_base[j] = cursor;
                    cursor += po[j][2];
                }
            }
        }
        if cursor as usize > self.token_capacity() {
            return Err(format!(
                "token buffer capacity {} exceeded by this round ({cursor} tokens)",
                self.token_capacity()
            ));
        }
        let ob = up(ctx, &out_base)?;
        self.times.host_ms += h0.elapsed().as_secs_f64() * 1e3;

        let b = ctx.begin_batch()?;
        b.bind_pipeline(ctx.pipeline("exp_write"));
        b.set_buffer(0, &self.kind);
        b.set_buffer(1, &self.flags);
        b.set_buffer(2, &self.lo);
        b.set_buffer(3, &self.hi);
        b.set_buffer(4, &self.aux);
        b.set_buffer(5, &self.cx);
        b.set_buffer(6, &plan_out);
        b.set_buffer(7, &ops);
        b.set_buffer(8, &ob);
        b.set_bytes(9, &[n as u32, caps.op_cap as u32, 0u32, 0u32]);
        b.dispatch_threads(n * caps.op_cap, 256);
        self.times.write_ms += b.commit_and_wait()?;

        if copy_back {
            let (a, e) = (self.uploaded, cursor as usize);
            t.kind.extend_from_slice(&self.kind.as_slice()[a..e]);
            t.flags.extend_from_slice(&self.flags.as_slice()[a..e]);
            t.lo.extend_from_slice(&self.lo.as_slice()[a..e]);
            t.hi.extend_from_slice(&self.hi.as_slice()[a..e]);
            t.aux.extend_from_slice(&self.aux.as_slice()[a..e]);
            t.ctx.extend_from_slice(&self.cx.as_slice()[a..e]);
            self.uploaded = e;
        }
        Ok(res)
    }
}

/// The batch backend of the driver: all `macro_rules!` invocations of a round go through the three kernels.
pub struct GpuBackend<'c> {
    pub gpu: GpuExpander<'c>,
    /// Rounds with fewer invocations than this stay on the CPU: a batch costs about a millisecond in fixed overhead.
    pub min_jobs: usize,
}

impl crate::driver::RuleBackend for GpuBackend<'_> {
    fn expand_batch(
        &mut self,
        prog: &Program,
        src: &Source,
        toks: &mut Toks,
        jobs: &[(u32, (u32, u32))],
        ctx_bases: &[u32],
    ) -> Result<Vec<Option<crate::driver::BatchOut>>, String> {
        if jobs.len() < self.min_jobs {
            return Ok(vec![None; jobs.len()]);
        }
        self.gpu.sync_program(prog)?;
        self.gpu.sync_tokens(toks, src)?;
        let rj: Vec<RuleJob> = jobs.iter().map(|&(m, a)| RuleJob { macro_id: m, args: a }).collect();
        let res = self.gpu.expand(&rj, ctx_bases, toks, true)?;
        Ok(res.iter().map(|r| (r.status == PS_OK).then_some((r.arm, r.out_lo, r.out_lo + r.n_tok))).collect())
    }
}
