//! GPU (`shaders/cg_x86.metal`) and parallel CPU Twin execution engine for x86_64 byte-stencil codegen.
//!
//! Both paths consume the exact same `X86Tables` and produce byte-for-byte identical x86_64 code bytes and
//! per-op byte offsets (`op_byte_off`), satisfying GPU Safety Rule 0.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering};

use concorde_cpu::shared_pool;
use concorde_gpu::{GpuBuffer, LibrarySpec, MetalContext};

use crate::cpu::{BAD_ID_MSG, CompileError, NO_FIT_MSG, NO_STENCIL_MSG, par_chunks};
use crate::ir::ModuleBuf;
use crate::opcodes::*;
use crate::strip::Funcs;

use super::emit::{X86EmitCtx, emit_op, measure_op};
use super::table::X86Tables;

const CONSTS: &str = include_str!(concat!(env!("OUT_DIR"), "/cg_consts.metal"));
const X86_METAL: &str = include_str!("../../shaders/cg_x86.metal");

const CONSTS_WGSL: &str = include_str!(concat!(env!("OUT_DIR"), "/cg_consts.wgsl"));
const U64_WGSL: &str = include_str!("../../wgsl/u64.wgsl");
const X86_COMMON_WGSL: &str = include_str!("../../wgsl/x86_common.wgsl");
const X86_MEASURE_BINDINGS_WGSL: &str = include_str!("../../wgsl/x86_measure_bindings.wgsl");
const X86_MEASURE_WGSL: &str = include_str!("../../wgsl/x86_measure.wgsl");
const X86_EMIT_BINDINGS_WGSL: &str = include_str!("../../wgsl/x86_emit_bindings.wgsl");
const X86_EMIT_WGSL: &str = include_str!("../../wgsl/x86_emit.wgsl");

fn x86_wgsl_source(bindings: &str, entry: &str) -> String {
    [CONSTS_WGSL, U64_WGSL, bindings, X86_COMMON_WGSL, entry].join("\n")
}

/// Max ops per Metal command buffer chunk (keeps worst-case GPU kernel time < 10 ms even on 7-core M1 GPUs).
const GPU_CHUNK_OPS: usize = 1 << 19;

/// Measured & placed x86_64 code layout (identical between GPU and CPU twin).
pub struct X86CodePlan {
    /// Per-op byte offset relative to `text_vm` (length `n_ops`).
    pub op_byte_off: Vec<u32>,
    /// Exact total emitted code bytes (for all live ops).
    pub total_bytes: u32,
    /// Per-function-id byte offset relative to `text_vm` (length `n_funcs`).
    pub func_byte_off: Vec<u32>,
    /// Entry function byte offset relative to `text_vm`.
    pub entry_byte_off: u32,
    /// 1-bit-per-op liveness bitmask (non-empty when `dead_strip` is active).
    pub op_live_bits: Vec<u32>,
}

/// Build 1-bit-per-op liveness bitset from `Funcs` (empty when not stripping).
fn build_op_live_bits(n_ops: usize, funcs: Option<&Funcs>) -> Vec<u32> {
    let Some(fs) = funcs else { return Vec::new() };
    let mut bits = vec![0u32; n_ops.div_ceil(32).max(1)];
    let pre = fs.starts.first().map_or(n_ops, |&s| (s as usize).min(n_ops));
    for i in 0..pre {
        bits[i >> 5] |= 1u32 << (i & 31);
    }
    for (r, &live) in fs.live.iter().enumerate() {
        if !live {
            continue;
        }
        let s = fs.starts[r] as usize;
        let e = fs.end(r, n_ops) as usize;
        for i in s..e {
            bits[i >> 5] |= 1u32 << (i & 31);
        }
    }
    bits
}

#[inline]
fn is_live(bits: &[u32], idx: usize) -> bool {
    bits.is_empty() || ((bits[idx >> 5] >> (idx & 31)) & 1) != 0
}

fn finish_plan(m: &ModuleBuf, op_byte_off: Vec<u32>, total_bytes: u32, op_live_bits: Vec<u32>) -> X86CodePlan {
    let ffo = &m.func_first_op.as_slice()[..m.n_funcs];
    let func_byte_off: Vec<u32> = ffo
        .iter()
        .map(|&o| op_byte_off.get(o as usize).copied().unwrap_or(total_bytes))
        .collect();
    let entry_byte_off = func_byte_off.get(m.entry_func as usize).copied().unwrap_or(0);
    X86CodePlan { op_byte_off, total_bytes, func_byte_off, entry_byte_off, op_live_bits }
}

/// Parallel CPU Twin: Pass 1 (measure byte lengths + exclusive prefix sum).
pub fn plan_x86_cpu(m: &ModuleBuf, funcs: Option<&Funcs>) -> X86CodePlan {
    let t = X86Tables::global();
    let ops = m.ops();
    let n = ops.len();
    let op_live_bits = build_op_live_bits(n, funcs);
    if n == 0 {
        return finish_plan(m, Vec::new(), 0, op_live_bits);
    }
    let pool = shared_pool();
    const CH: usize = 8192;
    let nch = n.div_ceil(CH);
    let mut sizes = vec![0u32; n];
    let sums: Vec<AtomicU32> = (0..nch).map(|_| AtomicU32::new(0)).collect();
    let sp = sizes.as_mut_ptr() as usize;
    par_chunks(pool, n, CH, &|lo, hi| {
        let mut sum = 0u32;
        for i in lo..hi {
            let w = if is_live(&op_live_bits, i) { measure_op(t, &ops[i]) } else { 0 };
            // SAFETY: disjoint index `i` in `sizes`.
            unsafe { *(sp as *mut u32).add(i) = w };
            sum = sum.wrapping_add(w);
        }
        sums[lo / CH].store(sum, Ordering::Relaxed);
    });
    let mut base = Vec::with_capacity(nch);
    let mut acc = 0u32;
    for s in &sums {
        base.push(acc);
        acc = acc.wrapping_add(s.load(Ordering::Relaxed));
    }
    let mut op_byte_off = vec![0u32; n];
    let op_ptr = op_byte_off.as_mut_ptr() as usize;
    par_chunks(pool, n, CH, &|lo, hi| {
        let mut a = base[lo / CH];
        #[allow(clippy::needless_range_loop)]
        for i in lo..hi {
            // SAFETY: disjoint index `i` in `op_byte_off`.
            unsafe { *(op_ptr as *mut u32).add(i) = a };
            a = a.wrapping_add(sizes[i]);
        }
    });
    finish_plan(m, op_byte_off, acc, op_live_bits)
}

/// Parallel CPU Twin: Pass 2 (emit x86_64 bytes into `code_out[..plan.total_bytes]`).
pub fn emit_x86_cpu(
    m: &ModuleBuf,
    plan: &X86CodePlan,
    layout: &[u64; N_LAYOUT],
    code_out: &mut [u8],
) -> Result<(), CompileError> {
    let t = X86Tables::global();
    let ops = m.ops();
    let n = ops.len();
    if n == 0 {
        return Ok(());
    }
    let block_first = &m.block_first_op.as_slice()[..m.n_blocks];
    let func_first = &m.func_first_op.as_slice()[..m.n_funcs];
    let ctx = X86EmitCtx {
        t,
        op_byte_off: &plan.op_byte_off,
        block_first,
        func_first,
        layout,
        func_byte_off: Some(&plan.func_byte_off),
    };
    let text_vm = layout[LF_TEXT_VM as usize];
    let out_base = code_out.as_mut_ptr() as usize;
    let total = plan.total_bytes as usize;
    let bad_ops: Mutex<Vec<(u32, &'static str)>> = Mutex::new(Vec::new());
    let pool = shared_pool();
    par_chunks(pool, n, 4096, &|lo, hi| {
        let mut local_bad = Vec::new();
        for i in lo..hi {
            if !is_live(&plan.op_live_bits, i) {
                continue;
            }
            let b0 = plan.op_byte_off[i] as usize;
            let b1 = if i + 1 < n { plan.op_byte_off[i + 1] as usize } else { total };
            let len = b1 - b0;
            // SAFETY: disjoint byte slice `[b0..b1)` in `code_out`.
            let slice = unsafe { std::slice::from_raw_parts_mut((out_base as *mut u8).add(b0), len) };
            let st = emit_op(&ctx, &ops[i], slice, text_vm + b0 as u64);
            if st.bad_id {
                local_bad.push((i as u32, BAD_ID_MSG));
            }
            if st.no_stencil {
                local_bad.push((i as u32, NO_STENCIL_MSG));
            } else if st.bad {
                local_bad.push((i as u32, NO_FIT_MSG));
            }
        }
        if !local_bad.is_empty() {
            bad_ops.lock().unwrap().extend(local_bad);
        }
    });
    let mut bad = bad_ops.into_inner().unwrap();
    if !bad.is_empty() {
        bad.sort_unstable();
        return Err(CompileError::Ops(bad));
    }
    Ok(())
}

/// GPU x86_64 uploaded read-only `X86Tables` buffers (pipelines live on `MetalContext`).
pub struct X86GpuBackend {
    lut_buf: GpuBuffer<u32>,
    meta_buf: GpuBuffer<u32>,
    holes_buf: GpuBuffer<u32>,
    bytes_buf: GpuBuffer<u8>,
}

/// Registers the x86_64 codegen WGSL kernels on the context (no-op on Metal) so a front's `prewarm` can build
/// them with the other stage kernels instead of compiling them lazily at the end of lowering.
pub fn register_wgsl(ctx: &mut MetalContext) -> Result<(), String> {
    ctx.register_wgsl("x86_measure", &x86_wgsl_source(X86_MEASURE_BINDINGS_WGSL, X86_MEASURE_WGSL))?;
    ctx.register_wgsl("x86_emit", &x86_wgsl_source(X86_EMIT_BINDINGS_WGSL, X86_EMIT_WGSL))?;
    Ok(())
}

impl X86GpuBackend {
    pub fn new(ctx: &mut MetalContext) -> Result<Self, String> {
        register_wgsl(ctx)?;
        let spec = LibrarySpec {
            label: "concorde-codegen/x86",
            sources: &[("cg_consts", CONSTS), ("cg_x86", X86_METAL)],
            kernels: &["x86_measure", "x86_emit"],
        };
        ctx.add_libraries(&[spec])?;
        let t = X86Tables::global();
        let lut_buf = ctx.upload_slice(&t.lut_u32)?;
        let meta_buf = ctx.upload_slice(&t.meta)?;
        let holes_buf = ctx.upload_slice(&t.holes)?;
        let bytes_buf = ctx.upload_slice(&t.bytes)?;
        Ok(Self { lut_buf, meta_buf, holes_buf, bytes_buf })
    }

    /// Pass 1 on Metal GPU (`x86_measure`) + exclusive byte prefix sum (bit-identical to `plan_x86_cpu`).
    pub fn plan_x86_gpu(&self, ctx: &MetalContext, m: &ModuleBuf, funcs: Option<&Funcs>) -> Result<X86CodePlan, String> {
        let n = m.n_ops;
        let op_live_bits = build_op_live_bits(n, funcs);
        if n == 0 {
            return Ok(finish_plan(m, Vec::new(), 0, op_live_bits));
        }
        let strip_flag: u32 = if op_live_bits.is_empty() { 0 } else { 1 };
        let live_buf = if op_live_bits.is_empty() {
            ctx.alloc_buffer::<u32>(1)?
        } else {
            ctx.upload_slice(&op_live_bits)?
        };
        let sizes_buf: GpuBuffer<u32> = ctx.alloc_buffer(n)?;
        let counts = [n as u32, m.n_funcs as u32, m.n_blocks as u32, strip_flag];
        let p = ctx.pipeline("x86_measure");
        let tg = ctx.pipeline_threads(p);

        // Chunked Metal command buffers for strict GPU Rule 0 (< 10 ms per CB).
        let mut base = 0usize;
        while base < n {
            let chunk = (n - base).min(GPU_CHUNK_OPS);
            let base_u32 = base as u32;
            let b = ctx.begin_batch()?;
            b.bind_pipeline(p);
            b.set_buffer(0, &m.ops);
            b.set_buffer(1, &self.lut_buf);
            b.set_buffer(2, &self.meta_buf);
            b.set_buffer(3, &sizes_buf);
            b.set_bytes(4, &counts);
            b.set_buffer(5, &live_buf);
            b.set_bytes(6, &base_u32);
            b.dispatch_threads(chunk, tg);
            b.commit_and_wait()?;
            base += chunk;
        }

        // Parallel exclusive prefix sum over GPU-computed byte sizes in unified memory.
        let sizes = sizes_buf.as_slice();
        let pool = shared_pool();
        const CH: usize = 8192;
        let nch = n.div_ceil(CH);
        let sums: Vec<AtomicU32> = (0..nch).map(|_| AtomicU32::new(0)).collect();
        par_chunks(pool, n, CH, &|lo, hi| {
            let mut s = 0u32;
            for &v in &sizes[lo..hi] {
                s = s.wrapping_add(v);
            }
            sums[lo / CH].store(s, Ordering::Relaxed);
        });
        let mut bases = Vec::with_capacity(nch);
        let mut acc = 0u32;
        for s in &sums {
            bases.push(acc);
            acc = acc.wrapping_add(s.load(Ordering::Relaxed));
        }
        let mut op_byte_off = vec![0u32; n];
        let op_ptr = op_byte_off.as_mut_ptr() as usize;
        par_chunks(pool, n, CH, &|lo, hi| {
            let mut a = bases[lo / CH];
            #[allow(clippy::needless_range_loop)]
            for i in lo..hi {
                // SAFETY: disjoint index `i` in `op_byte_off`.
                unsafe { *(op_ptr as *mut u32).add(i) = a };
                a = a.wrapping_add(sizes[i]);
            }
        });
        Ok(finish_plan(m, op_byte_off, acc, op_live_bits))
    }

    /// Pass 2 on Metal GPU (`x86_emit`): emits exact x86_64 bytes into `code_out[..plan.total_bytes]`
    /// (bit-identical to `emit_x86_cpu`).
    pub fn emit_x86_gpu(
        &self,
        ctx: &MetalContext,
        m: &ModuleBuf,
        plan: &X86CodePlan,
        layout: &[u64; N_LAYOUT],
        code_out: &mut [u8],
    ) -> Result<(), CompileError> {
        let n = m.n_ops;
        if n == 0 {
            return Ok(());
        }
        let strip_flag: u32 = if plan.op_live_bits.is_empty() { 0 } else { 1 };
        let op_off_buf = ctx.upload_slice(&plan.op_byte_off).map_err(CompileError::Other)?;
        let layout_buf = ctx.upload_slice(layout).map_err(CompileError::Other)?;
        let code_buf: GpuBuffer<u8> =
            ctx.alloc_buffer((plan.total_bytes as usize).max(1)).map_err(CompileError::Other)?;
        let status_buf = ctx.upload_slice(&[0u32; 4]).map_err(CompileError::Other)?;
        let live_buf = if plan.op_live_bits.is_empty() {
            ctx.alloc_buffer::<u32>(1).map_err(CompileError::Other)?
        } else {
            ctx.upload_slice(&plan.op_live_bits).map_err(CompileError::Other)?
        };
        let counts = [n as u32, m.n_funcs as u32, m.n_blocks as u32, strip_flag];
        let p = ctx.pipeline("x86_emit");
        let tg = ctx.pipeline_threads(p);

        let mut base = 0usize;
        while base < n {
            let chunk = (n - base).min(GPU_CHUNK_OPS);
            let base_u32 = base as u32;
            let b = ctx.begin_batch().map_err(CompileError::Other)?;
            b.bind_pipeline(p);
            b.set_buffer(0, &m.ops);
            b.set_buffer(1, &op_off_buf);
            b.set_buffer(2, &self.lut_buf);
            b.set_buffer(3, &self.meta_buf);
            b.set_buffer(4, &self.holes_buf);
            b.set_buffer(5, &self.bytes_buf);
            b.set_buffer(6, &m.block_first_op);
            b.set_buffer(7, &m.func_first_op);
            b.set_buffer(8, &layout_buf);
            b.set_buffer(9, &code_buf);
            b.set_buffer(10, &status_buf);
            b.set_bytes(11, &counts);
            b.set_buffer(12, &live_buf);
            b.set_bytes(13, &base_u32);
            b.dispatch_threads(chunk, tg);
            b.commit_and_wait().map_err(CompileError::Other)?;
            base += chunk;
        }

        let st = status_buf.as_slice();
        if st[2] != 0 {
            return Err(CompileError::Ops(vec![(st[2] - 1, BAD_ID_MSG)]));
        }
        if st[0] != 0 {
            return Err(CompileError::Ops(vec![(st[0] - 1, NO_STENCIL_MSG)]));
        }
        if st[1] != 0 {
            return Err(CompileError::Ops(vec![(st[1] - 1, NO_FIT_MSG)]));
        }
        crate::macho_fixups::par_copy_bytes(
            &mut code_out[..plan.total_bytes as usize],
            &code_buf.as_slice()[..plan.total_bytes as usize],
        );
        Ok(())
    }
}
