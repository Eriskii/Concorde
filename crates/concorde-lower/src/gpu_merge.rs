//! Rule-0 bounded Metal GPU shard-op, block, and function-start merge (`shaders/merge.metal`).
//!
//! Each shard's `ModuleBuf::{ops, block_first_op, func_first_op}` and the merged destination `ModuleBuf` are already
//! unified-memory `GpuBuffer`s. Once data layout (`merge_data::layout`) finishes, one command buffer rewrites and
//! copies all shards' ops, blocks, and function starts in parallel on the Metal GPU while the CPU runs `refs::replay`
//! and `Namer` concurrently. The existing multi-threaded CPU merge in `merge.rs` stays as the exact CPU twin and
//! fallback (for `!Capabilities::has_gpu()`, `CONCORDE_LOWER_MERGE=cpu`, budget > `safety::TARGET_MS`, or `ext_calls`
//! buffer overflow).

use std::cell::RefCell;

use crate::merge::{Appendix, Base, Place, Shift};
use crate::merge_data::Maps;
use concorde_codegen::ir::{LPAD_CATCH, ModuleBuf};
use concorde_codegen::opcodes::*;
use concorde_gpu::{GpuBuffer, LibrarySpec, MetalContext, PendingBatch, safety};

const SHADER: &str = include_str!("../shaders/merge.metal");
const WGSL: &str = include_str!("../wgsl/merge.wgsl");
const KERNELS: [&str; 3] = ["lower_merge_ops", "lower_merge_blocks", "lower_merge_funcs"];

pub const SPEC: LibrarySpec<'static> = LibrarySpec {
    label: "concorde-lower/merge",
    sources: &[("merge.metal", SHADER)],
    kernels: &["lower_merge_ops", "lower_merge_blocks", "lower_merge_funcs"],
};

/// Metal shader specs for lowering (prewarmed at boot by `concorde-driver`).
pub fn specs() -> Vec<LibrarySpec<'static>> {
    vec![SPEC]
}

/// WGSL constants mirroring `shaders/merge.metal`'s hardcoded constants from the same Rust constants.
fn wgsl_header() -> String {
    let mut h = String::new();
    let mut d = |name: &str, v: u32| h.push_str(&format!("const {name}: u32 = {v}u;\n"));
    d("OP_GLOBALADDR", OP_GLOBALADDR as u32);
    d("OP_FUNCADDR", OP_FUNCADDR as u32);
    d("OP_BR", OP_BR as u32);
    d("OP_JMPNZ", OP_JMPNZ as u32);
    d("OP_JMPZ", OP_JMPZ as u32);
    d("OP_JMP_EQ", OP_JMP_EQ as u32);
    d("OP_JMP_SLE", OP_JMP_SLE as u32);
    d("OP_CALL", OP_CALL as u32);
    d("OP_CALLIND", OP_CALLIND as u32);
    d("OP_CALLEXT", OP_CALLEXT as u32);
    d("OP_TAILCALL", OP_TAILCALL as u32);
    d("LPAD_CATCH", LPAD_CATCH as u32);
    d("MAX_BSEARCH", MAX_BSEARCH_LEN.trailing_zeros());
    h
}

fn wgsl_source() -> String {
    let mut s = wgsl_header();
    s.push_str(WGSL);
    s
}

/// Declares lowering's Metal merge kernels and registers their WGSL ports on `ctx` (lazy, idempotent).
pub fn register(ctx: &mut MetalContext) -> Result<(), String> {
    ctx.declare_libraries(&specs())?;
    let source = wgsl_source();
    for kernel in KERNELS {
        ctx.register_wgsl(kernel, &source)?;
    }
    Ok(())
}

/// Whether GPU shard merge is opted in (`Capabilities::has_gpu()` and `CONCORDE_LOWER_MERGE=gpu`).
pub fn enabled() -> bool {
    concorde_cpu::Capabilities::global().has_gpu()
        && std::env::var("CONCORDE_LOWER_MERGE").as_deref() == Ok("gpu")
}

// Compile-time check that `shaders/merge.metal`'s hardcoded constants match `concorde_codegen::opcodes`.
const _: () = {
    assert!(OP_GLOBALADDR == 6);
    assert!(OP_FUNCADDR == 7);
    assert!(OP_BR == 67);
    assert!(OP_JMPNZ == 68);
    assert!(OP_JMPZ == 69);
    assert!(OP_JMP_EQ == 70);
    assert!(OP_JMP_SLE == 75);
    assert!(OP_CALL == 84);
    assert!(OP_CALLIND == 85);
    assert!(OP_CALLEXT == 86);
    assert!(OP_TAILCALL == 112);
    assert!(LPAD_CATCH == 0x8000_0000);
};

/// Maximum entries covered by the 24-iteration bounded binary search in `shaders/merge.metal`.
const MAX_BSEARCH_LEN: usize = 1 << 24;
/// Capacity of the GPU `ext_calls` output buffer (falls back to CPU twin if exceeded).
const EXT_CAP: usize = 65_536;
const TG_SIZE: usize = 256;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GpuFnSpan {
    cum_ops: u32,
    src_op_lo: u32,
    src_op_hi: u32,
    dst_op_lo: u32,
    cum_blks: u32,
    src_blk_lo: u32,
    src_blk_hi: u32,
    dst_blk_lo: u32,
    src_fid: u32,
    dst_fid: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GpuBlockSpan {
    src_lo: u32,
    src_hi: u32,
    dst_lo: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GpuSpot {
    off: u32,
    len: u32,
    to: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MergeParams {
    n_ops: u32,
    n_blks: u32,
    n_fns: u32,
    fn_off: u32,
    by_blk_off: u32,
    by_blk_len: u32,
    fmap_off: u32,
    fmap_len: u32,
    imp_off: u32,
    imp_len: u32,
    ro_off: u32,
    ro_len: u32,
    data_off: u32,
    data_len: u32,
    base_funcs: u32,
    base_blocks: u32,
    base_ro: u32,
    base_data: u32,
    ext_cap: u32,
    _pad: u32,
}

/// Committed GPU merge batch plus the owned input/output buffers kept alive until `finish()`.
pub(crate) struct PendingMerge {
    batch: PendingBatch,
    _fns: GpuBuffer<GpuFnSpan>,
    _by_blk: GpuBuffer<GpuBlockSpan>,
    _fmap: GpuBuffer<u32>,
    _imap: GpuBuffer<u32>,
    _spots: GpuBuffer<GpuSpot>,
    ext_buf: GpuBuffer<u32>,
    counters: GpuBuffer<u32>,
}

impl PendingMerge {
    /// Waits for the GPU merge batch to complete and returns `(misses, ext_calls, overflow)`.
    /// If `overflow` is true, more than `EXT_CAP` external calls occurred and the caller should fall back to CPU merge.
    pub(crate) fn finish(self) -> Result<(usize, Vec<u32>, bool), String> {
        let _gpu_ms = self.batch.wait()?;
        let c = self.counters.as_slice();
        let ext_count = c[0] as usize;
        let misses = c[1] as usize;
        if ext_count > EXT_CAP {
            return Ok((misses, vec![], true));
        }
        let mut exts = self.ext_buf.as_slice()[..ext_count].to_vec();
        exts.sort_unstable();
        Ok((misses, exts, false))
    }
}

thread_local! {
    /// Lazily-initialized fallback context used only when a caller passed an unregistered `&MetalContext` (e.g.,
    /// `CONCORDE_BOOT=0`). Shares the singleton Apple Silicon `MTLDevice`, so all `GpuBuffer`s remain valid.
    ///
    /// Leaked on purpose: dropping a WebGPU context from a TLS destructor calls back into wgpu-core after its own
    /// TLS has been destroyed, which aborts the thread on non-Apple hosts.
    static LOCAL_CTX: RefCell<Option<&'static MetalContext>> = const { RefCell::new(None) };
}

fn with_registered_ctx<R>(
    ctx: &MetalContext,
    f: impl FnOnce(&MetalContext) -> Result<R, String>,
) -> Result<R, String> {
    if ctx.has_library(SPEC.label) {
        return f(ctx);
    }
    LOCAL_CTX.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.is_none() {
            let mut local = MetalContext::empty()?;
            register(&mut local)?;
            *slot = Some(Box::leak(Box::new(local)));
        }
        f(slot.as_ref().unwrap())
    })
}

#[inline]
fn bsearch_steps(len: usize) -> u64 {
    if len <= 1 { 1 } else { (u32::BITS - (len as u32).leading_zeros()) as u64 }
}

/// Packs all shards' merge tables, validates Rule-0 GPU time budgets (`<= safety::TARGET_MS`), and commits one
/// non-blocking Metal command buffer rewriting all ops, blocks, and function starts directly into `out`.
/// Returns `Ok(None)` if the work is empty or exceeds the single-buffer budget (caller falls back to CPU twin).
#[allow(clippy::too_many_arguments)]
pub(crate) fn launch(
    ctx: &MetalContext,
    out: &ModuleBuf,
    base: &Base,
    shards: &[Appendix],
    place: &[Vec<Place>],
    shifts: &[Shift],
    imports: &[Vec<u32>],
    maps: &[Maps],
) -> Result<Option<PendingMerge>, String> {
    let mut all_fns: Vec<GpuFnSpan> = Vec::new();
    let mut all_by_blk: Vec<GpuBlockSpan> = Vec::new();
    let mut all_fmap: Vec<u32> = Vec::new();
    let mut all_imap: Vec<u32> = Vec::new();
    let mut all_spots: Vec<GpuSpot> = Vec::new();
    let mut params: Vec<(usize, MergeParams)> = Vec::with_capacity(shards.len());

    let mut caps: Vec<u64> = Vec::with_capacity(shards.len() * 3);
    let mut total_steps: u64 = 0;

    for (s, sh) in shards.iter().enumerate() {
        let n_fns = sh.funcs.len();
        if n_fns == 0 {
            continue;
        }
        let ro_spots = maps[s].ro_spots();
        let data_spots = maps[s].data_spots();
        if n_fns > MAX_BSEARCH_LEN || ro_spots.len() > MAX_BSEARCH_LEN || data_spots.len() > MAX_BSEARCH_LEN {
            return Ok(None);
        }

        let fn_off = all_fns.len() as u32;
        let mut cum_ops = 0u32;
        let mut cum_blks = 0u32;
        let mut by_blk_tmp: Vec<GpuBlockSpan> = Vec::with_capacity(n_fns);
        for (rec, &(mf, new_op, new_block)) in sh.funcs.iter().zip(&place[s]) {
            all_fns.push(GpuFnSpan {
                cum_ops,
                src_op_lo: rec.ops.0,
                src_op_hi: rec.ops.1,
                dst_op_lo: new_op,
                cum_blks,
                src_blk_lo: rec.blocks.0,
                src_blk_hi: rec.blocks.1,
                dst_blk_lo: new_block,
                src_fid: rec.fid,
                dst_fid: mf,
                _pad0: 0,
                _pad1: 0,
            });
            cum_ops += rec.ops.1 - rec.ops.0;
            cum_blks += rec.blocks.1 - rec.blocks.0;
            if rec.blocks.1 > rec.blocks.0 {
                by_blk_tmp.push(GpuBlockSpan { src_lo: rec.blocks.0, src_hi: rec.blocks.1, dst_lo: new_block, _pad: 0 });
            }
        }
        by_blk_tmp.sort_unstable_by_key(|x| x.src_lo);
        let by_blk_off = all_by_blk.len() as u32;
        let by_blk_len = by_blk_tmp.len() as u32;
        all_by_blk.extend_from_slice(&by_blk_tmp);

        let fmap_off = all_fmap.len() as u32;
        let fmap_len = shifts[s].map.len() as u32;
        all_fmap.extend_from_slice(&shifts[s].map);

        let imp_off = all_imap.len() as u32;
        let imp_len = imports[s].len() as u32;
        all_imap.extend_from_slice(&imports[s]);

        let ro_off = all_spots.len() as u32;
        let ro_len = ro_spots.len() as u32;
        all_spots.extend(ro_spots.iter().map(|&(off, len, to)| GpuSpot { off, len, to, _pad: 0 }));

        let data_off = all_spots.len() as u32;
        let data_len = data_spots.len() as u32;
        all_spots.extend(data_spots.iter().map(|&(off, len, to)| GpuSpot { off, len, to, _pad: 0 }));

        let fn_steps = bsearch_steps(n_fns);
        let extra_steps = bsearch_steps(by_blk_tmp.len().max(ro_spots.len()).max(data_spots.len()));
        if cum_ops > 0 {
            let op_cap = fn_steps + extra_steps + 1;
            caps.push(op_cap);
            total_steps = total_steps.saturating_add(cum_ops as u64 * op_cap);
        }
        if cum_blks > 0 {
            let blk_cap = fn_steps + 1;
            caps.push(blk_cap);
            total_steps = total_steps.saturating_add(cum_blks as u64 * blk_cap);
        }
        caps.push(1);
        total_steps = total_steps.saturating_add(n_fns as u64);

        params.push((
            s,
            MergeParams {
                n_ops: cum_ops,
                n_blks: cum_blks,
                n_fns: n_fns as u32,
                fn_off,
                by_blk_off,
                by_blk_len,
                fmap_off,
                fmap_len,
                imp_off,
                imp_len,
                ro_off,
                ro_len,
                data_off,
                data_len,
                base_funcs: base.funcs as u32,
                base_blocks: base.blocks as u32,
                base_ro: base.rodata as u32,
                base_data: base.data as u32,
                ext_cap: EXT_CAP as u32,
                _pad: 0,
            },
        ));
    }

    if params.is_empty() {
        return Ok(None);
    }

    // Rule-0 check: refuse to commit if worst-case GPU time exceeds `safety::TARGET_MS` (fall back to CPU twin).
    let worst_ms = safety::buffer_ms(&caps, total_steps, 0, safety::STEP_NS);
    if safety::check_budget("concorde-lower/merge", worst_ms).is_err() {
        return Ok(None);
    }

    with_registered_ctx(ctx, |gpu| {
        let fns_buf = gpu.upload_slice(&all_fns)?;
        let by_blk_buf = gpu.upload_slice(&all_by_blk)?;
        let fmap_buf = gpu.upload_slice(&all_fmap)?;
        let imap_buf = gpu.upload_slice(&all_imap)?;
        let spots_buf = gpu.upload_slice(&all_spots)?;
        let ext_buf = gpu.alloc_zeroed::<u32>(EXT_CAP)?;
        let counters = gpu.alloc_zeroed::<u32>(4)?;

        let pso_ops = gpu.pipeline("lower_merge_ops");
        let pso_blks = gpu.pipeline("lower_merge_blocks");
        let pso_fns = gpu.pipeline("lower_merge_funcs");

        let batch = gpu.begin_batch()?;

        batch.bind_pipeline(pso_ops);
        batch.set_buffer(1, &fns_buf);
        batch.set_buffer(2, &by_blk_buf);
        batch.set_buffer(3, &fmap_buf);
        batch.set_buffer(4, &imap_buf);
        batch.set_buffer(5, &spots_buf);
        batch.set_buffer(6, &out.ops);
        batch.set_buffer(7, &ext_buf);
        batch.set_buffer(8, &counters);
        for &(s, p) in &params {
            if p.n_ops == 0 {
                continue;
            }
            batch.set_buffer(0, &shards[s].m.ops);
            batch.set_bytes(9, &p);
            batch.dispatch_threads(p.n_ops as usize, TG_SIZE);
        }

        batch.bind_pipeline(pso_blks);
        batch.set_buffer(1, &fns_buf);
        batch.set_buffer(2, &out.block_first_op);
        for &(s, p) in &params {
            if p.n_blks == 0 {
                continue;
            }
            batch.set_buffer(0, &shards[s].m.block_first_op);
            batch.set_bytes(3, &p);
            batch.dispatch_threads(p.n_blks as usize, TG_SIZE);
        }

        batch.bind_pipeline(pso_fns);
        batch.set_buffer(1, &fns_buf);
        batch.set_buffer(2, &out.func_first_op);
        for &(s, p) in &params {
            batch.set_buffer(0, &shards[s].m.func_first_op);
            batch.set_bytes(3, &p);
            batch.dispatch_threads(p.n_fns as usize, TG_SIZE);
        }

        let pending = batch.commit();
        Ok(Some(PendingMerge {
            batch: pending,
            _fns: fns_buf,
            _by_blk: by_blk_buf,
            _fmap: fmap_buf,
            _imap: imap_buf,
            _spots: spots_buf,
            ext_buf,
            counters,
        }))
    })
}
