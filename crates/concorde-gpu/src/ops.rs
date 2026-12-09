//! Elementwise `u32` kernels: fill, iota, copy, gather, scatter (plus the dispatch planner kernel).
//!
//! Common contract for every `encode_*` function in this crate:
//!
//! - Nothing runs until the batch is committed. Buffers are retained by the command buffer, so dropping a
//!   `GpuBuffer` early is memory-safe, but results may only be read from the CPU after the batch completed.
//! - The item count `n` is `usize` or `Len` (see `len`). Every buffer must hold at least `n.capacity()` elements
//!   (checked, returns `Err`).
//! - Dispatches run in encode order, so a later primitive in the same batch sees all earlier results.
//! - Distinct buffer arguments must not alias unless the function says so.

use crate::build::LibrarySpec;
use crate::context::{CommandBatch, GpuBuffer, MetalContext};
use crate::len::{Len, need_len, plan_chain};

const SHADERS: &[(&str, &str)] =
    &[("ops.metal", include_str!("../shaders/ops.metal")), ("compact.metal", include_str!("../shaders/compact.metal"))];
const KERNELS: &[&str] = &[
    "ops_plan_chain",
    "ops_fill_u32",
    "ops_iota_u32",
    "ops_copy_u32",
    "ops_copy_u64",
    "ops_gather_u32",
    "ops_scatter_u32",
    "ops_compact_indices",
    "ops_scatter_kept_u32",
];
const TG_SIZE: usize = 256;

pub(crate) const SPEC: LibrarySpec<'static> =
    LibrarySpec { label: "concorde-gpu/ops", sources: SHADERS, kernels: KERNELS };

/// Registers the elementwise and compaction kernels with `ctx` (lazily: nothing compiles until first use or
/// `MetalContext::prewarm`). Idempotent.
pub fn register(ctx: &mut MetalContext) -> Result<(), String> {
    ctx.declare_libraries(&[SPEC])
}

/// Encodes one elementwise dispatch of `kernel` over `len` items: `bind` sets the kernel's buffers (the count is
/// bound by `bind` through `len.bind`).
pub(crate) fn encode_elementwise(
    ctx: &MetalContext,
    batch: &CommandBatch,
    len: Len<'_>,
    kernel: &str,
    bind: impl FnOnce(&CommandBatch),
) -> Result<(), String> {
    let chain = plan_chain(ctx, batch, len, TG_SIZE, 1, 0)?;
    batch.bind_pipeline(ctx.pipeline(kernel));
    bind(batch);
    chain.grid(0).dispatch(batch, TG_SIZE);
    Ok(())
}

/// `out[i] = value` for `i < n`.
///
/// `out` must hold `n.capacity()` elements; it is written, never read.
pub fn encode_fill_u32<'a>(
    ctx: &MetalContext,
    batch: &CommandBatch,
    out: &GpuBuffer<u32>,
    n: impl Into<Len<'a>>,
    value: u32,
) -> Result<(), String> {
    let n = n.into();
    need_len("fill out", out, n.capacity())?;
    encode_elementwise(ctx, batch, n, "ops_fill_u32", |b| {
        b.set_buffer(0, out);
        n.bind(b, 1);
        b.set_bytes(2, &value);
    })
}

/// `out[i] = start + i` (wrapping) for `i < n`.
///
/// `out` must hold `n.capacity()` elements; it is written, never read.
pub fn encode_iota_u32<'a>(
    ctx: &MetalContext,
    batch: &CommandBatch,
    out: &GpuBuffer<u32>,
    n: impl Into<Len<'a>>,
    start: u32,
) -> Result<(), String> {
    let n = n.into();
    need_len("iota out", out, n.capacity())?;
    encode_elementwise(ctx, batch, n, "ops_iota_u32", |b| {
        b.set_buffer(0, out);
        n.bind(b, 1);
        b.set_bytes(2, &start);
    })
}

/// `dst[i] = src[i]` for `i < n`. `src` and `dst` must not partially overlap; passing the same buffer is allowed
/// (a no-op copy).
pub fn encode_copy_u32<'a>(
    ctx: &MetalContext,
    batch: &CommandBatch,
    src: &GpuBuffer<u32>,
    dst: &GpuBuffer<u32>,
    n: impl Into<Len<'a>>,
) -> Result<(), String> {
    let n = n.into();
    need_len("copy src", src, n.capacity())?;
    need_len("copy dst", dst, n.capacity())?;
    encode_elementwise(ctx, batch, n, "ops_copy_u32", |b| {
        b.set_buffer(0, src);
        b.set_buffer(1, dst);
        n.bind(b, 2);
    })
}

/// `dst[i] = src[i]` for `i < n`, for `u64` elements. Same contract as `encode_copy_u32`.
pub fn encode_copy_u64<'a>(
    ctx: &MetalContext,
    batch: &CommandBatch,
    src: &GpuBuffer<u64>,
    dst: &GpuBuffer<u64>,
    n: impl Into<Len<'a>>,
) -> Result<(), String> {
    let n = n.into();
    need_len("copy src", src, n.capacity())?;
    need_len("copy dst", dst, n.capacity())?;
    encode_elementwise(ctx, batch, n, "ops_copy_u64", |b| {
        b.set_buffer(0, src);
        b.set_buffer(1, dst);
        n.bind(b, 2);
    })
}

/// `dst[i] = src[indices[i]]` for `i < n`.
///
/// Precondition (not checked on the GPU): every `indices[i] < src.len()`. `dst` must not alias `src` or
/// `indices`. Duplicate indices are fine.
pub fn encode_gather_u32<'a>(
    ctx: &MetalContext,
    batch: &CommandBatch,
    src: &GpuBuffer<u32>,
    indices: &GpuBuffer<u32>,
    dst: &GpuBuffer<u32>,
    n: impl Into<Len<'a>>,
) -> Result<(), String> {
    let n = n.into();
    need_len("gather indices", indices, n.capacity())?;
    need_len("gather dst", dst, n.capacity())?;
    encode_elementwise(ctx, batch, n, "ops_gather_u32", |b| {
        b.set_buffer(0, src);
        b.set_buffer(1, indices);
        b.set_buffer(2, dst);
        n.bind(b, 3);
    })
}

/// `dst[indices[i]] = src[i]` for `i < n`.
///
/// Preconditions (not checked on the GPU): every `indices[i] < dst.len()`, and the indices are distinct. If two
/// indices collide the surviving value is unspecified and varies between runs (non-deterministic). `dst` must not
/// alias `src` or `indices`. Elements of `dst` that no index targets are left unchanged.
pub fn encode_scatter_u32<'a>(
    ctx: &MetalContext,
    batch: &CommandBatch,
    src: &GpuBuffer<u32>,
    indices: &GpuBuffer<u32>,
    dst: &GpuBuffer<u32>,
    n: impl Into<Len<'a>>,
) -> Result<(), String> {
    let n = n.into();
    need_len("scatter src", src, n.capacity())?;
    need_len("scatter indices", indices, n.capacity())?;
    encode_elementwise(ctx, batch, n, "ops_scatter_u32", |b| {
        b.set_buffer(0, src);
        b.set_buffer(1, indices);
        b.set_buffer(2, dst);
        n.bind(b, 3);
    })
}
