//! Elementwise kernels: fill, iota, copy, gather, scatter. Mirrors `concorde-gpu::ops`.

use crate::buffer::GpuBuffer;
use crate::context::{CommandBatch, WebGpuContext};
use crate::len::{Len, need_len, plan_chain};

const TG_SIZE: usize = 256;

/// Encodes one elementwise dispatch of `kernel` over `len`.
pub(crate) fn encode_elementwise(
    ctx: &WebGpuContext,
    batch: &CommandBatch,
    len: Len<'_>,
    kernel: &'static str,
    bind: impl FnOnce(&CommandBatch),
) -> Result<(), String> {
    let chain = plan_chain(ctx, batch, len, TG_SIZE, 1, 0)?;
    let pso = ctx.pipeline(kernel)?;
    batch.bind_pipeline(pso);
    bind(batch);
    chain.grid(0).dispatch(batch, TG_SIZE)
}

/// `out[i] = value` for `i < n`.
pub fn encode_fill_u32<'a>(
    ctx: &WebGpuContext,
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
pub fn encode_iota_u32<'a>(
    ctx: &WebGpuContext,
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

/// `dst[i] = src[i]` for `i < n`. Passing the same buffer is a no-op.
pub fn encode_copy_u32<'a>(
    ctx: &WebGpuContext,
    batch: &CommandBatch,
    src: &GpuBuffer<u32>,
    dst: &GpuBuffer<u32>,
    n: impl Into<Len<'a>>,
) -> Result<(), String> {
    let n = n.into();
    need_len("copy src", src, n.capacity())?;
    need_len("copy dst", dst, n.capacity())?;
    if src.same_buffer(dst) {
        return Ok(());
    }
    encode_elementwise(ctx, batch, n, "ops_copy_u32", |b| {
        b.set_buffer(0, src);
        b.set_buffer(1, dst);
        n.bind(b, 2);
    })
}

/// `dst[i] = src[indices[i]]` for `i < n`.
pub fn encode_gather_u32<'a>(
    ctx: &WebGpuContext,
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
pub fn encode_scatter_u32<'a>(
    ctx: &WebGpuContext,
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

/// `dst[i] = src[i]` for `i < n` over `u64` elements (WGSL sees them as `vec2<u32>` pairs).
pub fn encode_copy_u64<'a>(
    ctx: &WebGpuContext,
    batch: &CommandBatch,
    src: &GpuBuffer<u64>,
    dst: &GpuBuffer<u64>,
    n: impl Into<Len<'a>>,
) -> Result<(), String> {
    let n = n.into();
    need_len("copy_u64 src", src, n.capacity())?;
    need_len("copy_u64 dst", dst, n.capacity())?;
    if src.same_buffer(dst) {
        return Ok(());
    }
    encode_elementwise(ctx, batch, n, "ops_copy_u64", |b| {
        b.set_buffer(0, src);
        b.set_buffer(1, dst);
        n.bind(b, 2);
    })
}
