//! Stream compaction: keep the items whose flag is nonzero, preserving order. Mirrors `concorde-gpu::compact`.

use crate::buffer::GpuBuffer;
use crate::context::{CommandBatch, WebGpuContext};
use crate::len::{Len, need_len};
use crate::ops::encode_elementwise;
use crate::scan::encode_scan_u32_total;

/// `offsets[i]` = number of kept items before `i`; `count[0]` = number kept.
pub fn encode_compact_offsets<'a>(
    ctx: &WebGpuContext,
    batch: &CommandBatch,
    flags: &GpuBuffer<u32>,
    offsets: &GpuBuffer<u32>,
    count: &GpuBuffer<u32>,
    n: impl Into<Len<'a>>,
) -> Result<(), String> {
    encode_scan_u32_total(ctx, batch, flags, offsets, count, n)
}

/// `indices[offsets[i]] = i` for every `i < n` with `flags[i] != 0`.
pub fn encode_compact_indices<'a>(
    ctx: &WebGpuContext,
    batch: &CommandBatch,
    flags: &GpuBuffer<u32>,
    offsets: &GpuBuffer<u32>,
    indices: &GpuBuffer<u32>,
    n: impl Into<Len<'a>>,
) -> Result<(), String> {
    let n = n.into();
    need_len("compact flags", flags, n.capacity())?;
    need_len("compact offsets", offsets, n.capacity())?;
    encode_elementwise(ctx, batch, n, "ops_compact_indices", |b| {
        b.set_buffer(0, flags);
        b.set_buffer(1, offsets);
        b.set_buffer(2, indices);
        n.bind(b, 3);
    })
}

/// `dst[offsets[i]] = src[i]` for every `i < n` with `flags[i] != 0`.
pub fn encode_scatter_kept_u32<'a>(
    ctx: &WebGpuContext,
    batch: &CommandBatch,
    flags: &GpuBuffer<u32>,
    offsets: &GpuBuffer<u32>,
    src: &GpuBuffer<u32>,
    dst: &GpuBuffer<u32>,
    n: impl Into<Len<'a>>,
) -> Result<(), String> {
    let n = n.into();
    need_len("scatter_kept flags", flags, n.capacity())?;
    need_len("scatter_kept offsets", offsets, n.capacity())?;
    need_len("scatter_kept src", src, n.capacity())?;
    encode_elementwise(ctx, batch, n, "ops_scatter_kept_u32", |b| {
        b.set_buffer(0, flags);
        b.set_buffer(1, offsets);
        b.set_buffer(2, src);
        b.set_buffer(3, dst);
        n.bind(b, 4);
    })
}

/// One-step: `indices[0..count]` = ascending indices of flagged items; `count[0]` = how many.
pub fn encode_select_indices<'a>(
    ctx: &WebGpuContext,
    batch: &CommandBatch,
    flags: &GpuBuffer<u32>,
    indices: &GpuBuffer<u32>,
    count: &GpuBuffer<u32>,
    n: impl Into<Len<'a>>,
) -> Result<(), String> {
    let n = n.into();
    let offsets = ctx.scratch::<u32>(batch, n.capacity())?;
    encode_compact_offsets(ctx, batch, flags, &offsets, count, n)?;
    encode_compact_indices(ctx, batch, flags, &offsets, indices, n)
}

/// One-step: `dst[0..count]` = the `src` items whose flag is nonzero, in order; `count[0]` = how many.
pub fn encode_select_u32<'a>(
    ctx: &WebGpuContext,
    batch: &CommandBatch,
    flags: &GpuBuffer<u32>,
    src: &GpuBuffer<u32>,
    dst: &GpuBuffer<u32>,
    count: &GpuBuffer<u32>,
    n: impl Into<Len<'a>>,
) -> Result<(), String> {
    let n = n.into();
    let offsets = ctx.scratch::<u32>(batch, n.capacity())?;
    encode_compact_offsets(ctx, batch, flags, &offsets, count, n)?;
    encode_scatter_kept_u32(ctx, batch, flags, &offsets, src, dst, n)
}
