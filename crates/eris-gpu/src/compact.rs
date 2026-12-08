//! Stream compaction: keep the items whose flag is 1, preserving order.
//!
//! Flags are `u32` values that must be exactly 0 or 1 (other values give wrong offsets). The kept items' output
//! positions are the exclusive scan of the flags ("offsets"); the number kept is written to a `count` buffer that
//! later kernels can use as a `Len::device(count, capacity)` without a CPU readback.
//!
//! Two-step form (offsets reusable for several payloads):
//! `encode_compact_offsets` then `encode_compact_indices` and/or `encode_scatter_kept_u32`.
//! One-step form: `encode_select_indices`, `encode_select_u32`.

use crate::context::{CommandBatch, GpuBuffer, MetalContext};
use crate::len::{Len, need_len};
use crate::ops::{self, encode_elementwise};
use crate::scan::{self, encode_scan_u32_total};

/// Registers everything compaction needs (`ops` and `scan` kernels), lazily. Idempotent.
pub fn register(ctx: &mut MetalContext) -> Result<(), String> {
    ops::register(ctx)?;
    scan::register(ctx)
}

/// `offsets[i]` = number of kept items before `i` (exclusive scan of `flags`), `count[0]` = number kept.
///
/// `flags` and `offsets` hold `n.capacity()` elements, `count` at least 1; `count` is written even for `n == 0`.
/// `offsets` may alias `flags` (the flags are then overwritten, so later steps must not need them: use the
/// one-step functions or keep a copy). `count` must not alias either.
pub fn encode_compact_offsets<'a>(
    ctx: &MetalContext,
    batch: &CommandBatch,
    flags: &GpuBuffer<u32>,
    offsets: &GpuBuffer<u32>,
    count: &GpuBuffer<u32>,
    n: impl Into<Len<'a>>,
) -> Result<(), String> {
    encode_scan_u32_total(ctx, batch, flags, offsets, count, n)
}

/// `indices[offsets[i]] = i` for every `i < n` with `flags[i] == 1`: the ascending list of kept item indices.
///
/// `offsets` comes from `encode_compact_offsets` on the same `flags`. `indices` must hold as many elements as
/// there are kept items (`n.capacity()` always suffices); entries past the count are not touched. `indices` must
/// not alias `flags` or `offsets`.
pub fn encode_compact_indices<'a>(
    ctx: &MetalContext,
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

/// `dst[offsets[i]] = src[i]` for every `i < n` with `flags[i] == 1`: compacts a `u32` payload.
///
/// `offsets` comes from `encode_compact_offsets` on the same `flags`. `dst` needs room for the kept items; entries
/// past the count are not touched. `dst` must not alias `flags`, `offsets` or `src`.
pub fn encode_scatter_kept_u32<'a>(
    ctx: &MetalContext,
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

/// One-step: `indices[0..count]` = ascending indices of the flagged items; `count[0]` = how many.
///
/// `flags` is left unchanged. `indices` holds `n.capacity()` elements (entries past the count are not touched);
/// `count` holds at least 1 element. No aliasing among the three. Uses scratch for the offsets.
pub fn encode_select_indices<'a>(
    ctx: &MetalContext,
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

/// One-step: `dst[0..count]` = the `src` items whose flag is 1, in order; `count[0]` = how many.
///
/// `flags` and `src` are left unchanged. `dst` holds `n.capacity()` elements (entries past the count are not
/// touched). No aliasing among `flags`, `src`, `dst`, `count`. Uses scratch for the offsets.
pub fn encode_select_u32<'a>(
    ctx: &MetalContext,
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
