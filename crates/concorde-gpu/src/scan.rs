//! Multi-level hardware-SIMD exclusive prefix sum over `u32` (up to 2^32 - 1 elements).
//!
//! 1024 elements per threadgroup, one level per factor 1024. Sums wrap modulo 2^32.

use crate::build::LibrarySpec;
use crate::context::{CommandBatch, GpuBuffer, MetalContext};
use crate::len::{Chain, Len, levels_for, need_len, plan_chain};
use crate::ops;

const SHADER: &str = include_str!("../shaders/scan_u32.metal");
const KERNELS: &[&str] = &["scan_u32_blocks", "scan_u32_add_offsets"];

const TG_SIZE: usize = 256;
const BLOCK_ITEMS: usize = 1024;

pub(crate) const SPEC: LibrarySpec<'static> =
    LibrarySpec { label: "concorde-gpu/scan_u32", sources: &[("scan_u32.metal", SHADER)], kernels: KERNELS };

/// Registers the scan kernels (and the `ops` kernels they depend on), lazily. Idempotent.
pub fn register(ctx: &mut MetalContext) -> Result<(), String> {
    ctx.declare_libraries(&[ops::SPEC, SPEC])
}

/// Handle to the total of one scan; the only state a caller keeps after encoding.
pub struct ScanU32 {
    total: GpuBuffer<u32>,
}

impl ScanU32 {
    /// Sum of all input elements. Valid only after the batch has completed.
    pub fn total(&self) -> u32 {
        self.total.as_slice()[0]
    }

    /// The buffer holding the total (element 0), for later kernels in the same batch.
    pub fn total_buffer(&self) -> &GpuBuffer<u32> {
        &self.total
    }
}

/// Encodes `output[i] = input[0] + .. + input[i-1]` for `i < n` and allocates a 1-element buffer for the total.
/// See `encode_scan_u32_total` for the contract.
pub fn encode_scan_u32<'a>(
    ctx: &MetalContext,
    batch: &CommandBatch,
    input: &GpuBuffer<u32>,
    output: &GpuBuffer<u32>,
    n: impl Into<Len<'a>>,
) -> Result<ScanU32, String> {
    let total = ctx.alloc_buffer::<u32>(1)?;
    encode_scan_u32_total(ctx, batch, input, output, &total, n)?;
    Ok(ScanU32 { total })
}

/// Encodes `output[i] = input[0] + .. + input[i-1]` for `i < n`, and `total[0] = input[0] + .. + input[n-1]`.
///
/// - `input` and `output` hold at least `n.capacity()` elements and **may alias** (in-place scan).
/// - `total` holds at least 1 element and must not alias `input` or `output`; it is written even when `n == 0`.
///   Later kernels in the batch may read it (e.g. as a `Len::device(total, ..)`); the CPU may read it after the
///   batch completed.
/// - Intermediate buffers are scratch leased from `batch`; nothing needs to be kept alive.
/// - Elements of `output` past `n` are not touched.
pub fn encode_scan_u32_total<'a>(
    ctx: &MetalContext,
    batch: &CommandBatch,
    input: &GpuBuffer<u32>,
    output: &GpuBuffer<u32>,
    total: &GpuBuffer<u32>,
    n: impl Into<Len<'a>>,
) -> Result<(), String> {
    let n = n.into();
    let cap = n.capacity();
    need_len("scan input", input, cap)?;
    need_len("scan output", output, cap)?;
    need_len("scan total", total, 1)?;
    if cap == 0 {
        return ops::encode_fill_u32(ctx, batch, total, 1usize, 0);
    }
    let levels = levels_for(cap, BLOCK_ITEMS);
    let chain = plan_chain(ctx, batch, n, BLOCK_ITEMS, levels, 0)?;
    // sums[l] holds the per-block totals of level l; level l + 1 scans it in place.
    let mut sums = Vec::with_capacity(levels - 1);
    for l in 0..levels - 1 {
        sums.push(ctx.scratch::<u32>(batch, chain.len(l + 1).capacity())?);
    }
    for l in 0..levels {
        let (data_in, data_out) = if l == 0 { (input, output) } else { (&*sums[l - 1], &*sums[l - 1]) };
        let block_sums = if l == levels - 1 { total } else { &sums[l] };
        encode_blocks(ctx, batch, &chain, l, data_in, data_out, block_sums);
    }
    for l in (0..levels - 1).rev() {
        let data = if l == 0 { output } else { &sums[l - 1] };
        encode_add_offsets(ctx, batch, &chain, l, data, &sums[l]);
    }
    Ok(())
}

fn encode_blocks(
    ctx: &MetalContext,
    batch: &CommandBatch,
    chain: &Chain,
    level: usize,
    input: &GpuBuffer<u32>,
    output: &GpuBuffer<u32>,
    block_sums: &GpuBuffer<u32>,
) {
    batch.bind_pipeline(ctx.pipeline("scan_u32_blocks"));
    batch.set_buffer(0, input);
    batch.set_buffer(1, output);
    batch.set_buffer(2, block_sums);
    chain.len(level).bind(batch, 3);
    chain.grid(level).dispatch(batch, TG_SIZE);
}

fn encode_add_offsets(
    ctx: &MetalContext,
    batch: &CommandBatch,
    chain: &Chain,
    level: usize,
    data: &GpuBuffer<u32>,
    block_offsets: &GpuBuffer<u32>,
) {
    batch.bind_pipeline(ctx.pipeline("scan_u32_add_offsets"));
    batch.set_buffer(0, data);
    batch.set_buffer(1, block_offsets);
    chain.len(level).bind(batch, 2);
    chain.grid(level).dispatch(batch, TG_SIZE);
}
