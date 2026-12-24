//! Multi-level exclusive prefix sum over `u32` (1024 elements per workgroup, one level per factor 1024).

use crate::buffer::GpuBuffer;
use crate::context::{CommandBatch, WebGpuContext};
use crate::len::{Chain, Len, levels_for, need_len, plan_chain};
use crate::ops;

const TG_SIZE: usize = 256;
const BLOCK_ITEMS: usize = 1024;

/// Handle to the total of one scan.
pub struct ScanU32 {
    total: GpuBuffer<u32>,
}

impl ScanU32 {
    /// Sum of all input elements. Valid only after the batch has completed.
    pub fn total(&self, ctx: &WebGpuContext) -> Result<u32, String> {
        Ok(ctx.read_buffer(&self.total)?[0])
    }

    /// The buffer holding the total, for later kernels in the same batch.
    pub fn total_buffer(&self) -> &GpuBuffer<u32> {
        &self.total
    }
}

/// Encodes `output[i] = input[0] + .. + input[i-1]` for `i < n`, allocating a 1-element total buffer.
pub fn encode_scan_u32<'a>(
    ctx: &WebGpuContext,
    batch: &CommandBatch,
    input: &GpuBuffer<u32>,
    output: &GpuBuffer<u32>,
    n: impl Into<Len<'a>>,
) -> Result<ScanU32, String> {
    let total = ctx.alloc_buffer::<u32>(1)?;
    encode_scan_u32_total(ctx, batch, input, output, &total, n)?;
    Ok(ScanU32 { total })
}

/// Encodes an exclusive prefix sum over `n` elements and writes the total to `total[0]`.
/// `input` and `output` may alias (in-place scan).
pub fn encode_scan_u32_total<'a>(
    ctx: &WebGpuContext,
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
    let mut sums = Vec::with_capacity(levels - 1);
    for l in 0..levels - 1 {
        sums.push(ctx.scratch::<u32>(batch, chain.len(l + 1).capacity())?);
    }
    for l in 0..levels {
        let (data_in, data_out) = if l == 0 { (input, output) } else { (&sums[l - 1], &sums[l - 1]) };
        let block_sums = if l == levels - 1 { total } else { &sums[l] };
        encode_blocks(ctx, batch, &chain, l, data_in, data_out, block_sums)?;
    }
    for l in (0..levels - 1).rev() {
        let data = if l == 0 { output } else { &sums[l - 1] };
        encode_add_offsets(ctx, batch, &chain, l, data, &sums[l])?;
    }
    Ok(())
}

fn encode_blocks(
    ctx: &WebGpuContext,
    batch: &CommandBatch,
    chain: &Chain,
    level: usize,
    input: &GpuBuffer<u32>,
    output: &GpuBuffer<u32>,
    block_sums: &GpuBuffer<u32>,
) -> Result<(), String> {
    if input.same_buffer(output) {
        batch.bind_pipeline(ctx.pipeline("scan_u32_blocks_inplace")?);
        batch.set_buffer(0, output);
        batch.set_buffer(1, block_sums);
        chain.len(level).bind(batch, 2);
    } else {
        batch.bind_pipeline(ctx.pipeline("scan_u32_blocks")?);
        batch.set_buffer(0, input);
        batch.set_buffer(1, output);
        batch.set_buffer(2, block_sums);
        chain.len(level).bind(batch, 3);
    }
    chain.grid(level).dispatch(batch, TG_SIZE)
}

fn encode_add_offsets(
    ctx: &WebGpuContext,
    batch: &CommandBatch,
    chain: &Chain,
    level: usize,
    data: &GpuBuffer<u32>,
    block_offsets: &GpuBuffer<u32>,
) -> Result<(), String> {
    batch.bind_pipeline(ctx.pipeline("scan_u32_add_offsets")?);
    batch.set_buffer(0, data);
    batch.set_buffer(1, block_offsets);
    chain.len(level).bind(batch, 2);
    chain.grid(level).dispatch(batch, TG_SIZE)
}
