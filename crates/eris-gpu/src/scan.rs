//! Multi-level hardware-SIMD exclusive prefix sum over `u32` (up to 1B elements).

use crate::context::{CommandBatch, GpuBuffer, MetalContext};

const SHADER: &str = include_str!("../shaders/scan_u32.metal");
const KERNELS: &[&str] = &["scan_u32_blocks", "scan_u32_add_offsets"];

const TG_SIZE: usize = 256;
const BLOCK_ITEMS: usize = 1024;

/// Compiles the scan kernels into `ctx`. Idempotent.
pub fn register(ctx: &mut MetalContext) -> Result<(), String> {
    if ctx.has_pipeline(KERNELS[0]) {
        return Ok(());
    }
    ctx.add_library("eris-gpu/scan_u32", &[("scan_u32.metal", SHADER)], KERNELS)
}

/// Intermediate buffers of one scan; keep alive until the batch completes.
pub struct ScanU32 {
    levels: Vec<GpuBuffer<u32>>,
}

impl ScanU32 {
    /// Sum of all input elements. Valid only after the batch has completed.
    pub fn total(&self) -> u32 {
        self.levels.last().map_or(0, |top| top.as_slice()[0])
    }
}

/// Encodes `output[i] = input[0] + .. + input[i-1]` for `i < n`. `input` and `output` may alias.
pub fn encode_scan_u32(
    ctx: &MetalContext,
    batch: &CommandBatch,
    input: &GpuBuffer<u32>,
    output: &GpuBuffer<u32>,
    n: usize,
) -> Result<ScanU32, String> {
    let mut levels = Vec::new();
    if n == 0 {
        return Ok(ScanU32 { levels });
    }
    let groups = n.div_ceil(BLOCK_ITEMS);
    let block_sums = ctx.alloc_buffer::<u32>(groups)?;
    encode_blocks(ctx, batch, input, output, &block_sums, n);
    if groups > 1 {
        let block_offsets = ctx.alloc_buffer::<u32>(groups)?;
        let inner = encode_scan_u32(ctx, batch, &block_sums, &block_offsets, groups)?;
        encode_add_offsets(ctx, batch, output, &block_offsets, n);
        levels.push(block_sums);
        levels.push(block_offsets);
        levels.extend(inner.levels);
    } else {
        levels.push(block_sums);
    }
    Ok(ScanU32 { levels })
}

fn encode_blocks(
    ctx: &MetalContext,
    batch: &CommandBatch,
    input: &GpuBuffer<u32>,
    output: &GpuBuffer<u32>,
    block_sums: &GpuBuffer<u32>,
    n: usize,
) {
    batch.bind_pipeline(ctx.pipeline("scan_u32_blocks"));
    batch.set_buffer(0, input);
    batch.set_buffer(1, output);
    batch.set_buffer(2, block_sums);
    batch.set_bytes(3, &(n as u32));
    batch.dispatch_threadgroups(n.div_ceil(BLOCK_ITEMS), TG_SIZE);
}

fn encode_add_offsets(
    ctx: &MetalContext,
    batch: &CommandBatch,
    data: &GpuBuffer<u32>,
    block_offsets: &GpuBuffer<u32>,
    n: usize,
) {
    batch.bind_pipeline(ctx.pipeline("scan_u32_add_offsets"));
    batch.set_buffer(0, data);
    batch.set_buffer(1, block_offsets);
    batch.set_bytes(2, &(n as u32));
    batch.dispatch_threadgroups(n.div_ceil(BLOCK_ITEMS), TG_SIZE);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(n: usize) {
        let mut ctx = MetalContext::empty().unwrap();
        register(&mut ctx).unwrap();
        let input: Vec<u32> = (0..n as u32).map(|i| i.wrapping_mul(2654435761) % 7).collect();
        let in_buf = ctx.upload_slice(&input).unwrap();
        let out_buf = ctx.alloc_zeroed::<u32>(n).unwrap();
        let batch = ctx.begin_batch().unwrap();
        let scan = encode_scan_u32(&ctx, &batch, &in_buf, &out_buf, n).unwrap();
        batch.commit_and_wait().unwrap();
        let mut acc = 0u32;
        for (i, &got) in out_buf.as_slice().iter().enumerate() {
            assert_eq!(got, acc, "n={n} i={i}");
            acc += input[i];
        }
        assert_eq!(scan.total(), acc, "n={n} total");
    }

    #[test]
    fn scan_matches_cpu_across_level_boundaries() {
        for n in [1, 5, 1023, 1024, 1025, 4096, 1024 * 1024 + 7, 3 * 1024 * 1024] {
            check(n);
        }
    }
}
