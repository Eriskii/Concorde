//! `u32` reductions: sum (wrapping), max, min. Mirrors `concorde-gpu::reduce`.

use crate::buffer::GpuBuffer;
use crate::context::{CommandBatch, WebGpuContext};
use crate::len::{Len, levels_for, need_len, plan_chain};
use crate::ops;

const TG_SIZE: usize = 256;
const TILE_ITEMS: usize = 4096;

/// The reduction operator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReduceOp {
    /// Sum modulo 2^32. Identity 0.
    Sum,
    /// Maximum. Identity 0.
    Max,
    /// Minimum. Identity `u32::MAX`.
    Min,
}

impl ReduceOp {
    pub fn identity(self) -> u32 {
        match self {
            ReduceOp::Sum | ReduceOp::Max => 0,
            ReduceOp::Min => u32::MAX,
        }
    }

    fn kernel(self) -> &'static str {
        match self {
            ReduceOp::Sum => "reduce_sum_u32",
            ReduceOp::Max => "reduce_max_u32",
            ReduceOp::Min => "reduce_min_u32",
        }
    }
}

/// `out[0] = op(input[0], .., input[n-1])`; for `n == 0` the operator's identity.
pub fn encode_reduce_u32<'a>(
    ctx: &WebGpuContext,
    batch: &CommandBatch,
    op: ReduceOp,
    input: &GpuBuffer<u32>,
    out: &GpuBuffer<u32>,
    n: impl Into<Len<'a>>,
) -> Result<(), String> {
    let n = n.into();
    let cap = n.capacity();
    need_len("reduce input", input, cap)?;
    need_len("reduce out", out, 1)?;
    if cap == 0 {
        return ops::encode_fill_u32(ctx, batch, out, 1usize, op.identity());
    }
    let levels = levels_for(cap, TILE_ITEMS);
    let chain = plan_chain(ctx, batch, n, TILE_ITEMS, levels, 0)?;
    let mut partials = Vec::with_capacity(levels - 1);
    for l in 0..levels - 1 {
        partials.push(ctx.scratch::<u32>(batch, chain.len(l + 1).capacity())?);
    }
    for l in 0..levels {
        let src = if l == 0 { input } else { &partials[l - 1] };
        let dst = if l == levels - 1 { out } else { &partials[l] };
        batch.bind_pipeline(ctx.pipeline(op.kernel())?);
        batch.set_buffer(0, src);
        batch.set_buffer(1, dst);
        chain.len(l).bind(batch, 2);
        chain.grid(l).dispatch(batch, TG_SIZE)?;
    }
    Ok(())
}
