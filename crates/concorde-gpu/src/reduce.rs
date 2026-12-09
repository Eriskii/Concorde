//! `u32` reductions: sum (wrapping), max, min.

use crate::build::LibrarySpec;
use crate::context::{CommandBatch, GpuBuffer, MetalContext};
use crate::len::{Len, levels_for, need_len, plan_chain};
use crate::ops;

const SHADER: &str = include_str!("../shaders/reduce_u32.metal");
const KERNELS: &[&str] = &["reduce_sum_u32", "reduce_max_u32", "reduce_min_u32"];
const TG_SIZE: usize = 256;
const TILE_ITEMS: usize = 4096;

pub(crate) const SPEC: LibrarySpec<'static> =
    LibrarySpec { label: "concorde-gpu/reduce_u32", sources: &[("reduce_u32.metal", SHADER)], kernels: KERNELS };

/// Registers the reduction kernels (and the `ops` kernels they depend on), lazily. Idempotent.
pub fn register(ctx: &mut MetalContext) -> Result<(), String> {
    ctx.declare_libraries(&[ops::SPEC, SPEC])
}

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
    /// Result of reducing zero items.
    pub fn identity(self) -> u32 {
        match self {
            ReduceOp::Sum | ReduceOp::Max => 0,
            ReduceOp::Min => u32::MAX,
        }
    }

    fn kernel(self) -> &'static str {
        match self {
            ReduceOp::Sum => KERNELS[0],
            ReduceOp::Max => KERNELS[1],
            ReduceOp::Min => KERNELS[2],
        }
    }
}

/// `out[0] = op(input[0], .., input[n-1])`; for `n == 0` the operator's identity.
///
/// `input` holds `n.capacity()` elements; `out` holds at least 1 element and must not alias `input`. `out` is
/// written even for `n == 0` and can feed later kernels in the batch. The result is deterministic (integer
/// reductions are order-independent). Intermediate partials are scratch leased from `batch`.
pub fn encode_reduce_u32<'a>(
    ctx: &MetalContext,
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
        batch.bind_pipeline(ctx.pipeline(op.kernel()));
        batch.set_buffer(0, src);
        batch.set_buffer(1, dst);
        chain.len(l).bind(batch, 2);
        chain.grid(l).dispatch(batch, TG_SIZE);
    }
    Ok(())
}
