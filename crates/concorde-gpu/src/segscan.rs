//! Segmented exclusive prefix sum over `u32` with head flags.

use crate::build::LibrarySpec;
use crate::context::{CommandBatch, GpuBuffer, MetalContext};
use crate::len::{Len, levels_for, need_len, plan_chain};
use crate::ops;

const SHADER: &str = include_str!("../shaders/segscan_u32.metal");
const KERNELS: &[&str] = &["segscan_u32_blocks", "segscan_u32_add_carry"];
const TG_SIZE: usize = 256;
const BLOCK_ITEMS: usize = 1024;

pub(crate) const SPEC: LibrarySpec<'static> =
    LibrarySpec { label: "concorde-gpu/segscan_u32", sources: &[("segscan_u32.metal", SHADER)], kernels: KERNELS };

/// Registers the segmented-scan kernels (and the `ops` kernels they depend on), lazily. Idempotent.
pub fn register(ctx: &mut MetalContext) -> Result<(), String> {
    ctx.declare_libraries(&[ops::SPEC, SPEC])
}

/// Segmented exclusive scan: `output[i] = sum of values[j]` for `j` from the start of `i`'s segment up to `i - 1`
/// (wrapping modulo 2^32). A segment starts at every `i < n` with `head_flags[i] != 0`, and always at index 0
/// (whether or not `head_flags[0]` is set). So the first element of every segment gets 0.
///
/// - `values`, `head_flags`, `output` hold at least `n.capacity()` elements.
/// - `output` may alias `values` (in-place). `head_flags` must not alias `output`.
/// - Flags are tested for `!= 0`, so any non-zero value marks a head.
/// - Elements of `output` past `n` are not touched. The result is deterministic.
/// - Intermediate buffers are scratch leased from `batch`.
pub fn encode_segmented_scan_u32<'a>(
    ctx: &MetalContext,
    batch: &CommandBatch,
    values: &GpuBuffer<u32>,
    head_flags: &GpuBuffer<u32>,
    output: &GpuBuffer<u32>,
    n: impl Into<Len<'a>>,
) -> Result<(), String> {
    let n = n.into();
    let cap = n.capacity();
    need_len("segscan values", values, cap)?;
    need_len("segscan head_flags", head_flags, cap)?;
    need_len("segscan output", output, cap)?;
    if cap == 0 {
        return Ok(());
    }
    let levels = levels_for(cap, BLOCK_ITEMS);
    let chain = plan_chain(ctx, batch, n, BLOCK_ITEMS, levels, 0)?;
    // Per level: block aggregate sums, aggregate head flags, block-local first head index.
    let (mut sums, mut flags, mut first) = (Vec::new(), Vec::new(), Vec::new());
    for l in 0..levels {
        let groups = chain.len(l).capacity().div_ceil(BLOCK_ITEMS);
        sums.push(ctx.scratch::<u32>(batch, groups)?);
        flags.push(ctx.scratch::<u32>(batch, groups)?);
        first.push(ctx.scratch::<u32>(batch, groups)?);
    }
    for l in 0..levels {
        let (v, f, o) =
            if l == 0 { (values, head_flags, output) } else { (&*sums[l - 1], &*flags[l - 1], &*sums[l - 1]) };
        batch.bind_pipeline(ctx.pipeline("segscan_u32_blocks"));
        batch.set_buffer(0, v);
        batch.set_buffer(1, f);
        batch.set_buffer(2, o);
        batch.set_buffer(3, &sums[l]);
        batch.set_buffer(4, &flags[l]);
        batch.set_buffer(5, &first[l]);
        chain.len(l).bind(batch, 6);
        batch.set_bytes(7, &(u32::from(l > 0)));
        chain.grid(l).dispatch(batch, TG_SIZE);
    }
    for l in (0..levels - 1).rev() {
        let data = if l == 0 { output } else { &sums[l - 1] };
        batch.bind_pipeline(ctx.pipeline("segscan_u32_add_carry"));
        batch.set_buffer(0, data);
        batch.set_buffer(1, &sums[l]);
        batch.set_buffer(2, &first[l]);
        chain.len(l).bind(batch, 3);
        chain.grid(l).dispatch(batch, TG_SIZE);
    }
    Ok(())
}
