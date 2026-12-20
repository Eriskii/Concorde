//! Stable LSD radix sort over (key, u32 value) pairs with u32 or u64 keys. Mirrors `concorde-gpu::radix`.

use crate::buffer::GpuBuffer;
use crate::context::{CommandBatch, WebGpuContext};
use crate::len::{Len, need_len, plan_chain};
use crate::ops::{self, encode_elementwise};
use crate::scan::encode_scan_u32_total;

const TG_SIZE: usize = 256;
/// Matches TILE_ITEMS in the WGSL radix kernels.
const TILE_ITEMS: usize = 2048;

/// `(passes, digit_bits)` for `key_bits > 0`: an even number of passes of equal width.
fn plan(key_bits: u32) -> (u32, u32) {
    let mut passes = key_bits.div_ceil(8);
    if passes % 2 == 1 {
        passes += 1;
    }
    (passes, key_bits.div_ceil(passes))
}

struct Variant {
    hist: &'static str,
    scatter: &'static str,
    copy: &'static str,
    max_bits: u32,
}

const U32: Variant =
    Variant { hist: "radix_hist_u32", scatter: "radix_scatter_u32", copy: "ops_copy_u32", max_bits: 32 };
const U64: Variant =
    Variant { hist: "radix_hist_u64", scatter: "radix_scatter_u64", copy: "ops_copy_u64", max_bits: 64 };

fn encode_copy_pairs<K: Copy>(
    ctx: &WebGpuContext,
    batch: &CommandBatch,
    v: &Variant,
    input: (&GpuBuffer<K>, &GpuBuffer<u32>),
    output: (&GpuBuffer<K>, &GpuBuffer<u32>),
    n: Len<'_>,
) -> Result<(), String> {
    encode_elementwise(ctx, batch, n, v.copy, |b| {
        b.set_buffer(0, input.0);
        b.set_buffer(1, output.0);
        n.bind(b, 2);
    })?;
    ops::encode_copy_u32(ctx, batch, input.1, output.1, n)
}

pub fn encode_radix_sort_u32<'a>(
    ctx: &WebGpuContext,
    batch: &CommandBatch,
    keys: &GpuBuffer<u32>,
    values: &GpuBuffer<u32>,
    n: impl Into<Len<'a>>,
    key_bits: u32,
) -> Result<(), String> {
    encode_sort(ctx, batch, &U32, (keys, values), (keys, values), n.into(), key_bits)
}

pub fn encode_radix_sort_u64<'a>(
    ctx: &WebGpuContext,
    batch: &CommandBatch,
    keys: &GpuBuffer<u64>,
    values: &GpuBuffer<u32>,
    n: impl Into<Len<'a>>,
    key_bits: u32,
) -> Result<(), String> {
    encode_sort(ctx, batch, &U64, (keys, values), (keys, values), n.into(), key_bits)
}

pub fn encode_radix_sort_u32_to<'a>(
    ctx: &WebGpuContext,
    batch: &CommandBatch,
    input: (&GpuBuffer<u32>, &GpuBuffer<u32>),
    output: (&GpuBuffer<u32>, &GpuBuffer<u32>),
    n: impl Into<Len<'a>>,
    key_bits: u32,
) -> Result<(), String> {
    encode_sort(ctx, batch, &U32, input, output, n.into(), key_bits)
}

pub fn encode_radix_sort_u64_to<'a>(
    ctx: &WebGpuContext,
    batch: &CommandBatch,
    input: (&GpuBuffer<u64>, &GpuBuffer<u32>),
    output: (&GpuBuffer<u64>, &GpuBuffer<u32>),
    n: impl Into<Len<'a>>,
    key_bits: u32,
) -> Result<(), String> {
    encode_sort(ctx, batch, &U64, input, output, n.into(), key_bits)
}

fn encode_sort<K: Copy>(
    ctx: &WebGpuContext,
    batch: &CommandBatch,
    v: &Variant,
    input: (&GpuBuffer<K>, &GpuBuffer<u32>),
    output: (&GpuBuffer<K>, &GpuBuffer<u32>),
    n: Len<'_>,
    key_bits: u32,
) -> Result<(), String> {
    if key_bits > v.max_bits {
        return Err(format!("radix sort: key_bits {key_bits} exceeds {}", v.max_bits));
    }
    let cap = n.capacity();
    need_len("radix input keys", input.0, cap)?;
    need_len("radix input values", input.1, cap)?;
    need_len("radix output keys", output.0, cap)?;
    need_len("radix output values", output.1, cap)?;
    if key_bits == 0 || cap <= 1 {
        n.validate()?;
        if !input.0.same_buffer(output.0) {
            encode_copy_pairs(ctx, batch, v, input, output, n)?;
        }
        return Ok(());
    }
    let (passes, width) = plan(key_bits);
    let bins = 1usize << width;
    let chain = plan_chain(ctx, batch, n, TILE_ITEMS, 1, bins)?;
    let hist = ctx.scratch::<u32>(batch, cap.div_ceil(TILE_ITEMS) * bins)?;
    let total = ctx.scratch::<u32>(batch, 1)?;
    let tmp_keys = ctx.scratch::<K>(batch, cap)?;
    let tmp_vals = ctx.scratch::<u32>(batch, cap)?;
    for pass in 0..passes {
        let (ki, vi, ko, vo): (&GpuBuffer<K>, &GpuBuffer<u32>, &GpuBuffer<K>, &GpuBuffer<u32>) = match pass {
            0 => (input.0, input.1, &tmp_keys, &tmp_vals),
            p if p % 2 == 1 => (&tmp_keys, &tmp_vals, output.0, output.1),
            _ => (output.0, output.1, &tmp_keys, &tmp_vals),
        };
        let pass_info = [pass * width, width];
        batch.bind_pipeline(ctx.pipeline(v.hist)?);
        batch.set_buffer(0, ki);
        batch.set_buffer(1, &hist);
        n.bind(batch, 2);
        batch.set_bytes(3, &pass_info);
        chain.grid(0).dispatch(batch, TG_SIZE)?;

        encode_scan_u32_total(ctx, batch, &hist, &hist, &total, chain.aux_len(0))?;

        batch.bind_pipeline(ctx.pipeline(v.scatter)?);
        batch.set_buffer(0, ki);
        batch.set_buffer(1, vi);
        batch.set_buffer(2, ko);
        batch.set_buffer(3, vo);
        batch.set_buffer(4, &hist);
        n.bind(batch, 5);
        batch.set_bytes(6, &pass_info);
        chain.grid(0).dispatch(batch, TG_SIZE)?;
    }
    Ok(())
}
