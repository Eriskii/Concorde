//! Stable LSD radix sort of (key, `u32` value) pairs, with `u32` or `u64` keys.
//!
//! Each pass sorts by a digit of up to 8 bits: a per-tile histogram kernel, the shared exclusive scan over the
//! digit-major histogram, and a scatter kernel that ranks items inside their tile (see `shaders/radix.metal`).
//! Equal keys keep their input order, so the result is deterministic and later stages can rely on it for grouping.
//!
//! Only the low `key_bits` bits of each key are compared (higher bits are ignored, not sorted on). The number of
//! passes is `ceil(key_bits / 8)` rounded up to an even number, with the bits spread evenly over the passes, so
//! the data always ends in the output buffers without a copy. Fewer `key_bits` means fewer passes.

use crate::build::LibrarySpec;
use crate::context::{CommandBatch, GpuBuffer, MetalContext};
use crate::len::{Len, need_len, plan_chain};
use crate::ops::{self, encode_elementwise};
use crate::scan::{self, encode_scan_u32_total};

const TG_SIZE: usize = 256;
const TILE_ITEMS: usize = 4096;

const PRELUDE_U32: &str = "#include <metal_stdlib>\nusing namespace metal;\n\
                           typedef uint radix_key_t;\n#define RADIX_K(name) name##_u32\n\
                           #define RADIX_STAGED 1\n";
const PRELUDE_U64: &str = "#include <metal_stdlib>\nusing namespace metal;\n\
                           typedef ulong radix_key_t;\n#define RADIX_K(name) name##_u64\n\
                           #define RADIX_STAGED 0\n";
const SHADER: &str = include_str!("../shaders/radix.metal");
const KERNELS_U32: &[&str] = &["radix_hist_u32", "radix_scatter_u32"];
const KERNELS_U64: &[&str] = &["radix_hist_u64", "radix_scatter_u64"];

const SOURCES_U32: &[(&str, &str)] = &[("prelude_u32", PRELUDE_U32), ("radix.metal", SHADER)];
const SOURCES_U64: &[(&str, &str)] = &[("prelude_u64", PRELUDE_U64), ("radix.metal", SHADER)];
pub(crate) const SPEC_U32: LibrarySpec<'static> =
    LibrarySpec { label: "concorde-gpu/radix_u32", sources: SOURCES_U32, kernels: KERNELS_U32 };
pub(crate) const SPEC_U64: LibrarySpec<'static> =
    LibrarySpec { label: "concorde-gpu/radix_u64", sources: SOURCES_U64, kernels: KERNELS_U64 };

/// Registers the sort kernels for both key types (and the scan/ops kernels they depend on), lazily. Idempotent.
pub fn register(ctx: &mut MetalContext) -> Result<(), String> {
    ctx.declare_libraries(&[ops::SPEC, scan::SPEC, SPEC_U32, SPEC_U64])
}

/// Registers only the `u32`-key sort kernels, lazily. Idempotent.
pub fn register_u32(ctx: &mut MetalContext) -> Result<(), String> {
    ctx.declare_libraries(&[ops::SPEC, scan::SPEC, SPEC_U32])
}

/// Registers only the `u64`-key sort kernels, lazily. Idempotent.
pub fn register_u64(ctx: &mut MetalContext) -> Result<(), String> {
    ctx.declare_libraries(&[ops::SPEC, scan::SPEC, SPEC_U64])
}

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

const U32: Variant = Variant { hist: KERNELS_U32[0], scatter: KERNELS_U32[1], copy: "ops_copy_u32", max_bits: 32 };
const U64: Variant = Variant { hist: KERNELS_U64[0], scatter: KERNELS_U64[1], copy: "ops_copy_u64", max_bits: 64 };

/// Copies keys and values of the first `n` pairs (the "already sorted" case with distinct output buffers).
fn encode_copy_pairs<K: Copy>(
    ctx: &MetalContext,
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

/// Sorts `(keys, values)` pairs ascending by the low `key_bits` bits of the `u32` key, in place and stably.
/// Same as `encode_radix_sort_u32_to` with the output equal to the input. `key_bits` is 0..=32 (0 sorts nothing).
pub fn encode_radix_sort_u32<'a>(
    ctx: &MetalContext,
    batch: &CommandBatch,
    keys: &GpuBuffer<u32>,
    values: &GpuBuffer<u32>,
    n: impl Into<Len<'a>>,
    key_bits: u32,
) -> Result<(), String> {
    encode_sort(ctx, batch, &U32, (keys, values), (keys, values), n.into(), key_bits)
}

/// Sorts `(keys, values)` pairs ascending by the low `key_bits` bits of the `u64` key, in place and stably.
/// `key_bits` is 0..=64 (0 sorts nothing). See `encode_radix_sort_u32` and the module docs.
pub fn encode_radix_sort_u64<'a>(
    ctx: &MetalContext,
    batch: &CommandBatch,
    keys: &GpuBuffer<u64>,
    values: &GpuBuffer<u32>,
    n: impl Into<Len<'a>>,
    key_bits: u32,
) -> Result<(), String> {
    encode_sort(ctx, batch, &U64, (keys, values), (keys, values), n.into(), key_bits)
}

/// Stable sort of the first `n` pairs of `input` into `output`, ascending by the low `key_bits` bits of the key.
///
/// - `input` and `output` hold at least `n.capacity()` elements each. `output` may be the very same buffers as
///   `input` (in-place) but must not partially overlap them.
/// - If `output` is distinct from `input`, `input` is left unchanged.
/// - With `key_bits == 0`, or `n <= 1`, there is nothing to reorder: in place nothing is encoded, otherwise the
///   pairs are copied to `output`.
/// - Elements of `output` past `n` are not touched.
/// - Scratch for the ping-pong copy and the histograms is leased from `batch` (about `8 * n` bytes for `u32`
///   keys). `n` may be a `Len::Device` count; the work is then sized on the GPU through indirect dispatch.
pub fn encode_radix_sort_u32_to<'a>(
    ctx: &MetalContext,
    batch: &CommandBatch,
    input: (&GpuBuffer<u32>, &GpuBuffer<u32>),
    output: (&GpuBuffer<u32>, &GpuBuffer<u32>),
    n: impl Into<Len<'a>>,
    key_bits: u32,
) -> Result<(), String> {
    encode_sort(ctx, batch, &U32, input, output, n.into(), key_bits)
}

/// `u64`-key version of `encode_radix_sort_u32_to`.
pub fn encode_radix_sort_u64_to<'a>(
    ctx: &MetalContext,
    batch: &CommandBatch,
    input: (&GpuBuffer<u64>, &GpuBuffer<u32>),
    output: (&GpuBuffer<u64>, &GpuBuffer<u32>),
    n: impl Into<Len<'a>>,
    key_bits: u32,
) -> Result<(), String> {
    encode_sort(ctx, batch, &U64, input, output, n.into(), key_bits)
}

fn encode_sort<K: Copy>(
    ctx: &MetalContext,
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
        if !std::ptr::eq(input.0.raw(), output.0.raw()) {
            encode_copy_pairs(ctx, batch, v, input, output, n)?;
        }
        return Ok(());
    }
    let (passes, width) = plan(key_bits);
    let bins = 1usize << width;
    // One planning record: tile count of the sort, and tiles * bins = length of the histogram.
    let chain = plan_chain(ctx, batch, n, TILE_ITEMS, 1, bins)?;
    let hist = ctx.scratch::<u32>(batch, cap.div_ceil(TILE_ITEMS) * bins)?;
    let total = ctx.scratch::<u32>(batch, 1)?;
    let tmp_keys = ctx.scratch::<K>(batch, cap)?;
    let tmp_vals = ctx.scratch::<u32>(batch, cap)?;
    for pass in 0..passes {
        // Pass 0 reads the input and writes the temporary; afterwards the passes ping-pong output <-> temporary,
        // and the last (odd-numbered) pass writes the output.
        let (ki, vi, ko, vo): (&GpuBuffer<K>, &GpuBuffer<u32>, &GpuBuffer<K>, &GpuBuffer<u32>) = match pass {
            0 => (input.0, input.1, &tmp_keys, &tmp_vals),
            p if p % 2 == 1 => (&tmp_keys, &tmp_vals, output.0, output.1),
            _ => (output.0, output.1, &tmp_keys, &tmp_vals),
        };
        let pass_info = [pass * width, width];
        batch.bind_pipeline(ctx.pipeline(v.hist));
        batch.set_buffer(0, ki);
        batch.set_buffer(1, &hist);
        n.bind(batch, 2);
        batch.set_bytes(3, &pass_info);
        chain.grid(0).dispatch(batch, TG_SIZE);

        encode_scan_u32_total(ctx, batch, &hist, &hist, &total, chain.aux_len(0))?;

        batch.bind_pipeline(ctx.pipeline(v.scatter));
        batch.set_buffer(0, ki);
        batch.set_buffer(1, vi);
        batch.set_buffer(2, ko);
        batch.set_buffer(3, vo);
        batch.set_buffer(4, &hist);
        n.bind(batch, 5);
        batch.set_bytes(6, &pass_info);
        chain.grid(0).dispatch(batch, TG_SIZE);
    }
    Ok(())
}
