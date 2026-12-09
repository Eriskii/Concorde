//! Throughput of the concorde-gpu primitives. Run in release:
//! `cargo run --release -p concorde-gpu --example bench_primitives`.
//!
//! What is timed, for every row:
//! - "gpu": the command buffer's `GPUEndTime - GPUStartTime`, i.e. only the kernels of the batch.
//! - "wall": `Instant` from `begin_batch` to the return of `commit_and_wait`: encoding on the CPU, submit, GPU,
//!   and wake-up. Input upload and resetting the working buffers happen before the clock starts.
//!
//! Each row is the median of `RUNS` runs after `WARMUP` untimed runs, with the scratch pool warm (the usual
//! situation after the first batch). The "cold" column is the very first run on a fresh context: it also pays for
//! the scratch allocations and their first-touch page faults. Pipelines are prewarmed before any timing.

use std::time::Instant;

use concorde_gpu::compact::encode_select_u32;
use concorde_gpu::radix::{encode_radix_sort_u32, encode_radix_sort_u64};
use concorde_gpu::reduce::{ReduceOp, encode_reduce_u32};
use concorde_gpu::scan::encode_scan_u32;
use concorde_gpu::segscan::encode_segmented_scan_u32;
use concorde_gpu::{CommandBatch, GpuBuffer, Len, MetalContext};

const WARMUP: usize = 3;
const RUNS: usize = 15;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545F4914F6CDD1D)
    }
}

/// Runs `prepare` (untimed) then `encode` (timed) repeatedly; returns (cold wall, median gpu, median wall) in ms.
fn measure<S>(
    ctx: &MetalContext,
    state: &mut S,
    mut prepare: impl FnMut(&mut S),
    mut encode: impl FnMut(&CommandBatch, &S) -> Result<(), String>,
) -> (f64, f64, f64) {
    let (mut gpu, mut wall) = (vec![], vec![]);
    let mut cold = 0.0;
    for run in 0..WARMUP + RUNS {
        prepare(state);
        let t = Instant::now();
        let batch = ctx.begin_batch().unwrap();
        encode(&batch, state).unwrap();
        let g = batch.commit_and_wait().unwrap();
        let w = t.elapsed().as_secs_f64() * 1000.0;
        if run == 0 {
            cold = w;
        }
        if run >= WARMUP {
            gpu.push(g);
            wall.push(w);
        }
    }
    let med = |v: &mut Vec<f64>| {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };
    (cold, med(&mut gpu), med(&mut wall))
}

fn row(label: &str, n: usize, bytes_per_item: usize, (cold, gpu, wall): (f64, f64, f64)) {
    println!(
        "  {label:<44} n={:>9} | cold wall {cold:>8.3} | gpu {gpu:>8.3} | wall {wall:>8.3} ms | {:>7.0} M/s gpu | {:>7.0} M/s wall | {:>6.1} GB/s gpu",
        n,
        n as f64 / gpu / 1e3,
        n as f64 / wall / 1e3,
        (n * bytes_per_item) as f64 / gpu / 1e6,
    );
}

fn copy_into<T: Copy>(dst: &mut GpuBuffer<T>, src: &[T]) {
    dst.as_mut_slice()[..src.len()].copy_from_slice(src);
}

fn keys_u32(n: usize, distinct: Option<u64>, rng: &mut Rng) -> Vec<u32> {
    (0..n).map(|_| distinct.map_or(rng.next() as u32, |d| (rng.next() % d) as u32 * 0x0101_0101)).collect()
}

fn bench_sorts(ctx: &MetalContext, n: usize) {
    let mut rng = Rng(0xE215 + n as u64);
    let vals: Vec<u32> = (0..n as u32).collect();
    for (label, distinct, bits) in [
        ("sort u32 keys + u32 values, random 32 bit", None, 32),
        ("sort u32, random, 24 significant bits", None, 24),
        ("sort u32, random, 16 significant bits", None, 16),
        ("sort u32, 5 distinct keys (heavy ties)", Some(5), 32),
    ] {
        let keys = keys_u32(n, distinct, &mut rng);
        let keys: Vec<u32> = if bits < 32 { keys.iter().map(|k| k & ((1 << bits) - 1)).collect() } else { keys };
        let mut kv = (ctx.alloc_buffer::<u32>(n).unwrap(), ctx.alloc_buffer::<u32>(n).unwrap());
        let t = measure(
            ctx,
            &mut kv,
            |(k, v)| {
                copy_into(k, &keys);
                copy_into(v, &vals);
            },
            |b, (k, v)| encode_radix_sort_u32(ctx, b, k, v, n, bits),
        );
        row(label, n, 8, t);
        let (k, v) = &kv;
        // Check the last run: sorted, stable, and a permutation (values are the original indices).
        let (ks, vs) = (k.as_slice(), v.as_slice());
        let mask = if bits < 32 { (1u32 << bits) - 1 } else { u32::MAX };
        for i in 1..n {
            let ok = (ks[i - 1] & mask) < (ks[i] & mask) || ((ks[i - 1] & mask) == (ks[i] & mask) && vs[i - 1] < vs[i]);
            assert!(ok, "sort check failed at {i}");
        }
        assert_eq!(vs.iter().map(|&x| x as u64).sum::<u64>(), (n as u64 * (n as u64 - 1)) / 2);
    }
    let keys64: Vec<u64> = (0..n).map(|_| rng.next()).collect();
    let mut kv = (ctx.alloc_buffer::<u64>(n).unwrap(), ctx.alloc_buffer::<u32>(n).unwrap());
    let t = measure(
        ctx,
        &mut kv,
        |(k, v)| {
            copy_into(k, &keys64);
            copy_into(v, &vals);
        },
        |b, (k, v)| encode_radix_sort_u64(ctx, b, k, v, n, 64),
    );
    row("sort u64 keys + u32 values, random 64 bit", n, 12, t);
    let ks = kv.0.as_slice();
    assert!((1..n).all(|i| ks[i - 1] <= ks[i]), "u64 sort check failed");

    // Same u32 sort with the count only known on the GPU (planner + indirect dispatch).
    let keys = keys_u32(n, None, &mut rng);
    for (cap, label) in
        [(n, "sort u32 random, count on GPU (capacity n)"), (2 * n, "sort u32 random, count on GPU (capacity 2n)")]
    {
        let mut kv = (ctx.alloc_buffer::<u32>(cap).unwrap(), ctx.alloc_buffer::<u32>(cap).unwrap());
        let count = ctx.upload_slice(&[n as u32]).unwrap();
        let t = measure(
            ctx,
            &mut kv,
            |(k, v)| {
                copy_into(k, &keys);
                copy_into(v, &vals);
            },
            |b, (k, v)| encode_radix_sort_u32(ctx, b, k, v, Len::device(&count, cap), 32),
        );
        row(label, n, 8, t);
    }
}

fn bench_others(ctx: &MetalContext, n: usize) {
    let mut rng = Rng(77);
    let data: Vec<u32> = (0..n).map(|_| (rng.next() % 16) as u32).collect();
    let inp = ctx.upload_slice(&data).unwrap();
    let out = ctx.alloc_buffer::<u32>(n).unwrap();
    let t = measure(ctx, &mut (), |_| {}, |b, _| encode_scan_u32(ctx, b, &inp, &out, n).map(|_| ()));
    row("exclusive scan u32", n, 8, t);
    let t = measure(ctx, &mut (), |_| {}, |b, _| encode_scan_u32(ctx, b, &inp, &inp, n).map(|_| ()));
    row("exclusive scan u32 (in place, destroys input)", n, 8, t);
    let res = ctx.alloc_zeroed::<u32>(1).unwrap();
    for op in [ReduceOp::Sum, ReduceOp::Max] {
        let t = measure(ctx, &mut (), |_| {}, |b, _| encode_reduce_u32(ctx, b, op, &out, &res, n));
        row(&format!("reduce {op:?} u32"), n, 4, t);
    }
    let flags: Vec<u32> = (0..n).map(|_| u32::from(rng.next().is_multiple_of(2))).collect();
    let (flags_buf, payload) = (ctx.upload_slice(&flags).unwrap(), ctx.upload_slice(&data).unwrap());
    let (dst, count) = (ctx.alloc_buffer::<u32>(n).unwrap(), ctx.alloc_zeroed::<u32>(1).unwrap());
    let t = measure(ctx, &mut (), |_| {}, |b, _| encode_select_u32(ctx, b, &flags_buf, &payload, &dst, &count, n));
    row("compaction select_u32 (50% kept)", n, 12, t);
    let heads: Vec<u32> = (0..n).map(|_| u32::from(rng.next().is_multiple_of(1000))).collect();
    let heads_buf = ctx.upload_slice(&heads).unwrap();
    let seg_out = ctx.alloc_buffer::<u32>(n).unwrap();
    let vals = ctx.upload_slice(&data).unwrap();
    let t = measure(ctx, &mut (), |_| {}, |b, _| encode_segmented_scan_u32(ctx, b, &vals, &heads_buf, &seg_out, n));
    row("segmented scan u32 (1 head per 1000)", n, 12, t);
}

/// The very first sort of each size in a fresh process: idle GPU clocks, empty scratch pool (every scratch buffer is
/// allocated and page-faulted), nothing else warmed except the pipelines.
fn first_sorts(ctx: &MetalContext) {
    println!("first sort ever of each size in this process (pipelines prewarmed; idle GPU, empty scratch pool):");
    for n in [1_000_000usize, 10_000_000] {
        let mut rng = Rng(5);
        let keys = keys_u32(n, None, &mut rng);
        let vals: Vec<u32> = (0..n as u32).collect();
        let (k, v) = (ctx.upload_slice(&keys).unwrap(), ctx.upload_slice(&vals).unwrap());
        let t = Instant::now();
        let batch = ctx.begin_batch().unwrap();
        encode_radix_sort_u32(ctx, &batch, &k, &v, n, 32).unwrap();
        let gpu = batch.commit_and_wait().unwrap();
        println!("  n={n:>9}: wall {:>7.3} ms, gpu {gpu:>7.3} ms", t.elapsed().as_secs_f64() * 1000.0);
    }
}

/// Keeps the GPU busy for a while so that its clocks are up before the steady-state rows.
fn warm_gpu(ctx: &MetalContext) {
    let n = 10_000_000;
    let keys = keys_u32(n, None, &mut Rng(9));
    let vals: Vec<u32> = (0..n as u32).collect();
    let (k, v) = (ctx.upload_slice(&keys).unwrap(), ctx.upload_slice(&vals).unwrap());
    let t = Instant::now();
    while t.elapsed().as_millis() < 700 {
        let batch = ctx.begin_batch().unwrap();
        encode_radix_sort_u32(ctx, &batch, &k, &v, n, 32).unwrap();
        batch.commit_and_wait().unwrap();
    }
}

fn main() {
    let mut ctx = MetalContext::empty().unwrap();
    concorde_gpu::register_all(&mut ctx).unwrap();
    ctx.prewarm_all().unwrap();
    println!("device: {} (unified memory: {})", ctx.device_name(), ctx.has_unified_memory());
    first_sorts(&ctx);
    warm_gpu(&ctx);
    println!("\nsteady state (GPU clocks warmed up for 0.7 s first)");
    println!(
        "gpu = command buffer GPU time; wall = begin_batch..commit_and_wait; medians of {RUNS} runs after {WARMUP} warmups"
    );
    for n in [1_000_000usize, 10_000_000] {
        println!("\n--- {n} items ---");
        bench_sorts(&ctx, n);
        bench_others(&ctx, n);
    }
    println!("\nscratch pool: {:?}", ctx.scratch_stats());
}
