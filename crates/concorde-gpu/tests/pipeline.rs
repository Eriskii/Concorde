//! Several stages in one command buffer with the item count staying on the GPU: no CPU readback in between.
mod common;
use common::*;
use concorde_gpu::compact::{encode_select_indices, encode_select_u32};
use concorde_gpu::radix::encode_radix_sort_u32;
use concorde_gpu::reduce::{ReduceOp, encode_reduce_u32};
use concorde_gpu::scan::encode_scan_u32_total;
use concorde_gpu::{Len, ops::encode_gather_u32};

fn run_pipeline(n: usize, keep_one_in: u32, seed: u64) {
    let ctx = ctx();
    let mut rng = Rng(seed);
    let keys: Vec<u32> = (0..n).map(|_| rng.below(1 << 20)).collect();
    let flags: Vec<u32> = keys.iter().map(|&k| u32::from(keep_one_in != 0 && k % keep_one_in == 0)).collect();
    let (keys_buf, flags_buf) = (ctx.upload_slice(&keys).unwrap(), ctx.upload_slice(&flags).unwrap());
    let [kept, idx, gathered, scanned] = std::array::from_fn(|_| ctx.alloc_zeroed::<u32>(n).unwrap());
    let [count, count2, sum, max, total] = std::array::from_fn(|_| ctx.alloc_zeroed::<u32>(1).unwrap());

    let batch = ctx.begin_batch().unwrap();
    // 1. Compact the keys and their indices; both write the kept count to the GPU.
    encode_select_u32(&ctx, &batch, &flags_buf, &keys_buf, &kept, &count, n).unwrap();
    encode_select_indices(&ctx, &batch, &flags_buf, &idx, &count2, n).unwrap();
    // 2. Everything below uses the GPU-side count (capacity n) and is sized by indirect dispatch.
    let len = Len::device(&count, n);
    encode_radix_sort_u32(&ctx, &batch, &kept, &idx, len, 20).unwrap();
    encode_gather_u32(&ctx, &batch, &keys_buf, &idx, &gathered, len).unwrap();
    encode_reduce_u32(&ctx, &batch, ReduceOp::Sum, &kept, &sum, len).unwrap();
    encode_reduce_u32(&ctx, &batch, ReduceOp::Max, &kept, &max, len).unwrap();
    encode_scan_u32_total(&ctx, &batch, &kept, &scanned, &total, len).unwrap();
    let dispatches = batch.dispatch_count();
    let gpu_ms = batch.commit_and_wait().unwrap();

    let want: Vec<(u32, u32)> = {
        let mut p: Vec<(u32, u32)> = (0..n).filter(|&i| flags[i] == 1).map(|i| (keys[i], i as u32)).collect();
        p.sort_by_key(|x| x.0); // stable
        p
    };
    let m = want.len();
    assert_eq!(count.as_slice()[0] as usize, m);
    assert_eq!(count2.as_slice()[0] as usize, m);
    for (j, &(k, i)) in want.iter().enumerate() {
        assert_eq!((kept.as_slice()[j], idx.as_slice()[j], gathered.as_slice()[j]), (k, i, k), "n={n} j={j}");
    }
    assert_eq!(sum.as_slice()[0], want.iter().fold(0u32, |a, x| a.wrapping_add(x.0)));
    assert_eq!(max.as_slice()[0], want.iter().map(|x| x.0).max().unwrap_or(0));
    assert_eq!(total.as_slice()[0], sum.as_slice()[0]);
    let mut acc = 0u32;
    for (j, &(k, _)) in want.iter().enumerate() {
        assert_eq!(scanned.as_slice()[j], acc, "scan n={n} j={j}");
        acc = acc.wrapping_add(k);
    }
    println!("pipeline n={n} kept={m}: {dispatches} dispatches in one command buffer, gpu {gpu_ms:.3} ms");
}

#[test]
fn stages_chain_on_the_gpu_without_cpu_readback() {
    for (n, keep_one_in) in [(50_000, 3), (50_000, 0), (50_000, 1), (50_000, 997), (1, 1), (300_000, 2)] {
        run_pipeline(n, keep_one_in, n as u64 + keep_one_in as u64);
    }
}

#[test]
fn pending_batch_can_overlap_cpu_work_and_spin_wait() {
    let ctx = ctx();
    let n = 2_000_000;
    let data = ctx.upload_slice(&vec![1u32; n]).unwrap();
    let out = ctx.alloc_zeroed::<u32>(n).unwrap();
    for spin in [false, true] {
        let batch = ctx.begin_batch().unwrap();
        let scan = concorde_gpu::scan::encode_scan_u32(&ctx, &batch, &data, &out, n).unwrap();
        let pending = batch.commit();
        let cpu_work: u64 = (0..1000u64).sum(); // the CPU is free while the GPU runs
        assert_eq!(cpu_work, 499_500);
        if spin {
            pending.wait_spin().unwrap()
        } else {
            pending.wait().unwrap()
        };
        assert_eq!(scan.total(), n as u32);
    }
}

#[test]
fn scratch_is_reused_inside_a_batch_and_across_batches() {
    let ctx = ctx();
    let before = ctx.scratch_stats();
    let batch = ctx.begin_batch().unwrap();
    {
        let a = ctx.scratch::<u32>(&batch, 100_000).unwrap();
        assert_eq!(a.len(), 100_000);
    }
    let b = ctx.scratch::<u32>(&batch, 90_000).unwrap(); // fits the buffer `a` released
    let c = ctx.scratch::<u32>(&batch, 90_000).unwrap(); // `b` is still held: needs a second buffer
    let mid = ctx.scratch_stats();
    assert_eq!(mid.allocated_buffers - before.allocated_buffers, 2);
    assert_eq!(mid.reused - before.reused, 1);
    drop((b, c));
    batch.commit_and_wait().unwrap();
    let after = ctx.scratch_stats();
    assert_eq!(after.pooled_buffers, 2, "both buffers return to the pool when the batch completed");
    let batch = ctx.begin_batch().unwrap();
    let d = ctx.scratch::<u32>(&batch, 100_000).unwrap();
    assert_eq!(ctx.scratch_stats().allocated_buffers, after.allocated_buffers, "served from the pool");
    drop(d); // a Scratch borrows the batch: it cannot be alive at commit
    batch.commit_and_wait().unwrap();
    ctx.trim_scratch();
    assert_eq!(ctx.scratch_stats().pooled_buffers, 0);
}

/// `take_scratch` empties the pool as `trim_scratch` does, handing the idle buffers over to be freed on another thread;
/// a later lease makes a fresh buffer.
#[test]
fn idle_scratch_is_taken_out_and_freed_elsewhere() {
    let ctx = ctx();
    let batch = ctx.begin_batch().unwrap();
    drop(ctx.scratch::<u32>(&batch, 50_000).unwrap());
    batch.commit_and_wait().unwrap();
    assert_eq!(ctx.scratch_stats().pooled_buffers, 1);
    let idle = ctx.take_scratch();
    assert!(idle.bytes() >= 200_000);
    assert_eq!(ctx.scratch_stats().pooled_buffers, 0);
    std::thread::spawn(move || drop(idle)).join().unwrap();
    let batch = ctx.begin_batch().unwrap();
    drop(ctx.scratch::<u32>(&batch, 50_000).unwrap());
    batch.commit_and_wait().unwrap();
    assert_eq!(ctx.scratch_stats().allocated_buffers, 1, "a fresh buffer");
}

#[test]
fn an_abandoned_batch_does_not_abort() {
    let ctx = ctx();
    let buf = ctx.alloc_zeroed::<u32>(10).unwrap();
    let batch = ctx.begin_batch().unwrap();
    assert!(concorde_gpu::ops::encode_fill_u32(&ctx, &batch, &buf, 11usize, 1).is_err());
    drop(batch); // an encode error leaves the batch unused: dropping it must not crash
    let batch = ctx.begin_batch().unwrap();
    concorde_gpu::ops::encode_fill_u32(&ctx, &batch, &buf, 10usize, 1).unwrap();
    batch.commit_and_wait().unwrap();
    assert!(buf.as_slice().iter().all(|&v| v == 1));
}
