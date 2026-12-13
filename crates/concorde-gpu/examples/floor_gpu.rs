//! The GPU's primitive costs for the floor analysis (docs/FLOOR.md), with the crate's existing elementwise and
//! reduction kernels only (no new kernel): a command buffer with one one-thread dispatch (commit to wait, blocking and
//! spinning), dependent trivial dispatches inside one command buffer, streaming bandwidth (fill = write, reduce =
//! read, copy = read + write), random gathers, and what binding a fresh buffer costs the first command buffer that uses
//! it (making it resident), against the same buffer once resident.
//!
//! `CONCORDE_GPU_MAX_MS=100 cargo run --release -p concorde-gpu --example floor_gpu [-- MB]` (default 256: the size of
//! each streamed buffer; the largest command buffer moves 2 x MB, well under 100 ms at any bandwidth this GPU has).
//! Pipelines are prewarmed, and the clocks are brought up with 300 ms of fills before the steady-state rows.

use std::time::Instant;

use concorde_gpu::MetalContext;
use concorde_gpu::ops::{encode_copy_u64, encode_fill_u32, encode_gather_u32};
use concorde_gpu::reduce::{ReduceOp, encode_reduce_u32};

fn med(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

fn main() {
    let mb: usize = std::env::args().nth(1).and_then(|v| v.parse().ok()).unwrap_or(256).clamp(1, 512);
    let mut ctx = MetalContext::empty().unwrap();
    concorde_gpu::register_all(&mut ctx).unwrap();
    ctx.prewarm_all().unwrap();
    println!(
        "device: {} (unified memory: {}), streamed buffers of {mb} MiB",
        ctx.device_name(),
        ctx.has_unified_memory()
    );

    let n32 = (mb << 20) / 4;
    let n64 = (mb << 20) / 8;
    let a32 = ctx.alloc_zeroed::<u32>(n32).unwrap();
    let r = ctx.alloc_zeroed::<u32>(1).unwrap();
    let a64 = ctx.alloc_zeroed::<u64>(n64).unwrap();
    let b64 = ctx.alloc_zeroed::<u64>(n64).unwrap();

    // Clocks up: fills of the whole buffer for 300 ms.
    let t = Instant::now();
    let mut k = 0u32;
    while t.elapsed().as_millis() < 300 {
        let batch = ctx.begin_batch().unwrap();
        encode_fill_u32(&ctx, &batch, &a32, n32, k).unwrap();
        batch.commit_and_wait().unwrap();
        k += 1;
    }

    // One one-thread dispatch per command buffer.
    let (mut block, mut spin, mut gpu) = (vec![], vec![], vec![]);
    for i in 0..400 {
        let t = Instant::now();
        let batch = ctx.begin_batch().unwrap();
        encode_fill_u32(&ctx, &batch, &r, 1usize, i).unwrap();
        let p = batch.commit();
        let g = if i % 2 == 0 { p.wait() } else { p.wait_spin() }.unwrap();
        if i % 2 == 0 {
            block.push(ms(t))
        } else {
            spin.push(ms(t))
        }
        gpu.push(g);
    }
    println!("an empty-ish command buffer (one dispatch of one thread), begin .. completion seen, medians of 200:");
    println!(
        "  blocking wait {:.1} us, spinning wait {:.1} us, the buffer's own GPU time {:.1} us",
        med(block) * 1e3,
        med(spin) * 1e3,
        med(gpu) * 1e3
    );

    // Dependent trivial dispatches in one command buffer (each writes the buffer the next one writes).
    for kk in [10usize, 100, 1000] {
        let mut v = vec![];
        let mut g = vec![];
        for _ in 0..7 {
            let t = Instant::now();
            let batch = ctx.begin_batch().unwrap();
            for i in 0..kk {
                encode_fill_u32(&ctx, &batch, &r, 1usize, i as u32).unwrap();
            }
            g.push(batch.commit_and_wait().unwrap());
            v.push(ms(t));
        }
        println!(
            "  {kk:>4} dependent one-thread dispatches in one buffer: GPU {:.2} us each, wall {:.2} us each",
            med(g) * 1e3 / kk as f64,
            med(v) * 1e3 / kk as f64
        );
    }

    // Streaming bandwidth.
    let bytes = (mb << 20) as f64;
    let mut rows: Vec<(&str, f64, Vec<f64>)> = vec![
        ("fill u32 (write)", bytes, vec![]),
        ("reduce sum u32 (read)", bytes, vec![]),
        ("copy u64 (read + write)", 2.0 * bytes, vec![]),
    ];
    for i in 0..9 {
        let batch = ctx.begin_batch().unwrap();
        encode_fill_u32(&ctx, &batch, &a32, n32, i).unwrap();
        rows[0].2.push(batch.commit_and_wait().unwrap());
        let batch = ctx.begin_batch().unwrap();
        encode_reduce_u32(&ctx, &batch, ReduceOp::Sum, &a32, &r, n32).unwrap();
        rows[1].2.push(batch.commit_and_wait().unwrap());
        let batch = ctx.begin_batch().unwrap();
        encode_copy_u64(&ctx, &batch, &a64, &b64, n64).unwrap();
        rows[2].2.push(batch.commit_and_wait().unwrap());
    }
    println!("streaming, buffers resident, GPU time of the command buffer, medians of 9:");
    for (label, b, v) in rows {
        let g = med(v);
        println!("  {label:<26} {g:>8.3} ms  {:>7.1} GB/s", b / g / 1e6);
    }
    assert_eq!(r.as_slice()[0], 8u32.wrapping_mul(n32 as u32), "reduce result");

    // Random gathers: 16M lookups into the u32 buffer.
    let g = 16usize << 20;
    let mut x = 0x2545_F491_4F6C_DD1Du64;
    let idx: Vec<u32> = (0..g)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % n32 as u64) as u32
        })
        .collect();
    let idx = ctx.upload_slice(&idx).unwrap();
    let dst = ctx.alloc_zeroed::<u32>(g).unwrap();
    let mut v = vec![];
    for _ in 0..9 {
        let batch = ctx.begin_batch().unwrap();
        encode_gather_u32(&ctx, &batch, &a32, &idx, &dst, g).unwrap();
        v.push(batch.commit_and_wait().unwrap());
    }
    let gm = med(v);
    println!(
        "random gather, {}M u32 lookups into {mb} MiB: {gm:.3} ms GPU, {:.0} lookups per us",
        g >> 20,
        g as f64 / gm / 1e3
    );

    // First use of a fresh buffer: the binding makes it resident.
    println!("first command buffer that binds a fresh {mb} MiB buffer (one one-thread dispatch), wall:");
    for touched in [true, false] {
        let (mut first, mut again) = (vec![], vec![]);
        for _ in 0..3 {
            let mut f = ctx.alloc_buffer::<u32>(n32).unwrap();
            if touched {
                f.as_mut_slice().fill(1);
            }
            let t = Instant::now();
            let batch = ctx.begin_batch().unwrap();
            encode_fill_u32(&ctx, &batch, &f, 1usize, 3).unwrap();
            batch.commit_and_wait().unwrap();
            first.push(ms(t));
            let t = Instant::now();
            let batch = ctx.begin_batch().unwrap();
            encode_fill_u32(&ctx, &batch, &f, 1usize, 4).unwrap();
            batch.commit_and_wait().unwrap();
            again.push(ms(t));
        }
        let fm = med(first);
        println!(
            "  {} by the CPU: first {fm:.2} ms ({:.1} ms per GiB), again {:.3} ms",
            if touched { "every page touched" } else { "untouched" },
            fm * 1024.0 / mb as f64,
            med(again)
        );
    }
}
