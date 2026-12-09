//! Fixed costs of the Metal runtime: device and queue creation, library compile and pipeline creation (cold and
//! warm shader cache), command-buffer round-trip latency for a trivial kernel, per-dispatch overhead, buffer
//! allocation. Run in a fresh process, in release: `cargo run --release -p concorde-gpu --example bench_fixed_costs`.
//!
//! "wall" is `Instant` time on the CPU; "gpu" is the command buffer's `GPUEndTime - GPUStartTime`.

use std::time::Instant;

use concorde_gpu::MetalContext;
use concorde_gpu::ops::encode_fill_u32;

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

fn stats(label: &str, mut v: Vec<f64>, unit: &str) {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = v[v.len() / 2];
    let p95 = v[(v.len() * 95 / 100).min(v.len() - 1)];
    println!("  {label:<46} min {:>9.3} | median {:>9.3} | p95 {:>9.3} {unit}  (n={})", v[0], med, p95, v.len());
}

fn main() {
    let t_total = Instant::now();
    let t = Instant::now();
    let mut ctx = MetalContext::empty().unwrap();
    println!("process-level fixed costs (this run is the first Metal use in the process)");
    println!(
        "  MetalContext::empty: {:.2} ms  (device {:.2} ms, queue {:.2} ms)  device: {}",
        ms(t),
        ctx.startup().device_ms,
        ctx.startup().queue_ms,
        ctx.device_name()
    );

    // Libraries. The Metal shader cache on disk makes a repeat of identical source nearly free ("cache warm");
    // the salt renames the kernels, so it misses ("cache cold", e.g. first run after a source change).
    let t = Instant::now();
    concorde_gpu::register_all(&mut ctx).unwrap();
    println!("  register_all (lazy: records sources only): {:.3} ms", ms(t));
    let t = Instant::now();
    ctx.prewarm_all().unwrap();
    println!("  prewarm_all, shader cache warm (as on any repeat run): {:.1} ms", ms(t));
    let salted = |tag: &str| {
        let mut c = MetalContext::empty().unwrap();
        c.set_source_salt(Some(format!("{tag}{}", std::process::id())));
        concorde_gpu::register_all(&mut c).unwrap();
        c
    };
    let cold = salted("a");
    let t = Instant::now();
    cold.prewarm_all().unwrap();
    println!("  prewarm_all, shader cache cold, all 6 libraries / 19 kernels in parallel: {:.1} ms", ms(t));
    print!("{}", cold.report());
    let one = salted("b");
    let t = Instant::now();
    one.prewarm(&["ops_fill_u32"]).unwrap();
    println!("  cold, just one trivial kernel (ops_fill_u32): {:.1} ms", ms(t));
    let some = salted("c");
    let t = Instant::now();
    let stage = [
        "ops_plan_chain",
        "ops_fill_u32",
        "ops_compact_indices",
        "ops_scatter_kept_u32",
        "scan_u32_blocks",
        "scan_u32_add_offsets",
    ];
    some.prewarm(&stage).unwrap();
    println!("  cold, a compaction-sized set (6 kernels in 2 libraries): {:.1} ms", ms(t));
    let seq = salted("d");
    let t = Instant::now();
    for spec in concorde_gpu::all_specs() {
        seq.prewarm(spec.kernels).unwrap(); // one library at a time, no overlap between libraries
    }
    println!("  cold, libraries built one after another (kernels of each in parallel): {:.1} ms", ms(t));
    drop((cold, one, some, seq));

    // First command buffer on a queue vs steady state.
    let out = ctx.alloc_zeroed::<u32>(1024).unwrap();
    let t = Instant::now();
    let batch = ctx.begin_batch().unwrap();
    encode_fill_u32(&ctx, &batch, &out, 256usize, 7).unwrap();
    let gpu = batch.commit_and_wait().unwrap();
    println!("\nfirst command buffer ever on this queue: wall {:.3} ms (gpu {:.3} ms)", ms(t), gpu);

    let n = 300;
    println!("\ncommand-buffer latency, one trivial 256-thread dispatch each ({n} runs)");
    let (mut begin, mut enc, mut wall, mut gpu_t, mut wall_spin) = (vec![], vec![], vec![], vec![], vec![]);
    for i in 0..n {
        let spin = i % 2 == 1;
        let t0 = Instant::now();
        let batch = ctx.begin_batch().unwrap();
        let t1 = Instant::now();
        encode_fill_u32(&ctx, &batch, &out, 256usize, i as u32).unwrap();
        let t2 = Instant::now();
        let pending = batch.commit();
        let g = if spin { pending.wait_spin() } else { pending.wait() }.unwrap();
        let total = t0.elapsed().as_secs_f64() * 1000.0;
        begin.push((t1 - t0).as_secs_f64() * 1000.0);
        enc.push((t2 - t1).as_secs_f64() * 1000.0);
        gpu_t.push(g);
        if spin { wall_spin.push(total) } else { wall.push(total) }
    }
    stats("begin_batch (command buffer + encoder)", begin, "ms");
    stats("encode one dispatch (CPU)", enc, "ms");
    stats("gpu time of the command buffer", gpu_t, "ms");
    stats("total wall, begin..wait (blocking wait)", wall, "ms");
    stats("total wall, begin..wait (spin wait)", wall_spin, "ms");

    println!("\nper-dispatch overhead: K serially dependent trivial dispatches in one command buffer");
    println!(
        "  {:>6} {:>12} {:>12} {:>12} {:>14} {:>14}",
        "K", "encode ms", "wall ms", "gpu ms", "gpu us/disp", "wall us/disp"
    );
    for k in [1usize, 10, 100, 1000, 5000] {
        let mut best = (f64::MAX, f64::MAX, f64::MAX);
        for _ in 0..5 {
            let t0 = Instant::now();
            let batch = ctx.begin_batch().unwrap();
            for i in 0..k {
                encode_fill_u32(&ctx, &batch, &out, 256usize, i as u32).unwrap();
            }
            let encode = ms(t0);
            let gpu = batch.commit_and_wait().unwrap();
            let wall = ms(t0);
            if wall < best.1 {
                best = (encode, wall, gpu);
            }
        }
        println!(
            "  {k:>6} {:>12.3} {:>12.3} {:>12.3} {:>14.2} {:>14.2}",
            best.0,
            best.1,
            best.2,
            best.2 * 1000.0 / k as f64,
            best.1 * 1000.0 / k as f64
        );
    }

    println!("\nindirect vs direct dispatch (1000 dispatches of the same trivial kernel, best of 5)");
    let count = ctx.upload_slice(&[256u32]).unwrap();
    for indirect in [false, true] {
        let mut best = (f64::MAX, f64::MAX);
        for _ in 0..5 {
            let t0 = Instant::now();
            let batch = ctx.begin_batch().unwrap();
            for i in 0..1000u32 {
                // `Len::device` with capacity above one group forces the planner + indirect path.
                let len = if indirect { concorde_gpu::Len::device(&count, 1024) } else { concorde_gpu::Len::Host(256) };
                encode_fill_u32(&ctx, &batch, &out, len, i).unwrap();
            }
            let gpu = batch.commit_and_wait().unwrap();
            best = if ms(t0) < best.1 { (gpu, ms(t0)) } else { best };
        }
        let d = if indirect { "device len (plan + indirect = 2 dispatches)" } else { "host len (1 dispatch)" };
        println!("  {d:<46} gpu {:>8.3} ms | wall {:>8.3} ms  -> wall {:.2} us per op", best.0, best.1, best.1);
    }

    println!("\nbuffer allocation (StorageModeShared, zero-filled by the OS on first touch)");
    for mb in [1usize, 16, 64, 256, 1024] {
        let mut v = vec![];
        for _ in 0..5 {
            let t = Instant::now();
            let b = ctx.alloc_buffer::<u8>(mb << 20).unwrap();
            v.push(ms(t));
            drop(b);
        }
        stats(&format!("alloc {mb} MiB (untouched)"), v, "ms");
    }
    let mut v = vec![];
    for _ in 0..5 {
        let mut b = ctx.alloc_buffer::<u8>(256 << 20).unwrap();
        let t = Instant::now();
        b.as_mut_slice().fill(1);
        v.push(ms(t));
    }
    stats("first CPU touch of 256 MiB (page faults)", v, "ms");
    println!("\nwhole example: {:.0} ms", ms(t_total));
}
