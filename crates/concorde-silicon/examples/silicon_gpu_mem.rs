//! The GPU's memory hierarchy over working-set size (dependent-load latency, streaming bandwidth: where the GPU's L2,
//! the system level cache and DRAM begin) and table gathers through the texture units against plain loads, alone and
//! beside streaming loads (docs/SILICON.md, units 3 and 5). Every result is checked against its CPU twin.
//!
//! `CONCORDE_GPU_MAX_MS=100 cargo run --release -p concorde-silicon --example silicon_gpu_mem -- tiny` first, then
//! without `tiny`. One GPU process at a time; check `ls "${TMPDIR}concorde-gpu.tripped"` before and after.

use concorde_silicon::gpu::{self, mem};

fn check_read(buf: &[u32], mask: u32, per: u32, threads: u32, got: &[u32]) {
    for tid in (0..threads).step_by((threads as usize / 64).max(1)) {
        assert_eq!(got[tid as usize], mem::read_twin(buf, mask, per, tid, threads), "sil_read thread {tid} != twin");
    }
}

fn main() -> Result<(), String> {
    let tiny = std::env::args().any(|a| a == "tiny");
    let r = gpu::rig()?;
    println!("device: {}", r.ctx.device_name());

    // Clock ramp: about 10 ms of streaming before anything is timed.
    let warm_words = if tiny { 1 << 12 } else { 1 << 24 };
    let warm = gpu::upload(&r, &(0..warm_words as u32).collect::<Vec<_>>())?;
    for _ in 0..if tiny { 1 } else { 4 } {
        let (threads, per) = if tiny { (256, 4) } else { (65536, 1024) };
        let (_, got) = mem::read(&r, &warm, (warm_words / 4 - 1) as u32, threads, per)?;
        check_read(warm.as_slice(), (warm_words / 4 - 1) as u32, per, threads, &got);
    }

    println!("\nGPU dependent-load latency (one thread, 128-byte lines in one random cycle, the set streamed first;");
    println!(
        "the chase is a command buffer of its own right after the stream's, less a chase of one load; minimum of 3):"
    );
    let sizes: Vec<usize> = if tiny { vec![1 << 16] } else { (14..=30).map(|k| 1usize << k).collect() };
    let steps = if tiny { 100 } else { 20_000 };
    for &bytes in &sizes {
        let ring = mem::ring(bytes);
        let buf = gpu::upload(&r, &ring)?;
        let mask = (ring.len() / 4 - 1) as u32;
        let threads = 65536u32.min((ring.len() / 4) as u32).max(256);
        let per = ((ring.len() / 4) as u32).div_ceil(threads).max(1);
        let mut best = f64::INFINITY;
        for rep in 0..3 {
            let (_, got) = mem::read(&r, &buf, mask, threads, per)?;
            if rep == 0 {
                check_read(&ring, mask, per, threads, &got);
            }
            let (t_chase, last) = mem::chase(&r, &buf, steps)?;
            assert_eq!(last, mem::chase_twin(&ring, 0, steps), "sil_chase != twin");
            // The command buffer's fixed cost: the same chase of one load.
            let (t_one, _) = mem::chase(&r, &buf, 1)?;
            best = best.min(t_chase.saturating_sub(t_one) as f64 / (steps - 1) as f64);
        }
        println!("  {:>8} KiB  {:>7.1} ns per load", bytes >> 10, best);
    }

    println!("\nGPU streaming read bandwidth (65,536 threads, 16-byte loads, 1 GiB read per dispatch, best of 3):");
    let all_words = if tiny { 1 << 12 } else { 1usize << 28 };
    let big = gpu::upload(&r, &(0..all_words as u32).map(|i| i.wrapping_mul(2_654_435_761)).collect::<Vec<_>>())?;
    let sizes: Vec<usize> = if tiny { vec![1 << 14] } else { (14..=30).map(|k| 1usize << k).collect() };
    for &bytes in &sizes {
        let mask = (bytes / 16 - 1) as u32;
        let (threads, per) = if tiny { (256u32, 4u32) } else { (65536, 1024) };
        let mut best = 0f64;
        for rep in 0..3 {
            let (ns, got) = mem::read(&r, &big, mask, threads, per)?;
            if rep == 0 {
                check_read(big.as_slice(), mask, per, threads, &got);
            }
            best = best.max((threads as u64 * per as u64 * 16) as f64 / ns as f64);
        }
        println!("  {:>8} KiB  {:>7.1} GB/s", bytes >> 10, best);
    }

    println!("\nTable gathers: plain loads against the texture units (65,536 threads x 256 random gathers; GB/s of");
    println!("4-byte gathers, and the same with one streaming 16-byte load beside each gather; best of 3):");
    let table_words: Vec<usize> = if tiny { vec![1 << 14] } else { vec![1 << 14, 1 << 18, 1 << 22, 1 << 24] };
    let smask = (all_words / 4 - 1) as u32;
    for &words in &table_words {
        let table_v: Vec<u32> = (0..words as u32).map(|i| i ^ 0xA5A5_0000).collect();
        let table = gpu::upload(&r, &table_v)?;
        let mut line = format!("  {:>6} KiB table:", (words * 4) >> 10);
        for stream in [0u32, 1] {
            for path in mem::Path::ALL {
                let tex = mem::texture_view(&table, words, path)?;
                let p = mem::GatherP {
                    mask: (words - 1) as u32,
                    iters: if tiny { 8 } else { 256 },
                    smask,
                    stream,
                    width_log2: mem::TEX_WIDTH_LOG2,
                };
                let threads = if tiny { 256 } else { 65536 };
                let mut best = f64::INFINITY;
                for rep in 0..3 {
                    let (ns, got) = mem::gather(&r, path, &table, tex.as_deref(), &big, p, threads)?;
                    if rep == 0 {
                        for tid in (0..threads).step_by((threads as usize / 64).max(1)) {
                            let want = mem::gather_twin(&table_v, big.as_slice(), &p, tid, threads);
                            assert_eq!(got[tid as usize], want, "{path:?} thread {tid} != twin");
                        }
                    }
                    best = best.min(ns as f64);
                }
                let gathers = threads as f64 * p.iters as f64;
                line += &format!(" {:?}{} {:.1}", path, if stream == 1 { "+stream" } else { "" }, gathers * 4.0 / best);
            }
        }
        println!("{line}");
    }
    gpu::check_tripwire()?;
    println!("\nall GPU results equal their CPU twins");
    Ok(())
}
