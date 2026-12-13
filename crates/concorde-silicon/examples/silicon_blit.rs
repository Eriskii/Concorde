//! The blit engine (docs/SILICON.md, unit 4): start latency against a compute dispatch, copy and fill throughput
//! against compute kernels and the CPU, a fresh buffer's first use, and whether a blit runs beside compute work on
//! another queue and beside CPU copies without slowing them. Every copy and fill is checked.
//!
//! `CONCORDE_GPU_MAX_MS=100 cargo run --release -p concorde-silicon --example silicon_blit -- tiny` first.

use concorde_mk::clock::{Stats, now_ns};
use concorde_mk::rig::{Cmd, Mem, Rig};
use concorde_silicon::gpu::{self, blit, mem};
use objc2_metal::MTLCommandQueue;

fn verify_copy(src: &[u32], dst: &[u32], words: usize) {
    assert_eq!(&dst[..words], &src[..words], "copy differs");
}

fn verify_fill(dst: &[u32], words: usize, v: u32) {
    assert!(dst[..words].iter().all(|&w| w == v), "fill differs");
}

/// Best GPU ns of 3 runs of `make` (a fresh command buffer each), checked by `check`.
fn best(
    r: &Rig,
    label: &'static str,
    make: &dyn Fn(&Cmd) -> Result<(), String>,
    check: &dyn Fn(),
) -> Result<f64, String> {
    let mut b = f64::INFINITY;
    for _ in 0..3 {
        let cmd = r.command_buffer()?;
        make(&cmd)?;
        b = b.min(gpu::run(&cmd, label)? as f64);
        check();
    }
    Ok(b)
}

fn minflt() -> i64 {
    let mut u: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut u) };
    u.ru_minflt
}

fn main() -> Result<(), String> {
    let tiny = std::env::args().any(|a| a == "tiny");
    let r = gpu::rig()?;
    let q2 = blit::second_queue(&r)?;

    // Clock ramp.
    let ramp_words = if tiny { 1 << 12 } else { 1 << 26 };
    let ramp = r.buffer(Mem::Shared, ramp_words)?;
    for _ in 0..if tiny { 1 } else { 6 } {
        let cmd = r.command_buffer()?;
        blit::encode_fill(&cmd, &ramp, ramp_words * 4, 7)?;
        gpu::run(&cmd, "sil_blit_ramp")?;
    }

    println!("Start latency of a tiny command buffer (16 bytes), commit -> waitUntilCompleted returns (us, 41 runs):");
    let small = r.buffer(Mem::Shared, 64)?;
    for (name, is_blit) in [("blit fill", true), ("compute fill", false)] {
        let (mut wall, mut start, mut busy) = (Stats::default(), Stats::default(), Stats::default());
        for _ in 0..41 {
            let cmd = r.command_buffer()?;
            if is_blit {
                blit::encode_fill(&cmd, &small, 16, 3)?;
            } else {
                blit::encode_compute(&r, &cmd, None, &small, 16)?;
            }
            gpu::check_tripwire()?;
            let flight = concorde_gpu::register_command_buffer(&cmd, "sil_tiny");
            let t0 = now_ns();
            objc2_metal::MTLCommandBuffer::commit(&*cmd);
            let (s, e) = concorde_mk::rig::wait(&cmd, flight)?;
            let t1 = now_ns();
            wall.push((t1 - t0) as f64 / 1e3);
            start.push((s as i64 - t0 as i64) as f64 / 1e3);
            busy.push((e - s) as f64 / 1e3);
        }
        println!("  {name:<13} wall {}", wall.line(1));
        println!(
            "  {:<13} commit->GPU start median {:.1} us, GPU busy median {:.1} us",
            "",
            start.median(),
            busy.median()
        );
    }

    println!(
        "\nThroughput on resident, CPU-touched buffers (GB/s of bytes moved; a copy reads and writes each byte; best of 3):"
    );
    println!(
        "  {:>9} {:>10} {:>10} {:>12} {:>12} {:>10} {:>10} {:>10}",
        "size", "blit copy", "blit fill", "compute copy", "compute fill", "CPU 1 thr", "CPU 16 thr", "CPU memset"
    );
    let sizes: Vec<usize> =
        if tiny { vec![1 << 16] } else { vec![1 << 16, 1 << 20, 1 << 24, 1 << 26, 1 << 28, 1 << 29] };
    let maxw = sizes.iter().max().unwrap() / 4;
    let src_v: Vec<u32> = (0..maxw as u32).map(|i| i.wrapping_mul(2_654_435_761)).collect();
    let src = gpu::upload(&r, &src_v)?;
    let mut dst = r.buffer(Mem::Shared, maxw)?;
    blit::bytes_mut(&mut dst).fill(1);
    for &bytes in &sizes {
        let words = bytes / 4;
        let d = &dst;
        let bc = best(&r, "sil_blit_copy", &|c| blit::encode_copy(c, &src, d, bytes), &|| {
            verify_copy(&src_v, d.as_slice(), words)
        })?;
        let bf = best(&r, "sil_blit_fill", &|c| blit::encode_fill(c, d, bytes, 0x11), &|| {
            verify_fill(d.as_slice(), words, 0x1111_1111)
        })?;
        let cc = best(&r, "sil_copy4", &|c| blit::encode_compute(&r, c, Some(&src), d, bytes), &|| {
            verify_copy(&src_v, d.as_slice(), words)
        })?;
        let cf = best(&r, "sil_fill4", &|c| blit::encode_compute(&r, c, None, d, bytes), &|| {
            verify_fill(d.as_slice(), words, 0x5a5a_5a5a)
        })?;
        let sb: Vec<u8> = vec![9u8; bytes];
        let mut db: Vec<u8> = vec![0u8; bytes];
        let c1 = (0..3).map(|_| blit::cpu_copy(&mut db, &sb, 1)).fold(f64::INFINITY, f64::min);
        let c16 = (0..3).map(|_| blit::cpu_copy(&mut db, &sb, 16)).fold(f64::INFINITY, f64::min);
        let ms = (0..3)
            .map(|_| {
                let t = std::time::Instant::now();
                db.fill(std::hint::black_box(0));
                t.elapsed().as_secs_f64()
            })
            .fold(f64::INFINITY, f64::min);
        let g = |ns: f64, f: f64| f * bytes as f64 / ns;
        println!(
            "  {:>7}KB {:>10.1} {:>10.1} {:>12.1} {:>12.1} {:>10.1} {:>10.1} {:>10.1}",
            bytes >> 10,
            g(bc, 2.0),
            g(bf, 1.0),
            g(cc, 2.0),
            g(cf, 1.0),
            2.0 * bytes as f64 / c1 / 1e9,
            2.0 * bytes as f64 / c16 / 1e9,
            bytes as f64 / ms / 1e9
        );
    }

    let fresh_bytes = if tiny { 1 << 16 } else { 1 << 28 };
    println!("\nA fresh buffer ({} MiB, newBufferWithLength, never touched):", fresh_bytes >> 20);
    for round in 0..2 {
        let f = r.buffer(Mem::Shared, fresh_bytes / 4)?;
        let cmd = r.command_buffer()?;
        blit::encode_fill(&cmd, &f, fresh_bytes, 0)?;
        let t0 = now_ns();
        let ns1 = gpu::run(&cmd, "sil_fresh_fill")?;
        let w1 = now_ns() - t0;
        let cmd = r.command_buffer()?;
        blit::encode_fill(&cmd, &f, fresh_bytes, 0)?;
        let ns2 = gpu::run(&cmd, "sil_fresh_fill2")?;
        // The CPU writes every page after the GPU's fill: does it fault?
        let mut f = f;
        let (m0, t0) = (minflt(), now_ns());
        for p in blit::bytes_mut(&mut f).chunks_mut(16384) {
            p[0] = 1;
        }
        let (m1, t1) = (minflt(), now_ns());
        let g = r.buffer(Mem::Shared, fresh_bytes / 4)?;
        let mut g = g;
        let (m2, t2) = (minflt(), now_ns());
        for p in blit::bytes_mut(&mut g).chunks_mut(16384) {
            p[0] = 1;
        }
        let (m3, t3) = (minflt(), now_ns());
        println!(
            "  run {round}: first blit fill {:.2} ms GPU ({:.2} ms wall), second {:.2} ms GPU; then the CPU writes a byte per \
             page: {} faults, {:.2} ms; a fresh buffer the GPU never touched: {} faults, {:.2} ms",
            ns1 as f64 / 1e6,
            w1 as f64 / 1e6,
            ns2 as f64 / 1e6,
            m1 - m0,
            (t1 - t0) as f64 / 1e6,
            m3 - m2,
            (t3 - t2) as f64 / 1e6
        );
    }

    if tiny {
        gpu::check_tripwire()?;
        println!("\ntiny run done; every copy and fill checked");
        return Ok(());
    }

    println!("\nSide by side (GPU spans in ms, start..end relative to the first start; each alone first):");
    let big_words = 1usize << 28;
    let big = gpu::upload(&r, &(0..big_words as u32).collect::<Vec<_>>())?;
    let copy_bytes = 1usize << 28;
    let table = gpu::upload(&r, &(0..(1u32 << 14)).collect::<Vec<_>>())?;
    // Compute A: streaming reads of 1 GiB (DRAM-bound). Compute B: random gathers from a 64 KiB table (cache-bound).
    let make_read = |cmd: &Cmd| {
        let p = [(big_words / 4 - 1) as u32, 1024u32];
        let out = r.buffer(Mem::Shared, 65536).unwrap();
        concorde_mk::rig::encode(cmd, r.pso("sil_read"), &[&big, &out], Some(&p), 256, 256);
    };
    let make_gather = |cmd: &Cmd| {
        let p = mem::GatherP { mask: (1 << 14) - 1, iters: 256, smask: 0, stream: 0, width_log2: 12 };
        let out = r.buffer(Mem::Shared, 65536).unwrap();
        concorde_mk::rig::encode(cmd, r.pso("sil_gather_buf"), &[&table, &big, &out], Some(&p), 256, 256);
    };
    concorde_mk::budget::check("sil_read side", mem::loads_ms(65536, 1024))?;
    concorde_mk::budget::check("sil_gather side", mem::loads_ms(65536, 256))?;
    let span = |v: &[(u64, u64)]| {
        let t0 = v.iter().map(|x| x.0).min().unwrap();
        v.iter()
            .map(|&(s, e)| format!("{:.2}..{:.2}", (s - t0) as f64 / 1e6, (e - t0) as f64 / 1e6))
            .collect::<Vec<_>>()
            .join(" | ")
    };
    for (name, make) in
        [("streaming reads (1 GiB)", &make_read as &dyn Fn(&Cmd)), ("gathers, 64 KiB table", &make_gather)]
    {
        let mut lines = vec![];
        for _ in 0..3 {
            let c_alone = q2.commandBuffer().ok_or("no command buffer")?;
            make(&c_alone);
            let a = blit::run_all(&[(&c_alone, "sil_side_compute")])?;
            let b_alone = r.command_buffer()?;
            blit::encode_copy(&b_alone, &src, &dst, copy_bytes)?;
            let b = blit::run_all(&[(&b_alone, "sil_side_blit")])?;
            let c = q2.commandBuffer().ok_or("no command buffer")?;
            make(&c);
            let bl = r.command_buffer()?;
            blit::encode_copy(&bl, &src, &dst, copy_bytes)?;
            let both = blit::run_all(&[(&c, "sil_side_compute"), (&bl, "sil_side_blit")])?;
            verify_copy(&src_v, dst.as_slice(), copy_bytes / 4);
            lines.push(format!(
                "compute alone {:.2} ms, blit alone {:.2} ms; together compute {} blit",
                (a[0].1 - a[0].0) as f64 / 1e6,
                (b[0].1 - b[0].0) as f64 / 1e6,
                span(&both)
            ));
        }
        println!("  {name} + blit copy of 256 MiB:");
        for l in lines {
            println!("    {l}");
        }
    }

    println!("\nBlit copy of 256 MiB beside 8 CPU threads copying 256 MiB (ms):");
    let sb: Vec<u8> = vec![5u8; 1 << 28];
    let mut db: Vec<u8> = vec![0u8; 1 << 28];
    for _ in 0..3 {
        let cpu_alone = blit::cpu_copy(&mut db, &sb, 8) * 1e3;
        let b = r.command_buffer()?;
        blit::encode_copy(&b, &src, &dst, copy_bytes)?;
        gpu::check_tripwire()?;
        let flight = concorde_gpu::register_command_buffer(&b, "sil_side_cpu");
        objc2_metal::MTLCommandBuffer::commit(&*b);
        let cpu_with = blit::cpu_copy(&mut db, &sb, 8) * 1e3;
        let (s, e) = concorde_mk::rig::wait(&b, flight)?;
        gpu::check_tripwire()?;
        let b2 = r.command_buffer()?;
        blit::encode_copy(&b2, &src, &dst, copy_bytes)?;
        let alone = gpu::run(&b2, "sil_side_cpu2")?;
        println!(
            "  CPU copy alone {cpu_alone:.2}, beside the blit {cpu_with:.2}; blit alone {:.2}, beside the CPU {:.2}",
            alone as f64 / 1e6,
            (e - s) as f64 / 1e6
        );
    }
    gpu::check_tripwire()?;
    println!("\nevery copy and fill checked");
    Ok(())
}
