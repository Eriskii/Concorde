//! Zero-copy file I/O vs the copying route. Page cache is warm in every row (the files were just written), so this
//! measures the CPU/GPU side, not the disk. `cargo run --release -p concorde-gpu --example bench_mmap`.

use std::io::Read;
use std::path::Path;
use std::time::Instant;

use concorde_gpu::MetalContext;
use concorde_gpu::ops::encode_iota_u32;
use concorde_gpu::reduce::{ReduceOp, encode_reduce_u32};

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

fn best<F: FnMut() -> f64>(mut f: F) -> f64 {
    (0..7).map(|_| f()).fold(f64::MAX, f64::min)
}

/// Many small files (like rust-src): sequential read loop into one buffer vs `load_files`.
fn bench_many_files(ctx: &MetalContext, dir: &Path) {
    let count = 2000;
    let size = 20 * 1024;
    let paths: Vec<_> = (0..count).map(|i| dir.join(format!("small-{i}.rs"))).collect();
    for (i, p) in paths.iter().enumerate() {
        std::fs::write(p, vec![(i % 251) as u8; size + (i % 7) * 100]).unwrap();
    }
    let total: usize = paths.iter().map(|p| std::fs::metadata(p).unwrap().len() as usize).sum();
    println!("\n--- {count} small files, {:.1} MiB total ---", total as f64 / 1048576.0);
    let seq = best(|| {
        let t = Instant::now();
        let mut buf = ctx.alloc_buffer::<u8>(total).unwrap();
        let mut at = 0;
        for p in &paths {
            let mut f = std::fs::File::open(p).unwrap();
            let n = f.metadata().unwrap().len() as usize;
            f.read_exact(&mut buf.as_mut_slice()[at..at + n]).unwrap();
            at += n;
        }
        ms(t)
    });
    println!("  sequential open+read loop into one GPU buffer: {seq:>8.3}");
    for threads in [1usize, 2, 4, 8] {
        let t_best = best(|| {
            let t = Instant::now();
            let loaded = ctx.load_files(&paths, threads).unwrap();
            assert_eq!(loaded.file_start.len(), count + 1);
            ms(t)
        });
        println!("  load_files, {threads} thread(s): {t_best:>8.3}");
    }
    for p in &paths {
        std::fs::remove_file(p).unwrap();
    }
}

fn main() {
    let mut ctx = MetalContext::empty().unwrap();
    concorde_gpu::register_all(&mut ctx).unwrap();
    ctx.prewarm(&["reduce_sum_u32", "ops_iota_u32", "ops_plan_chain"]).unwrap();
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../target/bench-mmap"));
    std::fs::create_dir_all(dir).unwrap();
    println!("best of 7, warm page cache; times in ms");
    bench_many_files(&ctx, dir);
    for mb in [4usize, 64, 512] {
        let words = (mb << 20) / 4;
        let path = dir.join(format!("in-{mb}.bin"));
        let data: Vec<u32> = (0..words as u32).collect();
        std::fs::write(&path, data.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        let sum = ctx.alloc_zeroed::<u32>(1).unwrap();
        let gpu_sum = |view: &concorde_gpu::GpuBuffer<u32>| {
            let t = Instant::now();
            let b = ctx.begin_batch().unwrap();
            encode_reduce_u32(&ctx, &b, ReduceOp::Sum, view, &sum, words).unwrap();
            b.commit_and_wait().unwrap();
            ms(t)
        };
        println!("\n--- {mb} MiB ---");
        let copy_route = best(|| {
            let t = Instant::now();
            let bytes = std::fs::read(&path).unwrap();
            let buf = ctx.upload_slice(&bytes).unwrap();
            let load = ms(t);
            drop(buf);
            load
        });
        let read_into = best(|| {
            let t = Instant::now();
            let mut buf = ctx.alloc_buffer::<u8>(mb << 20).unwrap();
            std::fs::File::open(&path).unwrap().read_exact(buf.as_mut_slice()).unwrap();
            let load = ms(t);
            drop(buf);
            load
        });
        let mapped = best(|| {
            let t = Instant::now();
            let buf = ctx.map_file(&path).unwrap();
            let load = ms(t);
            drop(buf);
            load
        });
        println!(
            "  input load: fs::read + upload_slice (2 copies) {copy_route:>8.3} | read_exact into GPU buffer (1 copy) {read_into:>8.3} | map_file (0 copies) {mapped:>8.3}"
        );
        let mapped_view = ctx.map_file(&path).unwrap().reinterpret::<u32>();
        let first = gpu_sum(&mapped_view);
        let again = best(|| gpu_sum(&mapped_view));
        let copied = ctx.upload_slice(&data).unwrap();
        let again_copy = best(|| gpu_sum(&copied));
        println!(
            "  GPU reduce over the data (begin..wait): mapped, first touch {first:>8.3} | mapped, repeat {again:>8.3} | copied buffer {again_copy:>8.3}"
        );
        assert_eq!(sum.as_slice()[0], data.iter().fold(0u32, |a, &x| a.wrapping_add(x)));

        // Where does the first-touch cost go? Fault the pages in on the CPU first (one thread / all cores) and see
        // what is left for the GPU.
        for threads in [0usize, 1, 4, 10] {
            let mut results = vec![];
            for _ in 0..5 {
                let buf = ctx.map_file(&path).unwrap();
                let view = buf.reinterpret::<u32>();
                let t = Instant::now();
                if threads > 0 {
                    let bytes = buf.as_slice();
                    let chunk = bytes.len().div_ceil(threads).next_multiple_of(16384);
                    std::thread::scope(|s| {
                        for part in bytes.chunks(chunk) {
                            s.spawn(move || part.iter().step_by(16384).fold(0u8, |a, &x| a ^ x));
                        }
                    });
                }
                let touch = ms(t);
                let gpu = gpu_sum(&view);
                results.push((touch + gpu, touch, gpu));
            }
            results.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
            let (total, touch, gpu) = results[0];
            let label = if threads == 0 {
                "no CPU pre-touch".to_string()
            } else {
                format!("CPU pre-touch, {threads} thread(s)")
            };
            println!("  fresh mapping, first GPU use: {label:<26} touch {touch:>8.3} + gpu {gpu:>8.3} = {total:>8.3}");
        }
        for threads in [1usize, 2, 4, 8, 10] {
            let t_best = best(|| {
                use std::os::unix::fs::FileExt;
                let t = Instant::now();
                let mut buf = ctx.alloc_buffer::<u8>(mb << 20).unwrap();
                let file = std::fs::File::open(&path).unwrap();
                let chunk = (mb << 20).div_ceil(threads).next_multiple_of(16384);
                std::thread::scope(|s| {
                    for (i, part) in buf.as_mut_slice().chunks_mut(chunk).enumerate() {
                        let file = &file;
                        s.spawn(move || file.read_exact_at(part, (i * chunk) as u64).unwrap());
                    }
                });
                let load = ms(t);
                drop(buf);
                load
            });
            println!("  parallel pread into a fresh GPU buffer, {threads:>2} thread(s): {t_best:>8.3}");
        }
        let out_path = dir.join(format!("out-{mb}.bin"));
        let write_copy = best(|| {
            let t = Instant::now();
            let buf = ctx.alloc_buffer::<u32>(words).unwrap();
            let b = ctx.begin_batch().unwrap();
            encode_iota_u32(&ctx, &b, &buf, words, 0).unwrap();
            b.commit_and_wait().unwrap();
            let gpu_done = ms(t);
            let bytes = &buf.reinterpret::<u8>();
            std::fs::write(&out_path, bytes.as_slice()).unwrap();
            let total = ms(t);
            let _ = gpu_done;
            total
        });
        let write_mapped = best(|| {
            let t = Instant::now();
            let out = ctx.create_output_file(&out_path, mb << 20).unwrap();
            let view = out.buffer().reinterpret::<u32>();
            let b = ctx.begin_batch().unwrap();
            encode_iota_u32(&ctx, &b, &view, words, 0).unwrap();
            b.commit_and_wait().unwrap();
            drop(view);
            out.finish(mb << 20, 0o755).unwrap();
            ms(t)
        });
        println!(
            "  output (GPU fill, then file complete on disk path): alloc + GPU + fs::write {write_copy:>8.3} | create_output_file + GPU + finish {write_mapped:>8.3}"
        );
        let check = std::fs::read(&out_path).unwrap();
        assert_eq!(&check[..8], &[0, 0, 0, 0, 1, 0, 0, 0]);
        assert_eq!(check.len(), mb << 20);
        std::fs::remove_file(&path).unwrap();
        std::fs::remove_file(&out_path).unwrap();
    }
}
