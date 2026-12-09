//! Clock-pump demonstration: the GPU's clocks ramp over ~25 ms of continuous load (the first ~8 ms at about a fifth
//! of the speed), so real work submitted to an idle GPU runs slowly. The pump keeps the GPU busy while the CPU
//! finishes other work and the real work is not ready yet.
//!
//!     cargo run --release -p concorde-gpu --example bench_pump -- [runs=25] [warmup=3] [idle=250] [sweep=1] [handover=1]
//!
//! Every sample is one fresh process (boot constructor, device, library, pipeline). After the pipeline exists, the
//! process does `cpu` ms of fake CPU work (the work that is still left when the GPU is ready, spinning), then
//! commits `real` dispatches of a full-width ALU kernel (about 0.5 ms each at full clocks) and waits. The only
//! difference between the paired variants is `boot::pump_start()` at the start of `main`; a committed batch stops
//! the pump by itself. `load=all` runs the fake work on every core through an `concorde-cpu` pool (utility QoS),
//! as the CPU lexer and parser will in the boot window.
//!
//! `sweep=1` compares pump parameters (`pumpit`, `inflight`) at 12 ms of CPU work instead. `handover=1` measures
//! what handing over costs: how long a tiny kernel committed right after `pump_stop` waits before the GPU starts it.
//!
//! The measured number is spawn-to-exit wall time per fresh process; `gpu` is the real batch's GPU time. Samples
//! are `idle` ms apart (default 250): the clocks only start cold if the GPU was idle for about 200 ms, and a
//! back-to-back run would hide the effect because the previous process left them up.

#[path = "common/spawn.rs"]
mod spawn;

use std::time::{Duration, Instant};

use concorde_cpu::Pool;
use concorde_gpu::boot::PumpConfig;
use concorde_gpu::{GpuBuffer, LibrarySpec, MetalContext, boot};

concorde_gpu::boot_at_start!(specs);

const SRC: &str = "#include <metal_stdlib>
using namespace metal;
kernel void bench_burn(device float* out [[buffer(0)]], constant uint& iters [[buffer(1)]],
                       uint gid [[thread_position_in_grid]]) {
    float x = float(gid) * 1e-7f + 1.0f;
    float y = 0.5f;
    for (uint i = 0; i < iters; i++) {
        x = fma(x, 1.0000001f, y);
        y = fma(y, 0.9999999f, x * 1e-9f);
    }
    out[gid] = x + y;
}
";
const REAL: LibrarySpec<'static> =
    LibrarySpec { label: "bench_burn", sources: &[("bench_burn.metal", SRC)], kernels: &["bench_burn"] };

const GRID: usize = 1 << 20;
const ITERS: u32 = 360;

fn specs() -> Vec<LibrarySpec<'static>> {
    vec![REAL]
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

fn spin_until(until: Instant) {
    while Instant::now() < until {
        std::hint::spin_loop();
    }
}

/// Stops the pump, commits a one-thread kernel straight to the boot queue and reports how long the GPU took to
/// start it (`GPUStartTime` is on the uptime clock): the cost of handing over, with the pump's last queued buffers
/// ahead of the kernel, against waking an idle GPU.
fn handover(ctx: &MetalContext, out: &GpuBuffer<f32>) -> ! {
    use objc2_metal::*;
    let cmd = boot::device().unwrap().queue().commandBuffer().unwrap();
    let enc = cmd.computeCommandEncoder().unwrap();
    enc.setComputePipelineState(ctx.pipeline("bench_burn"));
    unsafe {
        enc.setBuffer_offset_atIndex(Some(out.raw()), 0, 0);
        enc.setBytes_length_atIndex(std::ptr::NonNull::from(&1u32).cast(), 4, 1);
    }
    let (grid, group) = (MTLSize { width: 256, height: 1, depth: 1 }, MTLSize { width: 256, height: 1, depth: 1 });
    enc.dispatchThreads_threadsPerThreadgroup(grid, group);
    enc.endEncoding();
    let stats = boot::pump_stop();
    let t_commit = spawn::now_ns();
    cmd.commit();
    cmd.waitUntilCompleted();
    let t_done = spawn::now_ns();
    println!("val start_delay_ms {:.3}", cmd.GPUStartTime() * 1e3 - t_commit as f64 / 1e6);
    println!("val commit_to_done_ms {:.3}", (t_done - t_commit) as f64 / 1e6);
    println!("val pump_command_buffers {}", stats.command_buffers);
    std::process::exit(0);
}

fn child(args: &[String]) {
    let get = |key: &str| args.iter().find_map(|a| a.strip_prefix(&format!("{key}="))).unwrap_or("0");
    let (cpu, pump, real): (f64, bool, usize) =
        (get("cpu").parse().unwrap(), get("pump") == "1", get("real").parse().unwrap());
    let t0 = Instant::now();
    // The boot-window pool: started before the device exists, workers at utility QoS.
    let pool = (get("load") == "all").then(|| Pool::new(std::thread::available_parallelism().unwrap().get()));
    if pump {
        let d = PumpConfig::default();
        let num = |key: &str, default: u64| get(key).parse().unwrap_or(default);
        let (iters, inflight) = (num("pumpit", d.iters as u64) as u32, num("inflight", d.inflight as u64) as usize);
        boot::pump_start_with(PumpConfig { iters, inflight, ..d });
    }
    let mut ctx = MetalContext::empty().unwrap();
    ctx.declare_libraries(&[REAL]).unwrap();
    ctx.prewarm(&["bench_burn"]).unwrap();
    let out = ctx.alloc_buffer::<f32>(GRID).unwrap();
    let ready_ms = ms(t0);

    // The CPU work that is left after the GPU is ready.
    let until = Instant::now() + Duration::from_secs_f64(cpu / 1000.0);
    match &pool {
        Some(p) => p.run(&|_| spin_until(until)),
        None => spin_until(until),
    }

    if get("handover") == "1" {
        handover(&ctx, &out);
    }
    let t = Instant::now();
    let batch = ctx.begin_batch().unwrap();
    batch.bind_pipeline(ctx.pipeline("bench_burn"));
    batch.set_buffer(0, &out);
    batch.set_bytes(1, &ITERS);
    for _ in 0..real {
        batch.dispatch_threads(GRID, 256);
    }
    let pending = batch.commit();
    let gpu_ms = pending.wait().unwrap();
    let stats = boot::pump_stats();
    println!("val ready_ms {ready_ms:.3}");
    println!("val real_gpu_ms {gpu_ms:.3}");
    println!("val real_wall_ms {:.3}", ms(t));
    println!("val pump_command_buffers {}", stats.command_buffers);
    if pump {
        println!("val pump_first_commit_ms {:.3}", stats.first_commit_ms);
    }
    std::process::exit(0);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("child") {
        return child(&args[3..]);
    }
    let opt = |key: &str, default: usize| {
        args.iter().find_map(|a| a.strip_prefix(&format!("{key}="))?.parse().ok()).unwrap_or(default)
    };
    let (runs, warmup, idle_ms) = (opt("runs", 25), opt("warmup", 3), opt("idle", 250) as u64);
    let exe = std::env::current_exe().unwrap();
    let exe = exe.to_str().unwrap();

    let (sweep, handover_mode) = (opt("sweep", 0) == 1, opt("handover", 0) == 1);
    let mut variants = Vec::new();
    let mut add = |label: String, args: &[String]| {
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        variants.push(spawn::Variant::new(&label, "pump", &args, &[]));
    };
    if handover_mode {
        for cpu in [4, 12, 25] {
            for pump in [0, 1] {
                let a = [format!("cpu={cpu}"), "handover=1".to_string(), "real=1".to_string(), format!("pump={pump}")];
                add(format!("hand over after {cpu:>2} ms, pump {}", if pump == 1 { "on " } else { "off" }), &a);
            }
        }
    } else if sweep {
        // Pump parameters at 12 ms of CPU work, against pump off: (loop iterations per thread, queued buffers).
        let base = ["cpu=12".to_string(), "real=14".to_string(), "load=1".to_string()];
        add("pump off".to_string(), &[&base[..], &["pump=0".to_string()]].concat());
        for (it, inflight) in [(30, 3), (45, 2), (90, 2), (180, 2), (90, 3), (90, 1)] {
            let args = [&base[..], &["pump=1".to_string(), format!("pumpit={it}"), format!("inflight={inflight}")]];
            add(format!("pump on, {it:>3} iters, {inflight} queued"), &args.concat());
        }
    } else {
        // (cpu ms, real dispatches, load) rows, each with pump off then on.
        let rows: [(u32, u32, &str); 8] = [
            (0, 14, "1"),
            (4, 14, "1"),
            (12, 14, "1"),
            (25, 14, "1"),
            (12, 14, "all"),
            (25, 14, "all"),
            (12, 4, "1"),
            (4, 4, "1"),
        ];
        for &(cpu, real, load) in &rows {
            for pump in [0, 1] {
                let args =
                    [format!("cpu={cpu}"), format!("real={real}"), format!("load={load}"), format!("pump={pump}")];
                let on = if pump == 1 { "on " } else { "off" };
                add(format!("cpu {cpu:>2} ms, {real:>2} real, load {load:<3}, pump {on}"), &args);
            }
        }
    }
    let results = spawn::interleaved(exe, &variants, runs, warmup, idle_ms);
    spawn::check(&variants, &results);
    println!("clock pump, {runs} fresh processes per variant (spawn to exit), idle gap {idle_ms} ms");
    if handover_mode {
        println!("a one-thread kernel committed right after the pump stopped:");
        for (v, rs) in variants.iter().zip(&results) {
            println!(
                "{:<30} GPU starts {:>6.3} ms after commit, done {:>6.3} ms after commit  ({:.0} pump buffers)",
                v.name,
                spawn::val_median(rs, "start_delay_ms"),
                spawn::val_median(rs, "commit_to_done_ms"),
                spawn::val_median(rs, "pump_command_buffers")
            );
        }
        return;
    }
    println!(
        "{:<42} {:>9} {:>9} {:>9}  {:>8} {:>8} {:>7} {:>7}",
        "variant", "median ms", "p90 ms", "min ms", "gpu ms", "ready ms", "pump cb", "1st cb"
    );
    for (i, (v, rs)) in variants.iter().zip(&results).enumerate() {
        let (med, p90, min) = spawn::summary(rs.iter().map(|r| r.total_ms).collect());
        print!(
            "{:<42} {:>9.2} {:>9.2} {:>9.2}  {:>8.2} {:>8.2} {:>7.0} {:>7.2}",
            v.name,
            med,
            p90,
            min,
            spawn::val_median(rs, "real_gpu_ms"),
            spawn::val_median(rs, "ready_ms"),
            spawn::val_median(rs, "pump_command_buffers"),
            spawn::val_median(rs, "pump_first_commit_ms")
        );
        let base = if sweep { (i > 0).then_some(0) } else { (i % 2 == 1).then_some(i - 1) };
        if let Some(b) = base {
            let off = spawn::summary(results[b].iter().map(|r| r.total_ms).collect());
            print!("   pump saves {:+.2} ms median, {:+.2} ms p90", off.0 - med, off.1 - p90);
        }
        println!();
    }
}
