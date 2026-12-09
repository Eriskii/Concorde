//! Cold-start benchmark: the study's minimal process (device + queue + one library + one dispatch + exit), before
//! and after the boot work, in fresh processes.
//!
//!     cargo run --release -p concorde-gpu --example bench_boot -- [runs=25] [warmup=3] [idle=0] [qos=1]
//!
//! Variants, interleaved round-robin so drift hits all alike; each sample is one fresh process timed from spawn to
//! exit (dyld, constructor, main, teardown included). macOS's shader cache is warm (the warmup rounds fill it).
//! `idle=<ms>` sleeps between spawns: 0 is the hot case, 300 lets the machine settle to idle clocks.
//!
//! - `before`: `MTLCreateSystemDefaultDevice`, serial: what `MetalContext::empty()` did before.
//! - `select`: `MetalContext::empty()` now, no boot: `MTLCopyAllDevices` via `select_device`, serial.
//! - `boot`: `boot_at_start!` (device thread from the constructor, four helper threads, the blit wake, the library
//!   built the moment the device exists), then `MetalContext::empty()` adopting it all.
//!
//! `qos=1` instead compares device creation while every core is busy (an `concorde-cpu` pool, as the CPU lexer and
//! parser will run in the boot window) with the workers at utility QoS against the default QoS.
//!
//! One binary serves all variants; `CONCORDE_BOOT=0` turns the constructor off for `before` and `select`.
//! A child can also be run by hand: `bench_boot child boot`.

#[path = "common/spawn.rs"]
mod spawn;

use std::time::{Duration, Instant};

use concorde_cpu::{Pool, PoolConfig, Qos};
use concorde_gpu::{LibrarySpec, MetalContext, boot};

concorde_gpu::boot_at_start!(specs);

const SRC: &str = "#include <metal_stdlib>\nusing namespace metal;\n\
    kernel void bench_fill(device uint* out [[buffer(0)]], uint gid [[thread_position_in_grid]]) { out[gid] = gid * 7u; }\n";
const TINY: LibrarySpec<'static> =
    LibrarySpec { label: "bench_tiny", sources: &[("bench_tiny.metal", SRC)], kernels: &["bench_fill"] };

fn specs() -> Vec<LibrarySpec<'static>> {
    vec![TINY]
}

/// How long the busy workers of the QoS variants spin: longer than the device boot.
const BUSY_MS: u64 = 15;

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

/// Keeps every core busy for `busy_ms` from the main thread, through an `concorde-cpu` pool whose workers run in `qos`:
/// the CPU stages of the boot window, minus the actual work.
fn busy_workers(qos: Qos, busy_ms: u64) {
    let pool = Pool::with_config(PoolConfig { qos: Some(qos), ..PoolConfig::default() });
    let until = Instant::now() + Duration::from_millis(busy_ms);
    pool.run(&|_| {
        while Instant::now() < until {
            std::hint::spin_loop();
        }
    });
    std::mem::forget(pool);
}

/// One fresh-process run: device, queue, library, pipeline, one dispatch, verify, exit.
fn child(variant: &str, extra: &[String]) {
    let t = Instant::now();
    match extra.first().map(String::as_str) {
        Some("spin=utility") => busy_workers(Qos::Utility, BUSY_MS),
        Some("spin=default") => busy_workers(Qos::Default, BUSY_MS),
        _ => {}
    }
    let mut ctx = match variant {
        "before" => {
            let device = objc2_metal::MTLCreateSystemDefaultDevice().expect("no device");
            let queue = objc2_metal::MTLDevice::newCommandQueue(&*device).expect("no queue");
            MetalContext::from_parts(device, queue, Default::default())
        }
        "select" | "boot" => MetalContext::empty().unwrap(),
        v => panic!("unknown variant {v}"),
    };
    assert_eq!(ctx.startup().boot, variant == "boot", "variant {variant} got the wrong kind of context");
    let ctx_ms = ms(t);
    ctx.declare_libraries(&[TINY]).unwrap();
    ctx.prewarm(&["bench_fill"]).unwrap();
    let pipeline_ms = ms(t);
    let out = ctx.alloc_buffer::<u32>(1024).unwrap();
    let batch = ctx.begin_batch().unwrap();
    batch.bind_pipeline(ctx.pipeline("bench_fill"));
    batch.set_buffer(0, &out);
    batch.dispatch_threads(1024, 256);
    batch.commit_and_wait().unwrap();
    assert_eq!(out.as_slice()[5], 35, "wrong result");
    println!("val main_to_context_ms {ctx_ms:.3}");
    println!("val main_to_pipeline_ms {pipeline_ms:.3}");
    println!("val main_to_done_ms {:.3}", ms(t));
    if variant == "boot" {
        println!("val boot_ctor_to_queue_ms {:.3}", boot::device().unwrap().ready_ms());
    }
    println!("val total_in_main_ms {:.3}", ms(t));
    std::process::exit(0);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("child") {
        return child(&args[2], &args[3..]);
    }
    let opt = |key: &str, default: usize| {
        args.iter().find_map(|a| a.strip_prefix(&format!("{key}="))?.parse().ok()).unwrap_or(default)
    };
    let (runs, warmup, idle_ms) = (opt("runs", 25), opt("warmup", 3), opt("idle", 0) as u64);
    let exe = std::env::current_exe().unwrap();
    let exe = exe.to_str().unwrap();
    let qos_table = opt("qos", 0) == 1;
    let off = [("CONCORDE_BOOT", "0")];
    let variants = if qos_table {
        vec![
            spawn::Variant::new("boot, CPUs idle", "boot", &[], &[]),
            spawn::Variant::new("boot, all cores busy, utility QoS", "boot", &["spin=utility"], &[]),
            spawn::Variant::new("boot, all cores busy, default QoS", "boot", &["spin=default"], &[]),
        ]
    } else {
        vec![
            spawn::Variant::new("before (CreateSystemDefault)", "before", &[], &off),
            spawn::Variant::new("select (CopyAllDevices)", "select", &[], &off),
            spawn::Variant::new("boot (ctor+helpers+wake)", "boot", &[], &[]),
        ]
    };
    let results = spawn::interleaved(exe, &variants, runs, warmup, idle_ms);
    spawn::check(&variants, &results);
    println!(
        "minimal process (device + queue + 1 library + 1 dispatch + exit), {runs} fresh processes per variant, idle gap {idle_ms} ms"
    );
    println!(
        "{:<36} {:>9} {:>9} {:>9}   {:>10} {:>10} {:>10} {:>10}",
        "variant", "median ms", "p90 ms", "min ms", "ctx", "pipeline", "done", "dev ready"
    );
    let base = spawn::summary(results[0].iter().map(|r| r.total_ms).collect()).0;
    for (v, rs) in variants.iter().zip(&results) {
        let (med, p90, min) = spawn::summary(rs.iter().map(|r| r.total_ms).collect());
        println!(
            "{:<36} {:>9.2} {:>9.2} {:>9.2}   {:>10.2} {:>10.2} {:>10.2} {:>10.2}   ({:+.2} ms vs first)",
            v.name,
            med,
            p90,
            min,
            spawn::val_median(rs, "main_to_context_ms"),
            spawn::val_median(rs, "main_to_pipeline_ms"),
            spawn::val_median(rs, "main_to_done_ms"),
            spawn::val_median(rs, "boot_ctor_to_queue_ms"),
            med - base
        );
    }
    println!("(ctx / pipeline / done: median ms from the start of main; dev ready: constructor to queue, boot only)");
    if qos_table {
        println!(
            "(the busy variants spin all cores for {BUSY_MS} ms from the start of main, so their totals include that)"
        );
    }
}
