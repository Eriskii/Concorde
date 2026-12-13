//! Item-position expansion of core + alloc + std (+ cfg_if), CPU interpreters versus the Metal ones.
//!
//! ```text
//! cargo run --release -p concorde-expand --example bench_expand -- [--runs 3] [--cold-shaders] [--cpu-only]
//!     [--cpu-runs N] [--variants default,eager] [--pool THREADS[,SPIN_US]] [--quiet]
//! ```
//!
//! Loading (reading, lexing, header-parsing every file) is not part of the numbers: the loader owns it. What is timed
//! is `Expander::start` (cfg stripping, macro definitions compiled to bytecode) and the rounds: expand (CPU
//! interpreters, or upload + three kernels + readback), parse of the outputs (the CPU parser of concorde-syntax, on all
//! cores), merge and scan. The first GPU run is the cold-clocks one; later runs in the same process are warm.

#[path = "../tests/support/corpus.rs"]
mod corpus;

use concorde_expand::driver::{Expander, RoundStats};
use concorde_expand::gpu::{self, GpuBackend, GpuCaps, GpuExpander};
use concorde_gpu::MetalContext;
use std::time::Instant;

fn specs() -> Vec<&'static corpus::CrateSpec> {
    vec![&corpus::CORE, &corpus::ALLOC, &corpus::CFG_IF, &corpus::STD]
}

fn summary(label: &str, start_ms: f64, wall_ms: f64, stats: &[RoundStats], ex: &Expander) {
    let sum = |f: fn(&RoundStats) -> f64| stats.iter().map(f).sum::<f64>();
    let inv: usize = stats.iter().map(|s| s.invocations).sum();
    let der: usize = stats.iter().map(|s| s.derives).sum();
    let toks: usize = stats.iter().map(|s| s.tokens).sum();
    println!(
        "{label:<22} start {start_ms:6.1} ms | rounds {:2} | wall {wall_ms:7.1} ms = expand {:6.1} (macro_rules {:6.1}, builtins {:4.1}, derives {:5.1}) + parse {:6.1} + merge/scan {:5.1} | {inv} macro invocations, {der} derives, {toks} tokens out, {} on the CPU, {} diagnostics",
        stats.len(),
        sum(|s| s.expand_ms),
        sum(|s| s.rules_ms),
        sum(|s| s.builtin_ms),
        sum(|s| s.derive_ms),
        sum(|s| s.parse_ms),
        sum(|s| s.scan_ms),
        stats.iter().map(|s| s.fallbacks).sum::<usize>(),
        ex.diags.len()
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let runs: usize =
        args.iter().position(|a| a == "--runs").and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(3);
    let min_jobs: usize = args
        .iter()
        .position(|a| a == "--min-jobs")
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(256);
    let cold_shaders = args.iter().any(|a| a == "--cold-shaders");

    // CPU interpreters. `--variants default,eager` runs the variants alternately (so machine load hits them alike) and
    // reports medians; `--pool threads[,spin_us]` gives the expander a pool of its own, `CONCORDE_THREADS` the parser's
    // threads.
    let cpu_only = args.iter().any(|a| a == "--cpu-only");
    let gpu_only = args.iter().any(|a| a == "--gpu-only");
    let cpu_runs: usize = args
        .iter()
        .position(|a| a == "--cpu-runs")
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(runs.min(2));
    let variants: Vec<String> = args
        .iter()
        .position(|a| a == "--variants")
        .and_then(|i| args.get(i + 1))
        .map(|v| v.split(',').map(|x| x.to_string()).collect())
        .unwrap_or_else(|| vec!["default".to_string()]);
    let mut res: Vec<Vec<[f64; 6]>> = vec![vec![]; variants.len()];
    if !gpu_only {
        for r in 0..cpu_runs {
            for (vi, v) in variants.iter().enumerate() {
                let mut c = corpus::load(&specs());
                if r == 0 && vi == 0 {
                    // What `Expander::new` pays once for the text index of the symbol table.
                    let mut s = concorde_expand::tok::Symbols::new(c.ex.syms.lo.clone(), c.ex.syms.hi.clone());
                    let t = Instant::now();
                    s.prepare(&c.ex.src);
                    println!("symbol index of {} symbols: {:.2} ms", s.len(), t.elapsed().as_secs_f64() * 1e3);
                }
                if let Some(p) = args.iter().position(|a| a == "--pool").and_then(|i| args.get(i + 1)) {
                    let mut it = p.split(',');
                    let threads: usize = it.next().unwrap().parse().unwrap();
                    let spin_us: u64 = it.next().map_or(20000, |x| x.parse().unwrap());
                    let cfg = concorde_cpu::PoolConfig {
                        threads,
                        spin: std::time::Duration::from_micros(spin_us),
                        ..Default::default()
                    };
                    c.ex.pool = Box::leak(Box::new(concorde_cpu::Pool::with_config(cfg)));
                }
                c.ex.opts.defer_bodies = !v.contains("eager");
                let t = Instant::now();
                c.ex.start();
                let start_ms = t.elapsed().as_secs_f64() * 1e3;
                let t = Instant::now();
                c.ex.run(&mut c.syn, 64).unwrap();
                let wall = t.elapsed().as_secs_f64() * 1e3;
                let sum = |f: fn(&RoundStats) -> f64| c.ex.stats.iter().map(f).sum::<f64>();
                let toks: usize = c.ex.stats.iter().map(|s| s.tokens).sum();
                res[vi].push([
                    start_ms + wall,
                    start_ms,
                    sum(|s| s.expand_ms),
                    sum(|s| s.parse_ms),
                    sum(|s| s.scan_ms),
                    toks as f64,
                ]);
                if r == 0 && !args.iter().any(|a| a == "--quiet") {
                    summary(&format!("CPU {v}"), start_ms, wall, &c.ex.stats, &c.ex);
                    for s in c.ex.stats.iter().take(6) {
                        println!(
                            "  round {:2}: {:5} invocations {:4} derives {:8} tokens   expand {:6.2} ms  parse {:6.2} ms  scan {:5.2} ms",
                            s.round, s.invocations, s.derives, s.tokens, s.expand_ms, s.parse_ms, s.scan_ms
                        );
                    }
                }
            }
        }
        for (vi, v) in variants.iter().enumerate() {
            let med = |k: usize| {
                let mut x: Vec<f64> = res[vi].iter().map(|r| r[k]).collect();
                x.sort_by(|a, b| a.partial_cmp(b).unwrap());
                x[x.len() / 2]
            };
            let min = res[vi].iter().map(|r| r[0]).fold(f64::MAX, f64::min);
            println!(
                "CPU {v:<14} {} runs: total median {:5.1} ms (min {min:5.1}) = start {:4.1} + expand {:5.1} + parse {:5.1} + merge/scan {:4.1}   ({:.0} tokens)",
                res[vi].len(),
                med(0),
                med(1),
                med(2),
                med(3),
                med(4),
                med(5)
            );
        }
    }
    if cpu_only {
        return;
    }

    // Metal interpreters.
    let mut ctx = MetalContext::empty().unwrap();
    if cold_shaders {
        ctx.set_source_salt(Some(format!("b{}", std::process::id())));
    }
    gpu::register(&mut ctx).unwrap();
    let t = Instant::now();
    ctx.prewarm(&["exp_match", "exp_plan", "exp_write"]).unwrap();
    println!(
        "shader build ({}): {:.0} ms wall",
        if cold_shaders { "cold, salted" } else { "OS shader cache" },
        t.elapsed().as_secs_f64() * 1e3
    );
    if cold_shaders {
        println!("{}", ctx.report());
    }
    for r in 0..runs {
        let mut c = corpus::load(&specs());
        let t = Instant::now();
        c.ex.start();
        let start_ms = t.elapsed().as_secs_f64() * 1e3;
        let cap = c.ex.toks.len() + 6_000_000;
        let g = GpuExpander::new(&ctx, GpuCaps::default(), cap).unwrap();
        let mut backend = GpuBackend { gpu: g, min_jobs };
        let t = Instant::now();
        c.ex.run_with(&mut c.syn, 64, Some(&mut backend)).unwrap();
        let wall = t.elapsed().as_secs_f64() * 1e3;
        summary(
            &format!("GPU run {r}{}", if r == 0 { " (cold clocks)" } else { " (warm)" }),
            start_ms,
            wall,
            &c.ex.stats,
            &c.ex,
        );
        if r + 1 == runs {
            for s in c.ex.stats.iter().take(5) {
                println!(
                    "  round {:2}: {:5} invocations {:8} tokens   expand {:6.2} ms  parse {:6.2} ms",
                    s.round, s.invocations, s.tokens, s.expand_ms, s.parse_ms
                );
            }
        }
        let g = &backend.gpu;
        println!(
            "  kernels: upload {:.2} ms (host copy of tokens), match {:.2}, plan {:.2}, write {:.2}, host {:.2} ms (GPU time per batch, rounds summed)",
            g.times.upload_ms, g.times.match_ms, g.times.plan_ms, g.times.write_ms, g.times.host_ms
        );
    }
}
