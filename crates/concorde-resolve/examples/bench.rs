//! Benchmark of the GPU resolution of the std graph.
//!
//! `bench warm [runs]`   : repeated runs in one process (warm clocks, warm pipelines): per-stage GPU and wall times.
//! `bench cold`          : one fresh process: device, pipelines, first run with idle clocks (`--idle MS` first).
//! `bench fresh [n]`     : runs `cold` n times in fresh processes and prints medians.
//! Stage times are differences of runs that stop after each stage (`CONCORDE_RESOLVE_STOP`).
use concorde_resolve::harness::{Corpus, Stack, stdgraph};
use std::time::Instant;

const ALL: [&str; 18] = [
    "core",
    "compiler_builtins",
    "alloc",
    "libc",
    "unwind",
    "cfg_if",
    "hashbrown",
    "std_detect",
    "rustc_demangle",
    "adler2",
    "miniz_oxide",
    "memchr",
    "gimli",
    "object",
    "addr2line",
    "panic_abort",
    "panic_unwind",
    "std",
];

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn once(stack: &Stack, corpus: &Corpus) -> (f64, f64, f64, f64) {
    let t = Instant::now();
    let r = concorde_resolve::resolve_headers(&stack.ctx, &corpus.input()).unwrap();
    let wall = t.elapsed().as_secs_f64() * 1e3;
    (wall, r.stats.gpu_ms.iter().sum(), r.stats.alloc_ms, r.stats.rounds as f64)
}

fn warm(runs: usize) {
    let stack = Stack::new().unwrap();
    let corpus = Corpus::build(&stack, stdgraph::std_graph(Some(&ALL))).unwrap();
    stack.ctx.prewarm(&concorde_resolve::kernel_names()).unwrap();
    println!("{} nodes, {} files", corpus.parsed.ast.n_nodes, corpus.parsed.paths.len());
    let names =
        ["select", "classify+scans", "defs+conts+vis", "entries", "import prep", "sort+segments", "rounds", "paths"];
    let mut prev = (0.0, 0.0);
    for stop in 1..=8 {
        let v = if stop == 8 { "0".to_string() } else { stop.to_string() };
        unsafe { std::env::set_var("CONCORDE_RESOLVE_STOP", v) };
        let (mut gpu, mut wall) = (Vec::new(), Vec::new());
        for i in 0..runs + 3 {
            let (w, g, _, _) = once(&stack, &corpus);
            if i >= 3 {
                gpu.push(g);
                wall.push(w);
            }
        }
        let (g, w) = (median(&mut gpu), median(&mut wall));
        let stage = if stop == 7 { "rounds" } else { names[(stop - 1).min(7)] };
        let stage = if stop == 8 { "paths" } else { stage };
        println!(
            "through {:<16} gpu {:>7.3} ms (+{:>6.3})  wall {:>7.3} ms (+{:>6.3})",
            stage,
            g,
            g - prev.0,
            w,
            w - prev.1
        );
        prev = (g, w);
    }
    for _ in 0..5 {
        let t = Instant::now();
        let r = concorde_resolve::resolve_headers(&stack.ctx, &corpus.input()).unwrap();
        let wall = t.elapsed().as_secs_f64() * 1e3;
        println!(
            "full run: wall {wall:.3} = alloc {:.3} + encode(rest) {:.3} + wait/other {:.3}; gpu {:.3}",
            r.stats.alloc_ms,
            r.stats.encode_ms - r.stats.alloc_ms,
            wall - r.stats.encode_ms,
            r.stats.gpu_ms.iter().sum::<f64>()
        );
    }
    let r = concorde_resolve::resolve_headers(&stack.ctx, &corpus.input()).unwrap();
    println!(
        "rounds that changed something: {} (batches {}, lenient {})",
        r.stats.rounds,
        r.stats.gpu_ms.len(),
        r.stats.lenient_pass
    );
}

fn cpu(runs: usize) {
    let stack = Stack::new().unwrap();
    let corpus = Corpus::build(&stack, stdgraph::std_graph(Some(&ALL))).unwrap();
    let input = corpus.input();
    for with_paths in [false, true] {
        let mut v = Vec::new();
        for i in 0..runs + 2 {
            let r = concorde_resolve::cpu::resolve_cpu(&input, with_paths);
            if i >= 2 {
                v.push(r.times);
            }
        }
        let med = |f: fn(&concorde_resolve::cpu::CpuTimes) -> f64| {
            let mut x: Vec<f64> = v.iter().map(f).collect();
            median(&mut x)
        };
        println!(
            "CPU 1 thread, paths={with_paths}: total {:.3} ms = scan {:.3} + defs {:.3} + entries {:.3} + sort {:.3} + imports {:.3} + paths {:.3}",
            med(|t| t.total),
            med(|t| t.scan),
            med(|t| t.defs),
            med(|t| t.entries),
            med(|t| t.sort),
            med(|t| t.imports),
            med(|t| t.paths)
        );
    }
}

fn cold(idle_ms: u64) {
    // Setup outside the timing: the sources are lexed and parsed by a separate context (the pipeline's earlier stages).
    let stack = Stack::new().unwrap();
    let corpus = Corpus::build(&stack, stdgraph::std_graph(Some(&ALL))).unwrap();
    drop(stack);
    // Timed: a fresh context (device creation, queue), pipelines, first run.
    let t0 = Instant::now();
    let mut ctx = concorde_gpu::MetalContext::empty().unwrap();
    let t_dev = t0.elapsed().as_secs_f64() * 1e3;
    concorde_resolve::register(&mut ctx).unwrap();
    let t1 = Instant::now();
    ctx.prewarm(&concorde_resolve::kernel_names()).unwrap();
    let t_pipe = t1.elapsed().as_secs_f64() * 1e3;
    if idle_ms > 0 {
        std::thread::sleep(std::time::Duration::from_millis(idle_ms));
    }
    // The arena must live in this context: re-run the parse here is not needed, buffers are shared-memory buffers.
    let t2 = Instant::now();
    let r = concorde_resolve::resolve_headers(&ctx, &corpus.input()).unwrap();
    let t_run = t2.elapsed().as_secs_f64() * 1e3;
    println!(
        "COLD device={t_dev:.2} pipelines={t_pipe:.2} run={t_run:.3} gpu={:.3} alloc={:.3} encode={:.3} rounds={}",
        r.stats.gpu_ms.iter().sum::<f64>(),
        r.stats.alloc_ms,
        r.stats.encode_ms,
        r.stats.rounds
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("cpu") => cpu(args.get(1).and_then(|v| v.parse().ok()).unwrap_or(15)),
        Some("warm") => warm(args.get(1).and_then(|v| v.parse().ok()).unwrap_or(15)),
        Some("cold") => cold(
            args.iter()
                .position(|a| a == "--idle")
                .and_then(|i| args.get(i + 1))
                .and_then(|v| v.parse().ok())
                .unwrap_or(0),
        ),
        Some("fresh") => {
            let n: usize = args.get(1).and_then(|v| v.parse().ok()).unwrap_or(10);
            let idle = args.iter().position(|a| a == "--idle").and_then(|i| args.get(i + 1)).cloned();
            let exe = std::env::current_exe().unwrap();
            let (mut dev, mut pipe, mut run, mut gpu) = (vec![], vec![], vec![], vec![]);
            for _ in 0..n {
                let mut cmd = std::process::Command::new(&exe);
                cmd.arg("cold");
                if let Some(i) = &idle {
                    cmd.args(["--idle", i]);
                }
                let out = String::from_utf8(cmd.output().unwrap().stdout).unwrap();
                let line = out.lines().find(|l| l.starts_with("COLD")).expect("child failed");
                let get = |k: &str| {
                    line.split_whitespace().find_map(|w| w.strip_prefix(k)).and_then(|v| v.parse::<f64>().ok()).unwrap()
                };
                dev.push(get("device="));
                pipe.push(get("pipelines="));
                run.push(get("run="));
                gpu.push(get("gpu="));
            }
            println!(
                "fresh process x{n} (median): device {:.2} ms, pipelines {:.2} ms, first run {:.3} ms (gpu {:.3})",
                median(&mut dev),
                median(&mut pipe),
                median(&mut run),
                median(&mut gpu)
            );
        }
        _ => eprintln!("usage: bench warm|cold|fresh"),
    }
}
