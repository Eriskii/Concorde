//! Benchmark of the CPU parser on core+alloc+std (or any directory): cold wall time per fresh process.
//!
//! The tokens of the corpus are lexed once by the GPU lexer into a cache file (`make-cache`). Every measured run is a
//! fresh process that reads the cache into memory (outside the timing), creates no Metal device at all, and times
//! the pool creation and one `CpuParser::parse` (the device-boot window has no device either).
//!
//! ```text
//! cargo run --release -p concorde-syntax --example cpu_bench -- make-cache FILE [dir..]
//! cargo run --release -p concorde-syntax --example cpu_bench -- fresh FILE [--runs 20] [--threads 1,4,8,12,18] [--prefault] [--coarse] [--bodies]
//! cargo run --release -p concorde-syntax --example cpu_bench -- run FILE [--threads N] [--repeat K] [--coarse] [--prefault] [--bodies]
//! cargo run --release -p concorde-syntax --example cpu_bench -- profile FILE [--bodies] [--pcs]
//! ```
//!
//! With `--bodies`, every run also parses all bodies (`CpuParser::parse_bodies` with `Select::All`, repeated until
//! the body table is empty) after the header parse and times that separately.

#[path = "../tests/cpu_support/mod.rs"]
mod cpu_support;

use concorde_syntax::bodies::Select;
use concorde_syntax::cpu::{CpuOptions, CpuParser, CpuSyntax, Pool};
use concorde_syntax::grammar;
use cpu_support::{Gpu, Host, core_alloc_std, rs_files};
use std::time::Instant;

fn write_cache(path: &str, h: &Host) {
    let mut out: Vec<u8> = Vec::new();
    for v in [h.n() as u32, h.n_files() as u32] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&h.kind);
    out.extend_from_slice(&h.flags);
    for v in [&h.lo, &h.aux, &h.file_start] {
        v.iter().for_each(|x| out.extend_from_slice(&x.to_le_bytes()));
    }
    std::fs::write(path, out).unwrap();
}

fn read_cache(path: &str) -> Host {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e} (run make-cache first)"));
    let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let (n, nf) = (u32_at(0) as usize, u32_at(4) as usize);
    let words = |off: usize, len: usize| (0..len).map(|i| u32_at(off + 4 * i)).collect::<Vec<u32>>();
    let kind = b[8..8 + n].to_vec();
    let flags = b[8 + n..8 + 2 * n].to_vec();
    let o = 8 + 2 * n;
    Host { kind, flags, lo: words(o, n), aux: words(o + 4 * n, n), file_start: words(o + 8 * n, nf + 1) }
}

fn arg<T: std::str::FromStr>(args: &[String], name: &str, default: T) -> T {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn percentile(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() as f64 - 1.0) * p).round() as usize]
}

/// Parses every body, and the bodies of items found inside them, until none is left.
fn all_bodies(parser: &CpuParser, pool: &Pool, h: &Host, cpu: CpuSyntax, opts: &CpuOptions) -> (CpuSyntax, usize) {
    parser.parse_all_bodies(pool, &h.tokens(), cpu, opts).unwrap()
}

fn run_once(args: &[String]) {
    let h = read_cache(&args[1]);
    let threads: usize = arg(args, "--threads", 18);
    let repeat: usize = arg(args, "--repeat", 1);
    let coarse = args.iter().any(|a| a == "--coarse");
    let t0 = Instant::now();
    let program = grammar::build().unwrap();
    let grammar_us = t0.elapsed().as_secs_f64() * 1e6;
    let t0 = Instant::now();
    let parser = CpuParser::new(&program).unwrap();
    let setup_us = t0.elapsed().as_secs_f64() * 1e6;
    let t0 = Instant::now();
    let pool = Pool::new(threads);
    let pool_us = t0.elapsed().as_secs_f64() * 1e6;
    let prefault = args.iter().any(|a| a == "--prefault");
    let opts = if coarse { CpuOptions::coarse() } else { CpuOptions::exact() };
    let bodies = args.iter().any(|a| a == "--bodies");
    for r in 0..repeat {
        let mut prefault_us = 0.0;
        if prefault {
            let t0 = Instant::now();
            parser.prefault(&pool, h.n(), h.n_files(), &opts).unwrap();
            prefault_us = t0.elapsed().as_secs_f64() * 1e6;
        }
        let t0 = Instant::now();
        let out = parser.parse(&pool, &h.tokens(), &opts).unwrap();
        let us = t0.elapsed().as_secs_f64() * 1e6;
        let (mut bodies_us, mut passes, mut body_nodes) = (0.0, 0, 0);
        let out = if bodies {
            let t0 = Instant::now();
            let (all, n) = all_bodies(&parser, &pool, &h, out, &opts);
            (bodies_us, passes, body_nodes) = (t0.elapsed().as_secs_f64() * 1e6, n, all.ast.n_nodes);
            all
        } else {
            out
        };
        let p = &out.stats.phase_us;
        println!(
            "RESULT run={r} threads={threads} grammar_us={grammar_us:.0} setup_us={setup_us:.0} pool_us={pool_us:.0} prefault_us={prefault_us:.0} parse_us={us:.0} setup={:.0} finish={:.0} classify={:.0} seed={:.0} parse={:.0} fixup={:.0} scan={:.0} relocate={:.0} bodies={:.0} nodes={} units={} errors={} reruns={} busy_min={:.0} busy_max={:.0} bodies_us={bodies_us:.0} body_passes={passes} body_nodes={body_nodes}",
            p.setup,
            p.finish,
            p.classify,
            p.seed,
            p.parse,
            p.fixup,
            p.scan,
            p.relocate,
            p.bodies,
            out.stats.n_nodes,
            out.stats.units,
            out.errors.len(),
            out.stats.reruns,
            out.stats.worker_busy_us.iter().cloned().fold(f64::MAX, f64::min),
            out.stats.worker_busy_us.iter().cloned().fold(0.0, f64::max)
        );
    }
}

fn fresh(args: &[String]) {
    let runs: usize = arg(args, "--runs", 20);
    let list: String = arg(args, "--threads", "1,4,8,12,18".to_string());
    let exe = std::env::current_exe().unwrap();
    let extra: Vec<&String> =
        args.iter().filter(|a| *a == "--prefault" || *a == "--coarse" || *a == "--bodies").collect();
    let bodies = args.iter().any(|a| a == "--bodies");
    println!(
        "{:>7} {:>10} {:>10} {:>10} {:>10} {:>10}{}",
        "threads",
        "parse med",
        "parse p90",
        "parse min",
        "pool med",
        "total med",
        if bodies { "  bodies med  bodies p90  bodies min" } else { "" }
    );
    for t in list.split(',') {
        let (mut parse, mut pool, mut total, mut body) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for _ in 0..runs {
            let out = std::process::Command::new(&exe)
                .args(["run", &args[1], "--threads", t])
                .args(&extra)
                .output()
                .expect("spawn child");
            let text = String::from_utf8_lossy(&out.stdout);
            let line = text.lines().find(|l| l.starts_with("RESULT")).unwrap_or_else(|| panic!("child failed: {text}"));
            let get = |key: &str| -> f64 {
                line.split_whitespace().find_map(|w| w.strip_prefix(key)).and_then(|v| v.parse().ok()).unwrap()
            };
            parse.push(get("parse_us=") / 1e3);
            pool.push(get("pool_us=") / 1e3);
            total.push((get("parse_us=") + get("pool_us=")) / 1e3);
            body.push(get("bodies_us=") / 1e3);
        }
        let body_cols = if bodies {
            format!(
                " {:>10.2}m {:>10.2}m {:>10.2}m",
                percentile(&mut body.clone(), 0.5),
                percentile(&mut body.clone(), 0.9),
                percentile(&mut body, 0.0)
            )
        } else {
            String::new()
        };
        println!(
            "{t:>7} {:>9.2}m {:>9.2}m {:>9.2}m {:>9.2}m {:>9.2}m{body_cols}",
            percentile(&mut parse.clone(), 0.5),
            percentile(&mut parse.clone(), 0.9),
            percentile(&mut parse, 0.0),
            percentile(&mut pool, 0.5),
            percentile(&mut total, 0.5)
        );
    }
}

fn profile_bodies(args: &[String]) {
    let h = read_cache(&args[1]);
    let program = grammar::build().unwrap();
    let parser = CpuParser::new(&program).unwrap();
    let pool = Pool::new(1);
    let coarse = args.iter().any(|a| a == "--coarse");
    let mut opts = if coarse { CpuOptions::coarse() } else { CpuOptions::exact() };
    // Warm up, then the best of 5 single-threaded runs, then one run counting instructions.
    let mut best = f64::MAX;
    for _ in 0..6 {
        let headers = parser.parse(&pool, &h.tokens(), &opts).unwrap();
        let t0 = Instant::now();
        let (all, passes) = all_bodies(&parser, &pool, &h, headers, &opts);
        best = best.min(t0.elapsed().as_secs_f64() * 1e6);
        println!("{passes} passes, {} nodes, {} units in the last pass", all.ast.n_nodes, all.units.len());
    }
    opts.profile = true;
    let mut steps = std::collections::BTreeMap::<String, u64>::new();
    let mut headers = parser.parse(&pool, &h.tokens(), &opts).unwrap();
    let mut total = 0u64;
    let mut passes = 0;
    while passes < 8 && headers.bodies.count > 0 {
        headers = parser.parse_bodies(&pool, &h.tokens(), headers, Select::All, &opts).unwrap();
        for (pc, &c) in headers.stats.pc_counts.iter().enumerate().take(parser.program().ins.len() - 1) {
            *steps.entry(format!("{:?}", parser.program().ins[pc].op)).or_default() += c;
            total += c;
        }
        passes += 1;
    }
    println!("1 thread warm, best of 6: all bodies {best:.0} us; {total} body instructions over {passes} passes");
    let mut v: Vec<_> = steps.iter().collect();
    v.sort_by_key(|e| std::cmp::Reverse(*e.1));
    for (name, &c) in v.into_iter().take(16) {
        println!("  {name:<12} {c:>11} {:>5.1}%", 100.0 * c as f64 / total as f64);
    }
}

fn profile(args: &[String]) {
    if args.iter().any(|a| a == "--bodies") {
        return profile_bodies(args);
    }
    let h = read_cache(&args[1]);
    let program = grammar::build().unwrap();
    let parser = CpuParser::new(&program).unwrap();
    let pool = Pool::new(1);
    let mut opts = CpuOptions::exact();
    // Warm up, then time one single-threaded run without and one with instruction counting.
    // Minimum over several runs per phase: the machine is rarely quiet.
    let mut plain = parser.parse(&pool, &h.tokens(), &opts).unwrap();
    let mut plain_us = f64::MAX;
    for _ in 0..12 {
        let t0 = Instant::now();
        let r = parser.parse(&pool, &h.tokens(), &opts).unwrap();
        plain_us = plain_us.min(t0.elapsed().as_secs_f64() * 1e6);
        let (a, b) = (&mut plain.stats.phase_us, &r.stats.phase_us);
        (a.classify, a.parse, a.scan, a.relocate, a.bodies) = (
            a.classify.min(b.classify),
            a.parse.min(b.parse),
            a.scan.min(b.scan),
            a.relocate.min(b.relocate),
            a.bodies.min(b.bodies),
        );
        if r.stats.phase_us.classify <= a.classify {
            a.seed = b.seed;
        }
    }
    opts.profile = true;
    let out = parser.parse(&pool, &h.tokens(), &opts).unwrap();
    let steps: u64 = out.stats.pc_counts.iter().sum();
    let p = &plain.stats.phase_us;
    println!(
        "1 thread warm, best of 12: {plain_us:.0} us total: classify {:.0} seed {:.0} parse {:.0} scan {:.0} reloc {:.0} bodies {:.0}",
        p.classify, p.seed, p.parse, p.scan, p.relocate, p.bodies
    );
    println!(
        "{} tokens, {} nodes, {} units, {steps} interpreter instructions",
        h.n(),
        plain.stats.n_nodes,
        plain.stats.units
    );
    println!(
        "parse phase: delimiter matching {:.0} us, units (interpreter, queue, pool) {:.0} us = {:.2} ns per instruction",
        plain.stats.matching_us,
        p.parse - plain.stats.matching_us,
        (p.parse - plain.stats.matching_us) * 1e3 / steps as f64
    );
    println!(
        "{:.2} instructions per token, {:.2} per node",
        steps as f64 / h.n() as f64,
        steps as f64 / plain.stats.n_nodes as f64
    );
    let mut by_op = std::collections::BTreeMap::<String, u64>::new();
    let mut by_rule = std::collections::BTreeMap::<String, u64>::new();
    for (pc, &c) in out.stats.pc_counts.iter().enumerate().take(parser.program().ins.len() - 1) {
        *by_op.entry(format!("{:?}", parser.program().ins[pc].op)).or_default() += c;
        *by_rule.entry(program.rule_at(pc as u32).to_string()).or_default() += c;
    }
    let show = |title: &str, m: &std::collections::BTreeMap<String, u64>, k: usize| {
        let mut v: Vec<_> = m.iter().collect();
        v.sort_by_key(|e| std::cmp::Reverse(*e.1));
        println!("{title}:");
        for (name, &c) in v.into_iter().take(k) {
            println!("  {name:<22} {:>10} {:>5.1}%", c, 100.0 * c as f64 / steps as f64);
        }
    };
    show("by opcode", &by_op, 30);
    show("by rule", &by_rule, 16);
    if args.iter().any(|a| a == "--pcs") {
        let ins = &parser.program().ins;
        let mut pcs: Vec<usize> = (0..ins.len() - 1).collect();
        pcs.sort_by_key(|&pc| std::cmp::Reverse(out.stats.pc_counts[pc]));
        println!("hottest instructions:");
        for &pc in pcs.iter().take(80) {
            let i = ins[pc];
            println!(
                "  pc {pc:>4} {:>8} {:<18} {:?} a={} b={} c={} t={}",
                out.stats.pc_counts[pc],
                program.rule_at(pc as u32),
                i.op,
                i.a,
                i.b,
                i.c,
                i.t
            );
        }
    }
    let mut steps_per_unit: Vec<u32> = out.units.iter().map(|u| u.result.steps).collect();
    steps_per_unit.sort_unstable();
    let top: u64 = steps_per_unit.iter().rev().take(18).map(|&s| s as u64).sum();
    println!(
        "units: {} median {} p99 {} max {} steps; the 18 biggest hold {:.1}% of all steps",
        steps_per_unit.len(),
        steps_per_unit[steps_per_unit.len() / 2],
        steps_per_unit[steps_per_unit.len() * 99 / 100],
        steps_per_unit.last().unwrap(),
        100.0 * top as f64 / steps as f64
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("make-cache") => {
            let gpu = Gpu::new();
            let dirs: Vec<_> = args[2..].iter().filter(|a| !a.starts_with("--")).collect();
            let paths = if dirs.is_empty() {
                core_alloc_std()
            } else {
                dirs.iter().flat_map(|d| rs_files(d.as_ref())).collect()
            };
            let h = gpu.lex_paths(&paths);
            write_cache(&args[1], &h);
            println!("{} files, {} tokens cached in {}", h.n_files(), h.n(), args[1]);
        }
        Some("run") => run_once(&args),
        Some("fresh") => fresh(&args),
        Some("profile") => profile(&args),
        _ => eprintln!("usage: cpu_bench make-cache|run|fresh|profile FILE [options]"),
    }
}
