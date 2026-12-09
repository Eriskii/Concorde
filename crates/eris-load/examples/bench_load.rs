//! Benchmarks of the loader, each measurement in a fresh process (this binary re-executes itself), because the
//! metric is cold wall time per process.
//!
//! ```text
//! cargo run --release -p eris-load --example bench_load -- scale  [--runs 20] [--threads 8,12,17]
//!     std graph from process start to output ready, per phase and level; lazy and eager, interleaved.
//! cargo run --release -p eris-load --example bench_load -- device [--runs 20] [--threads 17] [--eager]
//!     the same with a Metal device being created on another thread (MTLCopyAllDevices), against the device alone.
//! cargo run --release -p eris-load --example bench_load -- levels [--threads 17] [--eager]
//!     one run's per-level table.
//! ```

use eris_load::{LoadOptions, Loader};
use std::process::Command;
use std::time::Instant;

fn library() -> std::path::PathBuf {
    let out = Command::new("rustc").args(["--print", "sysroot"]).output().unwrap();
    std::path::PathBuf::from(String::from_utf8(out.stdout).unwrap().trim()).join("lib/rustlib/src/rust/library")
}

fn arg<T: std::str::FromStr>(args: &[String], name: &str, default: T) -> T {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

/// Child: one fresh-process measurement; prints one `RESULT key=value ...` line.
fn run(args: &[String], t0: Instant) {
    let threads: usize = arg(args, "--threads", 0);
    let eager = args.iter().any(|a| a == "--eager");
    let device = args.iter().any(|a| a == "--device");
    let lib: String = arg(args, "--library", String::new());
    let dev = device.then(|| {
        std::thread::spawn(move || {
            let devices = objc2_metal::MTLCopyAllDevices();
            assert!(devices.count() > 0);
            ms(t0)
        })
    });
    let t = Instant::now();
    let parse_threads: usize = arg(args, "--parse-threads", 0);
    let loader = if parse_threads > 0 {
        Loader::with_threads(threads, parse_threads).unwrap()
    } else if args.iter().any(|a| a == "--exact-cuts") {
        let lexer_threads = eris_lex::cpu::CpuLexer::new(threads).threads();
        let parser =
            eris_load::parser::CpuHeaderParser::with_options(lexer_threads, eris_syntax::cpu::CpuOptions::exact())
                .unwrap();
        Loader::with_parser(lexer_threads, Box::new(parser))
    } else {
        Loader::new(threads).unwrap()
    };
    let loader_ms = ms(t);
    let mut opts = LoadOptions::new(lib);
    opts.lazy = !eager;
    opts.overlap_placement = !args.iter().any(|a| a == "--sync-merge");
    let ld = loader.load(opts).unwrap();
    let load_done = ms(t0);
    let dev_ready = dev.map(|d| d.join().unwrap());
    let mut line = format!(
        "RESULT threads={} loader_ms={loader_ms:.3} setup_ms={:.3} load_ms={:.3} load_done={load_done:.3} files={} tokens={} nodes={}",
        loader.lexer().threads(),
        ld.stats.setup_ms,
        ld.stats.total_ms,
        ld.n_files(),
        ld.n_tokens,
        ld.n_nodes
    );
    if let Some(d) = dev_ready {
        line += &format!(" dev_ready={d:.3}");
    }
    let sum = |f: fn(&eris_load::output::LevelStats) -> f64| ld.stats.levels.iter().map(f).sum::<f64>();
    line += &format!(
        " resolve={:.3} lex={:.3} parse={:.3} analyze={:.3} merge={:.3} levels={}",
        sum(|l| l.resolve_ms),
        sum(|l| l.lex_ms),
        sum(|l| l.parse_ms),
        sum(|l| l.analyze_ms),
        sum(|l| l.merge_ms),
        ld.stats.levels.len()
    );
    for l in &ld.stats.levels {
        line += &format!(
            " lv{}={:.2}/{:.2}/{:.2}/{:.2}/{:.2}/{:.2}/{}/{}",
            l.level, l.resolve_ms, l.lex_ms, l.parse_ms, l.analyze_ms, l.merge_ms, l.total_ms, l.files, l.bytes
        );
    }
    println!("{line}");
}

type Row = Vec<(String, f64)>;

fn child(exe: &std::path::Path, lib: &str, extra: &[&str]) -> Row {
    let out = Command::new(exe).args(["run", "--library", lib]).args(extra).output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8(out.stdout).unwrap();
    let line = text.lines().find(|l| l.starts_with("RESULT")).expect("RESULT line");
    line.split_whitespace()
        .skip(1)
        .filter_map(|kv| kv.split_once('='))
        .map(|(k, v)| (k.to_string(), v.split('/').next().and_then(|x| x.parse().ok()).unwrap_or(f64::NAN)))
        .collect()
}

fn get(r: &Row, k: &str) -> f64 {
    r.iter().find(|x| x.0 == k).map_or(f64::NAN, |x| x.1)
}

fn stats(mut v: Vec<f64>) -> (f64, f64, f64) {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p = |q: f64| v[((v.len() as f64 * q).ceil() as usize).clamp(1, v.len()) - 1];
    (p(0.5), p(0.9), v[0])
}

fn column(rows: &[Row], k: &str) -> String {
    let (m, p9, mn) = stats(rows.iter().map(|r| get(r, k)).collect());
    format!("{m:>7.2}/{p9:>6.2}/{mn:>6.2}")
}

fn scale(args: &[String], exe: &std::path::Path) {
    let runs: usize = arg(args, "--runs", 20);
    let list: String = arg(args, "--threads", "8,12,17".to_string());
    let lib = library().display().to_string();
    let cfgs: Vec<(String, bool)> =
        list.split(',').flat_map(|t| [(t.to_string(), true), (t.to_string(), false)]).collect();
    let mut rows: Vec<Vec<Row>> = cfgs.iter().map(|_| Vec::new()).collect();
    for _ in 0..runs {
        for (i, (t, lazy)) in cfgs.iter().enumerate() {
            let mut extra = vec!["--threads", t.as_str()];
            if !*lazy {
                extra.push("--eager");
            }
            rows[i].push(child(exe, &lib, &extra));
        }
    }
    println!("median/p90/min ms over {runs} fresh processes (interleaved)");
    println!(
        "{:>7} {:>6} {:>21} {:>21} {:>21} {:>21} {:>21} {:>21} {:>21}",
        "threads", "mode", "wall (start->ready)", "loader init", "lex+read", "parse", "analyze", "merge", "resolve"
    );
    for (i, (t, lazy)) in cfgs.iter().enumerate() {
        let r = &rows[i];
        println!(
            "{t:>7} {:>6} {:>21} {:>21} {:>21} {:>21} {:>21} {:>21} {:>21}   files={} tokens={}",
            if *lazy { "lazy" } else { "eager" },
            column(r, "load_done"),
            column(r, "loader_ms"),
            column(r, "lex"),
            column(r, "parse"),
            column(r, "analyze"),
            column(r, "merge"),
            column(r, "resolve"),
            get(&r[0], "files"),
            get(&r[0], "tokens")
        );
    }
}

fn device(args: &[String], exe: &std::path::Path) {
    let runs: usize = arg(args, "--runs", 20);
    let t: String = arg(args, "--threads", "17".to_string());
    let eager = args.iter().any(|a| a == "--eager");
    let lib = library().display().to_string();
    let (mut alone, mut load_alone, mut both) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..runs {
        let mut e = vec!["--threads", t.as_str()];
        if eager {
            e.push("--eager");
        }
        load_alone.push(child(exe, &lib, &e));
        e.push("--device");
        both.push(child(exe, &lib, &e));
        // The device alone: a loader with one thread and nothing to load is not "alone"; measure the device with
        // the loader never started by asking for zero levels is not supported, so use the --device-only child.
        let out = Command::new(exe).args(["device-only"]).output().unwrap();
        let v: f64 = String::from_utf8_lossy(&out.stdout).trim().parse().unwrap();
        alone.push(vec![("dev_ready".to_string(), v)]);
    }
    println!(
        "median/p90/min ms over {runs} fresh processes (interleaved), threads={t}, {}",
        if eager { "eager" } else { "lazy" }
    );
    println!("device alone (MTLCopyAllDevices):     {}", column(&alone, "dev_ready"));
    println!("load alone, process start -> ready:   {}", column(&load_alone, "load_done"));
    println!("load with device, start -> ready:     {}", column(&both, "load_done"));
    println!("device with load, start -> ready:     {}", column(&both, "dev_ready"));
    let slack: Vec<Row> =
        both.iter().map(|r| vec![("s".to_string(), get(r, "dev_ready") - get(r, "load_done"))]).collect();
    println!("device ready minus load ready:        {}  (positive: the load finished first)", column(&slack, "s"));
    let wall: Vec<Row> =
        both.iter().map(|r| vec![("w".to_string(), get(r, "dev_ready").max(get(r, "load_done")))]).collect();
    println!("both ready (max):                     {}", column(&wall, "w"));
    let serial: Vec<Row> = (0..runs)
        .map(|i| vec![("s".to_string(), get(&alone[i], "dev_ready") + get(&load_alone[i], "load_done"))])
        .collect();
    println!("if run one after the other (sum):     {}", column(&serial, "s"));
}

fn main() {
    let t0 = Instant::now();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let exe = std::env::current_exe().unwrap();
    match args.first().map(String::as_str) {
        Some("run") => run(&args, t0),
        Some("device-only") => {
            let devices = objc2_metal::MTLCopyAllDevices();
            assert!(devices.count() > 0);
            println!("{:.3}", ms(t0));
        }
        Some("scale") => scale(&args, &exe),
        Some("device") => device(&args, &exe),
        Some("levels") => {
            let lib = library().display().to_string();
            let t: String = arg(&args, "--threads", "17".to_string());
            let mut e = vec!["--threads", t.as_str()];
            if args.iter().any(|a| a == "--eager") {
                e.push("--eager");
            }
            let out = Command::new(&exe).args(["run", "--library", &lib]).args(&e).output().unwrap();
            let text = String::from_utf8(out.stdout).unwrap();
            let line = text.lines().find(|l| l.starts_with("RESULT")).unwrap();
            println!("{line}");
            println!("level  files    bytes | resolve    lex  parse analyze  merge  total (ms)");
            for kv in line.split_whitespace().filter(|k| k.starts_with("lv")) {
                let (k, v) = kv.split_once('=').unwrap();
                let f: Vec<&str> = v.split('/').collect();
                println!(
                    "{:>5} {:>6} {:>8} | {:>7} {:>6} {:>6} {:>7} {:>6} {:>6}",
                    &k[2..],
                    f[6],
                    f[7],
                    f[0],
                    f[1],
                    f[2],
                    f[3],
                    f[4],
                    f[5]
                );
            }
        }
        _ => eprintln!("usage: bench_load scale|device|levels [options]"),
    }
}
