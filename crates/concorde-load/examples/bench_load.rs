//! Benchmarks of the loader, each measurement in a fresh process (this binary re-executes itself), because the
//! metric is cold wall time per process.
//!
//! ```text
//! cargo run --release -p concorde-load --example bench_load -- scale  [--runs 20] [--threads 8,12,17] [--level]
//!     std graph from process start to output ready, with the CPU time of each phase summed over the workers; lazy
//!     and eager, interleaved. `--level` loads level by level (`LoadOptions::stream = false`) instead.
//! cargo run --release -p concorde-load --example bench_load -- device [--runs 20] [--threads 17] [--eager]
//!     the same with a Metal device being created on another thread (MTLCopyAllDevices), against the device alone.
//! cargo run --release -p concorde-load --example bench_load -- levels [--threads 17] [--eager]
//!     one run's per-level table.
//! cargo run --release -p concorde-load --example bench_load -- ab EXE_A EXE_B [--runs 30] [--threads 8] [--eager]
//!     interleaves fresh-process runs of two builds of this example (copies of the binary) and prints median / p90 /
//!     min of start-to-ready for both (the machine is shared: only interleaved numbers mean anything).
//! ```

use concorde_load::{LoadOptions, Loader};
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
        let lexer_threads = concorde_lex::cpu::CpuLexer::new(threads).threads();
        let parser = concorde_load::parser::CpuHeaderParser::with_options(
            lexer_threads,
            concorde_syntax::cpu::CpuOptions::exact(),
        )
        .unwrap();
        Loader::with_parser(lexer_threads, Box::new(parser))
    } else {
        Loader::new(threads).unwrap()
    };
    let loader_ms = ms(t);
    let mut opts = LoadOptions::new(lib);
    opts.lazy = !eager;
    opts.stream = !args.iter().any(|a| a == "--level");
    opts.overlap_placement = !args.iter().any(|a| a == "--sync-merge");
    let repeat: usize = arg(args, "--repeat", 1);
    // `--repeat K`: K further loads, for external sampling profilers (`sample`); the reported numbers are the first's.
    let ld = loader.load(opts.clone()).unwrap();
    let load_done = ms(t0);
    // Page faults and CPU times of the whole process so far (start included).
    let (minflt, utime, stime) = unsafe {
        let mut r: libc::rusage = std::mem::zeroed();
        libc::getrusage(libc::RUSAGE_SELF, &mut r);
        let t = |v: libc::timeval| v.tv_sec as f64 * 1e3 + v.tv_usec as f64 / 1e3;
        (r.ru_minflt, t(r.ru_utime), t(r.ru_stime))
    };
    for _ in 1..repeat {
        drop(loader.load(opts.clone()).unwrap());
    }
    let dev_ready = dev.map(|d| d.join().unwrap());
    let mut line = format!(
        "RESULT minflt={minflt} user_ms={utime:.1} sys_ms={stime:.1} threads={} loader_ms={loader_ms:.3} setup_ms={:.3} load_ms={:.3} load_done={load_done:.3} files={} tokens={} nodes={}",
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
    let sum = |f: fn(&concorde_load::output::LevelStats) -> f64| ld.stats.levels.iter().map(f).sum::<f64>();
    line += &format!(
        " resolve={:.3} lex={:.3} parse={:.3} analyze={:.3} merge={:.3} levels={}",
        sum(|l| l.resolve_ms),
        sum(|l| l.lex_ms),
        sum(|l| l.parse_ms),
        sum(|l| l.analyze_ms),
        sum(|l| l.merge_ms),
        ld.stats.levels.len()
    );
    if let Some(st) = &ld.stats.stream {
        line += &format!(
            " s_read={:.2} s_lex={:.2} s_trees={:.2} s_walk={:.2} s_kids={:.2} s_graph={:.2} s_parse={:.2} s_analyze={:.2} s_place={:.2} s_idle={:.2} s_merge={:.2} s_files_done={:.2} s_tables={:.2} s_job={:.2} s_now={} s_late={}",
            st.read_ms,
            st.lex_ms,
            st.trees_ms,
            st.walk_ms,
            st.kids_ms,
            st.graph_ms,
            st.parse_ms,
            st.analyze_ms,
            st.place_ms,
            st.idle_ms,
            st.merge_ms,
            st.files_done_ms,
            st.tables_ms,
            st.job_ms,
            st.placed_now,
            st.placed_late
        );
    }
    if let Some(st) = &ld.stats.stream {
        for (i, (a, b)) in st.level_spans.iter().enumerate() {
            line += &format!(" span{i}={a:.2}/{b:.2}");
        }
    }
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
    let level = args.iter().any(|a| a == "--level");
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
            if level {
                extra.push("--level");
            }
            rows[i].push(child(exe, &lib, &extra));
        }
    }
    println!("median/p90/min ms over {runs} fresh processes (interleaved); CPU columns: ms summed over the workers");
    if level {
        println!(
            "{:>7} {:>6} {:>21} {:>21} {:>21} {:>21} {:>21} {:>21}",
            "threads", "mode", "wall (start->ready)", "lex+read", "parse", "analyze", "merge", "resolve"
        );
    } else {
        println!(
            "{:>7} {:>6} {:>21} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8}",
            "threads",
            "mode",
            "wall (start->ready)",
            "read",
            "lex",
            "trees",
            "walk",
            "parse",
            "analyze",
            "place",
            "idle"
        );
    }
    for (i, (t, lazy)) in cfgs.iter().enumerate() {
        let r = &rows[i];
        let mode = if *lazy { "lazy" } else { "eager" };
        if level {
            println!(
                "{t:>7} {mode:>6} {:>21} {:>21} {:>21} {:>21} {:>21} {:>21}   files={} tokens={}",
                column(r, "load_done"),
                column(r, "lex"),
                column(r, "parse"),
                column(r, "analyze"),
                column(r, "merge"),
                column(r, "resolve"),
                get(&r[0], "files"),
                get(&r[0], "tokens")
            );
        } else {
            let med = |k: &str| stats(r.iter().map(|x| get(x, k)).collect()).0;
            println!(
                "{t:>7} {mode:>6} {:>21} {:>8.1} {:>8.1} {:>8.1} {:>8.1} {:>8.1} {:>8.1} {:>8.1} {:>8.1}   files={} tokens={}",
                column(r, "load_done"),
                med("s_read"),
                med("s_lex"),
                med("s_trees"),
                med("s_walk"),
                med("s_parse"),
                med("s_analyze"),
                med("s_place"),
                med("s_idle"),
                get(&r[0], "files"),
                get(&r[0], "tokens")
            );
        }
    }
}

/// A/B of two builds of this binary, interleaved; `a` and `b` are paths of copies of the example executable.
fn ab(args: &[String]) {
    let (a, b) = (args[1].clone(), args[2].clone());
    let runs: usize = arg(args, "--runs", 30);
    let lib = library().display().to_string();
    let mut extra2: Vec<&str> = Vec::new();
    let mut rest = args[3..].iter();
    while let Some(x) = rest.next() {
        if x == "--runs" {
            rest.next();
        } else {
            extra2.push(x.as_str());
        }
    }
    let (mut ra, mut rb) = (Vec::new(), Vec::new());
    for i in 0..runs {
        // Alternate which build goes first, so neither always follows the other.
        let order = if i % 2 == 0 { [(&a, &mut ra), (&b, &mut rb)] } else { [(&b, &mut rb), (&a, &mut ra)] };
        for (exe, rows) in order {
            rows.push(child(std::path::Path::new(exe), &lib, &extra2));
        }
    }
    println!("median/p90/min ms over {runs} interleaved fresh processes, args {extra2:?}");
    for (name, rows) in [("A", &ra), ("B", &rb)] {
        println!(
            "{name}: load_done {}   lex {}  parse {}  analyze {}",
            column(rows, "load_done"),
            column(rows, "lex"),
            column(rows, "parse"),
            column(rows, "analyze")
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
        Some("ab") => ab(&args),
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
