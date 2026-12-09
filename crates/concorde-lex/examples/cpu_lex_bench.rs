//! Benchmarks of the CPU lexer on core + alloc + std of the toolchain's rust-src, each measurement in a fresh
//! process (this binary re-executes itself), because the metric is cold wall time per process.
//!
//! `cargo run --release -p concorde-lex --example cpu_lex_bench -- lex [--runs 20] [--threads 18] [--early]`
//!     From a pre-loaded buffer (reading is untimed): pool start + one cold lex. Median and p90. With `--early` the
//!     pool is started before the files are read, as a driver would, so only the lex itself is timed (`wall`).
//! `... -- scale [--runs 20]`   The same for 1, 4, 8, 12 and 18 threads.
//! `... -- boot [--runs 20] [--threads 18]`
//!     The boot window: the device is created on one thread while the other threads read the files and lex them.
//!     Reports when lexing finishes relative to device readiness. `--no-device` skips creating the device, `--no-cpu` only creates it.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use concorde_lex::LexLimits;
use concorde_lex::cpu::{CpuLexer, SrcRegion};

fn collect(dir: &Path, out: &mut Vec<PathBuf>) {
    let mut entries: Vec<_> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).collect();
    entries.sort();
    for p in entries {
        let md = std::fs::symlink_metadata(&p).unwrap();
        if md.is_dir() {
            collect(&p, out);
        } else if md.is_file() && p.extension().is_some_and(|e| e == "rs") {
            out.push(p);
        }
    }
}

fn core_alloc_std() -> Vec<PathBuf> {
    let sysroot =
        String::from_utf8(Command::new("rustc").args(["--print", "sysroot"]).output().unwrap().stdout).unwrap();
    let lib = PathBuf::from(sysroot.trim()).join("lib/rustlib/src/rust/library");
    let mut paths = Vec::new();
    for c in ["core", "alloc", "std"] {
        collect(&lib.join(c), &mut paths);
    }
    paths
}

fn arg<T: std::str::FromStr>(args: &[String], name: &str, default: T) -> T {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// (user, system) CPU milliseconds of the process so far.
fn rusage() -> (f64, f64) {
    let mut r: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut r) };
    let t = |v: libc::timeval| v.tv_sec as f64 * 1e3 + v.tv_usec as f64 / 1e3;
    (t(r.ru_utime), t(r.ru_stime))
}

/// Page faults (minor) of the process so far.
fn minflt() -> i64 {
    let mut r: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut r) };
    r.ru_minflt as i64
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

fn stats(mut v: Vec<f64>) -> (f64, f64, f64) {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p = |q: f64| v[((v.len() as f64 * q).ceil() as usize).clamp(1, v.len()) - 1];
    (p(0.5), p(0.9), v[0])
}

/// Runs this binary as a child `runs` times and returns each run's `key=value` results.
fn children(runs: usize, args: &[&str]) -> Vec<Vec<(String, f64)>> {
    let exe = std::env::current_exe().unwrap();
    (0..runs)
        .map(|_| {
            let out = Command::new(&exe).args(args).output().unwrap();
            assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
            let text = String::from_utf8(out.stdout).unwrap();
            let line = text.lines().find(|l| l.starts_with("RESULT")).expect("RESULT line");
            line.split_whitespace()
                .skip(1)
                .map(|kv| {
                    let (k, v) = kv.split_once('=').unwrap();
                    (k.to_string(), v.parse().unwrap())
                })
                .collect()
        })
        .collect()
}

fn column(rows: &[Vec<(String, f64)>], key: &str) -> Vec<f64> {
    rows.iter().map(|r| r.iter().find(|(k, _)| k == key).unwrap().1).collect()
}

/// Child: pre-loaded buffer, then time pool start and one cold lex.
fn child_lex(threads: usize, early: bool) {
    let early_lexer = early.then(|| CpuLexer::new(threads));
    let paths = core_alloc_std();
    let mut file_start = vec![0u32];
    let mut total = 0usize;
    let sizes: Vec<usize> = paths.iter().map(|p| std::fs::metadata(p).unwrap().len() as usize).collect();
    for s in &sizes {
        total += s;
        file_start.push(total as u32);
    }
    let src = SrcRegion::alloc(total).unwrap();
    for (i, p) in paths.iter().enumerate() {
        let bytes = std::fs::read(p).unwrap();
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), src.as_mut_ptr().add(file_start[i] as usize), bytes.len())
        };
    }
    let limits = LexLimits::for_source(total);
    let f0 = minflt();
    let t = Instant::now();
    let lexer = early_lexer.unwrap_or_else(|| CpuLexer::new(threads));
    if std::env::args().any(|a| a == "--spin") {
        // Experiment: ramp up the cores before the timed lex.
        let s = Instant::now();
        lexer.pool().run(&|_| while s.elapsed().as_micros() < 3000 {});
    }
    let t = if std::env::args().any(|a| a == "--spin") { Instant::now() } else { t };
    let pool_ms = ms(t);
    let out = lexer.lex_region(&src, &file_start, limits, None).unwrap();
    let wall = ms(t);
    out.check().unwrap();
    let f1 = minflt();
    let (u0, s0) = rusage();
    let t2 = Instant::now();
    let out2 = lexer.lex_region(&src, &file_start, limits, None).unwrap();
    let warm = ms(t2);
    let (u1, s1) = rusage();
    if std::env::var_os("CONCORDE_LEX_TRACE").is_some() {
        eprintln!(
            "cold lex: {} page faults; warm lex: wall {warm:.2} ms, cpu user {:.2} ms, sys {:.2} ms, {} page faults",
            f1 - f0,
            u1 - u0,
            s1 - s0,
            minflt() - f1
        );
    }
    assert_eq!(out2.token_count(), out.token_count());
    println!(
        "RESULT wall={wall:.3} pool={pool_ms:.3} setup={:.3} lex={:.3} symbols={:.3} warm={warm:.3} tokens={} syms={}",
        out.timing.setup_ms,
        out.timing.lex_ms,
        out.timing.symbols_ms,
        out.token_count(),
        out.symbol_count()
    );
}

/// Child: the boot window. The main thread creates the device while a second thread starts the pool and the
/// others read and lex (`MetalContext` is not `Send`, so the device is made where the driver would make it).
fn child_boot(threads: usize) {
    let t0 = Instant::now();
    let paths = core_alloc_std();
    let list_ms = ms(t0);
    let no_device = std::env::args().any(|a| a == "--no-device");
    let no_cpu = std::env::args().any(|a| a == "--no-cpu");
    let t_start = Instant::now();
    let spin_only = std::env::args().any(|a| a == "--spin-only");
    let cpu = (!no_cpu && !spin_only).then(|| {
        std::thread::spawn(move || {
            concorde_lex::cpu::lower_current_thread_priority();
            let lexer = CpuLexer::new(threads);
            let pool_ms = ms(t_start);
            let loaded = lexer.lex_paths(&paths).unwrap();
            (pool_ms, ms(t_start), loaded, lexer)
        })
    });
    let spinners = spin_only.then(|| {
        std::thread::spawn(move || {
            // Experiment: CPU load without memory activity (at the default priority: pass --low to lower it).
            if std::env::args().any(|a| a == "--low") {
                concorde_lex::cpu::lower_current_thread_priority();
            }
            let lexer = CpuLexer::new(threads);
            let s = Instant::now();
            lexer.pool().run(&|_| while s.elapsed().as_micros() < 8000 {});
        })
    });
    let ctx = if no_device { None } else { Some(concorde_gpu::MetalContext::empty().unwrap()) };
    let dev_ready = ms(t_start);
    if let Some(h) = spinners {
        h.join().unwrap();
    }
    let Some(cpu) = cpu else {
        println!("RESULT list={list_ms:.3} dev_ready={dev_ready:.3}");
        return;
    };
    let (pool_ms, lex_done, loaded, _lexer) = cpu.join().unwrap();
    loaded.lex.check().unwrap();
    // After both: wrap the output as Metal buffers.
    let t = Instant::now();
    let device = objc2_metal::MTLCreateSystemDefaultDevice().unwrap();
    let get_device = ms(t);
    let t = Instant::now();
    let m = loaded.lex.wrap_no_copy(&device).unwrap();
    let s = loaded.src.wrap_no_copy(&device).unwrap();
    let wrap_ms = ms(t);
    let _ = (&m, &s, &ctx);
    println!(
        "RESULT list={list_ms:.3} pool={pool_ms:.3} stat={:.3} lex_done={lex_done:.3} dev_ready={dev_ready:.3} slack={:.3} \
         lex_only={:.3} symbols={:.3} get_device={get_device:.3} wrap={wrap_ms:.3} threads={threads}",
        loaded.stat_ms,
        dev_ready - lex_done,
        loaded.lex.timing.lex_ms,
        loaded.lex.timing.symbols_ms,
    );
}

fn report(label: &str, rows: &[Vec<(String, f64)>], keys: &[&str]) {
    print!("{label:<28}");
    for k in keys {
        let (m, p90, min) = stats(column(rows, k));
        print!("  {k} {m:6.2}/{p90:6.2}/{min:6.2}");
    }
    println!();
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mode = args.first().map(String::as_str).unwrap_or("lex");
    let runs = arg(&args, "--runs", 20usize);
    let threads = arg(&args, "--threads", 18usize);
    match mode {
        "child-lex" => child_lex(threads, args.iter().any(|a| a == "--early")),
        "child-boot" => child_boot(threads),
        "indep" => {
            // Hardware scaling check: `--threads` independent single-thread lexes of the whole corpus at once.
            let paths = core_alloc_std();
            let mut file_start = vec![0u32];
            let mut bytes = Vec::new();
            for p in &paths {
                bytes.extend(std::fs::read(p).unwrap());
                file_start.push(bytes.len() as u32);
            }
            let src = SrcRegion::from_bytes(&bytes).unwrap();
            let limits = LexLimits::for_source(bytes.len());
            let go = std::sync::atomic::AtomicBool::new(false);
            let times = std::sync::Mutex::new(Vec::new());
            std::thread::scope(|sc| {
                for _ in 0..threads {
                    sc.spawn(|| {
                        let lexer = CpuLexer::new(1);
                        for _ in 0..2 {
                            lexer.lex_region(&src, &file_start, limits, None).unwrap();
                        }
                        while !go.load(std::sync::atomic::Ordering::Acquire) {
                            std::hint::spin_loop();
                        }
                        let t = Instant::now();
                        for _ in 0..3 {
                            lexer.lex_region(&src, &file_start, limits, None).unwrap();
                        }
                        times.lock().unwrap().push(ms(t) / 3.0);
                    });
                }
                std::thread::sleep(std::time::Duration::from_millis(300));
                go.store(true, std::sync::atomic::Ordering::Release);
            });
            let mut v = times.lock().unwrap().clone();
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            println!(
                "{threads} independent lexes at once: fastest {:.2} ms, median {:.2}, slowest {:.2} (alone: ~19)",
                v[0],
                v[v.len() / 2],
                v[v.len() - 1]
            );
        }
        "spin" => {
            // For a sampling profiler: lex in a loop for `--secs` seconds.
            let paths = core_alloc_std();
            let mut file_start = vec![0u32];
            let mut bytes = Vec::new();
            for p in &paths {
                bytes.extend(std::fs::read(p).unwrap());
                file_start.push(bytes.len() as u32);
            }
            let src = SrcRegion::from_bytes(&bytes).unwrap();
            let lexer = CpuLexer::new(threads);
            let limits = LexLimits::for_source(bytes.len());
            let t = Instant::now();
            let mut n = 0;
            while t.elapsed().as_secs_f64() < arg(&args, "--secs", 5.0f64) {
                lexer.lex_region(&src, &file_start, limits, None).unwrap();
                n += 1;
            }
            println!("{n} lexes, {:.3} ms each", ms(t) / n as f64);
        }
        "lex" => {
            let early = args.iter().any(|a| a == "--early");
            let t = threads.to_string();
            let mut child_args = vec!["child-lex", "--threads", &t];
            if early {
                child_args.push("--early");
            }
            let rows = children(runs, &child_args);
            println!("fresh process, {runs} runs, pre-loaded buffer; columns median/p90/min in ms");
            report(
                &format!("{threads} threads{}", if early { ", early pool" } else { "" }),
                &rows,
                &["wall", "pool", "lex", "symbols", "warm"],
            );
        }
        "scale" => {
            println!("fresh process, {runs} runs each, pre-loaded buffer; columns median/p90/min in ms");
            for early in [false, true] {
                for t in [1usize, 4, 8, 12, 17, 18] {
                    let ts = t.to_string();
                    let mut child_args = vec!["child-lex", "--threads", &ts];
                    if early {
                        child_args.push("--early");
                    }
                    let rows = children(runs, &child_args);
                    report(
                        &format!("{t} threads{}", if early { ", early pool" } else { "" }),
                        &rows,
                        &["wall", "pool", "lex", "symbols", "warm"],
                    );
                }
            }
        }
        "boot" => {
            let mut child_args = vec!["child-boot", "--threads"];
            let t = threads.to_string();
            child_args.push(&t);
            for flag in ["--no-device", "--no-cpu", "--spin-only"] {
                if args.iter().any(|a| a == flag) {
                    child_args.push(flag);
                }
            }
            let rows = children(runs, &child_args);
            println!("boot window, {runs} runs; columns median/p90/min in ms (from the moment the threads start)");
            if args.iter().any(|a| a == "--no-cpu" || a == "--spin-only") {
                report("device alone", &rows, &["dev_ready"]);
            } else {
                report(
                    &format!("{threads} threads"),
                    &rows,
                    &["pool", "stat", "lex_done", "dev_ready", "slack", "get_device", "wrap"],
                );
            }
        }
        other => panic!("unknown mode {other}"),
    }
}
