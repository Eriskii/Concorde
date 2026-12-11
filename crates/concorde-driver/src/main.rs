//! `concorde build file.rs -o out [--timings] [--edition N] [--cfg NAME[="VALUE"]]...`: the whole crate graph the
//! program links, compiled on every run (front half over the full std graph, every body parsed, resolved and
//! type-checked, every non-generic function and every generic instance they need lowered, CPU code generator), ending
//! in a signed Mach-O executable.
//!
//! `concorde scoreboard [file.rs]` builds `file.rs` (default: a std hello world) without stopping at the first failure
//! and prints the scoreboard (`--timings` output): per-stage wall time, how many bodies got through each stage, the
//! top failure reasons and what was emitted.

mod bodies;
mod codegen;
mod pipeline;
mod rss;
mod score;

concorde_gpu::boot_at_start!(boot_specs);

/// The system allocator, counted when `CONCORDE_MEM=1` (with `CONCORDE_TRACE`; docs/SPEED.md, "Memory").
#[global_allocator]
static ALLOC: concorde_cpu::mem::Counting = concorde_cpu::mem::Counting;

/// The front half's libraries plus the parser's (bodies are parsed on the GPU), built on boot threads.
fn boot_specs() -> Vec<concorde_gpu::LibrarySpec<'static>> {
    let mut v = concorde_front::specs();
    if !v.is_empty() {
        v.extend(concorde_syntax::specs());
    }
    v
}

/// Worker threads of the type check, the lowering shards and the stages around them: the machine's cores minus two (the
/// driver thread, which runs phase A of lowering, and the thread that builds the ADT table beside the check), at most
/// 16. Results do not depend on it (`CONCORDE_THREADS` overrides). On the 18-core M5 Pro, std hello: 381 ms with 8
/// threads, 348-352 with 16 or 18 (docs/SPEED.md).
fn default_threads() -> usize {
    std::thread::available_parallelism().map_or(8, |n| n.get()).saturating_sub(2).clamp(1, 16)
}

const STD_HELLO: &str = "fn main() {\n    println!(\"hi\");\n}\n";

fn usage() -> ! {
    eprintln!(
        "usage: concorde build file.rs -o out [--timings] [--edition N] [--cfg SPEC]... | concorde scoreboard [file.rs] [-o out]"
    );
    std::process::exit(2);
}

fn main() {
    let t0 = std::time::Instant::now();
    // A report on stderr if the process dies of a fault (`CONCORDE_CRASH_TRACE=1` names the frames).
    concorde_cpu::crash::install();
    // `CONCORDE_TRACE=<file>`: the whole-process timeline (docs/SPEED.md).
    concorde_cpu::trace::mark("main");
    concorde_cpu::trace::start_sampler();
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(String::as_str).unwrap_or_else(|| usage());
    let file_arg = args.get(2).filter(|a| !a.starts_with('-')).cloned();
    let out_arg = args.iter().position(|a| a == "-o").and_then(|i| args.get(i + 1)).cloned();
    // The user crate's edition (rustc's `--edition`, default 2021 here) and extra `--cfg`s (`name` or `name="value"`).
    let edition = match args.iter().position(|a| a == "--edition").and_then(|i| args.get(i + 1)) {
        Some(e) => e.parse().unwrap_or_else(|_| usage()),
        None => 2021,
    };
    let cfgs: Vec<String> = args
        .windows(2)
        .filter(|w| w[0] == "--cfg")
        .map(|w| match w[1].split_once('=') {
            Some((k, v)) => format!("{k}={}", v.trim_matches('"')),
            None => w[1].clone(),
        })
        .collect();
    let mut cfg = pipeline::Cfg {
        file: String::new(),
        out: String::new(),
        timings: args.iter().any(|a| a == "--timings"),
        dump_ir: args.iter().any(|a| a == "--dump-ir"),
        keep_going: false,
        edition,
        cfgs,
        threads: std::env::var("CONCORDE_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or_else(default_threads),
    };
    // The directory `concorde scoreboard` writes its hello world to (removed at the end).
    let mut scratch: Option<std::path::PathBuf> = None;
    match mode {
        "build" => {
            cfg.file = file_arg.unwrap_or_else(|| usage());
            cfg.out = out_arg.unwrap_or_else(|| "a.out".into());
        }
        "scoreboard" => {
            cfg.keep_going = true;
            cfg.timings = true;
            match file_arg {
                Some(f) => {
                    cfg.out = out_arg.unwrap_or_else(|| format!("{f}.out"));
                    cfg.file = f;
                }
                None => {
                    let dir = std::env::temp_dir().join(format!("concorde-scoreboard-{}", std::process::id()));
                    std::fs::create_dir_all(&dir).expect("temp dir");
                    let f = dir.join("hello.rs");
                    std::fs::write(&f, STD_HELLO).expect("write hello.rs");
                    cfg.file = f.to_string_lossy().to_string();
                    cfg.out = out_arg.unwrap_or_else(|| dir.join("hello").to_string_lossy().to_string());
                    scratch = Some(dir);
                }
            }
        }
        _ => usage(),
    }
    // Lowering and checking catch panics per function / chunk and count them; keep their messages off stderr
    // (`CONCORDE_PANICS=1` prints them). A panic that escapes is reported below from its payload.
    std::panic::set_hook(Box::new(|info| {
        if std::env::var_os("CONCORDE_PANICS").is_some() {
            eprintln!("{info}");
        }
    }));
    rss::watchdog();
    // The expansion and lowering recurse over deep trees: run on a big stack.
    let h = std::thread::Builder::new().stack_size(1 << 30).spawn(move || pipeline::build(&cfg, t0)).unwrap();
    let r = h.join();
    if let Some(d) = &scratch {
        let _ = std::fs::remove_dir_all(d);
    }
    concorde_cpu::trace::mark("exit");
    concorde_cpu::trace::finish();
    match r {
        Ok(Ok(())) => {}
        Ok(Err(e)) => {
            eprintln!("concorde: error: {e}");
            std::process::exit(1);
        }
        Err(p) => {
            let msg = p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()));
            eprintln!("concorde: internal error: {}", msg.unwrap_or_default());
            std::process::exit(101);
        }
    }
}
