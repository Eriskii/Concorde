//! `concorde build file.rs -o out [--timings] [--edition N] [--cfg NAME[="VALUE"]]... [--test] [-O]
//! [-C OPT[=VALUE]]... [--extern NAME[=PATH]]... [-L DIR]... [--crate-name N] [--crate-type T]`: the whole crate graph
//! the program links, compiled on every run (front half over the full std graph, every body parsed,
//! resolved and type-checked, every non-generic function and every generic instance they need lowered, CPU code
//! generator), ending in a signed Mach-O executable. Of rustc's codegen options, `panic=abort`, `opt-level` (`-O`),
//! `debug-assertions` and `overflow-checks` change what is built (the last three: the user crate's
//! `debug_assertions`, `overflow_checks` and `ub_checks` cfgs and its arithmetic's overflow checks); the others are
//! accepted and ignored. `--test` builds the program as `rustc --test` does: cfg `test`, and libtest's harness, which
//! runs the `#[test]` fns, as the entry point (`concorde_expand`'s `expand_test_harness`).
//!
//! A library (`--crate-type lib`, `rlib`, `dylib`, ..., or `#![crate_type = ".."]`) is not compiled on its own: its
//! build writes a manifest naming its sources and settings (`libs.rs`), and every program that links it compiles it
//! from source with the rest (`--extern name=manifest`, `--extern name=lib.rs`, or `-L dir` for `extern crate name;`).
//!
//! `concorde rustc ARGS`, or `concorde ARGS` whenever the first argument is not a command: rustc's command line, which is
//! what Cargo runs as `$RUSTC` (`rustc.rs`).
//!
//! `concorde scoreboard [file.rs]` builds `file.rs` (default: a std hello world) without stopping at the first failure
//! and prints the scoreboard (`--timings` output): per-stage wall time, how many bodies got through each stage, the
//! top failure reasons and what was emitted.

mod back;
mod bodies;
mod cfgtext;
mod check;
mod codegen;
mod devaids;
mod errors;
mod generate;
mod libs;
mod modwalk;
mod native;
mod pipeline;
mod pm;
mod repeat;
mod rss;
mod rustc;
mod score;
mod sig;
mod tables;

concorde_gpu::boot_at_start!(boot_specs, if wants_gpu);

/// Whether this run builds a program (the boot constructor asks before `main`; nothing else uses the GPU): versions,
/// prints and libraries (whose builds write a manifest and compile nothing) do not.
fn wants_gpu() -> bool {
    let args: Vec<String> = std::env::args().collect();
    if rustc::wanted(&args) {
        // Run by a build tool, which keeps what the compiler prints (Cargo shows it again on later fresh builds): the
        // wait for another process's GPU lock is not worth a line there.
        concorde_gpu::quiet_lock_wait();
        return rustc::builds_program(&rustc::args_of(&args));
    }
    let library = args.get(1).is_some_and(|a| a == "build")
        && long_values(&args, "--crate-type").last().is_some_and(|t| t != "bin" && !args.iter().any(|a| a == "--test"));
    !library
}

/// The system allocator, counted when `CONCORDE_MEM=1` (with `CONCORDE_TRACE`; docs/SPEED.md, "Memory").
#[global_allocator]
static ALLOC: concorde_cpu::mem::Counting = concorde_cpu::mem::Counting;

/// The front half's libraries plus the parser's (bodies are parsed on the GPU), built on boot threads.
fn boot_specs() -> Vec<concorde_gpu::LibrarySpec<'static>> {
    let mut v = concorde_front::specs();
    if !v.is_empty() {
        v.extend(concorde_syntax::specs());
        // Lowering's kernels, when the flat path runs on the GPU (`CONCORDE_FLAT=gpu`).
        if matches!(
            concorde_lower::flat::Mode::from_env(),
            concorde_lower::flat::Mode::Gpu | concorde_lower::flat::Mode::GpuCheck
        ) {
            v.push(concorde_lower::flat::gpu::spec());
        }
        // The back end's kernels, when code generation runs on the GPU (`codegen::on_gpu`).
        if crate::codegen::on_gpu() {
            v.extend(concorde_codegen::compile::specs());
        }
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

/// The values of a rustc flag given as `-X value` or `-Xvalue`, in order; for `-L` and `-l` without a `KIND=` prefix
/// (`-L native=dir`, `-l static=name`) or a `:rename` suffix (`-l name:other`).
fn flag_values(args: &[String], flag: &str) -> Vec<String> {
    let mut v = vec![];
    let mut i = 0;
    while i < args.len() {
        let val = if args[i] == flag {
            i += 1;
            args.get(i).cloned()
        } else {
            args[i].strip_prefix(flag).filter(|s| !s.is_empty()).map(str::to_string)
        };
        if let Some(val) = val {
            let val = match flag {
                "-L" => val.split_once('=').map_or(val.as_str(), |(_, x)| x),
                "-l" => {
                    let v = val.split_once('=').map_or(val.as_str(), |(_, x)| x);
                    v.split(':').next().unwrap_or(v)
                }
                _ => val.as_str(),
            };
            v.push(val.to_string());
        }
        i += 1;
    }
    v
}

/// The values of a long option given as `--name value` or `--name=value`, in order.
fn long_values(args: &[String], name: &str) -> Vec<String> {
    let mut v = vec![];
    let mut i = 0;
    while i < args.len() {
        if args[i] == name {
            i += 1;
            v.extend(args.get(i).cloned());
        } else if let Some(x) = args[i].strip_prefix(name).and_then(|x| x.strip_prefix('=')) {
            v.push(x.to_string());
        }
        i += 1;
    }
    v
}

/// `--extern [modifiers:]name[=path]` as `(name, path)` (the modifiers, `priv`, `noprelude`, ..., change nothing here).
fn extern_arg(e: &str) -> (String, Option<String>) {
    let (spec, path) = match e.split_once('=') {
        Some((s, p)) => (s, Some(p.to_string())),
        None => (e, None),
    };
    let name = spec.rsplit(':').next().unwrap_or(spec);
    (name.to_string(), path)
}

/// rustc's codegen options as given (`-C name[=value]`, `-Cname[=value]`, `-O` as `opt-level=3`), in order, names with
/// `_` as `-`.
struct CodegenOpts(Vec<(String, Option<String>)>);

fn codegen_opts(args: &[String]) -> CodegenOpts {
    let mut v = vec![];
    let mut i = 0;
    while i < args.len() {
        let opt = match args[i].as_str() {
            "-O" => Some("opt-level=3".to_string()),
            "-C" => {
                i += 1;
                args.get(i).cloned()
            }
            a => a.strip_prefix("-C").map(str::to_string),
        };
        if let Some(o) = opt {
            let (k, val) = match o.split_once('=') {
                Some((k, val)) => (k, Some(val.to_string())),
                None => (o.as_str(), None),
            };
            v.push((k.replace('_', "-"), val));
        }
        i += 1;
    }
    CodegenOpts(v)
}

impl CodegenOpts {
    fn iter(&self) -> impl Iterator<Item = &(String, Option<String>)> {
        self.0.iter()
    }

    /// The last value given for `name`.
    fn last(&self, name: &str) -> Option<Option<&str>> {
        self.0.iter().rev().find(|(k, _)| k == name).map(|(_, v)| v.as_deref())
    }

    /// A boolean option's value: no value, `y`, `yes`, `on` or `true` is on.
    fn flag(&self, name: &str) -> Option<bool> {
        self.last(name).map(|v| !matches!(v, Some("n" | "no" | "off" | "false")))
    }

    /// rustc's default: debug assertions on at `opt-level=0` (the default level), off at any other.
    fn debug_assertions(&self) -> bool {
        self.flag("debug-assertions").unwrap_or_else(|| matches!(self.last("opt-level"), None | Some(Some("0"))))
    }

    /// rustc's default: overflow checks follow debug assertions.
    fn overflow_checks(&self) -> bool {
        self.flag("overflow-checks").unwrap_or_else(|| self.debug_assertions())
    }
}

/// The build settings of a command line (`concorde build`'s or rustc's), with `edition` when it names none: the user
/// crate's edition and extra `--cfg`s (`name` or `name="value"`), its codegen options, libraries and names.
fn cfg_of(args: &[String], edition: u16) -> pipeline::Cfg {
    let edition = match long_values(args, "--edition").last() {
        Some(e) => e.parse().unwrap_or_else(|_| usage()),
        None => edition,
    };
    let cfgs: Vec<String> = long_values(args, "--cfg")
        .iter()
        .map(|c| match c.split_once('=') {
            Some((k, v)) => format!("{}={}", k.trim(), v.trim().trim_matches('"')),
            None => c.trim().to_string(),
        })
        .collect();
    let cg = codegen_opts(args);
    // `-Z ub-checks` (default: as debug assertions), the only `-Z` option that changes what is built here.
    let z = flag_values(args, "-Z");
    let ub_checks = z
        .iter()
        .rev()
        .find_map(|z| {
            let (k, v) = z.split_once('=').unwrap_or((z.as_str(), "yes"));
            (k.replace('_', "-") == "ub-checks").then_some(!matches!(v, "n" | "no" | "off" | "false"))
        })
        .unwrap_or_else(|| cg.debug_assertions());
    pipeline::Cfg {
        file: String::new(),
        out: String::new(),
        timings: args.iter().any(|a| a == "--timings"),
        dump_ir: args.iter().any(|a| a == "--dump-ir"),
        // rustc's `-C panic=abort` (`-Cpanic=abort`).
        panic_abort: cg.iter().any(|(k, v)| k == "panic" && v.as_deref() == Some("abort")),
        debug_assertions: cg.debug_assertions(),
        ub_checks,
        overflow_checks: cg.overflow_checks(),
        optimize: !matches!(cg.last("opt-level"), None | Some(Some("0"))),
        keep_going: false,
        edition,
        cfgs,
        // `-Z panic-abort-tests` only matters under `-C panic=abort` (the harness then runs each test in a child).
        test: args.iter().any(|a| a == "--test").then(|| z.iter().any(|v| v.replace('_', "-") == "panic-abort-tests")),
        lib_dirs: flag_values(args, "-L"),
        libs: flag_values(args, "-l"),
        externs: long_values(args, "--extern").iter().map(|e| extern_arg(e)).collect(),
        crate_name: long_values(args, "--crate-name").pop(),
        crate_type: long_values(args, "--crate-type").pop(),
        out_dir: long_values(args, "--out-dir").pop(),
        remap: long_values(args, "--remap-path-prefix")
            .iter()
            .filter_map(|e| e.rsplit_once('='))
            .map(|(k, v)| (k.into(), v.into()))
            .collect(),
        remap_scope: long_values(args, "--remap-path-scope").pop(),
        env_set: long_values(args, "--env-set")
            .iter()
            .filter_map(|e| e.split_once('='))
            .map(|(k, v)| (k.into(), v.into()))
            .collect(),
        metadata: cg.iter().filter(|(k, _)| k == "metadata").filter_map(|(_, v)| v.clone()).collect(),
        threads: std::env::var("CONCORDE_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or_else(default_threads),
        pm_host: false,
        pm_decls: None,
    }
}

fn usage() -> ! {
    eprintln!(
        "usage: concorde build file.rs -o out [--timings] [--edition N] [--cfg SPEC]... [--test] [-O] [-C OPT[=VALUE]]... \
         [--extern NAME[=PATH]]... [-L DIR]... [--crate-name N] [--crate-type T] [--out-dir DIR] | \
         concorde scoreboard [file.rs] [-o out]"
    );
    std::process::exit(2);
}

/// Development aid (`CONCORDE_EXIT_STAMP=1`): prints the uptime clock at `main`, at the end of the stages and right
/// before the process exits, so a parent that reads the same clock around the launch splits the external wall into
/// exec .. `main`, the build, the printing after it, and the kernel's teardown after `exit` (docs/SPEED.md, "Exit").
fn stamp(main_ns: u64) {
    if std::env::var_os("CONCORDE_EXIT_STAMP").is_some() {
        let total = pipeline::TOTAL_NS.load(std::sync::atomic::Ordering::Relaxed);
        eprintln!("[stamp] main {main_ns} total {total} exit {}", concorde_cpu::trace::uptime_ns());
    }
}

/// Development aid (`CONCORDE_EXIT_PROBE=tag,tag,...`, with `CONCORDE_EXIT_STAMP`): right before the exit, unmaps every
/// region of each listed VM tag (0 untagged, 241 large blocks, 242 small chunks, 240 `PageBuf`s), timing each, then
/// prints the exit stamp and `_exit`s (no handler may touch that memory again). With the outside measure of the
/// teardown this splits it by kind of memory (docs/SPEED.md, "Exit").
fn exit_probe(main_ns: u64) {
    use std::fmt::Write;
    let Ok(v) = std::env::var("CONCORDE_EXIT_PROBE") else { return };
    // Everything the loop below reads lives on the stack or in a mapping of a tag of its own (250): the heap's own
    // memory is among what it unmaps.
    let mut tags = [u32::MAX; 16];
    for (i, t) in v.split(',').filter_map(|t| t.parse::<u32>().ok()).take(16).enumerate() {
        tags[i] = t;
    }
    use concorde_cpu::mem::Region;
    let list = concorde_cpu::mem::vm_region_list();
    let n = list.len();
    let bytes = (n * std::mem::size_of::<Region>()).next_multiple_of(1 << 14);
    // SAFETY: a fresh mapping (VM tag 250) that holds a copy of the region list.
    let regions = unsafe {
        let (rw, anon) = (libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANON);
        let p = libc::mmap(std::ptr::null_mut(), bytes, rw, anon, 250 << 24, 0);
        assert_ne!(p, libc::MAP_FAILED);
        let p = p.cast::<Region>();
        std::ptr::copy_nonoverlapping(list.as_ptr(), p, n);
        std::slice::from_raw_parts(p, n)
    };
    let threads = {
        let mut list: libc::thread_act_array_t = std::ptr::null_mut();
        let mut n: libc::mach_msg_type_number_t = 0;
        // SAFETY: lists our own threads (the array and its ports leak: the process ends below).
        #[allow(deprecated)]
        unsafe {
            libc::task_threads(libc::mach_task_self(), &mut list, &mut n)
        };
        n
    };
    let res_all: u64 = regions.iter().map(|r| r.resident).sum();
    eprintln!("[exitfree] regions {n} threads {threads} resident {} MB", res_all >> 20);
    if std::env::var_os("CONCORDE_EXIT_PROBE_LIST").is_some() {
        let mut h: std::collections::BTreeMap<(u32, u8, bool), (usize, u64)> = Default::default();
        for r in regions {
            let e = h.entry((r.tag, r.share_mode, r.pager)).or_default();
            e.0 += 1;
            e.1 += r.resident;
        }
        for ((tag, sm, pager), (k, res)) in h {
            eprintln!("[exitfree] list tag {tag} share {sm} pager {pager}: {k} regions, {} MB", res >> 20);
        }
    }
    let total = pipeline::TOTAL_NS.load(std::sync::atomic::Ordering::Relaxed);
    // Printed through a buffer on the stack: stderr's lock reaches the heap.
    let mut out = StackText([0; 4096], 0);
    for &tag in tags.iter().filter(|&&t| t != u32::MAX) {
        let t = std::time::Instant::now();
        let (mut k, mut res) = (0, 0u64);
        // Untagged regions: only those of at least 1 MiB (the loader's columns), not the images' data.
        let min = if tag == 0 { 1 << 20 } else { 0 };
        for r in regions {
            if r.tag == tag && r.private_anon && r.resident > 0 && r.end - r.start >= min {
                // SAFETY: nothing runs after this but the stamp and `_exit` (measurement only).
                unsafe { libc::munmap(r.start as *mut libc::c_void, (r.end - r.start) as usize) };
                k += 1;
                res += r.resident;
            }
        }
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let _ = writeln!(out, "[exitfree] tag{tag} {ms:.2} ms ({k} regions, {} MB resident)", res >> 20);
    }
    let _ = writeln!(out, "[stamp] main {main_ns} total {total} exit {}", concorde_cpu::trace::uptime_ns());
    // SAFETY: writes the stack buffer to stderr.
    unsafe { libc::write(2, out.0.as_ptr().cast(), out.1) };
    // SAFETY: ends the process without running handlers.
    unsafe { libc::_exit(0) };
}

/// Text written into a fixed buffer (`exit_probe`).
struct StackText([u8; 4096], usize);

impl std::fmt::Write for StackText {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        let n = s.len().min(self.0.len() - self.1);
        self.0[self.1..self.1 + n].copy_from_slice(&s.as_bytes()[..n]);
        self.1 += n;
        Ok(())
    }
}

fn main() {
    // `CONCORDE_DETACH=1` (an experiment): this process only runs the build in a child and ends when the child reports
    // its end, leaving the child's teardown behind (docs/SPEED.md, "Exit").
    if let Some(code) = concorde_cpu::exit::detach() {
        // SAFETY: ends the launcher, which started nothing else.
        unsafe { libc::_exit(code) };
    }
    // The boot constructor's threads (device creation, the helpers) wait for this: dyld is done with the process start.
    concorde_gpu::boot::main_entered();
    let t0 = std::time::Instant::now();
    let main_ns = concorde_cpu::trace::uptime_ns();
    // A report on stderr if the process dies of a fault (`CONCORDE_CRASH_TRACE=1` names the frames).
    concorde_cpu::crash::install();
    // `CONCORDE_TRACE=<file>`: the whole-process timeline (docs/SPEED.md).
    concorde_cpu::trace::mark("main");
    concorde_cpu::trace::start_sampler();
    let args: Vec<String> = std::env::args().collect();
    // rustc's command line (`RUSTC=concorde cargo build`): versions, prints and libraries end here; a program's build
    // runs below, then writes the outputs rustc would (`rustc.rs`).
    if rustc::wanted(&args) {
        match rustc::job(&rustc::args_of(&args)) {
            Ok(rustc::Job::Exit(code)) => {
                use std::io::Write;
                let _ = std::io::stdout().flush();
                std::process::exit(code);
            }
            Ok(rustc::Job::Build(cfg, out)) => return run(*cfg, None, Some(out), t0, main_ns),
            Err((report, e)) => {
                report.error(&e);
                std::process::exit(1);
            }
        }
    }
    let mode = args.get(1).map(String::as_str).unwrap_or_else(|| usage());
    let file_arg = args.get(2).filter(|a| !a.starts_with('-')).cloned();
    let out_arg = args.iter().position(|a| a == "-o").and_then(|i| args.get(i + 1)).cloned();
    // The user crate's edition: `--edition`, default 2021 here.
    let mut cfg = cfg_of(&args, 2021);
    // The directory `concorde scoreboard` writes its hello world to (removed at the end).
    let mut scratch: Option<std::path::PathBuf> = None;
    match mode {
        "build" => {
            cfg.file = file_arg.unwrap_or_else(|| usage());
            // A library: its manifest, nothing compiled (`libs.rs`); no GPU work (with `--crate-type`, `wants_gpu` spared
            // the boot; `CONCORDE_BOOT=0` does it for `#![crate_type]`).
            let src = std::fs::read_to_string(&cfg.file).unwrap_or_default();
            let ty = libs::crate_type(&src, cfg.crate_type.as_deref());
            if ty != "bin" {
                cfg.out = out_arg.unwrap_or_default();
                if let Err(e) = libs::write_manifest(&cfg, &ty) {
                    eprintln!("concorde: error: {e}");
                    std::process::exit(1);
                }
                return;
            }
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
    run(cfg, scratch, None, t0, main_ns)
}

/// The build of `cfg` on a big stack, then the exit: `scratch` is removed, `outputs` (rustc's command line) are written
/// after a success, and an error is reported as rustc would (`--error-format=json`) or as concorde's.
fn run(
    cfg: pipeline::Cfg,
    scratch: Option<std::path::PathBuf>,
    outputs: Option<rustc::Outputs>,
    t0: std::time::Instant,
    main_ns: u64,
) {
    // Lowering and checking catch panics per function / chunk and count them; keep their messages off stderr
    // (`CONCORDE_PANICS=1` prints them). A panic that escapes is reported below from its payload.
    std::panic::set_hook(Box::new(|info| {
        if std::env::var_os("CONCORDE_PANICS").is_some() {
            eprintln!("{info}");
            if std::env::var_os("CONCORDE_PANICS").is_some_and(|v| v == "bt") {
                eprintln!("{}", std::backtrace::Backtrace::force_capture());
            }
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
    let error = |e: &str| match &outputs {
        Some(o) => o.report.error(e),
        None => eprintln!("concorde: error: {e}"),
    };
    match r {
        Ok(Ok(files)) => {
            if let Some(o) = &outputs
                && let Err(e) = o.finish(&files)
            {
                error(&e);
                std::process::exit(1);
            }
            exit_probe(main_ns);
            stamp(main_ns);
            // The executable is written and closed, the scoreboard printed: a launcher waiting for this process
            // (`CONCORDE_DETACH`) is told so, then the allocator's memory is given back on several threads and the
            // process ends, instead of leaving it all to the kernel's teardown on one (docs/SPEED.md, "Exit").
            // `CONCORDE_EXIT_RELEASE=0` returns from `main` instead.
            use std::io::Write;
            let _ = std::io::stdout().flush();
            concorde_cpu::exit::report(0);
            if concorde_cpu::exit::enabled() {
                concorde_cpu::exit::release_and_exit(0);
            }
        }
        Ok(Err(e)) => {
            error(&e);
            stamp(main_ns);
            concorde_cpu::exit::report(1);
            std::process::exit(1);
        }
        Err(p) => {
            let msg = p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()));
            error(&format!("internal error: {}", msg.unwrap_or_default()));
            concorde_cpu::exit::report(101);
            std::process::exit(101);
        }
    }
}
