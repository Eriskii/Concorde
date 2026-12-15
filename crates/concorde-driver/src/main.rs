//! `concorde build file.rs -o out [--timings] [--units SPEC] [--edition N] [--cfg NAME[="VALUE"]]... [--test] [-O]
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
mod borrowck;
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
mod rss;
mod rustc;
mod sched;
mod score;
mod sig;
mod tables;

#[global_allocator]
static ALLOC: concorde_cpu::FastAlloc = concorde_cpu::FastAlloc;

concorde_gpu::boot_at_start!(boot_specs, if wants_gpu);

/// Applies `--units SPEC` (if present on the command line) to the process-wide capability registry before hardware
/// discovery runs.
fn apply_units(args: &[String]) {
    if let Some(spec) = long_values(args, "--units").last() {
        concorde_cpu::Capabilities::set_global(concorde_cpu::Capabilities::from_spec(spec));
    }
}

/// Honors `--fast`, `-Oz`, `-C opt-level=fast|z`, `-C strip=symbols|true`, and unpinned Cargo `build_script_build`
/// defaults by setting `CONCORDE_STRIP_SYMS=1` (when unset) before worker threads start so local `LC_SYMTAB` symbols
/// are stripped automatically unless `-C strip=none|false|debuginfo` opts out.
fn apply_strip_symbols(args: &[String], build_script: bool) {
    if codegen_opts(args).effective_strip_symbols(build_script) && std::env::var_os("CONCORDE_STRIP_SYMS").is_none() {
        // SAFETY: called strictly single-threaded in `wants_gpu()` (`__mod_init_func`) or in `main()` before
        // `concorde_gpu::boot::main_entered()` releases boot threads or spawns any worker threads.
        unsafe { std::env::set_var("CONCORDE_STRIP_SYMS", "1") };
    }
}

/// Whether `args` is an unpinned Cargo build-script compilation (`--crate-name build_script_build` or
/// `build-script-build` under Cargo, without explicit `CONCORDE_THREADS`, `CONCORDE_UNITS`, or `--units`).
fn is_cargo_build_script(args: &[String]) -> bool {
    let is_bs = long_values(args, "--crate-name")
        .last()
        .is_some_and(|n| matches!(n.as_str(), "build_script_build" | "build-script-build"));
    if !is_bs {
        return false;
    }
    let under_cargo = std::env::var_os("CARGO_MAKEFLAGS").is_some() || std::env::var_os("CARGO_PKG_NAME").is_some();
    let pinned = std::env::var_os("CONCORDE_THREADS").is_some()
        || std::env::var_os("CONCORDE_UNITS").is_some()
        || !long_values(args, "--units").is_empty();
    under_cargo && !pinned
}

/// Whether this run builds a program (the boot constructor asks before `main`; nothing else uses the GPU): versions,
/// prints, libraries (whose builds write a manifest and compile nothing), and CPU-only unit specs do not.
fn wants_gpu() -> bool {
    let args: Vec<String> = std::env::args().collect();
    if rustc::wanted(&args) {
        let rargs = rustc::args_of(&args);
        if !rustc::builds_program(&rargs) {
            return false;
        }
        let bs = is_cargo_build_script(&rargs);
        apply_units(&args);
        apply_strip_symbols(&rargs, bs);
        let caps = concorde_cpu::Capabilities::global();
        if !caps.has_gpu() {
            return false;
        }
        if bs {
            // Cap global `cpu_threads` to 3..=4 before any pool (`shared_pool`, `Loader::shared`, `Syn::shared`)
            // spawns so concurrent Cargo `build_script_build` processes share CPU cleanly without 288-thread thrash.
            let mut bs_caps = caps;
            bs_caps.cpu_threads = (caps.cpu_threads / 4).clamp(3, 4);
            bs_caps.pinned = true;
            concorde_cpu::Capabilities::set_global(bs_caps);
            // SAFETY: `wants_gpu()` executes inside `__mod_init_func` strictly single-threaded before any boot or
            // worker thread spawns. Setting these defaults (when unset) uses burst-locked GPU body parse (`Early`),
            // `resolve`+`collect`+`body_paths`, while releasing `concorde-gpu.lock` across CPU lex, body macro rounds,
            // check, lowering, and CPU codegen (skipping 4 redundant Metal codegen shader setups per build script).
            for (k, v) in [
                ("CONCORDE_LOAD_LEX", "cpu"),
                ("CONCORDE_CHECK_CPU_ONLY", "1"),
                ("CONCORDE_DEFER_GPU_LOCK", "1"),
                ("CONCORDE_CG", "cpu"),
            ] {
                if std::env::var_os(k).is_none() {
                    unsafe { std::env::set_var(k, v) };
                }
            }
        }
        // Run by a build tool, which keeps what the compiler prints (Cargo shows it again on later fresh builds): the
        // wait for another process's GPU lock is not worth a line there.
        concorde_gpu::quiet_lock_wait();
        return true;
    }
    let library = args.get(1).is_some_and(|a| a == "build")
        && long_values(&args, "--crate-type").last().is_some_and(|t| t != "bin" && !args.iter().any(|a| a == "--test"));
    if library {
        return false;
    }
    apply_units(&args);
    apply_strip_symbols(&args, false);
    concorde_cpu::Capabilities::global().has_gpu()
}

/// The front half's libraries plus only the optional GPU stages enabled for this build, compiled on boot threads.
fn boot_specs() -> Vec<concorde_gpu::LibrarySpec<'static>> {
    if !concorde_cpu::Capabilities::global().has_gpu() {
        return vec![];
    }
    let mut v = concorde_front::specs();
    if !v.is_empty() {
        if std::env::var_os("CONCORDE_LOAD_LEX").as_deref() != Some(std::ffi::OsStr::new("cpu")) {
            v.extend(concorde_lex::specs());
        }
        if std::env::var_os("CONCORDE_BODY_PARSE").as_deref() != Some(std::ffi::OsStr::new("cpu")) {
            v.extend(concorde_syntax::specs());
        }
        if std::env::var_os("CONCORDE_LOWER_MERGE").as_deref() == Some(std::ffi::OsStr::new("gpu")) {
            v.extend(concorde_lower::specs());
        }
        // The back end's kernels, when code generation runs on the GPU (`codegen::on_gpu`).
        if crate::codegen::on_gpu() {
            v.extend(concorde_codegen::compile::specs());
        }
    }
    v
}

/// Worker threads of the type check, the lowering shards and the stages around them: explicit pinned `--units` /
/// `CONCORDE_UNITS` counts are honored directly, while auto-discovered counts leave two cores for the driver and ADT
/// table threads (clamped to 1..=16). Results do not depend on it (`CONCORDE_THREADS` overrides).
fn default_threads() -> usize {
    let caps = concorde_cpu::Capabilities::global();
    if caps.pinned {
        caps.cpu_threads.max(1)
    } else {
        caps.cpu_threads.saturating_sub(2).clamp(1, 16)
    }
}

const STD_HELLO: &str = "fn main() {\n    println!(\"hi\");\n}\n";

/// The raw values of a short flag given as `-X value` or `-Xvalue`, in order.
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
            v.push(val);
        }
        i += 1;
    }
    v
}

/// Parses `-L [KIND=]DIR` and `-F DIR` into `(lib_dirs, framework_dirs)`. Note that `-F` is also rustc's `--forbid`
/// lint flag, so `-F` values are treated as framework search directories only when they look like paths or exist as
/// directories on disk.
fn parse_lib_search(args: &[String]) -> (Vec<String>, Vec<String>) {
    let mut lib_dirs = vec![];
    let mut framework_dirs = vec![];
    for val in flag_values(args, "-L") {
        match val.split_once('=') {
            Some(("framework", dir)) => framework_dirs.push(dir.to_string()),
            Some((_, dir)) => lib_dirs.push(dir.to_string()),
            None => lib_dirs.push(val),
        }
    }
    for val in flag_values(args, "-F") {
        if val.contains('/') || std::path::Path::new(&val).is_dir() {
            framework_dirs.push(val);
        }
    }
    (lib_dirs, framework_dirs)
}

/// Parses `-l [KIND[:MODIFIERS]=]NAME[:SUFFIX]` into `(libs, frameworks)` (stripping modifiers and `:rename`/`:weak`;
/// ignoring `link-arg` and `raw-dylib` directives).
fn parse_link_libs(args: &[String]) -> (Vec<String>, Vec<String>) {
    let mut libs = vec![];
    let mut frameworks = vec![];
    for val in flag_values(args, "-l") {
        let (kind, rest) = match val.split_once('=') {
            Some((k, x)) => (k.split(':').next().unwrap_or(k), x),
            None => ("", val.as_str()),
        };
        if matches!(kind, "link-arg" | "raw-dylib") {
            continue;
        }
        let name = rest.split(':').next().unwrap_or(rest).to_string();
        if kind == "framework" {
            frameworks.push(name);
        } else {
            libs.push(name);
        }
    }
    (libs, frameworks)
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

/// rustc's codegen options as given (`-C name[=value]`, `-Cname[=value]`, `--codegen`, `-O` / `-O<N|s|z>`, `--fast`),
/// in order, names with `_` as `-`.
struct CodegenOpts(Vec<(String, Option<String>)>);

fn parse_opt_mode(val: Option<&str>) -> u8 {
    use concorde_lower::opt_mode;
    match val {
        None | Some("0") => opt_mode::DEFAULT,
        Some("1") => opt_mode::O1,
        Some("2") => opt_mode::O2,
        Some("3") => opt_mode::O3,
        Some("s" | "S") => opt_mode::OS,
        Some("z" | "Z") => opt_mode::OZ,
        Some("fast" | "FAST") => opt_mode::FAST,
        Some("max" | "MAX") => 250,
        Some(s) => match s.parse::<u32>() {
            Ok(n) if n >= opt_mode::INTENSE_MIN as u32 => n.clamp(opt_mode::INTENSE_MIN as u32, 250) as u8,
            _ => opt_mode::DEFAULT,
        },
    }
}

fn codegen_opts(args: &[String]) -> CodegenOpts {
    let mut v = vec![];
    let mut i = 0;
    while i < args.len() {
        let opt = match args[i].as_str() {
            "-O" => Some("opt-level=3".to_string()),
            "--fast" => Some("opt-level=fast".to_string()),
            "-C" | "--codegen" => {
                i += 1;
                args.get(i).cloned()
            }
            a => {
                if let Some(lvl) = a.strip_prefix("-O").filter(|s| !s.is_empty()) {
                    Some(format!("opt-level={lvl}"))
                } else {
                    a.strip_prefix("-C").or_else(|| a.strip_prefix("--codegen=")).map(str::to_string)
                }
            }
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

    /// Whether the command line explicitly passed `-O*`, `--fast`, or `-C opt-level=...`.
    fn has_explicit_opt_level(&self) -> bool {
        self.last("opt-level").is_some()
    }

    /// The active optimization mode (`concorde_lower::opt_mode::*`, last `-O*` / `--fast` / `-C opt-level=...` wins).
    fn opt_mode(&self) -> u8 {
        parse_opt_mode(self.last("opt-level").flatten())
    }

    /// The effective optimization mode: explicit `-O*` / `--fast` / `-C opt-level=...` always wins; unpinned Cargo
    /// `build_script_build` compilations with no explicit opt flag default to `opt_mode::FAST` (full typeck + NLL
    /// borrowck remain on, skipping heavy peephole/ICF/symbol-mangling on throwaway build scripts).
    fn effective_opt_mode(&self, build_script: bool) -> u8 {
        if build_script && !self.has_explicit_opt_level() {
            concorde_lower::opt_mode::FAST
        } else {
            self.opt_mode()
        }
    }

    /// rustc's default: debug assertions on in Default (`-O0`) and `--fast`, off in `1..=254` (`-O1..3,s,z,4+`).
    fn debug_assertions(&self) -> bool {
        self.flag("debug-assertions").unwrap_or_else(|| {
            matches!(self.opt_mode(), concorde_lower::opt_mode::DEFAULT | concorde_lower::opt_mode::FAST)
        })
    }

    /// rustc's default: overflow checks follow debug assertions.
    fn overflow_checks(&self) -> bool {
        self.flag("overflow-checks").unwrap_or_else(|| self.debug_assertions())
    }

    /// Whether local `LC_SYMTAB` symbols should be stripped: explicit `-C strip=symbols|true`, or automatically in
    /// `--fast` / `-Oz` / unpinned Cargo `build_script_build` (when no opt flag was given), unless
    /// `-C strip=none|false|debuginfo` explicitly opts out.
    fn effective_strip_symbols(&self, build_script: bool) -> bool {
        match self.last("strip") {
            Some(Some("symbols" | "true")) => true,
            Some(Some("none" | "false" | "debuginfo")) => false,
            _ => matches!(
                self.effective_opt_mode(build_script),
                concorde_lower::opt_mode::FAST | concorde_lower::opt_mode::OZ
            ),
        }
    }

    #[cfg(test)]
    fn strip_symbols(&self) -> bool {
        self.effective_strip_symbols(false)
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
    let (lib_dirs, framework_dirs) = parse_lib_search(args);
    let (libs, frameworks) = parse_link_libs(args);
    let build_script = is_cargo_build_script(args);
    let threads = std::env::var("CONCORDE_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or_else(|| {
        let caps = concorde_cpu::Capabilities::global();
        if build_script && !caps.pinned {
            (caps.cpu_threads / 4).clamp(3, 4)
        } else {
            default_threads()
        }
    });
    let opt_mode = cg.effective_opt_mode(build_script);
    pipeline::Cfg {
        timings: args.iter().any(|a| a == "--timings"),
        dump_ir: args.iter().any(|a| a == "--dump-ir"),
        // rustc's `-C panic=abort` (`-Cpanic=abort`).
        panic_abort: cg.iter().any(|(k, v)| k == "panic" && v.as_deref() == Some("abort")),
        debug_assertions: cg.debug_assertions(),
        ub_checks,
        overflow_checks: cg.overflow_checks(),
        optimize: matches!(opt_mode, 1..=254),
        opt_mode,
        no_borrowck: args.iter().any(|a| a == "--no-borrowck"),
        edition,
        cfgs,
        // `-Z panic-abort-tests` only matters under `-C panic=abort` (the harness then runs each test in a child).
        test: args.iter().any(|a| a == "--test").then(|| z.iter().any(|v| v.replace('_', "-") == "panic-abort-tests")),
        lib_dirs,
        libs,
        framework_dirs,
        frameworks,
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
        threads,
        build_script,
        ..Default::default()
    }
}

/// The message of a caught panic (empty if its payload is not a string).
fn panic_message(p: &Box<dyn std::any::Any + Send>) -> String {
    p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default()
}

fn usage() -> ! {
    eprintln!(
        "usage: concorde build file.rs -o out [--timings] [--units SPEC] [--edition N] [--cfg SPEC]... [--test] \
         [--fast] [--no-borrowck] [-O[0|1|2|3|4..|s|z]] [-C OPT[=VALUE]]... [--extern NAME[=PATH]]... [-L DIR]... \
         [--crate-name N] [--crate-type T] [--out-dir DIR] | concorde scoreboard [file.rs] [-o out]"
    );
    std::process::exit(2);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    // Fast path for non-program rustc invocations (Cargo's `--crate-type lib/rlib/proc-macro` manifests, `--print`,
    // `-vV`): skips GPU boot handshake, crash signal installation, and trace sampler startup.
    let rustc_mode = rustc::wanted(&args);
    let rustc_args = rustc_mode.then(|| rustc::args_of(&args));
    if let Some(rargs) = rustc_args.as_deref()
        && !rustc::builds_program(rargs)
    {
        match rustc::job(rargs) {
            Ok(rustc::Job::Exit(code)) => {
                use std::io::Write;
                let _ = std::io::stdout().flush();
                std::process::exit(code);
            }
            Ok(rustc::Job::Build(cfg, out)) => {
                let t0 = std::time::Instant::now();
                apply_units(&args);
                apply_strip_symbols(rargs, is_cargo_build_script(rargs));
                concorde_gpu::boot::main_entered();
                concorde_cpu::crash::install();
                return run(*cfg, None, Some(out), t0);
            }
            Err((report, e)) => {
                report.error(&e);
                std::process::exit(1);
            }
        }
    }
    apply_units(&args);
    let strip_args = rustc_args.as_deref().unwrap_or(&args);
    apply_strip_symbols(strip_args, rustc_args.is_some() && is_cargo_build_script(strip_args));
    // The boot constructor's threads (device creation, the helpers) wait for this: dyld is done with the process start.
    concorde_gpu::boot::main_entered();
    let t0 = std::time::Instant::now();
    // A report on stderr if the process dies of a fault (`CONCORDE_CRASH_TRACE=1` names the frames).
    concorde_cpu::crash::install();
    // `CONCORDE_TRACE=<file>`: the whole-process timeline (docs/SPEED.md).
    concorde_cpu::trace::mark("main");
    concorde_cpu::trace::start_sampler();
    // rustc's command line (`RUSTC=concorde cargo build`): program builds run below, then write rustc's outputs.
    if let Some(rargs) = rustc_args.as_deref() {
        match rustc::job(rargs) {
            Ok(rustc::Job::Exit(code)) => {
                use std::io::Write;
                let _ = std::io::stdout().flush();
                std::process::exit(code);
            }
            Ok(rustc::Job::Build(cfg, out)) => return run(*cfg, None, Some(out), t0),
            Err((report, e)) => {
                report.error(&e);
                std::process::exit(1);
            }
        }
    }
    let mode = args.get(1).map(String::as_str).unwrap_or_else(|| usage());
    let file_arg = args.get(2..).and_then(rustc::input).filter(|a| a != "-");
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
    run(cfg, scratch, None, t0)
}

/// The build of `cfg` on a big stack, then the exit: `scratch` is removed, `outputs` (rustc's command line) are written
/// after a success, and an error is reported as rustc would (`--error-format=json`) or as concorde's.
fn run(
    cfg: pipeline::Cfg,
    scratch: Option<std::path::PathBuf>,
    outputs: Option<rustc::Outputs>,
    t0: std::time::Instant,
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
    // The expansion and lowering recurse over deep trees: run on a 64 MiB stack.
    let h = std::thread::Builder::new().stack_size(64 << 20).spawn(move || pipeline::build(&cfg, t0)).unwrap();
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
            use std::io::Write;
            let _ = std::io::stdout().flush();
        }
        Ok(Err(e)) => {
            error(&e);
            std::process::exit(1);
        }
        Err(p) => {
            error(&format!("internal error: {}", panic_message(&p)));
            std::process::exit(101);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(s: &[&str]) -> Vec<String> {
        s.iter().map(|x| x.to_string()).collect()
    }

    #[test]
    fn parses_link_libs_and_frameworks() {
        let a = args(&[
            "-l",
            "objc",
            "-l",
            "dylib=z",
            "-l",
            "framework=AppKit",
            "-lframework=Metal:weak",
            "-l",
            "framework:+weak=QuartzCore",
            "-l",
            "static=foo:bar",
            "-l",
            "dylib=system_blocks",
            "-l",
            "link-arg=-ObjC",
            "-l",
            "raw-dylib=kernel32",
            "-L",
            "native=/tmp/lib",
            "-L",
            "native=/usr/lib/system",
            "-L",
            "framework=/opt/Frameworks",
            "-F",
            "/Library/Frameworks",
            "-F",
            "unsafe_code",
        ]);
        let (libs, frameworks) = parse_link_libs(&a);
        assert_eq!(libs, vec!["objc", "z", "foo", "system_blocks"]);
        assert_eq!(frameworks, vec!["AppKit", "Metal", "QuartzCore"]);
        let (lib_dirs, fw_dirs) = parse_lib_search(&a);
        assert_eq!(lib_dirs, vec!["/tmp/lib", "/usr/lib/system"]);
        assert_eq!(fw_dirs, vec!["/opt/Frameworks", "/Library/Frameworks"]);
    }

    #[test]
    fn parses_strip_symbols_option() {
        assert!(codegen_opts(&args(&["-C", "strip=symbols"])).strip_symbols());
        assert!(codegen_opts(&args(&["-Cstrip=symbols"])).strip_symbols());
        assert!(codegen_opts(&args(&["-C", "strip=true"])).strip_symbols());
        assert!(codegen_opts(&args(&["--codegen", "strip=symbols"])).strip_symbols());
        assert!(codegen_opts(&args(&["--codegen=strip=symbols"])).strip_symbols());
        assert!(codegen_opts(&args(&["--fast"])).strip_symbols());
        assert!(codegen_opts(&args(&["-Oz"])).strip_symbols());
        assert!(codegen_opts(&args(&["-C", "opt-level=fast"])).strip_symbols());
        assert!(codegen_opts(&args(&["-C", "opt-level=z"])).strip_symbols());
        assert!(!codegen_opts(&args(&["--fast", "-C", "strip=none"])).strip_symbols());
        assert!(!codegen_opts(&args(&["-C", "strip=debuginfo"])).strip_symbols());
        assert!(!codegen_opts(&args(&["-C", "strip=none"])).strip_symbols());
        assert!(!codegen_opts(&args(&["-C", "strip=symbols", "-C", "strip=none"])).strip_symbols());
        assert!(!codegen_opts(&args(&["-O", "-C", "opt-level=2"])).strip_symbols());
    }

    #[test]
    fn parses_opt_mode_ladder_and_defaults() {
        use concorde_lower::opt_mode;
        let check = |a: &[&str], want_mode: u8, want_dbg: bool, want_opt: bool| {
            let c = cfg_of(&args(a), 2021);
            assert_eq!(c.opt_mode, want_mode, "args={a:?}");
            assert_eq!(c.debug_assertions, want_dbg, "args={a:?}");
            assert_eq!(c.overflow_checks, want_dbg, "args={a:?}");
            assert_eq!(c.optimize, want_opt, "args={a:?}");
        };
        check(&[], opt_mode::DEFAULT, true, false);
        check(&["-O0"], opt_mode::DEFAULT, true, false);
        check(&["-C", "opt-level=0"], opt_mode::DEFAULT, true, false);
        check(&["--fast"], opt_mode::FAST, true, false);
        check(&["-C", "opt-level=fast"], opt_mode::FAST, true, false);
        check(&["-O1"], opt_mode::O1, false, true);
        check(&["-O2"], opt_mode::O2, false, true);
        check(&["-O"], opt_mode::O3, false, true);
        check(&["-O3"], opt_mode::O3, false, true);
        check(&["-Os"], opt_mode::OS, false, true);
        check(&["-C", "opt-level=s"], opt_mode::OS, false, true);
        check(&["-Oz"], opt_mode::OZ, false, true);
        check(&["-C", "opt-level=z"], opt_mode::OZ, false, true);
        check(&["-O4"], 4, false, true);
        check(&["-C", "opt-level=5"], 5, false, true);
        check(&["-C", "opt-level=max"], 250, false, true);
        check(&["-O999"], 250, false, true);
        check(&["-O3", "--fast"], opt_mode::FAST, true, false);
        check(&["--fast", "-O2"], opt_mode::O2, false, true);

        assert!(!cfg_of(&args(&["--fast"]), 2021).no_borrowck);
        assert!(cfg_of(&args(&["--fast", "--no-borrowck"]), 2021).no_borrowck);
    }

    #[test]
    fn build_script_defaults_to_fast_and_strips_symbols_unless_overridden() {
        use concorde_lower::opt_mode;
        // Unpinned Cargo build script with no explicit opt flag -> FAST + strip symbols.
        let plain = codegen_opts(&args(&["--crate-name", "build_script_build", "build.rs"]));
        assert!(!plain.has_explicit_opt_level());
        assert_eq!(plain.effective_opt_mode(true), opt_mode::FAST);
        assert!(plain.effective_strip_symbols(true));
        // Non-build-script stays DEFAULT and unstripped.
        assert_eq!(plain.effective_opt_mode(false), opt_mode::DEFAULT);
        assert!(!plain.effective_strip_symbols(false));
        // Explicit `-C strip=none` opts out of stripping on build scripts while keeping FAST.
        let no_strip = codegen_opts(&args(&["--crate-name", "build_script_build", "-C", "strip=none", "build.rs"]));
        assert_eq!(no_strip.effective_opt_mode(true), opt_mode::FAST);
        assert!(!no_strip.effective_strip_symbols(true));
        // Explicit `-O0` / `-C opt-level=0` / `-O2` overrides build-script FAST default.
        let explicit_o0 = codegen_opts(&args(&["--crate-name", "build_script_build", "-C", "opt-level=0", "build.rs"]));
        assert!(explicit_o0.has_explicit_opt_level());
        assert_eq!(explicit_o0.effective_opt_mode(true), opt_mode::DEFAULT);
        assert!(!explicit_o0.effective_strip_symbols(true));
        let explicit_o2 = codegen_opts(&args(&["--crate-name", "build_script_build", "-O2", "build.rs"]));
        assert!(explicit_o2.has_explicit_opt_level());
        assert_eq!(explicit_o2.effective_opt_mode(true), opt_mode::O2);
        assert!(!explicit_o2.effective_strip_symbols(true));
    }
}
