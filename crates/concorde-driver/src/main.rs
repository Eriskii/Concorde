//! Concorde compiler driver: `concorde build ...`, `concorde scoreboard [file.rs]`, and rustc-compatible
//! `concorde [rustc] ARGS` (`rustc.rs`, invoked by Cargo as `$RUSTC`). Compiles the full linked crate graph from
//! source (libraries write manifests via `libs.rs`) into a signed Mach-O executable.

mod back;
mod bodies;
mod borrowck;
mod cfgtext;
mod check;
mod chip_test;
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
mod sysroot;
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

/// Worker thread cap for unpinned Cargo `build_script_build` processes: scales smoothly from 4 (8-core M1) to 8
/// (16+ core M5 Pro) so 2-4 concurrent build scripts (`serde_json`, `rkyv`, `tokio`) saturate the chip while larger
/// dependency waves (Bevy) stay well below thread-thrash limits. `CONCORDE_BUILD_SCRIPT_THREADS` overrides.
fn build_script_threads(cpu_threads: usize) -> usize {
    if let Some(n) = std::env::var("CONCORDE_BUILD_SCRIPT_THREADS").ok().and_then(|v| v.parse::<usize>().ok()) {
        return n.clamp(1, cpu_threads.max(1));
    }
    (cpu_threads / 2).clamp(4, 8).min(cpu_threads.max(1))
}

/// Whether `args` asks for Concorde CLI help (`-h`, `--help`, `help`, or `<subcommand> -h|--help`, excluding
/// `concorde cargo` and `concorde --chip-test`, which handle their own help flags).
fn is_help_request(args: &[String]) -> bool {
    match args.get(1).map(String::as_str) {
        Some("-h" | "--help" | "help") => true,
        Some("build" | "check" | "scoreboard" | "rustc") => args[2..].iter().any(|a| a == "-h" || a == "--help"),
        _ => false,
    }
}

/// Process CLI arguments with `@response-file` expansion cached once across `__mod_init_func` (`wants_gpu`,
/// `boot_specs`) and `main()` (skipping `@` expansion for `concorde cargo` and `--chip-test` passthroughs).
fn cached_args() -> &'static Result<Vec<String>, String> {
    static ARGS: std::sync::OnceLock<Result<Vec<String>, String>> = std::sync::OnceLock::new();
    ARGS.get_or_init(|| {
        let raw: Vec<String> = std::env::args().collect();
        if raw.len() <= 1
            || raw.get(1).is_some_and(|a| a == "cargo")
            || chip_test::is_requested(&raw)
            || is_help_request(&raw)
        {
            return Ok(raw);
        }
        rustc::expand_response_files(&raw)
    })
}

/// Whether this run builds a program (the boot constructor asks before `main`; nothing else uses the GPU): versions,
/// help, prints, `concorde cargo`, libraries (whose builds write a manifest and compile nothing), and CPU-only unit
/// specs do not.
fn wants_gpu() -> bool {
    let Ok(args) = cached_args() else {
        return false;
    };
    if args.len() <= 1
        || args.get(1).is_some_and(|a| a == "cargo")
        || chip_test::is_requested(args)
        || is_help_request(args)
        || is_rustdoc_test(args)
    {
        return false;
    }
    if rustc::wanted(args) {
        let rargs = rustc::args_of(args);
        if !rustc::builds_program(rargs) {
            return false;
        }
        let bs = is_cargo_build_script(rargs);
        apply_units(args);
        apply_strip_symbols(rargs, bs);
        let caps = concorde_cpu::Capabilities::global();
        if bs {
            // Cap global `cpu_threads` before any pool (`shared_pool`, `Loader::shared`, `Syn::shared`) spawns so
            // concurrent Cargo `build_script_build` processes saturate cores cleanly without 288-thread thrash.
            let mut bs_caps = caps;
            bs_caps.cpu_threads = build_script_threads(caps.cpu_threads);
            bs_caps.pinned = true;
            concorde_cpu::Capabilities::set_global(bs_caps);
        }
        if !caps.has_gpu() {
            return false;
        }
        if bs {
            // SAFETY: `wants_gpu()` executes inside `__mod_init_func` strictly single-threaded before any boot or
            // worker thread spawns. Setting these defaults (when unset) keeps `concorde-gpu.lock` strictly bounded to
            // the short `upload + resolve + header paths + collect` burst (~15 ms), skipping `concorde_lex`,
            // `concorde_syntax`, and `concorde_codegen` Metal shader boot across concurrent Cargo `build.rs` waves.
            for (k, v) in [
                ("CONCORDE_LOAD_LEX", "cpu"),
                ("CONCORDE_BODY_PARSE", "cpu"),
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
        && long_values(args, "--crate-type")
            .last()
            .is_some_and(|t| !matches!(t.as_str(), "bin" | "cdylib" | "staticlib") && !args.iter().any(|a| a == "--test"));
    if library {
        return false;
    }
    apply_units(args);
    apply_strip_symbols(args, false);
    concorde_cpu::Capabilities::global().has_gpu()
}

/// Whether this invocation stops after typeck + NLL borrowck (skipping lowering and codegen GPU shader boot).
fn is_check_only_invocation(args: &[String]) -> bool {
    if args.get(1).is_some_and(|a| a == "check") {
        return true;
    }
    rustc::wanted(args) && rustc::is_check_only(rustc::args_of(args))
}

/// The front half's libraries plus only the optional GPU stages enabled for this build, compiled on boot threads.
fn boot_specs() -> Vec<concorde_gpu::LibrarySpec<'static>> {
    if !concorde_cpu::Capabilities::global().has_gpu() {
        return vec![];
    }
    let check_only = cached_args().as_ref().is_ok_and(|a| is_check_only_invocation(a));
    let mut v = concorde_front::specs();
    if !v.is_empty() {
        if std::env::var_os("CONCORDE_LOAD_LEX").as_deref() != Some(std::ffi::OsStr::new("cpu")) {
            v.extend(concorde_lex::specs());
        }
        if std::env::var_os("CONCORDE_BODY_PARSE").as_deref() != Some(std::ffi::OsStr::new("cpu")) {
            v.extend(concorde_syntax::specs());
        }
        if !check_only && std::env::var_os("CONCORDE_LOWER_MERGE").as_deref() == Some(std::ffi::OsStr::new("gpu")) {
            v.extend(concorde_lower::specs());
        }
        // The back end's kernels, when code generation runs on the GPU (`codegen::on_gpu`).
        if !check_only && crate::codegen::on_gpu() {
            v.extend(concorde_codegen::compile::specs());
        }
    }
    v
}

/// Worker threads of the type check, the lowering shards and the stages around them: explicit pinned `--units` /
/// `CONCORDE_UNITS` counts are honored directly; on `>= 8`-core hosts auto-discovered counts leave two cores for the
/// driver and ADT table threads (clamped to 1..=16), while small 2–4 vCPU hosts (e.g. 3-vCPU CI VMs) use all cores
/// instead of collapsing to 1 thread. Results do not depend on it (`CONCORDE_THREADS` overrides).
fn default_threads_for(cpu_threads: usize, pinned: bool) -> usize {
    if pinned || cpu_threads <= 4 {
        cpu_threads.max(1)
    } else if cpu_threads < 8 {
        cpu_threads - 1
    } else {
        cpu_threads.saturating_sub(2).clamp(1, 16)
    }
}

fn default_threads() -> usize {
    let caps = concorde_cpu::Capabilities::global();
    default_threads_for(caps.cpu_threads, caps.pinned)
}

const STD_HELLO: &str = "fn main() {\n    println!(\"hi\");\n}\n";

fn opt_values(args: &[String], name: &str, eq_only: bool) -> Vec<String> {
    let mut v = vec![];
    let mut i = 0;
    while i < args.len() {
        let val = if args[i] == name {
            i += 1;
            args.get(i).cloned()
        } else if eq_only {
            args[i].strip_prefix(name).and_then(|s| s.strip_prefix('=')).map(str::to_string)
        } else {
            args[i].strip_prefix(name).filter(|s| !s.is_empty()).map(str::to_string)
        };
        v.extend(val);
        i += 1;
    }
    v
}

/// The raw values of a short flag given as `-X value` or `-Xvalue`, in order.
fn flag_values(args: &[String], flag: &str) -> Vec<String> {
    opt_values(args, flag, false)
}

/// The values of a long option given as `--name value` or `--name=value`, in order.
fn long_values(args: &[String], name: &str) -> Vec<String> {
    opt_values(args, name, true)
}

/// Parses `-L [KIND=]DIR` and `-F DIR` into `(lib_dirs, framework_dirs)`. Note that `-F` is also rustc's `--forbid`
/// lint flag, so `-F` values are treated as framework search directories only when they look like paths or exist on disk.
fn parse_lib_search(args: &[String]) -> (Vec<String>, Vec<String>) {
    let (mut lib_dirs, mut framework_dirs) = (vec![], vec![]);
    for val in flag_values(args, "-L") {
        match val.split_once('=') {
            Some(("framework", dir)) => framework_dirs.push(dir.to_string()),
            Some((_, dir)) => lib_dirs.push(dir.to_string()),
            None => lib_dirs.push(val),
        }
    }
    framework_dirs.extend(flag_values(args, "-F").into_iter().filter(|v| v.contains('/') || std::path::Path::new(v).is_dir()));
    (lib_dirs, framework_dirs)
}

/// Parses `-l [KIND[:MODIFIERS]=]NAME[:SUFFIX]` into `(libs, frameworks)` (ignoring `link-arg` and `raw-dylib`).
fn parse_link_libs(args: &[String]) -> (Vec<String>, Vec<String>) {
    let (mut libs, mut frameworks) = (vec![], vec![]);
    for val in flag_values(args, "-l") {
        let (kind, rest) = val.split_once('=').map_or(("", val.as_str()), |(k, x)| (k.split(':').next().unwrap_or(k), x));
        if matches!(kind, "link-arg" | "raw-dylib") {
            continue;
        }
        let name = rest.split(':').next().unwrap_or(rest).to_string();
        if kind == "framework" { frameworks.push(name); } else { libs.push(name); }
    }
    (libs, frameworks)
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

/// Resolves `--target TRIPLE` (last wins), defaulting to `TargetSpec::HOST` when omitted.
pub(crate) fn parse_target(args: &[String]) -> Result<concorde_load::TargetSpec, String> {
    let Some(t) = long_values(args, "--target").pop() else {
        return Ok(concorde_load::TargetSpec::HOST);
    };
    concorde_load::TargetSpec::from_triple(&t).ok_or_else(|| {
        let supported: Vec<&str> = concorde_load::TargetSpec::ALL.iter().map(|s| s.triple).collect();
        format!("unsupported target `{t}` (supported: {})", supported.join(", "))
    })
}

/// The build settings of a command line (`concorde build`'s or rustc's), with `edition` when it names none: the user
/// crate's edition and extra `--cfg`s (`name` or `name="value"`), its codegen options, libraries and names.
fn cfg_of(args: &[String], edition: u16, target: concorde_load::TargetSpec) -> pipeline::Cfg {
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
            build_script_threads(caps.cpu_threads)
        } else {
            default_threads()
        }
    });
    let opt_mode = cg.effective_opt_mode(build_script);
    let panic_abort = match cg.last("panic") {
        Some(Some("abort")) => true,
        Some(Some("unwind")) => false,
        _ => target.panic_abort_default,
    };
    let mut static_pie = false;
    for (_, val) in cg.iter().filter(|(k, _)| k == "target-feature") {
        if let Some(feats) = val {
            for feat in feats.split(',').map(str::trim) {
                if feat == "+crt-static" {
                    static_pie = true;
                } else if feat == "-crt-static" {
                    static_pie = false;
                }
            }
        }
    }
    pipeline::Cfg {
        target,
        timings: args.iter().any(|a| a == "--timings"),
        dump_ir: args.iter().any(|a| a == "--dump-ir"),
        // rustc's `-C panic=abort|unwind` (`-Cpanic=abort`), defaulting to `target.panic_abort_default`.
        panic_abort,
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
        sysroot: long_values(args, "--sysroot").pop(),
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
        static_pie,
        ..Default::default()
    }
}

/// Last non-wrapper panic message + source location recorded by the panic hook, surfaced if an outer `.join().unwrap()`
/// obscures the inner worker thread's panic as `called Result::unwrap() on an Err value: Any { .. }`.
static LAST_PANIC: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

fn format_panic_info(info: &std::panic::PanicHookInfo<'_>) -> String {
    let msg = info
        .payload()
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| info.payload().downcast_ref::<&str>().copied())
        .unwrap_or("non-string panic");
    match info.location() {
        Some(loc) => format!("{msg} at {}:{}:{}", loc.file(), loc.line(), loc.column()),
        None => msg.to_string(),
    }
}

/// The message of a caught panic (enriching opaque `JoinHandle::join().unwrap()` `Any { .. }` wrappers with the last
/// recorded inner worker panic location/message when available).
fn panic_message(p: &Box<dyn std::any::Any + Send>) -> String {
    let raw = p
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_default();
    if raw.is_empty() || raw.contains("Err` value: Any") || raw.contains("Err value: Any") {
        if let Some(root) = LAST_PANIC.lock().unwrap_or_else(|e| e.into_inner()).clone() {
            return if raw.is_empty() { root } else { format!("{raw} (inner panic: {root})") };
        }
    }
    raw
}

const USAGE: &str = "\
Concorde — GPU-accelerated Rust compiler

Usage:
  concorde build <file.rs> [OPTIONS]
  concorde check <file.rs> [OPTIONS]
  concorde cargo [--fast] <cargo-args...>
  concorde --chip-test [file.rs] [-o report.txt | --out report.txt] [--no-cross]
  concorde scoreboard [file.rs] [-o out]
  concorde [rustc] <rustc-args...>

Run `concorde <subcommand> --help` for subcommand-specific options.
Supported --target triples:
  aarch64-apple-darwin, x86_64-apple-darwin, aarch64-unknown-linux-gnu,
  x86_64-unknown-linux-gnu, aarch64-unknown-linux-musl, x86_64-unknown-linux-musl,
  aarch64-unknown-none
Supported --crate-type values:
  bin, lib, rlib, dylib, cdylib, staticlib, proc-macro";

const USAGE_BUILD: &str = "\
usage: concorde build <file.rs> [OPTIONS]

Options:
  -o <path>                    Write output binary/library to <path>
  --out-dir <dir>              Write output artifact(s) into <dir>
  --crate-name <name>          Override crate name
  --crate-type <type>          bin, lib, rlib, dylib, cdylib, staticlib, proc-macro
  --target <triple>            aarch64-apple-darwin (default), x86_64-apple-darwin,
                               aarch64-unknown-linux-gnu, x86_64-unknown-linux-gnu,
                               aarch64-unknown-linux-musl, x86_64-unknown-linux-musl,
                               aarch64-unknown-none
  --edition <year>             Rust edition (2015, 2018, 2021 [default], 2024)
  --cfg <spec>                 Pass a cfg predicate (`name` or `name=\"value\"`)
  --test                       Compile the #[test] harness
  --fast, -O[0|1|2|3|4..|s|z]  Optimization level (`--fast` for fast debug builds)
  -C <opt>[=<val>]             Codegen options (opt-level, panic, strip, target-feature, ...)
  --no-borrowck                Disable NLL borrow checking (on by default)
  --units <spec>               Execution units override (e.g. `all`, `cpu`, `cpu:4`)
  --timings                    Print per-stage compilation timings
  --dump-ir                    Print lowered IR summary counts
  --error-format=json          Emit rustc-compatible JSON diagnostics
  --remap-path-prefix F=T      Remap source and diagnostic paths
  --extern <name>[=<path>]     Link an external crate
  -L <dir>, -l <lib>           Library search paths and native libraries/frameworks
  --sysroot <dir>              Override Rust sysroot (must contain rust-src)
  @<file>                      Read additional arguments (one per line) from <file>";

const USAGE_CHECK: &str = "\
usage: concorde check <file.rs> [OPTIONS]

Runs front-end, type checking, and NLL borrow checking without lowering or codegen.

Options:
  --target <triple>            Target triple (see `concorde --help`)
  --edition <year>             Rust edition (2015, 2018, 2021 [default], 2024)
  --cfg <spec>                 Pass a cfg predicate
  --test                       Enable cfg(test)
  --no-borrowck                Disable NLL borrow checking (on by default)
  --timings                    Print per-stage timings
  --error-format=json          Emit rustc-compatible JSON diagnostics
  --remap-path-prefix F=T      Remap source and diagnostic paths
  --extern <name>[=<path>]     External crate path
  -L <dir>                     Library search path
  --sysroot <dir>              Override Rust sysroot
  @<file>                      Read additional arguments from <file>";

const USAGE_SCOREBOARD: &str = "\
usage: concorde scoreboard [file.rs] [-o out] [OPTIONS]

Compiles with --timings and keep-going diagnostics (defaults to built-in hello world).";

const USAGE_RUSTC: &str = "\
usage: concorde [rustc] <rustc-args...>

rustc-compatible CLI (used by Cargo via `RUSTC=concorde` or `concorde cargo ...`).
Supports -V/-vV, --print (cfg, crate-name, deployment-target, file-names, host-tuple,
link-args, native-static-libs, split-debuginfo, sysroot, target-cpus, target-features,
target-libdir, target-list), --emit, --crate-type, --out-dir, -o, -C, -Z, --extern,
-L/-l, --error-format=json, --json=artifacts, --remap-path-prefix, and @<response-file>.";

fn usage_for(subcmd: Option<&str>) -> &'static str {
    match subcmd {
        Some("build") => USAGE_BUILD,
        Some("check") => USAGE_CHECK,
        Some("scoreboard") => USAGE_SCOREBOARD,
        Some("rustc") => USAGE_RUSTC,
        _ => USAGE,
    }
}

fn usage() -> ! {
    eprintln!("{USAGE}");
    std::process::exit(2);
}

/// Locates `cargo` on `$PATH`, then `<sysroot>/bin/cargo`, then `$HOME/.cargo/bin/cargo`.
fn find_cargo() -> std::path::PathBuf {
    let path_dirs = std::env::var_os("PATH").into_iter().flat_map(|p| std::env::split_paths(&p).collect::<Vec<_>>());
    let fallbacks = [
        sysroot::resolve(None).ok().map(|sr| sr.join("bin")),
        std::env::var_os("HOME").map(|h| std::path::PathBuf::from(h).join(".cargo").join("bin")),
    ]
    .into_iter()
    .flatten();
    path_dirs
        .chain(fallbacks)
        .map(|d| d.join("cargo"))
        .find(|p| p.is_file())
        .unwrap_or_else(|| std::path::PathBuf::from("cargo"))
}

/// Detects whether `concorde cargo <cargo_args...>` invokes `cargo test` (or alias `t`), returning `Some(explicit_doc)`
/// where `explicit_doc` is `true` iff `--doc` was passed before `--`.
fn cargo_test_mode(cargo_args: &[String]) -> Option<bool> {
    let mut i = 0;
    let sub_idx = loop {
        let a = cargo_args.get(i)?.as_str();
        if a == "--" {
            return None;
        }
        if a.starts_with('+') {
            i += 1;
            continue;
        }
        if matches!(a, "-C" | "--color" | "--config" | "-Z" | "--explain") {
            i += 2;
            continue;
        }
        if a.starts_with('-') {
            i += 1;
            continue;
        }
        break i;
    };
    if !matches!(cargo_args[sub_idx].as_str(), "test" | "t") {
        return None;
    }
    let explicit_doc = cargo_args[sub_idx + 1..]
        .iter()
        .take_while(|a| a.as_str() != "--")
        .any(|a| a == "--doc");
    Some(explicit_doc)
}

/// Whether `args` is a Cargo `rustdoc --test` invocation (always passes `--test` alongside a rustdoc-only flag such
/// as `--test-run-directory`, `--test-args`, `--persist-doctests`, or `--test-builder`, never passed to `rustc`).
fn is_rustdoc_test(args: &[String]) -> bool {
    let has_test = args.iter().any(|a| a == "--test");
    let has_rustdoc_flag = args.iter().any(|a| {
        matches!(a.as_str(), "--test-run-directory" | "--test-args" | "--persist-doctests" | "--test-builder")
            || a.starts_with("--test-run-directory=")
            || a.starts_with("--test-args=")
            || a.starts_with("--persist-doctests=")
            || a.starts_with("--test-builder=")
    });
    has_test && has_rustdoc_flag
}

/// Handles Cargo's `Doc-tests` step when invoked via `RUSTDOC=<concorde>` under `concorde cargo test`:
/// stock `rustdoc` cannot parse Concorde's `.rlib` manifests (`E0786`), so explicit `--doc` fails with an actionable
/// message while default `concorde cargo test` reports 0 doc-tests cleanly so unit/integration tests succeed.
fn handle_rustdoc_test(args: &[String]) -> ! {
    if std::env::var_os("CONCORDE_CARGO_DOC_EXPLICIT").is_some() {
        eprintln!(
            "concorde: error: doc-tests (`--doc`) are not yet supported by Concorde \
             (stock rustdoc cannot read Concorde `.rlib` manifests); run `cargo test --doc` with rustc"
        );
        exit_rustc(1);
    }
    let krate = long_values(args, "--crate-name").pop().unwrap_or_else(|| "crate".into());
    println!();
    println!("running 0 tests");
    eprintln!(
        "concorde: note: skipping doc-tests for `{krate}` under `concorde cargo test` \
         (stock rustdoc cannot read Concorde `.rlib` manifests; run `cargo test --doc` with rustc)"
    );
    println!();
    println!("test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s");
    println!();
    exit_rustc(0);
}

#[derive(Debug, PartialEq, Eq)]
struct CargoExec {
    args: Vec<String>,
    /// Optional `(env_var, value)` override for forwarding `--fast` via `CARGO_ENCODED_RUSTFLAGS` or `RUSTFLAGS`.
    rustflags_env: Option<(&'static str, String)>,
    /// `Some(explicit_doc)` when invoking `cargo test` / `cargo t`.
    test_mode: Option<bool>,
}

/// Prepares `concorde cargo [--fast] <cargo-args...>`: strips Concorde's `--fast` flag (only before `--`, never as
/// the value of a Cargo option), forwards `--fast` into `CARGO_ENCODED_RUSTFLAGS` (if set, preserving `\x1f` encoding)
/// or `RUSTFLAGS` (preserving user flags), and detects `cargo test` doc-test handling.
fn prepare_cargo_invocation(
    cargo_args: &[String],
    rustflags: Option<&str>,
    encoded_rustflags: Option<&str>,
) -> CargoExec {
    const CARGO_TAKES_VAL: &[&str] = &[
        "-C", "-Z", "-p", "-j", "-F", "--color", "--config", "--explain", "--manifest-path", "--target-dir",
        "--target", "--profile", "--features", "--package", "--jobs", "--message-format", "--bin", "--example",
        "--test", "--bench", "--artifact-dir", "--lockfile-path",
    ];
    let mut args = Vec::with_capacity(cargo_args.len());
    let mut fast = false;
    let mut after_sep = false;
    let mut i = 0;
    while i < cargo_args.len() {
        let a = cargo_args[i].as_str();
        if !after_sep {
            if a == "--" {
                after_sep = true;
                args.push(cargo_args[i].clone());
                i += 1;
                continue;
            }
            if a == "--fast" {
                fast = true;
                i += 1;
                continue;
            }
            if CARGO_TAKES_VAL.contains(&a) && i + 1 < cargo_args.len() {
                args.push(cargo_args[i].clone());
                args.push(cargo_args[i + 1].clone());
                i += 2;
                continue;
            }
        }
        args.push(cargo_args[i].clone());
        i += 1;
    }
    let rustflags_env = if fast {
        if let Some(enc) = encoded_rustflags {
            let val = if enc.split('\x1f').any(|f| f == "--fast") {
                enc.to_string()
            } else if enc.is_empty() {
                "--fast".to_string()
            } else {
                format!("{enc}\x1f--fast")
            };
            Some(("CARGO_ENCODED_RUSTFLAGS", val))
        } else {
            let rf = rustflags.unwrap_or("");
            let val = if rf.split_whitespace().any(|f| f == "--fast") {
                rf.to_string()
            } else if rf.trim().is_empty() {
                "--fast".to_string()
            } else {
                format!("{rf} --fast")
            };
            Some(("RUSTFLAGS", val))
        }
    } else {
        None
    };
    let test_mode = cargo_test_mode(&args);
    CargoExec { args, rustflags_env, test_mode }
}

/// `concorde cargo [--fast] <args...>`: sets `RUSTC=<current_exe>` (forwarding `--fast` through `RUSTFLAGS` /
/// `CARGO_ENCODED_RUSTFLAGS` when passed, and setting `RUSTDOC=<current_exe>` for `cargo test` when `RUSTDOC` is unset
/// so Cargo's trailing `Doc-tests` step doesn't fail with `E0786` on Concorde `.rlib`s) and `exec`s `cargo`.
fn exec_cargo(cargo_args: &[String]) -> ! {
    let exe = std::env::current_exe().unwrap_or_else(|e| {
        eprintln!("concorde: error: cannot locate concorde executable: {e}");
        std::process::exit(1);
    });
    let rf = std::env::var("RUSTFLAGS").ok();
    let enc = std::env::var("CARGO_ENCODED_RUSTFLAGS").ok();
    let prep = prepare_cargo_invocation(cargo_args, rf.as_deref(), enc.as_deref());
    let cargo = find_cargo();
    let mut cmd = std::process::Command::new(&cargo);
    cmd.args(&prep.args).env("RUSTC", &exe);
    if let Some((k, v)) = &prep.rustflags_env {
        cmd.env(k, v);
    }
    if let Some(explicit_doc) = prep.test_mode
        && std::env::var_os("RUSTDOC").is_none()
    {
        cmd.env("RUSTDOC", &exe);
        if explicit_doc {
            cmd.env("CONCORDE_CARGO_DOC_EXPLICIT", "1");
        } else {
            cmd.env_remove("CONCORDE_CARGO_DOC_EXPLICIT");
        }
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        let err = cmd.exec();
        eprintln!("concorde: error: failed to exec `{}`: {err}", cargo.display());
        std::process::exit(127);
    }
    #[cfg(not(unix))]
    {
        match cmd.status() {
            Ok(s) => std::process::exit(s.code().unwrap_or(1)),
            Err(err) => {
                eprintln!("concorde: error: failed to run `{}`: {err}", cargo.display());
                std::process::exit(127);
            }
        }
    }
}

fn exit_rustc(code: i32) -> ! {
    use std::io::Write;
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    #[cfg(unix)]
    // SAFETY: all stdio output and manifest/dep-info writes have completed and flushed.
    unsafe {
        libc::_exit(code);
    }
    #[cfg(not(unix))]
    std::process::exit(code);
}

fn dispatch_rustc(rargs: &[String]) -> (pipeline::Cfg, rustc::Outputs) {
    match rustc::job(rargs) {
        Ok(rustc::Job::Exit(code)) => exit_rustc(code),
        Ok(rustc::Job::Build(cfg, out)) => (*cfg, out),
        Err((report, e)) => {
            report.error(&e);
            std::process::exit(1);
        }
    }
}

fn main() {
    let args = match cached_args() {
        Ok(a) => a.as_slice(),
        Err(e) => {
            eprintln!("concorde: error: {e}");
            std::process::exit(1);
        }
    };
    if args.get(1).is_some_and(|a| a == "cargo") {
        exec_cargo(&args[2..]);
    }
    if chip_test::is_requested(args) {
        chip_test::run(args);
    }
    if is_help_request(args) {
        let sub = args.get(1).map(String::as_str).filter(|s| matches!(*s, "build" | "check" | "scoreboard" | "rustc"));
        println!("{}", usage_for(sub));
        std::process::exit(0);
    }
    if args.len() <= 1 {
        usage();
    }
    if is_rustdoc_test(args) {
        handle_rustdoc_test(args);
    }
    // Fast path for non-program rustc invocations (manifests, `--print`, `-vV`): skips GPU boot & trace sampler.
    let rustc_args = rustc::wanted(args).then(|| rustc::args_of(args));
    if let Some(rargs) = rustc_args
        && !rustc::builds_program(rargs)
    {
        let (cfg, out) = dispatch_rustc(rargs);
        let t0 = std::time::Instant::now();
        apply_units(args);
        apply_strip_symbols(rargs, is_cargo_build_script(rargs));
        concorde_gpu::boot::main_entered();
        concorde_cpu::crash::install();
        let report = out.report;
        return run(cfg, None, Some(out), report, t0);
    }
    apply_units(args);
    let strip_args = rustc_args.unwrap_or(args);
    apply_strip_symbols(strip_args, rustc_args.is_some() && is_cargo_build_script(strip_args));
    concorde_gpu::boot::main_entered();
    let t0 = std::time::Instant::now();
    concorde_cpu::crash::install();
    concorde_cpu::trace::mark("main");
    concorde_cpu::trace::start_sampler();
    if let Some(rargs) = rustc_args {
        let (cfg, out) = dispatch_rustc(rargs);
        let report = out.report;
        return run(cfg, None, Some(out), report, t0);
    }
    let mode = args.get(1).map(String::as_str).unwrap_or_else(|| usage());
    let sub_args = &args[2..];
    let report = rustc::Report::of(sub_args);
    let fail = |e: &str| -> ! {
        if report.json {
            report.error(e);
        } else {
            let (code, body) = rustc::Report::split_code(e);
            match code {
                Some(c) => eprintln!("error[{c}]: {body}"),
                None => eprintln!("concorde: error: {body}"),
            }
        }
        std::process::exit(1);
    };
    if let Err(e) = rustc::validate_args(sub_args) {
        fail(&e);
    }
    let file_arg = rustc::input(sub_args).filter(|a| a != "-");
    let out_arg = flag_values(sub_args, "-o").pop();
    let target = match parse_target(sub_args) {
        Ok(t) => t,
        Err(e) => fail(&e),
    };
    // The user crate's edition: `--edition`, default 2021 here.
    let mut cfg = cfg_of(sub_args, 2021, target);
    cfg.json_errors = report.json;
    let explicit_types: Vec<String> = long_values(sub_args, "--crate-type")
        .iter()
        .flat_map(|v| v.split(','))
        .map(|s| s.trim().to_string())
        .collect();
    if let Err(e) = rustc::validate_crate_types(&explicit_types) {
        fail(&e);
    }
    // The directory `concorde scoreboard` writes its hello world to (removed at the end).
    let mut scratch: Option<std::path::PathBuf> = None;
    match mode {
        "build" => {
            cfg.file = file_arg.unwrap_or_else(|| usage());
            let src = std::fs::read_to_string(&cfg.file).unwrap_or_default();
            let name = libs::crate_name(std::path::Path::new(&cfg.file), &src, cfg.crate_name.as_deref());
            if let Err(e) = rustc::feature_gate(&src, &name, &cfg) {
                fail(&e);
            }
            let ty = if cfg.test.is_some() {
                "bin".to_string()
            } else {
                libs::crate_type(&src, cfg.crate_type.as_deref())
            };
            let resolve_out = |default_no_dir: String, default_in_dir: String| -> String {
                if let Some(o) = out_arg.clone() {
                    return o;
                }
                if let Some(dir) = cfg.out_dir.as_deref() {
                    if let Err(e) = std::fs::create_dir_all(dir) {
                        fail(&format!("{dir}: {e}"));
                    }
                    return std::path::Path::new(dir).join(default_in_dir).to_string_lossy().into_owned();
                }
                default_no_dir
            };
            match ty.as_str() {
                "bin" => {
                    cfg.output_kind = pipeline::OutputKind::Bin;
                    cfg.out = resolve_out("a.out".into(), rustc::file_name("bin", &name, "", cfg.target));
                }
                "cdylib" | "staticlib" => {
                    cfg.output_kind = if ty == "cdylib" { pipeline::OutputKind::Cdylib } else { pipeline::OutputKind::Staticlib };
                    let fname = rustc::file_name(&ty, &name, "", cfg.target);
                    cfg.out = resolve_out(fname.clone(), fname);
                }
                _ => {
                    // A library (`lib`/`rlib`/`proc-macro`/`dylib`): its manifest, nothing compiled (`libs.rs`).
                    cfg.out = out_arg.unwrap_or_default();
                    if let Err(e) = libs::write_manifest(&cfg, &ty) {
                        fail(&e);
                    }
                    return;
                }
            }
            cfg.user_src = Some(src);
        }
        "check" => {
            cfg.file = file_arg.unwrap_or_else(|| usage());
            let src = std::fs::read_to_string(&cfg.file).unwrap_or_default();
            let name = libs::crate_name(std::path::Path::new(&cfg.file), &src, cfg.crate_name.as_deref());
            if let Err(e) = rustc::feature_gate(&src, &name, &cfg) {
                fail(&e);
            }
            cfg.user_src = Some(src);
            cfg.check_only = true;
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
    run(cfg, scratch, None, report, t0)
}

/// The build of `cfg` on a big stack, then the exit: `scratch` is removed, `outputs` (rustc's command line) are written
/// after a success, and an error is reported as rustc would (`--error-format=json`) or as concorde's.
fn run(
    cfg: pipeline::Cfg,
    scratch: Option<std::path::PathBuf>,
    outputs: Option<rustc::Outputs>,
    report: rustc::Report,
    t0: std::time::Instant,
) {
    // Lowering and checking catch panics per function / chunk and count them; keep their messages off stderr
    // (`CONCORDE_PANICS=1` prints them). A panic that escapes is reported below from its payload.
    std::panic::set_hook(Box::new(|info| {
        let formatted = format_panic_info(info);
        if !formatted.contains("Err` value: Any") && !formatted.contains("Err value: Any") {
            *LAST_PANIC.lock().unwrap_or_else(|e| e.into_inner()) = Some(formatted);
        }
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
    let error = |e: &str| {
        if e.starts_with(errors::ALREADY_REPORTED_PREFIX) {
            return;
        }
        if outputs.is_some() || report.json {
            report.error(e);
        } else {
            let (code, body) = rustc::Report::split_code(e);
            match code {
                Some(c) => eprintln!("error[{c}]: {body}"),
                None => eprintln!("concorde: error: {body}"),
            }
        }
    };
    match r {
        Ok(Ok(files)) => {
            if let Some(o) = &outputs
                && let Err(e) = o.finish(&files)
            {
                error(&e);
                std::process::exit(1);
            }
            // All outputs, dep-info, trace files, temp dirs, unlinks, and proc-macro hosts have been cleanly flushed
            // and reaped above; bypass C++/ObjC/Metal/TLS `atexit` teardown on one-shot CLI success.
            exit_rustc(0);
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
            "-l", "objc", "-l", "dylib=z", "-l", "framework=AppKit", "-lframework=Metal:weak",
            "-l", "framework:+weak=QuartzCore", "-l", "static=foo:bar", "-l", "dylib=system_blocks",
            "-l", "link-arg=-ObjC", "-l", "raw-dylib=kernel32", "-L", "native=/tmp/lib",
            "-L", "native=/usr/lib/system", "-L", "framework=/opt/Frameworks",
            "-F", "/Library/Frameworks", "-F", "unsafe_code",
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
        for on in [
            &["-C", "strip=symbols"][..], &["-Cstrip=symbols"], &["-C", "strip=true"],
            &["--codegen", "strip=symbols"], &["--codegen=strip=symbols"], &["--fast"],
            &["-Oz"], &["-C", "opt-level=fast"], &["-C", "opt-level=z"],
        ] {
            assert!(codegen_opts(&args(on)).strip_symbols(), "expected strip on for {on:?}");
        }
        for off in [
            &["--fast", "-C", "strip=none"][..], &["-C", "strip=debuginfo"], &["-C", "strip=none"],
            &["-C", "strip=symbols", "-C", "strip=none"], &["-O", "-C", "opt-level=2"],
        ] {
            assert!(!codegen_opts(&args(off)).strip_symbols(), "expected strip off for {off:?}");
        }
    }

    #[test]
    fn parses_opt_mode_ladder_and_defaults() {
        use concorde_lower::opt_mode;
        for (a, want_mode, want_dbg, want_opt) in [
            (&[][..], opt_mode::DEFAULT, true, false), (&["-O0"], opt_mode::DEFAULT, true, false),
            (&["-C", "opt-level=0"], opt_mode::DEFAULT, true, false), (&["--fast"], opt_mode::FAST, true, false),
            (&["-C", "opt-level=fast"], opt_mode::FAST, true, false), (&["-O1"], opt_mode::O1, false, true),
            (&["-O2"], opt_mode::O2, false, true), (&["-O"], opt_mode::O3, false, true),
            (&["-O3"], opt_mode::O3, false, true), (&["-Os"], opt_mode::OS, false, true),
            (&["-C", "opt-level=s"], opt_mode::OS, false, true), (&["-Oz"], opt_mode::OZ, false, true),
            (&["-C", "opt-level=z"], opt_mode::OZ, false, true), (&["-O4"], 4, false, true),
            (&["-C", "opt-level=5"], 5, false, true), (&["-C", "opt-level=max"], 250, false, true),
            (&["-O999"], 250, false, true), (&["-O3", "--fast"], opt_mode::FAST, true, false),
            (&["--fast", "-O2"], opt_mode::O2, false, true),
        ] {
            let c = cfg_of(&args(a), 2021, concorde_load::TargetSpec::HOST);
            assert_eq!((c.opt_mode, c.debug_assertions, c.overflow_checks, c.optimize), (want_mode, want_dbg, want_dbg, want_opt), "args={a:?}");
        }
        assert!(!cfg_of(&args(&["--fast"]), 2021, concorde_load::TargetSpec::HOST).no_borrowck);
        assert!(cfg_of(&args(&["--fast", "--no-borrowck"]), 2021, concorde_load::TargetSpec::HOST).no_borrowck);
        // Bare-metal target defaults to panic=abort unless `-C panic=unwind` overrides.
        let bare = cfg_of(&args(&[]), 2021, concorde_load::TargetSpec::AARCH64_UNKNOWN_NONE);
        assert!(bare.panic_abort);
        assert!(bare.target.no_std_only);
        assert!(parse_target(&args(&["--target", "aarch64-unknown-linux-gnu"])).unwrap().is_elf());
        assert!(parse_target(&args(&["--target=sparc64-unknown-none"])).is_err());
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
        // Adaptive build-script thread cap scales from 4 (M1 8-core) to 8 (M5 Pro 16-18 core).
        assert_eq!(build_script_threads(1), 1);
        assert_eq!(build_script_threads(4), 4);
        assert_eq!(build_script_threads(8), 4);
        assert_eq!(build_script_threads(12), 6);
        assert_eq!(build_script_threads(16), 8);
        assert_eq!(build_script_threads(18), 8);
        assert_eq!(default_threads_for(1, false), 1);
        assert_eq!(default_threads_for(3, false), 3);
        assert_eq!(default_threads_for(4, false), 4);
        assert_eq!(default_threads_for(6, false), 5);
        assert_eq!(default_threads_for(8, false), 6);
        assert_eq!(default_threads_for(18, false), 16);
        assert_eq!(default_threads_for(18, true), 18);
    }

    #[test]
    fn recognizes_help_requests_without_clobbering_cargo() {
        for yes in [
            &["concorde", "--help"][..], &["concorde", "-h"], &["concorde", "help"],
            &["concorde", "build", "--help"], &["concorde", "build", "foo.rs", "-h"],
            &["concorde", "check", "--help"], &["concorde", "scoreboard", "-h"],
            &["concorde", "rustc", "--help"],
        ] {
            assert!(is_help_request(&args(yes)), "expected help for {yes:?}");
        }
        for no in [
            &["concorde"][..], &["concorde", "cargo", "--help"], &["concorde", "--chip-test", "--help"],
            &["concorde", "build", "foo.rs"], &["concorde", "-V"], &["concorde", "--print", "sysroot"],
        ] {
            assert!(!is_help_request(&args(no)), "unexpected help for {no:?}");
        }
    }

    #[test]
    fn detects_cargo_test_and_rustdoc_doctest_invocations() {
        assert_eq!(cargo_test_mode(&args(&["test"])), Some(false));
        assert_eq!(cargo_test_mode(&args(&["t", "--workspace"])), Some(false));
        assert_eq!(cargo_test_mode(&args(&["+nightly", "-q", "-C", "dir", "test", "--lib"])), Some(false));
        assert_eq!(cargo_test_mode(&args(&["test", "--", "--doc", "--nocapture"])), Some(false));
        assert_eq!(cargo_test_mode(&args(&["test", "--doc"])), Some(true));
        assert_eq!(cargo_test_mode(&args(&["--offline", "test", "--workspace", "--doc"])), Some(true));
        assert_eq!(cargo_test_mode(&args(&["build"])), None);
        assert_eq!(cargo_test_mode(&args(&["doc", "--no-deps"])), None);
        assert_eq!(cargo_test_mode(&args(&["--", "test"])), None);

        assert!(is_rustdoc_test(&args(&[
            "concorde", "--edition=2024", "--crate-type", "lib", "--crate-name", "resona",
            "--test", "src/lib.rs", "--test-run-directory", "/tmp/resona",
        ])));
        assert!(is_rustdoc_test(&args(&["concorde", "--test", "--test-args=--nocapture", "src/lib.rs"])));
        assert!(!is_rustdoc_test(&args(&["concorde", "--crate-name", "resona", "--test", "src/lib.rs", "--emit=link"])));
        assert!(!is_rustdoc_test(&args(&["concorde", "build", "--test", "src/lib.rs"])));
    }

    #[test]
    fn prepares_cargo_subcommands_with_fast_and_rustflags_forwarding() {
        // Plain `concorde cargo build` leaves RUSTFLAGS untouched.
        let plain = prepare_cargo_invocation(&args(&["build", "--release"]), Some("-C strip=symbols"), None);
        assert_eq!(plain.args, args(&["build", "--release"]));
        assert_eq!(plain.rustflags_env, None);
        assert_eq!(plain.test_mode, None);

        // `concorde cargo --fast build` and `concorde cargo build --fast` both strip `--fast` and forward via RUSTFLAGS.
        let before = prepare_cargo_invocation(&args(&["--fast", "build", "--timings"]), None, None);
        assert_eq!(before.args, args(&["build", "--timings"]));
        assert_eq!(before.rustflags_env, Some(("RUSTFLAGS", "--fast".into())));

        let after = prepare_cargo_invocation(&args(&["build", "--fast"]), Some("-C strip=none"), None);
        assert_eq!(after.args, args(&["build"]));
        assert_eq!(after.rustflags_env, Some(("RUSTFLAGS", "-C strip=none --fast".into())));

        // Preserves existing `CARGO_ENCODED_RUSTFLAGS` (`\x1f`-separated) without duplicating `--fast`.
        let enc = prepare_cargo_invocation(&args(&["check", "--fast"]), Some("ignored"), Some("-C\x1fstrip=symbols"));
        assert_eq!(enc.args, args(&["check"]));
        assert_eq!(enc.rustflags_env, Some(("CARGO_ENCODED_RUSTFLAGS", "-C\x1fstrip=symbols\x1f--fast".into())));

        let enc_dup = prepare_cargo_invocation(&args(&["--fast", "bench"]), None, Some("--fast\x1f-C\x1fstrip=none"));
        assert_eq!(enc_dup.args, args(&["bench"]));
        assert_eq!(enc_dup.rustflags_env, Some(("CARGO_ENCODED_RUSTFLAGS", "--fast\x1f-C\x1fstrip=none".into())));

        // `--fast` after `--` belongs to the user binary/test harness and is NOT stripped.
        let run_sep = prepare_cargo_invocation(&args(&["run", "--", "--fast", "arg"]), None, None);
        assert_eq!(run_sep.args, args(&["run", "--", "--fast", "arg"]));
        assert_eq!(run_sep.rustflags_env, None);

        // `concorde cargo --fast test --doc` detects explicit `--doc` after stripping `--fast`.
        let test_doc = prepare_cargo_invocation(&args(&["--fast", "test", "--doc"]), None, None);
        assert_eq!(test_doc.args, args(&["test", "--doc"]));
        assert_eq!(test_doc.rustflags_env, Some(("RUSTFLAGS", "--fast".into())));
        assert_eq!(test_doc.test_mode, Some(true));
    }
}
