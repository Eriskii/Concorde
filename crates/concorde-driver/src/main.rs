//! Concorde compiler driver: `concorde build ...`, `concorde scoreboard [file.rs]`, and rustc-compatible
//! `concorde [rustc] ARGS` (`rustc.rs`, invoked by Cargo as `$RUSTC`). Compiles the full linked crate graph from
//! source (libraries write manifests via `libs.rs`) into a signed Mach-O executable.

mod back;
mod bodies;
mod borrowck;
mod cfgtext;
mod check;
mod chip_test;
mod cli;
mod codegen;
mod devaids;
mod errors;
mod generate;
mod inc;
mod inc_opt;
mod inc_patch;
mod libs;
mod mem_run;
mod modwalk;
mod native;
mod pgo;
mod pipeline;
mod pm;
mod rss;
mod rustc;
mod sched;
mod score;
mod sig;
mod store;
mod superopt_ssa;
mod sysroot;
mod tables;

pub(crate) use cli::{cfg_of, codegen_opts, flag_values, long_values, parse_target};

#[global_allocator]
static ALLOC: concorde_cpu::FastAlloc = concorde_cpu::FastAlloc;

concorde_gpu::boot_at_start!(boot_specs, if wants_gpu);

const STD_HELLO: &str = "fn main() {\n    println!(\"hi\");\n}\n";

/// Process CLI arguments with `@response-file` expansion cached once across `__mod_init_func` (`wants_gpu`,
/// `boot_specs`) and `main()` (skipping `@` expansion for `concorde cargo` and `--chip-test` passthroughs).
fn cached_args() -> &'static Result<Vec<String>, String> {
    static ARGS: std::sync::OnceLock<Result<Vec<String>, String>> = std::sync::OnceLock::new();
    ARGS.get_or_init(|| {
        let raw: Vec<String> = std::env::args().collect();
        if raw.len() <= 1
            || raw
                .get(1)
                .is_some_and(|a| matches!(a.as_str(), "cargo" | "store" | "pgo-sample" | "superopt-mine"))
            || chip_test::is_requested(&raw)
            || cli::is_help_request(&raw)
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
        || args
            .get(1)
            .is_some_and(|a| matches!(a.as_str(), "cargo" | "store" | "pgo-sample" | "superopt-mine"))
        || chip_test::is_requested(args)
        || cli::is_help_request(args)
        || cli::is_rustdoc_test(args)
    {
        return false;
    }
    if rustc::wanted(args) {
        let rargs = rustc::args_of(args);
        if !rustc::builds_program(rargs) {
            return false;
        }
        let bs = cli::is_cargo_build_script(rargs);
        cli::apply_units(args);
        // Cap global `cpu_threads` before any pool (`shared_pool`, `Loader::shared`, `Syn::shared`, `pm::hosts`)
        // spawns so concurrent Cargo `concorde check` / `concorde build` / `build_script_build` workers saturate
        // cores cleanly without 6x14 = 84-thread oversubscription (load avg spikes).
        cli::apply_cargo_concurrency(rargs, bs);
        let caps = concorde_cpu::Capabilities::global();
        if !caps.has_gpu() {
            return false;
        }
        if bs {
            // SAFETY: `wants_gpu()` executes inside `__mod_init_func` strictly single-threaded before any boot or
            // worker thread spawns. Keep async `boot_at_start!` compiling ONLY `concorde_front::specs()` (needed by
            // `concorde_resolve`/`concorde_ty`) while running lex/body-parse/check/codegen on CPU and deferring
            // `concorde-gpu.lock` strictly to the short `< 2 ms` resolve+collect burst!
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
    cli::apply_units(args);
    concorde_cpu::Capabilities::global().has_gpu()
}

/// Whether this CLI invocation may satisfy `--incremental` via `try_incremental_fast_path` (100% zero-GPU NoOp /
/// CommentOnly / BodyOnly APFS patch / check), so we should keep `concorde_gpu::boot`'s Metal shader boot gate closed
/// until `try_incremental_fast_path` misses — eliminating Metal device init, shader compilation CPU contention, and
/// `concorde-gpu.lock` acquisition on hot incremental hits while keeping cold builds (`false`) 100% eagerly booted.
fn defer_gpu_boot_for_incremental(args: &[String], env_inc: Option<&str>) -> bool {
    if args.get(1).is_some_and(|m| matches!(m.as_str(), "run" | "watch" | "scoreboard" | "precompile-std" | "precompile"))
    {
        return false;
    }
    let mut explicit_inc = false;
    let mut explicit_off = false;
    let mut has_cg_inc = false;
    let mut i = 1usize;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--" {
            break;
        }
        if a == "--in-memory" || a == "--mem" || a == "--dump-ir" {
            return false;
        }
        if a == "--no-incremental" {
            explicit_inc = false;
            explicit_off = true;
        } else if a == "--incremental" || a.starts_with("--incremental=") {
            explicit_inc = true;
            explicit_off = false;
        } else if a == "-C" {
            if let Some(next) = args.get(i + 1)
                && next.starts_with("incremental=")
                && next.len() > "incremental=".len()
            {
                has_cg_inc = true;
            }
            i += 1;
        } else if let Some(rest) = a.strip_prefix("-C")
            && rest.starts_with("incremental=")
            && rest.len() > "incremental=".len()
        {
            has_cg_inc = true;
        }
        i += 1;
    }
    if explicit_off {
        return false;
    }
    if explicit_inc {
        return true;
    }
    if env_inc == Some("0") {
        return false;
    }
    has_cg_inc || env_inc == Some("1")
}

/// Whether this invocation stops after typeck + NLL borrowck (skipping lowering and codegen GPU shader boot).
fn is_check_only_invocation(args: &[String]) -> bool {
    if args.get(1).is_some_and(|a| a == "check") {
        return true;
    }
    rustc::wanted(args) && rustc::is_check_only(rustc::args_of(args))
}

/// Returns `(need_cg_specs, need_awake_spec)` for Metal boot-thread shader compilation.
/// Native SSA optimization builds (`-O1..-O4`, `-Os`, `-Oz`) never run GPU stencil codegen on the target binary
/// (only an in-process shared-world proc-macro host can, which requires `--extern`), while `-O3` (fast GPU+E-Graph
/// superopt tier unless `--no-superopt` / `CONCORDE_NO_O3_SUPEROPT=1`) and `-O4`/`--superopt` keep `awake::SPEC`
/// compiled for Metal GPU superoptimization.
fn boot_shader_flags_with(
    args: &[String],
    no_ssa_env: bool,
    lower_merge_gpu: bool,
    no_o3_superopt_env: bool,
) -> (bool, bool) {
    if is_check_only_invocation(args) {
        return (false, false);
    }
    let cg = codegen_opts(args);
    let opt_mode = cg.opt_mode_raw();
    let target = parse_target(args).unwrap_or(concorde_load::TargetSpec::HOST);
    let ssa_target = matches!(
        (target.arch, target.os),
        (
            concorde_load::Arch::Aarch64,
            concorde_load::Os::MacOs | concorde_load::Os::Linux | concorde_load::Os::Android | concorde_load::Os::None
        ) | (concorde_load::Arch::X86_64, concorde_load::Os::Linux | concorde_load::Os::MacOs)
    );
    let run_ssa_opt = !no_ssa_env && ssa_target && generate::ssa_opt_mode(opt_mode) > 0;
    let (superopt, superopt_explicit, _) = cli::resolve_superopt_flags(args, opt_mode, no_o3_superopt_env);
    let wants_superopt = if run_ssa_opt { superopt } else { superopt_explicit };
    let in_memory = args.iter().any(|a| a == "--in-memory" || a == "--mem");
    let arm64_elf = !target.is_macho() && target.arch == concorde_load::Arch::Aarch64;
    let has_extern = args.iter().any(|a| a == "--extern" || a.starts_with("--extern="));
    let need_cg = !in_memory && !arm64_elf && (!run_ssa_opt || has_extern);
    let need_awake = lower_merge_gpu || wants_superopt || (!run_ssa_opt && !in_memory && !arm64_elf);
    (need_cg, need_awake)
}

#[cfg(test)]
fn boot_shader_flags(args: &[String], no_ssa_env: bool, lower_merge_gpu: bool) -> (bool, bool) {
    boot_shader_flags_with(args, no_ssa_env, lower_merge_gpu, false)
}

/// The front half's libraries plus only the optional GPU stages enabled for this build, compiled on boot threads.
fn boot_specs() -> Vec<concorde_gpu::LibrarySpec<'static>> {
    if !concorde_cpu::Capabilities::global().has_gpu() {
        return vec![];
    }
    let no_ssa = std::env::var_os("CONCORDE_NO_SSA_OPT").is_some();
    let lower_merge_gpu = std::env::var_os("CONCORDE_LOWER_MERGE").as_deref() == Some(std::ffi::OsStr::new("gpu"));
    let no_o3_superopt = cli::no_o3_superopt_env();
    let (need_cg, need_awake) = match cached_args().as_ref() {
        Ok(a) => boot_shader_flags_with(a, no_ssa, lower_merge_gpu, no_o3_superopt),
        Err(_) => (true, true),
    };
    let check_only = cached_args().as_ref().is_ok_and(|a| is_check_only_invocation(a));
    let mut v = concorde_front::specs();
    if !need_awake || std::env::var_os("CONCORDE_DEFER_GPU_LOCK").is_some_and(|val| val == "1") {
        v.retain(|s| s.label != concorde_gpu::awake::SPEC.label);
    }
    if !v.is_empty() {
        if std::env::var_os("CONCORDE_LOAD_LEX").as_deref() != Some(std::ffi::OsStr::new("cpu")) {
            v.extend(concorde_lex::specs());
        }
        if std::env::var_os("CONCORDE_BODY_PARSE").as_deref() != Some(std::ffi::OsStr::new("cpu")) {
            v.extend(concorde_syntax::specs());
        }
        if !check_only && lower_merge_gpu {
            v.extend(concorde_lower::specs());
        }
        // The back end's kernels, when code generation runs on the GPU (`codegen::on_gpu`).
        if need_cg && crate::codegen::on_gpu() {
            v.extend(concorde_codegen::compile::specs());
        }
    }
    v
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

/// The message of a caught panic (enriching both direct panics and opaque `JoinHandle::join().unwrap()` `Any { .. }`
/// wrappers with the last recorded `file:line:col` panic location when available).
pub(crate) fn panic_message(p: &Box<dyn std::any::Any + Send>) -> String {
    let raw = p
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_default();
    if let Some(root) = LAST_PANIC.lock().unwrap_or_else(|e| e.into_inner()).clone() {
        if raw.is_empty() || root.starts_with(&raw) {
            return root;
        }
        if raw.contains("Err` value: Any") || raw.contains("Err value: Any") {
            return format!("{raw} (inner panic: {root})");
        }
    }
    raw
}

pub(crate) fn exit_rustc(code: i32) -> ! {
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
        cli::exec_cargo(&args[2..]);
    }
    if chip_test::is_requested(args) {
        chip_test::run(args);
    }
    if cli::is_help_request(args) {
        let sub = args.get(1).map(String::as_str).filter(|s| {
            matches!(
                *s,
                "build"
                    | "check"
                    | "scoreboard"
                    | "rustc"
                    | "precompile-std"
                    | "precompile"
                    | "run"
                    | "watch"
                    | "store"
                    | "pgo-sample"
                    | "superopt-mine"
            )
        });
        println!("{}", cli::usage_for(sub));
        std::process::exit(0);
    }
    if args.get(1).is_some_and(|a| a == "store") {
        if let Err(e) = store::run_store_cli(&args[2..]) {
            eprintln!("concorde: error: {e}");
            std::process::exit(1);
        }
        std::process::exit(0);
    }
    if args.get(1).is_some_and(|a| a == "pgo-sample") {
        if let Err(e) = pgo::run_pgo_sample_cli(&args[2..]) {
            eprintln!("concorde: error: {e}");
            std::process::exit(1);
        }
        std::process::exit(0);
    }
    if args.get(1).is_some_and(|a| a == "superopt-mine") {
        if let Err(e) = superopt_ssa::run_superopt_mine_cli(&args[2..]) {
            eprintln!("concorde: error: {e}");
            std::process::exit(1);
        }
        std::process::exit(0);
    }
    if args.len() <= 1 {
        cli::usage();
    }
    if cli::is_rustdoc_test(args) {
        cli::handle_rustdoc_test(args);
    }
    // Fast path for non-program rustc invocations (manifests, `--print`, `-vV`): skips GPU boot & trace sampler.
    let rustc_args = rustc::wanted(args).then(|| rustc::args_of(args));
    if let Some(rargs) = rustc_args
        && !rustc::builds_program(rargs)
    {
        let (cfg, out) = dispatch_rustc(rargs);
        let t0 = std::time::Instant::now();
        cli::apply_units(args);
        concorde_gpu::boot::main_entered();
        concorde_cpu::crash::install();
        let report = out.report;
        return run(cfg, None, Some(out), report, t0);
    }
    cli::apply_units(args);
    let env_inc = std::env::var("CONCORDE_INCREMENTAL").ok();
    let defer_for_bs = rustc_args
        .is_some_and(|rargs| cli::is_cargo_build_script(rargs) && !store::Store::is_disabled());
    if !defer_gpu_boot_for_incremental(args, env_inc.as_deref()) && !defer_for_bs {
        concorde_gpu::boot::main_entered();
    }
    let t0 = std::time::Instant::now();
    concorde_cpu::crash::install();
    concorde_cpu::trace::mark("main");
    concorde_cpu::trace::start_sampler();
    if let Some(rargs) = rustc_args {
        let (cfg, out) = dispatch_rustc(rargs);
        let report = out.report;
        return run(cfg, None, Some(out), report, t0);
    }
    let mode = args.get(1).map(String::as_str).unwrap_or_else(|| cli::usage());
    let sub_args = &args[2..];
    if matches!(mode, "run" | "watch") {
        let rw = match mem_run::parse_run_watch_args(mode == "watch", sub_args) {
            Ok(o) => o,
            Err(e) => {
                eprintln!("concorde: error: {e}");
                std::process::exit(1);
            }
        };
        if let Err(e) = rustc::validate_args(&rw.compiler_args) {
            eprintln!("concorde: error: {e}");
            std::process::exit(1);
        }
        let target = match parse_target(&rw.compiler_args) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("concorde: error: {e}");
                std::process::exit(1);
            }
        };
        let mut cfg = cfg_of(&rw.compiler_args, 2021, target);
        cfg.file = rustc::input(&rw.compiler_args).filter(|a| a != "-").unwrap_or_else(|| cli::usage());
        mem_run::dispatch(cfg, rw, t0);
    }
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
            cfg.file = file_arg.unwrap_or_else(|| cli::usage());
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
            cfg.file = file_arg.unwrap_or_else(|| cli::usage());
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
        "precompile-std" => {
            let out_override = long_values(sub_args, "--out").pop().or(out_arg);
            match inc::run_precompile_std(&cfg, out_override.as_deref()) {
                Ok((path, n)) => {
                    println!(
                        "precompiled std pack ({}, {n} source files) -> {}",
                        cfg.target.triple,
                        path.display()
                    );
                    exit_rustc(0);
                }
                Err(e) => fail(&e),
            }
        }
        "precompile" => {
            cfg.file = file_arg.unwrap_or_else(|| cli::usage());
            let out_override = long_values(sub_args, "--out").pop().or(out_arg);
            match inc::run_precompile_lib_ext(&cfg, out_override.as_deref(), true) {
                Ok((path, n)) => {
                    println!(
                        "precompiled library pack ({}, {n} tracked files) -> {}",
                        cfg.target.triple,
                        path.display()
                    );
                    exit_rustc(0);
                }
                Err(e) => fail(&e),
            }
        }
        _ => cli::usage(),
    }
    run(cfg, scratch, None, report, t0)
}

/// Installs the compiler panic hook once: records the root worker panic location/message in `LAST_PANIC` and keeps
/// caught per-function lowering/checking retries (e.g. `Fx::with_far_retry`) off stderr unless `CONCORDE_PANICS=1`.
pub(crate) fn install_panic_hook() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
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
    });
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
    install_panic_hook();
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
    use super::{boot_shader_flags, boot_shader_flags_with, defer_gpu_boot_for_incremental};

    fn args(xs: &[&str]) -> Vec<String> {
        xs.iter().map(|s| (*s).to_string()).collect()
    }

    #[test]
    fn boot_shader_flags_skip_unused_gpu_codegen_and_awake_shaders() {
        // Check-only skips both codegen and awake shaders.
        assert_eq!(boot_shader_flags(&args(&["concorde", "check", "a.rs"]), false, false), (false, false));
        // Default `-O0` on host ARM64 macOS uses GPU stencil codegen + awake.
        assert_eq!(boot_shader_flags(&args(&["concorde", "build", "a.rs"]), false, false), (true, true));
        // Standalone `-O2` on host uses native SSA backend (no GPU stencil codegen, no awake).
        assert_eq!(boot_shader_flags(&args(&["concorde", "build", "-O2", "a.rs"]), false, false), (false, false));
        // `-O2` with `--extern` keeps GPU codegen specs ready for an in-process shared-world proc-macro host,
        // while still skipping unused `awake::SPEC`.
        assert_eq!(
            boot_shader_flags(&args(&["concorde", "build", "-O2", "--extern", "m=libm.rlib", "a.rs"]), false, false),
            (true, false)
        );
        // Wave 106 `-O3` auto-enables fast GPU+E-Graph superopt (`need_awake = true`, still no GPU stencil codegen).
        assert_eq!(boot_shader_flags(&args(&["concorde", "build", "-O3", "a.rs"]), false, false), (false, true));
        assert_eq!(
            boot_shader_flags(&args(&["concorde", "build", "-O3", "--extern", "m=libm.rlib", "a.rs"]), false, false),
            (true, true)
        );
        // `--no-superopt` or `CONCORDE_NO_O3_SUPEROPT=1` disables `-O3`'s GPU awake shader cleanly.
        assert_eq!(
            boot_shader_flags(&args(&["concorde", "build", "-O3", "--no-superopt", "a.rs"]), false, false),
            (false, false)
        );
        assert_eq!(
            boot_shader_flags_with(&args(&["concorde", "build", "-O3", "a.rs"]), false, false, true),
            (false, false)
        );
        // `-O4` / `--superopt` keeps `awake::SPEC` active for Metal GPU superoptimization unless `--no-superopt`.
        assert_eq!(boot_shader_flags(&args(&["concorde", "build", "-O4", "a.rs"]), false, false), (false, true));
        assert_eq!(
            boot_shader_flags(&args(&["concorde", "build", "-O4", "--no-superopt", "a.rs"]), false, false),
            (false, false)
        );
        // `CONCORDE_NO_SSA_OPT=1` restores GPU stencil codegen + awake at `-O3`.
        assert_eq!(boot_shader_flags(&args(&["concorde", "build", "-O3", "a.rs"]), true, false), (true, true));
        // ARM64 Linux ELF never runs GPU stencil codegen; `-O3` keeps awake for host Metal GPU superopt.
        assert_eq!(
            boot_shader_flags(&args(&["concorde", "build", "--target", "aarch64-unknown-linux-gnu", "a.rs"]), false, false),
            (false, false)
        );
        assert_eq!(
            boot_shader_flags(
                &args(&["concorde", "build", "-O3", "--target", "x86_64-apple-darwin", "a.rs"]),
                false,
                false
            ),
            (false, true)
        );
        assert_eq!(
            boot_shader_flags(
                &args(&["concorde", "build", "-O2", "--target", "x86_64-apple-darwin", "a.rs"]),
                false,
                false
            ),
            (false, false)
        );
    }

    #[test]
    fn defer_gpu_boot_gate_on_incremental_fast_path_only() {
        // Cold builds eagerly open the Metal boot gate immediately at `main()`.
        assert!(!defer_gpu_boot_for_incremental(&args(&["concorde", "build", "a.rs"]), None));
        assert!(!defer_gpu_boot_for_incremental(&args(&["concorde", "build", "-O3", "a.rs"]), None));
        assert!(!defer_gpu_boot_for_incremental(&args(&["concorde", "run", "--incremental", "a.rs"]), None));
        assert!(!defer_gpu_boot_for_incremental(&args(&["concorde", "build", "--incremental", "--in-memory", "a.rs"]), None));
        assert!(!defer_gpu_boot_for_incremental(&args(&["concorde", "build", "--incremental", "--no-incremental", "a.rs"]), None));
        assert!(!defer_gpu_boot_for_incremental(&args(&["concorde", "build", "-C", "incremental=/tmp/inc", "a.rs"]), Some("0")));

        // Incremental invocations keep the GPU boot gate closed until `try_incremental_fast_path` misses!
        assert!(defer_gpu_boot_for_incremental(&args(&["concorde", "build", "--incremental", "a.rs"]), None));
        assert!(defer_gpu_boot_for_incremental(&args(&["concorde", "build", "--incremental=/tmp/inc", "a.rs"]), None));
        assert!(defer_gpu_boot_for_incremental(&args(&["concorde", "check", "--incremental", "a.rs"]), None));
        assert!(defer_gpu_boot_for_incremental(&args(&["concorde", "a.rs", "-C", "incremental=/tmp/inc"]), None));
        assert!(defer_gpu_boot_for_incremental(&args(&["concorde", "a.rs", "-Cincremental=/tmp/inc"]), None));
        assert!(defer_gpu_boot_for_incremental(&args(&["concorde", "build", "a.rs"]), Some("1")));
    }
}
