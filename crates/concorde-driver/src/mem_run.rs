//! Pure in-memory execution & live-resident incremental loop (`concorde run [--in-memory] <file.rs> [-- args...]`,
//! `concorde watch --in-memory <file.rs> [--runs N] [--stdin] [--poll-ms MS] [-- args...]`).
//!
//! Keeps compiler state and executable code resident in RAM (`0 bytes written to disk`), detects source edits via
//! `inc::diff_stamps_parallel` (`< 0.5 ms`), triggers incremental hot-patching (`InMemoryBackend::patch_in_memory`),
//! and prints deterministic telemetry (`[in-memory] 0 bytes written to disk | compile: ... | patch: ... | run: ...`).

use crate::inc::{FileStamp, diff_stamps_parallel, stamp_files_parallel};
use crate::pipeline::Cfg;
use std::io::BufRead;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// Parsed options for `concorde run` and `concorde watch`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunWatchOpts {
    /// True for `concorde watch`, false for `concorde run`.
    pub watch: bool,
    /// True when `--in-memory` or `--mem` was passed (always true for `concorde watch --in-memory`).
    pub in_memory: bool,
    /// Optional run count cap (`--runs N`; `None` means 1 for `run`, unlimited for `watch`).
    pub max_runs: Option<usize>,
    /// Read deterministic trigger commands (`run` / `reload` / `status` / `quit`) from stdin instead of polling.
    pub stdin_mode: bool,
    /// Poll interval in milliseconds for filesystem watch mode (default `50`).
    pub poll_ms: u64,
    /// Remaining compiler arguments (before `--`, with run/watch-only flags stripped).
    pub compiler_args: Vec<String>,
    /// Arguments passed to the executed program (after `--`).
    pub prog_args: Vec<String>,
}

/// Splits `concorde run|watch <sub_args...>` into compiler arguments, watch/in-memory controls, and `-- <prog_args>`.
pub fn parse_run_watch_args(watch: bool, sub_args: &[String]) -> Result<RunWatchOpts, String> {
    let mut in_memory = false;
    let mut max_runs = None;
    let mut stdin_mode = false;
    let mut poll_ms = 50u64;
    let mut compiler_args = Vec::with_capacity(sub_args.len());
    let mut prog_args = Vec::new();

    let mut i = 0;
    while i < sub_args.len() {
        let a = sub_args[i].as_str();
        if a == "--" {
            prog_args.extend_from_slice(&sub_args[i + 1..]);
            break;
        }
        match a {
            "--in-memory" | "--mem" => {
                in_memory = true;
                compiler_args.push(sub_args[i].clone());
                i += 1;
            }
            "--stdin" => {
                stdin_mode = true;
                i += 1;
            }
            "--runs" => {
                let Some(v) = sub_args.get(i + 1) else {
                    return Err("option `--runs` requires a numeric value".into());
                };
                let n: usize = v.parse().map_err(|_| format!("invalid `--runs` value: `{v}`"))?;
                max_runs = Some(n);
                i += 2;
            }
            "--poll-ms" => {
                let Some(v) = sub_args.get(i + 1) else {
                    return Err("option `--poll-ms` requires a numeric value".into());
                };
                let ms: u64 = v.parse().map_err(|_| format!("invalid `--poll-ms` value: `{v}`"))?;
                poll_ms = ms.max(1);
                i += 2;
            }
            _ => {
                if let Some(v) = a.strip_prefix("--runs=") {
                    let n: usize = v.parse().map_err(|_| format!("invalid `--runs` value: `{v}`"))?;
                    max_runs = Some(n);
                } else if let Some(v) = a.strip_prefix("--poll-ms=") {
                    let ms: u64 = v.parse().map_err(|_| format!("invalid `--poll-ms` value: `{v}`"))?;
                    poll_ms = ms.max(1);
                } else {
                    compiler_args.push(sub_args[i].clone());
                }
                i += 1;
            }
        }
    }

    Ok(RunWatchOpts { watch, in_memory, max_runs, stdin_mode, poll_ms, compiler_args, prog_args })
}

/// Crisp telemetry emitted per in-memory execution cycle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MemTelemetry {
    pub bytes_written_to_disk: u64,
    pub compile_ms: f64,
    pub patch_ms: f64,
    pub run_ms: f64,
    pub exit_code: i32,
}

impl MemTelemetry {
    pub fn format_line(&self) -> String {
        format!(
            "[in-memory] {} bytes written to disk | compile: {:.1} ms | patch: {:.1} ms | run: {:.1} ms",
            self.bytes_written_to_disk, self.compile_ms, self.patch_ms, self.run_ms
        )
    }
}

/// Deterministic stdin trigger commands for `concorde watch --in-memory --stdin`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WatchCommand {
    Run,
    Reload,
    Status,
    Quit,
}

impl WatchCommand {
    pub fn parse(line: &str) -> Option<Self> {
        match line.trim() {
            "" => None,
            "run" => Some(Self::Run),
            "reload" => Some(Self::Reload),
            "status" => Some(Self::Status),
            "quit" | "exit" => Some(Self::Quit),
            _ => None,
        }
    }
}

/// Pluggable in-memory compilation, hot-patch, and execution backend (wired to `concorde_codegen::jit::JitImage`
/// + `IncDiff` + `check_dirty_bodies` + `check_subset` in Wave 58 end-to-end fusion).
pub trait InMemoryBackend {
    /// Compiles `cfg` cleanly into resident memory with zero disk writes; returns compile time in ms.
    fn compile_initial(&mut self, cfg: &Cfg, tracked: &[PathBuf]) -> Result<f64, String>;

    /// Incrementally re-checks, re-lowers, and hot-patches `changed` files in resident memory; returns patch time in ms.
    fn patch_changed(&mut self, cfg: &Cfg, changed: &[PathBuf]) -> Result<f64, String>;

    /// Executes the resident compiled image directly in memory with `prog_args`; returns `(exit_code, run_ms)`.
    fn execute(&mut self, prog_args: &[String]) -> Result<(i32, f64), String>;

    /// Total bytes written to disk by this backend (strictly `0` for pure in-memory JIT execution).
    fn bytes_written_to_disk(&self) -> u64 {
        0
    }
}

/// Persistent resident session holding tracked source fingerprints and a live [`InMemoryBackend`] in RAM.
pub struct ResidentSession<B: InMemoryBackend> {
    cfg: Cfg,
    backend: B,
    stamps: Vec<FileStamp>,
    prog_args: Vec<String>,
    pub runs: usize,
    pub last_telemetry: Option<MemTelemetry>,
}

impl<B: InMemoryBackend> ResidentSession<B> {
    /// Discovers all tracked source/data files for `cfg.file`, compiles once into resident memory, and executes once.
    pub fn start(cfg: Cfg, prog_args: Vec<String>, mut backend: B) -> Result<(Self, MemTelemetry), String> {
        let tracked = discover_tracked_files(&cfg)?;
        let stamps = stamp_files_parallel(&tracked)?;
        let compile_ms = backend.compile_initial(&cfg, &tracked)?;
        let (exit_code, run_ms) = backend.execute(&prog_args)?;
        let tel = MemTelemetry {
            bytes_written_to_disk: backend.bytes_written_to_disk(),
            compile_ms,
            patch_ms: 0.0,
            run_ms,
            exit_code,
        };
        let sess = Self { cfg, backend, stamps, prog_args, runs: 1, last_telemetry: Some(tel) };
        Ok((sess, tel))
    }

    /// Re-runs the resident image directly without recompiling or re-patching.
    pub fn run_again(&mut self) -> Result<MemTelemetry, String> {
        let (exit_code, run_ms) = self.backend.execute(&self.prog_args)?;
        self.runs += 1;
        let tel = MemTelemetry {
            bytes_written_to_disk: self.backend.bytes_written_to_disk(),
            compile_ms: 0.0,
            patch_ms: 0.0,
            run_ms,
            exit_code,
        };
        self.last_telemetry = Some(tel);
        Ok(tel)
    }

    /// Checks all tracked files (`< 0.5 ms`); if any changed, refreshes stamps, hot-patches in RAM, and re-executes.
    /// Returns `Ok(Some(tel))` when changes were patched or `force_run` is true, `Ok(None)` when unchanged and `!force_run`.
    pub fn reload(&mut self, force_run: bool) -> Result<Option<MemTelemetry>, String> {
        let changed = diff_stamps_parallel(&self.stamps);
        if changed.is_empty() {
            return if force_run { self.run_again().map(Some) } else { Ok(None) };
        }
        let tracked = discover_tracked_files(&self.cfg)?;
        self.stamps = stamp_files_parallel(&tracked)?;
        let patch_ms = self.backend.patch_changed(&self.cfg, &changed)?;
        let (exit_code, run_ms) = self.backend.execute(&self.prog_args)?;
        self.runs += 1;
        let tel = MemTelemetry {
            bytes_written_to_disk: self.backend.bytes_written_to_disk(),
            compile_ms: 0.0,
            patch_ms,
            run_ms,
            exit_code,
        };
        self.last_telemetry = Some(tel);
        Ok(Some(tel))
    }

    /// Runs the deterministic stdin command loop (`run` / `reload` / `status` / `quit` or EOF), emitting telemetry lines
    /// to `out`. Stops early if `max_runs` is reached.
    pub fn run_stdin_loop<R: BufRead, W: std::io::Write>(
        &mut self,
        mut reader: R,
        mut out: W,
        max_runs: Option<usize>,
    ) -> Result<(), String> {
        let mut line = String::new();
        loop {
            if max_runs.is_some_and(|lim| self.runs >= lim) {
                break;
            }
            line.clear();
            let n = reader.read_line(&mut line).map_err(|e| format!("stdin: {e}"))?;
            if n == 0 {
                break;
            }
            match WatchCommand::parse(&line) {
                Some(WatchCommand::Run) => {
                    let tel = self.run_again()?;
                    let _ = writeln!(out, "{}", tel.format_line());
                }
                Some(WatchCommand::Reload) => {
                    if let Some(tel) = self.reload(true)? {
                        let _ = writeln!(out, "{}", tel.format_line());
                    }
                }
                Some(WatchCommand::Status) => {
                    let _ = writeln!(
                        out,
                        "[in-memory] status: runs={} tracked_files={} bytes_written_to_disk={}",
                        self.runs,
                        self.stamps.len(),
                        self.backend.bytes_written_to_disk()
                    );
                }
                Some(WatchCommand::Quit) => break,
                None => {}
            }
        }
        Ok(())
    }

    /// Runs the polling watch loop (`poll_ms` sleep between stat checks), patching & re-executing whenever a tracked
    /// source file changes, until `max_runs` is reached.
    pub fn run_poll_loop<W: std::io::Write>(
        &mut self,
        mut out: W,
        poll_ms: u64,
        max_runs: Option<usize>,
    ) -> Result<(), String> {
        let interval = Duration::from_millis(poll_ms.max(1));
        while !max_runs.is_some_and(|lim| self.runs >= lim) {
            std::thread::sleep(interval);
            if let Some(tel) = self.reload(false)? {
                let _ = writeln!(out, "{}", tel.format_line());
            }
        }
        Ok(())
    }
}

/// Discovers every source and `include_*!` data file of `cfg.file` via `modwalk`.
pub fn discover_tracked_files(cfg: &Cfg) -> Result<Vec<PathBuf>, String> {
    let abs = std::fs::canonicalize(&cfg.file).map_err(|e| format!("{}: {e}", cfg.file))?;
    let src = std::fs::read_to_string(&abs).map_err(|e| format!("{}: {e}", abs.display()))?;
    let (mut files, data) = crate::modwalk::crate_files_with_data(&abs, Some(&src), cfg.test.is_some());
    files.extend(data);
    files.sort();
    files.dedup();
    Ok(files)
}

/// Clones the pure configuration fields of `cfg` for one zero-disk-write in-memory compilation run.
fn clone_cfg_for_jit(
    cfg: &Cfg,
    jit_out: std::sync::Arc<std::sync::Mutex<Option<crate::pipeline::SendJit>>>,
    inc_capture_out: Option<std::sync::Arc<std::sync::Mutex<Option<crate::inc_patch::SendIncCapture>>>>,
) -> Cfg {
    Cfg {
        file: cfg.file.clone(),
        user_src: None,
        out: String::new(),
        target: cfg.target,
        output_kind: crate::pipeline::OutputKind::Bin,
        sysroot: cfg.sysroot.clone(),
        check_only: false,
        json_errors: cfg.json_errors,
        static_pie: false,
        timings: cfg.timings,
        dump_ir: cfg.dump_ir,
        panic_abort: cfg.panic_abort,
        debug_assertions: cfg.debug_assertions,
        overflow_checks: cfg.overflow_checks,
        ub_checks: cfg.ub_checks,
        optimize: cfg.optimize,
        opt_mode: cfg.opt_mode,
        no_borrowck: cfg.no_borrowck,
        superopt: cfg.superopt,
        superopt_explicit: cfg.superopt_explicit,
        no_superopt: cfg.no_superopt,
        superopt_budget_ms: cfg.superopt_budget_ms,
        superopt_budget: cfg.superopt_budget,
        superopt_cache: cfg.superopt_cache.clone(),
        no_superopt_cache: cfg.no_superopt_cache,
        superopt_oracle: cfg.superopt_oracle,
        superopt_progress: cfg.superopt_progress,
        superopt_stats: cfg.superopt_stats,
        merge_rodata: cfg.merge_rodata,
        compact_eh: cfg.compact_eh,
        debuginfo: cfg.debuginfo,
        strip_syms: cfg.strip_syms,
        strip_mode: cfg.strip_mode,
        std_pack: cfg.std_pack.clone(),
        precompiled_std: cfg.precompiled_std,
        incremental: None,
        incremental_explicit: false,
        inc_opt: cfg.inc_opt.clone(),
        pgo_profile: cfg.pgo_profile.clone(),
        in_memory: true,
        keep_going: cfg.keep_going,
        edition: cfg.edition,
        cfgs: cfg.cfgs.clone(),
        target_features_on: cfg.target_features_on.clone(),
        target_features_off: cfg.target_features_off.clone(),
        test: cfg.test,
        lib_dirs: cfg.lib_dirs.clone(),
        libs: cfg.libs.clone(),
        framework_dirs: cfg.framework_dirs.clone(),
        frameworks: cfg.frameworks.clone(),
        externs: cfg.externs.clone(),
        crate_name: cfg.crate_name.clone(),
        crate_type: cfg.crate_type.clone(),
        out_dir: None,
        env_set: cfg.env_set.clone(),
        remap: cfg.remap.clone(),
        remap_scope: cfg.remap_scope.clone(),
        metadata: cfg.metadata.clone(),
        threads: cfg.threads,
        build_script: false,
        force_unstable_if_unmarked: cfg.force_unstable_if_unmarked,
        pm_host: false,
        pm_decls: None,
        jit_out: Some(jit_out),
        patch_map_out: None,
        inc_capture_out,
        check_inc_out: None,
    }
}

/// Live Apple Silicon `MAP_JIT` in-memory backend (**0 bytes written to disk**): compiles directly into a
/// [`concorde_codegen::jit::JitImage`], holds [`crate::inc_patch::IncCapture`] resident in RAM for `watch --in-memory`
/// sub-5ms `BodyOnly` hot-patching (`IncDiff` -> `recheck_reparsed_body` -> `check_subset` -> `lower_dirty_fns` ->
/// `JitImage::patch_ir_fn`), and executes via CoW `fork()` (`run_isolated`).
#[derive(Default)]
struct LiveJitBackend {
    watch: bool,
    jit: Option<concorde_codegen::jit::JitImage>,
    capture: Option<crate::inc_patch::IncCapture>,
    fingerprints: Vec<concorde_front::FileFingerprint>,
}

impl LiveJitBackend {
    fn new(watch: bool) -> Self {
        Self { watch, ..Self::default() }
    }

    fn build_jit(&mut self, cfg: &Cfg) -> Result<f64, String> {
        let t0 = Instant::now();
        let jit_slot = std::sync::Arc::new(std::sync::Mutex::new(None));
        let cap_slot = self.watch.then(|| std::sync::Arc::new(std::sync::Mutex::new(None)));
        let run_cfg = clone_cfg_for_jit(cfg, jit_slot.clone(), cap_slot.clone());
        let h = std::thread::Builder::new()
            .stack_size(64 << 20)
            .spawn(move || crate::pipeline::build(&run_cfg, t0))
            .map_err(|e| format!("in-memory compile thread: {e}"))?;
        match h.join() {
            Ok(Ok(_)) => {}
            Ok(Err(e)) => return Err(e),
            Err(p) => return Err(format!("internal error: {}", crate::panic_message(&p))),
        }
        let mut cap = cap_slot.and_then(|s| s.lock().unwrap_or_else(|e| e.into_inner()).take()).map(|s| s.0);
        let jit = cap
            .as_mut()
            .and_then(|c| c.jit.take())
            .or_else(|| jit_slot.lock().unwrap_or_else(|e| e.into_inner()).take().map(|s| s.0))
            .ok_or_else(|| "in-memory compile completed without producing a JitImage".to_string())?;
        self.jit = Some(jit);
        self.capture = cap;
        Ok(t0.elapsed().as_secs_f64() * 1e3)
    }

    fn refresh_fingerprints(&mut self, cfg: &Cfg, tracked: &[PathBuf]) {
        let cname = crate::inc::crate_name_for_cfg(cfg);
        let inputs: Vec<(PathBuf, String, String, Vec<u8>)> = tracked
            .iter()
            .filter_map(|p| {
                let bytes = std::fs::read(p).ok()?;
                Some((p.clone(), cname.clone(), String::new(), bytes))
            })
            .collect();
        if let Ok(fps) = concorde_front::inc_diff::fingerprint_files(&inputs) {
            self.fingerprints = fps;
        }
    }
}

impl InMemoryBackend for LiveJitBackend {
    fn compile_initial(&mut self, cfg: &Cfg, tracked: &[PathBuf]) -> Result<f64, String> {
        let compile_ms = self.build_jit(cfg)?;
        self.refresh_fingerprints(cfg, tracked);
        Ok(compile_ms)
    }

    fn patch_changed(&mut self, cfg: &Cfg, changed: &[PathBuf]) -> Result<f64, String> {
        let t0 = Instant::now();
        let cname = crate::inc::crate_name_for_cfg(cfg);
        let modified: Vec<concorde_front::ModifiedFile> = changed
            .iter()
            .filter_map(|p| {
                let content = std::fs::read(p).ok()?;
                let (cn, mp) = self
                    .fingerprints
                    .iter()
                    .find(|f| f.path == *p)
                    .map(|f| (f.crate_name.clone(), f.mod_path.clone()))
                    .unwrap_or_else(|| (cname.clone(), String::new()));
                Some(concorde_front::ModifiedFile {
                    path: p.clone(),
                    crate_name: cn,
                    mod_path: mp,
                    content: Some(content),
                })
            })
            .collect();
        let edit = concorde_front::inc_diff::classify_edit(&self.fingerprints, &modified);
        match edit {
            concorde_front::IncEdit::NoOp if self.jit.is_some() => {
                return Ok(t0.elapsed().as_secs_f64() * 1e3);
            }
            concorde_front::IncEdit::BodyOnly(changed_fns) => {
                if let (Some(cap), Some(jit)) = (self.capture.as_mut(), self.jit.as_mut()) {
                    match crate::inc_patch::patch_body_only_resident(cap, cfg, &changed_fns, &modified) {
                        crate::inc_patch::PatchOutcome::Patched(fns) => {
                            let mut patch_err = None;
                            for lf in &fns {
                                if let Err(e) = jit.patch_ir_fn_with_rodata(
                                    lf.sym_hash,
                                    &lf.ops,
                                    &lf.block_first,
                                    &lf.raw_a64,
                                    &lf.extra_rodata,
                                    lf.base_rodata_len,
                                ) {
                                    patch_err = Some(e);
                                    break;
                                }
                            }
                            if let Some(why) = patch_err {
                                if cfg.timings {
                                    eprintln!("[in-memory] body-only patch fallback: {why}");
                                }
                            } else {
                                if let Ok(tracked) = discover_tracked_files(cfg) {
                                    self.refresh_fingerprints(cfg, &tracked);
                                }
                                return Ok(t0.elapsed().as_secs_f64() * 1e3);
                            }
                        }
                        crate::inc_patch::PatchOutcome::CompileError(e) => return Err(e),
                        crate::inc_patch::PatchOutcome::NeedFallback(why) => {
                            if cfg.timings {
                                eprintln!("[in-memory] body-only patch fallback: {why}");
                            }
                        }
                    }
                }
            }
            _ => {}
        }
        // Sound zero-disk-write fallback rebuild (uses `--std-pack` / `--precompiled-std` snapshot if enabled).
        let ms = self.build_jit(cfg)?;
        if let Ok(tracked) = discover_tracked_files(cfg) {
            self.refresh_fingerprints(cfg, &tracked);
        }
        Ok(ms)
    }

    fn execute(&mut self, prog_args: &[String]) -> Result<(i32, f64), String> {
        let jit = self.jit.as_mut().ok_or_else(|| "no resident JitImage loaded".to_string())?;
        let t0 = Instant::now();
        // `JitImage::run_isolated` installs full `argv[0..argc]` into macOS `_NSGetArgc`/`_NSGetArgv`, so prepend
        // `argv[0]` before `prog_args` (`std::env::args().skip(1)` then receives `prog_args` verbatim).
        let mut arg_refs: Vec<&str> = Vec::with_capacity(prog_args.len() + 1);
        arg_refs.push("concorde_jit");
        arg_refs.extend(prog_args.iter().map(String::as_str));
        let code = jit.run_isolated(&arg_refs)?;
        Ok((code, t0.elapsed().as_secs_f64() * 1e3))
    }
}

/// Dispatches `concorde run` and `concorde watch` from `main()`.
pub fn dispatch(mut cfg: Cfg, opts: RunWatchOpts, t0: Instant) -> ! {
    crate::install_panic_hook();
    cfg.in_memory = opts.in_memory || opts.watch;
    if opts.in_memory || opts.watch {
        match ResidentSession::start(cfg, opts.prog_args, LiveJitBackend::new(opts.watch)) {
            Ok((mut sess, tel)) => {
                eprintln!("{}", tel.format_line());
                let res = if opts.watch {
                    if opts.stdin_mode {
                        sess.run_stdin_loop(std::io::stdin().lock(), std::io::stderr(), opts.max_runs)
                    } else {
                        sess.run_poll_loop(std::io::stderr(), opts.poll_ms, opts.max_runs)
                    }
                } else {
                    let target_runs = opts.max_runs.unwrap_or(1);
                    let mut r = Ok(());
                    while sess.runs < target_runs {
                        match sess.run_again() {
                            Ok(t) => eprintln!("{}", t.format_line()),
                            Err(e) => {
                                r = Err(e);
                                break;
                            }
                        }
                    }
                    r
                };
                match res {
                    Ok(()) => std::process::exit(sess.last_telemetry.map_or(0, |t| t.exit_code)),
                    Err(e) => {
                        eprintln!("concorde: error: {e}");
                        std::process::exit(1);
                    }
                }
            }
            Err(e) => {
                eprintln!("concorde: error: {e}");
                std::process::exit(1);
            }
        }
    }

    // Standard `concorde run <file.rs> [-- args...]`: compile into a temporary executable, execute, clean up.
    let dir = std::env::temp_dir().join(format!("concorde-run-{}", std::process::id()));
    if let Err(e) = std::fs::create_dir_all(&dir) {
        eprintln!("concorde: error: {}: {e}", dir.display());
        std::process::exit(1);
    }
    let stem = Path::new(&cfg.file).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "app".into());
    let bin = dir.join(stem);
    cfg.out = bin.to_string_lossy().into_owned();
    let res = std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(move || crate::pipeline::build(&cfg, t0))
        .unwrap()
        .join();
    let code = match res {
        Ok(Ok(_)) => match std::process::Command::new(&bin).args(&opts.prog_args).status() {
            Ok(st) => st.code().unwrap_or(1),
            Err(e) => {
                eprintln!("concorde: error: failed to run `{}`: {e}", bin.display());
                1
            }
        },
        Ok(Err(e)) => {
            eprintln!("concorde: error: {e}");
            1
        }
        Err(p) => {
            eprintln!("concorde: error: internal error: {}", crate::panic_message(&p));
            101
        }
    };
    let _ = std::fs::remove_dir_all(&dir);
    std::process::exit(code);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(s: &[&str]) -> Vec<String> {
        s.iter().map(|x| x.to_string()).collect()
    }

    #[derive(Default)]
    struct MockJit {
        compiles: usize,
        patches: Vec<Vec<PathBuf>>,
        execs: usize,
        version: i32,
    }

    impl InMemoryBackend for MockJit {
        fn compile_initial(&mut self, _cfg: &Cfg, _tracked: &[PathBuf]) -> Result<f64, String> {
            self.compiles += 1;
            self.version = 1;
            Ok(12.5)
        }

        fn patch_changed(&mut self, _cfg: &Cfg, changed: &[PathBuf]) -> Result<f64, String> {
            self.patches.push(changed.to_vec());
            self.version += 1;
            Ok(1.8)
        }

        fn execute(&mut self, _prog_args: &[String]) -> Result<(i32, f64), String> {
            self.execs += 1;
            Ok((self.version, 0.4))
        }
    }

    #[test]
    fn parses_run_and_watch_flags_and_program_args() {
        let o = parse_run_watch_args(
            false,
            &args(&["--in-memory", "main.rs", "-O2", "--runs", "3", "--", "--in-memory", "arg1"]),
        )
        .unwrap();
        assert!(!o.watch);
        assert!(o.in_memory);
        assert_eq!(o.max_runs, Some(3));
        assert!(!o.stdin_mode);
        assert_eq!(o.compiler_args, args(&["--in-memory", "main.rs", "-O2"]));
        assert_eq!(o.prog_args, args(&["--in-memory", "arg1"]));

        let w = parse_run_watch_args(true, &args(&["--mem", "--stdin", "--poll-ms=10", "app.rs"])).unwrap();
        assert!(w.watch);
        assert!(w.in_memory);
        assert!(w.stdin_mode);
        assert_eq!(w.poll_ms, 10);
        assert_eq!(w.compiler_args, args(&["--mem", "app.rs"]));

        assert!(parse_run_watch_args(true, &args(&["--runs", "abc", "app.rs"])).is_err());
    }

    #[test]
    fn resident_session_stdin_loop_patches_on_edit_with_zero_disk_writes() {
        let dir = std::env::temp_dir().join(format!("concorde-memrun-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let main_rs = dir.join("main.rs");
        std::fs::write(&main_rs, "fn main() {}\n").unwrap();

        let cfg = Cfg { file: main_rs.to_string_lossy().into_owned(), in_memory: true, ..Default::default() };
        let (mut sess, tel0) = ResidentSession::start(cfg, vec!["hello".into()], MockJit::default()).unwrap();
        assert_eq!(tel0.bytes_written_to_disk, 0);
        assert_eq!(tel0.exit_code, 1);
        assert_eq!(
            tel0.format_line(),
            "[in-memory] 0 bytes written to disk | compile: 12.5 ms | patch: 0.0 ms | run: 0.4 ms"
        );

        // Edit the source file on disk, then trigger `reload`, `run`, `status`, `quit` via scripted stdin.
        std::fs::write(&main_rs, "fn main() { let _ = 42; }\n").unwrap();
        let script = b"reload\nrun\nstatus\nquit\n";
        let mut out = Vec::new();
        sess.run_stdin_loop(&script[..], &mut out, None).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("0 bytes written to disk | compile: 0.0 ms | patch: 1.8 ms | run: 0.4 ms"), "{text}");
        assert!(text.contains("status: runs=3 tracked_files=1 bytes_written_to_disk=0"), "{text}");
        assert_eq!(sess.backend.compiles, 1);
        assert_eq!(sess.backend.patches.len(), 1);
        assert_eq!(sess.backend.execs, 3);
        assert_eq!(sess.last_telemetry.unwrap().exit_code, 2);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
