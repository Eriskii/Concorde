//! Command-line parsing, codegen options, help text, and `concorde cargo` / `rustdoc --test` dispatch helpers.

use crate::pipeline;
use crate::sysroot;

/// Explicit worker thread count requested via `--threads <N>` or `CONCORDE_THREADS=<N>`.
pub(crate) fn explicit_threads(args: &[String]) -> Option<usize> {
    long_values(args, "--threads")
        .last()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .or_else(|| {
            std::env::var("CONCORDE_THREADS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|&n| n > 0)
        })
}

/// Applies `--units SPEC` and explicit `--threads N` (if present on the command line) to the process-wide capability
/// registry before hardware discovery or thread-pool creation runs.
pub(crate) fn apply_units(args: &[String]) {
    let has_units = if let Some(spec) = long_values(args, "--units").last() {
        concorde_cpu::Capabilities::set_global(concorde_cpu::Capabilities::from_spec(spec));
        true
    } else {
        std::env::var_os("CONCORDE_UNITS").is_some()
    };
    if !has_units && let Some(n) = explicit_threads(args) {
        let mut caps = concorde_cpu::Capabilities::global();
        caps.cpu_threads = n;
        caps.pinned = true;
        concorde_cpu::Capabilities::set_global(caps);
    }
}

/// Parses an explicit Cargo concurrency count (`-j N`, `-jN`, `--jobs N`, `--jobs=N`) before `--`.
fn parse_cargo_jobs(cargo_args: &[String]) -> Option<usize> {
    let mut jobs = None;
    let mut i = 0;
    while i < cargo_args.len() {
        let a = cargo_args[i].as_str();
        if a == "--" {
            break;
        }
        if a == "-j" || a == "--jobs" {
            if let Some(v) = cargo_args.get(i + 1).and_then(|s| s.parse::<usize>().ok()).filter(|&n| n > 0) {
                jobs = Some(v);
            }
            i += 2;
            continue;
        }
        if let Some(rest) = a.strip_prefix("--jobs=").or_else(|| a.strip_prefix("-j"))
            && !rest.is_empty()
            && let Ok(v) = rest.parse::<usize>()
            && v > 0
        {
            jobs = Some(v);
        }
        i += 1;
    }
    jobs
}

/// Parses an explicit numeric job count (`-jN`, `-j N`, `--jobs=N`, `--jobs N`) from `CARGO_MAKEFLAGS`, ignoring bare
/// `-j` followed by `--jobserver-*`.
fn parse_makeflags_jobs(makeflags: &str) -> Option<usize> {
    let mut jobs = None;
    let mut it = makeflags.split_whitespace().peekable();
    while let Some(tok) = it.next() {
        if tok == "-j" || tok == "--jobs" {
            if let Some(next) = it.peek()
                && let Ok(v) = next.parse::<usize>()
                && v > 0
            {
                jobs = Some(v);
                it.next();
            }
        } else if let Some(rest) = tok.strip_prefix("--jobs=").or_else(|| tok.strip_prefix("-j"))
            && !rest.is_empty()
            && let Ok(v) = rest.parse::<usize>()
            && v > 0
        {
            jobs = Some(v);
        }
    }
    jobs
}

fn explicit_cargo_jobs() -> Option<usize> {
    for key in ["CONCORDE_CARGO_JOBS", "CARGO_BUILD_JOBS"] {
        if let Some(n) = std::env::var(key).ok().and_then(|v| v.parse::<usize>().ok()).filter(|&n| n > 0) {
            return Some(n);
        }
    }
    std::env::var("CARGO_MAKEFLAGS").ok().and_then(|v| parse_makeflags_jobs(&v))
}

#[cfg(unix)]
fn acquire_cargo_worker_slot_at(path: &std::path::Path) -> Option<(std::fs::File, usize)> {
    use std::os::unix::io::AsRawFd;
    const MAX_SLOTS: i64 = 32;
    let file = std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(false).open(path).ok()?;
    let fd = file.as_raw_fd();
    let mut my_slot = None;
    for slot in 0..MAX_SLOTS {
        let fl = libc::flock {
            l_start: slot,
            l_len: 1,
            l_pid: 0,
            l_type: libc::F_WRLCK as libc::c_short,
            l_whence: libc::SEEK_SET as libc::c_short,
        };
        // SAFETY: `fd` is an open descriptor owned by `file` and `fl` is initialized for `F_SETLK`.
        if unsafe { libc::fcntl(fd, libc::F_SETLK, &fl) } == 0 {
            my_slot = Some(slot);
            break;
        }
    }
    let mut active = 1usize;
    for slot in 0..MAX_SLOTS {
        if Some(slot) == my_slot {
            continue;
        }
        let mut fl = libc::flock {
            l_start: slot,
            l_len: 1,
            l_pid: 0,
            l_type: libc::F_WRLCK as libc::c_short,
            l_whence: libc::SEEK_SET as libc::c_short,
        };
        // SAFETY: `fd` is open and `F_GETLK` is read-only.
        if unsafe { libc::fcntl(fd, libc::F_GETLK, &mut fl) } == 0 && fl.l_type != libc::F_UNLCK as libc::c_short {
            active += 1;
        }
    }
    Some((file, active))
}

/// Acquires one crash-safe per-UID kernel byte-range lock slot (held until process exit, including `libc::_exit` and
/// `SIGKILL`) and returns the number of concurrent Cargo `concorde` compilation processes currently active (`>= 1`).
fn active_cargo_workers() -> usize {
    #[cfg(unix)]
    {
        static SLOT: std::sync::OnceLock<Option<(std::fs::File, usize)>> = std::sync::OnceLock::new();
        SLOT.get_or_init(|| {
            // SAFETY: `getuid` has no preconditions.
            let uid = unsafe { libc::getuid() };
            let path = std::env::temp_dir().join(format!("concorde-cargo-workers-{uid}.lock"));
            acquire_cargo_worker_slot_at(&path)
        })
        .as_ref()
        .map_or(1, |&(_, active)| active)
    }
    #[cfg(not(unix))]
    {
        1
    }
}

/// Per-worker thread cap for unpinned Cargo-spawned `concorde` compilations (`RUSTC` / `RUSTC_WRAPPER`).
///
/// - Standalone builds (not under Cargo) and explicit `--threads`/`CONCORDE_THREADS`/`--units` never call this.
/// - Explicit `-j 1` / `CARGO_BUILD_JOBS=1` (for non-build-scripts) returns `None` (full CPU speed).
/// - Solo `cargo build` binaries (`active_workers == 1`, no `-j N > 1`, not check-only) return `None` (full CPU speed).
/// - Multi-job Cargo invocations (`-j N >= 2`, `active_workers >= 2`, or check-only under Cargo's jobserver) divide
///   `cpu_threads` cleanly across concurrent workers so workspace builds (`6 x concorde check`) saturate cores without
///   spawning `6 x 14 = 84` threads (load average spikes).
pub(crate) fn cargo_worker_threads(
    cpu_threads: usize,
    explicit_jobs: Option<usize>,
    active_workers: usize,
    build_script: bool,
    check_only: bool,
    has_jobserver: bool,
) -> Option<usize> {
    let cpu = cpu_threads.max(1);
    if !build_script && explicit_jobs == Some(1) {
        return None;
    }
    let jobs = explicit_jobs.unwrap_or(1).max(active_workers.max(1));
    if build_script {
        let bs = build_script_threads(cpu);
        return Some(if jobs >= 2 { (cpu / jobs).clamp(2, bs).min(cpu) } else { bs });
    }
    let max_default = default_threads_for(cpu, false);
    if jobs >= 2 {
        let mut cap = (cpu / jobs).clamp(2, max_default).min(cpu);
        if check_only && has_jobserver && explicit_jobs.is_none() {
            cap = cap.min((cpu / 2).clamp(2, 6).min(cpu));
        }
        return Some(cap);
    }
    if check_only && has_jobserver && explicit_jobs.is_none() {
        return Some((cpu / 2).clamp(2, 6).min(cpu));
    }
    None
}

/// Applies concurrency-aware thread capping for unpinned Cargo-spawned compilations before any thread pool spawns.
pub(crate) fn apply_cargo_concurrency(rargs: &[String], build_script: bool) {
    let caps = concorde_cpu::Capabilities::global();
    if caps.pinned || explicit_threads(rargs).is_some() {
        return;
    }
    let under_cargo = std::env::var_os("CARGO_MAKEFLAGS").is_some()
        || std::env::var_os("CARGO_PKG_NAME").is_some()
        || std::env::var_os("CARGO_PRIMARY_PACKAGE").is_some()
        || std::env::var_os("CONCORDE_CARGO_JOBS").is_some();
    if !under_cargo {
        return;
    }
    let has_jobserver = std::env::var("CARGO_MAKEFLAGS")
        .ok()
        .is_some_and(|v| v.contains("--jobserver"));
    let explicit_jobs = explicit_cargo_jobs();
    let active = active_cargo_workers();
    let check_only = crate::rustc::is_check_only(rargs);
    if let Some(cap) = cargo_worker_threads(caps.cpu_threads, explicit_jobs, active, build_script, check_only, has_jobserver) {
        let mut capped = caps;
        capped.cpu_threads = cap;
        capped.pinned = true;
        concorde_cpu::Capabilities::set_global(capped);
    }
}

/// Honors `--fast`, `-Oz`, `-C opt-level=fast|z`, `-C strip=symbols|true`, and unpinned Cargo `build_script_build`
/// defaults by setting `CONCORDE_STRIP_SYMS=1` (when unset) before worker threads start so local `LC_SYMTAB` symbols
/// are stripped automatically unless `-C strip=none|false|debuginfo` opts out.
pub(crate) fn apply_strip_symbols(args: &[String], build_script: bool) {
    // Incremental (`PatchMap`) and resident `watch --in-memory` (`JitImage`) hot-patching match functions by mangled
    // symbol name (`m.names` -> `sym_hash`), so never auto-strip local symbols when either mode is active.
    let needs_syms = args.get(1).is_some_and(|a| a == "watch")
        || args.iter().any(|a| a == "--incremental" || a.starts_with("--incremental="))
        || std::env::var_os("CONCORDE_INCREMENTAL").is_some_and(|v| v == "1");
    if !needs_syms
        && codegen_opts(args).effective_strip_symbols(build_script)
        && std::env::var_os("CONCORDE_STRIP_SYMS").is_none()
    {
        // SAFETY: called strictly single-threaded in `wants_gpu()` (`__mod_init_func`) or in `main()` before
        // `concorde_gpu::boot::main_entered()` releases boot threads or spawns any worker threads.
        unsafe { std::env::set_var("CONCORDE_STRIP_SYMS", "1") };
    }
}

/// Whether `args` is an unpinned Cargo build-script compilation (`--crate-name build_script_build` or
/// `build-script-build` under Cargo, without explicit `CONCORDE_THREADS`, `CONCORDE_UNITS`, or `--units`).
pub(crate) fn is_cargo_build_script(args: &[String]) -> bool {
    let is_bs = long_values(args, "--crate-name")
        .last()
        .is_some_and(|n| matches!(n.as_str(), "build_script_build" | "build-script-build"));
    if !is_bs {
        return false;
    }
    let under_cargo = std::env::var_os("CARGO_MAKEFLAGS").is_some() || std::env::var_os("CARGO_PKG_NAME").is_some();
    let pinned = explicit_threads(args).is_some()
        || std::env::var_os("CONCORDE_UNITS").is_some()
        || !long_values(args, "--units").is_empty();
    under_cargo && !pinned
}

/// Worker thread cap for unpinned Cargo `build_script_build` processes: scales smoothly from 4 (8-core M1) to 8
/// (16+ core M5 Pro) so 2-4 concurrent build scripts (`serde_json`, `rkyv`, `tokio`) saturate the chip while larger
/// dependency waves (Bevy) stay well below thread-thrash limits. `CONCORDE_BUILD_SCRIPT_THREADS` overrides.
pub(crate) fn build_script_threads(cpu_threads: usize) -> usize {
    if let Some(n) = std::env::var("CONCORDE_BUILD_SCRIPT_THREADS").ok().and_then(|v| v.parse::<usize>().ok()) {
        return n.clamp(1, cpu_threads.max(1));
    }
    (cpu_threads / 2).clamp(4, 8).min(cpu_threads.max(1))
}

/// Whether `args` asks for Concorde CLI help (`-h`, `--help`, `help`, or `<subcommand> -h|--help`, excluding
/// `concorde cargo` and `concorde --chip-test`, which handle their own help flags).
pub(crate) fn is_help_request(args: &[String]) -> bool {
    match args.get(1).map(String::as_str) {
        Some("-h" | "--help" | "help") => true,
        Some("build" | "check" | "scoreboard" | "rustc" | "precompile-std" | "precompile" | "run" | "watch") => {
            args[2..].iter().take_while(|a| a.as_str() != "--").any(|a| a == "-h" || a == "--help")
        }
        _ => false,
    }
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
pub(crate) fn flag_values(args: &[String], flag: &str) -> Vec<String> {
    opt_values(args, flag, false)
}

/// The values of a long option given as `--name value` or `--name=value`, in order.
pub(crate) fn long_values(args: &[String], name: &str) -> Vec<String> {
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
pub(crate) struct CodegenOpts(Vec<(String, Option<String>)>);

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

pub(crate) fn codegen_opts(args: &[String]) -> CodegenOpts {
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
    pub(crate) fn last(&self, name: &str) -> Option<Option<&str>> {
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
    pub(crate) fn effective_strip_symbols(&self, build_script: bool) -> bool {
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

    fn strip_mode(&self) -> pipeline::StripMode {
        match self.last("strip") {
            Some(Some("symbols" | "true")) => pipeline::StripMode::Symbols,
            Some(Some("debuginfo")) => pipeline::StripMode::Debuginfo,
            Some(Some("none" | "false")) => pipeline::StripMode::None,
            _ => pipeline::StripMode::Auto,
        }
    }

    fn superopt_budget_raw(&self) -> Option<&str> {
        self.last("superopt-budget").flatten()
    }

    fn superopt_budget_ms(&self) -> Option<u64> {
        self.superopt_budget_raw().and_then(|v| v.parse::<u64>().ok())
    }
}

/// Resolves `--incremental[=<dir>]` and `-C incremental=<dir>`. Under Cargo, `-C incremental=<dir>` is only honored
/// when explicit `--incremental` (e.g. `concorde cargo --incremental`) or `CONCORDE_INCREMENTAL=1` is active so cold
/// default `cargo build` / `cargo_corpus.py` runs remain 100% zero-cache.
fn parse_incremental_dir(args: &[String], cg: &CodegenOpts, under_cargo: bool) -> Option<std::path::PathBuf> {
    let mut explicit_flag = false;
    let mut explicit_dir: Option<String> = None;
    for a in args {
        if a == "--" {
            break;
        }
        if a == "--incremental" {
            explicit_flag = true;
            explicit_dir = None;
        } else if let Some(dir) = a.strip_prefix("--incremental=") {
            explicit_flag = true;
            explicit_dir = Some(dir.to_string());
        }
    }
    if let Some(dir) = explicit_dir {
        return Some(std::path::PathBuf::from(dir));
    }
    let cg_inc = cg.last("incremental").flatten().filter(|d| !d.is_empty());
    if explicit_flag {
        return Some(cg_inc.map(std::path::PathBuf::from).unwrap_or_default());
    }
    if let Some(dir) = cg_inc
        && (!under_cargo || std::env::var_os("CONCORDE_INCREMENTAL").is_some_and(|v| v == "1"))
    {
        return Some(std::path::PathBuf::from(dir));
    }
    None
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
pub(crate) fn cfg_of(args: &[String], edition: u16, target: concorde_load::TargetSpec) -> pipeline::Cfg {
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
    let threads = explicit_threads(args).unwrap_or_else(|| {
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
    let under_cargo = std::env::var_os("CARGO_MAKEFLAGS").is_some() || std::env::var_os("CARGO_PKG_NAME").is_some();
    let incremental = parse_incremental_dir(args, &cg, under_cargo);
    let superopt_budget_arg = long_values(args, "--superopt-budget").pop();
    let superopt_budget = superopt_budget_arg
        .as_deref()
        .or_else(|| cg.superopt_budget_raw())
        .and_then(|raw| concorde_superopt::parse_budget_spec(raw).ok())
        .or_else(|| {
            std::env::var("CONCORDE_SUPEROPT_BUDGET")
                .ok()
                .and_then(|raw| concorde_superopt::parse_budget_spec(&raw).ok())
        });
    let superopt_cache = long_values(args, "--superopt-cache").pop().map(std::path::PathBuf::from);
    let no_superopt_cache = args.iter().any(|a| a == "--no-superopt-cache");
    let superopt_oracle = args.iter().any(|a| a == "--superopt-oracle");
    let superopt_progress = args.iter().any(|a| a == "--superopt-progress");
    let superopt = args.iter().any(|a| a == "--superopt")
        || matches!(opt_mode, concorde_lower::opt_mode::INTENSE_MIN..=250)
        || superopt_budget_arg.is_some()
        || superopt_cache.is_some()
        || superopt_oracle
        || superopt_progress;
    let merge_rodata = args.iter().any(|a| a == "--merge-rodata")
        || matches!(opt_mode, concorde_lower::opt_mode::OS | concorde_lower::opt_mode::OZ);
    let compact_eh = args.iter().any(|a| a == "--compact-eh") || opt_mode == concorde_lower::opt_mode::OZ;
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
        superopt,
        superopt_budget_ms: cg.superopt_budget_ms(),
        superopt_budget,
        superopt_cache,
        no_superopt_cache,
        superopt_oracle,
        superopt_progress,
        superopt_stats: args.iter().any(|a| a == "--superopt-stats"),
        merge_rodata,
        compact_eh,
        strip_mode: cg.strip_mode(),
        std_pack: long_values(args, "--std-pack").pop(),
        precompiled_std: args.iter().any(|a| a == "--precompiled-std"),
        patch_map_out: incremental.as_ref().map(|_| std::sync::Arc::new(std::sync::Mutex::new(None))),
        inc_capture_out: incremental.as_ref().map(|_| std::sync::Arc::new(std::sync::Mutex::new(None))),
        incremental,
        in_memory: args.iter().any(|a| a == "--in-memory" || a == "--mem"),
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

const USAGE: &str = "\
Concorde — GPU-accelerated Rust compiler

Usage:
  concorde build <file.rs> [OPTIONS]
  concorde check <file.rs> [OPTIONS]
  concorde run [--in-memory] <file.rs> [OPTIONS] [-- <args...>]
  concorde watch --in-memory <file.rs> [OPTIONS] [-- <args...>]
  concorde precompile-std [--target <triple>] [--out <path>] [--sysroot <dir>]
  concorde precompile <lib.rs> [--crate-type lib] [-o <path.cpack>] [OPTIONS]
  concorde cargo [--fast] [--incremental] <cargo-args...>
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
  --fast, -O[0|1|2|3|4|s|z|max] Optimization tier (`--fast`, `-O1..O3`, `-Os/-Oz`, `-O4/-Omax`)
  --superopt                   Enable Wave 65 SOTA SSA + GPU/SAT/E-Graph superoptimizer
  --superopt-budget <dur>      Superopt search budget (`500ms`, `30s`, `10m`, `6h`, `24h`, `inf`)
  --superopt-cache <path>      Persistent CRC32 lemma DB path (`--no-superopt-cache` disables)
  --superopt-oracle            Enable live Apple Silicon MAP_JIT cycle-counter oracle
  --superopt-progress          Print live progress ticker + SIGINT graceful checkpointing
  -C superopt-budget=<dur>     Per-module superoptimizer search budget
  --superopt-stats             Print superoptimizer rewrite and SAT-proof statistics
  --merge-rodata               Deduplicate rodata & tail-merge strings (default in -Os/-Oz)
  --compact-eh                 Compact/deduplicate EH & LSDA tables (default in -Oz)
  -C <opt>[=<val>]             Codegen options (opt-level, panic, strip, incremental, target-feature, ...)
  --incremental[=<dir>]        Enable incremental session caching & No-Op fast path
  --precompiled-std            Use cached precompiled std.cpack if available
  --std-pack <path>            Explicit precompiled std.cpack path
  --in-memory, --mem           Zero-disk-write in-memory compilation/execution mode
  --no-borrowck                Disable NLL borrow checking (on by default)
  --threads <N>                Override worker thread count (`CONCORDE_THREADS`)
  --units <spec>               Execution units override (e.g. `all`, `cpu`, `cpu:4`)
  --timings                    Print per-stage compilation timings
  --dump-ir                    Print lowered IR summary counts
  --error-format=json          Emit rustc-compatible JSON diagnostics
  --remap-path-prefix F=T      Remap source and diagnostic paths
  --extern <name>[=<path>]     Link an external crate (`.rlib`, `.cpack`, or `.rs`)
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
  --threads <N>                Override worker thread count (`CONCORDE_THREADS`)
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

const USAGE_PRECOMPILE: &str = "\
usage:
  concorde precompile-std [--target <triple>] [--out <path> | -o <path>] [--sysroot <dir>]
  concorde precompile <lib.rs> [--crate-type lib] [-o <path.cpack> | --out <path.cpack>] [OPTIONS]

Builds a `.cpack` precompiled prefix container for `std` or a library crate (`--extern name=foo.cpack`).";

const USAGE_RUN_WATCH: &str = "\
usage:
  concorde run [--in-memory | --mem] <file.rs> [OPTIONS] [-- <prog-args...>]
  concorde watch --in-memory <file.rs> [--runs N] [--stdin] [--poll-ms MS] [OPTIONS] [-- <prog-args...>]

Compiles and runs `<file.rs>`. With `--in-memory`, holds compiled code & compiler state in RAM with 0 bytes written to disk.";

pub(crate) fn usage_for(subcmd: Option<&str>) -> &'static str {
    match subcmd {
        Some("build") => USAGE_BUILD,
        Some("check") => USAGE_CHECK,
        Some("scoreboard") => USAGE_SCOREBOARD,
        Some("rustc") => USAGE_RUSTC,
        Some("precompile-std" | "precompile") => USAGE_PRECOMPILE,
        Some("run" | "watch") => USAGE_RUN_WATCH,
        _ => USAGE,
    }
}

pub(crate) fn usage() -> ! {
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
pub(crate) fn is_rustdoc_test(args: &[String]) -> bool {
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
pub(crate) fn handle_rustdoc_test(args: &[String]) -> ! {
    if std::env::var_os("CONCORDE_CARGO_DOC_EXPLICIT").is_some() {
        eprintln!(
            "concorde: error: doc-tests (`--doc`) are not yet supported by Concorde \
             (stock rustdoc cannot read Concorde `.rlib` manifests); run `cargo test --doc` with rustc"
        );
        crate::exit_rustc(1);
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
    crate::exit_rustc(0);
}

#[derive(Debug, PartialEq, Eq)]
struct CargoExec {
    args: Vec<String>,
    /// Optional `(env_var, value)` override for forwarding `--fast` via `CARGO_ENCODED_RUSTFLAGS` or `RUSTFLAGS`.
    rustflags_env: Option<(&'static str, String)>,
    /// `Some(explicit_doc)` when invoking `cargo test` / `cargo t`.
    test_mode: Option<bool>,
    /// Explicit Cargo job count (`-j N` / `--jobs N`) parsed before `--`.
    cargo_jobs: Option<usize>,
}

/// Prepares `concorde cargo [--fast] [--incremental[=<dir>]] [--precompiled-std] [--std-pack=<path>]
/// [--superopt] [--superopt-stats] [--merge-rodata] [--compact-eh] <cargo-args...>`: strips Concorde-only flags
/// (only before `--`, never as the value of a Cargo option), forwards them into `CARGO_ENCODED_RUSTFLAGS` (if set,
/// preserving `\x1f` encoding) or `RUSTFLAGS` (preserving user flags), and detects `cargo test` doc-test handling.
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
    let mut forwarded: Vec<String> = Vec::new();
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
            if matches!(
                a,
                "--fast" | "--incremental" | "--precompiled-std" | "--superopt" | "--superopt-stats"
                    | "--no-superopt-cache" | "--superopt-oracle" | "--superopt-progress"
                    | "--merge-rodata" | "--compact-eh"
            ) || a.starts_with("--incremental=")
                || a.starts_with("--std-pack=")
                || a.starts_with("--superopt-budget=")
                || a.starts_with("--superopt-cache=")
            {
                forwarded.push(cargo_args[i].clone());
                i += 1;
                continue;
            }
            if matches!(a, "--std-pack" | "--superopt-budget" | "--superopt-cache") && i + 1 < cargo_args.len() {
                forwarded.push(format!("{a}={}", cargo_args[i + 1]));
                i += 2;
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
    let rustflags_env = if !forwarded.is_empty() {
        if let Some(enc) = encoded_rustflags {
            let mut parts: Vec<&str> = if enc.is_empty() { vec![] } else { enc.split('\x1f').collect() };
            for f in &forwarded {
                if !parts.iter().any(|p| *p == f.as_str()) {
                    parts.push(f.as_str());
                }
            }
            Some(("CARGO_ENCODED_RUSTFLAGS", parts.join("\x1f")))
        } else {
            let rf = rustflags.unwrap_or("");
            let mut out = rf.trim().to_string();
            for f in &forwarded {
                if !out.split_whitespace().any(|p| p == f.as_str()) {
                    if !out.is_empty() {
                        out.push(' ');
                    }
                    out.push_str(f);
                }
            }
            Some(("RUSTFLAGS", out))
        }
    } else {
        None
    };
    let test_mode = cargo_test_mode(&args);
    let cargo_jobs = parse_cargo_jobs(&args);
    CargoExec { args, rustflags_env, test_mode, cargo_jobs }
}

/// `concorde cargo [--fast] <args...>`: sets `RUSTC=<current_exe>` (forwarding `--fast` through `RUSTFLAGS` /
/// `CARGO_ENCODED_RUSTFLAGS` when passed, propagating `-j N` via `CONCORDE_CARGO_JOBS`, and setting
/// `RUSTDOC=<current_exe>` for `cargo test` when `RUSTDOC` is unset so Cargo's trailing `Doc-tests` step doesn't fail
/// with `E0786` on Concorde `.rlib`s) and `exec`s `cargo`.
pub(crate) fn exec_cargo(cargo_args: &[String]) -> ! {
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
    if let Some(j) = prep.cargo_jobs
        && std::env::var_os("CONCORDE_CARGO_JOBS").is_none()
    {
        cmd.env("CONCORDE_CARGO_JOBS", j.to_string());
    }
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

        // Wave 57: `concorde cargo --incremental`, `--precompiled-std`, `--std-pack`, `--superopt`, `--merge-rodata`, `--compact-eh`.
        let inc = prepare_cargo_invocation(
            &args(&["--incremental", "--precompiled-std", "--superopt", "--merge-rodata", "test", "--", "--incremental"]),
            None,
            None,
        );
        assert_eq!(inc.args, args(&["test", "--", "--incremental"]));
        assert_eq!(
            inc.rustflags_env,
            Some(("RUSTFLAGS", "--incremental --precompiled-std --superopt --merge-rodata".into()))
        );
        assert_eq!(inc.test_mode, Some(false));

        let pack = prepare_cargo_invocation(
            &args(&["--incremental=/tmp/inc", "--std-pack", "/tmp/std.cpack", "--compact-eh", "build"]),
            None,
            Some("-C\x1fstrip=symbols"),
        );
        assert_eq!(pack.args, args(&["build"]));
        assert_eq!(
            pack.rustflags_env,
            Some((
                "CARGO_ENCODED_RUSTFLAGS",
                "-C\x1fstrip=symbols\x1f--incremental=/tmp/inc\x1f--std-pack=/tmp/std.cpack\x1f--compact-eh".into()
            ))
        );
    }

    #[test]
    fn parses_wave57_opt_storage_pack_incremental_and_in_memory_flags() {
        let c = cfg_of(
            &args(&[
                "-Omax", "-C", "superopt-budget=500", "--superopt-stats", "--merge-rodata", "--compact-eh",
                "-C", "strip=debuginfo", "--precompiled-std", "--std-pack", "/tmp/std.cpack",
                "--incremental=/tmp/inc-dir", "--in-memory",
            ]),
            2021,
            concorde_load::TargetSpec::HOST,
        );
        assert_eq!(c.opt_mode, 250);
        assert!(c.superopt);
        assert_eq!(c.superopt_budget_ms, Some(500));
        assert!(c.superopt_stats);
        assert!(c.merge_rodata);
        assert!(c.compact_eh);
        assert_eq!(c.strip_mode, pipeline::StripMode::Debuginfo);
        assert!(c.precompiled_std);
        assert_eq!(c.std_pack.as_deref(), Some("/tmp/std.cpack"));
        assert_eq!(c.incremental, Some(std::path::PathBuf::from("/tmp/inc-dir")));
        assert!(c.in_memory);

        // `-Os` auto-enables `--merge-rodata`; `-Oz` auto-enables both `--merge-rodata` and `--compact-eh`; `--fast` enables none of those.
        let os = cfg_of(&args(&["-Os"]), 2021, concorde_load::TargetSpec::HOST);
        assert!(os.merge_rodata && !os.compact_eh && !os.superopt);
        let oz = cfg_of(&args(&["-Oz"]), 2021, concorde_load::TargetSpec::HOST);
        assert!(oz.merge_rodata && oz.compact_eh && !oz.superopt);
        let fast = cfg_of(&args(&["--fast"]), 2021, concorde_load::TargetSpec::HOST);
        assert!(!fast.superopt && !fast.merge_rodata && !fast.compact_eh);

        // Under Cargo, `-C incremental=<dir>` alone does NOT enable Concorde incremental caching (keeps cold builds clean),
        // while explicit `--incremental` activates it and reuses `-C incremental=<dir>`.
        let cg = codegen_opts(&args(&["-C", "incremental=/tmp/cargo-inc"]));
        assert_eq!(parse_incremental_dir(&args(&["-C", "incremental=/tmp/cargo-inc"]), &cg, true), None);
        assert_eq!(
            parse_incremental_dir(&args(&["-C", "incremental=/tmp/cargo-inc"]), &cg, false),
            Some(std::path::PathBuf::from("/tmp/cargo-inc"))
        );
        assert_eq!(
            parse_incremental_dir(&args(&["--incremental", "-C", "incremental=/tmp/cargo-inc"]), &cg, true),
            Some(std::path::PathBuf::from("/tmp/cargo-inc"))
        );
    }

    #[test]
    fn cargo_concurrency_caps_parallel_workers_while_keeping_solo_and_explicit_fast() {
        // Explicit `-j` / `--jobs` extraction from `concorde cargo` (ignoring values after `--`).
        assert_eq!(parse_cargo_jobs(&args(&["check", "--workspace", "-j", "6"])), Some(6));
        assert_eq!(parse_cargo_jobs(&args(&["check", "-j4", "--", "-j", "1"])), Some(4));
        assert_eq!(parse_cargo_jobs(&args(&["build", "--jobs=8"])), Some(8));
        assert_eq!(parse_cargo_jobs(&args(&["build", "--jobs", "1"])), Some(1));
        assert_eq!(parse_cargo_jobs(&args(&["build", "--workspace"])), None);
        assert_eq!(parse_cargo_jobs(&args(&["run", "--", "-j", "6"])), None);

        let prep = prepare_cargo_invocation(&args(&["check", "--workspace", "-j", "6"]), None, None);
        assert_eq!(prep.cargo_jobs, Some(6));

        // `CARGO_MAKEFLAGS` numeric `-j` parsing ignores bare `-j --jobserver-*`.
        assert_eq!(parse_makeflags_jobs("-j --jobserver-fds=6,7 --jobserver-auth=6,7"), None);
        assert_eq!(parse_makeflags_jobs("-j6 --jobserver-auth=fifo:/tmp/f"), Some(6));
        assert_eq!(parse_makeflags_jobs("--jobs=4 -j 8"), Some(8));

        // Explicit `--threads` overrides `cfg_of` worker threads.
        let c = cfg_of(&args(&["--threads", "3", "main.rs"]), 2021, concorde_load::TargetSpec::HOST);
        assert_eq!(c.threads, 3);
        let c_eq = cfg_of(&args(&["--threads=5", "main.rs"]), 2021, concorde_load::TargetSpec::HOST);
        assert_eq!(c_eq.threads, 5);

        // Ryphon `coda` (14-core MacBook Pro, 6 concurrent workers): 6 x 2 = 12 <= 14 cores instead of 6 x 14 = 84!
        assert_eq!(cargo_worker_threads(14, Some(6), 1, false, true, true), Some(2));
        assert_eq!(cargo_worker_threads(14, Some(4), 1, false, false, true), Some(3));
        assert_eq!(cargo_worker_threads(14, Some(2), 1, false, false, true), Some(7));
        assert_eq!(cargo_worker_threads(16, Some(4), 1, false, false, true), Some(4));
        // Unspecified `-j` with multiple live peers (`active_workers`) scales down automatically.
        assert_eq!(cargo_worker_threads(14, None, 6, false, true, true), Some(2));
        assert_eq!(cargo_worker_threads(14, None, 4, false, false, true), Some(3));
        // Unspecified `-j` check-only under Cargo jobserver caps even the first worker to avoid burst spikes.
        assert_eq!(cargo_worker_threads(14, None, 1, false, true, true), Some(6));
        // Solo `cargo build` binary (fnvrust / rustc-main) and explicit `-j 1` stay uncapped (full speed!).
        assert_eq!(cargo_worker_threads(14, None, 1, false, false, true), None);
        assert_eq!(cargo_worker_threads(14, Some(1), 1, false, false, true), None);
        assert_eq!(cargo_worker_threads(14, Some(1), 1, false, true, true), None);
        // Build scripts respect both `build_script_threads` and higher Cargo `-j N`.
        assert_eq!(cargo_worker_threads(14, None, 1, true, false, true), Some(7));
        assert_eq!(cargo_worker_threads(14, Some(6), 1, true, false, true), Some(2));

        // Kernel byte-range slot tracker succeeds cleanly on `/tmp`.
        #[cfg(unix)]
        {
            let lock_path = std::env::temp_dir().join(format!("concorde-slot-test-{}.lock", std::process::id()));
            let (_f, active) = acquire_cargo_worker_slot_at(&lock_path).expect("acquire worker slot");
            assert_eq!(active, 1);
            let _ = std::fs::remove_file(&lock_path);
        }
    }

    #[test]
    fn parses_and_forwards_wave65_hours_scalable_superopt_flags() {
        let c = cfg_of(
            &args(&[
                "--superopt-budget", "6h",
                "--superopt-cache", "/tmp/my_lemmas.db",
                "--superopt-oracle",
                "--superopt-progress",
            ]),
            2021,
            concorde_load::TargetSpec::HOST,
        );
        assert!(c.superopt);
        assert_eq!(c.superopt_budget, Some(concorde_superopt::BudgetSpec::Duration(std::time::Duration::from_secs(6 * 3600))));
        assert_eq!(c.superopt_cache, Some(std::path::PathBuf::from("/tmp/my_lemmas.db")));
        assert!(!c.no_superopt_cache);
        assert!(c.superopt_oracle);
        assert!(c.superopt_progress);

        let inf = cfg_of(&args(&["--superopt-budget=inf", "--no-superopt-cache"]), 2021, concorde_load::TargetSpec::HOST);
        assert!(inf.superopt);
        assert_eq!(inf.superopt_budget, Some(concorde_superopt::BudgetSpec::Infinite));
        assert!(inf.no_superopt_cache);

        let prep = prepare_cargo_invocation(
            &args(&["build", "--release", "--superopt-budget", "10m", "--superopt-cache", "/tmp/c.db", "--superopt-oracle", "--superopt-progress", "--no-superopt-cache"]),
            None,
            None,
        );
        assert_eq!(prep.args, args(&["build", "--release"]));
        assert_eq!(
            prep.rustflags_env,
            Some((
                "RUSTFLAGS",
                "--superopt-budget=10m --superopt-cache=/tmp/c.db --superopt-oracle --superopt-progress --no-superopt-cache".into()
            ))
        );
    }
}
