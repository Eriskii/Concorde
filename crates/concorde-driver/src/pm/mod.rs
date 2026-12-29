//! Proc-macro host orchestration (`docs/ARCHITECTURE.md`, "Proc macros"): builds and runs one or more host processes
//! (`hosts.rs`) from source (`pm/server.rs` + proc-macro crates) and replaces proc-macro crates in the target graph
//! with stubs (`stub_N.rs`).
//!
//! Env: `CONCORDE_PROC_MACRO_TIMEOUT`, `CONCORDE_PM_HOSTS`, `CONCORDE_PM_LOG`, `CONCORDE_PM_TIMINGS`, `CONCORDE_PM_KEEP`.

mod abi;
mod cache;
pub mod host;
pub mod hosts;
mod scan;
pub mod share;

use crate::libs::{Graph, Manifest};
use crate::pipeline::Cfg;
use concorde_cpu::trace;
use concorde_expand::procmacro::{PmDecl, PmHost, PmJob, PmOut, PmServices, PmSetup, PmSpan, PmTok};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::Instant;

/// The server's sources, written next to the host's root for every host build (compiled into the host).
const SERVER: &[(&str, &str)] = &[
    ("server.rs", include_str!("../../pm/server.rs")),
    ("server/bridge.rs", include_str!("../../pm/server/bridge.rs")),
    ("server/lex.rs", include_str!("../../pm/server/lex.rs")),
    ("server/methods.rs", include_str!("../../pm/server/methods.rs")),
    ("server/print.rs", include_str!("../../pm/server/print.rs")),
    ("server/state.rs", include_str!("../../pm/server/state.rs")),
    ("server/stream.rs", include_str!("../../pm/server/stream.rs")),
    ("server/tokens.rs", include_str!("../../pm/server/tokens.rs")),
    ("server/wire.rs", include_str!("../../pm/server/wire.rs")),
];

fn clear_stub_manifest(m: &mut Manifest, stub: PathBuf) {
    m.root = stub;
    m.externs.clear();
    m.search.clear();
    m.link.clear();
    m.framework_search.clear();
    m.frameworks.clear();
    // A generated stub file (`stub_N.rs`) contains only `pub macro` placeholders and never links `extern crate
    // proc_macro` or `test`, so clear stale flags inherited from the original proc-macro crate manifest.
    m.sysroot_externs = Some((false, false));
}

pub fn is_pm(m: &Manifest) -> bool {
    m.crate_type == "proc-macro"
}

type DeclSig = (u32, u8, String, Vec<String>);

fn decl_sigs(decls: &[(u32, PmDecl)]) -> Vec<DeclSig> {
    decls.iter().map(|(k, d)| (*k, d.kind, d.name.clone(), d.attrs.clone())).collect()
}

/// Formats a host build error cleanly without leaking `errors::ALREADY_REPORTED_PREFIX` (`\x00`).
pub(super) fn format_host_build_error(e: &str) -> String {
    let clean = e.strip_prefix(crate::errors::ALREADY_REPORTED_PREFIX).unwrap_or(e);
    format!("building the proc-macro host: {clean}")
}

/// Actionable error when the running proc-macro host's macro list disagrees with the compile-time scan/list.
pub(super) fn decl_mismatch_error(expected: &[DeclSig], actual: &[DeclSig]) -> String {
    let detail = expected
        .iter()
        .zip(actual.iter())
        .enumerate()
        .find(|(_, (a, b))| a != b)
        .map(|(i, (a, b))| format!(" (first diff at #{i}: expected `{}`, host reported `{}`)", a.2, b.2))
        .unwrap_or_default();
    format!(
        "the proc-macro host listed {} macros vs {} expected{detail}; re-run with CONCORDE_PM_LOG=1 for details",
        actual.len(),
        expected.len()
    )
}

/// Slices the macro host's dependency graph directly from the already-parsed program `graph` (rooted at `pms`),
/// avoiding redundant disk reads, `canonicalize` syscalls, and manifest re-parsing for every host crate.
pub(super) fn slice_host_graph(graph: &Graph, pms: &[usize]) -> Graph {
    let n = graph.libs.len();
    let mut remap: Vec<Option<usize>> = vec![None; n];
    let mut out = Graph::default();
    fn visit(graph: &Graph, i: usize, remap: &mut [Option<usize>], out: &mut Graph) -> usize {
        if let Some(id) = remap[i] {
            return id;
        }
        let id = out.libs.len();
        remap[i] = Some(id);
        out.libs.push(graph.libs[i].clone());
        out.deps.push(Vec::new());
        out.paths.push(graph.paths[i].clone());
        let deps: Vec<(String, usize)> =
            graph.deps[i].iter().map(|(name, d)| (name.clone(), visit(graph, *d, remap, out))).collect();
        out.deps[id] = deps;
        id
    }
    for (j, &i) in pms.iter().enumerate() {
        let id = visit(graph, i, &mut remap, &mut out);
        out.user.push((alias(j), id));
    }
    out
}

/// A directory of the build's own (host sources, host executable, stub roots), removed with it.
pub struct Scratch(pub PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        if std::env::var_os("CONCORDE_PM_KEEP").is_none() {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
}

fn write(path: &Path, text: &str) -> Result<(), String> {
    std::fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))
}

/// The name the host's root links the `i`th proc-macro crate under (two of them may have one crate name: two versions).
fn alias(i: usize) -> String {
    format!("__concorde_pm_{i}")
}

/// The host's root: links every proc-macro crate (`n` of them, under `alias`) and serves their macros.
fn host_root(n: usize) -> String {
    let mut s =
        String::from("#![feature(proc_macro_internals)]\n#![allow(warnings)]\nextern crate proc_macro;\nmod server;\n");
    for i in 0..n {
        s.push_str(&format!("extern crate {};\n", alias(i)));
    }
    // `CONCORDE_PM_LOG=1`: the host says how far it got (a dev aid).
    let debug = std::env::var_os("CONCORDE_PM_LOG").is_some();
    s.push_str("fn main() {\n    let mut decls = Vec::new();\n");
    for i in 0..n {
        s.push_str(&format!("    {}::__concorde_proc_macros(&mut server::add(&mut decls, {i}));\n", alias(i)));
        if debug {
            s.push_str(&format!("    eprintln!(\"[host] crate {i}: {{}} macros\", decls.len());\n"));
        }
    }
    s.push_str("    server::serve(decls);\n}\n");
    s
}

/// The proc-macro crates of `graph` whose macros the build's crates use: a proc-macro crate the build's root, a library
/// or (in a host's build, `host`) a proc-macro crate the root serves depends on. A proc-macro crate's own dependencies
/// are its host's business, so the walk does not go into the ones it finds. They get a host of their own. An error for a
/// crate a host both serves and uses.
pub fn used(graph: &Graph, host: bool) -> Result<Vec<usize>, String> {
    let n = graph.libs.len();
    let (mut used, mut seen) = (vec![false; n], vec![false; n]);
    // The root's dependencies: used, or (a host's root) served, whose dependencies are walked.
    let mut stack: Vec<usize> = vec![];
    for d in &graph.user {
        if is_pm(&graph.libs[d.1]) && !host {
            used[d.1] = true;
        } else {
            stack.push(d.1);
        }
    }
    // Each crate once: the graph has at most `n` of them.
    while let Some(i) = stack.pop() {
        if std::mem::replace(&mut seen[i], true) {
            continue;
        }
        for d in &graph.deps[i] {
            if is_pm(&graph.libs[d.1]) {
                used[d.1] = true;
            } else {
                stack.push(d.1);
            }
        }
    }
    if host {
        for p in (0..n).filter(|&i| used[i]) {
            let mut vis = vec![false; n];
            let mut q: Vec<usize> = graph.deps[p].iter().map(|d| d.1).collect();
            while let Some(cur) = q.pop() {
                if cur == p {
                    return Err(format!("cyclic proc-macro dependency involving `{}`", graph.libs[p].name));
                }
                if !std::mem::replace(&mut vis[cur], true) {
                    q.extend(graph.deps[cur].iter().map(|d| d.1));
                }
            }
        }
    }
    Ok((0..n).filter(|&i| used[i]).collect())
}

/// Scratch directories of this process's host builds (one per host: a host's build may need a host of its own).
static SCRATCH_N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The macro host as the program's build sees it: being built (on a thread of its own), running, or failed.
enum State {
    Building,
    Ready(Box<hosts::Hosts>),
    Failed(String),
}

/// The host's state, shared by the thread that builds and starts it and the program's build.
struct Shared {
    state: Mutex<State>,
    ready: Condvar,
    /// Wall ms of the host's build and start, once done.
    host_ms: Mutex<f64>,
    /// Microseconds the program's invocations waited for the host to run.
    waited_us: std::sync::atomic::AtomicU64,
    /// The macros as the host's build listed them (`(crate, kind, name, attrs)`), which the running host must list too.
    listed: std::sync::OnceLock<Vec<DeclSig>>,
    /// An invocation may wait for the host to come up (it is built on another thread). In a shared world
    /// (`share.rs`) this starts `false` until `start_thread` spawns after the host executable is written, so an
    /// invocation before the handoff fails immediately instead of hanging forever.
    may_wait: std::sync::atomic::AtomicBool,
    /// True when the host binary is already cached on disk and only needs a `~1-2 ms` `posix_spawn` (zero compiler
    /// threads / zero GPU contention), so `front` can immediately run at full `PoolRole::Shared` speed.
    cached_spawn: bool,
}

impl Shared {
    fn new(may_wait: bool) -> Shared {
        Self::new_with(may_wait, false)
    }

    fn new_with(may_wait: bool, cached_spawn: bool) -> Shared {
        Shared {
            state: Mutex::new(State::Building),
            ready: Condvar::new(),
            host_ms: Mutex::new(0.0),
            waited_us: Default::default(),
            listed: Default::default(),
            may_wait: std::sync::atomic::AtomicBool::new(may_wait),
            cached_spawn,
        }
    }

    fn enable_wait(&self) {
        self.may_wait.store(true, std::sync::atomic::Ordering::Release);
    }

    /// Waits until the host is running or its build failed.
    fn wait(&self) -> MutexGuard<'_, State> {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !self.may_wait.load(std::sync::atomic::Ordering::Acquire) {
            return st;
        }
        self.ready.wait_while(st, |s| matches!(s, State::Building)).unwrap_or_else(|e| e.into_inner())
    }
}

/// The program's `PmHost`: each invocation waits for the host to run (the program's front starts while the host is
/// still being built), then goes to it.
struct Pending(Arc<Shared>);

impl Pending {
    /// The hosts once they run (or why they do not).
    fn ready(&mut self) -> Result<MutexGuard<'_, State>, String> {
        let t = Instant::now();
        let st = self.0.wait();
        let waited = t.elapsed();
        self.0.waited_us.fetch_add(waited.as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
        match &*st {
            State::Ready(_) => Ok(st),
            State::Failed(e) => Err(e.clone()),
            State::Building => Err("internal error: a proc macro was invoked before its host was built".into()),
        }
    }
}

impl PmHost for Pending {
    fn is_ready(&self) -> bool {
        self.0.cached_spawn || self.0.state.try_lock().is_ok_and(|s| matches!(&*s, State::Ready(_)))
    }

    fn expand(
        &mut self,
        index: u32,
        g: [PmSpan; 3],
        attr: Option<&[PmTok]>,
        input: &[PmTok],
        cx: &mut dyn PmServices,
    ) -> Result<PmOut, String> {
        match &mut *self.ready()? {
            State::Ready(h) => h.expand(index, g, attr, input, cx),
            _ => unreachable!(),
        }
    }

    fn expand_many(&mut self, jobs: &[PmJob], cx: &mut dyn PmServices) -> Vec<Result<PmOut, String>> {
        match self.ready() {
            Ok(mut st) => match &mut *st {
                State::Ready(h) => h.expand_many(jobs, cx),
                _ => unreachable!(),
            },
            Err(e) => jobs.iter().map(|_| Err(e.clone())).collect(),
        }
    }
}

/// What `prepare` leaves for the program's build: the macros, the host being built, the scratch directory.
pub struct Prepared {
    pub setup: PmSetup,
    shared: Arc<Shared>,
    /// Wall ms from the start of `prepare` until the host's build listed its macros (the program's build starts then).
    pub list_ms: f64,
    /// Held to the end of the build (dropping it removes the directory).
    _scratch: Scratch,
}

impl Prepared {
    /// Waits for the host to be built and started (the program's front may have waited already, at its first
    /// invocation): its error fails the build. Returns the host's build and start (wall ms) and how long this call
    /// waited for it.
    pub fn wait(&self) -> Result<(f64, f64), String> {
        let t = Instant::now();
        if let State::Failed(e) = &*self.shared.wait() {
            return Err(e.clone());
        }
        let host_ms = *self.shared.host_ms.lock().unwrap_or_else(|e| e.into_inner());
        Ok((host_ms, t.elapsed().as_secs_f64() * 1e3))
    }

    /// Wall ms the program's invocations waited for the host to run.
    pub fn front_wait_ms(&self) -> f64 {
        self.shared.waited_us.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e3
    }
}

/// The overflow checks of the macro host's root, which std's `#[rustc_inherit_overflow_checks]` fns follow in the host
/// (`concorde_lower::Env::overflow_checks`): those of the proc-macro crates `pms` of `graph` when they all agree (rustc
/// instantiates those fns in each proc-macro crate, with its `-C overflow-checks`), else on. Cargo builds a profile's
/// proc macros with its overflow checks, so a release build's host lowers std as its program does and the program's
/// lowering starts from the host's (`concorde_lower::prior::Settings`).
fn pm_overflow_checks(graph: &Graph, pms: &[usize]) -> bool {
    let mut v = pms.iter().map(|&i| graph.libs[i].overflow_checks);
    match v.next() {
        Some(first) if v.all(|x| x == first) => first,
        _ => true,
    }
}

/// Whether `CONCORDE_PM_DEBUG=1` explicitly requests unoptimized/overflow-checked proc-macro host builds.
pub(crate) fn pm_debug_enabled() -> bool {
    std::env::var_os("CONCORDE_PM_DEBUG").is_some_and(|v| v == "1")
}

fn should_strip_host_syms(pm_debug: bool, backtrace: Option<&str>) -> bool {
    !pm_debug && !backtrace.is_some_and(|v| !v.is_empty() && v != "0")
}

/// Whether ephemeral `/tmp/concorde-pm-*/host` binaries should omit local `LC_SYMTAB` symbols (default on unless
/// `CONCORDE_PM_DEBUG=1` or `RUST_BACKTRACE` requests host backtrace symbol resolution).
pub(crate) fn strip_host_syms() -> bool {
    let bt = std::env::var("RUST_BACKTRACE").ok();
    should_strip_host_syms(pm_debug_enabled(), bt.as_deref())
}

/// Whether the proc-macro crates `pms` warrant full `OptPolicy::O2` tier-3 inlining when lowering a non-shared host
/// (multi-macro suites like Bevy or known compute-heavy derive generators such as `logos_derive`/`serde_derive`).
/// Lightweight single-derive hosts (e.g. `zerocopy_derive`, `thiserror_impl`) compile faster at `OptPolicy::O1`.
fn needs_o2_host(graph: &Graph, pms: &[usize]) -> bool {
    pms.len() >= 4
        || pms.iter().any(|&i| {
            matches!(
                graph.libs[i].name.as_str(),
                "logos_derive"
                    | "rustc_macros"
                    | "bevy_reflect_derive"
                    | "bevy_ecs_macros"
                    | "bevy_render_macros"
                    | "encase_derive"
                    | "wgsl_types"
                    | "serde_derive"
            )
        })
}

/// Configures a non-shared proc-macro host for fast execution (`OptPolicy::O2` when `o2`, else `OptPolicy::O1`; no
/// overflow checks or debug assertions) unless `pm_debug` is true (`CONCORDE_PM_DEBUG=1`).
fn configure_host_opt(host: &mut Cfg, pm_debug: bool, o2: bool) {
    if !pm_debug {
        host.opt_mode = if o2 { concorde_lower::opt_mode::O2 } else { concorde_lower::opt_mode::O1 };
        host.optimize = true;
        host.overflow_checks = false;
        host.debug_assertions = false;
        host.ub_checks = false;
    }
}

/// Configures a standalone proc-macro host for fast execution (`OptPolicy::O2`, no overflow checks or debug assertions;
/// local symbols stripped via `strip_host_syms`) unless `pm_debug` is true (`CONCORDE_PM_DEBUG=1`).
#[cfg(test)]
fn configure_standalone_host(host: &mut Cfg, pm_debug: bool) {
    configure_host_opt(host, pm_debug, true);
}

/// A macro host's sources, written to a scratch directory of the build's own: the server and a root that links the
/// proc-macro crates `pms` of `graph` (`alias(j)` each) and serves their macros; with the host's build settings (the
/// executable in the directory; `decls`: where its front sends the macro list). Returns the directory, the root and
/// the settings.
fn host_sources(
    cfg: &Cfg,
    graph: &Graph,
    pms: &[usize],
    decls: Option<std::sync::mpsc::Sender<Vec<(u32, PmDecl)>>>,
) -> Result<(Scratch, PathBuf, Cfg), String> {
    let n = SCRATCH_N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("concorde-pm-{}-{n}", std::process::id()));
    let scratch = Scratch(dir.clone());
    std::fs::create_dir_all(dir.join("server")).map_err(|e| format!("{}: {e}", dir.display()))?;
    for (f, text) in SERVER {
        write(&dir.join(f), text)?;
    }
    write(&dir.join("server/abi.rs"), &abi::generate_bridge_abi(cfg.sysroot.as_deref()))?;
    let root = dir.join("host.rs");
    write(&root, &host_root(pms.len()))?;
    let externs = pms.iter().enumerate().map(|(j, &i)| (alias(j), Some(graph.paths[i].to_string_lossy().into_owned())));
    let host = Cfg {
        file: root.to_string_lossy().into_owned(),
        out: dir.join("host").to_string_lossy().into_owned(),
        // Proc-macro hosts always compile and execute natively on the Apple Silicon macOS host, even when
        // cross-compiling a target binary with `--target`.
        target: concorde_load::TargetSpec::HOST,
        sysroot: cfg.sysroot.clone(),
        timings: std::env::var_os("CONCORDE_PM_TIMINGS").is_some(),
        debug_assertions: false,
        ub_checks: false,
        overflow_checks: pm_overflow_checks(graph, pms),
        optimize: cfg.optimize,
        opt_mode: cfg.opt_mode,
        // A function of the host's crates that fails to compile becomes a stub that traps if called (as std's do):
        // a macro that reaches one stops the host, and the build fails naming the macro; one it never calls does not
        // keep the macros that work from running (the number is reported).
        keep_going: true,
        edition: 2021,
        externs: externs.collect(),
        crate_name: Some("concorde_pm_host".into()),
        threads: cfg.threads,
        pm_host: true,
        pm_decls: decls,
        ..Default::default()
    };
    Ok((scratch, root, host))
}

fn make_scratch_dir() -> Result<Scratch, String> {
    let n = SCRATCH_N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("concorde-pm-{}-{n}", std::process::id()));
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    Ok(Scratch(dir))
}

/// Starts building the macro host of `graph`'s proc-macro crates `pms` (`used`) on a thread of its own (it is started
/// when built), and turns `graph` into the build's own as soon as the macros are listed (either immediately via
/// the per-target proc-macro host cache, via `static_scan_decls` for plain `#[proc_macro*]` crate roots, or from the
/// host build's front end after its item rounds): each of them a stub crate, the libraries only they need left out.
/// The build then runs beside the host's; its invocations wait for the host (`Pending`).
pub fn prepare(cfg: &Cfg, user_abs: &Path, graph: &mut Graph, pms: &[usize], t0: Instant) -> Result<Prepared, String> {
    let t = Instant::now();
    let host_graph = slice_host_graph(graph, pms);
    let crate_env_inputs = hosts::CrateEnvs::snapshot_graph(cfg, user_abs, graph);
    let pm_roots: Vec<PathBuf> = pms.iter().map(|&i| graph.libs[i].root.clone()).collect();
    let o2 = needs_o2_host(graph, pms);
    let pm_debug = pm_debug_enabled();
    let host_ovf = if pm_debug { pm_overflow_checks(graph, pms) } else { false };
    let cache_slot = cache::resolve_slot(cfg, &host_graph, o2, host_ovf);

    // Fast path: verified cached proc-macro host binary in `<store>/pm/` or `<cargo_cache_root>/concorde-pm-cache/` —
    // skip writing host sources and skip compiling the host completely (`~1-2 ms` `posix_spawn` beside `front`).
    if let Some(ref slot) = cache_slot
        && let Some(cached) = cache::lookup(&slot.dir, slot.key)
    {
        let scratch = make_scratch_dir()?;
        let dir = scratch.0.clone();
        let shared = Arc::new(Shared::new_with(true, true));
        let listed = cached.decls;
        let _ = shared.listed.set(decl_sigs(&listed));
        let (sh, env) = (shared.clone(), cfg.env_set.clone());
        let cached_exe = cached.exe;
        let cached_serial = cached.serial_crates;
        std::thread::Builder::new()
            .name("proc-macro host start (cached)".into())
            .spawn(move || {
                let _span = trace::span("proc-macro host (start cached)");
                let th = Instant::now();
                let envs = hosts::CrateEnvs::from_inputs(crate_env_inputs);
                let r = hosts::Hosts::start(&cached_exe, &env, envs, cached_serial).and_then(|h| match sh.listed.get() {
                    Some(l) if *l != decl_sigs(h.decls()) => {
                        let actual = decl_sigs(h.decls());
                        Err(decl_mismatch_error(l, &actual))
                    }
                    _ => Ok(h),
                });
                *sh.host_ms.lock().unwrap_or_else(|e| e.into_inner()) = th.elapsed().as_secs_f64() * 1e3;
                *sh.state.lock().unwrap_or_else(|e| e.into_inner()) = match r {
                    Ok(h) => State::Ready(Box::new(h)),
                    Err(e) => State::Failed(e),
                };
                sh.ready.notify_all();
            })
            .map_err(|e| format!("proc-macro host: no thread: {e}"))?;
        let list_ms = t.elapsed().as_secs_f64() * 1e3;
        return finish_prepare(cfg, graph, pms, listed, dir, scratch, shared, list_ms);
    }

    let static_listed = scan::scan_decls(graph, pms);
    let (tx, rx) = if static_listed.is_some() {
        (None, None)
    } else {
        let (tx, rx) = std::sync::mpsc::channel();
        (Some(tx), Some(rx))
    };
    let (scratch, _, mut host_cfg) = host_sources(cfg, graph, pms, tx)?;
    configure_host_opt(&mut host_cfg, pm_debug, o2);
    let (dir, exe) = (scratch.0.clone(), PathBuf::from(&host_cfg.out));
    // The host's files as its panic locations name them: under `concorde_pm_host/` (as a shared world's host,
    // `share.rs`), not the scratch directory, whose name changes from run to run (with it the host's executable).
    host_cfg.remap = vec![(format!("{}/", dir.display()), "concorde_pm_host/".into())];
    let shared = Arc::new(Shared::new(true));
    if let Some(l) = &static_listed {
        let _ = shared.listed.set(decl_sigs(l));
    }
    let (sh, env) = (shared.clone(), cfg.env_set.clone());
    // The host's build runs on a thread of its own, with the driver thread's stack (`main.rs`).
    std::thread::Builder::new()
        .name("proc-macro host build".into())
        .stack_size(64 << 20)
        .spawn(move || {
            let _span = trace::span("proc-macro host (build and start)");
            let th = Instant::now();
            let mut cfg = host_cfg;
            let cache_inputs =
                cache_slot.as_ref().map(|s| cache::collect_host_input_paths_for(&host_graph, s.global_immutable));
            // A panic of the build fails it as an error does (the program's build waits for this thread's answer).
            let built = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                crate::pipeline::build_host(&cfg, Some(host_graph), t0)
            }));
            let r = match built {
                Ok(r) => r.map_err(|e| format_host_build_error(&e)),
                Err(p) => {
                    Err(format!("building the proc-macro host: the compiler panicked: {}", crate::panic_message(&p)))
                }
            };
            let mut built_serial: Option<Vec<bool>> = None;
            let r = r
                .and_then(|_| {
                    let envs = hosts::CrateEnvs::from_inputs(crate_env_inputs);
                    let serial_crates = hosts::scan_serial_crates(&pm_roots);
                    if cache_slot.is_some() {
                        built_serial = Some(serial_crates.clone());
                    }
                    hosts::Hosts::start(&exe, &env, envs, serial_crates)
                })
                .and_then(|h| match sh.listed.get() {
                    Some(l) if *l != decl_sigs(h.decls()) => {
                        let actual = decl_sigs(h.decls());
                        Err(decl_mismatch_error(l, &actual))
                    }
                    _ => Ok(h),
                });
            if let (Ok(h), Some(slot), Some(inputs), Some(serial)) =
                (&r, &cache_slot, cache_inputs.as_deref(), built_serial.as_deref())
            {
                cache::store_slot_if_missing_paths(slot, &exe, h.decls(), serial, inputs);
            }
            // Nothing more is listed (a build that failed before its list ends the program's wait for it).
            cfg.pm_decls = None;
            *sh.host_ms.lock().unwrap_or_else(|e| e.into_inner()) = th.elapsed().as_secs_f64() * 1e3;
            *sh.state.lock().unwrap_or_else(|e| e.into_inner()) = match r {
                Ok(h) => State::Ready(Box::new(h)),
                Err(e) => State::Failed(e),
            };
            sh.ready.notify_all();
        })
        .map_err(|e| format!("proc-macro host: no thread: {e}"))?;
    // The program's build starts from the static scan (instant) or the host build's list of the macros.
    let listed = match static_listed {
        Some(l) => l,
        None => match rx.expect("channel").recv() {
            Ok(l) => l,
            Err(_) => {
                return match &*shared.wait() {
                    State::Failed(e) => Err(e.clone()),
                    _ => Err("building the proc-macro host: it listed no macros".into()),
                };
            }
        },
    };
    let list_ms = t.elapsed().as_secs_f64() * 1e3;
    let _ = shared.listed.set(decl_sigs(&listed));
    finish_prepare(cfg, graph, pms, listed, dir, scratch, shared, list_ms)
}

#[allow(clippy::too_many_arguments)]
fn finish_prepare(
    cfg: &Cfg,
    graph: &mut Graph,
    pms: &[usize],
    listed: Vec<(u32, PmDecl)>,
    dir: PathBuf,
    scratch: Scratch,
    shared: Arc<Shared>,
    list_ms: f64,
) -> Result<Prepared, String> {
    let mut by_crate: Vec<Vec<PmDecl>> = vec![vec![]; pms.len()];
    for (k, d) in listed {
        if let Some(v) = by_crate.get_mut(k as usize) {
            v.push(d);
        }
    }
    let mut stub_idx = Vec::with_capacity(pms.len());
    for (j, &i) in pms.iter().enumerate() {
        let stub = dir.join(format!("stub_{j}.rs"));
        write(&stub, &concorde_expand::procmacro::stub_text(&by_crate[j]))?;
        if cfg.pm_host && graph.user.iter().any(|d| d.1 == i) {
            // `i` is both served by this host (`graph.user`) and used as a proc-macro by another crate this host
            // compiles (`graph.deps`, e.g. `bevy_render_macros -> bevy_extract_macros`). Keep the real crate at `i`
            // for `graph.user` / `pm_host_crates` and add a dedicated stub crate `s` for all `graph.deps` edges.
            let mut m = graph.libs[i].clone();
            clear_stub_manifest(&mut m, stub);
            m.metadata.push("__concorde_pm_stub".into());
            let s = graph.libs.len();
            graph.libs.push(m);
            graph.deps.push(vec![]);
            graph.paths.push(graph.paths[i].clone());
            for (_, dep) in graph.deps.iter_mut().flatten() {
                if *dep == i {
                    *dep = s;
                }
            }
            stub_idx.push(s);
        } else {
            clear_stub_manifest(&mut graph.libs[i], stub);
            graph.deps[i].clear();
            stub_idx.push(i);
        }
    }
    let remap = prune(graph);
    let crates = stub_idx.into_iter().zip(by_crate).filter_map(|(i, d)| remap[i].map(|n| (n, d))).collect();
    let host: Box<dyn PmHost> = Box::new(Pending(shared.clone()));
    let setup = PmSetup { host: Arc::new(Mutex::new(host)), crates };
    Ok(Prepared { setup, shared, list_ms, _scratch: scratch })
}

/// Leaves out of `g` the libraries the user crate does not reach; returns each old library's new index.
fn prune(g: &mut Graph) -> Vec<Option<usize>> {
    let n = g.libs.len();
    let mut keep = vec![false; n];
    let mut stack: Vec<usize> = g.user.iter().map(|d| d.1).collect();
    while let Some(i) = stack.pop() {
        if std::mem::replace(&mut keep[i], true) {
            continue;
        }
        stack.extend(g.deps[i].iter().map(|d| d.1));
    }
    let mut remap = vec![None; n];
    let mut k = 0;
    for i in 0..n {
        if keep[i] {
            remap[i] = Some(k);
            k += 1;
        }
    }
    let fix = |v: &[(String, usize)]| -> Vec<(String, usize)> {
        v.iter().filter_map(|(name, i)| remap[*i].map(|j| (name.clone(), j))).collect()
    };
    let old = std::mem::take(g);
    for (i, _) in keep.iter().enumerate().filter(|k| *k.1) {
        g.libs.push(old.libs[i].clone());
        g.deps.push(fix(&old.deps[i]));
        g.paths.push(old.paths[i].clone());
    }
    g.user = fix(&old.user);
    remap
}

#[cfg(test)]
#[allow(warnings)]
#[path = "../../pm/server/bridge.rs"]
mod bridge;

#[cfg(test)]
#[allow(warnings)]
#[path = "../../pm/server/wire.rs"]
mod wire;

#[cfg(test)]
#[allow(warnings)]
#[path = "../../pm/server/tokens.rs"]
mod tokens;

#[cfg(test)]
#[path = "../../pm/server/lex.rs"]
mod lex;

#[cfg(test)]
#[path = "../../pm/server/print.rs"]
mod print;

#[cfg(test)]
mod tests;
