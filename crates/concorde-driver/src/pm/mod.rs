//! Proc macros in a program's build (docs/ARCHITECTURE.md, "Proc macros"). A build whose library graph holds
//! proc-macro crates (manifests of `--crate-type proc-macro`) builds the *macro host* from source: the std graph,
//! `proc_macro`, the proc-macro crates with their own libraries, and a generated root (`host.rs`) whose `main` serves
//! the macros (the server, `pm/server.rs`, compiled into it). The host is built on a thread of its own and started; as
//! soon as its build has listed the macros the program's build starts beside it, each proc-macro crate a stub crate
//! naming its macros (`stub_N.rs`), so the expander finds them and sends their invocations to the host (`host.rs`
//! here), which they wait for. A host's own build is built the same way when its crates use proc macros themselves (a
//! proc-macro crate that derives with another, or uses a library that does): those get a host of their own.
//!
//! The host runs as several processes of its executable (`hosts.rs`): a round's proc-macro invocations are dealt to
//! them and run side by side, and their outputs applied in invocation order (`concorde-expand` `procmacro/turn.rs`).
//!
//! Environment: `CONCORDE_PROC_MACRO_TIMEOUT` (seconds a request may take, default 120), `CONCORDE_PM_HOSTS` (the
//! most host processes a round runs on, default `cpu_threads.clamp(1, 16)`; `1` for macros that keep state between
//! invocations), and as dev aids `CONCORDE_PM_LOG` (each invocation, its input, time, host and requests; each turn;
//! the host's bridge calls and its server's time per method), `CONCORDE_PM_TIMINGS` (the host build's scoreboard), and
//! `CONCORDE_PM_KEEP` (keep the scratch directory: host sources and executable, stub roots).

pub mod host;
pub mod hosts;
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

pub fn is_pm(m: &Manifest) -> bool {
    m.crate_type == "proc-macro"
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
    /// The macros as the host's build listed them (`(crate, kind, name)`), which the running host must list too.
    listed: std::sync::OnceLock<Vec<(u32, u8, String)>>,
    /// An invocation may wait for the host to come up (it is built on another thread). In a shared world
    /// (`share.rs`) the host is built on the thread that runs the front, after the front hands its world over: an
    /// invocation before that is an error, not a wait that would never end.
    may_wait: bool,
}

impl Shared {
    fn new(may_wait: bool) -> Shared {
        Shared {
            state: Mutex::new(State::Building),
            ready: Condvar::new(),
            host_ms: Mutex::new(0.0),
            waited_us: Default::default(),
            listed: Default::default(),
            may_wait,
        }
    }

    /// Waits until the host is running or its build failed.
    fn wait(&self) -> MutexGuard<'_, State> {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !self.may_wait {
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
fn pm_debug_enabled() -> bool {
    std::env::var_os("CONCORDE_PM_DEBUG").is_some_and(|v| v == "1")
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
/// local symbols stripped via `is_pm_host`) unless `pm_debug` is true (`CONCORDE_PM_DEBUG=1`).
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
    let root = dir.join("host.rs");
    write(&root, &host_root(pms.len()))?;
    let externs = pms.iter().enumerate().map(|(j, &i)| (alias(j), Some(graph.paths[i].to_string_lossy().into_owned())));
    let host = Cfg {
        file: root.to_string_lossy().into_owned(),
        out: dir.join("host").to_string_lossy().into_owned(),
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

/// Starts building the macro host of `graph`'s proc-macro crates `pms` (`used`) on a thread of its own (it is started
/// when built), and turns `graph` into the build's own as soon as the host's build has listed the macros (after its
/// item rounds): each of them a stub crate, the libraries only they need left out. The build then runs beside the
/// host's; its invocations wait for the host (`Pending`).
pub fn prepare(cfg: &Cfg, graph: &mut Graph, pms: &[usize], t0: Instant) -> Result<Prepared, String> {
    let t = Instant::now();
    let (tx, rx) = std::sync::mpsc::channel();
    let (scratch, _, mut host_cfg) = host_sources(cfg, graph, pms, Some(tx))?;
    configure_standalone_host(&mut host_cfg, pm_debug_enabled());
    let (dir, exe) = (scratch.0.clone(), PathBuf::from(&host_cfg.out));
    // The host's files as its panic locations name them: under `concorde_pm_host/` (as a shared world's host,
    // `share.rs`), not the scratch directory, whose name changes from run to run (with it the host's executable).
    host_cfg.remap = vec![(format!("{}/", dir.display()), "concorde_pm_host/".into())];
    let shared = Arc::new(Shared::new(true));
    let (sh, env) = (shared.clone(), cfg.env_set.clone());
    let user_root = std::fs::canonicalize(&cfg.file).unwrap_or_else(|_| PathBuf::from(&cfg.file));
    let crate_envs = hosts::CrateEnvs::from_graph(cfg, &user_root, graph);
    // The host's build runs on a thread of its own, with the driver thread's stack (`main.rs`).
    std::thread::Builder::new()
        .name("proc-macro host build".into())
        .stack_size(64 << 20)
        .spawn(move || {
            let _span = trace::span("proc-macro host (build and start)");
            let th = Instant::now();
            let mut cfg = host_cfg;
            // A panic of the build fails it as an error does (the program's build waits for this thread's answer).
            let built =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| crate::pipeline::build_host(&cfg, t0)));
            let r = match built {
                Ok(r) => r.map_err(|e| format!("building the proc-macro host: {e}")),
                Err(p) => {
                    Err(format!("building the proc-macro host: the compiler panicked: {}", crate::panic_message(&p)))
                }
            };
            let r = r.and_then(|_| hosts::Hosts::start(&exe, &env, crate_envs)).and_then(|h| {
                let has: Vec<(u32, u8, String)> = h.decls().iter().map(|(k, d)| (*k, d.kind, d.name.clone())).collect();
                match sh.listed.get() {
                    Some(l) if *l != has => Err("the proc-macro host lists other macros than its build".into()),
                    _ => Ok(h),
                }
            });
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
    // The program's build starts from the host build's list of the macros.
    let listed = match rx.recv() {
        Ok(l) => l,
        Err(_) => {
            return match &*shared.wait() {
                State::Failed(e) => Err(e.clone()),
                _ => Err("building the proc-macro host: it listed no macros".into()),
            };
        }
    };
    let list_ms = t.elapsed().as_secs_f64() * 1e3;
    let _ = shared.listed.set(listed.iter().map(|(k, d)| (*k, d.kind, d.name.clone())).collect());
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
            m.root = stub;
            m.externs.clear();
            m.search.clear();
            m.link.clear();
            m.framework_search.clear();
            m.frameworks.clear();
            m.metadata.push("__concorde_pm_stub".into());
            let s = graph.libs.len();
            graph.libs.push(m);
            graph.deps.push(vec![]);
            graph.paths.push(graph.paths[i].clone());
            for deps in &mut graph.deps {
                for (_, dep) in deps {
                    if *dep == i {
                        *dep = s;
                    }
                }
            }
            stub_idx.push(s);
        } else {
            let m = &mut graph.libs[i];
            m.root = stub;
            m.externs.clear();
            m.search.clear();
            m.link.clear();
            m.framework_search.clear();
            m.frameworks.clear();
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
mod tests {
    use super::*;

    fn pm_manifest(name: &str) -> Manifest {
        Manifest { name: name.into(), crate_type: "proc-macro".into(), ..Default::default() }
    }

    #[test]
    fn used_allows_layered_served_proc_macros_and_rejects_cycles() {
        // Host serves both `extract` (0) and `render` (1), and `render` uses `extract` (acyclic).
        let g = Graph {
            libs: vec![pm_manifest("bevy_extract_macros"), pm_manifest("bevy_render_macros")],
            deps: vec![vec![], vec![("bevy_extract_macros".into(), 0)]],
            paths: vec![PathBuf::from("extract.rlib"), PathBuf::from("render.rlib")],
            user: vec![(alias(0), 0), (alias(1), 1)],
        };
        assert_eq!(used(&g, true).unwrap(), vec![0]);

        // Cyclic proc-macro dependency: 0 -> 1 -> 0 must still fail cleanly.
        let cyc = Graph {
            libs: vec![pm_manifest("a"), pm_manifest("b")],
            deps: vec![vec![("b".into(), 1)], vec![("a".into(), 0)]],
            paths: vec![PathBuf::from("a.rlib"), PathBuf::from("b.rlib")],
            user: vec![(alias(0), 0), (alias(1), 1)],
        };
        assert!(used(&cyc, true).unwrap_err().contains("cyclic proc-macro dependency"));
    }

    #[test]
    fn configure_standalone_host_enables_o2_and_honors_debug_override() {
        let mut host = Cfg {
            pm_host: true,
            overflow_checks: true,
            debug_assertions: true,
            ub_checks: true,
            opt_mode: concorde_lower::opt_mode::DEFAULT,
            optimize: false,
            ..Default::default()
        };
        configure_standalone_host(&mut host, true);
        assert_eq!(host.opt_mode, concorde_lower::opt_mode::DEFAULT);
        assert!(host.overflow_checks);
        assert!(host.debug_assertions);
        assert!(!host.optimize);

        configure_standalone_host(&mut host, false);
        assert_eq!(host.opt_mode, concorde_lower::opt_mode::O2);
        assert!(host.optimize);
        assert!(!host.overflow_checks);
        assert!(!host.debug_assertions);
        assert!(!host.ub_checks);

        let mut light = Cfg { pm_host: true, overflow_checks: true, ..Default::default() };
        configure_host_opt(&mut light, false, false);
        assert_eq!(light.opt_mode, concorde_lower::opt_mode::O1);
        assert!(light.optimize);
        assert!(!light.overflow_checks);

        let g = Graph {
            libs: vec![
                pm_manifest("zerocopy_derive"),
                pm_manifest("logos_derive"),
                pm_manifest("a"),
                pm_manifest("b"),
                pm_manifest("c"),
            ],
            deps: vec![vec![]; 5],
            paths: vec![PathBuf::new(); 5],
            user: vec![],
        };
        assert!(!needs_o2_host(&g, &[0]));
        assert!(needs_o2_host(&g, &[1]));
        assert!(needs_o2_host(&g, &[0, 2, 3, 4]));
    }

    #[test]
    fn pm_server_lex_literal_and_stream_fast_path() {
        use super::tokens::{ALONE, BRACE, BRACKET, JOINT, JOINT_HIDDEN, PAREN, Sp, Tok, Tree, lit};

        assert!(SERVER.iter().any(|(path, _)| *path == "server/lex.rs"));

        // 1. Literal::from_str fast path: unambiguous ASCII literals.
        assert_eq!(lex::lex_literal("0"), Some((lit::INTEGER, 0, "0", None)));
        assert_eq!(lex::lex_literal(" -42 "), Some((lit::INTEGER, 0, "-42", None)));
        assert_eq!(lex::lex_literal("1_000_u64"), Some((lit::INTEGER, 0, "1_000_", Some("u64"))));
        assert_eq!(lex::lex_literal("0xff"), Some((lit::INTEGER, 0, "0xff", None)));
        assert_eq!(lex::lex_literal("0xff_u32"), Some((lit::INTEGER, 0, "0xff_", Some("u32"))));
        assert_eq!(lex::lex_literal("0b1010_u8"), Some((lit::INTEGER, 0, "0b1010_", Some("u8"))));
        assert_eq!(lex::lex_literal("0o755"), Some((lit::INTEGER, 0, "0o755", None)));
        assert_eq!(lex::lex_literal("3.14"), Some((lit::FLOAT, 0, "3.14", None)));
        assert_eq!(lex::lex_literal("-3.14f64"), Some((lit::FLOAT, 0, "-3.14", Some("f64"))));
        assert_eq!(lex::lex_literal("\"hello world\""), Some((lit::STR, 0, "hello world", None)));
        assert_eq!(lex::lex_literal("\"a\\nb\\r\\t\\\\\\\"\\'\\0\\x7f\""), Some((lit::STR, 0, "a\\nb\\r\\t\\\\\\\"\\'\\0\\x7f", None)));
        assert_eq!(lex::lex_literal("b\"abc\""), Some((lit::BYTE_STR, 0, "abc", None)));
        assert_eq!(lex::lex_literal("b\"a\\n\\x00\\xff\""), Some((lit::BYTE_STR, 0, "a\\n\\x00\\xff", None)));
        assert_eq!(lex::lex_literal("'x'"), Some((lit::CHAR, 0, "x", None)));
        assert_eq!(lex::lex_literal("'\\n'"), Some((lit::CHAR, 0, "\\n", None)));
        assert_eq!(lex::lex_literal("'\\''"), Some((lit::CHAR, 0, "\\'", None)));
        assert_eq!(lex::lex_literal("'\\x7f'"), Some((lit::CHAR, 0, "\\x7f", None)));
        assert_eq!(lex::lex_literal("b'Z'"), Some((lit::BYTE, 0, "Z", None)));
        assert_eq!(lex::lex_literal("b'\\x00'"), Some((lit::BYTE, 0, "\\x00", None)));
        assert_eq!(lex::lex_literal("b'\\xff'"), Some((lit::BYTE, 0, "\\xff", None)));

        // Literal fallbacks -> None (compiler handles non-ASCII, \u{}, \x80..ff in char/str, raw/C strings, exponents, errors).
        for fallback in [
            "",
            "   ",
            "- 42",
            "0x",
            "0x_u32",
            "0X10",
            "0b2",
            "0b1e2",
            "0o8",
            "1.",
            "1e5",
            "3.14e-2",
            "\"a\rb\"",
            "\"\\x80\"",
            "\"\\xff\"",
            "\"\\u{41}\"",
            "\"\\a\"",
            "\"a\\\nb\"",
            "\"hi\"suf",
            "r\"raw\"",
            "r#\"raw\"#",
            "br\"raw\"",
            "c\"cstr\"",
            "'\\x80'",
            "'\\xff'",
            "'\\u{41}'",
            "'\\a'",
            "b'\\u{41}'",
            "b'\\a'",
            "\"caf\u{00e9}\"",
            "1 + 2",
            "foo",
        ] {
            assert_eq!(lex::lex_literal(fallback), None, "expected literal fallback for {fallback:?}");
        }

        // 2. TokenStream::from_str fast path: spacing, operator gluing, groups, lifetimes, literals, comments, r#ident.
        let sp = Sp { lo: 1, hi: 2, ctx: 3, file: 4 };
        assert!(lex::lex_stream("", sp).unwrap().is_empty());
        assert!(lex::lex_stream("  \t\n  // plain comment\n", sp).unwrap().is_empty());
        assert!(lex::lex_stream("/* outer /* nested */ comment */", sp).unwrap().is_empty());

        let path = lex::lex_stream("std::vec::Vec<'a, u32>", sp).unwrap();
        assert_eq!(path.len(), 10);
        assert!(matches!(path[0], Tree::Token(Tok::Ident { sym, raw: false }, JOINT, _) if sym.as_str() == "std"));
        assert!(matches!(path[1], Tree::Token(Tok::Op(op), JOINT_HIDDEN, _) if op.as_str() == "::"));
        assert!(matches!(path[2], Tree::Token(Tok::Ident { sym, raw: false }, JOINT, _) if sym.as_str() == "vec"));
        assert!(matches!(path[3], Tree::Token(Tok::Op(op), JOINT_HIDDEN, _) if op.as_str() == "::"));
        assert!(matches!(path[4], Tree::Token(Tok::Ident { sym, raw: false }, JOINT, _) if sym.as_str() == "Vec"));
        assert!(matches!(path[5], Tree::Token(Tok::Op(op), JOINT_HIDDEN, _) if op.as_str() == "<"));
        assert!(matches!(path[6], Tree::Token(Tok::Lifetime { name, raw: false }, JOINT, _) if name.as_str() == "a"));
        assert!(matches!(path[7], Tree::Token(Tok::Op(op), ALONE, _) if op.as_str() == ","));
        assert!(matches!(path[8], Tree::Token(Tok::Ident { sym, raw: false }, JOINT, _) if sym.as_str() == "u32"));
        assert!(matches!(path[9], Tree::Token(Tok::Op(op), ALONE, _) if op.as_str() == ">"));

        // Glued 3-char ops, ranges, method call on int/float, nested delimiters.
        let expr = lex::lex_stream("fn f(x: [u8; 4]) -> bool { x[0..=2]; 0.foo(); 0.0.bar(); a>>=1 }", sp).unwrap();
        assert!(expr.iter().any(|t| matches!(t, Tree::Group { delim, .. } if *delim == PAREN)));
        assert!(expr.iter().any(|t| matches!(t, Tree::Token(Tok::Op(op), _, _) if op.as_str() == "->")));
        let Some(Tree::Group { delim: d_brace, open_spacing, close_spacing, stream: body, .. }) = expr.last() else {
            panic!("expected trailing brace group");
        };
        assert_eq!(*d_brace, BRACE);
        assert_eq!(*open_spacing, ALONE);
        assert_eq!(*close_spacing, ALONE);
        assert!(body.iter().any(|t| matches!(t, Tree::Group { delim, .. } if *delim == BRACKET)));
        assert!(body.iter().any(|t| matches!(t, Tree::Token(Tok::Op(op), _, _) if op.as_str() == ">>=")));

        // `#![allow(unused)]`, raw idents, escaped strings/chars/bytes, and nested block comments work in-process.
        let attr = lex::lex_stream(
            "#![allow(unused)] r#type /* a /* b */ c */ \"a\\n\\x7f\" b\"\\xff\" '\\n' b'\\xff' 0xff_u16",
            sp,
        )
        .unwrap();
        assert_eq!(attr.len(), 9);
        assert!(matches!(attr[0], Tree::Token(Tok::Op(op), JOINT, _) if op.as_str() == "#"));
        assert!(matches!(attr[1], Tree::Token(Tok::Op(op), JOINT_HIDDEN, _) if op.as_str() == "!"));
        assert!(matches!(attr[2], Tree::Group { delim, .. } if delim == BRACKET));
        assert!(matches!(attr[3], Tree::Token(Tok::Ident { sym, raw: true }, ALONE, _) if sym.as_str() == "type"));
        assert!(matches!(attr[4], Tree::Token(Tok::Lit { kind: lit::STR, sym, .. }, ALONE, _) if sym.as_str() == "a\\n\\x7f"));
        assert!(matches!(attr[5], Tree::Token(Tok::Lit { kind: lit::BYTE_STR, sym, .. }, ALONE, _) if sym.as_str() == "\\xff"));
        assert!(matches!(attr[6], Tree::Token(Tok::Lit { kind: lit::CHAR, sym, .. }, ALONE, _) if sym.as_str() == "\\n"));
        assert!(matches!(attr[7], Tree::Token(Tok::Lit { kind: lit::BYTE, sym, .. }, ALONE, _) if sym.as_str() == "\\xff"));
        assert!(matches!(attr[8], Tree::Token(Tok::Lit { kind: lit::INTEGER, sym, suffix: Some(suf), .. }, ALONE, _) if sym.as_str() == "0xff_" && suf.as_str() == "u16"));

        // Adjacent block comment produces ALONE spacing between `a` and `b`.
        let cm = lex::lex_stream("a/* mid */b", sp).unwrap();
        assert_eq!(cm.len(), 2);
        assert!(matches!(cm[0], Tree::Token(Tok::Ident { sym, raw: false }, ALONE, _) if sym.as_str() == "a"));
        assert!(matches!(cm[1], Tree::Token(Tok::Ident { sym, raw: false }, ALONE, _) if sym.as_str() == "b"));

        // Stream fallbacks -> None (doc comments, forbidden r#, raw/C strings, \u{}, \x80..ff in char/str, unbalanced, shebang, non-ASCII).
        for fallback in [
            "/// outer doc\nfn f() {}",
            "//! inner doc\nfn f() {}",
            "/** outer block doc */ fn f() {}",
            "/*! inner block doc */ fn f() {}",
            "/**/ fn f() {}",
            "/* unterminated",
            "/*/",
            "r#self",
            "r#super",
            "r#crate",
            "r#Self",
            "r#_",
            "r\"raw\"",
            "r#\"raw\"#",
            "br\"raw\"",
            "c\"cstr\"",
            "cr#\"raw\"#",
            "k#gen",
            "\"\\x80\"",
            "\"\\u{41}\"",
            "'\\x80'",
            "'\\u{41}'",
            "'a'suf",
            "'ab'",
            "'r#a",
            "1e5",
            "1.",
            "0x",
            "0b2",
            "0o8",
            "(]",
            "(",
            ")",
            "#!/usr/bin/env rust\nfn main() {}",
            "\"caf\u{00e9}\"",
            "##",
            "#\"hi\"",
            "`tick`",
            "\\",
        ] {
            assert!(lex::lex_stream(fallback, sp).is_none(), "expected stream fallback for {fallback:?}");
        }

        // 3. `print::to_string` zero-alloc printer matches rustc spacing, raw idents, escapes, and line breaking.
        assert_eq!(print::to_string(&[]), "");
        let single = lex::lex_stream("r#match", sp).unwrap();
        assert_eq!(print::to_string(&single), "r#match");
        let simple = lex::lex_stream("println!(\"a\\nb\", x.foo, #[allow(dead_code)] r#type)", sp).unwrap();
        assert_eq!(print::to_string(&simple), "println!(\"a\\nb\", x.foo, #[allow(dead_code)] r#type)");
        let if_not = lex::lex_stream("if !flag { return 0xff_u32; }", sp).unwrap();
        assert_eq!(print::to_string(&if_not), "if !flag { return 0xff_u32; }");
        // Long stream (>78 cols) breaks braces across multiple lines and indents by 4 spaces.
        let long = lex::lex_stream(
            "fn alpha() { let first_long_identifier = 123456; let second_long_identifier = 789012; let third_long_identifier = first_long_identifier + second_long_identifier; }",
            sp,
        )
        .unwrap();
        let rendered = print::to_string(&long);
        assert!(rendered.contains("{\n    let first_long_identifier"), "unexpected layout:\n{rendered}");
        assert!(rendered.ends_with("\n}"), "unexpected closing brace:\n{rendered}");

        // 4. `Ts` pool (`alloc_ts` / `recycle_ts` / `push_owned`) reuses both `RcBox` and `Vec<Tree>` capacity.
        let mut ts1 = tokens::alloc_ts(16);
        std::rc::Rc::make_mut(&mut ts1).push(Tree::Token(Tok::Op(tokens::Op::ch(b'+')), ALONE, sp));
        let rc_ptr = std::rc::Rc::as_ptr(&ts1);
        let vec_ptr = ts1.as_ptr();
        tokens::recycle_ts(ts1);
        let ts2 = tokens::alloc_ts(8);
        assert_eq!(std::rc::Rc::as_ptr(&ts2), rc_ptr);
        assert_eq!(ts2.as_ptr(), vec_ptr);
        assert!(ts2.is_empty());
        assert!(ts2.capacity() >= 16);

        // Shared `Ts` (`strong_count > 1`) must NOT be recycled while another handle exists.
        let mut ts_shared = tokens::alloc_ts(4);
        std::rc::Rc::make_mut(&mut ts_shared).push(Tree::Token(Tok::Op(tokens::Op::ch(b'-')), ALONE, sp));
        let shared_ptr = std::rc::Rc::as_ptr(&ts_shared);
        let ts_keep = ts_shared.clone();
        tokens::recycle_ts(ts_shared);
        assert_eq!(ts_keep.len(), 1);
        let other = tokens::alloc_ts(0);
        assert_ne!(std::rc::Rc::as_ptr(&other), shared_ptr);
        tokens::recycle_ts(other);
        tokens::recycle_ts(ts_keep);

        // Oversized `Ts` (`cap > 512`) is dropped instead of pooled.
        let big = tokens::alloc_ts(600);
        assert!(big.capacity() >= 600);
        tokens::recycle_ts(big);
        let after_big = tokens::alloc_ts(0);
        assert!(after_big.capacity() <= 512);
        tokens::recycle_ts(after_big);

        // `push_owned` moves trees and recycles a uniquely owned `Ts` back to the pool (both non-gluing & gluing + Group).
        let mut src = tokens::alloc_ts(4);
        std::rc::Rc::make_mut(&mut src).push(Tree::Token(Tok::Op(tokens::Op::ch(b'*')), ALONE, sp));
        let src_ptr = std::rc::Rc::as_ptr(&src);
        let mut dst = Vec::new();
        tokens::push_owned(&mut dst, src);
        assert_eq!(dst.len(), 1);
        let reused = tokens::alloc_ts(0);
        assert_eq!(std::rc::Rc::as_ptr(&reused), src_ptr);
        tokens::recycle_ts(reused);
        tokens::recycle_ts(ts2);

        // Gluing `push_owned` (`:` + `:` -> `::`) followed by a `Tree::Group` moves the group cleanly and recycles `Ts`.
        let mut glued = vec![Tree::Token(Tok::Op(tokens::Op::ch(b':')), JOINT, sp)];
        let inner = lex::lex_stream("ok", sp).unwrap();
        let mut rhs = tokens::alloc_ts(4);
        {
            let rv = std::rc::Rc::get_mut(&mut rhs).unwrap();
            rv.push(Tree::Token(Tok::Op(tokens::Op::ch(b':')), JOINT_HIDDEN, sp));
            rv.push(Tree::Group {
                delim: PAREN,
                open: sp,
                close: sp,
                open_spacing: ALONE,
                close_spacing: ALONE,
                stream: inner,
            });
        }
        let rhs_ptr = std::rc::Rc::as_ptr(&rhs);
        tokens::push_owned(&mut glued, rhs);
        assert_eq!(glued.len(), 2);
        assert!(matches!(glued[0], Tree::Token(Tok::Op(op), JOINT_HIDDEN, _) if op.as_str() == "::"));
        assert!(matches!(glued[1], Tree::Group { delim: PAREN, .. }));
        let rhs_reused = tokens::alloc_ts(0);
        assert_eq!(std::rc::Rc::as_ptr(&rhs_reused), rhs_ptr);
        tokens::recycle_ts(rhs_reused);

        // 5. `TEXT` bump arena retains warm 64 KiB chunks across `reset_text()` and handles empty `Txt::new("")`.
        assert_eq!(tokens::Txt::new("").as_str(), "");
        tokens::reset_text();
        let slab = "a".repeat(16_000);
        let mut first_addrs = Vec::new();
        for _ in 0..8 {
            first_addrs.push(tokens::Txt::new(&slab).as_str().as_ptr() as usize);
        }
        tokens::reset_text();
        let mut second_addrs = Vec::new();
        for _ in 0..8 {
            second_addrs.push(tokens::Txt::new(&slab).as_str().as_ptr() as usize);
        }
        assert_eq!(first_addrs, second_addrs, "warm TEXT chunks must be reused identically after reset_text");

        // 6. `wire::copy` aligned/unaligned copies (0..=72 bytes) & `W::begin_frame`/`finish_frame`.
        let mut src_buf = vec![0u8; 80];
        for (i, b) in src_buf.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(37).wrapping_add(11);
        }
        let mut dst_buf = vec![0u8; 80];
        for n in [0usize, 1, 7, 8, 9, 15, 16, 31, 32, 63, 64, 65, 72] {
            dst_buf.fill(0);
            wire::copy(src_buf.as_ptr() as usize, dst_buf.as_mut_ptr() as usize, n);
            assert_eq!(&dst_buf[..n], &src_buf[..n], "aligned wire::copy failed for n={n}");
            dst_buf.fill(0);
            wire::copy(src_buf.as_ptr() as usize + 1, dst_buf.as_mut_ptr() as usize + 3, n);
            assert_eq!(&dst_buf[3..3 + n], &src_buf[1..1 + n], "unaligned wire::copy failed for n={n}");
        }
        let mut fw = wire::W::with_capacity(64);
        fw.begin_frame();
        fw.u32(0x1234_5678);
        fw.str("ok");
        fw.finish_frame();
        let frame = fw.as_slice();
        assert_eq!(u32::from_le_bytes(frame[0..4].try_into().unwrap()) as usize, frame.len() - 4);

        // 7. `W::put_punct_raw` & `W::put_group_raw` encode bit-identically to sequential field writes.
        let mut w_raw = wire::W::with_capacity(64);
        let mut w_ref = wire::W::with_capacity(64);
        w_raw.put_punct_raw(b'+', true, 0x0102_0304);
        w_ref.u8(1);
        w_ref.u8(b'+');
        w_ref.bool(true);
        w_ref.u32(0x0102_0304);
        assert_eq!(w_raw.as_slice(), w_ref.as_slice());

        w_raw.clear();
        w_ref.clear();
        w_raw.put_group_raw(PAREN, 7, 11, 13, 17);
        w_ref.u8(0);
        w_ref.u8(PAREN);
        w_ref.u8(0);
        w_ref.u32(7);
        w_ref.u32(11);
        w_ref.u32(13);
        w_ref.u32(17);
        assert_eq!(w_raw.as_slice(), w_ref.as_slice());

        tokens::reset_text();
    }
}
