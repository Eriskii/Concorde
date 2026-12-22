//! Proc-macro host orchestration (`docs/ARCHITECTURE.md`, "Proc macros"): builds and runs one or more host processes
//! (`hosts.rs`) from source (`pm/server.rs` + proc-macro crates) and replaces proc-macro crates in the target graph
//! with stubs (`stub_N.rs`).
//!
//! Env: `CONCORDE_PROC_MACRO_TIMEOUT`, `CONCORDE_PM_HOSTS`, `CONCORDE_PM_LOG`, `CONCORDE_PM_TIMINGS`, `CONCORDE_PM_KEEP`.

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
}

impl Shared {
    fn new(may_wait: bool) -> Shared {
        Shared {
            state: Mutex::new(State::Building),
            ready: Condvar::new(),
            host_ms: Mutex::new(0.0),
            waited_us: Default::default(),
            listed: Default::default(),
            may_wait: std::sync::atomic::AtomicBool::new(may_wait),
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

/// Canonical bridge method names in the 1.99.1 `with_api!` order (`pm/server/methods.rs` IDs `0..=31`).
const CANON_BRIDGE_METHODS: &[&str] = &[
    "injected_env_var",
    "track_env_var",
    "track_path",
    "literal_from_str",
    "emit_diagnostic",
    "ts_drop",
    "ts_clone",
    "ts_is_empty",
    "ts_expand_expr",
    "ts_from_str",
    "ts_to_string",
    "ts_from_token_tree",
    "ts_concat_trees",
    "ts_concat_streams",
    "ts_into_trees",
    "span_debug",
    "span_parent",
    "span_source",
    "span_byte_range",
    "span_start",
    "span_end",
    "span_line",
    "span_column",
    "span_file",
    "span_local_file",
    "span_join",
    "span_subspan",
    "span_resolved_at",
    "span_source_text",
    "span_save_span",
    "span_recover_proc_macro_span",
    "symbol_normalize_and_validate_ident",
];

/// Extracts the ordered `fn <name>(` method list inside `macro_rules! with_api { ... }` from a sysroot's
/// `library/proc_macro/src/bridge/mod.rs`, stripping `//` and nested `/* ... */` comments first so doc-comment
/// examples above the macro are ignored.
fn parse_bridge_api_methods(src: &str) -> Vec<String> {
    let b = src.as_bytes();
    let n = b.len();
    let mut clean = Vec::with_capacity(n);
    let mut i = 0;
    while i < n {
        if i + 1 < n && b[i] == b'/' && b[i + 1] == b'/' {
            while i < n && b[i] != b'\n' {
                clean.push(b' ');
                i += 1;
            }
        } else if i + 1 < n && b[i] == b'/' && b[i + 1] == b'*' {
            let mut depth = 1usize;
            clean.extend_from_slice(b"  ");
            i += 2;
            while i < n && depth > 0 {
                if i + 1 < n && b[i] == b'/' && b[i + 1] == b'*' {
                    depth += 1;
                    clean.extend_from_slice(b"  ");
                    i += 2;
                } else if i + 1 < n && b[i] == b'*' && b[i + 1] == b'/' {
                    depth -= 1;
                    clean.extend_from_slice(b"  ");
                    i += 2;
                } else {
                    clean.push(b' ');
                    i += 1;
                }
            }
        } else {
            clean.push(b[i]);
            i += 1;
        }
    }
    let s = String::from_utf8_lossy(&clean);
    let cb = s.as_bytes();
    let is_id = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    let mut pos = 0;
    let body_start = loop {
        let Some(rel) = s[pos..].find("macro_rules!") else { return Vec::new() };
        let at = pos + rel;
        let after_mr = at + "macro_rules!".len();
        if at == 0 || !is_id(cb[at - 1]) {
            let mut p = after_mr;
            while p < cb.len() && cb[p].is_ascii_whitespace() {
                p += 1;
            }
            let id_start = p;
            while p < cb.len() && is_id(cb[p]) {
                p += 1;
            }
            if &s[id_start..p] == "with_api" {
                while p < cb.len() && cb[p].is_ascii_whitespace() {
                    p += 1;
                }
                if cb.get(p) == Some(&b'{') {
                    break p;
                }
            }
        }
        pos = after_mr;
    };
    let mut depth = 0usize;
    let mut body_end = body_start;
    for (off, &ch) in cb[body_start..].iter().enumerate() {
        match ch {
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    body_end = body_start + off;
                    break;
                }
            }
            _ => {}
        }
    }
    let body = &cb[body_start..body_end];
    let mut methods = Vec::new();
    let mut k = 0;
    while k < body.len() {
        if is_id(body[k]) {
            let start = k;
            while k < body.len() && is_id(body[k]) {
                k += 1;
            }
            if &body[start..k] == b"fn" {
                let mut p = k;
                while p < body.len() && body[p].is_ascii_whitespace() {
                    p += 1;
                }
                let name_start = p;
                while p < body.len() && is_id(body[p]) {
                    p += 1;
                }
                let mut q = p;
                while q < body.len() && body[q].is_ascii_whitespace() {
                    q += 1;
                }
                if name_start < p && body.get(q) == Some(&b'(') {
                    methods.push(String::from_utf8_lossy(&body[name_start..p]).into_owned());
                    k = q;
                }
            }
        } else {
            k += 1;
        }
    }
    methods
}

/// Maps wire `ApiTags` indices (order of `with_api!` in the active sysroot) to canonical IDs (`0..=31`, or `u8::MAX`
/// for unknown methods). Falls back to the 1.99.1 layout (`0..32`) when `methods` is empty.
fn wire_to_canon(methods: &[String]) -> Vec<u8> {
    if methods.is_empty() {
        return (0..CANON_BRIDGE_METHODS.len() as u8).collect();
    }
    methods
        .iter()
        .map(|name| CANON_BRIDGE_METHODS.iter().position(|&c| c == name).map_or(u8::MAX, |idx| idx as u8))
        .collect()
}

/// Renders `server/abi.rs` for the active sysroot's `proc_macro::bridge::ApiTags` wire layout.
fn render_bridge_abi(methods: &[String]) -> String {
    let table = wire_to_canon(methods);
    let mut s = String::from(
        "//! Generated from the active sysroot's `library/proc_macro/src/bridge/mod.rs` (`with_api!`).\n\
         pub const WIRE_TO_CANON: &[u8] = &[",
    );
    for (i, v) in table.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        s.push_str(&v.to_string());
    }
    s.push_str("];\n");
    s
}

/// Reads `<sysroot>/lib/rustlib/src/rust/library/proc_macro/src/bridge/mod.rs` and generates `server/abi.rs`.
fn generate_bridge_abi(sysroot: Option<&str>) -> String {
    let methods = crate::sysroot::library_paths(sysroot)
        .ok()
        .and_then(|(lib_dir, _)| {
            std::fs::read_to_string(Path::new(&lib_dir).join("proc_macro/src/bridge/mod.rs")).ok()
        })
        .map(|src| parse_bridge_api_methods(&src))
        .unwrap_or_default();
    render_bridge_abi(&methods)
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
    write(&dir.join("server/abi.rs"), &generate_bridge_abi(cfg.sysroot.as_deref()))?;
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

/// Starts building the macro host of `graph`'s proc-macro crates `pms` (`used`) on a thread of its own (it is started
/// when built), and turns `graph` into the build's own as soon as the macros are listed (either immediately via
/// `static_scan_decls` for plain `#[proc_macro*]` crate roots, or from the host build's front end after its item
/// rounds): each of them a stub crate, the libraries only they need left out. The build then runs beside the host's;
/// its invocations wait for the host (`Pending`).
pub fn prepare(cfg: &Cfg, user_abs: &Path, graph: &mut Graph, pms: &[usize], t0: Instant) -> Result<Prepared, String> {
    let t = Instant::now();
    let host_graph = slice_host_graph(graph, pms);
    let crate_env_inputs = hosts::CrateEnvs::snapshot_graph(cfg, user_abs, graph);
    let static_listed = scan::scan_decls(graph, pms);
    let (tx, rx) = if static_listed.is_some() {
        (None, None)
    } else {
        let (tx, rx) = std::sync::mpsc::channel();
        (Some(tx), Some(rx))
    };
    let (scratch, _, mut host_cfg) = host_sources(cfg, graph, pms, tx)?;
    configure_host_opt(&mut host_cfg, pm_debug_enabled(), needs_o2_host(graph, pms));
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
            let r = r
                .and_then(|_| hosts::Hosts::start(&exe, &env, hosts::CrateEnvs::from_inputs(crate_env_inputs)))
                .and_then(|h| match sh.listed.get() {
                    Some(l) if *l != decl_sigs(h.decls()) => {
                        let actual = decl_sigs(h.decls());
                        Err(decl_mismatch_error(l, &actual))
                    }
                    _ => Ok(h),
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
        assert!(lex::is_ascii_ident("foo_1"));
        assert!(!lex::is_ascii_ident("") && !lex::is_ascii_ident("1a") && !lex::is_ascii_ident("a-b"));

        // 1. Literal::from_str fast path: unambiguous ASCII literals.
        for (input, want) in [
            ("0", (lit::INTEGER, 0, "0", None)),
            (" -42 ", (lit::INTEGER, 0, "-42", None)),
            ("1_000_u64", (lit::INTEGER, 0, "1_000_", Some("u64"))),
            ("0xff", (lit::INTEGER, 0, "0xff", None)),
            ("0xff_u32", (lit::INTEGER, 0, "0xff_", Some("u32"))),
            ("0b1010_u8", (lit::INTEGER, 0, "0b1010_", Some("u8"))),
            ("0o755", (lit::INTEGER, 0, "0o755", None)),
            ("3.14", (lit::FLOAT, 0, "3.14", None)),
            ("-3.14f64", (lit::FLOAT, 0, "-3.14", Some("f64"))),
            ("\"hello world\"", (lit::STR, 0, "hello world", None)),
            ("\"a\\nb\\r\\t\\\\\\\"\\'\\0\\x7f\"", (lit::STR, 0, "a\\nb\\r\\t\\\\\\\"\\'\\0\\x7f", None)),
            ("b\"abc\"", (lit::BYTE_STR, 0, "abc", None)),
            ("b\"a\\n\\x00\\xff\"", (lit::BYTE_STR, 0, "a\\n\\x00\\xff", None)),
            ("'x'", (lit::CHAR, 0, "x", None)),
            ("'\\n'", (lit::CHAR, 0, "\\n", None)),
            ("'\\''", (lit::CHAR, 0, "\\'", None)),
            ("'\\x7f'", (lit::CHAR, 0, "\\x7f", None)),
            ("b'Z'", (lit::BYTE, 0, "Z", None)),
            ("b'\\x00'", (lit::BYTE, 0, "\\x00", None)),
            ("b'\\xff'", (lit::BYTE, 0, "\\xff", None)),
        ] {
            assert_eq!(lex::lex_literal(input), Some(want), "input={input:?}");
        }

        // Literal fallbacks -> None (compiler handles non-ASCII, \u{}, \x80..ff in char/str, raw/C strings, exponents, errors).
        for fallback in [
            "", "   ", "- 42", "0x", "0x_u32", "0X10", "0b2", "0b1e2", "0o8", "1.", "1e5", "3.14e-2", "\"a\rb\"",
            "\"\\x80\"", "\"\\xff\"", "\"\\u{41}\"", "\"\\a\"", "\"a\\\nb\"", "\"hi\"suf", "r\"raw\"", "r#\"raw\"#",
            "br\"raw\"", "c\"cstr\"", "'\\x80'", "'\\xff'", "'\\u{41}'", "'\\a'", "b'\\u{41}'", "b'\\a'",
            "\"caf\u{00e9}\"", "1 + 2", "foo",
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
            "/// outer doc\nfn f() {}", "//! inner doc\nfn f() {}", "/** outer block doc */ fn f() {}",
            "/*! inner block doc */ fn f() {}", "/**/ fn f() {}", "/* unterminated", "/*/", "r#self", "r#super",
            "r#crate", "r#Self", "r#_", "r\"raw\"", "r#\"raw\"#", "br\"raw\"", "c\"cstr\"", "cr#\"raw\"#", "k#gen",
            "\"\\x80\"", "\"\\u{41}\"", "'\\x80'", "'\\u{41}'", "'a'suf", "'ab'", "'r#a", "1e5", "1.", "0x", "0b2",
            "0o8", "(]", "(", ")", "#!/usr/bin/env rust\nfn main() {}", "\"caf\u{00e9}\"", "##", "#\"hi\"",
            "`tick`", "\\",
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
        let (rc_ptr, vec_ptr) = (std::rc::Rc::as_ptr(&ts1), ts1.as_ptr());
        tokens::recycle_ts(ts1);
        let ts2 = tokens::alloc_ts(8);
        assert_eq!((std::rc::Rc::as_ptr(&ts2), ts2.as_ptr()), (rc_ptr, vec_ptr));
        assert!(ts2.is_empty() && ts2.capacity() >= 16);

        // Shared `Ts` (`strong_count > 1`) is not recycled while another handle exists.
        let mut ts_shared = tokens::alloc_ts(4);
        std::rc::Rc::make_mut(&mut ts_shared).push(Tree::Token(Tok::Op(tokens::Op::ch(b'-')), ALONE, sp));
        let (shared_ptr, ts_keep) = (std::rc::Rc::as_ptr(&ts_shared), ts_shared.clone());
        tokens::recycle_ts(ts_shared);
        let other = tokens::alloc_ts(0);
        assert_eq!(ts_keep.len(), 1);
        assert_ne!(std::rc::Rc::as_ptr(&other), shared_ptr);
        for t in [other, ts_keep] { tokens::recycle_ts(t); }

        // Oversized `Ts` (`cap > 512`) is dropped instead of pooled.
        let big = tokens::alloc_ts(600);
        assert!(big.capacity() >= 600);
        tokens::recycle_ts(big);
        let after_big = tokens::alloc_ts(0);
        assert!(after_big.capacity() <= 512);
        tokens::recycle_ts(after_big);

        // `push_owned` moves trees and recycles a uniquely owned `Ts` (both non-gluing and gluing + Group).
        let mut src = tokens::alloc_ts(4);
        std::rc::Rc::make_mut(&mut src).push(Tree::Token(Tok::Op(tokens::Op::ch(b'*')), ALONE, sp));
        let src_ptr = std::rc::Rc::as_ptr(&src);
        let mut dst = Vec::new();
        tokens::push_owned(&mut dst, src);
        let reused = tokens::alloc_ts(0);
        assert_eq!((dst.len(), std::rc::Rc::as_ptr(&reused)), (1, src_ptr));
        for t in [reused, ts2] { tokens::recycle_ts(t); }

        let mut glued = vec![Tree::Token(Tok::Op(tokens::Op::ch(b':')), JOINT, sp)];
        let inner = lex::lex_stream("ok", sp).unwrap();
        let mut rhs = tokens::alloc_ts(4);
        let rv = std::rc::Rc::get_mut(&mut rhs).unwrap();
        rv.push(Tree::Token(Tok::Op(tokens::Op::ch(b':')), JOINT_HIDDEN, sp));
        rv.push(Tree::Group { delim: PAREN, open: sp, close: sp, open_spacing: ALONE, close_spacing: ALONE, stream: inner });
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
        let first_addrs: Vec<usize> = (0..8).map(|_| tokens::Txt::new(&slab).as_str().as_ptr() as usize).collect();
        tokens::reset_text();
        let second_addrs: Vec<usize> = (0..8).map(|_| tokens::Txt::new(&slab).as_str().as_ptr() as usize).collect();
        assert_eq!(first_addrs, second_addrs, "warm TEXT chunks must be reused identically after reset_text");

        // 6. `wire::copy` aligned/unaligned copies (0..=72 bytes) & `W::begin_frame`/`finish_frame`.
        let src_buf: Vec<u8> = (0..80u8).map(|i| i.wrapping_mul(37).wrapping_add(11)).collect();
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
        let (mut w_raw, mut w_ref) = (wire::W::with_capacity(64), wire::W::with_capacity(64));
        w_raw.put_punct_raw(b'+', true, 0x0102_0304);
        w_ref.u8(1); w_ref.u8(b'+'); w_ref.bool(true); w_ref.u32(0x0102_0304);
        assert_eq!(w_raw.as_slice(), w_ref.as_slice());

        w_raw.clear(); w_ref.clear();
        w_raw.put_group_raw(PAREN, 7, 11, 13, 17);
        w_ref.u8(0); w_ref.u8(PAREN); w_ref.u8(0);
        for v in [7, 11, 13, 17] { w_ref.u32(v); }
        assert_eq!(w_raw.as_slice(), w_ref.as_slice());

        tokens::reset_text();
    }

    #[test]
    fn strip_host_syms_honors_pm_debug_and_rust_backtrace() {
        assert!(should_strip_host_syms(false, None));
        assert!(should_strip_host_syms(false, Some("")));
        assert!(should_strip_host_syms(false, Some("0")));
        assert!(!should_strip_host_syms(false, Some("1")));
        assert!(!should_strip_host_syms(false, Some("full")));
        assert!(!should_strip_host_syms(true, None));
        assert!(!should_strip_host_syms(true, Some("0")));
    }

    #[test]
    fn static_scan_pm_decls_extracts_plain_and_bails_on_dynamic() {
        let cfgs = vec!["feature=full".to_string()];
        let src = r##"
            #![allow(unused)]
            extern crate proc_macro;
            use proc_macro::TokenStream;
            /* nested /* comment with #[proc_macro] */ */
            const MAGIC: &str = "#[proc_macro] pub fn fake() {}";
            const RAW: &str = r#"#[proc_macro] pub fn fake2() {}"#;
            const CH: char = '{';
            macro_rules! helper { () => {}; }
            const fn helper_const() -> usize { 1 }

            /// doc comment
            #[proc_macro_derive(MyDerive, attributes(foo, bar,))]
            pub fn my_derive(input: TokenStream) -> TokenStream { input }

            #[cfg(feature = "full")]
            #[proc_macro_attribute]
            pub fn my_attr(_a: TokenStream, i: TokenStream) -> TokenStream { i }

            #[cfg(feature = "disabled")]
            #[proc_macro]
            pub fn gated_off(i: TokenStream) -> TokenStream { i }

            #[cfg(false)]
            compile_error!("unreachable");

            #[proc_macro]
            pub fn r#match(i: TokenStream) -> TokenStream { i }
        "##;
        use concorde_expand::procmacro::{ATTR, BANG, DERIVE};
        assert_eq!(
            scan::scan_crate(src, &cfgs, &[]),
            Some(vec![
                (DERIVE, "MyDerive".into(), vec!["foo".into(), "bar".into()]),
                (ATTR, "my_attr".into(), vec![]),
                (BANG, "match".into(), vec![]),
            ])
        );

        // `synstructure::decl_derive!`, bare `#[proc_macro_hack]`, and `#[darling(...)]` on structs are recognized ONLY
        // when the crate actually links the corresponding dependency, and round-0 items precede macro-expanded items.
        let syn_src = r#"
            use synstructure::decl_derive;
            decl_derive!([StableHash, attributes(stable_hash)] => stable_hash::derive);
            #[cfg(feature = "disabled")]
            synstructure::decl_derive!([Skipped] => skip_fn);
            #[proc_macro]
            pub fn late_bang(i: TokenStream) -> TokenStream { i }
            decl_derive! { [PrintAttribute] => print_attr }
        "#;
        assert_eq!(scan::scan_crate(syn_src, &cfgs, &[]), None);
        assert_eq!(
            scan::scan_crate(syn_src, &cfgs, &["synstructure"]),
            Some(vec![
                (BANG, "late_bang".into(), vec![]),
                (DERIVE, "StableHash".into(), vec!["stable_hash".into()]),
                (DERIVE, "PrintAttribute".into(), vec![]),
            ])
        );

        let hack_src = "#[proc_macro_hack] pub fn langid(x: T) -> T { x }";
        assert_eq!(scan::scan_crate(hack_src, &cfgs, &[]), None);
        assert_eq!(
            scan::scan_crate(hack_src, &cfgs, &["proc_macro_hack"]),
            Some(vec![
                (DERIVE, "_proc_macro_hack_langid".into(), vec![]),
                (BANG, "proc_macro_hack_langid".into(), vec![]),
            ])
        );

        let darling_src = r#"
            #[derive(FromDeriveInput)]
            #[darling(attributes(setters))]
            struct Opts { x: bool }
            #[proc_macro_derive(Setters, attributes(setters))]
            pub fn derive_setters(x: T) -> T { x }
        "#;
        assert_eq!(scan::scan_crate(darling_src, &cfgs, &[]), None);
        assert_eq!(
            scan::scan_crate(darling_src, &cfgs, &["darling"]),
            Some(vec![(DERIVE, "Setters".into(), vec!["setters".into()])])
        );
        assert_eq!(
            scan::scan_crate("#[darling(a)] pub fn not_struct(x: T) -> T { x }", &cfgs, &["darling"]),
            None
        );

        // `#[cfg_attr(pred, proc_macro_derive(...))]` evaluates `pred` cleanly and bails on unknown predicates.
        let cfg_attr_src = r#"
            #[cfg_attr(not(feature = "full"), proc_macro_derive(DeriveWhere, attributes(derive_where)))]
            #[cfg_attr(feature = "full", proc_macro_derive(DeriveWhere, attributes(derive_where, serde)))]
            pub fn derive_where_actual(x: T) -> T { x }
        "#;
        assert_eq!(
            scan::scan_crate(cfg_attr_src, &cfgs, &[]),
            Some(vec![(DERIVE, "DeriveWhere".into(), vec!["derive_where".into(), "serde".into()])])
        );
        assert_eq!(
            scan::scan_crate(cfg_attr_src, &[], &[]),
            Some(vec![(DERIVE, "DeriveWhere".into(), vec!["derive_where".into()])])
        );

        // Local `macro_rules!` expansion (like `derive_more-impl`, `zerocopy-derive`, `time-macros`) preserves
        // round-0 < macro-expanded arena order and evaluates `#[cfg(...)]` inside expansions.
        let local_mac_src = r#"
            macro_rules! create_derive(
                ($feat:literal, $tr:ident, $fn_name:ident $(,$attr:ident)* $(,)?) => {
                    #[cfg(feature = $feat)]
                    #[proc_macro_derive($tr, attributes($($attr),*))]
                    #[doc = include_str!(concat!("../doc/", $feat, ".md"))]
                    pub fn $fn_name(i: T) -> T { i }
                }
            );
            macro_rules! impl_bangs {
                ($($n:ident)*) => { $(#[proc_macro] pub fn $n(i: T) -> T { i })* };
            }
            create_derive!("full", Add, add_derive, add);
            create_derive!("disabled", Sub, sub_derive, sub);
            create_derive!("full", Constructor, ctor_derive);
            impl_bangs![date time];
            #[proc_macro_derive(Legacy)]
            pub fn derive_legacy(i: T) -> T { i }
        "#;
        assert_eq!(
            scan::scan_crate(local_mac_src, &cfgs, &[]),
            Some(vec![
                (DERIVE, "Legacy".into(), vec![]),
                (DERIVE, "Add".into(), vec!["add".into()]),
                (DERIVE, "Constructor".into(), vec![]),
                (BANG, "date".into(), vec![]),
                (BANG, "time".into(), vec![]),
            ])
        );

        // Dep-gated `unsynn!`, `#[attribute(...)]`, `#[proc_macro_error]`, and `#[manyhow(impl_fn)]` (PM-wrapped fns
        // sort after round-0 fns to match `concorde-expand`'s PM-turn arena order).
        let unsynn_src = "unsynn! { struct Helper { x: Ident } } #[proc_macro] pub fn all_tuples(i: T) -> T { i }";
        assert_eq!(scan::scan_crate(unsynn_src, &cfgs, &[]), None);
        assert_eq!(scan::scan_crate(unsynn_src, &cfgs, &["unsynn"]), Some(vec![(BANG, "all_tuples".into(), vec![])]));

        let attr_derive_src = "#[derive(FromAttr)] #[attribute(ident = get_size)] struct Opts; #[proc_macro_derive(GetSize)] pub fn gs(i: T) -> T { i }";
        assert_eq!(scan::scan_crate(attr_derive_src, &cfgs, &[]), None);
        assert_eq!(
            scan::scan_crate(attr_derive_src, &cfgs, &["attribute_derive"]),
            Some(vec![(DERIVE, "GetSize".into(), vec![])])
        );

        let pm_wrap_src = r#"
            #[proc_macro_attribute]
            pub fn first_attr(a: T, i: T) -> T { i }
            #[proc_macro]
            #[proc_macro_error]
            pub fn wrapped_bang(i: T) -> T { i }
            #[proc_macro_derive(SecondDerive)]
            pub fn second(i: T) -> T { i }
        "#;
        assert_eq!(scan::scan_crate(pm_wrap_src, &cfgs, &[]), None);
        assert_eq!(
            scan::scan_crate(pm_wrap_src, &cfgs, &["proc_macro_error2"]),
            Some(vec![
                (ATTR, "first_attr".into(), vec![]),
                (DERIVE, "SecondDerive".into(), vec![]),
                (BANG, "wrapped_bang".into(), vec![]),
            ])
        );
        let manyhow_src = "#[manyhow(impl_fn)] #[proc_macro_derive(FromAttr, attributes(attr))] pub fn f(i: T) -> T { i }";
        assert_eq!(scan::scan_crate(manyhow_src, &cfgs, &["manyhow"]), None);
        assert_eq!(scan::scan_crate("#[manyhow] pub fn solo(i: T) -> T { i }", &cfgs, &["manyhow"]), None);

        // Immediate-dep `#[macro_export] macro_rules!` resolution (like `encase_derive_impl::implement!`).
        let tmp = std::env::temp_dir().join(format!("concorde-scan-dep-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let dep_root = tmp.join("dep.rs");
        let pm_root = tmp.join("pm.rs");
        std::fs::write(
            &dep_root,
            r#"
            #[macro_export]
            macro_rules! implement {
                ($p:expr) => {
                    #[proc_macro_derive(ShaderType, attributes(shader))]
                    pub fn derive_shader_type(i: T) -> T { i }
                };
            }
            "#,
        )
        .unwrap();
        std::fs::write(&pm_root, "implement!(my_path());").unwrap();
        let dep_graph = Graph {
            libs: vec![
                Manifest { name: "encase_derive_impl".into(), crate_type: "lib".into(), root: dep_root, edition: 2021, ..Default::default() },
                Manifest { name: "bevy_encase_derive".into(), crate_type: "proc-macro".into(), root: pm_root, edition: 2021, ..Default::default() },
            ],
            deps: vec![vec![], vec![("encase_derive_impl".into(), 0)]],
            paths: vec![PathBuf::new(); 2],
            user: vec![],
        };
        let dep_decls = scan::scan_decls(&dep_graph, &[1]).unwrap();
        assert_eq!(dep_decls.len(), 1);
        assert_eq!((dep_decls[0].1.kind, dep_decls[0].1.name.as_str(), dep_decls[0].1.attrs.as_slice()), (DERIVE, "ShaderType", &["shader".to_string()][..]));
        let _ = std::fs::remove_dir_all(&tmp);

        // Must conservatively bail out (`None`) on top-level macro invocations, unknown attr macros, or unknown `cfg`.
        for dynamic in [
            "include!(\"gen.rs\"); #[proc_macro] pub fn a(x: T) -> T { x }",
            "decl_derive!([Foo] => foo_impl);",
            "#[proc_macro_hack] pub fn langid(x: T) -> T { x }",
            "#[proc_macro_hack(only_hack_old_rustc)] pub fn langid(x: T) -> T { x }",
            "#[manyhow] pub fn attr(x: T) -> T { x }",
            "#[cfg_attr(unknown_pred(a), proc_macro)] pub fn a(x: T) -> T { x }",
            "#[cfg_attr(feature = \"full\", manyhow)] pub fn a(x: T) -> T { x }",
            "#[cfg(unknown_pred(a, b))] #[proc_macro] pub fn a(x: T) -> T { x }",
        ] {
            assert_eq!(scan::scan_crate(dynamic, &cfgs, &[]), None, "expected bail-out for: {dynamic}");
        }
    }

    #[test]
    fn bridge_abi_adapts_to_1_99_and_1_100_nightly_layouts_and_catches_server_panics() {
        // 1. Stable 1.99.1 layout (32 methods, starts with `injected_env_var`, doc-comment `fn` examples ignored).
        let src_199 = r#"
            /// ```rust,ignore
            /// fn ts_clone(stream: &MyTokenStream) -> MyTokenStream;
            /// ```
            macro_rules! with_api {
                ($m:ident, $TokenStream: path, $Span: path, $Symbol: path) => {
                    $m! {
                        fn injected_env_var(var: &str) -> Option<String>;
                        fn track_env_var(var: &str, value: Option<&str>);
                        fn track_path(path: &str);
                        fn literal_from_str(s: &str) -> Result<Literal<$Span, $Symbol>, String>;
                        fn emit_diagnostic(diagnostic: Diagnostic<$Span>);
                        fn ts_drop(stream: $TokenStream);
                        fn ts_clone(stream: &$TokenStream) -> $TokenStream;
                        fn ts_is_empty(stream: &$TokenStream) -> bool;
                        fn ts_expand_expr(stream: &$TokenStream) -> Result<$TokenStream, ()>;
                        fn ts_from_str(src: &str) -> Result<$TokenStream, String>;
                        fn ts_to_string(stream: &$TokenStream) -> String;
                        fn ts_from_token_tree(tree: TokenTree<$TokenStream, $Span, $Symbol>) -> $TokenStream;
                        fn ts_concat_trees(base: Option<$TokenStream>, trees: Vec<TokenTree<$TokenStream, $Span, $Symbol>>) -> $TokenStream;
                        fn ts_concat_streams(base: Option<$TokenStream>, streams: Vec<$TokenStream>) -> $TokenStream;
                        fn ts_into_trees(stream: $TokenStream) -> Vec<TokenTree<$TokenStream, $Span, $Symbol>>;
                        fn span_debug(span: $Span) -> String;
                        fn span_parent(span: $Span) -> Option<$Span>;
                        fn span_source(span: $Span) -> $Span;
                        fn span_byte_range(span: $Span) -> Range<usize>;
                        fn span_start(span: $Span) -> $Span;
                        fn span_end(span: $Span) -> $Span;
                        fn span_line(span: $Span) -> usize;
                        fn span_column(span: $Span) -> usize;
                        fn span_file(span: $Span) -> String;
                        fn span_local_file(span: $Span) -> Option<String>;
                        fn span_join(span: $Span, other: $Span) -> Option<$Span>;
                        fn span_subspan(span: $Span, start: Bound<usize>, end: Bound<usize>) -> Option<$Span>;
                        fn span_resolved_at(span: $Span, at: $Span) -> $Span;
                        fn span_source_text(span: $Span) -> Option<String>;
                        fn span_save_span(span: $Span) -> usize;
                        fn span_recover_proc_macro_span(id: usize) -> $Span;
                        fn symbol_normalize_and_validate_ident(string: &str) -> Result<$Symbol, ()>;
                    }
                };
            }
        "#;
        let m199 = parse_bridge_api_methods(src_199);
        assert_eq!(m199.len(), 32);
        let t199 = wire_to_canon(&m199);
        assert_eq!(t199, (0u8..32).collect::<Vec<_>>());
        assert!(render_bridge_abi(&m199).contains("&[0, 1, 2, 3, 4, 5,"));

        // 2. Nightly 1.100+ layout (31 methods, `injected_env_var` removed so every opcode shifts down by 1).
        let src_1100 = src_199.replace("fn injected_env_var(var: &str) -> Option<String>;", "");
        let m1100 = parse_bridge_api_methods(&src_1100);
        assert_eq!(m1100.len(), 31);
        let t1100 = wire_to_canon(&m1100);
        assert_eq!(t1100, (1u8..32).collect::<Vec<_>>());
        // Wire opcode 4 on nightly 1.100+ is `ts_drop` (canonical 5), NOT `emit_diagnostic` (4).
        assert_eq!(t1100[4], 5);
        assert_eq!(t1100[30], 31);
        assert!(render_bridge_abi(&m1100).contains("&[1, 2, 3, 4, 5,"));

        // 3. Future rustc adding an unknown method or reordering methods maps safely (`u8::MAX` for unknown).
        let src_future = r#"
            macro_rules! with_api {
                ($m:ident, $T:path, $S:path, $Y:path) => {
                    $m! {
                        /* comment with fn fake() */
                        fn span_debug(s: $S) -> String;
                        fn brand_new_future_op(x: u8);
                        fn ts_drop(s: $T);
                    }
                };
            }
        "#;
        let mf = parse_bridge_api_methods(src_future);
        assert_eq!(mf, vec!["span_debug", "brand_new_future_op", "ts_drop"]);
        assert_eq!(wire_to_canon(&mf), vec![15, u8::MAX, 5]);

        // Empty parse falls back to 1.99.1 identity mapping.
        assert_eq!(wire_to_canon(&[]), (0u8..32).collect::<Vec<_>>());

        // 4. `bridge::call` catches panics inside `Dispatch::dispatch` across `extern "C"` instead of aborting.
        struct PanickingDispatch;
        impl bridge::Dispatch for PanickingDispatch {
            fn dispatch(&mut self, _req: &[u8]) -> &[u8] {
                panic!("boom inside server dispatch");
            }
        }
        extern "C" fn invoke_once(cfg: bridge::BridgeConfig) -> bridge::Buffer {
            // Re-declare matching `#[repr(C)]` layout to call `cfg.dispatch` directly.
            #[repr(C)]
            struct RawClosure {
                call: extern "C" fn(*mut u8, bridge::Buffer) -> bridge::Buffer,
                env: *mut u8,
            }
            #[repr(C)]
            struct RawCfg {
                input: bridge::Buffer,
                dispatch: RawClosure,
                force_show_panics: bool,
            }
            // SAFETY: `RawCfg` matches `bridge::BridgeConfig` field-for-field (`#[repr(C)]`).
            let raw: RawCfg = unsafe { std::mem::transmute(cfg) };
            (raw.dispatch.call)(raw.dispatch.env, raw.input)
        }
        let mut d = PanickingDispatch;
        let out = bridge::run(invoke_once, vec![99], &mut d);
        let mut r = wire::R::new(out.bytes());
        assert_eq!(r.u8(), 1, "expected Result::Err tag");
        assert_eq!(r.opt_str(), Some("boom inside server dispatch"));
    }

    #[test]
    fn formats_host_errors_without_nul_and_names_decl_mismatches() {
        let wrapped = format_host_build_error(&format!("{}could not compile: 2 type errors", crate::errors::ALREADY_REPORTED_PREFIX));
        assert_eq!(wrapped, "building the proc-macro host: could not compile: 2 type errors");
        assert!(!wrapped.contains('\0'));

        let expected = vec![(0, 0, "Serialize".into(), vec![]), (0, 0, "Deserialize".into(), vec![])];
        let actual = vec![(0, 0, "Serialize".into(), vec![]), (0, 0, "Other".into(), vec![])];
        let msg = decl_mismatch_error(&expected, &actual);
        assert!(msg.contains("listed 2 macros vs 2 expected"), "{msg}");
        assert!(msg.contains("expected `Deserialize`"), "{msg}");
        assert!(msg.contains("host reported `Other`"), "{msg}");
    }
}
