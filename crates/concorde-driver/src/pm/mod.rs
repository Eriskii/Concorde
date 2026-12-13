//! Proc macros in a program's build (docs/ARCHITECTURE.md, "Proc macros"). A build whose library graph holds
//! proc-macro crates (manifests of `--crate-type proc-macro`) first builds the *macro host* from source: the std
//! graph, `proc_macro`, the proc-macro crates with their own libraries, and a generated root (`host.rs`) whose
//! `main` serves the macros (the server, `pm/server.rs`, compiled into it). It then starts the host and builds the
//! program, in which each proc-macro crate is a stub crate naming its macros (`stub_N.rs`), so the expander finds
//! them and sends their invocations to the host (`host.rs` here).
//!
//! Environment: `CONCORDE_PROC_MACRO_TIMEOUT` (seconds a request may take, default 120), and as dev aids
//! `CONCORDE_PM_LOG` (each invocation, its input, time and requests), `CONCORDE_PM_TIMINGS` (the host build's
//! scoreboard), `CONCORDE_PM_KEEP` (keep the scratch directory: host sources and executable, stub roots),
//! `CONCORDE_PM_DEBUG` (the host says how far its start got).

pub mod host;

use crate::libs::{Graph, Manifest};
use crate::pipeline::Cfg;
use concorde_expand::procmacro::{PmDecl, PmHost, PmSetup};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// The server's sources, written next to the host's root for every host build (compiled into the host).
const SERVER: &[(&str, &str)] = &[
    ("server.rs", include_str!("../../pm/server.rs")),
    ("server/bridge.rs", include_str!("../../pm/server/bridge.rs")),
    ("server/print.rs", include_str!("../../pm/server/print.rs")),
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

/// The host's root: links every proc-macro crate and serves their macros.
fn host_root(names: &[String]) -> String {
    let mut s =
        String::from("#![feature(proc_macro_internals)]\n#![allow(warnings)]\nextern crate proc_macro;\nmod server;\n");
    for n in names {
        s.push_str(&format!("extern crate {n};\n"));
    }
    // `CONCORDE_PM_DEBUG=1`: the host says how far it got (a dev aid).
    let debug = std::env::var_os("CONCORDE_PM_DEBUG").is_some();
    s.push_str("fn main() {\n    let mut decls = Vec::new();\n");
    for (i, n) in names.iter().enumerate() {
        s.push_str(&format!("    {n}::__concorde_proc_macros(&mut server::add(&mut decls, {i}));\n"));
        if debug {
            s.push_str(&format!("    eprintln!(\"[host] {n}: {{}} macros\", decls.len());\n"));
        }
    }
    s.push_str("    server::serve(decls);\n}\n");
    s
}

/// The stub root of a proc-macro crate in the program's build: one exported `macro_rules!` per macro.
fn stub_root(decls: &[PmDecl]) -> String {
    let mut s = String::from("// The macros of a proc-macro crate, expanded by the macro host (concorde).\n");
    for d in decls {
        s.push_str(&format!("#[macro_export] macro_rules! {} {{ ($($t:tt)*) => {{}} }}\n", d.name));
    }
    s
}

/// What `prepare` leaves for the program's build: the macros, the scratch directory, the host build's time.
pub struct Prepared {
    pub setup: PmSetup,
    /// Held to the end of the build (dropping it removes the directory).
    #[allow(dead_code)]
    pub scratch: Scratch,
    pub host_ms: f64,
}

/// Builds and starts the macro host of `graph`'s proc-macro crates, and turns `graph` into the program's: each
/// proc-macro crate a stub crate, the libraries only they need left out.
pub fn prepare(cfg: &Cfg, graph: &mut Graph, t0: Instant) -> Result<Prepared, String> {
    let t = Instant::now();
    let pms: Vec<usize> = (0..graph.libs.len()).filter(|&i| is_pm(&graph.libs[i])).collect();
    let dir = std::env::temp_dir().join(format!("concorde-pm-{}", std::process::id()));
    let scratch = Scratch(dir.clone());
    std::fs::create_dir_all(dir.join("server")).map_err(|e| format!("{}: {e}", dir.display()))?;
    for (f, text) in SERVER {
        write(&dir.join(f), text)?;
    }
    let names: Vec<String> = pms.iter().map(|&i| graph.libs[i].name.clone()).collect();
    for (j, n) in names.iter().enumerate() {
        if names[..j].contains(n) {
            return Err(format!("two proc-macro crates named `{n}` in one build are not supported"));
        }
    }
    let root = dir.join("host.rs");
    write(&root, &host_root(&names))?;
    let exe = dir.join("host");
    let host_cfg = Cfg {
        file: root.to_string_lossy().into_owned(),
        out: exe.to_string_lossy().into_owned(),
        timings: std::env::var_os("CONCORDE_PM_TIMINGS").is_some(),
        dump_ir: false,
        panic_abort: false,
        debug_assertions: true,
        ub_checks: true,
        overflow_checks: true,
        // A function of the host's crates that fails to compile becomes a stub that traps if called (as std's do):
        // a macro that reaches one stops the host, and the build fails naming the macro; one it never calls does not
        // keep the macros that work from running (the number is reported).
        keep_going: true,
        edition: 2021,
        cfgs: vec![],
        test: None,
        lib_dirs: vec![],
        libs: vec![],
        externs: pms
            .iter()
            .map(|&i| (graph.libs[i].name.clone(), Some(graph.paths[i].to_string_lossy().into_owned())))
            .collect(),
        crate_name: Some("concorde_pm_host".into()),
        crate_type: None,
        out_dir: None,
        env_set: vec![],
        remap: vec![],
        remap_scope: None,
        metadata: vec![],
        threads: cfg.threads,
        pm_host: true,
    };
    crate::pipeline::build_host(&host_cfg, t0).map_err(|e| format!("building the proc-macro host: {e}"))?;
    let host = host::Host::start(&exe, &cfg.env_set)?;
    // The program's graph: each proc-macro crate a stub, the libraries reachable through other crates kept.
    let mut by_crate: Vec<Vec<PmDecl>> = vec![vec![]; pms.len()];
    for (k, d) in &host.decls {
        if let Some(v) = by_crate.get_mut(*k as usize) {
            v.push(d.clone());
        }
    }
    for (j, &i) in pms.iter().enumerate() {
        let stub = dir.join(format!("stub_{j}.rs"));
        write(&stub, &stub_root(&by_crate[j]))?;
        let m = &mut graph.libs[i];
        m.root = stub;
        m.externs.clear();
        m.search.clear();
        m.link.clear();
        graph.deps[i].clear();
    }
    let remap = prune(graph);
    let crates = pms.iter().zip(by_crate).filter_map(|(&i, d)| remap[i].map(|n| (n, d))).collect();
    let host: Box<dyn PmHost> = Box::new(host);
    let setup = PmSetup { host: Arc::new(Mutex::new(host)), crates };
    Ok(Prepared { setup, scratch, host_ms: t.elapsed().as_secs_f64() * 1e3 })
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
