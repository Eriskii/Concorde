//! Shared fixtures: the std graph through the integrated path, once per test process.
#![allow(dead_code)]

use concorde_front::{Options, World, run};
use concorde_ty::dump::{Dump, OracleItems};
use concorde_ty::solve_cpu::World as SWorld;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::OnceLock;
use std::time::Instant;

pub fn library_dir() -> PathBuf {
    let out = std::process::Command::new("rustc").args(["--print", "sysroot"]).output().expect("rustc");
    PathBuf::from(String::from_utf8(out.stdout).unwrap().trim()).join("lib/rustlib/src/rust/library")
}

/// The whole std graph (stdarch and portable-simd included, like the old harness), expanded, resolved, collected.
pub fn world() -> &'static World {
    // The Metal context is not `Sync`; the GPU tests run one at a time (`--test-threads=1`) and the world is read-only.
    struct Shared(World);
    unsafe impl Sync for Shared {}
    unsafe impl Send for Shared {}
    static W: OnceLock<Shared> = OnceLock::new();
    &W.get_or_init(|| {
        let mut o = Options::new(library_dir());
        o.lazy = false;
        let f = run(&o, Instant::now()).expect("front");
        eprintln!("[front] {}", f.timings.report());
        let w = f.into_world().expect("world");
        eprintln!("[front] moving buffers into the harness corpus: {:.1} ms", w.compat_ms);
        Shared(w)
    })
    .0
}

/// Directory with `{core,alloc,std}/{resolve,sigs,items}.txt` (`CONCORDE_ORACLE_DUMPS`).
pub fn dumps() -> Option<PathBuf> {
    let d = std::env::var_os("CONCORDE_ORACLE_DUMPS").map(PathBuf::from);
    if d.is_none() {
        eprintln!(
            "skipping: set CONCORDE_ORACLE_DUMPS to a directory with core/, alloc/ and std/ dumps (resolve, sigs, items)"
        );
    }
    d
}

/// An oracle dump, with the `core/src/../../stdarch` spelling of paths made lexical like `concorde-load` names them.
pub fn read(dir: &std::path::Path, krate: &str, what: &str) -> String {
    let t = std::fs::read_to_string(dir.join(krate).join(format!("{what}.txt")))
        .unwrap_or_else(|e| panic!("{krate}/{what}: {e}"));
    t.replace("library/core/src/../../", "library/")
}

pub fn crate_index(w: &World, name: &str) -> usize {
    w.corpus.specs.iter().position(|c| c.name == name).unwrap_or_else(|| panic!("no crate {name}"))
}

pub fn strip() -> String {
    format!("{}/", library_dir().parent().unwrap().display())
}

/// A `Dump` of the world with the oracle's `{impl#N}` numbering joined by span (from the `items` dumps of `krates`).
pub fn dump_with_items<'a>(w: &'a World, items: &[(&str, String)]) -> (Dump<'a>, OracleItems) {
    let probe = Dump::new(&w.corpus, &w.resolved, &w.lowered, Default::default());
    let mut overrides = HashMap::new();
    let mut merged = OracleItems::parse("");
    for (krate, text) in items {
        let oi = OracleItems::parse(text);
        let k = crate_index(w, krate) as u32;
        overrides.extend(probe.join_paths(&oi, k, &strip()));
        merged.macro_made.extend(oi.macro_made);
    }
    (Dump::new(&w.corpus, &w.resolved, &w.lowered, overrides), merged)
}

pub fn solver_world(d: &Dump<'_>) -> SWorld {
    let t = Instant::now();
    let sw = SWorld::build(d);
    eprintln!(
        "solver world: {:.0} ms ({} impls, {} defs)",
        t.elapsed().as_secs_f64() * 1e3,
        sw.impls.len(),
        sw.defs.len()
    );
    sw
}
