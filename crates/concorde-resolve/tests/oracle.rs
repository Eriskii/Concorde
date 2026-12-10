//! Differential test against rustc: module name tables and header paths of core, alloc and std, compared with the
//! `concorde-oracle --resolve` dump of the same crates (see `crates/concorde-oracle/FORMAT.md`).
//!
//! core is dumped by running the oracle (`target/release/concorde-oracle`, ~6 s, 1 GB). alloc and std need the rmeta
//! files of a `-Zbuild-std` run, so their dumps come from `CONCORDE_ORACLE_DUMPS=DIR` (`DIR/alloc/resolve.txt`,
//! `DIR/std/resolve.txt`); without it only core is checked. Everything macros generate is outside our inputs, so
//! records whose target our def table does not have count as "excused"; what remains must match exactly.

use concorde_resolve::harness::oracle::{Compare, OracleDump, shown};
use concorde_resolve::harness::{Corpus, Stack, stdgraph};
use std::path::PathBuf;

const ALL: [&str; 18] = [
    "core",
    "compiler_builtins",
    "alloc",
    "libc",
    "unwind",
    "cfg_if",
    "hashbrown",
    "std_detect",
    "rustc_demangle",
    "adler2",
    "miniz_oxide",
    "memchr",
    "gimli",
    "object",
    "addr2line",
    "panic_abort",
    "panic_unwind",
    "std",
];

fn oracle_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/release/concorde-oracle")
}

fn dump_core() -> Option<String> {
    // One oracle run at a time (2 GB each).
    static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _guard = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let bin = oracle_bin();
    if !bin.is_file() {
        eprintln!("skipping: {} not built", bin.display());
        return None;
    }
    let lib = stdgraph::library_dir();
    let out = std::env::temp_dir().join(format!("concorde-resolve-oracle-core-{}", std::process::id()));
    std::fs::create_dir_all(&out).unwrap();
    let status = std::process::Command::new(&bin)
        .args(["--resolve", "--oracle-line-col", "--oracle-out"])
        .arg(&out)
        .args(["--crate-name", "core", "--edition=2024"])
        .arg(lib.join("core/src/lib.rs"))
        .args([
            "--crate-type",
            "lib",
            "-C",
            "embed-bitcode=no",
            "--target",
            "aarch64-apple-darwin",
            "-C",
            "strip=debuginfo",
        ])
        .args(["-Z", "force-unstable-if-unmarked", "--cap-lints", "allow"])
        .args([
            "--check-cfg",
            "cfg(docsrs,test)",
            "--check-cfg",
            "cfg(feature, values(\"debug_refcell\", \"optimize_for_size\", \"panic_immediate_abort\"))",
        ])
        .status()
        .expect("run oracle");
    assert!(status.success(), "oracle failed");
    let text = std::fs::read_to_string(out.join("resolve.txt")).unwrap();
    let _ = std::fs::remove_dir_all(out);
    Some(text)
}

fn check(krate: &str, text: &str, min_names: usize, min_paths: usize, max_missed: usize) {
    let dump = OracleDump::parse(text);
    let stack = Stack::new().unwrap();
    let corpus = Corpus::build(&stack, stdgraph::std_graph(Some(&ALL))).unwrap();
    let r = concorde_resolve::resolve_headers(&stack.ctx, &corpus.input()).unwrap();
    let k = corpus.specs.iter().position(|c| c.name == krate).unwrap();
    let cmp = Compare { corpus: &corpus, r: &r, ctx: &stack.ctx, krate: k };
    let strip = format!("{}/", stdgraph::library_dir().parent().unwrap().display());
    let (names, paths) = (cmp.names(&dump, 20), cmp.paths(&dump, &strip, 20));
    for s in shown(&names.wrong)
        .chain(shown(&names.vis_wrong))
        .chain(shown(&names.missed))
        .chain(shown(&paths.wrong))
        .chain(shown(&paths.missed))
    {
        eprintln!("{krate}: {s}");
    }
    eprintln!("{krate} names: {}\n{krate} paths: {}", names.summary(), paths.summary());
    assert!(names.wrong.is_empty() && names.vis_wrong.is_empty(), "{krate}: names or visibilities differ from rustc");
    assert!(paths.wrong.is_empty(), "{krate}: header paths differ from rustc");
    assert!(
        names.missed.len() + paths.missed.len() <= max_missed,
        "{krate}: more misses than the macro-made imports explain"
    );
    assert!(names.matched >= min_names, "{krate}: only {} names matched", names.matched);
    assert!(paths.matched >= min_paths, "{krate}: only {} paths matched", paths.matched);
}

#[test]
fn core_matches_rustc() {
    if let Some(text) = dump_core() {
        check("core", &text, 99_900, 35_600, 0);
    }
}

#[test]
fn alloc_and_std_match_rustc() {
    let Some(dir) = std::env::var_os("CONCORDE_ORACLE_DUMPS").map(PathBuf::from) else {
        eprintln!("skipping: set CONCORDE_ORACLE_DUMPS to a directory with alloc/resolve.txt and std/resolve.txt");
        return;
    };
    check("alloc", &std::fs::read_to_string(dir.join("alloc/resolve.txt")).unwrap(), 1_700, 16_400, 0);
    // The misses of std are imports inside `cfg_select!` / `cfg_if!` (their targets exist, the imports do not).
    check("std", &std::fs::read_to_string(dir.join("std/resolve.txt")).unwrap(), 2_900, 9_500, 30);
}

/// Paths inside the bodies of core (locals, patterns, block items, generics), by span. Block-level glob imports and
/// macro paths are not handled, and stdarch's generated declarations differ, so the bounds are loose; the numbers
/// of exact matches guard against regressions.
#[test]
fn core_bodies_match_rustc() {
    let Some(text) = dump_core() else { return };
    let dump = OracleDump::parse(&text);
    let stack = Stack::new().unwrap();
    let corpus = Corpus::build_opts(&stack, stdgraph::std_graph(Some(&["core"])), true).unwrap();
    let r = concorde_resolve::resolve_headers(&stack.ctx, &corpus.input()).unwrap();
    let nodes = corpus.body_nodes();
    let got =
        r.resolve_bodies(&stack.ctx, &corpus.input().arena, corpus.input().hygiene, &nodes, false).unwrap().paths();
    let cmp = Compare { corpus: &corpus, r: &r, ctx: &stack.ctx, krate: 0 };
    let strip = format!("{}/", stdgraph::library_dir().parent().unwrap().display());
    let d = cmp.bodies(&dump, &got, &strip, 20);
    for s in shown(&d.wrong).chain(shown(&d.missed)) {
        eprintln!("core bodies: {s}");
    }
    eprintln!("core bodies: {} bodies, {}", nodes.len(), d.summary());
    assert!(d.wrong.len() <= 200, "{} paths resolved differently from rustc", d.wrong.len());
    assert!(d.matched >= 81_000, "only {} body paths matched", d.matched);
}
