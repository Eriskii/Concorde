//! Shared helpers of the oracle tests: run `concorde-oracle` on a std crate and compare with our dump.
#![allow(dead_code)]

use concorde_resolve::harness::stdgraph;
use concorde_ty::dump::{Agreement, Dump, OracleItems, compare, parse_records};
use concorde_ty::harness::World;
use std::path::PathBuf;

pub fn oracle_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/release/concorde-oracle")
}

/// Runs the oracle on `core` (one run at a time, 2 GB each) and returns the text of `sigs` and `items`.
pub fn oracle_core() -> Option<(String, String)> {
    static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _guard = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let bin = oracle_bin();
    if !bin.is_file() {
        eprintln!(
            "skipping: {} not built (RUSTC_BOOTSTRAP=1 cargo build --release -p concorde-oracle --features rustc)",
            bin.display()
        );
        return None;
    }
    let lib = stdgraph::library_dir();
    let out = std::env::temp_dir().join(format!("concorde-ty-oracle-core-{}", std::process::id()));
    std::fs::create_dir_all(&out).unwrap();
    let status = std::process::Command::new(&bin)
        .args(["--sigs", "--items", "--oracle-line-col", "--oracle-out"])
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
    let sigs = std::fs::read_to_string(out.join("sigs.txt")).unwrap();
    let items = std::fs::read_to_string(out.join("items.txt")).unwrap();
    let _ = std::fs::remove_dir_all(out);
    Some((sigs, items))
}

/// Our records for crate `krate` of `world` compared with the oracle's `sigs` and `items` text.
pub fn agreement(world: &World, krate: &str, sigs: &str, items: &str) -> (Agreement, Vec<String>) {
    let l = world.lower().unwrap();
    assert_eq!(l.status.as_slice()[0], 0, "lowering overflowed");
    let k = world.corpus.specs.iter().position(|c| c.name == krate).unwrap() as u32;
    let strip = format!("{}/", stdgraph::library_dir().parent().unwrap().display());
    let oitems = OracleItems::parse(items);
    let probe = Dump::new(&world.corpus, &world.r, &l, Default::default());
    let overrides = probe.join_paths(&oitems, k, &strip);
    let mut dump = Dump::new(&world.corpus, &world.r, &l, overrides);
    dump.strict_join = true;
    let ours: Vec<_> = dump
        .records()
        .into_iter()
        .chain(dump.pred_records())
        .filter(|r| dump.defs[r.def as usize].krate == k)
        .collect();
    let oracle = parse_records(sigs);
    let made = &oitems.macro_made;
    let classify = |_tag: &str, key: &str| -> String {
        let mut p = String::new();
        for seg in key.split("::") {
            if !p.is_empty() {
                p.push_str("::");
            }
            p.push_str(seg);
            if made.contains(&p) {
                return "macro-made".into();
            }
        }
        if key.contains("{opaque") || key.contains("{closure") {
            return "opaque or closure".into();
        }
        "not among our defs (inside a body?)".into()
    };
    let ag = compare(&ours, &oracle, &classify, 6);
    let lines: Vec<String> = ours.iter().map(|r| r.line()).collect();
    (ag, lines)
}
