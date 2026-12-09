//! The CPU trait solver on the world `concorde-front` built (macro-made impls included) against rustc's `instances` dumps
//! (`target/oracle/inst`, made by `crates/concorde-oracle/instances.sh`): the comparison of concorde-ty's `tests/solve_cpu.rs`
//! (`solver_agrees_with_rustc`). Run with `--test-threads=1`.

mod common;

use concorde_ty::solve_cpu::oracle::{Harness, Rec, parse_records};
use std::collections::HashSet;
use std::path::PathBuf;

fn inst_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/oracle/inst")
}

fn records() -> Vec<Rec> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    let mut dirs: Vec<_> =
        std::fs::read_dir(inst_dir()).map(|d| d.flatten().map(|e| e.path()).collect()).unwrap_or_default();
    dirs.sort();
    for d in dirs {
        if let Ok(t) = std::fs::read_to_string(d.join("instances.txt")) {
            for r in parse_records(&t) {
                if seen.insert(r.clone()) {
                    out.push(r);
                }
            }
        }
    }
    out
}

#[test]
fn solver_agrees_with_rustc() {
    let recs = records();
    if recs.is_empty() {
        eprintln!("skipping: no oracle instances (crates/concorde-oracle/instances.sh)");
        return;
    }
    let w = common::world();
    let items: Vec<(&str, String)> = ["core", "alloc", "std"]
        .into_iter()
        .filter_map(|k| {
            std::fs::read_to_string(inst_dir().join(k).join("items.txt"))
                .ok()
                .map(|t| (k, t.replace("library/core/src/../../", "library/")))
        })
        .collect();
    let (d, merged) = common::dump_with_items(w, &items);
    let sw = common::solver_world(&d);
    let mut h = Harness::new(&d, &sw, &merged);
    let t0 = std::time::Instant::now();
    let (rep, timing) = h.run(&recs).unwrap();
    println!("{} distinct records, {:.2} s ({timing:?})\n{}", recs.len(), t0.elapsed().as_secs_f64(), rep.print());
    println!("{}", h.s.stats.report());
    assert_eq!(h.s.stats.overflows, 0, "a root goal ran out of budget");
    // Exact agreement with rustc, by kind (`call: N/M exact`): the old per-stage world had 5981, 2139 and 3853.
    let text = rep.print();
    for (kind, floor) in [("call", 8_700), ("proj", 3_800), ("sel", 5_400)] {
        let line = text.lines().find(|l| l.starts_with(&format!("{kind}:"))).expect(kind);
        let n: usize = line.split(|c: char| !c.is_ascii_digit()).find(|t| !t.is_empty()).unwrap().parse().unwrap();
        assert!(n >= floor, "{kind}: only {n} exact (want {floor})");
    }
}
