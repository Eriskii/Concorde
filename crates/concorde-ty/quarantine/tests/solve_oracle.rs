//! The solver against rustc: `concorde-oracle --instances` records (`crates/concorde-oracle/instances.sh`) compared with our
//! trait selection, projection normalization and instance resolution. Prints the agreement and the failure categories.

mod solve;

use concorde_resolve::harness::stdgraph;
use concorde_ty::dump::{Dump, OracleItems};
use concorde_ty::solve::oracle::{Harness, parse_records};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

fn inst_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/oracle/inst")
}

/// Distinct records of every corpus whose `instances.txt` exists (`CONCORDE_INST_ONLY=a,b` restricts the corpora).
fn records() -> Vec<concorde_ty::solve::oracle::Rec> {
    let only: Option<Vec<String>> = std::env::var("CONCORDE_INST_ONLY").ok().map(|v| v.split(',').map(String::from).collect());
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    let mut dirs: Vec<_> = std::fs::read_dir(inst_dir()).map(|d| d.flatten().map(|e| e.path()).collect()).unwrap_or_default();
    dirs.sort();
    for d in dirs {
        let name = d.file_name().unwrap().to_string_lossy().to_string();
        if only.as_ref().is_some_and(|o| !o.contains(&name)) {
            continue;
        }
        if let Ok(t) = std::fs::read_to_string(d.join("instances.txt")) {
            for r in parse_records(&t) {
                let tag_ok = std::env::var("CONCORDE_INST_TAGS").map(|t| t.split(',').any(|x| x == r.tag)).unwrap_or(true);
                let skip_n = std::env::var("CONCORDE_INST_SKIP").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
                let take_n = std::env::var("CONCORDE_INST_TAKE").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(usize::MAX);
                if tag_ok && seen.insert(r.clone()) && seen.len() > skip_n && seen.len() <= skip_n.saturating_add(take_n) {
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
    eprintln!("records {}", recs.len());
    let w = solve::std_world();
    eprintln!("world");
    let l = w.lower().unwrap();
    eprintln!("lowered");
    let ctx = &w.stack.ctx;
    let strip = format!("{}/", stdgraph::library_dir().parent().unwrap().display());
    let probe = Dump::new(&w.corpus, &w.r, &l, Default::default());
    let mut overrides = HashMap::new();
    let mut merged = OracleItems::parse("");
    for krate in ["core", "alloc", "std"] {
        let Ok(text) = std::fs::read_to_string(inst_dir().join(krate).join("items.txt")) else { continue };
        let items = OracleItems::parse(&text);
        let k = w.corpus.specs.iter().position(|c| c.name == krate).unwrap() as u32;
        overrides.extend(probe.join_paths(&items, k, &strip));
        merged.macro_made.extend(items.macro_made);
    }
    let d = Dump::new(&w.corpus, &w.r, &l, overrides);
    let mut h = Harness::new(ctx, &d, &l, &w.input(), &merged).unwrap();
    eprintln!("harness");
    let t0 = std::time::Instant::now();
    let rep = h.run(&recs).unwrap();
    println!("{} distinct records, {:.2} s\n{}", recs.len(), t0.elapsed().as_secs_f64(), rep.print());
    println!("{:?}", h.s.stats);
    let mut miss: Vec<_> = h.missing.iter().collect();
    miss.sort_by(|a, b| b.1.cmp(a.1));
    println!("unresolved adt paths ({}):", miss.len());
    for (p, n) in miss.iter().take(25) {
        println!("  {n:5} {p}");
    }
}
