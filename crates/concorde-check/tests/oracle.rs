//! T4 against `concorde-oracle --typeck` on bodies of core. Needs `CONCORDE_CHECK_ORACLE`, a directory with `typeck.txt` and
//! `items.txt` of core (`concorde-oracle --typeck --items --oracle-line-col --oracle-out DIR ... core/src/lib.rs`, see
//! `crates/concorde-oracle/FORMAT.md`). Uses the GPU front half once: run with `--test-threads=1`.

use concorde_check::{compare::Report, exec, oracle, prep};
use concorde_front::{Options, run};
use std::time::Instant;

#[test]
fn core_bodies_match_the_oracle() {
    let Some(dir) = std::env::var_os("CONCORDE_CHECK_ORACLE").map(std::path::PathBuf::from) else {
        eprintln!("skipping: set CONCORDE_CHECK_ORACLE to a directory with core's typeck.txt and items.txt");
        return;
    };
    std::thread::Builder::new().stack_size(512 << 20).spawn(move || body(dir)).unwrap().join().unwrap();
}

fn body(dir: std::path::PathBuf) {
    let out = std::process::Command::new("rustc").args(["--print", "sysroot"]).output().expect("rustc");
    let sysroot = String::from_utf8(out.stdout).unwrap().trim().to_string();
    let strip = format!("{sysroot}/lib/rustlib/src/rust/");
    let typeck = std::fs::read_to_string(dir.join("typeck.txt")).unwrap();
    let items = std::fs::read_to_string(dir.join("items.txt")).unwrap().replace("library/core/src/../../", "library/");
    let mut sel = oracle::select(&typeck, 100);
    sel.retain(|x| !x.0.starts_with("core::core_arch::") && !x.0.starts_with("core::simd::"));
    sel.sort();
    let step = (sel.len() / 1500).max(1);
    let want: Vec<String> = sel.iter().step_by(step).take(1500).map(|x| x.0.clone()).collect();
    let mut opts = Options::new(format!("{sysroot}/lib/rustlib/src/rust/library"));
    opts.lazy = false;
    opts.bodies = true;
    let mut world = run(&opts, Instant::now()).expect("front").into_world().expect("world");
    let p = prep::prepare(&mut world, &[("core", items, strip.clone())], &[strip], &want).expect("prepare");
    drop(world);
    let r = exec::run(&p.facts, &p.sworld, &p.tcx, &p.bodies, 4, 4000, 64);
    let ob = oracle::parse(&typeck, &p.body_paths.iter().cloned().collect());
    let mut rep = Report::default();
    for (i, b) in p.bodies.iter().enumerate() {
        if let Some(o) = ob.get(&p.body_paths[i]) {
            rep.body(&p.body_paths[i], b, &p.file_of, &r.results[i], o);
        }
    }
    println!("{}", rep.print());
    assert!(rep.bodies_compared >= 200, "only {} bodies compared", rep.bodies_compared);
    let (exact, bad): (usize, usize) = rep.by_kind.values().fold((0, 0), |a, v| (a.0 + v[0], a.1 + v[1]));
    assert!(exact * 100 >= (exact + bad) * 93, "fidelity fell below 93%: {exact} exact, {bad} wrong");
    // Closure kinds and captures (rustc 2021 disjoint captures) against the oracle's `closure` / `capture` records.
    let c = rep.cl;
    assert!(c[0] < 20 || (c[1] * 100 >= c[0] * 90 && c[2] * 100 >= c[0] * 85), "closure fidelity fell: {c:?}");
    assert!(!r.stats.budget_overflow, "a round or unification budget overflowed");
}
