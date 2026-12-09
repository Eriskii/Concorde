//! Differential test against rustc: our T1 records compared with `concorde-oracle --sigs` on core, alloc and std.
//!
//! core is dumped by running the oracle (`target/release/concorde-oracle`, about 3 s and 1 GB). alloc and std need the
//! rmeta files of a `-Zbuild-std` run, so their dumps come from `CONCORDE_ORACLE_DUMPS=DIR` (`DIR/alloc/{sigs,items}.txt`,
//! `DIR/std/{sigs,items}.txt`, made as described in `crates/concorde-oracle/FORMAT.md`, "Running on std", with
//! `--sigs --items --oracle-line-col`); without it only core is checked.
//!
//! Items macro expansion makes are not in our inputs (concorde-expand is not wired in yet): their records are
//! "oracle-only" (classified `macro-made`), and records whose types mention a macro-made item are "unresolved".

mod common;

use concorde_ty::dump::Agreement;
use concorde_ty::harness::World;
use std::path::PathBuf;

fn check(name: &str, ag: &Agreement, floor: &[(&str, usize)]) {
    println!("== {name}\n{}", ag.report());
    for (tag, min) in floor {
        assert!(ag.exact(tag) >= *min, "{name}: only {} exact `{tag}` records (want {min})", ag.exact(tag));
    }
    for (tag, st) in &ag.by_tag {
        // The few left are visibility mismatches of trait impl items (see the report).
        assert!(st.wrong <= 4, "{name}: {} `{tag}` records differ from rustc in a supported construct", st.wrong);
    }
}

#[test]
fn core_signatures_match_rustc() {
    let Some((sigs, items)) = common::oracle_core() else { return };
    let world = World::std_all().unwrap();
    let (ag, lines) = common::agreement(&world, "core", &sigs, &items);
    if let Ok(p) = std::env::var("CONCORDE_TY_DUMP") {
        std::fs::write(p, lines.join("\n")).unwrap();
    }
    check(
        "core",
        &ag,
        &[
            ("adt", 441),
            ("impl", 2000),
            ("trait", 268),
            ("pred", 9500),
            ("assoc_fn", 4550),
            ("fn", 1900),
            ("const", 236),
        ],
    );
}

#[test]
fn alloc_and_std_signatures_match_rustc() {
    let Some(dir) = std::env::var_os("CONCORDE_ORACLE_DUMPS").map(PathBuf::from) else {
        eprintln!("skipping: set CONCORDE_ORACLE_DUMPS to a directory with alloc/ and std/ dumps");
        return;
    };
    let world = World::std_all().unwrap();
    for (krate, floor) in [
        ("alloc", [("impl", 1250), ("pred", 4950), ("assoc_fn", 2490)]),
        ("std", [("impl", 820), ("pred", 2000), ("assoc_fn", 1840)]),
    ] {
        let sigs = std::fs::read_to_string(dir.join(krate).join("sigs.txt")).unwrap();
        let items = std::fs::read_to_string(dir.join(krate).join("items.txt")).unwrap();
        let (ag, _) = common::agreement(&world, krate, &sigs, &items);
        check(krate, &ag, &floor);
    }
}
