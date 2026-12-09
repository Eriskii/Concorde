//! `concorde-resolve` on the integrated arena against `concorde-oracle --resolve` (the comparison of concorde-resolve's own
//! `tests/oracle.rs`, but the corpus is what `concorde-front` made: load, expansion, splice). Needs `CONCORDE_ORACLE_DUMPS`.
//! Items macros make are in the arena now, so records that were "excused (macro-made)" must match or miss.
//! Run with `--test-threads=1`.

mod common;

use concorde_resolve::harness::oracle::{Compare, OracleDump, shown};

fn check(krate: &str, floor_names: usize, floor_paths: usize, max_wrong_paths: usize) {
    let Some(dir) = common::dumps() else { return };
    let w = common::world();
    let dump = OracleDump::parse(&common::read(&dir, krate, "resolve"));
    let k = common::crate_index(w, krate);
    let cmp = Compare { corpus: &w.corpus, r: &w.resolved, ctx: &w.ctx, krate: k };
    let strip = common::strip();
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
    assert!(paths.wrong.len() <= max_wrong_paths, "{krate}: header paths differ from rustc");
    assert!(names.matched >= floor_names, "{krate}: only {} names matched", names.matched);
    assert!(paths.matched >= floor_paths, "{krate}: only {} paths matched", paths.matched);
}

#[test]
fn core_matches_rustc() {
    check("core", 102_400, 61_500, 0);
}

#[test]
fn alloc_matches_rustc() {
    check("alloc", 1_743, 16_483, 0);
}

#[test]
fn std_matches_rustc() {
    // Two paths of libc (`stat64` through a glob of macro-made `struct stat` and the extern block's `fn stat`).
    check("std", 5_240, 12_500, 2);
}
