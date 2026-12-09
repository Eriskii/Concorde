//! Which items rustc has after expansion (`concorde-oracle --items`) does our arena have? Compared by def path for
//! everything with a name, and by count for impls (their `{impl#N}` numbers are compared by `oracle_solver`). Run
//! once on the integrated path and once on the old per-stage harness (no expansion), so the gain is visible.
//! Needs `CONCORDE_ORACLE_DUMPS`. Run with `--test-threads=1`.

mod common;

use concorde_resolve::consts::dk;
use concorde_ty::dump::Dump;
use std::collections::HashSet;

#[derive(Default, Debug)]
struct Counts {
    oracle: usize,
    oracle_macro_made: usize,
    found: usize,
    found_macro_made: usize,
    impls_oracle: usize,
    impls_ours: usize,
    ours_named: usize,
}

const NAMED: &[&str] = &[
    "mod",
    "struct",
    "union",
    "enum",
    "variant",
    "trait",
    "ty_alias",
    "foreign_ty",
    "trait_alias",
    "assoc_ty",
    "fn",
    "const",
    "static",
    "static_mut",
    "assoc_fn",
    "assoc_const",
    "field",
];

fn count(d: &Dump<'_>, krate: u32, items: &str) -> Counts {
    let mut ours: HashSet<String> = HashSet::new();
    let mut c = Counts::default();
    for def in &d.defs {
        if def.krate != krate || def.node == u32::MAX {
            continue;
        }
        match def.kind {
            dk::IMPL => c.impls_ours += 1,
            dk::TY_PARAM | dk::CONST_PARAM | dk::FOREIGN_MOD | dk::MACRO | dk::EXTERN_CRATE => {}
            _ => {
                ours.insert(d.path(def.id));
            }
        }
    }
    c.ours_named = ours.len();
    for line in items.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() < 3 || f[0] != "def" {
            continue;
        }
        let field =
            |n: &str| f[2..].iter().find_map(|p| p.strip_prefix(n).and_then(|r| r.strip_prefix('='))).unwrap_or("");
        let (kind, made) = (field("kind"), field("expn") != "-");
        if kind.starts_with("impl") {
            c.impls_oracle += 1;
        } else if NAMED.contains(&kind) && !f[1].contains('{') {
            c.oracle += 1;
            c.oracle_macro_made += made as usize;
            if ours.contains(f[1]) {
                c.found += 1;
                c.found_macro_made += made as usize;
            }
        }
    }
    c
}

fn show(label: &str, krate: &str, c: &Counts) {
    println!(
        "{label:7} {krate:6} oracle named items {:6} (macro-made {:6}); found by path {:6} ({:.2}%), of the macro-made {:6} ({:.2}%); \
         impls oracle {:5} ours {:5}; our named defs {}",
        c.oracle,
        c.oracle_macro_made,
        c.found,
        100.0 * c.found as f64 / c.oracle.max(1) as f64,
        c.found_macro_made,
        100.0 * c.found_macro_made as f64 / c.oracle_macro_made.max(1) as f64,
        c.impls_oracle,
        c.impls_ours,
        c.ours_named
    );
}

#[test]
fn items_before_and_after() {
    let Some(dir) = common::dumps() else { return };
    let w = common::world();
    let old = concorde_ty::harness::World::std_all().unwrap();
    let old_l = old.lower().unwrap();
    let old_d = Dump::new(&old.corpus, &old.r, &old_l, Default::default());
    let new_d = Dump::new(&w.corpus, &w.resolved, &w.lowered, Default::default());
    for krate in ["core", "alloc", "std"] {
        let items = common::read(&dir, krate, "items");
        let ko = old.corpus.specs.iter().position(|c| c.name == krate).unwrap() as u32;
        let kn = common::crate_index(w, krate) as u32;
        show("before", krate, &count(&old_d, ko, &items));
        show("after", krate, &count(&new_d, kn, &items));
    }
}
