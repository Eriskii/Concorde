//! `concorde-ty` T1 records of the integrated arena against `concorde-oracle --sigs` (the comparison of concorde-ty's own
//! `tests/oracle.rs`). Needs `CONCORDE_ORACLE_DUMPS`. Items macros make are lowered like any other now: what used to be
//! "oracle-only (macro-made)" or "unresolved (mentions a macro-made item)" must be `exact`. Run with `--test-threads=1`.

mod common;

use concorde_ty::dump::{Agreement, Dump, OracleItems, compare, parse_records};

/// Our records of crate `krate` compared with the oracle's `sigs` and `items` text.
fn agreement(krate: &str, sigs: &str, items: &str) -> Agreement {
    let w = common::world();
    let (dump, _) = common::dump_with_items(w, &[(krate, items.to_string())]);
    let mut dump: Dump = dump;
    dump.strict_join = true;
    let k = common::crate_index(w, krate) as u32;
    let ours: Vec<_> = dump
        .records()
        .into_iter()
        .chain(dump.pred_records())
        .filter(|r| dump.defs[r.def as usize].krate == k)
        .collect();
    let oitems = OracleItems::parse(items);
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
    compare(&ours, &parse_records(sigs), &classify, 6)
}

fn check(krate: &str, total_exact: usize, floor: &[(&str, usize)]) {
    let Some(dir) = common::dumps() else { return };
    let ag = agreement(krate, &common::read(&dir, krate, "sigs"), &common::read(&dir, krate, "items"));
    println!("== {krate}\n{}", ag.report());
    let exact: usize = ag.by_tag.keys().map(|t| ag.exact(t)).sum();
    assert!(exact >= total_exact, "{krate}: only {exact} exact records (want {total_exact})");
    for (tag, min) in floor {
        assert!(ag.exact(tag) >= *min, "{krate}: only {} exact `{tag}` records (want {min})", ag.exact(tag));
    }
    for (tag, st) in &ag.by_tag {
        assert!(st.wrong <= 4, "{krate}: {} `{tag}` records differ from rustc in a supported construct", st.wrong);
    }
}

#[test]
fn core_signatures_match_rustc() {
    check(
        "core",
        33_300,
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
fn alloc_signatures_match_rustc() {
    check("alloc", 9_650, &[("impl", 1250), ("pred", 4950), ("assoc_fn", 2490)]);
}

#[test]
fn std_signatures_match_rustc() {
    check("std", 7_800, &[("impl", 820), ("pred", 2000), ("assoc_fn", 1840)]);
}
