//! The layout algorithm against rustc on rustc's own field types (the oracle's `layout` records, see
//! `crates/concorde-oracle/layout.sh`): no GPU, no front end. Every record of every dump found under
//! `target/oracle/layout/` is recomputed and compared field group by field group.

use concorde_layout::LayoutCx;
use concorde_layout::compare::Report;
use concorde_layout::fed::{FedCx, parse_records};
use concorde_layout::print::layout_fields;
use std::path::PathBuf;

fn dumps() -> Vec<(String, String)> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/oracle/layout");
    let mut v = Vec::new();
    if let Ok(rd) = std::fs::read_dir(&dir) {
        for e in rd.flatten() {
            if let Ok(t) = std::fs::read_to_string(e.path().join("layout.txt")) {
                v.push((e.file_name().to_string_lossy().to_string(), t));
            }
        }
    }
    v.sort();
    v
}

#[test]
fn fed_matches_rustc() {
    let all = dumps();
    if all.is_empty() {
        eprintln!("skipping: no dumps (crates/concorde-oracle/layout.sh)");
        return;
    }
    let mut total = Report::default();
    let (mut n_layouts, mut secs) = (0usize, 0f64);
    let mut worst = Report::default();
    for (name, text) in &all {
        let recs = parse_records(text);
        let mut cx = LayoutCx::new(FedCx::new(&recs));
        let mut keys: Vec<&String> = recs.keys().collect();
        keys.sort();
        let mut rep = Report::default();
        let t0 = std::time::Instant::now();
        for k in keys.iter().copied() {
            if !k.starts_with("{pattern ") {
                let t = cx.tcx.ty(k);
                let _ = cx.layout_of(t);
            }
        }
        secs += t0.elapsed().as_secs_f64();
        n_layouts += cx.cache_len();
        cx.clear_cache();
        for k in keys {
            // A bare pattern type has no range in its key; its layout is exercised through the ADTs that hold it.
            if k.starts_with("{pattern ") {
                continue;
            }
            let t = cx.tcx.ty(k);
            match cx.layout_of(t) {
                Ok(l) => {
                    rep.ok(k, &layout_fields(&l), &recs[k]);
                    total.ok(k, &layout_fields(&l), &recs[k]);
                }
                Err(e) => {
                    rep.blocked(k, &e.to_string());
                    total.blocked(k, &e.to_string());
                }
            }
        }
        if rep.exact != rep.total {
            worst.total += 1;
        }
        rep.print(name);
    }
    total.print("all dumps");
    println!(
        "fed mode: {n_layouts} layouts (text parsing included) in {:.1} ms = {:.0} layouts/s",
        secs * 1e3,
        n_layouts as f64 / secs
    );
    assert_eq!(total.exact, total.total, "layouts differ from rustc's");
    // Only SVE scalable vectors are out of scope.
    assert!(total.blocked.keys().all(|k| k.contains("scalable vector")), "{:?}", total.blocked.keys());
}
