//! GPU safety rule 0 for the type stage's instances (`concorde-ty/shaders/inst.metal`): on the whole std graph with
//! every body in the arena (`Options::bodies`, as the driver runs it), the tables the kernels append (W records, kids,
//! environments, `winst`) equal what the CPU twin `concorde_ty::inst` appends to the same static tables, and the
//! twin's per-site maxima are far below the fuel budgets. Run with `--test-threads=1`.

mod common;

use concorde_front::{Options, run};
use concorde_ty::fuel::{Class, SITES, site};

#[test]
fn instance_kernels_equal_the_twin() {
    let mut o = Options::new(common::library_dir());
    o.bodies = true;
    let f = run(&o, std::time::Instant::now()).expect("front");
    let (s, l, r) = (&f.staged, &f.lowered, &f.resolved);
    let (head, size) = (&s.head.as_slice()[..s.n_nodes], &s.size.as_slice()[..s.n_nodes]);
    let parent = &s.parent.as_slice()[..s.n_nodes];
    let (steps, t) = concorde_ty::inst::compare(l, head, size, parent, r.pres.as_slice(), r.d0.as_slice()).unwrap();
    let cw = t.cw as usize;
    let uses = t.winst[..cw].iter().filter(|x| x[0] != u32::MAX || x[1] != u32::MAX).count();
    let dflt = t.winst[..cw].iter().filter(|x| x[1] != u32::MAX).count();
    eprintln!("W nodes: {} static, {cw} with instances ({uses} use sites, {dflt} with default instances)", {
        l.inst_st.as_slice()[0][0]
    });
    assert!(dflt >= 100, "gimli's `Offset = <R as Reader>::Offset` uses have default instances");
    for name in ["INST_BODY", "INST_BIN", "INST_COPY", "INST_KIDS", "INST_PARAMS", "INST_SCAN"] {
        let class = SITES[site(name)].1;
        eprintln!("  {name:<12} max {:>6} budget {:>6} ({class:?})", steps.at(name), class.budget());
        // A binary search's budget is its depth over 32 bits (33 steps), not a multiple of a measurement.
        let ok = if class == Class::Bin { steps.at(name) <= 33 } else { steps.at(name) * 16 <= class.budget() };
        assert!(ok, "{name}: the measured maximum is too close to the budget");
    }
}
