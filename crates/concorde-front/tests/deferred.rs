//! `Options::defer_body_paths`: the front leaves every body's paths to the caller, and `World::body_paths` (the
//! arena moved into the `Corpus`, the hygiene columns kept aside) gives the records the front's own pass gives, while
//! collect's header path table holds the header pass's records. Run with `--test-threads=1`.

mod common;

use concorde_front::{Options, run};
use concorde_resolve::consts::{pf, slot};

#[test]
fn deferred_body_paths_equal_the_front_pass() {
    let mut o = Options::new(common::library_dir());
    o.bodies = true;
    o.defer_body_paths = true;
    let f = run(&o, std::time::Instant::now()).expect("front");
    assert!(f.body_paths.is_none() && f.body_paths_deferred);
    let leaves = f.merged.body_leaves.clone();
    let flags = f.staged.node_flags.as_slice()[..f.staged.n_nodes].to_vec();
    let w = f.into_world().expect("world");
    assert!(w.bodies.is_none());
    let got = w.body_paths().expect("body paths").expect("deferred records");
    assert_eq!(got.bodies, leaves);
    // The front's own pass (equal to the twin: `tests/body_twin.rs`).
    let tw = {
        let o = Options { defer_body_paths: false, ..o.clone() };
        let f = run(&o, std::time::Instant::now()).expect("front");
        f.body_paths.expect("records of the front's pass")
    };
    assert_eq!(got.off, tw.off);
    assert_eq!(got.status, tw.status);
    let differ = got.recs.iter().zip(&tw.recs).filter(|(a, b)| a != b).count();
    assert_eq!((got.recs.len(), differ), (tw.recs.len(), 0), "deferred records against the front's");
    // Without the full pass's merge, only type paths of item-free body subtrees are left `IN_BODY`.
    let np = w.resolved.n(slot::PATHS);
    let (pnode, pflags) = (&w.resolved.pnode.as_slice()[..np], &w.resolved.pflags.as_slice()[..np]);
    let left = (0..np).filter(|&p| pflags[p] & pf::IN_BODY != 0 && flags[pnode[p] as usize] & 1 == 0).count();
    assert_eq!(left, 0, "header paths collect sees left IN_BODY");
}
