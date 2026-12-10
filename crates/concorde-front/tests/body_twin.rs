//! GPU safety rule 0 for the body resolver: what the kernels give for every body of the std graph (with every body in
//! the arena, `Options::bodies`) equals what the CPU twin (`concorde_resolve::twin`) gives, records and status words,
//! and so does the merge of type paths into the header path table. Run with `--test-threads=1`.

mod common;

use concorde_front::{Options, run};
use concorde_resolve::consts::{bst, pf, slot};
use concorde_resolve::twin;

#[test]
fn body_kernels_equal_the_twin() {
    let mut o = Options::new(common::library_dir());
    o.bodies = true;
    let f = run(&o, std::time::Instant::now()).expect("front");
    let s = &f.staged;
    let arena = s.arena();
    let ta = twin::arena(&arena, s.resolve_input().hygiene);
    let gpu = f.body_paths.as_ref().expect("body paths");
    let leaves = &f.merged.body_leaves;
    assert!(leaves.len() > 50_000, "{} bodies", leaves.len());
    let tw = twin::resolve_bodies(&f.resolved, &ta, leaves, 8);
    eprintln!("{} bodies, {} records, GPU {:?} ms", leaves.len(), gpu.recs.len(), gpu.gpu_ms);
    assert_eq!(tw.count_status, 0);
    assert_eq!(gpu.off, tw.off);
    let differ = gpu.recs.iter().zip(&tw.recs).filter(|(a, b)| a != b).count();
    assert_eq!(differ, 0, "{differ} records differ from the twin's");
    assert_eq!(gpu.recs.len(), tw.recs.len());
    assert_eq!(gpu.status, tw.status);
    assert_eq!(gpu.count(bst::FUEL | bst::OUT | bst::LOCALS), 0);

    // The merge: a fresh header resolution (deterministic) with the twin's merge applied equals the front's table.
    let fresh = concorde_resolve::resolve_headers(&f.ctx, &s.resolve_input()).expect("resolve");
    let np = fresh.n(slot::PATHS);
    // The header kernels' paths equal their CPU twin's with every body in the arena too (the headers of items
    // declared inside bodies are left to the body resolver).
    let cpu = concorde_resolve::cpu::resolve_cpu(&s.resolve_input(), true);
    let gp = fresh.paths();
    let differ = gp.iter().zip(&cpu.paths).filter(|(a, b)| a != b).count();
    assert_eq!((differ, gp.len()), (0, cpu.paths.len()), "header paths differ from the CPU twin's");
    assert_eq!(np, f.resolved.n(slot::PATHS));
    let pnode = &fresh.pnode.as_slice()[..np];
    let (mut pres, mut pflags) = (fresh.pres.as_slice()[..np].to_vec(), fresh.pflags.as_slice()[..np].to_vec());
    let in_body = pflags.iter().filter(|&&x| x & pf::IN_BODY != 0).count();
    twin::merge(&s.head.as_slice()[..s.n_nodes], &tw.recs, pnode, &mut pres, &mut pflags);
    let left = pflags.iter().filter(|&&x| x & pf::IN_BODY != 0).count();
    eprintln!("header paths {np}: {in_body} in bodies, {left} left unresolved by the merge");
    assert!(left < in_body);
    assert!(pres[..] == f.resolved.pres.as_slice()[..np], "merged pres differ");
    assert!(pflags[..] == f.resolved.pflags.as_slice()[..np], "merged pflags differ");
}
