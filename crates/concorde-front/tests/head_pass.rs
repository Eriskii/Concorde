//! The body resolver's header pass (`res_head_paths`, twin `concorde_resolve::twin::head_paths`), which runs before
//! collect so that collect does not wait for every body's paths: on the std graph with every body in the arena, its
//! records are the full pass's records of the same nodes, it covers every type path and trait bound collect sees (not
//! in an item-free body subtree), its merge into the header path table equals the full pass's there, and (GPU safety
//! rule 0) the kernels' records equal the twin's. Run with `--test-threads=1`.

mod common;

use concorde_front::{Options, run};
use concorde_resolve::consts::{pf, slot};
use concorde_resolve::twin;
use concorde_syntax::ast as k;
use std::collections::HashMap;

#[test]
fn header_pass_equals_the_full_pass_where_collect_looks() {
    let mut o = Options::new(common::library_dir());
    o.bodies = true;
    let f = run(&o, std::time::Instant::now()).expect("front");
    let s = &f.staged;
    let arena = s.arena();
    let ta = twin::arena(&arena, s.resolve_input().hygiene);
    let flags = &s.node_flags.as_slice()[..s.n_nodes];
    let head = &s.head.as_slice()[..s.n_nodes];
    let leaves = &f.merged.body_leaves;
    let full = f.body_paths.as_ref().expect("body paths");
    let hp = twin::resolve_heads(&f.resolved, &ta, flags, leaves, 8);
    assert_eq!(hp.count_status, 0);
    // Its status bits are the full pass's (a glob chain deeper than the lookup's stack, `DEPTH`, on fewer bodies).
    let extra = hp.status.iter().zip(&full.status).filter(|(h, f)| *h & !*f != 0).count();
    assert_eq!(extra, 0, "{extra} bodies have status bits in the header pass the full pass has not");
    let walk = hp.meters.iter().map(|m| m.max[twin::class::WALK]).max().unwrap_or(0);
    let total = hp.meters.iter().map(|m| m.total).max().unwrap_or(0);
    eprintln!(
        "header pass: {} records (full pass {}), longest walk {walk}, most steps {total}",
        hp.recs.len(),
        full.recs.len()
    );

    // Every header record is the full pass's record of its node.
    let by_node: HashMap<u32, [u32; 3]> = full.recs.iter().map(|r| (r[0], *r)).collect();
    let differ = hp.recs.iter().filter(|r| by_node.get(&r[0]) != Some(*r)).count();
    assert_eq!(differ, 0, "{differ} header records differ from the full pass's");
    // Every full record of a type path or trait bound outside item-free subtrees has a header record.
    let mine: std::collections::HashSet<u32> = hp.recs.iter().map(|r| r[0]).collect();
    let want = full.recs.iter().filter(|r| {
        let x = head[r[0] as usize] & 0xFFFF;
        (x == k::TY_PATH as u32 || x == k::TRAIT_BOUND as u32) && flags[r[0] as usize] & 1 == 0
    });
    let missing = want.filter(|r| !mine.contains(&r[0])).count();
    assert_eq!(missing, 0, "{missing} type paths collect sees have no header record");

    // The merges agree on every header path collect sees.
    let fresh = concorde_resolve::resolve_headers(&f.ctx, &s.resolve_input()).expect("resolve");
    let np = fresh.n(slot::PATHS);
    let pnode = &fresh.pnode.as_slice()[..np];
    let (mut pres, mut pflags) = (fresh.pres.as_slice()[..np].to_vec(), fresh.pflags.as_slice()[..np].to_vec());
    twin::merge(head, &hp.recs, pnode, &mut pres, &mut pflags);
    let (gres, gflags) = (&f.resolved.pres.as_slice()[..np], &f.resolved.pflags.as_slice()[..np]);
    let mut seen = 0;
    for p in 0..np {
        if flags[pnode[p] as usize] & 1 != 0 {
            continue;
        }
        seen += 1;
        assert_eq!((pres[p], pflags[p]), (gres[p], gflags[p]), "header path {p} (node {})", pnode[p]);
    }
    let left = pflags.iter().zip(pnode).filter(|(x, n)| *x & pf::IN_BODY != 0 && flags[**n as usize] & 1 == 0).count();
    eprintln!("header paths collect sees: {seen}, left IN_BODY after the header merge: {left}");
    assert_eq!(left, 0);

    // GPU safety rule 0: the kernels (`res_head_count`, `res_head_paths`, then `res_body_merge`) give the twin's
    // records, offsets and status words, and their merge into a fresh header path table is the twin's.
    let g = fresh
        .resolve_body_heads(&f.ctx, &arena, s.resolve_input().hygiene, &s.node_flags, leaves)
        .expect("header pass on the GPU");
    eprintln!("header pass on the GPU: {} records, {:?} ms GPU, {:.1} ms wall", g.recs.len(), g.gpu_ms, g.wall_ms);
    assert_eq!(g.off, hp.off, "record offsets");
    assert_eq!(g.status, hp.status, "status words");
    let differ = g.recs.iter().zip(&hp.recs).filter(|(a, b)| a != b).count();
    assert_eq!((g.recs.len(), differ), (hp.recs.len(), 0), "GPU records against the twin's");
    assert_eq!(&fresh.pres.as_slice()[..np], &pres[..], "merged pres");
    assert_eq!(&fresh.pflags.as_slice()[..np], &pflags[..], "merged pflags");
}
