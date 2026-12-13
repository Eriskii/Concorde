//! Resolve, the header pass and collect as one chain of command buffers, with every body's paths queued behind
//! (`chain.rs`, `Options::defer_body_paths`): on the std graph with every body in the arena, the resolver's outputs, the
//! merged header path table, collect's types and node tables and every body's records equal those of the stages run
//! one after the other, each waited for (`resolve_headers`, `resolve_body_heads`, `lower_headers`, `resolve_bodies`).
//! The chain's body paths are split between the CPU twin (the largest bodies, beside collect) and the GPU
//! (`concorde_resolve::chained::BodySplit`), the stages' are all on the GPU. Run with `--test-threads=1`.

mod common;

use concorde_front::{Options, run};
use concorde_resolve::consts::slot;

#[test]
fn the_chain_equals_the_stages_one_by_one() {
    let mut o = Options::new(common::library_dir());
    o.bodies = true;
    o.defer_body_paths = true;
    let mut f = run(&o, std::time::Instant::now()).expect("front");
    let s = &f.staged;
    let (arena, rin) = (s.arena(), s.resolve_input());
    let leaves = &f.merged.body_leaves;
    let pending = f.body_paths_pending.take().expect("body paths started in the chain");
    let chained = pending.finish(&f.resolved, &arena, rin.hygiene, leaves).unwrap();

    let r = concorde_resolve::resolve_headers(&f.ctx, &rin).expect("resolve");
    r.resolve_body_heads(&f.ctx, &arena, rin.hygiene, &s.node_flags, leaves).expect("header pass");
    let l = concorde_ty::lower_headers(&f.ctx, &s.ty_input(&r)).expect("collect");
    let b = r.resolve_bodies(&f.ctx, &arena, rin.hygiene, leaves, false).expect("body paths");

    let c = &f.resolved;
    let defs = |r: &concorde_resolve::Resolved| -> Vec<[u32; 10]> {
        r.defs()
            .iter()
            .map(|d| [d.id, d.node, d.kind, d.attrs, d.name, d.parent, d.module, d.cidx, d.krate, d.vis])
            .collect()
    };
    assert!(defs(c) == defs(&r), "defs");
    assert!(c.entries() == r.entries(), "name table entries");
    assert!(c.paths() == r.paths(), "header path table (the header pass merged)");
    for k in [slot::DEFS, slot::PATHS, slot::IMPORTS, slot::ENTRIES] {
        assert_eq!(c.n(k), r.n(k), "count slot {k}");
    }
    let (cv, rv) = (f.lowered.interner.view(), l.interner.view());
    assert_eq!(cv.n_types, rv.n_types, "types");
    assert!(cv.ents[..cv.n_types] == rv.ents[..rv.n_types], "interned types");
    let pw = l.interner.pool_words();
    assert_eq!(f.lowered.interner.pool_words(), pw);
    assert!(cv.pool[..pw] == rv.pool[..pw], "interned lists");
    let n = s.n_nodes;
    assert!(f.lowered.wpos.as_slice()[..n] == l.wpos.as_slice()[..n], "collect's wpos");
    assert!(f.lowered.ginfo.as_slice()[..n] == l.ginfo.as_slice()[..n], "collect's ginfo");
    assert!(f.lowered.abits.as_slice()[..n] == l.abits.as_slice()[..n], "collect's abits");
    eprintln!("body paths: {} records, chained {:?} ms GPU, alone {:?} ms GPU", b.recs.len(), chained.gpu_ms, b.gpu_ms);
    assert_eq!(chained.bodies, b.bodies);
    assert_eq!(chained.off, b.off, "record offsets");
    assert_eq!(chained.status, b.status, "status words");
    assert!(chained.recs == b.recs, "body records");
}
