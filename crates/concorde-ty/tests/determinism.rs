//! Same input, same output, byte for byte: every table of the lowering, the predicates and the impl index, across
//! repeated runs on one context and across contexts.

use concorde_ty::Lowered;
use concorde_ty::harness::World;

/// Everything the stages produce, as plain vectors.
fn snapshot(l: &Lowered) -> Vec<(&'static str, Vec<u8>)> {
    fn bytes<T: Copy>(s: &[T]) -> Vec<u8> {
        unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)).to_vec() }
    }
    let it = &l.interner;
    let (nty, npool) = (it.n_types(), it.pool_words());
    let (nw, nrows) = (l.nw(), l.crows.as_slice()[0] as usize);
    let ix = &l.index;
    let (ni, nt, nh) =
        (ix.n_impls.as_slice()[0] as usize, ix.n_trait.as_slice()[0] as usize, ix.n_inherent.as_slice()[0] as usize);
    vec![
        ("types", bytes(&it.ents.as_slice()[..nty])),
        ("pool", bytes(&it.pool.as_slice()[..npool])),
        ("out", bytes(&l.out.as_slice()[..nw])),
        ("pout", bytes(l.pout.as_slice())),
        ("gident", bytes(l.gident.as_slice())),
        ("pred rows", bytes(&l.prow0.as_slice()[..nrows])),
        ("impl records", bytes(&ix.irec0.as_slice()[..ni])),
        ("trait keys", bytes(&ix.tkeys.as_slice()[..nt])),
        ("trait vals", bytes(&ix.tvals.as_slice()[..nt])),
        ("inherent keys", bytes(&ix.hkeys.as_slice()[..nh])),
        ("inherent vals", bytes(&ix.hvals.as_slice()[..nh])),
        ("spec parents", bytes(&ix.spec_parent.as_slice()[..ni])),
        ("abits", bytes(l.abits.as_slice())),
    ]
}

#[test]
fn identical_across_runs_and_contexts() {
    let w = World::std_all().unwrap();
    let base = snapshot(&w.lower().unwrap());
    for run in 0..4 {
        let again = snapshot(&w.lower().unwrap());
        for (a, b) in base.iter().zip(&again) {
            assert!(a.1 == b.1, "{} differs in run {run}", a.0);
        }
    }
    // A second context (separate device state, shader caches, buffers).
    let w2 = World::std_all().unwrap();
    let other = snapshot(&w2.lower().unwrap());
    for (a, b) in base.iter().zip(&other) {
        assert!(a.1 == b.1, "{} differs across contexts", a.0);
    }
    println!("{}", base.iter().map(|(n, b)| format!("{n}: {} bytes", b.len())).collect::<Vec<_>>().join(", "));
}
