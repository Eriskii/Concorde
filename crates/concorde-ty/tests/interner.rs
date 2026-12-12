//! The interner alone: dedupe, ids by request position, lists, rounds, determinism.

use concorde_gpu::MetalContext;
use concorde_ty::consts::{EMPTY_LIST, tk, ty};
use concorde_ty::{Caps, Interner};

fn setup() -> (MetalContext, Interner) {
    let mut ctx = MetalContext::empty().unwrap();
    concorde_ty::register(&mut ctx).unwrap();
    let it = Interner::new(&ctx, Caps { types: 1 << 14, pool_words: 1 << 16 }).unwrap();
    let b = ctx.begin_batch().unwrap();
    it.begin_buffer(&ctx, &b);
    it.encode_init(&ctx, &b).unwrap();
    b.commit_and_wait().unwrap();
    (ctx, it)
}

#[test]
fn preseeded_ids_are_constants() {
    let (_ctx, it) = setup();
    let v = it.view();
    assert_eq!(it.n_types(), ty::N_PRESEEDED as usize);
    assert_eq!(v.ty(ty::BOOL).kind, tk::BOOL);
    assert_eq!(v.ty(ty::INT0 + 2).kind, tk::INT);
    assert_eq!(v.ty(ty::INT0 + 2).a, 2);
    assert_eq!(v.ty(ty::UINT0 + 5).a, 5);
    assert_eq!(v.ty(ty::FLOAT0 + 3).kind, tk::FLOAT);
    assert_eq!(v.ty(ty::ERROR).kind, tk::ERROR);
    assert_eq!(v.ty(ty::UNIT).kind, tk::TUPLE);
    assert_eq!(v.ty(ty::UNIT).a, EMPTY_LIST);
}

fn run_round(ctx: &MetalContext, it: &Interner, reqs: &[[u32; 4]]) -> Vec<u32> {
    let req = ctx.upload_slice(reqs).unwrap();
    let res = ctx.alloc_zeroed::<u32>(reqs.len()).unwrap();
    let b = ctx.begin_batch().unwrap();
    it.begin_buffer(ctx, &b);
    it.encode_types(ctx, &b, &req, &res, reqs.len()).unwrap();
    b.commit_and_wait().unwrap();
    assert_eq!(it.status(), 0);
    res.as_slice().to_vec()
}

#[test]
fn types_dedupe_and_rank_by_position() {
    let (ctx, it) = setup();
    let r = |a, b| [tk::REF, a, b, 0];
    // positions: 0 none, 1 &bool, 2 &char, 3 &bool again, 4 &str, 5 &char again
    let reqs = [[0; 4], r(ty::BOOL, 0), r(ty::CHAR, 0), r(ty::BOOL, 0), r(ty::STR, 0), r(ty::CHAR, 0)];
    let ids = run_round(&ctx, &it, &reqs);
    let base = ty::N_PRESEEDED;
    assert_eq!(ids, vec![0, base, base + 1, base, base + 2, base + 1]);
    // A later round finds the old entries and numbers only the new ones.
    let ids = run_round(&ctx, &it, &[r(ty::STR, 0), r(ty::NEVER, 0), r(ty::CHAR, 0)]);
    assert_eq!(ids, vec![base + 2, base + 3, base + 1]);
    assert_eq!(it.n_types(), base as usize + 4);
}

#[test]
fn lists_dedupe_and_share_the_pool() {
    let (ctx, it) = setup();
    let lsc = ctx.upload_slice(&[1u32, 2, 3, 1, 2, 3, 7, 1, 2]).unwrap();
    // 0: [1,2,3]  1: [1,2,3] (same content, other offset)  2: [7]  3: [1,2]  4: empty  5: none
    let lreq = ctx.upload_slice(&[[0u32, 3], [3, 3], [6, 1], [7, 2], [0, 0], [0, u32::MAX]]).unwrap();
    let res = ctx.alloc_zeroed::<u32>(6).unwrap();
    let b = ctx.begin_batch().unwrap();
    it.begin_buffer(&ctx, &b);
    it.encode_lists(&ctx, &b, &lsc, &lreq, &res, 6usize).unwrap();
    b.commit_and_wait().unwrap();
    let r = res.as_slice().to_vec();
    assert_eq!(r[0], r[1]);
    assert_eq!(r[4], EMPTY_LIST);
    assert_eq!(r[5], 0);
    let v = it.view();
    assert_eq!(v.list(r[0]), &[1, 2, 3]);
    assert_eq!(v.list(r[2]), &[7]);
    assert_eq!(v.list(r[3]), &[1, 2]);
    // ids are pool offsets in request order: header at 1, elements at 2..5; then [7]; then [1, 2].
    assert_eq!((r[0], r[2], r[3]), (2, 6, 8));
}

#[test]
fn many_requests_are_deterministic_across_runs() {
    let reqs: Vec<[u32; 4]> = (0..50_000u32)
        .map(|i| {
            let k = (i.wrapping_mul(2654435761) >> 7) % 3000;
            [tk::ADT, k, k % 17, 0]
        })
        .collect();
    let mut first: Option<Vec<u32>> = None;
    for _ in 0..4 {
        let (ctx, it) = setup();
        let ids = run_round(&ctx, &it, &reqs);
        // Ids are assigned in order of first occurrence.
        let mut seen = std::collections::HashMap::new();
        for (i, r) in reqs.iter().enumerate() {
            let next = ty::N_PRESEEDED + seen.len() as u32;
            let want = *seen.entry((r[1], r[2])).or_insert(next);
            assert_eq!(ids[i], want, "position {i}");
        }
        match &first {
            None => first = Some(ids),
            Some(f) => assert_eq!(f, &ids),
        }
    }
}
