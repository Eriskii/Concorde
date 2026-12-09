//! Substitution and normalization goals on a std world.

mod solve;

use concorde_ty::consts::{tk, ty};
use concorde_ty::solve::host::TyMaker;
use concorde_ty::solve::{Solver, consts::layout, subst_list_goal, subst_ty_goal};

#[test]
fn substitution_builds_the_expected_types() {
    let w = solve::std_world();
    let l = w.lower().unwrap();
    let ctx = &w.stack.ctx;
    let names = solve::Fixture::paths(&w, &l);
    let option = solve::def(&names, "core::option::Option");
    let mut m = TyMaker::new(ctx, &l);
    let (p0, p1) = (m.param(0, 0).unwrap(), m.param(1, 0).unwrap());
    let sl = m.slice(p1).unwrap();
    let r = m.reference(sl, false).unwrap();
    let ar = m.array(p0, 4).unwrap();
    let tup = m.tuple(&[p0, r, ar]).unwrap();
    let skel = m.adt(option, &[tup]).unwrap();
    let (i32_, u8_) = (ty::INT0 + 2, ty::UINT0);
    let args = m.list(&[i32_, u8_]).unwrap();
    let want = {
        let sl = m.slice(u8_).unwrap();
        let r = m.reference(sl, false).unwrap();
        let ar = m.array(i32_, 4).unwrap();
        let tup = m.tuple(&[i32_, r, ar]).unwrap();
        m.adt(option, &[tup]).unwrap()
    };
    let list_skel = m.list(&[p1, skel, p0]).unwrap();
    let want_list = m.list(&[u8_, want, i32_]).unwrap();
    let mut s = Solver::new(ctx, &w.input(), &l).unwrap();
    let ans = s
        .answers(ctx, &[subst_ty_goal(skel, args), subst_ty_goal(p1, args), subst_list_goal(list_skel, args, layout::PLAIN)])
        .unwrap();
    println!("{ans:?}\n{:?}", s.stats);
    assert!(ans[0].ok() && ans[0].words[0] == want, "{:?} want {want}", ans[0]);
    assert_eq!(ans[1].words[0], u8_);
    assert!(ans[2].ok() && ans[2].words[0] == want_list);
    // Cached: the same goals again create nothing.
    let n0 = s.n_goals();
    let again = s.answers(ctx, &[subst_ty_goal(skel, args)]).unwrap();
    assert_eq!(again[0], ans[0]);
    assert_eq!(s.n_goals(), n0);
    let _ = tk::ADT;
}
