use super::xform_head_may_match;
use crate::test_util::base_tcx;
use concorde_ty::consts::{tk, ty};
use concorde_ty::solve_cpu::unify::{UState, unify_args};

#[test]
fn xform_head_prefilter_never_rejects_unifiable_pair() {
    let mut tcx = base_tcx();
    let u8_ty = ty::UINT0;
    let u32_ty = ty::UINT0 + 2;
    let i32_ty = ty::INT0 + 2;
    let p0 = tcx.mk(tk::PARAM, 0, 0);
    let inf0 = tcx.infer(0, 0);
    let inf_int = tcx.infer(1, 1);
    let ref_u8 = tcx.mk(tk::REF, u8_ty, 0);
    let ref_mut_u8 = tcx.mk(tk::REF_MUT, u8_ty, 0);
    let ref_p0 = tcx.mk(tk::REF, p0, 0);
    let ref_mut_p0 = tcx.mk(tk::REF_MUT, p0, 0);
    let ref_inf = tcx.mk(tk::REF, inf0, 0);
    let adt_a_u8 = tcx.adt(10, &[u8_ty]);
    let adt_a_p0 = tcx.adt(10, &[p0]);
    let adt_b_u8 = tcx.adt(11, &[u8_ty]);
    let ref_adt_a_p0 = tcx.mk(tk::REF, adt_a_p0, 0);
    let ref_adt_b_u8 = tcx.mk(tk::REF, adt_b_u8, 0);
    let sl_u8 = tcx.mk(tk::SLICE, u8_ty, 0);
    let sl_p0 = tcx.mk(tk::SLICE, p0, 0);
    let ref_sl_p0 = tcx.mk(tk::REF, sl_p0, 0);
    let ref_sl_u8 = tcx.mk(tk::REF, sl_u8, 0);

    let universe = [
        ty::BOOL,
        u8_ty,
        u32_ty,
        i32_ty,
        ty::ERROR,
        p0,
        inf0,
        inf_int,
        ref_u8,
        ref_mut_u8,
        ref_p0,
        ref_mut_p0,
        ref_inf,
        adt_a_u8,
        adt_a_p0,
        adt_b_u8,
        ref_adt_a_p0,
        ref_adt_b_u8,
        sl_u8,
        ref_sl_p0,
        ref_sl_u8,
    ];
    for &pat in &universe {
        for &arg in &universe {
            let (canon, _) = tcx.canonicalize(&[arg]);
            let mut st = UState::new(2);
            let unified = unify_args(&tcx, &[pat], &canon, &mut st, false);
            let may = xform_head_may_match(&tcx, pat, arg, 0);
            if unified {
                assert!(may, "prefilter rejected unifiable pair pat={pat} arg={arg}");
            }
        }
    }
    // Confirm common mode/ADT mismatches are rejected without touching `canonicalize` / `UState`.
    assert!(!xform_head_may_match(&tcx, ref_p0, adt_a_u8, 0));
    assert!(!xform_head_may_match(&tcx, ref_mut_p0, ref_u8, 0));
    assert!(!xform_head_may_match(&tcx, adt_a_p0, adt_b_u8, 0));
    assert!(!xform_head_may_match(&tcx, ref_adt_a_p0, ref_adt_b_u8, 0));
    assert!(!xform_head_may_match(&tcx, u8_ty, u32_ty, 0));
}

#[test]
fn filter_trait_cands_galloping_matches_linear_filter() {
    use super::filter_trait_cands;
    let all: Vec<(u32, u32)> = vec![
        (1, 10),
        (3, 30),
        (3, 31),
        (5, 50),
        (10, 100),
        (10, 101),
        (10, 102),
        (15, 150),
        (20, 200),
        (25, 250),
        (30, 300),
    ];
    for (traits, dyn_traits) in [
        (&[][..], &[][..]),
        (&[3u32, 10, 25][..], &[][..]),
        (&[0u32, 1, 3, 3, 10, 30, 99][..], &[][..]),
        (&[1u32, 3, 5, 10, 15, 20, 25, 30][..], &[][..]),
        (&[3u32][..], &[20u32, 5][..]),
    ] {
        let expected: Vec<(u32, u32)> = all
            .iter()
            .copied()
            .filter(|(t, _)| traits.binary_search(t).is_ok() || dyn_traits.contains(t))
            .collect();
        let mut got = vec![(999, 999)];
        filter_trait_cands(&all, traits, dyn_traits, &mut got);
        assert_eq!(got, expected, "mismatch for traits={traits:?} dyn={dyn_traits:?}");
    }
}

/// Reproduces `strum_macros`'s `for (_, arms) in built_arms.iter_mut() { if arms.len() ... }`:
/// in Phase 1 before `FromIterator` binds `?V = Vec<T>`, `&mut ?V` matches blanket
/// `impl<I: ExactSizeIterator> ExactSizeIterator for &mut I` with `Status::Ambig` (`!proven`)
/// and `Self = &mut ?V`. Probing must wait in Phase 1 instead of locking `ExactSizeIterator::len`
/// so inherent `Vec::len` wins once `?V` resolves, while still falling back in Phase 2 if `?V` stays open.
#[test]
fn probe_waits_in_phase_1_for_unproven_blanket_impl_on_ref_mut_infer() {
    use crate::ast::{Body, NONE};
    use crate::cx::{Chk, Lang};
    use crate::test_util::{def, empty_facts, empty_world, fn_sig, impl_rec};
    use concorde_resolve::consts::dk;
    use concorde_ty::consts::pk as ppk;
    use concorde_ty::solve_cpu::world::Pred;
    use concorde_ty::solve_cpu::{Solver, simp_of};

    let mut tcx = base_tcx();
    let usize_ty = ty::UINT0 + 5;
    let u8_ty = ty::UINT0;
    let p0 = tcx.mk(tk::PARAM, 0, 0);
    let ref_p0 = tcx.mk(tk::REF, p0, 0);
    let ref_mut_p0 = tcx.mk(tk::REF_MUT, p0, 0);
    let vec_p0 = tcx.adt(4, &[p0]);
    let ref_vec_p0 = tcx.mk(tk::REF, vec_p0, 0);
    let vec_u8 = tcx.adt(4, &[u8_ty]);
    let trait_len_sig = fn_sig(&mut tcx, &[ref_p0], usize_ty);
    let vec_len_sig = fn_sig(&mut tcx, &[ref_vec_p0], usize_ty);
    let caller_sig = fn_sig(&mut tcx, &[], ty::UNIT);
    let pred_i_exact = tcx.intern_list(&[p0]);
    let impl_tref = tcx.intern_list(&[ref_mut_p0]);
    tcx.freeze();

    // Defs: 0=mod, 1=trait ExactSizeIterator, 2=ExactSizeIterator::len,
    //       3=impl<I: ExactSizeIterator> ExactSizeIterator for &mut I,
    //       4=struct VecLike<T>, 5=impl<T> VecLike<T>, 6=VecLike::len, 7=fn caller
    let mut w = empty_world(8);
    w.defs[0] = def(dk::MOD, NONE, 0);
    w.defs[1] = def(dk::TRAIT, 0, 0);
    w.gen_total[1] = 1;
    w.defs[2] = def(dk::ASSOC_FN, 1, 1);
    (w.gen_total[2], w.ty_of[2]) = (1, trait_len_sig);
    w.defs[3] = def(dk::IMPL, 0, 0);
    (w.gen_total[3], w.gen_own[3], w.impl_trait[3], w.ty_of[3]) = (1, 1, 1, ref_mut_p0);
    w.defs[4] = def(dk::STRUCT, 0, 0);
    (w.gen_total[4], w.gen_own[4]) = (1, 1);
    w.defs[5] = def(dk::IMPL, 0, 0);
    (w.gen_total[5], w.gen_own[5], w.ty_of[5]) = (1, 1, vec_p0);
    w.defs[6] = def(dk::ASSOC_FN, 5, 1);
    (w.gen_total[6], w.ty_of[6]) = (1, vec_len_sig);
    w.defs[7] = def(dk::FN, 0, 0);
    w.ty_of[7] = caller_sig;

    w.preds.push(Pred { kind: ppk::TRAIT, tags: ppk::TAG_PRED, neg: false, a: pred_i_exact, b: 1 });
    w.pred_first[3] = 0;
    w.pred_count[3] = 1;

    let simp_ref_mut = simp_of(&tcx, ref_mut_p0);
    let simp_vec = simp_of(&tcx, vec_p0);
    w.impls.push(impl_rec(3, 1, ref_mut_p0, simp_ref_mut, impl_tref));
    w.tent = vec![[1, simp_ref_mut, 0]];
    w.tseg[1] = [0, NONE, 1];

    let mut f = empty_facts(&w);
    f.has_self[2] = true;
    f.has_self[6] = true;
    f.methods_by_name.insert(1, vec![(1, 2)]);
    f.scope_traits.insert(0, vec![1]);
    f.inherent_methods.insert((simp_vec, 1), vec![(5, 6)]);

    let lang = Lang::new(&f);
    let b = Body { def: 7, ..Default::default() };
    let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b]);

    let v = chk.fresh();
    let ref_mut_v = chk.ref_(v, true);

    // Phase 1 with `?V` unresolved: must wait rather than picking unproven `ExactSizeIterator::len`.
    chk.phase = 1;
    assert!(
        chk.probe(0, 0, ref_mut_v, 1, None).is_none(),
        "phase 1 must not pick unproven blanket impl on &mut ?V"
    );

    // Phase 2 fallback still selects `ExactSizeIterator::len` if `?V` never resolves.
    chk.phase = 2;
    let fallback_pick = chk.probe(0, 0, ref_mut_v, 1, None).expect("phase 2 should fall back to blanket impl");
    assert_eq!((fallback_pick.item, fallback_pick.trait_), (2, Some(1)));

    // Once `?V` unifies with `VecLike<u8>` during Phase 1, inherent `VecLike::len` wins.
    chk.phase = 1;
    chk.unify(v, vec_u8);
    chk.inf.drain(&mut chk.s.tcx);
    let resolved = chk.resolve(ref_mut_v);
    let pick = chk.probe(0, 0, resolved, 1, None).expect("resolved &mut VecLike<u8> must pick inherent len");
    assert_eq!((pick.item, pick.trait_), (6, None));
}

/// Reproduces `quote 1.0.47` (`#1444`): `GetSpan<T> --Deref--> GetSpanInner<T>` where `impl GetSpan<u32>` has
/// `into_span(self)` and `impl GetSpanInner<bool>` has `into_span(&self)`. In Phase 0 with `?T` still open,
/// `other_mode_fits` must scan later autoderef steps so `GetSpan<?T>.into_span()` waits rather than locking
/// `GetSpan<u32>::into_span` on `GetSpan<bool>`.
#[test]
fn other_mode_fits_waits_for_later_deref_step_specialization() {
    use crate::ast::{Body, NONE};
    use crate::cx::{Chk, Lang};
    use crate::test_util::{def, empty_facts, empty_world, fn_sig, impl_rec};
    use concorde_resolve::consts::dk;
    use concorde_ty::solve_cpu::world::NS_TYPE;
    use concorde_ty::solve_cpu::{Solver, simp_of};

    let mut tcx = base_tcx();
    let u32_ty = ty::UINT0 + 2;
    let p0 = tcx.mk(tk::PARAM, 0, 0);
    // Defs: 0=mod, 1=trait Deref, 2=Deref::Target, 3=struct GetSpan<T>, 4=struct GetSpanInner<T>,
    //       5=impl<T> Deref for GetSpan<T>, 6=type Target = GetSpanInner<T>,
    //       7=impl GetSpan<u32>, 8=into_span(self),
    //       9=impl GetSpanInner<bool>, 10=into_span(&self), 11=fn caller
    let gs_p0 = tcx.adt(3, &[p0]);
    let gsi_p0 = tcx.adt(4, &[p0]);
    let gs_u32 = tcx.adt(3, &[u32_ty]);
    let gsi_bool = tcx.adt(4, &[ty::BOOL]);
    let ref_gsi_bool = tcx.mk(tk::REF, gsi_bool, 0);
    let gs_bool = tcx.adt(3, &[ty::BOOL]);
    let sig_gs = fn_sig(&mut tcx, &[gs_u32], u32_ty);
    let sig_gsi = fn_sig(&mut tcx, &[ref_gsi_bool], u32_ty);
    let caller_sig = fn_sig(&mut tcx, &[], ty::UNIT);
    let deref_tref = tcx.intern_list(&[gs_p0]);
    tcx.freeze();

    let mut w = empty_world(12);
    w.defs[0] = def(dk::MOD, NONE, 0);
    w.defs[1] = def(dk::TRAIT, 0, 0);
    w.gen_total[1] = 1;
    w.defs[2] = def(dk::ASSOC_TY, 1, 0);
    w.gen_total[2] = 1;
    w.defs[3] = def(dk::STRUCT, 0, 0);
    (w.gen_total[3], w.gen_own[3]) = (1, 1);
    w.defs[4] = def(dk::STRUCT, 0, 0);
    (w.gen_total[4], w.gen_own[4]) = (1, 1);
    w.defs[5] = def(dk::IMPL, 0, 0);
    (w.gen_total[5], w.gen_own[5], w.impl_trait[5], w.ty_of[5]) = (1, 1, 1, gs_p0);
    w.defs[6] = def(dk::ASSOC_TY, 5, 0);
    (w.gen_total[6], w.ty_of[6]) = (1, gsi_p0);
    w.defs[7] = def(dk::IMPL, 0, 0);
    w.ty_of[7] = gs_u32;
    w.defs[8] = def(dk::ASSOC_FN, 7, 1);
    w.ty_of[8] = sig_gs;
    w.defs[9] = def(dk::IMPL, 0, 0);
    w.ty_of[9] = gsi_bool;
    w.defs[10] = def(dk::ASSOC_FN, 9, 1);
    w.ty_of[10] = sig_gsi;
    w.defs[11] = def(dk::FN, 0, 0);
    w.ty_of[11] = caller_sig;

    w.assoc.insert((1, NS_TYPE | 0), 2);
    w.assoc.insert((5, NS_TYPE | 0), 6);
    let simp_gs = simp_of(&tcx, gs_p0);
    let simp_gsi = simp_of(&tcx, gsi_p0);
    w.impls.push(impl_rec(5, 1, gs_p0, simp_gs, deref_tref));
    w.tent = vec![[1, simp_gs, 0]];
    w.tseg[1] = [0, NONE, 1];

    let mut f = empty_facts(&w);
    f.syms = vec!["Target".into(), "into_span".into()];
    f.has_self[8] = true;
    f.has_self[10] = true;
    f.inherent_methods.insert((simp_gs, 1), vec![(7, 8)]);
    f.inherent_methods.insert((simp_gsi, 1), vec![(9, 10)]);

    let mut lang = Lang::new(&f);
    (lang.deref, lang.deref_target) = (1, 2);
    let b = Body { def: 11, ..Default::default() };
    let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b]);

    let v = chk.fresh();
    let gs_v = chk.adt(3, &[v]);
    // Phase 0 with `?T` unresolved: must wait because `GetSpanInner<bool>::into_span` fits at deref step 1.
    assert!(
        chk.probe(0, 0, gs_v, 1, None).is_none(),
        "phase 0 must wait when a later autoderef step has another inherent candidate"
    );
    // Once `?T` resolves to `bool`, probing picks `GetSpanInner<bool>::into_span` at step 1, mode 1 (`&self`).
    chk.unify(v, ty::BOOL);
    chk.inf.drain(&mut chk.s.tcx);
    let pick = chk.probe(0, 0, gs_bool, 1, None).expect("resolved GetSpan<bool> must pick GetSpanInner::into_span");
    assert_eq!((pick.item, pick.step, pick.mode), (10, 1, 1));
}

/// Regression for `rustc_mir_build/src/builder/matches/mod.rs:1900,1918`:
/// an unconditional generic inherent impl (`impl<T> VecLike<T> { fn as_mut_slice(&mut self) }`) must NOT wait in
/// Phase 0 just because a later deref step (`[T]`) also defines `as_mut_slice(&mut self)`.
#[test]
fn generic_inherent_impl_does_not_wait_for_later_deref_step() {
    use crate::ast::{Body, NONE};
    use crate::cx::{Chk, Lang};
    use crate::test_util::{def, empty_facts, empty_world, fn_sig, impl_rec};
    use concorde_resolve::consts::dk;
    use concorde_ty::solve_cpu::world::NS_TYPE;
    use concorde_ty::solve_cpu::{Solver, simp_of};

    let mut tcx = base_tcx();
    let p0 = tcx.mk(tk::PARAM, 0, 0);
    let vec_p0 = tcx.adt(3, &[p0]);
    let sl_p0 = tcx.mk(tk::SLICE, p0, 0);
    let mut_vec_p0 = tcx.mk(tk::REF_MUT, vec_p0, 0);
    let mut_sl_p0 = tcx.mk(tk::REF_MUT, sl_p0, 0);
    let sig_vec = fn_sig(&mut tcx, &[mut_vec_p0], mut_sl_p0);
    let sig_sl = fn_sig(&mut tcx, &[mut_sl_p0], mut_sl_p0);
    let caller_sig = fn_sig(&mut tcx, &[], ty::UNIT);
    let deref_tref = tcx.intern_list(&[vec_p0]);
    tcx.freeze();

    // Defs: 0=mod, 1=Deref, 2=Target, 3=VecLike<T>, 4=impl<T> Deref for VecLike<T>, 5=Target=[T],
    //       6=impl<T> VecLike<T>, 7=VecLike::as_mut_slice, 8=impl<T> [T], 9=slice::as_mut_slice, 10=fn caller
    let mut w = empty_world(11);
    w.defs[0] = def(dk::MOD, NONE, 0);
    w.defs[1] = def(dk::TRAIT, 0, 0);
    w.gen_total[1] = 1;
    w.defs[2] = def(dk::ASSOC_TY, 1, 0);
    w.gen_total[2] = 1;
    w.defs[3] = def(dk::STRUCT, 0, 0);
    (w.gen_total[3], w.gen_own[3]) = (1, 1);
    w.defs[4] = def(dk::IMPL, 0, 0);
    (w.gen_total[4], w.gen_own[4], w.impl_trait[4], w.ty_of[4]) = (1, 1, 1, vec_p0);
    w.defs[5] = def(dk::ASSOC_TY, 4, 0);
    (w.gen_total[5], w.ty_of[5]) = (1, sl_p0);
    w.defs[6] = def(dk::IMPL, 0, 0);
    (w.gen_total[6], w.gen_own[6], w.ty_of[6]) = (1, 1, vec_p0);
    w.defs[7] = def(dk::ASSOC_FN, 6, 1);
    (w.gen_total[7], w.ty_of[7]) = (1, sig_vec);
    w.defs[8] = def(dk::IMPL, 0, 0);
    (w.gen_total[8], w.gen_own[8], w.ty_of[8]) = (1, 1, sl_p0);
    w.defs[9] = def(dk::ASSOC_FN, 8, 1);
    (w.gen_total[9], w.ty_of[9]) = (1, sig_sl);
    w.defs[10] = def(dk::FN, 0, 0);
    w.ty_of[10] = caller_sig;

    w.assoc.insert((1, NS_TYPE | 0), 2);
    w.assoc.insert((4, NS_TYPE | 0), 5);
    let simp_vec = simp_of(&tcx, vec_p0);
    let simp_sl = simp_of(&tcx, sl_p0);
    w.impls.push(impl_rec(4, 1, vec_p0, simp_vec, deref_tref));
    w.tent = vec![[1, simp_vec, 0]];
    w.tseg[1] = [0, NONE, 1];

    let mut f = empty_facts(&w);
    f.syms = vec!["Target".into(), "as_mut_slice".into()];
    f.has_self[7] = true;
    f.has_self[9] = true;
    f.inherent_methods.insert((simp_vec, 1), vec![(6, 7)]);
    f.inherent_methods.insert((simp_sl, 1), vec![(8, 9)]);

    let mut lang = Lang::new(&f);
    (lang.deref, lang.deref_target) = (1, 2);
    let b = Body { def: 10, ..Default::default() };
    let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b]);

    let v = chk.fresh();
    let vec_v = chk.adt(3, &[v]);
    let pick = chk
        .probe(0, 0, vec_v, 1, None)
        .expect("unconditional generic VecLike::as_mut_slice must resolve in Phase 0");
    assert_eq!((pick.item, pick.step, pick.mode), (7, 0, 2));
}

/// Regression for `rustc_hir_typeck::expr_use_visitor` (`#1532` / `#1533`):
/// a rigid projection receiver `P = <C as Ctx>::Handle` with `P: Deref<Target = Inner>` calling
/// `Inner::get(&self)` must NOT false-match `&Inner` at step 0 (`&P`) and skip `Deref::deref`; it must
/// advance to step 1 and record `[Adj::Deref { overloaded: true }, Adj::Borrow { mutable: false }]`.
/// Likewise `Pin<&P>` must not match `Pin<&Inner>` via deferred unification.
#[test]
fn rigid_projection_deref_receiver_does_not_false_match_target_method_at_step_0() {
    use crate::ast::{NONE, k};
    use crate::cx::{Adj, Chk, Lang};
    use crate::exec::Verdict;
    use crate::test_util::{Ast, def, empty_facts, empty_world, fn_sig};
    use concorde_resolve::consts::dk;
    use concorde_ty::consts::pk as ppk;
    use concorde_ty::solve_cpu::world::{NS_TYPE, Pred};
    use concorde_ty::solve_cpu::{Solver, simp_of};

    let mut tcx = base_tcx();
    let u32_ty = ty::UINT0 + 2;
    let p0 = tcx.mk(tk::PARAM, 0, 0);
    // Defs:
    //   0=mod, 1=trait Deref, 2=Deref::Target, 3=struct Inner, 4=impl Inner, 5=Inner::get(&self) -> u32,
    //   6=trait Ctx, 7=Ctx::Handle, 8=struct Pin<T>, 9=impl Inner (pin), 10=Inner::get_pin(self: Pin<&Self>) -> u32,
    //   11=fn read<C: Ctx>(h: <C as Ctx>::Handle) -> u32
    let inner_ty = tcx.adt(3, &[]);
    let ref_inner = tcx.mk(tk::REF, inner_ty, 0);
    let sig_get = fn_sig(&mut tcx, &[ref_inner], u32_ty);
    let pin_ref_inner = tcx.adt(8, &[ref_inner]);
    let sig_get_pin = fn_sig(&mut tcx, &[pin_ref_inner], u32_ty);

    let handle_proj = tcx.alias(7, &[p0]);
    let ref_handle = tcx.mk(tk::REF, handle_proj, 0);
    let pin_ref_handle = tcx.adt(8, &[ref_handle]);
    let deref_target_proj = tcx.alias(2, &[handle_proj]);
    let deref_pred_list = tcx.intern_list(&[handle_proj]);
    let ctx_pred_list = tcx.intern_list(&[p0]);
    let read_sig = fn_sig(&mut tcx, &[handle_proj], u32_ty);
    tcx.freeze();

    let mut w = empty_world(12);
    w.defs[0] = def(dk::MOD, NONE, 0);
    w.defs[1] = def(dk::TRAIT, 0, 0);
    w.gen_total[1] = 1;
    w.defs[2] = def(dk::ASSOC_TY, 1, 0);
    w.gen_total[2] = 1;
    w.defs[3] = def(dk::STRUCT, 0, 0);
    w.defs[4] = def(dk::IMPL, 0, 0);
    w.ty_of[4] = inner_ty;
    w.defs[5] = def(dk::ASSOC_FN, 4, 1);
    w.ty_of[5] = sig_get;
    w.defs[6] = def(dk::TRAIT, 0, 0);
    w.gen_total[6] = 1;
    w.defs[7] = def(dk::ASSOC_TY, 6, 0);
    w.gen_total[7] = 1;
    w.defs[8] = def(dk::STRUCT, 0, 0);
    (w.gen_total[8], w.gen_own[8]) = (1, 1);
    w.defs[9] = def(dk::IMPL, 0, 0);
    w.ty_of[9] = inner_ty;
    w.defs[10] = def(dk::ASSOC_FN, 9, 2);
    w.ty_of[10] = sig_get_pin;
    w.defs[11] = def(dk::FN, 0, 0);
    (w.gen_total[11], w.gen_own[11], w.ty_of[11]) = (1, 1, read_sig);

    w.assoc.insert((1, NS_TYPE | 0), 2);
    w.preds = vec![
        Pred { kind: ppk::TRAIT, tags: ppk::TAG_PRED, a: ctx_pred_list, b: 6, neg: false },
        Pred { kind: ppk::TRAIT, tags: ppk::TAG_PRED, a: deref_pred_list, b: 1, neg: false },
        Pred { kind: ppk::PROJ, tags: ppk::TAG_PRED, a: deref_target_proj, b: inner_ty, neg: false },
    ];
    w.pred_first[11] = 0;
    w.pred_count[11] = 3;

    let simp_inner = simp_of(&tcx, inner_ty);
    let mut f = empty_facts(&w);
    f.syms = vec!["Target".into(), "get".into(), "get_pin".into()];
    f.has_self[5] = true;
    f.has_self[10] = true;
    f.inherent_methods.insert((simp_inner, 1), vec![(4, 5)]);
    f.inherent_methods.insert((simp_inner, 2), vec![(9, 10)]);

    let mut lang = Lang::new(&f);
    (lang.deref, lang.deref_target, lang.pin) = (1, 2, 8);

    let mut recv_node = 0u32;
    let b = Ast::fn_body(11, 0, 1, |a, blk, p| {
        a.wrap(k::STMT_EXPR, 0, 0, blk, |a, s| {
            a.wrap(k::E_METHOD, 0, 1, s, |a, m| {
                recv_node = a.local(m, p[0]);
                a.node(k::PATH_SEG, 0, 1, m);
            });
        });
    });

    let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b]);
    // Direct receiver checks: `&P` must not match `&Inner`, and `Pin<&P>` must not match `Pin<&Inner>`.
    assert!(!chk.xform_matches_bool(5, ref_handle), "&P must not match Inner::get(&self)");
    assert!(!chk.xform_matches_bool(10, pin_ref_handle), "Pin<&P> must not match Inner::get_pin(Pin<&Self>)");
    let pick = chk.probe(0, 0, handle_proj, 1, None).expect("P: Deref<Target = Inner> must resolve Inner::get");
    assert_eq!((pick.item, pick.step, pick.mode), (5, 1, 1), "must deref to step 1 before borrowing &self");

    chk.run();
    let (typed, verdicts) = chk.typed_with_verdicts(false);
    assert!(matches!(verdicts[0], Verdict::Clean), "expected Clean, got {:?}", verdicts[0]);
    assert_eq!(
        typed[0].adj.get(&recv_node).map(Vec::as_slice),
        Some(&[Adj::Deref { overloaded: true }, Adj::Borrow { mutable: false }][..]),
        "receiver must apply overloaded Deref::deref before Borrow"
    );
}

/// `Pin::new(&mut self.io).poll_flush()` (`hyper` `proto/h1/conn.rs:859`): while `Pin::new` still has return type
/// `Pin<?0>`, matching `Write::poll_flush(self: Pin<&mut Self>)` leaves `ps.pb[0] == UNSET` (and a blanket
/// `impl<P: Deref> Write2 for Pin<P>` has `Pin<?0>` with `Ambig` `Deref::Target`). Both unproven candidates must
/// defer while `phase < 2` so `?0 = &mut Buffered` resolves and inherent `Buffered::poll_flush(&mut self)` wins.
#[test]
fn pin_infer_receiver_defers_unproven_pin_self_trait_method_until_target_resolves() {
    use crate::ast::{NONE, k};
    use crate::cx::{Chk, Lang};
    use crate::exec::Verdict;
    use crate::test_util::{Ast, base_tcx, def, empty_facts, empty_world, fn_sig, impl_rec};
    use concorde_resolve::consts::dk;
    use concorde_ty::consts::{pk as ppk, tk, ty};
    use concorde_ty::solve_cpu::world::{NS_TYPE, NS_VALUE, Pred};
    use concorde_ty::solve_cpu::{Solver, simp_of};

    let mut tcx = base_tcx();
    let p0 = tcx.mk(tk::PARAM, 0, 0);
    // Defs: 0=mod, 1=trait Deref, 2=Deref::Target, 3=struct Pin<P>, 4=impl<P: Deref> Deref for Pin<P>,
    //       5=assoc type Pin::Target = P::Target, 6=impl<T> Deref for &mut T, 7=assoc type Target = T,
    //       8=fn Pin::new<P>(P) -> Pin<P>, 9=trait Write { fn poll_flush(self: Pin<&mut Self>) },
    //       10=Write::poll_flush, 11=trait Write2 { fn flush2(&self) }, 12=Write2::flush2,
    //       13=impl<P: Deref> Write2 for Pin<P> where P::Target: Write2, 14=struct Buffered,
    //       15=impl Buffered, 16=Buffered::poll_flush(&mut self), 17=fn test(b: &mut Buffered)
    let pin_p0 = tcx.adt(3, &[p0]);
    let ref_mut_p0 = tcx.mk(tk::REF_MUT, p0, 0);
    let pin_ref_mut_p0 = tcx.adt(3, &[ref_mut_p0]);
    let ref_p0 = tcx.mk(tk::REF, p0, 0);
    let deref_p0_args = tcx.intern_list(&[p0]);
    let deref_pin_args = tcx.intern_list(&[pin_p0]);
    let deref_ref_mut_args = tcx.intern_list(&[ref_mut_p0]);
    let p0_target = tcx.alias(2, &[p0]);
    let write2_pin_args = tcx.intern_list(&[pin_p0]);
    let write2_target_args = tcx.intern_list(&[p0_target]);
    let buffered_ty = tcx.adt(14, &[]);
    let ref_mut_buf = tcx.mk(tk::REF_MUT, buffered_ty, 0);

    let sig_pin_new = fn_sig(&mut tcx, &[p0], pin_p0);
    let sig_write_flush = fn_sig(&mut tcx, &[pin_ref_mut_p0], ty::UNIT);
    let sig_write2_flush = fn_sig(&mut tcx, &[ref_p0], ty::UNIT);
    let sig_buf_flush = fn_sig(&mut tcx, &[ref_mut_buf], ty::UNIT);
    let sig_test = fn_sig(&mut tcx, &[ref_mut_buf], ty::UNIT);
    tcx.freeze();

    let (sym_target, sym_poll_flush, sym_flush2) = (0u32, 1u32, 2u32);
    let mut w = empty_world(18);
    w.defs = vec![
        def(dk::MOD, NONE, 0),
        def(dk::TRAIT, 0, 0),
        def(dk::ASSOC_TY, 1, sym_target),
        def(dk::STRUCT, 0, 0),
        def(dk::IMPL, 0, 0),
        def(dk::ASSOC_TY, 4, sym_target),
        def(dk::IMPL, 0, 0),
        def(dk::ASSOC_TY, 6, sym_target),
        def(dk::FN, 0, 0),
        def(dk::TRAIT, 0, 0),
        def(dk::ASSOC_FN, 9, sym_poll_flush),
        def(dk::TRAIT, 0, 0),
        def(dk::ASSOC_FN, 11, sym_flush2),
        def(dk::IMPL, 0, 0),
        def(dk::STRUCT, 0, 0),
        def(dk::IMPL, 0, 0),
        def(dk::ASSOC_FN, 15, sym_poll_flush),
        def(dk::FN, 0, 0),
    ];
    (w.gen_total[1], w.gen_total[2]) = (1, 1);
    (w.gen_total[3], w.gen_own[3]) = (1, 1);
    (w.gen_total[4], w.gen_own[4], w.impl_trait[4], w.ty_of[4]) = (1, 1, 1, pin_p0);
    (w.gen_total[5], w.ty_of[5]) = (1, p0_target);
    (w.gen_total[6], w.gen_own[6], w.impl_trait[6], w.ty_of[6]) = (1, 1, 1, ref_mut_p0);
    (w.gen_total[7], w.ty_of[7]) = (1, p0);
    (w.gen_total[8], w.gen_own[8], w.ty_of[8]) = (1, 1, sig_pin_new);
    (w.gen_total[9], w.gen_total[10], w.ty_of[10]) = (1, 1, sig_write_flush);
    (w.gen_total[11], w.gen_total[12], w.ty_of[12]) = (1, 1, sig_write2_flush);
    (w.gen_total[13], w.gen_own[13], w.impl_trait[13], w.ty_of[13]) = (1, 1, 11, pin_p0);
    (w.ty_of[15], w.ty_of[16], w.ty_of[17]) = (buffered_ty, sig_buf_flush, sig_test);

    w.preds = vec![
        Pred { kind: ppk::TRAIT, tags: ppk::TAG_PRED, neg: false, a: deref_p0_args, b: 1 },
        Pred { kind: ppk::TRAIT, tags: ppk::TAG_PRED, neg: false, a: deref_p0_args, b: 1 },
        Pred { kind: ppk::TRAIT, tags: ppk::TAG_PRED, neg: false, a: write2_target_args, b: 11 },
    ];
    (w.pred_first[4], w.pred_count[4]) = (0, 1);
    (w.pred_first[13], w.pred_count[13]) = (1, 2);

    w.assoc.insert((1, NS_TYPE | sym_target), 2);
    w.assoc.insert((4, NS_TYPE | sym_target), 5);
    w.assoc.insert((6, NS_TYPE | sym_target), 7);
    w.assoc.insert((9, NS_VALUE | sym_poll_flush), 10);
    w.assoc.insert((11, NS_VALUE | sym_flush2), 12);
    w.assoc.insert((15, NS_VALUE | sym_poll_flush), 16);

    let (simp_pin, simp_rm, simp_buf) =
        (simp_of(&tcx, pin_p0), simp_of(&tcx, ref_mut_p0), simp_of(&tcx, buffered_ty));
    w.impls.push(impl_rec(4, 1, pin_p0, simp_pin, deref_pin_args));
    w.impls.push(impl_rec(6, 1, ref_mut_p0, simp_rm, deref_ref_mut_args));
    w.impls.push(impl_rec(13, 11, pin_p0, simp_pin, write2_pin_args));
    w.impls.push(impl_rec(15, NONE, buffered_ty, simp_buf, 0));
    // `w.tent` entries per trait must be sorted by `simp`.
    let mut deref_tent = vec![[1, simp_pin, 0], [1, simp_rm, 1]];
    deref_tent.sort_by_key(|e| e[1]);
    w.tent = vec![deref_tent[0], deref_tent[1], [11, simp_pin, 2]];
    w.tseg[1] = [0, NONE, 2];
    w.tseg[11] = [2, NONE, 3];

    let mut f = empty_facts(&w);
    f.syms = vec!["Target".into(), "poll_flush".into(), "flush2".into()];
    (f.has_self[10], f.has_self[12], f.has_self[16]) = (true, true, true);
    f.scope_traits.insert(0, vec![9, 11]);
    f.methods_by_name.insert(sym_poll_flush, vec![(9, 10)]);
    f.methods_by_name.insert(sym_flush2, vec![(11, 12)]);
    f.inherent_methods.insert((simp_buf, sym_poll_flush), vec![(15, 16)]);

    let mut lang = Lang::new(&f);
    (lang.deref, lang.deref_target, lang.pin) = (1, 2, 3);

    // fn test(b: &mut Buffered) { Pin::new(b).poll_flush() }
    let mut mc_node = 0u32;
    let b = Ast::fn_body(17, 0, 1, |a, blk, ps| {
        a.wrap(k::STMT_EXPR, 0, 0, blk, |a, st| {
            mc_node = a.wrap(k::E_METHOD, 0, 0, st, |a, mc| {
                a.wrap(k::E_CALL, 0, 0, mc, |a, c| {
                    a.def_path(c, 8);
                    a.local(c, ps[0]);
                });
                a.node(k::PATH_SEG, 0, sym_poll_flush, mc);
                mc
            });
        });
    });

    let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b]);
    let v0 = chk.fresh();
    let pin_v0 = chk.adt(3, &[v0]);
    assert!(
        chk.probe(0, 0, pin_v0, sym_poll_flush, None).is_none(),
        "Pin<?0>.poll_flush() must defer unproven Write::poll_flush(self: Pin<&mut Self>) in phase 0"
    );
    assert!(
        chk.probe(0, 0, pin_v0, sym_flush2, None).is_none(),
        "Pin<?0>.flush2() must defer unproven blanket Write2 for Pin<P> while Deref::Target is Ambig"
    );

    chk.run();
    let (typed, verdicts) = chk.typed_with_verdicts(false);
    assert_eq!(verdicts, vec![Verdict::Clean], "Pin::new(b).poll_flush() must be Clean: {:?}", verdicts[0]);
    assert_eq!(
        typed[0].callee.get(&mc_node).map(|c| c.0),
        Some(16),
        "must resolve to inherent Buffered::poll_flush (16), not Write::poll_flush (10)"
    );
}
