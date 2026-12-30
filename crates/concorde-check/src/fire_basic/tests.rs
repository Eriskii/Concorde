use crate::ast::{Body, NONE, k, lit};
use crate::cx::{Adj, Chk, Lang};
use crate::exec::Verdict;
use crate::test_util::{Ast, base_tcx, def, empty_facts, empty_world, fn_sig, impl_rec, push};
use concorde_resolve::consts::{dk, res};
use concorde_ty::consts::{fnh, tf, tk, ty};
use concorde_ty::solve_cpu::world::NS_VALUE;
use concorde_ty::solve_cpu::{Solver, simp_of};

/// Regression for `objc2::declare_class!`: `Self::method as extern "C" fn(_, _, _) -> _` must wait in
/// `fire_cast` while `Self::method` is pending `pk::PATHREL`, then unify all 4 `_` holes.
fn assert_coerces(
    f: &crate::facts::Facts,
    w: &concorde_ty::solve_cpu::World,
    tcx: &concorde_ty::solve_cpu::Tcx,
    lang: &Lang,
    b: &Body,
    cases: &[(u32, u32, bool)],
    init: impl Fn(&mut Chk<'_>),
) {
    for &(from, to, expect_ok) in cases {
        let mut chk = Chk::new(f, w, Solver::new(w, tcx.clone()), lang, vec![b]);
        init(&mut chk);
        chk.push(crate::cx::pk::COERCE, 0, 0, from, to, crate::cx::cm::PLAIN);
        chk.run();
        let (_, verdicts) = chk.typed_with_verdicts(false);
        if expect_ok {
            assert_eq!(verdicts, vec![Verdict::Clean], "expected clean for {from} -> {to}");
        } else {
            assert!(matches!(verdicts[0], Verdict::TypeError(_)), "expected TypeError for {from} -> {to}, got {:?}", verdicts[0]);
        }
    }
}

#[test]
fn pathrel_method_cast_to_fn_ptr_with_infer_holes() {
    let mut tcx = base_tcx();
    let empty = tcx.intern_list(&[]);
    let (u8_ty, u16_ty, u32_ty) = (ty::UINT0, ty::UINT0 + 1, ty::UINT0 + 2);
    let app_ty = tcx.mk(tk::ADT, 1, empty);
    let method_list = tcx.intern_list(&[1 << fnh::ABI_SHIFT, u8_ty, u16_ty, u32_ty, ty::BOOL]);
    let method_ty = tcx.mk(tk::FN_PTR, method_list, 0);
    let reg_ty = fn_sig(&mut tcx, &[], ty::UNIT);
    tcx.freeze();

    let sym_handler = 0u32;
    let mut w = empty_world(5);
    w.defs = vec![def(dk::MOD, NONE, 0), def(dk::STRUCT, 0, 0), def(dk::IMPL, 0, 0), def(dk::ASSOC_FN, 2, sym_handler), def(dk::ASSOC_FN, 2, 1)];
    (w.ty_of[2], w.ty_of[3], w.ty_of[4]) = (app_ty, method_ty, reg_ty);
    let simp = simp_of(&tcx, app_ty);
    w.impls.push(impl_rec(2, NONE, app_ty, simp, 0));
    w.assoc.insert((2, NS_VALUE | sym_handler), 3);

    let mut f = empty_facts(&w);
    f.syms = vec!["handler".into(), "register".into()];
    f.inherent.insert(simp, vec![0]);

    let mut cast_n = 0;
    let b = Ast::fn_body(4, 1, 0, |a, blk, _| {
        a.wrap(k::STMT_SEMI, 0, 0, blk, |a, stmt| {
            cast_n = a.wrap(k::E_CAST, 0, 0, stmt, |a, c| {
                a.wrap(k::E_PATH, 0, 0, c, |a, p| {
                    a.0.res[p as usize] = res::make(res::SELF_TY_ALIAS, 2);
                    a.0.rest[p as usize] = 1;
                    a.node(k::PATH_SEG, 0, sym_handler, p);
                });
                a.wrap(k::TY_FN, k::F_EXTERN | k::F_HAS_RET, NONE, c, |a, fp| {
                    for _ in 0..4 {
                        a.node(k::TY_INFER, 0, 0, fp);
                    }
                });
                c
            });
        });
    });

    let lang = Lang::new(&f);
    let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b]);
    chk.run();
    let (typed, verdicts) = chk.typed_with_verdicts(false);
    assert_eq!(verdicts, vec![Verdict::Clean]);
    let cast_ty = typed[0].ty[cast_n as usize];
    assert_eq!(cast_ty, method_ty, "cast must resolve all 4 `_` holes to extern \"C\" fn(u8, u16, u32) -> bool");
    assert_eq!(chk.s.tcx.flags(cast_ty) & tf::HAS_INFER, 0);
}

/// Regression for `naga`: `Result<i32, Wrap<?E>>?` inside `fn() -> Result<i32, Wrap<u32>>` must emit
/// `Wrap<u32>: From<Wrap<?E>>` even though `Wrap<?E>` is an ADT containing an inference variable.
#[test]
fn try_result_with_wrapped_infer_err_emits_from_oblig() {
    let mut tcx = base_tcx();
    let (i32_ty, u32_ty) = (ty::INT0 + 2, ty::UINT0 + 2);
    let p0 = tcx.mk(tk::PARAM, 0, 0);
    let (wrap_p0, wrap_u32) = (tcx.adt(2, &[p0]), tcx.adt(2, &[u32_ty]));
    let (res_p0, res_u32) = (tcx.adt(1, &[i32_ty, wrap_p0]), tcx.adt(1, &[i32_ty, wrap_u32]));
    let from_tref = tcx.intern_list(&[p0, p0]);
    let (make_sig, test_sig) = (fn_sig(&mut tcx, &[], res_p0), fn_sig(&mut tcx, &[], res_u32));
    tcx.freeze();

    let mut w = empty_world(9);
    w.defs = vec![
        def(dk::MOD, NONE, 0),
        def(dk::ENUM, 0, 0),
        def(dk::STRUCT, 0, 0),
        def(dk::TRAIT, 0, 0),
        def(dk::IMPL, 0, 0),
        def(dk::FN, 0, 0),
        def(dk::FN, 0, 0),
        def(dk::VARIANT, 1, 0),
        def(dk::FIELD, 7, 0),
    ];
    (w.gen_total[1], w.gen_own[1]) = (2, 2);
    (w.gen_total[2], w.gen_own[2]) = (1, 1);
    w.gen_total[3] = 2;
    (w.gen_total[4], w.gen_own[4], w.impl_trait[4], w.ty_of[4]) = (1, 1, 3, p0);
    (w.gen_total[5], w.gen_own[5], w.ty_of[5]) = (1, 1, make_sig);
    (w.ty_of[6], w.gen_total[7], w.ty_of[8]) = (test_sig, 2, p0);
    let simp_blanket = simp_of(&tcx, p0);
    w.impls.push(impl_rec(4, 3, p0, simp_blanket, from_tref));
    w.tent = vec![[3, simp_blanket, 0]];
    w.tseg[3] = [0, 0, 1];

    let mut f = empty_facts(&w);
    f.ctor[7] = 1;
    f.fields.insert(7, vec![8]);

    let mut make_call = 0;
    let b = Ast::fn_body(6, 0, 0, |a, blk, _| {
        a.wrap(k::STMT_EXPR, 0, 0, blk, |a, st| {
            a.wrap(k::E_CALL, 0, 0, st, |a, ok| {
                a.def_path(ok, 7);
                a.wrap(k::E_TRY, 0, 0, ok, |a, tr| {
                    make_call = a.wrap(k::E_CALL, 0, 0, tr, |a, mc| { a.def_path(mc, 5); mc });
                });
            });
        });
    });

    let mut lang = Lang::new(&f);
    (lang.result, lang.from) = (1, 3);
    let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b]);
    chk.run();
    let (typed, verdicts) = chk.typed_with_verdicts(false);
    assert_eq!(verdicts, vec![Verdict::Clean]);
    assert_eq!(typed[0].ty[make_call as usize], res_u32, "`make()?` must bind `?E = u32` inside `Wrap<?E>` via `From`");
}

/// Regressions for fn-item reification through `const { if .. }` and nested diverging tail `E_BLOCK` propagating `never_to`.
#[test]
fn const_block_if_reifies_fn_items_and_nested_never_block_propagates() {
    let mut tcx = base_tcx();
    let fn_ptr = fn_sig(&mut tcx, &[], ty::UNIT);
    let div_sig = fn_sig(&mut tcx, &[], ty::NEVER);
    let test_sig = fn_sig(&mut tcx, &[], fn_ptr);
    tcx.freeze();

    let mut w = empty_world(5);
    w.defs[0] = def(dk::MOD, NONE, 0);
    for d in 1..=4 {
        w.defs[d] = def(dk::FN, 0, 0);
    }
    (w.ty_of[1], w.ty_of[2], w.ty_of[3], w.ty_of[4]) = (fn_ptr, fn_ptr, div_sig, test_sig);
    let f = empty_facts(&w);

    let (mut outer_div, mut inner_div, mut div_call, mut arm1, mut arm2, mut f1_path, mut f2_path) =
        (0, 0, 0, 0, 0, 0, 0);
    let b = Ast::fn_body(4, 0, 0, |a, blk, _| {
        a.wrap(k::STMT_SEMI, 0, 0, blk, |a, s1| {
            a.wrap(k::E_IF, k::F_HAS_ELSE, 0, s1, |a, if_d| {
                a.lit(if_d, lit::BOOL, 0);
                a.node(k::E_BLOCK, 0, 0, if_d);
                outer_div = a.wrap(k::E_BLOCK, 0, 0, if_d, |a, ob| {
                    a.wrap(k::STMT_EXPR, 0, 0, ob, |a, os| {
                        inner_div = a.wrap(k::E_BLOCK, 0, 0, os, |a, ib| {
                            a.wrap(k::STMT_EXPR, 0, 0, ib, |a, is| {
                                div_call = a.wrap(k::E_CALL, 0, 0, is, |a, c| { a.def_path(c, 3); c });
                            });
                            ib
                        });
                    });
                    ob
                });
            });
        });
        a.wrap(k::STMT_EXPR, 0, 0, blk, |a, ts| {
            a.wrap(k::E_BLOCK, k::F_CONST, 0, ts, |a, cb| {
                a.wrap(k::STMT_EXPR, 0, 0, cb, |a, cs| {
                    a.wrap(k::E_IF, k::F_HAS_ELSE, 0, cs, |a, if_f| {
                        a.lit(if_f, lit::BOOL, 0);
                        let arm_fn = |a: &mut Ast, d: u32| {
                            let mut p = 0;
                            let arm = a.wrap(k::E_BLOCK, 0, 0, if_f, |a, ab| {
                                a.wrap(k::STMT_EXPR, 0, 0, ab, |a, st| { p = a.def_path(st, d); });
                                ab
                            });
                            (arm, p)
                        };
                        (arm1, f1_path) = arm_fn(a, 1);
                        (arm2, f2_path) = arm_fn(a, 2);
                    });
                });
            });
        });
    });

    let lang = Lang::new(&f);
    let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b]);
    chk.run();
    let (typed, verdicts) = chk.typed_with_verdicts(false);
    assert_eq!(verdicts, vec![Verdict::Clean]);
    assert_eq!(typed[0].ty[arm1 as usize], fn_ptr, "arm1 block must have fn() type");
    assert_eq!(typed[0].ty[arm2 as usize], fn_ptr, "arm2 block must have fn() type");
    assert_eq!(typed[0].adj.get(&f1_path), Some(&vec![Adj::Reify]));
    assert_eq!(typed[0].adj.get(&f2_path), Some(&vec![Adj::Reify]));
    assert_eq!(typed[0].ty[outer_div as usize], ty::UNIT, "outer diverging arm block must coerce to ()");
    assert_eq!(typed[0].ty[inner_div as usize], ty::UNIT, "nested diverging tail block must coerce to ()");
    assert_eq!(typed[0].ty[div_call as usize], ty::NEVER, "leaf diverging call must remain !");
}

/// Passing a non-mutating closure to `struct Deferred<F: FnMut()>(F)` must register `F: FnMut()` -> `FnMut` (1).
#[test]
fn tuple_struct_ctor_fn_mut_bound_infers_closure_kind_fn_mut() {
    use concorde_ty::consts::pk as ppk;
    use concorde_ty::solve_cpu::consts::lk;
    use concorde_ty::solve_cpu::world::Pred;

    let mut tcx = base_tcx();
    let p0 = tcx.mk(tk::PARAM, 0, 0);
    let fn_mut_args = tcx.intern_list(&[p0, ty::UNIT]);
    let test_sig = fn_sig(&mut tcx, &[], ty::UNIT);
    tcx.freeze();

    let mut w = empty_world(5);
    w.preds.push(Pred { kind: ppk::TRAIT, tags: ppk::TAG_PRED, neg: false, a: fn_mut_args, b: 3 });
    w.defs = vec![def(dk::MOD, NONE, 0), def(dk::STRUCT, 0, 0), def(dk::FIELD, 1, 0), def(dk::TRAIT, 0, 0), def(dk::FN, 0, 0)];
    (w.gen_total[1], w.gen_own[1], w.pred_first[1], w.pred_count[1]) = (1, 1, 0, 1);
    (w.ty_of[2], w.gen_total[3], w.lang[3], w.lang_def[lk::FN_MUT as usize - 1], w.ty_of[4]) =
        (p0, 2, lk::FN_MUT as u8, 3, test_sig);

    let mut f = empty_facts(&w);
    for name in ["m", "Deferred", "0", "FnMut", "test"] {
        f.paths.push_child(NONE, name);
    }
    f.ctor[1] = 1;
    f.fields.insert(1, vec![2]);

    let mut cl = 0;
    let b = Ast::fn_body(4, 0, 0, |a, blk, _| {
        a.wrap(k::STMT_SEMI, 0, 0, blk, |a, stmt| {
            a.wrap(k::E_CALL, 0, 0, stmt, |a, call| {
                a.def_path(call, 1);
                cl = a.wrap(k::E_CLOSURE, 0, 0, call, |a, c| { a.node(k::E_TUPLE, 0, 0, c); c });
            });
        });
    });

    let mut lang = Lang::new(&f);
    lang.fn_mut = 3;
    let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b]);
    chk.run();
    assert_eq!(chk.cl_info.get(&cl).map(|i| i.kind), Some(1), "Deferred<F: FnMut()>(|| ()) must infer FnMut");
    assert_eq!(chk.typed_with_verdicts(false).1, vec![Verdict::Clean]);
}

#[test]
fn reborrow_fast_path_and_per_body_deref_proj_caches() {
    let mut tcx = base_tcx();
    let empty = tcx.intern_list(&[]);
    let u32_ty = ty::UINT0 + 2;
    let (ref_str, ref_mut_u32, ref_u32) =
        (tcx.mk(tk::REF, ty::STR, 0), tcx.mk(tk::REF_MUT, u32_ty, 0), tcx.mk(tk::REF, u32_ty, 0));
    let s_adt = tcx.mk(tk::ADT, 1, empty);
    let sig = fn_sig(&mut tcx, &[], ty::UNIT);
    tcx.freeze();

    let mut w = empty_world(5);
    w.defs = vec![def(dk::MOD, NONE, 0), def(dk::STRUCT, 0, 0), def(dk::FN, 0, 0), def(dk::FN, 0, 0), def(dk::ASSOC_TY, 0, 0)];
    (w.ty_of[2], w.ty_of[3]) = (sig, sig);
    let f = empty_facts(&w);
    let mut lang = Lang::new(&f);
    lang.deref_target = 4;

    let make_body = |d: u32| {
        let mut b = Body { def: d, ..Default::default() };
        for _ in 0..3 {
            let n = push(&mut b, k::E_TUPLE, 0, 0, NONE);
            b.size[n as usize] = 1;
        }
        b
    };
    let (b0, b1) = (make_body(2), make_body(3));
    let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b0, &b1]);

    for (i, (from, to, mutable)) in [(ref_str, ref_str, false), (ref_mut_u32, ref_mut_u32, true), (ref_mut_u32, ref_u32, false)].into_iter().enumerate() {
        chk.push(crate::cx::pk::COERCE, 0, i as u32, from, to, crate::cx::cm::PLAIN);
        assert_eq!(chk.fire_coerce(i), crate::fire::Fire::Done);
        assert_eq!(chk.coerce_to.get(&(i as u32)).copied(), Some(to));
        assert_eq!(
            chk.adj.get(&(i as u32)).map(Vec::as_slice),
            Some(&[Adj::Deref { overloaded: false }, Adj::Borrow { mutable }][..])
        );
    }

    let c0 = chk.stats.solver_calls;
    assert_eq!(chk.deref_step(0, s_adt), None);
    let c1 = chk.stats.solver_calls;
    assert!(c1 > c0);
    assert_eq!(chk.deref_step(0, s_adt), None);
    assert_eq!(chk.stats.solver_calls, c1);
    assert_eq!(chk.deref_step(1, s_adt), None);
    assert_eq!(chk.stats.solver_calls, c1);
    chk.bi[1].env = chk.bi[0].env + 1;
    assert_eq!(chk.deref_step(1, s_adt), None);
    assert!(chk.stats.solver_calls > c1);

    let alias = chk.s.tcx.alias(4, &[s_adt]);
    let v_out = chk.fresh();
    let pk = chk.oblig_ok_key(0, 4, &[s_adt], chk.ent(alias)[2]).unwrap();
    chk.proj_cache.insert(pk, (u32_ty, false));
    let idx = chk.pend.len();
    chk.push(crate::cx::pk::PROJ, 0, NONE, alias, v_out, 0);
    let calls_before = chk.stats.solver_calls;
    assert_eq!(chk.fire_proj(idx), crate::fire::Fire::Done);
    assert_eq!(chk.stats.solver_calls, calls_before);
    chk.inf.drain(&mut chk.s.tcx);
    assert_eq!(chk.resolve(v_out), u32_ty);
}

/// `arm_lub` must promote the merged fn pointer to `unsafe fn` when a safe fn item precedes an `unsafe fn` item.
#[test]
fn arm_lub_joins_safe_and_unsafe_fn_items() {
    let mut tcx = base_tcx();
    let u32_ty = ty::UINT0 + 2;
    let safe_fp = fn_sig(&mut tcx, &[u32_ty], u32_ty);
    let unsafe_list = tcx.intern_list(&[fnh::UNSAFE, u32_ty, u32_ty]);
    let unsafe_fp = tcx.mk(tk::FN_PTR, unsafe_list, 0);
    let empty = tcx.intern_list(&[]);
    let (safe_def, unsafe_def) = (tcx.mk(tk::FN_DEF, 1, empty), tcx.mk(tk::FN_DEF, 2, empty));
    let test_sig = fn_sig(&mut tcx, &[], unsafe_fp);
    tcx.freeze();

    let mut w = empty_world(4);
    w.defs = vec![def(dk::MOD, NONE, 0), def(dk::FN, 0, 1), def(dk::FN, 0, 2), def(dk::FN, 0, 3)];
    (w.ty_of[1], w.ty_of[2], w.ty_of[3]) = (safe_fp, unsafe_fp, test_sig);
    let f = empty_facts(&w);
    let lang = Lang::new(&f);
    let b = Ast::fn_body(3, 3, 0, |_, _, _| {});

    let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b]);
    let target = chk.fresh();
    let i0 = chk.pend.len();
    chk.push(crate::cx::pk::COERCE, 0, 0, safe_def, target, crate::cx::cm::ARM);
    chk.push(crate::cx::pk::COERCE, 0, 1, unsafe_def, target, crate::cx::cm::ARM);
    assert_eq!(chk.arm_lub(i0), Some(unsafe_fp));
}

/// `&T -> &mut T` and `&T -> *mut T` must be rejected; `&mut T -> &T` / `&T -> *const T` stay clean.
#[test]
fn rejects_ref_to_mut_ref_and_ref_to_mut_ptr_coercion() {
    let mut tcx = base_tcx();
    let i32_ty = ty::INT0 + 2;
    let (r_imm, r_mut) = (tcx.mk(tk::REF, i32_ty, 0), tcx.mk(tk::REF_MUT, i32_ty, 0));
    let (p_imm, p_mut) = (tcx.mk(tk::PTR_CONST, i32_ty, 0), tcx.mk(tk::PTR_MUT, i32_ty, 0));
    let sig = fn_sig(&mut tcx, &[], ty::UNIT);
    tcx.freeze();

    let mut w = empty_world(2);
    w.defs = vec![def(dk::MOD, NONE, 0), def(dk::FN, 0, 0)];
    w.ty_of[1] = sig;
    let f = empty_facts(&w);
    let lang = Lang::new(&f);
    let b = Ast::fn_body(1, 0, 0, |_, _, _| {});

    assert_coerces(
        &f,
        &w,
        &tcx,
        &lang,
        &b,
        &[
            (r_imm, r_mut, false),
            (r_imm, p_mut, false),
            (r_mut, r_imm, true),
            (r_imm, p_imm, true),
            (r_mut, p_mut, true),
            (r_mut, p_imm, true),
        ],
        |_| {},
    );
}

/// P0 #4: `pin_coerce` requires `pin_ergonomics`, never upgrades `&` to `&mut`, and requires `T: Unpin` when
/// wrapping or unwrapping `Pin`.
#[test]
fn pin_coerce_rejects_unsound_and_requires_unpin_and_feature() {
    const LK_UNPIN_IDX: usize = 20;

    let mut tcx = base_tcx();
    let empty = tcx.intern_list(&[]);
    let not_unpin = tcx.mk(tk::ADT, 2, empty);
    let is_unpin = tcx.mk(tk::ADT, 3, empty);
    let r_nu = tcx.mk(tk::REF, not_unpin, 0);
    let rm_nu = tcx.mk(tk::REF_MUT, not_unpin, 0);
    let pin_r_nu = tcx.adt(1, &[r_nu]);
    let pin_rm_nu = tcx.adt(1, &[rm_nu]);
    let rm_iu = tcx.mk(tk::REF_MUT, is_unpin, 0);
    let pin_rm_iu = tcx.adt(1, &[rm_iu]);
    let unpin_args = tcx.intern_list(&[is_unpin]);
    let sig = fn_sig(&mut tcx, &[], ty::UNIT);
    tcx.freeze();

    let simp_iu = simp_of(&tcx, is_unpin);
    let mut w = empty_world(7);
    w.defs = vec![
        def(dk::MOD, NONE, 0),
        def(dk::STRUCT, 0, 0), // 1: Pin
        def(dk::STRUCT, 0, 0), // 2: NotUnpin
        def(dk::STRUCT, 0, 0), // 3: IsUnpin
        def(dk::TRAIT, 0, 0),  // 4: Unpin
        def(dk::IMPL, 0, 0),   // 5: impl Unpin for IsUnpin
        def(dk::FN, 0, 0),     // 6: fn
    ];
    (w.gen_total[1], w.gen_own[1]) = (1, 1);
    w.gen_total[4] = 1;
    w.lang[4] = (LK_UNPIN_IDX + 1) as u8;
    w.lang_def[LK_UNPIN_IDX] = 4;
    (w.impl_trait[5], w.ty_of[5], w.ty_of[6]) = (4, is_unpin, sig);
    w.impls.push(impl_rec(5, 4, is_unpin, simp_iu, unpin_args));
    w.tent = vec![[4, simp_iu, 0]];
    w.tseg[4] = [0, NONE, 1];

    let mut f = empty_facts(&w);
    f.krate = vec![0; 7];
    f.crate_features = vec![vec![]];
    let b = Ast::fn_body(6, 0, 0, |_, _, _| {});

    // Without `pin_ergonomics`, ALL Pin coercions must fail.
    let mut lang = Lang::new(&f);
    lang.pin = 1;
    assert_coerces(&f, &w, &tcx, &lang, &b, &[(pin_rm_nu, pin_r_nu, false), (pin_rm_iu, rm_iu, false), (rm_iu, pin_rm_iu, false)], |_| {});

    // With `pin_ergonomics`: reject `& -> &mut` and `!Unpin` unpinning/pinning; allow `Pin<&mut T> -> Pin<&T>` and `Unpin`.
    f.crate_features = vec![vec!["pin_ergonomics".into()]];
    let mut lang = Lang::new(&f);
    lang.pin = 1;
    assert_coerces(
        &f,
        &w,
        &tcx,
        &lang,
        &b,
        &[
            (pin_r_nu, rm_nu, false),     // Pin<&T> -> &mut T (mutability upgrade)
            (r_nu, pin_rm_nu, false),     // &T -> Pin<&mut T> (mutability upgrade)
            (pin_r_nu, pin_rm_nu, false), // Pin<&T> -> Pin<&mut T> (mutability upgrade)
            (pin_rm_nu, rm_nu, false),    // Pin<&mut !Unpin> -> &mut !Unpin (missing Unpin)
            (rm_nu, pin_rm_nu, false),    // &mut !Unpin -> Pin<&mut !Unpin> (missing Unpin)
            (pin_rm_nu, pin_r_nu, true),  // Pin<&mut !Unpin> -> Pin<&!Unpin> (ReborrowPin)
            (pin_rm_iu, rm_iu, true),     // Pin<&mut Unpin> -> &mut Unpin
            (rm_iu, pin_rm_iu, true),     // &mut Unpin -> Pin<&mut Unpin>
        ],
        |_| {},
    );
}

/// Fn-item and closure-to-fn-ptr coercions must enforce safety, ABI, variadicity, captures, and arity.
#[test]
fn rejects_unsound_fn_item_and_closure_to_fn_ptr_coercions() {
    let mut tcx = base_tcx();
    let empty = tcx.intern_list(&[]);
    let u8_ty = ty::UINT0;
    let safe_fp = fn_sig(&mut tcx, &[], ty::UNIT);
    let safe_1_fp = fn_sig(&mut tcx, &[u8_ty], ty::UNIT);
    let unsafe_list = tcx.intern_list(&[fnh::UNSAFE, ty::UNIT]);
    let unsafe_fp = tcx.mk(tk::FN_PTR, unsafe_list, 0);
    let c_list = tcx.intern_list(&[1 << fnh::ABI_SHIFT, ty::UNIT]);
    let c_fp = tcx.mk(tk::FN_PTR, c_list, 0);
    let c_var_list = tcx.intern_list(&[(1 << fnh::ABI_SHIFT) | fnh::VARIADIC, ty::UNIT]);
    let c_var_fp = tcx.mk(tk::FN_PTR, c_var_list, 0);
    let safe_def = tcx.mk(tk::FN_DEF, 1, empty);
    let unsafe_def = tcx.mk(tk::FN_DEF, 2, empty);
    let c_def = tcx.mk(tk::FN_DEF, 3, empty);
    let c_var_def = tcx.mk(tk::FN_DEF, 4, empty);
    let cl_args = tcx.intern_list(&[ty::INT0, safe_fp, ty::UNIT]);
    let cl_free = tcx.mk(tk::CLOSURE, 100, cl_args);
    let cl_cap = tcx.mk(tk::CLOSURE, 101, cl_args);
    tcx.freeze();

    let mut w = empty_world(6);
    w.defs = vec![
        def(dk::MOD, NONE, 0),
        def(dk::FN, 0, 0),
        def(dk::FN, 0, 0),
        def(dk::FN, 0, 0),
        def(dk::FN, 0, 0),
        def(dk::FN, 0, 0),
    ];
    (w.ty_of[1], w.ty_of[2], w.ty_of[3], w.ty_of[4], w.ty_of[5]) = (safe_fp, unsafe_fp, c_fp, c_var_fp, safe_fp);
    let f = empty_facts(&w);
    let lang = Lang::new(&f);
    let b = Ast::fn_body(5, 0, 0, |_, _, _| {});

    assert_coerces(
        &f,
        &w,
        &tcx,
        &lang,
        &b,
        &[
            (unsafe_def, safe_fp, false), // unsafe fn -> safe fn
            (c_def, safe_fp, false),      // extern "C" fn -> Rust fn
            (c_var_def, c_fp, false),     // variadic -> non-variadic
            (safe_def, unsafe_fp, true),  // safe fn -> unsafe fn
            (c_def, c_fp, true),          // extern "C" fn -> extern "C" fn
            (cl_cap, safe_fp, false),     // capturing closure -> fn()
            (cl_free, safe_1_fp, false),  // wrong arity closure -> fn(u8)
            (cl_free, c_fp, false),       // closure -> extern "C" fn()
            (cl_free, safe_fp, true),     // non-capturing closure -> fn()
            (cl_free, unsafe_fp, true),   // non-capturing closure -> unsafe fn()
        ],
        |chk| {
            chk.cl_upvars.insert(100, false);
            chk.cl_upvars.insert(101, true);
        },
    );
}

/// P0 #6: eager unsatisfied trait bounds (`E0277`), value-to-`!` coercions, invalid casts, and unrelated errors in
/// bodies touching `{unsupported:}` must NOT be silently accepted.
#[test]
fn rejects_eager_oblig_value_to_never_invalid_casts_and_keeps_unrelated_errors() {
    use concorde_ty::consts::pk as ppk;
    use concorde_ty::solve_cpu::world::Pred;

    let mut tcx = base_tcx();
    let empty = tcx.intern_list(&[]);
    let u8_ty = ty::UINT0;
    let i32_ty = ty::INT0 + 2;
    let f64_ty = ty::FLOAT0 + 2;
    let p0 = tcx.mk(tk::PARAM, 0, 0);
    let no_ty = tcx.mk(tk::ADT, 1, empty);
    let tr_args = tcx.intern_list(&[p0]);
    let req_sig = fn_sig(&mut tcx, &[p0], ty::UNIT);
    let never_sig = fn_sig(&mut tcx, &[], ty::NEVER);
    let unit_sig = fn_sig(&mut tcx, &[], ty::UNIT);
    let r_i32 = tcx.mk(tk::REF, i32_ty, 0);
    let pm_i32 = tcx.mk(tk::PTR_MUT, i32_ty, 0);
    let pc_i32 = tcx.mk(tk::PTR_CONST, i32_ty, 0);
    let unsup_ty = tcx.mk(tk::ERROR, 1, 0);
    tcx.freeze();

    let mut w = empty_world(6);
    w.preds.push(Pred { kind: ppk::TRAIT, tags: ppk::TAG_PRED, neg: false, a: tr_args, b: 2 });
    w.defs = vec![
        def(dk::MOD, NONE, 0),
        def(dk::STRUCT, 0, 0), // 1: No
        def(dk::TRAIT, 0, 0),  // 2: MyTrait
        def(dk::FN, 0, 0),     // 3: fn req<T: MyTrait>(_: T)
        def(dk::FN, 0, 0),     // 4: fn div() -> !
        def(dk::FN, 0, 0),     // 5: fn test()
    ];
    w.gen_total[2] = 1;
    (w.gen_total[3], w.gen_own[3], w.pred_first[3], w.pred_count[3], w.ty_of[3]) = (1, 1, 0, 1, req_sig);
    (w.ty_of[4], w.ty_of[5]) = (never_sig, unit_sig);
    let mut f = empty_facts(&w);
    for name in ["m", "No", "MyTrait", "req", "div", "test"] {
        f.paths.push_child(NONE, name);
    }
    let lang = Lang::new(&f);

    // 1. Eager E0277: `No: MyTrait` does not hold -> strict Verdict::TypeError.
    let b_oblig = Ast::fn_body(5, 0, 0, |_, _, _| {});
    let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx.clone()), &lang, vec![&b_oblig]);
    let l = chk.s.tcx.intern_list(&[no_ty]);
    chk.push(crate::cx::pk::OBLIG, 0, 0, 2, l, 0);
    chk.run();
    let (_, v) = chk.typed_with_verdicts(false);
    assert!(matches!(&v[0], Verdict::TypeError(m) if m.contains("not satisfied")), "expected E0277, got {:?}", v[0]);

    // 2. Value -> `!` coercion (`5u8` where `!` is expected) -> strict Verdict::TypeError.
    let b_nev = Ast::fn_body(4, 0, 0, |a, blk, _| {
        a.wrap(k::STMT_EXPR, 0, 0, blk, |a, st| {
            let n = a.lit(st, lit::INT, 5);
            a.0.suffix[n as usize] = 0;
        });
    });
    f.syms.push("u8".into());
    let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx.clone()), &lang, vec![&b_nev]);
    chk.run();
    let (_, v) = chk.typed_with_verdicts(false);
    assert!(matches!(v[0], Verdict::TypeError(_)), "expected value->! TypeError, got {:?}", v[0]);

    // 3. Invalid CPU casts (`bool as f64`, `i32 as bool`, `i32 as char`, `&i32 as *mut i32`) rejected; valid accepted.
    let mut b_cast = Body { def: 5, ..Default::default() };
    let cast_node = push(&mut b_cast, k::E_CAST, 0, 0, NONE);
    let op_node = push(&mut b_cast, k::E_TUPLE, 0, 0, cast_node);
    b_cast.size[cast_node as usize] = 2;
    b_cast.size[op_node as usize] = 1;
    for (from, to, expect_ok) in [
        (ty::BOOL, f64_ty, false),
        (i32_ty, ty::BOOL, false),
        (i32_ty, ty::CHAR, false),
        (r_i32, pm_i32, false),
        (u8_ty, ty::CHAR, true),
        (i32_ty, f64_ty, true),
        (r_i32, pc_i32, true),
    ] {
        let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx.clone()), &lang, vec![&b_cast]);
        chk.ty[op_node as usize] = from;
        chk.ty[cast_node as usize] = to;
        let idx = chk.pend.len();
        chk.push(crate::cx::pk::CAST, 0, cast_node, to, 0, 0);
        assert_eq!(chk.fire_cast(idx), crate::fire::Fire::Done);
        let (_, v) = chk.typed_with_verdicts(false);
        if expect_ok {
            assert_eq!(v, vec![Verdict::Clean], "expected clean cast {from} as {to}");
        } else {
            assert!(matches!(v[0], Verdict::TypeError(_)), "expected invalid cast TypeError for {from} as {to}, got {:?}", v[0]);
        }
    }

    // 4. Unrelated real error is NOT silenced when the same body also has an `{unsupported:}` error.
    let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx.clone()), &lang, vec![&b_oblig]);
    chk.type_err(0, crate::errors::ek::MISMATCH, 0, unsup_ty, u8_ty);
    chk.type_err(0, crate::errors::ek::MISMATCH, 0, ty::BOOL, u8_ty);
    let (_, v) = chk.typed_with_verdicts(false);
    assert!(matches!(v[0], Verdict::TypeError(_)), "unrelated error must not be silenced, got {:?}", v[0]);
}

/// `coerce_unsized_holds` must evaluate `where` clauses (not header-only select), so `Pin<&i32> -> Pin<&mut i32>`
/// cannot bypass checking via `impl<P: CoerceUnsized<U>, U> CoerceUnsized<Pin<U>> for Pin<P>`.
#[test]
fn coerce_unsized_evaluates_where_clauses_rejects_pin_ref_to_mut() {
    use concorde_ty::consts::pk as ppk;
    use concorde_ty::solve_cpu::consts::lk;
    use concorde_ty::solve_cpu::world::Pred;

    let mut tcx = base_tcx();
    let i32_ty = ty::INT0 + 2;
    let p0 = tcx.mk(tk::PARAM, 0, 0);
    let p1 = tcx.mk(tk::PARAM, 1, 0);
    let pin_p0 = tcx.adt(1, &[p0]);
    let pin_p1 = tcx.adt(1, &[p1]);
    let cu_pin_args = tcx.intern_list(&[pin_p0, pin_p1]);
    let cu_where_args = tcx.intern_list(&[p0, p1]);
    let r_i32 = tcx.mk(tk::REF, i32_ty, 0);
    let rm_i32 = tcx.mk(tk::REF_MUT, i32_ty, 0);
    let pin_r = tcx.adt(1, &[r_i32]);
    let pin_rm = tcx.adt(1, &[rm_i32]);
    let sig = fn_sig(&mut tcx, &[], ty::UNIT);
    tcx.freeze();

    let simp_pin = simp_of(&tcx, pin_p0);
    let mut w = empty_world(5);
    w.preds.push(Pred { kind: ppk::TRAIT, tags: ppk::TAG_PRED, neg: false, a: cu_where_args, b: 2 });
    w.defs = vec![
        def(dk::MOD, NONE, 0),
        def(dk::STRUCT, 0, 0), // 1: Pin<P>
        def(dk::TRAIT, 0, 0),  // 2: CoerceUnsized<U>
        def(dk::IMPL, 0, 0),   // 3: impl<P, U> CoerceUnsized<Pin<U>> for Pin<P> where P: CoerceUnsized<U>
        def(dk::FN, 0, 0),     // 4: fn test()
    ];
    (w.gen_total[1], w.gen_own[1]) = (1, 1);
    w.gen_total[2] = 2;
    w.lang[2] = lk::COERCE_UNSIZED as u8;
    w.lang_def[lk::COERCE_UNSIZED as usize - 1] = 2;
    (w.gen_total[3], w.gen_own[3], w.impl_trait[3], w.ty_of[3]) = (2, 2, 2, pin_p0);
    (w.pred_first[3], w.pred_count[3], w.ty_of[4]) = (0, 1, sig);
    w.impls.push(impl_rec(3, 2, pin_p0, simp_pin, cu_pin_args));
    w.tent = vec![[2, simp_pin, 0]];
    w.tseg[2] = [0, NONE, 1];

    let f = empty_facts(&w);
    let mut lang = Lang::new(&f);
    lang.pin = 1;
    let b = Ast::fn_body(4, 0, 0, |_, _, _| {});
    let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b]);
    chk.push(crate::cx::pk::COERCE, 0, 0, pin_r, pin_rm, crate::cx::cm::PLAIN);
    chk.run();
    let (_, v) = chk.typed_with_verdicts(false);
    assert!(matches!(v[0], Verdict::TypeError(_)), "Pin<&i32> -> Pin<&mut i32> must fail, got {:?}", v[0]);
}

/// Wave 51: `E_FORMAT_ARGS` checks `Display`/`Debug`/etc. obligations and dynamic width `usize`.
#[test]
fn format_args_checks_display_debug_and_usize_width() {
    let mut tcx = base_tcx();
    let empty = tcx.intern_list(&[]);
    let no_fmt = tcx.mk(tk::ADT, 1, empty);
    let ok_fmt = tcx.mk(tk::ADT, 2, empty);
    let args_adt = tcx.mk(tk::ADT, 3, empty);
    let disp_args = tcx.intern_list(&[ok_fmt]);
    let sig_bad = fn_sig(&mut tcx, &[no_fmt], args_adt);
    let sig_ok = fn_sig(&mut tcx, &[ok_fmt, ty::UINT0 + 5], args_adt);
    tcx.freeze();

    let simp_ok = simp_of(&tcx, ok_fmt);
    let mut w = empty_world(9);
    w.defs = vec![
        def(dk::MOD, NONE, 0),
        def(dk::STRUCT, 0, 0), // 1: NoFmt
        def(dk::STRUCT, 0, 0), // 2: OkFmt
        def(dk::STRUCT, 0, 0), // 3: Arguments
        def(dk::TRAIT, 0, 0),  // 4: Display
        def(dk::TRAIT, 0, 0),  // 5: Debug
        def(dk::IMPL, 0, 0),   // 6: impl Display for OkFmt
        def(dk::FN, 0, 0),     // 7: fn bad(x: NoFmt) -> Arguments
        def(dk::FN, 0, 0),     // 8: fn ok(x: OkFmt, w: usize) -> Arguments
    ];
    (w.gen_total[4], w.gen_total[5]) = (1, 1);
    (w.impl_trait[6], w.ty_of[6], w.ty_of[7], w.ty_of[8]) = (4, ok_fmt, sig_bad, sig_ok);
    w.impls.push(impl_rec(6, 4, ok_fmt, simp_ok, disp_args));
    w.tent = vec![[4, simp_ok, 0]];
    w.tseg[4] = [0, NONE, 1];

    let mut f = empty_facts(&w);
    for name in ["m", "NoFmt", "OkFmt", "Arguments", "Display", "Debug", "impl_disp", "bad", "ok"] {
        f.paths.push_child(NONE, name);
    }
    let mut lang = Lang::new(&f);
    lang.arguments = 3;
    lang.fmt_traits[0] = 4; // Display
    lang.fmt_traits[1] = 5; // Debug

    // Bad: NoFmt with Display requirement -> strict E0277.
    let mut fmt_node = 0;
    let mut b_bad = Ast::fn_body(7, 0, 1, |a, blk, ps| {
        a.wrap(k::STMT_EXPR, 0, 0, blk, |a, st| {
            fmt_node = a.wrap(k::E_FORMAT_ARGS, 0, 0, st, |a, fa| {
                a.local(fa, ps[0]);
                fa
            });
        });
    });
    b_bad.fmt_reqs.push((fmt_node, 0, 0));
    let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx.clone()), &lang, vec![&b_bad]);
    chk.run();
    let (typed, v) = chk.typed_with_verdicts(false);
    assert!(matches!(&v[0], Verdict::TypeError(m) if m.contains("not satisfied")), "got {:?}", v[0]);
    assert_eq!(crate::errors::ek::code(typed[0].errors[0].kind), Some("E0277"));

    // Good: OkFmt with Display + usize dynamic width -> Clean.
    let mut fmt_node_ok = 0;
    let mut b_ok = Ast::fn_body(8, 0, 2, |a, blk, ps| {
        a.wrap(k::STMT_EXPR, 0, 0, blk, |a, st| {
            fmt_node_ok = a.wrap(k::E_FORMAT_ARGS, 0, 0, st, |a, fa| {
                a.local(fa, ps[0]);
                a.local(fa, ps[1]);
                fa
            });
        });
    });
    b_ok.fmt_reqs.push((fmt_node_ok, 0, 0));
    b_ok.fmt_reqs.push((fmt_node_ok, 1, crate::ast::FMT_USIZE));
    let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b_ok]);
    chk.run();
    assert_eq!(chk.typed_with_verdicts(false).1, vec![Verdict::Clean]);
}

/// Wave 51: normal user errors (`NO_METHOD`, `UNRESOLVED`, `NO_FIELD`, `NO_STRUCT_FIELD`) drop `unsupported:`,
/// attach rustc error codes, never leak raw AST kind names, and suppress cascade errors in the same body.
#[test]
fn diagnostics_polish_codes_no_unsupported_and_cascade_suppression() {
    use crate::errors::{ek, human_node_kind};

    assert_eq!(ek::code(ek::MISMATCH), Some("E0308"));
    assert_eq!(ek::code(ek::OBLIG), Some("E0277"));
    assert_eq!(ek::code(ek::NO_METHOD), Some("E0599"));
    assert_eq!(ek::code(ek::UNRESOLVED), Some("E0425"));
    assert_eq!(ek::code(ek::NO_FIELD), Some("E0609"));
    assert_eq!(ek::code(ek::NO_STRUCT_FIELD), Some("E0560"));
    assert_eq!(ek::code(ek::ARGS), Some("E0061"));
    assert!(!human_node_kind(k::E_TRY).contains("E_"));
    assert!(!human_node_kind(k::PAT_IDENT).contains("PAT_"));
    assert!(!human_node_kind(k::E_CALL).contains("E_"));

    let mut tcx = base_tcx();
    let empty = tcx.intern_list(&[]);
    let s_ty = tcx.mk(tk::ADT, 1, empty);
    let sig = fn_sig(&mut tcx, &[s_ty], ty::UNIT);
    tcx.freeze();

    let mut w = empty_world(3);
    w.defs = vec![def(dk::MOD, NONE, 0), def(dk::STRUCT, 0, 0), def(dk::FN, 0, 0)];
    w.ty_of[2] = sig;
    let mut f = empty_facts(&w);
    for name in ["m", "MyStruct", "test"] {
        f.paths.push_child(NONE, name);
    }
    f.syms = vec!["bogus".into(), "nope".into(), "missing_var".into()];
    let lang = Lang::new(&f);

    // Chained missing method `x.bogus().nope()` must report ONE clean E0599 without `unsupported:` or cascades.
    let b_meth = Ast::fn_body(2, 0, 1, |a, blk, ps| {
        a.wrap(k::STMT_SEMI, 0, 0, blk, |a, st| {
            a.wrap(k::E_METHOD, 0, 0, st, |a, m2| {
                a.wrap(k::E_METHOD, 0, 0, m2, |a, m1| {
                    a.local(m1, ps[0]);
                    a.node(k::PATH_SEG, 0, 0, m1);
                });
                a.node(k::PATH_SEG, 0, 1, m2);
            });
        });
    });
    let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx.clone()), &lang, vec![&b_meth]);
    chk.run();
    let (typed, v) = chk.typed_with_verdicts(false);
    assert!(matches!(v[0], Verdict::TypeError(_)), "expected TypeError, got {:?}", v[0]);
    assert_eq!(typed[0].errors.len(), 1, "chained missing method must not cascade: {:?}", typed[0].errors);
    assert_eq!(ek::code(typed[0].errors[0].kind), Some("E0599"));
    assert!(!typed[0].errors[0].msg.contains("unsupported:"), "{}", typed[0].errors[0].msg);
    assert!(typed[0].errors[0].msg.contains("no method named `bogus`"), "{}", typed[0].errors[0].msg);

    // Unresolved path must report E0425 without `unsupported:` or `(res ..., words ...)`.
    let b_unres = Ast::fn_body(2, 0, 1, |a, blk, _| {
        a.wrap(k::STMT_SEMI, 0, 0, blk, |a, st| {
            a.wrap(k::E_PATH, 0, 0, st, |a, p| {
                a.node(k::PATH_SEG, 0, 2, p);
            });
        });
    });
    let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b_unres]);
    chk.run();
    let (typed, v) = chk.typed_with_verdicts(false);
    assert!(matches!(v[0], Verdict::TypeError(_)), "expected TypeError, got {:?}", v[0]);
    assert_eq!(typed[0].errors.len(), 1, "unresolved path must not cascade: {:?}", typed[0].errors);
    assert_eq!(ek::code(typed[0].errors[0].kind), Some("E0425"));
    assert!(typed[0].errors[0].msg.contains("cannot find value `missing_var`"));
    assert!(!typed[0].errors[0].msg.contains("words"));
}

/// Wave 51: `unsize_hint` emits auto-trait obligations for `dyn Trait + Send`, and `is_upcast` rejects adding
/// an unproven `+ Send` auto trait during trait upcasting.
#[test]
fn unsize_and_upcast_enforce_dyn_auto_traits() {
    use concorde_ty::consts::pk as ppk;
    use concorde_ty::solve_cpu::consts::dyf;
    use concorde_ty::solve_cpu::world::Pred;

    let mut tcx = base_tcx();
    let empty = tcx.intern_list(&[]);
    let self_list = tcx.intern_list(&[ty::SELF_PARAM]);
    let s_ty = tcx.mk(tk::ADT, 1, empty);
    let l_sub = tcx.intern_list(&[2, 0, 0, 0]);
    let l_super_send = tcx.intern_list(&[3, 1, 4, 0, 0]);
    let l_sub_send = tcx.intern_list(&[2, 1, 4, 0, 0]);
    let dyn_sub = tcx.mk(tk::DYN, l_sub, 0);
    let dyn_super_send = tcx.mk(tk::DYN, l_super_send, 0);
    let dyn_sub_send = tcx.mk(tk::DYN, l_sub_send, 0);
    let sig = fn_sig(&mut tcx, &[], ty::UNIT);
    tcx.freeze();

    let mut w = empty_world(6);
    w.defs = vec![
        def(dk::MOD, NONE, 0),
        def(dk::STRUCT, 0, 0), // 1: S
        def(dk::TRAIT, 0, 0),  // 2: Sub: Super
        def(dk::TRAIT, 0, 0),  // 3: Super
        def(dk::TRAIT, 0, 0),  // 4: Send (auto)
        def(dk::FN, 0, 0),     // 5: fn test
    ];
    w.gen_total[2] = 1;
    w.gen_total[3] = 1;
    w.dflags[4] = dyf::AUTO;
    w.preds.push(Pred { kind: ppk::TRAIT, tags: ppk::TAG_PRED | ppk::TAG_SUPER, neg: false, a: self_list, b: 3 });
    w.pred_first[2] = 0;
    w.pred_count[2] = 1;
    w.ty_of[5] = sig;
    let f = empty_facts(&w);
    let lang = Lang::new(&f);
    let b = Ast::fn_body(5, 0, 0, |_, _, _| {});

    let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b]);
    let before = chk.pend.len();
    chk.unsize_hint(0, s_ty, dyn_super_send);
    let pushed_send = chk.pend[before..].iter().any(|p| p.kind == crate::cx::pk::OBLIG && p.a == 4);
    assert!(pushed_send, "unsize_hint to `dyn Super + Send` must emit `Send` obligation");
    assert!(chk.is_upcast(dyn_sub_send, dyn_super_send), "dyn Sub + Send -> dyn Super + Send is valid");
    assert!(!chk.is_upcast(dyn_sub, dyn_super_send), "dyn Sub -> dyn Super + Send must be rejected");
    assert!(!chk.is_upcast(dyn_super_send, dyn_sub_send), "dyn Super + Send -> dyn Sub + Send downcast must be rejected");
}

/// Wave 51: post-`Completer` auto-trait re-check catches a closure capturing a `!Send` local when passed to
/// `fn req_send<F: Send>(_: F)` (modeling `std::thread::spawn(move || drop(rc))`).
#[test]
fn closure_post_capture_auto_trait_recheck_rejects_non_send_capture() {
    use concorde_ty::consts::pk as ppk;
    use concorde_ty::solve_cpu::consts::dyf;
    use concorde_ty::solve_cpu::world::Pred;

    let mut tcx = base_tcx();
    let empty = tcx.intern_list(&[]);
    let p0 = tcx.mk(tk::PARAM, 0, 0);
    let not_send = tcx.mk(tk::ADT, 1, empty);
    let send_p0 = tcx.intern_list(&[p0]);
    let send_ns = tcx.intern_list(&[not_send]);
    let req_sig = fn_sig(&mut tcx, &[p0], ty::UNIT);
    let test_sig = fn_sig(&mut tcx, &[not_send], ty::UNIT);
    tcx.freeze();

    let simp_ns = simp_of(&tcx, not_send);
    let mut w = empty_world(6);
    w.preds.push(Pred { kind: ppk::TRAIT, tags: ppk::TAG_PRED, neg: false, a: send_p0, b: 2 });
    w.defs = vec![
        def(dk::MOD, NONE, 0),
        def(dk::STRUCT, 0, 0), // 1: NotSend
        def(dk::TRAIT, 0, 0),  // 2: Send (auto)
        def(dk::IMPL, 0, 0),   // 3: impl !Send for NotSend
        def(dk::FN, 0, 0),     // 4: fn req_send<F: Send>(_: F)
        def(dk::FN, 0, 0),     // 5: fn test(x: NotSend)
    ];
    w.dflags[2] = dyf::AUTO;
    w.gen_total[2] = 1;
    (w.impl_trait[3], w.ty_of[3]) = (2, not_send);
    let mut neg_im = impl_rec(3, 2, not_send, simp_ns, send_ns);
    neg_im.flags |= concorde_ty::index::iflag::NEG;
    w.impls.push(neg_im);
    w.tent = vec![[2, simp_ns, 0]];
    w.tseg[2] = [0, NONE, 1];
    (w.gen_total[4], w.gen_own[4], w.pred_first[4], w.pred_count[4], w.ty_of[4]) = (1, 1, 0, 1, req_sig);
    w.ty_of[5] = test_sig;

    let mut f = empty_facts(&w);
    for name in ["m", "NotSend", "Send", "neg_impl", "req_send", "test"] {
        f.paths.push_child(NONE, name);
    }
    let lang = Lang::new(&f);

    let b = Ast::fn_body(5, 0, 1, |a, blk, ps| {
        a.wrap(k::STMT_SEMI, 0, 0, blk, |a, st| {
            a.wrap(k::E_CALL, 0, 0, st, |a, call| {
                a.def_path(call, 4);
                a.wrap(k::E_CLOSURE, k::F_MOVE, 0, call, |a, cl| {
                    a.wrap(k::E_BLOCK, 0, 0, cl, |a, cblk| {
                        a.wrap(k::STMT_SEMI, 0, 0, cblk, |a, cs| {
                            a.local(cs, ps[0]);
                        });
                    });
                });
            });
        });
    });

    let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b]);
    chk.run();
    let (typed, v) = chk.typed_with_verdicts(false);
    assert!(matches!(&v[0], Verdict::TypeError(m) if m.contains("not satisfied")), "expected !Send E0277, got {:?}", v[0]);
    assert_eq!(crate::errors::ek::code(typed[0].errors[0].kind), Some("E0277"));
}

/// Wave 52 (`derive_where`): `deref_step` must autoderef through `dyn Trait` when `Trait: Deref<Target = U>`.
#[test]
fn deref_step_autoderefs_through_dyn_trait_with_deref_supertrait() {
    use concorde_ty::consts::pk as ppk;
    use concorde_ty::solve_cpu::consts::lk;
    use concorde_ty::solve_cpu::world::Pred;

    let mut tcx = base_tcx();
    let empty = tcx.intern_list(&[]);
    let p0 = tcx.mk(tk::PARAM, 0, 0);
    let target_ty = tcx.mk(tk::ADT, 1, empty);
    let deref_self = tcx.intern_list(&[p0]);
    let deref_alias = tcx.alias(3, &[p0]);
    let dyn_list = tcx.intern_list(&[4, 0, 0, 0]);
    let dyn_tr = tcx.mk(tk::DYN, dyn_list, 0);
    let sig = fn_sig(&mut tcx, &[], ty::UNIT);
    tcx.freeze();

    let mut w = empty_world(6);
    w.preds = vec![
        Pred { kind: ppk::TRAIT, tags: ppk::TAG_SUPER, neg: false, a: deref_self, b: 2 },
        Pred { kind: ppk::PROJ, tags: ppk::TAG_SUPER, neg: false, a: deref_alias, b: target_ty },
    ];
    w.defs = vec![
        def(dk::MOD, NONE, 0),
        def(dk::STRUCT, 0, 0),   // 1: Target
        def(dk::TRAIT, 0, 0),    // 2: Deref
        def(dk::ASSOC_TY, 2, 0), // 3: Deref::Target
        def(dk::TRAIT, 0, 0),    // 4: TraitImpl: Deref<Target = Target>
        def(dk::FN, 0, 0),       // 5: fn test
    ];
    w.gen_total[2] = 1;
    w.lang[2] = 31; // `LANG[30] == "deref"`
    w.lang_def[30] = 2;
    (w.gen_total[4], w.pred_first[4], w.pred_count[4]) = (1, 0, 2);
    w.ty_of[5] = sig;

    let f = empty_facts(&w);
    let mut lang = Lang::new(&f);
    (lang.deref, lang.deref_target) = (2, 3);
    let b = Ast::fn_body(5, 0, 0, |_, _, _| {});
    let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b]);
    assert_eq!(
        chk.deref_step(0, dyn_tr),
        Some((target_ty, true)),
        "deref_step must resolve `<dyn TraitImpl as Deref>::Target` to `Target` (overloaded)"
    );
    let _ = lk::SIZED;
}

/// Wave 52C (`rustc 1.99.1`): unannotated `try { opt?; }` infers `Option<()>`, `dk::FOREIGN_TY` works in
/// `rel_prefix`, `open_opaques` preserves nested assoc-type projections, and `Box<[T; 0]>` coerces to `Box<[T]>`.
#[test]
fn wave52c_try_block_foreign_prefix_nested_opaque_and_box_lub() {
    use concorde_ty::consts::{ck, pk as ppk};
    use concorde_ty::solve_cpu::world::Pred;

    let mut tcx = base_tcx();
    let (u32_ty, usize_ty) = (ty::UINT0 + 2, ty::UINT0 + 5);
    let p0 = tcx.mk(tk::PARAM, 0, 0);
    let opt_u32 = tcx.adt(1, &[u32_ty]);
    let opt_p0 = tcx.adt(1, &[p0]);
    let opt_try_args = tcx.intern_list(&[opt_p0]);
    let box_arr0 = {
        let z = tcx.intern_list(&[ck::VALUE, usize_ty, 0, 0]);
        let arr = tcx.mk(tk::ARRAY, u32_ty, z);
        tcx.adt(6, &[arr])
    };
    let box_slice = {
        let sl = tcx.mk(tk::SLICE, u32_ty, 0);
        tcx.adt(6, &[sl])
    };
    let sig_try = fn_sig(&mut tcx, &[opt_u32], ty::UNIT);
    // Def 8 = opaque `{opaque#0}` of fn 7 with nested projection `<<O as Iter>::Item as Iter>::Item = u32`.
    let opq = tcx.mk_list_ty(tk::ALIAS_OPAQUE, 8, &[]);
    let opq_iter = tcx.intern_list(&[opq]);
    let opq_item = tcx.alias(10, &[opq]);
    let opq_item_iter = tcx.intern_list(&[opq_item]);
    let opq_item_item = tcx.alias(10, &[opq_item]);
    let sig_opq = fn_sig(&mut tcx, &[], opq);
    tcx.freeze();

    let mut w = empty_world(12);
    w.preds = vec![
        Pred { kind: ppk::TRAIT, tags: ppk::TAG_PRED, neg: false, a: opq_iter, b: 9 },
        Pred { kind: ppk::TRAIT, tags: ppk::TAG_PRED, neg: false, a: opq_item_iter, b: 9 },
        Pred { kind: ppk::PROJ, tags: ppk::TAG_PRED, neg: false, a: opq_item_item, b: u32_ty },
    ];
    w.defs = vec![
        def(dk::MOD, NONE, 0),
        def(dk::ENUM, 0, 0),       // 1: Option<T>
        def(dk::TRAIT, 0, 0),      // 2: Try
        def(dk::ASSOC_TY, 2, 0),   // 3: Try::Output
        def(dk::IMPL, 0, 0),       // 4: impl<T> Try for Option<T>
        def(dk::ASSOC_TY, 4, 0),   // 5: type Output = T
        def(dk::STRUCT, 0, 0),     // 6: Box<T>
        def(dk::FN, 0, 0),         // 7: fn with opaque return + try block
        def(0, 7, NONE),           // 8: {opaque#0}
        def(dk::TRAIT, 0, 0),      // 9: Iterator
        def(dk::ASSOC_TY, 9, 0),   // 10: Iterator::Item
        def(dk::FOREIGN_TY, 0, 0), // 11: extern { type RustString; }
    ];
    w.gen_total[1] = 1;
    w.gen_total[2] = 1;
    w.gen_total[4] = 1;
    w.gen_total[6] = 1;
    w.gen_total[9] = 1;
    w.ty_of[5] = p0;
    w.ty_of[7] = sig_opq;
    (w.pred_first[8], w.pred_count[8]) = (0, 3);
    w.assoc.insert((4, concorde_ty::solve_cpu::world::NS_TYPE | 0), 5);
    w.assoc.insert((2, concorde_ty::solve_cpu::world::NS_TYPE | 0), 3);
    let simp_opt = simp_of(&tcx, opt_p0);
    w.impl_trait[4] = 2;
    w.impls.push(impl_rec(4, 2, opt_p0, simp_opt, opt_try_args));
    w.tent = vec![[2, simp_opt, 0]];
    w.tseg[2] = [0, NONE, 1];

    // 1. Test `open_opaques` preserves nested `<<?v as Iter>::Item as Iter>::Item = u32` (not `<?v as Iter>::Item`).
    let f = empty_facts(&w);
    let mut lang = Lang::new(&f);
    (lang.option, lang.try_, lang.try_output, lang.boxed) = (1, 2, 3, 6);
    let b_opq = Ast::fn_body(7, 0, 0, |_, _, _| {});
    let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx.clone()), &lang, vec![&b_opq]);
    chk.define_opaque_returns();
    let projs: Vec<_> = chk.pend.iter().filter(|p| p.kind == crate::cx::pk::PROJ).collect();
    assert_eq!(
        projs.len(),
        2,
        "nested `<<?v as Iter>::Item as Iter>::Item = u32` must flatten into 2 PROJs, not overwrite `es[0]`"
    );
    assert_ne!(projs[0].b, u32_ty, "inner `<?v as Iter>::Item` must bind to fresh var, not `u32`");
    assert_eq!(projs[1].b, u32_ty, "outer `<?inner as Iter>::Item` must bind to `u32`");
    let outer_self = chk.s.tcx.list(chk.s.tcx.ent(projs[1].a)[2])[0];
    assert_eq!(outer_self, projs[0].b, "outer PROJ self must equal inner PROJ result");
    // 2. Test `coerces_to` unsizes `Box<[u32; 0]>` -> `Box<[u32]>`.
    assert!(chk.coerces_to(0, box_arr0, box_slice), "Box<[u32; 0]> must coerce to Box<[u32]>");
    // 3. Test `rel_prefix` on `dk::FOREIGN_TY` returns `tk::FOREIGN`.
    let mut path_node = 0u32;
    let b_for = Ast::fn_body(7, 0, 0, |a, blk, _| {
        path_node = a.node(k::E_PATH, 0, 0, blk);
        a.0.res[path_node as usize] = res::def(11);
    });
    let mut chk_f = Chk::new(&f, &w, Solver::new(&w, tcx.clone()), &lang, vec![&b_for]);
    let fp = chk_f.rel_prefix(0, path_node, None);
    assert!(fp.is_some_and(|t| chk_f.kind(t) == tk::FOREIGN), "expected tk::FOREIGN, got {fp:?}");

    // 4. Test unannotated `let _ = try { opt?; };` infers `Option<()>`.
    w.ty_of[7] = sig_try;
    let mut try_node = 0u32;
    let b_try = Ast::fn_body(7, 0, 1, |a, blk, ps| {
        a.wrap(k::STMT_LET, k::F_LET_INIT, 0, blk, |a, sl| {
            a.node(k::PAT_WILD, 0, 0, sl);
            try_node = a.wrap(k::E_BLOCK, k::F_TRY, 0, sl, |a, tb| {
                a.wrap(k::STMT_SEMI, 0, 0, tb, |a, se| {
                    a.wrap(k::E_TRY, 0, 0, se, |a, tr| {
                        a.local(tr, ps[0]);
                    });
                });
                tb
            });
        });
    });
    let mut chk_t = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b_try]);
    chk_t.run();
    let (typed, v) = chk_t.typed_with_verdicts(false);
    assert_eq!(v, vec![Verdict::Clean], "expected unannotated `try {{ opt?; }}` to pass, got {:?}", v[0]);
    let tty = typed[0].ty[try_node as usize];
    assert_eq!(chk_t.kind(tty), tk::ADT, "expected Option<()> ADT");
    assert_eq!(chk_t.ent(tty)[1], 1, "expected Option def 1");
}

/// Regression for `rustc_demangle::v0::demangle` (`#1392` Wave 52C P0):
/// `let x; x = s; x.as_bytes();` where `s: &str` and `str::as_bytes(&self) -> &[u8]` must resolve without
/// deadlocking `cm::ASSIGN` against the downstream `pk::METHOD`.
#[test]
fn deferred_assign_before_method_call_does_not_deadlock() {
    let mut tcx = base_tcx();
    let ref_str = tcx.mk(tk::REF, ty::STR, 0);
    let slice_u8 = tcx.mk(tk::SLICE, ty::UINT0, 0);
    let ref_u8 = tcx.mk(tk::REF, slice_u8, 0);
    let as_bytes_sig = fn_sig(&mut tcx, &[ref_str], ref_u8);
    let fn_main_sig = fn_sig(&mut tcx, &[ref_str], ref_u8);
    tcx.freeze();

    // Defs: 0=mod, 1=impl str, 2=as_bytes, 3=fn main(s: &str) -> &[u8]
    let sym_as_bytes = 0u32;
    let mut w = empty_world(4);
    w.defs = vec![
        def(dk::MOD, NONE, 0),
        def(dk::IMPL, 0, 0),
        def(dk::ASSOC_FN, 1, sym_as_bytes),
        def(dk::FN, 0, 1),
    ];
    w.ty_of[1] = ty::STR;
    w.ty_of[2] = as_bytes_sig;
    w.ty_of[3] = fn_main_sig;
    let simp = simp_of(&tcx, ty::STR);
    w.impls.push(impl_rec(1, NONE, ty::STR, simp, 0));
    w.assoc.insert((1, NS_VALUE | sym_as_bytes), 2);

    let mut f = empty_facts(&w);
    f.syms.push("as_bytes".to_string());
    f.inherent_methods.insert((simp, sym_as_bytes), vec![(1, 2)]);
    let lang = Lang::new(&f);

    // fn main(s: &str) -> &[u8] { let x; x = s; x.as_bytes() }
    let b = Ast::fn_body(3, 0, 1, |a, blk, ps| {
        let mut pat_x = 0u32;
        a.wrap(k::STMT_LET, 0, 0, blk, |a, sl| {
            pat_x = a.node(k::PAT_IDENT, 0, 0, sl);
        });
        a.wrap(k::STMT_SEMI, 0, 0, blk, |a, se| {
            a.wrap(k::E_ASSIGN, 0, 0, se, |a, asgn| {
                a.local(asgn, pat_x);
                a.local(asgn, ps[0]);
            });
        });
        a.wrap(k::STMT_EXPR, 0, 0, blk, |a, se| {
            a.wrap(k::E_METHOD, 0, 0, se, |a, mc| {
                a.local(mc, pat_x);
                a.node(k::PATH_SEG, 0, sym_as_bytes, mc);
            });
        });
    });

    let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b]);
    chk.run();
    let (_, v) = chk.typed_with_verdicts(false);
    assert_eq!(v, vec![Verdict::Clean], "deferred `let x; x = s; x.as_bytes()` deadlocked: {:?}", v[0]);
}

/// Regression for `rustc_mir_build/src/builder/matches/mod.rs:885`:
/// `let visit = |subpat| take_ref(subpat); visit(&bx);` where `bx: Box<u32>` and `take_ref(&u32)` — a local
/// closure (not an argument of a higher-order call) must let its body bind `subpat: &u32` so calling
/// `visit(&bx)` deref-coerces `&Box<u32>` to `&u32`.
#[test]
fn local_closure_untyped_param_binds_from_body_for_caller_deref_coerce() {
    let mut tcx = base_tcx();
    let u32_ty = ty::UINT0 + 2;
    let ref_u32 = tcx.mk(tk::REF, u32_ty, 0);
    let box_u32 = tcx.adt(1, &[u32_ty]);
    let ref_box_u32 = tcx.mk(tk::REF, box_u32, 0);
    let take_ref_sig = fn_sig(&mut tcx, &[ref_u32], ty::UNIT);
    let caller_sig = fn_sig(&mut tcx, &[ref_box_u32], ty::UNIT);
    tcx.freeze();

    // Defs: 0=mod, 1=struct Box<T>, 2=fn take_ref(&u32), 3=fn caller(&Box<u32>)
    let mut w = empty_world(4);
    w.defs = vec![
        def(dk::MOD, NONE, 0),
        def(dk::STRUCT, 0, 0),
        def(dk::FN, 0, 0),
        def(dk::FN, 0, 1),
    ];
    (w.gen_total[1], w.gen_own[1]) = (1, 1);
    w.ty_of[2] = take_ref_sig;
    w.ty_of[3] = caller_sig;

    let mut f = empty_facts(&w);
    for name in ["m", "m::Box", "m::take_ref", "m::caller"] {
        f.paths.push_child(NONE, name);
    }
    let mut lang = Lang::new(&f);
    lang.boxed = 1;

    let b = Ast::fn_body(3, 0, 1, |a, blk, ps| {
        let mut pat_visit = 0u32;
        a.wrap(k::STMT_LET, k::F_LET_INIT, 0, blk, |a, sl| {
            pat_visit = a.node(k::PAT_IDENT, 0, 0, sl);
            a.wrap(k::E_CLOSURE, 0, 0, sl, |a, cl| {
                let mut subpat = 0u32;
                a.wrap(k::PARAM, 0, 0, cl, |a, par| {
                    subpat = a.node(k::PAT_IDENT, 0, 0, par);
                });
                a.wrap(k::E_CALL, 0, 0, cl, |a, call| {
                    a.def_path(call, 2);
                    a.local(call, subpat);
                });
            });
        });
        a.wrap(k::STMT_SEMI, 0, 0, blk, |a, se| {
            a.wrap(k::E_CALL, 0, 0, se, |a, call| {
                a.local(call, pat_visit);
                a.local(call, ps[0]);
            });
        });
    });

    let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b]);
    chk.run();
    let (_, v) = chk.typed_with_verdicts(false);
    assert_eq!(v, vec![Verdict::Clean], "local closure param must bind `&u32` from body: {:?}", v[0]);
}

/// Regression for `objc2::runtime::declare::ClassBuilder::with_superclass` (`fnvrust` Wave 52J):
/// `opt.map_or(null(), |c| c)` where `opt: Opt<&u32>` and `null() -> *const ?T` — the closure's
/// `FnOnce::Output == ?U` projection must not defer arg 1 (`null()`) via `cm::DECIDED_EARLIER`, so `null()`
/// sets `?U = *const ?T` and `|c| c` coerces `&u32 -> *const u32`.
/// Shared `Opt<T>::map_or<U, F>(self, default: U, f: F) -> U where F: FnOnce<(T,), Output = U>` test fixture.
fn check_opt_map_or(
    mk_tys: impl FnOnce(&mut concorde_ty::solve_cpu::Tcx, u32) -> (u32, u32, Option<u32>),
    mk_default: impl FnOnce(&mut Ast, u32),
    msg: &str,
) {
    use concorde_ty::consts::pk as ppk;
    use concorde_ty::solve_cpu::world::NS_TYPE;
    let mut tcx = base_tcx();
    let (p0, p1, p2) = (tcx.mk(tk::PARAM, 0, 0), tcx.mk(tk::PARAM, 1, 0), tcx.mk(tk::PARAM, 2, 0));
    let (elem_ty, ret_ty, extra_fn_sig) = mk_tys(&mut tcx, p0);
    let (opt_p0, opt_elem) = (tcx.adt(3, &[p0]), tcx.adt(3, &[elem_ty]));
    let tup_p0 = tcx.tuple(&[p0]);
    let fnonce_args = tcx.intern_list(&[p2, tup_p0]);
    let proj_out = tcx.mk(tk::ALIAS_PROJ, 2, fnonce_args);
    let map_or_sig = fn_sig(&mut tcx, &[opt_p0, p1, p2], p1);
    let test_sig = fn_sig(&mut tcx, &[opt_elem], ret_ty);
    tcx.freeze();

    let (sym_map_or, test_def) = (0u32, if extra_fn_sig.is_some() { 7usize } else { 6 });
    let mut w = empty_world(test_def + 1);
    w.defs = vec![
        def(dk::MOD, NONE, 0),
        def(dk::TRAIT, 0, 0),
        def(dk::ASSOC_TY, 1, 0),
        def(dk::STRUCT, 0, 0),
        def(dk::IMPL, 0, 0),
        def(dk::ASSOC_FN, 4, sym_map_or),
    ];
    if extra_fn_sig.is_some() {
        w.defs.push(def(dk::FN, 0, 0));
    }
    w.defs.push(def(dk::FN, 0, 0));
    (w.gen_total[1], w.gen_total[2]) = (2, 2);
    (w.gen_total[3], w.gen_own[3]) = (1, 1);
    (w.gen_total[4], w.gen_own[4], w.ty_of[4]) = (1, 1, opt_p0);
    (w.gen_total[5], w.gen_own[5], w.ty_of[5]) = (3, 2, map_or_sig);
    if let Some(sig) = extra_fn_sig {
        (w.gen_total[6], w.gen_own[6], w.ty_of[6]) = (1, 1, sig);
    }
    w.ty_of[test_def] = test_sig;
    w.lang[1] = concorde_ty::solve_cpu::consts::lk::FN_ONCE as u8;
    w.lang[2] = concorde_ty::solve_cpu::consts::lk::FN_ONCE_OUTPUT as u8;
    w.lang_def[concorde_ty::solve_cpu::consts::lk::FN_ONCE as usize - 1] = 1;
    w.lang_def[concorde_ty::solve_cpu::consts::lk::FN_ONCE_OUTPUT as usize - 1] = 2;
    w.assoc.insert((1, NS_TYPE | 1), 2);
    let simp_opt = simp_of(&tcx, opt_p0);
    w.impls.push(impl_rec(4, NONE, opt_p0, simp_opt, 0));
    w.assoc.insert((4, NS_VALUE | sym_map_or), 5);
    w.preds = vec![
        concorde_ty::solve_cpu::world::Pred { kind: ppk::TRAIT, tags: ppk::TAG_PRED, neg: false, a: fnonce_args, b: 1 },
        concorde_ty::solve_cpu::world::Pred { kind: ppk::PROJ, tags: ppk::TAG_PRED, neg: false, a: proj_out, b: p1 },
    ];
    (w.pred_first[5], w.pred_count[5]) = (0, 2);

    let mut f = empty_facts(&w);
    f.syms = vec!["map_or".into(), "Output".into()];
    for name in ["m", "m::FnOnce", "m::FnOnce::Output", "m::Opt", "m::impl", "m::map_or"] {
        f.paths.push_child(NONE, name);
    }
    if extra_fn_sig.is_some() {
        f.paths.push_child(NONE, "m::null");
    }
    f.paths.push_child(NONE, "m::test");
    f.has_self[5] = true;
    f.inherent_methods.insert((simp_opt, sym_map_or), vec![(4, 5)]);

    let mut lang = Lang::new(&f);
    (lang.fn_once, lang.fn_once_output) = (1, 2);

    let mut mc_node = 0u32;
    let b = Ast::fn_body(test_def as u32, 0, 1, |a, blk, ps| {
        let mut pat_x = 0u32;
        a.wrap(k::STMT_LET, k::F_LET_INIT, 0, blk, |a, sl| {
            pat_x = a.node(k::PAT_IDENT, 0, 0, sl);
            mc_node = a.wrap(k::E_METHOD, 0, 0, sl, |a, mc| {
                a.local(mc, ps[0]);
                a.node(k::PATH_SEG, 0, sym_map_or, mc);
                mk_default(a, mc);
                a.wrap(k::E_CLOSURE, 0, 0, mc, |a, cl| {
                    let mut c_pat = 0u32;
                    a.wrap(k::PARAM, 0, 0, cl, |a, par| {
                        c_pat = a.node(k::PAT_IDENT, 0, 0, par);
                    });
                    a.local(cl, c_pat);
                });
                mc
            });
        });
        a.wrap(k::STMT_EXPR, 0, 0, blk, |a, se| {
            a.local(se, pat_x);
        });
    });

    let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b]);
    chk.run();
    let (typed, v) = chk.typed_with_verdicts(false);
    assert_eq!(v, vec![Verdict::Clean], "{msg}: {:?}", v[0]);
    assert_eq!(typed[0].ty[mc_node as usize], ret_ty);
}

#[test]
fn map_or_null_ptr_before_closure_coerces_ref_to_const_ptr() {
    check_opt_map_or(
        |tcx, p0| {
            let u32_ty = ty::UINT0 + 2;
            let ptr_p0 = tcx.mk(tk::PTR_CONST, p0, 0);
            (tcx.mk(tk::REF, u32_ty, 0), tcx.mk(tk::PTR_CONST, u32_ty, 0), Some(fn_sig(tcx, &[], ptr_p0)))
        },
        |a, mc| {
            a.wrap(k::E_CALL, 0, 0, mc, |a, c| {
                a.def_path(c, 6);
            });
        },
        "opt.map_or(null(), |c| c) must resolve to *const u32",
    );
}

/// `opt.map_or(&[], |xs| xs)` where `opt: Opt<&[u32]>` — `&[]` must wait for `<F as FnOnce>::Output` so `|xs| xs`
/// sets `?U = &[u32]` and `&[]` unsizes to `&[u32]`.
#[test]
fn map_or_empty_array_ref_before_closure_unsizes_to_slice() {
    check_opt_map_or(
        |tcx, _| {
            let slice_u32 = tcx.mk(tk::SLICE, ty::UINT0 + 2, 0);
            let ref_slice = tcx.mk(tk::REF, slice_u32, 0);
            (ref_slice, ref_slice, None)
        },
        |a, mc| {
            a.wrap(k::E_REF, 0, 0, mc, |a, rf| {
                a.node(k::E_ARRAY, 0, 0, rf);
            });
        },
        "opt.map_or(&[], |xs| xs) must unsize &[] to &[u32]",
    );
}

/// Regression for `http::header::value::HeaderValue::from_static` (`Wave 52M`):
/// `[] as [u8; 0]` must unify `[?T; 0]` with `[u8; 0]` instead of letting `?T` fall back to `()`.
#[test]
fn empty_array_identity_cast_unifies_element_ty() {
    let mut tcx = base_tcx();
    let u8_ty = ty::UINT0;
    let usize_ty = ty::UINT0 + 5;
    let len0 = tcx.intern_list(&[concorde_ty::consts::ck::VALUE, usize_ty, 0, 0]);
    let arr_u8_0 = tcx.mk(tk::ARRAY, u8_ty, len0);
    let test_sig = fn_sig(&mut tcx, &[], arr_u8_0);
    tcx.freeze();

    let mut w = empty_world(2);
    w.defs = vec![def(dk::MOD, NONE, 0), def(dk::FN, 0, 0)];
    w.ty_of[1] = test_sig;
    let f = empty_facts(&w);
    let lang = Lang::new(&f);

    // fn test() -> [u8; 0] { [] as [u8; 0] }
    let mut arr_node = 0u32;
    let mut cast_node = 0u32;
    let b = Ast::fn_body(1, 0, 0, |a, blk, _| {
        a.wrap(k::STMT_EXPR, 0, 0, blk, |a, se| {
            cast_node = a.wrap(k::E_CAST, 0, 0, se, |a, c| {
                arr_node = a.node(k::E_ARRAY, 0, 0, c);
                a.wrap(k::TY_ARRAY, 0, 0, c, |a, ta| {
                    a.wrap(k::TY_PATH, 0, 0, ta, |a, tp| {
                        a.0.res[tp as usize] = res::make(res::PRIM, 6); // u8
                        a.node(k::PATH_SEG, 0, 0, tp);
                    });
                    a.wrap(k::ARRAY_LEN, 0, 0, ta, |a, len| {
                        a.0.litval[len as usize] = 0;
                        let lit = a.node(k::E_LIT, 0, 0, len);
                        a.0.lit[lit as usize] = crate::ast::lit::INT;
                        a.0.litval[lit as usize] = 0;
                    });
                });
                c
            });
        });
    });

    let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b]);
    chk.run();
    let (typed, v) = chk.typed_with_verdicts(false);
    assert_eq!(v, vec![Verdict::Clean], "[] as [u8; 0] must pass cleanly: {:?}", v[0]);
    assert_eq!(typed[0].ty[arr_node as usize], arr_u8_0);
    assert_eq!(typed[0].ty[cast_node as usize], arr_u8_0);
}

/// Regression for `m4/f32_panic_2015_upcast_clone` (`Wave 52W`, rule 94):
/// `let v = Box::new(1); let bar: Box<dyn Bar> = v.clone();` — `v.clone()` waits in Phase 0 because
/// `autoderef(Box<{int}>)` reaches `{int}`. At Phase 1 entry, `STMT_LET`'s `pk::COERCE(?ret, Box<dyn Bar>)`
/// must wait for `v.clone()` (`pk::METHOD`) to fire rather than unifying `?ret = Box<dyn Bar>` early and
/// triggering E0308 `mismatched types: i32 and dyn Bar`.
#[test]
fn box_int_clone_unsizes_to_box_dyn_trait_in_phase_1() {
    let mut tcx = base_tcx();
    let p0 = tcx.mk(tk::PARAM, 0, 0);
    // Defs:
    //   0=mod, 1=trait Deref, 2=Deref::Target, 3=trait Clone, 4=Clone::clone(&self) -> Self,
    //   5=trait Bar, 6=struct Box<T>, 7=impl<T> Deref for Box<T>, 8=Target=T,
    //   9=impl<T> Clone for Box<T>, 10=Box::clone, 11=fn box_new<T>(T) -> Box<T>,
    //   12=impl Bar for i32, 13=fn test()
    let box_p0 = tcx.adt(6, &[p0]);
    let ref_p0 = tcx.mk(tk::REF, p0, 0);
    let ref_box_p0 = tcx.mk(tk::REF, box_p0, 0);
    let deref_tref = tcx.intern_list(&[box_p0]);
    let clone_tref = tcx.intern_list(&[box_p0]);
    let bar_i32_tref = tcx.intern_list(&[ty::INT0 + 2]);
    let dyn_bar = {
        let l = tcx.intern_list(&[5, 0, 0, 0]);
        tcx.mk(tk::DYN, l, 0)
    };
    let box_dyn_bar = tcx.adt(6, &[dyn_bar]);
    let box_i32 = tcx.adt(6, &[ty::INT0 + 2]);
    let sig_clone_tr = fn_sig(&mut tcx, &[ref_p0], p0);
    let sig_clone_box = fn_sig(&mut tcx, &[ref_box_p0], box_p0);
    let sig_box_new = fn_sig(&mut tcx, &[p0], box_p0);
    let sig_test = fn_sig(&mut tcx, &[], box_dyn_bar);
    tcx.freeze();

    let sym_target = 0u32;
    let sym_clone = 1u32;
    let mut w = empty_world(14);
    w.defs = vec![
        def(dk::MOD, NONE, 0),
        def(dk::TRAIT, 0, 0),
        def(dk::ASSOC_TY, 1, sym_target),
        def(dk::TRAIT, 0, 0),
        def(dk::ASSOC_FN, 3, sym_clone),
        def(dk::TRAIT, 0, 0),
        def(dk::STRUCT, 0, 0),
        def(dk::IMPL, 0, 0),
        def(dk::ASSOC_TY, 7, sym_target),
        def(dk::IMPL, 0, 0),
        def(dk::ASSOC_FN, 9, sym_clone),
        def(dk::FN, 0, 0),
        def(dk::IMPL, 0, 0),
        def(dk::FN, 0, 0),
    ];
    w.gen_total[1] = 1;
    w.gen_total[2] = 1;
    w.gen_total[3] = 1;
    w.gen_total[4] = 1;
    w.ty_of[4] = sig_clone_tr;
    w.gen_total[5] = 1;
    (w.gen_total[6], w.gen_own[6]) = (1, 1);
    (w.gen_total[7], w.gen_own[7], w.impl_trait[7], w.ty_of[7]) = (1, 1, 1, box_p0);
    (w.gen_total[8], w.ty_of[8]) = (1, p0);
    (w.gen_total[9], w.gen_own[9], w.impl_trait[9], w.ty_of[9]) = (1, 1, 3, box_p0);
    (w.gen_total[10], w.ty_of[10]) = (1, sig_clone_box);
    (w.gen_total[11], w.gen_own[11], w.ty_of[11]) = (1, 1, sig_box_new);
    (w.impl_trait[12], w.ty_of[12]) = (5, ty::INT0 + 2);
    w.ty_of[13] = sig_test;

    let simp_box = simp_of(&tcx, box_p0);
    let simp_i32 = simp_of(&tcx, ty::INT0 + 2);
    w.impls = vec![
        impl_rec(7, 1, box_p0, simp_box, deref_tref),
        impl_rec(9, 3, box_p0, simp_box, clone_tref),
        impl_rec(12, 5, ty::INT0 + 2, simp_i32, bar_i32_tref),
    ];
    w.tent = vec![[1, simp_box, 0], [3, simp_box, 1], [5, simp_i32, 2]];
    w.tseg[1] = [0, NONE, 1];
    w.tseg[3] = [1, NONE, 2];
    w.tseg[5] = [2, NONE, 3];
    w.assoc.insert((1, concorde_ty::solve_cpu::world::NS_TYPE | sym_target), 2);
    w.assoc.insert((7, concorde_ty::solve_cpu::world::NS_TYPE | sym_target), 8);
    w.assoc.insert((3, NS_VALUE | sym_clone), 4);
    w.assoc.insert((9, NS_VALUE | sym_clone), 10);

    let mut f = empty_facts(&w);
    f.syms = vec!["Target".into(), "clone".into()];
    f.has_self[4] = true;
    f.has_self[10] = true;
    f.methods_by_name.insert(sym_clone, vec![(3, 4)]);
    f.scope_traits.insert(0, vec![3]);

    let mut lang = Lang::new(&f);
    (lang.deref, lang.deref_target, lang.boxed) = (1, 2, 6);

    let mut clone_node = 0u32;
    let b = Ast::fn_body(13, 0, 0, |a, blk, _| {
        // let v = box_new(1);
        let v_pat = a.wrap(k::STMT_LET, k::F_LET_INIT, 0, blk, |a, sl| {
            let pat = a.node(k::PAT_IDENT, 0, 0, sl);
            a.wrap(k::E_CALL, 0, 0, sl, |a, c| {
                let p = a.node(k::E_PATH, 0, 0, c);
                a.0.res[p as usize] = res::def(11);
                a.lit(c, lit::INT, 1);
            });
            pat
        });
        // let bar: Box<dyn Bar> = v.clone();
        let bar_pat = a.wrap(k::STMT_LET, k::F_HAS_TY | k::F_LET_INIT, 0, blk, |a, sl| {
            let pat = a.node(k::PAT_IDENT, 0, 0, sl);
            a.wrap(k::TY_PATH, 0, 0, sl, |a, tp| {
                a.0.res[tp as usize] = res::def(6);
                a.wrap(k::PATH_SEG, k::F_ANGLE, 0, tp, |a, seg| {
                    a.wrap(k::TY_DYN, 0, 0, seg, |a, td| {
                        a.wrap(k::TRAIT_BOUND, 0, 0, td, |a, tb| {
                            a.0.res[tb as usize] = res::def(5);
                            a.node(k::PATH_SEG, 0, 0, tb);
                        });
                    });
                });
            });
            clone_node = a.wrap(k::E_METHOD, 0, 0, sl, |a, mc| {
                a.local(mc, v_pat);
                a.node(k::PATH_SEG, 0, sym_clone, mc);
                mc
            });
            pat
        });
        a.wrap(k::STMT_EXPR, 0, 0, blk, |a, se| {
            a.local(se, bar_pat);
        });
    });

    let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b]);
    chk.run();
    let (typed, verdicts) = chk.typed_with_verdicts(false);
    assert_eq!(verdicts, vec![Verdict::Clean], "Box::new(1).clone() must unsize to Box<dyn Bar>: {:?}", verdicts[0]);
    assert_eq!(typed[0].ty[clone_node as usize], box_i32, "v.clone() itself keeps type Box<i32>");
    assert_eq!(
        typed[0].adj.get(&clone_node).map(Vec::as_slice),
        Some(&[Adj::Unsize][..]),
        "v.clone() must carry Adj::Unsize to Box<dyn Bar>"
    );
}

/// Regression for `selfhost` Stage-1 exit code 96 (`#1575` / `#1576`):
/// a diverging call (`exit_rustc(code) -> !`) in a match arm of a tuple-returning function must keep
/// `tb.ty[call] == ty::NEVER` with `Adj::NeverToAny` + `coerce_to == tuple_ty` rather than unifying
/// `?call_ret` directly with the tuple target before `fire_call` runs (which caused lowering to pass `sret`
/// in `x0` into a `-> !` callee).
#[test]
fn diverging_call_coerced_to_tuple_keeps_never_type_and_records_adj() {
    let mut tcx = base_tcx();
    let i32_ty = ty::INT0 + 2;
    let u64_ty = ty::UINT0 + 3;
    let tup_ty = tcx.tuple(&[u64_ty, u64_ty, u64_ty]);
    let sig_exit = fn_sig(&mut tcx, &[i32_ty], ty::NEVER);
    let sig_dispatch = fn_sig(&mut tcx, &[ty::BOOL, i32_ty], tup_ty);
    tcx.freeze();

    let mut w = empty_world(3);
    w.defs = vec![def(dk::MOD, NONE, 0), def(dk::FN, 0, 0), def(dk::FN, 0, 0)];
    (w.ty_of[1], w.ty_of[2]) = (sig_exit, sig_dispatch);
    let f = empty_facts(&w);
    let lang = Lang::new(&f);

    let mut call_node = 0u32;
    let b = Ast::fn_body(2, 0, 2, |a, blk, p| {
        // if p[0] { my_exit(p[1]) } else { (1, 2, 3) }
        a.wrap(k::STMT_EXPR, 0, 0, blk, |a, se| {
            a.wrap(k::E_IF, k::F_HAS_ELSE, 0, se, |a, eif| {
                a.local(eif, p[0]);
                a.wrap(k::E_BLOCK, 0, 0, eif, |a, b1| {
                    a.wrap(k::STMT_EXPR, 0, 0, b1, |a, s1| {
                        call_node = a.wrap(k::E_CALL, 0, 0, s1, |a, c| {
                            let cp = a.node(k::E_PATH, 0, 0, c);
                            a.0.res[cp as usize] = res::def(1);
                            a.local(c, p[1]);
                            c
                        });
                    });
                });
                a.wrap(k::E_BLOCK, 0, 0, eif, |a, b2| {
                    a.wrap(k::STMT_EXPR, 0, 0, b2, |a, s2| {
                        a.wrap(k::E_TUPLE, 0, 0, s2, |a, tp| {
                            a.lit(tp, lit::INT, 1);
                            a.lit(tp, lit::INT, 2);
                            a.lit(tp, lit::INT, 3);
                        });
                    });
                });
            });
        });
    });

    let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b]);
    chk.run();
    let (typed, verdicts) = chk.typed_with_verdicts(false);
    assert_eq!(verdicts, vec![Verdict::Clean], "diverging call coerced to tuple must be Clean: {:?}", verdicts[0]);
    assert_eq!(typed[0].ty[call_node as usize], ty::NEVER, "call to `-> !` must keep type `!`");
    assert_eq!(typed[0].adj.get(&call_node).map(Vec::as_slice), Some(&[Adj::NeverToAny][..]));
    assert_eq!(typed[0].coerce_to.get(&call_node).copied(), Some(tup_ty));
}

fn check_temp_crate(name: &str, src: &str, fns: &[&str]) -> Vec<(String, Verdict)> {
    let out = std::process::Command::new("rustc").args(["--print", "sysroot"]).output().expect("rustc");
    let sysroot = String::from_utf8(out.stdout).unwrap().trim().to_string();
    let library = std::path::PathBuf::from(format!("{sysroot}/lib/rustlib/src/rust/library"));
    let path = std::env::temp_dir().join(format!("concorde_{name}_{}.rs", std::process::id()));
    std::fs::write(&path, src).expect("write temp crate");
    let mut opts = concorde_front::Options::new(library);
    opts.lazy = true;
    opts.bodies = true;
    opts.lazy_std_bodies = true;
    opts.user = Some(concorde_load::UserCrate {
        name: name.into(),
        root: path.clone(),
        edition: 2021,
        debug: true,
        features: vec![],
        cfgs: vec![],
    });
    let mut world = concorde_front::run(&opts, std::time::Instant::now())
        .expect("front")
        .into_world()
        .expect("world");
    let want: Vec<String> = fns.iter().map(|f| format!("{name}::{f}")).collect();
    let prep = crate::prep::prepare(&mut world, &[], &[], &want).expect("prepare");
    let _ = std::fs::remove_file(&path);

    let lang = Lang::new(&prep.facts);
    let body_refs: Vec<&Body> = prep.bodies.iter().collect();
    let mut chk = Chk::new(&prep.facts, &prep.sworld, Solver::new(&prep.sworld, prep.tcx), &lang, body_refs);
    chk.run();
    let (_, verdicts) = chk.typed_with_verdicts(false);
    prep.body_paths.into_iter().zip(verdicts).collect()
}

/// `let ... else { ... };` must coerce its `else` block to `!`, rejecting non-diverging `else` blocks (E0308).
#[test]
fn let_else_requires_diverging_else_block() {
    let src = r#"
pub fn valid_return(opt: Option<i32>) -> i32 {
    let Some(x) = opt else { return 0; };
    x
}

pub fn valid_panic(opt: Option<i32>) -> i32 {
    let Some(x) = opt else { panic!("none") };
    x
}

pub fn invalid_int_else(opt: Option<i32>) -> i32 {
    let Some(x) = opt else { 42 };
    x
}

pub fn invalid_unit_else(opt: Option<i32>) -> i32 {
    let Some(x) = opt else { () };
    x
}
"#;
    let res = check_temp_crate(
        "let_else_div_test",
        src,
        &["valid_return", "valid_panic", "invalid_int_else", "invalid_unit_else"],
    );
    let get = |k: &str| &res.iter().find(|(p, _)| p.ends_with(k)).expect(k).1;
    assert_eq!(get("::valid_return"), &Verdict::Clean);
    assert_eq!(get("::valid_panic"), &Verdict::Clean);
    assert!(
        matches!(get("::invalid_int_else"), Verdict::TypeError(_)),
        "non-diverging int else must fail: {:?}",
        get("::invalid_int_else")
    );
    assert!(
        matches!(get("::invalid_unit_else"), Verdict::TypeError(_)),
        "non-diverging unit else must fail: {:?}",
        get("::invalid_unit_else")
    );
}

/// `as` casts to trait objects (`&T as &dyn Tr`, `*const T as *const dyn Tr`) and `&T as &mut U` must enforce trait
/// & auto-trait bounds, bind associated-type `_` holes, allow deref+unsize (`&Box<T> as &dyn Tr`), and reject
/// `&T as &mut U` mutability upgrades.
#[test]
fn as_casts_on_trait_objects_and_ref_mut_enforce_bounds_and_mutability() {
    let src = r#"extern crate alloc;
use alloc::boxed::Box;
use alloc::rc::Rc;

pub trait Foo {
    fn tag(&self) -> u32;
}

pub trait Assoc {
    type Item;
    fn get(&self) -> Self::Item;
}

pub struct S(pub u32);
impl Foo for S {
    fn tag(&self) -> u32 { self.0 }
}
impl Assoc for S {
    type Item = u32;
    fn get(&self) -> u32 { self.0 }
}

pub fn valid_ref_dyn(s: &S) -> u32 {
    let d = s as &dyn Foo;
    d.tag()
}

pub fn valid_box_deref_dyn(b: &Box<S>) -> u32 {
    let d = b as &dyn Foo;
    d.tag()
}

pub fn valid_assoc_hole_dyn(s: &S) -> u32 {
    let d = s as &dyn Assoc<Item = _>;
    d.get()
}

pub fn valid_ptr_dyn(s: &S) -> *const dyn Foo {
    (s as *const S) as *const dyn Foo
}

pub fn invalid_not_impl_dyn(x: &i32) -> &dyn Foo {
    x as &dyn Foo
}

pub fn invalid_not_send_dyn(r: &Rc<i32>) -> &dyn Send {
    r as &dyn Send
}

pub fn invalid_ref_to_mut_ref(x: &i32) -> &mut i32 {
    x as &mut i32
}

pub fn invalid_ref_to_mut_dyn(s: &S) -> &mut dyn Foo {
    s as &mut dyn Foo
}
"#;
    let res = check_temp_crate(
        "cast_dyn_test",
        src,
        &[
            "valid_ref_dyn",
            "valid_box_deref_dyn",
            "valid_assoc_hole_dyn",
            "valid_ptr_dyn",
            "invalid_not_impl_dyn",
            "invalid_not_send_dyn",
            "invalid_ref_to_mut_ref",
            "invalid_ref_to_mut_dyn",
        ],
    );
    let get = |k: &str| &res.iter().find(|(p, _)| p.ends_with(k)).expect(k).1;
    for ok in ["::valid_ref_dyn", "::valid_box_deref_dyn", "::valid_assoc_hole_dyn", "::valid_ptr_dyn"] {
        assert_eq!(get(ok), &Verdict::Clean, "{ok} must be Clean: {:?}", get(ok));
    }
    for bad in [
        "::invalid_not_impl_dyn",
        "::invalid_not_send_dyn",
        "::invalid_ref_to_mut_ref",
        "::invalid_ref_to_mut_dyn",
    ] {
        assert!(
            matches!(get(bad), Verdict::TypeError(_)),
            "{bad} must report TypeError: {:?}",
            get(bad)
        );
    }
}

/// Regression for `thread_local-1.1.9` (`allocate_bucket`: `Box::into_raw((0..n).map(...).collect()) as *mut _`)
/// and `curl-0.4.49` (`let ptr = &*self.data as *const _; ptr as *const u8`): raw-pointer `as *mut _` / `as *const _`
/// casts must not wait on `is_infer(from)` in Phase 0 when the target pointee is not `dyn`, which would prematurely
/// force `Box::into_raw`'s `?X` to unify with `Entry<T>` instead of `[Entry<T>]`.
#[test]
fn raw_ptr_cast_does_not_force_box_into_raw_slice_or_deref_target() {
    let out = std::process::Command::new("rustc").args(["--print", "sysroot"]).output().expect("rustc");
    let sysroot = String::from_utf8(out.stdout).unwrap().trim().to_string();
    let library = std::path::PathBuf::from(format!("{sysroot}/lib/rustlib/src/rust/library"));
    let path = std::env::temp_dir().join(format!("concorde_raw_ptr_cast_regress_{}.rs", std::process::id()));
    let src = r#"extern crate alloc;
use alloc::boxed::Box;

pub struct Entry<T>(pub Option<T>);
pub struct MultiData { pub x: u32 }
pub struct Multi { pub data: Box<MultiData> }

pub fn allocate_bucket<T>(size: usize) -> *mut Entry<T> {
    Box::into_raw((0..size).map(|_| Entry::<T>(None)).collect()) as *mut _
}

pub fn curl_socket_ptr(m: &mut Multi) -> *const u8 {
    let ptr = &*m.data as *const _;
    ptr as *const u8
}
"#;
    std::fs::write(&path, src).expect("write temp crate");
    let mut opts = concorde_front::Options::new(library);
    opts.lazy = true;
    opts.bodies = true;
    opts.lazy_std_bodies = true;
    opts.user = Some(concorde_load::UserCrate {
        name: "raw_ptr_cast_regress".into(),
        root: path.clone(),
        edition: 2021,
        debug: true,
        features: vec![],
        cfgs: vec![],
    });
    let mut world = concorde_front::run(&opts, std::time::Instant::now())
        .expect("front")
        .into_world()
        .expect("world");
    let want = vec![
        "raw_ptr_cast_regress::allocate_bucket".to_string(),
        "raw_ptr_cast_regress::curl_socket_ptr".to_string(),
    ];
    let prep = crate::prep::prepare(&mut world, &[], &[], &want).expect("prepare");
    let _ = std::fs::remove_file(&path);

    let lang = Lang::new(&prep.facts);
    let body_refs: Vec<&Body> = prep.bodies.iter().collect();
    let mut chk = Chk::new(&prep.facts, &prep.sworld, Solver::new(&prep.sworld, prep.tcx), &lang, body_refs);
    chk.run();
    let (typed, verdicts) = chk.typed_with_verdicts(false);
    assert_eq!(verdicts.len(), 2);

    // 1. `allocate_bucket`: `.collect()` must infer `Box<[Entry<T>]>` (inner `tk::SLICE`), NOT `Box<Entry<T>>`.
    let bi_alloc = prep.body_paths.iter().position(|p| p.ends_with("::allocate_bucket")).unwrap();
    assert_eq!(verdicts[bi_alloc], Verdict::Clean, "allocate_bucket: {:?}", verdicts[bi_alloc]);
    let b_alloc = &prep.bodies[bi_alloc];
    let collect_nodes: Vec<usize> = b_alloc
        .kind
        .iter()
        .enumerate()
        .filter_map(|(i, &kd)| (kd == k::E_METHOD).then_some(i))
        .collect();
    let has_box_slice = collect_nodes.iter().any(|&i| {
        let t = typed[bi_alloc].ty[i];
        chk.s.tcx.kind(t) == tk::ADT && {
            let args = chk.s.tcx.list(chk.s.tcx.ent(t)[2]);
            args.first().is_some_and(|&a0| chk.s.tcx.kind(a0) == tk::SLICE)
        }
    });
    assert!(has_box_slice, "allocate_bucket `.collect()` must infer `Box<[Entry<T>]>` (tk::SLICE)");

    // 2. `curl_socket_ptr`: `&*m.data as *const _` must resolve to `*const MultiData` (`tk::ADT`), with zero `ALIAS_PROJ`.
    let bi_curl = prep.body_paths.iter().position(|p| p.ends_with("::curl_socket_ptr")).unwrap();
    assert_eq!(verdicts[bi_curl], Verdict::Clean, "curl_socket_ptr: {:?}", verdicts[bi_curl]);
    let b_curl = &prep.bodies[bi_curl];
    for (ni, &t) in typed[bi_curl].ty.iter().enumerate() {
        if t != 0 && t != concorde_ty::consts::UNSET && t & concorde_ty::consts::CONST_TAG == 0 {
            assert_eq!(
                chk.s.tcx.flags(t) & tf::HAS_PROJ,
                0,
                "curl_socket_ptr node {ni} left unnormalized projection"
            );
        }
    }
    let first_cast = b_curl.kind.iter().position(|&kd| kd == k::E_CAST).expect("E_CAST");
    let cty = typed[bi_curl].ty[first_cast];
    assert_eq!(chk.s.tcx.kind(cty), tk::PTR_CONST);
    assert_eq!(
        chk.s.tcx.kind(chk.s.tcx.ent(cty)[1]),
        tk::ADT,
        "`&*m.data as *const _` must resolve to `*const MultiData` (ADT)"
    );
}

/// Wave 122 ecosystem type-check regressions (`askama_derive`, `tokio-util`, `nom-7`, `nom-8`,
/// `percent-encoding`, `num-bigint`, `ordered-float`, `tinyvec`, `sha2`/`aes`, `async-channel`).
#[test]
fn wave122_ecosystem_check_regressions() {
    let src = r#"
use core::future::Future;
use core::marker::PhantomData;
use core::ops::{Add, AddAssign, Div, Shl};
use core::pin::Pin;

// 1. askama_derive: `impl<R> AddAssign<R> where Self: Add<R, Output = Self>` must resolve `*h += 1` to `usize`.
#[derive(Copy, Clone)]
pub struct SizeHint(usize, Option<usize>);
impl Add<usize> for SizeHint {
    type Output = Self;
    fn add(self, rhs: usize) -> Self { SizeHint(self.0 + rhs, self.1.map(|x| x + rhs)) }
}
impl Add<SizeHint> for SizeHint {
    type Output = Self;
    fn add(self, rhs: SizeHint) -> Self { SizeHint(self.0 + rhs.0, None) }
}
impl<R> AddAssign<R> for SizeHint where Self: Add<R, Output = Self> {
    fn add_assign(&mut self, rhs: R) { *self = *self + rhs; }
}
pub fn askama_add_assign(h: &mut SizeHint) {
    *h += 1;
}

// 2. tokio-util: `this.boxed = Pin::from(boxed)` must wait for `Pin<?P>: From<Box<F>>` before unsizing.
pub struct ReusableBox<T> {
    boxed: Pin<Box<dyn Future<Output = T> + Send>>,
}
pub fn tokio_util_pin_from<F: Future + Send + 'static>(this: &mut ReusableBox<F::Output>, boxed: Box<F>) {
    this.boxed = Pin::from(boxed);
}

// 3. nom-7.1.3: `where P: Fn(Self::Item) -> bool` inside `impl<T: InputIter> InputTakeAtPosition for T`.
pub mod m_nom7 {
    pub trait InputIter {
        type Item;
        fn position<P>(&self, predicate: P) -> Option<usize> where P: Fn(Self::Item) -> bool;
    }
    pub trait InputTakeAtPosition: Sized {
        type Item;
        fn split_at_position<P>(&self, predicate: P) -> Option<usize> where P: Fn(Self::Item) -> bool;
    }
    impl<T: InputIter> InputTakeAtPosition for T {
        type Item = <T as InputIter>::Item;
        fn split_at_position<P>(&self, predicate: P) -> Option<usize> where P: Fn(Self::Item) -> bool {
            self.position(predicate)
        }
    }
}

// 4. nom-8.0.0: nested GAT `OM::Output::map(o, Some)` & `OM::Output::bind(|| None)`.
pub trait Mode {
    type Output<T>;
    fn bind<T, F: FnOnce() -> T>(f: F) -> Self::Output<T>;
    fn map<T, U, F: FnOnce(T) -> U>(x: Self::Output<T>, f: F) -> Self::Output<U>;
}
pub trait OutputMode {
    type Output: Mode;
    type Error: Mode;
}
pub struct Check;
impl Mode for Check {
    type Output<T> = ();
    fn bind<T, F: FnOnce() -> T>(_f: F) {}
    fn map<T, U, F: FnOnce(T) -> U>(_x: (), _f: F) {}
}
pub struct OutputM<O, E>(PhantomData<(O, E)>);
impl<O: Mode, E: Mode> OutputMode for OutputM<O, E> {
    type Output = O;
    type Error = E;
}
pub type PResult<OM, I, O, E> = Result<(I, <<OM as OutputMode>::Output as Mode>::Output<O>), E>;
pub trait Parser<I> {
    type Output;
    type Error;
    fn process<OM: OutputMode>(&mut self, input: I) -> PResult<OM, I, Self::Output, Self::Error>;
}
pub struct Opt<F>(pub F);
pub mod m_nom8 {
    use super::*;
    impl<I: Clone, F: Parser<I>> Parser<I> for Opt<F> {
        type Output = Option<<F as Parser<I>>::Output>;
        type Error = <F as Parser<I>>::Error;
        fn process<OM: OutputMode>(&mut self, input: I) -> PResult<OM, I, Self::Output, Self::Error> {
            let i = input.clone();
            match self.0.process::<OutputM<OM::Output, Check>>(input) {
                Ok((i, o)) => Ok((i, OM::Output::map(o, Some))),
                Err(_) => Ok((i, OM::Output::bind(|| None))),
            }
        }
    }
}

// 5. percent-encoding: `type Chunk = u32; const BITS: usize = 8 * mem::size_of::<Chunk>();`.
type Chunk = u32;
const ASCII_RANGE_LEN: usize = 0x80;
const BITS_PER_CHUNK: usize = 8 * core::mem::size_of::<Chunk>();
pub struct AsciiSet {
    pub mask: [Chunk; ASCII_RANGE_LEN / BITS_PER_CHUNK],
}
pub fn percent_encoding_set() -> AsciiSet {
    AsciiSet { mask: [0; 4] }
}

// 6. num-bigint + ordered-float: chained binops whose LHS projection resolves in phase 2.
#[derive(Copy, Clone, PartialEq)]
pub struct BigU(u64);
impl Shl<i32> for BigU {
    type Output = BigU;
    fn shl(self, rhs: i32) -> BigU { BigU(self.0 << rhs) }
}
impl Add<BigU> for BigU {
    type Output = BigU;
    fn add(self, rhs: BigU) -> BigU { BigU(self.0 + rhs.0) }
}
impl Div<u32> for BigU {
    type Output = BigU;
    fn div(self, rhs: u32) -> BigU { BigU(self.0 / rhs as u64) }
}
impl Div<BigU> for BigU {
    type Output = BigU;
    fn div(self, rhs: BigU) -> BigU { BigU(self.0 / rhs.0) }
}
pub fn num_bigint_chained(s: BigU, q: BigU) -> BigU {
    let t = (s << 1) + q;
    t / 3u32
}

#[derive(Copy, Clone)]
pub struct OrdF<T>(pub T);
impl Add<f64> for OrdF<f64> {
    type Output = OrdF<f64>;
    fn add(self, rhs: f64) -> OrdF<f64> { OrdF(self.0 + rhs) }
}
impl Add<OrdF<f64>> for OrdF<f64> {
    type Output = OrdF<f64>;
    fn add(self, rhs: OrdF<f64>) -> OrdF<f64> { OrdF(self.0 + rhs.0) }
}
impl PartialEq<f64> for OrdF<f64> {
    fn eq(&self, other: &f64) -> bool { self.0 == *other }
}
impl PartialEq<OrdF<f64>> for OrdF<f64> {
    fn eq(&self, other: &OrdF<f64>) -> bool { self.0 == other.0 }
}
pub fn ordered_float_eq() -> bool {
    OrdF(0.0) + 0.0 == 0.0
}

// 7. tinyvec: `&[][..] as &[i32]` empty-slice cast infers element type.
pub fn tinyvec_empty_slice_cast(s: &[i32]) -> bool {
    s == (&[][..] as &[i32])
}

// 8. sha2 / aes (hybrid-array): GAT equality `where U: ArraySize<ArrayType<T> = [T; N]>`.
pub trait ArraySize {
    type ArrayType<T>;
}
pub struct U64;
impl ArraySize for U64 {
    type ArrayType<T> = [T; 64];
}
pub struct Array<T, U: ArraySize>(pub U::ArrayType<T>);
impl<T, U, const N: usize> Array<T, U>
where
    U: ArraySize<ArrayType<T> = [T; N]>,
{
    pub const fn cast_slice_to_core(slice: &[Self]) -> &[[T; N]] {
        unsafe { core::slice::from_raw_parts(slice.as_ptr().cast(), slice.len()) }
    }
}
pub trait BlockSizeUser {
    type BlockSize: ArraySize;
}
pub type Block<B> = Array<u8, <B as BlockSizeUser>::BlockSize>;
pub struct Sha256VarCore;
impl BlockSizeUser for Sha256VarCore {
    type BlockSize = U64;
}
pub fn sha2_cast_slice(blocks: &[Block<Sha256VarCore>]) -> &[[u8; 64]] {
    Array::cast_slice_to_core(blocks)
}

// 9. async-channel (pin-project-lite): closure casting `self as *mut Self` reborrows `*self`, not moving `self`.
pub struct PinnedRecv(u32);
fn use_ptr(_p: &mut *mut PinnedRecv) {}
pub fn pin_project_cast_reborrow(x: &mut PinnedRecv) -> Pin<&mut PinnedRecv> {
    let _ = || use_ptr(&mut (x as *mut PinnedRecv));
    unsafe { Pin::new_unchecked(x) }
}

// 10. P0 `FlattenCompat` + `elf/dwarf.rs` (`Iterator::map` must NOT equate `Self` across rigid `Iterator::Item` projs).
pub fn dwarf_map_item_distinct(
    prologues: impl ExactSizeIterator<Item = (u64, u32)>,
) -> usize {
    fn consume(it: impl ExactSizeIterator<Item = (u64, &'static [u8])>) -> usize {
        it.len()
    }
    consume(prologues.map(|(off, _op)| (off, &b"ok"[..])))
}

// 11. itertools `peek_nth`: `normalize_env_clauses` must replace+dedup, not duplicate `FnOnce` bounds.
pub fn itertools_peek_nth_dedup<I, F>(iter: &mut I, pred: F) -> bool
where
    I: Iterator,
    F: FnOnce(&I::Item) -> bool,
{
    if let Some(x) = iter.next() { pred(&x) } else { false }
}

// 12. concorde-resolve `twin/mod.rs`: `impl Fn(...) -> u32` must NOT inject concrete `u32: Sized` into ParamEnv.
pub fn twin_run_concrete_env_no_hijack(
    bodies: &[u32],
    pass: impl Fn(u32) -> u32 + Sync,
) -> usize {
    const BLOCK: usize = 64;
    let nb = bodies.len();
    let n_blocks = nb.div_ceil(BLOCK);
    let _ = pass(0);
    let blocks: Vec<Option<usize>> = (0..n_blocks).map(|_| None).collect();
    let bi: usize = 0;
    if bi >= n_blocks { blocks.len() } else { 0 }
}

// 13. tokio `#[tokio::test]`: `Pin<&mut F>` coerces unsized to `Pin<&mut dyn Future<Output = ()>>`.
pub fn tokio_pin_mut_unsize<F: Future<Output = ()>>(fut: Pin<&mut F>) -> Pin<&mut dyn Future<Output = ()>> {
    fut
}

// 14. annotate-snippets: `&Cow<'a, str>` deref-coerces to `&str` inside `Cow::Borrowed(value)`.
pub struct WrapCow<'a>(pub Option<std::borrow::Cow<'a, str>>);
pub fn annotate_snippets_cow<'a>(value: &'a std::borrow::Cow<'a, str>) -> WrapCow<'a> {
    WrapCow(Some(std::borrow::Cow::Borrowed(value)))
}

// 15. crossbeam-channel `tests/golang.rs`: `for k in 0..4 { let k = k.clone(); c[k].wrapping_add(1); }`.
pub fn crossbeam_golang_index_clone(c: &[usize; 4]) -> usize {
    let mut sum = 0;
    for k in 0..4 {
        let k = k.clone();
        sum += c[k].wrapping_add(1);
    }
    sum
}

// 16. ahash `random_state.rs`: nested `Box::new(Box::new(Concrete))` does NOT stall inner `Box` unsize.
pub trait RandSrc: Send + Sync {}
pub struct DefRand;
impl RandSrc for DefRand {}
pub fn ahash_nested_box_unsize() -> Box<Box<dyn RandSrc>> {
    Box::new(Box::new(DefRand))
}

// 17. serde_json `value/from.rs:251`: `iter.into_iter().map(|(k, v)| (k.into(), v.into())).collect()`.
pub struct JsonVal;
pub struct JsonMap(Vec<(String, JsonVal)>);
impl FromIterator<(String, JsonVal)> for JsonMap {
    fn from_iter<T: IntoIterator<Item = (String, JsonVal)>>(iter: T) -> Self {
        JsonMap(iter.into_iter().collect())
    }
}
pub fn serde_json_from_iter<K: Into<String>, V: Into<JsonVal>, I: IntoIterator<Item = (K, V)>>(iter: I) -> JsonMap {
    iter.into_iter().map(|(k, v)| (k.into(), v.into())).collect()
}

// 18. clap_builder `arg.rs:3691`: `ifs: impl IntoIterator<Item = (impl Into<Id>, impl Into<OsStr>)>`.
pub struct ClapId;
pub struct ClapOs;
pub fn clap_required_if_eq_any(
    r_ifs: &mut Vec<(ClapId, ClapOs)>,
    ifs: impl IntoIterator<Item = (impl Into<ClapId>, impl Into<ClapOs>)>,
) {
    r_ifs.extend(ifs.into_iter().map(|(id, val)| (id.into(), val.into())));
}

// 19. itertools `adaptors/mod.rs:1028`: `self.iter.filter_map(|v| transpose_result(v.map(&mut f))).fold(init, fold_f)`.
fn transpose_res<T, E>(r: Result<Option<T>, E>) -> Option<Result<T, E>> {
    match r {
        Ok(Some(v)) => Some(Ok(v)),
        Ok(None) => None,
        Err(e) => Some(Err(e)),
    }
}
pub struct FilterMapOk<I, F> { pub iter: I, pub f: F }
pub mod m_itertools {
    use super::*;
    impl<I, F, T, U, E> Iterator for FilterMapOk<I, F>
    where
        I: Iterator<Item = Result<T, E>>,
        F: FnMut(T) -> Option<U>,
    {
        type Item = Result<U, E>;
        fn next(&mut self) -> Option<Self::Item> { None }
        fn fold<Acc, Fold>(self, init: Acc, fold_f: Fold) -> Acc
        where
            Fold: FnMut(Acc, Self::Item) -> Acc,
        {
            let mut f = self.f;
            self.iter
                .filter_map(|v| transpose_res(v.map(&mut f)))
                .fold(init, fold_f)
        }
    }
}

// 20. bitvec `domain.rs:323`: concrete `TryInto::Error` projection with `ParamEnv` `TryFrom` + blanket `TryFrom`
// settles as rigid projection at phase 2 instead of leaving `E0282` (`InferLeft`).
pub trait RefLike {
    type Ref;
}
pub struct AddrA<T>(core::marker::PhantomData<T>);
pub struct AddrB<T>(core::marker::PhantomData<T>);
impl<T> RefLike for AddrA<T> { type Ref = T; }
impl<T> RefLike for AddrB<T> { type Ref = T; }
pub fn bitvec_try_into_rigid_err<A: RefLike, B: RefLike>(body: A::Ref) -> B::Ref
where
    B::Ref: TryFrom<A::Ref>,
{
    body.try_into().unwrap_or_else(|_| unreachable!())
}

// 21. bevy_ecs `query/iter.rs:2483`: fixed-point `normalize_env_clauses` propagates
// `<<EntityList as IntoIterator>::IntoIter as Iterator>::Item = <EntityList as IntoIterator>::Item`
// into `<EntityList as IntoIterator>::Item: EntityEq`.
pub trait EntityEq {}
pub trait EntitySetIter: Iterator<Item: EntityEq> {}
pub trait EntitySet: IntoIterator<IntoIter: EntitySetIter> {}
pub fn query_many_inner<I: Iterator<Item: EntityEq>, L: IntoIterator<IntoIter = I>>(_: L) {}
pub fn bevy_ecs_query_many_unique<I: EntitySetIter, L: EntitySet<IntoIter = I>>(list: L) {
    query_many_inner::<I, L>(list);
}

// 22. ring `aead/gcm/fallback.rs:255`: `u64::from_be_bytes` (`[u8; size_of::<Self>()]`) folds `size_of::<Self>()`
// to `8`, letting `ArraySplitMap<I, O, CN, ON>` bind `CN = 8` and `ON = 2` (NOT `{const-error}`).
pub trait ArraySplitMap<I, O, const CN: usize, const ON: usize> {
    fn array_split_map(self, f: impl Fn([I; CN]) -> O) -> [O; ON];
}
impl<I, O> ArraySplitMap<I, O, 4, 4> for [I; 16] {
    fn array_split_map(self, _f: impl Fn([I; 4]) -> O) -> [O; 4] { unreachable!() }
}
impl<I, O> ArraySplitMap<I, O, 8, 2> for [I; 16] {
    fn array_split_map(self, _f: impl Fn([I; 8]) -> O) -> [O; 2] { unreachable!() }
}
pub fn ring_array_split_map_be_bytes(input: &[[u8; 16]]) -> [u64; 2] {
    let mut out = [0u64; 2];
    input.into_iter().for_each(|&block| {
        let words = block.array_split_map(u64::from_be_bytes);
        out = words;
    });
    out
}

// 23. crypto-bigint / p256: `Uint<{ 256 / crate::Limb::BITS }>` evaluates inherent associated const `Limb::BITS`
// inside a `k::CONST_ARG` expression so `U128` (`Uint<2>`) and `U256` (`Uint<4>`) stay distinct impls.
pub struct Limb(pub u64);
impl Limb {
    pub const BITS: usize = 64;
}
pub struct BigUintC<const LIMBS: usize>([u64; LIMBS]);
pub type U128C = BigUintC<{ 128 / crate::Limb::BITS }>;
pub type U256C = BigUintC<{ 256 / crate::Limb::BITS }>;
pub trait ArrEnc {
    type ByteSize;
}
impl ArrEnc for U128C { type ByteSize = [u8; 16]; }
impl ArrEnc for U256C { type ByteSize = [u8; 32]; }
pub fn crypto_bigint_u256_bytes(_: <U256C as ArrEnc>::ByteSize) -> [u8; 32] {
    [0u8; 32]
}

// 24. bitstream-io `CheckedSigned::new`: `SignedBitCount<?MAX>: From<SignedBitCount<8>>` via blanket
// `impl<T> From<T> for T` binds `?MAX = 8` from `goal[1]` into `tref[1]`.
pub struct BitCnt<const MAX: u32>(pub u32);
pub struct CheckedS<const MAX: u32, S>(pub BitCnt<MAX>, pub S);
impl<const MAX: u32, S> CheckedS<MAX, S> {
    pub fn new(count: impl TryInto<BitCnt<MAX>>, value: S) -> Result<Self, ()> {
        Ok(Self(count.try_into().map_err(|_| ())?, value))
    }
}
pub fn bitstream_io_checked_signed() -> Result<CheckedS<8, i8>, ()> {
    CheckedS::new(BitCnt::<8>(8), -128i8)
}

// 25. either `src/lib.rs:1795`: `deref_tail_open` checks `eval(Deref) != No` so `Either<Range<{int}>, RangeFrom<{int}>>`
// picks `Iterator::count` before `int_fallback`, unifying `9` with `usize` (NOT `i32`).
pub enum MyEither<L, R> { Left(L), Right(R) }
impl<L: core::ops::Deref, R: core::ops::Deref<Target = L::Target>> core::ops::Deref for MyEither<L, R> {
    type Target = L::Target;
    fn deref(&self) -> &Self::Target {
        match self { MyEither::Left(l) => l, MyEither::Right(r) => r }
    }
}
impl<L: Iterator, R: Iterator<Item = L::Item>> Iterator for MyEither<L, R> {
    type Item = L::Item;
    fn next(&mut self) -> Option<Self::Item> {
        match self { MyEither::Left(l) => l.next(), MyEither::Right(r) => r.next() }
    }
}
pub fn either_deref_iter_count() {
    let x = 3;
    let mut iter = match x {
        3 => MyEither::Left(0..10),
        _ => MyEither::Right(17..),
    };
    assert_eq!(iter.next(), Some(0));
    assert_eq!(iter.count(), 9);
}

// 29. ring AES-GCM: `Rw::walk` must rewrite `(tk::FN_PTR, k::TY_FN)` anon consts inside `Block` fn ptr args.
mod m_ring_aes {
    use core::mem::MaybeUninit;
    pub const BLOCK_LEN: usize = 16;
    pub type Block = [u8; BLOCK_LEN];
    pub struct Key(u32);
    pub fn encrypt_block(a: Block, key: &Key, f: unsafe extern "C" fn(&Block, *mut Block, &Key)) -> Block {
        let mut out = MaybeUninit::<Block>::uninit();
        unsafe {
            f(&a, out.as_mut_ptr(), key);
            out.assume_init()
        }
    }
}

// 30. bitvec: `prepare_sig_consts` must traverse `TY_MACRO` expansions so `const A: mk_arr!(20)` evaluates.
mod m_bitvec_macro {
    macro_rules! mk_arr {
        ($n:expr) => {
            [u8; ($n + 7) / 8]
        };
    }
    pub const A: mk_arr!(20) = [0u8; 3];
    pub fn bitvec_ty_macro_const() -> usize {
        A.len()
    }
}

// 31. heapless: GAT `Storage::Buffer<T>` struct unsizing normalizes `last_field_ty` and skips tail-only param `S`.
mod m_heapless {
    use core::cell::{Cell, UnsafeCell};
    pub trait Storage {
        type Buffer<T>: ?Sized;
    }
    pub struct OwnedStorage<const N: usize>;
    pub struct ViewStorage;
    impl<const N: usize> Storage for OwnedStorage<N> {
        type Buffer<T> = [T; N];
    }
    impl Storage for ViewStorage {
        type Buffer<T> = [T];
    }
    pub struct QueueInner<T, S: Storage + ?Sized> {
        pub head: usize,
        pub buf: UnsafeCell<S::Buffer<Cell<T>>>,
    }
    pub fn unsize_queue(q: &QueueInner<u8, OwnedStorage<4>>) -> &QueueInner<u8, ViewStorage> {
        q
    }
}

// 32. p256 / crypto-bigint: header const macro `nlimbs!(256)` + `<U128>::LIMBS / 2` + `U64::LIMBS * 3`.
mod m_cbi {
    macro_rules! nlimbs {
        ($b:expr) => {
            $b / 64
        };
    }
    pub struct Uint<const LIMBS: usize>(pub [u64; LIMBS]);
    impl<const LIMBS: usize> Uint<LIMBS> {
        pub const LIMBS: usize = LIMBS;
    }
    pub type U64 = Uint<1>;
    pub type U128 = Uint<{ nlimbs!(128) }>;
    pub type U256 = Uint<{ nlimbs!(256) }>;
    pub trait ConcatMixed<Rhs = Self> {
        type MixedOutput;
        fn concat_mixed(&self, rhs: &Rhs) -> Self::MixedOutput;
    }
    impl ConcatMixed<Uint<{ <U128>::LIMBS / 2 }>> for U128 {
        type MixedOutput = Uint<{ U64::LIMBS * 3 }>;
        fn concat_mixed(&self, _rhs: &Uint<{ <U128>::LIMBS / 2 }>) -> Self::MixedOutput {
            Uint([0; 3])
        }
    }
    pub fn concat_u128_u64(a: U128, b: U64, c: U256) -> (Uint<3>, usize) {
        (a.concat_mixed(&b), c.0.len())
    }
}

// 33. nom-7 `tests/issues.rs:69`: `length_data(be_u16)(b"012346")` resolves `?I = &[u8]` from `FnOnce::Output` before coercion.
mod m_nom7_call {
    fn be_u16(i: &[u8]) -> Result<(&[u8], u16), ()> {
        Ok((i, 0))
    }
    fn length_data<I, F>(mut f: F) -> impl FnMut(I) -> Result<(I, I), ()>
    where
        F: FnMut(I) -> Result<(I, u16), ()>,
    {
        move |i: I| {
            let (rest, _) = f(i)?;
            let (rest2, _) = f(rest)?;
            Ok((rest2, rest2))
        }
    }
    pub fn nom7_length_data_call() -> Result<(&'static [u8], &'static [u8]), ()> {
        let mut p = length_data(be_u16);
        p(b"012346")
    }
    pub trait InputTake {}
    impl InputTake for &[u8] {}
    fn be_u16_gen<I: InputTake, E>(i: I) -> Result<(I, u16), E> {
        Ok((i, 0))
    }
    fn length_data_gen<I: InputTake, E, F>(mut f: F) -> impl FnMut(I) -> Result<(I, I), E>
    where
        F: FnMut(I) -> Result<(I, u16), E>,
    {
        move |i: I| {
            let (rest, _) = f(i)?;
            let (rest2, _) = f(rest)?;
            Ok((rest2, rest2))
        }
    }
    pub fn nom7_length_data_let_annotated() {
        let _: Result<(&[u8], &[u8]), ()> = length_data(be_u16)(b"012346");
        let _: Result<(&[u8], &[u8]), (&[u8], u8)> = length_data_gen(be_u16_gen)(b"012346");
    }
}

// 34. i_overlay-4.5.2: `later_trait_fits` must wait in phase 0 for same trait at later autoderef step (`Vec<?T> -> [?T]`).
mod m_ioverlay {
    #[derive(Clone, Copy)]
    pub struct IntPoint(pub i32, pub i32);
    pub type IntPath = Vec<IntPoint>;
    pub type IntShape = Vec<IntPath>;
    pub type IntShapes = Vec<IntShape>;
    pub trait IntSlice {
        fn slice_by_line(&self, line: [IntPoint; 2]) -> IntShapes;
    }
    impl IntSlice for IntShapes {
        fn slice_by_line(&self, _: [IntPoint; 2]) -> IntShapes { Vec::new() }
    }
    impl IntSlice for IntShape {
        fn slice_by_line(&self, _: [IntPoint; 2]) -> IntShapes { Vec::new() }
    }
    impl IntSlice for [IntPoint] {
        fn slice_by_line(&self, _: [IntPoint; 2]) -> IntShapes { Vec::new() }
    }
    pub fn slice_vec_point() -> usize {
        let path = vec![IntPoint(10, -10), IntPoint(10, 10)];
        let result = path.slice_by_line([IntPoint(-15, -20), IntPoint(-15, 20)]);
        result.len()
    }
}

// 35. matchit-0.8.4: source-order coercion precedence (`router.insert(*r, r.to_owned())` before `router.insert(*r, r)`).
mod m_matchit {
    pub struct Router<T>(Option<T>);
    impl<T> Router<T> {
        pub fn new() -> Self { Self(None) }
        pub fn insert(&mut self, _route: impl Into<String>, value: T) -> Result<(), ()> {
            self.0 = Some(value);
            Ok(())
        }
        pub fn remove(&mut self, _route: impl Into<String>) -> Option<T> {
            self.0.take()
        }
    }
    pub fn remove_test(routes: Vec<&'static str>, ops: Vec<(bool, &'static str, Option<&'static str>)>) {
        let mut router = Router::new();
        for route in routes.iter() {
            assert_eq!(router.insert(*route, route.to_owned()), Ok(()));
        }
        for (ins, route, expected) in ops.iter() {
            if *ins {
                assert_eq!(router.insert(*route, route), Ok(()));
            } else {
                assert_eq!(router.remove(*route), *expected);
            }
        }
    }
}

// 36. crypto-bigint-0.5.5 (`#3571` §1): `walk_bound_args` updates omitted `Rhs = Self` default when `Self` is rewritten.
mod m_cbi_default_self {
    pub struct Uint<const N: usize>([u64; N]);
    pub type U64 = Uint<{ 64 / 64 }>;
    pub trait ConcatMixed<Rhs = Self> {
        type MixedOutput;
    }
    impl ConcatMixed<Uint<1>> for Uint<1> {
        type MixedOutput = Uint<2>;
    }
    impl ConcatMixed<Uint<2>> for Uint<1> {
        type MixedOutput = Uint<3>;
    }
    pub trait ResidueParams {}
    pub struct TestMod;
    impl ResidueParams for TestMod where U64: ConcatMixed<MixedOutput = Uint<{ 1 + 1 }>> {}
    fn require_params<P: ResidueParams>() {}
    pub fn check_default_self_bound() {
        require_params::<TestMod>();
    }
}

// 37. bitvec-1.1.1 (`constexpr_macros::DATA`): block-local `type Celled` inside `static mut DATA: BitArr!(..., Celled)`.
mod m_bitvec_block_type {
    pub const fn elts<T>(n: usize) -> usize { (n + 7) / 8 }
    macro_rules! mk_arr {
        ($len:expr, $t:ty) => { [$t; elts::<$t>($len)] };
    }
    pub fn static_data_block_type() -> usize {
        {
            type Celled = core::cell::Cell<u16>;
            static mut DATA: mk_arr!(20, Celled) = [const { core::cell::Cell::new(0) }; 3];
            unsafe { (&raw const DATA).cast::<Celled>().is_null() as usize }
        }
    }
}

// 38. zerocopy-0.8.66 (`src/impls.rs:1199` + `src/pointer/mod.rs:293`):
// braced negative `i128` const paths (`{ crate::STRUCT_VARIANT_ID }`, `{ crate::REPR_C_UNION_VARIANT_ID }`)
// in impl headers + `where` bounds, and shorthand `T::Type` (`F_QSELF == 0`) rewritten in impl `tref`s.
pub const ZC_STRUCT_VARIANT_ID: i128 = -1;
pub const ZC_REPR_C_UNION_VARIANT_ID: i128 = -3;
mod m_zerocopy_const_proj {
    use core::marker::PhantomData;
    pub trait HasField<K, const VARIANT_ID: i128, const FIELD_ID: i128> {
        type Type: ?Sized;
    }
    pub trait Cast<Src: ?Sized, Dst: ?Sized> {}
    pub struct Projection<K, const VARIANT_ID: i128, const FIELD_ID: i128>(PhantomData<K>);
    impl<T, K, const FIELD_ID: i128> Cast<T, T::Type>
        for Projection<K, { crate::ZC_REPR_C_UNION_VARIANT_ID }, FIELD_ID>
    where
        T: ?Sized + HasField<K, { crate::ZC_REPR_C_UNION_VARIANT_ID }, FIELD_ID>,
    {
    }
    impl<T> HasField<(), { crate::ZC_STRUCT_VARIANT_ID }, { 0 }> for (T,) {
        type Type = T;
    }
    impl HasField<(), { crate::ZC_REPR_C_UNION_VARIANT_ID }, { 0 }> for u64 {
        type Type = u32;
    }
    fn project_field<Src, K, const V: i128, const F: i128>(_: Src) -> PhantomData<Src::Type>
    where
        Src: HasField<K, V, F>,
    {
        PhantomData
    }
    fn require_cast<P: Cast<Src, Dst>, Src: ?Sized, Dst: ?Sized>() {}
    pub fn zerocopy_tuple_and_union_proj(t: (u16,)) -> PhantomData<u16> {
        require_cast::<Projection<(), { crate::ZC_REPR_C_UNION_VARIANT_ID }, { 0 }>, u64, u32>();
        project_field::<(u16,), _, { crate::ZC_STRUCT_VARIANT_ID }, { 0 }>(t)
    }
}

// 39. wesl-0.6.0 (`src/resolver.rs:423,462`):
// `coerce_unknown_source` waits in phase 1 for `local_pending` (`&&Mod -> &Mod`) and live `UNOP` (`&Pkg -> *const Pkg`).
mod m_wesl_try_fold {
    pub struct Pkg {
        pub name: &'static str,
        pub deps: &'static [&'static Pkg],
        pub root: Mod,
    }
    pub struct Mod {
        pub name: &'static str,
        pub submodules: &'static [&'static Mod],
    }
    pub fn resolve_pkg_and_mod<'a>(
        root_pkg: &'a Pkg,
        segs: &[&str],
    ) -> Result<&'a Mod, ()> {
        let mut cur_pkg = root_pkg;
        let pkg = segs.iter().try_fold(&mut cur_pkg, |p, seg| {
            if let Some(found) = p.deps.iter().find(|d| d.name == *seg) {
                *p = found;
                Ok(p)
            } else {
                Err(())
            }
        })?;
        let mut cur_mod = &pkg.root;
        for seg in segs {
            if let Some(submod) = cur_mod.submodules.iter().find(|m| m.name == *seg) {
                cur_mod = submod;
            }
        }
        let _same = core::ptr::eq(root_pkg, *pkg);
        Ok(cur_mod)
    }
    pub fn test_wesl_exact(packages: &[&'static Pkg], pkg_parts: &[&str], comp: &str) -> bool {
        let Some(root_pkg) = pkg_parts
            .first()
            .and_then(|name| packages.iter().find(|p| p.root.name == *name))
        else { return false };
        let Ok(pkg) = pkg_parts.iter().skip(1).try_fold(root_pkg, |dep, name| {
            dep.deps.iter().find(|p| p.root.name == *name).ok_or(())
        }) else { return false };
        let mut cur_mod = &pkg.root;
        if let Some(submod) = cur_mod.submodules.iter().find(|m| m.name == comp) {
            cur_mod = submod;
        }
        let _ = cur_mod.name;
        let mut queue = std::collections::VecDeque::new();
        queue.extend(packages.iter().map(|p| (p.root.name.to_string(), *p)));
        while let Some((_name, candidate)) = queue.pop_front() {
            if core::ptr::eq(candidate, *pkg) {
                return true;
            }
        }
        false
    }
}

// 40. zerocopy-0.8.66 (`src/impls.rs:1199:9`): macro call `{ crate::zc_ident_id!($CurrI) }` inside `CONST_ARG`
// of `impl HasField` inside `const _: () = unsafe { ... };` must fold expanded `E_LIT` child tokens (`0` vs `1`).
#[macro_export]
macro_rules! zc_ident_id {
    ($field:ident) => { 99i128 };
    ($field:literal) => { $field };
}
mod m_zerocopy_macro_const_arg {
    pub trait Foo { fn is_safe(_: &Self) -> bool { true } }
    pub trait HasField<Client, Vis, const VARIANT_ID: i128, const FIELD_ID: i128> {
        type Type: ?Sized;
    }
    pub struct Ptr<'a, T: ?Sized>(&'a T);
    impl<'a, T: ?Sized> Ptr<'a, T> {
        pub fn project<Client, Vis, const V: i128, const F: i128>(self) -> &'a T::Type
        where T: HasField<Client, Vis, V, F> { unreachable!() }
    }
    macro_rules! impl_tuple {
        ($($T:ident $I:tt),+ $(,)?) => { impl_tuple!(@all [] [$($T $I)+]); };
        (@all [$($head_T:ident $head_I:tt)*] [$next_T:ident $next_I:tt $($tail:tt)*]) => {
            impl<$($head_T: Foo,)* $next_T: Foo> Foo for ($($head_T,)* $next_T,) {
                fn is_safe(_: &Self) -> bool {
                    let p: Ptr<'_, Self> = unreachable!();
                    $(Foo::is_safe(p.project::<(), _, { crate::ZC_STRUCT_VARIANT_ID }, { crate::zc_ident_id!($head_I) }>()) &&)*
                        Foo::is_safe(p.project::<(), _, { crate::ZC_STRUCT_VARIANT_ID }, { crate::zc_ident_id!($next_I) }>())
                }
            }
            impl_tuple!(@variants [$($head_T $head_I)* $next_T $next_I] [] [$($head_T $head_I)* $next_T $next_I]);
            impl_tuple!(@all [$($head_T $head_I)* $next_T $next_I] [$($tail)*]);
        };
        (@all [$($head_T:ident $head_I:tt)*] []) => {};
        (@variants [$($AllT:ident $AllI:tt)+] [$($BeforeT:ident)*] [$CurrT:ident $CurrI:tt $($AfterT:ident $AfterI:tt)*]) => {
            unsafe impl<Client, $($AllT),+> HasField<Client, (), { crate::ZC_STRUCT_VARIANT_ID }, { crate::zc_ident_id!($CurrI) }> for ($($AllT,)+) {
                type Type = $CurrT;
            }
            impl_tuple!(@variants [$($AllT $AllI)+] [$($BeforeT)* $CurrT] [$($AfterT $AfterI)*]);
        };
        (@variants [$($AllT:ident $AllI:tt)+] [$($BeforeT:ident)*] []) => {};
    }
    const _: () = unsafe {
        impl_tuple! { A 0, B 1 };
    };
    impl Foo for u8 {}
    impl Foo for u16 {}
    pub fn check_tuple2_is_safe<A: Foo, B: Foo>(x: &(A, B)) -> bool {
        let p = Ptr(x);
        Foo::is_safe(p.project::<(), _, { crate::ZC_STRUCT_VARIANT_ID }, { crate::zc_ident_id!(0) }>())
            && Foo::is_safe(p.project::<(), _, { crate::ZC_STRUCT_VARIANT_ID }, { crate::zc_ident_id!(1) }>())
    }
}

// 41. unsynn-0.3.0 (`src/combinator.rs:400`): explicit turbofish `Either::<A, B>::First(...)` fills omitted trailing defaults.
mod m_unsynn_enum_defaults {
    pub struct Inv;
    pub enum Either<A, B, C = Inv, D = Inv> {
        First(A),
        Second(B),
        Third(C),
        Fourth(D),
    }
    impl<A, B, C, D> Either<A, B, C, D> {
        pub fn into2<T>(self) -> T where A: Into<T>, B: Into<T> {
            match self {
                Either::First(a) => a.into(),
                Either::Second(b) => b.into(),
                _ => unreachable!(),
            }
        }
    }
    pub fn unsynn_either_into2() -> u64 {
        let either = Either::<u32, u64>::First(42u32);
        either.into2()
    }
}

// 42. referencing-0.33.0 (`src/meta.rs:84,153`): `Lazy::new(|| [("...", &*DRAFT4)])` array-of-tuples closure body
// propagates expected type into tuple elements so `&Arc<Value>` deref-coerces to `&Value`.
mod m_referencing_lazy_array {
    use core::ops::Deref;
    use std::sync::Arc;
    pub struct Value(pub u32);
    pub struct MyLazy<T, F = fn() -> T>(core::marker::PhantomData<(T, F)>);
    impl<T, F> MyLazy<T, F> {
        pub const fn new(_f: F) -> MyLazy<T, F> { Self(core::marker::PhantomData) }
    }
    impl<T, F: FnOnce() -> T> Deref for MyLazy<T, F> {
        type Target = T;
        fn deref(&self) -> &T { unreachable!() }
    }
    pub static DRAFT4: MyLazy<Arc<Value>> = MyLazy::new(|| Arc::new(Value(4)));
    pub fn referencing_lazy_meta() -> MyLazy<[(&'static str, &'static Value); 1]> {
        MyLazy::new(|| [("draft4", &*DRAFT4)])
    }
}

// 43. n0-error-1.0.3 (`spez!` autoref specialization): `impl Match1 for &&&Match<AnyError>` must NOT
// eagerly bind `&&&Match<?T>` to `AnyError` in Phase 0 before `Cell::new(Some(expr))` resolves `?T`.
mod m_n0_error_spez {
    use core::cell::Cell;
    use core::fmt::Display;
    pub struct AnyError;
    pub trait StackError {}
    pub struct MyStackErr;
    impl StackError for MyStackErr {}
    pub struct MyStdErr;
    impl core::fmt::Debug for MyStdErr { fn fmt(&self, _: &mut core::fmt::Formatter<'_>) -> core::fmt::Result { Ok(()) } }
    impl Display for MyStdErr { fn fmt(&self, _: &mut core::fmt::Formatter<'_>) -> core::fmt::Result { Ok(()) } }
    impl core::error::Error for MyStdErr {}

    fn spez_to_any_string(s: String) -> AnyError {
        struct Match<T>(Cell<Option<T>>);
        trait Match1 { type Return; fn spez(&self) -> Self::Return; }
        impl Match1 for &&&Match<AnyError> { type Return = AnyError; fn spez(&self) -> AnyError { self.0.take().unwrap() } }
        trait Match2 { type Return; fn spez(&self) -> Self::Return; }
        impl<T: StackError> Match2 for &&Match<T> { type Return = AnyError; fn spez(&self) -> AnyError { let _ = self.0.take().unwrap(); AnyError } }
        trait Match3 { type Return; fn spez(&self) -> Self::Return; }
        impl<T: core::error::Error> Match3 for &Match<T> { type Return = AnyError; fn spez(&self) -> AnyError { let _ = self.0.take().unwrap(); AnyError } }
        trait Match4 { type Return; fn spez(&self) -> Self::Return; }
        impl<T: Display> Match4 for Match<T> { type Return = AnyError; fn spez(&self) -> AnyError { let _ = self.0.take().unwrap(); AnyError } }
        (&&&&Match(Cell::new(Some(s)))).spez()
    }
    pub fn n0_error_spez_dispatch() -> (AnyError, AnyError, AnyError, AnyError) {
        let a = spez_to_any_string(String::from("sad face"));
        let b = {
            struct Match<T>(Cell<Option<T>>);
            trait Match1 { type Return; fn spez(&self) -> Self::Return; }
            impl Match1 for &&&Match<AnyError> { type Return = AnyError; fn spez(&self) -> AnyError { self.0.take().unwrap() } }
            trait Match2 { type Return; fn spez(&self) -> Self::Return; }
            impl<T: StackError> Match2 for &&Match<T> { type Return = AnyError; fn spez(&self) -> AnyError { let _ = self.0.take().unwrap(); AnyError } }
            (&&&Match(Cell::new(Some(MyStackErr)))).spez()
        };
        let c = {
            struct Match<T>(Cell<Option<T>>);
            trait Match1 { type Return; fn spez(&self) -> Self::Return; }
            impl Match1 for &&&Match<AnyError> { type Return = AnyError; fn spez(&self) -> AnyError { self.0.take().unwrap() } }
            trait Match2 { type Return; fn spez(&self) -> Self::Return; }
            impl<T: core::error::Error> Match2 for &Match<T> { type Return = AnyError; fn spez(&self) -> AnyError { let _ = self.0.take().unwrap(); AnyError } }
            (&&Match(Cell::new(Some(MyStdErr)))).spez()
        };
        let d = {
            struct Match<T>(Cell<Option<T>>);
            trait Match1 { type Return; fn spez(&self) -> Self::Return; }
            impl Match1 for &&&Match<AnyError> { type Return = AnyError; fn spez(&self) -> AnyError { self.0.take().unwrap() } }
            trait Match2 { type Return; fn spez(&self) -> Self::Return; }
            impl<T: Display> Match2 for Match<T> { type Return = AnyError; fn spez(&self) -> AnyError { let _ = self.0.take().unwrap(); AnyError } }
            (&&&&Match(Cell::new(Some(AnyError)))).spez()
        };
        (a, b, c, d)
    }
}

// 44. iroh-relay-1.7.0 (`src/http.rs:179`, `n0-error-macros`): bare unit-struct `Self` pattern (`let Self = self;`).
mod m_iroh_unit_self_pat {
    pub struct UnsupportedRelayProtocolVersion;
    impl UnsupportedRelayProtocolVersion {
        pub fn fmt_message(&self) -> &'static str {
            let Self = self;
            "unsupported"
        }
        pub fn match_self(self) -> u32 {
            match self {
                Self => 42,
            }
        }
    }
}

// 45. futures-buffered-0.2.14 (`src/join_output.rs:85`): `*mut [?E] as *mut [T]` raw slice pointer cast
// must wait until phase 2 before unifying `?E` with `T` so `core::mem::replace` binds `?E = MaybeUninit<T>` first.
mod m_futures_buffered_raw_slice_cast {
    use core::mem::MaybeUninit;
    pub struct JoinOutput<T> {
        values: Box<[MaybeUninit<T>]>,
    }
    impl<T> JoinOutput<T> {
        pub unsafe fn take_vec(&mut self) -> Vec<T> {
            let values = core::mem::replace(&mut self.values, Vec::new().into_boxed_slice());
            unsafe { Box::from_raw(Box::into_raw(values) as *mut [T]) }.into_vec()
        }
    }
}

// 46. rav1e-0.8.1 (`src/lrf.rs:1429`, `#3896`): `{integer}` receiver unified with `usize` after deferral must not
// bind 0-arg `x.ilog()` to 2-arg inherent `core::num::<impl usize>::ilog(self, base)` when 1-arg trait `ILog::ilog`
// is in scope.
mod m_rav1e_ilog {
    pub trait ILog {
        fn ilog(self) -> usize;
    }
    impl ILog for usize {
        fn ilog(self) -> usize {
            (usize::BITS - self.leading_zeros()) as usize
        }
    }
    pub fn lrf_unit_log2(shift: usize) -> usize {
        let mut y_unit_size = 1 << (8 - shift);
        let y_unit_log2 = y_unit_size.ilog() - 1;
        let _: usize = y_unit_size;
        y_unit_size = y_unit_size + 1;
        let _ = y_unit_size;
        y_unit_log2
    }
}

// 47. num-bigint-0.4.8 (`#3905`, `src/biguint.rs:531` + `src/biguint/multiplication.rs:361,382`):
// `let t = (s << 1) + q; t / 3u32` and `let r3 = ((p2 + x2) * 2 - x0) * ...; (r3 - &r1) / 3u32` must wait for
// upstream `let`-binding `pk::COERCE` before `fire_binop` falls back to unifying `t` with `3u32` / `r3` with `&r1`.
mod m_num_bigint {
    use core::ops::{Add, Div, Mul, Shl, Sub};
    #[derive(Clone)]
    pub struct Big(pub u64);
    impl Shl<i32> for &Big {
        type Output = Big;
        fn shl(self, rhs: i32) -> Big { Big(self.0 << rhs) }
    }
    impl Shl<usize> for &Big {
        type Output = Big;
        fn shl(self, rhs: usize) -> Big { Big(self.0 << rhs) }
    }
    impl Add<Big> for Big {
        type Output = Big;
        fn add(self, rhs: Big) -> Big { Big(self.0 + rhs.0) }
    }
    impl Sub<Big> for Big {
        type Output = Big;
        fn sub(self, rhs: Big) -> Big { Big(self.0 - rhs.0) }
    }
    impl Sub<&Big> for Big {
        type Output = Big;
        fn sub(self, rhs: &Big) -> Big { Big(self.0 - rhs.0) }
    }
    impl Mul<Big> for Big {
        type Output = Big;
        fn mul(self, rhs: Big) -> Big { Big(self.0 * rhs.0) }
    }
    impl Mul<&Big> for &Big {
        type Output = Big;
        fn mul(self, rhs: &Big) -> Big { Big(self.0 * rhs.0) }
    }
    impl Mul<i32> for Big {
        type Output = Big;
        fn mul(self, rhs: i32) -> Big { Big(self.0 * rhs as u64) }
    }
    impl Mul<u32> for Big {
        type Output = Big;
        fn mul(self, rhs: u32) -> Big { Big(self.0 * rhs as u64) }
    }
    impl Div<Big> for &Big {
        type Output = Big;
        fn div(self, rhs: Big) -> Big { Big(self.0 / rhs.0) }
    }
    impl Div<u32> for Big {
        type Output = Big;
        fn div(self, rhs: u32) -> Big { Big(self.0 / rhs as u64) }
    }
    fn fixpoint<F: Fn(&Big) -> Big>(g: Big, f: F) -> Big {
        f(&g)
    }
    pub fn cbrt_step(this: &Big, guess: Big) -> Big {
        fixpoint(guess, move |s| {
            let q = this / (s * s);
            let t = (s << 1) + q;
            t / 3u32
        })
    }
    pub fn toom3_step(p2: Big, x2: Big, x0: Big, q2: Big, y2: Big, y0: Big, r1: Big) -> Big {
        let r3 = ((p2 + x2) * 2 - x0) * ((q2 + y2) * 2 - y0);
        let comp3: Big = (r3 - &r1) / 3u32;
        comp3
    }
}
"#;
    let out = std::process::Command::new("rustc").args(["--print", "sysroot"]).output().expect("rustc");
    let sysroot = String::from_utf8(out.stdout).unwrap().trim().to_string();
    let library = std::path::PathBuf::from(format!("{sysroot}/lib/rustlib/src/rust/library"));
    let path = std::env::temp_dir().join(format!("concorde_w122_chk_{}.rs", std::process::id()));
    std::fs::write(&path, src).expect("write temp crate");
    let mut opts = concorde_front::Options::new(library);
    opts.lazy = true;
    opts.bodies = true;
    opts.lazy_std_bodies = true;
    opts.user = Some(concorde_load::UserCrate {
        name: "w122_chk".into(),
        root: path.clone(),
        edition: 2021,
        debug: true,
        features: vec![],
        cfgs: vec![],
    });
    let mut world = concorde_front::run(&opts, std::time::Instant::now())
        .expect("front")
        .into_world()
        .expect("world");
    let want: Vec<String> = [
        "w122_chk::askama_add_assign",
        "w122_chk::tokio_util_pin_from",
        "w122_chk::m_nom7::{impl#0}::split_at_position",
        "w122_chk::m_nom8::{impl#0}::process",
        "w122_chk::percent_encoding_set",
        "w122_chk::num_bigint_chained",
        "w122_chk::ordered_float_eq",
        "w122_chk::tinyvec_empty_slice_cast",
        "w122_chk::sha2_cast_slice",
        "w122_chk::pin_project_cast_reborrow",
        "w122_chk::dwarf_map_item_distinct",
        "w122_chk::itertools_peek_nth_dedup",
        "w122_chk::twin_run_concrete_env_no_hijack",
        "w122_chk::tokio_pin_mut_unsize",
        "w122_chk::annotate_snippets_cow",
        "w122_chk::crossbeam_golang_index_clone",
        "w122_chk::ahash_nested_box_unsize",
        "core::iter::adapters::flatten::{impl#11}::next",
        "core::iter::adapters::flatten::{impl#11}::fold",
        "w122_chk::serde_json_from_iter",
        "w122_chk::clap_required_if_eq_any",
        "w122_chk::m_itertools::{impl#0}::fold",
        "w122_chk::bitvec_try_into_rigid_err",
        "w122_chk::bevy_ecs_query_many_unique",
        "w122_chk::ring_array_split_map_be_bytes",
        "w122_chk::crypto_bigint_u256_bytes",
        "w122_chk::bitstream_io_checked_signed",
        "w122_chk::either_deref_iter_count",
        "w122_chk::m_ring_aes::encrypt_block",
        "w122_chk::m_bitvec_macro::bitvec_ty_macro_const",
        "w122_chk::m_heapless::unsize_queue",
        "w122_chk::m_cbi::concat_u128_u64",
        "w122_chk::m_nom7_call::nom7_length_data_call",
        "w122_chk::m_nom7_call::nom7_length_data_let_annotated",
        "w122_chk::m_ioverlay::slice_vec_point",
        "w122_chk::m_matchit::remove_test",
        "w122_chk::m_cbi_default_self::check_default_self_bound",
        "w122_chk::m_bitvec_block_type::static_data_block_type",
        "w122_chk::m_zerocopy_const_proj::zerocopy_tuple_and_union_proj",
        "w122_chk::m_wesl_try_fold::resolve_pkg_and_mod",
        "w122_chk::m_wesl_try_fold::test_wesl_exact",
        "w122_chk::m_zerocopy_macro_const_arg::check_tuple2_is_safe",
        "w122_chk::m_unsynn_enum_defaults::unsynn_either_into2",
        "w122_chk::m_referencing_lazy_array::referencing_lazy_meta",
        "w122_chk::m_n0_error_spez::spez_to_any_string",
        "w122_chk::m_n0_error_spez::n0_error_spez_dispatch",
        "w122_chk::m_iroh_unit_self_pat::{impl#0}::fmt_message",
        "w122_chk::m_iroh_unit_self_pat::{impl#0}::match_self",
        "w122_chk::m_futures_buffered_raw_slice_cast::{impl#0}::take_vec",
        "w122_chk::m_rav1e_ilog::lrf_unit_log2",
        "w122_chk::m_num_bigint::cbrt_step",
        "w122_chk::m_num_bigint::toom3_step",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    let prep = crate::prep::prepare(&mut world, &[], &[], &want).expect("prepare");
    let _ = std::fs::remove_file(&path);

    let lang = Lang::new(&prep.facts);
    let body_refs: Vec<&Body> = prep.bodies.iter().collect();
    let user_paths: Vec<&str> = prep.body_paths.iter().map(String::as_str).collect();
    let mut chk = Chk::new(&prep.facts, &prep.sworld, Solver::new(&prep.sworld, prep.tcx), &lang, body_refs);
    chk.run();
    let (typed, verdicts) = chk.typed_with_verdicts(false);
    assert_eq!(verdicts.len(), want.len(), "paths={user_paths:?}");
    for (p, v) in user_paths.iter().zip(&verdicts) {
        assert_eq!(v, &Verdict::Clean, "body {p} failed: {v:?}");
    }

    // Verify `m_rav1e_ilog::lrf_unit_log2`: `y_unit_size.ilog()` must pick trait `ILog::ilog`, not `usize::ilog`.
    let bi_rav = user_paths.iter().position(|p| p.ends_with("::m_rav1e_ilog::lrf_unit_log2")).unwrap();
    let ilog_callee_paths: Vec<&str> = typed[bi_rav]
        .callee
        .values()
        .filter_map(|c| prep.facts.paths.get(c.0 as usize).map(String::as_str))
        .collect();
    assert!(
        ilog_callee_paths.iter().any(|p| p.ends_with("::m_rav1e_ilog::ILog::ilog")),
        "expected trait ILog::ilog, got callees={ilog_callee_paths:?}"
    );
    assert!(
        !ilog_callee_paths.iter().any(|p| p.contains("core::num::") && p.ends_with("::ilog")),
        "must not pick 2-arg inherent core::num::usize::ilog: callees={ilog_callee_paths:?}"
    );

    // Verify `askama_add_assign`: literal `1` must infer `usize` (ty::UINT0 + 5), NOT `i32`!
    let bi_ask = user_paths.iter().position(|p| p.ends_with("::askama_add_assign")).unwrap();
    let lit_idx = prep.bodies[bi_ask].kind.iter().position(|&kd| kd == k::E_LIT).expect("literal 1");
    assert_eq!(
        typed[bi_ask].ty[lit_idx],
        ty::UINT0 + 5,
        "`*h += 1` must resolve literal `1` to `usize`, not `i32`"
    );

    // Verify `pin_project_cast_reborrow`: closure must NOT capture `x` by value (move).
    let bi_pin = user_paths.iter().position(|p| p.ends_with("::pin_project_cast_reborrow")).unwrap();
    assert!(!typed[bi_pin].closures.is_empty());
    for cl in &typed[bi_pin].closures {
        for cap in &cl.caps {
            assert_ne!(
                cap.kind,
                crate::capture_place::VALUE,
                "`self as *mut Self` inside closure must capture by reborrow, not move"
            );
        }
    }

    // Verify `ring_array_split_map_be_bytes` & `bitstream_io_checked_signed`: zero `{const-error}` / `HAS_ERROR`
    // types in either body (const generics `ON = 2` and `MAX = 8` must bind to concrete `ck::VALUE`).
    for suffix in [
        "::ring_array_split_map_be_bytes",
        "::bitstream_io_checked_signed",
        "::m_ring_aes::encrypt_block",
        "::m_bitvec_macro::bitvec_ty_macro_const",
        "::m_cbi::concat_u128_u64",
        "::m_zerocopy_const_proj::zerocopy_tuple_and_union_proj",
        "::m_zerocopy_macro_const_arg::check_tuple2_is_safe",
    ] {
        let bi = user_paths.iter().position(|p| p.ends_with(suffix)).unwrap();
        for (ni, &t) in typed[bi].ty.iter().enumerate() {
            if t != 0 && t != crate::ast::NONE {
                assert_eq!(
                    chk.s.tcx.arg_flags(t) & concorde_ty::consts::tf::HAS_ERROR,
                    0,
                    "{suffix} node {ni} retained error/const-error type {t}"
                );
            }
        }
        for (ci, c) in typed[bi].callee.values().enumerate() {
            for &a in &c.1 {
                if a != 0 && a != crate::ast::NONE {
                    assert_eq!(
                        chk.s.tcx.arg_flags(a) & concorde_ty::consts::tf::HAS_ERROR,
                        0,
                        "{suffix} callee {ci} arg {a} retained error/const-error"
                    );
                }
            }
        }
    }

    // Verify `m_bitvec_block_type::static_data_block_type::DATA` `ARRAY_LEN` (`elts::<Celled>(20)`) resolves
    // block-local `type Celled` through `QUERY_GENERIC_ARG` and type-checks `Verdict::Clean`.
    let dump = crate::prep::dump_with_items(&world.corpus, &world.resolved, &world.lowered, &[]);
    let mut bsrc = crate::prep::BodySrc::new(&world).expect("BodySrc::new");
    let refs = crate::prep::WorldRefs {
        corpus: &world.corpus,
        resolved: &world.resolved,
        ctx: &world.ctx,
        bodies: world.bodies.as_ref(),
        merged_old: &world.merged_old,
    };
    let sig_bodies =
        crate::prep::prepare_sig_consts(&mut world.ex, &refs, &dump, &mut bsrc, &prep.facts, &prep.sworld, &|_| false)
            .expect("prepare_sig_consts");
    assert!(!sig_bodies.is_empty(), "expected sig_consts for m_bitvec_block_type::DATA");
    let sig_refs: Vec<&crate::ast::Body> = sig_bodies.iter().collect();
    let mut schk = Chk::new(&prep.facts, &prep.sworld, Solver::new(&prep.sworld, chk.s.tcx), &lang, sig_refs);
    schk.run();
    let (_, sig_verdicts) = schk.typed_with_verdicts(true);
    for (sb, sv) in sig_bodies.iter().zip(&sig_verdicts) {
        assert_eq!(sv, &Verdict::Clean, "sig_const def={} sig_len={} failed: {sv:?}", sb.def, sb.sig_len);
    }
}

/// Regression for `stringdex-0.0.6` (`let mut v = vec![&b""[..]]; v.push(b"\0");`):
/// a later coercion targeting `?T` must wait while an earlier coercion (such as `vec!`'s
/// `Box<[?E; 1]> -> Box<[?T]>` and element `&b""[..] -> ?E`) still decides `?T`, so `&[u8; 1]`
/// unsizes cleanly to `&[u8]` without weakening mismatch detection on array/wrong-type pushes.
#[test]
fn vec_slice_elem_push_bytestr_unsize_and_soundness() {
    let out = std::process::Command::new("rustc").args(["--print", "sysroot"]).output().expect("rustc");
    let sysroot = String::from_utf8(out.stdout).unwrap().trim().to_string();
    let library = std::path::PathBuf::from(format!("{sysroot}/lib/rustlib/src/rust/library"));
    let path = std::env::temp_dir().join(format!("concorde_stringdex_unsize_{}.rs", std::process::id()));
    let src = r#"
fn check_slices(_: &[&[u8]]) {}

pub fn ok_push_bytestr() {
    let mut v = vec![&b""[..]];
    v.push(b"\0");
}

pub fn ok_loop_and_check() {
    let mut strings_to_insert = vec![&b""[..]];
    for _ in 0..2 {
        strings_to_insert.push(b"\0");
    }
    strings_to_insert.push(b"");
    check_slices(&strings_to_insert);
}

pub fn ok_deref_string() {
    let mut v = vec![&""[..]];
    let s = String::new();
    v.push(&s);
}

pub fn ok_empty_vec_first_push_decides() {
    let mut v = Vec::new();
    v.push("a");
    let s = String::new();
    v.push(&s);
}

pub fn bad_array_len_mismatch() {
    let mut v = vec![b"a"];
    v.push(b"bb");
}

pub fn bad_elem_ty_mismatch() {
    let mut v = vec![&b""[..]];
    v.push(&123u32);
}

pub fn bad_slice_to_array_narrow() {
    let mut v = vec![&b""[..]];
    let _: &[u8; 1] = v[0];
}
"#;
    std::fs::write(&path, src).expect("write temp crate");
    let mut opts = concorde_front::Options::new(library);
    opts.lazy = true;
    opts.bodies = true;
    opts.lazy_std_bodies = true;
    opts.user = Some(concorde_load::UserCrate {
        name: "stringdex_unsize".into(),
        root: path.clone(),
        edition: 2021,
        debug: true,
        features: vec![],
        cfgs: vec![],
    });
    let mut world = concorde_front::run(&opts, std::time::Instant::now())
        .expect("front")
        .into_world()
        .expect("world");
    let want: Vec<String> = [
        "ok_push_bytestr",
        "ok_loop_and_check",
        "ok_deref_string",
        "ok_empty_vec_first_push_decides",
        "bad_array_len_mismatch",
        "bad_elem_ty_mismatch",
        "bad_slice_to_array_narrow",
    ]
    .into_iter()
    .map(|f| format!("stringdex_unsize::{f}"))
    .collect();
    let prep = crate::prep::prepare(&mut world, &[], &[], &want).expect("prepare");
    let _ = std::fs::remove_file(&path);

    let lang = Lang::new(&prep.facts);
    let body_refs: Vec<&Body> = prep.bodies.iter().collect();
    let mut chk = Chk::new(&prep.facts, &prep.sworld, Solver::new(&prep.sworld, prep.tcx), &lang, body_refs);
    chk.run();
    let (_, verdicts) = chk.typed_with_verdicts(false);
    assert_eq!(verdicts.len(), want.len());
    for (p, v) in prep.body_paths.iter().zip(&verdicts) {
        if p.contains("::ok_") {
            assert_eq!(v, &Verdict::Clean, "{p} must type-check clean: {v:?}");
        } else {
            assert!(matches!(v, Verdict::TypeError(_)), "{p} must be rejected with a type error: {v:?}");
        }
    }
}
