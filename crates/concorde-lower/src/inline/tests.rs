use super::closure::{closure_param_pat_ok, closure_subtree_inlineable};
use super::poly::is_safe_poly_ptr_builtin;
use super::*;
use concorde_check::ast::Body;

#[derive(Default)]
struct BB(Body);
impl BB {
    fn node<R>(&mut self, kd: u16, fl: u32, p: u32, f: impl FnOnce(&mut Self, u32) -> R) -> (u32, R) {
        let n = self.0.push(kd, fl, 0, p, [0, 0]);
        let r = f(self, n);
        self.0.size[n as usize] = self.0.len() as u32 - n;
        (n, r)
    }
    fn leaf(&mut self, kd: u16, fl: u32, p: u32) -> u32 { self.0.push(kd, fl, 0, p, [0, 0]) }
    fn lref(&mut self, p: u32, b: u32) -> u32 {
        let n = self.leaf(k::E_PATH, 0, p);
        self.0.res[n as usize] = res::make(res::LOCAL, b);
        n
    }
    fn fn1<R>(self_param: bool, f: impl FnOnce(&mut Self, u32, u32) -> R) -> (TypedBody, u32, u32, R) {
        let mut bb = Self::default();
        let (_, (blk, px, r)) = bb.node(k::FN, 0, u32::MAX, |b, root| {
            let (_, px) = b.node(k::PARAMS, 0, root, |b, ps| {
                if self_param { b.leaf(k::SELF_PARAM, 0, ps) } else { b.node(k::PARAM, 0, ps, |b, p0| b.leaf(k::PAT_IDENT, 0, p0)).1 }
            });
            let (blk, r) = b.node(k::E_BLOCK, 0, root, |b, blk| f(b, blk, px));
            (blk, px, r)
        });
        let n = bb.0.len();
        (TypedBody { body: bb.0, ty: vec![0; n], pexp: vec![0; n], bm: vec![0; n], ..Default::default() }, blk, px, r)
    }
}

fn build_early_return_body(extra_stmt: Option<u16>) -> (TypedBody, u32, u32) {
    let (tb, blk, px, _) = BB::fn1(false, |b, blk, px| {
        let (_, pa) = b.node(k::STMT_LET, k::F_LET_INIT, blk, |b, s| { let pa = b.leaf(k::PAT_IDENT, 0, s); b.lref(s, px); pa });
        b.node(k::STMT_EXPR, 0, blk, |b, s| {
            b.node(k::E_IF, 0, s, |b, eif| {
                b.lref(eif, pa);
                b.node(k::E_BLOCK, 0, eif, |b, tb| {
                    b.node(k::STMT_SEMI, 0, tb, |b, sr| { b.node(k::E_RETURN, k::F_HAS_VALUE, sr, |b, er| { b.lref(er, px); }); });
                });
            });
        });
        if let Some(kd) = extra_stmt { b.node(k::STMT_SEMI, 0, blk, |b, s| { b.leaf(kd, 0, s); }); }
        b.node(k::STMT_EXPR, 0, blk, |b, s| { b.lref(s, pa); });
    });
    (tb, blk, px)
}

#[test]
fn pm_host_inline_accepts_early_return_try_for_while_and_let_else() {
    let (ok_tb, blk, pat_x) = build_early_return_body(None);
    assert_eq!(classify_body(&ok_tb), 1, "small early return + let + if must classify as tier 1");
    assert!(!param_slot_addressed(&ok_tb, blk, pat_x), "`return x` does not take `x`'s stack address");

    for allowed in [k::E_TRY, k::E_FOR, k::E_WHILE, k::E_LOOP, k::E_BREAK, k::E_CONTINUE] {
        assert!(classify_body(&build_early_return_body(Some(allowed)).0) > 0, "kind {allowed} must be accepted for inlining");
    }
    let (le_tb, ..) = BB::fn1(false, |b, blk, px| {
        let (_, pv) = b.node(k::STMT_LET, k::F_LET_INIT | k::F_LET_ELSE, blk, |b, s| {
            let pv = b.leaf(k::PAT_IDENT, 0, s);
            b.lref(s, px);
            b.node(k::E_BLOCK, 0, s, |b, eb| {
                b.node(k::STMT_SEMI, 0, eb, |b, sr| { b.node(k::E_RETURN, k::F_HAS_VALUE, sr, |b, er| { b.lref(er, px); }); });
            });
            pv
        });
        b.node(k::STMT_EXPR, 0, blk, |b, s| { b.lref(s, pv); });
    });
    assert_eq!(classify_body(&le_tb), 1, "`let .. else` with early return must classify as tier 1");
    for disallowed in [k::E_LET, k::E_CLOSURE, k::E_AWAIT] {
        assert_eq!(classify_body(&build_early_return_body(Some(disallowed)).0), 0, "kind {disallowed} must be rejected");
    }
}

#[test]
fn classify_body_tiers_scale_deterministically_by_node_count() {
    let make_chain = |n_adds: usize| -> TypedBody {
        BB::fn1(false, |b, blk, px| {
            b.node(k::STMT_EXPR, 0, blk, |b, s| {
                let mut open = Vec::with_capacity(n_adds);
                let mut p = s;
                for _ in 0..n_adds {
                    let bin = b.leaf(k::E_BINARY, 0, p);
                    b.lref(bin, px);
                    open.push(bin);
                    p = bin;
                }
                b.lref(p, px);
                for bin in open.into_iter().rev() {
                    b.0.size[bin as usize] = b.0.len() as u32 - bin;
                }
            });
        }).0
    };
    assert_eq!(classify_body_info(&make_chain(5)), (1, true, false, true));
    assert_eq!(classify_body_info(&make_chain(8)), (1, false, false, true));
    assert_eq!(classify_body_info(&make_chain(30)), (2, false, false, true));
    assert_eq!(classify_body_info(&make_chain(32)), (3, false, false, false));
    assert_eq!(classify_body(&make_chain(40)), 3);
    assert_eq!(classify_body(&make_chain(60)), 3);
    assert_eq!(classify_body(&make_chain(80)), 4);
    assert_eq!(classify_body(&make_chain(115)), 0);

    let (mut ctb, _, _, ccblk) = BB::fn1(true, |b, blk, cs| {
        let (_, ccblk) = b.node(k::STMT_SEMI, 0, blk, |b, s| b.node(k::E_BLOCK, k::F_CONST, s, |b, cb| { b.leaf(k::E_PATH, 0, cb); }).0);
        b.node(k::STMT_EXPR, 0, blk, |b, s| { b.lref(s, cs); });
        ccblk
    });
    ctb.ty[ccblk as usize] = concorde_ty::consts::ty::UNIT;
    assert_eq!(classify_body_info(&ctb), (1, false, false, true));

    let (mut gtb, _, _, gpath) = BB::fn1(true, |b, blk, gs| {
        b.node(k::STMT_EXPR, 0, blk, |b, s| b.node(k::E_REF, 0, s, |b, r| b.node(k::E_FIELD, 0, r, |b, f| b.lref(f, gs)).1).1).1
    });
    assert_eq!(classify_body_info(&gtb), (1, true, true, true));
    gtb.adj.insert(gpath, vec![Adj::Deref { overloaded: true }]);
    assert_eq!(classify_body_info(&gtb), (1, true, false, true));
}

#[test]
fn free_fat_lto_panic_path_filter_protects_backtraces() {
    for p in [
        "core::panicking::panic_fmt",
        "std::rt::begin_panic",
        "std::sys::backtrace::__rust_begin_short_backtrace",
        "core::option::unwrap_failed",
        "core::result::expect_failed",
    ] {
        assert!(is_panic_or_backtrace_path(p));
    }
    assert!(!is_panic_or_backtrace_path("alloc::collections::btree::search::search_linear"));
    assert!(!is_panic_or_backtrace_path("core::fmt::Formatter::pad_integral"));
}

#[test]
fn nested_inline_early_return_preserves_outer_control_flow() {
    let mut frames = [InlineFrame::EMPTY; PM_MAX_DEPTH];
    let mut depth = 0u8;
    let mk = |def, ret_ty, fr, blk, sd, marks| InlineFrame {
        def, ret_ty, ret_dst: Some(Pl { b: Base::Fr(fr), off: 0, meta: None }), exit_blk: Block(blk), scope_depth: sd, marks,
    };
    assert!(active_inline_frame(&frames, depth).is_none());
    assert!(!inline_stack_has_def(&frames, 0, 10));
    frames[0] = mk(10, 1, 64, 100, 1, (2, 1));
    depth = 1;
    assert!(inline_stack_has_def(&frames, depth as usize, 10));
    assert!(!inline_stack_has_def(&frames, depth as usize, 20));
    frames[1] = mk(20, 2, 80, 200, 2, (4, 1));
    depth = 2;
    assert!(inline_stack_has_def(&frames, depth as usize, 10) && inline_stack_has_def(&frames, depth as usize, 20));

    let inner = active_inline_frame(&frames, depth).expect("inner frame");
    assert_eq!((inner.def, inner.exit_blk, inner.scope_depth, inner.marks, inner.ret_dst.unwrap().b), (20, Block(200), 2, (4, 1), Base::Fr(80)));
    depth -= 1;
    assert!(!inline_stack_has_def(&frames, depth as usize, 20));
    let outer = active_inline_frame(&frames, depth).expect("outer frame");
    assert_eq!((outer.def, outer.exit_blk, outer.scope_depth, outer.marks, outer.ret_dst.unwrap().b), (10, Block(100), 1, (2, 1), Base::Fr(64)));
    depth -= 1;
    assert!(active_inline_frame(&frames, depth).is_none());
}

#[test]
fn poly_ptr_builtin_whitelist_allows_layout_only_helpers_and_rejects_reflection() {
    for ok in [
        "core::ptr::non_null::{impl#2}::as_ptr", "core::ptr::non_null::{impl#2}::new_unchecked",
        "core::ptr::non_null::{impl#2}::cast", "core::ptr::non_null::{impl#2}::byte_add",
        "core::ptr::unique::{impl#0}::as_ptr", "core::pin::{impl#0}::get_ref",
        "core::ptr::const_ptr::{impl#0}::add", "core::ptr::const_ptr::{impl#0}::cast_mut",
        "core::ptr::from_ref", "core::slice::{impl#0}::len", "core::slice::from_raw_parts",
        "core::slice::{impl#0}::get_unchecked", "alloc::vec::{impl#0}::len", "alloc::vec::{impl#0}::as_slice",
        "alloc::raw_vec::{impl#0}::ptr", "alloc::boxed::{impl#0}::as_ptr",
        "core::result::{impl#0}::is_ok", "core::hint::likely", "core::mem::size_of",
        "core::mem::align_of", "core::mem::needs_drop",
    ] {
        assert!(is_safe_poly_ptr_builtin(ok));
    }
    for bad in [
        "core::any::type_name", "core::any::TypeId::of", "core::ptr::drop_in_place",
        "core::mem::maybe_uninit::assume_init_drop", "core::panicking::panic",
    ] {
        assert!(!is_safe_poly_ptr_builtin(bad));
    }
}

#[test]
fn closure_inline_classifier_accepts_tiny_arith_and_ref_pats_and_rejects_loops_returns_and_nested() {
    let mut bb = BB::default();
    let (_, (pat0, pat1_ref, bin)) = bb.node(k::E_CLOSURE, 0, u32::MAX, |b, root| {
        let pat0 = b.node(k::PARAM, 0, root, |b, p| b.leaf(k::PAT_IDENT, 0, p)).1;
        let (pat1_ref, pat1) = b.node(k::PARAM, 0, root, |b, p| b.node(k::PAT_REF, 0, p, |b, r| b.leaf(k::PAT_IDENT, 0, r))).1;
        let (bin, _) = b.node(k::E_BINARY, k::B_ADD, root, |b, bin| {
            b.lref(bin, pat0);
            b.node(k::E_UNARY, k::U_DEREF, bin, |b, d| { b.lref(d, pat1); });
        });
        (pat0, pat1_ref, bin)
    });
    assert!(closure_param_pat_ok(&bb.0, pat0));
    assert!(closure_param_pat_ok(&bb.0, pat1_ref));
    assert!(closure_subtree_inlineable(&bb.0, bin));

    for bad_kind in [k::E_RETURN, k::E_LOOP, k::E_WHILE, k::E_FOR, k::E_CLOSURE] {
        let mut b2 = BB::default();
        let (blk, _) = b2.node(k::E_BLOCK, 0, u32::MAX, |b, blk| { b.node(k::STMT_EXPR, 0, blk, |b, st| { b.leaf(bad_kind, 0, st); }); });
        assert!(!closure_subtree_inlineable(&b2.0, blk), "kind {bad_kind} must be rejected");
    }
}

#[test]
fn classify_body_accepts_dead_debug_assert_e_range_and_tuple_let() {
    let (tb, _, _, e_if) = BB::fn1(false, |b, blk, px| {
        let (_, e_if) = b.node(k::STMT_SEMI, 0, blk, |b, s| {
            b.node(k::E_IF, 0, s, |b, eif| {
                let c = b.leaf(k::E_LIT, 0, eif);
                b.0.lit[c as usize] = concorde_check::ast::lit::BOOL;
                b.0.litval[c as usize] = 0;
                b.node(k::E_BLOCK, 0, eif, |b, db| { b.node(k::STMT_SEMI, 0, db, |b, ds| { b.leaf(k::E_LOOP, 0, ds); }); });
            }).0
        });
        let (_, pa) = b.node(k::STMT_LET, k::F_LET_INIT, blk, |b, s| {
            let pa = b.node(k::PAT_TUPLE, 0, s, |b, t| { let pa = b.leaf(k::PAT_IDENT, 0, t); b.leaf(k::PAT_WILD, 0, t); pa }).1;
            b.lref(s, px);
            pa
        });
        b.node(k::STMT_EXPR, 0, blk, |b, s| { b.node(k::E_RANGE, 0, s, |b, r| { b.lref(r, pa); }); });
        e_if
    });
    assert!(is_const_false_if(&tb.body, e_if));
    assert_eq!(classify_body_info(&tb), (1, false, false, true));
}

#[test]
fn wave61_inline_ladder_accepts_while_let_and_gates_loop_and_auto_tiers() {
    // 1. `while let Some(x) = ...` (`k::E_WHILE` with `k::E_LET` condition) is classified with `has_loop = true`.
    let (wl_tb, _, _, _) = BB::fn1(true, |b, blk, s| {
        b.node(k::STMT_EXPR, 0, blk, |b, st| {
            b.node(k::E_WHILE, 0, st, |b, wh| {
                b.node(k::E_LET, 0, wh, |b, el| {
                    b.leaf(k::PAT_IDENT, 0, el);
                    b.lref(el, s);
                });
                b.node(k::E_BLOCK, 0, wh, |b, body| {
                    b.node(k::STMT_SEMI, 0, body, |b, sm| {
                        b.lref(sm, s);
                    });
                });
            });
        });
    });
    let (tier, nodes, has_loop, tiny, pure, comb) = classify_body_full(&wl_tb);
    assert_eq!((tier, has_loop, tiny, pure, comb), (1, true, false, false, false));
    assert!(nodes > 0 && nodes <= 16);

    // 2. Verify `BodyInfo::eligible` across O1 / O2 / O3 tiers for loop-free, loop-containing, and auto-inlined bodies.
    let mk_info = |nodes: u16, has_loop: bool, has_panic: bool| BodyInfo {
        nodes,
        tier: tier_of_nodes(nodes as usize),
        has_loop,
        has_panic,
        tiny_tail: !has_loop && nodes <= 16,
        pure_getter: !has_loop && nodes <= 10,
        combinator: !has_loop && nodes <= 64,
        poly_ptr_leaf: false,
    };
    // Loop-containing `#[inline]` (70 nodes): rejected at O1 (0), rejected at O2 (always-only), accepted at O3 (<=120)!
    let loop_70 = mk_info(70, true, false);
    assert!(!loop_70.eligible(2, false, false, false, 1, false, true, false, 0, true));
    assert!(!loop_70.eligible(3, false, false, false, 2, false, true, false, 80, true));
    assert!(loop_70.eligible(3, false, false, false, 2, false, true, true, 80, true), "O2 allows #[inline(always)] loop <= 80");
    assert!(loop_70.eligible(4, false, false, false, 3, false, true, false, 120, false), "O3 allows #[inline] loop <= 120");
    // Loop-containing 100 nodes: rejected at O2 (even always), accepted at O3 (`<= 120`)!
    let loop_100 = mk_info(100, true, false);
    assert!(!loop_100.eligible(3, false, false, false, 2, false, true, true, 80, true));
    assert!(loop_100.eligible(4, false, false, false, 3, false, true, false, 120, false));
    // Non-`#[inline]` auto-inlining: 30 nodes allowed at O2 (`<=32`) & O3 (`<=56`), rejected at O1 (`pure_getter <= 10`).
    let auto_30 = mk_info(30, false, false);
    assert!(!auto_30.eligible(2, false, false, false, 1, false, false, false, 0, true));
    assert!(auto_30.eligible(3, false, false, false, 2, false, false, false, 80, true));
    assert!(auto_30.eligible(4, false, false, false, 3, false, false, false, 120, false));
    // Non-`#[inline]` 50 nodes: rejected at O2 (`>32`), accepted at O3 (`<=56`), rejected if `has_panic`.
    let auto_50 = mk_info(50, false, false);
    let auto_50_panic = mk_info(50, false, true);
    assert!(!auto_50.eligible(3, false, false, false, 2, false, false, false, 80, true));
    assert!(auto_50.eligible(4, false, false, false, 3, false, false, false, 120, false));
    assert!(!auto_50_panic.eligible(4, false, false, false, 3, false, false, false, 120, false));
    // Tier-4 `#[inline]` (180 nodes, loop-free): rejected at O2 (tier 3 <= 128), accepted at O3 (tier 4 <= 224)!
    let inline_180 = mk_info(180, false, false);
    assert_eq!(inline_180.tier, 4);
    assert!(!inline_180.eligible(3, false, false, false, 2, false, true, false, 80, true));
    assert!(inline_180.eligible(4, false, false, false, 3, false, true, false, 120, false));
}
