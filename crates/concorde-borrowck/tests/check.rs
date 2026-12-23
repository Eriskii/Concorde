//! The checks on hand-made points (`ir.rs`): conflicts by kind and place, loans leaving scope at their carriers' last
//! use, two-phase borrows, moves and reinitialization, storage ends, the return place, rustc's grouping of errors.

use concorde_borrowck::ir::*;
use concorde_borrowck::{Stats, check, flow};

/// A body under construction: one block, locals with values.
struct T {
    ir: Ir,
}

impl T {
    fn new(n_locals: u32) -> T {
        let mut ir = Ir::default();
        ir.blocks.push(vec![]);
        ir.succ.push(vec![]);
        ir.ret_val = NONE;
        for l in 0..n_locals {
            ir.paths.push(Place::local(l));
            ir.locals.push(Local {
                node: 100 + l,
                mutable: true,
                val: l,
                path: l,
                ty: 0,
                param: false,
                moved: false,
                temp: TempKind::None,
            });
        }
        ir.n_vals = n_locals;
        T { ir }
    }
    fn pt(&mut self, op: u8, a: u32, b: u32, node: u32) {
        match op {
            op::MOVE | op::DECL => self.ir.n_moves += 1,
            op::ASSIGN => self.ir.n_assigns += 1,
            _ => {}
        }
        self.ir.blocks[0].push(Pt { op, a, b, node });
    }
    fn place(&mut self, p: Place) -> u32 {
        self.ir.places.push(p);
        (self.ir.places.len() - 1) as u32
    }
    /// `val = &[mut] place` at `node`: the loan's carrier is `val` (its TOP slot).
    fn borrow(&mut self, place: Place, mutable: bool, two_phase: bool, val: u32, node: u32) -> u32 {
        let p = self.place(place);
        self.pt(op::DEF, val, 0, node);
        let kind = if two_phase {
            acc::RESERVE
        } else if mutable {
            acc::BORROW_MUT
        } else {
            acc::BORROW
        };
        self.pt(op::ACCESS, p, kind, node);
        let l = self.ir.loans.len() as u32;
        self.ir.loans.push(Loan { place: p, mutable, two_phase, closure_cap: false, node, slot: Ir::slot(val, 0) });
        self.pt(op::LOAN, l, 0, node);
        l
    }
    fn access(&mut self, place: Place, kind: u32, node: u32) {
        let p = self.place(place);
        self.pt(op::ACCESS, p, kind, node);
    }
    fn codes(mut self) -> Vec<(u16, u32)> {
        let mut fs = flow::Scratch::default();
        let mut st = Stats::default();
        let mut e = check::run(&self.ir, &mut fs, &mut st, false);
        concorde_borrowck::group(&mut e);
        self.ir.blocks.clear();
        e.iter().map(|e| (e.code, e.node)).collect()
    }
    fn dead_local_borrow(temp: TempKind, ret_val: u32) -> Vec<(u16, u32)> {
        let mut t = T::new(3);
        t.ir.locals[0].temp = temp;
        t.ir.ret_val = ret_val;
        t.borrow(Place::local(0), false, false, 2, 10);
        t.pt(op::DEF, 1, 0, 11);
        t.pt(op::USE, 2, 0, 11);
        t.ir.edges.push((Ir::slot(2, 0), Ir::slot(1, 0)));
        t.pt(op::DEAD, 0, 0, 12);
        t.pt(op::USE, 1, 0, 13);
        t.codes()
    }
}

#[test]
fn two_mutable_borrows() {
    // let a = &mut x; let b = &mut x; use(a)
    let mut t = T::new(3);
    t.borrow(Place::local(0), true, false, 1, 10);
    t.borrow(Place::local(0), true, false, 2, 11);
    t.pt(op::USE, 1, 0, 12);
    assert_eq!(t.codes(), vec![(499, 11)]);
}

#[test]
fn dead_loan_no_error() {
    // let a = &mut x; let b = &mut x; (a never used again)
    let mut t = T::new(3);
    t.borrow(Place::local(0), true, false, 1, 10);
    t.borrow(Place::local(0), true, false, 2, 11);
    t.pt(op::USE, 2, 0, 12);
    assert_eq!(t.codes(), vec![]);
}

#[test]
fn write_while_borrowed_and_disjoint_fields() {
    let mut t = T::new(3);
    t.borrow(Place::local(0).with(Proj::Field(0)), false, false, 1, 10);
    t.access(Place::local(0).with(Proj::Field(1)), acc::WRITE, 11);
    t.access(Place::local(0).with(Proj::Field(0)), acc::WRITE, 12);
    t.pt(op::USE, 1, 0, 13);
    assert_eq!(t.codes(), vec![(506, 12)]);
}

#[test]
fn two_phase_borrow() {
    // v.push(v.len()): reserve, shared read, activate: fine.
    let mut t = T::new(3);
    let l = t.borrow(Place::local(0), true, true, 1, 10);
    t.borrow(Place::local(0), false, false, 2, 11);
    t.pt(op::USE, 2, 0, 11);
    t.pt(op::ACTIVATE, l, 0, 12);
    t.pt(op::USE, 1, 0, 12);
    assert_eq!(t.codes(), vec![]);
    // let r = &v; v.push(1); use(r): the activation conflicts.
    let mut t = T::new(3);
    t.borrow(Place::local(0), false, false, 2, 9);
    let l = t.borrow(Place::local(0), true, true, 1, 10);
    t.pt(op::ACTIVATE, l, 0, 12);
    t.pt(op::USE, 1, 0, 12);
    t.pt(op::USE, 2, 0, 13);
    assert_eq!(t.codes(), vec![(502, 12)]);
}

#[test]
fn moves() {
    // let y = x; use(x) -> E0382; x = ..; use(x) fine.
    let mut t = T::new(2);
    t.access(Place::local(0), acc::MOVE, 10);
    t.pt(op::MOVE, 0, 0, 10);
    t.access(Place::local(0), acc::READ, 11);
    t.access(Place::local(0), acc::READ, 12);
    t.access(Place::local(0), acc::WRITE, 13);
    t.pt(op::INIT, 0, 0, 13);
    t.access(Place::local(0), acc::READ, 14);
    // One use of a moved local is reported (rustc's grouping).
    assert_eq!(t.codes(), vec![(382, 11)]);
}

#[test]
fn dead_while_borrowed() {
    // let r; { let x; r = &x; } use(r) -> E0597; carried into return place -> E0515.
    assert_eq!(T::dead_local_borrow(TempKind::None, NONE), vec![(597, 10)]);
    assert_eq!(T::dead_local_borrow(TempKind::None, 1), vec![(515, 10)]);
}

#[test]
fn reborrow_behind_shared_is_not_killed_by_shallow_write() {
    // let a = &mut *p; p = q; use(a): the shallow write of `p` does not reach `*p`.
    let mut t = T::new(3);
    t.borrow(Place::local(0).with(Proj::Deref(Ptr::Mut)), true, false, 1, 10);
    t.access(Place::local(0), acc::WRITE, 11);
    t.pt(op::USE, 1, 0, 12);
    assert_eq!(t.codes(), vec![]);
}

#[test]
fn temp_local_reports_e0515_on_return_and_e0716_on_stmt_drop() {
    // Block-extended temp (not returned) ok; statement temp outliving `;` -> E0716; escaping temp -> E0515.
    assert_eq!(T::dead_local_borrow(TempKind::Block, NONE), vec![]);
    assert_eq!(T::dead_local_borrow(TempKind::Stmt, NONE), vec![(716, 10)]);
    for kind in [TempKind::Block, TempKind::Stmt] {
        assert_eq!(T::dead_local_borrow(kind, 1), vec![(515, 10)]);
    }
}

#[test]
fn array_elem_move_paths_disjoint_from_subslice() {
    // Moving element 0 of `[T; 2]` allows accessing element 1 or `Sub { from: 1, to: 0 }`,
    // while accessing whole `arr` or element 0 reports E0382.
    let mut t = T::new(1);
    let e0 = Place::local(0).with(Proj::Elem { i: 0, j: 1, min_len: 2 });
    let e1 = Place::local(0).with(Proj::Elem { i: 1, j: 0, min_len: 2 });
    let rest = Place::local(0).with(Proj::Sub { from: 1, to: 0 });
    let p_e0 = t.ir.paths.len() as u32;
    t.ir.paths.push(e0);
    t.access(e0, acc::MOVE, 10);
    t.pt(op::MOVE, p_e0, 0, 10);
    t.access(e1, acc::READ, 11);
    t.access(rest, acc::BORROW, 12);
    assert_eq!(t.codes(), vec![]);

    let mut t = T::new(1);
    let p_e0 = t.ir.paths.len() as u32;
    t.ir.paths.push(e0);
    t.access(e0, acc::MOVE, 10);
    t.pt(op::MOVE, p_e0, 0, 10);
    t.access(Place::local(0), acc::READ, 11);
    assert_eq!(t.codes(), vec![(382, 11)]);
}

// ---- End-to-end build + check_body tests for E0508, E0509, and temporary E0515 ----

mod e2e {
    use concorde_borrowck::{Cx, Scratch, Stats, build, check_body, sig, tyq};
    use concorde_check::ast::k;
    use concorde_check::cx::Adj;
    use concorde_check::facts::Facts;
    use concorde_check::typed::TypedBody;
    use concorde_resolve::consts::{dk, res};
    use concorde_ty::consts::{ck, tk};
    use concorde_ty::interner::TyView;
    use concorde_ty::solve_cpu::consts::lk;
    use concorde_ty::solve_cpu::tcx::FxMap;
    use concorde_ty::solve_cpu::world::{DefInfo, ImplRec, World};
    use concorde_ty::solve_cpu::Tcx;

    struct Env {
        w: World,
        f: Facts,
        snap: tyq::Snapshot,
        lifetimes: FxMap<u32, u8>,
        copy_impls: FxMap<u32, Vec<u32>>,
        drop_adts: FxMap<u32, ()>,
        ar_head: Vec<u32>,
        ar_size: Vec<u32>,
        ar_payload: Vec<u32>,
        // Common defs & types.
        fn_body: u32,
        fn_make_noncopy: u32,
        fn_as_ref: u32,
        fn_len: u32,
        fn_id_ref: u32,
        fn_consume_ref: u32,
        fn_impl_fut_split: u32,
        fn_impl_fut_elided: u32,
        fn_opaque_non_split: u32,
        d_box: u32,
        d_copy: u32,
        d_none: u32,
        d_static: u32,
        ty_unit: u32,
        ty_bool: u32,
        ty_i32: u32,
        ty_usize: u32,
        ty_ref_i32: u32,
        ty_ref_mut_i32: u32,
        ty_ref_ref_mut_i32: u32,
        ty_noncopy: u32,
        ty_ref_noncopy: u32,
        ty_ref_mut_noncopy: u32,
        ty_raw_noncopy: u32,
        ty_pair_noncopy: u32,
        ty_ref_pair_noncopy: u32,
        ty_deref_wrap: u32,
        ty_tup_ref_noncopy: u32,
        ty_drop_adt: u32,
        ty_box_noncopy: u32,
        ty_box_drop_adt: u32,
        ty_manually_drop_noncopy: u32,
        ty_arr_noncopy_2: u32,
        ty_arr_i32_2: u32,
        ty_ref_arr_i32_2: u32,
        ty_ref_slice_i32: u32,
        ty_arr_i32_0: u32,
        ty_ref_arr_i32_0: u32,
        ty_ref_mut_arr_i32_0: u32,
        ty_raw_arr_noncopy_2: u32,
        ty_option_noncopy: u32,
        ty_ref_option_noncopy: u32,
        ty_opaque_fut: u32,
    }

    impl Env {
        fn new() -> Env {
            let mut w = World::default();
            let mut f = Facts::default();
            let mut tcx = Tcx::from_view(TyView { ents: &[[0; 4]], pool: &[0], n_types: 1 }, 1);
            let mut ar_head: Vec<u32> = vec![];
            let mut ar_size: Vec<u32> = vec![];
            let mut ar_payload: Vec<u32> = vec![];
            let push_ar = |head: &mut Vec<u32>, size: &mut Vec<u32>, payload: &mut Vec<u32>, kd: u16, fl: u32, p: u32| -> u32 {
                let n = head.len() as u32;
                head.push((kd as u32) | (fl << 16));
                size.push(1);
                payload.push(p);
                n
            };

            // Header AST for `fn as_ref(&self) -> &T` (elided output tied to `&self`).
            let ar_as_ref = push_ar(&mut ar_head, &mut ar_size, &mut ar_payload, k::FN, k::F_HAS_RET, 0);
            let ps = push_ar(&mut ar_head, &mut ar_size, &mut ar_payload, k::PARAMS, 0, 0);
            let _sp = push_ar(&mut ar_head, &mut ar_size, &mut ar_payload, k::SELF_PARAM, k::F_REF, 0);
            ar_size[ps as usize] = ar_head.len() as u32 - ps;
            let rt = push_ar(&mut ar_head, &mut ar_size, &mut ar_payload, k::TY_REF, 0, 0);
            let _inner = push_ar(&mut ar_head, &mut ar_size, &mut ar_payload, k::TY_PATH, 0, 0);
            ar_size[rt as usize] = ar_head.len() as u32 - rt;
            ar_size[ar_as_ref as usize] = ar_head.len() as u32 - ar_as_ref;

            // Header AST for `fn id_ref(x: &T) -> &T` (elided output tied to `x`).
            let ar_id_ref = push_ar(&mut ar_head, &mut ar_size, &mut ar_payload, k::FN, k::F_HAS_RET, 0);
            let ps = push_ar(&mut ar_head, &mut ar_size, &mut ar_payload, k::PARAMS, 0, 0);
            let prm = push_ar(&mut ar_head, &mut ar_size, &mut ar_payload, k::PARAM, 0, 0);
            let pty = push_ar(&mut ar_head, &mut ar_size, &mut ar_payload, k::TY_REF, 0, 0);
            let _pi = push_ar(&mut ar_head, &mut ar_size, &mut ar_payload, k::TY_PATH, 0, 0);
            ar_size[pty as usize] = ar_head.len() as u32 - pty;
            ar_size[prm as usize] = ar_head.len() as u32 - prm;
            ar_size[ps as usize] = ar_head.len() as u32 - ps;
            let rt = push_ar(&mut ar_head, &mut ar_size, &mut ar_payload, k::TY_REF, 0, 0);
            let _inner = push_ar(&mut ar_head, &mut ar_size, &mut ar_payload, k::TY_PATH, 0, 0);
            ar_size[rt as usize] = ar_head.len() as u32 - rt;
            ar_size[ar_id_ref as usize] = ar_head.len() as u32 - ar_id_ref;

            // Header AST for `fn len(&self) -> usize` (shared `&self`, non-loan return).
            let ar_len = push_ar(&mut ar_head, &mut ar_size, &mut ar_payload, k::FN, k::F_HAS_RET, 0);
            let ps = push_ar(&mut ar_head, &mut ar_size, &mut ar_payload, k::PARAMS, 0, 0);
            let _sp = push_ar(&mut ar_head, &mut ar_size, &mut ar_payload, k::SELF_PARAM, k::F_REF, 0);
            ar_size[ps as usize] = ar_head.len() as u32 - ps;
            let _rt = push_ar(&mut ar_head, &mut ar_size, &mut ar_payload, k::TY_PATH, 0, 0);
            ar_size[ar_len as usize] = ar_head.len() as u32 - ar_len;

            // Symbols: 0="'static", 1="'_", 2="Self", 3="'a", 4="Future", 5="Output".
            f.syms = vec!["'static".into(), "'_".into(), "Self".into(), "'a".into(), "Future".into(), "Output".into()];
            f.crate_edition = vec![2024];

            // Header AST for `fn impl_fut_split<'a>(keep: &'a NonCopy, tmp: &NonCopy) -> impl Future<Output = &'a NonCopy>`:
            // edition 2024 captures both `keep` and `tmp` in `OUT.INNER`, while `Output = &'a NonCopy` sits in `OUT.TOP`.
            let ar_impl_fut_split = push_ar(&mut ar_head, &mut ar_size, &mut ar_payload, k::FN, k::F_HAS_RET, 0);
            let gens = push_ar(&mut ar_head, &mut ar_size, &mut ar_payload, k::GENERICS, 0, 0);
            let _lta = push_ar(&mut ar_head, &mut ar_size, &mut ar_payload, k::LIFETIME_PARAM, 0, 3);
            ar_size[gens as usize] = ar_head.len() as u32 - gens;
            let ps = push_ar(&mut ar_head, &mut ar_size, &mut ar_payload, k::PARAMS, 0, 0);
            let p0 = push_ar(&mut ar_head, &mut ar_size, &mut ar_payload, k::PARAM, 0, 0);
            let p0t = push_ar(&mut ar_head, &mut ar_size, &mut ar_payload, k::TY_REF, 0, 0);
            let _p0lt = push_ar(&mut ar_head, &mut ar_size, &mut ar_payload, k::LIFETIME, 0, 3);
            let _p0i = push_ar(&mut ar_head, &mut ar_size, &mut ar_payload, k::TY_PATH, 0, 0);
            ar_size[p0t as usize] = ar_head.len() as u32 - p0t;
            ar_size[p0 as usize] = ar_head.len() as u32 - p0;
            let p1 = push_ar(&mut ar_head, &mut ar_size, &mut ar_payload, k::PARAM, 0, 0);
            let p1t = push_ar(&mut ar_head, &mut ar_size, &mut ar_payload, k::TY_REF, 0, 0);
            let _p1i = push_ar(&mut ar_head, &mut ar_size, &mut ar_payload, k::TY_PATH, 0, 0);
            ar_size[p1t as usize] = ar_head.len() as u32 - p1t;
            ar_size[p1 as usize] = ar_head.len() as u32 - p1;
            ar_size[ps as usize] = ar_head.len() as u32 - ps;
            let rt = push_ar(&mut ar_head, &mut ar_size, &mut ar_payload, k::TY_IMPL, 0, 0);
            let tb = push_ar(&mut ar_head, &mut ar_size, &mut ar_payload, k::TRAIT_BOUND, 0, 0);
            let seg = push_ar(&mut ar_head, &mut ar_size, &mut ar_payload, k::PATH_SEG, 0, 4);
            let ab = push_ar(&mut ar_head, &mut ar_size, &mut ar_payload, k::ASSOC_BINDING, 0, 5);
            let out_ty = push_ar(&mut ar_head, &mut ar_size, &mut ar_payload, k::TY_REF, 0, 0);
            let _out_lt = push_ar(&mut ar_head, &mut ar_size, &mut ar_payload, k::LIFETIME, 0, 3);
            let _out_i = push_ar(&mut ar_head, &mut ar_size, &mut ar_payload, k::TY_PATH, 0, 0);
            ar_size[out_ty as usize] = ar_head.len() as u32 - out_ty;
            ar_size[ab as usize] = ar_head.len() as u32 - ab;
            ar_size[seg as usize] = ar_head.len() as u32 - seg;
            ar_size[tb as usize] = ar_head.len() as u32 - tb;
            ar_size[rt as usize] = ar_head.len() as u32 - rt;
            ar_size[ar_impl_fut_split as usize] = ar_head.len() as u32 - ar_impl_fut_split;

            // Header AST for `fn impl_fut_elided(tmp: &NonCopy) -> impl Future<Output = &NonCopy>`:
            // elided `Output` lifetime ties `tmp` directly into `OUT.TOP` (awaiting and returning must still be E0515).
            let ar_impl_fut_elided = push_ar(&mut ar_head, &mut ar_size, &mut ar_payload, k::FN, k::F_HAS_RET, 0);
            let ps = push_ar(&mut ar_head, &mut ar_size, &mut ar_payload, k::PARAMS, 0, 0);
            let p0 = push_ar(&mut ar_head, &mut ar_size, &mut ar_payload, k::PARAM, 0, 0);
            let p0t = push_ar(&mut ar_head, &mut ar_size, &mut ar_payload, k::TY_REF, 0, 0);
            let _p0i = push_ar(&mut ar_head, &mut ar_size, &mut ar_payload, k::TY_PATH, 0, 0);
            ar_size[p0t as usize] = ar_head.len() as u32 - p0t;
            ar_size[p0 as usize] = ar_head.len() as u32 - p0;
            ar_size[ps as usize] = ar_head.len() as u32 - ps;
            let rt = push_ar(&mut ar_head, &mut ar_size, &mut ar_payload, k::TY_IMPL, 0, 0);
            let tb = push_ar(&mut ar_head, &mut ar_size, &mut ar_payload, k::TRAIT_BOUND, 0, 0);
            let seg = push_ar(&mut ar_head, &mut ar_size, &mut ar_payload, k::PATH_SEG, 0, 4);
            let ab = push_ar(&mut ar_head, &mut ar_size, &mut ar_payload, k::ASSOC_BINDING, 0, 5);
            let out_ty = push_ar(&mut ar_head, &mut ar_size, &mut ar_payload, k::TY_REF, 0, 0);
            let _out_i = push_ar(&mut ar_head, &mut ar_size, &mut ar_payload, k::TY_PATH, 0, 0);
            ar_size[out_ty as usize] = ar_head.len() as u32 - out_ty;
            ar_size[ab as usize] = ar_head.len() as u32 - ab;
            ar_size[seg as usize] = ar_head.len() as u32 - seg;
            ar_size[tb as usize] = ar_head.len() as u32 - tb;
            ar_size[rt as usize] = ar_head.len() as u32 - rt;
            ar_size[ar_impl_fut_elided as usize] = ar_head.len() as u32 - ar_impl_fut_elided;

            // Header AST for `fn opaque_non_split(tmp: &NonCopy) -> impl Future` (no `Output` binding -> unsplit).
            let ar_opaque_non_split = push_ar(&mut ar_head, &mut ar_size, &mut ar_payload, k::FN, k::F_HAS_RET, 0);
            let ps = push_ar(&mut ar_head, &mut ar_size, &mut ar_payload, k::PARAMS, 0, 0);
            let p0 = push_ar(&mut ar_head, &mut ar_size, &mut ar_payload, k::PARAM, 0, 0);
            let p0t = push_ar(&mut ar_head, &mut ar_size, &mut ar_payload, k::TY_REF, 0, 0);
            let _p0i = push_ar(&mut ar_head, &mut ar_size, &mut ar_payload, k::TY_PATH, 0, 0);
            ar_size[p0t as usize] = ar_head.len() as u32 - p0t;
            ar_size[p0 as usize] = ar_head.len() as u32 - p0;
            ar_size[ps as usize] = ar_head.len() as u32 - ps;
            let rt = push_ar(&mut ar_head, &mut ar_size, &mut ar_payload, k::TY_IMPL, 0, 0);
            let tb = push_ar(&mut ar_head, &mut ar_size, &mut ar_payload, k::TRAIT_BOUND, 0, 0);
            let _seg = push_ar(&mut ar_head, &mut ar_size, &mut ar_payload, k::PATH_SEG, 0, 4);
            ar_size[tb as usize] = ar_head.len() as u32 - tb;
            ar_size[rt as usize] = ar_head.len() as u32 - rt;
            ar_size[ar_opaque_non_split as usize] = ar_head.len() as u32 - ar_opaque_non_split;

            let add_def = |w: &mut World, kind: u32, parent: u32, node: u32| -> u32 {
                let d = w.defs.len() as u32;
                w.defs.push(DefInfo { kind, parent, name: d, node });
                w.ty_of.push(0);
                w.pred_first.push(0);
                w.pred_count.push(0);
                d
            };

            let _d0 = add_def(&mut w, dk::MOD, 0, u32::MAX);
            let fn_body = add_def(&mut w, dk::FN, 0, u32::MAX);
            let fn_make_noncopy = add_def(&mut w, dk::FN, 0, u32::MAX);
            let fn_as_ref = add_def(&mut w, dk::ASSOC_FN, 0, ar_as_ref);
            let fn_len = add_def(&mut w, dk::ASSOC_FN, 0, ar_len);
            let fn_id_ref = add_def(&mut w, dk::FN, 0, ar_id_ref);
            let fn_consume_ref = add_def(&mut w, dk::FN, 0, u32::MAX);
            let fn_impl_fut_split = add_def(&mut w, dk::FN, 0, ar_impl_fut_split);
            let fn_impl_fut_elided = add_def(&mut w, dk::FN, 0, ar_impl_fut_elided);
            let fn_opaque_non_split = add_def(&mut w, dk::FN, 0, ar_opaque_non_split);
            let d_drop = add_def(&mut w, dk::TRAIT, 0, u32::MAX);
            let d_copy = add_def(&mut w, dk::TRAIT, 0, u32::MAX);
            let d_box = add_def(&mut w, dk::STRUCT, 0, u32::MAX);
            let d_noncopy = add_def(&mut w, dk::STRUCT, 0, u32::MAX);
            let d_deref_wrap = add_def(&mut w, dk::STRUCT, 0, u32::MAX);
            let d_drop_adt = add_def(&mut w, dk::STRUCT, 0, u32::MAX);
            let d_drop_adt_f0 = add_def(&mut w, dk::FIELD, d_drop_adt, u32::MAX);
            let d_drop_adt_f1 = add_def(&mut w, dk::FIELD, d_drop_adt, u32::MAX);
            let d_md = add_def(&mut w, dk::STRUCT, 0, u32::MAX);
            let d_md_f0 = add_def(&mut w, dk::FIELD, d_md, u32::MAX);
            let d_option = add_def(&mut w, dk::ENUM, 0, u32::MAX);
            let d_none = add_def(&mut w, dk::VARIANT, d_option, u32::MAX);
            let d_static = add_def(&mut w, dk::STATIC, 0, u32::MAX);
            let d_impl_drop_adt = add_def(&mut w, dk::IMPL, 0, u32::MAX);
            let d_impl_drop_box = add_def(&mut w, dk::IMPL, 0, u32::MAX);

            w.lang_def.0[lk::DROP as usize - 1] = d_drop;
            w.lang_def.0[lk::COPY as usize - 1] = d_copy;

            let empty_list = tcx.intern_list(&[]);
            let ty_unit = tcx.mk(tk::TUPLE, empty_list, 0);
            let ty_bool = tcx.mk(tk::BOOL, 0, 0);
            let ty_i32 = tcx.mk(tk::INT, 32, 0);
            let ty_usize = tcx.mk(tk::UINT, 64, 0);
            let ty_ref_i32 = tcx.mk(tk::REF, ty_i32, 0);
            let ty_ref_mut_i32 = tcx.mk(tk::REF_MUT, ty_i32, 0);
            let ty_ref_ref_mut_i32 = tcx.mk(tk::REF, ty_ref_mut_i32, 0);
            let ty_noncopy = tcx.mk(tk::ADT, d_noncopy, empty_list);
            let ty_ref_noncopy = tcx.mk(tk::REF, ty_noncopy, 0);
            let ty_ref_mut_noncopy = tcx.mk(tk::REF_MUT, ty_noncopy, 0);
            let ty_raw_noncopy = tcx.mk(tk::PTR_CONST, ty_noncopy, 0);
            let pair_list = tcx.intern_list(&[ty_noncopy, ty_noncopy]);
            let ty_pair_noncopy = tcx.mk(tk::TUPLE, pair_list, 0);
            let ty_ref_pair_noncopy = tcx.mk(tk::REF, ty_pair_noncopy, 0);
            let ty_deref_wrap = tcx.mk(tk::ADT, d_deref_wrap, empty_list);
            let tup_ref_list = tcx.intern_list(&[ty_ref_noncopy]);
            let ty_tup_ref_noncopy = tcx.mk(tk::TUPLE, tup_ref_list, 0);
            let ty_drop_adt = tcx.mk(tk::ADT, d_drop_adt, empty_list);
            let box_nc_args = tcx.intern_list(&[ty_noncopy]);
            let ty_box_noncopy = tcx.mk(tk::ADT, d_box, box_nc_args);
            let box_da_args = tcx.intern_list(&[ty_drop_adt]);
            let ty_box_drop_adt = tcx.mk(tk::ADT, d_box, box_da_args);
            let md_nc_args = tcx.intern_list(&[ty_noncopy]);
            let ty_manually_drop_noncopy = tcx.mk(tk::ADT, d_md, md_nc_args);
            let c2 = tcx.intern_list(&[ck::VALUE, ty_usize, 2, 0]);
            let c0 = tcx.intern_list(&[ck::VALUE, ty_usize, 0, 0]);
            let ty_arr_noncopy_2 = tcx.mk(tk::ARRAY, ty_noncopy, c2);
            let ty_arr_i32_2 = tcx.mk(tk::ARRAY, ty_i32, c2);
            let ty_ref_arr_i32_2 = tcx.mk(tk::REF, ty_arr_i32_2, 0);
            let ty_slice_i32 = tcx.mk(tk::SLICE, ty_i32, 0);
            let ty_ref_slice_i32 = tcx.mk(tk::REF, ty_slice_i32, 0);
            let ty_arr_i32_0 = tcx.mk(tk::ARRAY, ty_i32, c0);
            let ty_ref_arr_i32_0 = tcx.mk(tk::REF, ty_arr_i32_0, 0);
            let ty_ref_mut_arr_i32_0 = tcx.mk(tk::REF_MUT, ty_arr_i32_0, 0);
            let ty_raw_arr_noncopy_2 = tcx.mk(tk::PTR_CONST, ty_arr_noncopy_2, 0);
            let opt_args = tcx.intern_list(&[ty_noncopy]);
            let ty_option_noncopy = tcx.mk(tk::ADT, d_option, opt_args);
            let ty_ref_option_noncopy = tcx.mk(tk::REF, ty_option_noncopy, 0);
            let ty_opaque_fut = tcx.mk(tk::ALIAS_OPAQUE, 0, empty_list);

            w.ty_of[d_drop_adt_f0 as usize] = ty_noncopy;
            w.ty_of[d_drop_adt_f1 as usize] = ty_i32;
            f.fields.insert(d_drop_adt, vec![d_drop_adt_f0, d_drop_adt_f1]);
            w.ty_of[d_md_f0 as usize] = ty_noncopy;
            f.fields.insert(d_md, vec![d_md_f0]);

            // `impl Drop for DropAdt` and `impl Drop for Box<T>`.
            w.impls.push(ImplRec {
                def: d_impl_drop_adt,
                trait_def: d_drop,
                self_ty: ty_drop_adt,
                flags: 0,
                simp: 0,
                tref: 0,
                node: u32::MAX,
                reservation: false,
            });
            w.impls.push(ImplRec {
                def: d_impl_drop_box,
                trait_def: d_drop,
                self_ty: ty_box_noncopy,
                flags: 0,
                simp: 0,
                tref: 0,
                node: u32::MAX,
                reservation: false,
            });

            tcx.freeze();
            let snap = tyq::Snapshot::from_tcx(&tcx);
            let lifetimes = FxMap::default();
            let copy_impls = tyq::copy_impls(&w, snap.ents());
            let drop_adts = tyq::drop_adts(&w, snap.ents(), &lifetimes);
            Env {
                w,
                f,
                snap,
                lifetimes,
                copy_impls,
                drop_adts,
                ar_head,
                ar_size,
                ar_payload,
                fn_body,
                fn_make_noncopy,
                fn_as_ref,
                fn_len,
                fn_id_ref,
                fn_consume_ref,
                fn_impl_fut_split,
                fn_impl_fut_elided,
                fn_opaque_non_split,
                d_box,
                d_copy,
                d_none,
                d_static,
                ty_unit,
                ty_bool,
                ty_i32,
                ty_usize,
                ty_ref_i32,
                ty_ref_mut_i32,
                ty_ref_ref_mut_i32,
                ty_noncopy,
                ty_ref_noncopy,
                ty_ref_mut_noncopy,
                ty_raw_noncopy,
                ty_pair_noncopy,
                ty_ref_pair_noncopy,
                ty_deref_wrap,
                ty_tup_ref_noncopy,
                ty_drop_adt,
                ty_box_noncopy,
                ty_box_drop_adt,
                ty_manually_drop_noncopy,
                ty_arr_noncopy_2,
                ty_arr_i32_2,
                ty_ref_arr_i32_2,
                ty_ref_slice_i32,
                ty_arr_i32_0,
                ty_ref_arr_i32_0,
                ty_ref_mut_arr_i32_0,
                ty_raw_arr_noncopy_2,
                ty_option_noncopy,
                ty_ref_option_noncopy,
                ty_opaque_fut,
            }
        }

        fn cx(&self) -> Cx<'_> {
            let tys = tyq::Tys {
                ents: self.snap.ents(),
                pool: self.snap.pool(),
                w: &self.w,
                lifetimes: &self.lifetimes,
                boxed: self.d_box,
                copy_trait: self.d_copy,
                copy_impls: &self.copy_impls,
                drop_adts: &self.drop_adts,
            };
            let ar = sig::Arena {
                head: &self.ar_head,
                size: &self.ar_size,
                payload: &self.ar_payload,
                sym_static: 0,
                sym_anon: 1,
                sym_self: 2,
            };
            Cx { tys, f: &self.f, w: &self.w, ar, show: None, fn_calls: [u32::MAX; 6], timing: false }
        }

        fn run(&self, tb: &TypedBody, sc: &mut Scratch) -> Vec<u16> {
            let cx = self.cx();
            let mut st = Stats::default();
            check_body(&cx, tb, sc, &mut st).into_iter().map(|e| e.code).collect()
        }
    }

    /// Tiny builder for synthetic pre-order `TypedBody` ASTs.
    struct Ast {
        tb: TypedBody,
    }

    impl Ast {
        fn new(def: u32, ret: u32) -> Ast {
            let mut tb = TypedBody::default();
            tb.def = def;
            tb.ret = ret;
            tb.body.def = def;
            let mut a = Ast { tb };
            a.push(k::FN, 0, 0, concorde_check::ast::NONE, ret);
            a
        }
        fn push(&mut self, kind: u16, flags: u32, payload: u32, parent: u32, ty: u32) -> u32 {
            let n = self.tb.body.push(kind, flags, payload, parent, [0, 0]);
            self.tb.ty.push(ty);
            self.tb.pexp.push(0);
            self.tb.bm.push(255);
            n
        }
        fn close(&mut self, n: u32) {
            self.tb.body.size[n as usize] = self.tb.body.len() as u32 - n;
        }
        fn node(&mut self, kind: u16, flags: u32, payload: u32, parent: u32, ty: u32, f: impl FnOnce(&mut Ast, u32)) -> u32 {
            let n = self.push(kind, flags, payload, parent, ty);
            f(self, n);
            self.close(n);
            n
        }
        fn finish(mut self) -> TypedBody {
            self.close(0);
            self.tb
        }
        fn pat_ident(&mut self, parent: u32, flags: u32, sym: u32, ty: u32) -> u32 {
            let pat = self.push(k::PAT_IDENT, flags, sym, parent, ty);
            self.tb.pexp[pat as usize] = ty;
            self.tb.bm[pat as usize] = 0;
            pat
        }
        fn add_param_flags(&mut self, param_ty: u32, flags: u32) -> u32 {
            let mut pat = 0;
            self.node(k::PARAMS, 0, 0, 0, 0, |a, ps| {
                a.node(k::PARAM, 0, 0, ps, 0, |a, p| pat = a.pat_ident(p, flags, 1, param_ty));
            });
            pat
        }
        fn block(&mut self, parent: u32, ty: u32, f: impl FnOnce(&mut Ast, u32)) -> u32 {
            self.node(k::E_BLOCK, 0, 0, parent, ty, f)
        }
        fn local_path(&mut self, parent: u32, binding: u32, ty: u32) -> u32 {
            let n = self.push(k::E_PATH, 0, 1, parent, ty);
            self.tb.body.res[n as usize] = res::make(res::LOCAL, binding);
            n
        }
        fn def_path(&mut self, parent: u32, def: u32, ty: u32) -> u32 {
            let n = self.push(k::E_PATH, 0, 1, parent, ty);
            self.tb.body.res[n as usize] = res::def(def);
            n
        }
        fn call_def(&mut self, parent: u32, def: u32, ret_ty: u32, f: impl FnOnce(&mut Ast, u32)) -> u32 {
            self.node(k::E_CALL, 0, 0, parent, ret_ty, |a, call| {
                a.def_path(call, def, 0);
                f(a, call);
            })
        }
        fn method_call(&mut self, parent: u32, callee: u32, ret_ty: u32, f: impl FnOnce(&mut Ast, u32)) -> u32 {
            self.node(k::E_METHOD, 0, 0, parent, ret_ty, |a, m| {
                a.tb.callee.insert(m, (callee, vec![]));
                f(a, m);
                a.push(k::PATH_SEG, 0, 3, m, 0);
            })
        }
        fn ref_expr(&mut self, parent: u32, mutable: bool, ty: u32, f: impl FnOnce(&mut Ast, u32)) -> u32 {
            self.node(k::E_REF, if mutable { k::F_REF_MUT } else { 0 }, 0, parent, ty, f)
        }
        fn deref_expr(&mut self, parent: u32, ty: u32, f: impl FnOnce(&mut Ast, u32)) -> u32 {
            self.node(k::E_UNARY, k::U_DEREF, 0, parent, ty, f)
        }
        fn tuple_field(&mut self, parent: u32, idx: u64, ty: u32, f: impl FnOnce(&mut Ast, u32)) -> u32 {
            self.node(k::E_TUPLE_FIELD, 0, 0, parent, ty, |a, fld| {
                a.tb.body.litval[fld as usize] = idx;
                f(a, fld);
            })
        }
        fn index_lit(&mut self, parent: u32, ty: u32, usize_ty: u32, f: impl FnOnce(&mut Ast, u32)) -> u32 {
            self.node(k::E_INDEX, 0, 0, parent, ty, |a, idx| {
                f(a, idx);
                a.push(k::E_LIT, 0, 0, idx, usize_ty);
            })
        }
        fn let_init(&mut self, blk: u32, flags: u32, sym: u32, pat_ty: u32, f: impl FnOnce(&mut Ast, u32)) -> u32 {
            let mut pat = 0;
            self.node(k::STMT_LET, k::F_LET_INIT | flags, 0, blk, 0, |a, st| {
                pat = a.pat_ident(st, 0, sym, pat_ty);
                f(a, st);
            });
            pat
        }
        fn call_var_stmt(&mut self, blk: u32, fn_def: u32, var: u32, var_ty: u32, unit_ty: u32) {
            self.node(k::STMT_SEMI, 0, 0, blk, 0, |a, st| {
                a.call_def(st, fn_def, unit_ty, |a, call| {
                    a.local_path(call, var, var_ty);
                });
            });
        }
        fn assign_lit_stmt(&mut self, blk: u32, var: u32, ty: u32, unit_ty: u32) {
            self.node(k::STMT_SEMI, 0, 0, blk, 0, |a, st| {
                a.node(k::E_ASSIGN, 0, 0, st, unit_ty, |a, asn| {
                    a.local_path(asn, var, ty);
                    a.push(k::E_LIT, 0, 0, asn, ty);
                });
            });
        }
    }

    impl Env {
        fn build(&self, ret: u32, f: impl FnOnce(&mut Ast, u32)) -> TypedBody {
            let mut a = Ast::new(self.fn_body, ret);
            a.block(0, ret, f);
            a.finish()
        }
        fn build_param(&self, param_ty: u32, mutable: bool, ret: u32, f: impl FnOnce(&mut Ast, u32, u32)) -> TypedBody {
            let mut a = Ast::new(self.fn_body, ret);
            let p = a.add_param_flags(param_ty, if mutable { k::F_PAT_MUT } else { 0 });
            a.block(0, ret, |a, blk| f(a, p, blk));
            a.finish()
        }
    }

    #[test]
    fn e0508_array_index_moves_and_valid_cases() {
        let env = Env::new();
        let mut sc = Scratch::default();

        // 1. Positive: `fn(arr: [NonCopy; 2]) -> NonCopy { arr[0] }` -> E0508.
        let tb = env.build_param(env.ty_arr_noncopy_2, false, env.ty_noncopy, |a, arr, blk| {
            a.index_lit(blk, env.ty_noncopy, env.ty_usize, |a, i| { a.local_path(i, arr, env.ty_arr_noncopy_2); });
        });
        assert_eq!(env.run(&tb, &mut sc), vec![508]);

        // 2. Negative (Copy): `fn(arr: [i32; 2]) -> i32 { arr[0] }` -> ok.
        let tb = env.build_param(env.ty_arr_i32_2, false, env.ty_i32, |a, arr, blk| {
            a.index_lit(blk, env.ty_i32, env.ty_usize, |a, i| { a.local_path(i, arr, env.ty_arr_i32_2); });
        });
        assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());

        // 3. Negative (raw ptr): `fn(p: *const [NonCopy; 2]) -> NonCopy { (*p)[0] }` -> ok.
        let tb = env.build_param(env.ty_raw_arr_noncopy_2, false, env.ty_noncopy, |a, ptr, blk| {
            a.index_lit(blk, env.ty_noncopy, env.ty_usize, |a, i| {
                a.deref_expr(i, env.ty_arr_noncopy_2, |a, d| { a.local_path(d, ptr, env.ty_raw_arr_noncopy_2); });
            });
        });
        assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());

        // 4. Negative (by-value slice pattern): `fn(arr: [NonCopy; 2]) { let [x, y] = arr; }` -> ok.
        let tb = env.build_param(env.ty_arr_noncopy_2, false, env.ty_unit, |a, arr, blk| {
            a.node(k::STMT_LET, k::F_LET_INIT, 0, blk, 0, |a, st| {
                a.node(k::PAT_SLICE, 0, 0, st, env.ty_arr_noncopy_2, |a, ps| {
                    a.tb.pexp[ps as usize] = env.ty_arr_noncopy_2;
                    a.pat_ident(ps, 0, 2, env.ty_noncopy);
                    a.pat_ident(ps, 0, 3, env.ty_noncopy);
                });
                a.local_path(st, arr, env.ty_arr_noncopy_2);
            });
        });
        assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());
    }

    #[test]
    fn e0509_drop_type_moves_and_box_manually_drop_exemptions() {
        let env = Env::new();
        let mut sc = Scratch::default();

        // 1. Positive: `fn(d: DropAdt) -> NonCopy { d.0 }` -> E0509.
        let tb = env.build_param(env.ty_drop_adt, false, env.ty_noncopy, |a, d, blk| {
            a.tuple_field(blk, 0, env.ty_noncopy, |a, f| { a.local_path(f, d, env.ty_drop_adt); });
        });
        assert_eq!(env.run(&tb, &mut sc), vec![509]);

        // 2. Positive: `fn(b: Box<DropAdt>) -> NonCopy { (*b).0 }` -> E0509.
        let tb = env.build_param(env.ty_box_drop_adt, false, env.ty_noncopy, |a, b, blk| {
            a.tuple_field(blk, 0, env.ty_noncopy, |a, f| {
                a.deref_expr(f, env.ty_drop_adt, |a, dr| { a.local_path(dr, b, env.ty_box_drop_adt); });
            });
        });
        assert_eq!(env.run(&tb, &mut sc), vec![509]);

        // 3. Negative (whole DropAdt move): `fn(d: DropAdt) -> DropAdt { d }` -> ok.
        let tb = env.build_param(env.ty_drop_adt, false, env.ty_drop_adt, |a, d, blk| {
            a.local_path(blk, d, env.ty_drop_adt);
        });
        assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());

        // 4. Negative (Copy field of DropAdt): `fn(d: DropAdt) -> i32 { d.1 }` -> ok.
        let tb = env.build_param(env.ty_drop_adt, false, env.ty_i32, |a, d, blk| {
            a.tuple_field(blk, 1, env.ty_i32, |a, f| { a.local_path(f, d, env.ty_drop_adt); });
        });
        assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());

        // 5. Negative (Box deref move): `fn(b: Box<NonCopy>) -> NonCopy { *b }` -> ok.
        let tb = env.build_param(env.ty_box_noncopy, false, env.ty_noncopy, |a, b, blk| {
            a.deref_expr(blk, env.ty_noncopy, |a, dr| { a.local_path(dr, b, env.ty_box_noncopy); });
        });
        assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());

        // 6. Negative (ManuallyDrop field move): `fn(m: ManuallyDrop<NonCopy>) -> NonCopy { m.0 }` -> ok.
        let tb = env.build_param(env.ty_manually_drop_noncopy, false, env.ty_noncopy, |a, m, blk| {
            a.tuple_field(blk, 0, env.ty_noncopy, |a, f| { a.local_path(f, m, env.ty_manually_drop_noncopy); });
        });
        assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());
    }

    #[test]
    fn e0515_temporaries_and_rvalue_static_promotion() {
        let env = Env::new();
        let mut sc = Scratch::default();

        // 1. Positive: `fn() -> &NonCopy { &make_noncopy() }` -> E0515.
        let tb = env.build(env.ty_ref_noncopy, |a, blk| {
            a.ref_expr(blk, false, env.ty_ref_noncopy, |a, rf| {
                a.call_def(rf, env.fn_make_noncopy, env.ty_noncopy, |_, _| {});
            });
        });
        assert_eq!(env.run(&tb, &mut sc), vec![515]);

        // 2. Positive: `fn(x: i32) -> &i32 { &(x + 1) }` -> E0515.
        let tb = env.build_param(env.ty_i32, false, env.ty_ref_i32, |a, x, blk| {
            a.ref_expr(blk, false, env.ty_ref_i32, |a, rf| {
                a.node(k::E_BINARY, k::B_ADD, 0, rf, env.ty_i32, |a, add| {
                    a.local_path(add, x, env.ty_i32);
                    a.push(k::E_LIT, 0, 0, add, env.ty_i32);
                });
            });
        });
        assert_eq!(env.run(&tb, &mut sc), vec![515]);

        // 3. Positive: `fn() -> &mut i32 { &mut 42 }` -> E0515 (mutable non-ZST is not promoted).
        let tb = env.build(env.ty_ref_mut_i32, |a, blk| {
            a.ref_expr(blk, true, env.ty_ref_mut_i32, |a, rf| { a.push(k::E_LIT, 0, 0, rf, env.ty_i32); });
        });
        assert_eq!(env.run(&tb, &mut sc), vec![515]);

        // 4. Negative (promoted literal): `fn() -> &i32 { &42 }` -> ok.
        let tb = env.build(env.ty_ref_i32, |a, blk| {
            a.ref_expr(blk, false, env.ty_ref_i32, |a, rf| { a.push(k::E_LIT, 0, 0, rf, env.ty_i32); });
        });
        assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());

        // 5. Negative (promoted constant arithmetic): `fn() -> &i32 { &(1 + 2) }` -> ok.
        let tb = env.build(env.ty_ref_i32, |a, blk| {
            a.ref_expr(blk, false, env.ty_ref_i32, |a, rf| {
                a.node(k::E_BINARY, k::B_ADD, 0, rf, env.ty_i32, |a, add| {
                    a.push(k::E_LIT, 0, 0, add, env.ty_i32);
                    a.push(k::E_LIT, 0, 0, add, env.ty_i32);
                });
            });
        });
        assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());

        // 6. Negative (promoted empty `&[]` and `&mut []`): ok.
        for (mutable, ty) in [(false, env.ty_ref_arr_i32_0), (true, env.ty_ref_mut_arr_i32_0)] {
            let tb = env.build(ty, |a, blk| {
                a.ref_expr(blk, mutable, ty, |a, rf| { a.node(k::E_ARRAY, 0, 0, rf, env.ty_arr_i32_0, |_, _| {}); });
            });
            assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());
        }

        // 7. Negative (promoted unit variant `&None` of `Option<NonCopy>`): ok.
        let tb = env.build(env.ty_ref_option_noncopy, |a, blk| {
            a.ref_expr(blk, false, env.ty_ref_option_noncopy, |a, rf| {
                a.def_path(rf, env.d_none, env.ty_option_noncopy);
            });
        });
        assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());
    }

    #[test]
    fn e0716_statement_temporaries_and_lifetime_extension() {
        let env = Env::new();
        let mut sc = Scratch::default();

        // 1. Positive (method on temp): `let s = make_noncopy().as_ref(); consume_ref(s);` -> E0716.
        let tb = env.build(env.ty_unit, |a, blk| {
            let pat = a.let_init(blk, 0, 2, env.ty_ref_noncopy, |a, st| {
                a.method_call(st, env.fn_as_ref, env.ty_ref_noncopy, |a, m| {
                    let recv = a.call_def(m, env.fn_make_noncopy, env.ty_noncopy, |_, _| {});
                    a.tb.adj.insert(recv, vec![Adj::Borrow { mutable: false }]);
                });
            });
            a.call_var_stmt(blk, env.fn_consume_ref, pat, env.ty_ref_noncopy, env.ty_unit);
        });
        assert_eq!(env.run(&tb, &mut sc), vec![716]);

        // 2. Positive (fn call taking `&temp`): `let r = id_ref(&make_noncopy()); consume_ref(r);` -> E0716.
        let tb = env.build(env.ty_unit, |a, blk| {
            let pat = a.let_init(blk, 0, 2, env.ty_ref_noncopy, |a, st| {
                a.call_def(st, env.fn_id_ref, env.ty_ref_noncopy, |a, call| {
                    a.ref_expr(call, false, env.ty_ref_noncopy, |a, rf| {
                        a.call_def(rf, env.fn_make_noncopy, env.ty_noncopy, |_, _| {});
                    });
                });
            });
            a.call_var_stmt(blk, env.fn_consume_ref, pat, env.ty_ref_noncopy, env.ty_unit);
        });
        assert_eq!(env.run(&tb, &mut sc), vec![716]);

        // 3. Negative (valid lifetime extension): `let r = &make_noncopy(); consume_ref(r);` -> ok.
        let tb = env.build(env.ty_unit, |a, blk| {
            let pat = a.let_init(blk, 0, 2, env.ty_ref_noncopy, |a, st| {
                a.ref_expr(st, false, env.ty_ref_noncopy, |a, rf| {
                    a.call_def(rf, env.fn_make_noncopy, env.ty_noncopy, |_, _| {});
                });
            });
            a.call_var_stmt(blk, env.fn_consume_ref, pat, env.ty_ref_noncopy, env.ty_unit);
        });
        assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());

        // 4. Negative (valid tuple lifetime extension): `let r = (&make_noncopy(),); consume_ref(r);` -> ok.
        let tb = env.build(env.ty_unit, |a, blk| {
            let pat = a.let_init(blk, 0, 2, env.ty_tup_ref_noncopy, |a, st| {
                a.node(k::E_TUPLE, 0, 0, st, env.ty_tup_ref_noncopy, |a, tup| {
                    a.ref_expr(tup, false, env.ty_ref_noncopy, |a, rf| {
                        a.call_def(rf, env.fn_make_noncopy, env.ty_noncopy, |_, _| {});
                    });
                });
            });
            a.call_var_stmt(blk, env.fn_consume_ref, pat, env.ty_tup_ref_noncopy, env.ty_unit);
        });
        assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());

        // 5. Negative (statement-local use): `consume_ref(make_noncopy().as_ref());` -> ok.
        let tb = env.build(env.ty_unit, |a, blk| {
            a.node(k::STMT_SEMI, 0, 0, blk, 0, |a, st| {
                a.call_def(st, env.fn_consume_ref, env.ty_unit, |a, call| {
                    a.method_call(call, env.fn_as_ref, env.ty_ref_noncopy, |a, m| {
                        let recv = a.call_def(m, env.fn_make_noncopy, env.ty_noncopy, |_, _| {});
                        a.tb.adj.insert(recv, vec![Adj::Borrow { mutable: false }]);
                    });
                });
            });
        });
        assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());

        // 6. Negative (promoted rvalue passed through fn): `let r = id_ref(&42); consume_ref(r);` -> ok.
        let tb = env.build(env.ty_unit, |a, blk| {
            let pat = a.let_init(blk, 0, 2, env.ty_ref_i32, |a, st| {
                a.call_def(st, env.fn_id_ref, env.ty_ref_i32, |a, call| {
                    a.ref_expr(call, false, env.ty_ref_i32, |a, rf| { a.push(k::E_LIT, 0, 0, rf, env.ty_i32); });
                });
            });
            a.call_var_stmt(blk, env.fn_consume_ref, pat, env.ty_ref_i32, env.ty_unit);
        });
        assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());
    }

    #[test]
    fn trivial_clean_fast_path_accepts_scalars_and_rejects_borrows_or_moves() {
        let env = Env::new();
        let cx = env.cx();
        let mut sc = Scratch::default();

        // Scalar arithmetic `fn(x: i32) -> i32 { x + 1 }` hits fast path.
        let tb = env.build_param(env.ty_i32, false, env.ty_i32, |a, x, blk| {
            a.node(k::E_BINARY, k::B_ADD, 0, blk, env.ty_i32, |a, add| {
                a.local_path(add, x, env.ty_i32);
                a.push(k::E_LIT, 0, 0, add, env.ty_i32);
            });
        });
        assert!(build::is_trivial_clean(&cx, &tb, &mut sc));
        assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());

        // Single-use non-Copy wrapper hits fast path; duplicate use must NOT skip (reports E0382).
        let tb = env.build_param(env.ty_noncopy, false, env.ty_noncopy, |a, x, blk| {
            a.local_path(blk, x, env.ty_noncopy);
        });
        assert!(build::is_trivial_clean(&cx, &tb, &mut sc));
        assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());

        let tb = env.build_param(env.ty_noncopy, false, env.ty_unit, |a, x, blk| {
            a.call_var_stmt(blk, env.fn_consume_ref, x, env.ty_noncopy, env.ty_unit);
            a.call_var_stmt(blk, env.fn_consume_ref, x, env.ty_noncopy, env.ty_unit);
        });
        assert!(!build::is_trivial_clean(&cx, &tb, &mut sc));
        assert_eq!(env.run(&tb, &mut sc), vec![382]);

        // Consumed non-Copy deref `*r` must NOT skip (E0507); inspecting `*r` in `match *r { _ => 1 }` hits fast path.
        let tb = env.build_param(env.ty_ref_noncopy, false, env.ty_noncopy, |a, r, blk| {
            a.deref_expr(blk, env.ty_noncopy, |a, d| { a.local_path(d, r, env.ty_ref_noncopy); });
        });
        assert!(!build::is_trivial_clean(&cx, &tb, &mut sc));
        assert_eq!(env.run(&tb, &mut sc), vec![507]);

        let tb = env.build_param(env.ty_ref_noncopy, false, env.ty_i32, |a, r, blk| {
            a.node(k::E_MATCH, 0, 0, blk, env.ty_i32, |a, m| {
                a.deref_expr(m, env.ty_noncopy, |a, d| { a.local_path(d, r, env.ty_ref_noncopy); });
                a.node(k::ARM, 0, 0, m, 0, |a, arm| {
                    a.push(k::PAT_WILD, 0, 0, arm, env.ty_noncopy);
                    a.push(k::E_LIT, 0, 0, arm, env.ty_i32);
                });
            });
        });
        assert!(build::is_trivial_clean(&cx, &tb, &mut sc));
        assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());

        // Body with `&x` escaping into `ret` must NOT skip full check.
        let tb = env.build_param(env.ty_i32, false, env.ty_ref_i32, |a, x, blk| {
            a.ref_expr(blk, false, env.ty_ref_i32, |a, rf| { a.local_path(rf, x, env.ty_i32); });
        });
        assert!(!build::is_trivial_clean(&cx, &tb, &mut sc));

        // Non-escaping shared `&x` in `()` fn and builtin `Copy` array index hit fast path.
        let tb = env.build_param(env.ty_i32, false, env.ty_unit, |a, x, blk| {
            a.node(k::STMT_SEMI, 0, 0, blk, 0, |a, st| {
                a.call_def(st, env.fn_consume_ref, env.ty_unit, |a, call| {
                    a.ref_expr(call, false, env.ty_ref_i32, |a, rf| { a.local_path(rf, x, env.ty_i32); });
                });
            });
        });
        assert!(build::is_trivial_clean(&cx, &tb, &mut sc));
        assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());

        let tb = env.build_param(env.ty_arr_i32_2, false, env.ty_i32, |a, arr, blk| {
            a.index_lit(blk, env.ty_i32, env.ty_usize, |a, i| { a.local_path(i, arr, env.ty_arr_i32_2); });
        });
        assert!(build::is_trivial_clean(&cx, &tb, &mut sc));
        assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());

        // Body with `let r = &x;` binding a reference must NOT skip full check.
        let tb = env.build_param(env.ty_i32, false, env.ty_unit, |a, x, blk| {
            a.let_init(blk, 0, 2, env.ty_ref_i32, |a, st| {
                a.ref_expr(st, false, env.ty_ref_i32, |a, rf| { a.local_path(rf, x, env.ty_i32); });
            });
        });
        assert!(!build::is_trivial_clean(&cx, &tb, &mut sc));

        // Scalar assignment to `mut` local hits fast path; immutable local must NOT skip (E0384).
        let tb = env.build_param(env.ty_i32, true, env.ty_i32, |a, x, blk| {
            a.assign_lit_stmt(blk, x, env.ty_i32, env.ty_unit);
            a.local_path(blk, x, env.ty_i32);
        });
        assert!(build::is_trivial_clean(&cx, &tb, &mut sc));
        assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());

        let tb = env.build_param(env.ty_i32, false, env.ty_unit, |a, x, blk| {
            a.assign_lit_stmt(blk, x, env.ty_i32, env.ty_unit);
        });
        assert!(!build::is_trivial_clean(&cx, &tb, &mut sc));
        assert_eq!(env.run(&tb, &mut sc), vec![384]);

        // Copy `&i32` deref and non-loan `&self` method hit fast path.
        let tb = env.build_param(env.ty_ref_i32, false, env.ty_i32, |a, r, blk| {
            a.deref_expr(blk, env.ty_i32, |a, d| { a.local_path(d, r, env.ty_ref_i32); });
        });
        assert!(build::is_trivial_clean(&cx, &tb, &mut sc));
        assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());

        let tb = env.build_param(env.ty_ref_i32, false, env.ty_usize, |a, r, blk| {
            a.method_call(blk, env.fn_len, env.ty_usize, |a, m| {
                let recv = a.local_path(m, r, env.ty_ref_i32);
                a.tb.adj.insert(recv, vec![Adj::Borrow { mutable: false }]);
            });
        });
        assert!(build::is_trivial_clean(&cx, &tb, &mut sc));
        assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());
    }

    #[test]
    fn e0505_move_while_borrowed_and_valid_nll_cases() {
        let env = Env::new();
        let mut sc = Scratch::default();

        // 1. Positive: `fn(x: NonCopy) { let r = &x; consume(x); consume(r); }` -> E0505.
        let tb = env.build_param(env.ty_noncopy, false, env.ty_unit, |a, x, blk| {
            let r = a.let_init(blk, 0, 2, env.ty_ref_noncopy, |a, st| {
                a.ref_expr(st, false, env.ty_ref_noncopy, |a, rf| { a.local_path(rf, x, env.ty_noncopy); });
            });
            a.call_var_stmt(blk, env.fn_consume_ref, x, env.ty_noncopy, env.ty_unit);
            a.call_var_stmt(blk, env.fn_consume_ref, r, env.ty_ref_noncopy, env.ty_unit);
        });
        assert_eq!(env.run(&tb, &mut sc), vec![505]);

        // 2. Positive (whole move while field borrowed): `let r = &p.0; consume(p); consume(r);` -> E0505.
        let tb = env.build_param(env.ty_pair_noncopy, false, env.ty_unit, |a, p, blk| {
            let r = a.let_init(blk, 0, 2, env.ty_ref_noncopy, |a, st| {
                a.ref_expr(st, false, env.ty_ref_noncopy, |a, rf| {
                    a.tuple_field(rf, 0, env.ty_noncopy, |a, f| { a.local_path(f, p, env.ty_pair_noncopy); });
                });
            });
            a.call_var_stmt(blk, env.fn_consume_ref, p, env.ty_pair_noncopy, env.ty_unit);
            a.call_var_stmt(blk, env.fn_consume_ref, r, env.ty_ref_noncopy, env.ty_unit);
        });
        assert_eq!(env.run(&tb, &mut sc), vec![505]);

        // 3. Negative (NLL last use before move): `let r = &x; consume(r); consume(x);` -> ok.
        let tb = env.build_param(env.ty_noncopy, false, env.ty_unit, |a, x, blk| {
            let r = a.let_init(blk, 0, 2, env.ty_ref_noncopy, |a, st| {
                a.ref_expr(st, false, env.ty_ref_noncopy, |a, rf| { a.local_path(rf, x, env.ty_noncopy); });
            });
            a.call_var_stmt(blk, env.fn_consume_ref, r, env.ty_ref_noncopy, env.ty_unit);
            a.call_var_stmt(blk, env.fn_consume_ref, x, env.ty_noncopy, env.ty_unit);
        });
        assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());

        // 4. Negative (disjoint field move): `let r = &p.0; consume(p.1); consume(r);` -> ok.
        let tb = env.build_param(env.ty_pair_noncopy, false, env.ty_unit, |a, p, blk| {
            let r = a.let_init(blk, 0, 2, env.ty_ref_noncopy, |a, st| {
                a.ref_expr(st, false, env.ty_ref_noncopy, |a, rf| {
                    a.tuple_field(rf, 0, env.ty_noncopy, |a, f| { a.local_path(f, p, env.ty_pair_noncopy); });
                });
            });
            a.node(k::STMT_SEMI, 0, 0, blk, 0, |a, st| {
                a.call_def(st, env.fn_consume_ref, env.ty_unit, |a, call| {
                    a.tuple_field(call, 1, env.ty_noncopy, |a, f| { a.local_path(f, p, env.ty_pair_noncopy); });
                });
            });
            a.call_var_stmt(blk, env.fn_consume_ref, r, env.ty_ref_noncopy, env.ty_unit);
        });
        assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());
    }

    #[test]
    fn e0507_move_behind_ref_and_exemptions() {
        let env = Env::new();
        let mut sc = Scratch::default();

        // 1, 2, 4, 5, 7. Direct `*p` moves across `&NonCopy`, `&mut NonCopy`, overloaded `Deref`, `&&mut i32`, `*const NonCopy`.
        for (param_ty, ret_ty, want) in [
            (env.ty_ref_noncopy, env.ty_noncopy, vec![507]),
            (env.ty_ref_mut_noncopy, env.ty_noncopy, vec![507]),
            (env.ty_deref_wrap, env.ty_noncopy, vec![507]),
            (env.ty_ref_ref_mut_i32, env.ty_ref_mut_i32, vec![507]),
            (env.ty_raw_noncopy, env.ty_noncopy, vec![]),
        ] {
            let tb = env.build_param(param_ty, false, ret_ty, |a, p, blk| {
                a.deref_expr(blk, ret_ty, |a, d| { a.local_path(d, p, param_ty); });
            });
            assert_eq!(env.run(&tb, &mut sc), want);
        }

        // 3. Positive (field behind `&`): `fn(r: &(NonCopy, NonCopy)) -> NonCopy { (*r).0 }` -> E0507.
        let tb = env.build_param(env.ty_ref_pair_noncopy, false, env.ty_noncopy, |a, r, blk| {
            a.tuple_field(blk, 0, env.ty_noncopy, |a, f| {
                a.deref_expr(f, env.ty_pair_noncopy, |a, d| { a.local_path(d, r, env.ty_ref_pair_noncopy); });
            });
        });
        assert_eq!(env.run(&tb, &mut sc), vec![507]);

        // 6. Negative (reborrow): `fn(r: &NonCopy) -> &NonCopy { &*r }` -> ok.
        let tb = env.build_param(env.ty_ref_noncopy, false, env.ty_ref_noncopy, |a, r, blk| {
            a.ref_expr(blk, false, env.ty_ref_noncopy, |a, rf| {
                a.deref_expr(rf, env.ty_noncopy, |a, d| { a.local_path(d, r, env.ty_ref_noncopy); });
            });
        });
        assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());

        // 8. Negative (match ergonomics by-ref): `fn(r: &(NonCopy, NonCopy)) { let (a, _) = r; }` -> ok.
        let tb = env.build_param(env.ty_ref_pair_noncopy, false, env.ty_unit, |a, r, blk| {
            a.node(k::STMT_LET, k::F_LET_INIT, 0, blk, 0, |a, st| {
                a.node(k::PAT_TUPLE, 0, 0, st, env.ty_pair_noncopy, |a, pt| {
                    a.tb.padj.insert(pt, 1);
                    a.tb.pexp[pt as usize] = env.ty_pair_noncopy;
                    let pa = a.push(k::PAT_IDENT, 0, 2, pt, env.ty_ref_noncopy);
                    a.tb.pexp[pa as usize] = env.ty_noncopy;
                    a.tb.bm[pa as usize] = 1;
                    a.push(k::PAT_WILD, 0, 0, pt, env.ty_noncopy);
                });
                a.local_path(st, r, env.ty_ref_pair_noncopy);
            });
        });
        assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());
    }

    #[test]
    fn inline_asm_inout_and_out_blocks_borrowck_clean() {
        let env = Env::new();
        let mut sc = Scratch::default();

        // 1. `inout(reg) x`: `fn(mut x: i32) -> i32 { { let _ = (&x,); x = 0; } x }` -> ok.
        let tb = env.build_param(env.ty_i32, true, env.ty_i32, |a, x, blk| {
            a.block(blk, env.ty_unit, |a, asm_blk| {
                a.node(k::STMT_LET, k::F_LET_INIT, 0, asm_blk, 0, |a, st| {
                    a.push(k::PAT_WILD, 0, 0, st, env.ty_ref_i32);
                    a.node(k::E_TUPLE, 0, 0, st, env.ty_ref_i32, |a, tup| {
                        a.ref_expr(tup, false, env.ty_ref_i32, |a, rf| { a.local_path(rf, x, env.ty_i32); });
                    });
                });
                a.assign_lit_stmt(asm_blk, x, env.ty_i32, env.ty_unit);
            });
            a.local_path(blk, x, env.ty_i32);
        });
        assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());

        // 2. `out(reg) y`: `fn() -> i32 { let y: i32; { y = 0; } y }` -> ok.
        let tb = env.build(env.ty_i32, |a, blk| {
            let mut y = 0;
            a.node(k::STMT_LET, 0, 0, blk, 0, |a, st| { y = a.pat_ident(st, 0, 2, env.ty_i32); });
            a.block(blk, env.ty_unit, |a, asm_blk| a.assign_lit_stmt(asm_blk, y, env.ty_i32, env.ty_unit));
            a.local_path(blk, y, env.ty_i32);
        });
        assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());
    }

    #[test]
    fn e0515_e0716_array_unsize_and_promotion_fixes() {
        let env = Env::new();
        let mut sc = Scratch::default();

        // 1. Negative (`[Deref, Unsize, Borrow]`): `fn(a: &[i32; 2]) -> &[i32] { a.as_ref() }` -> ok.
        let tb = env.build_param(env.ty_ref_arr_i32_2, false, env.ty_ref_slice_i32, |a, arr_ref, blk| {
            a.method_call(blk, env.fn_as_ref, env.ty_ref_slice_i32, |a, m| {
                let recv = a.local_path(m, arr_ref, env.ty_ref_arr_i32_2);
                a.tb.adj.insert(recv, vec![Adj::Deref { overloaded: false }, Adj::Unsize, Adj::Borrow { mutable: false }]);
            });
        });
        assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());

        // 2 & 7. Negative (local array `[Unsize, Borrow(false)]` and `mut` `[Deref(false), Unsize, Borrow(true)]`).
        for (mutable, adjs) in [
            (false, vec![Adj::Unsize, Adj::Borrow { mutable: false }]),
            (true, vec![Adj::Deref { overloaded: false }, Adj::Unsize, Adj::Borrow { mutable: true }]),
        ] {
            let tb = env.build_param(env.ty_arr_i32_2, mutable, env.ty_unit, |a, arr, blk| {
                let s = a.let_init(blk, 0, 2, env.ty_ref_slice_i32, |a, st| {
                    a.method_call(st, env.fn_as_ref, env.ty_ref_slice_i32, |a, m| {
                        let recv = a.local_path(m, arr, env.ty_arr_i32_2);
                        a.tb.adj.insert(recv, adjs);
                    });
                });
                a.call_var_stmt(blk, env.fn_consume_ref, s, env.ty_ref_slice_i32, env.ty_unit);
            });
            assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());
        }

        // 3. Positive (returning slice borrowed from owned local array): E0515.
        let tb = env.build_param(env.ty_arr_i32_2, false, env.ty_ref_slice_i32, |a, arr, blk| {
            a.method_call(blk, env.fn_as_ref, env.ty_ref_slice_i32, |a, m| {
                let recv = a.local_path(m, arr, env.ty_arr_i32_2);
                a.tb.adj.insert(recv, vec![Adj::Unsize, Adj::Borrow { mutable: false }]);
            });
        });
        assert_eq!(env.run(&tb, &mut sc), vec![515]);

        // 4. Negative (promoted array referencing static): `fn() -> &[&i32] { &[&STATIC] }` -> ok.
        let tb = env.build(env.ty_ref_slice_i32, |a, blk| {
            a.ref_expr(blk, false, env.ty_ref_slice_i32, |a, rf| {
                a.node(k::E_ARRAY, 0, 0, rf, env.ty_arr_i32_2, |a, arr| {
                    a.ref_expr(arr, false, env.ty_ref_i32, |a, rf_st| { a.def_path(rf_st, env.d_static, env.ty_i32); });
                });
            });
        });
        assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());

        // 5. Negative (promoted `&{ 42 }`) vs Positive (`&{ let x = 42; x }` -> E0515).
        let tb = env.build(env.ty_ref_i32, |a, blk| {
            a.ref_expr(blk, false, env.ty_ref_i32, |a, rf| {
                a.block(rf, env.ty_i32, |a, inner| { a.push(k::E_LIT, 0, 0, inner, env.ty_i32); });
            });
        });
        assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());

        let tb = env.build(env.ty_ref_i32, |a, blk| {
            a.ref_expr(blk, false, env.ty_ref_i32, |a, rf| {
                a.block(rf, env.ty_i32, |a, inner| {
                    let x = a.let_init(inner, 0, 2, env.ty_i32, |a, st| { a.push(k::E_LIT, 0, 0, st, env.ty_i32); });
                    a.local_path(inner, x, env.ty_i32);
                });
            });
        });
        assert_eq!(env.run(&tb, &mut sc), vec![515]);

        // 6. Negative (promoted non-capturing closure `&|| {}`): ok.
        let tb = env.build(env.ty_ref_i32, |a, blk| {
            a.ref_expr(blk, false, env.ty_ref_i32, |a, rf| { a.push(k::E_CLOSURE, 0, 0, rf, env.ty_unit); });
        });
        assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());

        // 8. Negative (promoted mutable empty slice index `&mut [][..]`): ok.
        let tb = env.build(env.ty_unit, |a, blk| {
            let buf = a.let_init(blk, 0, 2, env.ty_ref_slice_i32, |a, st| {
                a.call_def(st, env.fn_id_ref, env.ty_ref_slice_i32, |a, call| {
                    a.ref_expr(call, true, env.ty_ref_slice_i32, |a, rf| {
                        a.node(k::E_INDEX, 0, 0, rf, env.ty_ref_slice_i32, |a, idx| {
                            a.node(k::E_ARRAY, 0, 0, idx, env.ty_arr_i32_0, |_, _| {});
                            a.push(k::E_RANGE, 0, 0, idx, env.ty_unit);
                        });
                    });
                });
            });
            a.call_var_stmt(blk, env.fn_consume_ref, buf, env.ty_ref_slice_i32, env.ty_unit);
        });
        assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());
    }

    #[test]
    fn e0716_let_extension_deref_index_if_match_and_super_let() {
        let env = Env::new();
        let mut sc = Scratch::default();

        // 1. Negative (overloaded deref under `&` in `let`): `let r = &*make_deref(); consume_ref(r);` -> ok.
        let tb = env.build(env.ty_unit, |a, blk| {
            let r = a.let_init(blk, 0, 2, env.ty_ref_noncopy, |a, st| {
                a.ref_expr(st, false, env.ty_ref_noncopy, |a, rf| {
                    a.deref_expr(rf, env.ty_noncopy, |a, d| {
                        a.call_def(d, env.fn_make_noncopy, env.ty_deref_wrap, |_, _| {});
                    });
                });
            });
            a.call_var_stmt(blk, env.fn_consume_ref, r, env.ty_ref_noncopy, env.ty_unit);
        });
        assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());

        // 2. Negative (overloaded index under `&` in `let`): `let r = &make_deref()[0]; consume_ref(r);` -> ok.
        let tb = env.build(env.ty_unit, |a, blk| {
            let r = a.let_init(blk, 0, 2, env.ty_ref_noncopy, |a, st| {
                a.ref_expr(st, false, env.ty_ref_noncopy, |a, rf| {
                    a.index_lit(rf, env.ty_noncopy, env.ty_usize, |a, i| {
                        a.call_def(i, env.fn_make_noncopy, env.ty_deref_wrap, |_, _| {});
                    });
                });
            });
            a.call_var_stmt(blk, env.fn_consume_ref, r, env.ty_ref_noncopy, env.ty_unit);
        });
        assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());

        // 3. Negative (`if` branches in `let`): `let r = if c { &make_noncopy() } else { &make_noncopy() };` -> ok.
        let tb = env.build_param(env.ty_bool, false, env.ty_unit, |a, c, blk| {
            let r = a.let_init(blk, 0, 2, env.ty_ref_noncopy, |a, st| {
                a.node(k::E_IF, k::F_HAS_ELSE, 0, st, env.ty_ref_noncopy, |a, eif| {
                    a.local_path(eif, c, env.ty_bool);
                    for _ in 0..2 {
                        a.block(eif, env.ty_ref_noncopy, |a, b| {
                            a.ref_expr(b, false, env.ty_ref_noncopy, |a, rf| {
                                a.call_def(rf, env.fn_make_noncopy, env.ty_noncopy, |_, _| {});
                            });
                        });
                    }
                });
            });
            a.call_var_stmt(blk, env.fn_consume_ref, r, env.ty_ref_noncopy, env.ty_unit);
        });
        assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());

        // 4. Negative (`match` arm in `let`): `let r = match x { _ => &make_noncopy() }; consume_ref(r);` -> ok.
        let tb = env.build_param(env.ty_i32, false, env.ty_unit, |a, x, blk| {
            let r = a.let_init(blk, 0, 2, env.ty_ref_noncopy, |a, st| {
                a.node(k::E_MATCH, 0, 0, st, env.ty_ref_noncopy, |a, m| {
                    a.local_path(m, x, env.ty_i32);
                    a.node(k::ARM, 0, 0, m, 0, |a, arm| {
                        a.push(k::PAT_WILD, 0, 0, arm, env.ty_i32);
                        a.ref_expr(arm, false, env.ty_ref_noncopy, |a, rf| {
                            a.call_def(rf, env.fn_make_noncopy, env.ty_noncopy, |_, _| {});
                        });
                    });
                });
            });
            a.call_var_stmt(blk, env.fn_consume_ref, r, env.ty_ref_noncopy, env.ty_unit);
        });
        assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());

        // 5. Negative (`super let` inside block, e.g. `pin!`): ok.
        let tb = env.build(env.ty_unit, |a, blk| {
            let r = a.let_init(blk, 0, 2, env.ty_ref_noncopy, |a, st| {
                a.block(st, env.ty_ref_noncopy, |a, inner| {
                    let x = a.let_init(inner, k::F_SUPER, 3, env.ty_noncopy, |a, sup| {
                        a.call_def(sup, env.fn_make_noncopy, env.ty_noncopy, |_, _| {});
                    });
                    a.ref_expr(inner, false, env.ty_ref_noncopy, |a, rf| { a.local_path(rf, x, env.ty_noncopy); });
                });
            });
            a.call_var_stmt(blk, env.fn_consume_ref, r, env.ty_ref_noncopy, env.ty_unit);
        });
        assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());
    }

    #[test]
    fn struct_update_base_without_loans_does_not_overflow_slot() {
        // Regression for debug self-host panic (`ir.rs:296`, `Ir::slot(NONE, TOP)` overflow):
        // `S { ..(*r) }` where `r: &NonCopy` carries loans (`place_slots` non-empty) while
        // `(*r): NonCopy` carries no loans (`val_for(o.ty) == NONE`).
        let env = Env::new();
        let mut sc = Scratch::default();
        let tb = env.build_param(env.ty_ref_noncopy, false, env.ty_unit, |a, r, blk| {
            a.node(k::E_STRUCT, k::F_HAS_BASE, 0, blk, env.ty_noncopy, |a, st| {
                a.push(k::E_PATH, 0, 0, st, env.ty_noncopy);
                a.deref_expr(st, env.ty_noncopy, |a, d| {
                    a.local_path(d, r, env.ty_ref_noncopy);
                });
            });
        });
        assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());
    }

    #[test]
    fn match_guard_false_does_not_move_scrutinee_into_next_arm() {
        // Regression for Linux `std::sys::process::unix::pidfd::PidFd::waitid` false-positive E0382:
        // `match r { x if cond(&x) => use(x), e => use(e) }` must NOT move `r` before evaluating the guard,
        // so when the guard is false, the next arm still sees `r` as unmoved.
        let env = Env::new();
        let mut sc = Scratch::default();
        let tb = env.build_param(env.ty_noncopy, false, env.ty_unit, |a, r, blk| {
            a.node(k::E_MATCH, 0, 0, blk, env.ty_unit, |a, m| {
                a.local_path(m, r, env.ty_noncopy);
                // Arm 1: `x if true => { let _ = x; }` (binding `x` by value with guard)
                a.node(k::ARM, k::F_HAS_GUARD, 0, m, 0, |a, arm| {
                    let x = a.push(k::PAT_IDENT, 0, 2, arm, env.ty_noncopy);
                    a.push(k::E_LIT, 0, 0, arm, env.ty_bool);
                    a.block(arm, env.ty_unit, |a, b| {
                        a.local_path(b, x, env.ty_noncopy);
                    });
                });
                // Arm 2: `e => { let _ = e; }` (must NOT get false E0382 on `r`)
                a.node(k::ARM, 0, 0, m, 0, |a, arm| {
                    let e = a.push(k::PAT_IDENT, 0, 3, arm, env.ty_noncopy);
                    a.block(arm, env.ty_unit, |a, b| {
                        a.local_path(b, e, env.ty_noncopy);
                    });
                });
            });
        });
        assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());
    }

    #[test]
    fn closure_and_async_block_bodies_are_borrow_checked() {
        use concorde_check::capture_place::{IMM, MUT, VALUE};
        use concorde_check::typed::{CapT, ClosT};
        let env = Env::new();
        let mut sc = Scratch::default();

        // 1. Use-after-move of captured non-copy `x` inside a closure: `|| { let _ = x; let _ = x; }` -> E0382.
        let mut cl_node = 0u32;
        let mut cap_var = 0u32;
        let mut tb = env.build_param(env.ty_noncopy, false, env.ty_unit, |a, x, blk| {
            cap_var = x;
            cl_node = a.node(k::E_CLOSURE, 0, 0, blk, env.ty_unit, |a, cl| {
                a.block(cl, env.ty_unit, |a, b| {
                    a.let_init(b, 0, 10, env.ty_noncopy, |a, st| { a.local_path(st, x, env.ty_noncopy); });
                    a.let_init(b, 0, 11, env.ty_noncopy, |a, st| { a.local_path(st, x, env.ty_noncopy); });
                });
            });
        });
        tb.closures.push(ClosT {
            def: 100, node: cl_node, kind: 2,
            caps: vec![CapT { var: cap_var, projs: vec![], kind: VALUE, place_ty: env.ty_noncopy, field_ty: env.ty_noncopy }],
            ty: env.ty_unit, params: vec![], ret: env.ty_unit,
        });
        assert_eq!(env.run(&tb, &mut sc), vec![382]);

        // 2. Double `&mut` alias of captured `mut x` inside a closure -> E0499.
        let mut tb = env.build_param(env.ty_noncopy, true, env.ty_unit, |a, x, blk| {
            cap_var = x;
            cl_node = a.node(k::E_CLOSURE, 0, 0, blk, env.ty_unit, |a, cl| {
                a.block(cl, env.ty_unit, |a, b| {
                    let r1 = a.let_init(b, 0, 12, env.ty_ref_mut_noncopy, |a, st| {
                        a.ref_expr(st, true, env.ty_ref_mut_noncopy, |a, rf| { a.local_path(rf, x, env.ty_noncopy); });
                    });
                    let r2 = a.let_init(b, 0, 13, env.ty_ref_mut_noncopy, |a, st| {
                        a.ref_expr(st, true, env.ty_ref_mut_noncopy, |a, rf| { a.local_path(rf, x, env.ty_noncopy); });
                    });
                    a.call_var_stmt(b, env.fn_consume_ref, r1, env.ty_ref_mut_noncopy, env.ty_unit);
                    a.call_var_stmt(b, env.fn_consume_ref, r2, env.ty_ref_mut_noncopy, env.ty_unit);
                });
            });
        });
        tb.closures.push(ClosT {
            def: 101, node: cl_node, kind: 1,
            caps: vec![CapT { var: cap_var, projs: vec![], kind: MUT, place_ty: env.ty_noncopy, field_ty: env.ty_ref_mut_noncopy }],
            ty: env.ty_unit, params: vec![], ret: env.ty_unit,
        });
        assert_eq!(env.run(&tb, &mut sc), vec![499]);

        // 3. Returning ref to closure-local binding `|| { let y = make_noncopy(); &y }` -> E0515.
        let mut tb = env.build(env.ty_unit, |a, blk| {
            cl_node = a.node(k::E_CLOSURE, 0, 0, blk, env.ty_unit, |a, cl| {
                a.block(cl, env.ty_ref_noncopy, |a, b| {
                    let y = a.let_init(b, 0, 14, env.ty_noncopy, |a, st| {
                        a.call_def(st, env.fn_make_noncopy, env.ty_noncopy, |_, _| {});
                    });
                    a.ref_expr(b, false, env.ty_ref_noncopy, |a, rf| { a.local_path(rf, y, env.ty_noncopy); });
                });
            });
        });
        tb.closures.push(ClosT {
            def: 102, node: cl_node, kind: 0, caps: vec![], ty: env.ty_unit, params: vec![], ret: env.ty_ref_noncopy,
        });
        assert_eq!(env.run(&tb, &mut sc), vec![515]);

        // 4. Valid `Fn` closure returning `&x` of `IMM`-captured outer var -> clean (no false E0515).
        let mut tb = env.build_param(env.ty_noncopy, false, env.ty_unit, |a, x, blk| {
            cap_var = x;
            cl_node = a.node(k::E_CLOSURE, 0, 0, blk, env.ty_unit, |a, cl| {
                a.ref_expr(cl, false, env.ty_ref_noncopy, |a, rf| { a.local_path(rf, x, env.ty_noncopy); });
            });
        });
        tb.closures.push(ClosT {
            def: 103, node: cl_node, kind: 0,
            caps: vec![CapT { var: cap_var, projs: vec![], kind: IMM, place_ty: env.ty_noncopy, field_ty: env.ty_ref_noncopy }],
            ty: env.ty_unit, params: vec![], ret: env.ty_ref_noncopy,
        });
        assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());

        // 5. Use-after-move inside an `async { ... }` block (`E_BLOCK | F_ASYNC`) -> E0382.
        let mut tb = env.build_param(env.ty_noncopy, false, env.ty_unit, |a, x, blk| {
            cap_var = x;
            cl_node = a.node(k::E_BLOCK, k::F_ASYNC, 0, blk, env.ty_unit, |a, ab| {
                a.let_init(ab, 0, 15, env.ty_noncopy, |a, st| { a.local_path(st, x, env.ty_noncopy); });
                a.let_init(ab, 0, 16, env.ty_noncopy, |a, st| { a.local_path(st, x, env.ty_noncopy); });
            });
        });
        tb.closures.push(ClosT {
            def: 104, node: cl_node, kind: 2,
            caps: vec![CapT { var: cap_var, projs: vec![], kind: VALUE, place_ty: env.ty_noncopy, field_ty: env.ty_noncopy }],
            ty: env.ty_unit, params: vec![], ret: env.ty_unit,
        });
        assert_eq!(env.run(&tb, &mut sc), vec![382]);
    }

    #[test]
    fn check_subset_incremental_exact_match() {
        use std::sync::Arc;
        let env = Env::new();
        let cx = env.cx();
        let make_err = || {
            Arc::new(env.build_param(env.ty_noncopy, false, env.ty_unit, |a, x, blk| {
                let r = a.let_init(blk, 0, 2, env.ty_ref_noncopy, |a, st| {
                    a.ref_expr(st, false, env.ty_ref_noncopy, |a, rf| { a.local_path(rf, x, env.ty_noncopy); });
                });
                a.call_var_stmt(blk, env.fn_consume_ref, x, env.ty_noncopy, env.ty_unit);
                a.call_var_stmt(blk, env.fn_consume_ref, r, env.ty_ref_noncopy, env.ty_unit);
            }))
        };
        let make_ok = || {
            Arc::new(env.build_param(env.ty_noncopy, false, env.ty_unit, |a, x, blk| {
                let r = a.let_init(blk, 0, 2, env.ty_ref_noncopy, |a, st| {
                    a.ref_expr(st, false, env.ty_ref_noncopy, |a, rf| { a.local_path(rf, x, env.ty_noncopy); });
                });
                a.call_var_stmt(blk, env.fn_consume_ref, r, env.ty_ref_noncopy, env.ty_unit);
                a.call_var_stmt(blk, env.fn_consume_ref, x, env.ty_noncopy, env.ty_unit);
            }))
        };
        let bodies = vec![make_ok(), make_err(), make_ok(), make_err(), make_ok(), make_err(), make_ok(), make_err()];

        // Empty subset: zero bodies checked.
        let (e0, st0) = concorde_borrowck::check_subset(&cx, &bodies, &[], 4);
        assert!(e0.is_empty() && st0.bodies == 0);

        // Single-body fast path (clean & erroring).
        let (e1, st1) = concorde_borrowck::check_subset(&cx, &bodies, &[2], 4);
        assert!(e1.is_empty() && st1.bodies == 1);
        let (e2, st2) = concorde_borrowck::check_subset(&cx, &bodies, &[3], 4);
        assert_eq!(st2.bodies, 1);
        assert_eq!(e2.len(), 1);
        assert_eq!(e2[0].index, 3);
        assert_eq!(e2[0].errors.iter().map(|e| e.code).collect::<Vec<_>>(), vec![505]);

        // Unsorted, duplicated, and out-of-bounds indices over >4 bodies (parallel path) match `check_all` bit-for-bit.
        let subset = [7, 1, 999, 5, 1, 2, 0, 3, 7];
        let mut which = vec![false; bodies.len()];
        for &i in &subset {
            if i < which.len() {
                which[i] = true;
            }
        }
        let (want, _) = concorde_borrowck::check_all(&cx, &bodies, &which, 1);
        for threads in [1, 4] {
            let (got, st) = concorde_borrowck::check_subset(&cx, &bodies, &subset, threads);
            assert_eq!(st.bodies, 6);
            assert_eq!(got.len(), want.len());
            for (g, w) in got.iter().zip(&want) {
                assert_eq!(g.index, w.index);
                assert_eq!(g.def, w.def);
                assert_eq!(g.errors, w.errors);
            }
        }
    }

    #[test]
    fn e0515_impl_future_rpit_and_branch_split_future_propagation() {
        let env = Env::new();
        let mut sc = Scratch::default();

        let emit_split_call = |a: &mut Ast, parent: u32, keep: u32, local: Option<u32>| {
            a.call_def(parent, env.fn_impl_fut_split, env.ty_opaque_fut, |a, call| {
                a.local_path(call, keep, env.ty_ref_noncopy);
                if let Some(loc) = local {
                    a.ref_expr(call, false, env.ty_ref_noncopy, |a, rf| {
                        a.local_path(rf, loc, env.ty_noncopy);
                    });
                } else {
                    a.local_path(call, keep, env.ty_ref_noncopy);
                }
            });
        };

        // 1. Clean (no false E0515): `let local = make_noncopy(); impl_fut_split(keep, &local).await` returned.
        let tb = env.build_param(env.ty_ref_noncopy, false, env.ty_ref_noncopy, |a, keep, blk| {
            let local = a.let_init(blk, 0, 10, env.ty_noncopy, |a, st| {
                a.call_def(st, env.fn_make_noncopy, env.ty_noncopy, |_, _| {});
            });
            a.node(k::E_AWAIT, 0, 0, blk, env.ty_ref_noncopy, |a, aw| {
                emit_split_call(a, aw, keep, Some(local));
            });
        });
        assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());

        // 2. Soundness (real E0515): returning un-awaited `impl_fut_split(keep, &local)` capturing `&local`.
        let tb = env.build_param(env.ty_ref_noncopy, false, env.ty_opaque_fut, |a, keep, blk| {
            let local = a.let_init(blk, 0, 10, env.ty_noncopy, |a, st| {
                a.call_def(st, env.fn_make_noncopy, env.ty_noncopy, |_, _| {});
            });
            emit_split_call(a, blk, keep, Some(local));
        });
        assert_eq!(env.run(&tb, &mut sc), vec![515]);

        // 3. Soundness (real E0515): `impl_fut_elided(&local).await` (elided `Output = &NonCopy` borrows `&local`).
        let tb = env.build(env.ty_ref_noncopy, |a, blk| {
            let local = a.let_init(blk, 0, 10, env.ty_noncopy, |a, st| {
                a.call_def(st, env.fn_make_noncopy, env.ty_noncopy, |_, _| {});
            });
            a.node(k::E_AWAIT, 0, 0, blk, env.ty_ref_noncopy, |a, aw| {
                a.call_def(aw, env.fn_impl_fut_elided, env.ty_opaque_fut, |a, call| {
                    a.ref_expr(call, false, env.ty_ref_noncopy, |a, rf| {
                        a.local_path(rf, local, env.ty_noncopy);
                    });
                });
            });
        });
        assert_eq!(env.run(&tb, &mut sc), vec![515]);

        // 4. Clean (no false E0515): `if true { impl_fut_split(keep, &local) } else { impl_fut_split(keep, keep) }.await`.
        let tb = env.build_param(env.ty_ref_noncopy, false, env.ty_ref_noncopy, |a, keep, blk| {
            let local = a.let_init(blk, 0, 10, env.ty_noncopy, |a, st| {
                a.call_def(st, env.fn_make_noncopy, env.ty_noncopy, |_, _| {});
            });
            a.node(k::E_AWAIT, 0, 0, blk, env.ty_ref_noncopy, |a, aw| {
                a.node(k::E_IF, k::F_HAS_ELSE, 0, aw, env.ty_opaque_fut, |a, iff| {
                    a.push(k::E_LIT, 0, 0, iff, env.ty_bool);
                    a.block(iff, env.ty_opaque_fut, |a, tb_| emit_split_call(a, tb_, keep, Some(local)));
                    a.block(iff, env.ty_opaque_fut, |a, eb_| emit_split_call(a, eb_, keep, None));
                });
            });
        });
        assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());

        // 5. Clean (no false E0515): `match true { _ => impl_fut_split(keep, &local), _ => impl_fut_split(keep, keep) }.await`.
        let tb = env.build_param(env.ty_ref_noncopy, false, env.ty_ref_noncopy, |a, keep, blk| {
            let local = a.let_init(blk, 0, 10, env.ty_noncopy, |a, st| {
                a.call_def(st, env.fn_make_noncopy, env.ty_noncopy, |_, _| {});
            });
            a.node(k::E_AWAIT, 0, 0, blk, env.ty_ref_noncopy, |a, aw| {
                a.node(k::E_MATCH, 0, 0, aw, env.ty_opaque_fut, |a, m| {
                    a.push(k::E_LIT, 0, 0, m, env.ty_bool);
                    a.node(k::ARM, 0, 0, m, env.ty_opaque_fut, |a, arm| {
                        a.push(k::PAT_WILD, 0, 0, arm, env.ty_bool);
                        emit_split_call(a, arm, keep, Some(local));
                    });
                    a.node(k::ARM, 0, 0, m, env.ty_opaque_fut, |a, arm| {
                        a.push(k::PAT_WILD, 0, 0, arm, env.ty_bool);
                        emit_split_call(a, arm, keep, None);
                    });
                });
            });
        });
        assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());

        // 6. Clean (no false E0515): `(impl_fut_split(keep, &local)?).await` (`E_TRY` preserves `VF_SPLIT_FUTURE`).
        let tb = env.build_param(env.ty_ref_noncopy, false, env.ty_ref_noncopy, |a, keep, blk| {
            let local = a.let_init(blk, 0, 10, env.ty_noncopy, |a, st| {
                a.call_def(st, env.fn_make_noncopy, env.ty_noncopy, |_, _| {});
            });
            a.node(k::E_AWAIT, 0, 0, blk, env.ty_ref_noncopy, |a, aw| {
                a.node(k::E_TRY, 0, 0, aw, env.ty_opaque_fut, |a, tr| {
                    emit_split_call(a, tr, keep, Some(local));
                });
            });
        });
        assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());

        // 7. Soundness (real E0515): returning un-awaited `if true { impl_fut_split(keep, &local) } else { ... }`.
        let tb = env.build_param(env.ty_ref_noncopy, false, env.ty_opaque_fut, |a, keep, blk| {
            let local = a.let_init(blk, 0, 10, env.ty_noncopy, |a, st| {
                a.call_def(st, env.fn_make_noncopy, env.ty_noncopy, |_, _| {});
            });
            a.node(k::E_IF, k::F_HAS_ELSE, 0, blk, env.ty_opaque_fut, |a, iff| {
                a.push(k::E_LIT, 0, 0, iff, env.ty_bool);
                a.block(iff, env.ty_opaque_fut, |a, tb_| emit_split_call(a, tb_, keep, Some(local)));
                a.block(iff, env.ty_opaque_fut, |a, eb_| emit_split_call(a, eb_, keep, None));
            });
        });
        assert_eq!(env.run(&tb, &mut sc), vec![515]);

        // 8. Soundness (real E0515): mixed split + non-split `if` branches must NOT propagate `VF_SPLIT_FUTURE`.
        let tb = env.build_param(env.ty_ref_noncopy, false, env.ty_ref_noncopy, |a, keep, blk| {
            let local = a.let_init(blk, 0, 10, env.ty_noncopy, |a, st| {
                a.call_def(st, env.fn_make_noncopy, env.ty_noncopy, |_, _| {});
            });
            a.node(k::E_AWAIT, 0, 0, blk, env.ty_ref_noncopy, |a, aw| {
                a.node(k::E_IF, k::F_HAS_ELSE, 0, aw, env.ty_opaque_fut, |a, iff| {
                    a.push(k::E_LIT, 0, 0, iff, env.ty_bool);
                    a.block(iff, env.ty_opaque_fut, |a, tb_| emit_split_call(a, tb_, keep, Some(local)));
                    a.block(iff, env.ty_opaque_fut, |a, eb_| {
                        a.call_def(eb_, env.fn_opaque_non_split, env.ty_opaque_fut, |a, call| {
                            a.ref_expr(call, false, env.ty_ref_noncopy, |a, rf| {
                                a.local_path(rf, local, env.ty_noncopy);
                            });
                        });
                    });
                });
            });
        });
        assert_eq!(env.run(&tb, &mut sc), vec![515]);
    }

    #[test]
    fn wave74_compound_copy_where_bound_and_mut_pat_field_reset() {
        // Part A (`typenum 1.20.1`): `where NonCopy: Copy` (and compound `where UInt<Ui, Bi>: Copy`) in `w.envs`
        // must make `*i` and `(a, a)` copy instead of firing E0507 + E0382.
        let mut env = Env::new();
        let mut sc = Scratch::default();
        let tb = env.build_param(env.ty_ref_noncopy, false, env.ty_pair_noncopy, |a, i_param, blk| {
            let a_var = a.let_init(blk, 0, 10, env.ty_noncopy, |a, st| {
                a.deref_expr(st, env.ty_noncopy, |a, d| {
                    a.local_path(d, i_param, env.ty_ref_noncopy);
                });
            });
            a.node(k::E_TUPLE, 0, 0, blk, env.ty_pair_noncopy, |a, tup| {
                a.local_path(tup, a_var, env.ty_noncopy);
                a.local_path(tup, a_var, env.ty_noncopy);
            });
        });
        let without_bound = env.run(&tb, &mut sc);
        assert!(without_bound.contains(&507) && without_bound.contains(&382), "got {without_bound:?}");

        let copy_args = env.snap.ents()[env.ty_option_noncopy as usize][2];
        env.w.envs.push(vec![concorde_ty::solve_cpu::goal::Clause::Trait {
            trait_def: env.d_copy,
            args: copy_args,
        }]);
        env.w.env_of.insert(env.fn_body, 0);
        sc = Scratch::default();
        assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());

        // Part B (`anyhow 1.0.105` `Chain::next_back` pattern): shorthand `PAT_FIELD` with `F_PAT_MUT` inside
        // `match &mut x` resets default binding mode to by-value in edition < 2024 even when `tb.bm[f] == 255`.
        let env2 = Env::new();
        let mut sc2 = Scratch::default();
        let build_match = |pat_flags: u32, bind_ty: u32| -> TypedBody {
            env2.build_param(env2.ty_i32, true, bind_ty, |a, x, blk| {
                a.node(k::E_MATCH, 0, 0, blk, bind_ty, |a, m| {
                    a.ref_expr(m, true, env2.ty_ref_mut_i32, |a, rf| {
                        a.local_path(rf, x, env2.ty_i32);
                    });
                    a.node(k::ARM, 0, 0, m, bind_ty, |a, arm| {
                        let mut f_node = 0u32;
                        a.node(k::PAT_STRUCT, 0, 0, arm, env2.ty_ref_mut_i32, |a, ps| {
                            a.tb.pexp[ps as usize] = env2.ty_i32;
                            a.tb.padj.insert(ps, 1);
                            f_node = a.push(k::PAT_FIELD, k::F_SHORTHAND | pat_flags, 20, ps, bind_ty);
                            a.tb.pexp[f_node as usize] = env2.ty_i32;
                            // Leave `tb.bm[f_node] == 255` to exercise `build_pat::binding_mode` fallback directly.
                        });
                        a.block(arm, bind_ty, |a, ab| {
                            a.assign_lit_stmt(ab, x, env2.ty_i32, env2.ty_unit);
                            a.local_path(ab, f_node, bind_ty);
                        });
                    });
                });
            })
        };
        let tb_mut = build_match(k::F_PAT_MUT, env2.ty_i32);
        assert_eq!(env2.run(&tb_mut, &mut sc2), Vec::<u16>::new());
        let tb_ref_mut = build_match(0, env2.ty_ref_mut_i32);
        assert_eq!(env2.run(&tb_ref_mut, &mut sc2), vec![506]);
    }
}

#[test]
fn e0502_headline_direction_and_e0373_static_closure_capture() {
    let run_errs = |ir: &Ir| {
        let mut fs = flow::Scratch::default();
        let mut st = Stats::default();
        let mut e = check::run(ir, &mut fs, &mut st, false);
        concorde_borrowck::group(&mut e);
        e
    };

    // 1. E0502: immutable borrow while mutably borrowed -> "cannot borrow as immutable ...".
    let mut t = T::new(3);
    t.borrow(Place::local(0), true, false, 1, 10);
    t.borrow(Place::local(0), false, false, 2, 20);
    t.pt(op::USE, 1, 0, 30);
    let errs = run_errs(&t.ir);
    assert_eq!(errs.len(), 1);
    assert_eq!(errs[0].code, 502);
    assert_eq!(
        concorde_borrowck::headline(&errs[0]),
        "cannot borrow as immutable because it is also borrowed as mutable"
    );

    // 2. E0502: mutable borrow while immutably borrowed -> "cannot borrow as mutable ...".
    let mut t2 = T::new(3);
    t2.borrow(Place::local(0), false, false, 1, 10);
    t2.borrow(Place::local(0), true, false, 2, 20);
    t2.pt(op::USE, 1, 0, 30);
    let errs2 = run_errs(&t2.ir);
    assert_eq!(errs2.len(), 1);
    assert_eq!(errs2[0].code, 502);
    assert_eq!(
        concorde_borrowck::headline(&errs2[0]),
        "cannot borrow as mutable because it is also borrowed as immutable"
    );

    // 3. E0373: closure capture loan outliving function exit (`ir.exit`, e.g. `std::thread::spawn`).
    let mut t3 = T::new(2);
    t3.ir.exit = 0;
    t3.borrow(Place::local(0), false, false, 1, 10);
    t3.ir.loans[0].closure_cap = true;
    t3.pt(op::DEAD, 0, 0, 40);
    t3.pt(op::USE, 1, 0, 40);
    let errs3 = run_errs(&t3.ir);
    assert_eq!(errs3.len(), 1);
    assert_eq!(errs3[0].code, 373);
    assert!(concorde_borrowck::headline(&errs3[0]).contains("closure may outlive"));
}
