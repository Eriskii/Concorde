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
        self.ir.loans.push(Loan { place: p, mutable, two_phase, node, slot: Ir::slot(val, 0) });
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
    // let r; { let x; r = &x; } use(r)
    let mut t = T::new(3);
    t.borrow(Place::local(0), false, false, 2, 10);
    t.pt(op::DEF, 1, 0, 11);
    t.pt(op::USE, 2, 0, 11);
    t.ir.edges.push((Ir::slot(2, 0), Ir::slot(1, 0)));
    t.pt(op::DEAD, 0, 0, 12);
    t.pt(op::USE, 1, 0, 13);
    assert_eq!(t.codes(), vec![(597, 10)]);
    // The same loan carried into the return place: E0515.
    let mut t = T::new(3);
    t.ir.ret_val = 1;
    t.borrow(Place::local(0), false, false, 2, 10);
    t.pt(op::DEF, 1, 0, 11);
    t.pt(op::USE, 2, 0, 11);
    t.ir.edges.push((Ir::slot(2, 0), Ir::slot(1, 0)));
    t.pt(op::DEAD, 0, 0, 12);
    t.pt(op::USE, 1, 0, 13);
    assert_eq!(t.codes(), vec![(515, 10)]);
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
    // Block-extended temporary (`TempKind::Block`, not in `ret_val`) does not emit E0597/E0716.
    let mut t = T::new(3);
    t.ir.locals[0].temp = TempKind::Block;
    t.borrow(Place::local(0), false, false, 2, 10);
    t.pt(op::DEF, 1, 0, 11);
    t.pt(op::USE, 2, 0, 11);
    t.ir.edges.push((Ir::slot(2, 0), Ir::slot(1, 0)));
    t.pt(op::DEAD, 0, 0, 12);
    t.pt(op::USE, 1, 0, 13);
    assert_eq!(t.codes(), vec![]);
    // Statement temporary (`TempKind::Stmt`, not in `ret_val`) outliving its `;` emits E0716.
    let mut t = T::new(3);
    t.ir.locals[0].temp = TempKind::Stmt;
    t.borrow(Place::local(0), false, false, 2, 10);
    t.pt(op::DEF, 1, 0, 11);
    t.pt(op::USE, 2, 0, 11);
    t.ir.edges.push((Ir::slot(2, 0), Ir::slot(1, 0)));
    t.pt(op::DEAD, 0, 0, 12);
    t.pt(op::USE, 1, 0, 13);
    assert_eq!(t.codes(), vec![(716, 10)]);
    // Escaping temporary loan (`ret_val = 1`) emits E0515 for both Block and Stmt temporaries.
    for kind in [TempKind::Block, TempKind::Stmt] {
        let mut t = T::new(3);
        t.ir.locals[0].temp = kind;
        t.ir.ret_val = 1;
        t.borrow(Place::local(0), false, false, 2, 10);
        t.pt(op::DEF, 1, 0, 11);
        t.pt(op::USE, 2, 0, 11);
        t.ir.edges.push((Ir::slot(2, 0), Ir::slot(1, 0)));
        t.pt(op::DEAD, 0, 0, 12);
        t.pt(op::USE, 1, 0, 13);
        assert_eq!(t.codes(), vec![(515, 10)]);
    }
}

#[test]
fn array_elem_move_paths_disjoint_from_subslice() {
    // Moving element 0 of `[T; 2]` allows accessing element 1 or `Sub { from: 1, to: 0 }`,
    // while accessing whole `arr` or element 0 reports E0382.
    let mut t = T::new(1);
    let e0 = Place::local(0).with(Proj::Elem { i: 0, j: 1 });
    let e1 = Place::local(0).with(Proj::Elem { i: 1, j: 0 });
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
            Cx { tys, f: &self.f, w: &self.w, ar, show: None, fn_calls: [u32::MAX; 3], timing: false }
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
        fn finish(mut self) -> TypedBody {
            self.close(0);
            self.tb
        }
        /// Adds `PARAMS` with single binding `PAT_IDENT` of type `param_ty`; returns binding node id.
        fn add_param(&mut self, param_ty: u32) -> u32 {
            let ps = self.push(k::PARAMS, 0, 0, 0, 0);
            let p = self.push(k::PARAM, 0, 0, ps, 0);
            let pat = self.push(k::PAT_IDENT, 0, 1, p, param_ty);
            self.tb.pexp[pat as usize] = param_ty;
            self.tb.bm[pat as usize] = 0;
            self.close(p);
            self.close(ps);
            pat
        }
        fn local_path(&mut self, parent: u32, binding: u32, ty: u32) -> u32 {
            let n = self.push(k::E_PATH, 0, 1, parent, ty);
            self.tb.body.res[n as usize] = res::make(res::LOCAL, binding);
            n
        }
    }

    #[test]
    fn e0508_array_index_moves_and_valid_cases() {
        let env = Env::new();
        let mut sc = Scratch::default();

        // 1. Positive: `fn(arr: [NonCopy; 2]) -> NonCopy { arr[0] }` -> E0508.
        let mut a = Ast::new(env.fn_body, env.ty_noncopy);
        let arr = a.add_param(env.ty_arr_noncopy_2);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_noncopy);
        let idx = a.push(k::E_INDEX, 0, 0, blk, env.ty_noncopy);
        a.local_path(idx, arr, env.ty_arr_noncopy_2);
        a.push(k::E_LIT, 0, 0, idx, env.ty_usize);
        a.close(idx);
        a.close(blk);
        assert_eq!(env.run(&a.finish(), &mut sc), vec![508]);

        // 2. Negative (Copy): `fn(arr: [i32; 2]) -> i32 { arr[0] }` -> ok.
        let mut a = Ast::new(env.fn_body, env.ty_i32);
        let arr = a.add_param(env.ty_arr_i32_2);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_i32);
        let idx = a.push(k::E_INDEX, 0, 0, blk, env.ty_i32);
        a.local_path(idx, arr, env.ty_arr_i32_2);
        a.push(k::E_LIT, 0, 0, idx, env.ty_usize);
        a.close(idx);
        a.close(blk);
        assert_eq!(env.run(&a.finish(), &mut sc), Vec::<u16>::new());

        // 3. Negative (raw ptr): `fn(p: *const [NonCopy; 2]) -> NonCopy { (*p)[0] }` -> ok.
        let mut a = Ast::new(env.fn_body, env.ty_noncopy);
        let ptr = a.add_param(env.ty_raw_arr_noncopy_2);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_noncopy);
        let idx = a.push(k::E_INDEX, 0, 0, blk, env.ty_noncopy);
        let deref = a.push(k::E_UNARY, k::U_DEREF, 0, idx, env.ty_arr_noncopy_2);
        a.local_path(deref, ptr, env.ty_raw_arr_noncopy_2);
        a.close(deref);
        a.push(k::E_LIT, 0, 0, idx, env.ty_usize);
        a.close(idx);
        a.close(blk);
        assert_eq!(env.run(&a.finish(), &mut sc), Vec::<u16>::new());

        // 4. Negative (by-value slice pattern): `fn(arr: [NonCopy; 2]) { let [x, y] = arr; }` -> ok.
        let mut a = Ast::new(env.fn_body, env.ty_unit);
        let arr = a.add_param(env.ty_arr_noncopy_2);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_unit);
        let st = a.push(k::STMT_LET, k::F_LET_INIT, 0, blk, 0);
        let ps = a.push(k::PAT_SLICE, 0, 0, st, env.ty_arr_noncopy_2);
        a.tb.pexp[ps as usize] = env.ty_arr_noncopy_2;
        let x = a.push(k::PAT_IDENT, 0, 2, ps, env.ty_noncopy);
        a.tb.pexp[x as usize] = env.ty_noncopy;
        a.tb.bm[x as usize] = 0;
        let y = a.push(k::PAT_IDENT, 0, 3, ps, env.ty_noncopy);
        a.tb.pexp[y as usize] = env.ty_noncopy;
        a.tb.bm[y as usize] = 0;
        a.close(ps);
        a.local_path(st, arr, env.ty_arr_noncopy_2);
        a.close(st);
        a.close(blk);
        assert_eq!(env.run(&a.finish(), &mut sc), Vec::<u16>::new());
    }

    #[test]
    fn e0509_drop_type_moves_and_box_manually_drop_exemptions() {
        let env = Env::new();
        let mut sc = Scratch::default();

        // 1. Positive: `fn(d: DropAdt) -> NonCopy { d.0 }` -> E0509.
        let mut a = Ast::new(env.fn_body, env.ty_noncopy);
        let d = a.add_param(env.ty_drop_adt);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_noncopy);
        let fld = a.push(k::E_TUPLE_FIELD, 0, 0, blk, env.ty_noncopy);
        a.tb.body.litval[fld as usize] = 0;
        a.local_path(fld, d, env.ty_drop_adt);
        a.close(fld);
        a.close(blk);
        assert_eq!(env.run(&a.finish(), &mut sc), vec![509]);

        // 2. Positive: `fn(b: Box<DropAdt>) -> NonCopy { (*b).0 }` -> E0509.
        let mut a = Ast::new(env.fn_body, env.ty_noncopy);
        let b = a.add_param(env.ty_box_drop_adt);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_noncopy);
        let fld = a.push(k::E_TUPLE_FIELD, 0, 0, blk, env.ty_noncopy);
        a.tb.body.litval[fld as usize] = 0;
        let deref = a.push(k::E_UNARY, k::U_DEREF, 0, fld, env.ty_drop_adt);
        a.local_path(deref, b, env.ty_box_drop_adt);
        a.close(deref);
        a.close(fld);
        a.close(blk);
        assert_eq!(env.run(&a.finish(), &mut sc), vec![509]);

        // 3. Negative (whole DropAdt move): `fn(d: DropAdt) -> DropAdt { d }` -> ok.
        let mut a = Ast::new(env.fn_body, env.ty_drop_adt);
        let d = a.add_param(env.ty_drop_adt);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_drop_adt);
        a.local_path(blk, d, env.ty_drop_adt);
        a.close(blk);
        assert_eq!(env.run(&a.finish(), &mut sc), Vec::<u16>::new());

        // 4. Negative (Copy field of DropAdt): `fn(d: DropAdt) -> i32 { d.1 }` -> ok.
        let mut a = Ast::new(env.fn_body, env.ty_i32);
        let d = a.add_param(env.ty_drop_adt);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_i32);
        let fld = a.push(k::E_TUPLE_FIELD, 0, 0, blk, env.ty_i32);
        a.tb.body.litval[fld as usize] = 1;
        a.local_path(fld, d, env.ty_drop_adt);
        a.close(fld);
        a.close(blk);
        assert_eq!(env.run(&a.finish(), &mut sc), Vec::<u16>::new());

        // 5. Negative (Box deref move): `fn(b: Box<NonCopy>) -> NonCopy { *b }` -> ok.
        let mut a = Ast::new(env.fn_body, env.ty_noncopy);
        let b = a.add_param(env.ty_box_noncopy);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_noncopy);
        let deref = a.push(k::E_UNARY, k::U_DEREF, 0, blk, env.ty_noncopy);
        a.local_path(deref, b, env.ty_box_noncopy);
        a.close(deref);
        a.close(blk);
        assert_eq!(env.run(&a.finish(), &mut sc), Vec::<u16>::new());

        // 6. Negative (ManuallyDrop field move): `fn(m: ManuallyDrop<NonCopy>) -> NonCopy { m.0 }` -> ok.
        let mut a = Ast::new(env.fn_body, env.ty_noncopy);
        let m = a.add_param(env.ty_manually_drop_noncopy);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_noncopy);
        let fld = a.push(k::E_TUPLE_FIELD, 0, 0, blk, env.ty_noncopy);
        a.tb.body.litval[fld as usize] = 0;
        a.local_path(fld, m, env.ty_manually_drop_noncopy);
        a.close(fld);
        a.close(blk);
        assert_eq!(env.run(&a.finish(), &mut sc), Vec::<u16>::new());
    }

    #[test]
    fn e0515_temporaries_and_rvalue_static_promotion() {
        let env = Env::new();
        let mut sc = Scratch::default();

        // 1. Positive: `fn() -> &NonCopy { &make_noncopy() }` -> E0515.
        let mut a = Ast::new(env.fn_body, env.ty_ref_noncopy);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_ref_noncopy);
        let rf = a.push(k::E_REF, 0, 0, blk, env.ty_ref_noncopy);
        let call = a.push(k::E_CALL, 0, 0, rf, env.ty_noncopy);
        let callee = a.push(k::E_PATH, 0, 1, call, 0);
        a.tb.body.res[callee as usize] = res::def(env.fn_make_noncopy);
        a.close(call);
        a.close(rf);
        a.close(blk);
        assert_eq!(env.run(&a.finish(), &mut sc), vec![515]);

        // 2. Positive: `fn(x: i32) -> &i32 { &(x + 1) }` -> E0515.
        let mut a = Ast::new(env.fn_body, env.ty_ref_i32);
        let x = a.add_param(env.ty_i32);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_ref_i32);
        let rf = a.push(k::E_REF, 0, 0, blk, env.ty_ref_i32);
        let add = a.push(k::E_BINARY, k::B_ADD, 0, rf, env.ty_i32);
        a.local_path(add, x, env.ty_i32);
        a.push(k::E_LIT, 0, 0, add, env.ty_i32);
        a.close(add);
        a.close(rf);
        a.close(blk);
        assert_eq!(env.run(&a.finish(), &mut sc), vec![515]);

        // 3. Positive: `fn() -> &mut i32 { &mut 42 }` -> E0515 (mutable non-ZST is not promoted).
        let mut a = Ast::new(env.fn_body, env.ty_ref_mut_i32);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_ref_mut_i32);
        let rf = a.push(k::E_REF, k::F_REF_MUT, 0, blk, env.ty_ref_mut_i32);
        a.push(k::E_LIT, 0, 0, rf, env.ty_i32);
        a.close(rf);
        a.close(blk);
        assert_eq!(env.run(&a.finish(), &mut sc), vec![515]);

        // 4. Negative (promoted literal): `fn() -> &i32 { &42 }` -> ok.
        let mut a = Ast::new(env.fn_body, env.ty_ref_i32);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_ref_i32);
        let rf = a.push(k::E_REF, 0, 0, blk, env.ty_ref_i32);
        a.push(k::E_LIT, 0, 0, rf, env.ty_i32);
        a.close(rf);
        a.close(blk);
        assert_eq!(env.run(&a.finish(), &mut sc), Vec::<u16>::new());

        // 5. Negative (promoted constant arithmetic): `fn() -> &i32 { &(1 + 2) }` -> ok.
        let mut a = Ast::new(env.fn_body, env.ty_ref_i32);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_ref_i32);
        let rf = a.push(k::E_REF, 0, 0, blk, env.ty_ref_i32);
        let add = a.push(k::E_BINARY, k::B_ADD, 0, rf, env.ty_i32);
        a.push(k::E_LIT, 0, 0, add, env.ty_i32);
        a.push(k::E_LIT, 0, 0, add, env.ty_i32);
        a.close(add);
        a.close(rf);
        a.close(blk);
        assert_eq!(env.run(&a.finish(), &mut sc), Vec::<u16>::new());

        // 6. Negative (promoted empty `&[]` and `&mut []`): ok.
        let mut a = Ast::new(env.fn_body, env.ty_ref_arr_i32_0);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_ref_arr_i32_0);
        let rf = a.push(k::E_REF, 0, 0, blk, env.ty_ref_arr_i32_0);
        let arr = a.push(k::E_ARRAY, 0, 0, rf, env.ty_arr_i32_0);
        a.close(arr);
        a.close(rf);
        a.close(blk);
        assert_eq!(env.run(&a.finish(), &mut sc), Vec::<u16>::new());

        let mut a = Ast::new(env.fn_body, env.ty_ref_mut_arr_i32_0);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_ref_mut_arr_i32_0);
        let rf = a.push(k::E_REF, k::F_REF_MUT, 0, blk, env.ty_ref_mut_arr_i32_0);
        let arr = a.push(k::E_ARRAY, 0, 0, rf, env.ty_arr_i32_0);
        a.close(arr);
        a.close(rf);
        a.close(blk);
        assert_eq!(env.run(&a.finish(), &mut sc), Vec::<u16>::new());

        // 7. Negative (promoted unit variant `&None` of `Option<NonCopy>`): ok.
        let mut a = Ast::new(env.fn_body, env.ty_ref_option_noncopy);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_ref_option_noncopy);
        let rf = a.push(k::E_REF, 0, 0, blk, env.ty_ref_option_noncopy);
        let none = a.push(k::E_PATH, 0, 1, rf, env.ty_option_noncopy);
        a.tb.body.res[none as usize] = res::def(env.d_none);
        a.close(rf);
        a.close(blk);
        assert_eq!(env.run(&a.finish(), &mut sc), Vec::<u16>::new());
    }

    #[test]
    fn e0716_statement_temporaries_and_lifetime_extension() {
        let env = Env::new();
        let mut sc = Scratch::default();

        // Helper: `consume_ref(var);` as a `STMT_SEMI` inside `blk`.
        let push_use_stmt = |a: &mut Ast, blk: u32, var: u32, var_ty: u32| {
            let st = a.push(k::STMT_SEMI, 0, 0, blk, 0);
            let call = a.push(k::E_CALL, 0, 0, st, env.ty_unit);
            let callee = a.push(k::E_PATH, 0, 1, call, 0);
            a.tb.body.res[callee as usize] = res::def(env.fn_consume_ref);
            a.local_path(call, var, var_ty);
            a.close(call);
            a.close(st);
        };

        // 1. Positive (method on temp): `let s = make_noncopy().as_ref(); consume_ref(s);` -> E0716.
        let mut a = Ast::new(env.fn_body, env.ty_unit);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_unit);
        let st = a.push(k::STMT_LET, k::F_LET_INIT, 0, blk, 0);
        let pat = a.push(k::PAT_IDENT, 0, 2, st, env.ty_ref_noncopy);
        a.tb.pexp[pat as usize] = env.ty_ref_noncopy;
        a.tb.bm[pat as usize] = 0;
        let meth = a.push(k::E_METHOD, 0, 0, st, env.ty_ref_noncopy);
        a.tb.callee.insert(meth, (env.fn_as_ref, vec![]));
        let recv = a.push(k::E_CALL, 0, 0, meth, env.ty_noncopy);
        let callee = a.push(k::E_PATH, 0, 1, recv, 0);
        a.tb.body.res[callee as usize] = res::def(env.fn_make_noncopy);
        a.close(recv);
        a.tb.adj.insert(recv, vec![Adj::Borrow { mutable: false }]);
        a.push(k::PATH_SEG, 0, 3, meth, 0);
        a.close(meth);
        a.close(st);
        push_use_stmt(&mut a, blk, pat, env.ty_ref_noncopy);
        a.close(blk);
        assert_eq!(env.run(&a.finish(), &mut sc), vec![716]);

        // 2. Positive (fn call taking `&temp`): `let r = id_ref(&make_noncopy()); consume_ref(r);` -> E0716.
        let mut a = Ast::new(env.fn_body, env.ty_unit);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_unit);
        let st = a.push(k::STMT_LET, k::F_LET_INIT, 0, blk, 0);
        let pat = a.push(k::PAT_IDENT, 0, 2, st, env.ty_ref_noncopy);
        a.tb.pexp[pat as usize] = env.ty_ref_noncopy;
        a.tb.bm[pat as usize] = 0;
        let call = a.push(k::E_CALL, 0, 0, st, env.ty_ref_noncopy);
        let callee = a.push(k::E_PATH, 0, 1, call, 0);
        a.tb.body.res[callee as usize] = res::def(env.fn_id_ref);
        let rf = a.push(k::E_REF, 0, 0, call, env.ty_ref_noncopy);
        let mk = a.push(k::E_CALL, 0, 0, rf, env.ty_noncopy);
        let mk_fn = a.push(k::E_PATH, 0, 1, mk, 0);
        a.tb.body.res[mk_fn as usize] = res::def(env.fn_make_noncopy);
        a.close(mk);
        a.close(rf);
        a.close(call);
        a.close(st);
        push_use_stmt(&mut a, blk, pat, env.ty_ref_noncopy);
        a.close(blk);
        assert_eq!(env.run(&a.finish(), &mut sc), vec![716]);

        // 3. Negative (valid lifetime extension): `let r = &make_noncopy(); consume_ref(r);` -> ok.
        let mut a = Ast::new(env.fn_body, env.ty_unit);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_unit);
        let st = a.push(k::STMT_LET, k::F_LET_INIT, 0, blk, 0);
        let pat = a.push(k::PAT_IDENT, 0, 2, st, env.ty_ref_noncopy);
        a.tb.pexp[pat as usize] = env.ty_ref_noncopy;
        a.tb.bm[pat as usize] = 0;
        let rf = a.push(k::E_REF, 0, 0, st, env.ty_ref_noncopy);
        let mk = a.push(k::E_CALL, 0, 0, rf, env.ty_noncopy);
        let mk_fn = a.push(k::E_PATH, 0, 1, mk, 0);
        a.tb.body.res[mk_fn as usize] = res::def(env.fn_make_noncopy);
        a.close(mk);
        a.close(rf);
        a.close(st);
        push_use_stmt(&mut a, blk, pat, env.ty_ref_noncopy);
        a.close(blk);
        assert_eq!(env.run(&a.finish(), &mut sc), Vec::<u16>::new());

        // 4. Negative (valid tuple lifetime extension): `let r = (&make_noncopy(),); consume_ref(r);` -> ok.
        let mut a = Ast::new(env.fn_body, env.ty_unit);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_unit);
        let st = a.push(k::STMT_LET, k::F_LET_INIT, 0, blk, 0);
        let pat = a.push(k::PAT_IDENT, 0, 2, st, env.ty_tup_ref_noncopy);
        a.tb.pexp[pat as usize] = env.ty_tup_ref_noncopy;
        a.tb.bm[pat as usize] = 0;
        let tup = a.push(k::E_TUPLE, 0, 0, st, env.ty_tup_ref_noncopy);
        let rf = a.push(k::E_REF, 0, 0, tup, env.ty_ref_noncopy);
        let mk = a.push(k::E_CALL, 0, 0, rf, env.ty_noncopy);
        let mk_fn = a.push(k::E_PATH, 0, 1, mk, 0);
        a.tb.body.res[mk_fn as usize] = res::def(env.fn_make_noncopy);
        a.close(mk);
        a.close(rf);
        a.close(tup);
        a.close(st);
        push_use_stmt(&mut a, blk, pat, env.ty_tup_ref_noncopy);
        a.close(blk);
        assert_eq!(env.run(&a.finish(), &mut sc), Vec::<u16>::new());

        // 5. Negative (statement-local use): `consume_ref(make_noncopy().as_ref());` -> ok.
        let mut a = Ast::new(env.fn_body, env.ty_unit);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_unit);
        let st = a.push(k::STMT_SEMI, 0, 0, blk, 0);
        let call = a.push(k::E_CALL, 0, 0, st, env.ty_unit);
        let callee = a.push(k::E_PATH, 0, 1, call, 0);
        a.tb.body.res[callee as usize] = res::def(env.fn_consume_ref);
        let meth = a.push(k::E_METHOD, 0, 0, call, env.ty_ref_noncopy);
        a.tb.callee.insert(meth, (env.fn_as_ref, vec![]));
        let recv = a.push(k::E_CALL, 0, 0, meth, env.ty_noncopy);
        let mk_fn = a.push(k::E_PATH, 0, 1, recv, 0);
        a.tb.body.res[mk_fn as usize] = res::def(env.fn_make_noncopy);
        a.close(recv);
        a.tb.adj.insert(recv, vec![Adj::Borrow { mutable: false }]);
        a.push(k::PATH_SEG, 0, 3, meth, 0);
        a.close(meth);
        a.close(call);
        a.close(st);
        a.close(blk);
        assert_eq!(env.run(&a.finish(), &mut sc), Vec::<u16>::new());

        // 6. Negative (promoted rvalue passed through fn): `let r = id_ref(&42); consume_ref(r);` -> ok.
        let mut a = Ast::new(env.fn_body, env.ty_unit);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_unit);
        let st = a.push(k::STMT_LET, k::F_LET_INIT, 0, blk, 0);
        let pat = a.push(k::PAT_IDENT, 0, 2, st, env.ty_ref_i32);
        a.tb.pexp[pat as usize] = env.ty_ref_i32;
        a.tb.bm[pat as usize] = 0;
        let call = a.push(k::E_CALL, 0, 0, st, env.ty_ref_i32);
        let callee = a.push(k::E_PATH, 0, 1, call, 0);
        a.tb.body.res[callee as usize] = res::def(env.fn_id_ref);
        let rf = a.push(k::E_REF, 0, 0, call, env.ty_ref_i32);
        a.push(k::E_LIT, 0, 0, rf, env.ty_i32);
        a.close(rf);
        a.close(call);
        a.close(st);
        push_use_stmt(&mut a, blk, pat, env.ty_ref_i32);
        a.close(blk);
        assert_eq!(env.run(&a.finish(), &mut sc), Vec::<u16>::new());
    }

    #[test]
    fn trivial_clean_fast_path_accepts_scalars_and_rejects_borrows_or_moves() {
        let env = Env::new();
        let cx = env.cx();
        let mut sc = Scratch::default();

        // Scalar arithmetic `fn(x: i32) -> i32 { x + 1 }` hits fast path.
        let mut a = Ast::new(env.fn_body, env.ty_i32);
        let x = a.add_param(env.ty_i32);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_i32);
        let add = a.push(k::E_BINARY, k::B_ADD, 0, blk, env.ty_i32);
        a.local_path(add, x, env.ty_i32);
        a.push(k::E_LIT, 0, 0, add, env.ty_i32);
        a.close(add);
        a.close(blk);
        let tb = a.finish();
        assert!(build::is_trivial_clean(&cx, &tb, &mut sc));
        assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());

        // Single-use non-Copy wrapper `fn(x: NonCopy) -> NonCopy { x }` (loop-free, borrow-free, no projections)
        // hits the widened fast path cleanly; duplicate use `fn(x: NonCopy) { consume(x); consume(x); }` must NOT skip
        // and reports E0382.
        let mut a = Ast::new(env.fn_body, env.ty_noncopy);
        let x = a.add_param(env.ty_noncopy);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_noncopy);
        a.local_path(blk, x, env.ty_noncopy);
        a.close(blk);
        let tb = a.finish();
        assert!(build::is_trivial_clean(&cx, &tb, &mut sc));
        assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());

        let mut a = Ast::new(env.fn_body, env.ty_unit);
        let x = a.add_param(env.ty_noncopy);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_unit);
        for _ in 0..2 {
            let st = a.push(k::STMT_SEMI, 0, 0, blk, 0);
            let call = a.push(k::E_CALL, 0, 0, st, env.ty_unit);
            let callee = a.push(k::E_PATH, 0, 1, call, 0);
            a.tb.body.res[callee as usize] = res::def(env.fn_consume_ref);
            a.local_path(call, x, env.ty_noncopy);
            a.close(call);
            a.close(st);
        }
        a.close(blk);
        let tb = a.finish();
        assert!(!build::is_trivial_clean(&cx, &tb, &mut sc));
        assert_eq!(env.run(&tb, &mut sc), vec![382]);

        // Consumed non-Copy deref `fn(r: &NonCopy) -> NonCopy { *r }` must NOT skip (reports E0507), while
        // inspecting `*r` in `match *r { _ => 1 }` hits the fast path cleanly.
        let mut a = Ast::new(env.fn_body, env.ty_noncopy);
        let r = a.add_param(env.ty_ref_noncopy);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_noncopy);
        let deref = a.push(k::E_UNARY, k::U_DEREF, 0, blk, env.ty_noncopy);
        a.local_path(deref, r, env.ty_ref_noncopy);
        a.close(deref);
        a.close(blk);
        let tb = a.finish();
        assert!(!build::is_trivial_clean(&cx, &tb, &mut sc));
        assert_eq!(env.run(&tb, &mut sc), vec![507]);

        let mut a = Ast::new(env.fn_body, env.ty_i32);
        let r = a.add_param(env.ty_ref_noncopy);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_i32);
        let m = a.push(k::E_MATCH, 0, 0, blk, env.ty_i32);
        let deref = a.push(k::E_UNARY, k::U_DEREF, 0, m, env.ty_noncopy);
        a.local_path(deref, r, env.ty_ref_noncopy);
        a.close(deref);
        let arm = a.push(k::ARM, 0, 0, m, 0);
        a.push(k::PAT_WILD, 0, 0, arm, env.ty_noncopy);
        a.push(k::E_LIT, 0, 0, arm, env.ty_i32);
        a.close(arm);
        a.close(m);
        a.close(blk);
        let tb = a.finish();
        assert!(build::is_trivial_clean(&cx, &tb, &mut sc));
        assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());

        // Body with `&x` escaping into `ret` must NOT skip full check.
        let mut a = Ast::new(env.fn_body, env.ty_ref_i32);
        let x = a.add_param(env.ty_i32);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_ref_i32);
        let rf = a.push(k::E_REF, 0, 0, blk, env.ty_ref_i32);
        a.local_path(rf, x, env.ty_i32);
        a.close(rf);
        a.close(blk);
        assert!(!build::is_trivial_clean(&cx, &a.finish(), &mut sc));

        // Body with non-escaping shared `&x` in a `()` fn (`fn(x: i32) { consume(&x); }`) and builtin
        // `Copy` array index `fn(arr: [i32; 2]) -> i32 { arr[0] }` hit the widened fast path cleanly.
        let mut a = Ast::new(env.fn_body, env.ty_unit);
        let x = a.add_param(env.ty_i32);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_unit);
        let st = a.push(k::STMT_SEMI, 0, 0, blk, 0);
        let call = a.push(k::E_CALL, 0, 0, st, env.ty_unit);
        let callee = a.push(k::E_PATH, 0, 1, call, 0);
        a.tb.body.res[callee as usize] = res::def(env.fn_consume_ref);
        let rf = a.push(k::E_REF, 0, 0, call, env.ty_ref_i32);
        a.local_path(rf, x, env.ty_i32);
        a.close(rf);
        a.close(call);
        a.close(st);
        a.close(blk);
        let tb = a.finish();
        assert!(build::is_trivial_clean(&cx, &tb, &mut sc));
        assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());

        let mut a = Ast::new(env.fn_body, env.ty_i32);
        let arr = a.add_param(env.ty_arr_i32_2);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_i32);
        let idx = a.push(k::E_INDEX, 0, 0, blk, env.ty_i32);
        a.local_path(idx, arr, env.ty_arr_i32_2);
        a.push(k::E_LIT, 0, 0, idx, env.ty_usize);
        a.close(idx);
        a.close(blk);
        let tb = a.finish();
        assert!(build::is_trivial_clean(&cx, &tb, &mut sc));
        assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());

        // Body with `let r = &x;` binding a reference must NOT skip full check.
        let mut a = Ast::new(env.fn_body, env.ty_unit);
        let x = a.add_param(env.ty_i32);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_unit);
        let st = a.push(k::STMT_LET, k::F_LET_INIT, 0, blk, 0);
        let r = a.push(k::PAT_IDENT, 0, 2, st, env.ty_ref_i32);
        a.tb.pexp[r as usize] = env.ty_ref_i32;
        a.tb.bm[r as usize] = 0;
        let rf = a.push(k::E_REF, 0, 0, st, env.ty_ref_i32);
        a.local_path(rf, x, env.ty_i32);
        a.close(rf);
        a.close(st);
        a.close(blk);
        assert!(!build::is_trivial_clean(&cx, &a.finish(), &mut sc));

        // Scalar assignment to a `mut` local (`fn(mut x: i32) -> i32 { x = 1; x }`) hits fast path,
        // while assignment to an immutable local (`fn(x: i32) { x = 1; }`) must NOT skip (reports E0384).
        let mut a = Ast::new(env.fn_body, env.ty_i32);
        let ps = a.push(k::PARAMS, 0, 0, 0, 0);
        let p = a.push(k::PARAM, 0, 0, ps, 0);
        let x = a.push(k::PAT_IDENT, k::F_PAT_MUT, 1, p, env.ty_i32);
        a.tb.pexp[x as usize] = env.ty_i32;
        a.tb.bm[x as usize] = 0;
        a.close(p);
        a.close(ps);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_i32);
        let st = a.push(k::STMT_SEMI, 0, 0, blk, 0);
        let asn = a.push(k::E_ASSIGN, 0, 0, st, env.ty_unit);
        a.local_path(asn, x, env.ty_i32);
        a.push(k::E_LIT, 0, 0, asn, env.ty_i32);
        a.close(asn);
        a.close(st);
        a.local_path(blk, x, env.ty_i32);
        a.close(blk);
        let tb = a.finish();
        assert!(build::is_trivial_clean(&cx, &tb, &mut sc));
        assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());

        let mut a = Ast::new(env.fn_body, env.ty_unit);
        let x = a.add_param(env.ty_i32);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_unit);
        let st = a.push(k::STMT_SEMI, 0, 0, blk, 0);
        let asn = a.push(k::E_ASSIGN, 0, 0, st, env.ty_unit);
        a.local_path(asn, x, env.ty_i32);
        a.push(k::E_LIT, 0, 0, asn, env.ty_i32);
        a.close(asn);
        a.close(st);
        a.close(blk);
        let tb = a.finish();
        assert!(!build::is_trivial_clean(&cx, &tb, &mut sc));
        assert_eq!(env.run(&tb, &mut sc), vec![384]);

        // Copy `&i32` deref `fn(r: &i32) -> i32 { *r }` and non-loan `&self` method `fn(r: &i32) -> usize { r.len() }`
        // hit the widened fast path cleanly.
        let mut a = Ast::new(env.fn_body, env.ty_i32);
        let r = a.add_param(env.ty_ref_i32);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_i32);
        let deref = a.push(k::E_UNARY, k::U_DEREF, 0, blk, env.ty_i32);
        a.local_path(deref, r, env.ty_ref_i32);
        a.close(deref);
        a.close(blk);
        let tb = a.finish();
        assert!(build::is_trivial_clean(&cx, &tb, &mut sc));
        assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());

        let mut a = Ast::new(env.fn_body, env.ty_usize);
        let r = a.add_param(env.ty_ref_i32);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_usize);
        let meth = a.push(k::E_METHOD, 0, 0, blk, env.ty_usize);
        a.tb.callee.insert(meth, (env.fn_len, vec![]));
        let recv = a.local_path(meth, r, env.ty_ref_i32);
        a.tb.adj.insert(recv, vec![Adj::Borrow { mutable: false }]);
        a.push(k::PATH_SEG, 0, 3, meth, 0);
        a.close(meth);
        a.close(blk);
        let tb = a.finish();
        assert!(build::is_trivial_clean(&cx, &tb, &mut sc));
        assert_eq!(env.run(&tb, &mut sc), Vec::<u16>::new());
    }

    #[test]
    fn e0505_move_while_borrowed_and_valid_nll_cases() {
        let env = Env::new();
        let mut sc = Scratch::default();

        let push_call_var = |a: &mut Ast, blk: u32, var: u32, var_ty: u32| {
            let st = a.push(k::STMT_SEMI, 0, 0, blk, 0);
            let call = a.push(k::E_CALL, 0, 0, st, env.ty_unit);
            let callee = a.push(k::E_PATH, 0, 1, call, 0);
            a.tb.body.res[callee as usize] = res::def(env.fn_consume_ref);
            a.local_path(call, var, var_ty);
            a.close(call);
            a.close(st);
        };

        // 1. Positive: `fn(x: NonCopy) { let r = &x; consume(x); consume(r); }` -> E0505.
        let mut a = Ast::new(env.fn_body, env.ty_unit);
        let x = a.add_param(env.ty_noncopy);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_unit);
        let st = a.push(k::STMT_LET, k::F_LET_INIT, 0, blk, 0);
        let r = a.push(k::PAT_IDENT, 0, 2, st, env.ty_ref_noncopy);
        a.tb.pexp[r as usize] = env.ty_ref_noncopy;
        a.tb.bm[r as usize] = 0;
        let rf = a.push(k::E_REF, 0, 0, st, env.ty_ref_noncopy);
        a.local_path(rf, x, env.ty_noncopy);
        a.close(rf);
        a.close(st);
        push_call_var(&mut a, blk, x, env.ty_noncopy);
        push_call_var(&mut a, blk, r, env.ty_ref_noncopy);
        a.close(blk);
        assert_eq!(env.run(&a.finish(), &mut sc), vec![505]);

        // 2. Positive (whole move while field borrowed): `let r = &p.0; consume(p); consume(r);` -> E0505.
        let mut a = Ast::new(env.fn_body, env.ty_unit);
        let p = a.add_param(env.ty_pair_noncopy);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_unit);
        let st = a.push(k::STMT_LET, k::F_LET_INIT, 0, blk, 0);
        let r = a.push(k::PAT_IDENT, 0, 2, st, env.ty_ref_noncopy);
        a.tb.pexp[r as usize] = env.ty_ref_noncopy;
        a.tb.bm[r as usize] = 0;
        let rf = a.push(k::E_REF, 0, 0, st, env.ty_ref_noncopy);
        let f0 = a.push(k::E_TUPLE_FIELD, 0, 0, rf, env.ty_noncopy);
        a.tb.body.litval[f0 as usize] = 0;
        a.local_path(f0, p, env.ty_pair_noncopy);
        a.close(f0);
        a.close(rf);
        a.close(st);
        push_call_var(&mut a, blk, p, env.ty_pair_noncopy);
        push_call_var(&mut a, blk, r, env.ty_ref_noncopy);
        a.close(blk);
        assert_eq!(env.run(&a.finish(), &mut sc), vec![505]);

        // 3. Negative (NLL last use before move): `let r = &x; consume(r); consume(x);` -> ok.
        let mut a = Ast::new(env.fn_body, env.ty_unit);
        let x = a.add_param(env.ty_noncopy);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_unit);
        let st = a.push(k::STMT_LET, k::F_LET_INIT, 0, blk, 0);
        let r = a.push(k::PAT_IDENT, 0, 2, st, env.ty_ref_noncopy);
        a.tb.pexp[r as usize] = env.ty_ref_noncopy;
        a.tb.bm[r as usize] = 0;
        let rf = a.push(k::E_REF, 0, 0, st, env.ty_ref_noncopy);
        a.local_path(rf, x, env.ty_noncopy);
        a.close(rf);
        a.close(st);
        push_call_var(&mut a, blk, r, env.ty_ref_noncopy);
        push_call_var(&mut a, blk, x, env.ty_noncopy);
        a.close(blk);
        assert_eq!(env.run(&a.finish(), &mut sc), Vec::<u16>::new());

        // 4. Negative (disjoint field move): `let r = &p.0; consume(p.1); consume(r);` -> ok.
        let mut a = Ast::new(env.fn_body, env.ty_unit);
        let p = a.add_param(env.ty_pair_noncopy);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_unit);
        let st = a.push(k::STMT_LET, k::F_LET_INIT, 0, blk, 0);
        let r = a.push(k::PAT_IDENT, 0, 2, st, env.ty_ref_noncopy);
        a.tb.pexp[r as usize] = env.ty_ref_noncopy;
        a.tb.bm[r as usize] = 0;
        let rf = a.push(k::E_REF, 0, 0, st, env.ty_ref_noncopy);
        let f0 = a.push(k::E_TUPLE_FIELD, 0, 0, rf, env.ty_noncopy);
        a.tb.body.litval[f0 as usize] = 0;
        a.local_path(f0, p, env.ty_pair_noncopy);
        a.close(f0);
        a.close(rf);
        a.close(st);
        let mv_st = a.push(k::STMT_SEMI, 0, 0, blk, 0);
        let call = a.push(k::E_CALL, 0, 0, mv_st, env.ty_unit);
        let callee = a.push(k::E_PATH, 0, 1, call, 0);
        a.tb.body.res[callee as usize] = res::def(env.fn_consume_ref);
        let f1 = a.push(k::E_TUPLE_FIELD, 0, 0, call, env.ty_noncopy);
        a.tb.body.litval[f1 as usize] = 1;
        a.local_path(f1, p, env.ty_pair_noncopy);
        a.close(f1);
        a.close(call);
        a.close(mv_st);
        push_call_var(&mut a, blk, r, env.ty_ref_noncopy);
        a.close(blk);
        assert_eq!(env.run(&a.finish(), &mut sc), Vec::<u16>::new());
    }

    #[test]
    fn e0507_move_behind_ref_and_exemptions() {
        let env = Env::new();
        let mut sc = Scratch::default();

        // 1. Positive (`&NonCopy`): `fn(r: &NonCopy) -> NonCopy { *r }` -> E0507.
        let mut a = Ast::new(env.fn_body, env.ty_noncopy);
        let r = a.add_param(env.ty_ref_noncopy);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_noncopy);
        let deref = a.push(k::E_UNARY, k::U_DEREF, 0, blk, env.ty_noncopy);
        a.local_path(deref, r, env.ty_ref_noncopy);
        a.close(deref);
        a.close(blk);
        assert_eq!(env.run(&a.finish(), &mut sc), vec![507]);

        // 2. Positive (`&mut NonCopy`): `fn(r: &mut NonCopy) -> NonCopy { *r }` -> E0507.
        let mut a = Ast::new(env.fn_body, env.ty_noncopy);
        let r = a.add_param(env.ty_ref_mut_noncopy);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_noncopy);
        let deref = a.push(k::E_UNARY, k::U_DEREF, 0, blk, env.ty_noncopy);
        a.local_path(deref, r, env.ty_ref_mut_noncopy);
        a.close(deref);
        a.close(blk);
        assert_eq!(env.run(&a.finish(), &mut sc), vec![507]);

        // 3. Positive (field behind `&`): `fn(r: &(NonCopy, NonCopy)) -> NonCopy { (*r).0 }` -> E0507.
        let mut a = Ast::new(env.fn_body, env.ty_noncopy);
        let r = a.add_param(env.ty_ref_pair_noncopy);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_noncopy);
        let fld = a.push(k::E_TUPLE_FIELD, 0, 0, blk, env.ty_noncopy);
        a.tb.body.litval[fld as usize] = 0;
        let deref = a.push(k::E_UNARY, k::U_DEREF, 0, fld, env.ty_pair_noncopy);
        a.local_path(deref, r, env.ty_ref_pair_noncopy);
        a.close(deref);
        a.close(fld);
        a.close(blk);
        assert_eq!(env.run(&a.finish(), &mut sc), vec![507]);

        // 4. Positive (overloaded `Deref`): `fn(g: DerefWrap) -> NonCopy { *g }` -> E0507.
        let mut a = Ast::new(env.fn_body, env.ty_noncopy);
        let g = a.add_param(env.ty_deref_wrap);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_noncopy);
        let deref = a.push(k::E_UNARY, k::U_DEREF, 0, blk, env.ty_noncopy);
        a.local_path(deref, g, env.ty_deref_wrap);
        a.close(deref);
        a.close(blk);
        assert_eq!(env.run(&a.finish(), &mut sc), vec![507]);

        // 5. Positive (`&&mut i32` moving non-Copy `&mut i32`): `fn(r: &&mut i32) -> &mut i32 { *r }` -> E0507.
        let mut a = Ast::new(env.fn_body, env.ty_ref_mut_i32);
        let r = a.add_param(env.ty_ref_ref_mut_i32);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_ref_mut_i32);
        let deref = a.push(k::E_UNARY, k::U_DEREF, 0, blk, env.ty_ref_mut_i32);
        a.local_path(deref, r, env.ty_ref_ref_mut_i32);
        a.close(deref);
        a.close(blk);
        assert_eq!(env.run(&a.finish(), &mut sc), vec![507]);

        // 6. Negative (reborrow): `fn(r: &NonCopy) -> &NonCopy { &*r }` -> ok.
        let mut a = Ast::new(env.fn_body, env.ty_ref_noncopy);
        let r = a.add_param(env.ty_ref_noncopy);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_ref_noncopy);
        let rf = a.push(k::E_REF, 0, 0, blk, env.ty_ref_noncopy);
        let deref = a.push(k::E_UNARY, k::U_DEREF, 0, rf, env.ty_noncopy);
        a.local_path(deref, r, env.ty_ref_noncopy);
        a.close(deref);
        a.close(rf);
        a.close(blk);
        assert_eq!(env.run(&a.finish(), &mut sc), Vec::<u16>::new());

        // 7. Negative (raw pointer): `fn(p: *const NonCopy) -> NonCopy { *p }` -> ok.
        let mut a = Ast::new(env.fn_body, env.ty_noncopy);
        let p = a.add_param(env.ty_raw_noncopy);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_noncopy);
        let deref = a.push(k::E_UNARY, k::U_DEREF, 0, blk, env.ty_noncopy);
        a.local_path(deref, p, env.ty_raw_noncopy);
        a.close(deref);
        a.close(blk);
        assert_eq!(env.run(&a.finish(), &mut sc), Vec::<u16>::new());

        // 8. Negative (match ergonomics / default binding mode by-ref): `fn(r: &(NonCopy, NonCopy)) { let (a, _) = r; }` -> ok.
        let mut a = Ast::new(env.fn_body, env.ty_unit);
        let r = a.add_param(env.ty_ref_pair_noncopy);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_unit);
        let st = a.push(k::STMT_LET, k::F_LET_INIT, 0, blk, 0);
        let pt = a.push(k::PAT_TUPLE, 0, 0, st, env.ty_pair_noncopy);
        a.tb.padj.insert(pt, 1);
        a.tb.pexp[pt as usize] = env.ty_pair_noncopy;
        let pa = a.push(k::PAT_IDENT, 0, 2, pt, env.ty_ref_noncopy);
        a.tb.pexp[pa as usize] = env.ty_noncopy;
        a.tb.bm[pa as usize] = 1;
        a.push(k::PAT_WILD, 0, 0, pt, env.ty_noncopy);
        a.close(pt);
        a.local_path(st, r, env.ty_ref_pair_noncopy);
        a.close(st);
        a.close(blk);
        assert_eq!(env.run(&a.finish(), &mut sc), Vec::<u16>::new());
    }

    #[test]
    fn inline_asm_inout_and_out_blocks_borrowck_clean() {
        let env = Env::new();
        let mut sc = Scratch::default();

        // 1. `inout(reg) x` expansion:
        //    `fn(mut x: i32) -> i32 { { let _ = (&x,); x = 0; } x }` -> 0 errors (no false E0506).
        let mut a = Ast::new(env.fn_body, env.ty_i32);
        let ps = a.push(k::PARAMS, 0, 0, 0, 0);
        let p = a.push(k::PARAM, 0, 0, ps, 0);
        let x = a.push(k::PAT_IDENT, k::F_PAT_MUT, 1, p, env.ty_i32);
        a.tb.pexp[x as usize] = env.ty_i32;
        a.tb.bm[x as usize] = 0;
        a.close(p);
        a.close(ps);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_i32);
        let asm_blk = a.push(k::E_BLOCK, 0, 0, blk, env.ty_unit);
        // `let _ = (&x,);`
        let st_in = a.push(k::STMT_LET, k::F_LET_INIT, 0, asm_blk, 0);
        a.push(k::PAT_WILD, 0, 0, st_in, env.ty_ref_i32);
        let tup = a.push(k::E_TUPLE, 0, 0, st_in, env.ty_ref_i32);
        let rf = a.push(k::E_REF, 0, 0, tup, env.ty_ref_i32);
        a.local_path(rf, x, env.ty_i32);
        a.close(rf);
        a.close(tup);
        a.close(st_in);
        // `x = 0;`
        let st_out = a.push(k::STMT_SEMI, 0, 0, asm_blk, 0);
        let asn = a.push(k::E_ASSIGN, 0, 0, st_out, env.ty_unit);
        a.local_path(asn, x, env.ty_i32);
        a.push(k::E_LIT, 0, 0, asn, env.ty_i32);
        a.close(asn);
        a.close(st_out);
        a.close(asm_blk);
        // tail `x`
        a.local_path(blk, x, env.ty_i32);
        a.close(blk);
        assert_eq!(env.run(&a.finish(), &mut sc), Vec::<u16>::new());

        // 2. `out(reg) y` expansion on uninitialized immutable binding:
        //    `fn() -> i32 { let y: i32; { y = 0; } y }` -> 0 errors (no false E0381 / E0384).
        let mut a = Ast::new(env.fn_body, env.ty_i32);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_i32);
        let st_decl = a.push(k::STMT_LET, 0, 0, blk, 0);
        let y = a.push(k::PAT_IDENT, 0, 2, st_decl, env.ty_i32);
        a.tb.pexp[y as usize] = env.ty_i32;
        a.tb.bm[y as usize] = 0;
        a.close(st_decl);
        let asm_blk = a.push(k::E_BLOCK, 0, 0, blk, env.ty_unit);
        let st_out = a.push(k::STMT_SEMI, 0, 0, asm_blk, 0);
        let asn = a.push(k::E_ASSIGN, 0, 0, st_out, env.ty_unit);
        a.local_path(asn, y, env.ty_i32);
        a.push(k::E_LIT, 0, 0, asn, env.ty_i32);
        a.close(asn);
        a.close(st_out);
        a.close(asm_blk);
        a.local_path(blk, y, env.ty_i32);
        a.close(blk);
        assert_eq!(env.run(&a.finish(), &mut sc), Vec::<u16>::new());
    }

    #[test]
    fn e0515_e0716_array_unsize_and_promotion_fixes() {
        let env = Env::new();
        let mut sc = Scratch::default();

        // 1. Negative (array-ref method receiver `[Deref, Unsize, Borrow]`):
        //    `fn(a: &[i32; 2]) -> &[i32] { a.as_ref() }` -> ok (no false E0515).
        let mut a = Ast::new(env.fn_body, env.ty_ref_slice_i32);
        let arr_ref = a.add_param(env.ty_ref_arr_i32_2);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_ref_slice_i32);
        let meth = a.push(k::E_METHOD, 0, 0, blk, env.ty_ref_slice_i32);
        a.tb.callee.insert(meth, (env.fn_as_ref, vec![]));
        let recv = a.local_path(meth, arr_ref, env.ty_ref_arr_i32_2);
        a.tb.adj.insert(
            recv,
            vec![Adj::Deref { overloaded: false }, Adj::Unsize, Adj::Borrow { mutable: false }],
        );
        a.push(k::PATH_SEG, 0, 3, meth, 0);
        a.close(meth);
        a.close(blk);
        assert_eq!(env.run(&a.finish(), &mut sc), Vec::<u16>::new());

        // 2. Negative (local array method receiver `[Unsize, Borrow]` in `let`):
        //    `fn(arr: [i32; 2]) { let s = arr.as_ref(); consume_ref(s); }` -> ok (no false E0716).
        let mut a = Ast::new(env.fn_body, env.ty_unit);
        let arr = a.add_param(env.ty_arr_i32_2);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_unit);
        let st = a.push(k::STMT_LET, k::F_LET_INIT, 0, blk, 0);
        let s = a.push(k::PAT_IDENT, 0, 2, st, env.ty_ref_slice_i32);
        a.tb.pexp[s as usize] = env.ty_ref_slice_i32;
        a.tb.bm[s as usize] = 0;
        let meth = a.push(k::E_METHOD, 0, 0, st, env.ty_ref_slice_i32);
        a.tb.callee.insert(meth, (env.fn_as_ref, vec![]));
        let recv = a.local_path(meth, arr, env.ty_arr_i32_2);
        a.tb.adj.insert(recv, vec![Adj::Unsize, Adj::Borrow { mutable: false }]);
        a.push(k::PATH_SEG, 0, 3, meth, 0);
        a.close(meth);
        a.close(st);
        let use_st = a.push(k::STMT_SEMI, 0, 0, blk, 0);
        let call = a.push(k::E_CALL, 0, 0, use_st, env.ty_unit);
        let callee = a.push(k::E_PATH, 0, 1, call, 0);
        a.tb.body.res[callee as usize] = res::def(env.fn_consume_ref);
        a.local_path(call, s, env.ty_ref_slice_i32);
        a.close(call);
        a.close(use_st);
        a.close(blk);
        assert_eq!(env.run(&a.finish(), &mut sc), Vec::<u16>::new());

        // 3. Positive (returning slice borrowed from owned local array):
        //    `fn(arr: [i32; 2]) -> &[i32] { arr.as_ref() }` -> E0515.
        let mut a = Ast::new(env.fn_body, env.ty_ref_slice_i32);
        let arr = a.add_param(env.ty_arr_i32_2);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_ref_slice_i32);
        let meth = a.push(k::E_METHOD, 0, 0, blk, env.ty_ref_slice_i32);
        a.tb.callee.insert(meth, (env.fn_as_ref, vec![]));
        let recv = a.local_path(meth, arr, env.ty_arr_i32_2);
        a.tb.adj.insert(recv, vec![Adj::Unsize, Adj::Borrow { mutable: false }]);
        a.push(k::PATH_SEG, 0, 3, meth, 0);
        a.close(meth);
        a.close(blk);
        assert_eq!(env.run(&a.finish(), &mut sc), vec![515]);

        // 4. Negative (promoted array referencing static): `fn() -> &[&i32] { &[&STATIC] }` -> ok.
        let mut a = Ast::new(env.fn_body, env.ty_ref_slice_i32);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_ref_slice_i32);
        let rf = a.push(k::E_REF, 0, 0, blk, env.ty_ref_slice_i32);
        let arr = a.push(k::E_ARRAY, 0, 0, rf, env.ty_arr_i32_2);
        let rf_st = a.push(k::E_REF, 0, 0, arr, env.ty_ref_i32);
        let st_path = a.push(k::E_PATH, 0, 1, rf_st, env.ty_i32);
        a.tb.body.res[st_path as usize] = res::def(env.d_static);
        a.close(rf_st);
        a.close(arr);
        a.close(rf);
        a.close(blk);
        assert_eq!(env.run(&a.finish(), &mut sc), Vec::<u16>::new());

        // 5. Negative (promoted constant block `&{ 42 }`) vs Positive (`&{ let x = 42; x }`):
        let mut a = Ast::new(env.fn_body, env.ty_ref_i32);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_ref_i32);
        let rf = a.push(k::E_REF, 0, 0, blk, env.ty_ref_i32);
        let inner = a.push(k::E_BLOCK, 0, 0, rf, env.ty_i32);
        a.push(k::E_LIT, 0, 0, inner, env.ty_i32);
        a.close(inner);
        a.close(rf);
        a.close(blk);
        assert_eq!(env.run(&a.finish(), &mut sc), Vec::<u16>::new());

        let mut a = Ast::new(env.fn_body, env.ty_ref_i32);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_ref_i32);
        let rf = a.push(k::E_REF, 0, 0, blk, env.ty_ref_i32);
        let inner = a.push(k::E_BLOCK, 0, 0, rf, env.ty_i32);
        let st = a.push(k::STMT_LET, k::F_LET_INIT, 0, inner, 0);
        let x = a.push(k::PAT_IDENT, 0, 2, st, env.ty_i32);
        a.tb.pexp[x as usize] = env.ty_i32;
        a.tb.bm[x as usize] = 0;
        a.push(k::E_LIT, 0, 0, st, env.ty_i32);
        a.close(st);
        a.local_path(inner, x, env.ty_i32);
        a.close(inner);
        a.close(rf);
        a.close(blk);
        assert_eq!(env.run(&a.finish(), &mut sc), vec![515]);

        // 6. Negative (promoted non-capturing closure `&|| {}`): ok.
        let mut a = Ast::new(env.fn_body, env.ty_ref_i32);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_ref_i32);
        let rf = a.push(k::E_REF, 0, 0, blk, env.ty_ref_i32);
        a.push(k::E_CLOSURE, 0, 0, rf, env.ty_unit);
        a.close(rf);
        a.close(blk);
        assert_eq!(env.run(&a.finish(), &mut sc), Vec::<u16>::new());

        // 7. Negative (mutable local array method receiver `[Deref(false), Unsize, Borrow(true)]`, e.g. `fds.as_mut_ptr()`):
        //    `fn(mut fds: [i32; 2]) { let s = fds.as_ref(); consume_ref(s); }` -> ok (no false E0596/E0716).
        let mut a = Ast::new(env.fn_body, env.ty_unit);
        let ps = a.push(k::PARAMS, 0, 0, 0, 0);
        let p = a.push(k::PARAM, 0, 0, ps, 0);
        let fds = a.push(k::PAT_IDENT, k::F_PAT_MUT, 1, p, env.ty_arr_i32_2);
        a.tb.pexp[fds as usize] = env.ty_arr_i32_2;
        a.tb.bm[fds as usize] = 0;
        a.close(p);
        a.close(ps);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_unit);
        let st = a.push(k::STMT_LET, k::F_LET_INIT, 0, blk, 0);
        let s = a.push(k::PAT_IDENT, 0, 2, st, env.ty_ref_slice_i32);
        a.tb.pexp[s as usize] = env.ty_ref_slice_i32;
        a.tb.bm[s as usize] = 0;
        let meth = a.push(k::E_METHOD, 0, 0, st, env.ty_ref_slice_i32);
        a.tb.callee.insert(meth, (env.fn_as_ref, vec![]));
        let recv = a.local_path(meth, fds, env.ty_arr_i32_2);
        a.tb.adj.insert(
            recv,
            vec![Adj::Deref { overloaded: false }, Adj::Unsize, Adj::Borrow { mutable: true }],
        );
        a.push(k::PATH_SEG, 0, 3, meth, 0);
        a.close(meth);
        a.close(st);
        let use_st = a.push(k::STMT_SEMI, 0, 0, blk, 0);
        let call = a.push(k::E_CALL, 0, 0, use_st, env.ty_unit);
        let callee = a.push(k::E_PATH, 0, 1, call, 0);
        a.tb.body.res[callee as usize] = res::def(env.fn_consume_ref);
        a.local_path(call, s, env.ty_ref_slice_i32);
        a.close(call);
        a.close(use_st);
        a.close(blk);
        assert_eq!(env.run(&a.finish(), &mut sc), Vec::<u16>::new());

        // 8. Negative (promoted mutable empty slice index `&mut [][..]`, e.g. `default_read_vectored`):
        //    `fn() { let buf = id_ref(&mut [][..]); consume_ref(buf); }` -> ok (no false E0716).
        let mut a = Ast::new(env.fn_body, env.ty_unit);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_unit);
        let st = a.push(k::STMT_LET, k::F_LET_INIT, 0, blk, 0);
        let buf = a.push(k::PAT_IDENT, 0, 2, st, env.ty_ref_slice_i32);
        a.tb.pexp[buf as usize] = env.ty_ref_slice_i32;
        a.tb.bm[buf as usize] = 0;
        let call = a.push(k::E_CALL, 0, 0, st, env.ty_ref_slice_i32);
        let callee = a.push(k::E_PATH, 0, 1, call, 0);
        a.tb.body.res[callee as usize] = res::def(env.fn_id_ref);
        let rf = a.push(k::E_REF, k::F_REF_MUT, 0, call, env.ty_ref_slice_i32);
        let idx = a.push(k::E_INDEX, 0, 0, rf, env.ty_ref_slice_i32);
        let arr = a.push(k::E_ARRAY, 0, 0, idx, env.ty_arr_i32_0);
        a.close(arr);
        a.push(k::E_RANGE, 0, 0, idx, env.ty_unit);
        a.close(idx);
        a.close(rf);
        a.close(call);
        a.close(st);
        let use_st = a.push(k::STMT_SEMI, 0, 0, blk, 0);
        let call2 = a.push(k::E_CALL, 0, 0, use_st, env.ty_unit);
        let callee2 = a.push(k::E_PATH, 0, 1, call2, 0);
        a.tb.body.res[callee2 as usize] = res::def(env.fn_consume_ref);
        a.local_path(call2, buf, env.ty_ref_slice_i32);
        a.close(call2);
        a.close(use_st);
        a.close(blk);
        assert_eq!(env.run(&a.finish(), &mut sc), Vec::<u16>::new());
    }

    #[test]
    fn e0716_let_extension_deref_index_if_match_and_super_let() {
        let env = Env::new();
        let mut sc = Scratch::default();

        let push_use_stmt = |a: &mut Ast, blk: u32, var: u32, var_ty: u32| {
            let st = a.push(k::STMT_SEMI, 0, 0, blk, 0);
            let call = a.push(k::E_CALL, 0, 0, st, env.ty_unit);
            let callee = a.push(k::E_PATH, 0, 1, call, 0);
            a.tb.body.res[callee as usize] = res::def(env.fn_consume_ref);
            a.local_path(call, var, var_ty);
            a.close(call);
            a.close(st);
        };

        // 1. Negative (overloaded deref under `&` in `let`): `let r = &*make_deref(); consume_ref(r);` -> ok.
        let mut a = Ast::new(env.fn_body, env.ty_unit);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_unit);
        let st = a.push(k::STMT_LET, k::F_LET_INIT, 0, blk, 0);
        let r = a.push(k::PAT_IDENT, 0, 2, st, env.ty_ref_noncopy);
        a.tb.pexp[r as usize] = env.ty_ref_noncopy;
        a.tb.bm[r as usize] = 0;
        let rf = a.push(k::E_REF, 0, 0, st, env.ty_ref_noncopy);
        let deref = a.push(k::E_UNARY, k::U_DEREF, 0, rf, env.ty_noncopy);
        let mk = a.push(k::E_CALL, 0, 0, deref, env.ty_deref_wrap);
        let mk_fn = a.push(k::E_PATH, 0, 1, mk, 0);
        a.tb.body.res[mk_fn as usize] = res::def(env.fn_make_noncopy);
        a.close(mk);
        a.close(deref);
        a.close(rf);
        a.close(st);
        push_use_stmt(&mut a, blk, r, env.ty_ref_noncopy);
        a.close(blk);
        assert_eq!(env.run(&a.finish(), &mut sc), Vec::<u16>::new());

        // 2. Negative (overloaded index under `&` in `let`): `let r = &make_deref()[0]; consume_ref(r);` -> ok.
        let mut a = Ast::new(env.fn_body, env.ty_unit);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_unit);
        let st = a.push(k::STMT_LET, k::F_LET_INIT, 0, blk, 0);
        let r = a.push(k::PAT_IDENT, 0, 2, st, env.ty_ref_noncopy);
        a.tb.pexp[r as usize] = env.ty_ref_noncopy;
        a.tb.bm[r as usize] = 0;
        let rf = a.push(k::E_REF, 0, 0, st, env.ty_ref_noncopy);
        let idx = a.push(k::E_INDEX, 0, 0, rf, env.ty_noncopy);
        let mk = a.push(k::E_CALL, 0, 0, idx, env.ty_deref_wrap);
        let mk_fn = a.push(k::E_PATH, 0, 1, mk, 0);
        a.tb.body.res[mk_fn as usize] = res::def(env.fn_make_noncopy);
        a.close(mk);
        a.push(k::E_LIT, 0, 0, idx, env.ty_usize);
        a.close(idx);
        a.close(rf);
        a.close(st);
        push_use_stmt(&mut a, blk, r, env.ty_ref_noncopy);
        a.close(blk);
        assert_eq!(env.run(&a.finish(), &mut sc), Vec::<u16>::new());

        // 3. Negative (`if` branches in `let`): `let r = if c { &make_noncopy() } else { &make_noncopy() };` -> ok.
        let mut a = Ast::new(env.fn_body, env.ty_unit);
        let c = a.add_param(env.ty_bool);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_unit);
        let st = a.push(k::STMT_LET, k::F_LET_INIT, 0, blk, 0);
        let r = a.push(k::PAT_IDENT, 0, 2, st, env.ty_ref_noncopy);
        a.tb.pexp[r as usize] = env.ty_ref_noncopy;
        a.tb.bm[r as usize] = 0;
        let eif = a.push(k::E_IF, k::F_HAS_ELSE, 0, st, env.ty_ref_noncopy);
        a.local_path(eif, c, env.ty_bool);
        for _ in 0..2 {
            let b = a.push(k::E_BLOCK, 0, 0, eif, env.ty_ref_noncopy);
            let rf = a.push(k::E_REF, 0, 0, b, env.ty_ref_noncopy);
            let mk = a.push(k::E_CALL, 0, 0, rf, env.ty_noncopy);
            let mk_fn = a.push(k::E_PATH, 0, 1, mk, 0);
            a.tb.body.res[mk_fn as usize] = res::def(env.fn_make_noncopy);
            a.close(mk);
            a.close(rf);
            a.close(b);
        }
        a.close(eif);
        a.close(st);
        push_use_stmt(&mut a, blk, r, env.ty_ref_noncopy);
        a.close(blk);
        assert_eq!(env.run(&a.finish(), &mut sc), Vec::<u16>::new());

        // 4. Negative (`match` arm in `let`): `let r = match x { _ => &make_noncopy() }; consume_ref(r);` -> ok.
        let mut a = Ast::new(env.fn_body, env.ty_unit);
        let x = a.add_param(env.ty_i32);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_unit);
        let st = a.push(k::STMT_LET, k::F_LET_INIT, 0, blk, 0);
        let r = a.push(k::PAT_IDENT, 0, 2, st, env.ty_ref_noncopy);
        a.tb.pexp[r as usize] = env.ty_ref_noncopy;
        a.tb.bm[r as usize] = 0;
        let m = a.push(k::E_MATCH, 0, 0, st, env.ty_ref_noncopy);
        a.local_path(m, x, env.ty_i32);
        let arm = a.push(k::ARM, 0, 0, m, 0);
        a.push(k::PAT_WILD, 0, 0, arm, env.ty_i32);
        let rf = a.push(k::E_REF, 0, 0, arm, env.ty_ref_noncopy);
        let mk = a.push(k::E_CALL, 0, 0, rf, env.ty_noncopy);
        let mk_fn = a.push(k::E_PATH, 0, 1, mk, 0);
        a.tb.body.res[mk_fn as usize] = res::def(env.fn_make_noncopy);
        a.close(mk);
        a.close(rf);
        a.close(arm);
        a.close(m);
        a.close(st);
        push_use_stmt(&mut a, blk, r, env.ty_ref_noncopy);
        a.close(blk);
        assert_eq!(env.run(&a.finish(), &mut sc), Vec::<u16>::new());

        // 5. Negative (`super let` inside block, e.g. `pin!`):
        //    `let r = { super let x = make_noncopy(); &x }; consume_ref(r);` -> ok.
        let mut a = Ast::new(env.fn_body, env.ty_unit);
        let blk = a.push(k::E_BLOCK, 0, 0, 0, env.ty_unit);
        let st = a.push(k::STMT_LET, k::F_LET_INIT, 0, blk, 0);
        let r = a.push(k::PAT_IDENT, 0, 2, st, env.ty_ref_noncopy);
        a.tb.pexp[r as usize] = env.ty_ref_noncopy;
        a.tb.bm[r as usize] = 0;
        let inner = a.push(k::E_BLOCK, 0, 0, st, env.ty_ref_noncopy);
        let sup = a.push(k::STMT_LET, k::F_LET_INIT | k::F_SUPER, 0, inner, 0);
        let x = a.push(k::PAT_IDENT, 0, 3, sup, env.ty_noncopy);
        a.tb.pexp[x as usize] = env.ty_noncopy;
        a.tb.bm[x as usize] = 0;
        let mk = a.push(k::E_CALL, 0, 0, sup, env.ty_noncopy);
        let mk_fn = a.push(k::E_PATH, 0, 1, mk, 0);
        a.tb.body.res[mk_fn as usize] = res::def(env.fn_make_noncopy);
        a.close(mk);
        a.close(sup);
        let rf = a.push(k::E_REF, 0, 0, inner, env.ty_ref_noncopy);
        a.local_path(rf, x, env.ty_noncopy);
        a.close(rf);
        a.close(inner);
        a.close(st);
        push_use_stmt(&mut a, blk, r, env.ty_ref_noncopy);
        a.close(blk);
        assert_eq!(env.run(&a.finish(), &mut sc), Vec::<u16>::new());
    }
}
