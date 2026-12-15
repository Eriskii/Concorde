//! Shared synthetic fixture builders for `concorde-check` unit tests.

use crate::ast::{Body, NONE};
use crate::facts::Facts;
use concorde_ty::consts::{tf, tk};
use concorde_ty::interner::TyView;
use concorde_ty::solve_cpu::consts::LANG;
use concorde_ty::solve_cpu::world::{DefInfo, ImplRec, LangDefs};
use concorde_ty::solve_cpu::{Tcx, World};

/// Builds a preseeded (unfrozen) `Tcx` matching `concorde_ty::consts::ty::*`.
pub(crate) fn base_tcx() -> Tcx {
    let mut ents = vec![[0u32; 4]];
    for k_ in [tk::BOOL, tk::CHAR, tk::STR, tk::NEVER] {
        ents.push([k_, 0, 0, 0]);
    }
    for i in 0..6 {
        ents.push([tk::INT, i, 0, 0]);
    }
    for i in 0..6 {
        ents.push([tk::UINT, i, 0, 0]);
    }
    for i in 0..4 {
        ents.push([tk::FLOAT, i, 0, 0]);
    }
    ents.push([tk::ERROR, 0, 0, tf::HAS_ERROR]);
    ents.push([tk::TUPLE, 1, 0, 0]);
    let pool = vec![0u32];
    Tcx::from_view(TyView { ents: &ents, pool: &pool, n_types: ents.len() }, pool.len())
}

pub(crate) fn fn_sig(tcx: &mut Tcx, params: &[u32], ret: u32) -> u32 {
    let mut words = Vec::with_capacity(params.len() + 2);
    words.push(0);
    words.extend_from_slice(params);
    words.push(ret);
    let l = tcx.intern_list(&words);
    tcx.mk(tk::FN_PTR, l, 0)
}

pub(crate) fn def(kind: u32, parent: u32, name: u32) -> DefInfo {
    DefInfo { kind, parent, name, node: 0 }
}

pub(crate) fn empty_world(n_defs: usize) -> World {
    World {
        defs: vec![DefInfo::default(); n_defs],
        gen_total: vec![0; n_defs],
        gen_own: vec![0; n_defs],
        ty_of: vec![0; n_defs],
        lang: vec![0; n_defs],
        dflags: vec![0; n_defs],
        pred_first: vec![0; n_defs],
        pred_count: vec![0; n_defs],
        impl_trait: vec![NONE; n_defs],
        tseg: vec![[0, NONE, 0]; n_defs],
        spec_parent: vec![NONE; 1],
        lang_def: LangDefs([NONE; LANG.len()]),
        ..Default::default()
    }
}

pub(crate) fn empty_facts(w: &World) -> Facts {
    let n = w.defs.len();
    Facts {
        ctor: vec![2; n],
        has_self: vec![false; n],
        module_of: vec![0; n],
        parents: w.defs.iter().map(|d| d.parent).collect(),
        gen_total: w.gen_total.clone(),
        krate: vec![0; n],
        crate_features: vec![vec![]],
        crate_edition: vec![2024],
        ..Default::default()
    }
}

pub(crate) fn impl_rec(def: u32, trait_def: u32, self_ty: u32, simp: u32, tref: u32) -> ImplRec {
    ImplRec { def, trait_def, self_ty, flags: 0, simp, tref, node: 0, reservation: false }
}

pub(crate) fn push(b: &mut Body, kind: u16, flags: u32, payload: u32, parent: u32) -> u32 {
    b.push(kind, flags, payload, parent, [0, 0])
}

pub(crate) fn close(b: &mut Body, n: u32) {
    b.size[n as usize] = b.len() as u32 - n;
}
