//! Pieces of the tables' serial tail (`tables` in `mod.rs`): the constructors' signatures, and the scans of the arena
//! that the tail's passes take from threads beside the solver world's build (so the tail only applies them).

use super::Facts;
use crate::ast::NONE;
use concorde_resolve::consts::dk;
use concorde_syntax::ast as k;
use concorde_ty::dump::Dump;
use concorde_ty::solve_cpu::{Tcx, World as SWorld};

/// Tuple-struct and tuple-variant constructors are functions: give their defs a fn-pointer type (the solver's
/// `Fn*` builtins and `inst_sig` read `ty_of`), over the ADT's identity arguments.
pub(super) fn ctor_sigs(f: &Facts, w: &mut SWorld, tcx: &mut Tcx, tuple_ctors: &[u32]) {
    use concorde_ty::consts::tk;
    let mut l = Vec::with_capacity(8);
    let mut ident = Vec::with_capacity(8);
    for &d in tuple_ctors {
        if (d as usize) >= w.defs.len() || f.ctor[d as usize] != 1 || !matches!(w.kind(d), dk::STRUCT | dk::VARIANT) {
            continue;
        }
        let adt = if w.kind(d) == dk::VARIANT { w.parent(d) } else { d };
        let Some(params) = f.param_defs.get(&adt) else {
            if w.gen_total[adt as usize] != 0 {
                continue;
            }
            let fields = f.fields.get(&d).map(|v| v.as_slice()).unwrap_or(&[]);
            l.clear();
            l.push(0u32);
            l.extend(fields.iter().map(|&x| w.ty_of[x as usize]));
            l.push(tcx.adt(adt, &[]));
            let lid = tcx.intern_list(&l);
            w.ty_of[d as usize] = tcx.mk(tk::FN_PTR, lid, 0);
            continue;
        };
        if f.const_params.contains_key(&adt) || params.len() != w.gen_total[adt as usize] as usize {
            continue;
        }
        ident.clear();
        for &p in params {
            ident.push(tcx.mk(tk::PARAM, f.param_index[&p], w.defs[p as usize].name));
        }
        let fields = f.fields.get(&d).map(|v| v.as_slice()).unwrap_or(&[]);
        l.clear();
        l.push(0u32);
        l.extend(fields.iter().map(|&x| w.ty_of[x as usize]));
        l.push(tcx.adt(adt, &ident));
        let lid = tcx.intern_list(&l);
        w.ty_of[d as usize] = tcx.mk(tk::FN_PTR, lid, 0);
    }
}

/// The fns that are `async`, `gen` or both, as indices into `dump.defs` (a scan of the arena only, so it runs beside the
/// solver world's build), for `synth_async`.
pub fn async_sites(dump: &Dump<'_>) -> Vec<u32> {
    let head = dump.c.parsed.ast.head.as_slice();
    (0..dump.defs.len() as u32)
        .filter(|&i| {
            let def = &dump.defs[i as usize];
            matches!(def.kind, dk::FN | dk::ASSOC_FN)
                && def.node != NONE
                && k::flags_of(head[def.node as usize]) & (k::F_ASYNC | k::F_GEN) != 0
        })
        .collect()
}

/// The attributes on the inputs of fns (`#[rustc_splat]` is one), in def order: (index into `dump.defs`, the input's
/// index, the attribute's symbol). A scan of the arena only (every fn of every crate), so it runs beside the solver
/// world's build, for `synth_splat`.
pub fn input_attr_sites(dump: &Dump<'_>) -> Vec<(u32, u32, u32)> {
    let ast = &dump.c.parsed.ast;
    let (head, size, payload) = (ast.head.as_slice(), ast.size.as_slice(), ast.payload.as_slice());
    let kind = |n: usize| k::kind_of(head[n]);
    // The children of `n`, in order (`Parsed::children` without the vector).
    let kids = |n: usize| {
        let end = n + size[n] as usize;
        let mut c = n + 1;
        std::iter::from_fn(move || {
            (c < end).then(|| {
                let at = c;
                c = c.saturating_add((size[c] as usize).max(1));
                at
            })
        })
    };
    let mut out = vec![];
    for (i, def) in dump.defs.iter().enumerate() {
        if !matches!(def.kind, dk::FN | dk::ASSOC_FN) || def.node == NONE {
            continue;
        }
        let Some(params) = kids(def.node as usize).find(|&c| kind(c) == k::PARAMS) else { continue };
        for (j, p) in kids(params).filter(|&c| matches!(kind(c), k::PARAM | k::SELF_PARAM)).enumerate() {
            for a in kids(p).filter(|&a| kind(a) == k::ATTR) {
                out.push((i as u32, j as u32, payload[a]));
            }
        }
    }
    out
}
