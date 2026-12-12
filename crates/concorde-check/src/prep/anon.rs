//! Anonymous consts in item types: array lengths and const generic arguments that the header lowering left as
//! `ERROR(const-expr)` (`[u8; size_of::<Self>()]`, `[u64; TBLSIZE * 2]`, `Simd<u8, { size_of::<T>() / 2 }>`) become
//! `[UNEVAL, def, 0, 3 | node << 2]`, an anonymous const owned by the def whose syntax has the expression at the
//! `ARRAY_LEN` / `CONST_ARG` header node `node`. `prepare_sig_consts` makes each a body `fn() -> usize { expr }` in the
//! def's scope, the checker checks it (`Session::sig_consts`) and lowering evaluates it (`Cx::eval_consts`).
//!
//! The consts of a type are paired with the syntax's nodes in pre-order, per component: a fn's inputs with its
//! `PARAM`s' types and its result with its return type, any other def's type with its type node. A component whose
//! counts or kinds (array length against `ARRAY_LEN`, generic argument against `CONST_ARG`) differ is left alone: a type
//! alias expanded by the header lowering brings consts the syntax does not show. Defs: fns, fields, type aliases and
//! associated types, consts, statics.

use concorde_resolve::consts::dk;
use concorde_syntax::ast as k;
use concorde_ty::consts::{CONST_TAG, ck, err, tk};
use concorde_ty::dump::Dump;
use concorde_ty::solve_cpu::{Tcx, World};

/// A const of a type: the length of an array, else a generic argument.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Slot {
    Len,
    Arg,
}

/// The consts of `t` in pre-order (the order `Tcx::kids` gives, recursively), with their slot.
fn consts_of(tcx: &Tcx, t: u32, out: &mut Vec<(u32, Slot)>) {
    if t == 0 || t & CONST_TAG != 0 || t as usize >= tcx.ents.len() {
        return;
    }
    let array = tcx.kind(t) == tk::ARRAY;
    let mut kids = vec![];
    tcx.kids(t, &mut kids);
    for c in kids {
        if c & CONST_TAG != 0 {
            out.push((c, if array { Slot::Len } else { Slot::Arg }));
        } else {
            consts_of(tcx, c, out);
        }
    }
}

fn is_expr(tcx: &Tcx, c: u32) -> bool {
    tcx.list(c & !CONST_TAG) == [ck::ERROR, err::CONST_EXPR, 0, 0]
}

/// The `ARRAY_LEN` and `CONST_ARG` nodes of the type node `n` in pre-order (not inside `impl Trait`, whose bounds the
/// signature does not keep).
fn const_nodes(d: &Dump<'_>, n: u32, out: &mut Vec<(u32, Slot)>) {
    match d.kind(n) {
        k::ARRAY_LEN => out.push((n, Slot::Len)),
        k::CONST_ARG => out.push((n, Slot::Arg)),
        k::TY_IMPL => {}
        _ => {
            for c in d.children(n) {
                const_nodes(d, c, out);
            }
        }
    }
}

fn is_type(kind: u16) -> bool {
    (k::TY_PATH..=k::TY_TYPEOF).contains(&kind)
}

/// The components of a def's type and their syntax: `(type, type node)`.
fn components(d: &Dump<'_>, tcx: &Tcx, kind: u32, node: u32, t: u32) -> Vec<(u32, Option<u32>)> {
    let kids = d.children(node);
    if matches!(kind, dk::FN | dk::ASSOC_FN) {
        let ins = tcx.list(tcx.ent(t)[1]).to_vec();
        let (ins, ret) = (&ins[1..ins.len() - 1], ins[ins.len() - 1]);
        let mut v = vec![];
        let params = kids.iter().copied().find(|&c| d.kind(c) == k::PARAMS);
        let ps: Vec<u32> = params.map(|p| d.children(p)).unwrap_or_default();
        for (i, &it) in ins.iter().enumerate() {
            let tn = ps.get(i).and_then(|&p| d.children(p).into_iter().rev().find(|&c| is_type(d.kind(c))));
            v.push((it, tn));
        }
        v.push((ret, kids.iter().copied().find(|&c| is_type(d.kind(c)))));
        return v;
    }
    vec![(t, kids.iter().copied().find(|&c| is_type(d.kind(c))))]
}

/// `t` with its consts (pre-order index) replaced by `map`'s.
fn replace(tcx: &mut Tcx, t: u32, map: &[(usize, u32)], next: &mut usize) -> u32 {
    if t == 0 || t & CONST_TAG != 0 || t as usize >= tcx.ents.len() {
        return t;
    }
    let mut kids = vec![];
    tcx.kids(t, &mut kids);
    if kids.is_empty() {
        return t;
    }
    let mut new = Vec::with_capacity(kids.len());
    for c in &kids {
        if c & CONST_TAG != 0 {
            new.push(map.iter().find(|m| m.0 == *next).map_or(*c, |m| m.1));
            *next += 1;
        } else {
            new.push(replace(tcx, *c, map, next));
        }
    }
    if new == kids { t } else { tcx.rebuild(t, &new) }
}

/// Rewrites the types of every def with such a const (module docs); returns the `(def, node)` sites.
pub fn anon_consts(dump: &Dump<'_>, w: &mut World, tcx: &mut Tcx, threads: usize) -> Vec<(u32, u32)> {
    let kinds = [dk::FIELD, dk::FN, dk::ASSOC_FN, dk::TY_ALIAS, dk::ASSOC_TY, dk::CONST, dk::ASSOC_CONST, dk::STATIC];
    let (wr, tr) = (&*w, &*tcx);
    let has = super::par_map(&dump.defs, threads, |def| {
        if !kinds.contains(&def.kind) || def.node == u32::MAX {
            return false;
        }
        let t = wr.ty_of[def.id as usize];
        if t == 0 || (matches!(def.kind, dk::FN | dk::ASSOC_FN) && tr.kind(t) != tk::FN_PTR) {
            return false;
        }
        let mut cs = vec![];
        consts_of(tr, t, &mut cs);
        cs.iter().any(|&(c, _)| is_expr(tr, c))
    });
    let mut sites = vec![];
    for (def, _) in dump.defs.iter().zip(has).filter(|(_, h)| *h) {
        let t = w.ty_of[def.id as usize];
        let fnlike = matches!(def.kind, dk::FN | dk::ASSOC_FN);
        let comps = components(dump, tcx, def.kind, def.node, t);
        let mut new_parts = vec![];
        let mut changed = false;
        for (ct, node) in comps {
            let mut cs = vec![];
            consts_of(tcx, ct, &mut cs);
            let mut ns = vec![];
            if let Some(n) = node {
                const_nodes(dump, n, &mut ns);
            }
            let mut map = vec![];
            if cs.len() == ns.len() && cs.iter().zip(&ns).all(|(c, n)| c.1 == n.1) {
                for (i, (&(c, _), &(n, _))) in cs.iter().zip(&ns).enumerate() {
                    if is_expr(tcx, c) {
                        sites.push((def.id, n));
                        map.push((i, CONST_TAG | tcx.intern_list(&[ck::UNEVAL, def.id, 0, 3 | n << 2])));
                    }
                }
            }
            let mut next = 0;
            let nt = if map.is_empty() { ct } else { replace(tcx, ct, &map, &mut next) };
            changed |= nt != ct;
            new_parts.push(nt);
        }
        if !changed {
            continue;
        }
        // A fn pointer type's kids are its inputs and its result (`Tcx::kids`).
        w.ty_of[def.id as usize] = if fnlike { tcx.rebuild(t, &new_parts) } else { new_parts[0] };
    }
    sites
}
