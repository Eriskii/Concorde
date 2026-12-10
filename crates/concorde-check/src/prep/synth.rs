//! Arguments of the form `impl Trait` (CPU post-pass over the collected tables; the header kernels lower such a type
//! to an `ERROR(impl-trait)` leaf and its bounds with an error `Self`): each occurrence becomes a synthetic type
//! parameter after the explicit ones, the leaf in the signature is replaced by that parameter, and the bounds are
//! added as predicate rows (`P: Trait<Args>`, `<P as Trait>::Item = T`, `<P as FnOnce<(A,)>>::Output = R`).

use crate::ast::NONE;
use crate::facts::Facts;
use concorde_resolve::Resolved;
use concorde_resolve::consts::{NS_TYPE, dk, res};
use concorde_syntax::ast as k;
use concorde_ty::consts::{err, pk as ppk, tk, ty};
use concorde_ty::dump::Dump;
use concorde_ty::solve_cpu::tcx::FxMap;
use concorde_ty::solve_cpu::world::Pred;
use concorde_ty::solve_cpu::{Tcx, World};

fn impl_nodes(d: &Dump<'_>, n: u32, out: &mut Vec<u32>) {
    for c in d.children(n) {
        if d.kind(c) == k::TY_IMPL {
            out.push(c);
        } else {
            impl_nodes(d, c, out);
        }
    }
}

/// Replaces the `ERROR(impl-trait)` leaves of `t` in occurrence order by `repl` (no memoization: equal leaves differ).
fn replace_in_order(tcx: &mut Tcx, t: u32, leaf: u32, repl: &[u32], next: &mut usize) -> u32 {
    let _ = leaf;
    if tcx.kind(t) == tk::ERROR && tcx.ent(t)[1] == err::IMPL_TRAIT {
        let r = repl.get(*next).copied().unwrap_or(t);
        *next += 1;
        return r;
    }
    let mut kids = vec![];
    tcx.kids(t, &mut kids);
    if kids.is_empty() || tcx.ent(t)[3] & concorde_ty::consts::tf::HAS_ERROR == 0 {
        return t;
    }
    let new: Vec<u32> = kids
        .iter()
        .map(|&c| if c & concorde_ty::consts::CONST_TAG != 0 { c } else { replace_in_order(tcx, c, leaf, repl, next) })
        .collect();
    tcx.rebuild(t, &new)
}

fn array_nodes(d: &Dump<'_>, n: u32, out: &mut Vec<u32>) {
    for c in d.children(n) {
        if d.kind(c) == k::TY_ARRAY {
            out.push(c);
        }
        if d.kind(c) != k::TY_IMPL {
            array_nodes(d, c, out);
        }
    }
}

fn array_types(tcx: &Tcx, t: u32, out: &mut Vec<u32>) {
    if t == 0 || t & concorde_ty::consts::CONST_TAG != 0 {
        return;
    }
    if tcx.kind(t) == tk::ARRAY {
        out.push(t);
    }
    let mut kids = vec![];
    tcx.kids(t, &mut kids);
    for c in kids {
        array_types(tcx, c, out);
    }
}

/// Array lengths in a fn signature that the header lowering left as `ERROR(const-expr)` (`[u8; size_of::<Self>()]`)
/// become anonymous consts `[UNEVAL, fn, 0, 3 | ARRAY_LEN node << 2]` that lowering evaluates. Arrays of the
/// signature type and of its syntax are paired in pre-order; a signature whose counts differ (an alias) is left alone.
pub fn anon_array_lens(dump: &Dump<'_>, w: &mut World, tcx: &mut Tcx) {
    use concorde_ty::consts::{CONST_TAG, ck};
    for def in &dump.defs {
        if !matches!(def.kind, dk::FN | dk::ASSOC_FN) || def.node == NONE {
            continue;
        }
        let sig = w.ty_of[def.id as usize];
        if sig == 0 || tcx.kind(sig) != tk::FN_PTR {
            continue;
        }
        let mut tys = vec![];
        array_types(tcx, sig, &mut tys);
        let is_expr = |tcx: &Tcx, t: u32| tcx.list(tcx.ent(t)[2]) == [ck::ERROR, err::CONST_EXPR, 0, 0];
        if !tys.iter().any(|&t| is_expr(tcx, t)) {
            continue;
        }
        let mut nodes = vec![];
        let kids = dump.children(def.node);
        for &c in &kids {
            if dump.kind(c) == k::PARAMS || (k::TY_PATH..=k::TY_TYPEOF).contains(&dump.kind(c)) {
                if dump.kind(c) == k::TY_ARRAY {
                    nodes.push(c);
                }
                array_nodes(dump, c, &mut nodes);
            }
        }
        if nodes.len() != tys.len() {
            continue;
        }
        let mut map: Vec<(u32, u32)> = vec![];
        for (&t, &n) in tys.iter().zip(&nodes) {
            let Some(len) = dump.children(n).into_iter().find(|&c| dump.kind(c) == k::ARRAY_LEN) else { continue };
            if is_expr(tcx, t) {
                let c = tcx.intern_list(&[ck::UNEVAL, def.id, 0, 3 | len << 2]);
                let e = tcx.ent(t)[1];
                map.push((t, tcx.mk(tk::ARRAY, e, c)));
            }
        }
        // Replace in order (equal array types at two places can have different lengths).
        let mut next = 0;
        w.ty_of[def.id as usize] = replace_arrays(tcx, sig, &map, &mut next);
        let _ = CONST_TAG;
    }
}

fn replace_arrays(tcx: &mut Tcx, t: u32, map: &[(u32, u32)], next: &mut usize) -> u32 {
    if t == 0 || t & concorde_ty::consts::CONST_TAG != 0 {
        return t;
    }
    if tcx.kind(t) == tk::ARRAY {
        if let Some(&(old, new)) = map.get(*next) {
            if old == t {
                *next += 1;
                return new;
            }
        }
    }
    let mut kids = vec![];
    tcx.kids(t, &mut kids);
    if kids.is_empty() {
        return t;
    }
    let new: Vec<u32> = kids.iter().map(|&c| replace_arrays(tcx, c, map, next)).collect();
    if new == kids { t } else { tcx.rebuild(t, &new) }
}

/// The associated type `name` of `tr` or of one of its supertraits, with the args of the trait that owns it.
fn assoc_item(w: &World, tcx: &mut Tcx, tr: u32, targs: &[u32], name: u32) -> Option<(u32, Vec<u32>)> {
    if let Some(&i) = w.assoc.get(&(tr, NS_TYPE | (name & 0x7FFF_FFFF))) {
        return Some((i, targs.to_vec()));
    }
    for pr in w.preds_of(tr) {
        if pr.kind == ppk::TRAIT && pr.tags & ppk::TAG_SUPER != 0 && pr.a != 0 {
            let sargs: Vec<u32> = tcx.list(pr.a).to_vec().into_iter().map(|e| tcx.subst(e, targs)).collect();
            if let Some(x) = assoc_item(w, tcx, pr.b, &sargs, name) {
                return Some(x);
            }
        }
    }
    None
}

/// Predicate rows of the bounds of the `impl Trait` node `im` for the type `self_ty`.
fn bound_rows(
    dump: &Dump<'_>,
    paths: &FxMap<u32, u32>,
    w: &World,
    tcx: &mut Tcx,
    im: u32,
    self_ty: u32,
    fn_once_output: u32,
) -> Vec<Pred> {
    let mut rows: Vec<Pred> = vec![];
    for b in dump.children(im) {
        if dump.kind(b) != k::TRAIT_BOUND || dump.flags(b) & k::F_MAYBE != 0 {
            continue;
        }
        let (Some(tref), Some(&rs)) = (dump.out_of(b), paths.get(&b)) else { continue };
        if tref == 0 || res::class(rs) != res::DEF || w.kind(res::payload(rs)) != dk::TRAIT {
            continue;
        }
        let tr = res::payload(rs);
        let mut args = tcx.list(tref).to_vec();
        args[0] = self_ty;
        let la = tcx.intern_list(&args);
        rows.push(Pred { kind: ppk::TRAIT, tags: ppk::TAG_PRED, neg: false, a: la, b: tr });
        let Some(seg) = dump.children(b).into_iter().rev().find(|&c| dump.kind(c) == k::PATH_SEG) else { continue };
        if dump.flags(seg) & k::F_PAREN_ARGS != 0 && fn_once_output != u32::MAX {
            let ret = (dump.flags(seg) & k::F_HAS_RET != 0)
                .then(|| dump.children(seg).into_iter().last().and_then(|c| dump.out_of(c)))
                .flatten()
                .unwrap_or(ty::UNIT);
            let al = tcx.alias(fn_once_output, &args);
            rows.push(Pred { kind: ppk::PROJ, tags: ppk::TAG_PRED, neg: false, a: al, b: ret });
        } else if dump.flags(seg) & k::F_ANGLE != 0 {
            for ab in dump.children(seg).into_iter().filter(|&c| dump.kind(c) == k::ASSOC_BINDING) {
                if dump.flags(ab) & (k::F_ASSOC_BOUND | k::F_HAS_ARGS) != 0 {
                    continue;
                }
                let Some(term) = dump.children(ab).into_iter().last().and_then(|c| dump.out_of(c)) else { continue };
                if let Some((item, iargs)) = assoc_item(w, tcx, tr, &args, dump.payload(ab)) {
                    let al = tcx.alias(item, &iargs);
                    rows.push(Pred { kind: ppk::PROJ, tags: ppk::TAG_PRED, neg: false, a: al, b: term });
                }
            }
        }
    }
    rows
}

/// A stand-in def for an opaque type (like the checker's closure defs: kind 0, no node), appended to every per-def table.
fn new_opaque_def(f: &mut Facts, w: &mut World, parent: u32, k: usize, node: u32, rows: Vec<Pred>) -> u32 {
    use concorde_ty::solve_cpu::world::DefInfo;
    let id = w.defs.len() as u32;
    w.defs.push(DefInfo { kind: 0, parent, name: NONE, node });
    w.gen_total.push(w.gen_total[parent as usize]);
    w.gen_own.push(0);
    w.ty_of.push(0);
    w.lang.push(0);
    w.dflags.push(0);
    w.pred_first.push(w.preds.len() as u32);
    w.pred_count.push(rows.len() as u32);
    w.preds.extend(rows);
    let path = format!("{}::{{opaque#{k}}}", f.paths[parent as usize]);
    f.paths.push(path);
    f.gen_total.push(w.gen_total[parent as usize]);
    f.parents.push(parent);
    f.names.push(NONE);
    f.module_of.push(f.module_of[parent as usize]);
    f.krate.push(f.krate[parent as usize]);
    f.ctor.push(0);
    f.has_self.push(false);
    id
}

/// Identity arguments of the fn `d` (its parents' parameters first); synthetic ones are `PARAM(idx, impl_sym)`.
pub fn identity(f: &Facts, w: &World, tcx: &mut Tcx, d: u32, impl_sym: u32) -> Vec<u32> {
    let n = w.gen_total[d as usize] as usize;
    let mut v: Vec<u32> = (0..n as u32).map(|i| tcx.mk(tk::PARAM, i, impl_sym)).collect();
    let mut o = d;
    for _ in 0..4 {
        if o == NONE {
            break;
        }
        if w.kind(o) == dk::TRAIT && n > 0 {
            v[0] = ty::SELF_PARAM;
        }
        for &p in f.param_defs.get(&o).into_iter().flatten() {
            let i = f.param_index[&p] as usize;
            if i < n {
                v[i] = if f.const_params.get(&o).is_some_and(|c| c.contains(&(i as u32))) {
                    let name = w.defs[p as usize].name;
                    concorde_ty::consts::CONST_TAG
                        | tcx.intern_list(&[concorde_ty::consts::ck::PARAM, i as u32, name, 0])
                } else {
                    tcx.mk(tk::PARAM, i as u32, w.defs[p as usize].name)
                };
            }
        }
        o = w.generics_parent(o);
    }
    v
}

pub fn synth_params(dump: &Dump<'_>, r: &Resolved, f: &mut Facts, w: &mut World, tcx: &mut Tcx) {
    let paths: FxMap<u32, u32> = r.paths().into_iter().map(|(n, rs, _)| (n, rs)).collect();
    let leaf = ty::ERR0 + err::IMPL_TRAIT;
    let impl_sym = f.syms.len() as u32;
    f.syms.push("impl Trait".to_string());
    f.impl_sym = impl_sym;
    let fn_once_output = f.lookup("core::ops::function::FnOnce::Output");
    for def in &dump.defs {
        if !matches!(def.kind, dk::FN | dk::ASSOC_FN) || def.node == NONE {
            continue;
        }
        let d = def.id;
        let kids = dump.children(def.node);
        let Some(pi) = kids.iter().position(|&c| dump.kind(c) == k::PARAMS) else { continue };
        let mut impls = vec![];
        impl_nodes(dump, kids[pi], &mut impls);
        let mut ret_impls = vec![];
        if dump.flags(def.node) & k::F_HAS_RET != 0 {
            if let Some(&rn) = kids.get(pi + 1).filter(|&&c| (k::TY_PATH..=k::TY_TYPEOF).contains(&dump.kind(c))) {
                if dump.kind(rn) == k::TY_IMPL {
                    ret_impls.push(rn);
                } else {
                    impl_nodes(dump, rn, &mut ret_impls);
                }
            }
        }
        let sig = w.ty_of[d as usize];
        if (impls.is_empty() && ret_impls.is_empty()) || sig == 0 || tcx.kind(sig) != tk::FN_PTR {
            continue;
        }
        let explicit = f.param_defs.get(&d).map_or(0, |v| v.len()) as u32;
        let own_off = w.gen_total[d as usize].saturating_sub(w.gen_own[d as usize]);
        if w.gen_own[d as usize] < explicit + impls.len() as u32 {
            w.gen_own[d as usize] = explicit + impls.len() as u32;
            w.gen_total[d as usize] = own_off + w.gen_own[d as usize];
            f.gen_total[d as usize] = w.gen_total[d as usize];
        }
        let mut repl: Vec<u32> =
            (0..impls.len() as u32).map(|j| tcx.mk(tk::PARAM, own_off + explicit + j, impl_sym)).collect();
        let mut rows: Vec<Pred> = vec![];
        for (j, &im) in impls.iter().enumerate() {
            rows.extend(bound_rows(dump, &paths, w, tcx, im, repl[j], fn_once_output));
        }
        // The def's own rows first (relocated to the end of the table, new ones appended), then the opaque defs.
        let (first, n) = (w.pred_first[d as usize] as usize, w.pred_count[d as usize] as usize);
        let old: Vec<Pred> = w.preds[first..first + n].to_vec();
        w.pred_first[d as usize] = w.preds.len() as u32;
        w.preds.extend(old);
        w.preds.extend(rows);
        w.pred_count[d as usize] = (w.preds.len() - w.pred_first[d as usize] as usize) as u32;
        if !ret_impls.is_empty() {
            let ident = identity(f, w, tcx, d, impl_sym);
            for (k_, &im) in ret_impls.iter().enumerate() {
                // The opaque type's id is needed inside its own bounds: the def is created first, rows filled after.
                let od = new_opaque_def(f, w, d, k_, im, vec![]);
                let o = tcx.mk_list_ty(tk::ALIAS_OPAQUE, od, &ident);
                let rows = bound_rows(dump, &paths, w, tcx, im, o, fn_once_output);
                w.pred_first[od as usize] = w.preds.len() as u32;
                w.pred_count[od as usize] = rows.len() as u32;
                w.preds.extend(rows);
                repl.push(o);
            }
        }
        let mut next = 0;
        w.ty_of[d as usize] = replace_in_order(tcx, sig, leaf, &repl, &mut next);
    }
}
