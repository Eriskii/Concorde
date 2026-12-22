//! Rewriting anonymous consts inside item `where`/generic bounds and RPIT opaque bounds.

use super::const_eval::{identity_args, last_path_seg, paren_bound_arg_tys, seg_type_args};
use super::{Rw, is_cand_arg_memo, is_type, valid_list};
use super::super::synth::PathRes;
use concorde_resolve::consts::{dk, res};
use concorde_syntax::ast as k;
use concorde_ty::consts::{CONST_TAG, tk};
use concorde_ty::dump::Dump;
use concorde_ty::solve_cpu::{Tcx, World};

pub(super) fn is_paren_bound(dump: &Dump<'_>, b: u32) -> bool {
    last_path_seg(dump, b).is_some_and(|s| dump.flags(s) & k::F_PAREN_ARGS != 0)
}

/// Collects `(trait_bound_node, optional_where_self_ty_node)` from the header of item `root` (generics, fn params /
/// APIT `impl Trait`, `where` clauses, and supertrait bounds), skipping bodies, fields, `dyn Trait`, and fn return
/// types (RPIT opaques are handled by `opaque_bound_consts`).
fn header_trait_bounds(dump: &Dump<'_>, root: u32, is_fn: bool) -> Vec<(u32, Option<u32>)> {
    let mut out = Vec::new();
    let mut stack: Vec<(u32, Option<u32>)> = Vec::new();
    for c in dump.children(root).into_iter().rev() {
        if is_fn && is_type(dump.kind(c)) {
            continue;
        }
        stack.push((c, None));
    }
    while let Some((n, ws)) = stack.pop() {
        match dump.kind(n) {
            k::FN_BODY
            | k::E_BLOCK
            | k::CONST_INIT
            | k::ITEM_LIST
            | k::FIELDS
            | k::VARIANT
            | k::TY_DYN
            | k::FN
            | k::STRUCT
            | k::ENUM
            | k::UNION
            | k::TRAIT
            | k::IMPL
            | k::MOD
            | k::TYPE_ALIAS
            | k::CONST
            | k::STATIC => continue,
            k::TRAIT_BOUND => {
                out.push((n, ws));
                for c in dump.children(n).into_iter().rev() {
                    stack.push((c, None));
                }
            }
            k::WHERE_TYPE => {
                let kids = dump.children(n);
                let pred_self = kids.iter().copied().find(|&c| is_type(dump.kind(c)));
                for c in kids.into_iter().rev() {
                    if Some(c) != pred_self {
                        stack.push((c, pred_self));
                    }
                }
            }
            _ => {
                for c in dump.children(n).into_iter().rev() {
                    stack.push((c, ws));
                }
            }
        }
    }
    out
}

fn node_matches_arg(dump: &Dump<'_>, node: u32, arg: u32) -> bool {
    let Some(out) = dump.out_of(node) else { return true };
    let expected = if arg & CONST_TAG != 0 { arg & !CONST_TAG } else { arg };
    out == expected
}

fn find_matching_trait_bound(
    dump: &Dump<'_>,
    paths: &PathRes<'_>,
    tcx: &Tcx,
    bounds: &[(u32, Option<u32>)],
    trait_def: u32,
    l: &[u32],
) -> Option<(u32, Option<u32>)> {
    let mut same_trait: Option<(u32, Option<u32>)> = None;
    let mut same_count = 0usize;
    for &(b, ws) in bounds {
        if !paths.get(b).is_some_and(|r| res::class(r) == res::DEF && res::payload(r) == trait_def) {
            continue;
        }
        same_trait = Some((b, ws));
        same_count += 1;
        if let Some(ws_node) = ws
            && let Some(&self_ty) = l.first()
            && !node_matches_arg(dump, ws_node, self_ty)
        {
            continue;
        }
        let ok = if is_paren_bound(dump, b) {
            let Some(seg) = last_path_seg(dump, b) else { continue };
            let tys = paren_bound_arg_tys(dump, seg);
            match l.get(1).copied() {
                Some(tup) if tup & CONST_TAG == 0 && tcx.kind(tup) == tk::TUPLE => {
                    let elems = tcx.list(tcx.ent(tup)[1]);
                    elems.len() == tys.len()
                        && elems.iter().zip(tys.iter()).all(|(&e, &m)| node_matches_arg(dump, m, e))
                }
                _ => false,
            }
        } else {
            let syn = seg_type_args(dump, b);
            syn.len() <= l.len().saturating_sub(1)
                && syn.iter().enumerate().all(|(i, &m)| node_matches_arg(dump, m, l[i + 1]))
        };
        if ok {
            return Some((b, ws));
        }
    }
    (same_count == 1).then_some(same_trait).flatten()
}

fn find_matching_proj_bound(
    dump: &Dump<'_>,
    bounds: &[(u32, Option<u32>)],
    assoc_name: u32,
    alias_args: &[u32],
    rhs: u32,
) -> Option<(u32, Option<u32>, Option<u32>)> {
    for &(b, ws) in bounds {
        if let Some(ws_node) = ws
            && let Some(&self_ty) = alias_args.first()
            && !node_matches_arg(dump, ws_node, self_ty)
        {
            continue;
        }
        let Some(seg) = last_path_seg(dump, b) else { continue };
        if dump.flags(seg) & k::F_PAREN_ARGS != 0 {
            if dump.flags(seg) & k::F_HAS_RET == 0 {
                continue;
            }
            let Some(ret_node) = dump.children(seg).into_iter().filter(|&c| is_type(dump.kind(c))).last() else {
                continue;
            };
            if node_matches_arg(dump, ret_node, rhs) {
                return Some((b, ws, Some(ret_node)));
            }
            continue;
        }
        let binding = dump
            .children(seg)
            .into_iter()
            .find(|&c| dump.kind(c) == k::ASSOC_BINDING && dump.payload(c) == assoc_name);
        if let Some(ab) = binding
            && let Some(term) = dump.children(ab).into_iter().last()
            && node_matches_arg(dump, term, rhs)
            && seg_type_args(dump, b)
                .iter()
                .enumerate()
                .all(|(i, &m)| alias_args.get(i + 1).is_none_or(|&a| node_matches_arg(dump, m, a)))
        {
            return Some((b, ws, Some(term)));
        }
    }
    None
}

/// Rewrites `ERROR(const-expr)` and const-item `ERROR` arguments inside item predicates (`where` clauses, generic
/// parameter bounds, supertraits, and argument-position `impl Trait` bounds such as `jiff`'s
/// `seconds: impl RInto<t::SpanZoneOffset>`).
#[allow(clippy::too_many_arguments)]
pub(super) fn pred_bound_consts(
    dump: &Dump<'_>,
    paths: &PathRes<'_>,
    facts: &crate::facts::Facts,
    w: &mut World,
    tcx: &mut Tcx,
    impl_self: &concorde_cpu::FxMap<u32, (u32, u32)>,
    memo: &[u8],
    pred_cands: &[&concorde_resolve::output::Def],
    sites: &mut Vec<(u32, u32)>,
) {
    for &def in pred_cands {
        let (first, n) = (w.pred_first[def.id as usize] as usize, w.pred_count[def.id as usize] as usize);
        let is_fn = matches!(def.kind, dk::FN | dk::ASSOC_FN);
        let bounds = header_trait_bounds(dump, def.node, is_fn);
        if bounds.is_empty() {
            continue;
        }
        let args = identity_args(facts, w, tcx, def.id);
        let mut rw = Rw {
            d: dump,
            paths,
            w: &*w,
            facts,
            def: def.id,
            sites: vec![],
            values_only: def.kind == dk::IMPL,
            args,
            impl_self,
            memo,
        };
        let mut new_rows = vec![];
        for i in first..first + n {
            let p = rw.w.preds[i];
            match p.kind {
                concorde_ty::consts::pk::TRAIT if valid_list(tcx, p.a) => {
                    let l = tcx.list(p.a).to_vec();
                    if !l.iter().any(|&x| is_cand_arg_memo(tcx, x, memo)) {
                        continue;
                    }
                    let Some((b, ws)) = find_matching_trait_bound(dump, paths, tcx, &bounds, p.b, &l) else {
                        continue;
                    };
                    let nl = rw.walk_bound_args(tcx, &l, b, ws);
                    if nl != l {
                        new_rows.push((i, tcx.intern_list(&nl), p.b));
                    }
                }
                concorde_ty::consts::pk::PROJ if tcx.kind(p.a) == tk::ALIAS_PROJ => {
                    if !is_cand_arg_memo(tcx, p.a, memo) && !is_cand_arg_memo(tcx, p.b, memo) {
                        continue;
                    }
                    let item = tcx.ent(p.a)[1];
                    let name = rw.w.defs[item as usize].name;
                    let alias_args = tcx.list(tcx.ent(p.a)[2]).to_vec();
                    let Some((b, ws, term_node)) =
                        find_matching_proj_bound(dump, &bounds, name, &alias_args, p.b)
                    else {
                        continue;
                    };
                    let mut na = p.a;
                    let mut nb = p.b;
                    if let Some(tn) = term_node
                        && is_cand_arg_memo(tcx, nb, memo)
                    {
                        nb = rw.walk_kid(tcx, nb, tn);
                    }
                    if is_cand_arg_memo(tcx, na, memo) {
                        let new_a = rw.walk_bound_args(tcx, &alias_args, b, ws);
                        if new_a != alias_args {
                            na = tcx.alias(item, &new_a);
                        }
                    }
                    if na != p.a || nb != p.b {
                        new_rows.push((i, na, nb));
                    }
                }
                _ => {}
            }
        }
        sites.append(&mut rw.sites);
        for (i, a, b) in new_rows {
            w.preds[i].a = a;
            w.preds[i].b = b;
        }
    }
}

pub(super) fn opaque_bound_consts(
    dump: &Dump<'_>,
    paths: &PathRes<'_>,
    facts: &crate::facts::Facts,
    w: &mut World,
    tcx: &mut Tcx,
    memo: &[u8],
    sites: &mut Vec<(u32, u32)>,
) {
    for od in dump.defs.len()..w.defs.len() {
        let info = &w.defs[od];
        let (node, fd) = (info.node, info.parent);
        if info.kind != 0 || node == u32::MAX || dump.kind(node) != k::TY_IMPL || fd as usize >= w.defs.len() {
            continue;
        }
        if !matches!(w.kind(fd), dk::FN | dk::ASSOC_FN) {
            continue;
        }
        let (first, n) = (w.pred_first[od] as usize, w.pred_count[od] as usize);
        let any = (first..first + n).any(|i| {
            let p = w.preds[i];
            match p.kind {
                concorde_ty::consts::pk::TRAIT if valid_list(tcx, p.a) => {
                    tcx.list(p.a).iter().skip(1).any(|&x| is_cand_arg_memo(tcx, x, memo))
                }
                concorde_ty::consts::pk::PROJ => is_cand_arg_memo(tcx, p.b, memo),
                _ => false,
            }
        });
        if !any {
            continue;
        }
        let args = identity_args(facts, w, tcx, fd);
        let bounds: Vec<u32> = dump.children(node).into_iter().filter(|&c| dump.kind(c) == k::TRAIT_BOUND).collect();
        // (No impl's `Self` in a fn's opaque bounds.)
        let no_impls = concorde_cpu::FxMap::default();
        let mut rw = Rw {
            d: dump,
            paths,
            w: &*w,
            facts,
            def: fd,
            sites: vec![],
            values_only: false,
            args,
            impl_self: &no_impls,
            memo,
        };
        let mut new_rows = vec![];
        for i in first..first + n {
            let p = rw.w.preds[i];
            match p.kind {
                concorde_ty::consts::pk::TRAIT if valid_list(tcx, p.a) => {
                    let Some(&b) = bounds
                        .iter()
                        .find(|&&b| paths.get(b).is_some_and(|r| res::class(r) == res::DEF && res::payload(r) == p.b))
                    else {
                        continue;
                    };
                    let l = tcx.list(p.a).to_vec();
                    let nl = rw.walk_trait_args(tcx, &l, b);
                    if nl != l {
                        new_rows.push((i, tcx.intern_list(&nl), p.b));
                    }
                }
                concorde_ty::consts::pk::PROJ if tcx.kind(p.a) == tk::ALIAS_PROJ => {
                    let name = rw.w.defs[tcx.ent(p.a)[1] as usize].name;
                    let binding = bounds.iter().find_map(|&b| {
                        let seg = last_path_seg(dump, b)?;
                        dump.children(seg)
                            .into_iter()
                            .find(|&c| dump.kind(c) == k::ASSOC_BINDING && dump.payload(c) == name)
                    });
                    let Some(term) = binding.and_then(|ab| dump.children(ab).into_iter().last()) else { continue };
                    let nt = rw.walk(tcx, p.b, term);
                    if nt != p.b {
                        new_rows.push((i, p.a, nt));
                    }
                }
                _ => {}
            }
        }
        sites.append(&mut rw.sites);
        for (i, a, b) in new_rows {
            w.preds[i].a = a;
            w.preds[i].b = b;
        }
    }
}

