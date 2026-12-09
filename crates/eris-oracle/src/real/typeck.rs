//! `typeck`: per body, the type of every expression and pattern, callee resolutions with generic args,
//! adjustments, closure kinds and captures. Read straight from `TypeckResults`.

use rustc_hir::def::{DefKind, Res};
use rustc_hir::def_id::LocalDefId;
use rustc_hir::{ExprKind, HirId, ItemLocalId, Node, PatKind};
use rustc_middle::ty::UpvarCapture;
use rustc_middle::ty::{self, Ty, TypeckResults};

use super::ctx::Cx;
use super::defpath::{def_path, kind_str};
use super::nodes::node_label;
use super::out::Sink;

/// All typeck roots (fns, consts, statics, anon consts; closures belong to their root).
fn roots(cx: &Cx<'_>) -> Vec<LocalDefId> {
    let tcx = cx.tcx;
    let mut v: Vec<LocalDefId> = tcx.hir_body_owners().filter(|d| !tcx.is_typeck_child(d.to_def_id())).collect();
    v.sort_by_key(|d| d.local_def_index.as_u32());
    v
}

fn callee_res<'tcx>(
    r: &TypeckResults<'tcx>,
    node: Node<'tcx>,
    id: HirId,
) -> Option<(DefKind, rustc_hir::def_id::DefId)> {
    if let Some(d) = r.type_dependent_def(id) {
        return Some(d);
    }
    let q = match node {
        Node::Expr(e) => match &e.kind {
            ExprKind::Path(q) => q,
            ExprKind::Struct(q, ..) => *q,
            _ => return None,
        },
        Node::Pat(p) => match &p.kind {
            PatKind::Struct(q, ..) | PatKind::TupleStruct(q, ..) => q,
            _ => return None,
        },
        _ => return None,
    };
    match r.qpath_res(q, id) {
        Res::Def(k, d) if !matches!(k, DefKind::Mod | DefKind::TyParam | DefKind::ConstParam) => Some((k, d)),
        _ => None,
    }
}

fn body_dump(cx: &Cx<'_>, s: &mut Sink, root: LocalDefId) {
    let tcx = cx.tcx;
    let results = tcx.typeck(root);
    let body = def_path(tcx, root.to_def_id());
    let owner = results.hir_owner;
    let at = |l: ItemLocalId| HirId { owner, local_id: l };
    let mut closures: Vec<LocalDefId> = Vec::new();

    let ntypes = results.node_types().items_in_stable_order();
    s.rec(
        "body",
        &body,
        &[
            ("kind", &kind_str(tcx.def_kind(root))),
            ("nodes", &ntypes.len().to_string()),
            ("errors", &results.tainted_by_errors.is_some().to_string()),
        ],
    );
    for (l, ty) in ntypes.into_iter().map(|(l, t)| (l, *t)) {
        let id = at(l);
        let node = tcx.hir_node(id);
        let (tag, kind) = node_label(node);
        let key = format!("{body}@{}", cx.span(tcx.hir_span(id)));
        let mut f: Vec<(&str, String)> = vec![("kind", kind.to_string()), ("ty", cx.ty(ty))];
        if let Node::Expr(e) = node
            && let ExprKind::Field(..) = e.kind
            && let Some(i) = results.opt_field_index(id)
        {
            f.push(("field", i.as_u32().to_string()));
        }
        if let Node::Pat(_) = node
            && let Some(bm) = results.pat_binding_modes().get(id)
        {
            let by = match bm.0 {
                rustc_ast::ByRef::No => "move",
                rustc_ast::ByRef::Yes(..) => "ref",
            };
            f.push(("mode", format!("{by}{}", if bm.1.is_mut() { " mut" } else { "" })));
        }
        let is_closure_expr = matches!(node, Node::Expr(e) if matches!(e.kind, ExprKind::Closure(_)));
        if let (true, ty::Closure(d, args)) = (is_closure_expr, *ty.kind()) {
            if let Some(d) = d.as_local() {
                closures.push(d);
            }
            let c = args.as_closure();
            let kind = match c.kind() {
                ty::ClosureKind::Fn => "Fn",
                ty::ClosureKind::FnMut => "FnMut",
                ty::ClosureKind::FnOnce => "FnOnce",
            };
            let sig = c.sig().skip_binder();
            let inputs: Vec<Ty<'_>> = match sig.inputs()[0].kind() {
                ty::Tuple(ts) => ts.iter().collect(),
                _ => vec![sig.inputs()[0]],
            };
            let mut p = cx.printer(false);
            p.out.push_str("fn(");
            p.ty_list(&inputs);
            p.out.push(')');
            if !sig.output().is_unit() {
                p.out.push_str(" -> ");
                p.ty(sig.output());
            }
            s.rec("closure", &key, &[("def", &def_path(tcx, d)), ("kind", kind), ("sig", &p.out)]);
        }
        let f: Vec<(&str, &str)> = f.iter().map(|(a, b)| (*a, b.as_str())).collect();
        s.rec(tag, &key, &f);

        if let Some((dk, did)) = callee_res(results, node, id) {
            let args = results.node_args_opt(id).map(|a| cx.args(a)).unwrap_or_default();
            s.rec(
                "callee",
                &key,
                &[("kind", kind), ("def", &def_path(tcx, did)), ("def_kind", &kind_str(dk)), ("args", &args)],
            );
        }
    }
    for (l, adjs) in results.adjustments().items_in_stable_order() {
        let id = at(l);
        let (_, kind) = node_label(tcx.hir_node(id));
        let key = format!("{body}@{}", cx.span(tcx.hir_span(id)));
        if adjs.is_empty() {
            continue;
        }
        let steps: Vec<String> = adjs.iter().map(|a| cx.adjust_str(a)).collect();
        s.rec("adjust", &key, &[("kind", kind), ("steps", &steps.join("; "))]);
    }
    for (l, adjs) in results.pat_adjustments().items_in_stable_order() {
        let id = at(l);
        let key = format!("{body}@{}", cx.span(tcx.hir_span(id)));
        let steps: Vec<String> = adjs.iter().map(|a| cx.ty(a.source)).collect();
        s.rec("pat_adjust", &key, &[("peeled", &steps.join("; "))]);
    }
    closures.sort_by_key(|d| d.local_def_index.as_u32());
    closures.dedup();
    for c in closures {
        let cpath = def_path(tcx, c.to_def_id());
        for (i, cp) in results.closure_min_captures_flattened(c).enumerate() {
            let kind = match cp.info.capture_kind {
                UpvarCapture::ByValue => "value",
                UpvarCapture::ByUse => "use",
                UpvarCapture::ByRef(ty::BorrowKind::Immutable) => "ref",
                UpvarCapture::ByRef(ty::BorrowKind::UniqueImmutable) => "ref_unique",
                UpvarCapture::ByRef(ty::BorrowKind::Mutable) => "ref_mut",
            };
            s.rec(
                "capture",
                &cpath,
                &[
                    ("index", &i.to_string()),
                    ("place", &cp.to_string(tcx)),
                    ("kind", kind),
                    ("ty", &cx.ty(cp.place.ty())),
                ],
            );
        }
    }
}

pub fn dump(cx: &Cx<'_>) -> Sink {
    // rustc type-checks items (type collection, well-formedness) before bodies; anon consts in generic args
    // need their parent's lowering done first.
    cx.tcx.ensure_ok().check_type_wf(());
    let mut s = Sink::default();
    for root in roots(cx) {
        if !cx.keep(&def_path(cx.tcx, root.to_def_id())) {
            continue;
        }
        body_dump(cx, &mut s, root);
    }
    s
}
