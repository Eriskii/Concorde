//! `sigs`: fn signatures, ADT fields, impl headers, trait supertraits, assoc items, predicates.

use rustc_hir::def::DefKind;
use rustc_hir::def_id::DefId;
use rustc_middle::ty::{self, AssocContainer, AssocKind, AssocTypeData};

use super::ctx::Cx;
use super::defpath::{def_path, kind_str};
use super::items::{has_generics, has_vis, local_defs};
use super::out::Sink;

impl<'tcx> Cx<'tcx> {
    /// `container`, `trait_item` fields for an associated item.
    fn assoc_fields(&self, id: DefId) -> Vec<(&'static str, String)> {
        let a = self.tcx.associated_item(id);
        let (c, ti) = match a.container {
            AssocContainer::Trait => ("trait", String::new()),
            AssocContainer::InherentImpl => ("inherent-impl", String::new()),
            AssocContainer::TraitImpl(Ok(t)) => ("trait-impl", def_path(self.tcx, t)),
            AssocContainer::TraitImpl(Err(_)) => ("trait-impl", "{error}".into()),
        };
        let mut v = vec![("container", c.to_string()), ("trait_item", ti)];
        if let AssocKind::Fn { has_self, .. } = a.kind {
            v.push(("has_self", has_self.to_string()));
        }
        let d = if a.container == AssocContainer::InherentImpl {
            String::new()
        } else {
            match self.tcx.defaultness(id) {
                rustc_hir::Defaultness::Final => String::new(),
                rustc_hir::Defaultness::Default { has_value } => {
                    format!("default{}", if has_value { "" } else { "-novalue" })
                }
            }
        };
        v.push(("default", d));
        v
    }

    /// Whether `type_of` is defined for this associated type / const.
    fn assoc_has_type(&self, id: DefId) -> bool {
        let a = self.tcx.associated_item(id);
        if matches!(a.kind, AssocKind::Type { data: AssocTypeData::Rpitit(_) }) {
            return false;
        }
        match a.container {
            AssocContainer::Trait => self.tcx.defaultness(id).has_value(),
            _ => true,
        }
    }

    fn type_of_str(&self, id: DefId) -> String {
        self.ty_r(self.tcx.type_of(id).instantiate_identity().skip_norm_wip())
    }
}

/// Emits `pred` records for the item's own where-clauses and bounds (implicit `Sized` included).
fn preds(cx: &Cx<'_>, s: &mut Sink, id: DefId, path: &str) {
    for (c, _) in cx.tcx.explicit_clauses_of(id).clauses {
        s.rec("pred", path, &[("p", &cx.clause_str(*c))]);
    }
}

pub fn dump(cx: &Cx<'_>) -> Sink {
    let tcx = cx.tcx;
    let mut s = Sink::default();
    for lid in local_defs(cx) {
        let kind = tcx.def_kind(lid);
        let id = lid.to_def_id();
        let sig_kind = matches!(
            kind,
            DefKind::Struct
                | DefKind::Union
                | DefKind::Enum
                | DefKind::Trait
                | DefKind::TraitAlias
                | DefKind::TyAlias
                | DefKind::ForeignTy
                | DefKind::Fn
                | DefKind::AssocFn
                | DefKind::AssocTy
                | DefKind::Const { .. }
                | DefKind::AssocConst { .. }
                | DefKind::Static { .. }
                | DefKind::Impl { .. }
                | DefKind::OpaqueTy
        );
        if !sig_kind {
            continue;
        }
        let path = def_path(tcx, id);
        if !cx.keep(&path) {
            continue;
        }
        let params = if has_generics(kind) { cx.params_str(id) } else { String::new() };
        let vis = if has_vis(kind) { cx.vis_str(id) } else { String::new() };
        let k = kind_str(kind);
        match kind {
            DefKind::Struct | DefKind::Union | DefKind::Enum => {
                let adt = tcx.adt_def(id);
                let r = adt.repr();
                let mut repr = Vec::new();
                if r.c() {
                    repr.push("C".to_string());
                }
                if r.transparent() {
                    repr.push("transparent".into());
                }
                if let Some(p) = r.pack {
                    repr.push(format!("packed({})", p.bytes()));
                }
                if let Some(a) = r.align {
                    repr.push(format!("align({})", a.bytes()));
                }
                if r.simd() {
                    repr.push("simd".into());
                }
                match r.int {
                    Some(rustc_abi::IntegerType::Pointer(signed)) => {
                        repr.push(if signed { "isize" } else { "usize" }.to_string())
                    }
                    Some(rustc_abi::IntegerType::Fixed(i, signed)) => {
                        repr.push(format!("{}{}", if signed { 'i' } else { 'u' }, i.size().bits()))
                    }
                    None => {}
                }
                s.rec(
                    "adt",
                    &path,
                    &[
                        ("kind", &k),
                        ("vis", &vis),
                        ("params", &params),
                        ("repr", &repr.join(",")),
                        ("variants", &adt.variants().len().to_string()),
                    ],
                );
                preds(cx, &mut s, id, &path);
                let discrs: Vec<String> = if kind == DefKind::Enum {
                    adt.discriminants(tcx).map(|(_, d)| d.to_string()).collect()
                } else {
                    Vec::new()
                };
                for (vi, v) in adt.variants().iter_enumerated() {
                    if kind == DefKind::Enum {
                        let ctor = match v.ctor_kind() {
                            Some(rustc_hir::def::CtorKind::Fn) => "fn",
                            Some(rustc_hir::def::CtorKind::Const) => "const",
                            None => "",
                        };
                        s.rec(
                            "variant",
                            &def_path(tcx, v.def_id),
                            &[
                                ("index", &vi.as_u32().to_string()),
                                ("discr", discrs.get(vi.as_usize()).map(String::as_str).unwrap_or("")),
                                ("ctor", ctor),
                                ("fields", &v.fields.len().to_string()),
                            ],
                        );
                    }
                    for f in &v.fields {
                        s.rec(
                            "field",
                            &def_path(tcx, f.did),
                            &[("ty", &cx.type_of_str(f.did)), ("vis", &cx.vis_str(f.did))],
                        );
                    }
                }
            }
            DefKind::Fn | DefKind::AssocFn => {
                let sig = tcx.fn_sig(id).instantiate_identity().skip_norm_wip();
                let mut p = cx.printer(true);
                p.poly_sig(sig);
                let mut quals = Vec::new();
                if tcx.is_const_fn(id) {
                    quals.push("const");
                }
                if tcx.asyncness(id).is_async() {
                    quals.push("async");
                }
                let mut f: Vec<(&str, String)> =
                    vec![("sig", p.out), ("params", params), ("quals", quals.join(",")), ("vis", vis)];
                if kind == DefKind::AssocFn {
                    f.extend(cx.assoc_fields(id));
                }
                let f: Vec<(&str, &str)> = f.iter().map(|(a, b)| (*a, b.as_str())).collect();
                s.rec(&k, &path, &f);
                preds(cx, &mut s, id, &path);
            }
            DefKind::Impl { of_trait } => {
                let self_ty = cx.ty_r(tcx.type_of(id).instantiate_identity().skip_norm_wip());
                let (tr, pol, quals) = if of_trait {
                    let h = tcx.impl_trait_header(id);
                    let t = h.trait_ref.instantiate_identity().skip_norm_wip();
                    let mut p = cx.printer(true);
                    p.trait_ref_tail(t);
                    let mut q = Vec::new();
                    if h.safety == rustc_hir::Safety::Unsafe {
                        q.push("unsafe");
                    }
                    if !matches!(h.constness, rustc_hir::Constness::NotConst) {
                        q.push("const");
                    }
                    let pol = if h.polarity == ty::ImplPolarity::Positive { "pos" } else { "neg" };
                    (p.out, pol.to_string(), q.join(","))
                } else {
                    (String::new(), String::new(), String::new())
                };
                s.rec(
                    "impl",
                    &path,
                    &[("self", &self_ty), ("trait", &tr), ("polarity", &pol), ("quals", &quals), ("params", &params)],
                );
                preds(cx, &mut s, id, &path);
            }
            DefKind::Trait | DefKind::TraitAlias => {
                let mut q = Vec::new();
                if tcx.trait_is_auto(id) {
                    q.push("auto");
                }
                if tcx.trait_def(id).safety == rustc_hir::Safety::Unsafe {
                    q.push("unsafe");
                }
                s.rec("trait", &path, &[("kind", &k), ("vis", &vis), ("params", &params), ("quals", &q.join(","))]);
                preds(cx, &mut s, id, &path);
                for (c, _) in tcx.explicit_super_clauses_of(id).skip_binder() {
                    s.rec("super", &path, &[("p", &cx.clause_str(*c))]);
                }
            }
            DefKind::TyAlias | DefKind::ForeignTy => {
                let ty = if kind == DefKind::TyAlias { cx.type_of_str(id) } else { String::new() };
                s.rec("alias", &path, &[("kind", &k), ("vis", &vis), ("params", &params), ("ty", &ty)]);
                preds(cx, &mut s, id, &path);
            }
            DefKind::AssocTy => {
                let ty = if cx.assoc_has_type(id) { cx.type_of_str(id) } else { String::new() };
                let mut f: Vec<(&str, String)> = vec![("ty", ty), ("params", params), ("vis", vis)];
                f.extend(cx.assoc_fields(id));
                let f: Vec<(&str, &str)> = f.iter().map(|(a, b)| (*a, b.as_str())).collect();
                s.rec("assoc_ty", &path, &f);
                preds(cx, &mut s, id, &path);
                if tcx.associated_item(id).container == AssocContainer::Trait {
                    for (c, _) in tcx.explicit_item_bounds(id).skip_binder() {
                        s.rec("bound", &path, &[("p", &cx.clause_str(*c))]);
                    }
                }
            }
            DefKind::OpaqueTy => {
                for (c, _) in tcx.explicit_item_bounds(id).skip_binder() {
                    s.rec("bound", &path, &[("p", &cx.clause_str(*c))]);
                }
            }
            DefKind::Const { .. } | DefKind::Static { .. } | DefKind::AssocConst { .. } => {
                let assoc = kind == (DefKind::AssocConst { is_type_const: false })
                    || matches!(kind, DefKind::AssocConst { .. });
                let ty = if !assoc || cx.assoc_has_type(id) { cx.type_of_str(id) } else { String::new() };
                let mut f: Vec<(&str, String)> = vec![("ty", ty), ("vis", vis)];
                if assoc {
                    f.push(("params", params));
                    f.extend(cx.assoc_fields(id));
                }
                let f: Vec<(&str, &str)> = f.iter().map(|(a, b)| (*a, b.as_str())).collect();
                s.rec(&k, &path, &f);
            }
            _ => {}
        }
    }
    s
}
