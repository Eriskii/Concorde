//! `items`: every definition after expansion and cfg, with the expansion that created it.

use rustc_hir::def::DefKind;
use rustc_hir::def_id::{DefId, LocalDefId};
use rustc_middle::ty::{self, GenericParamDefKind};
use rustc_span::def_id::DefIndex;

use super::ctx::Cx;
use super::defpath::{def_path, kind_str};
use super::out::Sink;

/// All local `LocalDefId`s, in creation order (does not run analysis, unlike `TyCtxt::iter_local_def_id`).
pub fn local_defs(cx: &Cx<'_>) -> Vec<LocalDefId> {
    let n = cx.tcx.definitions_untracked().num_definitions();
    (0..n).map(|i| LocalDefId { local_def_index: DefIndex::from_usize(i) }).collect()
}

/// Def kinds that `items` omits unless `--oracle-all-defs` (they are counted in `generics=` or belong to bodies).
fn hidden(k: DefKind) -> bool {
    use DefKind::*;
    matches!(k, TyParam | ConstParam | LifetimeParam | AnonConst | Closure | OpaqueTy | SyntheticCoroutineBody)
}

/// Whether `tcx.visibility` is defined for this kind.
pub fn has_vis(k: DefKind) -> bool {
    use DefKind::*;
    matches!(
        k,
        Mod | Struct
            | Union
            | Enum
            | Variant
            | Trait
            | TyAlias
            | ForeignTy
            | TraitAlias
            | AssocTy
            | Fn
            | Const { .. }
            | Static { .. }
            | Ctor(..)
            | AssocFn
            | AssocConst { .. }
            | Macro(_)
            | ExternCrate
            | Use
            | Field
    )
}

/// Whether `tcx.generics_of` is defined for this kind.
pub fn has_generics(k: DefKind) -> bool {
    use DefKind::*;
    matches!(
        k,
        Struct
            | Union
            | Enum
            | Trait
            | TraitAlias
            | TyAlias
            | ForeignTy
            | Fn
            | AssocFn
            | AssocTy
            | Const { .. }
            | AssocConst { .. }
            | Impl { .. }
            | Closure
    )
}

impl<'tcx> Cx<'tcx> {
    /// `pub`, `pub(crate)`, `pub(in path)` or `priv` (visible in the item's own module only).
    pub fn vis_str(&self, id: DefId) -> String {
        let tcx = self.tcx;
        match tcx.visibility(id) {
            ty::Visibility::Public => "pub".into(),
            ty::Visibility::Restricted(m) => {
                let m = m.to_def_id();
                if m.is_crate_root() {
                    "pub(crate)".into()
                } else if tcx.opt_parent(id).map(|p| self.enclosing_mod(p)) == Some(m) {
                    "priv".into()
                } else {
                    format!("pub(in {})", def_path(tcx, m))
                }
            }
        }
    }

    /// The module containing `id` (or `id` itself when it is a module).
    pub fn enclosing_mod(&self, id: DefId) -> DefId {
        let tcx = self.tcx;
        let mut cur = id;
        loop {
            if matches!(tcx.def_kind(cur), DefKind::Mod) {
                return cur;
            }
            match tcx.opt_parent(cur) {
                Some(p) => cur = p,
                None => return cur,
            }
        }
    }

    /// `L:T:C+P`: own lifetime, type and const params, then the parent's total.
    pub fn generics_str(&self, id: DefId) -> String {
        let g = self.tcx.generics_of(id);
        let (mut l, mut t, mut c) = (0, 0, 0);
        for p in &g.own_params {
            match p.kind {
                GenericParamDefKind::Lifetime => l += 1,
                GenericParamDefKind::Type { .. } => t += 1,
                GenericParamDefKind::Const { .. } => c += 1,
            }
        }
        format!("{l}:{t}:{c}+{}", g.parent_count)
    }

    /// `(expn label, macro descr, call-site span)` of the expansion that defined `id`, or dashes.
    pub fn origin(&self, id: LocalDefId) -> (String, String, String) {
        let e = self.tcx.expn_that_defined(id.to_def_id());
        if e == rustc_span::hygiene::ExpnId::root() {
            return (String::new(), String::new(), String::new());
        }
        let d = e.expn_data();
        (self.expn_label(e), d.kind.descr(), self.span(d.call_site))
    }
}

pub fn dump(cx: &Cx<'_>) -> Sink {
    let tcx = cx.tcx;
    let mut s = Sink::default();
    for id in local_defs(cx) {
        let kind = tcx.def_kind(id);
        if hidden(kind) && !cx.opts.all_defs {
            continue;
        }
        let did = id.to_def_id();
        let path = def_path(tcx, did);
        if !cx.keep(&path) {
            continue;
        }
        let vis = if has_vis(kind) { cx.vis_str(did) } else { String::new() };
        let generics = if has_generics(kind) { cx.generics_str(did) } else { String::new() };
        let module = cx.enclosing_mod(tcx.opt_parent(did).unwrap_or(did));
        let name_span = tcx.def_ident_span(did).map(|sp| cx.span(sp)).unwrap_or_default();
        let (expn, mac, call) = cx.origin(id);
        s.rec(
            "def",
            &path,
            &[
                ("kind", &kind_str(kind)),
                ("span", &cx.span(tcx.source_span(id))),
                ("name_span", &name_span),
                ("vis", &vis),
                ("generics", &generics),
                ("mod", &def_path(tcx, module)),
                ("expn", &expn),
                ("macro", &mac),
                ("call", &call),
            ],
        );
    }
    s
}
