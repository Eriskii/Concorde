//! Canonical def paths: `krate::seg::seg`, with rustc's own disambiguators.
//!
//! Named segments print their name, plus `#N` when N > 0; anonymous ones print `{kind#N}` (`{impl#3}`,
//! `{closure#0}`); macros print `name!`. Foreign crates use their crate name. See FORMAT.md.

use rustc_hir::def_id::DefId;
use rustc_hir::definitions::DefPathData;
use rustc_middle::ty::TyCtxt;

pub fn def_path(tcx: TyCtxt<'_>, id: DefId) -> String {
    let path = tcx.def_path(id);
    let mut s = tcx.crate_name(path.krate).to_string();
    for seg in &path.data {
        s.push_str("::");
        s.push_str(seg.as_sym(true).as_str());
        if matches!(seg.data, DefPathData::MacroNs(_)) {
            s.push('!');
        }
    }
    s
}

use rustc_hir::def::{CtorKind, CtorOf, DefKind};

/// Short stable name of a `DefKind` (the `kind=` field).
pub fn kind_str(k: DefKind) -> String {
    use DefKind::*;
    match k {
        Mod => "mod".into(),
        Struct => "struct".into(),
        Union => "union".into(),
        Enum => "enum".into(),
        Variant => "variant".into(),
        Trait => "trait".into(),
        TyAlias => "ty_alias".into(),
        ForeignTy => "foreign_ty".into(),
        TraitAlias => "trait_alias".into(),
        AssocTy => "assoc_ty".into(),
        TyParam => "ty_param".into(),
        Fn => "fn".into(),
        Const { .. } => "const".into(),
        ConstParam => "const_param".into(),
        Static { mutability, nested, .. } => {
            let m = if mutability.is_mut() { "static_mut" } else { "static" };
            if nested { format!("nested_{m}") } else { m.into() }
        }
        Ctor(of, kind) => format!(
            "ctor:{}:{}",
            match of {
                CtorOf::Struct => "struct",
                CtorOf::Variant => "variant",
            },
            match kind {
                CtorKind::Fn => "fn",
                CtorKind::Const => "const",
            }
        ),
        AssocFn => "assoc_fn".into(),
        AssocConst { .. } => "assoc_const".into(),
        Macro(kinds) => {
            let mut v = Vec::new();
            if kinds.contains(rustc_hir::def::MacroKinds::BANG) {
                v.push("bang");
            }
            if kinds.contains(rustc_hir::def::MacroKinds::ATTR) {
                v.push("attr");
            }
            if kinds.contains(rustc_hir::def::MacroKinds::DERIVE) {
                v.push("derive");
            }
            format!("macro:{}", v.join("+"))
        }
        ExternCrate => "extern_crate".into(),
        Use => "use".into(),
        ForeignMod => "foreign_mod".into(),
        AnonConst => "anon_const".into(),
        OpaqueTy => "opaque_ty".into(),
        Field => "field".into(),
        LifetimeParam => "lifetime_param".into(),
        GlobalAsm => "global_asm".into(),
        Impl { of_trait } => if of_trait { "impl:trait" } else { "impl:inherent" }.into(),
        Closure => "closure".into(),
        SyntheticCoroutineBody => "synthetic_coroutine_body".into(),
    }
}

/// The item's name, or its last def path segment when it has none (RPITIT assoc types, closures).
pub fn name_of(tcx: TyCtxt<'_>, id: DefId) -> String {
    match tcx.opt_item_name(id) {
        Some(n) => n.to_string(),
        None => tcx.def_path(id).data.last().map(|s| s.as_sym(true).to_string()).unwrap_or_default(),
    }
}
