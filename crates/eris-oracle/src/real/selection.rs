//! `instances`, part 2: `sel` (which impl or builtin provides a trait ref) and `proj` (associated types).

use std::cell::Cell;

use rustc_hir::attrs::lang_items::LangItem;
use rustc_middle::traits::{BuiltinImplSource, ImplSource};
use rustc_middle::ty::{self, GenericArgsRef, TraitRef, Ty};

use super::ctx::Cx;
use super::defpath::def_path;
use super::instances::guarded;

type Fields = Vec<(&'static str, String)>;

impl<'tcx> Cx<'tcx> {
    /// `<Self as Trait<Args>>` (args without `Self`; `<Self as Trait>` when there are none).
    fn trait_ref_key(&self, tr: TraitRef<'tcx>) -> String {
        let mut p = self.printer(false);
        p.out.push('<');
        p.arg(tr.args[0]);
        p.out.push_str(" as ");
        p.def_args(tr.def_id, &tr.args[1..]);
        p.out.push('>');
        p.out
    }

    /// The `sel` record of a trait ref: `codegen_select_candidate` in the fully monomorphized typing env.
    pub fn select(&self, tr: TraitRef<'tcx>, panics: &Cell<usize>) -> (String, Fields, Option<GenericArgsRef<'tcx>>) {
        let tcx = self.tcx;
        let env = ty::TypingEnv::fully_monomorphized();
        let (mut imp, mut imp_args, mut args) = (String::new(), String::new(), None);
        let src = match guarded(panics, || tcx.codegen_select_candidate(env.as_query_input(tr))) {
            Some(Ok(ImplSource::UserDefined(d))) => {
                imp = def_path(tcx, d.impl_def_id);
                imp_args = self.args(d.args);
                args = Some(d.args);
                "impl".to_string()
            }
            Some(Ok(ImplSource::Param(_))) => "param".into(),
            Some(Ok(ImplSource::Builtin(BuiltinImplSource::Object(_), _))) => "object".into(),
            Some(Ok(ImplSource::Builtin(..))) => format!("builtin:{}", self.builtin_detail(tr)),
            Some(Err(_)) | None => "none".into(),
        };
        (self.trait_ref_key(tr), vec![("src", src), ("impl", imp), ("impl_args", imp_args)], args)
    }

    /// What kind of compiler-provided impl a builtin selection is, from the trait (lang item) and the self type.
    fn builtin_detail(&self, tr: TraitRef<'tcx>) -> &'static str {
        let tcx = self.tcx;
        if tcx.trait_is_auto(tr.def_id) {
            return "auto";
        }
        let self_kind = tr.self_ty().kind();
        match tcx.as_lang_item(tr.def_id) {
            Some(LangItem::Sized | LangItem::MetaSized | LangItem::PointeeSized) => "sized",
            Some(LangItem::Copy) => "copy",
            Some(LangItem::Clone) => "clone",
            Some(LangItem::Tuple) => "tuple",
            Some(LangItem::PointeeTrait) => "pointee",
            Some(LangItem::DiscriminantKind) => "discriminant_kind",
            Some(LangItem::Destruct) => "destruct",
            Some(LangItem::Unsize) => "unsize",
            Some(
                LangItem::Fn
                | LangItem::FnMut
                | LangItem::FnOnce
                | LangItem::AsyncFn
                | LangItem::AsyncFnMut
                | LangItem::AsyncFnOnce,
            ) => match self_kind {
                ty::Closure(..) => "closure",
                ty::CoroutineClosure(..) => "async_closure",
                ty::FnPtr(..) => "fn_pointer",
                ty::FnDef(..) => "fn_def",
                _ => "other",
            },
            Some(LangItem::Future | LangItem::Iterator | LangItem::AsyncIterator)
                if matches!(self_kind, ty::Coroutine(..)) =>
            {
                "coroutine"
            }
            _ => "other",
        }
    }

    /// The `proj` records of a trait ref (key, text, type): every associated type without generics of its own, normalized.
    /// RPITIT types (`fn f() -> impl Trait` in a trait) are not nameable and are left out.
    pub fn projections(&self, tr: TraitRef<'tcx>, panics: &Cell<usize>) -> Vec<(String, String, Option<Ty<'tcx>>)> {
        let tcx = self.tcx;
        let env = ty::TypingEnv::fully_monomorphized();
        let mut out = Vec::new();
        for item in tcx.associated_items(tr.def_id).in_definition_order() {
            if !item.is_type() || item.is_impl_trait_in_trait() || !tcx.generics_of(item.def_id).own_params.is_empty() {
                continue;
            }
            let mut p = self.printer(false);
            p.projection(item.def_id, tr.args);
            let alias = Ty::new_projection(tcx, ty::IsRigid::No, item.def_id, tr.args);
            let norm = guarded(panics, || tcx.try_normalize_erasing_regions(env, ty::Unnormalized::new_wip(alias)))
                .and_then(Result::ok);
            out.push((p.out, norm.map_or_else(|| "{error}".to_string(), |t| self.ty(t)), norm));
        }
        out
    }
}
