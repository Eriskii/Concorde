//! The canonical type syntax (specified in FORMAT.md). One printer for types, consts and generic args.

use rustc_abi::ExternAbi;
use rustc_hir::Safety;
use rustc_hir::def_id::DefId;
use rustc_middle::ty::{
    self, Const, ConstKind, GenericArg, GenericArgKind, Region, Ty, TyCtxt, TypeFoldable, TypeVisitableExt,
};

use super::ctx::Cx;
use super::defpath::{def_path, name_of};

/// Whether `v` is fully concrete (no params, inference vars, placeholders, escaping bound vars, or errors).
pub fn is_concrete<'tcx, T: TypeVisitableExt<TyCtxt<'tcx>>>(v: T) -> bool {
    !(v.has_param() || v.has_infer() || v.has_placeholders() || v.has_escaping_bound_vars() || v.references_error())
}

/// Normalizes `v` in `TypingEnv::fully_monomorphized()`, erasing regions.
pub fn norm_mono<'tcx, T: TypeFoldable<TyCtxt<'tcx>>>(tcx: TyCtxt<'tcx>, v: T) -> Option<T> {
    tcx.try_normalize_erasing_regions(ty::TypingEnv::fully_monomorphized(), ty::Unnormalized::new_wip(v)).ok()
}

pub fn closure_kind_str(k: ty::ClosureKind) -> &'static str {
    match k {
        ty::ClosureKind::Fn => "Fn",
        ty::ClosureKind::FnMut => "FnMut",
        ty::ClosureKind::FnOnce => "FnOnce",
    }
}

pub struct TyPrinter<'tcx> {
    pub tcx: TyCtxt<'tcx>,
    /// Print lifetimes (`&'a T`, `Foo<'a>`, `for<'a>`); otherwise they are left out entirely.
    pub regions: bool,
    pub out: String,
}

impl<'tcx> Cx<'tcx> {
    /// A type with regions erased from the text (typeck, mono).
    pub fn ty(&self, t: Ty<'tcx>) -> String {
        let mut p = TyPrinter { tcx: self.tcx, regions: false, out: String::new() };
        p.ty(t);
        p.out
    }

    /// A type with its lifetimes (signatures, impl headers).
    pub fn ty_r(&self, t: Ty<'tcx>) -> String {
        let mut p = TyPrinter { tcx: self.tcx, regions: true, out: String::new() };
        p.ty(t);
        p.out
    }

    /// `[A, B]`-style list of generic args, comma separated without brackets; regions omitted.
    pub fn args(&self, args: &[GenericArg<'tcx>]) -> String {
        let mut p = TyPrinter { tcx: self.tcx, regions: false, out: String::new() };
        p.arg_list(args, "", "");
        p.out
    }

    /// A printer for callers that build bigger strings (predicates, trait refs).
    pub fn printer(&self, regions: bool) -> TyPrinter<'tcx> {
        TyPrinter { tcx: self.tcx, regions, out: String::new() }
    }
}

impl<'tcx> TyPrinter<'tcx> {
    fn w(&mut self, s: &str) {
        self.out.push_str(s);
    }

    pub fn def(&mut self, id: DefId) {
        let s = def_path(self.tcx, id);
        self.w(&s);
    }

    /// `path<args>` (angle brackets only when there is something to print).
    pub fn def_args(&mut self, id: DefId, args: &[GenericArg<'tcx>]) {
        self.def(id);
        self.arg_list(args, "<", ">");
    }

    /// Prints the generic args that survive the region setting, between `open` and `close`.
    pub fn arg_list(&mut self, args: &[GenericArg<'tcx>], open: &str, close: &str) {
        let regions = self.regions;
        let keep: Vec<_> =
            args.iter().copied().filter(|a| regions || !matches!(a.kind(), GenericArgKind::Lifetime(_))).collect();
        if keep.is_empty() {
            return;
        }
        self.w(open);
        for (i, a) in keep.iter().enumerate() {
            if i > 0 {
                self.w(", ");
            }
            self.arg(*a);
        }
        self.w(close);
    }

    pub fn term(&mut self, t: ty::Term<'tcx>) {
        match t.kind() {
            ty::TermKind::Ty(t) => self.ty(t),
            ty::TermKind::Const(c) => self.konst(c),
        }
    }

    pub fn fn_sig_parts(
        &mut self,
        safety: Safety,
        abi: ExternAbi,
        inputs: &[Ty<'tcx>],
        c_variadic: bool,
        output: Ty<'tcx>,
    ) {
        if safety == Safety::Unsafe {
            self.w("unsafe ");
        }
        if abi != ExternAbi::Rust {
            self.w(&format!("extern \"{}\" ", abi.as_str()));
        }
        self.w("fn(");
        self.ty_list(inputs);
        if c_variadic {
            self.w(if inputs.is_empty() { "..." } else { ", ..." });
        }
        self.w(")");
        if !output.is_unit() {
            self.w(" -> ");
            self.ty(output);
        }
    }

    pub fn arg(&mut self, a: GenericArg<'tcx>) {
        match a.kind() {
            GenericArgKind::Lifetime(r) => self.region(r),
            GenericArgKind::Type(t) => self.ty(t),
            GenericArgKind::Const(c) => self.konst(c),
        }
    }

    pub fn region(&mut self, r: Region<'tcx>) {
        let s = match r.kind() {
            ty::ReStatic => "'static".to_string(),
            ty::ReEarlyParam(e) => e.name.to_string(),
            ty::ReBound(_, b) => match b.kind {
                ty::BoundRegionKind::Named(d) => name_of(self.tcx, d),
                ty::BoundRegionKind::NamedForPrinting(n) => n.to_string(),
                _ => "'_".into(),
            },
            ty::ReLateParam(l) => match l.kind {
                ty::LateParamRegionKind::Named(d) => name_of(self.tcx, d),
                _ => "'_".into(),
            },
            ty::ReError(_) => "'{error}".into(),
            _ => "'_".into(),
        };
        self.w(&s);
    }

    pub fn ty(&mut self, t: Ty<'tcx>) {
        match *t.kind() {
            ty::Bool => self.w("bool"),
            ty::Char => self.w("char"),
            ty::Str => self.w("str"),
            ty::Never => self.w("!"),
            ty::Int(i) => self.w(i.name_str()),
            ty::Uint(u) => self.w(u.name_str()),
            ty::Float(f) => self.w(f.name_str()),
            ty::Adt(def, args) => self.def_args(def.did(), args),
            ty::Foreign(d) => self.def(d),
            ty::Array(t, n) => {
                self.w("[");
                self.ty(t);
                self.w("; ");
                self.konst(n);
                self.w("]");
            }
            ty::Pat(t, _) => {
                self.w("{pattern ");
                self.ty(t);
                self.w("}");
            }
            ty::Slice(t) => {
                self.w("[");
                self.ty(t);
                self.w("]");
            }
            ty::RawPtr(t, m) => {
                self.w(if m.is_mut() { "*mut " } else { "*const " });
                self.ty(t);
            }
            ty::Ref(r, t, m) => {
                self.w("&");
                if self.regions {
                    self.region(r);
                    self.w(" ");
                }
                if m.is_mut() {
                    self.w("mut ");
                }
                self.ty(t);
            }
            ty::FnDef(d, args) => {
                self.w("{fn ");
                match args.no_bound_vars() {
                    Some(args) => self.def_args(d, args),
                    None => self.def(d),
                }
                self.w("}");
            }
            ty::FnPtr(sig, hdr) => {
                if self.regions {
                    self.binder_vars(sig.bound_vars());
                }
                let sig = sig.skip_binder();
                self.fn_sig_parts(hdr.safety(), hdr.abi(), sig.inputs(), hdr.c_variadic(), sig.output());
            }
            ty::UnsafeBinder(_) => self.w("{unsafe-binder}"),
            ty::Dynamic(preds, r) => {
                self.w("dyn ");
                let mut first = true;
                if let Some(p) = preds.principal() {
                    let p = p.skip_binder();
                    self.def(p.def_id);
                    let proj: Vec<_> = preds.projection_bounds().collect();
                    let mut items: Vec<String> = Vec::new();
                    for a in p.args.iter().filter(|a| self.regions || !matches!(a.kind(), GenericArgKind::Lifetime(_)))
                    {
                        let mut sub = TyPrinter { tcx: self.tcx, regions: self.regions, out: String::new() };
                        sub.arg(a);
                        items.push(sub.out);
                    }
                    let mut binds: Vec<String> = Vec::new();
                    for b in proj {
                        let b = b.skip_binder();
                        let mut sub = TyPrinter { tcx: self.tcx, regions: self.regions, out: String::new() };
                        sub.w(&name_of(self.tcx, b.def_id));
                        sub.w(" = ");
                        sub.term(b.term);
                        binds.push(sub.out);
                    }
                    binds.sort();
                    items.extend(binds);
                    if !items.is_empty() {
                        self.w("<");
                        self.w(&items.join(", "));
                        self.w(">");
                    }
                    first = false;
                }
                let mut autos: Vec<String> = preds.auto_traits().map(|d| def_path(self.tcx, d)).collect();
                autos.sort();
                for a in autos {
                    if !first {
                        self.w(" + ");
                    }
                    first = false;
                    self.w(&a);
                }
                if self.regions {
                    let mut sub = TyPrinter { tcx: self.tcx, regions: true, out: String::new() };
                    sub.region(r);
                    if sub.out != "'_" {
                        self.w(" + ");
                        self.w(&sub.out);
                    }
                }
            }
            ty::Closure(d, args) => {
                self.w("{closure ");
                self.def_args(d, args.as_closure().parent_args());
                self.w("}");
            }
            ty::CoroutineClosure(d, args) => {
                self.w("{async-closure ");
                self.def_args(d, args.as_coroutine_closure().parent_args());
                self.w("}");
            }
            ty::Coroutine(d, args) => {
                self.w("{coroutine ");
                self.def_args(d, args.as_coroutine().parent_args());
                self.w("}");
            }
            ty::CoroutineWitness(d, _) => {
                self.w("{coroutine-witness ");
                self.def(d);
                self.w("}");
            }
            ty::Tuple(tys) => {
                self.w("(");
                self.ty_list(tys);
                if tys.len() == 1 {
                    self.w(",");
                }
                self.w(")");
            }
            ty::Alias(_, a) => self.alias(a),
            ty::Param(p) => self.w(p.name.as_str()),
            ty::Bound(_, b) => self.w(&format!("{{bound {}}}", b.var.as_u32())),
            ty::Placeholder(_) => self.w("{placeholder}"),
            ty::Infer(_) => self.w("_"),
            ty::Error(_) => self.w("{error}"),
        }
    }

    fn alias(&mut self, a: ty::AliasTy<'tcx>) {
        match a.kind {
            ty::AliasTyKind::Projection { def_id } => self.projection(def_id, a.args),
            ty::AliasTyKind::Inherent { def_id }
            | ty::AliasTyKind::Free { def_id }
            | ty::AliasTyKind::Opaque { def_id } => {
                let tag = match a.kind {
                    ty::AliasTyKind::Inherent { .. } => "inherent",
                    ty::AliasTyKind::Free { .. } => "alias",
                    _ => "opaque",
                };
                self.w(&format!("{{{tag} "));
                self.def_args(def_id, a.args);
                self.w("}");
            }
        }
    }

    pub fn ty_list(&mut self, tys: &[Ty<'tcx>]) {
        for (i, t) in tys.iter().enumerate() {
            if i > 0 {
                self.w(", ");
            }
            self.ty(*t);
        }
    }

    /// `for<'a, 'b> ` for the named late-bound regions of a binder (elided `'_` ones are left out).
    pub fn binder_vars(&mut self, vars: &'tcx ty::List<ty::BoundVariableKind<'tcx>>) {
        let names: Vec<String> = vars
            .iter()
            .filter_map(|v| match v {
                ty::BoundVariableKind::Region(ty::BoundRegionKind::Named(d)) => Some(name_of(self.tcx, d)),
                ty::BoundVariableKind::Region(ty::BoundRegionKind::NamedForPrinting(n)) => Some(n.to_string()),
                _ => None,
            })
            .filter(|n| n != "'_")
            .collect();
        if !names.is_empty() {
            self.w(&format!("for<{}> ", names.join(", ")));
        }
    }

    pub fn konst(&mut self, c: Const<'tcx>) {
        match c.kind() {
            ConstKind::Param(p) => self.w(p.name.as_str()),
            ConstKind::Infer(_) => self.w("_"),
            ConstKind::Bound(..) => self.w("{bound-const}"),
            ConstKind::Placeholder(_) => self.w("{placeholder-const}"),
            ConstKind::Error(_) => self.w("{const-error}"),
            ConstKind::Expr(_) => self.w("{const-expr}"),
            // A non-generic unevaluated const (`[u8; sq(3)]`) prints as its value, like a stage that evaluates it.
            ConstKind::Alias(..) if let Some(v) = self.evaluate(c) => {
                let s = self.value(v);
                self.w(&s);
            }
            ConstKind::Alias(_, a) => {
                let id = match a.kind {
                    ty::AliasConstKind::Projection { def_id }
                    | ty::AliasConstKind::Inherent { def_id }
                    | ty::AliasConstKind::Free { def_id }
                    | ty::AliasConstKind::Anon { def_id } => def_id,
                };
                self.w("{const ");
                self.def_args(id, a.args);
                self.w("}");
            }
            ConstKind::Value(v) => {
                let s = self.value(v);
                self.w(&s);
            }
        }
    }

    /// The value of a const that mentions no generic params, if it evaluates.
    fn evaluate(&self, c: Const<'tcx>) -> Option<ty::Value<'tcx>> {
        (!c.has_non_region_param()).then(|| norm_mono(self.tcx, c)?.try_to_value()).flatten()
    }

    /// A scalar const value in Rust syntax; anything structured prints as `{const-value}`.
    fn value(&self, v: ty::Value<'tcx>) -> String {
        let Some(int) = v.try_to_leaf() else { return "{const-value}".into() };
        match *v.ty.kind() {
            ty::Bool => (int.try_to_bool().unwrap_or(false)).to_string(),
            ty::Char => match char::from_u32(int.to_bits_unchecked() as u32) {
                Some(c) => format!("{c:?}"),
                None => "{const-value}".into(),
            },
            ty::Uint(_) => int.to_bits_unchecked().to_string(),
            ty::Int(_) => {
                let bits = int.size().bits();
                let raw = int.to_bits_unchecked();
                let shift = 128 - bits as u32;
                (((raw << shift) as i128) >> shift).to_string()
            }
            _ => "{const-value}".into(),
        }
    }
}
