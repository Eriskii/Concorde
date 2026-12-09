//! Canonical text for signatures, trait refs and predicates (regions printed).

use rustc_hir::def_id::DefId;
use rustc_middle::ty::{self, Clause, ClauseKind, GenericArg, GenericParamDefKind, PolyFnSig, TraitRef};

use super::ctx::Cx;
use super::defpath::name_of;
use super::ty::TyPrinter;

impl<'tcx> TyPrinter<'tcx> {
    /// `[for<'a> ][unsafe ][extern "abi" ]fn(A, B) -> R`
    pub fn poly_sig(&mut self, sig: PolyFnSig<'tcx>) {
        if self.regions {
            self.binder_vars(sig.bound_vars());
        }
        let s = sig.skip_binder();
        if s.safety() == rustc_hir::Safety::Unsafe {
            self.out.push_str("unsafe ");
        }
        if s.abi() != rustc_abi::ExternAbi::Rust {
            self.out.push_str(&format!("extern \"{}\" ", s.abi().as_str()));
        }
        self.out.push_str("fn(");
        self.ty_list(s.inputs());
        if s.c_variadic() {
            self.out.push_str(if s.inputs().is_empty() { "..." } else { ", ..." });
        }
        self.out.push(')');
        if !s.output().is_unit() {
            self.out.push_str(" -> ");
            self.ty(s.output());
        }
    }

    /// `Self: Trait<Args>` without the colon part: `Trait<Args>` for a trait ref (args after `Self`).
    pub fn trait_ref_tail(&mut self, tr: TraitRef<'tcx>) {
        self.def_args(tr.def_id, tr.args.get(1..).unwrap_or(&[]));
    }

    /// `<Self as Trait<Args>>::Name<OwnArgs>` for an assoc item of a trait applied to `args`.
    pub fn projection(&mut self, item: DefId, args: &[GenericArg<'tcx>]) {
        let tcx = self.tcx;
        let trait_id = tcx.parent(item);
        let n = tcx.generics_of(trait_id).count().min(args.len());
        let (head, own) = args.split_at(n);
        self.out.push('<');
        if let Some(s) = head.first() {
            self.arg(*s);
        }
        self.out.push_str(" as ");
        self.def_args(trait_id, head.get(1..).unwrap_or(&[]));
        self.out.push_str(">::");
        self.out.push_str(&name_of(tcx, item));
        self.arg_list(own, "<", ">");
    }

    /// One clause: `T: Trait<A>`, `<T as Trait>::X == U`, `T: 'a`, ...
    pub fn clause(&mut self, c: Clause<'tcx>) {
        let bk = c.kind();
        if self.regions {
            self.binder_vars(bk.bound_vars());
        }
        match bk.skip_binder() {
            ClauseKind::Trait(p) => {
                self.arg(p.trait_ref.args[0]);
                self.out.push_str(": ");
                if p.polarity == ty::PredicatePolarity::Negative {
                    self.out.push('!');
                }
                self.trait_ref_tail(p.trait_ref);
            }
            ClauseKind::Projection(p) => {
                self.projection(p.def_id(), p.projection_term.args);
                self.out.push_str(" == ");
                match p.term.kind() {
                    ty::TermKind::Ty(t) => self.ty(t),
                    ty::TermKind::Const(c) => self.konst(c),
                }
            }
            ClauseKind::TypeOutlives(ty::OutlivesClause(t, r)) => {
                self.ty(t);
                self.out.push_str(": ");
                self.region(r);
            }
            ClauseKind::RegionOutlives(ty::OutlivesClause(a, b)) => {
                self.region(a);
                self.out.push_str(": ");
                self.region(b);
            }
            ClauseKind::ConstArgHasType(c, t) => {
                self.konst(c);
                self.out.push_str(": ");
                self.ty(t);
            }
            ClauseKind::WellFormed(t) => {
                self.out.push_str("{wf ");
                match t.kind() {
                    ty::TermKind::Ty(t) => self.ty(t),
                    ty::TermKind::Const(c) => self.konst(c),
                }
                self.out.push('}');
            }
            ClauseKind::ConstEvaluatable(c) => {
                self.out.push_str("{const-evaluatable ");
                self.konst(c);
                self.out.push('}');
            }
            ClauseKind::HostEffect(p) => {
                self.out.push_str("{host-effect ");
                self.arg(p.trait_ref.args[0]);
                self.out.push_str(": ");
                self.trait_ref_tail(p.trait_ref);
                self.out.push('}');
            }
            ClauseKind::UnstableFeature(f) => self.out.push_str(&format!("{{unstable-feature {f}}}")),
        }
    }
}

impl<'tcx> Cx<'tcx> {
    pub fn clause_str(&self, c: Clause<'tcx>) -> String {
        let mut p = self.printer(true);
        p.clause(c);
        p.out
    }

    /// `'a, T = Default, const N: usize`; `Self` first for traits.
    pub fn params_str(&self, id: DefId) -> String {
        let tcx = self.tcx;
        let g = tcx.generics_of(id);
        let mut v: Vec<String> = Vec::new();
        for p in &g.own_params {
            let name = p.name.to_string();
            match p.kind {
                GenericParamDefKind::Lifetime => v.push(name),
                GenericParamDefKind::Type { has_default, synthetic } => {
                    let mut s = if synthetic { format!("{name}{{impl-trait}}") } else { name };
                    if has_default {
                        s.push_str(" = ");
                        s.push_str(&self.ty_r(tcx.type_of(p.def_id).instantiate_identity().skip_norm_wip()));
                    }
                    v.push(s);
                }
                GenericParamDefKind::Const { has_default } => {
                    let ty = self.ty_r(tcx.type_of(p.def_id).instantiate_identity().skip_norm_wip());
                    let mut s = format!("const {name}: {ty}");
                    if has_default {
                        s.push_str(" = {default}");
                    }
                    v.push(s);
                }
            }
        }
        v.join(", ")
    }
}
