//! `instances`, part 3: `closure` records. Closure types print as `{closure PATH<PARENT ARGS>}`, which hides the
//! kind, signature and captures; this finds every closure type that occurs in the text of a `call`, `sel` or `proj`
//! record and describes it.

use std::cell::Cell;
use std::collections::HashSet;

use rustc_hir::Safety;
use rustc_middle::ty::{self, GenericArg, GenericArgsRef, Instance, InstanceKind, ShimKind, Ty, TypeVisitableExt};

use super::ctx::Cx;
use super::instances::guarded;

type Fields = Vec<(&'static str, String)>;

/// Closure types found so far.
#[derive(Default)]
pub struct Closures<'tcx> {
    scanned: HashSet<GenericArg<'tcx>>,
    found: HashSet<Ty<'tcx>>,
    todo: Vec<Ty<'tcx>>,
}

impl<'tcx> Closures<'tcx> {
    /// Notes the closure types that print inside `arg`. A closure prints only its parent args, so only those are
    /// searched further (its own signature and captures are searched when the closure itself is described).
    pub fn scan(&mut self, arg: GenericArg<'tcx>) {
        if !self.scanned.insert(arg) {
            return;
        }
        let mut walk = arg.walk();
        while let Some(a) = walk.next() {
            let Some(t) = a.as_type() else { continue };
            let parent: &[GenericArg<'tcx>] = match *t.kind() {
                ty::Closure(_, args) => args.as_closure().parent_args(),
                ty::CoroutineClosure(_, args) => args.as_coroutine_closure().parent_args(),
                ty::Coroutine(_, args) => args.as_coroutine().parent_args(),
                ty::CoroutineWitness(..) => &[],
                _ => continue,
            };
            walk.skip_current_subtree();
            if matches!(t.kind(), ty::Closure(..) | ty::CoroutineClosure(..)) && concrete(t) && self.found.insert(t) {
                self.todo.push(t);
            }
            for p in parent {
                self.scan(*p);
            }
        }
    }

    pub fn scan_args(&mut self, args: GenericArgsRef<'tcx>) {
        for a in args {
            self.scan(a);
        }
    }

    /// The types `Cx::instance_str` prints for an instance: its args (a closure prints only its parent args) and
    /// the type of a shim.
    pub fn scan_instance(&mut self, cx: &Cx<'tcx>, inst: Instance<'tcx>) {
        let tcx = cx.tcx;
        let n = if tcx.is_closure_like(inst.def.def_id()) {
            tcx.generics_of(inst.def.def_id()).parent_count
        } else {
            inst.args.len()
        };
        for a in &inst.args[..n.min(inst.args.len())] {
            self.scan(*a);
        }
        if let InstanceKind::Shim(
            ShimKind::FnPtr(_, t) | ShimKind::Clone(_, t) | ShimKind::FnPtrAddr(_, t) | ShimKind::DropGlue(_, Some(t)),
        ) = inst.def
        {
            self.scan(t.into());
        }
    }

    /// The `closure` records (key, fields) of everything found, including the closures that occur in the signature
    /// and captures of the ones found.
    pub fn records(&mut self, cx: &Cx<'tcx>, panics: &Cell<usize>) -> Vec<(String, Fields)> {
        let mut out = Vec::new();
        while let Some(t) = self.todo.pop() {
            let fields = guarded(panics, || self.describe(cx, t)).flatten();
            let fields = fields.unwrap_or_else(|| ["kind", "sig", "upvars"].map(|k| (k, "{error}".into())).to_vec());
            out.push((cx.ty(t), fields));
        }
        out
    }

    /// `kind`, `sig` (untupled, as a fn pointer type; `async fn(..) -> R` for an async closure, `R` being what the
    /// future resolves to) and `upvars` (the tupled capture types).
    fn describe(&mut self, cx: &Cx<'tcx>, t: Ty<'tcx>) -> Option<Fields> {
        let tcx = cx.tcx;
        fn norm<'tcx, T: ty::TypeFoldable<ty::TyCtxt<'tcx>>>(tcx: ty::TyCtxt<'tcx>, v: T) -> Option<T> {
            let env = ty::TypingEnv::fully_monomorphized();
            tcx.try_normalize_erasing_regions(env, ty::Unnormalized::new_wip(v)).ok()
        }
        let (kind, tupled_inputs, output, unsafe_, upvars, is_async) = match *t.kind() {
            ty::Closure(_, args) => {
                let c = args.as_closure();
                let sig = norm(tcx, c.sig())?.skip_binder();
                (
                    c.kind_ty(),
                    sig.inputs()[0],
                    sig.output(),
                    sig.safety() == Safety::Unsafe,
                    c.tupled_upvars_ty(),
                    false,
                )
            }
            ty::CoroutineClosure(_, args) => {
                let c = args.as_coroutine_closure();
                let sig = norm(tcx, c.coroutine_closure_sig())?.skip_binder();
                (c.kind_ty(), sig.tupled_inputs_ty, sig.return_ty, false, c.tupled_upvars_ty(), true)
            }
            _ => return None,
        };
        let inputs: Vec<Ty<'tcx>> = match tupled_inputs.kind() {
            ty::Tuple(ts) => ts.iter().collect(),
            _ => vec![tupled_inputs],
        };
        let (output, upvars) = (norm(tcx, output)?, norm(tcx, upvars)?);
        for t in inputs.iter().copied().chain([output, upvars]) {
            self.scan(t.into());
        }
        let kind = match kind.to_opt_closure_kind()? {
            ty::ClosureKind::Fn => "Fn",
            ty::ClosureKind::FnMut => "FnMut",
            ty::ClosureKind::FnOnce => "FnOnce",
        };
        let mut p = cx.printer(false);
        p.out.push_str(match (is_async, unsafe_) {
            (true, _) => "async fn(",
            (false, true) => "unsafe fn(",
            (false, false) => "fn(",
        });
        p.ty_list(&inputs);
        p.out.push(')');
        if !output.is_unit() {
            p.out.push_str(" -> ");
            p.ty(output);
        }
        Some(vec![("kind", kind.into()), ("sig", p.out), ("upvars", cx.ty(upvars))])
    }
}

/// A closure type usable in a concrete record: no params, inference variables or errors.
fn concrete(t: Ty<'_>) -> bool {
    !(t.has_param() || t.has_infer() || t.has_placeholders() || t.has_escaping_bound_vars() || t.references_error())
}
