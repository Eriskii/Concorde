//! `instances`: rustc's own answers for trait-method resolution on fully concrete types.
//!
//! Walks MIR bodies (`--oracle-walk=mono|bodies`), harvests every `Call` of a trait method whose generic args are
//! fully concrete, and asks rustc what it resolves to (`Instance::try_resolve`), which impl or builtin provides the
//! trait ref (`codegen_select_candidate`) and what the trait's associated types normalize to. See FORMAT.md.

use std::cell::Cell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::rc::Rc;

use rustc_hir::def::DefKind;
use rustc_hir::def_id::DefId;
use rustc_middle::mir::TerminatorKind;
use rustc_middle::mono::MonoItem;
use rustc_middle::ty::{self, EarlyBinder, GenericArgsRef, Instance, InstanceKind, TraitRef, TypeVisitableExt};

use super::closures::Closures;
use super::ctx::Cx;
use super::defpath::def_path;
use super::out::Sink;
use crate::cli::Walk;

/// A harvested call: the trait method and its full substitution (Self, trait args, own args).
type Call<'tcx> = (DefId, GenericArgsRef<'tcx>);

/// A walked body: its instance and the text it prints as (the `caller` field).
struct Caller<'tcx> {
    text: String,
    inst: Instance<'tcx>,
}

/// Counters printed to stderr.
#[derive(Default)]
struct Stats {
    bodies: usize,
    /// Trait-method calls seen (before the concreteness check).
    calls: usize,
    /// Calls whose args still mention params/inference vars/errors, or that failed to normalize.
    not_concrete: usize,
}

/// Runs `f`; a panic inside rustc (an ICE) is counted and turns into `None` instead of losing the whole dump.
pub fn guarded<R>(panics: &Cell<usize>, f: impl FnOnce() -> R) -> Option<R> {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(r) => Some(r),
        Err(_) => {
            panics.set(panics.get() + 1);
            None
        }
    }
}

/// Whether args are usable as a fully concrete substitution (regions are erased by now).
fn concrete(args: GenericArgsRef<'_>) -> bool {
    !(args.has_param() || args.has_infer() || args.has_placeholders() || args.has_escaping_bound_vars())
        && !args.references_error()
}

impl<'tcx> Cx<'tcx> {
    /// The bodies to walk as `(instance text, instance)`, sorted by text (so the first caller seen for a call is the
    /// smallest). `--oracle-filter` applies to the instance text.
    fn walk_bodies(&self) -> Vec<(String, Instance<'tcx>)> {
        let tcx = self.tcx;
        let mut v: Vec<(String, Instance<'tcx>)> = Vec::new();
        match self.opts.walk {
            Walk::Mono => {
                let mut seen: HashSet<Instance<'tcx>> = HashSet::new();
                for cgu in tcx.collect_and_partition_mono_items(()).codegen_units {
                    for (item, _) in cgu.items() {
                        let MonoItem::Fn(inst) = item else { continue };
                        if !matches!(inst.def, InstanceKind::Item(_)) || !seen.insert(*inst) {
                            continue;
                        }
                        v.push((self.instance_str(*inst).1, *inst));
                    }
                }
            }
            Walk::Bodies => {
                for d in tcx.hir_body_owners() {
                    let def = d.to_def_id();
                    if !matches!(tcx.def_kind(def), DefKind::Fn | DefKind::AssocFn | DefKind::Closure)
                        || !self.non_generic(def)
                    {
                        continue;
                    }
                    // Identity args, regions erased: for a closure they carry its synthetic kind/sig/upvar params,
                    // which only matter for calls that mention the closure's own type (those are skipped as generic).
                    let args = tcx.erase_and_anonymize_regions(ty::GenericArgs::identity_for_item(tcx, def));
                    let inst = Instance::new_raw(def, args);
                    v.push((self.instance_str(inst).1, inst));
                }
            }
        }
        v.retain(|(text, _)| self.keep(text));
        v.sort_by(|a, b| a.0.cmp(&b.0));
        v
    }

    /// No type or const params, own or inherited. A closure's own kind/signature/upvar params are synthetic type
    /// params that `requires_monomorphization` counts, so for closures only the typeck root's generics decide.
    fn non_generic(&self, def: DefId) -> bool {
        let tcx = self.tcx;
        let g = tcx.generics_of(def);
        if tcx.is_closure_like(def) {
            g.parent.is_none_or(|p| !tcx.generics_of(p).requires_monomorphization(tcx))
        } else {
            !g.requires_monomorphization(tcx)
        }
    }

    /// Adds the concrete trait-method calls of one body to `calls`.
    fn harvest(
        &self,
        inst: Instance<'tcx>,
        caller: &Rc<Caller<'tcx>>,
        calls: &mut HashMap<Call<'tcx>, Rc<Caller<'tcx>>>,
        st: &mut Stats,
    ) {
        let tcx = self.tcx;
        let env = ty::TypingEnv::fully_monomorphized();
        let InstanceKind::Item(def) = inst.def else { return };
        if !tcx.is_mir_available(def) {
            return;
        }
        let body = tcx.instance_mir(inst.def);
        st.bodies += 1;
        for bb in body.basic_blocks.iter() {
            let Some(term) = &bb.terminator else { continue };
            let (TerminatorKind::Call { func, .. } | TerminatorKind::TailCall { func, .. }) = &term.kind else {
                continue;
            };
            let fn_ty = func.ty(&body.local_decls, tcx);
            let ty::FnDef(callee, _) = *fn_ty.kind() else { continue };
            if tcx.trait_of_assoc(callee).is_none() {
                continue;
            }
            st.calls += 1;
            let Ok(fn_ty) =
                inst.try_instantiate_mir_and_normalize_erasing_regions(tcx, env, EarlyBinder::bind(tcx, fn_ty))
            else {
                st.not_concrete += 1;
                continue;
            };
            match *fn_ty.kind() {
                ty::FnDef(callee, args) if let Some(args) = args.no_bound_vars().filter(|a| concrete(a)) => {
                    calls.entry((callee, args)).or_insert_with(|| caller.clone());
                }
                _ => st.not_concrete += 1,
            }
        }
    }

    /// `TRAITMETHODPATH<ARGS>`: the text of a call key.
    fn call_key(&self, def: DefId, args: GenericArgsRef<'tcx>) -> String {
        let mut p = self.printer(false);
        p.def_args(def, args);
        p.out
    }

    /// `(inst, kind, impl)` of `Instance::try_resolve` on a call, and the resolved instance.
    fn resolve_call(
        &self,
        def: DefId,
        args: GenericArgsRef<'tcx>,
        panics: &Cell<usize>,
    ) -> ([String; 3], Option<Instance<'tcx>>) {
        let tcx = self.tcx;
        let env = ty::TypingEnv::fully_monomorphized();
        match guarded(panics, || Instance::try_resolve(tcx, env, def, args)) {
            Some(Ok(Some(inst))) => {
                let (kind, text) = self.instance_str(inst);
                let imp = match inst.def {
                    InstanceKind::Item(d) => tcx.impl_of_assoc(d).map(|i| def_path(tcx, i)).unwrap_or_default(),
                    _ => String::new(),
                };
                ([text, kind, imp], Some(inst))
            }
            Some(Ok(None)) => ([String::new(), "none".into(), String::new()], None),
            Some(Err(_)) | None => ([String::new(), "error".into(), String::new()], None),
        }
    }
}

pub fn dump(cx: &Cx<'_>) -> Sink {
    let tcx = cx.tcx;
    tcx.ensure_ok().analysis(());
    let mut st = Stats::default();
    // Panics (ICEs) caught inside a body walk or a resolution; the record is reported as `error`/`none`/`{error}`.
    let panics = Cell::new(0);
    let mut calls: HashMap<Call<'_>, Rc<Caller<'_>>> = HashMap::new();
    for (text, inst) in cx.walk_bodies() {
        let caller = Rc::new(Caller { text, inst });
        if guarded(&panics, || cx.harvest(inst, &caller, &mut calls, &mut st)).is_none() {
            eprintln!("concorde-oracle: instances: panic while walking {}", caller.text);
        }
    }
    // Resolve each distinct call once; records are keyed by text, and on a (never expected) text collision the
    // smaller field list wins, so the output does not depend on hash order.
    let mut recs: BTreeMap<(&'static str, String), Vec<(&'static str, String)>> = BTreeMap::new();
    let mut put = |tag: &'static str, key: String, fields: Vec<(&'static str, String)>| {
        let slot = recs.entry((tag, key)).or_insert_with(|| fields.clone());
        if fields < *slot {
            *slot = fields;
        }
    };
    let mut trait_refs: HashSet<TraitRef<'_>> = HashSet::new();
    let mut by_kind: BTreeMap<String, usize> = BTreeMap::new();
    // Every closure type that occurs in the text of a record gets a `closure` record.
    let mut closures = Closures::default();
    for (&(def, args), caller) in &calls {
        let ([inst, kind, imp], resolved) = cx.resolve_call(def, args, &panics);
        closures.scan_args(args);
        closures.scan_instance(cx, caller.inst);
        if let Some(r) = resolved {
            closures.scan_instance(cx, r);
        }
        *by_kind.entry(kind.split('#').next().unwrap_or("").to_string()).or_default() += 1;
        let fields = vec![("inst", inst), ("kind", kind), ("impl", imp), ("caller", caller.text.clone())];
        put("call", cx.call_key(def, args), fields);
        if let Some(trait_id) = tcx.trait_of_assoc(def) {
            trait_refs.insert(TraitRef::from_assoc(tcx, trait_id, args));
        }
    }
    for tr in &trait_refs {
        let (key, fields, impl_args) = cx.select(*tr, &panics);
        put("sel", key, fields);
        closures.scan_args(tr.args);
        closures.scan_args(impl_args.unwrap_or_default());
        for (key, ty, norm) in cx.projections(*tr, &panics) {
            put("proj", key, vec![("ty", ty)]);
            if let Some(t) = norm {
                closures.scan(t.into());
            }
        }
    }
    for (key, fields) in closures.records(cx, &panics) {
        put("closure", key, fields);
    }
    let mut s = Sink::default();
    for ((tag, key), f) in recs {
        let f: Vec<(&str, &str)> = f.iter().map(|(a, b)| (*a, b.as_str())).collect();
        s.rec(tag, &key, &f);
    }
    eprintln!(
        "concorde-oracle: instances: {} bodies, {} trait-method calls ({} not concrete), {} distinct, {} trait refs, \
         {} panics; by kind {by_kind:?}",
        st.bodies,
        st.calls,
        st.not_concrete,
        calls.len(),
        trait_refs.len(),
        panics.get()
    );
    s
}
