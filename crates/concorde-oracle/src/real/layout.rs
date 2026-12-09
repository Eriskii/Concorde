//! `layout`: rustc's own layout of concrete types on the target (`layout_of` in `fully_monomorphized` mode).
//!
//! Types described: every type that occurs in a collected mono item (instance args, instantiated MIR locals, shim
//! types, statics), every ADT of the local crates without type or const parameters, the types of
//! `--oracle-layout-ty`, and, transitively, every type inside those (generic args, ADT fields, closure captures).
//! One record per type text; see FORMAT.md ("layout") for the fields. Besides the layout, an ADT / closure record
//! carries what is needed to recompute the layout from the definition (`shape` fields), so that a consumer can test its
//! layout algorithm on exactly rustc's field types, including types made by macros.

use std::collections::{BTreeMap, HashSet};
use std::panic::{AssertUnwindSafe, catch_unwind};

use rustc_abi::{FieldIdx, LayoutData, VariantIdx, Variants};
use rustc_hir::def::DefKind;
use rustc_middle::mono::MonoItem;
use rustc_middle::ty::{self, EarlyBinder, InstanceKind, ShimKind, Ty, TyCtxt, TypeVisitableExt};

use super::ctx::Cx;
use super::items::local_defs;
use super::layout_fmt as fmt;
use super::out::Sink;

pub type Fields = Vec<(String, String)>;

pub struct Collect<'tcx> {
    pub seen: HashSet<Ty<'tcx>>,
    pub todo: Vec<Ty<'tcx>>,
}

impl<'tcx> Collect<'tcx> {
    pub fn add(&mut self, cx: &Cx<'tcx>, t: Ty<'tcx>) {
        let t = cx.tcx.erase_and_anonymize_regions(t);
        if concrete(t) && self.seen.insert(t) {
            self.todo.push(t);
        }
    }
}

pub fn concrete(t: Ty<'_>) -> bool {
    !(t.has_param()
        || t.has_infer()
        || t.has_placeholders()
        || t.has_escaping_bound_vars()
        || t.references_error()
        || t.has_non_region_infer())
}

pub fn norm<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>) -> Option<Ty<'tcx>> {
    let env = ty::TypingEnv::fully_monomorphized();
    tcx.try_normalize_erasing_regions(env, ty::Unnormalized::new_wip(t)).ok()
}

impl<'tcx> Cx<'tcx> {
    /// Types of the mono items of the crate (only when it is a binary: libraries have no whole-program mono set).
    fn mono_types(&self, c: &mut Collect<'tcx>) {
        let tcx = self.tcx;
        let env = ty::TypingEnv::fully_monomorphized();
        let mut seen = HashSet::new();
        for cgu in tcx.collect_and_partition_mono_items(()).codegen_units {
            for (item, _) in cgu.items() {
                match item {
                    MonoItem::Fn(inst) if seen.insert(*inst) => {
                        for a in inst.args {
                            if let Some(t) = a.as_type() {
                                c.add(self, t);
                            }
                        }
                        match inst.def {
                            InstanceKind::Item(d) if tcx.is_mir_available(d) => {
                                let body = tcx.instance_mir(inst.def);
                                for decl in body.local_decls.iter() {
                                    if let Ok(t) = inst.try_instantiate_mir_and_normalize_erasing_regions(
                                        tcx,
                                        env,
                                        EarlyBinder::bind(tcx, decl.ty),
                                    ) {
                                        c.add(self, t);
                                    }
                                }
                            }
                            InstanceKind::Shim(
                                ShimKind::FnPtr(_, t)
                                | ShimKind::Clone(_, t)
                                | ShimKind::FnPtrAddr(_, t)
                                | ShimKind::DropGlue(_, Some(t)),
                            ) => c.add(self, t),
                            _ => {}
                        }
                    }
                    MonoItem::Static(d) => c.add(self, tcx.type_of(*d).instantiate_identity().skip_norm_wip()),
                    _ => {}
                }
            }
        }
    }

    /// Local ADTs whose generics are lifetimes only.
    fn param_free_adts(&self, c: &mut Collect<'tcx>) {
        let tcx = self.tcx;
        for lid in local_defs(self) {
            if !matches!(tcx.def_kind(lid), DefKind::Struct | DefKind::Enum | DefKind::Union) {
                continue;
            }
            let id = lid.to_def_id();
            let g = tcx.generics_of(id);
            if g.requires_monomorphization(tcx) {
                // A SIMD type with a non-scalar element is a fatal error, not a layout error.
                // (Types holding one, e.g. `core::simd::Mask`, are skipped by path.)
                let path = super::defpath::def_path(tcx, id);
                let simd = tcx.adt_def(id).repr().simd() || path.contains("simd") || path.contains("core_arch");
                if self.opts.layout_instantiate && !simd {
                    self.instantiate(id, c);
                }
                continue;
            }
            let args = ty::GenericArgs::for_item(tcx, id, |p, _| match p.kind {
                ty::GenericParamDefKind::Lifetime => tcx.lifetimes.re_erased.into(),
                _ => unreachable!(),
            });
            c.add(self, Ty::new_adt(tcx, tcx.adt_def(id), args));
        }
    }

    /// A generic ADT with each type parameter replaced by types from a fixed set (all combinations for one
    /// parameter, a smaller set for two, one type for all parameters otherwise); const parameters become `3`.
    fn instantiate(&self, id: rustc_hir::def_id::DefId, c: &mut Collect<'tcx>) {
        let tcx = self.tcx;
        let t = &tcx.types;
        let u8_ref = Ty::new_imm_ref(tcx, tcx.lifetimes.re_erased, t.u8);
        let pair = Ty::new_tup(tcx, &[t.u8, t.u32]);
        let arr = Ty::new_array(tcx, t.u16, 3);
        let big: Vec<Ty<'tcx>> = vec![
            t.u8,
            t.u16,
            t.u32,
            t.u64,
            t.u128,
            t.i8,
            t.i64,
            t.bool,
            t.char,
            t.f32,
            t.f64,
            t.unit,
            u8_ref,
            pair,
            arr,
            Ty::new_imm_ptr(tcx, t.u8),
            t.never,
        ];
        let small = [t.u8, t.u64, t.bool, u8_ref, t.unit];
        let g = tcx.generics_of(id);
        let n_types = g.own_params.iter().filter(|p| matches!(p.kind, ty::GenericParamDefKind::Type { .. })).count();
        let mut combos: Vec<Vec<Ty<'tcx>>> = Vec::new();
        match n_types {
            0 => combos.push(vec![]),
            1 => combos.extend(big.iter().map(|&a| vec![a])),
            2 => {
                for &a in &big {
                    for &b in &small {
                        combos.push(vec![a, b]);
                    }
                }
            }
            n => combos.extend(big.iter().map(|&a| vec![a; n])),
        }
        for combo in combos {
            let mut it = combo.into_iter();
            let mut ok = true;
            let args = ty::GenericArgs::for_item(tcx, id, |p, _| match p.kind {
                ty::GenericParamDefKind::Lifetime => tcx.lifetimes.re_erased.into(),
                ty::GenericParamDefKind::Type { .. } => it.next().unwrap().into(),
                ty::GenericParamDefKind::Const { .. } => {
                    if tcx.type_of(p.def_id).instantiate_identity().skip_norm_wip() != tcx.types.usize {
                        ok = false;
                    }
                    ty::Const::from_target_usize(tcx, 3).into()
                }
            });
            if ok {
                c.add(self, Ty::new_adt(tcx, tcx.adt_def(id), args));
            }
        }
    }
}

fn layout_of<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>) -> Option<ty::layout::TyAndLayout<'tcx>> {
    let env = ty::TypingEnv::fully_monomorphized();
    tcx.layout_of(env.as_query_input(t)).ok()
}

pub fn dump(cx: &Cx<'_>) -> Sink {
    let tcx = cx.tcx;
    let mut c = Collect { seen: HashSet::new(), todo: Vec::new() };
    cx.param_free_adts(&mut c);
    if tcx.crate_types().contains(&rustc_session::config::CrateType::Executable) {
        tcx.ensure_ok().analysis(());
        cx.mono_types(&mut c);
    }
    super::layout_ty::user_types(cx, &mut c);
    let panics = std::cell::Cell::new(0usize);
    let (mut skipped, mut recs): (usize, BTreeMap<String, Fields>) = (0, BTreeMap::new());
    while let Some(t) = c.todo.pop() {
        let r = catch_unwind(AssertUnwindSafe(|| record(cx, t, &mut c)));
        match r {
            Ok(Some(f)) => {
                recs.entry(cx.ty(t)).or_insert(f);
            }
            Ok(None) => skipped += 1,
            Err(_) => panics.set(panics.get() + 1),
        }
    }
    let mut s = Sink::default();
    for (key, f) in &recs {
        let f: Vec<(&str, &str)> = f.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
        s.rec("layout", key, &f);
    }
    eprintln!("concorde-oracle: layout: {} types, {} without a layout, {} panics", recs.len(), skipped, panics.get());
    s
}

/// The record fields of `t`, queueing its component types; `None` when rustc has no layout for it.
fn record<'tcx>(cx: &Cx<'tcx>, t: Ty<'tcx>, c: &mut Collect<'tcx>) -> Option<Fields> {
    let tcx = cx.tcx;
    // A SIMD type with a non-scalar element is a fatal error (not a layout error): never ask.
    for a in t.walk() {
        if let Some(x) = a.as_type()
            && let ty::Adt(d, args) = *x.kind()
            && d.repr().simd()
            && args.types().any(|e| !matches!(e.kind(), ty::Int(_) | ty::Uint(_) | ty::Float(_) | ty::RawPtr(..)))
        {
            return None;
        }
    }
    let tl = layout_of(tcx, t)?;
    for a in t.walk() {
        if let Some(x) = a.as_type() {
            c.add(cx, x);
        }
    }
    let l: &LayoutData<FieldIdx, VariantIdx> = &tl.layout.0.0;
    let mut f = fmt::layout_fields(l);
    if let Variants::Multiple { variants, .. } = &l.variants {
        for i in 0..variants.len() {
            let v = LayoutData::for_variant(l, VariantIdx::from_usize(i));
            f.push((format!("vl{i}"), fmt::variant_text(&v)));
        }
    }
    f.extend(super::layout_ty::shape(cx, t, c));
    Some(f)
}
