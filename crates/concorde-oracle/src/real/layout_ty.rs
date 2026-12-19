//! `layout`, part 3: the definition-level facts of a record (`shape` fields) and `--oracle-layout-ty` parsing.

use std::collections::HashMap;

use rustc_abi::IntegerType;
use rustc_hir::def_id::DefId;
use rustc_middle::ty::{self, GenericParamDefKind, Ty};

use super::ctx::Cx;
use super::defpath::def_path;
use super::layout::{Collect, Fields};
use super::ty::{is_concrete, norm_mono};

/// The type text of a field: as the canonical syntax, except that a pattern type keeps its range, `{pattern T is
/// A..=B}` (the bounds are the raw bits of the scalar).
fn field_text<'tcx>(cx: &Cx<'tcx>, t: Ty<'tcx>) -> String {
    if let ty::Pat(base, _) = *t.kind() {
        let env = ty::TypingEnv::fully_monomorphized();
        if let Ok(tl) = cx.tcx.layout_of(env.as_query_input(t)) {
            let s = match tl.backend_repr {
                rustc_abi::BackendRepr::Scalar(s) => Some(s),
                rustc_abi::BackendRepr::ScalarPair { a, .. } => Some(a),
                _ => None,
            };
            if let Some(s) = s {
                let r = s.valid_range(&cx.tcx);
                return format!("{{pattern {} is {}..={}}}", cx.ty(base), r.start, r.end);
            }
        }
    }
    cx.ty(t)
}

pub(super) fn repr_text(r: &rustc_abi::ReprOptions, layout_only: bool) -> String {
    let mut v = Vec::new();
    if r.c() {
        v.push("C".to_string());
    }
    if r.transparent() {
        v.push("transparent".into());
    }
    if let Some(p) = r.pack {
        v.push(format!("packed({})", p.bytes()));
    }
    if let Some(a) = r.align {
        v.push(format!("align({})", a.bytes()));
    }
    if r.simd() {
        v.push("simd".into());
    }
    if layout_only && r.linear() {
        v.push("linear".into());
    }
    if layout_only && r.scalable() {
        v.push("scalable".into());
    }
    if let Some(i) = r.int {
        v.push(match i {
            IntegerType::Pointer(s) => if s { "isize" } else { "usize" }.into(),
            IntegerType::Fixed(i, s) => format!("{}{}", if s { 'i' } else { 'u' }, i.size().bits()),
        });
    }
    v.join(",")
}

/// `adt`, `repr`, `maybe_unsized`, `special`, `discr`, `vt{i}` of an ADT; `upvars` of a closure.
pub fn shape<'tcx>(cx: &Cx<'tcx>, t: Ty<'tcx>, c: &mut Collect<'tcx>) -> Fields {
    let tcx = cx.tcx;
    let mut f: Fields = Vec::new();
    let mut put = |k: &str, v: String| f.push((k.to_string(), v));
    match *t.kind() {
        ty::Adt(def, args) => {
            let kind = if def.is_enum() {
                "enum"
            } else if def.is_union() {
                "union"
            } else {
                "struct"
            };
            put("adt", kind.into());
            put("repr", repr_text(&def.repr(), true));
            let env = ty::TypingEnv::post_analysis(tcx, def.did());
            let unsized_tail = def.is_struct()
                && def.non_enum_variant().tail_opt().is_some_and(|last| {
                    !tcx.type_of(last.did).instantiate_identity().skip_norm_wip().is_sized(tcx, env)
                });
            put("maybe_unsized", unsized_tail.to_string());
            put("special", (def.is_unsafe_cell() || def.is_unsafe_pinned()).to_string());
            if def.is_enum() {
                let d: Vec<String> = def.discriminants(tcx).map(|(_, d)| d.val.to_string()).collect();
                put("discr", d.join(","));
            }
            for (i, v) in def.variants().iter().enumerate() {
                let mut tys = Vec::new();
                for fd in &v.fields {
                    let ft = fd.ty(tcx, args).skip_norm_wip();
                    let ft = norm_mono(tcx, ft).unwrap_or(ft);
                    c.add(cx, ft);
                    tys.push(field_text(cx, tcx.erase_and_anonymize_regions(ft)));
                }
                put(&format!("vt{i}"), tys.join(" | "));
            }
        }
        ty::Closure(_, args) => {
            let u = args.as_closure().tupled_upvars_ty();
            let u = norm_mono(tcx, u).unwrap_or(u);
            c.add(cx, u);
            put("upvars", cx.ty(u));
            // `kind` and `sig` as in the `instances` dump's `closure` records.
            let mut cl = super::closures::Closures::default();
            cl.scan(t.into());
            let panics = std::cell::Cell::new(0);
            let key = cx.ty(t);
            for (k, fields) in cl.records(cx, &panics) {
                if k == key {
                    for (n, v) in fields.into_iter().filter(|(n, _)| *n != "upvars") {
                        put(n, v);
                    }
                }
            }
        }
        _ => {}
    }
    f
}

/// Adds the types named by `--oracle-layout-ty`.
pub fn user_types<'tcx>(cx: &Cx<'tcx>, c: &mut Collect<'tcx>) {
    if cx.opts.layout_tys.is_empty() {
        return;
    }
    let tcx = cx.tcx;
    let mut adts: HashMap<String, DefId> = HashMap::new();
    for t in c.seen.iter().copied().collect::<Vec<_>>() {
        for a in t.walk() {
            if let Some(x) = a.as_type()
                && let ty::Adt(d, _) = *x.kind()
            {
                adts.entry(def_path(tcx, d.did())).or_insert(d.did());
            }
        }
    }
    for lid in super::items::local_defs(cx) {
        if matches!(
            tcx.def_kind(lid),
            rustc_hir::def::DefKind::Struct | rustc_hir::def::DefKind::Enum | rustc_hir::def::DefKind::Union
        ) {
            adts.entry(def_path(tcx, lid.to_def_id())).or_insert(lid.to_def_id());
        }
    }
    for text in &cx.opts.layout_tys {
        let mut p = P { cx, s: text.as_str(), adts: &adts };
        match p.ty() {
            Some(t) if p.s.is_empty() && is_concrete(t) => c.add(cx, t),
            _ => eprintln!("concorde-oracle: layout: cannot use type `{text}`"),
        }
    }
}

struct P<'a, 'tcx> {
    cx: &'a Cx<'tcx>,
    s: &'a str,
    adts: &'a HashMap<String, DefId>,
}

impl<'tcx> P<'_, 'tcx> {
    fn eat(&mut self, t: &str) -> bool {
        match self.s.strip_prefix(t) {
            Some(r) => {
                self.s = r;
                true
            }
            None => false,
        }
    }

    fn ty(&mut self) -> Option<Ty<'tcx>> {
        let tcx = self.cx.tcx;
        if self.eat("&mut ") {
            return Some(Ty::new_mut_ref(tcx, tcx.lifetimes.re_erased, self.ty()?));
        }
        if self.eat("&") {
            return Some(Ty::new_imm_ref(tcx, tcx.lifetimes.re_erased, self.ty()?));
        }
        if self.eat("*const ") {
            return Some(Ty::new_imm_ptr(tcx, self.ty()?));
        }
        if self.eat("*mut ") {
            return Some(Ty::new_mut_ptr(tcx, self.ty()?));
        }
        if self.eat("(") {
            let mut v = Vec::new();
            while !self.eat(")") {
                v.push(self.ty()?);
                if !self.eat(", ") && !self.eat(",") && !self.s.starts_with(')') {
                    return None;
                }
            }
            return Some(Ty::new_tup(tcx, &v));
        }
        if self.eat("[") {
            let e = self.ty()?;
            if self.eat("]") {
                return Some(Ty::new_slice(tcx, e));
            }
            if !self.eat("; ") {
                return None;
            }
            let n = self.int()?;
            if !self.eat("]") {
                return None;
            }
            return Some(Ty::new_array_with_const_len(tcx, e, n));
        }
        let end =
            self.s.find(|c: char| !(c.is_alphanumeric() || matches!(c, '_' | ':' | '#' | '!'))).unwrap_or(self.s.len());
        let path = &self.s[..end];
        if path.is_empty() {
            return None;
        }
        self.s = &self.s[end..];
        let t = &tcx.types;
        let prim = match path {
            "bool" => Some(t.bool),
            "char" => Some(t.char),
            "str" => Some(t.str_),
            "!" => Some(t.never),
            "i8" => Some(t.i8),
            "i16" => Some(t.i16),
            "i32" => Some(t.i32),
            "i64" => Some(t.i64),
            "i128" => Some(t.i128),
            "isize" => Some(t.isize),
            "u8" => Some(t.u8),
            "u16" => Some(t.u16),
            "u32" => Some(t.u32),
            "u64" => Some(t.u64),
            "u128" => Some(t.u128),
            "usize" => Some(t.usize),
            "f16" => Some(t.f16),
            "f32" => Some(t.f32),
            "f64" => Some(t.f64),
            "f128" => Some(t.f128),
            _ => None,
        };
        if prim.is_some() {
            return prim;
        }
        let did = *self.adts.get(path)?;
        let mut given: Vec<ty::GenericArg<'tcx>> = Vec::new();
        if self.eat("<") {
            loop {
                if self.s.starts_with(|c: char| c.is_ascii_digit()) {
                    let n = self.int()?;
                    given.push(n.into());
                } else {
                    given.push(self.ty()?.into());
                }
                if self.eat(", ") {
                    continue;
                }
                if self.eat(">") {
                    break;
                }
                return None;
            }
        }
        let mut it = given.into_iter();
        let mut bad = false;
        let args = ty::GenericArgs::for_item(tcx, did, |p, _| match p.kind {
            GenericParamDefKind::Lifetime => tcx.lifetimes.re_erased.into(),
            _ => it.next().unwrap_or_else(|| {
                bad = true;
                tcx.types.unit.into()
            }),
        });
        (!bad && it.next().is_none()).then(|| Ty::new_adt(tcx, tcx.adt_def(did), args))
    }

    fn int(&mut self) -> Option<ty::Const<'tcx>> {
        let n = self.s.find(|c: char| !c.is_ascii_digit()).unwrap_or(self.s.len());
        let v: u64 = self.s[..n].parse().ok()?;
        self.s = &self.s[n..];
        Some(ty::Const::from_target_usize(self.cx.tcx, v))
    }
}
