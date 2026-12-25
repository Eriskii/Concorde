//! The text of derived impls. Paths into the library start with a crate marker (default `__concorde_crate`, or a
//! fresh non-colliding identifier when user code mentions it), which is turned into `$crate`.

use super::*;
use std::borrow::Cow;

/// What the text of a method body is replaced by.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum BodyMode {
    /// `{ body }`.
    Eager,
    /// `{ <body_marker> }`: a placeholder the expander finds again after lexing (see `Expander::expand_derives`).
    Marker,
    /// `{ body }`, also kept in `Bd::captured`: the text is generated to get this one piece.
    Only,
}

pub struct Bd {
    pub mode: BodyMode,
    pub crate_marker: Cow<'static, str>,
    pub body_marker: Cow<'static, str>,
    pub captured: Option<String>,
    /// Number of bodies written so far.
    pub n: usize,
}

impl Bd {
    pub fn new(mode: BodyMode, crate_marker: Cow<'static, str>, body_marker: Cow<'static, str>) -> Bd {
        Bd { mode, crate_marker, body_marker, captured: None, n: 0 }
    }

    /// The braces of a method body. The body text is only built when it is written out.
    pub fn fmt(&mut self, body: impl FnOnce() -> String) -> String {
        self.n += 1;
        match self.mode {
            BodyMode::Eager => format!("{{ {} }}", body()),
            BodyMode::Marker => format!("{{ {} }}", self.body_marker),
            BodyMode::Only => {
                self.captured = Some(format!("{{ {} }}", body()));
                String::new()
            }
        }
    }
}

struct Head<'a> {
    info: &'a ItemInfo,
    is_const: bool,
    c: &'a str,
}

impl Head<'_> {
    /// `impl<..> Trait for Name<..> where ..` with `Trait` bound on every type parameter.
    fn header(&self, trait_path: &str, bound: &str) -> String {
        self.header_with(trait_path, Some(bound))
    }

    fn same(&self, rel_path: &str) -> String {
        let p = format!("{}::{rel_path}", self.c);
        self.header(&p, &p)
    }

    /// `header`, with `bound: None` adding no bound at all (rustc's `skip_path_as_bound`: `derive(Default)` of an enum
    /// with a `#[default]` variant bounds neither the type parameters nor the field types that mention them).
    fn header_with(&self, trait_path: &str, bound: Option<&str>) -> String {
        let i = self.info;
        // `derive_const` bounds are `[const] Trait`.
        let bound = &match bound {
            Some(b) if self.is_const => format!("[const] {b}"),
            Some(b) => b.to_string(),
            None => String::new(),
        };
        let skip = bound.is_empty();
        let params: Vec<String> = i
            .params
            .iter()
            .map(|p| {
                let name = p.split([':', ' ']).next().unwrap_or("");
                if !skip && i.type_params.iter().any(|t| t == name) {
                    // rustc puts the derive bound first: `T: Debug + 'a`.
                    match p.split_once(':') {
                        Some((n, rest)) => format!("{n}: {bound} +{rest}"),
                        None => format!("{p}: {bound}"),
                    }
                } else {
                    p.clone()
                }
            })
            .collect();
        let g = if params.is_empty() { String::new() } else { format!("<{}>", params.join(", ")) };
        let a = if i.args.is_empty() { String::new() } else { format!("<{}>", i.args.join(", ")) };
        let mut preds = i.where_preds.clone();
        if !skip {
            preds.extend(i.projections.iter().map(|p| format!("{p}: {bound}")));
        }
        format!(
            "#[automatically_derived] {}impl{g} {trait_path} for {}{a} {}",
            if self.is_const { "const " } else { "" },
            i.name,
            where_text(preds)
        )
    }
}

fn where_text(preds: Vec<String>) -> String {
    if preds.is_empty() { String::new() } else { format!("where {}", preds.join(", ")) }
}

fn pat(v: &VariantInfo, enum_name: &str, is_enum: bool, prefix: &str) -> String {
    construct(v, enum_name, is_enum, |n| format!("{prefix}{n}"))
}

fn construct(v: &VariantInfo, enum_name: &str, is_enum: bool, f: impl Fn(usize) -> String) -> String {
    let path = if is_enum { format!("{enum_name}::{}", v.name) } else { v.name.clone() };
    if v.named {
        let fs: Vec<String> =
            v.fields.iter().enumerate().map(|(n, x)| format!("{}: {}", x.name.as_ref().unwrap(), f(n))).collect();
        format!("{path} {{ {} }}", fs.join(", "))
    } else if v.tuple {
        let fs: Vec<String> = (0..v.fields.len()).map(f).collect();
        format!("{path}({})", fs.join(", "))
    } else {
        path
    }
}

pub fn derive(i: &ItemInfo, name: &str, is_const: bool, has_copy: bool, bd: &mut Bd) -> Option<String> {
    let crate_marker = bd.crate_marker.clone();
    #[allow(non_snake_case)]
    let C: &str = &crate_marker;
    let h = Head { info: i, is_const, c: C };
    let n = &i.name;
    let e = i.is_enum;
    Some(match name {
        "Copy" => format!("{} {{}}", h.same("marker::Copy")),
        "Eq" => format!("{} {{}}", h.same("cmp::Eq")),
        "ConstParamTy" => format!("{} {{}}", h.same("marker::ConstParamTy_")),
        "Clone" => {
            let body = || -> String {
                // A union, or an item that also derives `Copy` and has no type parameters: a copy (rustc's
                // `is_simple`; a 64-variant `AlignmentEnum` matched every variant and overflowed the frame's reach).
                if i.is_union || (has_copy && i.type_params.is_empty()) {
                    "*self".to_string()
                } else if i.variants.is_empty() {
                    "match *self {}".to_string()
                } else {
                    let arms: Vec<String> = i
                        .variants
                        .iter()
                        .map(|v| {
                            format!(
                                "{} => {}",
                                pat(v, n, e, "__self_"),
                                construct(v, n, e, |k| format!("{C}::clone::Clone::clone(__self_{k})"))
                            )
                        })
                        .collect();
                    format!("match self {{ {} }}", arms.join(", "))
                }
            };
            if bd.mode == BodyMode::Only {
                return Some(bd.fmt(body));
            }
            let mut out = format!("{} {{ #[inline] fn clone(&self) -> {n}{} {} }}", h.same("clone::Clone"), generic_args(i), bd.fmt(body));
            if has_copy && i.params.is_empty() {
                let t = h.same("clone::TrivialClone");
                out.push_str(&format!(
                    " {} {{}}",
                    t.replacen("impl", "#[doc(hidden)] unsafe impl", 1).replacen(
                        "const #[doc(hidden)] unsafe impl",
                        "#[doc(hidden)] const unsafe impl",
                        1
                    )
                ));
            }
            out
        }
        "PartialEq" => {
            let body = || -> String {
                if i.is_union {
                    "true".to_string()
                } else if i.variants.is_empty() {
                    "match *self {}".to_string()
                } else {
                    let arms: Vec<String> = i
                        .variants
                        .iter()
                        .filter(|v| !v.fields.is_empty())
                        .map(|v| {
                            // A packed struct's fields are compared by value (rustc's `{ self.0 } == { other.0 }`):
                            // a reference to one may be misaligned.
                            let star = if i.packed { "" } else { "*" };
                            let conds: Vec<String> =
                                (0..v.fields.len()).map(|k| format!("{star}__self_{k} == {star}__arg1_{k}")).collect();
                            format!(
                                "({}, {}) => {}",
                                pat(v, n, e, "__self_"),
                                pat(v, n, e, "__arg1_"),
                                conds.join(" && ")
                            )
                        })
                        .collect();
                    let m = if arms.is_empty() {
                        "true".to_string()
                    } else if i.packed && !e {
                        format!("match (*self, *other) {{ {} }}", arms.join(", "))
                    } else if i.variants.iter().all(|v| !v.fields.is_empty()) && !e {
                        format!("match (self, other) {{ {} }}", arms.join(", "))
                    } else {
                        format!("match (self, other) {{ {}, _ => true }}", arms.join(", "))
                    };
                    if e {
                        format!(
                            "let __self_discr = {C}::intrinsics::discriminant_value(self); let __arg1_discr = {C}::intrinsics::discriminant_value(other); __self_discr == __arg1_discr && {m}"
                        )
                    } else {
                        m
                    }
                }
            };
            if bd.mode == BodyMode::Only {
                return Some(bd.fmt(body));
            }
            format!(
                "{} {{ #[inline] fn eq(&self, other: &{n}{}) -> bool {} }} {} {{}}",
                h.same("cmp::PartialEq"),
                generic_args(i),
                bd.fmt(body),
                Head { info: i, is_const: false, c: C }
                    .header(&format!("{C}::marker::StructuralPartialEq"), &format!("{C}::cmp::PartialEq"))
            )
        }
        "PartialOrd" | "Ord" => {
            let ord = name == "Ord";
            let (mname, ret_ty, cmp_path, equal) = if ord {
                (
                    "cmp",
                    format!("{C}::cmp::Ordering"),
                    format!("{C}::cmp::Ord::cmp"),
                    format!("{C}::cmp::Ordering::Equal"),
                )
            } else {
                (
                    "partial_cmp",
                    format!("{C}::option::Option<{C}::cmp::Ordering>"),
                    format!("{C}::cmp::PartialOrd::partial_cmp"),
                    format!("{C}::option::Option::Some({C}::cmp::Ordering::Equal)"),
                )
            };
            let chain = |v: &VariantInfo| -> String {
                let mut s = equal.clone();
                for k in (0..v.fields.len()).rev() {
                    s = format!("match {cmp_path}(__self_{k}, __arg1_{k}) {{ {equal} => {s}, cmp => cmp }}");
                }
                s
            };
            let body = || -> String {
                if i.is_union || i.variants.is_empty() {
                    "match *self {}".to_string()
                } else {
                    let mut arms: Vec<String> = i
                        .variants
                        .iter()
                        .map(|v| format!("({}, {}) => {}", pat(v, n, e, "__self_"), pat(v, n, e, "__arg1_"), chain(v)))
                        .collect();
                    if e {
                        if i.variants.len() > 1 {
                            arms.push(format!("_ => unsafe {{ {C}::intrinsics::unreachable() }}"));
                        }
                        format!(
                            "let __self_discr = {C}::intrinsics::discriminant_value(self); let __arg1_discr = {C}::intrinsics::discriminant_value(other); \
                         if __self_discr == __arg1_discr {{ match (self, other) {{ {} }} }} else {{ {cmp_path}(&__self_discr, &__arg1_discr) }}",
                            arms.join(", ")
                        )
                    } else {
                        format!("match (self, other) {{ {} }}", arms.join(", "))
                    }
                }
            };
            if bd.mode == BodyMode::Only {
                return Some(bd.fmt(body));
            }
            let tr = if ord { "cmp::Ord" } else { "cmp::PartialOrd" };
            format!(
                "{} {{ #[inline] fn {mname}(&self, other: &{n}{}) -> {ret_ty} {} }}",
                h.same(tr),
                generic_args(i),
                bd.fmt(body)
            )
        }
        "Hash" => {
            let hashes = |v: &VariantInfo| -> String {
                (0..v.fields.len())
                    .map(|k| format!("{C}::hash::Hash::hash(__self_{k}, state);"))
                    .collect::<Vec<_>>()
                    .join(" ")
            };
            let body = || -> String {
                if i.is_union {
                    String::new()
                } else if i.variants.is_empty() {
                    "match *self {}".to_string()
                } else {
                    let arms: Vec<String> = i
                        .variants
                        .iter()
                        .map(|v| format!("{} => {{ {} }}", pat(v, n, e, "__self_"), hashes(v)))
                        .collect();
                    // rustc hashes the discriminant only of an enum with more than one variant.
                    let discr = if e && i.variants.len() > 1 {
                        format!(
                            "let __self_discr = {C}::intrinsics::discriminant_value(self); {C}::hash::Hash::hash(&__self_discr, state); "
                        )
                    } else {
                        String::new()
                    };
                    format!("{discr}match self {{ {} }}", arms.join(", "))
                }
            };
            if bd.mode == BodyMode::Only {
                return Some(bd.fmt(body));
            }
            format!(
                "{} {{ #[inline] fn hash<__H: {C}::hash::Hasher>(&self, state: &mut __H) {} }}",
                h.same("hash::Hash"),
                bd.fmt(body)
            )
        }
        "Debug" => {
            let arm = |v: &VariantInfo| -> String {
                let p = pat(v, n, e, "__self_");
                let body = if v.named {
                    let mut s =
                        format!("let mut __b = {C}::fmt::Formatter::debug_struct(f, \"{}\"); ", name_str(&v.name));
                    for (k, fl) in v.fields.iter().enumerate() {
                        s.push_str(&format!(
                            "{C}::fmt::DebugStruct::field(&mut __b, \"{}\", __self_{k}); ",
                            name_str(fl.name.as_ref().unwrap())
                        ));
                    }
                    s.push_str(&format!("{C}::fmt::DebugStruct::finish(&mut __b)"));
                    s
                } else if v.tuple {
                    let mut s =
                        format!("let mut __b = {C}::fmt::Formatter::debug_tuple(f, \"{}\"); ", name_str(&v.name));
                    for k in 0..v.fields.len() {
                        s.push_str(&format!("{C}::fmt::DebugTuple::field(&mut __b, __self_{k}); "));
                    }
                    s.push_str(&format!("{C}::fmt::DebugTuple::finish(&mut __b)"));
                    s
                } else {
                    format!("{C}::fmt::Formatter::write_str(f, \"{}\")", name_str(&v.name))
                };
                format!("{p} => {{ {body} }}")
            };
            let body = || -> String {
                if i.is_union || i.variants.is_empty() {
                    "match *self {}".to_string()
                } else {
                    format!("match self {{ {} }}", i.variants.iter().map(arm).collect::<Vec<_>>().join(", "))
                }
            };
            if bd.mode == BodyMode::Only {
                return Some(bd.fmt(body));
            }
            format!(
                "{} {{ fn fmt(&self, f: &mut {C}::fmt::Formatter<'_>) -> {C}::fmt::Result {} }}",
                h.same("fmt::Debug"),
                bd.fmt(body)
            )
        }
        // `derive(From)` (`derive_from`) of a struct with one field: `From<field type>`, no bounds added.
        "From" => {
            let v = i.variants.first().filter(|v| !e && !i.is_union && i.variants.len() == 1 && v.fields.len() == 1)?;
            let ty = &v.fields[0].ty;
            format!(
                "{} {{ #[inline] fn from(value: {ty}) -> {n}{} {{ {} }} }}",
                h.header_with(&format!("{C}::convert::From<{ty}>"), None),
                generic_args(i),
                construct(v, n, false, |_| "value".to_string())
            )
        }
        // `derive(Reborrow)` / `derive(CoerceShared)` (`reborrow`): marker impls with the item's own generics and no
        // added bounds; `CoerceShared`'s target is the `#[coerce_shared(Target)]` helper attribute's.
        "Reborrow" => format!("{} {{}}", h.header_with(&format!("{C}::marker::Reborrow"), None)),
        "CoerceShared" => {
            let target = i.coerce_shared.as_deref()?;
            format!("{} {{}}", h.header_with(&format!("{C}::marker::CoerceShared<{target}>"), None))
        }
        // `derive(CoercePointee)` (`derive_coerce_pointee`): `CoerceUnsized` and `DispatchFromDyn` from `Name<.., T,
        // ..>` to `Name<.., __S, ..>` for `T: Unsize<__S>`, `T` the `#[pointee]` parameter (or the only one).
        "CoercePointee" => {
            let t = i.pointee.clone().or_else(|| (i.type_params.len() == 1).then(|| i.type_params[0].clone()))?;
            let params: Vec<String> = i
                .params
                .iter()
                .map(|p| {
                    let pname = p.split([':', ' ']).next().unwrap_or("");
                    if pname != t {
                        p.clone()
                    } else if p.contains(':') {
                        format!("{p} + {C}::marker::Unsize<__S>")
                    } else {
                        format!("{p}: {C}::marker::Unsize<__S>")
                    }
                })
                .chain(std::iter::once("__S: ?Sized".to_string()))
                .collect();
            let to: Vec<String> = i.args.iter().map(|a| if *a == t { "__S".to_string() } else { a.clone() }).collect();
            let wh =
                if i.where_preds.is_empty() { String::new() } else { format!(" where {}", i.where_preds.join(", ")) };
            let (g, from, to) = (params.join(", "), generic_args(i), format!("<{}>", to.join(", ")));
            format!(
                "impl<{g}> {C}::ops::CoerceUnsized<{n}{to}> for {n}{from}{wh} {{}} \
                 impl<{g}> {C}::ops::DispatchFromDyn<{n}{to}> for {n}{from}{wh} {{}}"
            )
        }
        "Default" => {
            let v = if e { i.variants.iter().find(|v| v.is_default)? } else { i.variants.first()? };
            let body = || {
                construct(v, n, e, |idx| {
                    v.fields[idx].default.clone().unwrap_or_else(|| format!("{C}::default::Default::default()"))
                })
            };
            if bd.mode == BodyMode::Only {
                return Some(bd.fmt(body));
            }
            let bound = format!("{C}::default::Default");
            format!(
                "{} {{ #[inline] fn default() -> {n}{} {} }}",
                h.header_with(&format!("{C}::default::Default"), (!e).then_some(&bound[..])),
                generic_args(i),
                bd.fmt(body)
            )
        }
        _ => return None,
    })
}

fn generic_args(i: &ItemInfo) -> String {
    if i.args.is_empty() { String::new() } else { format!("<{}>", i.args.join(", ")) }
}
