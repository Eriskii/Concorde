//! Canonical s-expression of `syn`'s AST, mirroring `ours.rs`/`ours_items.rs` field by field.

use super::lexer::{joined_text, leaf_count};
use super::sx::*;
use quote::ToTokens;
use std::cell::Cell;
use syn::*;

pub struct Syn<'a> {
    pub text: &'a str,
    /// Set whenever the printer hits something syn represents as `Verbatim` (unsupported syntax).
    pub verbatim: Cell<bool>,
    /// Print bodies, initializers and array lengths in full instead of as opaque token counts.
    pub full: bool,
    /// The expression whose attributes the enclosing statement already printed.
    pub skip_attrs: Cell<*const syn::Expr>,
}

impl<'a> Syn<'a> {
    pub fn new(text: &'a str, full: bool) -> Syn<'a> {
        Syn { text, verbatim: Cell::new(false), full, skip_attrs: Cell::new(std::ptr::null()) }
    }
}

pub fn id(i: &Ident) -> String {
    let s = i.to_string();
    s.strip_prefix("r#").map(str::to_string).unwrap_or(s)
}

pub fn lt(l: &Lifetime) -> S {
    a(format!("'{}", id(&l.ident)))
}

pub fn member_name(m: &Member) -> String {
    match m {
        Member::Named(i) => id(i),
        Member::Unnamed(i) => i.index.to_string(),
    }
}

impl Syn<'_> {
    pub fn verb(&self) -> S {
        self.verbatim.set(true);
        a("verbatim")
    }

    pub fn opaque<T: ToTokens>(&self, t: &T) -> S {
        sx!("opaque", a(leaf_count(t.to_token_stream(), self.text).to_string()))
    }

    /// Source text of a literal (a negative literal syn builds in patterns and const arguments includes its sign).
    pub fn lit_text(&self, lit: &Lit) -> String {
        let r = lit.span().byte_range();
        self.text[r.start..r.end].to_string()
    }

    pub fn text_of<T: ToTokens>(&self, t: &T) -> String {
        joined_text(t.to_token_stream(), self.text)
    }

    pub fn is_doc_attr(&self, at: &Attribute) -> bool {
        let r = at.pound_token.spans[0].byte_range();
        let s = &self.text[r.start..r.end];
        s.starts_with("//") || s.starts_with("/*")
    }

    pub fn attrs(&self, attrs: &[Attribute]) -> S {
        self.attrs_filtered(attrs, false)
    }

    /// `drop_inner`: for items whose body is opaque (functions), syn's hoisted inner attributes are invisible to us.
    pub fn attrs_filtered(&self, attrs: &[Attribute], drop_inner: bool) -> S {
        let v = attrs
            .iter()
            .filter(|at| !self.is_doc_attr(at) && !(drop_inner && matches!(at.style, AttrStyle::Inner(_))))
            .map(|at| {
                let name = at.path().segments.first().map_or("?".into(), |s| id(&s.ident));
                sx!(if matches!(at.style, AttrStyle::Inner(_)) { "attr!" } else { "attr" }, a(name))
            })
            .collect();
        node("attrs", v)
    }

    pub fn vis(&self, v: &Visibility) -> S {
        a(match v {
            Visibility::Inherited => "-".to_string(),
            Visibility::Public(_) => "pub".into(),
            Visibility::Restricted(r) => {
                let path: Vec<String> = r.path.segments.iter().map(|s| id(&s.ident)).collect();
                let pfx = if r.in_token.is_some() { "in " } else { "" };
                format!("pub({pfx}{})", path.join("::"))
            }
        })
    }

    pub fn abi(&self, abi: &Abi) -> S {
        node("extern", abi.name.iter().map(|n| a(n.token().to_string())).collect())
    }

    pub fn sig_quals(&self, defaultness: bool, sig: &Signature) -> S {
        let mut q = opt_flags(&[
            (defaultness, "default"),
            (sig.constness.is_some(), "const"),
            (sig.asyncness.is_some(), "async"),
            (sig.unsafety.is_some(), "unsafe"),
        ]);
        if let Some(abi) = &sig.abi {
            q.push(self.abi(abi));
        }
        node("q", q)
    }

    pub fn generics(&self, g: &Generics) -> S {
        node("generics", g.params.iter().map(|p| self.gparam(p)).collect())
    }

    pub fn gparam(&self, p: &GenericParam) -> S {
        match p {
            GenericParam::Lifetime(lp) => sx!("lifetime", lt(&lp.lifetime), l(lp.bounds.iter().map(lt).collect())),
            GenericParam::Type(t) => sx!(
                "type",
                a(id(&t.ident)),
                l(t.bounds.iter().map(|b| self.bound(b)).collect()),
                t.default.as_ref().map_or_else(d, |ty| self.ty(ty)),
            ),
            GenericParam::Const(c) => {
                sx!("const", a(id(&c.ident)), self.ty(&c.ty), c.default.as_ref().map_or_else(d, |e| self.cexpr(e)))
            }
        }
    }

    pub fn where_clause(&self, g: &Generics) -> S {
        let Some(w) = &g.where_clause else { return sx!("where") };
        node(
            "where",
            w.predicates
                .iter()
                .map(|p| match p {
                    WherePredicate::Lifetime(lp) => sx!("wl", lt(&lp.lifetime), l(lp.bounds.iter().map(lt).collect())),
                    WherePredicate::Type(t) => sx!(
                        "wt",
                        self.binder(&t.lifetimes),
                        self.ty(&t.bounded_ty),
                        l(t.bounds.iter().map(|b| self.bound(b)).collect()),
                    ),
                    _ => self.verb(),
                })
                .collect(),
        )
    }

    pub fn binder(&self, b: &Option<BoundLifetimes>) -> S {
        b.as_ref().map_or_else(d, |b| node("for", b.lifetimes.iter().map(|p| self.gparam(p)).collect()))
    }

    pub fn bound(&self, b: &TypeParamBound) -> S {
        match b {
            TypeParamBound::Lifetime(l) => sx!("lifetime-bound", lt(l)),
            TypeParamBound::Trait(t) => sx!(
                "bound",
                l(opt_flags(&[(matches!(t.modifier, TraitBoundModifier::Maybe(_)), "?")])),
                self.binder(&t.lifetimes),
                self.path(&t.path),
            ),
            TypeParamBound::PreciseCapture(p) => node(
                "use",
                p.params
                    .iter()
                    .map(|c| match c {
                        CapturedParam::Lifetime(l) => lt(l),
                        CapturedParam::Ident(i) => a(id(i)),
                        _ => a("?"),
                    })
                    .collect(),
            ),
            _ => self.verb(),
        }
    }

    pub fn path(&self, p: &Path) -> S {
        self.path_with(p, p.leading_colon.is_some())
    }

    pub fn path_with(&self, p: &Path, leading: bool) -> S {
        let mut v = vec![flag(leading, "::")];
        v.extend(p.segments.iter().map(|s| self.seg(s)));
        node("path", v)
    }

    fn seg(&self, s: &PathSegment) -> S {
        let name = a(id(&s.ident));
        match &s.arguments {
            PathArguments::None => sx!("seg", name),
            PathArguments::AngleBracketed(ab) => sx!("seg", name, self.args(ab)),
            PathArguments::Parenthesized(p) => {
                sx!("seg", name, node("paren", p.inputs.iter().map(|t| self.ty(t)).collect()), self.ret(&p.output))
            }
        }
    }

    pub fn ret(&self, r: &ReturnType) -> S {
        match r {
            ReturnType::Default => d(),
            ReturnType::Type(_, t) => self.ty(t),
        }
    }

    pub fn args(&self, ab: &AngleBracketedGenericArguments) -> S {
        node("args", ab.args.iter().map(|g| self.arg(g)).collect())
    }

    fn gat(&self, g: &Option<AngleBracketedGenericArguments>) -> S {
        g.as_ref().map_or_else(d, |g| self.args(g))
    }

    pub fn arg(&self, g: &GenericArgument) -> S {
        match g {
            GenericArgument::Lifetime(l) => lt(l),
            GenericArgument::Type(t) => self.ty(t),
            GenericArgument::Const(e) => self.cexpr(e),
            GenericArgument::AssocType(t) => sx!("assoc-type", a(id(&t.ident)), self.gat(&t.generics), self.ty(&t.ty)),
            GenericArgument::AssocConst(c) => {
                sx!("assoc-const", a(id(&c.ident)), self.gat(&c.generics), self.cexpr(&c.value))
            }
            GenericArgument::Constraint(c) => sx!(
                "constraint",
                a(id(&c.ident)),
                self.gat(&c.generics),
                l(c.bounds.iter().map(|b| self.bound(b)).collect()),
            ),
            _ => self.verb(),
        }
    }

    pub fn ty(&self, t: &Type) -> S {
        match t {
            Type::Path(p) => match &p.qself {
                None => self.path(&p.path),
                Some(q) => sx!("qpath", self.ty(&q.ty), a(q.position.to_string()), self.path(&p.path)),
            },
            Type::Reference(r) => {
                sx!("&", r.lifetime.as_ref().map_or_else(d, lt), flag(r.mutability.is_some(), "mut"), self.ty(&r.elem))
            }
            Type::Ptr(p) => sx!("*", a(if p.mutability.is_some() { "mut" } else { "const" }), self.ty(&p.elem)),
            Type::Slice(s) => sx!("[]", self.ty(&s.elem)),
            Type::Array(arr) => sx!("[;]", self.ty(&arr.elem), self.cexpr(&arr.len)),
            Type::Tuple(t) => node("tuple", t.elems.iter().map(|e| self.ty(e)).collect()),
            Type::Paren(p) => sx!("paren", self.ty(&p.elem)),
            Type::Group(g) => self.ty(&g.elem),
            Type::BareFn(f) => {
                let mut q = opt_flags(&[(f.unsafety.is_some(), "unsafe")]);
                if let Some(abi) = &f.abi {
                    q.push(self.abi(abi));
                }
                sx!(
                    "fn",
                    self.binder(&f.lifetimes),
                    l(q),
                    l(f.inputs.iter().map(|i| self.ty(&i.ty)).collect()),
                    flag(f.variadic.is_some(), "variadic"),
                    self.ret(&f.output),
                )
            }
            Type::TraitObject(o) => node(
                if o.dyn_token.is_some() { "dyn" } else { "bare-dyn" },
                o.bounds.iter().map(|b| self.bound(b)).collect(),
            ),
            Type::ImplTrait(o) => node("impl", o.bounds.iter().map(|b| self.bound(b)).collect()),
            Type::Never(_) => a("!"),
            Type::Infer(_) => a("_"),
            Type::Macro(m) => {
                let (path, n) = self.macro_call(&m.mac);
                sx!("macro", path, n)
            }
            _ => self.verb(),
        }
    }
}
