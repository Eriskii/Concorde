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

impl Syn<'_> {
    pub fn verb(&self) -> S {
        self.verbatim.set(true);
        a("verbatim")
    }

    pub fn opaque<T: ToTokens>(&self, t: &T) -> S {
        node("opaque", vec![a(leaf_count(t.to_token_stream(), self.text).to_string())])
    }

    /// Source text of a literal (a negative literal syn builds in patterns and const arguments includes its sign).
    pub fn lit_text(&self, l: &Lit) -> String {
        let r = l.span().byte_range();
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
                node(if matches!(at.style, AttrStyle::Inner(_)) { "attr!" } else { "attr" }, vec![a(name)])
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
                if r.in_token.is_some() {
                    format!("pub(in {})", path.join("::"))
                } else {
                    format!("pub({})", path.join("::"))
                }
            }
        })
    }

    pub fn abi(&self, abi: &Abi) -> S {
        node("extern", abi.name.iter().map(|n| a(n.token().to_string())).collect())
    }

    pub fn sig_quals(&self, defaultness: bool, sig: &Signature) -> S {
        let mut q = Vec::new();
        if defaultness {
            q.push(a("default"));
        }
        if sig.constness.is_some() {
            q.push(a("const"));
        }
        if sig.asyncness.is_some() {
            q.push(a("async"));
        }
        if sig.unsafety.is_some() {
            q.push(a("unsafe"));
        }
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
            GenericParam::Lifetime(l) => node(
                "lifetime",
                vec![
                    a(format!("'{}", id(&l.lifetime.ident))),
                    l_(l.bounds.iter().map(|b| a(format!("'{}", id(&b.ident)))).collect()),
                ],
            ),
            GenericParam::Type(t) => node(
                "type",
                vec![
                    a(id(&t.ident)),
                    l_(t.bounds.iter().map(|b| self.bound(b)).collect()),
                    t.default.as_ref().map_or(a("-"), |d| self.ty(d)),
                ],
            ),
            GenericParam::Const(c) => node(
                "const",
                vec![a(id(&c.ident)), self.ty(&c.ty), c.default.as_ref().map_or(a("-"), |d| self.cexpr(d))],
            ),
        }
    }

    pub fn where_clause(&self, g: &Generics) -> S {
        let Some(w) = &g.where_clause else { return node("where", vec![]) };
        node(
            "where",
            w.predicates
                .iter()
                .map(|p| match p {
                    WherePredicate::Lifetime(l) => node(
                        "wl",
                        vec![
                            a(format!("'{}", id(&l.lifetime.ident))),
                            l_(l.bounds.iter().map(|b| a(format!("'{}", id(&b.ident)))).collect()),
                        ],
                    ),
                    WherePredicate::Type(t) => node(
                        "wt",
                        vec![
                            self.binder(&t.lifetimes),
                            self.ty(&t.bounded_ty),
                            l_(t.bounds.iter().map(|b| self.bound(b)).collect()),
                        ],
                    ),
                    _ => self.verb(),
                })
                .collect(),
        )
    }

    pub fn binder(&self, b: &Option<BoundLifetimes>) -> S {
        match b {
            None => a("-"),
            Some(b) => node("for", b.lifetimes.iter().map(|p| self.gparam(p)).collect()),
        }
    }

    pub fn bound(&self, b: &TypeParamBound) -> S {
        match b {
            TypeParamBound::Lifetime(lt) => node("lifetime-bound", vec![a(format!("'{}", id(&lt.ident)))]),
            TypeParamBound::Trait(t) => {
                let m = if matches!(t.modifier, TraitBoundModifier::Maybe(_)) { vec![a("?")] } else { vec![] };
                node("bound", vec![l_(m), self.binder(&t.lifetimes), self.path(&t.path)])
            }
            TypeParamBound::PreciseCapture(p) => node(
                "use",
                p.params
                    .iter()
                    .map(|c| match c {
                        CapturedParam::Lifetime(lt) => a(format!("'{}", id(&lt.ident))),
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
        let mut v = vec![a(if leading { "::" } else { "-" })];
        v.extend(p.segments.iter().map(|s| self.seg(s)));
        node("path", v)
    }

    fn seg(&self, s: &PathSegment) -> S {
        let name = a(id(&s.ident));
        match &s.arguments {
            PathArguments::None => node("seg", vec![name]),
            PathArguments::AngleBracketed(ab) => node("seg", vec![name, self.args(ab)]),
            PathArguments::Parenthesized(p) => node(
                "seg",
                vec![name, node("paren", p.inputs.iter().map(|t| self.ty(t)).collect()), self.ret(&p.output)],
            ),
        }
    }

    fn ret(&self, r: &ReturnType) -> S {
        match r {
            ReturnType::Default => a("-"),
            ReturnType::Type(_, t) => self.ty(t),
        }
    }

    fn args(&self, ab: &AngleBracketedGenericArguments) -> S {
        node("args", ab.args.iter().map(|g| self.arg(g)).collect())
    }

    fn gat(&self, g: &Option<AngleBracketedGenericArguments>) -> S {
        g.as_ref().map_or(a("-"), |g| self.args(g))
    }

    pub fn arg(&self, g: &GenericArgument) -> S {
        match g {
            GenericArgument::Lifetime(lt) => a(format!("'{}", id(&lt.ident))),
            GenericArgument::Type(t) => self.ty(t),
            GenericArgument::Const(e) => self.cexpr(e),
            GenericArgument::AssocType(t) => {
                node("assoc-type", vec![a(id(&t.ident)), self.gat(&t.generics), self.ty(&t.ty)])
            }
            GenericArgument::AssocConst(c) => {
                node("assoc-const", vec![a(id(&c.ident)), self.gat(&c.generics), self.cexpr(&c.value)])
            }
            GenericArgument::Constraint(c) => node(
                "constraint",
                vec![a(id(&c.ident)), self.gat(&c.generics), l_(c.bounds.iter().map(|b| self.bound(b)).collect())],
            ),
            _ => self.verb(),
        }
    }

    pub fn ty(&self, t: &Type) -> S {
        match t {
            Type::Path(p) => match &p.qself {
                None => self.path(&p.path),
                Some(q) => node("qpath", vec![self.ty(&q.ty), a(q.position.to_string()), self.path(&p.path)]),
            },
            Type::Reference(r) => node(
                "&",
                vec![
                    r.lifetime.as_ref().map_or(a("-"), |lt| a(format!("'{}", id(&lt.ident)))),
                    a(if r.mutability.is_some() { "mut" } else { "-" }),
                    self.ty(&r.elem),
                ],
            ),
            Type::Ptr(p) => node("*", vec![a(if p.mutability.is_some() { "mut" } else { "const" }), self.ty(&p.elem)]),
            Type::Slice(s) => node("[]", vec![self.ty(&s.elem)]),
            Type::Array(arr) => node("[;]", vec![self.ty(&arr.elem), self.cexpr(&arr.len)]),
            Type::Tuple(t) => node("tuple", t.elems.iter().map(|e| self.ty(e)).collect()),
            Type::Paren(p) => node("paren", vec![self.ty(&p.elem)]),
            Type::Group(g) => self.ty(&g.elem),
            Type::BareFn(f) => {
                let mut q = Vec::new();
                if f.unsafety.is_some() {
                    q.push(a("unsafe"));
                }
                if let Some(abi) = &f.abi {
                    q.push(self.abi(abi));
                }
                node(
                    "fn",
                    vec![
                        self.binder(&f.lifetimes),
                        l_(q),
                        l_(f.inputs.iter().map(|i| self.ty(&i.ty)).collect()),
                        a(if f.variadic.is_some() { "variadic" } else { "-" }),
                        self.ret(&f.output),
                    ],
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
                node("macro", vec![self.path(&m.mac.path), a(leaf_count(m.mac.tokens.clone(), self.text).to_string())])
            }
            _ => self.verb(),
        }
    }
}

fn l_(v: Vec<S>) -> S {
    l(v)
}
