//! Items and patterns of `Syn`.

use super::lexer::leaf_count;
use super::sx::*;
use super::synp::{Syn, id};
use syn::*;

fn l_(v: Vec<S>) -> S {
    l(v)
}

impl Syn<'_> {
    pub fn macro_call(&self, m: &Macro) -> (S, S) {
        (self.path(&m.path), a(leaf_count(m.tokens.clone(), self.text).to_string()))
    }

    pub fn pat(&self, p: &Pat) -> S {
        match p {
            Pat::Wild(_) => a("_"),
            Pat::Ident(i) => node(
                "pat-ident",
                vec![
                    a(if i.by_ref.is_some() { "ref" } else { "-" }),
                    a(if i.mutability.is_some() { "mut" } else { "-" }),
                    a(id(&i.ident)),
                    i.subpat.as_ref().map_or(a("-"), |(_, s)| self.pat(s)),
                ],
            ),
            Pat::Lit(lit) => node("pat-lit", vec![a(self.lit_text(&lit.lit))]),
            Pat::Range(r) => {
                let incl = matches!(r.limits, RangeLimits::Closed(_));
                node(
                    "pat-range",
                    vec![
                        r.start.as_ref().map_or(a("-"), |e| a(self.text_of(e))),
                        a(if incl { "..=" } else { ".." }),
                        r.end.as_ref().map_or(a("-"), |e| a(self.text_of(e))),
                    ],
                )
            }
            Pat::Path(pp) => self.pat_path(&pp.qself, &pp.path),
            Pat::TupleStruct(t) => node(
                "pat-ts",
                vec![self.pat_path(&t.qself, &t.path), l_(t.elems.iter().map(|e| self.pat(e)).collect())],
            ),
            Pat::Struct(s) => {
                let fields = s
                    .fields
                    .iter()
                    .map(|f| {
                        let name = match &f.member {
                            Member::Named(i) => id(i),
                            Member::Unnamed(i) => i.index.to_string(),
                        };
                        if f.colon_token.is_none()
                            && let Pat::Ident(pi) = &*f.pat
                        {
                            {
                                return node(
                                    "field-short",
                                    vec![
                                        a(if pi.by_ref.is_some() { "ref" } else { "-" }),
                                        a(if pi.mutability.is_some() { "mut" } else { "-" }),
                                        a(name),
                                    ],
                                );
                            }
                        }
                        node("field", vec![a(name), self.pat(&f.pat)])
                    })
                    .collect();
                node(
                    "pat-struct",
                    vec![self.pat_path(&s.qself, &s.path), l_(fields), a(if s.rest.is_some() { ".." } else { "-" })],
                )
            }
            Pat::Tuple(t) => node("pat-tuple", t.elems.iter().map(|e| self.pat(e)).collect()),
            Pat::Paren(p) => node("pat-paren", vec![self.pat(&p.pat)]),
            Pat::Slice(s) => node("pat-slice", s.elems.iter().map(|e| self.pat(e)).collect()),
            Pat::Reference(r) => {
                node("pat-ref", vec![a(if r.mutability.is_some() { "mut" } else { "-" }), self.pat(&r.pat)])
            }
            Pat::Rest(_) => a(".."),
            Pat::Or(o) => node("pat-or", o.cases.iter().map(|c| self.pat(c)).collect()),
            Pat::Macro(m) => {
                let (path, n) = self.macro_call(&m.mac);
                node("pat-macro", vec![path, n])
            }
            _ => self.verb(),
        }
    }

    fn pat_path(&self, q: &Option<QSelf>, p: &Path) -> S {
        match q {
            None => self.path(p),
            Some(q) => node("qpath", vec![self.ty(&q.ty), a(q.position.to_string()), self.path(p)]),
        }
    }

    fn fn_param(&self, f: &FnArg) -> S {
        match f {
            FnArg::Receiver(r) => {
                let (amp, lt) = match &r.reference {
                    Some((_, lt)) => (a("&"), lt.as_ref().map_or(a("-"), |lt| a(format!("'{}", id(&lt.ident))))),
                    None => (a("-"), a("-")),
                };
                node(
                    "self",
                    vec![
                        amp,
                        lt,
                        a(if r.mutability.is_some() { "mut" } else { "-" }),
                        if r.colon_token.is_some() { self.ty(&r.ty) } else { a("-") },
                    ],
                )
            }
            FnArg::Typed(t) => node("param", vec![self.pat(&t.pat), self.ty(&t.ty)]),
        }
    }

    fn sig_parts(&self, sig: &Signature, defaultness: bool) -> (S, S, S, S) {
        let mut ps: Vec<S> = sig.inputs.iter().map(|f| self.fn_param(f)).collect();
        if sig.variadic.is_some() {
            ps.push(node("variadic", vec![]));
        }
        let ret = match &sig.output {
            ReturnType::Default => a("-"),
            ReturnType::Type(_, t) => self.ty(t),
        };
        (self.sig_quals(defaultness, sig), self.generics(&sig.generics), node("params", ps), ret)
    }

    /// Leaf tokens of the inner attributes syn hoisted out of a body block (our opaque body still contains them).
    fn hoisted(&self, attrs: &[Attribute]) -> usize {
        use quote::ToTokens;
        attrs
            .iter()
            .filter(|at| matches!(at.style, AttrStyle::Inner(_)))
            .map(|at| leaf_count(at.to_token_stream(), self.text))
            .sum()
    }

    fn fn_item(
        &self,
        name: &Ident,
        vis: S,
        attrs: S,
        sig: &Signature,
        defaultness: bool,
        body: Option<(&Block, usize)>,
    ) -> S {
        let (q, g, params, ret) = self.sig_parts(sig, defaultness);
        let body = body.map_or(a("nobody"), |(b, extra)| {
            use quote::ToTokens;
            if self.full {
                return self.plain_block(b);
            }
            node("opaque", vec![a((leaf_count(b.to_token_stream(), self.text) + extra).to_string())])
        });
        node("fn", vec![a(id(name)), vis, q, attrs, g, params, ret, self.where_clause(&sig.generics), body])
    }

    fn fields(&self, f: &Fields) -> S {
        let field = |fd: &Field| {
            node(
                "field",
                vec![
                    a(fd.ident.as_ref().map_or("-".into(), id)),
                    self.vis(&fd.vis),
                    self.attrs(&fd.attrs),
                    self.ty(&fd.ty),
                ],
            )
        };
        match f {
            Fields::Named(n) => node("named", n.named.iter().map(field).collect()),
            Fields::Unnamed(u) => node("tuple", u.unnamed.iter().map(field).collect()),
            Fields::Unit => a("unit"),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn type_alias(&self, name: &Ident, vis: S, q: S, attrs: S, g: &Generics, bounds: S, ty: Option<&Type>) -> S {
        node(
            "type",
            vec![
                a(id(name)),
                vis,
                q,
                attrs,
                self.generics(g),
                bounds,
                self.where_clause(g),
                ty.map_or(a("-"), |t| self.ty(t)),
            ],
        )
    }

    fn q_default(&self, d: &Option<Token![default]>) -> S {
        node("q", if d.is_some() { vec![a("default")] } else { vec![] })
    }

    fn bounds_l<'a>(&self, b: impl Iterator<Item = &'a TypeParamBound>) -> S {
        l_(b.map(|b| self.bound(b)).collect())
    }

    pub fn item(&self, it: &Item) -> S {
        let none = || a("-");
        match it {
            Item::Fn(f) => self.fn_item(
                &f.sig.ident,
                self.vis(&f.vis),
                self.attrs_filtered(&f.attrs, true),
                &f.sig,
                false,
                Some((&f.block, self.hoisted(&f.attrs))),
            ),
            Item::Struct(s) => node(
                "struct",
                vec![
                    a(id(&s.ident)),
                    self.vis(&s.vis),
                    self.attrs(&s.attrs),
                    self.generics(&s.generics),
                    self.where_clause(&s.generics),
                    self.fields(&s.fields),
                ],
            ),
            Item::Union(u) => node(
                "union",
                vec![
                    a(id(&u.ident)),
                    self.vis(&u.vis),
                    self.attrs(&u.attrs),
                    self.generics(&u.generics),
                    self.where_clause(&u.generics),
                    self.fields(&Fields::Named(u.fields.clone())),
                ],
            ),
            Item::Enum(e) => {
                let vs = e.variants.iter().map(|v| {
                    node(
                        "variant",
                        vec![
                            a(id(&v.ident)),
                            self.attrs(&v.attrs),
                            self.fields(&v.fields),
                            v.discriminant.as_ref().map_or(none(), |(_, d)| self.cexpr(d)),
                        ],
                    )
                });
                node(
                    "enum",
                    vec![
                        a(id(&e.ident)),
                        self.vis(&e.vis),
                        self.attrs(&e.attrs),
                        self.generics(&e.generics),
                        self.where_clause(&e.generics),
                        l_(vs.collect()),
                    ],
                )
            }
            Item::Trait(t) => {
                let mut q = Vec::new();
                if t.unsafety.is_some() {
                    q.push(a("unsafe"));
                }
                if t.auto_token.is_some() {
                    q.push(a("auto"));
                }
                let items = t.items.iter().map(|i| self.trait_item(i)).collect();
                node(
                    "trait",
                    vec![
                        a(id(&t.ident)),
                        self.vis(&t.vis),
                        l_(q),
                        self.attrs(&t.attrs),
                        self.generics(&t.generics),
                        self.bounds_l(t.supertraits.iter()),
                        self.where_clause(&t.generics),
                        l_(items),
                    ],
                )
            }
            Item::TraitAlias(t) => node(
                "trait-alias",
                vec![
                    a(id(&t.ident)),
                    self.vis(&t.vis),
                    self.attrs(&t.attrs),
                    self.generics(&t.generics),
                    self.bounds_l(t.bounds.iter()),
                    self.where_clause(&t.generics),
                ],
            ),
            Item::Impl(i) => {
                let mut q = Vec::new();
                if i.defaultness.is_some() {
                    q.push(a("default"));
                }
                if i.unsafety.is_some() {
                    q.push(a("unsafe"));
                }
                let tr = i.trait_.as_ref().map_or(none(), |(neg, p, _)| {
                    node("trait", vec![a(if neg.is_some() { "!" } else { "-" }), self.path(p)])
                });
                let items = i.items.iter().map(|x| self.impl_item(x)).collect();
                node(
                    "impl",
                    vec![
                        l_(q),
                        self.attrs(&i.attrs),
                        self.generics(&i.generics),
                        tr,
                        self.ty(&i.self_ty),
                        self.where_clause(&i.generics),
                        l_(items),
                    ],
                )
            }
            Item::Type(t) => self.type_alias(
                &t.ident,
                self.vis(&t.vis),
                node("q", vec![]),
                self.attrs(&t.attrs),
                &t.generics,
                l_(vec![]),
                Some(&t.ty),
            ),
            Item::Const(c) => node(
                "const",
                vec![
                    a(id(&c.ident)),
                    self.vis(&c.vis),
                    node("q", vec![]),
                    self.attrs(&c.attrs),
                    self.generics(&c.generics),
                    self.ty(&c.ty),
                    self.cexpr(&c.expr),
                ],
            ),
            Item::Static(s) => node(
                "static",
                vec![
                    a(id(&s.ident)),
                    self.vis(&s.vis),
                    a(if matches!(s.mutability, StaticMutability::Mut(_)) { "mut" } else { "-" }),
                    node("q", vec![]),
                    self.attrs(&s.attrs),
                    self.ty(&s.ty),
                    self.cexpr(&s.expr),
                ],
            ),
            Item::Mod(m) => node(
                "mod",
                vec![
                    a(id(&m.ident)),
                    self.vis(&m.vis),
                    self.attrs(&m.attrs),
                    m.content.as_ref().map_or(a(";"), |(_, items)| l_(items.iter().map(|i| self.item(i)).collect())),
                ],
            ),
            Item::Use(u) => {
                let mut leaves = Vec::new();
                let prefix = if u.leading_colon.is_some() { vec![String::new()] } else { vec![] };
                self.use_leaves(&u.tree, prefix, &mut leaves);
                node("use", vec![self.vis(&u.vis), self.attrs(&u.attrs), l_(leaves)])
            }
            Item::ExternCrate(e) => node(
                "extern-crate",
                vec![
                    a(id(&e.ident)),
                    a(e.rename.as_ref().map_or("-".into(), |(_, r)| id(r))),
                    self.vis(&e.vis),
                    self.attrs(&e.attrs),
                ],
            ),
            Item::ForeignMod(m) => {
                let mut q = Vec::new();
                if m.unsafety.is_some() {
                    q.push(a("unsafe"));
                }
                q.push(self.abi(&m.abi));
                node(
                    "extern-block",
                    vec![
                        node("q", q),
                        self.attrs(&m.attrs),
                        l_(m.items.iter().map(|i| self.foreign_item(i)).collect()),
                    ],
                )
            }
            Item::Macro(m) => match &m.ident {
                Some(name) => node("macro-rules", vec![a(id(name)), self.attrs(&m.attrs)]),
                None => {
                    let (path, n) = self.macro_call(&m.mac);
                    node("macro", vec![path, n, self.attrs(&m.attrs)])
                }
            },
            _ => self.verb(),
        }
    }

    fn use_leaves(&self, t: &UseTree, mut prefix: Vec<String>, out: &mut Vec<S>) {
        match t {
            UseTree::Path(p) => {
                prefix.push(id(&p.ident));
                self.use_leaves(&p.tree, prefix, out);
            }
            UseTree::Name(n) => {
                prefix.push(id(&n.ident));
                out.push(node("import", vec![a(prefix.join("::"))]));
            }
            UseTree::Rename(r) => {
                prefix.push(id(&r.ident));
                out.push(node("import", vec![a(prefix.join("::")), a("as"), a(id(&r.rename))]));
            }
            UseTree::Glob(_) => out.push(node("import", vec![a(format!("{}::*", prefix.join("::")))])),
            UseTree::Group(g) => {
                for i in &g.items {
                    self.use_leaves(i, prefix.clone(), out);
                }
            }
        }
    }

    fn trait_item(&self, it: &TraitItem) -> S {
        match it {
            TraitItem::Fn(f) => self.fn_item(
                &f.sig.ident,
                a("-"),
                self.attrs_filtered(&f.attrs, true),
                &f.sig,
                false,
                f.default.as_ref().map(|b| (b, self.hoisted(&f.attrs))),
            ),
            TraitItem::Const(c) => node(
                "const",
                vec![
                    a(id(&c.ident)),
                    a("-"),
                    node("q", vec![]),
                    self.attrs(&c.attrs),
                    self.generics(&c.generics),
                    self.ty(&c.ty),
                    c.default.as_ref().map_or(a("-"), |(_, e)| self.cexpr(e)),
                ],
            ),
            TraitItem::Type(t) => self.type_alias(
                &t.ident,
                a("-"),
                node("q", vec![]),
                self.attrs(&t.attrs),
                &t.generics,
                self.bounds_l(t.bounds.iter()),
                t.default.as_ref().map(|(_, ty)| ty),
            ),
            TraitItem::Macro(m) => {
                let (path, n) = self.macro_call(&m.mac);
                node("macro", vec![path, n, self.attrs(&m.attrs)])
            }
            _ => self.verb(),
        }
    }

    fn impl_item(&self, it: &ImplItem) -> S {
        match it {
            ImplItem::Fn(f) => self.fn_item(
                &f.sig.ident,
                self.vis(&f.vis),
                self.attrs_filtered(&f.attrs, true),
                &f.sig,
                f.defaultness.is_some(),
                Some((&f.block, self.hoisted(&f.attrs))),
            ),
            ImplItem::Const(c) => node(
                "const",
                vec![
                    a(id(&c.ident)),
                    self.vis(&c.vis),
                    self.q_default(&c.defaultness),
                    self.attrs(&c.attrs),
                    self.generics(&c.generics),
                    self.ty(&c.ty),
                    self.cexpr(&c.expr),
                ],
            ),
            ImplItem::Type(t) => self.type_alias(
                &t.ident,
                self.vis(&t.vis),
                self.q_default(&t.defaultness),
                self.attrs(&t.attrs),
                &t.generics,
                l_(vec![]),
                Some(&t.ty),
            ),
            ImplItem::Macro(m) => {
                let (path, n) = self.macro_call(&m.mac);
                node("macro", vec![path, n, self.attrs(&m.attrs)])
            }
            _ => self.verb(),
        }
    }

    fn foreign_item(&self, it: &ForeignItem) -> S {
        match it {
            ForeignItem::Fn(f) => {
                self.fn_item(&f.sig.ident, self.vis(&f.vis), self.attrs(&f.attrs), &f.sig, false, None)
            }
            ForeignItem::Static(s) => node(
                "static",
                vec![
                    a(id(&s.ident)),
                    self.vis(&s.vis),
                    a(if matches!(s.mutability, StaticMutability::Mut(_)) { "mut" } else { "-" }),
                    node("q", vec![]),
                    self.attrs(&s.attrs),
                    self.ty(&s.ty),
                    a("-"),
                ],
            ),
            ForeignItem::Type(t) => self.type_alias(
                &t.ident,
                self.vis(&t.vis),
                node("q", vec![]),
                self.attrs(&t.attrs),
                &t.generics,
                l_(vec![]),
                None,
            ),
            ForeignItem::Macro(m) => {
                let (path, n) = self.macro_call(&m.mac);
                node("macro", vec![path, n, self.attrs(&m.attrs)])
            }
            _ => self.verb(),
        }
    }

    pub fn file(&self, f: &File) -> S {
        let mut v = vec![self.attrs(&f.attrs)];
        v.extend(f.items.iter().map(|i| self.item(i)));
        node("file", v)
    }
}
