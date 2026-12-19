//! Items and patterns of `Syn`.

use super::lexer::leaf_count;
use super::sx::*;
use super::synp::{Syn, id, lt, member_name};
use syn::*;

impl Syn<'_> {
    pub fn macro_call(&self, m: &Macro) -> (S, S) {
        (self.path(&m.path), a(leaf_count(m.tokens.clone(), self.text).to_string()))
    }

    pub fn pat(&self, p: &Pat) -> S {
        match p {
            Pat::Wild(_) => a("_"),
            Pat::Ident(i) => sx!(
                "pat-ident",
                flag(i.by_ref.is_some(), "ref"),
                flag(i.mutability.is_some(), "mut"),
                a(id(&i.ident)),
                i.subpat.as_ref().map_or_else(d, |(_, s)| self.pat(s)),
            ),
            Pat::Lit(lit) => sx!("pat-lit", a(self.lit_text(&lit.lit))),
            Pat::Range(r) => sx!(
                "pat-range",
                r.start.as_ref().map_or_else(d, |e| a(self.text_of(e))),
                a(if matches!(r.limits, RangeLimits::Closed(_)) { "..=" } else { ".." }),
                r.end.as_ref().map_or_else(d, |e| a(self.text_of(e))),
            ),
            Pat::Path(pp) => self.pat_path(&pp.qself, &pp.path),
            Pat::TupleStruct(t) => {
                sx!("pat-ts", self.pat_path(&t.qself, &t.path), l(t.elems.iter().map(|e| self.pat(e)).collect()))
            }
            Pat::Struct(s) => {
                let fields = s
                    .fields
                    .iter()
                    .map(|f| {
                        let name = member_name(&f.member);
                        if f.colon_token.is_none()
                            && let Pat::Ident(pi) = &*f.pat
                        {
                            return sx!(
                                "field-short",
                                flag(pi.by_ref.is_some(), "ref"),
                                flag(pi.mutability.is_some(), "mut"),
                                a(name),
                            );
                        }
                        sx!("field", a(name), self.pat(&f.pat))
                    })
                    .collect();
                sx!("pat-struct", self.pat_path(&s.qself, &s.path), l(fields), flag(s.rest.is_some(), ".."))
            }
            Pat::Tuple(t) => node("pat-tuple", t.elems.iter().map(|e| self.pat(e)).collect()),
            Pat::Paren(p) => sx!("pat-paren", self.pat(&p.pat)),
            Pat::Slice(s) => node("pat-slice", s.elems.iter().map(|e| self.pat(e)).collect()),
            Pat::Reference(r) => sx!("pat-ref", flag(r.mutability.is_some(), "mut"), self.pat(&r.pat)),
            Pat::Rest(_) => a(".."),
            Pat::Or(o) => node("pat-or", o.cases.iter().map(|c| self.pat(c)).collect()),
            Pat::Macro(m) => {
                let (path, n) = self.macro_call(&m.mac);
                sx!("pat-macro", path, n)
            }
            _ => self.verb(),
        }
    }

    fn pat_path(&self, q: &Option<QSelf>, p: &Path) -> S {
        match q {
            None => self.path(p),
            Some(q) => sx!("qpath", self.ty(&q.ty), a(q.position.to_string()), self.path(p)),
        }
    }

    fn fn_param(&self, f: &FnArg) -> S {
        match f {
            FnArg::Receiver(r) => {
                let (amp, lft) = match &r.reference {
                    Some((_, lft)) => (a("&"), lft.as_ref().map_or_else(d, lt)),
                    None => (d(), d()),
                };
                sx!(
                    "self",
                    amp,
                    lft,
                    flag(r.mutability.is_some(), "mut"),
                    if r.colon_token.is_some() { self.ty(&r.ty) } else { d() },
                )
            }
            FnArg::Typed(t) => sx!("param", self.pat(&t.pat), self.ty(&t.ty)),
        }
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
        vis: S,
        attrs: S,
        sig: &Signature,
        defaultness: bool,
        body: Option<(&Block, usize)>,
    ) -> S {
        let mut ps: Vec<S> = sig.inputs.iter().map(|f| self.fn_param(f)).collect();
        if sig.variadic.is_some() {
            ps.push(sx!("variadic"));
        }
        let body = body.map_or(a("nobody"), |(b, extra)| {
            use quote::ToTokens;
            if self.full {
                return self.plain_block(b);
            }
            sx!("opaque", a((leaf_count(b.to_token_stream(), self.text) + extra).to_string()))
        });
        sx!(
            "fn",
            a(id(&sig.ident)),
            vis,
            self.sig_quals(defaultness, sig),
            attrs,
            self.generics(&sig.generics),
            node("params", ps),
            self.ret(&sig.output),
            self.where_clause(&sig.generics),
            body,
        )
    }

    fn fields(&self, f: &Fields) -> S {
        let field = |fd: &Field| {
            sx!(
                "field",
                a(fd.ident.as_ref().map_or("-".into(), id)),
                self.vis(&fd.vis),
                self.attrs(&fd.attrs),
                self.ty(&fd.ty),
            )
        };
        match f {
            Fields::Named(n) => node("named", n.named.iter().map(field).collect()),
            Fields::Unnamed(u) => node("tuple", u.unnamed.iter().map(field).collect()),
            Fields::Unit => a("unit"),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn type_alias(&self, name: &Ident, vis: S, q: S, attrs: &[Attribute], g: &Generics, bounds: S, ty: Option<&Type>) -> S {
        sx!(
            "type",
            a(id(name)),
            vis,
            q,
            self.attrs(attrs),
            self.generics(g),
            bounds,
            self.where_clause(g),
            ty.map_or_else(d, |t| self.ty(t)),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn const_item(&self, name: &Ident, vis: S, q: S, attrs: &[Attribute], g: &Generics, ty: &Type, expr: Option<&Expr>) -> S {
        sx!(
            "const",
            a(id(name)),
            vis,
            q,
            self.attrs(attrs),
            self.generics(g),
            self.ty(ty),
            expr.map_or_else(d, |e| self.cexpr(e)),
        )
    }

    fn static_item(&self, name: &Ident, vis: &Visibility, mut_: &StaticMutability, attrs: &[Attribute], ty: &Type, expr: Option<&Expr>) -> S {
        sx!(
            "static",
            a(id(name)),
            self.vis(vis),
            flag(matches!(mut_, StaticMutability::Mut(_)), "mut"),
            sx!("q"),
            self.attrs(attrs),
            self.ty(ty),
            expr.map_or_else(d, |e| self.cexpr(e)),
        )
    }

    fn macro_item(&self, mac: &Macro, attrs: &[Attribute]) -> S {
        let (path, n) = self.macro_call(mac);
        sx!("macro", path, n, self.attrs(attrs))
    }

    fn q_default(&self, d: &Option<Token![default]>) -> S {
        node("q", opt_flags(&[(d.is_some(), "default")]))
    }

    fn bounds_l<'a>(&self, b: impl Iterator<Item = &'a TypeParamBound>) -> S {
        l(b.map(|b| self.bound(b)).collect())
    }

    pub fn item(&self, it: &Item) -> S {
        match it {
            Item::Fn(f) => self.fn_item(
                self.vis(&f.vis),
                self.attrs_filtered(&f.attrs, true),
                &f.sig,
                false,
                Some((&f.block, self.hoisted(&f.attrs))),
            ),
            Item::Struct(s) => sx!(
                "struct",
                a(id(&s.ident)),
                self.vis(&s.vis),
                self.attrs(&s.attrs),
                self.generics(&s.generics),
                self.where_clause(&s.generics),
                self.fields(&s.fields),
            ),
            Item::Union(u) => sx!(
                "union",
                a(id(&u.ident)),
                self.vis(&u.vis),
                self.attrs(&u.attrs),
                self.generics(&u.generics),
                self.where_clause(&u.generics),
                self.fields(&Fields::Named(u.fields.clone())),
            ),
            Item::Enum(e) => {
                let vs = e.variants.iter().map(|v| {
                    sx!(
                        "variant",
                        a(id(&v.ident)),
                        self.attrs(&v.attrs),
                        self.fields(&v.fields),
                        v.discriminant.as_ref().map_or_else(d, |(_, e)| self.cexpr(e)),
                    )
                });
                sx!(
                    "enum",
                    a(id(&e.ident)),
                    self.vis(&e.vis),
                    self.attrs(&e.attrs),
                    self.generics(&e.generics),
                    self.where_clause(&e.generics),
                    l(vs.collect()),
                )
            }
            Item::Trait(t) => sx!(
                "trait",
                a(id(&t.ident)),
                self.vis(&t.vis),
                l(opt_flags(&[(t.unsafety.is_some(), "unsafe"), (t.auto_token.is_some(), "auto")])),
                self.attrs(&t.attrs),
                self.generics(&t.generics),
                self.bounds_l(t.supertraits.iter()),
                self.where_clause(&t.generics),
                l(t.items.iter().map(|i| self.trait_item(i)).collect()),
            ),
            Item::TraitAlias(t) => sx!(
                "trait-alias",
                a(id(&t.ident)),
                self.vis(&t.vis),
                self.attrs(&t.attrs),
                self.generics(&t.generics),
                self.bounds_l(t.bounds.iter()),
                self.where_clause(&t.generics),
            ),
            Item::Impl(i) => {
                let tr = i.trait_.as_ref().map_or_else(d, |(neg, p, _)| sx!("trait", flag(neg.is_some(), "!"), self.path(p)));
                sx!(
                    "impl",
                    l(opt_flags(&[(i.defaultness.is_some(), "default"), (i.unsafety.is_some(), "unsafe")])),
                    self.attrs(&i.attrs),
                    self.generics(&i.generics),
                    tr,
                    self.ty(&i.self_ty),
                    self.where_clause(&i.generics),
                    l(i.items.iter().map(|x| self.impl_item(x)).collect()),
                )
            }
            Item::Type(t) => self.type_alias(&t.ident, self.vis(&t.vis), sx!("q"), &t.attrs, &t.generics, l(vec![]), Some(&t.ty)),
            Item::Const(c) => self.const_item(&c.ident, self.vis(&c.vis), sx!("q"), &c.attrs, &c.generics, &c.ty, Some(&c.expr)),
            Item::Static(s) => self.static_item(&s.ident, &s.vis, &s.mutability, &s.attrs, &s.ty, Some(&s.expr)),
            Item::Mod(m) => sx!(
                "mod",
                a(id(&m.ident)),
                self.vis(&m.vis),
                self.attrs(&m.attrs),
                m.content.as_ref().map_or(a(";"), |(_, items)| l(items.iter().map(|i| self.item(i)).collect())),
            ),
            Item::Use(u) => {
                let mut leaves = Vec::new();
                let prefix = if u.leading_colon.is_some() { vec![String::new()] } else { vec![] };
                self.use_leaves(&u.tree, prefix, &mut leaves);
                sx!("use", self.vis(&u.vis), self.attrs(&u.attrs), l(leaves))
            }
            Item::ExternCrate(e) => sx!(
                "extern-crate",
                a(id(&e.ident)),
                a(e.rename.as_ref().map_or("-".into(), |(_, r)| id(r))),
                self.vis(&e.vis),
                self.attrs(&e.attrs),
            ),
            Item::ForeignMod(m) => {
                let mut q = opt_flags(&[(m.unsafety.is_some(), "unsafe")]);
                q.push(self.abi(&m.abi));
                sx!("extern-block", node("q", q), self.attrs(&m.attrs), l(m.items.iter().map(|i| self.foreign_item(i)).collect()))
            }
            Item::Macro(m) => match &m.ident {
                Some(name) => sx!("macro-rules", a(id(name)), self.attrs(&m.attrs)),
                None => self.macro_item(&m.mac, &m.attrs),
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
                out.push(sx!("import", a(prefix.join("::"))));
            }
            UseTree::Rename(r) => {
                prefix.push(id(&r.ident));
                out.push(sx!("import", a(prefix.join("::")), a("as"), a(id(&r.rename))));
            }
            UseTree::Glob(_) => out.push(sx!("import", a(format!("{}::*", prefix.join("::"))))),
            UseTree::Group(g) => g.items.iter().for_each(|i| self.use_leaves(i, prefix.clone(), out)),
        }
    }

    fn trait_item(&self, it: &TraitItem) -> S {
        match it {
            TraitItem::Fn(f) => self.fn_item(d(), self.attrs_filtered(&f.attrs, true), &f.sig, false, f.default.as_ref().map(|b| (b, self.hoisted(&f.attrs)))),
            TraitItem::Const(c) => self.const_item(&c.ident, d(), sx!("q"), &c.attrs, &c.generics, &c.ty, c.default.as_ref().map(|(_, e)| e)),
            TraitItem::Type(t) => self.type_alias(&t.ident, d(), sx!("q"), &t.attrs, &t.generics, self.bounds_l(t.bounds.iter()), t.default.as_ref().map(|(_, ty)| ty)),
            TraitItem::Macro(m) => self.macro_item(&m.mac, &m.attrs),
            _ => self.verb(),
        }
    }

    fn impl_item(&self, it: &ImplItem) -> S {
        match it {
            ImplItem::Fn(f) => self.fn_item(self.vis(&f.vis), self.attrs_filtered(&f.attrs, true), &f.sig, f.defaultness.is_some(), Some((&f.block, self.hoisted(&f.attrs)))),
            ImplItem::Const(c) => self.const_item(&c.ident, self.vis(&c.vis), self.q_default(&c.defaultness), &c.attrs, &c.generics, &c.ty, Some(&c.expr)),
            ImplItem::Type(t) => self.type_alias(&t.ident, self.vis(&t.vis), self.q_default(&t.defaultness), &t.attrs, &t.generics, l(vec![]), Some(&t.ty)),
            ImplItem::Macro(m) => self.macro_item(&m.mac, &m.attrs),
            _ => self.verb(),
        }
    }

    fn foreign_item(&self, it: &ForeignItem) -> S {
        match it {
            ForeignItem::Fn(f) => self.fn_item(self.vis(&f.vis), self.attrs(&f.attrs), &f.sig, false, None),
            ForeignItem::Static(s) => self.static_item(&s.ident, &s.vis, &s.mutability, &s.attrs, &s.ty, None),
            ForeignItem::Type(t) => self.type_alias(&t.ident, self.vis(&t.vis), sx!("q"), &t.attrs, &t.generics, l(vec![]), None),
            ForeignItem::Macro(m) => self.macro_item(&m.mac, &m.attrs),
            _ => self.verb(),
        }
    }

    pub fn file(&self, f: &File) -> S {
        let mut v = vec![self.attrs(&f.attrs)];
        v.extend(f.items.iter().map(|i| self.item(i)));
        node("file", v)
    }
}
