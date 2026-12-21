//! Items, fields, parameters and patterns of `Ours`.

use super::ours::{Ours, has};
use super::sx::*;
use concorde_syntax::ast as k;

impl Ours<'_> {
    fn where_of(&self, i: usize) -> S {
        match self.find(i, k::WHERE) {
            Some(w) => node("where", self.kids(w).into_iter().map(|p| self.pred(p)).collect()),
            None => sx!("where"),
        }
    }

    fn pred(&self, p: usize) -> S {
        let kids = self.kids(p);
        if self.f.kind(p) == k::WHERE_LIFETIME {
            return sx!("wl", self.lt(p), l(kids.iter().map(|&c| self.lt(c)).collect()));
        }
        let binder = kids.iter().find(|&&c| self.f.kind(c) == k::BINDER).map(|&c| self.binder(c));
        let rest: Vec<usize> = kids.iter().copied().filter(|&c| self.f.kind(c) != k::BINDER).collect();
        sx!("wt", binder.unwrap_or_else(d), self.ty(rest[0]), l(rest[1..].iter().map(|&b| self.bound(b)).collect()))
    }

    fn fields(&self, i: usize) -> S {
        match self.find(i, k::FIELDS) {
            None => a("unit"),
            Some(fs) => {
                let named = has(self.f.flags(fs), k::F_NAMED);
                let items = self.kids(fs).into_iter().map(|fd| {
                    let ty = self.kids(fd).into_iter().rev().find(|&c| self.is_ty(c)).unwrap();
                    let name = if self.f.pay[fd] == u32::MAX { "-".into() } else { self.sym(fd) };
                    sx!("field", a(name), self.vis(fd), self.attrs(fd), self.ty(ty))
                });
                node(if named { "named" } else { "tuple" }, items.collect())
            }
        }
    }

    fn is_ty(&self, c: usize) -> bool {
        (k::TY_PATH..=k::TY_TYPEOF).contains(&self.f.kind(c))
    }

    fn param(&self, p: usize) -> S {
        let fl = self.f.flags(p);
        let kids = self.non_attrs(p);
        if self.f.kind(p) == k::SELF_PARAM {
            let (lt, rest) = if !kids.is_empty() && self.f.kind(kids[0]) == k::LIFETIME {
                (self.lt(kids[0]), &kids[1..])
            } else {
                (d(), &kids[..])
            };
            return sx!(
                "self",
                flag(has(fl, k::F_REF), "&"),
                lt,
                flag(has(fl, k::F_SELF_MUT), "mut"),
                rest.first().map_or_else(d, |&t| self.ty(t)),
            );
        }
        if has(fl, k::F_VARIADIC) {
            return sx!("variadic");
        }
        if kids.len() == 1 {
            return sx!("param", d(), self.ty(kids[0]));
        }
        sx!("param", self.pat(kids[0]), self.ty(kids[1]))
    }

    pub fn item(&self, i: usize) -> S {
        let f = self.f;
        let fl = f.flags(i);
        let kids = self.kids(i);
        let name = self.sym(i);
        let (vis, attrs) = (self.vis(i), self.attrs(i));
        match f.kind(i) {
            k::FN => {
                let params = self.find(i, k::PARAMS).unwrap();
                let ps: Vec<S> = self.kids(params).into_iter().map(|p| self.param(p)).collect();
                let after_params = kids.iter().position(|&c| c == params).unwrap() + 1;
                let ret = if has(fl, k::F_HAS_RET) { self.ty(kids[after_params]) } else { d() };
                let body = self.find(i, k::FN_BODY).map_or(a("nobody"), |b| self.body(b));
                sx!("fn", a(name), vis, self.quals(i), attrs, self.generics_of(i), node("params", ps), ret, self.where_of(i), body)
            }
            k::STRUCT | k::UNION => {
                let tag = if f.kind(i) == k::STRUCT { "struct" } else { "union" };
                sx!(tag, a(name), vis, attrs, self.generics_of(i), self.where_of(i), self.fields(i))
            }
            k::ENUM => {
                let vs: Vec<S> = kids
                    .iter()
                    .copied()
                    .filter(|&c| f.kind(c) == k::VARIANT)
                    .map(|v| {
                        let disc = self.find(v, k::DISCR).map_or_else(d, |x| self.cexpr(x));
                        sx!("variant", a(self.sym(v)), self.attrs(v), self.fields(v), disc)
                    })
                    .collect();
                sx!("enum", a(name), vis, attrs, self.generics_of(i), self.where_of(i), l(vs))
            }
            k::TRAIT => {
                let supers: Vec<S> = kids.iter().copied().filter(|&c| self.is_bound(c)).map(|b| self.bound(b)).collect();
                if has(fl, k::F_ALIAS) {
                    return sx!("trait-alias", a(name), vis, attrs, self.generics_of(i), l(supers), self.where_of(i));
                }
                let q = flags_of(fl, &[(k::F_UNSAFE, "unsafe"), (k::F_AUTO, "auto")]);
                let items = self.find(i, k::ITEM_LIST).map_or(vec![], |x| self.items_in(x));
                sx!("trait", a(name), vis, l(q), attrs, self.generics_of(i), l(supers), self.where_of(i), l(items))
            }
            k::IMPL => {
                let tys: Vec<usize> = kids.iter().copied().filter(|&c| self.is_ty(c)).collect();
                let (tr, self_ty) = if has(fl, k::F_TRAIT) {
                    (sx!("trait", flag(has(fl, k::F_NEG), "!"), self.ty(tys[0])), tys[1])
                } else {
                    (d(), tys[0])
                };
                let q = flags_of(fl, &[(k::F_DEFAULT, "default"), (k::F_UNSAFE, "unsafe")]);
                let items = self.find(i, k::ITEM_LIST).map_or(vec![], |x| self.items_in(x));
                sx!("impl", l(q), attrs, self.generics_of(i), tr, self.ty(self_ty), self.where_of(i), l(items))
            }
            k::TYPE_ALIAS => {
                let bounds: Vec<S> = kids.iter().copied().filter(|&c| self.is_bound(c)).map(|b| self.bound(b)).collect();
                let ty = kids
                    .iter()
                    .rev()
                    .find(|&&c| self.is_ty(c))
                    .filter(|_| has(fl, k::F_HAS_TYPE))
                    .map_or_else(d, |&t| self.ty(t));
                sx!("type", a(name), vis, self.quals(i), attrs, self.generics_of(i), l(bounds), self.where_of(i), ty)
            }
            k::CONST | k::STATIC => {
                let ty = kids.iter().find(|&&c| self.is_ty(c)).map(|&t| self.ty(t)).unwrap();
                let init = self.find(i, k::CONST_INIT).map_or_else(d, |c| self.cexpr(c));
                if f.kind(i) == k::CONST {
                    sx!("const", a(name), vis, self.quals(i), attrs, self.generics_of(i), ty, init)
                } else {
                    sx!("static", a(name), vis, flag(has(fl, k::F_MUT), "mut"), self.quals(i), attrs, ty, init)
                }
            }
            k::MOD => {
                let items = self.find(i, k::ITEM_LIST).map(|x| self.items_in(x));
                sx!("mod", a(name), vis, attrs, items.map_or(a(";"), l))
            }
            k::USE => {
                let mut leaves = Vec::new();
                for t in kids.iter().copied().filter(|&c| f.kind(c) == k::USE_TREE) {
                    self.use_leaves(t, vec![], &mut leaves);
                }
                sx!("use", vis, attrs, l(leaves))
            }
            k::EXTERN_CRATE => {
                let alias = self.find(i, k::NAME).map_or("-".into(), |n| self.sym(n));
                sx!("extern-crate", a(name), a(alias), vis, attrs)
            }
            k::EXTERN_BLOCK => {
                let items = self.find(i, k::ITEM_LIST).map_or(vec![], |x| self.items_in(x));
                sx!("extern-block", self.quals(i), attrs, l(items))
            }
            k::MACRO_CALL => {
                let (path, n) = self.macro_head(&kids, fl);
                sx!("macro", path, n, attrs)
            }
            k::MACRO_RULES => sx!("macro-rules", a(name), attrs),
            k::MACRO2 => a("verbatim"),
            other => a(format!("?item{}", k::kind_name(other))),
        }
    }

    fn use_leaves(&self, t: usize, mut prefix: Vec<String>, out: &mut Vec<S>) {
        let f = self.f;
        let fl = f.flags(t);
        if has(fl, k::F_GLOBAL) && prefix.is_empty() {
            prefix.push(String::new());
        }
        let kids = self.kids(t);
        for &c in kids.iter().filter(|&&c| f.kind(c) == k::PATH_SEG) {
            prefix.push(self.sym(c));
        }
        if has(fl, k::F_GROUP) {
            for &c in kids.iter().filter(|&&c| f.kind(c) == k::USE_TREE) {
                self.use_leaves(c, prefix.clone(), out);
            }
            return;
        }
        let path = prefix.join("::");
        if has(fl, k::F_GLOB) {
            out.push(sx!("import", a(format!("{path}::*"))));
        } else if f.pay[t] != u32::MAX {
            out.push(sx!("import", a(path), a("as"), a(self.sym(t))));
        } else {
            out.push(sx!("import", a(path)));
        }
    }

    pub fn pat(&self, p: usize) -> S {
        let f = self.f;
        let fl = f.flags(p);
        let kids = self.non_attrs(p);
        let list = |ks: &[usize]| ks.iter().map(|&c| self.pat(c)).collect::<Vec<_>>();
        match f.kind(p) {
            k::PAT_WILD => a("_"),
            k::PAT_IDENT => sx!(
                "pat-ident",
                flag(has(fl, k::F_PAT_REF), "ref"),
                flag(has(fl, k::F_PAT_MUT), "mut"),
                a(self.sym(p)),
                kids.first().map_or_else(d, |&s| self.pat(s)),
            ),
            k::PAT_LIT => sx!("pat-lit", a(self.opaque_text(p))),
            k::PAT_RANGE => {
                // bounds: PAT_LIT or PAT_PATH children; which side is missing follows from token positions.
                let range_op_tok = self.range_op_pos(p, &kids);
                let (mut lo, mut hi) = (d(), d());
                for &c in &kids {
                    let b = a(self.opaque_text(c));
                    if f.lo[c] < range_op_tok { lo = b } else { hi = b }
                }
                sx!("pat-range", lo, a(if has(fl, k::F_RANGE_INCL) { "..=" } else { ".." }), hi)
            }
            k::PAT_PATH => self.qpath(p, &kids, fl),
            k::PAT_TUPLE_STRUCT => {
                sx!("pat-ts", self.qpath(kids[0], &self.kids(kids[0]), f.flags(kids[0])), l(list(&kids[1..])))
            }
            k::PAT_STRUCT => {
                let fields: Vec<S> = kids[1..]
                    .iter()
                    .map(|&fd| {
                        let ffl = f.flags(fd);
                        let fname = self.sym(fd);
                        if has(ffl, k::F_SHORTHAND) {
                            sx!("field-short", flag(has(ffl, k::F_PAT_REF), "ref"), flag(has(ffl, k::F_PAT_MUT), "mut"), a(fname))
                        } else {
                            sx!("field", a(fname), self.pat(self.non_attrs(fd)[0]))
                        }
                    })
                    .collect();
                sx!(
                    "pat-struct",
                    self.qpath(kids[0], &self.kids(kids[0]), f.flags(kids[0])),
                    l(fields),
                    flag(has(fl, k::F_HAS_REST), ".."),
                )
            }
            k::PAT_TUPLE => node("pat-tuple", list(&kids)),
            k::PAT_PAREN => node("pat-paren", list(&kids)),
            k::PAT_SLICE => node("pat-slice", list(&kids)),
            k::PAT_REF => sx!("pat-ref", flag(has(fl, k::F_PAT_MUT), "mut"), self.pat(kids[0])),
            k::PAT_BOX => node("pat-box", list(&kids)),
            k::PAT_REST => a(".."),
            k::PAT_OR => node("pat-or", list(&kids)),
            k::PAT_MACRO => {
                let (path, n) = self.macro_head(&kids, fl);
                sx!("pat-macro", path, n)
            }
            k::PAT_CONST => a("verbatim"),
            other => a(format!("?pat{}", k::kind_name(other))),
        }
    }

    fn range_op_pos(&self, p: usize, kids: &[usize]) -> u32 {
        // The operator token sits between the bounds; with only a hi bound it is the first token of the node.
        let f = self.f;
        let op_classes = |t: u32| {
            matches!(self.c.text(t as usize), ".." | "..=" | "...")
                || self.c.toks.kind[t as usize] == concorde_lex::TokenKind::Punct as u8
                    && self.c.text(t as usize) == "."
        };
        let mut t = f.lo[p];
        for &c in kids {
            if f.lo[c] == t {
                t = f.hi[c];
            }
        }
        while !op_classes(t) {
            t += 1;
        }
        t
    }

    fn opaque_text(&self, c: usize) -> String {
        (self.f.lo[c]..self.f.hi[c]).map(|t| self.c.text(t as usize)).collect::<Vec<_>>().join("")
    }
}
