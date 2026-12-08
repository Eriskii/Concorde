//! Items, fields, parameters and patterns of `Ours`.

use super::ours::Ours;
use super::sx::*;
use eris_syntax::ast as k;

fn has(flags: u32, bit: u32) -> bool {
    flags & bit != 0
}

impl Ours<'_> {
    pub fn find(&self, i: usize, kind: u16) -> Option<usize> {
        self.f.children(i).into_iter().find(|&c| self.f.kind(c) == kind)
    }

    fn where_of(&self, i: usize) -> S {
        match self.find(i, k::WHERE) {
            Some(w) => node("where", self.f.children(w).into_iter().map(|p| self.pred(p)).collect()),
            None => node("where", vec![]),
        }
    }

    fn pred(&self, p: usize) -> S {
        let kids = self.f.children(p);
        if self.f.kind(p) == k::WHERE_LIFETIME {
            return node("wl", vec![self.lt_sym(p), l(kids.iter().map(|&c| self.lt_sym(c)).collect())]);
        }
        let binder = kids.iter().find(|&&c| self.f.kind(c) == k::BINDER).map(|&c| self.binder(c));
        let rest: Vec<usize> = kids.iter().copied().filter(|&c| self.f.kind(c) != k::BINDER).collect();
        node(
            "wt",
            vec![binder.unwrap_or(a("-")), self.ty(rest[0]), l(rest[1..].iter().map(|&b| self.bound(b)).collect())],
        )
    }

    pub fn lt_sym(&self, c: usize) -> S {
        a(format!("'{}", self.c.syms[self.f.pay[c] as usize]))
    }

    fn fields(&self, i: usize) -> S {
        match self.find(i, k::FIELDS) {
            None => a("unit"),
            Some(fs) => {
                let named = has(self.f.flags(fs), k::F_NAMED);
                let items = self.f.children(fs).into_iter().map(|fd| {
                    let kids = self.f.children(fd);
                    let ty = kids.iter().rev().find(|&&c| self.is_ty(c)).copied().unwrap();
                    let name = if self.f.pay[fd] == u32::MAX {
                        "-".to_string()
                    } else {
                        self.c.syms[self.f.pay[fd] as usize].clone()
                    };
                    node("field", vec![a(name), self.vis(fd), self.attrs(fd), self.ty(ty)])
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
        let kids: Vec<usize> = self.f.children(p).into_iter().filter(|&c| self.f.kind(c) != k::ATTR).collect();
        if self.f.kind(p) == k::SELF_PARAM {
            let (lt, rest) = if !kids.is_empty() && self.f.kind(kids[0]) == k::LIFETIME {
                (self.lt_sym(kids[0]), &kids[1..])
            } else {
                (a("-"), &kids[..])
            };
            return node(
                "self",
                vec![
                    a(if has(fl, k::F_REF) { "&" } else { "-" }),
                    lt,
                    a(if has(fl, k::F_SELF_MUT) { "mut" } else { "-" }),
                    rest.first().map_or(a("-"), |&t| self.ty(t)),
                ],
            );
        }
        if has(fl, k::F_VARIADIC) {
            return node("variadic", vec![]);
        }
        node("param", vec![self.pat(kids[0]), self.ty(kids[1])])
    }

    fn item_ctx(&self, i: usize) -> (S, S) {
        (self.vis(i), self.attrs(i))
    }

    pub fn item(&self, i: usize) -> S {
        let f = self.f;
        let fl = f.flags(i);
        let kids = f.children(i);
        let name = if f.pay[i] == u32::MAX { "?".to_string() } else { self.c.syms[f.pay[i] as usize].clone() };
        let (vis, attrs) = self.item_ctx(i);
        match f.kind(i) {
            k::FN => {
                let params = self.find(i, k::PARAMS).unwrap();
                let ps: Vec<S> = f.children(params).into_iter().map(|p| self.param(p)).collect();
                let after_params = kids.iter().position(|&c| c == params).unwrap() + 1;
                let ret = if has(fl, k::F_HAS_RET) { self.ty(kids[after_params]) } else { a("-") };
                let body = self.find(i, k::FN_BODY).map_or(a("nobody"), |b| self.opaque(b));
                node(
                    "fn",
                    vec![
                        a(name),
                        vis,
                        self.quals(i),
                        attrs,
                        self.generics_of(i),
                        node("params", ps),
                        ret,
                        self.where_of(i),
                        body,
                    ],
                )
            }
            k::STRUCT => {
                node("struct", vec![a(name), vis, attrs, self.generics_of(i), self.where_of(i), self.fields(i)])
            }
            k::UNION => node("union", vec![a(name), vis, attrs, self.generics_of(i), self.where_of(i), self.fields(i)]),
            k::ENUM => {
                let vs: Vec<S> = kids
                    .iter()
                    .copied()
                    .filter(|&c| f.kind(c) == k::VARIANT)
                    .map(|v| {
                        let d = self.find(v, k::DISCR).map_or(a("-"), |d| self.opaque(d));
                        node(
                            "variant",
                            vec![a(self.c.syms[f.pay[v] as usize].clone()), self.attrs(v), self.fields(v), d],
                        )
                    })
                    .collect();
                node("enum", vec![a(name), vis, attrs, self.generics_of(i), self.where_of(i), l(vs)])
            }
            k::TRAIT => {
                let supers: Vec<S> = kids
                    .iter()
                    .copied()
                    .filter(|&c| matches!(f.kind(c), k::TRAIT_BOUND | k::LIFETIME_BOUND | k::USE_BOUND))
                    .map(|b| self.bound(b))
                    .collect();
                if has(fl, k::F_ALIAS) {
                    return node(
                        "trait-alias",
                        vec![a(name), vis, attrs, self.generics_of(i), l(supers), self.where_of(i)],
                    );
                }
                let mut q = Vec::new();
                for (bit, n) in [(k::F_UNSAFE, "unsafe"), (k::F_AUTO, "auto"), (k::F_CONST, "const")] {
                    if has(fl, bit) {
                        q.push(a(n));
                    }
                }
                let items = self.find(i, k::ITEM_LIST).map_or(vec![], |l| self.items_in(l));
                node(
                    "trait",
                    vec![a(name), vis, l(q), attrs, self.generics_of(i), l(supers), self.where_of(i), l(items)],
                )
            }
            k::IMPL => {
                let tys: Vec<usize> = kids.iter().copied().filter(|&c| self.is_ty(c)).collect();
                let (tr, self_ty) = if has(fl, k::F_TRAIT) {
                    (node("trait", vec![a(if has(fl, k::F_NEG) { "!" } else { "-" }), self.ty(tys[0])]), tys[1])
                } else {
                    (a("-"), tys[0])
                };
                let mut q = Vec::new();
                for (bit, n) in [(k::F_DEFAULT, "default"), (k::F_UNSAFE, "unsafe"), (k::F_CONST, "const")] {
                    if has(fl, bit) {
                        q.push(a(n));
                    }
                }
                let items = self.find(i, k::ITEM_LIST).map_or(vec![], |l| self.items_in(l));
                node("impl", vec![l(q), attrs, self.generics_of(i), tr, self.ty(self_ty), self.where_of(i), l(items)])
            }
            k::TYPE_ALIAS => {
                let bounds: Vec<S> = kids
                    .iter()
                    .copied()
                    .filter(|&c| matches!(f.kind(c), k::TRAIT_BOUND | k::LIFETIME_BOUND | k::USE_BOUND))
                    .map(|b| self.bound(b))
                    .collect();
                let ty = kids
                    .iter()
                    .rev()
                    .find(|&&c| self.is_ty(c))
                    .filter(|_| has(fl, k::F_HAS_TYPE))
                    .map_or(a("-"), |&t| self.ty(t));
                node(
                    "type",
                    vec![a(name), vis, self.quals(i), attrs, self.generics_of(i), l(bounds), self.where_of(i), ty],
                )
            }
            k::CONST | k::STATIC => {
                let ty = kids.iter().find(|&&c| self.is_ty(c)).map(|&t| self.ty(t)).unwrap();
                let init = self.find(i, k::CONST_INIT).map_or(a("-"), |c| self.opaque(c));
                if f.kind(i) == k::CONST {
                    node("const", vec![a(name), vis, self.quals(i), attrs, self.generics_of(i), ty, init])
                } else {
                    node(
                        "static",
                        vec![
                            a(name),
                            vis,
                            a(if has(fl, k::F_MUT) { "mut" } else { "-" }),
                            self.quals(i),
                            attrs,
                            ty,
                            init,
                        ],
                    )
                }
            }
            k::MOD => {
                let items = self.find(i, k::ITEM_LIST).map(|l| self.items_in(l));
                node("mod", vec![a(name), vis, attrs, items.map_or(a(";"), l)])
            }
            k::USE => {
                let mut leaves = Vec::new();
                for t in kids.iter().copied().filter(|&c| f.kind(c) == k::USE_TREE) {
                    self.use_leaves(t, vec![], &mut leaves);
                }
                node("use", vec![vis, attrs, l(leaves)])
            }
            k::EXTERN_CRATE => {
                let alias = self.find(i, k::NAME).map_or("-".to_string(), |n| self.c.syms[f.pay[n] as usize].clone());
                node("extern-crate", vec![a(name), a(alias), vis, attrs])
            }
            k::EXTERN_BLOCK => {
                let items = self.find(i, k::ITEM_LIST).map_or(vec![], |l| self.items_in(l));
                node("extern-block", vec![self.quals(i), attrs, l(items)])
            }
            k::MACRO_CALL => {
                let segs: Vec<usize> = kids.iter().copied().filter(|&c| f.kind(c) == k::PATH_SEG).collect();
                let d = *kids.last().unwrap();
                node("macro", vec![self.path(&segs, has(fl, k::F_GLOBAL)), self.delim_count(d), attrs])
            }
            k::MACRO_RULES => node("macro-rules", vec![a(name), attrs]),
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
        let kids = f.children(t);
        for &c in kids.iter().filter(|&&c| f.kind(c) == k::PATH_SEG) {
            prefix.push(self.c.syms[f.pay[c] as usize].clone());
        }
        if has(fl, k::F_GROUP) {
            for &c in kids.iter().filter(|&&c| f.kind(c) == k::USE_TREE) {
                self.use_leaves(c, prefix.clone(), out);
            }
            return;
        }
        let path = prefix.join("::");
        if has(fl, k::F_GLOB) {
            out.push(node("import", vec![a(format!("{path}::*"))]));
        } else if f.pay[t] != u32::MAX {
            out.push(node("import", vec![a(path), a("as"), a(self.c.syms[f.pay[t] as usize].clone())]));
        } else {
            out.push(node("import", vec![a(path)]));
        }
    }

    pub fn pat(&self, p: usize) -> S {
        let f = self.f;
        let fl = f.flags(p);
        let kids: Vec<usize> = f.children(p).into_iter().filter(|&c| f.kind(c) != k::ATTR).collect();
        let name = || self.c.syms[f.pay[p] as usize].clone();
        let list = |ks: &[usize]| ks.iter().map(|&c| self.pat(c)).collect::<Vec<_>>();
        match f.kind(p) {
            k::PAT_WILD => a("_"),
            k::PAT_IDENT => node(
                "pat-ident",
                vec![
                    a(if has(fl, k::F_PAT_REF) { "ref" } else { "-" }),
                    a(if has(fl, k::F_PAT_MUT) { "mut" } else { "-" }),
                    a(name()),
                    kids.first().map_or(a("-"), |&s| self.pat(s)),
                ],
            ),
            k::PAT_LIT => node("pat-lit", vec![a(self.opaque_text(p))]),
            k::PAT_RANGE => {
                let incl = has(fl, k::F_RANGE_INCL);
                // bounds: PAT_LIT or PAT_PATH children; which side is missing follows from token positions.
                let range_op_tok = self.range_op_pos(p, &kids);
                let (mut lo, mut hi) = (a("-"), a("-"));
                for &c in &kids {
                    if f.lo[c] < range_op_tok { lo = self.pat_bound(c) } else { hi = self.pat_bound(c) }
                }
                node("pat-range", vec![lo, a(if incl { "..=" } else { ".." }), hi])
            }
            k::PAT_PATH => self.pat_path(p, &kids),
            k::PAT_TUPLE_STRUCT => {
                node("pat-ts", vec![self.pat_path(kids[0], &f.children(kids[0])), l(list(&kids[1..]))])
            }
            k::PAT_STRUCT => {
                let fields: Vec<S> = kids[1..]
                    .iter()
                    .map(|&fd| {
                        let ffl = f.flags(fd);
                        let fkids: Vec<usize> = f.children(fd).into_iter().filter(|&c| f.kind(c) != k::ATTR).collect();
                        let fname = self.c.syms[f.pay[fd] as usize].clone();
                        if has(ffl, k::F_SHORTHAND) {
                            node(
                                "field-short",
                                vec![
                                    a(if has(ffl, k::F_PAT_REF) { "ref" } else { "-" }),
                                    a(if has(ffl, k::F_PAT_MUT) { "mut" } else { "-" }),
                                    a(fname),
                                ],
                            )
                        } else {
                            node("field", vec![a(fname), self.pat(fkids[0])])
                        }
                    })
                    .collect();
                node(
                    "pat-struct",
                    vec![
                        self.pat_path(kids[0], &f.children(kids[0])),
                        l(fields),
                        a(if has(fl, k::F_HAS_REST) { ".." } else { "-" }),
                    ],
                )
            }
            k::PAT_TUPLE => node("pat-tuple", list(&kids)),
            k::PAT_PAREN => node("pat-paren", list(&kids)),
            k::PAT_SLICE => node("pat-slice", list(&kids)),
            k::PAT_REF => node("pat-ref", vec![a(if has(fl, k::F_PAT_MUT) { "mut" } else { "-" }), self.pat(kids[0])]),
            k::PAT_BOX => node("pat-box", list(&kids)),
            k::PAT_REST => a(".."),
            k::PAT_OR => node("pat-or", list(&kids)),
            k::PAT_MACRO => {
                let segs: Vec<usize> = kids.iter().copied().filter(|&c| f.kind(c) == k::PATH_SEG).collect();
                node("pat-macro", vec![self.path(&segs, has(fl, k::F_GLOBAL)), self.delim_count(*kids.last().unwrap())])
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
                || self.c.toks.kind[t as usize] == eris_lex::TokenKind::Punct as u8 && self.c.text(t as usize) == "."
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

    fn pat_bound(&self, c: usize) -> S {
        a(self.opaque_text(c))
    }

    fn opaque_text(&self, c: usize) -> String {
        (self.f.lo[c]..self.f.hi[c]).map(|t| self.c.text(t as usize)).collect::<Vec<_>>().join("")
    }

    fn pat_path(&self, p: usize, kids: &[usize]) -> S {
        let fl = self.f.flags(p);
        if has(fl, k::F_QSELF) {
            let segs: Vec<usize> = kids[1..].to_vec();
            return node(
                "qpath",
                vec![self.ty(kids[0]), a(self.f.pay[p].to_string()), self.path(&segs, has(fl, k::F_GLOBAL))],
            );
        }
        self.path(kids, has(fl, k::F_GLOBAL))
    }
}
