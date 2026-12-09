//! Canonical s-expression of our AST arena (phase 1 kinds only). See `sx.rs` for the vocabulary.

use super::Corpus;
use super::dump::Flat;
use super::sx::*;
use concorde_lex::TokenKind as K;
use concorde_syntax::ast as k;

pub struct Ours<'a> {
    pub f: &'a Flat,
    pub c: &'a Corpus,
    /// Print bodies, initializers and array lengths in full (they must have been parsed).
    pub full: bool,
}

pub fn has(flags: u32, bit: u32) -> bool {
    flags & bit != 0
}

impl Ours<'_> {
    pub fn sym(&self, i: usize) -> String {
        let p = self.f.pay[i];
        if p == u32::MAX { "?".into() } else { self.c.syms[p as usize].clone() }
    }

    /// Leaf tokens in a token range, as `syn`-side counting does: no delimiters, no doc comments.
    pub fn leaf_tokens(&self, lo: u32, hi: u32) -> usize {
        (lo..hi)
            .map(|t| {
                let kind = self.c.toks.kind[t as usize];
                if kind == K::DocComment as u8 || (K::OpenParen as u8..=K::CloseBrace as u8).contains(&kind) {
                    return 0;
                }
                // `x.0.1` lexes `0.1` as one float token; syn (like rustc's parser) splits it into `0 . 1`.
                let is_dot = |u: usize| self.c.toks.kind[u] == K::Punct as u8 && self.c.text(u) == ".";
                let after_dot = t > 0 && is_dot(t as usize - 1) && !(t > 1 && is_dot(t as usize - 2));
                let txt = self.c.text(t as usize);
                if after_dot
                    && kind == K::LitFloat as u8
                    && txt.bytes().all(|b| b.is_ascii_digit() || b == b'.')
                    && txt.matches('.').count() == 1
                {
                    return 3;
                }
                1
            })
            .sum()
    }

    pub fn opaque(&self, i: usize) -> S {
        node("opaque", vec![a(self.leaf_tokens(self.f.lo[i], self.f.hi[i]).to_string())])
    }

    pub fn kids(&self, i: usize) -> Vec<usize> {
        self.f.children(i)
    }

    pub fn vis(&self, i: usize) -> S {
        let fl = self.f.flags(i);
        let v = match fl & k::VIS_MASK {
            k::VIS_PRIV => "-".to_string(),
            k::VIS_PUB => "pub".into(),
            k::VIS_CRATE => "pub(crate)".into(),
            k::VIS_SELF => "pub(self)".into(),
            k::VIS_SUPER => "pub(super)".into(),
            _ => {
                let p = self.kids(i).into_iter().find(|&c| self.f.kind(c) == k::VIS_PATH).unwrap();
                let segs: Vec<String> = self.kids(p).iter().map(|&c| self.sym(c)).collect();
                format!("pub(in {})", segs.join("::"))
            }
        };
        a(v)
    }

    /// Outer attributes of `i`, then the inner attributes of its item list (syn hoists those into the item).
    pub fn attrs(&self, i: usize) -> S {
        let mut all = self.kids(i);
        if let Some(list) = all.iter().copied().find(|&c| self.f.kind(c) == k::ITEM_LIST) {
            all.extend(self.kids(list));
        }
        let v: Vec<S> = all
            .into_iter()
            .filter(|&c| self.f.kind(c) == k::ATTR)
            .map(|c| node(if has(self.f.flags(c), k::F_INNER) { "attr!" } else { "attr" }, vec![a(self.sym(c))]))
            .collect();
        node("attrs", v)
    }

    pub fn file(&self, i: usize) -> S {
        let mut v = vec![self.attrs(i)];
        v.extend(self.kids(i).into_iter().filter(|&c| self.f.kind(c) != k::ATTR).map(|c| self.item(c)));
        node("file", v)
    }

    pub fn items_in(&self, list: usize) -> Vec<S> {
        self.kids(list).into_iter().filter(|&c| self.f.kind(c) != k::ATTR).map(|c| self.item(c)).collect()
    }

    pub fn quals(&self, i: usize) -> S {
        let fl = self.f.flags(i);
        let mut q = Vec::new();
        for (bit, name) in [
            (k::F_DEFAULT, "default"),
            (k::F_CONST, "const"),
            (k::F_ASYNC, "async"),
            (k::F_UNSAFE, "unsafe"),
            (k::F_SAFE, "safe"),
            (k::F_GEN, "gen"),
        ] {
            if has(fl, bit) {
                q.push(a(name));
            }
        }
        if has(fl, k::F_EXTERN) {
            q.push(self.abi(i));
        }
        node("q", q)
    }

    pub fn abi(&self, i: usize) -> S {
        match self.kids(i).into_iter().find(|&c| self.f.kind(c) == k::ABI) {
            Some(c) if self.f.pay[c] != u32::MAX => {
                node("extern", vec![a(self.c.text(self.f.pay[c] as usize).to_string())])
            }
            _ => node("extern", vec![]),
        }
    }

    pub fn generics_of(&self, i: usize) -> S {
        match self.kids(i).into_iter().find(|&c| self.f.kind(c) == k::GENERICS) {
            Some(g) => self.generics(g),
            None => node("generics", vec![]),
        }
    }

    pub fn generics(&self, g: usize) -> S {
        node("generics", self.kids(g).into_iter().map(|p| self.gparam(p)).collect())
    }

    pub fn gparam(&self, p: usize) -> S {
        let kids: Vec<usize> = self.kids(p).into_iter().filter(|&c| self.f.kind(c) != k::ATTR).collect();
        match self.f.kind(p) {
            k::LIFETIME_PARAM => {
                node("lifetime", vec![a(format!("'{}", self.sym(p))), l(kids.iter().map(|&c| self.lt(c)).collect())])
            }
            k::TYPE_PARAM => {
                let bounds: Vec<S> = kids.iter().filter(|&&c| self.is_bound(c)).map(|&c| self.bound(c)).collect();
                let def = kids.iter().find(|&&c| !self.is_bound(c)).map(|&c| self.ty(c));
                node("type", vec![a(self.sym(p)), l(bounds), def.unwrap_or(a("-"))])
            }
            _ => {
                let ty = self.ty(kids[0]);
                let def = kids.get(1).map(|&c| self.cexpr(c));
                node("const", vec![a(self.sym(p)), ty, def.unwrap_or(a("-"))])
            }
        }
    }

    pub fn lt(&self, c: usize) -> S {
        a(format!("'{}", self.sym(c)))
    }

    pub fn is_bound(&self, c: usize) -> bool {
        matches!(self.f.kind(c), k::TRAIT_BOUND | k::LIFETIME_BOUND | k::USE_BOUND)
    }

    pub fn binder(&self, b: usize) -> S {
        node("for", self.kids(b).into_iter().map(|p| self.gparam(p)).collect())
    }

    pub fn bound(&self, b: usize) -> S {
        match self.f.kind(b) {
            k::LIFETIME_BOUND => node("lifetime-bound", vec![self.lt(b)]),
            k::USE_BOUND => node(
                "use",
                self.kids(b)
                    .into_iter()
                    .map(|c| a(if self.f.kind(c) == k::LIFETIME { format!("'{}", self.sym(c)) } else { self.sym(c) }))
                    .collect(),
            ),
            _ => {
                let fl = self.f.flags(b);
                let mut m = Vec::new();
                for (bit, n) in [
                    (k::F_MAYBE, "?"),
                    (k::F_TILDE_CONST, "~const"),
                    (k::F_BRACKET_CONST, "[const]"),
                    (k::F_BOUND_CONST, "const"),
                    (k::F_BOUND_ASYNC, "async"),
                    (k::F_BOUND_NEG, "!"),
                ] {
                    if has(fl, bit) {
                        m.push(a(n));
                    }
                }
                let kids = self.kids(b);
                let binder = kids.iter().find(|&&c| self.f.kind(c) == k::BINDER).map(|&c| self.binder(c));
                let segs: Vec<usize> = kids.iter().copied().filter(|&c| self.f.kind(c) == k::PATH_SEG).collect();
                node("bound", vec![l(m), binder.unwrap_or(a("-")), self.path(&segs, has(fl, k::F_GLOBAL))])
            }
        }
    }

    pub fn path(&self, segs: &[usize], global: bool) -> S {
        let mut v = vec![a(if global { "::" } else { "-" })];
        v.extend(segs.iter().map(|&s| self.seg(s)));
        node("path", v)
    }

    pub fn seg(&self, s: usize) -> S {
        let name = a(self.sym(s));
        let fl = self.f.flags(s);
        let kids = self.kids(s);
        if has(fl, k::F_PAREN_ARGS) {
            let (inputs, ret) = if has(fl, k::F_HAS_RET) {
                (&kids[..kids.len() - 1], Some(kids[kids.len() - 1]))
            } else {
                (&kids[..], None)
            };
            return node(
                "seg",
                vec![
                    name,
                    node("paren", inputs.iter().map(|&c| self.ty(c)).collect()),
                    ret.map_or(a("-"), |r| self.ty(r)),
                ],
            );
        }
        if has(fl, k::F_ANGLE) {
            return node("seg", vec![name, node("args", kids.iter().map(|&c| self.arg(c)).collect())]);
        }
        node("seg", vec![name])
    }

    pub fn arg(&self, c: usize) -> S {
        match self.f.kind(c) {
            k::LIFETIME => self.lt(c),
            k::CONST_ARG => self.cexpr(c),
            k::ASSOC_BINDING => {
                let fl = self.f.flags(c);
                let kids = self.kids(c);
                let (gat, rest) = if has(fl, k::F_HAS_ARGS) {
                    (node("args", self.kids(kids[0]).into_iter().map(|x| self.arg(x)).collect()), &kids[1..])
                } else {
                    (a("-"), &kids[..])
                };
                if has(fl, k::F_ASSOC_BOUND) {
                    node("constraint", vec![a(self.sym(c)), gat, l(rest.iter().map(|&b| self.bound(b)).collect())])
                } else if self.f.kind(rest[0]) == k::CONST_ARG {
                    node("assoc-const", vec![a(self.sym(c)), gat, self.cexpr(rest[0])])
                } else {
                    node("assoc-type", vec![a(self.sym(c)), gat, self.ty(rest[0])])
                }
            }
            _ => self.ty(c),
        }
    }

    pub fn ty(&self, t: usize) -> S {
        let fl = self.f.flags(t);
        let kids = self.kids(t);
        match self.f.kind(t) {
            k::TY_PATH => {
                if has(fl, k::F_QSELF) {
                    let segs: Vec<usize> = kids[1..].to_vec();
                    node(
                        "qpath",
                        vec![self.ty(kids[0]), a(self.f.pay[t].to_string()), self.path(&segs, has(fl, k::F_GLOBAL))],
                    )
                } else {
                    self.path(&kids, has(fl, k::F_GLOBAL))
                }
            }
            k::TY_REF => {
                let (lt, inner) =
                    if self.f.kind(kids[0]) == k::LIFETIME { (self.lt(kids[0]), kids[1]) } else { (a("-"), kids[0]) };
                node("&", vec![lt, a(if has(fl, k::F_PTR_MUT) { "mut" } else { "-" }), self.ty(inner)])
            }
            k::TY_PTR => node("*", vec![a(if has(fl, k::F_PTR_MUT) { "mut" } else { "const" }), self.ty(kids[0])]),
            k::TY_SLICE => node("[]", vec![self.ty(kids[0])]),
            k::TY_ARRAY => node("[;]", vec![self.ty(kids[0]), self.cexpr(kids[1])]),
            k::TY_TUPLE => node("tuple", kids.iter().map(|&c| self.ty(c)).collect()),
            k::TY_PAREN => node("paren", vec![self.ty(kids[0])]),
            k::TY_FN => {
                let binder = kids.iter().find(|&&c| self.f.kind(c) == k::BINDER).map(|&c| self.binder(c));
                let rest: Vec<usize> =
                    kids.iter().copied().filter(|&c| !matches!(self.f.kind(c), k::BINDER | k::ABI | k::ATTR)).collect();
                let (inputs, ret) = if has(fl, k::F_HAS_RET) {
                    (&rest[..rest.len() - 1], Some(rest[rest.len() - 1]))
                } else {
                    (&rest[..], None)
                };
                let mut q = Vec::new();
                if has(fl, k::F_UNSAFE) {
                    q.push(a("unsafe"));
                }
                if has(fl, k::F_EXTERN) {
                    q.push(self.abi(t));
                }
                node(
                    "fn",
                    vec![
                        binder.unwrap_or(a("-")),
                        l(q),
                        l(inputs.iter().map(|&c| self.ty(c)).collect()),
                        a(if has(fl, k::F_VARIADIC) { "variadic" } else { "-" }),
                        ret.map_or(a("-"), |r| self.ty(r)),
                    ],
                )
            }
            k::TY_DYN => {
                node(if has(fl, k::F_BARE) { "bare-dyn" } else { "dyn" }, kids.iter().map(|&c| self.bound(c)).collect())
            }
            k::TY_IMPL => node("impl", kids.iter().map(|&c| self.bound(c)).collect()),
            k::TY_NEVER => a("!"),
            k::TY_INFER => a("_"),
            k::TY_MACRO => {
                let segs: Vec<usize> = kids.iter().copied().filter(|&c| self.f.kind(c) == k::PATH_SEG).collect();
                node("macro", vec![self.path(&segs, has(fl, k::F_GLOBAL)), self.delim_count(*kids.last().unwrap())])
            }
            k::TY_TYPEOF => a("verbatim"),
            other => a(format!("?ty{}", k::kind_name(other))),
        }
    }

    pub fn delim_count(&self, d: usize) -> S {
        a(self.leaf_tokens(self.f.lo[d], self.f.hi[d]).to_string())
    }
}
