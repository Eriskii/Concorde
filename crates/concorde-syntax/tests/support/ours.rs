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

    pub fn find(&self, i: usize, kind: u16) -> Option<usize> {
        self.f.children(i).into_iter().find(|&c| self.f.kind(c) == kind)
    }

    pub fn non_attrs(&self, i: usize) -> Vec<usize> {
        self.kids(i).into_iter().filter(|&c| self.f.kind(c) != k::ATTR).collect()
    }

    pub fn macro_head(&self, kids: &[usize], fl: u32) -> (S, S) {
        let segs: Vec<usize> = kids.iter().copied().filter(|&c| self.f.kind(c) == k::PATH_SEG).collect();
        (self.path(&segs, has(fl, k::F_GLOBAL)), self.delim_count(*kids.last().unwrap()))
    }

    pub fn qpath(&self, n: usize, kids: &[usize], fl: u32) -> S {
        if has(fl, k::F_QSELF) {
            sx!("qpath", self.ty(kids[0]), a(self.f.pay[n].to_string()), self.path(&kids[1..], has(fl, k::F_GLOBAL)))
        } else {
            self.path(kids, has(fl, k::F_GLOBAL))
        }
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
        sx!("opaque", a(self.leaf_tokens(self.f.lo[i], self.f.hi[i]).to_string()))
    }

    pub fn kids(&self, i: usize) -> Vec<usize> {
        self.f.children(i)
    }

    pub fn vis(&self, i: usize) -> S {
        a(match self.f.flags(i) & k::VIS_MASK {
            k::VIS_PRIV => "-".to_string(),
            k::VIS_PUB => "pub".into(),
            k::VIS_CRATE => "pub(crate)".into(),
            k::VIS_SELF => "pub(self)".into(),
            k::VIS_SUPER => "pub(super)".into(),
            _ => {
                let p = self.find(i, k::VIS_PATH).unwrap();
                let segs: Vec<String> = self.kids(p).iter().map(|&c| self.sym(c)).collect();
                format!("pub(in {})", segs.join("::"))
            }
        })
    }

    pub fn attr_leaf(&self, c: usize) -> S {
        sx!(if has(self.f.flags(c), k::F_INNER) { "attr!" } else { "attr" }, a(self.sym(c)))
    }

    /// Outer attributes of `i`, then the inner attributes of its item list (syn hoists those into the item).
    pub fn attrs(&self, i: usize) -> S {
        let mut all = self.kids(i);
        if let Some(list) = all.iter().copied().find(|&c| self.f.kind(c) == k::ITEM_LIST) {
            all.extend(self.kids(list));
        }
        node("attrs", all.into_iter().filter(|&c| self.f.kind(c) == k::ATTR).map(|c| self.attr_leaf(c)).collect())
    }

    pub fn file(&self, i: usize) -> S {
        let mut v = vec![self.attrs(i)];
        v.extend(self.non_attrs(i).into_iter().map(|c| self.item(c)));
        node("file", v)
    }

    pub fn items_in(&self, list: usize) -> Vec<S> {
        self.non_attrs(list).into_iter().map(|c| self.item(c)).collect()
    }

    pub fn quals(&self, i: usize) -> S {
        let fl = self.f.flags(i);
        let mut q = flags_of(fl, &[
            (k::F_DEFAULT, "default"), (k::F_CONST, "const"), (k::F_ASYNC, "async"),
            (k::F_UNSAFE, "unsafe"), (k::F_SAFE, "safe"), (k::F_GEN, "gen"),
        ]);
        if has(fl, k::F_EXTERN) {
            q.push(self.abi(i));
        }
        node("q", q)
    }

    pub fn abi(&self, i: usize) -> S {
        match self.find(i, k::ABI) {
            Some(c) if self.f.pay[c] != u32::MAX => sx!("extern", a(self.c.text(self.f.pay[c] as usize).to_string())),
            _ => sx!("extern"),
        }
    }

    pub fn generics_of(&self, i: usize) -> S {
        self.find(i, k::GENERICS).map_or_else(|| sx!("generics"), |g| self.generics(g))
    }

    pub fn generics(&self, g: usize) -> S {
        node("generics", self.kids(g).into_iter().map(|p| self.gparam(p)).collect())
    }

    pub fn gparam(&self, p: usize) -> S {
        let kids = self.non_attrs(p);
        match self.f.kind(p) {
            k::LIFETIME_PARAM => sx!("lifetime", self.lt(p), l(kids.iter().map(|&c| self.lt(c)).collect())),
            k::TYPE_PARAM => {
                let bounds: Vec<S> = kids.iter().filter(|&&c| self.is_bound(c)).map(|&c| self.bound(c)).collect();
                let def = kids.iter().find(|&&c| !self.is_bound(c)).map(|&c| self.ty(c));
                sx!("type", a(self.sym(p)), l(bounds), def.unwrap_or_else(d))
            }
            _ => sx!("const", a(self.sym(p)), self.ty(kids[0]), kids.get(1).map_or_else(d, |&c| self.cexpr(c))),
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
            k::LIFETIME_BOUND => sx!("lifetime-bound", self.lt(b)),
            k::USE_BOUND => node(
                "use",
                self.kids(b)
                    .into_iter()
                    .map(|c| if self.f.kind(c) == k::LIFETIME { self.lt(c) } else { a(self.sym(c)) })
                    .collect(),
            ),
            _ => {
                let fl = self.f.flags(b);
                let m = flags_of(fl, &[
                    (k::F_MAYBE, "?"), (k::F_TILDE_CONST, "~const"), (k::F_BRACKET_CONST, "[const]"),
                    (k::F_BOUND_CONST, "const"), (k::F_BOUND_ASYNC, "async"), (k::F_BOUND_NEG, "!"),
                ]);
                let kids = self.kids(b);
                let binder = kids.iter().find(|&&c| self.f.kind(c) == k::BINDER).map(|&c| self.binder(c));
                let segs: Vec<usize> = kids.iter().copied().filter(|&c| self.f.kind(c) == k::PATH_SEG).collect();
                sx!("bound", l(m), binder.unwrap_or_else(d), self.path(&segs, has(fl, k::F_GLOBAL)))
            }
        }
    }

    pub fn path(&self, segs: &[usize], global: bool) -> S {
        let mut v = vec![flag(global, "::")];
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
            return sx!(
                "seg",
                name,
                node("paren", inputs.iter().map(|&c| self.ty(c)).collect()),
                ret.map_or_else(d, |r| self.ty(r)),
            );
        }
        if has(fl, k::F_ANGLE) {
            return sx!("seg", name, node("args", kids.iter().map(|&c| self.arg(c)).collect()));
        }
        sx!("seg", name)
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
                    (d(), &kids[..])
                };
                if has(fl, k::F_ASSOC_BOUND) {
                    sx!("constraint", a(self.sym(c)), gat, l(rest.iter().map(|&b| self.bound(b)).collect()))
                } else if self.f.kind(rest[0]) == k::CONST_ARG {
                    sx!("assoc-const", a(self.sym(c)), gat, self.cexpr(rest[0]))
                } else {
                    sx!("assoc-type", a(self.sym(c)), gat, self.ty(rest[0]))
                }
            }
            _ => self.ty(c),
        }
    }

    pub fn ty(&self, t: usize) -> S {
        let fl = self.f.flags(t);
        let kids = self.kids(t);
        match self.f.kind(t) {
            k::TY_PATH => self.qpath(t, &kids, fl),
            k::TY_REF => {
                let (lt, inner) =
                    if self.f.kind(kids[0]) == k::LIFETIME { (self.lt(kids[0]), kids[1]) } else { (d(), kids[0]) };
                sx!("&", lt, flag(has(fl, k::F_PTR_MUT), "mut"), self.ty(inner))
            }
            k::TY_PTR => sx!("*", a(if has(fl, k::F_PTR_MUT) { "mut" } else { "const" }), self.ty(kids[0])),
            k::TY_SLICE => sx!("[]", self.ty(kids[0])),
            k::TY_ARRAY => sx!("[;]", self.ty(kids[0]), self.cexpr(kids[1])),
            k::TY_TUPLE => node("tuple", kids.iter().map(|&c| self.ty(c)).collect()),
            k::TY_PAREN => sx!("paren", self.ty(kids[0])),
            k::TY_FN => {
                let binder = kids.iter().find(|&&c| self.f.kind(c) == k::BINDER).map(|&c| self.binder(c));
                let rest: Vec<usize> =
                    kids.iter().copied().filter(|&c| !matches!(self.f.kind(c), k::BINDER | k::ABI | k::ATTR)).collect();
                let (inputs, ret) = if has(fl, k::F_HAS_RET) {
                    (&rest[..rest.len() - 1], Some(rest[rest.len() - 1]))
                } else {
                    (&rest[..], None)
                };
                let mut q = flags_of(fl, &[(k::F_UNSAFE, "unsafe")]);
                if has(fl, k::F_EXTERN) {
                    q.push(self.abi(t));
                }
                sx!(
                    "fn",
                    binder.unwrap_or_else(d),
                    l(q),
                    l(inputs.iter().map(|&c| self.ty(c)).collect()),
                    flag(has(fl, k::F_VARIADIC), "variadic"),
                    ret.map_or_else(d, |r| self.ty(r)),
                )
            }
            k::TY_DYN => {
                node(if has(fl, k::F_BARE) { "bare-dyn" } else { "dyn" }, kids.iter().map(|&c| self.bound(c)).collect())
            }
            k::TY_IMPL => node("impl", kids.iter().map(|&c| self.bound(c)).collect()),
            k::TY_NEVER => a("!"),
            k::TY_INFER => a("_"),
            k::TY_MACRO => {
                let (path, n) = self.macro_head(&kids, fl);
                sx!("macro", path, n)
            }
            k::TY_TYPEOF => a("verbatim"),
            other => a(format!("?ty{}", k::kind_name(other))),
        }
    }

    pub fn delim_count(&self, d: usize) -> S {
        a(self.leaf_tokens(self.f.lo[d], self.f.hi[d]).to_string())
    }
}
