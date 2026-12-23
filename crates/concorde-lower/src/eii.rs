//! Externally implementable items (`extern_item_impls`). `#[eii]` or `#[eii(name)]` on a fn or static of the user
//! crate or one of its libraries declares one (its name: the attribute's argument, else the item's own); `#[name]`, or a path to it
//! (`#[a::foo]`), on another fn or static implements it. Every use of the declaration is a use of the implementation:
//! calls and fn pointers (`Cx::func_id`), the static's place (`static_data`: one address for both, as rustc's alias),
//! and the hidden caller location of a `#[track_caller]` declaration, which its implementation takes. A declaration
//! nothing implements is its own default (its body).

use crate::cx::Cx;
use concorde_cpu::FxMap;
use concorde_resolve::consts::dk;

/// Declaration to implementation, and the reverse.
#[derive(Default)]
pub struct Eii {
    pub imp: FxMap<u32, u32>,
    pub decl: FxMap<u32, u32>,
}

impl Cx<'_> {
    /// The implementation of `def` when `def` is an implemented EII declaration.
    #[inline]
    pub fn eii_impl(&mut self, def: u32) -> Option<u32> {
        let imp = &self.eii_table().imp;
        if imp.is_empty() { None } else { imp.get(&def).copied() }
    }

    /// The declaration `def` implements, when it is an EII implementation.
    #[inline]
    pub fn eii_decl(&mut self, def: u32) -> Option<u32> {
        let decl = &self.eii_table().decl;
        if decl.is_empty() { None } else { decl.get(&def).copied() }
    }

    /// The table, made once per build (`shared.rs`).
    fn eii_table(&self) -> &Eii {
        let sh = &self.sh;
        sh.eii.get_or_init(|| self.eii_build())
    }

    fn eii_build(&self) -> Eii {
        let mut t = Eii::default();
        let items: Vec<u32> = (0..self.w.defs.len() as u32)
            .filter(|&d| matches!(self.w.kind(d), dk::FN | dk::STATIC) && self.in_user_crates(d))
            .collect();
        // `(name, module path, decl)`.
        let mut decls: Vec<(String, Vec<String>, u32)> = vec![];
        for &d in &items {
            for words in self.attr_words(d) {
                if words.first().map(String::as_str) != Some("eii") {
                    continue;
                }
                // `eii` alone, or `eii ( name )`.
                let name = match words.get(1).map(String::as_str) {
                    Some("(") => words.get(2).cloned(),
                    _ => Some(self.name_of(d)),
                };
                if let Some(n) = name {
                    decls.push((n, module_of(&self.path(d)), d));
                }
            }
        }
        if decls.is_empty() {
            return t;
        }
        // A declaration's attribute re-exported under another name (`pub use private::eii2 as eii3;`) implements it
        // under that name too.
        let renames = self.use_renames();
        let extra: Vec<(String, Vec<String>, u32)> = renames
            .iter()
            .flat_map(|(alias, path)| {
                decls
                    .iter()
                    .filter(move |(n, _, _)| path.last() == Some(n))
                    .map(move |(_, m, d)| (alias.clone(), m.clone(), *d))
            })
            .collect();
        decls.extend(extra);
        for &i in &items {
            for words in self.attr_words(i) {
                // The attribute's path: words alternating with `::`.
                let mut segs: Vec<&str> = vec![];
                for (k, w) in words.iter().enumerate() {
                    match (k % 2, w.as_str()) {
                        (0, w) if w != "::" && w != "(" && w != "=" => segs.push(w),
                        (1, "::") => {}
                        _ => break,
                    }
                }
                let Some((&last, prefix)) = segs.split_last() else { continue };
                let prefix: Vec<&str> = prefix.iter().copied().filter(|s| !matches!(*s, "crate" | "self")).collect();
                let here = module_of(&self.path(i));
                let cands: Vec<&(String, Vec<String>, u32)> = decls
                    .iter()
                    .filter(|(n, m, d)| {
                        *n == last && *d != i && m.ends_with(&prefix.iter().map(|s| s.to_string()).collect::<Vec<_>>())
                    })
                    .collect();
                let pick = match cands.len() {
                    // A path through an `extern crate` alias (`extern crate other as o; #[o::name]`) names the crate
                    // by the alias, not by the crate name the declaration's def path spells: the one declaration of
                    // that name in another crate.
                    0 if !prefix.is_empty() => {
                        let own = self.f.krate.get(i as usize);
                        let other: Vec<u32> = decls
                            .iter()
                            .filter(|(n, _, d)| *n == last && self.f.krate.get(*d as usize) != own)
                            .map(|c| c.2)
                            .collect();
                        (other.len() == 1).then(|| other[0])
                    }
                    0 => None,
                    1 => Some(cands[0].2),
                    _ => cands.iter().find(|c| prefix.is_empty() && c.1 == here).map(|c| c.2),
                };
                if let Some(d) = pick {
                    t.imp.entry(d).or_insert(i);
                    t.decl.entry(i).or_insert(d);
                }
            }
        }
        t
    }

    /// The words of each outer attribute of the item `def` in the header AST (identifiers, `::` and the other
    /// punctuation as written, without `#[` and `]`).
    fn attr_words(&self, def: u32) -> Vec<Vec<String>> {
        let Some(prov) = self.prov.as_ref() else { return vec![] };
        let ast = &prov.refs.corpus.parsed.ast;
        let node = self.w.defs[def as usize].node as usize;
        let (head, size) = (ast.head.as_slice(), ast.size.as_slice());
        let (tl, th) = (ast.tok_lo.as_slice(), ast.tok_hi.as_slice());
        let ex = prov.ex;
        let mut out = vec![];
        if node >= ast.n_nodes {
            return out;
        }
        let end = node + size[node] as usize;
        let mut c = node + 1;
        while c < end {
            if concorde_syntax::ast::kind_of(head[c]) == concorde_syntax::ast::ATTR {
                let mut words: Vec<String> = vec![];
                for t in tl[c] as usize..th[c] as usize {
                    let (Some(&lo), Some(&hi)) = (ex.toks.lo.get(t), ex.toks.hi.get(t)) else { break };
                    let w = String::from_utf8_lossy(ex.src.text(lo, hi)).into_owned();
                    // `::` is two `:` tokens.
                    if w == ":" && words.last().is_some_and(|l| l == ":") {
                        *words.last_mut().unwrap() = "::".into();
                    } else {
                        words.push(w);
                    }
                }
                // Without `#`, `[` (or `#![`) and the closing `]`.
                let lo = words.iter().position(|w| w == "[").map_or(0, |p| p + 1);
                let hi = if words.last().is_some_and(|w| w == "]") { words.len() - 1 } else { words.len() };
                out.push(words[lo.min(hi)..hi].to_vec());
            }
            c += size[c].max(1) as usize;
        }
        out
    }
}

impl Cx<'_> {
    /// `(alias, path)` of every renaming `use` leaf of the header AST (`use a::b as c;`, in groups too).
    fn use_renames(&self) -> Vec<(String, Vec<String>)> {
        use concorde_syntax::ast as k;
        let Some(prov) = self.prov.as_ref() else { return vec![] };
        let ast = &prov.refs.corpus.parsed.ast;
        let (head, parent, payload) = (ast.head.as_slice(), ast.parent.as_slice(), ast.payload.as_slice());
        let (size, n) = (ast.size.as_slice(), ast.n_nodes.min(head.len()));
        let sym = |s: u32| self.f.syms.get(s as usize).cloned().unwrap_or_default();
        let segs = |t: usize, out: &mut Vec<String>| {
            let mut c = t + 1;
            while c < t + size[t] as usize && c < n {
                if k::kind_of(head[c]) == k::PATH_SEG {
                    out.push(sym(payload[c]));
                }
                c += size[c].max(1) as usize;
            }
        };
        let mut out = vec![];
        for t in 0..n {
            let f = head[t] >> 16;
            if k::kind_of(head[t]) != k::USE_TREE || payload[t] == u32::MAX || f & (k::F_GLOB | k::F_GROUP) != 0 {
                continue;
            }
            let mut trees = vec![t];
            let mut p = parent[t];
            while (p as usize) < n && k::kind_of(head[p as usize]) == k::USE_TREE && trees.len() < 64 {
                trees.push(p as usize);
                p = parent[p as usize];
            }
            let mut path = vec![];
            for &tr in trees.iter().rev() {
                segs(tr, &mut path);
            }
            out.push((sym(payload[t]), path));
        }
        out
    }
}

/// The module part of a def path (`krate::a::foo` -> `[krate, a]`).
fn module_of(path: &str) -> Vec<String> {
    let mut v: Vec<String> = path.split("::").map(str::to_string).collect();
    v.pop();
    v
}
