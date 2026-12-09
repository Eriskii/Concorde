//! Compact AST dump for debugging and unit tests: `(kind flags name [tokens] children..)`.

use super::Corpus;
use concorde_syntax::ast;
use concorde_syntax::parse::Ast;

pub struct Flat {
    pub head: Vec<u32>,
    pub parent: Vec<u32>,
    pub size: Vec<u32>,
    pub lo: Vec<u32>,
    pub hi: Vec<u32>,
    pub pay: Vec<u32>,
}

impl Flat {
    pub fn new(a: &Ast) -> Flat {
        let n = a.n_nodes;
        Flat {
            head: a.head.as_slice()[..n].to_vec(),
            parent: a.parent.as_slice()[..n].to_vec(),
            size: a.size.as_slice()[..n].to_vec(),
            lo: a.tok_lo.as_slice()[..n].to_vec(),
            hi: a.tok_hi.as_slice()[..n].to_vec(),
            pay: a.payload.as_slice()[..n].to_vec(),
        }
    }

    pub fn kind(&self, i: usize) -> u16 {
        ast::kind_of(self.head[i])
    }

    pub fn flags(&self, i: usize) -> u32 {
        ast::flags_of(self.head[i])
    }

    pub fn children(&self, i: usize) -> Vec<usize> {
        let mut v = Vec::new();
        let mut c = i + 1;
        while c < (i + self.size[i] as usize).min(self.head.len()) {
            v.push(c);
            c += (self.size[c] as usize).max(1);
        }
        v
    }

    /// Structural invariants of the arena; panics with a message on violation.
    pub fn check(&self) {
        let n = self.head.len();
        let mut i = 0;
        while i < n {
            // Roots: parent NONE, siblings tile the arena.
            assert_eq!(self.parent[i], u32::MAX, "root {i} has parent");
            assert!(self.size[i] >= 1, "node {i} has size 0");
            i += self.size[i] as usize;
        }
        assert_eq!(i, n, "roots do not tile the arena");
        for i in 0..n {
            let end = i + self.size[i] as usize;
            assert!(end <= n && self.size[i] >= 1, "node {i} size out of range");
            assert!(self.lo[i] < self.hi[i], "node {i} covers no token");
            let mut c = i + 1;
            while c < end {
                assert!(self.size[c] >= 1, "node {c} has size 0");
                assert_eq!(self.parent[c] as usize, i, "node {c} parent");
                assert!(self.lo[c] >= self.lo[i] && self.hi[c] <= self.hi[i], "node {c} outside parent {i} tokens");
                c += self.size[c] as usize;
            }
            assert_eq!(c, end, "children of {i} do not tile its subtree");
        }
    }
}

pub fn dump(f: &Flat, corpus: &Corpus, i: usize, depth: usize, out: &mut String) {
    let kind = f.kind(i);
    let name = ast::kind_name(kind);
    out.push_str(&"  ".repeat(depth));
    out.push_str(&format!("{name} f={:#x}", f.flags(i)));
    let pay = f.pay[i];
    if pay != u32::MAX {
        if (pay as usize) < corpus.syms.len() && !matches!(kind, ast::ABI | ast::VIS_PATH) {
            out.push_str(&format!(" sym={}", corpus.syms[pay as usize]));
        } else {
            out.push_str(&format!(" pay={pay}"));
        }
    }
    out.push_str(&format!(" [{}..{}]", f.lo[i], f.hi[i]));
    if f.size[i] == 1 && f.hi[i] - f.lo[i] <= 4 {
        let t: Vec<&str> = (f.lo[i]..f.hi[i]).map(|t| corpus.text(t as usize)).collect();
        out.push_str(&format!(" `{}`", t.join(" ")));
    }
    out.push('\n');
    for c in f.children(i) {
        dump(f, corpus, c, depth + 1, out);
    }
}

pub fn dump_all(f: &Flat, corpus: &Corpus) -> String {
    let mut s = String::new();
    let mut i = 0;
    while i < f.head.len() {
        dump(f, corpus, i, 0, &mut s);
        i += (f.size[i] as usize).max(1);
    }
    s
}
