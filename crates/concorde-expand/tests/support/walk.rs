//! Canonical item lists, for comparing our expansion with rustc's: one line per item (and per impl, trait, extern
//! block member), made of the module path, the kind and the normalized header tokens. Attributes, doc comments,
//! cfg-dead nodes, bodies and initializers are left out; macro calls are replaced by what they expanded to.
#![allow(dead_code)]

use concorde_expand::arena::{Arena, NONE, k};
use concorde_expand::print::normalized;
use concorde_expand::tok::*;
use std::collections::HashMap;

pub struct View<'a> {
    pub arena: &'a Arena,
    pub toks: &'a Toks,
    pub src: &'a Source,
    pub syms: &'a Symbols,
    pub dead: &'a [u8],
    /// `mod x;` declaration node -> root of its file.
    pub link_of: HashMap<u32, u32>,
    /// Expanded node -> root of its expansion.
    pub exp_root: HashMap<u32, u32>,
    /// Leave out items carrying `#[automatically_derived]` (while derives are not compared).
    pub skip_derived: bool,
}

impl View<'_> {
    fn dead(&self, n: usize) -> bool {
        self.dead.get(n).is_some_and(|&d| d != 0)
    }

    fn sym(&self, n: usize) -> String {
        String::from_utf8_lossy(self.syms.text(self.src, self.arena.payload[n])).to_string()
    }

    /// Header tokens of `n` in `lo..hi` with attributes, dead nodes, docs and bodies left out.
    fn header(&self, n: usize, hi: usize) -> String {
        let a = self.arena;
        let mut skip: Vec<(usize, usize, bool)> = vec![];
        let mut i = n + 1;
        while i < a.end(n).min(a.len()) {
            let kd = a.kind(i);
            if self.dead(i) || kd == k::ATTR {
                skip.push((a.tok_lo[i] as usize, a.tok_hi[i] as usize, false));
                i += a.size[i] as usize;
            } else if matches!(kd, k::FN_BODY | 91 | 92 | 93 | 94) {
                skip.push((a.tok_lo[i] as usize, a.tok_hi[i] as usize, true));
                i += a.size[i] as usize;
            } else {
                i += 1;
            }
        }
        let mut s = String::new();
        let mut t = a.tok_lo[n] as usize;
        let mut si = 0;
        while t < hi {
            while si < skip.len() && skip[si].1 <= t {
                si += 1;
            }
            if si < skip.len() && skip[si].0 <= t {
                if skip[si].2 && !s.ends_with("<body>") {
                    s.push_str(" <body>");
                }
                t = skip[si].1;
                continue;
            }
            if self.toks.kind[t] != kind::DOC {
                let one = normalized(self.toks, self.src, self.syms, t, t + 1);
                if !one.is_empty() {
                    if !s.is_empty() {
                        s.push(' ');
                    }
                    s.push_str(&one);
                }
            }
            t += 1;
        }
        canon(&s)
    }

    pub fn lines(&self, root: usize) -> Vec<String> {
        let mut out = vec![];
        self.container(root, "", &mut out);
        out
    }

    fn container(&self, c: usize, path: &str, out: &mut Vec<String>) {
        for ch in self.arena.children(c).collect::<Vec<_>>() {
            self.item(ch, path, out);
        }
    }

    fn item(&self, n: usize, path: &str, out: &mut Vec<String>) {
        let a = self.arena;
        if self.dead(n) {
            return;
        }
        let kd = a.kind(n);
        if self.skip_derived && a.children(n).any(|c| a.kind(c) == k::ATTR && self.sym(c) == "automatically_derived") {
            return;
        }
        match kd {
            k::ATTR | k::VIS_PATH => {}
            k::MACRO_CALL => {
                if let Some(&r) = self.exp_root.get(&(n as u32)) {
                    self.container(r as usize, path, out);
                } else {
                    out.push(format!("{path} UNEXPANDED {}", self.header(n, a.tok_hi[n] as usize)));
                }
            }
            k::MOD => {
                let name = self.sym(n);
                out.push(format!("{path} mod {name}"));
                let sub = format!("{path}::{name}");
                if let Some(il) = a.children(n).find(|&c| a.kind(c) == k::ITEM_LIST) {
                    self.container(il, &sub, out);
                } else if let Some(&r) = self.link_of.get(&(n as u32)) {
                    self.container(r as usize, &sub, out);
                }
            }
            k::IMPL | k::TRAIT | k::EXTERN_BLOCK => {
                let il = a.children(n).find(|&c| a.kind(c) == k::ITEM_LIST);
                let hi = il.map_or(a.tok_hi[n] as usize, |i| a.tok_lo[i] as usize);
                let h = self.header(n, hi);
                out.push(format!("{path} {h}"));
                if let Some(il) = il {
                    self.container(il, &format!("{path}{{{h}}}"), out);
                }
                self.derived(n, path, out);
            }
            k::MACRO_RULES => out.push(format!("{path} macro_rules {}", self.sym(n))),
            k::MACRO2 => out.push(format!("{path} macro {}", self.sym(n))),
            k::FILE | k::ITEM_LIST => self.container(n, path, out),
            _ => {
                let h = self.header(n, a.tok_hi[n] as usize);
                out.push(format!("{path} {h}"));
                self.derived(n, path, out);
            }
        }
    }

    fn derived(&self, n: usize, path: &str, out: &mut Vec<String>) {
        if let Some(&r) = self.exp_root.get(&(n as u32)) {
            self.container(r as usize, path, out);
        }
    }
}

/// Link and expansion maps of an expanded corpus, from its arena.
pub fn maps(a: &Arena) -> (HashMap<u32, u32>, HashMap<u32, u32>) {
    let (mut link, mut exp) = (HashMap::new(), HashMap::new());
    for i in 0..a.len() {
        if a.kind(i) == k::FILE && a.parent[i] != NONE {
            let p = a.parent[i] as usize;
            if a.kind(p) == k::MOD {
                link.insert(p as u32, i as u32);
            } else {
                exp.insert(p as u32, i as u32);
            }
        }
    }
    (link, exp)
}

/// Removes what only differs in the pretty-printer's habits: trailing commas.
pub fn canon(line: &str) -> String {
    let mut s = line.to_string();
    for (from, to) in [(" , )", " )"), (" , }", " }"), (" , ]", " ]"), (" , >", " >")] {
        s = s.replace(from, to);
    }
    while s.ends_with(" ,") {
        s.truncate(s.len() - 2);
    }
    s = s.replace(" , {", " {");
    s = s.replace(" , <body>", " <body>");
    s = s.replace(": :", "::");
    s = s.replace("- >", "->");
    s
}
