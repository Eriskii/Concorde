//! Shared helpers of the integration tests: build a corpus, resolve it, and ask path questions in text.
#![allow(dead_code)]

use concorde_resolve::consts::{NONE, NS_MACRO, NS_TYPE, NS_VALUE, res, seg};
use concorde_resolve::harness::{Corpus, CrateSpec, Stack, stdgraph, write_crate};
use concorde_resolve::query::{Query, QueryResult};
use concorde_resolve::{Resolved, resolve_headers};
use std::collections::HashMap;
use std::path::PathBuf;

pub struct World {
    pub stack: Stack,
    pub corpus: Corpus,
    pub r: Resolved,
    pub syms: HashMap<Vec<u8>, u32>,
}

impl World {
    pub fn new(specs: Vec<CrateSpec>) -> World {
        let stack = Stack::new().unwrap();
        let corpus = Corpus::build(&stack, specs).unwrap();
        let r = resolve_headers(&stack.ctx, &corpus.input()).unwrap();
        let syms = corpus.symbols();
        World { stack, corpus, r, syms }
    }

    pub fn std(names: &[&str]) -> World {
        World::new(stdgraph::std_graph(Some(names)))
    }

    /// The std graph plus a user crate `user` (2021, std prelude and macro_use of std) with the given root source.
    pub fn std_user(files: &[(&str, &str)]) -> World {
        let mut specs = stdgraph::std_graph(Some(&[
            "core",
            "compiler_builtins",
            "alloc",
            "libc",
            "unwind",
            "cfg_if",
            "hashbrown",
            "std_detect",
            "rustc_demangle",
            "adler2",
            "miniz_oxide",
            "memchr",
            "gimli",
            "object",
            "addr2line",
            "panic_abort",
            "panic_unwind",
            "std",
        ]));
        let dir = tmp_dir("user");
        let idx = |n: &str| specs.iter().position(|c| c.name == n).unwrap();
        let deps = [("core", idx("core")), ("alloc", idx("alloc")), ("std", idx("std"))];
        let mut user = write_crate(&dir, "user", files, 2021, &deps);
        user.no_core = false;
        user.no_std = false;
        specs.push(user);
        World::new(specs)
    }

    pub fn name(&self, id: u32) -> String {
        self.corpus.sym_text(id)
    }

    pub fn crate_index(&self, name: &str) -> usize {
        self.corpus.specs.iter().position(|c| c.name == name).unwrap_or_else(|| panic!("no crate {name}"))
    }

    /// Container index of the module `path` (`crate::a::b` style, relative to the root of crate `krate`).
    pub fn module(&self, krate: &str, path: &str) -> u32 {
        let k = self.crate_index(krate);
        let root = self.r.croot.as_slice()[k];
        if path.is_empty() {
            return root;
        }
        let q = self.ask_in(root, &format!("self::{path}"), NS_TYPE, NONE);
        match res::class(q.res) {
            res::DEF => self.r.def(res::payload(q.res)).cidx,
            _ => panic!("module {krate}::{path} not found: {}", self.text(q.res)),
        }
    }

    /// Symbol id of `text`: a lexer symbol, or one of the harness's synthetic names.
    pub fn sym(&self, text: &str) -> u32 {
        if let Some(&id) = self.syms.get(text.as_bytes()) {
            return id;
        }
        match self.corpus.crate_sym_names.iter().position(|n| n == text) {
            Some(i) => (self.corpus.n_lex_symbols + i) as u32,
            None => panic!("symbol `{text}` never occurs"),
        }
    }

    fn segs(&self, text: &str) -> Vec<u32> {
        let mut v = Vec::new();
        for (i, part) in text.split("::").enumerate() {
            v.push(match part {
                "" if i == 0 => seg::ROOT,
                "crate" => seg::CRATE,
                "self" => seg::SELF_MOD,
                "super" => seg::SUPER,
                "Self" => seg::SELF_TY,
                p => self.sym(p),
            });
        }
        v
    }

    /// Resolves `text` written in module container `scope` (`def`: the item whose generics are in scope, or NONE).
    pub fn ask_in(&self, scope: u32, text: &str, ns: u32, def: u32) -> QueryResult {
        let q = Query { segs: self.segs(text), scope, def, ns };
        self.r.query(&self.stack.ctx, &self.corpus.input().arena, &[q]).unwrap()[0]
    }

    /// Resolves `text` written at the root of crate `krate`.
    pub fn ask(&self, krate: &str, text: &str, ns: u32) -> QueryResult {
        self.ask_in(self.module(krate, ""), text, ns, NONE)
    }

    pub fn text(&self, r: u32) -> String {
        self.r.res_text(r, &|id| self.name(id))
    }

    /// `kind def::path` of what `text` resolves to in the root of `krate`, with `+rest` for unresolved segments.
    pub fn show(&self, krate: &str, text: &str, ns: u32) -> String {
        let q = self.ask(krate, text, ns);
        let mut s = self.text(q.res);
        if q.rest != 0 {
            s.push_str(&format!(" +{}", q.rest));
        }
        s
    }
}

pub fn ns_name(ns: u32) -> &'static str {
    match ns {
        NS_TYPE => "type",
        NS_VALUE => "value",
        NS_MACRO => "macro",
        _ => "?",
    }
}

/// A fresh directory for generated test crates.
pub fn tmp_dir(name: &str) -> PathBuf {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!("concorde-resolve-{}-{n}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&p);
    std::fs::create_dir_all(&p).unwrap();
    p
}

/// One `no_core` crate from `(path, source)` files; the first file is the root.
pub fn one_crate(name: &str, files: &[(&str, &str)]) -> World {
    let dir = tmp_dir(name);
    World::new(vec![write_crate(&dir, name, files, 2021, &[])])
}

/// Crates with dependencies: `(name, files, edition, deps by index)`; all `no_core`.
type CrateDef<'a> = (&'a str, &'a [(&'a str, &'a str)], u32, &'a [(&'a str, usize)]);
pub fn crates(list: &[CrateDef]) -> World {
    let dir = tmp_dir("multi");
    World::new(list.iter().map(|(n, f, e, d)| write_crate(&dir, n, f, *e, d)).collect())
}

impl World {
    /// `kind path` of what `text` names in module `module` (`""` = root) of crate `krate`, `none` if nothing.
    pub fn at(&self, krate: &str, module: &str, text: &str, ns: u32) -> String {
        let q = self.ask_in(self.module(krate, module), text, ns, NONE);
        if q.res == 0 || res::class(q.res) == res::ERR {
            return "none".into();
        }
        let mut s = self.text(q.res);
        if q.rest != 0 {
            s.push_str(&format!(" +{}", q.rest));
        }
        s
    }
}
