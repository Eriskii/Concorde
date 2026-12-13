//! Macro name resolution as far as expansion needs it: textual `macro_rules!` scoping, `macro` (2.0) items of the
//! blocks around a call, `#[macro_use]`, `#[macro_export]` by crate and name, `$crate` paths through hygiene, builtins
//! by definition. Paths through modules (`a::b::m!` after `pub(crate) use m;`) are approximated by the last segment
//! within the crate, then among the exported macros of its dependencies. The interface is one function so
//! `concorde-resolve` can replace it.

use super::*;
use crate::arena::k;

/// `USE_TREE` (a kind the expander does not otherwise read) and its flags (`crates/concorde-syntax/AST.md`).
const USE_TREE: u16 = 6;
const F_GLOB: u32 = 1;
const F_GROUP: u32 = 2;
/// `NAME` (an `extern crate`'s alias).
const NAME: u16 = 38;

/// The renaming `use` leaves of the arena's first `upto` nodes: `(crate, new name) -> USE_TREE nodes`.
#[derive(Default)]
pub struct Renames {
    upto: usize,
    map: HashMap<(u16, u32), Vec<u32>>,
    /// The leaves that import a name as it is (`use proc_macro::{quote, ..}`), by `(crate, name)`.
    plain: HashMap<(u16, u32), Vec<u32>>,
    /// The glob leaves (`use proc_macro::*;`), by crate.
    globs: HashMap<u16, Vec<u32>>,
    /// `extern crate name as alias;` items: `(crate, alias) -> name` (serde_derive's `extern crate serde as _serde;`
    /// in a `const _` block).
    externs: HashMap<(u16, u32), u32>,
}

impl Expander {
    /// Ancestors of `n` from the root down to `n`, following `FILE` links to declarations and invocations.
    fn chain(&self, mut n: u32) -> Vec<u32> {
        let mut v = vec![n];
        while self.arena.parent[n as usize] != NONE {
            n = self.arena.parent[n as usize];
            v.push(n);
        }
        v.reverse();
        v
    }

    /// Does `a` come before `b` in document order (with files and expansions inlined)?
    pub fn doc_before(&self, a: u32, b: u32) -> bool {
        self.chain(a) < self.chain(b)
    }

    fn is_descendant(&self, mut n: u32, anc: u32) -> bool {
        loop {
            if n == anc {
                return true;
            }
            let p = self.arena.parent[n as usize];
            if p == NONE {
                return false;
            }
            n = p;
        }
    }

    /// The node whose subtree a `macro_rules!` defined at `d` is visible in: the enclosing block (a macro defined in
    /// a fn body is that body's: url's `check_invariants` defines an `assert!` that its other methods must not see),
    /// else the enclosing module, or further out through `#[macro_use]` modules.
    fn scope_boundary(&self, d: u32) -> u32 {
        let climb = |mut n: u32| -> u32 {
            loop {
                n = self.arena.parent[n as usize];
                if n == NONE {
                    return NONE;
                }
                if matches!(self.arena.kind(n as usize), k::MOD | k::E_BLOCK) || self.arena.parent[n as usize] == NONE {
                    return n;
                }
            }
        };
        let mut b = climb(d);
        while b != NONE && self.arena.kind(b as usize) == k::MOD && self.node_has_attr(b as usize, self.names.macro_use)
        {
            let up = climb(b);
            if up == NONE {
                break;
            }
            b = up;
        }
        b
    }

    fn visible(&self, def: u32, call: u32) -> bool {
        let b = self.scope_boundary(def);
        (b == NONE || self.is_descendant(call, b)) && self.doc_before(def, call)
    }

    /// Looks `name` up among the exported macros of crate `c` and, failing that, of its dependencies.
    fn exported(&self, c: u16, name: u32, depth: u32) -> Option<u32> {
        if let Some(&m) = self.exports.get(&(c, name)) {
            // A `macro` (2.0) item is no `#[macro_export]`: a crate that depends on its crate reaches it by path or
            // through a `use`, not by its bare name, except for the preludes core and std give (`derive`, `test`).
            // proc_macro's builtin `quote` hid the `quote` crate's `quote!` from proc-macro crates that import it.
            let dep = depth < 4 && !self.macros[m as usize].opaque
                || depth == 4
                || matches!(self.crates[c as usize].name.as_str(), "core" | "std" | "alloc");
            if dep {
                return Some(m);
            }
        }
        if depth == 0 {
            return None;
        }
        // `std` before the others: a crate that links it has std's `#[macro_use]` prelude, whose `panic!` is std's
        // (`std_panic`: before 2021 `panic!(s)` panics with `s` itself, which core's `panic_2015` cannot); every
        // other prelude macro is core's either way (std re-exports them).
        let deps = &self.crates[c as usize].deps;
        let mut std_first = deps.iter().filter(|(n, _)| n == "std").chain(deps.iter().filter(|(n, _)| n != "std"));
        std_first.find_map(|&(_, d)| self.exported(d, name, depth - 1))
    }

    /// Any definition named `name` in crate `c` (for paths through modules).
    fn any_in_crate(&self, c: u16, name: u32) -> Option<u32> {
        self.by_name.get(&name)?.iter().copied().find(|&m| self.macros[m as usize].crate_id == c)
    }

    /// Resolves the macro called by the `MACRO_CALL` node `call`.
    pub fn resolve_call(&self, call: u32) -> Option<u32> {
        let a = &self.arena;
        let segs: Vec<(u32, u32)> = a
            .children(call as usize)
            .filter(|&c| a.kind(c) == k::PATH_SEG)
            .map(|c| (a.payload[c], a.tok_lo[c]))
            .collect();
        self.resolve_path(call, &segs, a.flags(call as usize) & crate::arena::F_GLOBAL != 0)
    }

    /// Resolves a macro path as written at the position of node `at`: `segs` are `(name, first token)` of its
    /// segments (the token gives the hygiene context of `$crate`), `global` is a leading `::`. A call that is not
    /// parsed yet (in the output of an expansion) is resolved at the node that was expanded: its text sits there. A
    /// name no definition has may be a `use` rename of one (`use std::unreachable as never;`, `pub use m::a as b;`):
    /// the renamed path is resolved instead.
    pub fn resolve_path(&self, at: u32, segs: &[(u32, u32)], global: bool) -> Option<u32> {
        self.resolve_path_in(at, segs, global, 0, &mut Vec::new())
    }

    /// `seen`: the `use` leaves followed so far; each is followed once (a crate's `use`s of a name may lead back to
    /// themselves), and at most 256 in all.
    fn resolve_path_in(
        &self,
        at: u32,
        segs: &[(u32, u32)],
        global: bool,
        depth: u32,
        seen: &mut Vec<u32>,
    ) -> Option<u32> {
        if let Some(m) = self.resolve_direct(at, segs, global) {
            return Some(m);
        }
        if depth >= 8 {
            return None;
        }
        let last = segs.last()?.0;
        // The renames of the crate the path names (`icu_locale_core::subtags::script!` is that crate's
        // `pub use subtags_script as script;`), else of the calling crate.
        let rc = if segs.len() > 1 { self.path_crate(at, segs) } else { None };
        let (renamed, plain, globs) = self.renamed(rc.unwrap_or(self.crate_of(at)), last);
        // A `use` of the name itself (`use proc_macro::quote;` for a `macro` item, which a bare name does not find in
        // a dependency: `exported`), after the renames.
        let bare = segs.len() == 1 && !global;
        // So does a path into a crate (`futures::join!` is futures' `pub use futures_util::join;`, not the `join!` of
        // core that a dependency's exports would give first).
        let plain = if bare || rc.is_some() { plain } else { vec![] };
        for t in renamed.into_iter().chain(plain) {
            if seen.contains(&t) || seen.len() >= 256 {
                continue;
            }
            seen.push(t);
            let (path, glob) = self.use_path(t);
            if let Some(m) = self.resolve_path_in(t, &path, glob, depth + 1, seen) {
                return Some(m);
            }
        }
        // Then the glob imports (`use proc_macro::*;` with `#![feature(proc_macro_quote)]`: `quote!` is
        // proc_macro's), as `path::name`.
        if bare {
            for t in globs {
                if seen.contains(&t) || seen.len() >= 256 {
                    continue;
                }
                seen.push(t);
                let (mut path, glob) = self.use_path(t);
                path.push(segs[0]);
                if let Some(m) = self.resolve_path_in(t, &path, glob, depth + 1, seen) {
                    return Some(m);
                }
            }
        }
        // Last, a path into a crate finds the exported macros of its dependencies (std first).
        rc.and_then(|c| self.exported(c, last, 4))
    }

    /// The `USE_TREE` leaves of crate `c` that rename something to `name`, those that import `name` as it is, and
    /// its glob leaves, the arena scanned as far as it grew.
    fn renamed(&self, c: u16, name: u32) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
        self.scan_uses(c, name, false)
    }

    /// The crate name an `extern crate name as alias;` of crate `c` gives `alias`.
    fn extern_alias(&self, c: u16, alias: u32) -> Option<u32> {
        self.scan_uses(c, alias, true).0.first().copied()
    }

    /// `renamed`, or with `want_extern` the `extern crate` aliases (in the first list), the arena scanned as far as it
    /// grew.
    fn scan_uses(&self, c: u16, name: u32, want_extern: bool) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
        let mut r = self.renames.lock().unwrap_or_else(|e| e.into_inner());
        let a = &self.arena;
        let n = a.len().min(self.dead.len());
        for i in r.upto..n {
            if a.kind(i) == k::EXTERN_CRATE && !self.is_dead(i) {
                if let Some(alias) = a.children(i).find(|&c| a.kind(c) == NAME) {
                    r.externs.insert((self.crate_of(i as u32), a.payload[alias]), a.payload[i]);
                }
                continue;
            }
            if a.kind(i) != USE_TREE || self.is_dead(i) || a.payload[i] == concorde_lex::sym::UNDERSCORE {
                continue;
            }
            if a.flags(i) & F_GLOB != 0 && a.flags(i) & F_GROUP == 0 {
                r.globs.entry(self.crate_of(i as u32)).or_default().push(i as u32);
                continue;
            }
            if a.flags(i) & (F_GLOB | F_GROUP) != 0 {
                continue;
            }
            let cr = self.crate_of(i as u32);
            if a.payload[i] != NONE {
                r.map.entry((cr, a.payload[i])).or_default().push(i as u32);
            } else if let Some(seg) = a.children(i).filter(|&s| a.kind(s) == k::PATH_SEG).last() {
                r.plain.entry((cr, a.payload[seg])).or_default().push(i as u32);
            }
        }
        r.upto = r.upto.max(n);
        if want_extern {
            return (r.externs.get(&(c, name)).map(|&x| vec![x]).unwrap_or_default(), vec![], vec![]);
        }
        (
            r.map.get(&(c, name)).cloned().unwrap_or_default(),
            r.plain.get(&(c, name)).cloned().unwrap_or_default(),
            r.globs.get(&c).cloned().unwrap_or_default(),
        )
    }

    /// The full path of a `USE_TREE` leaf: the segments of the trees it is nested in, then its own; and whether it
    /// starts with `::`.
    fn use_path(&self, t: u32) -> (Vec<(u32, u32)>, bool) {
        let a = &self.arena;
        let mut trees = vec![t];
        let mut p = a.parent[t as usize];
        while p != NONE && a.kind(p as usize) == USE_TREE && trees.len() < 64 {
            trees.push(p);
            p = a.parent[p as usize];
        }
        trees.reverse();
        let global = a.flags(trees[0] as usize) & crate::arena::F_GLOBAL != 0;
        let mut segs = vec![];
        for &tr in &trees {
            segs.extend(
                a.children(tr as usize).filter(|&c| a.kind(c) == k::PATH_SEG).map(|c| (a.payload[c], a.tok_lo[c])),
            );
        }
        (segs, global)
    }

    /// The crate a path of several segments starts in: `$crate`'s (by hygiene), this crate for `crate`, `self`,
    /// `super`, a dependency or a crate of that name; `None` for a module path.
    fn path_crate(&self, at: u32, segs: &[(u32, u32)]) -> Option<u16> {
        let first = segs[0].0;
        if first == DOLLAR_CRATE {
            let ctx = self.toks.ctx[segs[0].1 as usize];
            let m = self.hyg.dollar_crate_macro(ctx)?;
            return Some(self.macros[m as usize].crate_id);
        }
        let own = self.crate_of(at);
        let by_name = |name: &str| {
            self.crates[own as usize]
                .deps
                .iter()
                .find(|(n, _)| n == name)
                .map(|&(_, c)| c)
                .or_else(|| self.crates.iter().position(|c| c.name == name).map(|p| p as u16))
        };
        match self.sym_text(first).as_str() {
            "crate" | "self" | "super" => Some(own),
            // An `extern crate` alias (`_serde::__require_serde_not_serde_core!()` after `extern crate serde as
            // _serde;`: serde's no-op, not serde_core's `compile_error!` that ron's dependency on serde_core gave).
            name => by_name(name).or_else(|| by_name(&self.sym_text(self.extern_alias(own, first)?))),
        }
    }

    fn resolve_direct(&self, at: u32, segs: &[(u32, u32)], global: bool) -> Option<u32> {
        let call = at;
        let last = segs.last()?.0;
        let first = segs[0].0;
        let own = self.crate_of(call);
        if segs.len() == 1 && !global {
            // Textual scope: the nearest preceding visible definition.
            let mut best: Option<u32> = None;
            for &m in self.by_name.get(&last)? {
                let info = &self.macros[m as usize];
                if info.crate_id != own || self.arena.kind(info.def_node as usize) != k::MACRO_RULES {
                    continue;
                }
                if self.visible(info.def_node, call)
                    && best.is_none_or(|b| self.doc_before(self.macros[b as usize].def_node, info.def_node))
                {
                    best = Some(m);
                }
            }
            if best.is_some() {
                return best;
            }
            // A `macro` (2.0) item of a block around the call: block items are in scope in the whole block, and the
            // innermost block wins (two fns of `std::ffi::os_str` each define their own `macro spec_str`).
            let mut inner: Option<(u32, usize)> = None;
            for &m in self.by_name.get(&last)? {
                let info = &self.macros[m as usize];
                if info.crate_id != own || self.arena.kind(info.def_node as usize) != k::MACRO2 {
                    continue;
                }
                let block = self.arena.parent[info.def_node as usize];
                if block == NONE || self.arena.kind(block as usize) != k::E_BLOCK || !self.is_descendant(call, block) {
                    continue;
                }
                let depth = self.chain(block).len();
                if inner.is_none_or(|(_, d)| depth > d) {
                    inner = Some((m, depth));
                }
            }
            if let Some((m, _)) = inner {
                return Some(m);
            }
            // Items and the macro-use prelude: exported macros of this crate and its dependencies.
            return self.exported(own, last, 4).or_else(|| self.any_in_crate(own, last));
        }
        if first == DOLLAR_CRATE {
            // As for a path into a named crate (below): futures-util's `$crate::join_internal!` is its `pub use
            // futures_macro::join_internal;`, not core's `join_internal`.
            let c = self.path_crate(call, segs)?;
            return self.exports.get(&(c, last)).copied().or_else(|| self.any_in_crate(c, last));
        }
        match self.path_crate(call, segs) {
            // That crate's own macros; its `use`s and then its dependencies' exports come after (`resolve_path_in`).
            Some(c) => self.exports.get(&(c, last)).copied().or_else(|| self.any_in_crate(c, last)),
            // A module path: the macro is this crate's, or one of its dependencies' that a `use` brought in
            // (`io::const_error!` in std is core's `macro const_error`, re-exported through alloc's and std's `io`).
            None => self.any_in_crate(own, last).or_else(|| self.exported(own, last, 4)),
        }
    }
}
