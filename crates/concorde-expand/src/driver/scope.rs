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
    map: concorde_cpu::FxMap<(u16, u32), Vec<u32>>,
    /// The leaves that import a name as it is (`use proc_macro::{quote, ..}`), by `(crate, name)`.
    plain: concorde_cpu::FxMap<(u16, u32), Vec<u32>>,
    /// The glob leaves (`use proc_macro::*;`), by crate.
    globs: concorde_cpu::FxMap<u16, Vec<u32>>,
    /// `extern crate name as alias;` items: `(crate, alias) -> name` (serde_derive's `extern crate serde as _serde;`
    /// in a `const _` block).
    externs: concorde_cpu::FxMap<(u16, u32), u32>,
    /// Found ahead on the pool (`prescan_uses`): the `USE_TREE` and `EXTERN_CRATE` nodes of `upto..ahead`, in order.
    /// They are taken (their dead marks read, their crates found) when the scan reaches them, as if found then.
    ahead: usize,
    cands: Vec<u32>,
}

/// New nodes worth a pool job for `prescan_uses` (a serial scan takes about 0.5 ns a node).
const PRESCAN_MIN: usize = 1 << 17;
/// Nodes per unit of work of `prescan_uses`.
const PRESCAN_CHUNK: usize = 1 << 15;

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

    /// Number of nodes on the ancestor chain of `n` (inclusive of `n` and its root).
    fn chain_len(&self, mut n: u32) -> usize {
        let mut len = 1;
        while self.arena.parent[n as usize] != NONE {
            n = self.arena.parent[n as usize];
            len += 1;
        }
        len
    }

    /// Does `a` come before `b` in document order (with files and expansions inlined)?
    pub fn doc_before(&self, a: u32, b: u32) -> bool {
        const STACK: usize = 32;
        let parent = &self.arena.parent;
        let (mut ba, mut la, mut na) = ([0u32; STACK], 0usize, a);
        while la < STACK {
            ba[la] = na;
            la += 1;
            let p = parent[na as usize];
            if p == NONE {
                break;
            }
            na = p;
        }
        if parent[ba[la - 1] as usize] != NONE {
            return self.chain(a) < self.chain(b);
        }
        let (mut bb, mut lb, mut nb) = ([0u32; STACK], 0usize, b);
        while lb < STACK {
            bb[lb] = nb;
            lb += 1;
            let p = parent[nb as usize];
            if p == NONE {
                break;
            }
            nb = p;
        }
        if parent[bb[lb - 1] as usize] != NONE {
            return self.chain(a) < self.chain(b);
        }
        let (mut ia, mut ib) = (la, lb);
        while ia > 0 && ib > 0 {
            ia -= 1;
            ib -= 1;
            if ba[ia] != bb[ib] {
                return ba[ia] < bb[ib];
            }
        }
        la < lb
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
        // Memoize the maximum remaining depth already explored per crate so diamond dependency DAGs
        // (especially 76-400 crate Bevy graphs) stay O(V + E) instead of O(deg^depth) while preserving
        // the exact DFS visitation order and result.
        let nc = self.crates.len();
        if nc <= 64 {
            let mut seen = [0u8; 64];
            self.exported_in(c, name, depth, &mut seen[..nc])
        } else {
            let mut seen = vec![0u8; nc];
            self.exported_in(c, name, depth, &mut seen)
        }
    }

    fn exported_in(&self, c: u16, name: u32, depth: u32, seen: &mut [u8]) -> Option<u32> {
        let slot = &mut seen[c as usize];
        if *slot > depth as u8 {
            return None;
        }
        *slot = (depth + 1) as u8;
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
        for (n, d) in deps {
            if n == "std"
                && let Some(m) = self.exported_in(*d, name, depth - 1, seen)
            {
                return Some(m);
            }
        }
        for (n, d) in deps {
            if n != "std"
                && let Some(m) = self.exported_in(*d, name, depth - 1, seen)
            {
                return Some(m);
            }
        }
        None
    }

    /// Enclosing `MOD` nodes of `n` from the crate root down to the innermost `MOD`.
    fn mod_chain(&self, mut n: u32) -> Vec<u32> {
        let mut mods = vec![];
        while n != NONE {
            if self.arena.kind(n as usize) == k::MOD {
                mods.push(n);
            }
            n = self.arena.parent[n as usize];
        }
        mods.reverse();
        mods
    }

    /// Any definition named `name` in crate `c` (for paths through modules). When multiple definitions share `name` in
    /// crate `c` (e.g. `serde_with`'s `de::impls::macros::foreach_map` and `ser::impls::macros::foreach_map`), prefer
    /// the one whose enclosing module path matches the explicit module segments of `segs` and, on ties, shares the
    /// deepest common ancestor `MOD` with `at`.
    fn any_in_crate_near(&self, c: u16, name: u32, at: u32, segs: &[(u32, u32)]) -> Option<u32> {
        let list = self.by_name.get(&name)?;
        let mut iter = list.iter().copied().filter(|&m| self.macros[m as usize].crate_id == c);
        let first = iter.next()?;
        let Some(second) = iter.next() else {
            return Some(first);
        };
        let at_mods = self.mod_chain(at);
        let path_mods: Vec<u32> = segs[..segs.len().saturating_sub(1)]
            .iter()
            .map(|&(s, _)| s)
            .filter(|&s| {
                s != DOLLAR_CRATE
                    && !matches!(
                        String::from_utf8_lossy(self.syms.text(&self.src, s)).as_ref(),
                        "crate" | "self" | "super"
                    )
            })
            .collect();
        let score = |m: u32| -> (usize, usize) {
            let def = self.macros[m as usize].def_node;
            if def == NONE {
                return (0, 0);
            }
            let d_mods = self.mod_chain(def);
            let seg_match = path_mods
                .iter()
                .rev()
                .zip(d_mods.iter().rev())
                .take_while(|&(&seg, &mn)| self.arena.payload[mn as usize] == seg)
                .count();
            let common = at_mods.iter().zip(&d_mods).take_while(|(a, b)| a == b).count();
            (seg_match, common)
        };
        let mut best = first;
        let mut best_score = score(first);
        for m in std::iter::once(second).chain(iter) {
            let sc = score(m);
            if sc > best_score {
                best = m;
                best_score = sc;
            }
        }
        Some(best)
    }

    /// Resolves the macro called by the `MACRO_CALL` node `call`.
    pub fn resolve_call(&self, call: u32) -> Option<u32> {
        let a = &self.arena;
        let global = a.flags(call as usize) & crate::arena::F_GLOBAL != 0;
        let mut stack = [(0u32, 0u32); 8];
        let mut len = 0usize;
        let mut heap: Option<Vec<(u32, u32)>> = None;
        for c in a.children(call as usize) {
            if a.kind(c) == k::PATH_SEG {
                let seg = (a.payload[c], a.tok_lo[c]);
                if let Some(v) = heap.as_mut() {
                    v.push(seg);
                } else if len < stack.len() {
                    stack[len] = seg;
                    len += 1;
                } else {
                    let mut v = Vec::with_capacity(16);
                    v.extend_from_slice(&stack);
                    v.push(seg);
                    heap = Some(v);
                }
            }
        }
        let segs = match heap.as_deref() {
            Some(v) => v,
            None => &stack[..len],
        };
        self.resolve_path(call, segs, global)
    }

    /// Resolves a macro path as written at the position of node `at`: `segs` are `(name, first token)` of its
    /// segments (the token gives the hygiene context of `$crate`), `global` is a leading `::`. A call that is not
    /// parsed yet (in the output of an expansion) is resolved at the node that was expanded: its text sits there. A
    /// name no definition has may be a `use` rename of one (`use std::unreachable as never;`, `pub use m::a as b;`):
    /// the renamed path is resolved instead.
    pub fn resolve_path(&self, at: u32, segs: &[(u32, u32)], global: bool) -> Option<u32> {
        self.resolve_path_in(at, segs, global, 0, &mut Vec::new(), None)
    }

    /// `resolve_path` for a path whose tokens are not in the expander's buffer (a nested call in a worker's scratch,
    /// `dfs.rs`): `dollar` is the crate a leading `$crate` names (its token's context says so, which the caller
    /// read).
    pub(crate) fn resolve_path_with(&self, at: u32, segs: &[(u32, u32)], dollar: Option<u16>) -> Option<u32> {
        self.resolve_path_in(at, segs, false, 0, &mut Vec::new(), dollar)
    }

    /// The nearest `mod` item around node `n`, else its crate's root.
    fn module_node(&self, mut n: u32) -> u32 {
        loop {
            let p = self.arena.parent[n as usize];
            if p == NONE || self.arena.kind(p as usize) == k::MOD {
                return p;
            }
            n = p;
        }
    }

    /// A bare macro name through the calling crate's `use`s of it only: an import shadows the preludes and the
    /// dependencies' `macro` items (`use derive_more::From;` then `#[derive(From)]` is derive_more's derive, not core's
    /// unstable builtin `From`, which `resolve_path` finds first).
    /// Only the `use`s of the module around `at` count (a module's imports are its own: derive_more's `pub use
    /// derive_more_impl::Debug;` in one module is no `Debug` of another).
    pub(crate) fn resolve_imported(&self, at: u32, name: u32) -> Option<u32> {
        let (renamed, plain, _) = self.renamed(self.crate_of(at), name);
        let module = self.module_node(at);
        let mut seen = vec![];
        for t in renamed.into_iter().chain(plain) {
            if seen.contains(&t) || seen.len() >= 256 || self.module_node(t) != module {
                continue;
            }
            seen.push(t);
            let (path, glob) = self.use_path(t);
            if let Some(m) = self.resolve_path_in(t, &path, glob, 1, &mut seen, None) {
                return Some(m);
            }
        }
        None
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
        dollar: Option<u16>,
    ) -> Option<u32> {
        if let Some(m) = self.resolve_direct(at, segs, global, dollar) {
            return Some(m);
        }
        if depth >= 8 {
            return None;
        }
        let last = segs.last()?.0;
        // The renames of the crate the path names (`icu_locale_core::subtags::script!` is that crate's
        // `pub use subtags_script as script;`), else of the calling crate.
        let rc = if segs.len() > 1 { self.path_crate(at, segs, dollar) } else { None };
        let (renamed, plain, globs) = self.renamed(rc.unwrap_or(self.crate_of(at)), last);
        // A `use` of the name itself (`use proc_macro::quote;` for a `macro` item, which a bare name does not find in
        // a dependency: `exported`), after the renames.
        let bare = segs.len() == 1 && !global;
        let mod_seg = (segs.len() >= 2).then(|| segs[segs.len() - 2].0);
        let in_mod = |t: u32, seg: u32| -> bool {
            let m = self.module_node(t);
            (m != NONE && self.arena.payload[m as usize] == seg)
                || (m == NONE && seg == concorde_lex::sym::KW_CRATE)
        };
        // Follow plain `use` imports for bare calls, cross-crate paths (`futures::join!`), and local-module re-exports
        // whose enclosing `mod` matches the preceding path segment (`bevy_utils`: `pub mod cfg { pub use
        // bevy_platform::cfg::{alloc, std}; }`, then `cfg::alloc!`).
        let plain = if bare || rc.is_some() {
            plain
        } else if let Some(seg) = mod_seg {
            plain.into_iter().filter(|&t| in_mod(t, seg)).collect()
        } else {
            vec![]
        };
        for t in renamed.into_iter().chain(plain) {
            if seen.contains(&t) || seen.len() >= 256 {
                continue;
            }
            seen.push(t);
            let (path, glob) = self.use_path(t);
            if let Some(m) = self.resolve_path_in(t, &path, glob, depth + 1, seen, None) {
                return Some(m);
            }
        }
        // Then the glob imports (`use proc_macro::*;` for bare calls, or `pub mod cfg { pub(crate) use
        // bevy_platform::cfg::*; }` for module-qualified calls like `cfg::arc!` / `crate::cfg::arc!`), as `path::name`.
        if bare || mod_seg.is_some() {
            let last_seg = *segs.last()?;
            for t in globs {
                if !bare && !mod_seg.is_some_and(|seg| in_mod(t, seg)) {
                    continue;
                }
                if seen.contains(&t) || seen.len() >= 256 {
                    continue;
                }
                seen.push(t);
                let (mut path, glob) = self.use_path(t);
                path.push(last_seg);
                if let Some(m) = self.resolve_path_in(t, &path, glob, depth + 1, seen, None) {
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
        if r.upto < n {
            let mut memo = Default::default();
            for i in std::mem::take(&mut r.cands) {
                self.take_use(&mut r, i as usize, &mut memo);
            }
            let from = r.upto.max(r.ahead);
            for i in from..n {
                if matches!(a.kind(i), k::EXTERN_CRATE | USE_TREE) {
                    self.take_use(&mut r, i, &mut memo);
                }
            }
        }
        r.upto = r.upto.max(n);
        r.ahead = r.ahead.max(r.upto);
        if want_extern {
            return (r.externs.get(&(c, name)).map(|&x| vec![x]).unwrap_or_default(), vec![], vec![]);
        }
        (
            r.map.get(&(c, name)).cloned().unwrap_or_default(),
            r.plain.get(&(c, name)).cloned().unwrap_or_default(),
            r.globs.get(&c).cloned().unwrap_or_default(),
        )
    }

    /// `crate_of(n)`, with the crates of the `FILE` nodes on the way up kept in `memo` (the `use` leaves of a file
    /// share them; the parent links do not change while it is used).
    fn crate_of_memo(&self, n: u32, memo: &mut concorde_cpu::FxMap<u32, u16>) -> u16 {
        let a = &self.arena;
        let (mut x, mut files) = (n, vec![]);
        let c = loop {
            if a.kind(x as usize) == k::FILE {
                if let Some(&c) = memo.get(&x) {
                    break c;
                }
                files.push(x);
            }
            let p = a.parent[x as usize];
            if p == NONE {
                break self.root_crate.get(&x).copied().unwrap_or(0);
            }
            x = p;
        };
        for f in files {
            memo.insert(f, c);
        }
        c
    }

    /// What the scan of the renaming `use` leaves makes of node `i` (an `EXTERN_CRATE` or a `USE_TREE`).
    fn take_use(&self, r: &mut Renames, i: usize, memo: &mut concorde_cpu::FxMap<u32, u16>) {
        let a = &self.arena;
        if a.kind(i) == k::EXTERN_CRATE && !self.is_dead(i) {
            if let Some(alias) = a.children(i).find(|&c| a.kind(c) == NAME) {
                r.externs.insert((self.crate_of_memo(i as u32, memo), a.payload[alias]), a.payload[i]);
            }
            return;
        }
        if a.kind(i) != USE_TREE || self.is_dead(i) || a.payload[i] == concorde_lex::sym::UNDERSCORE {
            return;
        }
        if a.flags(i) & F_GLOB != 0 && a.flags(i) & F_GROUP == 0 {
            r.globs.entry(self.crate_of_memo(i as u32, memo)).or_default().push(i as u32);
            return;
        }
        if a.flags(i) & (F_GLOB | F_GROUP) != 0 {
            return;
        }
        let cr = self.crate_of_memo(i as u32, memo);
        if a.payload[i] != NONE {
            r.map.entry((cr, a.payload[i])).or_default().push(i as u32);
        } else if let Some(seg) = a.children(i).filter(|&s| a.kind(s) == k::PATH_SEG).last() {
            let mut name = a.payload[seg];
            // `use ext::submod::{self, ..}` imports `submod` (the parent `USE_TREE`'s last segment), not `self`.
            if name == concorde_lex::sym::KW_SELF_LOWER {
                let mut p = a.parent[i];
                let mut steps = 0;
                while p != NONE && a.kind(p as usize) == USE_TREE && steps < 64 {
                    if let Some(ps) = a.children(p as usize).filter(|&s| a.kind(s) == k::PATH_SEG).last() {
                        name = a.payload[ps];
                        break;
                    }
                    p = a.parent[p as usize];
                    steps += 1;
                }
            }
            if name != concorde_lex::sym::KW_SELF_LOWER {
                r.plain.entry((cr, name)).or_default().push(i as u32);
            }
        }
    }

    /// Finds, on the pool, the nodes the scan of `use` leaves (`scan_uses`) will look at among the nodes it has not
    /// reached, when there are many: the first resolution that needs the renames otherwise scans them all on one
    /// thread, inside a pool job whose other workers wait for its lock (0.8 ms after the first body round's parse).
    /// Not from inside a pool job.
    pub(crate) fn prescan_uses(&self) {
        let start = {
            let r = self.renames.lock().unwrap_or_else(|e| e.into_inner());
            r.upto.max(r.ahead)
        };
        let n = self.arena.len().min(self.dead.len());
        if n < start + PRESCAN_MIN {
            return;
        }
        let a = &self.arena;
        let chunks = (n - start).div_ceil(PRESCAN_CHUNK);
        let found: Vec<std::sync::Mutex<Vec<u32>>> = (0..chunks).map(|_| Default::default()).collect();
        self.pool.for_each_claimed(chunks, 2, |ch| {
            let lo = start + ch * PRESCAN_CHUNK;
            let hi = (lo + PRESCAN_CHUNK).min(n);
            *found[ch].lock().unwrap() =
                (lo..hi).filter(|&i| matches!(a.kind(i), k::EXTERN_CRATE | USE_TREE)).map(|i| i as u32).collect();
        });
        let mut r = self.renames.lock().unwrap_or_else(|e| e.into_inner());
        for f in found {
            r.cands.extend(f.into_inner().unwrap());
        }
        r.ahead = n;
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
    /// `super`, a dependency or a crate of that name, an `extern crate` alias, or a module imported from another crate
    /// via `use ext::submod::{self, ..}` / `use ext::submod;` / `use ext::submod as alias;`; `None` for a local module.
    fn path_crate(&self, at: u32, segs: &[(u32, u32)], dollar: Option<u16>) -> Option<u16> {
        self.path_crate_in(at, segs, dollar, 0)
    }

    fn path_crate_in(&self, at: u32, segs: &[(u32, u32)], dollar: Option<u16>, depth: u32) -> Option<u16> {
        let first = segs.first()?.0;
        if first == DOLLAR_CRATE {
            if dollar.is_some() {
                return dollar;
            }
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
                .or_else(|| self.crate_by_name.get(name).copied())
        };
        let first_cow = String::from_utf8_lossy(self.syms.text(&self.src, first));
        let direct = match first_cow.as_ref() {
            "crate" | "self" | "super" => Some(own),
            // An `extern crate` alias (`_serde::__require_serde_not_serde_core!()` after `extern crate serde as
            // _serde;`: serde's no-op, not serde_core's `compile_error!` that ron's dependency on serde_core gave).
            name => by_name(name).or_else(|| {
                self.extern_alias(own, first)
                    .and_then(|a| by_name(String::from_utf8_lossy(self.syms.text(&self.src, a)).as_ref()))
            }),
        };
        if direct.is_some() || depth >= 4 {
            return direct;
        }
        // Follow `use` imports of the leading module segment in the calling module (or an enclosing module of the same
        // crate) into an external crate (`use powerfmt::smart_display::{self, ..};` -> `smart_display::padded_width_of!`).
        let (renamed, plain, _) = self.renamed(own, first);
        let module = self.module_node(at);
        let mut outer = vec![];
        for t in renamed.into_iter().chain(plain) {
            let tm = self.module_node(t);
            let same = tm == module;
            if !same && tm != NONE && !self.is_descendant(at, tm) {
                continue;
            }
            let (path, _) = self.use_path(t);
            if path.is_empty() || (path.len() == 1 && path[0].0 == first) {
                continue;
            }
            if same {
                if let Some(c) = self.path_crate_in(t, &path, None, depth + 1)
                    && c != own
                {
                    return Some(c);
                }
            } else {
                outer.push((t, path));
            }
        }
        for (t, path) in outer {
            if let Some(c) = self.path_crate_in(t, &path, None, depth + 1)
                && c != own
            {
                return Some(c);
            }
        }
        None
    }

    fn resolve_direct(&self, at: u32, segs: &[(u32, u32)], global: bool, dollar: Option<u16>) -> Option<u32> {
        let call = at;
        let last = segs.last()?.0;
        let first = segs[0].0;
        let own = self.crate_of(call);
        if segs.len() == 1 && !global {
            let list = self.by_name.get(&last)?;
            // Textual scope: the nearest preceding visible definition.
            let mut best: Option<u32> = None;
            for &m in list {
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
            for &m in list {
                let info = &self.macros[m as usize];
                if info.crate_id != own || self.arena.kind(info.def_node as usize) != k::MACRO2 {
                    continue;
                }
                let block = self.arena.parent[info.def_node as usize];
                if block == NONE || self.arena.kind(block as usize) != k::E_BLOCK || !self.is_descendant(call, block) {
                    continue;
                }
                let depth = self.chain_len(block);
                if inner.is_none_or(|(_, d)| depth > d) {
                    inner = Some((m, depth));
                }
            }
            if let Some((m, _)) = inner {
                return Some(m);
            }
            // Items and the macro-use prelude: exported macros of this crate and its dependencies.
            return self.exported(own, last, 4).or_else(|| self.any_in_crate_near(own, last, call, segs));
        }
        if first == DOLLAR_CRATE {
            // As for a path into a named crate (below): futures-util's `$crate::join_internal!` is its `pub use
            // futures_macro::join_internal;`, not core's `join_internal`.
            let c = self.path_crate(call, segs, dollar)?;
            return self.exports.get(&(c, last)).copied().or_else(|| self.any_in_crate_near(c, last, call, segs));
        }
        match self.path_crate(call, segs, dollar) {
            // That crate's own macros; its `use`s and then its dependencies' exports come after (`resolve_path_in`).
            Some(c) => self.exports.get(&(c, last)).copied().or_else(|| self.any_in_crate_near(c, last, call, segs)),
            // A module path: the macro is this crate's, or one of its dependencies' that a `use` brought in
            // (`io::const_error!` in std is core's `macro const_error`, re-exported through alloc's and std's `io`).
            None => self.any_in_crate_near(own, last, call, segs).or_else(|| self.exported(own, last, 4)),
        }
    }
}
