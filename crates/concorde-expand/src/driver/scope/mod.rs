//! Macro name resolution as far as expansion needs it: textual `macro_rules!` scoping, `macro` (2.0) items of the
//! blocks around a call, `#[macro_use]`, `#[macro_export]` by crate and name, `$crate` paths through hygiene, builtins
//! by definition, and `use` / glob / module-prefix re-exports.

mod cache;
mod renames;

use super::*;
use crate::arena::k;
use cache::{CacheShard, QualKey, SmallBuf, shard_hash};

pub(crate) use cache::{ResolveCache, ResolveCtxMemo};
pub use renames::{Renames, SavedUses};

/// `USE_TREE` (a kind the expander does not otherwise read) and its flags (`crates/concorde-syntax/AST.md`).
pub(super) const USE_TREE: u16 = 6;
const F_GLOB: u32 = 1;
const F_GROUP: u32 = 2;
/// `NAME` (an `extern crate`'s alias).
const NAME: u16 = 38;

/// Visited `USE_TREE` entries in one macro path search, keyed by `(node, tail_and_mode_tag)` with the minimum
/// recursion depth already explored (prevents a `depth >= 8` cutoff from poisoning shallower paths or different tails).
#[derive(Default)]
struct UseSeen {
    min_depth: concorde_cpu::FxMap<(u32, u64), u8>,
    active: SmallBuf<u32, 8>,
    steps: u32,
}

impl UseSeen {
    const MAX_STEPS: u32 = 2048;

    #[inline]
    fn key(node: u32, tail: &[(u32, u32)], dep_fallback: bool) -> (u32, u64) {
        let mut h = 0u64;
        for &(s, _) in tail {
            h = h.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (s as u64);
        }
        (node, (h << 1) | u64::from(dep_fallback))
    }

    #[inline]
    fn visited(&self, node: u32, depth: u32, dep_fallback: bool) -> bool {
        if self.active.contains(&node) {
            return true;
        }
        let d = depth.min(u8::MAX as u32) as u8;
        self.min_depth.get(&(node, u64::from(dep_fallback))).is_some_and(|&prev| prev <= d)
    }

    #[inline]
    fn enter(&mut self, node: u32, tail: &[(u32, u32)], depth: u32, dep_fallback: bool) -> bool {
        if self.steps >= Self::MAX_STEPS || self.active.contains(&node) {
            return false;
        }
        let key = Self::key(node, tail, dep_fallback);
        let d = depth.min(u8::MAX as u32) as u8;
        if let Some(&prev) = self.min_depth.get(&key)
            && prev <= d
        {
            return false;
        }
        self.min_depth.insert(key, d);
        self.active.push(node);
        self.steps += 1;
        true
    }

    #[inline]
    fn leave(&mut self) {
        self.active.pop();
    }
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
        let fill = |mut n: u32, buf: &mut [u32; STACK]| -> Option<usize> {
            let mut len = 0usize;
            while len < STACK {
                buf[len] = n;
                len += 1;
                let p = parent[n as usize];
                if p == NONE {
                    return Some(len);
                }
                n = p;
            }
            None
        };
        let (mut ba, mut bb) = ([0u32; STACK], [0u32; STACK]);
        let (Some(la), Some(lb)) = (fill(a, &mut ba), fill(b, &mut bb)) else {
            return self.chain(a) < self.chain(b);
        };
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

    /// The node whose subtree a `macro_rules!` defined at `d` is visible in: enclosing block, else enclosing module
    /// (climbing out through `#[macro_use]` modules).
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
        let exports_len = self.exports.len();
        if exports_len == 0 {
            return None;
        }
        let key = (c, name, depth as u8);
        let shard = shard_hash(c, depth, name);
        if let Some(hit) = self.resolve_cache.get_exported(shard, exports_len, key) {
            return hit;
        }
        let nc = self.crates.len();
        let res = if nc <= 512 {
            let mut seen = [0u8; 512];
            self.exported_in(c, name, depth, &mut seen[..nc])
        } else {
            let mut seen = vec![0u8; nc];
            self.exported_in(c, name, depth, &mut seen)
        };
        self.resolve_cache.put_exported(shard, exports_len, key, res);
        res
    }

    /// Visits crate `c`'s dependencies with `std` first, returning the first `Some` from `f`.
    fn find_dep_std_first(&self, c: u16, mut f: impl FnMut(u16) -> Option<u32>) -> Option<u32> {
        let deps = &self.crates[c as usize].deps;
        for pass in [true, false] {
            for (n, d) in deps {
                if (n == "std") == pass
                    && let Some(m) = f(*d)
                {
                    return Some(m);
                }
            }
        }
        None
    }

    fn exported_in(&self, c: u16, name: u32, depth: u32, seen: &mut [u8]) -> Option<u32> {
        let slot = &mut seen[c as usize];
        if *slot > depth as u8 {
            return None;
        }
        *slot = (depth + 1) as u8;
        if let Some(&m) = self.exports.get(&(c, name)) {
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
        self.find_dep_std_first(c, |d| self.exported_in(d, name, depth - 1, seen))
    }

    /// Looks `name` up among the exported macros of crate `c`'s dependencies (excluding `c` itself), `std` first.
    fn exported_deps(&self, c: u16, name: u32, depth: u32) -> Option<u32> {
        self.find_dep_std_first(c, |d| self.exported(d, name, depth))
    }

    /// Enclosing `MOD` nodes of `n` from the crate root down to the innermost `MOD`.
    fn mod_chain(&self, mut n: u32) -> SmallBuf<u32, 8> {
        let mut mods: SmallBuf<u32, 8> = SmallBuf::new();
        while n != NONE {
            if self.arena.kind(n as usize) == k::MOD {
                mods.push(n);
            }
            n = self.arena.parent[n as usize];
        }
        mods.as_mut_slice().reverse();
        mods
    }

    pub(crate) fn dollar_crate_of(&self, tok: u32) -> Option<u16> {
        let ctx = self.toks.ctx[tok as usize];
        self.hyg.dollar_crate_macro(ctx).map(|m| self.macros[m as usize].crate_id)
    }

    /// Dependency or loaded crate named by symbol `sym` as seen from crate `own` (zero allocation).
    fn dep_crate_by_sym(&self, own: u16, sym: u32) -> Option<u16> {
        let bytes = self.syms.text(&self.src, sym);
        self.crates[own as usize]
            .deps
            .iter()
            .find(|(n, _)| n.as_bytes() == bytes)
            .map(|&(_, c)| c)
            .or_else(|| std::str::from_utf8(bytes).ok().and_then(|s| self.crate_by_name.get(s).copied()))
    }

    /// Any definition named `name` in crate `c` (for paths through modules). Prefers the definition whose enclosing
    /// module path matches `path_mods` and, on ties, shares the deepest common ancestor `MOD` with `at`. With
    /// `require_mod`, rejects definitions whose enclosing module does not match all segments of `path_mods`.
    fn any_in_crate_near(&self, c: u16, name: u32, at: u32, path_mods: &[u32], require_mod: bool) -> Option<u32> {
        let list = self.local_defs_get(c, name)?;
        let first = *list.first()?;
        let rest = &list[1..];
        if rest.is_empty() && (!require_mod || path_mods.is_empty()) {
            return Some(first);
        }
        let at_mods = self.mod_chain(at);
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
            let common = at_mods.iter().zip(d_mods.iter()).take_while(|(a, b)| a == b).count();
            (seg_match, common)
        };
        let mut best = first;
        let mut best_score = score(first);
        for &m in rest {
            let sc = score(m);
            if sc > best_score {
                best = m;
                best_score = sc;
            }
        }
        if require_mod && !path_mods.is_empty() && best_score.0 < path_mods.len() {
            return None;
        }
        Some(best)
    }

    /// A local macro definition named `name` at the root of crate `c` (not nested inside any submodule).
    fn at_crate_root(&self, c: u16, name: u32) -> Option<u32> {
        let list = self.local_defs_get(c, name)?;
        list.iter().copied().find(|&m| {
            let def = self.macros[m as usize].def_node;
            def != NONE && self.module_node(def) == NONE
        })
    }

    /// Resolves the macro called by the `MACRO_CALL` node `call`.
    pub fn resolve_call(&self, call: u32) -> Option<u32> {
        self.resolve_call_with(call, None)
    }

    /// `resolve_call` reusing a per-worker ancestor context memo during a read-only parallel resolution batch.
    pub(super) fn resolve_call_memo(&self, call: u32, memo: &mut ResolveCtxMemo<'_>) -> Option<u32> {
        self.resolve_call_with(call, Some(memo))
    }

    fn resolve_call_with(&self, call: u32, memo: Option<&mut ResolveCtxMemo<'_>>) -> Option<u32> {
        let a = &self.arena;
        let global = a.flags(call as usize) & crate::arena::F_GLOBAL != 0;
        let mut segs: SmallBuf<(u32, u32), 8> = SmallBuf::new();
        for c in a.children(call as usize) {
            if a.kind(c) == k::PATH_SEG {
                segs.push((a.payload[c], a.tok_lo[c]));
            }
        }
        self.resolve_path_top(call, &segs, global, None, memo)
    }

    /// Whether `name` is introduced as an alias by any `use ... as name;` item across loaded crates.
    pub(crate) fn is_use_alias(&self, name: u32) -> bool {
        self.with_renames(|r| r.is_alias(name))
    }

    /// Resolves a macro path as written at node `at`: `segs` are `(name, first token)` of its segments.
    pub fn resolve_path(&self, at: u32, segs: &[(u32, u32)], global: bool) -> Option<u32> {
        self.resolve_path_top(at, segs, global, None, None)
    }

    /// `resolve_path` reusing a per-worker ancestor context memo during a read-only parallel resolution batch.
    pub(crate) fn resolve_path_memo(
        &self,
        at: u32,
        segs: &[(u32, u32)],
        global: bool,
        memo: &mut ResolveCtxMemo<'_>,
    ) -> Option<u32> {
        self.resolve_path_top(at, segs, global, None, Some(memo))
    }

    /// `resolve_path` for a path whose tokens live in a worker's scratch (`dfs.rs`), with pre-read `$crate` crate
    /// and optional `#[macro_export(local_inner_macros)]` defining macro id.
    pub(super) fn resolve_path_with_memo(
        &self,
        at: u32,
        segs: &[(u32, u32)],
        dollar: Option<u16>,
        local_inner_mid: Option<u32>,
        memo: &mut ResolveCtxMemo<'_>,
    ) -> Option<u32> {
        self.resolve_path_top_inner(at, segs, false, dollar, local_inner_mid, true, Some(memo))
    }

    /// Like `resolve_path_with_memo`, allowing leading `::` (`global = true`) for body macro chaining (`calls.rs`).
    pub(super) fn resolve_path_global_memo(
        &self,
        at: u32,
        segs: &[(u32, u32)],
        global: bool,
        dollar: Option<u16>,
        local_inner_mid: Option<u32>,
        memo: &mut ResolveCtxMemo<'_>,
    ) -> Option<u32> {
        self.resolve_path_top_inner(at, segs, global, dollar, local_inner_mid, true, Some(memo))
    }

    #[inline]
    fn with_ren<T>(&self, ren: Option<&Renames>, f: impl FnOnce(&Renames) -> T) -> T {
        match ren {
            Some(r) => f(r),
            None => self.with_renames(f),
        }
    }

    /// Collapses `inner_block` to `NONE` when no enclosing `E_BLOCK` around `at` has a `use` binding for `sym`
    /// (or, when `check_globs` is true, any glob `use` or block-scoped `#[macro_use] extern crate`), so blocks with
    /// unrelated `use` statements share the module's single cache entry.
    fn effective_block(&self, ren: Option<&Renames>, own: u16, inner_block: u32, sym: u32, check_globs: bool) -> u32 {
        if inner_block == NONE {
            return NONE;
        }
        self.with_ren(ren, |r| {
            if check_globs
                && self
                    .uses_of(r, own)
                    .filter_map(|t| t.macro_use_externs.get(&own))
                    .any(|list| list.iter().any(|e| e.anchor != NONE))
            {
                return inner_block;
            }
            let a = &self.arena;
            let mut cur = inner_block;
            loop {
                if a.kind(cur as usize) == k::E_BLOCK && r.is_anchor(cur) {
                    let hit = self.uses_of(r, own).any(|t| {
                        t.scoped_plain.contains_key(&(own, cur, sym))
                            || t.scoped_ren.contains_key(&(own, cur, sym))
                            || (check_globs && t.scoped_globs.contains_key(&(own, cur)))
                    });
                    if hit {
                        return inner_block;
                    }
                }
                let p = a.parent[cur as usize];
                if p == NONE || a.kind(p as usize) == k::MOD {
                    return NONE;
                }
                cur = p;
            }
        })
    }

    fn cached_bare(
        &self,
        at: u32,
        name: u32,
        tag: u8,
        mut memo: Option<&mut ResolveCtxMemo<'_>>,
        bare_local: bool,
        compute: impl FnOnce(u16, Option<&Renames>) -> Option<u32>,
    ) -> Option<u32> {
        let ren = memo.as_deref().and_then(|m| m.renames);
        let (epoch, own, mod_node, inner_block) = match memo.as_deref_mut() {
            Some(m) => self.resolve_context_memo(at, m),
            None => self.resolve_context(at),
        };
        if bare_local && let Some(m) = self.resolve_bare_local(at, own, name) {
            return Some(m);
        }
        let eff_blk = self.effective_block(ren, own, inner_block, name, tag == 1);
        let key = (own, mod_node, eff_blk, name);
        let shard = shard_hash(key.0, key.1, key.3);
        if let Some(m) = memo.as_deref_mut()
            && let Some(hit) = m.get_bare(epoch, tag, key)
        {
            return hit;
        }
        let map_get = |s: &CacheShard| if tag == 1 { s.bare.get(&key) } else { s.imported.get(&key) }.copied();
        if let Some(hit) = self.resolve_cache.get(shard, epoch, map_get) {
            if let Some(m) = memo {
                m.put_bare(tag, key, hit);
            }
            return hit;
        }
        let res = compute(own, ren);
        self.resolve_cache.put(shard, epoch, |s| {
            if tag == 1 { s.bare.insert(key, res) } else { s.imported.insert(key, res) };
        });
        if let Some(m) = memo {
            m.put_bare(tag, key, res);
        }
        res
    }

    /// Resolves a bare macro `name` transcribed from a `#[macro_export(local_inner_macros)]`
    /// macro `def_mid` in that macro's defining crate (equivalent to `$crate::name!`), preventing
    /// shadowing by `core` prelude macros (e.g. `core::panic::const_assert` vs
    /// `static_assertions::const_assert`) or caller-crate imports/cache entries.
    fn resolve_local_inner_macro_id(&self, def_mid: u32, name: u32) -> Option<u32> {
        let mi = self.macros.get(def_mid as usize)?;
        if !mi.local_inner_macros {
            return None;
        }
        let def_crate = mi.crate_id;
        if let Some(&m) = self.exports.get(&(def_crate, name)) {
            return Some(m);
        }
        self.any_in_crate_near(def_crate, name, mi.def_node, &[], false)
    }

    fn resolve_local_inner_macro(&self, tok: u32, name: u32) -> Option<u32> {
        let ctx = *self.toks.ctx.get(tok as usize)?;
        let def_mid = self.hyg.dollar_crate_macro(ctx)?;
        self.resolve_local_inner_macro_id(def_mid, name)
    }

    /// Top-level resolution with epoch-keyed caching. Bare local `macro_rules!` / block `macro` 2.0 items are checked
    /// before the cache so textual `doc_before` ordering is 100% exact.
    fn resolve_path_top(
        &self,
        at: u32,
        segs: &[(u32, u32)],
        global: bool,
        dollar: Option<u16>,
        memo: Option<&mut ResolveCtxMemo<'_>>,
    ) -> Option<u32> {
        self.resolve_path_top_inner(at, segs, global, dollar, None, false, memo)
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve_path_top_inner(
        &self,
        at: u32,
        segs: &[(u32, u32)],
        global: bool,
        dollar: Option<u16>,
        local_inner_mid: Option<u32>,
        scratch_toks: bool,
        mut memo: Option<&mut ResolveCtxMemo<'_>>,
    ) -> Option<u32> {
        let last = segs.last()?.0;
        if segs.len() == 1 && !global {
            let local_inner = match local_inner_mid {
                Some(mid) => self.resolve_local_inner_macro_id(mid, last),
                None if !scratch_toks => self.resolve_local_inner_macro(segs[0].1, last),
                None => None,
            };
            if let Some(m) = local_inner {
                return Some(m);
            }
            return self.cached_bare(at, last, 1, memo, true, |_, ren| {
                self.resolve_path_in(at, segs, false, 0, &mut UseSeen::default(), None, true, true, ren)
            });
        }
        let ren = memo.as_deref().and_then(|m| m.renames);
        let (epoch, own, mod_node, inner_block) = match memo.as_deref_mut() {
            Some(m) => self.resolve_context_memo(at, m),
            None => self.resolve_context(at),
        };
        let eff_dollar = if segs[0].0 == DOLLAR_CRATE {
            Some(dollar.or_else(|| self.dollar_crate_of(segs[0].1))?)
        } else {
            None
        };
        let eff_blk = if global || eff_dollar.is_some() || self.is_path_kw(segs[0].0) {
            NONE
        } else {
            self.effective_block(ren, own, inner_block, segs[0].0, false)
        };
        let (k_own, k_mod, k_blk) =
            if eff_dollar.is_some_and(|c| c != own) { (u16::MAX, NONE, NONE) } else { (own, mod_node, eff_blk) };
        let memo_qual = segs.len() <= 4 && eff_dollar != Some(u16::MAX);
        let d16 = eff_dollar.unwrap_or(u16::MAX);
        if memo_qual
            && let Some(m) = memo.as_deref_mut()
            && let Some(hit) = m.get_qual(epoch, k_own, k_mod, k_blk, global, d16, segs)
        {
            return hit;
        }
        let key = QualKey::new(own, mod_node, eff_blk, global, eff_dollar, segs);
        let shard = key.shard();
        if let Some(hit) = self.resolve_cache.get(shard, epoch, |s| s.qual.get(&key).copied()) {
            if memo_qual && let Some(m) = memo {
                m.put_qual(k_own, k_mod, k_blk, global, d16, segs, hit);
            }
            return hit;
        }
        let res = self.resolve_path_in(at, segs, global, 0, &mut UseSeen::default(), eff_dollar, true, false, ren);
        self.resolve_cache.put(shard, epoch, |s| {
            s.qual.insert(key, res);
        });
        if memo_qual && let Some(m) = memo {
            m.put_qual(k_own, k_mod, k_blk, global, d16, segs, res);
        }
        res
    }

    /// Ensures `renames` is caught up and computes `(epoch, own_crate, module_node, inner_use_block)` in one walk.
    fn resolve_context(&self, at: u32) -> ((usize, u64), u16, u32, u32) {
        self.with_renames(|r| self.resolve_context_with(at, r))
    }

    fn resolve_context_with(&self, at: u32, r: &Renames) -> ((usize, u64), u16, u32, u32) {
        let a = &self.arena;
        let has_blocks = r.has_anchors();
        let inner_block = if has_blocks && a.kind(at as usize) == k::E_BLOCK && r.is_anchor(at) {
            at
        } else {
            NONE
        };
        self.resolve_context_up(at, r, has_blocks, NONE, inner_block)
    }

    #[inline]
    fn resolve_context_up(
        &self,
        mut cur: u32,
        r: &Renames,
        has_blocks: bool,
        mut mod_node: u32,
        mut inner_block: u32,
    ) -> ((usize, u64), u16, u32, u32) {
        let a = &self.arena;
        loop {
            let p = a.parent[cur as usize];
            if p == NONE {
                let own = self.root_crate.get(&cur).copied().unwrap_or(0);
                return ((self.macros.len(), r.rev), own, mod_node, inner_block);
            }
            match a.kind(p as usize) {
                k::E_BLOCK if inner_block == NONE && has_blocks && r.is_anchor(p) => {
                    inner_block = p;
                }
                k::MOD if mod_node == NONE => mod_node = p,
                _ => {}
            }
            cur = p;
        }
    }

    /// Cached `resolve_context` reusing the enclosing `MOD | FILE | use-bearing E_BLOCK` anchor during a read-only
    /// parallel batch (zero `RwLock::read()` calls when `memo` holds `&Renames`).
    fn resolve_context_memo(&self, at: u32, memo: &mut ResolveCtxMemo<'_>) -> ((usize, u64), u16, u32, u32) {
        let a = &self.arena;
        if let Some(r) = memo.renames {
            let has_blocks = r.has_anchors();
            if !(has_blocks && a.kind(at as usize) == k::E_BLOCK && r.is_anchor(at)) {
                let mut anc = a.parent[at as usize];
                while anc != NONE {
                    match a.kind(anc as usize) {
                        k::MOD | k::FILE => break,
                        k::E_BLOCK if has_blocks && r.is_anchor(anc) => break,
                        _ => anc = a.parent[anc as usize],
                    }
                }
                if anc != NONE {
                    if memo.anchor == anc {
                        return memo.ctx;
                    }
                    let (mod_node, inner_block) = match a.kind(anc as usize) {
                        k::MOD => (anc, NONE),
                        k::E_BLOCK => (NONE, anc),
                        _ => (NONE, NONE),
                    };
                    let ctx = self.resolve_context_up(anc, r, has_blocks, mod_node, inner_block);
                    memo.anchor = anc;
                    memo.ctx = ctx;
                    return ctx;
                }
            }
            return self.resolve_context_with(at, r);
        }
        if a.kind(at as usize) != k::E_BLOCK {
            let mut anc = a.parent[at as usize];
            while anc != NONE && !matches!(a.kind(anc as usize), k::E_BLOCK | k::MOD | k::FILE) {
                anc = a.parent[anc as usize];
            }
            if anc != NONE {
                if memo.anchor == anc {
                    return memo.ctx;
                }
                let ctx = self.resolve_context(at);
                memo.anchor = anc;
                memo.ctx = ctx;
                return ctx;
            }
        }
        self.resolve_context(at)
    }

    /// The nearest `mod` item around node `n`, else `NONE` (crate root).
    fn module_node(&self, mut n: u32) -> u32 {
        loop {
            let p = self.arena.parent[n as usize];
            if p == NONE || self.arena.kind(p as usize) == k::MOD {
                return p;
            }
            n = p;
        }
    }

    /// Runs `f` with the visible `use` scope anchors of `at` in priority order: enclosing `E_BLOCK`s containing
    /// `use`s (innermost first), followed by `module_node(at)`.
    fn with_use_anchors<T>(&self, at: u32, ren: Option<&Renames>, f: impl FnOnce(&Renames, &[u32]) -> T) -> T {
        self.with_ren(ren, |r| {
            let a = &self.arena;
            let has_blocks = r.has_anchors();
            let mut anchors: SmallBuf<u32, 8> = SmallBuf::new();
            if has_blocks && a.kind(at as usize) == k::E_BLOCK && r.is_anchor(at) {
                anchors.push(at);
            }
            let (mut mod_node, mut cur) = (NONE, at);
            loop {
                let p = a.parent[cur as usize];
                if p == NONE {
                    break;
                }
                match a.kind(p as usize) {
                    k::E_BLOCK if has_blocks && r.is_anchor(p) => anchors.push(p),
                    k::MOD if mod_node == NONE => mod_node = p,
                    _ => {}
                }
                cur = p;
            }
            anchors.push(mod_node);
            f(r, &anchors)
        })
    }

    /// A bare macro name through visible `use` imports around `at` only (an import shadows prelude builtins).
    pub(crate) fn resolve_imported(&self, at: u32, name: u32) -> Option<u32> {
        self.cached_bare(at, name, 2, None, false, |own, ren| {
            self.resolve_local_use(at, own, name, 0, &mut UseSeen::default(), true, ren)
        })
    }

    pub(super) fn resolve_imported_memo(&self, at: u32, name: u32, memo: &mut ResolveCtxMemo<'_>) -> Option<u32> {
        self.cached_bare(at, name, 2, Some(memo), false, |own, ren| {
            self.resolve_local_use(at, own, name, 0, &mut UseSeen::default(), true, ren)
        })
    }

    /// Resolves a non-global multi-segment path `first::tail...` through a visible local `use` binding of `first`
    /// (in an enclosing block or `at`'s module) or a local `mod first;` declared in `at`'s module, shadowing any
    /// extern crate with the same name.
    #[allow(clippy::too_many_arguments)]
    fn resolve_local_prefix(
        &self,
        at: u32,
        own: u16,
        segs: &[(u32, u32)],
        depth: u32,
        seen: &mut UseSeen,
        dep_fallback: bool,
        ren: Option<&Renames>,
    ) -> Option<u32> {
        if depth >= 8 {
            return None;
        }
        let first = segs[0].0;
        let (cands, local_submod): (SmallBuf<u32, 8>, bool) = self.with_use_anchors(at, ren, |r, anchors| {
            let mut out = SmallBuf::new();
            for &anc in anchors {
                for map in self.uses_of(r, own).flat_map(|r| [&r.scoped_ren, &r.scoped_plain]) {
                    if let Some(vs) = map.get(&(own, anc, first)) {
                        for &t in vs {
                            out.push(t);
                        }
                    }
                }
            }
            let at_mod = *anchors.last().unwrap_or(&NONE);
            let at_mod_sym = if at_mod == NONE { NONE } else { self.arena.payload[at_mod as usize] };
            let submod = self.uses_of(r, own).any(|r| r.submods.contains(&(own, at_mod_sym, first)));
            (out, submod)
        });
        let tail = &segs[1..];
        for &t in &*cands {
            let (mut path, glob) = self.use_path(t);
            if path.is_empty() || (path.len() == 1 && !glob && path[0].0 == first) {
                continue;
            }
            if !seen.enter(t, tail, depth, dep_fallback) {
                continue;
            }
            path.extend_from_slice(tail);
            let found = self.resolve_path_in(t, &path, glob, depth + 1, seen, None, dep_fallback, false, ren);
            seen.leave();
            if found.is_some() {
                return found;
            }
        }
        if local_submod {
            let mut rooted: SmallBuf<(u32, u32), 8> = SmallBuf::new();
            rooted.push((concorde_lex::sym::KW_CRATE, segs[0].1));
            for &mn in &*self.mod_chain(at) {
                rooted.push((self.arena.payload[mn as usize], 0));
            }
            rooted.extend_from_slice(segs);
            if let Some(m) = self.resolve_path_in(at, &rooted, false, depth + 1, seen, None, false, false, ren) {
                return Some(m);
            }
        }
        None
    }

    /// Resolves bare `name` through explicit `use` imports visible at `at` (enclosing block innermost-first, else same
    /// module). With `dep_fallback == false`, non-macro imports return `None` instead of leaking dependency macros.
    #[allow(clippy::too_many_arguments)]
    fn resolve_local_use(
        &self,
        at: u32,
        own: u16,
        name: u32,
        depth: u32,
        seen: &mut UseSeen,
        dep_fallback: bool,
        ren: Option<&Renames>,
    ) -> Option<u32> {
        if depth >= 8 {
            return None;
        }
        let cands: SmallBuf<u32, 8> = self.with_use_anchors(at, ren, |r, anchors| {
            let mut out = SmallBuf::new();
            for &anc in anchors {
                for map in self.uses_of(r, own).flat_map(|r| [&r.scoped_ren, &r.scoped_plain]) {
                    if let Some(vs) = map.get(&(own, anc, name)) {
                        for &t in vs {
                            if !seen.visited(t, depth, dep_fallback) {
                                out.push(t);
                            }
                        }
                    }
                }
            }
            out
        });
        for &t in &*cands {
            let (path, glob) = self.use_path(t);
            if path.is_empty() || (path.len() == 1 && !glob && path[0].0 == name) {
                continue;
            }
            if !seen.enter(t, &[], depth, dep_fallback) {
                continue;
            }
            let found = self.resolve_path_in(t, &path, glob, depth + 1, seen, None, dep_fallback, false, ren);
            seen.leave();
            if found.is_some() {
                return found;
            }
        }
        None
    }

    /// Resolves bare `seg` through glob `use ...::*;` imports visible at `at`, with `dep_fallback = false`.
    fn resolve_local_glob(
        &self,
        at: u32,
        own: u16,
        seg: (u32, u32),
        depth: u32,
        seen: &mut UseSeen,
        ren: Option<&Renames>,
    ) -> Option<u32> {
        if depth >= 8 {
            return None;
        }
        let cands: SmallBuf<u32, 8> = self.with_use_anchors(at, ren, |r, anchors| {
            let mut out = SmallBuf::new();
            if !self.uses_of(r, own).any(|r| r.globs.contains_key(&own)) {
                return out;
            }
            for &anc in anchors {
                for gs in self.uses_of(r, own).filter_map(|r| r.scoped_globs.get(&(own, anc))) {
                    for &t in gs {
                        if !seen.visited(t, depth, false) {
                            out.push(t);
                        }
                    }
                }
            }
            out
        });
        self.try_uses(cands.iter().copied(), &[], Some(seg), true, depth, seen, false, ren)
    }

    /// Resolves bare `seg` through `#[macro_use] extern crate <dep>;` declarations visible at `at` (reverse
    /// declaration order, ahead of implicit `std`/`core` prelude fallback, with `dep_fallback = false`).
    fn resolve_macro_use_extern(
        &self,
        at: u32,
        own: u16,
        seg: (u32, u32),
        depth: u32,
        seen: &mut UseSeen,
        ren: Option<&Renames>,
    ) -> Option<u32> {
        if depth >= 8 {
            return None;
        }
        let last = seg.0;
        let targets: SmallBuf<u32, 4> = self.with_ren(ren, |r| {
            let mut out = SmallBuf::new();
            let lists = self.uses_of(r, own).filter_map(|r| r.macro_use_externs.get(&own));
            let lists: SmallBuf<&[_], 2> = lists.map(Vec::as_slice).collect();
            for e in lists.iter().rev().flat_map(|l| l.iter().rev()) {
                if (e.anchor == NONE || self.is_descendant(at, e.anchor))
                    && e.filter.as_ref().is_none_or(|f| f.contains(&last))
                {
                    out.push(e.target);
                }
            }
            out
        });
        for &target in &*targets {
            if target == concorde_lex::sym::KW_SELF_LOWER {
                continue;
            }
            let Some(dep) = self.dep_crate_by_sym(own, target) else {
                continue;
            };
            if dep == own {
                continue;
            }
            if let Some(&m) = self.exports.get(&(dep, last))
                && (!self.macros[m as usize].opaque
                    || matches!(self.crates[dep as usize].name.as_str(), "core" | "std" | "alloc"))
            {
                return Some(m);
            }
            let explicit: SmallBuf<u32, 8> = self.with_ren(ren, |r| {
                let mut out = SmallBuf::new();
                let lists = self.uses_of(r, dep).flat_map(|r| [r.map.get(&(dep, last)), r.plain.get(&(dep, last))]);
                for list in lists.flatten() {
                    for &t in list {
                        if self.module_node(t) == NONE && self.use_vis_rank(t) == 2 {
                            out.push(t);
                        }
                    }
                }
                out
            });
            if let Some(m) = self.try_uses(explicit.iter().copied(), &[], None, false, depth, seen, false, ren) {
                return Some(m);
            }
            let root_globs: SmallBuf<u32, 8> = self.with_ren(ren, |r| {
                let mut out = SmallBuf::new();
                for gs in self.uses_of(r, dep).filter_map(|r| r.globs_by_mod.get(&(dep, NONE))) {
                    for &t in gs {
                        if self.module_node(t) == NONE && self.use_vis_rank(t) == 2 {
                            out.push(t);
                        }
                    }
                }
                out
            });
            if let Some(m) = self.try_uses(root_globs.iter().copied(), &[], Some(seg), false, depth, seen, false, ren) {
                return Some(m);
            }
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn try_uses(
        &self,
        nodes: impl IntoIterator<Item = u32>,
        tail: &[(u32, u32)],
        extra_last: Option<(u32, u32)>,
        skip_empty: bool,
        depth: u32,
        seen: &mut UseSeen,
        dep_fallback: bool,
        ren: Option<&Renames>,
    ) -> Option<u32> {
        for t in nodes {
            let (mut path, glob) = self.use_path(t);
            if skip_empty && path.is_empty() {
                continue;
            }
            if !seen.enter(t, tail, depth, dep_fallback) {
                continue;
            }
            path.extend_from_slice(tail);
            if let Some(last) = extra_last {
                path.push(last);
            }
            let found = self.resolve_path_in(t, &path, glob, depth + 1, seen, None, dep_fallback, false, ren);
            seen.leave();
            if found.is_some() {
                return found;
            }
        }
        None
    }

    /// Whether `USE_TREE` `t` (with visibility rank `vis`) is visible as a re-export for a lookup at `at_mod`.
    #[inline]
    fn reexport_visible(&self, t: u32, vis: u8, dep_fallback: bool, bare: bool, cross_crate: bool, at_mod: u32) -> bool {
        if dep_fallback || bare || vis > 0 {
            return true;
        }
        if cross_crate {
            return false;
        }
        let t_mod = self.module_node(t);
        t_mod == NONE || (at_mod != NONE && self.is_descendant(at_mod, t_mod))
    }

    /// Filters and ranks `USE_TREE` slices in place against `mods` without cloning the raw `Renames` vectors.
    #[allow(clippy::too_many_arguments)]
    fn rank_use_slices(
        &self,
        slices: &[&[u32]],
        mods: &[u32],
        allow_bare: bool,
        bare: bool,
        dep_fallback: bool,
        cross_crate: bool,
        at_mod: u32,
    ) -> Vec<(u32, usize, u8)> {
        let mut out = Vec::new();
        for &sl in slices {
            for &t in sl {
                let mm = if allow_bare && bare { 1 } else { self.use_mod_match(t, mods) };
                if mm == 0 {
                    continue;
                }
                let vis = self.use_vis_rank(t);
                if self.reexport_visible(t, vis, dep_fallback, bare, cross_crate, at_mod) {
                    out.push((t, mm, vis));
                }
            }
        }
        if !(allow_bare && bare) && out.len() > 1 {
            out.sort_by(|a, b| (b.1, b.2).cmp(&(a.1, a.2)));
        }
        out
    }

    /// `seen`: the `(USE_TREE, tail, dep_fallback)` states explored so far, bounded by `UseSeen::MAX_STEPS`.
    #[allow(clippy::too_many_arguments)]
    fn resolve_path_in(
        &self,
        at: u32,
        segs: &[(u32, u32)],
        global: bool,
        depth: u32,
        seen: &mut UseSeen,
        dollar: Option<u16>,
        dep_fallback: bool,
        skip_bare_local: bool,
        ren: Option<&Renames>,
    ) -> Option<u32> {
        let last = segs.last()?.0;
        let bare = segs.len() == 1 && !global;
        let own = self.crate_of(at);
        let mut rc = None;
        let mut path_mod_segs: SmallBuf<(u32, u32), 8> = SmallBuf::new();
        let mut path_mods_buf: SmallBuf<u32, 8> = SmallBuf::new();
        if bare {
            // 0. `#[macro_export(local_inner_macros)]`: bare calls transcribed from the macro body
            //    resolve in its defining crate (like `$crate::name!`) before caller/std lookup.
            if let Some(m) = self.resolve_local_inner_macro(segs[0].1, last) {
                return Some(m);
            }
            // 1. Textual `macro_rules!` and enclosing-block `macro` (2.0) items.
            if !skip_bare_local
                && let Some(m) = self.resolve_bare_local(at, own, last)
            {
                return Some(m);
            }
            // 2. Explicit `use` imports visible at `at` shadow `#[macro_export]` preludes and dependencies.
            if let Some(m) = self.resolve_local_use(at, own, last, depth, seen, false, ren) {
                return Some(m);
            }
            // 3. When multiple macros share `last`, visible glob imports shadow transitive `exported` guesses.
            if self.by_name.get(&last).is_some_and(|v| v.len() > 1)
                && let Some(m) = self.resolve_local_glob(at, own, segs[0], depth, seen, ren)
            {
                return Some(m);
            }
            // 3.5. `#[macro_use] extern crate dep;` shadows implicit `std`/`core` prelude macros.
            if let Some(m) = self.resolve_macro_use_extern(at, own, segs[0], depth, seen, ren) {
                return Some(m);
            }
            // 4. Exported macros of this crate and its dependencies, else any local definition in this crate.
            if self.by_name.contains_key(&last)
                && let Some(m) = self.exported(own, last, 4).or_else(|| self.any_in_crate_near(own, last, at, &[], false))
            {
                return Some(m);
            }
        } else {
            // Non-global multi-segment path `first::...`: local `use` imports of `first` (e.g. `use crate::log;`)
            // and local `mod first;` submodules shadow extern crates of the same name (`ort-sys`'s `mod log;` vs
            // transitive `extern crate log`).
            if !global
                && segs.len() >= 2
                && segs[0].0 != DOLLAR_CRATE
                && !self.is_path_kw(segs[0].0)
                && let Some(m) = self.resolve_local_prefix(at, own, segs, depth, seen, dep_fallback, ren)
            {
                return Some(m);
            }
            // Compute `rc` and `path_mod_segs` once and share them across `resolve_direct` and the re-export search.
            let rc_direct = self.path_crate_in(at, segs, dollar, global, 0, ren);
            rc = if segs.len() > 1 { rc_direct } else { None };
            path_mod_segs = self.path_mod_segs(at, own, segs, rc, ren);
            for &(s, _) in &*path_mod_segs {
                path_mods_buf.push(s);
            }
            if let Some(m) = self.resolve_direct(at, own, segs[0].0, last, rc_direct, &path_mods_buf) {
                return Some(m);
            }
        }
        if depth >= 8 {
            return None;
        }
        let target_crate = rc.unwrap_or(own);
        let path_mods: &[u32] = &path_mods_buf;
        let has_mods = !path_mods.is_empty();
        let trail_mod = path_mods.last().copied().unwrap_or(NONE);
        let at_mod = self.module_node(at);
        let cross_crate = rc.is_some_and(|c| c != own);
        let (mut explicit_match, mut explicit_other) = self.with_ren(ren, |r| {
            let (mut em, mut eo) = (Vec::new(), Vec::new());
            let key = (target_crate, last);
            for (is_rename, list) in
                self.uses_of(r, target_crate).flat_map(|r| [(true, r.map.get(&key)), (false, r.plain.get(&key))])
            {
                let Some(vs) = list else { continue };
                for &t in vs {
                    let vis = self.use_vis_rank(t);
                    if !self.reexport_visible(t, vis, dep_fallback, bare, cross_crate, at_mod) {
                        continue;
                    }
                    let mm = if bare { 1 } else { self.use_mod_match(t, path_mods) };
                    if bare || mm > 0 {
                        em.push((t, mm, vis));
                    } else if rc.is_some() || is_rename {
                        eo.push((t, mm, vis));
                    }
                }
            }
            (em, eo)
        });
        if !bare {
            if explicit_match.len() > 1 {
                explicit_match.sort_by(|a, b| (b.1, b.2).cmp(&(a.1, a.2)));
            }
            if explicit_other.len() > 1 {
                explicit_other.sort_by(|a, b| b.2.cmp(&a.2));
            }
        }
        fn ids(v: &[(u32, usize, u8)]) -> impl Iterator<Item = u32> + '_ {
            v.iter().map(|&(t, _, _)| t)
        }
        if let Some(m) = self.try_uses(ids(&explicit_match), &[], None, false, depth, seen, dep_fallback, ren) {
            return Some(m);
        }
        if !has_mods
            && let Some(m) = self.try_uses(ids(&explicit_other), &[], None, false, depth, seen, dep_fallback, ren)
        {
            return Some(m);
        }
        // Glob imports (`use proc_macro::*;` or module-qualified `pub use dep::*;`), filtered under the read lock.
        if bare || segs.len() >= 2 {
            let last_seg = *segs.last()?;
            let matched_globs = self.with_ren(ren, |r| {
                let in_mod = (target_crate, trail_mod);
                let gs = self.uses_of(r, target_crate).filter_map(|r| {
                    if bare { r.globs.get(&target_crate) } else { r.globs_by_mod.get(&in_mod) }
                });
                let gs: SmallBuf<&[u32], 2> = gs.map(Vec::as_slice).collect();
                if gs.is_empty() {
                    return Vec::new();
                }
                self.rank_use_slices(&gs, path_mods, true, bare, dep_fallback, cross_crate, at_mod)
            });
            if let Some(m) =
                self.try_uses(ids(&matched_globs), &[], Some(last_seg), false, depth, seen, dep_fallback, ren)
            {
                return Some(m);
            }
        }
        // Module-prefix re-exports (`pub mod __priv { pub use core::mem; }` or crate-root/module globs re-exporting a
        // submodule): rewrite a module segment through its visible `use`.
        if has_mods {
            let last_seg = *segs.last()?;
            let mod_segs: &[(u32, u32)] = &path_mod_segs;
            for idx in (0..mod_segs.len()).rev() {
                let seg = mod_segs[idx].0;
                let prefix_mods = &path_mods[..idx];
                let cands = self.with_ren(ren, |r| {
                    let key = (target_crate, seg);
                    let lists = self.uses_of(r, target_crate).flat_map(|r| [r.map.get(&key), r.plain.get(&key)]);
                    let lists: SmallBuf<&[u32], 4> = lists.flatten().map(Vec::as_slice).collect();
                    if lists.is_empty() {
                        Vec::new()
                    } else {
                        self.rank_use_slices(&lists, prefix_mods, false, bare, dep_fallback, cross_crate, at_mod)
                    }
                });
                if !cands.is_empty()
                    && let Some(m) = self.try_uses(
                        ids(&cands),
                        &mod_segs[idx + 1..],
                        Some(last_seg),
                        true,
                        depth,
                        seen,
                        dep_fallback,
                        ren,
                    )
                {
                    return Some(m);
                }
                let parent_mod = if idx == 0 { NONE } else { path_mods[idx - 1] };
                // A declared `mod <seg>` in `parent_mod` shadows any glob import of the same module name.
                let glob_cands = self.with_ren(ren, |r| {
                    let tables = || self.uses_of(r, target_crate);
                    if tables().any(|r| r.submods.contains(&(target_crate, parent_mod, seg))) {
                        return Vec::new();
                    }
                    let gs = tables().filter_map(|r| r.globs_by_mod.get(&(target_crate, parent_mod)));
                    let gs: SmallBuf<&[u32], 2> = gs.map(Vec::as_slice).collect();
                    if gs.is_empty() {
                        return Vec::new();
                    }
                    self.rank_use_slices(&gs, prefix_mods, false, bare, dep_fallback, cross_crate, at_mod)
                });
                if !glob_cands.is_empty()
                    && let Some(m) = self.try_uses(
                        ids(&glob_cands),
                        &mod_segs[idx..],
                        Some(last_seg),
                        true,
                        depth,
                        seen,
                        dep_fallback,
                        ren,
                    )
                {
                    return Some(m);
                }
            }
        }
        if has_mods
            && dep_fallback
            && let Some(m) = self.try_uses(ids(&explicit_other), &[], None, false, depth, seen, dep_fallback, ren)
        {
            return Some(m);
        }
        if dep_fallback {
            if has_mods {
                self.exported_deps(target_crate, last, 3)
            } else {
                rc.and_then(|c| self.exported(c, last, 4))
            }
        } else {
            None
        }
    }

    /// Visibility rank of a `USE_TREE` leaf's enclosing `USE` item: `2` for `pub`, `1` for `pub(..)`, `0` for private.
    fn use_vis_rank(&self, mut t: u32) -> u8 {
        let a = &self.arena;
        while t != NONE {
            if a.kind(t as usize) == k::USE {
                return match a.flags(t as usize) & 7 {
                    1 => 2,
                    0 => 0,
                    _ => 1,
                };
            }
            t = a.parent[t as usize];
        }
        0
    }

    fn is_path_kw(&self, sym: u32) -> bool {
        matches!(sym, concorde_lex::sym::KW_CRATE | concorde_lex::sym::KW_SELF_LOWER | concorde_lex::sym::KW_SUPER)
            || matches!(self.syms.text(&self.src, sym), b"crate" | b"self" | b"super")
    }

    /// Module segments `(sym, tok)` of `segs[..segs.len() - 1]` inside the target crate `rc` (resolving leading
    /// `self` / `super` against `at`'s enclosing modules, and stripping a leading crate name, `extern crate` alias,
    /// `$crate`, or `crate`).
    fn path_mod_segs(
        &self,
        at: u32,
        own: u16,
        segs: &[(u32, u32)],
        rc: Option<u16>,
        ren: Option<&Renames>,
    ) -> SmallBuf<(u32, u32), 8> {
        let mut out = SmallBuf::new();
        let prefix = &segs[..segs.len().saturating_sub(1)];
        if let Some(&(first, _)) = prefix.first()
            && matches!(self.syms.text(&self.src, first), b"self" | b"super")
        {
            for &m in &*self.mod_chain(at) {
                out.push((self.arena.payload[m as usize], 0));
            }
            for &(s, tok) in prefix {
                match self.syms.text(&self.src, s) {
                    b"self" => {}
                    b"super" => {
                        out.pop();
                    }
                    _ => out.push((s, tok)),
                }
            }
            return out;
        }
        let skip_first = rc.is_some_and(|c| {
            let Some(&(first, _)) = prefix.first() else { return false };
            if first == DOLLAR_CRATE || self.is_path_kw(first) {
                return true;
            }
            let bytes = self.syms.text(&self.src, first);
            bytes == self.crates[c as usize].name.as_bytes()
                || self.crates[own as usize].deps.iter().any(|(n, d)| *d == c && n.as_bytes() == bytes)
                || self.with_ren(ren, |r| self.uses_of(r, own).any(|r| r.externs.contains_key(&(own, first))))
        });
        if let Some(c) = rc
            && !skip_first
            && let Some(&(first, _)) = prefix.first()
        {
            // `use dep as cc;` or `use dep::sub as cc;` imported into a submodule via `use super::*;`:
            // strip the crate-root alias (or substitute its submodule tail inside `c`).
            let module = self.module_node(at);
            let alias_use = self.with_ren(ren, |r| {
                let mut outer = None;
                for list in self.uses_of(r, own).filter_map(|r| r.map.get(&(own, first))) {
                    for &t in list {
                        let tm = self.module_node(t);
                        if tm == module {
                            return Some(t);
                        } else if outer.is_none() && (tm == NONE || self.is_descendant(at, tm)) {
                            outer = Some(t);
                        }
                    }
                }
                outer
            });
            if let Some(t) = alias_use {
                let (path, _) = self.use_path(t);
                if !path.is_empty() && self.path_crate_in(t, &path, None, false, 1, ren) == Some(c) {
                    for &(s, tok) in &path[1..] {
                        if s != DOLLAR_CRATE && !self.is_path_kw(s) {
                            out.push((s, tok));
                        }
                    }
                    for &(s, tok) in &prefix[1..] {
                        if s != DOLLAR_CRATE && !self.is_path_kw(s) {
                            out.push((s, tok));
                        }
                    }
                    return out;
                }
            }
        }
        for &(s, tok) in &prefix[usize::from(skip_first)..] {
            if s != DOLLAR_CRATE && !self.is_path_kw(s) {
                out.push((s, tok));
            }
        }
        out
    }

    /// Matches all segments of `path_mods` against the trailing enclosing modules of `t` (or returns `1` for
    /// crate-root `t` when `path_mods` is empty), walking `arena.parent` upward with zero allocations.
    fn use_mod_match(&self, t: u32, path_mods: &[u32]) -> usize {
        let a = &self.arena;
        let mut cur = a.parent[t as usize];
        if path_mods.is_empty() {
            while cur != NONE {
                if a.kind(cur as usize) == k::MOD {
                    return 0;
                }
                cur = a.parent[cur as usize];
            }
            return 1;
        }
        let mut idx = path_mods.len();
        while cur != NONE && idx > 0 {
            if a.kind(cur as usize) == k::MOD {
                idx -= 1;
                if a.payload[cur as usize] != path_mods[idx] {
                    return 0;
                }
            }
            cur = a.parent[cur as usize];
        }
        if idx == 0 { path_mods.len() } else { 0 }
    }

    /// The full path of a `USE_TREE` leaf: the segments of the trees it is nested in, then its own; and whether it
    /// starts with `::` (stack-backed, zero heap allocations for normal nesting).
    fn use_path(&self, t: u32) -> (SmallBuf<(u32, u32), 8>, bool) {
        let a = &self.arena;
        let mut trees = [0u32; 64];
        trees[0] = t;
        let mut n = 1usize;
        let mut p = a.parent[t as usize];
        while p != NONE && a.kind(p as usize) == USE_TREE && n < trees.len() {
            trees[n] = p;
            n += 1;
            p = a.parent[p as usize];
        }
        let global = a.flags(trees[n - 1] as usize) & crate::arena::F_GLOBAL != 0;
        let mut segs = SmallBuf::new();
        for &tr in trees[..n].iter().rev() {
            for c in a.children(tr as usize) {
                if a.kind(c) == k::PATH_SEG {
                    segs.push((a.payload[c], a.tok_lo[c]));
                }
            }
        }
        (segs, global)
    }

    /// The crate a path of several segments starts in: `$crate`'s (by hygiene), this crate for `crate`/`self`/`super`,
    /// an `extern crate` alias (beating a conflicting dep of the same name), a dependency or loaded crate of that
    /// name, or a module imported from another crate.
    fn path_crate_in(
        &self,
        at: u32,
        segs: &[(u32, u32)],
        dollar: Option<u16>,
        global: bool,
        depth: u32,
        ren: Option<&Renames>,
    ) -> Option<u16> {
        let first = segs.first()?.0;
        if first == DOLLAR_CRATE {
            return dollar.or_else(|| self.dollar_crate_of(segs[0].1));
        }
        let own = self.crate_of(at);
        let direct = if self.is_path_kw(first) {
            Some(own)
        } else {
            // Root `extern crate x as y;` beats dep `y` for paths (while keeping dep `y` for `extern crate` sources);
            // block/module aliases apply only inside their scope and never to leading-`::` global paths.
            let source = self.with_ren(ren, |r| {
                let mut found_root: Option<u32> = None;
                let mut non_root: SmallBuf<(u32, u32), 2> = SmallBuf::new();
                for ur in self.uses_of(r, own) {
                    if !ur.externs.is_empty()
                        && let Some(entries) = ur.externs.get(&(own, first))
                    {
                        for &(anchor, target) in &**entries {
                            if anchor == NONE {
                                found_root = Some(target);
                            } else {
                                non_root.push((anchor, target));
                            }
                        }
                    }
                }
                if non_root.is_empty() || global {
                    return found_root;
                }
                let mut scope = at;
                while scope != NONE {
                    if let Some(&(_, target)) = non_root.iter().find(|&&(anchor, _)| anchor == scope) {
                        return Some(target);
                    }
                    scope = self.arena.parent[scope as usize];
                }
                found_root
            });
            match source {
                Some(concorde_lex::sym::KW_SELF_LOWER) => Some(own),
                _ => self.dep_crate_by_sym(own, source.unwrap_or(first)),
            }
        };
        if direct.is_some() || depth >= 4 {
            return direct;
        }
        let module = self.module_node(at);
        let (same_cands, outer_cands): (SmallBuf<u32, 4>, SmallBuf<u32, 4>) = self.with_ren(ren, |r| {
            let (mut same, mut outer) = (SmallBuf::new(), SmallBuf::new());
            let lists = self.uses_of(r, own).flat_map(|r| [r.map.get(&(own, first)), r.plain.get(&(own, first))]);
            for list in lists.flatten() {
                for &t in list {
                    let tm = self.module_node(t);
                    if tm == module {
                        same.push(t);
                    } else if tm == NONE || self.is_descendant(at, tm) {
                        outer.push(t);
                    }
                }
            }
            (same, outer)
        });
        let try_list = |list: &[u32]| {
            for &t in list {
                let (path, _) = self.use_path(t);
                if path.is_empty() || (path.len() == 1 && path[0].0 == first) {
                    continue;
                }
                if let Some(c) = self.path_crate_in(t, &path, None, false, depth + 1, ren).filter(|&c| c != own) {
                    return Some(c);
                }
            }
            None
        };
        try_list(&same_cands).or_else(|| try_list(&outer_cands))
    }

    /// Bare-name local scopes in `at`'s crate: textual `macro_rules!` scope, then enclosing-block `macro` (2.0) items.
    fn resolve_bare_local(&self, call: u32, own: u16, last: u32) -> Option<u32> {
        let list = self.local_defs_get(own, last)?;
        let mut best: Option<u32> = None;
        for &m in list {
            let info = &self.macros[m as usize];
            if self.arena.kind(info.def_node as usize) != k::MACRO_RULES {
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
        let mut inner: Option<(u32, usize)> = None;
        for &m in list {
            let info = &self.macros[m as usize];
            if self.arena.kind(info.def_node as usize) != k::MACRO2 {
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
        inner.map(|(m, _)| m)
    }

    fn resolve_direct(
        &self,
        at: u32,
        own: u16,
        first: u32,
        last: u32,
        rc: Option<u16>,
        mods: &[u32],
    ) -> Option<u32> {
        if first == DOLLAR_CRATE && rc.is_none() {
            return None;
        }
        match rc {
            Some(c) if mods.is_empty() => {
                self.exports.get(&(c, last)).copied().or_else(|| self.at_crate_root(c, last))
            }
            Some(c) => self.any_in_crate_near(c, last, at, mods, true),
            None => self.any_in_crate_near(own, last, at, mods, !mods.is_empty()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::syntax_glue::Syn;
    use concorde_lex::cpu::CpuLexer;

    #[test]
    fn macro_export_local_inner_macros_beats_core_shadowing_and_preserves_arg_hygiene() {
        // 3 crates: `core` defines an incompatible `pub macro const_assert`, `sa` defines
        // `#[macro_export] const_assert!` + `#[macro_export(local_inner_macros)] const_assert_eq!`
        // (and an incompatible `caller_num!`), and `main` depends on `core` + `sa` and invokes
        // `sa::const_assert_eq!(caller_num!(), 1i32)`.
        let core_src = "pub macro const_assert($cond:expr, $msg:expr) { const _: bool = $cond; }\n";
        let sa_src = concat!(
            "#[macro_export] macro_rules! const_assert { ($x:expr $(,)?) => { const _: bool = $x; }; }\n",
            "#[macro_export] macro_rules! caller_num { (wrong_sa_arg) => { 99i32 }; }\n",
            "#[macro_export(local_inner_macros)] macro_rules! const_assert_eq {\n",
            "    ($x:expr, $y:expr $(,)?) => { const_assert!($x == $y); };\n",
            "}\n",
        );
        let main_src = concat!(
            "macro_rules! caller_num { () => { 1i32 }; }\n",
            "use sa::const_assert_eq;\n",
            "const_assert_eq!(1i32, 1i32);\n",
            "const_assert_eq!(caller_num!(), 1i32);\n",
            "fn main() {}\n",
        );
        let mut bytes = Vec::new();
        let mut fs = vec![0u32];
        for s in [core_src, sa_src, main_src] {
            bytes.extend_from_slice(s.as_bytes());
            fs.push(bytes.len() as u32);
        }
        let out = CpuLexer::new(1).lex_blocking(&bytes, &fs).unwrap();
        let mut toks = Toks::from_slices(out.kind(), out.flags(), out.lo(), out.hi(), out.aux());
        concorde_lex::mark_edition(&toks.kind, &mut toks.flags, &toks.aux, 2021);
        let syms = Symbols::new(out.sym_lo().to_vec(), out.sym_hi().to_vec());
        let mut syn = Syn::new(1).unwrap();
        let parsed = syn.parse(&toks, 0, toks.len(), &out.file_token_start[..3]).unwrap();
        assert!(parsed.errors.is_empty(), "parse errors: {:?}", parsed.errors);
        let arena = parsed.arena.into_arena();
        let roots: Vec<u32> = (0..arena.len())
            .filter(|&i| arena.kind(i) == k::FILE && arena.parent[i] == NONE)
            .map(|i| i as u32)
            .collect();
        assert_eq!(roots.len(), 3);

        let mut ex = Expander::new(ExpandInput {
            toks,
            src: Source::new(bytes),
            syms,
            arena,
            crates: vec![
                CrateInfo {
                    name: "core".into(),
                    edition: 2024,
                    root: roots[0],
                    cfg: CfgSet::default(),
                    env: vec![],
                    deps: vec![],
                },
                CrateInfo {
                    name: "sa".into(),
                    edition: 2018,
                    root: roots[1],
                    cfg: CfgSet::default(),
                    env: vec![],
                    deps: vec![("core".into(), 0)],
                },
                CrateInfo {
                    name: "main".into(),
                    edition: 2021,
                    root: roots[2],
                    cfg: CfgSet::default(),
                    env: vec![],
                    deps: vec![("core".into(), 0), ("sa".into(), 1)],
                },
            ],
        });
        ex.start();
        ex.run(&mut syn, 32).unwrap();
        assert!(ex.diags.is_empty(), "unexpected expansion diags: {:?}", ex.diags);
        assert!(ex.syntax_errors.is_empty(), "unexpected syntax errors: {:?}", ex.syntax_errors);
        // Verify `sa::const_assert_eq` was flagged `local_inner_macros` and `sa::const_assert` was used.
        let sa_eq = ex
            .macros
            .iter()
            .find(|m| m.crate_id == 1 && ex.syms.text(&ex.src, m.name) == b"const_assert_eq")
            .expect("sa::const_assert_eq registered");
        assert!(sa_eq.local_inner_macros);
        let sa_assert_id = ex
            .macros
            .iter()
            .position(|m| m.crate_id == 1 && ex.syms.text(&ex.src, m.name) == b"const_assert")
            .expect("sa::const_assert registered") as u32;
        assert!(
            ex.expansions.iter().any(|e| e.macro_id == sa_assert_id),
            "expected sa::const_assert expansion (not core::const_assert)"
        );
    }
}
